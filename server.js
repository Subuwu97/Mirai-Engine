#!/usr/bin/env node
// Mirai Engine — runs on the GPU machine and installs, configures and supervises ACE-Step 1.5.
// No npm dependencies: just `node server.js` (Node 20+).
import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFile } from 'node:child_process';
import { randomBytes, timingSafeEqual } from 'node:crypto';

const VERSION = '0.1.0';
const IS_WIN = process.platform === 'win32';
// Hosting platforms (Hexaris, Docker panels…) hand the app its port in PORT — that has to win.
const PORT = Number(process.env.PORT || process.env.ENGINE_PORT || 8010);
const HOST = process.env.ENGINE_HOST || '0.0.0.0';
const DATA = path.resolve(process.env.ENGINE_DATA || './engine-data');
const REPO = process.env.ACE_REPO || 'https://github.com/ACE-Step/ACE-Step-1.5.git';
const ACE_DIR = path.resolve(process.env.ACE_DIR || path.join(DATA, 'ACE-Step-1.5'));
const STATE_FILE = path.join(DATA, 'state.json');
fs.mkdirSync(DATA, { recursive: true });

// ---------------------------------------------------------------------------
// Persistent state
// ---------------------------------------------------------------------------
const DEFAULT_ENV = {
  ACESTEP_CONFIG_PATH: 'acestep-v15-turbo',
  ACESTEP_LM_MODEL_PATH: 'acestep-5Hz-lm-1.7B',
  ACESTEP_API_HOST: '0.0.0.0',
  ACESTEP_API_PORT: '8001',
  ACESTEP_API_KEY: '',
};
const EDITABLE_ENV = [...Object.keys(DEFAULT_ENV), 'ACESTEP_CONFIG_PATH2', 'ACESTEP_CONFIG_PATH3'];

function loadState() {
  let s = {};
  try { s = JSON.parse(fs.readFileSync(STATE_FILE, 'utf8')); } catch { /* first run */ }
  return {
    token: process.env.ENGINE_TOKEN || s.token || randomBytes(18).toString('base64url'),
    autoStart: s.autoStart ?? true,
    autoRestart: s.autoRestart ?? true,
    uiPort: s.uiPort ?? 7860,
    env: { ...DEFAULT_ENV, ...(s.env || {}) },
  };
}
const state = loadState();
function saveState() {
  const { token, ...rest } = state;
  // Don't persist a token that came from the environment.
  fs.writeFileSync(STATE_FILE, JSON.stringify(process.env.ENGINE_TOKEN ? rest : { token, ...rest }, null, 2));
}
saveState();

// ---------------------------------------------------------------------------
// Logs (ring buffer shared by install jobs and the model processes)
// ---------------------------------------------------------------------------
const LOG_MAX = 3000;
const logs = [];
let logSeq = 0;
function log(src, text) {
  for (const line of String(text).replace(/\r/g, '\n').split('\n')) {
    if (!line.trim()) continue;
    logs.push({ n: ++logSeq, t: Date.now(), src, text: line.slice(0, 2000) });
  }
  if (logs.length > LOG_MAX) logs.splice(0, logs.length - LOG_MAX);
}

// ---------------------------------------------------------------------------
// Tool discovery
// ---------------------------------------------------------------------------
function which(cmd) {
  const exts = IS_WIN ? ['.exe', '.cmd', '.bat', ''] : [''];
  for (const dir of (process.env.PATH || '').split(path.delimiter)) {
    for (const ext of exts) {
      const p = path.join(dir, cmd + ext);
      try { if (fs.statSync(p).isFile()) return p; } catch { /* keep looking */ }
    }
  }
  return null;
}
function findUv() {
  if (process.env.UV_PATH) return fs.existsSync(process.env.UV_PATH) ? process.env.UV_PATH : null;
  const exe = IS_WIN ? 'uv.exe' : 'uv';
  return which('uv') || [
    path.join(os.homedir(), '.local', 'bin', exe),
    path.join(os.homedir(), '.cargo', 'bin', exe),
  ].find((p) => fs.existsSync(p)) || null;
}
const findGit = () => process.env.GIT_PATH || which('git');
const isInstalled = () => fs.existsSync(path.join(ACE_DIR, 'pyproject.toml'));
const hasVenv = () => fs.existsSync(path.join(ACE_DIR, '.venv'));

function run(src, cmd, args, opts = {}) {
  return new Promise((resolve, reject) => {
    log('manager', `$ ${path.basename(cmd)} ${args.join(' ')}`);
    const p = spawn(cmd, args, { cwd: opts.cwd, env: { ...process.env, ...opts.env }, windowsHide: true, shell: opts.shell || false });
    p.stdout.on('data', (d) => log(src, d));
    p.stderr.on('data', (d) => log(src, d));
    p.on('error', reject);
    p.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`${path.basename(cmd)} exited with code ${code}`))));
  });
}

// ---------------------------------------------------------------------------
// .env for ACE-Step (we also pass the same values straight to the process)
// ---------------------------------------------------------------------------
async function writeAceEnv() {
  if (!fs.existsSync(ACE_DIR)) return;
  const file = path.join(ACE_DIR, '.env');
  let lines = [];
  try { lines = (await fsp.readFile(file, 'utf8')).split(/\r?\n/); } catch { /* new file */ }
  const managed = new Set(Object.keys(state.env));
  const kept = lines.filter((l) => {
    const k = l.split('=')[0].trim();
    return !managed.has(k) && l.trim() !== '# --- managed by Mirai Engine ---';
  });
  while (kept.length && !kept[kept.length - 1].trim()) kept.pop();
  const block = ['# --- managed by Mirai Engine ---', ...Object.entries(state.env).filter(([, v]) => v !== '').map(([k, v]) => `${k}=${v}`)];
  await fsp.writeFile(file, [...kept, ...(kept.length ? [''] : []), ...block, ''].join('\n'));
}

// ---------------------------------------------------------------------------
// Jobs: install / update (one at a time)
// ---------------------------------------------------------------------------
let job = null; // { name, status, step, startedAt, endedAt, error }

async function runJob(name, steps) {
  if (job?.status === 'running') throw httpError(409, `${job.name} is already running`);
  job = { name, status: 'running', step: '', startedAt: Date.now() };
  (async () => {
    try {
      for (const [label, fn] of steps) {
        job.step = label;
        log('manager', `▶ ${label}`);
        await fn();
      }
      job.status = 'done';
      log('manager', `✓ ${name} finished`);
    } catch (err) {
      job.status = 'failed';
      job.error = err.message;
      log('manager', `✕ ${name} failed: ${err.message}`);
    } finally {
      job.endedAt = Date.now();
    }
  })();
  return job;
}

async function ensureUv() {
  if (findUv()) return log('manager', `uv found at ${findUv()}`);
  log('manager', 'uv not found — installing it from astral.sh');
  if (IS_WIN) {
    await run('install', 'powershell', ['-ExecutionPolicy', 'ByPass', '-NoProfile', '-Command', 'irm https://astral.sh/uv/install.ps1 | iex']);
  } else {
    await run('install', 'sh', ['-c', 'curl -LsSf https://astral.sh/uv/install.sh | sh']);
  }
  if (!findUv()) throw new Error('uv installed but not found. Set UV_PATH to the uv executable.');
}

function installSteps() {
  return [
    ['Checking git', async () => {
      if (!findGit()) throw new Error(IS_WIN ? 'git is not installed (winget install Git.Git)' : 'git is not installed (sudo apt install git)');
    }],
    ['Checking uv', ensureUv],
    [isInstalled() ? 'Updating ACE-Step source' : 'Downloading ACE-Step source', async () => {
      if (isInstalled()) await run('install', findGit(), ['pull', '--ff-only'], { cwd: ACE_DIR });
      else await run('install', findGit(), ['clone', '--depth', '1', REPO, ACE_DIR]);
    }],
    ['Installing Python packages (uv sync — this downloads a few GB the first time)', async () => {
      await run('install', findUv(), ['sync'], { cwd: ACE_DIR });
    }],
    ['Writing ACE-Step settings', writeAceEnv],
  ];
}

// ---------------------------------------------------------------------------
// Supervised processes: the REST API and (optionally) the Gradio UI
// ---------------------------------------------------------------------------
const procs = {
  api: { name: 'api', args: ['run', 'acestep-api'], status: 'stopped', restarts: 0 },
  ui: { name: 'ui', args: ['run', 'acestep'], status: 'stopped', restarts: 0 },
};
const portOf = (p) => (p.name === 'api' ? Number(state.env.ACESTEP_API_PORT || 8001) : state.uiPort);

function processEnv(p) {
  const env = { ...process.env };
  for (const [k, v] of Object.entries(state.env)) if (v !== '') env[k] = v; else delete env[k];
  if (p.name === 'ui') {
    env.GRADIO_SERVER_NAME = '0.0.0.0';
    env.GRADIO_SERVER_PORT = String(state.uiPort);
  }
  env.PYTHONUNBUFFERED = '1';
  return env;
}

function start(p, { fromJob = false } = {}) {
  if (!isInstalled()) throw httpError(400, 'ACE-Step is not installed yet — run Install first');
  if (!fromJob && job?.status === 'running') throw httpError(409, `Wait for “${job.name}” to finish`);
  if (p.child) throw httpError(409, `${p.name} is already running`);
  const uv = findUv();
  if (!uv) throw httpError(400, 'uv not found — run Install first');
  p.wanted = true;
  p.status = 'starting';
  p.startedAt = Date.now();
  p.lastError = null;
  log('manager', `Starting ${p.name === 'api' ? 'ACE-Step API' : 'ACE-Step web UI'} on port ${portOf(p)}…`);
  const child = spawn(uv, p.args, { cwd: ACE_DIR, env: processEnv(p), detached: !IS_WIN, windowsHide: true });
  p.child = child;
  p.pid = child.pid;
  child.stdout.on('data', (d) => log(p.name, d));
  child.stderr.on('data', (d) => log(p.name, d));
  child.on('error', (err) => { p.lastError = err.message; log('manager', `${p.name}: ${err.message}`); });
  child.on('exit', (code, signal) => {
    p.child = null;
    p.pid = null;
    const uptime = Date.now() - (p.startedAt || Date.now());
    if (!p.wanted) { p.status = 'stopped'; log('manager', `${p.name} stopped`); return; }
    p.status = 'crashed';
    p.lastError = `exited with ${signal || `code ${code}`}`;
    log('manager', `${p.name} ${p.lastError}`);
    if (state.autoRestart) {
      if (uptime > 5 * 60_000) p.restarts = 0; // it ran fine for a while; reset backoff
      const delay = Math.min(60_000, 5000 * 2 ** p.restarts);
      p.restarts += 1;
      log('manager', `Restarting ${p.name} in ${Math.round(delay / 1000)}s (attempt ${p.restarts})`);
      p.restartTimer = setTimeout(() => { p.restartTimer = null; if (p.wanted && !p.child) try { start(p); } catch (e) { log('manager', e.message); } }, delay);
    }
  });
  watchHealth(p);
}

function watchHealth(p) {
  clearInterval(p.healthTimer);
  p.healthTimer = setInterval(async () => {
    if (!p.child) return clearInterval(p.healthTimer);
    const ok = await probe(`http://127.0.0.1:${portOf(p)}${p.name === 'api' ? '/health' : '/'}`);
    if (ok && p.status !== 'running') { p.status = 'running'; log('manager', `${p.name} is ready ✓`); }
    if (!ok && p.status === 'running') p.status = 'starting';
  }, 2000);
}

async function probe(url) {
  try { const r = await fetch(url, { signal: AbortSignal.timeout(1500) }); return r.ok; } catch { return false; }
}

function stop(p) {
  p.wanted = false;
  clearTimeout(p.restartTimer);
  p.restartTimer = null;
  if (!p.child) { p.status = 'stopped'; return Promise.resolve(); }
  const child = p.child;
  p.status = 'stopping';
  return new Promise((resolve) => {
    const done = () => { clearTimeout(killTimer); resolve(); };
    child.once('exit', done);
    const killTimer = setTimeout(() => {
      try { IS_WIN ? spawn('taskkill', ['/PID', String(child.pid), '/T', '/F']) : process.kill(-child.pid, 'SIGKILL'); } catch { /* gone */ }
    }, 10_000);
    try {
      if (IS_WIN) spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true });
      else process.kill(-child.pid, 'SIGTERM'); // whole group: uv + python
    } catch { done(); }
  });
}

// ---------------------------------------------------------------------------
// GPU info
// ---------------------------------------------------------------------------
function gpuInfo() {
  return new Promise((resolve) => {
    execFile('nvidia-smi', ['--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits'],
      { timeout: 4000, windowsHide: true }, (err, out) => {
        if (err) return resolve({ available: false, note: 'nvidia-smi not found (no NVIDIA GPU or driver?)' });
        const gpus = out.trim().split('\n').filter(Boolean).map((l) => {
          const [name, used, total, util, temp] = l.split(',').map((x) => x.trim());
          return { name, memUsedMB: +used, memTotalMB: +total, utilization: +util, tempC: +temp };
        });
        resolve({ available: true, gpus });
      });
  });
}

// ---------------------------------------------------------------------------
// HTTP API
// ---------------------------------------------------------------------------
function httpError(status, message) { const e = new Error(message); e.status = status; return e; }

function authorized(req) {
  const got = (req.headers.authorization || '').replace(/^Bearer\s+/i, '');
  const a = Buffer.from(got), b = Buffer.from(state.token);
  return a.length === b.length && timingSafeEqual(a, b);
}

async function readJson(req) {
  let body = '';
  for await (const c of req) { body += c; if (body.length > 1e6) throw httpError(413, 'Body too large'); }
  if (!body) return {};
  try { return JSON.parse(body); } catch { throw httpError(400, 'Invalid JSON'); }
}

const procView = (p) => ({
  status: p.status, pid: p.pid ?? null, port: portOf(p), startedAt: p.child ? p.startedAt : null,
  restarts: p.restarts, lastError: p.lastError ?? null, restartPending: Boolean(p.restartTimer),
});

async function status() {
  return {
    version: VERSION,
    platform: `${process.platform}-${process.arch}`,
    hostname: os.hostname(),
    aceDir: ACE_DIR,
    repo: REPO,
    installed: isInstalled(),
    venv: hasVenv(),
    tools: { uv: findUv(), git: findGit() },
    job,
    api: procView(procs.api),
    ui: procView(procs.ui),
    config: {
      autoStart: state.autoStart,
      autoRestart: state.autoRestart,
      uiPort: state.uiPort,
      env: { ...state.env, ACESTEP_API_KEY: state.env.ACESTEP_API_KEY ? '••••••' : '' },
      hasApiKey: Boolean(state.env.ACESTEP_API_KEY),
    },
    gpu: await gpuInfo(),
    disk: await diskFree(),
  };
}

async function diskFree() {
  try {
    const s = await fsp.statfs(fs.existsSync(ACE_DIR) ? ACE_DIR : DATA);
    return { freeGB: +(s.bavail * s.bsize / 1e9).toFixed(1), totalGB: +(s.blocks * s.bsize / 1e9).toFixed(1) };
  } catch { return null; }
}

const routes = {
  'GET /status': async () => status(),
  'GET /logs': async (_req, url) => {
    const after = Number(url.searchParams.get('after') || 0);
    const src = url.searchParams.get('src');
    const lines = logs.filter((l) => l.n > after && (!src || l.src === src)).slice(-1000);
    return { lines, last: logSeq };
  },
  'POST /install': async () => runJob(isInstalled() ? 'Update' : 'Install', installSteps()),
  'POST /update': async () => {
    if (!isInstalled()) throw httpError(400, 'Not installed yet');
    const wasRunning = Boolean(procs.api.child);
    if (wasRunning) await stop(procs.api);
    const steps = installSteps();
    if (wasRunning) steps.push(['Restarting ACE-Step API', async () => start(procs.api, { fromJob: true })]);
    return runJob('Update', steps);
  },
  'PUT /config': async (req) => {
    const body = await readJson(req);
    if (body.env) {
      for (const k of EDITABLE_ENV) {
        if (body.env[k] === undefined) continue;
        if (k === 'ACESTEP_API_KEY' && body.env[k] === '••••••') continue; // unchanged mask
        state.env[k] = String(body.env[k]).trim();
      }
    }
    if (body.autoStart !== undefined) state.autoStart = Boolean(body.autoStart);
    if (body.autoRestart !== undefined) state.autoRestart = Boolean(body.autoRestart);
    if (body.uiPort) state.uiPort = Number(body.uiPort);
    saveState();
    await writeAceEnv();
    log('manager', 'Settings saved');
    return { ok: true, restartNeeded: Boolean(procs.api.child) };
  },
  'POST /api/start': async () => { start(procs.api); return procView(procs.api); },
  'POST /api/stop': async () => { await stop(procs.api); return procView(procs.api); },
  'POST /api/restart': async () => { await stop(procs.api); procs.api.restarts = 0; start(procs.api); return procView(procs.api); },
  'POST /ui/start': async () => { start(procs.ui); return procView(procs.ui); },
  'POST /ui/stop': async () => { await stop(procs.ui); return procView(procs.ui); },
  'POST /logs/clear': async () => { logs.length = 0; return { ok: true }; },
};

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  const send = (code, obj) => {
    res.writeHead(code, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Authorization, Content-Type', 'Access-Control-Allow-Methods': 'GET, POST, PUT, OPTIONS' });
    res.end(JSON.stringify(obj));
  };
  if (req.method === 'OPTIONS') return send(204, {});
  if (url.pathname === '/health') return send(200, { ok: true, name: 'mirai-engine', version: VERSION });
  if (url.pathname === '/' && req.method === 'GET') {
    // Friendly page for when it's opened in a browser (never shows the token).
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    return res.end(`<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Mirai Engine</title>
<body style="font-family:system-ui;background:#120d1f;color:#f4eefe;display:grid;place-items:center;min-height:100vh;margin:0">
<div style="background:#221a3b;border:1px solid #3a2d5e;border-radius:16px;padding:28px 32px;max-width:520px">
<h2 style="margin-top:0">🖥 Mirai Engine ${VERSION} is running</h2>
<p>Host: <b>${os.hostname()}</b> · port ${PORT}<br>ACE-Step: <b>${isInstalled() ? 'installed' : 'not installed yet'}</b> · model: <b>${procs.api.status}</b></p>
<p style="color:#a99bc9">Open <b>Mirai Music → ⚙ Settings → Engine (GPU)</b>, enter this page's address and the <b>Engine token</b> from this app's log.</p>
</div></body>`);
  }
  if (!authorized(req)) return send(401, { error: 'Wrong or missing engine token' });
  const handler = routes[`${req.method} ${url.pathname}`];
  if (!handler) return send(404, { error: 'Not found' });
  try { send(200, await handler(req, url)); }
  catch (err) { send(err.status || 500, { error: err.message }); if (!err.status) console.error(err); }
});

server.on('error', (err) => {
  console.error(err.code === 'EADDRINUSE' ? `Port ${PORT} is already in use — is Mirai Engine already running? (set ENGINE_PORT to change it)` : err.message);
  process.exit(1);
});

server.listen(PORT, HOST, () => {
  console.log(`Mirai Engine ${VERSION} on http://${HOST}:${PORT}`);
  console.log(`ACE-Step folder: ${ACE_DIR}`);
  console.log(`Engine token: ${state.token}   ← paste this into Mirai Music → Settings → Engine`);
  log('manager', `Mirai Engine ${VERSION} started (${process.platform})`);
  if (state.autoStart && isInstalled() && findUv()) {
    try { start(procs.api); } catch (e) { log('manager', `Auto-start failed: ${e.message}`); }
  }
});

async function shutdown() {
  log('manager', 'Shutting down');
  await Promise.all([stop(procs.api), stop(procs.ui)]);
  process.exit(0);
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
