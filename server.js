#!/usr/bin/env node
// Mirai Engine — runs on the GPU machine and installs, configures and supervises ACE-Step 1.5.
// No npm dependencies: just `node server.js` (Node 20+).
import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFile } from 'node:child_process';
import { randomBytes, timingSafeEqual, scryptSync, createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { parseWindowsRocmWheels } from './lib/winrocm.js';
import { WIN_GPU_SCRIPT, parseWindowsGpus, windowsGpuInfo } from './lib/wingpu.js';
import { localRequest } from './lib/localrequest.js';
import { adapterDir } from './lib/adapter.js';
import { parkNameOnlyCaptions, restoreParkedCaptions, saveGeneratedLabels } from './lib/captions.js';
import { fitEstimate, fitAdvice, bestSetup, describeSetup, plannerSize, defaultTakes, coverArtFits, COVER_ART_GB } from './lib/fit.js';
import { VIDEO_MODEL, QUALITIES, clipRequest, pickTier, estimates as videoEstimates, recordTiming, shouldPauseMusic } from './lib/video.js';
import { OLLAMA_PORT, WEBUI_PORT, WEBUI_PYTHON, ollamaAssets, ollamaBinRel, suggestions as llmSuggestions, modelGuide, chatBackend, ollamaTrouble, cleanModelName, ollamaEnv, webuiEnv, shouldYield, pullLine } from './lib/llm.js';
import { Readable, Transform } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import zlib from 'node:zlib';

const VERSION = '0.14.2';
const IS_WIN = process.platform === 'win32';
// WSL2 on Windows: the GPU appears as /dev/dxg (no /dev/kfd, no /sys/class/drm cards)
const IS_WSL = process.platform === 'linux' && (fs.existsSync('/dev/dxg') || /microsoft/i.test((() => { try { return fs.readFileSync('/proc/version', 'utf8'); } catch { return ''; } })()));
// Hosting platforms (Hexaris, Docker panels…) hand the app its port in PORT — that has to win.
const PORT = Number(process.env.PORT || process.env.ENGINE_PORT || 8010);
const HOST = process.env.ENGINE_HOST || '0.0.0.0';
const DATA = path.resolve(process.env.ENGINE_DATA || './engine-data');
const REPO = process.env.ACE_REPO || 'https://github.com/ACE-Step/ACE-Step-1.5.git';
const ACE_DIR = path.resolve(process.env.ACE_DIR || path.join(DATA, 'ACE-Step-1.5'));
const STATE_FILE = path.join(DATA, 'state.json');
const UI_HTML = fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), 'ui.html'), 'utf8');
fs.mkdirSync(DATA, { recursive: true });

// ---------------------------------------------------------------------------
// Persistent state
// ---------------------------------------------------------------------------
const DEFAULT_ENV = {
  ACESTEP_CONFIG_PATH: 'auto',   // auto (the best-sounding model that fits the GPU) | a model name
  ACESTEP_LM_MODEL_PATH: 'auto', // auto (sized to the GPU) | none (no planner) | a model name
  ACESTEP_API_HOST: '0.0.0.0',
  ACESTEP_API_PORT: '8001',
  ACESTEP_API_KEY: '',
  MIRAI_MEMORY: 'auto', // auto | save | off (translated to ACE-Step offload flags)
  MIRAI_VAE: 'auto',     // where audio is decoded: auto (GPU, CPU after a silent result) | gpu | cpu
  MIRAI_ROCM_DTYPE: 'auto', // AMD only: auto (float32 when the best setup fits in it, else bfloat16) | float32 (safest) | float16 | bfloat16 (half the memory)
  MIRAI_INT8: 'off',     // on: INT8 weights for the audio model (torchao), about half its GPU memory. Opt-in, untested on AMD
  MIRAI_TRAIN_DTYPE: 'bfloat16', // AMD only: precision while training a style (float16 overflows → NaN)
  MIRAI_ATTN: 'auto',    // attention kernels: auto (fast, safe after a bad song / failed GPU test) | fast | safe
  MIRAI_SECOND_MODEL: 'swap', // second audio model: swap (load it only when a song asks for it) | keep (both stay in GPU memory)
};
const EDITABLE_ENV = [...Object.keys(DEFAULT_ENV), 'ACESTEP_CONFIG_PATH2', 'ACESTEP_CONFIG_PATH3'];
// ACE-Step settings the engine works out itself (from the GPU and the choices above), so the
// .env it writes must also clear them when they no longer apply.
const DERIVED_ENV = ['ACESTEP_INIT_LLM', 'ACESTEP_ON_DEMAND_MODEL_LOAD', 'ACESTEP_QUEUE_WORKERS', 'ACESTEP_API_WORKERS'];

const newAceKey = () => `mirai-${randomBytes(24).toString('base64url')}`;
function loadState() {
  let s = {};
  try { s = JSON.parse(fs.readFileSync(STATE_FILE, 'utf8')); } catch { /* first run */ }
  // 0.9.0: the planner used to default to 1.7B on every card. Installs still on that old default move to
  // Auto, which sizes the planner to the GPU (0.6B on 8–13 GB cards). A planner picked by hand is kept.
  if ((s.envRev || 0) < 2 && s.env?.ACESTEP_LM_MODEL_PATH === 'acestep-5Hz-lm-1.7B') s.env.ACESTEP_LM_MODEL_PATH = 'auto';
  // 0.10.0: ACE-Step listens on the whole network, so lock it with a key. New installs and upgrades
  // without a key get one; Mirai Music picks it up when it connects (GET /ace-key, or /auth/token).
  // A key set by hand is kept, and clearing it later in Model settings sticks.
  if ((s.envRev || 0) < 3 && !s.env?.ACESTEP_API_KEY) s.env = { ...(s.env || {}), ACESTEP_API_KEY: newAceKey() };
  // 0.12.0: the audio model, planner and AMD precision follow the GPU ("Best for this GPU"). Installs
  // from before move to it once; what they had is kept in autoFrom so the dashboard can show it.
  // Anything picked by hand afterwards sticks.
  let autoFrom = s.autoFrom || null;
  if ((s.envRev || 0) < 4 && s.env) {
    const keys = ['ACESTEP_CONFIG_PATH', 'ACESTEP_LM_MODEL_PATH', 'MIRAI_ROCM_DTYPE'];
    const before = Object.fromEntries(keys.filter((k) => s.env[k] && s.env[k] !== 'auto').map((k) => [k, s.env[k]]));
    if (Object.keys(before).length) autoFrom = { at: Date.now(), env: before };
    for (const k of keys) s.env[k] = 'auto';
  }
  return {
    envRev: 4,
    autoFrom,
    bf16BadAuto: Boolean(s.bf16BadAuto), // a song came out broken while Auto ran AMD in bfloat16: Auto sticks to float32
    token: process.env.ENGINE_TOKEN || s.token || randomBytes(18).toString('base64url'),
    autoStart: s.autoStart ?? true,
    autoRestart: s.autoRestart ?? true,
    uiPort: s.uiPort ?? 7860,
    backend: s.backend ?? 'auto',          // auto | nvidia | amd | cpu
    installedBackend: s.installedBackend ?? null,
    rocm: { gfx: '', device: '', torchIndex: '', ...(s.rocm || {}) },
    // GPU size as PyTorch reported it after the last AMD install (used where no other tool can read it)
    torchGpu: s.torchGpu || null,     // { name, totalMB, at }
    env: { ...DEFAULT_ENV, ...(s.env || {}) },
    memLevel: Math.min(Number(s.memLevel) || 0, 1), // older versions could store the CPU levels
    vaeCpuAuto: Boolean(s.vaeCpuAuto),
    attnSafeAuto: Boolean(s.attnSafeAuto),
    lastSelftest: s.lastSelftest || null,
    users: Array.isArray(s.users) ? s.users : [],   // [{ username, hash, createdAt }]
    // Cover-art image model (diffusers), loaded on demand next to ACE-Step
    image: { enabled: true, model: 'cagliostrolab/animagine-xl-4.0', lowVram: 'auto', idleMinutes: 10, port: 8002, ...(s.image || {}) },
    // Animated music-video clips (Wan 2.2 TI2V-5B). Off until turned on: it's a large download and slow on small cards.
    video: { enabled: false, installed: false, model: VIDEO_MODEL, tier: 'auto', pauseMusic: 'auto', idleMinutes: 5, port: 8003, timings: {}, ...(s.video || {}) },
    // Local chat/text models (Ollama), next to the music model. Off until Ollama is installed from the dashboard.
    //  shareGpu: auto (the chat model gives the GPU back when the music setup needs it) | always | never
    llm: { port: OLLAMA_PORT, network: false, keepMinutes: 5, contextLength: '', gpuBackend: s.llm?.gpuBackend || (s.llm?.vulkan === 'off' ? 'rocm' : 'auto'), autoBackend: '', loadMinutes: 15, kvCache: 'f16', modelsDir: '', autoStart: true, shareGpu: 'auto', version: '', ...(s.llm || {}) },
    // Open WebUI: a ChatGPT-style web app for the local models
    webui: { installed: false, port: WEBUI_PORT, autoStart: true, signup: false, name: 'Mirai Chat', ...(s.webui || {}), secretKey: s.webui?.secretKey || randomBytes(32).toString('hex') },
  };
}
const state = loadState();
// v0.2.0 saved ROCm 6.0 as the default; it's far too old for current ACE-Step, so treat it as "auto".
if (state.rocm.torchIndex === 'https://download.pytorch.org/whl/rocm6.0') state.rocm.torchIndex = '';
const ROCM_INDEXES = ['rocm7.1', 'rocm7.0', 'rocm6.4', 'rocm6.3'].map((v) => `https://download.pytorch.org/whl/${v}`);
// Engines from v0.1 installed with `uv sync` (NVIDIA/CPU path) before backends were tracked.
if (!state.installedBackend && fs.existsSync(path.join(ACE_DIR, 'pyproject.toml')) && fs.existsSync(path.join(ACE_DIR, '.venv')) && state.backend !== 'amd') {
  state.installedBackend = 'nvidia';
}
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
    // The engine checks Ollama and Open WebUI every few seconds; their access-log lines for those checks are noise.
    if (src === 'llm' && /\[GIN\].*\|\s*(GET|HEAD)\s+"\/(api\/(version|ps|tags))?"/.test(line)) continue;
    if (src === 'webui' && /"(GET|HEAD) \/health HTTP/.test(line)) continue;
    if (src === 'llm') llmWatch(line);
    if (src === 'api' && /out of memory|OutOfMemoryError|HIP error: out of memory/i.test(line)) { lastOom = Date.now(); if (/total capacity/.test(line)) lastOomText = line; onGpuOom(); }
    if (src === 'api' && /AudioSaver\].*(failed|Failed)|ffmpeg executable not found/.test(line)) logs.push({ n: ++logSeq, t: Date.now(), src: 'manager', text: '⚠ ACE-Step couldn\'t save the audio file (see the line above). For MP3 it needs ffmpeg. The engine installs a private copy on the next model start, or run apt install ffmpeg.' });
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
// GPU backend. NVIDIA and CPU use ACE-Step's normal `uv sync` / `uv run` route.
// AMD needs ROCm PyTorch in its own venv, because `uv run` would reinstall CUDA PyTorch over it.
// Look for tools on PATH *and* in the usual absolute locations (app hosts often run with a minimal PATH).
function findTool(name) {
  const extra = IS_WIN
    ? [`C:\\Windows\\System32\\${name}.exe`]
    : [`/usr/bin/${name}`, `/usr/local/bin/${name}`, `/opt/rocm/bin/${name}`, `/usr/lib/wsl/lib/${name}`];
  return which(name) || extra.find((p) => fs.existsSync(p)) || null;
}

const AMD_DEVICES = {
  // PCI device id → [name, suggested HSA_OVERRIDE_GFX_VERSION]
  '0x744c': ['Radeon RX 7900 XTX / XT / GRE', '11.0.0'],
  '0x7448': ['Radeon PRO W7900', '11.0.0'],
  '0x747e': ['Radeon RX 7800 XT / 7700 XT', '11.0.1'],
  '0x7480': ['Radeon RX 7600 / 7600 XT', '11.0.2'],
  '0x7550': ['Radeon RX 9070 XT / 9070', '11.0.0'],
  '0x73bf': ['Radeon RX 6900 XT / 6800 XT / 6800', '10.3.0'],
  '0x73af': ['Radeon RX 6900 XT', '10.3.0'],
  '0x73df': ['Radeon RX 6700 XT / 6750 XT / 6700', '10.3.0'],
  '0x73ff': ['Radeon RX 6600 XT / 6600', '10.3.0'],
  '0x73ef': ['Radeon RX 6650 XT / 6600 XT', '10.3.0'],
};

/** GPU agents in the order ROCm/HIP numbers them, from the KFD topology (null if unavailable). */
function kfdGpus() {
  const base = '/sys/class/kfd/kfd/topology/nodes';
  let nodes;
  try { nodes = fs.readdirSync(base).filter((n) => /^\d+$/.test(n)).sort((a, b) => a - b); } catch { return null; }
  const gpus = [];
  for (const n of nodes) {
    let props = '';
    try { props = fs.readFileSync(`${base}/${n}/properties`, 'utf8'); } catch { continue; }
    const kv = Object.fromEntries(props.split('\n').map((l) => l.trim().split(/\s+/)).filter((x) => x.length === 2));
    if (Number(kv.simd_count) > 0) gpus.push({ node: Number(n), renderMinor: Number(kv.drm_render_minor), gfx: kv.gfx_target_version });
  }
  return gpus;
}

/** GPUs the kernel knows about, read from /sys (no vendor tools needed). */
function sysfsGpus() {
  if (IS_WIN) return [];
  const out = [];
  let cards = [];
  try { cards = fs.readdirSync('/sys/class/drm').filter((d) => /^card\d+$/.test(d)); } catch { return out; }
  const read = (f) => { try { return fs.readFileSync(f, 'utf8').trim(); } catch { return null; } };
  for (const c of cards) {
    const dev = `/sys/class/drm/${c}/device`;
    const vendor = read(`${dev}/vendor`);
    if (!vendor) continue;
    const id = read(`${dev}/device`);
    if (vendor === '0x1002') {
      const known = AMD_DEVICES[id];
      const total = Number(read(`${dev}/mem_info_vram_total`)) || 0;
      // Integrated graphics (Ryzen iGPU) has only a small carve-out of VRAM and isn't worth running a model on.
      const integrated = !known && total < 2 * 1024 ** 3;
      let renderMinor = null;
      try { const r = fs.readdirSync(`${dev}/drm`).find((d) => /^renderD\d+$/.test(d)); if (r) renderMinor = Number(r.slice(7)); } catch { /* none */ }
      let temp = 0;
      try {
        const hw = fs.readdirSync(`${dev}/hwmon`)[0];
        temp = Math.round(Number(read(`${dev}/hwmon/${hw}/temp1_input`)) / 1000) || 0;
      } catch { /* no sensor */ }
      out.push({
        vendor: 'amd', card: c, pciId: id,
        name: read(`${dev}/product_name`) || (known ? known[0] : integrated ? `Integrated Radeon graphics (${id})` : `AMD GPU (${id})`),
        integrated, renderMinor,
        suggestedGfx: known ? known[1] : '',
        memTotalMB: Math.round(total / 1048576),
        memUsedMB: Math.round((Number(read(`${dev}/mem_info_vram_used`)) || 0) / 1048576),
        utilization: Number(read(`${dev}/gpu_busy_percent`)) || 0,
        tempC: temp,
      });
    } else if (vendor === '0x10de') {
      out.push({ vendor: 'nvidia', card: c, pciId: id, name: `NVIDIA GPU (${id})`, memTotalMB: 0, memUsedMB: 0, utilization: 0, tempC: 0 });
    }
  }
  // ROCm numbers GPUs in PCI order; sort the same way so “GPU 0/1” matches HIP_VISIBLE_DEVICES.
  const pci = (g) => { try { return fs.realpathSync(`/sys/class/drm/${g.card}/device`); } catch { return g.card; } };
  out.sort((a, b) => pci(a).localeCompare(pci(b)));
  const kfd = kfdGpus();
  let amdIndex = 0;
  for (const g of out) {
    if (g.vendor !== 'amd') continue;
    if (kfd?.length) {
      const i = kfd.findIndex((k) => k.renderMinor === g.renderMinor);
      g.rocmIndex = i >= 0 ? i : null;   // exact: matches HIP_VISIBLE_DEVICES numbering
    } else {
      g.rocmIndex = amdIndex++;          // best guess: PCI order (iGPU included, as ROCm usually lists it)
    }
  }
  return out;
}

/** Can this process actually use the AMD compute device? */
function amdAccess() {
  if (IS_WIN) return { ok: true };
  if (IS_WSL) {
    if (!fs.existsSync('/dev/dxg')) return { ok: false, code: 'no-dxg', reason: 'WSL has no /dev/dxg: update WSL (wsl --update) and install the AMD Adrenalin driver with WSL2 support on Windows.' };
    if (!findTool('rocminfo')) return { ok: false, code: 'no-rocm', reason: 'ROCm for WSL isn\'t installed in this Linux distro. Follow AMD\'s "Use ROCm on Radeon GPUs in WSL" guide, then check that rocminfo lists your Radeon.' };
    return { ok: true };
  }
  if (!fs.existsSync('/dev/kfd')) {
    const seen = fs.existsSync('/sys/class/drm') && sysfsGpus().some((g) => g.vendor === 'amd' && !g.integrated);
    return {
      ok: false,
      code: 'no-kfd',
      reason: seen
        ? 'The card is visible but /dev/kfd (the GPU compute device) isn\'t. This app is probably running in a container or sandbox. Pass /dev/kfd and /dev/dri through to it (and the video + render groups). If /dev/kfd is also missing on the host, the amdgpu driver\'s compute part (KFD) isn\'t enabled there.'
        : '/dev/kfd is missing, so the amdgpu compute driver isn\'t available here.',
    };
  }
  try { fs.accessSync('/dev/kfd', fs.constants.R_OK | fs.constants.W_OK); }
  catch { return { ok: false, reason: `The user running the engine (${os.userInfo().username}) can't open /dev/kfd. Add it to the "render" and "video" groups, then restart the engine.` }; }
  return { ok: true };
}

function detectBackend() {
  if (findTool('nvidia-smi') || fs.existsSync('/proc/driver/nvidia/version')) return 'nvidia';
  if (IS_WIN) return gpuCache.info?.vendor === 'amd' ? 'amd' : 'cpu';
  if (IS_WSL && fs.existsSync('/dev/dxg') && (findTool('rocminfo') || fs.existsSync('/opt/rocm'))) return 'amd';
  if (findTool('rocm-smi') || findTool('amd-smi') || fs.existsSync('/dev/kfd') || sysfsGpus().some((g) => g.vendor === 'amd')) return 'amd';
  return 'cpu';
}
const effectiveBackend = () => (state.backend === 'auto' ? detectBackend() : state.backend);
const rocmVenvDir = () => path.join(ACE_DIR, IS_WIN ? 'venv_rocm' : '.venv');
const rocmPython = () => path.join(rocmVenvDir(), IS_WIN ? 'Scripts/python.exe' : 'bin/python');
/** Python inside ACE-Step's environment (ROCm venv for AMD, uv's .venv otherwise). */
const envPython = () => (state.installedBackend === 'amd' ? rocmPython() : path.join(ACE_DIR, '.venv', IS_WIN ? 'Scripts/python.exe' : 'bin/python'));
const IMAGE_SCRIPT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'image_server.py');
const VIDEO_SCRIPT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'video_server.py');
const VIDEO_DIR = path.join(DATA, 'video-clips');
const OLLAMA_DIR = path.join(DATA, 'ollama');          // Ollama's portable package, downloaded by the engine
const WEBUI_DIR = path.join(DATA, 'open-webui');       // Open WebUI's Python environment (venv/) and its data (data/)
const llmModelsDir = () => path.resolve(state.llm.modelsDir || path.join(DATA, 'ollama-models'));
// Tests: a clip server the test runs itself on state.video.port (nothing to install or spawn).
const VIDEO_EXTERNAL = process.env.ENGINE_VIDEO_EXTERNAL === '1';
const SELFTEST_SCRIPT = path.join(path.dirname(fileURLToPath(import.meta.url)), 'gpu_selftest.py');
const PYHOOKS_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), 'pyhooks');
const hasSource = () => fs.existsSync(path.join(ACE_DIR, 'pyproject.toml'));
const isInstalled = () => hasSource() && Boolean(state.installedBackend) &&
  (state.installedBackend !== 'amd' || fs.existsSync(rocmPython()));
const hasVenv = () => fs.existsSync(path.join(ACE_DIR, '.venv')) || fs.existsSync(path.join(ACE_DIR, 'venv_rocm'));

function run(src, cmd, args, opts = {}) {
  return new Promise((resolve, reject) => {
    log('manager', `$ ${path.basename(cmd)} ${args.join(' ')}`);
    const p = spawn(cmd, args, { cwd: opts.cwd, env: { ...process.env, ...opts.env }, windowsHide: true, shell: opts.shell || false });
    let tail = [];
    const onData = (d) => {
      log(src, d);
      tail = tail.concat(String(d).split(/\r?\n/).map((l) => l.trim()).filter(Boolean)).slice(-6);
    };
    p.stdout.on('data', onData);
    p.stderr.on('data', onData);
    p.on('error', reject);
    p.on('close', (code) => {
      if (code === 0) return resolve();
      // Prefer uv/pip's own explanation (“error: …”, “× No solution found…”) over the bare exit code.
      const why = tail.filter((l) => /error|no solution|because|not found|failed|unsatisf/i.test(l)).slice(-2).join(' · ') || tail.slice(-2).join(' · ');
      reject(new Error(`${path.basename(cmd)} exited with code ${code}${why ? `: ${why.slice(0, 400)}` : ''}`));
    });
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
  const managed = new Set([...Object.keys(state.env), ...DERIVED_ENV]);
  const kept = lines.filter((l) => {
    const k = l.split('=')[0].trim();
    return !managed.has(k) && l.trim() !== '# --- managed by Mirai Engine ---';
  });
  while (kept.length && !kept[kept.length - 1].trim()) kept.pop();
  const block = ['# --- managed by Mirai Engine ---', ...Object.entries(aceEnv()).map(([k, v]) => `${k}=${v}`)];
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
      job.error = `${job.step}: ${err.message}`;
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
    [hasSource() ? 'Updating ACE-Step source' : 'Downloading ACE-Step source', async () => {
      if (hasSource()) await run('install', findGit(), ['pull', '--ff-only'], { cwd: ACE_DIR });
      else await run('install', findGit(), ['clone', '--depth', '1', REPO, ACE_DIR]);
    }],
    ...pythonSteps(effectiveBackend()),
    ['Writing ACE-Step settings', writeAceEnv],
    ['Adding cover-art support (diffusers)', async () => { if (state.image.enabled) await installImageDeps(); }],
    ['Adding animated-clip support (Wan 2.2)', async () => { if (state.video.enabled) await installVideoDeps(); }],
  ];
}

/** Run uv; on "Operation not permitted" (e.g. a ZFS dataset with restricted ACLs) retry with cache/temp on local disk. */
async function runUv(args, opts = {}) {
  try {
    await run('install', findUv(), args, opts);
  } catch (err) {
    if (!/operation not permitted|errno 1\]/i.test(err.message)) throw err;
    const tmp = path.join(os.tmpdir(), 'mirai-engine-uv');
    log('manager', `⚠ The storage refused a permission change. Retrying with uv's build cache in ${tmp}`);
    await run('install', findUv(), args, { ...opts, env: { ...(opts.env || {}), UV_CACHE_DIR: tmp, TMPDIR: os.tmpdir() } });
  }
}

async function installImageDeps() {
  const py = envPython();
  if (!fs.existsSync(py)) throw new Error('Install ACE-Step first');
  // diffusers/accelerate/safetensors only; PyTorch and transformers come from ACE-Step's own install.
  await runUv(['pip', 'install', '--python', py, 'diffusers>=0.30', 'accelerate', 'safetensors'], { cwd: ACE_DIR });
}

async function installVideoDeps() {
  const py = envPython();
  if (!fs.existsSync(py)) throw new Error('Install ACE-Step first');
  // Wan 2.2 needs a recent diffusers; ftfy cleans prompts, imageio-ffmpeg writes the mp4.
  // The model itself (about 30 GB) downloads on the first clip, not here.
  await runUv(['pip', 'install', '--python', py, 'diffusers>=0.35', 'accelerate', 'safetensors', 'ftfy', 'imageio', 'imageio-ffmpeg', 'sentencepiece'], { cwd: ACE_DIR });
  state.video.installed = true;
  saveState();
}

function autoPickAmd() {
  const all = sysfsGpus().filter((x) => x.vendor === 'amd');
  const amd = all.filter((x) => !x.integrated);
  // One GFX override applies to every visible GPU, and an iGPU can steal "GPU 0":
  // pin the model to the biggest discrete card whenever ROCm would see more than one GPU.
  if (amd.length && all.length > 1 && state.rocm.device === '') {
    const best = [...amd].sort((a, b) => b.memTotalMB - a.memTotalMB)[0];
    if (best.rocmIndex != null) {
      state.rocm.device = String(best.rocmIndex);
      log('manager', `Several AMD GPUs visible (${all.map((g) => g.name).join(', ')}), so the model will use GPU ${best.rocmIndex}: ${best.name}. Change it in Model settings.`);
    }
  }
  const chosen = amd.find((x) => String(x.rocmIndex) === state.rocm.device) || amd[0];
  if (!state.rocm.gfx && chosen?.suggestedGfx) {
    state.rocm.gfx = chosen.suggestedGfx;
    log('manager', `Set GFX override ${chosen.suggestedGfx} for ${chosen.name}`);
  }
  saveState();
}

function pythonSteps(backend) {
  const done = async () => {
    state.installedBackend = backend;
    saveState();
  };
  if (backend !== 'amd') {
    return [
      [`Installing Python packages for ${backend === 'cpu' ? 'CPU' : 'NVIDIA'} (uv sync, a few GB the first time)`, async () => {
        await run('install', findUv(), ['sync'], { cwd: ACE_DIR });
      }],
      ['Recording install', done],
    ];
  }
  const uv = () => findUv();
  const py = () => rocmPython();
  if (IS_WIN) {
    // ACE-Step's Windows ROCm route (requirements-rocm.txt): Python 3.12, AMD's ROCm SDK and PyTorch wheels
    // from repo.radeon.com, then the other packages. requirements-rocm.txt only lists AMD's wheels in its
    // comments, so the engine installs them itself, in the same order.
    return [
      ['Creating Python 3.12 environment for ROCm', async () => {
        // A venv left over from an NVIDIA install has CUDA PyTorch in it; start clean.
        if (state.installedBackend && state.installedBackend !== 'amd') await fsp.rm(rocmVenvDir(), { recursive: true, force: true });
        await run('install', uv(), ['venv', '--python', '3.12', '--allow-existing', rocmVenvDir()], { cwd: ACE_DIR });
      }],
      ['Installing AMD\'s ROCm SDK and ROCm PyTorch (a few GB)', async () => {
        if (await torchHasHip(py())) { log('manager', 'ROCm PyTorch is already installed: keeping it'); return; }
        const w = windowsRocmWheels();
        log('manager', `From ${w.fromFile ? 'requirements-rocm.txt' : 'the engine\'s built-in list (ROCm 7.2)'}: ${[...w.sdk, ...w.torch].map((u) => u.split('/').pop()).join(', ')}`);
        await run('install', uv(), ['pip', 'install', '--python', py(), '--no-cache', ...w.sdk], { cwd: ACE_DIR });
        await run('install', uv(), ['pip', 'install', '--python', py(), '--no-cache', ...w.torch], { cwd: ACE_DIR });
      }],
      ['Installing ACE-Step (requirements-rocm.txt)', async () => {
        if (!fs.existsSync(path.join(ACE_DIR, 'requirements-rocm.txt'))) throw new Error('requirements-rocm.txt not found in ACE-Step. Update ACE-Step first');
        await run('install', uv(), ['pip', 'install', '--python', py(), '-r', 'requirements-rocm.txt'], { cwd: ACE_DIR });
        // --no-deps: ACE-Step's own package list pins CUDA PyTorch on Windows, which would replace AMD's.
        await run('install', uv(), ['pip', 'install', '--python', py(), '--no-sources', '--no-deps', '-e', '.'], { cwd: ACE_DIR });
      }],
      ['Checking that PyTorch sees the AMD GPU', async () => {
        await run('install', py(), ['-c', 'import torch; ok = torch.cuda.is_available(); print("ROCm/HIP:", torch.version.hip, "| GPU visible:", ok, "|", torch.cuda.get_device_name(0) if ok else "none"); import sys; sys.exit(0 if ok and torch.version.hip else 3)'], { cwd: ACE_DIR, env: rocmEnv() })
          .catch(() => log('manager', '⚠ PyTorch can\'t see the AMD GPU. Update the AMD driver (Adrenalin 26.1.1 or newer), restart Windows, then click Reinstall. Native Windows needs an RX 7000 / RX 9000 series card (or a Ryzen AI chip); RX 6000 cards work under WSL2 instead.'));
      }],
      ['Reading the GPU size from PyTorch', () => recordTorchGpu(py())],
      ['Recording install', async () => { autoPickAmd(); await done(); }],
    ];
  }
  // Linux: ROCm PyTorch from the PyTorch index, then ACE-Step's ROCm requirements on top.
  // (pyproject.toml pins a CUDA torch build on Linux, so we never let uv resolve it.)
  return [
    ['Checking AMD GPU access', async () => {
      const a = amdAccess();
      if (!a.ok) log('manager', `⚠ ${a.reason}`);
      autoPickAmd();
      const g = sysfsGpus().filter((x) => x.vendor === 'amd' && !x.integrated);
      log('manager', g.length ? `Found ${g.map((x) => `${x.name} (${x.memTotalMB ? (x.memTotalMB / 1024).toFixed(0) + ' GB' : '?'})`).join(', ')}` : 'No AMD GPU listed in /sys/class/drm');
    }],
    ['Creating a fresh Python environment for ROCm', async () => {
      // A venv left over from an NVIDIA install has CUDA PyTorch in it; start clean.
      if (state.installedBackend !== 'amd') await fsp.rm(rocmVenvDir(), { recursive: true, force: true });
      await run('install', uv(), ['venv', '--python', '3.12', '--allow-existing', rocmVenvDir()], { cwd: ACE_DIR });
    }],
    ['Installing ROCm PyTorch (a few GB)', async () => {
      const candidates = state.rocm.torchIndex ? [state.rocm.torchIndex] : ROCM_INDEXES;
      let lastErr;
      for (const idx of candidates) {
        try {
          log('manager', `Trying ${idx}`);
          await runUv(['pip', 'install', '--python', py(), 'torch', 'torchvision', 'torchaudio', '--index-url', idx], { cwd: ACE_DIR });
          log('manager', `✓ ROCm PyTorch installed from ${idx}`);
          return;
        } catch (e) { lastErr = e; log('manager', `No usable build at ${idx}, trying the next one`); }
      }
      throw lastErr;
    }],
    ['Installing ACE-Step\'s ROCm requirements', async () => {
      const req = ['requirements-rocm-linux.txt', 'requirements-rocm.txt'].find((f) => fs.existsSync(path.join(ACE_DIR, f)));
      if (!req) throw new Error('This ACE-Step version has no ROCm requirements file. Click Update to get a newer ACE-Step');
      // Leave out local "-e ./folder" entries: they need a build step, and we load them from source instead.
      const lines = (await fsp.readFile(path.join(ACE_DIR, req), 'utf8')).split(/\r?\n/);
      const keep = lines.filter((l) => {
        const t = l.trim();
        return !(/^(-e|--editable)\s/.test(t) || /^(\.|\/|file:)/.test(t) || /^(torch|torchvision|torchaudio)\b/i.test(t));
      });
      const skipped = lines.length - keep.length;
      const filtered = path.join(DATA, 'rocm-requirements.txt');
      await fsp.writeFile(filtered, keep.join('\n'));
      if (skipped) log('manager', `Skipping ${skipped} line(s) from ${req} (PyTorch and local packages are handled separately)`);
      await runUv(['pip', 'install', '--python', py(), '-r', filtered], { cwd: ACE_DIR });
    }],
    ['Checking ACE-Step imports', async () => {
      await run('install', py(), ['-c', 'import acestep; print("ACE-Step package OK:", acestep.__file__)'], { cwd: ACE_DIR, env: rocmEnv() });
    }],
    ['Using the system ROCm runtime inside PyTorch (WSL only)', async () => {
      // AMD's WSL guide: PyTorch's bundled libhsa-runtime64 can't talk to the GPU through WSL; use the one from /opt/rocm.
      if (!IS_WSL) return log('manager', 'Not WSL, nothing to do');
      const sysLib = ['/opt/rocm/lib'].flatMap((d) => { try { return fs.readdirSync(d).filter((n) => /^libhsa-runtime64\.so\.\d/.test(n)).map((n) => path.join(d, n)); } catch { return []; } })
        .sort((a, b) => b.length - a.length || b.localeCompare(a))[0];
      if (!sysLib) { log('manager', '⚠ /opt/rocm/lib/libhsa-runtime64.so.* not found. Install ROCm for WSL first, then click Reinstall.'); return; }
      const loc = await new Promise((resolve) => execFile(py(), ['-c', 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))'], { timeout: 120_000 }, (e, out) => resolve(e ? null : String(out).trim())));
      if (!loc) throw new Error('Couldn\'t find PyTorch\'s lib folder');
      for (const n of fs.readdirSync(loc).filter((n) => /^libhsa-runtime64\.so/.test(n))) await fsp.rm(path.join(loc, n), { force: true });
      await fsp.copyFile(sysLib, path.join(loc, 'libhsa-runtime64.so'));
      log('manager', `✓ PyTorch now uses ${sysLib}`);
    }],
    ['Checking that PyTorch sees the AMD GPU', async () => {
      await run('install', py(), ['-c', 'import torch; ok = torch.cuda.is_available(); print("ROCm/HIP:", torch.version.hip, "| GPU visible:", ok, "|", torch.cuda.get_device_name(0) if ok else "none"); import sys; sys.exit(0 if ok else 3)'], { cwd: ACE_DIR, env: rocmEnv() })
        .catch(() => log('manager', '⚠ PyTorch can\'t see the GPU yet. Check that ROCm drivers work (rocm-smi) and try setting the GFX override for RDNA3 cards.'));
    }],
    ['Reading the GPU size from PyTorch', () => recordTorchGpu(py())],
    ['Recording install', done],
  ];
}

/** The ROCm SDK and PyTorch wheels for native Windows, read from ACE-Step's requirements-rocm.txt (see lib/winrocm.js). */
function windowsRocmWheels(text) {
  if (text === undefined) { try { text = fs.readFileSync(path.join(ACE_DIR, 'requirements-rocm.txt'), 'utf8'); } catch { text = ''; } }
  return parseWindowsRocmWheels(text);
}
/** True when this Python already has a ROCm (HIP) build of PyTorch. */
function torchHasHip(python) {
  return new Promise((resolve) => execFile(python, ['-c', 'import torch; print(torch.version.hip or "")'], { timeout: 120_000, windowsHide: true },
    (e, out) => resolve(!e && Boolean(String(out).trim()))));
}

function rocmEnv() {
  const env = { ACESTEP_LM_BACKEND: 'pt', MIOPEN_FIND_MODE: 'FAST' };
  // ACE-Step and its bundled nano-vllm are loaded straight from source (no build step needed).
  const paths = [ACE_DIR, path.join(ACE_DIR, 'acestep', 'third_parts', 'nano-vllm')].filter((p) => fs.existsSync(p));
  env.PYTHONPATH = [...paths, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter);
  if (state.rocm.gfx) env.HSA_OVERRIDE_GFX_VERSION = state.rocm.gfx;
  if (IS_WSL) env.HSA_ENABLE_DXG_DETECTION = '1'; // needed by older ROCm-on-WSL releases, ignored by newer ones
  // As ACE-Step's start_api_server_rocm.bat: no Triton/inductor compiler on Windows ROCm, and quiet tokenizers.
  if (IS_WIN) Object.assign(env, { TORCH_COMPILE_BACKEND: 'eager', TOKENIZERS_PARALLELISM: 'false' });
  if (state.rocm.device !== '') env.HIP_VISIBLE_DEVICES = state.rocm.device;
  return env;
}


// ---------------------------------------------------------------------------
// Sizing to the GPU: which planner fits, and how a second audio model is held
// ---------------------------------------------------------------------------
const SMALL_GPU_MB = 14 * 1024;  // 12 GB cards and smaller: unload cover art right after use
let gpuCache = { at: 0, info: null };
async function refreshGpu() {
  try { gpuCache = { at: Date.now(), info: await gpuInfo() }; } catch { /* keep the last reading */ }
  // Testing aid (like ACE-Step's MAX_CUDA_VRAM): size everything as if the GPU had this much memory.
  const sim = Number(process.env.ENGINE_SIMULATE_GPU_MB);
  if (sim > 0) gpuCache.info = { ...(gpuCache.info || {}), available: true, simulated: true, gpus: [{ vendor: gpuCache.info?.vendor || 'nvidia', name: `Simulated ${Math.round(sim / 1024)} GB GPU`, memTotalMB: sim, memUsedMB: 0, utilization: 0, tempC: 0 }] };
  return gpuCache.info;
}
/** Total memory (MB) of the GPU that runs the model, or 0 when the engine can't tell (e.g. WSL). */
function modelGpuMB() {
  const g = gpuCache.info;
  if (!g?.available || !g.gpus?.length) return 0;
  const cards = g.gpus.filter((x) => !x.integrated);
  const list = cards.length ? cards : g.gpus;
  const pinned = state.installedBackend === 'amd' && state.rocm.device !== '' ? list.find((x) => String(x.rocmIndex) === state.rocm.device) : null;
  const card = pinned || [...list].sort((a, b) => (b.memTotalMB || 0) - (a.memTotalMB || 0))[0];
  return Number(card?.memTotalMB) || 0;
}
const LM_MODELS = ['acestep-5Hz-lm-0.6B', 'acestep-5Hz-lm-1.7B', 'acestep-5Hz-lm-4B'];
const isAmd = () => state.installedBackend === 'amd';
const DTYPES = ['float32', 'float16', 'bfloat16'];

/**
 * "Best for this GPU": the best-sounding setup that fits the card (lib/fit.js bestSetup), with
 * whatever was picked by hand kept as it is. null when the GPU size is unknown.
 * `env` lets the dashboard preview settings before they're saved.
 */
function autoPlan(env = state.env) {
  const mb = modelGpuMB();
  if (!mb) return null;
  const amd = isAmd();
  const fixed = {};
  if (env.ACESTEP_CONFIG_PATH && env.ACESTEP_CONFIG_PATH !== 'auto') fixed.audioModel = env.ACESTEP_CONFIG_PATH;
  const lm = env.ACESTEP_LM_MODEL_PATH || 'auto';
  if (lm === 'none') fixed.planner = 'none';
  else if (lm !== 'auto') fixed.planner = plannerSize(lm) || '1.7B'; // an unknown planner name: size it like 1.7B
  if (amd && DTYPES.includes(env.MIRAI_ROCM_DTYPE)) fixed.dtype = env.MIRAI_ROCM_DTYPE;
  const mode = env.MIRAI_MEMORY || 'auto';
  if (['save', 'cpu-planner'].includes(mode) || (mode === 'auto' && (state.memLevel || 0) >= 1)) fixed.offload = true;
  if (mode === 'off') fixed.offload = false;
  if (env.MIRAI_INT8 === 'on') fixed.int8 = true;
  const second = ['ACESTEP_CONFIG_PATH2', 'ACESTEP_CONFIG_PATH3'].map((k) => env[k]).filter(Boolean);
  if (second.length && (env.MIRAI_SECOND_MODEL || 'swap') === 'keep') fixed.keptModels = second;
  const plan = bestSetup({ gpuMB: mb, amd, windows: IS_WIN, allowBf16: !state.bf16BadAuto, fixed });
  return {
    ...plan,
    auto: {
      audioModel: !fixed.audioModel, planner: lm === 'auto', dtype: amd && !fixed.dtype, memory: mode === 'auto',
    },
    text: describeSetup(plan, { amd }),
  };
}
/** The audio model the API starts with (Auto resolved). */
function primaryModel() {
  const set = state.env.ACESTEP_CONFIG_PATH || 'auto';
  if (set !== 'auto') return set;
  return autoPlan()?.audioModel || 'acestep-v15-turbo'; // GPU size unknown: ACE-Step's own default
}
/** AMD precision for songs (Auto resolved). */
function songDtype() {
  const set = state.env.MIRAI_ROCM_DTYPE || 'auto';
  if (DTYPES.includes(set)) return set;
  return autoPlan()?.dtype || 'float32';
}

/**
 * The planner (5Hz LM) to run. Auto follows the best-for-this-GPU plan; with the GPU size unknown,
 * ACE-Step picks by itself.
 */
function resolvePlanner() {
  const setting = state.env.ACESTEP_LM_MODEL_PATH || 'auto';
  if (setting === 'none') return { setting, model: null, off: true, why: 'turned off in Model settings' };
  if (setting !== 'auto') return { setting, model: setting, off: false, why: 'picked in Model settings' };
  const plan = autoPlan();
  if (!plan) return { setting, model: null, off: false, why: 'GPU size unknown, so ACE-Step picks by itself' };
  const gb = `${Math.round(modelGpuMB() / 1024)} GB GPU`;
  if (!plan.plannerModel) return { setting, model: null, off: true, why: `${gb}: no room for a planner next to the audio model` };
  return { setting, model: plan.plannerModel, off: false, why: `${gb}, next to ${plan.audioModel.replace('acestep-v15-', '')}` };
}
/** Does the configured setup fit the GPU? (rough, see lib/fit.js) */
function currentFit() {
  const mode = state.env.MIRAI_MEMORY || 'auto';
  const amd = isAmd();
  const plan = autoPlan();
  const mem = memoryEnv();
  return fitEstimate({
    audioModel: primaryModel(),
    keptModels: swapSecond() ? [] : secondModels(),
    planner: trainingMode ? null : resolvePlanner().model,
    dtype: !amd ? 'bfloat16' : trainingMode ? (state.env.MIRAI_TRAIN_DTYPE || 'bfloat16') : songDtype(),
    int8: !trainingMode && state.env.MIRAI_INT8 === 'on',
    offload: mem.ACESTEP_OFFLOAD_TO_CPU === 'true' || ['save', 'cpu-planner'].includes(mode),
    takes: trainingMode ? 1 : plan?.takes || defaultTakes(modelGpuMB()),
    windows: IS_WIN,
    gpuMB: modelGpuMB(),
  });
}
function fitTips(fit) {
  const amd = isAmd();
  const e = state.env;
  const allAuto = (e.ACESTEP_CONFIG_PATH || 'auto') === 'auto' && (e.ACESTEP_LM_MODEL_PATH || 'auto') === 'auto' && (!amd || (e.MIRAI_ROCM_DTYPE || 'auto') === 'auto');
  return fitAdvice(fit, { amd, dtype: amd ? songDtype() : 'bfloat16', planner: resolvePlanner().model, kept: swapSecond() ? [] : secondModels(), auto: allAuto });
}
/** Second (and third) audio model: swap = loaded only when a song asks for it, keep = always loaded. */
const secondModels = () => ['ACESTEP_CONFIG_PATH2', 'ACESTEP_CONFIG_PATH3'].map((k) => state.env[k]).filter(Boolean);
const swapSecond = () => secondModels().length > 0 && (state.env.MIRAI_SECOND_MODEL || 'swap') === 'swap';

/** ACE-Step's own settings as they should reach the model: the saved ones, resolved for this GPU. */
function aceEnv() {
  const out = {};
  for (const [k, v] of Object.entries(state.env)) if (!k.startsWith('MIRAI_') && v !== '') out[k] = v;
  out.ACESTEP_CONFIG_PATH = primaryModel();
  const planner = resolvePlanner();
  delete out.ACESTEP_LM_MODEL_PATH;
  if (planner.off) out.ACESTEP_INIT_LLM = 'false';
  else if (planner.model) out.ACESTEP_LM_MODEL_PATH = planner.model;
  if (swapSecond()) {
    // ACE-Step swaps the requested model in on demand; that's only safe with one worker of each kind.
    delete out.ACESTEP_CONFIG_PATH2; delete out.ACESTEP_CONFIG_PATH3;
    Object.assign(out, { ACESTEP_ON_DEMAND_MODEL_LOAD: 'true', ACESTEP_QUEUE_WORKERS: '1', ACESTEP_API_WORKERS: '1' });
  }
  return out;
}

// ---------------------------------------------------------------------------
// Supervised processes: the REST API and (optionally) the Gradio UI
// ---------------------------------------------------------------------------
const procs = {
  api: { name: 'api', args: ['run', 'acestep-api'], status: 'stopped', restarts: 0 },
  ui: { name: 'ui', args: ['run', 'acestep'], status: 'stopped', restarts: 0 },
  img: { name: 'img', args: [], status: 'stopped', restarts: 0 },
  vid: { name: 'vid', args: [], status: 'stopped', restarts: 0 },
  // Not part of ACE-Step: they run without it and have their own folders under engine-data.
  llm: { name: 'llm', args: [], status: 'stopped', restarts: 0, standalone: true },
  webui: { name: 'webui', args: [], status: 'stopped', restarts: 0, standalone: true },
};
const portOf = (p) => (p.name === 'api' ? Number(state.env.ACESTEP_API_PORT || 8001) : p.name === 'img' ? Number(state.image.port) : p.name === 'vid' ? Number(state.video.port)
  : p.name === 'llm' ? Number(state.llm.port) || OLLAMA_PORT : p.name === 'webui' ? Number(state.webui.port) || WEBUI_PORT : state.uiPort);
const PROC_LABEL = { api: 'ACE-Step API', ui: 'ACE-Step web UI', img: 'the cover-art model', vid: 'the video-clip model', llm: 'Ollama (chat models)', webui: 'Open WebUI' };
const HEALTH_PATH = { ui: '/', llm: '/api/version', webui: '/health' };

function launchCommand(p) {
  if (p.name === 'llm') return { cmd: ollamaBin(), args: ['serve'] };
  if (p.name === 'webui') return { cmd: webuiBin(), args: ['serve', '--host', '0.0.0.0', '--port', String(portOf(p))] };
  if (p.name === 'img') return { cmd: envPython(), args: [IMAGE_SCRIPT] };
  if (p.name === 'vid') return { cmd: envPython(), args: [VIDEO_SCRIPT] };
  if (state.installedBackend === 'amd') {
    // Never `uv run` here: it would swap ROCm PyTorch for CUDA PyTorch.
    const args = p.name === 'api' ? ['acestep/api_server.py'] : ['-m', 'acestep.acestep_v15_pipeline', '--port', String(state.uiPort)];
    return { cmd: rocmPython(), args };
  }
  return { cmd: findUv(), args: p.args };
}

/**
 * GPU memory mode → ACE-Step flags.
 *  auto: ACE-Step decides (it offloads idle parts to RAM on GPUs under 20 GB)
 *  save: keep the music model and planner in RAM until they're needed (slower, fits 8–12 GB cards)
 *  off:  keep everything on the GPU (fastest, needs lots of VRAM)
 */
// In Auto mode the engine steps down by itself each time the GPU runs out of memory:
const MEM_LEVELS = [
  { name: 'GPU', note: 'everything on the GPU when needed (ACE-Step defaults)', env: {} },
  { name: 'GPU + RAM', note: 'models wait in system RAM and move to the GPU only while they work',
    env: { ACESTEP_OFFLOAD_TO_CPU: 'true', ACESTEP_OFFLOAD_DIT_TO_CPU: 'true', ACESTEP_LM_OFFLOAD_TO_CPU: 'true' } },
  { name: 'GPU + CPU planner', note: 'the planner (LM) runs on the CPU, the GPU only makes the audio',
    env: { ACESTEP_OFFLOAD_TO_CPU: 'true', ACESTEP_OFFLOAD_DIT_TO_CPU: 'true', ACESTEP_LM_DEVICE: 'cpu', ACESTEP_LM_BACKEND: 'pt' } },
  { name: 'CPU only', note: 'no GPU at all: always works, but a song takes many minutes',
    env: { ACESTEP_DEVICE: 'cpu', ACESTEP_LM_DEVICE: 'cpu', ACESTEP_LM_BACKEND: 'pt' } },
];
let trainingMode = false; // while a style trains: no RAM offload (ACE-Step's training prep mixes up CPU/GPU tensors with it) and no planner
function memoryEnv() {
  const env = { PYTORCH_CUDA_ALLOC_CONF: 'expandable_segments:True', PYTORCH_HIP_ALLOC_CONF: 'expandable_segments:True' };
  if (trainingMode) {
    Object.assign(env, { ACESTEP_OFFLOAD_TO_CPU: 'false', ACESTEP_OFFLOAD_DIT_TO_CPU: 'false', ACESTEP_LM_OFFLOAD_TO_CPU: 'false', ACESTEP_INIT_LLM: 'false' });
    // Training in float16 overflows (loss becomes NaN); bfloat16 has float32's range at float16's size.
    if (state.installedBackend === 'amd') { env.ACESTEP_ROCM_DTYPE = ['float32', 'bfloat16', 'float16'].includes(state.env.MIRAI_TRAIN_DTYPE) ? state.env.MIRAI_TRAIN_DTYPE : 'bfloat16'; env.ACESTEP_USE_FLASH_ATTENTION = 'false'; }
    env.MIRAI_INT8 = 'off'; // LoRA training needs the full-precision weights
    if ((state.env.MIRAI_ATTN || 'auto') === 'safe' || ((state.env.MIRAI_ATTN || 'auto') === 'auto' && state.attnSafeAuto)) env.MIRAI_ATTN = 'safe';
    return env;
  }
  const mode = state.env.MIRAI_MEMORY || 'auto';
  if (mode === 'auto') Object.assign(env, MEM_LEVELS[Math.min(Math.max(state.memLevel || 0, autoPlan()?.offload ? 1 : 0), 1)].env);
  if (mode === 'cpu-planner') Object.assign(env, MEM_LEVELS[2].env);
  if (mode === 'cpu') Object.assign(env, MEM_LEVELS[3].env);
  if (mode === 'save') Object.assign(env, MEM_LEVELS[1].env);
  // Audio decode (VAE): on AMD a GPU decode can produce NaN = silent songs; the CPU is slower but always right.
  const vae = state.env.MIRAI_VAE || 'auto';
  if (vae === 'cpu' || (vae === 'auto' && state.vaeCpuAuto)) env.ACESTEP_VAE_ON_CPU = '1';
  if (vae === 'gpu') env.ACESTEP_VAE_ON_CPU = '0';
  if (state.installedBackend === 'amd') {
    env.ACESTEP_ROCM_DTYPE = songDtype();
    env.ACESTEP_USE_FLASH_ATTENTION = 'false'; // the flash-attn package isn't reliable on consumer Radeon cards
  }
  // Attention: "safe" turns off PyTorch's fused kernels (garbage/static on some ROCm GPUs) via pyhooks/sitecustomize.py
  const attn = state.env.MIRAI_ATTN || 'auto';
  if (attn === 'safe' || (attn === 'auto' && state.attnSafeAuto)) { env.MIRAI_ATTN = 'safe'; env.ACESTEP_USE_FLASH_ATTENTION = 'false'; }
  if (mode === 'off') Object.assign(env, { ACESTEP_OFFLOAD_TO_CPU: 'false', ACESTEP_OFFLOAD_DIT_TO_CPU: 'false', ACESTEP_LM_OFFLOAD_TO_CPU: 'false' });
  return env;
}

// Out-of-memory errors from ACE-Step, surfaced on the dashboard with a fix.
let lastOom = 0;
let lastOomText = '';
let oomStepAt = 0;
/** GPU ran out: in Auto mode, move more of the model to RAM/CPU and restart it. */
function onGpuOom() {
  if (activeTraining()) { // restarting would kill the training; the training job reports the error itself
    if (Date.now() - oomStepAt > 20_000) { oomStepAt = Date.now(); log('manager', '⚠ The GPU ran out of memory during style training. Training needs more memory than making songs: in Mirai Music tick “Cut into one-minute pieces”, use Detail Medium, or try AMD precision float16 or a GPU with more memory.'); }
    return;
  }
  if (Date.now() - oomStepAt < 20_000) return; // one step per incident (the traceback is many lines)
  // A chat model (Ollama) on the GPU: unload it before anything else. The next chat loads it again.
  if (llmInfo.loaded.some((m) => m.vramMB > 0) && state.llm.shareGpu !== 'never') {
    oomStepAt = Date.now();
    log('manager', '⚠ The GPU ran out of memory while a chat model was loaded. Unloading the chat model; Mirai Music retries the song.');
    llmUnload().catch(() => {});
    return;
  }
  // A loaded video-clip model (idle) holds GPU memory too: free it first.
  if (procs.vid.child && !videoBusy) {
    oomStepAt = Date.now();
    log('manager', '⚠ The GPU ran out of memory while the video-clip model was loaded. Unloading it; Mirai Music retries the song.');
    stop(procs.vid).catch(() => {});
    return;
  }
  // The cover-art model can hold several GB for minutes after a cover. Free it before slowing the music model down.
  if (procs.img.child) {
    oomStepAt = Date.now();
    log('manager', '⚠ The GPU ran out of memory while the cover-art model was loaded. Unloading cover art to make room; Mirai Music retries the song. The music model keeps its current mode.');
    stop(procs.img).catch(() => {});
    return;
  }
  if ((state.env.MIRAI_MEMORY || 'auto') !== 'auto') return;
  const level = state.memLevel || 0;
  // Auto only goes as far as "GPU + RAM". The CPU modes load the whole server and are only used when picked by hand.
  if (level >= 1) {
    oomStepAt = Date.now();
    log('manager', '⚠ The GPU ran out of memory again, even with models waiting in RAM.' + (lastOomText ? oomHint(lastOomText) : '') + ' Stopping the model instead of moving it to the CPU (that can overload the whole server). Pick a smaller model or LM 0.6B, or AMD precision float16.');
    stop(procs.api).catch(() => {});
    return;
  }
  oomStepAt = Date.now();
  state.memLevel = level + 1;
  saveState();
  const L = MEM_LEVELS[state.memLevel];
  log('manager', `⚠ The GPU ran out of memory. Switching to “${L.name}” mode (${L.note}) and restarting the model. Songs that failed will be retried by Mirai Music.`);
  setTimeout(async () => {
    try { await stop(procs.api); procs.api.restarts = 0; await cleanStart(procs.api); } catch (e) { log('manager', `Restart failed: ${e.message}`); }
  }, 1500);
}
let lastRamKill = 0;

const cpuBudget = () => Math.max(1, Math.floor(os.cpus().length * (Number(process.env.ENGINE_CPU_SHARE) || 0.5)));

function processEnv(p) {
  if (p.standalone) return standaloneEnv(p);
  const env = { ...process.env, ...(state.installedBackend === 'amd' ? rocmEnv() : {}) };
  for (const k of [...Object.keys(state.env), ...DERIVED_ENV]) delete env[k];
  for (const [k, v] of Object.entries(state.env)) if (k.startsWith('MIRAI_') && v !== '') env[k] = v;
  Object.assign(env, aceEnv(), memoryEnv());
  env.PYTHONPATH = [PYHOOKS_DIR, env.PYTHONPATH].filter(Boolean).join(path.delimiter);
  // Show the model's own progress lines as they happen: Python holds back print() output in a buffer
  // when it isn't writing to a terminal, so a long load looked silent on the dashboard.
  env.PYTHONUNBUFFERED = '1';
  if (fs.existsSync(path.join(FFMPEG_DIR, 'ffmpeg'))) env.PATH = [FFMPEG_DIR, env.PATH].filter(Boolean).join(path.delimiter);
  // torchaudio.save needs torchcodec on recent versions (missing on ROCm): fall back to soundfile (pyhooks/sitecustomize.py)
  if (p.name === 'api' || p.name === 'ui') { env.MIRAI_SAFE_AUDIO_SAVE = '1'; env.MIRAI_ACE_FIXES = '1'; }
  // Never let the model take every CPU core: leave room for the OS, Hexaris and other apps.
  const threads = String(Math.max(1, Math.min(cpuBudget(), os.cpus().length - 2)));
  for (const k of ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'TORCH_NUM_THREADS']) env[k] = threads;
  if (p.name === 'ui') {
    env.GRADIO_SERVER_NAME = '0.0.0.0';
    env.GRADIO_SERVER_PORT = String(state.uiPort);
  }
  if (p.name === 'img') {
    env.IMG_MODEL = state.image.model;
    env.IMG_PORT = String(state.image.port);
    env.IMG_LOW_VRAM = state.image.lowVram;
    env.IMG_IDLE_MIN = String(state.image.idleMinutes);
  }
  if (p.name === 'vid') {
    env.VID_MODEL = state.video.model;
    env.VID_PORT = String(state.video.port);
    env.VID_TIER = state.video.tier;
    env.VID_IDLE_MIN = String(state.video.idleMinutes);
    env.VID_OUT = VIDEO_DIR;
    if (process.env.VID_DTYPE) env.VID_DTYPE = process.env.VID_DTYPE;
  }
  env.PYTHONUNBUFFERED = '1';
  return env;
}

function start(p, { fromJob = false } = {}) {
  if (p.standalone) {
    if (p.name === 'llm' && !ollamaBin()) throw httpError(400, 'Ollama is not installed yet. Click Install Ollama first');
    if (p.name === 'webui' && !webuiInstalled()) throw httpError(400, 'Open WebUI is not installed yet. Click Install Open WebUI first');
  } else if (!isInstalled()) throw httpError(400, 'ACE-Step is not installed yet — run Install first');
  if (!p.standalone && state.installedBackend !== effectiveBackend()) {
    throw httpError(400, `ACE-Step is installed for ${state.installedBackend.toUpperCase()} but this machine needs ${effectiveBackend().toUpperCase()}. Click Reinstall first`);
  }
  if (!fromJob && !p.standalone && job?.status === 'running') throw httpError(409, `Wait for “${job.name}” to finish`);
  if (p.child) throw httpError(409, `${p.name} is already running`);
  const { cmd, args } = launchCommand(p);
  if (!cmd || !fs.existsSync(cmd) && !which(cmd)) throw httpError(400, 'Python environment not found. Run Install first');
  p.wanted = true;
  p.status = 'starting';
  p.startedAt = Date.now();
  p.spillWarned = false;
  p.lastError = null;
  log('manager', `Starting ${PROC_LABEL[p.name] || p.name} on port ${portOf(p)}…`);
  const childEnv = processEnv(p);
  if (p.name === 'api') p.keyUsed = childEnv.ACESTEP_API_KEY || '';
  const cwd = p.name === 'llm' ? OLLAMA_DIR : p.name === 'webui' ? WEBUI_DIR : ACE_DIR;
  const child = spawn(cmd, args, { cwd, env: childEnv, detached: !IS_WIN, windowsHide: true });
  p.child = child;
  p.pid = child.pid;
  // If RAM runs out, let the kernel pick the model process instead of the engine, so the
  // dashboard (and your sign-in) survive and we can restart the model.
  if (process.platform === 'linux' && child.pid) try { fs.writeFileSync(`/proc/${child.pid}/oom_score_adj`, '900'); } catch { /* not allowed: fine */ }
  // Lower priority than everything else, so the server stays responsive while songs generate.
  if (child.pid) try { os.setPriority(child.pid, 15); } catch { /* fine */ }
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
    if (signal === 'SIGKILL' || code === 137) {
      const m = memoryInfo();
      p.lastError = `was killed by the system (SIGKILL), almost always because it ran out of RAM. Free now: ${(m.availableMB / 1024).toFixed(1)} GB` +
        (m.limitMB ? `, service limit ${(m.limitMB / 1024).toFixed(1)} GB` : '');
      lastOom = Date.now(); lastRamKill = Date.now();
    }
    log('manager', `${p.name} ${p.lastError}`);
    if (state.autoRestart) {
      if (uptime > 5 * 60_000) p.restarts = 0; // it ran fine for a while; reset backoff
      const delay = Math.min(60_000, 5000 * 2 ** p.restarts);
      p.restarts += 1;
      log('manager', `Restarting ${p.name} in ${Math.round(delay / 1000)}s (attempt ${p.restarts})`);
      p.restartTimer = setTimeout(() => { p.restartTimer = null; if (p.wanted && !p.child) cleanStart(p).catch((e) => log('manager', e.message)); }, delay);
    }
  });
  watchHealth(p);
}

function watchHealth(p) {
  clearInterval(p.healthTimer);
  p.healthTimer = setInterval(async () => {
    if (!p.child) return clearInterval(p.healthTimer);
    const ok = await probe(`http://127.0.0.1:${portOf(p)}${HEALTH_PATH[p.name] || '/health'}`);
    if (ok && p.status !== 'running') { p.status = 'running'; log('manager', `${p.name} is ready ✓`); }
    if (!ok && p.status === 'running') p.status = 'starting';
  }, 2000);
}

async function probe(url) {
  try { const r = await fetch(url, { signal: AbortSignal.timeout(1500) }); return r.ok; } catch { return false; }
}

// ---------------------------------------------------------------------------
// Cover-art jobs: one at a time; the image server is started on demand.
// ---------------------------------------------------------------------------
const imageQueue = []; // { id, status, request, result, error, createdAt, finishedAt }
const imageInfo = { loaded: false, loading: false };
let imageBusy = false;

async function imageHealth() {
  try {
    const r = await fetch(`http://127.0.0.1:${state.image.port}/health`, { signal: AbortSignal.timeout(2000) });
    if (!r.ok) return null;
    const j = await r.json();
    Object.assign(imageInfo, j);
    return j;
  } catch { return null; }
}
setInterval(() => { if (procs.img.child) imageHealth(); }, 5000).unref();

async function imageGenerate(request) {
  const r = await fetch(`http://127.0.0.1:${state.image.port}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(request),
    signal: AbortSignal.timeout(60 * 60_000), // first run downloads ~7 GB
  });
  const out = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(out.error || `Cover-art server returned ${r.status}`);
  return out;
}
/** The same request at most 768 px on the long side (same shape), in low-VRAM mode, one image at a time. */
function smallerImage(req) {
  const w = Number(req.width) || 1024, h = Number(req.height) || 1024;
  const k = Math.min(1, 768 / Math.max(w, h));
  const r8 = (v) => Math.max(256, Math.round((v * k) / 8) * 8);
  return { ...req, width: r8(w), height: r8(h), low_vram: true };
}

async function runImageQueue() {
  if (imageBusy) return;
  imageBusy = true;
  try {
    for (;;) {
      const j = imageQueue.find((x) => x.status === 'queued');
      if (!j) break;
      j.status = 'running';
      j.startedAt = Date.now();
      try {
        if (!procs.img.child) {
          log('manager', 'Starting the cover-art model for a new request…');
          start(procs.img, { fromJob: true });
        }
        // The server itself starts quickly; the model loads (or downloads) on the first image.
        const t0 = Date.now();
        while (!(await imageHealth())) {
          if (!procs.img.child && !procs.img.restartTimer) throw new Error(procs.img.lastError ? `Cover-art server stopped: ${procs.img.lastError}` : 'Cover-art server stopped. Check the engine log');
          if (Date.now() - t0 > 3 * 60_000) throw new Error('The cover-art server didn\'t start. Check the engine log');
          await new Promise((r) => setTimeout(r, 1500));
        }
        log('manager', `Making ${j.request.count || 1} cover image(s)…`);
        let out;
        try { out = await imageGenerate(j.request); }
        catch (err) {
          if (!/out of memory/i.test(err.message)) throw err;
          // Out of GPU memory (often next to the music model): once more, smaller and with the image
          // model kept in system RAM, moving each part to the GPU only while it works.
          const retry = smallerImage(j.request);
          log('manager', `Cover art ran out of GPU memory. Trying again at ${retry.width}×${retry.height} in low-VRAM mode…`);
          out = await imageGenerate(retry);
          out.retried = { width: retry.width, height: retry.height, lowVram: true };
        }
        j.result = out;
        j.status = 'done';
        log('manager', `✓ Cover image(s) ready in ${Math.round((Date.now() - j.startedAt) / 1000)}s`);
      } catch (err) {
        j.status = 'failed';
        j.error = err.message;
        log('manager', `✕ Cover art failed: ${err.message}`);
      }
      j.finishedAt = Date.now();
    }
  } finally {
    imageBusy = false;
    scheduleImageUnload();
    // Forget finished jobs after an hour (results are fetched within seconds normally).
    const cutoff = Date.now() - 3600_000;
    for (let i = imageQueue.length - 1; i >= 0; i--) if (imageQueue[i].finishedAt && imageQueue[i].finishedAt < cutoff) imageQueue.splice(i, 1);
  }
}

/**
 * Give the GPU back to the music model after a cover, when the two don't fit on the card together:
 *  - 12 GB cards and smaller: a minute after the last cover;
 *  - bigger cards whose music setup leaves no room for the cover-art model (e.g. XL SFT + planner
 *    1.7B on 24 GB): a few seconds after. Keeping it loaded for its idle time would overfill the card,
 *    and on Windows the overflow silently goes to system RAM: RAM fills up and every song crawls.
 * The next cover loads it again (it's a quick load from disk once downloaded).
 */
let imageUnloadTimer = null;
function coverArtSharesGpu() {
  return coverArtFits(currentFit());
}
function scheduleImageUnload() {
  clearTimeout(imageUnloadTimer);
  const mb = modelGpuMB();
  const small = state.image.lowVram === 'on' || (state.image.lowVram !== 'off' && mb > 0 && mb < SMALL_GPU_MB);
  const crowded = !small && state.image.lowVram !== 'off' && !coverArtSharesGpu();
  if ((!small && !crowded) || !procs.img.child) return;
  imageUnloadTimer = setTimeout(() => {
    if (!procs.img.child || imageBusy || imageQueue.some((x) => x.status === 'queued')) return;
    if (small) log('manager', 'Unloading the cover-art model to give the GPU back to the music model (small GPU).');
    else {
      const fit = currentFit();
      log('manager', `Unloading the cover-art model: the music setup (${fit.needGB} GB) and cover art (about ${COVER_ART_GB} GB) don't fit on the ${fit.haveGB} GB card together, and keeping both would spill into system RAM.`);
    }
    stop(procs.img).catch(() => {});
  }, small ? 60_000 : 5_000);
  imageUnloadTimer.unref?.();
}

// ---------------------------------------------------------------------------
// Animated music-video clips (Wan 2.2 TI2V-5B): one clip at a time, the clip server is started
// on demand. On cards where it can't share the GPU with the music model, the music model waits
// (after the song it's making) and comes back when the clips are done.
// ---------------------------------------------------------------------------
const videoQueue = []; // { id, status, quality, aspect, prompt, seed, input, output, result, error, progress, createdAt, startedAt, finishedAt }
const videoInfo = { loaded: false, loading: false, tier: null, progress: null };
let videoBusy = false;
let videoWaiting = null;        // what the queue is waiting for, in words
let musicPausedForVideo = false;
let musicResumeTimer = null;

async function videoHealth() {
  try {
    const r = await fetch(`http://127.0.0.1:${state.video.port}/health`, { signal: AbortSignal.timeout(2000) });
    if (!r.ok) return null;
    const j = await r.json();
    Object.assign(videoInfo, j);
    return j;
  } catch { return null; }
}
setInterval(() => { if (procs.vid.child || (VIDEO_EXTERNAL && videoBusy)) videoHealth(); }, 3000).unref();

function videoStatus() {
  const mb = modelGpuMB();
  const tier = pickTier(mb, state.video.tier);
  const est = videoEstimates({ mb, vendor: gpuCache.info?.vendor, tier, timings: state.video.timings || {}, ramTotalMB: memoryInfo().totalMB });
  const running = videoQueue.find((j) => j.status === 'running');
  return {
    enabled: state.video.enabled, installed: Boolean(state.video.installed || VIDEO_EXTERNAL), model: state.video.model,
    tierSetting: state.video.tier, ...est,
    pausesMusic: shouldPauseMusic(mb, state.video.pauseMusic),
    proc: procView(procs.vid), loaded: Boolean(videoInfo.loaded), loading: Boolean(videoInfo.loading),
    busy: videoBusy, waiting: videoWaiting, musicPaused: musicPausedForVideo,
    queued: videoQueue.filter((j) => j.status === 'queued').length,
    running: running ? { id: running.id, progress: running.progress ?? null } : null,
  };
}

async function aceIdle() {
  if (!procs.api.child || procs.api.status !== 'running') return true;
  try {
    const s = await aceApi('GET', '/v1/stats', null, 5000);
    const jobs = s.jobs || {};
    return !(Number(jobs.queued) || 0) && !(Number(jobs.running) || 0);
  } catch { return true; }
}

async function videoGenerate(request) {
  const r = await fetch(`http://127.0.0.1:${state.video.port}/generate`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
    signal: AbortSignal.timeout(3 * 60 * 60_000), // the first clip downloads ~30 GB
  });
  const out = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(out.error || `Video-clip server returned ${r.status}`);
  return out;
}

async function ensureVideoServer() {
  if (VIDEO_EXTERNAL) { if (!(await videoHealth())) throw new Error('The test clip server is not running'); return; }
  if (!procs.vid.child) { log('manager', 'Starting the video-clip model…'); start(procs.vid, { fromJob: true }); }
  const t0 = Date.now();
  while (!(await videoHealth())) {
    if (!procs.vid.child && !procs.vid.restartTimer) throw new Error(procs.vid.lastError ? `Video-clip server stopped: ${procs.vid.lastError}` : 'Video-clip server stopped. Check the engine log');
    if (Date.now() - t0 > 3 * 60_000) throw new Error('The video-clip server didn\'t start. Check the engine log');
    await sleep(1500);
  }
}

async function runVideoQueue() {
  if (videoBusy) return;
  videoBusy = true;
  clearTimeout(musicResumeTimer);
  try {
    for (;;) {
      const j = videoQueue.find((x) => x.status === 'queued');
      if (!j) break;
      // Style training needs the whole GPU: clips wait for it.
      while (activeTraining()) { videoWaiting = 'waiting for a style to finish training'; await sleep(5000); }
      const mb = modelGpuMB();
      const tier = pickTier(mb, state.video.tier);
      if (shouldPauseMusic(mb, state.video.pauseMusic) && procs.api.child && !musicPausedForVideo) {
        videoWaiting = 'waiting for the song being made to finish';
        const t0 = Date.now();
        while (!activeTraining() && !(await aceIdle()) && Date.now() - t0 < 60 * 60_000) await sleep(3000);
        if (activeTraining()) continue; // a style started training meanwhile: it goes first
        log('manager', 'Pausing the music model while video clips are made (this GPU can\'t hold both). It comes back when the clips are done.');
        musicPausedForVideo = true;
        await stop(procs.api);
      }
      if (procs.img.child) { log('manager', 'Stopping the cover-art model to make room for video clips'); await stop(procs.img); }
      await llmYield('to make room for video clips', { force: true }).catch(() => {});
      if (j.status !== 'queued') continue; // cancelled while waiting
      videoWaiting = null;
      j.status = 'running';
      j.startedAt = Date.now();
      j.progress = 0;
      const tick = setInterval(() => { if (videoInfo.progress != null) j.progress = videoInfo.progress; }, 1000);
      try {
        await ensureVideoServer();
        const base = clipRequest(j.quality, j.aspect);
        const req = { ...base, image: j.input, prompt: j.prompt, seed: j.seed, output: j.output, tier };
        log('manager', `Making a ${base.width}×${base.height} video clip (${QUALITIES[base.quality].label}, ${tier} mode)…`);
        let out;
        try { out = await videoGenerate(req); }
        catch (err) {
          if (!/out of memory/i.test(err.message) || (tier === 'low' && base.quality === 'fast')) throw err;
          // Once more in the slowest, smallest setup: model streamed from RAM, Fast size.
          const small = clipRequest('fast', j.aspect);
          log('manager', `The video clip ran out of GPU memory. Trying again at ${small.width}×${small.height}, streaming the model from RAM…`);
          out = await videoGenerate({ ...req, ...small, tier: 'low' });
          out.retried = { quality: 'fast', tier: 'low' };
        }
        if (!out.retried && out.seconds) { recordTiming(state.video.timings, `${out.tier || tier}:${base.quality}:${j.aspect}`, out.seconds, out.peakMB); saveState(); }
        j.result = { seconds: out.seconds, width: out.width, height: out.height, frames: out.frames, fps: out.fps, tier: out.tier, seed: out.seed, retried: out.retried || null };
        if (out.file && path.resolve(out.file) !== path.resolve(j.output) && fs.existsSync(out.file)) await fsp.rename(out.file, j.output);
        if (!fs.existsSync(j.output)) throw new Error('The clip server finished but no video file was written');
        j.status = 'done';
        j.progress = 1;
        log('manager', `✓ Video clip ready in ${Math.round((Date.now() - j.startedAt) / 1000)}s`);
      } catch (err) {
        j.status = 'failed';
        j.error = err.message;
        log('manager', `✕ Video clip failed: ${err.message}`);
      } finally {
        clearInterval(tick);
        fs.rm(j.input, { force: true }, () => {});
      }
      j.finishedAt = Date.now();
    }
  } finally {
    videoBusy = false;
    videoWaiting = null;
    // Give Mirai Music a moment to send the next batch before bringing the music model back.
    if (musicPausedForVideo) musicResumeTimer = setTimeout(resumeMusicAfterVideo, VIDEO_EXTERNAL ? 500 : 15_000);
    const cutoff = Date.now() - 2 * 3600_000;
    for (let i = videoQueue.length - 1; i >= 0; i--) {
      const x = videoQueue[i];
      if (x.finishedAt && x.finishedAt < cutoff) { fs.rm(x.output, { force: true }, () => {}); videoQueue.splice(i, 1); }
    }
  }
}

async function resumeMusicAfterVideo() {
  if (videoBusy || videoQueue.some((x) => x.status === 'queued') || !musicPausedForVideo) return;
  musicPausedForVideo = false;
  // The clip model shares the GPU (and ~25 GB of RAM) with nothing else now: unload it first.
  if (procs.vid.child) await stop(procs.vid);
  if (procs.api.child) return;
  log('manager', 'Video clips done. Starting the music model again.');
  procs.api.restarts = 0;
  try { await cleanStart(procs.api); } catch (e) { log('manager', `Couldn't restart the music model: ${e.message}`); }
}

const VIDEO_UPLOAD_MAX = 25 * 1024 * 1024;
async function handleVideo(req, url, res, send) {
  if (url.pathname === '/video/clips' && req.method === 'POST') {
    if (!state.video.enabled) throw httpError(400, 'Animated clips are turned off in the engine settings');
    if (!VIDEO_EXTERNAL && !isInstalled()) throw httpError(400, 'Install ACE-Step on the engine first (video clips use the same Python environment)');
    if (!VIDEO_EXTERNAL && !state.video.installed) throw httpError(400, 'Animated-clip support isn\'t installed on the engine yet. Click Install in the engine\'s Video clips section');
    const q = url.searchParams;
    const quality = QUALITIES[q.get('quality')] ? q.get('quality') : 'fast';
    const aspect = ['16:9', '9:16', '1:1'].includes(q.get('aspect')) ? q.get('aspect') : '16:9';
    const id = randomBytes(8).toString('hex');
    await fsp.mkdir(path.join(VIDEO_DIR, 'in'), { recursive: true });
    const input = path.join(VIDEO_DIR, 'in', `${id}.img`);
    let size = 0;
    await new Promise((resolve, reject) => {
      const w = fs.createWriteStream(input);
      req.on('data', (c) => { size += c.length; if (size > VIDEO_UPLOAD_MAX) { req.destroy(); w.destroy(); reject(httpError(413, 'Picture too large (25 MB at most)')); } });
      req.pipe(w); w.on('finish', resolve); w.on('error', reject); req.on('error', reject);
    });
    if (!size) { fs.rm(input, { force: true }, () => {}); throw httpError(400, 'Send the picture as the request body'); }
    const seed = q.get('seed') !== null && q.get('seed') !== '' && Number.isFinite(Number(q.get('seed'))) ? Math.floor(Number(q.get('seed'))) : null;
    const j = {
      id, status: 'queued', quality, aspect, prompt: String(q.get('prompt') || '').slice(0, 1500), seed,
      input, output: path.join(VIDEO_DIR, `${id}.mp4`), createdAt: Date.now(), progress: null,
    };
    videoQueue.push(j);
    runVideoQueue();
    send(201, { jobId: id, position: videoQueue.filter((x) => x.status === 'queued').length, estimate: videoStatus().qualities[quality] });
    return true;
  }
  const m = /^\/video\/jobs\/([a-f0-9]{16})(\/file)?$/.exec(url.pathname);
  if (m && req.method === 'GET') {
    const j = videoQueue.find((x) => x.id === m[1]);
    if (!j) { send(404, { error: 'No such clip (finished clips are kept for two hours)' }); return true; }
    if (m[2]) {
      if (j.status !== 'done' || !fs.existsSync(j.output)) { send(409, { error: 'The clip isn\'t ready' }); return true; }
      const st = fs.statSync(j.output);
      res.writeHead(200, { 'Content-Type': 'video/mp4', 'Content-Length': st.size, 'Access-Control-Allow-Origin': '*' });
      fs.createReadStream(j.output).pipe(res);
      return true;
    }
    const position = j.status === 'queued' ? videoQueue.filter((x) => x.status === 'queued').indexOf(j) + 1 : 0;
    send(200, { id: j.id, status: j.status, error: j.error || null, position, progress: j.progress, waiting: j.status === 'queued' ? videoWaiting : null, quality: j.quality, aspect: j.aspect, ...(j.result || {}) });
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Local chat models (Ollama) and Open WebUI. Ollama is downloaded as its portable package into
// engine-data/ollama (no installer, no root) and supervised like the music model. It listens on
// 127.0.0.1; Mirai Music and other apps reach it through the engine (/llm/v1, OpenAI-style, with
// the engine token). Open WebUI gets its own Python environment (uv) and talks to that Ollama.
// The chat model shares the GPU with the music model: it gives the GPU back when the music model,
// a style or video clips need it, and on cards where they don't fit together Ollama puts part of
// the chat model in system RAM by itself.
// ---------------------------------------------------------------------------
const managedOllama = () => path.join(OLLAMA_DIR, ollamaBinRel());
const ollamaBin = () => (fs.existsSync(managedOllama()) ? managedOllama() : which('ollama'));
const webuiPython = () => path.join(WEBUI_DIR, 'venv', IS_WIN ? 'Scripts/python.exe' : 'bin/python');
const webuiBin = () => path.join(WEBUI_DIR, 'venv', IS_WIN ? 'Scripts/open-webui.exe' : 'bin/open-webui');
const webuiInstalled = () => fs.existsSync(webuiBin());
const modelName = (n) => { try { return cleanModelName(n); } catch (e) { throw httpError(400, e.message); } };
const llmUrl = () => `http://127.0.0.1:${portOf(procs.llm)}`;
const llmInfo = { up: false, external: false, version: '', loaded: [], checkedAt: 0, busyWarned: 0 };
const llmPulls = new Map(); // name → { name, status, percent, completed, total, error, startedAt, finishedAt }
let llmJob = null;          // Ollama / Open WebUI installs run beside the music model's jobs, not in their way

/**
 * Ollama's log, line by line: when a model doesn't start on a Radeon through ROCm (the GPU never
 * answers: a load timeout at 0%, or GPU discovery failing), switch the chat models to Vulkan and
 * restart Ollama. Ollama's Linux ROCm libraries are ROCm 7 and hang on an older kernel driver.
 */
let llmSwitching = false;
function llmWatch(line) {
  const t = ollamaTrouble(line);
  if (!t) return;
  const route = chatBackend(state.llm, effectiveBackend());
  const stuck = t.kind === 'gpu-discovery' || (t.kind === 'load-timeout' && (t.progress == null || t.progress < 0.05));
  if (route === 'rocm' && (state.llm.gpuBackend || 'auto') === 'auto' && stuck && !llmSwitching) {
    llmSwitching = true;
    state.llm.autoBackend = 'vulkan';
    saveState();
    log('manager', `⚠ The chat model didn't start on the Radeon through ROCm (${t.kind === 'gpu-discovery' ? 'the GPU wasn\'t found' : 'the GPU never answered'}). This usually means the kernel driver is older than the ROCm 7 that Ollama brings. Switching chat models to Vulkan and restarting Ollama; send the message again in a moment. (Settings → GPU backend changes this.)`);
    (async () => { await stop(procs.llm); procs.llm.restarts = 0; await cleanStart(procs.llm); })()
      .catch((e) => log('manager', `Ollama restart failed: ${e.message}`)).finally(() => { llmSwitching = false; });
    return;
  }
  if (t.kind === 'load-timeout') {
    log('manager', t.progress != null && t.progress >= 0.05
      ? `⚠ A chat model took longer than ${state.llm.loadMinutes || 15} minutes to load (it got to ${Math.round(t.progress * 100)}%). Big models on a hard disk or split into system RAM are slow the first time: raise "Wait for a model to load" in the chat settings, or use a smaller model.`
      : `⚠ A chat model didn't start (${route === 'vulkan' ? 'Vulkan' : route === 'rocm' ? 'ROCm' : route}). The lines above in this log say why. Try GPU backend: ${route === 'vulkan' ? 'CPU only, to check the model itself works' : 'Vulkan'} in the chat settings.`);
  }
}

function standaloneEnv(p) {
  const env = { ...process.env, PYTHONUNBUFFERED: '1' };
  if (p.name === 'llm') {
    Object.assign(env, ollamaEnv({ llm: state.llm, gpuMB: modelGpuMB(), vendor: effectiveBackend(), rocm: state.rocm, modelsDir: llmModelsDir(), isWsl: IS_WSL, isWin: IS_WIN }));
  }
  if (p.name === 'webui') {
    for (const k of ['CUDA_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES']) delete env[k];
    Object.assign(env, webuiEnv({ webui: state.webui, ollamaUrl: llmUrl(), dataDir: path.join(WEBUI_DIR, 'data') }));
    env.HF_HOME = path.join(WEBUI_DIR, 'hf-cache');
    // Speech-to-text and some text-to-speech need ffmpeg on the PATH
    if (fs.existsSync(FFMPEG_DIR)) env.PATH = [FFMPEG_DIR, env.PATH].filter(Boolean).join(path.delimiter);
  }
  return env;
}

async function runSideJob(name, steps) {
  if (llmJob?.status === 'running') throw httpError(409, `${llmJob.name} is already running`);
  llmJob = { name, status: 'running', step: '', startedAt: Date.now() };
  (async () => {
    try {
      for (const [label, fn] of steps) { llmJob.step = label; log('manager', `▶ ${label}`); await fn(); }
      llmJob.status = 'done';
      log('manager', `✓ ${name} finished`);
    } catch (err) {
      llmJob.status = 'failed';
      llmJob.error = `${llmJob.step}: ${err.message}`;
      log('manager', `✕ ${name} failed: ${err.message}`);
    } finally { llmJob.endedAt = Date.now(); }
  })();
  return llmJob;
}

/** Download `url` to `file`, logging progress every 10%. */
async function download(url, file, label) {
  const r = await fetch(url, { redirect: 'follow', signal: AbortSignal.timeout(2 * 60 * 60_000) });
  if (!r.ok || !r.body) throw new Error(`Download of ${label} failed (HTTP ${r.status})`);
  const total = Number(r.headers.get('content-length')) || 0;
  let got = 0, step = 0;
  const meter = new Transform({
    transform(chunk, _enc, cb) {
      got += chunk.length;
      const pct = total ? Math.floor((got / total) * 10) : 0;
      if (pct > step) { step = pct; log('install', `${label}: ${pct * 10}% of ${(total / 1e9).toFixed(2)} GB`); }
      cb(null, chunk);
    },
  });
  await pipeline(Readable.fromWeb(r.body), meter, fs.createWriteStream(file));
  log('install', `${label}: downloaded ${(got / 1e9).toFixed(2)} GB`);
}

/** Unpack a .tar.zst (Linux) or .zip (Windows, with the tar that ships with Windows 10+) into `dest`. */
async function unpack(file, kind, dest) {
  if (kind === 'zip') {
    // Windows' own tar (bsdtar) reads zip files; Git's GNU tar, if it comes first on the PATH, doesn't
    const winTar = path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe');
    return run('install', fs.existsSync(winTar) ? winTar : 'tar', ['-xf', file, '-C', dest]);
  }
  if (typeof zlib.createZstdDecompress === 'function') {
    // Node 22.15+ unpacks zstd itself, so the machine doesn't need the zstd tool
    const tar = spawn('tar', ['-x', '-C', dest], { stdio: ['pipe', 'ignore', 'pipe'] });
    let err = '';
    tar.stderr.on('data', (d) => { err += d; });
    const done = new Promise((resolve, reject) => { tar.on('error', reject); tar.on('close', (c) => (c === 0 ? resolve() : reject(new Error(`tar exited with code ${c}: ${err.trim().slice(-300)}`)))); });
    // tar stops reading at the end-of-archive marker and may close its input before the padding after it
    const fed = await pipeline(fs.createReadStream(file), zlib.createZstdDecompress(), tar.stdin).then(() => null, (e) => e);
    await done;
    if (fed && !['ERR_STREAM_PREMATURE_CLOSE', 'EPIPE'].includes(fed.code)) throw fed;
    return;
  }
  try { await run('install', 'tar', ['--zstd', '-xf', file, '-C', dest]); }
  catch (e) { throw new Error(`${e.message}. Unpacking needs zstd: install it (sudo apt install zstd) or use Node.js 22.15 or newer`); }
}

async function ollamaVersion(bin = ollamaBin()) {
  if (!bin) return '';
  return new Promise((resolve) => execFile(bin, ['--version'], { timeout: 20_000, windowsHide: true, env: { ...process.env, OLLAMA_HOST: `127.0.0.1:${portOf(procs.llm)}` } },
    (_e, out, errOut) => resolve((`${out}\n${errOut}`.match(/version is\s+v?(\d+\.\d+\.\d+[\w.-]*)/) || [])[1] || '')));
}

function ollamaInstallSteps() {
  const vendor = effectiveBackend();
  const assets = ollamaAssets({ vendor });
  let wasRunning = false;
  const tmp = path.join(DATA, 'downloads');
  return [
    ['Stopping Ollama', async () => { wasRunning = Boolean(procs.llm.child); if (wasRunning) await stop(procs.llm); }],
    ...assets.map((a) => [`Downloading ${a.name}`, async () => {
      await fsp.mkdir(tmp, { recursive: true });
      await download(a.url, path.join(tmp, a.name), a.name);
    }]),
    ['Unpacking Ollama', async () => {
      // A new version replaces the old libraries completely (mixing them breaks GPU detection)
      await fsp.rm(path.join(OLLAMA_DIR, 'lib'), { recursive: true, force: true });
      await fsp.mkdir(OLLAMA_DIR, { recursive: true });
      for (const a of assets) await unpack(path.join(tmp, a.name), a.kind, OLLAMA_DIR);
      if (!fs.existsSync(managedOllama())) throw new Error(`The package didn't contain ${ollamaBinRel()}`);
      if (!IS_WIN) await fsp.chmod(managedOllama(), 0o755).catch(() => {});
    }],
    ['Checking Ollama', async () => {
      state.llm.version = await ollamaVersion(managedOllama());
      if (!state.llm.version) throw new Error('Ollama was unpacked but doesn\'t run. Check the log');
      saveState();
      log('manager', `Ollama ${state.llm.version} installed in ${OLLAMA_DIR}${vendor === 'amd' ? ' (with AMD ROCm libraries)' : ''}. Models go to ${llmModelsDir()}`);
    }],
    ['Cleaning up', async () => { for (const a of assets) await fsp.rm(path.join(tmp, a.name), { force: true }); }],
    ['Starting Ollama', async () => { if (wasRunning || state.llm.autoStart) { procs.llm.restarts = 0; await ensureLlm(); } }],
  ];
}

function webuiInstallSteps() {
  let wasRunning = false;
  const py = webuiPython();
  return [
    ['Checking uv', ensureUv],
    ['Stopping Open WebUI', async () => { wasRunning = Boolean(procs.webui.child); if (wasRunning) await stop(procs.webui); }],
    [`Creating a Python ${WEBUI_PYTHON} environment`, async () => {
      await fsp.mkdir(WEBUI_DIR, { recursive: true });
      if (!fs.existsSync(py)) await runUv(['venv', '--python', WEBUI_PYTHON, path.join(WEBUI_DIR, 'venv')], { cwd: WEBUI_DIR });
    }],
    // Open WebUI only needs PyTorch for its small document-search models. The CPU build is a fraction
    // of the size and never takes GPU memory from the music model.
    ['Installing PyTorch (CPU build, for document search)', async () => {
      await runUv(['pip', 'install', '--python', py, 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu'], { cwd: WEBUI_DIR });
    }],
    ['Installing Open WebUI (a few minutes)', async () => {
      // --upgrade-package, not --upgrade: only Open WebUI moves on, the CPU PyTorch stays
      await runUv(['pip', 'install', '--python', py, '--upgrade-package', 'open-webui', 'open-webui'], { cwd: WEBUI_DIR });
      if (!webuiInstalled()) throw new Error('open-webui installed but its program wasn\'t found');
      state.webui.installed = true;
      saveState();
    }],
    ['Starting Open WebUI', async () => { if (wasRunning || state.webui.autoStart) { procs.webui.restarts = 0; await ensureWebui(); } }],
  ];
}

async function llmApi(method, p, body, timeoutMs = 10_000) {
  const r = await fetch(llmUrl() + p, {
    method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined, signal: AbortSignal.timeout(timeoutMs),
  });
  const text = await r.text();
  let json = {};
  try { json = text ? JSON.parse(text) : {}; } catch { json = { error: text.slice(0, 300) }; }
  if (!r.ok) throw httpError(r.status >= 500 ? 502 : r.status, json.error || `Ollama returned ${r.status}`);
  return json;
}

/** Is an Ollama answering on our port, and is it ours? Also refreshes which models are loaded. */
async function llmCheck() {
  try {
    const v = await llmApi('GET', '/api/version', null, 2000);
    const ps = await llmApi('GET', '/api/ps', null, 3000).catch(() => ({ models: [] }));
    Object.assign(llmInfo, {
      up: true, external: !procs.llm.child, version: v.version || '', checkedAt: Date.now(),
      loaded: (ps.models || []).map((m) => ({ name: m.name || m.model, sizeMB: Math.round((m.size || 0) / 1048576), vramMB: Math.round((m.size_vram || 0) / 1048576), expiresAt: m.expires_at || null })),
    });
  } catch { Object.assign(llmInfo, { up: false, external: false, loaded: [], checkedAt: Date.now() }); }
  // A chat model on the GPU while a style trains or clips are made can run them out of memory
  const vram = llmInfo.loaded.reduce((a, m) => a + m.vramMB, 0);
  if (vram && (activeTraining() || videoBusy) && Date.now() - llmInfo.busyWarned > 10 * 60_000) {
    llmInfo.busyWarned = Date.now();
    log('manager', `⚠ A chat model (${llmInfo.loaded.map((m) => m.name).join(', ')}) was loaded on the GPU while ${activeTraining() ? 'a style trains' : 'video clips are made'}. If that runs out of memory, wait with chats until it's done.`);
  }
  return llmInfo;
}
// Also notices an Ollama started outside the engine (a service, the desktop app) on the same port
setInterval(() => { llmCheck(); }, 5000).unref();
setTimeout(() => { llmCheck(); }, 500).unref();

async function ensureLlm() {
  if ((await llmCheck()).up) return;
  if (!procs.llm.child) start(procs.llm, { fromJob: true });
  const t0 = Date.now();
  while (!(await llmCheck()).up) {
    if (!procs.llm.child && !procs.llm.restartTimer) throw new Error(procs.llm.lastError ? `Ollama stopped: ${procs.llm.lastError}` : 'Ollama stopped. Check the engine log');
    if (Date.now() - t0 > 90_000) throw new Error('Ollama didn\'t start. Check the engine log');
    await sleep(1000);
  }
}

async function ensureWebui() {
  if (!procs.webui.child) {
    if (!llmInfo.up && ollamaBin()) await ensureLlm().catch((e) => log('manager', `Open WebUI: Ollama isn't running (${e.message}); start it to chat`));
    start(procs.webui, { fromJob: true });
    log('manager', 'Open WebUI is starting. The first start sets up its database and downloads a small search model, so it can take a minute or two.');
  }
}

/** Unload one chat model (or all of them) from memory. Ollama loads it again on the next chat. */
async function llmUnload(name) {
  const names = name ? [name] : (await llmCheck()).loaded.map((m) => m.name);
  for (const n of names) {
    try { await llmApi('POST', '/api/generate', { model: n, keep_alive: 0 }, 30_000); }
    catch { await llmApi('POST', '/api/embed', { model: n, input: [], keep_alive: 0 }, 30_000).catch(() => {}); } // embedding-only models
  }
  if (names.length) await llmCheck();
  return names;
}

/**
 * Give the GPU back to the music model, a style or video clips. `force`: whatever fits (video clips,
 * training and out-of-memory errors need all of it), unless sharing is set to Never.
 */
async function llmYield(why, { force = false } = {}) {
  if (!llmInfo.up || state.llm.shareGpu === 'never') return false;
  const loaded = (await llmCheck()).loaded;
  const llmVramMB = loaded.reduce((a, m) => a + m.vramMB, 0);
  const fit = currentFit();
  if (!force && !shouldYield({ setting: state.llm.shareGpu, gpuMB: modelGpuMB(), musicNeedMB: Math.round((fit.needGB || 0) * 1024), llmVramMB })) return false;
  if (!llmVramMB) return false;
  log('manager', `Unloading the chat model (${loaded.map((m) => m.name).join(', ')}, ${(llmVramMB / 1024).toFixed(1)} GB of GPU memory) ${why}. The next chat loads it again.`);
  await llmUnload().catch((e) => log('manager', `Couldn't unload the chat model: ${e.message}`));
  return true;
}

async function llmPull(name) {
  const cur = llmPulls.get(name);
  if (cur && !cur.finishedAt) return cur;
  const p = { name, status: 'starting', percent: null, completed: 0, total: 0, error: null, startedAt: Date.now() };
  llmPulls.set(name, p);
  (async () => {
    try {
      await ensureLlm();
      log('manager', `Downloading chat model ${name}…`);
      const r = await fetch(`${llmUrl()}/api/pull`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: name, stream: true }) });
      if (!r.ok || !r.body) throw new Error((await r.text().catch(() => '')).slice(0, 300) || `Ollama returned ${r.status}`);
      let buf = '', lastLog = 0;
      for await (const chunk of r.body) {
        buf += Buffer.from(chunk).toString('utf8');
        let i;
        while ((i = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
          if (!line) continue;
          let obj; try { obj = JSON.parse(line); } catch { continue; }
          const u = pullLine(obj);
          if (u.error) throw new Error(u.error);
          Object.assign(p, { status: u.status, ...(u.total ? { percent: u.percent, completed: u.completed, total: u.total } : {}) });
          if (u.percent != null && (u.percent - lastLog >= 10 || u.percent === 100)) { lastLog = u.percent; log('llm', `${name}: ${u.status} ${u.percent}%`); }
        }
      }
      if (p.status !== 'success') throw new Error(`The download stopped (${p.status || 'no answer'})`);
      p.percent = 100;
      log('manager', `✓ Chat model ${name} is ready`);
    } catch (e) {
      p.error = /file does not exist|not found/i.test(e.message) ? `${e.message}. Check the name on ollama.com/library` : e.message;
      p.status = 'failed';
      log('manager', `✕ Couldn't download ${name}: ${p.error}`);
    } finally { p.finishedAt = Date.now(); }
  })();
  return p;
}

/** Forward /llm/v1/* (OpenAI-style) and /llm/api/* (Ollama's own API) to Ollama, streaming both ways. */
function proxyLlm(req, res, url) {
  const target = url.pathname.replace(/^\/llm/, '') + url.search;
  const headers = { 'Content-Type': req.headers['content-type'] || 'application/json', Accept: req.headers.accept || '*/*' };
  if (req.headers['content-length']) headers['Content-Length'] = req.headers['content-length'];
  const up = http.request({ host: '127.0.0.1', port: portOf(procs.llm), method: req.method, path: target, headers }, (r) => {
    res.writeHead(r.statusCode || 502, {
      'Content-Type': r.headers['content-type'] || 'application/json', 'Access-Control-Allow-Origin': '*', 'Cache-Control': 'no-cache',
      ...(r.headers['content-length'] ? { 'Content-Length': r.headers['content-length'] } : {}),
    });
    r.pipe(res);
  });
  up.on('error', () => {
    if (res.headersSent) return res.destroy();
    res.writeHead(503, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' });
    res.end(JSON.stringify({ error: ollamaBin() ? 'Ollama isn\'t running. Start it on the engine dashboard (Chat models)' : 'Ollama isn\'t installed on the engine yet' }));
  });
  res.on('close', () => { if (!res.writableFinished) up.destroy(); }); // the app hung up: stop generating
  req.pipe(up);
}

async function llmStatus() {
  const vendor = effectiveBackend();
  const mem = memoryInfo();
  const gpuMB = modelGpuMB();
  return {
    ...procView(procs.llm),
    installed: Boolean(ollamaBin()), managed: fs.existsSync(managedOllama()), binary: ollamaBin() || null,
    version: llmInfo.version || state.llm.version || '', up: llmInfo.up, external: llmInfo.up && !procs.llm.child,
    loaded: llmInfo.loaded, modelsDir: llmModelsDir(), vendor, route: chatBackend(state.llm, vendor),
    pulls: [...llmPulls.values()].filter((p) => !p.finishedAt || Date.now() - p.finishedAt < 10 * 60_000),
    job: llmJob,
    gpuMB, ramMB: mem.totalMB,
    webui: { ...procView(procs.webui), installed: webuiInstalled() },
  };
}

async function handleLlm(req, url, res, send) {
  const p = url.pathname;
  if (p.startsWith('/llm/v1/') || p.startsWith('/llm/api/')) { proxyLlm(req, res, url); return true; }
  const routesLlm = {
    'GET /llm/status': () => llmStatus(),
    'POST /llm/install': () => runSideJob(fs.existsSync(managedOllama()) ? 'Update Ollama' : 'Install Ollama', ollamaInstallSteps()),
    'POST /llm/start': async () => {
      if ((await llmCheck()).up && !procs.llm.child) throw httpError(409, `Another Ollama is already running on port ${portOf(procs.llm)} (perhaps installed as a service). The engine uses that one as it is`);
      await cleanStart(procs.llm); return procView(procs.llm);
    },
    'POST /llm/stop': async () => { await stop(procs.llm); await llmCheck(); return procView(procs.llm); },
    'POST /llm/restart': async () => { await stop(procs.llm); procs.llm.restarts = 0; await cleanStart(procs.llm); return procView(procs.llm); },
    'GET /llm/models': async () => {
      const gpuMB = modelGpuMB();
      const fit = currentFit();
      // Room the music setup leaves on the card while the music model runs
      const freeMB = procs.api.child && gpuMB ? Math.max(0, Math.round(gpuMB * 0.9 - (fit.needGB || 0) * 1024)) : null;
      const sugg = llmSuggestions({ gpuMB, freeMB, ramMB: memoryInfo().totalMB });
      await llmCheck();
      if (!llmInfo.up) return { up: false, models: [], loaded: [], suggestions: sugg };
      const tags = await llmApi('GET', '/api/tags');
      return {
        up: true, loaded: llmInfo.loaded, suggestions: sugg, freeMB,
        models: (tags.models || []).map((m) => ({
          name: m.name || m.model, sizeMB: Math.round((m.size || 0) / 1048576), modifiedAt: m.modified_at,
          params: m.details?.parameter_size || '', quant: m.details?.quantization_level || '', family: m.details?.family || '',
        })),
      };
    },
    // What to install for each kind of job (chat, coding, pictures, video…), judged for this machine
    'GET /llm/guide': async () => {
      const gpuMB = modelGpuMB();
      const ramMB = memoryInfo().totalMB;
      const fit = currentFit();
      const freeMB = procs.api.child && gpuMB ? Math.max(0, Math.round(gpuMB * 0.9 - (fit.needGB || 0) * 1024)) : null;
      const vs = videoStatus();
      const fitOverride = (c) => {
        // The cover-art model has a low-VRAM mode (one part on the GPU at a time) for 6–14 GB cards
        if (c.runs === 'image') return !gpuMB ? 'too-big' : gpuMB >= 10 * 1024 ? 'gpu' : gpuMB >= 6 * 1024 ? 'split' : 'too-big';
        if (c.runs === 'video') return !gpuMB || !vs.ramOk || vs.qualities?.fast?.fits === false ? 'too-big' : vs.tier === 'low' ? 'split' : 'gpu';
        return null;
      };
      await llmCheck();
      const have = new Set();
      if (llmInfo.up) for (const m of (await llmApi('GET', '/api/tags').catch(() => ({ models: [] }))).models || []) have.add(m.name || m.model);
      const pulling = new Map([...llmPulls.values()].filter((p) => !p.finishedAt).map((p) => [p.name, p.percent]));
      const categories = modelGuide({ gpuMB, freeMB, ramMB, fitOverride }).map((c) => ({
        ...c,
        models: c.models.map((m) => ({
          ...m,
          installed: c.runs === 'ollama' ? have.has(m.name) || (!m.name.includes(':') && have.has(`${m.name}:latest`))
            : c.runs === 'image' ? state.image.enabled && state.image.model === m.name : vs.enabled && vs.installed,
          pulling: pulling.has(m.name) ? pulling.get(m.name) ?? 0 : null,
        })),
      }));
      return {
        categories, gpuMB, ramMB, freeMB, vendor: effectiveBackend(),
        ollama: { installed: Boolean(ollamaBin()), up: llmInfo.up },
        aceInstalled: isInstalled(), // pictures and video run in ACE-Step's Python environment
        video: { tier: vs.tier, ramOk: vs.ramOk, ramNeedGB: vs.ramNeedGB },
      };
    },
    'POST /llm/pull': async () => { const body = await readJson(req); return llmPull(modelName(body.name)); },
    'POST /llm/delete': async () => {
      const name = modelName((await readJson(req)).name);
      await ensureLlm();
      await llmApi('DELETE', '/api/delete', { model: name }, 60_000);
      log('manager', `Deleted chat model ${name}`);
      return { ok: true };
    },
    'POST /llm/unload': async () => {
      const body = await readJson(req).catch(() => ({}));
      const names = await llmUnload(body.name ? modelName(body.name) : undefined);
      return { unloaded: names };
    },
    'POST /webui/install': () => runSideJob(webuiInstalled() ? 'Update Open WebUI' : 'Install Open WebUI', webuiInstallSteps()),
    'POST /webui/start': async () => { await ensureWebui(); return procView(procs.webui); },
    'POST /webui/stop': async () => { await stop(procs.webui); return procView(procs.webui); },
    'POST /webui/restart': async () => { await stop(procs.webui); procs.webui.restarts = 0; await ensureWebui(); return procView(procs.webui); },
  };
  const h = routesLlm[`${req.method} ${p}`];
  if (!h) return false;
  send(200, await h());
  return true;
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
// Leftover model processes. The model runs in its own process group, so if the
// engine itself is killed (out of RAM, crash, hard restart), the old Python
// process can survive and keep ~10 GB of VRAM. The next start then runs out of
// GPU memory even with the smallest model. We find and stop those leftovers.
// ---------------------------------------------------------------------------
function procTable() {
  const out = [];
  let ids = [];
  try { ids = fs.readdirSync('/proc').filter((d) => /^\d+$/.test(d)); } catch { return out; }
  for (const id of ids) {
    const pid = Number(id);
    const stat = readFile(`/proc/${id}/stat`);
    if (!stat) continue;
    const ppid = Number(stat.slice(stat.lastIndexOf(')') + 2).split(' ')[1]);
    const cmd = (readFile(`/proc/${id}/cmdline`) || '').replace(/\0/g, ' ').trim();
    let cwd = null; try { cwd = fs.readlinkSync(`/proc/${id}/cwd`); } catch { /* other user */ }
    let usesGpu = false;
    try { usesGpu = fs.readdirSync(`/proc/${id}/fd`).some((fd) => { try { return /^\/dev\/(kfd|nvidia\d*|dri\/renderD\d+)$/.test(fs.readlinkSync(`/proc/${id}/fd/${fd}`)); } catch { return false; } }); } catch { /* other user */ }
    out.push({ pid, ppid, cmd, cwd, usesGpu });
  }
  return out;
}

function leftoverModelProcs(table = procTable()) {
  const ours = new Set([process.pid, ...Object.values(procs).map((p) => p.pid).filter(Boolean)]);
  const byPid = new Map(table.map((t) => [t.pid, t]));
  const isOurs = (t) => { for (let x = t, i = 0; x && i < 64; x = byPid.get(x.ppid), i++) if (ours.has(x.pid)) return true; return false; };
  const aceReal = (() => { try { return fs.realpathSync(ACE_DIR); } catch { return ACE_DIR; } })();
  return table.filter((t) => !isOurs(t) && (
    /acestep[-_]api|acestep\.api|acestep_v15_pipeline|image_server\.py|video_server\.py|acestep\/api_server/.test(t.cmd) ||
    t.cmd.startsWith(OLLAMA_DIR + path.sep) || t.cmd.startsWith(path.join(WEBUI_DIR, 'venv') + path.sep) ||
    ((t.cwd === ACE_DIR || t.cwd === aceReal) && /python|uv\b/.test(t.cmd))
  ));
}

/** Ollama / Open WebUI left running by an engine that was killed: they hold the port (and Ollama the GPU). */
async function freeOrphans(p) {
  if (process.platform !== 'linux') return;
  const dir = p.name === 'llm' ? OLLAMA_DIR : path.join(WEBUI_DIR, 'venv');
  const left = leftoverModelProcs().filter((t) => t.cmd.startsWith(dir + path.sep));
  for (const t of left) { try { process.kill(t.pid, 'SIGKILL'); } catch { /* gone */ } }
  if (left.length) {
    log('manager', `Stopped ${left.length} leftover ${PROC_LABEL[p.name]} process(es) from an earlier run (pid ${left.map((t) => t.pid).join(', ')})`);
    await sleep(1000);
  }
}

async function freeGpu(why = 'before starting') {
  if (process.platform !== 'linux') return { killed: [] };
  const left = leftoverModelProcs();
  for (const t of left) { try { process.kill(t.pid, 'SIGKILL'); } catch { /* gone or not ours */ } }
  if (left.length) {
    log('manager', `Stopped ${left.length} leftover model process(es) from an earlier run that were still holding GPU memory (pid ${left.map((t) => t.pid).join(', ')})`);
    for (let i = 0; i < 20 && left.some((t) => fs.existsSync(`/proc/${t.pid}`)); i++) await new Promise((r) => setTimeout(r, 250));
    await new Promise((r) => setTimeout(r, 1000)); // driver frees VRAM just after exit
  }
  // Anything else on the GPU?
  const gi = await gpuInfo().catch(() => null);
  const g = gi?.gpus?.filter((x) => !x.integrated)[state.rocm?.device ? 0 : 0] || gi?.gpus?.[0];
  const ourGpuProc = Object.values(procs).some((p) => p.child);
  if (g?.memTotalMB && !ourGpuProc) {
    const used = g.memUsedMB || 0;
    if (used > 1536) {
      const others = procTable().filter((t) => t.usesGpu && t.pid !== process.pid).map((t) => `${t.cmd.split(' ')[0].split('/').pop()} (pid ${t.pid})`).slice(0, 6);
      log('manager', `⚠ ${(used / 1024).toFixed(1)} of ${(g.memTotalMB / 1024).toFixed(1)} GB of GPU memory is already in use ${why}, by something other than the model.` +
        (others.length ? ` Programs using the GPU: ${others.join(', ')}.` : ' It may be a desktop/display, a VM with GPU passthrough, or another app (run rocm-smi --showpids or radeontop to see).'));
    }
  }
  return { killed: left.map((t) => t.pid), vramUsedMB: g?.memUsedMB ?? null, vramTotalMB: g?.memTotalMB ?? null };
}

// ---------------------------------------------------------------------------
// GPU self-test: compares GPU math with the CPU to find kernels that return garbage
// ---------------------------------------------------------------------------
let selftestRunning = false;
async function runSelftest({ apply = true } = {}) {
  if (!isInstalled()) throw httpError(400, 'Install ACE-Step first');
  if (selftestRunning) throw httpError(409, 'The GPU test is already running');
  selftestRunning = true;
  log('manager', '🩺 Testing GPU math (matrix multiply, attention, convolution) against the CPU…');
  try {
    const env = processEnv({ name: 'test' });
    let text = '';
    await new Promise((resolve, reject) => {
      const c = spawn(envPython(), [SELFTEST_SCRIPT], { cwd: ACE_DIR, env, windowsHide: true });
      c.stdout.on('data', (d) => { text += d; });
      c.stderr.on('data', (d) => { const t = String(d).trim(); if (t && !/Warning|warn\(/.test(t)) log('test', t.slice(0, 500)); });
      const timer = setTimeout(() => { c.kill('SIGKILL'); reject(new Error('The GPU test took too long')); }, 180_000);
      c.on('exit', () => { clearTimeout(timer); resolve(); });
      c.on('error', (e) => { clearTimeout(timer); reject(e); });
    });
    const line = text.split('\n').find((l) => l.startsWith('MIRAI_SELFTEST '));
    if (!line) throw new Error(`The GPU test gave no result. ${text.trim().slice(-300)}`);
    const r = JSON.parse(line.slice('MIRAI_SELFTEST '.length));
    if (r.error) log('manager', `🩺 GPU test: ${r.error}`);
    for (const [name, t] of Object.entries(r.tests || {})) {
      if (t.ok === null) continue;
      log('manager', `🩺 ${t.ok ? '✓' : '✗'} ${name.replace(/_/g, ' ')}${t.ok ? '' : ` (wrong by ${t.err === 'nan/inf' ? 'NaN' : `${Math.round(Number(t.err) * 100)}%`})`}`);
    }
    log('manager', `🩺 ${r.device || 'GPU'} · PyTorch ${r.torch}${r.hip ? ` · ROCm ${r.hip}` : ''} · ${r.dtype}: ${r.fix?.message || ''}`);
    state.lastSelftest = { at: Date.now(), ok: r.ok, device: r.device, dtype: r.dtype, bad: r.bad || [], fix: r.fix || null, error: r.error || null };
    let applied = null;
    if (apply && r.fix?.kind === 'safe_attention' && (state.env.MIRAI_ATTN || 'auto') === 'auto' && !state.attnSafeAuto) { state.attnSafeAuto = true; applied = 'safe attention'; }
    if (apply && r.fix?.kind === 'vae_cpu' && (state.env.MIRAI_VAE || 'auto') === 'auto' && !state.vaeCpuAuto) { state.vaeCpuAuto = true; applied = 'audio decoding on the CPU'; }
    saveState();
    if (applied) log('manager', `🩺 Turned on ${applied}. Restart the model to use it.`);
    return { ...state.lastSelftest, applied };
  } finally {
    selftestRunning = false;
  }
}

/** A song came out silent or as static: fix the most likely cause, one step at a time. */
async function handleBadAudio(kind) {
  const steps = [];
  const attnAuto = (state.env.MIRAI_ATTN || 'auto') === 'auto';
  const vaeAuto = (state.env.MIRAI_VAE || 'auto') === 'auto';
  const tryAttention = async () => {
    if (!attnAuto || state.attnSafeAuto) return false;
    let r = null;
    try { r = await runSelftest({ apply: true }); } catch (e) { log('manager', `GPU test failed: ${e.message}`); }
    if (r?.fix?.kind === 'broken_stack') return false; // safe mode won't help; logged by the test
    if (!state.attnSafeAuto) { state.attnSafeAuto = true; saveState(); } // static strongly points at attention even if the quick test passed
    steps.push('safe attention');
    return true;
  };
  const tryVae = () => { if (!vaeAuto || state.vaeCpuAuto) return false; state.vaeCpuAuto = true; saveState(); steps.push('audio decoding on the CPU'); return true; };
  const tryFloat32 = () => {
    if (!isAmd()) return false;
    if ((state.env.MIRAI_ROCM_DTYPE || 'auto') === 'auto') {
      // Auto ran in bfloat16 (untested for songs on AMD): stay in float32 from now on and re-plan around it.
      if (songDtype() !== 'bfloat16' || state.bf16BadAuto) return false;
      state.bf16BadAuto = true; saveState();
      steps.push(`float32 precision (Auto now picks ${autoPlan()?.text || 'a float32 setup'})`);
      return true;
    }
    if (!['float16', 'bfloat16'].includes(state.env.MIRAI_ROCM_DTYPE)) return false;
    state.env.MIRAI_ROCM_DTYPE = 'float32'; saveState(); steps.push('float32 precision'); return true;
  };
  // Auto's bfloat16 on AMD is the newest and least tested piece, so it's undone first.
  const autoBf16 = isAmd() && (state.env.MIRAI_ROCM_DTYPE || 'auto') === 'auto' && songDtype() === 'bfloat16';
  const order = autoBf16 ? [tryFloat32, ...(kind === 'static' ? [tryAttention, tryVae] : [tryVae, tryAttention])]
    : kind === 'static' ? [tryAttention, tryFloat32, tryVae] : [tryVae, tryFloat32, tryAttention];
  for (const step of order) if (await step()) break;
  if (!steps.length) {
    log('manager', `⚠ Mirai Music reported a ${kind} song, and every automatic fix is already on. Run 🩺 Test GPU and check its result. Usually the ROCm PyTorch build doesn't match this GPU or driver: try Reinstall for AMD with another ROCm index (e.g. rocm6.3), or GPU memory “CPU only”.`);
    return { switched: false };
  }
  log('manager', `⚠ Mirai Music reported a ${kind} song. Turning on ${steps.join(', ')} and restarting the model.`);
  setTimeout(async () => { try { await stop(procs.api); procs.api.restarts = 0; await cleanStart(procs.api); } catch (e) { log('manager', `Restart failed: ${e.message}`); } }, 500);
  return { switched: true, applied: steps };
}

// ACE-Step calls the `ffmpeg` program to save MP3 (and Opus/AAC). Without it the save fails
// silently and jobs "finish" with no audio. If the machine has none, keep a private copy.
const FFMPEG_DIR = path.join(DATA, 'bin');
let ffmpegChecked = false;
async function ensureFfmpeg() {
  if (ffmpegChecked || IS_WIN) return;
  if (which('ffmpeg') || fs.existsSync(path.join(FFMPEG_DIR, 'ffmpeg'))) { ffmpegChecked = true; return; }
  log('manager', 'ffmpeg is not installed on this machine, and ACE-Step needs it to save MP3 files. Installing a private copy (imageio-ffmpeg)…');
  try {
    const py = envPython();
    const getExe = () => new Promise((resolve) => execFile(py, ['-c', 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())'], { timeout: 60_000 }, (e, out) => resolve(e ? null : String(out).trim())));
    let exe = await getExe();
    if (!exe) {
      await runUv(['pip', 'install', '--python', py, 'imageio-ffmpeg'], { cwd: ACE_DIR });
      exe = await getExe();
    }
    if (!exe) throw new Error('imageio-ffmpeg did not provide a binary');
    await fsp.mkdir(FFMPEG_DIR, { recursive: true });
    await fsp.rm(path.join(FFMPEG_DIR, 'ffmpeg'), { force: true });
    await fsp.symlink(exe, path.join(FFMPEG_DIR, 'ffmpeg'));
    log('manager', `✓ Private ffmpeg ready (${exe}). MP3 saving works now.`);
    ffmpegChecked = true;
  } catch (err) {
    log('manager', `⚠ Couldn't set up ffmpeg (${err.message}). Install it on the server (apt install ffmpeg), or set the song format to FLAC/WAV in Mirai Music.`);
  }
}

/** Start after making sure no stale model is sitting on the GPU. */
async function cleanStart(p) {
  if (p.name === 'api' || p.name === 'ui') { await refreshGpu(); await writeAceEnv().catch(() => {}); }
  if (p.name === 'api') {
    const plan = autoPlan();
    if (plan && !trainingMode && Object.values(plan.auto).some(Boolean)) {
      log('manager', `Best for this GPU: ${plan.text}.` +
        (plan.auto.dtype && plan.dtype === 'bfloat16' ? ' AMD precision bfloat16 lets the best setup fit (in float32 it would not); if a song comes out silent or as static, the engine goes back to float32 by itself.' : '') +
        (state.autoFrom && !state.autoFrom.logged ? ` Before, Model settings had ${Object.values(state.autoFrom.env).join(', ')}; pick any of them by hand to use it again.` : ''));
      if (state.autoFrom && !state.autoFrom.logged) { state.autoFrom.logged = true; saveState(); }
    }
    const fit = currentFit();
    if (!fit.fits) {
      log('manager', `⚠ This model setup needs about ${fit.needGB} GB of GPU memory (${fit.parts.map((x) => `${x.what} ${x.gb} GB`).join(', ')}), but the GPU has ${fit.haveGB} GB. ` +
        (IS_WIN ? 'On Windows the driver then borrows system RAM, so loading can take 20 minutes or more and songs get much slower. ' : 'It will probably run out of memory. ') +
        `Faster: ${fitTips(fit).join('; ')}.`);
    }
  }
  if (!p.child && p.name === 'api') await llmYield('so the music model fits on the GPU').catch(() => {});
  if (!p.child && p.standalone) await freeOrphans(p);
  else if (!p.child) await freeGpu();
  if (!p.child && p.name === 'api') await ensureFfmpeg();
  start(p);
}

// ---------------------------------------------------------------------------
// GPU info
// ---------------------------------------------------------------------------
async function gpuInfo() {
  const n = await nvidiaInfo();
  if (n.available) return n;
  if (IS_WIN) {
    const w = windowsGpuInfo(await windowsGpus(), { torchMB: state.torchGpu?.totalMB, torchName: state.torchGpu?.name });
    if (w.available) return { ...w, access: amdAccess() };
  }
  if (IS_WSL && fs.existsSync('/dev/dxg')) {
    const w = await wslAmdInfo();
    if (w.length) {
      // rocminfo has no memory sizes here; the size PyTorch reported after install fills in the first card.
      if (state.torchGpu?.totalMB && !w[0].memTotalMB) w[0].memTotalMB = state.torchGpu.totalMB;
      return { available: true, vendor: 'amd', source: 'rocminfo (WSL)', gpus: w, ignored: [], access: amdAccess() };
    }
  }
  const sys = sysfsGpus().filter((g) => g.vendor === 'amd');
  const a = await amdInfo();
  if (a.available || sys.length) {
    const dgpu = sys.filter((g) => !g.integrated);
    const gpus = a.available ? a.gpus.map((g, i) => ({ ...g, suggestedGfx: dgpu[i]?.suggestedGfx || '', rocmIndex: dgpu[i]?.rocmIndex ?? i })) : dgpu;
    const ignored = sys.filter((g) => g.integrated).map((g) => g.name);
    const access = amdAccess();
    return { available: gpus.length > 0, vendor: 'amd', source: a.available ? 'rocm-smi' : 'kernel', gpus, ignored, access };
  }
  return {
    available: false,
    note: 'No GPU found. The engine checked nvidia-smi, rocm-smi, /dev/kfd and /sys/class/drm. If this app runs in a container, pass the GPU through; otherwise check the GPU driver is loaded.',
  };
}

/**
 * Native Windows: adapters, total memory and memory in use, from one PowerShell call (no AMD tools needed).
 * Cached for 10 s so the dashboard's status polling doesn't start PowerShell every time.
 */
let winGpuCache = { at: 0, gpus: [], pending: null };
function windowsGpus() {
  if (Date.now() - winGpuCache.at < 10_000) return Promise.resolve(winGpuCache.gpus);
  // PowerShell's memory counters can take many seconds while the PC is busy loading a model. Answer with
  // the last reading and refresh in the background, so /status (which Mirai Music waits on) stays quick.
  if (winGpuCache.at) { if (!winGpuCache.pending) readWindowsGpus(); return Promise.resolve(winGpuCache.gpus); }
  return winGpuCache.pending || readWindowsGpus();
}
function readWindowsGpus() {
  winGpuCache.pending = new Promise((resolve) => {
    // -EncodedCommand (UTF-16LE, base64) passes the multi-line script without any quoting trouble.
    execFile('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-EncodedCommand', Buffer.from(WIN_GPU_SCRIPT, 'utf16le').toString('base64')],
      { timeout: 15000, windowsHide: true, maxBuffer: 1 << 20 }, (err, out) => {
        const gpus = parseWindowsGpus(String(out || '').trim());
        if (err && !gpus.length && !winGpuCache.warned) {
          winGpuCache.warned = true;
          log('manager', `⚠ Couldn't read the GPU list from Windows: ${String(err.message).split('\n')[0]}`);
        }
        winGpuCache = { ...winGpuCache, at: Date.now(), gpus, pending: null };
        noteSharedSpill(gpus);
        resolve(gpus);
      });
  });
  return winGpuCache.pending;
}

/** Windows lends system RAM to a GPU whose own memory is full. Say so once per model start: it's why loading crawls. */
function noteSharedSpill(gpus) {
  const card = gpus.find((g) => !g.integrated && g.memSharedMB != null);
  if (!card || !procs.api.child || procs.api.spillWarned) return;
  if (card.memSharedMB < 2048 || (card.memTotalMB && card.memUsedMB < card.memTotalMB * 0.85)) return;
  procs.api.spillWarned = true;
  const fit = currentFit();
  log('manager', `⚠ The GPU's own memory is full and Windows is lending it ${(card.memSharedMB / 1024).toFixed(1)} GB of system RAM. ` +
    'That makes loading the model and making songs many times slower.' +
    (fit.fits ? ' Stop the cover-art or video model if one is loaded, or use a lighter setup.' : ` This setup needs about ${fit.needGB} GB and the card has ${fit.haveGB} GB. Faster: ${fitTips(fit).join('; ')}.`));
}

/** After an AMD install: ask PyTorch how big the GPU is, for setups where no other tool can say (Windows fallback, WSL). */
function recordTorchGpu(python) {
  return new Promise((resolve) => {
    execFile(python, ['-c', 'import torch, json; ok = torch.cuda.is_available(); p = torch.cuda.get_device_properties(0) if ok else None; print(json.dumps({"name": p.name, "total": p.total_memory} if p else {}))'],
      { cwd: ACE_DIR, env: rocmEnv(), timeout: 180_000, windowsHide: true }, (err, out) => {
        let j = {};
        try { j = JSON.parse(String(out || '').trim().split('\n').pop() || '{}'); } catch { /* no reading */ }
        if (j.total > 0) {
          state.torchGpu = { name: String(j.name || ''), totalMB: Math.round(j.total / 1048576), at: Date.now() };
          saveState();
          log('manager', `PyTorch sees ${state.torchGpu.name || 'the GPU'} with ${(state.torchGpu.totalMB / 1024).toFixed(1)} GB`);
        } else log('manager', 'PyTorch didn\'t report a GPU size (the engine reads it another way where it can)');
        resolve();
      });
  });
}

/** WSL: no sysfs/rocm-smi, so list Radeon agents from rocminfo. */
function wslAmdInfo() {
  return new Promise((resolve) => {
    const bin = findTool('rocminfo');
    if (!bin) return resolve([]);
    execFile(bin, [], { timeout: 15000, env: { ...process.env, HSA_ENABLE_DXG_DETECTION: '1' } }, (err, out) => {
      if (err && !out) return resolve([]);
      const gpus = [];
      for (const block of String(out).split(/\*{5,}\s*\n\s*Agent \d+/i)) {
        if (!/Device Type:\s*GPU/i.test(block)) continue;
        const name = /Marketing Name:\s*(.+)/i.exec(block)?.[1]?.trim() || 'AMD GPU';
        const gfx = /Name:\s*(gfx[0-9a-f]+)/i.exec(block)?.[1] || '';
        gpus.push({ vendor: 'amd', name, gfx, rocmIndex: gpus.length, suggestedGfx: '', memTotalMB: 0, memUsedMB: 0, utilization: 0, tempC: 0 });
      }
      resolve(gpus);
    });
  });
}

function amdInfo() {
  return new Promise((resolve) => {
    const bin = findTool('rocm-smi');
    if (!bin) return resolve({ available: false });
    execFile(bin, ['--showproductname', '--showmeminfo', 'vram', '--showuse', '--showtemp', '--json'], { timeout: 5000, windowsHide: true }, (err, out) => {
      if (err) return resolve({ available: false });
      try {
        const data = JSON.parse(out);
        const num = (o, re) => { const k = Object.keys(o).find((x) => re.test(x)); return k ? Number.parseFloat(o[k]) : NaN; };
        const str = (o, re) => { const k = Object.keys(o).find((x) => re.test(x)); return k ? String(o[k]) : ''; };
        const gpus = Object.entries(data).filter(([k]) => /^card/i.test(k)).map(([, c]) => ({
          name: str(c, /card series|product name|card model/i) || 'AMD GPU',
          memUsedMB: Math.round(num(c, /vram total used/i) / 1048576),
          memTotalMB: Math.round(num(c, /vram total memory/i) / 1048576),
          utilization: num(c, /gpu use/i) || 0,
          tempC: num(c, /temperature.*(edge|junction)/i) || 0,
          vendor: 'amd',
        }));
        resolve(gpus.length ? { available: true, vendor: 'amd', gpus } : { available: false });
      } catch { resolve({ available: false }); }
    });
  });
}

function nvidiaInfo() {
  return new Promise((resolve) => {
    const bin = findTool('nvidia-smi');
    if (!bin) return resolve({ available: false });
    execFile(bin, ['--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits'],
      { timeout: 4000, windowsHide: true }, (err, out) => {
        if (err) return resolve({ available: false, note: 'nvidia-smi not found (no NVIDIA GPU or driver?)' });
        const gpus = out.trim().split('\n').filter(Boolean).map((l) => {
          const [name, used, total, util, temp] = l.split(',').map((x) => x.trim());
          return { name, memUsedMB: +used, memTotalMB: +total, utilization: +util, tempC: +temp, vendor: 'nvidia' };
        });
        resolve({ available: true, vendor: 'nvidia', gpus });
      });
  });
}

// ---------------------------------------------------------------------------
// HTTP API
// ---------------------------------------------------------------------------
function httpError(status, message) { const e = new Error(message); e.status = status; return e; }

// ---------------------------------------------------------------------------
// Accounts: username + password for the dashboard. The API token stays for Mirai Music
// (which can fetch it with a username + password via POST /auth/token).
// ---------------------------------------------------------------------------
const STARTED_AT = Date.now();
const SETUP_WINDOW_MS = Number(process.env.ENGINE_SETUP_MINUTES || 30) * 60_000; // first account must be created within 30 min of start (restart to reopen)
const SESSION_MS = 14 * 864e5;
const SESSIONS_FILE = path.join(DATA, 'sessions.json');
// sha256(token) → { username, expires }. Only hashes are stored, so the file can't be used to sign in.
const sessions = new Map((() => { try { return Object.entries(JSON.parse(fs.readFileSync(SESSIONS_FILE, 'utf8'))); } catch { return []; } })());
let sessionSave = null;
function saveSessions() {
  clearTimeout(sessionSave);
  sessionSave = setTimeout(() => {
    try { fs.writeFileSync(SESSIONS_FILE, JSON.stringify(Object.fromEntries(sessions)), { mode: 0o600 }); } catch (e) { log('manager', `Couldn't save sign-ins: ${e.message}`); }
  }, 200);
}
const COOKIE = 'me_session';
const USERNAME_RE = /^[a-z0-9][a-z0-9._-]{1,31}$/i;

function hashPw(pw) {
  const salt = randomBytes(16);
  return `scrypt$16384$${salt.toString('base64')}$${scryptSync(pw, salt, 64, { N: 16384, r: 8, p: 1 }).toString('base64')}`;
}
function checkPw(pw, stored) {
  try {
    const [, n, salt, hash] = stored.split('$');
    const want = Buffer.from(hash, 'base64');
    return timingSafeEqual(want, scryptSync(String(pw), Buffer.from(salt, 'base64'), want.length, { N: Number(n), r: 8, p: 1 }));
  } catch { return false; }
}
const findUser = (name) => state.users.find((u) => u.username.toLowerCase() === String(name || '').trim().toLowerCase());
const shaHex = (t) => createHash('sha256').update(t).digest('hex');
function addUser(username, password) {
  username = String(username || '').trim();
  if (!USERNAME_RE.test(username)) throw httpError(400, 'Usernames are 2–32 letters, numbers, dots, dashes or underscores');
  if (typeof password !== 'string' || password.length < 8) throw httpError(400, 'Use at least 8 characters for the password');
  if (findUser(username)) throw httpError(409, 'That username is taken');
  state.users.push({ username, hash: hashPw(password), createdAt: Date.now() });
  saveState();
}
const setupOpen = () => state.users.length === 0 && Date.now() - STARTED_AT < SETUP_WINDOW_MS;

// Optional: create the first account from the environment (e.g. ENGINE_ADMIN_USER / ENGINE_ADMIN_PASSWORD in Hexaris).
if (!state.users.length && process.env.ENGINE_ADMIN_USER && process.env.ENGINE_ADMIN_PASSWORD) {
  try { addUser(process.env.ENGINE_ADMIN_USER, process.env.ENGINE_ADMIN_PASSWORD); } catch (e) { console.error(`ENGINE_ADMIN_USER: ${e.message}`); }
}

function readCookie(req, name) {
  for (const part of (req.headers.cookie || '').split(';')) {
    const i = part.indexOf('=');
    if (i > 0 && part.slice(0, i).trim() === name) return decodeURIComponent(part.slice(i + 1).trim());
  }
  return null;
}
function newSession(res, username) {
  const token = randomBytes(32).toString('base64url');
  sessions.set(shaHex(token), { username, expires: Date.now() + SESSION_MS });
  saveSessions();
  res.setHeader('Set-Cookie', `${COOKIE}=${token}; HttpOnly; SameSite=Lax; Path=/; Max-Age=${SESSION_MS / 1000}`);
}
function sessionUser(req) {
  const t = readCookie(req, COOKIE);
  if (!t) return null;
  const s = sessions.get(shaHex(t));
  if (!s || s.expires < Date.now() || !findUser(s.username)) return null;
  return s.username;
}
setInterval(() => { for (const [k, v] of sessions) if (v.expires < Date.now()) sessions.delete(k); saveSessions(); }, 3600_000).unref();

const attempts = new Map();
function throttled(ip) { const a = attempts.get(ip); return a && Date.now() - a.first < 10 * 60_000 && a.n >= 10; }
function failed(ip) { const a = attempts.get(ip); if (!a || Date.now() - a.first > 10 * 60_000) attempts.set(ip, { n: 1, first: Date.now() }); else a.n += 1; }
const clientIp = (req) => req.socket.remoteAddress || '?';

/** Who is calling: 'token' (Mirai Music / scripts), a username (dashboard session), or null. */
function caller(req) {
  const got = (req.headers.authorization || '').replace(/^Bearer\s+/i, '');
  if (got) {
    const a = Buffer.from(got), b = Buffer.from(state.token);
    if (a.length === b.length && timingSafeEqual(a, b)) return { kind: 'token' };
  }
  const u = sessionUser(req);
  return u ? { kind: 'session', username: u } : null;
}

async function readJson(req) {
  let body = '';
  for await (const c of req) { body += c; if (body.length > 1e6) throw httpError(413, 'Body too large'); }
  if (!body) return {};
  try { return JSON.parse(body); } catch { throw httpError(400, 'Invalid JSON'); }
}


// ---------------------------------------------------------------------------
// Style training (LoRA). Mirai Music uploads songs + captions; we drive
// ACE-Step's own dataset → preprocess → train endpoints. Everything lives
// under ACE_DIR/mirai_styles/<id>/ because ACE-Step only accepts paths
// inside its own folder.
// ---------------------------------------------------------------------------
const STYLES_DIR = path.join(ACE_DIR, 'mirai_styles');
const TRAIN_FILE = path.join(DATA, 'training.json');
const AUDIO_EXT = new Set(['.wav', '.mp3', '.flac', '.ogg', '.opus']);
let trainJobs = [];
try { trainJobs = JSON.parse(fs.readFileSync(TRAIN_FILE, 'utf8')); } catch { /* none yet */ }
for (const j of trainJobs) if (['queued', 'scanning', 'preprocessing', 'training'].includes(j.status)) { j.status = 'failed'; j.error = 'The engine restarted during training. Start it again'; }
// Styles finished before 0.12.15 point at lora/final; the adapter files are in lora/final/adapter.
for (const j of trainJobs) if (j.status === 'done' && j.loraPath) { try { j.loraPath = adapterDir(j.loraPath); } catch { /* keep it */ } }
const saveTrain = () => { try { fs.writeFileSync(TRAIN_FILE, JSON.stringify(trainJobs, null, 1)); } catch (e) { log('manager', `Couldn't save training state: ${e.message}`); } };
const jobDir = (j) => path.join(STYLES_DIR, j.id);
const trainView = (j) => ({
  id: j.id, name: j.name, trigger: j.trigger, status: j.status, stage: j.stage, progress: j.progress ?? 0, epoch: j.epoch ?? 0, epochs: j.settings.epochs,
  step: j.step ?? 0, loss: j.loss ?? null, lossHistory: j.lossHistory || [], eta: j.eta ?? null, error: j.error || null, loraPath: j.loraPath || null, captions: j.captions || [], files: j.files.map((f) => ({ name: f.name, uploaded: f.uploaded })),
  settings: j.settings, createdAt: j.createdAt, startedAt: j.startedAt, finishedAt: j.finishedAt,
});
const activeTraining = () => trainJobs.find((j) => ['queued', 'scanning', 'preprocessing', 'training'].includes(j.status));

/** True when the running model uses the key in the settings (a new key needs a model restart). */
const aceKeyApplied = () => !procs.api.child || (procs.api.keyUsed ?? '') === (state.env.ACESTEP_API_KEY || '');
const aceKeyInUse = () => (procs.api.child && procs.api.keyUsed !== undefined ? procs.api.keyUsed : state.env.ACESTEP_API_KEY || '');
async function aceApi(method, p, body, timeoutMs = 120_000) {
  // The key the running model was started with (the saved one may be newer until the model restarts).
  const key = aceKeyInUse();
  const from = logSeq;
  let res;
  try {
    res = await localRequest(portOf(procs.api), method, p, {
      headers: { 'Content-Type': 'application/json', ...(key ? { Authorization: `Bearer ${key}` } : {}) },
      body: body ? JSON.stringify(body) : undefined, timeoutMs,
    });
  } catch (err) {
    if (err?.name === 'TimeoutError' && procs.api.child) {
      throw new Error(`ACE-Step was still working on ${p} after ${Math.round(timeoutMs / 60_000) || 1} minutes, so the engine gave up waiting. The model is still running: see the engine log for what it was doing.`);
    }
    // The model process usually died: give the exit reason a moment to arrive, then explain it.
    await new Promise((r) => setTimeout(r, 2500));
    if (procs.api.child && procs.api.status !== 'stopped') {
      // Still running: the connection broke, the model didn't stop. Don't blame the last log line.
      throw new Error(`Lost the connection to ACE-Step while it was working on ${p} (${err?.code || err?.message || err}). The model is still running; try again, and see the engine log if it keeps happening.`);
    }
    throw new Error(modelDiedReason(from, err));
  }
  let data = {};
  try { data = JSON.parse(res.text); } catch { /* not JSON */ }
  if (!res.ok || (data.code && data.code !== 200)) throw new Error(data.error || data.detail || `ACE-Step ${p} answered HTTP ${res.status}`);
  return data.data ?? data;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** From PyTorch's out-of-memory text, work out whether another program holds the GPU. */
function oomHint(text) {
  const num = (re) => { const m = re.exec(text); if (!m) return null; return Number(m[1]) * (/^g/i.test(m[2]) ? 1024 : 1); };
  const total = num(/total capacity of ([\d.]+) (GiB|MiB)/i), free = num(/of which ([\d.]+) (GiB|MiB) is free/i);
  const alloc = num(/([\d.]+) (GiB|MiB) is allocated by PyTorch/i) || 0, reserved = num(/([\d.]+) (GiB|MiB) is reserved by PyTorch/i) || 0;
  if (total && free != null) {
    const others = total - free - alloc - reserved;
    if (others > 1536) {
      const users = procTable().filter((t) => t.usesGpu && t.pid !== process.pid && !Object.values(procs).some((p) => p.pid === t.pid))
        .map((t) => `${t.cmd.split(' ').slice(0, 3).join(' ').slice(0, 60)} (pid ${t.pid})`).slice(0, 4);
      return ` ${(others / 1024).toFixed(1)} GB of the GPU is used by another program, not the model${users.length ? `: ${users.join(', ')}` : ' (one this engine can\'t see: check with rocm-smi --showpids or the command in the README)'}. Close it or click 🧹 Free GPU memory, then Start and Retry.`;
    }
  }
  return ' The GPU ran out of memory while encoding the songs. In Mirai Music, tick “Cut into one-minute pieces” (or set AMD precision to float16), then Retry.';
}

/** Pull the real reason out of the model's log after preprocessing produced nothing. */
function explainPreprocessFailure(fromSeq) {
  const lines = logs.filter((l) => l.n > fromSeq && l.src === 'api').map((l) => l.text);
  const hookOk = logs.some((l) => l.src === 'api' && /\[mirai\] Audio load\/save fallbacks ready/.test(l.text));
  const hookBad = [...logs].reverse().find((l) => l.src === 'api' && /\[mirai\] Audio fallbacks NOT active/.test(l.text));
  const errs = lines.filter((t) => /\b[\w.]*(Error|Exception)\b\s*[:(]|\|\s*(ERROR|CRITICAL)\s*\||out of memory|No labeled samples|Error preprocessing|Memory access fault|hipError/i.test(t) && !/^\s*File "/.test(t));
  const reason = errs.slice(-3).join(' · ').slice(0, 500);
  let hint = '';
  if (hookBad) hint = ` The audio fallback isn't active (${hookBad.text.replace(/^.*NOT active:\s*/, '').slice(0, 120)}).`;
  else if (!hookOk) hint = ' The model was started before the audio fallback existed: restart the model (Restart button) and Retry.';
  else if (/out of memory/i.test(reason)) hint = oomHint(reason);
  else if (/torchcodec|load_with_torchcodec/i.test(reason)) hint = ' Loading audio still goes through torchcodec: restart the model so the fallback loads.';
  return (reason ? `Reason from ACE-Step: ${reason}.` : 'ACE-Step logged no reason.') + hint;
}

/** Why did the model stop answering? Exit signal, RAM guard, out-of-memory or the last error in its log. */
function modelDiedReason(fromSeq, err) {
  const recent = logs.filter((l) => l.n > fromSeq);
  const ram = recent.find((l) => l.src === 'manager' && /RAM almost full|ran out of RAM|killed by the system/i.test(l.text));
  const oom = [...recent].reverse().find((l) => l.src === 'api' && /out of memory/i.test(l.text));
  // ACE-Step's own lines carry a timestamp prefix ("2026-… | ERROR | …"), so look anywhere in the line.
  const apiLines = recent.filter((l) => l.src === 'api' && !/^\s*File "|^\s*\^+\s*$|Traceback \(most recent/.test(l.text));
  const errLine = [...apiLines].reverse().find((l) => /\b[\w.]*(Error|Exception)\b\s*[:(]|\|\s*(ERROR|CRITICAL)\s*\||Segmentation fault|core dumped|Memory access fault|hipError|HSA_STATUS|Aborted|Killed/i.test(l.text))
    || apiLines[apiLines.length - 1];
  const exit = procs.api.lastError;
  if (ram) return `The model was stopped because the server ran out of RAM (${ram.text.replace(/^⚠\s*/, '').slice(0, 160)}). Training loads the whole model, which needs more RAM: close other apps, add swap, or set AMD precision to float16.`;
  if (oom) return `The model ran out of GPU memory: ${oom.text.slice(0, 200)}${oomHint(oom.text)}`;
  if (exit && /SIGKILL|137/.test(exit)) return `The model was killed (${exit}). That's almost always the server running out of RAM. Close other apps, add swap, or set AMD precision to float16.`;
  if (errLine || exit) return `The model stopped${exit ? ` (${exit})` : ''}${errLine ? `: ${errLine.text.slice(0, 200)}` : ''}.`;
  return `Lost contact with the model (${err.cause?.code || err.message}). See the engine log.`;
}

/** Loss became NaN: switch on the next fix and say what to do. */
function nanAdvice() {
  const amd = state.installedBackend === 'amd';
  // The Python hook's NaN trace names the layer (forward) or weight (backward) that went bad first.
  const trace = logs.slice(-3000).filter((l) => /\[mirai\] NaN trace: first bad/.test(l.text)).slice(-2)
    .map((l) => l.text.replace(/^\[mirai\] NaN trace: /, '').trim());
  if (trace.length) {
    log('manager', `⚠ Training loss became NaN. Where it started: ${trace.join(' | ')}`);
    return `Training broke: the GPU produced invalid numbers (NaN). The engine traced where it started: ${trace.join('; ')}. The engine log has the details.`;
  }
  const attnAuto = (state.env.MIRAI_ATTN || 'auto') === 'auto';
  if (attnAuto && !state.attnSafeAuto) {
    state.attnSafeAuto = true; saveState();
    log('manager', '⚠ Training loss became NaN. Turning on safe attention (the fast attention kernels give wrong results on some AMD GPUs).');
    return 'Training broke: the GPU produced invalid numbers (NaN) while training. Safe attention is now on, which fixes this on many AMD cards. Click Retry.';
  }
  const dtype = state.env.MIRAI_TRAIN_DTYPE || 'bfloat16';
  if (amd && dtype !== 'float32') {
    return `Training broke: the GPU produced invalid numbers (NaN gradients) even with safe attention, in ${dtype}. On this card, try Training precision float32 (needs about twice the GPU memory) and run 🩺 Test GPU. If that fails too, this GPU's ROCm support can't train styles; a newer card (RDNA3, e.g. RX 7900 XTX) can.`;
  }
  return 'Training broke: the GPU produced invalid numbers (NaN). Run 🩺 Test GPU on the engine dashboard. If basic math fails there, the ROCm PyTorch build doesn\'t fit this GPU or driver.';
}

/** Wait until the ACE-Step API answers after a (re)start. */
async function waitForApi(timeoutMs = TRAIN_WAIT.apiStart) {
  const started = Date.now();
  while (Date.now() - started < timeoutMs) {
    if (procs.api.status === 'running') return;
    if (procs.api.status === 'crashed' || (!procs.api.child && !procs.api.restartTimer)) throw new Error(`The model didn't start for training: ${procs.api.lastError || 'see the log'}`);
    await new Promise((r) => setTimeout(r, 1000));
  }
  throw new Error(`The model didn't answer within ${Math.round(timeoutMs / 60_000)} minutes of starting for training. See the engine log for what it was doing.`);
}

// How long each training step may take. Big models in float32 on Windows can take 20+ minutes just to load,
// so these are generous; a step whose model process dies still fails at once (see waitForApi and aceApi).
const TRAIN_WAIT = {
  apiStart: 60 * 60_000,   // restart in training mode until ACE-Step answers
  init: 90 * 60_000,       // load the music model
  scan: 30 * 60_000,       // read the songs
  start: 30 * 60_000,      // ACE-Step prepares the model for training before it answers
  firstStep: 30 * 60_000,  // from "start" until ACE-Step reports it is training
};

async function runTraining(j) {
  const dir = jobDir(j);
  const set = (patch) => { Object.assign(j, patch); saveTrain(); };
  try {
    // Video clips: training goes first. Let the clip being made finish (the rest wait for training),
    // and bring the music model back if the clips had paused it.
    if (videoQueue.some((x) => x.status === 'running') || musicPausedForVideo) {
      set({ stage: 'Waiting for the video clip being made to finish' });
      log('manager', `Style “${j.name}”: waiting for the current video clip, then training (other clips wait)`);
      while (videoQueue.some((x) => x.status === 'running')) await sleep(3000);
      if (musicPausedForVideo) {
        musicPausedForVideo = false;
        clearTimeout(musicResumeTimer);
        if (procs.vid.child) await stop(procs.vid);
        if (!procs.api.child) { procs.api.restarts = 0; await cleanStart(procs.api); }
        await waitForApi();
      }
    }
    if (!procs.api.child || procs.api.status !== 'running') throw new Error('Start the music model (ACE-Step API) first. Training uses it');
    // Training needs the whole GPU: unload the cover-art model and stop leftover model processes from earlier runs.
    if (procs.img.child) { log('manager', `Style “${j.name}”: stopping the cover-art model to free GPU memory for training`); await stop(procs.img); }
    if (procs.vid.child && !videoQueue.some((x) => x.status === 'running')) { log('manager', `Style “${j.name}”: stopping the video-clip model to free GPU memory for training`); await stop(procs.vid); }
    await llmYield(`to free GPU memory for training “${j.name}”`, { force: true }).catch(() => {});
    const left = leftoverModelProcs();
    if (left.length) {
      for (const t of left) { try { process.kill(t.pid, 'SIGKILL'); } catch { /* gone */ } }
      log('manager', `Style “${j.name}”: stopped ${left.length} leftover model process(es) holding GPU memory (pid ${left.map((t) => t.pid).join(', ')})`);
      await new Promise((r) => setTimeout(r, 2000));
    }
    if (!j.files.some((f) => f.uploaded)) throw new Error('No songs were uploaded');
    // Restart the model in training mode (everything on the GPU, no planner) so preprocessing works.
    if (!trainingMode) {
      trainingMode = true;
      set({ status: 'scanning', stage: 'Restarting the model for training', progress: 0.01, startedAt: Date.now(), error: null });
      log('manager', `Style “${j.name}”: restarting the model in training mode (everything on the GPU, planner off)…`);
      await stop(procs.api); procs.api.restarts = 0; await cleanStart(procs.api);
      await waitForApi();
    }
    // Songs that came without a description (uploads with no style text) carry only the style's name as
    // their caption, so the style learned a label instead of a sound. Let ACE-Step's planner listen to
    // those songs and describe them (caption, BPM, key, time signature; lyrics when none were sent).
    const audioDir = path.join(dir, 'audio');
    let parked = j.settings.autoCaption === false ? [] : parkNameOnlyCaptions(audioDir, [j.name, j.trigger]);
    const planner = resolvePlanner().model || 'acestep-5Hz-lm-1.7B';
    // ACE-Step loads the music model lazily on the first song; its training routes don't, so load it now
    // (with the planner too when songs need describing).
    const health = await aceApi('GET', '/health').catch(() => ({}));
    if (!health.models_initialized || (parked.length && !health.llm_initialized)) {
      set({ status: 'scanning', stage: 'Loading the music model', progress: 0.01, startedAt: Date.now(), error: null });
      log('manager', `Style “${j.name}”: loading the music model first (ACE-Step loads it on first use)…`);
      const loadFrom = Date.now();
      const tick = setInterval(() => set({ stage: `Loading the music model (${Math.round((Date.now() - loadFrom) / 60_000)} min so far)` }), 60_000);
      const withPlanner = parked.length > 0;
      try {
        await aceApi('POST', '/v1/init', { model: primaryModel(), init_llm: withPlanner, ...(withPlanner ? { lm_model_path: planner } : {}) }, TRAIN_WAIT.init);
      } catch (err) {
        if (!withPlanner) throw err;
        // No planner (it didn't fit or won't load): train on the captions as they came.
        log('manager', `Style “${j.name}”: couldn't load the planner to describe the songs (${err.message}); training with the captions as sent`);
        restoreParkedCaptions(parked); parked = [];
        await aceApi('POST', '/v1/init', { model: primaryModel(), init_llm: false }, TRAIN_WAIT.init);
      }
      finally { clearInterval(tick); }
      log('manager', `Style “${j.name}”: music model loaded in ${((Date.now() - loadFrom) / 60_000).toFixed(1)} min`);
    }
    set({ status: 'scanning', stage: 'Reading your songs', progress: 0.02, startedAt: j.startedAt || Date.now(), error: null });
    log('manager', `Style “${j.name}”: scanning ${j.files.length} song(s)`);
    const scan = await aceApi('POST', '/v1/dataset/scan', {
      audio_dir: path.join(dir, 'audio'), dataset_name: `mirai_${j.id}`,
      custom_tag: j.trigger, tag_position: 'prepend', all_instrumental: Boolean(j.settings.instrumental),
    }, TRAIN_WAIT.scan);
    const labeled = (scan.samples || []).filter((x) => x.labeled !== false).length;
    log('manager', `Style “${j.name}”: ${scan.num_samples} sample(s), ${labeled} with captions`);
    if (j.stopRequested) throw Object.assign(new Error('Stopped'), { stopped: true });

    if (parked.length) {
      set({ status: 'scanning', stage: `Listening to ${parked.length} song(s) to describe them`, progress: 0.03 });
      log('manager', `Style “${j.name}”: ${parked.length} song(s) came without a description; the planner (${planner}) is listening to them`);
      try {
        const al = await aceApi('POST', '/v1/dataset/auto_label_async', { only_unlabeled: true, skip_metas: false, format_lyrics: false, transcribe_lyrics: false }, TRAIN_WAIT.scan);
        if (al.task_id) {
          const until = Date.now() + TRAIN_WAIT.scan;
          for (;;) {
            await sleep(2000);
            if (j.stopRequested) throw Object.assign(new Error('Stopped'), { stopped: true });
            const st = await aceApi('GET', `/v1/dataset/auto_label_status/${al.task_id}`);
            if (st.total) set({ stage: `Describing your songs (${st.current || 0}/${st.total})`, progress: 0.03 + 0.02 * ((st.current || 0) / st.total) });
            if (st.status === 'completed') break;
            if (st.status === 'failed') throw new Error(st.error || st.progress || 'labeling failed');
            if (Date.now() > until) throw new Error('labeling took too long');
          }
        }
        const ds = await aceApi('GET', '/v1/dataset/samples');
        const saved = saveGeneratedLabels(audioDir, ds.samples, parked);
        j.captions = saved;
        for (const c of saved) log('manager', `Style “${j.name}”: ${c.file}: ${c.caption}${c.bpm ? ` · ${c.bpm} BPM` : ''}${c.keyscale ? ` · ${c.keyscale}` : ''}`);
        if (saved.length < parked.length) log('manager', `Style “${j.name}”: ${parked.length - saved.length} song(s) couldn't be described; they train with the style's name as caption`);
        restoreParkedCaptions(parked.filter((f) => !fs.existsSync(f)));
      } catch (err) {
        if (err.stopped) throw err;
        log('manager', `Style “${j.name}”: describing the songs failed (${err.message}); training with the captions as sent`);
        restoreParkedCaptions(parked);
        await aceApi('POST', '/v1/dataset/scan', {
          audio_dir: audioDir, dataset_name: `mirai_${j.id}`,
          custom_tag: j.trigger, tag_position: 'prepend', all_instrumental: Boolean(j.settings.instrumental),
        }, TRAIN_WAIT.scan);
      }
      saveTrain();
    }

    set({ status: 'preprocessing', stage: 'Encoding audio for training', progress: 0.05 });
    const preLogFrom = logSeq;
    // ACE-Step names the prepared files at random, so files from earlier attempts would pile up next
    // to this run's (and inflate the count below). Start from an empty folder.
    try {
      const tdir = path.join(dir, 'tensors');
      for (const n of fs.readdirSync(tdir)) if (/\.(pt|safetensors|npz)$/i.test(n) || n === 'manifest.json') fs.rmSync(path.join(tdir, n), { force: true });
    } catch { /* no folder yet */ }
    const pre = await aceApi('POST', '/v1/dataset/preprocess_async', { output_dir: path.join(dir, 'tensors'), skip_existing: false });
    if (!pre.task_id) throw new Error(pre.message || 'Preprocessing did not start');
    for (;;) {
      await sleep(2000);
      if (j.stopRequested) throw Object.assign(new Error('Stopped'), { stopped: true });
      const st = await aceApi('GET', `/v1/dataset/preprocess_status/${pre.task_id}`);
      const m = /(\d+)\s*\/\s*(\d+)/.exec(st.progress || '');
      if (m) set({ progress: 0.05 + 0.1 * (Number(m[1]) / Number(m[2])), stage: `Encoding audio (${m[1]}/${m[2]})` });
      if (st.status === 'completed') break;
      if (st.status === 'failed') throw new Error(st.error || st.progress || 'Preprocessing failed');
    }
    // Preprocessing "completes" even if it couldn't read a single song, so check that it produced something.
    const tensors = (() => { try { return fs.readdirSync(path.join(dir, 'tensors')).filter((n) => /\.(pt|safetensors|npz)$/i.test(n)).length; } catch { return 0; } })();
    log('manager', `Style “${j.name}”: ${tensors} of ${j.files.length} song(s) ready for training`);
    if (!tensors) throw new Error(`ACE-Step couldn't prepare any of the songs. ${explainPreprocessFailure(preLogFrom)}`);

    const s = j.settings;
    set({ status: 'training', stage: 'Training', progress: 0.15, lossHistory: [] });
    log('manager', `Style “${j.name}”: training ${s.epochs} epochs (rank ${s.rank}, lr ${s.learningRate})`);
    await aceApi('POST', '/v1/training/start', {
      tensor_dir: path.join(dir, 'tensors'), lora_output_dir: path.join(dir, 'lora'),
      lora_rank: s.rank, lora_alpha: s.rank * 2, lora_dropout: 0.1, learning_rate: s.learningRate,
      // Accumulating over more songs than exist sends every update through ACE-Step's leftover-batch path
      train_epochs: s.epochs, train_batch_size: 1, gradient_accumulation: Math.max(1, Math.min(4, tensors)),
      save_every_n_epochs: Math.max(1, Math.round(s.epochs / 4)), training_shift: 3.0, training_seed: 42,
      gradient_checkpointing: true,
    }, TRAIN_WAIT.start);
    let seenTraining = false;
    const trainStartAt = Date.now();
    let statusFails = 0, nanCount = 0;
    const trainLogFrom = logSeq;
    for (;;) {
      await sleep(3000);
      if (j.stopRequested && !j.stopSent) { j.stopSent = true; aceApi('POST', '/v1/training/stop').catch(() => {}); }
      let st;
      try {
        st = await aceApi('GET', '/v1/training/status');
        statusFails = 0;
      } catch (err) {
        // ACE-Step's status page only fails (HTTP 500) when the loss became NaN/Infinity: it can't put that into JSON.
        if (/HTTP 500/.test(err.message) && ++statusFails >= 3) {
          aceApi('POST', '/v1/training/stop').catch(() => {});
          throw new Error(`ACE-Step's training status keeps failing (HTTP 500). ${explainPreprocessFailure(trainLogFrom).replace(/^.*?Reason from ACE-Step: /, 'Last error: ')}`);
        }
        if (/HTTP 500/.test(err.message)) continue;
        // A dropped connection while the model process is alive is a hiccup (busy server), not a failure.
        if (procs.api.child && /Lost the connection/.test(err.message) && ++statusFails < 10) {
          log('manager', `Style “${j.name}”: status check failed (${err.message.match(/\(([^)]+)\)/)?.[1] || 'connection'}), trying again`);
          continue;
        }
        throw err;
      }
      if (st.is_training) seenTraining = true;
      const hist = (st.loss_history || []);
      const lossHistory = hist.length > 200 ? hist.filter((_, i) => i % Math.ceil(hist.length / 200) === 0) : hist;
      const epoch = Number(st.current_epoch || 0);
      set({
        epoch, step: st.current_step || 0, loss: st.current_loss ?? null, eta: st.estimated_time_remaining || null,
        stage: st.status || 'Training', progress: 0.15 + 0.85 * Math.min(1, epoch / s.epochs),
        lossHistory: lossHistory.map((h) => (Array.isArray(h) ? h[1] : typeof h === 'object' ? h.loss : h)).filter((x) => typeof x === 'number'),
      });
      // Loss turned NaN/Infinity (readable since the JSON fix in pyhooks): the GPU's math broke. Stop and fix the likely cause.
      const lossBad = (typeof st.current_loss === 'string' && /nan|inf/i.test(st.current_loss)) || /Non-finite gradients/i.test(String(st.status || ''));
      if (lossBad && ++nanCount >= 2) {
        aceApi('POST', '/v1/training/stop').catch(() => {});
        throw new Error(nanAdvice());
      }
      if (!lossBad) nanCount = 0;
      // ACE-Step reports some failures only as a status text starting with ❌ (with no error field)
      const failText = typeof st.status === 'string' && /^\s*(?:❌|Error|Failed)/i.test(st.status) ? st.status.replace(/^\s*❌\s*/, '') : null;
      if (!st.is_training && failText) throw new Error(failText);
      // ACE-Step crashes with "float division by zero" right after skipping a step with NaN/Inf gradients
      if (!st.is_training && /division by zero/i.test(String(st.error || ''))) throw new Error(nanAdvice());
      if (seenTraining && !st.is_training) {
        if (/division by zero/i.test(String(st.error || ''))) throw new Error(nanAdvice());
        if (st.error) throw new Error(st.error);
        break;
      }
      if (!seenTraining && st.error) throw new Error(st.error);
      if (!seenTraining && Date.now() - trainStartAt > TRAIN_WAIT.firstStep) throw new Error(`Training never started: ${st.status || 'no status from ACE-Step'}`);
    }
    if (j.stopRequested) throw Object.assign(new Error('Stopped'), { stopped: true });

    // The adapter: lora/final, or the newest checkpoint if training stopped early.
    let lora = path.join(dir, 'lora', 'final');
    if (!fs.existsSync(lora)) {
      const ck = path.join(dir, 'lora', 'checkpoints');
      const all = fs.existsSync(ck) ? fs.readdirSync(ck).map((n) => path.join(ck, n)).filter((p) => fs.statSync(p).isDirectory()) : [];
      all.sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs);
      lora = all[0];
    }
    if (!lora) throw new Error('Training finished but no LoRA was saved');
    lora = adapterDir(lora); // ACE-Step saves the adapter files in an adapter/ subfolder
    // Free the disk: the encoded tensors are only needed for training.
    fs.rm(path.join(dir, 'tensors'), { recursive: true, force: true }, () => {});
    set({ status: 'done', stage: 'Ready', progress: 1, loraPath: lora, finishedAt: Date.now() });
    log('manager', `Style “${j.name}” is ready: ${lora}`);
  } catch (err) {
    const stopped = err.stopped || j.stopRequested;
    set({ status: stopped ? 'stopped' : 'failed', stage: stopped ? 'Stopped' : 'Failed', error: stopped ? null : err.message, finishedAt: Date.now() });
    log('manager', `Style “${j.name}” ${stopped ? 'stopped' : `failed: ${err.message}`}`);
  } finally {
    delete j.stopRequested; delete j.stopSent; saveTrain();
    const next = trainJobs.find((x) => x.status === 'queued');
    if (next) runTraining(next);
    else if (trainingMode) {
      trainingMode = false;
      log('manager', 'Training finished: restarting the model in normal mode for making songs');
      (async () => { try { await stop(procs.api); procs.api.restarts = 0; await cleanStart(procs.api); } catch (e) { log('manager', `Restart failed: ${e.message}`); } })();
    }
  }
}

function startTraining(j) {
  if (activeTraining()) { j.status = 'queued'; j.stage = 'Waiting for the current training to finish'; saveTrain(); return; }
  j.status = 'queued'; saveTrain();
  runTraining(j);
}

const cleanName = (n) => {
  const base = path.basename(String(n || '')).replace(/[^\p{L}\p{N} ._()-]/gu, '').trim();
  const ext = path.extname(base).toLowerCase();
  if (!base || !AUDIO_EXT.has(ext)) throw httpError(400, 'Use .wav, .mp3, .flac, .ogg or .opus files');
  return base;
};

async function handleTraining(req, url, send) {
  const m = url.pathname.match(/^\/train\/jobs(?:\/([a-f0-9]{12}))?(?:\/(file|start|stop))?$/);
  if (!m) return false;
  const [, id, action] = m;
  const j = id ? trainJobs.find((x) => x.id === id) : null;
  if (id && !j) { send(404, { error: 'No such training job' }); return true; }

  if (!id && req.method === 'GET') { send(200, { jobs: trainJobs.map(trainView), active: activeTraining()?.id || null }); return true; }

  if (!id && req.method === 'POST') {
    if (!isInstalled()) throw httpError(400, 'Install ACE-Step on the engine first');
    const b = await readJson(req);
    const name = String(b.name || '').trim().slice(0, 60);
    if (!name) throw httpError(400, 'Name the style');
    const files = (Array.isArray(b.files) ? b.files : []).slice(0, 200);
    if (!files.length) throw httpError(400, 'Add at least one song');
    const clamp = (v, lo, hi, d) => { const n = Number(v); return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : d; };
    const nj = {
      id: randomBytes(6).toString('hex'), name,
      trigger: String(b.trigger || '').trim().slice(0, 40) || name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '_'),
      status: 'uploading', stage: 'Waiting for songs', progress: 0, files: [], createdAt: Date.now(),
      settings: {
        epochs: Math.round(clamp(b.epochs, 1, 1000, 100)), rank: [8, 16, 32, 64, 128].includes(Number(b.rank)) ? Number(b.rank) : 64,
        learningRate: clamp(b.learningRate, 1e-6, 1e-2, 1e-4), instrumental: Boolean(b.instrumental),
      },
    };
    const audio = path.join(jobDir(nj), 'audio');
    await fsp.mkdir(audio, { recursive: true });
    const used = new Set();
    for (const f of files) {
      let name = cleanName(f.name);
      while (used.has(name.toLowerCase())) name = name.replace(/(\.\w+)$/, '_$1');
      used.add(name.toLowerCase());
      const base = path.join(audio, name.slice(0, -path.extname(name).length));
      if (f.caption) await fsp.writeFile(`${base}.caption.txt`, String(f.caption));
      if (f.lyrics && !b.instrumental) await fsp.writeFile(`${base}.lyrics.txt`, String(f.lyrics));
      const meta = {};
      for (const k of ['bpm', 'keyscale', 'timesignature', 'language']) if (f[k]) meta[k] = f[k];
      if (Object.keys(meta).length) await fsp.writeFile(`${base}.json`, JSON.stringify(meta));
      nj.files.push({ name, original: String(f.name), uploaded: false });
    }
    trainJobs.unshift(nj);
    saveTrain();
    log('manager', `New style “${nj.name}” (${nj.files.length} song(s))`);
    send(201, trainView(nj)); return true;
  }

  if (id && action === 'file' && req.method === 'PUT') {
    if (j.status !== 'uploading') throw httpError(409, 'This job is not accepting songs anymore');
    const f = j.files.find((x) => x.original === url.searchParams.get('name') || x.name === url.searchParams.get('name'));
    if (!f) throw httpError(400, 'That file was not listed when the job was created');
    const out = path.join(jobDir(j), 'audio', f.name);
    let size = 0;
    await new Promise((resolve, reject) => {
      const w = fs.createWriteStream(out);
      req.on('data', (c) => { size += c.length; if (size > 300 * 1024 * 1024) { req.destroy(); w.destroy(); reject(httpError(413, 'Song too large')); } });
      req.pipe(w); w.on('finish', resolve); w.on('error', reject); req.on('error', reject);
    });
    f.uploaded = true; f.bytes = size;
    j.stage = `Received ${j.files.filter((x) => x.uploaded).length}/${j.files.length} songs`;
    saveTrain();
    send(200, { ok: true, bytes: size }); return true;
  }

  if (id && action === 'start' && req.method === 'POST') {
    if (['queued', 'scanning', 'preprocessing', 'training'].includes(j.status)) throw httpError(409, 'Already training');
    if (j.status === 'done') throw httpError(409, 'This style is already trained');
    startTraining(j);
    send(200, trainView(j)); return true;
  }

  if (id && action === 'stop' && req.method === 'POST') {
    if (j.status === 'queued' && activeTraining() !== j) { j.status = 'stopped'; j.stage = 'Stopped'; saveTrain(); }
    else j.stopRequested = true;
    send(200, trainView(j)); return true;
  }

  if (id && !action && req.method === 'GET') { send(200, trainView(j)); return true; }

  if (id && !action && req.method === 'DELETE') {
    if (['scanning', 'preprocessing', 'training'].includes(j.status)) throw httpError(409, 'Stop the training first');
    trainJobs = trainJobs.filter((x) => x !== j);
    saveTrain();
    await fsp.rm(jobDir(j), { recursive: true, force: true });
    log('manager', `Deleted style “${j.name}”`);
    send(200, { ok: true }); return true;
  }
  send(405, { error: 'Method not allowed' }); return true;
}

// ---------------------------------------------------------------------------
// System RAM + the service's memory limit. Running out of RAM is what gets the
// whole engine killed (and restarted by systemd), so we watch it closely.
// ---------------------------------------------------------------------------
function readFile(p) { try { return fs.readFileSync(p, 'utf8').trim(); } catch { return null; } }
function cgroupDir() {
  const line = (readFile('/proc/self/cgroup') || '').split('\n').find((l) => l.startsWith('0::'));
  return line ? path.join('/sys/fs/cgroup', line.slice(3)) : null;
}
function memoryInfo() {
  const info = { totalMB: Math.round(os.totalmem() / 1048576), availableMB: Math.round(os.freemem() / 1048576), limitMB: null, usedByServiceMB: null, oomKills: 0 };
  const mi = readFile('/proc/meminfo');
  const avail = mi && /MemAvailable:\s+(\d+)/.exec(mi);
  if (avail) info.availableMB = Math.round(Number(avail[1]) / 1024);
  const cg = cgroupDir();
  if (cg) {
    const max = readFile(path.join(cg, 'memory.max'));
    if (max && max !== 'max') info.limitMB = Math.round(Number(max) / 1048576);
    const cur = readFile(path.join(cg, 'memory.current'));
    if (cur) info.usedByServiceMB = Math.round(Number(cur) / 1048576);
    const ev = readFile(path.join(cg, 'memory.events'));
    const k = ev && /oom_kill (\d+)/.exec(ev);
    if (k) info.oomKills = Number(k[1]);
  }
  return info;
}

// Did the last run end without a clean shutdown (killed, crashed)? A heartbeat file tells us.
const ALIVE_FILE = path.join(DATA, 'alive.json');
let lastUnexpectedExit = null;
{
  const prev = (() => { try { return JSON.parse(fs.readFileSync(ALIVE_FILE, 'utf8')); } catch { return null; } })();
  if (prev) lastUnexpectedExit = { at: prev.t, availableMB: prev.availableMB, generating: prev.generating, version: prev.version };
}
let ramGuardAt = 0;
function ramGuard() {
  const m = memoryInfo();
  const floor = Number(process.env.ENGINE_RAM_FLOOR_MB) || Math.max(1024, Math.round(m.totalMB * 0.06)); // keep at least ~6% (min 1 GB) free for the system
  if (m.availableMB >= floor) return;
  const running = [procs.api, procs.img, procs.vid, procs.ui, procs.llm].filter((p) => p.child);
  if (!running.length || Date.now() - ramGuardAt < 15_000) return;
  ramGuardAt = Date.now(); lastRamKill = Date.now();
  log('manager', `⚠ Server RAM almost full (${(m.availableMB / 1024).toFixed(1)} GB free of ${(m.totalMB / 1024).toFixed(1)} GB). Stopping the model to keep the server responsive. Use a smaller model or LM, or turn off Save memory.`);
  for (const p of running) {
    p.wanted = false; clearTimeout(p.restartTimer);
    try { process.kill(-p.child.pid, 'SIGKILL'); } catch { try { p.child.kill('SIGKILL'); } catch { /* gone */ } }
  }
}

function heartbeat() {
  const m = memoryInfo();
  try { fs.writeFileSync(ALIVE_FILE, JSON.stringify({ t: Date.now(), pid: process.pid, version: VERSION, availableMB: m.availableMB, generating: procs.api.status === 'running' })); } catch { /* ignore */ }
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
    sourcePresent: hasSource(),
    backend: { selected: state.backend, detected: detectBackend(), effective: effectiveBackend(), installedFor: state.installedBackend },
    venv: hasVenv(),
    tools: { uv: findUv(), git: findGit() },
    job,
    api: procView(procs.api),
    ui: procView(procs.ui),
    img: { ...procView(procs.img), loaded: imageInfo.loaded, loading: imageInfo.loading, device: imageInfo.device, lowVram: imageInfo.lowVram },
    oomAt: lastOom || null,
    ramKillAt: lastRamKill || null,
    memory: memoryInfo(),
    vaeOnCpu: memoryEnv().ACESTEP_VAE_ON_CPU === '1',
    attnSafe: memoryEnv().MIRAI_ATTN === 'safe',
    selftest: state.lastSelftest,
    selftestRunning,
    memLevel: { level: state.memLevel || 0, name: MEM_LEVELS[state.memLevel || 0].name, note: MEM_LEVELS[state.memLevel || 0].note, mode: state.env.MIRAI_MEMORY || 'auto' },
    lastUnexpectedExit,
    training: (() => { const a = activeTraining(); return a ? { id: a.id, name: a.name, status: a.status, stage: a.stage, progress: a.progress } : null; })(),
    imageJobs: { queued: imageQueue.filter((j) => j.status === 'queued').length, running: imageQueue.some((j) => j.status === 'running') },
    video: videoStatus(),
    llm: await llmStatus(),
    config: {
      autoStart: state.autoStart,
      autoRestart: state.autoRestart,
      uiPort: state.uiPort,
      image: state.image,
      video: { ...state.video, timings: undefined },
      llm: state.llm,
      webui: { ...state.webui, secretKey: undefined },
      backend: state.backend,
      installedBackend: state.installedBackend,
      rocm: state.rocm,
      env: { ...state.env, ACESTEP_API_KEY: state.env.ACESTEP_API_KEY ? '••••••' : '' },
      hasApiKey: Boolean(state.env.ACESTEP_API_KEY),
      apiKeyApplied: aceKeyApplied(),
    },
    gpu: await refreshGpu(),
    modelGpuMB: modelGpuMB(),
    planner: resolvePlanner(),
    fit: (() => { const f = currentFit(); return { ...f, tips: fitTips(f) }; })(),
    models: { primary: primaryModel(), others: secondModels(), swap: swapSecond() },
    // "Best for this GPU": what Auto picks, which settings follow it, and the defaults Mirai Music should use
    best: (() => {
      const plan = autoPlan();
      if (!plan) return null;
      const v = videoStatus();
      const clip = ['best', 'standard', 'fast'].find((q) => v.qualities?.[q]?.fits !== false) || 'fast';
      return { ...plan, songQuality: primaryModel() === 'acestep-v15-xl-sft' ? 'final' : 'fast', clipQuality: clip, autoFrom: state.autoFrom, bf16BadAuto: state.bf16BadAuto };
    })(),
    user: (() => { try { return os.userInfo().username; } catch { return null; } })(),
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
  // ACE-Step's API key, for Mirai Music (it signs in with the engine token). Empty = ACE-Step is open.
  // `key` is the one the running model accepts (the saved one once the model restarts).
  'GET /ace-key': async () => ({ key: aceKeyInUse(), port: state.env.ACESTEP_API_PORT || '8001', applied: aceKeyApplied() }),
  'POST /ace-key/new': async () => {
    state.env.ACESTEP_API_KEY = newAceKey();
    saveState();
    log('manager', 'Made a new ACE-Step API key. Restart the model to use it; Mirai Music picks it up by itself.');
    return { ok: true, applied: aceKeyApplied() };
  },
  'GET /logs': async (_req, url) => {
    const after = Number(url.searchParams.get('after') || 0);
    const src = url.searchParams.get('src');
    const lines = logs.filter((l) => l.n > after && (!src || l.src === src)).slice(-1000);
    return { lines, last: logSeq };
  },
  'POST /install': async () => {
    // Cancel any pending crash-restart so it can't fire in the middle of the install.
    for (const p of Object.values(procs)) if (!p.child) { p.wanted = false; clearTimeout(p.restartTimer); p.restartTimer = null; if (p.status === 'crashed') p.status = 'stopped'; }
    const switching = isInstalled() && state.installedBackend !== effectiveBackend();
    if (switching && (procs.api.child || procs.ui.child)) throw httpError(409, 'Stop the model and web UI before reinstalling for a different GPU type');
    return runJob(switching ? `Reinstall for ${effectiveBackend().toUpperCase()}` : isInstalled() ? 'Update' : 'Install', installSteps());
  },
  'POST /update': async () => {
    if (!hasSource()) throw httpError(400, 'Not installed yet');
    const wasRunning = Boolean(procs.api.child);
    if (wasRunning) await stop(procs.api);
    const steps = installSteps();
    if (wasRunning) steps.push(['Restarting ACE-Step API', async () => { await refreshGpu(); await writeAceEnv(); start(procs.api, { fromJob: true }); }]);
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
    if (body.image) {
      const im = body.image;
      if (im.enabled !== undefined) state.image.enabled = Boolean(im.enabled);
      if (im.model) state.image.model = String(im.model).trim();
      if (['auto', 'on', 'off'].includes(im.lowVram)) state.image.lowVram = im.lowVram;
      if (im.idleMinutes) state.image.idleMinutes = Math.max(1, Math.min(240, Number(im.idleMinutes)));
    }
    if (body.video) {
      const v = body.video;
      if (v.enabled !== undefined) state.video.enabled = Boolean(v.enabled);
      if (v.model) state.video.model = String(v.model).trim();
      if (['auto', 'full', 'offload', 'low'].includes(v.tier)) { if (v.tier !== state.video.tier && procs.vid.child && !videoBusy) stop(procs.vid).catch(() => {}); state.video.tier = v.tier; }
      if (['auto', 'always', 'never'].includes(v.pauseMusic)) state.video.pauseMusic = v.pauseMusic;
      if (v.idleMinutes) state.video.idleMinutes = Math.max(1, Math.min(240, Number(v.idleMinutes)));
    }
    let llmRestart = false, webuiRestart = false;
    if (body.llm) {
      const l = body.llm, before = JSON.stringify(state.llm);
      if (l.port !== undefined) { const n = Number(l.port); if (!Number.isInteger(n) || n < 1024 || n > 65535) throw httpError(400, 'Ollama port must be 1024–65535'); state.llm.port = n; }
      if (l.network !== undefined) state.llm.network = Boolean(l.network);
      if (l.keepMinutes !== undefined) state.llm.keepMinutes = Math.max(0, Math.min(1440, Number(l.keepMinutes) || 0));
      if (l.contextLength !== undefined) { const c = String(l.contextLength).trim(); if (c && !(Number(c) >= 512 && Number(c) <= 1048576)) throw httpError(400, 'Context length must be empty (automatic) or 512–1048576 tokens'); state.llm.contextLength = c; }
      if (['auto', 'rocm', 'vulkan', 'cpu'].includes(l.gpuBackend)) {
        // Choosing Auto again lets ROCm have another go (e.g. after a driver update)
        if (l.gpuBackend === 'auto' || l.gpuBackend !== state.llm.gpuBackend) state.llm.autoBackend = '';
        state.llm.gpuBackend = l.gpuBackend;
      }
      if (['f16', 'q8_0', 'q4_0'].includes(l.kvCache)) state.llm.kvCache = l.kvCache;
      if (l.loadMinutes !== undefined) state.llm.loadMinutes = Math.max(5, Math.min(120, Number(l.loadMinutes) || 15));
      if (l.modelsDir !== undefined) {
        const d = String(l.modelsDir).trim();
        if (d && !path.isAbsolute(d)) throw httpError(400, 'Use a full path for the models folder, e.g. /mnt/Fukuoka/ollama-models');
        state.llm.modelsDir = d;
      }
      if (l.autoStart !== undefined) state.llm.autoStart = Boolean(l.autoStart);
      if (['auto', 'always', 'never'].includes(l.shareGpu)) state.llm.shareGpu = l.shareGpu;
      const { shareGpu, autoStart, ...a } = state.llm; const b = JSON.parse(before); delete b.shareGpu; delete b.autoStart;
      llmRestart = JSON.stringify(a) !== JSON.stringify(b) && Boolean(procs.llm.child);
    }
    if (body.webui) {
      const w = body.webui;
      if (w.port !== undefined) { const n = Number(w.port); if (!Number.isInteger(n) || n < 1024 || n > 65535) throw httpError(400, 'Open WebUI port must be 1024–65535'); webuiRestart ||= n !== state.webui.port; state.webui.port = n; }
      if (w.signup !== undefined) { webuiRestart ||= Boolean(w.signup) !== state.webui.signup; state.webui.signup = Boolean(w.signup); }
      if (w.name !== undefined && String(w.name).trim()) { webuiRestart ||= String(w.name).trim() !== state.webui.name; state.webui.name = String(w.name).trim().slice(0, 60); }
      if (w.autoStart !== undefined) state.webui.autoStart = Boolean(w.autoStart);
      webuiRestart &&= Boolean(procs.webui.child);
    }
    if (body.backend && ['auto', 'nvidia', 'amd', 'cpu'].includes(body.backend)) state.backend = body.backend;
    if (body.rocm) {
      if (body.rocm.gfx !== undefined) state.rocm.gfx = String(body.rocm.gfx).trim();
      if (body.rocm.device !== undefined) state.rocm.device = String(body.rocm.device).trim();
      if (body.rocm.torchIndex !== undefined) state.rocm.torchIndex = String(body.rocm.torchIndex).trim();
    }
    saveState();
    if (body.env) { state.memLevel = 0; if (body.env.MIRAI_VAE && body.env.MIRAI_VAE !== 'auto') state.vaeCpuAuto = false; if (body.env.MIRAI_ATTN && body.env.MIRAI_ATTN !== 'auto') state.attnSafeAuto = false; saveState(); } // new models or memory mode: try the GPU again
    await writeAceEnv();
    log('manager', 'Settings saved');
    if (llmRestart) { log('manager', 'Restarting Ollama with the new settings'); stop(procs.llm).then(() => cleanStart(procs.llm)).catch((e) => log('manager', `Ollama restart failed: ${e.message}`)); }
    if (webuiRestart || (llmRestart && procs.webui.child && body.llm?.port !== undefined)) { log('manager', 'Restarting Open WebUI with the new settings'); stop(procs.webui).then(() => ensureWebui()).catch((e) => log('manager', `Open WebUI restart failed: ${e.message}`)); }
    return { ok: true, restartNeeded: Boolean(procs.api.child) && Boolean(body.env) };
  },
  // What "Best for this GPU" would pick with these (unsaved) Model settings, for the dashboard.
  'POST /config/preview': async (req) => {
    const body = await readJson(req).catch(() => ({}));
    const env = { ...state.env };
    for (const k of EDITABLE_ENV) if (body.env?.[k] !== undefined && k !== 'ACESTEP_API_KEY') env[k] = String(body.env[k]).trim();
    const plan = autoPlan(env);
    if (!plan) return { plan: null };
    const amd = isAmd();
    const pick = (k, auto) => (env[k] && env[k] !== 'auto' ? env[k] : auto);
    const lm = env.ACESTEP_LM_MODEL_PATH || 'auto';
    const second = ['ACESTEP_CONFIG_PATH2', 'ACESTEP_CONFIG_PATH3'].map((k) => env[k]).filter(Boolean);
    const fit = fitEstimate({
      audioModel: pick('ACESTEP_CONFIG_PATH', plan.audioModel),
      keptModels: second.length && (env.MIRAI_SECOND_MODEL || 'swap') === 'keep' ? second : [],
      planner: lm === 'none' ? null : lm === 'auto' ? plan.plannerModel : lm,
      dtype: amd ? (DTYPES.includes(env.MIRAI_ROCM_DTYPE) ? env.MIRAI_ROCM_DTYPE : plan.dtype) : 'bfloat16',
      int8: env.MIRAI_INT8 === 'on', offload: plan.offload || ['save', 'cpu-planner'].includes(env.MIRAI_MEMORY),
      takes: plan.takes, windows: IS_WIN, gpuMB: modelGpuMB(),
    });
    return { plan, fit };
  },
  'POST /api/start': async () => { await cleanStart(procs.api); return procView(procs.api); },
  'POST /report/silent-audio': async (req) => {
    const body = await readJson(req).catch(() => ({}));
    return handleBadAudio(body.kind === 'static' ? 'static' : 'silent');
  },
  'POST /gpu/selftest': async () => {
    const r = await runSelftest({ apply: true });
    if (r.applied && procs.api.child) setTimeout(async () => { try { await stop(procs.api); procs.api.restarts = 0; await cleanStart(procs.api); } catch (e) { log('manager', e.message); } }, 300);
    return r;
  },
  'POST /gpu/reset-level': async () => { state.memLevel = 0; state.vaeCpuAuto = false; state.attnSafeAuto = false; state.bf16BadAuto = false; saveState(); log('manager', 'Memory mode reset: the model will try the GPU first again'); return { ok: true }; },
  'POST /gpu/free': async () => {
    // Free everything: our own model + cover-art processes and any leftovers.
    await Promise.all([stop(procs.api), stop(procs.img), stop(procs.vid), stop(procs.ui), llmInfo.up ? llmUnload().catch(() => {}) : null]);
    const r = await freeGpu('after stopping the model');
    return { ...r, message: r.killed.length ? `Stopped ${r.killed.length} leftover process(es)` : 'No leftover model processes found' };
  },
  'POST /api/stop': async () => { await stop(procs.api); return procView(procs.api); },
  'POST /api/restart': async () => { await stop(procs.api); procs.api.restarts = 0; await cleanStart(procs.api); return procView(procs.api); },
  'POST /ui/start': async () => { await refreshGpu(); await writeAceEnv(); start(procs.ui); return procView(procs.ui); },
  'POST /ui/stop': async () => { await stop(procs.ui); return procView(procs.ui); },
  'POST /image/start': async () => { await cleanStart(procs.img); return procView(procs.img); },
  'POST /image/stop': async () => { await stop(procs.img); return procView(procs.img); },
  'POST /image/restart': async () => { await stop(procs.img); procs.img.restarts = 0; start(procs.img); return procView(procs.img); },
  'POST /image/install': async () => runJob('Install cover-art support', [['Adding cover-art support (diffusers)', installImageDeps]]),
  'POST /image/generate': async (req) => {
    if (!state.image.enabled) throw httpError(400, 'Cover art is turned off in the engine settings');
    if (!isInstalled()) throw httpError(400, 'Install ACE-Step on the engine first (cover art uses the same Python environment)');
    const body = await readJson(req);
    if (!String(body.prompt || '').trim()) throw httpError(400, 'A prompt is required');
    const j = { id: randomBytes(8).toString('hex'), status: 'queued', createdAt: Date.now(), request: body };
    imageQueue.push(j);
    runImageQueue();
    return { jobId: j.id, position: imageQueue.filter((x) => x.status === 'queued').length };
  },
  'POST /video/install': async () => runJob('Install animated-clip support', [['Adding animated-clip support (Wan 2.2)', installVideoDeps]]),
  'POST /video/stop': async () => { if (videoBusy) throw httpError(409, 'A clip is being made. Wait for it or cancel the clips first'); await stop(procs.vid); return procView(procs.vid); },
  'POST /video/cancel': async () => {
    let n = 0;
    for (const j of videoQueue) if (j.status === 'queued') { j.status = 'cancelled'; j.finishedAt = Date.now(); n += 1; }
    return { cancelled: n };
  },
  'POST /logs/clear': async () => { logs.length = 0; return { ok: true }; },
};

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  const send = (code, obj) => {
    res.writeHead(code, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Authorization, Content-Type', 'Access-Control-Allow-Methods': 'GET, POST, PUT, DELETE, OPTIONS' });
    res.end(JSON.stringify(obj));
  };
  if (req.method === 'OPTIONS') return send(204, {});
  if (url.pathname === '/health') return send(200, { ok: true, name: 'mirai-engine', version: VERSION });
  if ((url.pathname === '/' || url.pathname === '/index.html') && req.method === 'GET') {
    // The dashboard. It signs in by itself, so serving the page is safe.
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-cache' });
    return res.end(UI_HTML);
  }
  // ---- sign-in endpoints (no auth needed) ----
  try {
    if (url.pathname === '/auth/me' && req.method === 'GET') {
      const who = caller(req);
      return send(200, { user: who?.kind === 'session' ? who.username : null, needsSetup: state.users.length === 0, setupOpen: setupOpen() });
    }
    if (url.pathname === '/auth/setup' && req.method === 'POST') {
      const body = await readJson(req);
      // Within the setup window anyone on your network can claim it; afterwards only with the token.
      const viaToken = caller(req)?.kind === 'token' || (body.token && body.token === state.token);
      if (state.users.length) return send(409, { error: 'The engine already has an account. Sign in instead' });
      if (!setupOpen() && !viaToken) return send(403, { error: 'Setup is closed (it stays open for 30 minutes after the engine starts). Restart the engine, or use the engine token from the log' });
      addUser(body.username, body.password);
      newSession(res, findUser(body.username).username);
      log('manager', `Created engine account “${body.username}”`);
      return send(201, { user: findUser(body.username).username });
    }
    if ((url.pathname === '/auth/login' || url.pathname === '/auth/token') && req.method === 'POST') {
      const ip = clientIp(req);
      if (throttled(ip)) return send(429, { error: 'Too many tries. Wait 10 minutes and try again' });
      const body = await readJson(req);
      const u = findUser(body.username);
      const ok = checkPw(body.password || '', u?.hash || 'scrypt$16384$AAAAAAAAAAAAAAAAAAAAAA==$AAAA');
      if (!u || !ok) { failed(ip); return send(401, { error: 'Wrong username or password' }); }
      attempts.delete(ip);
      if (url.pathname === '/auth/token') {
        // For Mirai Music's “connect with username + password”: hand back the API token.
        log('manager', `Mirai Music connected as “${u.username}”`);
        return send(200, { token: state.token, user: u.username, aceKey: aceKeyInUse() });
      }
      newSession(res, u.username);
      return send(200, { user: u.username });
    }
    if (url.pathname === '/auth/logout' && req.method === 'POST') {
      const t = readCookie(req, COOKIE);
      if (t) { sessions.delete(shaHex(t)); saveSessions(); }
      res.setHeader('Set-Cookie', `${COOKIE}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0`);
      return send(200, { ok: true });
    }
  } catch (err) { return send(err.status || 500, { error: err.message }); }

  const who = caller(req);
  if (!who) return send(401, { error: state.users.length ? 'Please sign in' : 'Create the engine account first', needsSetup: state.users.length === 0 });
  // Cookie sessions must come from the dashboard itself (blocks cross-site form posts).
  if (who.kind === 'session' && req.method !== 'GET' && req.headers['x-mirai-engine'] !== '1') return send(403, { error: 'Missing request header' });

  // ---- accounts (signed in) ----
  try {
    if (url.pathname === '/users' && req.method === 'GET') {
      return send(200, { users: state.users.map((u) => ({ username: u.username, createdAt: u.createdAt, you: u.username === who.username })) });
    }
    if (url.pathname === '/users' && req.method === 'POST') {
      const body = await readJson(req);
      addUser(body.username, body.password);
      log('manager', `Added engine account “${body.username}”`);
      return send(201, { ok: true });
    }
    if (url.pathname.startsWith('/users/') && req.method === 'DELETE') {
      const name = decodeURIComponent(url.pathname.slice(7));
      const u = findUser(name);
      if (!u) return send(404, { error: 'No such account' });
      if (state.users.length === 1) return send(400, { error: 'Keep at least one account' });
      if (who.username && u.username === who.username) return send(400, { error: 'You can\'t remove your own account' });
      state.users = state.users.filter((x) => x !== u);
      for (const [k, v] of sessions) if (v.username === u.username) sessions.delete(k);
      saveSessions();
      saveState();
      log('manager', `Removed engine account “${u.username}”`);
      return send(200, { ok: true });
    }
    if (url.pathname === '/account/password' && req.method === 'POST') {
      if (who.kind !== 'session') return send(400, { error: 'Sign in to the dashboard to change a password' });
      const body = await readJson(req);
      const u = findUser(who.username);
      if (!checkPw(body.currentPassword || '', u.hash)) return send(400, { error: 'Your current password is wrong' });
      if (typeof body.newPassword !== 'string' || body.newPassword.length < 8) return send(400, { error: 'Use at least 8 characters for the password' });
      u.hash = hashPw(body.newPassword);
      saveState();
      return send(200, { ok: true });
    }
    if (url.pathname.startsWith('/image/jobs/') && req.method === 'GET') {
      const j = imageQueue.find((x) => x.id === url.pathname.slice(12));
      if (!j) return send(404, { error: 'No such image job (finished jobs are kept for an hour)' });
      const position = j.status === 'queued' ? imageQueue.filter((x) => x.status === 'queued').indexOf(j) + 1 : 0;
      return send(200, { id: j.id, status: j.status, error: j.error || null, position, ...(j.status === 'done' ? j.result : {}) });
    }
    if (url.pathname.startsWith('/train/') && await handleTraining(req, url, send)) return;
    if (url.pathname.startsWith('/video/') && await handleVideo(req, url, res, send)) return;
    if ((url.pathname.startsWith('/llm/') || url.pathname.startsWith('/webui/')) && await handleLlm(req, url, res, send)) return;
    if (url.pathname === '/token' && req.method === 'GET' && who.kind === 'session') {
      return send(200, { token: state.token }); // shown on request in the dashboard (advanced)
    }
  } catch (err) { return send(err.status || 500, { error: err.message }); }

  const handler = routes[`${req.method} ${url.pathname}`];
  if (!handler) return send(404, { error: 'Not found' });
  try { send(200, await handler(req, url)); }
  catch (err) { send(err.status || 500, { error: err.message }); if (!err.status) console.error(err); }
});

server.on('error', (err) => {
  console.error(err.code === 'EADDRINUSE' ? `Port ${PORT} is already in use — is Mirai Engine already running? (set ENGINE_PORT to change it)` : err.message);
  process.exit(1);
});

server.listen(PORT, HOST, async () => {
  console.log(`Mirai Engine ${VERSION} on http://${HOST}:${PORT}`);
  console.log(`ACE-Step folder: ${ACE_DIR}`);
  if (!state.users.length) {
    console.log(`No engine account yet. Open http://<this-machine>:${PORT} within 30 minutes to create one.`);
  }
  console.log(`Engine token: ${state.token}   (only needed for scripts or older Mirai Music; sign in with your username instead)`);
  log('manager', `Mirai Engine ${VERSION} started (${process.platform})`);
  if (lastUnexpectedExit) {
    log('manager', `⚠ The engine stopped unexpectedly around ${new Date(lastUnexpectedExit.at).toLocaleString()}` +
      (lastUnexpectedExit.availableMB != null ? ` (only ${(lastUnexpectedExit.availableMB / 1024).toFixed(1)} GB RAM free just before)` : '') +
      '. This is usually the system running out of RAM. See the RAM notice on the dashboard.');
  }
  const m = memoryInfo();
  log('manager', `RAM: ${(m.availableMB / 1024).toFixed(1)} of ${(m.totalMB / 1024).toFixed(1)} GB free` + (m.limitMB ? ` · service memory limit ${(m.limitMB / 1024).toFixed(1)} GB` : ''));
  heartbeat();
  setInterval(heartbeat, 5000).unref();
  if (process.platform === 'linux') setInterval(ramGuard, 2000).unref();
  // ENGINE_TEST_MODE=1 (the automated tests): never stop other model processes on this machine.
  if (!(state.autoStart && isInstalled()) && process.env.ENGINE_TEST_MODE !== '1') freeGpu('at engine start').catch(() => {});
  // Windows: "auto" GPU type is decided from the adapter list, so read it before the auto-start check.
  if (IS_WIN) await refreshGpu().catch(() => {});
  const safeMode = process.env.ENGINE_SAFE_MODE === '1' || fs.existsSync(path.join(DATA, 'safe-mode'));
  if (state.autoStart && safeMode) {
    log('manager', 'Safe mode (ENGINE_SAFE_MODE or engine-data/safe-mode): not starting the model automatically.');
  } else if (state.autoStart && lastUnexpectedExit) {
    log('manager', '⚠ Not starting the model automatically because the engine stopped unexpectedly last time. Check the settings, then click Start.');
  } else if (state.autoStart && isInstalled() && state.installedBackend !== effectiveBackend()) {
    log('manager', `Not auto-starting: ACE-Step is installed for ${state.installedBackend} but this machine needs ${effectiveBackend()}. Use Reinstall.`);
  } else if (state.autoStart && isInstalled()) {
    cleanStart(procs.api).catch((e) => log('manager', `Auto-start failed: ${e.message}`));
  }
  // Chat models and Open WebUI: Ollama loads no model until a chat asks for one, so it's cheap to start.
  if (!safeMode && process.env.ENGINE_TEST_MODE !== '1') {
    (async () => {
      if (state.llm.autoStart && fs.existsSync(managedOllama())) {
        if ((await llmCheck()).up) log('manager', `An Ollama is already running on port ${portOf(procs.llm)}; the engine uses it as it is.`);
        else await ensureLlm();
      }
      if (state.webui.autoStart && webuiInstalled()) await ensureWebui();
    })().catch((e) => log('manager', `Auto-start of chat models failed: ${e.message}`));
  }
});

async function shutdown() {
  log('manager', 'Shutting down');
  await Promise.all([stop(procs.api), stop(procs.ui), stop(procs.img), stop(procs.vid), stop(procs.webui), stop(procs.llm)]);
  try { fs.rmSync(ALIVE_FILE, { force: true }); } catch { /* ignore */ }
  clearTimeout(sessionSave);
  try { fs.writeFileSync(SESSIONS_FILE, JSON.stringify(Object.fromEntries(sessions)), { mode: 0o600 }); } catch { /* ignore */ }
  process.exit(0);
}
// A bug in one request must never take the whole engine (and the model) down.
process.on('uncaughtException', (err) => { log('manager', `Internal error (kept running): ${err.stack || err.message}`); console.error(err); });
process.on('unhandledRejection', (err) => { log('manager', `Internal error (kept running): ${err?.stack || err}`); console.error(err); });
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
