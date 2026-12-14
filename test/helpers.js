// Starts Mirai Engine on a free port with a throwaway data folder. ENGINE_TEST_MODE keeps it
// from touching the GPU or any model processes already running on this machine.
import { spawn } from 'node:child_process';
import net from 'node:net';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export const freePort = () => new Promise((resolve, reject) => {
  const s = net.createServer();
  s.listen(0, '127.0.0.1', () => { const { port } = s.address(); s.close(() => resolve(port)); });
  s.on('error', reject);
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** { url, dataDir, call(method, path, body), state(), stop() }. Pass `state` to start from an existing state.json. */
export async function startEngine({ state, dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mirai-engine-test-')), env = {} } = {}) {
  if (state) fs.writeFileSync(path.join(dataDir, 'state.json'), JSON.stringify(state));
  const port = await freePort();
  const p = spawn(process.execPath, ['server.js'], {
    cwd: root,
    env: {
      ...process.env, PORT: String(port), ENGINE_HOST: '127.0.0.1', ENGINE_DATA: dataDir, ENGINE_TOKEN: 'test-token',
      ENGINE_TEST_MODE: '1', ENGINE_SAFE_MODE: '1', ENGINE_ADMIN_USER: 'admin', ENGINE_ADMIN_PASSWORD: 'test-password', ...env,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let log = '';
  p.stdout.on('data', (d) => { log += d; });
  p.stderr.on('data', (d) => { log += d; });
  const url = `http://127.0.0.1:${port}`;
  for (let i = 0; ; i++) {
    try { if ((await fetch(`${url}/health`)).ok) break; } catch { /* not up yet */ }
    if (i > 100) { p.kill(); throw new Error(`Engine did not start:\n${log}`); }
    await sleep(100);
  }
  const call = async (method, p2, body, { token = 'test-token' } = {}) => {
    const r = await fetch(url + p2, {
      method, headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    return { status: r.status, body: await r.json().catch(() => null) };
  };
  return {
    url, dataDir, call, log: () => log,
    state: () => JSON.parse(fs.readFileSync(path.join(dataDir, 'state.json'), 'utf8')),
    async stop({ keep = false } = {}) {
      p.kill('SIGTERM');
      await new Promise((r) => { p.once('exit', r); setTimeout(r, 3000); });
      if (!keep) fs.rmSync(dataDir, { recursive: true, force: true });
    },
  };
}
