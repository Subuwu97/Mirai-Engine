// Chat models: Ollama packages, model sizing, the env Ollama starts with, and the engine's routes
// against a stand-in Ollama (the real one needs a download and a GPU).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { startEngine, freePort } from './helpers.js';
import { ollamaAssets, ollamaBinRel, modelFit, suggestions, modelGuide, bestPick, chatBackend, ollamaTrouble, cleanModelName, ollamaEnv, webuiEnv, shouldYield, pullLine } from '../lib/llm.js';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

test('Ollama packages for each machine', () => {
  assert.deepEqual(ollamaAssets({ platform: 'linux', arch: 'x64', vendor: 'nvidia' }).map((a) => a.name), ['ollama-linux-amd64.tar.zst']);
  assert.deepEqual(ollamaAssets({ platform: 'linux', arch: 'x64', vendor: 'amd' }).map((a) => a.name), ['ollama-linux-amd64.tar.zst', 'ollama-linux-amd64-rocm.tar.zst']);
  const win = ollamaAssets({ platform: 'win32', arch: 'x64', vendor: 'amd' });
  assert.deepEqual(win.map((a) => a.name), ['ollama-windows-amd64.zip', 'ollama-windows-amd64-rocm.zip']);
  assert.ok(win.every((a) => a.kind === 'zip' && a.url.startsWith('https://ollama.com/download/')));
  assert.deepEqual(ollamaAssets({ platform: 'linux', arch: 'arm64', vendor: 'amd' }).map((a) => a.name), ['ollama-linux-arm64.tar.zst']);
  assert.throws(() => ollamaAssets({ platform: 'darwin', arch: 'arm64' }));
  assert.equal(ollamaBinRel('win32'), 'ollama.exe');
  assert.equal(ollamaBinRel('linux'), 'bin/ollama');
});

test('model sizing follows the card and the music model', () => {
  assert.equal(modelFit(7, { gpuMB: 12 * 1024, ramMB: 32 * 1024 }), 'gpu');
  assert.equal(modelFit(7, { gpuMB: 12 * 1024, freeMB: 2048, ramMB: 32 * 1024 }), 'split'); // music model holds most of the card
  assert.equal(modelFit(18, { gpuMB: 8 * 1024, ramMB: 16 * 1024 }), 'too-big');
  assert.equal(modelFit(18, { gpuMB: 24 * 1024, ramMB: 32 * 1024 }), 'gpu');
  assert.equal(modelFit(4, { gpuMB: 0, ramMB: 16 * 1024 }), 'split'); // no GPU: CPU and RAM only
  const s = suggestions({ gpuMB: 12 * 1024, ramMB: 16 * 1024 });
  assert.ok(s.length >= 5 && s.every((x) => ['gpu', 'split', 'too-big'].includes(x.fit)));
  assert.equal(cleanModelName(' qwen3.5:9b '), 'qwen3.5:9b');
  assert.equal(cleanModelName('hf.co/bartowski/Some-Model-GGUF:Q4_K_M'), 'hf.co/bartowski/Some-Model-GGUF:Q4_K_M');
  for (const bad of ['', '../etc', 'a b', '-x', 'x;rm']) assert.throws(() => cleanModelName(bad));
});

test('the model guide picks the best model of each kind for the machine', () => {
  const small = modelGuide({ gpuMB: 12 * 1024, ramMB: 32 * 1024 });
  const ids = small.map((c) => c.id);
  for (const id of ['general', 'coding', 'vision', 'reasoning', 'small', 'documents', 'image', 'video']) assert.ok(ids.includes(id), id);
  const best = Object.fromEntries(small.map((c) => [c.id, c.best]));
  assert.equal(best.general, 'gemma4:12b');        // biggest general model that fits 12 GB
  assert.equal(best.coding, 'qwen2.5-coder:7b');   // the 30B coder would be split into RAM
  const big = Object.fromEntries(modelGuide({ gpuMB: 24 * 1024, ramMB: 64 * 1024 }).map((c) => [c.id, c.best]));
  assert.equal(big.coding, 'qwen3-coder:30b');
  assert.equal(big.general, 'qwen3.5:27b');
  // No GPU: the smallest model that runs at all
  const cpu = Object.fromEntries(modelGuide({ gpuMB: 0, ramMB: 16 * 1024 }).map((c) => [c.id, c.best]));
  assert.equal(cpu.general, 'qwen3.5:4b');
  assert.equal(bestPick([{ name: 'a', gb: 30, fit: 'too-big' }]), null);
  // Picture and video models are judged by the caller (the engine knows their memory modes)
  const g = modelGuide({ gpuMB: 8 * 1024, ramMB: 16 * 1024, fitOverride: (c) => (c.runs === 'video' ? 'too-big' : null) });
  assert.equal(g.find((c) => c.id === 'video').best, null);
  // Next to the running music model
  const beside = modelGuide({ gpuMB: 24 * 1024, freeMB: 6 * 1024, ramMB: 32 * 1024 }).find((c) => c.id === 'general').models;
  assert.equal(beside.find((m) => m.name === 'qwen3.5:4b').besideMusic, true);
  assert.equal(beside.find((m) => m.name === 'qwen3.5:27b').besideMusic, false);
});

test('Ollama and Open WebUI environments', () => {
  const llm = { port: 11434, network: false, keepMinutes: 5, contextLength: '', vulkan: 'auto' };
  const small = ollamaEnv({ llm, gpuMB: 12 * 1024, vendor: 'amd', rocm: { gfx: '10.3.0', device: '1' }, modelsDir: '/m' });
  assert.equal(small.OLLAMA_HOST, '127.0.0.1:11434');
  assert.equal(small.OLLAMA_MODELS, '/m');
  assert.equal(small.OLLAMA_KEEP_ALIVE, '5m');
  assert.equal(small.OLLAMA_MAX_LOADED_MODELS, '1');
  assert.equal(small.HSA_OVERRIDE_GFX_VERSION, '10.3.0');
  assert.equal(small.ROCR_VISIBLE_DEVICES, '1');
  assert.equal(small.OLLAMA_VULKAN, '0', 'ROCm only, so a ROCm failure shows');
  assert.equal(small.OLLAMA_LOAD_TIMEOUT, '15m');
  const win = ollamaEnv({ llm, gpuMB: 12 * 1024, vendor: 'amd', rocm: { device: '0' }, modelsDir: 'C:\\m', isWin: true });
  assert.equal(win.HIP_VISIBLE_DEVICES, '0');
  const big = ollamaEnv({ llm: { ...llm, network: true, contextLength: '16384', gpuBackend: 'cpu', keepMinutes: 0 }, gpuMB: 24 * 1024, vendor: 'nvidia', modelsDir: '/m' });
  assert.equal(big.OLLAMA_HOST, '0.0.0.0:11434');
  assert.equal(big.OLLAMA_CONTEXT_LENGTH, '16384');
  assert.equal(big.OLLAMA_VULKAN, '0');
  assert.equal(big.OLLAMA_KEEP_ALIVE, '0m');
  assert.equal(big.OLLAMA_MAX_LOADED_MODELS, undefined);
  assert.equal(big.OLLAMA_KV_CACHE_TYPE, undefined);
  const kv = ollamaEnv({ llm: { ...llm, kvCache: 'q8_0' }, gpuMB: 24 * 1024, vendor: 'amd', modelsDir: '/m' });
  assert.equal(kv.OLLAMA_KV_CACHE_TYPE, 'q8_0'); assert.equal(kv.OLLAMA_FLASH_ATTENTION, '1');
  const w = webuiEnv({ webui: { secretKey: 'k', signup: false }, ollamaUrl: 'http://127.0.0.1:11434', dataDir: '/d' });
  assert.equal(w.OLLAMA_BASE_URL, 'http://127.0.0.1:11434');
  assert.equal(w.WEBUI_SECRET_KEY, 'k');
  assert.equal(w.ENABLE_SIGNUP, 'False');
  assert.equal(w.CUDA_VISIBLE_DEVICES, '');
});

test('Radeons: ROCm, or Vulkan once ROCm failed here', () => {
  const llm = { port: 11434, keepMinutes: 5 };
  assert.equal(chatBackend({}, 'amd'), 'rocm');
  assert.equal(chatBackend({ autoBackend: 'vulkan' }, 'amd'), 'vulkan');
  assert.equal(chatBackend({ gpuBackend: 'rocm', autoBackend: 'vulkan' }, 'amd'), 'rocm', 'a choice beats the automatic switch');
  assert.equal(chatBackend({ vulkan: 'off' }, 'amd'), 'rocm', 'old setting');
  assert.equal(chatBackend({}, 'nvidia'), 'gpu');
  assert.equal(chatBackend({}, 'cpu'), 'cpu');
  const vk = ollamaEnv({ llm: { ...llm, autoBackend: 'vulkan' }, gpuMB: 24576, vendor: 'amd', rocm: { gfx: '11.0.0', device: '0' }, modelsDir: '/m' });
  assert.equal(vk.OLLAMA_VULKAN, '1');
  assert.equal(vk.ROCR_VISIBLE_DEVICES, '-1');
  assert.equal(vk.HSA_OVERRIDE_GFX_VERSION, undefined);
  assert.deepEqual(ollamaTrouble('level=ERROR msg="error loading llama server" error="timed out waiting for llama-server to start - progress 0.00 - "'), { kind: 'load-timeout', progress: 0 });
  assert.deepEqual(ollamaTrouble('Error: timed out waiting for llama runner to start - progress 0.73 -'), { kind: 'load-timeout', progress: 0.73 });
  assert.deepEqual(ollamaTrouble('timed out waiting for llama-server to start -'), { kind: 'load-timeout', progress: null });
  assert.deepEqual(ollamaTrouble('level=WARN msg="failure during GPU discovery" error="timeout"'), { kind: 'gpu-discovery' });
  assert.equal(ollamaTrouble('level=INFO msg="llama runner started in 3.2 seconds"'), null);
});

test('when the chat model gives the GPU back', () => {
  assert.equal(shouldYield({ gpuMB: 24576, musicNeedMB: 20000, llmVramMB: 5000 }), true);
  assert.equal(shouldYield({ gpuMB: 49152, musicNeedMB: 20000, llmVramMB: 5000 }), false);
  assert.equal(shouldYield({ setting: 'always', gpuMB: 49152, musicNeedMB: 1, llmVramMB: 1 }), true);
  assert.equal(shouldYield({ setting: 'never', gpuMB: 8192, musicNeedMB: 8000, llmVramMB: 8000 }), false);
  assert.equal(shouldYield({ gpuMB: 8192, musicNeedMB: 8000, llmVramMB: 0 }), false);
  assert.deepEqual(pullLine({ status: 'pulling abc', total: 200, completed: 50 }), { status: 'pulling abc', completed: 50, total: 200, percent: 25, error: null });
});

async function fakeOllama() {
  const port = await freePort();
  const seen = [];
  let loaded = [{ name: 'qwen3.5:4b', model: 'qwen3.5:4b', size: 5 * 1073741824, size_vram: 4 * 1073741824 }];
  const models = [{ name: 'qwen3.5:4b', size: 4 * 1073741824, details: { parameter_size: '4B', quantization_level: 'Q4_K_M' } }];
  const srv = http.createServer(async (req, res) => {
    let body = '';
    for await (const c of req) body += c;
    seen.push({ method: req.method, url: req.url, body, auth: req.headers.authorization });
    const json = (code, obj) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)); };
    if (req.url === '/api/version') return json(200, { version: '0.40.12' });
    if (req.url === '/api/ps') return json(200, { models: loaded });
    if (req.url === '/api/tags') return json(200, { models });
    if (req.url === '/api/generate') { const b = JSON.parse(body); if (b.keep_alive === 0) loaded = loaded.filter((m) => m.name !== b.model); return json(200, { done: true }); }
    if (req.url === '/api/pull') {
      const b = JSON.parse(body);
      res.writeHead(200, { 'Content-Type': 'application/x-ndjson' });
      if (b.model === 'nope:1b') { res.end(JSON.stringify({ error: 'pull model manifest: file does not exist' }) + '\n'); return; }
      res.write(JSON.stringify({ status: 'pulling manifest' }) + '\n');
      res.write(JSON.stringify({ status: 'pulling abc', total: 100, completed: 40 }) + '\n');
      await sleep(50);
      res.write(JSON.stringify({ status: 'pulling abc', total: 100, completed: 100 }) + '\n');
      models.push({ name: b.model, size: 1e9, details: {} });
      res.end(JSON.stringify({ status: 'success' }) + '\n');
      return;
    }
    if (req.url === '/v1/chat/completions') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n');
      await sleep(30);
      res.end('data: [DONE]\n\n');
      return;
    }
    json(404, { error: 'not found' });
  });
  await new Promise((r) => srv.listen(port, '127.0.0.1', r));
  return { port, seen, close: () => new Promise((r) => srv.close(r)) };
}

test('without Ollama: status, models and the proxy explain what to do', async () => {
  const port = await freePort(); // nothing listens here
  const e = await startEngine({ state: { llm: { port } } });
  try {
    const s = await e.call('GET', '/status');
    assert.equal(s.status, 200);
    assert.equal(s.body.llm.up, false);
    assert.equal(s.body.config.webui.secretKey, undefined, 'the Open WebUI secret never leaves the engine');
    assert.ok(e.state().webui.secretKey.length >= 32);
    const m = await e.call('GET', '/llm/models');
    assert.equal(m.body.up, false);
    assert.ok(m.body.suggestions.length > 0);
    const chat = await e.call('POST', '/llm/v1/chat/completions', { model: 'x', messages: [] });
    assert.equal(chat.status, 503);
    assert.match(chat.body.error, /Ollama/);
    assert.equal((await e.call('POST', '/llm/v1/chat/completions', {}, { token: null })).status, 401, 'the proxy needs the engine token');
    assert.equal((await e.call('PUT', '/config', { llm: { modelsDir: 'relative/path' } })).status, 400);
    assert.equal((await e.call('PUT', '/config', { llm: { contextLength: '12' } })).status, 400);
    assert.equal((await e.call('PUT', '/config', { webui: { port: 80 } })).status, 400);
    const ok = await e.call('PUT', '/config', { llm: { keepMinutes: 2, shareGpu: 'always', contextLength: '8192' }, webui: { signup: true, port: 3123 } });
    assert.equal(ok.status, 200);
    assert.equal(ok.body.restartNeeded, false, 'chat settings don\'t ask to restart the music model');
    const st = e.state();
    assert.equal(st.llm.keepMinutes, 2); assert.equal(st.llm.shareGpu, 'always'); assert.equal(st.llm.contextLength, '8192');
    assert.equal(st.webui.signup, true); assert.equal(st.webui.port, 3123);
    assert.equal((await e.call('POST', '/webui/start')).status, 400, 'Open WebUI has to be installed first');
    const guide = await e.call('GET', '/llm/guide');
    assert.equal(guide.status, 200);
    assert.equal(guide.body.ollama.installed, false);
    const image = guide.body.categories.find((c) => c.id === 'image');
    assert.equal(image.models.find((m) => m.name === 'cagliostrolab/animagine-xl-4.0').installed, true, 'the cover-art model in use shows as installed');
  } finally { await e.stop(); }
});

test('with an Ollama running: models, downloads, unload and the OpenAI-style proxy', async () => {
  const o = await fakeOllama();
  const e = await startEngine({ state: { llm: { port: o.port } } });
  try {
    const m = await e.call('GET', '/llm/models');
    assert.equal(m.body.up, true);
    assert.equal(m.body.models[0].name, 'qwen3.5:4b');
    assert.equal(m.body.loaded[0].vramMB, 4096);
    const s = await e.call('GET', '/status');
    assert.equal(s.body.llm.external, true, 'an Ollama the engine didn\'t start is used as it is');
    assert.equal((await e.call('POST', '/llm/start')).status, 409);

    assert.equal((await e.call('POST', '/llm/pull', { name: 'bad name!' })).status, 400);
    await e.call('POST', '/llm/pull', { name: 'gemma4:12b' });
    await e.call('POST', '/llm/pull', { name: 'nope:1b' });
    let pulls = [];
    for (let i = 0; i < 50; i++) {
      pulls = (await e.call('GET', '/llm/status')).body.pulls;
      if (pulls.length === 2 && pulls.every((p) => p.finishedAt)) break;
      await sleep(100);
    }
    const good = pulls.find((p) => p.name === 'gemma4:12b'), bad = pulls.find((p) => p.name === 'nope:1b');
    assert.equal(good.status, 'success'); assert.equal(good.percent, 100); assert.equal(good.error, null);
    assert.match(bad.error, /ollama\.com\/library/);

    const u = await e.call('POST', '/llm/unload', {});
    assert.deepEqual(u.body.unloaded, ['qwen3.5:4b']);
    assert.ok(o.seen.some((r) => r.url === '/api/generate' && JSON.parse(r.body).keep_alive === 0));

    // Streaming chat through the engine, with the engine token; Ollama never sees the token
    const r = await fetch(`${e.url}/llm/v1/chat/completions`, { method: 'POST', headers: { Authorization: 'Bearer test-token', 'Content-Type': 'application/json' }, body: JSON.stringify({ model: 'qwen3.5:4b', stream: true, messages: [{ role: 'user', content: 'hi' }] }) });
    assert.equal(r.status, 200);
    assert.match(r.headers.get('content-type'), /event-stream/);
    const text = await r.text();
    assert.match(text, /"Hi"/); assert.match(text, /\[DONE\]/);
    const fwd = o.seen.find((x) => x.url === '/v1/chat/completions');
    assert.equal(fwd.auth, undefined);
    assert.equal(JSON.parse(fwd.body).messages[0].content, 'hi');
    const guide = (await e.call('GET', '/llm/guide')).body;
    const general = guide.categories.find((c) => c.id === 'general').models;
    assert.equal(general.find((m) => m.name === 'qwen3.5:4b').installed, true);
    assert.equal(general.find((m) => m.name === 'gemma4:12b').installed, true, 'just downloaded');
    assert.equal(general.find((m) => m.name === 'qwen3.5:27b').installed, false);
    const tags = await e.call('GET', '/llm/api/tags');
    assert.ok(tags.body.models.some((x) => x.name === 'gemma4:12b'));
  } finally { await e.stop(); await o.close(); }
});

test('the engine starts and stops its own Ollama with the settings', { skip: process.platform === 'win32' }, async () => {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const os = await import('node:os');
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mirai-engine-test-'));
  // A stand-in `ollama` that serves the version on OLLAMA_HOST and reports the environment it got
  const bin = path.join(dataDir, 'ollama', 'bin', 'ollama');
  fs.mkdirSync(path.dirname(bin), { recursive: true });
  fs.writeFileSync(bin, `#!${process.execPath}
const http = require('http');
if (process.argv[2] === '--version') { console.log('ollama version is 0.40.12'); process.exit(0); }
const [host, port] = process.env.OLLAMA_HOST.split(':');
const env = { OLLAMA_MODELS: process.env.OLLAMA_MODELS, OLLAMA_KEEP_ALIVE: process.env.OLLAMA_KEEP_ALIVE, OLLAMA_CONTEXT_LENGTH: process.env.OLLAMA_CONTEXT_LENGTH, cwd: process.cwd() };
http.createServer((q, s) => { s.setHeader('Content-Type', 'application/json');
  if (q.url === '/api/version') return s.end(JSON.stringify({ version: '0.40.12' }));
  if (q.url === '/api/ps') return s.end(JSON.stringify({ models: [] }));
  if (q.url === '/api/tags') return s.end(JSON.stringify({ models: [], env }));
  s.statusCode = 404; s.end('{}'); }).listen(Number(port), host);
`, { mode: 0o755 });
  const port = await freePort();
  const e = await startEngine({ dataDir, state: { llm: { port, keepMinutes: 3, contextLength: '8192', modelsDir: path.join(dataDir, 'models-elsewhere') } } });
  try {
    const r = await e.call('POST', '/llm/start');
    assert.equal(r.status, 200, JSON.stringify(r.body));
    let s;
    for (let i = 0; i < 50; i++) { s = (await e.call('GET', '/llm/status')).body; if (s.up && s.status === 'running') break; await sleep(200); }
    assert.equal(s.up, true); assert.equal(s.external, false); assert.equal(s.managed, true);
    const tags = await e.call('GET', '/llm/api/tags');
    assert.equal(tags.body.env.OLLAMA_MODELS, path.join(dataDir, 'models-elsewhere'));
    assert.equal(tags.body.env.OLLAMA_KEEP_ALIVE, '3m');
    assert.equal(tags.body.env.OLLAMA_CONTEXT_LENGTH, '8192');
    assert.equal(fs.realpathSync(tags.body.env.cwd), fs.realpathSync(path.join(dataDir, 'ollama')));
    await e.call('POST', '/llm/stop');
    s = (await e.call('GET', '/llm/status')).body;
    assert.equal(s.status, 'stopped'); assert.equal(s.up, false);
  } finally { await e.stop(); }
});

test('a Radeon whose ROCm never answers switches the chat models to Vulkan', { skip: process.platform === 'win32' }, async () => {
  const fs = await import('node:fs');
  const path = await import('node:path');
  const os = await import('node:os');
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mirai-engine-test-'));
  const bin = path.join(dataDir, 'ollama', 'bin', 'ollama');
  fs.mkdirSync(path.dirname(bin), { recursive: true });
  // Stand-in: with ROCm visible, loading a model "hangs" like Ollama's ROCm 7 on an old driver
  fs.writeFileSync(bin, `#!${process.execPath}
const http = require('http');
if (process.argv[2] === '--version') { console.log('ollama version is 0.40.12'); process.exit(0); }
const [host, port] = process.env.OLLAMA_HOST.split(':');
const rocm = process.env.ROCR_VISIBLE_DEVICES !== '-1';
http.createServer((q, s) => { s.setHeader('Content-Type', 'application/json');
  if (q.url === '/api/version') return s.end(JSON.stringify({ version: '0.40.12' }));
  if (q.url === '/api/ps') return s.end(JSON.stringify({ models: [] }));
  if (q.url === '/api/tags') return s.end(JSON.stringify({ models: [], env: { ROCR: process.env.ROCR_VISIBLE_DEVICES || '', VULKAN: process.env.OLLAMA_VULKAN || '', TIMEOUT: process.env.OLLAMA_LOAD_TIMEOUT } }));
  if (q.url === '/v1/chat/completions') {
    if (rocm) { console.error('time=x level=ERROR source=sched.go msg="error loading llama server" error="timed out waiting for llama-server to start - progress 0.00 - "'); s.statusCode = 500; return s.end(JSON.stringify({ error: 'timed out waiting for llama-server to start - progress 0.00 - ' })); }
    return s.end(JSON.stringify({ choices: [{ message: { content: 'hi from vulkan' } }] }));
  }
  s.statusCode = 404; s.end('{}'); }).listen(Number(port), host);
`, { mode: 0o755 });
  const port = await freePort();
  const e = await startEngine({ dataDir, state: { backend: 'amd', llm: { port } } });
  try {
    assert.equal((await e.call('POST', '/llm/start')).status, 200);
    const waitUp = async () => { for (let i = 0; i < 60; i++) { const s = (await e.call('GET', '/llm/status')).body; if (s.up && s.status === 'running') return s; await sleep(200); } throw new Error('Ollama stand-in did not come up'); };
    let s = await waitUp();
    assert.equal(s.route, 'rocm');
    assert.equal((await e.call('GET', '/llm/api/tags')).body.env.VULKAN, '0');
    const first = await e.call('POST', '/llm/v1/chat/completions', { model: 'm', messages: [] });
    assert.equal(first.status, 500);
    // The engine saw the timeout in Ollama's log, switched to Vulkan and restarted Ollama
    for (let i = 0; i < 50 && e.state().llm.autoBackend !== 'vulkan'; i++) await sleep(100);
    assert.equal(e.state().llm.autoBackend, 'vulkan');
    await sleep(1500);
    s = await waitUp();
    assert.equal(s.route, 'vulkan');
    const env = (await e.call('GET', '/llm/api/tags')).body.env;
    assert.equal(env.ROCR, '-1'); assert.equal(env.VULKAN, '1'); assert.equal(env.TIMEOUT, '15m');
    const again = await e.call('POST', '/llm/v1/chat/completions', { model: 'm', messages: [] });
    assert.equal(again.status, 200);
    assert.match(JSON.stringify(again.body), /hi from vulkan/);
    const logs = (await e.call('GET', '/logs')).body;
    assert.match(JSON.stringify(logs), /Switching chat models to Vulkan/);
    // Choosing Auto again lets ROCm try again
    await e.call('PUT', '/config', { llm: { gpuBackend: 'auto' } });
    assert.equal(e.state().llm.autoBackend, '');
  } finally { await e.stop(); }
});
