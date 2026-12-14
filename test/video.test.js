// Animated clips: the engine queues pictures, drives the clip server and hands back the mp4.
// The real clip server needs a GPU, so a small stand-in plays its part here.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs';
import { startEngine, freePort } from './helpers.js';
import { clipRequest, pickTier, estimates, recordTiming, shouldPauseMusic } from '../lib/video.js';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fakeClipServer({ failFirstWithOom = false } = {}) {
  const port = await freePort();
  const seen = [];
  let failed = false;
  const srv = http.createServer(async (req, res) => {
    let body = '';
    for await (const c of req) body += c;
    const send = (code, obj) => { res.writeHead(code, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(obj)); };
    if (req.url === '/health') return send(200, { ok: true, loaded: true, loading: false, progress: 0.5 });
    if (req.url === '/generate') {
      const r = JSON.parse(body);
      seen.push(r);
      if (failFirstWithOom && !failed) { failed = true; return send(500, { error: 'The GPU ran out of memory making the clip (out of memory)' }); }
      assert.ok(fs.existsSync(r.image), 'the picture is on disk for the clip server');
      fs.writeFileSync(r.output, 'fake mp4 ' + fs.readFileSync(r.image, 'utf8'));
      return send(200, { file: r.output, seed: 7, seconds: 42, width: r.width, height: r.height, frames: r.frames, fps: r.fps, tier: r.tier, peakMB: 9000 });
    }
    send(404, {});
  });
  await new Promise((r) => srv.listen(port, '127.0.0.1', r));
  return { port, seen, close: () => new Promise((r) => srv.close(r)) };
}

async function waitJob(e, id) {
  for (let i = 0; i < 100; i++) {
    const r = await e.call('GET', `/video/jobs/${id}`);
    if (['done', 'failed'].includes(r.body.status)) return r.body;
    await sleep(100);
  }
  throw new Error('clip never finished');
}

test('sizes, tiers and estimates follow the card', () => {
  assert.deepEqual(clipRequest('fast', '9:16'), { quality: 'fast', width: 352, height: 640, frames: 49, steps: 20, fps: 24 });
  assert.equal(clipRequest('nonsense').quality, 'fast');
  for (const q of ['fast', 'standard', 'best']) for (const a of ['16:9', '9:16', '1:1']) {
    const r = clipRequest(q, a);
    assert.equal(r.width % 32, 0); assert.equal(r.height % 32, 0); assert.equal((r.frames - 1) % 4, 0);
  }
  assert.equal(pickTier(12 * 1024), 'low');       // RX 6700 XT
  assert.equal(pickTier(24 * 1024), 'offload');   // RX 7900 XTX
  assert.equal(pickTier(48 * 1024), 'full');
  assert.equal(pickTier(12 * 1024, 'offload'), 'offload');
  const small = estimates({ mb: 12 * 1024, vendor: 'amd', tier: 'low', ramTotalMB: 16 * 1024 });
  assert.equal(small.ramOk, false);
  assert.ok(small.qualities.fast.fits);
  assert.ok(small.qualities.fast.seconds < small.qualities.best.seconds);
  const t = recordTiming({}, 'low:fast:16:9', 100, 7000);
  assert.equal(estimates({ mb: 12 * 1024, vendor: 'amd', tier: 'low', timings: t }).qualities.fast.seconds, 100);
  assert.equal(shouldPauseMusic(24 * 1024), true);
  assert.equal(shouldPauseMusic(48 * 1024), false);
});

test('clips are refused while turned off, then made, and the file can be fetched', async (t) => {
  const clip = await fakeClipServer();
  const e = await startEngine({ env: { ENGINE_VIDEO_EXTERNAL: '1' }, state: { video: { port: clip.port } } });
  t.after(async () => { await e.stop(); await clip.close(); });
  const post = (q) => fetch(`${e.url}/video/clips?${q}`, { method: 'POST', headers: { Authorization: 'Bearer test-token' }, body: 'PICTURE' });

  let r = await post('prompt=x');
  assert.equal(r.status, 400);
  assert.match((await r.json()).error, /turned off/);

  const st = await e.call('GET', '/status');
  assert.equal(st.body.video.enabled, false);
  assert.ok(st.body.video.qualities.fast.seconds > 0);

  assert.equal((await e.call('PUT', '/config', { video: { enabled: true, tier: 'low' } })).status, 200);
  r = await post('prompt=' + encodeURIComponent('kawaii future bass, chorus, gentle motion') + '&quality=standard&aspect=9:16&seed=5');
  assert.equal(r.status, 201);
  const { jobId, estimate } = await r.json();
  assert.ok(estimate.seconds > 0);
  const done = await waitJob(e, jobId);
  assert.equal(done.status, 'done', done.error);
  assert.equal(done.width, 544); assert.equal(done.height, 960);
  assert.equal(clip.seen[0].prompt, 'kawaii future bass, chorus, gentle motion');
  assert.equal(clip.seen[0].seed, 5);
  assert.equal(clip.seen[0].tier, 'low');
  const file = await fetch(`${e.url}/video/jobs/${jobId}/file`, { headers: { Authorization: 'Bearer test-token' } });
  assert.equal(file.status, 200);
  assert.equal(file.headers.get('content-type'), 'video/mp4');
  assert.equal(await file.text(), 'fake mp4 PICTURE');
  // The measured time now drives the estimate.
  assert.equal(e.state().video.timings['low:standard:9:16'].sec, 42);
  // Without the token: refused.
  assert.equal((await fetch(`${e.url}/video/jobs/${jobId}/file`)).status, 401);
});

test('a clip that runs out of GPU memory is retried small, streamed from RAM', async (t) => {
  const clip = await fakeClipServer({ failFirstWithOom: true });
  const e = await startEngine({ env: { ENGINE_VIDEO_EXTERNAL: '1' }, state: { video: { port: clip.port, enabled: true, tier: 'offload' } } });
  t.after(async () => { await e.stop(); await clip.close(); });
  const r = await fetch(`${e.url}/video/clips?quality=best`, { method: 'POST', headers: { Authorization: 'Bearer test-token' }, body: 'P' });
  const done = await waitJob(e, (await r.json()).jobId);
  assert.equal(done.status, 'done', done.error);
  assert.deepEqual(done.retried, { quality: 'fast', tier: 'low' });
  assert.equal(clip.seen.length, 2);
  assert.equal(clip.seen[1].width, 640);
  assert.equal(clip.seen[1].tier, 'low');
});
