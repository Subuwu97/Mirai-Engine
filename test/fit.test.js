import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fitEstimate, fitAdvice, plannerSize, bestSetup, describeSetup, coverArtFits } from '../lib/fit.js';

const GB = 1024;
const GB24 = 24 * GB;

test('fit: XL in float32 with the 4B planner does not fit a 24 GB card, and the advice says what to change', () => {
  const est = fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-4B', dtype: 'float32', gpuMB: GB24 });
  assert.equal(est.fits, false);
  assert.ok(est.needGB > 24, `need ${est.needGB}`);
  const tips = fitAdvice(est, { amd: true, dtype: 'float32', planner: 'acestep-5Hz-lm-4B' });
  assert.match(tips[0], /Best for this GPU/);
  assert.ok(tips.some((t) => /bfloat16/.test(t)));
  assert.ok(tips.some((t) => /1\.7B/.test(t)));
  // Already on Auto: no point telling them to switch to it
  assert.ok(!fitAdvice(est, { amd: true, dtype: 'float32', auto: true }).some((t) => /Best for this GPU/.test(t)));
});

test('fit: what fits a 24 GB card', () => {
  const fit = (o) => fitEstimate({ audioModel: 'acestep-v15-xl-sft', gpuMB: GB24, ...o }).fits;
  assert.equal(fit({ planner: 'acestep-5Hz-lm-1.7B', dtype: 'bfloat16', takes: 2 }), true);
  // The 4B planner next to XL leaves too little room for the takes' working memory
  assert.equal(fit({ planner: 'acestep-5Hz-lm-4B', dtype: 'bfloat16', takes: 2 }), false);
  // XL in float32 nearly fills a 24 GB card by itself
  assert.equal(fit({ planner: 'acestep-5Hz-lm-1.7B', dtype: 'float32' }), false);
  // More takes need more room; Windows keeps some for the desktop
  assert.ok(fitEstimate({ audioModel: 'acestep-v15-xl-sft', takes: 4, gpuMB: GB24 }).needGB > fitEstimate({ audioModel: 'acestep-v15-xl-sft', takes: 1, gpuMB: GB24 }).needGB);
  assert.ok(fitEstimate({ audioModel: 'acestep-v15-turbo', gpuMB: GB24, windows: true }).limitGB < fitEstimate({ audioModel: 'acestep-v15-turbo', gpuMB: GB24 }).limitGB);
  // Offload: only the biggest part sits on the GPU
  assert.equal(fit({ planner: 'acestep-5Hz-lm-4B', dtype: 'bfloat16', offload: true, takes: 2 }), true);
  // Unknown GPU size: never warn
  assert.equal(fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-4B', dtype: 'float32', gpuMB: 0 }).fits, true);
  assert.deepEqual(fitAdvice({ fits: true }), []);
});

test('fit: a second model kept in memory counts, planner names parse', () => {
  const one = fitEstimate({ audioModel: 'acestep-v15-turbo', planner: null, gpuMB: GB24 });
  const two = fitEstimate({ audioModel: 'acestep-v15-turbo', keptModels: ['acestep-v15-xl-sft'], planner: null, gpuMB: GB24 });
  assert.ok(two.needGB > one.needGB + 8);
  assert.equal(plannerSize('acestep-5Hz-lm-0.6B'), '0.6B');
  assert.equal(plannerSize(null), null);
});

test('best setup: RX 7900 XTX (24 GB, AMD, Windows) gets XL SFT in bfloat16 with the 1.7B planner and 2 takes', () => {
  const s = bestSetup({ gpuMB: GB24, amd: true, windows: true });
  assert.deepEqual([s.audioModel, s.planner, s.dtype, s.offload, s.takes], ['acestep-v15-xl-sft', '1.7B', 'bfloat16', false, 2]);
  assert.ok(s.fitsCard);
  assert.match(describeSetup(s, { amd: true }), /xl-sft, planner 1\.7B, bfloat16, all on the GPU, 2 takes/);
  // After a broken song in bfloat16, Auto stays in float32: XL doesn't fit with a planner, so the 2B SFT model
  const f = bestSetup({ gpuMB: GB24, amd: true, windows: true, allowBf16: false });
  assert.deepEqual([f.audioModel, f.planner, f.dtype, f.offload], ['acestep-v15-sft', '1.7B', 'float32', false]);
});

test('best setup: other cards', () => {
  const pick = (gb, o = {}) => { const s = bestSetup({ gpuMB: gb * GB, ...o }); return [s.audioModel.replace('acestep-v15-', ''), s.planner, s.takes]; };
  assert.deepEqual(pick(24), ['xl-sft', '1.7B', 2]);         // NVIDIA always runs bfloat16
  assert.deepEqual(pick(32), ['xl-sft', '4B', 2]);
  assert.deepEqual(pick(16), ['xl-sft', '0.6B', 1]);
  assert.deepEqual(pick(12), ['sft', '0.6B', 1]);
  assert.equal(bestSetup({ gpuMB: 8 * GB }).planner, '0.6B'); // tight, but Simple mode keeps working
  assert.equal(bestSetup({ gpuMB: 6 * GB }).planner, null);
  // A big AMD card keeps float32, the tested path
  assert.equal(bestSetup({ gpuMB: 48 * GB, amd: true }).dtype, 'float32');
});

test('best setup: settings picked by hand are kept and the rest is chosen around them', () => {
  const s = bestSetup({ gpuMB: GB24, amd: true, windows: true, fixed: { planner: '4B' } });
  assert.equal(s.planner, '4B');
  assert.equal(s.audioModel, 'acestep-v15-xl-sft');
  const f = bestSetup({ gpuMB: GB24, amd: true, windows: true, fixed: { dtype: 'float32', audioModel: 'acestep-v15-xl-sft' } });
  assert.equal(f.dtype, 'float32'); assert.equal(f.audioModel, 'acestep-v15-xl-sft');
  assert.equal(bestSetup({ gpuMB: GB24, fixed: { planner: 'none' } }).planner, null);
});

test('/status: a setup picked by hand that is too big gets a warning; Best for this GPU fixes it', async (t) => {
  const { startEngine } = await import('./helpers.js');
  const e = await startEngine({
    env: { ENGINE_SIMULATE_GPU_MB: String(GB24) },
    state: { envRev: 4, installedBackend: 'amd', env: { ACESTEP_CONFIG_PATH: 'acestep-v15-xl-sft', ACESTEP_LM_MODEL_PATH: 'acestep-5Hz-lm-4B', MIRAI_ROCM_DTYPE: 'float32' } },
  });
  t.after(() => e.stop());
  const st = (await e.call('GET', '/status')).body;
  assert.equal(st.fit.fits, false, JSON.stringify(st.fit));
  assert.equal(st.fit.haveGB, 24);
  assert.match(st.fit.tips.join(' '), /Best for this GPU/);
  assert.equal(st.best.auto.audioModel, false);

  // The dashboard previews Auto before saving
  const pv = await e.call('POST', '/config/preview', { env: { ACESTEP_CONFIG_PATH: 'auto', ACESTEP_LM_MODEL_PATH: 'auto', MIRAI_ROCM_DTYPE: 'auto' } });
  assert.equal(pv.status, 200, JSON.stringify(pv.body));
  assert.equal(pv.body.plan.audioModel, 'acestep-v15-xl-sft');
  assert.equal(pv.body.fit.fits, true);

  const put = await e.call('PUT', '/config', { env: { ACESTEP_CONFIG_PATH: 'auto', ACESTEP_LM_MODEL_PATH: 'auto', MIRAI_ROCM_DTYPE: 'auto' } });
  assert.equal(put.status, 200, JSON.stringify(put.body));
  const after = (await e.call('GET', '/status')).body;
  assert.equal(after.models.primary, 'acestep-v15-xl-sft');
  assert.equal(after.planner.model, 'acestep-5Hz-lm-1.7B');
  assert.equal(after.best.dtype, 'bfloat16');
  assert.equal(after.best.takes, 2);
  assert.equal(after.best.songQuality, 'final');
  assert.equal(after.fit.fits, true, JSON.stringify(after.fit));
  assert.equal(after.memLevel.mode, 'auto');

  // A silent song in Auto's bfloat16: back to float32 for good, and Auto re-plans around it
  const bad = await e.call('POST', '/report/silent-audio', { kind: 'silent' });
  assert.equal(bad.body.switched, true, JSON.stringify(bad.body));
  assert.match(bad.body.applied.join(' '), /float32/);
  const fp32 = (await e.call('GET', '/status')).body;
  assert.equal(fp32.best.dtype, 'float32');
  assert.equal(fp32.best.bf16BadAuto, true);
  assert.equal(fp32.fit.fits, true, JSON.stringify(fp32.fit));
});

test('upgrade: Model settings from before move to Auto once, and what they were is kept', async (t) => {
  const { startEngine } = await import('./helpers.js');
  const e = await startEngine({
    env: { ENGINE_SIMULATE_GPU_MB: String(GB24) },
    state: { envRev: 3, installedBackend: 'amd', env: { ACESTEP_CONFIG_PATH: 'acestep-v15-xl-sft', ACESTEP_LM_MODEL_PATH: 'acestep-5Hz-lm-4B', MIRAI_ROCM_DTYPE: 'float32', ACESTEP_API_KEY: 'k' } },
  });
  t.after(() => e.stop());
  const s = e.state();
  assert.equal(s.envRev, 4);
  assert.equal(s.env.ACESTEP_CONFIG_PATH, 'auto');
  assert.equal(s.env.ACESTEP_LM_MODEL_PATH, 'auto');
  assert.equal(s.env.MIRAI_ROCM_DTYPE, 'auto');
  assert.deepEqual(s.autoFrom.env, { ACESTEP_CONFIG_PATH: 'acestep-v15-xl-sft', ACESTEP_LM_MODEL_PATH: 'acestep-5Hz-lm-4B', MIRAI_ROCM_DTYPE: 'float32' });
  // Picking one by hand afterwards sticks across restarts
  await e.call('PUT', '/config', { env: { ACESTEP_LM_MODEL_PATH: 'acestep-5Hz-lm-0.6B' } });
  assert.equal(e.state().env.ACESTEP_LM_MODEL_PATH, 'acestep-5Hz-lm-0.6B');
  const st = (await e.call('GET', '/status')).body;
  assert.equal(st.planner.model, 'acestep-5Hz-lm-0.6B');
  assert.equal(st.best.auto.planner, false);
});

test('cover art: no room next to XL SFT + planner 1.7B on a 24 GB Windows card, room next to turbo + 0.6B', () => {
  // The RX 7900 XTX reports 24560 MB; this is what Auto picks there (about 17.9 GB).
  const big = fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-1.7B', dtype: 'bfloat16', takes: 2, windows: true, gpuMB: 24560 });
  assert.equal(big.fits, true);
  assert.equal(coverArtFits(big), false, `need ${big.needGB} of ${big.limitGB}`);
  const small = fitEstimate({ audioModel: 'acestep-v15-turbo', planner: 'acestep-5Hz-lm-0.6B', dtype: 'bfloat16', takes: 2, windows: true, gpuMB: 24560 });
  assert.equal(coverArtFits(small), true, `need ${small.needGB} of ${small.limitGB}`);
  assert.equal(coverArtFits({ needGB: 10, limitGB: 0, haveGB: 0 }), true); // GPU size unknown: leave it as before
});
