import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fitEstimate, fitAdvice, plannerSize } from '../lib/fit.js';

const GB24 = 24 * 1024;

test('fit: XL in float32 with the 4B planner does not fit a 24 GB card, and the advice says what to change', () => {
  const est = fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-4B', dtype: 'float32', gpuMB: GB24 });
  assert.equal(est.fits, false);
  assert.ok(est.needGB > 24, `need ${est.needGB}`);
  const tips = fitAdvice(est, { amd: true, dtype: 'float32', planner: 'acestep-5Hz-lm-4B' });
  assert.match(tips[0], /bfloat16/);
  assert.ok(tips.some((t) => /1\.7B/.test(t)));
});

test('fit: lighter setups fit 24 GB', () => {
  assert.equal(fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-4B', dtype: 'bfloat16', gpuMB: GB24 }).fits, true);
  assert.equal(fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-1.7B', dtype: 'bfloat16', gpuMB: GB24 }).fits, true);
  // XL in float32 nearly fills a 24 GB card by itself
  assert.equal(fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-1.7B', dtype: 'float32', gpuMB: GB24 }).fits, false);
  assert.equal(fitEstimate({ audioModel: 'acestep-v15-turbo', planner: 'acestep-5Hz-lm-1.7B', dtype: 'float32', gpuMB: 12 * 1024 }).fits, false);
  // Offload: only the biggest part sits on the GPU
  assert.equal(fitEstimate({ audioModel: 'acestep-v15-xl-sft', planner: 'acestep-5Hz-lm-4B', dtype: 'float32', offload: true, gpuMB: GB24 }).fits, true);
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

test('/status says when the chosen setup is bigger than the GPU', async (t) => {
  const { startEngine } = await import('./helpers.js');
  const e = await startEngine({
    env: { ENGINE_SIMULATE_GPU_MB: String(GB24) },
    state: { installedBackend: 'amd', env: { ACESTEP_CONFIG_PATH: 'acestep-v15-xl-sft', ACESTEP_LM_MODEL_PATH: 'acestep-5Hz-lm-4B', MIRAI_ROCM_DTYPE: 'float32' } },
  });
  t.after(() => e.stop());
  const st = (await e.call('GET', '/status')).body;
  assert.equal(st.fit.fits, false, JSON.stringify(st.fit));
  assert.equal(st.fit.haveGB, 24);
  assert.match(st.fit.tips.join(' '), /bfloat16/);
  // Auto planner next to XL in float32 on 24 GB: the small one
  const st2 = await e.call('PUT', '/config', { env: { ACESTEP_LM_MODEL_PATH: 'auto' } });
  assert.equal(st2.status, 200, JSON.stringify(st2.body));
  const after = (await e.call('GET', '/status')).body;
  assert.equal(after.planner.model, 'acestep-5Hz-lm-0.6B');
  assert.equal(after.fit.fits, true, JSON.stringify(after.fit));
});
