// Rough GPU memory a model setup needs, so the engine can say when a setup can't fit the card.
//
// Why it matters: on native Windows a setup that doesn't fit doesn't fail with "out of memory".
// The driver quietly lends system RAM to the GPU ("shared GPU memory"), and loading the model and
// making songs then run many times slower (a load of 20 minutes or more instead of a minute or two).
//
// Sizes are ACE-Step's own figures (README: about 4.7 GB of weights for the 2B audio models and about
// 9 GB for the XL models, in bfloat16), doubled for float32. The planner (LM) loads in bfloat16 on GPUs.
// The text encoder, the audio decoder (VAE) and working memory add a couple of GB on top.

const AUDIO_GB_BF16 = { xl: 9, std: 4.7 };
const PLANNER_GB = { '0.6B': 1.3, '1.7B': 3.5, '4B': 8.2 };
const EXTRA_GB = 2.5; // text encoder + VAE + working memory for one song

const isXl = (model) => /xl/i.test(String(model || ''));

/** Planner size from its model name, or null when there is no planner. */
export function plannerSize(name) {
  const m = /lm-(0\.6B|1\.7B|4B)\b/i.exec(String(name || ''));
  return m ? m[1].replace(/b$/, 'B') : null;
}

/**
 * Estimate what the configured setup needs on the GPU.
 * @param {object} o
 * @param {string} o.audioModel   primary audio model, e.g. acestep-v15-xl-sft
 * @param {string[]} [o.keptModels] other audio models kept in memory at the same time ("Keep", not "Swap")
 * @param {string|null} o.planner planner model name, or null when it's off
 * @param {'float32'|'float16'|'bfloat16'} [o.dtype] audio model precision (AMD only; others use bfloat16)
 * @param {boolean} [o.int8]      INT8 audio weights
 * @param {boolean} [o.offload]   parts wait in system RAM while idle (ACE-Step's CPU offload)
 * @param {number} o.gpuMB        GPU memory
 */
export function fitEstimate({ audioModel, keptModels = [], planner, dtype = 'bfloat16', int8 = false, offload = false, gpuMB }) {
  const bytesFactor = int8 ? 0.55 : dtype === 'float32' ? 2 : 1;
  const audioGB = (m) => +(AUDIO_GB_BF16[isXl(m) ? 'xl' : 'std'] * bytesFactor).toFixed(1);
  const parts = [{ what: `${audioModel || 'acestep-v15-turbo'} (${int8 ? 'INT8' : dtype})`, gb: audioGB(audioModel) }];
  for (const m of keptModels) parts.push({ what: `${m} (kept in memory too)`, gb: audioGB(m) });
  const size = plannerSize(planner);
  if (size) parts.push({ what: `planner ${size}`, gb: PLANNER_GB[size] });
  parts.push({ what: 'text encoder, decoder and working memory', gb: EXTRA_GB });
  // With offload only the part that is working sits on the GPU: the biggest one plus the extras.
  const needGB = offload
    ? +(Math.max(...parts.slice(0, -1).map((p) => p.gb)) + EXTRA_GB).toFixed(1)
    : +parts.reduce((a, p) => a + p.gb, 0).toFixed(1);
  const haveGB = gpuMB ? +(gpuMB / 1024).toFixed(1) : 0;
  return { needGB, haveGB, parts, fits: !haveGB || needGB <= haveGB * 0.95, offload };
}

/** What to change, cheapest first, when a setup doesn't fit. Plain words for the log and dashboard. */
export function fitAdvice(est, { amd = false, dtype = 'bfloat16', planner = null, kept = [] } = {}) {
  if (est.fits) return [];
  const tips = [];
  if (amd && dtype === 'float32') tips.push('set AMD precision to bfloat16 (the audio model takes half the memory)');
  if (plannerSize(planner) === '4B') tips.push('pick planner Auto or 1.7B instead of 4B');
  if (kept.length) tips.push('set "Second model in memory" to Swap');
  if (!est.offload) tips.push('set GPU memory to "Save memory" (parts wait in RAM; slower per song, but no slow spill)');
  return tips;
}
