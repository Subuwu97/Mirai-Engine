// GPU memory a model setup needs, and the best-sounding setup that fits a given card.
//
// Why it matters: on native Windows a setup that doesn't fit doesn't fail with "out of memory".
// The driver quietly lends system RAM to the GPU ("shared GPU memory"), and loading the model and
// making songs then run many times slower (a load of 20 minutes or more instead of a minute or two).
//
// Sizes are ACE-Step's own figures (acestep/gpu_config.py): about 4.7 GB of weights for the 2B audio
// models and about 9 GB for the XL models in bfloat16, doubled for float32; the planner (LM) loads in
// bfloat16 on GPUs, plus its cache for a 4k-token plan; each take adds working memory while the audio
// model runs (more for SFT/base models, which run the model twice per step for guidance).
// The text encoder, the audio decoder (VAE), the GPU driver's own share and a safety margin add 2.5 GB.

const AUDIO_GB_BF16 = { xl: 9, std: 4.7 };
const PLANNER_GB = { '0.6B': 1.8, '1.7B': 4.4, '4B': 9.6 }; // weights + 4k-token cache
const TAKE_GB_BF16 = { 'xl-guided': 1.0, 'xl-turbo': 0.5, guided: 0.6, turbo: 0.3 };
const EXTRA_GB = 2.5; // text encoder + VAE + driver + margin
/** The cover-art model (Animagine XL, SDXL in float16, fully on the GPU) while it's loaded. */
export const COVER_ART_GB = 8;

const isXl = (model) => /xl/i.test(String(model || ''));
const isTurbo = (model) => !model || /turbo/i.test(String(model));
const takeKind = (m) => `${isXl(m) ? 'xl-' : ''}${isTurbo(m) ? 'turbo' : 'guided'}`;

/** Planner size from its model name, or null when there is no planner. */
export function plannerSize(name) {
  const m = /lm-(0\.6B|1\.7B|4B)\b/i.exec(String(name || ''));
  return m ? m[1].replace(/b$/, 'B') : null;
}
export const plannerModel = (size) => (size ? `acestep-5Hz-lm-${size}` : null);

/**
 * The part of the GPU a setup may plan for. Leaves 10% for fragmentation and short peaks, and on
 * Windows another half GB for the desktop, which shares the card when it drives the monitors.
 */
export const usableGB = (gpuMB, { windows = false } = {}) => (gpuMB ? +(gpuMB / 1024 * 0.9 - (windows ? 0.5 : 0)).toFixed(1) : 0);

/**
 * Estimate what a setup needs on the GPU.
 * @param {object} o
 * @param {string} o.audioModel   primary audio model, e.g. acestep-v15-xl-sft
 * @param {string[]} [o.keptModels] other audio models kept in memory at the same time ("Keep", not "Swap")
 * @param {string|null} o.planner planner model name, or null when it's off
 * @param {'float32'|'float16'|'bfloat16'} [o.dtype] audio model precision (AMD only; others use bfloat16)
 * @param {boolean} [o.int8]      INT8 audio weights
 * @param {boolean} [o.offload]   parts wait in system RAM while idle (ACE-Step's CPU offload)
 * @param {number} [o.takes]      takes made at once (Mirai Music's batch size)
 * @param {boolean} [o.windows]   native Windows (the desktop shares the card)
 * @param {number} o.gpuMB        GPU memory
 */
export function fitEstimate({ audioModel, keptModels = [], planner, dtype = 'bfloat16', int8 = false, offload = false, takes = 1, windows = false, gpuMB }) {
  const bytesFactor = int8 ? 0.55 : dtype === 'float32' ? 2 : 1;
  const actFactor = dtype === 'float32' ? 2 : 1;
  const audioGB = (m) => +(AUDIO_GB_BF16[isXl(m) ? 'xl' : 'std'] * bytesFactor).toFixed(1);
  const model = audioModel || 'acestep-v15-turbo';
  const parts = [{ what: `${model} (${int8 ? 'INT8' : dtype})`, gb: audioGB(model) }];
  for (const m of keptModels) parts.push({ what: `${m} (kept in memory too)`, gb: audioGB(m) });
  const size = plannerSize(planner);
  if (size) parts.push({ what: `planner ${size}`, gb: PLANNER_GB[size] });
  const n = Math.max(1, Number(takes) || 1);
  const takesGB = +(TAKE_GB_BF16[takeKind(model)] * actFactor * n).toFixed(1);
  const fixed = [{ what: `working memory for ${n} take${n > 1 ? 's' : ''}`, gb: takesGB }, { what: 'text encoder, decoder and margin', gb: EXTRA_GB }];
  // With offload only the part that is working sits on the GPU: the biggest one, plus the rest.
  const modelsGB = offload ? Math.max(...parts.map((p) => p.gb)) : parts.reduce((a, p) => a + p.gb, 0);
  const needGB = +(modelsGB + takesGB + EXTRA_GB).toFixed(1);
  const haveGB = gpuMB ? +(gpuMB / 1024).toFixed(1) : 0;
  const limitGB = usableGB(gpuMB, { windows });
  return { needGB, haveGB, limitGB, parts: [...parts, ...fixed], fits: !haveGB || needGB <= limitGB, offload, takes: n };
}

/** What to change, cheapest first, when a setup doesn't fit. Plain words for the log and dashboard. */
export function fitAdvice(est, { amd = false, dtype = 'bfloat16', planner = null, kept = [], auto = false } = {}) {
  if (est.fits) return [];
  const tips = [];
  if (!auto) tips.push('set Model settings back to “Best for this GPU”');
  if (amd && dtype === 'float32') tips.push('set AMD precision to bfloat16 (the audio model takes half the memory)');
  if (plannerSize(planner) === '4B') tips.push('pick planner 1.7B instead of 4B');
  if (kept.length) tips.push('set "Second model in memory" to Swap');
  if (!est.offload) tips.push('set GPU memory to "Save memory" (parts wait in RAM; slower per song, but no slow spill)');
  return tips;
}

// Best first. The base models are for training styles, so they're never picked by themselves.
export const AUDIO_ORDER = ['acestep-v15-xl-sft', 'acestep-v15-xl-turbo', 'acestep-v15-sft', 'acestep-v15-turbo'];
const PLANNER_ORDER = ['4B', '1.7B', '0.6B'];

/** Takes Mirai Music makes per song by default: one on 12 GB cards and smaller, two on bigger ones. */
export const defaultTakes = (gpuMB) => (gpuMB && gpuMB <= 13 * 1024 ? 1 : 2);

/**
 * The best-sounding setup that fits the card. What matters most comes first:
 *  1. the audio model (XL SFT sounds best),
 *  2. having a planner at all (Simple mode, Thinking and ✍ need one),
 *  3. everything staying on the GPU (no moving models to and from system RAM for every song),
 *  4. the usual number of takes per song,
 *  5. a bigger planner,
 *  6. on AMD, float32 over bfloat16 (it's the tested path; NVIDIA always runs bfloat16).
 * Anything picked by hand in `fixed` is kept as it is, and the rest is chosen around it.
 *
 * @param {object} o
 * @param {number} o.gpuMB
 * @param {boolean} [o.amd]
 * @param {boolean} [o.windows]
 * @param {boolean} [o.allowBf16]   AMD: may Auto pick bfloat16? (false after a song came out broken in it)
 * @param {object} [o.fixed]        { audioModel, planner: size|'none', dtype, offload, takes, int8, keptModels }
 */
export function bestSetup({ gpuMB, amd = false, windows = false, allowBf16 = true, fixed = {} }) {
  const models = fixed.audioModel ? [fixed.audioModel] : AUDIO_ORDER;
  const planners = fixed.planner === 'none' ? [null] : fixed.planner ? [fixed.planner] : [...PLANNER_ORDER, null];
  const dtypes = !amd ? ['bfloat16'] : fixed.dtype ? [fixed.dtype] : allowBf16 ? ['float32', 'bfloat16'] : ['float32'];
  const offloads = fixed.offload === undefined ? [false, true] : [fixed.offload];
  const want = fixed.takes || defaultTakes(gpuMB);
  const takesList = fixed.takes ? [fixed.takes] : [...new Set([want, 1])];
  const kept = fixed.keptModels || [];

  const candidates = [];
  for (const [mi, audioModel] of models.entries()) {
    for (const planner of planners) {
      for (const dtype of dtypes) {
        for (const offload of offloads) {
          for (const takes of takesList) {
            const est = fitEstimate({ audioModel, keptModels: kept, planner: plannerModel(planner), dtype, int8: Boolean(fixed.int8), offload, takes, windows, gpuMB });
            const score = [
              -mi,
              planner ? 1 : 0,
              offload ? 0 : 1,
              takes >= want ? 1 : 0,
              planner ? -PLANNER_ORDER.indexOf(planner) : -9,
              dtype === 'float32' ? 1 : 0,
            ];
            candidates.push({ audioModel, planner, dtype, offload, takes, est, score });
          }
        }
      }
    }
  }
  const better = (a, b) => { for (let i = 0; i < a.score.length; i++) if (a.score[i] !== b.score[i]) return a.score[i] > b.score[i]; return false; };
  let pick = null;
  for (const c of candidates) if (c.est.fits && (!pick || better(c, pick))) pick = c;
  let fitsCard = true;
  if (!pick) {
    // Nothing fits by these (cautious) numbers: take the setup that needs the least, with the small
    // planner when the card has room for one. ACE-Step itself still runs it, moving parts to RAM.
    fitsCard = false;
    const small = candidates.filter((c) => c.takes === 1 && c.offload !== false);
    const pool = small.length ? small : candidates;
    const least = Math.min(...pool.map((c) => c.est.needGB));
    const plannerGB = (c) => (c.planner ? PLANNER_GB[c.planner] : 0);
    pick = pool.filter((c) => c.est.needGB === least).sort((a, b) => plannerGB(a) - plannerGB(b) || (better(a, b) ? -1 : 1))[0];
    if (!fixed.planner && gpuMB >= 7 * 1024) {
      const withPlanner = pool.find((c) => c.audioModel === pick.audioModel && c.dtype === pick.dtype && c.offload === pick.offload && c.planner === '0.6B');
      if (withPlanner) pick = withPlanner;
    }
  }
  return {
    audioModel: pick.audioModel,
    planner: pick.planner, // size or null
    plannerModel: plannerModel(pick.planner),
    dtype: pick.dtype,
    offload: pick.offload,
    takes: pick.takes,
    needGB: pick.est.needGB,
    limitGB: pick.est.limitGB,
    haveGB: pick.est.haveGB,
    fitsCard,
  };
}

/** One line for logs and the dashboard: what Auto picked. */
export function describeSetup(s, { amd = false } = {}) {
  const bits = [s.audioModel.replace('acestep-v15-', ''), s.planner ? `planner ${s.planner}` : 'no planner'];
  if (amd) bits.push(s.dtype);
  bits.push(s.offload ? 'models wait in RAM between steps' : 'all on the GPU');
  bits.push(`${s.takes} take${s.takes > 1 ? 's' : ''} per song`);
  return `${bits.join(', ')} (about ${s.needGB} of ${s.haveGB} GB)`;
}

/**
 * Can the cover-art model stay loaded next to the music setup? When it can't, both on the GPU at
 * once go over the card: on Linux that's an out-of-memory error, but on Windows the driver quietly
 * moves the overflow into system RAM, so RAM fills up and loading and making songs crawl.
 * @param {{needGB:number, limitGB:number, haveGB:number}} fit  fitEstimate() of the music setup
 */
export const coverArtFits = (fit) => !fit?.haveGB || fit.needGB + COVER_ART_GB <= fit.limitGB;
