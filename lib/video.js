// Animated music-video clips (Wan 2.2 TI2V-5B): sizes, memory tiers and time/VRAM estimates.
// Pure functions, so they can be tested without a GPU.

export const VIDEO_MODEL = 'Wan-AI/Wan2.2-TI2V-5B-Diffusers';

/**
 * Clip presets. Wan 2.2 5B is trained at 1280×704, 24 fps; smaller sizes and fewer steps are
 * much faster and still look fine as a few seconds of motion behind a song.
 * Width/height are multiples of 32 and frames are 4k+1, as the model needs.
 */
export const QUALITIES = {
  fast: { label: 'Fast', steps: 20, frames: 49, sizes: { '16:9': [640, 352], '9:16': [352, 640], '1:1': [480, 480] } },
  standard: { label: 'Standard', steps: 30, frames: 81, sizes: { '16:9': [960, 544], '9:16': [544, 960], '1:1': [704, 704] } },
  best: { label: 'Best', steps: 50, frames: 121, sizes: { '16:9': [1280, 704], '9:16': [704, 1280], '1:1': [704, 704] } },
};
export const FPS = 24;

export function clipRequest(quality = 'fast', aspect = '16:9') {
  const q = QUALITIES[quality] || QUALITIES.fast;
  const [width, height] = q.sizes[aspect] || q.sizes['16:9'];
  return { quality: QUALITIES[quality] ? quality : 'fast', width, height, frames: q.frames, steps: q.steps, fps: FPS };
}

/** Memory tier for a GPU of `mb` MB: everything on the GPU, one part at a time, or streamed from RAM. */
export function pickTier(mb, setting = 'auto') {
  if (['full', 'offload', 'low'].includes(setting)) return setting;
  if (!mb) return 'offload';
  if (mb >= 40 * 1024) return 'full';
  if (mb >= 16 * 1024) return 'offload';
  return 'low';
}

// Peak GPU memory (GB) by tier and quality. The VAE decodes in tiles in every tier.
const VRAM_GB = {
  full: { fast: 22, standard: 26, best: 32 },
  offload: { fast: 12, standard: 15, best: 20 },
  low: { fast: 6, standard: 8, best: 10 },
};
// System RAM the model needs while it waits off the GPU (the 5B model plus its text encoder in 16-bit).
export const RAM_NEED_GB = { full: 8, offload: 32, low: 32 };

/** Relative work of a clip: token count with a bit of attention's quadratic cost, times steps. */
function work(r) {
  const tokens = (r.width / 32) * (r.height / 32) * ((r.frames - 1) / 4 + 1);
  return (tokens ** 1.3) * r.steps;
}
// Wan's own figure: a 720p, 5-second clip (best) in under 9 minutes on an RTX 4090.
const BEST_4090_SEC = 540;
const BEST_WORK = work(clipRequest('best', '16:9'));

/** First guess at the seconds per clip, before the engine has measured one on this machine. */
export function guessSeconds(r, { tier, vendor, mb }) {
  let s = BEST_4090_SEC * (work(r) / BEST_WORK);
  if (vendor === 'amd') s *= 2;                 // ROCm runs these models about half as fast
  if (mb && mb < 20 * 1024) s *= 1.5;           // smaller, slower cards
  s *= { full: 1, offload: 1.3, low: 2.5 }[tier] || 1.3;
  return Math.round(s + (tier === 'full' ? 20 : 45)); // plus moving parts to the GPU, decoding and saving
}

/**
 * Estimates per quality for the status page and Mirai Music.
 * `timings` holds what this machine measured: { "<tier>:<quality>:<aspect>": { sec, peakMB, n } }.
 */
export function estimates({ mb, vendor, tier, timings = {}, ramTotalMB = 0 }) {
  const out = {};
  for (const q of Object.keys(QUALITIES)) {
    const r = clipRequest(q, '16:9');
    const m = timings[`${tier}:${q}:16:9`] || Object.entries(timings).find(([k]) => k.startsWith(`${tier}:${q}:`))?.[1];
    const vram = m?.peakMB ? +(m.peakMB / 1024).toFixed(1) : VRAM_GB[tier][q];
    out[q] = {
      label: QUALITIES[q].label,
      seconds: m?.sec ? Math.round(m.sec) : guessSeconds(r, { tier, vendor, mb }),
      measured: Boolean(m?.sec),
      vramGB: vram,
      fits: !mb || vram * 1024 <= mb * 0.95,
      clipSeconds: +(r.frames / FPS).toFixed(1),
      width: r.width, height: r.height,
    };
  }
  const ramNeedGB = RAM_NEED_GB[tier];
  return { tier, qualities: out, ramNeedGB, ramOk: !ramTotalMB || ramTotalMB >= ramNeedGB * 1024 * 0.9 };
}

/** Running average of measured clip times, so estimates follow this machine. */
export function recordTiming(timings, key, sec, peakMB) {
  const prev = timings[key];
  const n = Math.min(10, (prev?.n || 0) + 1);
  const avg = prev?.sec ? prev.sec + (sec - prev.sec) / n : sec;
  timings[key] = { sec: Math.round(avg), peakMB: Math.max(prev?.peakMB || 0, peakMB || 0) || null, n };
  return timings;
}

/** Pause the music model while clips are made? Only on cards where both can't fit at once. */
export function shouldPauseMusic(mb, setting = 'auto') {
  if (setting === 'always') return true;
  if (setting === 'never') return false;
  return !mb || mb < 32 * 1024;
}
