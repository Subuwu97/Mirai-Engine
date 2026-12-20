// Local chat / text models (Ollama) and Open WebUI: which Ollama packages to download, which models
// suit the card, and how Ollama is started. Pure functions, so they can be tested without a GPU.

export const OLLAMA_PORT = 11434;
export const WEBUI_PORT = 8080;
export const WEBUI_PYTHON = '3.12'; // Open WebUI supports Python 3.11 and 3.12 only

/**
 * Ollama's portable packages for this machine (no installer, no root): the base package, plus AMD's
 * ROCm libraries on Radeon cards. Both are unpacked into the same folder.
 * Linux packages are .tar.zst, Windows packages are .zip.
 */
export function ollamaAssets({ platform = process.platform, arch = process.arch, vendor = 'nvidia' } = {}) {
  const a = arch === 'arm64' ? 'arm64' : arch === 'x64' ? 'amd64' : null;
  if (!a) throw new Error(`Ollama has no package for the ${arch} processor`);
  const base = 'https://ollama.com/download/';
  if (platform === 'win32') {
    const out = [{ name: `ollama-windows-${a}.zip`, kind: 'zip' }];
    if (vendor === 'amd' && a === 'amd64') out.push({ name: 'ollama-windows-amd64-rocm.zip', kind: 'zip' });
    return out.map((x) => ({ ...x, url: base + x.name }));
  }
  if (platform === 'linux') {
    const out = [{ name: `ollama-linux-${a}.tar.zst`, kind: 'tar.zst' }];
    if (vendor === 'amd' && a === 'amd64') out.push({ name: 'ollama-linux-amd64-rocm.tar.zst', kind: 'tar.zst' });
    return out.map((x) => ({ ...x, url: base + x.name }));
  }
  throw new Error(`The engine can't install Ollama on ${platform}. Install it yourself from ollama.com; the engine uses it if it's on the PATH`);
}

/** Where the ollama program sits inside the unpacked folder (Linux: bin/ollama, Windows: ollama.exe). */
export const ollamaBinRel = (platform = process.platform) => (platform === 'win32' ? 'ollama.exe' : 'bin/ollama');

/**
 * The model guide on the dashboard: what to install for each kind of job, smallest first. `gb` is
 * about what the download (and the model in memory, before its context) takes. Chat-style jobs run
 * in Ollama; pictures and video run in the engine's own cover-art and clip models (diffusers), which
 * work on NVIDIA and AMD, where Ollama's image generation is still experimental.
 * Any other model from ollama.com/library can be typed in too.
 */
export const MODEL_GUIDE = [
  { id: 'general', label: 'General questions', icon: '💬', runs: 'ollama', blurb: 'Everyday chat, writing, lyrics ideas, summaries.', models: [
    { name: 'qwen3.5:4b', gb: 4.0, note: 'small all-rounder, quick on 8 GB cards' },
    { name: 'qwen3.5:9b', gb: 7.0, note: 'strong all-rounder for 12 GB cards' },
    { name: 'gemma4:12b', gb: 8.0, note: 'Google, good writer, sees pictures too' },
    { name: 'gemma4:26b', gb: 17, note: 'big and good at writing; 24 GB cards' },
    { name: 'qwen3.5:27b', gb: 18, note: 'big all-rounder; 24 GB cards' },
  ] },
  { id: 'coding', label: 'Coding', icon: '🧑‍💻', runs: 'ollama', blurb: 'Writing and fixing code, explaining errors, coding agents.', models: [
    { name: 'qwen2.5-coder:7b', gb: 4.7, note: 'small coder, fine for autocomplete and quick fixes' },
    { name: 'qwen3.6:27b', gb: 18, note: 'agentic coding and long context, sees screenshots' },
    { name: 'qwen3-coder:30b', gb: 19, note: 'dedicated coder with a very long context' },
  ] },
  { id: 'vision', label: 'Pictures in, text out', icon: '👁', runs: 'ollama', blurb: 'Describe screenshots and photos, read text in images, tag covers.', models: [
    { name: 'gemma4:e4b', gb: 9.5, note: 'small Google model that sees pictures' },
    { name: 'gemma4:12b', gb: 8.0, note: 'sees pictures, good descriptions' },
    { name: 'qwen3.6:27b', gb: 18, note: 'best at reading screens and documents; 24 GB cards' },
  ] },
  { id: 'reasoning', label: 'Thinking / reasoning', icon: '🧠', runs: 'ollama', blurb: 'Maths, planning and harder questions: slower, thinks before answering.', models: [
    { name: 'qwen3.5:9b', gb: 7.0, note: 'can think step by step, fits 12 GB cards' },
    { name: 'gpt-oss:20b', gb: 14, note: 'OpenAI open model, adjustable thinking effort' },
    { name: 'qwen3.6:35b', gb: 23, note: 'strongest here; needs a 24 GB card plus RAM' },
  ] },
  { id: 'small', label: 'Quick & tiny', icon: '⚡', runs: 'ollama', blurb: 'Tags, titles, short answers, and running next to the music model on small cards.', models: [
    { name: 'qwen3.5:0.8b', gb: 1.3, note: 'tiny, almost no GPU memory' },
    { name: 'qwen3.5:2b', gb: 2.7, note: 'small but sensible' },
  ] },
  { id: 'documents', label: 'Documents (search)', icon: '📚', runs: 'ollama', blurb: 'Embedding models for Open WebUI\'s document search: Admin settings → Documents → Ollama.', models: [
    { name: 'qwen3-embedding:0.6b', gb: 0.7, note: 'small and good, many languages' },
    { name: 'qwen3-embedding:4b', gb: 2.5, note: 'better search, still small' },
  ] },
  { id: 'image', label: 'Image generation', icon: '🎨', runs: 'image', blurb: 'Pictures from text: Mirai Music\'s covers. Runs in the engine\'s cover-art model.', models: [
    { name: 'cagliostrolab/animagine-xl-4.0', label: 'Animagine XL 4.0', gb: 7, note: 'anime / kawaii, commercial use allowed' },
    { name: 'stabilityai/stable-diffusion-xl-base-1.0', label: 'SDXL 1.0', gb: 7, note: 'general purpose, photos and art' },
  ] },
  { id: 'video', label: 'Video generation', icon: '🎬', runs: 'video', blurb: 'A few seconds of motion from a picture, for music videos. Runs in the engine\'s clip model.', models: [
    { name: 'Wan-AI/Wan2.2-TI2V-5B-Diffusers', label: 'Wan 2.2 TI2V-5B', gb: 30, note: 'Apache 2.0; streams from RAM on small cards' },
  ] },
];

/**
 * How a model of `gb` would run here: 'gpu' (fits on the card with room for its context),
 * 'split' (part on the GPU, the rest in system RAM: works, slower), or 'too-big'.
 * `freeMB` is the GPU memory the music setup leaves free, if known.
 */
export function modelFit(gb, { gpuMB = 0, freeMB = null, ramMB = 0 } = {}) {
  const needMB = gb * 1024 + 768; // the download is the model; plus a default context and buffers
  const gpuRoom = freeMB ?? gpuMB * 0.95;
  if (gpuMB && needMB <= gpuRoom) return 'gpu';
  const ramRoom = ramMB ? ramMB * 0.6 : 0;
  if (needMB <= gpuRoom + ramRoom) return 'split';
  return 'too-big';
}

/** The best pick of a list: the biggest that fits on the GPU, else the smallest that runs at all. */
export function bestPick(models) {
  const onGpu = models.filter((m) => m.fit === 'gpu');
  if (onGpu.length) return onGpu.reduce((a, b) => (b.gb > a.gb ? b : a)).name;
  const runs = models.filter((m) => m.fit === 'split');
  return runs.length ? runs.reduce((a, b) => (b.gb < a.gb ? b : a)).name : null;
}

/**
 * The model guide for this machine. Fit is judged on the whole card (a chat model gives the GPU back
 * when the music model needs it); `besideMusic` says it also fits next to the running music model.
 * `fitOverride(category, model)` lets the caller judge image/video models its own way.
 */
export function modelGuide({ gpuMB = 0, freeMB = null, ramMB = 0, fitOverride } = {}) {
  return MODEL_GUIDE.map((c) => {
    const models = c.models.map((m) => {
      const fit = fitOverride?.(c, m) || modelFit(m.gb, { gpuMB, ramMB });
      const besideMusic = c.runs === 'ollama' && freeMB != null && modelFit(m.gb, { gpuMB, freeMB, ramMB: 0 }) === 'gpu';
      return { ...m, label: m.label || m.name, fit, besideMusic };
    });
    return { ...c, models, best: bestPick(models) };
  });
}

/** Flat list of the Ollama models in the guide (for older dashboards). */
export function suggestions(opts = {}) {
  const seen = new Set();
  return modelGuide(opts).filter((c) => c.runs === 'ollama').flatMap((c) => c.models)
    .filter((m) => !seen.has(m.name) && seen.add(m.name)).sort((a, b) => a.gb - b.gb);
}

/** A model name as Ollama accepts it ("qwen3.5:9b", "hf.co/user/repo:Q4_K_M", "user/model"). */
export function cleanModelName(name) {
  const n = String(name || '').trim();
  if (!n || n.length > 200 || !/^[a-zA-Z0-9][a-zA-Z0-9._\-/:]*$/.test(n) || n.includes('..')) throw new Error('That isn\'t a valid model name (e.g. qwen3.5:9b)');
  return n;
}

/**
 * Environment for `ollama serve`.
 *  - listens on 127.0.0.1 by default: Ollama has no sign-in, so other apps reach it through the
 *    engine (/llm/v1, with the engine token) unless the network option is turned on
 *  - one model at a time and one request at a time on cards under 20 GB, so a chat model doesn't
 *    take more of the card than it needs while the music model shares it
 *  - AMD: the same card and GFX override as the music model
 */
export function ollamaEnv({ llm, gpuMB = 0, vendor = 'nvidia', rocm = {}, modelsDir, isWsl = false, isWin = false }) {
  const env = {
    OLLAMA_HOST: `${llm.network ? '0.0.0.0' : '127.0.0.1'}:${Number(llm.port) || OLLAMA_PORT}`,
    OLLAMA_MODELS: modelsDir,
    OLLAMA_KEEP_ALIVE: `${Math.max(0, Number(llm.keepMinutes ?? 5))}m`,
    OLLAMA_NO_CLOUD: '1', // local models only
  };
  if (llm.contextLength) env.OLLAMA_CONTEXT_LENGTH = String(llm.contextLength);
  const small = !gpuMB || gpuMB < 20 * 1024;
  if (small) { env.OLLAMA_MAX_LOADED_MODELS = '1'; env.OLLAMA_NUM_PARALLEL = '1'; }
  // Vulkan is on by default in Ollama (it covers Radeons ROCm doesn't). Off is for cards where it misbehaves.
  if (llm.vulkan === 'off') env.OLLAMA_VULKAN = '0';
  if (vendor === 'amd') {
    if (rocm.gfx) env.HSA_OVERRIDE_GFX_VERSION = rocm.gfx;
    // Same card as the music model (Linux: ROCR_VISIBLE_DEVICES, as Ollama's docs say; Windows: HIP)
    if (rocm.device !== undefined && rocm.device !== '') env[isWin ? 'HIP_VISIBLE_DEVICES' : 'ROCR_VISIBLE_DEVICES'] = String(rocm.device);
    if (isWsl) env.HSA_ENABLE_DXG_DETECTION = '1';
  }
  if (vendor === 'cpu') env.CUDA_VISIBLE_DEVICES = '-1';
  return env;
}

/** Environment for `open-webui serve`, pointed at the engine's Ollama. */
export function webuiEnv({ webui, ollamaUrl, dataDir }) {
  return {
    DATA_DIR: dataDir,
    OLLAMA_BASE_URL: ollamaUrl,
    WEBUI_SECRET_KEY: webui.secretKey,
    WEBUI_NAME: webui.name || 'Mirai Chat',
    ENABLE_OPENAI_API: 'False',   // only the local models; add others in Open WebUI's settings
    ENABLE_SIGNUP: webui.signup ? 'True' : 'False', // the first account (the admin) can always be made
    // No telemetry from a self-hosted chat
    SCARF_NO_ANALYTICS: 'true', DO_NOT_TRACK: 'true', ANONYMIZED_TELEMETRY: 'false',
    // Open WebUI's own small helper models (document search) run on the CPU, never on the music GPU
    USE_CUDA_DOCKER: 'false', CUDA_VISIBLE_DEVICES: '', HIP_VISIBLE_DEVICES: '',
    PYTHONUNBUFFERED: '1',
  };
}

/**
 * Whether the chat model should give the GPU back when the music model, a style or video clips need
 * it. `setting`: auto | always | never. In auto it yields when the music setup and the loaded chat
 * models don't fit on the card together.
 */
export function shouldYield({ setting = 'auto', gpuMB = 0, musicNeedMB = 0, llmVramMB = 0 }) {
  if (!llmVramMB) return false;
  if (setting === 'never') return false;
  if (setting === 'always' || !gpuMB) return true;
  return musicNeedMB + llmVramMB > gpuMB * 0.9;
}

/** One line of Ollama's streamed pull progress → { status, completed, total, percent }. */
export function pullLine(obj) {
  const total = Number(obj.total) || 0, completed = Number(obj.completed) || 0;
  return { status: String(obj.status || ''), completed, total, percent: total ? Math.min(100, Math.round((completed / total) * 100)) : null, error: obj.error || null };
}
