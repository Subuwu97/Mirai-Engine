// What ACE-Step is doing while the model starts, read from its own log lines, so "starting" says what it waits
// on and the log gets a timing breakdown once the model is ready (slow starts show which step is slow).
export const START_STEPS = [
  [/\[API Server\] Initializing models/, 'getting ready'],
  [/\[API Server\] Loading primary DiT model/, 'loading the audio model'],
  [/\[initialize_service\] Attempting to load model/, 'loading the audio model'],
  [/\[API Server\] Loading secondary DiT model/, 'loading the second audio model'],
  [/\[API Server\] Loading third DiT model/, 'loading the third audio model'],
  [/\[API Server\] Loading LLM model/, 'loading the planner'],
  [/loading 5Hz LM tokenizer/, "loading the planner's word list"],
  [/Initializing constrained decoding processor/, "preparing the planner's rules"],
  [/Constrained processor initialized/, "loading the planner's weights"],
  [/Planner weights loaded|5Hz LM initialized|LLM model loaded/, 'finishing the planner'],
  [/\[API Server\] All models initialized|Application startup complete/, 'starting the web server'],
];
export function noteStartStep(p, line, now = Date.now()) {
  if (p.status !== 'starting') return;
  const hit = START_STEPS.find(([re]) => re.test(line));
  if (!hit || p.step?.text === hit[1]) return;
  p.steps = p.steps || [];
  if (p.step) p.steps.push({ text: p.step.text, ms: now - p.step.at });
  p.step = { text: hit[1], at: now };
}
export const fmtSecs = (ms) => (ms >= 60_000 ? `${Math.floor(ms / 60_000)} min ${Math.round((ms % 60_000) / 1000)} s` : `${Math.round(ms / 1000)} s`);
export function startBreakdown(p, now = Date.now()) {
  const steps = [...(p.steps || []), ...(p.step ? [{ text: p.step.text, ms: now - p.step.at }] : [])];
  // The same step can show up twice (retries): add them up, keep the order, and drop the tiny ones.
  const sums = new Map();
  for (const st of steps) sums.set(st.text, (sums.get(st.text) || 0) + st.ms);
  const before = steps.length ? now - (p.startedAt ?? now) - steps.reduce((a, b) => a + b.ms, 0) : 0;
  const parts = [...(before >= 3000 ? [['starting Python', before]] : []), ...sums].filter(([, ms]) => ms >= 2000);
  return parts.map(([t, ms]) => `${t} ${fmtSecs(ms)}`).join(', ');
}

