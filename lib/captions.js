import fs from 'node:fs';
import path from 'node:path';

const PARKED = '.name-only';

/**
 * Songs uploaded without any description arrive with the style's name (or trigger word) as their
 * caption, which teaches the style nothing about how it sounds. Move those caption files aside so
 * ACE-Step sees the songs as unlabeled and its planner describes them. Returns the parked files.
 */
export function parkNameOnlyCaptions(audioDir, names) {
  const plain = new Set(names.filter(Boolean).map((n) => String(n).trim().toLowerCase()));
  plain.add('');
  const parked = [];
  let entries = [];
  try { entries = fs.readdirSync(audioDir); } catch { return parked; }
  for (const n of entries) {
    // Set aside by an attempt that stopped before the songs were described: still waiting for one.
    if (n.endsWith('.caption.txt' + PARKED)) {
      const file = path.join(audioDir, n.slice(0, -PARKED.length));
      if (!fs.existsSync(file)) parked.push(file);
      continue;
    }
    if (!n.endsWith('.caption.txt')) continue;
    const file = path.join(audioDir, n);
    let text = '';
    try { text = fs.readFileSync(file, 'utf8'); } catch { continue; }
    if (!plain.has(text.trim().toLowerCase())) continue;
    fs.renameSync(file, file + PARKED);
    parked.push(file);
  }
  return parked;
}

/** Put parked caption files back (when describing the songs failed). */
export function restoreParkedCaptions(parked) {
  for (const file of parked) { try { fs.renameSync(file + PARKED, file); } catch { /* gone */ } }
}

/**
 * Save what ACE-Step's planner wrote next to each song (caption, plus BPM, key, time signature and
 * language in the .json it reads), so a retry trains on the same descriptions without labeling again.
 * `samples` are ACE-Step's /v1/dataset/samples entries. Returns [{ file, caption, bpm, keyscale }].
 */
export function saveGeneratedLabels(audioDir, samples, parked) {
  const want = new Set(parked.map((f) => path.basename(f, '.caption.txt').toLowerCase()));
  const out = [];
  for (const s of samples || []) {
    const audio = s.audio_path || s.filename || '';
    const base = path.basename(audio, path.extname(audio));
    if (!want.has(base.toLowerCase()) || !s.caption) continue;
    const stem = path.join(audioDir, base);
    fs.writeFileSync(`${stem}.caption.txt`, String(s.caption));
    let meta = {};
    try { meta = JSON.parse(fs.readFileSync(`${stem}.json`, 'utf8')); } catch { /* none yet */ }
    for (const k of ['bpm', 'keyscale', 'timesignature', 'language']) if (s[k] && !meta[k] && s[k] !== 'unknown') meta[k] = s[k];
    if (Object.keys(meta).length) fs.writeFileSync(`${stem}.json`, JSON.stringify(meta));
    try { fs.rmSync(`${stem}.caption.txt${PARKED}`, { force: true }); } catch { /* fine */ }
    out.push({ file: path.basename(audio), caption: String(s.caption), bpm: s.bpm ?? null, keyscale: s.keyscale || '' });
  }
  return out;
}
