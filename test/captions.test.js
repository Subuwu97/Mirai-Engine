import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { parkNameOnlyCaptions, restoreParkedCaptions, saveGeneratedLabels } from '../lib/captions.js';

function folder() {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), 'captions-'));
  fs.writeFileSync(path.join(d, '01 Sunrise.mp3'), '');
  fs.writeFileSync(path.join(d, '01 Sunrise.caption.txt'), 'Kawaii Core');
  fs.writeFileSync(path.join(d, '02 Neon.mp3'), '');
  fs.writeFileSync(path.join(d, '02 Neon.caption.txt'), 'kawaii_core');
  fs.writeFileSync(path.join(d, '03 Real.mp3'), '');
  fs.writeFileSync(path.join(d, '03 Real.caption.txt'), 'j-pop, kawaii future bass, bright female vocals, 155 bpm');
  fs.writeFileSync(path.join(d, '03 Real.json'), JSON.stringify({ bpm: 155 }));
  return d;
}

test('parks only captions that are just the style name or trigger, and can put them back', () => {
  const d = folder();
  try {
    const parked = parkNameOnlyCaptions(d, ['Kawaii Core', 'kawaii_core']);
    assert.deepEqual(parked.map((f) => path.basename(f)).sort(), ['01 Sunrise.caption.txt', '02 Neon.caption.txt']);
    assert.ok(!fs.existsSync(path.join(d, '01 Sunrise.caption.txt')));
    assert.ok(fs.existsSync(path.join(d, '03 Real.caption.txt')));
    restoreParkedCaptions(parked);
    assert.equal(fs.readFileSync(path.join(d, '01 Sunrise.caption.txt'), 'utf8'), 'Kawaii Core');
  } finally { fs.rmSync(d, { recursive: true, force: true }); }
});

test('saves the planner’s descriptions and BPM/key next to the songs it described', () => {
  const d = folder();
  try {
    const parked = parkNameOnlyCaptions(d, ['Kawaii Core', 'kawaii_core']);
    const samples = [
      { audio_path: path.join(d, '01 Sunrise.mp3'), caption: 'Bright J-pop with sparkling synths and a cute female vocal', bpm: 156, keyscale: 'A major', timesignature: '4', language: 'ja' },
      { audio_path: path.join(d, '02 Neon.mp3'), caption: 'Upbeat kawaii future bass, vocal chops', bpm: null, keyscale: '', language: 'unknown' },
      { audio_path: path.join(d, '03 Real.mp3'), caption: 'should not overwrite', bpm: 90 },
    ];
    const saved = saveGeneratedLabels(d, samples, parked);
    assert.equal(saved.length, 2);
    assert.match(fs.readFileSync(path.join(d, '01 Sunrise.caption.txt'), 'utf8'), /sparkling synths/);
    assert.deepEqual(JSON.parse(fs.readFileSync(path.join(d, '01 Sunrise.json'), 'utf8')), { bpm: 156, keyscale: 'A major', timesignature: '4', language: 'ja' });
    assert.ok(!fs.existsSync(path.join(d, '02 Neon.json')), 'no metadata to save for 02');
    assert.equal(fs.readFileSync(path.join(d, '03 Real.caption.txt'), 'utf8'), 'j-pop, kawaii future bass, bright female vocals, 155 bpm');
    assert.ok(!fs.existsSync(path.join(d, '01 Sunrise.caption.txt.name-only')));
  } finally { fs.rmSync(d, { recursive: true, force: true }); }
});

test('a retry picks up captions an earlier attempt set aside', () => {
  const d = folder();
  try {
    parkNameOnlyCaptions(d, ['Kawaii Core', 'kawaii_core']);
    const again = parkNameOnlyCaptions(d, ['Kawaii Core', 'kawaii_core']);
    assert.deepEqual(again.map((f) => path.basename(f)).sort(), ['01 Sunrise.caption.txt', '02 Neon.caption.txt']);
    restoreParkedCaptions(again);
    assert.equal(fs.readFileSync(path.join(d, '02 Neon.caption.txt'), 'utf8'), 'kawaii_core');
  } finally { fs.rmSync(d, { recursive: true, force: true }); }
});

