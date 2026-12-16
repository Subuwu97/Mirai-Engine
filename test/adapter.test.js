import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { adapterDir } from '../lib/adapter.js';

test('finds the adapter folder in either layout', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'adapter-'));
  try {
    const nested = path.join(root, 'a', 'final');
    fs.mkdirSync(path.join(nested, 'adapter'), { recursive: true });
    fs.writeFileSync(path.join(nested, 'adapter', 'adapter_config.json'), '{}');
    assert.equal(adapterDir(nested), path.join(nested, 'adapter'));
    const flat = path.join(root, 'b', 'final');
    fs.mkdirSync(flat, { recursive: true });
    fs.writeFileSync(path.join(flat, 'adapter_config.json'), '{}');
    assert.equal(adapterDir(flat), flat);
    const lokr = path.join(root, 'c', 'final');
    fs.mkdirSync(lokr, { recursive: true });
    fs.writeFileSync(path.join(lokr, 'lokr_weights.safetensors'), '');
    assert.equal(adapterDir(lokr), lokr);
    const none = path.join(root, 'd');
    fs.mkdirSync(none);
    assert.equal(adapterDir(none), none);
    assert.equal(adapterDir(null), null);
  } finally { fs.rmSync(root, { recursive: true, force: true }); }
});
