import { test } from 'node:test';
import assert from 'node:assert/strict';
import { parseWindowsRocmWheels, WIN_ROCM_FALLBACK } from '../lib/winrocm.js';

const sample = `
# Windows (AMD ROCm 7.2, Python 3.12): install these first
#   pip install https://repo.radeon.com/rocm/windows/rocm-rel-7.3/rocm_sdk_core-7.3.0-py3-none-win_amd64.whl
#   pip install https://repo.radeon.com/rocm/windows/rocm-rel-7.3/rocm-7.3.0.tar.gz
#   pip install https://repo.radeon.com/rocm/windows/rocm-rel-7.3/torch-2.10.0+rocm-cp312-cp312-win_amd64.whl
#   pip install https://repo.radeon.com/rocm/windows/rocm-rel-7.3/torchaudio-2.10.0+rocm-cp312-cp312-win_amd64.whl
#   pip install https://evil.example.com/rocm/windows/torch-9.9-cp312-cp312-win_amd64.whl
transformers>=4.51
`;

test("the Windows ROCm wheels come from ACE-Step's requirements file", () => {
  const w = parseWindowsRocmWheels(sample);
  assert.equal(w.fromFile, true);
  assert.equal(w.sdk.length, 2);
  assert.equal(w.torch.length, 2);
  assert.ok([...w.sdk, ...w.torch].every((u) => u.startsWith('https://repo.radeon.com/rocm/windows/')));
});

test('without usable links it falls back to the ROCm 7.2 list', () => {
  for (const text of ['', 'torch==2.5', sample.replace(/torch-2\.10/, 'xtorch-2.10')]) {
    const w = parseWindowsRocmWheels(text);
    assert.equal(w.fromFile, false);
    assert.deepEqual(w.torch, WIN_ROCM_FALLBACK.torch);
  }
});
