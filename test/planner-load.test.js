// The planner (5Hz LM) should load straight in its working precision, not in float32 first.
// Checked against a fake ACE-Step and a fake transformers that records how it was asked to load.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PY = process.platform === 'win32' ? 'python' : 'python3';
const hasPython = spawnSync(PY, ['--version']).status === 0;

test('the planner loads in its target precision with low memory use', { skip: !hasPython && 'no python' }, () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mirai-fakeace-'));
  fs.mkdirSync(path.join(dir, 'acestep'));
  fs.writeFileSync(path.join(dir, 'acestep', '__init__.py'), '');
  fs.writeFileSync(path.join(dir, 'acestep', 'llm_inference.py'), [
    'class LLMHandler:',
    '    def __init__(self):',
    '        self.dtype = "bf16"; self.offload_to_cpu = False',
    '    def _load_pytorch_model(self, model_path, device):',
    '        raise AssertionError("ACE-Step loader should not run")',
  ].join('\n'));
  fs.writeFileSync(path.join(dir, 'transformers.py'), [
    'calls = []',
    'class _M:',
    '    def to(self, x): calls.append(("to", x)); return self',
    '    def eval(self): return self',
    'class AutoModelForCausalLM:',
    '    @staticmethod',
    '    def from_pretrained(path, **kw): calls.append(("load", path, kw)); return _M()',
  ].join('\n'));
  const r = spawnSync(PY, ['-c', [
    'import transformers',
    'from acestep.llm_inference import LLMHandler',
    'h = LLMHandler()',
    'ok, msg = h._load_pytorch_model("lm-dir", "cuda")',
    'assert ok and h.llm_initialized and h.llm_backend == "pt"',
    'kw = transformers.calls[0][2]',
    'assert kw["torch_dtype"] == "bf16" and kw["low_cpu_mem_usage"] is True, kw',
    'assert ("to", "cuda") in transformers.calls',
    'print("ok")',
  ].join('\n')], {
    encoding: 'utf8',
    env: { ...process.env, MIRAI_ACE_FIXES: '1', PYTHONPATH: [path.join(__dirname, '..', 'pyhooks'), dir].join(path.delimiter) },
  });
  assert.equal(r.status, 0, r.stderr + r.stdout);
  assert.match(r.stdout, /Planner weights loaded in bf16 on cuda/);
});
