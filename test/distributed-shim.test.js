// The music model's quantizer library imports torch.distributed.nn, which needs `group` and
// `ReduceOp`. AMD's native Windows PyTorch has no torch.distributed, so those names are missing
// and the model can't load. pyhooks/sitecustomize.py adds stand-ins; this checks them against a
// fake PyTorch laid out the same way.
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

function fakeTorch(available) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mirai-faketorch-'));
  const dist = path.join(dir, 'torch', 'distributed');
  fs.mkdirSync(path.join(dist, 'nn'), { recursive: true });
  fs.writeFileSync(path.join(dir, 'torch', '__init__.py'), '');
  fs.writeFileSync(path.join(dist, '__init__.py'), available
    ? 'def is_available():\n    return True\nclass group:\n    WORLD = "real-world"\nclass ReduceOp:\n    SUM = "real-sum"\n'
    : 'def is_available():\n    return False\nclass ProcessGroup:\n    pass\n');
  // Same import torch/distributed/nn/functional.py does at the top, with group.WORLD as a default.
  fs.writeFileSync(path.join(dist, 'nn', '__init__.py'),
    'from torch.distributed import group, ReduceOp\n' +
    'def all_reduce(x, op=ReduceOp.SUM, group=group.WORLD):\n    return x\n');
  return dir;
}

function run(dir, code) {
  return spawnSync(PY, ['-c', code], {
    encoding: 'utf8',
    env: { ...process.env, PYTHONPATH: [path.join(__dirname, '..', 'pyhooks'), dir].join(path.delimiter) },
  });
}

test('music model imports work on a PyTorch without torch.distributed', { skip: !hasPython && 'no python' }, () => {
  const dir = fakeTorch(false);
  const r = run(dir, [
    'from torch.distributed import nn as dist_nn',
    'import torch.distributed as d',
    'assert dist_nn.all_reduce(5) == 5',
    'assert d.is_initialized() is False and d.get_world_size() == 1 and d.get_rank() == 0',
    'assert d.group.WORLD is None',
    'print("ok")',
  ].join('\n'));
  assert.strictEqual(r.status, 0, r.stderr);
  assert.match(r.stdout, /added stand-ins/);
  assert.match(r.stdout, /ok/);
});

test('a PyTorch with torch.distributed is left alone', { skip: !hasPython && 'no python' }, () => {
  const dir = fakeTorch(true);
  const r = run(dir, 'import torch.distributed as d\nassert d.group.WORLD == "real-world"\nassert not hasattr(d, "get_rank")\nprint("ok")');
  assert.strictEqual(r.status, 0, r.stderr);
  assert.doesNotMatch(r.stdout, /stand-ins/);
});
