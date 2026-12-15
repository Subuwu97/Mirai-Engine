import { test } from 'node:test';
import assert from 'node:assert/strict';
import { noteStartStep, startBreakdown } from '../lib/startsteps.js';

test('model start steps come from ACE-Step log lines and add up to a breakdown', () => {
  const p = { status: 'starting', startedAt: 0, steps: [] };
  const at = (s) => s * 1000;
  noteStartStep(p, '[API Server] Initializing models...', at(10));
  noteStartStep(p, '[API Server] Loading primary DiT model: acestep-v15-turbo', at(12));
  noteStartStep(p, '[initialize_service] Attempting to load model with attention implementation: sdpa', at(13));
  assert.equal(p.step.text, 'loading the audio model');
  noteStartStep(p, '[API Server] Loading LLM model...', at(70));
  noteStartStep(p, '2026 | INFO | loading 5Hz LM tokenizer... it may take 80~90s', at(71));
  noteStartStep(p, 'Constrained processor initialized in 3.20 seconds', at(160));
  noteStartStep(p, 'random line', at(161));
  noteStartStep(p, '[mirai] Planner weights loaded in torch.bfloat16 on cuda in 20.0 s', at(180));
  noteStartStep(p, '[API Server] All models initialized successfully!', at(181));
  assert.equal(p.step.text, 'starting the web server');
  const text = startBreakdown(p, at(183));
  assert.equal(text, "starting Python 10 s, getting ready 2 s, loading the audio model 58 s, loading the planner's word list 1 min 29 s, loading the planner's weights 20 s, starting the web server 2 s");
});

test('steps are only tracked while the model is starting', () => {
  const p = { status: 'running', steps: [] };
  noteStartStep(p, '[API Server] Loading LLM model...', 5);
  assert.equal(p.step, undefined);
});
