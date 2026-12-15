// The ACE-Step API key: made by the engine, handed to Mirai Music, kept across upgrades.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { startEngine } from './helpers.js';

test('a new install gets a key, and Mirai Music can fetch it with the engine token', async (t) => {
  const e = await startEngine();
  t.after(() => e.stop());
  const r = await e.call('GET', '/ace-key');
  assert.equal(r.status, 200);
  assert.match(r.body.key, /^mirai-[\w-]{20,}$/);
  assert.equal(r.body.port, '8001');
  assert.equal(e.state().env.ACESTEP_API_KEY, r.body.key);
  assert.equal(e.state().envRev, 4);

  // Without the token: refused.
  assert.equal((await e.call('GET', '/ace-key', undefined, { token: 'wrong' })).status, 401);
  // Signing in with a username and password also hands over the key.
  const tok = await e.call('POST', '/auth/token', { username: 'admin', password: 'test-password' }, { token: null });
  assert.equal(tok.status, 200);
  assert.equal(tok.body.aceKey, r.body.key);
});

test('a new key can be made from the dashboard', async (t) => {
  const e = await startEngine();
  t.after(() => e.stop());
  const before = (await e.call('GET', '/ace-key')).body.key;
  const r = await e.call('POST', '/ace-key/new', {});
  assert.equal(r.status, 200, JSON.stringify(r.body));
  const after = (await e.call('GET', '/ace-key')).body.key;
  assert.notEqual(after, before);
  assert.equal(e.state().env.ACESTEP_API_KEY, after);
});

test('upgrading an older install adds a key once, and keeps a key set by hand', async (t) => {
  const old = await startEngine({ state: { envRev: 2, env: { ACESTEP_API_PORT: '8001' } } });
  t.after(() => old.stop());
  assert.match(old.state().env.ACESTEP_API_KEY, /^mirai-/);

  const hand = await startEngine({ state: { envRev: 2, env: { ACESTEP_API_KEY: 'my-own-key' } } });
  t.after(() => hand.stop());
  assert.equal((await hand.call('GET', '/ace-key')).body.key, 'my-own-key');
});

test('a key cleared on purpose after the upgrade stays cleared', async (t) => {
  const e = await startEngine({ state: { envRev: 3, env: { ACESTEP_API_KEY: '' } } });
  t.after(() => e.stop());
  assert.equal((await e.call('GET', '/ace-key')).body.key, '');
  assert.equal(e.state().env.ACESTEP_API_KEY, '');
});
