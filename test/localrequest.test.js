import { test } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { localRequest } from '../lib/localrequest.js';

function server(handler) {
  return new Promise((resolve) => {
    const srv = http.createServer(handler);
    srv.headersTimeout = 0; srv.requestTimeout = 0;
    srv.listen(0, '127.0.0.1', () => resolve(srv));
  });
}

test('waits for a slow answer and sends the body', async () => {
  const srv = await server((req, res) => {
    let b = ''; req.on('data', (c) => (b += c));
    req.on('end', () => setTimeout(() => { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ got: JSON.parse(b), auth: req.headers.authorization })); }, 300));
  });
  try {
    const r = await localRequest(srv.address().port, 'POST', '/v1/init', { headers: { Authorization: 'Bearer k' }, body: JSON.stringify({ model: 'x' }), timeoutMs: 5000 });
    assert.equal(r.ok, true);
    assert.deepEqual(JSON.parse(r.text), { got: { model: 'x' }, auth: 'Bearer k' });
  } finally { srv.close(); }
});

test('gives up with a TimeoutError after timeoutMs', async () => {
  const srv = await server(() => {});
  try {
    await assert.rejects(localRequest(srv.address().port, 'GET', '/health', { timeoutMs: 200 }), (e) => e.name === 'TimeoutError');
  } finally { srv.closeAllConnections?.(); srv.close(); }
});

test('reports HTTP errors and a refused connection', async () => {
  const srv = await server((req, res) => { res.writeHead(500); res.end('boom'); });
  const port = srv.address().port;
  const r = await localRequest(port, 'GET', '/x');
  assert.equal(r.ok, false); assert.equal(r.status, 500); assert.equal(r.text, 'boom');
  await new Promise((res) => srv.close(res));
  await assert.rejects(localRequest(port, 'GET', '/x', { timeoutMs: 2000 }), (e) => e.code === 'ECONNREFUSED');
});

test('uses a fresh connection per request (no keep-alive reuse)', async () => {
  const seen = [];
  const srv = await server((req, res) => { seen.push(req.socket.remotePort); res.end('ok'); });
  try {
    const port = srv.address().port;
    for (let i = 0; i < 3; i++) await localRequest(port, 'GET', '/v1/training/status');
    assert.equal(new Set(seen).size, 3);
  } finally { srv.closeAllConnections?.(); srv.close(); }
});

test('repeats a GET once when the connection is reset, but never a POST', async () => {
  let n = 0;
  const srv = await server((req, res) => { if (++n === 1) { req.socket.destroy(); return; } res.end(`answer ${n}`); });
  try {
    const port = srv.address().port;
    const r = await localRequest(port, 'GET', '/v1/training/status');
    assert.equal(r.text, 'answer 2');
    n = 0;
    await assert.rejects(localRequest(port, 'POST', '/v1/training/start', { body: '{}' }), (e) => /ECONNRESET|socket hang up/.test(e.code || e.message));
    assert.equal(n, 1);
  } finally { srv.closeAllConnections?.(); srv.close(); }
});
