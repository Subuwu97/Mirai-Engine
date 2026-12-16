import http from 'node:http';

/**
 * One HTTP request to the local model, waiting up to timeoutMs for the answer. Plain node:http on
 * purpose: Node's fetch() gives up on any request whose answer hasn't started after 5 minutes
 * (undici's headersTimeout), whatever timeout we ask for, and loading XL from a hard drive takes
 * longer than that, so a slow /v1/init looked like the model had died.
 */
export function localRequest(port, method, p, { headers = {}, body, timeoutMs = 120_000 } = {}) {
  return new Promise((resolve, reject) => {
    const payload = body == null ? null : Buffer.from(body);
    const req = http.request({
      host: '127.0.0.1', port, path: p, method,
      headers: { ...headers, ...(payload ? { 'Content-Length': payload.length } : {}) },
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => { clearTimeout(timer); resolve({ status: res.statusCode, ok: res.statusCode >= 200 && res.statusCode < 300, text: Buffer.concat(chunks).toString('utf8') }); });
      res.on('error', (err) => { clearTimeout(timer); reject(err); });
    });
    const timer = setTimeout(() => {
      req.destroy(Object.assign(new Error(`No answer after ${timeoutMs} ms`), { name: 'TimeoutError' }));
    }, timeoutMs);
    req.on('error', (err) => { clearTimeout(timer); reject(err); });
    if (payload) req.write(payload);
    req.end();
  });
}
