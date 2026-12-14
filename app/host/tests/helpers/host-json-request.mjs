import assert from 'node:assert/strict';
import { Readable } from 'node:stream';

// Exercise an actual /api handler and its JSON body parser, without opening a port.
export async function requestJson(handle, path, method, body = {}, expected = 200) {
  const url = new URL(path, 'http://localhost');
  const req = Readable.from([Buffer.from(JSON.stringify(body))]);
  req.headers = { 'content-type': 'application/json' };
  let status, result;
  await handle(req, {
    writeHead(code) { status = code; },
    end(text) { result = JSON.parse(text); },
  }, url.pathname, method, url);
  assert.equal(status, expected, method + ' ' + path);
  return result;
}
