/**
 * POST /api/rx7800xt/optin-ab/cancel: cancel a running paired A/B benchmark
 * from the GUI without killing the host or leaving a stale runner.
 */
import test from 'node:test';
import assert from 'node:assert/strict';

import { createRx7800xtRouter } from '../server/rx7800xt/router.mjs';

function makeReq(method, url) {
  return {
    method,
    url,
    headers: { host: '127.0.0.1:4321' },
    socket: { remoteAddress: '127.0.0.1' },
  };
}

function makeRes() {
  let statusCode = 0;
  let body = '';
  return {
    headersSent: false,
    writableEnded: false,
    destroyed: false,
    writeHead(status) {
      statusCode = status;
      this.headersSent = true;
    },
    end(chunk = '') {
      body += chunk;
      this.writableEnded = true;
    },
    get statusCode() { return statusCode; },
    json() { return JSON.parse(body); },
  };
}

test('POST /api/rx7800xt/optin-ab/cancel cancels a running benchmark and rejects an idle one', async () => {
  let cancelCalls = 0;
  let running = true;
  const runner = {
    getState: () => ({ status: running ? 'running' : 'idle', winners: {}, rejected: [] }),
    cancel: () => {
      cancelCalls += 1;
      if (!running) return false;
      running = false;
      return true;
    },
  };
  const router = createRx7800xtRouter({ env: {}, platform: 'linux', optinAbRunner: runner });

  const res1 = makeRes();
  await router(makeReq('POST', '/api/rx7800xt/optin-ab/cancel'), res1);
  assert.equal(res1.statusCode, 200);
  assert.equal(res1.json().ok, true);
  assert.equal(cancelCalls, 1);

  const res2 = makeRes();
  await router(makeReq('POST', '/api/rx7800xt/optin-ab/cancel'), res2);
  assert.equal(res2.statusCode, 409);
  assert.equal(res2.json().ok, false);
  assert.equal(res2.json().error, 'not_running');
  assert.equal(cancelCalls, 2, 'idle cancel must not signal a process again');
});
