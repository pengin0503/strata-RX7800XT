import test from 'node:test';
import assert from 'node:assert/strict';
import { within } from './helpers/within.mjs';

test('within exposes the outcome, cancels its timer on settlement, and still rejects a stuck wait', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const observed = [];
  const original = globalThis.clearTimeout;
  t.mock.method(globalThis, 'clearTimeout', timer => { observed.push(timer); original(timer); });
  const bad = new Error('actual failure');
  assert.equal(await within(Promise.resolve('ready'), 10000, 'ready'), 'ready');
  await assert.rejects(within(Promise.reject(bad), 10000, 'failed'), error => error === bad);
  assert.equal(observed.length, 2, 'both completed paths clear the pending deadline');
  const stuck = assert.rejects(within(new Promise(() => {}), 10000, 'the worker'), /^Error: the worker: still waiting after 10000 ms$/);
  t.mock.timers.tick(10000);
  await stuck;
  assert.equal(observed.length, 3);
});
