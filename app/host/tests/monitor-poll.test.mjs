import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { transform } from 'esbuild';

const { code } = await transform(await readFile(new URL('../src/lib/monitor-poll.ts', import.meta.url), 'utf8'), { loader: 'ts', format: 'esm' });
const { createVisibilityPoll } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

function harness({ initialState = 'visible', intervalMs = 10000 } = {}) {
  let state = initialState;
  let nextId = 1;
  const timers = new Map();
  const listeners = new Set();
  const requests = [];
  const doc = {
    get visibilityState() { return state; },
    addEventListener(type, fn) { assert.equal(type, 'visibilitychange'); listeners.add(fn); },
    removeEventListener(type, fn) { assert.equal(type, 'visibilitychange'); listeners.delete(fn); },
  };
  const poll = createVisibilityPoll({
    intervalMs,
    document: doc,
    setInterval(fn, ms) { const id = nextId++; timers.set(id, { fn, ms }); return id; },
    clearInterval(id) { timers.delete(id); },
    request(signal) { requests.push({ signal, at: requests.length }); },
  });
  return {
    poll, doc, requests, timers, listeners,
    setVisibility(next) { state = next; for (const fn of listeners) fn(); },
    fireTimers() { for (const { fn } of [...timers.values()]) fn(); },
  };
}

test('visible Monitor polls immediately, clears the timer while hidden, and refreshes once on resume', () => {
  const h = harness({ intervalMs: 10000 });
  const detach = h.poll.attach();
  assert.equal(h.requests.length, 1);
  assert.equal(h.timers.size, 1);
  assert.equal([...h.timers.values()][0].ms, 10000);

  h.fireTimers();
  assert.equal(h.requests.length, 2);

  h.setVisibility('hidden');
  assert.equal(h.timers.size, 0, 'hidden clears the interval');
  const abortedOnHide = h.requests[h.requests.length - 1].signal.aborted;
  assert.equal(abortedOnHide, true, 'hide aborts the in-flight request');
  h.fireTimers();
  assert.equal(h.requests.length, 2, 'no polls while hidden');

  h.setVisibility('visible');
  assert.equal(h.requests.length, 3, 'resume issues one fresh read');
  assert.equal(h.timers.size, 1);
  assert.equal(h.requests[2].signal.aborted, false);

  detach();
  assert.equal(h.timers.size, 0);
  assert.equal(h.listeners.size, 0);
  assert.equal(h.requests[2].signal.aborted, true);
});

test('a new request always aborts the previous in-flight one', () => {
  const h = harness({ initialState: 'hidden' });
  const detach = h.poll.attach();
  assert.equal(h.requests.length, 0);
  h.setVisibility('visible');
  h.poll.ask();
  assert.equal(h.requests.length, 2);
  assert.equal(h.requests[0].signal.aborted, true);
  assert.equal(h.requests[1].signal.aborted, false);
  detach();
});

test('MonitorScreen uses the visibility-aware poll instead of an unconditional interval', async () => {
  const src = await readFile(new URL('../src/screens/Monitor.tsx', import.meta.url), 'utf8');
  assert.match(src, /createVisibilityPoll\(/);
  assert.match(src, /return poll\.attach\(\);/);
  assert.doesNotMatch(src, /setInterval\(ask,/);
});
