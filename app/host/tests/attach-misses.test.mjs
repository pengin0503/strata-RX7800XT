import test from 'node:test';
import assert from 'node:assert/strict';

test('confirmed attach misses are scoped to one window, chat and request, capped and short lived', async t => {
  const values = new Map();
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: {
    getItem: k => values.get(k), setItem: (k, v) => values.set(k, v),
  } });
  t.after(() => prior ? Object.defineProperty(globalThis, 'sessionStorage', prior) : Reflect.deleteProperty(globalThis, 'sessionStorage'));
  t.mock.timers.enable({ apis: ['Date'], now: 1000 });
  const a = await import('../src/lib/attach-misses.ts');
  for (let i = 0; i < 80; i++) a.recordAbsent('Alpha', String(i));
  a.saveAbsent();
  const b = await import('../src/lib/attach-misses.ts?reloaded');
  assert.equal(b.recentlyAbsent('Alpha', '0'), false);
  assert.equal(b.recentlyAbsent('Alpha', '79'), true);
  assert.equal(b.recentlyAbsent('Beta', '79'), false);
  t.mock.timers.tick(60_000);
  assert.equal(b.recentlyAbsent('Alpha', '79'), false);
});

test('a clock rollback is not treated as a fresh absence and expired entries do not come back', async t => {
  const values = new Map();
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: {
    getItem: k => values.get(k), setItem: (k, v) => values.set(k, v),
  } });
  t.after(() => prior ? Object.defineProperty(globalThis, 'sessionStorage', prior) : Reflect.deleteProperty(globalThis, 'sessionStorage'));
  t.mock.timers.enable({ apis: ['Date'], now: 10_000 });
  const a = await import('../src/lib/attach-misses.ts?clock');
  a.recordAbsent('Chat', 'req-1');
  assert.equal(a.recentlyAbsent('Chat', 'req-1'), true);
  t.mock.timers.setTime(9_000);
  assert.equal(a.recentlyAbsent('Chat', 'req-1'), false, 'a timestamp in the future is not trusted');
  t.mock.timers.setTime(10_000 + 60_000);
  assert.equal(a.recentlyAbsent('Chat', 'req-1'), false, 'the TTL still expires');
  t.mock.timers.setTime(10_000 + 30_000);
  assert.equal(a.recentlyAbsent('Chat', 'req-1'), true, 'and is valid inside the window');
});

test('missing or broken sessionStorage never blocks recording or saving', async t => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, get() { throw new Error('storage blocked'); } });
  t.after(() => prior ? Object.defineProperty(globalThis, 'sessionStorage', prior) : Reflect.deleteProperty(globalThis, 'sessionStorage'));
  const a = await import('../src/lib/attach-misses.ts?nostorage');
  a.recordAbsent('Chat', 'req-x');
  assert.equal(a.recentlyAbsent('Chat', 'req-x'), true);
  assert.doesNotThrow(() => a.saveAbsent());
});

test('corrupt stored values fall back to an empty cache', async t => {
  const prior = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: {
    getItem: () => '{broken', setItem() {},
  } });
  t.after(() => prior ? Object.defineProperty(globalThis, 'sessionStorage', prior) : Reflect.deleteProperty(globalThis, 'sessionStorage'));
  const a = await import('../src/lib/attach-misses.ts?corrupt');
  assert.equal(a.recentlyAbsent('Chat', 'req'), false);
  a.recordAbsent('Chat', 'req');
  assert.equal(a.recentlyAbsent('Chat', 'req'), true);
});
