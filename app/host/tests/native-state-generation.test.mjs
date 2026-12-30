/**
 * X19 (v0.2.45/46 download-state sharing): generation-guarded native state.
 *
 * A delayed SSE frame or a slow `/api/native` poll must not roll the page back to an older snapshot
 * (e.g. a cancelled download appearing to run again). The host emits a monotonic `generation`;
 * the shared page store rejects older generations while preserving request-revision ordering.
 */
import test from 'node:test';
import assert from 'node:assert/strict';

import { isStaleNativeState, nativeStateGeneration } from '../src/lib/native-generation.ts';
import { createNativeStateStore } from '../src/lib/native-state-store.ts';
import { nativeFixture, finishJob } from './helpers/native-fixture.mjs';

const snapshot = (generation, summary) => ({ available: true, jobs: [], summary, generation });

test('generation parsing accepts only non-negative safe integers', () => {
  assert.equal(nativeStateGeneration(snapshot(0, 'a')), 0);
  assert.equal(nativeStateGeneration(snapshot(17, 'a')), 17);
  assert.equal(nativeStateGeneration({ available: true, jobs: [] }), null);
  for (const bad of [-1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1, '3', null, true]) {
    assert.equal(nativeStateGeneration({ generation: bad }), null, `${String(bad)} is not a generation`);
  }
  assert.equal(nativeStateGeneration(null), null);
});

test('stale snapshots are rejected by generation or by a newer generation already applied', () => {
  assert.equal(isStaleNativeState(snapshot(7, 'new'), snapshot(6, 'old')), true);
  assert.equal(isStaleNativeState(snapshot(7, 'same'), snapshot(7, 'same')), false);
  assert.equal(isStaleNativeState(snapshot(7, 'new'), snapshot(8, 'newer')), false);
  assert.equal(isStaleNativeState(snapshot(7, 'new'), snapshot(6, 'old'), 9), true);
  // A host without generation falls back to revision ordering (never considered stale here).
  assert.equal(isStaleNativeState({ generation: 9 }, { available: true, jobs: [] }), false);
});

test('the shared store keeps the newest generation whichever reader finishes first', () => {
  const store = createNativeStateStore();
  let notifications = 0;
  store.subscribe(() => { notifications += 1; });

  assert.equal(store.put(snapshot(3, 'poll')), true);
  assert.equal(store.get().summary, 'poll');
  // An SSE frame from the same generation that arrived later wins over the poll.
  assert.equal(store.put(snapshot(4, 'sse')), true);
  assert.equal(store.get().summary, 'sse');
  // A slow poll holding an older snapshot cannot roll it back, even with a newer request revision.
  assert.equal(store.put(snapshot(3, 'stale poll'), store.nextRevision()), false);
  assert.equal(store.get().summary, 'sse');
  assert.equal(store.get().generation, 4);
  // A frame older than one already applied is rejected even after an optimistic same-generation edit.
  assert.equal(store.put(snapshot(5, 'sse newer')), true);
  assert.equal(store.put({ ...store.get(), summary: 'optimistic job' }), true);
  assert.equal(store.put(snapshot(4, 'delayed frame')), false);
  assert.equal(store.get().summary, 'optimistic job');
  assert.equal(notifications, 4);
});

test('request revisions still order legacy snapshots with no generation', () => {
  const store = createNativeStateStore();
  const old = store.nextRevision();
  const current = store.nextRevision();
  assert.equal(store.put({ available: true, jobs: [], summary: 'current' }, current), true);
  assert.equal(store.put({ available: true, jobs: [], summary: 'older' }, old), false);
  assert.equal(store.get().summary, 'current');
});

test('the host emits a strictly increasing generation on state changes', async () => {
  const f = nativeFixture();
  try {
    await f.control.refresh(true);
    const first = f.control.state();
    assert.equal(typeof first.generation, 'number');
    assert.ok(first.generation >= 1, 'at least one emission happened');
    await finishJob(f.control, f.control.operation('load', { model: 'iq2_xs' }).id);
    const next = f.control.state();
    assert.ok(next.generation > first.generation, 'a job completion advances the generation');
    await f.control.refresh(true);
    assert.ok(f.control.state().generation >= next.generation);
  } finally {
    await f.cleanup();
  }
});
