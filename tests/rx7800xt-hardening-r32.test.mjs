import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';

import {
  DEFAULT_COMPACTOR_MAX_ENTRIES,
  DEFAULT_MAX_PARTIAL_TAILS_PER_NODE,
  DEFAULT_MAX_SESSIONS,
  DEFAULT_MAX_VIOLATIONS_PER_SESSION,
  RadixPrefixCache,
  RadixTree,
  SessionPrefixGuard,
  StrataSnapPromotionFilter,
  WriteOnceToolCompactor,
  canonicalJsonStringify,
  canonicalizeValue,
  compactToolOutputDeterministic,
  extractAndDeferVolatileMetadata,
  toRadixUnits,
} from '../app/host/server/rx7800xt/radix-prefix-cache.mjs';

import {
  DEFAULT_MAX_HISTORY_ENTRIES,
  DEFAULT_RECOVERY_HOLD_MS,
  DEFAULT_RESERVED_FREE_RAM_GIB,
  GOVERNOR_STATES,
  KV_FORMAT_BLOCK_GTQ,
  VRAM_CAP_GIB as GOV_VRAM_CAP_GIB,
  VRAM_CAP_MIB as GOV_VRAM_CAP_MIB,
  checkInvariants,
  createMultitaskGovernor,
  evaluateHysteresisState,
  normalizeTelemetry,
  planDegradationLadder,
} from '../app/host/server/rx7800xt/multitask-governor.mjs';

import {
  DEFAULT_MAX_CONSECUTIVE_DROPS,
  DEFAULT_MAX_SSE_CLIENTS,
  DEFAULT_MAX_WRITABLE_BYTES,
  createSseHub,
  createSseStream,
  formatSseFrame,
  getSseBackpressureState,
  waitForDrain,
  writeSseEvent,
} from '../app/host/server/rx7800xt/sse-guard.mjs';

import {
  BLOCK_GTQ_SUGGESTION,
  RAM_HARD_CAP_GIB,
  VRAM_CAP_GIB as RAM_VRAM_CAP_GIB,
  VRAM_CAP_MIB as RAM_VRAM_CAP_MIB,
  checkMemoryCaps,
  createRamGuard,
  evaluateHysteresis,
  is940kK8v4Request,
  planEvictions,
} from '../app/host/server/rx7800xt/ram-guard.mjs';

class MockRes extends EventEmitter {
  constructor({ writeReturns = true, writableLength = 0, throwOnWriteHead = false } = {}) {
    super();
    this.statusCode = null;
    this.headers = null;
    this.headersSent = false;
    this.writableEnded = false;
    this.destroyed = false;
    this.closed = false;
    this.writable = true;
    this.writableLength = writableLength;
    this.chunks = [];
    this._writeReturns = writeReturns;
    this._throwOnWriteHead = throwOnWriteHead;
    this.socket = new EventEmitter();
    this.socket.destroyed = false;
  }

  writeHead(status, headers) {
    if (this._throwOnWriteHead) throw new Error('headers_failed');
    this.statusCode = status;
    this.headers = headers;
    this.headersSent = true;
  }

  write(chunk) {
    this.chunks.push(String(chunk));
    return typeof this._writeReturns === 'function' ? this._writeReturns(chunk) : this._writeReturns;
  }

  end(chunk) {
    if (chunk !== undefined) this.chunks.push(String(chunk));
    this.writableEnded = true;
    this.writable = false;
    this.emit('finish');
    this.emit('close');
  }

  destroy() {
    this.destroyed = true;
    this.writable = false;
    this.socket.destroyed = true;
    this.emit('close');
  }
}

class MockReq extends EventEmitter {
  constructor() {
    super();
    this.complete = false;
    this.aborted = false;
    this.socket = { remoteAddress: '127.0.0.1' };
  }
}

describe('R32-T5: shared constant consistency across RX 7800 XT modules', () => {
  it('keeps VRAM cap and Block-GTQ suggestion constants identical across ram-guard and multitask-governor', () => {
    assert.equal(GOV_VRAM_CAP_GIB, RAM_VRAM_CAP_GIB);
    assert.equal(GOV_VRAM_CAP_MIB, RAM_VRAM_CAP_MIB);
    assert.equal(GOV_VRAM_CAP_GIB * 1024, GOV_VRAM_CAP_MIB);
    assert.equal(KV_FORMAT_BLOCK_GTQ, BLOCK_GTQ_SUGGESTION);
    assert.equal(RAM_HARD_CAP_GIB, 25.5);
  });
});

describe('R32-T5: radix-prefix-cache.mjs hardening & bounded memory', () => {
  it('guards toRadixUnits and RadixTree against Infinity, NaN, and negative chunkSize/maxCachedTokens', () => {
    const tokens = [10, 20, 30, 40, 50];
    const infUnits = toRadixUnits(tokens, Infinity);
    assert.equal(infUnits.units.length, 5);
    assert.equal(infUnits.tailTokens.length, 0);

    const nanUnits = toRadixUnits(tokens, NaN);
    assert.equal(nanUnits.units.length, 5);

    const negUnits = toRadixUnits(tokens, -8);
    assert.equal(negUnits.units.length, 5);

    const tree = new RadixTree({ maxCachedTokens: Infinity, chunkSize: Infinity });
    assert.ok(Number.isFinite(tree.maxCachedTokens));
    assert.equal(tree.chunkSize, 1);
  });

  it('handles circular references, Date, NaN/Infinity, and functions deterministically in canonicalizeValue', () => {
    const obj = {
      b: NaN,
      a: Infinity,
      c: -Infinity,
      d: new Date('2026-12-09T00:00:00.000Z'),
      fn: () => 1,
      sym: Symbol('x'),
    };
    obj.self = obj;
    const canon = canonicalizeValue(obj);
    assert.equal(canon.a, null);
    assert.equal(canon.b, null);
    assert.equal(canon.c, null);
    assert.equal(canon.d, '2026-12-09T00:00:00.000Z');
    assert.equal(canon.self, '[Circular]');
    assert.equal('fn' in canon, false);
    assert.equal('sym' in canon, false);
    assert.doesNotThrow(() => JSON.parse(canonicalJsonStringify(obj)));
  });

  it('guards compactToolOutputDeterministic against NaN, Infinity, and negative options', () => {
    const raw = Array.from({ length: 200 }, (_, i) => `line ${i} payload`).join('\n');
    const res = compactToolOutputDeterministic(raw, {
      maxChars: Infinity,
      headLines: -5,
      tailLines: NaN,
      maxDiagnosticLines: -10,
    });
    assert.equal(res.truncated, true);
    assert.ok(res.text.includes('[compacted:'));
    assert.ok(!res.text.includes('undefined'));
  });

  it('enforces bounded LRU cap on WriteOnceToolCompactor', () => {
    assert.equal(DEFAULT_COMPACTOR_MAX_ENTRIES, 2048);
    const compactor = new WriteOnceToolCompactor({ maxEntries: 3 });
    compactor.compact('k1', 'alpha');
    compactor.compact('k2', 'beta');
    compactor.compact('k3', 'gamma');
    // Touch k1 so k2 becomes LRU
    assert.equal(compactor.compact('k1', 'alpha-ignored').fromWriteOnceCache, true);
    compactor.compact('k4', 'delta');

    assert.equal(compactor.has('k2'), false);
    assert.equal(compactor.has('k1'), true);
    assert.equal(compactor.has('k3'), true);
    assert.equal(compactor.has('k4'), true);
    assert.equal(compactor.stats().entries, 3);
    assert.equal(compactor.stats().evictions, 1);
  });

  it('enforces bounded LRU session cap & violation cap on SessionPrefixGuard and RadixPrefixCache', () => {
    assert.equal(DEFAULT_MAX_SESSIONS, 1024);
    assert.equal(DEFAULT_MAX_VIOLATIONS_PER_SESSION, 64);
    const guard = new SessionPrefixGuard({ maxSessions: 2, maxViolationsPerSession: 3 });
    guard.enforce('s1', { reasoning_effort: 'high' });
    guard.enforce('s2', { reasoning_effort: 'high' });
    // Touch s1 so s2 is LRU
    guard.enforce('s1', { reasoning_effort: 'low' });
    guard.enforce('s1', { reasoning_effort: 'medium' });
    guard.enforce('s1', { reasoning_effort: 'low' });
    guard.enforce('s1', { reasoning_effort: 'medium' });
    assert.equal(guard.getSessionState('s1').violations.length, 3);

    guard.enforce('s3', { reasoning_effort: 'high' });
    assert.equal(guard.getSessionState('s2'), null);
    assert.equal(guard.stats().activeSessions, 2);

    const cache = new RadixPrefixCache({ maxSessions: 2 });
    cache.prepareRequest('a', { systemPrompt: 'sys', messages: [{ role: 'user', content: 'hi' }] });
    cache.prepareRequest('b', { systemPrompt: 'sys', messages: [{ role: 'user', content: 'yo' }] });
    cache.prepareRequest('c', { systemPrompt: 'sys', messages: [{ role: 'user', content: 'hey' }] });
    assert.equal(cache._sessionLastTokens.size, 2);
    assert.equal(cache.sessionGuard.stats().activeSessions, 2);
  });

  it('bounds partialTails per node, matches partial tails zero-alloc, evicts LRU leaf in O(N), and makes release() idempotent', () => {
    assert.equal(DEFAULT_MAX_PARTIAL_TAILS_PER_NODE, 32);
    const tree = new RadixTree({ chunkSize: 4, maxPartialTailsPerNode: 2, maxCachedTokens: 100 });
    tree.insert([1, 2, 3, 4, 10, 11]);
    tree.insert([1, 2, 3, 4, 20, 21]);
    tree.insert([1, 2, 3, 4, 30, 31]);

    const m30 = tree.matchPrefix([1, 2, 3, 4, 30, 31, 99]);
    assert.equal(m30.matchedTokens, 6);
    assert.ok(m30.node.partialTails.length <= 2);

    // O(N) evictOneLeaf picks oldest tick then lowest id
    const evTree = new RadixTree({ chunkSize: 1, maxCachedTokens: 100 });
    const a = evTree.insert([1, 2]).node;
    const b = evTree.insert([3, 4]).node;
    evTree.matchPrefix([1, 2]); // touch a so b is older
    const evicted = evTree.evictOneLeaf();
    assert.equal(evicted.node.id, b.id);
    assert.ok(a.parent !== null);

    // Idempotent release() prevents double-decrement of shared prefix refCount
    const cache = new RadixPrefixCache();
    const r1 = cache.prepareRequest('s1', { systemPrompt: 'shared', messages: [{ role: 'user', content: 'q' }] }, { lock: true });
    const r2 = cache.prepareRequest('s2', { systemPrompt: 'shared', messages: [{ role: 'user', content: 'q' }] }, { lock: true });
    assert.equal(r1.node.refCount, 2);
    r1.release();
    r1.release(); // second call must be a no-op
    assert.equal(r1.node.refCount, 1);
    r2.release();
    assert.equal(r1.node.refCount, 0);
  });

  it('guards StrataSnapPromotionFilter against Infinity/NaN quotas and corrupted imported entries', () => {
    const filter = new StrataSnapPromotionFilter({
      minTokens: Infinity,
      maxIndexEntries: NaN,
      maxDiskBytes: -100,
    });
    assert.ok(Number.isFinite(filter.minTokens) && filter.minTokens > 0);
    assert.ok(Number.isFinite(filter.maxIndexEntries) && filter.maxIndexEntries > 0);
    assert.ok(Number.isFinite(filter.maxDiskBytes) && filter.maxDiskBytes > 0);

    const f2 = new StrataSnapPromotionFilter({ minTokens: 10, maxDiskBytes: 1000 });
    f2.recordPrefix({ envFingerprint: 'e1', prefixHash: 'p1', tokenCount: 20, estimatedSnapBytes: 500 });
    const infPromo = f2.recordPrefix({ envFingerprint: 'e1', prefixHash: 'p1', tokenCount: 20, estimatedSnapBytes: Infinity });
    assert.equal(infPromo.promoted, false);
    assert.equal(infPromo.reason, 'exceeds_disk_quota');

    f2.importIndex({
      entries: [
        { key: 'k1', envFingerprint: 'e1', prefixHash: 'p1', hits: NaN, tokenCount: -5, snapBytes: Infinity, promoted: true, lastAccessTick: NaN },
      ],
    });
    assert.equal(f2.stats().diskUsedBytes, 0);
  });

  it('reuses precompiled default regexes and ignores non-RegExp extraPatterns safely', () => {
    const text = 'Hello\nCurrent Time: 2026-12-09\nWorld';
    const r1 = extractAndDeferVolatileMetadata(text, { extraPatterns: [null, 'not-a-regex', /World/] });
    const r2 = extractAndDeferVolatileMetadata(text, { extraPatterns: [/World/] });
    assert.equal(r1.stableText, 'Hello');
    assert.equal(r2.stableText, 'Hello');
    assert.equal(r1.volatileCount, 2);
  });
});

describe('R32-T5: multitask-governor.mjs hardening & bounded history', () => {
  it('enforces bounded history with an ordered snapshot that does not grow in place', () => {
    assert.equal(DEFAULT_MAX_HISTORY_ENTRIES, 512);
    const gov = createMultitaskGovernor({ maxHistoryEntries: 5, recoveryHoldMs: 1000 });
    const histRef = gov.history;
    for (let i = 0; i < 12; i++) {
      gov.evaluate({ nowMs: i * 1000, freeRamGiB: 12, vramUsedGiB: 10, pagefileUsedGiB: 0, ioReadMBps: 0 });
    }
    assert.deepEqual(histRef, []);
    assert.notEqual(gov.history, histRef);
    assert.equal(gov.history.length, 5);
    assert.equal(gov.history[0].nowMs, 7000);
    assert.equal(gov.history[4].nowMs, 11000);
  });

  it('guards checkInvariants, evaluateHysteresisState, and planDegradationLadder against NaN/Infinity/negative/clock-skew', () => {
    const tel = normalizeTelemetry({ totalRamGiB: 32, freeRamGiB: 10, vramUsedGiB: 10, pagefileUsedGiB: 0, ioReadMBps: 0 });
    const inv = checkInvariants(tel, NaN);
    assert.equal(inv.ok, true);
    assert.equal(inv.marginGiB, Number((10 - DEFAULT_RESERVED_FREE_RAM_GIB).toFixed(2)));

    // Non-finite nowMs fails closed to CRITICAL
    const badTs = evaluateHysteresisState({
      currentState: GOVERNOR_STATES.NORMAL,
      telemetry: tel,
      invariants: inv,
      nowMs: NaN,
    });
    assert.equal(badTs.nextState, GOVERNOR_STATES.CRITICAL);
    assert.equal(badTs.reason, 'invalid_timestamp_fail_closed');

    // Backwards clock skew resets recoveryCandidateSinceMs instead of locking recovery forever
    const skewed = evaluateHysteresisState({
      currentState: GOVERNOR_STATES.GUARDED,
      telemetry: tel,
      invariants: inv,
      foregroundAnalysis: { hasHeavyDev: false, spikeDetected: false },
      nowMs: 1000,
      recoveryCandidateSinceMs: 9000,
      recoveryHoldMs: Infinity, // falls back to DEFAULT_RECOVERY_HOLD_MS
    });
    assert.equal(skewed.recoveryCandidateSinceMs, 1000);
    const recovered = evaluateHysteresisState({
      currentState: GOVERNOR_STATES.GUARDED,
      telemetry: tel,
      invariants: inv,
      foregroundAnalysis: { hasHeavyDev: false, spikeDetected: false },
      nowMs: 1000 + DEFAULT_RECOVERY_HOLD_MS,
      recoveryCandidateSinceMs: skewed.recoveryCandidateSinceMs,
      recoveryHoldMs: Infinity,
    });
    assert.equal(recovered.nextState, GOVERNOR_STATES.NORMAL);

    // planDegradationLadder ignores Infinity ctxTokens and sorts NaN lastUsedAt deterministically
    const plan = planDegradationLadder({
      state: GOVERNOR_STATES.CRITICAL,
      telemetry: tel,
      reservedFreeRamGiB: NaN,
      ctxTokens: Infinity,
      cpuWorkers: -4,
      voiceOcrWorkers: [
        { id: 'w-b', kind: 'voice', idle: true, ramGiB: 0.5, lastUsedAt: NaN },
        { id: 'w-a', kind: 'voice', idle: true, ramGiB: 0.5, lastUsedAt: Infinity },
      ],
    });
    assert.equal(plan.kvProposal, null);
    assert.equal(plan.actions.find((a) => a.step === 1).targetId, 'w-a');
  });
});

describe('R32-T5: sse-guard.mjs hardening & broadcast optimization', () => {
  it('guards against null options and NaN/Infinity/negative caps in writeSseEvent, createSseStream, waitForDrain, and createSseHub', async () => {
    assert.equal(formatSseFrame('ev', { a: 1 }, null), 'event: ev\ndata: {"a":1}\n\n');

    const hub = createSseHub({ maxClients: NaN, maxWritableBytes: Infinity, maxConsecutiveDrops: -5 });
    assert.equal(hub.stats().maxClients, DEFAULT_MAX_SSE_CLIENTS);

    // Empty broadcast is a zero-allocation fast-path
    assert.deepEqual(hub.broadcast('ping', { ok: true }), {
      sent: 0,
      dropped: 0,
      closed: 0,
      evicted: 0,
      activeClients: 0,
    });

    const res = new MockRes({ writeReturns: false });
    const r1 = writeSseEvent(res, 'tick', { n: 1 }, { maxWritableBytes: NaN, maxConsecutiveDrops: Infinity });
    assert.equal(r1.ok, true);
    assert.equal(r1.backpressured, true);
    assert.equal(DEFAULT_MAX_WRITABLE_BYTES, 256 * 1024);
    assert.equal(DEFAULT_MAX_CONSECUTIVE_DROPS, 32);

    const readyRes = new MockRes();
    const readyOut = await waitForDrain(readyRes, null);
    assert.deepEqual(readyOut, { drained: true, reason: 'ready' });
    const drainP = waitForDrain(res, null);
    res.emit('drain');
    assert.deepEqual(await drainP, { drained: true, reason: 'drain' });
  });

  it('handles writeHead error cleanly, accounts end() stats, and serializes broadcast payload once across clients', () => {
    const brokenRes = new MockRes({ throwOnWriteHead: true });
    const brokenStream = createSseStream(new MockReq(), brokenRes);
    assert.equal(brokenStream.closed, true);
    assert.equal(brokenStream.closeReason, 'write_head_error');

    const resEnd = new MockRes();
    const sEnd = createSseStream(new MockReq(), resEnd);
    assert.equal(sEnd.end('bye', { done: true }), true);
    assert.equal(getSseBackpressureState(resEnd).writtenCount, 1);
    assert.ok(getSseBackpressureState(resEnd).bytesWritten > 0);

    // Verify hub.broadcast serializes payload only once for N clients
    let toJsonCalls = 0;
    const payload = {
      toJSON() {
        toJsonCalls += 1;
        return { seq: 42 };
      },
    };
    const hub = createSseHub({ maxClients: 4 });
    const r1 = new MockRes();
    const r2 = new MockRes();
    const r3 = new MockRes();
    hub.subscribe(new MockReq(), r1);
    hub.subscribe(new MockReq(), r2);
    hub.subscribe(new MockReq(), r3);

    const bcast = hub.broadcast('update', payload);
    assert.equal(bcast.sent, 3);
    assert.equal(toJsonCalls, 1);
    assert.equal(r1.chunks[0], 'event: update\ndata: {"seq":42}\n\n');
    assert.equal(r2.chunks[0], r1.chunks[0]);
    assert.equal(r3.chunks[0], r1.chunks[0]);
    hub.closeAll();
  });
});

describe('R32-T5: ram-guard.mjs edge-case & fail-closed hardening', () => {
  it('prevents NaN/Infinity thresholds from bypassing hard_refusal or admission caps', () => {
    const poisoned = { HARD_REFUSE: NaN, SOFT_WARN: Infinity, SOFT_RECOVER: -10, ADMISSION_MAX: NaN };
    assert.equal(evaluateHysteresis(25.1, 'normal', poisoned), 'hard_refusal');
    assert.equal(evaluateHysteresis(24.2, 'normal', poisoned), 'soft_pressure');

    const dec = planEvictions({ ramUsedGiB: 25.1, reqGiB: 1.0, thresholds: poisoned });
    assert.equal(dec.admitted, false);
    assert.equal(dec.code, 'ram_hard_refusal');
  });

  it('fails closed on invalid explicit ramUsedGiB in createRamGuard.evaluate instead of falling back to host sampler', () => {
    const guard = createRamGuard({ sampleRamFn: () => 12.0 });
    const badNeg = guard.evaluate({ ramUsedGiB: -5, reqGiB: 1.0 });
    assert.equal(badNeg.admitted, false);
    assert.equal(badNeg.code, 'invalid_ram_sample');
    assert.equal(badNeg.hysteresisState, 'hard_refusal');

    guard.reset();
    const badNan = guard.evaluate({ ramUsedGiB: NaN, reqGiB: 1.0 });
    assert.equal(badNan.admitted, false);
    assert.equal(badNan.code, 'invalid_ram_sample');
    assert.equal(badNan.hysteresisState, 'hard_refusal');
  });

  it('rejects empty-string inputs in checkMemoryCaps, handles null multiChatCount, and sorts NaN lastUsedAt deterministically', () => {
    const capRes = checkMemoryCaps({ ramUsedGiB: '', vramUsedGib: '' });
    assert.equal(capRes.ok, false);
    assert.equal(capRes.ramCapExceeded, true);
    assert.equal(capRes.vramCapExceeded, true);

    assert.equal(is940kK8v4Request({ ctxTokens: Infinity, kvCacheType: 'k8v4' }), false);

    // multiChatCount: null should count multi_chat items instead of coercing null -> 0
    const mutexDec = planEvictions({
      ramUsedGiB: 18.0,
      reqGiB: 0.5,
      multiChatCount: null,
      requestModality: 'vision',
      workloads: [
        { id: 'c1', kind: 'multi_chat', ramGiB: 1.0, active: true },
        { id: 'c2', kind: 'multi_chat', ramGiB: 1.0, active: true },
        { id: 'v-b', kind: 'voice', ramGiB: 0.5, lastUsedAt: NaN },
        { id: 'v-a', kind: 'voice', ramGiB: 0.5, lastUsedAt: Infinity },
      ],
    });
    assert.equal(mutexDec.admitted, true);
    assert.deepEqual(mutexDec.evictions.map((e) => e.id), ['v-a', 'v-b']);
  });
});
