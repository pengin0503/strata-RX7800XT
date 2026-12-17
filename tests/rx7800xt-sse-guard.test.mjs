import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';

import {
  createSseHub,
  createSseStream,
  formatSseFrame,
  getSseBackpressureState,
  isResWritable,
  waitForDrain,
  writeSseEvent,
} from '../app/host/server/rx7800xt/sse-guard.mjs';
import { createRx7800xtRouter } from '../app/host/server/rx7800xt/router.mjs';

class MockSseResponse extends EventEmitter {
  constructor({ writeReturns = true, writableLength = 0 } = {}) {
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
    this.socket = new EventEmitter();
    this.socket.destroyed = false;
    this.socket.remoteAddress = '127.0.0.1';
  }

  writeHead(status, headers) {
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
  constructor(url = '/api/rx7800xt/voice/events', method = 'GET') {
    super();
    this.url = url;
    this.method = method;
    this.complete = false;
    this.aborted = false;
    this.socket = { remoteAddress: '127.0.0.1' };
  }
}

describe('Round 26 Track 5: SSE backpressure & writable-guard hardening', () => {
  it('formatSseFrame strips CR/LF from event/id, splits multi-line payloads, and handles circular objects', () => {
    const frame = formatSseFrame('voice\r\nevil', 'line1\nline2', { id: '1\n2', retry: 1500 });
    assert.ok(frame.includes('id: 1 2\n'));
    assert.ok(frame.includes('event: voice evil\n'));
    assert.ok(frame.includes('retry: 1500\n'));
    assert.ok(frame.includes('data: line1\ndata: line2\n\n'));

    const circular = { ok: true };
    circular.self = circular;
    const safeFrame = formatSseFrame('state', circular);
    assert.ok(safeFrame.includes('unserializable_sse_payload'));
  });

  it('guards against ended or destroyed responses without throwing', () => {
    const res = new MockSseResponse();
    res.writableEnded = true;
    assert.equal(isResWritable(res), false);
    const out = writeSseEvent(res, 'tick', { ok: true });
    assert.equal(out.ok, false);
    assert.equal(out.closed, true);
    assert.equal(out.reason, 'not_writable');
    assert.equal(res.chunks.length, 0);
  });

  it('drops frames while backpressured and resumes cleanly after drain', async () => {
    const res = new MockSseResponse({ writeReturns: false });
    const r1 = writeSseEvent(res, 'state', { seq: 1 }, { maxConsecutiveDrops: 5 });
    assert.equal(r1.ok, true);
    assert.equal(r1.backpressured, true);
    assert.equal(res.chunks.length, 1);

    const r2 = writeSseEvent(res, 'state', { seq: 2 }, { maxConsecutiveDrops: 5 });
    assert.equal(r2.ok, false);
    assert.equal(r2.dropped, true);
    assert.equal(r2.reason, 'backpressure_draining');
    assert.equal(res.chunks.length, 1);

    const drainPromise = waitForDrain(res, { timeoutMs: 2000 });
    res._writeReturns = true;
    res.emit('drain');
    const drained = await drainPromise;
    assert.equal(drained.drained, true);

    const r3 = writeSseEvent(res, 'state', { seq: 3 }, { maxConsecutiveDrops: 5 });
    assert.equal(r3.ok, true);
    assert.equal(r3.written, true);
    assert.equal(res.chunks.length, 2);
    assert.equal(getSseBackpressureState(res).droppedCount, 1);
  });

  it('respects writableLength >= maxWritableBytes and writableNeedDrain in writeSseEvent and sendComment', () => {
    const res = new MockSseResponse({ writableLength: 4096 });
    const req = new MockReq();
    const stream = createSseStream(req, res, { maxWritableBytes: 2048, maxConsecutiveDrops: 4 });

    const r1 = stream.send('tick', { n: 1 });
    assert.equal(r1.ok, false);
    assert.equal(r1.dropped, true);
    assert.equal(r1.reason, 'writable_buffer_limit');
    assert.equal(stream.sendComment('keepalive'), false);
    assert.equal(res.chunks.length, 0);

    res.writableLength = 0;
    res.emit('drain');
    assert.equal(stream.sendComment('keepalive'), true);
    assert.equal(res.chunks.length, 1);
    stream.close('done');
  });

  it('waitForDrain handles abort signal, timeout, and close cleanly', async () => {
    const res = new MockSseResponse({ writeReturns: false });
    writeSseEvent(res, 'tick', { n: 1 });

    const ac = new AbortController();
    const pAbort = waitForDrain(res, { signal: ac.signal, timeoutMs: 2000 });
    ac.abort();
    assert.deepEqual(await pAbort, { drained: false, reason: 'aborted' });

    const pTimeout = waitForDrain(res, { timeoutMs: 15 });
    assert.deepEqual(await pTimeout, { drained: false, reason: 'timeout' });

    const pClosed = waitForDrain(res, { timeoutMs: 2000 });
    res.emit('close');
    assert.deepEqual(await pClosed, { drained: false, reason: 'closed' });
  });

  it('evicts chronically stalled slow clients after maxConsecutiveDrops and aborts signal', () => {
    const req = new MockReq();
    const res = new MockSseResponse({ writeReturns: false });
    const stream = createSseStream(req, res, { maxConsecutiveDrops: 2 });

    stream.send('tick', { n: 1 }); // enters backpressure
    stream.send('tick', { n: 2 }); // drop 1
    const r3 = stream.send('tick', { n: 3 }); // drop 2 -> evict
    assert.equal(r3.evicted, true);
    assert.equal(stream.closed, true);
    assert.equal(stream.signal.aborted, true);
    assert.equal(res.destroyed, true);
  });

  it('tears down AbortController and hub membership on req close, and enforces maxClients & closeAll', () => {
    const hub = createSseHub({ maxClients: 2 });
    const req1 = new MockReq();
    const res1 = new MockSseResponse();
    const stream1 = hub.subscribe(req1, res1);
    assert.equal(hub.size, 1);
    assert.equal(stream1.signal.aborted, false);

    const req2 = new MockReq();
    const res2 = new MockSseResponse();
    const stream2 = hub.subscribe(req2, res2);
    assert.equal(hub.size, 2);

    // 3rd client rejected when maxClients=2
    const rejected = hub.subscribe(new MockReq(), new MockSseResponse());
    assert.equal(rejected, null);

    req1.emit('close');
    assert.equal(hub.size, 1);
    assert.equal(stream1.closed, true);
    assert.equal(stream1.signal.aborted, true);

    const bcast = hub.broadcast('ping', { ok: true });
    assert.equal(bcast.sent, 1);
    assert.equal(bcast.activeClients, 1);

    hub.closeAll('shutdown');
    assert.equal(hub.size, 0);
    assert.equal(stream2.closed, true);
    assert.equal(res2.writableEnded, true);
  });

  it('router exposes backpressure-guarded /api/rx7800xt/telemetry/events?once=1 and /api/rx7800xt/voice/events?once=1', async () => {
    const router = createRx7800xtRouter({
      env: {
        STRATA_HC_Q8: '0',
        STRATA_HIP_GRAPH: '0',
        STRATA_HIP_VMM: '0',
        STRATA_NO_QWEN4_MEMORY_GUARD: '1',
      },
      adlxDxgiProvider: async () => ({ tbp_watts: 210, t_mem_c: 76, vram_global_used_mib: 12000, dxgi_budget_mib: 14848 }),
    });

    const req1 = new MockReq('/api/rx7800xt/telemetry/events?once=1', 'GET');
    const res1 = new MockSseResponse();
    await router(req1, res1);
    assert.equal(res1.statusCode, 200);
    assert.equal(res1.writableEnded, true);
    assert.ok(res1.chunks.join('').includes('event: telemetry'));
    assert.ok(res1.chunks.join('').includes('"tbp_watts":210'));

    const req2 = new MockReq('/api/rx7800xt/voice/events?once=1', 'GET');
    const res2 = new MockSseResponse();
    await router(req2, res2);
    assert.equal(res2.statusCode, 200);
    assert.equal(res2.writableEnded, true);
    assert.ok(res2.chunks.join('').includes('event: snapshot'));
  });

  it('router /telemetry/events cleans up interval cleanly if client closes during initial sample', async (t) => {
    let calls = 0;
    let markStarted;
    let releaseSample;
    const sampleStarted = new Promise((resolve) => { markStarted = resolve; });
    const sampleGate = new Promise((resolve) => { releaseSample = resolve; });
    const setIntervalSpy = t.mock.method(globalThis, 'setInterval');
    const router = createRx7800xtRouter({
      adlxDxgiProvider: async () => {
        calls += 1;
        markStarted();
        await sampleGate;
        return { tbp_watts: 195, t_mem_c: 72 };
      },
    });

    const req = new MockReq('/api/rx7800xt/telemetry/events?intervalMs=250', 'GET');
    const res = new MockSseResponse();
    const pending = router(req, res);

    // Wait until sampleTelemetry() is actively in-flight, then disconnect
    await sampleStarted;
    req.emit('close');
    releaseSample();
    await pending;

    // Must not schedule a polling interval once the client has already closed
    assert.equal(setIntervalSpy.mock.callCount(), 0);
    assert.equal(calls, 1);
    assert.equal(res.chunks.length, 0);
  });
});
