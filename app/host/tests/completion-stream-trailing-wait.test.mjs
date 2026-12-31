/**
 * Offline completion-stream framing tests (upstream v0.2.45/46 X02).
 *
 * Synthetic byte readers and a fake clock: no sockets, no localhost bind, no GPU.
 * These reproduce the hang where an engine emits `finish_reason` and leaves the
 * HTTP connection open without `[DONE]`, and verify trailers still arrive.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readCompletionStream, MAX_SSE_LINE_CHARS, TRAIL_WAIT_MS } from '../server/completion-stream.mjs';

const tick = () => new Promise(r => setImmediate(r));
const frame = (obj) => `data: ${JSON.stringify(obj)}\n\n`;
const delta = (text, finish_reason) => frame({ choices: [{ delta: { content: text }, finish_reason }] });

function fakeClock() {
  let t = 0, nextId = 1;
  const tasks = new Map();
  return {
    now: () => t,
    timer(fn, ms) {
      const id = nextId++;
      tasks.set(id, { at: t + ms, fn });
      return id;
    },
    clearTimer(id) { tasks.delete(id); },
    advance(ms) {
      t += ms;
      for (const [id, task] of [...tasks]) {
        if (task.at <= t) { tasks.delete(id); task.fn(); }
      }
    },
    pending: () => tasks.size,
  };
}

function controlledReader(initial = []) {
  const queue = initial.map(c => (typeof c === 'string' ? Buffer.from(c, 'utf8') : c));
  let waiting = null;
  let ended = false;
  let cancelCalls = 0;
  return {
    push(chunk) {
      const bytes = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk;
      if (waiting) { const w = waiting; waiting = null; w.resolve({ done: false, value: bytes }); }
      else queue.push(bytes);
    },
    end() {
      if (waiting) { const w = waiting; waiting = null; w.resolve({ done: true }); }
      else ended = true;
    },
    reader: {
      read() {
        if (queue.length) return Promise.resolve({ done: false, value: queue.shift() });
        if (ended) return Promise.resolve({ done: true });
        return new Promise((resolve, reject) => { waiting = { resolve, reject }; });
      },
      cancel() {
        cancelCalls++;
        ended = true;
        if (waiting) { const w = waiting; waiting = null; w.resolve({ done: true }); }
        return Promise.resolve();
      },
    },
    get cancelCalls() { return cancelCalls; },
  };
}

test('split UTF-8 and split SSE lines reassemble, and [DONE] stops without a trail wait', async () => {
  const payload = frame({ choices: [{ delta: { content: '日本語 — 世界 🌍' }, finish_reason: 'stop' }] }) + 'data: [DONE]\n\n';
  const bytes = Buffer.from(payload + frame({ choices: [{ delta: { content: 'ignored after done' } }] }), 'utf8');
  const chunks = [];
  for (let i = 0; i < bytes.length; i += 3) chunks.push(bytes.subarray(i, i + 3));
  const src = controlledReader(chunks);
  const clock = fakeClock();
  const events = [];
  const result = await readCompletionStream({
    reader: src.reader, onEvent: e => events.push(e),
    timer: clock.timer, clearTimer: clock.clearTimer, now: clock.now,
  });
  assert.equal(events.length, 1);
  assert.equal(events[0].choices[0].delta.content, '日本語 — 世界 🌍');
  assert.equal(result.finishReason, 'stop');
  assert.equal(result.doneSignal, true);
  assert.equal(result.trailTimedOut, false);
  assert.equal(src.cancelCalls, 0);
  assert.equal(clock.pending(), 0);
});

test('trailing usage and timings frames after finish_reason arrive before the deadline', async () => {
  const src = controlledReader([delta('答え', 'stop')]);
  const clock = fakeClock();
  const events = [];
  const promise = readCompletionStream({
    reader: src.reader, onEvent: e => events.push(e),
    timer: clock.timer, clearTimer: clock.clearTimer, now: clock.now,
  });
  await tick();
  assert.equal(clock.pending(), 1, 'the trail deadline is armed on the first finish_reason');
  src.push(frame({ usage: { prompt_tokens: 8192, completion_tokens: 2 }, timings: { tok_per_s: 120.5 } }));
  await tick();
  clock.advance(900);
  await tick();
  src.push('data: [DONE]\n\n');
  const result = await promise;
  assert.equal(result.doneSignal, true);
  assert.equal(result.trailTimedOut, false);
  assert.equal(events.length, 2);
  assert.equal(events[1].usage.prompt_tokens, 8192);
  assert.equal(events[1].timings.tok_per_s, 120.5);
  assert.equal(src.cancelCalls, 0);
  assert.equal(clock.pending(), 0);
});

test('an open connection without [DONE] is released at the fixed deadline', async () => {
  const src = controlledReader([delta('途中', 'stop')]);
  const clock = fakeClock();
  const promise = readCompletionStream({
    reader: src.reader, onEvent: () => {},
    timer: clock.timer, clearTimer: clock.clearTimer, now: clock.now,
  });
  await tick();
  assert.equal(clock.pending(), 1);
  clock.advance(TRAIL_WAIT_MS);
  const result = await promise;
  assert.equal(result.trailTimedOut, true);
  assert.equal(result.finishReason, 'stop');
  assert.equal(src.cancelCalls, 1, 'the blocked reader is cancelled so the connection is let go');
  assert.equal(clock.pending(), 0, 'every timer is cleared');
});

test('duplicate finish_reason does not extend the trail deadline', async () => {
  const src = controlledReader([delta('a', 'stop')]);
  const clock = fakeClock();
  const events = [];
  const promise = readCompletionStream({
    reader: src.reader, onEvent: e => events.push(e),
    timer: clock.timer, clearTimer: clock.clearTimer, now: clock.now,
  });
  await tick();
  clock.advance(600);
  src.push(delta('b', 'stop'));
  await tick();
  clock.advance(399);
  await tick();
  assert.equal(events.length, 2);
  assert.equal(clock.pending(), 1, 'still waiting at 999 ms');
  clock.advance(1);
  const result = await promise;
  assert.equal(result.trailTimedOut, true);
  assert.equal(clock.pending(), 0);
});

test('malformed frames are counted and skipped while error frames propagate', async () => {
  const payload = delta('before') + 'data: {"choices":[{"delta":{"content":"trunc\n\n' + delta('after') + 'data: [DONE]\n\n';
  const events = [];
  const result = await readCompletionStream({
    reader: controlledReader([payload]).reader,
    onEvent: e => events.push(e),
  });
  assert.deepEqual(events.map(e => e.choices[0].delta.content), ['before', 'after']);
  assert.equal(result.invalidFrames, 1);
  assert.equal(result.doneSignal, true);

  await assert.rejects(
    () => readCompletionStream({
      reader: controlledReader([frame({ error: { message: 'the engine refused this request' } })]).reader,
      onEvent: () => {},
    }),
    /refused this request/,
  );
});

test('line buffer and abort signal both fail cleanly without leaking timers', async () => {
  const clock = fakeClock();
  await assert.rejects(
    () => readCompletionStream({
      reader: controlledReader(['data: ' + 'x'.repeat(MAX_SSE_LINE_CHARS + 2) + '\n\n']).reader,
      onEvent: () => {},
      timer: clock.timer, clearTimer: clock.clearTimer, now: clock.now,
    }),
    /maximum line buffer/,
  );
  assert.equal(clock.pending(), 0);

  const src = controlledReader([delta('a', 'stop')]);
  const controller = new AbortController();
  const promise = readCompletionStream({
    reader: src.reader, signal: controller.signal, onEvent: () => {},
    timer: clock.timer, clearTimer: clock.clearTimer, now: clock.now,
  });
  await tick();
  controller.abort();
  await assert.rejects(() => promise);
  assert.equal(clock.pending(), 0);
});

test('one abort listener covers the full generation, not every network read',async()=>{
 const count=2048, controller=new AbortController(); let added=0,removed=0;
 const real=controller.signal;
 const signal={get aborted(){return real.aborted;},get reason(){return real.reason;},throwIfAborted(){real.throwIfAborted();},addEventListener(...args){added++;real.addEventListener(...args);},removeEventListener(...args){removed++;real.removeEventListener(...args);}};
 const item=Buffer.from(delta('abc'));let reads=0;
 const reader={read(){return Promise.resolve(reads++<count?{done:false,value:item}:{done:false,value:Buffer.from('data: [DONE]\n\n')});}};
 const r=await readCompletionStream({reader,signal});assert.equal(r.frames,count);assert.equal(added,1);assert.equal(removed,1);
});

test('caller-owned cancellation does not cancel twice on a trail timeout',async()=>{
 const clock=fakeClock(),src=controlledReader([delta('answer','stop')]);
 const p=readCompletionStream({reader:src.reader,cancelOnTermination:false,timer:clock.timer,clearTimer:clock.clearTimer,now:clock.now});
 await tick();clock.advance(TRAIL_WAIT_MS);const result=await p;assert.equal(result.trailTimedOut,true);assert.equal(src.cancelCalls,0);await src.reader.cancel();assert.equal(src.cancelCalls,1);
});

test('abort inside a coalesced frame stops delivery immediately',async()=>{
 const controller=new AbortController(),src=controlledReader([delta('one')+delta('two')+'data: [DONE]\n\n']);const events=[];
 await assert.rejects(readCompletionStream({reader:src.reader,signal:controller.signal,onEvent:e=>{events.push(e);controller.abort();}}));
 assert.equal(events.length,1);assert.equal(src.cancelCalls,1);
});

test('a synchronous reader abort with rejection is observed without an orphaned rejection',async()=>{
 const controller=new AbortController();let cancel=0;
 const reader={read(){controller.abort();return Promise.reject(new Error('reader error after abort'));},cancel(){cancel++;return Promise.resolve();}};
 await assert.rejects(readCompletionStream({reader,signal:controller.signal}));await tick();assert.equal(cancel,1);
});


test('parser-owned failure cancels a still-open engine stream',async()=>{
 const src=controlledReader(['data: {"error":{"message":"failed"}}\n\n']);
 await assert.rejects(readCompletionStream({reader:src.reader}),/failed/);
 assert.equal(src.cancelCalls,1);
 const other=controlledReader([delta('hello')]);
 await assert.rejects(readCompletionStream({reader:other.reader,onEvent(){throw new Error('observer failure');}}),/observer failure/);
 assert.equal(other.cancelCalls,1);
});

test('large highly fragmented SSE lines preserve exact data and CRLF boundaries',async()=>{
 const content='日本語/😀'.repeat(6000);
 const bytes=Buffer.from(delta(content,'stop').replaceAll('\n','\r\n')+'data: [DONE]\r\n\r\n');
 let cursor=0,seen=[];
 const reader={read(){if(cursor>=bytes.length)return {done:true};const start=cursor;cursor+=7;return {done:false,value:bytes.subarray(start,cursor)};}};
 const result=await readCompletionStream({reader,onEvent:e=>seen.push(e)});
 assert.equal(result.doneSignal,true);assert.equal(seen.length,1);assert.equal(seen[0].choices[0].delta.content,content);
});
