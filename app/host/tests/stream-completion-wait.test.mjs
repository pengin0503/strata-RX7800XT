import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { within } from './helpers/within.mjs';

const home = await mkdtemp(join(tmpdir(), 'strata-completion-wait-'));
process.env.STRATA_HOME = home;
process.env.STRATA_MODELS_DIR = join(home, 'models');
const { proxyCompletion } = await import('../server/inference.mjs');
test.after(() => rm(home, { recursive: true, force: true }));

const enc = new TextEncoder();
const packet = (object) => 'data: ' + JSON.stringify(object) + '\n\n';
const line = (text) => packet({ choices: [{ delta: { content: text } }] });
const end = (reason) => packet({ choices: [{ delta: {}, finish_reason: reason }] });
const done = 'data: [DONE]\n\n';

function liveBody() {
  const timers = [];
  let controller;
  let closed = false;
  const stream = new ReadableStream({
    start(c) { controller = c; },
    cancel() { closed = true; for (const t of timers) clearTimeout(t); },
  });
  return {
    stream,
    enqueue(text) { try { controller.enqueue(enc.encode(text)); } catch { /* closed */ } },
    later(ms, text) {
      timers.push(setTimeout(() => {
        try { controller.enqueue(enc.encode(text)); } catch { /* closed */ }
      }, ms));
    },
    get closed() { return closed; },
    dispose() { for (const t of timers) clearTimeout(t); },
  };
}

test('duplicate finish reasons never extend the bounded wait after the first stop', { timeout: 3500 }, async t => {
  const body = liveBody();
  t.after(() => body.dispose());
  t.mock.method(globalThis, 'fetch', async () => new Response(body.stream, { status: 200 }));
  body.enqueue(line('answer') + end('stop'));
  body.later(550, end('stop'));
  body.later(1050, end('stop'));
  body.later(1500, end('stop'));
  const frames = [];
  const started = Date.now();
  const result = await within(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) }), 2500, 'tail bound');
  const elapsed = Date.now() - started;
  assert.equal(result.finishReason, 'stop');
  assert.ok(elapsed >= 800 && elapsed < 1600, `stopped around the 1 s tail bound, not after duplicate reasons (${elapsed} ms)`);
  assert.equal(body.closed, true);
  assert.equal(frames.filter((f) => f.type === 'done').length, 1);
});

test('usage and timings trailers after finish_reason are read and [DONE] ends at once', { timeout: 2000 }, async t => {
  const body = liveBody();
  t.after(() => body.dispose());
  t.mock.method(globalThis, 'fetch', async () => new Response(body.stream, { status: 200 }));
  body.enqueue(line('answer') + end('stop') + packet({
    choices: [],
    usage: { prompt_tokens: 10, completion_tokens: 4, prompt_tokens_details: { cached_tokens: 6 } },
    timings: { predicted_per_second: 50, prompt_per_second: 800 },
  }) + done);
  const frames = [];
  const started = Date.now();
  const result = await within(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) }), 1200, 'usage trailer');
  assert.ok(Date.now() - started < 600, 'an immediate [DONE] must not wait for the tail bound');
  assert.equal(result.tokensIn, 10);
  assert.equal(result.tokensOut, 4);
  assert.equal(result.cachedTokens, 6);
  assert.equal(result.tps, 50);
  assert.equal(result.tpsEstimated, false);
  const doneFrame = frames.find((f) => f.type === 'done');
  assert.equal(doneFrame.source, 'engine');
  assert.equal(body.closed, true);
});

test('a missing timing trailer marks the derived speed as estimated and never as engine-measured', { timeout: 2000 }, async t => {
  const body = liveBody();
  t.after(() => body.dispose());
  t.mock.method(globalThis, 'fetch', async () => new Response(body.stream, { status: 200 }));
  body.enqueue(line('answer'));
  body.later(50, end('stop') + packet({ usage: { prompt_tokens: 2, completion_tokens: 5 } }) + done);
  const frames = [];
  const result = await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) });
  assert.ok(result.tps > 0 && result.tpsEstimated === true, `derived tps ${result.tps}`);
  const doneFrame = frames.find((f) => f.type === 'done');
  assert.equal(doneFrame.source, 'stream');
  assert.equal(doneFrame.tpsEstimated, true);
});

test('aborting during the tail wait rejects with AbortError and clears the stream', { timeout: 2500 }, async t => {
  const body = liveBody();
  t.after(() => body.dispose());
  t.mock.method(globalThis, 'fetch', async () => new Response(body.stream, { status: 200 }));
  body.enqueue(line('answer') + end('stop'));
  const controller = new AbortController();
  const frames = [];
  const started = Date.now();
  setTimeout(() => controller.abort(), 100);
  await assert.rejects(within(proxyCompletion({
    baseUrl: 'http://fixture', message: 'x', signal: controller.signal, onFrame: (f) => frames.push(f),
  }), 1600, 'abort during tail'), (err) => err.name === 'AbortError');
  assert.ok(Date.now() - started < 800, 'the user cancel wins over the tail wait');
  assert.equal(body.closed, true);
  assert(!frames.some((f) => f.type === 'done'));
});

test('abort during a reasoning delta suppresses content in the same frame', async t => {
  const controller = new AbortController();
  const frames = [];
  t.mock.method(globalThis, 'fetch', async () => new Response(line('<think>a') + packet({
    choices: [{ delta: { reasoning_content: 'a', content: 'late' } }],
  }) + done));
  await assert.rejects(proxyCompletion({
    baseUrl: 'http://fixture', message: 'x', signal: controller.signal, onFrame: (f) => {
      frames.push(f.type);
      if (f.type === 'reasoning') controller.abort();
    },
  }), (err) => err.name === 'AbortError');
  assert.deepEqual(frames, ['start', 'reasoning']);
});

test('a malformed reply rejects that turn but the same conversation can be sent again', async t => {
  let calls = 0;
  t.mock.method(globalThis, 'fetch', async () => {
    calls++;
    return new Response(calls === 1
      ? line('before') + 'data: {"choices":[{"delta":{"content":"trunc\n\n' + done
      : line('recovered') + end('stop') + done);
  });
  const first = [];
  await assert.rejects(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => first.push(f) }), /Partial output is preserved/);
  assert(!first.some((f) => f.type === 'done'));
  const second = [];
  const result = await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => second.push(f) });
  assert.equal(result.finishReason, 'stop');
  assert.equal(second.filter((f) => f.type === 'delta').map((f) => f.text).join(''), 'recovered');
});

test('structured reasoning is preferred and think tags inside real answer text stay literal', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response(
    packet({ choices: [{ delta: { reasoning_content: 'plan' } }] }) +
    line('<think>literal code sample</think>') +
    end('stop') + done,
  ));
  const frames = [];
  await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) });
  assert.equal(frames.filter((f) => f.type === 'reasoning').map((f) => f.text).join(''), 'plan');
  assert.equal(frames.filter((f) => f.type === 'delta').map((f) => f.text).join(''), '<think>literal code sample</think>');
});

test('stream event and unfinished buffer limits are both four MiB', async t => {
  let payload;
  t.mock.method(globalThis, 'fetch', async () => new Response(payload));
  const huge = 'x'.repeat(4 * 1024 * 1024 + 1);
  for (payload of [`data: ${huge}\n\n`, huge]) {
    const frames = [];
    await assert.rejects(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) }), /invalid stream event|Partial output is preserved/);
    assert(!frames.some((f) => f.type === 'done'));
  }
});
