/**
 * Stream framing: partial UTF-8 and split SSE lines must not corrupt output (X01/X02).
 *
 * The fixtures split at the **byte** level and mock fetch with in-memory streams, so no
 * network port is opened. An unconfirmed stream must preserve its partial text without
 * emitting `done`; malformed data, invalid UTF-8 and a missing final answer never count
 * as success.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** An SSE data line carrying one delta. */
function line(text) {
  return `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`;
}

/** Split a UTF-8 string into byte chunks of `n` bytes, so multi-byte characters straddle them. */
function byteChunks(text, n) {
  const bytes = Buffer.from(text, 'utf8');
  const out = [];
  for (let i = 0; i < bytes.length; i += n) out.push(bytes.subarray(i, i + n));
  return out;
}

function bodyFrom(chunks, cancel = () => {}) {
  return new Response(new ReadableStream({
    start(c) { for (const chunk of chunks) c.enqueue(chunk); },
    cancel,
  }), { status: 200, headers: { 'content-type': 'text/event-stream' } });
}

async function loadCompletion() {
  const home = await mkdtemp(join(tmpdir(), 'strata-framing-'));
  process.env.STRATA_HOME = home;
  process.env.STRATA_MODELS_DIR = join(home, 'models');
  const { proxyCompletion } = await import('../server/inference.mjs');
  return { proxyCompletion, home };
}

test('a multi-byte character split across reads survives intact', async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  const wanted = 'héllo — 世界 🌍 日本語 ✅';
  const payload = line(wanted) + 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n' + 'data: [DONE]\n\n';
  t.mock.method(globalThis, 'fetch', async () => bodyFrom(byteChunks(payload, 3)));
  const frames = [];
  const result = await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) });
  const text = frames.filter((f) => f.type === 'delta').map((f) => f.text).join('');
  assert.equal(text, wanted, 'the streamed text must be byte-identical to what was sent');
  assert.ok(!text.includes('\uFFFD'), 'no replacement character may appear');
  assert.equal(result.finishReason, 'stop');
  assert.equal(frames.filter((f) => f.type === 'done').length, 1);
});

test('an SSE line split across reads is reassembled, not dropped', async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  const body = line('alpha') + line('beta') + 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n' + 'data: [DONE]\n\n';
  t.mock.method(globalThis, 'fetch', async () => bodyFrom(byteChunks(body, 7)));
  const frames = [];
  await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) });
  const text = frames.filter((f) => f.type === 'delta').map((f) => f.text).join('');
  assert.equal(text, 'alphabeta', 'both deltas must survive the split');
});

test('an unconfirmed stream keeps the last delta without claiming success', async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  t.mock.method(globalThis, 'fetch', async () => new Response(`data: ${JSON.stringify({ choices: [{ delta: { content: 'tail' } }] })}`));
  const frames = [];
  await assert.rejects(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) }), /Partial output is preserved/);
  assert(!frames.some((f) => f.type === 'done'));
  const text = frames.filter((f) => f.type === 'delta').map((f) => f.text).join('');
  assert.equal(text, 'tail');
});

test('malformed data cannot turn a partial answer into a success', async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  const payload = line('before') + 'data: {"choices":[{"delta":{"content":"trunc\n\n' + line('after') + 'data: [DONE]\n\n';
  t.mock.method(globalThis, 'fetch', async () => new Response(payload));
  const frames = [];
  await assert.rejects(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) }), /Partial output is preserved/);
  assert(!frames.some((f) => f.type === 'done'));
  const text = frames.filter((f) => f.type === 'delta').map((f) => f.text).join('');
  assert.equal(text, 'before', 'the last contiguous prefix survives');
});

test('invalid UTF-8 is rejected instead of becoming replacement characters', async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  const valid = Buffer.from(line('ok') + 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n', 'utf8');
  t.mock.method(globalThis, 'fetch', async () => bodyFrom([valid, new Uint8Array([0xff, 0xfe, 0x0a])]));
  const frames = [];
  await assert.rejects(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) }), /Partial output is preserved/);
  assert(!frames.some((f) => f.type === 'done'));
  assert.equal(frames.filter((f) => f.type === 'delta').map((f) => f.text).join(''), 'ok');
});

test('an error frame is surfaced rather than silently ending the turn', async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  t.mock.method(globalThis, 'fetch', async () => new Response(`data: ${JSON.stringify({ error: { message: 'the engine refused this request' } })}\n\n`));
  await assert.rejects(
    () => proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: () => {} }),
    /refused this request/,
    'an error frame must reach the caller with the provider\'s own words',
  );
});

test('only an actual result and a successful terminal event complete a local reply', async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  let payload;
  t.mock.method(globalThis, 'fetch', async () => new Response(payload));
  const packet = (object) => 'data: ' + JSON.stringify(object) + '\n\n';
  const end = (reason) => packet({ choices: [{ finish_reason: reason }] });
  const done = 'data: [DONE]\n\n';
  const reasoning = packet({ choices: [{ delta: { reasoning_content: 'plan' } }] });
  const tool = (ok) => packet({ strata_mcp: { id: 'tool', event: 'result', ok } });
  for (payload of [
    done, reasoning + done, reasoning + end('stop'), line('  ') + done, tool(false) + done,
    line('cancelled') + end('cancelled') + done,
    line('<think>unclosed') + done,
    line('x') + packet({ choices: [{ delta: { content: 3 } }] }) + done,
  ]) {
    const frames = [];
    await assert.rejects(proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) }));
    assert(!frames.some((f) => f.type === 'done'), payload);
  }
  payload = tool(true) + done;
  const result = await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame() {} });
  assert.equal(result.finishReason, 'stop');
  // Cut at the limit: the words stay, and the reply says that it was cut.
  payload = line('const x = ') + end('length') + done;
  const cutFrames = [];
  const cut = await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => cutFrames.push(f) });
  assert.equal(cut.finishReason, 'length');
  assert.equal(cutFrames.filter((f) => f.type === 'delta').map((f) => f.text).join(''), 'const x = ');
});

test('split inline thought, literal code, usage trailer and open socket', { timeout: 3000 }, async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  const code = '\n```html\n<think>🎮</think>\n```';
  const data = line('<thi') + line('nk>plan</th') + line('ink>' + code) +
    'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: {"usage":{"prompt_tokens":4,"completion_tokens":9}}\n\ndata: [DONE]\n\n';
  let closed = false;
  t.mock.method(globalThis, 'fetch', async () => bodyFrom(byteChunks(data, 1), () => { closed = true; }));
  const frames = [];
  await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame: (f) => frames.push(f) });
  assert(closed);
  const text = (type) => frames.filter((f) => f.type === type).map((f) => f.text).join('');
  assert.equal(text('reasoning'), 'plan');
  assert.equal(text('delta'), code);
  assert.equal(frames.at(-1).type, 'done');
  assert.equal(frames.at(-1).tokensOut, 9);
});

test('a provider ending on finish_reason alone cannot hold a completed turn open', { timeout: 3500 }, async t => {
  const { proxyCompletion, home } = await loadCompletion();
  t.after(() => rm(home, { recursive: true, force: true }));
  let closed = false;
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({
    start(c) { c.enqueue(Buffer.from(line('answer') + 'data: {"choices":[{"finish_reason":"stop"}]}\n\n')); },
    cancel() { closed = true; },
  })));
  const result = await proxyCompletion({ baseUrl: 'http://fixture', message: 'x', onFrame() {} });
  assert.equal(result.finishReason, 'stop');
  assert(closed);
});
