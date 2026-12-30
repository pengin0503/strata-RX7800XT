/** Native startup, stream lifecycle and long-answer metrics without a real model or engine. */
import { EventEmitter } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { after, test } from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { sumEngineRequests, turnEngineSpeed } from '../server/agent/engine-speed.mjs';
import { attachStreamLines } from '../server/native-control-spawn.mjs';
import { createAutoTune } from '../server/native-autotune.mjs';

const home = mkdtempSync(join(tmpdir(), 'strata-swift-host-'));
after(() => rmSync(home, { recursive: true, force: true }));
process.env.STRATA_HOME = home;
process.env.STRATA_MODELS_DIR = join(home, 'models');
process.env.STRATA_FORCE_DEMO = '0';
process.env.STRATA_REAL_ENGINE = '1';
process.env.STRATA_SERVER_URL = 'http://127.0.0.1:8095';
const { detectBackend, proxyCompletion, streamChat } = await import('../server/inference.mjs');

async function moduleAt(path) {
  const result = await build({
    entryPoints: [fileURLToPath(new URL(path, import.meta.url))],
    bundle: true, write: false, platform: 'node', format: 'esm',
  });
  return import('data:text/javascript;base64,' + Buffer.from(result.outputFiles[0].text).toString('base64'));
}
const { streamPost } = await moduleAt('../src/lib/client.ts');
const { chatMetrics, sessionContextUsed } = await moduleAt('../src/lib/chat-metrics.ts');

const probe = url => Response.json(url.endsWith('/status')
  ? { service: 'strata', loaded: true, model: 'Swift' }
  : { data: [{ id: 'Swift' }] });

test('parallel startup requests share only the in-flight worker probe', async t => {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async url => { calls.push(url); return probe(url); });
  const backends = await Promise.all(Array.from({ length: 8 }, () => detectBackend()));
  assert.ok(backends.every(b => b.kind === 'strata' && b.models[0] === 'Swift'));
  assert.equal(calls.length, 2);
  await detectBackend();
  assert.equal(calls.length, 4, 'the next poll still observes model changes');
});

test('after a worker goes away the old loaded model is not reported for another 20 seconds', async t => {
  let running = true;
  t.mock.method(globalThis, 'fetch', async url => running ? probe(url) : new Response(null, { status: 503 }));
  assert.equal((await detectBackend()).loaded, true);
  running = false;
  assert.equal((await detectBackend()).kind, 'unavailable');
});

test('the startup deadline includes reading a stalled JSON body, not just receiving its headers', async t => {
  let aborted = false;
  t.mock.method(globalThis, 'fetch', async (url, { signal }) => {
    if (!url.endsWith('/status')) return new Response(null, { status: 503 });
    return { ok: true, json: () => new Promise(resolve => {
      const fallback = setTimeout(() => resolve(null), 1800);
      signal.addEventListener('abort', () => { aborted = true; clearTimeout(fallback); resolve(null); }, { once: true });
    }) };
  });
  assert.equal((await detectBackend({ force: true })).kind, 'unavailable');
  assert.equal(aborted, true);
});

const sse = delta => 'data: ' + JSON.stringify({ choices: [{ delta }] }) + '\n';
const complete = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';
const streamOptions = { message: 'x', baseUrl: 'http://127.0.0.1:8095/v1' };

test('SSE [DONE] stops parsing the current packet and cancels a still-open body', async t => {
  let cancelled = false;
  const stream = new ReadableStream({
    start(c) {
      c.enqueue(Buffer.from(sse({ content: '回答' }) + 'data: [DONE]\r\n' + 'data: {"error":"after done"}\n'));
    },
    cancel() { cancelled = true; },
  });
  t.mock.method(globalThis, 'fetch', async () => new Response(stream));
  const frames = [];
  await proxyCompletion({ ...streamOptions, onFrame: f => frames.push(f.type) });
  assert.deepEqual(frames, ['start', 'delta', 'done']);
  assert.equal(cancelled, true);
});

test('SSE size guard applies per line even with a large batch of complete lines', async t => {
  const frames = [];
  const batch = (':' + ' '.repeat(1022) + '\n').repeat(4096) + sse({ content: 'last' }) + 'data: [DONE]\n';
  t.mock.method(globalThis, 'fetch', async () => new Response(batch));
  await proxyCompletion({ ...streamOptions, onFrame: f => frames.push(f) });
  assert.equal(frames.find(f => f.type === 'delta').text, 'last');
});

test('SSE still rejects a single oversized line with or without a delimiter', async t => {
  let suffix;
  t.mock.method(globalThis, 'fetch', async () => new Response('x'.repeat(4 * 1024 * 1024 + 1) + suffix));
  for (suffix of ['', '\n']) await assert.rejects(proxyCompletion(streamOptions), /invalid stream event/);
});

test('abort during a reasoning delta suppresses content in the same frame', async t => {
  const controller = new AbortController();
  const frames = [];
  t.mock.method(globalThis, 'fetch', async () => new Response(sse({ reasoning_content: 'a', content: 'late' })));
  await assert.rejects(proxyCompletion({ ...streamOptions, signal: controller.signal, onFrame: f => {
    frames.push(f.type);
    if (f.type === 'reasoning') controller.abort();
  } }), { name: 'AbortError' });
  assert.deepEqual(frames, ['start', 'reasoning']);
});

test('a failed start callback releases the engine stream', async t => {
  let cancelled = false;
  t.mock.method(globalThis, 'fetch', async () => new Response(new ReadableStream({ cancel() { cancelled = true; } })));
  await assert.rejects(proxyCompletion({ ...streamOptions, onFrame() { throw new Error('closed'); } }), /closed/);
  assert.equal(cancelled, true);
});

test('renderer abort discards the rest of the packet as well as future packets', async t => {
  const controller = new AbortController();
  const frames = [];
  t.mock.method(globalThis, 'fetch', async () => new Response('{"n":1}\n{"n":2}\n{"n":3}'));
  await streamPost('/test', {}, f => { frames.push(f.n); controller.abort(); }, controller.signal);
  assert.deepEqual(frames, [1]);
});

test('native logs preserve UTF-8 codepoints split at every byte and flush the tail once', () => {
  const stream = new EventEmitter(), lines = [];
  attachStreamLines(stream, part => lines.push(...part));
  for (const b of Buffer.from('起動\r\nSwift💬')) stream.emit('data', Buffer.from([b]));
  stream.emit('end');
  stream.emit('close');
  assert.deepEqual(lines, ['起動', 'Swift💬']);
});

test('a large log burst keeps complete records and bounds a runaway tail', () => {
  const stream = new EventEmitter(), lines = [];
  attachStreamLines(stream, part => lines.push(...part));
  stream.emit('data', 'ready\n' + 'a'.repeat(70000) + '\n' + 'b'.repeat(70000));
  stream.emit('end');
  assert.deepEqual(lines.map(s => s.length), [5, 65536, 65536]);
});

function fakeTune(text, exit = 0) {
  return createAutoTune({ launcher: () => ({ command: 'strata' }), workDir: home, spawnProcess() {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    queueMicrotask(() => {
      for (const byte of Buffer.from(text)) child.stdout.emit('data', Buffer.from([byte]));
      child.emit('close', exit);
    });
    return child;
  } });
}

test('saved Swift preset names survive byte boundaries', async () => {
  const result = await fakeTune('{"ok":true,"name":"長文"}').list();
  assert.equal(result.name, '長文');
});

test('a preset command with no JSON, a reported error or an interrupted exit cannot look successful', async () => {
  await assert.rejects(fakeTune('not JSON').list(), /could not be read/);
  await assert.rejects(fakeTune('{"ok":false,"error":{"message":"not active"}}', 1).list(), /not active/);
  await assert.rejects(fakeTune('{"ok":true}', null).list(), /could not be read/);
});

test('no model request means no attribution to a concurrent chat and no metrics fetch', async () => {
  const requests = [{ time: 1, engine_generated: 32, decode_ms: 100 }];
  let fetched = 0;
  for (const attempts of [0, -1, NaN, 0.2]) {
    assert.equal(sumEngineRequests(requests, { since: 0, attempts }), null);
    assert.equal(await turnEngineSpeed({ baseUrl: streamOptions.baseUrl, since: 0, attempts,
      fetcher: () => { fetched++; return Response.json({ requests }); } }), null);
  }
  assert.equal(fetched, 0);
});

test('chat metrics handle epoch start, live usage, skipped assistant rows and tool timings', () => {
  const m = chatMetrics({ id: 's', messages: [
    { role: 'user', tools: [{}] },
    { role: 'assistant', timeSkipId: 'demo', durationMs: 800, usageSource: 'demo' },
    { role: 'assistant', inputTokens: 11, tokens: 6, durationMs: 100, ttftMs: 0, tools: [{ durationMs: 7 }] },
    { role: 'assistant', inputTokens: 20, tokens: 8, streaming: true, at: new Date(0).toISOString(),
      reasoningStartedAt: 800, contextUsed: 27, ttftMs: 40, usageSource: 'estimated' },
  ] }, null, 65536, 1000);
  assert.equal(m.llmMs, 1100);
  assert.equal(m.thinkMs, 200);
  assert.equal(m.writeMs, 900);
  assert.equal(m.ttft, 20);
  assert.equal(m.toolMs, 7);
  assert.equal(m.total, 45);
  assert.equal(m.steps, 2);
  assert.equal(m.turns, 1);
  assert.equal(m.used, 27);
  assert.equal(m.example, false);
  assert.equal(m.estimated, true);
});

const { lastReasoningLine } = await moduleAt('../src/lib/reasoning.ts');
const native = await moduleAt('../src/lib/native.ts');

test('the context ring and tuner use current resident tokens, not billed input summed across turns', () => {
  const s = { tokensIn: 80000, tokensOut: 4000, messages: [
    { role: 'assistant', inputTokens: 6000, tokens: 2000, contextUsed: 7400 },
    { role: 'assistant', timeSkipId: 'skip', inputTokens: 90000 },
    { role: 'user' },
  ] };
  assert.equal(sessionContextUsed(s), 7400);
  s.messages.push({ role: 'assistant', inputTokens: 7500, tokens: 100 });
  assert.equal(sessionContextUsed(s), 7600);
  s.messages.push({ role: 'assistant', streaming: true, contextUsed: 7711 });
  assert.equal(sessionContextUsed(s), 7711);
  assert.equal(sessionContextUsed({ ...s, messages: [] }), 84000);
  assert.equal(sessionContextUsed(undefined), 0);
});

test('the reasoning preview skips empty suffixes, strips markup and does not split surrogate pairs', () => {
  const history = 'Step 1.\n'.repeat(5000);
  assert.equal(lastReasoningLine(history + '> **長文**\r\n\n*__*\r\n'), '長文');
  assert.equal(lastReasoningLine('1. First.Next line\n###\n'), 'First. Next line');
  assert.equal(lastReasoningLine('ab💬cd', 4), 'ab…');
  assert.equal(lastReasoningLine('abc', 0), '');
});

function delayedReads(t) {
  const replies = [];
  t.mock.method(globalThis, 'fetch', () => new Promise(resolve => {
    replies.push(summary => resolve(Response.json({ available: true, instances: [], jobs: [], summary })));
  }));
  return replies;
}

test('a late poll does not overwrite a newer pushed model snapshot', async t => {
  const replies = delayedReads(t);
  const poll = native.refreshNative();
  native.applyNativeEvent({ available: true, instances: [], jobs: [], summary: 'Swift ready' });
  replies[0]('loading Swift');
  await poll;
  assert.equal(native.nativeState().summary, 'Swift ready');
});

test('all callers of a queued forced refresh wait for the same fresh result', async t => {
  const replies = delayedReads(t);
  const first = native.refreshNative(true);
  const second = native.refreshNative(true);
  const third = native.refreshNative(true);
  const queuedTogether = second === third;
  replies[0]('first');
  await first;
  assert.equal(replies.length, 2);
  replies[1]('next');
  await Promise.all([second, third]);
  assert.equal(native.nativeState().summary, 'next');
  assert.equal(queuedTogether, true);
});

test('a slower first poll cannot rewind a newer completed model refresh', async t => {
  const replies = delayedReads(t);
  const earlier = native.refreshNative();
  const later = native.refreshNative(true);
  replies[1]('ready');
  await later;
  replies[0]('loading');
  await earlier;
  assert.equal(native.nativeState().summary, 'ready');
});

test('tune auto preserves an inconclusive exit 6, but not an interrupted or failed benchmark', async () => {
  const run = (result, code) => fakeTune(JSON.stringify({ ok: true, result }), code)
    .start({ id: 'tune1', state: 'running' }, 'auto', { configPath: 'swift.json' });
  const busy = await run({ code: 'busy_pc', outcome: 'inconclusive' }, 6);
  assert.equal(busy.outcome, 'inconclusive');
  assert.match(busy.summary, /nothing was changed/i);
  await assert.rejects(run({ outcome: 'improved', gain_pct: 9 }, null), /stopped/);
  await assert.rejects(run({ code: 'failed', outcome: 'base_failed', message: 'No baseline' }, 6), /No baseline/);
});

test('a remembered native model uses its exact id even when labels collide', () => {
  const saved = { path: 'swift-q4', name: 'Qwen', format: 'native' };
  const index = {
    available: true,
    instances: [
      { id: 'mix1', model: 'mix-s', label: 'Qwen', status: 'ready' },
      { id: 'swift1', model: 'swift-q4', label: 'Qwen', status: 'ready' },
    ],
    installed: { models: [{ model: 'mix-s', model_name: 'Qwen', ready: true }] },
  };
  assert.deepEqual(native.rememberedTarget(saved, index, []), { instance: 'swift1' });
  index.instances.pop();
  assert.deepEqual(native.rememberedTarget(saved, index, []), { native: 'swift-q4' });
  const files = [{ id: 'mix-s', name: 'Qwen' }, { id: 'swift-q4', name: 'Qwen' }];
  assert.deepEqual(native.rememberedTarget({ ...saved, format: 'Q4' }, index, files), { variant: 'swift-q4' });
  assert.equal(native.rememberedTarget({ ...saved, format: 'auto', path: 'unknown' }, null, files), null);
});

test('native desktop temperature, including greedy zero, beats proxy defaults but not an explicit request', async t => {
  const sent = [];
  t.mock.method(globalThis, 'fetch', async (_, init) => {
    sent.push(JSON.parse(init.body));
    return new Response(complete);
  });
  for (const [hint, value] of [[0.12, 0.12], [0, 0], [10, 2], [-2, 0], [null, 0.6], ['0', 0.6]]) {
    await proxyCompletion({ ...streamOptions, extra: { rx7800xtAutoTune: { temperature: hint } } });
    assert.equal(sent.at(-1).temperature, value);
  }
  await proxyCompletion({ ...streamOptions, extra: { rx7800xtAutoTune: { temperature: 0.2 }, temperature: 0.94 } });
  assert.equal(sent.at(-1).temperature, 0.94);
});

test('native turn can explicitly opt out of a configured reasoning cap; missing and off stay distinct', async t => {
  const { createTurnSubsystem } = await import('../server/index-turns.mjs');
  const sent = [];
  t.mock.method(globalThis, 'fetch', async (_, init) => {
    sent.push(JSON.parse(init.body));
    return new Response(complete);
  });
  const { runTurn } = createTurnSubsystem({
    HERE: join(import.meta.dirname, '..', 'server'), WORKSPACE: home, store: { DATA_DIR: home, get: () => ({}) },
    native: { hasLive: () => true, resolveInstance: () => ({ id: 's', apiModelId: 'qwen4-swift-iq3-xxs', port: 8080 }) },
    serving: { open: () => ({ id: 'e' }), finish() {}, mark() {} },
    state: { skillState: [] }, userRules: { promptBlock: () => '' },
  });
  for (const [thinking, thinkingBudget, expected] of [
    ['Medium', 0, 0], ['High', 768, 768], ['Max', 8192, 8192], ['Off', 768, undefined],
    ['Medium', undefined, undefined], ['Medium', -1, undefined],
  ]) {
    const result = await runTurn({ message: 'hi', nativeModelId: 's', thinking, thinkingBudget,
      rx7800xtAutoTune: { temperature: 0.12 }, onFrame() {} });
    assert.equal(result.error, undefined);
    assert.equal(sent.at(-1).reasoning_budget_tokens, expected);
    assert.equal(sent.at(-1).temperature, 0.12);
  }
});

test('an externally launched Strata keeps native request controls, including no-cap and greedy zero', async t => {
  const sent = [];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    if (!url.endsWith('/chat/completions')) return probe(url);
    sent.push(JSON.parse(init.body));
    return new Response(complete);
  });
  for (const [thinking, thinkingBudget, effort, budget] of [
    ['Max', 0, 'high', 0], ['Off', 100, 'none', undefined], ['Medium', 8192, 'medium', 8192],
  ]) {
    await streamChat({ message: 'hi', thinking, thinkingBudget, rx7800xtAutoTune: { temperature: 0 } });
    assert.equal(sent.at(-1).model, 'Swift');
    assert.equal(sent.at(-1).temperature, 0);
    assert.equal(sent.at(-1).reasoning_budget_tokens, budget);
    assert.equal(sent.at(-1).reasoning_effort, effort);
  }
});
