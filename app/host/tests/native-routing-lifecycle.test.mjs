import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import test from 'node:test';
import { createHealthController } from '../server/native-control-health.mjs';
import { nativeGateway } from '../server/native-gateway.mjs';

function ready(id, aliases = []) {
  return { id, apiModelId: id, aliases, status: 'ready', port: 8080 };
}

function gateway(instances, model, source) {
  const control = createHealthController({ instances: new Map(instances.map(i => [i.id, i])) });
  const record = { calls: [], finishes: [], data: '' };
  const res = Object.assign(new EventEmitter(), {
    writeHead(status) { record.status = status; this.headersSent = true; },
    write(bytes) { record.data += Buffer.from(bytes).toString(); return true; },
    end(value) { this.writableEnded = true; if (value) record.data += value; },
  });
  const serving = {
    open: () => ({ id: 'one' }),
    mark: (_, fields) => Object.assign(record, fields),
    finish: (_, fields) => record.finishes.push(fields),
  };
  const done = nativeGateway({
    req: { headers: {} }, res, path: '/v1/chat/completions', body: { model, stream: !!source },
    control, serving,
    fetcher: async (_, opts) => {
      record.calls.push(JSON.parse(opts.body).model);
      return source ? new Response(source) : Response.json({});
    },
  });
  return { record, res, done };
}

test('Qwen4/Swift IDs are not vendor placeholders, even with only one engine', async () => {
  for (const id of ['qwen4-35b-a3b-gsq-rco-iq3_xxs', 'Swift-IQ3_XXS', 'qwen4-swift-iq3-xxs']) {
    const { record, done } = gateway([ready('iq3_xxs')], id);
    await done;
    assert.equal(record.status, 404, id);
    assert.equal(JSON.parse(record.data).error.code, 'model_not_found');
    assert.deepEqual(record.calls, []);
  }
  const exact = gateway([ready('qwen4-swift-iq3-xxs')], 'QWEN4-SWIFT-IQ3-XXS');
  await exact.done;
  assert.deepEqual(exact.record.calls, ['qwen4-swift-iq3-xxs']);
});

test('ambiguous shared aliases never win by iteration order or normalization', async () => {
  const replicas = [ready('a', ['iq3_xxs']), ready('b', ['iq3_xxs'])];
  for (const id of ['iq3_xxs', 'IQ3_XXS', 'Qwen3.8-Flash-Next-IQ3_XXS']) {
    const { record, done } = gateway(replicas, id);
    await done;
    assert.equal(record.status, 400, id);
    assert.match(JSON.parse(record.data).error.message, /exact model ID/);
    assert.deepEqual(record.calls, []);
  }
  const exact = gateway(replicas, 'b');
  await exact.done;
  assert.deepEqual(exact.record.calls, ['b']);
});

test('a completed SSE event frees a non-closing upstream without losing its terminator or usage', async () => {
  let cancelled = false;
  const pieces = ['data: {"usage":{"prompt_tokens":8,"completion_tokens":3}}\n\ndata: [DO', 'NE]\r\n', '\r\n'];
  const source = new ReadableStream({
    start(c) { for (const piece of pieces) c.enqueue(Buffer.from(piece)); },
    cancel() { cancelled = true; },
  });
  const { record, res, done } = gateway([ready('x')], 'x', source);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(record.data, pieces.join(''));
  assert.equal(cancelled, true);
  await done;
  assert.equal(record.tokensIn, 8);
  assert.equal(record.tokensOut, 3);
  assert.equal(record.finishes.length, 1);
  assert.equal(record.finishes[0].error, undefined);
  assert.equal(res.listenerCount('close'), 0);
});

test('closing during backpressure just after DONE releases the reader and still counts as done', async () => {
  let cancelled = false;
  const source = new ReadableStream({
    start(c) { c.enqueue(Buffer.from('data: [DONE]\n\n')); },
    cancel() { cancelled = true; },
  });
  const { record, res, done } = gateway([ready('x')], 'x', source);
  res.write = () => false;
  await new Promise(resolve => setImmediate(resolve));
  res.destroyed = true;
  res.emit('close');
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(cancelled, true);
  await done;
  assert.equal(record.finishes.length, 1);
  assert.equal(record.finishes[0].error, undefined);
  assert.equal(res.listenerCount('drain'), 0);
});

test('metrics timeout includes body read and the next poll can recover', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let stalled, attempts = 0;
  const item = ready('x');
  const control = createHealthController({
    instances: new Map([[item.id, item]]), isClosing: () => false, onPower() {}, emit() {},
    fetcher: async (url, { signal }) => {
      if (url.endsWith('/mcp') || ++attempts > 1) return Response.json({});
      return { ok: true, text: () => new Promise((_, reject) => {
        stalled = signal;
        signal.addEventListener('abort', () => reject(signal.reason), { once: true });
      }) };
    },
  });
  const first = control.poll();
  await new Promise(resolve => setImmediate(resolve));
  t.mock.timers.tick(1500);
  assert.equal(stalled.aborted, true);
  await first;
  assert.equal(item.phase, 'unavailable');
  await control.poll();
  assert.equal(attempts, 2);
  assert.equal(item.phase, 'idle');
});

test('a supplied model must be a nonempty ID, not a value coerced to the only engine', async () => {
  for (const id of [true, false, 0, 1, {}, ['iq3_xxs'], '', '  ']) {
    const { record, done } = gateway([ready('iq3_xxs')], id);
    await done;
    assert.equal(record.status, 400, JSON.stringify(id));
    assert.equal(JSON.parse(record.data).error.param, 'model');
    assert.deepEqual(record.calls, []);
  }
  for (const id of [undefined, null, 'gpt-4o']) {
    const { record, done } = gateway([ready('iq3_xxs')], id);
    await done;
    assert.deepEqual(record.calls, ['iq3_xxs']);
  }
});

test('equal quant suffixes never make explicitly different model families identical', async () => {
  const { record, done } = gateway([ready('qwen3.6-35b-a3b-q8_0')], 'ornith-1.5-35b-a3b-q8_0');
  await done;
  assert.equal(record.status, 404);
  assert.deepEqual(record.calls, []);
});

test('legacy Flash-Next and Swift 1.5 names cannot supply other families', async () => {
  for (const [loaded, asked] of [
    [ready('swift-iq3_s'), 'qwen4-35b-a3b-iq3_s'],
    [ready('iq2_xs'), 'deepseek41-iq2_xs'],
    [ready('iq2_xs'), 'nemochonk-iq2_xs'],
    [ready('iq2_xs'), 'ling-3.2-air-iq2_xs'],
  ]) {
    const { record, done } = gateway([loaded], asked);
    await done;
    assert.equal(record.status, 404, asked);
    assert.deepEqual(record.calls, []);
  }
  const legacy = gateway([ready('swift-iq3_s')], 'qwen3.8-flash-next-swift-iq3_s');
  await legacy.done;
  assert.deepEqual(legacy.record.calls, ['swift-iq3_s']);
});

test('metrics history retains different requests in the same second and resets only on a full window or counter reset',async()=>{
 const {mergeMetricRequests}=await import('../server/native-control-health.mjs');
 const older=[{id:'a',time:100},{id:'b',time:100}];
 const latest=[{id:'c',time:100},{id:'b',time:100}];
 assert.deepEqual(mergeMetricRequests(older,latest).map(r=>r.id),['c','b','a']);
 assert.deepEqual(mergeMetricRequests(older,[]),older);
 assert.deepEqual(mergeMetricRequests(older,[],{previousCount:2,currentCount:0}),[]);
 assert.deepEqual(mergeMetricRequests(older,latest,{full:true}),latest);
});
