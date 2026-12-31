import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { Readable } from 'node:stream';
import { nativeFixture } from './helpers/native-fixture.mjs';
import { createAgentAndOpenAiRoutes } from '../server/index-routes-agent.mjs';

function client(native, { paused = false, authorized = true, legacy = [] } = {}) {
  const { openai } = createAgentAndOpenAiRoutes({
    native, shellNotifier: null, llmProxy: {}, runtimeState: () => ({ instances: legacy }),
    store: { get: () => ({ serving: { pauseServing: paused } }) },
    serving: { authorized: () => authorized, v1OriginRefused: () => false,
      open: () => ({ id: 'req' }), mark() {}, finish() {}, mcpToolsAllowed: () => false },
  });
  return async (path, body) => {
    const req = Readable.from(body ? [JSON.stringify(body)] : []);
    req.headers = {};
    const res = new EventEmitter();
    let status, text = '';
    res.writeHead = code => { status = code; };
    res.write = part => { text += part; return true; };
    res.end = part => { text += part ?? ''; };
    await openai(req, res, path, body ? 'POST' : 'GET', 'app');
    return { status, body: JSON.parse(text) };
  };
}

async function fixture(t) {
  const f = nativeFixture();
  t.after(() => f.cleanup());
  await f.control.refresh(true);
  f.control.save('iq2_xs', { values: { lazy_load: true, aliases: ['chat'] } });
  return f;
}

test('GET lists opted-in ready files with context and aliases without launching', async t => {
  const f = await fixture(t);
  const get = client(f.control);
  const { body } = await get('/v1/models');
  assert.deepEqual(body.data.map(m => m.id), ['iq2_xs', 'chat']);
  assert.equal(body.data[1].alias_of, 'iq2_xs');
  assert.equal(body.data[0].context_length, 32768);
  assert.deepEqual(body.data[0].status, { value: 'unloaded', lazy_load: true });
  assert.equal(JSON.stringify(body).includes('private'), false);
  assert.equal(f.control.state().jobs.length, 0);
  f.control.save('iq2_xs', { values: { lazy_load: false } });
  assert.deepEqual((await get('/v1/models')).body.data, []);
});

test('three API routes share one cold launch, preserve the body and target the canonical ID', async t => {
  const f = await fixture(t);
  const call = client(f.control);
  const received = [];
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    received.push([new URL(url).pathname, JSON.parse(options.body)]);
    return Response.json({ ok: true });
  });
  const paths = ['/v1/chat/completions', '/v1/messages', '/v1/responses'];
  const requests = paths.map(path => call(path, { model: 'CHAT', input: '日本語', messages: [] }));
  const result = await Promise.all(requests);
  assert.deepEqual(result.map(r => r.status), [200, 200, 200]);
  assert.deepEqual(received.map(r => r[0]).sort(), paths);
  for (const [, body] of received) {
    assert.equal(body.input, '日本語');
    assert.equal(body.model, 'iq2_xs');
  }
  assert.equal(f.control.state().jobs.filter(j => j.kind === 'load').length, 1);
  assert.deepEqual((await call('/v1/models')).body.data.map(m => m.status.value), ['loaded', 'loaded']);
});

test('invalid, paused, unauthorized and ambiguous requests cannot load a model', async t => {
  const { control } = await fixture(t);
  control.save('iq3_s', { values: { lazy_load: true } });
  const path = '/v1/chat/completions';
  for (const [opts, model, status] of [
    [{ authorized: false }, 'iq2_xs', 401], [{ paused: true }, 'iq2_xs', 503],
    [{}, 'chat', 400], [{}, null, 400], [{}, 5, 400], [{}, 'unknown', 404],
  ]) {
    const response = await client(control, opts)(path, { model, messages: [] });
    assert.equal(response.status, status, String(model));
  }
  assert.equal(control.state().jobs.length, 0);
  assert.deepEqual((await client(control)('/v1/models')).body.data.map(r => r.id), ['iq2_xs', 'iq3_s']);
});

test('lazy requests never replace running models or forward to an unrelated engine', async t => {
  const { control } = await fixture(t);
  control.save('iq3_s', { values: { lazy_load: true, aliases: ['other'] } });
  const live = await control.ensureLazyLoaded('iq2_xs');
  assert.equal(live.apiModelId, 'iq2_xs');
  const call = client(control);
  assert.deepEqual((await call('/v1/models')).body.data.map(m => m.id), ['iq2_xs', 'chat', 'iq3_s', 'other']);
  assert.equal((await call('/v1/messages', { model: 'other', messages: [] })).status, 409);
  assert.equal(control.resolveInstance().id, live.id);
  assert.equal(control.state().jobs.filter(j => j.kind === 'load').length, 1);
});

test('a request arriving during health checks waits for that same start', async t => {
  const f = await fixture(t);
  f.setHealthWait(true);
  const call = client(f.control);
  t.mock.method(globalThis, 'fetch', async () => Response.json({ ok: true }));
  const first = call('/v1/chat/completions', { messages: [] });
  for (let i = 0; i < 200 && !f.hasPendingHealth(); i++) await new Promise(r => setTimeout(r, 10));
  assert.equal(f.hasPendingHealth(), true);
  const second = call('/v1/messages', { model: 'chat', messages: [] });
  await new Promise(r => setImmediate(r));
  f.releaseHealth();
  assert.deepEqual((await Promise.all([first, second])).map(r => r.status), [200, 200]);
  assert.equal(f.control.state().jobs.filter(j => j.kind === 'load').length, 1);
});

test('a legacy engine retains its model list and a failed lazy launch leaks no private detail', async t => {
  const f = await fixture(t);
  const legacy = [{ apiModelId: 'already-running' }];
  assert.deepEqual((await client(f.control, { legacy })('/v1/models')).body.data.map(m => m.id), ['already-running']);
  f.setExternal([{ port: 8123, model: 'private' }]);
  const result = await client(f.control)('/v1/chat/completions', { model: 'iq2_xs', messages: [] });
  assert.equal(result.status, 503);
  assert.equal(JSON.stringify(result.body).includes('private'), false);
  assert.equal(f.control.readyInstances().length, 0);
});

test('the last check before spawning an on-demand engine forbids unloading a legacy engine', async t => {
  let wouldUnload = false;
  const f = nativeFixture({ beforeLoad({ onDemand } = {}) {
    if (onDemand) throw new Error('Legacy model became active');
    wouldUnload = true;
  } });
  t.after(() => f.cleanup());
  await f.control.refresh(true);
  f.control.save('iq2_xs', { values: { lazy_load: true } });
  const result = await client(f.control)('/v1/messages', { model: 'iq2_xs', messages: [] });
  assert.equal(result.status, 503);
  assert.equal(wouldUnload, false);
  assert.equal(f.control.readyInstances().length, 0);
});

test('a stopped child can be started again on the next request', async t => {
  const f = await fixture(t);
  const first = await f.control.ensureLazyLoaded('iq2_xs');
  const child = f.children.find(c => c.exitCode === null && !c.stdin);
  child.exitCode = 1;
  child.emit('exit', 1);
  assert.equal(f.control.readyInstances().length, 0);
  const second = await f.control.ensureLazyLoaded('iq2_xs');
  assert.notEqual(second.id, first.id);
  assert.equal(second.status, 'ready');
});
