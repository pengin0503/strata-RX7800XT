// X19 (ordered native-state snapshots): an optimistic job insert after a nativeAction POST
// must not resurrect a stale job in a newer host generation pushed while the POST was in flight.
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

async function loadTs(path) {
  const result = await build({
    entryPoints: [fileURLToPath(new URL(path, import.meta.url))], bundle: true,
    write: false, platform: 'node', format: 'esm',
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}
const { nativeAction, applyNativeEvent, nativeState } = await loadTs('../src/lib/native.ts');
const base = generation => ({ available: true, generation, jobs: [], instances: [], capabilities: {} });

function mockHost({ post }) {
  const posts = [], gets = [];
  const original = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const path = String(url);
    if (init.method === 'POST') {
      const req = { path, body: JSON.parse(init.body ?? '{}') };
      posts.push(req);
      return await post(posts.length, req);
    }
    gets.push(path);
    return new Response(JSON.stringify(nativeState()), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  return { posts, gets, restore: () => { globalThis.fetch = original; } };
}
const jobResponse = id => new Response(JSON.stringify({ id, kind: 'start', state: 'running', startedAt: 'now' }),
  { status: 200, headers: { 'content-type': 'application/json' } });

test('a newer SSE generation during POST wins over a stale optimistic job insert', async () => {
  applyNativeEvent(base(1));
  let release;
  const host = mockHost({ post: () => new Promise(resolve => { release = resolve; }) });
  try {
    const body = { action: 'start', model: 'qwen' };
    const pending = nativeAction('operations', body);
    await new Promise(r => setTimeout(r, 10));
    // Host restarted: generation 2 has no jobs, so job-1 from the old generation is stale.
    applyNativeEvent(base(2));
    release(jobResponse('job-1'));
    const result = await pending;
    assert.equal(result.id, 'job-1');
    assert.deepEqual(nativeState().jobs, [], 'must not insert a stale job into generation 2');
    assert.equal(nativeState().generation, 2);
    assert.equal(host.gets.length, 1, 'forced refresh still runs');
  } finally { host.restore(); }
});

test('with unchanged generation the started job still appears immediately', async () => {
  applyNativeEvent(base(3));
  let release;
  const host = mockHost({ post: () => new Promise(resolve => { release = resolve; }) });
  try {
    const pending = nativeAction('operations', { action: 'start', model: 'qwen' });
    await new Promise(r => setTimeout(r, 10));
    release(jobResponse('job-2'));
    await pending;
    assert.deepEqual(nativeState().jobs.map(j => j.id), ['job-2']);
    assert.equal(nativeState().generation, 3);
  } finally { host.restore(); }
});

test('a job already reported by SSE is not duplicated optimistically', async () => {
  applyNativeEvent(base(4));
  let release;
  const host = mockHost({ post: () => new Promise(resolve => { release = resolve; }) });
  try {
    const pending = nativeAction('operations', { action: 'start', model: 'qwen' });
    await new Promise(r => setTimeout(r, 10));
    applyNativeEvent({ ...base(5), jobs: [{ id: 'job-3', kind: 'start', state: 'done', startedAt: 'now' }] });
    release(jobResponse('job-3'));
    await pending;
    assert.equal(nativeState().jobs.length, 1);
    assert.equal(nativeState().jobs[0].state, 'done', 'SSE state stays authoritative');
    assert.equal(nativeState().generation, 5);
  } finally { host.restore(); }
});
