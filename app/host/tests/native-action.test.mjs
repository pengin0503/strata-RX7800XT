// X19 (upstream files.ts downloadAction): rapid duplicate GUI clicks on a native action
// share one POST instead of sending overlapping engine operations that Control rejects.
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

const { nativeAction, applyNativeEvent } = await loadTs('../src/lib/native.ts');
const nativeStateValue = { available: true, jobs: [], instances: [], capabilities: {} };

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
    return new Response(JSON.stringify(nativeStateValue), { status: 200, headers: { 'content-type': 'application/json' } });
  };
  return {
    posts, gets,
    restore: () => { globalThis.fetch = original; },
  };
}

test('duplicate concurrent native actions share one POST and one refresh', async () => {
  applyNativeEvent(nativeStateValue);
  const host = mockHost({
    post: async () => new Response(JSON.stringify({ id: 'job-1', kind: 'start', state: 'running', startedAt: 'now' }),
      { status: 200, headers: { 'content-type': 'application/json' } }),
  });
  try {
    const body = { action: 'start', model: 'qwen' };
    const [a, b] = await Promise.all([
      nativeAction('operations', body),
      nativeAction('operations', body),
    ]);
    assert.deepEqual(a, b);
    assert.equal(host.posts.length, 1, 'one POST for two identical clicks');
    assert.equal(host.gets.length, 1, 'one forced refresh for the pair');
    assert.match(host.posts[0].path, /\/api\/native\/operations$/);
    assert.equal(host.posts[0].body.action, 'start');
    // After settlement a later, separate click runs normally.
    await nativeAction('operations', body);
    assert.equal(host.posts.length, 2);
  } finally { host.restore(); }
});

test('different actions are never merged; a failed POST clears the in-flight slot', async () => {
  applyNativeEvent(nativeStateValue);
  let fail = true;
  const host = mockHost({
    post: async (n, req) => fail && req.body.action === 'cancel'
      ? new Response(JSON.stringify({ error: 'Finish or cancel the current engine operation first' }),
        { status: 409, headers: { 'content-type': 'application/json' } })
      : new Response(JSON.stringify({ id: `job-${n}`, kind: req.body.action, state: 'done', startedAt: 'now' }),
        { status: 200, headers: { 'content-type': 'application/json' } }),
  });
  try {
    const body = { action: 'cancel', model: 'qwen' };
    const results = await Promise.allSettled([
      nativeAction('operations', body),
      nativeAction('operations', body),
      nativeAction('operations', { action: 'select', model: 'other' }),
    ]);
    assert.equal(results[0].status, 'rejected');
    assert.equal(results[1].status, 'rejected');
    assert.equal(results[2].status, 'fulfilled');
    assert.equal(host.posts.length, 2, 'duplicate failures were shared, different action was distinct');
    fail = false;
    const retry = await nativeAction('operations', body);
    assert.equal(retry.id, 'job-3');
    assert.equal(host.posts.length, 3, 'a failed action does not poison later clicks');
  } finally { host.restore(); }
});
