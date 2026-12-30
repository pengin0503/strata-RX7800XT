/** The page's reload recovery keeps a confirmed absent turn from being reopened on every boot (X18),
 * while live/wake notifications still bypass the short cache and network failures are not cached. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createChatStore } from '../server/chat-store.mjs';
import { installFakeHostFetch } from './helpers/fake-host-chats.mjs';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));

async function pageOn() {
  const local = new Map();
  const session = new Map();
  globalThis.window ??= globalThis;
  globalThis.document ??= {
    addEventListener() {}, hasFocus: () => true, visibilityState: 'visible',
    documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
  };
  globalThis.localStorage = {
    get length() { return local.size; }, key: (i) => [...local.keys()][i] ?? null,
    getItem: (k) => local.get(k) ?? null, setItem: (k, v) => { local.set(k, v); }, removeItem: (k) => local.delete(k),
  };
  globalThis.sessionStorage = {
    get length() { return session.size; }, key: (i) => [...session.keys()][i] ?? null,
    getItem: (k) => session.get(k) ?? null, setItem: (k, v) => { session.set(k, v); }, removeItem: (k) => session.delete(k),
  };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  globalThis.__attachCalls = [];
  globalThis.__woken = [];
  globalThis.__attach = async () => { throw new Error('not configured'); };
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({ loader: 'js', contents: `
        export class ApiError extends Error { constructor(message, status, body) { super(message); this.status = status; this.body = body; } }
        const reject = async () => { throw new Error('offline'); };
        export const api = {
          get: async (path) => {
            if (path === '/api/chat/active') return { turns: [], woken: globalThis.__woken };
            if (path.startsWith('/api/agent/pending')) return { pending: [] };
            throw new Error('offline');
          },
          post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject,
        };
        export function onEvent() { return () => {}; }
        export async function streamPost(path, body, onFrame, signal) {
          globalThis.__attachCalls.push({ path, body });
          if (path === '/api/chat/attach') await globalThis.__attach(body, onFrame, signal, ApiError);
        }` }));
    },
  };
  const result = await build({
    entryPoints: [here('../src/lib/store.ts')], bundle: true, format: 'esm', platform: 'node', write: false,
    logLevel: 'silent', alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins: [mockClient],
  });
  const store = await import(`data:text/javascript;base64,${Buffer.from(`${result.outputFiles[0].text}\n/* attach ${Math.random()} */`).toString('base64')}`);
  return { store, session };
}

const until = async (check, what) => {
  for (let i = 0; i < 300; i++) { if (check()) return; await new Promise((r) => setTimeout(r, 10)); }
  assert.fail(`timed out waiting for ${what}`);
};
const cutSession = (id, requestId, updatedAt) => ({
  id, title: `Chat ${id}`, createdAt: updatedAt, updatedAt, workspace: 'C:/w', tokensIn: 0, tokensOut: 0,
  messages: [
    { id: `${id}-u`, role: 'user', content: 'build the thing', at: updatedAt },
    { id: `${id}-a`, role: 'assistant', content: 'I will start by', at: updatedAt, requestId, streaming: false, error: 'Response interrupted. Ask again to retry; the partial answer is kept.' },
  ],
});

test('a confirmed 404 attach miss is cached, skipped on the next reattach, and bypassed by wake', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-attach-misses-'));
  const chatStore = createChatStore({ dir });
  let page, fake;
  try {
    await chatStore.save('s_cut', JSON.stringify(cutSession('s_cut', 'req-cut', '2026-11-04T10:01:00.000Z')));
    await chatStore.save('s_net', JSON.stringify(cutSession('s_net', 'req-net', '2026-11-04T10:00:00.000Z')));
    fake = installFakeHostFetch(chatStore);
    page = await pageOn();
    globalThis.__attach = async (body, _onFrame, _signal, ApiError) => {
      if (body.requestId === 'req-cut') throw new ApiError('{"error":"There is no turn to take over.","code":"no-turn"}', 404, { code: 'no-turn' });
      throw new Error('network down');
    };
    const { store, session } = page;
    await store.loadChatsFromHost();
    await until(() => globalThis.__attachCalls.length >= 2, 'both cut replies checked');
    assert.deepEqual(globalThis.__attachCalls.map((c) => c.body.requestId).sort(), ['req-cut', 'req-net']);
    await until(() => /req-cut/.test(session.get('strata.attach-misses.v1') ?? ''), 'confirmed absence saved');
    const stored = session.get('strata.attach-misses.v1') ?? '';
    assert.match(stored, /req-cut/);
    assert.doesNotMatch(stored, /req-net/, 'a network failure is not a confirmed absence');
    await until(() => !store.getState().sessions.find((s) => s.id === 's_cut').messages.at(-1).streaming, 'the absent reply settled');

    // Re-attaching the confirmed absent request is skipped without another network call.
    await store.sendMessage('', { reattach: 's_cut', requestId: 'req-cut' });
    assert.equal(globalThis.__attachCalls.filter((c) => c.body.requestId === 'req-cut').length, 1);
    // A wake notification always bypasses the short cache.
    await store.sendMessage('', { reattach: 's_cut', requestId: 'req-cut', wake: true });
    assert.equal(globalThis.__attachCalls.filter((c) => c.body.requestId === 'req-cut').length, 2);
    // A network failure was not cached, so retrying it still asks the host.
    await store.sendMessage('', { reattach: 's_net', requestId: 'req-net' });
    assert.equal(globalThis.__attachCalls.filter((c) => c.body.requestId === 'req-net').length, 2);
  } finally {
    fake?.restore();
    rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
  }
});
