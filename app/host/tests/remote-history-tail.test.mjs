/** The remote provider's 40-turn history cap is selected from the end without filtering the whole session first. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const here = (p) => fileURLToPath(new URL(p, import.meta.url));
const connection = { id: 'conn-tail', name: 'Other PC', protocol: 'openai-chat', baseUrl: 'http://192.0.2.10:8080/v1', apiKeySet: false, models: [{ id: 'model-tail' }] };

async function loadStore() {
  globalThis.window ??= globalThis;
  globalThis.document ??= { addEventListener() {}, hasFocus: () => true, visibilityState: 'visible', documentElement: { dataset: {}, style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } } };
  const memory = new Map();
  globalThis.localStorage = {
    get length() { return memory.size; },
    key: (i) => [...memory.keys()][i] ?? null,
    getItem: (k) => memory.get(k) ?? null,
    setItem: (k, v) => { memory.set(k, v); },
    removeItem: (k) => memory.delete(k),
  };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  globalThis.__providers = { catalog: [], connections: [connection] };
  globalThis.__sent = [];
  const mockClient = {
    name: 'mock-client', setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
        loader: 'js', contents: `
          export class ApiError extends Error {}
          const reject = async () => { throw new Error('offline'); };
          export const api = { get: reject, post: async () => globalThis.__providers, put: reject, patch: reject, del: reject, delete: reject };
          export function onEvent() { return () => {}; }
          export async function streamPost(path, body) { globalThis.__sent.push({ path, body }); }`,
      }));
    },
  };
  const result = await build({
    entryPoints: [here('../src/lib/store.ts')], bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent',
    alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins: [mockClient],
  });
  return import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
}

test('a remote model receives the last 40 eligible turns in their original order', async () => {
  const store = await loadStore();
  await store.saveModelConnection({ kind: 'custom' });
  store.selectRemoteModel({ connectionId: 'conn-tail', modelId: 'model-tail' });
  const session = store.newSession();
  session.messages = Array.from({ length: 100 }, (_, i) => ({
    role: i % 2 ? 'assistant' : 'user', content: i % 3 === 0 ? '' : `message ${i}`, id: `m${i}`,
  }));
  session.messages.splice(10, 0, { role: 'user', local: true, content: 'local only' },
    { role: 'assistant', timeSkipId: 'skip', content: 'time skip' });
  await store.sendMessage('next');
  const history = globalThis.__sent.at(-1).body.history;
  const expected = session.messages
    .filter(m => !m.local && !m.timeSkipId && (m.role === 'user' || m.role === 'assistant') && m.content.trim())
    .slice(-40).map(m => ({ role: m.role, content: m.content }));
  assert.deepEqual(history, expected);
  assert.equal(history.length, 40);
  assert.equal(history.at(-1).content, 'message 98');
});
