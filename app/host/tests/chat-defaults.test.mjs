/** Settings → General → "New chats": what a new conversation starts with, and what it must not change. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const PREFS_KEY = 'strata.prefs.v2';
const SESSION_KEY = 'strata.sessions.v1';

let loads = 0;

/**
 * A fresh copy of the store, reading the given localStorage first (the store reads its prefs at import).
 * The bundle is salted: two identical data: URLs are the same module to Node, and the second import
 * would hand back the first copy with its state already changed by an earlier test.
 */
async function load(seed = {}) {
  const memory = new Map(Object.entries(seed));
  globalThis.window ??= globalThis;
  globalThis.document = {
    addEventListener() {}, visibilityState: 'visible',
    querySelector: () => null, querySelectorAll: () => [],
    documentElement: { dataset: {}, style: { setProperty() {}, removeProperty() {} }, classList: { toggle() {}, add() {}, remove() {} } },
  };
  globalThis.localStorage = { getItem: k => memory.get(k) ?? null, setItem: (k, v) => void memory.set(k, v), removeItem: k => void memory.delete(k) };
  globalThis.navigator ??= { language: 'en' };
  globalThis.matchMedia ??= () => ({ matches: false, addEventListener() {}, removeEventListener() {}, addListener() {}, removeListener() {} });
  const mockClient = {
    name: 'mock-client',
    setup(b) {
      b.onResolve({ filter: /\/client$/ }, () => ({ path: 'mock-client', namespace: 'mock' }));
      b.onLoad({ filter: /.*/, namespace: 'mock' }, () => ({
        loader: 'js',
        contents: `export class ApiError extends Error {}
          const reject = async () => { throw new Error('offline'); };
          export const api = { get: reject, post: async () => ({}), put: reject, patch: reject, del: reject, delete: reject };
          export function onEvent() { return () => {}; }
          export const sent = []; export async function streamPost(path, body) { sent.push({ path, body }); }`,
      }));
    },
  };
  const result = await build({ stdin: { resolveDir: here('../src/lib/'), contents: "export * from './store'; export {applyNativeEvent} from './native'; export {sent} from './client';" }, bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', alias: { react: here('./helpers/react-stub.mjs') }, loader: { '.json': 'json' }, plugins: [mockClient] });
  const salted = `${result.outputFiles[0].text}\n/* strata-store-copy ${++loads} */\n`;
  const store = await import(`data:text/javascript;base64,${Buffer.from(salted).toString('base64')}`);
  return { store, memory };
}

test('with nothing set, a new chat starts exactly as it did before the setting existed', async () => {
  const { store } = await load();
  const chat = store.newSession();
  assert.deepEqual(chat.preferences.mode, 'manual', 'the composer shows Manual for a chat with no mode');
  assert.deepEqual(chat.preferences.thinking, 'Medium', 'the composer shows Medium for a chat with no effort');
  assert.deepEqual(chat.preferences.thinkingBudget, 0, 'the composer shows No limit for a chat with no budget');
});

test('a chosen default is what the next conversation starts with, and is remembered', async () => {
  const { store, memory } = await load();
  store.setChatDefaults({ mode: 'bypass', thinking: 'High', thinkingBudget: 8192 });
  const chat = store.newSession();
  assert.deepEqual(chat.preferences.mode, 'bypass');
  assert.deepEqual(chat.preferences.thinking, 'High');
  assert.deepEqual(chat.preferences.thinkingBudget, 8192);
  assert.deepEqual(JSON.parse(memory.get(PREFS_KEY)).chatDefaults, { mode: 'bypass', thinking: 'High', thinkingBudget: 8192 }, 'the choice is saved with the other preferences');

  // A second load reads it back from storage, so it survives a restart.
  const again = await load({ [PREFS_KEY]: memory.get(PREFS_KEY), [SESSION_KEY]: memory.get(SESSION_KEY) });
  assert.deepEqual(again.store.newSession().preferences.mode, 'bypass', 'after a restart a new chat still starts in Bypass');
});

test('a default changes new chats only: a conversation already started keeps its own choice', async () => {
  const { store } = await load();
  const before = store.newSession();
  store.setChatDefaults({ mode: 'plan' });
  const after = store.newSession();
  assert.deepEqual(before.preferences.mode, 'manual', 'the chat that existed keeps what it had');
  assert.deepEqual(after.preferences.mode, 'plan', 'the next one takes the new default');
});

test('out-of-range stored defaults clamp to the nearest valid bound instead of resetting', async () => {
  const { store } = await load({ [PREFS_KEY]: JSON.stringify({ chatDefaults: { mode: 'everything-goes', thinking: 'Enormous', thinkingBudget: 999999 } }) });
  const chat = store.newSession();
  assert.deepEqual(chat.preferences.mode, 'manual');
  assert.deepEqual(chat.preferences.thinking, 'Medium');
  // 999999 is above the slider's top step: it clamps to 32768 (it used to reset to 0).
  assert.deepEqual(chat.preferences.thinkingBudget, 32768);
});

test('a stored thinking budget of 768 (a slider step) survives a reload, and effort values are unchanged', async () => {
  const { store } = await load({ [PREFS_KEY]: JSON.stringify({ chatDefaults: { mode: 'manual', thinking: 'High', thinkingBudget: 768 } }) });
  const chat = store.newSession();
  assert.deepEqual(chat.preferences.thinking, 'High');
  assert.deepEqual(chat.preferences.thinkingBudget, 768, '768 is a budget slider step and must not reset to No limit');
  assert.ok(store.CHAT_BUDGET_STEPS.includes(768), 'the budget step list includes 768');
  assert.deepEqual(store.CHAT_EFFORT_CHOICES, ['Off', 'Low', 'Medium', 'High', 'Max'], 'effort values are unchanged');
  assert.equal(store.formatThinkingBudget(0), 'No limit');
  assert.equal(store.formatThinkingBudget(768), '768');
  assert.equal(store.formatThinkingBudget(2048), '2K');
});

test('a restart retains the increased contrast choice and migrates the old high value', async () => {
  for (const contrast of ['increased', 'high', 'unknown']) {
    const { store } = await load({ [PREFS_KEY]: JSON.stringify({ contrast }) });
    assert.equal(store.getState().contrast, contrast === 'unknown' ? 'standard' : 'increased');
  }
});

test('native chat preserves a long sequence of short turns, without replaying local and time-skip rows', async () => {
  const { store } = await load();
  const session = store.newSession();
  store.applyNativeEvent({ available: true, jobs: [], defaultId: 's', instances: [
    { id: 's', apiModelId: 'qwen4-swift-iq3-xxs', status: 'ready', context: 32768 },
  ] });
  session.messages = Array.from({ length: 48 }, (_, i) => ({
    role: i % 2 === 0 ? 'user' : 'assistant', content: 'short ' + i, id: String(i),
  }));
  session.messages.splice(8, 0, { role: 'user', local: true, content: 'private' },
    { role: 'assistant', timeSkipId: 'test', content: 'example' });
  store.setChatPreferences(session.id, { mode: 'chat', thinkingBudget: 8192, rx7800xtOverrides: { temperature: 0.12 } });
  await store.sendMessage('Which number came first?');
  const payload = store.sent.at(-1).body;
  assert.equal(payload.thinkingBudget, 8192);
  assert.equal(payload.rx7800xtAutoTune.temperature, 0.12);
  assert.equal(payload.history.length, 48);
  assert.equal(payload.history[0].content, 'short 0');
  assert.equal(payload.history.at(-1).content, 'short 47');
  assert.ok(!payload.history.some(m => ['private', 'example'].includes(m.content)));
});

test('a budget-only event leaves the current chat’s temperature and context plan untouched', async t => {
  const previousWindow = globalThis.window;
  globalThis.window = Object.assign(new EventTarget(), { location: { hash: '' } });
  t.after(() => { globalThis.window = previousWindow; });
  const { store } = await load();
  const session = store.newSession();
  const overrides = { nCtx: 65536, temperature: 0.15 };
  store.setChatPreferences(session.id, { rx7800xtOverrides: overrides, thinkingBudget: 8192 });
  window.dispatchEvent(new CustomEvent('strata:rx7800xt-mix-config', { detail: { thinkBudget: 0 } }));
  const prefs = store.getState().sessions.find(s => s.id === session.id).preferences;
  assert.equal(prefs.thinkingBudget, 0);
  assert.deepEqual(prefs.rx7800xtOverrides, overrides);
  store.setChatPreferences(session.id, { rx7800xtOverrides: null });
  await store.sendMessage('Debug this script');
  const request = store.sent.at(-1).body;
  assert.equal(request.thinkingBudget, 0);
  assert.equal(request.rx7800xtAutoTune.temperature, undefined, 'a preview alone cannot change sampling defaults');
});
