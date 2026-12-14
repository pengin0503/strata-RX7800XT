import { build } from 'esbuild';
import { fileURLToPath } from 'node:url';

const here = p => fileURLToPath(new URL(p, import.meta.url));

let loads = 0;

/**
 * A fresh copy of the store, reading the given localStorage first (the store reads its prefs at import).
 * The bundle is salted: two identical data: URLs are the same module to Node, and the second import
 * would hand back the first copy with its state already changed by an earlier test.
 */
export async function load(seed = {}) {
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
          export const posts = [];
          const post = async (path, body) => {
            posts.push({ path, body });
            return path === '/api/shell/notify' ? { shown: true } : {};
          };
          export const api = { get: reject, post, put: reject, patch: reject, del: reject, delete: reject };
          export function onEvent() { return () => {}; }
          export const sent = []; export async function streamPost(path, body) { sent.push({ path, body }); }`,
      }));
    },
  };
  const result = await build({ stdin: { resolveDir: here('../../src/lib/'), contents: "export * from './store'; export {applyNativeEvent} from './native'; export {sent, posts} from './client';" }, bundle: true, format: 'esm', platform: 'node', write: false, logLevel: 'silent', alias: { react: here('./react-stub.mjs') }, loader: { '.json': 'json' }, plugins: [mockClient] });
  const salted = `${result.outputFiles[0].text}\n/* strata-store-copy ${++loads} */\n`;
  const store = await import(`data:text/javascript;base64,${Buffer.from(salted).toString('base64')}`);
  return { store, memory };
}
