// Upstream v0.2.45 benchmark/share-card GUI (normalization, privacy scrubbing, social share).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';
import { BENCHMARK_STAGES, benchmarkFilename, cleanModelName, normalizeBenchmarkReport, sanitizeBenchmarkForCard, sanitizeLabel } from '../server/benchmark-card.mjs';

const here = rel => fileURLToPath(new URL(`../${rel}`, import.meta.url));
const bundle = async (entry, stubs = {}) => {
  const out = await build({
    entryPoints: [here(entry)], bundle: true, write: false, format: 'esm', platform: 'neutral', logLevel: 'silent',
    plugins: [{ name: 'stubs', setup(b) {
      b.onResolve({ filter: /^\.\// }, args => stubs[args.path] ? { path: args.path, namespace: 'stub' } : null);
      b.onLoad({ filter: /.*/, namespace: 'stub' }, args => ({ contents: stubs[args.path], loader: 'js' }));
    } }],
  });
  return await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);
};

test('BENCHMARK_STAGES matches the four upstream stages', () => {
  assert.deepEqual(BENCHMARK_STAGES.map(s => s.id), ['conv', 'struct', 'prose', 'prefill']);
});

test('normalizeBenchmarkReport handles v2 and legacy 200-token reports', () => {
  const v2 = normalizeBenchmarkReport({ rows: { conv: { tps: 42.3 }, prefill: { tps: 12345 } }, seed: 7 });
  assert.equal(v2.seed, 7);
  assert.equal(v2.rows.conv.tps, 42.3);
  assert.equal(normalizeBenchmarkReport({ rows: {} }).seed, 1);

  const legacy = normalizeBenchmarkReport({
    at: '2026-12-30T00:00:00.000Z', model: '/home/user/models/Qwen3.8-Flash-Q4_K_M.gguf',
    outputTps: 77.46, promptTps: 8120.4, tokensIn: 2048, settings: '200 tokens',
  });
  assert.equal(legacy.legacy, true);
  assert.equal(legacy.rows.conv.tps, 77.5);
  assert.equal(legacy.rows.prefill.tps, 8120);
  assert.equal(legacy.rows.prefill.n, 2048);
  assert.equal(legacy.model, 'Qwen3.8-Flash-Q4_K_M');
  assert.equal(normalizeBenchmarkReport(null), null);
});

test('sanitizeBenchmarkForCard scrubs paths, keys and honors hardware visibility toggles', () => {
  const raw = normalizeBenchmarkReport({
    at: 1767057600000,
    model: '/mnt/win-k-models/Qwen3.8-Flash-00001-of-00003.gguf',
    build: 'v0.2.45', quant: 'Q4_K_M',
    gpu: 'sk_hf_abcdefgh12345678 Radeon RX 7800 XT', memory: '16 GB',
    cpu: 'AMD Ryzen 7 9700X', ram: '32 GB',
    rows: { conv: { tps: 77.46, n: 200 }, prefill: { tps: 8120.4, est: true }, struct: { tps: 0 } },
  });
  const card = sanitizeBenchmarkForCard(raw);
  assert.equal(card.model, 'Qwen3.8-Flash');
  assert.equal(card.gpu, 'Radeon RX 7800 XT');
  assert.equal(card.rows.conv.tps, 77.5);
  assert.equal(card.rows.prefill.tps, 8120);
  assert.equal(card.rows.prefill.est, true);
  assert.equal(card.rows.struct, undefined);
  assert.equal(card.build, 'v0.2.45');

  const privateCard = sanitizeBenchmarkForCard(raw, { showGpu: false, showCpu: false, showRam: false });
  assert.equal(privateCard.gpu, '');
  assert.equal(privateCard.memory, '');
  assert.equal(privateCard.cpu, '');
  assert.equal(privateCard.ram, '');
  assert.equal(sanitizeLabel('ghp_supersecrettoken123456'), '');
  assert.equal(cleanModelName('Qwen/Qwen3.8-Flash-Next'), 'Qwen/Qwen3.8-Flash-Next');
  assert.match(benchmarkFilename(raw), /^Strata-Benchmark-Qwen3\.8-Flash-\d{4}-\d{2}-\d{2}\.png$/);
});

test('client card helper fetches normalized data and builds share text', async () => {
  const card = {
    at: 1767057600000, model: 'Qwen3.8-Flash', quant: 'Q4_K_M', gpu: 'RX 7800 XT',
    memory: '16 GB', cpu: 'Ryzen 7 9700X', ram: '32 GB', build: 'v0.2.45',
    rows: { conv: { tps: 77.5 }, prefill: { tps: 8120 } },
  };
  let requested = '';
  globalThis.fetch = async (url, init) => {
    requested = url;
    assert.equal(init.headers['x-strata-client'], 'ui');
    return { ok: true, json: async () => ({ report: { rows: card.rows }, card, filename: 'Strata-Benchmark-Qwen3.8-Flash-2026-12-30.png' }) };
  };
  const mod = await bundle('src/lib/benchmark-card.ts', {
    './snapshot': 'export const monitorPng = async () => "data:image/png;base64,AAAA";',
    './social-share': 'export const shareImageToSocial = async () => ({ notice: "shared" });',
    './i18n': 'export const tr = s => s;',
  });
  const res = await mod.fetchBenchmarkCard({ showGpu: true, showCpu: false, showRam: true });
  assert.match(requested, /^\/api\/benchmark\/card\?showGpu=1&showCpu=0&showRam=1$/);
  assert.equal(res.card.model, 'Qwen3.8-Flash');
  assert.match(mod.buildBenchShareText(card), /Conversation: 77\.5 tok\/s/);
  assert.match(mod.buildBenchShareText(card), /Prefill: 8120 tok\/s/);
  assert.match(mod.buildBenchRedditTitle(card), /77\.5 tok\/s/);
});

test('social-share copies PNG to clipboard or saves a fallback and opens the right draft', async () => {
  const mod = await bundle('src/lib/social-share.ts', {
    './i18n': 'export const tr = s => s;',
    './open-external': 'export const openExternal = async () => {};',
  });
  const urls = [];
  const blob = new Blob(['png'], { type: 'image/png' });
  const base = { target: 'x', blob, text: 'My result', title: 'My title', openUrl: async u => { urls.push(u); } };

  const copied = await mod.shareImageToSocial({ ...base, copyBlob: async () => true, saveFallback: async () => false });
  assert.equal(copied.copied, true);
  assert.equal(urls[0], 'https://x.com/intent/tweet?text=My%20result');
  assert.match(copied.notice, /Ctrl\+V/);

  const saved = await mod.shareImageToSocial({ ...base, target: 'reddit', copyBlob: async () => false, saveFallback: async () => true });
  assert.equal(saved.saved, true);
  assert.equal(urls[1], 'https://www.reddit.com/submit?type=IMAGE&title=My%20title');
  assert.match(saved.notice, /Image saved/);
});

test('server route and client share-card helpers remain after removing the unused NativeBenchmark dialog', () => {
  const routes = readFileSync(here('server/index-routes-core.mjs'), 'utf8');
  assert.match(routes, /path === '\/api\/benchmark\/card'|'GET \/api\/benchmark\/card'/);
  const card = readFileSync(here('src/lib/benchmark-card.ts'), 'utf8');
  assert.match(card, /export const BENCHMARK_STAGES/);
  assert.match(card, /export async function fetchBenchmarkCard\(/);
  assert.match(card, /export async function shareBenchCard\(/);
  const ui = readFileSync(here('src/components/NativeOperations.tsx'), 'utf8');
  assert.doesNotMatch(ui, /\bNativeBenchmark\b/);
  assert.match(ui, /export function NativeOperations\(/);
});
