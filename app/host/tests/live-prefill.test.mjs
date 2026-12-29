// Upstream v0.2.45 prefill progress display: live-prefill.ts + StatusLine.tsx.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = rel => fileURLToPath(new URL(`../${rel}`, import.meta.url));
const out = await build({
  entryPoints: [here('src/lib/live-prefill.ts')], bundle: true, write: false,
  format: 'esm', platform: 'neutral', logLevel: 'silent',
});
const { extractInstancePrefill, extractNativePrefill, clearTurnPrefillMemory } =
  await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);

const nativeOf = live => ({
  defaultId: 'inst1',
  instances: [{ id: 'inst1', status: 'ready', phase: live.state, metrics: { live, time: Date.now() / 1000 } }],
});
const sessionOf = (id, messages) => ({ id, messages });
const streaming = (id, at, extra = {}) => ({ id, role: 'assistant', at, streaming: true, content: '', ...extra });

test('extractInstancePrefill reads prompt progress, speed, cache reuse and queue', () => {
  const reading = extractInstancePrefill({ status: 'ready', metrics: { live: {
    state: 'reading', prompt_read: 4096, prompt_total: 16384, reused: 1024,
    prefill_tok_s_mean: 1820.5, elapsed_s: 2.2, waiting: 1, queued: 2,
  } } });
  assert.equal(reading.state, 'reading');
  assert.equal(reading.done, 4096);
  assert.equal(reading.total, 16384);
  assert.equal(reading.pct, 25);
  assert.equal(reading.tokPerSec, 1820.5);
  assert.equal(reading.reused, 1024);
  assert.equal(reading.waitingCount, 3);
  assert.equal(reading.contextUsed, 16384);

  const idle = extractInstancePrefill({ status: 'ready', metrics: { live: { state: 'idle', running: 0 } } });
  assert.equal(idle, null);
  const notReady = extractInstancePrefill({ status: 'loading', metrics: { live: { state: 'reading', prompt_read: 1, prompt_total: 2 } } });
  assert.equal(notReady, null);
});

test('speed is derived from fresh tokens and elapsed time when the engine omits prefill_tok_s_mean', () => {
  const info = extractInstancePrefill({ status: 'ready', metrics: { live: {
    state: 'reading', prompt_read: 5000, prompt_total: 10000, reused: 1000, elapsed_s: 2,
  } } });
  assert.equal(info.pct, 50);
  assert.equal(info.tokPerSec, 2000);
});

test('extractNativePrefill reports reading progress for the active local turn', () => {
  clearTurnPrefillMemory();
  const now = Date.now();
  const live = { state: 'reading', prompt_read: 2048, prompt_total: 8192, prefill_tok_s_mean: 1500, reused: 512, waiting: 0 };
  const session = sessionOf('s1', [streaming('m1', new Date(now - 1000).toISOString())]);
  const info = extractNativePrefill(nativeOf(live), session, [session], now);
  assert.equal(info.kind, 'reading');
  assert.equal(info.pct, 25);
  assert.equal(info.tokPerSec, 1500);
  assert.equal(info.reused, 512);
  assert.equal(info.liveContext, true);

  // Remote-model turns must never claim local engine progress.
  assert.equal(extractNativePrefill(nativeOf(live), sessionOf('s2', [streaming('m2', new Date(now).toISOString(), { remoteModel: true })]), null, now), null);
});

test('a turn queued behind another chat reports queued, never steals its progress', () => {
  clearTurnPrefillMemory();
  const now = Date.now();
  const live = { state: 'reading', prompt_read: 100, prompt_total: 1000, waiting: 1 };
  const first = sessionOf('s1', [streaming('m1', new Date(now - 5000).toISOString())]);
  const second = sessionOf('s2', [streaming('m2', new Date(now - 1000).toISOString())]);
  const info = extractNativePrefill(nativeOf(live), second, [first, second], now);
  assert.equal(info.kind, 'queued');
  assert.equal(info.pct, null);
  assert.ok(info.waitingCount >= 1);
});

test('a stale engine sample falls back to remembered prefill speed without faking a live reading', () => {
  clearTurnPrefillMemory();
  const now = Date.now();
  const session = sessionOf('s1', [streaming('m1', new Date(now - 1000).toISOString())]);
  const first = extractNativePrefill(nativeOf({ state: 'reading', prompt_read: 1000, prompt_total: 4000, prefill_tok_s_mean: 900 }), session, [session], now);
  assert.equal(first.kind, 'reading');
  const stale = extractNativePrefill(nativeOf({ state: 'busy', running: 1 }), session, [session], now + 20_000);
  assert.equal(stale.kind, 'busy');
  assert.equal(stale.pct, null);
  assert.equal(stale.tokPerSec, 900);
  clearTurnPrefillMemory();
  assert.equal(extractNativePrefill(nativeOf({ state: 'busy', running: 1 }), session, [session], now + 20_000), null);
});

test('StatusLine renders the prefill progress bar and cached-token count', () => {
  const src = readFileSync(here('src/components/StatusLine.tsx'), 'utf8');
  assert.match(src, /extractNativePrefill\(nativeSnap/);
  assert.match(src, /className="live-prefill"/);
  assert.match(src, /className="live-prefill__bar"/);
  assert.match(src, /Reading prompt/);
  assert.match(src, /Queued/);
});
