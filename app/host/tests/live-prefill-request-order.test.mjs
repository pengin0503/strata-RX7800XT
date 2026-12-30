// P1b (live prefill progress): fall back to the most recent completed request of the
// current turn, never an older request's prefill speed / prompt token count.
import test from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const out = await build({
  entryPoints: [fileURLToPath(new URL('../src/lib/live-prefill.ts', import.meta.url))],
  bundle: true, write: false, format: 'esm', platform: 'neutral', logLevel: 'silent',
});
const { extractNativePrefill, clearTurnPrefillMemory } =
  await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString('base64')}`);

const now = 1_800_000_000_000;
const session = {
  id: 's1',
  messages: [{ id: 'm1', role: 'assistant', at: new Date(now - 5000).toISOString(), streaming: true, content: '' }],
};
const nativeOf = requests => ({
  defaultId: 'inst1',
  instances: [{
    id: 'inst1', status: 'ready',
    metrics: {
      // Stale live sample (> 15 s): extractNativePrefill falls back to per-request stats.
      live: { state: 'busy', running: 1 }, time: (now - 30_000) / 1000, requests,
    },
  }],
});

test('the newest eligible request supplies fallback prefill speed and prompt size', () => {
  clearTurnPrefillMemory();
  const info = extractNativePrefill(nativeOf([
    { time: (now - 4000) / 1000, prompt_tokens: 1000, prompt_ms: 1000, reused: 0 },
    { time: (now - 1000) / 1000, prompt_tokens: 8000, prompt_ms: 1000, reused: 2000 },
  ]), session, [session], now);
  assert.equal(info.kind, 'busy');
  assert.equal(info.tokPerSec, 6000, 'latest request (8000 - 2000)/1s, not the older 1000 tok/s');
  assert.equal(info.promptTokens, 8000);
  assert.equal(info.contextUsed, 8000);
});

test('requests finished before the turn started are still ignored', () => {
  clearTurnPrefillMemory();
  const info = extractNativePrefill(nativeOf([
    { time: (now - 20_000) / 1000, prompt_tokens: 6000, prompt_ms: 1000, reused: 0 },
    { time: (now - 15_000) / 1000, prompt_tokens: 7000, prompt_ms: 1000, reused: 0 },
  ]), session, [session], now);
  assert.equal(info, null, 'history from before this turn must not be attributed to it');
});

test('partial newer requests combine with older complete ones, newest wins per field', () => {
  clearTurnPrefillMemory();
  const info = extractNativePrefill(nativeOf([
    { time: (now - 4000) / 1000, prompt_tokens: 2000, prompt_ms: 1000, reused: 0 },
    { time: (now - 1000) / 1000, prompt_tokens: 9000 }, // no elapsed time
  ]), session, [session], now);
  assert.equal(info.tokPerSec, 2000);
  assert.equal(info.promptTokens, 9000);
});
