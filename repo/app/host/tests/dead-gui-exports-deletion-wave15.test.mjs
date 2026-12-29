// Wave 15 deletion duty: zero-consumer GUI declarations and their private helpers stay removed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const read = rel => readFileSync(new URL(rel, root), 'utf8');

const DEAD = Object.freeze({
  'src/components/NativeOperations.tsx': [
    'NativeBenchmark', 'formatLocalDate', 'BENCHMARK_STAGES', 'fetchBenchmarkCard',
    'renderBenchCardPng', 'saveBenchCardFile', 'shareBenchCard', 'SocialTarget',
  ],
  'server/rx7800xt/gsq-rco-parity.mjs': ['QWEN4_STRATA_BUILDS'],
  'server/rx7800xt/linux-rocm-telemetry.mjs': ['discoverNvidiaCards'],
  'src/lib/drafting.ts': ['Dflash2Support'],
  'src/lib/types.ts': ['EngineEvent'],
});

const LIVE = Object.freeze({
  'src/components/NativeOperations.tsx': ['NativeOperations', 'openFailures', 'NativeProgress'],
  'server/rx7800xt/gsq-rco-parity.mjs': ['QWEN4_GSQ_RCO_BUILDS', 'QWEN4_GGUF_BUILDS'],
  'server/rx7800xt/linux-rocm-telemetry.mjs': ['parseNvidiaSmiCsv', 'createLinuxRocmTelemetryReader'],
  'src/lib/drafting.ts': ['draftingChoices'],
  'src/lib/types.ts': ['Session', 'ModelVariant'],
});

test('dead wave-15 GUI declarations are gone while live neighbors remain', () => {
  for (const [rel, names] of Object.entries(DEAD)) {
    const src = read(rel);
    for (const name of names) {
      assert.doesNotMatch(src, new RegExp(`\\b${name}\\b`), `${rel} must not contain ${name}`);
    }
    for (const name of LIVE[rel]) {
      assert.match(src, new RegExp(`\\b${name}\\b`), `${rel} must keep ${name}`);
    }
  }
});

test('no app, host server, or test file references the wave-15 deleted declarations', () => {
  const allDead = [
    'NativeBenchmark', 'formatLocalDate', 'QWEN4_STRATA_BUILDS',
    'discoverNvidiaCards', 'Dflash2Support', 'EngineEvent',
  ];
  for (const dir of ['src', 'server', 'tests']) {
    for (const entry of readdirSync(new URL(dir, root), { recursive: true })) {
      if (typeof entry !== 'string' || !/\.(tsx?|mjs|js)$/.test(entry)) continue;
      const rel = dir + '/' + entry;
      if (rel === 'tests/dead-gui-exports-deletion-wave15.test.mjs'
        || rel === 'tests/benchmark-card.test.mjs') continue;
      const text = read(rel);
      for (const name of allDead) {
        assert.doesNotMatch(text, new RegExp(`\\b${name}\\b`), `${rel} must not reference ${name}`);
      }
    }
  }
});

test('modified RX 7800 XT server modules still import cleanly', async () => {
  const parity = await import('../server/rx7800xt/gsq-rco-parity.mjs');
  const telemetry = await import('../server/rx7800xt/linux-rocm-telemetry.mjs');
  assert.ok(Array.isArray(parity.QWEN4_GSQ_RCO_BUILDS));
  assert.equal(typeof telemetry.parseNvidiaSmiCsv, 'function');
  assert.equal(typeof telemetry.createLinuxRocmTelemetryReader, 'function');
});
