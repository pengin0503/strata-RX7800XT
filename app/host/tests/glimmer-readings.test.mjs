import test from 'node:test';
import assert from 'node:assert/strict';
import { glimmerMemory } from '../src/lib/glimmer-readings.ts';

test('Glimmer separates the two memory pools and keeps actual zero usage', () => {
  const live = { vram_total_mib: 16384, vram_free_mib: 4096, gpu2: {
    enabled: true, name: 'RTX 3060', vram_used_mib: 0, vram_total_mib: 12288,
  }};
  assert.deepEqual(glimmerMemory(live), [
    { name: 'RX 7800 XT', used: 12288, total: 16384 },
    { name: 'RTX 3060', used: 0, total: 12288 },
  ]);
  live.gpu2.enabled = false;
  assert.equal(glimmerMemory(live).length, 1);
});

test('missing and inconsistent telemetry is not presented as zero', () => {
  assert.deepEqual(glimmerMemory({
    vram_total_mib: 16384, vram_free_mib: 17000, gpu2: { enabled: true },
  }), [
    { name: 'RX 7800 XT', used: null, total: 16384 },
    { name: 'GPU 2', used: null, total: null },
  ]);
  assert.equal(glimmerMemory({vram_total_mib: 0, vram_free_mib: 0})[0].used, null);
  assert.equal(glimmerMemory({gpu2: { enabled: true, vram_used_mib: NaN }})[1].used, null);
});

import { launchFailureMessage, launchSettings, matchesLocalModel } from '../src/lib/local-launch.ts';

test('restore only supported local launch choices and keep compression opt-in', () => {
  const defaults = launchSettings(null);
  assert.equal(defaults.compressedKv, false);
  assert.deepEqual(launchSettings('{'), defaults);
  assert.deepEqual(launchSettings('{"dual":-1,"gpu2":"unknown","compressedKv":"false","preset":"invalid"}'), defaults);
  const saved = launchSettings('{"single":32768,"dual":262144,"gpu2":"off","compressedKv":true,"dflash2":false,"preset":"code"}');
  assert.deepEqual(saved.contexts, { single: 32768, dual: 262144 });
  assert.equal(saved.gpu2, 'off');
  assert.equal(saved.compressedKv, true);
  assert.equal(saved.dflash2, false);
  assert.equal(saved.preset, 'code');
});

test('model search accepts spaced names, reordered terms and compact quantization names', () => {
  const matches = query => matchesLocalModel('Muse-Glimmer-1.5-30B.gguf', 'Q4_K_M', 'muse-glimmer', query);
  assert.ok(matches('Muse Glimmer 1.5'));
  assert.ok(matches('q4km muse'));
  assert.ok(!matches('glimmer IQ3'));
});

test('local launch diagnostics distinguish GPU exhaustion from ordinary telemetry', () => {
  const log = 'Loading shard 1 of 2\nVRAM alloc failed at layer 14: Allocation exceeds RX 7800 XT hard 0-swap VRAM cap';
  assert.match(launchFailureMessage(log, 'glimmer'), /メモリが不足.*コンテキスト長/);
  assert.match(launchFailureMessage('hipErrorOutOfMemory', 'swift'), /DFlash-2/);
  assert.match(launchFailureMessage('out of memory', 'llama'), /コンテキスト長/);
  assert.doesNotMatch(launchFailureMessage('VRAM free: 4096 MiB\nexited early'), /不足/);
});

test('local launch diagnostics give engine-specific recovery and keep raw paths in details', () => {
  assert.match(launchFailureMessage('llama-server missing at /tmp/test'), /STRATA_LLAMA_SERVER_BIN/);
  assert.match(launchFailureMessage('Swift の起動に必要なファイルがありません。'), /Swift/);
  assert.match(launchFailureMessage('KFD kernels missing in /tmp/test'), /カーネル/);
  assert.match(launchFailureMessage('The first shard is missing or invalid.'), /分割ファイル/);
  assert.doesNotMatch(launchFailureMessage('ENOENT: /home/user/a.gguf'), /home/);
});
