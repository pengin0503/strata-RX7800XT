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
