import test from 'node:test';
import assert from 'node:assert/strict';
import {
  resolveVisionMode,
  VISION_MODE_VALUES,
  DISCRETE_CPU_VISION_MAX_VRAM_GIB,
  DISCRETE_GPU_VISION_MIN_VRAM_GIB,
  GPU_VISION_ESTIMATED_VRAM_GIB,
  CPU_VISION_ESTIMATED_VRAM_GIB,
  routeVisionRequest,
  createVisionRouter,
  evaluateStrataNativeVisionPolicy,
  stripNativeStrataVisionArgs,
  hasNativeStrataVisionArg,
  buildNoVisionRetryPlan,
  cleanWinRtOcrJapanese,
  computeGarbageRatio,
} from '../server/rx7800xt/vision-router.mjs';
import { KNOWN_KEYS, checkRunConfig } from '../server/run-config-check.mjs';

test('resolveVisionMode auto-routes <22 GiB discrete cards (including RX 7800 XT 16 GB) to CPU (0.00 GiB VRAM)', () => {
  assert.deepEqual(VISION_MODE_VALUES, ['auto', 'cpu', 'gpu']);
  assert.equal(DISCRETE_CPU_VISION_MAX_VRAM_GIB, 22);
  assert.equal(DISCRETE_GPU_VISION_MIN_VRAM_GIB, 24);
  assert.equal(CPU_VISION_ESTIMATED_VRAM_GIB, 0);
  assert.equal(GPU_VISION_ESTIMATED_VRAM_GIB, 1.75);

  const rx7800 = resolveVisionMode({ vramGib: 16, unifiedMemory: false, requestedMode: 'auto' });
  assert.equal(rx7800.mode, 'cpu');
  assert.equal(rx7800.gpu, false);
  assert.equal(rx7800.estimatedVramGib, 0);
  assert.equal(rx7800.overridden, false);
  assert.equal(rx7800.reason, 'auto_discrete_under_22gib_cpu');

  const discrete20 = resolveVisionMode({ vramGib: 20, unifiedMemory: false });
  assert.equal(discrete20.mode, 'cpu');
  assert.equal(discrete20.estimatedVramGib, 0);

  const discrete22 = resolveVisionMode({ vramGib: 22, unifiedMemory: false, requestedMode: 'auto' });
  assert.equal(discrete22.mode, 'cpu');
  assert.equal(discrete22.reason, 'auto_discrete_conservative_cpu');
});

test('resolveVisionMode auto-routes >=24 GiB discrete and unified-memory hosts to GPU (1.75 GiB VRAM)', () => {
  const rx7900xtx = resolveVisionMode({ vramGib: 24, unifiedMemory: false, requestedMode: 'auto' });
  assert.equal(rx7900xtx.mode, 'gpu');
  assert.equal(rx7900xtx.gpu, true);
  assert.equal(rx7900xtx.estimatedVramGib, 1.75);
  assert.equal(rx7900xtx.reason, 'auto_discrete_24gib_plus_gpu');

  const uma = resolveVisionMode({ vramGib: 16, unifiedMemory: true, requestedMode: 'auto' });
  assert.equal(uma.mode, 'gpu');
  assert.equal(uma.gpu, true);
  assert.equal(uma.estimatedVramGib, 1.75);
  assert.equal(uma.reason, 'auto_unified_memory_gpu');
});

test('resolveVisionMode honors explicit cpu/gpu overrides regardless of VRAM', () => {
  const forcedGpu = resolveVisionMode({ vramGib: 16, unifiedMemory: false, requestedMode: 'gpu' });
  assert.equal(forcedGpu.mode, 'gpu');
  assert.equal(forcedGpu.overridden, true);
  assert.equal(forcedGpu.estimatedVramGib, 1.75);

  const forcedCpu = resolveVisionMode({ vramGib: 48, unifiedMemory: true, requestedMode: 'CPU' });
  assert.equal(forcedCpu.mode, 'cpu');
  assert.equal(forcedCpu.overridden, true);
  assert.equal(forcedCpu.estimatedVramGib, 0);

  const invalid = resolveVisionMode({ vramGib: 32, unifiedMemory: false, requestedMode: 'turbo' });
  assert.equal(invalid.mode, 'cpu');
  assert.equal(invalid.reason, 'invalid_mode_fallback_cpu');
});

test('existing vision-router.mjs exports remain intact', () => {
  assert.equal(typeof routeVisionRequest, 'function');
  assert.equal(typeof createVisionRouter, 'function');
  assert.equal(typeof evaluateStrataNativeVisionPolicy, 'function');
  assert.equal(typeof stripNativeStrataVisionArgs, 'function');
  assert.equal(typeof hasNativeStrataVisionArg, 'function');
  assert.equal(typeof buildNoVisionRetryPlan, 'function');
  assert.equal(typeof cleanWinRtOcrJapanese, 'function');
  assert.equal(typeof computeGarbageRatio, 'function');
});

test('run-config-check accepts Strata 0.2.36 NemoChonk + Track F keys and enforces value validation (#10326)', () => {
  const expectedKeys = [
    'family',
    'nemochonk_plan',
    'nemochonk_vision_ram_gib',
    'nemochonk_tier',
    'nemochonk_dmtp5',
    'nemochonk_vision',
    'nemochonk_vision_device',
    'vision_device',
    'vision_mode',
    'conversation_cache_mib',
  ];
  for (const key of expectedKeys) {
    assert.ok(KNOWN_KEYS.has(key), `KNOWN_KEYS missing ${key}`);
  }

  const valid = JSON.stringify({
    family: 'nemochonk',
    nemochonk_plan: { tier: 'hybrid', tier_mode: 'B' },
    nemochonk_vision_ram_gib: 1.62,
    nemochonk_tier: 'hybrid',
    vision_device: 'gpu',
    vision_mode: 'auto',
    conversation_cache_mib: 2048,
    exe: 'component:strata-nemochonk',
    arch: 'nemochonk',
    args: ['--model', 'NemoChonk-Nano-95B-A7B-Compact.strata', '--ctx', '131072'],
    port: 8080,
  }, null, 2);
  assert.deepEqual(checkRunConfig(valid), { ok: true, issues: [] });

  assert.equal(checkRunConfig(JSON.stringify({ vision_device: 'auto' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ nemochonk_vision_device: 'tpu' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ vision_mode: 'invalid' })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ conversation_cache_mib: -1 })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ conversation_cache_mib: 12.5 })).ok, false);
  assert.equal(checkRunConfig(JSON.stringify({ conversation_cache_mib: 0 })).ok, true);
  assert.equal(checkRunConfig(JSON.stringify({ nemochonk_vision_ram_gib: -1 })).ok, false);
});
