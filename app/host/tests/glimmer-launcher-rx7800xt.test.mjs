import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS,
  buildGlimmerLinuxLaunchEnv,
  createGlimmerLauncher,
  discoverGlimmerAssets,
  selectPreferredGlimmerModel,
} from '../server/glimmer-launcher.mjs';

test('exports expected symbols and frozen RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS', () => {
  assert.equal(typeof createGlimmerLauncher, 'function');
  assert.equal(typeof buildGlimmerLinuxLaunchEnv, 'function');
  assert.equal(Object.isFrozen(RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS), true);
  assert.deepEqual(RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS, {
    STRATA_KV_FP8: '0',
    STRATA_NO_ARENA_THP: '1',
    STRATA_GLIMMER_FUSED_LORA16: '1',
    STRATA_GLIMMER_IQ3_NOBANK: '1',
    STRATA_GLIMMER_LMHEAD_BN: '64',
    STRATA_GLIMMER_KV_ROTG4: '1',
    STRATA_REASONING_GUARD: '1',
    STRATA_REASONING_GUARD_RESERVE: '384',
  });
});

test('injects all RX 7800 XT defaults on Linux without mutating baseEnv', () => {
  const baseEnv = {
    PATH: '/usr/bin',
    STRATA_DRIVE_TEMP: '1',
    GPU_MAX_HW_QUEUES: '4',
    HSA_OVERRIDE_GFX_VERSION: '11.0.0',
  };
  const env = buildGlimmerLinuxLaunchEnv(baseEnv, { platform: 'linux', autoOpt: true });

  // Defaults injected
  for (const [k, v] of Object.entries(RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS)) {
    assert.equal(env[k], v, `expected ${k}=${v}`);
  }

  // Conflicting legacy vars removed
  assert.equal('STRATA_DRIVE_TEMP' in env, false);
  assert.equal('GPU_MAX_HW_QUEUES' in env, false);
  assert.equal('HSA_OVERRIDE_GFX_VERSION' in env, false);

  // ROCm library paths prepended
  assert.equal(env.LD_LIBRARY_PATH, '/opt/rocm/lib:/opt/rocm/core-10.2/lib');

  // baseEnv not mutated
  assert.equal(baseEnv.STRATA_DRIVE_TEMP, '1');
  assert.equal(baseEnv.STRATA_NO_ARENA_THP, undefined);
});

test('preserves explicit caller overrides while forcing STRATA_KV_FP8=0 on Linux', () => {
  const baseEnv = {
    LD_LIBRARY_PATH: '/custom/lib',
    STRATA_KV_FP8: '1',
    STRATA_NO_ARENA_THP: '0',
    STRATA_GLIMMER_FUSED_LORA16: '0',
    STRATA_GLIMMER_IQ3_NOBANK: '0',
    STRATA_GLIMMER_LMHEAD_BN: '128',
  };
  const env = buildGlimmerLinuxLaunchEnv(baseEnv, { platform: 'linux', autoOpt: true });

  // STRATA_KV_FP8 invariant enforced
  assert.equal(env.STRATA_KV_FP8, '0');

  // Explicit caller values preserved
  assert.equal(env.STRATA_NO_ARENA_THP, '0');
  assert.equal(env.STRATA_GLIMMER_FUSED_LORA16, '0');
  assert.equal(env.STRATA_GLIMMER_IQ3_NOBANK, '0');
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, '128');

  // Existing LD_LIBRARY_PATH retained after ROCm libs
  assert.equal(env.LD_LIBRARY_PATH, '/opt/rocm/lib:/opt/rocm/core-10.2/lib:/custom/lib');
});

test('fills empty-string env values with Linux defaults while still forcing STRATA_KV_FP8=0', () => {
  const env = buildGlimmerLinuxLaunchEnv(
    {
      STRATA_KV_FP8: '1',
      STRATA_GLIMMER_LMHEAD_BN: '',
    },
    { platform: 'linux', autoOpt: true },
  );
  assert.equal(env.STRATA_KV_FP8, '0');
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, '64');
  assert.equal(env.STRATA_NO_ARENA_THP, '1');
});

test('autoOpt=false skips default injection on Linux but still enforces STRATA_KV_FP8=0', () => {
  const env = buildGlimmerLinuxLaunchEnv(
    { STRATA_KV_FP8: '1' },
    { platform: 'linux', autoOpt: false },
  );
  assert.equal(env.STRATA_KV_FP8, '0');
  assert.equal(env.STRATA_NO_ARENA_THP, undefined);
  assert.equal(env.STRATA_GLIMMER_FUSED_LORA16, undefined);
  assert.equal(env.STRATA_GLIMMER_IQ3_NOBANK, undefined);
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, undefined);
});

test('non-Linux platforms do not inject RX 7800 XT Linux defaults', () => {
  const env = buildGlimmerLinuxLaunchEnv(
    { STRATA_KV_FP8: '1' },
    { platform: 'win32', autoOpt: true },
  );
  assert.equal(env.STRATA_KV_FP8, '1');
  assert.equal(env.STRATA_NO_ARENA_THP, undefined);
  assert.equal(env.STRATA_GLIMMER_FUSED_LORA16, undefined);
  assert.equal(env.STRATA_GLIMMER_IQ3_NOBANK, undefined);
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, undefined);
});

test('createGlimmerLauncher exposes expected API surface', () => {
  const launcher = createGlimmerLauncher({ rootDir: '/tmp/nonexistent-strata' });
  assert.equal(typeof launcher.status, 'function');
  assert.equal(typeof launcher.start, 'function');
  assert.equal(typeof launcher.stop, 'function');
  assert.equal(typeof launcher.updateLoraScale, 'function');
  assert.equal(typeof launcher.basename, 'function');
});

test('discoverGlimmerAssets prefers KLDQ-v4 MCKP-IQ3_S base model and v1.5 DFlash-2 drafter', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-glimmer-assets-'));
  try {
    mkdirSync(join(dir, 'KLDQ-v4'), { recursive: true });
    const kldqPath = join(dir, 'KLDQ-v4', 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf');
    const q4kmPath = join(dir, 'KLDQ-v4', 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf');
    const dfPath = join(dir, 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf');
    const loraPath = join(dir, 'Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf');
    writeFileSync(kldqPath, 'stub');
    writeFileSync(q4kmPath, 'stub');
    writeFileSync(dfPath, 'stub');
    writeFileSync(loraPath, 'stub');
    const assets = discoverGlimmerAssets(dir);
    assert.equal(assets.baseModel, kldqPath);
    assert.equal(assets.baseModels.length, 2);
    assert.equal(assets.baseModels[0].path, kldqPath);
    assert.equal(assets.baseModels[0].quant, 'IQ3_S');
    assert.equal(assets.baseModels[1].path, q4kmPath);
    assert.equal(assets.baseModels[1].quant, 'Q4_K_M');
    assert.equal(assets.dflashModel, dfPath);
    assert.equal(assets.loras.length, 1);
    assert.equal(assets.loras[0].path, loraPath);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('selectPreferredGlimmerModel auto-prioritizes Q4_K_M on 2-GPU and IQ3_S on 1-GPU or gpu2=off', () => {
  const iq3Path = '/models/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf';
  const q4Path = '/models/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf';
  const baseModels = [
    { name: 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S', path: iq3Path, quant: 'IQ3_S', sizeGib: 11.49 },
    { name: 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M', path: q4Path, quant: 'Q4_K_M', sizeGib: 15.77 },
  ];
  const rtx3060 = { available: true, name: 'NVIDIA GeForce RTX 3060', totalMib: 12288, freeMib: 12157 };

  // 2-GPU active (auto / cuda) -> auto-prioritize Q4_K_M
  const p2Auto = selectPreferredGlimmerModel(baseModels, { secondaryGpu: rtx3060, gpu2Mode: 'auto' });
  assert.equal(p2Auto.path, q4Path);
  assert.equal(p2Auto.quant, 'Q4_K_M');
  assert.equal(p2Auto.reason, '2gpu_auto_q4_k_m');
  assert.equal(p2Auto.dualGpuActive, true);

  const p2Cuda = selectPreferredGlimmerModel(baseModels, { secondaryGpu: rtx3060, gpu2Mode: 'cuda' });
  assert.equal(p2Cuda.path, q4Path);
  assert.equal(p2Cuda.dualGpuActive, true);

  // User turns 2nd GPU off -> reverts to 1-GPU IQ3_S recommendation
  const p2Off = selectPreferredGlimmerModel(baseModels, { secondaryGpu: rtx3060, gpu2Mode: 'off' });
  assert.equal(p2Off.path, iq3Path);
  assert.equal(p2Off.quant, 'IQ3_S');
  assert.equal(p2Off.reason, '1gpu_auto_iq3_s');
  assert.equal(p2Off.dualGpuActive, false);

  // Single-GPU system (no secondary GPU) -> IQ3_S recommendation
  const p1 = selectPreferredGlimmerModel(baseModels, { secondaryGpu: null, gpu2Mode: 'auto' });
  assert.equal(p1.path, iq3Path);
  assert.equal(p1.quant, 'IQ3_S');
  assert.equal(p1.dualGpuActive, false);
});

test('discoverGlimmerAssets detects both INT4-Q4_K and Q8_0 DFlash-2 drafters', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-glimmer-df2-'));
  try {
    const dfQ4 = join(dir, 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf');
    const dfQ8 = join(dir, 'dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf');
    writeFileSync(dfQ4, 'q4');
    writeFileSync(dfQ8, 'q8');
    const assets = discoverGlimmerAssets(dir);
    assert.equal(assets.dflashModel, dfQ4);
    assert.equal(assets.dflashModels.length, 2);
    assert.equal(assets.dflashModels[0].path, dfQ4);
    assert.equal(assets.dflashModels[1].path, dfQ8);
    assert.equal(assets.dflashModels[1].quant, 'Q8_0');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
