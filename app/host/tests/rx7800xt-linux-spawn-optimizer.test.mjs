import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  applyRx7800xtLinuxOptimizations,
  loadActiveLinuxPresetSafe,
} from '../server/rx7800xt/linux-spawn-optimizer.mjs';

function withTempDir(fn) {
  const dir = mkdtempSync(join(tmpdir(), 'strata-rx7800xt-spawn-opt-'));
  try {
    return fn(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

test('applies mandatory ROCm 10.2 env defaults and preset flags on Linux, and is idempotent', () => {
  const presetState = {
    version: 1,
    activePresetId: 'rx7800xt_balanced_262k',
    launchArgs: [
      '--mix', '/models/qwen.mix',
      '--ple-io', 'direct',
      '--kv', 'k5v4',
      '--max-ctx', '262144',
      '--drafter', 'dmtp5-partial',
      '--vision-mode', 'cpu',
      '--conversation-cache-mib', '512',
      '--serve',
    ],
  };

  const baseArgs = ['--model', '/models/qwen.gguf'];
  const baseEnv = {};

  const first = applyRx7800xtLinuxOptimizations({
    args: baseArgs,
    env: baseEnv,
    platform: 'linux',
    presetState,
  });

  // Inputs are never mutated
  assert.deepEqual(baseArgs, ['--model', '/models/qwen.gguf']);
  assert.deepEqual(baseEnv, {});

  assert.equal(first.appliedPresetId, 'rx7800xt_balanced_262k');
  assert.equal(first.env.STRATA_KV_FP8, '0');
  assert.equal(first.env.STRATA_NO_ARENA_THP, '1');
  assert.equal(first.env.STRATA_HC_Q8, '0');
  assert.equal(first.env.STRATA_HIP_VMM, '0');
  assert.deepEqual(first.injectedEnvKeys.sort(), [
    'STRATA_HC_Q8',
    'STRATA_HIP_VMM',
    'STRATA_KV_FP8',
    'STRATA_NO_ARENA_THP',
  ]);
  assert.deepEqual(first.injectedFlags, [
    '--kv',
    '--ple-io',
    '--vision-mode',
    '--conversation-cache-mib',
    '--drafter',
  ]);
  assert.deepEqual(first.args, [
    '--model', '/models/qwen.gguf',
    '--kv', 'k5v4',
    '--ple-io', 'direct',
    '--vision-mode', 'cpu',
    '--conversation-cache-mib', '512',
    '--drafter', 'dmtp5-partial',
  ]);

  // Second pass must be completely idempotent
  const second = applyRx7800xtLinuxOptimizations({
    args: first.args,
    env: first.env,
    platform: 'linux',
    presetState,
  });
  assert.deepEqual(second.args, first.args);
  assert.deepEqual(second.env, first.env);
  assert.deepEqual(second.injectedFlags, []);
  assert.deepEqual(second.injectedEnvKeys, []);
});

test('deduplicates existing CLI flags in both space-separated and equals forms', () => {
  const presetState = {
    activePresetId: 'rx7800xt_custom',
    launchArgs: [
      '--kv', 'k5v4',
      '--ple-io', 'direct',
      '--vision-mode', 'cpu',
      '--conversation-cache-mib', '1024',
      '--drafter', 'dmtp5-partial',
    ],
  };

  const result = applyRx7800xtLinuxOptimizations({
    args: [
      '--kv=int8',
      '--ple-io', 'mmap',
      '--vision-mode=off',
    ],
    env: {},
    platform: 'linux',
    presetState,
  });

  assert.deepEqual(result.injectedFlags, ['--conversation-cache-mib', '--drafter']);
  assert.deepEqual(result.args, [
    '--kv=int8',
    '--ple-io', 'mmap',
    '--vision-mode=off',
    '--conversation-cache-mib', '1024',
    '--drafter', 'dmtp5-partial',
  ]);
});

test('enforces STRATA_KV_FP8=0 unless STRATA_ALLOW_UNSAFE_FP8_KV=1 and never injects --kv fp8', () => {
  const unsafePreset = {
    activePresetId: 'unsafe_fp8_test',
    launchArgs: ['--kv', 'fp8', '--ple-io', 'direct'],
  };

  // Forced back to '0' when unsafe override flag is absent
  const forced = applyRx7800xtLinuxOptimizations({
    args: [],
    env: {
      STRATA_KV_FP8: '1',
      STRATA_NO_ARENA_THP: '0',
      STRATA_HC_Q8: '1',
      STRATA_HIP_VMM: '1',
    },
    platform: 'linux',
    presetState: unsafePreset,
  });
  assert.equal(forced.env.STRATA_KV_FP8, '0');
  assert.deepEqual(forced.injectedEnvKeys, ['STRATA_KV_FP8']);
  // Explicit user overrides for other keys are preserved
  assert.equal(forced.env.STRATA_NO_ARENA_THP, '0');
  assert.equal(forced.env.STRATA_HC_Q8, '1');
  assert.equal(forced.env.STRATA_HIP_VMM, '1');
  // --kv fp8 is never injected
  assert.deepEqual(forced.args, ['--ple-io', 'direct']);
  assert.deepEqual(forced.injectedFlags, ['--ple-io']);

  // Allowed when STRATA_ALLOW_UNSAFE_FP8_KV='1'
  const allowed = applyRx7800xtLinuxOptimizations({
    args: [],
    env: {
      STRATA_KV_FP8: '1',
      STRATA_ALLOW_UNSAFE_FP8_KV: '1',
    },
    platform: 'linux',
    presetState: unsafePreset,
  });
  assert.equal(allowed.env.STRATA_KV_FP8, '1');
  // Still never injects --kv fp8 from preset
  assert.deepEqual(allowed.args, ['--ple-io', 'direct']);
});

test('honors STRATA_RX7800XT_AUTO_OPT=0 opt-out and non-Linux platforms', () => {
  const presetState = {
    activePresetId: 'rx7800xt_balanced',
    launchArgs: ['--kv', 'k5v4', '--ple-io', 'direct'],
  };

  const optOut = applyRx7800xtLinuxOptimizations({
    args: ['--serve'],
    env: { STRATA_RX7800XT_AUTO_OPT: '0', STRATA_KV_FP8: '1' },
    platform: 'linux',
    presetState,
  });
  assert.deepEqual(optOut.args, ['--serve']);
  assert.equal(optOut.env.STRATA_KV_FP8, '1');
  assert.equal(optOut.appliedPresetId, null);
  assert.deepEqual(optOut.injectedFlags, []);
  assert.deepEqual(optOut.injectedEnvKeys, []);

  const win = applyRx7800xtLinuxOptimizations({
    args: ['--serve'],
    env: {},
    platform: 'win32',
    presetState,
  });
  assert.deepEqual(win.args, ['--serve']);
  assert.equal(win.env.STRATA_KV_FP8, undefined);
  assert.equal(win.appliedPresetId, null);
  assert.deepEqual(win.injectedFlags, []);
  assert.deepEqual(win.injectedEnvKeys, []);
});

test('loadActiveLinuxPresetSafe handles missing, corrupt, BOM-prefixed, and valid JSON files', () => {
  withTempDir((dir) => {
    const missingPath = join(dir, 'does-not-exist.json');
    assert.equal(loadActiveLinuxPresetSafe({ statePath: missingPath }), null);

    const corruptPath = join(dir, 'corrupt.json');
    writeFileSync(corruptPath, '{not valid json', 'utf8');
    assert.equal(loadActiveLinuxPresetSafe({ statePath: corruptPath }), null);

    const arrayPath = join(dir, 'array.json');
    writeFileSync(arrayPath, JSON.stringify(['--kv', 'k5v4']), 'utf8');
    assert.equal(loadActiveLinuxPresetSafe({ statePath: arrayPath }), null);

    const validPath = join(dir, 'rx7800xt-optimized-presets.json');
    const payload = {
      version: 1,
      activePresetId: 'rx7800xt_512k_single',
      osProfile: 'ubuntu_2404_display',
      launchArgs: ['--kv', 'k5v4', '--ple-io', 'direct'],
      effectiveConfig: {
        visionMode: 'cpu',
        conversationCacheMib: 256,
        drafter: 'dmtp5-partial',
      },
    };
    writeFileSync(validPath, '\uFEFF' + JSON.stringify(payload), 'utf8');

    const loaded = loadActiveLinuxPresetSafe({ statePath: validPath });
    assert.equal(loaded?.activePresetId, 'rx7800xt_512k_single');

    // End-to-end load via statePath in applyRx7800xtLinuxOptimizations (tests effectiveConfig fallback too)
    const applied = applyRx7800xtLinuxOptimizations({
      args: [],
      env: {},
      platform: 'linux',
      statePath: validPath,
    });
    assert.equal(applied.appliedPresetId, 'rx7800xt_512k_single');
    assert.deepEqual(applied.args, [
      '--kv', 'k5v4',
      '--ple-io', 'direct',
      '--vision-mode', 'cpu',
      '--conversation-cache-mib', '256',
      '--drafter', 'dmtp5-partial',
    ]);

    // Env override STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE
    const viaEnv = loadActiveLinuxPresetSafe({
      env: { STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE: validPath },
    });
    assert.equal(viaEnv?.activePresetId, 'rx7800xt_512k_single');
  });
});
