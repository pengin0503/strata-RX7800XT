import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_REPAIR_PRESET_ID,
  DEFAULT_OS_PROFILE,
  DEFAULT_MODEL_MOUNT_DIR,
  buildZeroCliDoctorReport,
  runZeroCliAutoRepair,
  buildSanitizedSupportBundle,
} from '../server/rx7800xt/zero-cli-doctor.mjs';

function makePresetStore({ activePresetId = DEFAULT_REPAIR_PRESET_ID, visionMode = 'cpu', presets = null } = {}) {
  const state = {
    activePresetId,
    osProfile: DEFAULT_OS_PROFILE,
    effectiveConfig: { visionMode },
    presets: presets ?? {
      [DEFAULT_REPAIR_PRESET_ID]: { id: DEFAULT_REPAIR_PRESET_ID },
      muse_glimmer_15_30b_dflash2_256k: { id: 'muse_glimmer_15_30b_dflash2_256k' },
    },
    appliedCalls: [],
  };

  return {
    state,
    getStatus() {
      return {
        activePresetId: state.activePresetId,
        osProfile: state.osProfile,
        presets: state.presets,
        effectiveConfig: { ...state.effectiveConfig },
      };
    },
    applyPreset({ presetId, osProfile, currentConfig }) {
      state.appliedCalls.push({ presetId, osProfile, currentConfig });
      state.activePresetId = presetId;
      state.osProfile = osProfile;
      state.effectiveConfig = { ...currentConfig };
      return this.getStatus();
    },
  };
}

function makeHealthyPreflight() {
  return {
    ok: true,
    platform: 'linux',
    status: 'READY',
    ttm: { available: true, ttmLimitGib: 32, pinnedRamCap85Gib: 27.2, status: 'OK' },
    vram: { available: true, totalGib: 16, belowVisionGpuThreshold: true, recommendedVisionMode: 'cpu', status: 'OK' },
    rocm: { rocminfoAvailable: true, hipccAvailable: true, rocmVersion: '10.2.0', status: 'OK' },
  };
}

test('buildZeroCliDoctorReport returns READY when all checks pass', async () => {
  const store = makePresetStore({ activePresetId: DEFAULT_REPAIR_PRESET_ID, visionMode: 'cpu' });
  const report = await buildZeroCliDoctorReport({
    workspaceRoot: '/tmp/workspace',
    env: {
      STRATA_KV_FP8: '0',
      STRATA_NO_ARENA_THP: '1',
      STRATA_RX7800XT_AUTO_OPT: '1',
    },
    preflightFn: async () => makeHealthyPreflight(),
    presetStore: store,
    discoverModelsFn: async () => [{ kind: 'model', name: 'qwen4.mix1', path: '/mnt/k-drive/Models/qwen4.mix1' }],
  });

  assert.equal(report.ok, true);
  assert.equal(report.overallStatus, 'READY');
  assert.equal(report.activePresetId, DEFAULT_REPAIR_PRESET_ID);
  assert.equal(report.discoveredModelCount, 1);
  assert.equal(typeof report.generatedAt, 'string');
  assert.ok(report.summaryJa.includes('READY'));
  assert.ok(report.checks.every((c) => c.status === 'ok'));
});

test('buildZeroCliDoctorReport detects STRATA_KV_FP8=1, forbidden env vars, low TTM, 0 models, and GPU vision', async () => {
  const store = makePresetStore({ activePresetId: 'corrupt_preset', visionMode: 'gpu' });
  const report = await buildZeroCliDoctorReport({
    workspaceRoot: '/tmp/workspace',
    env: {
      STRATA_KV_FP8: '1',
      GPU_MAX_HW_QUEUES: '1',
      HSA_OVERRIDE_GFX_VERSION: '11.0.0',
    },
    preflightFn: async () => ({
      ok: false,
      status: 'WARN',
      ttm: { available: true, ttmLimitGib: 12, pinnedRamCap85Gib: 10.2, status: 'WARN' },
      vram: { available: true, totalGib: 16, belowVisionGpuThreshold: true, recommendedVisionMode: 'cpu', status: 'OK' },
      rocm: { rocminfoAvailable: true, hipccAvailable: true, rocmVersion: '10.2.0', status: 'OK' },
    }),
    presetStore: store,
    discoverModelsFn: async () => [],
  });

  assert.equal(report.ok, false);
  assert.equal(report.overallStatus, 'ERROR');
  assert.equal(report.discoveredModelCount, 0);

  const byId = new Map(report.checks.map((c) => [c.id, c]));
  assert.equal(byId.get('kv_fp8_invariant')?.status, 'error');
  assert.equal(byId.get('kv_fp8_invariant')?.fixActionId, 'enforce_env');
  assert.equal(byId.get('forbidden_env_vars')?.status, 'error');
  assert.equal(byId.get('forbidden_env_vars')?.fixActionId, 'enforce_env');
  assert.equal(byId.get('rocm_ttm_85')?.status, 'warn');
  assert.equal(byId.get('rocm_ttm_85')?.fixActionId, 'fix_ttm');
  assert.equal(byId.get('active_preset_valid')?.status, 'error');
  assert.equal(byId.get('active_preset_valid')?.fixActionId, 'auto_repair_preset');
  assert.equal(byId.get('discovered_models')?.status, 'warn');
  assert.equal(byId.get('discovered_models')?.fixActionId, 'add_model_dir');
  assert.equal(byId.get('cpu_vision_enforcement')?.status, 'error');
  assert.equal(byId.get('cpu_vision_enforcement')?.fixActionId, 'auto_repair_preset');
});

test('runZeroCliAutoRepair recovers preset, env invariants, forbidden keys, and registers /mnt/k-drive/Models', async () => {
  const store = makePresetStore({ activePresetId: 'broken_id', visionMode: 'gpu' });
  const registeredDirs = [];
  const settingsStore = {
    addModelDir(dir) {
      registeredDirs.push(dir);
      return true;
    },
  };

  const result = await runZeroCliAutoRepair({
    workspaceRoot: '/tmp/workspace',
    env: {
      STRATA_KV_FP8: '1',
      GPU_MAX_HW_QUEUES: '2',
      HSA_OVERRIDE_GFX_VERSION: '11.0.0',
      STRATA_VISION_MODE: 'gpu',
    },
    presetStore: store,
    settingsStore,
    preflightFn: async () => makeHealthyPreflight(),
    discoverModelsFn: async ({ env }) => {
      if (String(env.STRATA_EXTRA_MODEL_DIRS || '').includes(DEFAULT_MODEL_MOUNT_DIR)) {
        return [{ kind: 'model', name: 'qwen4.mix1', path: `${DEFAULT_MODEL_MOUNT_DIR}/qwen4.mix1` }];
      }
      return [];
    },
    fsApi: {
      existsSync: (p) => p === DEFAULT_MODEL_MOUNT_DIR,
    },
  });

  assert.equal(result.ok, true);
  assert.ok(result.actionsTakenJa.length >= 5);
  assert.equal(store.state.activePresetId, DEFAULT_REPAIR_PRESET_ID);
  assert.equal(store.state.osProfile, DEFAULT_OS_PROFILE);
  assert.equal(store.state.effectiveConfig.visionMode, 'cpu');
  assert.deepEqual(registeredDirs, [DEFAULT_MODEL_MOUNT_DIR]);

  assert.equal(result.reportAfter.ok, true);
  assert.equal(result.reportAfter.overallStatus, 'READY');
  assert.equal(result.reportAfter.discoveredModelCount, 1);
  assert.equal(result.reportAfter.effectiveEnvSummary.STRATA_KV_FP8, '0');
  assert.equal(result.reportAfter.effectiveEnvSummary.STRATA_NO_ARENA_THP, '1');
  assert.equal(result.reportAfter.effectiveEnvSummary.STRATA_RX7800XT_AUTO_OPT, '1');
  assert.deepEqual(result.reportAfter.effectiveEnvSummary.forbiddenEnvVarsDetected, []);
});

test('buildSanitizedSupportBundle redacts secrets, non-allowlisted env vars, and home usernames', () => {
  const bundle = buildSanitizedSupportBundle({
    report: {
      overallStatus: 'WARN',
      summaryJa: 'log at /home/pengin/strata/run.log with Bearer supersecretjwt12345',
      effectiveEnv: {
        STRATA_KV_FP8: '0',
        ROCM_PATH: '/opt/rocm',
        HIP_VISIBLE_DEVICES: '0',
        HSA_ENABLE_SDMA: '0',
        WEBKIT_DISABLE_COMPOSITING_MODE: '1',
        OPENAI_API_KEY: 'sk-1234567890abcdefghijklmnop',
        GITHUB_TOKEN: 'ghp_1234567890abcdefghijklmnop',
        HOME: '/home/pengin',
        USER: 'pengin',
      },
    },
    presetStatus: {
      statePath: '/home/pengin/.config/strata/rx7800xt-optimized-presets.json',
      apiToken: 'must-be-redacted',
    },
    jobsSummary: {
      lastError: 'failed reading /Users/alice/models/foo.gguf',
    },
  });

  const json = JSON.stringify(bundle);
  assert.equal(json.includes('sk-1234567890'), false);
  assert.equal(json.includes('ghp_1234567890'), false);
  assert.equal(json.includes('supersecretjwt12345'), false);
  assert.equal(json.includes('must-be-redacted'), false);
  assert.equal(json.includes('/home/pengin'), false);
  assert.equal(json.includes('/Users/alice'), false);

  assert.equal(bundle.report.effectiveEnv.STRATA_KV_FP8, '0');
  assert.equal(bundle.report.effectiveEnv.ROCM_PATH, '/opt/rocm');
  assert.equal(bundle.report.effectiveEnv.HIP_VISIBLE_DEVICES, '0');
  assert.equal(bundle.report.effectiveEnv.HSA_ENABLE_SDMA, '0');
  assert.equal(bundle.report.effectiveEnv.WEBKIT_DISABLE_COMPOSITING_MODE, '1');
  assert.equal(bundle.report.effectiveEnv.OPENAI_API_KEY, undefined);
  assert.equal(bundle.report.effectiveEnv.GITHUB_TOKEN, undefined);
  assert.equal(bundle.report.effectiveEnv.HOME, undefined);
  assert.equal(bundle.report.effectiveEnv.USER, undefined);
  assert.equal(bundle.presetStatus.apiToken, '<REDACTED>');
  assert.ok(bundle.presetStatus.statePath.includes('/home/<USER>/'));
  assert.ok(bundle.jobsSummary.lastError.includes('/Users/<USER>/'));
});
