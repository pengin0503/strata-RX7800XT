/**
 * Track 9: Full Linux Desktop App E2E Optimization Flow Integration Test
 * (Ubuntu 24.04 + ROCm 10.2 + RX 7800 XT 16 GB).
 *
 * Pure Node ESM test using node:test and node:assert/strict.
 * Exercises createRx7800xtRouter end-to-end against a real temp state file
 * and a real temp model directory containing Qwen4, Muse Glimmer 1.5, and
 * NemoChonk Compact artifacts.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { createRx7800xtRouter } from '../server/rx7800xt/router.mjs';

function invokeRoute(
  handler,
  {
    method = 'GET',
    url = '/',
    body = undefined,
    remoteAddress = '127.0.0.1',
    headers = { host: '127.0.0.1:4321' },
  } = {},
) {
  return new Promise((resolve, reject) => {
    const req = {
      method,
      url,
      headers,
      socket: { remoteAddress },
      body,
      once() {},
      off() {},
      removeListener() {},
    };
    const res = {
      statusCode: 0,
      headers: {},
      headersSent: false,
      writableEnded: false,
      destroyed: false,
      closed: false,
      chunks: [],
      writeHead(status, hdrs = {}) {
        this.statusCode = status;
        this.headers = { ...hdrs };
        this.headersSent = true;
      },
      write(chunk) {
        this.chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
      },
      end(chunk) {
        if (chunk !== undefined) {
          this.chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk)));
        }
        this.writableEnded = true;
        this.closed = true;
        const raw = Buffer.concat(this.chunks).toString('utf8');
        let json = null;
        try {
          json = raw ? JSON.parse(raw) : null;
        } catch {
          // non-JSON response
        }
        resolve({ status: this.statusCode, headers: this.headers, raw, json });
      },
      once() {},
      off() {},
      removeListener() {},
    };
    Promise.resolve(handler(req, res)).catch(reject);
  });
}

function flagValue(args, flag) {
  const idx = args.indexOf(flag);
  if (idx === -1 || idx + 1 >= args.length) return undefined;
  return args[idx + 1];
}

function hasKvFp8(args, commandLine = '') {
  for (let i = 0; i < args.length - 1; i++) {
    if (args[i] === '--kv' && String(args[i + 1]).toLowerCase() === 'fp8') {
      return true;
    }
  }
  return /--kv\s+fp8\b/i.test(commandLine);
}

function createTempModelFixture() {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-rx7800xt-e2e-'));
  const modelsDir = path.join(tmpRoot, 'models');
  const statePath = path.join(tmpRoot, 'config', 'rx7800xt-optimized-presets.json');
  fs.mkdirSync(modelsDir, { recursive: true });

  const files = {
    qwen4Model: path.join(modelsDir, 'Qwen4-35B-A3B-k5v4-262k.mix1'),
    qwen4Ple: path.join(modelsDir, 'Qwen4-35B-A3B-ple.bin'),
    glimmerModel: path.join(modelsDir, 'Muse-Glimmer-1.5-30B.strata'),
    glimmerDrafter: path.join(modelsDir, 'muse-glimmer-1.5-dflash2.bin'),
    nemochonkModel: path.join(modelsDir, 'NemoChonk-Nano-95B-A7B-Compact.mix1'),
    nemochonkDrafter: path.join(modelsDir, 'nemochonk-dmtp5-partial.strata'),
  };

  for (const [label, filePath] of Object.entries(files)) {
    fs.writeFileSync(filePath, `stub:${label}\n`, 'utf8');
  }

  return { tmpRoot, modelsDir, statePath, files };
}

function makeUbuntuRocmPreflightPayload() {
  return {
    ok: true,
    platform: 'linux',
    status: 'READY',
    ttm: {
      available: true,
      sourcePath: '/sys/module/ttm/parameters/pages_limit',
      ttmPagesLimit: 8388608,
      ttmLimitBytes: 34359738368,
      ttmLimitGib: 32,
      pinnedRamCap85Bytes: 29205777612,
      pinnedRamCap85Gib: 27.2,
      status: 'OK',
    },
    vram: {
      available: true,
      card: 'card0',
      totalBytes: 17179869184,
      totalGib: 16,
      isRx7800xt16Gib: true,
      belowVisionGpuThreshold: true,
      visionThresholdGib: 22,
      recommendedVisionMode: 'cpu',
      status: 'OK',
    },
    cgroup: {
      available: true,
      version: 'v2',
      reclaimablePageCacheGib: 6.4,
      status: 'OK',
    },
    envChecks: {
      ok: true,
      status: 'OK',
      strataKvFp8: { expected: '0', actual: '0', ok: true },
      STRATA_KV_FP8: { expected: '0', actual: '0', ok: true },
      STRATA_NO_ARENA_THP: { expected: '1', actual: '1', ok: true },
    },
    rocm: {
      rocminfoAvailable: true,
      hipccAvailable: true,
      hipccVersion: '10.2',
      rocmVersion: '10.2',
      status: 'OK',
    },
    recommendationsJa: [],
  };
}

test('Track 9 E2E: full Ubuntu 24.04 + RX 7800 XT optimization flow persists across router restart and switches presets', async () => {
  const { tmpRoot, modelsDir, statePath, files } = createTempModelFixture();
  const reloadCalls = [];
  const linuxEnv = {
    STRATA_KV_FP8: '0',
    STRATA_NO_ARENA_THP: '1',
    STRATA_MODELS_DIR: modelsDir,
    STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE: statePath,
  };

  try {
    const routerA = createRx7800xtRouter({
      env: linuxEnv,
      platform: 'linux',
      optimizedPresetsStorePath: statePath,
      linuxPreflightCollector: () => makeUbuntuRocmPreflightPayload(),
      linuxModelDirsProvider: () => [modelsDir],
      engineReloadHook: async (payload) => {
        reloadCalls.push(payload);
        return { reloaded: true, reloadNote: 'mock-rocm-engine-reloaded' };
      },
    });

    // 1. GET /api/rx7800xt/linux-preflight
    const preflightRes = await invokeRoute(routerA, {
      method: 'GET',
      url: '/api/rx7800xt/linux-preflight',
    });
    assert.equal(preflightRes.status, 200);
    assert.equal(preflightRes.json.ok, true);
    assert.equal(preflightRes.json.status, 'READY');
    assert.equal(preflightRes.json.rocmVersion, '10.2');
    assert.equal(preflightRes.json.ttmPinnedPct, 85);
    assert.equal(preflightRes.json.ttmPinnedCapGib, 27.2);
    assert.equal(preflightRes.json.vramTotalGib, 16);
    assert.equal(preflightRes.json.kvFp8Disabled, true);
    assert.equal(preflightRes.json.cpuVisionVramGib, 0);

    // 2. GET /api/rx7800xt/linux-models?preset=qwen4_35b_k5v4_262k
    const modelsRes = await invokeRoute(routerA, {
      method: 'GET',
      url: '/api/rx7800xt/linux-models?preset=qwen4_35b_k5v4_262k',
    });
    assert.equal(modelsRes.status, 200);
    assert.equal(modelsRes.json.ok, true);
    assert.equal(modelsRes.json.presetId, 'qwen4_35b_k5v4_262k');
    assert.equal(modelsRes.json.models.length, 3);
    assert.equal(modelsRes.json.suggestedPaths.model, files.qwen4Model);
    assert.equal(modelsRes.json.suggestedPaths.ple, files.qwen4Ple);
    assert.equal(modelsRes.json.paths.modelPath, files.qwen4Model);
    assert.equal(modelsRes.json.paths.mixPath, files.qwen4Model);
    assert.equal(modelsRes.json.paths.plePath, files.qwen4Ple);

    // 3. POST /api/rx7800xt/optimized-presets/preview-cli (non-mutating)
    const previewRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/preview-cli',
      body: {
        presetId: 'qwen4_35b_k5v4_262k',
        osProfile: 'ubuntu_2404_display',
        paths: modelsRes.json.paths,
      },
    });
    assert.equal(previewRes.status, 200);
    assert.equal(previewRes.json.ok, true);
    assert.equal(previewRes.json.presetId, 'qwen4_35b_k5v4_262k');
    assert.equal(flagValue(previewRes.json.args, '--kv'), 'k5v4');
    assert.equal(flagValue(previewRes.json.args, '--vision-mode'), 'cpu');
    assert.equal(flagValue(previewRes.json.args, '--mix'), files.qwen4Model);
    assert.equal(flagValue(previewRes.json.args, '--ple'), files.qwen4Ple);
    assert.equal(hasKvFp8(previewRes.json.args, previewRes.json.commandLine), false);
    assert.equal(fs.existsSync(statePath), false, 'preview-cli must not create or mutate state file');

    // 4. POST /api/rx7800xt/optimized-presets/apply with reload: true
    const applyQwenRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/apply',
      body: {
        presetId: 'qwen4_35b_k5v4_262k',
        osProfile: 'ubuntu_2404_display',
        paths: modelsRes.json.paths,
        reload: true,
      },
    });
    assert.equal(applyQwenRes.status, 200);
    assert.equal(applyQwenRes.json.ok, true);
    assert.equal(applyQwenRes.json.activePresetId, 'qwen4_35b_k5v4_262k');
    assert.equal(applyQwenRes.json.osProfile, 'ubuntu_2404_display');
    assert.equal(applyQwenRes.json.reloaded, true);
    assert.equal(reloadCalls.length, 1);
    assert.equal(reloadCalls[0].reason, 'optimized_preset_apply');
    assert.equal(reloadCalls[0].flags.STRATA_KV_FP8, '0');
    assert.equal(flagValue(applyQwenRes.json.launchArgs, '--kv'), 'k5v4');
    assert.equal(flagValue(applyQwenRes.json.launchArgs, '--vision-mode'), 'cpu');
    assert.equal(hasKvFp8(applyQwenRes.json.launchArgs), false);

    assert.equal(fs.existsSync(statePath), true, 'apply must persist state to JSON');
    const persistedAfterApply = JSON.parse(fs.readFileSync(statePath, 'utf8'));
    assert.equal(persistedAfterApply.activePresetId, 'qwen4_35b_k5v4_262k');
    assert.equal(persistedAfterApply.osProfile, 'ubuntu_2404_display');
    assert.deepEqual(persistedAfterApply.paths, modelsRes.json.paths);
    assert.deepEqual(persistedAfterApply.launchArgs, applyQwenRes.json.launchArgs);
    assert.equal(persistedAfterApply.effectiveConfig.env.STRATA_KV_FP8, '0');

    // 5. Recreate a fresh router pointing at the same optimizedPresetsStorePath and verify restart persistence
    const routerB = createRx7800xtRouter({
      env: linuxEnv,
      platform: 'linux',
      optimizedPresetsStorePath: statePath,
      linuxModelDirsProvider: () => [modelsDir],
      engineReloadHook: async (payload) => {
        reloadCalls.push(payload);
        return { reloaded: true, reloadNote: 'mock-rocm-engine-reloaded-after-restart' };
      },
    });

    const statusAfterRestart = await invokeRoute(routerB, {
      method: 'GET',
      url: '/api/rx7800xt/optimized-presets',
    });
    assert.equal(statusAfterRestart.status, 200);
    assert.equal(statusAfterRestart.json.ok, true);
    assert.equal(statusAfterRestart.json.activePresetId, 'qwen4_35b_k5v4_262k');
    assert.equal(statusAfterRestart.json.osProfile, 'ubuntu_2404_display');
    assert.deepEqual(statusAfterRestart.json.launchArgs, applyQwenRes.json.launchArgs);
    assert.deepEqual(statusAfterRestart.json.paths, modelsRes.json.paths);
    assert.equal(statusAfterRestart.json.lastAppliedAt, applyQwenRes.json.lastAppliedAt);

    // 6. Switch preset to nemochonk_95b_compact_16gb_hybrid
    const nemoModelsRes = await invokeRoute(routerB, {
      method: 'GET',
      url: '/api/rx7800xt/linux-models?preset=nemochonk_95b_compact_16gb_hybrid',
    });
    assert.equal(nemoModelsRes.status, 200);
    assert.equal(nemoModelsRes.json.suggestedPaths.model, files.nemochonkModel);
    assert.equal(nemoModelsRes.json.suggestedPaths.drafter, files.nemochonkDrafter);

    const applyNemoRes = await invokeRoute(routerB, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/apply',
      body: {
        presetId: 'nemochonk_95b_compact_16gb_hybrid',
        osProfile: 'ubuntu_2404_display',
        paths: nemoModelsRes.json.paths,
        reload: true,
      },
    });
    assert.equal(applyNemoRes.status, 200);
    assert.equal(applyNemoRes.json.ok, true);
    assert.equal(applyNemoRes.json.activePresetId, 'nemochonk_95b_compact_16gb_hybrid');
    assert.equal(applyNemoRes.json.reloaded, true);
    assert.equal(reloadCalls.length, 2);
    assert.equal(flagValue(applyNemoRes.json.launchArgs, '--drafter'), 'dmtp5-partial');
    assert.equal(flagValue(applyNemoRes.json.launchArgs, '--vision-mode'), 'cpu');
    assert.equal(flagValue(applyNemoRes.json.launchArgs, '--kv'), 'k5v4');
    assert.equal(hasKvFp8(applyNemoRes.json.launchArgs), false);

    const persistedAfterSwitch = JSON.parse(fs.readFileSync(statePath, 'utf8'));
    assert.equal(persistedAfterSwitch.activePresetId, 'nemochonk_95b_compact_16gb_hybrid');
    assert.equal(flagValue(persistedAfterSwitch.launchArgs, '--drafter'), 'dmtp5-partial');
    assert.equal(flagValue(persistedAfterSwitch.launchArgs, '--vision-mode'), 'cpu');
    assert.deepEqual(persistedAfterSwitch.paths, nemoModelsRes.json.paths);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('Track 9 E2E: Muse Glimmer 1.5 discovery and CLI preview enforces cpu vision without mutating state', async () => {
  const { tmpRoot, modelsDir, statePath, files } = createTempModelFixture();

  try {
    const router = createRx7800xtRouter({
      env: {
        STRATA_KV_FP8: '0',
        STRATA_NO_ARENA_THP: '1',
        STRATA_MODELS_DIR: modelsDir,
        STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE: statePath,
      },
      platform: 'linux',
      optimizedPresetsStorePath: statePath,
      linuxModelDirsProvider: () => [modelsDir],
    });

    const modelsRes = await invokeRoute(router, {
      method: 'GET',
      url: '/api/rx7800xt/linux-models?preset=muse_glimmer_15_30b_dflash2_256k',
    });
    assert.equal(modelsRes.status, 200);
    assert.equal(modelsRes.json.suggestedPaths.model, files.glimmerModel);
    assert.equal(modelsRes.json.suggestedPaths.drafter, files.glimmerDrafter);

    const previewRes = await invokeRoute(router, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/preview-cli',
      body: {
        presetId: 'muse_glimmer_15_30b_dflash2_256k',
        osProfile: 'ubuntu_2404_display',
        paths: modelsRes.json.paths,
      },
    });
    assert.equal(previewRes.status, 200);
    assert.equal(flagValue(previewRes.json.args, '--drafter'), 'dflash2');
    assert.equal(flagValue(previewRes.json.args, '--vision-mode'), 'cpu');
    assert.equal(hasKvFp8(previewRes.json.args, previewRes.json.commandLine), false);
    assert.equal(fs.existsSync(statePath), false);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
