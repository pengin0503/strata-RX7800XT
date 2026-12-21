/**
 * Track 10: Zero-CLI Desktop App E2E Flow Test Suite
 * (Ubuntu 24.04.5 LTS + ROCm 10.2 + RX 7800 XT 16 GB).
 *
 * Pure Node ESM test using node:test and node:assert/strict.
 * Exercises createRx7800xtRouter end-to-end across all Zero-CLI workflows
 * using injected mock executors (execFileImpl, spawnImpl, preflightFn) and
 * an isolated temporary workspace.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { PassThrough } from 'node:stream';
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
          // non-JSON response (e.g., plain text or download bundle)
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
  if (!Array.isArray(args)) return undefined;
  const idx = args.indexOf(flag);
  if (idx === -1 || idx + 1 >= args.length) return undefined;
  return args[idx + 1];
}

function hasKvFp8(args, commandLine = '') {
  if (Array.isArray(args)) {
    for (let i = 0; i < args.length - 1; i++) {
      if (args[i] === '--kv' && String(args[i + 1]).toLowerCase() === 'fp8') {
        return true;
      }
    }
  }
  return /--kv\s+fp8\b/i.test(String(commandLine));
}

function createZeroCliFixture() {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'strata-rx7800xt-zero-cli-'));
  const defaultModelsDir = path.join(tmpRoot, 'models-default');
  const customModelsDir = path.join(tmpRoot, 'models-custom');
  const configDir = path.join(tmpRoot, 'config');
  const autostartDir = path.join(configDir, 'autostart');
  const jobsDir = path.join(tmpRoot, 'jobs');
  const statePath = path.join(configDir, 'rx7800xt-optimized-presets.json');
  const settingsPath = path.join(configDir, 'rx7800xt-zero-cli-settings.json');
  const desktopFilePath = path.join(autostartDir, 'strata-rx7800xt.desktop');

  fs.mkdirSync(defaultModelsDir, { recursive: true });
  fs.mkdirSync(customModelsDir, { recursive: true });
  fs.mkdirSync(autostartDir, { recursive: true });
  fs.mkdirSync(jobsDir, { recursive: true });

  const customFiles = {
    qwen4Model: path.join(customModelsDir, 'Qwen4-35B-A3B-k5v4-262k.mix1'),
    qwen4Ple: path.join(customModelsDir, 'Qwen4-35B-A3B-ple.bin'),
    glimmerModel: path.join(customModelsDir, 'Muse-Glimmer-1.5-30B.strata'),
    glimmerDrafter: path.join(customModelsDir, 'muse-glimmer-1.5-dflash2.bin'),
  };
  for (const [label, filePath] of Object.entries(customFiles)) {
    fs.writeFileSync(filePath, `stub:${label}\n`, 'utf8');
  }

  return {
    tmpRoot,
    defaultModelsDir,
    customModelsDir,
    configDir,
    autostartDir,
    jobsDir,
    statePath,
    settingsPath,
    desktopFilePath,
    customFiles,
  };
}

function makeMockPreflightPayload({ ttmPct = 85, ttmPages = 7130316 } = {}) {
  return {
    ok: true,
    platform: 'linux',
    status: ttmPct >= 85 ? 'READY' : 'WARN',
    ttm: {
      available: true,
      sourcePath: '/sys/module/ttm/parameters/pages_limit',
      ttmPagesLimit: ttmPages,
      ttmLimitBytes: ttmPages * 4096,
      ttmLimitGib: Number(((ttmPages * 4096) / (1024 ** 3)).toFixed(2)),
      pinnedRamCap85Bytes: Math.floor(32 * (1024 ** 3) * (ttmPct / 100)),
      pinnedRamCap85Gib: Number((32 * (ttmPct / 100)).toFixed(1)),
      ttmPinnedPct: ttmPct,
      status: ttmPct >= 85 ? 'OK' : 'WARN',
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

function createMockExecFile({ customModelsDir, execCalls }) {
  return function execFileImpl(cmd, args = [], opts = {}, callback) {
    const cb = typeof opts === 'function' ? opts : callback;
    const resolvedOpts = typeof opts === 'function' ? {} : (opts ?? {});
    execCalls.push({ cmd, args: [...args], env: resolvedOpts.env ? { ...resolvedOpts.env } : {} });

    let stdout = '';
    const cmdName = path.basename(String(cmd));
    if (cmdName === 'zenity' || cmdName === 'kdialog') {
      stdout = `${customModelsDir}\n`;
    } else if (cmdName === 'pkexec') {
      stdout = 'TTM_PAGES_LIMIT_SET=7130316 (85%)\n';
    } else {
      stdout = 'ok\n';
    }

    if (typeof cb === 'function') {
      queueMicrotask(() => cb(null, stdout, ''));
      return { kill() {} };
    }
    return Promise.resolve({ stdout, stderr: '' });
  };
}

function createMockSpawn({ spawnCalls }) {
  return function spawnImpl(cmd, args = [], opts = {}) {
    spawnCalls.push({
      cmd,
      args: [...args],
      env: opts?.env ? { ...opts.env } : {},
      cwd: opts?.cwd ?? null,
    });

    const child = new EventEmitter();
    child.pid = 40000 + spawnCalls.length;
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.stdin = new PassThrough();
    child.kill = () => {
      child.emit('close', 143, 'SIGTERM');
      return true;
    };

    queueMicrotask(() => {
      const kvFp8 = opts?.env?.STRATA_KV_FP8 ?? 'unset';
      child.stdout.write(`[mock-job] cmd=${cmd} args=${args.join(' ')} STRATA_KV_FP8=${kvFp8}\n`);
      child.stdout.write('[mock-job] progress=100%\n');
      child.stdout.end();
      child.stderr.end();
      child.emit('exit', 0, null);
      child.emit('close', 0, null);
    });

    return child;
  };
}

async function waitForJobCompletion(handler, jobId, { timeoutMs = 5000, intervalMs = 25 } = {}) {
  const deadline = Date.now() + timeoutMs;
  let lastRes = null;
  while (Date.now() < deadline) {
    lastRes = await invokeRoute(handler, {
      method: 'GET',
      url: `/api/rx7800xt/jobs/${encodeURIComponent(jobId)}`,
    });
    const status = String(lastRes.json?.job?.status ?? lastRes.json?.status ?? '').toLowerCase();
    if (status === 'completed' || status === 'succeeded' || status === 'done' || status === 'failed' || status === 'error') {
      return lastRes;
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  return lastRes;
}

test('Track 10 Zero-CLI E2E: full GUI + loopback API workflow completes cleanly and persists across restart', async () => {
  const fx = createZeroCliFixture();
  const reloadCalls = [];
  const execCalls = [];
  const spawnCalls = [];

  const linuxEnv = {
    HOME: fx.tmpRoot,
    XDG_CONFIG_HOME: fx.configDir,
    STRATA_KV_FP8: '0',
    STRATA_NO_ARENA_THP: '1',
    STRATA_MODELS_DIR: fx.defaultModelsDir,
    STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE: fx.statePath,
    STRATA_RX7800XT_ZERO_CLI_SETTINGS_FILE: fx.settingsPath,
    STRATA_RX7800XT_AUTOSTART_DIR: fx.autostartDir,
    STRATA_RX7800XT_JOBS_DIR: fx.jobsDir,
  };

  const execFileImpl = createMockExecFile({
    customModelsDir: fx.customModelsDir,
    execCalls,
  });
  const spawnImpl = createMockSpawn({ spawnCalls });
  const preflightFn = () => makeMockPreflightPayload({ ttmPct: 85 });

  try {
    const routerA = createRx7800xtRouter({
      env: linuxEnv,
      platform: 'linux',
      workspaceRoot: fx.tmpRoot,
      optimizedPresetsStorePath: fx.statePath,
      zeroCliSettingsPath: fx.settingsPath,
      autostartDesktopPath: fx.desktopFilePath,
      jobsDir: fx.jobsDir,
      execFileImpl,
      spawnImpl,
      preflightFn,
      linuxPreflightCollector: preflightFn,
      linuxModelDirsProvider: () => [fx.defaultModelsDir],
      engineReloadHook: async (payload) => {
        reloadCalls.push(payload);
        return { reloaded: true, reloadNote: 'mock-zero-cli-engine-reloaded' };
      },
    });

    // 1) GET /api/rx7800xt/zero-cli/settings starts with onboardingCompleted: false
    const initialSettingsRes = await invokeRoute(routerA, {
      method: 'GET',
      url: '/api/rx7800xt/zero-cli/settings',
    });
    assert.equal(initialSettingsRes.status, 200);
    assert.equal(initialSettingsRes.json.ok, true);
    const initialSettings = initialSettingsRes.json.settings ?? initialSettingsRes.json;
    assert.equal(initialSettings.onboardingCompleted, false);

    // 2) POST /api/rx7800xt/gui-actions/fix-ttm (dry-run / mocked pkexec) succeeds with 85% TTM pages_limit
    const fixTtmRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/gui-actions/fix-ttm',
      body: { dryRun: true, pinnedPct: 85, ramGib: 32 },
    });
    assert.equal(fixTtmRes.status, 200);
    assert.equal(fixTtmRes.json.ok, true);
    const ttmPayloadStr = JSON.stringify(fixTtmRes.json);
    assert.match(ttmPayloadStr, /85/);
    assert.match(ttmPayloadStr, /pages_limit|ttm/i);

    // 3) POST /api/rx7800xt/gui-actions/pick-folder + POST /api/rx7800xt/zero-cli/model-dirs
    //    adds a custom folder and GET /api/rx7800xt/linux-models discovers models inside it
    const pickFolderRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/gui-actions/pick-folder',
      body: { title: 'Select Local Models Folder' },
    });
    assert.equal(pickFolderRes.status, 200);
    assert.equal(pickFolderRes.json.ok, true);
    const pickedDir = pickFolderRes.json.path ?? pickFolderRes.json.folder ?? fx.customModelsDir;
    assert.equal(pickedDir, fx.customModelsDir);

    const addDirRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/zero-cli/model-dirs',
      body: { dir: pickedDir, action: 'add' },
    });
    assert.equal(addDirRes.status, 200);
    assert.equal(addDirRes.json.ok, true);
    const savedDirs = addDirRes.json.modelDirs ?? addDirRes.json.dirs ?? [];
    assert.ok(savedDirs.includes(fx.customModelsDir), 'custom models dir should be persisted in zero-cli model-dirs');

    const modelsRes = await invokeRoute(routerA, {
      method: 'GET',
      url: `/api/rx7800xt/linux-models?preset=qwen4_35b_k5v4_262k&dir=${encodeURIComponent(fx.customModelsDir)}`,
    });
    assert.equal(modelsRes.status, 200);
    assert.equal(modelsRes.json.ok, true);
    assert.equal(modelsRes.json.suggestedPaths.model, fx.customFiles.qwen4Model);
    assert.equal(modelsRes.json.suggestedPaths.ple, fx.customFiles.qwen4Ple);

    // 4) POST /api/rx7800xt/optimized-presets/apply with reload: true persists preset & invokes reload hook
    const applyRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/apply',
      body: {
        presetId: 'qwen4_35b_k5v4_262k',
        osProfile: 'ubuntu_2404_display',
        paths: modelsRes.json.paths,
        reload: true,
      },
    });
    assert.equal(applyRes.status, 200);
    assert.equal(applyRes.json.ok, true);
    assert.equal(applyRes.json.activePresetId, 'qwen4_35b_k5v4_262k');
    assert.equal(applyRes.json.reloaded, true);
    assert.equal(reloadCalls.length, 1);
    assert.equal(reloadCalls[0].reason, 'optimized_preset_apply');
    assert.equal(reloadCalls[0].flags.STRATA_KV_FP8, '0');
    assert.equal(flagValue(applyRes.json.launchArgs, '--kv'), 'k5v4');
    assert.equal(flagValue(applyRes.json.launchArgs, '--vision-mode'), 'cpu');
    assert.equal(hasKvFp8(applyRes.json.launchArgs), false);
    assert.equal(fs.existsSync(fx.statePath), true);

    // 5) POST /api/rx7800xt/jobs/start (super_lora_build & apply_patch_gz) runs and completes
    //    via GET /api/rx7800xt/jobs/:id with STRATA_KV_FP8=0
    for (const jobType of ['super_lora_build', 'apply_patch_gz']) {
      const startJobRes = await invokeRoute(routerA, {
        method: 'POST',
        url: '/api/rx7800xt/jobs/start',
        body: {
          jobType,
          type: jobType,
          dryRun: true,
          params: {
            modelPath: fx.customFiles.qwen4Model,
            patchPath: path.join(fx.tmpRoot, 'dummy.patch.gz'),
          },
        },
      });
      assert.ok(startJobRes.status === 200 || startJobRes.status === 202, `expected 200/202 for ${jobType}, got ${startJobRes.status}`);
      assert.equal(startJobRes.json.ok, true);
      const jobId = startJobRes.json.job?.id ?? startJobRes.json.id ?? startJobRes.json.jobId;
      assert.ok(typeof jobId === 'string' && jobId.length > 0, `missing jobId for ${jobType}`);

      const completedRes = await waitForJobCompletion(routerA, jobId);
      assert.equal(completedRes.status, 200);
      assert.equal(completedRes.json.ok, true);
      const jobRecord = completedRes.json.job ?? completedRes.json;
      assert.ok(
        ['completed', 'succeeded', 'done'].includes(String(jobRecord.status).toLowerCase()),
        `expected completed status for ${jobType}, got ${jobRecord.status}`,
      );
      if (jobRecord.env && Object.hasOwn(jobRecord.env, 'STRATA_KV_FP8')) {
        assert.equal(String(jobRecord.env.STRATA_KV_FP8), '0');
      }
    }
    for (const call of spawnCalls) {
      if (Object.hasOwn(call.env, 'STRATA_KV_FP8')) {
        assert.equal(String(call.env.STRATA_KV_FP8), '0', `spawned job ${call.cmd} must enforce STRATA_KV_FP8=0`);
      }
    }

    // 6) GET /api/rx7800xt/doctor/report -> POST /api/rx7800xt/doctor/auto-repair -> GET /api/rx7800xt/doctor/export
    const doctorReportRes = await invokeRoute(routerA, {
      method: 'GET',
      url: '/api/rx7800xt/doctor/report',
    });
    assert.equal(doctorReportRes.status, 200);
    assert.equal(doctorReportRes.json.ok, true);

    const autoRepairRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/doctor/auto-repair',
      body: { dryRun: true },
    });
    assert.equal(autoRepairRes.status, 200);
    assert.equal(autoRepairRes.json.ok, true);

    const exportRes = await invokeRoute(routerA, {
      method: 'GET',
      url: '/api/rx7800xt/doctor/export',
    });
    assert.equal(exportRes.status, 200);
    assert.ok(exportRes.raw.length > 0, 'doctor export bundle must not be empty');
    assert.doesNotMatch(
      exportRes.raw,
      /ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}/,
      'doctor export bundle must be sanitized of credentials/tokens',
    );

    // 7) POST /api/rx7800xt/gui-actions/autostart toggles autostart desktop file cleanly
    const enableAutostartRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/gui-actions/autostart',
      body: { enabled: true },
    });
    assert.equal(enableAutostartRes.status, 200);
    assert.equal(enableAutostartRes.json.ok, true);
    assert.equal(enableAutostartRes.json.enabled, true);

    const disableAutostartRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/gui-actions/autostart',
      body: { enabled: false },
    });
    assert.equal(disableAutostartRes.status, 200);
    assert.equal(disableAutostartRes.json.ok, true);
    assert.equal(disableAutostartRes.json.enabled, false);

    // 8) POST /api/rx7800xt/zero-cli/settings marks onboardingCompleted: true and persists across router restart
    const completeOnboardingRes = await invokeRoute(routerA, {
      method: 'POST',
      url: '/api/rx7800xt/zero-cli/settings',
      body: { onboardingCompleted: true },
    });
    assert.equal(completeOnboardingRes.status, 200);
    assert.equal(completeOnboardingRes.json.ok, true);
    const updatedSettings = completeOnboardingRes.json.settings ?? completeOnboardingRes.json;
    assert.equal(updatedSettings.onboardingCompleted, true);

    const routerB = createRx7800xtRouter({
      env: linuxEnv,
      platform: 'linux',
      workspaceRoot: fx.tmpRoot,
      optimizedPresetsStorePath: fx.statePath,
      zeroCliSettingsPath: fx.settingsPath,
      autostartDesktopPath: fx.desktopFilePath,
      jobsDir: fx.jobsDir,
      execFileImpl,
      spawnImpl,
      preflightFn,
      linuxPreflightCollector: preflightFn,
      linuxModelDirsProvider: () => [fx.defaultModelsDir],
    });

    const settingsAfterRestart = await invokeRoute(routerB, {
      method: 'GET',
      url: '/api/rx7800xt/zero-cli/settings',
    });
    assert.equal(settingsAfterRestart.status, 200);
    assert.equal(settingsAfterRestart.json.ok, true);
    const persistedSettings = settingsAfterRestart.json.settings ?? settingsAfterRestart.json;
    assert.equal(persistedSettings.onboardingCompleted, true);

    const presetsAfterRestart = await invokeRoute(routerB, {
      method: 'GET',
      url: '/api/rx7800xt/optimized-presets',
    });
    assert.equal(presetsAfterRestart.status, 200);
    assert.equal(presetsAfterRestart.json.activePresetId, 'qwen4_35b_k5v4_262k');
  } finally {
    fs.rmSync(fx.tmpRoot, { recursive: true, force: true });
  }
});

test('Track 10 Zero-CLI E2E: loopback guard rejects non-loopback requests to Zero-CLI endpoints', async () => {
  const fx = createZeroCliFixture();
  try {
    const router = createRx7800xtRouter({
      env: {
        STRATA_KV_FP8: '0',
        STRATA_RX7800XT_ZERO_CLI_SETTINGS_FILE: fx.settingsPath,
      },
      platform: 'linux',
      workspaceRoot: fx.tmpRoot,
    });

    const res = await invokeRoute(router, {
      method: 'POST',
      url: '/api/rx7800xt/gui-actions/fix-ttm',
      body: { dryRun: true },
      remoteAddress: '203.0.113.10',
    });
    assert.equal(res.status, 403);
    assert.equal(res.json.error, 'loopback_only');
  } finally {
    fs.rmSync(fx.tmpRoot, { recursive: true, force: true });
  }
});
