import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

import {
  LINUX_TTM_PINNED_CAP_NOTE,
  createOptimizedPresetsStore,
} from '../server/rx7800xt/optimized-presets-store.mjs';
import {
  createRx7800xtRouter,
  handleRx7800xtRoute,
} from '../server/rx7800xt/router.mjs';
import { RX7800XT_OPTIMIZED_PRESETS } from '../src/lib/mixServeDesktopBridge.mjs';

function makeTempDir() {
  return mkdtempSync(join(tmpdir(), 'rx7800xt-opt-presets-'));
}

function invokeRoute(handler, { method = 'GET', url = '/', body = undefined, remoteAddress = '127.0.0.1', headers = {} } = {}) {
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
      statusCode: 200,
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
        try { json = raw ? JSON.parse(raw) : null; } catch { /* non-json */ }
        resolve({ status: this.statusCode, headers: this.headers, raw, json });
      },
      once() {},
      off() {},
      removeListener() {},
    };
    Promise.resolve(handler(req, res)).catch(reject);
  });
}

test('store: default status, persistence across instances, OS profile switching, and non-mutating previewCli', () => {
  const dir = makeTempDir();
  try {
    const statePath = join(dir, 'nested', 'optimized-presets.json');
    const storeA = createOptimizedPresetsStore({ statePath });

    const initial = storeA.getStatus();
    assert.equal(initial.activePresetId, null);
    assert.equal(initial.osProfile, 'ubuntu_2404_headless');
    assert.equal(initial.lastAppliedAt, null);
    assert.equal(initial.effectiveConfig, null);
    assert.deepEqual(initial.launchArgs, []);
    assert.deepEqual(initial.presets, RX7800XT_OPTIMIZED_PRESETS);
    assert.match(initial.linuxTtmPinnedCapNote, /0\.2\.36/);
    assert.match(initial.linuxTtmPinnedCapNote, /85%/);
    assert.match(initial.linuxTtmPinnedCapNote, /TTM/);
    assert.match(initial.linuxTtmPinnedCapNote, /STRATA_KV_FP8=0/);
    assert.equal(initial.linuxTtmPinnedCapNote, LINUX_TTM_PINNED_CAP_NOTE);

    // Apply on Linux display profile
    const appliedLinux = storeA.applyPreset({
      presetId: 'qwen4_35b_k5v4_262k',
      osProfile: 'ubuntu_2404_display',
      paths: { mixPath: '/models/qwen4.mix', plePath: '/models/qwen4.ple' },
    });
    assert.equal(appliedLinux.activePresetId, 'qwen4_35b_k5v4_262k');
    assert.equal(appliedLinux.effectiveConfig.vramReserveMib, 512);
    assert.equal(appliedLinux.effectiveConfig.env.STRATA_KV_FP8, '0');
    assert.equal(appliedLinux.effectiveConfig.env.STRATA_NO_ARENA_THP, '1');
    assert.ok(appliedLinux.launchArgs.includes('--vram-reserve-mib'));
    assert.equal(
      appliedLinux.launchArgs[appliedLinux.launchArgs.indexOf('--vram-reserve-mib') + 1],
      '512',
    );
    assert.ok(appliedLinux.lastAppliedAt);
    assert.equal(existsSync(statePath), true);

    // Fresh store reads persisted state
    const storeB = createOptimizedPresetsStore({ statePath });
    const reloaded = storeB.getStatus();
    assert.equal(reloaded.activePresetId, 'qwen4_35b_k5v4_262k');
    assert.equal(reloaded.osProfile, 'ubuntu_2404_display');
    assert.equal(reloaded.lastAppliedAt, appliedLinux.lastAppliedAt);
    assert.deepEqual(reloaded.paths, { mixPath: '/models/qwen4.mix', plePath: '/models/qwen4.ple' });

    // Non-mutating previewCli with different preset & Win11 profile & space in path
    const rawBeforePreview = readFileSync(statePath, 'utf8');
    const preview = storeB.previewCli({
      presetId: 'qwen4_35b_k5v4_512k_single',
      osProfile: 'windows_11_wddm',
      paths: { mixPath: 'C:/My Models/qwen4.mix' },
    });
    assert.equal(preview.presetId, 'qwen4_35b_k5v4_512k_single');
    assert.equal(preview.osProfile, 'windows_11_wddm');
    assert.ok(preview.args.includes('1280'));
    assert.ok(preview.args.includes('524288'));
    assert.match(preview.commandLine, /"C:\/My Models\/qwen4\.mix"/);
    assert.equal(readFileSync(statePath, 'utf8'), rawBeforePreview);
    assert.equal(storeB.getStatus().activePresetId, 'qwen4_35b_k5v4_262k');

    // Switch OS profile to windows_11_wddm via applyPreset
    const appliedWin = storeB.applyPreset({
      presetId: 'muse_glimmer_15_30b_dflash2_256k',
      osProfile: 'windows_11_wddm',
    });
    assert.equal(appliedWin.activePresetId, 'muse_glimmer_15_30b_dflash2_256k');
    assert.equal(appliedWin.effectiveConfig.vramReserveMib, 1280);
    assert.equal(
      appliedWin.launchArgs[appliedWin.launchArgs.indexOf('--vram-reserve-mib') + 1],
      '1280',
    );

    // Invalid preset throws RangeError with INVALID_PRESET code
    assert.throws(
      () => storeB.applyPreset({ presetId: 'does_not_exist' }),
      (err) => err instanceof RangeError && err.code === 'INVALID_PRESET',
    );
    assert.throws(
      () => storeB.previewCli({ presetId: '' }),
      (err) => err instanceof RangeError && err.code === 'INVALID_PRESET',
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('router: GET/POST optimized-presets endpoints, reload hook, 400 validation, and loopback guard', async () => {
  const dir = makeTempDir();
  const reloadCalls = [];
  try {
    const statePath = join(dir, 'rx7800xt-optimized-presets.json');
    const optinPath = join(dir, 'rx7800xt-optin-flags.json');
    const router = createRx7800xtRouter({
      optimizedPresetsStorePath: statePath,
      optinStorePath: optinPath,
      engineReloadHook: async (payload) => {
        reloadCalls.push(payload);
        return { reloaded: true, reloadNote: 'Reloaded in test' };
      },
    });

    // 1. GET initial status
    const getInit = await invokeRoute(router, {
      method: 'GET',
      url: '/api/rx7800xt/optimized-presets',
    });
    assert.equal(getInit.status, 200);
    assert.equal(getInit.json.ok, true);
    assert.equal(getInit.json.activePresetId, null);
    assert.equal(getInit.json.lastAppliedAt, null);
    assert.ok(getInit.json.presets.qwen4_35b_k5v4_262k);
    assert.deepEqual(getInit.json.launchArgs, []);

    // 2. POST apply invalid preset -> 400
    const badApply = await invokeRoute(router, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/apply',
      body: { presetId: 'invalid_preset_id' },
    });
    assert.equal(badApply.status, 400);
    assert.equal(badApply.json.ok, false);
    assert.equal(badApply.json.error, 'invalid_preset');
    assert.ok(Array.isArray(badApply.json.allowedPresets));
    assert.equal(reloadCalls.length, 0);

    // 3. POST apply valid preset without reload
    const applyNoReload = await invokeRoute(router, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/apply',
      body: {
        presetId: 'qwen4_35b_k5v4_262k',
        osProfile: 'ubuntu_2404_display',
        paths: { mixPath: '/data/qwen4.mix' },
        reload: false,
      },
    });
    assert.equal(applyNoReload.status, 200);
    assert.equal(applyNoReload.json.ok, true);
    assert.equal(applyNoReload.json.activePresetId, 'qwen4_35b_k5v4_262k');
    assert.equal(applyNoReload.json.effectiveConfig.vramReserveMib, 512);
    assert.equal(applyNoReload.json.reloaded, false);
    assert.equal(reloadCalls.length, 0);

    // 4. POST preview-cli does not mutate state
    const previewRes = await invokeRoute(router, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/preview-cli',
      body: {
        presetId: 'qwen4_35b_k5v4_512k_single',
        osProfile: 'windows_11_wddm',
        paths: { modelPath: '/data/qwen4.gguf' },
      },
    });
    assert.equal(previewRes.status, 200);
    assert.equal(previewRes.json.ok, true);
    assert.equal(previewRes.json.presetId, 'qwen4_35b_k5v4_512k_single');
    assert.ok(Array.isArray(previewRes.json.args));
    assert.ok(previewRes.json.args.includes('--model'));
    assert.ok(previewRes.json.args.includes('1280'));
    assert.equal(typeof previewRes.json.commandLine, 'string');
    assert.match(previewRes.json.commandLine, /--max-ctx 524288/);

    // Verify GET still reflects previous applied preset
    const getAfterPreview = await invokeRoute(router, {
      method: 'GET',
      url: '/api/rx7800xt/optimized-presets',
    });
    assert.equal(getAfterPreview.status, 200);
    assert.equal(getAfterPreview.json.activePresetId, 'qwen4_35b_k5v4_262k');

    // 5. POST preview-cli invalid preset -> 400
    const badPreview = await invokeRoute(router, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/preview-cli',
      body: { presetId: 'nope' },
    });
    assert.equal(badPreview.status, 400);
    assert.equal(badPreview.json.ok, false);
    assert.equal(badPreview.json.error, 'invalid_preset');

    // 6. POST apply with OS profile switch + reload: true
    const applyReload = await invokeRoute(router, {
      method: 'POST',
      url: '/api/rx7800xt/optimized-presets/apply',
      body: {
        presetId: 'muse_glimmer_15_30b_dflash2_256k',
        osProfile: 'windows_11_wddm',
        reload: true,
      },
    });
    assert.equal(applyReload.status, 200);
    assert.equal(applyReload.json.ok, true);
    assert.equal(applyReload.json.activePresetId, 'muse_glimmer_15_30b_dflash2_256k');
    assert.equal(applyReload.json.effectiveConfig.vramReserveMib, 1280);
    assert.equal(applyReload.json.reloaded, true);
    assert.equal(reloadCalls.length, 1);
    assert.equal(reloadCalls[0].reason, 'optimized_preset_apply');

    // 7. Non-loopback rejected with 403
    const nonLoopback = await invokeRoute(router, {
      method: 'GET',
      url: '/api/rx7800xt/optimized-presets',
      remoteAddress: '192.168.1.50',
    });
    assert.equal(nonLoopback.status, 403);
    assert.equal(nonLoopback.json.error, 'loopback_only');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('router: zero regressions on existing exports and core endpoints', async () => {
  const dir = makeTempDir();
  try {
    assert.equal(typeof createRx7800xtRouter, 'function');
    assert.equal(typeof handleRx7800xtRoute, 'function');

    const router = createRx7800xtRouter({
      optimizedPresetsStorePath: join(dir, 'optimized-presets.json'),
      optinStorePath: join(dir, 'optin-flags.json'),
    });

    const health = await invokeRoute(router, { method: 'GET', url: '/api/rx7800xt/health' });
    assert.equal(health.status, 200);
    assert.ok(health.json.level);

    const profiles = await invokeRoute(router, { method: 'GET', url: '/api/rx7800xt/profiles' });
    assert.equal(profiles.status, 200);
    assert.equal(profiles.json.activeId, 'balanced_40_40_20');
    assert.ok(Array.isArray(profiles.json.profiles) && profiles.json.profiles.length >= 3);

    const boot = await invokeRoute(router, { method: 'GET', url: '/api/rx7800xt/boot-check' });
    assert.equal(boot.status, 200);
    assert.ok(Array.isArray(boot.json.items));

    const optin = await invokeRoute(router, { method: 'GET', url: '/api/rx7800xt/optin-flags' });
    assert.equal(optin.status, 200);
    assert.equal(optin.json.ok, true);
    assert.ok(Array.isArray(optin.json.specs));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
