import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DESKTOP_OPT_GUARANTEED_ENV,
  buildEffectiveDesktopOptEnv,
  createDesktopEngineReloadHook,
} from '../server/rx7800xt/desktop-engine-bridge.mjs';

test('active runtime triggers restartRuntime and returns mode: restarted', async () => {
  const events = [];
  const activeInstance = { id: 'inst-1', model: 'qwen-32b' };

  const hook = createDesktopEngineReloadHook({
    onPresetUpdated: async ({ reason, flags }) => {
      events.push(['preset', reason, flags]);
    },
    getActiveRuntime: async () => {
      events.push(['getActive']);
      return activeInstance;
    },
    restartRuntime: async ({ reason, flags, active }) => {
      events.push(['restart', reason, flags, active]);
    },
    logger: { info: (m) => events.push(['info', m]), warn: (m) => events.push(['warn', m]) },
  });

  const result = await hook({ reason: 'optimized_preset_apply', flags: { STRATA_HIP_GRAPH: '1' } });

  assert.equal(result.reloaded, true);
  assert.equal(result.mode, 'restarted');
  assert.equal(typeof result.reloadNote, 'string');
  assert.ok(result.reloadNote.length > 0);
  assert.deepEqual(events.map(e => e[0]), ['preset', 'getActive', 'restart', 'info']);
  assert.deepEqual(events[2], ['restart', 'optimized_preset_apply', { STRATA_HIP_GRAPH: '1' }, activeInstance]);
});

test('idle runtime stages settings for next launch without calling restartRuntime', async () => {
  let presetNotified = false;
  let restartCalled = false;

  const hook = createDesktopEngineReloadHook({
    onPresetUpdated: () => { presetNotified = true; },
    getActiveRuntime: () => null,
    restartRuntime: async () => { restartCalled = true; },
  });

  const result = await hook({ reason: 'optimized_preset_apply', flags: { STRATA_KV_FP8: '0' } });

  assert.equal(presetNotified, true);
  assert.equal(restartCalled, false);
  assert.deepEqual(result, {
    reloaded: true,
    mode: 'staged_for_next_launch',
    reloadNote: '最適化設定を保存しました。次回のモデル起動時に自動適用されます。',
  });
});

test('restartRuntime error is handled gracefully without throwing', async () => {
  const warnings = [];
  const hook = createDesktopEngineReloadHook({
    getActiveRuntime: () => ({ id: 'inst-err' }),
    restartRuntime: async () => { throw new Error('HIP device busy'); },
    logger: { warn: (m) => warnings.push(m) },
  });

  const result = await hook({ reason: 'optimized_preset_apply', flags: {} });

  assert.equal(result.reloaded, false);
  assert.equal(result.mode, 'error');
  assert.equal(result.error, 'HIP device busy');
  assert.match(result.reloadNote, /HIP device busy/);
  assert.equal(warnings.length, 1);
});

test('onPresetUpdated error does not prevent staged reload or crash host', async () => {
  const warnings = [];
  const hook = createDesktopEngineReloadHook({
    onPresetUpdated: () => { throw new Error('hub disconnected'); },
    getActiveRuntime: () => null,
    logger: { warn: (m) => warnings.push(m) },
  });

  const result = await hook({ reason: 'optin_flags_update', flags: {} });

  assert.equal(result.reloaded, true);
  assert.equal(result.mode, 'staged_for_next_launch');
  assert.equal(warnings.length, 1);
  assert.match(warnings[0], /hub disconnected/);
});

test('active runtime without restartRuntime returns restart_unavailable safely', async () => {
  const hook = createDesktopEngineReloadHook({
    getActiveRuntime: () => ({ id: 'inst-orphan' }),
  });

  const result = await hook({ reason: 'optimized_preset_apply', flags: {} });

  assert.equal(result.reloaded, false);
  assert.equal(result.mode, 'restart_unavailable');
  assert.equal(typeof result.reloadNote, 'string');
});

test('buildEffectiveDesktopOptEnv merges baseEnv + presetStatus and enforces guaranteed RX 7800 XT flags', () => {
  const baseEnv = {
    PATH: '/usr/bin',
    STRATA_KV_FP8: '1', // must be overridden to '0'
    STRATA_NO_ARENA_THP: '0', // must be overridden to '1'
    IGNORED_UNDEF: undefined,
  };
  const presetStatus = {
    effectiveConfig: {
      env: {
        STRATA_HIP_GRAPH: '1',
        STRATA_KV_FP8: '1', // must still be overridden to '0'
        STRATA_RX7800XT_AUTO_OPT: '0', // must still be overridden to '1'
      },
    },
  };

  const merged = buildEffectiveDesktopOptEnv(baseEnv, presetStatus);

  assert.equal(merged.PATH, '/usr/bin');
  assert.equal(merged.STRATA_HIP_GRAPH, '1');
  assert.equal('IGNORED_UNDEF' in merged, false);
  assert.equal(merged.STRATA_KV_FP8, DESKTOP_OPT_GUARANTEED_ENV.STRATA_KV_FP8);
  assert.equal(merged.STRATA_KV_FP8, '0');
  assert.equal(merged.STRATA_NO_ARENA_THP, '1');
  assert.equal(merged.STRATA_RX7800XT_AUTO_OPT, '1');
  // Ensure input objects are not mutated
  assert.equal(baseEnv.STRATA_KV_FP8, '1');
  assert.equal(presetStatus.effectiveConfig.env.STRATA_RX7800XT_AUTO_OPT, '0');
});
