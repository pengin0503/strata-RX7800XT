/**
 * Desktop Engine Reload Hook & Server Wiring Bridge (Track 1)
 *
 * Pure Node ESM module with zero external dependencies.
 * Connects `/api/rx7800xt/optimized-presets/apply` (reload: true) to the
 * desktop host server's `native-control` / runtime lifecycle for
 * Ubuntu 24.04 + ROCm 10.2 + RX 7800 XT 16 GB (gfx1101).
 */

const STAGED_RELOAD_NOTE = '最適化設定を保存しました。次回のモデル起動時に自動適用されます。';
const RESTARTED_RELOAD_NOTE = '最適化設定を適用し、稼働中のエンジンを再起動しました。';
const RESTART_UNAVAILABLE_NOTE = '稼働中のモデルが検出されましたが、再起動ハンドラが未設定です。手動でモデルを再起動してください。';

/**
 * Guaranteed Linux ROCm 10.2 + RX 7800 XT safety & auto-opt env overrides.
 * - STRATA_KV_FP8='0': prevents FP8 KV precision/stability regressions on gfx1101
 * - STRATA_NO_ARENA_THP='1': disables arena transparent hugepages to avoid host stalls
 * - STRATA_RX7800XT_AUTO_OPT='1': enables RX 7800 XT desktop auto-optimization profile
 */
export const DESKTOP_OPT_GUARANTEED_ENV = Object.freeze({
  STRATA_KV_FP8: '0',
  STRATA_NO_ARENA_THP: '1',
  STRATA_RX7800XT_AUTO_OPT: '1',
});

/**
 * Merge a base environment object with optional preset status env overrides,
 * guaranteeing required Linux ROCm 10.2 RX 7800 XT safety flags.
 *
 * @param {Record<string, string | undefined>} [baseEnv={}]
 * @param {object | null} [presetStatus=null]
 * @returns {Record<string, string>}
 */
export function buildEffectiveDesktopOptEnv(baseEnv = {}, presetStatus = null) {
  const merged = {};

  if (baseEnv && typeof baseEnv === 'object') {
    for (const [key, value] of Object.entries(baseEnv)) {
      if (value !== undefined && value !== null) {
        merged[key] = String(value);
      }
    }
  }

  const presetEnv =
    presetStatus && typeof presetStatus === 'object'
      ? (presetStatus.effectiveConfig?.env ?? presetStatus.env ?? null)
      : null;

  if (presetEnv && typeof presetEnv === 'object' && !Array.isArray(presetEnv)) {
    for (const [key, value] of Object.entries(presetEnv)) {
      if (value !== undefined && value !== null) {
        merged[key] = String(value);
      }
    }
  }

  return {
    ...merged,
    ...DESKTOP_OPT_GUARANTEED_ENV,
  };
}

/**
 * Create an `engineReloadHook` compatible with `createRx7800xtRouter`.
 *
 * When invoked by `POST /api/rx7800xt/optimized-presets/apply` with `reload: true`:
 * 1. Notifies `onPresetUpdated?.({ reason, flags })` (isolated so listener errors never crash reload).
 * 2. Probes `getActiveRuntime?.()`.
 * 3. If a runtime/model is active, awaits `restartRuntime({ reason, flags })` and returns
 *    `{ reloaded: true, mode: 'restarted', reloadNote }`.
 * 4. If idle, stages settings for the next launch and returns
 *    `{ reloaded: true, mode: 'staged_for_next_launch', reloadNote }`.
 * 5. Catches all errors gracefully without crashing the host server.
 *
 * @param {object} [options]
 * @param {() => any | Promise<any>} [options.getActiveRuntime]
 * @param {(ctx: { reason: string, flags: object, active?: any }) => any | Promise<any>} [options.restartRuntime]
 * @param {(ctx: { reason: string, flags: object }) => any | Promise<any>} [options.onPresetUpdated]
 * @param {{ info?: Function, warn?: Function, error?: Function, log?: Function }} [options.logger]
 * @returns {(ctx?: { reason?: string, flags?: object }) => Promise<{ reloaded: boolean, mode: string, reloadNote: string, error?: string }>}
 */
export function createDesktopEngineReloadHook({
  getActiveRuntime,
  restartRuntime,
  onPresetUpdated,
  logger,
} = {}) {
  const logInfo = (msg) => {
    try {
      if (typeof logger?.info === 'function') logger.info(msg);
      else if (typeof logger?.log === 'function') logger.log(msg);
    } catch { /* logging must never crash host */ }
  };

  const logWarn = (msg) => {
    try {
      if (typeof logger?.warn === 'function') logger.warn(msg);
      else if (typeof logger?.error === 'function') logger.error(msg);
      else if (typeof logger?.log === 'function') logger.log(msg);
    } catch { /* logging must never crash host */ }
  };

  let inFlight = Promise.resolve();
  return function desktopEngineReloadHook({ reason = 'optimized_preset_apply', flags = {} } = {}) {
    const run = async () => {
    const safeFlags = flags && typeof flags === 'object' && !Array.isArray(flags) ? flags : {};

    if (typeof onPresetUpdated === 'function') {
      try {
        await onPresetUpdated({ reason, flags: safeFlags });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        logWarn(`[rx7800xt-bridge] onPresetUpdated listener failed (${reason}): ${msg}`);
      }
    }

    try {
      const active = typeof getActiveRuntime === 'function' ? await getActiveRuntime() : null;

      if (active) {
        if (typeof restartRuntime !== 'function') {
          logWarn(`[rx7800xt-bridge] active runtime detected (${reason}) but restartRuntime is not configured`);
          return {
            reloaded: false,
            mode: 'restart_unavailable',
            reloadNote: RESTART_UNAVAILABLE_NOTE,
          };
        }

        await restartRuntime({ reason, flags: safeFlags, active });
        logInfo(`[rx7800xt-bridge] restarted active runtime (${reason})`);
        return {
          reloaded: true,
          mode: 'restarted',
          reloadNote: RESTARTED_RELOAD_NOTE,
        };
      }

      logInfo(`[rx7800xt-bridge] no active runtime; staged preset for next launch (${reason})`);
      return {
        reloaded: true,
        mode: 'staged_for_next_launch',
        reloadNote: STAGED_RELOAD_NOTE,
      };
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      logWarn(`[rx7800xt-bridge] engine reload failed (${reason}): ${message}`);
      return {
        reloaded: false,
        mode: 'error',
        reloadNote: `エンジンリロード中にエラーが発生しました: ${message}`,
        error: message,
      };
    }
    };
    const next = inFlight.then(run, run);
    inFlight = next.catch(() => {});
    return next;
  };
}
