/**
 * Zero-CLI Doctor, Auto-Repair & Support Bundle Exporter (Track 4).
 *
 * Pure Node ESM module with zero external npm dependencies.
 * Provides GUI-driven diagnostics, non-destructive auto-repair, and
 * secret-redacted support bundles so non-programmer users never need
 * to run ROCM-ENV-DOCTOR-LINUX.sh, --print-env, or verify_desktop_rx7800xt_wiring.py.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export const DEFAULT_REPAIR_PRESET_ID = 'qwen4_35b_k5v4_262k_0ssd';
export const DEFAULT_OS_PROFILE = 'ubuntu_2404_display';
export const DEFAULT_MODEL_MOUNT_DIR = '/mnt/k-drive/Models';
export const VISION_GPU_THRESHOLD_GIB = 22;

export const FORBIDDEN_ENV_KEYS = Object.freeze([
  'GPU_MAX_HW_QUEUES',
  'HSA_OVERRIDE_GFX_VERSION',
]);

export const ENFORCED_ENV_DEFAULTS = Object.freeze({
  STRATA_KV_FP8: '0',
  STRATA_NO_ARENA_THP: '1',
  STRATA_RX7800XT_AUTO_OPT: '1',
});

export const SUPPORT_BUNDLE_ENV_PREFIXES = Object.freeze([
  'STRATA_',
  'ROCM_',
  'HIP_',
  'HSA_',
  'WEBKIT_',
]);

const RE_ALLOWED_ENV_KEY = /^(?:STRATA_|ROCM_|HIP_|HSA_|WEBKIT_)/;
const RE_POSIX_HOME = /\/home\/([^/\s"'`\\:]+)/g;
const RE_MAC_HOME = /\/Users\/([^/\s"'`\\:]+)/g;
const RE_WIN_HOME = /([A-Za-z]:\\Users\\)([^\\\s"'`/:]+)/g;
const RE_SECRET_TOKEN = /\b(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,}|xox[baprs]-[A-Za-z0-9-]{12,})\b/g;
const RE_BEARER_TOKEN = /(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}/gi;

function isAllowedEnvKey(key) {
  return typeof key === 'string' && RE_ALLOWED_ENV_KEY.test(key);
}

function isNonEmptyValue(value) {
  return value !== undefined && value !== null && String(value).trim() !== '';
}

function redactString(value) {
  if (typeof value !== 'string' || value.length === 0) return value;
  return value
    .replace(RE_POSIX_HOME, '/home/<USER>')
    .replace(RE_MAC_HOME, '/Users/<USER>')
    .replace(RE_WIN_HOME, '$1<USER>')
    .replace(RE_SECRET_TOKEN, '<REDACTED_TOKEN>')
    .replace(RE_BEARER_TOKEN, '$1<REDACTED_TOKEN>');
}

function sanitizeEnvMap(rawEnv) {
  const out = {};
  if (!rawEnv || typeof rawEnv !== 'object' || Array.isArray(rawEnv)) {
    return out;
  }
  for (const [key, value] of Object.entries(rawEnv)) {
    if (!isAllowedEnvKey(key)) continue;
    if (value === undefined || value === null) continue;
    out[key] = redactString(String(value));
  }
  return out;
}

function sanitizeValue(value, seen = new WeakSet()) {
  if (value === null || value === undefined) return value;
  const t = typeof value;
  if (t === 'string') return redactString(value);
  if (t === 'number' || t === 'boolean') return value;
  if (t !== 'object') return String(value);

  if (seen.has(value)) return '[Circular]';
  seen.add(value);

  if (Array.isArray(value)) {
    return value.map((item) => sanitizeValue(item, seen));
  }

  const out = {};
  for (const [key, val] of Object.entries(value)) {
    if (key === 'env' || key === 'rawEnv' || key === 'processEnv' || key === 'effectiveEnv' || key === 'envSnapshot') {
      out[key] = sanitizeEnvMap(val);
      continue;
    }
    if (/(?:api[_-]?(?:key|token)|token|secret|password|passwd|auth|authorization|cookie|credential)/i.test(key)) {
      out[key] = '<REDACTED>';
      continue;
    }
    out[key] = sanitizeValue(val, seen);
  }
  return out;
}

function splitColonPaths(raw) {
  if (typeof raw !== 'string' || !raw.trim()) return [];
  return raw
    .split(':')
    .map((p) => p.trim())
    .filter(Boolean);
}

function pathExistsSafe(fsApi, targetPath) {
  try {
    return Boolean(fsApi && typeof fsApi.existsSync === 'function' && fsApi.existsSync(targetPath));
  } catch {
    return false;
  }
}

async function defaultPreflight(env) {
  try {
    const mod = await import('./linux-rocm-preflight.mjs');
    if (typeof mod.collectLinuxRocmPreflight === 'function') {
      return mod.collectLinuxRocmPreflight({ env });
    }
  } catch {
    // Fallback when module is unavailable outside the full repo tree.
  }
  return {
    ok: false,
    platform: os.platform(),
    status: 'WARN',
    ttm: {
      available: false,
      ttmPagesLimit: null,
      ttmLimitGib: null,
      pinnedRamCap85Gib: null,
      status: 'UNKNOWN',
    },
    vram: {
      available: false,
      totalGib: null,
      belowVisionGpuThreshold: true,
      visionThresholdGib: VISION_GPU_THRESHOLD_GIB,
      recommendedVisionMode: 'cpu',
      status: 'UNKNOWN',
    },
    envChecks: {
      ok: env?.STRATA_KV_FP8 === '0' && env?.STRATA_NO_ARENA_THP === '1',
      status: env?.STRATA_KV_FP8 === '0' && env?.STRATA_NO_ARENA_THP === '1' ? 'OK' : 'WARN',
    },
    rocm: {
      rocminfoAvailable: false,
      hipccAvailable: false,
      rocmVersion: null,
      status: 'WARN',
    },
    recommendationsJa: ['ROCmプリフライトモジュールを読み込めませんでした。'],
  };
}

async function defaultDiscoverModels(env) {
  try {
    const mod = await import('./linux-model-discovery.mjs');
    if (typeof mod.discoverLinuxModels === 'function') {
      const dirs = typeof mod.getDefaultLinuxModelDirs === 'function'
        ? mod.getDefaultLinuxModelDirs({ env })
        : undefined;
      return mod.discoverLinuxModels({ dirs });
    }
  } catch {
    // Fallback when module is unavailable outside the full repo tree.
  }
  return [];
}

function buildEffectiveEnvSummary(env, forbiddenFound) {
  const safeEnv = env && typeof env === 'object' ? env : {};
  return {
    STRATA_KV_FP8: safeEnv.STRATA_KV_FP8 ?? null,
    STRATA_NO_ARENA_THP: safeEnv.STRATA_NO_ARENA_THP ?? null,
    STRATA_RX7800XT_AUTO_OPT: safeEnv.STRATA_RX7800XT_AUTO_OPT ?? null,
    STRATA_MODELS_DIR: isNonEmptyValue(safeEnv.STRATA_MODELS_DIR)
      ? redactString(String(safeEnv.STRATA_MODELS_DIR))
      : null,
    STRATA_EXTRA_MODEL_DIRS: isNonEmptyValue(safeEnv.STRATA_EXTRA_MODEL_DIRS)
      ? redactString(String(safeEnv.STRATA_EXTRA_MODEL_DIRS))
      : null,
    STRATA_VISION_MODE: safeEnv.STRATA_VISION_MODE ?? null,
    forbiddenEnvVarsDetected: [...forbiddenFound],
    allowedEnv: sanitizeEnvMap(safeEnv),
  };
}

/**
 * Builds a structured Zero-CLI Doctor report covering RX 7800 XT invariants,
 * forbidden env vars, ROCm/TTM 85% preflight, active preset validity,
 * discovered models count, and CPU Vision enforcement (<22 GiB).
 */
export async function buildZeroCliDoctorReport({
  workspaceRoot = process.cwd(),
  env = process.env,
  preflightFn = null,
  presetStore = null,
  discoverModelsFn = null,
  autostartStatus = null,
} = {}) {
  const safeEnv = env && typeof env === 'object' ? env : {};
  const checks = [];

  // 1. STRATA_KV_FP8=0 invariant
  const kvFp8 = safeEnv.STRATA_KV_FP8;
  if (kvFp8 === '0') {
    checks.push({
      id: 'kv_fp8_invariant',
      titleJa: 'KVキャッシュFP8無効化 (STRATA_KV_FP8=0)',
      status: 'ok',
      detailJa: 'STRATA_KV_FP8=0 が正しく設定されています。',
    });
  } else if (kvFp8 === '1') {
    checks.push({
      id: 'kv_fp8_invariant',
      titleJa: 'KVキャッシュFP8無効化 (STRATA_KV_FP8=0)',
      status: 'error',
      detailJa: 'STRATA_KV_FP8=1 が設定されています。RX 7800 XT / ROCm 10.2 では品質低下・不安定化を防ぐため 0 が必須です。',
      fixActionId: 'enforce_env',
    });
  } else {
    checks.push({
      id: 'kv_fp8_invariant',
      titleJa: 'KVキャッシュFP8無効化 (STRATA_KV_FP8=0)',
      status: 'warn',
      detailJa: `STRATA_KV_FP8 が '${kvFp8 ?? '<未設定>'}' です。安定動作のため STRATA_KV_FP8=0 を設定してください。`,
      fixActionId: 'enforce_env',
    });
  }

  // 2. Forbidden env vars (GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION)
  const forbiddenFound = FORBIDDEN_ENV_KEYS.filter((key) => isNonEmptyValue(safeEnv[key]));
  if (forbiddenFound.length > 0) {
    checks.push({
      id: 'forbidden_env_vars',
      titleJa: '禁止環境変数チェック',
      status: 'error',
      detailJa: `禁止されている環境変数が設定されています: ${forbiddenFound.join(', ')}。クラッシュや性能低下の原因となるため削除してください。`,
      fixActionId: 'enforce_env',
    });
  } else {
    checks.push({
      id: 'forbidden_env_vars',
      titleJa: '禁止環境変数チェック',
      status: 'ok',
      detailJa: 'GPU_MAX_HW_QUEUES / HSA_OVERRIDE_GFX_VERSION は未設定です。',
    });
  }

  // 3. ROCm / TTM 85% preflight
  let preflight = null;
  try {
    preflight = typeof preflightFn === 'function'
      ? await preflightFn({ workspaceRoot, env: safeEnv })
      : await defaultPreflight(safeEnv);
  } catch (err) {
    preflight = {
      ok: false,
      status: 'WARN',
      ttm: { status: 'UNKNOWN', ttmLimitGib: null, pinnedRamCap85Gib: null },
      vram: { status: 'UNKNOWN', totalGib: null, belowVisionGpuThreshold: true },
      rocm: { status: 'UNKNOWN', rocminfoAvailable: false, hipccAvailable: false },
      error: err instanceof Error ? err.message : String(err),
    };
  }

  const ttmStatusRaw = String(preflight?.ttm?.status ?? 'UNKNOWN').toUpperCase();
  const ttmLimitGib = preflight?.ttm?.ttmLimitGib ?? null;
  const pinned85Gib = preflight?.ttm?.pinnedRamCap85Gib ?? null;
  if (ttmStatusRaw === 'OK') {
    checks.push({
      id: 'rocm_ttm_85',
      titleJa: 'AMDGPU TTM 85%上限チェック',
      status: 'ok',
      detailJa: ttmLimitGib !== null && pinned85Gib !== null
        ? `TTM上限 ${ttmLimitGib} GiB（85%固定RAM上限: ${pinned85Gib} GiB）で正常です。`
        : 'AMDGPU TTM 85%上限は正常範囲です。',
    });
  } else if (ttmStatusRaw === 'ERROR') {
    checks.push({
      id: 'rocm_ttm_85',
      titleJa: 'AMDGPU TTM 85%上限チェック',
      status: 'error',
      detailJa: `TTM上限が異常です (${ttmLimitGib !== null ? `${ttmLimitGib} GiB` : '0/エラー'})。modprobe/GRUB で ttm.pages_limit を修正してください。`,
      fixActionId: 'fix_ttm',
    });
  } else {
    checks.push({
      id: 'rocm_ttm_85',
      titleJa: 'AMDGPU TTM 85%上限チェック',
      status: 'warn',
      detailJa: ttmLimitGib !== null
        ? `TTM上限が ${ttmLimitGib} GiB（85%固定RAM上限: ${pinned85Gib ?? '不明'} GiB）と低い状態です。16 GiB以上を推奨します。`
        : 'TTM上限を読み取れませんでした。Linux環境とamdgpuドライバを確認してください。',
      fixActionId: 'fix_ttm',
    });
  }

  const rocmStatusRaw = String(preflight?.rocm?.status ?? 'UNKNOWN').toUpperCase();
  if (rocmStatusRaw === 'OK') {
    const ver = preflight?.rocm?.rocmVersion ?? preflight?.rocm?.hipccVersion ?? null;
    checks.push({
      id: 'rocm_toolchain',
      titleJa: 'ROCm ツールチェーン確認',
      status: 'ok',
      detailJa: ver ? `ROCm (${ver}) が利用可能です。` : 'rocminfo / hipcc が利用可能です。',
    });
  } else if (rocmStatusRaw === 'ERROR') {
    checks.push({
      id: 'rocm_toolchain',
      titleJa: 'ROCm ツールチェーン確認',
      status: 'error',
      detailJa: 'rocminfo と hipcc が見つかりません。ROCm 10.2 ランタイムを確認してください。',
    });
  } else {
    checks.push({
      id: 'rocm_toolchain',
      titleJa: 'ROCm ツールチェーン確認',
      status: 'warn',
      detailJa: 'ROCm ツールチェーンの一部が確認できませんでした。PATH (/opt/rocm/bin) を確認してください。',
    });
  }

  // 4. Active preset validity
  let presetStatus = null;
  if (presetStore && typeof presetStore.getStatus === 'function') {
    try {
      presetStatus = await presetStore.getStatus();
    } catch {
      presetStatus = null;
    }
  }
  const activePresetId = typeof presetStatus?.activePresetId === 'string' && presetStatus.activePresetId.trim()
    ? presetStatus.activePresetId.trim()
    : null;
  const presetsMap = presetStatus?.presets && typeof presetStatus.presets === 'object' && !Array.isArray(presetStatus.presets)
    ? presetStatus.presets
    : null;
  const hasValidPreset = Boolean(
    activePresetId &&
    (!presetsMap || Object.prototype.hasOwnProperty.call(presetsMap, activePresetId)),
  );

  if (presetStore) {
    if (hasValidPreset) {
      checks.push({
        id: 'active_preset_valid',
        titleJa: 'アクティブプリセット検証',
        status: 'ok',
        detailJa: `プリセット '${activePresetId}' が有効です。`,
      });
    } else if (activePresetId && presetsMap && !Object.prototype.hasOwnProperty.call(presetsMap, activePresetId)) {
      checks.push({
        id: 'active_preset_valid',
        titleJa: 'アクティブプリセット検証',
        status: 'error',
        detailJa: `プリセット '${activePresetId}' は未定義または破損しています。自動修復で既定プリセットへ戻せます。`,
        fixActionId: 'auto_repair_preset',
      });
    } else {
      checks.push({
        id: 'active_preset_valid',
        titleJa: 'アクティブプリセット検証',
        status: 'warn',
        detailJa: 'アクティブプリセットが未設定です。自動修復で推奨プリセットを適用してください。',
        fixActionId: 'auto_repair_preset',
      });
    }
  } else {
    checks.push({
      id: 'active_preset_valid',
      titleJa: 'アクティブプリセット検証',
      status: 'warn',
      detailJa: 'プリセットストアが接続されていないため検証できませんでした。',
      fixActionId: 'auto_repair_preset',
    });
  }

  // 5. Discovered models count (> 0)
  let discoveredItems = [];
  try {
    const rawModels = typeof discoverModelsFn === 'function'
      ? await discoverModelsFn({ workspaceRoot, env: safeEnv })
      : await defaultDiscoverModels(safeEnv);
    discoveredItems = Array.isArray(rawModels) ? rawModels : [];
  } catch {
    discoveredItems = [];
  }
  const discoveredModelCount = discoveredItems.filter((item) => {
    if (!item || typeof item !== 'object') return false;
    return item.kind === undefined || item.kind === 'model';
  }).length;

  if (discoveredModelCount > 0) {
    checks.push({
      id: 'discovered_models',
      titleJa: 'ローカルモデル検出',
      status: 'ok',
      detailJa: `${discoveredModelCount} 件のモデルファイルを検出しました。`,
    });
  } else {
    checks.push({
      id: 'discovered_models',
      titleJa: 'ローカルモデル検出',
      status: 'warn',
      detailJa: 'ローカルモデルが 0 件です。モデルディレクトリ（例: /mnt/k-drive/Models）を追加してください。',
      fixActionId: 'add_model_dir',
    });
  }

  // 6. CPU Vision enforcement (< 22 GiB)
  const vramTotalGib = typeof preflight?.vram?.totalGib === 'number' && Number.isFinite(preflight.vram.totalGib)
    ? preflight.vram.totalGib
    : null;
  const belowVisionThreshold = preflight?.vram?.belowVisionGpuThreshold === true ||
    (vramTotalGib !== null && vramTotalGib < VISION_GPU_THRESHOLD_GIB) ||
    vramTotalGib === null;
  const configuredVisionMode = String(
    presetStatus?.effectiveConfig?.visionMode ??
    safeEnv.STRATA_VISION_MODE ??
    'cpu',
  ).trim().toLowerCase();

  if (belowVisionThreshold && configuredVisionMode === 'gpu') {
    checks.push({
      id: 'cpu_vision_enforcement',
      titleJa: 'CPU Vision 強制チェック (<22 GiB)',
      status: 'error',
      detailJa: `VRAM ${vramTotalGib !== null ? `${vramTotalGib} GiB` : '<22 GiB'} 環境で visionMode='gpu' が指定されています。VRAM枯渇を防ぐため 'cpu' が必須です。`,
      fixActionId: 'auto_repair_preset',
    });
  } else {
    checks.push({
      id: 'cpu_vision_enforcement',
      titleJa: 'CPU Vision 強制チェック (<22 GiB)',
      status: 'ok',
      detailJa: belowVisionThreshold
        ? `VRAM ${vramTotalGib !== null ? `${vramTotalGib} GiB` : '<22 GiB'} 環境で CPU Vision ('${configuredVisionMode || 'cpu'}') が維持されています。`
        : `VRAM ${vramTotalGib} GiB 環境（閾値 ${VISION_GPU_THRESHOLD_GIB} GiB 以上）のため Vision モード '${configuredVisionMode}' が許可されています。`,
    });
  }

  // Optional autostart status check (only appended when provided)
  if (autostartStatus && typeof autostartStatus === 'object') {
    const enabled = Boolean(autostartStatus.enabled ?? autostartStatus.ok);
    checks.push({
      id: 'autostart_status',
      titleJa: '自動起動ステータス',
      status: enabled ? 'ok' : 'warn',
      detailJa: enabled
        ? '自動起動設定は有効です。'
        : '自動起動は無効または未構成です。',
    });
  }

  let errorCount = 0;
  let warnCount = 0;
  for (const check of checks) {
    if (check.status === 'error') errorCount += 1;
    else if (check.status === 'warn') warnCount += 1;
  }

  const overallStatus = errorCount > 0 ? 'ERROR' : warnCount > 0 ? 'WARN' : 'READY';
  const ok = overallStatus === 'READY';
  const summaryJa = overallStatus === 'READY'
    ? `診断完了: READY（全${checks.length}項目正常・プリセット: ${activePresetId ?? 'なし'}・検出モデル: ${discoveredModelCount}件）`
    : overallStatus === 'WARN'
      ? `診断完了: WARN（警告 ${warnCount}件 / エラー ${errorCount}件・プリセット: ${activePresetId ?? '未設定'}・検出モデル: ${discoveredModelCount}件）`
      : `診断完了: ERROR（エラー ${errorCount}件 / 警告 ${warnCount}件・自動修復の実行を推奨します）`;

  return {
    ok,
    overallStatus,
    generatedAt: new Date().toISOString(),
    summaryJa,
    checks,
    effectiveEnvSummary: buildEffectiveEnvSummary(safeEnv, forbiddenFound),
    activePresetId,
    discoveredModelCount,
  };
}

/**
 * Performs non-destructive automatic fixes and returns the updated Doctor report.
 */
export async function runZeroCliAutoRepair({
  workspaceRoot = process.cwd(),
  env = process.env,
  presetStore = null,
  settingsStore = null,
  preflightFn = null,
  discoverModelsFn = null,
  autostartStatus = null,
  fsApi = fs,
} = {}) {
  const actionsTakenJa = [];
  const repairedEnv = { ...(env && typeof env === 'object' ? env : {}) };

  // 1. Enforce required RX 7800 XT runtime environment invariants in staged env
  for (const [key, expected] of Object.entries(ENFORCED_ENV_DEFAULTS)) {
    if (repairedEnv[key] !== expected) {
      repairedEnv[key] = expected;
      actionsTakenJa.push(`環境変数 ${key}='${expected}' をステージング環境に強制適用しました。`);
    }
  }

  // 2. Clear forbidden env keys from effective snapshot
  for (const key of FORBIDDEN_ENV_KEYS) {
    if (Object.prototype.hasOwnProperty.call(repairedEnv, key) && isNonEmptyValue(repairedEnv[key])) {
      delete repairedEnv[key];
      actionsTakenJa.push(`禁止環境変数 ${key} を有効スナップショットから除去しました。`);
    }
  }

  // 3. Reset corrupt/invalid preset or GPU Vision misconfiguration to safe RX 7800 XT default
  if (presetStore && typeof presetStore.getStatus === 'function' && typeof presetStore.applyPreset === 'function') {
    let status = null;
    try {
      status = await presetStore.getStatus();
    } catch {
      status = null;
    }
    const activePresetId = typeof status?.activePresetId === 'string' && status.activePresetId.trim()
      ? status.activePresetId.trim()
      : null;
    const presetsMap = status?.presets && typeof status.presets === 'object' && !Array.isArray(status.presets)
      ? status.presets
      : null;
    const presetValid = Boolean(
      activePresetId &&
      (!presetsMap || Object.prototype.hasOwnProperty.call(presetsMap, activePresetId)),
    );
    const visionMode = String(status?.effectiveConfig?.visionMode ?? 'cpu').trim().toLowerCase();

    if (!presetValid || visionMode === 'gpu') {
      const nextConfig = {
        ...(status?.effectiveConfig && typeof status.effectiveConfig === 'object' && !Array.isArray(status.effectiveConfig)
          ? status.effectiveConfig
          : {}),
        visionMode: 'cpu',
      };
      await presetStore.applyPreset({
        presetId: DEFAULT_REPAIR_PRESET_ID,
        osProfile: DEFAULT_OS_PROFILE,
        currentConfig: nextConfig,
      });
      actionsTakenJa.push(
        `プリセットを '${DEFAULT_REPAIR_PRESET_ID}'（${DEFAULT_OS_PROFILE}, visionMode: 'cpu'）へ修復しました。`,
      );
    }
  }

  // Also ensure staged env does not force GPU vision mode
  if (String(repairedEnv.STRATA_VISION_MODE ?? '').trim().toLowerCase() === 'gpu') {
    repairedEnv.STRATA_VISION_MODE = 'cpu';
    actionsTakenJa.push("環境変数 STRATA_VISION_MODE を 'cpu' へ修正しました。");
  }

  // 4. Register /mnt/k-drive/Models if present on disk
  if (pathExistsSafe(fsApi, DEFAULT_MODEL_MOUNT_DIR)) {
    const resolvedMount = path.resolve(DEFAULT_MODEL_MOUNT_DIR);
    let registeredInStore = false;

    if (settingsStore && typeof settingsStore === 'object') {
      if (typeof settingsStore.addModelDir === 'function') {
        const res = await settingsStore.addModelDir(resolvedMount);
        if (res !== false) {
          registeredInStore = true;
        }
      } else if (typeof settingsStore.getModelDirs === 'function' && typeof settingsStore.setModelDirs === 'function') {
        const existing = await settingsStore.getModelDirs();
        const list = Array.isArray(existing) ? existing.map(String) : [];
        if (!list.includes(resolvedMount)) {
          await settingsStore.setModelDirs([...list, resolvedMount]);
          registeredInStore = true;
        }
      } else if (typeof settingsStore.update === 'function') {
        const current = typeof settingsStore.get === 'function' ? await settingsStore.get() : {};
        const list = Array.isArray(current?.modelDirs) ? current.modelDirs.map(String) : [];
        if (!list.includes(resolvedMount)) {
          await settingsStore.update({ ...current, modelDirs: [...list, resolvedMount] });
          registeredInStore = true;
        }
      }
    }

    const extraDirs = splitColonPaths(repairedEnv.STRATA_EXTRA_MODEL_DIRS);
    const primaryDir = isNonEmptyValue(repairedEnv.STRATA_MODELS_DIR)
      ? repairedEnv.STRATA_MODELS_DIR.trim()
      : '';
    const alreadyInEnv = primaryDir === resolvedMount || extraDirs.includes(resolvedMount);
    if (!alreadyInEnv) {
      repairedEnv.STRATA_EXTRA_MODEL_DIRS = [...extraDirs, resolvedMount].join(':');
      actionsTakenJa.push(`検出されたモデルディレクトリ ${resolvedMount} を STRATA_EXTRA_MODEL_DIRS に追加しました。`);
    } else if (registeredInStore) {
      actionsTakenJa.push(`検出されたモデルディレクトリ ${resolvedMount} を設定ストアに登録しました。`);
    }
  }

  const reportAfter = await buildZeroCliDoctorReport({
    workspaceRoot,
    env: repairedEnv,
    preflightFn,
    presetStore,
    discoverModelsFn,
    autostartStatus,
  });

  return {
    ok: true,
    actionsTakenJa,
    reportAfter,
  };
}

/**
 * Produces a JSON-serializable, secret-redacted support bundle safe to share.
 * Env vars outside STRATA_*, ROCM_*, HIP_*, HSA_*, WEBKIT_* are dropped/redacted.
 */
export function buildSanitizedSupportBundle({
  report = null,
  presetStatus = null,
  jobsSummary = null,
} = {}) {
  const sanitizedReport = sanitizeValue(report);
  const sanitizedPresetStatus = sanitizeValue(presetStatus);
  const sanitizedJobsSummary = sanitizeValue(jobsSummary);

  return {
    schemaVersion: 1,
    bundleType: 'rx7800xt-zero-cli-support-bundle',
    generatedAt: new Date().toISOString(),
    redactionPolicy: {
      allowedEnvPrefixes: [...SUPPORT_BUNDLE_ENV_PREFIXES],
      scrubbedHomePaths: true,
      scrubbedTokenPatterns: true,
    },
    report: sanitizedReport,
    presetStatus: sanitizedPresetStatus,
    jobsSummary: sanitizedJobsSummary,
  };
}
