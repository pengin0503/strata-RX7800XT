/**
 * RX 7800 XT Dual-OS Auto-Detection & Strictly Separated Runtime Profiles
 * Target repository: pengin0503/Strata (Desktop UI / Host Server)
 *
 * Design invariants:
 * - Zero external dependencies (pure Node.js ESM).
 * - OS numeric profiles are strictly separated (no shared base object / no merge).
 * - All profile tables, profile entries, and returned summaries are frozen via Object.freeze.
 * - Multi-GPU coexistence: never forbids NVIDIA/CUDA environment variables (e.g. CUDA_VISIBLE_DEVICES).
 */

export const OS_RUNTIME_PROFILES = Object.freeze({
  win11_wddm: Object.freeze({
    id: 'win11_wddm',
    platform: 'win32',
    displayAttachedOnDgpu: true,
    vramCapGiB: 14.50,
    vramCapMiB: 14848,
    ramSoftCapGiB: 24.50,
    ramHardCapGiB: 25.50,
    telemetrySource: 'hwinfo_vsb',
    hipGraphAllowed: false,
    hipGraphDefault: false,
    palDisableSdma: true,
    defaultModelsDir: 'K:\\Models',
    modelsReadOnly: true,
    tMemMaxC: 84,
    pptMaxW: 212,
    electricityRateJpyPerKwh: 31,
    verifyAsyncLaunchAllowed: false,
    recommendedEnv: Object.freeze({
      STRATA_HIP_GRAPH: '0',
      STRATA_HIP_SAFE_CAP_MIB: '14848',
    }),
  }),

  linux_rocm_display: Object.freeze({
    id: 'linux_rocm_display',
    platform: 'linux',
    displayAttachedOnDgpu: true,
    vramCapGiB: 15.00,
    vramCapMiB: 15360,
    ramSoftCapGiB: 25.50,
    ramHardCapGiB: 26.50,
    telemetrySource: 'linux_sysfs_amdsmi',
    hipGraphAllowed: true,
    hipGraphDefault: false,
    palDisableSdma: false,
    defaultModelsDir: '/mnt/win_k/Models',
    modelsReadOnly: true,
    tMemMaxC: 84,
    pptMaxW: 212,
    electricityRateJpyPerKwh: 31,
    verifyAsyncLaunchAllowed: true,
    hipblasltTableDefault: 'on',
    recommendedEnv: Object.freeze({
      STRATA_HIPBLASLT_TABLE: 'on',
      STRATA_HIP_SAFE_CAP_MIB: '15360',
    }),
  }),

  linux_rocm_headless: Object.freeze({
    id: 'linux_rocm_headless',
    platform: 'linux',
    displayAttachedOnDgpu: false,
    vramCapGiB: 15.50,
    vramCapMiB: 15872,
    ramSoftCapGiB: 25.50,
    ramHardCapGiB: 26.50,
    telemetrySource: 'linux_sysfs_amdsmi',
    hipGraphAllowed: true,
    hipGraphDefault: false,
    palDisableSdma: false,
    defaultModelsDir: '/mnt/win_k/Models',
    modelsReadOnly: true,
    tMemMaxC: 84,
    pptMaxW: 212,
    electricityRateJpyPerKwh: 31,
    verifyAsyncLaunchAllowed: true,
    hipblasltTableDefault: 'on',
    recommendedEnv: Object.freeze({
      STRATA_HIPBLASLT_TABLE: 'on',
      STRATA_HIP_SAFE_CAP_MIB: '15872',
    }),
  }),
});

export const OS_RUNTIME_PROFILE_IDS = Object.freeze(Object.keys(OS_RUNTIME_PROFILES));

const FORBIDDEN_TRUTHY_ALL_OS_FLAGS = Object.freeze([
  Object.freeze({
    key: 'STRATA_KV_FP8',
    reasonJa: '全OSで KV Cache FP8 量子化（STRATA_KV_FP8=1）は禁止されています。',
    reasonEn: 'KV cache FP8 quantization (STRATA_KV_FP8=1) is forbidden on all OS profiles.',
  }),
  Object.freeze({
    key: 'STRATA_HC_Q8',
    reasonJa: '全OSで HC Q8 モード（STRATA_HC_Q8=1）は禁止されています。',
    reasonEn: 'HC Q8 mode (STRATA_HC_Q8=1) is forbidden on all OS profiles.',
  }),
]);

const FORBIDDEN_PRESENT_ALL_OS_VARS = Object.freeze([
  Object.freeze({
    key: 'STRATA_DRIVE_TEMP',
    reasonJa: '全OSで STRATA_DRIVE_TEMP の設定は禁止されています。',
    reasonEn: 'Setting STRATA_DRIVE_TEMP is forbidden on all OS profiles.',
  }),
  Object.freeze({
    key: 'GPU_MAX_HW_QUEUES',
    reasonJa: '全OSで GPU_MAX_HW_QUEUES の設定は禁止されています。',
    reasonEn: 'Setting GPU_MAX_HW_QUEUES is forbidden on all OS profiles.',
  }),
  Object.freeze({
    key: 'HSA_OVERRIDE_GFX_VERSION',
    reasonJa: '全OSで HSA_OVERRIDE_GFX_VERSION の設定は禁止されています（RX 7800 XT はネイティブ gfx1101）。',
    reasonEn: 'Setting HSA_OVERRIDE_GFX_VERSION is forbidden on all OS profiles (RX 7800 XT is native gfx1101).',
  }),
]);

const FORBIDDEN_TRUTHY_WIN11_WDDM_FLAGS = Object.freeze([
  Object.freeze({
    key: 'STRATA_HIP_GRAPH',
    reasonJa: 'Windows 11 WDDM プロファイルでは STRATA_HIP_GRAPH=1 は禁止されています。',
    reasonEn: 'STRATA_HIP_GRAPH=1 is forbidden on the Windows 11 WDDM profile.',
  }),
]);

const TRUTHY_FLAGS = new Set(['1', 'true', 'yes', 'on']);
const FALSY_FLAGS = new Set(['0', 'false', 'no', 'off']);

function safeString(value) {
  if (value === undefined || value === null) return '';
  return typeof value === 'symbol' ? value.toString() : String(value);
}

function normalizeFlag(value) {
  if (value === undefined || value === null || typeof value === 'symbol') return '';
  return String(value).trim().toLowerCase();
}

const isTruthyFlag = (value) => TRUTHY_FLAGS.has(normalizeFlag(value));
const isFalsyFlag = (value) => FALSY_FLAGS.has(normalizeFlag(value));
const hasNonEmptyValue = (value) => value !== undefined && value !== null && typeof value !== 'symbol' && String(value).trim().length > 0;

function resolveProfile(profileOrId) {
  const id = typeof profileOrId === 'string'
    ? profileOrId
    : (profileOrId && typeof profileOrId === 'object' ? profileOrId.id : null);

  if (typeof id !== 'string' || !Object.prototype.hasOwnProperty.call(OS_RUNTIME_PROFILES, id)) {
    throw new RangeError(`Unknown OS runtime profile: ${safeString(id)}`);
  }
  return OS_RUNTIME_PROFILES[id];
}

/**
 * Retrieve a frozen OS runtime profile by ID.
 * @param {string} profileId
 */
export function getOsRuntimeProfile(profileId) {
  return resolveProfile(profileId);
}

/**
 * Auto-detect the strictly separated RX 7800 XT OS runtime profile.
 *
 * @param {object} [options]
 * @param {string} [options.platform=process.platform] - Node.js platform string ('win32' | 'linux').
 * @param {boolean} [options.displayAttachedOnDgpu] - Whether a display is attached to the dGPU (Linux only).
 * @param {Record<string, string | undefined>} [options.env=process.env] - Environment variables map.
 * @returns {Readonly<object>} Frozen OS runtime profile.
 */
export function detectOsRuntimeProfile(options = {}) {
  const {
    platform = process.platform,
    displayAttachedOnDgpu,
    env = process.env,
  } = options && typeof options === 'object' ? options : {};
  const safeEnv = env && typeof env === 'object' ? env : {};
  const normalizedPlatform = typeof platform === 'string' ? platform.trim().toLowerCase() : '';

  if (normalizedPlatform !== 'win32' && normalizedPlatform !== 'linux') {
    throw new RangeError(`Unsupported platform for RX 7800 XT runtime profile: ${safeString(platform)}`);
  }

  const explicitProfile = hasNonEmptyValue(safeEnv.STRATA_OS_PROFILE)
    ? String(safeEnv.STRATA_OS_PROFILE).trim()
    : null;

  if (explicitProfile !== null) {
    const resolved = resolveProfile(explicitProfile);
    if (resolved.platform !== normalizedPlatform) {
      throw new RangeError(
        `Profile "${resolved.id}" cannot be used on platform "${normalizedPlatform}" (strict OS separation).`,
      );
    }
    return resolved;
  }

  if (normalizedPlatform === 'win32') {
    return OS_RUNTIME_PROFILES.win11_wddm;
  }

  // Linux ROCm: strictly separate display-attached vs headless profiles.
  if (typeof displayAttachedOnDgpu === 'boolean') {
    return displayAttachedOnDgpu
      ? OS_RUNTIME_PROFILES.linux_rocm_display
      : OS_RUNTIME_PROFILES.linux_rocm_headless;
  }

  if (isTruthyFlag(safeEnv.STRATA_DGPU_DISPLAY)) {
    return OS_RUNTIME_PROFILES.linux_rocm_display;
  }
  if (isFalsyFlag(safeEnv.STRATA_DGPU_DISPLAY)) {
    return OS_RUNTIME_PROFILES.linux_rocm_headless;
  }

  // A desktop session alone cannot identify the display GPU. Prefer the
  // launcher's DRM profile or explicit dGPU flag above, including iGPU output.
  if (hasNonEmptyValue(safeEnv.DISPLAY) || hasNonEmptyValue(safeEnv.WAYLAND_DISPLAY)) {
    return OS_RUNTIME_PROFILES.linux_rocm_display;
  }
  return OS_RUNTIME_PROFILES.linux_rocm_headless;
}

/** Alias for detectOsRuntimeProfile. */
export function resolveOsRuntimeProfile(options = {}) {
  return detectOsRuntimeProfile(options);
}

/** Frozen keys of every all-OS forbidden present variable (`FORBIDDEN_VAR_ALL_OS`).
 * Single source of truth for both run-config diagnostics and native spawn sanitization,
 * so a hard invariant such as STRATA_DRIVE_TEMP unset (0 B SSD spill) cannot drift. */
export function forbiddenPresentEnvKeys() {
  return Object.freeze(FORBIDDEN_PRESENT_ALL_OS_VARS.map(rule => rule.key));
}

// Copy before applying backend-specific settings. Never mutate the parent environment.
export function backendEnvironment(baseEnv) {
  const env = { ...baseEnv };
  for (const rule of FORBIDDEN_PRESENT_ALL_OS_VARS) delete env[rule.key];
  for (const rule of FORBIDDEN_TRUTHY_ALL_OS_FLAGS) env[rule.key] = '0';
  return env;
}

/** For advisory displays only: never substitute another OS's limits when
 * the profile cannot be resolved. Runtime selection itself stays strict. */
export function reportingOsRuntimeProfile(options) {
  try {
    return detectOsRuntimeProfile(options);
  } catch (error) {
    if (error instanceof RangeError) return null;
    throw error;
  }
}

/**
 * Validate runtime environment variables against global and OS-specific forbidden flags.
 *
 * @param {string | Readonly<object>} profileId - Profile ID or profile object.
 * @param {Record<string, string | undefined>} [env={}] - Environment variables to validate.
 * @returns {Readonly<{ ok: boolean, profileId: string, violations: ReadonlyArray<Readonly<object>> }>}
 */
export function validateRuntimeEnvForProfile(profileId, env = {}) {
  const profile = resolveProfile(profileId);
  const safeEnv = env && typeof env === 'object' ? env : {};
  const violations = [];

  const collectViolations = (rules, predicate, scope, code) => {
    for (const rule of rules) {
      const rawValue = safeEnv[rule.key];
      if (predicate(rawValue)) {
        violations.push(Object.freeze({
          key: rule.key,
          value: safeString(rawValue),
          scope,
          code,
          reasonJa: rule.reasonJa,
          reasonEn: rule.reasonEn,
        }));
      }
    }
  };

  collectViolations(FORBIDDEN_TRUTHY_ALL_OS_FLAGS, isTruthyFlag, 'all_os', 'FORBIDDEN_FLAG_ALL_OS');
  collectViolations(FORBIDDEN_PRESENT_ALL_OS_VARS, hasNonEmptyValue, 'all_os', 'FORBIDDEN_VAR_ALL_OS');
  if (profile.id === 'win11_wddm') {
    collectViolations(FORBIDDEN_TRUTHY_WIN11_WDDM_FLAGS, isTruthyFlag, 'win11_wddm_only', 'FORBIDDEN_FLAG_WIN11_WDDM');
  }

  return Object.freeze({
    ok: violations.length === 0,
    profileId: profile.id,
    violations: Object.freeze(violations),
  });
}

const DRAWER_METADATA_BY_PROFILE = Object.freeze({
  win11_wddm: Object.freeze({
    osValueJa: 'Windows 11 (WDDM)',
    osValueEn: 'Windows 11 (WDDM)',
    telemetryValueJa: 'HWiNFO VSB (hwinfo_vsb)',
    telemetryValueEn: 'HWiNFO VSB (hwinfo_vsb)',
    displayValueJa: 'dGPU 画面出力あり (WDDM デスクトップ)',
    displayValueEn: 'dGPU Display Attached (WDDM Desktop)',
    modelsValueJa: 'K:\\Models (NTFS 読み取り専用)',
    modelsValueEn: 'K:\\Models (NTFS Read-Only)',
  }),
  linux_rocm_display: Object.freeze({
    osValueJa: 'Ubuntu Linux (ROCm / 画面出力あり)',
    osValueEn: 'Ubuntu Linux (ROCm / Display Attached)',
    telemetryValueJa: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    telemetryValueEn: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    displayValueJa: 'dGPU 画面出力あり (Linux デスクトップ)',
    displayValueEn: 'dGPU Display Attached (Linux Desktop)',
    modelsValueJa: '/mnt/win_k/Models (NTFS 読み取り専用)',
    modelsValueEn: '/mnt/win_k/Models (NTFS Read-Only)',
  }),
  linux_rocm_headless: Object.freeze({
    osValueJa: 'Ubuntu Linux (ROCm / ヘッドレス)',
    osValueEn: 'Ubuntu Linux (ROCm / Headless)',
    telemetryValueJa: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    telemetryValueEn: 'Linux sysfs / amd-smi (linux_sysfs_amdsmi)',
    displayValueJa: 'ヘッドレス (dGPU 画面出力なし)',
    displayValueEn: 'Headless (No dGPU Display Output)',
    modelsValueJa: '/mnt/win_k/Models (NTFS 読み取り専用)',
    modelsValueEn: '/mnt/win_k/Models (NTFS Read-Only)',
  }),
});

/**
 * Build a bilingual (JA/EN) status summary object for the Desktop UI Drawer.
 *
 * @param {Readonly<object> | string} profile - Frozen runtime profile object or profile ID.
 * @returns {Readonly<object>} Frozen bilingual summary payload for Desktop UI Drawer.
 */
export function buildDrawerOsSummary(profile) {
  const resolved = resolveProfile(profile);
  const meta = DRAWER_METADATA_BY_PROFILE[resolved.id];
  const vramFormatted = `${resolved.vramCapGiB.toFixed(2)} GiB (${resolved.vramCapMiB} MiB)`;

  const os = Object.freeze({
    key: 'os',
    labelJa: 'OS名',
    labelEn: 'OS',
    valueJa: meta.osValueJa,
    valueEn: meta.osValueEn,
  });

  const vramCap = Object.freeze({
    key: 'vramCap',
    labelJa: 'VRAM上限',
    labelEn: 'VRAM Cap',
    valueJa: vramFormatted,
    valueEn: vramFormatted,
    vramCapGiB: resolved.vramCapGiB,
    vramCapMiB: resolved.vramCapMiB,
  });

  const telemetrySource = Object.freeze({
    key: 'telemetrySource',
    labelJa: 'テレメトリソース',
    labelEn: 'Telemetry Source',
    valueJa: meta.telemetryValueJa,
    valueEn: meta.telemetryValueEn,
    sourceId: resolved.telemetrySource,
  });

  const displayOutput = Object.freeze({
    key: 'displayOutput',
    labelJa: '画面出力状態',
    labelEn: 'Display Output',
    valueJa: meta.displayValueJa,
    valueEn: meta.displayValueEn,
    displayAttachedOnDgpu: resolved.displayAttachedOnDgpu,
  });

  const modelsPath = Object.freeze({
    key: 'modelsPath',
    labelJa: 'NTFS読み取り専用モデルパス',
    labelEn: 'Read-Only NTFS Models Path',
    valueJa: meta.modelsValueJa,
    valueEn: meta.modelsValueEn,
    path: resolved.defaultModelsDir,
    readOnly: resolved.modelsReadOnly,
  });

  return Object.freeze({
    profileId: resolved.id,
    os,
    vramCap,
    telemetrySource,
    displayOutput,
    modelsPath,
    items: Object.freeze([os, vramCap, telemetrySource, displayOutput, modelsPath]),
  });
}
