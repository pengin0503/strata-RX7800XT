/**
 * Zone-A Tier-0 WinRT OCR & Mode-A CPU Vision Router (RX 7800 XT / WDDM 0-SSD)
 *
 * Strata v0.2.29 AMD HIP Vision Guardrail (upstream commits 6ea47f11ad & 455f54978f):
 * - On AMD HIP `.strata` tiers (Compact / Balanced / Ultra), passing `--vision`
 *   reserves VRAM for the vision reader at startup because Control's
 *   `qwen4_kind._with_vision_reserve` only emits `--vision-reserve-mib 0` on CUDA.
 * - Measured on RX 7900 XT 20 GB (Ultra, rx7900 0.1.76): card experts fell
 *   97.3% -> 78.8% and decode dropped 70.3 -> 22.9 tok/s before any image was sent.
 * - Therefore `.strata` tiers on AMD HIP default to native vision OFF with explicit
 *   reason `amd_hip_vision_reserve_eviction` unless explicitly overridden, while
 *   keeping Zone-A zero-VRAM Tier-0 WinRT OCR and Mode-A CPU Vision routing intact.
 */
export const VISION_IDLE_UNLOAD_MS = 120_000;
export const GARBAGE_RATIO_THRESHOLD = 0.20;
export const MODE_A_ESTIMATED_RAM_MIB = 1044;
export const MAX_OCR_TEXT_CHARS = 65_536;
const MAX_TIMEOUT_MS = 2_147_483_647;

export const TIER0_ELIGIBLE_HINTS = Object.freeze(['error_dialog', 'terminal', 'log', 'hwinfo']);
const TIER0_HINT_SET = new Set(TIER0_ELIGIBLE_HINTS);

export const STRATA_VISION_BACKENDS = Object.freeze({
  cuda: true,
  hip: false,
  sycl: false,
  metal: true,
});
export const STRATA_VISION_TIERS = Object.freeze(['compact', 'balanced', 'ultra']);

export const AMD_HIP_VISION_GUARD_REASON = 'amd_hip_vision_reserve_eviction';
export const NATIVE_VISION_CLI_FLAGS = Object.freeze([
  '--vision',
  '--vision-device',
  '--vision-reserve-mib',
]);
const NATIVE_VISION_FLAG_SET = new Set(NATIVE_VISION_CLI_FLAGS);

const JP_CHAR_CLASS =
  '[\\u3001-\\u303F\\u3040-\\u309F\\u30A0-\\u30FF\\u31F0-\\u31FF\\u3400-\\u4DBF\\u4E00-\\u9FFF\\uF900-\\uFAFF\\uFF01-\\uFF60\\uFFE0-\\uFFE6]';
const CJK_INTER_SPACE_RE = new RegExp(`(?<=${JP_CHAR_CLASS})[ \\t]+(?=${JP_CHAR_CLASS})`, 'gu');
const CONTROL_OR_REPLACEMENT_RE = /[\uFFFD\u0000-\u001F\u007F-\u009F\uE000-\uF8FF]|\p{Cc}|\p{Cs}|\p{Co}|\p{Cn}/u;
const MOJIBAKE_SYMBOL_RE = /[\u2500-\u25FF\u00A1-\u00AF\u00B4\u00B8\u00BF]/u;
const MEANINGFUL_CHAR_RE = /[\p{L}\p{N}\u3001-\u303F]/u;

function normalizeBackend(backend) {
  const raw = typeof backend === 'string' ? backend.trim().toLowerCase() : '';
  if (!raw) return 'hip';
  if (raw === 'rocm' || raw === 'amd' || raw === 'amd_hip') return 'hip';
  return raw;
}

function inferTier(tier, modelPath) {
  const explicit = typeof tier === 'string' ? tier.trim().toLowerCase() : '';
  if (explicit) return explicit;
  const pathStr = typeof modelPath === 'string' ? modelPath.toLowerCase() : '';
  for (const candidate of STRATA_VISION_TIERS) {
    if (pathStr.includes(candidate)) return candidate;
  }
  return '';
}

function inferModelFormat(modelFormat, modelPath) {
  const explicit = typeof modelFormat === 'string' ? modelFormat.trim().toLowerCase() : '';
  if (explicit === 'gguf' || explicit === '.gguf') return 'gguf';
  if (explicit === 'strata' || explicit === '.strata' || explicit === 'mix1' || explicit === '.mix1') return 'strata';
  const pathStr = typeof modelPath === 'string' ? modelPath.trim().toLowerCase() : '';
  if (pathStr.endsWith('.gguf')) return 'gguf';
  if (pathStr.endsWith('.strata') || pathStr.endsWith('.mix1')) return 'strata';
  return 'strata';
}

function isVisionExplicitlyOff(requestedVision) {
  if (requestedVision === false) return true;
  if (typeof requestedVision === 'string') {
    const v = requestedVision.trim().toLowerCase();
    return v === 'no' || v === 'off' || v === 'false' || v === 'none';
  }
  return false;
}

export function stripNativeStrataVisionArgs(args) {
  if (!Array.isArray(args)) return [];
  const out = [];
  for (let i = 0; i < args.length; i += 1) {
    const token = String(args[i] ?? '');
    const eqIdx = token.indexOf('=');
    const flagName = eqIdx >= 0 ? token.slice(0, eqIdx) : token;
    if (NATIVE_VISION_FLAG_SET.has(flagName)) {
      if (eqIdx < 0 && i + 1 < args.length && !String(args[i + 1] ?? '').startsWith('-')) {
        i += 1;
      }
      continue;
    }
    out.push(args[i]);
  }
  return out;
}

export function hasNativeStrataVisionArg(args) {
  if (!Array.isArray(args)) return false;
  return args.some((arg) => {
    const token = String(arg ?? '');
    const eqIdx = token.indexOf('=');
    const flagName = eqIdx >= 0 ? token.slice(0, eqIdx) : token;
    return flagName === '--vision';
  });
}

export function evaluateStrataNativeVisionPolicy(options = {}) {
  const {
    backend = 'hip',
    modelFormat = '',
    tier = '',
    modelPath = '',
    requestedVision = 'auto',
    allowAmdHipNativeVision = false,
    overrideAmdHipVision = false,
    visionReserveMibSupported = false,
    args = null,
  } = options && typeof options === 'object' ? options : {};
  const normalizedBackend = normalizeBackend(backend);
  const normalizedFormat = inferModelFormat(modelFormat, modelPath);
  const normalizedTier = inferTier(tier, modelPath);
  const explicitlyOff = isVisionExplicitlyOff(requestedVision);
  const hasArgs = Array.isArray(args);
  const isStrataModel = normalizedFormat === 'strata';

  if (!isStrataModel) {
    const allowed = !explicitlyOff;
    return {
      backend: normalizedBackend,
      modelFormat: normalizedFormat,
      tier: normalizedTier || null,
      nativeVisionAllowed: allowed,
      visionReady: allowed,
      overridden: false,
      reason: allowed ? 'gguf_separate_vision_path' : 'vision_disabled_by_request',
      fallbackRoute: 'external_zero_vram',
      stripFlags: allowed ? [] : [...NATIVE_VISION_CLI_FLAGS],
      ...(hasArgs ? { sanitizedArgs: allowed ? [...args] : stripNativeStrataVisionArgs(args) } : {}),
    };
  }

  if (normalizedBackend === 'hip') {
    const hipOverride = allowAmdHipNativeVision === true || overrideAmdHipVision === true;
    const reserveSafe = visionReserveMibSupported === true;
    if (!hipOverride && !reserveSafe) {
      return {
        backend: normalizedBackend,
        modelFormat: normalizedFormat,
        tier: normalizedTier || null,
        nativeVisionAllowed: false,
        visionReady: false,
        overridden: false,
        reason: AMD_HIP_VISION_GUARD_REASON,
        fallbackRoute: 'external_zero_vram',
        stripFlags: [...NATIVE_VISION_CLI_FLAGS],
        ...(hasArgs ? { sanitizedArgs: stripNativeStrataVisionArgs(args) } : {}),
      };
    }
    const allowed = !explicitlyOff;
    return {
      backend: normalizedBackend,
      modelFormat: normalizedFormat,
      tier: normalizedTier || null,
      nativeVisionAllowed: allowed,
      visionReady: allowed,
      overridden: hipOverride,
      reason: explicitlyOff
        ? 'vision_disabled_by_request'
        : reserveSafe
          ? 'hip_vision_reserve_supported'
          : 'explicit_amd_hip_override',
      fallbackRoute: 'external_zero_vram',
      stripFlags: allowed ? [] : [...NATIVE_VISION_CLI_FLAGS],
      ...(hasArgs ? { sanitizedArgs: allowed ? [...args] : stripNativeStrataVisionArgs(args) } : {}),
    };
  }

  if (STRATA_VISION_BACKENDS[normalizedBackend] !== true) {
    return {
      backend: normalizedBackend,
      modelFormat: normalizedFormat,
      tier: normalizedTier || null,
      nativeVisionAllowed: false,
      visionReady: false,
      overridden: false,
      reason: 'unmeasured_backend_vision_disabled',
      fallbackRoute: 'external_zero_vram',
      stripFlags: [...NATIVE_VISION_CLI_FLAGS],
      ...(hasArgs ? { sanitizedArgs: stripNativeStrataVisionArgs(args) } : {}),
    };
  }

  const allowed = !explicitlyOff;
  return {
    backend: normalizedBackend,
    modelFormat: normalizedFormat,
    tier: normalizedTier || null,
    nativeVisionAllowed: allowed,
    visionReady: allowed,
    overridden: false,
    reason: allowed ? 'backend_vision_supported' : 'vision_disabled_by_request',
    fallbackRoute: 'external_zero_vram',
    stripFlags: allowed ? [] : [...NATIVE_VISION_CLI_FLAGS],
    ...(hasArgs ? { sanitizedArgs: allowed ? [...args] : stripNativeStrataVisionArgs(args) } : {}),
  };
}

export function buildNoVisionRetryPlan(options = {}) {
  const {
    modelFormat = '',
    modelPath = '',
    args = [],
    retrySafer = true,
  } = options && typeof options === 'object' ? options : {};
  const normalizedFormat = inferModelFormat(modelFormat, modelPath);
  const canRetry = retrySafer !== false && normalizedFormat === 'strata' && hasNativeStrataVisionArg(args);
  if (!canRetry) {
    return {
      shouldRetry: false,
      persistConfig: false,
      reason: 'no_vision_retry_not_applicable',
      retryArgs: Array.isArray(args) ? [...args] : [],
    };
  }
  return {
    shouldRetry: true,
    persistConfig: false,
    reason: 'retry_without_native_vision_reader',
    retryArgs: stripNativeStrataVisionArgs(args),
  };
}

export function cleanWinRtOcrJapanese(text) {
  if (typeof text !== 'string' || text.length === 0) return '';
  const bounded = text.length > MAX_OCR_TEXT_CHARS ? text.slice(0, MAX_OCR_TEXT_CHARS) : text;
  return bounded
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map((line) => line.replace(CJK_INTER_SPACE_RE, '').replace(/[ \t]+$/g, ''))
    .join('\n')
    .trim();
}

export function computeGarbageRatio(text) {
  if (typeof text !== 'string') return 1.0;
  const bounded = text.length > MAX_OCR_TEXT_CHARS ? text.slice(0, MAX_OCR_TEXT_CHARS) : text;
  const tokens = bounded.trim().split(/\s+/).filter(Boolean);
  if (tokens.length === 0) return 1.0;
  let totalChars = 0;
  let garbageChars = 0;
  for (const token of tokens) {
    const chars = [...token];
    totalChars += chars.length;
    if (!MEANINGFUL_CHAR_RE.test(token)) {
      garbageChars += chars.length;
      continue;
    }
    for (const ch of chars) {
      if (CONTROL_OR_REPLACEMENT_RE.test(ch) || MOJIBAKE_SYMBOL_RE.test(ch)) garbageChars += 1;
    }
  }
  return totalChars === 0 ? 1.0 : Math.min(1, Math.max(0, garbageChars / totalChars));
}

export function routeVisionRequest(options = {}) {
  const {
    hint = '',
    ocrText = '',
    hasDiagram = false,
    width = 0,
    height = 0,
    backend = 'hip',
    modelFormat = '',
    tier = '',
    modelPath = '',
    requestedVision = 'auto',
    allowAmdHipNativeVision = false,
    overrideAmdHipVision = false,
    visionReserveMibSupported = false,
    args = null,
  } = options && typeof options === 'object' ? options : {};
  const normalizedHint = typeof hint === 'string' ? hint.trim().toLowerCase() : '';
  const cleanedText = cleanWinRtOcrJapanese(ocrText);
  const garbageRatio = computeGarbageRatio(cleanedText);
  void width;
  void height;

  const policy = evaluateStrataNativeVisionPolicy({
    backend,
    modelFormat,
    tier,
    modelPath,
    requestedVision,
    allowAmdHipNativeVision,
    overrideAmdHipVision,
    visionReserveMibSupported,
    args,
  });

  const nativeVision = {
    enabled: policy.nativeVisionAllowed,
    visionReady: policy.visionReady,
    backend: policy.backend,
    modelFormat: policy.modelFormat,
    tier: policy.tier,
    overridden: policy.overridden,
    reason: policy.reason,
    ...(policy.sanitizedArgs ? { sanitizedArgs: policy.sanitizedArgs } : {}),
  };

  if (TIER0_HINT_SET.has(normalizedHint) && !hasDiagram && cleanedText.length > 0 && garbageRatio < GARBAGE_RATIO_THRESHOLD) {
    return {
      route: 'tier0_winrt_ocr',
      gpu: false,
      vramMib: 0,
      cleanedText,
      garbageRatio,
      nativeVision,
    };
  }
  return {
    route: 'mode_a_cpu_vision',
    gpu: false,
    vramMib: 0,
    detectedLabelsPrefix: cleanedText ? `[Detected Labels]\n${cleanedText}` : '',
    garbageRatio,
    nativeVision,
  };
}

export function createVisionRouter(options = {}) {
  const {
    idleUnloadMs = VISION_IDLE_UNLOAD_MS,
    onUnload = null,
    nowFn = Date.now,
    defaultBackend = 'hip',
    defaultModelFormat = 'strata',
    defaultTier = '',
    allowAmdHipNativeVision = false,
  } = options && typeof options === 'object' ? options : {};
  if (typeof nowFn !== 'function') throw new TypeError('nowFn must be a function');
  const normalizedIdleMs =
    typeof idleUnloadMs === 'number' && Number.isFinite(idleUnloadMs) && idleUnloadMs >= 0
      ? Math.min(idleUnloadMs, MAX_TIMEOUT_MS)
      : VISION_IDLE_UNLOAD_MS;
  function safeNow(override) {
    if (override !== undefined) {
      if (typeof override === 'number' && Number.isFinite(override)) return override;
      return Date.now();
    }
    try {
      const ts = nowFn();
      return typeof ts === 'number' && Number.isFinite(ts) ? ts : Date.now();
    } catch {
      return Date.now();
    }
  }
  let loaded = false;
  let lastUsedAt = null;
  let loadCount = 0;
  let unloadCount = 0;
  let timer = null;

  function evaluateNativeVisionPolicy(overrides = {}) {
    const safeOverrides = overrides && typeof overrides === 'object' ? overrides : {};
    return evaluateStrataNativeVisionPolicy({
      backend: defaultBackend,
      modelFormat: defaultModelFormat,
      tier: defaultTier,
      allowAmdHipNativeVision,
      ...safeOverrides,
    });
  }

  function clearIdleTimer() {
    if (timer !== null) { clearTimeout(timer); timer = null; }
  }

  function unload(reason = 'manual', now) {
    const ts = safeNow(now);
    clearIdleTimer();
    if (!loaded) return false;
    loaded = false;
    lastUsedAt = null;
    unloadCount += 1;
    if (typeof onUnload === 'function') {
      try {
        const res = onUnload({ reason, unloadedAt: ts, unloadCount });
        if (res && typeof res.catch === 'function') res.catch(() => {});
      } catch { /* isolate callback errors from timer/unload lifecycle */ }
    }
    return true;
  }

  function scheduleIdleTimer(delayMs = normalizedIdleMs) {
    clearIdleTimer();
    if (!loaded || !Number.isFinite(delayMs)) return;
    const boundedDelay = Math.min(Math.max(0, Math.floor(delayMs)), MAX_TIMEOUT_MS);
    timer = setTimeout(() => {
      timer = null;
      if (!loaded || lastUsedAt === null) return;
      const now = safeNow();
      const elapsed = now - lastUsedAt;
      if (elapsed >= normalizedIdleMs) unload('idle_timeout', now);
      else scheduleIdleTimer(Math.max(1, normalizedIdleMs - elapsed));
    }, boundedDelay);
    if (typeof timer.unref === 'function') timer.unref();
  }

  function tick(now) {
    if (!loaded || lastUsedAt === null) return false;
    const ts = safeNow(now);
    return ts - lastUsedAt >= normalizedIdleMs ? unload('idle_timeout', ts) : false;
  }

  function route(request = {}) {
    const safeRequest = request && typeof request === 'object' ? request : {};
    const decision = routeVisionRequest({
      backend: defaultBackend,
      modelFormat: defaultModelFormat,
      tier: defaultTier,
      allowAmdHipNativeVision,
      ...safeRequest,
    });
    if (decision.route === 'mode_a_cpu_vision') {
      const now = safeNow();
      if (!loaded) { loaded = true; loadCount += 1; }
      lastUsedAt = now;
      scheduleIdleTimer(normalizedIdleMs);
    }
    return { ...decision, loaded };
  }

  function getStatus(now) {
    const ts = safeNow(now);
    const idleMs = loaded && lastUsedAt !== null ? Math.max(0, ts - lastUsedAt) : 0;
    const residentRamMib = loaded ? MODE_A_ESTIMATED_RAM_MIB : 0;
    const nativeVisionPolicy = evaluateNativeVisionPolicy();
    return {
      zone: 'zone_a',
      component: 'vision_router',
      loaded,
      gpu: false,
      vramMib: 0,
      ramMib: residentRamMib,
      estimatedRamGib: loaded ? 1.02 : 0,
      idleUnloadMs: normalizedIdleMs,
      lastUsedAt,
      idleMs,
      loadCount,
      unloadCount,
      canEvict: loaded,
      nativeVisionPolicy,
      ramGuard: { component: 'zone_a_cpu_vision', residentRamMib, vramMib: 0, loaded, evictable: loaded },
    };
  }

  return {
    get loaded() { return loaded; },
    route,
    tick,
    unload,
    getStatus,
    evaluateNativeVisionPolicy,
    dispose: () => unload('dispose'),
  };
}

/**
 * Strata 0.2.36 Smart Vision Mode Auto-Routing Policy (--vision-mode auto|cpu|gpu).
 * - On `auto`:
 *   - Unified-memory hosts -> `gpu` (1.75 GiB shared VRAM)
 *   - Discrete GPUs >= 24 GiB -> `gpu` (1.75 GiB VRAM)
 *   - Discrete GPUs < 22 GiB (including RX 7800 XT 16 GB) or unknown/tight VRAM -> `cpu` (0.00 GiB VRAM)
 * - Explicit `cpu` or `gpu` overrides are always honored.
 */
export const VISION_MODE_VALUES = Object.freeze(['auto', 'cpu', 'gpu']);
export const DISCRETE_CPU_VISION_MAX_VRAM_GIB = 22;
export const DISCRETE_GPU_VISION_MIN_VRAM_GIB = 24;
export const GPU_VISION_ESTIMATED_VRAM_GIB = 1.75;
export const CPU_VISION_ESTIMATED_VRAM_GIB = 0.00;

export function resolveVisionMode({ vramGib = 0, unifiedMemory = false, requestedMode = 'auto' } = {}) {
  const rawMode = typeof requestedMode === 'string' ? requestedMode.trim().toLowerCase() : '';
  const mode = rawMode || 'auto';

  if (mode === 'cpu') {
    return {
      mode: 'cpu',
      requestedMode: 'cpu',
      gpu: false,
      estimatedVramGib: CPU_VISION_ESTIMATED_VRAM_GIB,
      overridden: true,
      reason: 'explicit_cpu_override',
    };
  }
  if (mode === 'gpu') {
    return {
      mode: 'gpu',
      requestedMode: 'gpu',
      gpu: true,
      estimatedVramGib: GPU_VISION_ESTIMATED_VRAM_GIB,
      overridden: true,
      reason: 'explicit_gpu_override',
    };
  }
  if (mode !== 'auto') {
    return {
      mode: 'cpu',
      requestedMode: mode,
      gpu: false,
      estimatedVramGib: CPU_VISION_ESTIMATED_VRAM_GIB,
      overridden: false,
      reason: 'invalid_mode_fallback_cpu',
    };
  }

  if (unifiedMemory === true) {
    return {
      mode: 'gpu',
      requestedMode: 'auto',
      gpu: true,
      estimatedVramGib: GPU_VISION_ESTIMATED_VRAM_GIB,
      overridden: false,
      reason: 'auto_unified_memory_gpu',
    };
  }

  const normalizedVramGib = typeof vramGib === 'number' && Number.isFinite(vramGib) ? vramGib : 0;
  if (normalizedVramGib >= DISCRETE_GPU_VISION_MIN_VRAM_GIB) {
    return {
      mode: 'gpu',
      requestedMode: 'auto',
      gpu: true,
      estimatedVramGib: GPU_VISION_ESTIMATED_VRAM_GIB,
      overridden: false,
      reason: 'auto_discrete_24gib_plus_gpu',
    };
  }

  return {
    mode: 'cpu',
    requestedMode: 'auto',
    gpu: false,
    estimatedVramGib: CPU_VISION_ESTIMATED_VRAM_GIB,
    overridden: false,
    reason: normalizedVramGib < DISCRETE_CPU_VISION_MAX_VRAM_GIB
      ? 'auto_discrete_under_22gib_cpu'
      : 'auto_discrete_conservative_cpu',
  };
}

