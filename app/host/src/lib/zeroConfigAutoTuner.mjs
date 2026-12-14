// Zero-latency 5-pillar Zero-Config Auto-Tuner & agy-style circular context ring math
// Designed for Strata's Tauri native desktop app (app/desktop/src-tauri + app/host/src).

import { DESKTOP_OS_CAPS_MIB } from "./mixServeDesktopBridge.mjs";

export const DEFAULT_INITIAL_CTX = 32768;

export const OS_PROFILES = Object.freeze({
  windows_11_wddm: Object.freeze({
    id: "windows_11_wddm",
    label: "Windows 11 (WDDM)",
    vramBudgetMib: DESKTOP_OS_CAPS_MIB.windows_11_wddm,
    safeCeilingMib: 14336,
    maxCtxTokens: 131072,
  }),
  ubuntu_2404_display: Object.freeze({
    id: "ubuntu_2404_display",
    label: "Ubuntu 24.04 (Display)",
    vramBudgetMib: DESKTOP_OS_CAPS_MIB.ubuntu_2404_display,
    safeCeilingMib: 14848,
    maxCtxTokens: 196608,
  }),
  ubuntu_2404_headless: Object.freeze({
    id: "ubuntu_2404_headless",
    label: "Ubuntu 24.04 (Headless iGPU)",
    vramBudgetMib: DESKTOP_OS_CAPS_MIB.ubuntu_2404_headless,
    safeCeilingMib: 15360,
    maxCtxTokens: 262144,
  }),
});

export const CONTEXT_TIERS = Object.freeze([
  8192,
  32768,
  65536,
  98304,
  131072,
  196608,
  262144,
]);

const INTENT_PRESETS = Object.freeze({
  code: Object.freeze({
    id: "code",
    label: "Code",
    temperature: 0.15,
    minP: 0.05,
    topP: 0.9,
    repeatPenalty: 1.05,
  }),
  analysis: Object.freeze({
    id: "analysis",
    label: "Analysis",
    temperature: 0.35,
    minP: 0.05,
    topP: 0.92,
    repeatPenalty: 1.06,
  }),
  chat: Object.freeze({
    id: "chat",
    label: "Chat",
    temperature: 0.6,
    minP: 0.06,
    topP: 0.95,
    repeatPenalty: 1.08,
  }),
  creative: Object.freeze({
    id: "creative",
    label: "Creative",
    temperature: 0.85,
    minP: 0.08,
    topP: 0.96,
    repeatPenalty: 1.1,
  }),
});

const CODE_REGEX =
  /(```|function\s+\w+|class\s+\w+|const\s+\w+|import\s+.+from|def\s+\w+|SELECT\s+.+FROM|stack trace|traceback|refactor|debug|compile|typescript|python|rust|hipcc|rocm|cmake|コード|実装|バグ|エラー|デバッグ|リファクタ)/i;
const ANALYSIS_REGEX =
  /(compare|benchmark|analy[sz]e|trade-?off|proof|derive|calculate|architecture|spec|比較|分析|検証|設計|ベンチマーク|計算|理由|根拠|トレードオフ)/i;
const CREATIVE_REGEX =
  /(story|poem|novel|lyrics|brainstorm|roleplay|imagine|rewrite creatively|小説|物語|詩|歌詞|ブレスト|アイデア出し|創作|キャラクター)/i;

function isNumericInput(value) {
  if (typeof value === "number") return Number.isFinite(value);
  if (typeof value === "string") return value.trim() !== "" && Number.isFinite(Number(value));
  return false;
}

function finiteNumber(value, fallback) {
  return isNumericInput(value) ? Number(value) : fallback;
}

function resolveProfileFailSafe(osProfile) {
  if (osProfile === undefined || osProfile === null) {
    return OS_PROFILES.ubuntu_2404_headless;
  }
  return Object.prototype.hasOwnProperty.call(OS_PROFILES, osProfile)
    ? OS_PROFILES[osProfile]
    : OS_PROFILES.windows_11_wddm;
}

/**
 * 0-latency heuristic intent classifier (runs synchronously in <0.1ms on the desktop UI thread).
 */
export function classifyPromptIntent(promptText = "") {
  const text = String(promptText ?? "").trim();
  if (!text) return INTENT_PRESETS.chat;
  if (CODE_REGEX.test(text)) return INTENT_PRESETS.code;
  if (ANALYSIS_REGEX.test(text)) return INTENT_PRESETS.analysis;
  if (CREATIVE_REGEX.test(text)) return INTENT_PRESETS.creative;
  return INTENT_PRESETS.chat;
}

/**
 * Pillar 2: Dynamic 0-SSD context window auto-growth (8K -> 32K -> 64K -> 96K -> 192K -> 256K).
 * Plan the next launch before 75% occupancy; this does not change the live window or measure SSD use.
 */
export function resolveDynamicContext({
  usedTokens = 0,
  currentCtx = 8192,
  osProfile = "ubuntu_2404_headless",
  growThresholdRatio = 0.75,
} = {}) {
  const profile = resolveProfileFailSafe(osProfile);
  const maxCtx = profile.maxCtxTokens;
  const safeUsed = Math.max(0, Math.floor(finiteNumber(usedTokens, 0)));
  const safeCurrent = Math.min(
    maxCtx,
    Math.max(CONTEXT_TIERS[0], Math.floor(finiteNumber(currentCtx, CONTEXT_TIERS[0])))
  );
  const safeRatio = Math.min(0.95, Math.max(0.25, finiteNumber(growThresholdRatio, 0.75)));

  const allowedTiers = CONTEXT_TIERS.filter((tier) => tier <= maxCtx);
  let targetCtx =
    allowedTiers.find((tier) => tier >= safeCurrent) ?? allowedTiers[allowedTiers.length - 1];

  const requiredCapacity = Math.ceil(safeUsed / safeRatio);
  if (requiredCapacity > targetCtx) {
    targetCtx =
      allowedTiers.find((tier) => tier >= requiredCapacity) ??
      allowedTiers[allowedTiers.length - 1];
  }

  return {
    osProfile: profile.id,
    vramBudgetMib: profile.vramBudgetMib,
    activeCtx: targetCtx,
    maxCtx,
    autoExpanded: targetCtx > safeCurrent,
    zeroSsdGuaranteed: false,
  };
}

/**
 * Pillar 3: Prompt-length-adaptive n_batch / n_ubatch sizing.
 */
export function resolveBatchSizes(promptTokens = 0) {
  const tokens = Math.max(0, Math.floor(finiteNumber(promptTokens, 0)));
  if (tokens <= 512) {
    return { nBatch: 512, nUbatch: 256 };
  }
  if (tokens <= 2048) {
    return { nBatch: 1024, nUbatch: 512 };
  }
  if (tokens <= 8192) {
    return { nBatch: 2048, nUbatch: 512 };
  }
  return { nBatch: 2048, nUbatch: 1024 };
}

/**
 * Pillar 4: EWMA acceptance-rate-adaptive speculative draft_n (0..6).
 */
export function resolveAdaptiveDraftN({
  observedAcceptanceRate = 0.65,
  previousEwma = null,
  alpha = 0.3,
} = {}) {
  const clampedObs = Math.min(1, Math.max(0, finiteNumber(observedAcceptanceRate, 0.65)));
  const safeAlpha = Math.min(1, Math.max(0.05, finiteNumber(alpha, 0.3)));
  const hasPrev = isNumericInput(previousEwma);
  const ewma = !hasPrev
    ? clampedObs
    : safeAlpha * clampedObs + (1 - safeAlpha) * Math.min(1, Math.max(0, Number(previousEwma)));

  let draftN = 4;
  if (ewma < 0.25) {
    draftN = 0;
  } else if (ewma < 0.45) {
    draftN = 2;
  } else if (ewma < 0.65) {
    draftN = 4;
  } else if (ewma < 0.8) {
    draftN = 5;
  } else {
    draftN = 6;
  }

  return {
    ewmaAcceptanceRate: Number(ewma.toFixed(4)),
    draftN,
  };
}

export function formatCtxK(tokens) {
  const k = Math.round(Math.max(0, finiteNumber(tokens, 0)) / 1024);
  return `${k}K`;
}

/**
 * Full 5-pillar Zero-Config Auto-Tune computation (0-latency).
 */
export function computeZeroConfigAutoTune({
  promptText = "",
  usedTokens = 0,
  promptTokens = 0,
  currentCtx = 8192,
  osProfile = "ubuntu_2404_headless",
  observedAcceptanceRate = 0.72,
  previousEwma = null,
} = {}) {
  const intent = classifyPromptIntent(promptText);
  // Grow for the request about to run, not a turn after a long paste.
  // The ring separately reports what is already in the cache.
  const required = Math.max(0, finiteNumber(usedTokens, 0)) + Math.max(0, finiteNumber(promptTokens, 0));
  const ctx = resolveDynamicContext({ usedTokens: required, currentCtx, osProfile });
  const batch = resolveBatchSizes(promptTokens);
  const draft = resolveAdaptiveDraftN({ observedAcceptanceRate, previousEwma });

  return {
    intent: intent.id,
    intentLabel: intent.label,
    temperature: intent.temperature,
    minP: intent.minP,
    topP: intent.topP,
    repeatPenalty: intent.repeatPenalty,
    // A launch proposal cannot resize the already-running engine.
    currentCtx: Math.max(1, Math.floor(finiteNumber(currentCtx, DEFAULT_INITIAL_CTX))),
    nCtx: ctx.activeCtx,
    maxCtx: ctx.maxCtx,
    autoExpanded: ctx.autoExpanded,
    zeroSsdGuaranteed: ctx.zeroSsdGuaranteed,
    vramBudgetMib: ctx.vramBudgetMib,
    osProfile: ctx.osProfile,
    nBatch: batch.nBatch,
    nUbatch: batch.nUbatch,
    draftN: draft.draftN,
    ewmaAcceptanceRate: draft.ewmaAcceptanceRate,
    isOverridden: false,
  };
}

/**
 * Applies optional manual overrides from the desktop context-ring popover
 * while enforcing Dual-OS 0-SSD ceilings and safe finite parameter bounds.
 */
export function applyManualAutoTuneOverrides(autoTune, overrides = null) {
  if (!overrides || typeof overrides !== "object") {
    return { ...autoTune, isOverridden: false };
  }

  const hasProfile = Boolean(
    overrides.osProfile && Object.prototype.hasOwnProperty.call(OS_PROFILES, overrides.osProfile)
  );
  const profileId = hasProfile ? overrides.osProfile : autoTune.osProfile;
  const profile = resolveProfileFailSafe(profileId);

  const hasTemp = isNumericInput(overrides.temperature);
  const hasCtx = isNumericInput(overrides.nCtx);
  const hasDraft = isNumericInput(overrides.draftN);

  const temperature = hasTemp
    ? Number(Math.min(2, Math.max(0, Number(overrides.temperature))).toFixed(2))
    : autoTune.temperature;

  const requestedCtx = hasCtx ? Math.floor(Number(overrides.nCtx)) : autoTune.nCtx;
  const nCtx = Math.min(profile.maxCtxTokens, Math.max(CONTEXT_TIERS[0], requestedCtx));

  const draftN = hasDraft
    ? Math.min(6, Math.max(0, Math.round(Number(overrides.draftN))))
    : autoTune.draftN;

  const isOverridden = hasTemp || hasCtx || hasDraft || hasProfile;

  return {
    ...autoTune,
    osProfile: profile.id,
    vramBudgetMib: profile.vramBudgetMib,
    maxCtx: profile.maxCtxTokens,
    temperature,
    nCtx,
    draftN,
    isOverridden,
  };
}

/**
 * Circular context ring gauge geometry & tooltip state for the native desktop input bar.
 * Replaces popup/toast notifications with an agy-style silent ring indicator.
 */
export function computeContextRingState({
  usedTokens = 0,
  autoTune,
  radius = 8,
} = {}) {
  const activeCtx = Math.max(1, finiteNumber(autoTune?.currentCtx, finiteNumber(autoTune?.nCtx, 8192)));
  const maxCtx = Math.max(activeCtx, finiteNumber(autoTune?.maxCtx, 262144));
  const safeUsed = Math.max(0, Math.floor(finiteNumber(usedTokens, 0)));
  const safeRadius = Math.max(2, finiteNumber(radius, 8));

  const rawRatio = safeUsed / activeCtx;
  const clampedRatio = Math.min(1, Math.max(0, rawRatio));
  const percent = Math.round(clampedRatio * 100);

  const circumference = Number((2 * Math.PI * safeRadius).toFixed(2));
  const strokeDashoffset = Number((circumference * (1 - clampedRatio)).toFixed(2));

  let tone = "calm";
  if (percent >= 85) {
    tone = "near-cap";
  } else if (percent >= 65 || autoTune?.autoExpanded) {
    tone = "growing";
  }

  const tierLabel = formatCtxK(activeCtx);
  const intentLabel = autoTune?.intentLabel ?? "Chat";
  const temp = finiteNumber(autoTune?.temperature, 0.6).toFixed(2);
  const draftN = Math.min(6, Math.max(0, Math.round(finiteNumber(autoTune?.draftN, 4))));
  const planned = formatCtxK(finiteNumber(autoTune?.nCtx, activeCtx));
  const modePrefix = autoTune?.isOverridden ? "Manual" : "Auto";

  const tooltipText = `${modePrefix}: ${intentLabel} | T=${temp} | ${percent}% (${tierLabel}) | Launch plan: ${planned}, MTP n=${draftN} | SSD未計測`;
  const ariaLabel = `Context usage ${percent} percent, window ${tierLabel}, ${intentLabel} profile`;

  return {
    usedTokens: safeUsed,
    activeCtx,
    maxCtx,
    percent,
    radius: safeRadius,
    circumference,
    strokeDashoffset,
    tone,
    autoExpanded: Boolean(autoTune?.autoExpanded),
    tierLabel,
    tooltipText,
    ariaLabel,
  };
}
