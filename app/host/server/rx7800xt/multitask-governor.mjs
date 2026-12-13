/**
 * RX 7800 XT Dynamic Multitask RAM/VRAM Governor (Zone A / 0-SSD).
 *
 * Keeps 512K inference running smoothly alongside heavy foreground tasks
 * (Browser, IDE, Minecraft NeoForge Gradle builds, RimWorld C# builds, Voice/OCR)
 * on 32 GiB DDR5 + RX 7800 XT (16 GiB VRAM) while strictly enforcing:
 *   - Reserved free RAM: 6.50 GiB default / 8.50 GiB heavy-dev mode
 *   - VRAM <= 14.50 GiB (14,848 MiB safe HIP cap, 1.50 GiB WDDM headroom)
 *   - Pagefile == 0
 *   - IO Read == 0 (0-SSD during active inference)
 *
 * 4-state hysteresis machine:
 *   normal <-> guarded <-> degraded <-> critical
 *
 * 4-step graceful degradation ladder (never terminates the inference process):
 *   1. Release idle Voice / OCR workers
 *   2. Offload inactive conversation slots to `.strata-snap`
 *   3. Propose 512K KV cache format switch: `k8v4` -> `Block-GTQ 3.5b`
 *   4. Temporarily throttle CPU worker threads: `6 -> 4`
 *
 * Automatically recovers step-by-step once heavy foreground workloads finish
 * and hysteresis recovery margins + hold duration are satisfied.
 */
import fs from 'node:fs';
import os from 'node:os';

const GIB = 1024 ** 3;

export const TOTAL_DDR5_GIB = 32.00;
export const DEFAULT_RESERVED_FREE_RAM_GIB = 6.50;
export const HEAVY_DEV_RESERVED_FREE_RAM_GIB = 8.50;
export const VRAM_CAP_GIB = 14.50;
export const VRAM_CAP_MIB = 14848;
export const PAGEFILE_CAP_GIB = 0;
export const IO_READ_CAP_MBPS = 0;

export const DEFAULT_CPU_WORKERS = 6;
export const THROTTLED_CPU_WORKERS = 4;

export const KV_512K_CTX_TOKENS = 512_000;
export const KV_FORMAT_K8V4 = 'k8v4';
export const KV_FORMAT_BLOCK_GTQ = 'Block-GTQ 3.5b';
export const STRATA_SNAP_EXT = '.strata-snap';

export const GOVERNOR_STATES = Object.freeze({
  NORMAL: 'normal',
  GUARDED: 'guarded',
  DEGRADED: 'degraded',
  CRITICAL: 'critical',
});

export const STATE_ORDER = Object.freeze([
  GOVERNOR_STATES.NORMAL,
  GOVERNOR_STATES.GUARDED,
  GOVERNOR_STATES.DEGRADED,
  GOVERNOR_STATES.CRITICAL,
]);

export const HYSTERESIS_BANDS_GIB = Object.freeze({
  // Escalation margins relative to reservedFreeRamGiB (freeRamGiB - reservedFreeRamGiB)
  GUARDED_ENTER_MARGIN: 1.50,
  DEGRADED_ENTER_MARGIN: 0.00,
  CRITICAL_ENTER_MARGIN: -1.50,
  // Recovery margins relative to reservedFreeRamGiB (wider than enter to prevent chatter)
  CRITICAL_EXIT_MARGIN: -0.50,
  DEGRADED_EXIT_MARGIN: 0.75,
  GUARDED_EXIT_MARGIN: 2.25,
  // VRAM approach / recovery thresholds (strict hard cap is always 14.50 GiB)
  VRAM_DEGRADED_ENTER: 14.00,
  VRAM_CRITICAL_EXIT: 14.25,
  VRAM_DEGRADED_EXIT: 13.75,
  VRAM_GUARDED_EXIT: 13.50,
  // Foreground RAM spike threshold for early guarded reaction
  FOREGROUND_SPIKE_DELTA_GIB: 0.75,
});

export const DEFAULT_RECOVERY_HOLD_MS = 5_000;
export const DEFAULT_MAX_HISTORY_ENTRIES = 512;
export const DEFAULT_MAX_TRACKED_RESOURCES = 1024;

const HEAVY_DEV_CATEGORIES = new Set(['ide', 'gradle_neoforge', 'rimworld_csharp']);
const HEAVY_FOREGROUND_CATEGORIES = new Set([
  'ide',
  'gradle_neoforge',
  'rimworld_csharp',
  'browser',
  'game',
]);

const WORKLOAD_PATTERNS = Object.freeze([
  {
    category: 'gradle_neoforge',
    pattern: /\b(gradle|gradlew|neoforge|forgegradle|minecraft[-_\s]?build)\b/i,
  },
  {
    category: 'rimworld_csharp',
    pattern: /\b(dotnet|msbuild|csc|mono|rimworld[-_\s]?(csharp|cs|build|mod))\b/i,
  },
  {
    category: 'ide',
    pattern: /\b(vscode|code|idea64|intellij|rider64|rider|devenv|visual\s*studio|antigravity|cursor|windsurf)\b/i,
  },
  {
    category: 'game',
    pattern: /\b(minecraft|atm10|javaw|rimworld|rimworldwin64|steam|game)\b/i,
  },
  {
    category: 'browser',
    pattern: /\b(chrome|chromium|msedge|edge|firefox|brave|vivaldi|opera|browser)\b/i,
  },
  {
    category: 'voice_ocr',
    pattern: /\b(voice|whisper|tts|ocr|vision)\b/i,
  },
]);

const round2 = (n) => {
  const v = Number(n ?? 0);
  return Number.isFinite(v) ? Number(v.toFixed(2)) : 0;
};

function finiteNum(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function parseFiniteNonNegative(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === 'boolean' || typeof value === 'symbol' || typeof value === 'object' || typeof value === 'function') return null;
  if (typeof value === 'string' && value.trim() === '') return null;
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return null;
  return round2(n);
}

function parsePositiveInt(value, fallback) {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 1) return fallback;
  return Math.floor(n);
}

function sanitizeSlotId(id, index) {
  const cleaned = String(id ?? `slot-${index}`)
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '_')
    .replace(/^_+|_+$/g, '');
  return cleaned || `slot-${index}`;
}

function deterministicLruSort(items) {
  return [...items].sort(
    (a, b) =>
      (finiteNum(a?.lastUsedAt, 0) - finiteNum(b?.lastUsedAt, 0)) ||
      String(a?.id ?? '').localeCompare(String(b?.id ?? '')),
  );
}

/**
 * Sample host RAM using Node's standard `node:os` API.
 */
export function parseLinuxMeminfoGiB(content) {
  if (typeof content !== 'string' || content.length === 0) return null;
  const totalMatch = /^MemTotal:\s+(\d+)\s+kB$/m.exec(content);
  const availMatch = /^MemAvailable:\s+(\d+)\s+kB$/m.exec(content);
  if (!totalMatch || !availMatch) return null;
  const totalKb = Number(totalMatch[1]);
  const availKb = Number(availMatch[1]);
  if (!Number.isFinite(totalKb) || totalKb <= 0 || !Number.isFinite(availKb) || availKb < 0) return null;
  const totalRamGiB = round2((totalKb * 1024) / GIB);
  const freeRamGiB = round2(Math.min((availKb * 1024) / GIB, totalRamGiB));
  return {
    totalRamGiB,
    freeRamGiB,
    ramUsedGiB: round2(Math.max(0, totalRamGiB - freeRamGiB)),
    source: 'proc_meminfo',
  };
}

export function sampleHostMemoryGiB(options = {}) {
  const safeOpts = options && typeof options === 'object' ? options : {};
  const platform = safeOpts.platform ?? process.platform;
  if (platform === 'linux') {
    try {
      const content = typeof safeOpts.readMeminfoFn === 'function'
        ? safeOpts.readMeminfoFn()
        : fs.readFileSync('/proc/meminfo', 'utf8');
      const parsed = parseLinuxMeminfoGiB(content);
      if (parsed) return parsed;
    } catch {
      // Fall back to os.totalmem() / os.freemem()
    }
  }
  const totalGiB = round2(os.totalmem() / GIB);
  const freeGiB = round2(os.freemem() / GIB);
  return {
    totalRamGiB: totalGiB,
    freeRamGiB: freeGiB,
    ramUsedGiB: round2(Math.max(0, totalGiB - freeGiB)),
  };
}

/**
 * Classify a foreground process/task into a known multitask category.
 */
export function classifyForegroundTask(task) {
  if (!task || typeof task !== 'object') return 'other';
  const explicit = String(task.category ?? '').trim().toLowerCase();
  if (HEAVY_FOREGROUND_CATEGORIES.has(explicit) || explicit === 'voice_ocr') {
    return explicit;
  }
  const probe = `${task.name ?? ''} ${task.process ?? ''} ${task.command ?? ''}`.trim();
  for (const rule of WORKLOAD_PATTERNS) {
    if (rule.pattern.test(probe)) return rule.category;
  }
  return 'other';
}

/**
 * Analyze active foreground tasks and determine whether heavy-dev mode
 * (8.50 GiB reserved free RAM) or general heavy foreground pressure is active.
 */
export function analyzeForegroundWorkloads(foregroundTasks = [], previousForegroundRamGiB = 0) {
  const list = Array.isArray(foregroundTasks) ? foregroundTasks : [];
  const activeTasks = [];
  const categories = new Set();
  let totalRamGiB = 0;

  for (const raw of list) {
    if (!raw || typeof raw !== 'object') continue;
    if (raw.active === false) continue;
    const category = classifyForegroundTask(raw);
    const ramGiB = parseFiniteNonNegative(raw.ramGiB) ?? 0;
    const cpuLoadPct = parseFiniteNonNegative(raw.cpuLoadPct) ?? 0;
    totalRamGiB = round2(totalRamGiB + ramGiB);
    categories.add(category);
    activeTasks.push({
      id: raw.id ?? raw.name ?? raw.process ?? null,
      name: String(raw.name ?? raw.process ?? category),
      category,
      ramGiB,
      cpuLoadPct,
    });
  }

  const prevRam = parseFiniteNonNegative(previousForegroundRamGiB) ?? 0;
  const deltaRamGiB = round2(totalRamGiB - prevRam);
  const hasHeavyDev = [...categories].some((c) => HEAVY_DEV_CATEGORIES.has(c));
  const hasHeavyForeground = [...categories].some((c) => HEAVY_FOREGROUND_CATEGORIES.has(c));
  const spikeDetected = deltaRamGiB >= HYSTERESIS_BANDS_GIB.FOREGROUND_SPIKE_DELTA_GIB;
  const highCpuBuild = activeTasks.some(
    (t) =>
      (t.category === 'gradle_neoforge' || t.category === 'rimworld_csharp') &&
      (t.cpuLoadPct >= 40 || t.ramGiB >= 1.50),
  );

  return {
    activeCount: activeTasks.length,
    activeTasks,
    categories: [...categories],
    totalRamGiB,
    deltaRamGiB,
    hasHeavyDev,
    hasHeavyForeground,
    spikeDetected,
    highCpuBuild,
  };
}

/**
 * Resolve the required reserved free RAM target (6.50 GiB default / 8.50 GiB heavy-dev).
 */
export function resolveReservedFreeRamGiB(options = {}) {
  const {
    profile = 'auto',
    foregroundAnalysis = null,
    defaultReserveGiB = DEFAULT_RESERVED_FREE_RAM_GIB,
    heavyDevReserveGiB = HEAVY_DEV_RESERVED_FREE_RAM_GIB,
  } = options && typeof options === 'object' ? options : {};
  const def = Math.max(DEFAULT_RESERVED_FREE_RAM_GIB, parseFiniteNonNegative(defaultReserveGiB) ?? DEFAULT_RESERVED_FREE_RAM_GIB);
  const heavy = Math.max(def, parseFiniteNonNegative(heavyDevReserveGiB) ?? HEAVY_DEV_RESERVED_FREE_RAM_GIB);
  const mode = String(profile ?? 'auto').toLowerCase();
  if (mode === 'heavy_dev' || mode === 'heavy-dev' || mode === 'dev') {
    return { mode: 'heavy_dev', reservedFreeRamGiB: round2(heavy) };
  }
  if (mode === 'default' || mode === 'standard') {
    return { mode: 'default', reservedFreeRamGiB: round2(def) };
  }
  if (foregroundAnalysis?.hasHeavyDev) {
    return { mode: 'heavy_dev', reservedFreeRamGiB: round2(heavy) };
  }
  return { mode: 'default', reservedFreeRamGiB: round2(def) };
}

/**
 * Normalize and validate a telemetry sample. Fails closed on invalid/negative/NaN inputs.
 */
export function normalizeTelemetry(sample = {}, defaultTotalRamGiB = TOTAL_DDR5_GIB) {
  const totalRamGiB = parseFiniteNonNegative(sample?.totalRamGiB ?? defaultTotalRamGiB);
  const rawUsed = sample?.ramUsedGiB !== undefined && sample?.ramUsedGiB !== null
    ? parseFiniteNonNegative(sample.ramUsedGiB)
    : null;
  const rawFree = sample?.freeRamGiB !== undefined && sample?.freeRamGiB !== null
    ? parseFiniteNonNegative(sample.freeRamGiB)
    : null;
  const vramUsedGiB = parseFiniteNonNegative(sample?.vramUsedGiB ?? 0);
  const pagefileUsedGiB = parseFiniteNonNegative(sample?.pagefileUsedGiB ?? 0);
  const ioReadMBps = parseFiniteNonNegative(sample?.ioReadMBps ?? 0);

  if (
    totalRamGiB === null ||
    totalRamGiB <= 0 ||
    (rawUsed === null && rawFree === null) ||
    vramUsedGiB === null ||
    pagefileUsedGiB === null ||
    ioReadMBps === null
  ) {
    return {
      valid: false,
      totalRamGiB: totalRamGiB ?? TOTAL_DDR5_GIB,
      ramUsedGiB: null,
      freeRamGiB: null,
      vramUsedGiB,
      pagefileUsedGiB,
      ioReadMBps,
    };
  }

  let ramUsedGiB;
  let freeRamGiB;
  if (rawFree !== null && rawUsed !== null) {
    freeRamGiB = round2(Math.min(rawFree, totalRamGiB));
    ramUsedGiB = round2(Math.min(rawUsed, totalRamGiB));
  } else if (rawFree !== null) {
    freeRamGiB = round2(Math.min(rawFree, totalRamGiB));
    ramUsedGiB = round2(Math.max(0, totalRamGiB - freeRamGiB));
  } else {
    ramUsedGiB = round2(rawUsed);
    freeRamGiB = round2(Math.max(0, totalRamGiB - ramUsedGiB));
  }

  const secondaryVramUsedGiB =
    sample?.secondaryVramUsedGiB !== undefined && sample?.secondaryVramUsedGiB !== null
      ? parseFiniteNonNegative(sample.secondaryVramUsedGiB)
      : undefined;
  const secondaryVramCapGiB =
    sample?.secondaryVramCapGiB !== undefined && sample?.secondaryVramCapGiB !== null
      ? parseFiniteNonNegative(sample.secondaryVramCapGiB)
      : undefined;

  return {
    valid: true,
    totalRamGiB,
    ramUsedGiB,
    freeRamGiB,
    vramUsedGiB,
    pagefileUsedGiB,
    ioReadMBps,
    ...(secondaryVramUsedGiB !== undefined ? { secondaryVramUsedGiB } : {}),
    ...(secondaryVramCapGiB !== undefined ? { secondaryVramCapGiB } : {}),
  };
}

/**
 * Check hard 0-SSD / VRAM / Pagefile / Reserved Free RAM invariants.
 */
export function checkInvariants(telemetry, reservedFreeRamGiB = DEFAULT_RESERVED_FREE_RAM_GIB) {
  const violations = [];
  if (!telemetry || !telemetry.valid) {
    violations.push('invalid_telemetry');
    return {
      ok: false,
      strictInvariantsOk: false,
      vramOk: false,
      pagefileOk: false,
      ioReadOk: false,
      zeroSsdOk: false,
      reservedRamOk: false,
      marginGiB: null,
      violations,
    };
  }

  const safeReserved = parseFiniteNonNegative(reservedFreeRamGiB) ?? DEFAULT_RESERVED_FREE_RAM_GIB;
  const primaryVramOk = telemetry.vramUsedGiB <= VRAM_CAP_GIB;
  const secondaryVramOk =
    telemetry.secondaryVramUsedGiB === undefined ||
    telemetry.secondaryVramCapGiB === undefined ||
    telemetry.secondaryVramUsedGiB === null ||
    telemetry.secondaryVramCapGiB === null ||
    telemetry.secondaryVramUsedGiB <= telemetry.secondaryVramCapGiB;
  const vramOk = primaryVramOk && secondaryVramOk;
  const pagefileOk = telemetry.pagefileUsedGiB === PAGEFILE_CAP_GIB;
  const ioReadOk = telemetry.ioReadMBps === IO_READ_CAP_MBPS;
  const marginGiB = round2(telemetry.freeRamGiB - safeReserved);
  const reservedRamOk = marginGiB >= 0;

  if (!primaryVramOk) violations.push('vram_cap_exceeded');
  if (!secondaryVramOk) violations.push('secondary_vram_cap_exceeded');
  if (!pagefileOk) violations.push('pagefile_nonzero');
  if (!ioReadOk) violations.push('io_read_nonzero');
  if (!reservedRamOk) violations.push('reserved_free_ram_breach');

  const zeroSsdOk = pagefileOk && ioReadOk;
  const strictInvariantsOk = vramOk && zeroSsdOk;

  return {
    ok: strictInvariantsOk && reservedRamOk,
    strictInvariantsOk,
    vramOk,
    pagefileOk,
    ioReadOk,
    zeroSsdOk,
    reservedRamOk,
    marginGiB,
    violations,
  };
}

/**
 * Evaluate the 4-state hysteresis transition (`normal` <-> `guarded` <-> `degraded` <-> `critical`).
 *
 * Escalation is immediate so foreground spikes never cause stutter or Pagefile/SSD spill.
 * Recovery requires both wider hysteresis margins and holding those margins for `recoveryHoldMs`,
 * stepping down one state at a time to prevent oscillation.
 */
export function evaluateHysteresisState(options = {}) {
  const {
    currentState = GOVERNOR_STATES.NORMAL,
    telemetry,
    invariants,
    foregroundAnalysis,
    nowMs = 0,
    recoveryCandidateSinceMs = null,
    recoveryHoldMs = DEFAULT_RECOVERY_HOLD_MS,
    bands: rawBands = HYSTERESIS_BANDS_GIB,
  } = options && typeof options === 'object' ? options : {};
  const bands = rawBands && typeof rawBands === 'object' ? { ...HYSTERESIS_BANDS_GIB, ...rawBands } : HYSTERESIS_BANDS_GIB;
  const state = STATE_ORDER.includes(currentState) ? currentState : GOVERNOR_STATES.NORMAL;

  const safeNowMs = Number(nowMs);
  if (!Number.isFinite(safeNowMs)) {
    return {
      nextState: GOVERNOR_STATES.CRITICAL,
      recoveryCandidateSinceMs: null,
      reason: 'invalid_timestamp_fail_closed',
    };
  }

  // Fail-closed or hard invariant breach -> immediate CRITICAL
  if (
    !telemetry?.valid ||
    !invariants?.strictInvariantsOk ||
    !Number.isFinite(invariants.marginGiB) ||
    invariants.marginGiB <= bands.CRITICAL_ENTER_MARGIN
  ) {
    return {
      nextState: GOVERNOR_STATES.CRITICAL,
      recoveryCandidateSinceMs: null,
      reason: !telemetry?.valid
        ? 'invalid_telemetry_fail_closed'
        : (!invariants.strictInvariantsOk
            ? `strict_invariant_breach:${invariants.violations.join(',')}`
            : 'critical_ram_deficit'),
    };
  }

  const margin = invariants.marginGiB;
  const vram = telemetry.vramUsedGiB;
  const fgSpikeOrHeavy = Boolean(
    foregroundAnalysis?.spikeDetected || foregroundAnalysis?.highCpuBuild,
  );

  // Compute immediate escalation target
  let targetEscalation = GOVERNOR_STATES.NORMAL;
  let escalationReason = 'nominal';
  if (margin < bands.DEGRADED_ENTER_MARGIN || vram >= bands.VRAM_DEGRADED_ENTER) {
    targetEscalation = GOVERNOR_STATES.DEGRADED;
    escalationReason =
      margin < bands.DEGRADED_ENTER_MARGIN ? 'reserved_free_ram_breach' : 'vram_near_cap';
  } else if (margin < bands.GUARDED_ENTER_MARGIN || fgSpikeOrHeavy) {
    targetEscalation = GOVERNOR_STATES.GUARDED;
    escalationReason = fgSpikeOrHeavy ? 'foreground_memory_or_build_spike' : 'ram_headroom_low';
  }

  const currentIdx = STATE_ORDER.indexOf(state);
  const escalationIdx = STATE_ORDER.indexOf(targetEscalation);

  // Escalate immediately if target severity is higher than current state
  if (escalationIdx > currentIdx) {
    return {
      nextState: targetEscalation,
      recoveryCandidateSinceMs: null,
      reason: escalationReason,
    };
  }

  // Already NORMAL
  if (state === GOVERNOR_STATES.NORMAL) {
    return {
      nextState: GOVERNOR_STATES.NORMAL,
      recoveryCandidateSinceMs: null,
      reason: 'nominal',
    };
  }

  // Check if eligible to step down one state (hysteresis recovery band)
  let canRecoverStep = false;
  let nextRecoveryState = state;
  if (state === GOVERNOR_STATES.CRITICAL) {
    canRecoverStep =
      invariants.strictInvariantsOk &&
      margin >= bands.CRITICAL_EXIT_MARGIN &&
      vram <= bands.VRAM_CRITICAL_EXIT;
    nextRecoveryState = GOVERNOR_STATES.DEGRADED;
  } else if (state === GOVERNOR_STATES.DEGRADED) {
    canRecoverStep =
      invariants.strictInvariantsOk &&
      margin >= bands.DEGRADED_EXIT_MARGIN &&
      vram <= bands.VRAM_DEGRADED_EXIT;
    nextRecoveryState = GOVERNOR_STATES.GUARDED;
  } else if (state === GOVERNOR_STATES.GUARDED) {
    canRecoverStep =
      invariants.strictInvariantsOk &&
      margin >= bands.GUARDED_EXIT_MARGIN &&
      vram <= bands.VRAM_GUARDED_EXIT &&
      !foregroundAnalysis?.hasHeavyDev &&
      !foregroundAnalysis?.spikeDetected;
    nextRecoveryState = GOVERNOR_STATES.NORMAL;
  }

  if (!canRecoverStep) {
    return {
      nextState: state,
      recoveryCandidateSinceMs: null,
      reason: 'hysteresis_hold',
    };
  }

  const rawHoldMs = Number(recoveryHoldMs);
  const holdMs = Number.isFinite(rawHoldMs) ? Math.max(0, rawHoldMs) : DEFAULT_RECOVERY_HOLD_MS;
  const rawCandidate =
    recoveryCandidateSinceMs === null || recoveryCandidateSinceMs === undefined
      ? safeNowMs
      : Number(recoveryCandidateSinceMs);
  const candidateSince =
    Number.isFinite(rawCandidate) && rawCandidate <= safeNowMs ? rawCandidate : safeNowMs;
  const elapsed = safeNowMs - candidateSince;
  if (elapsed >= holdMs) {
    return {
      nextState: nextRecoveryState,
      recoveryCandidateSinceMs: null,
      reason: `recovered_to_${nextRecoveryState}`,
    };
  }

  return {
    nextState: state,
    recoveryCandidateSinceMs: candidateSince,
    reason: 'recovery_hold_pending',
  };
}

/**
 * Plan the 4-step graceful degradation ladder without ever dropping the inference process.
 *
 * Step 1: Release idle Voice/OCR workers
 * Step 2: Offload inactive conversation slots to `.strata-snap`
 * Step 3: Propose 512K KV format switch `k8v4` -> `Block-GTQ 3.5b`
 * Step 4: Throttle CPU worker threads `6 -> 4`
 */
export function planDegradationLadder(options = {}) {
  const {
    state,
    telemetry,
    reservedFreeRamGiB,
    foregroundAnalysis,
    voiceOcrWorkers = [],
    conversationSlots = [],
    ctxTokens = KV_512K_CTX_TOKENS,
    kvFormat = KV_FORMAT_K8V4,
    cpuWorkers = DEFAULT_CPU_WORKERS,
    snapDir = 'snapshots',
    alreadyReleasedWorkerIds = new Set(),
    alreadyOffloadedSlotIds = new Set(),
    kvSwitchProposed = false,
  } = options && typeof options === 'object' ? options : {};
  const actions = [];
  let projectedFreeRamGiB = telemetry?.valid ? telemetry.freeRamGiB : 0;
  let projectedVramGiB = telemetry?.valid ? telemetry.vramUsedGiB : VRAM_CAP_GIB;
  let freedRamGiB = 0;
  let freedVramGiB = 0;
  const safeReservedFreeRamGiB =
    parseFiniteNonNegative(reservedFreeRamGiB) ?? DEFAULT_RESERVED_FREE_RAM_GIB;
  const safeCtxTokens = parseFiniteNonNegative(ctxTokens) ?? 0;
  let nextCpuWorkers = parsePositiveInt(cpuWorkers, DEFAULT_CPU_WORKERS);
  let kvProposal = null;

  const releasedSet = alreadyReleasedWorkerIds instanceof Set
    ? alreadyReleasedWorkerIds
    : new Set(Array.isArray(alreadyReleasedWorkerIds) ? alreadyReleasedWorkerIds : []);
  const offloadedSet = alreadyOffloadedSlotIds instanceof Set
    ? alreadyOffloadedSlotIds
    : new Set(Array.isArray(alreadyOffloadedSlotIds) ? alreadyOffloadedSlotIds : []);

  const isGuardedOrHigher = STATE_ORDER.indexOf(state) >= STATE_ORDER.indexOf(GOVERNOR_STATES.GUARDED);
  const isDegradedOrHigher = STATE_ORDER.indexOf(state) >= STATE_ORDER.indexOf(GOVERNOR_STATES.DEGRADED);
  const isCritical = state === GOVERNOR_STATES.CRITICAL;

  const deficitRamGiB = () => round2(Math.max(0, safeReservedFreeRamGiB - projectedFreeRamGiB));
  const vramPressure = () => projectedVramGiB > VRAM_CAP_GIB || projectedVramGiB >= HYSTERESIS_BANDS_GIB.VRAM_DEGRADED_ENTER;
  const stillPressured = () => deficitRamGiB() > 0 || vramPressure();

  // Step 1: Release idle Voice / OCR workers
  if (isGuardedOrHigher && (stillPressured() || foregroundAnalysis?.spikeDetected || state !== GOVERNOR_STATES.NORMAL)) {
    const idleWorkers = deterministicLruSort(
      (Array.isArray(voiceOcrWorkers) ? voiceOcrWorkers : []).filter((w) => {
        if (!w || typeof w !== 'object') return false;
        const kind = String(w.kind ?? '').toLowerCase();
        if (kind !== 'voice' && kind !== 'ocr' && kind !== 'vision') return false;
        if (w.idle !== true) return false;
        return !releasedSet.has(w.id ?? w);
      }),
    );

    for (const worker of idleWorkers) {
      if (!stillPressured() && !foregroundAnalysis?.spikeDetected && !isDegradedOrHigher) break;
      const ram = parseFiniteNonNegative(worker.ramGiB) ?? 0;
      const vram = parseFiniteNonNegative(worker.vramGiB) ?? 0;
      freedRamGiB = round2(freedRamGiB + ram);
      freedVramGiB = round2(freedVramGiB + vram);
      projectedFreeRamGiB = round2(projectedFreeRamGiB + ram);
      projectedVramGiB = round2(Math.max(0, projectedVramGiB - vram));
      actions.push({
        step: 1,
        action: 'release_idle_voice_ocr',
        targetId: worker.id ?? null,
        kind: String(worker.kind).toLowerCase(),
        freedRamGiB: ram,
        freedVramGiB: vram,
        zeroSsdRead: true,
        reason: 'Release idle Voice/OCR worker to preserve foreground RAM/VRAM headroom',
      });
      if (!stillPressured() && !isCritical) break;
    }
  }

  // Step 2: Offload inactive conversation slots to `.strata-snap`
  if (isDegradedOrHigher || stillPressured()) {
    const inactiveSlots = deterministicLruSort(
      (Array.isArray(conversationSlots) ? conversationSlots : []).filter((slot) => {
        if (!slot || typeof slot !== 'object') return false;
        if (slot.active === true) return false;
        if (slot.offloaded === true) return false;
        return !offloadedSet.has(slot.id ?? slot);
      }),
    );

    inactiveSlots.forEach((slot, index) => {
      if (!stillPressured() && !isCritical) return;
      const ram = parseFiniteNonNegative(slot.ramGiB) ?? 0;
      const vram = parseFiniteNonNegative(slot.vramGiB) ?? 0;
      const safeId = sanitizeSlotId(slot.id, index);
      const snapPath = `${String(snapDir || 'snapshots').replace(/\/+$/, '')}/${safeId}${STRATA_SNAP_EXT}`;
      freedRamGiB = round2(freedRamGiB + ram);
      freedVramGiB = round2(freedVramGiB + vram);
      projectedFreeRamGiB = round2(projectedFreeRamGiB + ram);
      projectedVramGiB = round2(Math.max(0, projectedVramGiB - vram));
      actions.push({
        step: 2,
        action: 'evict_inactive_slot_to_strata_snap',
        targetId: slot.id ?? safeId,
        snapPath,
        freedRamGiB: ram,
        freedVramGiB: vram,
        zeroSsdRead: true,
        reason: 'Offload inactive conversation slot to .strata-snap without touching active inference',
      });
    });
  }

  // Step 3: Propose 512K KV format switch `k8v4` -> `Block-GTQ 3.5b`
  const is512kK8v4 =
    safeCtxTokens >= KV_512K_CTX_TOKENS &&
    String(kvFormat ?? '').toLowerCase() === KV_FORMAT_K8V4;
  if ((isDegradedOrHigher && stillPressured()) || isCritical) {
    if (is512kK8v4 && !kvSwitchProposed) {
      kvProposal = {
        step: 3,
        action: 'propose_kv_format_switch',
        fromKvFormat: KV_FORMAT_K8V4,
        toKvFormat: KV_FORMAT_BLOCK_GTQ,
        ctxTokens: safeCtxTokens,
        estimatedVramSavingsGiB: 1.80,
        estimatedRamSavingsGiB: 2.20,
        zeroSsdRead: true,
        nonDisruptive: true,
        reason: 'Switch 512K KV cache from k8v4 to Block-GTQ 3.5b to keep VRAM <= 14.50 GiB and reserved RAM intact',
      };
      actions.push(kvProposal);
    }
  }

  // Step 4: Temporarily throttle CPU worker threads `6 -> 4`
  const shouldThrottleCpu =
    (isCritical || (isDegradedOrHigher && (stillPressured() || foregroundAnalysis?.highCpuBuild))) &&
    nextCpuWorkers > THROTTLED_CPU_WORKERS;

  if (shouldThrottleCpu) {
    actions.push({
      step: 4,
      action: 'throttle_cpu_workers',
      fromWorkers: nextCpuWorkers,
      toWorkers: THROTTLED_CPU_WORKERS,
      zeroSsdRead: true,
      reason: 'Temporarily throttle CPU worker threads (6 -> 4) to prevent stutter during heavy foreground builds',
    });
    nextCpuWorkers = THROTTLED_CPU_WORKERS;
  }

  return {
    inferenceProcessPreserved: true,
    actions,
    freedRamGiB,
    freedVramGiB,
    projectedFreeRamGiB,
    projectedVramGiB,
    nextCpuWorkers,
    kvProposal,
  };
}

/**
 * Create the stateful RX 7800 XT Multitask RAM/VRAM Governor.
 */
export function createMultitaskGovernor(options = {}) {
  const {
    totalRamGiB = TOTAL_DDR5_GIB,
    defaultReserveGiB = DEFAULT_RESERVED_FREE_RAM_GIB,
    heavyDevReserveGiB = HEAVY_DEV_RESERVED_FREE_RAM_GIB,
    recoveryHoldMs = DEFAULT_RECOVERY_HOLD_MS,
    initialCpuWorkers = DEFAULT_CPU_WORKERS,
    initialKvFormat = KV_FORMAT_K8V4,
    snapDir = 'snapshots',
    nowFn = () => Date.now(),
    sampleMemoryFn = sampleHostMemoryGiB,
    bands = HYSTERESIS_BANDS_GIB,
    maxHistoryEntries = DEFAULT_MAX_HISTORY_ENTRIES,
    maxTrackedResources = DEFAULT_MAX_TRACKED_RESOURCES,
  } = options && typeof options === 'object' ? options : {};
  if (typeof nowFn !== 'function') throw new TypeError('nowFn must be a function');
  const safeMaxTracked = parsePositiveInt(maxTrackedResources, DEFAULT_MAX_TRACKED_RESOURCES);
  const safeTotalRamGiB = (() => {
    const parsed = parseFiniteNonNegative(totalRamGiB);
    return parsed !== null && parsed > 0 ? parsed : TOTAL_DDR5_GIB;
  })();
  const safeInitialCpuWorkers = parsePositiveInt(initialCpuWorkers, DEFAULT_CPU_WORKERS);
  const safeRecoveryHoldMs = (() => {
    const n = Number(recoveryHoldMs);
    return Number.isFinite(n) ? Math.max(0, n) : DEFAULT_RECOVERY_HOLD_MS;
  })();
  const safeMaxHistory = parsePositiveInt(maxHistoryEntries, DEFAULT_MAX_HISTORY_ENTRIES);

  let state = GOVERNOR_STATES.NORMAL;
  let recoveryCandidateSinceMs = null;
  let previousForegroundRamGiB = 0;
  let currentCpuWorkers = safeInitialCpuWorkers;
  let currentKvFormat = initialKvFormat;
  let kvSwitchProposed = false;
  const releasedWorkerIds = new Set();
  const offloadedSlots = new Map(); // id -> snapPath
  const history = [];

  function reset() {
    state = GOVERNOR_STATES.NORMAL;
    recoveryCandidateSinceMs = null;
    previousForegroundRamGiB = 0;
    currentCpuWorkers = safeInitialCpuWorkers;
    currentKvFormat = initialKvFormat;
    kvSwitchProposed = false;
    releasedWorkerIds.clear();
    offloadedSlots.clear();
    history.length = 0;
  }

  function evaluate(rawInput = {}) {
    const input = rawInput && typeof rawInput === 'object' ? rawInput : {};
    const nowMs = input.nowMs !== undefined ? Number(input.nowMs) : Number(nowFn());
    if (!Number.isFinite(nowMs)) {
      throw new RangeError('nowMs must be a finite number');
    }

    const foregroundAnalysis = analyzeForegroundWorkloads(
      input.foregroundTasks ?? [],
      previousForegroundRamGiB,
    );
    previousForegroundRamGiB = foregroundAnalysis.totalRamGiB;

    const reserveInfo = resolveReservedFreeRamGiB({
      profile: input.profile ?? 'auto',
      foregroundAnalysis,
      defaultReserveGiB,
      heavyDevReserveGiB,
    });

    let sampledMem = {};
    if (input.ramUsedGiB === undefined && input.freeRamGiB === undefined) {
      try {
        const s = sampleMemoryFn();
        if (s && typeof s === 'object') sampledMem = s;
      } catch {
        sampledMem = {};
      }
    }
    const rawTelemetry =
      input.ramUsedGiB !== undefined || input.freeRamGiB !== undefined
        ? input
        : { ...sampledMem, ...input };

    const telemetry = normalizeTelemetry(rawTelemetry, safeTotalRamGiB);
    const invariants = checkInvariants(telemetry, reserveInfo.reservedFreeRamGiB);

    const prevState = state;
    const transition = evaluateHysteresisState({
      currentState: state,
      telemetry,
      invariants,
      foregroundAnalysis,
      nowMs,
      recoveryCandidateSinceMs,
      recoveryHoldMs: safeRecoveryHoldMs,
      bands,
    });

    state = transition.nextState;
    recoveryCandidateSinceMs = transition.recoveryCandidateSinceMs;

    const prevIdx = STATE_ORDER.indexOf(prevState);
    const nextIdx = STATE_ORDER.indexOf(state);
    const activeKvFormat = input.kvFormat ?? currentKvFormat;
    const ctxTokens = input.ctxTokens ?? KV_512K_CTX_TOKENS;

    const actions = [];
    let degradation = {
      inferenceProcessPreserved: true,
      actions: [],
      freedRamGiB: 0,
      freedVramGiB: 0,
      projectedFreeRamGiB: telemetry.valid ? telemetry.freeRamGiB : 0,
      projectedVramGiB: telemetry.valid ? telemetry.vramUsedGiB : VRAM_CAP_GIB,
      nextCpuWorkers: currentCpuWorkers,
      kvProposal: null,
    };

    // Apply degradation when in guarded/degraded/critical (and not actively stepping down)
    if (nextIdx >= STATE_ORDER.indexOf(GOVERNOR_STATES.GUARDED) && nextIdx >= prevIdx) {
      degradation = planDegradationLadder({
        state,
        telemetry,
        reservedFreeRamGiB: reserveInfo.reservedFreeRamGiB,
        foregroundAnalysis,
        voiceOcrWorkers: input.voiceOcrWorkers ?? [],
        conversationSlots: input.conversationSlots ?? [],
        ctxTokens,
        kvFormat: activeKvFormat,
        cpuWorkers: currentCpuWorkers,
        snapDir,
        alreadyReleasedWorkerIds: releasedWorkerIds,
        alreadyOffloadedSlotIds: new Set(offloadedSlots.keys()),
        kvSwitchProposed,
      });

      for (const act of degradation.actions) {
        actions.push(act);
        if (act.action === 'release_idle_voice_ocr' && act.targetId !== null) {
          if (!releasedWorkerIds.has(act.targetId) && releasedWorkerIds.size >= safeMaxTracked) {
            const oldestWorker = releasedWorkerIds.values().next().value;
            releasedWorkerIds.delete(oldestWorker);
          }
          releasedWorkerIds.add(act.targetId);
        } else if (act.action === 'evict_inactive_slot_to_strata_snap' && act.targetId !== null) {
          if (!offloadedSlots.has(act.targetId) && offloadedSlots.size >= safeMaxTracked) {
            const oldestSlot = offloadedSlots.keys().next().value;
            offloadedSlots.delete(oldestSlot);
          }
          offloadedSlots.set(act.targetId, act.snapPath);
        } else if (act.action === 'propose_kv_format_switch') {
          kvSwitchProposed = true;
        } else if (act.action === 'throttle_cpu_workers') {
          currentCpuWorkers = act.toWorkers;
        }
      }
    }

    // Apply automatic step-by-step recovery when stepping down
    if (nextIdx < prevIdx) {
      if (state === GOVERNOR_STATES.GUARDED || state === GOVERNOR_STATES.NORMAL) {
        if (currentCpuWorkers < safeInitialCpuWorkers) {
          actions.push({
            step: 4,
            action: 'restore_cpu_workers',
            fromWorkers: currentCpuWorkers,
            toWorkers: safeInitialCpuWorkers,
            zeroSsdRead: true,
            reason: 'Foreground build pressure cleared; restoring CPU worker threads (4 -> 6)',
          });
          currentCpuWorkers = safeInitialCpuWorkers;
        }
        if (kvSwitchProposed || currentKvFormat === KV_FORMAT_BLOCK_GTQ) {
          actions.push({
            step: 3,
            action: 'propose_kv_format_restore',
            fromKvFormat: KV_FORMAT_BLOCK_GTQ,
            toKvFormat: KV_FORMAT_K8V4,
            ctxTokens: parseFiniteNonNegative(ctxTokens) ?? KV_512K_CTX_TOKENS,
            zeroSsdRead: true,
            reason: 'Memory headroom restored; safe to return 512K KV cache to k8v4',
          });
          kvSwitchProposed = false;
          currentKvFormat = KV_FORMAT_K8V4;
        }
      }

      if (state === GOVERNOR_STATES.NORMAL) {
        if (offloadedSlots.size > 0) {
          const restored = [...offloadedSlots.entries()].map(([id, snapPath]) => ({ id, snapPath }));
          actions.push({
            step: 2,
            action: 'restore_strata_snap_slots',
            slots: restored,
            zeroSsdRead: true,
            onDemand: true,
            reason: 'Heavy foreground workload finished; offloaded .strata-snap slots eligible for restore',
          });
          offloadedSlots.clear();
        }
        if (releasedWorkerIds.size > 0) {
          actions.push({
            step: 1,
            action: 'allow_voice_ocr_prewarm',
            workerIds: [...releasedWorkerIds],
            zeroSsdRead: true,
            reason: 'System returned to nominal headroom; Voice/OCR workers may prewarm again',
          });
          releasedWorkerIds.clear();
        }
      }
    }

    const result = {
      nowMs,
      previousState: prevState,
      state,
      transitionReason: transition.reason,
      inferenceProcessPreserved: true,
      reserveMode: reserveInfo.mode,
      reservedFreeRamGiB: reserveInfo.reservedFreeRamGiB,
      maxAllowedRamUsedGiB: round2(Math.max(0, telemetry.totalRamGiB - reserveInfo.reservedFreeRamGiB)),
      telemetry,
      invariants,
      foreground: foregroundAnalysis,
      cpuWorkers: currentCpuWorkers,
      kvFormat: input.kvFormat ?? currentKvFormat,
      kvSwitchProposed,
      releasedWorkerIds: [...releasedWorkerIds],
      offloadedSlots: [...offloadedSlots.entries()].map(([id, snapPath]) => ({ id, snapPath })),
      actions,
      projectedFreeRamGiB: degradation.projectedFreeRamGiB,
      projectedVramGiB: degradation.projectedVramGiB,
    };

    if (history.length >= safeMaxHistory) {
      history.splice(0, history.length - safeMaxHistory + 1);
    }
    history.push({
      nowMs,
      from: prevState,
      to: state,
      reason: transition.reason,
      actionNames: actions.map((a) => a.action),
    });

    return result;
  }

  function getSnapshot() {
    return {
      state,
      cpuWorkers: currentCpuWorkers,
      kvFormat: currentKvFormat,
      kvSwitchProposed,
      releasedWorkerIds: [...releasedWorkerIds],
      offloadedSlots: [...offloadedSlots.entries()].map(([id, snapPath]) => ({ id, snapPath })),
      previousForegroundRamGiB,
      historyLength: history.length,
    };
  }

  return {
    get state() {
      return state;
    },
    get cpuWorkers() {
      return currentCpuWorkers;
    },
    evaluate,
    getSnapshot,
    reset,
    history,
  };
}
