/**
 * RX 7800 XT Ultra Telemetry Aggregator & KPI Evaluator (Zone A).
 *
 * Modularized facade re-exporting all 5 KPI evaluators & constants from
 * `./ultra-telemetry-kpis.mjs` while providing the unified Rx7800XtDrawer
 * payload builder and rolling-window aggregator.
 */
import {
  SCHEMA_VERSION,
  KPI_TARGETS,
  INPUT_LIMITS,
  CACHE_MISS_REASONS,
  LEVEL_RANK,
  STATUS_LABELS,
  round2,
  clamp,
  createSanitizeStats,
  mergeSanitizeStats,
  sanitizeFiniteNumber,
  sanitizeString,
  evaluateContextKpi,
  evaluateCacheHitKpi,
  evaluateThinkingReductionKpi,
  evaluateVramPackingKpi,
  evaluateHostRamKpi,
} from './ultra-telemetry-kpis.mjs';

export {
  SCHEMA_VERSION,
  KPI_TARGETS,
  INPUT_LIMITS,
  CACHE_MISS_REASONS,
  sanitizeFiniteNumber,
  sanitizeString,
  evaluateContextKpi,
  evaluateCacheHitKpi,
  evaluateThinkingReductionKpi,
  evaluateVramPackingKpi,
  evaluateHostRamKpi,
};

const MAX_DATE_MS = 8.64e15;
const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function isPlainObject(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value);
}

function parseBoundedIntOption(value, fallback, min, max) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean' || typeof value === 'symbol') {
    return fallback;
  }
  const num = Number(value);
  return Number.isFinite(num) ? clamp(Math.floor(num), min, max) : fallback;
}

function finiteOrZero(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : 0;
}

function buildUnifiedPayload({ timestampMs, kpis, sanitization, windowMeta = null, maxAlerts = INPUT_LIMITS.MAX_ALERTS }) {
  const kpiList = [
    kpis.context,
    kpis.cacheHit,
    kpis.thinkingReduction,
    kpis.vramPacking,
    kpis.hostRamHeadroom,
  ];

  let evaluatedCount = 0;
  let achievedCount = 0;
  let achievementSum = 0;
  let overallLevel = 'UNKNOWN';
  let worstRank = 0;
  const alerts = [];

  for (let i = 0; i < 5; i += 1) {
    const k = kpiList[i];
    const rank = LEVEL_RANK[k.level] ?? 0;
    if (rank > worstRank) {
      worstRank = rank;
      overallLevel = k.level;
    }
    if (k.level !== 'UNKNOWN') {
      evaluatedCount += 1;
      achievementSum += finiteOrZero(k.achievementPct);
    }
    if (k.achieved) achievedCount += 1;
    if (k.alert) alerts.push(k.alert);
  }

  const scorePct = evaluatedCount > 0 ? round2(achievementSum / evaluatedCount) : 0;
  const alertCap = parseBoundedIntOption(maxAlerts, INPUT_LIMITS.MAX_ALERTS, 1, INPUT_LIMITS.MAX_ALERTS);

  if (alerts.length > 1) {
    alerts.sort((a, b) => (LEVEL_RANK[b.severity] ?? 0) - (LEVEL_RANK[a.severity] ?? 0));
  }
  if (alerts.length > alertCap) {
    alerts.length = alertCap;
  }

  let criticalCount = 0;
  let warningCount = 0;
  for (let i = 0; i < alerts.length; i += 1) {
    const sev = alerts[i].severity;
    if (sev === 'RED') criticalCount += 1;
    else if (sev === 'YELLOW') warningCount += 1;
  }

  const safeTimestampMs =
    Number.isFinite(timestampMs) && timestampMs >= 0 && timestampMs <= MAX_DATE_MS
      ? Math.floor(timestampMs)
      : Date.now();

  return {
    schemaVersion: SCHEMA_VERSION,
    timestampMs: safeTimestampMs,
    timestampIso: new Date(safeTimestampMs).toISOString(),
    overall: {
      level: overallLevel,
      scorePct,
      achievedCount,
      evaluatedCount,
      totalKpis: 5,
      allGreen: evaluatedCount === 5 && overallLevel === 'GREEN',
      statusLabel: STATUS_LABELS[overallLevel] ?? STATUS_LABELS.UNKNOWN,
    },
    kpis,
    alerts,
    drawer: {
      level: overallLevel,
      badge: STATUS_LABELS[overallLevel] ?? STATUS_LABELS.UNKNOWN,
      score_pct: scorePct,
      achieved_kpis: `${achievedCount}/5`,
      // Compatible with Rx7800XtDrawer TelemetryResponse fields
      vram_global_used_mib: kpis.vramPacking.vramUsedMib,
      dxgi_budget_mib: kpis.vramPacking.vramCapMib,
      zero_ssd_ok: kpis.context.zeroSsdMaintained,
      ctx_tokens: kpis.context.effectiveCtxTokens,
      cache_hit_pct: kpis.cacheHit.hitRatePct,
      thinking_reduction_pct: kpis.thinkingReduction.reductionPct,
      vram_packing_pct: kpis.vramPacking.packingPct,
      expert_residency_pct: kpis.vramPacking.expertResidencyPct,
      free_ram_gib: kpis.hostRamHeadroom.freeRamGib,
      alerts_count: alerts.length,
      critical_count: criticalCount,
      warning_count: warningCount,
      top_alert: alerts[0] ?? null,
    },
    ...(windowMeta ? { window: windowMeta } : {}),
    sanitization,
  };
}

/**
 * Pure single-sample evaluator across all 5 RX 7800 XT KPIs.
 * Accepts either nested KPI objects (`{ context, cacheHit, thinkingReduction, vramPacking, hostRamHeadroom }`)
 * or flat fields on the root sample object.
 */
export function evaluateUltraTelemetry(sample = {}, options = {}) {
  const stats = createSanitizeStats();
  const root = isPlainObject(sample) ? sample : {};
  const safeOptions = isPlainObject(options) ? options : {};
  const timestampMs =
    sanitizeFiniteNumber(root.timestampMs ?? safeOptions.timestampMs, {
      min: 0,
      max: MAX_DATE_MS,
      stats,
    }) ?? Date.now();

  const contextInput = isPlainObject(root.context) ? root.context : root;
  const cacheHitInput = isPlainObject(root.cacheHit) ? root.cacheHit : root;
  const thinkingInput = isPlainObject(root.thinkingReduction) ? root.thinkingReduction : root;
  const vramInput = isPlainObject(root.vramPacking) ? root.vramPacking : root;
  const ramInput = isPlainObject(root.hostRamHeadroom) ? root.hostRamHeadroom : root;

  const kpis = {
    context: evaluateContextKpi(contextInput, stats),
    cacheHit: evaluateCacheHitKpi(cacheHitInput, stats),
    thinkingReduction: evaluateThinkingReductionKpi(thinkingInput, stats),
    vramPacking: evaluateVramPackingKpi(vramInput, stats),
    hostRamHeadroom: evaluateHostRamKpi(ramInput, stats),
  };

  return buildUnifiedPayload({
    timestampMs,
    kpis,
    sanitization: stats,
    maxAlerts: safeOptions.maxAlerts,
  });
}

/**
 * Rolling-window aggregator for real-time RX 7800 XT Ultra Telemetry.
 * Computes token-weighted cache hit & thinking reduction rates, worst-case 0-SSD
 * and quality invariants, min/max/avg VRAM & host RAM headroom, and unified
 * Rx7800XtDrawer JSON snapshots.
 */
export function createUltraTelemetryAggregator(options = {}) {
  const {
    windowSize = INPUT_LIMITS.DEFAULT_WINDOW_SIZE,
    maxWindowMs = null,
    maxAlerts = INPUT_LIMITS.MAX_ALERTS,
    maxBatchSize = INPUT_LIMITS.MAX_BATCH_SIZE,
    now = () => Date.now(),
  } = isPlainObject(options) ? options : {};
  const safeWindowSize = parseBoundedIntOption(
    windowSize,
    INPUT_LIMITS.DEFAULT_WINDOW_SIZE,
    1,
    INPUT_LIMITS.MAX_WINDOW_SIZE,
  );
  const safeMaxWindowMs =
    maxWindowMs === null || maxWindowMs === undefined
      ? null
      : parseBoundedIntOption(maxWindowMs, INPUT_LIMITS.MAX_WINDOW_MS, 1, INPUT_LIMITS.MAX_WINDOW_MS);
  const safeMaxBatchSize = parseBoundedIntOption(
    maxBatchSize,
    INPUT_LIMITS.MAX_BATCH_SIZE,
    1,
    INPUT_LIMITS.MAX_BATCH_SIZE,
  );
  const safeMaxAlerts = parseBoundedIntOption(
    maxAlerts,
    INPUT_LIMITS.MAX_ALERTS,
    1,
    INPUT_LIMITS.MAX_ALERTS,
  );
  const rawClock = typeof now === 'function' ? now : () => Date.now();
  const clock = () => {
    try {
      const ts = Number(rawClock());
      if (Number.isFinite(ts) && ts >= 0 && ts <= MAX_DATE_MS) return Math.floor(ts);
    } catch { /* fall back to Date.now */ }
    return Date.now();
  };

  /** @type {Array<{ timestampMs: number, evaluated: ReturnType<typeof evaluateUltraTelemetry> } | undefined>} */
  // O(1) circular ring buffer (eliminates O(N) Array.splice shifts on full-window pushes and expiry pruning)
  const ring = new Array(safeWindowSize);
  let head = 0;
  let count = 0;
  let totalIngested = 0;
  let totalDroppedByGuard = 0;
  const cumulativeSanitization = createSanitizeStats();

  function pruneExpired(referenceNowMs) {
    if (safeMaxWindowMs === null || count === 0) return;
    const cutoff = referenceNowMs - safeMaxWindowMs;
    while (count > 0 && ring[head].timestampMs < cutoff) {
      ring[head] = undefined;
      head = (head + 1) % safeWindowSize;
      count -= 1;
    }
  }

  function push(sample) {
    const fallbackNow = clock();
    const evaluated = evaluateUltraTelemetry(sample, {
      timestampMs: fallbackNow,
      maxAlerts: safeMaxAlerts,
    });
    mergeSanitizeStats(cumulativeSanitization, evaluated.sanitization);

    const record = { timestampMs: evaluated.timestampMs, evaluated };
    if (count < safeWindowSize) {
      ring[(head + count) % safeWindowSize] = record;
      count += 1;
    } else {
      ring[head] = record;
      head = (head + 1) % safeWindowSize;
    }
    totalIngested += 1;

    pruneExpired(Math.max(fallbackNow, evaluated.timestampMs));
    return evaluated;
  }

  function pushBatch(samples) {
    if (!Array.isArray(samples)) {
      cumulativeSanitization.droppedInvalidCount += 1;
      totalDroppedByGuard += 1;
      const latestEntry = count > 0 ? ring[(head + count - 1) % safeWindowSize].evaluated : null;
      return { ingested: 0, dropped: 1, latest: latestEntry };
    }
    const totalLen = samples.length;
    let startIdx = 0;
    let dropped = 0;
    if (totalLen > safeMaxBatchSize) {
      // Keep the most recent `safeMaxBatchSize` samples to bound work safely
      dropped = totalLen - safeMaxBatchSize;
      startIdx = dropped;
      cumulativeSanitization.truncatedArraysCount += 1;
      cumulativeSanitization.droppedInvalidCount += dropped;
      totalDroppedByGuard += dropped;
    }
    let latest = null;
    for (let i = startIdx; i < totalLen; i += 1) {
      latest = push(samples[i]);
    }
    return { ingested: totalLen - startIdx, dropped, latest };
  }

  function getSnapshot() {
    const nowMs = clock();
    pruneExpired(nowMs);

    const sanitizationCopy = { ...cumulativeSanitization };

    if (count === 0) {
      return buildUnifiedPayload({
        timestampMs: nowMs,
        kpis: {
          context: evaluateContextKpi({}),
          cacheHit: evaluateCacheHitKpi({}),
          thinkingReduction: evaluateThinkingReductionKpi({}),
          vramPacking: evaluateVramPackingKpi({}),
          hostRamHeadroom: evaluateHostRamKpi({}),
        },
        sanitization: sanitizationCopy,
        maxAlerts: safeMaxAlerts,
        windowMeta: {
          sampleCount: 0,
          windowSize: safeWindowSize,
          maxWindowMs: safeMaxWindowMs,
          totalIngested,
          totalDroppedByGuard,
          spanMs: 0,
        },
      });
    }

    // Aggregate across rolling window
    let minEffectiveCtx = Infinity;
    let sumEffectiveCtx = 0;
    let ctxSamples = 0;
    let latestActiveCtx = null;
    let totalSsdWriteBytes = 0;
    let totalSsdSpillEvents = 0;
    let maxPagefileSpillMib = 0;
    let anyZeroSsdViolation = false;

    let sumLcpMatched = 0;
    let sumTotalPrompt = 0;
    const aggMissReasons = Object.create(null);

    let sumBaselineThinking = 0;
    let sumActualThinking = 0;
    let sumNrpSaved = 0;
    let sumEarlyExits = 0;
    let sumQualityAlerts = 0;

    let sumVramUsedMib = 0;
    let maxVramUsedMib = -Infinity;
    let vramSamples = 0;
    let minCapMib = KPI_TARGETS.VRAM_CAP_MIB;
    let sumResidencyPct = 0;
    let residencySamples = 0;

    let sumFreeRamGib = 0;
    let minFreeRamGib = Infinity;
    let maxFreeRamGib = -Infinity;
    let ramSamples = 0;
    let latestTotalRamGib = KPI_TARGETS.HOST_RAM_TOTAL_GIB;

    for (let i = 0; i < count; i += 1) {
      const { evaluated } = ring[(head + i) % safeWindowSize];
      const { context, cacheHit, thinkingReduction, vramPacking, hostRamHeadroom } = evaluated.kpis;

      // 1. Context
      if (context.effectiveCtxTokens !== null && Number.isFinite(context.effectiveCtxTokens)) {
        ctxSamples += 1;
        sumEffectiveCtx += context.effectiveCtxTokens;
        if (context.effectiveCtxTokens < minEffectiveCtx) minEffectiveCtx = context.effectiveCtxTokens;
      }
      if (context.activeCtxTokens !== null && Number.isFinite(context.activeCtxTokens)) {
        latestActiveCtx = context.activeCtxTokens;
      }
      totalSsdWriteBytes += finiteOrZero(context.ssdWriteBytes);
      totalSsdSpillEvents += finiteOrZero(context.ssdSpillEvents);
      if (Number.isFinite(context.pagefileSpillMib) && context.pagefileSpillMib > maxPagefileSpillMib) {
        maxPagefileSpillMib = context.pagefileSpillMib;
      }
      if (!context.zeroSsdMaintained) anyZeroSsdViolation = true;

      // 2. Cache hit (token-weighted)
      if (
        cacheHit.totalPromptTokens !== null &&
        Number.isFinite(cacheHit.totalPromptTokens) &&
        cacheHit.totalPromptTokens > 0 &&
        cacheHit.lcpMatchedTokens !== null &&
        Number.isFinite(cacheHit.lcpMatchedTokens)
      ) {
        sumLcpMatched += cacheHit.lcpMatchedTokens;
        sumTotalPrompt += cacheHit.totalPromptTokens;
      }
      const mrc = cacheHit.missReasonCounts;
      if (mrc && typeof mrc === 'object') {
        for (const reason in mrc) {
          if (!Object.prototype.hasOwnProperty.call(mrc, reason) || UNSAFE_KEYS.has(reason)) continue;
          const n = finiteOrZero(mrc[reason]);
          if (n > 0) aggMissReasons[reason] = (aggMissReasons[reason] || 0) + n;
        }
      }

      // 3. Thinking reduction (token-weighted)
      if (
        thinkingReduction.baselineThinkingTokens !== null &&
        Number.isFinite(thinkingReduction.baselineThinkingTokens) &&
        thinkingReduction.baselineThinkingTokens > 0
      ) {
        sumBaselineThinking += thinkingReduction.baselineThinkingTokens;
        sumActualThinking += finiteOrZero(thinkingReduction.actualThinkingTokens);
        sumNrpSaved += finiteOrZero(thinkingReduction.nrpSavedTokens);
      }
      sumEarlyExits += finiteOrZero(thinkingReduction.earlyExitCount);
      sumQualityAlerts += finiteOrZero(thinkingReduction.qualityAlerts);

      // 4. VRAM packing
      if (vramPacking.vramUsedMib !== null && Number.isFinite(vramPacking.vramUsedMib)) {
        vramSamples += 1;
        sumVramUsedMib += vramPacking.vramUsedMib;
        if (vramPacking.vramUsedMib > maxVramUsedMib) maxVramUsedMib = vramPacking.vramUsedMib;
        if (Number.isFinite(vramPacking.vramCapMib) && vramPacking.vramCapMib > 0 && vramPacking.vramCapMib < minCapMib) {
          minCapMib = vramPacking.vramCapMib;
        }
      }
      if (vramPacking.expertResidencyPct !== null && Number.isFinite(vramPacking.expertResidencyPct)) {
        residencySamples += 1;
        sumResidencyPct += vramPacking.expertResidencyPct;
      }

      // 5. Host RAM headroom
      if (hostRamHeadroom.freeRamGib !== null && Number.isFinite(hostRamHeadroom.freeRamGib)) {
        ramSamples += 1;
        sumFreeRamGib += hostRamHeadroom.freeRamGib;
        if (hostRamHeadroom.freeRamGib < minFreeRamGib) minFreeRamGib = hostRamHeadroom.freeRamGib;
        if (hostRamHeadroom.freeRamGib > maxFreeRamGib) maxFreeRamGib = hostRamHeadroom.freeRamGib;
        if (Number.isFinite(hostRamHeadroom.totalRamGib) && hostRamHeadroom.totalRamGib > 0) {
          latestTotalRamGib = hostRamHeadroom.totalRamGib;
        }
      }
    }

    const aggContext = evaluateContextKpi({
      configuredCtxTokens: ctxSamples > 0 ? minEffectiveCtx : undefined,
      activeCtxTokens: latestActiveCtx ?? undefined,
      ssdWriteBytes: totalSsdWriteBytes,
      ssdSpillEvents: totalSsdSpillEvents,
      pagefileSpillMib: maxPagefileSpillMib,
      zeroSsdMaintained: !anyZeroSsdViolation,
    });
    if (ctxSamples > 0) {
      aggContext.avgCtxTokens = Math.round(sumEffectiveCtx / ctxSamples);
      aggContext.minCtxTokens = Math.round(minEffectiveCtx);
    }

    const aggCacheHit = evaluateCacheHitKpi({
      lcpMatchedTokens: sumTotalPrompt > 0 ? sumLcpMatched : undefined,
      totalPromptTokens: sumTotalPrompt > 0 ? sumTotalPrompt : undefined,
      missReasons: aggMissReasons,
    });

    const aggThinking = evaluateThinkingReductionKpi({
      baselineThinkingTokens: sumBaselineThinking > 0 ? sumBaselineThinking : undefined,
      actualThinkingTokens: sumBaselineThinking > 0 ? sumActualThinking : undefined,
      nrpSavedTokens: sumBaselineThinking > 0 ? sumNrpSaved : undefined,
      earlyExitCount: sumEarlyExits,
      qualityAlerts: sumQualityAlerts,
    });

    // Use worst-case (peak) VRAM if cap was exceeded in window, otherwise average for packing efficiency
    const vramUsedForEval =
      vramSamples > 0
        ? maxVramUsedMib > minCapMib
          ? maxVramUsedMib
          : sumVramUsedMib / vramSamples
        : undefined;
    const aggVram = evaluateVramPackingKpi({
      vramUsedMib: vramUsedForEval,
      vramCapMib: minCapMib,
      expertResidencyPct: residencySamples > 0 ? sumResidencyPct / residencySamples : undefined,
    });
    if (vramSamples > 0) {
      aggVram.avgVramUsedMib = round2(sumVramUsedMib / vramSamples);
      aggVram.peakVramUsedMib = round2(maxVramUsedMib);
    }

    // Use minimum free RAM in window to safely guard multitasking headroom
    const aggHostRam = evaluateHostRamKpi({
      totalRamGib: latestTotalRamGib,
      freeRamGib: ramSamples > 0 ? minFreeRamGib : undefined,
    });
    if (ramSamples > 0) {
      aggHostRam.avgFreeRamGib = round2(sumFreeRamGib / ramSamples);
      aggHostRam.minFreeRamGib = round2(minFreeRamGib);
      aggHostRam.maxFreeRamGib = round2(maxFreeRamGib);
    }

    const firstTs = ring[head].timestampMs;
    const lastTs = ring[(head + count - 1) % safeWindowSize].timestampMs;

    return buildUnifiedPayload({
      timestampMs: lastTs,
      kpis: {
        context: aggContext,
        cacheHit: aggCacheHit,
        thinkingReduction: aggThinking,
        vramPacking: aggVram,
        hostRamHeadroom: aggHostRam,
      },
      sanitization: sanitizationCopy,
      maxAlerts: safeMaxAlerts,
      windowMeta: {
        sampleCount: count,
        windowSize: safeWindowSize,
        maxWindowMs: safeMaxWindowMs,
        totalIngested,
        totalDroppedByGuard,
        spanMs: Math.max(0, lastTs - firstTs),
      },
    });
  }

  function reset() {
    ring.fill(undefined);
    head = 0;
    count = 0;
    totalIngested = 0;
    totalDroppedByGuard = 0;
    cumulativeSanitization.sanitizedFieldsCount = 0;
    cumulativeSanitization.truncatedArraysCount = 0;
    cumulativeSanitization.droppedInvalidCount = 0;
  }

  return {
    push,
    record: push,
    pushBatch,
    getSnapshot,
    toDrawerPayload: () => getSnapshot().drawer,
    getSampleCount: () => count,
    getWindowSize: () => safeWindowSize,
    reset,
  };
}
