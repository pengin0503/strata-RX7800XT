import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { VRAM_CAP_MIB, VRAM_CAP_GIB } from '../app/host/server/rx7800xt/ram-guard.mjs';

import {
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
  evaluateUltraTelemetry,
  createUltraTelemetryAggregator,
} from '../app/host/server/rx7800xt/ultra-telemetry.mjs';

function assertBilingualAlert(alert, expectedSeverity) {
  assert.ok(alert, 'expected alert object to be present');
  assert.equal(alert.severity, expectedSeverity);
  assert.equal(typeof alert.title?.ja, 'string');
  assert.equal(typeof alert.title?.en, 'string');
  assert.equal(typeof alert.message?.ja, 'string');
  assert.equal(typeof alert.message?.en, 'string');
  assert.equal(typeof alert.action?.ja, 'string');
  assert.equal(typeof alert.action?.en, 'string');
  assert.ok(alert.title.ja.length > 0 && alert.title.en.length > 0);
  assert.ok(alert.message.ja.length > 0 && alert.message.en.length > 0);
  assert.ok(alert.action.ja.length > 0 && alert.action.en.length > 0);
}

describe('rx7800xt ultra-telemetry: 5 core KPI pure evaluators', () => {
  it('KPI 1 (Context): evaluates 512K 0-SSD GREEN, sub-512K YELLOW, sub-256K RED, and 0-SSD violation RED', () => {
    const green = evaluateContextKpi({
      configuredCtxTokens: 512_000,
      activeCtxTokens: 384_000,
      ssdWriteBytes: 0,
      ssdSpillEvents: 0,
      pagefileSpillMib: 0,
    });
    assert.equal(green.level, 'GREEN');
    assert.equal(green.achieved, true);
    assert.equal(green.achievementPct, 100);
    assert.equal(green.utilizationPct, 75);
    assert.equal(green.zeroSsdMaintained, true);
    assert.equal(green.alert, null);

    const yellow = evaluateContextKpi({
      configuredCtxTokens: 256_000,
      activeCtxTokens: 128_000,
      ssdWriteBytes: 0,
    });
    assert.equal(yellow.level, 'YELLOW');
    assert.equal(yellow.achieved, false);
    assert.equal(yellow.achievementPct, 50);
    assertBilingualAlert(yellow.alert, 'YELLOW');

    const lowRed = evaluateContextKpi({
      configuredCtxTokens: 131_072,
      ssdWriteBytes: 0,
    });
    assert.equal(lowRed.level, 'RED');
    assertBilingualAlert(lowRed.alert, 'RED');

    const ssdViolation = evaluateContextKpi({
      configuredCtxTokens: 512_000,
      activeCtxTokens: 500_000,
      ssdWriteBytes: 4096,
      ssdSpillEvents: 1,
    });
    assert.equal(ssdViolation.level, 'RED');
    assert.equal(ssdViolation.zeroSsdMaintained, false);
    assert.equal(ssdViolation.alert.code, 'zero_ssd_violation');
    assertBilingualAlert(ssdViolation.alert, 'RED');

    const unknown = evaluateContextKpi({});
    assert.equal(unknown.level, 'UNKNOWN');
    assert.equal(unknown.alert, null);
  });

  it('KPI 2 (Cache Hit): evaluates 99.999% LCP ratio, miss reason classification, and clamping', () => {
    const green = evaluateCacheHitKpi({
      lcpMatchedTokens: 999_995,
      totalPromptTokens: 1_000_000,
    });
    assert.equal(green.level, 'GREEN');
    assert.equal(green.achieved, true);
    assert.equal(green.achievementPct, 100);
    assert.equal(green.hitRatePct, 99.9995);
    assert.equal(green.alert, null);

    const yellow = evaluateCacheHitKpi({
      lcpMatchedTokens: 998_500,
      totalPromptTokens: 1_000_000,
      missReasons: ['timestamp_nonce', 'timestamp_nonce', 'cold_start'],
    });
    assert.equal(yellow.level, 'YELLOW');
    assert.equal(yellow.topMissReason, 'timestamp_nonce');
    assert.equal(yellow.missReasonCounts.timestamp_nonce, 2);
    assert.equal(yellow.missReasonCounts.cold_start, 1);
    assertBilingualAlert(yellow.alert, 'YELLOW');
    assert.match(yellow.alert.action.en, /timestamp|nonce/i);

    const red = evaluateCacheHitKpi({
      lcpMatchedTokens: 800_000,
      totalPromptTokens: 1_000_000,
      missReason: 'KV slot eviction',
    });
    assert.equal(red.level, 'RED');
    assert.equal(red.topMissReason, 'kv_eviction');
    assertBilingualAlert(red.alert, 'RED');

    // Clamp lcpMatchedTokens > totalPromptTokens
    const stats = { sanitizedFieldsCount: 0, truncatedArraysCount: 0, droppedInvalidCount: 0 };
    const clamped = evaluateCacheHitKpi({ lcpMatchedTokens: 5000, totalPromptTokens: 1000 }, stats);
    assert.equal(clamped.lcpMatchedTokens, 1000);
    assert.equal(clamped.hitRatePct, 100);
    assert.equal(stats.sanitizedFieldsCount, 1);

    // Zero denominator stays UNKNOWN
    const zero = evaluateCacheHitKpi({ lcpMatchedTokens: 0, totalPromptTokens: 0 });
    assert.equal(zero.level, 'UNKNOWN');
    assert.equal(zero.hitRate, null);
    assert.ok(CACHE_MISS_REASONS.includes('system_prompt_drift'));
  });

  it('KPI 3 (Thinking Reduction): evaluates 50%+ reduction, NRP savings, early exits, and strict 0 quality alerts', () => {
    const green = evaluateThinkingReductionKpi({
      baselineThinkingTokens: 4000,
      actualThinkingTokens: 1800,
      earlyExitCount: 3,
      qualityAlerts: 0,
    });
    assert.equal(green.level, 'GREEN');
    assert.equal(green.achieved, true);
    assert.equal(green.reductionPct, 55);
    assert.equal(green.nrpSavedTokens, 2200);
    assert.equal(green.earlyExitCount, 3);
    assert.equal(green.qualityAlerts, 0);
    assert.equal(green.alert, null);

    const yellow = evaluateThinkingReductionKpi({
      baselineThinkingTokens: 2000,
      actualThinkingTokens: 1200,
      qualityAlerts: 0,
    });
    assert.equal(yellow.level, 'YELLOW');
    assert.equal(yellow.reductionPct, 40);
    assertBilingualAlert(yellow.alert, 'YELLOW');

    const lowRed = evaluateThinkingReductionKpi({
      baselineThinkingTokens: 2000,
      actualThinkingTokens: 1700,
      qualityAlerts: 0,
    });
    assert.equal(lowRed.level, 'RED');
    assert.equal(lowRed.reductionPct, 15);
    assertBilingualAlert(lowRed.alert, 'RED');

    // High reduction but quality alert > 0 must immediately be RED
    const qualityFail = evaluateThinkingReductionKpi({
      baselineThinkingTokens: 4000,
      actualThinkingTokens: 1000,
      earlyExitCount: 5,
      qualityAlerts: 2,
    });
    assert.equal(qualityFail.level, 'RED');
    assert.equal(qualityFail.achieved, false);
    assert.equal(qualityFail.alert.code, 'thinking_quality_alert');
    assert.ok(qualityFail.achievementPct < 50);
    assertBilingualAlert(qualityFail.alert, 'RED');
  });

  it('KPI 4 (VRAM Packing): enforces active VRAM cap and expert residency thresholds', () => {
    assert.equal(KPI_TARGETS.VRAM_CAP_GIB, VRAM_CAP_GIB);
    assert.equal(KPI_TARGETS.VRAM_CAP_MIB, VRAM_CAP_MIB);

    const green = evaluateVramPackingKpi({
      vramUsedMib: 13_800,
      vramCapMib: 16_384, // must be hard-capped to the profile
      residentExperts: 58,
      totalExperts: 64,
    });
    assert.equal(green.vramCapMib, VRAM_CAP_MIB);
    assert.equal(green.level, 'GREEN');
    assert.equal(green.achieved, true);
    assert.equal(green.capExceeded, false);
    assert.equal(green.packingPct, Math.round(13_800 / VRAM_CAP_MIB * 10000) / 100);
    assert.equal(green.expertResidencyPct, 90.63);
    assert.equal(green.alert, null);

    // One MiB over the active cap is a violation.
    const overCap = evaluateVramPackingKpi({
      vramUsedGib: VRAM_CAP_GIB + 1 / 1024,
      expertResidencyPct: 95,
    });
    assert.equal(overCap.level, 'RED');
    assert.equal(overCap.capExceeded, true);
    assert.equal(overCap.alert.code, 'vram_cap_exceeded');
    assertBilingualAlert(overCap.alert, 'RED');
    for (const locale of ['ja', 'en']) {
      assert.ok(overCap.alert.title[locale].replaceAll(',', '').includes(String(VRAM_CAP_MIB)));
    }
    const smaller = evaluateVramPackingKpi({ vramUsedMib: 14_849, vramCapMib: 14_848 });
    assert.equal(smaller.vramCapMib, 14_848);
    assert.equal(smaller.level, 'RED');

    // Low packing density => YELLOW
    const underPacked = evaluateVramPackingKpi({
      vramUsedMib: 9_000,
      expertResidencyPct: 92,
    });
    assert.equal(underPacked.level, 'YELLOW');
    assert.equal(underPacked.alert.code, 'vram_packing_suboptimal');
    assertBilingualAlert(underPacked.alert, 'YELLOW');

    // Low expert residency (< 70%) => RED
    const lowResidency = evaluateVramPackingKpi({
      vramUsedMib: 13_500,
      residentExperts: 40,
      totalExperts: 64,
    });
    assert.equal(lowResidency.level, 'RED');
    assert.equal(lowResidency.alert.code, 'expert_residency_low');
    assertBilingualAlert(lowResidency.alert, 'RED');
  });

  it('KPI 5 (Host RAM Headroom): enforces >= 6.50 GiB GREEN, 5.0-6.5 GiB YELLOW, < 5.0 GiB RED', () => {
    const greenExact = evaluateHostRamKpi({ totalRamGib: 32, freeRamGib: 6.50 });
    assert.equal(greenExact.level, 'GREEN');
    assert.equal(greenExact.achieved, true);
    assert.equal(greenExact.achievementPct, 100);
    assert.equal(greenExact.usedRamGib, 25.5);
    assert.equal(greenExact.alert, null);

    const yellowHigh = evaluateHostRamKpi({ totalRamGib: 32, freeRamGib: 6.49 });
    assert.equal(yellowHigh.level, 'YELLOW');
    assertBilingualAlert(yellowHigh.alert, 'YELLOW');

    const yellowLow = evaluateHostRamKpi({ totalRamGib: 32, freeRamGib: 5.00 });
    assert.equal(yellowLow.level, 'YELLOW');
    assertBilingualAlert(yellowLow.alert, 'YELLOW');

    const red = evaluateHostRamKpi({ totalRamGib: 32, freeRamGib: 4.99 });
    assert.equal(red.level, 'RED');
    assert.equal(red.alert.code, 'host_ram_critical');
    assertBilingualAlert(red.alert, 'RED');

    // Derived from usedRamGib
    const derived = evaluateHostRamKpi({ totalRamGib: 32, usedRamGib: 24.0 });
    assert.equal(derived.freeRamGib, 8.0);
    assert.equal(derived.level, 'GREEN');
  });
});

describe('rx7800xt ultra-telemetry: unified Rx7800XtDrawer JSON & rolling window aggregator', () => {
  it('produces unified Rx7800XtDrawer JSON with sorted bilingual alerts', () => {
    const allGreen = evaluateUltraTelemetry({
      timestampMs: 1_700_000_000_000,
      context: { configuredCtxTokens: 512_000, activeCtxTokens: 400_000, ssdWriteBytes: 0 },
      cacheHit: { lcpMatchedTokens: 999_992, totalPromptTokens: 1_000_000 },
      thinkingReduction: { baselineThinkingTokens: 3000, actualThinkingTokens: 1200, earlyExitCount: 2, qualityAlerts: 0 },
      vramPacking: { vramUsedMib: 13_900, residentExperts: 60, totalExperts: 64 },
      hostRamHeadroom: { totalRamGib: 32, freeRamGib: 7.25 },
    });

    assert.equal(allGreen.schemaVersion, SCHEMA_VERSION);
    assert.equal(allGreen.overall.level, 'GREEN');
    assert.equal(allGreen.overall.allGreen, true);
    assert.equal(allGreen.overall.achievedCount, 5);
    assert.equal(allGreen.alerts.length, 0);
    assert.equal(allGreen.drawer.achieved_kpis, '5/5');
    assert.equal(allGreen.drawer.vram_global_used_mib, 13_900);
    assert.equal(allGreen.drawer.dxgi_budget_mib, VRAM_CAP_MIB);
    assert.equal(allGreen.drawer.zero_ssd_ok, true);
    assert.equal(allGreen.drawer.free_ram_gib, 7.25);
    assert.equal(allGreen.drawer.top_alert, null);

    // Mixed severity: YELLOW + RED => overall RED, RED alerts sorted before YELLOW
    const mixed = evaluateUltraTelemetry({
      context: { configuredCtxTokens: 384_000, ssdWriteBytes: 0 }, // YELLOW
      cacheHit: { lcpMatchedTokens: 998_000, totalPromptTokens: 1_000_000, missReason: 'tool_schema_change' }, // YELLOW
      thinkingReduction: { baselineThinkingTokens: 2000, actualThinkingTokens: 900, qualityAlerts: 0 }, // GREEN
      vramPacking: { vramUsedMib: VRAM_CAP_MIB + 1, expertResidencyPct: 90 }, // RED
      hostRamHeadroom: { totalRamGib: 32, freeRamGib: 4.2 }, // RED
    });

    assert.equal(mixed.overall.level, 'RED');
    assert.equal(mixed.overall.allGreen, false);
    assert.equal(mixed.drawer.critical_count, 2);
    assert.equal(mixed.drawer.warning_count, 2);
    assert.equal(mixed.alerts.length, 4);
    assert.equal(mixed.alerts[0].severity, 'RED');
    assert.equal(mixed.alerts[1].severity, 'RED');
    assert.equal(mixed.alerts[2].severity, 'YELLOW');
    assert.equal(mixed.alerts[3].severity, 'YELLOW');
    assert.deepEqual(mixed.drawer.top_alert, mixed.alerts[0]);
  });

  it('aggregates rolling windows with token-weighted cache/thinking metrics, ring eviction, and time pruning', () => {
    let fakeNow = 10_000;
    const agg = createUltraTelemetryAggregator({
      windowSize: 3,
      maxWindowMs: 5_000,
      now: () => fakeNow,
    });

    assert.equal(agg.getSnapshot().overall.level, 'UNKNOWN');

    // Sample 1: small prompt with bad hit rate (will be pruned by time/window)
    agg.push({
      timestampMs: 10_000,
      context: { configuredCtxTokens: 512_000, ssdWriteBytes: 128 }, // 0-SSD violation
      cacheHit: { lcpMatchedTokens: 500, totalPromptTokens: 1_000, missReason: 'cold_start' },
      thinkingReduction: { baselineThinkingTokens: 1000, actualThinkingTokens: 800, qualityAlerts: 0 },
      vramPacking: { vramUsedMib: 13_500, expertResidencyPct: 90 },
      hostRamHeadroom: { freeRamGib: 7.0 },
    });

    // Advance clock so sample 1 expires (> 5000ms)
    fakeNow = 16_000;

    // Sample 2 & 3: large prompts achieving 99.999%+ weighted hit rate & 55% weighted thinking reduction
    agg.push({
      timestampMs: 15_500,
      context: { configuredCtxTokens: 512_000, activeCtxTokens: 300_000, ssdWriteBytes: 0 },
      cacheHit: { lcpMatchedTokens: 999_990, totalPromptTokens: 1_000_000 },
      thinkingReduction: { baselineThinkingTokens: 2000, actualThinkingTokens: 900, earlyExitCount: 1, qualityAlerts: 0 },
      vramPacking: { vramUsedMib: 13_000, expertResidencyPct: 88 },
      hostRamHeadroom: { freeRamGib: 7.5 },
    });
    agg.push({
      timestampMs: 16_000,
      context: { configuredCtxTokens: 512_000, activeCtxTokens: 450_000, ssdWriteBytes: 0 },
      cacheHit: { lcpMatchedTokens: 1_000_000, totalPromptTokens: 1_000_000 },
      thinkingReduction: { baselineThinkingTokens: 2000, actualThinkingTokens: 900, earlyExitCount: 2, qualityAlerts: 0 },
      vramPacking: { vramUsedMib: 14_000, expertResidencyPct: 92 },
      hostRamHeadroom: { freeRamGib: 6.8 },
    });

    const snap = agg.getSnapshot();
    assert.equal(snap.window.sampleCount, 2); // Sample 1 expired
    assert.equal(snap.overall.level, 'GREEN');
    assert.equal(snap.kpis.context.zeroSsdMaintained, true);
    assert.equal(snap.kpis.cacheHit.hitRatePct, 99.9995); // 1,999,990 / 2,000,000
    assert.equal(snap.kpis.thinkingReduction.reductionPct, 55);
    assert.equal(snap.kpis.thinkingReduction.earlyExitCount, 3);
    assert.equal(snap.kpis.vramPacking.avgVramUsedMib, 13_500);
    assert.equal(snap.kpis.vramPacking.peakVramUsedMib, 14_000);
    assert.equal(snap.kpis.hostRamHeadroom.minFreeRamGib, 6.8);
    assert.equal(snap.kpis.hostRamHeadroom.maxFreeRamGib, 7.5);

    // Push a RAM dip sample -> min free RAM drives RED even if average is > 6.5 GiB
    fakeNow = 16_500;
    agg.push({
      timestampMs: 16_500,
      context: { configuredCtxTokens: 512_000, ssdWriteBytes: 0 },
      cacheHit: { lcpMatchedTokens: 100_000, totalPromptTokens: 100_000 },
      thinkingReduction: { baselineThinkingTokens: 1000, actualThinkingTokens: 400, qualityAlerts: 0 },
      vramPacking: { vramUsedMib: 13_800, expertResidencyPct: 90 },
      hostRamHeadroom: { freeRamGib: 4.5 },
    });
    const dipSnap = agg.getSnapshot();
    assert.equal(dipSnap.kpis.hostRamHeadroom.level, 'RED');
    assert.equal(dipSnap.overall.level, 'RED');
    assert.equal(agg.toDrawerPayload().free_ram_gib, 4.5);

    agg.reset();
    assert.equal(agg.getSampleCount(), 0);
    assert.equal(agg.getSnapshot().overall.level, 'UNKNOWN');
  });
});

describe('rx7800xt ultra-telemetry: NaN/Infinity sanitization & input-size upper bounds', () => {
  it('sanitizes NaN, ±Infinity, negative numbers, symbols, objects, and extreme values without throwing', () => {
    const stats = { sanitizedFieldsCount: 0, truncatedArraysCount: 0, droppedInvalidCount: 0 };
    assert.equal(sanitizeFiniteNumber(NaN, { stats }), null);
    assert.equal(sanitizeFiniteNumber(Infinity, { stats }), null);
    assert.equal(sanitizeFiniteNumber(-Infinity, { stats }), null);
    assert.equal(sanitizeFiniteNumber(-5, { min: 0, stats }), null);
    assert.equal(sanitizeFiniteNumber(Symbol('bad'), { stats }), null);
    assert.equal(sanitizeFiniteNumber({ a: 1 }, { stats }), null);
    assert.equal(sanitizeFiniteNumber(true, { stats }), null);
    assert.equal(sanitizeFiniteNumber('not-a-number', { stats }), null);
    assert.equal(sanitizeFiniteNumber(1e308, { min: 0, max: 1000, stats }), 1000);
    assert.ok(stats.sanitizedFieldsCount >= 9);

    const cleanedStr = sanitizeString('bad\u0000\u0007string\n' + 'x'.repeat(500), 64);
    assert.equal(cleanedStr.length, 64);
    assert.ok(!/[\u0000-\u001f\u007f]/.test(cleanedStr));

    // Full hostile payload must produce valid JSON with zero NaN/Infinity
    const hostile = evaluateUltraTelemetry({
      timestampMs: NaN,
      context: {
        configuredCtxTokens: Infinity,
        activeCtxTokens: -Infinity,
        ssdWriteBytes: -999,
        ssdSpillEvents: NaN,
        pagefileSpillMib: Symbol('pf'),
      },
      cacheHit: {
        lcpMatchedTokens: NaN,
        totalPromptTokens: Infinity,
        missReasons: [NaN, null, { reason: 'timestamp\u0000nonce', count: Infinity }],
      },
      thinkingReduction: {
        baselineThinkingTokens: -100,
        actualThinkingTokens: NaN,
        nrpSavedTokens: Infinity,
        earlyExitCount: NaN,
        qualityAlerts: -2,
      },
      vramPacking: {
        vramUsedMib: NaN,
        vramCapMib: Infinity,
        expertResidencyRate: Infinity,
      },
      hostRamHeadroom: {
        totalRamGib: NaN,
        freeRamGib: -Infinity,
        usedRamGib: Infinity,
      },
    });

    assert.equal(hostile.overall.level, 'UNKNOWN');
    assert.ok(hostile.sanitization.sanitizedFieldsCount > 10);
    const serialized = JSON.stringify(hostile);
    assert.ok(!serialized.includes('NaN'));
    assert.ok(!serialized.includes('Infinity'));
    assert.doesNotThrow(() => JSON.parse(serialized));
  });

  it('enforces upper-bound guards on windowSize, maxWindowMs, pushBatch length, and missReasons array size', () => {
    const baseTs = 1_700_000_000_000;
    const agg = createUltraTelemetryAggregator({
      windowSize: 999_999,
      maxBatchSize: 999_999,
      maxWindowMs: 999_999_999_999,
      now: () => baseTs + 10_000,
    });
    assert.equal(agg.getWindowSize(), INPUT_LIMITS.MAX_WINDOW_SIZE);

    // Oversized batch (> MAX_BATCH_SIZE = 500) is truncated safely
    const hugeBatch = Array.from({ length: INPUT_LIMITS.MAX_BATCH_SIZE + 120 }, (_, i) => ({
      timestampMs: baseTs + i,
      context: { configuredCtxTokens: 512_000, ssdWriteBytes: 0 },
      cacheHit: { lcpMatchedTokens: 100_000, totalPromptTokens: 100_000 },
      thinkingReduction: { baselineThinkingTokens: 1000, actualThinkingTokens: 450, qualityAlerts: 0 },
      vramPacking: { vramUsedMib: 13_600, expertResidencyPct: 90 },
      hostRamHeadroom: { freeRamGib: 7.0 },
    }));

    const batchRes = agg.pushBatch(hugeBatch);
    assert.equal(batchRes.ingested, INPUT_LIMITS.MAX_BATCH_SIZE);
    assert.equal(batchRes.dropped, 120);
    assert.equal(agg.getSampleCount(), INPUT_LIMITS.MAX_BATCH_SIZE);

    const snap = agg.getSnapshot();
    assert.equal(snap.window.maxWindowMs, INPUT_LIMITS.MAX_WINDOW_MS);
    assert.equal(snap.window.totalDroppedByGuard, 120);
    assert.ok(snap.sanitization.truncatedArraysCount >= 1);

    // Oversized missReasons array (> MAX_MISS_REASONS_PER_SAMPLE = 32) is capped
    const manyMisses = Array.from({ length: 100 }, () => 'kv_eviction');
    const missEval = evaluateUltraTelemetry({
      cacheHit: { lcpMatchedTokens: 900, totalPromptTokens: 1000, missReasons: manyMisses },
    });
    assert.equal(missEval.kpis.cacheHit.missReasonCounts.kv_eviction, INPUT_LIMITS.MAX_MISS_REASONS_PER_SAMPLE);
    assert.equal(missEval.sanitization.truncatedArraysCount, 1);
    assert.equal(missEval.sanitization.droppedInvalidCount, 100 - INPUT_LIMITS.MAX_MISS_REASONS_PER_SAMPLE);

    // Non-array pushBatch is safely rejected without throwing
    const badBatch = agg.pushBatch('not-an-array');
    assert.equal(badBatch.ingested, 0);
    assert.equal(badBatch.dropped, 1);
  });
});
