/**
 * Ultra telemetry KPI input sanitization: out-of-range high numeric values must be
 * rejected symmetrically with out-of-range low values (unless clamping is explicitly
 * requested), so corrupted GUI telemetry cannot be displayed as cap-level readings.
 */
import test from 'node:test';
import assert from 'node:assert/strict';

import {
  createSanitizeStats,
  evaluateCacheHitKpi,
  sanitizeFiniteNumber,
} from '../server/rx7800xt/ultra-telemetry-kpis.mjs';

test('sanitizeFiniteNumber rejects values above max unless clampOutOfRange is enabled', () => {
  const stats = createSanitizeStats();
  assert.equal(sanitizeFiniteNumber(250, { min: 0, max: 100, stats }), null,
    'default policy drops an above-max value instead of clamping it');
  assert.equal(stats.sanitizedFieldsCount, 1);
  assert.equal(sanitizeFiniteNumber(-5, { min: 0, max: 100, stats }), null,
    'below-min values are dropped symmetrically');
  assert.equal(stats.sanitizedFieldsCount, 2);
  assert.equal(sanitizeFiniteNumber(42, { min: 0, max: 100, stats }), 42);

  const clampedStats = createSanitizeStats();
  assert.equal(sanitizeFiniteNumber(250, { min: 0, max: 100, clampOutOfRange: true, stats: clampedStats }), 100);
  assert.equal(sanitizeFiniteNumber(-5, { min: 0, max: 100, clampOutOfRange: true, stats: clampedStats }), 0);
  assert.equal(clampedStats.sanitizedFieldsCount, 2);
});

test('evaluateCacheHitKpi treats absurd token counts as unknown instead of cap-level telemetry', () => {
  const stats = createSanitizeStats();
  const kpi = evaluateCacheHitKpi({ totalPromptTokens: 1e18, lcpMatchedTokens: 1e18 }, stats);
  assert.equal(kpi.level, 'UNKNOWN');
  assert.equal(kpi.totalPromptTokens, null);
  assert.equal(kpi.hitRatePct, null);
  assert.equal(kpi.alert, null);
  assert.ok(stats.sanitizedFieldsCount >= 2, 'both corrupted fields are counted as sanitized');

  const valid = evaluateCacheHitKpi({ totalPromptTokens: 100000, lcpMatchedTokens: 99999 });
  assert.equal(valid.level, 'GREEN');
  assert.equal(valid.totalPromptTokens, 100000);
  assert.equal(valid.lcpMatchedTokens, 99999);
});
