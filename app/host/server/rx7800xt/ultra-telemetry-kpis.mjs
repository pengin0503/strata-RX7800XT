/**
 * RX 7800 XT Ultra Telemetry Aggregator & KPI Evaluator (Zone A).
 *
 * Aggregates the 5 core RX 7800 XT optimization KPIs and produces unified
 * telemetry JSON with bilingual (ja/en) alerts and actionable suggestions
 * tailored for Strata Desktop UI (`Rx7800XtDrawer`):
 *   1. Context: 512K 0-SSD maintenance state
 *   2. Cache Hit Rate: 99.999% target (LCP matched / total prompt tokens + miss classification)
 *   3. Thinking Token Reduction: 50%+ reduction & zero quality alerts (NRP savings + early exits)
 *   4. VRAM Packing Efficiency: active VRAM cap utilization & expert residency rate
 *   5. Host RAM Headroom: Free RAM out of 32 GiB (>= 6.50 GiB GREEN, 5.0–6.5 GiB YELLOW, < 5.0 GiB RED)
 *
 * Pure Node ESM standard APIs only (zero external dependencies).
 * Enforces strict NaN/Infinity sanitization and input-size upper bounds.
 */

import { VRAM_CAP_GIB, VRAM_CAP_MIB } from './vram-budget.mjs';

export const SCHEMA_VERSION = 'rx7800xt.ultra-telemetry.v1';

export const KPI_TARGETS = Object.freeze({
  CONTEXT_TARGET_TOKENS: 512_000,
  CONTEXT_YELLOW_MIN_TOKENS: 256_000,
  CACHE_HIT_TARGET_RATE: 0.99999,
  CACHE_HIT_YELLOW_MIN_RATE: 0.995,
  THINKING_REDUCTION_TARGET_RATE: 0.50,
  THINKING_REDUCTION_YELLOW_MIN_RATE: 0.30,
  THINKING_MAX_QUALITY_ALERTS: 0,
  VRAM_CAP_GIB,
  VRAM_CAP_MIB,
  VRAM_PACKING_GREEN_MIN_RATE: 0.75,
  VRAM_EXPERT_RESIDENCY_GREEN_MIN_RATE: 0.85,
  VRAM_EXPERT_RESIDENCY_YELLOW_MIN_RATE: 0.70,
  HOST_RAM_TOTAL_GIB: 32.00,
  HOST_RAM_FREE_GREEN_MIN_GIB: 6.50,
  HOST_RAM_FREE_YELLOW_MIN_GIB: 5.00,
});

export const INPUT_LIMITS = Object.freeze({
  MAX_WINDOW_SIZE: 1000,
  DEFAULT_WINDOW_SIZE: 60,
  MAX_WINDOW_MS: 86_400_000, // 24 hours
  MAX_BATCH_SIZE: 500,
  MAX_MISS_REASONS_PER_SAMPLE: 32,
  MAX_ALERTS: 50,
  MAX_STRING_LENGTH: 256,
  MAX_SAFE_TOKENS: 1e12,
  MAX_SAFE_BYTES: 1e15,
  MAX_SAFE_MIB: 1_048_576, // 1 TiB
  MAX_SAFE_GIB: 1024,      // 1 TiB
  MAX_SAFE_COUNT: 1e9,
});

export const CACHE_MISS_REASONS = Object.freeze([
  'system_prompt_drift',
  'tool_schema_change',
  'timestamp_nonce',
  'kv_eviction',
  'context_shift',
  'cold_start',
  'tokenizer_mismatch',
  'unknown',
]);

const VALID_MISS_REASON_SET = new Set(CACHE_MISS_REASONS);

export const LEVEL_RANK = Object.freeze({
  UNKNOWN: 0,
  GREEN: 1,
  YELLOW: 2,
  RED: 3,
});

export const STATUS_LABELS = Object.freeze({
  GREEN: Object.freeze({ ja: '快調（目標達成）', en: 'Optimal (On Target)' }),
  YELLOW: Object.freeze({ ja: '注意（目標未達・監視中）', en: 'Warning (Below Target)' }),
  RED: Object.freeze({ ja: '異常（要対応）', en: 'Critical (Action Required)' }),
  UNKNOWN: Object.freeze({ ja: '計測待機中', en: 'Awaiting Telemetry' }),
});

const MISS_REASON_ACTIONS = Object.freeze({
  system_prompt_drift: Object.freeze({
    ja: 'システムプロンプトの先頭を固定化し、動的変数や指示の並び替えを末尾へ移動してください。',
    en: 'Pin the static system prompt prefix and move dynamic variables or reordered instructions to the tail.',
  }),
  tool_schema_change: Object.freeze({
    ja: 'ツール定義（JSON Schema）の順序と内容を実行間で固定し、プレフィックス無効化を防いでください。',
    en: 'Freeze tool schema ordering and definitions across turns to prevent prefix invalidation.',
  }),
  timestamp_nonce: Object.freeze({
    ja: '現在時刻・UUID・ランダムNonceをプロンプト先頭から除外し、キャッシュ境界の後ろに配置してください。',
    en: 'Remove timestamps, UUIDs, or random nonces from the cached prefix and place them after the cache boundary.',
  }),
  kv_eviction: Object.freeze({
    ja: 'KVスロットの退避が多発しています。同時セッション数を絞るか、KVキャッシュ割当枠を見直してください。',
    en: 'Frequent KV slot evictions detected. Reduce concurrent sessions or expand pinned KV cache slots.',
  }),
  context_shift: Object.freeze({
    ja: 'コンテキストシフトによる先頭破棄が発生しています。512K枠内で要約圧縮またはアンカー固定を有効化してください。',
    en: 'Context shifting invalidated the prefix. Enable summary compaction or anchor pinning within the 512K window.',
  }),
  cold_start: Object.freeze({
    ja: '初回コールドスタートによるミスです。ウォームアップ用プレフィックス読み込み後にヒット率を再確認してください。',
    en: 'Initial cold-start cache miss. Re-check hit rate after the prefix warmup completes.',
  }),
  tokenizer_mismatch: Object.freeze({
    ja: 'チャットテンプレートやトークナイザ設定の不一致を修正し、同一バイナリ列を生成してください。',
    en: 'Align chat template and tokenizer settings so identical token sequences are produced across turns.',
  }),
  unknown: Object.freeze({
    ja: 'LCPプレフィックス差分ログを確認し、プロンプト先頭の非決定的要素を特定・固定化してください。',
    en: 'Inspect LCP prefix diff logs to identify and stabilize non-deterministic elements in the prompt prefix.',
  }),
});

const RE_CONTROL_CHARS = /[\u0000-\u001f\u007f]+/g;
const RE_WHITESPACE_OR_HYPHEN = /[\s-]+/g;

function roundWithFactor(value, factor) {
  if (!Number.isFinite(value)) return 0;
  const rounded = Math.round((value + Number.EPSILON) * factor) / factor;
  return Object.is(rounded, -0) ? 0 : rounded;
}

export const round2 = (v) => roundWithFactor(v, 100);
const round4 = (v) => roundWithFactor(v, 10000);
const round5 = (v) => roundWithFactor(v, 100000);

const TARGET_HIT_RATE_PCT = round4(KPI_TARGETS.CACHE_HIT_TARGET_RATE * 100);
const TARGET_THINKING_REDUCTION_PCT = round2(KPI_TARGETS.THINKING_REDUCTION_TARGET_RATE * 100);

export function clamp(value, min, max) {
  if (!Number.isFinite(value)) return min;
  if (value < min) return min;
  if (value > max) return max;
  return value;
}

export function createSanitizeStats() {
  return {
    sanitizedFieldsCount: 0,
    truncatedArraysCount: 0,
    droppedInvalidCount: 0,
  };
}

export function mergeSanitizeStats(target, source) {
  if (!target || !source) return;
  target.sanitizedFieldsCount += source.sanitizedFieldsCount || 0;
  target.truncatedArraysCount += source.truncatedArraysCount || 0;
  target.droppedInvalidCount += source.droppedInvalidCount || 0;
}

/**
 * Safely coerces an arbitrary value into a finite number within [min, max].
 * Rejects NaN, ±Infinity, symbols, objects, booleans, empty strings, and out-of-range values.
 * Returns null if the value is absent or invalid.
 */
export function sanitizeFiniteNumber(
  value,
  opts = {},
) {
  const { min: rawMin = 0, max: rawMax = Number.MAX_SAFE_INTEGER, clampOutOfRange = false, stats = null } =
    opts && typeof opts === 'object' ? opts : {};
  const min = Number.isFinite(rawMin) ? rawMin : 0;
  const max = Number.isFinite(rawMax) && rawMax >= min ? rawMax : Number.MAX_SAFE_INTEGER;
  if (value === null || value === undefined) return null;
  if (typeof value === 'string' && value.trim() === '') return null;
  if (typeof value === 'boolean' || typeof value === 'symbol' || typeof value === 'object' || typeof value === 'function') {
    if (stats) stats.sanitizedFieldsCount += 1;
    return null;
  }
  let num;
  try {
    num = Number(value);
  } catch {
    if (stats) stats.sanitizedFieldsCount += 1;
    return null;
  }
  if (!Number.isFinite(num)) {
    if (stats) stats.sanitizedFieldsCount += 1;
    return null;
  }
  if (num < min) {
    if (stats) stats.sanitizedFieldsCount += 1;
    return clampOutOfRange ? min : null;
  }
  if (num > max) {
    if (stats) stats.sanitizedFieldsCount += 1;
    return max;
  }
  return Object.is(num, -0) ? 0 : num;
}

/**
 * Safely sanitizes a string, stripping control characters and enforcing MAX_STRING_LENGTH.
 */
export function sanitizeString(value, maxLength = INPUT_LIMITS.MAX_STRING_LENGTH, stats = null) {
  if (value === null || value === undefined) return '';
  if (typeof value === 'symbol' || typeof value === 'object' || typeof value === 'function') {
    if (stats) stats.sanitizedFieldsCount += 1;
    return '';
  }
  const raw = String(value);
  // Strip ASCII control characters (0x00-0x1F, 0x7F)
  const cleaned = raw.replace(RE_CONTROL_CHARS, ' ').trim();
  const limit = Number.isFinite(maxLength) && maxLength > 0
    ? Math.min(Math.floor(maxLength), INPUT_LIMITS.MAX_STRING_LENGTH)
    : INPUT_LIMITS.MAX_STRING_LENGTH;
  if (cleaned.length > limit) {
    if (stats) stats.sanitizedFieldsCount += 1;
    return cleaned.slice(0, limit);
  }
  return cleaned;
}

function normalizeMissReason(reason, stats = null) {
  const cleaned = sanitizeString(reason, 64, stats).toLowerCase().replace(RE_WHITESPACE_OR_HYPHEN, '_');
  if (!cleaned) return 'unknown';
  if (VALID_MISS_REASON_SET.has(cleaned)) return cleaned;
  // Friendly aliases
  if (cleaned.includes('system') || cleaned.includes('prompt')) return 'system_prompt_drift';
  if (cleaned.includes('tool') || cleaned.includes('schema')) return 'tool_schema_change';
  if (cleaned.includes('time') || cleaned.includes('nonce') || cleaned.includes('uuid')) return 'timestamp_nonce';
  if (cleaned.includes('evict') || cleaned.includes('slot')) return 'kv_eviction';
  if (cleaned.includes('shift') || cleaned.includes('trunc')) return 'context_shift';
  if (cleaned.includes('cold') || cleaned.includes('init')) return 'cold_start';
  if (cleaned.includes('token') || cleaned.includes('template')) return 'tokenizer_mismatch';
  return 'unknown';
}

function sanitizeMissReasons(input, stats = null) {
  const counts = {};
  if (!input) return counts;

  if (typeof input === 'string') {
    const key = normalizeMissReason(input, stats);
    counts[key] = (counts[key] || 0) + 1;
    return counts;
  }

  if (Array.isArray(input)) {
    const limit = INPUT_LIMITS.MAX_MISS_REASONS_PER_SAMPLE;
    const len = input.length;
    if (len > limit && stats) {
      stats.truncatedArraysCount += 1;
      stats.droppedInvalidCount += len - limit;
    }
    const end = len < limit ? len : limit;
    for (let i = 0; i < end; i += 1) {
      const entry = input[i];
      if (typeof entry === 'string') {
        const key = normalizeMissReason(entry, stats);
        counts[key] = (counts[key] || 0) + 1;
      } else if (entry && typeof entry === 'object') {
        const key = normalizeMissReason(entry.reason ?? entry.type ?? entry.code, stats);
        const count = sanitizeFiniteNumber(entry.count ?? 1, {
          min: 0,
          max: INPUT_LIMITS.MAX_SAFE_COUNT,
          stats,
        });
        if (count !== null && count > 0) {
          counts[key] = (counts[key] || 0) + Math.floor(count);
        }
      } else if (stats) {
        stats.droppedInvalidCount += 1;
      }
    }
    return counts;
  }

  if (typeof input === 'object') {
    const keys = Object.keys(input);
    const limit = INPUT_LIMITS.MAX_MISS_REASONS_PER_SAMPLE;
    if (keys.length > limit && stats) {
      stats.truncatedArraysCount += 1;
      stats.droppedInvalidCount += keys.length - limit;
    }
    const end = keys.length < limit ? keys.length : limit;
    for (let i = 0; i < end; i += 1) {
      const rawKey = keys[i];
      const key = normalizeMissReason(rawKey, stats);
      const count = sanitizeFiniteNumber(input[rawKey], {
        min: 0,
        max: INPUT_LIMITS.MAX_SAFE_COUNT,
        stats,
      });
      if (count !== null && count > 0) {
        counts[key] = (counts[key] || 0) + Math.floor(count);
      }
    }
  }

  return counts;
}

function pickTopMissReason(missReasonCounts) {
  let topReason = null;
  let topCount = 0;
  for (const reason in missReasonCounts) {
    if (!Object.prototype.hasOwnProperty.call(missReasonCounts, reason)) continue;
    const count = missReasonCounts[reason];
    if (count > topCount || (count === topCount && topReason !== null && reason < topReason)) {
      topReason = reason;
      topCount = count;
    }
  }
  return topReason;
}

function hasOwnKeys(obj) {
  for (const key in obj) {
    if (Object.prototype.hasOwnProperty.call(obj, key)) return true;
  }
  return false;
}

export function worstLevel(levels) {
  let worst = 'UNKNOWN';
  if (!Array.isArray(levels)) return worst;
  for (const lvl of levels) {
    if ((LEVEL_RANK[lvl] ?? 0) > (LEVEL_RANK[worst] ?? 0)) {
      worst = lvl;
    }
  }
  return worst;
}

function makeAlert({ kpi, code, severity, titleJa, titleEn, messageJa, messageEn, actionJa, actionEn, metrics }) {
  return {
    id: `${kpi}:${code}`,
    kpi,
    code,
    severity,
    title: { ja: titleJa, en: titleEn },
    message: { ja: messageJa, en: messageEn },
    action: { ja: actionJa, en: actionEn },
    metrics,
  };
}

/**
 * KPI 1: Context (512K 0-SSD maintenance state).
 */
export function evaluateContextKpi(raw = {}, stats = null) {
  const input = raw && typeof raw === 'object' ? raw : {};
  const targetTokens =
    sanitizeFiniteNumber(input.targetCtxTokens, {
      min: 1,
      max: INPUT_LIMITS.MAX_SAFE_TOKENS,
      stats,
    }) ?? KPI_TARGETS.CONTEXT_TARGET_TOKENS;

  const configuredCtxTokens = sanitizeFiniteNumber(
    input.configuredCtxTokens ?? input.maxCtxTokens ?? input.ctxCapacityTokens,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_TOKENS, stats },
  );
  const activeCtxTokens = sanitizeFiniteNumber(
    input.activeCtxTokens ?? input.ctxTokens,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_TOKENS, stats },
  );

  const ssdWriteBytes =
    sanitizeFiniteNumber(input.ssdWriteBytes ?? input.ssdSpillBytes, {
      min: 0,
      max: INPUT_LIMITS.MAX_SAFE_BYTES,
      stats,
    }) ?? 0;
  const ssdSpillEvents =
    sanitizeFiniteNumber(input.ssdSpillEvents, {
      min: 0,
      max: INPUT_LIMITS.MAX_SAFE_COUNT,
      stats,
    }) ?? 0;
  const pagefileSpillMib =
    sanitizeFiniteNumber(input.pagefileSpillMib, {
      min: 0,
      max: INPUT_LIMITS.MAX_SAFE_MIB,
      stats,
    }) ?? 0;
  const ssdSwapActive = input.ssdSwapActive === true || input.zeroSsdMaintained === false;

  const hasCtxMetric = configuredCtxTokens !== null || activeCtxTokens !== null;
  const zeroSsdMaintained =
    !ssdSwapActive && ssdWriteBytes === 0 && ssdSpillEvents === 0 && pagefileSpillMib === 0;

  if (!hasCtxMetric && zeroSsdMaintained && input.zeroSsdMaintained === undefined) {
    return {
      kpi: 'context',
      level: 'UNKNOWN',
      achieved: false,
      achievementPct: 0,
      targetCtxTokens: targetTokens,
      effectiveCtxTokens: null,
      activeCtxTokens: null,
      utilizationPct: null,
      zeroSsdMaintained: true,
      ssdWriteBytes: 0,
      ssdSpillEvents: 0,
      pagefileSpillMib: 0,
      alert: null,
    };
  }

  const effectiveCtxTokens = configuredCtxTokens ?? activeCtxTokens ?? 0;
  const capacityRatio = clamp(effectiveCtxTokens / targetTokens, 0, 1);
  const utilizationPct =
    activeCtxTokens !== null && effectiveCtxTokens > 0
      ? round2(clamp((activeCtxTokens / effectiveCtxTokens) * 100, 0, 100))
      : null;

  let level = 'GREEN';
  let achievementPct = round2(capacityRatio * 100);
  let alert = null;

  if (!zeroSsdMaintained) {
    level = 'RED';
    // 0-SSD violation penalizes achievement score severely
    achievementPct = round2(Math.min(achievementPct * 0.25, 25));
    alert = makeAlert({
      kpi: 'context',
      code: 'zero_ssd_violation',
      severity: 'RED',
      titleJa: '0-SSD 保護違反（SSD退避を検出）',
      titleEn: '0-SSD Invariant Violated (SSD Spill Detected)',
      messageJa: `コンテキスト処理中にSSD書き込み/退避を検出しました（書き込み: ${ssdWriteBytes} B、退避回数: ${ssdSpillEvents}、ページファイル: ${round2(pagefileSpillMib)} MiB）。`,
      messageEn: `SSD write or spill detected during context execution (writes: ${ssdWriteBytes} B, spills: ${ssdSpillEvents}, pagefile: ${round2(pagefileSpillMib)} MiB).`,
      actionJa: '直ちにKVキャッシュ圧縮（K8V4/Q8_0）を有効化し、不要セッションを退避して 0-SSD 状態へ復帰してください。',
      actionEn: 'Immediately enable KV cache quantization (K8V4/Q8_0) and evict idle sessions to restore 0-SSD operation.',
      metrics: { effectiveCtxTokens, ssdWriteBytes, ssdSpillEvents, pagefileSpillMib: round2(pagefileSpillMib) },
    });
  } else if (effectiveCtxTokens < KPI_TARGETS.CONTEXT_YELLOW_MIN_TOKENS) {
    level = 'RED';
    alert = makeAlert({
      kpi: 'context',
      code: 'context_below_256k',
      severity: 'RED',
      titleJa: 'コンテキスト上限が 256K 未満に低下',
      titleEn: 'Context Capacity Dropped Below 256K',
      messageJa: `現在の 0-SSD コンテキスト容量は ${Math.round(effectiveCtxTokens).toLocaleString('en-US')} トークンで、512K 目標に対して大幅に不足しています（達成率 ${achievementPct}%）。`,
      messageEn: `Current 0-SSD context capacity is ${Math.round(effectiveCtxTokens).toLocaleString('en-US')} tokens, well below the 512K target (${achievementPct}% achieved).`,
      actionJa: '512K 0-SSD プロファイルへ切替え、KV量子化とホストRAM余裕を確認してください。',
      actionEn: 'Switch to the 512K 0-SSD profile and verify KV quantization and host RAM headroom.',
      metrics: { effectiveCtxTokens, targetCtxTokens: targetTokens, achievementPct },
    });
  } else if (effectiveCtxTokens < targetTokens) {
    level = 'YELLOW';
    alert = makeAlert({
      kpi: 'context',
      code: 'context_below_512k',
      severity: 'YELLOW',
      titleJa: '512K コンテキスト目標未達（0-SSD 維持中）',
      titleEn: 'Below 512K Context Target (0-SSD Maintained)',
      messageJa: `0-SSD は維持していますが、現在容量は ${Math.round(effectiveCtxTokens).toLocaleString('en-US')} / ${Math.round(targetTokens).toLocaleString('en-US')} トークンです。`,
      messageEn: `0-SSD is intact, but current capacity is ${Math.round(effectiveCtxTokens).toLocaleString('en-US')} / ${Math.round(targetTokens).toLocaleString('en-US')} tokens.`,
      actionJa: 'メモリ余裕を確認のうえ、コンテキスト枠を 512K まで段階的に拡張してください。',
      actionEn: 'Verify memory headroom and step up context allocation toward 512K.',
      metrics: { effectiveCtxTokens, targetCtxTokens: targetTokens, achievementPct },
    });
  }

  return {
    kpi: 'context',
    level,
    achieved: level === 'GREEN',
    achievementPct,
    targetCtxTokens: targetTokens,
    effectiveCtxTokens: Math.round(effectiveCtxTokens),
    activeCtxTokens: activeCtxTokens === null ? null : Math.round(activeCtxTokens),
    utilizationPct,
    zeroSsdMaintained,
    ssdWriteBytes: Math.round(ssdWriteBytes),
    ssdSpillEvents: Math.round(ssdSpillEvents),
    pagefileSpillMib: round2(pagefileSpillMib),
    alert,
  };
}

/**
 * KPI 2: Cache Hit Rate (99.999% target: LCP matched tokens / total prompt tokens + miss classification).
 */
export function evaluateCacheHitKpi(raw = {}, stats = null) {
  const input = raw && typeof raw === 'object' ? raw : {};
  const totalPromptTokens = sanitizeFiniteNumber(
    input.totalPromptTokens ?? input.totalInputTokens,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_TOKENS, stats },
  );
  const rawLcpMatched = sanitizeFiniteNumber(
    input.lcpMatchedTokens ?? input.cacheHitTokens,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_TOKENS, stats },
  );
  const missReasonCounts = sanitizeMissReasons(
    input.missReasons ?? input.missReason,
    stats,
  );

  if (totalPromptTokens === null || totalPromptTokens <= 0 || rawLcpMatched === null) {
    return {
      kpi: 'cacheHit',
      level: 'UNKNOWN',
      achieved: false,
      achievementPct: 0,
      targetHitRatePct: TARGET_HIT_RATE_PCT,
      hitRate: null,
      hitRatePct: null,
      lcpMatchedTokens: rawLcpMatched === null ? null : Math.round(rawLcpMatched),
      totalPromptTokens: totalPromptTokens === null ? null : Math.round(totalPromptTokens),
      missedTokens: null,
      missReasonCounts,
      topMissReason: pickTopMissReason(missReasonCounts),
      alert: null,
    };
  }

  let lcpMatchedTokens = rawLcpMatched;
  if (lcpMatchedTokens > totalPromptTokens) {
    if (stats) stats.sanitizedFieldsCount += 1;
    lcpMatchedTokens = totalPromptTokens;
  }

  const missedTokens = Math.max(0, totalPromptTokens - lcpMatchedTokens);
  const hitRate = lcpMatchedTokens / totalPromptTokens;
  const hitRatePct = round4(hitRate * 100);
  const targetRate = KPI_TARGETS.CACHE_HIT_TARGET_RATE;
  const achievementPct = round4(clamp((hitRate / targetRate) * 100, 0, 100));

  if (missedTokens > 0 && !hasOwnKeys(missReasonCounts)) {
    missReasonCounts.unknown = 1;
  }
  const topMissReason = pickTopMissReason(missReasonCounts);

  let level = 'GREEN';
  let alert = null;

  if (hitRate < KPI_TARGETS.CACHE_HIT_YELLOW_MIN_RATE) {
    level = 'RED';
    const reasonKey = topMissReason ?? 'unknown';
    const advice = MISS_REASON_ACTIONS[reasonKey] ?? MISS_REASON_ACTIONS.unknown;
    alert = makeAlert({
      kpi: 'cacheHit',
      code: `cache_hit_critical_${reasonKey}`,
      severity: 'RED',
      titleJa: `キャッシュヒット率が大幅低下（${hitRatePct}%）`,
      titleEn: `Cache Hit Rate Critically Low (${hitRatePct}%)`,
      messageJa: `LCP一致率は ${hitRatePct}%（目標 99.999%、ミス ${Math.round(missedTokens).toLocaleString('en-US')} トークン、主因: ${reasonKey}）です。`,
      messageEn: `LCP hit rate dropped to ${hitRatePct}% (target 99.999%, missed ${Math.round(missedTokens).toLocaleString('en-US')} tokens, primary cause: ${reasonKey}).`,
      actionJa: advice.ja,
      actionEn: advice.en,
      metrics: {
        hitRatePct,
        missedTokens: Math.round(missedTokens),
        totalPromptTokens: Math.round(totalPromptTokens),
        topMissReason: reasonKey,
      },
    });
  } else if (hitRate < targetRate) {
    level = 'YELLOW';
    const reasonKey = topMissReason ?? 'unknown';
    const advice = MISS_REASON_ACTIONS[reasonKey] ?? MISS_REASON_ACTIONS.unknown;
    alert = makeAlert({
      kpi: 'cacheHit',
      code: `cache_hit_below_target_${reasonKey}`,
      severity: 'YELLOW',
      titleJa: `キャッシュヒット率が 99.999% 未満（${hitRatePct}%）`,
      titleEn: `Cache Hit Rate Below 99.999% Target (${hitRatePct}%)`,
      messageJa: `LCP一致率は ${hitRatePct}%（ミス ${Math.round(missedTokens).toLocaleString('en-US')} トークン、主因: ${reasonKey}）です。`,
      messageEn: `LCP hit rate is ${hitRatePct}% (missed ${Math.round(missedTokens).toLocaleString('en-US')} tokens, primary cause: ${reasonKey}).`,
      actionJa: advice.ja,
      actionEn: advice.en,
      metrics: {
        hitRatePct,
        missedTokens: Math.round(missedTokens),
        totalPromptTokens: Math.round(totalPromptTokens),
        topMissReason: reasonKey,
      },
    });
  }

  return {
    kpi: 'cacheHit',
    level,
    achieved: level === 'GREEN',
    achievementPct,
    targetHitRatePct: TARGET_HIT_RATE_PCT,
    hitRate: round5(hitRate),
    hitRatePct,
    lcpMatchedTokens: Math.round(lcpMatchedTokens),
    totalPromptTokens: Math.round(totalPromptTokens),
    missedTokens: Math.round(missedTokens),
    missReasonCounts,
    topMissReason,
    alert,
  };
}

/**
 * KPI 3: Thinking Token Reduction (50%+ reduction & zero quality alerts, NRP savings + early exits).
 */
export function evaluateThinkingReductionKpi(raw = {}, stats = null) {
  const input = raw && typeof raw === 'object' ? raw : {};
  const baselineThinkingTokens = sanitizeFiniteNumber(
    input.baselineThinkingTokens,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_TOKENS, stats },
  );
  const actualThinkingTokens = sanitizeFiniteNumber(
    input.actualThinkingTokens,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_TOKENS, stats },
  );
  const explicitNrpSaved = sanitizeFiniteNumber(
    input.nrpSavedTokens,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_TOKENS, stats },
  );
  const earlyExitCount =
    sanitizeFiniteNumber(input.earlyExitCount, {
      min: 0,
      max: INPUT_LIMITS.MAX_SAFE_COUNT,
      stats,
    }) ?? 0;
  const qualityAlerts =
    sanitizeFiniteNumber(input.qualityAlerts ?? input.qualityAlertCount, {
      min: 0,
      max: INPUT_LIMITS.MAX_SAFE_COUNT,
      stats,
    }) ?? 0;

  if (
    baselineThinkingTokens === null ||
    baselineThinkingTokens <= 0 ||
    (actualThinkingTokens === null && explicitNrpSaved === null)
  ) {
    return {
      kpi: 'thinkingReduction',
      level: qualityAlerts > 0 ? 'RED' : 'UNKNOWN',
      achieved: false,
      achievementPct: 0,
      targetReductionPct: TARGET_THINKING_REDUCTION_PCT,
      baselineThinkingTokens: baselineThinkingTokens === null ? null : Math.round(baselineThinkingTokens),
      actualThinkingTokens: actualThinkingTokens === null ? null : Math.round(actualThinkingTokens),
      nrpSavedTokens: explicitNrpSaved === null ? null : Math.round(explicitNrpSaved),
      reductionRate: null,
      reductionPct: null,
      earlyExitCount: Math.round(earlyExitCount),
      qualityAlerts: Math.round(qualityAlerts),
      alert:
        qualityAlerts > 0
          ? makeAlert({
              kpi: 'thinkingReduction',
              code: 'thinking_quality_alert',
              severity: 'RED',
              titleJa: `思考削減中に品質アラート発生（${Math.round(qualityAlerts)}件）`,
              titleEn: `Quality Alert During Thinking Reduction (${Math.round(qualityAlerts)})`,
              messageJa: `品質アラートが ${Math.round(qualityAlerts)} 件検出されました（目標: 0件）。`,
              messageEn: `${Math.round(qualityAlerts)} quality alert(s) detected (target: 0).`,
              actionJa: 'NRP枝刈り強度と早期終了しきい値を緩和し、思考品質を優先回復してください。',
              actionEn: 'Relax NRP pruning aggressiveness and early-exit thresholds to restore reasoning quality.',
              metrics: { qualityAlerts: Math.round(qualityAlerts), earlyExitCount: Math.round(earlyExitCount) },
            })
          : null,
    };
  }

  const derivedSaved =
    explicitNrpSaved !== null
      ? Math.min(explicitNrpSaved, baselineThinkingTokens)
      : Math.max(0, baselineThinkingTokens - actualThinkingTokens);

  const resolvedActual =
    actualThinkingTokens !== null
      ? actualThinkingTokens
      : Math.max(0, baselineThinkingTokens - derivedSaved);

  const netSaved = baselineThinkingTokens - resolvedActual;
  const reductionRate = netSaved / baselineThinkingTokens;
  const reductionPct = round2(reductionRate * 100);
  const targetRate = KPI_TARGETS.THINKING_REDUCTION_TARGET_RATE;

  let achievementPct = round2(clamp((Math.max(0, reductionRate) / targetRate) * 100, 0, 100));
  let level = 'GREEN';
  let alert = null;

  if (qualityAlerts > KPI_TARGETS.THINKING_MAX_QUALITY_ALERTS) {
    level = 'RED';
    achievementPct = round2(Math.min(achievementPct * 0.5, 49.99));
    alert = makeAlert({
      kpi: 'thinkingReduction',
      code: 'thinking_quality_alert',
      severity: 'RED',
      titleJa: `思考トークン削減で品質アラート検出（${Math.round(qualityAlerts)}件）`,
      titleEn: `Thinking Reduction Triggered Quality Alerts (${Math.round(qualityAlerts)})`,
      messageJa: `削減率は ${reductionPct}% ですが、品質アラートが ${Math.round(qualityAlerts)} 件発生しています（目標: 0件）。`,
      messageEn: `Reduction is ${reductionPct}%, but ${Math.round(qualityAlerts)} quality alert(s) occurred (target: 0).`,
      actionJa: 'NRP削減しきい値と早期終了条件を緩め、品質検証パス後に再調整してください。',
      actionEn: 'Loosen NRP pruning and early-exit criteria, then re-tune after quality checks pass.',
      metrics: {
        reductionPct,
        nrpSavedTokens: Math.round(derivedSaved),
        earlyExitCount: Math.round(earlyExitCount),
        qualityAlerts: Math.round(qualityAlerts),
      },
    });
  } else if (reductionRate < KPI_TARGETS.THINKING_REDUCTION_YELLOW_MIN_RATE) {
    level = 'RED';
    alert = makeAlert({
      kpi: 'thinkingReduction',
      code: 'thinking_reduction_low',
      severity: 'RED',
      titleJa: `思考トークン削減率が低水準（${reductionPct}%）`,
      titleEn: `Thinking Token Reduction Critically Low (${reductionPct}%)`,
      messageJa: `現在の削減率は ${reductionPct}%（目標 50%以上、NRP削減 ${Math.round(derivedSaved).toLocaleString('en-US')} tok、早期終了 ${Math.round(earlyExitCount)} 回）です。`,
      messageEn: `Current reduction is ${reductionPct}% (target >= 50%, NRP saved ${Math.round(derivedSaved).toLocaleString('en-US')} tok, early exits: ${Math.round(earlyExitCount)}).`,
      actionJa: 'NRP不要思考枝刈りを有効化し、収束判定による早期終了ルールを適用してください。',
      actionEn: 'Enable NRP redundant-thought pruning and tighten convergence-based early-exit rules.',
      metrics: {
        reductionPct,
        nrpSavedTokens: Math.round(derivedSaved),
        earlyExitCount: Math.round(earlyExitCount),
        qualityAlerts: 0,
      },
    });
  } else if (reductionRate < targetRate) {
    level = 'YELLOW';
    alert = makeAlert({
      kpi: 'thinkingReduction',
      code: 'thinking_reduction_below_50',
      severity: 'YELLOW',
      titleJa: `思考トークン削減率が 50% 未満（${reductionPct}%）`,
      titleEn: `Thinking Token Reduction Below 50% Target (${reductionPct}%)`,
      messageJa: `品質アラートは 0 件ですが、削減率は ${reductionPct}%（目標 50%+）です。`,
      messageEn: `Quality alerts remain 0, but thinking reduction is ${reductionPct}% (target 50%+).`,
      actionJa: '品質アラート 0 を維持しつつ、NRP削減率と早期終了の感度を小幅に引き上げてください。',
      actionEn: 'Incrementally raise NRP pruning and early-exit sensitivity while keeping quality alerts at 0.',
      metrics: {
        reductionPct,
        nrpSavedTokens: Math.round(derivedSaved),
        earlyExitCount: Math.round(earlyExitCount),
        qualityAlerts: 0,
      },
    });
  }

  return {
    kpi: 'thinkingReduction',
    level,
    achieved: level === 'GREEN',
    achievementPct,
    targetReductionPct: TARGET_THINKING_REDUCTION_PCT,
    baselineThinkingTokens: Math.round(baselineThinkingTokens),
    actualThinkingTokens: Math.round(resolvedActual),
    nrpSavedTokens: Math.round(derivedSaved),
    reductionRate: round4(reductionRate),
    reductionPct,
    earlyExitCount: Math.round(earlyExitCount),
    qualityAlerts: Math.round(qualityAlerts),
    alert,
  };
}

/**
 * KPI 4: VRAM Packing Efficiency (active cap utilization & expert residency rate).
 */
export function evaluateVramPackingKpi(raw = {}, stats = null) {
  const input = raw && typeof raw === 'object' ? raw : {};

  const requestedCapMib = sanitizeFiniteNumber(
    input.vramCapMib ?? input.dxgiBudgetMib,
    { min: 1, max: INPUT_LIMITS.MAX_SAFE_MIB, stats },
  );
  const effectiveCapMib = Math.min(requestedCapMib ?? Infinity, KPI_TARGETS.VRAM_CAP_MIB);

  const rawUsedMib = sanitizeFiniteNumber(
    input.vramUsedMib ?? input.vramGlobalUsedMib,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_MIB, stats },
  );
  const rawUsedGib = sanitizeFiniteNumber(
    input.vramUsedGib,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_GIB, stats },
  );
  const vramUsedMib = rawUsedMib !== null ? rawUsedMib : rawUsedGib !== null ? rawUsedGib * 1024 : null;

  // Optional heterogeneous secondary GPU (e.g. RTX 3060 12 GiB CUDA) VRAM accounting
  let secondaryVramSummary = null;
  if (Array.isArray(input.secondaryGpus) && input.secondaryGpus.length > 0) {
    const secLen = input.secondaryGpus.length < 16 ? input.secondaryGpus.length : 16;
    let secUsed = 0;
    let secTotal = 0;
    let secCount = 0;
    for (let i = 0; i < secLen; i += 1) {
      const g = input.secondaryGpus[i];
      if (!g || typeof g !== 'object') continue;
      const u = sanitizeFiniteNumber(g.vramUsedMiB ?? g.vramUsedMib, { min: 0, max: INPUT_LIMITS.MAX_SAFE_MIB, stats });
      const t = sanitizeFiniteNumber(g.vramTotalMiB ?? g.vramTotalMib, { min: 0, max: INPUT_LIMITS.MAX_SAFE_MIB, stats });
      if (u !== null) secUsed += u;
      if (t !== null) secTotal += t;
      secCount += 1;
    }
    if (secCount > 0) {
      secondaryVramSummary = {
        secondaryGpuCount: secCount,
        secondaryVramUsedMib: round2(secUsed),
        secondaryVramTotalMib: round2(secTotal),
        combinedVramUsedMib: vramUsedMib !== null ? round2(vramUsedMib + secUsed) : null,
      };
    }
  }

  const residentExperts = sanitizeFiniteNumber(input.residentExperts, {
    min: 0,
    max: INPUT_LIMITS.MAX_SAFE_COUNT,
    stats,
  });
  const totalExperts = sanitizeFiniteNumber(input.totalExperts, {
    min: 1,
    max: INPUT_LIMITS.MAX_SAFE_COUNT,
    stats,
  });
  const explicitResidencyRate = sanitizeFiniteNumber(input.expertResidencyRate, {
    min: 0,
    max: 1,
    clampOutOfRange: true,
    stats,
  });
  const explicitResidencyPct = sanitizeFiniteNumber(input.expertResidencyPct, {
    min: 0,
    max: 100,
    clampOutOfRange: true,
    stats,
  });

  let expertResidencyRate = null;
  if (residentExperts !== null && totalExperts !== null) {
    expertResidencyRate = clamp(residentExperts / totalExperts, 0, 1);
  } else if (explicitResidencyRate !== null) {
    expertResidencyRate = explicitResidencyRate;
  } else if (explicitResidencyPct !== null) {
    expertResidencyRate = explicitResidencyPct / 100;
  }

  if (vramUsedMib === null) {
    return {
      kpi: 'vramPacking',
      level: 'UNKNOWN',
      achieved: false,
      achievementPct: 0,
      vramCapMib: effectiveCapMib,
      vramCapGib: round2(effectiveCapMib / 1024),
      vramUsedMib: null,
      vramUsedGib: null,
      headroomMib: null,
      packingPct: null,
      capExceeded: false,
      expertResidencyPct: expertResidencyRate === null ? null : round2(expertResidencyRate * 100),
      residentExperts: residentExperts === null ? null : Math.round(residentExperts),
      totalExperts: totalExperts === null ? null : Math.round(totalExperts),
      alert: null,
    };
  }

  const packingRatio = vramUsedMib / effectiveCapMib;
  const packingPct = round2(packingRatio * 100);
  const capExceeded = vramUsedMib > effectiveCapMib;
  const headroomMib = round2(effectiveCapMib - vramUsedMib);
  const roundedUsedMib = round2(vramUsedMib);
  const roundedUsedGib = round2(vramUsedMib / 1024);
  const expertResidencyPct =
    expertResidencyRate === null ? null : round2(expertResidencyRate * 100);

  let level = 'GREEN';
  let alert = null;

  // Achievement score combines packing density within cap and expert residency
  let packingScore = capExceeded
    ? clamp(100 - (packingPct - 100) * 5, 0, 50)
    : clamp((packingRatio / KPI_TARGETS.VRAM_PACKING_GREEN_MIN_RATE) * 100, 0, 100);

  let achievementPct =
    expertResidencyRate !== null
      ? round2(
          packingScore * 0.5 +
            clamp((expertResidencyRate / KPI_TARGETS.VRAM_EXPERT_RESIDENCY_GREEN_MIN_RATE) * 100, 0, 100) * 0.5,
        )
      : round2(packingScore);

  if (capExceeded) {
    level = 'RED';
    achievementPct = round2(Math.min(achievementPct, 49.99));
    alert = makeAlert({
      kpi: 'vramPacking',
      code: 'vram_cap_exceeded',
      severity: 'RED',
      titleJa: `VRAM 上限 ${(effectiveCapMib / 1024).toFixed(2)} GiB（${effectiveCapMib} MiB）超過`,
      titleEn: `VRAM Cap ${(effectiveCapMib / 1024).toFixed(2)} GiB (${effectiveCapMib} MiB) Exceeded`,
      messageJa: `VRAM使用量が ${roundedUsedMib} MiB（${roundedUsedGib} GiB / ${packingPct}%）となり、保護上限 ${effectiveCapMib} MiB を超過しています。`,
      messageEn: `VRAM usage reached ${roundedUsedMib} MiB (${roundedUsedGib} GiB / ${packingPct}%), exceeding the ${effectiveCapMib} MiB safety cap.`,
      actionJa: `Block-GTQ 3.5b または GSQ-RCO IQ3_XXS へ切替えるか、エキスパート層オフロードを増やして ${effectiveCapMib} MiB 以内へ戻してください。`,
      actionEn: `Switch to Block-GTQ 3.5b or GSQ-RCO IQ3_XXS, or offload additional expert layers to stay within ${effectiveCapMib} MiB.`,
      metrics: { vramUsedMib: roundedUsedMib, vramCapMib: effectiveCapMib, packingPct, expertResidencyPct },
    });
  } else if (
    expertResidencyRate !== null &&
    expertResidencyRate < KPI_TARGETS.VRAM_EXPERT_RESIDENCY_YELLOW_MIN_RATE
  ) {
    level = 'RED';
    alert = makeAlert({
      kpi: 'vramPacking',
      code: 'expert_residency_low',
      severity: 'RED',
      titleJa: `エキスパートVRAM常駐率が低下（${expertResidencyPct}%）`,
      titleEn: `Expert VRAM Residency Critically Low (${expertResidencyPct}%)`,
      messageJa: `エキスパート常駐率が ${expertResidencyPct}%（目標 85%以上、VRAM充填率 ${packingPct}%）まで低下し、PCIe転送ボトルネックが発生しています。`,
      messageEn: `Expert residency dropped to ${expertResidencyPct}% (target >= 85%, VRAM packing ${packingPct}%), causing PCIe offload bottlenecks.`,
      actionJa: 'ホットエキスパートのVRAMピン留めを強化し、不要な画像/一時バッファのVRAM予約を解放してください。',
      actionEn: 'Pin hot experts in VRAM and release unnecessary vision or scratchpad VRAM reservations.',
      metrics: { vramUsedMib: roundedUsedMib, vramCapMib: effectiveCapMib, packingPct, expertResidencyPct },
    });
  } else if (
    packingRatio < KPI_TARGETS.VRAM_PACKING_GREEN_MIN_RATE ||
    (expertResidencyRate !== null && expertResidencyRate < KPI_TARGETS.VRAM_EXPERT_RESIDENCY_GREEN_MIN_RATE)
  ) {
    level = 'YELLOW';
    alert = makeAlert({
      kpi: 'vramPacking',
      code: 'vram_packing_suboptimal',
      severity: 'YELLOW',
      titleJa: `VRAMパッキング効率に改善余地（充填率 ${packingPct}%）`,
      titleEn: `VRAM Packing Efficiency Suboptimal (${packingPct}% Packed)`,
      messageJa: `VRAM使用量 ${roundedUsedMib} / ${effectiveCapMib} MiB（充填率 ${packingPct}%${expertResidencyPct !== null ? `、エキスパート常駐率 ${expertResidencyPct}%` : ''}）です。`,
      messageEn: `VRAM usage is ${roundedUsedMib} / ${effectiveCapMib} MiB (${packingPct}% packed${expertResidencyPct !== null ? `, expert residency ${expertResidencyPct}%` : ''}).`,
      actionJa: `${effectiveCapMib} MiB 上限の余白を活用して追加のホットエキスパートまたはKV層をVRAMへ配置してください。`,
      actionEn: `Use remaining headroom under ${effectiveCapMib} MiB to place additional hot experts or KV layers into VRAM.`,
      metrics: { vramUsedMib: roundedUsedMib, vramCapMib: effectiveCapMib, packingPct, expertResidencyPct },
    });
  }

  return {
    kpi: 'vramPacking',
    level,
    achieved: level === 'GREEN',
    achievementPct,
    vramCapMib: effectiveCapMib,
    vramCapGib: round2(effectiveCapMib / 1024),
    vramUsedMib: roundedUsedMib,
    vramUsedGib: roundedUsedGib,
    headroomMib,
    packingPct,
    capExceeded,
    expertResidencyPct,
    residentExperts: residentExperts === null ? null : Math.round(residentExperts),
    totalExperts: totalExperts === null ? null : Math.round(totalExperts),
    ...(secondaryVramSummary ? { multiGpu: secondaryVramSummary } : {}),
    alert,
  };
}

/**
 * KPI 5: Host RAM Headroom (Free RAM out of 32 GiB: >= 6.50 GiB GREEN, 5.0-6.5 GiB YELLOW, < 5.0 GiB RED).
 */
export function evaluateHostRamKpi(raw = {}, stats = null) {
  const input = raw && typeof raw === 'object' ? raw : {};

  const totalRamGib =
    sanitizeFiniteNumber(input.totalRamGib, {
      min: 1,
      max: INPUT_LIMITS.MAX_SAFE_GIB,
      stats,
    }) ?? KPI_TARGETS.HOST_RAM_TOTAL_GIB;

  const directFreeGib = sanitizeFiniteNumber(
    input.freeRamGib ?? input.availableRamGib,
    { min: 0, max: INPUT_LIMITS.MAX_SAFE_GIB, stats },
  );
  const usedRamGib = sanitizeFiniteNumber(input.usedRamGib, {
    min: 0,
    max: INPUT_LIMITS.MAX_SAFE_GIB,
    stats,
  });

  let freeRamGib = directFreeGib;
  if (freeRamGib === null && usedRamGib !== null) {
    freeRamGib = Math.max(0, totalRamGib - usedRamGib);
  }

  if (freeRamGib === null) {
    return {
      kpi: 'hostRamHeadroom',
      level: 'UNKNOWN',
      achieved: false,
      achievementPct: 0,
      totalRamGib: round2(totalRamGib),
      usedRamGib: null,
      freeRamGib: null,
      greenMinFreeGib: KPI_TARGETS.HOST_RAM_FREE_GREEN_MIN_GIB,
      yellowMinFreeGib: KPI_TARGETS.HOST_RAM_FREE_YELLOW_MIN_GIB,
      alert: null,
    };
  }

  if (freeRamGib > totalRamGib) {
    if (stats) stats.sanitizedFieldsCount += 1;
    freeRamGib = totalRamGib;
  }

  const roundedTotalGib = round2(totalRamGib);
  const resolvedUsedGib = round2(Math.max(0, totalRamGib - freeRamGib));
  const roundedFreeGib = round2(freeRamGib);
  const achievementPct = round2(
    clamp((freeRamGib / KPI_TARGETS.HOST_RAM_FREE_GREEN_MIN_GIB) * 100, 0, 100),
  );

  let level = 'GREEN';
  let alert = null;

  if (freeRamGib < KPI_TARGETS.HOST_RAM_FREE_YELLOW_MIN_GIB) {
    level = 'RED';
    alert = makeAlert({
      kpi: 'hostRamHeadroom',
      code: 'host_ram_critical',
      severity: 'RED',
      titleJa: `他作業用フリーRAM危険水準（残 ${roundedFreeGib} GiB）`,
      titleEn: `Host Free RAM Critical (${roundedFreeGib} GiB Free)`,
      messageJa: `${roundedTotalGib} GiB 中のフリーRAMが ${roundedFreeGib} GiB（危険ライン < 5.00 GiB）です。他アプリやOSの応答低下・スワップ発生の恐れがあります。`,
      messageEn: `Free host RAM is ${roundedFreeGib} GiB out of ${roundedTotalGib} GiB (critical < 5.00 GiB), risking multitasking stutter or SSD swapping.`,
      actionJa: '5段階エビクションを実行し、待機中のサブモデル・マルチチャット・重量タブを解放してフリーRAM 6.50 GiB 以上を回復してください。',
      actionEn: 'Run 5-step RAM eviction to unload idle sub-models, secondary chats, or heavy tabs until free RAM exceeds 6.50 GiB.',
      metrics: { freeRamGib: roundedFreeGib, usedRamGib: resolvedUsedGib, totalRamGib: roundedTotalGib },
    });
  } else if (freeRamGib < KPI_TARGETS.HOST_RAM_FREE_GREEN_MIN_GIB) {
    level = 'YELLOW';
    alert = makeAlert({
      kpi: 'hostRamHeadroom',
      code: 'host_ram_tight',
      severity: 'YELLOW',
      titleJa: `他作業用フリーRAMやや逼迫（残 ${roundedFreeGib} GiB）`,
      titleEn: `Host Free RAM Tight (${roundedFreeGib} GiB Free)`,
      messageJa: `${roundedTotalGib} GiB 中のフリーRAMが ${roundedFreeGib} GiB（目標 >= 6.50 GiB、注意帯 5.00–6.50 GiB）です。`,
      messageEn: `Free host RAM is ${roundedFreeGib} GiB out of ${roundedTotalGib} GiB (target >= 6.50 GiB, warning band 5.00–6.50 GiB).`,
      actionJa: '新規の並行チャットや大規模コンテキスト拡張を控え、不要キャッシュを整理してください。',
      actionEn: 'Hold off on opening parallel chats or expanding context windows and trim idle caches.',
      metrics: { freeRamGib: roundedFreeGib, usedRamGib: resolvedUsedGib, totalRamGib: roundedTotalGib },
    });
  }

  return {
    kpi: 'hostRamHeadroom',
    level,
    achieved: level === 'GREEN',
    achievementPct,
    totalRamGib: roundedTotalGib,
    usedRamGib: resolvedUsedGib,
    freeRamGib: roundedFreeGib,
    greenMinFreeGib: KPI_TARGETS.HOST_RAM_FREE_GREEN_MIN_GIB,
    yellowMinFreeGib: KPI_TARGETS.HOST_RAM_FREE_YELLOW_MIN_GIB,
    alert,
  };
}
