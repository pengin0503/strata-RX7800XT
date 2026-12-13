import { AB_MODE_ALL_TURNS, buildAbTurnPlan, shouldRunAbTurn } from './local-rlhf-wiring.mjs';
import {
  computeAdaptiveN,
  runAdaptiveBestOfN,
  runRewardGuidedSpeculativeStep,
} from './local-rlhf-bon-rsd.mjs';

export { AB_MODE_ALL_TURNS };

export const FIXED_BASELINE_KLD_GOLD_CAP = 0.001;
export const FIXED_BASELINE_KLD_SILVER_CAP = 0.005;

export const DEFAULT_ALPHA_RLVR = 0.6;

export const KLD_TIER_BADGES = Object.freeze({
  OFF: Object.freeze({
    tier: 'OFF',
    label: 'OFF (ΔKLD = 0)',
    shortLabel: 'OFF',
    allowed: true,
    maxDeltaKld: 0.0,
  }),
  GOLD_AUTO_ACCEPT: Object.freeze({
    tier: 'GOLD_AUTO_ACCEPT',
    label: 'GOLD (ΔKLD ≤ 0.001)',
    shortLabel: 'GOLD',
    allowed: true,
    maxDeltaKld: FIXED_BASELINE_KLD_GOLD_CAP,
  }),
  SILVER_ACCEPTABLE: Object.freeze({
    tier: 'SILVER_ACCEPTABLE',
    label: 'SILVER (ΔKLD ≤ 0.005)',
    shortLabel: 'SILVER',
    allowed: true,
    maxDeltaKld: FIXED_BASELINE_KLD_SILVER_CAP,
  }),
  REJECT: Object.freeze({
    tier: 'REJECT',
    label: 'REJECT (ΔKLD > 0.005)',
    shortLabel: 'REJECT',
    allowed: false,
    maxDeltaKld: null,
  }),
});

function roundNumber(value, precision = 1e9) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return 0;
  }
  const safePrecision = typeof precision === 'number' && Number.isFinite(precision) && precision > 0 ? precision : 1e9;
  const rounded = Math.round(value * safePrecision) / safePrecision;
  return rounded === 0 ? 0 : rounded;
}

function clampUnit(value, fallback) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.min(1, Math.max(0, value));
}

function extractResponseText(response) {
  if (typeof response === 'string') {
    return response;
  }
  if (response && typeof response === 'object') {
    if (typeof response.text === 'string') {
      return response.text;
    }
    if (typeof response.content === 'string') {
      return response.content;
    }
  }
  return String(response ?? '');
}

function normalizeRlvrResult(raw) {
  if (raw === null || raw === undefined) {
    return null;
  }
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    const score = clampUnit(raw, 0);
    const passed = score >= 0.5;
    return {
      score,
      rlvrScore: score,
      passed,
      badge: passed ? 'RLVR PASS' : 'RLVR FAIL',
    };
  }
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    const rawScore =
      Number.isFinite(raw.rlvrScore)
        ? raw.rlvrScore
        : Number.isFinite(raw.score)
          ? raw.score
          : raw.passed
            ? 1.0
            : 0.0;
    const score = clampUnit(rawScore, 0);
    const passed = typeof raw.passed === 'boolean' ? raw.passed : score >= 0.5;
    const badge =
      typeof raw.badge === 'string' && raw.badge.length > 0
        ? raw.badge
        : passed
          ? 'RLVR PASS'
          : 'RLVR FAIL';
    return {
      ...raw,
      score,
      rlvrScore: score,
      passed,
      badge,
    };
  }
  return null;
}

function normalizeJaResult(raw) {
  if (raw === null || raw === undefined) {
    return null;
  }
  if (typeof raw === 'number' && Number.isFinite(raw)) {
    const score = clampUnit(raw, 0);
    return {
      score,
      jaScore: score,
      badge: `JA ${Math.round(score * 100)}%`,
    };
  }
  if (typeof raw === 'object' && !Array.isArray(raw)) {
    const rawScore =
      Number.isFinite(raw.jaScore)
        ? raw.jaScore
        : Number.isFinite(raw.score)
          ? raw.score
          : 0;
    const score = clampUnit(rawScore, 0);
    const badge =
      typeof raw.badge === 'string' && raw.badge.length > 0
        ? raw.badge
        : `JA ${Math.round(score * 100)}%`;
    return {
      ...raw,
      score,
      jaScore: score,
      badge,
    };
  }
  return null;
}

function pickRecommended(scoreA, scoreB, allowSingleA = false) {
  if (scoreA !== null && scoreB !== null) {
    if (scoreA > scoreB) return 'A';
    if (scoreB > scoreA) return 'B';
    return 'tie';
  }
  return allowSingleA && scoreA !== null ? 'A' : null;
}

function computeBlendedScore(alpha, rlvrResult, jaResult) {
  const hasRlvr = rlvrResult !== null;
  const hasJa = jaResult !== null;
  if (hasRlvr && hasJa) {
    return roundNumber(alpha * rlvrResult.score + (1 - alpha) * jaResult.score, 1e6);
  }
  if (hasRlvr) {
    return roundNumber(rlvrResult.score, 1e6);
  }
  if (hasJa) {
    return roundNumber(jaResult.score, 1e6);
  }
  return null;
}

export function classifyAdapterKldTier(candidateKld, fixedBaselineKld) {
  if (typeof candidateKld !== 'number' || !Number.isFinite(candidateKld)) {
    throw new TypeError('candidateKld must be a finite number');
  }
  if (
    typeof fixedBaselineKld !== 'number' ||
    !Number.isFinite(fixedBaselineKld)
  ) {
    throw new TypeError('fixedBaselineKld must be a finite number');
  }

  const deltaKld = roundNumber(candidateKld - fixedBaselineKld, 1e9);

  if (deltaKld <= FIXED_BASELINE_KLD_GOLD_CAP) {
    return {
      deltaKld,
      tier: 'GOLD_AUTO_ACCEPT',
      allowed: true,
    };
  }

  if (deltaKld <= FIXED_BASELINE_KLD_SILVER_CAP) {
    return {
      deltaKld,
      tier: 'SILVER_ACCEPTABLE',
      allowed: true,
    };
  }

  return {
    deltaKld,
    tier: 'REJECT',
    allowed: false,
  };
}

export function formatKldTierBadge(deltaKld, opts) {
  const { enabled = true } = opts && typeof opts === 'object' ? opts : {};
  if (enabled !== true) {
    return {
      ...KLD_TIER_BADGES.OFF,
      deltaKld: 0.0,
    };
  }
  const numericDelta =
    typeof deltaKld === 'number' && Number.isFinite(deltaKld)
      ? roundNumber(deltaKld, 1e9)
      : 0.0;

  if (numericDelta <= FIXED_BASELINE_KLD_GOLD_CAP) {
    return {
      ...KLD_TIER_BADGES.GOLD_AUTO_ACCEPT,
      deltaKld: numericDelta,
    };
  }
  if (numericDelta <= FIXED_BASELINE_KLD_SILVER_CAP) {
    return {
      ...KLD_TIER_BADGES.SILVER_ACCEPTABLE,
      deltaKld: numericDelta,
    };
  }
  return {
    ...KLD_TIER_BADGES.REJECT,
    deltaKld: numericDelta,
  };
}

/**
 * In-memory telemetry tracker for Adaptive BoN, RSD, and Fixed-Baseline KLD gate.
 * Strictly zero-SSD-wear (never writes to disk).
 */
export function createRlhfTelemetryTracker() {
  const bon = {
    totalRuns: 0,
    totalCandidatesScored: 0,
    lastN: 1,
    lastMargin: 0.0,
    lastMode: 'single',
    baseWeightDeltaKld: 0.0,
  };
  const rsd = {
    totalSteps: 0,
    totalSegments: 0,
    acceptedSegments: 0,
    refinedSegments: 0,
    acceptRate: 0.0,
    estimatedFlopsSavingsRatio: 0.0,
    lastAcceptRate: 0.0,
    lastFlopsSavingsRatio: 0.0,
  };
  const kld = {
    fixedBaselineKld: null,
    lastCandidateKld: null,
    lastDeltaKld: 0.0,
    lastTier: 'OFF',
    promotions: {
      gold: 0,
      silver: 0,
      rejected: 0,
    },
  };

  function recordBonTurn(result) {
    if (!result || typeof result !== 'object') return;
    bon.totalRuns += 1;
    bon.lastMode = typeof result.mode === 'string' ? result.mode : 'single';
    if (result.mode === 'adaptive_bon' && result.bonMeta && typeof result.bonMeta === 'object') {
      bon.lastN = Number.isFinite(result.bonMeta.n) && result.bonMeta.n >= 1 ? Math.trunc(result.bonMeta.n) : 1;
      bon.totalCandidatesScored +=
        Number.isFinite(result.bonMeta.rankedCount) && result.bonMeta.rankedCount >= 0
          ? Math.trunc(result.bonMeta.rankedCount)
          : bon.lastN;
      bon.lastMargin = Number.isFinite(result.bonMeta.margin)
        ? roundNumber(result.bonMeta.margin, 1e6)
        : 0.0;
    } else if (result.runAb === true) {
      bon.lastN = 2;
      bon.totalCandidatesScored += 2;
      bon.lastMargin = Number.isFinite(result.autoHint?.margin)
        ? roundNumber(result.autoHint.margin, 1e6)
        : 0.0;
    } else {
      bon.lastN = 1;
      bon.lastMargin = 0.0;
    }
  }

  function recordRsdStep(result) {
    if (!result || typeof result !== 'object' || result.enabled !== true) return;
    rsd.totalSteps += 1;
    const total = Number.isFinite(result.totalSegments) && result.totalSegments >= 0 ? Math.trunc(result.totalSegments) : 0;
    const accepted = Number.isFinite(result.acceptedCount) && result.acceptedCount >= 0 ? Math.trunc(result.acceptedCount) : 0;
    const refined = Number.isFinite(result.refinedCount) && result.refinedCount >= 0 ? Math.trunc(result.refinedCount) : 0;
    rsd.totalSegments += total;
    rsd.acceptedSegments += accepted;
    rsd.refinedSegments += refined;
    rsd.acceptRate =
      rsd.totalSegments > 0
        ? roundNumber(rsd.acceptedSegments / rsd.totalSegments, 1e6)
        : 0.0;
    rsd.lastAcceptRate = Number.isFinite(result.acceptRate)
      ? roundNumber(result.acceptRate, 1e6)
      : 0.0;
    rsd.lastFlopsSavingsRatio = Number.isFinite(result.estimatedFlopsSavingsRatio)
      ? roundNumber(result.estimatedFlopsSavingsRatio, 1e6)
      : 0.0;
    const draftRatio = clampUnit(result.draftFlopsRatio, 0.125);
    rsd.estimatedFlopsSavingsRatio =
      rsd.totalSegments > 0
        ? roundNumber(Math.max(0, rsd.acceptRate - draftRatio), 1e6)
        : 0.0;
  }

  function recordPromotion(promoResult, opts) {
    const { fixedBaselineKld = null, candidateKld = null } = opts && typeof opts === 'object' ? opts : {};
    if (!promoResult || typeof promoResult !== 'object') return;
    if (typeof fixedBaselineKld === 'number' && Number.isFinite(fixedBaselineKld)) {
      kld.fixedBaselineKld = fixedBaselineKld;
    }
    if (typeof candidateKld === 'number' && Number.isFinite(candidateKld)) {
      kld.lastCandidateKld = candidateKld;
    }
    kld.lastTier = promoResult.tier ?? 'OFF';
    if (promoResult.tier === 'GOLD_AUTO_ACCEPT') {
      kld.promotions.gold += 1;
      kld.lastDeltaKld = roundNumber(promoResult.deltaKld ?? 0, 1e9);
    } else if (promoResult.tier === 'SILVER_ACCEPTABLE') {
      kld.promotions.silver += 1;
      kld.lastDeltaKld = roundNumber(promoResult.deltaKld ?? 0, 1e9);
    } else if (promoResult.tier === 'REJECT') {
      kld.promotions.rejected += 1;
      kld.lastDeltaKld = 0.0;
    }
  }

  function resetOnRollback() {
    kld.lastDeltaKld = 0.0;
    kld.lastTier = 'OFF';
  }

  function snapshot(opts) {
    const { enabled = false, pairCount = 0, maxN } = opts && typeof opts === 'object' ? opts : {};
    const isEnabled = enabled === true;
    const parsedPairCount = Number(pairCount);
    const safePairCount = Number.isFinite(parsedPairCount) && parsedPairCount >= 0 ? Math.trunc(parsedPairCount) : 0;
    const scheduledN = computeAdaptiveN(safePairCount, { enabled: isEnabled, maxN });
    const effectiveDeltaKld = isEnabled ? kld.lastDeltaKld : 0.0;
    const kldTierBadge = formatKldTierBadge(effectiveDeltaKld, { enabled: isEnabled });
    return {
      bon: {
        ...bon,
        enabled: isEnabled,
        scheduledN,
      },
      rsd: {
        ...rsd,
        enabled: isEnabled,
      },
      kld: {
        fixedBaselineKld: kld.fixedBaselineKld,
        lastCandidateKld: kld.lastCandidateKld,
        deltaKld: effectiveDeltaKld,
        lastTier: isEnabled ? kld.lastTier : 'OFF',
        goldCap: FIXED_BASELINE_KLD_GOLD_CAP,
        silverCap: FIXED_BASELINE_KLD_SILVER_CAP,
        promotions: { ...kld.promotions },
      },
      kldTierBadge,
    };
  }

  return {
    recordBonTurn,
    recordRsdStep,
    recordPromotion,
    resetOnRollback,
    snapshot,
  };
}

export async function orchestrateRlhfTurn(opts) {
  const {
    status,
    prompt,
    generateCandidate,
    generateBatch,
    useAdaptiveBon = false,
    pairCount = 0,
    rewardScorer,
    codeVerifier,
    jaScorer,
    weights,
    turnIndex = 0,
    baseSeed = 0,
    telemetry = null,
  } = opts && typeof opts === 'object' ? opts : {};
  const canUseAdaptiveBon =
    useAdaptiveBon === true &&
    status?.enabled === true &&
    typeof generateBatch === 'function';

  if (!shouldRunAbTurn(status)) {
    if (typeof generateCandidate === 'function') {
      const response = await generateCandidate({
        prompt,
        mode: 'single',
        turnIndex,
      });
      const out = {
        mode: 'single',
        runAb: false,
        deltaKld: 0.0,
        response,
        candidates: null,
      };
      telemetry?.recordBonTurn?.(out);
      return out;
    }

    if (typeof generateBatch === 'function') {
      const offBon = await runAdaptiveBestOfN({
        status: { ...(status && typeof status === 'object' ? status : {}), enabled: false },
        prompt,
        pairCount,
        generateBatch,
      });
      const out = {
        mode: 'single',
        runAb: false,
        deltaKld: 0.0,
        response: offBon.winner,
        candidates: null,
      };
      telemetry?.recordBonTurn?.(out);
      return out;
    }

    throw new TypeError('generateCandidate must be a function');
  }

  const alpha = clampUnit(status?.alphaRlvr, DEFAULT_ALPHA_RLVR);

  if (canUseAdaptiveBon) {
    const rlvrByIndex = new Map();
    const jaByIndex = new Map();

    const bonCodeVerifier =
      typeof codeVerifier === 'function'
        ? async (candidate, ctx) => {
            const raw = await codeVerifier(candidate, ctx);
            const norm = normalizeRlvrResult(raw);
            rlvrByIndex.set(ctx.index, norm);
            return norm ? norm.score : 0;
          }
        : undefined;

    const bonJaScorer =
      typeof jaScorer === 'function'
        ? async (candidate, ctx) => {
            const raw = await jaScorer(candidate, ctx);
            const norm = normalizeJaResult(raw);
            jaByIndex.set(ctx.index, norm);
            return norm ? norm.score : 0;
          }
        : undefined;

    const effectiveBaseSeed = Number.isFinite(status?.baseSeed)
      ? status.baseSeed
      : Number.isFinite(baseSeed) && baseSeed !== 0
        ? baseSeed
        : undefined;

    const bonStatus = {
      ...status,
      enabled: true,
      ...(effectiveBaseSeed !== undefined ? { baseSeed: effectiveBaseSeed } : {}),
    };

    const bonResult = await runAdaptiveBestOfN({
      status: bonStatus,
      prompt,
      pairCount,
      generateBatch,
      rewardScorer,
      codeVerifier: bonCodeVerifier,
      jaScorer: bonJaScorer,
      weights,
    });

    function mapBonEntryToAbCandidate(entry, label) {
      if (!entry) {
        return null;
      }
      const rlvr = rlvrByIndex.get(entry.index) ?? null;
      const jaQuality = jaByIndex.get(entry.index) ?? null;
      const text = entry.text || extractResponseText(entry.candidate);
      return {
        label,
        seed: entry.seed,
        index: entry.index,
        response: entry.candidate,
        text,
        rlvr,
        jaQuality,
        badges: {
          codeRlvr: rlvr ? rlvr.badge : null,
          jaQuality: jaQuality ? jaQuality.badge : null,
        },
        scores: entry.scores,
        rewardScore: entry.rewardScore,
        blendedScore: roundNumber(entry.rewardScore, 1e6),
      };
    }

    const candidateA = mapBonEntryToAbCandidate(bonResult.winner, 'A');
    const candidateB = mapBonEntryToAbCandidate(bonResult.runnerUp, 'B');

    const scoreA = candidateA ? candidateA.blendedScore : null;
    const scoreB = candidateB ? candidateB.blendedScore : null;
    const roundedMargin = roundNumber(bonResult.margin, 1e6);
    const recommended = pickRecommended(scoreA, scoreB, true);

    const out = {
      mode: 'adaptive_bon',
      runAb: true,
      abMode: AB_MODE_ALL_TURNS,
      deltaKld: 0.0,
      candidateA,
      candidateB,
      bonMeta: {
        n: bonResult.n,
        pairCount,
        margin: roundedMargin,
        baseWeightDeltaKld: bonResult.baseWeightDeltaKld,
        seeds: bonResult.seeds,
        weights: bonResult.weights,
        rankedCount: Array.isArray(bonResult?.rankedCandidates) ? bonResult.rankedCandidates.length : 0,
      },
      autoHint: {
        alpha,
        scoreA,
        scoreB,
        recommended,
        margin: roundedMargin,
      },
    };
    telemetry?.recordBonTurn?.(out);
    return out;
  }

  if (typeof generateCandidate !== 'function') {
    throw new TypeError('generateCandidate must be a function');
  }

  const plan = buildAbTurnPlan(status, { turnIndex, baseSeed });

  async function evaluateCandidate(planCandidate) {
    const response = await generateCandidate({
      prompt,
      label: planCandidate.label,
      temperature: planCandidate.temperature,
      seed: planCandidate.seed,
      seedOffset: planCandidate.seedOffset,
      turnIndex,
      mode: 'ab_all_turns',
    });

    const text = extractResponseText(response);

    const rlvr =
      typeof codeVerifier === 'function'
        ? normalizeRlvrResult(
            await codeVerifier({
              prompt,
              response,
              text,
              label: planCandidate.label,
              candidate: planCandidate,
            }),
          )
        : null;

    const jaQuality =
      typeof jaScorer === 'function'
        ? normalizeJaResult(
            await jaScorer({
              prompt,
              response,
              text,
              label: planCandidate.label,
              candidate: planCandidate,
            }),
          )
        : null;

    const blendedScore = computeBlendedScore(alpha, rlvr, jaQuality);

    return {
      label: planCandidate.label,
      temperature: planCandidate.temperature,
      seed: planCandidate.seed,
      seedOffset: planCandidate.seedOffset,
      response,
      text,
      rlvr,
      jaQuality,
      badges: {
        codeRlvr: rlvr ? rlvr.badge : null,
        jaQuality: jaQuality ? jaQuality.badge : null,
      },
      blendedScore,
    };
  }

  const candidateA = await evaluateCandidate(plan.candidateA);
  const candidateB = await evaluateCandidate(plan.candidateB);

  const scoreA = candidateA.blendedScore;
  const scoreB = candidateB.blendedScore;
  const recommended = pickRecommended(scoreA, scoreB, false);
  const margin = scoreA !== null && scoreB !== null ? roundNumber(Math.abs(scoreA - scoreB), 1e6) : null;

  const out = {
    mode: 'ab_all_turns',
    runAb: true,
    abMode: AB_MODE_ALL_TURNS,
    candidateA,
    candidateB,
    autoHint: {
      alpha,
      scoreA,
      scoreB,
      recommended,
      margin,
    },
  };
  telemetry?.recordBonTurn?.(out);
  return out;
}

export async function orchestrateRsdDraftStep(opts) {
  const {
    status,
    draftSegments = [],
    rewardModel,
    acceptThreshold,
    refineWithTarget,
    draftFlopsRatio,
    telemetry = null,
  } = opts && typeof opts === 'object' ? opts : {};
  const enabled = status?.enabled === true;
  const result = await runRewardGuidedSpeculativeStep({
    enabled,
    draftSegments,
    rewardModel,
    acceptThreshold,
    refineWithTarget,
    draftFlopsRatio,
  });
  telemetry?.recordRsdStep?.(result);
  return result;
}

function getActiveAdapterFromStore(store) {
  if (!store || typeof store !== 'object') {
    return null;
  }
  if (typeof store.getStatus === 'function') {
    const status = store.getStatus();
    if (status && typeof status === 'object') {
      return status.activeAdapter ?? null;
    }
  }
  if (typeof store.getActiveAdapter === 'function') {
    return store.getActiveAdapter() ?? null;
  }
  return store.activeAdapter ?? null;
}

function activateAdapterInStore(store, adapterId, metadata) {
  if (!store || typeof store !== 'object') {
    return;
  }
  if (typeof store.activate === 'function') {
    store.activate(adapterId, metadata);
    return;
  }
  if (typeof store.setActiveAdapter === 'function') {
    store.setActiveAdapter(adapterId, metadata);
    return;
  }
  if (typeof store.updateSettings === 'function') {
    store.updateSettings({ activeAdapter: adapterId });
    return;
  }
  store.activeAdapter = adapterId;
}

function rollbackAdapterInStore(store) {
  if (!store || typeof store !== 'object') {
    return;
  }
  if (typeof store.rollback === 'function') {
    store.rollback();
    return;
  }
  if (typeof store.rollbackAdapter === 'function') {
    store.rollbackAdapter();
    return;
  }
  if (typeof store.updateSettings === 'function') {
    store.updateSettings({ activeAdapter: null });
    return;
  }
  store.activeAdapter = null;
}

export function evaluateAdapterPromotion(opts) {
  const {
    candidateKld,
    fixedBaselineKld,
    adapterId,
    store,
    telemetry = null,
  } = opts && typeof opts === 'object' ? opts : {};
  const classification = classifyAdapterKldTier(candidateKld, fixedBaselineKld);
  const { deltaKld, tier } = classification;

  if (tier === 'GOLD_AUTO_ACCEPT') {
    activateAdapterInStore(store, adapterId, {
      tier,
      deltaKld,
      silverNotice: false,
    });
    const out = {
      promoted: true,
      tier: 'GOLD_AUTO_ACCEPT',
      deltaKld,
      activeAdapter: adapterId,
    };
    telemetry?.recordPromotion?.(out, { fixedBaselineKld, candidateKld });
    return out;
  }

  if (tier === 'SILVER_ACCEPTABLE') {
    activateAdapterInStore(store, adapterId, {
      tier,
      deltaKld,
      silverNotice: true,
    });
    const out = {
      promoted: true,
      tier: 'SILVER_ACCEPTABLE',
      silverNotice: true,
      deltaKld,
      activeAdapter: adapterId,
    };
    telemetry?.recordPromotion?.(out, { fixedBaselineKld, candidateKld });
    return out;
  }

  const hadActiveAdapter = Boolean(getActiveAdapterFromStore(store));
  if (hadActiveAdapter) {
    rollbackAdapterInStore(store);
  }

  const out = {
    promoted: false,
    tier: 'REJECT',
    rolledBack: true,
    deltaKld,
    activeAdapter: null,
  };
  telemetry?.recordPromotion?.(out, { fixedBaselineKld, candidateKld });
  return out;
}
