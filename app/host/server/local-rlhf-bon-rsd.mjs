/**
 * Wave O Package O4: Adaptive Best-of-N Reranking + Reward-Guided Speculative Decoding (RSD)
 * Target repo path: app/host/server/local-rlhf-bon-rsd.mjs
 *
 * Strictly opt-in (default OFF) inference-time alignment and acceleration layer
 * for Strata Desktop Local RLHF + RLVR:
 *   1. Adaptive Best-of-N schedule grounded in Best-of-N Reward Learning (arXiv:2605.30619)
 *      and RX 7800 XT batch-4 weight reuse.
 *   2. Batched Best-of-N reranking with blended RM + RLVR + Japanese fluency scoring
 *      and guaranteed zero base-weight KL drift (baseWeightDeltaKld === 0.0).
 *   3. Reward-Guided Speculative Decoding (RSD) gate grounded in Liao et al.
 *      (ICML 2025, arXiv:2501.19324).
 */

export const DEFAULT_MAX_N = 4;
export const DEFAULT_ACCEPT_THRESHOLD = 0.70;
export const DEFAULT_DRAFT_FLOPS_RATIO = 0.125; // ~1/8th target FLOPs (e.g. lightweight draft vs target)
export const DEFAULT_BASE_SEED = 1001;
export const DEFAULT_SEED_STRIDE = 9973;

export const DEFAULT_REWARD_WEIGHTS = Object.freeze({
  rm: 0.50,
  rlvr: 0.35,
  ja: 0.15,
});

/**
 * Computes the adaptive Best-of-N batch size from collected preference pair count.
 *
 * Schedule:
 *   - enabled === false     -> 1 (bypass)
 *   - pairCount < 20        -> 4 (early phase: widens BT/SimPO preference margins)
 *   - 20 <= pairCount < 50  -> 3 (mid phase)
 *   - pairCount >= 50       -> 2 (mature phase: fast low-latency A/B)
 * Always clamped by explicit `maxN` (default 4).
 *
 * @param {number} [pairCount=0]
 * @param {{ enabled?: boolean, maxN?: number }} [opts={}]
 * @returns {number}
 */
export function computeAdaptiveN(pairCount = 0, opts = {}) {
  if (opts && opts.enabled === false) {
    return 1;
  }

  const maxN =
    opts && Number.isFinite(opts.maxN)
      ? Math.max(1, Math.floor(opts.maxN))
      : DEFAULT_MAX_N;

  const count =
    Number.isFinite(pairCount) && pairCount > 0 ? Math.floor(pairCount) : 0;

  let scheduledN;
  if (count < 20) {
    scheduledN = 4;
  } else if (count < 50) {
    scheduledN = 3;
  } else {
    scheduledN = 2;
  }

  return Math.min(scheduledN, maxN);
}

/**
 * Resolves blended reward weights from options, falling back to DEFAULT_REWARD_WEIGHTS.
 *
 * @param {{ rm?: number, rlvr?: number, ja?: number, w_rm?: number, w_rlvr?: number, w_ja?: number }} [weights]
 * @returns {{ rm: number, rlvr: number, ja: number }}
 */
function resolveWeights(weights = {}) {
  const rm = Number.isFinite(weights?.rm)
    ? weights.rm
    : Number.isFinite(weights?.w_rm)
      ? weights.w_rm
      : DEFAULT_REWARD_WEIGHTS.rm;
  const rlvr = Number.isFinite(weights?.rlvr)
    ? weights.rlvr
    : Number.isFinite(weights?.w_rlvr)
      ? weights.w_rlvr
      : DEFAULT_REWARD_WEIGHTS.rlvr;
  const ja = Number.isFinite(weights?.ja)
    ? weights.ja
    : Number.isFinite(weights?.w_ja)
      ? weights.w_ja
      : DEFAULT_REWARD_WEIGHTS.ja;

  return { rm, rlvr, ja };
}

/**
 * Generates N distinct deterministic seeds for batched candidate sampling.
 *
 * @param {number} n
 * @param {number} [baseSeed=DEFAULT_BASE_SEED]
 * @returns {number[]}
 */
function buildDistinctSeeds(n, baseSeed = DEFAULT_BASE_SEED) {
  const count = Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
  const start = Number.isFinite(baseSeed) ? Math.floor(baseSeed) : DEFAULT_BASE_SEED;
  return Array.from({ length: count }, (_, index) => start + index * DEFAULT_SEED_STRIDE);
}

/**
 * Safely invokes a scorer callback and coerces its result to a finite number.
 *
 * @param {Function | undefined} scorer
 * @param {unknown} candidate
 * @param {object} context
 * @returns {Promise<number>}
 */
async function safeScore(scorer, candidate, context) {
  if (typeof scorer !== 'function') {
    return 0;
  }
  const value = await scorer(candidate, context);
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : 0;
}

/**
 * Runs Batched Adaptive Best-of-N inference-time reranking.
 *
 * Strictly opt-in: when `status?.enabled !== true`, calls `generateBatch` with `n = 1`
 * and returns a single response with zero reranking overhead and `deltaKld: 0.0`.
 *
 * When enabled, generates `N` distinct-seed candidates, scores each with
 * `rewardScore = w_rm * rm + w_rlvr * rlvr + w_ja * ja`, ranks them descending,
 * selects `winner` (rank 1) and `runnerUp` (rank 2) for Strata Desktop's A/B card,
 * and guarantees `baseWeightDeltaKld: 0.0`.
 *
 * @param {object} params
 * @param {{ enabled?: boolean, maxN?: number, weights?: object, baseSeed?: number }} [params.status]
 * @param {string} params.prompt
 * @param {number} [params.pairCount=0]
 * @param {Function} params.generateBatch
 * @param {Function} [params.rewardScorer]
 * @param {Function} [params.codeVerifier]
 * @param {Function} [params.jaScorer]
 * @param {{ rm?: number, rlvr?: number, ja?: number, w_rm?: number, w_rlvr?: number, w_ja?: number }} [params.weights]
 * @returns {Promise<object>}
 */
export async function runAdaptiveBestOfN({
  status = {},
  prompt,
  pairCount = 0,
  generateBatch,
  rewardScorer,
  codeVerifier,
  jaScorer,
  weights,
} = {}) {
  if (typeof generateBatch !== 'function') {
    throw new TypeError('runAdaptiveBestOfN requires a generateBatch function');
  }

  const isEnabled = status?.enabled === true;
  const baseSeed = Number.isFinite(status?.baseSeed)
    ? Math.floor(status.baseSeed)
    : DEFAULT_BASE_SEED;

  if (!isEnabled) {
    const seeds = buildDistinctSeeds(1, baseSeed);
    const raw = await generateBatch({ prompt, n: 1, seeds });
    const list = Array.isArray(raw) ? raw : raw != null ? [raw] : [];
    const singleCandidate = list[0] ?? null;

    return {
      enabled: false,
      mode: 'single',
      n: 1,
      seeds,
      deltaKld: 0.0,
      baseWeightDeltaKld: 0.0,
      winner: singleCandidate,
      runnerUp: null,
      margin: 0,
      abPair: singleCandidate != null ? [singleCandidate] : [],
      candidates: singleCandidate != null ? [singleCandidate] : [],
    };
  }

  const n = computeAdaptiveN(pairCount, { enabled: true, maxN: status?.maxN });
  const seeds = buildDistinctSeeds(n, baseSeed);
  const resolvedWeights = resolveWeights(weights ?? status?.weights);

  const rawCandidates = await generateBatch({ prompt, n, seeds });
  const candidateList = Array.isArray(rawCandidates)
    ? rawCandidates.slice(0, n)
    : rawCandidates != null
      ? [rawCandidates]
      : [];

  const scored = await Promise.all(
    candidateList.map(async (candidate, index) => {
      const seed = seeds[index];
      const ctx = { prompt, index, seed };
      const [rm, rlvr, ja] = await Promise.all([
        safeScore(rewardScorer, candidate, ctx),
        safeScore(codeVerifier, candidate, ctx),
        safeScore(jaScorer, candidate, ctx),
      ]);

      const rawScore =
        resolvedWeights.rm * rm +
        resolvedWeights.rlvr * rlvr +
        resolvedWeights.ja * ja;
      const rewardScore = Number.isFinite(rawScore) ? rawScore : 0;

      const text =
        typeof candidate === 'string'
          ? candidate
          : typeof candidate?.text === 'string'
            ? candidate.text
            : '';

      return {
        index,
        seed,
        candidate,
        text,
        scores: { rm, rlvr, ja },
        rewardScore,
      };
    }),
  );

  // Deterministic descending sort by blended rewardScore; tie-break by original index.
  const rankedCandidates = scored.sort((a, b) => {
    if (b.rewardScore !== a.rewardScore) {
      return b.rewardScore - a.rewardScore;
    }
    return a.index - b.index;
  });

  const winner = rankedCandidates[0] ?? null;
  const runnerUp = rankedCandidates[1] ?? null;
  const rawMargin = winner && runnerUp ? winner.rewardScore - runnerUp.rewardScore : 0;
  const margin = Number.isFinite(rawMargin) ? rawMargin : 0;

  return {
    enabled: true,
    mode: 'adaptive_bon',
    n,
    seeds,
    weights: resolvedWeights,
    deltaKld: 0.0,
    baseWeightDeltaKld: 0.0,
    winner,
    runnerUp,
    margin,
    abPair: winner && runnerUp ? [winner, runnerUp] : winner ? [winner] : [],
    rankedCandidates,
  };
}

/**
 * Reward-Guided Speculative Decoding (RSD) gate (ICML 2025, arXiv:2501.19324).
 *
 * Strictly opt-in: when `enabled !== true`, bypasses reward evaluation and target
 * refinement with zero overhead.
 *
 * When enabled, evaluates each draft segment using `rewardModel`:
 *   - `reward >= acceptThreshold` (default 0.70): accepted immediately without
 *     calling `refineWithTarget`.
 *   - `reward < acceptThreshold`: invokes `refineWithTarget` to regenerate/refine
 *     the segment with the target model.
 *
 * @param {object} params
 * @param {boolean} [params.enabled=false]
 * @param {Array<string | object>} [params.draftSegments=[]]
 * @param {Function} [params.rewardModel]
 * @param {number} [params.acceptThreshold=DEFAULT_ACCEPT_THRESHOLD]
 * @param {Function} [params.refineWithTarget]
 * @param {number} [params.draftFlopsRatio=DEFAULT_DRAFT_FLOPS_RATIO]
 * @returns {Promise<{
 *   enabled: boolean,
 *   mode: string,
 *   acceptThreshold: number,
 *   draftFlopsRatio: number,
 *   totalSegments: number,
 *   acceptedCount: number,
 *   refinedCount: number,
 *   acceptRate: number,
 *   estimatedFlopsSavingsRatio: number,
 *   outputSegments: Array<string | object>,
 *   decisions: Array<object>
 * }>}
 */
export async function runRewardGuidedSpeculativeStep({
  enabled = false,
  draftSegments = [],
  rewardModel,
  acceptThreshold = DEFAULT_ACCEPT_THRESHOLD,
  refineWithTarget,
  draftFlopsRatio = DEFAULT_DRAFT_FLOPS_RATIO,
} = {}) {
  const segments = Array.isArray(draftSegments) ? draftSegments : [];
  const threshold = Number.isFinite(acceptThreshold)
    ? acceptThreshold
    : DEFAULT_ACCEPT_THRESHOLD;
  const draftCostRatio =
    Number.isFinite(draftFlopsRatio) && draftFlopsRatio >= 0
      ? Math.min(1, draftFlopsRatio)
      : DEFAULT_DRAFT_FLOPS_RATIO;

  if (enabled !== true) {
    return {
      enabled: false,
      mode: 'single',
      acceptThreshold: threshold,
      draftFlopsRatio: draftCostRatio,
      totalSegments: segments.length,
      acceptedCount: 0,
      refinedCount: 0,
      acceptRate: 0,
      estimatedFlopsSavingsRatio: 0,
      outputSegments: [...segments],
      decisions: [],
    };
  }

  if (typeof rewardModel !== 'function') {
    throw new TypeError(
      'runRewardGuidedSpeculativeStep requires a rewardModel function when enabled',
    );
  }
  if (typeof refineWithTarget !== 'function') {
    throw new TypeError(
      'runRewardGuidedSpeculativeStep requires a refineWithTarget function when enabled',
    );
  }

  let acceptedCount = 0;
  let refinedCount = 0;
  const outputSegments = [];
  const decisions = [];

  for (let index = 0; index < segments.length; index += 1) {
    const segment = segments[index];
    const rawReward = await rewardModel(segment, {
      index,
      prefixSegments: outputSegments,
    });
    const numericReward = Number(rawReward);
    const reward = Number.isFinite(numericReward) ? numericReward : 0;

    if (reward >= threshold) {
      acceptedCount += 1;
      outputSegments.push(segment);
      decisions.push({
        index,
        reward,
        accepted: true,
        refined: false,
        source: 'draft',
        output: segment,
      });
    } else {
      refinedCount += 1;
      const refinedSegment = await refineWithTarget(segment, {
        index,
        reward,
        prefixSegments: outputSegments,
      });
      outputSegments.push(refinedSegment);
      decisions.push({
        index,
        reward,
        accepted: false,
        refined: true,
        source: 'target',
        output: refinedSegment,
      });
    }
  }

  const totalSegments = segments.length;
  const acceptRate = totalSegments === 0 ? 0 : acceptedCount / totalSegments;
  // Baseline target-only cost = 1.0 per segment.
  // RSD cost = draftCostRatio per segment + 1.0 * (refinedCount / totalSegments).
  // Savings ratio = 1 - (draftCostRatio + (1 - acceptRate)) = acceptRate - draftCostRatio, clamped to >= 0.
  const estimatedFlopsSavingsRatio =
    totalSegments === 0 ? 0 : Math.max(0, acceptRate - draftCostRatio);

  return {
    enabled: true,
    mode: 'rsd',
    acceptThreshold: threshold,
    draftFlopsRatio: draftCostRatio,
    totalSegments,
    acceptedCount,
    refinedCount,
    acceptRate,
    estimatedFlopsSavingsRatio,
    outputSegments,
    decisions,
  };
}
