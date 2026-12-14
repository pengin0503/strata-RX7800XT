import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DEFAULT_ACCEPT_THRESHOLD,
  DEFAULT_DRAFT_FLOPS_RATIO,
  computeAdaptiveN,
  runAdaptiveBestOfN,
  runRewardGuidedSpeculativeStep,
} from '../server/local-rlhf-bon-rsd.mjs';

test('1) Default OFF guard enforces N=1, mode=single, deltaKld=0.0, and zero reranking overhead', async () => {
  const batchCalls = [];
  let rmCalls = 0;
  let rlvrCalls = 0;
  let jaCalls = 0;

  const result = await runAdaptiveBestOfN({
    status: {}, // enabled omitted -> default OFF
    prompt: 'Explain KV cache quantization on RX 7800 XT.',
    pairCount: 5,
    generateBatch: async ({ prompt, n, seeds }) => {
      batchCalls.push({ prompt, n, seeds });
      return [{ id: 'single-0', text: 'Direct single-pass answer.' }];
    },
    rewardScorer: async () => {
      rmCalls += 1;
      return 0.99;
    },
    codeVerifier: async () => {
      rlvrCalls += 1;
      return 1.0;
    },
    jaScorer: async () => {
      jaCalls += 1;
      return 0.95;
    },
  });

  assert.equal(result.enabled, false);
  assert.equal(result.mode, 'single');
  assert.equal(result.n, 1);
  assert.equal(result.deltaKld, 0.0);
  assert.equal(result.baseWeightDeltaKld, 0.0);
  assert.equal(result.winner.id, 'single-0');
  assert.equal(result.runnerUp, null);
  assert.equal(batchCalls.length, 1);
  assert.equal(batchCalls[0].n, 1);
  assert.equal(batchCalls[0].seeds.length, 1);
  assert.equal(rmCalls, 0);
  assert.equal(rlvrCalls, 0);
  assert.equal(jaCalls, 0);

  // Explicit enabled: false in computeAdaptiveN also returns 1
  for (const count of [0, 5]) assert.equal(computeAdaptiveN(count, { enabled: false }), 1);

  // RSD default OFF guard: zero rewardModel or refineWithTarget calls
  let rsdRewardCalls = 0;
  let rsdRefineCalls = 0;
  const rsdOff = await runRewardGuidedSpeculativeStep({
    draftSegments: ['seg-1', 'seg-2'],
    rewardModel: async () => {
      rsdRewardCalls += 1;
      return 0.9;
    },
    refineWithTarget: async (seg) => {
      rsdRefineCalls += 1;
      return `refined:${seg}`;
    },
  });
  assert.equal(rsdOff.enabled, false);
  assert.equal(rsdOff.mode, 'single');
  assert.equal(rsdOff.acceptedCount, 0);
  assert.equal(rsdOff.refinedCount, 0);
  assert.equal(rsdOff.acceptRate, 0);
  assert.equal(rsdOff.estimatedFlopsSavingsRatio, 0);
  assert.deepEqual(rsdOff.outputSegments, ['seg-1', 'seg-2']);
  assert.equal(rsdRewardCalls, 0);
  assert.equal(rsdRefineCalls, 0);
});

test('2) Adaptive N schedule maps early/mid/mature pair counts and respects maxN cap', () => {
  // Early phase: pairCount < 20 -> N = 4
  assert.equal(computeAdaptiveN(0, { enabled: true }), 4);
  assert.equal(computeAdaptiveN(5, { enabled: true }), 4);
  assert.equal(computeAdaptiveN(19, { enabled: true }), 4);
  assert.equal(computeAdaptiveN(NaN, { enabled: true }), 4);

  // Mid phase: 20 <= pairCount < 50 -> N = 3
  assert.equal(computeAdaptiveN(20, { enabled: true }), 3);
  assert.equal(computeAdaptiveN(25, { enabled: true }), 3);
  assert.equal(computeAdaptiveN(30, { enabled: true }), 3);
  assert.equal(computeAdaptiveN(49, { enabled: true }), 3);

  // Mature phase: pairCount >= 50 -> N = 2
  assert.equal(computeAdaptiveN(50, { enabled: true }), 2);
  assert.equal(computeAdaptiveN(75, { enabled: true }), 2);
  assert.equal(computeAdaptiveN(80, { enabled: true }), 2);

  // Explicit maxN cap
  assert.equal(computeAdaptiveN(-10, { enabled: true, maxN: 2 }), 2);
  assert.equal(computeAdaptiveN(5, { enabled: true, maxN: 2 }), 2);
  assert.equal(computeAdaptiveN(30, { enabled: true, maxN: 2 }), 2);
});

test('3) Batched Best-of-N reranker picks top-1 winner + runner-up across 4 candidates with baseWeightDeltaKld === 0', async () => {
  const candidates = [
    { id: 'cand-A', text: 'Draft A', rm: 0.60, rlvr: 0.40, ja: 0.80 }, // 0.5*0.60 + 0.35*0.40 + 0.15*0.80 = 0.56
    { id: 'cand-B', text: 'Draft B', rm: 0.90, rlvr: 1.00, ja: 0.80 }, // 0.5*0.90 + 0.35*1.00 + 0.15*0.80 = 0.92 (winner)
    { id: 'cand-C', text: 'Draft C', rm: 0.30, rlvr: 0.20, ja: 0.50 }, // 0.5*0.30 + 0.35*0.20 + 0.15*0.50 = 0.295
    { id: 'cand-D', text: 'Draft D', rm: 0.80, rlvr: 0.80, ja: 0.90 }, // 0.5*0.80 + 0.35*0.80 + 0.15*0.90 = 0.815 (runnerUp)
  ];

  let observedN = 0;
  let observedSeeds = [];

  const result = await runAdaptiveBestOfN({
    status: { enabled: true },
    prompt: 'Write a Vulkan shader helper in WGSL with Japanese comments.',
    pairCount: 5, // early phase -> N = 4
    generateBatch: async ({ n, seeds }) => {
      observedN = n;
      observedSeeds = seeds;
      return candidates;
    },
    rewardScorer: async (cand) => cand.rm,
    codeVerifier: async (cand) => cand.rlvr,
    jaScorer: async (cand) => cand.ja,
  });

  assert.equal(result.enabled, true);
  assert.equal(result.mode, 'adaptive_bon');
  assert.equal(result.n, 4);
  assert.equal(observedN, 4);
  assert.equal(new Set(observedSeeds).size, 4, 'all 4 candidate seeds must be distinct');
  assert.equal(result.deltaKld, 0.0);
  assert.equal(result.baseWeightDeltaKld, 0.0);

  assert.equal(result.winner.candidate.id, 'cand-B');
  assert.ok(Math.abs(result.winner.rewardScore - 0.92) < 1e-12);

  assert.equal(result.runnerUp.candidate.id, 'cand-D');
  assert.ok(Math.abs(result.runnerUp.rewardScore - 0.815) < 1e-12);

  assert.equal(result.abPair.length, 2);
  assert.equal(result.abPair[0].candidate.id, 'cand-B');
  assert.equal(result.abPair[1].candidate.id, 'cand-D');
  assert.ok(Math.abs(result.margin - (0.92 - 0.815)) < 1e-12);
  assert.deepEqual(
    result.rankedCandidates.map((entry) => entry.candidate.id),
    ['cand-B', 'cand-D', 'cand-A', 'cand-C'],
  );
});

test('4) RSD gate accepts high-reward segments without target calls, refines low-reward segments, and reports exact savings', async () => {
  const draftSegments = [
    'Step 1: Parse ROCm hipBLASLt tile config.',
    'Step 2: Hallucinated register offset 0xDEAD.',
    'Step 3: Reuse weights across batch=4.',
    'Step 4: Emit verified JSON benchmark summary.',
  ];

  const rewardsByIndex = [0.88, 0.42, 0.70, 0.91]; // >= 0.70 accepted (3 of 4), index 1 refined
  const scoredSegments = [];
  const refinedIndices = [];

  const result = await runRewardGuidedSpeculativeStep({
    enabled: true,
    draftSegments,
    acceptThreshold: DEFAULT_ACCEPT_THRESHOLD, // 0.70
    rewardModel: async (segment, { index }) => {
      scoredSegments[index] = segment;
      return rewardsByIndex[index];
    },
    refineWithTarget: async (segment, { index }) => {
      refinedIndices.push(index);
      return `Step 2 (target-refined): Use verified tile stride from ${segment.slice(0, 6)}.`;
    },
  });

  assert.equal(result.enabled, true);
  assert.equal(result.mode, 'rsd');
  assert.equal(result.acceptedCount, 3);
  assert.equal(result.refinedCount, 1);
  assert.deepEqual(scoredSegments, draftSegments);
  assert.deepEqual(refinedIndices, [1]);

  // Exact acceptRate = 3 / 4 = 0.75
  assert.equal(result.acceptRate, 0.75);
  // Exact estimatedFlopsSavingsRatio = acceptRate - DEFAULT_DRAFT_FLOPS_RATIO = 0.75 - 0.125 = 0.625
  assert.equal(result.estimatedFlopsSavingsRatio, 0.75 - DEFAULT_DRAFT_FLOPS_RATIO);
  assert.equal(result.estimatedFlopsSavingsRatio, 0.625);

  assert.equal(result.outputSegments.length, 4);
  assert.equal(result.outputSegments[0], draftSegments[0]);
  assert.equal(result.outputSegments[1], `Step 2 (target-refined): Use verified tile stride from ${draftSegments[1].slice(0, 6)}.`);
  assert.equal(result.outputSegments[2], draftSegments[2]);
  assert.equal(result.outputSegments[3], draftSegments[3]);
});
