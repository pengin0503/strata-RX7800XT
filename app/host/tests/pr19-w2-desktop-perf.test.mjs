import test from 'node:test';
import assert from 'node:assert/strict';
import { runAdaptiveBestOfN } from '../server/local-rlhf-bon-rsd.mjs';

test('W2-11: runAdaptiveBestOfN preserves baseWeightDeltaKld === 0.0 and scales cleanly', async () => {
  const scores = { 'candidate 0': 0.42, 'candidate 1': 0.91, 'candidate 2': 0.77, 'candidate 3': 0.25 };
  const t0 = performance.now();
  let last = null;
  for (let i = 0; i < 200; i++) {
    last = await runAdaptiveBestOfN({
      status: { enabled: true },
      pairCount: 5,
      prompt: 'テスト応答',
      generateBatch: async ({ n }) =>
        Array.from({ length: n }, (_, k) => ({ id: `c${k}`, text: `candidate ${k}` })),
      rewardScorer: async (cand) => scores[typeof cand === 'string' ? cand : cand.text] ?? 0.1,
      jaScorer: async () => 0.9,
    });
  }
  const elapsedMs = performance.now() - t0;
  assert.equal(last.baseWeightDeltaKld, 0.0);
  assert.equal(last.winner.text, 'candidate 1');
  assert.equal(last.runnerUp.text, 'candidate 2');
  assert.ok(elapsedMs < 1500, `200 BoN runs took ${elapsedMs.toFixed(2)}ms (expected <1500ms)`);
});
