// Paired A/B winner evaluation must not drop a promoted arm because optional
// report metadata is absent or carries an empty nested env_overrides object.
import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluateAbWinners } from '../server/rx7800xt/optin-control.mjs';

function makePairedReport(arm, { config = { runs: 3 }, summaryExtra = {} } = {}) {
  const baseline = {
    arm: { name: 'baseline', is_baseline: true, env_overrides: {} },
    verdict: 'BASELINE',
    status: 'PASS',
    bit_exact: true,
    bit_exact_ok: true,
    zero_ssd: true,
    zero_ssd_ok: true,
    gate_failures: [],
    all_runs_ok: true,
    runs_completed: 3,
    gain_pct: 0,
  };
  return {
    mode: 'execute',
    config,
    summary: {
      all_gates_passed: true,
      arms: [baseline, arm],
      ...summaryExtra,
    },
  };
}

function makePromotedArm(overrides = {}) {
  return {
    arm: { name: 'optin-q8', env_overrides: {} },
    env_overrides: { STRATA_Q8_INPLACE: '1' },
    verdict: 'PROMOTE',
    status: 'PASS',
    bit_exact: true,
    bit_exact_ok: true,
    zero_ssd: true,
    zero_ssd_ok: true,
    gate_failures: [],
    all_runs_ok: true,
    runs_completed: 3,
    gain_pct: 6.5,
    ...overrides,
  };
}

test('empty nested arm.env_overrides does not mask populated flat env_overrides', () => {
  const result = evaluateAbWinners(makePairedReport(makePromotedArm()));
  assert.deepEqual(result.winners, { STRATA_Q8_INPLACE: '1' });
  assert.deepEqual(result.summary.promotedArms, ['optin-q8']);
  assert.equal(result.summary.allGatesPassed, true);
});

test('paired report without config.runs still accepts all_runs_ok completed arms', () => {
  const result = evaluateAbWinners(makePairedReport(makePromotedArm(), { config: undefined }));
  assert.deepEqual(result.winners, { STRATA_Q8_INPLACE: '1' });
  assert.deepEqual(result.summary.promotedArms, ['optin-q8']);
  assert.equal(result.summary.allGatesPassed, true);
});

test('existing hard gates still reject unsafe arms', () => {
  const cases = [
    { verdict: 'HOLD' },
    { bit_exact_ok: false },
    { zero_ssd_ok: false },
    { arm: { name: 'optin-q8', env_overrides: {}, wave32_kernels_build: true } },
    { gate_failures: ['KL_DRIFT'] },
    { status: 'FAIL' },
  ];
  for (const patch of cases) {
    const result = evaluateAbWinners(makePairedReport(makePromotedArm(patch)));
    assert.deepEqual(result.winners, {}, `expected no winners for ${JSON.stringify(patch)}`);
    assert.deepEqual(result.summary.promotedArms, []);
  }
});
