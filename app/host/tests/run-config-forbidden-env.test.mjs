/**
 * Hand-edited run configs must flag all RX 7800 XT (gfx1101) forbidden env invariants,
 * not just GPU_MAX_HW_QUEUES / Windows STRATA_HIP_GRAPH (design D2 + gfx1101 invariants).
 * Pure offline: no sockets, no GPU, no host state.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { checkRunConfig } from '../server/run-config-check.mjs';

const RX_HW = { gpus: [{ name: 'AMD Radeon RX 7800 XT', vendor: 'amd', arch: 'gfx1101', vram_gb: 16 }] };

test('forbidden gfx1101 env vars in a hand-edited run config are warned about without blocking the start', () => {
  const env = {
    STRATA_KV_FP8: '1',
    STRATA_HC_Q8: 'true',
    STRATA_DRIVE_TEMP: '/tmp',
    HSA_OVERRIDE_GFX_VERSION: '11.0.0',
    STRATA_HIP_GRAPH: '1',
  };
  const result = checkRunConfig(JSON.stringify({ env }, null, 2), { hardware: RX_HW, platform: 'linux', env: {} });
  assert.equal(result.ok, true, 'warnings never hold back the start');
  const warnings = result.issues.filter(i => i.code === 'rx7800xt-env-invariant');
  assert.deepEqual(warnings.map(i => i.params.name).sort(), [
    'HSA_OVERRIDE_GFX_VERSION', 'STRATA_DRIVE_TEMP', 'STRATA_HC_Q8', 'STRATA_KV_FP8',
  ]);
  assert(warnings.every(i => i.level === 'warning' && i.key === 'env' && i.line === 2));
  assert(warnings.every(i => i.message.includes(i.params.name)), 'the plain-English detail names the variable');
});

test('universal invariants are reported even when hardware is not known yet', () => {
  const result = checkRunConfig(JSON.stringify({ env: { STRATA_DRIVE_TEMP: '/mnt/scratch', STRATA_KV_FP8: '1' } }));
  assert.equal(result.ok, true);
  assert.deepEqual(result.issues.map(i => [i.code, i.params.name]).sort(), [
    ['rx7800xt-env-invariant', 'STRATA_DRIVE_TEMP'],
    ['rx7800xt-env-invariant', 'STRATA_KV_FP8'],
  ]);
});

test('already-reported queue and Windows graph warnings are not duplicated', () => {
  const env = { GPU_MAX_HW_QUEUES: '4', STRATA_HIP_GRAPH: '1', STRATA_KV_FP8: '1' };
  const linux = checkRunConfig(JSON.stringify({ env }), { hardware: RX_HW, platform: 'linux', env: {} });
  assert.deepEqual(linux.issues.map(i => [i.code, i.params.name]), [
    ['rx7800xt-hip-hw-queues', 'GPU_MAX_HW_QUEUES'],
    ['rx7800xt-env-invariant', 'STRATA_KV_FP8'],
  ]);
  const win = checkRunConfig(JSON.stringify({ env }), { hardware: RX_HW, platform: 'win32', env: {} });
  assert.deepEqual(win.issues.map(i => [i.code, i.params.name]), [
    ['win11-hip-hw-queues', 'GPU_MAX_HW_QUEUES'],
    ['win11-hip-graph', 'STRATA_HIP_GRAPH'],
    ['rx7800xt-env-invariant', 'STRATA_KV_FP8'],
  ]);
});

test('safe env values and real type errors keep their existing behavior', () => {
  const clean = checkRunConfig(JSON.stringify({ env: { STRATA_KV_FP8: '0', STRATA_HIP_GRAPH: '1', STRATA_HC_Q8: '0' } }), {
    hardware: RX_HW, platform: 'linux', env: {},
  });
  assert.deepEqual(clean, { ok: true, issues: [] });
  const badType = checkRunConfig(JSON.stringify({ env: { STRATA_KV_FP8: 1 } }));
  assert.equal(badType.ok, false);
  assert.equal(badType.issues.find(i => i.code === 'env-value')?.params.name, 'STRATA_KV_FP8');
});

test('invalid env objects return errors without suppressing independent warnings', () => {
  const env = { STRATA_DRIVE_TEMP: { toString: false }, STRATA_KV_FP8: '1' };
  const result = checkRunConfig(JSON.stringify({ env }));
  assert.equal(result.ok, false);
  assert.deepEqual(result.issues.map(i => [i.code, i.params.name]), [
    ['env-value', 'STRATA_DRIVE_TEMP'],
    ['rx7800xt-env-invariant', 'STRATA_KV_FP8'],
  ]);
});

test('environment names cannot be empty or contain the assignment delimiter', () => {
  const env = { '': 'bad', 'STRATA_DRIVE_TEMP=tmp': 'bad', CUSTOM: 'x=y' };
  const result = checkRunConfig(JSON.stringify({ env }));
  assert.equal(result.ok, false);
  assert.deepEqual(result.issues.map(i => [i.code, i.params.name]), [
    ['env-name', ''], ['env-name', 'STRATA_DRIVE_TEMP=tmp'],
  ]);
});
