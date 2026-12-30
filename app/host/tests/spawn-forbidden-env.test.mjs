/**
 * Native spawn sanitization must honor the RX 7800 XT runtime-profile SSOT for forbidden
 * present env vars — in particular STRATA_DRIVE_TEMP unset (0 B unintended SSD spill).
 * Pure offline: no sockets, no GPU, no spawn.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { linuxRocmEnv } from '../server/native-control-spawn.mjs';
import { forbiddenPresentEnvKeys, validateRuntimeEnvForProfile } from '../server/rx7800xt/os-runtime-profile.mjs';

const LINUX = process.platform === 'linux';

test('forbiddenPresentEnvKeys is the frozen SSOT list of all-OS forbidden present variables', () => {
  const keys = forbiddenPresentEnvKeys();
  assert(Object.isFrozen(keys));
  assert.deepEqual([...keys].sort(), [
    'GPU_MAX_HW_QUEUES', 'HSA_OVERRIDE_GFX_VERSION', 'STRATA_DRIVE_TEMP',
  ]);
  const env = Object.fromEntries(keys.map(k => [k, '/tmp/ssd-spill']));
  const violations = validateRuntimeEnvForProfile('linux_rocm_headless', env).violations
    .filter(v => v.code === 'FORBIDDEN_VAR_ALL_OS');
  assert.deepEqual(violations.map(v => v.key).sort(), [...keys].sort());
});

test('linuxRocmEnv strips STRATA_DRIVE_TEMP and every SSOT forbidden present var without mutating input', { skip: !LINUX }, () => {
  const input = {
    PATH: '/usr/bin',
    STRATA_DRIVE_TEMP: '/mnt/nvme/ssd_spill_forbidden',
    GPU_MAX_HW_QUEUES: '8',
    HSA_OVERRIDE_GFX_VERSION: '11.0.0',
    CUSTOM_USER_VAR: 'keep-me',
  };
  const snapshot = { ...input };
  const out = linuxRocmEnv(input, { backend: 'hip' });
  assert.deepEqual(input, snapshot, 'caller env must not be mutated');
  for (const key of forbiddenPresentEnvKeys()) {
    assert.equal(Object.hasOwn(out, key), false, `${key} must never reach the engine env`);
  }
  assert.equal(out.CUSTOM_USER_VAR, 'keep-me');
});

test('STRATA_DRIVE_TEMP strip is a hard invariant and cannot be opted out', { skip: !LINUX }, () => {
  const out = linuxRocmEnv({
    STRATA_RX7800XT_AUTO_OPT: '0',
    STRATA_DRIVE_TEMP: '/tmp',
    CUSTOM_USER_VAR: 'keep-me',
  }, { backend: 'hip' });
  assert.equal(Object.hasOwn(out, 'STRATA_DRIVE_TEMP'), false);
  assert.equal(out.STRATA_RX7800XT_AUTO_OPT, '0');
  assert.equal(out.CUSTOM_USER_VAR, 'keep-me');
});

test('linuxRocmEnv still preserves explicit user overrides and injected ROCm defaults', { skip: !LINUX }, () => {
  const out = linuxRocmEnv({
    STRATA_DRIVE_TEMP: '/tmp',
    STRATA_HIP_GRAPH: '0',
    STRATA_HIP_SAFE_CAP_MIB: '15360',
  }, { backend: 'hip' });
  assert.equal(Object.hasOwn(out, 'STRATA_DRIVE_TEMP'), false);
  assert.equal(out.STRATA_HIP_GRAPH, '0');
  assert.equal(out.STRATA_HIP_SAFE_CAP_MIB, '15360');
  assert.equal(out.STRATA_KV_FP8, '0');
  assert.equal(out.STRATA_HC_Q8, '0');
});

test('a legacy cap cannot exceed the effective display limit at HIP launch', { skip: !LINUX }, () => {
  const input = { STRATA_DGPU_DISPLAY: '1', STRATA_SAFE_HIP_CAP_MIB: '15872' };
  const out = linuxRocmEnv(input, { backend: 'hip' });
  for (const key of ['STRATA_SAFE_HIP_CAP_MIB', 'STRATA_HIP_SAFE_CAP_MIB', 'STRATA_VRAM_CAP_MIB']) {
    assert.equal(out[key], '15360', key);
  }
  assert.equal(input.STRATA_SAFE_HIP_CAP_MIB, '15872');
});
