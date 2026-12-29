import test from 'node:test';
import assert from 'node:assert/strict';
import {
  VRAM_CAP_KEYS,
  VRAM_CAP_MIB,
  VRAM_CAP_GIB,
  explicitVramCapMiB,
  kfdVramCapEnv,
  vramCapMiBForProfile,
} from '../server/rx7800xt/vram-budget.mjs';
import { OS_RUNTIME_PROFILES } from '../server/rx7800xt/os-runtime-profile.mjs';

test('explicitVramCapMiB takes the tightest valid integer among all three aliases', () => {
  assert.deepEqual(VRAM_CAP_KEYS, [
    'STRATA_VRAM_CAP_MIB', 'STRATA_HIP_SAFE_CAP_MIB', 'STRATA_SAFE_HIP_CAP_MIB',
  ]);
  assert.equal(Object.isFrozen(VRAM_CAP_KEYS), true);
  assert.equal(explicitVramCapMiB(null), null);
  assert.equal(explicitVramCapMiB({}), null);
  assert.equal(explicitVramCapMiB({ STRATA_VRAM_CAP_MIB: '15872' }), 15872);
  assert.equal(explicitVramCapMiB({
    STRATA_VRAM_CAP_MIB: '15872',
    STRATA_HIP_SAFE_CAP_MIB: ' 014800 ',
    STRATA_SAFE_HIP_CAP_MIB: '14900',
  }), 14800);
  // Order of keys must not matter; only the numeric minimum wins.
  assert.equal(explicitVramCapMiB({
    STRATA_SAFE_HIP_CAP_MIB: '1024',
    STRATA_HIP_SAFE_CAP_MIB: '99999',
    STRATA_VRAM_CAP_MIB: '4096',
  }), 1024);
  // Inclusive upper bound and lower bound of valid explicit caps.
  assert.equal(explicitVramCapMiB({ STRATA_VRAM_CAP_MIB: '1048576' }), 1048576);
  assert.equal(explicitVramCapMiB({ STRATA_VRAM_CAP_MIB: '1' }), 1);
});

test('explicitVramCapMiB ignores malformed and overflowing alias values', () => {
  const bad = ['', '   ', '0', '-1', '+1024', '1.5', '1e3', '15872MiB', '0x4000', '12_000', 'NaN'];
  for (const key of VRAM_CAP_KEYS) {
    for (const value of bad) {
      assert.equal(explicitVramCapMiB({ [key]: value }), null, `${key}=${value}`);
    }
  }
  // Overflow above 2^20 MiB is ignored rather than clamped or throwing.
  assert.equal(explicitVramCapMiB({ STRATA_VRAM_CAP_MIB: '1048577' }), null);
  // One malformed alias must not hide a valid tighter cap on another alias.
  assert.equal(explicitVramCapMiB({
    STRATA_VRAM_CAP_MIB: 'bad',
    STRATA_HIP_SAFE_CAP_MIB: '12288',
    STRATA_SAFE_HIP_CAP_MIB: '15873',
  }), 12288);
});

test('kfdVramCapEnv leaves headless rendering-device detection to the driver', () => {
  assert.deepEqual(kfdVramCapEnv({}), {});
  assert.deepEqual(kfdVramCapEnv({ DISPLAY: ':0', WAYLAND_DISPLAY: 'wayland-0' }), {});
  assert.deepEqual(kfdVramCapEnv({ STRATA_DGPU_DISPLAY: 'off', STRATA_OS_PROFILE: 'linux_rocm_headless' }), {});
  // Explicit cap is applied to every alias even without a display flag.
  const env = { STRATA_VRAM_CAP_MIB: '014800' };
  const caps = kfdVramCapEnv(env);
  assert.deepEqual(caps, Object.fromEntries(VRAM_CAP_KEYS.map(key => [key, '14800'])));
  assert.deepEqual(env, { STRATA_VRAM_CAP_MIB: '014800' });
  // Exact headless maximum is allowed and returned unchanged.
  assert.equal(kfdVramCapEnv({ STRATA_VRAM_CAP_MIB: '15872' }).STRATA_VRAM_CAP_MIB, '15872');
  assert.equal(kfdVramCapEnv({ STRATA_VRAM_CAP_MIB: '1' }).STRATA_VRAM_CAP_MIB, '1');
});

test('kfdVramCapEnv applies the 15360 MiB display ceiling and tightest explicit cap', () => {
  for (const env of [
    { STRATA_OS_PROFILE: 'linux_rocm_display' },
    { STRATA_DGPU_DISPLAY: '1' },
    { STRATA_DGPU_DISPLAY: 'YeS' },
    { STRATA_DGPU_DISPLAY: 'TRUE' },
    { STRATA_DGPU_DISPLAY: 'On' },
  ]) {
    const caps = kfdVramCapEnv(env);
    for (const key of VRAM_CAP_KEYS) assert.equal(caps[key], '15360', JSON.stringify(env));
  }
  // Display ceiling wins over a larger headless cap; a tighter explicit cap wins over both.
  assert.equal(kfdVramCapEnv({
    STRATA_OS_PROFILE: 'linux_rocm_display',
    STRATA_VRAM_CAP_MIB: '15872',
  }).STRATA_VRAM_CAP_MIB, '15360');
  assert.equal(kfdVramCapEnv({
    STRATA_DGPU_DISPLAY: '1',
    STRATA_VRAM_CAP_MIB: '14900',
    STRATA_HIP_SAFE_CAP_MIB: '15872',
  }).STRATA_HIP_SAFE_CAP_MIB, '14900');
});

test('kfdVramCapEnv rejects every out-of-range alias before a live model is replaced', () => {
  for (const key of VRAM_CAP_KEYS) {
    for (const bad of ['', '0', '-1', ' 100', '15873', '15000MB', '1.5', '1048576']) {
      assert.throws(() => kfdVramCapEnv({ [key]: bad }), err =>
        err instanceof RangeError && err.message.includes(key), `${key}=${bad}`);
    }
  }
  assert.throws(() => kfdVramCapEnv({
    STRATA_DGPU_DISPLAY: '1',
    STRATA_VRAM_CAP_MIB: '15872',
    STRATA_SAFE_HIP_CAP_MIB: '15873',
  }), /STRATA_SAFE_HIP_CAP_MIB/);
});

test('vramCapMiBForProfile combines profile and explicit caps without raising the profile', () => {
  const headless = OS_RUNTIME_PROFILES.linux_rocm_headless;
  const display = OS_RUNTIME_PROFILES.linux_rocm_display;
  assert.equal(headless.vramCapMiB, 15872);
  assert.equal(display.vramCapMiB, 15360);
  assert.equal(vramCapMiBForProfile(headless, {}), 15872);
  assert.equal(vramCapMiBForProfile(display, {}), 15360);
  assert.equal(vramCapMiBForProfile(headless, { STRATA_VRAM_CAP_MIB: '14000' }), 14000);
  assert.equal(vramCapMiBForProfile(display, { STRATA_VRAM_CAP_MIB: '15872' }), 15360);
  assert.equal(vramCapMiBForProfile(headless, { STRATA_HIP_SAFE_CAP_MIB: '1' }), 1);
  // Invalid or huge explicit caps fall back to the profile ceiling; display alone never lowers it.
  assert.equal(vramCapMiBForProfile(headless, { STRATA_VRAM_CAP_MIB: '1048576' }), 15872);
  assert.equal(vramCapMiBForProfile(headless, { STRATA_VRAM_CAP_MIB: 'bad' }), 15872);
  assert.equal(vramCapMiBForProfile(headless, { STRATA_DGPU_DISPLAY: '1' }), 15872);
});

test('snapshot exports stay consistent with the reporting host profile', () => {
  assert.ok(Number.isInteger(VRAM_CAP_MIB) && VRAM_CAP_MIB > 0 && VRAM_CAP_MIB <= 15872);
  assert.equal(VRAM_CAP_GIB, VRAM_CAP_MIB / 1024);
});
