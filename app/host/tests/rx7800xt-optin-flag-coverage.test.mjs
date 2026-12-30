/**
 * Coverage for the GUI's RX 7800 XT opt-in flag spec:
 * - every exposed env toggle is default-OFF and present in every preset (no preset drift)
 * - newly wired KFD opt-ins reach the launched engine environment only when opted in
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  OPTIN_FLAG_KEYS,
  OPTIN_FLAG_SPECS,
  OPTIN_PRESETS,
  loadOptinFlags,
  normalizeOptinFlagsWithDefaults,
  validateOptinFlags,
} from '../server/rx7800xt/optin-control.mjs';
import { linuxRocmEnv } from '../server/native-control-spawn.mjs';

const KFD_GUI_OPTINS = Object.freeze([
  'STRATA_KFD_DROP_GGUF_CACHE',
  'STRATA_KFD_STAGING_GAP_FILL',
  'STRATA_KFD_ROTG4_FP16_BUDGET',
]);
/** Design-origin KFD flags promoted from the nested audit list to the live GUI panel; all default-OFF opt-ins. */
const DESIGN_ORIGIN_KFD_OPTINS = Object.freeze([
  'STRATA_KFD_HETERO_CODEC_KV_ESTIMATE',
  'STRATA_KFD_COMPRESSED_ROLLBACK',
  'STRATA_KFD_PF128_HOT',
  'STRATA_KFD_PF384',
  'STRATA_KFD_SWA_CHECKPOINT',
  'STRATA_KFD_SYSTEM_PREFIX',
]);

test('every opt-in spec is default-OFF and covered by every preset', () => {
  assert.ok(OPTIN_FLAG_SPECS.length > 0);
  assert.equal(OPTIN_FLAG_KEYS.length, OPTIN_FLAG_SPECS.length);
  assert.equal(new Set(OPTIN_FLAG_KEYS).size, OPTIN_FLAG_KEYS.length, 'spec keys are unique');
  for (const spec of OPTIN_FLAG_SPECS) {
    assert.equal(spec.defaultValue, '0', `${spec.key} must default OFF`);
    assert.ok(typeof spec.description === 'string' && spec.description.trim(), `${spec.key} needs a GUI description`);
  }

  const defaults = normalizeOptinFlagsWithDefaults({});
  for (const key of OPTIN_FLAG_KEYS) {
    assert.equal(defaults[key], '0', `${key} must be OFF with no saved flags`);
  }

  for (const [name, preset] of Object.entries(OPTIN_PRESETS)) {
    assert.deepEqual(Object.keys(preset).sort(), [...OPTIN_FLAG_KEYS].sort(), `${name} preset covers every spec`);
    for (const key of OPTIN_FLAG_KEYS) {
      assert.ok(preset[key] === '0' || preset[key] === '1', `${name} preset has valid value for ${key}`);
    }
  }
  for (const key of OPTIN_FLAG_KEYS) {
    assert.equal(OPTIN_PRESETS.safe_default[key], '0', `${key} is OFF in safe_default`);
    assert.equal(OPTIN_PRESETS.max_experimental[key], '1', `${key} is ON in max_experimental`);
  }
  assert.equal(OPTIN_PRESETS.vram_saver.STRATA_Q8_INPLACE, '1');
  for (const key of OPTIN_FLAG_KEYS.filter(k => k !== 'STRATA_Q8_INPLACE')) {
    assert.equal(OPTIN_PRESETS.vram_saver[key], '0', `${key} is OFF in vram_saver`);
  }
});

test('new KFD opt-in toggles validate and flow into the engine environment only when enabled', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-optin-coverage-'));
  try {
    const storePath = join(dir, 'optin-flags.json');
    const prev = process.env.STRATA_RX7800XT_OPTIN_FILE;
    process.env.STRATA_RX7800XT_OPTIN_FILE = storePath;
    try {
      for (const key of KFD_GUI_OPTINS) {
        assert.ok(OPTIN_FLAG_KEYS.includes(key), `${key} exposed to GUI`);
        assert.equal(normalizeOptinFlagsWithDefaults({})[key], '0', `${key} default OFF`);
      }

      const offEnv = linuxRocmEnv({}, { backend: 'hip' });
      for (const key of KFD_GUI_OPTINS) {
        assert.equal(offEnv[key], undefined, `${key} not injected when OFF`);
        assert.deepEqual(validateOptinFlags({ [key]: '1' }), { [key]: '1' });
      }
      assert.throws(() => validateOptinFlags({ STRATA_KFD_UNKNOWN: '1' }), /Unknown RX 7800 XT opt-in flag/);

      writeFileSync(storePath, JSON.stringify({ STRATA_KFD_DROP_GGUF_CACHE: '1', STRATA_KFD_STAGING_GAP_FILL: '1', STRATA_KFD_ROTG4_FP16_BUDGET: '1' }));
      const saved = loadOptinFlags(storePath);
      for (const key of KFD_GUI_OPTINS) assert.equal(saved[key], '1', `${key} persisted in flag store`);

      const onEnv = linuxRocmEnv({}, { backend: 'hip' });
      for (const key of KFD_GUI_OPTINS) assert.equal(onEnv[key], '1', `${key} reaches engine env`);
    } finally {
      if (prev === undefined) delete process.env.STRATA_RX7800XT_OPTIN_FILE;
      else process.env.STRATA_RX7800XT_OPTIN_FILE = prev;
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('design-origin KFD flags are live GUI opt-ins, default-OFF, and reach the engine env only when enabled', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-optin-design-origin-'));
  try {
    const storePath = join(dir, 'optin-flags.json');
    const prev = process.env.STRATA_RX7800XT_OPTIN_FILE;
    process.env.STRATA_RX7800XT_OPTIN_FILE = storePath;
    try {
      for (const key of DESIGN_ORIGIN_KFD_OPTINS) {
        assert.ok(OPTIN_FLAG_KEYS.includes(key), `${key} exposed to the live GUI panel`);
        const spec = OPTIN_FLAG_SPECS.find(s => s.key === key);
        assert.equal(spec.defaultValue, '0', `${key} default OFF`);
        assert.ok(spec.description.includes('unmeasured'), `${key} states its measurement status`);
        assert.equal(normalizeOptinFlagsWithDefaults({})[key], '0', `${key} OFF with no saved flags`);
        assert.equal(OPTIN_PRESETS.safe_default[key], '0');
        assert.equal(OPTIN_PRESETS.vram_saver[key], '0');
        assert.equal(OPTIN_PRESETS.max_experimental[key], '1');
      }
      // Opt-outs of adopted optimizations must never be implicitly enabled by max_experimental.
      for (const optOut of ['STRATA_KFD_ROTG4_LEGACY', 'STRATA_KFD_NO_LM_SPLIT', 'STRATA_KFD_PREFILL_CANCEL']) {
        assert.equal(OPTIN_FLAG_KEYS.includes(optOut), false, `${optOut} stays out of the boolean opt-in panel`);
      }

      const offEnv = linuxRocmEnv({}, { backend: 'hip' });
      for (const key of DESIGN_ORIGIN_KFD_OPTINS) {
        assert.equal(offEnv[key], undefined, `${key} not injected when OFF`);
        assert.deepEqual(validateOptinFlags({ [key]: '1' }), { [key]: '1' });
      }

      writeFileSync(storePath, JSON.stringify(Object.fromEntries(DESIGN_ORIGIN_KFD_OPTINS.map(k => [k, '1']))));
      assert.equal(loadOptinFlags(storePath)[DESIGN_ORIGIN_KFD_OPTINS[0]], '1');
      const onEnv = linuxRocmEnv({}, { backend: 'hip' });
      for (const key of DESIGN_ORIGIN_KFD_OPTINS) assert.equal(onEnv[key], '1', `${key} reaches engine env`);
    } finally {
      if (prev === undefined) delete process.env.STRATA_RX7800XT_OPTIN_FILE;
      else process.env.STRATA_RX7800XT_OPTIN_FILE = prev;
    }
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
