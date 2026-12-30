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
  'STRATA_KFD_GGUF_FAST_SKIP',
  'STRATA_KFD_OVERLAP_TOKENIZER',
  'STRATA_KFD_DIRECT_VRAM_LOAD',
  'STRATA_KFD_STAGING_STREAM_COPY',
  'STRATA_KFD_FAST_SSE',
  'STRATA_KFD_GGUF_MMAP_PARSE',
  'STRATA_KFD_STREAM_REPACK',
  'STRATA_KFD_SSE_ASYNC',
  'STRATA_KFD_TOKENIZER_FLAT_HASH',
  'STRATA_KFD_SKIP_ZERO_ALLOC',
  'STRATA_KFD_STREAM_COPY_AVX512',
  'STRATA_KFD_PF384',
  'STRATA_KFD_PF128_HOT',
  'STRATA_KFD_HETERO_CODEC_KV_ESTIMATE',
  'STRATA_KFD_SWA_CHECKPOINT',
  'STRATA_KFD_FAST_UTF8',
  'STRATA_KFD_TOKENIZER_FAST_ENCODE',
  'STRATA_KFD_HTTP_TUNE',
  'STRATA_KFD_QUIET_LEND',
  'STRATA_KFD_SYSTEM_PREFIX',
  'STRATA_KFD_COMPRESSED_ROLLBACK',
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

      writeFileSync(storePath, JSON.stringify(Object.fromEntries(KFD_GUI_OPTINS.map(key => [key, '1']))));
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
