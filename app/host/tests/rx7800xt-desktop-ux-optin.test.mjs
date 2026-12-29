/**
 * Regression tests for RX 7800 XT Desktop App optimization UX features:
 * 1. The 5 RX 7800 XT opt-in speed switches in `native-settings.mjs`
 * 2. Opt-in Control API, presets, A/B winners gate, and reload hook in `rx7800xt/optin-control.mjs`
 * 3. Local model drag-and-drop classification in `native-drop.mjs`
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  SPEED_SWITCHES,
  speedSwitchApplies,
  speedSwitchIsSet,
  speedSwitchIsOn,
  speedSwitchRows,
  setSpeedSwitch,
  validateNativeSettings,
  publicNativeEnv,
  restoreNativeEnv,
} from '../server/native-settings.mjs';

import {
  OPTIN_FLAG_KEYS,
  OPTIN_FLAG_SPECS,
  OPTIN_PRESETS,
  saveOptinFlags,
  loadOptinFlags,
  normalizeOptinFlagsWithDefaults,
  evaluateAbWinners,
  createOptinAbRunner,
} from '../server/rx7800xt/optin-control.mjs';
import { createRx7800xtRouter } from '../server/rx7800xt/router.mjs';
import { linuxRocmEnv } from '../server/native-control-spawn.mjs';

import {
  isLocalModelPath,
  extractDroppedModelPaths,
  createNativeDrops,
} from '../server/native-drop.mjs';

const RX7800XT_SWITCH_ENV = Object.freeze({
  rx7800xt_q8_inplace: Object.freeze({ STRATA_Q8_INPLACE: '1' }),
  rx7800xt_mmvq_il: Object.freeze({ STRATA_HIP_MMVQ_IL: '1' }),
  rx7800xt_mmvq_il_rdna3: Object.freeze({ STRATA_HIP_MMVQ_IL_RDNA3: '1' }),
  rx7800xt_bf16_short_w32: Object.freeze({ STRATA_HIP_BF16_SHORT_W32: '1' }),
  rx7800xt_pcie_fast_link: Object.freeze({ STRATA_PCIE_FAST_LINK: '1' }),
});

const RX7800XT_SWITCH_IDS = Object.freeze(Object.keys(RX7800XT_SWITCH_ENV));

const RX7800XT = Object.freeze({ index: 0, name: 'AMD Radeon RX 7800 XT', vendor: 'amd', arch: 'gfx1101', vram_gb: 16 });
const RX7800XT_SUFFIX = Object.freeze({ index: 0, name: 'AMD Radeon RX 7800 XT', vendor: 'amd', arch: 'gfx1101:sramecc-:xnack-', vram_gb: 16 });
const RX7800XT_NAME_ONLY = Object.freeze({ index: 0, name: 'AMD Radeon RX 7800 XT', vendor: 'amd' });
const RADEON_9000 = Object.freeze({ index: 0, name: 'AMD Radeon AI PRO R9700', vendor: 'amd', arch: 'gfx1201', vram_gb: 32 });
const RX9070XT = Object.freeze({ index: 0, name: 'AMD Radeon RX 9070 XT', vendor: 'amd', arch: 'gfx1201', vram_gb: 16 });
const RX7900XTX = Object.freeze({ index: 0, name: 'AMD Radeon RX 7900 XTX', vendor: 'amd', arch: 'gfx1100', vram_gb: 24 });
const STRIX = Object.freeze({ index: 0, name: 'AMD Radeon 8060S', vendor: 'amd', arch: 'gfx1151', vram_gb: 96, uma: true });
const RTX4090 = Object.freeze({ index: 0, name: 'NVIDIA GeForce RTX 4090', vendor: 'nvidia', arch: '89', vram_gb: 24 });
const RTX3060 = Object.freeze({ index: 0, name: 'NVIDIA GeForce RTX 3060', vendor: 'nvidia', arch: '86', vram_gb: 12 });

function makeTempDir(t, prefix = 'strata-rx7800xt-ux-') {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

// ---------------------------------------------------------------------------
// 1. RX 7800 XT Speed Switches (native-settings.mjs)
// ---------------------------------------------------------------------------

test('RX 7800 XT speed switches: all 5 exist, default OFF, and apply ONLY on HIP + gfx1101 / RX 7800 XT', () => {
  const byId = new Map(SPEED_SWITCHES.map(sw => [sw.id, sw]));

  for (const id of RX7800XT_SWITCH_IDS) {
    const sw = byId.get(id);
    assert.ok(sw, `missing speed switch ${id}`);
    assert.equal(sw.default, 'off', `${id} must default to off`);
    assert.deepEqual(sw.env, RX7800XT_SWITCH_ENV[id], `${id} env mapping`);
    assert.equal(speedSwitchIsSet({}, id), false, `${id} unset by default`);
    assert.equal(speedSwitchIsOn({}, id), false, `${id} off by default`);
  }

  for (const gpu of [RX7800XT, RX7800XT_SUFFIX, RX7800XT_NAME_ONLY]) {
    const rows = speedSwitchRows({}, { backend: 'hip', gpus: [gpu] });
    const rowById = new Map(rows.map(r => [r.id, r]));
    for (const id of RX7800XT_SWITCH_IDS) {
      assert.equal(speedSwitchApplies(id, { backend: 'hip', gpus: [gpu] }), true, `${id} must apply on HIP with ${gpu.arch ?? gpu.name}`);
      assert.ok(rowById.has(id), `${id} missing from speedSwitchRows`);
      assert.equal(rowById.get(id).on, false, `${id} row must start off`);
    }
  }
});

test('RX 7800 XT speed switches: do NOT apply on CUDA, CPU, gfx1201 (Radeon 9000), or other GPUs/backends', () => {
  const disallowed = [
    ['CUDA + RTX 4090', { backend: 'cuda', gpus: [RTX4090] }],
    ['CUDA + RTX 3060', { backend: 'cuda', gpus: [RTX3060] }],
    ['CUDA + RX 7800 XT', { backend: 'cuda', gpus: [RX7800XT] }],
    ['CPU + no GPUs', { backend: 'cpu', gpus: [] }],
    ['CPU + RX 7800 XT', { backend: 'cpu', gpus: [RX7800XT] }],
    ['HIP + gfx1201 R9700', { backend: 'hip', gpus: [RADEON_9000] }],
    ['HIP + gfx1201 RX 9070 XT', { backend: 'hip', gpus: [RX9070XT] }],
    ['HIP + gfx1100 RX 7900 XTX', { backend: 'hip', gpus: [RX7900XTX] }],
    ['HIP + gfx1151 Strix Halo', { backend: 'hip', gpus: [STRIX] }],
    ['SYCL + RX 7800 XT', { backend: 'sycl', gpus: [RX7800XT] }],
    ['Metal + RX 7800 XT', { backend: 'metal', gpus: [RX7800XT] }],
    ['null backend + RX 7800 XT', { backend: null, gpus: [RX7800XT] }],
    ['DeepSeek config', { deepseek: true, backend: 'hip', gpus: [RX7800XT] }],
    ['hy4flash arch', { backend: 'hip', gpus: [RX7800XT], arch: 'hy4flash' }],
    ['inkling2_loop arch', { backend: 'hip', gpus: [RX7800XT], arch: 'inkling2_loop' }],
  ];

  for (const [label, ctx] of disallowed) {
    const rowIds = new Set(speedSwitchRows({}, ctx).map(r => r.id));
    for (const id of RX7800XT_SWITCH_IDS) {
      assert.equal(speedSwitchApplies(id, ctx), false, `${id} must not apply on ${label}`);
      assert.equal(rowIds.has(id), false, `${id} must not appear in speedSwitchRows on ${label}`);
    }
  }
});

test('RX 7800 XT speed switches: setSpeedSwitch true writes exact STRATA_*="1" and false removes it cleanly', () => {
  const baseEnv = { PATH: '/native/bin', STRATA_PREFILL: '2' };

  for (const id of RX7800XT_SWITCH_IDS) {
    const expectedEntry = RX7800XT_SWITCH_ENV[id];
    const envKey = Object.keys(expectedEntry)[0];

    // Turning OFF from default is a no-op
    assert.deepEqual(setSpeedSwitch(baseEnv, id, false), baseEnv, `${id} default off no-op`);

    // Turning ON writes exact STRATA_*="1"
    const enabled = setSpeedSwitch(baseEnv, id, true);
    assert.deepEqual(enabled, { ...baseEnv, ...expectedEntry }, `${id} enabled env`);
    assert.equal(enabled[envKey], '1', `${envKey} must equal "1"`);
    assert.equal(speedSwitchIsSet(enabled, id), true, `${id} isSet after enabling`);
    assert.equal(speedSwitchIsOn(enabled, id), true, `${id} isOn after enabling`);

    // Enabling one switch must not affect the other 4
    for (const otherId of RX7800XT_SWITCH_IDS) {
      if (otherId !== id) {
        assert.equal(speedSwitchIsSet(enabled, otherId), false, `${id} must not toggle ${otherId}`);
        assert.equal(speedSwitchIsOn(enabled, otherId), false, `${id} must not turn on ${otherId}`);
      }
    }

    // Turning OFF removes the key cleanly and restores baseEnv
    const disabled = setSpeedSwitch(enabled, id, false);
    assert.equal(Object.hasOwn(disabled, envKey), false, `${envKey} must be deleted when off`);
    assert.deepEqual(disabled, baseEnv, `${id} restored env`);
    assert.equal(JSON.stringify(disabled), JSON.stringify(baseEnv), `${id} byte-for-byte restore`);
    assert.equal(speedSwitchIsSet(disabled, id), false, `${id} unset after disabling`);
    assert.equal(speedSwitchIsOn(disabled, id), false, `${id} off after disabling`);
  }

  // All 5 flags pass native settings validation and public/restore round-trip
  const allOn = Object.assign({}, ...Object.values(RX7800XT_SWITCH_ENV));
  assert.deepEqual(validateNativeSettings({ env: allOn }), { env: allOn });
  const prev = { PATH: '/native/bin', HIP_VISIBLE_DEVICES: '0', ...allOn };
  assert.deepEqual(publicNativeEnv(prev), allOn);
  assert.deepEqual(restoreNativeEnv({}, prev), { PATH: '/native/bin', HIP_VISIBLE_DEVICES: '0' });
});

// ---------------------------------------------------------------------------
// 2. Opt-in Control API + Presets + A/B Winners Gate + Reload
// ---------------------------------------------------------------------------

test('OPTIN_PRESETS defines safe_default, vram_saver, and max_experimental with expected flag values', () => {
  assert.deepEqual(Object.keys(OPTIN_PRESETS).sort(), ['max_experimental', 'safe_default', 'vram_saver']);

  for (const key of OPTIN_FLAG_KEYS) {
    assert.equal(OPTIN_PRESETS.safe_default[key], '0', `safe_default.${key} must be '0'`);
    assert.equal(OPTIN_PRESETS.max_experimental[key], '1', `max_experimental.${key} must be '1'`);
  }

  assert.equal(OPTIN_PRESETS.vram_saver.STRATA_Q8_INPLACE, '1');
  assert.equal(OPTIN_PRESETS.vram_saver.STRATA_HIP_MMVQ_IL, '0');
  assert.equal(OPTIN_PRESETS.vram_saver.STRATA_HIP_MMVQ_IL_RDNA3, '0');
  assert.equal(OPTIN_PRESETS.vram_saver.STRATA_HIP_BF16_SHORT_W32, '0');
  assert.equal(OPTIN_PRESETS.vram_saver.STRATA_PCIE_FAST_LINK, '0');
});

test('saveOptinFlags / loadOptinFlags round-trip via temp file and reject unknown keys or invalid values', (t) => {
  const dir = makeTempDir(t, 'strata-optin-store-');
  const storePath = join(dir, 'rx7800xt-optin-flags.json');

  // Missing file returns empty object
  assert.deepEqual(loadOptinFlags(storePath), {});

  // Save valid flags and reload
  const sample = {
    STRATA_Q8_INPLACE: '1',
    STRATA_HIP_MMVQ_IL: '0',
    STRATA_HIP_MMVQ_IL_RDNA3: '1',
    STRATA_HIP_BF16_SHORT_W32: '0',
    STRATA_PCIE_FAST_LINK: '1',
  };
  const saved = saveOptinFlags(sample, storePath);
  assert.deepEqual(saved, sample);
  assert.deepEqual(loadOptinFlags(storePath), sample);

  // Overwrite with safe_default preset
  saveOptinFlags({ ...OPTIN_PRESETS.safe_default }, storePath);
  assert.deepEqual(loadOptinFlags(storePath), OPTIN_PRESETS.safe_default);

  // Reject unknown keys
  assert.throws(() => saveOptinFlags({ STRATA_UNKNOWN_FLAG: '1' }, storePath), /Unknown RX 7800 XT opt-in flag/);
  assert.throws(() => saveOptinFlags({ PATH: '/tmp' }, storePath), /Unknown RX 7800 XT opt-in flag/);

  // Reject invalid values
  for (const badValue of ['2', 'true', 'yes', '', true, false, 1, 0, null, undefined]) {
    assert.throws(
      () => saveOptinFlags({ STRATA_Q8_INPLACE: badValue }, storePath),
      /Invalid value for STRATA_Q8_INPLACE/,
      `should reject value ${String(badValue)}`,
    );
  }

  // Reject non-object inputs
  assert.throws(() => saveOptinFlags(null, storePath), /plain object/);
  assert.throws(() => saveOptinFlags(['STRATA_Q8_INPLACE'], storePath), /plain object/);
});

test('evaluateAbWinners promotes ONLY arms with bit_exact: true, zero_ssd: true, and gain_pct > 0', () => {
  const report = {
    mode: 'execute',
    arms: [
      {
        name: 'baseline',
        is_baseline: true,
        env_overrides: {},
        bit_exact: true,
        zero_ssd: true,
        gain_pct: 0,
        verdict: 'BASELINE',
      },
      {
        name: 'arm_q8_inplace_winner',
        env_overrides: { STRATA_Q8_INPLACE: '1' },
        bit_exact: true,
        zero_ssd: true,
        gain_pct: 3.4,
        verdict: 'PROMOTE',
      },
      {
        name: 'arm_mmvq_il_bit_exact_fail',
        env_overrides: { STRATA_HIP_MMVQ_IL: '1' },
        bit_exact: false,
        zero_ssd: true,
        gain_pct: 5.2,
      },
      {
        name: 'arm_rdna3_zero_ssd_fail',
        env_overrides: { STRATA_HIP_MMVQ_IL_RDNA3: '1' },
        bit_exact: true,
        zero_ssd: false,
        gain_pct: 4.1,
      },
      {
        name: 'arm_bf16_zero_gain',
        env_overrides: { STRATA_HIP_BF16_SHORT_W32: '1' },
        bit_exact: true,
        zero_ssd: true,
        gain_pct: 0,
      },
      {
        name: 'arm_pcie_negative_gain',
        env_overrides: { STRATA_PCIE_FAST_LINK: '1' },
        bit_exact: true,
        zero_ssd: true,
        gain_pct: -1.8,
      },
    ],
  };

  const result = evaluateAbWinners(report);

  assert.deepEqual(result.winners, { STRATA_Q8_INPLACE: '1' });
  assert.deepEqual(result.summary.promotedArms, ['arm_q8_inplace_winner']);
  assert.equal(result.summary.winnerCount, 1);
  assert.equal(result.summary.evaluatedArms, 5);

  const rejectedByName = new Map(result.rejected.map(r => [r.name, r]));
  assert.ok(rejectedByName.has('arm_mmvq_il_bit_exact_fail'));
  assert.ok(rejectedByName.get('arm_mmvq_il_bit_exact_fail').reasons.includes('bit_exact_failed'));

  assert.ok(rejectedByName.has('arm_rdna3_zero_ssd_fail'));
  assert.ok(rejectedByName.get('arm_rdna3_zero_ssd_fail').reasons.includes('zero_ssd_failed'));

  assert.ok(rejectedByName.has('arm_bf16_zero_gain'));
  assert.ok(rejectedByName.get('arm_bf16_zero_gain').reasons.includes('non_positive_gain'));

  assert.ok(rejectedByName.has('arm_pcie_negative_gain'));
  assert.ok(rejectedByName.get('arm_pcie_negative_gain').reasons.includes('non_positive_gain'));

  // Dry-run report yields zero winners
  const dry = evaluateAbWinners({ mode: 'dry_run', arms: [{ name: 'arm_1' }] });
  assert.deepEqual(dry.winners, {});
  assert.equal(dry.summary.mode, 'dry_run');
  assert.equal(dry.summary.winnerCount, 0);
});

test('createOptinAbRunner applies only A/B winners to temp store and triggers reload hook', async (t) => {
  const dir = makeTempDir(t, 'strata-optin-runner-');
  const storePath = join(dir, 'optin-flags.json');
  const repoRoot = fileURLToPath(new URL('../../..', import.meta.url));
  const reloadCalls = [];

  const mockReport = {
    mode: 'execute',
    arms: [
      { name: 'baseline', is_baseline: true, env_overrides: {}, bit_exact: true, zero_ssd: true, gain_pct: 0 },
      { name: 'win_mmvq', env_overrides: { STRATA_HIP_MMVQ_IL: '1' }, bit_exact: true, zero_ssd: true, gain_pct: 2.7 },
      { name: 'lose_ssd', env_overrides: { STRATA_PCIE_FAST_LINK: '1' }, bit_exact: true, zero_ssd: false, gain_pct: 4.0 },
    ],
  };

  const spawnFn = (_cmd, args) => {
    const child = new EventEmitter();
    child.stdout = new EventEmitter();
    child.stderr = new EventEmitter();
    const outIdx = args.indexOf('--out-json');
    const outJsonPath = outIdx >= 0 ? args[outIdx + 1] : null;
    queueMicrotask(() => {
      if (outJsonPath) writeFileSync(outJsonPath, JSON.stringify(mockReport), 'utf8');
      child.emit('close', 0);
    });
    return child;
  };

  const runner = createOptinAbRunner({
    repoRoot,
    storePath,
    spawnFn,
    onReload: async (payload) => {
      reloadCalls.push(payload);
      return { reloaded: true, reloadNote: 'Reloaded active model with promoted flags.' };
    },
  });

  const started = runner.start({ model: '/models/qwen.gguf', runs: 1, dryRun: false });
  assert.equal(started.ok, true);
  const doneState = await started.done;
  assert.equal(doneState.status, 'completed');
  assert.deepEqual(doneState.winners, { STRATA_HIP_MMVQ_IL: '1' });

  const applied = await runner.applyWinners({ reload: true });
  assert.equal(applied.ok, true);
  assert.equal(applied.appliedCount, 1);
  assert.equal(applied.reloaded, true);
  assert.deepEqual(loadOptinFlags(storePath), { STRATA_HIP_MMVQ_IL: '1' });
  assert.equal(reloadCalls.length, 1);
  assert.equal(reloadCalls[0].reason, 'optin_ab_apply_winners');
  assert.equal(reloadCalls[0].flags.STRATA_HIP_MMVQ_IL, '1');
  assert.equal(reloadCalls[0].flags.STRATA_PCIE_FAST_LINK, '0');
});

// ---------------------------------------------------------------------------
// 3. Local Model Drag-and-Drop Classification (native-drop.mjs)
// ---------------------------------------------------------------------------

test('isLocalModelPath recognizes .gguf, .strata, .mix (case-insensitive) and rejects non-model files', () => {
  for (const valid of [
    '/models/qwen3.8-flash-next.gguf',
    '/models/QWEN3.8.GGUF',
    '/models/custom-pack.strata',
    '/models/CustomPack.StRaTa',
    '/models/ensemble.mix',
    '/models/ENSEMBLE.MIX',
    'K:\\Models\\qwen.gguf',
    'K:\\Models\\pack.STRATA',
    'K:\\Models\\weights.Mix',
  ]) {
    assert.equal(isLocalModelPath(valid), true, `expected true for ${valid}`);
  }

  for (const invalid of [
    '/tmp/screenshot.png',
    '/tmp/PHOTO.PNG',
    '/tmp/notes.txt',
    '/tmp/paper.pdf',
    '/tmp/paper.PDF',
    '/tmp/config.json',
    '/tmp/model.gguf.bak',
    '/tmp/README',
    'relative/local-model.gguf',
    '/models/bad\0null.gguf',
    '',
    null,
    undefined,
  ]) {
    assert.equal(isLocalModelPath(invalid), false, `expected false for ${String(invalid)}`);
  }
});

test('extractDroppedModelPaths and classify extract model paths without reading bytes', async () => {
  // Non-existent multi-GiB model paths prove zero filesystem reads occur during extraction
  const ggufPath = '/nonexistent/models/qwen-40gb.gguf';
  const strataPath = '/nonexistent/models/pack.STRATA';
  const mixPath = '/nonexistent/models/blend.Mix';
  const pngPath = '/nonexistent/img/photo.png';
  const txtPath = '/nonexistent/docs/notes.txt';
  const pdfPath = '/nonexistent/docs/spec.pdf';

  const input = [
    ggufPath,
    pngPath,
    strataPath,
    ggufPath, // duplicate should be deduplicated
    txtPath,
    'relative/ignored.gguf',
    '/bad/nul\0byte.gguf',
    42,
    null,
    mixPath,
    pdfPath,
  ];

  const extracted = extractDroppedModelPaths(input);
  assert.deepEqual(extracted, [
    { path: ggufPath, name: 'qwen-40gb.gguf', ext: '.gguf' },
    { path: strataPath, name: 'pack.STRATA', ext: '.strata' },
    { path: mixPath, name: 'blend.Mix', ext: '.mix' },
  ]);

  // Verify createNativeDrops().classify separates models from attachments without calling read() or info()
  let ioCalls = 0;
  const drops = createNativeDrops({
    read: async () => { ioCalls += 1; throw new Error('must not read model bytes'); },
    info: async () => { ioCalls += 1; throw new Error('must not stat model files'); },
  });
  const classified = drops.classify([ggufPath, pngPath, strataPath, txtPath, pdfPath]);
  assert.equal(ioCalls, 0, 'classify must not perform file I/O');
  assert.deepEqual(classified.modelPaths, [
    { path: ggufPath, name: 'qwen-40gb.gguf', ext: '.gguf' },
    { path: strataPath, name: 'pack.STRATA', ext: '.strata' },
  ]);
  assert.deepEqual(classified.attachmentPaths, [pngPath, txtPath, pdfPath]);
});

const winner = (name, flag, delta, extra = {}) => ({
  arm:{name, env_overrides:{[flag]:'1'}}, verdict:'PROMOTE', gate_failures:[],
  bit_exact_ok:true, zero_ssd_ok:true, all_runs_ok:true, runs_completed:3,
  decode_tok_s_delta_pct:delta, ...extra,
});
const measured = (...arms) => ({
  mode:'execute', config:{runs:3}, summary:{all_gates_passed:true, arms:[
    winner('baseline','STRATA_Q8_INPLACE',0,{arm:{name:'baseline',is_baseline:true}, verdict:'BASELINE'}), ...arms,
  ]},
});

test('A/B selection respects the measured verdict and requires actual evidence, not a PASS label', () => {
  const arm = winner('mmvq','STRATA_HIP_MMVQ_IL',2);
  for (const changes of [
    {verdict:'HOLD'}, {verdict:'unknown'}, {verdict:undefined}, {status:'CANCELLED'}, {all_runs_ok:false},
    {runs_completed:2}, {decode_tok_s_delta_pct:true}, {decode_tok_s_delta_pct:[3]},
    {bit_exact_ok:undefined,zero_ssd_ok:undefined,status:'PASS'},
    {gate_failures:'malformed'}, {bit_exact:false}, {zero_ssd:false},
    {pswpin_delta_total:1}, {pswpout_delta_total:1}, {arm:{...arm.arm,wave32_kernels_build:true}},
  ]) {
    const r = evaluateAbWinners(measured({...arm,...changes}));
    assert.deepEqual(r.winners, {}, JSON.stringify(changes));
  }
  const failed = measured(arm);
  failed.summary.all_gates_passed = false;
  assert.deepEqual(evaluateAbWinners(failed).winners, {});
  const noBase = measured(arm);
  noBase.summary.arms.shift();
  assert.deepEqual(evaluateAbWinners(noBase).winners, {});
  assert.deepEqual(evaluateAbWinners({...measured(arm),mode:'preview'}).winners, {});
});

test('A/B selection never creates an unmeasured union of separately winning flags', () => {
  const mmvq = winner('mmvq','STRATA_HIP_MMVQ_IL',3);
  const pcie = winner('pcie','STRATA_PCIE_FAST_LINK',2);
  const both = winner('both','STRATA_PCIE_FAST_LINK',0.2,{verdict:'HOLD'});
  both.arm.env_overrides.STRATA_HIP_MMVQ_IL = '1';
  for (const arms of [[mmvq,pcie,both],[pcie,both,mmvq]]) {
    const result = evaluateAbWinners(measured(...arms));
    assert.deepEqual(result.winners,{STRATA_HIP_MMVQ_IL:'1'});
    assert.deepEqual(result.summary.promotedArms,['mmvq']);
  }
  const combined = evaluateAbWinners(measured(mmvq, pcie, {...both,verdict:'PROMOTE',decode_tok_s_delta_pct:4}));
  assert.deepEqual(combined.winners,both.arm.env_overrides);
  assert.deepEqual(combined.summary.promotedArms,['both']);
});

test('A/B runner never saves or reloads after failure, dry run, no gain, or untested preset conflict', async t => {
  const dir = makeTempDir(t,'strata-gate-');
  const storePath = join(dir,'flags.json');
  const repoRoot = fileURLToPath(new URL('../../..', import.meta.url));
  const report = measured(winner('mmvq','STRATA_HIP_MMVQ_IL',2));
  let reloads = 0;
  for (const [code, dryRun, data, initial] of [
    [1,false,report,{}],
    [0,true,{mode:'dry_run',arms:[]},{}],
    [0,false,measured(),{}],
    [0,false,report,{STRATA_PCIE_FAST_LINK:'1'}],
  ]) {
    saveOptinFlags(initial,storePath);
    const spawnFn = (_cmd,args) => {
      const child = new EventEmitter();
      queueMicrotask(() => {
        writeFileSync(args[args.indexOf('--out-json')+1],JSON.stringify(data));
        child.emit('close',code);
      });
      return child;
    };
    const runner = createOptinAbRunner({repoRoot,storePath,spawnFn,onReload:()=>{reloads++;}});
    const result = await runner.start({model:'/models/q.gguf',dryRun}).done;
    if (code !== 0) {
      assert.equal(result.status,'error');
      assert.deepEqual(result.winners,{});
    }
    assert.equal((await runner.applyWinners({reload:true})).ok,false);
    assert.deepEqual(loadOptinFlags(storePath),initial);
    assert.equal(reloads,0);
  }
});

test('a pending reload cannot race a second benchmark or a second apply', async t => {
  const storePath = join(makeTempDir(t,'strata-gate-reload-'),'flags.json');
  const repoRoot = fileURLToPath(new URL('../../..', import.meta.url));
  let release;
  const reload = new Promise(resolve => { release = resolve; });
  const runner = createOptinAbRunner({repoRoot,storePath,onReload:()=>reload,spawnFn:(_cmd,args) => {
    const child = new EventEmitter();
    queueMicrotask(() => {
      const report = measured(winner('mmvq','STRATA_HIP_MMVQ_IL',2));
      writeFileSync(args[args.indexOf('--out-json')+1],JSON.stringify(report));
      child.emit('close',0);
    });
    return child;
  }});
  await runner.start({model:'/models/a.mix'}).done;
  const applying = runner.applyWinners({reload:true});
  assert.equal(runner.start({model:'/models/b.mix'}).error,'applying_winners');
  assert.equal((await runner.applyWinners({reload:true})).error,'applying_winners');
  release({reloaded:true});
  assert.equal((await applying).ok,true);
  assert.equal((await runner.start({model:'/models/b.mix'}).done).status,'completed');
});

function createMockRes() {
  let statusCode = 200;
  let body = '';
  return {
    headersSent: false,
    writableEnded: false,
    destroyed: false,
    writeHead(code) { statusCode = code; this.headersSent = true; },
    end(chunk = '') { body += String(chunk); this.writableEnded = true; },
    get statusCode() { return statusCode; },
    json() { return JSON.parse(body); },
  };
}

test('createRx7800xtRouter reuses Linux telemetry reader, coalesces concurrent probes, and honors short TTL cache', async () => {
  let readerCreations = 0;
  let snapshotCalls = 0;
  let releaseFirst;
  const firstGate = new Promise(resolve => { releaseFirst = resolve; });

  const handler = createRx7800xtRouter({
    platform: 'linux',
    telemetryCacheTtlMs: 250,
    linuxTelemetryLoader: async () => ({
      createLinuxRocmTelemetryReader() {
        readerCreations += 1;
        return {
          async readSnapshot() {
            snapshotCalls += 1;
            if (snapshotCalls === 1) await firstGate;
            return {
              source: 'sysfs',
              vramCapMiB: 15872,
              gpu: {
                powerW: 112,
                tMemC: 68,
                junctionTempC: 64,
                edgeTempC: 52,
                vramUsedMiB: 8192,
                gpuBusyPercent: 45,
                sclkMhz: 2100,
              },
            };
          },
        };
      },
    }),
  });

  const makeReq = path => ({
    method: 'GET',
    url: path,
    headers: { host: '127.0.0.1:8080' },
    socket: { remoteAddress: '127.0.0.1' },
  });

  const resA = createMockRes();
  const resB = createMockRes();
  const pA = handler(makeReq('/api/rx7800xt/telemetry'), resA);
  const pB = handler(makeReq('/api/rx7800xt/ultra/telemetry'), resB);
  releaseFirst();
  await Promise.all([pA, pB]);

  assert.equal(resA.statusCode, 200);
  assert.equal(resB.statusCode, 200);
  assert.equal(readerCreations, 1, 'must instantiate createLinuxRocmTelemetryReader only once to preserve SMI cooldowns');
  assert.equal(snapshotCalls, 1, 'concurrent /telemetry and /ultra/telemetry calls must coalesce into one probe');

  // Immediate follow-up within TTL reuses cached snapshot without re-probing sysfs/SMI.
  const resC = createMockRes();
  await handler(makeReq('/api/rx7800xt/telemetry'), resC);
  assert.equal(resC.statusCode, 200);
  assert.equal(resC.json().vram_global_used_mib, 8192);
  assert.equal(snapshotCalls, 1, 'follow-up call within telemetryCacheTtlMs must hit cache');
});

test('createRx7800xtRouter falls back to readLinuxRocmTelemetry when loader stub omits createLinuxRocmTelemetryReader', async () => {
  let fallbackCalls = 0;
  const handler = createRx7800xtRouter({
    platform: 'linux',
    telemetryCacheTtlMs: 0,
    linuxTelemetryLoader: async () => ({
      async readLinuxRocmTelemetry() {
        fallbackCalls += 1;
        return {
          source: 'sysfs',
          vramCapMiB: 15872,
          gpu: { powerW: 90, tMemC: 60, vramUsedMiB: 4096 },
        };
      },
    }),
  });

  const res = createMockRes();
  await handler({
    method: 'GET',
    url: '/api/rx7800xt/telemetry',
    headers: { host: '127.0.0.1:8080' },
    socket: { remoteAddress: '127.0.0.1' },
  }, res);
  assert.equal(res.statusCode, 200);
  assert.equal(fallbackCalls, 1);
  assert.equal(res.json().vram_global_used_mib, 4096);
});

test('Rx7800XtHeaderPill sameHealth ignores updatedAt and Rx7800XtDrawer pauses A/B polling when document is hidden', () => {
  const pillSrc = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtHeaderPill.tsx', import.meta.url), 'utf8');
  const sameHealthMatch = pillSrc.match(/function sameHealth\([\s\S]*?\n\}/);
  assert.ok(sameHealthMatch, 'sameHealth function must exist in Rx7800XtHeaderPill.tsx');
  assert.equal(
    sameHealthMatch[0].includes('updatedAt'),
    false,
    'sameHealth must not compare updatedAt (which changes on every /health poll and defeats render deduplication)',
  );

  const drawerSrc = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtDrawer.tsx', import.meta.url), 'utf8');
  assert.ok(
    drawerSrc.includes("document.visibilityState === 'hidden'") && drawerSrc.includes("'visibilitychange'"),
    'Rx7800XtDrawer A/B status poller must pause when document.visibilityState is hidden',
  );
});

test('R44/R47 opt-in flags are wired default-OFF and round-trip cleanly through saveOptinFlags/loadOptinFlags', (t) => {
  const r47Keys = [
    'STRATA_SUFFIX_PREFILL_OVERLAP',
    'STRATA_QSA_VERIFY_FUSED',
    'STRATA_SPEC_SAMPLING_COUPLING',
    'STRATA_TURBOQUANT_KV',
  ];

  const defaults = normalizeOptinFlagsWithDefaults({});
  for (const key of r47Keys) {
    assert.ok(OPTIN_FLAG_KEYS.includes(key), `${key} must be registered in OPTIN_FLAG_KEYS`);
    assert.equal(defaults[key], '0', `${key} must normalize to '0' by default`);
    assert.equal(OPTIN_PRESETS.safe_default[key], '0', `safe_default.${key} must be '0'`);
    assert.equal(OPTIN_PRESETS.vram_saver[key], '0', `vram_saver.${key} must be '0'`);
    assert.equal(OPTIN_PRESETS.max_experimental[key], '1', `max_experimental.${key} must be '1'`);
  }

  const dir = makeTempDir(t, 'strata-r47-optin-');
  const storePath = join(dir, 'r47-optin-flags.json');

  const enabled = {
    STRATA_SUFFIX_PREFILL_OVERLAP: '1',
    STRATA_QSA_VERIFY_FUSED: '1',
    STRATA_SPEC_SAMPLING_COUPLING: '0',
    STRATA_TURBOQUANT_KV: '1',
  };
  assert.deepEqual(saveOptinFlags(enabled, storePath), enabled);
  assert.deepEqual(loadOptinFlags(storePath), enabled);

  const normalized = normalizeOptinFlagsWithDefaults(loadOptinFlags(storePath));
  assert.equal(normalized.STRATA_SUFFIX_PREFILL_OVERLAP, '1');
  assert.equal(normalized.STRATA_QSA_VERIFY_FUSED, '1');
  assert.equal(normalized.STRATA_SPEC_SAMPLING_COUPLING, '0');
  assert.equal(normalized.STRATA_TURBOQUANT_KV, '1');
  assert.equal(normalized.STRATA_Q8_INPLACE, '0');

  for (const key of r47Keys) {
    assert.throws(
      () => saveOptinFlags({ [key]: 'true' }, storePath),
      new RegExp(`Invalid value for ${key}`),
      `must reject non-0/1 value for ${key}`,
    );
  }

  // Paired A/B evaluation accepts full 9-key env_overrides from bench_rx7800xt_upstream_optin_ab.py
  const fullEnv = Object.fromEntries(OPTIN_FLAG_KEYS.map(k => [k, '0']));
  const r47Report = measured(
    winner('qsa_verify_fused', 'STRATA_QSA_VERIFY_FUSED', 3.1, {
      arm: { name: 'qsa_verify_fused', env_overrides: { ...fullEnv, STRATA_QSA_VERIFY_FUSED: '1' } },
    }),
  );
  const evalRes = evaluateAbWinners(r47Report);
  assert.deepEqual(evalRes.winners, { STRATA_QSA_VERIFY_FUSED: '1' });
  assert.deepEqual(evalRes.summary.promotedArms, ['qsa_verify_fused']);
});

test('KFD default-OFF optimizations are registered as GUI opt-in flags and wired to the child env', async (t) => {
  const kfdKeys = [
    'STRATA_KFD_GGUF_PREFETCH',
    'STRATA_KFD_SKIP_STEP_GL2_FLUSH',
    'STRATA_KFD_VA_REUSE',
  ];
  const specsByKey = new Map(OPTIN_FLAG_SPECS.map(spec => [spec.key, spec]));
  const defaults = normalizeOptinFlagsWithDefaults({});

  for (const key of kfdKeys) {
    assert.ok(OPTIN_FLAG_KEYS.includes(key), `${key} must be registered in OPTIN_FLAG_KEYS`);
    assert.equal(specsByKey.get(key)?.defaultValue, '0', `${key} spec must default OFF`);
    assert.equal(defaults[key], '0', `${key} must normalize to '0' by default`);
    assert.equal(OPTIN_PRESETS.safe_default[key], '0', `safe_default.${key} must be '0'`);
    assert.equal(OPTIN_PRESETS.vram_saver[key], '0', `vram_saver.${key} must be '0'`);
    assert.equal(OPTIN_PRESETS.max_experimental[key], '1', `max_experimental.${key} must be '1'`);
    assert.throws(() => saveOptinFlags({ [key]: 'true' }, join(makeTempDir(t, 'strata-kfd-optin-'), 'flags.json')),
      new RegExp(`Invalid value for ${key}`));
  }

  const dir = makeTempDir(t, 'strata-kfd-optin-');
  const storePath = join(dir, 'kfd-optin-flags.json');
  const enabled = Object.fromEntries(kfdKeys.map(key => [key, '1']));
  assert.deepEqual(saveOptinFlags(enabled, storePath), enabled);
  assert.deepEqual(loadOptinFlags(storePath), enabled);

  const baseEnv = {
    PATH: process.env.PATH ?? '',
    STRATA_RX7800XT_OPTIN_FILE: storePath,
  };
  const childEnv = linuxRocmEnv(baseEnv);
  if (process.platform === 'linux') {
    for (const key of kfdKeys) assert.equal(childEnv[key], '1', `${key} must reach the child env`);
    assert.equal(linuxRocmEnv({ ...baseEnv, STRATA_KFD_VA_REUSE: '0' }).STRATA_KFD_VA_REUSE, '0',
      'an explicit parent env value wins over the saved GUI toggle');
  }

  const handler = createRx7800xtRouter({ platform: 'linux', env: baseEnv, optinStorePath: storePath });
  const res = createMockRes();
  await handler({ method: 'GET', url: '/api/rx7800xt/optin-flags', headers: {}, socket: { remoteAddress: '127.0.0.1' } }, res);
  assert.equal(res.statusCode, 200);
  const body = res.json();
  assert.ok(Array.isArray(body.specs) && kfdKeys.every(key => body.specs.some(s => s.key === key)));
  assert.ok(body.presets?.safe_default && kfdKeys.every(key => body.presets.safe_default[key] === '0'));
  assert.ok(body.effectiveEnv && kfdKeys.every(key => body.effectiveEnv[key] === '1'));

  const drawer = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtDrawer.tsx', import.meta.url), 'utf8');
  assert.match(drawer, /OPTIN_DESC_KEYS/, 'drawer must keep localized descriptions for known flags');
  assert.match(drawer, /parsed\?\.specs/, 'drawer must render opt-in toggles from the server specs');
  assert.doesNotMatch(drawer, /const OPTIN_FLAGS:|const OPTIN_PRESETS:|type OptinFlagKey/,
    'drawer must not duplicate the server flag/preset registry');
});
