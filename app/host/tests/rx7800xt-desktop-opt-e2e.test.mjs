/**
 * Hardware-free end-to-end regression suite for:
 * (1) Unrestricted local model loading (.gguf with arbitrary arch / unknown GGML tensor types, .strata, .mix)
 * (2) RX 7800 XT (gfx1101, Ubuntu 24.04.5 LTS, ROCm 10.2, headless 15872 MiB)
 *     prefill & decode optimization propagation from Desktop App Host -> strata_control -> serve/server.py.
 */
import test from 'node:test';
import { spawn } from 'node:child_process';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

import { linuxRocmEnv, spawnProgramProcess } from '../server/native-control-spawn.mjs';
import { checkRunConfig } from '../server/run-config-check.mjs';
import { speedSwitchApplies, speedSwitchRows } from '../server/native-settings.mjs';
import { inspectLocalModel, STRATA_MIN_BYTES } from '../server/local-models.mjs';
import { readGGUF } from '../server/gguf.mjs';

const IS_LINUX = process.platform === 'linux';

const RX7800XT_GPU = Object.freeze({
  name: 'AMD Radeon RX 7800 XT',
  vendor: 'amd',
  arch: 'gfx1101',
  vram_gb: 16,
});

const RX7800XT_HARDWARE = Object.freeze({
  gpus: [RX7800XT_GPU],
});

const EXPECTED_LINUX_ROCM_DEFAULTS = Object.freeze({
  STRATA_HIPBLASLT_TABLE: 'on',
  STRATA_HIP_SAFE_CAP_MIB: '15872',
  STRATA_VRAM_CAP_MIB: '15872',
  STRATA_HIP_GRAPH: '1',
  STRATA_HC_Q8: '0',
  STRATA_KV_FP8: '0',
  STRATA_HIP_VMM: '0',
  HIP_FORCE_DEV_KERNARG: '1',
  HSA_NO_SCRATCH_RECLAIM: '1',
  // Wave X / AA prefill & decode flags
  STRATA_QSA_PATTN_W32: '1',
  STRATA_RDNA3_WMMA_SWIZZLE: '1',
  STRATA_Q4_PF_I8: '1',
  STRATA_ATTN_RDNA3_DPP: '0',
});

function makeTempDir(t) {
  const root = mkdtempSync(join(tmpdir(), 'strata-rx7800xt-e2e-'));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  return root;
}

const u32 = n => {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n);
  return b;
};

const u64 = n => {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n));
  return b;
};

const ggufStr = s => Buffer.concat([u64(Buffer.byteLength(s)), Buffer.from(s, 'utf8')]);

/**
 * Write a structurally valid synthetic GGUF v3 file with configurable architecture,
 * GGML tensor type ID, and metadata entries. Never contains real model weights.
 */
function writeSyntheticGGUF(
  file,
  {
    arch = 'custom_moe',
    name = 'Synthetic Custom MoE',
    context = 32768,
    layers = 32,
    embedding = 2048,
    heads = 16,
    kvHeads = 4,
    experts = 64,
    fileType = 15,
    tensorName = 'blk.0.attn_q.weight',
    tensorType = 0, // 0 = F32; pass 99 for unknown GGML tensor type
    tensorElements = 32,
    payloadBytes = 4096,
    version = 3,
    extraEntries = [],
  } = {},
) {
  const entries = [
    ['general.architecture', 8, arch],
    ['general.name', 8, name],
    ['general.type', 8, 'model'],
    ['general.file_type', 4, fileType],
    [`${arch}.context_length`, 4, context],
    [`${arch}.block_count`, 4, layers],
    [`${arch}.embedding_length`, 4, embedding],
    [`${arch}.attention.head_count`, 4, heads],
    [`${arch}.attention.head_count_kv`, 4, kvHeads],
    [`${arch}.expert_count`, 4, experts],
    ['tokenizer.ggml.model', 8, 'gpt2'],
    ['tokenizer.ggml.tokens', 9, ['<bos>', 'hello']],
    ['tokenizer.chat_template', 8, '{% for m in messages %}{{ m.content }}{% endfor %}'],
    ...extraEntries,
  ];

  const encodeValue = (type, value) => {
    if (type === 8) return ggufStr(value);
    if (type === 9) return Buffer.concat([u32(8), u64(value.length), ...value.map(ggufStr)]);
    return u32(value);
  };

  const tensorInfo = Buffer.concat([
    ggufStr(tensorName),
    u32(1), // 1D
    u64(tensorElements),
    u32(tensorType),
    u64(0), // offset 0 (aligned to 32)
  ]);

  const header = Buffer.concat([
    Buffer.from('GGUF', 'ascii'),
    u32(version),
    u64(1), // tensorCount
    u64(entries.length),
    ...entries.map(([k, t, v]) => Buffer.concat([ggufStr(k), u32(t), encodeValue(t, v)])),
    tensorInfo,
  ]);

  const pad = (32 - (header.length % 32)) % 32;
  const bytes = Buffer.concat([header, Buffer.alloc(pad), Buffer.alloc(payloadBytes)]);
  writeFileSync(file, bytes);
  return bytes;
}

// ---------------------------------------------------------------------------
// 1. linuxRocmEnv() — RX 7800 XT Linux ROCm env sanitization & auto-opt flags
// ---------------------------------------------------------------------------

test('linuxRocmEnv strips toxic ROCm vars and injects RX 7800 XT prefill/decode defaults on Linux', { skip: !IS_LINUX }, () => {
  const input = {
    PATH: '/usr/bin',
    GPU_MAX_HW_QUEUES: '8',
    HSA_OVERRIDE_GFX_VERSION: '11.0.0',
  };
  const snapshotBefore = { ...input };

  const out = linuxRocmEnv(input, { backend: 'hip' });

  // Must not mutate caller object
  assert.deepEqual(input, snapshotBefore, 'linuxRocmEnv must not mutate input baseEnv');

  // Toxic variables stripped
  assert.equal(Object.hasOwn(out, 'GPU_MAX_HW_QUEUES'), false, 'GPU_MAX_HW_QUEUES must be stripped');
  assert.equal(out.GPU_MAX_HW_QUEUES, undefined);
  assert.equal(Object.hasOwn(out, 'HSA_OVERRIDE_GFX_VERSION'), false, 'HSA_OVERRIDE_GFX_VERSION must be stripped');
  assert.equal(out.HSA_OVERRIDE_GFX_VERSION, undefined);

  // Required RX 7800 XT + Wave X/AA flags injected
  for (const [key, expected] of Object.entries(EXPECTED_LINUX_ROCM_DEFAULTS)) {
    assert.equal(out[key], expected, `Expected ${key}=${expected}, got ${JSON.stringify(out[key])}`);
  }
});

test('linuxRocmEnv respects explicit user overrides without clobbering them', { skip: !IS_LINUX }, () => {
  const input = {
    PATH: '/usr/bin',
    GPU_MAX_HW_QUEUES: '4',
    HSA_OVERRIDE_GFX_VERSION: '11.0.1',
    STRATA_HIP_GRAPH: '0',
    STRATA_HIP_SAFE_CAP_MIB: '15360',
    STRATA_HIPBLASLT_TABLE: 'off',
    STRATA_Q4_PF_I8: '0',
    STRATA_RDNA3_WMMA_SWIZZLE: '0',
    STRATA_QSA_PATTN_W32: '0',
    STRATA_ATTN_RDNA3_DPP: '1',
    STRATA_HC_Q8: '0',
    STRATA_KV_FP8: '0',
  };

  const out = linuxRocmEnv(input, { backend: 'hip' });

  // Toxic vars are still stripped
  assert.equal(out.GPU_MAX_HW_QUEUES, undefined);
  assert.equal(out.HSA_OVERRIDE_GFX_VERSION, undefined);

  // Explicit user overrides must win
  assert.equal(out.STRATA_HIP_GRAPH, '0');
  assert.equal(out.STRATA_HIP_SAFE_CAP_MIB, '15360');
  assert.equal(out.STRATA_HIPBLASLT_TABLE, 'off');
  assert.equal(out.STRATA_Q4_PF_I8, '0');
  assert.equal(out.STRATA_RDNA3_WMMA_SWIZZLE, '0');
  assert.equal(out.STRATA_QSA_PATTN_W32, '0');
  assert.equal(out.STRATA_ATTN_RDNA3_DPP, '1');

  // Unspecified defaults are still filled in
  assert.equal(out.STRATA_HIP_VMM, '0');
  assert.equal(out.HIP_FORCE_DEV_KERNARG, '1');
  assert.equal(out.HSA_NO_SCRATCH_RECLAIM, '1');
});

test('linuxRocmEnv synchronizes a valid explicit cap and resolves conflicts conservatively', { skip: !IS_LINUX }, () => {
  for (const [input, expected] of [
    [{ STRATA_HIP_SAFE_CAP_MIB: '15872' }, '15872'],
    [{ STRATA_VRAM_CAP_MIB: '15872' }, '15872'],
    [{ STRATA_SAFE_HIP_CAP_MIB: '14848' }, '14848'],
    [{ STRATA_HIP_SAFE_CAP_MIB: '15872', STRATA_VRAM_CAP_MIB: '15360' }, '15360'],
    [{ STRATA_HIP_SAFE_CAP_MIB: '15360', STRATA_VRAM_CAP_MIB: '15872' }, '15360'],
    [{ STRATA_HIP_SAFE_CAP_MIB: 'NaN', STRATA_VRAM_CAP_MIB: '9e5' }, '15872'],
    [{ STRATA_DGPU_DISPLAY: '1', STRATA_VRAM_CAP_MIB: '9e5' }, '15360'],
    [{ STRATA_HIP_SAFE_CAP_MIB: '0', STRATA_VRAM_CAP_MIB: '15872' }, '15872'],
  ]) {
    const env = linuxRocmEnv(input, { backend: 'hip' });
    assert.equal(env.STRATA_HIP_SAFE_CAP_MIB, expected, JSON.stringify(input));
    assert.equal(env.STRATA_VRAM_CAP_MIB, expected, JSON.stringify(input));
  }
});

test('neutral desktop spawn keeps the validated launcher cap without capping CUDA or CPU', { skip: !IS_LINUX }, async t => {
  const keys = ['STRATA_DGPU_DISPLAY', 'STRATA_OS_PROFILE', 'STRATA_VRAM_CAP_MIB', 'STRATA_HIP_SAFE_CAP_MIB', 'STRATA_SAFE_HIP_CAP_MIB', 'STRATA_RX7800XT_AUTO_OPT'];
  const initial = Object.fromEntries(keys.map(key => [key, process.env[key]]));
  t.after(() => {
    for (const [key, value] of Object.entries(initial)) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  });
  for (const [inherit, cap] of [
    [{}, null],
    [{ STRATA_VRAM_CAP_MIB: '15872', STRATA_HIP_SAFE_CAP_MIB: '15872' }, '15872'],
  ]) {
    for (const key of keys) delete process.env[key];
    Object.assign(process.env, { STRATA_DGPU_DISPLAY: '0' }, inherit);
    const lines = [];
    const script = 'console.log(JSON.stringify([process.env.STRATA_VRAM_CAP_MIB, process.env.STRATA_HIP_SAFE_CAP_MIB]))';
    await spawnProgramProcess(spawn, { id: 'cap-probe' }, (_id, line) => lines.push(line),
      () => {}, process.execPath, ['-e', script], process.cwd());
    assert.deepEqual(lines.map(line => JSON.parse(line)), [[cap, cap]]);
  }
});

test('linuxRocmEnv respects STRATA_RX7800XT_AUTO_OPT=0 opt-out', { skip: !IS_LINUX }, () => {
  const input = {
    PATH: '/usr/bin',
    STRATA_RX7800XT_AUTO_OPT: '0',
    CUSTOM_USER_VAR: 'keep-me',
  };

  const out = linuxRocmEnv(input, { backend: 'hip' });

  assert.equal(out.STRATA_RX7800XT_AUTO_OPT, '0');
  assert.equal(out.CUSTOM_USER_VAR, 'keep-me');
  for (const key of Object.keys(EXPECTED_LINUX_ROCM_DEFAULTS)) {
    assert.equal(out[key], undefined, `${key} must not be auto-injected when STRATA_RX7800XT_AUTO_OPT=0`);
  }
});

// ---------------------------------------------------------------------------
// 2. checkRunConfig() — STRATA_HIP_GRAPH=1 allowed with zero issues on Linux
// ---------------------------------------------------------------------------

test('checkRunConfig produces zero errors and zero warnings for STRATA_HIP_GRAPH=1 on Linux RX 7800 XT', () => {
  const cfgText = JSON.stringify({
    exe: '/opt/strata/strata',
    backend: 'hip',
    args: ['--native', '/models/qwen4.gguf', '--max-context', '65536'],
    env: {
      STRATA_HIP_GRAPH: '1',
      STRATA_HIPBLASLT_TABLE: 'on',
      STRATA_HIP_SAFE_CAP_MIB: '15872',
      STRATA_HC_Q8: '0',
      STRATA_KV_FP8: '0',
      STRATA_HIP_VMM: '0',
      STRATA_QSA_PATTN_W32: '1',
      STRATA_RDNA3_WMMA_SWIZZLE: '1',
      STRATA_Q4_PF_I8: '1',
      STRATA_ATTN_RDNA3_DPP: '0',
    },
    port: 18500,
  }, null, 2);

  const linuxHeadless = checkRunConfig(cfgText, {
    hardware: RX7800XT_HARDWARE,
    platform: 'linux',
    displayAttachedOnDgpu: false,
  });
  assert.equal(linuxHeadless.ok, true);
  assert.deepEqual(linuxHeadless.issues, [], 'Linux headless RX 7800 XT must allow STRATA_HIP_GRAPH=1 with zero issues');

  const linuxDisplay = checkRunConfig(cfgText, {
    hardware: RX7800XT_HARDWARE,
    platform: 'linux',
    displayAttachedOnDgpu: true,
  });
  assert.equal(linuxDisplay.ok, true);
  assert.deepEqual(linuxDisplay.issues, [], 'Linux display RX 7800 XT must allow STRATA_HIP_GRAPH=1 with zero issues');

  // Sanity guard: Windows 11 WDDM profile still warns about STRATA_HIP_GRAPH=1
  const win11 = checkRunConfig(cfgText, {
    hardware: RX7800XT_HARDWARE,
    platform: 'win32',
    displayAttachedOnDgpu: true,
  });
  assert.equal(win11.ok, true);
  assert.ok(
    win11.issues.some(i => i.level === 'warning' && i.code === 'win11-hip-graph'),
    'Windows 11 WDDM profile should still emit win11-hip-graph warning',
  );
});

// ---------------------------------------------------------------------------
// 3. speedSwitchApplies() — route_tail_skip applies on gfx1101 (backend: 'hip')
// ---------------------------------------------------------------------------

test('speedSwitchApplies enables route_tail_skip on RX 7800 XT (gfx1101) with HIP backend', () => {
  const ctx = { backend: 'hip', gpus: [RX7800XT_GPU] };
  assert.equal(speedSwitchApplies('route_tail_skip', ctx), true, 'route_tail_skip must apply on gfx1101 HIP');

  const rows = speedSwitchRows({}, ctx);
  assert.ok(
    rows.some(r => r.id === 'route_tail_skip'),
    'speedSwitchRows must expose route_tail_skip on gfx1101 HIP',
  );

  // Still excluded on non-GPU / unsupported backends or retired DeepSeek configs
  assert.equal(speedSwitchApplies('route_tail_skip', { backend: 'cpu', gpus: [RX7800XT_GPU] }), false);
  assert.equal(speedSwitchApplies('route_tail_skip', { backend: 'sycl', gpus: [RX7800XT_GPU] }), false);
  assert.equal(speedSwitchApplies('route_tail_skip', { backend: 'hip', gpus: [RX7800XT_GPU], deepseek: true }), false);
});

// ---------------------------------------------------------------------------
// 4. Unrestricted local model loading: arbitrary arch, unknown GGML type 99, .mix, .strata
// ---------------------------------------------------------------------------

test('readGGUF and inspectLocalModel accept arbitrary GGUF architecture (custom_moe) without refusal', t => {
  const root = makeTempDir(t);
  const file = join(root, 'experimental-custom-moe.gguf');
  writeSyntheticGGUF(file, { arch: 'custom_moe', name: 'Experimental Custom MoE' });

  const info = readGGUF(file);
  assert.equal(info.metadata['general.architecture'], 'custom_moe');
  assert.equal(info.tensorCount, 1);

  const preview = inspectLocalModel(file);
  assert.ok(preview?.variant, 'inspectLocalModel must return a variant for arbitrary architecture');
  assert.equal(preview.variant.local.architecture, 'custom_moe');
  assert.equal(preview.variant.local.path, file);
});

test('readGGUF and inspectLocalModel accept unknown GGML tensor type ID 99 without throwing', t => {
  const root = makeTempDir(t);
  const file = join(root, 'future-quant-type99.gguf');
  writeSyntheticGGUF(file, {
    arch: 'custom_moe',
    name: 'Future Quant Type 99',
    tensorType: 99,
    tensorElements: 64,
    payloadBytes: 4096,
  });

  let info;
  assert.doesNotThrow(() => {
    info = readGGUF(file);
  }, 'readGGUF must not reject unknown GGML tensor type ID 99');
  assert.equal(info.tensorCount, 1);

  let preview;
  assert.doesNotThrow(() => {
    preview = inspectLocalModel(file);
  }, 'inspectLocalModel must not reject GGUF with unknown GGML tensor type ID 99');
  assert.ok(preview?.variant);
  assert.equal(preview.variant.local.path, file);
});

test('inspectLocalModel accepts .mix and .strata model files without unsupported-model errors', t => {
  const root = makeTempDir(t);

  // Synthetic .mix file
  const mixFile = join(root, 'Qwen4-35B-A3B-mix-s.mix');
  const mixPayload = Buffer.alloc(256, 0x4d);
  mixPayload.write('SMIX\x00\x01', 0, 'latin1');
  writeFileSync(mixFile, mixPayload);

  let mixPreview;
  assert.doesNotThrow(() => {
    mixPreview = inspectLocalModel(mixFile);
  }, 'inspectLocalModel must accept .mix model files without throwing');
  assert.ok(mixPreview?.variant, '.mix inspect must return a variant');
  assert.equal(mixPreview.variant.local.path, mixFile);

  // Synthetic .strata file
  const strataFile = join(root, 'Qwen4-35B-A3B-SQ4.strata');
  const strataPayload = Buffer.alloc(Math.max(STRATA_MIN_BYTES, 64), 0);
  Buffer.from([0x53, 0x54, 0x52, 0x41, 0x54, 0x41, 0x00, 0x01]).copy(strataPayload, 0);
  writeFileSync(strataFile, strataPayload);

  let strataPreview;
  assert.doesNotThrow(() => {
    strataPreview = inspectLocalModel(strataFile);
  }, 'inspectLocalModel must accept .strata model files without throwing');
  assert.ok(strataPreview?.variant, '.strata inspect must return a variant');
  assert.equal(strataPreview.variant.local.path, strataFile);
});
