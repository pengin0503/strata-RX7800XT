import { chmodSync } from 'node:fs';
/**
 * D2: Swift desktop profile context and KV format come from one saved setting.
 * Pure fixture test — sparse GGUF metadata, no GPU, no localhost bind.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, truncateSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { ggufFixture } from './helpers/local-gguf.mjs';
import {
  swiftLaunch, swiftLaunchContext, SWIFT_DEFAULT_CTX, SWIFT_SUPPORTED_CTX, SWIFT_SUPPORTED_KV,
} from '../server/swift-desktop.mjs';
import { defaultSwiftCtx, launchSettings, swiftContextSizes } from '../src/lib/local-launch.ts';

const card = readFileSync(new URL('../src/components/GlimmerLocalCard.tsx', import.meta.url), 'utf8');

test('swiftLaunchContext validates saved context and KV format with unchanged default', () => {
  assert.equal(SWIFT_DEFAULT_CTX, 32768);
  assert.equal(SWIFT_SUPPORTED_KV, 'int8');
  assert.deepEqual(swiftLaunchContext({}), { ctx: 32768, kv: 'int8' });
  assert.deepEqual(swiftLaunchContext({ ctx: undefined, kv: undefined }), { ctx: 32768, kv: 'int8' });
  for (const ctx of SWIFT_SUPPORTED_CTX) {
    assert.deepEqual(swiftLaunchContext({ ctx, kv: 'int8' }), { ctx, kv: 'int8' });
  }
  for (const bad of [8192, 16384, 262144, 0, -1, 40000, 'abc', NaN, Infinity]) {
    assert.throws(() => swiftLaunchContext({ ctx: bad }), /コンテキスト長/);
  }
  for (const bad of ['fp16', 'q8', 'int4', 'FP16']) {
    assert.throws(() => swiftLaunchContext({ kv: bad }), /KV 形式/);
  }
});

test('launchSettings restores only verified Swift context values', () => {
  assert.equal(defaultSwiftCtx, 32768);
  assert.deepEqual(swiftContextSizes, [32768, 65536, 131072]);
  assert.equal(launchSettings(null).swiftCtx, 32768);
  assert.equal(launchSettings('{}').swiftCtx, 32768);
  assert.equal(launchSettings('{"swiftCtx":65536}').swiftCtx, 65536);
  assert.equal(launchSettings('{"swiftCtx":131072}').swiftCtx, 131072);
  assert.equal(launchSettings('{"swiftCtx":8192}').swiftCtx, 32768);
  assert.equal(launchSettings('{"swiftCtx":"65536"}').swiftCtx, 32768);
  assert.equal(launchSettings('{bad json').swiftCtx, 32768);
});

test('GlimmerLocalCard sends and saves the Swift context from one state value', () => {
  assert.match(card, /const \[swiftCtx, setSwiftCtx\] = useState\(saved\.swiftCtx\)/);
  assert.match(card, /const ctx = swift \? swiftCtx :/);
  assert.match(card, /backend: 'swift', modelPath: effectiveModelPath, preset, ctx, kv: 'int8'/);
  assert.ok(card.includes('swiftCtx') && card.split('swiftCtx').length - 1 >= 5, 'swiftCtx is saved in both storage paths');
  assert.match(card, /ariaLabel="Swift コンテキスト長"/);
});

test('swiftLaunch derives --max-context, config max_ctx and active ctx from one value', t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-swift-d2-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const modelPath = join(dir, 'heretic-iq3xxs', 'heretic-iq3xxs-trunk40.gguf');
  mkdirSync(join(dir, 'heretic-iq3xxs'), { recursive: true });
  const put = path => {
    mkdirSync(join(dir, path, '..'), { recursive: true });
    writeFileSync(join(dir, path), 'fixture');
  };
  ggufFixture(modelPath, { arch: 'qwen4exp', fileType: 23 });
  truncateSync(modelPath, 15051128064); // sparse, no weights
  put('heretic-iq3xxs/pack-heretic-iq3xxs/native_experts.txt');
  writeFileSync(join(dir, 'heretic-iq3xxs/pack-heretic-iq3xxs/native_experts.txt'),
    '# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert 256, total 1234; absolute offsets in heretic-iq3xxs-trunk40.gguf, or in the named shard beside it)\n');
  for (const file of ['build-linux-gfx1101-q4lite/strata', 'terminal/serve/server.py',
    'qwen4-mix-s/Qwen4-35B-A3B-PLE-Q8_0.gguf', 'heretic-iq3xxs/expert-profile-swift-heretic.bin',
    ...['index.txt', 'dense.bin', 'tokenizer/vocab.json', 'tokenizer/merges.txt'].map(f => 'heretic-iq3xxs/pack-heretic-iq3xxs/' + f)]) put(file);
  chmodSync(join(dir, 'build-linux-gfx1101-q4lite/strata'), 0o755);

  const original = process.env.HSA_OVERRIDE_GFX_VERSION;
  process.env.HSA_OVERRIDE_GFX_VERSION = '11.0.0';
  t.after(() => {
    if (original === undefined) delete process.env.HSA_OVERRIDE_GFX_VERSION;
    else process.env.HSA_OVERRIDE_GFX_VERSION = original;
  });
  for (const ctx of SWIFT_SUPPORTED_CTX) {
    const plan = swiftLaunch(dir, { modelPath, preset: 'off', ctx, kv: 'int8' });
    t.after(plan.cleanup);
    const written = JSON.parse(readFileSync(plan.args[plan.args.indexOf('--config') + 1], 'utf8'));
    assert.equal(written.args[written.args.indexOf('--max-context') + 1], String(ctx));
    assert.equal(written.args[written.args.indexOf('--kv') + 1], 'int8');
    assert.equal(written.max_ctx, ctx);
    assert.equal(plan.config.ctx, ctx);
    assert.equal(plan.env.HSA_OVERRIDE_GFX_VERSION, undefined);
    assert.equal(plan.env.STRATA_DRIVE_TEMP, undefined);
    assert.equal(plan.env.STRATA_HEAD_SCREEN_2BIT, '1');
    assert.equal(plan.env.STRATA_PLE_CUDA_VRAM, undefined);
  }
  // 28 GB 2-GPU auto-wiring when RTX 3060 sm_86 CUDA shared libraries are built.
  put('build-kfd-native/libstrata_cuda_ple_sm86.so');
  put('build-kfd-native/libstrata_cuda_dflash2_sm86.so');
  put('heretic-iq3xxs/draft_vocab_ja_code_95k.bin');
  put('heretic-iq3xxs/dflash2-q8.df2p');
  const origCudaVis = process.env.CUDA_VISIBLE_DEVICES;
  process.env.CUDA_VISIBLE_DEVICES = '0';
  t.after(() => {
    if (origCudaVis === undefined) delete process.env.CUDA_VISIBLE_DEVICES;
    else process.env.CUDA_VISIBLE_DEVICES = origCudaVis;
  });
  const plan32 = swiftLaunch(dir, { modelPath, preset: 'code', ctx: 32768, kv: 'int8' });
  t.after(plan32.cleanup);
  assert.equal(plan32.env.STRATA_PLE_CUDA_VRAM, '1');
  assert.equal(plan32.env.STRATA_PLE_CUDA_RESERVE_MIB, '2048');
  assert.equal(plan32.env.STRATA_STRICT_ZERO_SSD, '1');
  assert.equal(plan32.env.STRATA_DF2_HEAD_SCREEN_2BIT, '1');
  assert.equal(plan32.env.STRATA_DFLASH2_CUDA, undefined);
  assert.equal(plan32.env.CUDA_VISIBLE_DEVICES, undefined);
  const plan64 = swiftLaunch(dir, { modelPath, preset: 'code', ctx: 65536, kv: 'int8' });
  t.after(plan64.cleanup);
  assert.equal(plan64.env.STRATA_DFLASH2_CUDA, '1');
  assert.equal(plan64.env.STRATA_DF2_GEMM_TC, '1');
  assert.equal(plan64.env.CUDA_VISIBLE_DEVICES, undefined);
  assert.throws(() => swiftLaunch(dir, { modelPath, preset: 'off', ctx: 8192 }), /コンテキスト長/);
  assert.throws(() => swiftLaunch(dir, { modelPath, preset: 'off', kv: 'fp16' }), /KV 形式/);
});
