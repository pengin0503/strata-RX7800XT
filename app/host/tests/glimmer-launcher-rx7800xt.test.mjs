import test from 'node:test';
import assert from 'node:assert/strict';
import { cpSync, readFileSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS,
  buildGlimmerLinuxLaunchEnv,
  createGlimmerLauncher,
  discoverGlimmerAssets,
  selectPreferredGlimmerModel,
} from '../server/glimmer-launcher.mjs';
import { kfdVramCapEnv, VRAM_CAP_KEYS } from '../server/rx7800xt/vram-budget.mjs';
import { ggufFixture } from './helpers/local-gguf.mjs';

test('KFD respects the tightest cap and leaves render-device detection to the driver', () => {
  assert.deepEqual(kfdVramCapEnv({ DISPLAY: ':0' }), {});
  for (const [env, expected] of [
    [{ STRATA_DGPU_DISPLAY: ' yes ' }, '15360'],
    [{ STRATA_OS_PROFILE: ' linux_rocm_display ' }, '15360'],
    [{ STRATA_DGPU_DISPLAY: 'YeS' }, '15360'],
    [{ STRATA_OS_PROFILE: 'linux_rocm_display', STRATA_VRAM_CAP_MIB: '15872' }, '15360'],
    [{ STRATA_VRAM_CAP_MIB: '14900', STRATA_HIP_SAFE_CAP_MIB: '15872', STRATA_SAFE_HIP_CAP_MIB: '014800' }, '14800'],
  ]) {
    const caps = kfdVramCapEnv(env);
    for (const key of VRAM_CAP_KEYS) assert.equal(caps[key], expected);
  }
  for (const key of VRAM_CAP_KEYS) {
    for (const bad of ['', '0', '-1', ' 100', '15873', '15000MB']) {
      assert.throws(() => kfdVramCapEnv({ [key]: bad }), new RegExp(key));
    }
  }
});

test('exports expected symbols and frozen RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS', () => {
  assert.equal(typeof createGlimmerLauncher, 'function');
  assert.equal(typeof buildGlimmerLinuxLaunchEnv, 'function');
  assert.equal(Object.isFrozen(RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS), true);
  assert.deepEqual(RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS, {
    STRATA_KV_FP8: '0',
    STRATA_NO_ARENA_THP: '1',
    STRATA_GLIMMER_FUSED_LORA16: '1',
    STRATA_GLIMMER_IQ3_NOBANK: '1',
    STRATA_GLIMMER_LMHEAD_BN: '64',
    STRATA_GLIMMER_KV_ROTG4: '1',
    STRATA_REASONING_GUARD: '1',
    STRATA_REASONING_GUARD_RESERVE: '384',
  });
});

test('injects all RX 7800 XT defaults on Linux without mutating baseEnv', () => {
  const baseEnv = {
    PATH: '/usr/bin',
    STRATA_DRIVE_TEMP: '1',
    GPU_MAX_HW_QUEUES: '4',
    HSA_OVERRIDE_GFX_VERSION: '11.0.0',
  };
  const env = buildGlimmerLinuxLaunchEnv(baseEnv, { platform: 'linux', autoOpt: true });

  // Defaults injected
  for (const [k, v] of Object.entries(RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS)) {
    assert.equal(env[k], v, `expected ${k}=${v}`);
  }

  // Conflicting legacy vars removed
  assert.equal('STRATA_DRIVE_TEMP' in env, false);
  assert.equal('GPU_MAX_HW_QUEUES' in env, false);
  assert.equal('HSA_OVERRIDE_GFX_VERSION' in env, false);

  // ROCm library paths prepended
  assert.equal(env.LD_LIBRARY_PATH, '/opt/rocm/lib:/opt/rocm/core-10.2/lib');

  // baseEnv not mutated
  assert.equal(baseEnv.STRATA_DRIVE_TEMP, '1');
  assert.equal(baseEnv.STRATA_NO_ARENA_THP, undefined);
});

test('preserves explicit caller overrides while forcing STRATA_KV_FP8=0 on Linux', () => {
  const baseEnv = {
    LD_LIBRARY_PATH: '/custom/lib',
    STRATA_KV_FP8: '1',
    STRATA_NO_ARENA_THP: '0',
    STRATA_GLIMMER_FUSED_LORA16: '0',
    STRATA_GLIMMER_IQ3_NOBANK: '0',
    STRATA_GLIMMER_LMHEAD_BN: '128',
  };
  const env = buildGlimmerLinuxLaunchEnv(baseEnv, { platform: 'linux', autoOpt: true });

  // STRATA_KV_FP8 invariant enforced
  assert.equal(env.STRATA_KV_FP8, '0');

  // Explicit caller values preserved
  assert.equal(env.STRATA_NO_ARENA_THP, '0');
  assert.equal(env.STRATA_GLIMMER_FUSED_LORA16, '0');
  assert.equal(env.STRATA_GLIMMER_IQ3_NOBANK, '0');
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, '128');

  // Existing LD_LIBRARY_PATH retained after ROCm libs
  assert.equal(env.LD_LIBRARY_PATH, '/opt/rocm/lib:/opt/rocm/core-10.2/lib:/custom/lib');
});

test('fills empty-string env values with Linux defaults while still forcing STRATA_KV_FP8=0', () => {
  const env = buildGlimmerLinuxLaunchEnv(
    {
      STRATA_KV_FP8: '1',
      STRATA_GLIMMER_LMHEAD_BN: '',
    },
    { platform: 'linux', autoOpt: true },
  );
  assert.equal(env.STRATA_KV_FP8, '0');
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, '64');
  assert.equal(env.STRATA_NO_ARENA_THP, '1');
});

test('autoOpt=false skips default injection on Linux but still enforces STRATA_KV_FP8=0', () => {
  const env = buildGlimmerLinuxLaunchEnv(
    { STRATA_KV_FP8: '1' },
    { platform: 'linux', autoOpt: false },
  );
  assert.equal(env.STRATA_KV_FP8, '0');
  assert.equal(env.STRATA_NO_ARENA_THP, undefined);
  assert.equal(env.STRATA_GLIMMER_FUSED_LORA16, undefined);
  assert.equal(env.STRATA_GLIMMER_IQ3_NOBANK, undefined);
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, undefined);
});

test('non-Linux platforms do not inject RX 7800 XT Linux defaults', () => {
  const env = buildGlimmerLinuxLaunchEnv(
    { STRATA_KV_FP8: '1' },
    { platform: 'win32', autoOpt: true },
  );
  assert.equal(env.STRATA_KV_FP8, '0'); // global backend invariant, not an RX-only default
  assert.equal(env.LD_LIBRARY_PATH, undefined);
  assert.equal(env.STRATA_NO_ARENA_THP, undefined);
  assert.equal(env.STRATA_GLIMMER_FUSED_LORA16, undefined);
  assert.equal(env.STRATA_GLIMMER_IQ3_NOBANK, undefined);
  assert.equal(env.STRATA_GLIMMER_LMHEAD_BN, undefined);
});

test('createGlimmerLauncher exposes expected API surface', () => {
  const launcher = createGlimmerLauncher({ rootDir: '/tmp/nonexistent-strata' });
  assert.equal(typeof launcher.status, 'function');
  assert.equal(typeof launcher.start, 'function');
  assert.equal(typeof launcher.stop, 'function');
  assert.equal(typeof launcher.updateLoraScale, 'function');
  assert.equal(typeof launcher.basename, 'function');
});

test('discoverGlimmerAssets prefers KLDQ-v4 MCKP-IQ3_S base model and v1.5 DFlash-2 drafter', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-glimmer-assets-'));
  try {
    mkdirSync(join(dir, 'KLDQ-v4'), { recursive: true });
    const kldqPath = join(dir, 'KLDQ-v4', 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf');
    const q4kmPath = join(dir, 'KLDQ-v4', 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf');
    const dfPath = join(dir, 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf');
    const loraPath = join(dir, 'Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf');
    writeFileSync(kldqPath, 'stub');
    writeFileSync(q4kmPath, 'stub');
    writeFileSync(dfPath, 'stub');
    writeFileSync(loraPath, 'stub');
    const assets = discoverGlimmerAssets(dir);
    assert.equal(assets.baseModel, kldqPath);
    assert.equal(assets.baseModels.length, 2);
    assert.equal(assets.baseModels[0].path, kldqPath);
    assert.equal(assets.baseModels[0].quant, 'IQ3_S');
    assert.equal(assets.baseModels[1].path, q4kmPath);
    assert.equal(assets.baseModels[1].quant, 'Q4_K_M');
    assert.equal(assets.dflashModel, dfPath);
    assert.equal(assets.loras.length, 1);
    assert.equal(assets.loras[0].path, loraPath);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('selectPreferredGlimmerModel auto-prioritizes Q4_K_M on 2-GPU and IQ3_S on 1-GPU or gpu2=off', () => {
  const iq3Path = '/models/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf';
  const q4Path = '/models/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M.gguf';
  const baseModels = [
    { name: 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S', path: iq3Path, quant: 'IQ3_S', sizeGib: 11.49 },
    { name: 'Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-Q4_K_M', path: q4Path, quant: 'Q4_K_M', sizeGib: 15.77 },
  ];
  const rtx3060 = { available: true, name: 'NVIDIA GeForce RTX 3060', totalMib: 12288, freeMib: 12157 };

  // 2-GPU active (auto / cuda) -> auto-prioritize Q4_K_M
  const p2Auto = selectPreferredGlimmerModel(baseModels, { secondaryGpu: rtx3060, gpu2Mode: 'auto' });
  assert.equal(p2Auto.path, q4Path);
  assert.equal(p2Auto.quant, 'Q4_K_M');
  assert.equal(p2Auto.reason, '2gpu_auto_q4_k_m');
  assert.equal(p2Auto.dualGpuActive, true);

  const p2Cuda = selectPreferredGlimmerModel(baseModels, { secondaryGpu: rtx3060, gpu2Mode: 'cuda' });
  assert.equal(p2Cuda.path, q4Path);
  assert.equal(p2Cuda.dualGpuActive, true);

  // User turns 2nd GPU off -> reverts to 1-GPU IQ3_S recommendation
  const p2Off = selectPreferredGlimmerModel(baseModels, { secondaryGpu: rtx3060, gpu2Mode: 'off' });
  assert.equal(p2Off.path, iq3Path);
  assert.equal(p2Off.quant, 'IQ3_S');
  assert.equal(p2Off.reason, '1gpu_auto_iq3_s');
  assert.equal(p2Off.dualGpuActive, false);

  // Single-GPU system (no secondary GPU) -> IQ3_S recommendation
  const p1 = selectPreferredGlimmerModel(baseModels, { secondaryGpu: null, gpu2Mode: 'auto' });
  assert.equal(p1.path, iq3Path);
  assert.equal(p1.quant, 'IQ3_S');
  assert.equal(p1.dualGpuActive, false);
});

test('discoverGlimmerAssets detects both INT4-Q4_K and Q8_0 DFlash-2 drafters', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-glimmer-df2-'));
  try {
    const dfQ4 = join(dir, 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf');
    const dfQ8 = join(dir, 'dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf');
    writeFileSync(dfQ4, 'q4');
    writeFileSync(dfQ8, 'q8');
    const assets = discoverGlimmerAssets(dir);
    assert.equal(assets.dflashModel, dfQ4);
    assert.equal(assets.dflashModels.length, 2);
    assert.equal(assets.dflashModels[0].path, dfQ4);
    assert.equal(assets.dflashModels[1].path, dfQ8);
    assert.equal(assets.dflashModels[1].quant, 'Q8_0');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('packaged KFD launch uses adjacent kernels and reports the live chat configuration', async t => {
  const { createServer } = await import('node:net');
  const { once } = await import('node:events');
  const socket = createServer().listen(0, '127.0.0.1');
  await once(socket, 'listening');
  const { port } = socket.address();
  await new Promise(resolve => socket.close(resolve));
  const dir = mkdtempSync(join(tmpdir(), 'glimmer-packaged-'));
  const bin = join(dir, 'build-kfd-native', 'strata-glimmer-kfd');
  const hsaco = join(dir, 'build-kfd-native-hsaco', 'hsaco');
  const modelPath = join(dir, 'example-Q4_K_M.gguf');
  const original = process.env.STRATA_GLIMMER_KFD_BIN;
  const saved = [];
  const launcher = createGlimmerLauncher({
    rootDir: join(dir, 'app', 'desktop', 'release'),
    modelProviders: {
      list: () => ({ connections: [
        { id: 'manual', provider: 'strata-glimmer', baseUrl: 'http://localhost:9001/v1' },
        { id: 'local', provider: 'strata-glimmer', baseUrl: `http://127.0.0.1:${port}/v1` },
      ] }),
      save: entry => saved.push(entry),
    },
  });
  t.after(async () => {
    await launcher.stop();
    if (original === undefined) delete process.env.STRATA_GLIMMER_KFD_BIN;
    else process.env.STRATA_GLIMMER_KFD_BIN = original;
    rmSync(dir, { recursive: true, force: true });
  });
  mkdirSync(join(dir, 'build-kfd-native'));
  mkdirSync(hsaco, { recursive: true });
  for (const stem of ['glimmer_e2e', 'glimmer_attention', 'glimmer_dflash2']) {
    writeFileSync(join(hsaco, stem + '_gfx1101.gfx1101.hsaco'), '');
  }
  writeFileSync(modelPath, '');
  process.env.STRATA_GLIMMER_KFD_BIN = bin;
  writeFileSync(bin, `#!/usr/bin/env node
const args = process.argv.slice(2);
const get = key => args[args.indexOf(key) + 1];
if (get('--hsaco-dir') !== ${JSON.stringify(hsaco)}) { console.error('missing absolute HSACO path'); process.exit(2); }
if (get('--dflash2') !== 'off' || !args.includes('--kv-2bit')) process.exit(3);
let probes = 0;
require('node:http').createServer((req, res) => {
  if (++probes === 2) { res.writeHead(503).end(); return; }
  res.end(JSON.stringify({
  status: 'ok', backend: 'kfd-native', model: 'example-Q4_K_M', max_ctx: Number(get('--ctx')),
  model_path: get('--model'), dflash2: false, gpu2: { enabled: false }
})); }).listen(Number(get('--port')), '127.0.0.1');
`, { mode: 0o755 });
  const opts = { backend: 'kfd', port, modelPath, gpu2: 'off', dflash2: false, compressedKv: true };
  const starting = launcher.start(opts);
  const concurrent = launcher.start({ ...opts, modelPath: join(dir, 'absent') });
  const [status, error] = await Promise.all([starting, concurrent.catch(err => err)]);
  assert.match(error.message, /already starting/);
  assert.equal(saved[0].id, 'local');
  assert.equal(status.running, true);
  assert.equal(saved[0].models[0].contextMax, 32768);
  assert.match(saved[0].models[0].name, /32K/);
  assert.match(saved[0].models[0].name, /Q4_K_M/);
  assert.doesNotMatch(saved[0].models[0].name, /256K|DFlash/);
  const busy = await launcher.status();
  assert.equal(busy.running, true);
  assert.equal(busy.live.model, 'example-Q4_K_M');
  assert.equal(busy.statusPending, true);
  assert.equal(status.activeConfig.compressedKv, true);
  await assert.rejects(launcher.start({ ...opts, ctx: 524288 }), /256K/);
  assert.equal((await launcher.status()).managedPid, status.managedPid);
  // Reject a bad budget before replacing the working model.
  for (const [key, value] of [
    ['STRATA_SAFE_HIP_CAP_MIB', 'not-a-size'],
    ...['1025', '-1', '576MiB', '1.5', ''].map(v => ['STRATA_KFD_CHAT_CACHE_MIB', v]),
  ]) {
    const savedValue = process.env[key];
    try {
      process.env[key] = value;
      await assert.rejects(launcher.start(opts), new RegExp(key));
      assert.ok(status.managedPid);
      assert.equal((await launcher.status()).managedPid, status.managedPid);
    } finally {
      if (savedValue === undefined) delete process.env[key];
      else process.env[key] = savedValue;
    }
  }
  await launcher.stop();
  const cancelled = launcher.start(opts);
  await Promise.all([launcher.stop(), assert.rejects(cancelled, /cancelled/)]);
  assert.equal((await launcher.status()).managedPid, null);
  await assert.rejects(launcher.start({ ...opts, loras: [modelPath] }), /LoRA/);
  await assert.rejects(launcher.start({ ...opts, dflash2: true, dflashModelPath: join(dir, 'absent') }), /DFlash/);
  writeFileSync(bin, '#!/bin/sh\necho gpu-init-failed >&2\nexit 1\n');
  await assert.rejects(launcher.start(opts), /gpu-init-failed/);
});

test('packaged host includes the preset bridge needed before Glimmer can start', async t => {
  const stage = mkdtempSync(join(tmpdir(), 'glimmer-packaged-'));
  t.after(() => rmSync(stage, { recursive: true, force: true }));
  const config = new URL('../../desktop/src-tauri/tauri.conf.json', import.meta.url);
  const { bundle } = JSON.parse(readFileSync(config, 'utf8'));
  for (const [src, dst] of Object.entries(bundle.resources)) {
    if (dst.startsWith('host/') && dst !== 'host/dist') {
      cpSync(new URL(src, config), join(stage, dst), { recursive: true });
    }
  }
  await import(join(stage, 'host/server/rx7800xt/optimized-presets-store.mjs'));
});

test('a cancel targets one load, waits for cleanup and cannot stop the next model', async t => {
  const dir = mkdtempSync(join(tmpdir(), 'local-launch-'));
  const original = process.env.HSA_OVERRIDE_GFX_VERSION;
  process.env.HSA_OVERRIDE_GFX_VERSION = '11.0.0';
  t.after(() => {
    if (original === undefined) delete process.env.HSA_OVERRIDE_GFX_VERSION;
    else process.env.HSA_OVERRIDE_GFX_VERSION = original;
  });
  const llamaBin = join(dir, 'llama-server');
  const modelPath = join(dir, 'first.gguf');
  const connections = [];
  let failRegistration = true;
  const modelProviders = {
    list: () => ({ connections }),
    save(entry) {
      if (failRegistration) throw new Error('not writable');
      connections.push({ id: 'local', ...entry });
      return { connections };
    },
  };
  const launcher = createGlimmerLauncher({ llamaBin, dataDir: dir, modelProviders });
  t.after(async () => {
    await launcher.stop();
    rmSync(dir, { recursive: true, force: true });
  });
  ggufFixture(modelPath);
  writeFileSync(llamaBin, `#!/usr/bin/env node
const arg = key => process.argv[process.argv.indexOf(key) + 1];
if(process.argv.includes('--help')) { console.log('--device --split-mode --gpu-layers --tensor-split --fit --lazy-mode');process.exit(0); }
if(process.argv.includes('--list-devices')) { console.log('  ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 15000 MiB free)');process.exit(0); }
console.error('load_tensors: offloaded 49/49 layers to GPU');
console.error('load_tensors: ROCm0 model buffer size = 5.00 MiB');

require('node:http').createServer((req, res) => {
  require('node:fs').writeFileSync(arg('--model') + '.env', process.env.HSA_OVERRIDE_GFX_VERSION ?? 'unset');
  const ready = require('node:fs').existsSync(arg('--model') + '.ready');
  res.end(JSON.stringify({data: ready ? [{id:arg('--alias')}] : []}));
}).listen(+arg('--port'), '127.0.0.1');
`, { mode: 0o755 });
  const opts = { backend: 'llama', modelPath, port: 0 };
  const waitFor = async phase => {
    for (let attempt = 0; attempt < 100; attempt++) {
      const state = await launcher.status();
      if (state.operation?.phase === phase) return state;
      await new Promise(resolve => setTimeout(resolve, 25));
    }
    assert.fail('missing phase ' + phase);
  };
  const first = launcher.start(opts);
  const loading = await waitFor('loading');
  assert.equal(loading.running, false);
  assert.equal(loading.operation.modelPath, modelPath);
  assert.equal(loading.operation.backend, 'llama');
  assert.ok(loading.operation.startedAt <= Date.now());
  await assert.rejects(launcher.cancel('stale'));
  assert.equal((await launcher.status()).managedPid, loading.managedPid);
  const cancel = launcher.cancel(loading.operation.id);
  await assert.rejects(launcher.start(opts), /already starting/);
  assert.equal((await first).cancelled, true);
  const cancelled = await cancel;
  assert.equal(cancelled.operation, null);
  assert.equal(cancelled.managedPid, null);
  assert.equal(cancelled.lastError, '');
  writeFileSync(modelPath + '.ready', 'ok');
  const retry = await launcher.start(opts);
  assert.equal(retry.running, true);
  assert.equal(readFileSync(modelPath + '.env', 'utf8'), 'unset');
  assert.equal(retry.operation, null);
  assert.equal(retry.starting, false);
  assert.match(retry.lastError, /Chat registration failed/);
  await assert.rejects(launcher.register(loading.managedPid));
  failRegistration = false;
  const registered = await launcher.register(retry.managedPid);
  assert.equal(registered.managedPid, retry.managedPid);
  assert.equal(registered.chatSelection.connectionId, 'local');
  assert.equal(registered.lastError, '');
  await launcher.register(retry.managedPid);
  assert.equal(connections.length, 1);
  await assert.rejects(launcher.cancel(loading.operation.id));
  assert.equal((await launcher.status()).managedPid, retry.managedPid);
  const stop = launcher.stop();
  await assert.rejects(launcher.start(opts), /stopping/);
  assert.equal((await stop).running, false);
});

test('secondary GPU inventory never guesses a CUDA ordinal across ambiguous NVIDIA cards',async()=>{
 const {parseSecondaryNvidiaGpu}=await import('../server/glimmer-launcher.mjs');
 const list='GPU-aaaa,00000000:0B:00.0,NVIDIA RTX 3060,12288,11264\nGPU-bbbb,0000:03:00.0,NVIDIA RTX 4090,24576,22528';
 assert.equal(parseSecondaryNvidiaGpu(list),null);
 assert.equal(parseSecondaryNvidiaGpu(list,{visibility:'1'}),null);
 assert.equal(parseSecondaryNvidiaGpu(list,{visibility:'GPU-aaaa'}).busId,'0000:0b:00.0');
 assert.equal(parseSecondaryNvidiaGpu(list,{visibility:'0',order:'PCI_BUS_ID'}).uuid,'GPU-bbbb');
 assert.equal(parseSecondaryNvidiaGpu(list.split('\n')[0],{visibility:''}),null);
});

test('explicit device launch and replacement use post-release free memory and stdout/stderr proof',async t=>{
 const dir=mkdtempSync(join(tmpdir(),'llama-device-refresh-'));
 const bin=join(dir,'llama-server'),a=join(dir,'a.gguf'),b=join(dir,'b.gguf');
 const previous=Object.fromEntries(['STRATA_LLAMA_TARGET_DEVICES','GGML_CUDA_ENABLE_UNIFIED_MEMORY','LLAMA_RPC_ENDPOINTS'].map(k=>[k,process.env[k]]));
 Object.assign(process.env,{STRATA_LLAMA_TARGET_DEVICES:'ROCm2,CUDA4',GGML_CUDA_ENABLE_UNIFIED_MEMORY:'1',LLAMA_RPC_ENDPOINTS:'wrong-host'});
 const launcher=createGlimmerLauncher({llamaBin:bin,dataDir:dir,modelProviders:null});
 t.after(async()=>{await launcher.stop();for(const [k,v] of Object.entries(previous))if(v===undefined)delete process.env[k];else process.env[k]=v;rmSync(dir,{recursive:true,force:true});});
 ggufFixture(a);ggufFixture(b);
 writeFileSync(bin,`#!/usr/bin/env node
 const fs=require('node:fs'), path=require('node:path'), base=path.dirname(__filename);
 const arg=k=>process.argv[process.argv.indexOf(k)+1];
 if(process.argv.includes('--help')){console.log('--device --split-mode --gpu-layers --tensor-split --fit');process.exit(0);}
 if(process.argv.includes('--list-devices')){
   const running=fs.existsSync(path.join(base,'running'));fs.appendFileSync(path.join(base,'probes'),running?'busy\\n':'free\\n');
   const f=running?200:11000;
   console.log('ROCm2: AMD Radeon RX 7700 XT (12000 MiB, '+f+' MiB free)\\nCUDA4: NVIDIA RTX 3060 Ti (12000 MiB, '+f+' MiB free)');
   process.exit(0);
 }
 fs.writeFileSync(path.join(base,'running'),'1');
 fs.writeFileSync(arg('--model')+'.env',JSON.stringify([process.env.GGML_CUDA_ENABLE_UNIFIED_MEMORY??null,process.env.LLAMA_RPC_ENDPOINTS??null,arg('--device')]));
 process.on('SIGTERM',()=>{fs.unlinkSync(path.join(base,'running'));process.exit(0);});
 console.log('offloaded 49/49 layers to GPU');
 console.error('ROCm2 model buffer size = 2000 MiB');
 console.log('CUDA4 model buffer size = 2000 MiB');
 require('node:http').createServer((req,res)=>res.end(JSON.stringify(req.url==='/props'?{model_alias:arg('--alias'),default_generation_settings:{n_ctx:8192}}:{data:[{id:arg('--alias')}]}))).listen(+arg('--port'),'127.0.0.1');
 `,{mode:0o755});
 const first=await launcher.start({backend:'llama',modelPath:a,port:0,gpu2:'cuda',ctx:4096});
 assert.equal(first.running,true);
 assert.deepEqual(JSON.parse(readFileSync(a+'.env','utf8')),[null,null,'ROCm2,CUDA4']);
 assert.equal(first.activeConfig.reportedCtx,8192);
 const second=await launcher.start({backend:'llama',modelPath:b,port:0,gpu2:'cuda',ctx:4096});
 assert.equal(second.running,true);
 assert.notEqual(second.managedPid,first.managedPid);
 assert.equal(second.activeConfig.placement.budgetEvidence,'current-free-memory');
 assert.equal(readFileSync(join(dir,'probes'),'utf8'),'free\nbusy\nfree\n');
});

test('status asset inventory coalesces repeated scans, refreshes explicit launch and isolates mutations',async()=>{
 const {createGlimmerAssetCache}=await import('../server/glimmer-launcher.mjs');
 let now=1,calls=0;
 const lookup=createGlimmerAssetCache({clock:()=>now,discover:dir=>({dir,baseModels:[{size:++calls}]})});
 for(let i=0;i<20;i++){const v=lookup('/model');v.baseModels[0].size=0;}
 assert.equal(calls,1);
 assert.equal(lookup('/model').baseModels[0].size,1);
 now=3001;
 assert.equal(lookup('/model').baseModels[0].size,2);
 assert.equal(lookup('/model',{force:true}).baseModels[0].size,3);
 assert.equal(lookup('/other').baseModels[0].size,4);
});
