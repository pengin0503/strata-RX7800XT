import { chmodSync } from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { mkdtempSync, mkdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { ggufFixture, nativeGgufFixture } from './helpers/local-gguf.mjs';
import { desktopModels, previewDesktopModel } from '../server/desktop-model-picker.mjs';

function files(t) {
  const dir = mkdtempSync(join(tmpdir(), 'model-picker-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const items = [];
  function add(name, arch, extra) {
    const path = join(dir, name);
    ggufFixture(path, { arch, ...extra });
    items.push({ kind: 'model', path, name });
    return path;
  }
  return { dir, items, add };
}
const noImport = () => assert.fail('unexpected native import');

test('renamed Glimmer is routed by metadata from file and folder, never by display name', async t => {
  const { dir, add } = files(t);
  const path = join(dir, 'renamed.gguf');
  nativeGgufFixture(path,'glimmer');
  add('side.gguf', 'dflash');
  for (const input of [path, dir]) {
    const result = await previewDesktopModel(input, noImport);
    assert.equal(result.localModel.engine, 'glimmer');
    assert.equal(result.localModel.path, path);
  }
});

const glimmerPattern = Array(13).fill([1, 1, 1, 0]).flat();
const padded = ([name, type, shape]) => [name, type, [...shape, ...Array(4 - shape.length).fill(1)]];

test('KLDQ-v4 boolean layer map and singleton-padded tensors select native Glimmer in the picker and preview', async t => {
  const { dir } = files(t);
  for (const embedding of [21, 12]) {
    const path = join(dir, 'model-' + embedding + '.gguf');
    nativeGgufFixture(path, 'glimmer', tensor => {
      const result = padded(tensor);
      if (result[0] === 'token_embd.weight') result[1] = embedding;
      return result;
    }, { 'attention.sliding_window_pattern': glimmerPattern });
    assert.equal(desktopModels([{ kind: 'model', path }])[0].engine, 'glimmer');
    assert.equal((await previewDesktopModel(path, noImport)).localModel.engine, 'glimmer');
  }
});

test('Glimmer accepts only the exact native layer map and trailing singleton padding', t => {
  const { dir } = files(t);
  let index = 0;
  const route = (pattern, change) => {
    const path = join(dir, `candidate-${++index}.gguf`);
    nativeGgufFixture(path, 'glimmer', change, { 'attention.sliding_window_pattern': pattern });
    return desktopModels([{ kind: 'model', path }])[0].engine;
  };
  assert.equal(route(4, padded), 'glimmer');
  assert.equal(route(glimmerPattern), 'glimmer');
  for (const pattern of [3, glimmerPattern.slice(0, 48), glimmerPattern.with(51, 1), glimmerPattern.with(0, 2)])
    assert.equal(route(pattern), 'llama');
  for (const role of ['output.weight', 'output_norm.weight', 'blk.51.ffn_down.weight'])
    assert.equal(route(4, ([name, type, shape]) => [name, type, name === role ? [...shape, 2] : shape]), 'llama');
});

test('one row per complete set, keep unknown architectures, exclude auxiliaries and damaged files', async t => {
  const { dir, items, add } = files(t);
  const first = add('q-00001-of-00002.gguf', 'qwen4exp', { splitCount: 2, splitNo: 0 });
  const second = add('q-00002-of-00002.gguf', 'qwen4exp', { splitCount: 2, splitNo: 1 });
  const any = add('Glimmer.gguf', 'newarch');
  add('orphan-00001-of-00002.gguf', 'qwen4exp', { splitCount: 2, splitNo: 0 });
  add('reader.gguf', 'clip');
  add('broken.gguf', 'muse-glimmer', { truncate: 64 });
  add('whatever.gguf', 'dflash');
  const rows = desktopModels(items);
  assert.deepEqual(rows.map(x => x.path).sort(), [first, any].sort());
  assert.equal(rows.find(x => x.path === first).shards, 2);
  assert.equal((await previewDesktopModel(second, noImport)).localModel.path, first);
  assert.equal((await previewDesktopModel(any, noImport)).localModel.engine, 'llama');
  assert.equal((await previewDesktopModel(dir, noImport)).choices.length, 2);
});

test('distinct split sets sharing a first shard remain separate while identical aliases dedupe',t=>{
 const {dir}=files(t), a=join(dir,'head'),b=join(dir,'weights-b'),c=join(dir,'weights-c');
 ggufFixture(a,{splitNo:0,splitCount:2,tensorName:'head.weight'});
 ggufFixture(b,{splitNo:1,splitCount:2,tensorName:'b.weight'});
 ggufFixture(c,{splitNo:1,splitCount:2,tensorName:'c.weight'});
 const items=[];
 for(const [name,last] of [['one',b],['two',c],['duplicate',b]]){
  const sub=join(dir,name);mkdirSync(sub);
  for(const [i,target] of [[1,a],[2,last]]){
   const path=join(sub,`x-0000${i}-of-00002.gguf`);
   symlinkSync(target,path);items.push({kind:'model',path});
  }
 }
 assert.equal(desktopModels(items).length,2);
 // A paginated/filtered listing may contain only one alias from each set.
 assert.equal(desktopModels(items.filter((_,i)=>i%2===0)).length,2);
});

test('non-GGUF inputs keep their native preparation path', async t => {
  const { dir } = files(t);
  const path = join(dir, 'fresh.mix');
  writeFileSync(path, 'mock');
  assert.deepEqual(await previewDesktopModel(path, file => ({ file })), { path, preview: { file: path } });
});

test('local GGUF uses only the selected file, a loopback server and a dedicated chat selection', async t => {
  const { createGlimmerLauncher } = await import('../server/glimmer-launcher.mjs');
  const { createModelProviders } = await import('../server/model-providers.mjs');
  const { readFileSync } = await import('node:fs');
  const { dir, add } = files(t);
  const modelPath = add('custom build.gguf', 'not-in-any-catalog', { context: 512 });
  assert.equal(desktopModels([{ kind: 'model', path: modelPath }])[0].engine, 'llama');
  const modelProviders = createModelProviders({ directory: dir });
  const bin = join(dir, 'mock-server');
  writeFileSync(bin, `#!/usr/bin/env node
const args = process.argv;
if(process.argv.includes('--help')) { console.log('--device --split-mode --gpu-layers --tensor-split --fit --lazy-mode');process.exit(0); }
if(process.argv.includes('--list-devices')) { console.log('  ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 15000 MiB free)');process.exit(0); }
console.error('load_tensors: offloaded 49/49 layers to GPU');
console.error('load_tensors: ROCm0 model buffer size = 5.00 MiB');

const get = flag => args[args.indexOf(flag)+1];
if (get('--model') !== ${JSON.stringify(modelPath)} || get('--host') !== '127.0.0.1' ||
    args.includes('--dflash-model') || get('--ctx-size') !== '512') process.exit(3);
require('node:http').createServer((req,res) => {
  if(req.url === '/props') return res.end(JSON.stringify({model_alias:get('--alias'),default_generation_settings:{n_ctx:384}}));
  if(req.url !== '/v1/models') return res.writeHead(404).end();
  res.end(JSON.stringify({data:[{id:get('--alias')}]}));
}).listen(+get('--port'),get('--host'));
`, { mode: 0o755 });
  const launcher = createGlimmerLauncher({ modelProviders, dataDir: dir, llamaBin: bin });
  t.after(() => launcher.stop());
  const config = { backend: 'auto', modelPath, ctx: 512, port: 0 };
  const live = await launcher.start(config);
  assert.equal(live.live.backend, 'llama-server');
  assert.deepEqual(live.live.gpu_offload,{offloaded:49,total:49,devices:['ROCm0'],evidence:'server-load-log'});
  assert.equal(live.activeConfig.modelPath, modelPath);
  assert.equal(modelProviders.resolve(live.chatSelection).model.contextMax, 384);
  assert.equal(live.live.context_evidence,'server-reported');
  assert.equal(live.live.requested_ctx,512);
  assert.equal((await launcher.status()).live.max_ctx,384);
  const reused=await launcher.start({...config,reuseIfRunning:true});
  assert.equal(reused.managedPid,live.managedPid);
  await assert.rejects(launcher.start({ ...config, modelPath: join(dir, 'missing.gguf') }));
  const damaged=join(dir,'damaged.gguf');writeFileSync(damaged,'not a GGUF');
  await assert.rejects(launcher.start({ ...config, modelPath: damaged }),/GGUF/);
  await assert.rejects(launcher.start({ ...config, ctx:1024 }),/context/i);
  const split=add('orphan-00001-of-00002.gguf','newarch',{splitCount:2,splitNo:0});
  await assert.rejects(launcher.start({ ...config, modelPath:split }),/shard/);
  assert.equal((await launcher.status()).managedPid, live.managedPid);
  assert.equal((await launcher.stop()).running, false);
  writeFileSync(bin, '#!/bin/sh\necho missing-tensor >&2\nexit 1\n');
  await assert.rejects(launcher.start(config), /missing-tensor/);
  assert.match(readFileSync(join(dir, 'model-load.log'), 'utf8'), /missing-tensor/);
});

test('Heretic desktop profile checks the selected pack and only requires the chosen drafter', async t => {
  const { mkdirSync, readFileSync, truncateSync } = await import('node:fs');
  const { swiftLaunch } = await import('../server/swift-desktop.mjs');
  const { dir } = files(t);
  const modelPath = join(dir, 'heretic-iq3xxs', 'heretic-iq3xxs-trunk40.gguf');
  const put = path => {
    mkdirSync(join(dir, path, '..'), { recursive: true });
    writeFileSync(join(dir, path), 'fixture');
  };
  put('heretic-iq3xxs/pack-heretic-iq3xxs/native_experts.txt');
  nativeGgufFixture(modelPath, 'swift');
  assert.equal((await previewDesktopModel(modelPath, noImport)).localModel.engine, 'llama');
  truncateSync(modelPath, 15051128064); // sparse, no weights
  assert.equal((await previewDesktopModel(modelPath, noImport)).localModel.engine, 'swift');
  const launch = preset => swiftLaunch(dir, { modelPath, preset });
  assert.throws(() => launch('ja'), /dflash2-agent-q4/);
  assert.throws(() => launch('unknown'), /Unknown Swift/);
  for (const file of ['build-linux-gfx1101-q4lite/strata', 'terminal/serve/server.py',
    'qwen4-mix-s/Qwen4-35B-A3B-PLE-Q8_0.gguf', 'heretic-iq3xxs/expert-profile-swift-heretic.bin',
    ...['index.txt', 'dense.bin', 'tokenizer/vocab.json', 'tokenizer/merges.txt'].map(f => 'heretic-iq3xxs/pack-heretic-iq3xxs/' + f)]) put(file);
  chmodSync(join(dir, 'build-linux-gfx1101-q4lite/strata'), 0o755);
  assert.throws(() => launch('off'), /pack が一致しません/);
  writeFileSync(join(dir, 'heretic-iq3xxs/pack-heretic-iq3xxs/native_experts.txt'),
    '# absolute offsets in heretic-iq3xxs-trunk40.gguf,');
  for (const preset of ['off', 'ja', 'code']) {
    if (preset === 'ja') { put('heretic-iq3xxs/draft_vocab_ja_code_95k.bin'); put('heretic-iq3xxs/dflash2-agent-q4.df2p'); }
    if (preset === 'code') put('heretic-iq3xxs/dflash2-q8.df2p');
    const plan = launch(preset);
    t.after(plan.cleanup);
    const { args } = JSON.parse(readFileSync(plan.args[plan.args.indexOf('--config') + 1]));
    assert.equal(args[args.indexOf('--native') + 1], modelPath);
    assert.equal(args.includes('--draft-model'), preset !== 'off');
    assert.equal(plan.env.STRATA_DRIVE_TEMP, undefined);
    assert.equal(args[args.indexOf('--conversation-spill-mib') + 1], '0');
  }
});

test('two-GPU external route requires real load receipts, not only a ready HTTP endpoint',async t=>{
 const {createGlimmerLauncher}=await import('../server/glimmer-launcher.mjs');
 const {createModelProviders}=await import('../server/model-providers.mjs');
 const {dir,add}=files(t),modelPath=add('future.gguf','future-model',{context:4096});
 const modelProviders=createModelProviders({directory:dir});
 const bin=join(dir,'mock-dual'), mode=join(dir,'partial');
 writeFileSync(bin,`#!/usr/bin/env node
 const args=process.argv,get=k=>args[args.indexOf(k)+1];
 if(args.includes('--help')){console.log('--device --split-mode --gpu-layers --tensor-split --fit');process.exit(0);}
 if(args.includes('--list-devices')){console.log('  ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 15500 MiB free)\\n  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)');process.exit(0);}
 if(get('--device')!=='ROCm0,CUDA0'||get('--split-mode')!=='layer'||get('--gpu-layers')!=='49')process.exit(4);
 let partial=require('node:fs').existsSync(${JSON.stringify(mode)});
 console.error('load_tensors: offloaded '+(partial?'48':'49')+'/49 layers to GPU');console.error('load_tensors: ROCm0 model buffer size = 6.00 MiB');console.error('load_tensors: CUDA0 model buffer size = 5.00 MiB');
 require('node:http').createServer((q,r)=>r.end(JSON.stringify(q.url==='/props'?{model_alias:get('--alias'),default_generation_settings:{n_ctx:512}}:{data:[{id:get('--alias')}]}))).listen(+get('--port'),get('--host'));
 `,{mode:0o755});
 const launcher=createGlimmerLauncher({modelProviders,dataDir:dir,llamaBin:bin});t.after(()=>launcher.stop());
 const cfg={backend:'auto',modelPath,ctx:512,port:0,gpu2:'cuda'};
 writeFileSync(mode,'yes');await assert.rejects(launcher.start(cfg),/did not confirm all layers/);assert.equal(modelProviders.list().connections.length,0);
 rmSync(mode);const ready=await launcher.start(cfg);assert.deepEqual(ready.live.gpu_offload.devices,['ROCm0','CUDA0']);assert.equal(ready.live.gpu_offload.total,49);assert.equal(modelProviders.list().connections.length,1);await launcher.stop();
});

test('folder preflight admits full combined MTP and mmproj-named models by metadata, excludes real auxiliaries',async t=>{
 const {dir,add}=files(t);
 const mtp=add('nano-95b-MTP-Q4.gguf','future_nano');
 const named=add('mmproj-combined-language-model.gguf','newarch');
 add('ordinary-filename.gguf','clip');
 add('plain-name.gguf','qwen4exp',{tensorName:'per_layer_token_embd.weight'});
 const result=await previewDesktopModel(dir,noImport);
 assert.deepEqual(result.choices.map(r=>r.path).sort(),[mtp,named].sort());
});

test('model picker uses role evidence for native containers, not names or empty file suffixes',async t=>{
 const {dir}=files(t),model=join(dir,'vision-language-full.strata'),aux=join(dir,'renamed.strata'),bad=join(dir,'bad.strata');
 const prefix=Buffer.alloc(4096);prefix.write('STRATA\0\x01',0,'latin1');writeFileSync(model,prefix);prefix.writeUInt16LE(3,12);writeFileSync(aux,prefix);writeFileSync(bad,'bad');
 const rows=desktopModels([model,aux,bad].map(path=>({path,kind:'model'})));
 assert.deepEqual(rows.map(r=>r.path),[model]);assert.equal(rows[0].route.evidence,'container-prefix-only');
 const result=await previewDesktopModel(dir,path=>({path}));assert.equal(result.path,model);
});

test('real launcher entry preserves requested external LoRA scale and refuses unsupported native features before replacing a model',async t=>{
 const {createGlimmerLauncher,localStartupTimeoutMs}=await import('../server/glimmer-launcher.mjs');
 const {readFileSync}=await import('node:fs');
 const {dir,add}=files(t),modelPath=add('future.gguf','future-model',{context:4096});
 const adapter=join(dir,'adapter.gguf'),calls=join(dir,'launch-args.json'),bin=join(dir,'mock-external');writeFileSync(adapter,'adapter fixture');
 writeFileSync(bin,`#!/usr/bin/env node
 const args=process.argv;
 if(args.includes('--help')){console.log('--device --split-mode --gpu-layers --lora-scaled');process.exit(0);}
 if(args.includes('--list-devices')){console.log('ROCm0: AMD RX 7800 XT (16384 MiB, 15000 MiB free)');process.exit(0);}
 require('node:fs').writeFileSync(${JSON.stringify(calls)},JSON.stringify(args));
 const get=flag=>args[args.indexOf(flag)+1];
 console.error('load_tensors: offloaded 49/49 layers to GPU');
 console.error('load_tensors: ROCm0 model buffer size = 5 MiB');
 require('node:http').createServer((req,res)=>{if(req.url==='/props')return res.end(JSON.stringify({model_alias:get('--alias'),default_generation_settings:{n_ctx:4096}}));res.end(JSON.stringify({data:[{id:get('--alias')}]}));}).listen(+get('--port'),get('--host'));
 `,{mode:0o755});
 const launcher=createGlimmerLauncher({dataDir:dir,llamaBin:bin});t.after(()=>launcher.stop());
 const config={backend:'llama',modelPath,ctx:4096,port:0,loras:[{path:adapter,scale:0.75}],startupTimeoutMs:5000};
 const result=await launcher.start(config),args=JSON.parse(readFileSync(calls,'utf8'));
 const at=args.indexOf('--lora-scaled');assert.deepEqual(args.slice(at,at+3),['--lora-scaled',adapter,'0.75']);
 assert.deepEqual(result.live.requested_loras,config.loras);
 await assert.rejects(launcher.start({...config,compressedKv:true}),/preserve native/);
 await assert.rejects(launcher.start({...config,dflash2:true}),/DFlash-2/);
 assert.equal((await launcher.status()).managedPid,result.managedPid);
 assert.equal((await launcher.start({...config,reuseIfRunning:true})).managedPid,result.managedPid);
 writeFileSync(adapter,'different adapter');const replaced=await launcher.start({...config,reuseIfRunning:true});assert.notEqual(replaced.managedPid,result.managedPid);
 assert.equal(localStartupTimeoutMs(600000),600000);assert.throws(()=>localStartupTimeoutMs(-1),/timeout/);
});
