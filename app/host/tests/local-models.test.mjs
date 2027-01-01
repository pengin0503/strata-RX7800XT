import { ROOMY_HOST } from './helpers/hardware.mjs';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync, symlinkSync, utimesSync } from 'node:fs';
import fs from 'node:fs';
import { syncBuiltinESMExports } from 'node:module';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { createServer } from 'node:net';
import { readGGUF } from '../server/gguf.mjs';
import { browseLocalModels, inspectGgufSet, inspectLocalModel, createLocalModels, createFileReadinessProbe } from '../server/local-models.mjs';
import { ggufFixture } from './helpers/local-gguf.mjs';
const cwd=fileURLToPath(new URL('..',import.meta.url)),pause=ms=>new Promise(r=>setTimeout(r,ms));
function fixture(t){const root=mkdtempSync(join(tmpdir(),'strata-local-model-'));t.after(()=>rmSync(root,{recursive:true,force:true}));return root;}
function writeRawGGUF(file,{version=3,entries=[],tensors=[],payloadBytes=64}={}){
 const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
 const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
 const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);
 const scalar=(type,value)=>type===8?str(value):type===9?(Array.isArray(value)?Buffer.concat([u32(8),u64(value.length),...value.map(str)]):Buffer.concat([u32(value.elem),u64(value.values.length),...value.values.map(u32)])):u32(value);
 const header=Buffer.concat([
  Buffer.from('GGUF'),u32(version),u64(tensors.length),u64(entries.length),
  ...entries.map(([key,type,value])=>Buffer.concat([str(key),u32(type),scalar(type,value)])),
  ...tensors.map(({name='test.weight',dims=[16],type=0,offset=0})=>Buffer.concat([str(name),u32(dims.length),...dims.map(u64),u32(type),u64(offset)])),
 ]);
 const alignment=entries.find(([key])=>key==='general.alignment')?.[2] ?? 32;
 const pad=Buffer.alloc((alignment-header.length%alignment)%alignment);
 const bytes=Buffer.concat([header,pad,Buffer.alloc(payloadBytes)]);
 writeFileSync(file,bytes);
 return bytes;
}

test('bounded reader gets real metadata and rejects fake extensions, partial tensors, unsupported versions and duplicate metadata',t=>{
 const root=fixture(t),file=join(root,'huihui.gguf');ggufFixture(file,{version:2});const info=readGGUF(file);assert.equal(info.metadata['general.architecture'],'qwen3next');assert.equal(info.metadata['tokenizer.ggml.tokens'].count,1);assert.equal(info.parameters,16);
 const preview=inspectLocalModel(file);assert.equal(preview.variant.quant,'Q4_K_M');assert.equal(preview.variant.contextMax,32768);assert.equal(preview.variant.layerCount,48);assert.equal(preview.variant.experts,128);assert.equal(preview.variant.kvKbPerToken,12);assert.equal(preview.variant.family,'Local models');
 assert.throws(()=>inspectLocalModel(root),/\.gguf|folder/);writeFileSync(file,'not a model');assert.throws(()=>inspectLocalModel(file),/truncated|not a GGUF/);
 ggufFixture(file,{truncate:10});assert.throws(()=>readGGUF(file),/incomplete/);
 ggufFixture(file,{version:1});assert.throws(()=>readGGUF(file),/version/);
 ggufFixture(file,{extra:[['general.name',8,'duplicate']]});assert.throws(()=>readGGUF(file),/duplicate/);
 ggufFixture(file,{tensorCount:0});assert.throws(()=>inspectLocalModel(file),/missing tensors/);
 ggufFixture(file,{context:512});assert.equal(inspectLocalModel(file).variant.contextMax,512);
 ggufFixture(file,{context:2097152});assert.equal(inspectLocalModel(file).variant.contextMax,2097152);
 const mmproj=join(root,'mmproj-model-f16.gguf');ggufFixture(mmproj,{arch:'clip'});assert.throws(()=>inspectLocalModel(mmproj),/mmproj/);
 const full=join(root,'mmproj-named-full-mtp.gguf');ggufFixture(full);assert.equal(inspectLocalModel(full).variant.local.architecture,'qwen3next');
 const adapter=join(root,'lora.gguf');writeRawGGUF(adapter,{entries:[['general.architecture',8,'llama'],['general.type',8,'adapter']],tensors:[{dims:[16],type:0,offset:0}]});assert.throws(()=>inspectLocalModel(adapter),/adapter/);
 const oversized=Buffer.alloc(24);oversized.write('GGUF');oversized.writeUInt32LE(3,4);oversized.writeBigUInt64LE(2n**63n,8);writeFileSync(file,oversized);assert.throws(()=>readGGUF(file),/unsupported integer/);
});

test('GGUF identity keys reject empty and invalid UTF-8 before assigning tensor roles',t=>{
 const root=fixture(t),file=join(root,'identity.gguf');
 writeRawGGUF(file,{entries:[['',8,'bad']],tensors:[{dims:[16],type:0}]});
 assert.throws(()=>readGGUF(file),/invalid|empty/i);
 const raw=writeRawGGUF(file,{tensors:[{name:'invalid.weight',dims:[16],type:0}]});
 raw[raw.indexOf('invalid.weight')]=255;writeFileSync(file,raw);
 assert.throws(()=>readGGUF(file),/UTF-8|invalid/i);
 writeRawGGUF(file,{tensors:[{name:'',dims:[16],type:0}]});
 assert.throws(()=>readGGUF(file),/invalid|empty/i);
});

test('ordinary ordered GGUF directories allocate no sortable extent storage',t=>{
 const root=fixture(t),file=join(root,'ordered.gguf');
 writeRawGGUF(file,{tensors:[{name:'a',dims:[8],type:0,offset:0},{name:'b',dims:[8],type:0,offset:32}]});
 const Saved=globalThis.Float64Array;
 let allocations=0;
 globalThis.Float64Array=class extends Saved{constructor(...args){super(...args);allocations++;}};
 try {assert.equal(readGGUF(file).tensorCount,2);assert.equal(allocations,0);}
 finally{globalThis.Float64Array=Saved;}
});

test('portable intake recognizes rank eight and non-power-of-two GGUF alignment without broadening native execution admission',t=>{
 const root=fixture(t),file=join(root,'portable.gguf');
 for(const version of [2,3]){
  writeRawGGUF(file,{version,entries:[['general.alignment',4,24]],tensors:[{dims:[16,1,1,1,1,1,1,1],type:0,offset:0}]});
  assert.equal(readGGUF(file).parameters,16);
 }
 writeRawGGUF(file,{tensors:[{dims:[16,1,1,1,1,1,1,1,1],type:0,offset:0}]});
 assert.throws(()=>readGGUF(file),/dimension|rank/i);
});

test('choosing any shard finds the first, validates every shard and catches missing or mismatched sets',t=>{
 const root=fixture(t),first=join(root,'Orca-00001-of-00002.gguf'),second=join(root,'Orca-00002-of-00002.gguf');
 ggufFixture(first,{splitNo:0,splitCount:2,tensorName:'a.weight'});ggufFixture(second,{splitNo:1,splitCount:2,tensorName:'b.weight'});
 const model=inspectLocalModel(second);assert.equal(model.variant.local.shards,2);assert.ok(model.variant.local.path.endsWith('00001-of-00002.gguf'));assert.equal(model.variant.source.bytes,statSync(first).size+statSync(second).size);
 for (const splitTotal of [null, 1]) {
   ggufFixture(second,{splitNo:1,splitCount:2,splitTotal});
   // The next same-size rewrite must have a distinct file stamp even within one clock tick.
   utimesSync(second, 1, splitTotal ?? 2);
   assert.equal(inspectLocalModel(second).variant.local.shards,2);
 }
 ggufFixture(second,{splitNo:1,splitCount:2,splitTotal:3});
 assert.throws(()=>inspectLocalModel(first),/matching set/);
 ggufFixture(second,{splitNo:1,splitCount:2,tensorName:'a.weight'});
 assert.throws(()=>inspectLocalModel(first),/duplicate tensor/);
 ggufFixture(first,{splitNo:0,splitCount:2,splitTotal:3});
 ggufFixture(second,{splitNo:1,splitCount:2,splitTotal:null});
 assert.throws(()=>inspectLocalModel(first),/missing tensors/);
 ggufFixture(first,{splitNo:0,splitCount:2});
 rmSync(second);assert.throws(()=>inspectLocalModel(first),/Keep every shard/);
 ggufFixture(second,{splitNo:0,splitCount:2,tensorName:'b.weight'});assert.throws(()=>inspectLocalModel(first),/matching set/);
 ggufFixture(second,{splitNo:1,splitCount:2,arch:'llama'});assert.throws(()=>inspectLocalModel(first),/different architectures/);
 rmSync(first);assert.throws(()=>inspectLocalModel(second),/first shard/);
});

test('missing or aliased GGUF siblings fail before any header reads',t=>{
 const root=fixture(t),first=join(root,'x-00001-of-00003.gguf'),second=join(root,'x-00002-of-00003.gguf'),third=join(root,'x-00003-of-00003.gguf');
 ggufFixture(first,{splitNo:0,splitCount:3,tensorName:'a.weight'});
 ggufFixture(second,{splitNo:1,splitCount:3,tensorName:'b.weight'});
 let reads=0;const original=fs.readSync;fs.readSync=(...a)=>{reads++;return original(...a);};syncBuiltinESMExports();
 try {
  assert.throws(()=>inspectGgufSet(first),/shard/i);assert.equal(reads,0);
  fs.linkSync(second,third);
  assert.throws(()=>inspectGgufSet(first),/duplicate.*shard/i);assert.equal(reads,0);
 } finally{fs.readSync=original;syncBuiltinESMExports();}
});

test('warm model-set inspection reuses only unchanged descriptor identities', t => {
 const root=fixture(t), first=join(root,'set-00001-of-00002.gguf'), second=join(root,'set-00002-of-00002.gguf');
 ggufFixture(first,{splitNo:0,splitCount:2,tensorName:'a.weight'});
 ggufFixture(second,{splitNo:1,splitCount:2,tensorName:'b.weight'});
 let reads=0;
 const original=fs.readSync;
 fs.readSync=(...args)=>{reads++;return original(...args);};
 syncBuiltinESMExports();
 try {
  const cold=inspectGgufSet(first); assert.ok(reads>0);
  const coldReads=reads;
  const warm=inspectGgufSet(second);
  assert.equal(reads,coldReads);
  assert.deepEqual(warm.files,cold.files);
  warm.m['general.name']='mutated caller';
  assert.notEqual(inspectGgufSet(first).m['general.name'],'mutated caller');
  const old=statSync(second), replaced=join(root,'replacement.gguf');
  ggufFixture(replaced,{splitNo:1,splitCount:2,tensorName:'a.weight'});
  assert.equal(statSync(replaced).size,old.size);
  utimesSync(replaced,old.atime,old.mtime);
  renameSync(replaced,second);
  assert.throws(()=>inspectGgufSet(first),/duplicate tensor/);
  assert.ok(reads>coldReads);
 } finally {fs.readSync=original;syncBuiltinESMExports();}
});

test('split symlink aliases retain the requested set and invalidate if a shard is retargeted',t=>{
 const root=fixture(t),dir=join(root,'alias');mkdirSync(dir);
 const a=join(root,'blob-a'), b=join(root,'blob-b'), other=join(root,'blob-c');
 ggufFixture(a,{splitNo:0,splitCount:2,tensorName:'a.weight'});
 ggufFixture(b,{splitNo:1,splitCount:2,tensorName:'b.weight'});
 ggufFixture(other,{splitNo:1,splitCount:2,tensorName:'a.weight'});
 const one=join(dir,'x-00001-of-00002.gguf'),two=join(dir,'x-00002-of-00002.gguf');
 symlinkSync(a,one);symlinkSync(b,two);
 const preview=inspectLocalModel(two);
 assert.equal(preview.variant.local.shards,2);
 assert.equal(preview.variant.local.path,one); // loader can discover siblings by alias
 assert.deepEqual(preview.variant.local.files.map(f=>f.path),[a,b]);
 const service=createLocalModels(join(root,'data'));service.add(preview);
 assert.ok(service.ready(service.list()[0]));
 rmSync(two);symlinkSync(other,two);
 assert.equal(service.ready(service.list()[0]),false);
 assert.throws(()=>inspectLocalModel(one),/duplicate tensor/);
});

test('metadata-only unpadded first shard does not require tensor padding',t=>{
 const root=fixture(t),first=join(root,'new-00001-of-00002.gguf'),second=join(root,'new-00002-of-00002.gguf');
 ggufFixture(first,{splitNo:0,splitCount:2,splitTotal:1,tensorCount:0});
 ggufFixture(second,{splitNo:1,splitCount:2,splitTotal:1});
 // This fixture ends in an integer followed by alignment padding; removing
 // one byte leaves its declared metadata complete but its tensor offset past EOF.
 const bytes=readFileSync(first);
 assert.equal(bytes.length%32,0);
 writeFileSync(first,bytes.subarray(0,bytes.length-1));
 assert.equal(inspectGgufSet(second).files.length,2);
});

test('folder browsing shows only folders/GGUFs; reference persistence, deduplication and removal preserve original weights',t=>{
 const root=fixture(t),file=join(root,'Orca.gguf');mkdirSync(join(root,'subfolder'));writeFileSync(join(root,'private.txt'),'keep');writeFileSync(join(root,'.hidden.gguf'),'ignore');const bytes=ggufFixture(file);
 const listing=browseLocalModels(root);assert.deepEqual(listing.entries.map(e=>e.name),['subfolder','Orca.gguf']);
 const service=createLocalModels(join(root,'data')),preview=inspectLocalModel(file);service.add(preview);service.add(preview);assert.equal(service.list().length,1);assert.equal(service.ready(service.list()[0]),true);
 const restarted=createLocalModels(join(root,'data'));assert.equal(restarted.list()[0].id,preview.variant.id);
 renameSync(file,join(root,'moved.gguf'));assert.equal(restarted.ready(restarted.list()[0]),false);renameSync(join(root,'moved.gguf'),file);
 restarted.remove(preview.variant.id);assert.deepEqual(readFileSync(file),bytes);assert.equal(readFileSync(join(root,'private.txt'),'utf8'),'keep');
});

test('native library uses the exact imported path and keeps its reference across directory changes',t=>{
 const root=fixture(t),file=join(root,'real-path.gguf');ggufFixture(file);const next=join(root,'next');mkdirSync(next);
 const result=spawnSync(process.execPath,['--input-type=module','-e',`
 import assert from 'node:assert/strict';import fs from 'node:fs';
 const catalog=await import('./server/catalog.mjs'),local=await import('./server/local-models.mjs'),models=await import('./server/models.mjs'),store=await import('./server/store.mjs');
 const preview=local.inspectLocalModel(${JSON.stringify(file)});catalog.localModels.add(preview);models.localModelAdded();
 const v=catalog.variant(preview.variant.id);assert.equal(models.pathFor(v),v.local.path);assert.ok(models.isOnDisk(v.id));assert.equal(models.library().variants.find(row=>row.id===v.id).state,'installed');
 store.changeModelsDirectory(${JSON.stringify(next)});models.init({send(){}});assert.ok(models.isOnDisk(v.id));
 models.remove(v.id);assert.equal(catalog.variant(v.id),null);assert.ok(fs.existsSync(${JSON.stringify(file)}));
 `],{cwd,env:{...process.env,STRATA_HOME:join(root,'host'),STRATA_MODELS_DIR:join(root,'host','models'),STRATA_REAL_ENGINE:'1'},encoding:'utf8'});assert.equal(result.status,0,result.stderr);
});

async function freePort(){const server=createServer();await new Promise(r=>server.listen(0,'127.0.0.1',r));const port=server.address().port;await new Promise(r=>server.close(r));return port;}
test('HTTP import leaves the running model intact, loads through normal controls, protects active references and preserves files on removal',{timeout:30000},async t=>{
 const root=fixture(t),home=join(root,'host'),file=join(root,'huihui-Orca.gguf');mkdirSync(join(home,'data'),{recursive:true});ggufFixture(file);
 writeFileSync(join(home,'data','state.json'),JSON.stringify({setup:{complete:true,step:4,flowVersion:2},installed:{'qwen38-q4_k_m':{simulated:true}},loaded:'qwen38-q4_k_m'}));
 const port=await freePort(),base=`http://127.0.0.1:${port}`,host=spawn(process.execPath,['server/index.mjs'],{cwd,env:{...process.env,STRATA_HOME:home,STRATA_MODELS_DIR:join(home,'models'),STRATA_REAL_ENGINE:'0',STRATA_TEST_HARDWARE:ROOMY_HOST,STRATA_PORT:String(port),STRATA_BIND:'127.0.0.1'},stdio:'ignore'});
 async function call(path,body,method){const response=await fetch(base+path,{method:method??(body===undefined?'GET':'POST'),headers:{'content-type':'application/json'},body:body===undefined?undefined:JSON.stringify(body)});return {status:response.status,body:await response.json()};}
 try {
 let ready=false;for(let i=0;i<100;i++){try{ready=(await call('/api/runtime')).status===200;if(ready)break;}catch{}await pause(100);}assert.ok(ready);
 const original=(await call('/api/runtime')).body.defaultId;
 assert.equal((await call('/api/local-models/inspect',{path:join(root,'missing.gguf')})).status,400);
 const added=await call('/api/local-models',{path:file,name:'My huihui version'});assert.equal(added.status,200,JSON.stringify(added.body));const id=added.body.variantId;
 assert.equal((await call('/api/runtime')).body.defaultId,original);assert.equal((await call('/api/local-models',{path:file})).body.variantId,id);
 const engine=(await call('/api/engine')).body,hardware=(await call('/api/hardware')).body;
 const config={beginner:{...engine.beginner,contextLength:'32k'},expert:engine.expert.map(p=>({id:p.id,value:p.id==='ctx.length'?'32K':p.value})),extra:{headroom:'shared'}};
 const loaded=await call('/api/runtime/load',{variantId:id,gpuIds:hardware.gpus.map(g=>g.id??`${g.vendor}:${g.index}`),config});assert.equal(loaded.status,200,JSON.stringify(loaded.body));assert.equal(loaded.body.state.instances.length,1);
 assert.equal((await call(`/api/models/${id}`,undefined,'DELETE')).status,409);
 ggufFixture(file,{name:'Changed metadata'});assert.equal((await call('/api/local-models',{path:file})).status,409);
 await call(`/api/runtime/${loaded.body.instance.id}/unload`,{});
 const reconnected=await call('/api/local-models',{path:file});assert.equal(reconnected.status,200);assert.equal(reconnected.body.variantId,id);
 assert.equal((await call(`/api/models/${id}`,undefined,'DELETE')).status,200);assert.ok(readFileSync(file).length>0);assert.equal((await call('/api/models')).body.variants.some(v=>v.id===id),false);
 assert.equal((await call('/api/runtime')).body.instances.length,0);
 } finally {host.kill('SIGTERM');await new Promise(r=>host.once('exit',r));}
});
test('the Flash-Next family\'s own architecture (qwen4exp) is accepted by the importer, not sent to llama-server (#4726)',t=>{
 const root=fixture(t),file=join(root,'flash-next.gguf');
 ggufFixture(file,{arch:'qwen4exp'});
 const info=inspectLocalModel(file);
 assert.equal(info.variant.local.architecture,'qwen4exp');
});

test('arbitrary and missing GGUF architectures, optional metadata, and missing tokenizer import without error',t=>{
 const root=fixture(t);
 for(const arch of ['deepseek2','mistral','custom_arch']){
  const file=join(root,`${arch}.gguf`);
  ggufFixture(file,{arch});
  const preview=inspectLocalModel(file);
  assert.equal(preview.variant.local.architecture,arch);
 }
 const minimal=join(root,'minimal-no-arch-no-tok.gguf');
 writeRawGGUF(minimal,{
  version:4,
  entries:[['general.name',8,'Minimal Custom Model']],
  tensors:[{name:'w.weight',dims:[32],type:39,offset:0}],
  payloadBytes:128,
 });
 const preview=inspectLocalModel(minimal);
 assert.equal(preview.variant.local.architecture,'custom');
 assert.equal(preview.variant.contextMax,32768);
 assert.equal(preview.variant.layerCount,1);
 assert.equal(preview.variant.name,'Minimal Custom Model');
});

test('unknown GGML tensor type ID (e.g. 99) and newer tensor types import without throwing',t=>{
 const root=fixture(t);
 const unknownFile=join(root,'future-quant-99.gguf');
 writeRawGGUF(unknownFile,{
  entries:[['general.architecture',8,'custom_arch'],['general.name',8,'Future Quant 99']],
  tensors:[{name:'blk.0.ffn_down.weight',dims:[64],type:99,offset:0}],
  payloadBytes:256,
 });
 const info=readGGUF(unknownFile);
 assert.equal(info.tensorCount,1);
 assert.deepEqual(info.unknownTypes,[99]);
 const preview=inspectLocalModel(unknownFile);
 assert.equal(preview.variant.local.architecture,'custom_arch');

 const modernFile=join(root,'modern-quants.gguf');
 writeRawGGUF(modernFile,{
  entries:[['general.architecture',8,'deepseek2']],
  tensors:[
   {name:'t.tq1',dims:[256],type:34,offset:0},
   {name:'t.tq2',dims:[256],type:35,offset:64},
   {name:'t.mxfp4',dims:[32],type:39,offset:160},
   {name:'t.fp8',dims:[16],type:43,offset:192},
  ],
  payloadBytes:512,
 });
 const modernInfo=readGGUF(modernFile);
 assert.deepEqual(modernInfo.unknownTypes,[]);
 assert.equal(modernInfo.tensorCount,4);
});

test('picker rejects overlapping tensor extents, accepts valid reverse directory order',t=>{
 const root=fixture(t),file=join(root,'ordered.gguf');
 const a={name:'a',dims:[16],type:0,offset:0},b={name:'b',dims:[8],type:0,offset:32};
 writeRawGGUF(file,{tensors:[a,b],payloadBytes:128});
 assert.throws(()=>readGGUF(file),/overlap/);
 writeRawGGUF(file,{tensors:[{...b,offset:64},a],payloadBytes:96});
 assert.equal(readGGUF(file).tensorCount,2);
 writeRawGGUF(file,{tensors:[a,{...b,type:250}],payloadBytes:128});
 assert.throws(()=>readGGUF(file),/overlap/);
});

test('per-layer attention geometry is bounded and estimates hybrid KV from actual layers',t=>{
 const root=fixture(t),file=join(root,'hybrid.gguf');
 const arr=values=>({elem:4,values});
 const entries=[
  ['general.architecture',8,'hybrid'],['hybrid.block_count',4,4],['hybrid.embedding_length',4,1024],
  ['hybrid.attention.head_count',9,arr([16,0,8,8])],
  ['hybrid.attention.head_count_kv',9,arr([4,0,2,2])],
  ['hybrid.attention.key_length',9,arr([64,0,128,64])],
  ['hybrid.attention.value_length',9,arr([64,0,64,64])],
 ];
 writeRawGGUF(file,{entries,tensors:[{dims:[16],type:0}],payloadBytes:64});
 const preview=inspectLocalModel(file);
 assert.equal(preview.variant.layerCount,4);
 assert.equal(preview.variant.kvKbPerToken,1.125);
 assert.ok(preview.warnings.some(w=>/recurrent/i.test(w)));
 const model=inspectGgufSet(file);model.m['hybrid.attention.head_count'].values[0]=999;
 assert.equal(inspectGgufSet(file).m['hybrid.attention.head_count'].values[0],16);
 entries[3][2]=arr([16,8]); // does not describe all four layers
 // Header padding can leave the file length and a coarse timestamp unchanged.
 writeRawGGUF(file,{entries,tensors:[{dims:[16],type:0}],payloadBytes:64});
 utimesSync(file, 1, 1);
 assert.throws(()=>inspectLocalModel(file),/head_count/);
});

test('wire IDs and model file-type labels are separate for new quantizations',t=>{
 const root=fixture(t);
 for(const [wireId,fileType,width,bytes,label] of [[40,39,64,36,'NVFP4'],[41,40,128,18,'Q1_0'],[42,41,64,18,'Q2_0'],[43,42,1,1,'F8_E4M3'],[34,36,256,54,'TQ1_0'],[35,37,256,66,'TQ2_0']]){
  const file=join(root,label+'.gguf');
  const entries=[['general.architecture',8,'custom'],['general.file_type',4,fileType]];
  writeRawGGUF(file,{entries,tensors:[{dims:[width],type:wireId}],payloadBytes:bytes});
  assert.deepEqual(readGGUF(file).unknownTypes,[]);
  assert.equal(inspectLocalModel(file).variant.quant,label);
  writeRawGGUF(file,{entries,tensors:[{dims:[width],type:wireId}],payloadBytes:bytes-1});
  assert.throws(()=>readGGUF(file),/incomplete/);
 }
 // Retired interleaved runtime types do not invent a known on-disk layout.
 const removed=join(root,'legacy.gguf');
 writeRawGGUF(removed,{tensors:[{dims:[32],type:31}],payloadBytes:18});
 assert.deepEqual(readGGUF(removed).unknownTypes,[31]);
});

test('opaque native artifacts bind the descriptor identity without reading payload',t=>{
 const root=fixture(t),file=join(root,'custom.strata');
 const bytes=Buffer.concat([Buffer.from([0x53,0x54,0x52,0x41,0x54,0x41,0,1]),Buffer.alloc(56)]);
 writeFileSync(file,bytes);
 const {variant}=inspectLocalModel(file);
 assert.equal(typeof variant.local.files[0].identity,'string');
 const models=createLocalModels(root);models.add({variant});assert.equal(models.ready(variant),true);
 const replacement=join(root,'next');writeFileSync(replacement,bytes);
 const old=statSync(file);utimesSync(replacement,old.atime,old.mtime);renameSync(replacement,file);
 assert.equal(models.ready(variant),false);
});

test('.mix files are listed in browseLocalModels and accepted by inspectLocalModel',t=>{
 const root=fixture(t),mixFile=join(root,'Qwen4-35B-A3B-mix-s.mix');
 const payload=Buffer.alloc(256,0x4d);
 payload.write('SMIX\x00\x01',0,'latin1');
 writeFileSync(mixFile,payload);
 const listing=browseLocalModels(root);
 assert.deepEqual(listing.entries.map(e=>e.name),['Qwen4-35B-A3B-mix-s.mix']);
 assert.equal(listing.entries[0].kind,'model');
 const preview=inspectLocalModel(mixFile);
 assert.equal(preview.variant.quant,'MIX');
 assert.equal(preview.variant.local.architecture,'mix');
 assert.equal(preview.variant.local.path,mixFile);
 assert.deepEqual(preview.files,['Qwen4-35B-A3B-mix-s.mix']);
});

test('GGUF layer wire ledger is per-shard, complete and copied from cache',t=>{
 const root=fixture(t), f=join(root,'ledger.gguf');
 writeRawGGUF(f,{entries:[['general.architecture',8,'test'],['test.block_count',4,2]],tensors:[{name:'blk.0.a.weight',dims:[32],type:0,offset:0},{name:'blk.1.b.weight',dims:[16],type:0,offset:128},{name:'output.weight',dims:[16],type:0,offset:192}],payloadBytes:256});
 const cold=inspectGgufSet(f);assert.equal(cold.knownWire,true);assert.deepEqual(cold.layerWireBytes,[128,64]);assert.equal(cold.otherWireBytes,64);cold.layerWireBytes[0]=1;
 assert.deepEqual(inspectGgufSet(f).layerWireBytes,[128,64]);
 writeRawGGUF(f,{entries:[['general.architecture',8,'test'],['test.block_count',4,2]],tensors:[{name:'blk.0.a.weight',dims:[16],type:255,offset:0},{name:'blk.1.b.weight',dims:[16],type:0,offset:32}],payloadBytes:96});
 assert.equal(inspectGgufSet(f).knownWire,false);
});

test('GGUF scratch buffers expose only initialized bytes on short reads',t=>{
 const root=fixture(t),file=join(root,'short-read.gguf');ggufFixture(file);
 const actual=readGGUF(file), original=fs.readSync;
 fs.readSync=(fd,b,offset,n,position)=>original(fd,b,offset,Math.min(n,7),position);syncBuiltinESMExports();
 try {assert.deepEqual(readGGUF(file),actual);} finally {fs.readSync=original;syncBuiltinESMExports();}
});

test('local registry follows external edits, avoids overwriting corrupt references and retains last valid snapshot',t=>{
 const root=fixture(t),data=join(root,'data'),a=join(root,'a.gguf'),b=join(root,'b.gguf');
 ggufFixture(a);ggufFixture(b);const one=createLocalModels(data),two=createLocalModels(data);
 one.add(inspectLocalModel(a));assert.equal(two.list().length,1);
 two.add(inspectLocalModel(b));assert.equal(one.list().length,2);
 const file=join(data,'local-models.json');writeFileSync(file,'broken');
 assert.equal(one.list().length,2);assert.throws(()=>one.remove(one.list()[0].id),/cannot be updated|invalid/);
 assert.equal(readFileSync(file,'utf8'),'broken');
});

test('general.alignment must be an integer metadata wire type',t=>{
 const root=fixture(t),file=join(root,'alignment.gguf');
 // 32.0 encoded as IEEE754 FP32, not a GGUF integer field.
 const raw=writeRawGGUF(file,{entries:[['general.alignment',4,32]],tensors:[{dims:[16],type:0}]});
 const offset=raw.indexOf('general.alignment')+'general.alignment'.length;
 raw.writeUInt32LE(6,offset);raw.writeFloatLE(32,offset+4);writeFileSync(file,raw);
 assert.throws(()=>readGGUF(file),/alignment/i);
});

test('ordinary alias to a named split shard discovers all members and invalidates when retargeted',t=>{
 const root=fixture(t),one=join(root,'m-00001-of-00002.gguf'),two=join(root,'m-00002-of-00002.gguf'),alias=join(root,'selected.gguf');
 ggufFixture(one,{splitNo:0,splitCount:2,tensorName:'a.weight'});ggufFixture(two,{splitNo:1,splitCount:2,tensorName:'b.weight'});
 symlinkSync(two,alias);
 const preview=inspectLocalModel(alias); assert.equal(preview.variant.local.shards,2);assert.equal(preview.variant.local.path,one);
 const refs=createLocalModels(join(root,'data'));refs.add(preview);assert.equal(refs.ready(refs.list()[0]),true);
 rmSync(alias);symlinkSync(one,alias);assert.equal(refs.ready(refs.list()[0]),false);
});

test('readiness scan reuses shared backing and alias probes but independent launch readiness rechecks',t=>{
 const root=fixture(t),file=join(root,'model.gguf'),alias=join(root,'alias.gguf');
 ggufFixture(file);symlinkSync(file,alias);
 const a=inspectLocalModel(alias).variant,b=inspectLocalModel(file).variant, service=createLocalModels(join(root,'data'));
 let stats=0,aliases=0;
 const probe=createFileReadinessProbe({stat:(...args)=>{stats++;return statSync(...args)},realpath:p=>{aliases++;return fs.realpathSync(p)}});
 assert.equal(service.ready(a,probe),true); assert.equal(service.ready(b,probe),true);
 assert.equal(stats,1); assert.ok(aliases<=1);
 writeFileSync(file,'changed');assert.equal(service.ready(a),false);
});

test('directory pagination cannot hide arbitrary model filenames or miscount onboarding inventory',t=>{
 const root=fixture(t);
 for(let i=0;i<1002;i++)writeFileSync(join(root,'model-'+String(i).padStart(4,'0')+'.gguf'),'fixture');
 const first=browseLocalModels(root),second=browseLocalModels(root,{offset:first.nextOffset});
 assert.equal(first.entries.length,1000);assert.equal(first.totalModels,1002);
 assert.deepEqual(second.entries.map(e=>e.name),['model-1000.gguf','model-1001.gguf']);assert.equal(second.truncated,false);
 const search=browseLocalModels(root,{query:'1001'});
 assert.equal(search.totalModels,1002);assert.equal(search.totalEntries,1);assert.equal(search.entries[0].bytes,7);
});

test('known MIX1 extent is checked, unknown future container remains an unverified reference',t=>{
 const root=fixture(t),f=join(root,'Vision-main.mix');
 const bytes=Buffer.alloc(248); bytes.write('MIX1');bytes.writeUInt32LE(1,4);bytes.writeBigUInt64LE(248n,8);writeFileSync(f,bytes);
 assert.equal(inspectLocalModel(f).variant.local.containerVersion,1);
 bytes.writeBigUInt64LE(247n,8);writeFileSync(f,bytes);assert.throws(()=>inspectLocalModel(f),/extent/);
 bytes.writeUInt32LE(2,4);writeFileSync(f,bytes);assert.equal(inspectLocalModel(f).variant.local.containerVersion,2);
});

test('opaque or metadata-incomplete containers do not manufacture a maximum context limit',t=>{
 const root=fixture(t),g=join(root,'unknown.gguf');
 writeRawGGUF(g,{entries:[['general.architecture',8,'unknown']],tensors:[{dims:[16],type:0}]});
 const p=inspectLocalModel(g);assert.equal(p.variant.local.contextDeclared,false);assert.equal(p.variant.local.kvEstimateKnown,false);assert.ok(p.warnings.some(w=>w.includes('No context limit')));
 const m=join(root,'opaque.mix');writeFileSync(m,Buffer.alloc(32));assert.equal(inspectLocalModel(m).variant.local.contextDeclared,false);
});

test('deep GGUF wire ledger and full layer vectors follow the on-disk directory, not decimal width',t=>{
 const file=join(fixture(t),'deep.gguf'), n=10001;
 const entries=[['general.architecture',8,'new'],['new.block_count',4,n],['new.attention.head_count',9,{elem:4,values:Array(n).fill(16384)}],
   ['new.attention.head_count_kv',4,2],['new.attention.key_length',4,32],['new.attention.value_length',4,16],['new.expert_count',4,100001]];
 const tensors=Array.from({length:n},(_,i)=>({name:'blk.'+i+'.w',dims:[1],type:0,offset:i*32}));
 writeRawGGUF(file,{entries,tensors,payloadBytes:32*n});
 const preview=inspectLocalModel(file).variant,set=inspectGgufSet(file);
 assert.equal(preview.layerCount,n);assert.equal(preview.experts,100001);
 assert.equal(preview.local.kvEstimateKnown,true);assert.equal(preview.kvKbPerToken,96*n/1024);
 assert.equal(set.knownWire,true);assert.equal(set.layerWireBytes.at(-1),4);assert.equal(set.otherWireBytes,0);
});

test('huge declared block count never sizes the physical ledger or broadcasts a scalar into a giant array',t=>{
 const f=join(fixture(t),'scalar.gguf'),n=0xffffffff;
 writeRawGGUF(f,{entries:[['general.architecture',8,'day0'],['day0.block_count',4,n],['day0.embedding_length',4,256],['day0.attention.head_count',4,2]],
   tensors:[{name:'blk.300000.w',dims:[1],type:0,offset:0}]});
 const v=inspectLocalModel(f).variant,set=inspectGgufSet(f);
 assert.equal(v.layerCount,n);assert.equal(v.kvKbPerToken,n/2);
 assert.equal(set.knownWire,false);assert.deepEqual(set.layerWireBytes,[]);
});

test('missing, non-divisible or unrepresentable KV is unknown, not a synthetic estimate or import veto',t=>{
 const root=fixture(t);
 for(const [i,fields] of [
   [['block_count',8],['embedding_length',512]],
   [['block_count',8],['embedding_length',1025],['attention.head_count',8]],
   [['block_count',4294967295],['attention.head_count',4294967295],['attention.key_length',4294967295]],
 ].entries()){
   const f=join(root,i+'.gguf');
   writeRawGGUF(f,{entries:[['general.architecture',8,'new'],...fields.map(([k,n])=>['new.'+k,4,n])],tensors:[{name:'w',dims:[1],offset:0,type:0}]});
   const p=inspectLocalModel(f);assert.equal(p.variant.local.kvEstimateKnown,false);
   assert.equal(p.variant.kvKbPerToken,undefined);assert.ok(p.warnings.some(w=>w.includes('unverified')));
 }
});

test('full import observation keeps physical roles, bypasses preview cache and commits only a valid set',t=>{
 const root=fixture(t), a=join(root,'nova-00001-of-00002.gguf'), b=join(root,'nova-00002-of-00002.gguf');
 const entries=i=>[['general.architecture',8,'novel'],['novel.block_count',4,53],['split.no',4,i],['split.count',4,2],['split.tensors.count',4,0]];
 const ta=[{name:'blk.51.attn_q.weight',dims:[16,1],offset:64},{name:'blk.52.attn_q.weight',dims:[8,2],offset:0}];
 const tb=[{name:'blk.0.attn_qkv.weight',dims:[16],offset:0},{name:'blk.0.ffn_gate_up_exps.weight',dims:[4,2,2],offset:64},{name:'other.32768.novel_op',dims:[8,1],offset:128}];
 writeRawGGUF(a,{entries:entries(0),tensors:ta,payloadBytes:128});
 writeRawGGUF(b,{entries:entries(1),tensors:tb,payloadBytes:192});
 const warm=inspectGgufSet(a);assert.equal(warm.nativeRoles.size,1);
 for(const file of [a,b]){
   const rows=[];const model=inspectGgufSet(file,{observe:r=>rows.push(r)});
   assert.deepEqual(rows.map(r=>[r.name,r.shape,r.offset,r.shard,r.type]),[...ta,...tb].map((t,i)=>[t.name,t.dims,t.offset,i<2?0:1,0]));
   assert.ok(rows.every(r=>r.identity===model.files[r.shard].identity));
   assert.equal(model.nativeRoles.size,1);
 }
 writeRawGGUF(b,{entries:entries(1),tensors:tb,payloadBytes:64});
 let count=0;assert.throws(()=>inspectGgufSet(a,{observe:()=>++count}),/incomplete/);
 assert.equal(count,0);
});
