import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,writeFileSync,rmSync,truncateSync,readFileSync,symlinkSync,linkSync,mkdirSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {ggufFixture,nativeGgufFixture} from './helpers/local-gguf.mjs';
import {inspectGgufSetAsync,inspectGgufSet,inspectLocalModelAsync,createLocalModels} from '../server/local-models.mjs';
import {desktopModels,desktopModelsAsync,previewDesktopModel} from '../server/desktop-model-picker.mjs';
import {parseLocalDevices,planTargetGpu,createOffloadReceipt} from '../server/llama-target-plan.mjs';
const temp=t=>{const d=mkdtempSync(join(tmpdir(),'host-admission-'));t.after(()=>rmSync(d,{recursive:true,force:true}));return d;};

test('cold GGUF jobs without a remaining consumer relinquish queue slots',async t=>{
 const dir=temp(t), valid=join(dir,'valid.gguf');nativeGgufFixture(valid,'glimmer');
 const active=inspectGgufSetAsync(valid);
 const ac=new AbortController();
 const waiting=[];
 for(let i=0;i<31;i++){
   const path=join(dir,'abandoned'+i+'.gguf');ggufFixture(path);truncateSync(path,10*1024**2);
   waiting.push(inspectGgufSetAsync(path,{signal:ac.signal}).catch(e=>e));
 }
 ac.abort();
 const p=join(dir,'survivor.gguf');ggufFixture(p);truncateSync(p,10*1024**2);
 const survivor=inspectGgufSetAsync(p);
 const result=await Promise.allSettled([active,survivor,...waiting]);
 assert.equal(result[0].status,'fulfilled');assert.equal(result[1].status,'fulfilled',String(result[1].reason));
 assert.ok(result.slice(2).every(x=>x.value.name==='AbortError'));
});

test('desktop picker retains a valid lexical set even if a different alias is misleading',t=>{
 const dir=temp(t), raw=join(dir,'data');ggufFixture(raw);
 const mm=join(dir,'mmproj.gguf'),valid=join(dir,'chat.gguf');symlinkSync(raw,mm);symlinkSync(raw,valid);
 assert.equal(desktopModels([{kind:'model',path:mm},{kind:'model',path:valid}]).length,1);
});

test('duplicate hardlinks are one physical artifact in the picker',t=>{
 const dir=temp(t), one=join(dir,'one.gguf'), two=join(dir,'two.gguf');ggufFixture(one);linkSync(one,two);
 assert.equal(desktopModels([{kind:'model',path:one},{kind:'model',path:two}]).length,1);
});

test('second shard declaring adapter type cannot pass as complete model',t=>{
 const dir=temp(t),one=join(dir,'m-00001-of-00002.gguf'),two=join(dir,'m-00002-of-00002.gguf');
 ggufFixture(one,{splitCount:2,splitNo:0});const b=ggufFixture(two,{splitCount:2,splitNo:1});
 const p=b.indexOf(Buffer.from('model'),b.indexOf(Buffer.from('general.type')));
 b.write('loraa',p);writeFileSync(two,b);
 assert.throws(()=>inspectGgufSet(one),/adapter|auxiliary|type/);
});

test('abortable local inspection respects a pre-aborted opaque reference',async t=>{
 const dir=temp(t),p=join(dir,'model.mix');writeFileSync(p,Buffer.alloc(32));
 await assert.rejects(inspectLocalModelAsync(p,{signal:AbortSignal.abort()}),{name:'AbortError'});
});

test('previewed GGUF with no contents does not fall into native preview',async t=>{
 const path=join(temp(t),'bad.gguf');writeFileSync(path,'');
 await assert.rejects(previewDesktopModel(path,()=>({issues:[]})),/truncat|GGUF/);
});

test('pre-aborted picker requests with no candidates must not return stale success',async()=>{
 await assert.rejects(desktopModelsAsync([],{signal:AbortSignal.abort()}),{name:'AbortError'});
});

test('model reference commits an owned immutable snapshot, no caller mutation',t=>{
 const dir=temp(t),file=join(dir,'a.gguf');ggufFixture(file);
 return inspectLocalModelAsync(file).then(preview=>{
   const store=createLocalModels(dir);const saved=store.add(preview);preview.variant.local.files[0].path='/missing';saved.name='modified';
   assert.equal(store.list()[0].local.files[0].path,file);
   assert.notEqual(store.list()[0].name,'modified');
 });
});

const d=parseLocalDevices('ROCm0: AMD RX 7800 XT (16384 MiB, 15000 MiB free)\nCUDA0: NVIDIA RTX 3060 (12288 MiB, 11900 MiB free)');
const help='--device --split-mode --gpu-layers --tensor-split';
const model={arch:'a',bytes:1e10,m:{'a.block_count':4,'a.attention.head_count':8,'a.attention.head_count_kv':2,'a.embedding_length':1024},knownWire:true,layerWireBytes:Array(4).fill(2e9),otherWireBytes:2e9};
test('dual GPU without enough scratch reserve cannot masquerade as explicit CUDA placement',()=>{
 assert.throws(()=>planTargetGpu({model,help,devices:{...d,nvidia:{...d.nvidia,freeMib:100}},mode:'cuda',ctx:4096}),/VRAM|reserve|memory/i);
});
test('mandatory CUDA placement requires tensor split support',()=>{
 assert.throws(()=>planTargetGpu({model,help:'--device --split-mode --gpu-layers',devices:d,mode:'cuda',ctx:4096}),/tensor-split/i);
});
test('runtime offload receipt cannot succeed without any named target',()=>{
 const r=createOffloadReceipt([]);r.push('offloaded 41/41 layers to GPU\n');assert.equal(r.result(),null);
});
test('receipt requires complete log lines and repeated result reads do not consume pending text',()=>{
 const r=createOffloadReceipt(['ROCm0']);
 r.push('offloaded 41/41 layers to GPU\nROCm0 model buffer size = 100 MiB');
 assert.equal(r.result(),null);
 assert.equal(r.result(),null);
 r.push('\n');
 assert.ok(r.result());
});

test('many synchronously rejecting queued jobs do not recursively overflow the queue',async()=>{
 const {RequestQueue}=await import('../server/request-queue.mjs');
 const q=new RequestQueue(),signal=new AbortController().signal;
 let unblock;const first=q.run(signal,()=>new Promise(r=>{unblock=r;}));
 const n=16000, waits=Array.from({length:n},()=>q.run(signal,()=>{throw new Error('fixture');}).catch(e=>e.message));
 const last=q.run(signal,()=>42);
 unblock();await first;
 assert.equal(await last,42);
 assert.equal((await Promise.all(waits)).filter(x=>x==='fixture').length,n);
 assert.equal(q.waiting,0);
});

test('local reference add rejects an artifact changed before commit',async t=>{
 const dir=temp(t),f=join(dir,'x.gguf');ggufFixture(f);
 const model=await inspectLocalModelAsync(f),store=createLocalModels(dir);
 writeFileSync(f,'replaced');
 assert.throws(()=>store.add(model),/changed|unavailable/);
 assert.deepEqual(store.list(),[]);
});

test('malformed general.type metadata cannot masquerade as a model',async t=>{
 const dir=temp(t),f=join(dir,'x.gguf');
 const u32=n=>{const b=Buffer.alloc(4);b.writeUInt32LE(n);return b;};
 const u64=n=>{const b=Buffer.alloc(8);b.writeBigUInt64LE(BigInt(n));return b;};
 const str=s=>Buffer.concat([u64(Buffer.byteLength(s)),Buffer.from(s)]);
 const header=Buffer.concat([Buffer.from('GGUF'),u32(3),u64(1),u64(1),str('general.type'),u32(4),u32(0),str('weight'),u32(1),u64(16),u32(0),u64(0)]);
 writeFileSync(f,Buffer.concat([header,Buffer.alloc((32-header.length%32)%32+64)]));
 assert.throws(()=>inspectGgufSet(f),/type|metadata/i);
});

test('native projection requires known model version and supported graph for explicit candidate',async t=>{
 const dir=temp(t),f=join(dir,'x.gguf');ggufFixture(f,{arch:'muse-glimmer'});
 const bin=join(dir,'strata-glimmer-kfd');writeFileSync(bin,'#!/bin/sh\nexit 9\n',{mode:0o755});
 const {createGlimmerLauncher}=await import('../server/glimmer-launcher.mjs');
 const {nativeProjectionRegistry}=await import('../server/native-projection-registry.mjs');
 for(const stem of ['glimmer_e2e','glimmer_attention','glimmer_dflash2'])writeFileSync(join(dir,stem+'_gfx1101.gfx1101.hsaco'),'mock');
 const patch={STRATA_GLIMMER_KFD_BIN:bin,STRATA_GLIMMER_HSACO_DIR:dir,[nativeProjectionRegistry[0].enable_env]:'1'};
 const originals=Object.fromEntries(Object.keys(patch).map(k=>[k,process.env[k]]));
 Object.assign(process.env,patch);t.after(()=>{for(const [k,v] of Object.entries(originals))if(v===undefined)delete process.env[k];else process.env[k]=v;});
 const launcher=createGlimmerLauncher({rootDir:dir});
 t.after(()=>launcher.stop());
 await assert.rejects(launcher.start({backend:'kfd',modelPath:f,gpu2:'off',dflash2:false}),/native.*geometry|graph|profile/i);
});

function mockGatewayResponse(){
 return import('node:events').then(({EventEmitter})=>Object.assign(new EventEmitter(),{
   writeHead(){this.headersSent=true;},write(){return true;},end(){this.writableEnded=true;},
 }));
}
async function gatewayResult(path, stream, payload) {
 const {nativeGateway}=await import('../server/native-gateway.mjs');
 const res=await mockGatewayResponse();const record={};
 const serving={open:v=>Object.assign(record,v,{id:'r'}),mark:(_id,v)=>Object.assign(record,v),finish:(_id,v)=>Object.assign(record,v)};
 await nativeGateway({req:{headers:{}},res,path,body:{stream},control:{resolveInstance:()=>({id:'i',apiModelId:'m',port:8088})},serving,
  fetcher:async()=>new Response(payload,{headers:{'content-type':stream?'text/event-stream':'application/json'}})});
 return record;
}

test('native stream EOF without a terminal event is retained as failure, not success',async()=>{
 const record=await gatewayResult('/v1/chat/completions',true,'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n');
 assert.match(record.error,/incomplete|terminal|truncat/i);
});
test('engine-reported inference error over HTTP 200 is never counted as success',async()=>{
 const stream=await gatewayResult('/v1/chat/completions',true,'data: {"error":{"message":"out of memory"}}\n\ndata: [DONE]\n\n');
 const json=await gatewayResult('/v1/chat/completions',false,'{"error":{"message":"out of memory"}}');
 assert.match(stream.error,/out of memory/);assert.match(json.error,/out of memory/);
});
test('valid native terminal events without DONE are accepted across all protocols',async()=>{
 for(const [path,payload] of [
 ['/v1/chat/completions','data: {"choices":[{"finish_reason":"length"}]}\n\n'],
 ['/v1/responses','event: response.completed\ndata: {"response":{"usage":{"input_tokens":3,"output_tokens":1}}}\n\n'],
 ['/v1/messages','event: message_stop\ndata: {"type":"message_stop"}\n\n'],
 ]){
   const r=await gatewayResult(path,true,payload); assert.equal(r.error,undefined);
 }
});

test('serving retains active requests but trims completed history as soon as backlog ends',async()=>{
 const serving=await import('../server/serving.mjs?retention-test');
 const entries=Array.from({length:200},()=>serving.open({model:'fixture'}));
 assert.equal(serving.state().requests.length,200);
 for(const e of entries)serving.finish(e.id,{tokensOut:1});
 const result=serving.state();assert.equal(result.requests.length,60);assert.equal(result.stats.waiting,0);
 assert.ok(result.requests.every(r=>r.state==='done'));
});

test('generic symlink to canonical first shard retains complete split set',t=>{
 const dir=temp(t),one=join(dir,'m-00001-of-00002.gguf'),two=join(dir,'m-00002-of-00002.gguf'),alias=join(dir,'chat.gguf');
 ggufFixture(one,{splitCount:2,splitNo:0});ggufFixture(two,{splitCount:2,splitNo:1});symlinkSync(one,alias);
 assert.equal(desktopModels([{kind:'model',path:alias}])[0]?.shards,2);
});

test('cold split inspection never guesses its cost from only the first shard size',async t=>{
 const dir=temp(t),one=join(dir,'split-00001-of-00002.gguf'),two=join(dir,'split-00002-of-00002.gguf');
 ggufFixture(one,{splitCount:2,splitNo:0});ggufFixture(two,{splitCount:2,splitNo:1});truncateSync(two,10*1024**2);
 const fs=(await import('node:fs')).default;
 const {syncBuiltinESMExports}=await import('node:module');
 const read=fs.readSync;fs.readSync=()=>{throw new Error('synchronous header read in HTTP thread');};syncBuiltinESMExports();
 try{assert.equal((await inspectGgufSetAsync(one)).count,2);}
 finally{fs.readSync=read;syncBuiltinESMExports();}
});

test('re-adding unchanged reference and removing absent reference do not rewrite disk',async t=>{
 const dir=temp(t), p=join(dir,'a.gguf');ggufFixture(p);
 const service=createLocalModels(dir),v=await inspectLocalModelAsync(p);service.add(v);
 const file=join(dir,'local-models.json');
 const {statSync}=await import('node:fs');const before=statSync(file,{bigint:true});
 service.add(v);service.remove('not-present');
 const after=statSync(file,{bigint:true});assert.equal(after.ino,before.ino);assert.equal(after.mtimeNs,before.mtimeNs);
});

test('metadata HTTP lifetime tracks premature close without leaking listeners on success',async()=>{
 const {responseLifetime}=await import('../server/index-static.mjs');
 const r=await mockGatewayResponse(),first=responseLifetime(r);
 r.emit('close');assert.equal(first.signal.aborted,true);first.cleanup();assert.equal(r.listenerCount('close'),0);
 const next=await mockGatewayResponse(),lifetime=responseLifetime(next);
 next.writableEnded=true;next.emit('close');assert.equal(lifetime.signal.aborted,false);lifetime.cleanup();assert.equal(next.listenerCount('close'),0);
});
