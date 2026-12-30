import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync, mkdirSync, symlinkSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { discoverGlimmerAssets, createGlimmerLauncher, findGlimmerBinary, buildGlimmerLinuxLaunchEnv } from '../server/glimmer-launcher.mjs';
import { swiftLaunchContext } from '../server/swift-desktop.mjs';
import { deriveEngineMetrics, runFourStageBenchmark } from '../server/benchmark.mjs';

const fixture = t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-gui-'));
  t.after(() => rmSync(dir, {recursive: true, force: true}));
  return dir;
};
test('IQ3_XXS in its supported subdirectory is actually selectable', t => {
  const dir = fixture(t);
  mkdirSync(join(dir, 'IQ3_XXS'));
  const path = join(dir, 'IQ3_XXS', 'Muse-Glimmer-1.5-30B-IQ3_XXS.gguf');
  writeFileSync(path, 'gguf');
  assert.deepEqual(discoverGlimmerAssets(dir).baseModels.map(m => m.path), [path]);
});
test('directories and dead links are never advertised as GGUF assets; live links work', t => {
  const dir = fixture(t);
  for (const p of ['nested.gguf','dflash-invalid.gguf','lora-invalid.gguf']) mkdirSync(join(dir,p));
  symlinkSync('missing',join(dir,'gone.gguf'));
  writeFileSync(join(dir,'weights'),'x'); symlinkSync('weights',join(dir,'valid.gguf'));
  const a=discoverGlimmerAssets(dir);
  assert.deepEqual(a.baseModels.map(v=>v.name),['valid']); assert.deepEqual(a.dflashModels,[]); assert.deepEqual(a.loras,[]);
});
test('explicit HIP discovery bypasses installed native KFD',t=>{
  const dir=fixture(t);
  for(const [d,n] of [['build-kfd-native','strata-glimmer-kfd'],['build-glimmer-ninja','strata-glimmer']]) {
    mkdirSync(join(dir,d));writeFileSync(join(dir,d,n),'#!/bin/sh\n',{mode:0o755});
  }
  assert.equal(findGlimmerBinary(dir,{hipOnly:true}),join(dir,'build-glimmer-ninja','strata-glimmer'));
});
test('LoRA controls never POST to an unowned endpoint',async t=>{
  let calls=0;t.mock.method(globalThis,'fetch',async()=>{calls++;return Response.json({});});
  await assert.rejects(createGlimmerLauncher({rootDir:fixture(t)}).updateLoraScale(0,1),/LoRA/);
  assert.equal(calls,0);
});
test('Linux launch does not repeatedly prepend the same runtime directories',()=>{
  const env=buildGlimmerLinuxLaunchEnv({LD_LIBRARY_PATH:'/opt/rocm/lib:/custom'});
  assert.equal(env.LD_LIBRARY_PATH,'/opt/rocm/lib:/opt/rocm/core-10.2/lib:/custom');
});
test('Swift rejects arrays masquerading as scalar settings',()=>{
  assert.throws(()=>swiftLaunchContext({ctx:[65536]}));assert.throws(()=>swiftLaunchContext({kv:['int8']}));
});
test('conflicting cache sources cannot create an exact fresh-input benchmark',()=>{
  const m=deriveEngineMetrics('read',{prefill_ms:10},{prompt_tokens:100,cached_tokens:90,prompt_tokens_details:{cached_tokens:10}});
  assert.equal(m.freshTps,null); assert.equal(m.cacheConflict,true);
});
test('rounded unsafe integer counts cannot create exact benchmark rates',()=>{
  assert.equal(deriveEngineMetrics('read',{prefill_ms:1,cached_tokens:0},{prompt_tokens:2**53}).promptN,null);
});
const instance={id:'local',model:'local',apiModelId:'local',port:1234,context:131072};
const report=async(json, opts={})=>runFourStageBenchmark({instance,fetcher:async()=>Response.json(json),...opts});
const body=(usage,timings,finish_reason='stop')=>({choices:[{message:{content:'ok'},finish_reason}],usage,timings});
test('all-hit prompts stay blank even if the engine provides a prompt rate',async()=>{
  const r=await report(body({prompt_tokens:100,cached_tokens:100},{prompt_per_second:100,tok_per_s:5}));
  assert.equal(r.rows.prefill,undefined);
});
test('impossible speculative success counts are not reported',async()=>{
  const r=await report(body({completion_tokens:3},{tok_per_s:12,draft_n:2,draft_n_accepted:3}));
  assert.equal(r.rows.conv.draftAccepted,undefined);
});
test('unsuccessful buffered completions never become evidence',async()=>{
  await assert.rejects(report(body({completion_tokens:3},{tok_per_s:12},'error')));
  await assert.rejects(report({error:{message:'failed'},usage:{completion_tokens:3},timings:{tok_per_s:12}}));
});
test('buffered responses cannot fabricate first-token latency or count cached input as fresh',async()=>{
  let timestamp=0;
  const r=await report(body({prompt_tokens:1000,cached_tokens:900},{tok_per_s:12}),{now:()=>timestamp+=100});
  assert.ok(r.rows.prefill.tps<=1000,JSON.stringify(r.rows.prefill));
  assert.equal(r.rows.prefill.est,true);
});

test('imported card metrics retain unknown vs measured zero and scrub any absolute model path', async () => {
  const { sanitizeBenchmarkForCard, benchmarkFilename } = await import('../server/benchmark.mjs');
  const clean = sanitizeBenchmarkForCard({model:'/data/private/models/local.gguf', rows:{conv:{
    tps:10, cachedN:null, freshN:'', draftN:1, draftAccepted:3, df2AvgAccept:false,
  }}});
  assert.equal(clean.model,'local');
  for (const key of ['cachedN','freshN','draftAccepted','df2AvgAccept']) assert.equal(clean.rows.conv[key],undefined);
  assert.doesNotThrow(() => benchmarkFilename({model:'local',at:1e20}));
});
test('benchmark will not accept terminal counters from another completion',async()=>{
  await assert.rejects(runFourStageBenchmark({instance, fetcher:async()=>new Response(
    'data: {"id":"first","choices":[{"delta":{"content":"x"}}]}\n\n' +
    'data: {"id":"other","timings":{"tok_per_s":20},"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
    {headers:{'content-type':'text/event-stream'}})}));
});
test('SSE CR-only lines and CRLF split across buffers preserve a multiline event and DONE',async()=>{
  const {readCompletionStream}=await import('../server/completion-stream.mjs');
  for(const sep of ['\r','\r\n']) {
    const raw=['data: {"choices":','data: [{"delta":{"content":"あ"}}]}','','data: [DONE]',''].join(sep);
    const bytes=Buffer.from(raw); const seen=[];
    const stream=new ReadableStream({start(c){for(let i=0;i<bytes.length;i++)c.enqueue(bytes.subarray(i,i+1));c.close();}});
    const result=await readCompletionStream({reader:stream.getReader(),strictFrames:true,onEvent:v=>seen.push(v)});
    assert.equal(seen[0]?.choices[0].delta.content,'あ'); assert.equal(result.doneSignal,true);
  }
});
test('done-only stream cannot publish a made-up prefill row',async()=>{
  let i=0;
  const result=await runFourStageBenchmark({instance,fetcher:async()=>++i===4
    ? new Response('data: [DONE]\n\n',{headers:{'content-type':'text/event-stream'}})
    : Response.json(body({}, {tok_per_s:10}))});
  assert.equal(result.rows.prefill,undefined);
});
test('concurrent secondary-device inventory runs one command and unknown free VRAM stays unknown',async t=>{
  const {probeSecondaryNvidiaGpu}=await import('../server/glimmer-launcher.mjs?probe-test');
  const {readFileSync}=await import('node:fs');
  const dir=fixture(t); const calls=join(dir,'calls');
  const old=process.env.PATH; process.env.PATH=dir+':'+old; t.after(()=>{process.env.PATH=old;});
  writeFileSync(join(dir,'nvidia-smi'),'#!/bin/sh\necho call >> "'+calls+'"\nprintf "RTX 3060, 12288, N/A\\n"\n',{mode:0o755});
  const results=await Promise.all(Array.from({length:8},()=>probeSecondaryNvidiaGpu()));
  assert.equal(readFileSync(calls,'utf8'),'call\n');
  for(const info of results) assert.deepEqual(info,{available:true,name:'RTX 3060',totalMib:12288,freeMib:null});
});
