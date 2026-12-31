import {test} from 'node:test';
import assert from 'node:assert/strict';
import {build} from 'esbuild';
const result=await build({entryPoints:['src/lib/native-monitor.ts'],bundle:true,platform:'node',format:'esm',write:false});
const {nativeMonitorData}=await import(`data:text/javascript;base64,${Buffer.from(result.outputFiles[0].text).toString('base64')}`);
const inventory={memory:{totalGb:64},gpus:[{id:'gpu0',index:0,vramGb:24,unified:false}]};
const instance={id:'one',model:'q2_0',label:'Qwen3.8-Flash-Next',context:32768,gpus:[0],phase:'generating',loadedAt:'2026-10-14T10:00:00Z',metrics:{time:100,live:{state:'generating',prompt_tokens:1000,generated:20,tok_s:12,prefill_tok_s_mean:250,queued:0},engine:{max_context:32768,expert_slots:32,experts:256},hardware:{cpu:30,ram_used:16*1024**3,ram_total:64*1024**3,gpu_mem_used:10*1024**3,gpu_util:80,gpu_temp:60},history:{tok_s:[10,null,12],gpu_mem_used:[9*1024**3,null,10*1024**3]},requests:[{id:'request',time:90,prompt_tokens:1000,reused:500,output_tokens:100,decode_tok_s:10,prompt_ms:2000,duration_s:10,hit_rate:0.72,pcie_share:0.11,finish:'stop'}],totals:{requests:1,prompt_tokens:1000,reused:500,output_tokens:100,prompt_ms:2000,decode_ms:10000}}};
test('native facts feed existing charts, context and request history with correct units',()=>{
 const data=nativeMonitorData({instances:[instance],hardware:{gpus:[{index:0}]}},inventory);
 assert.equal(data.outputTps,12);assert.equal(data.context.usedTokens,1020);assert.equal(data.hardware.ramUsedGb,16);assert.equal(data.hardware.gpus[0].memoryUsedGb,10);
 assert.deepEqual(data.history.map(sample=>sample.outputTps),[10,null,12]);assert.deepEqual(data.history.map(sample=>sample.t),[98000,99000,100000]);assert.equal(data.requests[0].promptTps,250);assert.equal(data.requests[0].hitRate,0.72);assert.equal(data.requests[0].pcieShare,0.11);assert.equal(data.requests[0].finishReason,'stop');assert.equal(data.totals.cachedTokens,500);
});
test('missing native measurements stay unknown and do not use demo readings',()=>{
 const data=nativeMonitorData({instances:[{...instance,metrics:null}],hardware:{gpus:[{index:0}]}},inventory);
 assert(Number.isNaN(data.outputTps));assert.equal(data.hardware.ramUsedGb,null);assert.equal(data.hardware.gpus[0].utilizationPct,null);assert.equal(data.telemetry.throughput,'unavailable');assert.deepEqual(data.history,[]);assert(Number.isNaN(data.context.usedTokens));
});
test('model scope filters requests and does not add system RAM once per model',()=>{
 const other={...instance,id:'two',model:'other',metrics:{...instance.metrics,time:101,hardware:{...instance.metrics.hardware,ram_used:20*1024**3},requests:[]}};
 const data=nativeMonitorData({instances:[instance,other],hardware:{gpus:[{index:0}]}},inventory,'one');assert.equal(data.requests.length,1);assert.equal(data.requests[0].instanceId,'one');assert.equal(data.hardware.ramUsedGb,20);
});

test('GPU histories retain their device scope and never spread one card reading across multiple GPUs',()=>{
 const two={...inventory,gpus:[{...inventory.gpus[0],busId:'0000:01:00.0'},{id:'gpu1',index:1,busId:'0000:02:00.0',vramGb:24,unified:false}]};
 const control={gpus:[{index:0,bus:'0000:01:00.0'},{index:1,bus:'0000:02:00.0'}]};
 const data=nativeMonitorData({instances:[instance],hardware:control},two);
 assert.deepEqual(data.history[0].gpuIds,['gpu0']);assert.equal(data.history[0].gpus.length,1);assert.equal(data.hardware.gpus[1].utilizationPct,null);
 const split={...instance,gpus:[0,1],metrics:{...instance.metrics,hardware:{...instance.metrics.hardware,gpus:[{index:0,util:40},{index:1,util:80}]}}};
 const across=nativeMonitorData({instances:[split],hardware:control},two);
 assert.deepEqual(across.history[0].gpuIds,['gpu0','gpu1']);assert.equal(across.history[0].gpus,undefined);assert.deepEqual(across.hardware.gpus.map(gpu=>gpu.utilizationPct),[40,80]);
});

test('a request reading of 0 stays 0; a missing, null or not-a-number reading stays unknown (a Mac has no hit rate) (#6079)',()=>{
 const rows=[{hit_rate:0,pcie_share:0,finish_reason:'length',finish:'stop'},{hit_rate:null,pcie_share:null},{},{hit_rate:Number.NaN,pcie_share:'0.5'}].map((r,i)=>({...instance.metrics.requests[0],id:'r'+i,time:90-i,hit_rate:undefined,pcie_share:undefined,finish:undefined,...r}));
 const data=nativeMonitorData({instances:[{...instance,metrics:{...instance.metrics,requests:rows}}],hardware:{gpus:[{index:0}]}},inventory);
 assert.deepEqual(data.requests.map(r=>[r.hitRate,r.pcieShare]),[[0,0],[null,null],[null,null],[null,null]]);
 assert.equal(data.requests[0].finishReason,'length','the OpenAI spelling wins when a row carries both');
 assert.equal(data.requests[2].finishReason,undefined);
});

test('Control GPU index is matched to physical bus, not sorted host array positions',()=>{
 const actual={...inventory,gpus:[
   {id:'amd',index:0,busId:'0000:23:00.0',vramGb:16,unified:false},
   {id:'nv',index:1,busId:'0000:0b:00.0',vramGb:12,unified:false}]};
 const control={gpus:[{index:0,bus:'00000000:0B:00.0'},{index:1,bus:'0000:23:00.0'}]};
 const row={...instance,gpus:[0],metrics:{...instance.metrics,hardware:{gpus:[{index:0,util:77,pcie_tx_mb:95}]}}};
 const data=nativeMonitorData({instances:[row],hardware:control},actual);
 assert.deepEqual(data.hardware.gpus.map(g=>g.utilizationPct),[null,77]);
 assert.equal(data.hardware.gpus[1].pcieTxMbs,95);
 assert.deepEqual(data.history[0].gpuIds,['nv']);
 control.gpus[0].bus='0000:09:00.0';
 assert.equal(nativeMonitorData({instances:[row],hardware:control},actual).hardware.gpus[0].utilizationPct,null);
});

test('mixed backends may each report ordinal zero without merging distinct GPUs',()=>{
 const two={...inventory,gpus:[{id:'nv',index:1,name:'RTX 3060',vendor:'nvidia',busId:'0000:0b:00.0',vramGb:12},{id:'amd',index:0,name:'RX 7800 XT',vendor:'amd',busId:'0000:23:00.0',vramGb:16}]};
 const control={gpus:[{index:0,bus:'0000:23:00.0'},{index:0,bus:'0000:0b:00.0'}]};
 const rows=[{index:0,bus:'0000:23:00.0',util:70,power:120},{index:0,bus:'0000:0b:00.0',util:50,power:40}];
 const split={...instance,metrics:{...instance.metrics,hardware:{...instance.metrics.hardware,gpus:rows}}};
 const result=nativeMonitorData({instances:[split],hardware:control},two);
 assert.deepEqual(result.hardware.gpus.map(g=>[g.id,g.utilizationPct,g.powerW]),[['nv',50,40],['amd',70,120]]);
 const unknown={...split,metrics:{...split.metrics,hardware:{gpus:[{index:0,util:99}]}}};
 assert.deepEqual(nativeMonitorData({instances:[unknown],hardware:control},two).hardware.gpus.map(g=>g.utilizationPct),[null,null]);
});
