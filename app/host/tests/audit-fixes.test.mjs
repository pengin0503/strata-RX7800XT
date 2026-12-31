import { fileURLToPath } from 'node:url';
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { build } from 'esbuild';
async function moduleAt(path) { const result=await build({entryPoints:[fileURLToPath(new URL(path,import.meta.url))],bundle:true,write:false,platform:'node',format:'esm'}); const code=result.outputFiles[0].text; return import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`); }
const {formatModelName,userError}=await moduleAt('../src/lib/format.ts');
const {versionFit,recommendedVersion,automaticGpuCandidates,selectedHardware}=await moduleAt('../src/lib/model-versions.ts');
const {memoryReading}=await moduleAt('../src/lib/hardware-summary.ts');
const {chatMetrics}=await moduleAt('../src/lib/chat-metrics.ts');
test('model labels preserve real family and remove fixture prefixes from visible failures',()=>{
 assert.equal(formatModelName(null),'No model loaded');
 assert.match(formatModelName({family:'Qwen3.8-Flash-Next',quant:'Q4_K_M'}),/Qwen3.8-Flash-Next.*Balanced.*Q4_K_M/);
 assert.match(formatModelName({family:'Qwen2.5-0.5B',quant:'Q4_K_M'}),/^Qwen2.5-0.5B/);
 assert.equal(userError('Fixture: model load failed.'),'Model load failed.');
});
test('memory readings never exceed capacity or become negative',()=>{
 assert.deepEqual(memoryReading(19,16),{used:16,total:16,free:0,over:3});
 assert.deepEqual(memoryReading(-1,16),{used:0,total:16,free:16,over:0});
 assert.deepEqual(memoryReading(NaN,Infinity),{used:0,total:0,free:0,over:0});
});
test('fit distinguishes unified and dedicated budgets and only recommends a fast version',()=>{
 const hardware={memory:{totalGb:32},accelerator:{usableVramGb:32,unified:true,backend:'metal'}};
 const versions=[4,12,24,48].map((diskGb,i)=>({id:String(i),diskGb,contextMax:1048576,kvKbPerToken:24,experts:128}));
 assert.equal(versionFit(versions[0],null).zone,'unknown');
 assert.equal(recommendedVersion(versions,hardware).id,'1');
 assert.equal(versionFit(versions[2],hardware).zone,'slower');
 assert.equal(versionFit(versions[3],hardware).zone,'too-big');
 assert.equal(versionFit(versions[1],hardware,1048576).zone,'too-big');
 assert.equal(recommendedVersion(versions,{memory:{totalGb:16},accelerator:{usableVramGb:0,unified:false,backend:'cpu'}}),undefined);
 const discrete={memory:{totalGb:32},accelerator:{usableVramGb:8,unified:false,backend:'cuda'}};
 assert.equal(versionFit(versions[0],discrete).zone,'fast');
 assert.equal(versionFit(versions[1],discrete).zone,'slower');
 const dualHetero={memory:{totalGb:32},accelerator:{usableVramGb:16,combinedVramGb:28,heterogeneousMultiGpu:true,multiGpu:true,discreteGpuCount:2,unified:false,backend:'vulkan'}};
 assert.equal(versionFit({id:'q5',diskGb:20,contextMax:262144,kvKbPerToken:12,experts:0},dualHetero).zone,'fast');
});
test('live usage, configured context and empty time-skip telemetry remain honest',()=>{
 const s={id:'s',tokensIn:100,tokensOut:20,statsAvailable:true,messages:[{role:'assistant',streaming:true,usageSource:'estimated',tokens:8,inputTokens:100,contextMax:128000,tps:12}]};
 const m=chatMetrics(s,null,32768);assert.equal(m.max,32768);assert.equal(m.total,228);assert.equal(m.streaming,true);assert.equal(m.estimated,true);
 assert.equal(chatMetrics({...s,messages:[{role:'assistant',timeSkipId:'demo'}]},null).hasReplies,false);
 assert.equal(chatMetrics({...s,statsAvailable:false},null).total,null);
});
const {readConfig,jsonErrorOffset}=await moduleAt('../src/lib/config.ts');
test('raw JSON errors identify their line and column across malformed structures',()=>{
 for(const [text,offset] of [['{\n  "bad": }',11],['{"a": [1,]}',9],['{"a" 1}',5],['{"a":true} extra',11],['{"a": "bad\\q"}',11]])assert.equal(jsonErrorOffset(text),offset,text);
 assert.throws(()=>readConfig('{\n  "bad": }'),/Line 2, column 10/);
 assert.doesNotThrow(()=>readConfig('{"beginner":{},"expert":{}}'));
});

test('fit uses actual available pools, treats CPU separately, and accepts unsorted catalog recommendations',()=>{
 const v=(id,diskGb)=>({id,diskGb,contextMax:1048576,kvKbPerToken:0,experts:0});
 const gpu={memory:{totalGb:32,freeGb:3},accelerator:{usableVramGb:16,combinedVramGb:28,combinedFreeVramGb:5,unified:false,backend:'vulkan'}};
 assert.equal(versionFit(v('a',8),gpu).zone,'too-big');
 const cpu={memory:{totalGb:32,freeGb:24},accelerator:{usableVramGb:16,unified:true,backend:'cpu'}};
 assert.equal(versionFit(v('a',8),cpu).zone,'slower');
 const roomy={memory:{totalGb:64},accelerator:{usableVramGb:24,unified:false,backend:'cuda'}};
 assert.equal(recommendedVersion([v('large',16),v('small',4),v('medium',8)],roomy).id,'large');
});

test('automatic uses dedicated cards; manual subset capacity and backend do not inherit unrelated GPUs',()=>{
 const amd={id:'amd',vendor:'amd',backend:'vulkan',name:'RX 7800 XT',vramGb:16,freeVramGb:13,unified:false};
 const nv={id:'nv',vendor:'nvidia',backend:'cuda',name:'RTX 3060',vramGb:12,freeVramGb:10,unified:false};
 const apu={id:'apu',vendor:'amd',backend:'vulkan',name:'iGPU',vramGb:2,unified:true};
 const hw={memory:{totalGb:32},accelerator:{backend:'vulkan',usableVramGb:16,combinedVramGb:28,unified:false},gpus:[amd,nv,apu]};
 assert.deepEqual(automaticGpuCandidates(hw.gpus).map(g=>g.id),['amd','nv']);
 assert.deepEqual(automaticGpuCandidates([apu]).map(g=>g.id),['apu']);
 const only=selectedHardware(hw,[nv]);assert.equal(only.accelerator.backend,'cuda');assert.equal(only.accelerator.usableVramGb,12);assert.equal(only.accelerator.combinedVramGb,undefined);
 const both=selectedHardware(hw,[amd,nv,apu]);assert.equal(both.accelerator.combinedVramGb,28);assert.equal(both.accelerator.combinedFreeVramGb,23);
 const cpu=selectedHardware(hw,[]);assert.equal(cpu.accelerator.backend,'cpu');assert.equal(cpu.accelerator.usableVramGb,0);
});
