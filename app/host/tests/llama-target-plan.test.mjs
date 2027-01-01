import test from 'node:test';
import assert from 'node:assert/strict';
import { parseLocalDevices, planTargetGpu, createOffloadReceipt } from '../server/llama-target-plan.mjs';
const devices=`ggml_cuda_init: found 1 CUDA devices\nAvailable devices:\n  Vulkan1: AMD Radeon RX 7800 XT (16368 MiB, 15200 MiB free)\n  ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 15200 MiB free)\n  Vulkan2: NVIDIA GeForce RTX 3060 (12288 MiB, 11900 MiB free)\n  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11900 MiB free)\n  ROCm1: AMD Radeon Graphics (512 MiB, 300 MiB free)\n  CUDA1: NVIDIA GeForce RTX 4090 (24576 MiB, 24576 MiB free)`;
const help='--device --split-mode --gpu-layers --tensor-split --fit --lazy-mode --no-mmproj-auto';
const MiB=1024**2;
const model={bytes:12000*MiB,arch:'a',m:{'a.block_count':40}};
test('only target cards are chosen; native HIP/CUDA preferred to duplicate Vulkan',()=>{
 const d=parseLocalDevices(devices); assert.equal(d.amd.id,'ROCm0');assert.equal(d.nvidia.id,'CUDA0');
 const small=planTargetGpu({devices:d,help,model,mode:'auto'});assert.deepEqual(small.devices,['ROCm0']);assert.deepEqual(small.args.slice(0,6),['--device','ROCm0','--split-mode','none','--gpu-layers','41']);
 const dual=planTargetGpu({devices:d,help,model:{...model,bytes:21000*MiB},mode:'auto'});assert.deepEqual(dual.devices,['ROCm0','CUDA0']);assert.ok(dual.args.includes('layer'));assert.ok(dual.args.includes('--tensor-split'));assert.ok(dual.args.includes('--fit'));assert.ok(dual.args.includes('--lazy-mode'));
 assert.deepEqual(planTargetGpu({devices:d,help,model,mode:'cuda'}).devices,['ROCm0','CUDA0']);
 assert.deepEqual(planTargetGpu({devices:d,help,model,mode:'off'}).devices,['ROCm0']);
});
test('unknown device memory, duplicate identities, missing required options are fail closed',()=>{
 assert.throws(()=>planTargetGpu({devices:parseLocalDevices('  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11900 MiB free)'),help,model,mode:'off'}),/7800/);
 assert.throws(()=>parseLocalDevices(devices+'\n  ROCm2: AMD Radeon RX 7800 XT (16368 MiB, 15200 MiB free)'),/ambiguous/i);
 assert.throws(()=>planTargetGpu({devices:parseLocalDevices('  ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 15200 MiB free)'),help,model,mode:'cuda'}),/3060/);
 assert.throws(()=>planTargetGpu({devices:parseLocalDevices(devices),help:'--device-draft --gpu-layers --split-mode',model,mode:'off'}),/--device/);
});
test('observes exact complete layer offload and actual target model buffers, including split log chunks',()=>{
 const r=createOffloadReceipt(['ROCm0','CUDA0']);
 r.push('load_tensors: offloaded 41/');r.push('41 layers to GPU\nload_tensors: ROCm0 model buffer size = 10000.00 MiB\n');
 assert.equal(r.result(),null);r.push('load_tensors: CUDA0 model buffer size = 9000.00 MiB\n');
 assert.deepEqual(r.result(),{offloaded:41,total:41,devices:['ROCm0','CUDA0'],evidence:'server-load-log'});
 const partial=createOffloadReceipt(['ROCm0']);partial.push('offloaded 30/41 layers to GPU\nROCm0 model buffer size = 100.00 MiB\n');assert.equal(partial.result(),null);
 const falsePositive=createOffloadReceipt(['ROCm0']);falsePositive.push('offloaded 41/41 layers to GPU\nROCm0 compute buffer size = 100.00 MiB\n');assert.equal(falsePositive.result(),null);
 const wrong=createOffloadReceipt(['ROCm0']);wrong.push('offloaded 41/41 layers to GPU\nROCm0 model buffer size = 100.00 MiB\nVulkan1 model buffer size = 10.00 MiB\n');assert.equal(wrong.result(),null);
});

test('unequal layer weights and hybrid attention choose a feasible contiguous layer boundary',()=>{
 const d=parseLocalDevices(devices);
 const g={arch:'a',bytes:22000*MiB,knownWire:true,layerWireBytes:[9000,2000,1000,8000].map(n=>n*MiB),otherWireBytes:2000*MiB,m:{'a.block_count':4,'a.embedding_length':1024,'a.attention.head_count':8,'a.attention.head_count_kv':{values:[0,2,2,0]},'a.attention.key_length':128,'a.attention.value_length':128}};
 const p=planTargetGpu({devices:d,help,model:g,mode:'cuda',ctx:8192});
 assert.equal(p.partition?.prefixLayers,3);assert.equal(p.partition?.evidence,'wire-bytes-plus-attention-estimate');
 const [a,b]=p.args[p.args.indexOf('--tensor-split')+1].split(',').map(Number);
 assert.equal(Array.from({length:5},(_,i)=>i/5<a/(a+b)).filter(Boolean).length,3);
 const unknown={...g,knownWire:false};assert.equal(planTargetGpu({devices:d,help,model:unknown,mode:'cuda',ctx:8192}).partition,null);
});

test('optional bandwidth model considers both layer orders without changing default placement',()=>{
 const d=parseLocalDevices(devices);
 const g={arch:'a',bytes:22000*MiB,knownWire:true,layerWireBytes:[8000,1500,2000,6500].map(n=>n*MiB),otherWireBytes:4000*MiB,m:{'a.block_count':4,'a.attention.head_count':8,'a.attention.head_count_kv':0,'a.attention.key_length':128,'a.attention.value_length':128}};
 const base=planTargetGpu({devices:d,help,model:g,mode:'cuda',ctx:8192});
 assert.deepEqual(base.devices,['ROCm0','CUDA0']);
 const p=planTargetGpu({devices:d,help,model:g,mode:'cuda',ctx:8192,bandwidthGbs:[624,360]});
 assert.deepEqual(p.devices,['CUDA0','ROCm0']);
 assert.equal(p.partition.prefixLayers,1);
 assert.equal(p.partition.evidence,'wire-bytes-plus-attention-bandwidth-model');
 assert.equal(p.partition.bandwidthInputGbs[0],360);
 assert.throws(()=>planTargetGpu({devices:d,help,model:g,mode:'cuda',ctx:8192,bandwidthGbs:[624,0]}),/bandwidth/i);
 assert.equal(planTargetGpu({devices:d,help,model:{...g,knownWire:false},mode:'cuda',ctx:8192,bandwidthGbs:[624,360]}).partition,null);
});

test('modeled context envelope uses exact per-layer KV rates and both contiguous orientations',()=>{
 const d=parseLocalDevices(devices);
 const g={arch:'a',bytes:22000*MiB,knownWire:true,layerWireBytes:[8000,1500,2000,6500].map(n=>n*MiB),otherWireBytes:4000*MiB,
  m:{'a.block_count':4,'a.context_length':262144,'a.attention.head_count':8,'a.attention.head_count_kv':{values:[2,2,2,0]},'a.attention.key_length':128,'a.attention.value_length':128}};
 const p=planTargetGpu({devices:d,help,model:g,mode:'cuda',ctx:32768});
 assert.equal(p.capacityEstimate.amdOnlyMaxContext,0);
 assert.ok(p.capacityEstimate.dualMaxContext>32768);
 assert.equal(p.capacityEstimate.evidence,'wire-and-fp16-attention-budget-only');
 assert.equal(p.capacityEstimate.runtimeFitVerified,false);
 assert.equal(p.capacityEstimate.requestedContext,32768);
 assert.equal(planTargetGpu({devices:d,help,model:{...g,knownWire:false},ctx:32768}).capacityEstimate,null);
});

test('explicit backend IDs admit compatible other boards without changing default target selection',()=>{
 const d=parseLocalDevices(devices+'\n  ROCm2: AMD Radeon RX 7700 XT (12288 MiB, 10000 MiB free)',{explicitIds:['ROCm2','CUDA1']});
 assert.equal(d.explicit,true);
 assert.deepEqual(planTargetGpu({devices:d,help,model,mode:'cuda'}).devices,['ROCm2','CUDA1']);
 assert.throws(()=>parseLocalDevices(devices,{explicitIds:['Vulkan2','CUDA0']}),/AMD device/);
 assert.throws(()=>parseLocalDevices(devices,{explicitIds:['ROCm0','CUDA5']}),/not reported/);
});

test('known wire bytes avoid overreacting to sparse/padded GGUF sizes; unknown geometry stays conservative',()=>{
 const d=parseLocalDevices(devices);
 const g={...model,bytes:20000*MiB,knownWire:true,layerWireBytes:Array(40).fill(100*MiB),otherWireBytes:100*MiB,
   m:{'a.block_count':40,'a.attention.head_count':8,'a.attention.head_count_kv':2,'a.attention.key_length':128,'a.attention.value_length':128}};
 assert.deepEqual(planTargetGpu({devices:d,help,model:g,ctx:4096}).devices,['ROCm0']);
 assert.deepEqual(planTargetGpu({devices:d,help,model:{...g,knownWire:false},ctx:4096}).devices,['ROCm0','CUDA0']);
});

test('offload receipt keeps separate stdout/stderr framing, retains finite per-card model buffer credit',()=>{
 const r=createOffloadReceipt(['ROCm2','CUDA4']);
 r.push('offloaded 41/','stdout');
 r.push('ROCm2 model buffer size = 200.00 MiB\n','stderr');
 r.push('41 layers to GPU\nCUDA4 model buffer size = 900.00 MiB\n','stdout');
 r.push('ROCm2 model buffer size = 200.00 MiB\n','stderr');
 assert.deepEqual(r.modelBufferMib(),{ROCm2:200,CUDA4:900});
 assert.equal(r.result().total,41);
});

test('manual CUDA-only route works without claiming AMD or changing automatic mixed preference',()=>{
 const d=parseLocalDevices(devices,{explicitIds:['CUDA1']});
 const g={arch:'a',bytes:8000*MiB,knownWire:true,layerWireBytes:[3000*MiB,4000*MiB],otherWireBytes:1000*MiB,m:{'a.block_count':2,'a.context_length':262144,'a.attention.head_count':8,'a.embedding_length':1024}};
 const p=planTargetGpu({devices:d,help,model:g,ctx:4096});
 assert.deepEqual(p.devices,['CUDA1']);assert.equal(p.mode,'none');assert.equal(p.capacityEstimate.primaryDevice,'CUDA1');assert.ok(p.capacityEstimate.primaryOnlyMaxContext>4096);assert.equal(p.capacityEstimate.amdOnlyMaxContext,undefined);
 assert.throws(()=>planTargetGpu({devices:d,help,model:g,mode:'cuda'}),/mixed/i);
 assert.equal(parseLocalDevices(devices).amd.id,'ROCm0');
});

test('external LoRA setup validates explicit scale support, duplicate files and replacement identity',async t=>{
 const {planExternalLoras}=await import('../server/llama-target-plan.mjs'),{mkdtempSync,rmSync,writeFileSync}=await import('node:fs'),{tmpdir}=await import('node:os'),{join}=await import('node:path');
 const dir=mkdtempSync(join(tmpdir(),'lora-plan-'));t.after(()=>rmSync(dir,{recursive:true,force:true}));
 const adapter=join(dir,'a.gguf');writeFileSync(adapter,'fixture');
 assert.throws(()=>planExternalLoras([{path:adapter,scale:0.4}],help),/LoRA/);
 assert.throws(()=>planExternalLoras([adapter,adapter],help+' --lora'),/Duplicate/);
 const plan=planExternalLoras([{path:adapter,scale:0.4}],help+' --lora-scaled');assert.deepEqual(plan.args,['--lora-scaled',adapter,'0.4']);plan.assertCurrent();
 writeFileSync(adapter,'changed');assert.throws(plan.assertCurrent,/changed/);
});

test('explicit K/V widths need no embedding assumption in a deep GGUF layer plan',()=>{
 const d=parseLocalDevices(devices),n=4192;
 const g={arch:'future',bytes:n*MiB,knownWire:true,otherWireBytes:0,layerWireBytes:Array(n).fill(MiB),
  m:{'future.block_count':n,'future.attention.head_count':16384,'future.attention.head_count_kv':1,'future.attention.key_length':24,'future.attention.value_length':8}};
 const p=planTargetGpu({devices:d,help,model:g,ctx:16384,mode:'cuda',amdCapMib:14336});
 assert.ok(p.partition);assert.ok(p.capacityEstimate);
 assert.equal(p.capacityEstimate.amdOnlyMaxContext,Math.floor(((Math.min(15200,14336)-1024)*MiB-n*MiB)/(2*n*32)));
});
