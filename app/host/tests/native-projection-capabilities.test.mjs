import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync,writeFileSync,readFileSync,rmSync,renameSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { execFileSync } from 'node:child_process';
import { nativeGgufFixture } from './helpers/local-gguf.mjs';
import { inspectGgufSet } from '../server/local-models.mjs';
import { classifyGguf } from '../server/desktop-model-picker.mjs';
import { nativeProjectionRegistry } from '../server/native-projection-registry.mjs';
import { validateProjectionCapabilities,probeNativeProjectionCapabilities } from '../server/native-projection-capabilities.mjs';

const q4={wire:2,name:'Q4_0',compiled_adapter:true,requires_repack:true,
 enable_env:'STRATA_KFD_Q4_0_PROJECTION',enable_value:'1',
 cuda_enable_env:'STRATA_CUDA_SM86_Q4_0_FFN',cuda_ffn_compiled:true,
 required_symbols:['glimmer_repack_q4_0_tile16_kernel','glimmer_q4_0_tile16_m16_kernel','glimmer_q4_0_tile16_m32_kernel'],
 required_hsaco:['glimmer_q4_0_projection_gfx1101.gfx1101.hsaco']};
const q8={wire:8,name:'Q8_0',compiled_adapter:true,requires_repack:true,
 enable_env:'STRATA_KFD_Q8_PROJECTION',enable_value:'1',
 cuda_enable_env:'STRATA_CUDA_SM86_Q8_FFN',cuda_ffn_compiled:true,
 required_symbols:['29repack_q8_0_tile16_soa_kernel','df2_gemm_wmma_q8_0_tile16_kernel','glimmer_q8_tile16_m32_kernel'],
 required_hsaco:['glimmer_dflash2_gfx1101.gfx1101.hsaco','glimmer_q8_projection_gfx1101.gfx1101.hsaco']};
const receipt={schema:1,scope:'compiled_native_projection_adapter',runtime_verified:false,model_graph_verified:false,formats:[q4,q8]};
const env={...process.env,...Object.fromEntries(nativeProjectionRegistry.flatMap(f=>[[f.enable_env,'1'],[f.cuda_enable_env,'1']]))};
function tmp(t){const d=mkdtempSync(join(tmpdir(),'projection-'));t.after(()=>rmSync(d,{recursive:true,force:true}));return d;}

test('Q4/Q8 Glimmer remains an external candidate unless both needed native flags are explicit',t=>{
 const dir=tmp(t),path=join(dir,'new.gguf');
 nativeGgufFixture(path,'glimmer',([n,k,d])=>[n,n==='blk.0.ffn_gate.weight'?2:n==='blk.1.attn_q.weight'?8:k,d]);
 const model=inspectGgufSet(path);
 assert.equal(classifyGguf(model,{env:{}}).engine,'llama');
 assert.equal(classifyGguf(model,{env:{[q4.enable_env]:'1'}}).engine,'llama');
 const chosen=classifyGguf(model,{env});
 assert.equal(chosen.engine,'glimmer');
 assert.deepEqual(chosen.experimentalWires,[2,8]);
 assert.match(chosen.engineWarning,/Experimental/);
});

test('generated native registry admits new codec roles without a second picker table',t=>{
 const path=join(tmp(t),'newest.gguf');
 nativeGgufFixture(path,'glimmer',([name,type,shape])=>[name,name==='blk.0.ffn_gate.weight'?3:name==='blk.1.attn_q.weight'?20:type,shape]);
 const model=inspectGgufSet(path),chosen=classifyGguf(model,{env});
 assert.equal(chosen.engine,'glimmer');
 assert.deepEqual(chosen.experimentalWires,[3,20]);
 assert.deepEqual(chosen.experimentalFfnWires,[3]);
 assert.equal(classifyGguf(model,{env:{}}).engine,'llama');
});

test('compiled receipt validates exact flag, module set and mixed CUDA capability independently',()=>{
 assert.equal(validateProjectionCapabilities(receipt,[2,8],env,{mixed:true}).length,3);
 const modified=(f,field,value)=>({...receipt,formats:[{...f,[field]:value},q8]});
 for(const [field,value] of [['compiled_adapter',false],['cuda_ffn_compiled',false],['enable_value','true'],['required_hsaco',['../file']],['required_symbols',[]]]){
  assert.throws(()=>validateProjectionCapabilities(modified(q4,field,value),[2],env,{mixed:true}));
 }
 assert.throws(()=>validateProjectionCapabilities({...receipt,runtime_verified:true},[2],env));
 assert.throws(()=>validateProjectionCapabilities(receipt,[2],{...env,[q4.cuda_enable_env]:'0'},{mixed:true}));
 assert.deepEqual(validateProjectionCapabilities(modified(q4,'cuda_ffn_compiled',false),[2],env),q4.required_hsaco);
});

test('only actual FFN roles require a CUDA adapter when other experimental projections stay on AMD',t=>{
 const dir=tmp(t),path=join(dir,'attn.gguf');
 nativeGgufFixture(path,'glimmer',([name,type,shape])=>[name,name==='blk.0.attn_q.weight'?2:name==='blk.1.ffn_gate.weight'?8:type,shape]);
 const model=inspectGgufSet(path);
 const chosen=classifyGguf(model,{env});
 assert.deepEqual(chosen.experimentalWires,[2,8]);
 assert.deepEqual(chosen.experimentalFfnWires,[8]);
 const restricted={...receipt,formats:[{...q4,cuda_ffn_compiled:false},q8]};
 assert.equal(validateProjectionCapabilities(restricted,[2,8],{...env,[q4.cuda_enable_env]:'0'},{mixed:true,mixedWires:[8]}).length,3);
 assert.throws(()=>validateProjectionCapabilities(restricted,[2,8],env,{mixed:true}));
 assert.throws(()=>validateProjectionCapabilities({...receipt,formats:[{...q4,required_symbols:['forged_repack','forged_m16','forged_m32']},q8]},[2],env));
});

test('capability receipt is reused for the same executable/environment, not across binary replacement',async t=>{
 const dir=tmp(t),bin=join(dir,'strata-glimmer-kfd'),count=join(dir,'count');
 const code='#!/usr/bin/env node\nrequire("node:fs").appendFileSync('+JSON.stringify(count)+',"x");console.log('+JSON.stringify(JSON.stringify(receipt))+');\n';
 writeFileSync(bin,code,{mode:0o755});
 for(const m of q4.required_hsaco)writeFileSync(join(dir,m),'mock');
 const doProbe=()=>probeNativeProjectionCapabilities(bin,dir,[2],env,new AbortController().signal);
 await doProbe();await doProbe();assert.equal(readFileSync(count,'utf8'),'x');
 writeFileSync(bin,code+'// replaced\n',{mode:0o755});
 await doProbe();assert.equal(readFileSync(count,'utf8'),'xx');
});

test('installed capability probe binds binary and all module identities across preparation',async t=>{
 const dir=tmp(t),bin=join(dir,'strata-glimmer-kfd');
 writeFileSync(bin,'#!/usr/bin/env node\nconsole.log('+JSON.stringify(JSON.stringify(receipt))+');\n',{mode:0o755});
 for(const f of [q4,q8])for(const m of f.required_hsaco)writeFileSync(join(dir,m),'mock');
 const proof=await probeNativeProjectionCapabilities(bin,dir,[2,8],env,new AbortController().signal,{mixed:true});
 proof.assertCurrent();
 const p=join(dir,'replacement');writeFileSync(p,'mock');renameSync(p,join(dir,q8.required_hsaco[0]));
 assert.throws(proof.assertCurrent,/changed/);
 await assert.rejects(probeNativeProjectionCapabilities(bin,join(dir,'missing'),[2],env,new AbortController().signal));
});

test('real compiled capability receipt, when explicitly provided', {skip:!process.env.STRATA_TEST_KFD_NATIVE_PROJECTION_CAPS},()=>{
 const parsed=JSON.parse(execFileSync(process.env.STRATA_TEST_KFD_NATIVE_PROJECTION_CAPS,['--native-projection-capabilities'],{encoding:'utf8'}));
 const all= nativeProjectionRegistry.map(r=>r.wire);
 const modules=new Set(nativeProjectionRegistry.flatMap(r=>r.required_hsaco));
 assert.deepEqual(new Set(validateProjectionCapabilities(parsed,all,env)),modules);
});

test('Auto selects the checked experimental KFD binary and refusal preserves a running model',async t=>{
 const {createGlimmerLauncher}=await import('../server/glimmer-launcher.mjs');
 const {createServer}=await import('node:net');const {once}=await import('node:events');
 const socket=createServer().listen(0,'127.0.0.1');await once(socket,'listening');const {port}=socket.address();
 await new Promise(r=>socket.close(r));
 const dir=tmp(t),bin=join(dir,'strata-glimmer-kfd'),modelPath=join(dir,'new.gguf');
 nativeGgufFixture(modelPath,'glimmer',([name,type,dims])=>[name,name==='blk.0.ffn_gate.weight'?2:type,dims]);
 for(const stem of ['glimmer_e2e','glimmer_attention','glimmer_dflash2'])writeFileSync(join(dir,stem+'_gfx1101.gfx1101.hsaco'),'mock');
 const q4Module=join(dir,q4.required_hsaco[0]);writeFileSync(q4Module,'mock');
 writeFileSync(bin,`#!/usr/bin/env node
 if(process.argv.includes('--native-projection-capabilities')){console.log(${JSON.stringify(JSON.stringify(receipt))});process.exit(0);}
 const get=k=>process.argv[process.argv.indexOf(k)+1];
 require('node:http').createServer((req,res)=>res.end(JSON.stringify({status:'ok',backend:'kfd-native',model:'checked',model_path:get('--model'),max_ctx:Number(get('--ctx')),dflash2:false}))).listen(Number(get('--port')),'127.0.0.1');
 `,{mode:0o755});
 const patch={STRATA_GLIMMER_KFD_BIN:bin,STRATA_GLIMMER_BIN:bin,STRATA_GLIMMER_HSACO_DIR:dir,[q4.enable_env]:'1'};
 const before={};for(const [k,v] of Object.entries(patch)){before[k]=process.env[k];process.env[k]=v;}
 const launcher=createGlimmerLauncher({rootDir:dir,dataDir:dir});
 try{
   const opts={backend:'auto',modelPath,ctx:512,port,gpu2:'off',dflash2:false};
   const live=await launcher.start(opts);
   assert.equal(live.activeConfig.backend,'kfd');
   assert.equal(live.live.model_path,modelPath);
   writeFileSync(q4Module,'');
   await assert.rejects(launcher.start({...opts,backend:'kfd'}),/nonempty regular file/);
   assert.equal((await launcher.status()).managedPid,live.managedPid);
 }finally{
   await launcher.stop();
   for(const [k,v] of Object.entries(before)){if(v===undefined)delete process.env[k];else process.env[k]=v;}
 }
});

test('newer binaries can advertise extra adapters without granting them local execution',()=>{
 const extras=Array.from({length:80},(_,i)=>({wire:100+i}));
 const newer={...receipt,formats:[...extras,...receipt.formats]};
 assert.deepEqual(validateProjectionCapabilities(newer,[2],env),q4.required_hsaco);
 assert.throws(()=>validateProjectionCapabilities(newer,[100],env));
 for(const f of [null,{wire:2},{wire:NaN},{wire:0x100000000}])
   assert.throws(()=>validateProjectionCapabilities({...newer,formats:[...newer.formats,f]},[2],env));
});
