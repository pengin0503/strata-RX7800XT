// This receipt is from the installed KFD binary without loading a model or
// opening a GPU. Neither the compiled marker nor a file's presence proves
// runtime execution, model quality, or speed.
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { realpathSync, statSync } from 'node:fs';
import { join } from 'node:path';
const run=promisify(execFile);

const specs=new Map([
 [2,{name:'Q4_0',enable_env:'STRATA_KFD_Q4_0_PROJECTION',
     cuda_enable_env:'STRATA_CUDA_SM86_Q4_0_FFN',
     required_hsaco:['glimmer_q4_0_projection_gfx1101.gfx1101.hsaco']}],
 [8,{name:'Q8_0',enable_env:'STRATA_KFD_Q8_PROJECTION',
     cuda_enable_env:'STRATA_CUDA_SM86_Q8_FFN',
     required_hsaco:['glimmer_dflash2_gfx1101.gfx1101.hsaco','glimmer_q8_projection_gfx1101.gfx1101.hsaco']}],
]);

export function projectionFlagsEnabled(wires,env=process.env,{mixed=false}={}) {
 return wires.length>0&&wires.every(w=>{
  const spec=specs.get(w);
  return spec&&env[spec.enable_env]==='1'&&(!mixed||env[spec.cuda_enable_env]==='1');
 });
}

export function validateProjectionCapabilities(receipt,wires,env,{mixed=false}={}) {
 if(!receipt||receipt.schema!==1||receipt.scope!=='compiled_native_projection_adapter'||
    receipt.runtime_verified!==false||receipt.model_graph_verified!==false||
    !Array.isArray(receipt.formats)||receipt.formats.length>32||
    new Set(receipt.formats.map(f=>f?.wire)).size!==receipt.formats.length||
    !projectionFlagsEnabled(wires,env,{mixed}))throw new Error('Native projection capability is not enabled or verified at compile time.');
 const modules=new Set();
 for(const w of wires){
   const spec=specs.get(w),f=receipt.formats.find(f=>f?.wire===w);
   if(!f||f.name!==spec.name||f.compiled_adapter!==true||f.enable_env!==spec.enable_env||
      f.requires_repack!==true||f.enable_value!=='1'||!Array.isArray(f.required_symbols)||f.required_symbols.length!==3||new Set(f.required_symbols).size!==3||!f.required_symbols.every(n=>typeof n==='string'&&/^[A-Za-z0-9_]+$/.test(n))||f.cuda_enable_env!==spec.cuda_enable_env||
      (mixed&&f.cuda_ffn_compiled!==true)||!Array.isArray(f.required_hsaco)||
      f.required_hsaco.length!==spec.required_hsaco.length||
      new Set(f.required_hsaco).size!==spec.required_hsaco.length||
      !spec.required_hsaco.every(m=>f.required_hsaco.includes(m)))
    throw new Error('Installed KFD binary does not declare the required native projection capability.');
   for(const m of spec.required_hsaco)modules.add(m);
 }
 return [...modules];
}

function identity(path) {
 const real=realpathSync(path),st=statSync(real,{bigint:true});
 if(!st.isFile()||st.size<=0n)throw new Error('Native projection artifact is not a nonempty regular file.');
 return JSON.stringify([real,st.dev.toString(),st.ino.toString(),st.size.toString(),st.mtimeNs.toString(),st.ctimeNs.toString()]);
}

export async function probeNativeProjectionCapabilities(bin,kernelDir,wires,env,signal,{mixed=false}={}) {
 const binary=identity(bin);
 const {stdout}=await run(bin,['--native-projection-capabilities'],{env,signal,timeout:2000,maxBuffer:16384});
 const modules=validateProjectionCapabilities(JSON.parse(stdout),wires,env,{mixed});
 const artifacts=modules.map(m=>join(kernelDir,m));
 const values=artifacts.map(identity);
 const assertCurrent=()=>{
   if(identity(bin)!==binary||artifacts.some((p,i)=>identity(p)!==values[i]))
     throw new Error('Native projection binary or HSACO changed during launch preparation.');
 };
 signal.throwIfAborted();
 assertCurrent();
 return {assertCurrent};
}
