// This receipt is from the installed KFD binary without loading a model or
// opening a GPU. Neither the compiled marker nor a file's presence proves
// runtime execution, model quality, or speed.
import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { promisify } from 'node:util';
import { realpathSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { nativeProjectionRegistry } from './native-projection-registry.mjs';
const run=promisify(execFile);

const specs=new Map(nativeProjectionRegistry.map(f=>[f.wire,f]));
export const nativeExperimentalWires=Object.freeze(nativeProjectionRegistry.map(f=>f.wire));
export function anyProjectionFlagEnabled(env=process.env){
 return nativeProjectionRegistry.some(f=>env[f.enable_env]==='1');
}

export function projectionFlagsEnabled(wires,env=process.env,{mixed=false,mixedWires=wires}={}) {
 return Array.isArray(wires)&&wires.length>0&&Array.isArray(mixedWires)&&wires.every(w=>{
  const spec=specs.get(w);
  return spec&&env[spec.enable_env]==='1'&&(!mixed||!mixedWires.includes(w)||env[spec.cuda_enable_env]==='1');
 });
}

export function validateProjectionCapabilities(receipt,wires,env,{mixed=false,mixedWires=wires}={}) {
 if(!receipt||receipt.schema!==1||receipt.scope!=='compiled_native_projection_adapter'||
    receipt.runtime_verified!==false||receipt.model_graph_verified!==false||
    !Array.isArray(wires)||new Set(wires).size!==wires.length||!Array.isArray(receipt.formats)||
    !Array.isArray(mixedWires)||mixedWires.some(w=>!wires.includes(w))||!projectionFlagsEnabled(wires,env,{mixed,mixedWires}))throw new Error('Native projection capability is not enabled or verified at compile time.');
 const formats=new Map();
 for(const f of receipt.formats){
   if(!Number.isSafeInteger(f?.wire)||f.wire<0||f.wire>0xffffffff||formats.has(f.wire))throw new Error('Malformed or duplicated native projection wire.');
   formats.set(f.wire,f);
 }
 const modules=new Set();
 for(const w of wires){
   const spec=specs.get(w),f=formats.get(w);
   if(!f||f.name!==spec.name||f.compiled_adapter!==true||f.enable_env!==spec.enable_env||
      f.requires_repack!==true||f.enable_value!=='1'||!Array.isArray(f.required_symbols)||f.required_symbols.length!==spec.required_symbols.length||new Set(f.required_symbols).size!==spec.required_symbols.length||!spec.required_symbols.every(n=>f.required_symbols.includes(n))||f.cuda_enable_env!==spec.cuda_enable_env||
      (mixed&&mixedWires.includes(w)&&f.cuda_ffn_compiled!==true)||!Array.isArray(f.required_hsaco)||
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

// A successful compiled receipt is immutable for the same executable and
// complete environment. The required module identity is *never* cached.
const capabilityCache=new Map();
const MAX_CAPABILITY_ENTRIES=8;
function cacheKey(binary,env){
 return binary+':'+createHash('sha256').update(JSON.stringify(Object.entries(env).sort(([a],[b])=>a.localeCompare(b)))).digest('hex');
}
function remember(key,receipt){
 capabilityCache.delete(key);
 capabilityCache.set(key,receipt);
 while(capabilityCache.size>MAX_CAPABILITY_ENTRIES)capabilityCache.delete(capabilityCache.keys().next().value);
}

export async function probeNativeProjectionCapabilities(bin,kernelDir,wires,env,signal,{mixed=false,mixedWires=wires}={}) {
 const binary=identity(bin), key=cacheKey(binary,env);
 signal.throwIfAborted();
 let receipt=capabilityCache.get(key);
 if(!receipt){
   const {stdout}=await run(bin,['--native-projection-capabilities'],{env,signal,timeout:2000,maxBuffer:1024*1024});
   receipt=JSON.parse(stdout);
 }
 const modules=validateProjectionCapabilities(receipt,wires,env,{mixed,mixedWires});
 const artifacts=modules.map(m=>join(kernelDir,m));
 const values=artifacts.map(identity);
 const assertCurrent=()=>{
   if(identity(bin)!==binary||artifacts.some((p,i)=>identity(p)!==values[i]))
     throw new Error('Native projection binary or HSACO changed during launch preparation.');
 };
 signal.throwIfAborted();
 assertCurrent();
 remember(key,receipt);
 return {assertCurrent};
}
