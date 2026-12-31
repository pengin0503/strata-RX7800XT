import { analyzeGlimmerProfile } from './gguf-native-profile.mjs';
import { projectionFlagsEnabled } from './native-projection-capabilities.mjs';
import { isSwiftTrunk } from './swift-desktop.mjs';
import { readdirSync, realpathSync, statSync } from 'node:fs';
import { basename, dirname, extname, join } from 'node:path';
import { inspectGgufSet, inspectGgufSetAsync, inspectLocalModel, findNamedShardAlias } from './local-models.mjs';

const splitName = input => basename(input).match(/^(.*)-\d{5}-of-(\d{5})(\.gguf)$/i);
function describe(input, path = realpathSync(input), receipt = {}) {
  const inputExt = extname(input).toLowerCase();
  const ext = inputExt === '.gguf' ? '.gguf' : extname(path).toLowerCase();
  if (ext !== '.gguf') {
    if (!['.mix', '.mix1', '.strata'].includes(ext)) return null;
    const preview=inspectLocalModel(path), file=preview.variant.local.files[0];
    receipt.key=JSON.stringify([file.identity]);
    return {path,name:basename(path),sizeBytes:file.bytes,engine:'native',quant:ext.slice(1).toUpperCase(),shards:1,route:{evidence:'container-prefix-only'}};
  }
  return describeGguf(inspectGgufSet(ggufEntry(input,path)),receipt);
}
function ggufEntry(input,path){
 // Preserve lexical split aliases; ordinary symlinks into a canonical
 // split set may still resolve to the target set. Auxiliary names never
 // bypass the picker’s explicit refusal.
 return extname(input).toLowerCase()==='.gguf'?input:path;
}
async function describeAsync(input,path=realpathSync(input),receipt={},signal){
 const ext=extname(input).toLowerCase()==='.gguf'?'.gguf':extname(path).toLowerCase();
 if(ext!=='.gguf')return describe(input,path,receipt);
 return describeGguf(await inspectGgufSetAsync(ggufEntry(input,path),{signal}),receipt);
}
function describeGguf(model,receipt){
  const { file, arch, bytes, count, quant, files, tensorTypes } = model;
  // Dedupe complete ordered backing sets, not the first shard. Distinct
  // quantized variants can share one metadata/weight shard via symlinks.
  receipt.key=JSON.stringify(files.map(shard=>shard.identity));
  const { engine, engineWarning, experimentalWires, experimentalFfnWires }=classifyGguf(model);
  return {
    path: file, name: basename(file), architecture: arch, sizeBytes: bytes, shards: count, quant,
    engine, route: { evidence: 'candidate', tensorTypes, ...(experimentalWires.length?{experimentalWires,experimentalFfnWires}: {}) }, ...(engineWarning ? { engineWarning } : {}),
  };
}

// One metadata-driven classification for both the picker and API auto launch.
export function classifyGguf(model, {env=process.env}={}) {
  const {arch,count}=model;
  const archNorm = String(arch ?? '').toLowerCase();
  const isGlimmerArch = archNorm === 'muse-glimmer' || archNorm === 'muse_glimmer' || archNorm === 'museglimmer';
  const isSwift = isSwiftTrunk(model);
  const analysis=isGlimmerArch&&count===1?analyzeGlimmerProfile(model):null;
  const experimentalWires=analysis?.experimentalWires??[];
  const experimentalFfnWires=analysis?.experimentalFfnWires??[];
  const experimentalEnabled=projectionFlagsEnabled(experimentalWires,env);
  const mismatch=analysis?.mismatch??(experimentalWires.length? `Native projection shape/encoding mismatch: ${analysis.firstExperimentalRole}`:null);
  const engine = isSwift ? 'swift' : isGlimmerArch && count === 1 && (!mismatch||experimentalEnabled) ? 'glimmer' : 'llama';
  const engineWarning = experimentalEnabled ? 'Experimental native projection candidate; the installed KFD binary and kernel artifacts must be validated before launch.'
    : isGlimmerArch && count > 1
    ? 'Split Muse Glimmer GGUF requires single-file pack for the native Glimmer engine.'
    : mismatch || (/plamo[-_]?3/.test(archNorm)
      ? 'PLaMo-3 uses the dedicated PLaMo-3 engine / pack.'
      : (archNorm === 'qwen4exp' && !isSwift)
        ? 'This Qwen4 GGUF does not match the pinned Swift trunk profile.'
        : undefined);
  return {engine,engineWarning,experimentalWires,experimentalFfnWires};
}

const rank=e=>({glimmer:0,swift:1,native:2,llama:3}[e]??4);
const sortedModels=models=>[...models.values()].sort((a,b)=>rank(a.engine)-rank(b.engine)||a.name.localeCompare(b.name));
function* candidates(items){
 const inspected=new Set();
 for(const item of items){
   if(item.kind!=='model')continue;
   const split=splitName(item.path);
   const group=split?join(dirname(item.path),`${split[1]}-00001-of-${split[2]}${split[3]}`):null;
   if(group&&inspected.has(group))continue;
   let realPath;
   try{realPath=realpathSync(item.path);}catch{continue;}
   // Ordinary aliases to the same validated monolithic target need just one header scan. Preserve split lexical sets independently.
   const named=!group&&item.path!==realPath&&extname(item.path).toLowerCase()==='.gguf'?findNamedShardAlias(item.path,realPath):null;
   const key=group??(named?join(dirname(named),basename(named).replace(/-\d{5}-of-/i,'-00001-of-')):realPath);
   if(inspected.has(key))continue;
   inspected.add(key);
   yield [item.path,realPath];
 }
}
export function desktopModels(items){
 const models=new Map();
 for(const [input,real] of candidates(items)){
   try{
     const receipt={},model=describe(input,real,receipt);
     if(model&&!models.has(receipt.key))models.set(receipt.key,model);
   }catch{/* refused candidate memoized by lexical set */}
 }
 return sortedModels(models);
}

export async function desktopModelsAsync(items,{signal}={}){
 signal?.throwIfAborted();
 const models=new Map();
 for(const [input,real] of candidates(items)){
   signal?.throwIfAborted();
   try{
     const receipt={},model=await describeAsync(input,real,receipt,signal);
     if(model&&!models.has(receipt.key))models.set(receipt.key,model);
   }catch{signal?.throwIfAborted();}
 }
 return sortedModels(models);
}

export async function previewDesktopModel(path, nativePreview, {signal}={}) {
  signal?.throwIfAborted();
  let stat=statSync(path);
  if (stat.isDirectory()) {
    const items = readdirSync(path, { withFileTypes: true })
      .filter(d => (d.isFile() || d.isSymbolicLink()) && ['.gguf','.strata','.mix','.mix1'].includes(extname(d.name).toLowerCase()))
      .map(d => ({ kind: 'model', path: join(path, d.name) }));
    const choices = await desktopModelsAsync(items,{signal});
    if (choices.length > 1) return { path, choices };
    if (choices.length === 1) {
      const localModel = choices[0];
      if (localModel.architecture) return { path: localModel.path, localModel };
      path = localModel.path;
      stat=statSync(path);
    }
  }
  if (/\.gguf$/i.test(path)) {
    const localModel = await describeAsync(path,undefined,{},signal);
    return { path: localModel.path, localModel };
  }
  signal?.throwIfAborted();
  return { path, preview: await nativePreview(path) };
}
