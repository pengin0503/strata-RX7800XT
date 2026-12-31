/** Local GGUF, STRATA, and MIX references. Adding/removing a reference never copies or deletes the user's weights. */
import { closeSync, constants, fstatSync, lstatSync, mkdirSync, openSync, readSync, readdirSync, readFileSync, readlinkSync, realpathSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { createHash,randomUUID } from 'node:crypto';
import { basename, dirname, extname, isAbsolute, join,resolve } from 'node:path';
import { homedir } from 'node:os';
import { ggufStatIdentity, readGGUF } from './gguf.mjs';
import { modelFileTypes as QUANTS } from './gguf-wire-registry.mjs';
import { inspectInWorker } from './gguf-inspection-service.mjs';

const STRATA_MAGIC = Buffer.from([0x53, 0x54, 0x52, 0x41, 0x54, 0x41, 0x00, 0x01]);
export const STRATA_MIN_BYTES = 32;
export const MIX_MIN_BYTES = 16;
/** A name the person sees: printable characters only, no path separators, at most 160 characters. */
export const cleanLabel = value => String(value ?? '').replace(/[\x00-\x1f\x7f\\/]/g, ' ').replace(/\s+/g, ' ').trim().slice(0, 160);
const clean = value => String(value ?? '').replace(/[\x00-\x1f\x7f]/g, ' ').trim().slice(0, 160);
const safeNonNeg = value => (typeof value === 'number' && Number.isFinite(value) && value >= 0 ? value : 0);

function fullPath(input, preserveGgufAlias = false) {
  if (typeof input !== 'string' || !input.trim() || input.includes('\0')) {
    throw new Error('Choose a model file or enter its full path.');
  }
  const path = input.trim().replace(/^~(?=$|[\\/])/, homedir());
  if (!isAbsolute(path)) throw new Error('Enter a full path.');
  // GGUF intake resolves and validates the complete lexical set itself.
  // Avoid a redundant filesystem walk before its cache/preflight.
  if(preserveGgufAlias&&/\.gguf$/i.test(path))return path;
  try {
    return realpathSync(path);
  } catch {
    throw new Error('This file or folder is unavailable. Check its location and permissions.');
  }
}

export function browseLocalModels(input,{offset=0,query=""}={}) {
  if(!Number.isSafeInteger(offset)||offset<0)throw new Error("Invalid model directory offset.");
  const filter=typeof query==="string"?query.trim().toLocaleLowerCase():"";
  const directory = fullPath(input);
  if (!statSync(directory).isDirectory()) throw new Error('Choose a folder to browse.');
  const entries = readdirSync(directory, { withFileTypes: true })
    .filter(e => !e.name.startsWith('.'))
    .map(e => {
      try {
        const path = join(directory,e.name);
        const modelExt=['.gguf','.strata','.mix','.mix1'].includes(extname(e.name).toLowerCase());
        // Dirent already tells us about ordinary folders and unrelated
        // regular files. Stat only model candidates and ambiguous/symlink
        // entries, retaining size/target checks for actual models.
        if(e.isDirectory())return {name:e.name,path,kind:'folder'};
        if(e.isFile())return modelExt?{name:e.name,path,kind:'model'}:null;
        const s=statSync(path);
        if (s.isDirectory()) return { name: e.name, path, kind: 'folder' };
        if (s.isFile() && modelExt) {
          return { name: e.name, path, kind: 'model', bytes: s.size };
        }
      } catch {}
      return null;
    })
    .filter(Boolean)
    .sort((a, b) => (a.kind === 'folder' ? 0 : 1) - (b.kind === 'folder' ? 0 : 1) || a.name.localeCompare(b.name));
  const totalModels=entries.reduce((n,e)=>n+Number(e.kind==='model'),0);
  const matched=filter?entries.filter(e=>e.name.toLocaleLowerCase().includes(filter)):entries;
  const nextOffset=offset+1000<matched.length?offset+1000:null;
  const page=matched.slice(offset,offset+1000).flatMap(e=>{
    if(e.kind!=='model'||e.bytes!==undefined)return [e];
    try{const s=statSync(e.path);return s.isFile()?[{...e,bytes:s.size}]:[];}catch{return [];}
  });
  return {directory,parent:dirname(directory)===directory?null:dirname(directory),entries:page,truncated:nextOffset!==null,offset,nextOffset,query:filter,totalEntries:matched.length,totalModels};
}

// Preview, add-reference, picker and native-launch may inspect the same
// tokenizer/tensor directory more than once. Retain only the validated compact
// summary, never tensor names or weights. Revalidate *every* alias and inode
// with nanosecond stamps before using it; users can replace/retarget GGUFs.
const ggufSetCache = new Map();
const MAX_GGUF_SETS = 16, MAX_GGUF_SUMMARY_BYTES = 2 * 1024 ** 2, MAX_GGUF_CACHE_BYTES=8 * 1024 ** 2;
let ggufCacheBytes=0;
function deleteGgufSet(key){
 const entry=ggufSetCache.get(key);
 if(entry){ggufCacheBytes-=entry.charge;ggufSetCache.delete(key);}
}
export function createFileReadinessProbe({stat=statSync,realpath=realpathSync}={}){
 const stats=new Map(),aliases=new Map(),namedAliases=new Map();
 const cached=(map,key,read)=>{
   if(!map.has(key)){try{map.set(key,read(key));}catch{map.set(key,null);}}
   return map.get(key);
 };
 return {stat:path=>cached(stats,path,p=>stat(p,{bigint:true})),realpath:path=>cached(aliases,path,realpath),namedAlias:(path,real)=>cached(namedAliases,path,p=>findNamedShardAlias(p,real))};
}
function currentGgufFile(file,probe=null) {
  try {
    const readAlias=p=>probe?probe.realpath(p):realpathSync(p);
    if(file.alias&&readAlias(file.alias)!==file.path)return false;
    if(file.aliases&&(!Array.isArray(file.aliases)||file.aliases.some(p=>readAlias(p)!==file.path)))return false;
    const namedAlias=p=>probe?.namedAlias?probe.namedAlias(p,file.path):findNamedShardAlias(p,file.path);
    if(file.aliasBindings&&Object.entries(file.aliasBindings).some(([p,named])=>namedAlias(p)!==named))return false;
    // Older saved alias records kept only the final backing inode. Bind an
    // ordinary alias to its original lexical shard whenever that name is
    // available, rather than accepting a different split set sharing it.
    const oldNamed=file.alias??file.path;
    if(/-\d{5}-of-\d{5}\.gguf$/i.test(basename(oldNamed))&&file.aliases?.some(p=>!Object.hasOwn(file.aliasBindings??{},p)&&namedAlias(p)!==oldNamed))return false;
    const s=probe?probe.stat(file.path):statSync(file.path,{bigint:true});
    return !!s?.isFile() && ggufStatIdentity(s) === file.identity;
  } catch { return false; }
}
export function assertGgufSetCurrent(model) {
  if (!model?.files?.length || !model.files.every(f=>currentGgufFile(f)))
    throw new Error('GGUF changed during launch preparation; try again.');
}
function copyGgufSummary(model) {
  // The metadata reader publishes scalar values and bounded array counts only.
  // Preserve the null prototype and isolate the few nested containers without
  // a general-purpose structured-clone serialization of every tensor role.
  const m=Object.create(null);
  for(const [key,v] of Object.entries(model.m))m[key]=v&&typeof v==='object'?{...v,...(Array.isArray(v.values)?{values:v.values.slice()}: {})}:v;
  const nativeRoles=new Map();
  for(const [key,v] of model.nativeRoles)nativeRoles.set(key,{type:v.type,shape:v.shape.slice()});
  return {...model,m,nativeRoles,layerWireBytes:model.layerWireBytes.slice(),files:model.files.map(f=>({...f,...(f.aliases?{aliases:[...f.aliases]}:{}),...(f.aliasBindings?{aliasBindings:{...f.aliasBindings}}:{})})),names:model.names.slice(),tensorTypes:model.tensorTypes.slice()};
}
function getGgufSet(key) {
  const entry = ggufSetCache.get(key);
  if (!entry) return null;
  if (!entry.model.files.every(f=>currentGgufFile(f))) { deleteGgufSet(key); return null; }
  ggufSetCache.delete(key); ggufSetCache.set(key,entry);
  return copyGgufSummary(entry.model);
}
function putGgufSet(key,model) {
  // Estimate retained summary size without constructing a second serialized
  // metadata document. Container overhead is deliberately conservative.
  let rough=512+model.layerWireBytes.length*8+model.tensorTypes.length*8;
  for(const [k,v] of Object.entries(model.m))rough+=128+k.length*2+
    (typeof v==='string'?v.length*2:Array.isArray(v?.values)?v.values.length*8:0);
  for(const [k,v] of model.nativeRoles)rough+=192+k.length*2+v.shape.length*8;
  for(const f of model.files)rough+=512+2*(f.path.length+(f.alias?.length??0)+f.identity.length+(f.aliases??[]).reduce((n,p)=>n+p.length,0)+Object.entries(f.aliasBindings??{}).reduce((n,[p,q])=>n+p.length+q.length+64,0));
  deleteGgufSet(key);
  if (rough > MAX_GGUF_SUMMARY_BYTES) return model;
  while(ggufSetCache.size>=MAX_GGUF_SETS||ggufCacheBytes+rough>MAX_GGUF_CACHE_BYTES)
    deleteGgufSet(ggufSetCache.keys().next().value);
  ggufSetCache.set(key,{model:copyGgufSummary(model),charge:rough});
  ggufCacheBytes+=rough;
  return model;
}

// A launcher needs the actual shard set, independent of Strata memory estimation.
function ggufSetSelection(file) {
  const ext = extname(file).toLowerCase();
  if (ext !== '.gguf') throw new Error('Select a .strata, .mix, .mix1, or .gguf model file. Folders and adapters cannot be loaded as a chat model.');
  const split = basename(file).match(/^(.*)-(\d{5})-of-(\d{5})(\.gguf)$/i);
  const requested = file;
  const requestedShardDir = dirname(requested);
  let firstAlias = requested;
  if (split) {
    const ordinal = Number(split[2]), count = Number(split[3]);
    if (ordinal < 1 || ordinal > count) throw new Error('Invalid GGUF shard number.');
    firstAlias = join(requestedShardDir, `${split[1]}-00001-of-${split[3]}${split[4]}`);
  }
  return {split,firstAlias,requestedShardDir};
}

/** Preserve a shard name anywhere in a symlink chain (including aliases
 * to Hugging Face blob-backed split snapshots). The real inode is checked
 * again against that complete lexical set before trusting it. */
export function findNamedShardAlias(input,real){
 const splitName=p=>/-\d{5}-of-\d{5}\.gguf$/i.test(basename(p));
 let current=input;const seen=new Set();
 while(!seen.has(current)){
  seen.add(current);
  if(splitName(current))return current;
  try{current=resolve(dirname(current),readlinkSync(current));}catch{break;}
 }
 return splitName(real)?real:null;
}

export function inspectGgufSet(file,{cache=true}={}) {
  const {split,firstAlias,requestedShardDir}=ggufSetSelection(file);
  // The cached complete set already revalidates every alias and inode. Do
  // not stat/access the requested shard and resolve the first shard twice.
  const cached = cache?getGgufSet(firstAlias):null;
  if (cached) return cached;
  // A complete lexical set is a prerequisite for any expensive tokenizer
  // scan. Resolve each member once, including actual inode identity so hard
  // links cannot masquerade as multiple shards.
  const shardPaths=[], seenInodes=new Set();
  const namedCount=split?Number(split[3]):1;
  for(let i=0;i<namedCount;i++){
    const alias=split?join(requestedShardDir,`${split[1]}-${String(i+1).padStart(5,'0')}-of-${split[3]}${split[4]}`):firstAlias;
    try {
      const path=realpathSync(alias), st=statSync(path,{bigint:true});
      if(!st.isFile())throw new Error('not a file');
      const inode=st.dev.toString()+':'+st.ino.toString();
      if(seenInodes.has(inode))throw new Error('Duplicate shard target detected.');
      seenInodes.add(inode);
      shardPaths.push({alias,path,identity:ggufStatIdentity(st)});
    }catch(e){
      if(i===0&&split)throw new Error('The first shard is missing or invalid. Keep all model shards in the same folder.');
      throw new Error(`${basename(alias)}: ${e.message} Keep every shard in the same folder.`);
    }
  }
  file=shardPaths[0].path;
  if(!split&&file!==firstAlias){
    const namedTarget=findNamedShardAlias(firstAlias,file);
    if(namedTarget){
      const model=inspectGgufSet(namedTarget,{cache});
      const backing=model.files.find(f=>f.path===file&&f.identity===shardPaths[0].identity);
      if(!backing||realpathSync(firstAlias)!==file)throw new Error('GGUF split alias changed during inspection; try again.');
      backing.aliases=[...new Set([...(backing.aliases??[]),firstAlias])];
      backing.aliasBindings={...backing.aliasBindings,[firstAlias]:namedTarget};
      assertGgufSetCurrent(model);
      return cache?putGgufSet(firstAlias,model):model;
    }
  }
  const tensorNames=new Set();
  const selected = readGGUF(file, tensorNames);
  const m = selected.metadata;
  const declared = m['split.tensors.count'];
  if ((m['split.count'] ?? 1) !== (split ? Number(split[3]) : 1) || (m['split.no'] ?? 0) !== 0) {
    throw new Error('Split GGUF filenames must include 00001-of-000NN and match their metadata.');
  }
  const rawArch = m['general.architecture'];
  const arch = typeof rawArch === 'string' && rawArch.trim() ? rawArch.trim() : 'custom';
  if (/^(?:clip|dflash2?|mtp|mmproj|draft)$/i.test(arch)) {
    throw new Error('The selected file declares an auxiliary architecture (mmproj/projector/drafter). Select the main chat model instead.');
  }
  if (m['general.type'] && m['general.type'] !== 'model') throw new Error('This is an adapter or auxiliary file. Choose the full model GGUF.');
  const count = m['split.count'] ?? 1;
  if (!Number.isInteger(count) || count < 1 || count > 99999) throw new Error('This split model has an invalid shard count.');
  const files = [], names = [], tensorTypes = new Set(), nativeRoles = new Map();
  let totalTensors = 0, parameters = 0, otherWireBytes=0, knownWire=true;
  const layerCount=m[arch+'.block_count'];
  const layerWireBytes=Number.isSafeInteger(layerCount)&&layerCount>0&&layerCount<=4096?Array(layerCount).fill(0):[];
  for (let i = 0; i < count; i++) {
    const {alias:path,path:realShard,identity}=shardPaths[i];
    let info;
    try {
      info=i===0?selected:readGGUF(realShard,tensorNames);
      if(info.identity!==identity)throw new Error('GGUF changed during metadata inspection; try again.');
    }catch(e){
      throw new Error(`${basename(path)}: ${e.message} Keep every shard in the same folder.`);
    }
    // Like gguf_split_tensors.hpp, trust the first total. Swapped shards may
    // retain an older total or omit it, but cannot claim a larger model.
    const total = info.metadata['split.tensors.count'];
    if (count > 1 && (info.metadata['split.no'] !== i || info.metadata['split.count'] !== count ||
        (total !== undefined && (total < 0 || total > (declared ?? 0))))) {
      throw new Error('The model shards do not form a matching set. Re-download the missing or mismatched shard.');
    }
    if (info.metadata['general.type'] !== undefined && info.metadata['general.type'] !== 'model')
      throw new Error('A model shard declares a non-model type (adapter or auxiliary).');
    if (info.metadata['general.architecture'] && info.metadata['general.architecture'] !== arch) {
      throw new Error('These shards declare different architectures.');
    }
    for (const type of info.tensorTypes) tensorTypes.add(type);
    knownWire=knownWire&&!info.unknownTypes.length;
    otherWireBytes+=info.otherWireBytes;
    for(const [l,n] of info.layerWireBytes){
      if(l>=layerWireBytes.length)knownWire=false;
      else layerWireBytes[l]+=n;
    }
    for (const [name, role] of info.nativeRoles) nativeRoles.set(name,role);
    const shardBytes = safeNonNeg(info.size);
    files.push({ path: realShard, ...(path!==realShard?{alias:path}:{}), bytes: shardBytes, mtimeMs: info.mtimeMs, ctimeMs: info.ctimeMs, identity:info.identity });
    names.push(basename(path));
    totalTensors += safeNonNeg(info.tensorCount);
    parameters += safeNonNeg(info.parameters);
  }
  if (totalTensors < 1 || (declared !== undefined && totalTensors !== declared)) {
    throw new Error('This model is missing tensors or model shards.');
  }
  // Some standalone PLE files use their parent model's architecture and
  // general.type. Reject only a demonstrably auxiliary-only tensor directory.
  let auxiliaryOnly=tensorNames.size>0;
  for(const t of tensorNames)if(!/^(?:per_layer_token_embd(?:_norm)?\.weight|(?:blk\.\d+\.)?[^.]+\.lora_[ab])$/i.test(t)){auxiliaryOnly=false;break;}
  if(auxiliaryOnly)throw new Error('This tensor set contains only PLE or adapter weights, not a standalone model.');
  if (!files.every(f=>currentGgufFile(f))) throw new Error('GGUF changed during metadata inspection; try again.');
  const bytes = files.reduce((sum, f) => sum + f.bytes, 0);
  if(!Number.isSafeInteger(bytes)||!Number.isSafeInteger(parameters))throw new Error('The model size exceeds safe metadata limits.');
  // A split loader discovers siblings from the entry name, not the target of
  // a symlink. Keep the validated lexical first-shard path for launch.
  const launchFile = split || extname(file).toLowerCase()!=='.gguf' ? firstAlias : file;
  const name = clean(m['general.name']) || basename(launchFile).replace(/-00001-of-\d{5}/, '').replace(/\.gguf$/i, '');
  const quant = QUANTS[m['general.file_type']] ?? 'GGUF';
  knownWire=knownWire&&layerWireBytes.length>0&&layerWireBytes.every(n=>Number.isSafeInteger(n)&&n>0)&&Number.isSafeInteger(otherWireBytes)&&
    Number.isSafeInteger(layerWireBytes.reduce((total,n)=>total+n,otherWireBytes));
  const result={ file:launchFile, arch, m, version:selected.version, count, files, names, parameters, bytes, name, quant, layerWireBytes, otherWireBytes, knownWire, tensorTypes:[...tensorTypes].sort((a,b)=>a-b), nativeRoles };
  return cache?putGgufSet(firstAlias,result):result;
}

// Large real GGUFs may contain hundreds of thousands of tokenizer entries.
// Keep the same validated summary and warm cache while moving the cold scan
// to one reusable worker. Tiny fixtures/auxiliary metadata stay synchronous.
export async function inspectGgufSetAsync(file,{signal}={}) {
  signal?.throwIfAborted();
  const {firstAlias,split}=ggufSetSelection(file);
  const cached=getGgufSet(firstAlias);
  if(cached)return cached;
  // stat the first lexical member; the worker validates every member and the
  // actual descriptor before reading any bytes.
  let size;
  try{const stat=lstatSync(firstAlias);size=stat.size;
    // An ordinary tiny symlink may point through a split snapshot to a
    // metadata-only shard with several huge siblings; never scan that set
    // synchronously on the HTTP event loop.
    if(stat.isFile()&&size<1024**2&&!split)return inspectGgufSet(file);
  }catch{return inspectGgufSet(file);}
  const model=await inspectInWorker(firstAlias,{signal});
  signal?.throwIfAborted();
  assertGgufSetCurrent(model);
  // Never give two coalesced consumers the same mutable summary object.
  const existing=getGgufSet(firstAlias);
  if(existing)return existing;
  putGgufSet(firstAlias,model);
  return copyGgufSummary(model);
}

export function inspectLocalModel(input) {
  const filePath = fullPath(input,true);
  if (/\.strata$/i.test(filePath)) return inspectStrataFile(filePath);
  if (/\.mix1?$/i.test(filePath)) return inspectMixFile(filePath);
  return inspectLocalGgufModel(inspectGgufSet(filePath));
}

export async function inspectLocalModelAsync(input,{signal}={}) {
  signal?.throwIfAborted();
  const filePath=fullPath(input,true);
  if (/\.strata$/i.test(filePath)) return inspectStrataFile(filePath);
  if (/\.mix1?$/i.test(filePath)) return inspectMixFile(filePath);
  return inspectLocalGgufModel(await inspectGgufSetAsync(filePath,{signal}));
}

function inspectLocalGgufModel({ file, arch, m, count, files, names, parameters, bytes, name, quant }) {
  const hasTokenizer = Boolean(m['tokenizer.ggml.model'] && m['tokenizer.ggml.tokens']?.count);
  const integer = (key, min, max, fallback) => {
    const value = m[key];
    if (value === undefined && fallback !== undefined) return fallback;
    if (!Number.isInteger(value) || value < min || value > max) throw new Error(`Missing or invalid ${key} metadata. This model cannot be configured safely.`);
    return value;
  };
  const context = integer(`${arch}.context_length`, 1, Number.MAX_SAFE_INTEGER, 32768);
  const layers = integer(`${arch}.block_count`, 1, 4096, 1);
  const embedding = integer(`${arch}.embedding_length`, 1, 1_000_000, 1024);
  // Hybrid/sparse models may describe attention by layer. Scalar metadata
  // still broadcasts as before; an explicit array must cover every layer.
  // Zero KV heads represent a non-attention/recurrent layer, not a claim
  // that its other state requires no memory.
  const layerValues=(role,max,fallback)=>{
    const key=`${arch}.attention.${role}`, value=m[key];
    const values=value===undefined ? (Array.isArray(fallback)?fallback:Array(layers).fill(fallback))
      : Number.isInteger(value) ? Array(layers).fill(value) : value?.values;
    if(!Array.isArray(values)||values.length!==layers||!values.every(n=>Number.isInteger(n)&&n>=0&&n<=max))
      throw new Error(`Missing or invalid ${key} metadata. This model cannot be configured safely.`);
    return values;
  };
  const heads=layerValues('head_count',8192,8);
  const kvHeads=layerValues('head_count_kv',1_000_000,heads);
  const keyLength=layerValues('key_length',1_000_000,heads.map(h=>h?Math.max(1,Math.floor(embedding/h)):0));
  const valueLength=layerValues('value_length',1_000_000,keyLength);
  const experts=m[`${arch}.expert_count`]??0;
  if (kvHeads.some((k,l)=>k>0&&(!heads[l]||!keyLength[l]||!valueLength[l])) || !Number.isInteger(experts) || experts<0 || experts>100_000)
    throw new Error('This model has invalid attention or expert metadata.');
  const kvBytesPerToken=kvHeads.reduce((n,k,l)=>n+k*(keyLength[l]+valueLength[l]),0);
  if(!Number.isSafeInteger(kvBytesPerToken))throw new Error('This model has an oversized KV layout.');
  const id = `local-${createHash('sha256').update(file).digest('hex').slice(0, 24)}`;
  const gb = bytes / 1024 ** 3;
  const contextDeclared=m[arch+'.context_length']!==undefined;
  const kvEstimateKnown=[arch+'.block_count',arch+'.embedding_length',arch+'.attention.head_count'].every(k=>m[k]!==undefined);
  const local = { path: file, files, architecture: arch, contextDeclared,kvEstimateKnown,hasChatTemplate: !!m['tokenizer.chat_template'], contextLength: context, shards: count, metadataSignature: createHash('sha256').update(JSON.stringify(m)).digest('hex') };
  const variant = {
    id, name, family: 'Local models', quant, label: `${name} · ${quant}`,
    params: parameters >= 1e9 ? `${(parameters / 1e9).toFixed(1)}B` : `${Math.round(parameters / 1e6)}M`,
    blurb: 'Local model. Engine compatibility is checked when loading.', role: 'option', tier: 'local',
    ramClass: { minGb: gb + 2, maxGb: gb + 6, label: 'From GGUF metadata' }, diskGb: gb, downloadGb: 0,
    contextMax: context, layerCount: layers, experts,
    kvKbPerToken: kvBytesPerToken / 1024,
    hasDraft: false, kvModes: ['INT8', 'FP16'], tags: ['local'], source: { repo: 'local', file: basename(file), bytes }, local,
  };
  return {
    variant,
    files: names,
    warnings: [
      ...(hasTokenizer ? [] : ['No embedded tokenizer metadata was declared; the engine will look for a companion tokenizer if needed.']),
      ...(local.hasChatTemplate ? [] : ['No chat template was declared. Response formatting depends on the engine.']),
      ...(!contextDeclared?['No context limit was declared; the selected engine must validate the requested context.']:[]),
      ...(!kvEstimateKnown?['Attention geometry is incomplete; capacity is unverified.']:[]),
      ...(kvHeads.some(h=>h===0)?['KV estimate covers attention layers only; recurrent state and other runtime memory are not measured.']:[]),
      'Memory is estimated from metadata; engine support and actual allocation are checked when loading.',
    ],
  };
}

/** The name a person gives a custom build (sent to setup as --custom-label): a short printable string, never a path. Empty or not a string: undefined. */
export function customLabel(value) {
  if (typeof value !== 'string') return undefined;
  const label = value.replace(/[\x00-\x1f\x7f\\/:*?"<>|]/g, ' ').replace(/^[-\s.]+/, '').replace(/\s+/g, ' ').trim().slice(0, 80).trim();
  return label || undefined;
}

// Bounded header/identity read for opaque native artifacts. The actual
// engine still validates their graph. Avoid path/stat races and blocking a
// nonregular source; never read model payload bytes for a preview.
function inspectOpaqueFile(file,minBytes,ext,magic=null){
 let fd;
 try{fd=openSync(file,constants.O_RDONLY|constants.O_NONBLOCK);}
 catch(err){throw new Error(`The selected ${ext} model file is unavailable: ${err.message}`);}
 try{
   const exact=fstatSync(fd,{bigint:true}),identity=ggufStatIdentity(exact);
   if(!exact.isFile())throw new Error(`Select the model’s ${ext} file, rather than its folder.`);
   if(exact.size<BigInt(minBytes))throw new Error(`This ${ext} file is empty or cut short.`);
   if(exact.size>BigInt(Number.MAX_SAFE_INTEGER))throw new Error(`This ${ext} file is too large to inspect.`);
   const head=Buffer.allocUnsafe(16);
   {
     let got=0;
     while(got<head.length){
       const n=readSync(fd,head,got,head.length-got,got);
       if(n<=0)throw new Error('This file has a truncated '+ext+' header.');
       got+=n;
     }
     if(magic&&!head.subarray(0,magic.length).equals(magic))throw new Error('This file does not begin with a STRATA header. Choose a complete .strata model file.');
   }
   if(ggufStatIdentity(fstatSync(fd,{bigint:true}))!==identity||ggufStatIdentity(statSync(file,{bigint:true}))!==identity)
     throw new Error('The model changed during header inspection.');
   const ms=ns=>Number(ns/1000000n)+Number(ns%1000000n)/1000000;
   return {size:Number(exact.size),mtimeMs:ms(exact.mtimeNs),ctimeMs:ms(exact.ctimeNs),identity,head};
 }finally{closeSync(fd);}
}

/** A local .strata file: only its 8-byte magic and its size are read (no tensor parse; Strata's engine reads the manifest when it loads). */
function inspectStrataFile(file) {
  const stat=inspectOpaqueFile(file,STRATA_MIN_BYTES,'.strata',STRATA_MAGIC);
  const profile=stat.head.readUInt16LE(12);
  if(profile===2||profile===3)throw new Error('This header declares a picture reader or helper shard, not a model. Select the main model file.');
  const name = cleanLabel(basename(file).replace(/\.strata$/i, '')) || 'Local model';
  const id = `local-${createHash('sha256').update(file).digest('hex').slice(0, 24)}`;
  const gb = stat.size / 1024 ** 3;
  const local = { path: file, files: [{ path: file, bytes: stat.size, mtimeMs: stat.mtimeMs, ctimeMs: stat.ctimeMs, identity:stat.identity }], architecture: 'strata', containerProfile:profile, contextDeclared:false,kvEstimateKnown:false, hasChatTemplate: false, contextLength: 32768, shards: 1, metadataSignature: createHash('sha256').update(`${stat.size}:${basename(file)}`).digest('hex') };
  const variant = {
    id, name, family: 'Local models', quant: 'STRATA', label: `${name} · STRATA`, params: '',
    blurb: 'Local model file. Engine compatibility is checked when loading.', role: 'option', tier: 'local',
    ramClass: { minGb: gb + 2, maxGb: gb + 6, label: 'From the file size' }, diskGb: gb, downloadGb: 0,
    contextMax: 32768, layerCount: 1, experts: 0, kvKbPerToken: 0,
    hasDraft: false, kvModes: ['INT8', 'FP16'], tags: ['local'], source: { repo: 'local', file: basename(file), bytes: stat.size }, local,
  };
  return { variant, files: [basename(file)], warnings: ['Memory is estimated from the file size; engine support and actual allocation are checked when loading.'] };
}

/** A local .mix file: verified as a readable non-empty file (no tensor parse; Strata's mix engine reads its manifest when it loads). */
function inspectMixFile(file) {
  const stat=inspectOpaqueFile(file,MIX_MIN_BYTES,'.mix');
  const mix1=stat.head.subarray(0,4).toString('ascii')==='MIX1';
  const version=mix1?stat.head.readUInt32LE(4):null;
  if(mix1&&version===1&&(stat.size<248||stat.head.readBigUInt64LE(8)!==BigInt(stat.size)))throw new Error('MIX1 v1 header declares an invalid file extent.');
  const name = cleanLabel(basename(file).replace(/\.mix1?$/i, '')) || 'Local model';
  const id = `local-${createHash('sha256').update(file).digest('hex').slice(0, 24)}`;
  const gb = stat.size / 1024 ** 3;
  const local = { path: file, files: [{ path: file, bytes: stat.size, mtimeMs: stat.mtimeMs, ctimeMs: stat.ctimeMs, identity:stat.identity }], architecture: 'mix', containerVersion:version, contextDeclared:false,kvEstimateKnown:false, hasChatTemplate: false, contextLength: 32768, shards: 1, metadataSignature: createHash('sha256').update(`${stat.size}:${basename(file)}`).digest('hex') };
  const variant = {
    id, name, family: 'Local models', quant: 'MIX', label: `${name} · MIX`, params: '',
    blurb: 'Local model file. Engine compatibility is checked when loading.', role: 'option', tier: 'local',
    ramClass: { minGb: gb + 2, maxGb: gb + 6, label: 'From the file size' }, diskGb: gb, downloadGb: 0,
    contextMax: 32768, layerCount: 1, experts: 0, kvKbPerToken: 0,
    hasDraft: false, kvModes: ['INT8', 'FP16'], tags: ['local'], source: { repo: 'local', file: basename(file), bytes: stat.size }, local,
  };
  return { variant, files: [basename(file)], warnings: ['Memory is estimated from the file size; engine support and actual allocation are checked when loading.'] };
}

function isSafeAbsolutePath(p) {
  return typeof p === 'string' && p.length > 0 && !p.includes('\0') && isAbsolute(p);
}

export function createLocalModels(dataDir) {
  mkdirSync(dataDir, { recursive: true });
  const file = join(dataDir, 'local-models.json');
  let records=[],stamp=undefined,revision=0,loadError=null,failedStamp=undefined;
  const fileStamp=()=>{
    try{const s=statSync(file,{bigint:true});return ggufStatIdentity(s);}
    catch(e){if(e.code==='ENOENT')return null;throw e;}
  };
  const validBindings=f=>f.aliasBindings===undefined||!!f.aliasBindings&&typeof f.aliasBindings==='object'&&!Array.isArray(f.aliasBindings)&&Object.entries(f.aliasBindings).every(([a,b])=>isSafeAbsolutePath(a)&&isSafeAbsolutePath(b));
  const validRecord=v=>typeof v?.id==='string'&&v.id.startsWith('local-')&&isSafeAbsolutePath(v.local?.path)&&
    Array.isArray(v.local?.files)&&v.local.files.length>0&&v.local.files.every(f=>isSafeAbsolutePath(f?.path)&&
      (f.alias===undefined||isSafeAbsolutePath(f.alias))&&(f.aliases===undefined||(Array.isArray(f.aliases)&&f.aliases.every(isSafeAbsolutePath)))&&validBindings(f));
  function refresh(){
    try{
      const now=fileStamp();
      if(now===stamp&&!loadError||loadError&&now===failedStamp)return;
      failedStamp=now;
      if(now===null){if(stamp!==null)revision++;records=[];stamp=null;loadError=null;failedStamp=undefined;return;}
      let fd;
      try{
        fd=openSync(file,constants.O_RDONLY|constants.O_NONBLOCK);
        const s=fstatSync(fd,{bigint:true});
        if(!s.isFile()||ggufStatIdentity(s)!==now)throw new Error('Local model references changed during inspection.');
        const saved=JSON.parse(readFileSync(fd,'utf8'));
        if(!saved||typeof saved!=='object'||!Array.isArray(saved.models))throw new Error('Local model references file is invalid.');
        if(fileStamp()!==now||ggufStatIdentity(fstatSync(fd,{bigint:true}))!==now)throw new Error('Local model references changed during inspection.');
        records=saved.models.filter(validRecord).map(v=>['strata','mix'].includes(v.local.architecture)&&v.local.contextDeclared===undefined?{...v,local:{...v.local,contextDeclared:false,kvEstimateKnown:false}}:v);
        stamp=now;loadError=null;failedStamp=undefined;revision++;
      }finally{if(fd!==undefined)closeSync(fd);}
    }catch(e){loadError=e;}
  }
  const persist = next => {
    if(loadError)throw new Error('Local model references cannot be updated until their file is readable: '+loadError.message);
    const temp=`${file}.${randomUUID()}.tmp`;
    try{
      writeFileSync(temp,JSON.stringify({schema:1,models:next},null,2),{mode:0o600,flag:'wx'});
      if(fileStamp()!==stamp)throw new Error('Local model references changed in another window; reload and retry.');
      renameSync(temp,file);
      records=next;stamp=fileStamp();revision++;
    }catch(e){try{unlinkSync(temp);}catch{}throw e;}
  };
  refresh();
  const ready = (v,probe=null) => Array.isArray(v?.local?.files) && v.local.files.length > 0 && v.local.files.every(f => {
      try {
        if (!isSafeAbsolutePath(f?.path)||(f.alias!==undefined&&!isSafeAbsolutePath(f.alias))||(f.aliases!==undefined&&(!Array.isArray(f.aliases)||!f.aliases.every(isSafeAbsolutePath)))||!validBindings(f)) return false;
        if (typeof f.identity==='string') return currentGgufFile(f,probe);
        if(f.alias&&realpathSync(f.alias)!==f.path)return false;
        if(f.aliases?.some(p=>realpathSync(p)!==f.path))return false;
        if(f.aliasBindings&&Object.entries(f.aliasBindings).some(([p,named])=>findNamedShardAlias(p,f.path)!==named))return false;
        const s = statSync(f.path);
        return s.isFile() && s.size === f.bytes && s.mtimeMs === f.mtimeMs && s.ctimeMs === f.ctimeMs;
      } catch {
        return false;
      }
    });
  return {
    list: () => {refresh();return structuredClone(records);},
    revision:()=>{refresh();return revision;},
    snapshot:()=>{refresh();return {revision,models:structuredClone(records)};},
    add: preview => {
      refresh();
      const v = structuredClone(preview.variant);
      if (!ready(v)) throw new Error('Model changed or is unavailable before reference commit; inspect it again.');
      const previous = records.find(row => row.id === v.id);
      const next={...v,importedAt:previous?.importedAt??new Date().toISOString()};
      if(!previous||JSON.stringify(previous)!==JSON.stringify(next))
        persist([...records.filter(row => row.id !== v.id),next]);
      return structuredClone(v);
    },
    remove: id => { refresh();if(records.some(v=>v.id===id))persist(records.filter(v => v.id !== id)); },
    ready,
  };
}
