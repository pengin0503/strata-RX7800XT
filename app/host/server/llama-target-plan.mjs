/** The external llama-server is an interim route, not the native KFD engine.
 * Discover this installed binary's supported devices/options, then require its
 * actual layer and device receipts before registering a strict GPU launch.
 * See ggml-org/llama.cpp docs/multi-gpu.md and src/llama-model.cpp.
 */
import {createHash} from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { statSync, realpathSync } from 'node:fs';
import {resolve} from 'node:path';
import { OS_RUNTIME_PROFILES } from './rx7800xt/os-runtime-profile.mjs';
const run = promisify(execFile);
const MIB = 1024 ** 2;
const HELP_LIMIT = 8;
const helpCache = new Map();
const hasOption = (help,option) => new RegExp(`(?:^|[\\s,])${option}(?=$|[\\s,=])`,'m').test(help);

export function parseLocalDevices(output,{explicitIds=null}={}) {
  const amd=[],nvidia=[], all=new Map(),ambiguous=new Set();
  for (const line of output.split(/\r?\n/)) {
    const m=line.match(/^\s*([A-Za-z][A-Za-z0-9_-]{0,47}):\s+(.+?)\s+\((\d+) MiB,\s*(\d+) MiB free\)\s*$/);
    if(!m)continue;
    const id=m[1],name=m[2],totalMib=Number(m[3]),freeMib=Number(m[4]);
    if(!Number.isSafeInteger(totalMib)||totalMib<=0||!Number.isSafeInteger(freeMib)||freeMib<0||freeMib>totalMib)continue;
    const device={id,name,totalMib,freeMib};
    if(all.has(id) && (all.get(id).name!==name||all.get(id).totalMib!==totalMib||all.get(id).freeMib!==freeMib))ambiguous.add(id);
    else all.set(id,device);
    if(totalMib<4096)continue; // default board recommendation only, not explicit device admission
    if(/\bRX\s*7800\s*XT\b/i.test(name)&&/^(?:ROCm|HIP|Vulkan)\d+$/i.test(id))amd.push(device);
    if(/\bRTX\s*3060\b(?!\s*(?:Ti|Laptop))/i.test(name)&&/^CUDA\d+$/i.test(id))nvidia.push(device);
  }
  if(explicitIds!==null){
    if(!Array.isArray(explicitIds)||explicitIds.length<1||explicitIds.length>2||new Set(explicitIds).size!==explicitIds.length||
        !(/^(?:ROCm|HIP|Vulkan)\d+$/i.test(explicitIds[0])||(explicitIds.length===1&&/^CUDA\d+$/i.test(explicitIds[0])))||(explicitIds.length===2&&!/^CUDA\d+$/i.test(explicitIds[1])))
      throw new Error('Choose a single CUDA ID, or one AMD backend ID and optional distinct CUDA ID from --list-devices.');
    const rows=explicitIds.map(id=>{if(ambiguous.has(id))throw new Error('Ambiguous explicit GPU identity: '+id);const d=all.get(id);if(!d)throw new Error('Selected device not reported: '+id);return d;});
    if(/^Vulkan/i.test(rows[0].id)&&!/\b(?:AMD|Radeon|RADV)\b/i.test(rows[0].name))
      throw new Error('The primary Vulkan ID must unambiguously name an AMD device.');
    return /^CUDA/i.test(rows[0].id)?{amd:null,nvidia:rows[0],explicit:true}:{amd:rows[0],nvidia:rows[1]??null,explicit:true};
  }
  // Never count the same physical GPU twice because the binary exposes both
  // HIP and Vulkan. Two matches within one preferred backend are ambiguous.
  const prefer=(list,rx)=>{
    const selected=list.filter(d=>rx.test(d.id));
    const candidates=selected.length?selected:list;
    // A repeated row in stdout/stderr is not a second card.
    const byId=new Map();
    for(const d of candidates){
      const old=byId.get(d.id);
      if(old&&(old.name!==d.name||old.totalMib!==d.totalMib||old.freeMib!==d.freeMib))throw new Error('Ambiguous target GPU identity.');
      byId.set(d.id,d);
    }
    const distinct=[...byId.values()];
    if(distinct.length>1)throw new Error('Ambiguous target GPU identities in llama-server device list.');
    return distinct[0]??null;
  };
  return {amd:prefer(amd,/^(?:ROCm|HIP)\d+$/i),nvidia:prefer(nvidia,/^CUDA\d+$/i)};
}

// FP16 attention cache geometry for the external server's default cache.
// Recurrent state, backend padding, tied weights and scratch remain unknown.
function layerAttentionBytes(model,ctx) {
  const n=model.m[model.arch+'.block_count'];
  if(!Number.isSafeInteger(n)||n<1||n>4096||!Number.isSafeInteger(ctx)||ctx<1)return null;
  const get=(key)=>model.m[model.arch+'.'+key];
  const expand=(v)=>Number.isSafeInteger(v)?Array(n).fill(v):v?.values;
  const heads=expand(get('attention.head_count')),kv=get('attention.head_count_kv')===undefined?heads:expand(get('attention.head_count_kv'));
  const safe=a=>Array.isArray(a)&&a.length===n&&a.every(x=>Number.isSafeInteger(x)&&x>=0&&x<=1000000);
  if(!safe(heads)||!safe(kv))return null;
  const emb=get('embedding_length');
  const defaultKey=Number.isSafeInteger(emb)?heads.map(h=>h&&emb%h===0?emb/h:0):null;
  const k=expand(get('attention.key_length'))??defaultKey,v=expand(get('attention.value_length'))??k;
  if(!safe(k)||!safe(v))return null;
  const bytes=kv.map((h,i)=>2*ctx*h*(k[i]+v[i]));
  if(kv.some((h,i)=>h>0&&(!heads[i]||!k[i]||!v[i]))||!bytes.every(Number.isSafeInteger))return null;
  return bytes;
}
// Capacity envelope for a new artifact before any model load. This is
// explicitly advisory: backend allocation, recurrent state, padding and
// scratch cannot be inferred from GGUF layer bytes.
function estimateContextEnvelope(model,kvPerToken,budgets,ids,requested){
 const w=model.layerWireBytes;
 if(!model.knownWire||!kvPerToken||!Array.isArray(w)||w.length!==kvPerToken.length||
    !w.every(n=>Number.isSafeInteger(n)&&n>0)||
    !Number.isSafeInteger(model.otherWireBytes)||model.otherWireBytes<0)return null;
 const weight=w.reduce((a,b)=>a+b,model.otherWireBytes);
 const kv=kvPerToken.reduce((a,b)=>a+b,0);
 if(!Number.isSafeInteger(weight)||!Number.isSafeInteger(kv)||kv<=0)return null;
 const declared=model.m[model.arch+'.context_length'];
 const clamp=n=>Number.isSafeInteger(declared)&&declared>0?Math.min(n,declared):n;
 const fit=(budget,weights,rate)=>budget<weights?0:rate?Math.floor((budget-weights)/rate):Infinity;
 const amdOnlyMaxContext=clamp(fit(budgets[0],weight,kv));
 let dualMaxContext=null,bestOrder=null,bestPrefixLayers=null;
 if(budgets.length===2&&w.length>=2){
  let pw=0,pk=0;
  for(let k=1;k<w.length;k++){
   pw+=w[k-1];pk+=kvPerToken[k-1];
   for(const order of [[0,1],[1,0]]){
    const cap=clamp(Math.min(fit(budgets[order[0]],pw,pk),fit(budgets[order[1]],weight-pw,kv-pk)));
    if(dualMaxContext===null||cap>dualMaxContext){dualMaxContext=cap;bestOrder=order.map(i=>ids[i]);bestPrefixLayers=k;}
   }
  }
 }
 return {evidence:'wire-and-fp16-attention-budget-only',runtimeFitVerified:false,
   requestedContext:Number.isSafeInteger(requested)&&requested>0?requested:null,
   primaryDevice:ids[0],primaryOnlyMaxContext:amdOnlyMaxContext,...(!/^CUDA/i.test(ids[0])?{amdOnlyMaxContext}:{}),dualMaxContext,bestOrder,bestPrefixLayers,
   excludes:'backend-allocation-recurrent-state-padding-and-scratch'};
}

function estimatePartition(model,kv,budgets,bandwidth=null) {
  const wire=model.layerWireBytes;
  if(!model.knownWire||!kv||wire.length!==kv.length||wire.length<2)return null;
  const weights=wire.map((n,i)=>n+kv[i]);
  if(!weights.every(n=>Number.isSafeInteger(n)&&n>0)||!Number.isSafeInteger(model.otherWireBytes)||
      model.otherWireBytes<0||!budgets.every(n=>Number.isSafeInteger(n)&&n>0))return null;
  const total=weights.reduce((a,b)=>a+b,model.otherWireBytes);
  if(!Number.isSafeInteger(total))return null;
  let prefix=0, best=null;
  // Layer-mode proportions are cumulative layer indices, not byte fractions.
  // Choose an integer boundary using actual unequal layer wire sizes and KV
  // geometry; pessimistically charge every non-block tensor to the suffix.
  for(let k=1;k<weights.length;k++){
    prefix+=weights[k-1];const suffix=total-prefix;
    const demand=Math.max(prefix/budgets[0],suffix/budgets[1]);
    if(demand<=1){
      const wireTime=bandwidth?prefix/(bandwidth[0]*1e9)+suffix/(bandwidth[1]*1e9):null;
      const score=wireTime??demand;
      if(!Number.isFinite(score))continue;
      if(!best||score<best.score)best={prefixLayers:k,demand,prefixBytes:prefix,suffixBytes:suffix,score};
    }
  }
  if(!best)return null;
  const all=weights.length+1;
  // Midpoint between two integer indices makes float rounding at an exact
  // split threshold impossible at the bounded layer counts.
  const {score,...boundary}=best;
  return {...boundary,shares:[2*best.prefixLayers-1,2*all-2*best.prefixLayers+1],
    ...(bandwidth?{wireTimeFloorSeconds:score,bandwidthInputGbs:[...bandwidth],evidence:'wire-bytes-plus-attention-bandwidth-model'}:{evidence:'wire-bytes-plus-attention-estimate'})};
}

export function planTargetGpu({devices,help,model,mode='auto',replacing=false,reclaimableMib=null,ctx=0,amdCapMib=devices.explicit?devices.amd?.totalMib:OS_RUNTIME_PROFILES.linux_rocm_headless.vramCapMiB,bandwidthGbs=null}) {
  if(!['auto','off','cuda'].includes(mode))throw new Error('Unknown target GPU mode.');
  if(bandwidthGbs!==null&&(!Array.isArray(bandwidthGbs)||bandwidthGbs.length!==2||!bandwidthGbs.every(n=>Number.isFinite(n)&&n>0)))throw new Error('Target bandwidth must be two positive finite GB/s values (AMD, CUDA).');
  const {amd,nvidia}=devices;
  const primary=amd??(devices.explicit?nvidia:null);
  if(!primary)throw new Error('The installed llama-server does not expose RX 7800 XT. Select a compatible device explicitly to use another GPU.');
  if(mode==='cuda'&&(!amd||!nvidia))throw new Error('Explicit mixed mode requires AMD and RTX 3060 (or selected CUDA device).');
  for(const opt of ['--device','--split-mode','--gpu-layers'])if(!hasOption(help,opt))throw new Error(`Installed llama-server lacks ${opt}.`);
  const layers=model.m[model.arch+'.block_count'];
  const validLayers=Number.isSafeInteger(layers)&&layers>=1&&layers<Number.MAX_SAFE_INTEGER;
  const allSupported=help.split(/\r?\n/).some(line=>hasOption(line,'--gpu-layers')&&/\ball\b/.test(line)) || /--gpu-layers[^\n]*(?:\n[^\n]*){0,2}['"]all['"]/.test(help);
  if(!validLayers&&!allSupported)throw new Error('Missing valid model layer count for full GPU layer offload.');
  // A fit heuristic, never a capacity guarantee. Current free bytes include a
  // replaced model, so use capped totals during a model switch. Reserve 1 GiB
  // per card for scratch/state beyond the on-disk weight-size approximation.
  const budget = d => {
    // Credit only the previous process's recorded model buffer on this same
    // enumerated device, never all busy VRAM as if it belonged to us.
    const reclaim=replacing?(reclaimableMib===null?Math.max(0,d.totalMib-d.freeMib):
      Number.isFinite(reclaimableMib[d.id])&&reclaimableMib[d.id]>0?reclaimableMib[d.id]:0):0;
    return Math.max(0,Math.min(d===amd?amdCapMib:d.totalMib,d.totalMib,d.freeMib+reclaim)-1024);
  };
  // For long/unknown contexts, let a two-card candidate share the load even
  // when the weights alone would fit the RX. Do not infer KV geometry from
  // the filename or reduce context silently.
  const kvPerToken=layerAttentionBytes(model,1);
  const scaled=Number.isSafeInteger(ctx)&&ctx>0?kvPerToken?.map(n=>n*ctx):null;
  const kv=scaled?.every(Number.isSafeInteger)?scaled:null;
  const kvTotal=kv?.reduce((a,b)=>a+b,0);
  const wireBytes=model.knownWire&&Array.isArray(model.layerWireBytes)&&model.layerWireBytes.every(n=>Number.isSafeInteger(n)&&n>0)&&
    Number.isSafeInteger(model.otherWireBytes)&&model.otherWireBytes>=0
    ?model.layerWireBytes.reduce((sum,n)=>sum+n,model.otherWireBytes):null;
  const modelBytes=Number.isSafeInteger(wireBytes)&&wireBytes>0&&wireBytes<=model.bytes?wireBytes:model.bytes;
  const estimated=Number.isSafeInteger(kvTotal)&&Number.isSafeInteger(modelBytes+kvTotal)?modelBytes+kvTotal:null;
  const largeUnknownContext=estimated===null&&ctx>32768;
  const splitSupported=hasOption(help,'--tensor-split');
  if(mode==='cuda'&&!splitSupported)throw new Error('Installed llama-server lacks --tensor-split for explicit CUDA placement.');
  if(budget(primary)<=0||(mode==='cuda'&&budget(nvidia)<=0))throw new Error('Insufficient free GPU VRAM for required scratch reserve.');
  const dual=mode==='cuda'||(mode==='auto'&&amd&&nvidia&&splitSupported&&budget(nvidia)>0&&(largeUnknownContext||(estimated??modelBytes)>budget(amd)*MIB));
  let selected=dual?[amd,nvidia]:[primary], free=null, partition=null;
  if(dual&&hasOption(help,'--tensor-split')) {
    free=selected.map(budget);
    if(free.every(x=>x>0)){
      const budgets=free.map(n=>n*MIB);
      partition=estimatePartition(model,kv,budgets,bandwidthGbs);
      // Only an explicit bandwidth input activates this analytical choice.
      // Layer decode is serial; minimize estimated wire time subject to the
      // existing capacity reserve. Non-block tensors remain charged to the
      // suffix. This is not a physical latency or throughput prediction.
      if(bandwidthGbs){
        const reversed=estimatePartition(model,kv,[budgets[1],budgets[0]],[bandwidthGbs[1],bandwidthGbs[0]]);
        if(reversed&&(!partition||reversed.wireTimeFloorSeconds<partition.wireTimeFloorSeconds)){
          partition=reversed;selected=[nvidia,amd];free=[free[1],free[0]];
        }
      }
    }else free=null;
  }
  const args=['--device',selected.map(d=>d.id).join(','),'--split-mode',dual?'layer':'none','--gpu-layers',validLayers?String(layers+1):'all'];
  if(free)args.push('--tensor-split',(partition?.shares??free).join(','));
  // Recent llama.cpp can silently reduce unset options for fit, and lazily
  // reload parts of embeddings. Disable these modes only when supported.
  if(hasOption(help,'--fit'))args.push('--fit','off');
  if(hasOption(help,'--lazy-mode'))args.push('--lazy-mode','off');
  if(hasOption(help,'--no-mmproj-auto'))args.push('--no-mmproj-auto');
  const available=amd&&nvidia&&splitSupported&&budget(nvidia)>0?[amd,nvidia]:[primary];
  const capacityEstimate=estimateContextEnvelope(model,kvPerToken,available.map(d=>budget(d)*MIB),available.map(d=>d.id),ctx);
  return {args,devices:selected.map(d=>d.id),deviceInventory:selected.map(d=>({id:d.id,name:d.name,totalMib:d.totalMib,freeMib:d.freeMib})),
    budgetEvidence:replacing?'replacement-estimate':'current-free-memory',mode:dual?'layer':'none',partition,capacityEstimate,requestedLayers:validLayers?layers+1:null};
}

export function llamaBinaryIdentity(bin) {
  const real=realpathSync(bin),s=statSync(real,{bigint:true});
  if(!s.isFile()||s.size<=0n)throw new Error('llama-server is not a nonempty regular executable.');
  return [real,s.dev,s.ino,s.size,s.mtimeNs,s.ctimeNs].join('|');
}

export async function discoverLlamaTarget(bin,env,signal,{explicitIds=null}={}) {
  const real=realpathSync(bin), s=statSync(real,{bigint:true});
  if(!s.isFile()||s.size<=0n)throw new Error('llama-server is not a nonempty regular executable.');
  const identity=JSON.stringify([real,String(s.dev),String(s.ino),String(s.size),String(s.mtimeNs),String(s.ctimeNs),createHash('sha256').update(JSON.stringify(Object.entries(env).sort(([a],[b])=>a.localeCompare(b)))).digest('hex')]);
  const probe=async flag=>{
    const r=await run(real,[flag],{env,signal,timeout:6000,maxBuffer:512*1024});
    return r.stdout+'\n'+r.stderr;
  };
  const prior=helpCache.get(identity);
  const [help,list]=await Promise.all([prior??probe('--help'),probe('--list-devices')]);
  signal?.throwIfAborted();
  const assertCurrent=()=>{
    const after=statSync(real,{bigint:true});
    if(['dev','ino','size','mtimeNs','ctimeNs'].some(k=>s[k]!==after[k])||realpathSync(bin)!==real)
      throw new Error('llama-server changed while probing. Try again.');
  };
  assertCurrent();
  if(!prior){if(helpCache.size>=HELP_LIMIT)helpCache.delete(helpCache.keys().next().value);helpCache.set(identity,help);}
  // Device free memory is deliberately uncached.
  return {help,devices:parseLocalDevices(list,{explicitIds}),assertCurrent};
}

export function planExternalLoras(items,help){
 if(items===undefined||items===null)return {args:[],identities:[],assertCurrent(){}};
 if(!Array.isArray(items))throw new Error('LoRA settings must be a list.');
 const args=[],identities=[],seen=new Set();
 const artifact=path=>{
   const real=realpathSync(path),s=statSync(real,{bigint:true});
   if(!s.isFile()||s.size<=0n)throw new Error('LoRA adapter is not a nonempty regular file: '+path);
   return [real,s.dev,s.ino,s.size,s.mtimeNs,s.ctimeNs].join('|');
 };
 for(const row of items){
  const rawPath=typeof row==='string'?row:row?.path,scale=typeof row==='string'?1:row?.scale??1;
  if(typeof rawPath!=='string'||!rawPath.trim()||!Number.isFinite(scale))throw new Error('Invalid LoRA adapter path or scale.');
  const path=resolve(rawPath),identity=artifact(path);
  if(seen.has(identity))throw new Error('Duplicate LoRA adapter selection.');
  seen.add(identity);identities.push({path,scale,identity});
  if(help===null)continue;
  if(scale===1&&hasOption(help,'--lora'))args.push('--lora',path);
  else if(hasOption(help,'--lora-scaled'))args.push('--lora-scaled',path,String(scale));
  else throw new Error('Installed llama-server cannot apply the requested LoRA scale/adapter.');
 }
 return {args,identities,assertCurrent(){for(const row of identities)if(artifact(row.path)!==row.identity)throw new Error('LoRA adapter changed during launch preparation: '+row.path);}};
}

export function createOffloadReceipt(devices) {
  let layers=null,conflict=!devices.length||new Set(devices).size!==devices.length; const observed=new Map(), targets=new Set(devices), streams=new Map();
  const scan=line=>{
    const m=line.match(/\boffloaded (\d+)\/(\d+) layers to GPU\b/);
    if(m){const offloaded=Number(m[1]),total=Number(m[2]);if(layers&&(offloaded!==layers.offloaded||total!==layers.total))conflict=true;layers={offloaded,total};}
    const buf=line.match(/\b([A-Za-z][A-Za-z0-9_-]{0,47})\s+model buffer size\s*=\s*(\d+(?:\.\d+)?) MiB\b/);
    if(buf&&Number.isFinite(Number(buf[2]))&&Number(buf[2])>0){
      if(targets.has(buf[1]))observed.set(buf[1],Math.max(observed.get(buf[1])??0,Number(buf[2])));
      else if(/^(?:CUDA|ROCm|HIP|Vulkan)\d+$/i.test(buf[1]))conflict=true;
    }
  };
  return {
    push(chunk,source='stderr'){
      if(source!=='stderr'&&source!=='stdout')return;
      let {pending='',skipLine=false}=streams.get(source)??{};
      const text=String(chunk);let start=0,end;
      while((end=text.indexOf('\n',start))!==-1){
        if(!skipLine&&pending.length+end-start<=4096)scan(pending+text.slice(start,end));
        pending='';skipLine=false;start=end+1;
      }
      if(!skipLine){
        if(pending.length+text.length-start>4096){pending='';skipLine=true;}
        else pending+=text.slice(start);
      }
      streams.set(source,{pending,skipLine});
    },
    modelBufferMib(){return !conflict?Object.fromEntries(observed):{};},
    result(){return !conflict&&layers&&Number.isSafeInteger(layers.total)&&layers.total>0&&layers.offloaded===layers.total&&devices.every(d=>observed.has(d))?{...layers,devices:[...devices],evidence:'server-load-log'}:null;},
  };
}
