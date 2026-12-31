import {normalizePciBus,resolveInventoryGpu} from '../src/lib/gpu-identity.mjs';
/**
 * GPU energy since the host started, in Wh (#3628): the power reading held for the time since the last tick, added up.
 * A long gap (the PC slept, the host was paused) counts for at most 5 s, so a sleep never adds a made-up hour of use.
 */
const validWatts = v => typeof v === 'number' && Number.isFinite(v) && v >= 0;
const meter = { wh: 0, at: null };

export function addEnergy(powerW, at = Date.now()) {
  if (typeof at !== 'number' || !Number.isFinite(at)) return meter.wh;
  if(meter.at!==null&&at<meter.at)return meter.wh;
  const dt = meter.at !== null ? Math.min((at - meter.at) / 1000, 5) : 0;
  meter.at = at;
  if (validWatts(powerW) && dt > 0) meter.wh += powerW * dt / 3600;
  return meter.wh;
}

export const energyWh = () => meter.wh;

/**
 * The power a running engine reports for its own cards (#3727): an AMD card on Windows has no power reading of the host's own, so the meter stayed at 0 Wh
 * while the Monitor's Power tile (the engine's reading) showed 235 to 285 W. The host's poll of an engine's metrics notes the watts here, per instance;
 * a reading older than `ENGINE_POWER_MAX_AGE_MS` (an engine that stopped answering) counts for nothing.
 */
export const ENGINE_POWER_MAX_AGE_MS = 6000;
const enginePower = new Map();

/** Note what one engine instance reports (a number of watts, or null when it reports none). */
export function noteEnginePower(instanceId,powerW,at=Date.now(),devicePowers=null) {
  if (instanceId === null || instanceId === undefined || instanceId === '') return;
  if (validWatts(powerW) && typeof at === 'number' && Number.isFinite(at)) enginePower.set(instanceId,{powerW,at,devicePowers});
  else enginePower.delete(instanceId);
}

/** The sum of the engines' fresh readings, or null when no engine reports one. */
function physicalKey(row){
 const bus=normalizePciBus(row?.busId??row?.bus??row?.pci_bus_id??row?.pciBusId);
 if(bus)return 'pci:'+bus;
 const id=row?.uuid??row?.id;
 return typeof id==='string'&&id.trim()?'id:'+id.trim().toLowerCase():null;
}
function freshEngineCards(at){
 const byDevice=new Map();let legacy=null,unknown=null;
 for(const [id,r] of enginePower){
   if(at-r.at>ENGINE_POWER_MAX_AGE_MS||r.at>at){if(at-r.at>ENGINE_POWER_MAX_AGE_MS)enginePower.delete(id);continue;}
   if(r.devicePowers===null){legacy=(legacy??0)+r.powerW;continue;}
   if(!r.devicePowers.length){unknown=Math.max(unknown??0,r.powerW);continue;}
   for(const [key,powerW] of r.devicePowers){
     const prev=byDevice.get(key);
     if(!prev||r.at>=prev.at)byDevice.set(key,{powerW,at:r.at});
   }
 }
 return {byDevice,legacy,unknown};
}
function sumCards(cards){
 let sum=null;for(const row of cards.values())sum=(sum??0)+row.powerW;return sum;
}
export function enginePowerW(at=Date.now()){
 if(typeof at!=='number'||!Number.isFinite(at))return null;
 const {byDevice,legacy,unknown}=freshEngineCards(at);
 const known=sumCards(byDevice);
 return known===null&&legacy===null&&unknown===null?null:Math.max((known??0)+(legacy??0),unknown??0);
}

/** Aggregate physical host and engine readings, never add the same card
 * once per loaded model. Unidentified legacy totals remain a lower-bound
 * alternative, not additional measured watts. */
export function meteredPowerW(hostW,at=Date.now()){
 if(!Array.isArray(hostW)){
   const host=validWatts(hostW)?hostW:null,engines=enginePowerW(at);
   return host===null?engines:engines===null?host:Math.max(host,engines);
 }
 const {byDevice,legacy,unknown}=freshEngineCards(at);
 let hostUnknown=null;
 for(const reading of hostW){
   if(!validWatts(reading?.powerW))continue;
   const key=physicalKey(reading);
   if(!key){hostUnknown=(hostUnknown??0)+reading.powerW;continue;}
   const prev=byDevice.get(key),time=Date.parse(reading.sampledAt);
   // Unknown age must not supersede an observed newer driver receipt.
   if(!prev||Number.isFinite(time)&&time>=prev.at)byDevice.set(key,{powerW:reading.powerW,at:Number.isFinite(time)?time:at});
 }
 const known=sumCards(byDevice);
 if([known,legacy,unknown,hostUnknown].every(v=>v===null))return null;
 return Math.max(known??0,legacy??0,unknown??0,hostUnknown??0);
}

export function noteEngineMetricsPower(instance,inventory,at=Date.now()){
 const metrics=instance?.metrics,watts=metricsPowerW(metrics);
 if(watts===null){noteEnginePower(instance.id,null,at);return;}
 const cards=(inventory??[]).map(g=>({...g,id:g.uuid??g.id??(normalizePciBus(g.bus??g.pci_bus_id)?'drm:'+normalizePciBus(g.bus??g.pci_bus_id):undefined)}));
 const mapped=new Map(),rows=Array.isArray(metrics?.hardware?.gpus)?metrics.hardware.gpus:[];
 let incomplete=false;
 for(const row of rows){
   if(!validWatts(row?.power))continue;
   let gpu=resolveInventoryGpu(row,cards);
   if(!gpu&&!row?.bus&&!row?.uuid&&!row?.name){
     const candidates=cards.filter(g=>g.index===row?.index&&(!row.vendor||row.vendor===g.vendor));
     if(candidates.length===1)gpu=candidates[0];
   }
   const key=physicalKey(gpu??row);
   if(!key){incomplete=true;continue;}
   mapped.set(key,Math.max(mapped.get(key)??0,row.power));
 }
 if(!rows.length&&!incomplete){
   const indices=Array.isArray(instance.gpus)?instance.gpus:[];
   const targets=indices.length===1?cards.filter(g=>g.index===indices[0]):cards.length===1?cards:[];
   const key=targets.length===1?physicalKey(targets[0]):null;
   if(key)mapped.set(key,watts);
 }
 // A partially unresolved total cannot safely be added to other model
 // totals. Keep only a conservative alternate total in that case.
 noteEnginePower(instance.id,watts,at,incomplete?[]:[...mapped]);
}
/** The watts in an engine's /metrics answer: the sum of `hardware.gpus[].power`, else the top-level `hardware.gpu_power`; null when it has none. */
export function metricsPowerW(metrics) {
  const hardware = metrics?.hardware;
  const values = (Array.isArray(hardware?.gpus) ? hardware.gpus : []).map(g => g?.power).filter(validWatts);
  if (values.length) return values.reduce((n, v) => n + v, 0);
  const total = hardware?.gpu_power;
  return validWatts(total) ? total : null;
}

/**
 * The power the meter adds up (#6012): the sum over the GPUs that report one. A GPU with no power counter (an AMD iGPU
 * on Windows, a unified-memory GPU) adds nothing instead of making the whole sum unknown; with no reading at all, null.
 * PR #4430: the Monitor's total power and power limit are summed the same way (the `key` argument), so the tile shows what the meter counts.
 */
export function reportedPowerW(readings, key = 'powerW') {
  if (!Array.isArray(readings)) return null;
  const values = readings.map(g => g?.[key]).filter(validWatts);
  return values.length ? values.reduce((n, v) => n + v, 0) : null;
}
