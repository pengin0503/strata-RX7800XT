// Physical GPU identity shared by the host and frontend. Backend ordinals
// are never interpreted as host sort positions on a multi-device machine.
export function normalizePciBus(value){
 const m=typeof value==='string'&&/^(?:0000)?([0-9a-f]{4}):([0-9a-f]{2}):([0-1][0-9a-f])\.([0-7])$/i.exec(value.trim());
 return m?m.slice(1,3).join(':').toLowerCase()+':'+m[3].toLowerCase()+'.'+m[4]:null;
}
export const gpuIdentity=g=>typeof g?.id==='string'&&g.id.trim()||`${g?.vendor??'unknown'}:${g?.index}`;
export function shortGpuName(name){
 return String(name??'').replace(/^(NVIDIA|AMD|Intel)(\(R\)|\(TM\))?\s+/i,'').replace(/^(GeForce|Radeon|Arc)(\(TM\))?\s+/i,'').trim()||String(name??'');
}
function vendorOf(row){
 const vendor=String(row?.vendor??'').toLowerCase();
 if(['amd','nvidia','intel','apple'].includes(vendor))return vendor;
 const backend=String(row?.backend??'').toLowerCase();
 return backend==='cuda'?'nvidia':['hip','rocm','kfd'].includes(backend)?'amd':null;
}
export function resolveInventoryGpu(row,inventory){
 if(!row||!Array.isArray(inventory)||!inventory.length)return undefined;
 const busRaw=row.bus??row.pci_bus_id??row.busId??row.pciBusId;
 const bus=normalizePciBus(busRaw);
 const uuid=typeof row.uuid==='string'&&row.uuid.trim()?row.uuid.trim().toLowerCase():null;
 const vendor=vendorOf(row),candidates=vendor?inventory.filter(g=>g.vendor===vendor):inventory;
 const unique=rows=>rows.length===1?rows[0]:undefined;
 if(busRaw||uuid){
  if(busRaw&&!bus)return undefined; // malformed asserted identity cannot fall back to name or index
  return unique(candidates.filter(g=>{
   const id=typeof g.id==='string'?g.id.toLowerCase():'';
   const ownUuid=typeof g.uuid==='string'?g.uuid.toLowerCase():id.startsWith('gpu-')?id:null;
   if(uuid&&ownUuid&&uuid!==ownUuid)return false;
   if(bus)return normalizePciBus(g.busId??g.pciBusId??g.bus)===bus;
   return uuid===ownUuid;
  }));
 }
 if(typeof row.name==='string'&&row.name.trim()){
   const name=shortGpuName(row.name).toLowerCase(),matches=candidates.filter(g=>shortGpuName(g.name).toLowerCase()===name);
   if(matches.length)return unique(matches);
   // Generic backend device names cannot establish physical identity on
   // multiple same-vendor cards. Prefer host telemetry rather than guess.
   return undefined;
 }
 if(Number.isInteger(row.sensorIndex)&&vendor){
   const match=unique(candidates.filter(g=>g.sensorIndex===row.sensorIndex));
   if(match)return match;
 }
 return unique(candidates); // single known device; no ordinal guessing
}
