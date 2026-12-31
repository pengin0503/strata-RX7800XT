import type {NativeState} from './native';
import type {Hardware,MonitorState,MonitorSample,GpuReading,ServeRequest} from './types';
import {gpuId,gpuCapacity,gpuMetric,hasReading,nativeGpuIndex} from './monitor-hardware';
const value=(n:unknown)=>hasReading(n)?n:null;
const bytes=(n:unknown)=>hasReading(n)&&n>=0?n/1024**3:null;
const positiveBytes=(n:unknown)=>hasReading(n)&&n>0?n/1024**3:null;
const reading=(n:unknown)=>value(n)??NaN;
const total=(list:(number|null)[])=>list.length&&list.every(hasReading)?list.reduce((sum,n)=>sum+n,0):NaN;
const safeIso=(ms:number)=>{const d=new Date(ms);return Number.isFinite(d.getTime())?d.toISOString():new Date(0).toISOString();};

/** Native engine facts projected onto the existing visual dashboard. No demo fallback. */
export function nativeMonitorData(native:NativeState,inventory:Hardware|null,selection='all'):MonitorState{
 const instances=Array.isArray(native?.instances)?native.instances:[],selected=instances.find(instance=>instance.id===selection)??(instances.length===1?instances[0]:undefined);
 const scoped=selected?[selected]:instances;
 const ordered=[...instances].sort((a,b)=>(hasReading(b.metrics?.time)?b.metrics!.time:0)-(hasReading(a.metrics?.time)?a.metrics!.time:0));
 const raw=selected?.metrics??ordered.find(instance=>scoped.includes(instance)&&instance.metrics)?.metrics;
 const live=selected?.metrics?.live,engine=selected?.metrics?.engine;
 const hardware=ordered.find(instance=>instance.metrics?.hardware)?.metrics?.hardware;
 const hostDevices=new Map<string,{row:Record<string,any>;sampledAt:string}>();
 for(const instance of ordered){
  const h=instance.metrics?.hardware;if(!h)continue;
  const at=safeIso((hasReading(instance.metrics?.time)?instance.metrics!.time:Date.now()/1000)*1000);
  const perInstance=new Map<string,Record<string,any>>(),ambiguous=new Set<string>();
  const take=(gpu:Record<string,any>)=>{
    if(!gpu||!Number.isInteger(gpu.index)||gpu.index<0)return;
    const matched=nativeGpuIndex(gpu.index,native.hardware?.gpus,inventory?.gpus,gpu as any);
    if(!matched)return;
    const id=gpuId(matched);
    if(perInstance.has(id)){perInstance.delete(id);ambiguous.add(id);return;}
    if(!ambiguous.has(id))perInstance.set(id,gpu);
  };
  if(Array.isArray(h.gpus)&&h.gpus.length)for(const gpu of h.gpus)take(gpu);
  else{
    const instGpus=Array.isArray(instance.gpus)?instance.gpus:[];
    const index=instGpus.length===1?instGpus[0]:native.hardware?.gpus?.length===1?native.hardware.gpus[0].index:null;
    if(index!==null)take({index,util:h.gpu_util,mem_used:h.gpu_mem_used,mem_total:h.gpu_mem_total,temp:h.gpu_temp,power:h.gpu_power,power_limit:h.gpu_power_limit,pcie_rx_mb:h.gpu_pcie_rx_mb,pcie_gen:h.gpu_pcie_gen,pcie_gen_max:h.gpu_pcie_gen_max,pcie_width:h.gpu_pcie_width,pcie_width_max:h.gpu_pcie_width_max,pcie_tx_mb:h.gpu_pcie_tx_mb});
  }
  // Do not mix stale per-field readings from different sample epochs.
  // Newest complete sensor snapshot per physical device wins.
  for(const [id,row] of perInstance)if(!hostDevices.has(id))hostDevices.set(id,{row,sampledAt:at});
 }
 const sampledAtIso=safeIso((hasReading(raw?.time)?raw.time:Date.now()/1000)*1000);
 const gpus:GpuReading[]=(inventory?.gpus??[]).map(gpu=>{const observed=hostDevices.get(gpuId(gpu)),r=observed?.row;return{id:gpuId(gpu),utilizationPct:value(r?.util),memoryUsedGb:bytes(r?.mem_used),memoryTotalGb:positiveBytes(r?.mem_total),temperatureC:value(r?.temp),powerW:value(r?.power),powerLimitW:value(r?.power_limit),pcieRxMbs:value(r?.pcie_rx_mb),pcieGen:value(r?.pcie_gen),pcieGenMax:value(r?.pcie_gen_max),pcieWidth:value(r?.pcie_width),pcieWidthMax:value(r?.pcie_width_max),pcieTxMbs:value(r?.pcie_tx_mb),source:r?'sensor':'unavailable',sampledAt:observed?.sampledAt??sampledAtIso};});
 const requests:ServeRequest[]=scoped.flatMap(instance=>(instance.metrics?.requests??[]).map((r:Record<string,any>,index:number)=>({id:String(r.id??`${instance.id}:${r.time}:${index}`),instanceId:instance.id,at:safeIso((hasReading(r.time)?r.time:0)*1000),client:'Native engine',endpoint:'/v1/chat/completions',state:r.error?'error' as const:'done' as const,tokensIn:value(r.prompt_tokens),tokensOut:value(r.output_tokens),cachedTokens:value(r.reused),hitRate:value(r.hit_rate),pcieShare:value(r.pcie_share),durationMs:reading(r.duration_s)*1000,model:instance.label,tps:value(r.decode_tok_s),promptTps:hasReading(r.prompt_ms)&&r.prompt_ms>0&&hasReading(r.prompt_tokens)&&hasReading(r.reused)?Math.max(0,r.prompt_tokens-r.reused)/(r.prompt_ms/1000):null,usageSource:'reported' as const,finishReason:r.finish_reason??r.finish}))).sort((a,b)=>(Number.isFinite(Date.parse(b.at))?Date.parse(b.at):0)-(Number.isFinite(Date.parse(a.at))?Date.parse(a.at):0));
 const last=requests[0],phase=selected?.phase??'idle',active=['reading','thinking','generating'].includes(phase);
 const used=active?hasReading(live?.prompt_tokens)&&hasReading(live?.generated)?live.prompt_tokens+live.generated:NaN:last&&hasReading(last.tokensIn)&&hasReading(last.tokensOut)?last.tokensIn+last.tokensOut:NaN;
 const maxContext=reading(engine?.max_context??selected?.context);
 const historyRaw=raw?.history??{},count=Math.max(0,...Object.values(historyRaw).filter(Array.isArray).map(series=>series.length));
 const at=(key:string,index:number)=>{const series=historyRaw[key];return Array.isArray(series)?value(series[index-(count-series.length)]):null;};
 const baseTimeSec=hasReading(raw?.time)?raw.time:Date.now()/1000;
 const history:MonitorSample[]=Array.from({length:count},(_,index)=>({t:(baseTimeSec-(count-index-1))*1000,outputTps:selected?at('tok_s',index):null,promptTps:selected?at('prefill_tok_s_mean',index):null,cpuLoad:at('cpu',index),ramUsedGb:bytes(at('ram_used',index)),gpuLoad:at('gpu_util',index),vramUsedGb:bytes(at('gpu_mem_used',index)),gpuTempC:at('gpu_temp',index),powerW:at('gpu_power',index),pcieRxMbs:at('gpu_pcie_rx_mb',index),diskReadGbs:hasReading(at('disk_read_mb',index))?at('disk_read_mb',index)!/1024:null}));
 const metricInstance=selected??ordered.find(instance=>scoped.includes(instance)&&instance.metrics);
 const historyRows=Array.isArray(raw?.hardware?.gpus)?raw.hardware.gpus:(metricInstance?.gpus?.length?metricInstance.gpus:native.hardware?.gpus?.length===1?[native.hardware.gpus[0].index]:[]).map((index:number)=>({index}));
 const historyIds=new Set(historyRows.flatMap((row:Record<string,any>)=>{const g=nativeGpuIndex(row.index,native.hardware?.gpus,inventory?.gpus,row as any);return g?[gpuId(g)]:[];}));
 const historyDevices=(inventory?.gpus??[]).filter(gpu=>historyIds.has(gpuId(gpu)));
 for(const sample of history){
  sample.gpuIds=historyDevices.map(gpuId);
  if(historyDevices.length===1)sample.gpus=[{id:gpuId(historyDevices[0]),source:'sensor',sampledAt:safeIso(sample.t),utilizationPct:sample.gpuLoad,memoryUsedGb:sample.vramUsedGb,temperatureC:sample.gpuTempC,powerW:sample.powerW,pcieRxMbs:sample.pcieRxMbs}];
 }
 const totals=scoped.map(instance=>instance.metrics?.totals);
 const tokenTotal=(key:string)=>total(totals.map(item=>value(item?.[key])));
 const totalIn=tokenTotal('prompt_tokens'),totalReuse=tokenTotal('reused'),promptMs=tokenTotal('prompt_ms'),decodeMs=tokenTotal('decode_ms');
 const invVramTotal=gpuCapacity(inventory?.gpus??[]);
 const inv=inventory?.gpus??[];
 const sensorVramTotal=gpuMetric(inv,gpus,'memoryTotalGb')??0;
 const aggregateVramUsed=inv.length?gpuMetric(inv,gpus,'memoryUsedGb'):bytes(hardware?.gpu_mem_used);
 return{phase:['idle','reading','thinking','generating','loading','error'].includes(phase)?phase as MonitorState['phase']:'error',phaseLabel:selected?.error??(phase==='idle'?'Waiting for a request':phase==='reading'?'Reading your message':phase==='generating'?'Generating a reply':phase==='loading'?'Loading model':'Model unavailable'),variantId:selected?.model??null,
  telemetry:{throughput:raw?'engine':'unavailable',thermals:hardware?'sensor':'unavailable',memory:hardware?'sensor':'unavailable',context:selected&&hasReading(used)?'reported':'unavailable'},
  prompt:{done:reading(live?.prompt_read),total:reading(live?.prompt_total),pct:hasReading(live?.prompt_read)&&hasReading(live?.prompt_total)&&live.prompt_total>0?Math.max(0,Math.min(100,live.prompt_read/live.prompt_total*100)):0},generation:{done:value(live?.generated),total:value(live?.max_tokens)},outputTps:reading(live?.tok_s),promptTps:reading(live?.prefill_tok_s_mean),
  queue:{running:total(scoped.map(instance=>instance.metrics?.live?value(instance.metrics.live.running)??(['reading','generating'].includes(instance.metrics.live.state)?1:0):null)),waiting:total(scoped.map(instance=>value(instance.metrics?.live?.queued)))},
  context:{usedTokens:used,maxTokens:maxContext,pct:hasReading(used)&&hasReading(maxContext)&&maxContext>0?Math.max(0,Math.min(100,used/maxContext*100)):NaN},expertCache:{used:reading(engine?.expert_slots),total:reading(engine?.experts),memoryGb:hasReading(engine?.expert_cache_mib)?engine.expert_cache_mib/1024:null,source:engine&&hasReading(engine.expert_slots)?'engine':'unavailable'},
  hardware:{gpus,cpuLoad:value(hardware?.cpu_pct??hardware?.cpu),gpuLoad:inv.length?gpuMetric(inv,gpus,'utilizationPct','mean'):value(hardware?.gpu_util),vramUsedGb:aggregateVramUsed,vramTotalGb:invVramTotal>0?invVramTotal:sensorVramTotal,ramUsedGb:bytes(hardware?.ram_used),ramTotalGb:positiveBytes(hardware?.ram_total)??(hasReading(inventory?.memory?.totalGb)?inventory!.memory.totalGb:NaN),gpuTempC:inv.length?gpuMetric(inv,gpus,'temperatureC','max'):value(hardware?.gpu_temp),tempLimitC:90,powerW:inv.length?gpuMetric(inv,gpus,'powerW'):value(hardware?.gpu_power),powerLimitW:inv.length?gpuMetric(inv,gpus,'powerLimitW'):value(hardware?.gpu_power_limit),pcieRxMbs:inv.length?gpuMetric(inv,gpus,'pcieRxMbs'):value(hardware?.gpu_pcie_rx_mb),diskReadGbs:hasReading(hardware?.disk_read_mb)?hardware.disk_read_mb/1024:null,diskWriteMbs:value(hardware?.disk_write_mb)},history,requests,
  mcp:raw?.mcp?{servers:raw.mcp.servers??[],tools:raw.mcp.tools??0}:undefined,
  totals:{tokensIn:totalIn,tokensOut:tokenTotal('output_tokens'),requests:tokenTotal('requests'),avgTps:NaN,since:selected?.loadedAt??instances[0]?.loadedAt??new Date().toISOString(),ttftMs:NaN,cachedTokens:totalReuse,uncachedTokens:hasReading(totalIn)&&hasReading(totalReuse)?Math.max(0,totalIn-totalReuse):NaN,promptMs:hasReading(promptMs)?promptMs:undefined,decodeMs:hasReading(decodeMs)?decodeMs:undefined}
 };
}

/** The readings of a GPU tile the host's own sensors may fill where the engine has none. */
const SENSOR_FIELDS=['utilizationPct','memoryUsedGb','temperatureC','powerW','powerLimitW','pcieRxMbs','pcieTxMbs','pcieGen','pcieGenMax','pcieWidth','pcieWidthMax','memoryFreeGb','memoryTotalGb'] as const satisfies readonly (keyof GpuReading)[];

/** GPU temperature, load, VRAM, power and PCIe come from the engine's metrics while a model runs. With no model loaded (or an engine that
 *  reports none of them) the host's own sensors fill in: nvidia-smi, or the AMD/Intel sysfs readings the host probes itself. */
export function withHostSensors(live:MonitorState,host:MonitorState|null):MonitorState{
 const s=host?.hardware,h=live.hardware;if(!s||!h)return live;

 const pick=<T,>(a:T,b:T)=>hasReading(a as unknown)?a:b;
 const mergedGpus=h.gpus?.length?h.gpus.map(g=>{const sensor=s.gpus?.find(x=>x.id===g.id);if(!sensor)return g;
  const merged:GpuReading={...g};for(const key of SENSOR_FIELDS)if(!hasReading(g[key] as unknown)&&hasReading(sensor[key] as unknown))(merged as any)[key]=sensor[key];
  return {...merged,busId:sensor.busId??g.busId,pciePath:sensor.pciePath??g.pciePath,source:g.source==='unavailable'?sensor.source:g.source,fanPct:g.fanPct??sensor.fanPct,clockMhz:g.clockMhz??sensor.clockMhz};}):(s.gpus??[]);
 return {...live,hardware:{...h,
  // The fan and the clock are the host's own readings; the engine's metrics do not carry them (#3628).
  // Field by field, not card by card (#5946 #4660 #3727): an engine that reports one reading of an AMD card on Windows (its memory in use,
  // or a power of 0) kept the host's own load and temperature out of the whole tile, which then read "not available".
  gpus:mergedGpus,
  cpuTempC:s.cpuTempC,ssdTempC:s.ssdTempC,energyWh:s.energyWh,
  gpuLoad:pick(h.gpuLoad,s.gpuLoad),vramUsedGb:pick(h.vramUsedGb,s.vramUsedGb),vramTotalGb:hasReading(h.vramTotalGb)&&h.vramTotalGb>0?h.vramTotalGb:s.vramTotalGb,gpuTempC:pick(h.gpuTempC,s.gpuTempC),
  powerW:pick(h.powerW,s.powerW),powerLimitW:pick(h.powerLimitW,s.powerLimitW),pcieRxMbs:pick(h.pcieRxMbs,s.pcieRxMbs)}};
}
