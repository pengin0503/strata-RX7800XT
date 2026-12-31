import { reportingOsRuntimeProfile } from './rx7800xt/os-runtime-profile.mjs';
import {resolveInventoryGpu,gpuIdentity} from '../src/lib/gpu-identity.mjs';
import {gpuMemoryTotals} from './device-probes.mjs';
import { isRx7800Xt, safeHipCapHeadroom } from './windows-gpu.mjs';

const GIB = 1024 ** 3;
const MEASURE_SET = new Set(['temperatureC','utilizationPct','memoryUsedGb','memoryTotalGb','memoryFreeGb','powerW','powerLimitW','pcieGen','pcieGenMax','pcieWidth','pcieWidthMax','pcieRxMbs','pcieTxMbs','fanPct','clockMhz']);
const validReading=(key,v)=>isFiniteNum(v)&&v>=0&&(!['temperatureC','utilizationPct','fanPct'].includes(key)||v<=(key==='temperatureC'?150:100))&&(!['pcieGen','pcieGenMax','pcieWidth','pcieWidthMax'].includes(key)||(Number.isInteger(v)&&v>=1&&v<=(key.includes('Gen')?7:32)));

const isFiniteNum = n => typeof n === 'number' && Number.isFinite(n);
const toGb = n => (isFiniteNum(n)&&n>=0 ? n / GIB : null);
const maxPct = (used, total) => (isFiniteNum(used) && isFiniteNum(total) && total > 0 ? Math.max(0, Math.min(100, (used / total) * 100)) : 0);
const toIsoFromEpochSec = (sec, fallbackIso) => {
  if (!isFiniteNum(sec)) return fallbackIso;
  const d = new Date(sec * 1000);
  return Number.isFinite(d.getTime()) ? d.toISOString() : fallbackIso;
};

/** The engine's numbers win; a number the engine leaves out comes from the host's own reading of the same card. */
export function mergeOwnReading(engine, own) {
  if (!own) return engine;
  const merged = { ...own };
  let engineGave = false;
  for (const k in engine) {
    const v = engine[k];
    if (v !== null && v !== undefined) {
      if (MEASURE_SET.has(k)) {
        if (!validReading(k,v)) continue;
        engineGave = true;
      }
      merged[k] = v;
    }
  }
  merged.source = engineGave ? 'engine' : own.source;
  if(!engineGave)merged.sampledAt=own.sampledAt;
  return merged;
}

/** Report the active profile’s HIP headroom when an RX 7800 XT (gfx1101) is present, otherwise null. */
const targetRx=g=>isRx7800Xt(g)&&Number.isFinite(g?.vramGb)&&g.vramGb>=15.9&&g.vramGb<=16.1;
export function rx7800XtHeadroom(devices, vramUsedGb, options) {
  if (!Array.isArray(devices) || devices.filter(targetRx).length!==1) return null;
  const profile = reportingOsRuntimeProfile(options);
  return profile ? safeHipCapHeadroom(vramUsedGb, { capMib: profile.vramCapMiB }) : null;
}

/** Translate the original Strata /metrics dashboard without inventing missing sensors. */
export function originalDashboard(raw, hardware, fallback) {
  if(!raw||typeof raw!=='object'||!raw.live||!raw.engine)return fallback;
  const live = raw.live, engine = raw.engine, hw = raw.hardware ?? {}, history = raw.history ?? {}, cache = raw.conversation_cache, totals = raw.totals;
  const devices = hardware?.gpus ?? [];
  const nowMs = Date.now();
  const nowIso = new Date(nowMs).toISOString();

  // The host's own sensor readings (nvidia-smi, amdgpu sysfs, the Windows GPU counters) fill in what the engine does not report:
  // an AMD card on Windows has no engine reader at all, and the engine never gives the fan or the clock (#3727).
  const own = new Map();
  for (const r of fallback?.hardware?.gpus ?? []) own.set(r.id, r);
  const rawGpus=Array.isArray(hw.gpus)?hw.gpus:devices.length===1
    ? [{index:devices[0].index,util:hw.gpu_util,mem_used:hw.gpu_mem_used,mem_total:hw.gpu_mem_total,temp:hw.gpu_temp,power:hw.gpu_power,power_limit:hw.gpu_power_limit,pcie_gen:hw.gpu_pcie_gen,pcie_gen_max:hw.gpu_pcie_gen_max,pcie_width:hw.gpu_pcie_width,pcie_width_max:hw.gpu_pcie_width_max,pcie_rx_mb:hw.gpu_pcie_rx_mb,pcie_tx_mb:hw.gpu_pcie_tx_mb}]
    : [];
  const engineById=new Map(),ambiguous=new Set();let unmapped=0;
  for(const g of rawGpus){
    const device=resolveInventoryGpu(g,devices);
    if(!device){unmapped++;continue;}
    const id=gpuIdentity(device);
    if(ambiguous.has(id))continue;
    if(engineById.has(id)){engineById.delete(id);ambiguous.add(id);unmapped++;continue;}
    const row={id,source:'engine',sampledAt:nowIso};
    for(const [key,value] of Object.entries({
      temperatureC:g.temp,utilizationPct:g.util,memoryUsedGb:toGb(g.mem_used),memoryTotalGb:toGb(g.mem_total),
      powerW:g.power,powerLimitW:g.power_limit,pcieGen:g.pcie_gen,pcieGenMax:g.pcie_gen_max,
      pcieWidth:g.pcie_width,pcieWidthMax:g.pcie_width_max,pcieRxMbs:g.pcie_rx_mb,pcieTxMbs:g.pcie_tx_mb,
    }))row[key]=validReading(key,value)?value:null;
    engineById.set(id,row);
  }
  const readings=devices.flatMap(d=>{
    const id=gpuIdentity(d),row=engineById.get(id),host=own.get(id);
    return row?[mergeOwnReading(row,host)]:host?[host]:[];
  });
  // Host inventory may be empty on a platform without a detector. Preserve
  // the engine's aggregate then, but do not attribute it to an invented GPU.
  const memory=gpuMemoryTotals(devices,readings);
  const metric=(key,mode)=>{
    const vals=readings.map(r=>r[key]).filter(v=>validReading(key,v));
    if(!vals.length)return null;
    if(mode==='max')return Math.max(...vals);
    return vals.reduce((n,v)=>n+v,0)/(mode==='mean'?vals.length:1);
  };

  const last = raw.requests?.[0];
  const used = live.state !== 'idle' && live.state !== 'unloaded'
    ? (live.prompt_tokens ?? 0) + (live.generated ?? 0)
    : (last?.prompt_tokens ?? 0) + (last?.output_tokens ?? 0);
  const maximum = engine.max_context ?? fallback.context?.maxTokens ?? 0;

  let sampleCount = 0;
  for (const k in history) {
    const v = history[k];
    if (Array.isArray(v) && v.length > sampleCount) sampleCount = v.length;
  }
  const samples = new Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    const at=k=>Array.isArray(history[k])?history[k][i-(sampleCount-history[k].length)]:null;
    const diskReadMb=at('disk_read_mb');
    samples[i] = {
      t: nowMs - (sampleCount - 1 - i) * 1000,
      outputTps: at('tok_s') ?? null,
      promptTps: at('prefill_tok_s_mean') ?? null,
      gpuLoad: at('gpu_util') ?? null,
      vramUsedGb: toGb(at('gpu_mem_used')),
      gpuTempC: at('gpu_temp') ?? null,
      powerW: at('gpu_power') ?? null,
      pcieRxMbs: at('gpu_pcie_rx_mb') ?? null,
      cpuLoad: at('cpu') ?? null,
      ramUsedGb: toGb(at('ram_used')),
      diskReadGbs: isFiniteNum(diskReadMb) ? diskReadMb / 1024 : null,
    };
  }

  const requests = (raw.requests ?? []).map((r, i) => ({
    id: r.id ?? `engine-${r.time}-${i}`,
    at: toIsoFromEpochSec(r.time, nowIso),
    client: 'Local engine',
    endpoint: '/chat/completions',
    state: r.finish === 'error' ? 'error' : 'done',
    tokensIn: r.prompt_tokens ?? null,
    tokensOut: r.output_tokens ?? null,
    cachedTokens: r.reused ?? null,
    tps: r.decode_tok_s ?? null,
    promptTps: isFiniteNum(r.prompt_ms) && r.prompt_ms > 0 ? Math.max(0, (r.prompt_tokens ?? 0) - (r.reused ?? 0)) / (r.prompt_ms / 1000) : null,
    hitRate: r.hit_rate ?? null,
    pcieShare: r.pcie_share ?? null,
    durationMs: isFiniteNum(r.duration_s) ? r.duration_s * 1000 : 0,
    finishReason: r.finish ?? null,
    usageSource: 'reported',
    model: engine.model,
  }));

  const vramUsedGb=devices.length>1?memory.used:toGb(hw.gpu_mem_used)??memory.used??fallback.hardware?.vramUsedGb??null;
  const rxDevice=devices.filter(targetRx).length===1?devices.find(targetRx):null;
  const rxReading = rxDevice ? (readings.find(r=>r.id===gpuIdentity(rxDevice))??own.get(gpuIdentity(rxDevice))) : null;
  const rxVramUsedGb = devices.length > 1
    ? (rxReading?.memoryUsedGb ?? null)
    : (rxReading?.memoryUsedGb ?? vramUsedGb);
  const safeHipCap = rx7800XtHeadroom(devices, rxVramUsedGb);

  return {
    ...fallback,
    phase: live.state === 'unloaded' ? 'idle' : live.state,
    phaseLabel: live.state === 'generating' ? (live.phase ?? 'Generating response') : live.state === 'reading' ? 'Reading prompt' : 'Waiting for a request',
    prompt: { done: live.prompt_read ?? 0, total: live.prompt_total ?? 0, pct: maxPct(live.prompt_read ?? 0, live.prompt_total) },
    outputTps: live.tok_s ?? 0,
    promptTps: live.prefill_tok_s_mean ?? 0,
    generation: { done: live.generated ?? null, total: live.max_tokens ?? null },
    queue: { running: live.running ?? (live.state === 'reading' || live.state === 'generating' ? 1 : 0), waiting: live.queued ?? 0 },
    context: { usedTokens: used, maxTokens: maximum, pct: maxPct(used, maximum) },
    expertCache: { used: engine.expert_slots ?? 0, total: engine.experts ?? 0, memoryGb: isFiniteNum(engine.expert_cache_mib) ? engine.expert_cache_mib / 1024 : null, source: isFiniteNum(engine.expert_slots) ? 'engine' : 'none' },
    hardware: {
      ...fallback.hardware,
      gpus:devices.length?readings:fallback.hardware?.gpus,
      unmappedGpuReadings:unmapped,
      gpuLoad:devices.length>1?metric('utilizationPct','mean'):hw.gpu_util??fallback.hardware?.gpuLoad??null,
      vramUsedGb,
      vramTotalGb:devices.length>1?memory.total:toGb(hw.gpu_mem_total)??fallback.hardware?.vramTotalGb,
      gpuTempC:devices.length>1?metric('temperatureC','max'):hw.gpu_temp??fallback.hardware?.gpuTempC??null,
      powerW:devices.length>1?metric('powerW','sum'):hw.gpu_power??fallback.hardware?.powerW??null,
      powerLimitW:devices.length>1?metric('powerLimitW','sum'):hw.gpu_power_limit??fallback.hardware?.powerLimitW??null,
      pcieRxMbs:devices.length>1?metric('pcieRxMbs','sum'):hw.gpu_pcie_rx_mb??fallback.hardware?.pcieRxMbs??null,
      cpuLoad: hw.cpu ?? fallback.hardware?.cpuLoad,
      ramUsedGb: toGb(hw.ram_used) ?? fallback.hardware?.ramUsedGb,
      ramTotalGb: toGb(hw.ram_total) ?? fallback.hardware?.ramTotalGb,
      diskReadGbs: isFiniteNum(hw.disk_read_mb) ? hw.disk_read_mb / 1024 : null,
      diskWriteMbs: hw.disk_write_mb ?? null,
      ...(safeHipCap ? { safeHipCap } : {}),
    },
    history: samples.length ? samples : fallback.history,
    requests,
    totals: totals
      ? { ...fallback.totals, requests: totals.requests ?? 0, tokensIn: totals.prompt_tokens ?? 0, tokensOut: totals.output_tokens ?? 0, cachedTokens: totals.reused ?? 0, uncachedTokens: Math.max(0, (totals.prompt_tokens ?? 0) - (totals.reused ?? 0)), promptMs: totals.prompt_ms, decodeMs: totals.decode_ms, since: totals.since != null ? toIsoFromEpochSec(totals.since, fallback.totals?.since) : fallback.totals?.since }
      : fallback.totals,
    conversationCache: cache
      ? { source: 'engine', enabled: cache.enabled, parked: cache.parked, slots: cache.slots, memoryGb: toGb(cache.bytes), budgetGb: isFiniteNum(cache.budget_mib) ? cache.budget_mib / 1024 : null, parks: cache.parks, restores: cache.restores, evictions: cache.evictions, lastEvent: cache.last_event, lastAt: cache.last_at, lastTokens: cache.last_tokens, requests: cache.requests, requestsReused: cache.requests_reused, lastPrompt: cache.last_prompt, lastReused: cache.last_reused }
      : fallback.conversationCache,
    mcp: raw.mcp
      ? { tools: raw.mcp.tools, servers: (raw.mcp.servers ?? []).map(server => ({ name: server.name, state: server.status, transport: server.transport, info: server.info, error: server.error, tools: (server.tools ?? []).map(tool => ({ name: tool.tool ?? tool.name, description: tool.description })) })) }
      : undefined,
    telemetry: { ...fallback.telemetry, throughput: 'engine', context: 'reported', memory: 'engine', thermals: 'engine' },
  };
}
