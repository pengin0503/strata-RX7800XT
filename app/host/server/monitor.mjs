/** Live monitor: one state machine for phase, throughput, memory and thermals. */
import { variant as catalogVariant, footprint } from './catalog.mjs';
import { detect, cachedHardware } from './hardware.mjs';
import { readGpuTelemetry, gpuMemoryTotals } from './device-probes.mjs';
import { createSystemSampler, stopSystemTelemetry } from './system-telemetry.mjs';
import { stopWindowsGpu } from './windows-gpu.mjs';
import { sensorPace, WATCH_MS } from './sensor-pace.mjs';
import { readTemperatures, stopTemperatures } from './temperature-telemetry.mjs';
import { addEnergy, energyWh, meteredPowerW, reportedPowerW } from './energy-meter.mjs';
import { state as servingState } from './serving.mjs';
import { originalDashboard } from './monitor-dashboard.mjs';
import { get as getStore } from './store.mjs';
import * as supervisor from './supervisor.mjs';
import { clamp, round } from './util.mjs';

const HISTORY = 60;

const state = {
  phase: 'idle',
  phaseLabel: 'Waiting for a request',
  variantId: null,
  prompt: { done: 0, total: 0, pct: 0 },
  generation: { done:null,total:null },
  queue: { running: 0, waiting: 0 },
  context: { usedTokens: 0, maxTokens: 32768, pct: 0 },
  expertCache: { used: 48, total: 64 },
  hardware: {
    gpus: [],
    gpuLoad: 3,
    vramUsedGb: 2.1,
    vramTotalGb: 24,
    ramUsedGb: 14,
    ramTotalGb: 32,
    gpuTempC: 44,
    tempLimitC: 100,
  },
  history: [],
  totals: {
    tokensIn: 0,
    tokensOut: 0,
    requests: 0,
    avgTps: 0,
    since: new Date().toISOString(),
    /** Time to first token, averaged over the session. */
    ttftMs: 0,
    /** Prompt-cache accounting. Everything the engine read is either reused
     *  from the previous request's KV state or processed fresh. */
    cachedTokens: 0,
    uncachedTokens: 0,
    usageRequests: 0,
    latencyRequests: 0,
  },
  /** Where the context window actually went, so the breakdown can be shown. */
  contextParts: { system: 0, tools: 0, messages: 0 },
  target: { gpuLoad: 3, outputTps: 0, promptTps: 0 },
  /** Which numbers come from the engine and which Strata has to estimate. */
  telemetry: { throughput: 'estimated', thermals: 'estimated', memory: 'estimated', ttftMs: null },
};

let hubRef = null;
let hwCache = null;
let ticker = null;
let memoryWarningShown = false;
let sensorsPending = false, sensorsAt = 0, sensorPollSeq = 0;
/* The Monitor screen asks (GET /api/monitor) every few seconds while it is open; a model that is loaded counts as live (#4066). */
let watchedUntil = 0, drivesUntil = 0, windowsActiveUntil = 0, liveProbe = () => false;
const hostStartedAt = Date.now();
/** The drive-temperature reader is not started in the first minute of the host: the app's own start-up traffic is not a person looking at the Monitor (#4661). */
export const DRIVES_AFTER_MS = 60000;
/** Only the Monitor screen's own ask (GET /api/monitor?drives=1) wants drive temperatures; the start-up fetch and the Models page do not show them. */
export function watchDrives() { drivesUntil = Date.now() + WATCH_MS; }
export function watch() {
  const wasIdle = Date.now() >= watchedUntil;
  watchedUntil = Date.now() + WATCH_MS;
  if (wasIdle) sensorsAt = 0;                                    // opening the Monitor after a quiet spell reads the card at once
}
export function setLiveProbe(probe) { liveProbe = typeof probe === 'function' ? probe : () => false; }
let systemReading=null;
/* CPU and SSD temperatures (null where this PC cannot give one) and the GPU energy used since the host started (#3628). */
let temperatures={cpuTempC:null,ssdTempC:null};
const sampleSystem=createSystemSampler();
const finite = value => typeof value==='number'&&Number.isFinite(value);
function aggregate(readings,key,mode='sum') {
  const values=readings.map(g=>g[key]).filter(finite);
  if(!values.length)return null;
  return mode==='max'?Math.max(...values):values.reduce((n,v)=>n+v,0)/(mode==='mean'?values.length:1);
}

let tickHardwareCache = null;
function hardwareSnapshot() {
  if (tickHardwareCache) return tickHardwareCache;
  const demo=process.env.STRATA_REAL_ENGINE!=='1',hw=state.hardware;
  const devices=cachedHardware()?.gpus??hwCache?.gpus??[];
  const deviceById=new Map(devices.map(g=>[g.id??`${g.vendor}:${g.index}`,g]));
  const memoryPools=Math.max(1,devices.filter(g=>!g.unified).length+Number(devices.some(g=>g.unified)));
  const readings=demo?devices.map((gpu,i)=>{
    const gpuVram=finite(gpu.vramGb)&&gpu.vramGb>=0?gpu.vramGb:hw.vramTotalGb;
    return {id:gpu.id??`${gpu.vendor}:${gpu.index}`,vendor:gpu.vendor,backend:gpu.backend,source:'demo',sampledAt:new Date().toISOString(),utilizationPct:Math.round(clamp(hw.gpuLoad+i*2,0,100)),temperatureC:Math.round(hw.gpuTempC+i),memoryUsedGb:round(Math.min(gpuVram,hw.vramUsedGb/memoryPools),2),powerW:gpu.unified?null:round(35+hw.gpuLoad*2,0),powerLimitW:gpu.unified?null:300,pcieGen:gpu.unified?null:4,pcieGenMax:gpu.unified?null:4,pcieWidth:gpu.unified?null:16,pcieRxMbs:gpu.unified?null:round(hw.gpuLoad*1.2,1),fanPct:gpu.unified?null:Math.round(30+hw.gpuLoad*0.5),clockMhz:gpu.unified?null:Math.round(1400+hw.gpuLoad*14)};
  }):hw.gpus.map(g=>{
    const meta=deviceById.get(g.id);
    return meta?{...(g.vendor===undefined&&meta.vendor!==undefined?{vendor:meta.vendor}:{}),...(g.backend===undefined&&meta.backend!==undefined?{backend:meta.backend}:{}),...g}:{...g};
  });
  const discreteDevices=devices.filter(g=>!g.unified);
  const discreteIds=new Set(discreteDevices.map(g=>g.id??`${g.vendor}:${g.index}`));
  const discreteReadings=discreteDevices.length?readings.filter(r=>discreteIds.has(r.id)):readings;
  const primaryReadings=discreteReadings.length?discreteReadings:readings;
  let memory = gpuMemoryTotals(devices,readings);
  if(memory.used===null&&discreteDevices.length>0&&discreteDevices.length<devices.length) {
    memory = gpuMemoryTotals(discreteDevices,discreteReadings);
  }
  // Multi-GPU coexistence (e.g. AMD ROCm RX 7800 XT + optional NVIDIA CUDA RTX 3060):
  // if one discrete card's sensor is momentarily unavailable, still report partial discrete VRAM used
  // rather than dropping the entire machine's VRAM reading to null.
  if(memory.used===null&&discreteDevices.length>1) {
    const partialUsed=aggregate(discreteReadings,'memoryUsedGb','sum');
    if(partialUsed!==null) memory={used:round(partialUsed,2),total:memory.total};
  }
  return {
    gpus:readings,cpus:systemReading?.cpus??[],cpuLoad:systemReading?.cpuLoad??null,
    gpuLoad:aggregate(primaryReadings,'utilizationPct','mean')??aggregate(readings,'utilizationPct','mean'),
    vramUsedGb:memory.used,
    vramTotalGb:memory.total,
    ramUsedGb:systemReading?.ramUsedGb??null,ramTotalGb:systemReading?.ramTotalGb??hw.ramTotalGb,
    gpuTempC:aggregate(primaryReadings,'temperatureC','max')??aggregate(readings,'temperatureC','max'),tempLimitC:hw.tempLimitC,
    powerW:reportedPowerW(readings),powerLimitW:reportedPowerW(readings,'powerLimitW'),
    pcieRxMbs:aggregate(primaryReadings,'pcieRxMbs')??aggregate(readings,'pcieRxMbs'),
    cpuTempC:demo?54:temperatures.cpuTempC,ssdTempC:demo?41:temperatures.ssdTempC,energyWh:round(energyWh(),3),
    diskReadGbs:systemReading?.diskReadGbs??null,diskWriteMbs:systemReading?.diskWriteMbs??null,
  };
}

export function init(hub, hardware) {
  hubRef = hub;
  hwCache = hardware ?? null;
  supervisor.init(hub);
  const total = Number(hardware?.memory?.totalGb);
  if (Number.isFinite(total) && total > 0) state.hardware.ramTotalGb = Math.round(total);
  const used = Number(hardware?.memory?.usedGb);
  if (Number.isFinite(used) && used >= 0) state.hardware.ramUsedGb = Math.round(used);
  const vram = Number(hardware?.accelerator?.usableVramGb);
  if (Number.isFinite(vram) && vram > 0) state.hardware.vramTotalGb = Math.round(vram);
  state.hardware.tempLimitC = hardware?.accelerator?.unified ? 105 : 90;
  state.expertCache = { used: 0, total: 64 };
  state.history = [];
  state.totals.since = new Date().toISOString();

  if (ticker) clearInterval(ticker);
  ticker = setInterval(tick, 1000);
  ticker.unref?.();
}

function approach(current, target, factor = 0.22) {
  const c = finite(current) ? current : (finite(target) ? target : 0);
  const t = finite(target) ? target : c;
  return c + (t - c) * factor;
}

function tick() {
  const now=Date.now();
  const isLive=supervisor.status().running||!!liveProbe();
  const isWatched=now<watchedUntil;
  const hasClients=!hubRef||hubRef.size>0;
  const allowWindowsPoll=isWatched||(isLive&&hasClients);
  if(allowWindowsPoll)windowsActiveUntil=Math.max(windowsActiveUntil,isWatched?watchedUntil:now);
  const pace=sensorPace({live:isLive,watchedUntil,now});
  const skipIdleProbes=!!hubRef&&hubRef.size===0&&!isWatched&&!isLive;
  if(!skipIdleProbes&&!sensorsPending&&Date.now()-sensorsAt>=pace.intervalMs){
    sensorsPending=true;sensorsAt=Date.now();
    const myPoll=++sensorPollSeq;
    const hardware=cachedHardware()??hwCache;
    let settled=false;
    const guardTimer=setTimeout(()=>{if(!settled&&myPoll===sensorPollSeq){settled=true;sensorsPending=false;}},15000);
    guardTimer.unref?.();
    const gpuPromise=Promise.resolve().then(()=>readGpuTelemetry(hardware?.gpus??[],{transfer:pace.transfer,windowsPoll:allowWindowsPoll})).catch(()=>[]);
    const sysPromise=Promise.resolve().then(()=>sampleSystem(hardware?.processors??[],{windowsPoll:allowWindowsPoll})).catch(()=>null);
    const tempPromise=(process.env.STRATA_REAL_ENGINE==='1'&&Date.now()<drivesUntil&&Date.now()-hostStartedAt>DRIVES_AFTER_MS?readTemperatures():Promise.resolve(temperatures)).catch(()=>({cpuTempC:null,ssdTempC:null}));
    void Promise.all([gpuPromise,sysPromise,tempPromise])
      .then(([readings,system,temps])=>{
        if(myPoll!==sensorPollSeq)return;
        state.hardware.gpus=Array.isArray(readings)?readings:[];
        systemReading=system&&typeof system==='object'?system:null;
        temperatures=temps&&typeof temps==='object'?temps:{cpuTempC:null,ssdTempC:null};
      })
      .catch(()=>{})
      .finally(()=>{clearTimeout(guardTimer);settled=true;if(myPoll===sensorPollSeq)sensorsPending=false;});
  }
  /* #4661: the drive-temperature reader asks every physical drive for its temperature. Only while the Monitor is looked at, never from the first second of the app
     (on some PCs the storage queries stall the whole system); it ends a couple of minutes after the Monitor was last seen. */
  if(Date.now()>drivesUntil+120000)stopTemperatures();
  if(!allowWindowsPoll&&Date.now()>Math.max(watchedUntil,windowsActiveUntil)+120000){stopSystemTelemetry();stopWindowsGpu();}
  /* Energy accounting runs once per tick after measuredHardware is computed below. */
  const hw = state.hardware;
  const busy = state.phase === 'generating' || state.phase === 'reading' || state.phase === 'thinking';

  // Real numbers whenever a real engine is running.
  const engine = supervisor.status() ?? {};
  const engineMetrics = engine.metrics ?? {};
  if(state.hardware.ramUsedGb > state.hardware.ramTotalGb && !memoryWarningShown){
    console.warn('Memory reading exceeded physical capacity; clamping the monitor snapshot.');
    memoryWarningShown = true;
  }
  if(state.hardware.ramUsedGb <= state.hardware.ramTotalGb) memoryWarningShown = false;
  if (engine.running && engineMetrics.source === 'engine') {
    state.telemetry.throughput = 'engine';
    state.telemetry.memory = 'estimated';
    if (state.phase === 'generating' && finite(engineMetrics.outputTps) && engineMetrics.outputTps > 0) state.target.outputTps = engineMetrics.outputTps;
    if (finite(engineMetrics.promptTps) && engineMetrics.promptTps > 0) state.target.promptTps = engineMetrics.promptTps;
    if (finite(engineMetrics.kvUsage) && engineMetrics.kvUsage > 0) {
      state.context.usedTokens = Math.round(clamp(engineMetrics.kvUsage, 0, 1) * state.context.maxTokens);
    }
    const v = engine.modelId ? catalogVariant(engine.modelId) : null;
    if (v && finite(v.kvKbPerToken)) {
      const kvUsed = (state.context.usedTokens / 1024) * (v.kvKbPerToken / 1024);
      const weightsGb = footprint(v, state.context.usedTokens || 1024)?.weightsGb;
      const estimate = (finite(weightsGb) ? weightsGb : 0) + kvUsed;
      if (finite(estimate)) state.hardware.vramUsedGb = clamp(estimate, 0.2, Math.max(0.2, state.hardware.vramTotalGb));
    }
    state.queue.running = engineMetrics.requestsProcessing || (busy ? 1 : 0);
    state.queue.waiting = engineMetrics.requestsDeferred || 0;
  } else {
    state.telemetry.throughput = process.env.STRATA_REAL_ENGINE !== '1' ? 'demo' : 'none';
  }

  state.target.gpuLoad = busy ? (state.phase === 'reading' ? 88 : 82) : state.phase === 'loading' ? 64 : 3;
  hw.gpuLoad = clamp(approach(hw.gpuLoad, state.target.gpuLoad) + (Math.random() - 0.5) * 3, 1, 100);

  const modelVram = state.variantId ? 0 : 0;
  const targetVram = busy
    ? Math.min(hw.vramTotalGb, hw.vramTotalGb * 0.86)
    : state.phase === 'loading'
      ? hw.vramTotalGb * 0.55
      : 2.4 + modelVram;
  if (process.env.STRATA_REAL_ENGINE !== '1') hw.vramUsedGb = clamp(approach(hw.vramUsedGb, targetVram, 0.14), 0.4, Math.max(0.4, hw.vramTotalGb));

  const ramTarget = busy ? hw.ramTotalGb * 0.66 : hw.ramTotalGb * 0.44;
  if (process.env.STRATA_REAL_ENGINE !== '1') hw.ramUsedGb = clamp(approach(hw.ramUsedGb, ramTarget, 0.08), 1, Math.max(1, hw.ramTotalGb));

  const tempTarget = busy ? hw.tempLimitC - 18 : 44;
  hw.gpuTempC = clamp(approach(hw.gpuTempC, tempTarget, 0.05) + (Math.random() - 0.5), 32, Math.max(32, hw.tempLimitC));

  const demo = process.env.STRATA_REAL_ENGINE !== '1';
  const outNow = state.phase === 'generating' ? state.target.outputTps : 0;
  const promptNow = state.phase === 'reading' ? state.target.promptTps : 0;
  tickHardwareCache = null;
  try {
    const measuredHardware = hardwareSnapshot();
    tickHardwareCache = measuredHardware;
    addEnergy(meteredPowerW(reportedPowerW(hardwareSnapshot().gpus)), now);   /* the engine's own reading counts where the host has none (#3727) */
    measuredHardware.energyWh = round(energyWh(), 3);
    state.telemetry.thermals = demo ? 'demo' : measuredHardware.gpuTempC !== null ? 'sensor' : 'none';
    state.telemetry.memory = demo ? 'demo' : measuredHardware.vramUsedGb !== null ? 'sensor' : state.variantId ? 'estimated' : 'none';

    state.history = [
      ...state.history.slice(-(HISTORY - 1)),
      {
        t: now,
        outputTps: round(outNow * (demo ? 0.9 + Math.random() * 0.2 : 1), 1),
        promptTps: round(promptNow * (demo ? 0.9 + Math.random() * 0.2 : 1), 0),
        ...measuredHardware,
      },
    ];

    if (!engine.running) state.queue.running = busy ? 1 : 0;
    state.context.pct = clamp((state.context.usedTokens / Math.max(state.context.maxTokens, 1)) * 100, 0, 100);
    if (!hubRef || hubRef.size > 0) hubRef?.send('monitor', snapshot(measuredHardware));
  } finally {
    tickHardwareCache = null;
  }
}

export function snapshot(precomputedHardware) {
  const last = state.history.at(-1);
  const engine = supervisor.status() ?? {};
  const engineMetrics = engine.metrics ?? {};
  if(state.hardware.ramUsedGb > state.hardware.ramTotalGb && !memoryWarningShown){
    console.warn('Memory reading exceeded physical capacity; clamping the monitor snapshot.');
    memoryWarningShown = true;
  }
  if(state.hardware.ramUsedGb <= state.hardware.ramTotalGb) memoryWarningShown = false;
  const result = {
    phase: state.phase,
    phaseLabel: state.phaseLabel,
    variantId: state.variantId ?? getStore().loaded,
    prompt: { ...state.prompt },
    generation: { ...state.generation },
    outputTps: state.phase === 'generating' ? round(state.target.outputTps, 1) : (last?.outputTps ?? 0),
    promptTps: ['reading','thinking','generating'].includes(state.phase) ? Math.round(state.target.promptTps) : (last?.promptTps ?? 0),
    queue: { ...state.queue },
    context: { ...state.context, parts: { ...state.contextParts } },
    expertCache: { ...state.expertCache },
    hardware: precomputedHardware ?? hardwareSnapshot(),
    requests: servingState().requests,
    conversationCache: { source: 'unavailable' },
    history: state.history,
    totals: { ...state.totals },
    telemetry: { ...state.telemetry, system:systemReading?'sensor':'none' },
    engine: {
      status: engine.status,
      running: engine.running,
      pid: engine.pid,
      port: engine.port,
      modelId: engine.modelId,
      metricsSource: engineMetrics.source ?? 'none',
      command: engine.command,
      binary: engine.binary,
      startedAt: engine.startedAt,
      logCount: engine.logCount,
    },
  };
  return engine.running&&engineMetrics.source==='engine'&&engineMetrics.dashboard?originalDashboard(engineMetrics.dashboard,cachedHardware()??hwCache,result):result;
}

export function setContextMax(max) {
  if (Number.isFinite(max) && max > 0) state.context.maxTokens = max;
}

export function setRecordedContext(params = {}) {
  const { tokensIn, tokensOut, usageSource, requestId, sessionId } = params && typeof params === 'object' ? params : {};
  const available = Number.isFinite(tokensIn) && tokensIn >= 0 && Number.isFinite(tokensOut) && tokensOut >= 0;
  state.context = { ...state.context, usedTokens: available ? tokensIn + tokensOut : 0, requestId, sessionId };
  state.context.pct = available ? clamp(state.context.usedTokens / Math.max(1, state.context.maxTokens) * 100, 0, 100) : 0;
  state.contextParts = {};
  state.telemetry.context = available ? usageSource : 'unavailable';
}

/**
 * Records how full the context window is *now*.
 *
 * This used to **accumulate** — `usedTokens += tokensIn + tokensOut` — while the
 * per-part split beside it was computed as an absolute size. The two disagreed,
 * and the accumulating one is simply the wrong quantity: a context window is a
 * sliding space, so what matters is what has to fit in it at this moment, not
 * the sum of everything ever sent through it.
 *
 * The visible result was a meter that climbed past its own maximum within one
 * conversation — "40k / 32K tokens, 100%", clamped, with no way back down — on
 * the one indicator that tells a reader why a local model's answers are getting
 * worse.
 */
export function setContext(parts) {
  const p = parts && typeof parts === 'object' ? parts : {};
  const nonNeg = (v) => { const n = Number(v); return Number.isFinite(n) && n >= 0 ? n : 0; };
  state.contextParts = {
    system: nonNeg(p.system),
    tools: nonNeg(p.tools),
    messages: nonNeg(p.messages),
  };
  state.context.usedTokens =
    state.contextParts.system + state.contextParts.tools + state.contextParts.messages;
  state.context.pct = clamp((state.context.usedTokens / Math.max(state.context.maxTokens, 1)) * 100, 0, 100);
}

export function resetContext() {
  state.context.usedTokens = 0;
  state.context.pct = 0;
  state.contextParts = { system: 0, tools: 0, messages: 0 };
}

export function setExpertCache(used, total = 64) {
  const u = Number(used), t = Number(total);
  state.expertCache = {
    used: Number.isFinite(u) && u >= 0 ? u : 0,
    total: Number.isFinite(t) && t > 0 ? t : 64,
  };
}

export async function setModel(id) {
  state.variantId = id;
  if (!id) {
    state.phase = 'idle';
    state.phaseLabel = 'Waiting for a request';
    state.expertCache = { used: 0, total: 64 };
    return;
  }
  const hw = hwCache ?? (await detect().catch(() => null));
  const v = getStore();
  const total = 64;
  const demo=process.env.STRATA_REAL_ENGINE!=='1';
  const used = v.loaded&&demo ? Math.round(total * 0.75) : 0;
  state.expertCache = { used, total, source:demo?'demo':'none' };
  const vram = Number(hw?.accelerator?.usableVramGb);
  if (Number.isFinite(vram) && vram > 0) state.hardware.vramTotalGb = Math.round(vram);
  const ram = Number(hw?.memory?.totalGb);
  if (Number.isFinite(ram) && ram > 0) state.hardware.ramTotalGb = Math.round(ram);
}

export async function beginLoading(id) {
  state.variantId = id;
  state.phase = 'loading';
  state.phaseLabel = 'Loading model into memory';
  state.prompt = { done: 0, total: 0, pct: 0 };
  state.queue.waiting = 0;
  if (!hubRef || hubRef.size > 0) hubRef?.send('monitor', snapshot());
}

export function beginReading(tokens, id) {
  state.variantId = id;
  state.phase = 'reading';
  state.phaseLabel = 'Reading prompt';
  const total = Number.isFinite(Number(tokens)) ? Math.max(0, Number(tokens)) : 0;
  state.prompt = { done: 0, total, pct: 0 };
  state.generation={done:null,total:Number(getStore().expert?.['sample.maxTokens'])||null};
  state.target.promptTps = process.env.STRATA_REAL_ENGINE !== '1' ? 1400 + Math.random() * 500 : 0;
  if (!hubRef || hubRef.size > 0) hubRef?.send('monitor', snapshot());
}

export function progressReading(done) {
  const safeDone = Number.isFinite(Number(done)) ? Math.max(0, Number(done)) : 0;
  state.prompt.done = Math.min(safeDone, state.prompt.total);
  state.prompt.pct = state.prompt.total ? clamp((state.prompt.done / state.prompt.total) * 100, 0, 100) : 100;
  if (state.prompt.pct >= 100 && state.phase === 'reading') {
    state.phase = 'thinking';
    state.phaseLabel = 'Thinking';
  }
  if (!hubRef || hubRef.size > 0) hubRef?.send('monitor', snapshot());
}

export function beginGenerating() {
  state.phase = 'generating';
  state.phaseLabel = 'Generating response';
  state.target.outputTps = process.env.STRATA_REAL_ENGINE !== '1' ? 34 + Math.random() * 14 : 0;
  if (!hubRef || hubRef.size > 0) hubRef?.send('monitor', snapshot());
}

export function progressOutput(tokens) {
  if(Number.isFinite(tokens)&&tokens>=0)state.generation.done=tokens;
}

export function beginThinking() {
  state.phase = 'thinking';
  state.phaseLabel = 'Thinking';
  if (!hubRef || hubRef.size > 0) hubRef?.send('monitor', snapshot());
}

export function idle(label = 'Waiting for a request') {
  state.phase = 'idle';
  state.phaseLabel = label;
  state.prompt = { done: 0, total: 0, pct: 0 };
  state.target.outputTps = 0;
  state.target.promptTps = 0;
  state.queue = { running: 0, waiting: state.queue.waiting };
  if (!hubRef || hubRef.size > 0) hubRef?.send('monitor', snapshot());
}

export function record(metrics = {}) {
  const { tokensIn, tokensOut, durationMs = 0, ttftMs = null, cachedTokens = null, tps: answerTps = null } = metrics && typeof metrics === 'object' ? metrics : {};
  if (Number.isFinite(tokensIn) && tokensIn >= 0) state.totals.tokensIn += tokensIn;
  if (Number.isFinite(tokensOut) && tokensOut >= 0) state.totals.tokensOut += tokensOut;
  state.totals.requests += 1;
  // The average is of answer speeds (tokens over decode time). A request with no decode figure is left out: dividing by the whole request would
  // put the prompt reading into it and read lower than the engine and the chat do.
  if (Number.isFinite(answerTps) && answerTps > 0) {
    const tps = answerTps;
    const n = ++state.totals.usageRequests;
    state.totals.avgTps = round((state.totals.avgTps * (n - 1) + tps) / n, 1);
  }

  // Time to first token, averaged the same way as throughput.
  if (Number.isFinite(ttftMs) && ttftMs >= 0) {
    const n = ++state.totals.latencyRequests;
    state.totals.ttftMs = Math.round(((state.totals.ttftMs * (n - 1)) + ttftMs) / n);
  }

  // Include cache reuse only when the inference server reports it.
  if (Number.isFinite(cachedTokens) && cachedTokens >= 0 && Number.isFinite(tokensIn) && tokensIn >= 0) {
    const cached = Math.min(cachedTokens, tokensIn);
    state.totals.cachedTokens += cached;
    state.totals.uncachedTokens += Math.max(0, tokensIn - cached);
  }
}

export function queueWaiting(n) {
  const num = Number(n);
  state.queue.waiting = Number.isFinite(num) && num >= 0 ? Math.trunc(num) : 0;
}

export function currentOutputTps() {
  return state.target.outputTps;
}
