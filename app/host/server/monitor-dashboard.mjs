import { reportingOsRuntimeProfile } from './rx7800xt/os-runtime-profile.mjs';
import { isRx7800Xt, safeHipCapHeadroom } from './windows-gpu.mjs';

const GIB = 1024 ** 3;
const MEASURE_SET = new Set(['temperatureC', 'utilizationPct', 'memoryUsedGb', 'powerW', 'powerLimitW', 'pcieGen', 'pcieGenMax', 'pcieWidth', 'pcieRxMbs']);

const isFiniteNum = n => typeof n === 'number' && Number.isFinite(n);
const toGb = n => (isFiniteNum(n) ? n / GIB : null);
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
      if (MEASURE_SET.has(k) && typeof v === 'number') {
        if (!Number.isFinite(v)) continue;
        engineGave = true;
      }
      merged[k] = v;
    }
  }
  merged.source = engineGave ? 'engine' : own.source;
  return merged;
}

/** Report the active profile’s HIP headroom when an RX 7800 XT (gfx1101) is present, otherwise null. */
export function rx7800XtHeadroom(devices, vramUsedGb, options) {
  if (!Array.isArray(devices) || !devices.some(isRx7800Xt)) return null;
  const profile = reportingOsRuntimeProfile(options);
  return profile ? safeHipCapHeadroom(vramUsedGb, { capMib: profile.vramCapMiB }) : null;
}

/** Translate the original Strata /metrics dashboard without inventing missing sensors. */
export function originalDashboard(raw, hardware, fallback) {
  const live = raw.live, engine = raw.engine, hw = raw.hardware ?? {}, history = raw.history ?? {}, cache = raw.conversation_cache, totals = raw.totals;
  const devices = hardware?.gpus ?? [];
  const nowMs = Date.now();
  const nowIso = new Date(nowMs).toISOString();

  // The host's own sensor readings (nvidia-smi, amdgpu sysfs, the Windows GPU counters) fill in what the engine does not report:
  // an AMD card on Windows has no engine reader at all, and the engine never gives the fan or the clock (#3727).
  const own = new Map();
  for (const r of fallback?.hardware?.gpus ?? []) own.set(r.id, r);
  const devicesByIndex = new Map();
  for (const d of devices) devicesByIndex.set(d.index, d);

  const rawGpus = hw.gpus ?? (devices.length === 1
    ? [{ index: devices[0].index, util: hw.gpu_util, mem_used: hw.gpu_mem_used, temp: hw.gpu_temp, power: hw.gpu_power, power_limit: hw.gpu_power_limit, pcie_gen: hw.gpu_pcie_gen, pcie_gen_max: hw.gpu_pcie_gen_max, pcie_width: hw.gpu_pcie_width, pcie_rx_mb: hw.gpu_pcie_rx_mb }]
    : []);

  const readings = rawGpus.map(g => {
    const device = devicesByIndex.get(g.index);
    const id = device?.id ?? `${device?.vendor ?? 'unknown'}:${g.index}`;
    return mergeOwnReading({
      id, source: 'engine', sampledAt: nowIso,
      temperatureC: g.temp ?? null, utilizationPct: g.util ?? null, memoryUsedGb: toGb(g.mem_used),
      powerW: g.power ?? null, powerLimitW: g.power_limit ?? null,
      pcieGen: g.pcie_gen ?? null, pcieGenMax: g.pcie_gen_max ?? null, pcieWidth: g.pcie_width ?? null, pcieRxMbs: g.pcie_rx_mb ?? null,
    }, own.get(id));
  });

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
    const diskReadMb = history.disk_read_mb?.[i];
    samples[i] = {
      t: nowMs - (sampleCount - 1 - i) * 1000,
      outputTps: history.tok_s?.[i] ?? null,
      promptTps: history.prefill_tok_s_mean?.[i] ?? null,
      gpuLoad: history.gpu_util?.[i] ?? null,
      vramUsedGb: toGb(history.gpu_mem_used?.[i]),
      gpuTempC: history.gpu_temp?.[i] ?? null,
      powerW: history.gpu_power?.[i] ?? null,
      pcieRxMbs: history.gpu_pcie_rx_mb?.[i] ?? null,
      cpuLoad: history.cpu?.[i] ?? null,
      ramUsedGb: toGb(history.ram_used?.[i]),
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

  const vramUsedGb = toGb(hw.gpu_mem_used) ?? fallback.hardware?.vramUsedGb ?? null;
  const rxDevice = devices.find(isRx7800Xt) ?? null;
  const rxReading = rxDevice ? (readings.find(r => r.id === rxDevice.id) ?? own.get(rxDevice.id)) : null;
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
      gpus: readings.length ? readings : fallback.hardware?.gpus,
      gpuLoad: hw.gpu_util ?? fallback.hardware?.gpuLoad ?? null,
      vramUsedGb,
      vramTotalGb: toGb(hw.gpu_mem_total) ?? fallback.hardware?.vramTotalGb,
      gpuTempC: hw.gpu_temp ?? fallback.hardware?.gpuTempC ?? null,
      powerW: hw.gpu_power ?? fallback.hardware?.powerW ?? null,
      powerLimitW: hw.gpu_power_limit ?? fallback.hardware?.powerLimitW ?? null,
      pcieRxMbs: hw.gpu_pcie_rx_mb ?? fallback.hardware?.pcieRxMbs ?? null,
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
