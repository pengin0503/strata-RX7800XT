/** Engine configuration: beginner goals, expert parameters, predictions, restart. */
import { CONTEXT_TOKENS, expertParams, footprint, variant } from './catalog.mjs';
import { cachedHardware, detect } from './hardware.mjs';
import { get as getStore, update } from './store.mjs';
import * as supervisor from './supervisor.mjs';
import { nowIso } from './util.mjs';

const UNSAFE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

const engineState = {
  running: false,
  startedAt: null,
  uptimeSec: 0,
  version: 'strata-engine 0.1.0',
  backend: process.platform === 'darwin' ? 'metal' : process.platform === 'linux' ? 'rocm' : 'vulkan',
  timer: null,
};

let hubRef = null;

function safeHubSend(event, payload) {
  try {
    hubRef?.send(event, payload);
  } catch { /* ignore subscriber errors */ }
}

function safeJsonCompare(a, b) {
  try {
    return JSON.stringify(a) !== JSON.stringify(b);
  } catch {
    return true;
  }
}

export function init(hub) {
  hubRef = hub;
  supervisor.init(hub);
  if (engineState.timer) clearInterval(engineState.timer);
  engineState.timer = setInterval(() => {
    if (!engineState.running || !engineState.startedAt) return;
    const startedMs = Date.parse(engineState.startedAt);
    engineState.uptimeSec = Number.isFinite(startedMs) ? Math.max(0, Math.round((Date.now() - startedMs) / 1000)) : 0;
  }, 1000);
  engineState.timer.unref?.();
}

export function markRunning(backend) {
  engineState.running = true;
  engineState.startedAt = nowIso();
  engineState.uptimeSec = 0;
  if (backend) engineState.backend = backend;
}

export function markStopped() {
  engineState.running = false;
  engineState.startedAt = null;
  engineState.uptimeSec = 0;
}

/** Merge stored overrides on top of the catalog defaults. */
export function params() {
  const overrides = getStore()?.expert ?? {};
  const catalog = expertParams(cachedHardware()?.cpu?.cores ?? null);
  const known = new Set(catalog.map(p => p.id));
  const mapped = new Set(['gpu.layers','ctx.length','ctx.kvMode','mem.mmap','mem.lock','perf.batch','perf.threads','perf.flashAttn','server.port','server.parallel']);
  return [...catalog.map((p) => ({
    ...p,
    applies: p.id.startsWith('sample.') ? 'Next request' : mapped.has(p.id) ? 'Next model load' : 'Preserved only · adapter does not apply this value',
    value: Object.hasOwn(overrides, p.id) ? overrides[p.id] : p.value,
  })), ...Object.entries(overrides).filter(([id]) => !known.has(id) && !UNSAFE_KEYS.has(id)).map(([id, value]) => ({
    id, value, recommended: value, group: 'Additional settings', label: id,
    effect: 'Preserved; no verified engine mapping in this build.', applies: 'Preserved only',
    type: typeof value === 'boolean' ? 'toggle' : typeof value === 'number' ? 'number' : 'text',
  }))];
}

function loadArgs(args) {
  if (!Array.isArray(args)) return [];
  const sampling = new Set(['--temp', '--top-p', '--top-k', '--repeat-penalty', '--seed']);
  const result = [];
  for (let i = 0; i < args.length; i++) {
    if (sampling.has(args[i])) { i++; continue; }
    result.push(args[i]);
  }
  return result;
}

export async function config() {
  const s = getStore() ?? {};
  const sup = supervisor.status() ?? {};
  const id = sup.modelId ?? s.loaded ?? s.current;
  const v = id ? variant(id) : null;
  const hw = await detect();
  const ctxLabel = String(s?.beginner?.contextLength ?? '32K').toUpperCase();
  const ctxTokens = CONTEXT_TOKENS[ctxLabel.toLowerCase()] ?? 32768;
  const rawPort = Number(s?.expert?.['server.port']);
  const safePort = Number.isInteger(rawPort) && rawPort >= 1 && rawPort <= 65535 ? rawPort : 8080;

  const { pathFor } = await import('./models.mjs');
  const previewArgs = v ? supervisor.buildArgs({
    modelPath: sup.running ? pathFor(v) : `<models>/${v.id}/${v.source?.file ?? ''}`,
    config: { beginner: s.beginner, expert: params(), serving: s.serving, layerCount: v.layerCount },
    hardware: hw, port: safePort,
  }) : [];

  const accel = hw?.accelerator;
  const multiGpuSummary = accel?.multiGpu
    ? {
        multiGpu: true,
        combinedVramGb: accel.combinedVramGb,
        backends: accel.backends,
        secondaryGpus: accel.secondaryGpus,
      }
    : {};

  return {
    extra: s.configExtra ?? {},
    variantId: v?.id ?? null,
    beginner: s.beginner,
    expert: params(),
    predicted: predict(s.beginner, hw, v),
    footprint: v ? footprint(v, ctxTokens) : null,
    dirty: Boolean(sup.running) && safeJsonCompare(loadArgs(previewArgs), loadArgs(sup.args)),
    appliedAt: sup.startedAt ?? undefined,
    engine: {
      running: Boolean(sup.running),
      status: sup.status,
      pid: sup.pid ?? undefined,
      uptimeSec: (() => { const t = sup.startedAt ? Date.parse(sup.startedAt) : NaN; return Number.isFinite(t) ? Math.max(0, Math.round((Date.now() - t) / 1000)) : 0; })(),
      version: sup.binary ? `llama.cpp · ${sup.binary.source}` : engineState.version,
      backend: accel?.backend ?? engineState.backend,
      ...multiGpuSummary,
      startedAt: sup.startedAt ?? undefined,
      port: sup.port,
      command: v ? [sup.binary?.path ?? 'llama-server', ...previewArgs].join(' ') : '',
      args: previewArgs,
      error: sup.error,
    },
  };
}

export function predict(beginner, hw, v, expert = getStore()?.expert ?? {}) {
  const b = beginner && typeof beginner === 'object' ? beginner : {};
  const exp = expert && typeof expert === 'object' ? expert : {};
  const notes = [];
  const ctx = CONTEXT_TOKENS[String(b.contextLength ?? '').toLowerCase()] ?? 32768;

  const speed = b.priority === 'speed' ? 'Larger prompt batches' : b.priority === 'quality' ? 'Lower randomness' : b.priority === 'coding' ? 'Focused sampling' : 'Balanced';
  let memory = 'Recommended';
  let restartNeeded = true;

  if (b.priority === 'speed' && ctx <= 16384) notes.push('Short context keeps the KV cache small.');
  if (b.priority === 'quality') notes.push('Lower temperature makes responses less varied; it does not guarantee accuracy.');
  if (b.priority === 'coding') notes.push('Lower temperature favors repeatable responses.');
  if (b.readImages) {
    memory = 'Higher — vision layer adds ~1.8 GB';
    notes.push('Vision needs the multimodal projector loaded alongside the model.');
    if (hw?.accelerator?.multiGpu && hw.accelerator.secondaryGpus?.some((g) => g.backend === 'cuda')) {
      notes.push('Secondary CUDA GPU VRAM is available for vision/sidecar offload without reducing primary GPU expert residency.');
    }
  }
  if (ctx >= 65536) {
    memory = 'Much higher — long context dominates memory';
    notes.push('Longer context allocates a larger KV cache. Actual usage varies by architecture and cache format.');
  }
  if (typeof b.gpuIdle === 'string' && b.gpuIdle !== 'never') {
    notes.push(`Freeing the GPU after ${b.gpuIdle.replace('m', ' minutes').replace('1h', 'an hour')} means the next prompt reloads the model.`);
  } else {
    notes.push('Keeping the model loaded avoids a model reload between requests. Prompt reading still takes time.');
  }
  if (v && hw) {
    const rawHeadroom = hw.accelerator?.unified ? (Number(hw.memory?.totalGb) || 0) * 0.72 : (Number(hw.accelerator?.usableVramGb) || 0);
    const headroom = Number.isFinite(rawHeadroom) && rawHeadroom > 0 ? rawHeadroom : 0;
    const rawFp = footprint(v, ctx);
    const weightsGb = Number.isFinite(rawFp?.weightsGb) ? rawFp.weightsGb : 0;
    const baseKvGb = Number.isFinite(rawFp?.kvGb) ? rawFp.kvGb : 0;
    const overheadGb = Number.isFinite(rawFp?.overheadGb) ? rawFp.overheadGb : 0;
    const kvFactor = ['FP16'].includes(exp['ctx.kvMode']) ? 2 : exp['ctx.kvMode'] === 'Q4_0' ? 0.5 : 1;
    const kvGb = baseKvGb * kvFactor;
    const totalGb = weightsGb + kvGb + overheadGb;
    if (headroom > 0 && Number.isFinite(totalGb)) {
      const verdict = totalGb <= headroom * 0.85 ? 'Comfortable' : totalGb <= headroom ? 'Tight' : 'Above estimated memory budget';
      /* Non-breaking spaces inside the measurement: in the narrow effect
         panel this wrapped after "of", leaving an orphaned "12 GB" on a line
         of its own. The break now falls before the figure, so the second line
         is the whole measurement rather than its tail. */
      const nb = '\u00a0';
      memory = `${verdict} · about${nb}${totalGb.toFixed(1)}${nb}GB${nb}of${nb}${headroom.toFixed(0)}${nb}GB`;
      notes.push(
        `${v.label} at ${(ctx / 1024).toFixed(0)}K: ${weightsGb.toFixed(1)} GB weights + ${kvGb.toFixed(2)} GB KV cache + ${overheadGb.toFixed(1)} GB runtime.`,
      );
      if (totalGb > headroom) notes.push('This estimate exceeds the selected memory budget. Use less context or a smaller variant.');
      else if (Number.isFinite(hw.accelerator?.safeHipCapGb) && totalGb > hw.accelerator.safeHipCapGb) {
        notes.push(`Exceeds the ${hw.accelerator.safeHipCapGb.toFixed(1)} GB safe HIP cap — consider shorter context or KV quantization.`);
      }
    }
  }
  const advertisedMax = Number.isFinite(Number(v?.contextMax)) && Number(v.contextMax) > 0 ? Number(v.contextMax) : 32768;
  if (ctx > advertisedMax) {
    notes.push(`Beyond the model's advertised context. Output reliability is not verified past ${(advertisedMax / 1024).toFixed(0)}K.`);
  }

  return { responseSpeed: speed, memory, restartNeeded, notes };
}

export async function patch(body) {
  if (!body || typeof body !== 'object' || Array.isArray(body)) return config();
  const s = getStore() ?? {};
  const next = { ...s };

  if (body.beginner && typeof body.beginner === 'object' && !Array.isArray(body.beginner)) {
    next.beginner = { ...s.beginner, ...body.beginner };
    if (typeof body.beginner.contextLength === 'string' && body.beginner.contextLength.trim()) {
      const ctxLen = body.beginner.contextLength.trim();
      next.expert = { ...(s.expert ?? {}), 'ctx.length': ctxLen === 'recommended' ? '128K' : ctxLen.toUpperCase() };
    }
  }
  if (Array.isArray(body.expert)) {
    const overrides = body.replaceExpert ? {} : { ...(next.expert ?? {}) };
    for (const item of body.expert) {
      if (!item || typeof item.id !== 'string' || !item.id || UNSAFE_KEYS.has(item.id)) continue;
      overrides[item.id] = item.value;
    }
    next.expert = overrides;
  }
  if (body.expertReset) next.expert = {};
  if (body.extra && typeof body.extra === 'object' && !Array.isArray(body.extra)) next.configExtra = body.extra;

  update(next);
  const cfg = await config();
  safeHubSend('engine', cfg);
  return cfg;
}

export async function reset() {
  update({
    beginner: { priority: 'balanced', contextLength: 'recommended', readImages: false, gpuIdle: 'never' },
    expert: {},
  });
  const cfg = await config();
  safeHubSend('engine', cfg);
  return cfg;
}

export async function restart() {
  if (process.env.STRATA_REAL_ENGINE !== '1') throw new Error('Restart is unavailable with the example engine. Save settings for the next load.');
  const s = getStore() ?? {};
  const id = supervisor.status()?.modelId ?? s.loaded;
  const v = id ? variant(id) : null;
  const hw = await detect();

  if (!v) {
    safeHubSend('log', { level: 'warn', message: 'No model loaded — nothing to restart', at: nowIso() });
    const cfg = await config();
    safeHubSend('engine', cfg);
    return cfg;
  }

  safeHubSend('log', { level: 'info', message: `Restarting engine with ${v.label}`, at: nowIso() });
  try {
    const { pathFor } = await import('./models.mjs');
    const rawPort = Number(s.expert?.['server.port']);
    const safePort = Number.isInteger(rawPort) && rawPort >= 1 && rawPort <= 65535 ? rawPort : 8080;
    await supervisor.restart({
      modelId: v.id,
      modelPath: pathFor(v),
      port: safePort,
      config: { beginner: s.beginner, expert: params(), serving: s.serving, layerCount: v.layerCount },
      hardware: hw,
    });
    markRunning(hw?.accelerator?.backend);
  } catch (err) {
    safeHubSend('log', { level: 'error', message: `Restart failed: ${err?.message ?? String(err)}`, at: nowIso() });
    markStopped();
  }

  const cfg = await config();
  safeHubSend('engine', cfg);
  return cfg;
}

/**
 * @param draft optional beginner config to predict *instead of* the saved one.
 *   Without it the screen can only show the consequence of settings that have
 *   already been applied, which makes an "impact" line a restatement of the
 *   status quo rather than a preview of the choice in front of you.
 */
export async function validate(draft = {}) {
  const d = draft && typeof draft === 'object' && !Array.isArray(draft) ? draft : {};
  const hw = await detect();
  const s = getStore() ?? {};
  const beginner = { ...s.beginner, ...(d.beginner && typeof d.beginner === 'object' && !Array.isArray(d.beginner) ? d.beginner : {}) };
  const v = variant(d.variantId ?? s.loaded ?? s.current);
  const issues = [];
  const values = Object.fromEntries(params().map(p => [p.id, p.value]));
  for (const p of Array.isArray(d.expert) ? d.expert : []) {
    if (p && typeof p.id === 'string' && !UNSAFE_KEYS.has(p.id)) values[p.id] = p.value;
  }
  const addError = (key, message) => issues.push({ level: 'error', key, message: `${key}: ${message}` });
  const enums = { priority: ['speed', 'balanced', 'quality', 'coding'], contextLength: Object.keys(CONTEXT_TOKENS), gpuIdle: ['never'] };
  for (const [key, options] of Object.entries(enums)) if (!options.includes(beginner[key])) addError(key, 'choose a supported value.');
  if (typeof beginner.readImages !== 'boolean' || beginner.readImages) addError('readImages', 'image input is not supported by this host.');
  const limits = {
    'sample.temp': [0, 2], 'sample.topP': [0, 1], 'sample.topK': [0, 10000], 'sample.repeat': [0.5, 3],
    'sample.seed': [-1, 2147483647], 'sample.maxTokens': [0, 1048576], 'perf.threads': [1, 1024], 'perf.batch': [1, 65536],
    'perf.draftDepth': [1, 64], 'mem.expertCache': [0, 10000], 'server.port': [1, 65535],
    'server.parallel': [1, 64], 'server.queue': [0, 10000], 'server.timeout': [1, 86400],
    'adv.rope': [0.01, 100], 'adv.ropeBase': [1, 1000000000],
  };
  const fractional = new Set(['sample.temp', 'sample.topP', 'sample.repeat', 'adv.rope']);
  const cpuCores = Number.isFinite(Number(hw?.cpu?.cores)) && Number(hw.cpu.cores) > 0 ? Number(hw.cpu.cores) : 1;
  for (const p of expertParams(cpuCores)) {
    const value = values[p.id];
    if (p.type === 'number') {
      const [min, max] = limits[p.id] ?? [-Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER];
      if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max || (!fractional.has(p.id) && !Number.isInteger(value))) addError(p.id, `enter ${fractional.has(p.id) ? 'a number' : 'a whole number'} from ${min} to ${max}.`);
    } else if (p.type === 'toggle' && typeof value !== 'boolean') addError(p.id, 'use true or false.');
    else if (p.type === 'select' && !p.options?.includes(value)) addError(p.id, 'choose a supported value.');
    else if (p.type === 'text' && typeof value !== 'string') addError(p.id, 'enter text.');
  }
  if (!CONTEXT_TOKENS[String(values['ctx.length']).toLowerCase()] || String(values['ctx.length']).toLowerCase() === 'recommended') addError('ctx.length', 'enter a whole context size from 1K to 1024K.');
  const kv = values['ctx.kvMode'];
  if (d.beginner && Array.isArray(d.expert) && d.expert.some(p => p?.id === 'ctx.length')) {
    const effective = beginner.contextLength === 'recommended' ? '128K' : String(beginner.contextLength).toUpperCase();
    if (values['ctx.length'] !== effective) addError('ctx.length', 'match beginner.contextLength (Recommended means 128K).');
  }
  const ctxLabel = beginner.contextLength;
  const ctx = CONTEXT_TOKENS[String(ctxLabel).toLowerCase()] ?? 32768;
  const memTotalGb = Number.isFinite(Number(hw?.memory?.totalGb)) ? Number(hw.memory.totalGb) : 0;
  const rawHeadroom = hw?.accelerator?.unified ? memTotalGb * 0.72 : (Number(hw?.accelerator?.usableVramGb) || 0);
  const headroom = Number.isFinite(rawHeadroom) && rawHeadroom > 0 ? rawHeadroom : 0;

  if (v && Number.isFinite(v.contextMax) && ctx > v.contextMax) {
    issues.push({ level: 'warn', message: `${ctx / 1024}K exceeds ${v.label}'s trained context — quality beyond that limit is not verified.` });
  }
  if (v && headroom) {
    const fp = footprint(v, ctx); const factor = kv === 'FP16' ? 2 : kv === 'Q4_0' ? 0.5 : 1;
    const estimate = (Number(fp?.weightsGb) || 0) + (Number(fp?.kvGb) || 0) * factor + (Number(fp?.overheadGb) || 0);
    if (Number.isFinite(estimate) && memTotalGb > 0 && estimate > memTotalGb) issues.push({ level: 'warn', message: `Estimated working memory (${estimate.toFixed(1)} GB) exceeds physical memory. Choose a smaller model or shorter context.` });
  }
  if (v && headroom && Number.isFinite(v.diskGb) && v.diskGb > headroom) {
    issues.push({ level: 'warn', message: `${v.label} needs ${v.diskGb} GB; about ${headroom.toFixed(0)} GB is fast memory. Actual fit and offload behavior depend on the adapter.` });
  }
  const threads = Number(values['perf.threads'] ?? 0);
  if (Number.isFinite(threads) && threads > cpuCores) {
    issues.push({ level: 'warn', message: `CPU threads (${threads}) exceed physical cores (${cpuCores}).` });
  }
  const parallel = Number(values['server.parallel'] ?? 1);
  if (Number.isFinite(parallel) && parallel > 1) {
    issues.push({ level: 'warn', message: 'Parallel requests multiply KV cache memory — keep it at 1 on unified memory.' });
  }
  // The prediction for the config being asked about, not the one in force.
  return {
    ok: issues.every((i) => i.level !== 'error'),
    issues,
    predicted: predict(beginner, hw, v, values),
  };
}

export async function exportConfig() {
  const s = getStore() ?? {};
  return {
    ...(s.configExtra ?? {}),
    schema: 'strata.engine/1',
    exportedAt: nowIso(),
    model: s.loaded ?? s.current,
    beginner: s.beginner,
    expert: Object.fromEntries(params().map((p) => [p.id, p.value])),
  };
}

export function engineInfo() {
  return { ...engineState, timer: undefined };
}
