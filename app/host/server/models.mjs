/**
 * Model library.
 *
 * With the real engine on, the app downloads models from the Models screen of the native engine, not from this list (see install). Loading
 * starts a real engine process through the supervisor — no model files, no process, no load.
 */
import { existsSync, rmSync, statSync } from 'node:fs';
import { join, resolve, sep } from 'node:path';

import { CONTEXT_TOKENS, VARIANTS, downloadUrl, footprint, localModels, refreshLocalCatalog, variant } from './catalog.mjs';
import { MODELS_DIR, diskFreeGb, get as getStore, update } from './store.mjs';
import * as supervisor from './supervisor.mjs';
import { nowIso, round, uid } from './util.mjs';
import { locateModelFile } from './model-files.mjs';
import {createFileReadinessProbe} from './local-models.mjs';

/** Set STRATA_REAL_ENGINE=1 to use the real path (Hugging Face download + supervised llama.cpp engine). */
export const REAL = process.env.STRATA_REAL_ENGINE === '1';

const GIB = 1024 ** 3;

/** In-memory runtime state that never needs persisting. */
const runtime = new Map(); // id -> { state, progress, error }
const downloads = new Map(); // id -> AbortController

let hubRef = null;

function localDiskGb(v) {
  const files = Array.isArray(v.local?.files) ? v.local.files : [];
  let bytes = 0;
  for (let i = 0; i < files.length; i++) {
    const b = files[i]?.bytes;
    if (Number.isFinite(b) && b > 0) bytes += b;
  }
  return bytes / GIB;
}

// Multiple selected variants may share split GGUF metadata/weight shards via
// symlinks or hard links. Keep the per-model logical size, but count the
// backing file only once in library disk usage.
export function uniqueLocalUsageGb(v, seen) {
 let bytes=0;
 for(const f of v.local?.files??[]){
  const identity=typeof f.identity==='string'?f.identity.match(/^([0-9]+:[0-9]+):/):null;
  const key=identity?'inode:'+identity[1]:'path:'+f.path;
  if(seen.has(key))continue;
  seen.add(key);
  if(Number.isFinite(f.bytes)&&f.bytes>0)bytes+=f.bytes;
 }
 return bytes/GIB;
}

function statSizeGb(filePath, fallbackGb) {
  if (!filePath) return fallbackGb;
  try {
    return statSync(filePath).size / GIB;
  } catch {
    return fallbackGb;
  }
}

/** Single-pass disk presence + usage check for a known variant and store snapshot. */
function variantDiskInfo(v, store, probe=null) {
  if (!v) return { onDisk: false, usageGb: 0 };
  if (v.local) {
    const ready = localModels.ready(v,probe);
    return { onDisk: ready, usageGb: ready ? localDiskGb(v) : 0 };
  }
  const simFallback = REAL ? 0 : (Number.isFinite(v.diskGb) ? v.diskGb : 0);
  if (!REAL && store?.installed?.[v.id]?.simulated) {
    const located = v.id && v.source?.file ? locateModelFile(MODELS_DIR, v) : null;
    return { onDisk: true, usageGb: statSizeGb(located, simFallback) };
  }
  if (!v.id || !v.source?.file) return { onDisk: false, usageGb: 0 };
  const located = locateModelFile(MODELS_DIR, v);
  if (!located) return { onDisk: false, usageGb: 0 };
  return { onDisk: true, usageGb: statSizeGb(located, simFallback) };
}

export function pathFor(v) {
  if (!v || typeof v !== 'object') return null;
  if (v.local) return v.local.path;
  if (!v.id || !v.source?.file) return null;
  return locateModelFile(MODELS_DIR, v) ?? join(MODELS_DIR, v.id, v.source.file);
}

export function isOnDisk(id) {
  const v = variant(id);
  if (!v) return false;
  if (v.local) return localModels.ready(v);
  if (!REAL && getStore().installed?.[id]?.simulated) return true;
  if (!v.id || !v.source?.file) return false;
  return !!locateModelFile(MODELS_DIR, v);
}

export function diskUsage(id) {
  const v = variant(id);
  if (!v) return 0;
  if (v.local) return localDiskGb(v);
  const fallback = REAL ? 0 : (Number.isFinite(v.diskGb) ? v.diskGb : 0);
  return statSizeGb(pathFor(v), fallback);
}

export function init(hub) {
  hubRef = hub;
  for (const ac of downloads.values()) { try { ac.abort(); } catch { /* ignore */ } }
  downloads.clear();
  supervisor.init(hub);
  const variantIds = new Set();
  for (const v of VARIANTS) variantIds.add(v.id);
  if (!REAL) {
    const previous = getStore();
    const oldSet = new Set();
    for (const id of Object.keys(previous.installed ?? {})) {
      if (!id.startsWith('local-') && !variantIds.has(id)) oldSet.add(id);
    }
    if (oldSet.size) {
      const balanced = (VARIANTS.find(v => v.quant === 'Q4_K_M') ?? VARIANTS[0])?.id;
      if (balanced) {
        update({
          installed: { ...(previous.installed ?? {}), [balanced]: { installedAt: nowIso(), simulated: true } },
          ...(oldSet.has(previous.loaded) ? { loaded: balanced } : {}),
          ...(oldSet.has(previous.current) ? { current: balanced } : {}),
        });
      }
    }
  }

  const s = getStore();
  const diskSet = new Set();
  const onDisk = [];
  const probe=createFileReadinessProbe();
  runtime.clear();
  for (const v of VARIANTS) {
    const present = v.local
      ? localModels.ready(v,probe)
      : (!REAL && !!s.installed?.[v.id]?.simulated) || !!(v.id && v.source?.file && locateModelFile(MODELS_DIR, v));
    if (present) { diskSet.add(v.id); onDisk.push(v); }
    runtime.set(v.id, { state: present ? 'installed' : 'available' });
  }

  // Trust the filesystem over the JSON state file.
  const installed = { ...(s.installed ?? {}) };
  for (const id of Object.keys(installed)) if (!variantIds.has(id)) delete installed[id];
  const now = nowIso();
  for (const v of VARIANTS) {
    if (diskSet.has(v.id) && !installed[v.id]) installed[v.id] = { installedAt: now };
    else if (!diskSet.has(v.id) && installed[v.id]) delete installed[v.id];
  }
  const patch = { installed };
  if (s.loaded && !diskSet.has(s.loaded)) patch.loaded = null;
  if (s.current && !diskSet.has(s.current)) patch.current = null;
  if (!REAL && !patch.current && !s.current && onDisk.length) {
    patch.current = (onDisk.find((v) => v.tier === 'starter') ?? onDisk[0]).id;
  }
  update(patch);
}

export function library() {
  refreshLocalCatalog();
  const probe=createFileReadinessProbe(), localInodes=new Set();
  const s = getStore();
  const engine = supervisor.status();
  let activeDownloads = 0;
  for (const r of runtime.values()) if (r.state === 'downloading') activeDownloads++;
  let usedGb = 0;

  const variants = VARIANTS.map((v) => {
    const entry = runtime.get(v.id) ?? { state: 'available' };
    const { onDisk, usageGb } = variantDiskInfo(v,s,probe);
    if(v.local&&onDisk)usedGb+=uniqueLocalUsageGb(v,localInodes);
    else usedGb+=usageGb;
    const loading = REAL ? engine.status === 'starting' && engine.modelId === v.id : entry.state === 'loading';
    const isLoaded = REAL ? engine.running && engine.modelId === v.id : s.loaded === v.id;
    const state = loading ? 'loading' : entry.state === 'error' ? 'error' : onDisk ? (isLoaded ? 'loaded' : 'installed') : v.local ? 'error' : entry.state;
    const fam = String(v.family ?? '');
    const isCoder = fam.includes('Coder');
    return {
      ...v,
      catalog: {
        family: fam.startsWith('Qwen3-Coder') ? 'Qwen Coder' : 'Qwen',
        version: fam,
        purpose: isCoder ? 'Coding-focused instruction model' : 'General text and conversation',
        capabilities: isCoder ? ['Text', 'Code'] : ['Text'],
        agentApproved: false,
        balancedRank: v.role === 'best-fit' ? 1 : v.tier === 'starter' ? 10 : 5,
        review: 'Capability review pending',
      },
      diskGb: onDisk ? round(usageGb, 2) : v.diskGb,
      state,
      progress: entry.progress,
      error: v.local && !onDisk ? 'The local file is missing or has changed. Use a local model again to reconnect it.' : entry.error,
      installedAt: v.local ? (onDisk ? v.importedAt : undefined) : s.installed?.[v.id]?.installedAt,
      downloadUrl: downloadUrl(v),
    };
  });

  const rawFree = diskFreeGb(MODELS_DIR);
  const freeGb = Number.isFinite(rawFree) ? round(rawFree, 0) : 0;
  const roundedUsed = round(usedGb, 2);

  return {
    mode: REAL ? 'real' : 'simulated',
    current: s.current,
    loaded: REAL ? (engine.running ? engine.modelId : null) : s.loaded,
    variants,
    downloads: { active: activeDownloads, queued: 0, totalGbToday: roundedUsed },
    disk: { modelsDir: MODELS_DIR, usedGb: roundedUsed, freeGb },
    engine: { status: engine.status, binary: engine.binary, port: engine.port, modelId: engine.modelId },
  };
}

function emit() {
  if (hubRef) hubRef.send('models', library());
}

function emitAndReturn() {
  const snap = library();
  if (hubRef) hubRef.send('models', snap);
  return snap;
}

/* ---------------------------------------------------------------- download --- */

export const LIST_DOWNLOAD_REFUSED = "The app downloads models from the Models screen of the native engine, not from this list.";

export async function install(id) {
  const v = variant(id);
  if (!v) throw new Error(`Unknown model ${id}`);
  if (v.local) throw new Error('Local models are not downloaded. Choose their GGUF file again to reconnect them.');
  if (isOnDisk(id)) {
    const s = getStore();
    update({ installed: { ...(s.installed ?? {}), [id]: s.installed?.[id] ?? { installedAt: nowIso() } }, current: s.current ?? id });
    return emitAndReturn();
  }
  if (downloads.has(id)) return library();

  if (!REAL) return simulateInstall(v);
  throw Object.assign(new Error(LIST_DOWNLOAD_REFUSED), { status: 409 });
}

export function cancel(id) {
  const download = downloads.get(id);
  download?.abort();
  if (download) return library();
  runtime.set(id, { state: 'available' });
  return emitAndReturn();
}

export function remove(id) {
  const v = variant(id);
  if (!v) return library();
  const s = getStore();
  const engine = supervisor.status();
  const isLoaded = REAL ? engine.running && engine.modelId === id : s.loaded === id;
  const isLoading = REAL ? engine.status === 'starting' && engine.modelId === id : runtime.get(id)?.state === 'loading';
  if (isLoaded || isLoading) throw new Error('Unload this model before deleting its files.');
  if (v.local) {
    localModels.remove(id); refreshLocalCatalog(); runtime.delete(id);
    const installed = { ...s.installed }; delete installed[id];
    update({ installed, current: s.current === id ? null : s.current });
    return emitAndReturn();
  }
  downloads.get(id)?.abort();
  try {
    const file = pathFor(v);
    const modelsRoot = resolve(MODELS_DIR);
    // Existing folders may contain unrelated weights. Delete only this variant's file inside MODELS_DIR.
    if (typeof file === 'string' && file && !file.includes('\0') && resolve(file).startsWith(modelsRoot + sep) && existsSync(file)) {
      rmSync(file, { force: true });
    }
  } catch (err) {
    hubRef?.send('log', { level: 'warn', message: `Could not delete ${v.family} ${v.quant}: ${err.message}`, at: nowIso() });
    throw new Error(`Could not delete model files: ${err.message}`);
  }
  const installed = { ...(s.installed ?? {}) };
  delete installed[id];
  update({
    installed,
    loaded: s.loaded === id ? null : s.loaded,
    current: s.current === id ? null : s.current,
  });
  runtime.set(id, { state: 'available' });
  return emitAndReturn();
}

/* -------------------------------------------------------------------- load --- */

export async function load(id, hooks = {}) {
  const safeHooks = hooks && typeof hooks === 'object' ? hooks : {};
  const v = variant(id);
  if (!v) throw new Error(`Unknown model ${id}`);
  if (!isOnDisk(id)) throw new Error(`${v.label} is not downloaded yet`);

  const s = getStore();
  const rawPort = Number(s.expert?.['server.port'] ?? 8080);
  const port = Number.isInteger(rawPort) && rawPort >= 1 && rawPort <= 65535 ? rawPort : 8080;
  const hardware = safeHooks.hardware;
  const config = safeHooks.config;

  if (!REAL) return simulateLoad(v, safeHooks);

  runtime.set(id, { state: 'loading', progress: { pct: 10, mbps: 0, etaSec: 0, stage: 'Starting engine' } });
  emit();
  await safeHooks.onPhase?.('loading', id);

  try {
    await supervisor.restart({
      modelId: id,
      modelPath: pathFor(v),
      port,
      config: { ...config, layerCount: v.layerCount },
      hardware,
    });
  } catch (err) {
    runtime.set(id, { state: 'error', error: err.message });
    update({ loaded: null });
    emit();
    throw err;
  }

  update({ loaded: id, current: id });
  runtime.set(id, { state: 'loaded' });
  const snap = emitAndReturn();
  await safeHooks.onPhase?.('ready', id);
  return snap;
}

export async function unload(hooks = {}) {
  const safeHooks = hooks && typeof hooks === 'object' ? hooks : {};
  if (REAL) await supervisor.stop();
  update({ loaded: null });
  const s = getStore();
  for (const [id, entry] of runtime.entries()) {
    if (entry.state === 'loading' || entry.state === 'loaded') {
      runtime.set(id, { state: isOnDisk(id) ? 'installed' : 'available' });
    }
  }
  if (s.current && runtime.has(s.current)) runtime.set(s.current, { state: 'installed' });
  const snap = emitAndReturn();
  await safeHooks.onPhase?.('idle', null);
  return snap;
}

/* ------------------------------------------------------- simulated (design) --- */

function simulateInstall(v) {
  const totalSec = 10;
  const startedAt = Date.now();
  const ac = new AbortController();
  downloads.set(v.id, ac);
  runtime.set(v.id, {
    state: 'downloading',
    progress: { pct: 0, mbps: 140, etaSec: totalSec, stage: `Fetching ${v.source?.file ?? v.id}` },
  });
  const initialSnap = emitAndReturn();

  const finish = () => {
    clearInterval(tick);
    if (downloads.get(v.id) === ac) downloads.delete(v.id);
  };

  const tick = setInterval(() => {
    const elapsed = (Date.now() - startedAt) / 1000;
    const pct = Math.min(100, (elapsed / totalSec) * 100);
    const entry = runtime.get(v.id);
    if (ac.signal.aborted || !entry || entry.state !== 'downloading') {
      finish();
      return;
    }
    runtime.set(v.id, {
      state: 'downloading',
      progress: {
        pct,
        mbps: 120 + Math.sin(elapsed * 2.2) * 28,
        etaSec: Math.max(0, totalSec - elapsed),
        stage: pct < 55 ? `Fetching ${v.source?.file ?? v.id}` : pct < 88 ? 'Verifying shard hashes' : 'Finalising files',
      },
    });
    emit();

    if (pct >= 100) {
      finish();
      const s = getStore();
      update({
        installed: { ...(s.installed ?? {}), [v.id]: { installedAt: nowIso(), simulated: true } },
        current: s.current ?? v.id,
      });
      runtime.set(v.id, { state: 'installed' });
      hubRef?.send('log', { level: 'info', message: `${v.label} ready (simulated)`, at: nowIso() });
      emit();
    }
  }, 280);
  tick.unref?.();
  ac.signal.addEventListener('abort', () => {
    finish();
    runtime.set(v.id, { state: 'available' });
    emit();
  }, { once: true });

  hubRef?.send('log', { level: 'info', message: `Downloading ${v.label} (simulated)`, at: nowIso() });
  return initialSnap;
}

async function simulateLoad(v, hooks) {
  runtime.set(v.id, { state: 'loading', progress: { pct: 12, mbps: 0, etaSec: 3, stage: 'Mapping weights into memory' } });
  emit();
  await hooks?.onPhase?.('loading', v.id);

  for (const pct of [38, 64, 86, 100]) {
    await new Promise((r) => { const t = setTimeout(r, 420); t.unref?.(); });
    if (runtime.get(v.id)?.state !== 'loading') return library();
    runtime.set(v.id, {
      state: 'loading',
      progress: { pct, mbps: 0, etaSec: Math.max(0, (100 - pct) / 30), stage: pct < 70 ? 'Mapping weights into memory' : 'Warming expert cache' },
    });
    emit();
  }

  update({ loaded: v.id, current: v.id });
  runtime.set(v.id, { state: 'loaded' });
  const snap = emitAndReturn();
  await hooks?.onPhase?.('ready', v.id);
  return snap;
}

export function loadedVariant() {
  const engine = supervisor.status();
  const id = REAL ? (engine.running ? engine.modelId : null) : getStore().loaded;
  return id ? variant(id) : null;
}

export function runtimeState(id) {
  return runtime.get(id)?.state ?? 'available';
}

export function directoryBusy() {
  if (downloads.size > 0 || supervisor.status().status === 'starting') return true;
  for (const r of runtime.values()) {
    if (r.state === 'loading' || r.state === 'downloading') return true;
  }
  return false;
}

export function newDownloadId() {
  return uid('dl');
}

export { footprint, CONTEXT_TOKENS };

export function localModelAdded() {
  refreshLocalCatalog();
  return emitAndReturn();
}
