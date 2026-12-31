/** Health polling, metrics/MCP fetching, benchmarking, start-wait ceilings, caches, job lifecycle, and instance lifecycle for native-control. */
import { randomBytes, randomUUID, createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync, mkdirSync, statSync, unlinkSync } from 'node:fs';
import os from 'node:os';
import { join, dirname, basename } from 'node:path';
import { missingNames } from './missing-files.mjs';
import { isHy4, hy4VisionShard } from './hy4.mjs';
import { isInkling, inklingVisionShard } from './inkling.mjs';
import { NATIVE_FIELDS, APP_OWNED_FIELDS } from './native-settings.mjs';
import { sleep, stopProcessGracefully, linuxRocmEnv } from './native-control-spawn.mjs';
import { controlEnvironment } from './control-runtime.mjs';
import { venvPython } from './python-resolver.mjs';
import { withTuneConfig } from './native-autotune.mjs';

const START_WAIT_CEILING = 600;
const DISK_SPACE_TTL_MS = 30000;
const MAX_METRICS_REQUESTS = 200;
const HOST_CPU_CORES = os.cpus()?.length || 1;
const RUNTIME_CEILING_REF_RE = /runtime\.MAX_START_WAIT|start_wait_max/;
const LITERAL_600_RE = /\b600\b/;
const MAX_START_WAIT_RE = /^MAX_START_WAIT\s*=\s*(\d+)/m;
const COMPONENT_ISSUE_RE = /^COMPONENT_(MISSING|INVALID)$/;
const NVIDIA_RE = /nvidia/i;
const BUSY_REQUEST_STATES = new Set(['queued', 'generating']);
const TERMINAL_INSTANCE_STATES = new Set(['failed', 'stopped', 'stale']);
const APP_OWNED_FIELDS_SET = new Set(APP_OWNED_FIELDS);
const DISK_INVALIDATING_KINDS = new Set([
  'install', 'remove', 'models-move', 'pictures', 'update-engine',
  'update-strata', 'rollback', 'install-engine-file',
]);
const CANCELLABLE_PROCESS_KINDS = new Set(['tune', 'calibrate', 'autotune', 'recheck']);
const SUPPORTED_OPERATIONS = new Set([
  'install', 'load', 'pictures', 'benchmark', 'tune', 'autotune', 'recheck',
  'calibrate', 'update-engine', 'update-strata', 'rollback', 'install-engine-file',
  'remove', 'restart-models',
]);

function hasRunningJob(jobs) {
  for (const j of jobs.values()) {
    if (j.state === 'running') return true;
  }
  return false;
}

function hasReadyInstance(instances) {
  for (const inst of instances.values()) {
    if (inst.status === 'ready') return true;
  }
  return false;
}

function sameGpuPlacement(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function sleepAbortable(ms, signal) {
  if (!signal) return sleep(ms);
  if (signal.aborted) return Promise.resolve();
  return new Promise(resolve => {
    const onAbort = () => {
      clearTimeout(t);
      resolve();
    };
    const t = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    t.unref?.();
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export const busy = requests => {
  if (!Array.isArray(requests) || !requests.length) return false;
  for (let i = 0; i < requests.length; i++) {
    const r = requests[i];
    if (r && BUSY_REQUEST_STATES.has(r.state)) return true;
  }
  return false;
};

function hasBusyRequestForInstance(reqList, instanceId) {
  if (!Array.isArray(reqList) || !reqList.length) return false;
  for (let i = 0; i < reqList.length; i++) {
    const r = reqList[i];
    if (r && r.instanceId === instanceId && BUSY_REQUEST_STATES.has(r.state)) return true;
  }
  return false;
}

function hasAnyBusyInstanceRequest(reqList, instances) {
  if (!Array.isArray(reqList) || !reqList.length || instances.size === 0) return false;
  if (instances.size === 1) {
    const onlyId = instances.keys().next().value;
    return hasBusyRequestForInstance(reqList, onlyId);
  }
  for (let i = 0; i < reqList.length; i++) {
    const r = reqList[i];
    if (r && BUSY_REQUEST_STATES.has(r.state) && instances.has(r.instanceId)) return true;
  }
  return false;
}

const PRIVATE_INSTANCE_KEYS = new Set([
  'key', 'configPath', 'fingerprint', 'mcpServers', 'loadArgs',
  'lastFullRequestsTotal', 'lastMcp', 'pollTicks',
]);

function clonePublicInstance(inst) {
  const out=Object.fromEntries(Object.entries(inst).filter(([k])=>!PRIVATE_INSTANCE_KEYS.has(k)));
  // Native structured clone owns nested metrics/settings and preserves
  // unusually deep JSON fields instead of returning shared references.
  return structuredClone(out);
}

/** Node 18-compatible combined timeout + optional parent AbortSignal without timer or listener leaks. */
function createFetchSignal(timeoutMs, parentSignal = null) {
  const controller = new AbortController();
  const ms = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 5000;
  let timer = null;
  const onParentAbort = () => controller.abort(parentSignal?.reason ?? new Error('Aborted'));
  if (parentSignal) {
    if (parentSignal.aborted) {
      onParentAbort();
      return { signal: controller.signal, cleanup() {} };
    }
    parentSignal.addEventListener('abort', onParentAbort, { once: true });
  }
  timer = setTimeout(() => {
    const err = new Error(`Request timed out after ${ms}ms`);
    err.name = 'TimeoutError';
    controller.abort(err);
  }, ms);
  timer.unref?.();
  return {
    signal: controller.signal,
    cleanup() {
      if (timer) { clearTimeout(timer); timer = null; }
      if (parentSignal) parentSignal.removeEventListener('abort', onParentAbort);
    },
  };
}

export function exitCodeText(code) {
  const n = Number(code);
  if (!Number.isFinite(n) || n === 0) return '';
  const u = n < 0 ? n + 2 ** 32 : n;
  return u >= 0x80000000 ? `exit code 0x${u.toString(16).toUpperCase().padStart(8, '0')}` : `exit code ${u}`;
}

export function humanStartError(error) {
  const text = String(error?.message ?? error);
  const tail = error?.output?.log_tail;
  const code = exitCodeText(error?.output?.engine_exit_code);
  const head = code && !text.includes(code) ? `${text} (${code})` : text;
  return tail && !head.includes(tail) ? `${head}: ${tail}` : head;
}

export function followsRuntimeCeiling(text, marker) {
  const str = String(text);
  const idx = str.indexOf(marker);
  if (idx < 0) return false;
  const lineStart = str.lastIndexOf('\n', idx) + 1;
  let lineEnd = str.indexOf('\n', idx);
  if (lineEnd < 0) lineEnd = str.length;
  if (lineEnd > lineStart && str.charCodeAt(lineEnd - 1) === 13) lineEnd--;
  const line = str.slice(lineStart, lineEnd);
  return RUNTIME_CEILING_REF_RE.test(line) && !LITERAL_600_RE.test(line);
}

const sourceIdentity=path=>{
 const s=statSync(path,{bigint:true});
 if(!s.isFile())throw new Error('Source is not a regular file');
 return [s.dev,s.ino,s.size,s.mtimeNs,s.ctimeNs].join(':');
};

export function createStartWaitHelper(control, getSnapshot) {
  let ceilingCache = { dir: '', time: 0, value: START_WAIT_CEILING, f0: '', f1: '', f2: '' };

  function startWaitCeiling() {
    const dir = control?.control?.dir ?? '';
    if (!dir) return START_WAIT_CEILING;
    let f0, f1, f2;
    if (ceilingCache.dir === dir && ceilingCache.f0) {
      f0 = ceilingCache.f0; f1 = ceilingCache.f1; f2 = ceilingCache.f2;
    } else {
      const base = join(dir, 'strata_control');
      f0 = join(base, 'management.py');
      f1 = join(base, 'journal.py');
      f2 = join(base, 'runtime.py');
    }
    let time;
    try{time=[f0,f1,f2].map(sourceIdentity).join('|');}catch{return START_WAIT_CEILING;}
    if(ceilingCache.dir===dir&&ceilingCache.time===time)return ceilingCache.value;
    let value = START_WAIT_CEILING;
    try {
      const management = readFileSync(f0, 'utf8');
      const journal = readFileSync(f1, 'utf8');
      if (followsRuntimeCeiling(management, '"start wait"') && followsRuntimeCeiling(journal, '"wait_s": (')) {
        const declared = Number(readFileSync(f2, 'utf8').match(MAX_START_WAIT_RE)?.[1]);
        if (Number.isFinite(declared) && declared > value) value = declared;
      }
    } catch { value = START_WAIT_CEILING; }
    try{if([f0,f1,f2].map(sourceIdentity).join('|')!==time)return START_WAIT_CEILING;}catch{return START_WAIT_CEILING;}
    ceilingCache = { dir, time, value, f0, f1, f2 };
    return value;
  }

  function startWaitFor(config, entry, model) {
    const ceiling = startWaitCeiling();
    const ready = Number(config?.engine_ready_s) || 0;
    const known = Number(entry?.diskGb);
    const fromDisk = Number.isFinite(known) && known > 0 ? known : 0;
    let catalogGb = 0;
    if (!fromDisk) {
      for (const fam of getSnapshot().catalog?.families ?? []) {
        for (const sz of fam?.sizes ?? []) {
          if (sz?.id === model) { catalogGb = Number(sz.download_gb) || 0; break; }
        }
        if (catalogGb) break;
      }
    }
    const gb = fromDisk || catalogGb;
    const sized = gb > 40 ? Math.max(300, 600 + (gb - 40) * 8) : 300;
    return Math.trunc(Math.max(300, Math.min(ceiling, Math.max(ready, sized))));
  }

  return { startWaitCeiling, startWaitFor };
}

export function createDiskSpaceCache(statfsImpl) {
  const cache = new Map();
  function invalidateDiskSpace() { cache.clear(); }
  function remember(path, now, value) {
    cache.set(path, { at: now, value });
    if (cache.size > 16) cache.delete(cache.keys().next().value);
    return value;
  }
  function diskSpace(path) {
    if (!path) return null;
    const now = Date.now(), hit = cache.get(path);
    if (hit && now - hit.at < DISK_SPACE_TTL_MS) return hit.value;
    try {
      const s = statfsImpl(path);
      const blockSize = Number(s?.bsize);
      if (!Number.isFinite(blockSize) || blockSize <= 0) return null;
      // Some filesystems report availability but not total capacity (or vice versa).
      // Never turn a missing or negative count into a full drive with zero bytes free.
      const bytes = blocks => {
        const value = blocks == null ? NaN : Number(blocks) * blockSize;
        return Number.isFinite(value) && value >= 0 ? value : null;
      };
      const free = bytes(s?.bavail), total = bytes(s?.blocks);
      if (free === null && total === null) return null;
      return remember(path, now, { free, total });
    } catch { return null; }
  }
  return { diskSpace, invalidateDiskSpace };
}

export function createSourceMetaCache(getSourceDir) {
  let cache = { path: '', time: -1, fields: null, responses: false };
  let fallbackMeta = null;
  function computeFields(source) {
    return NATIVE_FIELDS.map(field => ({
      ...field,
      supported: APP_OWNED_FIELDS_SET.has(field.id) || field.id.startsWith('vision_') || field.id.startsWith('mcp_') || field.id === 'vram_reserve_mib' || field.id === 'prompt_cache_spread' || source.includes(field.id),
    }));
  }
  function sourceMeta() {
    try {
      const path = join(getSourceDir(), 'serve/server.py');
      const time = sourceIdentity(path);
      if (cache.path === path && cache.time === time && cache.fields) return cache;
      const text = readFileSync(path, 'utf8');
      if(sourceIdentity(path)!==time)throw new Error('Source changed while reading');
      cache = { path, time, fields: computeFields(text), responses: text.includes('/v1/responses') };
      return cache;
    } catch {
      return fallbackMeta ??= { path: '', time: -1, fields: computeFields(''), responses: false };
    }
  }
  function nativeFields() { return structuredClone(sourceMeta().fields); }
  function resetSourceCache() { cache = { path: '', time: -1, fields: null, responses: false }; }
  return { sourceMeta, nativeFields, resetSourceCache };
}

export function restoreSavedJobs(savedJobs, jobs, rootDir, thisAppVersion) {
  const currentVersion = thisAppVersion();
  const closedForAppUpdate = j => j.state === 'running' || (j.state === 'cancelled' && typeof j.appUpdateFrom === 'string');
  let maxAppProgramMs = null;
  const appProgramNewerThan = started => {
    try {
      const t = Date.parse(started);
      if (!Number.isFinite(t)) return false;
      if (maxAppProgramMs === null) {
        let maxMs = -Infinity;
        const dir = dirname(rootDir);
        const exe = join(dir, process.platform === 'win32' ? 'strata-desktop.exe' : 'strata-desktop');
        for (const f of [exe, join(dir, 'uninstall.exe')]) {
          try {
            const st = statSync(f);
            if (st.mtimeMs > maxMs) maxMs = st.mtimeMs;
            if (st.ctimeMs > maxMs) maxMs = st.ctimeMs;
          } catch {}
        }
        maxAppProgramMs = maxMs;
      }
      return maxAppProgramMs > t;
    } catch { return false; }
  };
  const settledByAppUpdate = j => closedForAppUpdate(j) && j.kind === 'update-strata' && (
    (typeof j.appUpdateFrom === 'string' && !!currentVersion && currentVersion !== j.appUpdateFrom) ||
    (typeof j.appUpdateFrom !== 'string' && appProgramNewerThan(j.startedAt))
  );
  const neverFinishedAppUpdate = j => closedForAppUpdate(j) && j.kind === 'update-strata' && typeof j.appUpdateFrom === 'string' && !!currentVersion && currentVersion === j.appUpdateFrom;
  for (const j of (Array.isArray(savedJobs) ? savedJobs : []).slice(-12)) {
    if (!j || typeof j !== 'object' || typeof j.id !== 'string' || !j.id) continue;
    jobs.set(j.id, {
      ...j,
      ...(settledByAppUpdate(j)
        ? { state: 'done', error: null, summary: `Strata is updated to ${currentVersion}.`, finishedAt: new Date().toISOString() }
        : neverFinishedAppUpdate(j)
          ? { state: 'error', error: `The update to ${j.appUpdateTo ?? 'the new version'} did not finish: the app closed for the installer, but the old version ${j.appUpdateFrom} started again. Try Update again, or download the installer from the Strata release page (https://github.com/Niko1221/Strata/releases/latest).`, summary: 'The app update did not finish', finishedAt: new Date().toISOString() }
          : j.state === 'running'
            ? { state: 'error', error: 'The host restarted before completion. Check diagnostics, then retry; completed files are kept.', summary: 'Interrupted operation' }
            : {}),
    });
  }
}

export function inspectInstalledEntry(entry, cfg, info, instances) {
  entry = entry && typeof entry === 'object' ? entry : {};
  cfg = cfg && typeof cfg === 'object' ? cfg : {};
  info = info && typeof info === 'object' ? info : {};
  let nativeFile = null, packVal, mtpVal, hasResident = false, hasMmap = false;
  if (Array.isArray(cfg.args)) {
    const argsList = cfg.args;
    for (let i = 0; i < argsList.length; i++) {
      const a = argsList[i];
      if (a === '--native' && nativeFile === null) nativeFile = argsList[i + 1];
      else if (a === '--pack' && packVal === undefined && typeof argsList[i + 1] === 'string') packVal = argsList[i + 1];
      else if (a === '--mtp' && mtpVal === undefined && typeof argsList[i + 1] === 'string') mtpVal = argsList[i + 1];
      else if (a === '--resident-experts') hasResident = true;
      else if (a === '--mmap-experts') hasMmap = true;
    }
  }
  const nativeParent = typeof nativeFile === 'string' ? dirname(nativeFile) : null;
  const nativeGrandParent = nativeParent ? dirname(nativeParent) : null;
  const isInModelsDir = nativeGrandParent ? basename(nativeGrandParent) === 'models' : false;
  const dataFolder = isInModelsDir ? dirname(nativeGrandParent) : info.data_folder;
  const holder = (path, childDir, name) => { if (!path || basename(dirname(path)).toLowerCase() !== childDir || (name && basename(path).toLowerCase() !== name)) return undefined; return dirname(dirname(path)); };
  const runDataFolder = holder(packVal, 'packs') ?? holder(mtpVal, 'mtp', 'rt');
  const ownGgufDir = typeof nativeFile === 'string' && !isInModelsDir && existsSync(nativeFile) ? nativeParent : undefined;
  const hy4Vis = !!hy4VisionShard(cfg) || !!inklingVisionShard(cfg);
  const visionReady = (!!cfg.vision || hy4Vis) && entry.picturesMissing !== true;
  let visionEnabled = cfg.ui_vision_enabled;
  if (visionEnabled === undefined) {
    for (const inst of instances.values()) {
      if (inst.model === entry.model && inst.status === 'ready') { visionEnabled = !!inst.vision; break; }
    }
  }
  return {
    ownGgufDir, runDataFolder, dataFolder,
    diskGb: entry.diskGb ?? entry.disk_gb ?? (entry.custom === true && Number.isFinite(entry.custom_bytes) ? entry.custom_bytes / 1024 ** 3 : undefined),
    sharedBytes: entry.sharedBytes ?? entry.shared_bytes,
    removableGb: entry.removableGb ?? entry.removable_gb,
    visionPrepared: visionReady,
    images: visionReady ? 'yes' : 'off',
    draftLayer: cfg.mtp !== false,
    gpu: cfg.gpu, gpuOrder: cfg.gpu_order, gpuNone: cfg.gpu_none === true,
    gpuRoles: cfg.gpu_roles && typeof cfg.gpu_roles === 'object' && !Array.isArray(cfg.gpu_roles) ? { ...cfg.gpu_roles } : undefined,
    visionChosen: cfg.ui_vision_chosen === true,
    visionEnabled,
    visionDevice: cfg.ui_vision_device,
    resourceProfile: cfg.ui_resource_profile,
    lowRamMode: hasResident ? 'resident' : hasMmap ? 'mmap' : 'auto',
  };
}

export function mapPackagedStatusModels(list, installer) {
  const disk = new Map();
  for (const m of installer.installed?.models ?? []) {
    disk.set(m.model, {
      diskGb: m.disk_gb, diskBytes: m.disk_bytes, sharedBytes: m.shared_bytes, removableGb: m.removable_gb,
      partsMissing: m.parts_missing ?? 0, missingFiles: m.missing_files,
    });
  }
  const onlyPictures = m => m.component_status === 'missing_or_invalid' && Array.isArray(m.missing) && m.missing.length > 0 && m.missing.every(p => p?.part === 'vision/mmproj') && Array.isArray(m.issue_codes) && m.issue_codes.length === m.missing.length && m.issue_codes.every(c => COMPONENT_ISSUE_RE.test(c));
  const out = [];
  for (const m of list.models ?? []) {
    if (m.component_status === 'invalid' || !m.source_config) continue;
    const diskEntry = disk.get(m.id);
    const isPresent = m.component_status === 'present';
    const picOnly = !isPresent && onlyPictures(m);
    out.push({
      ...(diskEntry ?? {}),
      model: m.id, config: basename(m.source_config), configPath: m.source_config, model_name: m.name,
      context: m.context_tokens ?? 0, backend: m.backend,
      ready: (isPresent || picOnly) && !diskEntry?.partsMissing,
      picturesMissing: picOnly,
      missing: missingNames(m.missing, diskEntry?.missingFiles),
      images: 'off', port: undefined, last_used: null,
      ...(m.component_status === 'retired' ? { retired: { line: m.retired_line, refusal: m.refusal } } : {}),
    });
  }
  return out;
}

export function buildHardwareSummary(installer) {
  const cores = HOST_CPU_CORES;
  return installer?.hardware
    ? { ...installer.hardware, cpu: { ...(installer.hardware.cpu ?? {}), cores: installer.hardware.cpu?.cores ?? cores }, gpus: installer.hardware.gpus ?? [] }
    : { cpu: { cores }, ram_gb: Number.isFinite(os.totalmem()) ? Math.round(os.totalmem() / 1024 ** 3) : 0, gpus: [] };
}

export function formatNativeState({
  snapshot, everRead, failedReads, readTries, preferences, modelsDirectory,
  diskSpace, sourceMeta, instances, defaultId, stoppedForUpdate, jobs,
  packaged, control, previousEngine, dflash2Capabilities, dataFolderOffline = false,
}) {
  const checking = !everRead && failedReads < readTries;
  const folder = preferences.downloadDirectory ?? (modelsDirectory ? modelsDirectory() : snapshot.installed?.data_folder);
  const space = folder ? diskSpace(folder) : null;
  const meta = sourceMeta();
  const publicInstances = [];
  for (const inst of instances.values()) publicInstances.push(clonePublicInstance(inst));
  const publicJobs = [];
  let doneCount=0;for(const j of jobs.values())if(j.state!=='running')doneCount++;
  let skipJobs=Math.max(0,doneCount-12);
  for (const j of jobs.values()) {
    if(j.state!=='running'&&skipJobs>0){skipJobs--;continue;}
    const { process: _p, abort: _a, engineAbort: _ea, rawResult: _rr, ...pubJob } = j;
    publicJobs.push(structuredClone(pubJob));
  }
  return {
    ...snapshot,
    checking,
    downloadDirectory: folder,
    downloadFreeBytes: space?.free ?? null,
    downloadTotalBytes: space?.total ?? null,
    dataFolderOffline: dataFolderOffline === true,
    fields: structuredClone(meta.fields),
    instances: publicInstances,
    defaultId,
    stoppedForUpdate: stoppedForUpdate ? { updated: stoppedForUpdate.updated, at: stoppedForUpdate.at, models: stoppedForUpdate.instances.map(i => ({ id: i.id, label: i.label })) } : null,
    jobs: publicJobs,
    capabilities: {
      responses: meta.responses,
      updates: !!snapshot.available,
      rollback: previousEngine(),
      componentUpdates: packaged && typeof control.update === 'function',
      calibration: packaged ? false : snapshot.hardware?.gpus?.some(g => NVIDIA_RE.test(g.name ?? '')) ?? false,
      ...dflash2Capabilities,
    },
  };
}

export function validateOperation(kind, args, { packaged, snapshot, componentKinds, engineRefusal }) {
  if (!SUPPORTED_OPERATIONS.has(kind)) throw new Error('Choose a supported native operation.');
  if (kind === 'restart-models' && !packaged) throw new Error('Choose a supported native operation.');
  const isComponentKind = componentKinds instanceof Set ? componentKinds.has(kind) : componentKinds.includes(kind);
  if (!snapshot.available && !(packaged && (isComponentKind || kind === 'restart-models'))) {
    throw new Error(snapshot.error ?? 'Connect the native Strata installation first.');
  }
  if (kind === 'install' || kind === 'load') {
    const refusal = engineRefusal(snapshot.catalog, args.model, snapshot.engineInfo);
    if (refusal) throw new Error(refusal);
  }
}

export async function waitForHealthReady({ fetcher, control, instance, key, job, adopted = false, startWait = 300, emit }) {
  const safeWait = Number.isFinite(Number(startWait)) && Number(startWait) > 0 ? Number(startWait) : 300;
  const deadline = Date.now() + Math.max(300, safeWait) * 1000;
  let lastAsked = 0;
  while (Date.now() < deadline && job.state === 'running') {
    if (instance.status === 'error') throw new Error(instance.error);
    if (adopted && instance.profile && Date.now() - lastAsked > 10000) {
      lastAsked = Date.now();
      const st = await control.status(instance.profile).catch(() => null);
      if (st && TERMINAL_INSTANCE_STATES.has(st.state)) {
        instance.status = 'error';
        instance.error = humanStartError({ message: st.error || 'server_exited', output: st });
        emit();
        throw new Error(instance.error);
      }
    }
    const parentSignal = job.engineAbort?.signal ?? job.abort?.signal ?? null;
    const req = createFetchSignal(2000, parentSignal);
    try {
      const response = await fetcher(`http://127.0.0.1:${instance.port}/health`, {
        headers: { authorization: `Bearer ${key}` },
        signal: req.signal,
      });
      if (job.state !== 'running') { response.body?.cancel?.().catch(() => {}); return 'cancelled'; }
      if (response.ok) { response.body?.cancel?.().catch(() => {}); return 'ready'; }
      response.body?.cancel?.().catch(() => {});
    } catch {}
    finally { req.cleanup(); }
    await sleepAbortable(1200, parentSignal);
  }
  return job.state !== 'running' ? 'cancelled' : 'timeout';
}

export function createJobLifecycle({
  packaged, control, jobs, instances, mcp, tool, emit, getState,
  invalidateDiskSpace, disconnect, resetLastRead, refresh, unload,
  setClosing, stopPoll, clearMcpIdle, jobStore,
}) {
  function begin(kind, run, metadata = {}, { wait = false } = {}) {
    if (hasRunningJob(jobs)) throw new Error('Finish or cancel the current engine operation first.');
    const job = { id: randomUUID(), kind, state: 'running', startedAt: new Date().toISOString(), summary: 'Starting…', result: null, error: null, ...metadata };
    for (const [id, old] of jobs) if (jobs.size >= 12 && old.state !== 'running') jobs.delete(id);
    jobs.set(job.id, job); emit();
    const completion = Promise.resolve().then(()=>run(job)).then(result => {
      if (job.state === 'running') Object.assign(job, { state: 'done', summary: result?.summary ?? 'Complete', result, finishedAt: new Date().toISOString() });
    }).catch(error => {
      const msg = error?.message ?? String(error);
      if (job.state === 'running') Object.assign(job, { state: 'error', error: msg, summary: msg, ...(error?.details ? { details: error.details } : {}), finishedAt: new Date().toISOString() });
    }).finally(() => {
      if (DISK_INVALIDATING_KINDS.has(job.kind)) invalidateDiskSpace();
      if (job.kind.startsWith('update') || job.kind === 'rollback') disconnect();
      resetLastRead(); emit(); void refresh(true).catch(() => {});
    });
    if (wait) return completion.then(() => job);
    return getState().jobs.find(j => j.id === job.id);
  }

  async function watchInstall(job, current) {
    job.summary = current.step ?? 'Resuming preparation status…';
    job.result = { install: current };
    while (job.state === 'running') {
      await sleep(1500);
      if (job.state !== 'running') return;
      const result = await tool('strata_install');
      job.summary = result.summary; job.result = result; emit();
      if (!result.install?.running) {
        if (result.install?.exit_code !== 0) throw new Error(result.install?.error ?? 'Preparation did not finish. Retry to reuse completed files.');
        return { summary: 'Model preparation complete. Load it from Models.' };
      }
    }
  }

  // X19: suppress duplicate cancel operations on the same job while a cancel is in flight.
  // The Stop button, a destination change, or an app quit can all request cancel at once; a
  // second call shares the pending promise instead of sending another strata_install cancel or
  // starting a second graceful process stop.
  const cancelling = new Map();
  function cancelOnce(job) {
    const inFlight = cancelling.get(job.id);
    if (inFlight) return inFlight;
    const pending = cancelRunning(job).finally(() => { cancelling.delete(job.id); });
    cancelling.set(job.id, pending);
    return pending;
  }

  async function cancelRunning(job) {
    job.engineAbort?.abort();
    if (job.kind === 'install') { await tool('strata_install', { cancel: true }); }
    else if (job.kind === 'models-move') {
      if (job.cancelFile) { try { writeFileSync(job.cancelFile, 'stop'); } catch {} }
      job.summary = 'Stopping…'; emit();
      return getState();
    } else if (job.abort) job.abort.abort();
    else if (job.process) {
      if (!CANCELLABLE_PROCESS_KINDS.has(job.kind)) throw new Error('File updates cannot be cancelled safely while files are being replaced.');
      job.state = 'cancelled';
      await stopProcessGracefully(job.process);
    }
    job.state = 'cancelled';
    job.summary = job.kind === 'install' ? 'Stopped. Completed downloads are kept.' : 'Stopped.';
    emit();
    return getState();
  }

  async function cancel(id) {
    const job = jobs.get(id);
    if (!job) throw new Error('This operation is no longer running.');
    if (job.state !== 'running' && !cancelling.has(job.id)) throw new Error('This operation is no longer running.');
    return cancelOnce(job);
  }

  async function close() {
    setClosing(true); stopPoll(); clearMcpIdle();
    for (const job of jobs.values()) { job.abort?.abort(); job.engineAbort?.abort(); }
    let installing = false;
    if (packaged) {
      if (mcp.getInstallStart()) installing = true;
      else {
        for (const j of jobs.values()) {
          if (j.kind === 'install' && j.state === 'running') { installing = true; break; }
        }
      }
    }
    if (installing) await mcp.stopInstallForQuit();
    const operations = [];
    for (const job of jobs.values()) {
      job.abort?.abort();
      if (job.process) operations.push(stopProcessGracefully(job.process));
      if (job.state === 'running' && !(job.kind === 'update-strata' && typeof job.appUpdateFrom === 'string')) job.state = 'cancelled';
    }
    await Promise.allSettled(operations);
    await Promise.all([...instances.keys()].map(id => unload(id, true).catch(() => {})));
    if (typeof control?.killChildren === 'function') await control.killChildren().catch(() => {});
    jobStore.close(); disconnect();
  }

  return { begin, watchInstall, cancel, close };
}

async function safeJsonResponse(response) {
  if (typeof response.text === 'function') {
    const raw = await response.text();
    if (!raw || !raw.trim()) return null;
    try { return JSON.parse(raw); } catch { return null; }
  }
  try { return await response.json(); } catch { return null; }
}

/** Lightweight latest-window reconciliation. Do not discard distinct
 * requests that share the engine's second-resolution timestamps. */
export function mergeMetricRequests(older,recent,{full=false,previousCount,currentCount}={}){
 const reset=Number.isSafeInteger(previousCount)&&Number.isSafeInteger(currentCount)&&currentCount<previousCount;
 if(!Array.isArray(recent))return full||reset?recent:older;
 if(full||reset||!Array.isArray(older)){
   return recent.length>MAX_METRICS_REQUESTS?recent.slice().sort((a,b)=>(Number(b?.time)||0)-(Number(a?.time)||0)).slice(0,MAX_METRICS_REQUESTS):recent.slice();
 }
 if(!recent.length)return older.slice(0,MAX_METRICS_REQUESTS);
 const seen=new Map(),key=r=>r?.id!==undefined&&r.id!==null?'id:'+String(r.id):'event:'+JSON.stringify(r);
 // IDs are unique when available. On an older server with no IDs, use a
 // multiset of exact rows rather than collapsing equal same-second events.
 for(const r of recent){const id=key(r);seen.set(id,(seen.get(id)??0)+1);}
 const merged=[...recent];
 for(const r of older){
   const id=key(r),n=seen.get(id)??0;
   if(n>0){seen.set(id,n-1);continue;}
   merged.push(r);
 }
 return merged.sort((a,b)=>(Number(b?.time)||0)-(Number(a?.time)||0)).slice(0,MAX_METRICS_REQUESTS);
}

export function createHealthController({
  directory, fetcher, control, requests,
  instances, processes, jobs,
  getDefaultId, setDefaultId, isClosing,
  emit, getState, onPower,
}) {
  let timer = null, polling = false;
  const pollEndpoints = new WeakMap(),pollControllers=new Map();

  function getPollEndpoints(instance) {
    let ep = pollEndpoints.get(instance);
    if (ep && ep.port === instance.port && ep.key === instance.key) return ep;
    const base = `http://127.0.0.1:${instance.port}`;
    ep = {
      port: instance.port,
      key: instance.key,
      metricsUrl: `${base}/metrics`,
      metricsAllUrl: `${base}/metrics?requests=all`,
      mcpUrl: `${base}/mcp`,
      headers: { authorization: `Bearer ${instance.key}` },
    };
    pollEndpoints.set(instance, ep);
    return ep;
  }

  const stillReady=(instance,ep)=>!isClosing()&&instances.get(instance.id)===instance&&instance.status==='ready'&&instance.port===ep.port&&instance.key===ep.key;
  async function reconcileLost(instance,ep) {
    if(instance.misses<3||!stillReady(instance,ep)||!instance.profile||typeof control?.status!=='function')return;
    let st=null;try{st=await control.status(instance.profile);}catch{return;}
    if(stillReady(instance,ep)&&TERMINAL_INSTANCE_STATES.has(st?.state)){
      instance.status='error';instance.error='Engine stopped. Open diagnostics or reload.';
    }
  }
  async function boundedPoll(url,headers,parent){
    const sig=createFetchSignal(1500,parent);
    try{
      const response=await fetcher(url,{headers,signal:sig.signal,redirect:'error'});
      if(!response.ok){await response.body?.cancel?.().catch(()=>{});throw new Error('Metrics unavailable');}
      const fresh=await safeJsonResponse(response);
      if(!fresh||typeof fresh!=='object'||Array.isArray(fresh))throw new Error('Metrics malformed');
      return fresh;
    }finally{sig.cleanup();}
  }
  async function pollOne(instance) {
    if(!instance||instance.status!=='ready')return;
    const ep=getPollEndpoints(instance),controller=new AbortController();
    pollControllers.set(instance,controller);
    const hadMetrics=!!instance.metrics,ticks=instance.pollTicks??0;
    const totalsCount=instance.metrics?.totals?.requests;
    // With no count receipt, periodically fetch the bounded history instead
    // of assuming the first partial response will stay complete forever.
    const full=!hadMetrics||totalsCount!==instance.lastFullRequestsTotal||(!Number.isSafeInteger(totalsCount)&&ticks%15===0);
    const wantMcp=!hadMetrics||instance.lastMcp===undefined||ticks%15===0;
    const mcp=wantMcp?boundedPoll(ep.mcpUrl,ep.headers,controller.signal).catch(()=>null):null;
    try{
      const fresh=await boundedPoll(full?ep.metricsAllUrl:ep.metricsUrl,ep.headers,controller.signal);
      if(!stillReady(instance,ep)||controller.signal.aborted)return;
      if(full)instance.lastFullRequestsTotal=fresh.totals?.requests;
      const older=instance.metrics?.requests,recent=fresh.requests;
      const merged=mergeMetricRequests(older,recent,{full,previousCount:totalsCount,currentCount:fresh.totals?.requests});
      instance.metrics=Array.isArray(merged)?{...fresh,requests:merged}:fresh;
      instance.pollTicks=ticks+1;
      instance.phase=instance.metrics.live?.state??'idle';
      instance.misses=0;onPower(instance,true);
      if(mcp){
        const tools=await mcp;
        if(!stillReady(instance,ep)||controller.signal.aborted)return;
        instance.lastMcp=tools;
      }
      if(instance.lastMcp)instance.metrics.mcp=instance.lastMcp;
    }catch{
      if(!stillReady(instance,ep)||controller.signal.aborted)return;
      instance.metrics=null;instance.pollTicks=0;onPower(instance,false);
      instance.phase='unavailable';instance.misses=(instance.misses??0)+1;
      await reconcileLost(instance,ep);
    }finally{
      controller.abort();
      if(pollControllers.get(instance)===controller)pollControllers.delete(instance);
    }
  }

  async function poll() {
    if (polling || isClosing()) return;
    polling = true;
    try {
      if (instances.size === 1) {
        await pollOne(instances.values().next().value);
      } else if (instances.size > 1) {
        const tasks = [];
        for (const instance of instances.values()) {
          if (instance.status === 'ready') tasks.push(pollOne(instance));
        }
        if (tasks.length === 1) await tasks[0];
        else if (tasks.length > 1) await Promise.all(tasks);
      }
      if (!hasReadyInstance(instances) && timer) {
        clearInterval(timer);
        timer = null;
      }
      emit();
    } catch (error) {
      console.warn('[strata host] Native polling failed; the next poll will retry:', error);
    } finally {
      polling = false;
    }
  }

  function ensurePoll() {
    if (!timer) {
      timer = setInterval(() => void poll().catch(() => {}), 2000);
      timer.unref?.();
    }
    void poll().catch(() => {});
  }

  function stopPoll() {
    if (timer) { clearInterval(timer); timer = null; }
    for(const controller of pollControllers.values())controller.abort();
  }

  function resolveInstance(id) {
    let i = instances.get(id);
    if (!i && instances.size === 1) {
      const only = instances.values().next().value;
      if (!id || only.apiModelId === id || only.aliases?.includes(id)) i = only;
    } else if (!i && instances.size > 1) {
      let byApiModelId, firstAlias, aliasCount = 0;
      for (const inst of instances.values()) {
        if (byApiModelId === undefined && inst.apiModelId === id) byApiModelId = inst;
        if (inst.aliases?.includes(id)) {
          if (aliasCount === 0) firstAlias = inst;
          aliasCount++;
        }
      }
      if (aliasCount > 1 && !byApiModelId) {
        throw new Error('This alias matches more than one instance. Choose its exact model ID.');
      }
      i = byApiModelId ?? firstAlias;
    }
    if (!i) throw new Error('Choose a loaded model ID.');
    if (i.status !== 'ready') throw new Error('This model is not ready.');
    return i;
  }

  async function benchmark(job, args) {
    const instance = resolveInstance(args.instanceId);
    job.instanceId = instance.id;
    if (hasBusyRequestForInstance(requests(), instance.id)) {
      throw new Error('Wait for this model to finish before benchmarking.');
    }
    const started = Date.now();
    job.abort = new AbortController();
    const bSig = createFetchSignal(180000, job.abort.signal);
    let response, body;
    try {
      response = await fetcher(`http://127.0.0.1:${instance.port}/v1/chat/completions`, {
        method: 'POST',
        headers: { 'content-type': 'application/json', authorization: `Bearer ${instance.key}` },
        signal: bSig.signal,
        body: JSON.stringify({
          model: instance.apiModelId,
          messages: [{ role: 'user', content: 'Explain how a rainbow forms in clear, simple language.' }],
          temperature: 0,
          reasoning_effort: 'none',
          max_tokens: 200,
          stream: false,
        }),
      });
      body = await safeJsonResponse(response);
    } finally {
      bSig.cleanup();
      job.abort = null;
    }
    if (!response.ok) throw new Error(body?.error?.message ?? `Benchmark failed (HTTP ${response.status}).`);
    if (!body || typeof body !== 'object') throw new Error('Benchmark returned a malformed response.');
    if (job.state !== 'running') return;
    const finiteOrNull = v => { if (v === null || v === undefined) return null; const n = Number(v); return Number.isFinite(n) ? n : null; };
    const result = {
      summary: 'Measured benchmark complete.',
      at: new Date().toISOString(),
      model: instance.apiModelId,
      durationMs: Math.max(0, Date.now() - started),
      tokensIn: finiteOrNull(body.usage?.prompt_tokens),
      tokensOut: finiteOrNull(body.usage?.completion_tokens),
      outputTps: finiteOrNull(body.timings?.predicted_per_second),
      promptTps: finiteOrNull(body.timings?.prompt_per_second),
      source: 'engine',
      settings: 'Greedy · thinking off · up to 200 output tokens',
    };
    mkdirSync(directory, { recursive: true });
    writeFileSync(join(directory, 'native-benchmark.json'), JSON.stringify(result, null, 2), { mode: 0o600 });
    return result;
  }

  async function unload(id, force = false) {
    const instance = instances.get(id);
    if (!instance) throw new Error('This model is no longer loaded.');
    if (!force) {
      for (const j of jobs.values()) {
        if (j.kind === 'benchmark' && j.state === 'running' && j.instanceId === id) {
          throw new Error('Stop the benchmark before unloading this model.');
        }
      }
    }

    if (!force && hasBusyRequestForInstance(requests(), id)) {
      throw new Error('Finish or cancel this model’s requests first.');
    }
    instance.status = 'unloading';
    pollControllers.get(instance)?.abort();
    if (instance.profile) {
      try { await control.stop(instance.profile); }
      catch (error) {
        if (!force) { instance.status = 'error'; instance.error = error?.message ?? String(error); emit(); throw error; }
      }
    } else {
      await stopProcessGracefully(processes.get(id));
    }
    onPower(instance, false);
    processes.delete(id);
    instances.delete(id);
    if (!hasReadyInstance(instances) && timer) {
      clearInterval(timer);
      timer = null;
    }
    try { unlinkSync(instance.configPath); } catch {}
    if (getDefaultId() === id) setDefaultId(instances.keys().next().value ?? null);
    emit();
    return getState();
  }

  async function dropFailedInstances() {
    let failedIds = null;
    for (const [id, instance] of instances) {
      if (instance.status === 'error') {
        if (failedIds === null) failedIds = [id];
        else failedIds.push(id);
      }
    }
    if (!failedIds) return;
    for (let i = 0; i < failedIds.length; i++) {
      const id = failedIds[i];
      try { await unload(id, true); }
      catch { instances.delete(id); processes.delete(id); }
    }
  }

  return {
    poll, ensurePoll, stopPoll, resolveInstance, benchmark, unload, dropFailedInstances,
    hasPollTimer: () => timer !== null,
    hasLive: () => hasReadyInstance(instances),
    hasActiveWork: () => {
      for (const i of instances.values()) {
        if (i.status === 'loading' || (i.status === 'ready' && i.phase && i.phase !== 'idle' && i.phase !== 'unavailable')) return true;
      }
      return hasAnyBusyInstanceRequest(requests(), instances);
    },
    readyInstances: () => {
      const ready = [];
      for (const i of instances.values()) if (i.status === 'ready') ready.push(i);
      return ready;
    },
  };
}

export function makeAutotuneLauncher({ packaged, control, python, repo }) {
  return () => {
    if (packaged) return { command: control.control.python, prefix: [control.control.cli], cwd: control.control.dir, env: linuxRocmEnv(controlEnvironment(control.control)) };
    const py = python();
    return { command: py.command, prefix: [...py.args, join(repo(), 'strata.py')], cwd: repo(), env: linuxRocmEnv({ ...process.env, PYTHONUNBUFFERED: '1', PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8' }) };
  };
}

export async function readDraftingNote(fetcher, job, instance, key, splitFellBack) {
  let note = '', fellBack = false;
  const dSig = createFetchSignal(2000);
  try {
    const r = await fetcher(`http://127.0.0.1:${instance.port}/metrics`, {
      headers: { authorization: `Bearer ${key}` },
      signal: dSig.signal,
    });
    if (r.ok) {
      const engine = (await safeJsonResponse(r))?.engine;
      note = String(engine?.drafting_note ?? '');
      fellBack = engine?.split_fallback === true;
    } else {
      r.body?.cancel?.().catch(() => {});
    }
  } catch {}
  finally { dSig.cleanup(); }
  const lines = [job.drafterNote, fellBack ? splitFellBack : instance.splitNote, note].filter(Boolean);
  if (lines.length) job.details = [job.details, ...lines].filter(Boolean).join('\n');
}

export async function prepareLoadSlot({
  directory, packaged, repo, job, args, cfg, instances, defaultId,
  findFreePort, modelPort, beforeLoad, requests, unload, df2Ready = null,
}) {
  const fingerprint = createHash('sha256').update(JSON.stringify({ ...cfg, api_key: undefined, port: undefined })).digest('hex');
  const placement = Array.isArray(cfg.gpu) ? cfg.gpu : cfg.gpu === undefined ? [] : [cfg.gpu];
  let matching;
  for (const inst of instances.values()) {
    if (inst.model === args.model && sameGpuPlacement(inst.gpus, placement)) { matching = inst; break; }
  }
  const gainedDrafter = matching?.df2Ready === false && df2Ready === true;
  if (!gainedDrafter && matching?.status === 'ready' && matching.fingerprint === fingerprint && (args.multiple || instances.size === 1)) {
    return { alreadyReady: { summary: `${matching.label} is already ready.`, instanceId: matching.id } };
  }
  const wasDefault = matching?.id === defaultId;
  const id = matching?.id ?? randomUUID();
  let apiModelId = matching?.apiModelId ?? args.model, suffix = 1;
  if (!matching && instances.size > 0) {
    if (instances.size === 1) {
      if (instances.values().next().value?.apiModelId === apiModelId) apiModelId = `${args.model}--${++suffix}`;
    } else {
      const usedApiIds = new Set();
      for (const inst of instances.values()) usedApiIds.add(inst.apiModelId);
      while (usedApiIds.has(apiModelId)) apiModelId = `${args.model}--${++suffix}`;
    }
  }
  cfg.aliases = [...new Set([...(Array.isArray(cfg.aliases) ? cfg.aliases : typeof cfg.aliases === 'string' ? cfg.aliases.split(',').map(s => s.trim()).filter(Boolean) : []), apiModelId])];
  const key = randomBytes(32).toString('hex');
  cfg.api_key = key;
  cfg.port = await findFreePort(args.port, modelPort, instances);
  const work = join(directory, 'native-instances');
  mkdirSync(work, { recursive: true });
  const configPath = join(work, `${id}.json`);
  const py = packaged ? null : venvPython(repo());
  if (!packaged && !existsSync(py)) throw new Error('The Strata Python environment is missing. Use Download / repair first.');
  if (job.state !== 'running') return { cancelled: true };
  await beforeLoad();
  if (job.state !== 'running') return { cancelled: true };
  if (!args.multiple) {
    if (hasAnyBusyInstanceRequest(requests(), instances)) throw new Error('Finish or cancel native requests before switching models.');
    for (const oid of [...instances.keys()]) await unload(oid);
  } else if (matching) {
    await unload(matching.id);
  }
  if (job.state !== 'running') return { cancelled: true };
  writeFileSync(configPath, JSON.stringify(cfg, null, 2), { mode: 0o600 });
  return { id, apiModelId, fingerprint, wasDefault, key, work, configPath, py };
}

export function startAutotuneRun({ directory, autotuner, job, args, cfg, emit }) {
  const room = args.resourceProfile === 'work';
  return withTuneConfig(directory, cfg, path => autotuner.start(
    job,
    job.kind === 'recheck' ? 'recheck' : 'tune',
    {
      configPath: path, presetId: args.presetId, mode: args.mode, use: args.use,
      goal: room ? 'room' : 'speed', leaveRam: room ? 20 : 0,
      allowSmallDifferences: args.allowSmallDifferences === true, name: args.name,
    },
    { onProgress: p => { job.summary = p.text ?? job.summary; emit(); } },
  ));
}
