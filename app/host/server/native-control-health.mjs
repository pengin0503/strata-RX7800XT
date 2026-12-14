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
const SUPPORTED_OPERATIONS = new Set([
  'install', 'load', 'pictures', 'benchmark', 'tune', 'autotune', 'recheck',
  'calibrate', 'update-engine', 'update-strata', 'rollback', 'install-engine-file',
  'remove', 'restart-models',
]);

export const busy = requests => Array.isArray(requests) && requests.some(r => r && ['queued', 'generating'].includes(r.state));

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
  const line = String(text).split(/\r?\n/).find(l => l.includes(marker)) ?? '';
  return /runtime\.MAX_START_WAIT|start_wait_max/.test(line) && !/\b600\b/.test(line);
}

export function createStartWaitHelper(control, getSnapshot) {
  let ceilingCache = { dir: '', time: 0, value: START_WAIT_CEILING };

  function startWaitCeiling() {
    const dir = control?.control?.dir ?? '';
    if (!dir) return START_WAIT_CEILING;
    const files = ['management.py', 'journal.py', 'runtime.py'].map(name => join(dir, 'strata_control', name));
    let time = 0;
    try { time = Math.max(...files.map(f => statSync(f).mtimeMs)); } catch { return START_WAIT_CEILING; }
    if (ceilingCache.dir === dir && ceilingCache.time === time) return ceilingCache.value;
    let value = START_WAIT_CEILING;
    try {
      const [management, journal] = files.slice(0, 2).map(f => readFileSync(f, 'utf8'));
      if (followsRuntimeCeiling(management, '"start wait"') && followsRuntimeCeiling(journal, '"wait_s": (')) {
        const declared = Number(readFileSync(files[2], 'utf8').match(/^MAX_START_WAIT\s*=\s*(\d+)/m)?.[1]);
        if (Number.isFinite(declared) && declared > value) value = declared;
      }
    } catch { value = START_WAIT_CEILING; }
    ceilingCache = { dir, time, value };
    return value;
  }

  function startWaitFor(config, entry, model) {
    const ceiling = startWaitCeiling();
    const ready = Number(config?.engine_ready_s) || 0;
    const known = Number(entry?.diskGb);
    const fromDisk = Number.isFinite(known) && known > 0 ? known : 0;
    const gb = fromDisk || Number((getSnapshot().catalog?.families ?? []).flatMap(f => f.sizes ?? []).find(s => s.id === model)?.download_gb) || 0;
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
  function computeFields(source) {
    return NATIVE_FIELDS.map(field => ({
      ...field,
      supported: APP_OWNED_FIELDS.includes(field.id) || field.id.startsWith('vision_') || field.id.startsWith('mcp_') || field.id === 'vram_reserve_mib' || field.id === 'prompt_cache_spread' || source.includes(field.id),
    }));
  }
  function sourceMeta() {
    try {
      const path = join(getSourceDir(), 'serve/server.py');
      const time = statSync(path).mtimeMs;
      if (cache.path === path && cache.time === time && cache.fields) return cache;
      const text = readFileSync(path, 'utf8');
      cache = { path, time, fields: computeFields(text), responses: text.includes('/v1/responses') };
      return cache;
    } catch {
      return { path: '', time: -1, fields: computeFields(''), responses: false };
    }
  }
  function nativeFields() { return sourceMeta().fields.map(f => ({ ...f })); }
  function resetSourceCache() { cache = { path: '', time: -1, fields: null, responses: false }; }
  return { sourceMeta, nativeFields, resetSourceCache };
}

export function restoreSavedJobs(savedJobs, jobs, rootDir, thisAppVersion) {
  const closedForAppUpdate = j => j.state === 'running' || (j.state === 'cancelled' && typeof j.appUpdateFrom === 'string');
  const appProgramNewerThan = started => {
    try {
      const t = Date.parse(started);
      if (!Number.isFinite(t)) return false;
      const dir = dirname(rootDir);
      const exe = join(dir, process.platform === 'win32' ? 'strata-desktop.exe' : 'strata-desktop');
      const times = [];
      for (const f of [exe, join(dir, 'uninstall.exe')]) {
        if (existsSync(f)) { const st = statSync(f); times.push(st.mtimeMs, st.ctimeMs); }
      }
      return times.some(x => x > t);
    } catch { return false; }
  };
  const settledByAppUpdate = j => closedForAppUpdate(j) && j.kind === 'update-strata' && (
    (typeof j.appUpdateFrom === 'string' && !!thisAppVersion() && thisAppVersion() !== j.appUpdateFrom) ||
    (typeof j.appUpdateFrom !== 'string' && appProgramNewerThan(j.startedAt))
  );
  const neverFinishedAppUpdate = j => closedForAppUpdate(j) && j.kind === 'update-strata' && typeof j.appUpdateFrom === 'string' && !!thisAppVersion() && thisAppVersion() === j.appUpdateFrom;
  for (const j of (Array.isArray(savedJobs) ? savedJobs : []).slice(-12)) {
    if (!j || typeof j !== 'object' || typeof j.id !== 'string' || !j.id) continue;
    jobs.set(j.id, {
      ...j,
      ...(settledByAppUpdate(j)
        ? { state: 'done', error: null, summary: `Strata is updated to ${thisAppVersion()}.`, finishedAt: new Date().toISOString() }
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
  const at = cfg.args?.indexOf('--native') ?? -1;
  const nativeFile = at >= 0 ? cfg.args[at + 1] : null;
  const dataFolder = typeof nativeFile === 'string' && basename(dirname(dirname(nativeFile))) === 'models' ? dirname(dirname(dirname(nativeFile))) : info.data_folder;
  const flagValue = flag => { const i = cfg.args?.indexOf(flag) ?? -1; return i >= 0 && typeof cfg.args[i + 1] === 'string' ? cfg.args[i + 1] : undefined; };
  const holder = (path, childDir, name) => { if (!path || basename(dirname(path)).toLowerCase() !== childDir || (name && basename(path).toLowerCase() !== name)) return undefined; return dirname(dirname(path)); };
  const runDataFolder = holder(flagValue('--pack'), 'packs') ?? holder(flagValue('--mtp'), 'mtp', 'rt');
  const ownGgufDir = typeof nativeFile === 'string' && basename(dirname(dirname(nativeFile))) !== 'models' && existsSync(nativeFile) ? dirname(nativeFile) : undefined;
  const hy4Vis = !!hy4VisionShard(cfg) || !!inklingVisionShard(cfg);
  const visionReady = (!!cfg.vision || hy4Vis) && entry.picturesMissing !== true;
  const visionEnabled = cfg.ui_vision_enabled ?? (() => {
    const running = [...instances.values()].find(i => i.model === entry.model && i.status === 'ready');
    return running ? !!running.vision : undefined;
  })();
  return {
    ownGgufDir, runDataFolder, dataFolder,
    diskGb: entry.diskGb ?? entry.disk_gb ?? (entry.custom === true && Number.isFinite(entry.custom_bytes) ? entry.custom_bytes / 1024 ** 3 : undefined),
    sharedBytes: entry.sharedBytes ?? entry.shared_bytes,
    removableGb: entry.removableGb ?? entry.removable_gb,
    visionPrepared: visionReady,
    images: visionReady ? 'yes' : 'off',
    draftLayer: cfg.mtp !== false,
    gpuRoles: cfg.gpu_roles && typeof cfg.gpu_roles === 'object' && !Array.isArray(cfg.gpu_roles) ? { ...cfg.gpu_roles } : undefined,
    visionChosen: cfg.ui_vision_chosen === true,
    visionEnabled,
    visionDevice: cfg.ui_vision_device,
    resourceProfile: cfg.ui_resource_profile,
    lowRamMode: cfg.args?.includes('--resident-experts') ? 'resident' : cfg.args?.includes('--mmap-experts') ? 'mmap' : 'auto',
  };
}

export function mapPackagedStatusModels(list, installer) {
  const disk = Object.fromEntries((installer.installed?.models ?? []).map(m => [m.model, {
    diskGb: m.disk_gb, diskBytes: m.disk_bytes, sharedBytes: m.shared_bytes, removableGb: m.removable_gb,
    partsMissing: m.parts_missing ?? 0, missingFiles: m.missing_files,
  }]));
  const onlyPictures = m => m.component_status === 'missing_or_invalid' && Array.isArray(m.missing) && m.missing.length > 0 && m.missing.every(p => p?.part === 'vision/mmproj') && Array.isArray(m.issue_codes) && m.issue_codes.length === m.missing.length && m.issue_codes.every(c => /^COMPONENT_(MISSING|INVALID)$/.test(c));
  return (list.models ?? [])
    .filter(m => m.component_status !== 'invalid' && m.source_config)
    .map(m => ({
      ...(disk[m.id] ?? {}),
      model: m.id, config: basename(m.source_config), configPath: m.source_config, model_name: m.name,
      context: m.context_tokens ?? 0, backend: m.backend,
      ready: (m.component_status === 'present' || onlyPictures(m)) && !(disk[m.id]?.partsMissing),
      picturesMissing: m.component_status !== 'present' && onlyPictures(m),
      missing: missingNames(m.missing, disk[m.id]?.missingFiles),
      images: 'off', port: undefined, last_used: null,
      ...(m.component_status === 'retired' ? { retired: { line: m.retired_line, refusal: m.refusal } } : {}),
    }));
}

export function buildHardwareSummary(installer) {
  const cores = os.cpus()?.length || 1;
  return installer?.hardware
    ? { ...installer.hardware, cpu: { ...(installer.hardware.cpu ?? {}), cores: installer.hardware.cpu?.cores ?? cores }, gpus: installer.hardware.gpus ?? [] }
    : { cpu: { cores }, ram_gb: Number.isFinite(os.totalmem()) ? Math.round(os.totalmem() / 1024 ** 3) : 0, gpus: [] };
}

export function formatNativeState({
  snapshot, everRead, failedReads, readTries, preferences, modelsDirectory,
  diskSpace, sourceMeta, instances, defaultId, stoppedForUpdate, jobs,
  packaged, control, previousEngine, dflash2Capabilities,
}) {
  const checking = !everRead && failedReads < readTries;
  const folder = preferences.downloadDirectory ?? (modelsDirectory ? modelsDirectory() : snapshot.installed?.data_folder);
  const space = folder ? diskSpace(folder) : null;
  const meta = sourceMeta();
  return {
    ...snapshot,
    checking,
    downloadDirectory: folder,
    downloadFreeBytes: space?.free ?? null,
    downloadTotalBytes: space?.total ?? null,
    fields: meta.fields.map(f => ({ ...f })),
    instances: [...instances.values()].map(({ key, configPath, fingerprint, mcpServers, loadArgs, lastFullRequestsTotal, lastMcp, pollTicks, ...i }) => structuredClone(i)),
    defaultId,
    stoppedForUpdate: stoppedForUpdate ? { updated: stoppedForUpdate.updated, at: stoppedForUpdate.at, models: stoppedForUpdate.instances.map(i => ({ id: i.id, label: i.label })) } : null,
    jobs: [...jobs.values()].slice(-12).map(({ process, abort, engineAbort, rawResult, ...j }) => j),
    capabilities: {
      responses: meta.responses,
      updates: !!snapshot.available,
      rollback: previousEngine(),
      componentUpdates: packaged && typeof control.update === 'function',
      calibration: packaged ? false : snapshot.hardware?.gpus?.some(g => /nvidia/i.test(g.name ?? '')) ?? false,
      ...dflash2Capabilities,
    },
  };
}

export function validateOperation(kind, args, { packaged, snapshot, componentKinds, engineRefusal }) {
  if (!SUPPORTED_OPERATIONS.has(kind)) throw new Error('Choose a supported native operation.');
  if (kind === 'restart-models' && !packaged) throw new Error('Choose a supported native operation.');
  if (!snapshot.available && !(packaged && (componentKinds.includes(kind) || kind === 'restart-models'))) {
    throw new Error(snapshot.error ?? 'Connect the native Strata installation first.');
  }
  if (kind === 'install' || kind === 'load') {
    const refusal = engineRefusal(snapshot.catalog, args.model, snapshot.engineInfo);
    if (refusal) throw new Error(refusal);
  }
}

export async function waitForHealthReady({ fetcher, control, instance, key, job, adopted = false, startWait = 300, emit }) {
  const safeWait = Number.isFinite(Number(startWait)) && Number(startWait) > 0 ? Number(startWait) : 300;
  const deadline = Date.now() + (adopted ? Math.max(300, safeWait) * 1000 : 300000);
  let lastAsked = 0;
  while (Date.now() < deadline && job.state === 'running') {
    if (instance.status === 'error') throw new Error(instance.error);
    if (adopted && instance.profile && Date.now() - lastAsked > 10000) {
      lastAsked = Date.now();
      const st = await control.status(instance.profile).catch(() => null);
      if (st && ['failed', 'stopped', 'stale'].includes(st.state)) {
        instance.status = 'error';
        instance.error = humanStartError({ message: st.error || 'server_exited', output: st });
        emit();
        throw new Error(instance.error);
      }
    }
    const req = createFetchSignal(2000, job.engineAbort?.signal ?? job.abort?.signal ?? null);
    try {
      const response = await fetcher(`http://127.0.0.1:${instance.port}/health`, {
        headers: { authorization: `Bearer ${key}` },
        signal: req.signal,
      });
      if (job.state !== 'running') return 'cancelled';
      if (response.ok) return 'ready';
    } catch {}
    finally { req.cleanup(); }
    await sleep(1200);
  }
  return job.state !== 'running' ? 'cancelled' : 'timeout';
}

export function createJobLifecycle({
  packaged, control, jobs, instances, mcp, tool, emit, getState,
  invalidateDiskSpace, disconnect, resetLastRead, refresh, unload,
  setClosing, stopPoll, clearMcpIdle, jobStore,
}) {
  function begin(kind, run, metadata = {}) {
    if ([...jobs.values()].some(j => j.state === 'running')) throw new Error('Finish or cancel the current engine operation first.');
    const job = { id: randomUUID(), kind, state: 'running', startedAt: new Date().toISOString(), summary: 'Starting…', result: null, error: null, ...metadata };
    for (const [id, old] of jobs) if (jobs.size >= 12 && old.state !== 'running') jobs.delete(id);
    jobs.set(job.id, job); emit();
    void run(job).then(result => {
      if (job.state === 'running') Object.assign(job, { state: 'done', summary: result?.summary ?? 'Complete', result, finishedAt: new Date().toISOString() });
    }).catch(error => {
      const msg = error?.message ?? String(error);
      if (job.state === 'running') Object.assign(job, { state: 'error', error: msg, summary: msg, ...(error?.details ? { details: error.details } : {}), finishedAt: new Date().toISOString() });
    }).finally(() => {
      if (['install', 'remove', 'models-move', 'pictures', 'update-engine', 'update-strata', 'rollback', 'install-engine-file'].includes(job.kind)) invalidateDiskSpace();
      if (job.kind.startsWith('update') || job.kind === 'rollback') disconnect();
      resetLastRead(); emit(); void refresh(true).catch(() => {});
    });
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

  async function cancel(id) {
    const job = jobs.get(id);
    if (!job || job.state !== 'running') throw new Error('This operation is no longer running.');
    job.engineAbort?.abort();
    if (job.kind === 'install') { await tool('strata_install', { cancel: true }); }
    else if (job.kind === 'models-move') {
      if (job.cancelFile) { try { writeFileSync(job.cancelFile, 'stop'); } catch {} }
      job.summary = 'Stopping…'; emit();
      return getState();
    } else if (job.abort) job.abort.abort();
    else if (job.process) {
      if (!['tune', 'calibrate', 'autotune', 'recheck'].includes(job.kind)) throw new Error('File updates cannot be cancelled safely while files are being replaced.');
      job.state = 'cancelled';
      await stopProcessGracefully(job.process);
    }
    job.state = 'cancelled';
    job.summary = job.kind === 'install' ? 'Stopped. Completed downloads are kept.' : 'Stopped.';
    emit();
    return getState();
  }

  async function close() {
    setClosing(true); stopPoll(); clearMcpIdle();
    for (const job of jobs.values()) { job.abort?.abort(); job.engineAbort?.abort(); }
    const installing = packaged && (mcp.getInstallStart() || [...jobs.values()].some(j => j.kind === 'install' && j.state === 'running'));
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

export function createHealthController({
  directory, fetcher, control, requests,
  instances, processes, jobs,
  getDefaultId, setDefaultId, isClosing,
  emit, getState, onPower,
}) {
  let timer = null, polling = false;

  async function reconcileLost(instance) {
    if (instance.misses < 3 || instance.status !== 'ready' || !instance.profile || typeof control?.status !== 'function') return;
    let st = null;
    try { st = await control.status(instance.profile); } catch { return; }
    if (instance.status === 'ready' && ['stopped', 'failed', 'stale'].includes(st?.state)) {
      instance.status = 'error';
      instance.error = 'Engine stopped. Open diagnostics or reload.';
    }
  }

  async function poll() {
    if (polling || isClosing()) return;
    polling = true;
    try {
      await Promise.all([...instances.values()].map(async instance => {
        if (instance.status !== 'ready') return;
        try {
          const hadMetrics = !!instance.metrics;
          const full = !hadMetrics || instance.metrics.totals?.requests !== instance.lastFullRequestsTotal;
          const mSig = createFetchSignal(1500);
          let fresh;
          try {
            const response = await fetcher(`http://127.0.0.1:${instance.port}/metrics${full ? '?requests=all' : ''}`, {
              headers: { authorization: `Bearer ${instance.key}` },
              signal: mSig.signal,
            });
            if (!response.ok) {
              response.body?.cancel().catch(() => {});
              throw new Error('Metrics unavailable');
            }
            // Headers alone are not a successful poll: a stalled body would
            // otherwise hold the shared polling flag for every instance.
            fresh = await safeJsonResponse(response);
          } finally { mSig.cleanup(); }
          if (!fresh || typeof fresh !== 'object' || Array.isArray(fresh)) throw new Error('Metrics malformed');
          if (full) instance.lastFullRequestsTotal = fresh.totals?.requests;
          const older = instance.metrics?.requests, recent = fresh.requests;
          let merged;
          if (full || !Array.isArray(older) || !Array.isArray(recent) || !recent.length) {
            merged = recent;
          } else {
            const times = recent.map(x => Number(x?.time)).filter(Number.isFinite);
            const cutoff = times.reduce((min, t) => (t < min ? t : min), Infinity);
            merged = [...recent, ...older.filter(r => { const t = Number(r?.time); return Number.isFinite(t) && t < cutoff; })];
          }
          if (Array.isArray(merged) && merged.length > MAX_METRICS_REQUESTS) {
            merged = [...merged].sort((a, b) => (Number(b?.time) || 0) - (Number(a?.time) || 0)).slice(0, MAX_METRICS_REQUESTS);
          }
          instance.metrics = Array.isArray(merged) ? { ...fresh, requests: merged } : fresh;
          const ticks = instance.pollTicks ?? 0;
          const wantMcp = !hadMetrics || instance.lastMcp === undefined || ticks % 15 === 0;
          instance.pollTicks = ticks + 1;
          if (wantMcp) {
            const mcpSig = createFetchSignal(1500);
            try {
              const tools = await fetcher(`http://127.0.0.1:${instance.port}/mcp`, {
                headers: { authorization: `Bearer ${instance.key}` },
                signal: mcpSig.signal,
              });
              instance.lastMcp = tools.ok ? await safeJsonResponse(tools) : null;
            } catch {
              instance.lastMcp = null;
            } finally { mcpSig.cleanup(); }
          }
          if (instance.lastMcp) instance.metrics.mcp = instance.lastMcp;
          instance.phase = instance.metrics.live?.state ?? 'idle';
          instance.misses = 0;
          onPower(instance, true);
        } catch {
          instance.metrics = null;
          instance.pollTicks = 0;
          onPower(instance, false);
          instance.phase = 'unavailable';
          instance.misses = (instance.misses ?? 0) + 1;
          await reconcileLost(instance);
        }
      }));
      if (![...instances.values()].some(i => i.status === 'ready') && timer) {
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
  }

  function resolveInstance(id) {
    const aliases = [...instances.values()].filter(i => i.aliases?.includes(id));
    if (aliases.length > 1 && !instances.has(id) && ![...instances.values()].some(i => i.apiModelId === id)) {
      throw new Error('This alias matches more than one instance. Choose its exact model ID.');
    }
    const i = instances.get(id) ?? [...instances.values()].find(x => x.apiModelId === id) ?? aliases[0] ?? (!id && instances.size === 1 ? [...instances.values()][0] : undefined);
    if (!i) throw new Error('Choose a loaded model ID.');
    if (i.status !== 'ready') throw new Error('This model is not ready.');
    return i;
  }

  async function benchmark(job, args) {
    const instance = resolveInstance(args.instanceId);
    job.instanceId = instance.id;
    if (busy(requests().filter(r => r.instanceId === instance.id))) {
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
    if (!force && [...jobs.values()].some(j => j.kind === 'benchmark' && j.state === 'running' && j.instanceId === id)) {
      throw new Error('Stop the benchmark before unloading this model.');
    }
    if (!force && busy(requests().filter(r => r.instanceId === id))) {
      throw new Error('Finish or cancel this model’s requests first.');
    }
    instance.status = 'unloading';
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
    if (![...instances.values()].some(i => i.status === 'ready') && timer) {
      clearInterval(timer);
      timer = null;
    }
    try { unlinkSync(instance.configPath); } catch {}
    if (getDefaultId() === id) setDefaultId(instances.keys().next().value ?? null);
    emit();
    return getState();
  }

  async function dropFailedInstances() {
    for (const [id, instance] of [...instances]) {
      if (instance.status !== 'error') continue;
      try { await unload(id, true); }
      catch { instances.delete(id); processes.delete(id); }
    }
  }

  return {
    poll, ensurePoll, stopPoll, resolveInstance, benchmark, unload, dropFailedInstances,
    hasPollTimer: () => timer !== null,
    hasLive: () => [...instances.values()].some(i => i.status === 'ready'),
    hasActiveWork: () => [...instances.values()].some(i => i.status === 'loading' || (i.status === 'ready' && i.phase && i.phase !== 'idle' && i.phase !== 'unavailable')) || busy(requests().filter(r => instances.has(r.instanceId))),
    readyInstances: () => [...instances.values()].filter(i => i.status === 'ready'),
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
    }
  } catch {}
  finally { dSig.cleanup(); }
  const lines = [job.drafterNote, fellBack ? splitFellBack : instance.splitNote, note].filter(Boolean);
  if (lines.length) job.details = [job.details, ...lines].filter(Boolean).join('\n');
}

export async function prepareLoadSlot({
  directory, packaged, repo, job, args, cfg, instances, defaultId,
  findFreePort, modelPort, beforeLoad, requests, unload,
}) {
  const fingerprint = createHash('sha256').update(JSON.stringify({ ...cfg, api_key: undefined, port: undefined })).digest('hex');
  const placement = Array.isArray(cfg.gpu) ? cfg.gpu : cfg.gpu === undefined ? [] : [cfg.gpu];
  const matching = [...instances.values()].find(i => i.model === args.model && JSON.stringify(i.gpus) === JSON.stringify(placement));
  if (matching?.status === 'ready' && matching.fingerprint === fingerprint && (args.multiple || instances.size === 1)) {
    return { alreadyReady: { summary: `${matching.label} is already ready.`, instanceId: matching.id } };
  }
  const wasDefault = matching?.id === defaultId;
  const id = matching?.id ?? randomUUID();
  let apiModelId = matching?.apiModelId ?? args.model, suffix = 1;
  while (!matching && [...instances.values()].some(i => i.apiModelId === apiModelId)) apiModelId = `${args.model}--${++suffix}`;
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
    if (busy(requests().filter(r => instances.has(r.instanceId)))) throw new Error('Finish or cancel native requests before switching models.');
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
