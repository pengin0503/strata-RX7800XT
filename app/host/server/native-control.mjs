/** Native Strata control plane. All user actions are explicit; opening the UI only reads state. */
import { missingFilesError } from './missing-files.mjs';
import { createJobStore } from './native-job-store.mjs';
import { isHy4, isHy4Family, hy4VisionShard, withoutHy4Vision } from './hy4.mjs';
import { isInkling, isInklingFamily, inklingVisionShard, withoutInklingVision } from './inkling.mjs';
import { noteEngineMetricsPower, noteEnginePower } from './energy-meter.mjs';
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync, mkdirSync, rmSync, statfsSync } from 'node:fs';
import { join, resolve, dirname, basename } from 'node:path';
import { fileURLToPath } from 'node:url';
import { withoutDraftLayer, resolveDrafter, validateNativeSettings } from './native-settings.mjs';
import { resourceSettings, reserveChoice } from './native-resources.mjs';
import { USER_KEY, capture as captureUserArgs, contextForDrafter, merge as mergeUserArgs, setFlag as setUserFlag } from './native-user-args.mjs';
import { venvPython } from './python-resolver.mjs';
import { markPictures, runtimeVision } from './native-vision.mjs';
import { sourceServerEnvironment } from './control-runtime.mjs';
import { createEngineStep } from './engine-step.mjs';
import { isDataFolderOffline, rememberDataFolder } from './model-folder.mjs';
import { createAutoTune, withTuneConfig } from './native-autotune.mjs';
import { CONTROL_UPDATED } from './update-messages.mjs';
import { customLabel } from './local-models.mjs';
import { markEngine, engineRefusal } from './engine-version.mjs';
import { friendlyModelName } from './model-names.mjs';
import {
  sleep, safeReadJson as readJson, terminateProcess, stopProcessGracefully,
  attachStreamLines, executeCommand, freePort as findFreePort, linuxRocmEnv,
  createMcpClient, startPackagedInstance, createUpdateRunner,
} from './native-control-spawn.mjs';
import {
  busy, humanStartError, createStartWaitHelper, createDiskSpaceCache,
  createSourceMetaCache, restoreSavedJobs, inspectInstalledEntry,
  mapPackagedStatusModels, buildHardwareSummary, formatNativeState,
  validateOperation, waitForHealthReady, createJobLifecycle, createHealthController,
  makeAutotuneLauncher, readDraftingNote, prepareLoadSlot, startAutotuneRun,
} from './native-control-health.mjs';
import {
  safeId, retiredDeepSeek, withoutVisionFlag, savedKv, markLocalFilesOnDisk,
  normalizeLoadArgs, ownFilesDataFolder, applyGpuSelection, finalizeLaunchConfig,
  autoChoice, createDraftingHelpers,
  createPreferencesStore, createModelConfigManager, createPicturesManager, createModelsFolderManager,
} from './native-control-models.mjs';

export { markLocalFilesOnDisk };

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const LOG_RING_CAP = 400;
const READ_TRIES = 4;
const RETRY_MS = 3000;
const DOWNLOADING_STEP_RE = /^downloading/i;
const STRATA_CONFIG_FILE_RE = /^strata-[a-z0-9_.-]+\.json$/i;
const SINGLE_GPU_INDEX_RE = /^\d{1,2}$/;
const COMPONENT_KINDS = Object.freeze(['update-engine', 'update-strata', 'rollback', 'install-engine-file']);
const INSTALL_ALLOWED_KEYS = Object.freeze(['family', 'model', 'context', 'vision', 'kv', 'gpu', 'gpus', 'backend', 'low_ram', 'port', 'gguf_dir', 'drafter', 'mtp']);
const VISION_READER_BINS = Object.freeze(['strata-vision', 'strata-vision.exe']);
const NO_INSTALL = 'Installing, updating, tuning with calibration or rolling back model files and engines happens from the Terminal (strata install), never while the app runs.';
const PICTURES_WORDS = Object.freeze({
  download: 'Downloading the picture files (0.9 GB, once)…',
  check: 'Checking the picture files…',
  loading: 'Loading the model…',
  offline: 'No internet connection: the model is loaded without picture reading. Load it again when you are online.',
  disk: 'There is not enough free disk space for the picture files, so the model is loaded without picture reading.',
  failed: 'The picture files could not be downloaded, so the model is loaded without picture reading. Try again later.',
  gone: 'The picture files are missing, so the model is loaded without picture reading.',
});
const PLAIN_PICTURE_CODES = Object.freeze(['offline', 'disk', 'failed', 'checksum', 'unsupported', 'no_reader']);

function findCatalogSizeById(catalog, id) {
  if (!id || !catalog?.families) return undefined;
  for (const fam of catalog.families) {
    for (const sz of fam?.sizes ?? []) {
      if (sz?.id === id) return sz;
    }
  }
  return undefined;
}

function argFlagValue(args, flag) {
  if (!Array.isArray(args)) return '';
  for (let i = 0; i < args.length; i++) {
    if (String(args[i]) === flag) return args[i + 1] !== undefined ? String(args[i + 1]) : '';
  }
  return '';
}

/** Conversion folder segments a Qwen4 .strata tier setup adds under the family folder (D4 / #12220). */
const CONVERSION_DIRS = new Set(['main', 'metal']);
/** The folder of the model's own files for the installer's --gguf_dir when setup fetches the MTP layer.
 *  `own_gguf_dir` (a person's own GGUF folder) wins when it exists. For a converted Qwen4 tier the
 *  --native path sits inside `<family>/main/<tier>` (or `metal/<tier>`), and a config can already hold
 *  a repeated conversion suffix such as `main/balanced/main/balanced`: setup appends the conversion
 *  again, so return the family folder instead. Repeated suffixes collapse; applying the rule twice
 *  gives the same answer. */
export function mtpSourceDir(config, native, exists = existsSync) {
  const own = config?.own_gguf_dir;
  if (typeof own === 'string' && own && exists(own)) return own;
  if (typeof native !== 'string' || !native) return undefined;
  const dir = dirname(native);
  const root = dir.startsWith('/') ? '/' : (/^[A-Za-z]:[\\/]/.test(dir) ? dir.slice(0, 3) : '');
  const parts = dir.slice(root.length).split(/[\\/]+/).filter(Boolean);
  while (parts.length >= 4 && CONVERSION_DIRS.has(parts[parts.length - 2].toLowerCase())) {
    parts.length -= 2;
  }
  if (parts.length >= 2 && CONVERSION_DIRS.has(parts[parts.length - 2].toLowerCase())) {
    return root + parts.slice(0, -2).join('/') || '.';
  }
  return root + parts.join('/') || '.';
}

export const MTP_OFFLINE_NOTE = "There is no internet connection, so the draft layer can't be downloaded now. The model starts without it.";
export const DRAFTER_DOWNLOAD_SUMMARY = 'Downloading a small helper that makes answers faster. This happens once.';
export function drafterDownloadStart(job, drafts) {
  job.summary = DRAFTER_DOWNLOAD_SUMMARY;
  const gb = Number(drafts?.gb);
  job.details = Number.isFinite(gb) && gb > 0 ? `${gb.toFixed(1)} GB` : undefined;
}
export function drafterProgress(job, emit) {
  return event => {
    if (event?.event === 'progress' && job?.state === 'running') {
      const stepText = String(event.step ?? '');
      job.summary = DOWNLOADING_STEP_RE.test(stepText) ? DRAFTER_DOWNLOAD_SUMMARY : (event.step ?? job.summary);
      const total = Number(event.total);
      const done = Number(event.done);
      job.details = Number.isFinite(total) && total > 1 && Number.isFinite(done) && done >= 0 && done < total
        ? `${(done / 1e9).toFixed(2)} of ${(total / 1e9).toFixed(2)} GB`
        : undefined;
      emit();
    }
  };
}
const SPLIT_FELL_BACK = 'The all-cards split engine could not start, so the normal layer split runs.';
export const ENGINE_NOT_RECOGNISED = 'Strata didn’t recognise an engine for this computer. The model is downloaded, but it can’t run until the right engine is installed. Open Settings → About.';

export function createNativeControl({ directory, requests = () => [], changed = () => {}, spawnProcess = spawn, fetcher = fetch, modelsDirectory, nativeDataDirectory = value => value, beforeUpdate = async () => {}, afterUpdate = async () => {}, beforeLoad = async () => {}, hardwareProbe = () => [], control = null, ready = null, appUpdater = null, lockWaitMs = 60000, lockPollMs = 2000, mcpIdleMs = (() => { const raw = process.env.STRATA_MCP_IDLE_MS; if (raw === undefined || String(raw).trim() === '') return 60000; const n = Number(raw); return Number.isFinite(n) && n >= 0 ? n : 60000; })(), statfsImpl = statfsSync, defaultRepo = process.env.STRATA_NATIVE_REPO ?? resolve(ROOT, '../../Strata') } = {}) {
  mkdirSync(directory, { recursive: true });
  const settingsPath = join(directory, 'native-host.json');
  const resumePath = join(directory, 'update-resume.json');
  let preferences = readJson(settingsPath, { repo: defaultRepo });
  let autoLoadTriggered = false, updateResumeTriggered = false;
  let refreshing = null, lastRead = 0, everRead = false, failedReads = 0;
  let snapshot = { available: false, repo: preferences.repo, summary: 'Connect a local Strata installation.', catalog: null, installed: null, hardware: null, error: null };
  const instances = new Map(), processes = new Map(), jobs = new Map();
  const logRing = new Array(LOG_RING_CAP);
  let logHead = 0, logCount = 0;
  const hasRunningJob = () => { for (const j of jobs.values()) { if (j.state === 'running') return true; } return false; };
  const thisAppVersion = () => process.env.STRATA_APP_VERSION || null;
  restoreSavedJobs(readJson(join(directory, 'native-jobs.json'), []), jobs, ROOT, thisAppVersion);

  const packaged = !!control;
  let packagedInstall = null, defaultId = null, closing = false;
  // X19: monotonic generation on every emitted native-state snapshot, so the page can discard
  // delayed SSE frames or earlier HTTP polls that arrive after a newer snapshot.
  let generation = 0;
  const updateLog = line => { try { console.log(`update · ${line}`); } catch { /* no console */ } };
  const jobStore = createJobStore(join(directory, 'native-jobs.json'));
  const emit = () => { generation += 1; const value = state(); jobStore.save(value.jobs); changed(value); };
  const append = (instanceId, line) => {
    const entry = { at: new Date().toISOString(), instanceId, line: String(line).slice(0, 2000) };
    if (logCount < LOG_RING_CAP) {
      logRing[(logHead + logCount++) % LOG_RING_CAP] = entry;
    } else {
      logRing[logHead] = entry;
      logHead = (logHead + 1) % LOG_RING_CAP;
    }
  };
  const readLogs = () => {
    const out = new Array(logCount);
    for (let i = 0; i < logCount; i++) out[i] = logRing[(logHead + i) % LOG_RING_CAP];
    return out;
  };
  const currentModelsFolder = () => preferences.downloadDirectory ?? (modelsDirectory ? modelsDirectory() : snapshot.installed?.data_folder) ?? null;

  const { diskSpace, invalidateDiskSpace } = createDiskSpaceCache(statfsImpl);
  const { sourceMeta, nativeFields, resetSourceCache } = createSourceMetaCache(() => packaged ? control.control.dir : repo());
  const { startWaitCeiling, startWaitFor } = createStartWaitHelper(control, () => snapshot);

  let dflash2Served = null, dflash2Support = null, dflash2Selq4 = false, dflash2Split = false;
  function probeDrafting(){if(!packaged||dflash2Served!==null||typeof control.draftingPlan!=='function')return;dflash2Served=false;control.draftingPlan({mode:'auto'}).then(p=>{dflash2Served=p?.serves===true;dflash2Support=p?.serves===true&&p.support&&p.support_line?{level:p.support,line:p.support_line}:null;dflash2Selq4=p?.serves===true&&p.selq4===true;dflash2Split=p?.split===true;emit();}).catch(()=>{});}

  const prefsStore = createPreferencesStore({
    settingsPath, packaged, instances,
    getPreferences: () => preferences, setPreferences: next => { preferences = next; },
    disconnect: () => mcp.disconnect(),
  });
  const { ramReserve, saveRamReserve, modelPort, saveModelPort, promptCacheSpread, savePromptCacheSpread, saveAutoLoad, noteLastLoaded } = prefsStore;
  function autoLoad() { return { enabled: preferences.autoLoadLastModel===true, lastLoaded: preferences.lastLoaded ?? null }; }

  const configMgr = createModelConfigManager({
    settingsPath, packaged, control, requests, instances, jobs,
    getPreferences: () => preferences, setPreferences: next => { preferences = next; },
    getPackagedInstall: () => packagedInstall, setPackagedInstall: v => { packagedInstall = v; },
    getSnapshot: () => snapshot, nativeFields, invalidateDiskSpace,
    disconnect: () => mcp.disconnect(), resetLastRead: () => { lastRead = 0; },
    emit, getState: state, refresh,
  });
  const { installRoot, controlSettingsFile, repo, python, configure, setDownloadDirectory, recordFile, record, settingsFile, openSettingsFile, checkedSettingsConfig, settings, settingsHints, save, previousEngine, writeModelConfig, rememberSetting, repairAllControlPaths } = configMgr;

  const mcp = createMcpClient({
    packaged, control, spawnProcess, mcpIdleMs, repo, python, modelPort, currentModelsFolder, jobs,
    isClosing: () => closing, append, setSnapshotError: msg => { snapshot.error = msg; }, updateLog,
  });
  const { disconnect, clearMcpIdle, mcpCall } = mcp;

  const health = createHealthController({
    directory, fetcher, control, requests, instances, processes, jobs,
    getDefaultId: () => defaultId, setDefaultId: v => { defaultId = v; },
    isClosing: () => closing, emit, getState: state,
    onPower: (instance, ok) => { if (ok) noteEngineMetricsPower(instance,snapshot.hardware?.gpus); else noteEnginePower(instance.id,null); },
  });
  const { poll, ensurePoll, stopPoll, resolveInstance, benchmark, unload, dropFailedInstances } = health;

  const autotuner = createAutoTune({ spawnProcess, workDir: join(directory, 'native-tune'), launcher: makeAutotuneLauncher({ packaged, control, python, repo }) });

  function updateSummary(done){const isEngine=c=>c==='engine'||(typeof c==='string'&&c.startsWith('strata-')&&c!=='strata-control');const r=[...new Set((done.results??[]).filter(x=>x.status==='updated'||x.status==='installed').map(x=>x.shape&&typeof x.note==='string'&&x.note.trim()?x.note:isEngine(x.component)?'The engine is updated and ready.':CONTROL_UPDATED))];return r.length?r.join(' '):'Everything is already up to date.';}

  const updater = createUpdateRunner({
    directory, resumePath, packaged, control, appUpdater,
    appUpdaterDownload: appUpdater && typeof appUpdater.download === 'function' ? opts => appUpdater.download(opts) : null,
    COMPONENT_KINDS, NO_INSTALL, lockWaitMs, lockPollMs, spawnProcess, beforeUpdate, afterUpdate,
    instances, jobs, getDefaultId: () => defaultId, setDefaultId: v => { defaultId = v; },
    isClosing: () => closing, getSnapshot: () => snapshot, getState: state,
    emit, append, updateLog, thisAppVersion, repo, python, venvPython, record, previousEngine,
    externalRunning, dropFailedInstances, unload, refresh, invalidateDiskSpace, resetSourceCache,
    resetDflash2: () => { dflash2Served = null; }, resetLastRead: () => { lastRead = 0; },
    mcp, repairAllControlPaths, normalizeLoadArgs, operation, updateSummary,
  });
  const { writeUpdateResume, consumeUpdateResume, reloadFromResumeSnapshot, program, dismissRestart } = updater;

  function state() {
    return {
      ...formatNativeState({
        snapshot, everRead, failedReads, readTries: READ_TRIES, preferences, modelsDirectory,
        diskSpace, sourceMeta, instances, defaultId, stoppedForUpdate: updater.getStoppedForUpdate(),
        jobs, packaged, control, previousEngine,
        dataFolderOffline: packaged && isDataFolderOffline(currentModelsFolder()),
        dflash2Capabilities: {dflash2:dflash2Served===true,dflash2Support,dflash2Selq4,dflash2Split},
      }),
      generation,
    };
  }
  const modelArena = id => ({ arenaGb: findCatalogSizeById(snapshot.catalog, id)?.experts_gb, engineVersion: snapshot.engine?.version ?? snapshot.installed?.engine?.version ?? null });

  // Cache only the public discovery fields. Keep config I/O off the inference path.
  const lazy = new Map();
  let pendingLazy = null;
  function updateLazy(entry, cfg) {
    lazy.delete(entry.model);
    if (!entry.ready || entry.retired || !entry.model || cfg?.lazy_load !== true) return;
    const aliases = Array.isArray(cfg.aliases) ? cfg.aliases :
      typeof cfg.aliases === 'string' ? cfg.aliases.split(',') : [];
    let vision = false;
    if (!entry.picturesMissing && cfg.ui_vision_enabled !== false) {
      try { vision = !!(runtimeVision(cfg) || hy4VisionShard(cfg) || inklingVisionShard(cfg)); }
      catch { vision=false; } // A missing optional reader must not hide the text model.
    }
    lazy.set(entry.model, {
      model: entry.model, apiModelId: entry.model, label: entry.model_name || entry.model,
      aliases: [...new Set(aliases.filter(a => typeof a === 'string').map(a => a.trim()).filter(Boolean))],
      context: entry.context || cfg.context, vision,
    });
  }
  function lazyModels() {
    if (!snapshot.available) return [];
    const running = new Set([...instances.values()].filter(i => i.status === 'ready').map(i => i.model));
    return [...lazy.values()].filter(m => !running.has(m.model));
  }
  async function ensureLazyLoaded(model) {
    if (pendingLazy?.model === model) return pendingLazy.promise;
    const ready = [...instances.values()].find(i => i.model === model && i.status === 'ready');
    if (ready) return ready;
    if (closing || !lazy.has(model) || [...instances.values()].some(i => i.status !== 'error')) throw new Error('Automatic load unavailable.');
    const args = { model, multiple: true };
    validateOperation('load', args, { packaged, snapshot, componentKinds: COMPONENT_KINDS, engineRefusal });
    const promise = begin('load', job => loadEngine(job, args, true), { model }, { wait: true })
      .then(job => {
        if (job.state !== 'done' || !job.result?.instanceId) throw new Error('Automatic load failed.');
        return resolveInstance(job.result.instanceId);
      }).finally(() => { pendingLazy = null; });
    pendingLazy = { model, promise };
    return promise;
  }

  function installedInfo(info, catalog) {
    lazy.clear();
    if (!info) return info;
    let cachedRepo;
    const getRepo = () => (cachedRepo ??= repo());
    return {
      ...info,
      models: (info.models ?? []).map(entry => {
        const cfg = STRATA_CONFIG_FILE_RE.test(entry.config ?? '') ? readJson(entry.configPath ?? join(getRepo(), entry.config)) : {};
        updateLazy(entry, cfg);
        return {
          ...entry, ...(packaged ? { kv: savedKv(cfg, entry.model, catalog) } : {}),
          ...inspectInstalledEntry(entry, cfg, info, instances),
          diskBytes:entry.diskBytes??entry.disk_bytes??(entry.custom===true&&Number.isFinite(entry.custom_bytes)?entry.custom_bytes:undefined),
          contextChosen:cfg.ui_context_chosen===true,
          drafting:cfg.drafting??'auto',
        };
      }),
    };
  }

  async function controlTool(name) {
    if (name === 'strata_status') {
      repairAllControlPaths();
      const list = await control.installedModels({ installDir: installRoot() });
      packagedInstall = list.install_dir;
      const engine = await control.engine();
      const installer = await mcpCall('strata_status', { hardware: true }).catch(error => ({ error: error.message }));
      const models = mapPackagedStatusModels(list, installer);
      return {
        summary: engine.usable ? `Strata Control is ready; engine ${engine.engine.version} (${engine.engine.platform}-${engine.engine.backend}).` : (engine.notice ?? 'No engine for this PC was found.'),
        installDir: list.install_dir,
        engine: { usable: engine.usable, notice: engine.notice, wrongMake: engine.wrongMake === true, version: engine.engine?.version ?? null, backend: engine.backend, componentsDir: engine.components_dir, previous: engine.previous ?? null, pinned: engine.pinned ?? null, updateNotice: engine.update_notice ?? null, updateAvailable:engine.update_available??null, shapes:Array.isArray(engine.shapes)?engine.shapes.map(s=>({shape:s.shape,component:s.component,usable:s.usable===true,version:s.engine?.version??null,backend:s.engine?.backend??null,notice:s.notice??null})):[] },
        installed: { strata_folder: list.install_dir, data_folder: null, engine: engine.engine ? { version: engine.engine.version, backend: engine.engine.backend, folder: engine.engine.root } : { folder: null, version: null }, models, usage: installer.installed?.usage ?? null },
        hardware: buildHardwareSummary(installer),
        recommendation: installer.recommendation ?? null, installerError: installer.error ?? null, install: installer.install ?? null, running: null,
      };
    }
    throw new Error(`Strata Control has no ${name}.`);
  }
  async function tool(name, args = {}) { if (packaged && name === 'strata_status') return controlTool(name, args); return mcpCall(name, args); }

  const lifecycle = createJobLifecycle({
    packaged, control, jobs, instances, mcp, tool, emit, getState: state,
    invalidateDiskSpace, disconnect, resetLastRead: () => { lastRead = 0; },
    refresh, unload, setClosing: v => { closing = v; }, stopPoll, clearMcpIdle, jobStore,
  });
  const { begin, watchInstall, cancel, close } = lifecycle;

  async function refresh(force = false) {
    if (ready) await ready.catch(() => {});
    if (closing) return state();
    const maybeResumeAfterUpdate = () => {
      if (updateResumeTriggered || !existsSync(resumePath)) return false;
      if (!snapshot.available || instances.size || externalRunning().length || hasRunningJob()) return false;
      updateResumeTriggered = true;
      const snap = consumeUpdateResume();
      if (!snap) return false;
      updateLog(`resuming ${snap.instances.length} model(s) after update`);
      void reloadFromResumeSnapshot(snap).catch(() => {});
      return true;
    };
    const maybeAutoLoadLastModel = () => {
      if (maybeResumeAfterUpdate()) return true;
      if (autoLoadTriggered || preferences.autoLoadLastModel !== true) return false;
      const last = preferences.lastLoaded;
      if (!last?.model || !snapshot.available || instances.size || externalRunning().length || hasRunningJob()) return false;
      const installed = snapshot.installed?.models?.find(m => m.model === last.model && m.ready);
      if (!installed || engineRefusal(snapshot.catalog, last.model, snapshot.engineInfo)) return false;
      autoLoadTriggered = true;
      try { operation('load', { model: last.model, ...(last.resourceProfile ? { resourceProfile: last.resourceProfile } : {}), ...(last.vision ? { vision: last.vision } : {}) }); return true; } catch { return false; }
    };
    if (refreshing) return !force && snapshot.available ? state() : force ? refreshing.then(() => refresh(true)) : refreshing;
    if (!force && Date.now() - lastRead < 45000) return state();
    probeDrafting();
    refreshing = (async () => {
      try {
        const [catalog, status] = packaged
          ? await (async () => { const s = await tool('strata_status', { hardware: true }); const c = await tool('strata_models').catch(error => ({ families: [], contexts: [], recommendation: { family: null, model: null }, context_note: '', error: error.message })); return [c, s]; })()
          : await Promise.all([tool('strata_models'), tool('strata_status', { hardware: true })]);
        let visionReader = false;
        if (packaged) {
          try {
            let root = status.installed?.engine?.folder ?? '';
            if (!root) {
              const e = await control.engine();
              root = e?.engine?.root ?? (e?.engine?.exe ? dirname(e.engine.exe) : '');
            }
            visionReader = !!root && VISION_READER_BINS.some(n => existsSync(join(root, n)));
          } catch { visionReader = snapshot.visionReader === true; }
        }
        const markImages = c => markPictures(c, visionReader);
        const enrichedCatalog = markLocalFilesOnDisk(markEngine(packaged ? markImages(catalog) : catalog, status.engine), currentModelsFolder());
        snapshot = {
          available: true, repo: packaged ? status.installDir : repo(),
          version: packaged ? (control.version ?? null) : await executeCommand(spawnProcess, append, 'git', ['describe', '--tags', '--always'], repo()).then(s => s.trim()).catch(() => null),
          summary: status.summary, catalog: enrichedCatalog,
          engineInfo: { version: status.engine?.version ?? null, source: status.engine?.source ?? null },
          visionReader: packaged ? visionReader : true, installed: installedInfo(status.installed, catalog),
          hardware: status.hardware, error: null, install: status.install, external: status.running ?? null,
          ...(packaged ? { packaged: true, installDir: status.installDir, engine: status.engine, installerError: status.installerError } : {}),
        };
        lastRead = Date.now(); everRead = true; failedReads = 0;
        if (status.install?.running && !hasRunningJob()) begin('install', j => watchInstall(j, status.install));
        maybeAutoLoadLastModel();
      } catch (error) {
        failedReads++;
        snapshot = { ...snapshot, available: false, error: error?.message ?? String(error) };
        lastRead = !everRead && failedReads < READ_TRIES ? Date.now() - 45000 + RETRY_MS : Date.now();
      }
      emit();
      return state();
    })().finally(() => { refreshing = null; });
    const run = refreshing;
    if (!force && snapshot.available) { run.catch(() => {}); return state(); }
    return run;
  }

  function unloadsRunning(args) { return instances.size > 0 && args?.multiple !== true; }
  const { withPlanFile, controlDrafter, draftPlan } = createDraftingHelpers({
    directory, packaged, control, getSnapshot: () => snapshot, getDflash2Served: () => dflash2Served, unloadsRunning,
  });

  async function plan(args) {
    await refresh(); if (!snapshot.available) throw new Error(snapshot.error);
    args = await controlDrafter(args);
    const result = await tool('strata_install', installArgs(args, false));
    const choice=args.drafting??(dflash2Served===true?'auto':undefined);if(packaged&&typeof choice==='string'&&typeof control.draftingPlan==='function'){try{const size=snapshot.catalog?.families?.find(f=>f.family===args.family)?.sizes?.find(s=>s.model===args.model),here=snapshot.installed?.models?.find(m=>m.model===size?.id);const d=await control.draftingPlan({mode:choice,family:args.family??null,model:args.model??null,dataDir:here?.runDataFolder??snapshot.installed?.data_folder??null,...(unloadsRunning(args)?{unloading:true}:{})});if(d.needed||d.mtp_needed)return {...result,drafting:{needed:true,drafter:d.needed?'dflash2':'mtp',gb:d.needed?d.gb:d.mtp_gb,line:d.line,...(d.needed&&d.tuned===true?{tuned:true}:{})}};}catch{}}
    return result;
  }
  function installArgs(args,confirm){const custom=customLabel(args.custom_label);args={...args,custom_label:custom};if(args.drafter===undefined&&args.drafting!==undefined||args.drafter===undefined&&dflash2Served===true){const d=resolveDrafter(args.drafting,args.family,dflash2Served,dflash2Split);if(d==='dflash2')args={...args,drafter:'dflash2'};else if(d==='off'&&args.mtp===undefined)args={...args,mtp:'off'};}const size=snapshot.catalog?.families?.find(f=>f.family===args.family)?.sizes?.find(s=>s.model===args.model);const existing=custom?undefined:snapshot.installed?.models?.find(m=>m.model===size?.id);if(args.gguf_dir===undefined&&existing?.ownGgufDir)args={...args,gguf_dir:existing.ownGgufDir};if(args.gguf_dir===undefined&&!existing?.ready&&size?.local_files_path&&existsSync(size.local_files_path))args={...args,gguf_dir:size.local_files_path};const own=args.data_dir===undefined?existing?.runDataFolder:undefined;const data=own??nativeDataDirectory(ownFilesDataFolder(args.data_dir??(args.gguf_dir?undefined:existing?.dataFolder)??preferences.downloadDirectory??modelsDirectory?.(),args));if(data&&packaged&&!args.data_dir&&!own)rememberDataFolder(controlSettingsFile(),data);const picked={};for(let i=0;i<INSTALL_ALLOWED_KEYS.length;i++){const k=INSTALL_ALLOWED_KEYS[i];if(args[k]!==undefined)picked[k]=args[k];}if(custom&&args.custom_label!==undefined)picked.custom_label=args.custom_label;return {...(data?{data_dir:data}:{}),...picked,...(SINGLE_GPU_INDEX_RE.test(String(args.gpus??''))?{gpu:Number(args.gpus),gpus:undefined}:{}),...(packaged&&args.vision===undefined&&!isHy4Family(args.family)&&!isInklingFamily(args.family)?{vision:'no'}:{}),confirm};}

  function externalRunning() {
    if (!Array.isArray(snapshot.external) || !snapshot.external.length) return [];
    if (!instances.size) return snapshot.external.slice();
    const activePorts = new Set();
    for (const inst of instances.values()) activePorts.add(inst.port);
    return snapshot.external.filter(s => !activePorts.has(s.port));
  }

  async function install(job,args){
    if(ready)await ready.catch(()=>{});
    if(job.state!=='running')return;
    if(externalRunning().length)throw new Error('Stop the native server running outside this UI before preparing files.');
    if(busy(requests().filter(r=>instances.has(r.instanceId))))throw new Error('Finish or cancel requests before preparing model files.');
    for(const id of [...instances.keys()])await unload(id);
    if(job.state!=='running')return;
    args=await controlDrafter(args);if(job.state!=='running')return;
    job.engineAbort=new AbortController();
    const engineStep=!isHy4Family(args.family)&&!isInklingFamily(args.family)&&packaged&&typeof control.update==='function'?createEngineStep({control,signal:job.engineAbort.signal,onChange:()=>{if(job.rawResult)publish(job.rawResult);else emit();}}):null;
    const publish=r=>{job.rawResult=r;job.summary=r.summary;job.result=engineStep&&r.install?{...r,install:engineStep.merge(r.install)}:r;emit();};
    let engineTask=null;
    if(engineStep&&!(await control.engine().then(e=>!!e?.usable).catch(()=>false))){
      publish({summary:job.summary,install:{running:true,parts:[{kind:'model',name:'Model files',state:'waiting',done_gb:0,total_gb:0}]}});
      engineTask=engineStep.run();await engineTask;if(job.state!=='running')return;
    }
    let result;const startPromise=tool('strata_install',installArgs(args,true));mcp.setInstallStart(startPromise);try{result=await startPromise;}finally{mcp.setInstallStart(null);}
    publish(result);
    if(engineStep&&!engineTask)engineTask=engineStep.run();
    try{
      for(;;){
        if(job.state!=='running')return;
        await sleep(1500);
        if(job.state!=='running')return;
        result=await tool('strata_install');publish(result);
        if(result.install&&!result.install.running){
          if(result.install.exit_code!==0)throw new Error(result.install.error??result.summary);
          if(engineTask){job.summary='Model files are ready. Finishing the engine for this PC…';emit();await engineTask;publish(result);}
          await refresh(true);
          const customName=customLabel(args.custom_label),customRow=customName?(snapshot.installed?.models??[]).find(m=>m.custom&&(m.model===result.install.run_id||m.display_name===customName)):undefined,customId=customName?(typeof result.install.run_id==='string'&&result.install.run_id?result.install.run_id:customRow?.model):undefined;
          const note=engineStep?.summaryNote(),finalResult=engineStep?job.result:result;
          if(note)return {...finalResult,summary:note};
          if(args.contextChosen===true){try{const id=customId??((result.install.family??args.family??'qwen')==='qwen'?String(args.model).toLowerCase():`${args.family}-${String(args.model).toLowerCase()}`);rememberSetting(record(id).path,'ui_context_chosen',true);}catch{}}
          if(args.loadAfter){const model=customId??((result.install.family??args.family??'qwen')==='qwen'?String(args.model).toLowerCase():`${args.family}-${String(args.model).toLowerCase()}`);const gpusArr=Array.isArray(args.gpus)?args.gpus:typeof args.gpus==='string'?args.gpus.split(',').map(s=>s.trim()).filter(Boolean).map(Number).filter(Number.isInteger):args.gpu!==undefined&&args.gpu!==''&&Number.isInteger(Number(args.gpu))?[Number(args.gpu)]:undefined;return loadEngine(job,{model,firstLoad:true,multiple:!!args.multiple,resourceProfile:args.resourceProfile,vision:args.loadVision,...(args.visionUnavailable===true?{visionUnavailable:true}:{}),...(args.gpuRoles!==undefined?{gpuRoles:args.gpuRoles}:gpusArr?.length?{gpus:gpusArr}:{}),...(typeof args.drafting==='string'?{values:{drafting:args.drafting}}:{})});}
          return finalResult;
        }
      }
    }catch(error){if(engineTask&&job.state==='running')await engineTask;else job.engineAbort?.abort();throw error;}
  }
  function terminate(proc, signal = 'SIGTERM') { terminateProcess(proc, signal); }
  async function stopProcess(proc) { return stopProcessGracefully(proc); }

  async function removeModel(job, args) {
    if (!safeId(args.model)) throw new Error('Choose an installed model.');
    if (externalRunning().length) throw new Error('Stop the native server running outside this UI before deleting a model.');
    for (const instance of [...instances.values()].filter(i => i.model === args.model)) {
      if (busy(requests().filter(r => r.instanceId === instance.id))) throw new Error('Finish or cancel requests before deleting this model.');
      await unload(instance.id);
    }
    const customRow = (snapshot.installed?.models ?? []).find(m => m.model === args.model && m.custom === true);
    job.summary = customRow ? 'Removing from Strata…' : 'Deleting downloaded files…'; emit();
    const result = await tool('strata_remove', { model: args.model, confirm: true });
    if (result.failed?.length) throw new Error(`Some files could not be removed: ${result.failed.slice(0, 3).join('; ')}`);
    await refresh(true);
    const still = (result.plan?.remove ?? []).map(i => i.path).filter(p => { try { return existsSync(p); } catch { return false; } });
    if (still.length) throw new Error(`Some files could not be removed: ${still.slice(0, 3).map(p => basename(p)).join('; ')}`);
    return { summary: result.summary ?? (customRow ? 'Removed from Strata. Your model files were left in place.' : 'Deleted'), removed: result.plan?.gb ?? null };
  }

  function buildConfig(args, config, drafter = null) {
    const noReader=args.visionUnavailable===true;
    const vision=runtimeVision(config,noReader?'no':args.vision);
    const visionPreferences=args.vision!==undefined&&!noReader?{ui_vision_enabled:args.vision!=='no',ui_vision_device:args.vision==='no'?config.ui_vision_device??'yes':args.vision,ui_vision_chosen:true}:{};
    const values0 = args.values ?? {}, cleared = 'vram_reserve_mib' in values0 && (values0.vram_reserve_mib === null || values0.vram_reserve_mib === ''), base0 = cleared ? { ...config, vram_reserve_mib: undefined, [USER_KEY]: setUserFlag(config[USER_KEY], '--vram-reserve-mib', null) } : config;
    let mine = captureUserArgs(base0); const asked = cleared ? null : reserveChoice({ ...base0, [USER_KEY]: mine }, snapshot.hardware, values0).asked;
    if (asked !== null) mine = setUserFlag(mine, '--vram-reserve-mib', asked);
    const resources = args.resourceProfile ? resourceSettings({ ...base0, [USER_KEY]: mine, vision }, snapshot.hardware, args.resourceProfile, modelArena(args.model), values0) : null;
    const validated = validateNativeSettings(args.values ?? {});
    const cfg = { ...config, ...visionPreferences, ...(args.contextChosen===true?{ui_context_chosen:true}:{}), ...(resources ? { ...resources, ui_resource_profile: args.resourceProfile } : {}), host: '127.0.0.1', open_browser: false, ...validated, vision };
    if (Array.isArray(resources?.args) && Array.isArray(validated?.args)) {
      cfg.args = mergeUserArgs(resources.args, validated.args);
    }
    const nativeEp = isHy4(cfg)||isInkling(cfg);
    applyGpuSelection(cfg, args, config, snapshot, nativeEp);
    if (mine.length) { cfg.args = mergeUserArgs(cfg.args ?? [], mine); cfg[USER_KEY] = mine; } else delete cfg[USER_KEY];
    if((cfg.mtp===false||cfg.drafting==='off')&&Array.isArray(cfg.args))cfg.args=withoutDraftLayer(cfg.args);
    if (isHy4(cfg)) { if ((noReader || args.vision === 'no' || (args.vision === undefined && config.ui_vision_enabled === false)) && Array.isArray(cfg.args)) cfg.args = withoutHy4Vision(cfg.args); }
    else if (isInkling(cfg)) { if ((noReader || args.vision === 'no' || (args.vision === undefined && config.ui_vision_enabled === false)) && Array.isArray(cfg.args)) cfg.args = withoutInklingVision(cfg.args); }
    else if (!cfg.vision && Array.isArray(cfg.args)) cfg.args = withoutVisionFlag(cfg.args);
    const tail = finalizeLaunchConfig({ cfg, args, mine, nativeEp, packaged, repo, snapshot, hardwareProbe, drafter, ramReserve, promptCacheSpread });
    return { ...tail, resources, visionPreferences };
  }

  async function fetchAutoDrafter(job, args, configFile, drafts, { noSplit = false, after } = {}) {
    if(!packaged||typeof control.draftingFetch!=='function'||drafts?.needed!==true||!autoChoice(readJson(configFile).drafting))return false;
    job.engineAbort ??= new AbortController();
    try {
      if (job.state === 'running') { drafterDownloadStart(job, drafts); emit(); }
      const got = await withPlanFile(args, configFile, planFile => control.draftingFetch({ configPath: planFile, mode: 'auto', throttle: true, ...(noSplit ? { noSplit: true } : {}), ...(unloadsRunning(args) ? { unloading: true } : {}), signal: job.engineAbort.signal, onEvent: drafterProgress(job, emit) }));
      if (job.state === 'running' && after) { job.summary = after; job.details = undefined; emit(); }
      return got?.pack != null && got?.skipped !== true;
    } catch (error) { if (job.state === 'running') { job.drafterNote = error.message; if (after) { job.summary = after; job.details = undefined; } emit(); } return false; }
  }
  async function autoDrafterFor(job, model, after) {
    try { const { path } = recordFile(model), args = { model, multiple: true }, drafts = await draftPlan(args, path); return await fetchAutoDrafter(job, args, path, drafts, { after }); } catch { return false; }
  }
  async function installMtpLayer(job,args,config){
    const fam=snapshot.catalog?.families?.find(f=>f.sizes?.some(s=>s.id===args.model)),size=fam?.sizes?.find(s=>s.id===args.model);
    if(!fam||!size)return;
    job.summary='Downloading the MTP drafter…';emit();
    const native = argFlagValue(config.args, '--native');
    try{
      const ggufDir = mtpSourceDir(config, native);
      await install(job,{family:fam.family,model:size.model,drafter:'mtp',context:contextForDrafter(args.context,config),vision:args.vision??(config.vision?'yes':'no'),...(ggufDir?{gguf_dir:ggufDir}:{})});
      const layer = argFlagValue(config.args, '--mtp');
      if(layer&&!existsSync(join(layer,'experts.bin'))&&!existsSync(join(dirname(layer),'mtp-q2_0.gguf'))){if(job.state==='running'){job.drafterNote=MTP_OFFLINE_NOTE;emit();}return false;}
      return true;
    }catch{if(job.state==='running'){job.drafterNote='The MTP drafter could not be downloaded.';emit();}return false;}
  }
  async function prepareDrafter(job, args, cfg, configFile, drafts, { noSplit = false } = {}) {
    const asked = args.values?.drafting;
    if(asked!==undefined)rememberSetting(configFile,'drafting',asked===null||asked==='auto'?null:asked);
    if(!packaged||typeof control.draftingFetch!=='function'||asked===undefined||drafts?.needed!==true)return;
    const work = join(directory, 'native-instances'); mkdirSync(work, { recursive: true }); const probe = join(work, 'drafting-' + randomUUID() + '.json');
    try {
      writeFileSync(probe, JSON.stringify(cfg), { mode: 0o600 });
      job.engineAbort ??= new AbortController();
      if (job.state === 'running') { drafterDownloadStart(job, drafts); emit(); }
      const fetched = await control.draftingFetch({ configPath: probe, mode: cfg.drafting ?? 'auto', ...(noSplit ? { noSplit: true } : {}), ...(unloadsRunning(args) ? { unloading: true } : {}), signal: job.engineAbort.signal, onEvent: drafterProgress(job, emit) });
      if (job.state === 'running') { job.summary = 'Loading the model…'; job.details = undefined; emit(); }
      return fetched?.pack != null && fetched?.skipped !== true;
    }catch(error){if(job.state==='running'){job.drafterNote=error.message;job.summary=drafts.mtp_here===false?'The DFlash2 drafter could not be downloaded, so the model starts without a drafter. Loading the model…':'The DFlash2 drafter could not be downloaded. The model starts with the draft layer instead. Loading the model…';emit();}}
    finally { try { rmSync(probe, { force: true }); } catch {} }
  }
  async function noteDrafting(job,instance,key){ return readDraftingNote(fetcher, job, instance, key, SPLIT_FELL_BACK); }

  const { ensurePictures, picturesOnly } = createPicturesManager({
    packaged, control, repo, getSnapshot: () => snapshot, getPreferences: () => preferences,
    modelsDirectory, nativeDataDirectory, writeModelConfig, recordFile, checkedSettingsConfig,
    refresh, emit, append, PICTURES_WORDS, PLAIN_PICTURE_CODES,
  });

  async function loadEngine(job, args, onDemand = false) {
    repairAllControlPaths(); await refresh(true); if (job.state !== 'running') return;
    const { entry, path: configFile } = recordFile(args.model);
    if (entry.retired) throw new Error(entry.retired.refusal);
    let config = checkedSettingsConfig(readFileSync(configFile, 'utf8'));
    if (onDemand) await dropFailedInstances();
    if (onDemand && (config.lazy_load !== true || instances.size || !snapshot.available)) {
      throw new Error('Automatic load is no longer available.');
    }
    if (packaged && !isHy4(config) && !isInkling(config)) { const engine = await control.engine(); if (!engine.usable) throw new Error(ENGINE_NOT_RECOGNISED+(engine.notice ? ` ${engine.notice}` : '')); }
    if (!entry.ready) { const error = missingFilesError(args.model, entry.missing); append(args.model, error.details[0]); throw error; }
    if (externalRunning().length) throw new Error('A Strata server is already running outside this UI. Stop it before loading here, or connect its API in Settings → Models.');
    if (args.multiple && instances.size >= 8) throw new Error('Unload an instance before adding another. Up to eight native instances can run here.');
    let picturesNote = null;
    if (onDemand && entry.picturesMissing) args = { ...args, visionUnavailable: true };
    if (!onDemand) { const got = await ensurePictures(job, args, configFile, config, { missing: entry.picturesMissing === true }); if (job.state !== 'running') return; config = got.config; args = got.args; picturesNote = got.note; }
    let drafts = await draftPlan(args, configFile), noSplit = false;
    if(!onDemand&&drafts?.mtp_needed===true&&(args.values?.drafting!==undefined||(drafts.split===true||args.firstLoad===true)&&(config.drafting==null||String(config.drafting).toLowerCase()==='auto'))){
      await installMtpLayer(job, args, config); if (job.state !== 'running') return;
      await refresh(true); config = checkedSettingsConfig(readFileSync(recordFile(args.model).path, 'utf8')); drafts = await draftPlan(args, configFile);
      if (job.drafterNote === MTP_OFFLINE_NOTE && typeof drafts?.drafter === 'string' && drafts.drafter !== 'off') { job.drafterNote = undefined; emit(); }
      if (drafts?.split === true && drafts.mtp_needed === true) { noSplit = true; job.drafterNote = job.drafterNote ?? 'The MTP drafter could not be downloaded.'; job.summary = 'Loading the model…'; emit(); drafts = await draftPlan(args, configFile, { noSplit: true }); }
    }
    if(!onDemand&&args.values?.drafting===undefined&&drafts?.needed===true){const got=await fetchAutoDrafter(job,args,configFile,drafts,{noSplit,after:'Loading the model…'});if(job.state!=='running')return;if(got){drafts=await draftPlan(args,configFile,{noSplit}) ?? drafts;if(job.drafterNote===MTP_OFFLINE_NOTE){job.drafterNote=undefined;emit();}}}
    const { cfg, resources, visionPreferences, parallelChoice, parallelNote: chosenNote } = buildConfig(args, config, drafts?.choice === 'dflash2' && drafts.needed === true && args.values?.drafting === undefined ? 'mtp' : drafts?.choice ?? null);
    let parallelNote = chosenNote;
    const fetched = await prepareDrafter(job,args,cfg,configFile,drafts,{noSplit});
    if (job.state !== 'running') return;
    if (fetched) {
      drafts = await draftPlan(args, configFile, {noSplit}) ?? drafts;
      if (job.state !== 'running') return;
    }
    // The pack can arrive between identical loads (including via Terminal).
    // A missing->ready transition cannot be inferred from the config hash.
    const df2Plan = drafts && (drafts.drafter === 'dflash2' || drafts.choice === 'dflash2');
    const df2Ready = df2Plan && typeof drafts.needed === 'boolean' ? !drafts.needed : null;
    const slot = await prepareLoadSlot({ directory, packaged, repo, job, args, cfg, instances, defaultId, findFreePort, modelPort, beforeLoad: () => beforeLoad({ onDemand }), requests, unload, df2Ready });
    if (slot.alreadyReady) return slot.alreadyReady;
    if (slot.cancelled) return;
    const { id, apiModelId, fingerprint, wasDefault, key, work, configPath, py } = slot;
    const instance={id,apiModelId,fingerprint,df2Ready,loadArgs:normalizeLoadArgs(args,cfg.port),context:entry.context??0,aliases:cfg.aliases??[],arch:isHy4(cfg)?'hy4flash':isInkling(cfg)?'inkling2_loop':(cfg.arch==='plamo3'?'plamo3':(cfg.arch??null)),vision:isHy4(cfg)?!!hy4VisionShard(cfg):isInkling(cfg)?!!inklingVisionShard(cfg):!!cfg.vision,resourceProfile:cfg.ui_resource_profile??null,model:args.model,...(entry.custom===true?{custom:true}:{}),label:((entry.custom===true&&(entry.display_name||entry.model_name))||friendlyModelName(snapshot.catalog,args.model))??entry.model_name??args.model,port:cfg.port,gpus:Array.isArray(cfg.gpu)?cfg.gpu:cfg.gpu===undefined?[]:[cfg.gpu],status:'loading',phase:'loading',parallel:cfg.parallel??1,mcpServers:cfg.mcp_servers??cfg.mcpServers??{},mcpTimeoutS:cfg.mcp_timeout_s??null,key,configPath,loadedAt:new Date().toISOString(),metrics:null,error:null,...(picturesNote?{picturesNote}:{})};
    let sharedWith = null, sharedGpu = null;
    if (instance.gpus.length) {
      const myGpus = new Set(instance.gpus);
      for (const inst of instances.values()) {
        if (inst.id === id || inst.status === 'error' || inst.model === args.model) continue;
        const hit = inst.gpus.find(g => myGpus.has(g));
        if (hit !== undefined) { sharedWith = inst; sharedGpu = hit; break; }
      }
    }
    const sharedGpuLabel = Number.isFinite(Number(sharedGpu)) ? Number(sharedGpu) + 1 : sharedGpu;
    const sharedSentence = sharedWith ? `GPU ${sharedGpuLabel} is already used by ${sharedWith.label}, so this model did not fit there. Load it on another GPU, or unload ${sharedWith.label} first.` : null;
    let proc = null, retried = null, startWait = null, adopted = false;
    if (packaged) {
      const res = await startPackagedInstance({
        control, job, args: { ...args, _wasDefault: wasDefault }, cfg, config, entry, instance, id, work, configPath,
        drafts, noSplit, sharedSentence, parallelChoice, initialParallelNote: parallelNote,
        startWaitFor, startWaitCeiling, humanStartError, modelArena, getHardware: () => snapshot.hardware,
        instances, getDefaultId: () => defaultId, setDefaultId: v => { defaultId = v; }, emit, append,
      });
      startWait = res.startWait; retried = res.retried; adopted = res.adopted; parallelNote = res.parallelNote;
    } else {
      proc=spawnProcess(py,[join(repo(),'serve/server.py'),'--engine','strata','--config',configPath,'--port',String(cfg.port),'--host','127.0.0.1'],{cwd:repo(),detached:process.platform!=='win32',stdio:['ignore','pipe','pipe'],env:linuxRocmEnv(sourceServerEnvironment(), { backend: cfg.backend })});
      instances.set(id, instance); processes.set(id, proc); if (!defaultId || !args.multiple || wasDefault) defaultId = id;
      for (const stream of [proc.stdout, proc.stderr]) attachStreamLines(stream, lines => { lines.forEach(line => append(id, key ? line.replaceAll(key, '[redacted]') : line)); job.summary = lines.at(-1) ?? job.summary; emit(); });
      proc.on('error', error => { if (processes.get(id) === proc) processes.delete(id); instance.status = 'error'; instance.error = error.message; emit(); });
      proc.on('exit', code => { if (processes.get(id) === proc) processes.delete(id); if (instances.has(id) && instance.status !== 'unloading') { instance.status = 'error'; instance.error = `Engine stopped${code === null ? '' : ` (exit ${code})`}. Open diagnostics or reload.`; emit(); } });
      emit();
    }
    const outcome = await waitForHealthReady({ fetcher, control, instance, key, job, adopted, startWait, emit });
    if (outcome === 'ready') {
      instance.status='ready';instance.phase='idle';await noteDrafting(job,instance,key);
      const rolePatch = args.gpuRoles !== undefined ? { gpu: cfg.gpu, gpu_order: cfg.gpu_order, gpu_none: cfg.gpu_none, gpu_roles: cfg.gpu_roles, gpu_cards: cfg.gpu_cards, hip_ordinal: undefined, gpus_asked: true } : null;
      if(resources||rolePatch||args.vision!==undefined||args.contextChosen===true||JSON.stringify(cfg[USER_KEY]??null)!==JSON.stringify(config[USER_KEY]??null)){
        const modelPath = recordFile(args.model).path;
        writeModelConfig(modelPath,{...savedNow(modelPath,config),...(resources?{...resources,ui_resource_profile:args.resourceProfile}:{}),...(rolePatch??{}),...visionPreferences,...(args.contextChosen===true?{ui_context_chosen:true}:{}),...(cfg[USER_KEY]?{[USER_KEY]:cfg[USER_KEY]}:{})});
      }
      emit(); ensurePoll(); noteLastLoaded(args); instance.parallelNote = parallelNote;
      return { summary: retried ? `${instance.label} is ready, after a second try: ${retried.words}` : `${instance.label} is ready.${parallelNote ? ' ' + parallelNote : ''}${picturesNote ? ' ' + picturesNote : ''}`, instanceId: id };
    }
    if (outcome === 'cancelled') { await unload(id, true).catch(() => {}); return; }
    if (instance.profile) await control.stop(instance.profile).catch(() => {}); else { await stopProcess(proc); if (processes.get(id) === proc) processes.delete(id); }
    instance.status = 'error'; instance.error = 'Loading took more than five minutes. Check the engine log and free memory.'; throw new Error(instance.error);
  }

  async function restartStopped(job) {
    const offer = updater.getStoppedForUpdate(); if (!offer?.instances?.length) throw new Error('There is no stopped model to start again.');
    updater.clearStoppedForUpdate(); emit();
    const labels = [];
    for (const old of offer.instances) {
      const instance = { ...old, status: 'loading', phase: 'loading', error: null, metrics: null, loadedAt: new Date().toISOString() };
      instances.set(instance.id, instance); if (!defaultId || !instances.has(defaultId)) defaultId = instance.id; job.summary = `Starting ${instance.label}. Loading can take a few minutes.`; emit();
      await autoDrafterFor(job,instance.model,`Starting ${instance.label}. Loading can take a few minutes.`);
      let wait = 960; try { const { config, entry } = record(instance.model); wait = startWaitFor(config, entry, instance.model); } catch {}
      try {
        await control.start(instance.profile,{waitSeconds:wait});
        const outcome = await waitForHealthReady({ fetcher, control, instance, key: instance.key, job, emit });
        if (outcome !== 'ready') throw new Error('Loading took more than five minutes. Check the engine log and free memory.');
        instance.status = 'ready'; instance.phase = 'idle'; ensurePoll(); emit(); labels.push(instance.label);
      } catch (error) {
        await control.stop(instance.profile).catch(() => {});
        instance.status = 'error'; instance.error = humanStartError(error); emit();
        throw new Error(`${instance.label} did not start again. ${instance.error}`);
      }
    }
    return { summary: `${labels.join(' and ')} ${labels.length > 1 ? 'are' : 'is'} running again with the same settings.` };
  }

  function savedNow(path,fallback){try{return checkedSettingsConfig(readFileSync(path,'utf8'));}catch{return fallback;}}
  async function tune(job, args) {
    await refresh(true); if (job.state !== 'running') return;
    const chosen = record(args.model);
    const resourceFor = config => retiredDeepSeek(config) ? {} : resourceSettings(config, snapshot.hardware, args.profile, modelArena(args.model));
    resourceFor(chosen.config);
    if (!chosen.entry.ready) throw new Error('Prepare the model before tuning.');
    if (externalRunning().length) throw new Error('Stop the native server outside this UI before tuning.');
    if (busy(requests().filter(r => instances.has(r.instanceId)))) throw new Error('Finish requests before tuning.');
    for (const id of [...instances.keys()]) await unload(id);
    if (job.state !== 'running') return;
    const initialValues = resourceFor(chosen.config); writeModelConfig(chosen.path, { ...chosen.config, ...initialValues, ui_resource_profile: args.profile });
    if (args.calibrate !== false && state().capabilities.calibration) { job.summary = 'Measuring the best engine settings for this computer…'; emit(); await program(job, args); }
    if (job.state !== 'running') return;
    const current = record(args.model), applied = resourceFor(current.config);
    writeModelConfig(current.path, { ...current.config, ...applied, ui_resource_profile: args.profile });
    job.summary = 'Applying your resource preference and loading the model…'; emit();
    const loaded = await loadEngine(job, { model: args.model, multiple: false, vision:(isHy4(current.config)||isInkling(current.config)||current.config.vision)?args.vision:'no', ...(args.visionUnavailable === true ? { visionUnavailable: true } : {}) });
    if (job.state !== 'running' || !loaded?.instanceId) return;
    job.summary = 'Checking your model’s speed…'; emit();
    const measured = await benchmark(job, { instanceId: loaded.instanceId });
    return { ...loaded, ...measured, summary: 'Your model is tuned and ready.', profile: args.profile };
  }
  function tuneConfig(args) { const { config, entry } = record(args.model); if (!entry.ready) throw new Error('Prepare the model before tuning it.'); const { cfg } = buildConfig({ model: args.model, vision: args.vision, resourceProfile: args.resourceProfile, gpus: args.gpus, values: args.values }, config); return cfg; }
  async function tuneStatus(args) { await refresh(); return withTuneConfig(directory, tuneConfig(args), path => autotuner.status(path)); }
  async function tuneEffective(args) { await refresh(); return withTuneConfig(directory, tuneConfig(args), path => autotuner.effective(path)); }
  async function tuneOff(args) { await refresh(); return withTuneConfig(directory, tuneConfig(args), path => autotuner.off(path)); }
  async function autotune(job, args) {
    await refresh(true); if (job.state !== 'running') return;
    if (packaged) { const engine = await control.engine(); if (!engine.usable) throw new Error(ENGINE_NOT_RECOGNISED+(engine.notice ? ` ${engine.notice}` : '')); }
    const cfg = tuneConfig(args);
    if (externalRunning().length) throw new Error('Stop the native server running outside this UI before tuning.');
    if (busy(requests().filter(r => instances.has(r.instanceId)))) throw new Error('Finish requests before tuning.');
    await autoDrafterFor(job,args.model,'Finding the fastest settings for your PC…'); if (job.state !== 'running') return;
    for (const id of [...instances.keys()]) await unload(id);
    if (job.state !== 'running') return;
    job.summary = 'Finding the fastest settings for your PC…'; emit();
    return startAutotuneRun({ directory, autotuner, job, args, cfg, emit });
  }

  function operation(kind, args = {}) {
    validateOperation(kind, args, { packaged, snapshot, componentKinds: COMPONENT_KINDS, engineRefusal });
    const handlers = {
      install: job => install(job, args), load: job => loadEngine(job, args),
      pictures: job => picturesOnly(job, args), benchmark: job => benchmark(job, args),
      tune: job => tune(job, args), autotune: job => autotune(job, args), recheck: job => autotune(job, args),
      remove: job => removeModel(job, args), 'restart-models': job => restartStopped(job),
    };
    return begin(kind, job => (handlers[kind] ?? (j => program(j, args)))(job), { guided: args.guided === true, model: args.model, ...(args.family ? { family: args.family } : {}) });
  }

  const folderMgr = createModelsFolderManager({
    directory, packaged, control, repo, instances, jobs, currentModelsFolder, setDownloadDirectory,
    unload, begin, invalidateDiskSpace, resetLastRead: () => { lastRead = 0; }, refresh, emit,
  });
  const { planModelsFolder, startModelsFolder, interruptedMove, finishInterruptedMove, leaveInterruptedMove, localPreview } = folderMgr;

  const publicState = () => state();
  return {
    state: publicState, hasPendingResume: () => existsSync(resumePath), writeUpdateResume,
    ramReserve, saveRamReserve, modelPort, saveModelPort, promptCacheSpread, savePromptCacheSpread,
    autoLoad, saveAutoLoad, settingsHints, tuneStatus, tuneEffective, tuneOff,
    tunePresets: { list: () => autotuner.list(), action: (kind, id, extra) => autotuner.action(kind, id, extra), undoFor: async args => withTuneConfig(directory, tuneConfig(args), path => autotuner.undoFor(path)) },
    refresh, localPreview, configure, setDownloadDirectory, planModelsFolder, startModelsFolder, interruptedMove, finishInterruptedMove, leaveInterruptedMove,
    lazyModels, ensureLazyLoaded,
    async discoverLazyModels() {
      if (!everRead) await refresh();
      return lazyModels();
    },
    save(model, patch) {
      const result = save(model, patch);
      const { entry, config } = record(model);
      updateLazy(entry, config);
      return result;
    },
    plan, settings, settingsFile, openSettingsFile, operation, dismissRestart, cancel, unload, resolveInstance, poll,
    hasPollTimer: () => health.hasPollTimer(), hasMcpClient: () => mcp.hasMcpClient(),
    logs: readLogs, benchmarkReport: () => readJson(join(directory, 'native-benchmark.json'), null),
    dismissJob(id) {
      const job = jobs.get(id);
      if (!job) throw new Error('This operation is no longer listed.');
      if (job.state === 'running') throw new Error('Stop the operation before dismissing it.');
      if (!job.dismissed) { job.dismissed = true; emit(); }
      return publicState();
    },
    setDefault(id) { defaultId = resolveInstance(id).id; emit(); return publicState(); },
    hasLive: () => health.hasLive(), hasActiveWork: () => health.hasActiveWork(), readyInstances: () => health.readyInstances(),
    defaultInstanceId: () => defaultId, close,
  };
}
