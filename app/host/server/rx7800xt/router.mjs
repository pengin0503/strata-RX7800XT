/**
 * Loopback-only `/api/rx7800xt/*` router (Zone A).
 *
 * Core routes:
 *   - GET  /api/rx7800xt/health
 *   - GET  /api/rx7800xt/boot-check
 *   - GET  /api/rx7800xt/profiles
 *   - POST /api/rx7800xt/profiles
 * Lazy zero-VRAM feature endpoints:
 *   - GET  /api/rx7800xt/docs/status
 *   - POST /api/rx7800xt/docs/search
 *   - POST /api/rx7800xt/docs/read
 * Extended lazy-loaded routes (dynamic `import()` or DI loaders):
 *   - GET  /api/rx7800xt/telemetry         -> hwinfo-vsb.mjs (unified 6-field + camelCase)
 *   - GET  /api/rx7800xt/telemetry/events  -> SSE telemetry stream (?once=1 supported)
 *   - POST /api/rx7800xt/security/check    -> security/sandbox.mjs
 *   - POST /api/rx7800xt/vision/route      -> vision-router.mjs
 *   - GET  /api/rx7800xt/voice/status      -> voice-engine.mjs
 *   - POST /api/rx7800xt/voice/start       -> voice-engine.mjs (acquire + startListening)
 *   - POST /api/rx7800xt/voice/stop        -> voice-engine.mjs (unload)
 *   - POST /api/rx7800xt/voice/barge-in    -> voice-engine.mjs (bargeIn)
 *   - POST /api/rx7800xt/voice/speak       -> voice-engine.mjs (startSpeaking)
 *   - GET  /api/rx7800xt/voice/events      -> SSE voice state stream (?once=1 supported)
 *   - POST /api/rx7800xt/backup/plan       -> backup-power.mjs
 * Ultra optimization lazy-loaded routes (dynamic `import()` or DI loaders):
 *   - GET  /api/rx7800xt/ultra/telemetry   -> ultra-telemetry.mjs (unified 5-KPI payload)
 *   - POST /api/rx7800xt/prefix-cache/plan -> radix-prefix-cache.mjs (canonicalize + LCP plan)
 *   - GET  /api/rx7800xt/prefix-cache/stats -> radix-prefix-cache.mjs (hit-rate & snapshot stats)
 *   - GET  /api/rx7800xt/governor/status   -> multitask-governor.mjs (state & free-RAM headroom)
 *   - POST /api/rx7800xt/governor/evaluate -> multitask-governor.mjs (degradation/recovery plan)
 * Opt-in experimental flags & paired A/B benchmark routes:
 *   - GET  /api/rx7800xt/optin-flags      -> optin-control.mjs (specs, presets, flags, effectiveEnv)
 *   - POST /api/rx7800xt/optin-flags      -> optin-control.mjs (save flags/preset + optional reload)
 *   - POST /api/rx7800xt/optin-ab/run     -> optin-control.mjs (start paired A/B benchmark)
 *   - GET  /api/rx7800xt/optin-ab/status  -> optin-control.mjs (A/B benchmark async state)
 *   - POST /api/rx7800xt/optin-ab/apply-winners -> optin-control.mjs (persist A/B winners + optional reload)
 * 1-click optimized presets routes:
 *   - GET  /api/rx7800xt/optimized-presets             -> optimized-presets-store.mjs
 *   - POST /api/rx7800xt/optimized-presets/apply       -> optimized-presets-store.mjs (persist + optional reload)
 *   - POST /api/rx7800xt/optimized-presets/preview-cli -> optimized-presets-store.mjs (non-mutating CLI preview)
 * Linux-first ROCm 10.2 preflight & local model auto-discovery routes:
 *   - GET  /api/rx7800xt/linux-preflight               -> linux-rocm-preflight.mjs
 *   - GET  /api/rx7800xt/linux-models                  -> linux-model-discovery.mjs
 */
import { responseLifetime } from "../index-static.mjs";
import { desktopModelsAsync } from "../desktop-model-picker.mjs";
import {
  VRAM_CAP_MIB,
  RAM_HARD_CAP_GIB,
  checkMemoryCaps,
  createRamGuard,
} from './ram-guard.mjs';
import { createDocsPackEngine } from './docs-pack.mjs';
import { createSseHub, createSseStream } from './sse-guard.mjs';
import { RX7800XT_GSQ_RCO_PROFILES } from './gsq-rco-parity.mjs';
import { validateRx7800xtEnv } from './env-fingerprint.mjs';
import { vramCapMiBForProfile } from './vram-budget.mjs';
import { detectOsRuntimeProfile, reportingOsRuntimeProfile, buildDrawerOsSummary } from './os-runtime-profile.mjs';
import {
  OPTIN_FLAG_SPECS,
  OPTIN_PRESETS,
  resolveOptinStorePath,
  validateOptinFlags,
  loadOptinFlags,
  saveOptinFlags,
  normalizeOptinFlagsWithDefaults,
  createOptinAbRunner,
} from './optin-control.mjs';
import {
  createOptimizedPresetsStore,
  resolveOptimizedPresetsStorePath,
} from './optimized-presets-store.mjs';
import { collectLinuxRocmPreflight } from './linux-rocm-preflight.mjs';
import {
  getDefaultLinuxModelDirs,
  discoverLinuxModels,
  matchDiscoveredPathsForPreset,
} from './linux-model-discovery.mjs';
import { LINUX_ROCM_RX7800XT_DEFAULTS, linuxRocmCapEnv } from '../native-control-spawn.mjs';
import {
  runGuiFixTtm,
  runNativePicker,
  getAutostartStatus,
  setAutostartEnabled,
  openFolderInFileManager,
} from './linux-gui-actions.mjs';
import { createZeroCliJobRunner } from './zero-cli-job-runner.mjs';
import {
  buildZeroCliDoctorReport,
  runZeroCliAutoRepair,
  buildSanitizedSupportBundle,
} from './zero-cli-doctor.mjs';
import {
  createZeroCliSettingsStore,
  resolveZeroCliSettingsPath,
  inspectPatchFile,
} from './zero-cli-settings-store.mjs';

const LOOPBACK_ADDRS = new Set(['127.0.0.1', '::1', '::ffff:127.0.0.1', 'localhost']);
const DEFAULT_JPY_PER_KWH = 31;
const DEFAULT_MAX_BODY_BYTES = 1024 * 1024; // 1 MiB
const MAX_TELEMETRY_SSE_CLIENTS = 16;
const VOICE_EVENT_LOG_CAPACITY = 50;
const VOICE_RECENT_EVENTS_LIMIT = 10;
const JSON_RESPONSE_HEADERS = Object.freeze({
  'Content-Type': 'application/json; charset=utf-8',
  'Cache-Control': 'no-store',
});
const LINUX_ROCM_DEFAULT_ENTRIES = Object.freeze(Object.entries(LINUX_ROCM_RX7800XT_DEFAULTS));
const OPTIN_PRESET_KEYS = Object.freeze(Object.keys(OPTIN_PRESETS));
const EMPTY_OBJ = Object.freeze({});
const RESOLVED_EMPTY_OBJ = Promise.resolve(EMPTY_OBJ);
const EMPTY_SEARCH_PARAMS = new URLSearchParams();
const EMPTY_URL = Object.freeze({ search: '', searchParams: EMPTY_SEARCH_PARAMS });

function isLoopbackReq(req) {
  const headers = req?.headers;
  if (headers) {
    const fwd = headers['x-forwarded-for'] ?? headers['forwarded'];
    if (typeof fwd === 'string' && fwd.trim() !== '') return false;
  }
  const addr = req?.socket?.remoteAddress ?? req?.remoteAddress;
  return typeof addr === 'string' ? LOOPBACK_ADDRS.has(addr) : false;
}

function sendJson(res, status, payload) {
  if (!res || res.headersSent || res.writableEnded || res.destroyed) return;
  const body = JSON.stringify(payload);
  res.writeHead(status, JSON_RESPONSE_HEADERS);
  res.end(body);
}

function assertPlainJsonObject(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    const err = new Error('JSON body must be an object');
    err.code = 'INVALID_JSON_OBJECT';
    throw err;
  }
  return value;
}

async function readJsonBody(req, { maxBytes = DEFAULT_MAX_BODY_BYTES } = {}) {
  const contentLength = Number(req?.headers?.['content-length']);
  if (Number.isFinite(contentLength) && contentLength > maxBytes) {
    const err = new Error('Payload too large');
    err.code = 'PAYLOAD_TOO_LARGE';
    throw err;
  }
  if (req?.body !== undefined) {
    if (typeof req.body === 'string') {
      if (Buffer.byteLength(req.body, 'utf8') > maxBytes) {
        const err = new Error('Payload too large');
        err.code = 'PAYLOAD_TOO_LARGE';
        throw err;
      }
      const trimmed = req.body.trim();
      return trimmed ? assertPlainJsonObject(JSON.parse(trimmed)) : {};
    }
    return assertPlainJsonObject(req.body);
  }
  if (typeof req?.[Symbol.asyncIterator] !== 'function') {
    return {};
  }
  const chunks = [];
  let totalBytes = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : (typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : Buffer.from(chunk));
    totalBytes += buf.length;
    if (totalBytes > maxBytes) {
      const err = new Error('Payload too large');
      err.code = 'PAYLOAD_TOO_LARGE';
      throw err;
    }
    chunks.push(buf);
  }
  if (chunks.length === 0) return {};
  const raw = (chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, totalBytes)).toString('utf8').trim();
  return raw ? assertPlainJsonObject(JSON.parse(raw)) : {};
}

function trackEarlyDisconnect(req, res) {
  let disconnected = false;
  const mark = () => { disconnected = true; };
  req?.once?.("close", mark);
  req?.once?.("aborted", mark);
  res?.once?.("close", mark);
  return {
    get disconnected() {
      return disconnected || Boolean(req?.aborted || res?.writableEnded || res?.destroyed || res?.closed);
    },
    cleanup() {
      if (typeof req?.off === 'function') {
        req.off('close', mark);
        req.off('aborted', mark);
      } else if (typeof req?.removeListener === 'function') {
        req.removeListener('close', mark);
        req.removeListener('aborted', mark);
      }
      if (typeof res?.off === 'function') {
        res.off('close', mark);
      } else if (typeof res?.removeListener === 'function') {
        res.removeListener('close', mark);
      }
    },
  };
}

function parseOptionalNumber(value, fallback = null) {
  if (value === null || value === undefined || value === '') return fallback;
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function parseOptionalBoolean(value, fallback = undefined) {
  if (value === null || value === undefined || value === '') return fallback;
  if (typeof value === 'boolean') return value;
  const normalized = String(value).trim().toLowerCase();
  if (normalized === 'true' || normalized === '1') return true;
  if (normalized === 'false' || normalized === '0') return false;
  return fallback;
}

function createLazyModule(name, loaderFn) {
  let cachedPromise = null;
  return async function load() {
    if (!cachedPromise) {
      cachedPromise = Promise.resolve()
        .then(() => loaderFn())
        .catch(err => {
          cachedPromise = null;
          const wrapped = new Error(err instanceof Error ? err.message : String(err));
          wrapped.code = 'MODULE_UNAVAILABLE';
          wrapped.moduleName = name;
          throw wrapped;
        });
    }
    return cachedPromise;
  };
}

export function createRx7800xtRouter({
  env = process.env,
  platform = process.platform,
  ramGuard = createRamGuard(),
  docsEngine = createDocsPackEngine({ env }),
  healthProvider = null,
  profilesStore = null,
  telemetryProvider = null,
  adlxDxgiProvider = null,
  linuxTelemetryProvider = null,
  ultraTelemetryProvider = null,
  telemetryCacheTtlMs = null,
  tunerController = null,
  optinStorePath = null,
  optimizedPresetsStorePath = null,
  optimizedPresetsStore = null,
  linuxPreflightCollector = null,
  linuxModelDiscoverer = null,
  linuxModelDirsProvider = null,
  engineReloadHook = null,
  onEngineReload = null,
  optinAbRunner = null,
  workspaceRoot = process.cwd(),
  zeroCliSettingsPath = null,
  zeroCliSettingsStore = null,
  zeroCliJobRunner = null,
  autostartHomeDir = null,
  autostartDesktopPath = null,
  execFileImpl = null,
  spawnImpl = null,
  preflightFn = null,
  telemetryLoader = () => import('./hwinfo-vsb.mjs'),
  linuxTelemetryLoader = () => import('./linux-rocm-telemetry.mjs'),
  securityLoader = () => import('./security/sandbox.mjs'),
  visionLoader = () => import('./vision-router.mjs'),
  voiceLoader = () => import('./voice-engine.mjs'),
  backupLoader = () => import('./backup-power.mjs'),
  radixPrefixCacheLoader = () => import('./radix-prefix-cache.mjs'),
  multitaskGovernorLoader = () => import('./multitask-governor.mjs'),
  ultraTelemetryLoader = () => import('./ultra-telemetry.mjs'),
} = {}) {
  const runtimeProfile = reportingOsRuntimeProfile({ platform, env });
  const capMiB = runtimeProfile ? Math.min(VRAM_CAP_MIB, vramCapMiBForProfile(runtimeProfile, env)) : VRAM_CAP_MIB;
  const capGiB = capMiB / 1024;
  function boundedBudgetMiB(...limits) {
    let budget = capMiB;
    for (const limit of limits) {
      const n = parseOptionalNumber(limit);
      if (n >= 1) budget = Math.min(budget, n);
    }
    return budget;
  }
  const memProfiles = profilesStore ?? {
    activeId: 'balanced_40_40_20',
    mtpEnabled: true,
    mtpRefreshDate: '2026-12-07',
    profiles: [
      { id: 'balanced_40_40_20', name: 'バランス（40% JA / 40% Code / 20% 長文）', active: true },
      { id: 'vram_fast_256k', name: '256K VRAM高速（Block-GTQ 3.5b）', active: false },
      { id: 'max_ctx_1m', name: '1M 超長文（0-SSD）', active: false },
      ...RX7800XT_GSQ_RCO_PROFILES.map(p => ({ ...p })),
    ],
  };

  const loadTelemetry = createLazyModule('hwinfo-vsb', telemetryLoader);
  const loadLinuxTelemetry = createLazyModule('linux-rocm-telemetry', linuxTelemetryLoader);
  const loadSecurity = createLazyModule('security/sandbox', securityLoader);
  const loadVision = createLazyModule('vision-router', visionLoader);
  const loadVoice = createLazyModule('voice-engine', voiceLoader);
  const loadBackup = createLazyModule('backup-power', backupLoader);
  const loadRadixPrefixCache = createLazyModule('radix-prefix-cache', radixPrefixCacheLoader);
  const loadMultitaskGovernor = createLazyModule('multitask-governor', multitaskGovernorLoader);
  const loadUltraTelemetry = createLazyModule('ultra-telemetry', ultraTelemetryLoader);

  let voiceInstance = null;
  let prefixCacheInstance = null;
  let governorInstance = null;
  let linuxTelemetryReader = null;
  let inFlightHardwareTelemetry = null;
  let cachedHardwareTelemetry = null;
  let cachedHardwareTelemetryAt = 0;
  const hasCustomTelemetryProvider =
    typeof adlxDxgiProvider === 'function' ||
    typeof telemetryProvider === 'function' ||
    typeof linuxTelemetryProvider === 'function';
  const resolvedTelemetryCacheTtlMs =
    typeof telemetryCacheTtlMs === 'number' && Number.isFinite(telemetryCacheTtlMs) && telemetryCacheTtlMs >= 0
      ? telemetryCacheTtlMs
      : (hasCustomTelemetryProvider ? 0 : 500);

  // O(1) bounded ring buffer for voice events (eliminates O(N) Array.shift())
  const voiceEventRing = new Array(VOICE_EVENT_LOG_CAPACITY);
  let voiceEventHead = 0;
  let voiceEventCount = 0;
  const voiceSseHub = createSseHub();
  let activeTelemetrySseClients = 0;
  let tunerState = { running: false, minutes: 15, startedAt: null, stopRequested: false };
  const reloadHook = typeof engineReloadHook === 'function'
    ? engineReloadHook
    : (typeof onEngineReload === 'function' ? onEngineReload : null);
  let abRunnerInstance = optinAbRunner ?? null;
  let optimizedPresetsStoreInstance = optimizedPresetsStore ?? null;

  function currentOptinStorePath() {
    return optinStorePath ?? resolveOptinStorePath(env);
  }

  function getOptimizedPresetsStore() {
    if (!optimizedPresetsStoreInstance) {
      optimizedPresetsStoreInstance = createOptimizedPresetsStore({
        statePath: optimizedPresetsStorePath ?? resolveOptimizedPresetsStorePath(env),
      });
    }
    return optimizedPresetsStoreInstance;
  }

  async function triggerEngineReload(reason, flags) {
    if (typeof reloadHook === 'function') {
      try {
        const result = await reloadHook({ reason, flags });
        const reloaded = result?.reloaded !== false;
        const reloadNote = typeof result?.reloadNote === 'string'
          ? result.reloadNote
          : (typeof result?.note === 'string' ? result.note : 'Engine reload triggered.');
        return { reloaded, reloadNote };
      } catch (err) {
        return {
          reloaded: false,
          reloadNote: `Engine reload failed: ${err instanceof Error ? err.message : String(err)}`,
        };
      }
    }
    return {
      reloaded: false,
      reloadNote: 'No engine reload hook configured; restart or reload the active model to apply new flags.',
    };
  }

  function getOptinAbRunner() {
    if (!abRunnerInstance) {
      abRunnerInstance = createOptinAbRunner({
        repoRoot: workspaceRoot,
        storePath: optinStorePath,
        env,
        onReload: ({ reason, flags }) => triggerEngineReload(reason, flags),
      });
    }
    return abRunnerInstance;
  }

  function broadcastVoiceEvent(eventName, data) {
    const entry = { event: eventName, data, timestamp: new Date().toISOString() };
    const writeIdx = (voiceEventHead + voiceEventCount) % VOICE_EVENT_LOG_CAPACITY;
    voiceEventRing[writeIdx] = entry;
    if (voiceEventCount < VOICE_EVENT_LOG_CAPACITY) {
      voiceEventCount += 1;
    } else {
      voiceEventHead = (voiceEventHead + 1) % VOICE_EVENT_LOG_CAPACITY;
    }
    voiceSseHub.broadcast(eventName, entry);
  }

  function getRecentVoiceEvents(limit = VOICE_RECENT_EVENTS_LIMIT) {
    const count = Math.min(limit, voiceEventCount);
    if (count === 0) return [];
    const startOffset = voiceEventCount - count;
    const out = new Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = voiceEventRing[(voiceEventHead + startOffset + i) % VOICE_EVENT_LOG_CAPACITY];
    }
    return out;
  }

  async function ensureVoiceEngine() {
    const mod = await loadVoice();
    if (!voiceInstance && typeof mod.createVoiceEngine === 'function') {
      voiceInstance = mod.createVoiceEngine({
        ramGuard,
        onStateChange: (ev) => broadcastVoiceEvent('state', ev),
      });
    }
    return { mod, engine: voiceInstance };
  }

  async function ensurePrefixCache() {
    const mod = await loadRadixPrefixCache();
    if (!prefixCacheInstance) {
      if (typeof mod.createRadixPrefixCache === 'function') {
        prefixCacheInstance = mod.createRadixPrefixCache();
      } else if (typeof mod.RadixPrefixCache === 'function') {
        prefixCacheInstance = new mod.RadixPrefixCache();
      }
    }
    return { mod, cache: prefixCacheInstance };
  }

  async function ensureMultitaskGovernor() {
    const mod = await loadMultitaskGovernor();
    if (!governorInstance && typeof mod.createMultitaskGovernor === 'function') {
      governorInstance = mod.createMultitaskGovernor({
        vramCapGiB: capGiB,
        sampleMemoryFn: () => {
          const ram = ramGuard.status();
          const totalRamGiB = mod.TOTAL_DDR5_GIB ?? 32.0;
          const ramUsedGiB = Number.isFinite(Number(ram.usedGiB)) ? Number(ram.usedGiB) : 0;
          const freeRamGiB = Number(Math.max(0, totalRamGiB - ramUsedGiB).toFixed(2));
          return { totalRamGiB, ramUsedGiB, freeRamGiB };
        },
      });
    }
    return { mod, governor: governorInstance };
  }

  async function readHardwareTelemetryUncached() {
    if (typeof adlxDxgiProvider === 'function') {
      try {
        const adlx = await adlxDxgiProvider();
        if (adlx && typeof adlx === 'object') return { source: 'adlx+dxgi', sample: adlx };
      } catch {}
    }
    if (typeof telemetryProvider === 'function') {
      try {
        const hw = await telemetryProvider();
        if (hw && typeof hw === 'object') return { source: 'hwinfo64', sample: hw };
      } catch {}
    }
    if (typeof linuxTelemetryProvider === 'function' || platform === 'linux') {
      try {
        let snap;
        if (typeof linuxTelemetryProvider === 'function') {
          snap = await linuxTelemetryProvider();
        } else {
          const mod = await loadLinuxTelemetry();
          if (!linuxTelemetryReader && typeof mod.createLinuxRocmTelemetryReader === 'function') {
            linuxTelemetryReader = mod.createLinuxRocmTelemetryReader();
          }
          snap = linuxTelemetryReader && typeof linuxTelemetryReader.readSnapshot === 'function'
            ? await linuxTelemetryReader.readSnapshot()
            : await mod.readLinuxRocmTelemetry();
        }
        if (snap && typeof snap === 'object' && snap.source && snap.source !== 'unavailable') {
          const g = snap.gpu || {};
          return {
            source: snap.source.startsWith('linux-') ? snap.source : `linux-${snap.source}`,
            sample: {
              tbp_watts: g.powerW ?? snap.tbp_watts ?? null,
              t_mem_c: g.tMemC ?? snap.t_mem_c ?? null,
              t_junction_c: g.junctionTempC ?? snap.t_junction_c ?? null,
              t_edge_c: g.edgeTempC ?? snap.t_edge_c ?? null,
              vram_global_used_mib: g.vramUsedMiB ?? snap.vram_global_used_mib ?? null,
              dxgi_budget_mib: snap.vramCapMiB ?? g.vramCapMiB ?? snap.dxgi_budget_mib ?? capMiB,
              gpu_busy_percent: g.gpuBusyPercent ?? snap.gpu_busy_percent ?? null,
              sclk_mhz: g.sclkMhz ?? snap.sclk_mhz ?? null,
              session_jpy: snap.session_jpy ?? 0,
              ...(Array.isArray(snap.secondaryGpus) && snap.secondaryGpus.length > 0
                ? { secondary_gpus: snap.secondaryGpus, multi_gpu: snap.multiGpu ?? null }
                : {}),
            },
          };
        }
      } catch {}
    }
    return { source: 'unavailable', sample: {} };
  }

  async function readHardwareTelemetry() {
    if (
      resolvedTelemetryCacheTtlMs > 0 &&
      cachedHardwareTelemetry !== null &&
      (Date.now() - cachedHardwareTelemetryAt) < resolvedTelemetryCacheTtlMs
    ) {
      return cachedHardwareTelemetry;
    }
    if (inFlightHardwareTelemetry) return inFlightHardwareTelemetry;
    inFlightHardwareTelemetry = readHardwareTelemetryUncached()
      .then(result => {
        if (resolvedTelemetryCacheTtlMs > 0) {
          cachedHardwareTelemetry = result;
          cachedHardwareTelemetryAt = Date.now();
        }
        return result;
      })
      .finally(() => {
        inFlightHardwareTelemetry = null;
      });
    return inFlightHardwareTelemetry;
  }

  async function readBodyOr400(req, res) {
    try {
      return { ok: true, body: await readJsonBody(req) };
    } catch (err) {
      if (err?.code === 'PAYLOAD_TOO_LARGE') {
        sendJson(res, 413, { error: 'payload_too_large' });
      } else {
        sendJson(res, 400, { error: 'invalid_json' });
      }
      return { ok: false, body: null };
    }
  }

  // O(1) route dispatch tables (replaces linear if/else chain over 30 routes)
  let cachedZeroCliSettingsStore = zeroCliSettingsStore || null;
  function getZeroCliSettingsStore() {
    if (!cachedZeroCliSettingsStore) {
      const filePath = zeroCliSettingsPath || resolveZeroCliSettingsPath({ workspaceRoot, env });
      cachedZeroCliSettingsStore = createZeroCliSettingsStore({ filePath, workspaceRoot, env });
    }
    return cachedZeroCliSettingsStore;
  }

  let cachedZeroCliJobRunner = zeroCliJobRunner || null;
  function getZeroCliJobRunner() {
    if (!cachedZeroCliJobRunner) {
      cachedZeroCliJobRunner = createZeroCliJobRunner({
        workspaceRoot,
        ...(typeof spawnImpl === 'function' ? { spawnImpl } : {}),
      });
    }
    return cachedZeroCliJobRunner;
  }

  const effectivePreflightFn = typeof preflightFn === 'function'
    ? preflightFn
    : (typeof linuxPreflightCollector === 'function'
      ? linuxPreflightCollector
      : () => collectLinuxRocmPreflight({ env }));

  const getRoutes = new Map([
    ['/api/rx7800xt/health', async (_req, res) => {
      const ram = ramGuard.status();
      let base = {};
      if (typeof healthProvider === 'function') {
        try {
          const h = await healthProvider();
          if (h && typeof h === 'object') base = h;
        } catch {}
      }
      const detectedOs = detectOsRuntimeProfile({ platform, env });
      const osProfile = buildDrawerOsSummary(detectedOs);
      const vramUsedGib = parseOptionalNumber(base.vramUsedGib, 0);
      const requestedBudget = parseOptionalNumber(base.vramBudgetGib, capGiB);
      const vramBudgetGib = Math.min(capGiB, Math.max(0, requestedBudget));
      const caps = checkMemoryCaps({
        ramUsedGiB: ram.usedGiB,
        vramUsedGib,
        vramBudgetGib,
      });
      const derivedLevel = (caps.vramCapExceeded || caps.ramCapExceeded || ram.state === 'hard_refusal')
        ? 'RED'
        : (base.level ?? (ram.state === 'soft_pressure' ? 'YELLOW' : 'GREEN'));
      return sendJson(res, 200, {
        level: derivedLevel,
        osProfile,
        vramUsedGib,
        vramBudgetGib,
        vramCapExceeded: caps.vramCapExceeded,
        zeroSsdOk: base.zeroSsdOk ?? true,
        sdmaInflight: base.sdmaInflight ?? 0,
        tMemC: base.tMemC ?? null,
        jpyPer1MOut: base.jpyPer1MOut ?? null,
        ramUsedGib: ram.usedGiB,
        ramCapGib: RAM_HARD_CAP_GIB,
        ramCapExceeded: caps.ramCapExceeded,
        ramState: ram.state,
        updatedAt: new Date().toISOString(),
      });
    }],

    ['/api/rx7800xt/boot-check', async (_req, res) => {
      const gwTimeoutRaw = env.STRATA_GATEWAY_HEADERS_TIMEOUT_MS;
      const gwTimeoutNum = gwTimeoutRaw !== undefined && gwTimeoutRaw !== '' ? Number(gwTimeoutRaw) : null;
      const gwTimeoutOk = gwTimeoutNum === null || gwTimeoutNum === 0 || (Number.isFinite(gwTimeoutNum) && gwTimeoutNum >= 60_000);
      const osProfile = reportingOsRuntimeProfile({ platform, env });
      const expectedCapMib = osProfile ? osProfile.vramCapMiB : VRAM_CAP_MIB;
      const safeCapRaw = env.STRATA_HIP_SAFE_CAP_MIB;
      const safeCapTrimmed = safeCapRaw !== undefined && safeCapRaw !== null ? String(safeCapRaw).trim() : '';
      const safeCapNum = safeCapTrimmed !== '' ? Number(safeCapTrimmed) : null;
      const safeCapOk = safeCapNum === null || (Number.isFinite(safeCapNum) && safeCapNum > 0 && safeCapNum <= expectedCapMib);
      const envValidation = validateRx7800xtEnv(env, { platform });
      const items = [
        { id: 'gpu_max_hw_queues', label: 'GPU_MAX_HW_QUEUES unset', ok: !env.GPU_MAX_HW_QUEUES, detail: env.GPU_MAX_HW_QUEUES || 'UNSET' },
        { id: 'strata_rdna23_spec', label: 'STRATA_RDNA23_SPEC unset', ok: !env.STRATA_RDNA23_SPEC, detail: env.STRATA_RDNA23_SPEC || 'UNSET' },
        ...envValidation.checks,
        { id: 'strata_hc_q8', label: 'STRATA_HC_Q8=0 (#8345)', ok: env.STRATA_HC_Q8 === '0', detail: env.STRATA_HC_Q8 ?? '<unset>' },
        { id: 'strata_hip_safe_cap_mib', label: `STRATA_HIP_SAFE_CAP_MIB <= ${expectedCapMib}${osProfile ? ` (${osProfile.id})` : ''}`, ok: safeCapOk, detail: safeCapTrimmed !== '' ? safeCapTrimmed : `${expectedCapMib} (default)` },
        { id: 'strata_hip_vmm', label: 'STRATA_HIP_VMM!=1 (#8720)', ok: env.STRATA_HIP_VMM !== '1', detail: env.STRATA_HIP_VMM ?? '<default-off>' },
        { id: 'strata_no_qwen4_memory_guard', label: 'STRATA_NO_QWEN4_MEMORY_GUARD!=0 (#8676)', ok: env.STRATA_NO_QWEN4_MEMORY_GUARD !== '0', detail: env.STRATA_NO_QWEN4_MEMORY_GUARD ?? '<unset>' },
        { id: 'strata_gateway_headers_timeout_ms', label: 'STRATA_GATEWAY_HEADERS_TIMEOUT_MS >= 60s or 0 (#8711)', ok: gwTimeoutOk, detail: gwTimeoutRaw ?? '900000 (default)' },
      ];
      return sendJson(res, 200, {
        ok: items.every(i => i.ok),
        profileId: osProfile?.id ?? null,
        safeCapMib: expectedCapMib,
        items,
      });
    }],

    ['/api/rx7800xt/profiles', async (_req, res) => {
      return sendJson(res, 200, memProfiles);
    }],

    ['/api/rx7800xt/docs/status', async (_req, res) => {
      return sendJson(res, 200, await docsEngine.status());
    }],

    ['/api/rx7800xt/telemetry', async (_req, res, url) => {
      let mod;
      try {
        mod = await loadTelemetry();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'hwinfo-vsb', detail: err.message });
      }
      const { source, sample } = await readHardwareTelemetry();

      const hasQuery = url.search.length > 1;
      const q = hasQuery ? url.searchParams : null;
      const tMemC = hasQuery
        ? parseOptionalNumber(q.get('tMemC') ?? q.get('t_mem_c'), sample.tMemC ?? sample.t_mem_c ?? null)
        : (sample.tMemC ?? sample.t_mem_c ?? null);
      const consecutiveAmberSessions = Math.max(0, (hasQuery
        ? parseOptionalNumber(q.get('consecutiveAmberSessions'), sample.consecutiveAmberSessions ?? 0)
        : (sample.consecutiveAmberSessions ?? 0)) ?? 0);
      const gpuW = Math.max(0, (hasQuery
        ? parseOptionalNumber(q.get('gpuW') ?? q.get('tbp_watts'), sample.gpuW ?? sample.tbp_watts ?? 0)
        : (sample.gpuW ?? sample.tbp_watts ?? 0)) ?? 0);
      const cpuW = Math.max(0, (hasQuery
        ? parseOptionalNumber(q.get('cpuW'), sample.cpuW ?? 0)
        : (sample.cpuW ?? 0)) ?? 0);
      const decodeTokS = Math.max(0, (hasQuery
        ? parseOptionalNumber(q.get('decodeTokS') ?? q.get('tps'), sample.decodeTokS ?? sample.tps ?? 0)
        : (sample.decodeTokS ?? sample.tps ?? 0)) ?? 0);
      const rawJpy = hasQuery
        ? parseOptionalNumber(q.get('jpyPerKwh') ?? q.get('yenPerKwh'), sample.jpyPerKwh ?? DEFAULT_JPY_PER_KWH)
        : (sample.jpyPerKwh ?? DEFAULT_JPY_PER_KWH);
      const jpyPerKwh = rawJpy !== null && rawJpy >= 0 ? rawJpy : DEFAULT_JPY_PER_KWH;

      const [tmemLadder, power] = await Promise.all([
        mod.evaluateTmemLadder(tMemC, consecutiveAmberSessions),
        mod.computeJpyPer1MOut({ gpuW, cpuW, decodeTokS, jpyPerKwh }),
      ]);
      const unified = typeof mod.normalizeTelemetrySnapshot === 'function'
        ? mod.normalizeTelemetrySnapshot(
            {
              ...sample,
              tbp_watts: sample.tbp_watts ?? (gpuW > 0 ? gpuW : sample.gpuW ?? null),
              t_mem_c: tMemC,
              consecutiveAmberSessions,
            },
            { source, sessionJpy: sample.session_jpy ?? sample.sessionJpy ?? 0 },
          )
        : {
            source,
            tbp_watts: gpuW,
            t_mem_c: tMemC,
            vram_global_used_mib: sample.vram_global_used_mib ?? null,
            dxgi_budget_mib: sample.dxgi_budget_mib ?? VRAM_CAP_MIB,
            ladder_state: tmemLadder?.level ?? 'UNKNOWN',
            session_jpy: sample.session_jpy ?? 0,
          };

      const clampedBudgetMib = Math.max(0, Math.min(capMiB, parseOptionalNumber(unified.dxgi_budget_mib, capMiB)));
      const usedMibNum = Number(unified.vram_global_used_mib);
      const vramCapExceeded = unified.vram_global_used_mib !== null &&
        unified.vram_global_used_mib !== undefined &&
        Number.isFinite(usedMibNum) &&
        usedMibNum > clampedBudgetMib;

      return sendJson(res, 200, {
        ok: true,
        source: unified.source,
        tbp_watts: unified.tbp_watts,
        t_mem_c: unified.t_mem_c,
        t_junction_c: unified.t_junction_c ?? null,
        t_edge_c: unified.t_edge_c ?? null,
        gpu_temp_c: unified.gpu_temp_c ?? null,
        vram_global_used_mib: unified.vram_global_used_mib,
        dxgi_budget_mib: clampedBudgetMib,
        vramCapExceeded,
        ladder_state: unified.ladder_state,
        session_jpy: unified.session_jpy,
        tMemC,
        tmemLadder,
        power: { gpuW, cpuW, decodeTokS, jpyPerKwh, ...power },
        jpyPer1MOut: power?.jpyPer1MOut ?? null,
        ...(Array.isArray(sample.secondary_gpus) && sample.secondary_gpus.length > 0
          ? { secondary_gpus: sample.secondary_gpus, multi_gpu: sample.multi_gpu ?? null }
          : {}),
        updatedAt: new Date().toISOString(),
      });
    }],

    ['/api/rx7800xt/telemetry/events', async (req, res, url) => {
      const early = trackEarlyDisconnect(req, res);
      let mod;
      try {
        mod = await loadTelemetry();
      } catch (err) {
        early.cleanup();
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'hwinfo-vsb', detail: err.message });
      }
      if (early.disconnected) {
        early.cleanup();
        return;
      }
      const sampleTelemetry = async () => {
        const { source, sample } = await readHardwareTelemetry();
        const tMemC = sample.tMemC ?? sample.t_mem_c ?? null;
        const tmemLadder = await mod.evaluateTmemLadder(tMemC, sample.consecutiveAmberSessions ?? 0);
        if (typeof mod.normalizeTelemetrySnapshot === 'function') {
          const normalized = await mod.normalizeTelemetrySnapshot(
            { ...sample, t_mem_c: tMemC, consecutiveAmberSessions: sample.consecutiveAmberSessions ?? 0 },
            { source, sessionJpy: sample.session_jpy ?? sample.sessionJpy ?? 0 },
          );
          return { ...normalized, dxgi_budget_mib: Math.min(capMiB, normalized.dxgi_budget_mib ?? capMiB) };
        }
        return {
          source,
          tbp_watts: sample.tbp_watts ?? null,
          t_mem_c: tMemC,
          vram_global_used_mib: sample.vram_global_used_mib ?? null,
          dxgi_budget_mib: Math.max(0, Math.min(capMiB, parseOptionalNumber(sample.dxgi_budget_mib, capMiB))),
          ladder_state: tmemLadder?.level ?? 'UNKNOWN',
          session_jpy: sample.session_jpy ?? 0,
        };
      };
      if (activeTelemetrySseClients >= MAX_TELEMETRY_SSE_CLIENTS) {
        early.cleanup();
        return sendJson(res, 429, { error: 'too_many_sse_clients', max: MAX_TELEMETRY_SSE_CLIENTS });
      }
      const stream = createSseStream(req, res);
      early.cleanup();
      if (stream.closed) return;
      activeTelemetrySseClients += 1;
      let sseReleased = false;
      let timer = null;
      const releaseSseClient = () => {
        if (timer !== null) {
          clearInterval(timer);
          timer = null;
        }
        if (sseReleased) return;
        sseReleased = true;
        if (typeof res.off === 'function') {
          res.off('close', releaseSseClient);
        } else {
          res.removeListener?.('close', releaseSseClient);
        }
        activeTelemetrySseClients = Math.max(0, activeTelemetrySseClients - 1);
      };
      if (stream.signal.aborted) {
        releaseSseClient();
        return;
      }
      stream.signal.addEventListener('abort', releaseSseClient, { once: true });
      res.once?.('close', releaseSseClient);
      if (url.searchParams.get('once') === '1') {
        try {
          const snap = await sampleTelemetry();
          if (!stream.closed) stream.end('telemetry', snap);
        } catch {
          stream.close('telemetry_error');
        } finally {
          releaseSseClient();
        }
        return;
      }
      try {
        const initialSnap = await sampleTelemetry();
        if (stream.closed || stream.signal.aborted) { releaseSseClient(); return; }
        stream.send('telemetry', initialSnap);
      } catch {
        stream.close('telemetry_error');
        releaseSseClient();
        return;
      }
      if (stream.closed || stream.signal.aborted) { releaseSseClient(); return; }

      const intervalMs = Math.max(250, Math.min(60_000, parseOptionalNumber(url.searchParams.get('intervalMs'), 1000)));
      let inFlight = false;
      timer = setInterval(async () => {
        if (stream.closed || stream.signal.aborted) { releaseSseClient(); return; }
        if (inFlight) return;
        inFlight = true;
        try {
          const snap = await sampleTelemetry();
          if (!stream.closed) stream.send('telemetry', snap);
        } catch {
          stream.close('telemetry_error');
          releaseSseClient();
        } finally {
          inFlight = false;
        }
      }, intervalMs);
      timer.unref?.();
      if (stream.closed || stream.signal.aborted) releaseSseClient();
      return;
    }],

    ['/api/rx7800xt/ultra/telemetry', async (_req, res, url) => {
      let mod;
      try {
        mod = await loadUltraTelemetry();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'ultra-telemetry', detail: err.message });
      }
      if (typeof mod.evaluateUltraTelemetry !== 'function') {
        return sendJson(res, 503, { error: 'module_unavailable', module: 'ultra-telemetry', detail: 'evaluateUltraTelemetry() export not found' });
      }

      const [
        providerSample,
        { source: hwSource, sample: hwSample },
        healthSample,
        governorSnapshot,
        prefixCacheMetrics,
      ] = await Promise.all([
        typeof ultraTelemetryProvider === 'function'
          ? Promise.resolve().then(() => ultraTelemetryProvider()).then(p => (p && typeof p === 'object' ? p : EMPTY_OBJ)).catch(() => EMPTY_OBJ)
          : RESOLVED_EMPTY_OBJ,
        readHardwareTelemetry(),
        typeof healthProvider === 'function'
          ? Promise.resolve().then(() => healthProvider()).then(h => (h && typeof h === 'object' ? h : EMPTY_OBJ)).catch(() => EMPTY_OBJ)
          : RESOLVED_EMPTY_OBJ,
        ensureMultitaskGovernor()
          .then(({ governor }) => (governor && typeof governor.getSnapshot === 'function' ? governor.getSnapshot() : null))
          .catch(() => null),
        ensurePrefixCache()
          .then(({ cache }) => (cache && typeof cache.getMetrics === 'function' ? cache.getMetrics() : null))
          .catch(() => null),
      ]);

      const ram = ramGuard.status();

      const hasQuery = url.search.length > 1;
      const q = hasQuery ? url.searchParams : null;
      const qNum = (k1, k2, fallback) =>
        hasQuery ? parseOptionalNumber(q.get(k1) ?? (k2 ? q.get(k2) : null), fallback) : fallback;
      const qBool = (k, fallback) => (hasQuery ? parseOptionalBoolean(q.get(k), fallback) : fallback);

      const totalRamGib = qNum(
        'totalRamGib',
        'totalRamGiB',
        providerSample.totalRamGib ?? providerSample.hostRamHeadroom?.totalRamGib ?? mod.KPI_TARGETS?.HOST_RAM_TOTAL_GIB ?? 32.0,
      );
      const usedRamGib = qNum(
        'usedRamGib',
        'ramUsedGiB',
        providerSample.usedRamGib ?? providerSample.hostRamHeadroom?.usedRamGib ?? ram.usedGiB,
      );
      const fallbackFreeRamGib = Number.isFinite(totalRamGib) && Number.isFinite(usedRamGib)
        ? Number(Math.max(0, totalRamGib - usedRamGib).toFixed(2))
        : null;
      const freeRamGib = qNum(
        'freeRamGib',
        'freeRamGiB',
        providerSample.freeRamGib ?? providerSample.hostRamHeadroom?.freeRamGib ?? fallbackFreeRamGib,
      );

      const cacheHasSamples = prefixCacheMetrics && prefixCacheMetrics.requestsProcessed > 0;
      const rawMissReason = hasQuery ? (q.get('missReasons') ?? q.get('missReason')) : null;
      const missReasons = rawMissReason !== null
        ? (rawMissReason.includes(',') ? rawMissReason.split(',').map(s => s.trim()).filter(Boolean) : rawMissReason)
        : (providerSample.missReasons ?? providerSample.missReason ?? providerSample.cacheHit?.missReasons);

      const mergedSample = {
        ...providerSample,
        context: {
          ...(providerSample.context && typeof providerSample.context === 'object' ? providerSample.context : EMPTY_OBJ),
          configuredCtxTokens: qNum(
            'configuredCtxTokens',
            'ctxTokens',
            providerSample.context?.configuredCtxTokens ?? providerSample.configuredCtxTokens ?? providerSample.ctxTokens ?? null,
          ),
          activeCtxTokens: qNum(
            'activeCtxTokens',
            null,
            providerSample.context?.activeCtxTokens ?? providerSample.activeCtxTokens ?? null,
          ),
          targetCtxTokens: qNum(
            'targetCtxTokens',
            null,
            providerSample.context?.targetCtxTokens ?? providerSample.targetCtxTokens ?? null,
          ),
          ssdWriteBytes: qNum(
            'ssdWriteBytes',
            null,
            providerSample.context?.ssdWriteBytes ?? providerSample.ssdWriteBytes ?? 0,
          ),
          ssdSpillEvents: qNum(
            'ssdSpillEvents',
            null,
            providerSample.context?.ssdSpillEvents ?? providerSample.ssdSpillEvents ?? 0,
          ),
          pagefileSpillMib: qNum(
            'pagefileSpillMib',
            null,
            providerSample.context?.pagefileSpillMib ?? providerSample.pagefileSpillMib ?? 0,
          ),
          zeroSsdMaintained: qBool(
            'zeroSsdMaintained',
            providerSample.context?.zeroSsdMaintained ?? providerSample.zeroSsdMaintained ?? healthSample.zeroSsdOk,
          ),
          ssdSwapActive: qBool(
            'ssdSwapActive',
            providerSample.context?.ssdSwapActive ?? providerSample.ssdSwapActive,
          ),
        },
        cacheHit: {
          ...(providerSample.cacheHit && typeof providerSample.cacheHit === 'object' ? providerSample.cacheHit : EMPTY_OBJ),
          totalPromptTokens: qNum(
            'totalPromptTokens',
            null,
            providerSample.cacheHit?.totalPromptTokens ?? providerSample.totalPromptTokens ?? (cacheHasSamples ? prefixCacheMetrics.totalPromptTokens : null),
          ),
          lcpMatchedTokens: qNum(
            'lcpMatchedTokens',
            null,
            providerSample.cacheHit?.lcpMatchedTokens ?? providerSample.lcpMatchedTokens ?? (cacheHasSamples ? prefixCacheMetrics.totalMatchedTokens : null),
          ),
          ...(missReasons !== undefined ? { missReasons } : EMPTY_OBJ),
        },
        thinkingReduction: {
          ...(providerSample.thinkingReduction && typeof providerSample.thinkingReduction === 'object' ? providerSample.thinkingReduction : EMPTY_OBJ),
          baselineThinkingTokens: qNum(
            'baselineThinkingTokens',
            null,
            providerSample.thinkingReduction?.baselineThinkingTokens ?? providerSample.baselineThinkingTokens ?? null,
          ),
          actualThinkingTokens: qNum(
            'actualThinkingTokens',
            null,
            providerSample.thinkingReduction?.actualThinkingTokens ?? providerSample.actualThinkingTokens ?? null,
          ),
          nrpSavedTokens: qNum(
            'nrpSavedTokens',
            null,
            providerSample.thinkingReduction?.nrpSavedTokens ?? providerSample.nrpSavedTokens ?? null,
          ),
          earlyExitCount: qNum(
            'earlyExitCount',
            null,
            providerSample.thinkingReduction?.earlyExitCount ?? providerSample.earlyExitCount ?? 0,
          ),
          qualityAlerts: qNum(
            'qualityAlerts',
            null,
            providerSample.thinkingReduction?.qualityAlerts ?? providerSample.qualityAlerts ?? 0,
          ),
        },
        vramPacking: {
          ...(providerSample.vramPacking && typeof providerSample.vramPacking === 'object' ? providerSample.vramPacking : EMPTY_OBJ),
          vramUsedMib: qNum(
            'vramUsedMib',
            'vram_global_used_mib',
            providerSample.vramPacking?.vramUsedMib ?? providerSample.vramUsedMib ?? hwSample.vram_global_used_mib ?? null,
          ),
          vramUsedGib: qNum(
            'vramUsedGib',
            null,
            providerSample.vramPacking?.vramUsedGib ?? providerSample.vramUsedGib ?? healthSample.vramUsedGib ?? null,
          ),
          vramCapMib: boundedBudgetMiB(
            hwSample.dxgi_budget_mib,
            providerSample.vramPacking?.vramCapMib ?? providerSample.vramCapMib,
            qNum('vramCapMib', 'dxgi_budget_mib', capMiB),
          ),
          residentExperts: qNum(
            'residentExperts',
            null,
            providerSample.vramPacking?.residentExperts ?? providerSample.residentExperts ?? null,
          ),
          totalExperts: qNum(
            'totalExperts',
            null,
            providerSample.vramPacking?.totalExperts ?? providerSample.totalExperts ?? null,
          ),
          expertResidencyRate: qNum(
            'expertResidencyRate',
            null,
            providerSample.vramPacking?.expertResidencyRate ?? providerSample.expertResidencyRate ?? null,
          ),
          expertResidencyPct: qNum(
            'expertResidencyPct',
            null,
            providerSample.vramPacking?.expertResidencyPct ?? providerSample.expertResidencyPct ?? null,
          ),
          ...(Array.isArray(hwSample.secondary_gpus) && hwSample.secondary_gpus.length > 0
            ? { secondaryGpus: hwSample.secondary_gpus }
            : EMPTY_OBJ),
        },
        hostRamHeadroom: {
          ...(providerSample.hostRamHeadroom && typeof providerSample.hostRamHeadroom === 'object' ? providerSample.hostRamHeadroom : EMPTY_OBJ),
          totalRamGib,
          usedRamGib,
          freeRamGib,
        },
      };

      const evaluated = await mod.evaluateUltraTelemetry(mergedSample);
      return sendJson(res, 200, {
        ok: true,
        ...evaluated,
        sources: {
          ramGuard: {
            usedGiB: ram.usedGiB,
            state: ram.state,
          },
          governor: governorSnapshot,
          prefixCache: prefixCacheMetrics
            ? {
                requestsProcessed: prefixCacheMetrics.requestsProcessed,
                totalPromptTokens: prefixCacheMetrics.totalPromptTokens,
                totalMatchedTokens: prefixCacheMetrics.totalMatchedTokens,
                tokenCacheHitRate: prefixCacheMetrics.tokenCacheHitRate,
                reusablePrefixHitRate: prefixCacheMetrics.reusablePrefixHitRate,
                cacheBustCount: prefixCacheMetrics.cacheBustCount,
                snap: prefixCacheMetrics.snap,
              }
            : null,
          telemetrySource: hwSource,
          ...(hwSample.multi_gpu ? { multiGpu: hwSample.multi_gpu } : {}),
        },
      });
    }],

    ['/api/rx7800xt/prefix-cache/stats', async (_req, res) => {
      let cache;
      try {
        ({ cache } = await ensurePrefixCache());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'radix-prefix-cache', detail: err.message });
      }
      if (!cache || typeof cache.getMetrics !== 'function') {
        return sendJson(res, 503, { error: 'module_unavailable', module: 'radix-prefix-cache', detail: 'getMetrics() export not found' });
      }
      const metrics = cache.getMetrics();
      return sendJson(res, 200, {
        ok: true,
        ...metrics,
        updatedAt: new Date().toISOString(),
      });
    }],

    ['/api/rx7800xt/governor/status', async (_req, res, url) => {
      let mod;
      let governor;
      try {
        ({ mod, governor } = await ensureMultitaskGovernor());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'multitask-governor', detail: err.message });
      }
      if (!governor || typeof governor.getSnapshot !== 'function') {
        return sendJson(res, 503, { error: 'module_unavailable', module: 'multitask-governor', detail: 'getSnapshot() export not found' });
      }

      const snapshot = governor.getSnapshot();
      const ram = ramGuard.status();
      const totalRamGiB = mod.TOTAL_DDR5_GIB ?? 32.0;
      const ramUsedGiB = Number.isFinite(Number(ram.usedGiB)) ? Number(ram.usedGiB) : 0;
      const freeRamGiB = Number(Math.max(0, totalRamGiB - ramUsedGiB).toFixed(2));
      const defaultReserveGiB = mod.DEFAULT_RESERVED_FREE_RAM_GIB ?? 6.5;
      const heavyDevReserveGiB = mod.HEAVY_DEV_RESERVED_FREE_RAM_GIB ?? 8.5;
      const profileParam = url.searchParams.get('profile') ?? 'auto';
      const reserveInfo = typeof mod.resolveReservedFreeRamGiB === 'function'
        ? mod.resolveReservedFreeRamGiB({ profile: profileParam })
        : { mode: 'default', reservedFreeRamGiB: defaultReserveGiB };
      const headroomGiB = Number((freeRamGiB - reserveInfo.reservedFreeRamGiB).toFixed(2));

      return sendJson(res, 200, {
        ok: true,
        ...snapshot,
        totalRamGiB,
        ramUsedGiB,
        freeRamGiB,
        ramState: ram.state,
        reserveMode: reserveInfo.mode,
        reservedFreeRamGiB: reserveInfo.reservedFreeRamGiB,
        defaultReservedFreeRamGiB: defaultReserveGiB,
        heavyDevReservedFreeRamGiB: heavyDevReserveGiB,
        headroomGiB,
        vramCapGiB: capGiB,
        updatedAt: new Date().toISOString(),
      });
    }],

    ['/api/rx7800xt/voice/status', async (_req, res) => {
      let mod;
      let engine;
      try {
        ({ mod, engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      let voiceStatus;
      if (typeof mod.status === 'function') {
        voiceStatus = await mod.status();
      } else if (engine && typeof engine.status === 'function') {
        voiceStatus = await engine.status();
      } else {
        return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine', detail: 'status() export not found' });
      }
      const onnxOptions = mod.VOICE_ONNX_SESSION_OPTIONS ?? voiceStatus?.onnxOptions ?? null;
      return sendJson(res, 200, {
        ok: true,
        ...(voiceStatus && typeof voiceStatus === 'object' ? voiceStatus : { status: voiceStatus }),
        VOICE_ONNX_SESSION_OPTIONS: onnxOptions,
      });
    }],

    ['/api/rx7800xt/voice/events', async (req, res, url) => {
      const early = trackEarlyDisconnect(req, res);
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        early.cleanup();
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (early.disconnected) {
        early.cleanup();
        return;
      }
      early.cleanup();
      const snapshot = engine ? engine.status() : { state: 'unloaded' };
      const payload = { status: snapshot, recentEvents: getRecentVoiceEvents() };
      if (url.searchParams.get('once') === '1') {
        const stream = createSseStream(req, res);
        stream.end('snapshot', payload);
        return;
      }
      const stream = voiceSseHub.subscribe(req, res);
      if (!stream) {
        return sendJson(res, 503, { error: 'sse_client_limit_reached' });
      }
      stream.send('snapshot', payload);
      return;
    }],

    ['/api/rx7800xt/optin-flags', async (_req, res) => {
      const storePath = currentOptinStorePath();
      const savedFlags = loadOptinFlags(storePath);
      const flags = normalizeOptinFlagsWithDefaults(savedFlags);
      const activeAutoFlags = { ...LINUX_ROCM_RX7800XT_DEFAULTS };
      const effectiveEnv = {};
      const autoOptDisabled = env?.STRATA_RX7800XT_AUTO_OPT === '0';
      if (!autoOptDisabled) {
        for (let i = 0; i < LINUX_ROCM_DEFAULT_ENTRIES.length; i++) {
          const [key, value] = LINUX_ROCM_DEFAULT_ENTRIES[i];
          effectiveEnv[key] = env?.[key] !== undefined ? env[key] : value;
        }
        Object.assign(effectiveEnv, linuxRocmCapEnv(env ?? {}, true));
        for (const key in savedFlags) {
          if (Object.hasOwn(savedFlags, key) && env?.[key] === undefined) {
            effectiveEnv[key] = savedFlags[key];
          }
        }
      }
      for (let i = 0; i < OPTIN_FLAG_SPECS.length; i++) {
        const spec = OPTIN_FLAG_SPECS[i];
        if (env?.[spec.key] !== undefined) {
          effectiveEnv[spec.key] = env[spec.key];
        } else if (effectiveEnv[spec.key] === undefined) {
          effectiveEnv[spec.key] = flags[spec.key];
        }
      }
      return sendJson(res, 200, {
        ok: true,
        specs: OPTIN_FLAG_SPECS,
        presets: OPTIN_PRESETS,
        flags,
        savedFlags,
        activeAutoFlags,
        effectiveEnv,
        storePath,
      });
    }],

    ['/api/rx7800xt/optin-ab/status', async (_req, res) => {
      const runner = getOptinAbRunner();
      return sendJson(res, 200, {
        ok: true,
        ...runner.getState(),
      });
    }],

    ['/api/rx7800xt/optimized-presets', async (_req, res) => {
      const store = getOptimizedPresetsStore();
      const status = store.getStatus();
      return sendJson(res, 200, {
        ok: true,
        presets: status.presets,
        activePresetId: status.activePresetId,
        osProfile: status.osProfile,
        paths: status.paths,
        effectiveConfig: status.effectiveConfig,
        launchArgs: status.launchArgs,
        lastAppliedAt: status.lastAppliedAt,
        linuxTtmPinnedCapNote: status.linuxTtmPinnedCapNote,
        statePath: status.statePath,
      });
    }],

    ['/api/rx7800xt/linux-preflight', async (_req, res) => {
      const raw = typeof linuxPreflightCollector === 'function'
        ? await linuxPreflightCollector({ env })
        : collectLinuxRocmPreflight({ env });
      const ttmCapGib = raw?.ttm?.pinnedRamCap85Gib ?? raw?.ttmPinnedCapGib ?? null;
      const vramTotalGib = raw?.vram?.totalGib ?? raw?.vramTotalGib ?? null;
      const rocmVersion = raw?.rocm?.rocmVersion ?? raw?.rocm?.hipccVersion ?? raw?.rocmVersion ?? null;
      const kvFp8Disabled = raw?.envChecks?.strataKvFp8?.ok ?? (env?.STRATA_KV_FP8 !== '1');
      const cpuVisionVramGib = raw?.vram?.recommendedVisionMode === 'cpu' ? 0 : 0;
      return sendJson(res, 200, {
        ...raw,
        ok: true,
        rocmVersion,
        ttmPinnedCapGib: ttmCapGib,
        ttmPinnedPct: 85,
        vramTotalGib,
        kvFp8Disabled,
        cpuVisionVramGib,
        checkedAt: new Date().toISOString(),
      });
    }],

    ['/api/rx7800xt/linux-models', async (_req, res, url) => {
      const {signal,cleanup}=responseLifetime(res);
      try{
        signal.throwIfAborted();
        const presetId = url?.searchParams?.get('preset')?.trim() || '';
        const dirParam = url?.searchParams?.get('dir')?.trim() || '';
        const baseDirs = dirParam
          ? [dirParam]
          : (typeof linuxModelDirsProvider === 'function'
            ? await linuxModelDirsProvider({ env })
            : getDefaultLinuxModelDirs({ env }));
        const customDirs = dirParam ? [] : (getZeroCliSettingsStore().load()?.customModelDirs || []);
        const dirs = Array.from(new Set([...(Array.isArray(baseDirs) ? baseDirs : []), ...customDirs]));
        const rawItems = typeof linuxModelDiscoverer === 'function'
          ? await linuxModelDiscoverer({ dirs })
          : discoverLinuxModels({ dirs });
        signal.throwIfAborted();
        const discovered = Array.isArray(rawItems) ? rawItems : [];
        const suggestedPaths = presetId
          ? matchDiscoveredPathsForPreset(discovered, presetId)
          : null;
        const uiPaths = suggestedPaths
          ? {
              ...(suggestedPaths.model ? { modelPath: suggestedPaths.model } : {}),
              ...(suggestedPaths.model && suggestedPaths.model.toLowerCase().endsWith('.mix1')
                ? { mixPath: suggestedPaths.model }
                : {}),
              ...(suggestedPaths.ple ? { plePath: suggestedPaths.ple } : {}),
              ...(suggestedPaths.drafter ? { drafterPath: suggestedPaths.drafter } : {}),
            }
          : {};
        const modelEntries = discovered
          .filter((item) => item && item.kind === 'model')
          .map((item) => {
            const isMix = typeof item.path === 'string' && item.path.toLowerCase().endsWith('.mix1');
            const sizeGib = typeof item.sizeBytes === 'number' && Number.isFinite(item.sizeBytes)
              ? Number((item.sizeBytes / (1024 ** 3)).toFixed(2))
              : null;
            return {
              ...item,
              id: item.path,
              label: item.name,
              sizeGib,
              modelPath: item.path,
              ...(isMix ? { mixPath: item.path } : {}),
              ...(suggestedPaths?.ple && suggestedPaths.model === item.path ? { plePath: suggestedPaths.ple } : {}),
              ...(suggestedPaths?.drafter && suggestedPaths.model === item.path ? { drafterPath: suggestedPaths.drafter } : {}),
            };
          });
        const picker=url?.searchParams?.get("picker") === "1" ? await desktopModelsAsync(discovered,{signal}) : null;
        signal.throwIfAborted();
        return sendJson(res, 200, {
          ok: true,
          presetId: presetId || null,
          dirs,
          models: modelEntries,
          items: discovered,
          ...(picker ? { pickerModels: picker } : {}),
          suggestedPaths,
          paths: uiPaths,
        });
      }catch(err){if(!signal.aborted)throw err;}finally{cleanup();}
    }],
    ['/api/rx7800xt/gui-actions/autostart', async (_req, res) => {
      const status = getAutostartStatus({
        ...(autostartHomeDir ? { homeDir: autostartHomeDir } : {}),
        ...(autostartDesktopPath ? {desktopPath:autostartDesktopPath}:{}),
        env,
      });
      return sendJson(res, 200, { ok: true, ...status });
    }],

    ['/api/rx7800xt/jobs', async (_req, res) => {
      const jobs = getZeroCliJobRunner().listJobs();
      return sendJson(res, 200, { ok: true, jobs });
    }],

    ['/api/rx7800xt/doctor/report', async (_req, res) => {
      const autostartStatus = getAutostartStatus({
        ...(autostartHomeDir ? { homeDir: autostartHomeDir } : {}),
        ...(autostartDesktopPath ? {desktopPath:autostartDesktopPath}:{}),
        env,
      });
      const report = await buildZeroCliDoctorReport({
        workspaceRoot,
        env,
        preflightFn: effectivePreflightFn,
        presetStore: getOptimizedPresetsStore(),
        discoverModelsFn: async () => {
          const customDirs = getZeroCliSettingsStore().load()?.customModelDirs || [];
          const baseDirs = typeof linuxModelDirsProvider === 'function'
            ? await linuxModelDirsProvider({ env })
            : getDefaultLinuxModelDirs({ env });
          const dirs = Array.from(new Set([...(Array.isArray(baseDirs) ? baseDirs : []), ...customDirs]));
          return typeof linuxModelDiscoverer === 'function'
            ? await linuxModelDiscoverer({ dirs })
            : discoverLinuxModels({ dirs });
        },
        autostartStatus,
      });
      return sendJson(res, 200, { ...report, ok: true, healthy: Boolean(report?.ok) });
    }],

    ['/api/rx7800xt/doctor/export', async (_req, res) => {
      const autostartStatus = getAutostartStatus({
        ...(autostartHomeDir ? { homeDir: autostartHomeDir } : {}),
        ...(autostartDesktopPath ? {desktopPath:autostartDesktopPath}:{}),
        env,
      });
      const presetStore = getOptimizedPresetsStore();
      const report = await buildZeroCliDoctorReport({
        workspaceRoot,
        env,
        preflightFn: effectivePreflightFn,
        presetStore,
        autostartStatus,
      });
      const bundle = buildSanitizedSupportBundle({
        report,
        presetStatus: presetStore.getStatus(),
        jobsSummary: getZeroCliJobRunner().listJobs().map((j) => ({
          id: j.id, type: j.type, status: j.status, exitCode: j.exitCode, startedAt: j.startedAt, finishedAt: j.finishedAt,
        })),
      });
      return sendJson(res, 200, { ok: true, bundle });
    }],

    ['/api/rx7800xt/zero-cli/settings', async (_req, res) => {
      const settings = getZeroCliSettingsStore().load();
      return sendJson(res, 200, { ok: true, settings, ...settings });
    }],
  ]);

  const postRoutes = new Map([
    ['/api/rx7800xt/profiles', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      if (body.action === 'rollback') {
        memProfiles.activeId = 'balanced_40_40_20';
        for (let i = 0; i < memProfiles.profiles.length; i++) {
          const p = memProfiles.profiles[i];
          p.active = p.id === memProfiles.activeId;
        }
        return sendJson(res, 200, { ok: true, rolledBackTo: memProfiles.activeId });
      }
      if (body.activeId !== undefined) {
        if (typeof body.activeId !== 'string' || !body.activeId.trim()) {
          return sendJson(res, 400, { error: 'invalid_profile_id' });
        }
        let found = null;
        for (let i = 0; i < memProfiles.profiles.length; i++) {
          if (memProfiles.profiles[i].id === body.activeId) {
            found = memProfiles.profiles[i];
            break;
          }
        }
        if (!found) return sendJson(res, 404, { error: 'profile_not_found' });
        const profileOs = detectOsRuntimeProfile({ platform, env });
        const profileCapGib = Math.min(capMiB, vramCapMiBForProfile(profileOs, env)) / 1024;
        if (found.vramBudgetGib !== null && found.vramBudgetGib !== undefined && found.vramBudgetGib !== '' && Number.isFinite(Number(found.vramBudgetGib)) && Number(found.vramBudgetGib) > profileCapGib) {
          return sendJson(res, 400, { error: 'vram_cap_exceeded', vramCapGib: profileCapGib });
        }
        memProfiles.activeId = found.id;
        for (let i = 0; i < memProfiles.profiles.length; i++) {
          const p = memProfiles.profiles[i];
          p.active = p.id === found.id;
        }
      }
      return sendJson(res, 200, { ok: true, activeId: memProfiles.activeId });
    }],

    ['/api/rx7800xt/docs/search', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      return sendJson(res, 200, await docsEngine.search(parsed.body));
    }],

    ['/api/rx7800xt/docs/read', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      return sendJson(res, 200, await docsEngine.read(parsed.body));
    }],

    ['/api/rx7800xt/prefix-cache/plan', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;

      let mod;
      let cache;
      try {
        ({ mod, cache } = await ensurePrefixCache());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'radix-prefix-cache', detail: err.message });
      }
      if (!cache || typeof cache.prepareRequest !== 'function') {
        return sendJson(res, 503, { error: 'module_unavailable', module: 'radix-prefix-cache', detail: 'prepareRequest() export not found' });
      }

      if (body.envFingerprint !== undefined && typeof cache.setEnvFingerprint === 'function') {
        cache.setEnvFingerprint(body.envFingerprint);
      }

      const sessionId = String(body.sessionId ?? body.session_id ?? 'default').trim() || 'default';
      const requestObj = body.request && typeof body.request === 'object' && !Array.isArray(body.request)
        ? body.request
        : body;

      let plan;
      try {
        plan = cache.prepareRequest(sessionId, requestObj, {
          prefixTokens: Array.isArray(body.prefixTokens) ? body.prefixTokens : null,
          lock: body.lock === true,
          pin: body.pin === true,
          estimatedSnapBytes: parseOptionalNumber(body.estimatedSnapBytes, 0),
          recordSnap: body.recordSnap !== false,
        });
      } catch (err) {
        return sendJson(res, 400, { ok: false, error: err?.code ?? 'prefix_cache_plan_failed', detail: err?.message ?? String(err) });
      }

      return sendJson(res, 200, {
        ok: true,
        sessionId,
        prefixHash: plan.normalized?.prefixHash ?? null,
        systemPromptHash: plan.normalized?.systemPromptHash ?? null,
        toolsHash: plan.normalized?.toolsHash ?? null,
        canonicalPrefixText: plan.normalized?.canonicalPrefixText ?? '',
        trailingVolatileSuffix: plan.normalized?.trailingVolatileSuffix ?? '',
        volatileDeferredCount: plan.normalized?.volatileDeferredCount ?? 0,
        guard: plan.normalized?.guard ?? null,
        requestPayload: plan.normalized?.requestPayload ?? null,
        tokenCount: Array.isArray(plan.tokens) ? plan.tokens.length : 0,
        lcp: plan.lcp
          ? {
              matchedTokens: plan.lcp.matchedTokens,
              totalTokens: plan.lcp.totalTokens,
              hitRate: plan.lcp.hitRate,
              isExact: plan.lcp.isExact,
              matchedUnits: plan.lcp.matchedUnits,
              matchedEdgeOffset: plan.lcp.matchedEdgeOffset,
              nodeId: plan.lcp.node?.id ?? 0,
            }
          : null,
        insert: plan.insert
          ? {
              nodeId: plan.insert.node?.id ?? 0,
              insertedTokens: plan.insert.insertedTokens,
              alreadyCachedTokens: plan.insert.alreadyCachedTokens,
              evictedTokens: plan.insert.evictedTokens,
              evictedNodes: plan.insert.evictedNodes,
            }
          : null,
        cacheBusted: Boolean(plan.cacheBusted),
        missReason: plan.missReason ?? 'none',
        snapDecision: plan.snapDecision ?? null,
        vramMiB: mod.VRAM_USAGE_MIB ?? 0,
      });
    }],

    ['/api/rx7800xt/governor/evaluate', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;

      let governor;
      try {
        ({ governor } = await ensureMultitaskGovernor());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'multitask-governor', detail: err.message });
      }
      if (!governor || typeof governor.evaluate !== 'function') {
        return sendJson(res, 503, { error: 'module_unavailable', module: 'multitask-governor', detail: 'evaluate() export not found' });
      }

      let evaluation;
      try {
        evaluation = governor.evaluate(parsed.body);
      } catch (err) {
        return sendJson(res, 400, { ok: false, error: 'invalid_governor_input', detail: err?.message ?? String(err) });
      }

      return sendJson(res, 200, {
        ok: true,
        ...evaluation,
        updatedAt: new Date().toISOString(),
      });
    }],

    ['/api/rx7800xt/security/check', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      const targetPath = body.path ?? body.targetPath ?? null;
      const command = body.command ?? body.cmd ?? null;
      if (targetPath === null && command === null) {
        return sendJson(res, 400, { error: 'missing_path_or_command' });
      }
      if (targetPath !== null && typeof targetPath !== 'string') {
        return sendJson(res, 400, { error: 'invalid_path' });
      }
      if (command !== null && typeof command !== 'string') {
        return sendJson(res, 400, { error: 'invalid_command' });
      }
      let mod;
      try {
        mod = await loadSecurity();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'security/sandbox', detail: err.message });
      }
      const [pathAccess, commandRisk] = await Promise.all([
        targetPath !== null && typeof mod.evaluatePathAccess === 'function'
          ? mod.evaluatePathAccess(targetPath, {
              workspaceRoot: body.workspaceRoot ?? workspaceRoot,
              extraDeny: Array.isArray(body.extraDeny) ? body.extraDeny : [],
            })
          : null,
        command !== null && typeof mod.classifyCommandRisk === 'function'
          ? mod.classifyCommandRisk(command)
          : null,
      ]);

      const pathOk = pathAccess ? pathAccess.allowed !== false : true;
      const cmdOk = commandRisk ? commandRisk.risk !== 'RED' : true;

      return sendJson(res, 200, {
        ok: true,
        allowed: pathOk && cmdOk,
        pathAccess,
        commandRisk,
      });
    }],

    ['/api/rx7800xt/vision/route', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let mod;
      try {
        mod = await loadVision();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'vision-router', detail: err.message });
      }
      const decision = await mod.routeVisionRequest(parsed.body);
      return sendJson(res, 200, { ok: true, ...decision });
    }],

    ['/api/rx7800xt/voice/start', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      const acq = engine.acquire(parsed.body ?? {});
      if (!acq.ok) {
        return sendJson(res, 409, { ok: false, error: 'ram_guard_denied', ...acq });
      }
      const listen = parsed.body?.listen === false ? { ok: true, state: engine.status().state } : engine.startListening();
      return sendJson(res, 200, { ok: true, acquired: acq, ...listen, status: engine.status() });
    }],

    ['/api/rx7800xt/voice/stop', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      const resUnload = engine.unload(parsed.body?.reason ?? 'manual');
      return sendJson(res, 200, { ...resUnload, status: engine.status() });
    }],

    ['/api/rx7800xt/voice/barge-in', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      const barge = engine.bargeIn();
      return sendJson(res, barge.ok ? 200 : 409, { ...barge, status: engine.status() });
    }],

    ['/api/rx7800xt/voice/speak', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let engine;
      try {
        ({ engine } = await ensureVoiceEngine());
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'voice-engine', detail: err.message });
      }
      if (!engine) return sendJson(res, 503, { error: 'module_unavailable', module: 'voice-engine' });
      if (engine.status().state === 'unloaded') {
        const acq = engine.acquire({});
        if (!acq.ok) return sendJson(res, 409, { ok: false, error: 'ram_guard_denied', ...acq });
      }
      const speakText = typeof parsed.body?.text === 'string' ? parsed.body.text : '';
      const sp = engine.startSpeaking(speakText, parsed.body?.chunkOptions);
      if (!sp.ok) return sendJson(res, 400, { ok: false, reason: sp.reason, state: sp.state });
      broadcastVoiceEvent('speak', { utteranceId: sp.utteranceId, chunks: sp.chunks });
      return sendJson(res, 200, {
        ok: true,
        state: sp.state,
        utteranceId: sp.utteranceId,
        chunks: sp.chunks,
        timestamp: sp.timestamp,
      });
    }],

    ['/api/rx7800xt/backup/plan', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      let mod;
      try {
        mod = await loadBackup();
      } catch (err) {
        return sendJson(res, 503, { error: 'module_unavailable', module: err.moduleName ?? 'backup-power', detail: err.message });
      }
      const entries = Array.isArray(parsed.body?.entries) ? parsed.body.entries : [];
      const maxBytes = parseOptionalNumber(parsed.body?.maxBytes, null);
      const opts = maxBytes !== null && maxBytes > 0 ? { maxBytes } : {};
      const plan = await mod.planPortableBackup(entries, opts);
      return sendJson(res, 200, plan);
    }],

    ['/api/rx7800xt/tune/start', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const minutes = Math.max(5, Math.min(60, parseOptionalNumber(parsed.body?.minutes, 15)));
      if (tunerController && typeof tunerController.start === 'function') {
        const lever = typeof parsed.body?.lever === 'string' && parsed.body.lever.trim() ? parsed.body.lever.trim() : 'runtime_flags';
        const result = await tunerController.start({ minutes, lever });
        return sendJson(res, 200, { ok: true, ...result });
      }
      tunerState = { running: true, minutes, startedAt: new Date().toISOString(), stopRequested: false };
      return sendJson(res, 200, { ok: true, ...tunerState });
    }],

    ['/api/rx7800xt/tune/stop', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      if (tunerController && typeof tunerController.stop === 'function') {
        const result = await tunerController.stop();
        return sendJson(res, 200, { ok: true, ...result });
      }
      tunerState = { ...tunerState, running: false, stopRequested: true };
      return sendJson(res, 200, { ok: true, ...tunerState });
    }],

    ['/api/rx7800xt/optin-flags', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      const storePath = currentOptinStorePath();
      const hasPreset = body.preset !== undefined && body.preset !== null && body.preset !== '';
      const hasFlags = body.flags !== undefined;
      const wantsReload = body.reload === true;

      if (!hasPreset && !hasFlags && !wantsReload) {
        return sendJson(res, 400, { ok: false, error: 'missing_flags_or_preset' });
      }

      let nextSaved = loadOptinFlags(storePath);
      let appliedPreset = null;

      if (hasPreset) {
        if (typeof body.preset !== 'string' || !Object.hasOwn(OPTIN_PRESETS, body.preset)) {
          return sendJson(res, 400, {
            ok: false,
            error: 'invalid_preset',
            allowedPresets: [...OPTIN_PRESET_KEYS],
          });
        }
        appliedPreset = body.preset;
        nextSaved = { ...OPTIN_PRESETS[body.preset] };
      }

      if (hasFlags) {
        let validated;
        try {
          validated = validateOptinFlags(body.flags);
        } catch (err) {
          return sendJson(res, 400, {
            ok: false,
            error: 'invalid_optin_flags',
            detail: err instanceof Error ? err.message : String(err),
          });
        }
        nextSaved = { ...nextSaved, ...validated };
      }

      if (hasPreset || hasFlags) {
        saveOptinFlags(nextSaved, storePath);
      }

      const flags = normalizeOptinFlagsWithDefaults(nextSaved);
      const reloadResult = wantsReload
        ? await triggerEngineReload('optin_flags_update', flags)
        : { reloaded: false, reloadNote: null };

      return sendJson(res, 200, {
        ok: true,
        flags,
        savedFlags: nextSaved,
        preset: appliedPreset,
        storePath,
        reloaded: reloadResult.reloaded,
        reloadNote: reloadResult.reloadNote,
      });
    }],

    ['/api/rx7800xt/optin-ab/run', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      const runner = getOptinAbRunner();
      const started = runner.start({
        model: body.model,
        engine: body.engine,
        runs: body.runs !== undefined ? body.runs : 3,
        dryRun: body.dryRun === true,
      });
      if (!started.ok) {
        const status = started.error === 'already_running' ? 409 : 400;
        return sendJson(res, status, {
          ok: false,
          error: started.error,
          detail: started.detail ?? null,
          ...(started.state ? { state: started.state } : {}),
        });
      }
      return sendJson(res, 202, {
        ok: true,
        ...started.state,
      });
    }],

    ['/api/rx7800xt/optin-ab/cancel', async (_req, res) => {
      const runner = getOptinAbRunner();
      const canceled = runner.cancel();
      return sendJson(res, canceled ? 200 : 409, {
        ok: Boolean(canceled),
        ...runner.getState(),
        ...(canceled ? {} : { error: 'not_running', detail: 'No A/B benchmark run is in progress.' }),
      });
    }],

    ['/api/rx7800xt/optin-ab/apply-winners', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      const runner = getOptinAbRunner();
      const applied = await runner.applyWinners({ reload: body.reload === true });
      if (!applied.ok) {
        const status = applied.error === 'benchmark_running' || applied.error === 'no_completed_run' ? 409 : 400;
        return sendJson(res, status, {
          ok: false,
          error: applied.error,
          detail: applied.detail ?? null,
        });
      }
      return sendJson(res, 200, applied);
    }],

    ['/api/rx7800xt/optimized-presets/apply', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      const store = getOptimizedPresetsStore();
      let applied;
      try {
        applied = store.applyPreset({
          presetId: body.presetId,
          osProfile: body.osProfile,
          paths: body.paths,
          currentConfig: body.currentConfig,
        });
      } catch (err) {
        if (err?.code === 'INVALID_PRESET' || err instanceof RangeError) {
          return sendJson(res, 400, {
            ok: false,
            error: 'invalid_preset',
            detail: err.message,
            ...(Array.isArray(err.allowedPresets) ? { allowedPresets: err.allowedPresets } : {}),
          });
        }
        throw err;
      }
      const reloadResult = body.reload === true
        ? await triggerEngineReload('optimized_preset_apply', applied.effectiveConfig?.env ?? {})
        : { reloaded: false, reloadNote: null };
      return sendJson(res, 200, {
        ok: true,
        activePresetId: applied.activePresetId,
        osProfile: applied.osProfile,
        effectiveConfig: applied.effectiveConfig,
        launchArgs: applied.launchArgs,
        lastAppliedAt: applied.lastAppliedAt,
        linuxTtmPinnedCapNote: applied.linuxTtmPinnedCapNote,
        reloaded: reloadResult.reloaded,
        reloadNote: reloadResult.reloadNote,
      });
    }],

    ['/api/rx7800xt/optimized-presets/preview-cli', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body;
      const store = getOptimizedPresetsStore();
      let preview;
      try {
        preview = store.previewCli({
          presetId: body.presetId,
          osProfile: body.osProfile,
          paths: body.paths,
        });
      } catch (err) {
        if (err?.code === 'INVALID_PRESET' || err instanceof RangeError) {
          return sendJson(res, 400, {
            ok: false,
            error: 'invalid_preset',
            detail: err.message,
            ...(Array.isArray(err.allowedPresets) ? { allowedPresets: err.allowedPresets } : {}),
          });
        }
        throw err;
      }
      return sendJson(res, 200, {
        ok: true,
        presetId: preview.presetId,
        osProfile: preview.osProfile,
        args: preview.args,
        commandLine: preview.commandLine,
        linuxTtmPinnedCapNote: preview.linuxTtmPinnedCapNote,
      });
    }],
    ['/api/rx7800xt/gui-actions/fix-ttm', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const result = await runGuiFixTtm({
        ...(typeof body.totalRamBytes === 'number' ? { totalRamBytes: body.totalRamBytes } : {}),
        dryRun: Boolean(body.dryRun),
        ...(typeof execFileImpl === 'function' ? { execFileImpl } : {}),
      });
      return sendJson(res, 200, result);
    }],

    ['/api/rx7800xt/gui-actions/pick-folder', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const result = await runNativePicker({
        mode: 'folder',
        title: typeof body.title === 'string' ? body.title : 'モデルフォルダを選択',
        initialDir: typeof body.initialDir === 'string' ? body.initialDir : undefined,
        ...(typeof execFileImpl === 'function' ? { execFileImpl } : {}),
      });
      return sendJson(res, 200, result);
    }],

    ['/api/rx7800xt/gui-actions/pick-file', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const filters = Array.isArray(body.filters)
        ? body.filters
        : (Array.isArray(body.extensions) ? body.extensions : undefined);
      const result = await runNativePicker({
        mode: 'file',
        title: typeof body.title === 'string' ? body.title : 'ファイルを選択',
        initialDir: typeof body.initialDir === 'string' ? body.initialDir : undefined,
        filters,
        ...(typeof execFileImpl === 'function' ? { execFileImpl } : {}),
      });
      return sendJson(res, 200, result);
    }],

    ['/api/rx7800xt/gui-actions/autostart', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      if (typeof body.enabled !== 'boolean') {
        return sendJson(res, 400, { ok: false, error: 'invalid_enabled' });
      }
      const result = setAutostartEnabled({
        enabled: body.enabled,
        workspaceRoot,
        ...(autostartHomeDir ? { homeDir: autostartHomeDir } : {}),
        ...(autostartDesktopPath ? {desktopPath:autostartDesktopPath}:{}),
        env,
      });
      return sendJson(res, 200, { ok: true, ...result });
    }],

    ['/api/rx7800xt/gui-actions/open-folder', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const fallbackDir = (getZeroCliSettingsStore().load()?.customModelDirs || [])[0]
        || getDefaultLinuxModelDirs({ env })[0]
        || workspaceRoot;
      const targetPath = typeof body.path === 'string' && body.path.trim()
        ? body.path.trim()
        : fallbackDir;
      const result = openFolderInFileManager({
        targetPath,
        ...(typeof spawnImpl === 'function' ? { spawnImpl } : {}),
      });
      return sendJson(res, result.ok ? 200 : 400, result);
    }],

    ['/api/rx7800xt/jobs/start', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const rawType = typeof body.type === 'string' ? body.type : (typeof body.jobType === 'string' ? body.jobType : '');
      const jobType = rawType === 'launch_preset' ? 'quick_bench' : rawType;
      const params = (body.params && typeof body.params === 'object') ? body.params : body;
      try {
        const job = getZeroCliJobRunner().startJob(jobType, params);
        return sendJson(res, 200, { ok: true, job, id: job.id });
      } catch (err) {
        return sendJson(res, 400, { ok: false, error: err?.code || 'invalid_job', message: err?.message || String(err) });
      }
    }],

    ['/api/rx7800xt/doctor/auto-repair', async (_req, res) => {
      const result = await runZeroCliAutoRepair({
        workspaceRoot,
        env,
        presetStore: getOptimizedPresetsStore(),
        settingsStore: getZeroCliSettingsStore(),
        preflightFn: effectivePreflightFn,
      });
      return sendJson(res, 200, result);
    }],

    ['/api/rx7800xt/zero-cli/settings', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const store = getZeroCliSettingsStore();
      const updated = body.onboardingCompleted === true
        ? store.completeOnboarding()
        : store.save(body);
      return sendJson(res, 200, { ok: true, settings: updated, ...updated });
    }],

    ['/api/rx7800xt/zero-cli/model-dirs', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const dir = typeof body.dir === 'string' ? body.dir : (typeof body.path === 'string' ? body.path : '');
      const action = body.action === 'remove' ? 'remove' : 'add';
      const store = getZeroCliSettingsStore();
      try {
        const updated = action === 'remove' ? store.removeModelDir(dir) : store.addModelDir(dir);
        return sendJson(res, 200, { ok: true, settings: updated, customModelDirs: updated.customModelDirs, modelDirs: updated.customModelDirs, dirs: updated.customModelDirs });
      } catch (err) {
        return sendJson(res, 400, { ok: false, error: err?.code || 'invalid_model_dir', message: err?.message || String(err) });
      }
    }],

    ['/api/rx7800xt/zero-cli/reset', async (_req, res) => {
      const updated = getZeroCliSettingsStore().resetToSafeDefaults();
      return sendJson(res, 200, { ok: true, settings: updated, ...updated });
    }],

    ['/api/rx7800xt/zero-cli/inspect-patch', async (req, res) => {
      const parsed = await readBodyOr400(req, res);
      if (!parsed.ok) return;
      const body = parsed.body || {};
      const patchPath = typeof body.patchPath === 'string' ? body.patchPath : (typeof body.path === 'string' ? body.path : '');
      const info = inspectPatchFile(patchPath);
      return sendJson(res, info.ok ? 200 : 400, info);
    }],
  ]);

  return async function handleRx7800xtRoute(req, res) {
    if (!isLoopbackReq(req)) {
      return sendJson(res, 403, { error: 'loopback_only' });
    }
    const rawUrl = req.url || '/';
    const rawMethod = req.method;
    const method = rawMethod === 'GET' || rawMethod === 'POST'
      ? rawMethod
      : (rawMethod ? String(rawMethod).toUpperCase() : 'GET');
    const routeTable = method === 'GET' ? getRoutes : (method === 'POST' ? postRoutes : null);

    let url;
    let path;
    let handler = routeTable ? routeTable.get(rawUrl) : undefined;
    if (handler !== undefined) {
      path = rawUrl;
      url = EMPTY_URL;
    } else {
      try {
        url = new URL(rawUrl, 'http://127.0.0.1');
      } catch {
        return sendJson(res, 400, { error: 'invalid_url' });
      }
      path = url.pathname;
      handler = routeTable ? routeTable.get(path) : undefined;
    }

    try {
      if (!handler) {
        // Dynamic Zero-CLI job routes: GET /api/rx7800xt/jobs/:id & POST /api/rx7800xt/jobs/:id/cancel
        if (method === 'GET' && path.startsWith('/api/rx7800xt/jobs/')) {
          const jobId = decodeURIComponent(path.slice('/api/rx7800xt/jobs/'.length));
          if (jobId && !jobId.includes('/')) {
            const job = getZeroCliJobRunner().getJob(jobId);
            if (!job) return sendJson(res, 404, { ok: false, error: 'job_not_found', id: jobId });
            return sendJson(res, 200, { ok: true, job, ...job });
          }
        }
        if (method === 'POST' && path.startsWith('/api/rx7800xt/jobs/') && path.endsWith('/cancel')) {
          const jobId = decodeURIComponent(path.slice('/api/rx7800xt/jobs/'.length, -'/cancel'.length));
          if (jobId && !jobId.includes('/')) {
            const job = getZeroCliJobRunner().cancelJob(jobId);
            if (!job) return sendJson(res, 404, { ok: false, error: 'job_not_found', id: jobId });
            return sendJson(res, 200, { ok: true, job, ...job });
          }
        }
        return sendJson(res, 404, { error: 'not_found', path });
      }
      return await handler(req, res, url);
    } catch (err) {
      if (res?.headersSent) {
        try { if (!res.writableEnded && !res.destroyed) res.end(); } catch {}
        return;
      }
      return sendJson(res, 500, { ok: false, error: 'internal_error', detail: err instanceof Error ? err.message : String(err) });
    }
  };
}

const defaultRouter = createRx7800xtRouter();
export async function handleRx7800xtRoute(req, res) {
  return defaultRouter(req, res);
}
