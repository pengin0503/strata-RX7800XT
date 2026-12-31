import { backendEnvironment } from './rx7800xt/os-runtime-profile.mjs';
import { discoverRx7800XtCard } from './rx7800xt/linux-rocm-telemetry.mjs';
import { readFile } from 'node:fs/promises';
import { swiftLaunch } from './swift-desktop.mjs';
import { assertGgufSetCurrent, inspectGgufSetAsync } from './local-models.mjs';
import { createOffloadReceipt, discoverLlamaTarget, llamaBinaryIdentity, planTargetGpu, planExternalLoras } from './llama-target-plan.mjs';
import { normalizePciBus } from './device-probes.mjs';
import { classifyGguf } from './desktop-model-picker.mjs';
import { probeNativeProjectionCapabilities, anyProjectionFlagEnabled } from './native-projection-capabilities.mjs';
/**
 * Managed local launcher for `strata-glimmer --serve` (Muse Glimmer 1.5-30B on RX 7800 XT).
 * Exposes start/stop/status/LoRA scale controls for the Strata Desktop App and registers
 * the running OpenAI-compatible SSE endpoint into `modelProviders`.
 */
import { explicitVramCapMiB, kfdVramCapEnv } from './rx7800xt/vram-budget.mjs';
import { createServer } from 'node:net';
import { createHash, randomUUID } from 'node:crypto';
import { modelLoadLog } from './model-load-log.mjs';
import { execFile, spawn } from 'node:child_process';
import { accessSync, constants, existsSync, readdirSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, dirname, join, resolve, delimiter, isAbsolute } from 'node:path';

function fileStat(path) {
  try { const st = statSync(path); return st.isFile() ? st : null; } catch { return null; }
}
function executable(path) {
  if (!fileStat(path)) return false;
  try { accessSync(path, constants.X_OK); return true; } catch { return false; }
}

let cachedSecondaryGpu = { ts: 0, key:null, value: null };
const gpuProbes=new Map();
export function parseSecondaryNvidiaGpu(stdout, {visibility,order}={}) {
  const mib=raw=>/^\d+$/.test(raw??'')&&Number.isSafeInteger(Number(raw))?Number(raw):null;
  const rows=String(stdout??'').split(/\r?\n/).flatMap(row=>{
    const [uuid,bus,name,total,free]=row.split(',').map(v=>v.trim());
    const totalMib=mib(total),freeMib=mib(free),busId=normalizePciBus(bus);
    if(!/^GPU-[a-f0-9-]+$/i.test(uuid)||!busId||!name||!(totalMib>0))return [];
    return [{available:true,uuid,busId,name,totalMib,freeMib:freeMib!==null&&freeMib<=totalMib?freeMib:null}];
  });
  const distinct = new Set(rows.map(r=>r.uuid));
  if(!rows.length||distinct.size!==rows.length||new Set(rows.map(r=>r.busId)).size!==rows.length)return null;
  if(visibility===undefined)return rows.length===1?rows[0]:null;
  const first=String(visibility).split(',')[0].trim();
  if(/^GPU-/i.test(first)){
    const matches=rows.filter(r=>r.uuid.toLowerCase().startsWith(first.toLowerCase()));
    return matches.length===1?matches[0]:null;
  }
  if(!/^\d+$/.test(first))return null; // explicit -1/'': hidden
  if(rows.length===1)return first==='0'?rows[0]:null;
  // NVML's enumeration is not CUDA's FASTEST_FIRST order. Only use a
  // numerical mapping on a multi-NVIDIA host with explicit PCI_BUS_ID.
  if(order!=='PCI_BUS_ID')return null;
  return rows.sort((a,b)=>a.busId.localeCompare(b.busId))[Number(first)]??null;
}
export function probeSecondaryNvidiaGpu({force=false}={}) {
  const visibility=process.env.CUDA_VISIBLE_DEVICES,order=process.env.CUDA_DEVICE_ORDER;
  const key=JSON.stringify([visibility,order]);
  if (!force&&cachedSecondaryGpu.key===key&&Date.now() - cachedSecondaryGpu.ts < 15000) return Promise.resolve(cachedSecondaryGpu.value);
  if(gpuProbes.has(key))return gpuProbes.get(key);
  const run=new Promise(done => {
    execFile('nvidia-smi', ['--query-gpu=uuid,pci.bus_id,name,memory.total,memory.free', '--format=csv,noheader,nounits'],
      { timeout: 1200 }, (err, stdout) => {
        const value=err?null:parseSecondaryNvidiaGpu(stdout,{visibility,order});
        cachedSecondaryGpu={ts:Date.now(),key,value};
        done(value);
      });
  }).finally(()=>gpuProbes.delete(key));
  gpuProbes.set(key,run);
  return run;
}

const DEFAULT_HOST = '127.0.0.1';
const DEFAULT_PORT = 8088;
const DEFAULT_CTX = 262144;

/**
 * Verified RX 7800 XT (16 GB) Linux (Ubuntu 24.04 + ROCm 10.2) environment defaults
 * for `strata-glimmer`.
 */
export const RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS = Object.freeze({
  STRATA_KV_FP8: '0',
  STRATA_NO_ARENA_THP: '1',
  STRATA_GLIMMER_FUSED_LORA16: '1',
  STRATA_GLIMMER_IQ3_NOBANK: '1',
  STRATA_GLIMMER_LMHEAD_BN: '64',
  STRATA_GLIMMER_KV_ROTG4: '1',
  STRATA_REASONING_GUARD: '1',
  STRATA_REASONING_GUARD_RESERVE: '384',
});

/**
 * Build the child process environment for launching `strata-glimmer`.
 * On Linux with `autoOpt` enabled, merges `RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS`
 * without overriding explicit caller values, while always enforcing `STRATA_KV_FP8='0'`.
 */
export function buildGlimmerLinuxLaunchEnv(
  baseEnv = process.env,
  { platform = process.platform, autoOpt = true } = {},
) {
  const env = backendEnvironment(baseEnv);
  if (platform === 'linux') {
    const libs = ['/opt/rocm/lib', '/opt/rocm/core-10.2/lib'];
    env.LD_LIBRARY_PATH = [...new Set([...libs, ...(env.LD_LIBRARY_PATH ? env.LD_LIBRARY_PATH.split(':') : [])])].join(':');
    if (autoOpt) {
      for (const [key, value] of Object.entries(RX7800XT_LINUX_GLIMMER_ENV_DEFAULTS)) {
        if (key === 'STRATA_KV_FP8') continue;
        if (env[key] === undefined || env[key] === '') {
          env[key] = value;
        }
      }
    }
    env.STRATA_KV_FP8 = '0';
  }
  return env;
}

export function findGlimmerBinary(repoRoot, { hipOnly = false } = {}) {
  const envBin = process.env.STRATA_GLIMMER_BIN;
  if (envBin && executable(envBin)) return envBin;
  if (!hipOnly && process.platform === 'linux' && process.env.STRATA_GLIMMER_FORCE_HIP !== '1') {
    const kfdBin = findGlimmerKfdBinary(repoRoot);
    if (kfdBin && executable(kfdBin)) return kfdBin;
  }
  const candidates = [
    join(repoRoot, 'build-glimmer-ninja', 'strata-glimmer'),
    join(repoRoot, 'build-linux-hip', 'engine', 'src', 'glimmer', 'strata-glimmer'),
    join(homedir(), 'Strata', 'build-glimmer-ninja', 'strata-glimmer'),
  ];
  for (const p of candidates) {
    if (executable(p)) return p;
  }
  return candidates[0];
}

export function findGlimmerKfdBinary(repoRoot) {
  const envBin = process.env.STRATA_GLIMMER_KFD_BIN;
  if (envBin && executable(envBin)) return envBin;
  const candidates = [
    join(repoRoot, 'build-kfd-native', 'strata-glimmer-kfd'),
    join(homedir(), 'Strata', 'build-kfd-native', 'strata-glimmer-kfd'),
  ];
  for (const p of candidates) {
    if (executable(p)) return p;
  }
  return candidates[0];
}

// The packaged Tauri host runs from host/, independently of the build tree.
function kfdKernelDir(binary) {
  const build = dirname(resolve(binary));
  const override = process.env.STRATA_GLIMMER_HSACO_DIR;
  const dirs = override ? [resolve(override)] : [
    join(build, 'hsaco'),
    resolve(build, '..', 'build-kfd-native-hsaco', 'hsaco'),
  ];
  const kernels = ['glimmer_e2e', 'glimmer_dflash2', 'glimmer_attention'];
  const dir = dirs.find(d => kernels.every(k => fileStat(join(d, k + '_gfx1101.gfx1101.hsaco'))));
  if (!dir) throw new Error(`KFD kernels missing in ${dirs.join(' or ')}. Build glimmer_hsaco_offline with the runner.`);
  return dir;
}

function findModelDir() {
  const envDir = process.env.STRATA_GLIMMER_MODEL_DIR;
  if (envDir && existsSync(envDir)) return envDir;
  const homeDir = join(homedir(), 'muse-glimmer-1.5');
  return existsSync(homeDir) ? homeDir : '';
}

/**
 * Select the recommended Muse Glimmer base model quant for the current GPU topology.
 * - 2-GPU active (RX 7800 XT + RTX 3060, gpu2Mode !== 'off'): auto-prioritize Q4_K_M.
 * - 1-GPU (RX 7800 XT only or gpu2Mode === 'off'): auto-prioritize IQ3_S (KLDQ-v4 MCKP).
 * Callers can always override this choice with an explicit manual `modelPath`.
 */
export function selectPreferredGlimmerModel(
  baseModels = [],
  { secondaryGpu = null, gpu2Mode = 'auto', fallbackBaseModel = '' } = {},
) {
  const models = Array.isArray(baseModels) ? baseModels : [];
  const dualGpuActive = Boolean(secondaryGpu?.available) && gpu2Mode !== 'off';
  const matchQuant = re =>
    models.find(m => re.test(String(m?.quant || '')) || re.test(String(m?.name || '')));

  if (dualGpuActive) {
    const q4km = matchQuant(/^Q4_K_M$|Q4_K_M/i) || matchQuant(/^Q4_K$|Q4_K/i);
    if (q4km?.path) {
      return {
        path: q4km.path,
        quant: q4km.quant || 'Q4_K_M',
        reason: '2gpu_auto_q4_k_m',
        dualGpuActive: true,
      };
    }
  } else {
    const iq3s =
      models.find(m => /KLDQ-v4/i.test(String(m?.path || '')) && /IQ3_S/i.test(String(m?.quant || m?.name || ''))) ||
      matchQuant(/^IQ3_S$|IQ3_S/i) ||
      matchQuant(/^IQ3_XXS$|IQ3_XXS/i);
    if (iq3s?.path) {
      return {
        path: iq3s.path,
        quant: iq3s.quant || 'IQ3_S',
        reason: '1gpu_auto_iq3_s',
        dualGpuActive: false,
      };
    }
  }
  const fallback = models.find(m => m?.path === fallbackBaseModel) || models[0] || null;
  return {
    path: fallback?.path || fallbackBaseModel || '',
    quant: fallback?.quant || 'GGUF',
    reason: dualGpuActive ? '2gpu_fallback' : '1gpu_fallback',
    dualGpuActive,
  };
}

export function discoverGlimmerAssets(modelDir) {
  const assets = {
    modelDir,
    baseModel: '',
    baseModels: [],
    dflashModel: '',
    dflashModels: [],
    loras: [],
  };
  if (!modelDir) return assets;
  const list = dir => {
    try { return readdirSync(dir).filter(name => /\.gguf$/i.test(name)).sort(); } catch { return []; }
  };
  const rootEntries = list(modelDir);
  const describe = (dir, name, re) => {
    const path = join(dir, name);
    const st = fileStat(path);
    return st && { name: name.replace(/\.gguf$/i, ''), path, quant: name.match(re)?.[0].toUpperCase() || 'GGUF',
      sizeGib: Math.round(st.size / 1024 ** 3 * 100) / 100 };
  };
  const baseQuant = /IQ\d_[A-Z0-9]+|Q\d_K(?:_[MSL])?|Q8_0|BF16|F16/i;
  for (const sub of ['KLDQ-v4', 'IQ3_XXS', 'Q4_K_M', '']) {
    const dir = sub ? join(modelDir, sub) : modelDir;
    for (const name of sub ? list(dir) : rootEntries) {
      if (/(?:dflash|lora|mmproj)/i.test(name)) continue;
      const entry = describe(dir, name, baseQuant);
      if (entry) assets.baseModels.push(entry);
    }
  }
  const preferred = ['KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf',
    'IQ3_XXS/Muse-Glimmer-1.5-30B-IQ3_XXS.gguf'].map(p => join(modelDir, p));
  assets.baseModel = preferred.find(p => assets.baseModels.some(m => m.path === p)) || assets.baseModels[0]?.path || '';
  assets.baseModels.sort((a,b) => Number(b.path === assets.baseModel) - Number(a.path === assets.baseModel) || a.name.localeCompare(b.name));

  const dfPreferred = ['dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', 'dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf'];
  for (const name of rootEntries) {
    if (/dflash/i.test(name)) {
      const entry = describe(modelDir, name, /INT4-Q4_K|Q8_0|Q\d_K(?:_[MSL])?/i);
      if (entry) assets.dflashModels.push(entry);
    } else if (/lora/i.test(name) && fileStat(join(modelDir, name))) {
      assets.loras.push({ name: name.replace(/\.gguf$/i, ''), path: join(modelDir, name) });
    }
  }
  const priority = name => { const i = dfPreferred.indexOf(name + '.gguf'); return i < 0 ? dfPreferred.length : i; };
  assets.dflashModels.sort((a,b) => priority(a.name) - priority(b.name) || a.name.localeCompare(b.name));
  assets.dflashModel = assets.dflashModels[0]?.path || '';
  assets.loras.sort((a,b) => a.name.localeCompare(b.name));
  return assets;
}

// The status endpoint is polled while inference is running. Avoid readdir
// and stat of every model/LoRA each poll, but force a fresh inventory before
// explicit selection/launch. TTL also catches growing existing files.
export function createGlimmerAssetCache({discover=discoverGlimmerAssets,clock=Date.now,ttlMs=3000}={}){
  let entry=null;
  return (dir,{force=false}={})=>{
    const now=clock();
    if(force||!entry||entry.dir!==dir||now<entry.at||now-entry.at>=ttlMs)
      entry={dir,at:now,value:discover(dir)};
    return structuredClone(entry.value);
  };
}

export function localStartupTimeoutMs(value=process.env.STRATA_LOCAL_START_TIMEOUT_MS){
 if(value===undefined||value===null||value==='')return 240000;
 const n=typeof value==='number'||typeof value==='string'&&/^\d+$/.test(value)?Number(value):NaN;
 if(!Number.isSafeInteger(n)||n<1||!Number.isSafeInteger(Date.now()+n))throw new Error('Invalid local model startup timeout in milliseconds.');
 return n;
}

function findLlamaServer() {
  if (process.env.STRATA_LLAMA_SERVER_BIN) return resolve(process.env.STRATA_LLAMA_SERVER_BIN);
  const executableName=process.platform==='win32'?'llama-server.exe':'llama-server';
  const bins = [join(homedir(),'llama.cpp/build/bin',executableName),
    ...(process.env.PATH||'').split(delimiter).filter(isAbsolute).map(p=>join(p,executableName))];
  return bins.find(executable) ?? bins[0];
}

function checkPort(port) {
  return new Promise((resolvePort, reject) => {
    const server = createServer();
    server.once('error', reject);
    server.listen(port, DEFAULT_HOST, () => {
      const bound = server.address().port;
      server.close(() => resolvePort(bound));
    });
  });
}

// KFD can still be returning allocations to amdgpu after the process exits.
// Compare against the pre-launch reading so other desktop users of VRAM count.
async function vramBaseline() {
  const card = await discoverRx7800XtCard().catch(() => null);
  if (!card?.deviceDir) return null;
  const file = join(card.deviceDir, 'mem_info_vram_used');
  const read = async () => Number(await readFile(file, 'utf8').catch(() => NaN));
  const before = await read();
  return { before, read };
}

async function waitForVramRelease(baseline) {
  if (!baseline) return;
  const deadline = Date.now() + 8000;
  while (Date.now() < deadline && await baseline.read() > baseline.before + 256 * 1024 ** 2) {
    await new Promise(resolve => setTimeout(resolve, 100));
  }
}

// One owner of the local inference process, including the Swift HTTP bridge.
export function createGlimmerLauncher({ rootDir, modelProviders, dataDir, llamaBin = findLlamaServer() } = {}) {
  const repoRoot = resolve(process.env.STRATA_DESKTOP_REPO || rootDir || join(process.cwd(), '..', '..'));
  const discoverAssets=createGlimmerAssetCache();
  let child = null;
  let baseline = null;
  // Serialize transitions through process exit AND delayed VRAM release.
  // A cancellation must only affect the launch observed by the caller.
  let operation = null;
  function begin(phase, config) {
    const task = {
      info: { id: randomUUID(), startedAt: Date.now(), phase,
        modelPath: config?.modelPath || '', backend: config?.backend || '' },
      controller: new AbortController(),
      done: Promise.withResolvers(),
    };
    operation = task;
    return task;
  }

  function finish(task) {
    operation = null;
    task.done.resolve();
  }
  let activeConfig = null;
  let lastError = '';
  // KFD serves status and chat serially. Never reuse a snapshot across processes.
  const snapshots = new WeakMap();
  const launchKeys = new WeakMap();

  const baseUrlOf = (port = DEFAULT_PORT) => `http://${DEFAULT_HOST}:${port}`;

  async function probeLive(port = DEFAULT_PORT,signal=null) {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 1500);
    t.unref?.();
    try {
      const config = activeConfig;
      const useModels = config?.backend === 'llama' || config?.backend === 'swift';
      const res = await fetch(`${baseUrlOf(port)}/v1/${useModels ? 'models' : 'status'}`, { signal: signal?AbortSignal.any([ctrl.signal,signal]):ctrl.signal, redirect: 'error' });
      if (!res.ok) {
        await res.body?.cancel?.().catch(() => {});
        return null;
      }
      const data = await res.json();
      if (!useModels) return data;
      if (!data.data?.some(m => m.id === config.alias)) return null;
      return { status: 'ok', backend: config.backend === 'swift' ? 'Swift' : 'llama-server', model: basename(config.modelPath),
        model_path: config.modelPath, max_ctx: config.effectiveCtx ?? config.ctx,
        ...(config.backend==='llama'?{requested_ctx:config.ctx,reported_ctx:config.reportedCtx,context_evidence:config.effectiveCtx===undefined?'requested-only':'server-reported',...(config.offloadReceipt?{gpu_offload:config.offloadReceipt}:{})}:{}),
        dflash2: config.dflash2, loras: [],...(config.backend==='llama'?{requested_loras:config.loras??[]}: {}) };
    } catch {
      return null;
    } finally {
      clearTimeout(t);
    }
  }

  // llama-server exposes its actual slot context through GET /props.
  // Older local binaries may not have this endpoint; retain the requested
  // limit but mark it unverified rather than promoting a guessed context.
  async function observeLlamaContext(config,signal) {
    try {
      const res=await fetch(baseUrlOf(config.port)+'/props',{
        signal:AbortSignal.any([signal,AbortSignal.timeout(800)]),redirect:'error'
      });
      if(!res.ok){await res.body?.cancel?.().catch(()=>{});return;}
      const props=await res.json();
      if(props.model_alias!==undefined&&props.model_alias!==config.alias)return;
      const actual=props.default_generation_settings?.n_ctx;
      if(Number.isSafeInteger(actual)&&actual>0){
        config.reportedCtx=actual;
        config.effectiveCtx=Math.min(config.ctx,actual);
      }
    }catch{/* optional read-only receipt, no retry on every status poll */}
  }

  function ensureProviderRegistered(port, live, ctx) {
    if (!modelProviders) return;
    try {
      const { connections } = modelProviders.list();
      const targetUrl = `${baseUrlOf(port)}/v1`;
      const custom = live.backend === 'llama-server' || live.backend === 'Swift';
      const modelId = custom ? activeConfig.alias : 'muse-glimmer-1.5-30b';
      const existing = custom ? connections.find(c => c.kind === 'custom' && c.baseUrl === targetUrl &&
        c.models.length === 1 && c.models[0].id.startsWith('strata-local-') && !c.apiKeySet) : connections.find(
        c => c.provider === 'strata-glimmer' && c.baseUrl === targetUrl,
      );
      const contextMax = live.max_ctx || ctx;
      const label = [live.model || 'Muse Glimmer 1.5-30B',
        live.dflash2 && 'DFlash-2', Math.round(contextMax / 1024) + 'K'].filter(Boolean).join(' · ');
      const saved = modelProviders.save({
        ...(existing ? { id: existing.id } : {}),
        kind: custom ? 'custom' : 'provider',
        provider: custom ? null : 'strata-glimmer',
        name: custom ? 'Strata · ' + live.backend : 'Muse Glimmer 1.5-30B (Local RX 7800 XT)',
        baseUrl: targetUrl,
        protocol: 'openai-chat',
        streamUsage:live.backend==='llama-server',
        apiKey: '',
        models: [
          {
            id: modelId,
            name: label,
            contextMax,
            maxOutput: Math.min(8192, Math.floor(contextMax / 2)),
            vision: false,
            reasoning: custom ? null : true,
          },
        ],
      });
      const connection = saved?.connections?.find(c => c.baseUrl === targetUrl && c.models.some(m => m.id === modelId));
      if (connection) activeConfig.chatSelection = { connectionId: connection.id, modelId };
    } catch (err) {
      lastError = 'Chat registration failed: ' + err.message;
      modelLoadLog(dataDir, 'register', activeConfig.modelPath, lastError);
    }
  }

  // Retry only the provider write. Never start or replace an engine here.
  async function register(managedPid) {
    const proc = child;
    const live = proc && snapshots.get(proc);
    if (operation || !live || proc.pid !== managedPid || !modelProviders) {
      throw new Error('モデルの状態が変わりました。読み込み状態を確認してください。');
    }
    const selection = activeConfig.chatSelection;
    if (!selection || !modelProviders.list().connections.some(c =>
      c.id === selection.connectionId && c.models.some(m => m.id === selection.modelId))) {
      delete activeConfig.chatSelection;
      lastError = '';
      ensureProviderRegistered(activeConfig.port, live, activeConfig.ctx);
      if (!activeConfig.chatSelection) throw new Error(lastError || 'Chat registration failed');
    }
    const result = await status();
    if (proc !== child || operation) throw new Error('モデルが切り替わりました。');
    return result;
  }

  function status() { return collectStatus(null, null); }

  const pendingStatus = new WeakMap();
  function sharedStatus(proc, port) {
    if (!proc || !snapshots.has(proc)) return null;
    if (!pendingStatus.has(proc)) pendingStatus.set(proc, probeLive(port).finally(() => pendingStatus.delete(proc)));
    return pendingStatus.get(proc);
  }

  async function collectStatus(readyProc, readyLive) {
    const binPath = findGlimmerBinary(repoRoot);
    const kfdBinPath = findGlimmerKfdBinary(repoRoot);
    const nativeKfd = resolve(binPath) === resolve(kfdBinPath) || /strata-glimmer-kfd$/.test(binPath);
    const assets = discoverAssets(findModelDir());
    const port = activeConfig?.port ?? DEFAULT_PORT;
    const proc = child;
    const [response, secondaryGpu] = await Promise.all([
      // Only the startup loop may establish readiness. Polling the UI must
      // not race it, or block behind a cold engine.
      proc === readyProc && readyLive ? readyLive : sharedStatus(proc, port),
      probeSecondaryNvidiaGpu(),
    ]);
    const current = proc && child === proc && !proc.killed;
    const fresh = current && response?.status === 'ok' ? response : null;
    if (current && fresh) snapshots.set(proc, fresh);
    const live = fresh ?? (current ? snapshots.get(proc) : null) ?? null;
    const recommendedModel = selectPreferredGlimmerModel(assets.baseModels, {
      secondaryGpu: nativeKfd ? secondaryGpu : null,
      gpu2Mode: activeConfig?.gpu2 ?? 'auto',
      fallbackBaseModel: assets.baseModel,
    });
    return {
      running: Boolean(live),
      statusPending: Boolean(live && !fresh),
      managedPid: child && !child.killed ? child.pid : null,
      binPath,
      binExists: executable(binPath),
      binKind: nativeKfd ? 'kfd' : 'hip',
      kfdBinPath,
      kfdBinExists: executable(kfdBinPath),
      port,
      baseUrl: `${baseUrlOf(port)}/v1`,
      assets,
      recommendedModel,
      secondaryGpu,
      live,
      activeConfig,
      chatSelection: activeConfig?.chatSelection,
      logPath: dataDir ? join(dataDir, 'model-load.log') : undefined,
      starting: Boolean(operation && operation.info.phase !== 'stopping'),
      operation: operation ? { ...operation.info } : null,
      lastError,
    };
  }

  async function start(opts = {}) {
    if (operation) throw new Error('A local model is already starting or stopping.');
    const task = begin('checking', opts);
    const { signal } = task.controller;
    lastError = '';
    try {
      signal.throwIfAborted();
      const result = await launch(opts, signal);
      signal.throwIfAborted();
      modelLoadLog(dataDir, 'ready', result.activeConfig?.modelPath, result.live?.backend);
      return { ...result, operation: null, starting: false };
    } catch (err) {
      if (signal.aborted) {
        // During checking the previous model still belongs to the user.
        // Never stop it on behalf of a cancelled replacement.
        if (task.proc && task.proc === child) await stopChild();
        modelLoadLog(dataDir, 'cancelled', task.info.modelPath, signal.reason);
        if (task.cancelled) return { ...await status(), cancelled: true, operation: null, starting: false };
        throw signal.reason;
      }
      if(!task.committed&&task.proc&&task.proc===child)await stopChild();
      lastError = err.message;
      modelLoadLog(dataDir, 'start', opts.modelPath, err);
      throw err;
    } finally {
      finish(task);
    }
  }

  async function launch(opts, signal, prepared=null) {
    const startupMs=localStartupTimeoutMs(opts.startupTimeoutMs);
    if (opts.gpu2 != null && !['auto','off','cuda'].includes(opts.gpu2)) throw new Error('Unknown target GPU mode.');
    if (opts.backend != null && !['auto','glimmer','hip','kfd','swift','llama'].includes(opts.backend)) throw new Error('Unknown local model backend.');
    if (opts.backend==='auto'&&typeof opts.modelPath==='string'&&/\.gguf$/i.test(opts.modelPath)) {
      // Auto is explicit: use the same complete artifact/geometry classifier
      // as the picker, rather than accidentally launching Glimmer on any GGUF.
      const model=await inspectGgufSetAsync(resolve(opts.modelPath),{signal});
      const {engine,experimentalWires,experimentalFfnWires}=classifyGguf(model);
      if(engine==='glimmer'&&experimentalWires.length){
        const bin=findGlimmerKfdBinary(repoRoot);
        try{
          if(!executable(bin))throw new Error('Native KFD binary not installed.');
          const env=buildGlimmerLinuxLaunchEnv(process.env,{autoOpt:opts.autoOpt!==false});
          const proof=await probeNativeProjectionCapabilities(bin,kfdKernelDir(bin),experimentalWires,env,signal,{mixed:(opts.gpu2??'auto')!=='off',mixedWires:experimentalFfnWires});
          assertGgufSetCurrent(model);
          return launch({...opts,backend:'kfd',modelPath:model.file},signal,{model,proof,bin});
        }catch(err){
          signal.throwIfAborted();
          // Auto may select the installed external GPU route when the local
          // KFD build is too old. Explicit native selection never does so.
          modelLoadLog(dataDir,'native-candidate',model.file,err.message);
          return launch({...opts,backend:'llama',modelPath:model.file},signal,{model});
        }
      }
      const native=engine==='glimmer'?findGlimmerBinary(repoRoot):null;
      const mixedRequired=opts.gpu2==='cuda';
      const backend=engine==='glimmer'&&(!executable(native)||(mixedRequired&&resolve(native)!==resolve(findGlimmerKfdBinary(repoRoot))&&!/strata-glimmer-kfd$/.test(native)))?'llama':engine;
      return launch({...opts,backend,modelPath:model.file},signal,{model});
    }
    if (opts.backend === 'swift') {
      const model=prepared?.model??await inspectGgufSetAsync(resolve(opts.modelPath),{signal});
      const swift = swiftLaunch(repoRoot, opts,{model});
      try {
        return await runManaged(signal, 'python3', swift.args, swift.env, {...swift.config,startupMs},swift.assertCurrent);
      } finally {
        swift.cleanup();
      }
    }
    if (opts.backend === 'llama') {
      if(typeof opts.modelPath!=='string'||!opts.modelPath.trim())throw new Error('Choose a GGUF model file.');
      const requestedPath=resolve(opts.modelPath);
      // Even direct launch requests (without a picker preview) validate every
      // shard before releasing a currently running model. The warm validated
      // set cache makes this cheap; the external engine still owns admission.
      const model=prepared?.model??await inspectGgufSetAsync(requestedPath,{signal});
      assertGgufSetCurrent(model);
      const modelPath=model.file;
      if (!executable(llamaBin)) throw new Error('llama-server missing at ' + llamaBin + '. Set STRATA_LLAMA_SERVER_BIN.');
      const declared=model.m[model.arch+'.context_length'];
      const limit=Number.isSafeInteger(declared)&&declared>0?declared:null;
      const ctx = Number.isSafeInteger(opts.ctx) && opts.ctx > 0 ? opts.ctx : Math.min(4096,limit??4096);
      if(limit!==null&&ctx>limit)throw new Error(`Requested context ${ctx} exceeds the model's declared context ${limit}.`);
      const port = Number.isInteger(opts.port) ? opts.port : 8089;
      const alias = 'strata-local-' + createHash('sha256').update(modelPath).digest('hex').slice(0, 20);
      const env = backendEnvironment(process.env);
      // Disable inherited server settings that could redirect the bind or select a remote model.
      for (const key of Object.keys(env)) {
        const upper=key.toUpperCase();
        if(['LLAMA_ARG_','LLAMA_SERVER_','LLAMA_RPC_','GGML_RPC_'].some(prefix=>upper.startsWith(prefix))||
           upper==='GGML_CUDA_ENABLE_UNIFIED_MEMORY')delete env[key];
      }
      signal.throwIfAborted();
      const gpu2=opts.gpu2??'auto';
      if(opts.compressedKv===true)throw new Error('The external llama-server route cannot preserve native 2-bit KV compression.');
      if(opts.dflash2===true||opts.dflashModelPath&&opts.dflash2!==false)throw new Error('The external llama-server route cannot preserve the requested DFlash-2 drafter.');
      const explicitIds=env.STRATA_LLAMA_TARGET_DEVICES===undefined?null:env.STRATA_LLAMA_TARGET_DEVICES.split(',').map(x=>x.trim());
      // Discover capabilities before a requested adapter could be silently
      // ignored or before the resident model is released.
      const inputLoras=planExternalLoras(opts.loras,null);
      const key=createHash('sha256').update(JSON.stringify([llamaBinaryIdentity(llamaBin),model.file,model.files.map(f=>f.identity),ctx,port,gpu2,inputLoras.identities,Object.entries(env).sort(([a],[b])=>a.localeCompare(b))])).digest('hex');
      // Reopening an identical already-ready model need not destroy its VRAM
      // residency. This is opt-in and bound to the binary, all backing files,
      // context, requested placement and launch environment. No unverified
      // snapshot may establish readiness.
      if(opts.reuseIfRunning===true&&child&&launchKeys.get(child)===key&&snapshots.has(child)){
        const proc=child,live=await probeLive(activeConfig.port);
        signal.throwIfAborted();assertGgufSetCurrent(model);inputLoras.assertCurrent();
        if(proc===child&&live?.status==='ok'&&live.gpu_offload){
          operation.committed=true;
          const selection=activeConfig.chatSelection;
          if(!selection||!modelProviders?.list().connections.some(c=>c.id===selection.connectionId&&c.models.some(m=>m.id===selection.modelId)))ensureProviderRegistered(activeConfig.port,live,ctx);
          return collectStatus(proc,live);
        }
      }
      const discovery=await discoverLlamaTarget(llamaBin,env,signal,{explicitIds});
      inputLoras.assertCurrent();
      const loras=planExternalLoras(opts.loras,discovery.help);
      if(JSON.stringify(loras.identities)!==JSON.stringify(inputLoras.identities))throw new Error('LoRA adapter changed during preparation.');
      const cap=explicitVramCapMiB(kfdVramCapEnv(env));
      const bandwidth=env.STRATA_LLAMA_TARGET_BANDWIDTH_GBS;
      const bandwidthGbs=bandwidth===undefined?null:bandwidth.split(',').map(s=>s.trim()?Number(s):NaN);
      // A different backend/binary/visibility policy cannot establish that
      // its former ID refers to the same physical device.
      const identity=llamaBinaryIdentity(llamaBin);
      const receiptKey=JSON.stringify([env.CUDA_VISIBLE_DEVICES??null,env.ROCR_VISIBLE_DEVICES??null,env.HIP_VISIBLE_DEVICES??null,explicitIds]);
      const previousDevices=activeConfig?.placement?.deviceInventory??[];
      const reclaimableMib=activeConfig?.backend==='llama'&&activeConfig.deviceProbeIdentity===identity&&activeConfig.deviceReceiptKey===receiptKey
        ?Object.fromEntries([discovery.devices.amd,discovery.devices.nvidia].filter(Boolean).flatMap(dev=>
          previousDevices.some(old=>old.id===dev.id&&old.name===dev.name&&old.totalMib===dev.totalMib)&&
          Number.isFinite(activeConfig.modelBufferMib?.[dev.id])?[[dev.id,activeConfig.modelBufferMib[dev.id]]]:[])):null;
      const plan = (found,replacing,credit)=>planTargetGpu({...found,model,mode:gpu2,replacing,reclaimableMib:credit,ctx,bandwidthGbs,...(cap===null?{}:{amdCapMib:cap})});
      let placement;
      try{placement=plan(discovery,Boolean(child),reclaimableMib);}
      catch(err){
        // A resident model's allocation can include unreported KV/scratch.
        // Treat this as an advisory estimate only, then require a fresh
        // free-memory preflight after releasing the owned process.
        if(!child||reclaimableMib===null)throw err;
        placement=plan(discovery,true,null);
      }
      const baseArgs = ['--model', modelPath, '--host', DEFAULT_HOST, '--port', String(port), '--alias', alias,
        '--ctx-size', String(ctx), '--parallel', '1', '--no-webui', '--no-warmup',...loras.args];
      const args=[...baseArgs,...placement.args];
      let found=discovery;
      const config={ backend: 'llama', alias, port, ctx, startupMs, modelPath, dflash2: false, gpu2, loras:loras.identities.map(({path,scale})=>({path,scale})), placement,deviceProbeIdentity:identity,deviceReceiptKey:receiptKey };
      const refreshAfterRelease=child?async()=>{
        found=await discoverLlamaTarget(llamaBin,env,signal,{explicitIds});
        config.placement=plan(found,false,null);
        args.splice(baseArgs.length,args.length-baseArgs.length,...config.placement.args);
      }:null;
      return runManaged(signal, llamaBin, args, env, config,
        ()=>{assertGgufSetCurrent(model);found.assertCurrent();loras.assertCurrent();},key,refreshAfterRelease);
    }
    const binPath = opts.backend === 'kfd' ? findGlimmerKfdBinary(repoRoot) : findGlimmerBinary(repoRoot, { hipOnly: opts.backend === 'hip' });
    if (opts.backend === 'kfd' && !executable(binPath)) {
      throw new Error('Glimmer KFD が見つかりません。' + binPath);
    }
    if (!executable(binPath)) {
      throw new Error(`strata-glimmer binary not found at ${binPath}. Build with tools/FAST-BUILD-GLIMMER-LINUX.sh.`);
    }
    const assets = discoverAssets(findModelDir(),{force:true});
    const gpu2Mode = opts.gpu2 === 'cuda' || opts.gpu2 === 'off' || opts.gpu2 === 'auto'
      ? opts.gpu2
      : 'auto';
    const isKfdBin = resolve(binPath) === resolve(findGlimmerKfdBinary(repoRoot)) || /strata-glimmer-kfd$/.test(binPath);
    if (opts.backend === 'hip' && isKfdBin) throw new Error('Explicit HIP backend resolved to KFD.');
    if (!isKfdBin && gpu2Mode === 'cuda') throw new Error('CUDA layer split requires the KFD backend.');
    const secondaryGpu = !isKfdBin || gpu2Mode === 'off' ? null : await probeSecondaryNvidiaGpu({force:true});
    let modelPath = opts.modelPath && opts.modelPath !== 'auto' ? opts.modelPath : '';
    if (!modelPath) {
      const preferred = selectPreferredGlimmerModel(assets.baseModels, {
        secondaryGpu,
        gpu2Mode,
        fallbackBaseModel: assets.baseModel,
      });
      modelPath = preferred.path || assets.baseModel;
    }
    if (!modelPath || !fileStat(modelPath)) {
      throw new Error(`Muse Glimmer GGUF model not found: ${modelPath || '(unset)'}`);
    }
    const port = Number.isInteger(opts.port) && opts.port > 0 ? opts.port : DEFAULT_PORT;
    const defaultCtx = isKfdBin && !secondaryGpu?.available ? 32768 : DEFAULT_CTX;
    const ctx = Number.isSafeInteger(opts.ctx) && opts.ctx > 0 ? opts.ctx : defaultCtx;
    const compressedKv = opts.compressedKv === true;
    if (compressedKv && (!isKfdBin || ctx > 262144)) {
      throw new Error('KV 圧縮には Glimmer KFD と 256K 以下のコンテキストが必要です。');
    }
    const useDflash2 = opts.dflash2 !== false;
    const useReasoningGuard = opts.reasoningGuard !== false;
    const reasoningGuardReserve =
      Number.isInteger(opts.reasoningGuardReserve) && opts.reasoningGuardReserve >= 32
        ? opts.reasoningGuardReserve
        : 384;
    const dflashPath = useDflash2 ? (opts.dflashModelPath || assets.dflashModel) : '';
    const loras = Array.isArray(opts.loras) ? opts.loras : [];
    const ffnSplitNv = Number.isInteger(opts.ffnSplitNv) && opts.ffnSplitNv > 0 ? opts.ffnSplitNv : 0;
    const gpu2Fp32D2h = opts.gpu2Fp32D2h === true;


    const args = ['--serve', '--host', DEFAULT_HOST, '--port', String(port), '--ctx', String(ctx), '--model', modelPath];
    // Only strata-glimmer-kfd parses --no-reasoning-guard / --reasoning-guard-reserve / --gpu2;
    // passing them to strata-glimmer triggers unknown-argument exit in glimmer_main.cpp:672.
    if (useDflash2 && (!dflashPath || !fileStat(dflashPath))) {
      throw new Error('DFlash-2 model missing. Select a drafter or disable DFlash-2.');
    }
    if (isKfdBin) {
      if (loras.length) throw new Error('LoRA adapters are unavailable on KFD.');
      args.push('--hsaco-dir', kfdKernelDir(binPath));
      if (compressedKv) args.push('--kv-2bit');
      args.push('--dflash2', useDflash2 ? 'tree' : 'off');
      if (!useReasoningGuard) args.push('--no-reasoning-guard');
      else if (reasoningGuardReserve !== 384) {
        args.push('--reasoning-guard-reserve', String(reasoningGuardReserve));
      }
      if (gpu2Mode !== 'off') {
        args.push('--gpu2', gpu2Mode);
        if (ffnSplitNv > 0) args.push('--ffn-split-nv', String(ffnSplitNv));
        if (gpu2Fp32D2h) args.push('--gpu2-fp32-d2h');
      }
    }
    if (dflashPath) {
      args.push('--dflash-model', dflashPath);
    }
    for (const item of loras) {
      const p = typeof item === 'string' ? item : item?.path;
      const sc = typeof item === 'object' && item?.scale !== undefined ? item.scale : 1.0;
      if (!p || !fileStat(p)) throw new Error('LoRA adapter not found: ' + (p || '(unset)'));
      if (!Number.isFinite(sc) || sc < 0 || sc > 2) throw new Error('LoRA scale must be between 0 and 2.');
      args.push('--lora', sc === 1.0 ? p : `${p}:${sc}`);
    }

    const env = buildGlimmerLinuxLaunchEnv(process.env, {
      platform: opts.platform ?? process.platform,
      autoOpt: opts.autoOpt !== false,
    });
    if (isKfdBin) {
      Object.assign(env, kfdVramCapEnv(env));
      const cache = env.STRATA_KFD_CHAT_CACHE_MIB;
      if (cache !== undefined && (!/^[0-9]+$/.test(cache) || Number(cache) > 1024)) {
        throw new Error('STRATA_KFD_CHAT_CACHE_MIB must be an integer in [0, 1024]');
      }
    }
    if (!useReasoningGuard) {
      env.STRATA_REASONING_GUARD = '0';
    } else {
      env.STRATA_REASONING_GUARD_RESERVE = String(reasoningGuardReserve);
    }

    let nativeInputCheck=null;
    // Explicit experimental choices must pass the same compiled/artifact
    // contract. Legacy measured paths are unchanged when flags are absent.
    if(prepared?.model){
      const model=prepared.model;
      nativeInputCheck=()=>{
        assertGgufSetCurrent(model);
        if(prepared.proof){
          if(resolve(binPath)!==resolve(prepared.bin))throw new Error('Native projection binary selection changed.');
          prepared.proof.assertCurrent();
        }
      };
    }else if(/\.gguf$/i.test(modelPath)&&anyProjectionFlagEnabled(env)){
      const model=await inspectGgufSetAsync(resolve(modelPath),{signal});
      const {engine,engineWarning,experimentalWires,experimentalFfnWires}=classifyGguf(model,{env});
      if(engine!=='glimmer')throw new Error('Native Glimmer profile was not admitted: '+(engineWarning||model.arch));
      nativeInputCheck=()=>assertGgufSetCurrent(model);
      if(experimentalWires.length){
        if(!isKfdBin)throw new Error('Experimental native projections require the KFD binary.');
        const proof=await probeNativeProjectionCapabilities(binPath,kfdKernelDir(binPath),experimentalWires,env,signal,{mixed:gpu2Mode!=='off',mixedWires:experimentalFfnWires});
        nativeInputCheck=()=>{assertGgufSetCurrent(model);proof.assertCurrent();};
      }
    }

    const nativeFiles=[binPath,modelPath,...(dflashPath?[dflashPath]:[]),...loras.map(l=>typeof l==='string'?l:l.path)];
    if(isKfdBin){
      const dir=args[args.indexOf('--hsaco-dir')+1];
      for(const stem of ['glimmer_e2e','glimmer_dflash2','glimmer_attention'])nativeFiles.push(join(dir,stem+'_gfx1101.gfx1101.hsaco'));
    }
    const stamp=p=>{
      const st=statSync(p,{bigint:true});
      if(!st.isFile())throw new Error('Native launch input is not a regular file: '+p);
      return [st.dev,st.ino,st.size,st.mtimeNs,st.ctimeNs].join(':');
    };
    const identities=nativeFiles.map(p=>[p,stamp(p)]);
    const assertNative=()=>{nativeInputCheck?.();for(const [p,expected] of identities)if(stamp(p)!==expected)throw new Error('Native launch input changed: '+p);};
    return runManaged(signal, binPath, args, env, {
      backend: isKfdBin ? 'kfd' : 'hip',
      startupMs,port,
      ctx,
      modelPath,
      dflashPath,
      compressedKv,
      dflash2: useDflash2,
      reasoningGuard: useReasoningGuard,
      reasoningGuardReserve,
      gpu2: isKfdBin ? gpu2Mode : 'off',
      ffnSplitNv,
      gpu2Fp32D2h,
      loras: loras.map(l => (typeof l === 'string' ? { path: l, scale: 1.0 } : l)),
    },assertNative);
  }

  async function runManaged(signal, binPath, args, env, config, assertInputs = null, key = null, refreshAfterRelease = null) {
    signal.throwIfAborted();
    Object.assign(operation.info, { modelPath: config.modelPath, backend: config.backend });
    const reusePort = child && activeConfig?.port === config.port;
    if (!reusePort) config.port = await checkPort(config.port);
    signal.throwIfAborted();
    assertInputs?.();
    if (child) {
      operation.info.phase = 'releasing';
      await stopChild();
      signal.throwIfAborted();
    }
    if (reusePort) await checkPort(config.port);
    signal.throwIfAborted();
    if(refreshAfterRelease)await refreshAfterRelease();
    signal.throwIfAborted();
    const { port, ctx, modelPath } = config;
    args[args.indexOf('--port') + 1] = String(port);
    baseline = config.backend==='llama'&&config.placement.devices.every(d=>/^CUDA\d+$/i.test(d))?null:await vramBaseline();
    signal.throwIfAborted();
    assertInputs?.();
    lastError = '';
    activeConfig = config;
    const proc = spawn(binPath, args, { env, stdio: ['ignore', config.placement?'pipe':'ignore', 'pipe'] });
    child = proc;
    if(key!==null)launchKeys.set(proc,key);
    operation.proc = proc;
    operation.info.phase = 'loading';

    let stderrTail = '';
    const offload=config.placement?createOffloadReceipt(config.placement.devices):null;
    let spawnErr = null;
    proc.stderr?.on('data', chunk => {
      stderrTail = (stderrTail + String(chunk)).slice(-16384);
      offload?.push(chunk,'stderr');
    });
    proc.stdout?.on('data',chunk=>offload?.push(chunk,'stdout'));
    proc.on('error', err => {
      spawnErr = err;
      if (child !== proc) return;
      child = null;
      activeConfig = null;
      lastError = err?.message || String(err);
    });
    proc.on('exit', (code, sig) => {
      if (child !== proc) return;
      child = null;
      activeConfig = null;
      if (snapshots.has(proc)) {
        lastError = `${basename(binPath)} exited (${sig || code})`;
        modelLoadLog(dataDir, 'exit', modelPath, lastError);
      }
    });

    // Cold GGUF reads can exceed 30 seconds on a desktop.
    const deadline = Date.now() + config.startupMs;
    while (Date.now() < deadline) {
      signal.throwIfAborted();
      if (spawnErr) {
        throw new Error(`Failed to spawn ${basename(binPath)}: ${spawnErr.message || spawnErr}`);
      }
      if (proc.exitCode !== null || proc.signalCode) {
        throw new Error(stderrTail.trim() || `${basename(binPath)} exited early (${proc.signalCode || proc.exitCode})`);
      }
      if (child !== proc) throw new Error('Local model startup was superseded');
      const live = await probeLive(port,signal);
      signal.throwIfAborted();
      if (child === proc && live?.status === 'ok') {
        if(config.backend==='llama'){
          const observed=offload?.result();
          if(!observed || (config.placement.requestedLayers!==null&&observed.total!==config.placement.requestedLayers)){
            await stopChild();
            throw new Error('llama-server did not confirm all layers on the selected target GPU(s). No chat provider was registered.');
          }
          config.offloadReceipt=observed;
          config.modelBufferMib=offload.modelBufferMib();
          live.gpu_offload=observed;
          await observeLlamaContext(config,signal);
          signal.throwIfAborted();
          if(child!==proc)throw new Error('Local model startup was superseded');
          if(config.effectiveCtx!==undefined){
            live.max_ctx=config.effectiveCtx;
            live.reported_ctx=config.reportedCtx;
            live.context_evidence='server-reported';
          }
        }
        snapshots.set(proc, live);
        // Registration commits this launch. A late cancel must not unload
        // a model already made available to other chat windows.
        operation.committed = true;
        ensureProviderRegistered(port, live, ctx);
        return await collectStatus(proc, live);
      }
      await new Promise(r => setTimeout(r, 250));
    }
    if (child === proc) await stopChild();
    throw new Error(`Timed out waiting for ${basename(binPath)} on port ${port}\n${stderrTail.trim()}`);
  }

  async function cancel(id) {
    const task = operation;
    if (!task || task.info.id !== id || task.info.phase === 'stopping' || task.committed) {
      throw new Error('この読み込みはすでに終了しています。');
    }
    task.info.phase = 'cancelling';
    task.cancelled = true;
    task.controller.abort(new Error('Local model startup cancelled.'));
    await task.done.promise;
    return { ...await status(), cancelled: true };
  }

  async function stop() {
    if (operation) {
      const task = operation;
      if (task.info.phase !== 'stopping' && !task.committed) {
        task.info.phase = 'cancelling';
        task.controller.abort(new Error('Local model startup cancelled.'));
      }
      await task.done.promise;
      return stop();
    }
    if (!child) return status();
    const task = begin('stopping', activeConfig);
    try {
      await stopChild();
    } finally {
      finish(task);
    }
    return status();
  }

  async function stopChild() {
    if (!child) return;
    const proc = child;
    const previous = baseline;
    const previousConfig=activeConfig;
    child = null;
    activeConfig = null;
    const exited = new Promise(resolve => {
      if (proc.exitCode !== null || proc.signalCode) return resolve();
      proc.once('exit', () => resolve());
      proc.once('error', () => resolve());
    });
    try {
      proc.kill('SIGTERM');
    } catch {
      // ignore
    }
    let timer = null;
    await Promise.race([
      exited,
      new Promise(r => { timer = setTimeout(r, 2000); }),
    ]);
    if (timer) clearTimeout(timer);
    if (proc.exitCode === null && !proc.signalCode) {
      try {
        proc.kill('SIGKILL');
      } catch {
        // ignore
      }
      await Promise.race([exited, new Promise(r => setTimeout(r, 500))]);
    }
    if(proc.pid&&proc.exitCode===null&&!proc.signalCode){
      // A sent signal does not prove exit. Retain ownership so that a retry
      // cannot start another large model while this process may hold VRAM.
      child=proc;activeConfig=previousConfig;
      throw new Error('Previous model process has not exited. Refusing to start another model.');
    }
    await waitForVramRelease(previous);
  }

  async function updateLoraScale(index, scale) {
    const proc = child;
    if (!proc || operation || activeConfig?.backend !== 'hip' || !snapshots.has(proc)) throw new Error('No ready managed HIP model for LoRA.');
    if (!Number.isInteger(index) || index < 0 || index >= activeConfig.loras.length) throw new Error('Invalid LoRA index.');
    if (!Number.isFinite(scale) || scale < 0 || scale > 2) throw new Error('Invalid LoRA scale.');
    const port = activeConfig.port;
    const res = await fetch(`${baseUrlOf(port)}/v1/lora`, {
      method: 'POST', redirect: 'error', signal: AbortSignal.timeout(3000),
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ index, scale }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data?.error?.message || 'Failed to update LoRA scale');
    if (child !== proc || operation) throw new Error('Model changed during LoRA update.');
    activeConfig.loras[index] = { ...activeConfig.loras[index], scale };
    return data;
  }

  return { status, start, register, cancel, stop, updateLoraScale, basename };
}
