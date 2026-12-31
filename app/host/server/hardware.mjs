/**
 * Hardware detection.
 *
 * Real probes, cross-platform, never fatal: if a command is missing we fall back
 * to Node's os module and a CPU-only verdict.
 */
import os from 'node:os';
import { access, readFile } from 'node:fs/promises';
import {constants} from 'node:fs';
import { parseCpuTopology, parseWindowsProcessors, parseNvidiaDevices, detectDrmGpus, normalizePciBus, readKfdTopology, amdUnifiedByIdentity } from './device-probes.mjs';
import { CONTEXT_TOKENS, VARIANTS, footprint, refreshLocalCatalog } from './catalog.mjs';
import { MODELS_DIR, diskFreeGb, diskTotalGb } from './store.mjs';
import { probe, round } from './util.mjs';
import { utf8Script } from './powershell-utf8.mjs';
import { reportingOsRuntimeProfile } from './rx7800xt/os-runtime-profile.mjs';
import { DX_ADAPTERS_SCRIPT, isRx7800Xt, parseDxAdapters, windowsOtherGpus } from './windows-gpu.mjs';

const GIB = 1024 ** 3;
const KIB_PER_GIB = 1024 ** 2;
const CACHE_TTL_MS = 30_000;
const MEM_AVAIL_RE = /MemAvailable:\s+(\d+)/;
const PAGE_SIZE_RE = /page size of (\d+)/;
const VM_STAT_PAGES_RE = /Pages (?:free|inactive|speculative|purgeable):\s+(\d+)/g;
const CPUINFO_BLOCK_RE = /\n\s*\n/;
const LOCAL_SUFFIX_RE = /\.local$/;
const DISPLAY_RE = /display/i;
const APPLE_RE = /apple/i;
const AMD_RE = /amd|radeon/i;
const INTEL_RE = /intel/i;
const NVIDIA_RE = /nvidia/i;
const RTX_3060_RE = /\brtx\s*3060\b(?!\s*ti\b)/i;
const MB_RE = /MB/i;

/** Secondary NVIDIA RTX 3060 (12 GiB, sm_86) conservative CUDA headroom cap (11,264 MiB = 11.0 GiB). */
export const RTX_3060_SAFE_CUDA_CAP_MIB = 11264;
export const RTX_3060_SAFE_CUDA_CAP_GB = RTX_3060_SAFE_CUDA_CAP_MIB / 1024;

export function isRtx3060(nameOrDevice) {
  if (!nameOrDevice) return false;
  if (typeof nameOrDevice === 'string') return RTX_3060_RE.test(nameOrDevice);
  return nameOrDevice.vendor==='nvidia'&&RTX_3060_RE.test(String(nameOrDevice.name??''));
}

const PS_BASE_ARGS = ['-NoProfile', '-NonInteractive', '-Command'];
const PS_CPU_SCRIPT = utf8Script('Get-CimInstance Win32_Processor | Select-Object DeviceID,SocketDesignation,Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress');
const PS_GPU_SCRIPT = utf8Script('Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID | ConvertTo-Json -Compress');

let cached = null;
let cachedAt = 0;
let inflight = null, probeGeneration=0;

function safeRound(value, decimals = 1) {
  const num = Number(value);
  return Number.isFinite(num) ? round(num, decimals) : 0;
}

function finiteVram(gpu) {
  const v = Number(gpu?.vramTotalGb??gpu?.vramGb);
  return Number.isFinite(v) && v >= 0 ? v : 0;
}

function normBus(b) {
  return normalizePciBus(b)??'';
}

export function invalidate() {
  cached = null;
  cachedAt = 0;
  inflight = null;
  ++probeGeneration;
}

/** The last detected hardware, synchronously (returns null before the first detection). */
export function cachedHardware() {
  return cached ?? null;
}

function testHardware() {
  const raw = process.env.STRATA_TEST_HARDWARE;
  if (!raw) return null;
  try {
    const value = JSON.parse(raw);
    return value && typeof value === 'object' && !Array.isArray(value) ? value : null;
  } catch {
    return null;
  }
}

export async function detect({ force = false } = {}) {
  if (!force) {
    if (inflight) return inflight;
    if (cached && Date.now() - cachedAt < CACHE_TTL_MS) return cached;
  }
  const generation=++probeGeneration;
  const run=runDetect().then(hw=>{
    // A slow probe that started before force-refresh/invalidate must not
    // replace the newer inventory (e.g. after a hot-plug).
    if(generation===probeGeneration){cached=hw;cachedAt=Date.now();}
    return hw;
  });
  inflight=run;
  try{return await run;}finally{if(inflight===run)inflight=null;}
}

async function runDetect() {
  const platform = process.platform;
  const arch = process.arch;
  const forced = testHardware();
  const forcedTotal = Number(forced?.totalGb);
  const rawOsTotal = os.totalmem() / GIB;
  const totalGb = Number.isFinite(forcedTotal) && forcedTotal > 0 ? forcedTotal : (Number.isFinite(rawOsTotal) && rawOsTotal > 0 ? rawOsTotal : 0);
  // os.freemem() ignores reclaimable pages, which reads as "0 GB free" on macOS.
  const [freeGbProbe, cpu, rawGpus] = await Promise.all([
    forced?.freeGb !== undefined ? Promise.resolve(Number(forced.freeGb)) : availableMemoryGb(platform),
    detectCpu(platform),
    Array.isArray(forced?.gpus)
      ? Promise.resolve(forced.gpus.filter((g) => g && typeof g === 'object').map((g, i) => ({ ...g, index: i })))
      : detectGpus(platform, totalGb),
  ]);
  const gpus = Array.isArray(rawGpus) ? rawGpus : [];
  const rawFreeGb = Number.isFinite(freeGbProbe) ? freeGbProbe : os.freemem() / GIB;
  const freeGb = Math.max(0, Math.min(totalGb, Number.isFinite(rawFreeGb) ? rawFreeGb : 0));
  const accelerator = pickAccelerator(gpus, cpu, totalGb);

  const hw = {
    probedAt: new Date().toISOString(),
    host: {
      name: os.hostname().replace(LOCAL_SUFFIX_RE, ''),
      platform: platformLabel(platform),
      release: os.release(),
      arch,
      app: process.version,
    },
    cpu,
    processors: cpu.processors,
    memory: {
      totalGb: safeRound(totalGb, 1),
      freeGb: safeRound(freeGb, 1),
      usedGb: safeRound(Math.max(0, totalGb - freeGb), 1),
      pressure: totalGb > 0 && freeGb / totalGb > 0.35 ? 'low' : totalGb > 0 && freeGb / totalGb > 0.18 ? 'medium' : 'high',
    },
    disk: {
      path: MODELS_DIR,
      totalGb: safeRound(diskTotalGb(MODELS_DIR), 0),
      freeGb: safeRound(diskFreeGb(MODELS_DIR), 0),
      modelsDir: MODELS_DIR,
    },
    gpus,
    accelerator,
    checks: [],
    verdict: { ok: true, headline: '', detail: '' },
    recommendedVariantId: '',
  };

  hw.checks = buildChecks(hw);
  hw.verdict = buildVerdict(hw);
  hw.recommendedVariantId = recommend(hw);

  return hw;
}

/** Reclaimable memory, not just the free list. */
export async function availableMemoryGb(platform) {
  if (platform === 'linux') {
    try {
      const raw = await readFile('/proc/meminfo', 'utf8');
      const available = Number(MEM_AVAIL_RE.exec(raw)?.[1]);
      return Number.isFinite(available) && available >= 0 ? available / KIB_PER_GIB : null;
    } catch { return null; }
  }
  if (platform !== 'darwin') return null;
  const out = await probe('vm_stat', []);
  if (!out) return null;
  const parsedPageSize = Number(PAGE_SIZE_RE.exec(out)?.[1] ?? 4096);
  const pageSize = Number.isFinite(parsedPageSize) && parsedPageSize > 0 ? parsedPageSize : 4096;
  let reclaimable = 0;
  VM_STAT_PAGES_RE.lastIndex = 0;
  for (let m; (m = VM_STAT_PAGES_RE.exec(out)) !== null;) {
    const pages = Number(m[1]);
    if (Number.isFinite(pages) && pages > 0) reclaimable += pages;
  }
  return reclaimable > 0 ? (reclaimable * pageSize) / GIB : null;
}

async function detectCpu(platform) {
  const logical = os.cpus() || [], threads = logical.length || 1;
  let model = logical[0]?.model?.trim() || 'Unknown processor';
  const ghz = safeRound((logical[0]?.speed ?? 0) / 1000, 2);
  let processors = [];
  if (platform === 'darwin') {
    const [brand, physical, threadCount, packages] = await Promise.all([
      probe('sysctl', ['-n', 'machdep.cpu.brand_string']),
      probe('sysctl', ['-n', 'hw.physicalcpu']),
      probe('sysctl', ['-n', 'hw.logicalcpu']),
      probe('sysctl', ['-n', 'hw.packages']),
    ]);
    if (brand) model = brand;
    const cores = Number(physical), count = Number(packages), totalThreads = Number(threadCount) || threads;
    if (Number.isFinite(cores) && Number.isFinite(count) && cores > 0 && count > 0 && cores % count === 0 && totalThreads % count === 0) {
      const logicalIds = count === 1 ? logical.map((_, index) => index) : null;
      processors = Array.from({ length: count }, (_, i) => ({
        id: `socket-${i}`, socket: String(i), model, cores: cores / count, threads: totalThreads / count, arch: process.arch, ghz,
        ...(logicalIds ? { logicalIds } : {}),
      }));
    }
  } else if (platform === 'linux') {
    const [raw, cpuinfo] = await Promise.all([
      probe('lscpu', ['-b', '-p=CPU,CORE,SOCKET']),
      readFile('/proc/cpuinfo', 'utf8').catch(() => ''),
    ]);
    const names = new Map();
    if (cpuinfo) {
      for (const block of cpuinfo.split(CPUINFO_BLOCK_RE)) {
        let physicalId = '', modelName = '';
        for (const line of block.split('\n')) {
          const i = line.indexOf(':');
          if (i < 0) continue;
          const k = line.slice(0, i).trim();
          if (k === 'physical id') physicalId = line.slice(i + 1).trim();
          else if (k === 'model name') modelName = line.slice(i + 1).trim();
        }
        if (physicalId && modelName) names.set(physicalId, modelName);
      }
    }
    processors = parseCpuTopology(raw, model, process.arch, ghz, names);
  } else if (platform === 'win32') {
    const raw = await probe('powershell.exe', [...PS_BASE_ARGS, PS_CPU_SCRIPT]);
    processors = parseWindowsProcessors(raw, process.arch);
  }
  const names = new Set();
  let totalCores = 0, totalThreads = 0;
  for (const p of processors) {
    names.add(p.model);
    if (Number.isFinite(p.cores) && p.cores > 0) totalCores += p.cores;
    if (Number.isFinite(p.threads) && p.threads > 0) totalThreads += p.threads;
  }
  const uniqueNames = [...names];
  return {
    model: uniqueNames.length === 1 ? uniqueNames[0] : uniqueNames.length > 1 ? uniqueNames.join(' + ') : model,
    cores: processors.length && totalCores > 0 ? totalCores : threads,
    threads: processors.length && totalThreads > 0 ? totalThreads : threads,
    arch: process.arch,
    ghz,
    processors,
    topologyKnown: !!processors.length,
  };
}

async function detectGpus(platform, totalGb) {
  const gpus = [];

  if (platform === 'darwin') {
    const raw = await probe('system_profiler', ['SPDisplaysDataType', '-json'], 8000);
    if (raw) {
      try {
        const parsed = JSON.parse(raw);
        const list = Array.isArray(parsed?.SPDisplaysDataType) ? parsed.SPDisplaysDataType : [];
        for (let i = 0; i < list.length; i++) {
          const g = list[i];
          if (!g || typeof g !== 'object') continue;
          const name = g.sppci_model ?? g._name ?? 'Apple GPU';
          if (!name || DISPLAY_RE.test(name)) continue;
          const cores = Number(g.sppci_cores) || 0;
          const isApple = APPLE_RE.test(name);
          const unified = isApple && process.arch === 'arm64';
          const vramText = String(g.sppci_vram ?? g.spdisplays_vram ?? '');
          gpus.push({
            id: `metal:${i}`,
            index: i,
            vendor: isApple ? 'apple' : AMD_RE.test(name) ? 'amd' : INTEL_RE.test(name) ? 'intel' : 'unknown',
            name: cores ? `${name} (${cores}-core GPU)` : name,
            vramGb: unified ? safeRound(totalGb * 0.75, 1) : (Number.parseFloat(vramText) || 0) * (MB_RE.test(vramText) ? 1 / 1024 : 1),
            unified,
            backend: 'metal',
          });
        }
      } catch { /* fall through */ }
    }
    if (!gpus.length && process.arch === 'arm64') {
      const chip = await probe('sysctl', ['-n', 'machdep.cpu.brand_string']);
      gpus.push({
        id: 'metal:0',
        index: 0,
        vendor: 'apple',
        name: chip || 'Apple silicon GPU',
        vramGb: safeRound(totalGb * 0.75, 1),
        unified: true,
        backend: 'metal',
      });
    }
  }

  // Include actual driver compute capability and free capacity. Older
  // drivers may not implement the combined query; retain the legacy probe
  // without inferring an architecture from an Ampere product family.
  const smiFields='index,uuid,pci.bus_id,name,memory.total,driver_version';
  const smiPromise=(async()=>{
    const out=await probe('nvidia-smi',['--query-gpu='+smiFields+',compute_cap,memory.free','--format=csv,noheader,nounits']);
    if(out&&parseNvidiaDevices(out).length)return out;
    return probe('nvidia-smi',['--query-gpu='+smiFields,'--format=csv,noheader,nounits']);
  })();
  if (platform === 'linux') {
    const [smi, drm, hasKfd, topology] = await Promise.all([
      smiPromise,
      detectDrmGpus(),
      access('/dev/kfd',constants.R_OK|constants.W_OK).then(() => true, () => false),
      readKfdTopology(),
    ]);
    for (const nv of parseNvidiaDevices(smi)) {
      if (!nv.arch && isRtx3060(nv)) {nv.arch='sm_86';nv.archEvidence='product';}
      gpus.push(nv);
    }
    const byBus=new Map(gpus.map(g=>[normBus(g.busId),g]).filter(([key])=>key));
    for(const gpu of drm){
      const key=normBus(gpu.busId),existing=key?byBus.get(key):null;
      if(existing){existing.sensorPath=gpu.sensorPath;continue;}
      if(gpu.vendor==='amd'){
        const kfd=key?topology.get(key):null;
        if(kfd){gpu.arch=kfd.arch;gpu.archEvidence='kfd-topology';}
        else if(gpu.deviceId==='0x747e'){gpu.arch='gfx1101';gpu.archEvidence='pci-device';}
        if(amdUnifiedByIdentity(gpu))gpu.unified=true;
        // A single /dev/kfd node is not proof every AMD adapter has compute.
        if(hasKfd&&kfd)gpu.kfdReady=true;
      }
      gpus.push(gpu);
      if(key)byBus.set(key,gpu);
    }
    gpus.sort((a,b)=>Number(Boolean(a.unified))-Number(Boolean(b.unified))||finiteVram(b)-finiteVram(a));
  } else {
    const smi = await smiPromise;
    for (const nv of parseNvidiaDevices(smi)) {
      if (!nv.arch && isRtx3060(nv)) {nv.arch='sm_86';nv.archEvidence='product';}
      gpus.push(nv);
    }
  }

  if (platform === 'win32') {
    const raw = await probe('powershell.exe', [...PS_BASE_ARGS, PS_GPU_SCRIPT]);
    if (raw) try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object') throw new Error('empty');
      const hasNvidia = gpus.some(g => g.vendor === 'nvidia');
      const rows = (Array.isArray(parsed) ? parsed : [parsed]).filter(row => row?.Name && !(hasNvidia && NVIDIA_RE.test(row.Name)));
      const dx = rows.length ? parseDxAdapters(await probe('powershell.exe', [...PS_BASE_ARGS, DX_ADAPTERS_SCRIPT], 8000)) : [];
      for (const card of windowsOtherGpus(rows, dx)) gpus.push({ ...card, index: gpus.length, unified: false, backend: 'vulkan' });
    } catch {}
  }
  for (let i = 0; i < gpus.length; i++) gpus[i].index = i;

  return gpus;
}

export function rtx3060CapacityProfile(gpu){
 if(!isRtx3060(gpu)||finiteVram(gpu)<11.9||finiteVram(gpu)>12.1)return {};
 return {safeCudaCapMib:RTX_3060_SAFE_CUDA_CAP_MIB,safeCudaCapGb:RTX_3060_SAFE_CUDA_CAP_GB};
}
export function pickAccelerator(gpus, cpu, totalGb) {
  const discreteGpus = [];
  let best = null, bestVram = -1, fallbackBest = null, fallbackVram = -1;
  for (const g of gpus) {
    if (!g || g.backend === 'cpu') continue;
    const vram = finiteVram(g);
    if (!g.unified) {
      discreteGpus.push(g);
      if (!best || vram > bestVram) { best = g; bestVram = vram; }
    } else if (!fallbackBest || vram > fallbackVram) {
      fallbackBest = g; fallbackVram = vram;
    }
  }
  const chosen = best ?? fallbackBest;
  if (chosen) {
    const profile = isRx7800Xt(chosen)&&finiteVram(chosen)>=15.9&&finiteVram(chosen)<=16.1 ? reportingOsRuntimeProfile() : null;
    const result = {
      backend: chosen.backend,
      label: chosen.name,
      usableVramGb: finiteVram(chosen),
      unified: Boolean(chosen.unified),
      ...(profile ? { safeHipCapMib: profile.vramCapMiB, safeHipCapGb: profile.vramCapGiB } : {}),
      ...rtx3060CapacityProfile(chosen),
      ...(Number.isFinite(chosen.freeVramGb)?{freeVramGb:chosen.freeVramGb}:{}),
    };
    if (discreteGpus.length > 1) {
      let combinedVram = 0, combinedFree=0, freeKnown=true;
      const backends = new Set();
      const vendors = new Set();
      const secondaryGpus = [];
      for (const g of discreteGpus) {
        const vram = finiteVram(g);
        combinedVram += vram;
        if(Number.isFinite(g.freeVramGb))combinedFree+=g.freeVramGb;else freeKnown=false;
        if (g.backend) backends.add(g.backend);
        if (g.vendor) vendors.add(g.vendor);
        if (g !== chosen) {
          secondaryGpus.push({
            id: g.id, vendor: g.vendor, name: g.name, vramGb: vram, backend: g.backend,
            ...(g.arch ? { arch: g.arch } : {}),
            ...rtx3060CapacityProfile(g),
            ...(Number.isFinite(g.freeVramGb)?{freeVramGb:g.freeVramGb}:{}),
          });
        }
      }
      if (secondaryGpus.length > 0) {
        result.multiGpu = true;
        result.discreteGpuCount = discreteGpus.length;
        result.combinedVramGb = safeRound(combinedVram, 1);
        if(freeKnown)result.combinedFreeVramGb=combinedFree;
        result.backends = [...backends];
        result.heterogeneousMultiGpu = vendors.size > 1;
        result.secondaryGpus = secondaryGpus;
      }
    }
    return result;
  }
  return {
    backend: 'cpu',
    label: `${String(cpu?.model ?? 'CPU').split('@')[0].trim()} (CPU only)`,
    usableVramGb: safeRound(totalGb * 0.5, 1),
    unified: true,
  };
}

const mkCheck = (id, label, state, detail, value) => ({ id, label, state, detail, value });

function buildChecks(hw) {
  const accel = hw.accelerator;
  const total = hw.memory.totalGb;
  const cores = hw.cpu.cores;
  const free = hw.disk.freeGb;
  return [
    accel.backend === 'cpu'
      ? mkCheck('gpu', 'GPU and driver', 'warn', 'No GPU accelerator found — choose a compatible execution backend', accel.label)
      : mkCheck(
          'gpu', 'GPU and driver', 'pass',
          accel.multiGpu ? `Detected multi-GPU setup (${accel.discreteGpuCount} GPUs · ${accel.combinedVramGb} GB combined VRAM; execution support depends on the engine)` : 'GPU detected; execution support depends on the engine',
          accel.multiGpu ? `${accel.label} + ${accel.secondaryGpus.map((g) => g.name).join(' + ')}` : `${accel.label} · ${accel.backend}`,
        ),
    total >= 32
      ? mkCheck('memory', 'System memory', 'pass', 'Enough for recommended model', `${Math.round(total)} GB`)
      : total >= 16
        ? mkCheck('memory', 'System memory', 'pass', 'Enough for the smallest model', `${Math.round(total)} GB`)
        : mkCheck('memory', 'System memory', 'warn', 'Below the default model recommendation; smaller models may fit', `${Math.round(total)} GB`),
    cores >= 8
      ? mkCheck('cpu', 'CPU', 'pass', 'Supported', `${cores} cores`)
      : cores >= 4
        ? mkCheck('cpu', 'CPU', 'pass', 'Supported, slower prompt reading', `${cores} cores`)
        : mkCheck('cpu', 'CPU', 'warn', 'Few cores — expect slow prompt reading', `${cores} cores`),
    free >= 60
      ? mkCheck('storage', 'Free storage', 'pass', 'Space available', `${Math.round(free)} GB free`)
      : free >= 25
        ? mkCheck('storage', 'Free storage', 'pass', 'Enough for one model', `${Math.round(free)} GB free`)
        : mkCheck('storage', 'Free storage', 'warn', 'Tight — pick the smallest variant', `${Math.round(free)} GB free`),
  ];
}

function buildVerdict(hw) {
  const failed = [], warned = [];
  for (const c of hw.checks) {
    if (c.state === 'fail') failed.push(c.label);
    else if (c.state === 'warn') warned.push(c.label);
  }
  if (failed.length) {
    return {
      ok: false,
      headline: 'This computer is below the minimum.',
      detail: `${failed.join(' and ')} need attention before a model will fit.`,
    };
  }
  if (warned.length) {
    return {
      ok: true,
      headline: 'This computer can run Strata.',
      detail: `${warned.join(' and ')} ${warned.length > 1 ? 'are' : 'is'} a limit — Strata will pick a lighter model.`,
    };
  }
  return {
    ok: true,
    headline: 'This computer can run Strata comfortably.',
    detail: 'Everything needed for the recommended model is present.',
  };
}

/** Recommend the heaviest variant that fits fast memory at default context, falling back to smallest. */
export function recommend(hw) {
  refreshLocalCatalog();
  const totalMem = Number.isFinite(hw?.memory?.totalGb) ? hw.memory.totalGb : 0;
  const usableVram = Number.isFinite(hw?.accelerator?.usableVramGb) ? hw.accelerator.usableVramGb : 0;
  const freeRam=Number.isFinite(hw?.memory?.freeGb)?Math.max(0,hw.memory.freeGb):totalMem;
  const plannedVram=Number.isFinite(hw?.accelerator?.freeVramGb)?Math.min(usableVram,hw.accelerator.freeVramGb):usableVram;
  const usable = hw?.accelerator?.unified ? Math.min(freeRam,totalMem*.72) : plannedVram + Math.min(freeRam,totalMem*.35);
  const ctx = CONTEXT_TOKENS.recommended;

  let bestViable = null, bestViableGb = -1;
  let smallest = null, smallestGb = Infinity;
  for (const v of VARIANTS) {
    const totalGb = footprint(v, Math.min(ctx,v.contextMax??ctx)).totalGb;
    if (!Number.isFinite(totalGb)) continue;
    if (totalGb <= usable && totalGb > bestViableGb) { bestViable = v; bestViableGb = totalGb; }
    if (totalGb < smallestGb) { smallest = v; smallestGb = totalGb; }
  }
  return bestViable?.id ?? smallest?.id ?? VARIANTS[0]?.id ?? '';
}

function platformLabel(platform) {
  return platform === 'darwin' ? 'macOS' : platform === 'win32' ? 'Windows' : platform === 'linux' ? 'Linux' : platform;
}
