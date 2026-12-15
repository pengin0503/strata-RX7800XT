/**
 * Hardware detection.
 *
 * Real probes, cross-platform, never fatal: if a command is missing we fall back
 * to Node's os module and a CPU-only verdict. The onboarding wizard shows exactly
 * what was found.
 */
import os from 'node:os';
import { access, readFile } from 'node:fs/promises';
import { parseCpuTopology, parseWindowsProcessors, parseNvidiaDevices, detectDrmGpus } from './device-probes.mjs';
import { CONTEXT_TOKENS, VARIANTS, footprint } from './catalog.mjs';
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
const LOCAL_SUFFIX_RE = /\.local$/;
const DISPLAY_RE = /display/i;
const APPLE_RE = /apple/i;
const AMD_RE = /amd|radeon/i;
const INTEL_RE = /intel/i;
const NVIDIA_RE = /nvidia/i;
const RTX_3060_RE = /\brtx\s*3060\b/i;
const MB_RE = /MB/i;

/** Secondary NVIDIA RTX 3060 (12 GiB, sm_86) conservative CUDA headroom cap (11,264 MiB = 11.0 GiB). */
export const RTX_3060_SAFE_CUDA_CAP_MIB = 11264;
export const RTX_3060_SAFE_CUDA_CAP_GB = RTX_3060_SAFE_CUDA_CAP_MIB / 1024;

export function isRtx3060(nameOrDevice) {
  if (!nameOrDevice) return false;
  if (typeof nameOrDevice === 'string') return RTX_3060_RE.test(nameOrDevice);
  return RTX_3060_RE.test(String(nameOrDevice.name ?? '')) || String(nameOrDevice.arch ?? '').toLowerCase() === 'sm_86';
}

const PS_BASE_ARGS = ['-NoProfile', '-NonInteractive', '-Command'];
const PS_CPU_SCRIPT = utf8Script('Get-CimInstance Win32_Processor | Select-Object DeviceID,SocketDesignation,Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json -Compress');
const PS_GPU_SCRIPT = utf8Script('Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID | ConvertTo-Json -Compress');

let cached = null;
let cachedAt = 0;

function safeRound(value, decimals = 1) {
  const num = Number(value);
  return Number.isFinite(num) ? round(num, decimals) : 0;
}

function finiteVram(gpu) {
  const v = Number(gpu?.vramGb);
  return Number.isFinite(v) && v >= 0 ? v : 0;
}

export function invalidate() {
  cached = null;
  cachedAt = 0;
}

/**
 * The last detected hardware, synchronously.
 *
 * Callers that build config (the expert param list, for one) are synchronous and
 * cannot await a detection pass, but they still need to know how many cores the
 * machine has. Returns null before the first detection, so callers must have a
 * sensible fallback rather than assuming a machine shape.
 */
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
  const now = Date.now();
  if (!force && cached && now - cachedAt < CACHE_TTL_MS) return cached;

  const platform = process.platform;
  const arch = process.arch;
  // Tests only: STRATA_TEST_HARDWARE='{"totalGb":128,"freeGb":100,"gpus":[...]}' stands in for the probes, so a
  // test about routing or lifecycle does not depend on how much memory the machine running it has.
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

  cached = hw;
  cachedAt = Date.now();
  return hw;
}

/** Reclaimable memory, not just the free list. */
export async function availableMemoryGb(platform) {
  if (platform === 'linux') {
    try {
      const raw = await readFile('/proc/meminfo', 'utf8');
      const available = Number(MEM_AVAIL_RE.exec(raw)?.[1]);
      return Number.isFinite(available) && available > 0 ? available / KIB_PER_GIB : null;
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
    const raw = await probe('lscpu', ['-b', '-p=CPU,CORE,SOCKET']);
    const names = new Map();
    try {
      for (const block of (await readFile('/proc/cpuinfo', 'utf8')).split(/\n\s*\n/)) {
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
    } catch {}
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
        list.forEach((g, i) => {
          if (!g || typeof g !== 'object') return;
          const name = g.sppci_model ?? g._name ?? 'Apple GPU';
          if (!name || DISPLAY_RE.test(name)) return;
          const cores = Number(g.sppci_cores) || 0;
          const isApple = APPLE_RE.test(name);
          const unified = isApple && process.arch === 'arm64';
          const vramText = String(g.sppci_vram ?? g.spdisplays_vram ?? '');
          gpus.push({
            id: `metal:${i}`,
            index: i,
            vendor: isApple ? 'apple' : AMD_RE.test(name) ? 'amd' : INTEL_RE.test(name) ? 'intel' : 'unknown',
            name: cores ? `${name} (${cores}-core GPU)` : name,
            // Apple silicon shares system memory; Metal's default wired limit is ~75%.
            vramGb: unified ? safeRound(totalGb * 0.75, 1) : (Number.parseFloat(vramText) || 0) * (MB_RE.test(vramText) ? 1 / 1024 : 1),
            unified,
            backend: 'metal',
          });
        });
      } catch {
        /* fall through */
      }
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

  const smi = await probe('nvidia-smi', ['--query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version', '--format=csv,noheader,nounits']);
  for (const nv of parseNvidiaDevices(smi)) {
    if (!nv.arch && isRtx3060(nv)) nv.arch = 'sm_86';
    gpus.push(nv);
  }
  if (platform === 'linux') {
    const [drm, hasKfd] = await Promise.all([
      detectDrmGpus(),
      access('/dev/kfd').then(() => true, () => false),
    ]);
    const normBus = (b) => typeof b === 'string' ? b.trim().toLowerCase().replace(/^0000([0-9a-f]{4}:)/, '$1') : '';
    const byBus = new Map();
    for (const g of gpus) {
      const key = normBus(g.busId);
      if (key) byBus.set(key, g);
    }
    for (const gpu of drm) {
      const key = normBus(gpu.busId);
      const existing = key ? byBus.get(key) : null;
      if (existing) {
        existing.sensorPath = gpu.sensorPath;
        continue;
      }
      if (gpu.vendor === 'amd' && gpu.sensorPath) {
        try {
          const devId = (await readFile(`${gpu.sensorPath}/device`, 'utf8')).trim().toLowerCase();
          if (devId) gpu.deviceId = devId;
          if (devId === '0x747e') gpu.arch = 'gfx1101';
        } catch {}
        if (!(Number(gpu.vramGb) > 0)) {
          try {
            const vramBytes = Number((await readFile(`${gpu.sensorPath}/mem_info_vram_total`, 'utf8')).trim());
            if (Number.isFinite(vramBytes) && vramBytes > 0) gpu.vramGb = safeRound(vramBytes / GIB, 1);
          } catch {}
        }
        if (hasKfd && (finiteVram(gpu) >= 8 || gpu.deviceId === '0x747e')) {
          gpu.rocmReady = true;
        }
      }
      gpus.push(gpu);
    }
    // Tag AMD integrated GPUs (e.g. Ryzen 7 9700X Raphael/Granite Ridge iGPU <= 4 GB) as unified
    // when a discrete GPU (>= 8 GB or PCI 0x747e) is present, and order discrete GPUs first.
    const hasDiscrete = gpus.some((g) => !g.unified && (finiteVram(g) >= 8 || g.deviceId === '0x747e'));
    if (hasDiscrete) {
      for (const g of gpus) {
        if (g.vendor === 'amd' && g.deviceId !== '0x747e' && finiteVram(g) <= 4) {
          g.unified = true;
        }
      }
    }
    gpus.sort((a, b) => Number(Boolean(a.unified)) - Number(Boolean(b.unified)) || finiteVram(b) - finiteVram(a));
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

function pickAccelerator(gpus, cpu, totalGb) {
  const discreteGpus = gpus.filter((g) => g && g.backend !== 'cpu' && !g.unified);
  const candidates = discreteGpus.length > 0 ? discreteGpus : gpus.filter((g) => g && g.backend !== 'cpu');
  let best = null;
  for (const g of candidates) {
    if (!best || finiteVram(g) > finiteVram(best)) best = g;
  }
  if (best) {
    const profile = isRx7800Xt(best) ? reportingOsRuntimeProfile() : null;
    const secondary = discreteGpus.filter((g) => g !== best);
    const multiGpu = secondary.length > 0;
    const multiGpuMeta = multiGpu
      ? {
          multiGpu: true,
          discreteGpuCount: discreteGpus.length,
          combinedVramGb: safeRound(discreteGpus.reduce((sum, g) => sum + finiteVram(g), 0), 1),
          backends: [...new Set(discreteGpus.map((g) => g.backend).filter(Boolean))],
          heterogeneousMultiGpu: new Set(discreteGpus.map((g) => g.vendor).filter(Boolean)).size > 1,
          secondaryGpus: secondary.map((g) => ({
            id: g.id,
            vendor: g.vendor,
            name: g.name,
            vramGb: finiteVram(g),
            backend: g.backend,
            ...(g.arch ? { arch: g.arch } : {}),
            ...(isRtx3060(g) ? { safeCudaCapMib: RTX_3060_SAFE_CUDA_CAP_MIB, safeCudaCapGb: RTX_3060_SAFE_CUDA_CAP_GB } : {}),
          })),
        }
      : {};
    return {
      backend: best.backend,
      label: best.name,
      usableVramGb: finiteVram(best),
      unified: Boolean(best.unified),
      ...(profile ? { safeHipCapMib: profile.vramCapMiB, safeHipCapGb: profile.vramCapGiB } : {}),
      ...(isRtx3060(best) ? { safeCudaCapMib: RTX_3060_SAFE_CUDA_CAP_MIB, safeCudaCapGb: RTX_3060_SAFE_CUDA_CAP_GB } : {}),
      ...multiGpuMeta,
    };
  }
  return {
    backend: 'cpu',
    label: `${String(cpu?.model ?? 'CPU').split('@')[0].trim()} (CPU only)`,
    usableVramGb: safeRound(totalGb * 0.5, 1),
    unified: true,
  };
}

function buildChecks(hw) {
  const checks = [];
  const accel = hw.accelerator;

  checks.push(
    accel.backend === 'cpu'
      ? {
          id: 'gpu',
          label: 'GPU and driver',
          state: 'warn',
          detail: 'No GPU accelerator found — Strata will run on the CPU',
          value: accel.label,
        }
      : {
          id: 'gpu',
          label: 'GPU and driver',
          state: 'pass',
          detail: accel.multiGpu
            ? `Compatible multi-GPU setup (${accel.discreteGpuCount} GPUs · ${accel.combinedVramGb} GB combined VRAM)`
            : 'Compatible GPU found',
          value: accel.multiGpu
            ? `${accel.label} + ${accel.secondaryGpus.map((g) => g.name).join(' + ')}`
            : `${accel.label} · ${accel.backend}`,
        },
  );

  const total = hw.memory.totalGb;
  checks.push(
    total >= 32
      ? { id: 'memory', label: 'System memory', state: 'pass', detail: 'Enough for recommended model', value: `${Math.round(total)} GB` }
      : total >= 16
        ? { id: 'memory', label: 'System memory', state: 'pass', detail: 'Enough for the smallest model', value: `${Math.round(total)} GB` }
        : { id: 'memory', label: 'System memory', state: 'fail', detail: 'Below the 16 GB minimum', value: `${Math.round(total)} GB` },
  );

  const cores = hw.cpu.cores;
  checks.push(
    cores >= 8
      ? { id: 'cpu', label: 'CPU', state: 'pass', detail: 'Supported', value: `${cores} cores` }
      : cores >= 4
        ? { id: 'cpu', label: 'CPU', state: 'pass', detail: 'Supported, slower prompt reading', value: `${cores} cores` }
        : { id: 'cpu', label: 'CPU', state: 'warn', detail: 'Few cores — expect slow prompt reading', value: `${cores} cores` },
  );

  const free = hw.disk.freeGb;
  checks.push(
    free >= 60
      ? { id: 'storage', label: 'Free storage', state: 'pass', detail: 'Space available', value: `${Math.round(free)} GB free` }
      : free >= 25
        ? { id: 'storage', label: 'Free storage', state: 'pass', detail: 'Enough for one model', value: `${Math.round(free)} GB free` }
        : { id: 'storage', label: 'Free storage', state: 'warn', detail: 'Tight — pick the smallest variant', value: `${Math.round(free)} GB free` },
  );

  return checks;
}

function buildVerdict(hw) {
  const failed = hw.checks.filter((c) => c.state === 'fail');
  const warned = hw.checks.filter((c) => c.state === 'warn');
  if (failed.length) {
    return {
      ok: false,
      headline: 'This computer is below the minimum.',
      detail: `${failed.map((f) => f.label).join(' and ')} need attention before a model will fit.`,
    };
  }
  if (warned.length) {
    return {
      ok: true,
      headline: 'This computer can run Strata.',
      detail: `${warned.map((w) => w.label).join(' and ')} ${warned.length > 1 ? 'are' : 'is'} a limit — Strata will pick a lighter model.`,
    };
  }
  return {
    ok: true,
    headline: 'This computer can run Strata comfortably.',
    detail: 'Everything needed for the recommended model is present.',
  };
}

/**
 * Recommend the heaviest variant that still fits fast memory at the default
 * context, using the same footprint maths the tuning screen shows. When nothing
 * fits, fall back to the smallest tier rather than the biggest.
 */
function recommend(hw) {
  const totalMem = Number.isFinite(hw?.memory?.totalGb) ? hw.memory.totalGb : 0;
  const usableVram = Number.isFinite(hw?.accelerator?.usableVramGb) ? hw.accelerator.usableVramGb : 0;
  const usable = hw?.accelerator?.unified
    ? totalMem * 0.72
    : usableVram + totalMem * 0.35;
  const ctx = CONTEXT_TOKENS.recommended;

  let bestViable = null, bestViableGb = -1;
  let smallest = null, smallestGb = Infinity;
  for (const v of VARIANTS) {
    const totalGb = footprint(v, ctx).totalGb;
    if (!Number.isFinite(totalGb)) continue;
    if (totalGb <= usable && totalGb > bestViableGb) { bestViable = v; bestViableGb = totalGb; }
    if (totalGb < smallestGb) { smallest = v; smallestGb = totalGb; }
  }
  return bestViable?.id ?? smallest?.id ?? VARIANTS[0]?.id ?? '';
}

function platformLabel(platform) {
  return platform === 'darwin' ? 'macOS' : platform === 'win32' ? 'Windows' : platform === 'linux' ? 'Linux' : platform;
}
