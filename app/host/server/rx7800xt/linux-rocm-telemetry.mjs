/**
 * Linux Native ROCm 10.2 Telemetry Bridge for AMD Radeon RX 7800 XT (gfx1101)
 *
 * Equivalent to Windows HWiNFO64 Shared Memory/CSV bridge for Strata Desktop UI
 * (`Rx7800XtDrawer.tsx`) and Thermal-Power Roofline Shifter (`thermal-roofline-shifter.mjs`).
 *
 * Zero external dependencies — Node.js standard ESM modules only.
 *
 * Hard invariants enforced:
 * - Dual-GPU filtering: selects ONLY discrete RX 7800 XT (`vendor === 0x1002`,
 *   `device === 0x747e` or `amdgpu` + `gfx1101` / `VRAM >= 15 GiB`), strictly
 *   rejecting Ryzen 7 9700X iGPU (512 MiB–2 GiB VRAM).
 * - Display output auto-detection:
 *     - Any `cardX-*\/status === "connected"`  -> `linux_rocm_display`  (15,360 MiB cap)
 *     - All `cardX-*\/status === "disconnected"` -> `linux_rocm_headless` (15,872 MiB cap)
 * - Fail-closed sensor validation: NaN, Infinity, negative numbers, or out-of-range
 *   sentinels are converted to `null` and trip `failClosed: true`.
 * - Strict 0-SSD invariant monitoring via `/proc/meminfo` (`swapUsedMiB === 0`).
 */

import { existsSync } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import path from 'node:path';
import { spawn } from 'node:child_process';

export const TELEMETRY_SCHEMA_VERSION = 'strata.rx7800xt.telemetry.v1';

export const RX7800XT_CONSTANTS = Object.freeze({
  PCI_VENDOR_AMD: '0x1002',
  PCI_VENDOR_NVIDIA: '0x10de',
  PCI_DEVICE_RX7800XT: '0x747e',
  GFX_TARGET: 'gfx1101',
  MIN_DISCRETE_VRAM_BYTES: 15 * 1024 * 1024 * 1024, // 15 GiB (excludes 512 MiB–2 GiB iGPU)
  PPT_LIMIT_W: 212,
  T_MEM_LIMIT_C: 84,
  DEFAULT_JPY_PER_KWH: 31,
  MAX_VALID_TEMP_C: 150,
  MAX_VALID_POWER_W: 1000,
  MAX_VALID_BUSY_PERCENT: 100,
  MAX_VALID_SCLK_MHZ: 5000,
});

export const LINUX_ROCM_PROFILES = Object.freeze({
  linux_rocm_display: Object.freeze({
    id: 'linux_rocm_display',
    displayAttached: true,
    vramCapMiB: 15360, // 15.00 GiB
    vramCapGiB: 15.0,
    pptLimitW: RX7800XT_CONSTANTS.PPT_LIMIT_W,
    tMemLimitC: RX7800XT_CONSTANTS.T_MEM_LIMIT_C,
  }),
  linux_rocm_headless: Object.freeze({
    id: 'linux_rocm_headless',
    displayAttached: false,
    vramCapMiB: 15872, // 15.50 GiB
    vramCapGiB: 15.5,
    pptLimitW: RX7800XT_CONSTANTS.PPT_LIMIT_W,
    tMemLimitC: RX7800XT_CONSTANTS.T_MEM_LIMIT_C,
  }),
});

const BYTES_PER_MIB = 1024 * 1024;
const KIB_PER_MIB = 1024;
const KIB_PER_GIB = 1024 * 1024;
const MIN_DISCRETE_VRAM_MIB = RX7800XT_CONSTANTS.MIN_DISCRETE_VRAM_BYTES / BYTES_PER_MIB;
const MAX_TEMP_MC = RX7800XT_CONSTANTS.MAX_VALID_TEMP_C * 1000;
const MAX_POWER_UW = RX7800XT_CONSTANTS.MAX_VALID_POWER_W * 1e6;

const RE_HEX_PREFIXED = /^0x[0-9a-f]+$/;
const RE_HEX_RAW = /^[0-9a-f]+$/;
const RE_NA = /^n\/?a$/i;
const RE_NEWLINE = /\r?\n/;
const RE_CARD_NAME = /^card\d+$/;
const RE_CARD_NAME_I = /^card\d+$/i;
const RE_HWMON_NAME = /^hwmon\d+$/;
const RE_NVIDIA_NA = /^\[?n\/?a\]?$/i;
const RE_NVIDIA_NOT_SUPPORTED = /^\[not supported\]$/i;
const RE_BDF_PREFIX = /^0000([0-9a-f]{4}:)/;
const RE_SCLK_MHZ = /(\d+(?:\.\d+)?)\s*mhz/i;
const RE_MEMINFO_LINE = /^([A-Za-z0-9_()]+):\s+(\S+)(?:\s+kB)?$/i;
const RE_DIGITS = /^\d+$/;

const ROUND_FACTORS = Object.freeze([1, 10, 100, 1000, 10000, 100000, 1000000]);

const CORE_TELEMETRY_FIELDS = Object.freeze([
  'edgeTempC',
  'junctionTempC',
  'tMemC',
  'powerW',
  'vramUsedMiB',
  'vramTotalMiB',
  'gpuBusyPercent',
]);
const CRITICAL_ROCM_FALLBACK_FIELDS = Object.freeze(['tMemC', 'powerW', 'vramUsedMiB']);

const AMD_SMI_ARGS = Object.freeze(['metric', '--json']);
const ROCM_SMI_ARGS = Object.freeze([
  '--showtemp',
  '--showuse',
  '--showpower',
  '--showmeminfo',
  'vram',
  '--showbus',
  '--json',
]);
const NVIDIA_SMI_ARGS = Object.freeze([
  '--query-gpu=index,name,pci.bus_id,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu,clocks.gr',
  '--format=csv,noheader,nounits',
]);
const CUDA_ENV_KEYS = Object.freeze(['CUDA_HOME', 'CUDA_PATH']);

const AMD_SMI_MEM_UNIT_TO_MIB = Object.freeze({
  mb: 1,
  mib: 1,
  gb: 1024,
  gib: 1024,
  kb: 1 / 1024,
  kib: 1 / 1024,
  b: 1 / BYTES_PER_MIB,
  bytes: 1 / BYTES_PER_MIB,
});
const AMD_SMI_POWER_UNIT_TO_W = Object.freeze({
  w: 1,
  watt: 1,
  watts: 1,
  mw: 1e-3,
  uw: 1e-6,
  'µw': 1e-6,
  'μw': 1e-6,
});
const AMD_SMI_TEMP_UNITS = new Set(['c', '°c', 'celsius']);
const AMD_SMI_MILLI_TEMP_UNITS = new Set(['mc', 'm°c']);
const MEMINFO_TARGET_KEYS = new Set(['MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree']);

const DEFAULT_BOUNDS = Object.freeze({ min: 0, max: Number.POSITIVE_INFINITY });
const BOUNDS_MIN_0 = DEFAULT_BOUNDS;
const BOUNDS_MIN_1 = Object.freeze({ min: 1, max: Number.POSITIVE_INFINITY });
const BOUNDS_TEMP_MC = Object.freeze({ min: 1, max: MAX_TEMP_MC });
const BOUNDS_POWER_UW = Object.freeze({ min: 0, max: MAX_POWER_UW });
const BOUNDS_TEMP_C = Object.freeze({ min: 0.01, max: RX7800XT_CONSTANTS.MAX_VALID_TEMP_C });
const BOUNDS_POWER_W = Object.freeze({ min: 0, max: RX7800XT_CONSTANTS.MAX_VALID_POWER_W });
const BOUNDS_BUSY_PCT = Object.freeze({ min: 0, max: RX7800XT_CONSTANTS.MAX_VALID_BUSY_PERCENT });
const BOUNDS_SCLK_MHZ = Object.freeze({ min: 1, max: RX7800XT_CONSTANTS.MAX_VALID_SCLK_MHZ });
const BOUNDS_GPU_INDEX = Object.freeze({ min: 0, max: 64 });

const PATH_CACHE_MAX = 64;
const SYSFS_DEVICE_PATHS_CACHE = new Map();
const SYSFS_HWMON_PATHS_CACHE = new Map();

function getDeviceSysfsPaths(deviceDir) {
  let cached = SYSFS_DEVICE_PATHS_CACHE.get(deviceDir);
  if (cached) return cached;
  cached = Object.freeze({
    hwmonRoot: path.join(deviceDir, 'hwmon'),
    vramUsed: path.join(deviceDir, 'mem_info_vram_used'),
    vramTotal: path.join(deviceDir, 'mem_info_vram_total'),
    gpuBusy: path.join(deviceDir, 'gpu_busy_percent'),
    ppDpmSclk: path.join(deviceDir, 'pp_dpm_sclk'),
  });
  if (SYSFS_DEVICE_PATHS_CACHE.size >= PATH_CACHE_MAX) {
    SYSFS_DEVICE_PATHS_CACHE.delete(SYSFS_DEVICE_PATHS_CACHE.keys().next().value);
  }
  SYSFS_DEVICE_PATHS_CACHE.set(deviceDir, cached);
  return cached;
}

function getHwmonSysfsPaths(hwmonDir) {
  let cached = SYSFS_HWMON_PATHS_CACHE.get(hwmonDir);
  if (cached) return cached;
  cached = Object.freeze({
    temp1: path.join(hwmonDir, 'temp1_input'),
    temp2: path.join(hwmonDir, 'temp2_input'),
    temp3: path.join(hwmonDir, 'temp3_input'),
    temp4: path.join(hwmonDir, 'temp4_input'),
    label1: path.join(hwmonDir, 'temp1_label'),
    label2: path.join(hwmonDir, 'temp2_label'),
    label3: path.join(hwmonDir, 'temp3_label'),
    label4: path.join(hwmonDir, 'temp4_label'),
    powerAvg: path.join(hwmonDir, 'power1_average'),
    powerInput: path.join(hwmonDir, 'power1_input'),
  });
  if (SYSFS_HWMON_PATHS_CACHE.size >= PATH_CACHE_MAX) {
    SYSFS_HWMON_PATHS_CACHE.delete(SYSFS_HWMON_PATHS_CACHE.keys().next().value);
  }
  SYSFS_HWMON_PATHS_CACHE.set(hwmonDir, cached);
  return cached;
}

/**
 * Safely reads a UTF-8 text file, returning null on ENOENT/EACCES/etc.
 * @param {string} filePath
 * @returns {Promise<string | null>}
 */
async function safeReadText(filePath) {
  try {
    return await readFile(filePath, 'utf8');
  } catch {
    return null;
  }
}

/**
 * Safely lists a directory, returning [] on error.
 * @param {string} dirPath
 * @returns {Promise<string[]>}
 */
async function safeReadDir(dirPath) {
  try {
    return await readdir(dirPath);
  } catch {
    return [];
  }
}

/**
 * Normalizes a hex PCI ID string (e.g. "0x1002\n" or "1002") to lowercase "0xXXXX".
 * @param {string | null | undefined} raw
 * @returns {string | null}
 */
export function normalizeHexId(raw) {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim().toLowerCase();
  if (!trimmed) return null;
  if (RE_HEX_PREFIXED.test(trimmed)) return trimmed;
  if (RE_HEX_RAW.test(trimmed)) return `0x${trimmed}`;
  return null;
}

/**
 * Parses a strict non-negative finite number within optional [min, max] bounds.
 * Returns null (fail-closed) on NaN, Infinity, negative values, or non-numeric strings.
 * @param {unknown} raw
 * @param {{ min?: number, max?: number }} [bounds]
 * @returns {number | null}
 */
export function parseStrictNumber(raw, bounds = DEFAULT_BOUNDS) {
  if (raw === null || raw === undefined) return null;
  const b = bounds && typeof bounds === 'object' ? bounds : DEFAULT_BOUNDS;
  const min = b.min !== undefined ? b.min : 0;
  const max = b.max !== undefined ? b.max : Number.POSITIVE_INFINITY;
  let num;
  if (typeof raw === 'number') {
    num = raw;
  } else if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed || RE_NA.test(trimmed)) return null;
    num = Number(trimmed);
  } else {
    return null;
  }
  if (!Number.isFinite(num)) return null;
  if (num < min || num > max) return null;
  return num === 0 ? 0 : num;
}

/**
 * Rounds a number to fixed decimal places, preserving null.
 * @param {number | null} value
 * @param {number} digits
 * @returns {number | null}
 */
function roundOrNull(value, digits = 2) {
  if (value === null || !Number.isFinite(value)) return null;
  const factor = digits >= 0 && digits < ROUND_FACTORS.length ? ROUND_FACTORS[digits] : 10 ** digits;
  return Math.round(value * factor) / factor;
}

/**
 * Parses Linux uevent key=value lines into a plain object.
 * @param {string | null} ueventText
 * @returns {Record<string, string>}
 */
function parseUevent(ueventText) {
  const result = {};
  if (!ueventText) return result;
  const len = ueventText.length;
  let pos = 0;
  while (pos < len) {
    let end = ueventText.indexOf('\n', pos);
    if (end === -1) end = len;
    const lineEnd = end > pos && ueventText.charCodeAt(end - 1) === 13 ? end - 1 : end;
    const eq = ueventText.indexOf('=', pos);
    if (eq > pos && eq < lineEnd) {
      const key = ueventText.slice(pos, eq).trim();
      if (key) result[key] = ueventText.slice(eq + 1, lineEnd).trim();
    }
    pos = end + 1;
  }
  return result;
}

function listSortedDrmCards(entries) {
  const cards = [];
  for (let i = 0; i < entries.length; i += 1) {
    const name = entries[i];
    if (RE_CARD_NAME.test(name)) {
      cards.push({ name, index: Number.parseInt(name.slice(4), 10) });
    }
  }
  if (cards.length > 1) cards.sort((a, b) => a.index - b.index);
  return cards;
}

function evaluateAmdCandidate({ cardName, cardIndex, cardDir, deviceDir, vendorId, deviceRaw, ueventRaw, vramTotalRaw, productNameRaw }) {
  const deviceId = normalizeHexId(deviceRaw);
  const uevent = parseUevent(ueventRaw);
  const driver = uevent.DRIVER || null;
  const pciSlot = uevent.PCI_SLOT_NAME || null;
  const vramTotalBytes = parseStrictNumber(vramTotalRaw, BOUNDS_MIN_1);

  // Hard iGPU guard: if VRAM total is reported and < 15 GiB (e.g. 512 MiB–2 GiB iGPU),
  // immediately reject regardless of other hints.
  if (vramTotalBytes !== null && vramTotalBytes < RX7800XT_CONSTANTS.MIN_DISCRETE_VRAM_BYTES) {
    return null;
  }

  const combinedHints = `${ueventRaw || ''}\n${productNameRaw || ''}`.toLowerCase();
  const isExactPciDevice = deviceId === RX7800XT_CONSTANTS.PCI_DEVICE_RX7800XT;
  const isAmdgpuDriver = driver === 'amdgpu' || combinedHints.includes('driver=amdgpu');
  const hasGfx1101Hint = combinedHints.includes(RX7800XT_CONSTANTS.GFX_TARGET);
  const hasDiscreteVram =
    vramTotalBytes !== null && vramTotalBytes >= RX7800XT_CONSTANTS.MIN_DISCRETE_VRAM_BYTES;

  let priority = 0;
  let matchReason = '';

  if (isExactPciDevice) {
    priority = hasDiscreteVram ? 3 : 2;
    matchReason = hasDiscreteVram ? 'pci_1002_747e+vram_ge_15gib' : 'pci_1002_747e';
  } else if (isAmdgpuDriver && (hasGfx1101Hint || hasDiscreteVram)) {
    priority = hasGfx1101Hint ? 2 : 1;
    matchReason = hasGfx1101Hint ? 'amdgpu+gfx1101' : 'amdgpu+vram_ge_15gib';
  } else {
    return null;
  }

  return {
    priority,
    cardName,
    cardIndex,
    cardDir,
    deviceDir,
    vendorId,
    deviceId,
    pciSlot,
    driver,
    vramTotalBytes,
    matchReason,
  };
}

/**
 * Single-pass DRM sysfs scanner used by readSnapshot() to avoid triple readdir()
 * and duplicate vendor/device/uevent reads across RX 7800 XT + NVIDIA + display detection.
 */
async function scanDrmCards(sysRoot = '/sys') {
  const drmDir = path.join(sysRoot, 'class', 'drm');
  const entries = await safeReadDir(drmDir);
  const cards = listSortedDrmCards(entries);
  if (cards.length === 0) {
    return { entries, rx7800xtCard: null, nvidiaCards: [] };
  }

  const probed = await Promise.all(
    cards.map(async ({ name: cardName, index: cardIndex }) => {
      const cardDir = path.join(drmDir, cardName);
      const deviceDir = path.join(cardDir, 'device');
      const [vendorRaw, deviceRaw, ueventRaw] = await Promise.all([
        safeReadText(path.join(deviceDir, 'vendor')),
        safeReadText(path.join(deviceDir, 'device')),
        safeReadText(path.join(deviceDir, 'uevent')),
      ]);
      const vendorId = normalizeHexId(vendorRaw);
      if (vendorId === RX7800XT_CONSTANTS.PCI_VENDOR_AMD) {
        const [vramTotalRaw, productNameRaw] = await Promise.all([
          safeReadText(path.join(deviceDir, 'mem_info_vram_total')),
          safeReadText(path.join(deviceDir, 'product_name')),
        ]);
        return {
          kind: 'amd',
          candidate: evaluateAmdCandidate({
            cardName,
            cardIndex,
            cardDir,
            deviceDir,
            vendorId,
            deviceRaw,
            ueventRaw,
            vramTotalRaw,
            productNameRaw,
          }),
        };
      }
      if (vendorId === RX7800XT_CONSTANTS.PCI_VENDOR_NVIDIA) {
        const uevent = parseUevent(ueventRaw);
        return {
          kind: 'nvidia',
          card: {
            cardName,
            cardIndex,
            vendorId,
            deviceId: normalizeHexId(deviceRaw),
            pciSlot: uevent.PCI_SLOT_NAME || null,
            driver: uevent.DRIVER || null,
          },
        };
      }
      return null;
    })
  );

  let bestAmd = null;
  const nvidiaCards = [];
  for (let i = 0; i < probed.length; i += 1) {
    const item = probed[i];
    if (!item) continue;
    if (item.kind === 'amd' && item.candidate) {
      if (
        bestAmd === null ||
        item.candidate.priority > bestAmd.priority ||
        (item.candidate.priority === bestAmd.priority && item.candidate.cardIndex < bestAmd.cardIndex)
      ) {
        bestAmd = item.candidate;
      }
    } else if (item.kind === 'nvidia') {
      nvidiaCards.push(item.card);
    }
  }

  let rx7800xtCard = null;
  if (bestAmd) {
    const { priority: _ignored, ...selected } = bestAmd;
    rx7800xtCard = selected;
  }

  return { entries, rx7800xtCard, nvidiaCards };
}

/**
 * Scans `${sysRoot}/class/drm/card*\/device/` and selects ONLY the discrete
 * AMD Radeon RX 7800 XT (`gfx1101`), never an integrated Ryzen iGPU.
 *
 * @param {string} [sysRoot='/sys']
 * @returns {Promise<{
 *   cardName: string,
 *   cardIndex: number,
 *   cardDir: string,
 *   deviceDir: string,
 *   vendorId: string,
 *   deviceId: string | null,
 *   pciSlot: string | null,
 *   driver: string | null,
 *   vramTotalBytes: number | null,
 *   matchReason: string,
 * } | null>}
 */
export async function discoverRx7800XtCard(sysRoot = '/sys') {
  const drmDir = path.join(sysRoot, 'class', 'drm');
  const cards = listSortedDrmCards(await safeReadDir(drmDir));
  if (cards.length === 0) return null;

  const probed = await Promise.all(
    cards.map(async ({ name: cardName, index: cardIndex }) => {
      const cardDir = path.join(drmDir, cardName);
      const deviceDir = path.join(cardDir, 'device');
      const vendorId = normalizeHexId(await safeReadText(path.join(deviceDir, 'vendor')));
      if (vendorId !== RX7800XT_CONSTANTS.PCI_VENDOR_AMD) return null;
      const [deviceRaw, ueventRaw, vramTotalRaw, productNameRaw] = await Promise.all([
        safeReadText(path.join(deviceDir, 'device')),
        safeReadText(path.join(deviceDir, 'uevent')),
        safeReadText(path.join(deviceDir, 'mem_info_vram_total')),
        safeReadText(path.join(deviceDir, 'product_name')),
      ]);
      return evaluateAmdCandidate({
        cardName,
        cardIndex,
        cardDir,
        deviceDir,
        vendorId,
        deviceRaw,
        ueventRaw,
        vramTotalRaw,
        productNameRaw,
      });
    })
  );

  let best = null;
  for (let i = 0; i < probed.length; i += 1) {
    const c = probed[i];
    if (!c) continue;
    if (best === null || c.priority > best.priority || (c.priority === best.priority && c.cardIndex < best.cardIndex)) {
      best = c;
    }
  }
  if (!best) return null;
  const { priority: _ignored, ...selected } = best;
  return selected;
}

/**
 * Scans `${sysRoot}/class/drm/cardN/device/` for optional secondary NVIDIA GPUs
 * (e.g. RTX 3060 sm_86, vendor 0x10de) to support heterogeneous ROCm + CUDA coexistence.
 *
 * @param {string} [sysRoot='/sys']
 * @returns {Promise<Array<{ cardName: string, cardIndex: number, vendorId: string, deviceId: string | null, pciSlot: string | null, driver: string | null }>>}
 */
export async function discoverNvidiaCards(sysRoot = '/sys') {
  const drmDir = path.join(sysRoot, 'class', 'drm');
  const cards = listSortedDrmCards(await safeReadDir(drmDir));
  if (cards.length === 0) return [];

  const probed = await Promise.all(
    cards.map(async ({ name: cardName, index: cardIndex }) => {
      const deviceDir = path.join(drmDir, cardName, 'device');
      const vendorId = normalizeHexId(await safeReadText(path.join(deviceDir, 'vendor')));
      if (vendorId !== RX7800XT_CONSTANTS.PCI_VENDOR_NVIDIA) return null;
      const [deviceRaw, ueventRaw] = await Promise.all([
        safeReadText(path.join(deviceDir, 'device')),
        safeReadText(path.join(deviceDir, 'uevent')),
      ]);
      const uevent = parseUevent(ueventRaw);
      return {
        cardName,
        cardIndex,
        vendorId,
        deviceId: normalizeHexId(deviceRaw),
        pciSlot: uevent.PCI_SLOT_NAME || null,
        driver: uevent.DRIVER || null,
      };
    })
  );

  const nvidiaCards = [];
  for (let i = 0; i < probed.length; i += 1) {
    if (probed[i]) nvidiaCards.push(probed[i]);
  }
  return nvidiaCards;
}

/**
 * Parses `nvidia-smi --query-gpu=index,name,pci.bus_id,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu,clocks.gr --format=csv,noheader,nounits`
 * into normalized secondary GPU telemetry records with strict fail-closed bounds.
 *
 * @param {string} csvText
 * @returns {Array<{
 *   index: number | null,
 *   name: string,
 *   backend: 'cuda',
 *   pciSlot: string | null,
 *   tempC: number | null,
 *   powerW: number | null,
 *   vramUsedMiB: number | null,
 *   vramTotalMiB: number | null,
 *   gpuBusyPercent: number | null,
 *   sclkMhz: number | null,
 * }>}
 */
function cleanNvidiaCell(raw) {
  if (raw === null || raw === undefined) return null;
  const s = typeof raw === 'string' ? raw.trim() : String(raw).trim();
  if (!s || RE_NVIDIA_NA.test(s) || RE_NVIDIA_NOT_SUPPORTED.test(s)) return null;
  return s;
}

export function parseNvidiaSmiCsv(csvText) {
  if (typeof csvText !== 'string' || !csvText.trim()) return [];
  const gpus = [];
  const lines = csvText.split(RE_NEWLINE);
  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;
    const parts = trimmed.split(',');
    if (parts.length < 7) continue;
    const index = parseStrictNumber(cleanNvidiaCell(parts[0]), BOUNDS_GPU_INDEX);
    const name = cleanNvidiaCell(parts[1]) || 'NVIDIA GPU';
    const rawBus = cleanNvidiaCell(parts[2]);
    const pciSlot = rawBus ? rawBus.toLowerCase().replace(RE_BDF_PREFIX, '$1') : null;
    const tempC = parseStrictNumber(cleanNvidiaCell(parts[3]), BOUNDS_TEMP_C);
    const powerW = parseStrictNumber(cleanNvidiaCell(parts[4]), BOUNDS_POWER_W);
    const vramTotalMiB = parseStrictNumber(cleanNvidiaCell(parts[6]), BOUNDS_MIN_1);
    let vramUsedMiB = parseStrictNumber(cleanNvidiaCell(parts[5]), BOUNDS_MIN_0);
    if (vramUsedMiB !== null && vramTotalMiB !== null && vramUsedMiB > vramTotalMiB * 1.05) {
      vramUsedMiB = null;
    }
    const gpuBusyPercent = parseStrictNumber(cleanNvidiaCell(parts[7]), BOUNDS_BUSY_PCT);
    const sclkMhz = parseStrictNumber(cleanNvidiaCell(parts[8]), BOUNDS_SCLK_MHZ);
    gpus.push({
      index: index !== null ? Math.floor(index) : null,
      name,
      backend: 'cuda',
      pciSlot,
      tempC: roundOrNull(tempC, 2),
      powerW: roundOrNull(powerW, 2),
      vramUsedMiB: roundOrNull(vramUsedMiB, 2),
      vramTotalMiB: roundOrNull(vramTotalMiB, 2),
      gpuBusyPercent: roundOrNull(gpuBusyPercent, 2),
      sclkMhz: roundOrNull(sclkMhz, 1),
    });
  }
  return gpus;
}

/**
 * Inspects `${sysRoot}/class/drm/${cardName}-*\/status` to determine whether
 * a display is attached to the RX 7800 XT (`linux_rocm_display`, 15,360 MiB)
 * or all outputs are disconnected (`linux_rocm_headless`, 15,872 MiB).
 *
 * @param {string} cardName
 * @param {string} [sysRoot='/sys']
 * @returns {Promise<{
 *   profile: 'linux_rocm_display' | 'linux_rocm_headless',
 *   displayAttached: boolean,
 *   vramCapMiB: number,
 *   vramCapGiB: number,
 *   connectedConnectors: string[],
 *   connectors: Array<{ name: string, status: string }>,
 * }>}
 */
export async function detectDisplayProfile(cardName, sysRoot = '/sys', preloadedEntries = null) {
  const drmDir = path.join(sysRoot, 'class', 'drm');
  const entries = Array.isArray(preloadedEntries) ? preloadedEntries : await safeReadDir(drmDir);
  const prefix = `${cardName}-`;

  const connectorNames = [];
  for (let i = 0; i < entries.length; i += 1) {
    const entry = entries[i];
    if (!entry.startsWith(prefix)) continue;
    // Linux 6.8+ exposes virtual DRM Writeback connectors (status="unknown") on headless cards.
    if (/^writeback-/i.test(entry.slice(prefix.length))) continue;
    connectorNames.push(entry);
  }
  if (connectorNames.length > 1) connectorNames.sort();

  const connectors = await Promise.all(connectorNames.map(async name => {
    const raw = await safeReadText(path.join(drmDir, name, 'status'));
    return { name, status: raw?.trim().toLowerCase() || 'unknown' };
  }));
  const connectedConnectors = [];
  let allDisconnected = connectors.length > 0;
  for (let i = 0; i < connectors.length; i += 1) {
    const st = connectors[i].status;
    if (st === 'connected') connectedConnectors.push(connectors[i].name);
    if (st !== 'disconnected') allDisconnected = false;
  }
  // Missing/unreadable connectors are not evidence of a headless board.
  const headless = allDisconnected;
  const profileDef = headless
    ? LINUX_ROCM_PROFILES.linux_rocm_headless
    : LINUX_ROCM_PROFILES.linux_rocm_display;

  return {
    profile: profileDef.id,
    displayAttached: profileDef.displayAttached,
    vramCapMiB: profileDef.vramCapMiB,
    vramCapGiB: profileDef.vramCapGiB,
    connectedConnectors,
    connectors,
  };
}

/**
 * Finds the amdgpu hwmon directory under `${deviceDir}/hwmon/hwmon*`.
 * @param {string} deviceDir
 * @returns {Promise<string | null>}
 */
async function findHwmonDir(deviceDir, hwmonRoot = path.join(deviceDir, 'hwmon')) {
  const rawEntries = await safeReadDir(hwmonRoot);
  let first = null;
  let entries = null;
  for (let i = 0; i < rawEntries.length; i += 1) {
    const name = rawEntries[i];
    if (!RE_HWMON_NAME.test(name)) continue;
    if (first === null) {
      first = name;
    } else {
      if (entries === null) entries = [{ name: first, index: Number.parseInt(first.slice(5), 10) }];
      entries.push({ name, index: Number.parseInt(name.slice(5), 10) });
    }
  }

  if (first === null) return null;
  if (entries === null) return path.join(hwmonRoot, first);

  entries.sort((a, b) => a.index - b.index);
  const names = await Promise.all(
    entries.map(({ name }) => safeReadText(path.join(hwmonRoot, name, 'name')))
  );
  for (let i = 0; i < entries.length; i += 1) {
    if (names[i] && names[i].trim().toLowerCase() === 'amdgpu') {
      return path.join(hwmonRoot, entries[i].name);
    }
  }

  return path.join(hwmonRoot, entries[0].name);
}

/**
 * Reads GPU telemetry directly from Linux amdgpu sysfs (`hwmon` + device nodes).
 * Applies strict fail-closed validation to all sensor values.
 *
 * @param {string} deviceDir
 * @returns {Promise<{
 *   hwmonDir: string | null,
 *   edgeTempC: number | null,
 *   junctionTempC: number | null,
 *   tMemC: number | null,
 *   powerW: number | null,
 *   vramUsedBytes: number | null,
 *   vramTotalBytes: number | null,
 *   vramUsedMiB: number | null,
 *   vramTotalMiB: number | null,
 *   gpuBusyPercent: number | null,
 *   anomalies: string[],
 * }>}
 */
export async function readSysfsGpuMetrics(deviceDir) {
  const anomalies = [];
  const devPaths = getDeviceSysfsPaths(deviceDir);
  const hwmonDir = await findHwmonDir(deviceDir, devPaths.hwmonRoot);

  let temp1Raw = null;
  let temp2Raw = null;
  let temp3Raw = null;
  let temp4Raw = null;
  let label1Raw = null;
  let label2Raw = null;
  let label3Raw = null;
  let label4Raw = null;
  let powerAvgRaw = null;
  let powerInputRaw = null;
  let vramUsedRaw = null;
  let vramTotalRaw = null;
  let gpuBusyRaw = null;
  let ppDpmSclkRaw = null;

  if (hwmonDir) {
    const hwPaths = getHwmonSysfsPaths(hwmonDir);
    [
      temp1Raw,
      temp2Raw,
      temp3Raw,
      temp4Raw,
      label1Raw,
      label2Raw,
      label3Raw,
      label4Raw,
      powerAvgRaw,
      powerInputRaw,
      vramUsedRaw,
      vramTotalRaw,
      gpuBusyRaw,
      ppDpmSclkRaw,
    ] = await Promise.all([
      safeReadText(hwPaths.temp1),
      safeReadText(hwPaths.temp2),
      safeReadText(hwPaths.temp3),
      safeReadText(hwPaths.temp4),
      safeReadText(hwPaths.label1),
      safeReadText(hwPaths.label2),
      safeReadText(hwPaths.label3),
      safeReadText(hwPaths.label4),
      safeReadText(hwPaths.powerAvg),
      safeReadText(hwPaths.powerInput),
      safeReadText(devPaths.vramUsed),
      safeReadText(devPaths.vramTotal),
      safeReadText(devPaths.gpuBusy),
      safeReadText(devPaths.ppDpmSclk),
    ]);
  } else {
    [vramUsedRaw, vramTotalRaw, gpuBusyRaw, ppDpmSclkRaw] = await Promise.all([
      safeReadText(devPaths.vramUsed),
      safeReadText(devPaths.vramTotal),
      safeReadText(devPaths.gpuBusy),
      safeReadText(devPaths.ppDpmSclk),
    ]);
  }

  let edgeTempC = null;
  let junctionTempC = null;
  let tMemC = null;
  let powerW = null;

  if (hwmonDir) {
    const parseMilliCelsius = (raw, label) => {
      if (raw === null) return null;
      // Reject 0 mC (0°C) as unpopulated/suspended amdgpu hwmon sentinel
      const mC = parseStrictNumber(raw, BOUNDS_TEMP_MC);
      if (mC === null) {
        anomalies.push(`invalid_sysfs_${label}`);
        return null;
      }
      // Preserve sensor precision until after the limit checks (84.001 C > 84 C).
      return mC / 1000;
    };

    const l1 = label1Raw ? label1Raw.trim().toLowerCase() : '';
    const l2 = label2Raw ? label2Raw.trim().toLowerCase() : '';
    const l3 = label3Raw ? label3Raw.trim().toLowerCase() : '';
    const l4 = label4Raw ? label4Raw.trim().toLowerCase() : '';
    if (l1 || l2 || l3 || l4) {
      const assignLabeled = (raw, input, label) => {
        if (raw === null || !label) return;
        if (label.includes('edge')) edgeTempC = parseMilliCelsius(raw, input);
        else if (label.includes('junction') || label.includes('hotspot')) {
          junctionTempC = parseMilliCelsius(raw, input);
        } else if (label.includes('mem') || label.includes('vram')) {
          tMemC = parseMilliCelsius(raw, input);
        }
      };
      assignLabeled(temp1Raw, 'temp1_input', l1);
      assignLabeled(temp2Raw, 'temp2_input', l2);
      assignLabeled(temp3Raw, 'temp3_input', l3);
      assignLabeled(temp4Raw, 'temp4_input', l4);
    } else {
      edgeTempC = parseMilliCelsius(temp1Raw, 'temp1_input');
      junctionTempC = parseMilliCelsius(temp2Raw, 'temp2_input');
      tMemC = parseMilliCelsius(temp3Raw, 'temp3_input');
    }

    const avgUw = powerAvgRaw !== null ? parseStrictNumber(powerAvgRaw, BOUNDS_POWER_UW) : null;
    const inputUw = powerInputRaw !== null ? parseStrictNumber(powerInputRaw, BOUNDS_POWER_UW) : null;
    if (avgUw !== null && (avgUw > 0 || inputUw === null || inputUw === 0)) {
      powerW = avgUw / 1e6;
    } else if (inputUw !== null) {
      powerW = inputUw / 1e6;
    } else {
      if (powerAvgRaw !== null) anomalies.push('invalid_sysfs_power1_average');
      else if (powerInputRaw !== null) anomalies.push('invalid_sysfs_power1_input');
    }
  }

  let vramTotalBytes = null;
  if (vramTotalRaw !== null) {
    vramTotalBytes = parseStrictNumber(vramTotalRaw, BOUNDS_MIN_1);
    if (vramTotalBytes === null) {
      anomalies.push('invalid_sysfs_mem_info_vram_total');
    }
  }

  let vramUsedBytes = null;
  if (vramUsedRaw !== null) {
    vramUsedBytes = parseStrictNumber(vramUsedRaw, BOUNDS_MIN_0);
    if (vramUsedBytes === null) {
      anomalies.push('invalid_sysfs_mem_info_vram_used');
    } else if (vramTotalBytes !== null && vramUsedBytes > vramTotalBytes * 1.05) {
      anomalies.push('vram_used_exceeds_total');
      vramUsedBytes = null;
    }
  }

  let gpuBusyPercent = null;
  if (gpuBusyRaw !== null) {
    gpuBusyPercent = parseStrictNumber(gpuBusyRaw, BOUNDS_BUSY_PCT);
    if (gpuBusyPercent === null) {
      anomalies.push('invalid_sysfs_gpu_busy_percent');
    }
  }

  let sclkMhz = null;
  if (ppDpmSclkRaw !== null) {
    sclkMhz = parsePpDpmSclkMhz(ppDpmSclkRaw);
    if (sclkMhz === null && ppDpmSclkRaw.trim() !== '') {
      anomalies.push('invalid_sysfs_pp_dpm_sclk');
    }
  }

  return {
    hwmonDir,
    edgeTempC,
    junctionTempC,
    tMemC,
    powerW,
    vramUsedBytes,
    vramTotalBytes,
    vramUsedMiB: vramUsedBytes !== null ? vramUsedBytes / BYTES_PER_MIB : null,
    vramTotalMiB: vramTotalBytes !== null ? vramTotalBytes / BYTES_PER_MIB : null,
    gpuBusyPercent,
    sclkMhz,
    anomalies,
  };
}

/**
 * Parses Linux amdgpu `pp_dpm_sclk` sysfs output (e.g. `1: 1500Mhz *`) for the active shader clock in MHz.
 * @param {string | null | undefined} raw
 * @returns {number | null}
 */
export function parsePpDpmSclkMhz(raw) {
  if (typeof raw !== 'string' || raw.length === 0) return null;
  const len = raw.length;
  let pos = 0;
  while (pos < len) {
    let end = raw.indexOf('\n', pos);
    if (end === -1) end = len;
    const trimmed = raw.slice(pos, end).trim();
    pos = end + 1;
    if (trimmed.length === 0 || trimmed.charCodeAt(trimmed.length - 1) !== 42) continue; // '*'
    const match = RE_SCLK_MHZ.exec(trimmed);
    if (!match) return null;
    const mhz = parseStrictNumber(match[1], BOUNDS_SCLK_MHZ);
    return mhz !== null ? roundOrNull(mhz, 1) : null;
  }
  return null;
}

/**
 * Safely parses JSON from CLI output that may contain leading/trailing warning lines.
 * @param {string} text
 * @returns {unknown | null}
 */
function parseCliJsonResilient(text) {
  if (typeof text !== 'string') return null;
  const trimmed = text.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    // Collect candidate JSON starts (preferring line-start `{` or `[` so leading
    // bracketed CLI warnings like `[WARNING] ...` never hijack the JSON payload).
    const candidates = [];
    const seen = new Set();
    const addCandidate = (idx) => {
      if (idx < 0 || seen.has(idx) || candidates.length >= 16) return;
      const ch = trimmed[idx];
      if (ch !== '{' && ch !== '[') return;
      seen.add(idx);
      candidates.push([idx, ch === '{' ? '}' : ']']);
    };
    let lineStart = 0;
    while (lineStart < trimmed.length && candidates.length < 16) {
      let i = lineStart;
      while (i < trimmed.length && (trimmed[i] === ' ' || trimmed[i] === '\t' || trimmed[i] === '\r')) i += 1;
      if (i < trimmed.length && (trimmed[i] === '{' || trimmed[i] === '[')) addCandidate(i);
      const nl = trimmed.indexOf('\n', lineStart);
      if (nl === -1) break;
      lineStart = nl + 1;
    }
    addCandidate(trimmed.indexOf('{'));
    addCandidate(trimmed.indexOf('['));

    for (const [start, closeChar] of candidates) {
      let end = trimmed.lastIndexOf(closeChar);
      for (let attempt = 0; attempt < 8 && end > start; attempt += 1) {
        try {
          const parsed = JSON.parse(trimmed.slice(start, end + 1));
          if (parsed !== null && typeof parsed === 'object') return parsed;
        } catch {
          // Try an earlier closing delimiter in case trailing logs contain `]` or `}`
        }
        end = trimmed.lastIndexOf(closeChar, end - 1);
      }
    }
    return null;
  }
}

function firstParsed(parser, c0, c1, c2, c3) {
  let v;
  if (c0 !== undefined && c0 !== null && (v = parser(c0)) !== null) return v;
  if (c1 !== undefined && c1 !== null && (v = parser(c1)) !== null) return v;
  if (c2 !== undefined && c2 !== null && (v = parser(c2)) !== null) return v;
  if (c3 !== undefined && c3 !== null && (v = parser(c3)) !== null) return v;
  return null;
}

function normalizedAmdSmiUnit(field) {
  if (!field || typeof field !== 'object' || !('value' in field)) return null;
  // Legacy metric output has no unit. Do not treat malformed tags as unitless.
  return field.unit == null ? null : typeof field.unit === 'string' ? field.unit.trim().toLowerCase() : 'invalid';
}

/**
 * Converts an amd-smi VRAM measurement to MiB based on its unit.
 * @param {unknown} field
 * @returns {number | null}
 */
function parseAmdSmiMemoryMiB(field) {
  const isWrapped = field !== null && typeof field === 'object' && 'value' in field;
  const value = isWrapped ? field.value : field;
  const unit = isWrapped ? normalizedAmdSmiUnit(field) : null;
  const num = parseStrictNumber(value, BOUNDS_MIN_0);
  if (num === null) return null;
  if (!unit) return num;
  if (!Object.prototype.hasOwnProperty.call(AMD_SMI_MEM_UNIT_TO_MIB, unit)) return null;
  const scaled = num * AMD_SMI_MEM_UNIT_TO_MIB[unit];
  return Number.isFinite(scaled) ? scaled : null;
}

/**
 * Converts an amd-smi power measurement to Watts based on its unit.
 * @param {unknown} field
 * @returns {number | null}
 */
function parseAmdSmiPowerW(field) {
  const isWrapped = field !== null && typeof field === 'object' && 'value' in field;
  const value = isWrapped ? field.value : field;
  const unit = isWrapped ? normalizedAmdSmiUnit(field) : null;
  const num = parseStrictNumber(value, BOUNDS_MIN_0);
  if (num === null) return null;
  let watts = num;
  if (unit) {
    if (!Object.prototype.hasOwnProperty.call(AMD_SMI_POWER_UNIT_TO_W, unit)) return null;
    watts = num * AMD_SMI_POWER_UNIT_TO_W[unit];
  }
  if (watts < 0 || watts > RX7800XT_CONSTANTS.MAX_VALID_POWER_W) return null;
  return watts;
}

/**
 * Converts an amd-smi temperature measurement to Celsius.
 * @param {unknown} field
 * @returns {number | null}
 */
function parseAmdSmiTempC(field) {
  const isWrapped = field !== null && typeof field === 'object' && 'value' in field;
  const value = isWrapped ? field.value : field;
  const unit = isWrapped ? normalizedAmdSmiUnit(field) : null;
  // AMD SMI metric JSON emits C (the human-readable variant prints °C).
  const milli = unit !== null && AMD_SMI_MILLI_TEMP_UNITS.has(unit);
  if (unit && !milli && !AMD_SMI_TEMP_UNITS.has(unit)) return null;
  const num = parseStrictNumber(value, BOUNDS_MIN_0);
  if (num === null) return null;
  return parseStrictNumber(milli ? num / 1000 : num, BOUNDS_TEMP_C);
}

function parseAmdSmiBusy(field) {
  const value = field !== null && typeof field === 'object' && 'value' in field ? field.value : field;
  return parseStrictNumber(value, BOUNDS_BUSY_PCT);
}

// PCI domains may be printed as 4 or 8 hex digits. A known different
// address must never win on model name, VRAM size or device ID alone.
function normBdf(raw) {
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  if (!trimmed) return null;
  return trimmed.toLowerCase().replace(RE_BDF_PREFIX, '$1');
}

/**
 * Parses `amd-smi metric --json` output and selects the matching RX 7800 XT record,
 * rejecting any integrated GPU entry (< 15 GiB VRAM).
 *
 * @param {string} jsonText
 * @param {{ pciSlot?: string | null }} [options]
 * @returns {{
 *   edgeTempC: number | null,
 *   junctionTempC: number | null,
 *   tMemC: number | null,
 *   powerW: number | null,
 *   vramUsedMiB: number | null,
 *   vramTotalMiB: number | null,
 *   gpuBusyPercent: number | null,
 *   pciSlot: string | null,
 * } | null}
 */
export function parseAmdSmiJson(jsonText, { pciSlot = null } = {}) {
  if (typeof jsonText !== 'string' || !jsonText.trim()) return null;

  const parsed = parseCliJsonResilient(jsonText);
  if (parsed === null) return null;

  let entries = [];
  if (Array.isArray(parsed)) {
    entries = parsed;
  } else if (parsed && typeof parsed === 'object') {
    if (Array.isArray(parsed.gpu_data)) entries = parsed.gpu_data;
    else if (Array.isArray(parsed.gpus)) entries = parsed.gpus;
    else entries = [parsed];
  }

  const normalizedTargetSlot = normBdf(pciSlot);
  const minDiscreteMiB = MIN_DISCRETE_VRAM_MIB;

  let selected = null;
  let selectedPriority = 0;

  for (const entry of entries) {
    if (!entry || typeof entry !== 'object') continue;

    const entrySlot = normBdf(entry.bdf ?? entry.pci_bus ?? entry.pci?.bdf ?? entry.bus);

    const memObj = entry.mem_usage || entry.vram_usage || entry.memory || entry.vram || {};
    const vramTotalMiB = parseAmdSmiMemoryMiB(
      memObj.total_vram ?? memObj.vram_total ?? memObj.total ?? entry.vram_total_mib
    );

    // Reject iGPU entries reporting < 15 GiB total VRAM
    if (vramTotalMiB !== null && vramTotalMiB < minDiscreteMiB) {
      continue;
    }

    const deviceId = normalizeHexId(entry.device_id ?? entry.pci_device_id ?? entry.asic?.device_id);
    const marketName = String(
      entry.market_name ?? entry.asic_name ?? entry.asic?.market_name ?? entry.name ?? ''
    ).toLowerCase();

    if (normalizedTargetSlot && entrySlot && normalizedTargetSlot !== entrySlot) continue;
    const slotMatches = normalizedTargetSlot !== null && entrySlot === normalizedTargetSlot;
    const idMatches = deviceId === RX7800XT_CONSTANTS.PCI_DEVICE_RX7800XT;
    const nameMatches = marketName.includes('7800 xt') || marketName.includes('gfx1101');
    const vramMatches = vramTotalMiB !== null && vramTotalMiB >= minDiscreteMiB;

    const priority = slotMatches ? 4 : idMatches ? 3 : nameMatches ? 2 : vramMatches ? 1 : 0;
    if (priority > selectedPriority) {
      selected = entry;
      selectedPriority = priority;
      if (priority === 4) break;
    }
  }

  if (!selected) return null;

  const tempObj = selected.temperature || {};
  const powerObj = selected.power || {};
  const memObj = selected.mem_usage || selected.vram_usage || selected.memory || selected.vram || {};
  const usageObj = selected.usage || {};

  const edgeTempC = firstParsed(parseAmdSmiTempC, tempObj.edge, selected.edge_temp_c);
  const junctionTempC = firstParsed(parseAmdSmiTempC, tempObj.hotspot, tempObj.junction, selected.junction_temp_c);
  const tMemC = firstParsed(parseAmdSmiTempC, tempObj.mem, tempObj.memory, tempObj.vram, selected.mem_temp_c);
  const powerW = firstParsed(
    parseAmdSmiPowerW,
    powerObj.socket_power,
    powerObj.average_socket_power,
    powerObj.current_socket_power,
    selected.power_w
  );
  const vramTotalMiB = firstParsed(
    parseAmdSmiMemoryMiB,
    memObj.total_vram,
    memObj.vram_total,
    memObj.total,
    selected.vram_total_mib
  );
  let vramUsedMiB = firstParsed(
    parseAmdSmiMemoryMiB,
    memObj.used_vram,
    memObj.vram_used,
    memObj.used,
    selected.vram_used_mib
  );
  if (vramUsedMiB !== null && vramTotalMiB !== null && vramUsedMiB > vramTotalMiB * 1.05) {
    vramUsedMiB = null;
  }

  const gpuBusyPercent = firstParsed(parseAmdSmiBusy, usageObj.gfx_activity, usageObj.gpu_busy, selected.gpu_busy_percent);

  return {
    edgeTempC,
    junctionTempC,
    tMemC,
    powerW,
    vramUsedMiB,
    vramTotalMiB,
    gpuBusyPercent,
    pciSlot: normBdf(selected.bdf ?? selected.pci_bus ?? selected.pci?.bdf ?? selected.bus),
  };
}

/**
 * Parses `rocm-smi --showtemp --showuse --showpower --showmeminfo vram --showbus --json`
 * output and selects ONLY the discrete RX 7800 XT record (rejecting < 15 GiB iGPUs).
 */
export function parseRocmSmiJson(jsonText, { pciSlot = null } = {}) {
  if (typeof jsonText !== 'string' || !jsonText.trim()) return null;
  const parsed = parseCliJsonResilient(jsonText);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return null;

  const normalizedTargetSlot = normBdf(pciSlot);
  const minDiscreteMiB = MIN_DISCRETE_VRAM_MIB;

  let selected = null;
  let selectedPriority = 0;

  for (const key in parsed) {
    if (!Object.prototype.hasOwnProperty.call(parsed, key)) continue;
    const entry = parsed[key];
    if (!RE_CARD_NAME_I.test(key) || !entry || typeof entry !== 'object') continue;
    const entrySlot = normBdf(entry['PCI Bus'] ?? entry.pci_bus ?? entry.bdf);
    const vramTotalBytes = parseStrictNumber(entry['VRAM Total Memory (B)'], BOUNDS_MIN_1);
    const vramTotalMiB = vramTotalBytes !== null ? vramTotalBytes / BYTES_PER_MIB : null;
    if (vramTotalMiB !== null && vramTotalMiB < minDiscreteMiB) continue;

    const deviceId = normalizeHexId(entry['Device ID'] ?? entry.device_id);
    const name = String(entry['Card Series'] ?? entry['Card Model'] ?? entry['Card SKU'] ?? '').toLowerCase();
    if (normalizedTargetSlot && entrySlot && normalizedTargetSlot !== entrySlot) continue;
    const slotMatches = normalizedTargetSlot !== null && entrySlot === normalizedTargetSlot;
    const idMatches = deviceId === RX7800XT_CONSTANTS.PCI_DEVICE_RX7800XT;
    const nameMatches = name.includes('7800 xt') || name.includes('gfx1101');
    const vramMatches = vramTotalMiB !== null && vramTotalMiB >= minDiscreteMiB;

    const priority = slotMatches ? 4 : idMatches ? 3 : nameMatches ? 2 : vramMatches ? 1 : 0;
    if (priority > selectedPriority) {
      selected = entry;
      selectedPriority = priority;
      if (priority === 4) break;
    }
  }
  if (!selected) return null;

  const edgeTempC = parseAmdSmiTempC(selected['Temperature (Sensor edge) (C)']);
  const junctionTempC = parseAmdSmiTempC(selected['Temperature (Sensor junction) (C)']);
  const tMemC = parseAmdSmiTempC(selected['Temperature (Sensor memory) (C)']);
  const powerW = firstParsed(
    parseAmdSmiPowerW,
    selected['Average Graphics Package Power (W)'],
    selected['Current Socket Graphics Package Power (W)'],
    selected['Power (W)']
  );
  const vramTotalBytes = parseStrictNumber(selected['VRAM Total Memory (B)'], BOUNDS_MIN_1);
  const vramTotalMiB = vramTotalBytes !== null ? vramTotalBytes / BYTES_PER_MIB : null;
  let vramUsedBytes = parseStrictNumber(selected['VRAM Total Used Memory (B)'], BOUNDS_MIN_0);
  if (vramUsedBytes !== null && vramTotalBytes !== null && vramUsedBytes > vramTotalBytes * 1.05) {
    vramUsedBytes = null;
  }
  const vramUsedMiB = vramUsedBytes !== null ? vramUsedBytes / BYTES_PER_MIB : null;
  const gpuBusyPercent = parseStrictNumber(selected['GPU use (%)'], BOUNDS_BUSY_PCT);

  return {
    edgeTempC,
    junctionTempC,
    tMemC,
    powerW,
    vramUsedMiB,
    vramTotalMiB,
    gpuBusyPercent,
    pciSlot: normBdf(selected['PCI Bus'] ?? selected.pci_bus ?? selected.bdf),
  };
}

/**
 * Parses `/proc/meminfo` for `MemTotal`, `MemAvailable`, `SwapTotal`, `SwapFree`
 * and computes `ramUsedGiB` and strict 0-SSD `swapUsedMiB`.
 *
 * @param {string} [procMeminfoPath='/proc/meminfo']
 * @returns {Promise<{
 *   ramTotalGiB: number | null,
 *   ramAvailableGiB: number | null,
 *   ramUsedGiB: number | null,
 *   swapTotalMiB: number | null,
 *   swapFreeMiB: number | null,
 *   swapUsedMiB: number | null,
 *   zeroSsdCompliant: boolean,
 *   anomalies: string[],
 * }>}
 */
export async function readProcMeminfo(procMeminfoPath = '/proc/meminfo') {
  const anomalies = [];
  const raw = await safeReadText(procMeminfoPath);
  if (raw === null) {
    return {
      ramTotalGiB: null,
      ramAvailableGiB: null,
      ramUsedGiB: null,
      swapTotalMiB: null,
      swapFreeMiB: null,
      swapUsedMiB: null,
      zeroSsdCompliant: false,
      anomalies: ['missing_proc_meminfo'],
    };
  }

  let memTotalKiB = null;
  let memAvailableKiB = null;
  let swapTotalKiB = null;
  let swapFreeKiB = null;
  let seenMemTotal = false;
  let seenMemAvailable = false;
  let seenSwapTotal = false;
  let seenSwapFree = false;

  const rawLen = raw.length;
  let pos = 0;
  while (pos < rawLen) {
    let end = raw.indexOf('\n', pos);
    if (end === -1) end = rawLen;
    const trimmed = raw.slice(pos, end).trim();
    pos = end + 1;
    if (trimmed.length < 10) continue;
    const firstCh = trimmed.charCodeAt(0);
    if (firstCh === 77) { // 'M'
      if (!trimmed.startsWith('MemTotal:') && !trimmed.startsWith('MemAvailable:')) continue;
    } else if (firstCh === 83) { // 'S'
      if (!trimmed.startsWith('SwapTotal:') && !trimmed.startsWith('SwapFree:')) continue;
    } else {
      continue;
    }
    const match = RE_MEMINFO_LINE.exec(trimmed);
    if (!match) continue;
    const key = match[1];
    if (!MEMINFO_TARGET_KEYS.has(key)) continue;
    const val = RE_DIGITS.test(match[2]) ? Number(match[2]) : NaN;
    const valid = Number.isSafeInteger(val);
    if (key === 'MemTotal') {
      if (!valid || seenMemTotal) { memTotalKiB = null; anomalies.push('invalid_meminfo_MemTotal'); }
      else memTotalKiB = val;
      seenMemTotal = true;
    } else if (key === 'MemAvailable') {
      if (!valid || seenMemAvailable) { memAvailableKiB = null; anomalies.push('invalid_meminfo_MemAvailable'); }
      else memAvailableKiB = val;
      seenMemAvailable = true;
    } else if (key === 'SwapTotal') {
      if (!valid || seenSwapTotal) { swapTotalKiB = null; anomalies.push('invalid_meminfo_SwapTotal'); }
      else swapTotalKiB = val;
      seenSwapTotal = true;
    } else if (key === 'SwapFree') {
      if (!valid || seenSwapFree) { swapFreeKiB = null; anomalies.push('invalid_meminfo_SwapFree'); }
      else swapFreeKiB = val;
      seenSwapFree = true;
    }
  }

  let ramUsedGiB = null;
  if (memTotalKiB !== null && memAvailableKiB !== null) {
    if (memAvailableKiB > memTotalKiB) {
      anomalies.push('meminfo_available_exceeds_total');
    } else {
      ramUsedGiB = roundOrNull((memTotalKiB - memAvailableKiB) / KIB_PER_GIB, 3);
    }
  } else {
    anomalies.push('incomplete_meminfo_ram');
  }

  let swapUsedMiB = null;
  if (swapTotalKiB !== null && swapFreeKiB !== null) {
    if (swapFreeKiB > swapTotalKiB) {
      anomalies.push('meminfo_swap_free_exceeds_total');
    } else {
      // A 4 KiB page is real swap even though it rounds to 0.00 MiB.
      swapUsedMiB = (swapTotalKiB - swapFreeKiB) / KIB_PER_MIB;
    }
  } else {
    anomalies.push('incomplete_meminfo_swap');
  }

  return {
    ramTotalGiB: memTotalKiB !== null ? roundOrNull(memTotalKiB / KIB_PER_GIB, 3) : null,
    ramAvailableGiB: memAvailableKiB !== null ? roundOrNull(memAvailableKiB / KIB_PER_GIB, 3) : null,
    ramUsedGiB,
    swapTotalMiB: swapTotalKiB !== null ? roundOrNull(swapTotalKiB / KIB_PER_MIB, 2) : null,
    swapFreeMiB: swapFreeKiB !== null ? roundOrNull(swapFreeKiB / KIB_PER_MIB, 2) : null,
    swapUsedMiB,
    zeroSsdCompliant: swapUsedMiB !== null && swapUsedMiB === 0,
    anomalies,
  };
}

/**
 * Calculates real-time electricity cost (default 31 JPY/kWh) and tok/s/W efficiency.
 * Fail-closed: returns null for derived metrics whenever inputs are missing, NaN, or invalid.
 *
 * @param {{
 *   powerW: number | null | undefined,
 *   tokensPerSec?: number | null | undefined,
 *   jpyPerKwh?: number,
 * }} params
 * @returns {{
 *   jpyPerKwh: number,
 *   jpyPerHour: number | null,
 *   tokensPerSec: number | null,
 *   tokensPerSecPerWatt: number | null,
 *   jpyPer1kTokens: number | null,
 * }}
 */
export function computePowerEfficiency(params = {}) {
  const {
    powerW,
    tokensPerSec = null,
    jpyPerKwh = RX7800XT_CONSTANTS.DEFAULT_JPY_PER_KWH,
  } = params && typeof params === 'object' ? params : {};
  const validRate =
    parseStrictNumber(jpyPerKwh, BOUNDS_MIN_0) ?? RX7800XT_CONSTANTS.DEFAULT_JPY_PER_KWH;
  const validPowerW = parseStrictNumber(powerW, BOUNDS_POWER_W);
  const validTps = parseStrictNumber(tokensPerSec, BOUNDS_MIN_0);

  const jpyPerHour =
    validPowerW !== null ? roundOrNull((validPowerW / 1000) * validRate, 4) : null;

  const tokensPerSecPerWatt =
    validPowerW !== null && validPowerW > 0 && validTps !== null
      ? roundOrNull(validTps / validPowerW, 4)
      : null;

  const jpyPer1kTokens =
    jpyPerHour !== null && validTps !== null && validTps > 0
      ? roundOrNull((jpyPerHour / (validTps * 3600)) * 1000, 6)
      : null;

  return {
    jpyPerKwh: validRate,
    jpyPerHour,
    tokensPerSec: validTps,
    tokensPerSecPerWatt,
    jpyPer1kTokens,
  };
}

/**
 * Default command runner using `child_process.execFile`.
 * @param {string} command
 * @param {string[]} args
 * @returns {Promise<{ stdout: string, stderr: string }>}
 */
let cachedRocmCliEnv = null;
let cachedRocmCliKey = '';
let cachedRocmCliAt = 0;
const ROCM_CLI_ENV_TTL_MS = 60_000;

function rocmCliEnv(baseEnv = process.env) {
  const isDefaultEnv = baseEnv === process.env;
  if (isDefaultEnv) {
    const key = `${baseEnv.ROCM_PATH ?? ''}\u0000${baseEnv.PATH ?? ''}\u0000${baseEnv.LD_LIBRARY_PATH ?? ''}\u0000${baseEnv.CUDA_HOME ?? ''}\u0000${baseEnv.CUDA_PATH ?? ''}`;
    const nowMs = Date.now();
    if (cachedRocmCliEnv !== null && cachedRocmCliKey === key && nowMs - cachedRocmCliAt < ROCM_CLI_ENV_TTL_MS) {
      return cachedRocmCliEnv;
    }
    cachedRocmCliKey = key;
    cachedRocmCliAt = nowMs;
  }
  const next = { ...baseEnv };
  const rocmRoots = [];
  if (typeof next.ROCM_PATH === 'string' && next.ROCM_PATH.trim()) rocmRoots.push(next.ROCM_PATH.trim());
  if (!rocmRoots.includes('/opt/rocm')) rocmRoots.push('/opt/rocm');
  const pathSets = Object.create(null);
  const appendPath = (key, dir) => {
    try { if (!existsSync(dir)) return; } catch { return; }
    let seen = pathSets[key];
    if (!seen) {
      const cur = typeof next[key] === 'string' ? next[key] : '';
      seen = new Set(cur ? cur.split(path.delimiter).filter(Boolean) : []);
      pathSets[key] = seen;
    }
    if (!seen.has(dir)) {
      seen.add(dir);
      const cur = typeof next[key] === 'string' ? next[key] : '';
      next[key] = cur ? `${cur}${path.delimiter}${dir}` : dir;
    }
  };
  for (const root of rocmRoots) {
    appendPath('PATH', path.join(root, 'bin'));
    appendPath('LD_LIBRARY_PATH', path.join(root, 'lib'));
    appendPath('LD_LIBRARY_PATH', path.join(root, 'lib64'));
  }
  // Preserve and propagate optional NVIDIA CUDA toolkit paths for heterogeneous multi-GPU coexistence
  const cudaRoots = [];
  for (const k of CUDA_ENV_KEYS) {
    if (typeof next[k] === 'string' && next[k].trim() && !cudaRoots.includes(next[k].trim())) {
      cudaRoots.push(next[k].trim());
    }
  }
  if (!cudaRoots.includes('/usr/local/cuda')) cudaRoots.push('/usr/local/cuda');
  for (const root of cudaRoots) {
    appendPath('PATH', path.join(root, 'bin'));
    appendPath('LD_LIBRARY_PATH', path.join(root, 'lib64'));
    appendPath('LD_LIBRARY_PATH', path.join(root, 'lib'));
  }
  if (isDefaultEnv) cachedRocmCliEnv = next;
  return next;
}

/**
 * Process-group-safe command runner with bounded stdout/stderr buffers and SIGTERM -> SIGKILL fallback.
 * @param {string} command
 * @param {string[]} args
 * @returns {Promise<{ stdout: string, stderr: string }>}
 */
async function defaultExecCommand(command, args, opts = {}) {
  const { timeoutMs: rawTimeout = 3000, maxBuffer: rawMaxBuf = 1024 * 1024 } = opts && typeof opts === 'object' ? opts : {};
  const timeoutMs = Number.isFinite(Number(rawTimeout)) && Number(rawTimeout) > 0 ? Number(rawTimeout) : 3000;
  const maxBuffer = Number.isFinite(Number(rawMaxBuf)) && Number(rawMaxBuf) > 0 ? Math.floor(Number(rawMaxBuf)) : 1024 * 1024;
  return new Promise((resolveRun, reject) => {
    let settled = false;
    let stdoutBytes = 0;
    let stderrBytes = 0;
    const stdoutChunks = [];
    const stderrChunks = [];
    let killFallback = null;

    const proc = spawn(command, args, {
      detached: process.platform !== 'win32',
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: rocmCliEnv(process.env),
    });

    const killGroup = (signal) => {
      if (process.platform !== 'win32' && Number.isInteger(proc.pid) && proc.pid > 0) {
        try { process.kill(-proc.pid, signal); return; } catch { /* group gone */ }
      }
      try { proc.kill(signal); } catch { /* already exited */ }
    };

    const clearKillFallback = () => {
      if (killFallback) { clearTimeout(killFallback); killFallback = null; }
    };

    const finish = (err, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(alarm);
      if (err) reject(err);
      else resolveRun(value);
    };

    const terminateFor = (message) => {
      killGroup('SIGTERM');
      if (!killFallback) {
        killFallback = setTimeout(() => {
          killFallback = null;
          if (proc.exitCode == null && proc.signalCode == null) killGroup('SIGKILL');
        }, 500);
        killFallback.unref?.();
      }
      finish(new Error(message));
    };

    proc.once('exit', clearKillFallback);
    proc.once('close', clearKillFallback);
    proc.once('error', clearKillFallback);

    const alarm = setTimeout(() => terminateFor(`${command} timed out after ${timeoutMs}ms`), timeoutMs);
    alarm.unref?.();

    proc.stdout?.on('data', (chunk) => {
      if (settled) return;
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk), 'utf8');
      stdoutBytes += buf.length;
      if (stdoutBytes > maxBuffer) {
        terminateFor(`${command} stdout exceeded ${maxBuffer} bytes`);
        return;
      }
      stdoutChunks.push(buf);
    });

    proc.stderr?.on('data', (chunk) => {
      if (settled) return;
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk), 'utf8');
      stderrBytes += buf.length;
      if (stderrBytes <= 65536) stderrChunks.push(buf);
    });

    proc.once('error', (err) => finish(err));
    proc.once('close', (code) => {
      const stdout = stdoutChunks.length === 0 ? '' : stdoutChunks.length === 1 ? stdoutChunks[0].toString('utf8') : Buffer.concat(stdoutChunks, stdoutBytes).toString('utf8');
      const stderr = stderrChunks.length === 0 ? '' : stderrChunks.length === 1 ? stderrChunks[0].toString('utf8') : Buffer.concat(stderrChunks).toString('utf8');
      if (code === 0) finish(null, { stdout, stderr });
      else finish(new Error(`${command} exited with code ${code}${stderr ? `: ${stderr.slice(0, 200)}` : ''}`));
    });
  });
}

/**
 * Creates a reusable Linux ROCm 10.2 telemetry reader with injectable dependencies.
 *
 * @param {{
 *   sysRoot?: string,
 *   procMeminfoPath?: string,
 *   execCommand?: (cmd: string, args: string[]) => Promise<{ stdout: string, stderr?: string } | string>,
 *   jpyPerKwh?: number,
 *   now?: () => Date,
 * }} [options]
 */
export function createLinuxRocmTelemetryReader({
  sysRoot = '/sys',
  procMeminfoPath = '/proc/meminfo',
  execCommand = defaultExecCommand,
  jpyPerKwh = RX7800XT_CONSTANTS.DEFAULT_JPY_PER_KWH,
  now = () => new Date(),
  smiFailureCooldownMs = 30_000,
} = {}) {
  const effectiveCooldownMs =
    typeof smiFailureCooldownMs === 'number' && Number.isFinite(smiFailureCooldownMs) && smiFailureCooldownMs >= 0
      ? smiFailureCooldownMs
      : 30_000;
  let amdSmiCooldownUntilMs = 0;
  let rocmSmiCooldownUntilMs = 0;
  let nvidiaSmiCooldownUntilMs = 0;
  /**
   * Captures a single normalized telemetry snapshot ready for `thermal-roofline-shifter.mjs`
   * and `Rx7800XtDrawer.tsx`.
   *
   * @param {{ tokensPerSec?: number | null }} [sampleOptions]
   */
  async function readSnapshot(sampleOptions = {}) {
    const { tokensPerSec = null, includeSecondaryNvidia = false } =
      sampleOptions && typeof sampleOptions === 'object' ? sampleOptions : {};
    const nowDate = typeof now === 'function' ? now() : new Date();
    const validNowDate = nowDate instanceof Date && !Number.isNaN(nowDate.getTime()) ? nowDate : new Date();
    const nowMs = validNowDate.getTime();
    const timestampIso = validNowDate.toISOString();
    const anomalies = [];

    const [drmScan, system] = await Promise.all([
      scanDrmCards(sysRoot),
      readProcMeminfo(procMeminfoPath),
    ]);
    const card = drmScan.rx7800xtCard;
    const nvidiaCards = drmScan.nvidiaCards;
    anomalies.push(...system.anomalies);

    const [displayInfo, sysfsMetrics] = card
      ? await Promise.all([detectDisplayProfile(card.cardName, sysRoot, drmScan.entries), readSysfsGpuMetrics(card.deviceDir)])
      : [{
          profile: LINUX_ROCM_PROFILES.linux_rocm_headless.id,
          displayAttached: false,
          vramCapMiB: LINUX_ROCM_PROFILES.linux_rocm_headless.vramCapMiB,
          vramCapGiB: LINUX_ROCM_PROFILES.linux_rocm_headless.vramCapGiB,
          connectedConnectors: [],
          connectors: [],
        }, null];

    if (sysfsMetrics) {
      anomalies.push(...sysfsMetrics.anomalies);
    } else {
      anomalies.push('rx7800xt_card_not_found');
    }

    let hasAnySysfsMetric = false;
    let needsAmdSmiFallback = sysfsMetrics === null;
    if (sysfsMetrics !== null) {
      for (let i = 0; i < CORE_TELEMETRY_FIELDS.length; i += 1) {
        if (sysfsMetrics[CORE_TELEMETRY_FIELDS[i]] !== null) hasAnySysfsMetric = true;
        else needsAmdSmiFallback = true;
      }
    }

    let amdSmiMetrics = null;
    let usedAmdSmi = false;
    let rocmSmiMetrics = null;
    let usedRocmSmi = false;

    if (needsAmdSmiFallback) {
      if (effectiveCooldownMs > 0 && nowMs < amdSmiCooldownUntilMs) {
        anomalies.push('amd_smi_cooldown');
      } else {
        try {
          const res = await execCommand('amd-smi', AMD_SMI_ARGS);
          amdSmiCooldownUntilMs = 0;
          const stdout = typeof res === 'string' ? res : res?.stdout ?? '';
          amdSmiMetrics = parseAmdSmiJson(stdout, { pciSlot: card?.pciSlot ?? null });
          if (amdSmiMetrics) {
            usedAmdSmi = CORE_TELEMETRY_FIELDS.some(
              (key) => (sysfsMetrics ? sysfsMetrics[key] === null : true) && amdSmiMetrics[key] !== null
            );
          } else {
            anomalies.push('amd_smi_no_matching_rx7800xt');
          }
        } catch {
          if (effectiveCooldownMs > 0) amdSmiCooldownUntilMs = nowMs + effectiveCooldownMs;
          anomalies.push('amd_smi_exec_failed');
        }
      }

      // One good field in amd-smi must not suppress the missing critical
      // sensors. Do not start another process just for ancillary fields.
      const needsRocmSmi = !usedAmdSmi || CRITICAL_ROCM_FALLBACK_FIELDS.some(
        key => sysfsMetrics?.[key] == null && amdSmiMetrics?.[key] == null
      );
      if (needsRocmSmi) {
        if (!(effectiveCooldownMs > 0 && nowMs < rocmSmiCooldownUntilMs)) {
          try {
            const res = await execCommand('rocm-smi', ROCM_SMI_ARGS);
            rocmSmiCooldownUntilMs = 0;
            const stdout = typeof res === 'string' ? res : res?.stdout ?? '';
            rocmSmiMetrics = parseRocmSmiJson(stdout, { pciSlot: card?.pciSlot ?? amdSmiMetrics?.pciSlot ?? null });
            if (rocmSmiMetrics) {
              usedRocmSmi = CORE_TELEMETRY_FIELDS.some(
                key => sysfsMetrics?.[key] == null && amdSmiMetrics?.[key] == null && rocmSmiMetrics[key] != null
              );
            }
          } catch {
            if (effectiveCooldownMs > 0) rocmSmiCooldownUntilMs = nowMs + effectiveCooldownMs;
            // rocm-smi optional secondary fallback; amd_smi_* anomaly already recorded
          }
        }
      }
    }

    const pick = (key) => {
      const fromSysfs = sysfsMetrics ? sysfsMetrics[key] : null;
      if (fromSysfs !== null) return fromSysfs;
      if (amdSmiMetrics && amdSmiMetrics[key] !== null) return amdSmiMetrics[key];
      return rocmSmiMetrics ? rocmSmiMetrics[key] : null;
    };

    const edgeTempC = pick('edgeTempC');
    const junctionTempC = pick('junctionTempC');
    const tMemC = pick('tMemC');
    const powerW = pick('powerW');
    const vramUsedMiB = pick('vramUsedMiB');
    const vramTotalMiB = pick('vramTotalMiB');
    const gpuBusyPercent = pick('gpuBusyPercent');
    const sclkMhz = sysfsMetrics?.sclkMhz ?? null;

    let source = '';
    if (hasAnySysfsMetric) source = 'sysfs';
    if (usedAmdSmi) source = source ? `${source}+amd-smi` : 'amd-smi';
    if (usedRocmSmi) source = source ? `${source}+rocm-smi` : 'rocm-smi';
    if (!source) source = 'unavailable';

    // Mandatory safety-critical sensors for fail-closed TPRS operation
    if (tMemC === null) anomalies.push('missing_t_mem_c');
    if (powerW === null) anomalies.push('missing_power_w');
    if (vramUsedMiB === null) anomalies.push('missing_vram_used_mib');
    if (system.swapUsedMiB === null) anomalies.push('missing_swap_used_mib');

    const failClosed =
      tMemC === null ||
      powerW === null ||
      vramUsedMiB === null ||
      system.swapUsedMiB === null ||
      source === 'unavailable';

    const tMemOverLimit = tMemC !== null ? tMemC > RX7800XT_CONSTANTS.T_MEM_LIMIT_C : true;
    const powerOverLimit = powerW !== null ? powerW > RX7800XT_CONSTANTS.PPT_LIMIT_W : true;
    const vramOverCap = vramUsedMiB !== null ? vramUsedMiB > displayInfo.vramCapMiB : true;
    const vramHeadroomMiB =
      vramUsedMiB !== null ? roundOrNull(displayInfo.vramCapMiB - vramUsedMiB, 2) : null;

    // Optional secondary NVIDIA GPU telemetry (e.g. RTX 3060 sm_86) when present in sysfs or explicitly requested
    let secondaryGpus = [];
    if (nvidiaCards.length > 0 || includeSecondaryNvidia === true) {
      const makeFallbackNvidiaGpus = () =>
        nvidiaCards.map((c, idx) => ({
          index: idx,
          name: 'NVIDIA GPU',
          backend: 'cuda',
          pciSlot: c.pciSlot,
          tempC: null,
          powerW: null,
          vramUsedMiB: null,
          vramTotalMiB: null,
          gpuBusyPercent: null,
          sclkMhz: null,
        }));
      if (effectiveCooldownMs > 0 && nowMs < nvidiaSmiCooldownUntilMs) {
        secondaryGpus = makeFallbackNvidiaGpus();
      } else {
        try {
          const nvRes = await execCommand('nvidia-smi', NVIDIA_SMI_ARGS);
          nvidiaSmiCooldownUntilMs = 0;
          const nvStdout = typeof nvRes === 'string' ? nvRes : nvRes?.stdout ?? '';
          secondaryGpus = parseNvidiaSmiCsv(nvStdout);
          if (!secondaryGpus.length) secondaryGpus = makeFallbackNvidiaGpus();
        } catch {
          if (effectiveCooldownMs > 0) nvidiaSmiCooldownUntilMs = nowMs + effectiveCooldownMs;
          // Non-fatal: secondary NVIDIA telemetry failure never trips primary RX 7800 XT failClosed
          secondaryGpus = makeFallbackNvidiaGpus();
        }
      }
    }

    let secUsedSum = 0;
    let secUsedCount = 0;
    let secTotalSum = 0;
    let secTotalCount = 0;
    for (let i = 0; i < secondaryGpus.length; i += 1) {
      const g = secondaryGpus[i];
      if (typeof g.vramUsedMiB === 'number' && Number.isFinite(g.vramUsedMiB)) {
        secUsedSum += g.vramUsedMiB;
        secUsedCount += 1;
      }
      if (typeof g.vramTotalMiB === 'number' && Number.isFinite(g.vramTotalMiB)) {
        secTotalSum += g.vramTotalMiB;
        secTotalCount += 1;
      }
    }
    const secondaryVramUsedMiB =
      secUsedCount > 0 && secUsedCount === secondaryGpus.length ? roundOrNull(secUsedSum, 2) : null;
    const secondaryVramTotalMiB =
      secTotalCount > 0 && secTotalCount === secondaryGpus.length ? roundOrNull(secTotalSum, 2) : null;
    const multiGpu = secondaryGpus.length > 0
      ? {
          heterogeneous: Boolean(card && secondaryGpus.length > 0),
          gpuCount: (card ? 1 : 0) + secondaryGpus.length,
          secondaryVramUsedMiB,
          secondaryVramTotalMiB,
          combinedVramUsedMiB: vramUsedMiB !== null && secondaryVramUsedMiB !== null
            ? roundOrNull(vramUsedMiB + secondaryVramUsedMiB, 2)
            : null,
          combinedVramTotalMiB: vramTotalMiB !== null && secondaryVramTotalMiB !== null
            ? roundOrNull(vramTotalMiB + secondaryVramTotalMiB, 2)
            : null,
        }
      : null;

    const efficiency = computePowerEfficiency({ powerW, tokensPerSec, jpyPerKwh });
    const uniqueAnomalies = anomalies.length <= 1 ? anomalies : Array.from(new Set(anomalies));

    return {
      schemaVersion: TELEMETRY_SCHEMA_VERSION,
      timestampIso,
      platform: 'linux',
      backend: 'rocm-10.2',
      source,
      profile: displayInfo.profile,
      displayAttached: displayInfo.displayAttached,
      vramCapMiB: displayInfo.vramCapMiB,
      device: {
        cardName: card?.cardName ?? null,
        pciSlot: card?.pciSlot ?? amdSmiMetrics?.pciSlot ?? rocmSmiMetrics?.pciSlot ?? null,
        vendorId: card?.vendorId ?? null,
        deviceId: card?.deviceId ?? null,
        gfxTarget: RX7800XT_CONSTANTS.GFX_TARGET,
        matchReason: card?.matchReason ?? null,
        hwmonDir: sysfsMetrics?.hwmonDir ?? null,
        connectedConnectors: displayInfo.connectedConnectors,
      },
      gpu: {
        edgeTempC,
        junctionTempC,
        tMemC,
        tMemLimitC: RX7800XT_CONSTANTS.T_MEM_LIMIT_C,
        powerW,
        pptLimitW: RX7800XT_CONSTANTS.PPT_LIMIT_W,
        vramUsedMiB,
        vramTotalMiB,
        vramCapMiB: displayInfo.vramCapMiB,
        vramHeadroomMiB,
        gpuBusyPercent,
        sclkMhz,
      },
      system: {
        ramTotalGiB: system.ramTotalGiB,
        ramAvailableGiB: system.ramAvailableGiB,
        ramUsedGiB: system.ramUsedGiB,
        swapTotalMiB: system.swapTotalMiB,
        swapFreeMiB: system.swapFreeMiB,
        swapUsedMiB: system.swapUsedMiB,
        zeroSsdCompliant: system.zeroSsdCompliant,
      },
      ...(secondaryGpus.length > 0 ? { secondaryGpus, multiGpu } : {}),
      efficiency,
      tprs: {
        profile: displayInfo.profile,
        t_edge_c: edgeTempC,
        t_junc_c: junctionTempC,
        t_mem_c: tMemC,
        t_mem_limit_c: RX7800XT_CONSTANTS.T_MEM_LIMIT_C,
        t_mem_over_limit: tMemOverLimit,
        power_w: powerW,
        ppt_limit_w: RX7800XT_CONSTANTS.PPT_LIMIT_W,
        power_over_limit: powerOverLimit,
        vram_used_mib: vramUsedMiB,
        vram_cap_mib: displayInfo.vramCapMiB,
        vram_over_cap: vramOverCap,
        gpu_busy_percent: gpuBusyPercent,
        sclk_mhz: sclkMhz,
        swap_used_mib: system.swapUsedMiB,
        zero_ssd_ok: system.zeroSsdCompliant,
        fail_closed: failClosed,
        anomalies: uniqueAnomalies.length ? uniqueAnomalies.slice() : [],
      },
      health: {
        ok:
          !failClosed &&
          !tMemOverLimit &&
          !powerOverLimit &&
          !vramOverCap &&
          system.zeroSsdCompliant,
        failClosed,
        anomalies: uniqueAnomalies.length ? uniqueAnomalies.slice() : [],
      },
    };
  }

  return { readSnapshot };
}

/**
 * Convenience one-shot helper for capturing a Linux ROCm 10.2 telemetry snapshot.
 *
 * @param {{
 *   sysRoot?: string,
 *   procMeminfoPath?: string,
 *   execCommand?: (cmd: string, args: string[]) => Promise<{ stdout: string, stderr?: string } | string>,
 *   jpyPerKwh?: number,
 *   tokensPerSec?: number | null,
 *   now?: () => Date,
 * }} [options]
 */
export async function readLinuxRocmTelemetry(options = {}) {
  const safeOptions = options && typeof options === 'object' ? options : {};
  const { tokensPerSec = null, includeSecondaryNvidia = false, ...readerOptions } = safeOptions;
  const reader = createLinuxRocmTelemetryReader(readerOptions);
  return reader.readSnapshot({ tokensPerSec, includeSecondaryNvidia });
}
