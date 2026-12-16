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
  if (/^0x[0-9a-f]+$/.test(trimmed)) return trimmed;
  if (/^[0-9a-f]+$/.test(trimmed)) return `0x${trimmed}`;
  return null;
}

/**
 * Parses a strict non-negative finite number within optional [min, max] bounds.
 * Returns null (fail-closed) on NaN, Infinity, negative values, or non-numeric strings.
 * @param {unknown} raw
 * @param {{ min?: number, max?: number }} [bounds]
 * @returns {number | null}
 */
export function parseStrictNumber(raw, bounds = {}) {
  const { min = 0, max = Number.POSITIVE_INFINITY } = bounds && typeof bounds === 'object' ? bounds : {};
  if (raw === null || raw === undefined) return null;
  let num;
  if (typeof raw === 'number') {
    num = raw;
  } else if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (!trimmed || /^n\/?a$/i.test(trimmed)) return null;
    num = Number(trimmed);
  } else {
    return null;
  }
  if (!Number.isFinite(num)) return null;
  if (num < min || num > max) return null;
  return Object.is(num, -0) ? 0 : num;
}

/**
 * Rounds a number to fixed decimal places, preserving null.
 * @param {number | null} value
 * @param {number} digits
 * @returns {number | null}
 */
function roundOrNull(value, digits = 2) {
  if (value === null || !Number.isFinite(value)) return null;
  const factor = 10 ** digits;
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
  for (const line of ueventText.split(/\r?\n/)) {
    const idx = line.indexOf('=');
    if (idx <= 0) continue;
    const key = line.slice(0, idx).trim();
    const val = line.slice(idx + 1).trim();
    if (key) result[key] = val;
  }
  return result;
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
  const entries = await safeReadDir(drmDir);

  const cards = entries
    .filter((name) => /^card\d+$/.test(name))
    .map((name) => ({ name, index: Number.parseInt(name.slice(4), 10) }))
    .sort((a, b) => a.index - b.index);

  const candidates = [];

  for (const { name: cardName, index: cardIndex } of cards) {
    const cardDir = path.join(drmDir, cardName);
    const deviceDir = path.join(cardDir, 'device');

    const [vendorRaw, deviceRaw, ueventRaw, vramTotalRaw, productNameRaw] = await Promise.all([
      safeReadText(path.join(deviceDir, 'vendor')),
      safeReadText(path.join(deviceDir, 'device')),
      safeReadText(path.join(deviceDir, 'uevent')),
      safeReadText(path.join(deviceDir, 'mem_info_vram_total')),
      safeReadText(path.join(deviceDir, 'product_name')),
    ]);

    const vendorId = normalizeHexId(vendorRaw);
    if (vendorId !== RX7800XT_CONSTANTS.PCI_VENDOR_AMD) {
      continue;
    }

    const deviceId = normalizeHexId(deviceRaw);
    const uevent = parseUevent(ueventRaw);
    const driver = uevent.DRIVER || null;
    const pciSlot = uevent.PCI_SLOT_NAME || null;
    const vramTotalBytes = parseStrictNumber(vramTotalRaw, { min: 1 });

    // Hard iGPU guard: if VRAM total is reported and < 15 GiB (e.g. 512 MiB–2 GiB iGPU),
    // immediately reject regardless of other hints.
    if (vramTotalBytes !== null && vramTotalBytes < RX7800XT_CONSTANTS.MIN_DISCRETE_VRAM_BYTES) {
      continue;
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
      continue;
    }

    candidates.push({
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
    });
  }

  if (candidates.length === 0) return null;

  candidates.sort((a, b) => b.priority - a.priority || a.cardIndex - b.cardIndex);
  const { priority: _ignored, ...selected } = candidates[0];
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
  const entries = await safeReadDir(drmDir);

  const cards = entries
    .filter((name) => /^card\d+$/.test(name))
    .map((name) => ({ name, index: Number.parseInt(name.slice(4), 10) }))
    .sort((a, b) => a.index - b.index);

  const nvidiaCards = [];
  for (const { name: cardName, index: cardIndex } of cards) {
    const deviceDir = path.join(drmDir, cardName, 'device');
    const [vendorRaw, deviceRaw, ueventRaw] = await Promise.all([
      safeReadText(path.join(deviceDir, 'vendor')),
      safeReadText(path.join(deviceDir, 'device')),
      safeReadText(path.join(deviceDir, 'uevent')),
    ]);
    const vendorId = normalizeHexId(vendorRaw);
    if (vendorId !== RX7800XT_CONSTANTS.PCI_VENDOR_NVIDIA) continue;
    const uevent = parseUevent(ueventRaw);
    nvidiaCards.push({
      cardName,
      cardIndex,
      vendorId,
      deviceId: normalizeHexId(deviceRaw),
      pciSlot: uevent.PCI_SLOT_NAME || null,
      driver: uevent.DRIVER || null,
    });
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
export function parseNvidiaSmiCsv(csvText) {
  if (typeof csvText !== 'string' || !csvText.trim()) return [];
  const cleanCell = (raw) => {
    const s = String(raw ?? '').trim();
    if (!s || /^\[?n\/?a\]?$/i.test(s) || /^\[not supported\]$/i.test(s)) return null;
    return s;
  };
  const gpus = [];
  for (const line of csvText.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = trimmed.split(',').map((c) => c.trim());
    if (parts.length < 7) continue;
    const index = parseStrictNumber(cleanCell(parts[0]), { min: 0, max: 64 });
    const name = cleanCell(parts[1]) || 'NVIDIA GPU';
    const rawBus = cleanCell(parts[2]);
    const pciSlot = rawBus ? rawBus.toLowerCase().replace(/^0000([0-9a-f]{4}:)/, '$1') : null;
    const tempC = parseStrictNumber(cleanCell(parts[3]), { min: 0.01, max: RX7800XT_CONSTANTS.MAX_VALID_TEMP_C });
    const powerW = parseStrictNumber(cleanCell(parts[4]), { min: 0, max: RX7800XT_CONSTANTS.MAX_VALID_POWER_W });
    const vramTotalMiB = parseStrictNumber(cleanCell(parts[6]), { min: 1 });
    let vramUsedMiB = parseStrictNumber(cleanCell(parts[5]), { min: 0 });
    if (vramUsedMiB !== null && vramTotalMiB !== null && vramUsedMiB > vramTotalMiB * 1.05) {
      vramUsedMiB = null;
    }
    const gpuBusyPercent = parseStrictNumber(cleanCell(parts[7]), { min: 0, max: RX7800XT_CONSTANTS.MAX_VALID_BUSY_PERCENT });
    const sclkMhz = parseStrictNumber(cleanCell(parts[8]), { min: 1, max: RX7800XT_CONSTANTS.MAX_VALID_SCLK_MHZ });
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
export async function detectDisplayProfile(cardName, sysRoot = '/sys') {
  const drmDir = path.join(sysRoot, 'class', 'drm');
  const entries = await safeReadDir(drmDir);
  const prefix = `${cardName}-`;

  const connectorNames = entries.filter((name) => name.startsWith(prefix)).sort();
  const connectors = await Promise.all(connectorNames.map(async name => {
    const raw = await safeReadText(path.join(drmDir, name, 'status'));
    return { name, status: raw?.trim().toLowerCase() || 'unknown' };
  }));
  const connectedConnectors = connectors.filter(c => c.status === 'connected').map(c => c.name);
  // Missing/unreadable connectors are not evidence of a headless board.
  const headless = connectors.length > 0 && connectors.every(c => c.status === 'disconnected');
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
async function findHwmonDir(deviceDir) {
  const hwmonRoot = path.join(deviceDir, 'hwmon');
  const entries = (await safeReadDir(hwmonRoot))
    .filter((name) => /^hwmon\d+$/.test(name))
    .sort((a, b) => Number.parseInt(a.slice(5), 10) - Number.parseInt(b.slice(5), 10));

  if (entries.length === 0) return null;

  for (const entry of entries) {
    const dir = path.join(hwmonRoot, entry);
    const nameRaw = await safeReadText(path.join(dir, 'name'));
    if (nameRaw && nameRaw.trim().toLowerCase() === 'amdgpu') {
      return dir;
    }
  }

  return path.join(hwmonRoot, entries[0]);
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
  const hwmonDir = await findHwmonDir(deviceDir);

  const [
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
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp1_input')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp2_input')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp3_input')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp4_input')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp1_label')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp2_label')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp3_label')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'temp4_label')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'power1_average')) : Promise.resolve(null),
    hwmonDir ? safeReadText(path.join(hwmonDir, 'power1_input')) : Promise.resolve(null),
    safeReadText(path.join(deviceDir, 'mem_info_vram_used')),
    safeReadText(path.join(deviceDir, 'mem_info_vram_total')),
    safeReadText(path.join(deviceDir, 'gpu_busy_percent')),
    safeReadText(path.join(deviceDir, 'pp_dpm_sclk')),
  ]);

  const parseMilliCelsius = (raw, label) => {
    if (raw === null) return null;
    // Reject 0 mC (0°C) as unpopulated/suspended amdgpu hwmon sentinel
    const mC = parseStrictNumber(raw, {
      min: 1,
      max: RX7800XT_CONSTANTS.MAX_VALID_TEMP_C * 1000,
    });
    if (mC === null) {
      anomalies.push(`invalid_sysfs_${label}`);
      return null;
    }
    // Preserve sensor precision until after the limit checks (84.001 C > 84 C).
    return mC / 1000;
  };

  const tempSlots = [
    { raw: temp1Raw, input: 'temp1_input', label: label1Raw?.trim().toLowerCase() || '' },
    { raw: temp2Raw, input: 'temp2_input', label: label2Raw?.trim().toLowerCase() || '' },
    { raw: temp3Raw, input: 'temp3_input', label: label3Raw?.trim().toLowerCase() || '' },
    { raw: temp4Raw, input: 'temp4_input', label: label4Raw?.trim().toLowerCase() || '' },
  ];
  const hasTempLabels = tempSlots.some((s) => s.label !== '');
  let edgeTempC = null;
  let junctionTempC = null;
  let tMemC = null;
  if (hasTempLabels) {
    for (const slot of tempSlots) {
      if (slot.raw === null) continue;
      if (slot.label.includes('edge')) edgeTempC = parseMilliCelsius(slot.raw, slot.input);
      else if (slot.label.includes('junction') || slot.label.includes('hotspot')) {
        junctionTempC = parseMilliCelsius(slot.raw, slot.input);
      } else if (slot.label.includes('mem') || slot.label.includes('vram')) {
        tMemC = parseMilliCelsius(slot.raw, slot.input);
      }
    }
  } else {
    edgeTempC = parseMilliCelsius(temp1Raw, 'temp1_input');
    junctionTempC = parseMilliCelsius(temp2Raw, 'temp2_input');
    tMemC = parseMilliCelsius(temp3Raw, 'temp3_input');
  }

  let powerW = null;
  const maxPowerUw = RX7800XT_CONSTANTS.MAX_VALID_POWER_W * 1e6;
  const avgUw = powerAvgRaw !== null ? parseStrictNumber(powerAvgRaw, { min: 0, max: maxPowerUw }) : null;
  const inputUw = powerInputRaw !== null ? parseStrictNumber(powerInputRaw, { min: 0, max: maxPowerUw }) : null;
  if (avgUw !== null && (avgUw > 0 || inputUw === null || inputUw === 0)) {
    powerW = avgUw / 1e6;
  } else if (inputUw !== null) {
    powerW = inputUw / 1e6;
  } else {
    if (powerAvgRaw !== null) anomalies.push('invalid_sysfs_power1_average');
    else if (powerInputRaw !== null) anomalies.push('invalid_sysfs_power1_input');
  }

  let vramTotalBytes = null;
  if (vramTotalRaw !== null) {
    vramTotalBytes = parseStrictNumber(vramTotalRaw, { min: 1 });
    if (vramTotalBytes === null) {
      anomalies.push('invalid_sysfs_mem_info_vram_total');
    }
  }

  let vramUsedBytes = null;
  if (vramUsedRaw !== null) {
    vramUsedBytes = parseStrictNumber(vramUsedRaw, { min: 0 });
    if (vramUsedBytes === null) {
      anomalies.push('invalid_sysfs_mem_info_vram_used');
    } else if (vramTotalBytes !== null && vramUsedBytes > vramTotalBytes * 1.05) {
      anomalies.push('vram_used_exceeds_total');
      vramUsedBytes = null;
    }
  }

  let gpuBusyPercent = null;
  if (gpuBusyRaw !== null) {
    gpuBusyPercent = parseStrictNumber(gpuBusyRaw, {
      min: 0,
      max: RX7800XT_CONSTANTS.MAX_VALID_BUSY_PERCENT,
    });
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
  if (typeof raw !== 'string' || !raw.trim()) return null;
  const lines = raw.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const activeLine = lines.find((l) => /\*$/.test(l));
  if (!activeLine) return null;
  const match = /(\d+(?:\.\d+)?)\s*mhz/i.exec(activeLine);
  if (!match) return null;
  const mhz = parseStrictNumber(match[1], { min: 1, max: RX7800XT_CONSTANTS.MAX_VALID_SCLK_MHZ });
  return mhz !== null ? roundOrNull(mhz, 1) : null;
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
    const firstObj = trimmed.indexOf('{');
    const firstArr = trimmed.indexOf('[');
    let start = -1;
    let end = -1;
    if (firstArr >= 0 && (firstObj < 0 || firstArr < firstObj)) {
      start = firstArr;
      end = trimmed.lastIndexOf(']');
    } else if (firstObj >= 0) {
      start = firstObj;
      end = trimmed.lastIndexOf('}');
    }
    if (start >= 0 && end > start) {
      try {
        return JSON.parse(trimmed.slice(start, end + 1));
      } catch {
        return null;
      }
    }
    return null;
  }
}

function firstParsed(parser, ...candidates) {
  for (const c of candidates) {
    if (c === undefined || c === null) continue;
    const v = parser(c);
    if (v !== null) return v;
  }
  return null;
}

/**
 * Unwraps an amd-smi JSON field that may be either a scalar or `{ value, unit }`.
 * @param {unknown} field
 * @returns {{ value: unknown, unit: string | null }}
 */
function unwrapAmdSmiField(field) {
  if (field && typeof field === 'object' && 'value' in field) {
    return {
      value: field.value,
      // Legacy metric output has no unit. Do not treat malformed tags as unitless.
      unit: field.unit == null ? null : typeof field.unit === 'string' ? field.unit.trim().toLowerCase() : 'invalid',
    };
  }
  return { value: field, unit: null };
}

/**
 * Converts an amd-smi VRAM measurement to MiB based on its unit.
 * @param {unknown} field
 * @returns {number | null}
 */
function parseAmdSmiMemoryMiB(field) {
  const { value, unit } = unwrapAmdSmiField(field);
  const num = parseStrictNumber(value, { min: 0 });
  if (num === null) return null;
  if (!unit || unit === 'mb' || unit === 'mib') return num;
  if (unit === 'gb' || unit === 'gib') return Number.isFinite(num * 1024) ? num * 1024 : null;
  if (unit === 'kb' || unit === 'kib') return num / 1024;
  if (unit === 'b' || unit === 'bytes') return num / BYTES_PER_MIB;
  return null;
}

/**
 * Converts an amd-smi power measurement to Watts based on its unit.
 * @param {unknown} field
 * @returns {number | null}
 */
function parseAmdSmiPowerW(field) {
  const { value, unit } = unwrapAmdSmiField(field);
  const num = parseStrictNumber(value, { min: 0 });
  if (num === null) return null;
  let watts = num;
  if (unit === 'mw') watts = num / 1000;
  else if (unit === 'uw' || unit === 'µw' || unit === 'μw') watts = num / 1e6;
  else if (unit && unit !== 'w' && unit !== 'watt' && unit !== 'watts') return null;
  if (watts < 0 || watts > RX7800XT_CONSTANTS.MAX_VALID_POWER_W) return null;
  return watts;
}

/**
 * Converts an amd-smi temperature measurement to Celsius.
 * @param {unknown} field
 * @returns {number | null}
 */
function parseAmdSmiTempC(field) {
  const { value, unit } = unwrapAmdSmiField(field);
  // AMD SMI metric JSON emits C (the human-readable variant prints °C).
  const milli = unit === 'mc' || unit === 'm°c';
  if (unit && !milli && unit !== 'c' && unit !== '°c' && unit !== 'celsius') return null;
  const num = parseStrictNumber(value);
  if (num === null) return null;
  return parseStrictNumber(milli ? num / 1000 : num, { min: 0.01, max: RX7800XT_CONSTANTS.MAX_VALID_TEMP_C });
}

// PCI domains may be printed as 4 or 8 hex digits. A known different
// address must never win on model name, VRAM size or device ID alone.
function normBdf(raw) {
  if (typeof raw !== 'string' || !raw.trim()) return null;
  return raw.trim().toLowerCase().replace(/^0000([0-9a-f]{4}:)/, '$1');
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
  const minDiscreteMiB = RX7800XT_CONSTANTS.MIN_DISCRETE_VRAM_BYTES / BYTES_PER_MIB;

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

  const parseBusy = (field) => {
    const { value } = unwrapAmdSmiField(field);
    return parseStrictNumber(value, { min: 0, max: RX7800XT_CONSTANTS.MAX_VALID_BUSY_PERCENT });
  };
  const gpuBusyPercent = firstParsed(parseBusy, usageObj.gfx_activity, usageObj.gpu_busy, selected.gpu_busy_percent);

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
  const minDiscreteMiB = RX7800XT_CONSTANTS.MIN_DISCRETE_VRAM_BYTES / BYTES_PER_MIB;

  let selected = null;
  let selectedPriority = 0;

  for (const [key, entry] of Object.entries(parsed)) {
    if (!/^card\d+$/i.test(key) || !entry || typeof entry !== 'object') continue;
    const entrySlot = normBdf(entry['PCI Bus'] ?? entry.pci_bus ?? entry.bdf);
    const vramTotalBytes = parseStrictNumber(entry['VRAM Total Memory (B)'], { min: 1 });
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
  const vramTotalBytes = parseStrictNumber(selected['VRAM Total Memory (B)'], { min: 1 });
  const vramTotalMiB = vramTotalBytes !== null ? vramTotalBytes / BYTES_PER_MIB : null;
  let vramUsedBytes = parseStrictNumber(selected['VRAM Total Used Memory (B)'], { min: 0 });
  if (vramUsedBytes !== null && vramTotalBytes !== null && vramUsedBytes > vramTotalBytes * 1.05) {
    vramUsedBytes = null;
  }
  const vramUsedMiB = vramUsedBytes !== null ? vramUsedBytes / BYTES_PER_MIB : null;
  const gpuBusyPercent = parseStrictNumber(selected['GPU use (%)'], {
    min: 0,
    max: RX7800XT_CONSTANTS.MAX_VALID_BUSY_PERCENT,
  });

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

  const valuesKiB = new Map();
  for (const line of raw.split(/\r?\n/)) {
    const match = /^([A-Za-z0-9_()]+):\s+(\S+)(?:\s+kB)?$/i.exec(line.trim());
    if (!match) continue;
    const key = match[1];
    if (key === 'MemTotal' || key === 'MemAvailable' || key === 'SwapTotal' || key === 'SwapFree') {
      const val = /^\d+$/.test(match[2]) ? Number(match[2]) : NaN;
      if (!Number.isSafeInteger(val) || valuesKiB.has(key)) {
        valuesKiB.set(key, null);
        anomalies.push(`invalid_meminfo_${key}`);
      } else {
        valuesKiB.set(key, val);
      }
    }
  }

  const memTotalKiB = valuesKiB.has('MemTotal') ? valuesKiB.get('MemTotal') : null;
  const memAvailableKiB = valuesKiB.has('MemAvailable') ? valuesKiB.get('MemAvailable') : null;
  const swapTotalKiB = valuesKiB.has('SwapTotal') ? valuesKiB.get('SwapTotal') : null;
  const swapFreeKiB = valuesKiB.has('SwapFree') ? valuesKiB.get('SwapFree') : null;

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
    parseStrictNumber(jpyPerKwh, { min: 0 }) ?? RX7800XT_CONSTANTS.DEFAULT_JPY_PER_KWH;
  const validPowerW = parseStrictNumber(powerW, {
    min: 0,
    max: RX7800XT_CONSTANTS.MAX_VALID_POWER_W,
  });
  const validTps = parseStrictNumber(tokensPerSec, { min: 0 });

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
function rocmCliEnv(baseEnv = process.env) {
  const next = { ...baseEnv };
  const rocmRoots = [];
  if (typeof next.ROCM_PATH === 'string' && next.ROCM_PATH.trim()) rocmRoots.push(next.ROCM_PATH.trim());
  if (!rocmRoots.includes('/opt/rocm')) rocmRoots.push('/opt/rocm');
  const appendPath = (key, dir) => {
    try { if (!existsSync(dir)) return; } catch { return; }
    const cur = typeof next[key] === 'string' ? next[key] : '';
    const parts = cur ? cur.split(path.delimiter).filter(Boolean) : [];
    if (!parts.includes(dir)) next[key] = cur ? `${cur}${path.delimiter}${dir}` : dir;
  };
  for (const root of rocmRoots) {
    appendPath('PATH', path.join(root, 'bin'));
    appendPath('LD_LIBRARY_PATH', path.join(root, 'lib'));
    appendPath('LD_LIBRARY_PATH', path.join(root, 'lib64'));
  }
  // Preserve and propagate optional NVIDIA CUDA toolkit paths for heterogeneous multi-GPU coexistence
  const cudaRoots = [];
  for (const k of ['CUDA_HOME', 'CUDA_PATH']) {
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
      const stdout = Buffer.concat(stdoutChunks).toString('utf8');
      const stderr = Buffer.concat(stderrChunks).toString('utf8');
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

    const [card, nvidiaCards, system] = await Promise.all([
      discoverRx7800XtCard(sysRoot),
      discoverNvidiaCards(sysRoot),
      readProcMeminfo(procMeminfoPath),
    ]);
    anomalies.push(...system.anomalies);

    const [displayInfo, sysfsMetrics] = card
      ? await Promise.all([detectDisplayProfile(card.cardName, sysRoot), readSysfsGpuMetrics(card.deviceDir)])
      : [{
          profile: LINUX_ROCM_PROFILES.linux_rocm_display.id,
          displayAttached: true,
          vramCapMiB: LINUX_ROCM_PROFILES.linux_rocm_display.vramCapMiB,
          vramCapGiB: LINUX_ROCM_PROFILES.linux_rocm_display.vramCapGiB,
          connectedConnectors: [],
          connectors: [],
        }, null];

    if (sysfsMetrics) {
      anomalies.push(...sysfsMetrics.anomalies);
    } else {
      anomalies.push('rx7800xt_card_not_found');
    }

    const coreFields = [
      'edgeTempC',
      'junctionTempC',
      'tMemC',
      'powerW',
      'vramUsedMiB',
      'vramTotalMiB',
      'gpuBusyPercent',
    ];

    const hasAnySysfsMetric =
      sysfsMetrics !== null && coreFields.some((key) => sysfsMetrics[key] !== null);
    const needsAmdSmiFallback =
      sysfsMetrics === null || coreFields.some((key) => sysfsMetrics[key] === null);

    let amdSmiMetrics = null;
    let usedAmdSmi = false;
    let rocmSmiMetrics = null;
    let usedRocmSmi = false;

    if (needsAmdSmiFallback) {
      if (effectiveCooldownMs > 0 && nowMs < amdSmiCooldownUntilMs) {
        anomalies.push('amd_smi_cooldown');
      } else {
        try {
          const res = await execCommand('amd-smi', ['metric', '--json']);
          amdSmiCooldownUntilMs = 0;
          const stdout = typeof res === 'string' ? res : res?.stdout ?? '';
          amdSmiMetrics = parseAmdSmiJson(stdout, { pciSlot: card?.pciSlot ?? null });
          if (amdSmiMetrics) {
            usedAmdSmi = coreFields.some(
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
      const needsRocmSmi = !usedAmdSmi || ['tMemC', 'powerW', 'vramUsedMiB'].some(
        key => sysfsMetrics?.[key] == null && amdSmiMetrics?.[key] == null
      );
      if (needsRocmSmi) {
        if (!(effectiveCooldownMs > 0 && nowMs < rocmSmiCooldownUntilMs)) {
          try {
            const res = await execCommand('rocm-smi', [
              '--showtemp',
              '--showuse',
              '--showpower',
              '--showmeminfo',
              'vram',
              '--showbus',
              '--json',
            ]);
            rocmSmiCooldownUntilMs = 0;
            const stdout = typeof res === 'string' ? res : res?.stdout ?? '';
            rocmSmiMetrics = parseRocmSmiJson(stdout, { pciSlot: card?.pciSlot ?? amdSmiMetrics?.pciSlot ?? null });
            if (rocmSmiMetrics) {
              usedRocmSmi = coreFields.some(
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

    const source = [hasAnySysfsMetric && 'sysfs', usedAmdSmi && 'amd-smi', usedRocmSmi && 'rocm-smi']
      .filter(Boolean).join('+') || 'unavailable';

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
          const nvRes = await execCommand('nvidia-smi', [
            '--query-gpu=index,name,pci.bus_id,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu,clocks.gr',
            '--format=csv,noheader,nounits',
          ]);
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

    const secondaryUsedVals = secondaryGpus.map((g) => g.vramUsedMiB).filter((v) => typeof v === 'number' && Number.isFinite(v));
    const secondaryTotalVals = secondaryGpus.map((g) => g.vramTotalMiB).filter((v) => typeof v === 'number' && Number.isFinite(v));
    const secondaryVramUsedMiB = secondaryUsedVals.length > 0 && secondaryUsedVals.length === secondaryGpus.length
      ? roundOrNull(secondaryUsedVals.reduce((sum, v) => sum + v, 0), 2)
      : null;
    const secondaryVramTotalMiB = secondaryTotalVals.length > 0 && secondaryTotalVals.length === secondaryGpus.length
      ? roundOrNull(secondaryTotalVals.reduce((sum, v) => sum + v, 0), 2)
      : null;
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
        anomalies: [...new Set(anomalies)],
      },
      health: {
        ok:
          !failClosed &&
          !tMemOverLimit &&
          !powerOverLimit &&
          !vramOverCap &&
          system.zeroSsdCompliant,
        failClosed,
        anomalies: [...new Set(anomalies)],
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
