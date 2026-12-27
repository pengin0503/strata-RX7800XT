/**
 * Zone-A Desktop Host telemetry helper for AMD Radeon RX 7800 XT (gfx1101).
 * Evaluates GDDR6 T_mem thermal ladder, computes wall-power cost in JPY per 1M output tokens
 * and tok/J efficiency, provides a mockable HWiNFO Virtual Sensor Bridge (VSB) poller,
 * and normalizes the unified telemetry schema across ADLX+DXGI -> HWiNFO64 -> unavailable fallback.
 *
 * Zero external dependencies (Node ESM).
 */

import { VRAM_CAP_MIB } from './vram-budget.mjs';

export const DEFAULT_JPY_PER_KWH = 31;

export const TMEM_THRESHOLDS_C = Object.freeze({
  GREEN_MAX: 84,
  AMBER_MIN: 86,
  ORANGE_MIN: 90,
  RED_MIN: 94,
});

export const TJUNCTION_THRESHOLDS_C = Object.freeze({
  NORMAL_MAX: 95,
  WARN_MIN: 100,
  THROTTLE_MIN: 110,
});

export const TELEMETRY_SOURCES = Object.freeze([
  'adlx+dxgi',
  'hwinfo64',
  'linux-sysfs',
  'linux-sysfs+amd-smi',
  'linux-amd-smi',
  'linux-sysfs+rocm-smi',
  'linux-rocm-smi',
  'unavailable',
]);

const LADDER_RANK = Object.freeze({ UNKNOWN: 0, GREEN: 1, YELLOW: 2, ORANGE: 3, RED: 4 });
const VALID_LADDER_LEVELS = new Set(Object.keys(LADDER_RANK));

const isValidTempC = (v) => Number.isFinite(v) && v > 0 && v <= 150;
const validTemp = (v) => (isValidTempC(v) ? v : null);
const validNonNeg = (v) => (Number.isFinite(v) && v >= 0 ? v : null);
const roundTo = (value, factor) => Math.round((value + Number.EPSILON) * factor) / factor;
const roundTo2 = (value) => roundTo(value, 100);
const roundTo4 = (value) => roundTo(value, 10000);
const safeObj = (v) => (v && typeof v === 'object' ? v : {});

export function pickAmdGpuTempC(input = {}) {
  const { junctionC = null, hotspotC = null, edgeC = null, gpuC = null } = safeObj(input);
  for (const candidate of [junctionC, hotspotC, edgeC, gpuC]) {
    if (isValidTempC(candidate)) return candidate;
  }
  return null;
}

export function evaluateTjunctionStatus(tJunctionC) {
  if (!isValidTempC(tJunctionC)) {
    return { level: 'UNKNOWN', action: 'none' };
  }
  if (tJunctionC >= TJUNCTION_THRESHOLDS_C.THROTTLE_MIN) return { level: 'RED', action: 'emergency_stop' };
  if (tJunctionC >= TJUNCTION_THRESHOLDS_C.WARN_MIN) return { level: 'ORANGE', action: 'boost_cooling' };
  return { level: 'GREEN', action: 'none' };
}

export function evaluateTmemLadder(tMemC, consecutiveAmberSessions = 0) {
  if (!isValidTempC(tMemC)) {
    return { level: 'UNKNOWN', action: 'none' };
  }
  if (tMemC >= TMEM_THRESHOLDS_C.RED_MIN) {
    return { level: 'RED', action: 'emergency_stop' };
  }
  if (tMemC >= TMEM_THRESHOLDS_C.ORANGE_MIN) {
    return { level: 'ORANGE', action: 'boost_cooling' };
  }
  if (tMemC >= TMEM_THRESHOLDS_C.AMBER_MIN) {
    const amberCount =
      Number.isFinite(consecutiveAmberSessions) && consecutiveAmberSessions > 0
        ? Math.floor(consecutiveAmberSessions)
        : 0;
    if (amberCount >= 5) return { level: 'YELLOW', action: 'persistent_cool_lock' };
    if (amberCount >= 3) return { level: 'YELLOW', action: 'switch_summer_cool' };
    return { level: 'YELLOW', action: 'monitor' };
  }
  return { level: 'GREEN', action: 'none' };
}

export function computeTokPerJoule(input = {}) {
  const { decodeTokS, watts } = safeObj(input);
  if (!Number.isFinite(decodeTokS) || decodeTokS <= 0 || !Number.isFinite(watts) || watts <= 0) {
    return null;
  }
  return roundTo4(decodeTokS / watts);
}

export function computeJpyPer1MOut(input = {}) {
  const {
    gpuW,
    cpuW,
    decodeTokS,
    baseSystemW = 35,
    psuEfficiency = 0.90,
    jpyPerKwh = DEFAULT_JPY_PER_KWH,
  } = safeObj(input);

  if (
    !Number.isFinite(gpuW) || gpuW < 0 ||
    !Number.isFinite(cpuW) || cpuW < 0 ||
    !Number.isFinite(baseSystemW) || baseSystemW < 0
  ) {
    throw new RangeError('gpuW, cpuW, and baseSystemW must be non-negative finite numbers');
  }
  if (!Number.isFinite(psuEfficiency) || psuEfficiency <= 0 || psuEfficiency > 1) {
    throw new RangeError('psuEfficiency must be a finite number in (0, 1]');
  }
  if (!Number.isFinite(jpyPerKwh) || jpyPerKwh < 0) {
    throw new RangeError('jpyPerKwh must be a non-negative finite number');
  }

  const rawWallW = (gpuW + cpuW + baseSystemW) / psuEfficiency;
  const wallW = roundTo2(rawWallW);

  if (!Number.isFinite(decodeTokS) || decodeTokS <= 0) {
    return { wallW, jpyPer1MOut: null, tokPerJ: null };
  }

  const hoursPer1MOut = 1_000_000 / decodeTokS / 3600;
  const jpyPer1MOut = roundTo2(hoursPer1MOut * (rawWallW / 1000) * jpyPerKwh);
  const tokPerJ = computeTokPerJoule({ decodeTokS, watts: rawWallW });

  return { wallW, jpyPer1MOut, tokPerJ };
}

export function computeSessionJpyDelta(input = {}) {
  const {
    tbpWatts,
    cpuW = 20,
    baseSystemW = 35,
    psuEfficiency = 0.90,
    elapsedSec = 0,
    jpyPerKwh = DEFAULT_JPY_PER_KWH,
  } = safeObj(input);

  if (
    !Number.isFinite(tbpWatts) || tbpWatts < 0 ||
    !Number.isFinite(cpuW) || cpuW < 0 ||
    !Number.isFinite(baseSystemW) || baseSystemW < 0 ||
    !Number.isFinite(elapsedSec) || elapsedSec <= 0 ||
    !Number.isFinite(psuEfficiency) || psuEfficiency <= 0 || psuEfficiency > 1 ||
    !Number.isFinite(jpyPerKwh) || jpyPerKwh < 0
  ) {
    return 0;
  }
  const wallW = (tbpWatts + cpuW + baseSystemW) / psuEfficiency;
  const kwh = (wallW / 1000) * (elapsedSec / 3600);
  return roundTo4(kwh * jpyPerKwh);
}

export function normalizeTelemetrySnapshot(raw = null, options = {}) {
  const { source = 'unavailable', sessionJpy = 0 } = safeObj(options);
  const safeSource = TELEMETRY_SOURCES.includes(source) ? source : 'unavailable';

  const tbpWatts = validNonNeg(raw?.tbp_watts) ?? validNonNeg(raw?.gpuW);
  const tMemC = validTemp(raw?.t_mem_c) ?? validTemp(raw?.tMemC);
  const vramGlobalUsedMib = validNonNeg(raw?.vram_global_used_mib) ?? validNonNeg(raw?.vramUsedMib);
  const dxgiBudgetMib =
    Number.isFinite(raw?.dxgi_budget_mib) && raw.dxgi_budget_mib > 0
      ? raw.dxgi_budget_mib
      : Number.isFinite(raw?.vramBudgetMib) && raw.vramBudgetMib > 0
        ? raw.vramBudgetMib
        : VRAM_CAP_MIB;
  const tJunctionC =
    validTemp(raw?.t_junction_c) ??
    validTemp(raw?.t_junc_c) ??
    validTemp(raw?.tJunctionC) ??
    validTemp(raw?.hotspot_c) ??
    validTemp(raw?.hotspotC);
  const tEdgeC = validTemp(raw?.t_edge_c) ?? validTemp(raw?.tEdgeC);
  const tGpuFallbackC = validTemp(raw?.gpu_temp_c) ?? validTemp(raw?.gpuTempC);
  const gpuTempC = pickAmdGpuTempC({ junctionC: tJunctionC, edgeC: tEdgeC, gpuC: tGpuFallbackC });

  const ladder = tMemC !== null
    ? evaluateTmemLadder(tMemC, raw?.consecutiveAmberSessions ?? 0)
    : { level: 'UNKNOWN', action: 'none' };
  const tjStatus = evaluateTjunctionStatus(tJunctionC);
  const computedLevel = (LADDER_RANK[tjStatus.level] ?? 0) > (LADDER_RANK[ladder.level] ?? 0) ? tjStatus.level : ladder.level;
  const ladderState =
    typeof raw?.ladder_state === 'string' && VALID_LADDER_LEVELS.has(raw.ladder_state)
      ? raw.ladder_state
      : computedLevel;
  const normalizedSessionJpy =
    Number.isFinite(raw?.session_jpy) && raw.session_jpy >= 0
      ? roundTo4(raw.session_jpy)
      : Number.isFinite(sessionJpy) && sessionJpy >= 0
        ? roundTo4(sessionJpy)
        : 0;

  return {
    source: safeSource,
    tbp_watts: tbpWatts,
    t_mem_c: tMemC,
    t_junction_c: tJunctionC,
    t_edge_c: tEdgeC,
    gpu_temp_c: gpuTempC,
    vram_global_used_mib: vramGlobalUsedMib,
    dxgi_budget_mib: Math.min(dxgiBudgetMib, VRAM_CAP_MIB),
    ladder_state: ladderState,
    session_jpy: normalizedSessionJpy,
  };
}

export async function readTelemetryWithFallback(options = {}) {
  const { adlxDxgiProvider = null, hwinfoProvider = null, sessionJpy = 0 } = safeObj(options);
  for (const [provider, source] of [[adlxDxgiProvider, 'adlx+dxgi'], [hwinfoProvider, 'hwinfo64']]) {
    if (typeof provider === 'function') {
      try {
        const data = await provider();
        if (data && typeof data === 'object') {
          return normalizeTelemetrySnapshot(data, { source, sessionJpy });
        }
      } catch {
        // Fall through to next provider
      }
    }
  }
  return normalizeTelemetrySnapshot(null, { source: 'unavailable', sessionJpy });
}

export function createHwinfoPoller(options = {}) {
  const {
    readVsbFn = null,
    intervalMs = 2000,
    onSample = null,
    onError = null,
    baseSystemW = 35,
    psuEfficiency = 0.90,
    jpyPerKwh = DEFAULT_JPY_PER_KWH,
  } = safeObj(options);

  if (!Number.isFinite(intervalMs) || intervalMs <= 0) {
    throw new RangeError('intervalMs must be a positive finite number');
  }

  let timer = null;
  let inFlight = false;
  let lastSample = null;

  function emitSample(snapshot) {
    lastSample = snapshot;
    if (typeof onSample === 'function') {
      try {
        const res = onSample(snapshot);
        if (res && typeof res.catch === 'function') res.catch(() => {});
      } catch {
        // Isolate observer callback errors from telemetry polling
      }
    }
    return snapshot;
  }

  async function sample() {
    const timestamp = new Date().toISOString();
    const raw = typeof readVsbFn === 'function' ? await readVsbFn() : null;
    if (!raw || typeof raw !== 'object') {
      return emitSample({ ok: false, source: 'unavailable', timestamp, raw: null, tmem: null, power: null });
    }

    const tmem = Number.isFinite(raw.tMemC)
      ? evaluateTmemLadder(raw.tMemC, raw.consecutiveAmberSessions ?? 0)
      : null;

    let power = null;
    if (Number.isFinite(raw.gpuW) && raw.gpuW >= 0 && Number.isFinite(raw.cpuW) && raw.cpuW >= 0) {
      try {
        power = computeJpyPer1MOut({
          gpuW: raw.gpuW,
          cpuW: raw.cpuW,
          decodeTokS: raw.decodeTokS ?? 0,
          baseSystemW: raw.baseSystemW ?? baseSystemW,
          psuEfficiency: raw.psuEfficiency ?? psuEfficiency,
          jpyPerKwh: raw.jpyPerKwh ?? jpyPerKwh,
        });
      } catch {
        power = null;
      }
    }

    return emitSample({ ok: true, source: 'hwinfo-vsb', timestamp, raw, tmem, power });
  }

  function start(callback = null) {
    if (timer !== null) return false;
    const tick = async () => {
      if (inFlight) return;
      inFlight = true;
      try {
        const snapshot = await sample();
        if (typeof callback === 'function') {
          try {
            const res = callback(snapshot);
            if (res && typeof res.catch === 'function') res.catch(() => {});
          } catch { /* ignore */ }
        }
      } catch (err) {
        if (typeof onError === 'function') {
          try {
            const res = onError(err);
            if (res && typeof res.catch === 'function') res.catch(() => {});
          } catch { /* ignore */ }
        }
      } finally {
        inFlight = false;
      }
    };
    timer = setInterval(tick, intervalMs);
    if (typeof timer.unref === 'function') timer.unref();
    return true;
  }

  function stop() {
    if (timer === null) return false;
    clearInterval(timer);
    timer = null;
    return true;
  }

  return {
    sample,
    start,
    stop,
    isRunning: () => timer !== null,
    getLastSample: () => lastSample,
  };
}
