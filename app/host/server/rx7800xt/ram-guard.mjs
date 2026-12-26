/**
 * RX 7800 XT Host RAM admission guard & deterministic 5-step eviction planner (Zone A).
 *
 * 1-rule admission: RAM_used_now + C_req <= 24.50 GiB (hard refusal >= 25.00 GiB, strict cap 25.50 GiB).
 * Soft hysteresis band: 22.50 GiB (recover) / 24.00 GiB (warn) / 24.50 GiB (ceiling).
 * Strict VRAM cap: 14.50 GiB (14,848 MiB) on RX 7800 XT (1.50 GiB WDDM/desktop reserve).
 * Optional secondary GPU cap: 11.00 GiB (11,264 MiB) for NVIDIA RTX 3060 (12 GiB CUDA sm_86).
 */
import fs from 'node:fs';
import os from 'node:os';

const GIB = 1024 ** 3;

const _envVramCapMib = Number(process.env.STRATA_VRAM_CAP_MIB);
const _defaultVramCapMib =
  process.platform === 'linux' && Number.isFinite(_envVramCapMib) && _envVramCapMib >= 4096
    ? Math.floor(_envVramCapMib)
    : (process.platform === 'linux' ? 15872 : 14848);
export const VRAM_CAP_MIB = _defaultVramCapMib;
export const VRAM_CAP_GIB = Math.round((_defaultVramCapMib / 1024) * 100) / 100;
export const SECONDARY_RTX3060_VRAM_CAP_GIB = 11.00;
export const SECONDARY_RTX3060_VRAM_CAP_MIB = 11264;
export const RAM_HARD_CAP_GIB = 25.50;

export const RAM_THRESHOLDS_GIB = Object.freeze({
  SOFT_RECOVER: 22.50,
  SOFT_WARN: 24.00,
  ADMISSION_MAX: 24.50,
  HARD_REFUSE: 25.00,
  STRICT_CAP: RAM_HARD_CAP_GIB,
});

export const MUTEX_MIN_CTX_TOKENS = 512_000;
export const MUTEX_MIN_MULTI_CHAT = 2;
export const REFUSE_940K_CTX_TOKENS = 940_000;
export const BLOCK_GTQ_SUGGESTION = 'Block-GTQ 3.5b';

// Hoisted module-level regexes (avoid per-call compilation on hot RAM/admission paths)
const RE_MEM_TOTAL_KB = /^MemTotal:\s+(\d+)\s+kB$/m;
const RE_MEM_AVAILABLE_KB = /^MemAvailable:\s+(\d+)\s+kB$/m;
const RE_PROFILE_940K_K8V4 = /940k.*k8v4|k8v4.*940k/i;
const RE_KV_K8V4 = /k8v4/i;

const roundGiB = (n) => {
  if (typeof n === 'symbol') return 0;
  const v = Number(n ?? 0);
  if (!Number.isFinite(v)) return 0;
  if (Number.isInteger(v)) return v === 0 ? 0 : v;
  return Number(v.toFixed(2));
};

function finiteNum(value, fallback = 0) {
  if (typeof value === 'boolean' || typeof value === 'symbol') return fallback;
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function parseFiniteNonNegativeGiB(value) {
  if (value === null || value === undefined || value === '' || typeof value === 'boolean' || typeof value === 'symbol') {
    return null;
  }
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return null;
  return roundGiB(n);
}

function parsePositiveCapGiB(value, ceiling) {
  const parsed = parseFiniteNonNegativeGiB(value);
  if (parsed === null || parsed <= 0) return ceiling;
  return Math.min(ceiling, parsed);
}

function compareByLruThenId(a, b) {
  return (
    (finiteNum(a?.lastUsedAt, 0) - finiteNum(b?.lastUsedAt, 0)) ||
    String(a?.id ?? '').localeCompare(String(b?.id ?? ''))
  );
}

function deterministicSortInPlace(items) {
  if (items.length > 1) items.sort(compareByLruThenId);
  return items;
}

export function parseLinuxMeminfoGiB(content) {
  if (typeof content !== 'string' || content.length === 0) return null;
  const totalMatch = RE_MEM_TOTAL_KB.exec(content);
  const availMatch = RE_MEM_AVAILABLE_KB.exec(content);
  if (!totalMatch || !availMatch) return null;
  const totalKb = Number(totalMatch[1]);
  const availKb = Number(availMatch[1]);
  if (!Number.isFinite(totalKb) || totalKb <= 0 || !Number.isFinite(availKb) || availKb < 0) return null;
  const totalGiB = roundGiB((totalKb * 1024) / GIB);
  const freeGiB = roundGiB(Math.min((availKb * 1024) / GIB, totalGiB));
  return { totalGiB, freeGiB, usedGiB: roundGiB(Math.max(0, totalGiB - freeGiB)), source: 'proc_meminfo' };
}

export function sampleHostRamGiB(options = {}) {
  const safeOpts = options && typeof options === 'object' ? options : {};
  const platform = safeOpts.platform ?? process.platform;
  if (platform === 'linux') {
    try {
      const content = typeof safeOpts.readMeminfoFn === 'function'
        ? safeOpts.readMeminfoFn()
        : fs.readFileSync('/proc/meminfo', 'utf8');
      const parsed = parseLinuxMeminfoGiB(content);
      if (parsed) return parsed;
    } catch {
      // Fall back to os.totalmem() / os.freemem()
    }
  }
  const totalGiB = roundGiB(os.totalmem() / GIB);
  const freeGiB = roundGiB(os.freemem() / GIB);
  return { totalGiB, freeGiB, usedGiB: roundGiB(Math.max(0, totalGiB - freeGiB)) };
}

export function evaluateHysteresis(ramUsedGiB, previousState = 'normal', thresholds = RAM_THRESHOLDS_GIB) {
  const used = parseFiniteNonNegativeGiB(ramUsedGiB);
  if (used === null) return 'normal';
  let hardRefuse;
  let softWarn;
  let softRecover;
  if (thresholds === RAM_THRESHOLDS_GIB) {
    hardRefuse = RAM_THRESHOLDS_GIB.HARD_REFUSE;
    softWarn = RAM_THRESHOLDS_GIB.SOFT_WARN;
    softRecover = RAM_THRESHOLDS_GIB.SOFT_RECOVER;
  } else {
    hardRefuse = Math.min(
      parseFiniteNonNegativeGiB(thresholds?.HARD_REFUSE) ?? RAM_THRESHOLDS_GIB.HARD_REFUSE,
      RAM_HARD_CAP_GIB,
    );
    softWarn = Math.min(
      parseFiniteNonNegativeGiB(thresholds?.SOFT_WARN) ?? RAM_THRESHOLDS_GIB.SOFT_WARN,
      hardRefuse,
    );
    softRecover = Math.min(
      parseFiniteNonNegativeGiB(thresholds?.SOFT_RECOVER) ?? RAM_THRESHOLDS_GIB.SOFT_RECOVER,
      softWarn,
    );
  }
  if (used >= hardRefuse) return 'hard_refusal';
  if (used >= softWarn) return 'soft_pressure';
  if ((previousState === 'soft_pressure' || previousState === 'hard_refusal') && used > softRecover) {
    return 'soft_pressure';
  }
  return 'normal';
}

export function is940kK8v4Request(options = {}) {
  const { ctxTokens = 0, kvCacheType = '', profile = '' } = options && typeof options === 'object' ? options : {};
  if (profile && RE_PROFILE_940K_K8V4.test(String(profile))) return true;
  const tokens = typeof ctxTokens === 'boolean' || typeof ctxTokens === 'symbol' ? NaN : Number(ctxTokens);
  return Number.isFinite(tokens) && tokens >= REFUSE_940K_CTX_TOKENS && RE_KV_K8V4.test(String(kvCacheType ?? ''));
}

export function checkMemoryCaps(options = {}) {
  const {
    ramUsedGiB = null,
    vramUsedGib = null,
    vramBudgetGib = VRAM_CAP_GIB,
    ramCapGib = RAM_HARD_CAP_GIB,
    secondaryVramUsedGib = null,
    secondaryVramBudgetGib = SECONDARY_RTX3060_VRAM_CAP_GIB,
  } = options && typeof options === 'object' ? options : {};
  const effectiveVramCap = vramBudgetGib === VRAM_CAP_GIB ? VRAM_CAP_GIB : parsePositiveCapGiB(vramBudgetGib, VRAM_CAP_GIB);
  const effectiveRamCap = ramCapGib === RAM_HARD_CAP_GIB ? RAM_HARD_CAP_GIB : parsePositiveCapGiB(ramCapGib, RAM_HARD_CAP_GIB);
  const vramPresent = vramUsedGib !== null && vramUsedGib !== undefined;
  const ramPresent = ramUsedGiB !== null && ramUsedGiB !== undefined;
  const vramUsed = vramPresent ? parseFiniteNonNegativeGiB(vramUsedGib) : null;
  const ramUsed = ramPresent ? parseFiniteNonNegativeGiB(ramUsedGiB) : null;
  const vramInvalid = vramPresent && vramUsed === null;
  const ramInvalid = ramPresent && ramUsed === null;
  const vramCapExceeded = vramInvalid || (vramUsed !== null && vramUsed > effectiveVramCap);
  const ramCapExceeded = ramInvalid || (ramUsed !== null && ramUsed > effectiveRamCap);

  const secondaryPresent = secondaryVramUsedGib !== null && secondaryVramUsedGib !== undefined;
  if (!secondaryPresent) {
    return {
      ok: !vramCapExceeded && !ramCapExceeded,
      vramCapGib: effectiveVramCap,
      ramCapGib: effectiveRamCap,
      vramCapExceeded,
      ramCapExceeded,
    };
  }

  const effectiveSecondaryCap = secondaryVramBudgetGib === SECONDARY_RTX3060_VRAM_CAP_GIB
    ? SECONDARY_RTX3060_VRAM_CAP_GIB
    : parsePositiveCapGiB(secondaryVramBudgetGib, SECONDARY_RTX3060_VRAM_CAP_GIB);
  const secondaryUsed = parseFiniteNonNegativeGiB(secondaryVramUsedGib);
  const secondaryVramCapExceeded = secondaryUsed === null || secondaryUsed > effectiveSecondaryCap;
  return {
    ok: !vramCapExceeded && !ramCapExceeded && !secondaryVramCapExceeded,
    vramCapGib: effectiveVramCap,
    ramCapGib: effectiveRamCap,
    vramCapExceeded,
    ramCapExceeded,
    secondaryVramCapGib: effectiveSecondaryCap,
    secondaryVramCapExceeded,
  };
}

export function planEvictions(options = {}) {
  const {
    ramUsedGiB,
    reqGiB = 0,
    vramUsedGiB = null,
    vramReqGiB = 0,
    vramBudgetGiB = VRAM_CAP_GIB,
    secondaryVramUsedGiB = null,
    secondaryVramReqGiB = 0,
    secondaryVramBudgetGiB = SECONDARY_RTX3060_VRAM_CAP_GIB,
    secondaryGpuOffload = false,
    workloads = [],
    ctxTokens = 0,
    multiChatCount,
    requestModality = '',
    kvCacheType = '',
    profile = '',
    thresholds = RAM_THRESHOLDS_GIB,
  } = options && typeof options === 'object' ? options : {};
  const usedNow = parseFiniteNonNegativeGiB(ramUsedGiB);
  if (usedNow === null) {
    return {
      admitted: false,
      code: 'invalid_ram_sample',
      step: 5,
      suggestion: null,
      ramUsedNowGiB: null,
      reqGiB: null,
      freedGiB: 0,
      effectiveUsedGiB: null,
      projectedGiB: null,
      evictions: [],
    };
  }

  const cReq = reqGiB === undefined || reqGiB === null ? 0 : parseFiniteNonNegativeGiB(reqGiB);
  if (cReq === null) {
    return {
      admitted: false,
      code: 'invalid_ram_request',
      step: 5,
      suggestion: null,
      ramUsedNowGiB: usedNow,
      reqGiB: null,
      freedGiB: 0,
      effectiveUsedGiB: usedNow,
      projectedGiB: null,
      evictions: [],
    };
  }

  if (vramUsedGiB !== null && vramUsedGiB !== undefined) {
    const vramUsed = parseFiniteNonNegativeGiB(vramUsedGiB);
    const vramReq = vramReqGiB === undefined || vramReqGiB === null ? 0 : parseFiniteNonNegativeGiB(vramReqGiB);
    const effectiveVramCap = vramBudgetGiB === VRAM_CAP_GIB ? VRAM_CAP_GIB : parsePositiveCapGiB(vramBudgetGiB, VRAM_CAP_GIB);
    if (vramUsed === null || vramReq === null || roundGiB(vramUsed + vramReq) > effectiveVramCap) {
      return {
        admitted: false,
        code: 'vram_cap_exceeded',
        step: 5,
        suggestion: BLOCK_GTQ_SUGGESTION,
        ramUsedNowGiB: usedNow,
        reqGiB: cReq,
        freedGiB: 0,
        effectiveUsedGiB: usedNow,
        projectedGiB: roundGiB(usedNow + cReq),
        evictions: [],
      };
    }
  }

  if (secondaryVramUsedGiB !== null && secondaryVramUsedGiB !== undefined) {
    const secUsed = parseFiniteNonNegativeGiB(secondaryVramUsedGiB);
    const secReq = secondaryVramReqGiB === undefined || secondaryVramReqGiB === null ? 0 : parseFiniteNonNegativeGiB(secondaryVramReqGiB);
    const effectiveSecCap = secondaryVramBudgetGiB === SECONDARY_RTX3060_VRAM_CAP_GIB
      ? SECONDARY_RTX3060_VRAM_CAP_GIB
      : parsePositiveCapGiB(secondaryVramBudgetGiB, SECONDARY_RTX3060_VRAM_CAP_GIB);
    if (secUsed === null || secReq === null || roundGiB(secUsed + secReq) > effectiveSecCap) {
      return {
        admitted: false,
        code: 'secondary_vram_cap_exceeded',
        step: 5,
        suggestion: null,
        ramUsedNowGiB: usedNow,
        reqGiB: cReq,
        freedGiB: 0,
        effectiveUsedGiB: usedNow,
        projectedGiB: roundGiB(usedNow + cReq),
        evictions: [],
      };
    }
  }

  let effectiveHardRefuse;
  let effectiveAdmissionMax;
  let effectiveSoftRecover;
  if (thresholds === RAM_THRESHOLDS_GIB) {
    effectiveHardRefuse = RAM_THRESHOLDS_GIB.HARD_REFUSE;
    effectiveAdmissionMax = RAM_THRESHOLDS_GIB.ADMISSION_MAX;
    effectiveSoftRecover = RAM_THRESHOLDS_GIB.SOFT_RECOVER;
  } else {
    effectiveHardRefuse = Math.min(
      parseFiniteNonNegativeGiB(thresholds?.HARD_REFUSE) ?? RAM_THRESHOLDS_GIB.HARD_REFUSE,
      RAM_HARD_CAP_GIB,
    );
    effectiveAdmissionMax = Math.min(
      parseFiniteNonNegativeGiB(thresholds?.ADMISSION_MAX) ?? RAM_THRESHOLDS_GIB.ADMISSION_MAX,
      effectiveHardRefuse,
    );
    effectiveSoftRecover = Math.min(
      parseFiniteNonNegativeGiB(thresholds?.SOFT_RECOVER) ?? RAM_THRESHOLDS_GIB.SOFT_RECOVER,
      effectiveAdmissionMax,
    );
  }

  const modality = requestModality ? String(requestModality).toLowerCase() : '';
  const mutexTargetKind = modality === 'voice' ? 'vision' : (modality === 'vision' ? 'voice' : '');
  const rawCtx = finiteNum(ctxTokens, 0);
  const safeCtxTokens = rawCtx >= 0 ? rawCtx : 0;
  const hardRefusal = usedNow >= effectiveHardRefuse;
  const initialProjected = roundGiB(usedNow + cReq);
  const needsRamEviction = hardRefusal || initialProjected > effectiveAdmissionMax;

  // Fast path: admitted with zero evictions when under admission ceiling and no mutex modality applies
  if (!needsRamEviction && !mutexTargetKind) {
    return {
      admitted: true,
      code: 'admitted',
      step: 0,
      suggestion: null,
      ramUsedNowGiB: usedNow,
      reqGiB: cReq,
      freedGiB: 0,
      effectiveUsedGiB: usedNow,
      projectedGiB: initialProjected,
      evictions: [],
    };
  }

  const items = Array.isArray(workloads) ? workloads : [];
  const parsedMultiChat = parseFiniteNonNegativeGiB(multiChatCount);
  const needMultiChatCount = parsedMultiChat === null && Boolean(mutexTargetKind) && safeCtxTokens < MUTEX_MIN_CTX_TOKENS;

  // Single-pass workload partitioning (replaces 5-6 separate .filter() passes + spread copies)
  let countedMultiChat = parsedMultiChat !== null ? Math.floor(parsedMultiChat) : 0;
  const idleVoice = needsRamEviction ? [] : null;
  const inactiveMultiChat = needsRamEviction ? [] : null;
  const prewarmOrRag = needsRamEviction ? [] : null;
  const mutexCandidates = mutexTargetKind ? [] : null;

  for (let i = 0; i < items.length; i++) {
    const w = items[i];
    if (!w || typeof w !== 'object') continue;
    const kind = w.kind;
    if (needMultiChatCount && kind === 'multi_chat') {
      countedMultiChat += 1;
    }
    if (needsRamEviction) {
      if (kind === 'voice' && w.idle === true) {
        idleVoice.push(w);
      } else if (kind === 'multi_chat' && w.active !== true) {
        inactiveMultiChat.push(w);
      } else if (kind === 'prewarm' || kind === 'rag') {
        prewarmOrRag.push(w);
      }
    }
    if (mutexCandidates !== null && kind === mutexTargetKind) {
      if (!(secondaryGpuOffload === true && w.device === 'secondary_cuda')) {
        mutexCandidates.push(w);
      }
    }
  }

  const mutexActive = safeCtxTokens >= MUTEX_MIN_CTX_TOKENS || countedMultiChat >= MUTEX_MIN_MULTI_CHAT;
  const evictions = [];
  let evictedKeys = null;
  let freedGiB = 0;

  const effectiveUsed = () => roundGiB(Math.max(0, usedNow - freedGiB));
  const projected = () => roundGiB(effectiveUsed() + cReq);
  const needsMoreRam = () => projected() > effectiveAdmissionMax;
  const evictItem = (item, step, reason) => {
    if (!item || typeof item !== 'object') return;
    if (evictedKeys === null) evictedKeys = new Set();
    const key = item.id ?? item;
    if (evictedKeys.has(key)) return;
    evictedKeys.add(key);
    const rawRam = typeof item.ramGiB === 'boolean' || typeof item.ramGiB === 'symbol' ? 0 : Number(item.ramGiB);
    const ram = Number.isFinite(rawRam) && rawRam > 0 ? rawRam : 0;
    freedGiB = roundGiB(freedGiB + ram);
    evictions.push({ step, id: item.id ?? null, kind: item.kind, ramGiB: roundGiB(ram), reason });
  };

  if (needsRamEviction) {
    if (idleVoice.length > 0) {
      deterministicSortInPlace(idleVoice);
      for (let i = 0; i < idleVoice.length; i++) {
        if (!hardRefusal && !needsMoreRam()) break;
        evictItem(idleVoice[i], 1, 'Idle Voice session evicted first');
        if (hardRefusal && effectiveUsed() <= effectiveSoftRecover) break;
      }
    }
    if (inactiveMultiChat.length > 0 && (needsMoreRam() || (hardRefusal && effectiveUsed() > effectiveSoftRecover))) {
      deterministicSortInPlace(inactiveMultiChat);
      for (let i = 0; i < inactiveMultiChat.length; i++) {
        if (!hardRefusal && !needsMoreRam()) break;
        evictItem(inactiveMultiChat[i], 2, 'Inactive Multi-Chat evicted in LRU order');
        if (hardRefusal && effectiveUsed() <= effectiveSoftRecover) break;
      }
    }
    if (prewarmOrRag.length > 0 && (needsMoreRam() || (hardRefusal && effectiveUsed() > effectiveSoftRecover))) {
      deterministicSortInPlace(prewarmOrRag);
      for (let i = 0; i < prewarmOrRag.length; i++) {
        if (!hardRefusal && !needsMoreRam()) break;
        evictItem(prewarmOrRag[i], 3, 'Prewarm/RAG cache evicted');
        if (hardRefusal && effectiveUsed() <= effectiveSoftRecover) break;
      }
    }
  }

  if (mutexActive && mutexCandidates !== null && mutexCandidates.length > 0) {
    deterministicSortInPlace(mutexCandidates);
    for (let i = 0; i < mutexCandidates.length; i++) {
      evictItem(mutexCandidates[i], 4, 'Voice <-> Vision mutual exclusion');
    }
  }

  const finalUsedGiB = effectiveUsed();
  const finalProjectedGiB = projected();

  if (hardRefusal) {
    const is940k = is940kK8v4Request({ ctxTokens, kvCacheType, profile });
    return {
      admitted: false,
      code: usedNow > RAM_HARD_CAP_GIB ? 'ram_cap_exceeded' : 'ram_hard_refusal',
      step: 5,
      suggestion: is940k ? BLOCK_GTQ_SUGGESTION : null,
      ramUsedNowGiB: usedNow,
      reqGiB: cReq,
      freedGiB,
      effectiveUsedGiB: finalUsedGiB,
      projectedGiB: finalProjectedGiB,
      evictions,
    };
  }
  if (finalProjectedGiB > effectiveAdmissionMax) {
    const is940k = is940kK8v4Request({ ctxTokens, kvCacheType, profile });
    return {
      admitted: false,
      code: is940k
        ? 'refuse_940k_k8v4'
        : (finalProjectedGiB > RAM_HARD_CAP_GIB ? 'ram_cap_exceeded' : 'ram_admission_refused'),
      step: 5,
      suggestion: (is940k || safeCtxTokens >= REFUSE_940K_CTX_TOKENS) ? BLOCK_GTQ_SUGGESTION : null,
      ramUsedNowGiB: usedNow,
      reqGiB: cReq,
      freedGiB,
      effectiveUsedGiB: finalUsedGiB,
      projectedGiB: finalProjectedGiB,
      evictions,
    };
  }
  return {
    admitted: true,
    code: evictions.length > 0 ? 'admitted_with_eviction' : 'admitted',
    step: evictions.length > 0 ? evictions[evictions.length - 1].step : 0,
    suggestion: null,
    ramUsedNowGiB: usedNow,
    reqGiB: cReq,
    freedGiB,
    effectiveUsedGiB: finalUsedGiB,
    projectedGiB: finalProjectedGiB,
    evictions,
  };
}

export function createRamGuard(options = {}) {
  const { sampleRamFn = sampleHostRamGiB, thresholds = RAM_THRESHOLDS_GIB } = options && typeof options === 'object' ? options : {};
  let state = 'normal';
  return {
    thresholds,
    get state() { return state; },
    reset() { state = 'normal'; },
    status() {
      let raw;
      try {
        raw = sampleRamFn();
      } catch {
        raw = null;
      }
      const parsed = parseFiniteNonNegativeGiB(typeof raw === 'number' ? raw : raw?.usedGiB);
      if (parsed === null) {
        state = 'hard_refusal';
        return { usedGiB: RAM_HARD_CAP_GIB, state, thresholds, invalidSample: true };
      }
      state = evaluateHysteresis(parsed, state, thresholds);
      return { usedGiB: parsed, state, thresholds };
    },
    evaluate(request = {}) {
      const req = request && typeof request === 'object' ? request : {};
      const hasExplicitRam = req.ramUsedGiB !== undefined && req.ramUsedGiB !== null;
      const explicitUsed = hasExplicitRam ? parseFiniteNonNegativeGiB(req.ramUsedGiB) : null;
      if (hasExplicitRam && explicitUsed === null) {
        state = 'hard_refusal';
        const res = planEvictions({ ...req, thresholds });
        res.hysteresisState = state;
        return res;
      }
      const ramUsedGiB = explicitUsed !== null ? explicitUsed : this.status().usedGiB;
      state = evaluateHysteresis(ramUsedGiB, state, thresholds);
      const res = planEvictions({ ...req, ramUsedGiB, thresholds });
      res.hysteresisState = state;
      return res;
    },
  };
}
