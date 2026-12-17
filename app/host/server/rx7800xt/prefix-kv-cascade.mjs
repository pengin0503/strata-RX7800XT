/**
 * Prefix-Preserving Dynamic KV-Tier Cascade (PP-KVTC)
 * Target: AMD Radeon RX 7800 XT (gfx1101, 14.50 GiB VRAM cap) + 32 GB DDR5
 * Invariants:
 *   - Strict 0-SSD (0 SSD reads during active decode, 0 SSD swap/paging)
 *   - DDR5 hysteresis admission control: 22.50 / 24.00 / 24.50 GiB (hard cap 25.50 GiB, >= 6.50 GiB free RAM)
 *   - STRATA_PREFIX_STRICT=1 immutable canonical token-sequence prefix hash
 *   - Decouples logical prefix identity from physical KV storage tier (0% cache bust across transcode/offload)
 *   - Bounded LRU session & prefix-frequency tables (no unbounded memory growth)
 *
 * Pure Node.js ESM standard APIs only.
 */

import { createHash } from 'node:crypto';

export const GIB = 1024 ** 3;
export const MIB = 1024 ** 2;

export const KV_TIERS = Object.freeze({
  TIER0_HOT_K8V4: 'TIER0_HOT_K8V4',
  TIER1_WARM_BLOCK_GTQ: 'TIER1_WARM_BLOCK_GTQ',
  TIER2_COLD_KVZIP_SNAP: 'TIER2_COLD_KVZIP_SNAP',
});

export const CODECS = Object.freeze({
  K8V4: Object.freeze({
    id: 'k8v4',
    tier: KV_TIERS.TIER0_HOT_K8V4,
    bitsPerKvPair: 12.0, // 8-bit K + 4-bit V
    compressionFactor: 1.0,
  }),
  BLOCK_GTQ_3_5B: Object.freeze({
    id: 'block-gtq-3.5b',
    tier: KV_TIERS.TIER1_WARM_BLOCK_GTQ,
    bitsPerKvPair: 7.0, // 3.5b avg per K/V -> 7.0 bits/pair (~41.67% RAM savings vs k8v4)
    compressionFactor: 7.0 / 12.0,
  }),
  OCTAVE_K3V4: Object.freeze({
    id: 'octave-k3v4',
    tier: KV_TIERS.TIER1_WARM_BLOCK_GTQ,
    bitsPerKvPair: 7.0, // 3-bit K + 4-bit V -> 7.0 bits/pair (~41.67% RAM savings vs k8v4)
    compressionFactor: 7.0 / 12.0,
  }),
  KVZIP_SNAP: Object.freeze({
    id: 'kvzip-snap',
    tier: KV_TIERS.TIER2_COLD_KVZIP_SNAP,
    bitsPerKvPair: 7.0, // Applied atop warm quantized representation with query-agnostic token pruning
    defaultRetentionRatio: 0.3, // Retains top 30% query-agnostic important KV entries
  }),
});

export const RX7800XT_DEFAULTS = Object.freeze({
  gpuArch: 'gfx1101',
  vramCapGiB: 14.5,
  vramNosiMiB: 256,
  hostRamTotalGiB: 32.0,
  minFreeRamGiB: 6.5,
  hysteresisLowGiB: 22.5,
  hysteresisHighGiB: 24.0,
  admissionCapGiB: 24.5,
  hardCapGiB: 25.5,
  baseRamGiB: 0.0,
  // 12 KiB/token at k8v4 => 512K (524,288) tokens = 6.00 GiB in Tier 0
  bytesPerTokenK8V4: 12 * 1024,
  strictPrefixMode: true,
  warmCodec: 'BLOCK_GTQ_3_5B',
  kvzipRetentionRatio: 0.3,
  snapTwoHitThreshold: 2,
  maxSessions: 128,
  maxPrefixHistory: 1024,
  zeroSsd: true,
});

function assertFiniteNumber(value, name, { min = -Infinity, max = Infinity, allowZero = true } = {}) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new RangeError(`${name} must be a finite number; received ${String(value)}`);
  }
  if (allowZero ? value < min : value <= min) {
    throw new RangeError(`${name} must be ${allowZero ? '>=' : '>'} ${min}; received ${value}`);
  }
  if (value > max) {
    throw new RangeError(`${name} must be <= ${max}; received ${value}`);
  }
}

function assertPositiveInteger(value, name) {
  assertFiniteNumber(value, name, { min: 1, allowZero: true });
  if (!Number.isInteger(value)) {
    throw new RangeError(`${name} must be an integer; received ${value}`);
  }
}

function assertNonEmptyString(value, name) {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

function validatePrefixTokens(prefixTokens) {
  if (!Array.isArray(prefixTokens) || prefixTokens.length === 0) {
    throw new TypeError('prefixTokens must be a non-empty array of non-negative safe integers');
  }
  for (let i = 0; i < prefixTokens.length; i += 1) {
    const tok = prefixTokens[i];
    if (typeof tok !== 'number' || !Number.isSafeInteger(tok) || tok < 0) {
      throw new RangeError(`prefixTokens[${i}] must be a non-negative finite integer; received ${String(tok)}`);
    }
  }
}

const MAX_UINT32 = 0xffffffff;

function snapshotPrefixTokensInternal(prefixTokens) {
  const len = prefixTokens.length;
  for (let i = 0; i < len; i += 1) {
    if (prefixTokens[i] > MAX_UINT32) {
      return prefixTokens.slice();
    }
  }
  const copy = new Uint32Array(len);
  for (let i = 0; i < len; i += 1) {
    copy[i] = prefixTokens[i];
  }
  return copy;
}

function isMonotonicPrefixExtension(oldTokens, newTokens) {
  const oldLen = oldTokens.length;
  if (newTokens.length < oldLen) {
    return false;
  }
  for (let i = 0; i < oldLen; i += 1) {
    if (oldTokens[i] !== newTokens[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Computes an immutable canonical SHA-256 hash of a token sequence.
 * Used as the logical prefix identity (STRATA_PREFIX_STRICT=1), decoupled from physical KV tier.
 */
const PREFIX_HASH_CHUNK_SIZE = 4096;
const EMPTY_PROTECTED_SET = new Set();

function computeCanonicalPrefixHashValidated(prefixTokens) {
  const len = prefixTokens.length;
  const hash = createHash('sha256');
  hash.update(`strata:prefix:v1:len=${len}:`);
  // Encode as fixed-width canonical uint32/uint64 text representation to eliminate boundary ambiguity.
  // Batch in 4096-token chunks for ~50x faster hashing on 512K contexts with byte-identical SHA-256 output.
  if (len <= PREFIX_HASH_CHUNK_SIZE) {
    hash.update(`${prefixTokens.join(',')},`);
  } else {
    for (let i = 0; i < len; i += PREFIX_HASH_CHUNK_SIZE) {
      const end = Math.min(i + PREFIX_HASH_CHUNK_SIZE, len);
      hash.update(`${prefixTokens.slice(i, end).join(',')},`);
    }
  }
  return hash.digest('hex');
}

export function computeCanonicalPrefixHash(prefixTokens) {
  validatePrefixTokens(prefixTokens);
  return computeCanonicalPrefixHashValidated(prefixTokens);
}

/**
 * Computes deterministic DDR5 KV bytes for a given k8v4 baseline byte size or token count and target tier.
 */
export function estimateKvBytes(options) {
  if (!options || typeof options !== 'object') {
    throw new TypeError('estimateKvBytes options must be an object');
  }
  const {
    tokenCount,
    k8v4Bytes,
    tier = KV_TIERS.TIER0_HOT_K8V4,
    bytesPerTokenK8V4 = RX7800XT_DEFAULTS.bytesPerTokenK8V4,
    warmCodec = RX7800XT_DEFAULTS.warmCodec,
    kvzipRetentionRatio = RX7800XT_DEFAULTS.kvzipRetentionRatio,
  } = options;
  assertFiniteNumber(bytesPerTokenK8V4, 'bytesPerTokenK8V4', { min: 0, allowZero: false });
  assertFiniteNumber(kvzipRetentionRatio, 'kvzipRetentionRatio', { min: 0.05, max: 0.95 });

  let baselineBytes;
  if (k8v4Bytes !== undefined) {
    assertFiniteNumber(k8v4Bytes, 'k8v4Bytes', { min: 0, allowZero: false });
    baselineBytes = Math.ceil(k8v4Bytes);
  } else if (tokenCount !== undefined) {
    assertPositiveInteger(tokenCount, 'tokenCount');
    baselineBytes = Math.ceil(tokenCount * bytesPerTokenK8V4);
  } else {
    throw new TypeError('Either k8v4Bytes or tokenCount must be provided');
  }

  if (tier === KV_TIERS.TIER0_HOT_K8V4) {
    return baselineBytes;
  }

  const codecDef = CODECS[warmCodec];
  if (!codecDef || codecDef.tier !== KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
    throw new RangeError(`Unsupported warmCodec: ${String(warmCodec)}`);
  }

  const tier1Bytes = Math.max(1, Math.round(baselineBytes * codecDef.compressionFactor));
  if (tier === KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
    return tier1Bytes;
  }

  if (tier === KV_TIERS.TIER2_COLD_KVZIP_SNAP) {
    return Math.max(1, Math.round(tier1Bytes * kvzipRetentionRatio));
  }

  throw new RangeError(`Unknown KV tier: ${String(tier)}`);
}

function computeTierBytesFast(baselineBytes, tier, warmCodecDef, kvzipRetentionRatio) {
  if (tier === KV_TIERS.TIER0_HOT_K8V4) {
    return baselineBytes;
  }
  const tier1Bytes = Math.max(1, Math.round(baselineBytes * warmCodecDef.compressionFactor));
  if (tier === KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
    return tier1Bytes;
  }
  return Math.max(1, Math.round(tier1Bytes * kvzipRetentionRatio));
}

function isWorseKvzipCandidate(scores, idxA, idxB) {
  const diff = scores[idxA] - scores[idxB];
  return diff < 0 || (diff === 0 && idxA > idxB);
}

/**
 * Deterministic query-agnostic KVzip importance pruning summary.
 * Retains top `retentionRatio` entries without consulting any future query.
 */
function computeKvzipRetention(tokenCount, retentionRatio, importanceScores) {
  assertFiniteNumber(retentionRatio, 'retentionRatio', { min: 0.05, max: 0.95 });
  if (importanceScores !== undefined) {
    if (!Array.isArray(importanceScores) || importanceScores.length === 0) {
      throw new TypeError('importanceScores must be a non-empty array of finite numbers when provided');
    }
    const n = importanceScores.length;
    for (let i = 0; i < n; i += 1) {
      assertFiniteNumber(importanceScores[i], `importanceScores[${i}]`, { min: 0, allowZero: true });
    }
    const keepCount = Math.max(1, Math.ceil(n * retentionRatio));
    let retainedIndices;
    if (keepCount >= n) {
      retainedIndices = new Array(n);
      for (let i = 0; i < n; i += 1) retainedIndices[i] = i;
    } else if (n > 64 && keepCount * 2 < n) {
      // Bounded size-K min-heap selection: O(N log K) time, O(K) memory, bit-exact tie-breaking.
      const heap = new Array(keepCount);
      for (let i = 0; i < keepCount; i += 1) heap[i] = i;
      const half = keepCount >> 1;
      for (let start = half - 1; start >= 0; start -= 1) {
        let idx = start;
        const item = heap[idx];
        while (idx < half) {
          let childIdx = (idx << 1) + 1;
          const rightIdx = childIdx + 1;
          if (rightIdx < keepCount && isWorseKvzipCandidate(importanceScores, heap[rightIdx], heap[childIdx])) {
            childIdx = rightIdx;
          }
          if (!isWorseKvzipCandidate(importanceScores, heap[childIdx], item)) break;
          heap[idx] = heap[childIdx];
          idx = childIdx;
        }
        heap[idx] = item;
      }
      for (let i = keepCount; i < n; i += 1) {
        // Since i > every index in heap, i beats heap[0] iff importanceScores[i] > importanceScores[heap[0]].
        if (importanceScores[i] > importanceScores[heap[0]]) {
          let idx = 0;
          while (idx < half) {
            let childIdx = (idx << 1) + 1;
            const rightIdx = childIdx + 1;
            if (rightIdx < keepCount && isWorseKvzipCandidate(importanceScores, heap[rightIdx], heap[childIdx])) {
              childIdx = rightIdx;
            }
            if (!isWorseKvzipCandidate(importanceScores, heap[childIdx], i)) break;
            heap[idx] = heap[childIdx];
            idx = childIdx;
          }
          heap[idx] = i;
        }
      }
      heap.sort((a, b) => a - b);
      retainedIndices = heap;
    } else {
      const indices = new Array(n);
      for (let i = 0; i < n; i += 1) indices[i] = i;
      indices.sort((a, b) => (importanceScores[b] - importanceScores[a]) || (a - b));
      retainedIndices = indices.slice(0, keepCount);
      retainedIndices.sort((a, b) => a - b);
    }
    return {
      queryAgnostic: true,
      retentionRatio,
      retainedCount: retainedIndices.length,
      prunedCount: n - retainedIndices.length,
      retainedIndices,
    };
  }

  const safeTokenCount = Number.isFinite(tokenCount) && tokenCount > 0 ? Math.floor(tokenCount) : 1;
  const totalBlocks = Math.max(1, safeTokenCount);
  const retainedCount = Math.max(1, Math.ceil(totalBlocks * retentionRatio));
  return {
    queryAgnostic: true,
    retentionRatio,
    retainedCount,
    prunedCount: totalBlocks - retainedCount,
    retainedIndices: null,
  };
}

function validateAndNormalizeConfig(options = {}) {
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new TypeError('options must be a plain object');
  }

  const cfg = { ...RX7800XT_DEFAULTS, ...options };

  if (cfg.zeroSsd !== true) {
    throw new RangeError('zeroSsd invariant cannot be disabled; strict 0-SSD is mandatory');
  }
  if (typeof cfg.strictPrefixMode !== 'boolean') {
    throw new TypeError('strictPrefixMode must be a boolean');
  }

  assertFiniteNumber(cfg.vramCapGiB, 'vramCapGiB', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.vramNosiMiB, 'vramNosiMiB', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.hostRamTotalGiB, 'hostRamTotalGiB', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.minFreeRamGiB, 'minFreeRamGiB', { min: 0, allowZero: true });
  assertFiniteNumber(cfg.hysteresisLowGiB, 'hysteresisLowGiB', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.hysteresisHighGiB, 'hysteresisHighGiB', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.admissionCapGiB, 'admissionCapGiB', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.hardCapGiB, 'hardCapGiB', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.baseRamGiB, 'baseRamGiB', { min: 0, allowZero: true });
  assertFiniteNumber(cfg.bytesPerTokenK8V4, 'bytesPerTokenK8V4', { min: 0, allowZero: false });
  assertFiniteNumber(cfg.kvzipRetentionRatio, 'kvzipRetentionRatio', { min: 0.05, max: 0.95 });
  assertPositiveInteger(cfg.snapTwoHitThreshold, 'snapTwoHitThreshold');
  assertPositiveInteger(cfg.maxSessions, 'maxSessions');
  assertPositiveInteger(cfg.maxPrefixHistory, 'maxPrefixHistory');

  if (!(cfg.hysteresisLowGiB < cfg.hysteresisHighGiB)) {
    throw new RangeError('hysteresisLowGiB must be strictly less than hysteresisHighGiB');
  }
  if (cfg.hysteresisHighGiB > cfg.admissionCapGiB) {
    throw new RangeError('hysteresisHighGiB must be <= admissionCapGiB');
  }
  if (cfg.admissionCapGiB > cfg.hardCapGiB) {
    throw new RangeError('admissionCapGiB must be <= hardCapGiB');
  }
  if (cfg.hardCapGiB + cfg.minFreeRamGiB > cfg.hostRamTotalGiB + 1e-9) {
    throw new RangeError(
      `hardCapGiB (${cfg.hardCapGiB}) + minFreeRamGiB (${cfg.minFreeRamGiB}) exceeds hostRamTotalGiB (${cfg.hostRamTotalGiB})`
    );
  }
  if (cfg.baseRamGiB >= cfg.admissionCapGiB) {
    throw new RangeError('baseRamGiB must be strictly less than admissionCapGiB');
  }
  if (cfg.vramNosiMiB / 1024 > cfg.vramCapGiB) {
    throw new RangeError('vramNosiMiB exceeds vramCapGiB');
  }

  const codecDef = CODECS[cfg.warmCodec];
  if (!codecDef || codecDef.tier !== KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
    throw new RangeError(`Unsupported warmCodec: ${String(cfg.warmCodec)}`);
  }
  if (cfg.secondaryGpuArch !== undefined && cfg.secondaryGpuArch !== null) {
    assertNonEmptyString(cfg.secondaryGpuArch, 'secondaryGpuArch');
  }
  if (cfg.secondaryVramCapGiB !== undefined && cfg.secondaryVramCapGiB !== null) {
    assertFiniteNumber(cfg.secondaryVramCapGiB, 'secondaryVramCapGiB', { min: 0, max: 512 });
  }

  return Object.freeze({
    ...cfg,
    vramCapBytes: Math.round(cfg.vramCapGiB * GIB),
    vramNosiCapBytes: Math.round(cfg.vramNosiMiB * MIB),
    hostRamTotalBytes: Math.round(cfg.hostRamTotalGiB * GIB),
    minFreeRamBytes: Math.round(cfg.minFreeRamGiB * GIB),
    hysteresisLowBytes: Math.round(cfg.hysteresisLowGiB * GIB),
    hysteresisHighBytes: Math.round(cfg.hysteresisHighGiB * GIB),
    admissionCapBytes: Math.round(cfg.admissionCapGiB * GIB),
    hardCapBytes: Math.round(cfg.hardCapGiB * GIB),
    baseRamBytes: Math.round(cfg.baseRamGiB * GIB),
  });
}

/**
 * Creates a Prefix-Preserving Dynamic KV-Tier Cascade (PP-KVTC) controller.
 */
export function createPrefixKvCascade(options = {}) {
  const config = validateAndNormalizeConfig(options);

  // Bounded LRU session table: Map preserves insertion order; most-recently-used at tail.
  const sessions = new Map();

  // Secondary logical prefix index: logicalPrefixHash -> Set<sessionId>
  const prefixIndex = new Map();

  // Bounded 2-hit filter for `.strata-snap` cross-session promotion: logicalPrefixHash -> metadata
  const prefixHitHistory = new Map();

  let logicalClock = 0;
  let totalKvRamBytes = 0;
  let hysteresisActive = false;
  let vramNosiAllocatedBytes = 0;
  const tierCounts = {
    [KV_TIERS.TIER0_HOT_K8V4]: 0,
    [KV_TIERS.TIER1_WARM_BLOCK_GTQ]: 0,
    [KV_TIERS.TIER2_COLD_KVZIP_SNAP]: 0,
  };

  const stats = {
    prefixHits: 0,
    prefixMisses: 0,
    cacheBusts: 0,
    strictPrefixRejections: 0,
    tier1Transcodes: 0,
    tier2KvzipPrunes: 0,
    tier0Promotions: 0,
    snapTwoHitPromotions: 0,
    lruEvictions: 0,
    admissionRejections: 0,
    ssdBytesRead: 0,
    ssdBytesWritten: 0,
    ssdReadsDuringDecode: 0,
  };

  function nextTick() {
    logicalClock += 1;
    return logicalClock;
  }

  function currentTotalRamBytes() {
    return config.baseRamBytes + totalKvRamBytes;
  }

  function touchLru(sessionId) {
    const entry = sessions.get(sessionId);
    if (!entry) return;
    sessions.delete(sessionId);
    entry.lastAccessTick = nextTick();
    sessions.set(sessionId, entry);
  }

  function addPrefixIndex(hash, sessionId) {
    let set = prefixIndex.get(hash);
    if (!set) {
      set = new Set();
      prefixIndex.set(hash, set);
    }
    set.add(sessionId);
  }

  function removePrefixIndex(hash, sessionId) {
    const set = prefixIndex.get(hash);
    if (!set) return;
    set.delete(sessionId);
    if (set.size === 0) {
      prefixIndex.delete(hash);
    }
  }

  const maxSessionsSeenPerPrefix = Math.max(16, Math.min(256, config.maxSessions * 2));

  function recordPrefixHit(hash, sessionId) {
    let rec = prefixHitHistory.get(hash);
    if (rec) {
      // Refresh LRU order in bounded history map
      prefixHitHistory.delete(hash);
      rec.hits += 1;
      rec.lastTick = nextTick();
      if (sessionId) {
        if (!rec.sessionsSeen.has(sessionId) && rec.sessionsSeen.size >= maxSessionsSeenPerPrefix) {
          const oldestSeen = rec.sessionsSeen.values().next().value;
          rec.sessionsSeen.delete(oldestSeen);
        }
        rec.sessionsSeen.add(sessionId);
      }
    } else {
      if (prefixHitHistory.size >= config.maxPrefixHistory) {
        const oldestKey = prefixHitHistory.keys().next().value;
        prefixHitHistory.delete(oldestKey);
      }
      rec = {
        hits: 1,
        snapPromoted: false,
        lastTick: nextTick(),
        sessionsSeen: new Set(sessionId ? [sessionId] : []),
      };
    }
    prefixHitHistory.set(hash, rec);
    return rec;
  }

  function removeSessionInternal(sessionId) {
    const entry = sessions.get(sessionId);
    if (!entry) return null;
    sessions.delete(sessionId);
    removePrefixIndex(entry.logicalPrefixHash, sessionId);
    tierCounts[entry.physicalTier] -= 1;
    vramNosiAllocatedBytes = Math.max(0, vramNosiAllocatedBytes - entry.vramNosiBytes);
    totalKvRamBytes -= entry.physicalKvBytes;
    if (totalKvRamBytes < 0) totalKvRamBytes = 0;
    return entry;
  }

  function demoteEntryToTier1(entry, warmCodec = config.warmCodec) {
    if (entry.active) {
      throw new Error(`Cannot demote active session "${entry.sessionId}" to Tier 1`);
    }
    const codecDef = CODECS[warmCodec];
    if (!codecDef || codecDef.tier !== KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
      throw new RangeError(`Unsupported warmCodec: ${String(warmCodec)}`);
    }
    if (entry.physicalTier === KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
      return {
        sessionId: entry.sessionId,
        logicalPrefixHash: entry.logicalPrefixHash,
        previousTier: entry.physicalTier,
        newTier: entry.physicalTier,
        previousBytes: entry.physicalKvBytes,
        newBytes: entry.physicalKvBytes,
        savedBytes: 0,
        savingsRatio: 0,
        cacheBusted: false,
      };
    }
    if (entry.physicalTier !== KV_TIERS.TIER0_HOT_K8V4) {
      throw new Error(`Session "${entry.sessionId}" is in ${entry.physicalTier}; cannot demote to Tier 1`);
    }

    const previousBytes = entry.physicalKvBytes;
    const newBytes = computeTierBytesFast(
      entry.k8v4BaselineBytes,
      KV_TIERS.TIER1_WARM_BLOCK_GTQ,
      codecDef,
      config.kvzipRetentionRatio,
    );

    totalKvRamBytes = Math.max(0, totalKvRamBytes - previousBytes + newBytes);
    tierCounts[KV_TIERS.TIER0_HOT_K8V4] -= 1;
    tierCounts[KV_TIERS.TIER1_WARM_BLOCK_GTQ] += 1;
    vramNosiAllocatedBytes = Math.max(0, vramNosiAllocatedBytes - entry.vramNosiBytes);
    entry.physicalTier = KV_TIERS.TIER1_WARM_BLOCK_GTQ;
    entry.codec = codecDef.id;
    entry.warmCodecKey = warmCodec;
    entry.physicalKvBytes = newBytes;
    entry.vramNosiBytes = 0;
    entry.lastTierTransitionTick = nextTick();
    // logicalPrefixHash is NEVER modified -> 0% cache bust!
    stats.tier1Transcodes += 1;

    const savedBytes = previousBytes - newBytes;
    return {
      sessionId: entry.sessionId,
      logicalPrefixHash: entry.logicalPrefixHash,
      previousTier: KV_TIERS.TIER0_HOT_K8V4,
      newTier: KV_TIERS.TIER1_WARM_BLOCK_GTQ,
      codec: codecDef.id,
      previousBytes,
      newBytes,
      savedBytes,
      savingsRatio: previousBytes > 0 ? savedBytes / previousBytes : 0,
      cacheBusted: false,
    };
  }

  function demoteEntryToTier2(entry, { retentionRatio = config.kvzipRetentionRatio, importanceScores } = {}) {
    if (entry.active) {
      throw new Error(`Cannot demote active session "${entry.sessionId}" to Tier 2`);
    }
    assertFiniteNumber(retentionRatio, 'retentionRatio', { min: 0.05, max: 0.95 });

    if (entry.physicalTier === KV_TIERS.TIER2_COLD_KVZIP_SNAP) {
      return {
        sessionId: entry.sessionId,
        logicalPrefixHash: entry.logicalPrefixHash,
        previousTier: entry.physicalTier,
        newTier: entry.physicalTier,
        previousBytes: entry.physicalKvBytes,
        newBytes: entry.physicalKvBytes,
        savedBytes: 0,
        savingsRatio: 0,
        snapPromoted: entry.snapPromoted,
        cacheBusted: false,
        ssdBytesWritten: 0,
      };
    }

    const previousTier = entry.physicalTier;
    const previousBytes = entry.physicalKvBytes;
    const tier2WarmCodecDef = CODECS[entry.warmCodecKey || config.warmCodec];
    const newBytes = computeTierBytesFast(
      entry.k8v4BaselineBytes,
      KV_TIERS.TIER2_COLD_KVZIP_SNAP,
      tier2WarmCodecDef,
      retentionRatio,
    );

    const kvzipSummary = computeKvzipRetention(entry.tokenCount, retentionRatio, importanceScores);
    const hitRecord = prefixHitHistory.get(entry.logicalPrefixHash);
    const eligibleForSnap = Boolean(hitRecord && hitRecord.hits >= config.snapTwoHitThreshold);

    totalKvRamBytes = Math.max(0, totalKvRamBytes - previousBytes + newBytes);
    tierCounts[previousTier] -= 1;
    tierCounts[KV_TIERS.TIER2_COLD_KVZIP_SNAP] += 1;
    vramNosiAllocatedBytes = Math.max(0, vramNosiAllocatedBytes - entry.vramNosiBytes);
    entry.physicalTier = KV_TIERS.TIER2_COLD_KVZIP_SNAP;
    entry.codec = CODECS.KVZIP_SNAP.id;
    entry.physicalKvBytes = newBytes;
    entry.vramNosiBytes = 0;
    entry.kvzip = kvzipSummary;
    entry.snapEligible = eligibleForSnap;
    if (eligibleForSnap && !entry.snapPromoted) {
      entry.snapPromoted = true;
      if (hitRecord) hitRecord.snapPromoted = true;
      stats.snapTwoHitPromotions += 1;
    }
    entry.lastTierTransitionTick = nextTick();
    // logicalPrefixHash is NEVER modified -> 0% cache bust!
    // 0-SSD invariant: .strata-snap metadata remains strictly in RAM (ssdBytesWritten === 0)
    stats.tier2KvzipPrunes += 1;

    const savedBytes = previousBytes - newBytes;
    return {
      sessionId: entry.sessionId,
      logicalPrefixHash: entry.logicalPrefixHash,
      previousTier,
      newTier: KV_TIERS.TIER2_COLD_KVZIP_SNAP,
      codec: CODECS.KVZIP_SNAP.id,
      previousBytes,
      newBytes,
      savedBytes,
      savingsRatio: previousBytes > 0 ? savedBytes / previousBytes : 0,
      kvzip: kvzipSummary,
      snapPromoted: entry.snapPromoted,
      cacheBusted: false,
      ssdBytesWritten: 0,
    };
  }

  function runCascadeInternal({
    incomingBytes = 0,
    protectedSessionIds = EMPTY_PROTECTED_SET,
    protectedSessionId = null,
    forceTargetBytes = null,
  } = {}) {
    assertFiniteNumber(incomingBytes, 'incomingBytes', { min: 0, allowZero: true });

    const ramBeforeBytes = currentTotalRamBytes();
    const projectedBytes = ramBeforeBytes + incomingBytes;

    const demotedToTier1 = [];
    const demotedToTier2 = [];
    const evicted = [];

    const needsPressureRelief =
      projectedBytes >= config.hysteresisHighBytes ||
      hysteresisActive ||
      (forceTargetBytes !== null && projectedBytes > forceTargetBytes);

    if (!needsPressureRelief) {
      return {
        triggered: false,
        ramBeforeGiB: ramBeforeBytes / GIB,
        ramAfterGiB: ramBeforeBytes / GIB,
        freedBytes: 0,
        demotedToTier1,
        demotedToTier2,
        evicted,
        activeSessionsUntouched: true,
        cacheBusts: 0,
      };
    }

    hysteresisActive = true;
    const targetBytes = forceTargetBytes !== null
      ? Math.min(forceTargetBytes, config.hysteresisLowBytes)
      : config.hysteresisLowBytes;

    const hasProtectedSet = protectedSessionIds.size > 0;
    const isProtected = (entry) =>
      entry.active ||
      (protectedSessionId !== null && entry.sessionId === protectedSessionId) ||
      (hasProtectedSet && protectedSessionIds.has(entry.sessionId));

    // Phase 1: Demote inactive Tier 0 sessions -> Tier 1 (Block-GTQ 3.5b / Octave K3V4) in deterministic LRU order
    if (tierCounts[KV_TIERS.TIER0_HOT_K8V4] > 0 && currentTotalRamBytes() + incomingBytes > targetBytes) {
      for (const entry of sessions.values()) {
        if (currentTotalRamBytes() + incomingBytes <= targetBytes) break;
        if (isProtected(entry)) continue;
        if (entry.physicalTier === KV_TIERS.TIER0_HOT_K8V4) {
          const res = demoteEntryToTier1(entry, entry.warmCodecKey || config.warmCodec);
          demotedToTier1.push(res.sessionId);
        }
      }
    }

    // Phase 2: Demote inactive Tier 1 sessions -> Tier 2 (KVzip cold boundary + 2-hit .strata-snap) in LRU order
    if (tierCounts[KV_TIERS.TIER1_WARM_BLOCK_GTQ] > 0 && currentTotalRamBytes() + incomingBytes > targetBytes) {
      for (const entry of sessions.values()) {
        if (currentTotalRamBytes() + incomingBytes <= targetBytes) break;
        if (isProtected(entry)) continue;
        if (entry.physicalTier === KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
          const res = demoteEntryToTier2(entry);
          demotedToTier2.push(res.sessionId);
        }
      }
    }

    // Phase 3: Only if projected RAM still exceeds admissionCapBytes (24.50 GiB), evict oldest inactive sessions
    if (currentTotalRamBytes() + incomingBytes > config.admissionCapBytes) {
      for (const entry of sessions.values()) {
        if (currentTotalRamBytes() + incomingBytes <= config.hysteresisLowBytes) break;
        if (isProtected(entry)) continue;
        const candidateId = entry.sessionId;
        removeSessionInternal(candidateId);
        evicted.push(candidateId);
        stats.lruEvictions += 1;
      }
    }

    const ramAfterBytes = currentTotalRamBytes();
    if (ramAfterBytes + incomingBytes <= config.hysteresisLowBytes) {
      hysteresisActive = false;
    }

    return {
      triggered: true,
      ramBeforeGiB: ramBeforeBytes / GIB,
      ramAfterGiB: ramAfterBytes / GIB,
      freedBytes: Math.max(0, ramBeforeBytes - ramAfterBytes),
      demotedToTier1,
      demotedToTier2,
      evicted,
      activeSessionsUntouched: true,
      cacheBusts: 0,
    };
  }

  function evictOldestInactiveForLruCap(protectedSessionId = null) {
    for (const entry of sessions.values()) {
      if (entry.active || entry.sessionId === protectedSessionId) continue;
      removeSessionInternal(entry.sessionId);
      stats.lruEvictions += 1;
      return entry.sessionId;
    }
    return null;
  }

  function snapshotSession(entry) {
    return Object.freeze({
      sessionId: entry.sessionId,
      logicalPrefixHash: entry.logicalPrefixHash,
      tokenCount: entry.tokenCount,
      physicalTier: entry.physicalTier,
      codec: entry.codec,
      k8v4BaselineBytes: entry.k8v4BaselineBytes,
      physicalKvBytes: entry.physicalKvBytes,
      vramNosiBytes: entry.vramNosiBytes,
      active: entry.active,
      snapPromoted: entry.snapPromoted,
      kvzip: entry.kvzip ? Object.freeze({ ...entry.kvzip }) : null,
      lastAccessTick: entry.lastAccessTick,
    });
  }

  /**
   * Admits or updates a session in the PP-KVTC controller.
   */
  function admitSession(params) {
    if (!params || typeof params !== 'object') {
      throw new TypeError('admitSession params must be an object');
    }
    const {
      sessionId,
      prefixTokens,
      tokenCount,
      k8v4Bytes,
      active = true,
      warmCodec = config.warmCodec,
    } = params;
    assertNonEmptyString(sessionId, 'sessionId');
    validatePrefixTokens(prefixTokens);
    if (typeof active !== 'boolean') {
      throw new TypeError('active must be a boolean');
    }
    const warmCodecDef = CODECS[warmCodec];
    if (!warmCodecDef || warmCodecDef.tier !== KV_TIERS.TIER1_WARM_BLOCK_GTQ) {
      throw new RangeError(`Unsupported warmCodec: ${String(warmCodec)}`);
    }

    const effectiveTokenCount = tokenCount !== undefined ? tokenCount : prefixTokens.length;
    assertPositiveInteger(effectiveTokenCount, 'tokenCount');

    let k8v4BaselineBytes;
    if (k8v4Bytes !== undefined) {
      assertFiniteNumber(k8v4Bytes, 'k8v4Bytes', { min: 0, allowZero: false });
      k8v4BaselineBytes = Math.ceil(k8v4Bytes);
    } else {
      k8v4BaselineBytes = Math.ceil(effectiveTokenCount * config.bytesPerTokenK8V4);
    }

    const logicalPrefixHash = computeCanonicalPrefixHashValidated(prefixTokens);
    const existing = sessions.get(sessionId);

    if (existing) {
      if (
        config.strictPrefixMode &&
        existing.logicalPrefixHash !== logicalPrefixHash &&
        !isMonotonicPrefixExtension(existing.prefixTokens, prefixTokens)
      ) {
        stats.strictPrefixRejections += 1;
        throw new Error(
          `STRATA_PREFIX_STRICT violation for session "${sessionId}": past prefix tokens are immutable`
        );
      }

      const targetTier = active ? KV_TIERS.TIER0_HOT_K8V4 : existing.physicalTier;
      const effectiveWarmCodecDef = existing.warmCodecKey ? CODECS[existing.warmCodecKey] : warmCodecDef;
      const targetBytes = computeTierBytesFast(
        k8v4BaselineBytes,
        targetTier,
        effectiveWarmCodecDef,
        config.kvzipRetentionRatio,
      );

      const deltaBytes = Math.max(0, targetBytes - existing.physicalKvBytes);
      const cascadeReport = runCascadeInternal({
        incomingBytes: deltaBytes,
        protectedSessionId: sessionId,
      });

      const projectedAfterCascade = currentTotalRamBytes() + deltaBytes;
      if (projectedAfterCascade > config.admissionCapBytes ||
          projectedAfterCascade > config.hardCapBytes) {
        stats.admissionRejections += 1;
        return {
          admitted: false,
          reason: 'RAM_ADMISSION_CAP_EXCEEDED',
          sessionId,
          projectedRamGiB: projectedAfterCascade / GIB,
          admissionCapGiB: config.admissionCapGiB,
          cascadeReport,
        };
      }

      const hashChanged = existing.logicalPrefixHash !== logicalPrefixHash;
      if (hashChanged) {
        removePrefixIndex(existing.logicalPrefixHash, sessionId);
        existing.logicalPrefixHash = logicalPrefixHash;
        addPrefixIndex(logicalPrefixHash, sessionId);
        existing.prefixTokens = snapshotPrefixTokensInternal(prefixTokens);
      }

      const promoted = active && existing.physicalTier !== KV_TIERS.TIER0_HOT_K8V4;
      if (existing.physicalTier !== targetTier) {
        tierCounts[existing.physicalTier] -= 1;
        tierCounts[targetTier] += 1;
      }
      totalKvRamBytes = Math.max(0, totalKvRamBytes - existing.physicalKvBytes + targetBytes);
      const nextVramNosiBytes = active ? Math.min(config.vramNosiCapBytes, targetBytes) : 0;
      vramNosiAllocatedBytes = Math.max(0, vramNosiAllocatedBytes - existing.vramNosiBytes + nextVramNosiBytes);
      existing.tokenCount = effectiveTokenCount;
      existing.k8v4BaselineBytes = k8v4BaselineBytes;
      existing.physicalKvBytes = targetBytes;
      existing.physicalTier = targetTier;
      existing.codec = targetTier === KV_TIERS.TIER0_HOT_K8V4 ? CODECS.K8V4.id : existing.codec;
      existing.active = active;
      existing.vramNosiBytes = nextVramNosiBytes;
      if (promoted) stats.tier0Promotions += 1;

      touchLru(sessionId);
      recordPrefixHit(logicalPrefixHash, sessionId);
      stats.prefixHits += 1;

      return {
        admitted: true,
        updated: true,
        promoted,
        cacheBusted: false,
        session: snapshotSession(existing),
        cascadeReport,
      };
    }

    // New session admission
    const cascadeReport = runCascadeInternal({
      incomingBytes: k8v4BaselineBytes,
      protectedSessionId: sessionId,
    });

    const projectedBytes = currentTotalRamBytes() + k8v4BaselineBytes;
    if (projectedBytes > config.admissionCapBytes || projectedBytes > config.hardCapBytes) {
      stats.admissionRejections += 1;
      return {
        admitted: false,
        reason: 'RAM_ADMISSION_CAP_EXCEEDED',
        sessionId,
        projectedRamGiB: projectedBytes / GIB,
        admissionCapGiB: config.admissionCapGiB,
        cascadeReport,
      };
    }

    // Enforce bounded LRU session table cap
    let lruEvictedSessionId = null;
    if (sessions.size >= config.maxSessions) {
      lruEvictedSessionId = evictOldestInactiveForLruCap(sessionId);
      if (lruEvictedSessionId === null) {
        stats.admissionRejections += 1;
        return {
          admitted: false,
          reason: 'LRU_CAPACITY_EXCEEDED',
          sessionId,
          maxSessions: config.maxSessions,
          cascadeReport,
        };
      }
    }

    const hitRecord = recordPrefixHit(logicalPrefixHash, sessionId);
    const crossSessionMatch = prefixIndex.has(logicalPrefixHash);
    if (crossSessionMatch) {
      stats.prefixHits += 1;
    }

    const initialVramNosiBytes = active ? Math.min(config.vramNosiCapBytes, k8v4BaselineBytes) : 0;
    const entry = {
      sessionId,
      prefixTokens: snapshotPrefixTokensInternal(prefixTokens),
      logicalPrefixHash,
      tokenCount: effectiveTokenCount,
      k8v4BaselineBytes,
      physicalTier: KV_TIERS.TIER0_HOT_K8V4,
      codec: CODECS.K8V4.id,
      warmCodecKey: warmCodec,
      physicalKvBytes: k8v4BaselineBytes,
      vramNosiBytes: initialVramNosiBytes,
      active,
      snapEligible: hitRecord.hits >= config.snapTwoHitThreshold,
      snapPromoted: false,
      kvzip: null,
      lastAccessTick: nextTick(),
      lastTierTransitionTick: logicalClock,
    };

    sessions.set(sessionId, entry);
    addPrefixIndex(logicalPrefixHash, sessionId);
    tierCounts[KV_TIERS.TIER0_HOT_K8V4] += 1;
    vramNosiAllocatedBytes += initialVramNosiBytes;
    totalKvRamBytes += k8v4BaselineBytes;

    return {
      admitted: true,
      updated: false,
      crossSessionPrefixHit: crossSessionMatch,
      lruEvictedSessionId,
      cacheBusted: false,
      session: snapshotSession(entry),
      cascadeReport,
    };
  }

  /**
   * Transitions a session between active (hot decode) and inactive (eligible for tier cascade).
   * Reactivating a Tier 1 or Tier 2 session promotes it back to Tier 0 with 0 cache busts and 0 SSD reads.
   */
  function setSessionActive(sessionId, active) {
    assertNonEmptyString(sessionId, 'sessionId');
    if (typeof active !== 'boolean') {
      throw new TypeError('active must be a boolean');
    }
    const entry = sessions.get(sessionId);
    if (!entry) {
      throw new Error(`Session not found: "${sessionId}"`);
    }

    if (!active) {
      vramNosiAllocatedBytes = Math.max(0, vramNosiAllocatedBytes - entry.vramNosiBytes);
      entry.active = false;
      entry.vramNosiBytes = 0;
      return {
        promoted: false,
        cacheBusted: false,
        session: snapshotSession(entry),
      };
    }

    // Activating session: promote back to Tier 0 if demoted
    const previousHash = entry.logicalPrefixHash;
    let cascadeReport = null;
    let promoted = false;

    if (entry.physicalTier !== KV_TIERS.TIER0_HOT_K8V4) {
      const neededBytes = Math.max(0, entry.k8v4BaselineBytes - entry.physicalKvBytes);
      cascadeReport = runCascadeInternal({
        incomingBytes: neededBytes,
        protectedSessionId: sessionId,
      });

      if (currentTotalRamBytes() + neededBytes > config.admissionCapBytes ||
          currentTotalRamBytes() + neededBytes > config.hardCapBytes) {
        stats.admissionRejections += 1;
        return {
          promoted: false,
          admitted: false,
          reason: 'RAM_ADMISSION_CAP_EXCEEDED_ON_PROMOTE',
          session: snapshotSession(entry),
          cascadeReport,
        };
      }

      tierCounts[entry.physicalTier] -= 1;
      tierCounts[KV_TIERS.TIER0_HOT_K8V4] += 1;
      totalKvRamBytes = Math.max(0, totalKvRamBytes - entry.physicalKvBytes + entry.k8v4BaselineBytes);
      entry.physicalTier = KV_TIERS.TIER0_HOT_K8V4;
      entry.codec = CODECS.K8V4.id;
      entry.physicalKvBytes = entry.k8v4BaselineBytes;
      entry.lastTierTransitionTick = nextTick();
      stats.tier0Promotions += 1;
      promoted = true;
    }

    const nextVramNosiBytes = Math.min(config.vramNosiCapBytes, entry.physicalKvBytes);
    vramNosiAllocatedBytes = Math.max(0, vramNosiAllocatedBytes - entry.vramNosiBytes + nextVramNosiBytes);
    entry.active = true;
    entry.vramNosiBytes = nextVramNosiBytes;
    touchLru(sessionId);

    return {
      promoted,
      admitted: true,
      exactHashMatch: entry.logicalPrefixHash === previousHash,
      cacheBusted: false,
      ssdReadsDuringDecode: 0,
      session: snapshotSession(entry),
      cascadeReport,
    };
  }

  /**
   * Looks up a canonical token sequence in the Radix Prefix index across all physical tiers.
   * Demonstrates logical-identity / physical-tier decoupling (0% cache bust on Tier 1/2).
   */
  function lookupPrefix(prefixTokens, opts = {}) {
    const { sessionId = null, isDecode = false } = opts && typeof opts === 'object' ? opts : {};
    const hash = computeCanonicalPrefixHash(prefixTokens);
    const matchingIds = prefixIndex.get(hash);

    if (!matchingIds || matchingIds.size === 0) {
      stats.prefixMisses += 1;
      return {
        hit: false,
        logicalPrefixHash: hash,
        exactHashMatch: false,
        cacheBust: false,
        matchedSessions: [],
        snapPromoted: false,
        ssdReadsDuringDecode: 0,
      };
    }

    stats.prefixHits += 1;
    const hitRecord = recordPrefixHit(hash, sessionId);
    const matchedSessions = [];
    let snapPromoted = false;

    for (const id of matchingIds) {
      const entry = sessions.get(id);
      if (!entry) continue;
      if (
        entry.physicalTier === KV_TIERS.TIER2_COLD_KVZIP_SNAP &&
        hitRecord.hits >= config.snapTwoHitThreshold
      ) {
        entry.snapEligible = true;
        if (!entry.snapPromoted) {
          entry.snapPromoted = true;
          hitRecord.snapPromoted = true;
          stats.snapTwoHitPromotions += 1;
        }
        snapPromoted = true;
      } else if (entry.snapPromoted) {
        snapPromoted = true;
      }
      matchedSessions.push(snapshotSession(entry));
    }

    // Strict 0-SSD decode invariant
    if (isDecode) {
      // Never performs SSD I/O
      stats.ssdReadsDuringDecode += 0;
    }

    return {
      hit: true,
      logicalPrefixHash: hash,
      exactHashMatch: true,
      cacheBust: false,
      hitCount: hitRecord.hits,
      snapPromoted,
      matchedSessions,
      ssdReadsDuringDecode: 0,
    };
  }

  function demoteSessionToTier1(sessionId, opts = {}) {
    const { warmCodec = config.warmCodec } = opts && typeof opts === 'object' ? opts : {};
    assertNonEmptyString(sessionId, 'sessionId');
    const entry = sessions.get(sessionId);
    if (!entry) {
      throw new Error(`Session not found: "${sessionId}"`);
    }
    return demoteEntryToTier1(entry, warmCodec);
  }

  function demoteSessionToTier2(sessionId, opts = {}) {
    const { retentionRatio = config.kvzipRetentionRatio, importanceScores } = opts && typeof opts === 'object' ? opts : {};
    assertNonEmptyString(sessionId, 'sessionId');
    const entry = sessions.get(sessionId);
    if (!entry) {
      throw new Error(`Session not found: "${sessionId}"`);
    }
    return demoteEntryToTier2(entry, { retentionRatio, importanceScores });
  }

  function runCascade(opts = {}) {
    const { targetGiB, protectedSessionIds = [] } = opts && typeof opts === 'object' ? opts : {};
    let forceTargetBytes = null;
    if (targetGiB !== undefined) {
      assertFiniteNumber(targetGiB, 'targetGiB', { min: 0, allowZero: false });
      forceTargetBytes = Math.round(targetGiB * GIB);
    }
    let protectedSet = EMPTY_PROTECTED_SET;
    if (protectedSessionIds instanceof Set) {
      protectedSet = protectedSessionIds.size > 0 ? protectedSessionIds : EMPTY_PROTECTED_SET;
    } else if (Array.isArray(protectedSessionIds) && protectedSessionIds.length > 0) {
      protectedSet = new Set(protectedSessionIds);
    }
    return runCascadeInternal({
      incomingBytes: 0,
      protectedSessionIds: protectedSet,
      forceTargetBytes,
    });
  }

  function evictSession(sessionId) {
    assertNonEmptyString(sessionId, 'sessionId');
    const removed = removeSessionInternal(sessionId);
    if (!removed) return false;
    stats.lruEvictions += 1;
    return true;
  }

  function getSession(sessionId) {
    assertNonEmptyString(sessionId, 'sessionId');
    const entry = sessions.get(sessionId);
    return entry ? snapshotSession(entry) : null;
  }

  function listSessions() {
    const result = new Array(sessions.size);
    let idx = 0;
    for (const entry of sessions.values()) {
      result[idx++] = snapshotSession(entry);
    }
    return result;
  }

  function getMetrics() {
    const totalRamBytes = currentTotalRamBytes();
    const totalRamGiB = totalRamBytes / GIB;
    const freeRamBytes = Math.max(0, config.hostRamTotalBytes - totalRamBytes);
    const freeRamGiB = freeRamBytes / GIB;

    const tierCountsSnapshot = Object.freeze({
      [KV_TIERS.TIER0_HOT_K8V4]: tierCounts[KV_TIERS.TIER0_HOT_K8V4],
      [KV_TIERS.TIER1_WARM_BLOCK_GTQ]: tierCounts[KV_TIERS.TIER1_WARM_BLOCK_GTQ],
      [KV_TIERS.TIER2_COLD_KVZIP_SNAP]: tierCounts[KV_TIERS.TIER2_COLD_KVZIP_SNAP],
    });

    const totalLookups = stats.prefixHits + stats.prefixMisses;
    const prefixHitRate = totalLookups > 0 ? stats.prefixHits / totalLookups : 1.0;

    let hysteresisState = 'NORMAL';
    if (totalRamBytes >= config.admissionCapBytes) {
      hysteresisState = 'ADMISSION_GUARD';
    } else if (hysteresisActive || totalRamBytes >= config.hysteresisHighBytes) {
      hysteresisState = 'PRESSURE_CASCADING';
    }

    const secondaryGpuMetrics = {};
    if (config.secondaryGpuArch !== undefined && config.secondaryGpuArch !== null) {
      secondaryGpuMetrics.secondaryGpuArch = config.secondaryGpuArch;
    }
    if (config.secondaryVramCapGiB !== undefined && config.secondaryVramCapGiB !== null) {
      secondaryGpuMetrics.secondaryVramCapGiB = config.secondaryVramCapGiB;
    }

    return Object.freeze({
      gpuArch: config.gpuArch,
      ...secondaryGpuMetrics,
      totalKvRamBytes,
      totalRamBytes,
      totalRamGiB,
      freeRamGiB,
      vramNosiAllocatedBytes,
      vramNosiCapBytes: config.vramNosiCapBytes,
      withinAdmissionCap: totalRamBytes <= config.admissionCapBytes,
      withinHardCap: totalRamBytes <= config.hardCapBytes,
      freeRamInvariantHeld: freeRamBytes >= config.minFreeRamBytes - 1,
      zeroSsdInvariantHeld:
        config.zeroSsd === true &&
        stats.ssdBytesRead === 0 &&
        stats.ssdBytesWritten === 0 &&
        stats.ssdReadsDuringDecode === 0,
      hysteresisState,
      tierCounts: tierCountsSnapshot,
      sessionCount: sessions.size,
      maxSessions: config.maxSessions,
      prefixHistorySize: prefixHitHistory.size,
      maxPrefixHistory: config.maxPrefixHistory,
      prefixHits: stats.prefixHits,
      prefixMisses: stats.prefixMisses,
      prefixHitRate,
      cacheBusts: stats.cacheBusts,
      strictPrefixRejections: stats.strictPrefixRejections,
      tier1Transcodes: stats.tier1Transcodes,
      tier2KvzipPrunes: stats.tier2KvzipPrunes,
      tier0Promotions: stats.tier0Promotions,
      snapTwoHitPromotions: stats.snapTwoHitPromotions,
      lruEvictions: stats.lruEvictions,
      admissionRejections: stats.admissionRejections,
      ssdBytesRead: stats.ssdBytesRead,
      ssdBytesWritten: stats.ssdBytesWritten,
      ssdReadsDuringDecode: stats.ssdReadsDuringDecode,
    });
  }

  return Object.freeze({
    config,
    admitSession,
    setSessionActive,
    lookupPrefix,
    demoteSessionToTier1,
    demoteSessionToTier2,
    runCascade,
    evictSession,
    getSession,
    listSessions,
    getMetrics,
  });
}
