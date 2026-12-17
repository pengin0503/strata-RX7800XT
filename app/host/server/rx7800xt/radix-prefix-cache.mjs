/**
 * SGLang RadixAttention-inspired CPU-only Prefix Cache & Immutable Prompt Normalizer
 * for AMD Radeon RX 7800 XT (gfx1101) — 0 MiB VRAM, Node.js ESM standard APIs only.
 *
 * Modularized facade re-exporting canonicalization, tool compaction, and session prefix
 * guard primitives from `./radix-prefix-canonical.mjs`.
 */

import fs from 'node:fs';
import path from 'node:path';
import {
  VRAM_USAGE_MIB,
  DEFAULT_CHUNK_SIZE,
  DEFAULT_MAX_CACHED_TOKENS,
  DEFAULT_SNAP_MIN_TOKENS,
  DEFAULT_SNAP_MAX_INDEX_ENTRIES,
  DEFAULT_SNAP_MAX_DISK_BYTES,
  DEFAULT_COMPACTOR_MAX_ENTRIES,
  DEFAULT_MAX_SESSIONS,
  DEFAULT_MAX_VIOLATIONS_PER_SESSION,
  DEFAULT_MAX_PARTIAL_TAILS_PER_NODE,
  parsePositiveInt,
  parseNonNegativeInt,
  sha256Hex,
  normalizeLineEndings,
  resolveEnvFingerprintString,
  canonicalizeValue,
  canonicalJsonStringify,
  canonicalizeTools,
  extractAndDeferVolatileMetadata,
  canonicalizeSystemPrompt,
  deterministicTokenize,
  toRadixUnits,
  compactToolOutputDeterministic,
  WriteOnceToolCompactor,
  SessionPrefixGuard,
} from './radix-prefix-canonical.mjs';

export {
  VRAM_USAGE_MIB,
  DEFAULT_CHUNK_SIZE,
  DEFAULT_MAX_CACHED_TOKENS,
  DEFAULT_SNAP_MIN_TOKENS,
  DEFAULT_SNAP_MAX_INDEX_ENTRIES,
  DEFAULT_SNAP_MAX_DISK_BYTES,
  DEFAULT_COMPACTOR_MAX_ENTRIES,
  DEFAULT_MAX_SESSIONS,
  DEFAULT_MAX_VIOLATIONS_PER_SESSION,
  DEFAULT_MAX_PARTIAL_TAILS_PER_NODE,
  canonicalizeValue,
  canonicalJsonStringify,
  canonicalizeTools,
  extractAndDeferVolatileMetadata,
  canonicalizeSystemPrompt,
  deterministicTokenize,
  toRadixUnits,
  compactToolOutputDeterministic,
  WriteOnceToolCompactor,
  SessionPrefixGuard,
};

/**
 * Node in the CPU RadixTree.
 * Stores compressed edge units (`units: Array<{ key, tokenCount }>`) and optional
 * partial-page tail sequences (for `chunkSize > 1`) plus CPU-only metadata.
 */
export class RadixNode {
  constructor({ id, parent = null, units = [], meta = null, lastAccessTick = 0, lastAccessAt = undefined } = {}) {
    this.id = id;
    this.parent = parent;
    const safeUnits = Array.isArray(units) ? units : [];
    this.units = safeUnits; // Array<{ key: number|string, tokenCount: number }>
    let tokenSum = 0;
    for (let i = 0; i < safeUnits.length; i++) {
      const tc = safeUnits[i]?.tokenCount;
      if (Number.isFinite(tc) && tc > 0) tokenSum += tc;
    }
    this.tokenCount = tokenSum;
    this.children = new Map(); // first unit key -> RadixNode
    this.partialTails = []; // Array<Array<number|string>> for sub-chunk tails (< chunkSize)
    this.partialTailTokens = 0; // max cached tail token accounting on this node
    this.refCount = 0;
    this.pinned = false;
    this.hitCount = 0;
    this.lastAccessTick = lastAccessTick;
    this.lastAccessAt = lastAccessAt !== undefined ? lastAccessAt : Date.now();
    this.meta = meta;
  }

  get isRoot() {
    return this.parent === null;
  }

  get isLeaf() {
    return this.children.size === 0;
  }

  get isEvictableLeaf() {
    return !this.isRoot && this.isLeaf && this.refCount === 0 && !this.pinned;
  }
}

function commonTokenPrefixLength(a, b, bOffset = 0) {
  const bLen = b.length - bOffset;
  if (bLen <= 0) return 0;
  const limit = Math.min(a.length, bLen);
  let i = 0;
  while (i < limit && a[i] === b[bOffset + i]) i++;
  return i;
}

function toUtf8Buffer(piece) {
  if (piece === null || piece === undefined) return null;
  if (Buffer.isBuffer(piece)) return piece;
  if (piece instanceof Uint8Array) return Buffer.from(piece.buffer, piece.byteOffset, piece.byteLength);
  if (typeof piece === 'string') return Buffer.from(piece, 'utf8');
  return null;
}

function defaultIsMediaToken(token) {
  return token === null || token === undefined || token === -1;
}

const FALSEY_ENV_VALUES = new Set(['0', 'false', 'off', 'no']);

function resolveTextReuseDefault() {
  const raw = typeof process !== 'undefined' && process?.env ? process.env.STRATA_SERVER_TEXT_REUSE : undefined;
  if (raw === undefined || raw === null || raw === '') return true;
  const norm = String(raw).trim().toLowerCase();
  return !FALSEY_ENV_VALUES.has(norm);
}

function isEarlierEvictVictim(a, b) {
  return a.lastAccessTick < b.lastAccessTick || (a.lastAccessTick === b.lastAccessTick && a.id < b.id);
}

function heapPushVictim(heap, node) {
  let idx = heap.length;
  heap.push(node);
  while (idx > 0) {
    const parentIdx = (idx - 1) >> 1;
    const parent = heap[parentIdx];
    if (!isEarlierEvictVictim(node, parent)) break;
    heap[idx] = parent;
    idx = parentIdx;
  }
  heap[idx] = node;
}

function heapifyVictims(heap) {
  const len = heap.length;
  for (let start = (len >> 1) - 1; start >= 0; start--) {
    let idx = start;
    const item = heap[idx];
    const half = len >> 1;
    while (idx < half) {
      let childIdx = (idx << 1) + 1;
      const rightIdx = childIdx + 1;
      if (rightIdx < len && isEarlierEvictVictim(heap[rightIdx], heap[childIdx])) {
        childIdx = rightIdx;
      }
      if (!isEarlierEvictVictim(heap[childIdx], item)) break;
      heap[idx] = heap[childIdx];
      idx = childIdx;
    }
    heap[idx] = item;
  }
}

function heapPopVictim(heap) {
  const len = heap.length;
  if (len === 0) return null;
  const top = heap[0];
  const last = heap.pop();
  if (len > 1) {
    let idx = 0;
    const half = (len - 1) >> 1;
    while (idx < half) {
      let childIdx = (idx << 1) + 1;
      const rightIdx = childIdx + 1;
      if (rightIdx < len - 1 && isEarlierEvictVictim(heap[rightIdx], heap[childIdx])) {
        childIdx = rightIdx;
      }
      if (!isEarlierEvictVictim(heap[childIdx], last)) break;
      heap[idx] = heap[childIdx];
      idx = childIdx;
    }
    heap[idx] = last;
  }
  return top;
}

function sumUnitTokens(units) {
  let sum = 0;
  for (let i = 0; i < units.length; i++) {
    sum += units[i].tokenCount;
  }
  return sum;
}

/**
 * Deterministic cached-token splice for re-tokenized re-sent turns
 * (port of stew675/llama-cpp-rdna-boosts PR #512 / commit 6f5a5e76 `server-text-reuse`).
 *
 * When a generated assistant turn is sent back as text and canonically re-tokenized,
 * BPE boundaries or trailing turn-boundary whitespace may split differently even though
 * the UTF-8 bytes are identical (e.g. `["chunk","Z","Near"]` vs `["chunk","ZN","ear"]`).
 * Walking UTF-8 bytes from the exact token-ID common prefix `p`, this function splices
 * the cached tokens up to the last byte offset that lands on an incoming token boundary,
 * preserving exact token-ID prefixes while strictly enforcing:
 *  - Special tokens (`isSpecialToken` / `specialTokens`) must match by exact ID at the same byte offset.
 *  - Media placeholders inside `[0, p)` are preserved; any media token after `p` aborts cleanly.
 *  - Invalid/undecodable tokens never throw and fall back to unspliced incoming tokens.
 */
export function spliceReTokenizedPrefix(cachedTokens, incomingTokens, options = {}) {
  const cached = Array.isArray(cachedTokens) ? cachedTokens : [];
  const incoming = Array.isArray(incomingTokens) ? incomingTokens : [];
  const safeOpts = options && typeof options === 'object' ? options : {};
  const {
    decodeToken = null,
    cachedPieces = null,
    incomingPieces = null,
    isSpecialToken = null,
    specialTokens = null,
    isMediaToken = defaultIsMediaToken,
    enabled = true,
    commonPrefixLen = null,
  } = safeOpts;

  const p =
    Number.isInteger(commonPrefixLen) && commonPrefixLen >= 0
      ? Math.min(commonPrefixLen, cached.length, incoming.length)
      : commonTokenPrefixLength(cached, incoming, 0);

  const noSplice = (reason) => ({
    spliced: false,
    reason,
    tokens: incoming.slice(),
    originalPrefixLen: p,
    splicedPrefixLen: p,
    incomingResumeIndex: p,
    reusedTokens: 0,
    originalLength: incoming.length,
    splicedLength: incoming.length,
    matchedBytes: 0,
  });

  if (!enabled) return noSplice('disabled');
  if (p >= cached.length || p >= incoming.length) return noSplice('no_divergence');

  const hasDecoder = typeof decodeToken === 'function';
  const hasPieces = Array.isArray(cachedPieces) && Array.isArray(incomingPieces);
  if (!hasDecoder && !hasPieces) return noSplice('no_decoder');

  const checkMedia = typeof isMediaToken === 'function' ? isMediaToken : defaultIsMediaToken;
  for (let i = p; i < cached.length; i++) {
    if (checkMedia(cached[i])) return noSplice('media_after_prefix');
  }
  for (let i = p; i < incoming.length; i++) {
    if (checkMedia(incoming[i])) return noSplice('media_after_prefix');
  }

  const specialSet = specialTokens instanceof Set && specialTokens.size > 0 ? specialTokens : null;
  const specialFn = typeof isSpecialToken === 'function' ? isSpecialToken : null;
  const hasSpecialCheck = specialSet !== null || specialFn !== null;

  // Decode incoming tail [p, incoming.length) into contiguous UTF-8 bytes + boundary map.
  const incomingTailLen = incoming.length - p;
  const tailChunks = new Array(incomingTailLen);
  const startOf = new Map(); // byteOffset -> incoming index
  const specialAt = hasSpecialCheck ? [] : null; // sorted byte offsets of special tokens in incoming tail
  let tailByteLen = 0;

  for (let i = p; i < incoming.length; i++) {
    let buf;
    if (hasPieces && i < incomingPieces.length) {
      buf = toUtf8Buffer(incomingPieces[i]);
    } else if (hasDecoder) {
      try {
        buf = toUtf8Buffer(decodeToken(incoming[i]));
      } catch {
        buf = null;
      }
    } else {
      buf = null;
    }
    if (buf === null) return noSplice('undecodable_token');
    startOf.set(tailByteLen, i);
    if (hasSpecialCheck) {
      const tok = incoming[i];
      if ((specialSet !== null && specialSet.has(tok)) || (specialFn !== null && Boolean(specialFn(tok)))) {
        specialAt.push(tailByteLen);
      }
    }
    tailChunks[i - p] = buf;
    tailByteLen += buf.length;
  }

  const tailBuf = tailChunks.length === 1 ? tailChunks[0] : Buffer.concat(tailChunks, tailByteLen);

  let off = 0;
  let q = p;
  let j = p;
  let matchedBytes = 0;
  let s = 0;

  for (let i = p; i < cached.length; i++) {
    let piece;
    if (hasPieces && i < cachedPieces.length) {
      piece = toUtf8Buffer(cachedPieces[i]);
    } else if (hasDecoder) {
      try {
        piece = toUtf8Buffer(decodeToken(cached[i]));
      } catch {
        piece = null;
      }
    } else {
      piece = null;
    }
    if (piece === null || piece.length === 0) break;
    if (off + piece.length > tailBuf.length) break;

    let bytesMatch = true;
    for (let k = 0; k < piece.length; k++) {
      if (tailBuf[off + k] !== piece[k]) {
        bytesMatch = false;
        break;
      }
    }
    if (!bytesMatch) break;

    if (hasSpecialCheck) {
      while (s < specialAt.length && specialAt[s] < off) {
        s++;
      }
      // Special token on either side must match by exact token ID at the exact same byte offset.
      const newSpecialInside = s < specialAt.length && specialAt[s] < off + piece.length;
      const cachedTok = cached[i];
      const cachedIsSpecial =
        (specialSet !== null && specialSet.has(cachedTok)) ||
        (specialFn !== null && Boolean(specialFn(cachedTok)));
      if (cachedIsSpecial || newSpecialInside) {
        const incomingIdx = startOf.get(off);
        if (incomingIdx === undefined || incoming[incomingIdx] !== cachedTok) {
          break;
        }
      }
    }

    off += piece.length;
    const nextIncomingIdx = startOf.get(off);
    if (nextIncomingIdx !== undefined) {
      q = i + 1;
      j = nextIncomingIdx;
      matchedBytes = off;
    } else if (off === tailBuf.length) {
      q = i + 1;
      j = incoming.length;
      matchedBytes = off;
    }
  }

  if (q <= p) return noSplice('no_aligned_boundary');

  const tailLen = incoming.length - j;
  const splicedTokens = new Array(q + tailLen);
  for (let i = 0; i < q; i++) splicedTokens[i] = cached[i];
  for (let i = 0; i < tailLen; i++) splicedTokens[q + i] = incoming[j + i];
  return {
    spliced: true,
    reason: 'spliced',
    tokens: splicedTokens,
    originalPrefixLen: p,
    splicedPrefixLen: q,
    incomingResumeIndex: j,
    reusedTokens: q - p,
    originalLength: incoming.length,
    splicedLength: splicedTokens.length,
    matchedBytes,
  };
}

/**
 * SGLang RadixAttention-inspired CPU RadixTree.
 * Supports:
 *  - Token or chunk granularity (`chunkSize = 1` for exact token IDs, `> 1` for paged/chunked keys
 *    with token-exact partial-tail matching across chunk boundaries)
 *  - Longest Common Prefix (LCP) search including mid-edge matches
 *  - Compressed edge splitting on insert
 *  - Path reference counting (`acquire` / `release`) to protect in-flight requests
 *  - Pinning (`pin` / `unpin`) for Tier-0 Repo-Map / System Prompt checkpoints
 *  - Deterministic LRU leaf-only eviction walking from branch tips toward root
 */
export class RadixTree {
  constructor({
    maxCachedTokens = DEFAULT_MAX_CACHED_TOKENS,
    chunkSize = DEFAULT_CHUNK_SIZE,
    maxPartialTailsPerNode = DEFAULT_MAX_PARTIAL_TAILS_PER_NODE,
  } = {}) {
    this.maxCachedTokens = parsePositiveInt(maxCachedTokens, DEFAULT_MAX_CACHED_TOKENS);
    this.chunkSize = parsePositiveInt(chunkSize, DEFAULT_CHUNK_SIZE);
    this.maxPartialTailsPerNode = parsePositiveInt(
      maxPartialTailsPerNode,
      DEFAULT_MAX_PARTIAL_TAILS_PER_NODE,
    );
    this._nextNodeId = 1;
    this._tick = 0;
    this.root = new RadixNode({ id: 0, parent: null, units: [], lastAccessTick: 0 });
    this._leaves = new Set(); // Tracked leaf nodes (excluding root) for O(L) eviction without full-tree DFS
    this.totalCachedTokens = 0;
    this.nodeCount = 1; // includes root
    this.evictedTokens = 0;
    this.evictedNodes = 0;
    this.insertCount = 0;
    this.lookupCount = 0;
  }

  _advanceTick() {
    this._tick += 1;
    return this._tick;
  }

  _touchNode(node, tick, incrementHit = true, now = Date.now()) {
    node.lastAccessTick = tick;
    node.lastAccessAt = now;
    if (incrementHit && !node.isRoot) {
      node.hitCount += 1;
    }
  }

  _decompose(tokensOrUnits) {
    if (!Array.isArray(tokensOrUnits) || tokensOrUnits.length === 0) {
      return { units: [], tailTokens: [], rawTokens: [] };
    }
    const first = tokensOrUnits[0];
    if (first && typeof first === 'object' && 'key' in first && 'tokenCount' in first) {
      return { units: tokensOrUnits, tailTokens: [], rawTokens: null };
    }
    const { units, tailTokens } = toRadixUnits(tokensOrUnits, this.chunkSize);
    return { units, tailTokens, rawTokens: tokensOrUnits };
  }

  _matchPartialTail(node, rawTokens, startOffset = 0) {
    if (!rawTokens || startOffset >= rawTokens.length || node.partialTails.length === 0) {
      return 0;
    }
    let best = 0;
    for (let i = 0; i < node.partialTails.length; i++) {
      const m = commonTokenPrefixLength(node.partialTails[i], rawTokens, startOffset);
      if (m > best) best = m;
    }
    return best;
  }

  _recordPartialTail(node, tailTokens) {
    if (!tailTokens || tailTokens.length === 0) return 0;

    // Check if an existing stored tail is a prefix of `tailTokens` (in-place extension)
    let bestOverlap = 0;
    let extendIdx = -1;
    for (let i = 0; i < node.partialTails.length; i++) {
      const existing = node.partialTails[i];
      const lcp = commonTokenPrefixLength(existing, tailTokens);
      if (lcp > bestOverlap) bestOverlap = lcp;
      if (lcp === existing.length && existing.length <= tailTokens.length) {
        extendIdx = i;
      }
      if (lcp === tailTokens.length) {
        // Already completely covered by an existing partial tail
        return 0;
      }
    }

    const newlyAdded = tailTokens.length - bestOverlap;
    if (extendIdx >= 0) {
      node.partialTails[extendIdx] = tailTokens.slice();
    } else {
      if (node.partialTails.length >= this.maxPartialTailsPerNode) {
        const evicted = node.partialTails.shift();
        if (evicted && evicted.length > 0) {
          const drop = Math.min(node.partialTailTokens, evicted.length);
          node.partialTailTokens -= drop;
          this.totalCachedTokens = Math.max(0, this.totalCachedTokens - drop);
        }
      }
      node.partialTails.push(tailTokens.slice());
    }

    if (newlyAdded > 0) {
      node.partialTailTokens += newlyAdded;
      this.totalCachedTokens += newlyAdded;
    }
    return newlyAdded;
  }

  /**
   * Longest Common Prefix (LCP) search.
   * Returns matched token count, hit rate, deepest matched node, edge offset, and remainder.
   */
  matchPrefix(tokensOrUnits, { touch = true, lock = false, _decomposed = null } = {}) {
    this.lookupCount++;
    const { units, tailTokens, rawTokens } = _decomposed ?? this._decompose(tokensOrUnits);
    const totalTokens = rawTokens
      ? rawTokens.length
      : sumUnitTokens(units) + tailTokens.length;

    if (totalTokens === 0) {
      return {
        matchedTokens: 0,
        totalTokens: 0,
        hitRate: 1,
        node: this.root,
        matchedEdgeOffset: 0,
        matchedUnits: 0,
        isExact: true,
        path: [this.root],
        remainderUnits: [],
      };
    }

    const tick = touch ? this._advanceTick() : this._tick;
    const touchNow = touch ? Date.now() : 0;
    let current = this.root;
    const pathNodes = [this.root];
    let unitIdx = 0;
    let matchedTokens = 0;
    let matchedEdgeOffset = 0;

    while (unitIdx < units.length) {
      const nextUnit = units[unitIdx];
      const child = current.children.get(nextUnit.key);
      if (!child) break;

      let edgeIdx = 0;
      while (
        edgeIdx < child.units.length &&
        unitIdx + edgeIdx < units.length &&
        child.units[edgeIdx].key === units[unitIdx + edgeIdx].key
      ) {
        matchedTokens += child.units[edgeIdx].tokenCount;
        edgeIdx++;
      }

      if (touch) this._touchNode(child, tick, true, touchNow);
      pathNodes.push(child);
      current = child;
      unitIdx += edgeIdx;
      matchedEdgeOffset = edgeIdx;

      if (edgeIdx < child.units.length) {
        break;
      }
      matchedEdgeOffset = child.units.length;
    }

    // Check sub-chunk partial tails at exact node boundary when chunkSize > 1
    if (
      rawTokens &&
      matchedTokens < totalTokens &&
      (current === this.root || matchedEdgeOffset === current.units.length)
    ) {
      const tailMatch = this._matchPartialTail(current, rawTokens, matchedTokens);
      matchedTokens += tailMatch;
    }

    if (lock && current !== this.root) {
      this.acquire(current);
    }

    return {
      matchedTokens,
      totalTokens,
      hitRate: totalTokens > 0 ? matchedTokens / totalTokens : 1,
      node: current,
      matchedEdgeOffset,
      matchedUnits: unitIdx,
      isExact: matchedTokens === totalTokens,
      path: pathNodes,
      remainderUnits: unitIdx < units.length ? units.slice(unitIdx) : [],
    };
  }

  /**
   * Inserts a token/unit sequence into the radix tree, splitting existing edges when
   * diverging mid-edge, and automatically evicting LRU unlocked leaves if over budget.
   */
  insert(tokensOrUnits, { meta = null, pin = false, lock = false, _decomposed = null } = {}) {
    this.insertCount++;
    const { units, tailTokens, rawTokens } = _decomposed ?? this._decompose(tokensOrUnits);
    const totalInputTokens = rawTokens
      ? rawTokens.length
      : sumUnitTokens(units) + tailTokens.length;

    if (totalInputTokens === 0) {
      return {
        node: this.root,
        insertedTokens: 0,
        alreadyCachedTokens: 0,
        evictedTokens: 0,
        evictedNodes: 0,
      };
    }

    const tick = this._advanceTick();
    const insertNow = Date.now();
    let current = this.root;
    let unitIdx = 0;
    let alreadyCachedTokens = 0;
    let targetNode = null;
    let insertedFullTokens = 0;

    while (unitIdx < units.length) {
      const nextUnit = units[unitIdx];
      const child = current.children.get(nextUnit.key);

      if (!child) {
        const remainingUnits = unitIdx === 0 ? units : units.slice(unitIdx);
        const newNode = new RadixNode({
          id: this._nextNodeId++,
          parent: current,
          units: remainingUnits,
          meta,
          lastAccessTick: tick,
          lastAccessAt: insertNow,
        });
        newNode.pinned = Boolean(pin);
        if (current.children.size === 0 && !current.isRoot) {
          this._leaves.delete(current);
        }
        current.children.set(remainingUnits[0].key, newNode);
        this._leaves.add(newNode);
        this.nodeCount++;
        this.totalCachedTokens += newNode.tokenCount;
        insertedFullTokens = newNode.tokenCount;
        targetNode = newNode;
        break;
      }

      let edgeIdx = 0;
      while (
        edgeIdx < child.units.length &&
        unitIdx + edgeIdx < units.length &&
        child.units[edgeIdx].key === units[unitIdx + edgeIdx].key
      ) {
        alreadyCachedTokens += child.units[edgeIdx].tokenCount;
        edgeIdx++;
      }

      if (edgeIdx === child.units.length) {
        this._touchNode(child, tick, false, insertNow);
        current = child;
        unitIdx += edgeIdx;
        continue;
      }

      // Split `child` at `edgeIdx`
      const prefixUnits = child.units.slice(0, edgeIdx);
      const suffixUnits = child.units.slice(edgeIdx);

      const splitNode = new RadixNode({
        id: this._nextNodeId++,
        parent: current,
        units: prefixUnits,
        meta: null,
        lastAccessTick: Math.max(child.lastAccessTick, tick),
        lastAccessAt: insertNow,
      });
      splitNode.refCount = child.refCount;
      splitNode.pinned = child.pinned;
      splitNode.hitCount = child.hitCount;

      child.parent = splitNode;
      child.units = suffixUnits;
      child.tokenCount = Math.max(0, child.tokenCount - splitNode.tokenCount);

      current.children.set(prefixUnits[0].key, splitNode);
      splitNode.children.set(suffixUnits[0].key, child);
      this.nodeCount++;

      unitIdx += edgeIdx;
      if (unitIdx === units.length) {
        if (meta !== null) splitNode.meta = meta;
        if (pin) splitNode.pinned = true;
        targetNode = splitNode;
        break;
      }

      const branchUnits = units.slice(unitIdx);
      const newBranch = new RadixNode({
        id: this._nextNodeId++,
        parent: splitNode,
        units: branchUnits,
        meta,
        lastAccessTick: tick,
        lastAccessAt: insertNow,
      });
      newBranch.pinned = Boolean(pin);
      splitNode.children.set(branchUnits[0].key, newBranch);
      this._leaves.add(newBranch);
      this.nodeCount++;
      this.totalCachedTokens += newBranch.tokenCount;
      insertedFullTokens = newBranch.tokenCount;
      targetNode = newBranch;
      break;
    }

    if (!targetNode) {
      targetNode = current;
      if (meta !== null) targetNode.meta = meta;
    }
    if (pin && targetNode !== this.root) this.pin(targetNode);

    const tailAdded = this._recordPartialTail(targetNode, tailTokens);
    const totalInserted = insertedFullTokens + tailAdded;
    const totalAlreadyCached = totalInputTokens - totalInserted;

    if (lock && targetNode !== this.root) this.acquire(targetNode);
    const evictRes = this._enforceBudget(targetNode);

    return {
      node: targetNode,
      insertedTokens: totalInserted,
      alreadyCachedTokens: totalAlreadyCached,
      evictedTokens: evictRes.evictedTokens,
      evictedNodes: evictRes.evictedNodes,
    };
  }

  /**
   * Increments reference count along the path from `node` up to root (excluding root).
   */
  acquire(node) {
    let cur = node;
    while (cur && !cur.isRoot) {
      cur.refCount += 1;
      cur = cur.parent;
    }
  }

  /**
   * Decrements reference count along the path from `node` up to root (clamped at 0).
   */
  release(node) {
    let cur = node;
    while (cur && !cur.isRoot) {
      if (cur.refCount > 0) cur.refCount -= 1;
      cur = cur.parent;
    }
  }

  /**
   * Pins a node and its ancestors so they are exempt from LRU eviction.
   */
  pin(node) {
    let cur = node;
    while (cur && !cur.isRoot) {
      cur.pinned = true;
      cur = cur.parent;
    }
  }

  /**
   * Unpins a single node (does not unpin ancestors that may be shared with other pinned branches).
   */
  unpin(node) {
    if (node && !node.isRoot) {
      node.pinned = false;
    }
  }

  _collectEvictableLeaves(excludeNode = null) {
    const leaves = [];
    for (const node of this._leaves) {
      if (node !== excludeNode && node.isEvictableLeaf) {
        leaves.push(node);
      }
    }
    return leaves;
  }

  /**
   * Evicts the single least-recently-used evictable leaf node in O(L) over tracked leaves.
   */
  evictOneLeaf(excludeNode = null) {
    let victim = null;
    for (const node of this._leaves) {
      if (node !== excludeNode && node.isEvictableLeaf) {
        if (victim === null || isEarlierEvictVictim(node, victim)) {
          victim = node;
        }
      }
    }
    if (victim === null) return null;
    const parent = victim.parent;
    if (parent && victim.units.length > 0) {
      parent.children.delete(victim.units[0].key);
    }
    victim.parent = null;
    this._leaves.delete(victim);
    if (parent && !parent.isRoot && parent.children.size === 0) {
      this._leaves.add(parent);
    }

    const freed = victim.tokenCount + victim.partialTailTokens;
    this.totalCachedTokens = Math.max(0, this.totalCachedTokens - freed);
    this.nodeCount -= 1;
    this.evictedTokens += freed;
    this.evictedNodes += 1;
    return { node: victim, freedTokens: freed };
  }

  /**
   * Evicts LRU leaf nodes (walking branch tips toward root) until at least `tokensToFree`
   * have been reclaimed or no evictable leaves remain.
   */
  evict(tokensToFree, { excludeNode = null } = {}) {
    const raw = Number(tokensToFree);
    const target = Number.isFinite(raw) ? Math.max(0, Math.floor(raw)) : (raw === Infinity ? Infinity : 0);
    let freedTokens = 0;
    let freedNodes = 0;
    const victims = [];
    if (target <= 0) {
      return {
        evictedTokens: 0,
        evictedNodes: 0,
        remainingTokens: this.totalCachedTokens,
        exhausted: false,
        victims,
      };
    }

    // Build min-heap in O(L) via Floyd heapify over tracked leaves (no full-tree DFS),
    // then incrementally push newly exposed evictable parents -> O(L + K log L).
    const heap = [];
    for (const node of this._leaves) {
      if (node !== excludeNode && node.isEvictableLeaf) {
        heap.push(node);
      }
    }
    if (heap.length > 1) {
      heapifyVictims(heap);
    }

    while (freedTokens < target) {
      const victim = heapPopVictim(heap);
      if (victim === null) {
        return {
          evictedTokens: freedTokens,
          evictedNodes: freedNodes,
          remainingTokens: this.totalCachedTokens,
          exhausted: true,
          victims,
        };
      }
      const parent = victim.parent;
      if (parent && victim.units.length > 0) {
        parent.children.delete(victim.units[0].key);
      }
      victim.parent = null;
      this._leaves.delete(victim);
      if (parent && !parent.isRoot && parent.children.size === 0) {
        this._leaves.add(parent);
      }

      const freed = victim.tokenCount + victim.partialTailTokens;
      this.totalCachedTokens = Math.max(0, this.totalCachedTokens - freed);
      this.nodeCount -= 1;
      this.evictedTokens += freed;
      this.evictedNodes += 1;
      freedTokens += freed;
      freedNodes += 1;
      victims.push(victim.id);

      if (parent && parent !== excludeNode && parent.isEvictableLeaf) {
        heapPushVictim(heap, parent);
      }
    }

    return {
      evictedTokens: freedTokens,
      evictedNodes: freedNodes,
      remainingTokens: this.totalCachedTokens,
      exhausted: false,
      victims,
    };
  }

  _enforceBudget(newlyInsertedNode = null) {
    if (this.totalCachedTokens <= this.maxCachedTokens) {
      return { evictedTokens: 0, evictedNodes: 0 };
    }
    const overflow = this.totalCachedTokens - this.maxCachedTokens;
    return this.evict(overflow, { excludeNode: newlyInsertedNode });
  }

  clear() {
    this.root = new RadixNode({ id: 0, parent: null, units: [], lastAccessTick: 0 });
    this._leaves.clear();
    this.totalCachedTokens = 0;
    this.nodeCount = 1;
  }

  stats() {
    return {
      vramMiB: VRAM_USAGE_MIB,
      chunkSize: this.chunkSize,
      maxCachedTokens: this.maxCachedTokens,
      totalCachedTokens: this.totalCachedTokens,
      nodeCount: this.nodeCount,
      evictedTokens: this.evictedTokens,
      evictedNodes: this.evictedNodes,
      insertCount: this.insertCount,
      lookupCount: this.lookupCount,
    };
  }
}

/**
 * 2-Hit Promotion Filter for `.strata-snap` cross-session prefix snapshots.
 * - Maintains `prefix_index` bounded to `<= 256` entries (LRU evicted).
 * - Keys by SHA-256 of `(envFingerprint, prefixHash)`.
 * - 1st hit: writes 0 B to disk, records `hits = 1`.
 * - 2nd hit: promotes to `.strata-snap` eligible within strict `<= 8 GiB` LRU disk quota.
 * - Auto-prunes stale entries on `envFingerprint` mismatch.
 */
export class StrataSnapPromotionFilter {
  constructor({
    minTokens = DEFAULT_SNAP_MIN_TOKENS,
    maxIndexEntries = DEFAULT_SNAP_MAX_INDEX_ENTRIES,
    maxDiskBytes = DEFAULT_SNAP_MAX_DISK_BYTES,
    snapDir = '.strata-snap',
  } = {}) {
    this.minTokens = parsePositiveInt(minTokens, DEFAULT_SNAP_MIN_TOKENS);
    this.maxIndexEntries = parsePositiveInt(maxIndexEntries, DEFAULT_SNAP_MAX_INDEX_ENTRIES);
    this.maxDiskBytes = parsePositiveInt(maxDiskBytes, DEFAULT_SNAP_MAX_DISK_BYTES);
    this.snapDir = String(snapDir || '.strata-snap');

    this._entries = new Map(); // compositeKey -> entry
    this._tick = 0;
    this._diskUsedBytes = 0;
    this._promotedCount = 0;
    this._prunedMismatchCount = 0;
    this._evictedSnapCount = 0;
  }

  computeKey(envFingerprint, prefixHash) {
    const fp = resolveEnvFingerprintString(envFingerprint);
    return sha256Hex(`${fp}::${String(prefixHash ?? '')}`);
  }

  recordPrefix(options = {}) {
    const {
      envFingerprint,
      prefixHash,
      tokenCount,
      estimatedSnapBytes = 0,
      sessionId = null,
    } = options && typeof options === 'object' ? options : {};
    const fp = resolveEnvFingerprintString(envFingerprint);
    const tokens = parseNonNegativeInt(tokenCount, 0);
    if (tokens < this.minTokens) {
      return {
        eligible: false,
        reason: 'below_min_tokens',
        hits: 0,
        promoted: false,
        justPromoted: false,
        diskWriteBytes: 0,
        snapPath: null,
        evictedSnaps: [],
      };
    }

    this._tick += 1;
    const key = sha256Hex(`${fp}::${String(prefixHash ?? '')}`);
    let entry = this._entries.get(key);

    if (!entry) {
      this._evictIndexOverflowIfNeeded();
      entry = {
        key,
        envFingerprint: fp,
        prefixHash: String(prefixHash),
        tokenCount: tokens,
        hits: 1,
        promoted: false,
        snapBytes: 0,
        snapPath: null,
        firstSeenSessionId: sessionId,
        lastSeenSessionId: sessionId,
        lastAccessTick: this._tick,
        lastAccessAt: Date.now(),
      };
      this._entries.set(key, entry);
      // 1st hit strictly writes 0 B
      return {
        eligible: true,
        reason: 'first_hit_zero_write',
        key,
        hits: 1,
        promoted: false,
        justPromoted: false,
        diskWriteBytes: 0,
        snapPath: null,
        evictedSnaps: [],
      };
    }

    entry.hits += 1;
    entry.lastSeenSessionId = sessionId;
    entry.lastAccessTick = this._tick;
    entry.lastAccessAt = Date.now();
    entry.tokenCount = Math.max(entry.tokenCount, tokens);
    this._entries.delete(key);
    this._entries.set(key, entry);

    let justPromoted = false;
    let diskWriteBytes = 0;
    let evictedSnaps = [];

    if (!entry.promoted && entry.hits >= 2) {
      const rawBytes = Number(estimatedSnapBytes);
      const bytesToAllocate =
        rawBytes === Infinity ? Infinity : parseNonNegativeInt(estimatedSnapBytes, 0);
      if (bytesToAllocate > this.maxDiskBytes) {
        return {
          eligible: true,
          reason: 'exceeds_disk_quota',
          key,
          hits: entry.hits,
          promoted: false,
          justPromoted: false,
          diskWriteBytes: 0,
          snapPath: null,
          evictedSnaps: [],
        };
      }

      evictedSnaps = this.enforceDiskQuota(bytesToAllocate, key);
      entry.promoted = true;
      this._promotedCount += 1;
      entry.snapBytes = bytesToAllocate;
      entry.snapPath = path.posix.join(this.snapDir, `${key.slice(0, 16)}.strata-snap`);
      this._diskUsedBytes += bytesToAllocate;
      justPromoted = true;
      diskWriteBytes = bytesToAllocate;
    }

    return {
      eligible: true,
      reason: justPromoted ? 'promoted_on_second_hit' : 'already_promoted',
      key,
      hits: entry.hits,
      promoted: entry.promoted,
      justPromoted,
      diskWriteBytes,
      snapPath: entry.snapPath,
      evictedSnaps,
    };
  }

  isPromoted(envFingerprint, prefixHash) {
    const entry = this._entries.get(this.computeKey(envFingerprint, prefixHash));
    return Boolean(entry?.promoted);
  }

  getEntry(envFingerprint, prefixHash) {
    const entry = this._entries.get(this.computeKey(envFingerprint, prefixHash));
    return entry ? { ...entry } : null;
  }

  _evictIndexOverflowIfNeeded() {
    while (this._entries.size >= this.maxIndexEntries) {
      const oldest = this._entries.values().next().value;
      if (!oldest) break;
      if (oldest.promoted) {
        this._promotedCount = Math.max(0, this._promotedCount - 1);
        if (oldest.snapBytes > 0) {
          this._diskUsedBytes = Math.max(0, this._diskUsedBytes - oldest.snapBytes);
          this._evictedSnapCount += 1;
        }
      }
      this._entries.delete(oldest.key);
    }
  }

  enforceDiskQuota(incomingBytes = 0, excludeKey = null) {
    const safeIncoming = parseNonNegativeInt(incomingBytes, 0);
    const evicted = [];
    if (this._diskUsedBytes + safeIncoming <= this.maxDiskBytes) {
      return evicted;
    }
    // `_entries` is maintained in ascending `lastAccessTick` (LRU) order, so a single pass suffices.
    for (const entry of this._entries.values()) {
      if (this._diskUsedBytes + safeIncoming <= this.maxDiskBytes) break;
      if (entry.key === excludeKey || !entry.promoted) continue;
      this._diskUsedBytes = Math.max(0, this._diskUsedBytes - entry.snapBytes);
      entry.promoted = false;
      this._promotedCount = Math.max(0, this._promotedCount - 1);
      const freedPath = entry.snapPath;
      entry.snapBytes = 0;
      entry.snapPath = null;
      this._evictedSnapCount += 1;
      evicted.push({ key: entry.key, snapPath: freedPath });
    }
    return evicted;
  }

  /**
   * Auto-prunes all index entries whose `envFingerprint` does not match `activeEnvFingerprint`.
   */
  pruneByEnvFingerprint(activeEnvFingerprint) {
    const activeFp = resolveEnvFingerprintString(activeEnvFingerprint);
    const pruned = [];
    for (const [key, entry] of this._entries.entries()) {
      if (entry.envFingerprint !== activeFp) {
        if (entry.promoted) {
          this._promotedCount = Math.max(0, this._promotedCount - 1);
          if (entry.snapBytes > 0) {
            this._diskUsedBytes = Math.max(0, this._diskUsedBytes - entry.snapBytes);
          }
        }
        pruned.push({ key, snapPath: entry.snapPath, envFingerprint: entry.envFingerprint });
        this._entries.delete(key);
        this._prunedMismatchCount += 1;
      }
    }
    return {
      activeEnvFingerprint: activeFp,
      prunedCount: pruned.length,
      pruned,
    };
  }

  exportIndex() {
    const entries = new Array(this._entries.size);
    let idx = 0;
    for (const e of this._entries.values()) {
      entries[idx++] = { ...e };
    }
    return {
      version: 1,
      minTokens: this.minTokens,
      maxIndexEntries: this.maxIndexEntries,
      maxDiskBytes: this.maxDiskBytes,
      diskUsedBytes: this._diskUsedBytes,
      entries,
    };
  }

  importIndex(data) {
    this._entries.clear();
    this._diskUsedBytes = 0;
    this._promotedCount = 0;
    const rawEntries = Array.isArray(data?.entries) ? data.entries.slice(0, this.maxIndexEntries) : [];
    const normalizedEntries = [];
    for (let i = 0; i < rawEntries.length; i++) {
      const e = rawEntries[i];
      if (!e || typeof e.key !== 'string') continue;
      normalizedEntries.push({
        ...e,
        promoted: Boolean(e.promoted),
        hits: parseNonNegativeInt(e.hits, 0),
        tokenCount: parseNonNegativeInt(e.tokenCount, 0),
        snapBytes: parseNonNegativeInt(e.snapBytes, 0),
        lastAccessTick: parseNonNegativeInt(e.lastAccessTick, 0),
      });
    }
    if (normalizedEntries.length > 1) {
      normalizedEntries.sort((a, b) => a.lastAccessTick - b.lastAccessTick);
    }
    for (let i = 0; i < normalizedEntries.length; i++) {
      const copy = normalizedEntries[i];
      const existing = this._entries.get(copy.key);
      if (existing) {
        if (existing.promoted) {
          this._promotedCount = Math.max(0, this._promotedCount - 1);
          if (existing.snapBytes > 0) {
            this._diskUsedBytes = Math.max(0, this._diskUsedBytes - existing.snapBytes);
          }
        }
        this._entries.delete(copy.key);
      }
      this._entries.set(copy.key, copy);
      if (copy.promoted) {
        this._promotedCount += 1;
        if (copy.snapBytes > 0) {
          this._diskUsedBytes += copy.snapBytes;
        }
      }
      if (copy.lastAccessTick > this._tick) {
        this._tick = copy.lastAccessTick;
      }
    }
    if (this._diskUsedBytes > this.maxDiskBytes) {
      this.enforceDiskQuota(0);
    }
  }

  saveIndexToFile(filePath) {
    const dir = path.dirname(filePath);
    fs.mkdirSync(dir, { recursive: true });
    const tmpPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
    try {
      fs.writeFileSync(tmpPath, `${canonicalJsonStringify(this.exportIndex())}\n`, 'utf8');
      fs.renameSync(tmpPath, filePath);
    } catch (err) {
      try { fs.unlinkSync(tmpPath); } catch { /* ignore cleanup errors */ }
      throw err;
    }
  }

  loadIndexFromFile(filePath) {
    try {
      const raw = fs.readFileSync(filePath, 'utf8');
      const parsed = JSON.parse(raw);
      this.importIndex(parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {});
      return true;
    } catch {
      this.importIndex({});
      return false;
    }
  }

  stats() {
    return {
      indexEntries: this._entries.size,
      maxIndexEntries: this.maxIndexEntries,
      promotedCount: this._promotedCount,
      diskUsedBytes: this._diskUsedBytes,
      maxDiskBytes: this.maxDiskBytes,
      prunedMismatchCount: this._prunedMismatchCount,
      evictedSnapCount: this._evictedSnapCount,
    };
  }
}

/**
 * Normalizes a multi-turn chat/agent request into an immutable prefix + trailing volatile suffix:
 *  - Canonically sorts system prompt & tool definitions.
 *  - Extracts volatile metadata (`<environment_details>`, `# Current Time`, etc.) from system
 *    prompt & messages and defers them to a single trailing suffix outside the cached prefix.
 *  - Compacts tool role outputs deterministically via WriteOnceToolCompactor.
 *  - Enforces `preserve_thinking: true` and blocks mid-session `reasoning_effort` changes.
 */
export function normalizePromptRequest(request = {}, options = {}) {
  const safeRequest = request && typeof request === 'object' ? request : {};
  const {
    sessionId = 'default',
    compactor = null,
    sessionGuard = null,
    extraVolatilePatterns = [],
    toolCompactionOptions = {},
  } = options && typeof options === 'object' ? options : {};
  const activeCompactor = compactor ?? new WriteOnceToolCompactor(toolCompactionOptions);
  const activeGuard = sessionGuard ?? new SessionPrefixGuard();

  const guardResult = activeGuard.enforce(sessionId, {
    preserve_thinking: safeRequest.preserve_thinking,
    reasoning_effort: safeRequest.reasoning_effort,
    chat_template_kwargs: safeRequest.chat_template_kwargs,
  });

  const sysResult = canonicalizeSystemPrompt(safeRequest.systemPrompt ?? '', {
    extraPatterns: extraVolatilePatterns,
  });
  const toolsResult = canonicalizeTools(safeRequest.tools ?? []);

  const deferredItems = sysResult.extractedItems.length > 0 ? sysResult.extractedItems.slice() : [];
  const normalizedMessages = [];
  const rawMessages = Array.isArray(safeRequest.messages) ? safeRequest.messages : [];
  const prefixParts = [
    `[SYSTEM]\n${sysResult.stableSystemPrompt}`,
    `[TOOLS]\n${toolsResult.canonicalJson}`,
    `[POLICY]\nreasoning_effort=${guardResult.lockedReasoningEffort};preserve_thinking=true`,
  ];

  for (let i = 0; i < rawMessages.length; i++) {
    const msg = rawMessages[i];
    if (!msg || typeof msg !== 'object') continue;
    const role = String(msg.role ?? 'user');
    const rawContent = typeof msg.content === 'string' ? msg.content : canonicalJsonStringify(msg.content ?? '');

    if (role === 'tool') {
      const toolKey =
        msg.tool_call_id ??
        msg.toolCallId ??
        `${sessionId}:tool:${msg.name ?? 'unknown'}:${i}:${sha256Hex(rawContent).slice(0, 12)}`;
      const compacted = activeCompactor.compact(toolKey, rawContent, toolCompactionOptions);
      const toolName = msg.name ?? undefined;
      normalizedMessages.push({
        role: 'tool',
        name: toolName,
        tool_call_id: String(toolKey),
        content: compacted.text,
        sha256: compacted.sha256,
      });
      prefixParts.push(`[TOOL${toolName ? `:${toolName}` : ''}]\n${compacted.text}`);
      continue;
    }

    const stripped = extractAndDeferVolatileMetadata(rawContent, {
      extraPatterns: extraVolatilePatterns,
    });
    const extractedLen = stripped.extractedItems.length;
    if (extractedLen === 1) {
      deferredItems.push(stripped.extractedItems[0]);
    } else if (extractedLen > 1) {
      for (let j = 0; j < extractedLen; j++) {
        deferredItems.push(stripped.extractedItems[j]);
      }
    }

    const cleanMsg = {
      role,
      content: stripped.stableText,
    };
    if (msg.name !== undefined) cleanMsg.name = msg.name;
    let toolCallsPart = '';
    if (msg.tool_calls !== undefined) {
      const canonicalToolCalls = canonicalizeValue(msg.tool_calls);
      cleanMsg.tool_calls = canonicalToolCalls;
      if (canonicalToolCalls) {
        toolCallsPart = `\n<tool_calls>${JSON.stringify(canonicalToolCalls)}</tool_calls>`;
      }
    }
    let thinkPart = '';
    if (msg.reasoning_content !== undefined) {
      const normReasoning = normalizeLineEndings(msg.reasoning_content);
      cleanMsg.reasoning_content = normReasoning;
      if (normReasoning) {
        thinkPart = `<think>${normReasoning}</think>\n`;
      }
    }
    normalizedMessages.push(cleanMsg);
    prefixParts.push(
      `[${role.toUpperCase()}${cleanMsg.name ? `:${cleanMsg.name}` : ''}]\n${thinkPart}${cleanMsg.content}${toolCallsPart}`,
    );
  }

  const trailingVolatileSuffix =
    deferredItems.length > 0
      ? `<deferred_volatile_suffix>\n${deferredItems.join('\n')}\n</deferred_volatile_suffix>`
      : '';

  const immutablePrefixEnvelope = {
    systemPrompt: sysResult.stableSystemPrompt,
    tools: toolsResult.tools,
    reasoning_effort: guardResult.lockedReasoningEffort,
    preserve_thinking: true,
    messages: normalizedMessages,
  };

  const canonicalPrefixText = prefixParts.join('\n\n');

  const prefixHash = sha256Hex(canonicalPrefixText);

  return {
    immutablePrefixEnvelope,
    canonicalPrefixText,
    prefixHash,
    trailingVolatileSuffix,
    volatileDeferredCount: deferredItems.length,
    systemPromptHash: sysResult.hash,
    toolsHash: toolsResult.hash,
    guard: guardResult,
    requestPayload: {
      ...safeRequest,
      systemPrompt: sysResult.stableSystemPrompt,
      tools: toolsResult.tools,
      messages: normalizedMessages,
      trailingVolatileSuffix,
      preserve_thinking: true,
      reasoning_effort: guardResult.lockedReasoningEffort,
      chat_template_kwargs: guardResult.payload.chat_template_kwargs,
    },
  };
}

/**
 * End-to-end RadixPrefixCache engine combining:
 *  - Immutable Prompt Normalizer (canonical sort, volatile suffix deferral, Write-Once compaction)
 *  - SessionPrefixGuard (`preserve_thinking` + `reasoning_effort` lock)
 *  - CPU RadixTree (LCP search, refCount, LRU leaf eviction)
 *  - 2-Hit `.strata-snap` Promotion Filter
 *  - Cache hit rate & cache-bust telemetry
 */
export class RadixPrefixCache {
  constructor({
    maxCachedTokens = DEFAULT_MAX_CACHED_TOKENS,
    chunkSize = DEFAULT_CHUNK_SIZE,
    envFingerprint = 'default',
    snapMinTokens = DEFAULT_SNAP_MIN_TOKENS,
    snapMaxIndexEntries = DEFAULT_SNAP_MAX_INDEX_ENTRIES,
    snapMaxDiskBytes = DEFAULT_SNAP_MAX_DISK_BYTES,
    snapDir = '.strata-snap',
    throwOnGuardViolation = false,
    defaultReasoningEffort = 'high',
    toolCompactionOptions = {},
    extraVolatilePatterns = [],
    maxSessions = DEFAULT_MAX_SESSIONS,
    enableTextReuse = undefined,
    decodeToken = null,
    isSpecialToken = null,
    specialTokens = null,
    isMediaToken = defaultIsMediaToken,
  } = {}) {
    this.envFingerprint = resolveEnvFingerprintString(envFingerprint);
    this._maxSessions = parsePositiveInt(maxSessions, DEFAULT_MAX_SESSIONS);
    this.tree = new RadixTree({ maxCachedTokens, chunkSize });
    this.snapFilter = new StrataSnapPromotionFilter({
      minTokens: snapMinTokens,
      maxIndexEntries: snapMaxIndexEntries,
      maxDiskBytes: snapMaxDiskBytes,
      snapDir,
    });
    this.compactor = new WriteOnceToolCompactor(toolCompactionOptions);
    this.sessionGuard = new SessionPrefixGuard({
      throwOnViolation: throwOnGuardViolation,
      defaultReasoningEffort,
      maxSessions: this._maxSessions,
    });
    this._extraVolatilePatterns = extraVolatilePatterns;

    this._sessionLastTokens = new Map();
    this._totalPromptTokens = 0;
    this._totalMatchedTokens = 0;
    this._totalReusablePrefixTokens = 0;
    this._cacheBustCount = 0;
    this._volatileDeferredTotal = 0;
    this._requestsProcessed = 0;
    this._enableTextReuse = enableTextReuse === undefined ? null : Boolean(enableTextReuse);
    this._decodeToken = typeof decodeToken === 'function' ? decodeToken : null;
    this._isSpecialToken = typeof isSpecialToken === 'function' ? isSpecialToken : null;
    this._specialTokens = specialTokens instanceof Set ? specialTokens : null;
    this._isMediaToken = typeof isMediaToken === 'function' ? isMediaToken : defaultIsMediaToken;
    this._textReuseSpliceCount = 0;
    this._textReuseRecoveredTokens = 0;
  }

  /**
   * Pre-warms a static Tier-0 prefix (e.g. Repo-Map + canonical system prompt + tools)
   * into the RadixTree, optionally pinning it against LRU eviction.
   */
  warmPrefix(tokens, { pin = true, meta = { tier: 'tier0_repo_map' } } = {}) {
    return this.tree.insert(tokens, { pin, meta });
  }

  /**
   * Updates the active environment fingerprint and auto-prunes stale `.strata-snap` entries.
   */
  setEnvFingerprint(nextEnvFingerprint) {
    this.envFingerprint = resolveEnvFingerprintString(nextEnvFingerprint);
    return this.snapFilter.pruneByEnvFingerprint(this.envFingerprint);
  }

  /**
   * Normalizes a request, runs LCP lookup on the CPU RadixTree, inserts new tail tokens,
   * evaluates the 2-hit `.strata-snap` filter, and records hit-rate & cache-bust metrics.
   */
  prepareRequest(sessionId, request = {}, opts = {}) {
    const {
      prefixTokens = null,
      lock = false,
      pin = false,
      estimatedSnapBytes = 0,
      recordSnap = true,
      textReuse = undefined,
      decodeToken = null,
      tokenPieces = null,
      isSpecialToken = null,
      specialTokens = null,
      isMediaToken = null,
    } = opts && typeof opts === 'object' ? opts : {};
    const sid = String(sessionId ?? 'default').trim() || 'default';
    const normalized = normalizePromptRequest(request, {
      sessionId: sid,
      compactor: this.compactor,
      sessionGuard: this.sessionGuard,
      extraVolatilePatterns: this._extraVolatilePatterns,
    });

    const rawTokens = Array.isArray(prefixTokens)
      ? prefixTokens
      : deterministicTokenize(normalized.canonicalPrefixText);

    let tokens = rawTokens;
    let decomposed = this.tree._decompose(tokens);
    let lcp = this.tree.matchPrefix(tokens, { touch: true, lock: false, _decomposed: decomposed });

    const prev = this._sessionLastTokens.get(sid);
    const useTextReuse =
      textReuse !== undefined
        ? Boolean(textReuse)
        : this._enableTextReuse !== null
          ? this._enableTextReuse
          : resolveTextReuseDefault();
    const activeDecoder = typeof decodeToken === 'function' ? decodeToken : this._decodeToken;
    const canSplice =
      useTextReuse &&
      prev &&
      Array.isArray(prev.tokens) &&
      prev.tokens.length > 0 &&
      lcp.matchedTokens < Math.min(prev.tokenLength, tokens.length) &&
      (activeDecoder !== null || (Array.isArray(prev.pieces) && Array.isArray(tokenPieces)));

    let textReuseResult = null;
    if (canSplice) {
      textReuseResult = spliceReTokenizedPrefix(prev.tokens, tokens, {
        decodeToken: activeDecoder,
        cachedPieces: prev.pieces ?? null,
        incomingPieces: Array.isArray(tokenPieces) ? tokenPieces : null,
        isSpecialToken: typeof isSpecialToken === 'function' ? isSpecialToken : this._isSpecialToken,
        specialTokens: specialTokens instanceof Set ? specialTokens : this._specialTokens,
        isMediaToken: typeof isMediaToken === 'function' ? isMediaToken : this._isMediaToken,
        enabled: true,
      });
      if (textReuseResult.spliced) {
        tokens = textReuseResult.tokens;
        decomposed = this.tree._decompose(tokens);
        lcp = this.tree.matchPrefix(tokens, { touch: true, lock: false, _decomposed: decomposed });
        this._textReuseSpliceCount += 1;
        this._textReuseRecoveredTokens += textReuseResult.reusedTokens;
      }
    }

    let cacheBusted = false;
    let missReason = 'none';
    const expectedReusable = prev ? Math.min(prev.tokenLength, tokens.length) : lcp.matchedTokens;

    if (prev && lcp.matchedTokens < expectedReusable) {
      cacheBusted = true;
      this._cacheBustCount += 1;
      if (prev.systemHash !== normalized.systemPromptHash) {
        missReason = 'system_prompt_mutated';
      } else if (prev.toolsHash !== normalized.toolsHash) {
        missReason = 'tools_mutated';
      } else {
        missReason = 'prefix_evicted_or_diverged';
      }
    } else if (lcp.matchedTokens === 0 && tokens.length > 0) {
      missReason = 'cold_start';
    }

    const insertRes = this.tree.insert(tokens, {
      pin,
      lock,
      _decomposed: decomposed,
      meta: {
        sessionId: sid,
        prefixHash: normalized.prefixHash,
        tokenLength: tokens.length,
      },
    });

    if (this._sessionLastTokens.has(sid)) {
      this._sessionLastTokens.delete(sid);
    } else {
      while (this._sessionLastTokens.size >= this._maxSessions) {
        const oldestSid = this._sessionLastTokens.keys().next().value;
        if (oldestSid === undefined) break;
        this._sessionLastTokens.delete(oldestSid);
      }
    }
    let effectivePieces = null;
    if (Array.isArray(tokenPieces)) {
      if (textReuseResult?.spliced && Array.isArray(prev?.pieces)) {
        const prefixLen = Math.min(textReuseResult.splicedPrefixLen, prev.pieces.length);
        const resumeIdx = textReuseResult.incomingResumeIndex;
        const tailLen = Math.max(0, tokenPieces.length - resumeIdx);
        effectivePieces = new Array(prefixLen + tailLen);
        for (let i = 0; i < prefixLen; i++) effectivePieces[i] = prev.pieces[i];
        for (let i = 0; i < tailLen; i++) effectivePieces[prefixLen + i] = tokenPieces[resumeIdx + i];
      } else {
        effectivePieces = tokenPieces.slice();
      }
    }
    this._sessionLastTokens.set(sid, {
      tokenLength: tokens.length,
      tokens: tokens.slice(),
      pieces: effectivePieces,
      systemHash: normalized.systemPromptHash,
      toolsHash: normalized.toolsHash,
    });

    const snapDecision = recordSnap
      ? this.snapFilter.recordPrefix({
          envFingerprint: this.envFingerprint,
          prefixHash: normalized.prefixHash,
          tokenCount: tokens.length,
          estimatedSnapBytes,
          sessionId: sid,
        })
      : null;

    this._requestsProcessed += 1;
    this._totalPromptTokens += tokens.length;
    this._totalMatchedTokens += lcp.matchedTokens;
    this._totalReusablePrefixTokens += expectedReusable;
    this._volatileDeferredTotal += normalized.volatileDeferredCount;

    return {
      normalized,
      tokens,
      lcp,
      insert: insertRes,
      node: insertRes.node,
      cacheBusted,
      missReason,
      textReuse: textReuseResult,
      snapDecision,
      release: (() => {
        let released = false;
        return () => {
          if (lock && !released) {
            released = true;
            this.tree.release(insertRes.node);
          }
        };
      })(),
    };
  }

  getMetrics() {
    const tokenCacheHitRate =
      this._totalPromptTokens > 0 ? this._totalMatchedTokens / this._totalPromptTokens : 1;
    const reusablePrefixHitRate =
      this._totalReusablePrefixTokens > 0
        ? Math.min(1, this._totalMatchedTokens / this._totalReusablePrefixTokens)
        : 1;

    return {
      vramMiB: VRAM_USAGE_MIB,
      requestsProcessed: this._requestsProcessed,
      totalPromptTokens: this._totalPromptTokens,
      totalMatchedTokens: this._totalMatchedTokens,
      totalReusablePrefixTokens: this._totalReusablePrefixTokens,
      tokenCacheHitRate,
      reusablePrefixHitRate,
      cacheBustCount: this._cacheBustCount,
      textReuseSpliceCount: this._textReuseSpliceCount,
      textReuseRecoveredTokens: this._textReuseRecoveredTokens,
      volatileDeferredTotal: this._volatileDeferredTotal,
      guard: this.sessionGuard.stats(),
      compactor: this.compactor.stats(),
      tree: this.tree.stats(),
      snap: this.snapFilter.stats(),
    };
  }
}

export function createRadixPrefixCache(options = {}) {
  return new RadixPrefixCache(options);
}
