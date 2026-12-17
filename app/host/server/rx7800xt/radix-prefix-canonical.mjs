/**
 * SGLang RadixAttention-inspired CPU-only Prefix Cache & Immutable Prompt Normalizer
 * for AMD Radeon RX 7800 XT (gfx1101) — 0 MiB VRAM, Node.js ESM standard APIs only.
 *
 * Capabilities:
 *  1. Token / chunk-level CPU RadixTree with Longest Common Prefix (LCP) search,
 *     automatic edge splitting, partial-page tail matching, reference counting,
 *     LRU leaf eviction, and 2-hit promotion filter for `.strata-snap` cross-session snapshots.
 *  2. Complete elimination of cache-busting factors:
 *     - Canonical sorting of system prompt & tool definitions (recursive JSON key sort).
 *     - Automatic deferral of volatile metadata (timestamps, `<environment_details>`, etc.)
 *       to a trailing suffix outside the immutable prefix.
 *     - Deterministic Write-Once tool output compaction (byte-identical on re-evaluation).
 *     - `preserve_thinking: true` enforcement & mid-session `reasoning_effort` mutation blocking.
 */

import { createHash } from 'node:crypto';

export const VRAM_USAGE_MIB = 0;
export const DEFAULT_CHUNK_SIZE = 1;
export const DEFAULT_MAX_CACHED_TOKENS = 262_144; // 256K context target
export const DEFAULT_SNAP_MIN_TOKENS = 32_768;
export const DEFAULT_SNAP_MAX_INDEX_ENTRIES = 256;
export const DEFAULT_SNAP_MAX_DISK_BYTES = 8 * 1024 ** 3; // 8 GiB strict LRU quota
export const DEFAULT_COMPACTOR_MAX_ENTRIES = 2048;
export const DEFAULT_MAX_SESSIONS = 1024;
export const DEFAULT_MAX_VIOLATIONS_PER_SESSION = 64;
export const DEFAULT_MAX_PARTIAL_TAILS_PER_NODE = 32;

export function parsePositiveInt(value, fallback) {
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 1) return fallback;
  return Math.floor(n);
}

export function parseNonNegativeInt(value, fallback = 0) {
  const n = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(n) || n < 0) return fallback;
  return Math.floor(n);
}

const DEFAULT_VOLATILE_BLOCK_PATTERNS = Object.freeze([
  /<environment_details\b[^>]*>[\s\S]*?<\/environment_details>\n?/gi,
  /<current_time\b[^>]*>[\s\S]*?<\/current_time>\n?/gi,
  /<system_clock\b[^>]*>[\s\S]*?<\/system_clock>\n?/gi,
  /<volatile_metadata\b[^>]*>[\s\S]*?<\/volatile_metadata>\n?/gi,
  /^#{1,6}\s*(?:Current\s+Time|Current\s+Date|Timestamp|現在時刻|現在日時)[^\n]*(?:\n(?![#\n])[^\n]*)*\n?/gim,
  /^(?:Current\s+Time|Current\s+Date|Timestamp|Request\s*ID|Trace\s*ID|Session\s+Time|Uptime|現在時刻|現在日時)\s*[:：]\s*[^\n]+\n?/gim,
]);

const DIAGNOSTIC_LINE_RE =
  /(?:error|exception|traceback|assertionerror|failed|fail\b|fatal|panic|segfault|exit\s+code\s+[1-9]|\b[a-zA-Z0-9_./-]+\.(?:mjs|js|ts|tsx|py|cpp|hpp|c|h|rs|java|cs):\d+)/i;

const CRLF_OR_CR_RE = /\r\n?/g;
const EXCESS_NEWLINES_RE = /\n{3,}/g;
// Reference segmentation grammar mirrored by the zero-substring scanner in deterministicTokenize.
const DETERMINISTIC_TOKEN_RE =
  /[\u3040-\u30ff\u3400-\u9fff]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u3040-\u30ff\u3400-\u9fff]+|\s+/g;


function lexCompare(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function sha256Hex(input) {
  return createHash('sha256').update(typeof input === 'string' ? input : String(input ?? ''), 'utf8').digest('hex');
}

const EMPTY_TOOLS_HASH = sha256Hex('[]');

export function normalizeLineEndings(text) {
  const s = typeof text === 'string' ? text : String(text ?? '');
  if (!s.includes('\r')) return s;
  return s.replace(CRLF_OR_CR_RE, '\n');
}

export function resolveEnvFingerprintString(envFingerprint) {
  if (!envFingerprint) return 'default';
  if (typeof envFingerprint === 'string') return envFingerprint.trim() || 'default';
  if (typeof envFingerprint === 'object' && typeof envFingerprint.fingerprint === 'string') {
    return envFingerprint.fingerprint.trim() || 'default';
  }
  return sha256Hex(canonicalJsonStringify(envFingerprint));
}

/**
 * Recursively sorts object keys lexicographically and serializes to canonical JSON.
 * Handles arrays deterministically; optionally sorts JSON-Schema `required` string arrays.
 */
function canonicalizeValueInternal(value, sortSchemaRequired, parentKey, seen) {
  if (value === null || value === undefined) return value;
  const type = typeof value;
  if (type === 'number') {
    return Number.isFinite(value) ? value : null;
  }
  if (type === 'bigint') return value.toString();
  if (type !== 'object') return value;
  if (value instanceof Date) {
    return Number.isFinite(value.getTime()) ? value.toISOString() : null;
  }

  const activeSeen = seen ?? new WeakSet();
  if (activeSeen.has(value)) return '[Circular]';
  activeSeen.add(value);

  try {
    if (Array.isArray(value)) {
      const len = value.length;
      const mapped = new Array(len);
      let allStrings = sortSchemaRequired && parentKey === 'required';
      for (let i = 0; i < len; i++) {
        const item = canonicalizeValueInternal(value[i], sortSchemaRequired, '', activeSeen);
        mapped[i] = item;
        if (allStrings && typeof item !== 'string') {
          allStrings = false;
        }
      }
      if (allStrings && len > 1) {
        mapped.sort(lexCompare);
      }
      return mapped;
    }

    const sorted = {};
    const keys = Object.keys(value);
    if (keys.length > 1) keys.sort(lexCompare);
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i];
      const v = value[key];
      if (v === undefined || typeof v === 'function' || typeof v === 'symbol') continue;
      sorted[key] = canonicalizeValueInternal(v, sortSchemaRequired, key, activeSeen);
    }
    return sorted;
  } finally {
    activeSeen.delete(value);
  }
}

function canonicalJsonStringifyInternal(value, sortSchemaRequired, parentKey, seen) {
  if (value === null) return 'null';
  const type = typeof value;
  if (type === 'string') return JSON.stringify(value);
  if (type === 'number') return Number.isFinite(value) ? String(value) : 'null';
  if (type === 'boolean') return value ? 'true' : 'false';
  if (type === 'bigint') return JSON.stringify(value.toString());
  if (type !== 'object') return undefined;
  if (value instanceof Date) {
    return Number.isFinite(value.getTime()) ? JSON.stringify(value.toISOString()) : 'null';
  }

  const activeSeen = seen ?? new WeakSet();
  if (activeSeen.has(value)) return '"[Circular]"';

  if (Array.isArray(value)) {
    const len = value.length;
    if (len === 0) return '[]';
    if (sortSchemaRequired && parentKey === 'required' && len > 1) {
      let allRawStrings = true;
      for (let i = 0; i < len; i++) {
        if (typeof value[i] !== 'string') {
          allRawStrings = false;
          break;
        }
      }
      if (allRawStrings) {
        const sorted = value.slice().sort(lexCompare);
        let out = '[';
        for (let i = 0; i < len; i++) {
          if (i > 0) out += ',';
          out += JSON.stringify(sorted[i]);
        }
        return `${out}]`;
      }
      return JSON.stringify(canonicalizeValueInternal(value, sortSchemaRequired, parentKey, activeSeen));
    }
    activeSeen.add(value);
    try {
      let out = '[';
      for (let i = 0; i < len; i++) {
        if (i > 0) out += ',';
        const elem = canonicalJsonStringifyInternal(value[i], sortSchemaRequired, '', activeSeen);
        out += elem === undefined ? 'null' : elem;
      }
      return `${out}]`;
    } finally {
      activeSeen.delete(value);
    }
  }

  const keys = Object.keys(value);
  if (keys.length === 0) return '{}';
  if (keys.length > 1) keys.sort(lexCompare);
  activeSeen.add(value);
  try {
    let out = '{';
    let first = true;
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i];
      const v = value[key];
      if (v === undefined || typeof v === 'function' || typeof v === 'symbol') continue;
      const serialized = canonicalJsonStringifyInternal(v, sortSchemaRequired, key, activeSeen);
      if (serialized === undefined) continue;
      if (!first) out += ',';
      first = false;
      out += `${JSON.stringify(key)}:${serialized}`;
    }
    return `${out}}`;
  } finally {
    activeSeen.delete(value);
  }
}

export function canonicalizeValue(value, options) {
  if (options && typeof options === 'object') {
    return canonicalizeValueInternal(
      value,
      options.sortSchemaRequired !== undefined ? options.sortSchemaRequired : true,
      options.parentKey !== undefined ? options.parentKey : '',
      options._seen !== undefined ? options._seen : null,
    );
  }
  return canonicalizeValueInternal(value, true, '', null);
}

export function canonicalJsonStringify(value, options) {
  if (options && typeof options === 'object') {
    return canonicalJsonStringifyInternal(
      value,
      options.sortSchemaRequired !== undefined ? options.sortSchemaRequired : true,
      options.parentKey !== undefined ? options.parentKey : '',
      options._seen !== undefined ? options._seen : null,
    );
  }
  return canonicalJsonStringifyInternal(value, true, '', null);
}

function extractToolName(tool) {
  if (!tool || typeof tool !== 'object') return '';
  if (typeof tool.function?.name === 'string') return tool.function.name;
  if (typeof tool.name === 'string') return tool.name;
  return '';
}

/**
 * Canonically sorts tool definitions by tool name (tie-breaking by canonical JSON)
 * and recursively sorts all schema keys inside each tool definition.
 */
export function canonicalizeTools(tools = []) {
  if (!Array.isArray(tools) || tools.length === 0) {
    return {
      tools: [],
      canonicalJson: '[]',
      hash: EMPTY_TOOLS_HASH,
    };
  }

  const len = tools.length;
  const normalized = new Array(len);
  for (let i = 0; i < len; i++) {
    const canonicalObj = canonicalizeValueInternal(tools[i], true, '', null);
    const serialized = JSON.stringify(canonicalObj);
    normalized[i] = {
      name: extractToolName(canonicalObj),
      canonicalObj,
      serialized: serialized === undefined ? 'null' : serialized,
    };
  }

  if (len > 1) {
    normalized.sort((a, b) => {
      if (a.name < b.name) return -1;
      if (a.name > b.name) return 1;
      if (a.serialized < b.serialized) return -1;
      if (a.serialized > b.serialized) return 1;
      return 0;
    });
  }

  const sortedTools = new Array(len);
  const serializedParts = new Array(len);
  for (let i = 0; i < len; i++) {
    sortedTools[i] = normalized[i].canonicalObj;
    serializedParts[i] = normalized[i].serialized;
  }
  const canonicalJson = `[${serializedParts.join(',')}]`;
  return {
    tools: sortedTools,
    canonicalJson,
    hash: sha256Hex(canonicalJson),
  };
}

/**
 * Extracts volatile metadata blocks (current time, `<environment_details>`, trace IDs, etc.)
 * from text and returns a clean immutable body plus the extracted items to defer to a trailing suffix.
 */
function applyVolatilePattern(text, re, extracted) {
  re.lastIndex = 0;
  const next = text.replace(re, (match) => {
    const trimmed = match.trim();
    if (trimmed.length > 0) extracted.push(trimmed);
    return '';
  });
  re.lastIndex = 0;
  return next;
}

export function extractAndDeferVolatileMetadata(text, options) {
  const extraPatterns = options && typeof options === 'object' ? options.extraPatterns : null;
  const normalized = normalizeLineEndings(text);
  const extracted = [];
  let stable = normalized;

  const hasAngleBracket = stable.includes('<');
  const hasHash = stable.includes('#');
  const hasColon = stable.includes(':') || stable.includes('：');
  for (let i = 0; i < DEFAULT_VOLATILE_BLOCK_PATTERNS.length; i++) {
    if (i < 4 && !hasAngleBracket) continue;
    if (i === 4 && !hasHash) continue;
    if (i === 5 && !hasColon) continue;
    stable = applyVolatilePattern(stable, DEFAULT_VOLATILE_BLOCK_PATTERNS[i], extracted);
  }

  if (Array.isArray(extraPatterns) && extraPatterns.length > 0) {
    for (let i = 0; i < extraPatterns.length; i++) {
      const pattern = extraPatterns[i];
      if (!(pattern instanceof RegExp)) continue;
      const re = pattern.flags.includes('g')
        ? pattern
        : new RegExp(pattern.source, `${pattern.flags}g`);
      stable = applyVolatilePattern(stable, re, extracted);
    }
  }

  // Collapse excess blank lines left behind by stripped volatile blocks deterministically.
  if (stable.includes('\n\n\n')) {
    stable = stable.replace(EXCESS_NEWLINES_RE, '\n\n');
  }
  stable = stable.trim();

  const deferredSuffix =
    extracted.length > 0
      ? `<deferred_volatile_suffix>\n${extracted.join('\n')}\n</deferred_volatile_suffix>`
      : '';

  return {
    stableText: stable,
    deferredSuffix,
    extractedItems: extracted,
    volatileCount: extracted.length,
  };
}

/**
 * Canonically normalizes a system prompt by stripping volatile metadata (for trailing suffix
 * deferral) and normalizing line endings and whitespace.
 */
export function canonicalizeSystemPrompt(systemPrompt, options = {}) {
  const { stableText, deferredSuffix, extractedItems, volatileCount } =
    extractAndDeferVolatileMetadata(systemPrompt, options);
  return {
    stableSystemPrompt: stableText,
    deferredSuffix,
    extractedItems,
    volatileCount,
    hash: sha256Hex(stableText),
  };
}

/**
 * Deterministic token estimator / tokenizer for CPU-only prefix indexing when caller
 * supplies raw text instead of pre-tokenized token IDs.
 * Uses deterministic word/punctuation/CJK segmentation hashed to 32-bit unsigned token IDs.
 */
function isJsWhitespace(c) {
  if (c <= 0x20) return c === 0x20 || (c >= 0x09 && c <= 0x0d);
  if (c < 0xa0) return false;
  return (
    c === 0xa0 ||
    c === 0x1680 ||
    (c >= 0x2000 && c <= 0x200a) ||
    c === 0x2028 ||
    c === 0x2029 ||
    c === 0x202f ||
    c === 0x205f ||
    c === 0x3000 ||
    c === 0xfeff
  );
}

function classifyTokenChar(c) {
  if ((c >= 0x3040 && c <= 0x30ff) || (c >= 0x3400 && c <= 0x9fff)) return 0; // CJK / Kana (single-char)
  if (
    (c >= 0x61 && c <= 0x7a) ||
    (c >= 0x41 && c <= 0x5a) ||
    (c >= 0x30 && c <= 0x39) ||
    c === 0x5f
  ) {
    return 1; // [A-Za-z0-9_]
  }
  if (isJsWhitespace(c)) return 2; // \s
  return 3; // punctuation / symbols / other
}

export function deterministicTokenize(text) {
  const normalized = normalizeLineEndings(text);
  const len = normalized.length;
  if (len === 0) return [];
  // Single-pass zero-substring FNV-1a scanner (byte-identical to regex segmentation).
  const tokens = [];
  let i = 0;
  while (i < len) {
    let c = normalized.charCodeAt(i);
    const cls = classifyTokenChar(c);
    let h = Math.imul(0x811c9dc5 ^ c, 0x01000193);
    i += 1;
    if (cls !== 0) {
      while (i < len) {
        c = normalized.charCodeAt(i);
        if (classifyTokenChar(c) !== cls) break;
        h = Math.imul(h ^ c, 0x01000193);
        i += 1;
      }
    }
    tokens.push(h >>> 0);
  }
  return tokens;
}

/**
 * Converts a token sequence into full-chunk descriptors plus any partial trailing tokens
 * (`tailTokens.length < chunkSize`). When `chunkSize === 1`, every token is a unit and `tailTokens` is empty.
 */
export function toRadixUnits(tokens, chunkSize = DEFAULT_CHUNK_SIZE) {
  if (!Array.isArray(tokens) || tokens.length === 0) {
    return { units: [], tailTokens: [] };
  }
  const size = parsePositiveInt(chunkSize, DEFAULT_CHUNK_SIZE);
  const len = tokens.length;
  if (size === 1) {
    const units = new Array(len);
    for (let i = 0; i < len; i++) {
      units[i] = { key: tokens[i], tokenCount: 1 };
    }
    return { units, tailTokens: [] };
  }

  const numChunks = Math.floor(len / size);
  const alignedLen = numChunks * size;
  const units = new Array(numChunks);
  const chunkBuf = new Array(size);
  const keyPrefix = `c${size}:`;
  for (let i = 0, u = 0; i < alignedLen; i += size, u++) {
    for (let k = 0; k < size; k++) {
      chunkBuf[k] = tokens[i + k];
    }
    const hash = createHash('sha256')
      .update(chunkBuf.join(','), 'utf8')
      .digest('hex')
      .slice(0, 16);
    units[u] = {
      key: `${keyPrefix}${hash}`,
      tokenCount: size,
    };
  }
  const tailTokens = alignedLen < len ? tokens.slice(alignedLen) : [];
  return { units, tailTokens };
}

/**
 * Pure deterministic tool output compactor.
 * Preserves head lines, critical diagnostic/error lines, and tail lines within budget,
 * guaranteeing byte-identical output for identical inputs across re-evaluations.
 */
export function compactToolOutputDeterministic(rawOutput, options) {
  const hasOpts = options && typeof options === 'object';
  const maxChars = hasOpts && options.maxChars !== undefined ? options.maxChars : 2048;
  const headLines = hasOpts && options.headLines !== undefined ? options.headLines : 12;
  const tailLines = hasOpts && options.tailLines !== undefined ? options.tailLines : 12;
  const maxDiagnosticLines =
    hasOpts && options.maxDiagnosticLines !== undefined ? options.maxDiagnosticLines : 24;
  const spoolPath = hasOpts && options.spoolPath !== undefined ? options.spoolPath : null;
  const normalized = normalizeLineEndings(rawOutput);
  const budget = Math.max(128, parsePositiveInt(maxChars, 2048));
  const safeHeadLines = parseNonNegativeInt(headLines, 12);
  const safeTailLines = parseNonNegativeInt(tailLines, 12);
  const safeMaxDiag = parseNonNegativeInt(maxDiagnosticLines, 24);
  if (normalized.length <= budget) {
    const byteLen = Buffer.byteLength(normalized, 'utf8');
    return {
      text: normalized,
      truncated: false,
      originalBytes: byteLen,
      compactedBytes: byteLen,
      sha256: sha256Hex(normalized),
    };
  }

  const lines = normalized.split('\n');
  const headCount = Math.min(safeHeadLines, lines.length);
  const tailStart = Math.max(headCount, lines.length - safeTailLines);
  const outParts = [];
  let prevIdx = -1;

  for (let i = 0; i < headCount; i++) {
    outParts.push(lines[i]);
    prevIdx = i;
  }

  let diagCount = 0;
  for (let i = headCount; i < tailStart; i++) {
    if (diagCount >= safeMaxDiag) break;
    if (DIAGNOSTIC_LINE_RE.test(lines[i])) {
      if (prevIdx !== -1 && i > prevIdx + 1) {
        outParts.push(`... [${i - prevIdx - 1} lines omitted] ...`);
      }
      outParts.push(lines[i]);
      prevIdx = i;
      diagCount++;
    }
  }
  for (let i = tailStart; i < lines.length; i++) {
    if (prevIdx !== -1 && i > prevIdx + 1) {
      outParts.push(`... [${i - prevIdx - 1} lines omitted] ...`);
    }
    outParts.push(lines[i]);
    prevIdx = i;
  }

  const footer = spoolPath
    ? `\n[compacted: ${lines.length} lines, sha256=${sha256Hex(normalized).slice(0, 12)}, spool=${spoolPath}]`
    : `\n[compacted: ${lines.length} lines, sha256=${sha256Hex(normalized).slice(0, 12)}]`;

  let body = outParts.join('\n');
  const maxBodyLen = Math.max(64, budget - footer.length);
  if (body.length > maxBodyLen) {
    const keepHead = Math.floor(maxBodyLen * 0.6);
    const keepTail = Math.max(0, maxBodyLen - keepHead - 24);
    body = `${body.slice(0, keepHead)}\n...[truncated]...\n${body.slice(body.length - keepTail)}`;
  }

  const compacted = `${body}${footer}`;
  return {
    text: compacted,
    truncated: true,
    originalBytes: Buffer.byteLength(normalized, 'utf8'),
    compactedBytes: Buffer.byteLength(compacted, 'utf8'),
    sha256: sha256Hex(compacted),
  };
}

/**
 * Write-Once Tool Output Compactor.
 * Once a tool output is compacted for a given key (e.g. toolCallId), the compacted bytes
 * are frozen forever so re-evaluation in the same or later turns is 100% byte-identical.
 */
export class WriteOnceToolCompactor {
  constructor(defaultOptions = {}) {
    const { maxEntries = DEFAULT_COMPACTOR_MAX_ENTRIES, ...rest } = defaultOptions || {};
    this._defaultOptions = { ...rest };
    this._maxEntries = parsePositiveInt(maxEntries, DEFAULT_COMPACTOR_MAX_ENTRIES);
    this._store = new Map();
    this._hits = 0;
    this._writes = 0;
    this._evictions = 0;
    this._bytesSaved = 0;
  }

  compact(key, rawOutput, options) {
    const storeKey = typeof key === 'string' ? key : String(key ?? '');
    if (!storeKey) {
      throw new Error('WriteOnceToolCompactor.compact requires a non-empty key');
    }

    const existing = this._store.get(storeKey);
    if (existing) {
      this._store.delete(storeKey);
      this._store.set(storeKey, existing);
      this._hits++;
      return {
        ...existing,
        fromWriteOnceCache: true,
      };
    }

    const mergedOpts =
      options && typeof options === 'object'
        ? { ...this._defaultOptions, ...options }
        : this._defaultOptions;
    const result = compactToolOutputDeterministic(rawOutput, mergedOpts);
    const frozenBuffer = Buffer.from(result.text, 'utf8');
    const record = Object.freeze({
      key: storeKey,
      text: result.text,
      buffer: frozenBuffer,
      sha256: result.sha256,
      truncated: result.truncated,
      originalBytes: result.originalBytes,
      compactedBytes: result.compactedBytes,
    });

    while (this._store.size >= this._maxEntries) {
      const oldestKey = this._store.keys().next().value;
      if (oldestKey === undefined) break;
      this._store.delete(oldestKey);
      this._evictions++;
    }

    this._store.set(storeKey, record);
    this._writes++;
    this._bytesSaved += Math.max(0, record.originalBytes - record.compactedBytes);

    return {
      ...record,
      fromWriteOnceCache: false,
    };
  }

  get(key) {
    const storeKey = String(key ?? '');
    const existing = this._store.get(storeKey);
    if (!existing) return null;
    this._store.delete(storeKey);
    this._store.set(storeKey, existing);
    return existing;
  }

  has(key) {
    return this._store.has(String(key ?? ''));
  }

  verifyByteIdentical(key, candidateText) {
    const existing = this.get(key);
    if (!existing) return false;
    const candidateStr = typeof candidateText === 'string' ? candidateText : String(candidateText ?? '');
    if (existing.text === candidateStr) return true;
    const candidateBuf = Buffer.from(candidateStr, 'utf8');
    return Buffer.compare(existing.buffer, candidateBuf) === 0;
  }

  stats() {
    return {
      entries: this._store.size,
      maxEntries: this._maxEntries,
      writes: this._writes,
      writeOnceHits: this._hits,
      evictions: this._evictions,
      bytesSaved: this._bytesSaved,
    };
  }
}

/**
 * Enforces `preserve_thinking: true` and blocks mid-session `reasoning_effort` mutations
 * (preventing Qwen4 Jinja template `"Reasoning effort is set to <level>"` prefix invalidation).
 */
export class SessionPrefixGuard {
  constructor(options = {}) {
    const {
      throwOnViolation = false,
      defaultReasoningEffort = 'high',
      maxSessions = DEFAULT_MAX_SESSIONS,
      maxViolationsPerSession = DEFAULT_MAX_VIOLATIONS_PER_SESSION,
    } = options && typeof options === 'object' ? options : {};
    this._throwOnViolation = Boolean(throwOnViolation);
    this._defaultReasoningEffort = String(defaultReasoningEffort).trim().toLowerCase() || 'high';
    this._maxSessions = parsePositiveInt(maxSessions, DEFAULT_MAX_SESSIONS);
    this._maxViolationsPerSession = parsePositiveInt(
      maxViolationsPerSession,
      DEFAULT_MAX_VIOLATIONS_PER_SESSION,
    );
    this._sessions = new Map();
    this._preserveThinkingEnforcedCount = 0;
    this._blockedReasoningEffortChanges = 0;
  }

  enforce(sessionId, payload) {
    const rawSid = typeof sessionId === 'string' ? sessionId : String(sessionId ?? 'default');
    const sid = rawSid.trim() || 'default';
    let session = this._sessions.get(sid);
    if (session) {
      this._sessions.delete(sid);
      this._sessions.set(sid, session);
    } else {
      while (this._sessions.size >= this._maxSessions) {
        const oldestSid = this._sessions.keys().next().value;
        if (oldestSid === undefined) break;
        this._sessions.delete(oldestSid);
      }
      session = {
        sessionId: sid,
        lockedReasoningEffort: null,
        turns: 0,
        violations: [],
        violationHead: 0,
        violationCount: 0,
      };
      this._sessions.set(sid, session);
    }

    const violations = [];
    const out = payload && typeof payload === 'object' ? { ...payload } : {};

    // 1. Enforce preserve_thinking = true unconditionally
    const topPreserve = out.preserve_thinking;
    const kwPreserve = out.chat_template_kwargs?.preserve_thinking;
    if (topPreserve === false || kwPreserve === false) {
      this._preserveThinkingEnforcedCount++;
      violations.push({
        code: 'PRESERVE_THINKING_FORCED_TRUE',
        action: 'ENFORCED',
        requested: false,
        enforced: true,
      });
    }
    out.preserve_thinking = true;
    if (out.chat_template_kwargs && typeof out.chat_template_kwargs === 'object' && !Array.isArray(out.chat_template_kwargs)) {
      out.chat_template_kwargs = {
        ...out.chat_template_kwargs,
        preserve_thinking: true,
      };
    } else {
      out.chat_template_kwargs = { preserve_thinking: true };
    }

    // 2. Lock reasoning_effort on first turn and block mid-session changes
    const rawEffort = out.reasoning_effort;
    let requestedEffort = null;
    if (rawEffort !== undefined && rawEffort !== null) {
      const trimmed = (typeof rawEffort === 'string' ? rawEffort : String(rawEffort)).trim();
      if (trimmed.length > 0) requestedEffort = trimmed.toLowerCase();
    }

    let reasoningEffortBlocked = false;
    if (session.lockedReasoningEffort === null) {
      session.lockedReasoningEffort = requestedEffort ?? this._defaultReasoningEffort;
      out.reasoning_effort = session.lockedReasoningEffort;
    } else if (requestedEffort !== null && requestedEffort !== session.lockedReasoningEffort) {
      reasoningEffortBlocked = true;
      this._blockedReasoningEffortChanges++;
      const violation = {
        code: 'REASONING_EFFORT_MID_SESSION_CHANGE_BLOCKED',
        action: 'BLOCK',
        locked: session.lockedReasoningEffort,
        requested: requestedEffort,
      };
      violations.push(violation);
      const cap = this._maxViolationsPerSession;
      if (session.violationCount < cap) {
        session.violations.push(violation);
        session.violationCount += 1;
      } else {
        session.violations[session.violationHead] = violation;
        session.violationHead += 1;
        if (session.violationHead === cap) session.violationHead = 0;
      }
      out.reasoning_effort = session.lockedReasoningEffort;

      if (this._throwOnViolation) {
        const err = new Error(
          `Mid-session reasoning_effort change blocked for session "${sid}": locked="${session.lockedReasoningEffort}", requested="${requestedEffort}"`,
        );
        err.code = violation.code;
        throw err;
      }
    } else {
      out.reasoning_effort = session.lockedReasoningEffort;
    }

    session.turns++;
    return {
      payload: out,
      sessionId: sid,
      lockedReasoningEffort: session.lockedReasoningEffort,
      preserveThinking: true,
      blocked: reasoningEffortBlocked,
      violations,
    };
  }

  getSessionState(sessionId) {
    const rawSid = typeof sessionId === 'string' ? sessionId : String(sessionId ?? 'default');
    const session = this._sessions.get(rawSid.trim() || 'default');
    if (!session) return null;
    const count = session.violationCount;
    const orderedViolations = new Array(count);
    const head = session.violationHead;
    const ring = session.violations;
    if (head === 0) {
      for (let i = 0; i < count; i++) orderedViolations[i] = ring[i];
    } else {
      const firstChunk = count - head;
      for (let i = 0; i < firstChunk; i++) orderedViolations[i] = ring[head + i];
      for (let i = 0; i < head; i++) orderedViolations[firstChunk + i] = ring[i];
    }
    return {
      sessionId: session.sessionId,
      lockedReasoningEffort: session.lockedReasoningEffort,
      turns: session.turns,
      violations: orderedViolations,
    };
  }

  resetSession(sessionId) {
    return this._sessions.delete(String(sessionId ?? 'default').trim() || 'default');
  }

  stats() {
    return {
      activeSessions: this._sessions.size,
      preserveThinkingEnforcedCount: this._preserveThinkingEnforcedCount,
      blockedReasoningEffortChanges: this._blockedReasoningEffortChanges,
    };
  }
}
