export const MAX_BACKUP_BYTES = 20 * 1024 * 1024; // 20 MiB

export const POWER_THRESHOLDS_MS = Object.freeze({
  IDLE_UNLOAD_MS: 15 * 60_000,
  IDLE_SLEEP_MS: 30 * 60_000,
});

export const CATEGORY_PRIORITY = Object.freeze([
  'profiles',
  'skills',
  'memory',
  'bench_ledger',
  'settings',
]);

export const ESTIMATED_WATTS = Object.freeze({
  active: 222,
  unload_model: 14,
  allow_sleep: 4,
});

export const ALLOWED_ACTIVITY_SOURCES = Object.freeze(['local', 'tailscale_v1']);

const SENSITIVE_PATTERNS = Object.freeze([
  /(?:^|\/)\.env(?:\.[^/]+)?$/i,
  /\.key$/i,
  /\.pem$/i,
  /\.(?:p12|pfx)$/i,
  /(?:^|\/)id_(?:rsa|ed25519|ecdsa|dsa)(?:\.pub)?$/i,
  /(?:^|[/._-])token(?:s)?(?:[/._-]|$)/i,
  /(?:^|[/._-])secret(?:s)?(?:[/._-]|$)/i,
  /(?:^|[/._-])credentials?(?:[/._-]|$)/i,
  /(?:^|[/._-])api[-_]?key(?:s)?(?:[/._-]|$)/i,
]);

const LARGE_MODEL_OR_CACHE_PATTERNS = Object.freeze([
  /\.gguf$/i,
  /\.mix1$/i,
  /\.df2p$/i,
  /\.strata$/i,
  /\.strata-snap$/i,
  /\.safetensors$/i,
  /\.pack\.db$/i,
]);

const PATH_TRAVERSAL_RE = /(?:^|\/)\.\.(?:\/|$)/;
const DRIVE_PREFIX_RE = /^[a-zA-Z]:/;

function normalizePath(rawPath) {
  return String(rawPath)
    .replace(/\\/g, '/')
    .replace(/\/+/g, '/')
    .replace(/^\/+/, '')
    .replace(/^(?:\.\/)+/, '')
    .replace(/\/\.(?=\/|$)/g, '')
    .replace(/\/+$/, '');
}

function getCategoryRank(category) {
  const idx = CATEGORY_PRIORITY.indexOf(category);
  return idx === -1 ? CATEGORY_PRIORITY.length : idx;
}

function detectExclusionReason(normalizedPath) {
  for (const pattern of SENSITIVE_PATTERNS) {
    if (pattern.test(normalizedPath)) return 'sensitive_pattern';
  }
  for (const pattern of LARGE_MODEL_OR_CACHE_PATTERNS) {
    if (pattern.test(normalizedPath)) return 'large_model_or_cache';
  }
  return null;
}

export function planPortableBackup(entries, options = {}) {
  const { maxBytes = MAX_BACKUP_BYTES } = options && typeof options === 'object' ? options : {};
  if (!Array.isArray(entries)) throw new TypeError('entries must be an array');
  if (typeof maxBytes !== 'number' || !Number.isFinite(maxBytes) || maxBytes < 0) {
    throw new RangeError('maxBytes must be a non-negative finite number');
  }

  const excluded = [];
  const candidates = [];
  const seenPaths = new Set();

  entries.forEach((entry, index) => {
    const rawPath = typeof entry?.path === 'string' ? entry.path.trim() : '';
    const normalized = rawPath ? normalizePath(rawPath) : '';
    if (
      !entry ||
      rawPath === '' ||
      normalized === '' ||
      normalized === '.' ||
      rawPath.includes('\0') ||
      rawPath.startsWith('/') ||
      rawPath.startsWith('\\') ||
      DRIVE_PREFIX_RE.test(normalized) ||
      PATH_TRAVERSAL_RE.test(normalized) ||
      typeof entry.sizeBytes !== 'number' ||
      !Number.isFinite(entry.sizeBytes) ||
      entry.sizeBytes < 0
    ) {
      excluded.push({
        path: entry?.path ?? '',
        sizeBytes: entry?.sizeBytes ?? 0,
        category: entry?.category ?? 'unknown',
        ...(entry?.sha256 !== undefined ? { sha256: entry.sha256 } : {}),
        reason: 'invalid_entry',
      });
      return;
    }
    const cleanEntry = {
      path: rawPath,
      sizeBytes: entry.sizeBytes,
      category: typeof entry.category === 'string' ? entry.category : 'unknown',
      ...(entry.sha256 !== undefined ? { sha256: entry.sha256 } : {}),
    };
    if (seenPaths.has(normalized)) {
      excluded.push({ ...cleanEntry, reason: 'duplicate_path' });
      return;
    }
    seenPaths.add(normalized);
    const exclusionReason = detectExclusionReason(normalized);
    if (exclusionReason !== null) {
      excluded.push({ ...cleanEntry, reason: exclusionReason });
      return;
    }
    candidates.push({ entry: cleanEntry, index, rank: getCategoryRank(cleanEntry.category) });
  });

  candidates.sort((a, b) => a.rank - b.rank || a.index - b.index);

  const included = [];
  let totalBytes = 0;
  for (const { entry } of candidates) {
    if (totalBytes + entry.sizeBytes <= maxBytes) {
      included.push(entry);
      totalBytes += entry.sizeBytes;
    } else {
      excluded.push({ ...entry, reason: 'exceeds_budget' });
    }
  }

  return {
    ok: totalBytes <= maxBytes && (candidates.length === 0 || included.length > 0),
    totalBytes,
    included,
    excluded,
    manifestVersion: 1,
  };
}

export function verifyBackupManifest(manifest, actualHashes) {
  if (!manifest || !Array.isArray(manifest.included)) throw new TypeError('manifest must be an object with an included array');
  if (!actualHashes || typeof actualHashes !== 'object') throw new TypeError('actualHashes must be a plain object or Map');

  const isMap = actualHashes instanceof Map;
  const missing = [];
  const mismatched = [];

  for (const item of manifest.included) {
    const filePath = item?.path;
    if (typeof filePath !== 'string' || filePath.trim() === '') {
      missing.push(String(filePath ?? ''));
      continue;
    }
    const hasHash = isMap ? actualHashes.has(filePath) : Object.prototype.hasOwnProperty.call(actualHashes, filePath);
    const actual = hasHash ? (isMap ? actualHashes.get(filePath) : actualHashes[filePath]) : undefined;
    if (actual === undefined || actual === null || String(actual).trim() === '') {
      missing.push(filePath);
      continue;
    }
    const expectedHex = typeof item.sha256 === 'string' ? item.sha256.trim().toLowerCase() : '';
    if (expectedHex.length > 0) {
      const actualHex = String(actual).trim().toLowerCase();
      if (expectedHex !== actualHex) mismatched.push({ path: filePath, expected: expectedHex, actual: actualHex });
    }
  }
  return { ok: missing.length === 0 && mismatched.length === 0, missing, mismatched };
}

export function createPowerSaver(options = {}) {
  const {
    idleUnloadMs = POWER_THRESHOLDS_MS.IDLE_UNLOAD_MS,
    idleSleepMs = POWER_THRESHOLDS_MS.IDLE_SLEEP_MS,
    nowFn = Date.now,
  } = options && typeof options === 'object' ? options : {};
  if (typeof nowFn !== 'function') throw new TypeError('nowFn must be a function');
  if (typeof idleUnloadMs !== 'number' || !Number.isFinite(idleUnloadMs) || idleUnloadMs < 0) throw new RangeError('idleUnloadMs must be a non-negative finite number');
  if (typeof idleSleepMs !== 'number' || !Number.isFinite(idleSleepMs) || idleSleepMs < idleUnloadMs) throw new RangeError('idleSleepMs must be a finite number >= idleUnloadMs');

  function assertTimestamp(ts, label) {
    if (typeof ts !== 'number' || !Number.isFinite(ts)) {
      throw new RangeError(`${label} must be a finite number`);
    }
    return ts;
  }

  let lastActivityAt = assertTimestamp(nowFn(), 'nowFn()');
  let lastActivitySource = 'local';
  let activeStream = false;

  function recordActivity(source = 'local', at = nowFn()) {
    if (!ALLOWED_ACTIVITY_SOURCES.includes(source)) {
      throw new RangeError(`Unsupported activity source "${source}". Expected one of: ${ALLOWED_ACTIVITY_SOURCES.join(', ')}`);
    }
    const ts = assertTimestamp(at, 'at');
    lastActivityAt = ts;
    lastActivitySource = source;
    return { lastActivityAt, source: lastActivitySource };
  }

  function setActiveStream(isActive, at = nowFn()) {
    const ts = assertTimestamp(at, 'at');
    const next = Boolean(isActive);
    if (activeStream !== next) {
      activeStream = next;
      lastActivityAt = ts;
    }
    return activeStream;
  }

  function evaluate(now = nowFn()) {
    const ts = assertTimestamp(now, 'now');
    if (activeStream) return { stage: 'active', idleMs: 0, estimatedWatts: ESTIMATED_WATTS.active };
    const idleMs = Math.max(0, ts - lastActivityAt);
    if (idleMs >= idleSleepMs) return { stage: 'allow_sleep', idleMs, estimatedWatts: ESTIMATED_WATTS.allow_sleep };
    if (idleMs >= idleUnloadMs) return { stage: 'unload_model', idleMs, estimatedWatts: ESTIMATED_WATTS.unload_model };
    return { stage: 'active', idleMs, estimatedWatts: ESTIMATED_WATTS.active };
  }

  return {
    recordActivity,
    setActiveStream,
    evaluate,
    getState: () => ({ lastActivityAt, lastActivitySource, activeStream }),
  };
}
