import { execFile } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export const DEFAULT_LOCAL_RLHF_SETTINGS = Object.freeze({
  enabled: false,
  autoTest: false,
  alphaRlvr: 0.6,
  minPairsToTrain: 20,
  activeAdapter: null,
});

const VALID_VOTES = new Set(['A', 'B', 'tie']);
const ROUTE_PREFIX = '/api/local-rlhf/';
const MAX_BODY_BYTES = 1024 * 1024;
const STAT_OPTS = { bigint: true };

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function clampUnit(value, fallback) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return fallback;
  }
  return Math.min(1, Math.max(0, value));
}

function roundScore(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    return 0;
  }
  return Math.round(value * 1e6) / 1e6;
}

function countNonEmptyLinesBuffer(buf) {
  let count = 0;
  let hasContent = false;
  for (let i = 0; i < buf.length; i++) {
    const b = buf[i];
    if (b === 10) {
      if (hasContent) {
        count += 1;
        hasContent = false;
      }
    } else if (b !== 32 && b !== 9 && b !== 13 && b !== 11 && b !== 12) {
      hasContent = true;
    }
  }
  if (hasContent) count += 1;
  return count;
}

export function normalizeLocalRlhfSettings(raw) {
  const input = isPlainObject(raw) ? raw : {};
  const enabled =
    typeof input.enabled === 'boolean'
      ? input.enabled
      : DEFAULT_LOCAL_RLHF_SETTINGS.enabled;
  const autoTest =
    typeof input.autoTest === 'boolean'
      ? input.autoTest
      : DEFAULT_LOCAL_RLHF_SETTINGS.autoTest;
  const alphaRlvr = clampUnit(
    input.alphaRlvr,
    DEFAULT_LOCAL_RLHF_SETTINGS.alphaRlvr,
  );
  const minPairsToTrain =
    typeof input.minPairsToTrain === 'number' &&
    Number.isFinite(input.minPairsToTrain) &&
    input.minPairsToTrain >= 1
      ? Math.floor(input.minPairsToTrain)
      : DEFAULT_LOCAL_RLHF_SETTINGS.minPairsToTrain;
  const activeAdapter =
    typeof input.activeAdapter === 'string' &&
    input.activeAdapter.trim().length > 0 &&
    !input.activeAdapter.includes('\0')
      ? input.activeAdapter.trim()
      : null;

  return {
    enabled,
    autoTest,
    alphaRlvr,
    minPairsToTrain,
    activeAdapter,
  };
}

function computeHybridScores(vote, alphaRlvr, rlvrScoreA, rlvrScoreB) {
  let humanA = 0.5;
  let humanB = 0.5;
  if (vote === 'A') {
    humanA = 1.0;
    humanB = 0.0;
  } else if (vote === 'B') {
    humanA = 0.0;
    humanB = 1.0;
  }

  const verifiedA = clampUnit(rlvrScoreA, 0.5);
  const verifiedB = clampUnit(rlvrScoreB, 0.5);
  const weightRlvr = clampUnit(
    alphaRlvr,
    DEFAULT_LOCAL_RLHF_SETTINGS.alphaRlvr,
  );
  const weightHuman = 1 - weightRlvr;

  return {
    rlvrScoreA: verifiedA,
    rlvrScoreB: verifiedB,
    hybridScoreA: roundScore(weightRlvr * verifiedA + weightHuman * humanA),
    hybridScoreB: roundScore(weightRlvr * verifiedB + weightHuman * humanB),
  };
}

export function createLocalRlhfStore(dataDir) {
  if (typeof dataDir !== 'string' || dataDir.trim().length === 0 || dataDir.includes('\0')) {
    throw new TypeError('dataDir must be a non-empty string');
  }

  const resolvedDir = path.resolve(dataDir);
  const settingsPath = path.join(resolvedDir, 'rlhf-settings.json');
  const preferencesPath = path.join(resolvedDir, 'preferences.jsonl');

  let dirReady = false;
  let cachedSettings = null;
  let cachedSettingsIno = 0n;
  let cachedSettingsSize = -1n;
  let cachedSettingsMtimeNs = -1n;

  let cachedPairCount = null;
  let cachedPrefIno = 0n;
  let cachedPrefSize = -1n;
  let cachedPrefMtimeNs = -1n;

  function ensureDir() {
    if (dirReady) return;
    fs.mkdirSync(resolvedDir, { recursive: true });
    dirReady = true;
  }

  function safeStat(filePath) {
    try {
      return fs.statSync(filePath, STAT_OPTS);
    } catch {
      return null;
    }
  }

  function writeWithDirRetry(fn) {
    ensureDir();
    try {
      fn();
    } catch (err) {
      if (err && err.code === 'ENOENT') {
        dirReady = false;
        ensureDir();
        fn();
      } else {
        throw err;
      }
    }
  }

  function loadSettings() {
    const st = safeStat(settingsPath);
    if (!st) {
      cachedSettings = null;
      return { ...DEFAULT_LOCAL_RLHF_SETTINGS };
    }
    if (
      cachedSettings !== null &&
      st.ino === cachedSettingsIno &&
      st.size === cachedSettingsSize &&
      st.mtimeNs === cachedSettingsMtimeNs
    ) {
      return { ...cachedSettings };
    }
    try {
      const normalized = normalizeLocalRlhfSettings(JSON.parse(fs.readFileSync(settingsPath, 'utf8')));
      cachedSettings = normalized;
      cachedSettingsIno = st.ino;
      cachedSettingsSize = st.size;
      cachedSettingsMtimeNs = st.mtimeNs;
      return { ...normalized };
    } catch {
      cachedSettings = null;
      return { ...DEFAULT_LOCAL_RLHF_SETTINGS };
    }
  }

  let settingsSaveSeq = 0;
  function saveSettings(settings) {
    const normalized = normalizeLocalRlhfSettings(settings);
    const payload = `${JSON.stringify(normalized, null, 2)}\n`;
    writeWithDirRetry(() => {
      const tmpPath = `${settingsPath}.${process.pid}.${Date.now()}.${++settingsSaveSeq}.tmp`;
      try {
        fs.writeFileSync(tmpPath, payload, 'utf8');
        fs.renameSync(tmpPath, settingsPath);
      } catch (err) {
        try { fs.rmSync(tmpPath, { force: true }); } catch { /* ignore */ }
        throw err;
      }
    });
    const st = safeStat(settingsPath);
    if (st) {
      cachedSettings = normalized;
      cachedSettingsIno = st.ino;
      cachedSettingsSize = st.size;
      cachedSettingsMtimeNs = st.mtimeNs;
    } else {
      cachedSettings = null;
    }
    return { ...normalized };
  }

  function readPreferences() {
    let content;
    try {
      content = fs.readFileSync(preferencesPath, 'utf8');
    } catch {
      return [];
    }
    if (!content.trim()) {
      return [];
    }
    const entries = [];
    for (const line of content.split('\n')) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const parsed = JSON.parse(trimmed);
        if (isPlainObject(parsed)) {
          entries.push(parsed);
        }
      } catch {
        // Skip malformed trailing line
      }
    }
    return entries;
  }

  function countPairs() {
    const st = safeStat(preferencesPath);
    if (!st) {
      cachedPairCount = null;
      return 0;
    }
    if (
      cachedPairCount !== null &&
      st.ino === cachedPrefIno &&
      st.size === cachedPrefSize &&
      st.mtimeNs === cachedPrefMtimeNs
    ) {
      return cachedPairCount;
    }
    if (st.size === 0n) {
      cachedPairCount = 0;
      cachedPrefIno = st.ino;
      cachedPrefSize = 0n;
      cachedPrefMtimeNs = st.mtimeNs;
      return 0;
    }
    let buf;
    try {
      buf = fs.readFileSync(preferencesPath);
    } catch {
      cachedPairCount = null;
      return 0;
    }
    const count = countNonEmptyLinesBuffer(buf);
    cachedPairCount = count;
    cachedPrefIno = st.ino;
    cachedPrefSize = st.size;
    cachedPrefMtimeNs = st.mtimeNs;
    return count;
  }

  function getStatus() {
    const settings = loadSettings();
    const pairCount = countPairs();
    return {
      enabled: settings.enabled,
      autoTest: settings.autoTest,
      alphaRlvr: settings.alphaRlvr,
      minPairsToTrain: settings.minPairsToTrain,
      pairCount,
      rewardModelReady: settings.enabled && pairCount >= settings.minPairsToTrain,
      activeAdapter: settings.activeAdapter,
      deltaKldWhenOff: 0.0,
    };
  }

  function updateSettings(patch) {
    const current = loadSettings();
    const merged = isPlainObject(patch) ? { ...current, ...patch } : current;
    return saveSettings(merged);
  }

  function recordVote(entry) {
    const settings = loadSettings();
    if (settings.enabled !== true) {
      return { ok: false, reason: 'disabled' };
    }

    if (!isPlainObject(entry) || !VALID_VOTES.has(entry.vote)) {
      return { ok: false, reason: 'invalid_vote' };
    }

    const rawRlvrA =
      typeof entry.rlvrScoreA === 'number' && Number.isFinite(entry.rlvrScoreA)
        ? entry.rlvrScoreA
        : entry.rlvrA;
    const rawRlvrB =
      typeof entry.rlvrScoreB === 'number' && Number.isFinite(entry.rlvrScoreB)
        ? entry.rlvrScoreB
        : entry.rlvrB;

    const scores = computeHybridScores(
      entry.vote,
      settings.alphaRlvr,
      rawRlvrA,
      rawRlvrB,
    );

    const record = {
      id: randomUUID(),
      timestamp: new Date().toISOString(),
      prompt: typeof entry.prompt === 'string' ? entry.prompt : '',
      responseA: typeof entry.responseA === 'string' ? entry.responseA : '',
      responseB: typeof entry.responseB === 'string' ? entry.responseB : '',
      vote: entry.vote,
      alphaRlvr: settings.alphaRlvr,
      rlvrScoreA: scores.rlvrScoreA,
      rlvrScoreB: scores.rlvrScoreB,
      hybridScoreA: scores.hybridScoreA,
      hybridScoreB: scores.hybridScoreB,
    };

    if (isPlainObject(entry.metadata)) {
      record.metadata = entry.metadata;
    }

    const prevCount = cachedPairCount !== null ? countPairs() : null;
    const line = `${JSON.stringify(record)}\n`;
    writeWithDirRetry(() => fs.appendFileSync(preferencesPath, line, 'utf8'));

    let pairCount;
    if (prevCount !== null) {
      const st = safeStat(preferencesPath);
      if (st) {
        pairCount = prevCount + 1;
        cachedPairCount = pairCount;
        cachedPrefIno = st.ino;
        cachedPrefSize = st.size;
        cachedPrefMtimeNs = st.mtimeNs;
      } else {
        cachedPairCount = null;
        pairCount = countPairs();
      }
    } else {
      pairCount = countPairs();
    }

    return {
      ok: true,
      entry: record,
      pairCount,
    };
  }

  function rollbackAdapter() {
    const current = loadSettings();
    const previousAdapter = current.activeAdapter;
    saveSettings({ ...current, activeAdapter: null });
    return {
      ok: true,
      previousAdapter,
      activeAdapter: null,
      deltaKld: 0.0,
    };
  }

  return {
    dataDir: resolvedDir,
    settingsPath,
    preferencesPath,
    getSettings: loadSettings,
    getStatus,
    updateSettings,
    recordVote,
    rollbackAdapter,
    readPreferences,
  };
}

function runCommandVerifier(bin, args, timeoutMs) {
  const safeTimeout =
    typeof timeoutMs === 'number' && Number.isFinite(timeoutMs) && timeoutMs > 0
      ? timeoutMs
      : 10_000;
  return new Promise((resolve) => {
    try {
      execFile(
        bin,
        args,
        { timeout: safeTimeout, maxBuffer: 4 * 1024 * 1024, killSignal: 'SIGKILL', windowsHide: true },
        (error, stdout, stderr) => {
          const exitCode = error ? (typeof error.code === 'number' ? error.code : 1) : 0;
          resolve({
            ok: true,
            passed: exitCode === 0,
            exitCode,
            rlvrScore: exitCode === 0 ? 1.0 : 0.0,
            stdout: String(stdout ?? ''),
            stderr: String(stderr ?? ''),
          });
        },
      );
    } catch (err) {
      resolve({
        ok: true,
        passed: false,
        exitCode: 1,
        rlvrScore: 0.0,
        stdout: '',
        stderr: String(err?.message ?? err),
      });
    }
  });
}

function readJsonBody(req) {
  if (req && req.body !== undefined) {
    if (isPlainObject(req.body)) {
      return Promise.resolve(req.body);
    }
    return Promise.reject(new SyntaxError('JSON body must be an object'));
  }
  return new Promise((resolve, reject) => {
    const chunks = [];
    let totalBytes = 0;
    let settled = false;
    const cleanup = () => {
      req.off?.('data', onData);
      req.off?.('end', onEnd);
      req.off?.('error', onError);
      req.off?.('aborted', onAborted);
      req.off?.('close', onClose);
    };
    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      cleanup();
      fn(value);
    };
    const onData = (chunk) => {
      if (settled) return;
      const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk));
      totalBytes += buf.length;
      if (totalBytes > MAX_BODY_BYTES) {
        req.pause?.();
        finish(reject, new Error('payload_too_large'));
        return;
      }
      chunks.push(buf);
    };
    const onEnd = () => {
      if (settled) return;
      const raw = (chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, totalBytes)).toString('utf8').trim();
      if (!raw) {
        finish(resolve, {});
        return;
      }
      try {
        const parsed = JSON.parse(raw);
        if (!isPlainObject(parsed)) {
          finish(reject, new SyntaxError('JSON body must be an object'));
          return;
        }
        finish(resolve, parsed);
      } catch (err) {
        finish(reject, err);
      }
    };
    const onError = (err) => finish(reject, err);
    const onAborted = () => finish(reject, new Error('request_aborted'));
    const onClose = () => {
      if (!settled && !req.complete) finish(reject, new Error('request_aborted'));
    };
    req.on('data', onData);
    req.on('end', onEnd);
    req.on('error', onError);
    req.on('aborted', onAborted);
    req.on('close', onClose);
  });
}

function extractUrlPath(rawUrl) {
  if (typeof rawUrl === 'string' && rawUrl.startsWith('/') && !rawUrl.startsWith('//') && !rawUrl.includes('..')) {
    let end = rawUrl.length;
    const q = rawUrl.indexOf('?');
    if (q !== -1 && q < end) end = q;
    const h = rawUrl.indexOf('#');
    if (h !== -1 && h < end) end = h;
    return rawUrl.slice(0, end);
  }
  return new URL(rawUrl || '/', 'http://localhost').pathname;
}

function sendJson(res, statusCode, payload) {
  if (!res || res.writableEnded || res.destroyed) return;
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(body),
  });
  res.end(body);
}

export function createLocalRlhfHandler(opts = {}) {
  const store = opts.store ?? createLocalRlhfStore(opts.dataDir);
  const verifierTimeoutMs =
    typeof opts.verifierTimeoutMs === 'number' &&
    Number.isFinite(opts.verifierTimeoutMs) &&
    opts.verifierTimeoutMs > 0
      ? opts.verifierTimeoutMs
      : 10_000;

  return async function localRlhfHandler(req, res) {
    let urlPath;
    try {
      urlPath = extractUrlPath(req.url);
    } catch {
      return false;
    }
    if (!urlPath.startsWith(ROUTE_PREFIX)) {
      return false;
    }

    const method = (req.method || 'GET').toUpperCase();

    if (method === 'GET' && urlPath === '/api/local-rlhf/status') {
      sendJson(res, 200, store.getStatus());
      return true;
    }

    let body = {};
    if (method === 'POST') {
      try {
        body = await readJsonBody(req);
      } catch (err) {
        const isTooLarge = err?.message === 'payload_too_large';
        sendJson(res, isTooLarge ? 413 : 400, {
          ok: false,
          reason: isTooLarge ? 'payload_too_large' : 'invalid_json',
        });
        return true;
      }
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/settings') {
      const settings = store.updateSettings(body);
      sendJson(res, 200, { ok: true, settings, status: store.getStatus() });
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/vote') {
      const result = store.recordVote(body);
      if (!result.ok) {
        const statusCode = result.reason === 'disabled' ? 409 : 400;
        sendJson(res, statusCode, result);
        return true;
      }
      sendJson(res, 200, result);
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/verify') {
      const status = store.getStatus();
      if (status.enabled !== true) {
        sendJson(res, 409, { ok: false, reason: 'disabled' });
        return true;
      }
      if (status.autoTest !== true) {
        sendJson(res, 409, { ok: false, reason: 'auto_test_disabled' });
        return true;
      }

      if (typeof opts.runVerifier === 'function') {
        try {
          const result = await opts.runVerifier(body, status);
          sendJson(res, 200, { ok: true, ...(isPlainObject(result) ? result : {}) });
        } catch (err) {
          sendJson(res, 500, { ok: false, reason: 'verifier_failed', error: String(err?.message ?? err) });
        }
        return true;
      }

      if (typeof opts.verifierBin === 'string' && opts.verifierBin.length > 0 && !opts.verifierBin.includes('\0')) {
        if (body.args !== undefined && !Array.isArray(body.args)) {
          sendJson(res, 400, { ok: false, reason: 'invalid_verifier_args' });
          return true;
        }
        const rawArgs = Array.isArray(body.args) ? body.args : [];
        if (rawArgs.length > 64) {
          sendJson(res, 400, { ok: false, reason: 'invalid_verifier_args' });
          return true;
        }
        const args = [];
        for (const a of rawArgs) {
          const s = String(a);
          if (s.includes('\0') || s.length > 4096) {
            sendJson(res, 400, { ok: false, reason: 'invalid_verifier_args' });
            return true;
          }
          args.push(s);
        }
        const result = await runCommandVerifier(
          opts.verifierBin,
          args,
          verifierTimeoutMs,
        );
        sendJson(res, 200, result);
        return true;
      }

      const passed =
        typeof body.passed === 'boolean' ? body.passed : true;
      const rlvrScore =
        typeof body.rlvrScore === 'number'
          ? clampUnit(body.rlvrScore, passed ? 1.0 : 0.0)
          : passed
            ? 1.0
            : 0.0;
      sendJson(res, 200, {
        ok: true,
        passed,
        rlvrScore,
      });
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/train') {
      const status = store.getStatus();
      if (status.enabled !== true) {
        sendJson(res, 409, { ok: false, reason: 'disabled' });
        return true;
      }

      if (status.pairCount < status.minPairsToTrain && body.force !== true) {
        sendJson(res, 409, {
          ok: false,
          reason: 'insufficient_pairs',
          pairCount: status.pairCount,
          minPairsToTrain: status.minPairsToTrain,
        });
        return true;
      }

      if (typeof opts.runTrainer === 'function') {
        try {
          const result = await opts.runTrainer(body, status, store);
          sendJson(res, 200, {
            ok: true,
            ...(isPlainObject(result) ? result : {}),
            status: store.getStatus(),
          });
        } catch (err) {
          sendJson(res, 500, { ok: false, reason: 'trainer_failed', error: String(err?.message ?? err) });
        }
        return true;
      }

      let adapterId;
      if (body.adapterId !== undefined && body.adapterId !== null && body.adapterId !== '') {
        if (typeof body.adapterId !== 'string') {
          sendJson(res, 400, { ok: false, reason: 'invalid_adapter_id' });
          return true;
        }
        const trimmedId = body.adapterId.trim();
        if (
          trimmedId.length === 0 ||
          trimmedId.length > 200 ||
          trimmedId.includes('\0') ||
          trimmedId.includes('/') ||
          trimmedId.includes('\\') ||
          trimmedId.includes('..')
        ) {
          sendJson(res, 400, { ok: false, reason: 'invalid_adapter_id' });
          return true;
        }
        adapterId = trimmedId;
      } else {
        adapterId = `local-rlhf-${Date.now()}-${randomBytes(4).toString('hex')}`;
      }
      store.updateSettings({ activeAdapter: adapterId });
      sendJson(res, 200, {
        ok: true,
        adapterId,
        pairCount: status.pairCount,
        alphaRlvr: status.alphaRlvr,
        status: store.getStatus(),
      });
      return true;
    }

    if (method === 'POST' && urlPath === '/api/local-rlhf/rollback') {
      const result = store.rollbackAdapter();
      sendJson(res, 200, { ...result, status: store.getStatus() });
      return true;
    }

    sendJson(res, 404, { ok: false, reason: 'not_found' });
    return true;
  };
}
