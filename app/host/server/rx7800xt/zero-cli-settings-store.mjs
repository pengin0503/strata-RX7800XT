/**
 * Zero-CLI Desktop App Settings Store & GUI Patch Inspector for RX 7800 XT.
 *
 * Pure Node ESM with zero external npm dependencies.
 * Persists JSON cleanly via atomic temp-file + rename writes (matching optimized-presets-store.mjs).
 */
import fs from 'node:fs';
import { homedir } from 'node:os';
import { basename, dirname, extname, join, resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';

export const ZERO_CLI_SETTINGS_FILENAME = '.strata-rx7800xt-zero-cli.json';
export const ZERO_CLI_SETTINGS_SCHEMA_VERSION = 1;

const RE_UTF8_BOM = /^\uFEFF/;
const GZIP_MAGIC_BYTE_0 = 0x1f;
const GZIP_MAGIC_BYTE_1 = 0x8b;
const MAX_PATCH_HEADER_BYTES = 64 * 1024;
const MAX_GZIP_VALIDATE_BYTES = 32 * 1024 * 1024;

function expandHome(rawPath, homeDir = homedir()) {
  const trimmed = rawPath.trim();
  if (trimmed === '~') return homeDir;
  if (trimmed.startsWith('~/') || trimmed.startsWith('~\\')) {
    return join(homeDir, trimmed.slice(2));
  }
  return trimmed;
}

export function normalizeModelDir(dirPath, { homeDir = homedir() } = {}) {
  if (typeof dirPath !== 'string') {
    const err = new TypeError('Model directory path must be a non-empty string.');
    err.code = 'INVALID_MODEL_DIR';
    throw err;
  }
  const trimmed = dirPath.trim();
  if (!trimmed) {
    const err = new RangeError('Model directory path must not be empty.');
    err.code = 'INVALID_MODEL_DIR';
    throw err;
  }
  return resolve(expandHome(trimmed, homeDir));
}

function normalizeModelDirList(rawList, { homeDir = homedir() } = {}) {
  if (!Array.isArray(rawList)) return [];
  const seen = new Set();
  const normalized = [];
  for (const entry of rawList) {
    if (typeof entry !== 'string' || !entry.trim()) continue;
    const resolvedDir = resolve(expandHome(entry, homeDir));
    if (!seen.has(resolvedDir)) {
      seen.add(resolvedDir);
      normalized.push(resolvedDir);
    }
  }
  return normalized;
}

function normalizeIsoTimestamp(value) {
  if (typeof value !== 'string') return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function createDefaultState(now = new Date().toISOString()) {
  return {
    version: ZERO_CLI_SETTINGS_SCHEMA_VERSION,
    onboardingCompleted: false,
    onboardingCompletedAt: null,
    customModelDirs: [],
    autoStartLastModel: false,
    lastPatchApplied: null,
    updatedAt: now,
  };
}

function normalizeState(raw, { now = new Date().toISOString(), homeDir = homedir() } = {}) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return createDefaultState(now);
  }
  const onboardingCompleted = raw.onboardingCompleted === true;
  return {
    version: ZERO_CLI_SETTINGS_SCHEMA_VERSION,
    onboardingCompleted,
    onboardingCompletedAt: onboardingCompleted
      ? (normalizeIsoTimestamp(raw.onboardingCompletedAt) ?? now)
      : normalizeIsoTimestamp(raw.onboardingCompletedAt),
    customModelDirs: normalizeModelDirList(raw.customModelDirs, { homeDir }),
    autoStartLastModel: raw.autoStartLastModel === true,
    lastPatchApplied: normalizeIsoTimestamp(raw.lastPatchApplied),
    updatedAt: normalizeIsoTimestamp(raw.updatedAt) ?? now,
  };
}

export function resolveZeroCliSettingsPath({
  workspaceRoot = process.cwd(),
  filePath = null,
  env = process.env,
} = {}) {
  if (typeof filePath === 'string' && filePath.trim()) {
    return resolve(filePath.trim());
  }
  const envOverride = typeof env?.STRATA_RX7800XT_ZERO_CLI_SETTINGS_FILE === 'string'
    ? env.STRATA_RX7800XT_ZERO_CLI_SETTINGS_FILE.trim()
    : '';
  if (envOverride) {
    return resolve(envOverride);
  }
  const root = typeof workspaceRoot === 'string' && workspaceRoot.trim()
    ? resolve(workspaceRoot.trim())
    : process.cwd();
  return join(root, ZERO_CLI_SETTINGS_FILENAME);
}

function readSettingsFile(targetPath, { fsApi = fs, homeDir = homedir() } = {}) {
  const now = new Date().toISOString();
  try {
    if (!fsApi.existsSync(targetPath)) {
      return createDefaultState(now);
    }
    const rawFile = fsApi.readFileSync(targetPath, 'utf8');
    const rawText = rawFile.charCodeAt(0) === 0xfeff
      ? rawFile.replace(RE_UTF8_BOM, '')
      : rawFile;
    const parsed = JSON.parse(rawText);
    return normalizeState(parsed, { now, homeDir });
  } catch {
    return createDefaultState(now);
  }
}

function writeSettingsFileAtomic(targetPath, state, { fsApi = fs } = {}) {
  const resolvedPath = resolve(targetPath);
  fsApi.mkdirSync(dirname(resolvedPath), { recursive: true });
  const payload = {
    version: ZERO_CLI_SETTINGS_SCHEMA_VERSION,
    onboardingCompleted: Boolean(state.onboardingCompleted),
    onboardingCompletedAt: state.onboardingCompletedAt ?? null,
    customModelDirs: Array.isArray(state.customModelDirs) ? [...state.customModelDirs] : [],
    autoStartLastModel: Boolean(state.autoStartLastModel),
    lastPatchApplied: state.lastPatchApplied ?? null,
    updatedAt: state.updatedAt,
  };
  const tmpPath = `${resolvedPath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  try {
    fsApi.writeFileSync(tmpPath, `${JSON.stringify(payload, null, 2)}\n`, {
      encoding: 'utf8',
      mode: 0o600,
    });
    fsApi.renameSync(tmpPath, resolvedPath);
  } catch (err) {
    try {
      fsApi.rmSync(tmpPath, { force: true });
    } catch {
      // ignore temp cleanup failure
    }
    throw err;
  }
  return payload;
}

/**
 * Creates a persistent Zero-CLI settings store.
 *
 * @param {object} [options]
 * @param {string} [options.workspaceRoot]
 * @param {string|null} [options.filePath]
 * @param {Record<string, string|undefined>} [options.env]
 * @param {object} [options.fsApi]
 * @param {string} [options.homeDir]
 */
export function createZeroCliSettingsStore({
  workspaceRoot = process.cwd(),
  filePath = null,
  env = process.env,
  fsApi = fs,
  homeDir = homedir(),
} = {}) {
  const resolvedPath = resolveZeroCliSettingsPath({ workspaceRoot, filePath, env });

  function load() {
    return readSettingsFile(resolvedPath, { fsApi, homeDir });
  }

  function save(patch = {}) {
    if (!patch || typeof patch !== 'object' || Array.isArray(patch)) {
      const err = new TypeError('Settings patch must be a plain object.');
      err.code = 'INVALID_SETTINGS_PATCH';
      throw err;
    }
    const now = new Date().toISOString();
    const prev = readSettingsFile(resolvedPath, { fsApi, homeDir });
    const next = {
      version: ZERO_CLI_SETTINGS_SCHEMA_VERSION,
      onboardingCompleted: patch.onboardingCompleted !== undefined
        ? Boolean(patch.onboardingCompleted)
        : prev.onboardingCompleted,
      onboardingCompletedAt: patch.onboardingCompletedAt !== undefined
        ? normalizeIsoTimestamp(patch.onboardingCompletedAt)
        : prev.onboardingCompletedAt,
      customModelDirs: patch.customModelDirs !== undefined
        ? normalizeModelDirList(patch.customModelDirs, { homeDir })
        : [...prev.customModelDirs],
      autoStartLastModel: patch.autoStartLastModel !== undefined
        ? Boolean(patch.autoStartLastModel)
        : prev.autoStartLastModel,
      lastPatchApplied: patch.lastPatchApplied !== undefined
        ? normalizeIsoTimestamp(patch.lastPatchApplied)
        : prev.lastPatchApplied,
      updatedAt: now,
    };
    if (next.onboardingCompleted && !next.onboardingCompletedAt) {
      next.onboardingCompletedAt = now;
    }
    return writeSettingsFileAtomic(resolvedPath, next, { fsApi });
  }

  function addModelDir(dirPath) {
    const normalized = normalizeModelDir(dirPath, { homeDir });
    const prev = readSettingsFile(resolvedPath, { fsApi, homeDir });
    const seen = new Set(prev.customModelDirs);
    const nextDirs = [...prev.customModelDirs];
    if (!seen.has(normalized)) {
      nextDirs.push(normalized);
    }
    return writeSettingsFileAtomic(resolvedPath, {
      ...prev,
      customModelDirs: nextDirs,
      updatedAt: new Date().toISOString(),
    }, { fsApi });
  }

  function removeModelDir(dirPath) {
    const normalized = normalizeModelDir(dirPath, { homeDir });
    const prev = readSettingsFile(resolvedPath, { fsApi, homeDir });
    const nextDirs = prev.customModelDirs.filter((entry) => entry !== normalized);
    return writeSettingsFileAtomic(resolvedPath, {
      ...prev,
      customModelDirs: nextDirs,
      updatedAt: new Date().toISOString(),
    }, { fsApi });
  }

  function completeOnboarding() {
    const now = new Date().toISOString();
    const prev = readSettingsFile(resolvedPath, { fsApi, homeDir });
    return writeSettingsFileAtomic(resolvedPath, {
      ...prev,
      onboardingCompleted: true,
      onboardingCompletedAt: prev.onboardingCompletedAt ?? now,
      updatedAt: now,
    }, { fsApi });
  }

  function resetToSafeDefaults() {
    const next = createDefaultState(new Date().toISOString());
    return writeSettingsFileAtomic(resolvedPath, next, { fsApi });
  }

  return {
    filePath: resolvedPath,
    load,
    save,
    addModelDir,
    removeModelDir,
    completeOnboarding,
    resetToSafeDefaults,
  };
}

function readPrefixBytes(targetPath, maxBytes, fsApi) {
  if (
    typeof fsApi.openSync === 'function' &&
    typeof fsApi.readSync === 'function' &&
    typeof fsApi.closeSync === 'function'
  ) {
    const fd = fsApi.openSync(targetPath, 'r');
    try {
      const buf = Buffer.allocUnsafe(maxBytes);
      const bytesRead = fsApi.readSync(fd, buf, 0, maxBytes, 0);
      return buf.subarray(0, bytesRead);
    } finally {
      try {
        fsApi.closeSync(fd);
      } catch {
        // ignore close failure
      }
    }
  }
  const full = fsApi.readFileSync(targetPath);
  const buf = Buffer.isBuffer(full) ? full : Buffer.from(full);
  return buf.subarray(0, maxBytes);
}

function hasTextDiffHeader(text) {
  if (typeof text !== 'string' || !text) return false;
  const normalized = text.charCodeAt(0) === 0xfeff ? text.replace(RE_UTF8_BOM, '') : text;
  if (/^diff --git /m.test(normalized)) return true;
  if (/^Index: /m.test(normalized)) return true;
  if (/^--- .+\r?\n\+\+\+ .+/m.test(normalized)) return true;
  if (/^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@/m.test(normalized)) return true;
  if (/^diff -[a-zA-Z]+ /m.test(normalized)) return true;
  return false;
}

/**
 * Validates a `.patch.gz` or `.patch`/`.diff` file for GUI inspection before applying.
 *
 * @param {string} patchPath
 * @param {object} [options]
 * @param {object} [options.fsApi]
 * @returns {{ ok: boolean, format: 'gzip_patch'|'plain_patch'|'invalid', sizeBytes: number, fileName: string, messageJa: string }}
 */
export function inspectPatchFile(patchPath, { fsApi = fs } = {}) {
  if (typeof patchPath !== 'string' || !patchPath.trim()) {
    return {
      ok: false,
      format: 'invalid',
      sizeBytes: 0,
      fileName: '',
      messageJa: 'パッチファイルのパスが指定されていません。',
    };
  }

  const trimmed = patchPath.trim();
  const resolvedPath = resolve(trimmed);
  const fileName = basename(resolvedPath);
  const lowerName = fileName.toLowerCase();

  let stat;
  try {
    if (!fsApi.existsSync(resolvedPath)) {
      return {
        ok: false,
        format: 'invalid',
        sizeBytes: 0,
        fileName,
        messageJa: `ファイルが見つかりません: ${fileName}`,
      };
    }
    stat = fsApi.statSync(resolvedPath);
  } catch (err) {
    return {
      ok: false,
      format: 'invalid',
      sizeBytes: 0,
      fileName,
      messageJa: `ファイル情報を取得できませんでした: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  if (!stat || typeof stat.isFile !== 'function' || !stat.isFile()) {
    return {
      ok: false,
      format: 'invalid',
      sizeBytes: 0,
      fileName,
      messageJa: `通常のファイルではありません: ${fileName}`,
    };
  }

  const sizeBytes = typeof stat.size === 'number' && Number.isFinite(stat.size) ? stat.size : 0;
  if (sizeBytes <= 0) {
    return {
      ok: false,
      format: 'invalid',
      sizeBytes,
      fileName,
      messageJa: `ファイルが空です: ${fileName}`,
    };
  }

  let prefix;
  try {
    prefix = readPrefixBytes(resolvedPath, Math.min(sizeBytes, MAX_PATCH_HEADER_BYTES), fsApi);
  } catch (err) {
    return {
      ok: false,
      format: 'invalid',
      sizeBytes,
      fileName,
      messageJa: `ファイルを読み込めませんでした: ${err instanceof Error ? err.message : String(err)}`,
    };
  }

  const isGzipExt = lowerName.endsWith('.patch.gz') || lowerName.endsWith('.diff.gz');
  const hasGzipMagic = prefix.length >= 2 &&
    prefix[0] === GZIP_MAGIC_BYTE_0 &&
    prefix[1] === GZIP_MAGIC_BYTE_1;

  if (isGzipExt) {
    if (!hasGzipMagic) {
      return {
        ok: false,
        format: 'invalid',
        sizeBytes,
        fileName,
        messageJa: `gzipヘッダ (0x1f 0x8b) が見つかりません: ${fileName}`,
      };
    }
    // A two-byte magic check alone accepts truncated/corrupt uploads and tells
    // the GUI the patch is valid before `git apply` fails. Verify the gzip stream
    // (CRC32 + ISIZE trailer) and a text diff header within bounded memory.
    if (sizeBytes > MAX_GZIP_VALIDATE_BYTES) {
      return {
        ok: false,
        format: 'invalid',
        sizeBytes,
        fileName,
        messageJa: `gzipパッチが検証上限 (${MAX_GZIP_VALIDATE_BYTES} バイト) を超えています: ${fileName}`,
      };
    }
    try {
      const decompressed = gunzipSync(fsApi.readFileSync(resolvedPath), {
        maxOutputLength: MAX_GZIP_VALIDATE_BYTES,
      });
      if (!hasTextDiffHeader(decompressed.subarray(0, MAX_PATCH_HEADER_BYTES).toString('utf8'))) {
        return {
          ok: false,
          format: 'invalid',
          sizeBytes,
          fileName,
          messageJa: `gzip内のテキストdiffヘッダ (diff --git / --- / +++ / @@) が見つかりません: ${fileName}`,
        };
      }
    } catch {
      return {
        ok: false,
        format: 'invalid',
        sizeBytes,
        fileName,
        messageJa: `gzip圧縮パッチが破損しています: ${fileName}`,
      };
    }
    return {
      ok: true,
      format: 'gzip_patch',
      sizeBytes,
      fileName,
      messageJa: `有効なgzip圧縮パッチ (.patch.gz) です (${sizeBytes} バイト)。`,
    };
  }

  const ext = extname(lowerName);
  const isPlainExt = ext === '.patch' || ext === '.diff';
  if (isPlainExt) {
    const textPreview = prefix.toString('utf8');
    if (hasTextDiffHeader(textPreview)) {
      return {
        ok: true,
        format: 'plain_patch',
        sizeBytes,
        fileName,
        messageJa: `有効なテキストdiffパッチ (${ext}) です (${sizeBytes} バイト)。`,
      };
    }
    return {
      ok: false,
      format: 'invalid',
      sizeBytes,
      fileName,
      messageJa: `テキストdiffヘッダ (diff --git / --- / +++ / @@) が見つかりません: ${fileName}`,
    };
  }

  return {
    ok: false,
    format: 'invalid',
    sizeBytes,
    fileName,
    messageJa: `未対応のファイル形式です (.patch.gz / .patch / .diff を選択してください): ${fileName}`,
  };
}
