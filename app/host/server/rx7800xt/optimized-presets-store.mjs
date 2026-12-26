/**
 * RX 7800 XT (gfx1101, 16GB VRAM) 1-Click Optimized Presets Persistent Store.
 *
 * Persists the active preset selection, OS profile, model/PLE paths, effective runtime
 * config, and launch arguments using atomic JSON writes (matching optin-control.mjs).
 */
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { homedir } from 'node:os';
import {
  RX7800XT_OPTIMIZED_PRESETS,
  applyOptimizedPreset,
  getPresetLaunchArgs,
} from '../../src/lib/mixServeDesktopBridge.mjs';

export const LINUX_TTM_PINNED_CAP_NOTE =
  'Strata 0.2.36 caps pinned host allocations to 85% of Linux TTM pages_limit; keep STRATA_KV_FP8=0 invariant enabled.';

const RE_UTF8_BOM = /^\uFEFF/;
const DEFAULT_OS_PROFILE = 'ubuntu_2404_headless';

export function resolveOptimizedPresetsStorePath(env = process.env) {
  const override = typeof env?.STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE === 'string'
    ? env.STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE.trim()
    : '';
  if (override) return resolve(override);
  return join(homedir(), '.config', 'strata', 'rx7800xt-optimized-presets.json');
}

function shellQuoteArg(arg) {
  const str = String(arg);
  if (/^[A-Za-z0-9_./:@=-]+$/.test(str)) {
    return str;
  }
  return `"${str.replace(/(["\\$`])/g, '\\$1')}"`;
}

function normalizePlainObject(value) {
  return value && typeof value === 'object' && !Array.isArray(value) ? { ...value } : {};
}

function defaultState() {
  return {
    version: 1,
    activePresetId: null,
    osProfile: DEFAULT_OS_PROFILE,
    paths: {},
    lastAppliedAt: null,
    effectiveConfig: null,
    launchArgs: [],
    linuxTtmPinnedCapNote: LINUX_TTM_PINNED_CAP_NOTE,
  };
}

function readStateFile(targetPath) {
  if (typeof targetPath !== 'string' || !targetPath.trim()) {
    return defaultState();
  }
  try {
    if (!existsSync(targetPath)) {
      return defaultState();
    }
    const rawFile = readFileSync(targetPath, 'utf8');
    const rawText = rawFile.charCodeAt(0) === 0xFEFF ? rawFile.replace(RE_UTF8_BOM, '') : rawFile;
    const parsed = JSON.parse(rawText);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return defaultState();
    }
    return {
      version: 1,
      activePresetId: typeof parsed.activePresetId === 'string' && parsed.activePresetId.trim()
        ? parsed.activePresetId.trim()
        : null,
      osProfile: typeof parsed.osProfile === 'string' && parsed.osProfile.trim()
        ? parsed.osProfile.trim()
        : DEFAULT_OS_PROFILE,
      paths: normalizePlainObject(parsed.paths),
      lastAppliedAt: typeof parsed.lastAppliedAt === 'string' && parsed.lastAppliedAt.trim()
        ? parsed.lastAppliedAt.trim()
        : null,
      effectiveConfig: parsed.effectiveConfig && typeof parsed.effectiveConfig === 'object' && !Array.isArray(parsed.effectiveConfig)
        ? { ...parsed.effectiveConfig }
        : null,
      launchArgs: Array.isArray(parsed.launchArgs) ? parsed.launchArgs.map(String) : [],
      linuxTtmPinnedCapNote: typeof parsed.linuxTtmPinnedCapNote === 'string' && parsed.linuxTtmPinnedCapNote.trim()
        ? parsed.linuxTtmPinnedCapNote
        : LINUX_TTM_PINNED_CAP_NOTE,
    };
  } catch {
    return defaultState();
  }
}

function writeStateFileAtomic(targetPath, state) {
  if (typeof targetPath !== 'string' || !targetPath.trim()) {
    throw new Error('Invalid optimized presets store path.');
  }
  const resolvedPath = resolve(targetPath);
  mkdirSync(dirname(resolvedPath), { recursive: true });
  const payload = {
    version: 1,
    activePresetId: state.activePresetId,
    osProfile: state.osProfile,
    paths: state.paths,
    lastAppliedAt: state.lastAppliedAt,
    effectiveConfig: state.effectiveConfig,
    launchArgs: state.launchArgs,
    linuxTtmPinnedCapNote: state.linuxTtmPinnedCapNote,
  };
  const tmpPath = `${resolvedPath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  try {
    writeFileSync(tmpPath, JSON.stringify(payload, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
    renameSync(tmpPath, resolvedPath);
  } catch (err) {
    try { rmSync(tmpPath, { force: true }); } catch { /* ignore */ }
    throw err;
  }
  return payload;
}

function validatePresetId(presetId, presets) {
  const key = typeof presetId === 'string' ? presetId.trim() : '';
  const allowedPresets = Object.keys(presets || {});
  if (!key || !Object.prototype.hasOwnProperty.call(presets || {}, key)) {
    const err = new RangeError(
      `Unknown RX 7800 XT optimized preset '${presetId}' (expected one of: ${allowedPresets.join(', ')})`,
    );
    err.code = 'INVALID_PRESET';
    err.allowedPresets = allowedPresets;
    throw err;
  }
  return key;
}

export function createOptimizedPresetsStore({
  statePath = resolveOptimizedPresetsStorePath(),
  getPresets = () => RX7800XT_OPTIMIZED_PRESETS,
  applyPresetFn = applyOptimizedPreset,
  getLaunchArgsFn = getPresetLaunchArgs,
} = {}) {
  const resolvedStatePath = typeof statePath === 'string' && statePath.trim()
    ? resolve(statePath)
    : resolveOptimizedPresetsStorePath();

  function getStatus() {
    const presets = getPresets();
    const state = readStateFile(resolvedStatePath);
    return {
      statePath: resolvedStatePath,
      presets,
      activePresetId: state.activePresetId,
      osProfile: state.osProfile,
      paths: state.paths,
      lastAppliedAt: state.lastAppliedAt,
      effectiveConfig: state.effectiveConfig,
      launchArgs: state.launchArgs,
      linuxTtmPinnedCapNote: state.linuxTtmPinnedCapNote,
    };
  }

  function applyPreset({
    presetId,
    osProfile,
    paths,
    currentConfig,
  } = {}) {
    const presets = getPresets();
    const validPresetId = validatePresetId(presetId, presets);
    const prev = readStateFile(resolvedStatePath);
    const baseConfig = normalizePlainObject(currentConfig);
    const resolvedOsProfile =
      typeof osProfile === 'string' && osProfile.trim()
        ? osProfile.trim()
        : (typeof baseConfig.osProfile === 'string' && baseConfig.osProfile.trim()
          ? baseConfig.osProfile.trim()
          : prev.osProfile);
    const resolvedPaths = paths !== undefined ? normalizePlainObject(paths) : { ...prev.paths };

    const effectiveConfig = applyPresetFn(
      { ...baseConfig, osProfile: resolvedOsProfile },
      validPresetId,
    );
    const launchArgs = getLaunchArgsFn(validPresetId, {
      ...resolvedPaths,
      osProfile: resolvedOsProfile,
    });
    const lastAppliedAt = new Date().toISOString();

    const nextState = writeStateFileAtomic(resolvedStatePath, {
      activePresetId: validPresetId,
      osProfile: resolvedOsProfile,
      paths: resolvedPaths,
      lastAppliedAt,
      effectiveConfig,
      launchArgs,
      linuxTtmPinnedCapNote: LINUX_TTM_PINNED_CAP_NOTE,
    });

    return {
      statePath: resolvedStatePath,
      presets,
      activePresetId: nextState.activePresetId,
      osProfile: nextState.osProfile,
      paths: nextState.paths,
      lastAppliedAt: nextState.lastAppliedAt,
      effectiveConfig: nextState.effectiveConfig,
      launchArgs: nextState.launchArgs,
      linuxTtmPinnedCapNote: nextState.linuxTtmPinnedCapNote,
    };
  }

  function previewCli({
    presetId,
    osProfile,
    paths,
  } = {}) {
    const presets = getPresets();
    const validPresetId = validatePresetId(presetId, presets);
    const prev = readStateFile(resolvedStatePath);
    const resolvedOsProfile =
      typeof osProfile === 'string' && osProfile.trim()
        ? osProfile.trim()
        : prev.osProfile;
    const resolvedPaths = paths !== undefined ? normalizePlainObject(paths) : { ...prev.paths };
    const args = getLaunchArgsFn(validPresetId, {
      ...resolvedPaths,
      osProfile: resolvedOsProfile,
    });
    const commandLine = args.map(shellQuoteArg).join(' ');

    return {
      presetId: validPresetId,
      osProfile: resolvedOsProfile,
      paths: resolvedPaths,
      args,
      commandLine,
      linuxTtmPinnedCapNote: LINUX_TTM_PINNED_CAP_NOTE,
    };
  }

  return {
    getStatus,
    applyPreset,
    previewCli,
  };
}
