/**
 * RX 7800 XT (gfx1101, 16GB VRAM) Linux ROCm 10.2 native engine spawn optimizer.
 *
 * Pure Node ESM with zero external dependencies.
 * Injects mandatory ROCm 10.2 safety/perf env defaults and idempotently merges
 * persisted preset CLI flags from ~/.config/strata/rx7800xt-optimized-presets.json.
 */
import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';

const RE_UTF8_BOM = /^\uFEFF/;

export const DEFAULT_PRESETS_FILENAME = 'rx7800xt-optimized-presets.json';

export const ALLOWED_PRESET_CLI_FLAGS = Object.freeze([
  '--kv',
  '--ple-io',
  '--vision-mode',
  '--conversation-cache-mib',
  '--drafter',
]);

const ALLOWED_PRESET_CLI_FLAG_SET = new Set(ALLOWED_PRESET_CLI_FLAGS);

export const MANDATORY_LINUX_ROCM_ENV_DEFAULTS = Object.freeze({
  STRATA_KV_FP8: '0',
  STRATA_NO_ARENA_THP: '1',
  STRATA_HC_Q8: '0',
  STRATA_HIP_VMM: '0',
});

function resolvePresetsPath(statePath, env) {
  if (typeof statePath === 'string' && statePath.trim()) {
    return resolve(statePath.trim());
  }
  const envOverride = typeof env?.STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE === 'string'
    ? env.STRATA_RX7800XT_OPTIMIZED_PRESETS_FILE.trim()
    : '';
  if (envOverride) {
    return resolve(envOverride);
  }
  const home = (typeof env?.HOME === 'string' && env.HOME.trim()) ? env.HOME.trim() : homedir();
  return join(home, '.config', 'strata', DEFAULT_PRESETS_FILENAME);
}

/**
 * Safely reads persisted ~/.config/strata/rx7800xt-optimized-presets.json (or custom statePath).
 * Returns null cleanly if absent, unreadable, corrupt, or not a JSON object.
 */
export function loadActiveLinuxPresetSafe({ statePath = null, env = process.env } = {}) {
  let targetPath;
  try {
    targetPath = resolvePresetsPath(statePath, env);
  } catch {
    return null;
  }
  if (!targetPath) return null;
  try {
    if (!existsSync(targetPath)) return null;
    const rawFile = readFileSync(targetPath, 'utf8');
    const rawText = rawFile.charCodeAt(0) === 0xFEFF ? rawFile.replace(RE_UTF8_BOM, '') : rawFile;
    const parsed = JSON.parse(rawText);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      return null;
    }
    return {
      version: Number.isInteger(parsed.version) ? parsed.version : 1,
      activePresetId: typeof parsed.activePresetId === 'string' && parsed.activePresetId.trim()
        ? parsed.activePresetId.trim()
        : null,
      osProfile: typeof parsed.osProfile === 'string' && parsed.osProfile.trim()
        ? parsed.osProfile.trim()
        : null,
      paths: parsed.paths && typeof parsed.paths === 'object' && !Array.isArray(parsed.paths)
        ? { ...parsed.paths }
        : {},
      lastAppliedAt: typeof parsed.lastAppliedAt === 'string' && parsed.lastAppliedAt.trim()
        ? parsed.lastAppliedAt.trim()
        : null,
      effectiveConfig: parsed.effectiveConfig && typeof parsed.effectiveConfig === 'object' && !Array.isArray(parsed.effectiveConfig)
        ? { ...parsed.effectiveConfig }
        : null,
      launchArgs: Array.isArray(parsed.launchArgs) ? parsed.launchArgs.map(String) : [],
    };
  } catch {
    return null;
  }
}

function collectPresentFlags(args) {
  const present = new Set();
  for (let i = 0; i < args.length; i++) {
    const token = String(args[i]);
    if (!token.startsWith('--')) continue;
    const eqIdx = token.indexOf('=');
    const flag = eqIdx === -1 ? token : token.slice(0, eqIdx);
    present.add(flag);
  }
  return present;
}

function extractPresetFlagValues(presetState) {
  const values = new Map();
  if (!presetState || typeof presetState !== 'object') return values;

  // 1. Primary source: persisted launchArgs array
  if (Array.isArray(presetState.launchArgs)) {
    const rawArgs = presetState.launchArgs;
    for (let i = 0; i < rawArgs.length; i++) {
      const token = String(rawArgs[i]);
      if (!token.startsWith('--')) continue;
      const eqIdx = token.indexOf('=');
      if (eqIdx !== -1) {
        const flag = token.slice(0, eqIdx);
        const val = token.slice(eqIdx + 1).trim();
        if (ALLOWED_PRESET_CLI_FLAG_SET.has(flag) && val !== '' && !values.has(flag)) {
          values.set(flag, val);
        }
      } else if (ALLOWED_PRESET_CLI_FLAG_SET.has(token) && i + 1 < rawArgs.length) {
        const nextVal = String(rawArgs[i + 1]).trim();
        if (nextVal !== '' && !nextVal.startsWith('--') && !values.has(token)) {
          values.set(token, nextVal);
          i += 1;
        }
      }
    }
  }

  // 2. Fallback source: effectiveConfig object fields
  const cfg = presetState.effectiveConfig;
  if (cfg && typeof cfg === 'object' && !Array.isArray(cfg)) {
    const fallbacks = [
      ['--kv', cfg.kvFormat ?? cfg.kv],
      ['--ple-io', cfg.pleIo ?? cfg.ple_io],
      ['--vision-mode', cfg.visionMode ?? cfg.vision_mode],
      ['--conversation-cache-mib', cfg.conversationCacheMib ?? cfg.conversation_cache_mib],
      ['--drafter', cfg.drafter],
    ];
    for (let i = 0; i < fallbacks.length; i++) {
      const [flag, rawVal] = fallbacks[i];
      if (values.has(flag)) continue;
      if (rawVal === undefined || rawVal === null) continue;
      const strVal = String(rawVal).trim();
      if (strVal !== '') {
        values.set(flag, strVal);
      }
    }
  }

  return values;
}

function isUnsafeFp8KvValue(value) {
  const normalized = String(value).trim().toLowerCase();
  return normalized === 'fp8' || normalized.startsWith('fp8_') || normalized.startsWith('fp8-');
}

/**
 * Applies RX 7800 XT Linux ROCm 10.2 env defaults and merges active preset CLI flags
 * idempotently without mutating the input args/env.
 */
export function applyRx7800xtLinuxOptimizations({
  args = [],
  env = process.env,
  platform = process.platform,
  presetState = null,
  statePath = null,
} = {}) {
  const nextArgs = Array.isArray(args) ? args.map(String) : [];
  const baseEnv = env && typeof env === 'object' ? env : {};
  const nextEnv = { ...baseEnv };
  const injectedFlags = [];
  const injectedEnvKeys = [];

  if (platform !== 'linux' || baseEnv.STRATA_RX7800XT_AUTO_OPT === '0') {
    return {
      args: nextArgs,
      env: nextEnv,
      appliedPresetId: null,
      injectedFlags,
      injectedEnvKeys,
    };
  }

  const allowUnsafeFp8 = baseEnv.STRATA_ALLOW_UNSAFE_FP8_KV === '1';

  // Mandatory RX 7800 XT ROCm 10.2 env defaults
  for (const [key, defaultValue] of Object.entries(MANDATORY_LINUX_ROCM_ENV_DEFAULTS)) {
    if (key === 'STRATA_KV_FP8') {
      if (!allowUnsafeFp8 && nextEnv.STRATA_KV_FP8 !== '0') {
        nextEnv.STRATA_KV_FP8 = '0';
        injectedEnvKeys.push(key);
      } else if (allowUnsafeFp8 && nextEnv.STRATA_KV_FP8 === undefined) {
        nextEnv.STRATA_KV_FP8 = defaultValue;
        injectedEnvKeys.push(key);
      }
      continue;
    }
    if (nextEnv[key] === undefined) {
      nextEnv[key] = defaultValue;
      injectedEnvKeys.push(key);
    }
  }

  // Load persisted preset state if not provided directly
  const resolvedPresetState = presetState !== null && presetState !== undefined
    ? presetState
    : loadActiveLinuxPresetSafe({ statePath, env: nextEnv });

  const appliedPresetId =
    resolvedPresetState && typeof resolvedPresetState.activePresetId === 'string' && resolvedPresetState.activePresetId.trim()
      ? resolvedPresetState.activePresetId.trim()
      : null;

  if (resolvedPresetState && typeof resolvedPresetState === 'object') {
    const presentFlags = collectPresentFlags(nextArgs);
    const presetValues = extractPresetFlagValues(resolvedPresetState);

    for (let i = 0; i < ALLOWED_PRESET_CLI_FLAGS.length; i++) {
      const flag = ALLOWED_PRESET_CLI_FLAGS[i];
      if (presentFlags.has(flag)) continue;
      if (!presetValues.has(flag)) continue;
      const value = presetValues.get(flag);
      if (flag === '--kv' && isUnsafeFp8KvValue(value)) {
        continue;
      }
      nextArgs.push(flag, value);
      presentFlags.add(flag);
      injectedFlags.push(flag);
    }
  }

  return {
    args: nextArgs,
    env: nextEnv,
    appliedPresetId,
    injectedFlags,
    injectedEnvKeys,
  };
}
