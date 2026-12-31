// Track 8: Linux Local Model Auto-Discovery & Preset Path Auto-Fill Module
// Pure Node ESM with zero external dependencies.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";

const SUPPORTED_EXTENSIONS = new Set([".gguf", ".strata", ".mix", ".mix1", ".bin", ".df2p"]);

const COMMON_LINUX_MOUNT_DIRS = Object.freeze([
  "/mnt/k-drive/Models",
  "/mnt/k-drive",
  "/mnt/models",
]);

const RECOMMENDED_PRESET_BY_FAMILY = Object.freeze({
  nemochonk: "nemochonk_95b_compact_16gb_hybrid",
  glimmer: "muse_glimmer_15_30b_dflash2_256k",
  qwen4: "qwen4_35b_k5v4_262k",
});

const PRESET_MATCH_SPECS = Object.freeze({
  qwen4_35b_k5v4_262k: Object.freeze({
    family: "qwen4",
    modelTokens: Object.freeze(["k5v4", "35b", "a3b", "262k", "mix", "swift", "heretic", "iq3_xxs", "trunk40"]),
    preferredExts: Object.freeze([".mix1", ".strata", ".gguf", ".bin"]),
    drafterTokens: Object.freeze(["dmtp", "mtp", "qwen4", "dflash2", "df2p"]),
    allowDrafter: true,
    allowPle: true,
  }),
  muse_glimmer_15_30b_dflash2_256k: Object.freeze({
    family: "glimmer",
    modelTokens: Object.freeze(["30b", "1.5", "15", "glimmer", "muse", "kldq", "mckp", "iq3_s"]),
    preferredExts: Object.freeze([".strata", ".mix1", ".gguf", ".bin"]),
    drafterTokens: Object.freeze(["1.5", "int4", "dflash2", "dflash-2", "dflash"]),
    allowDrafter: true,
    allowPle: true,
  }),
  qwen4_35b_k5v4_512k_single: Object.freeze({
    family: "qwen4",
    modelTokens: Object.freeze(["k5v4", "512k", "35b", "a3b", "mix"]),
    preferredExts: Object.freeze([".mix1", ".strata", ".gguf", ".bin"]),
    drafterTokens: Object.freeze(["dmtp", "mtp", "qwen4"]),
    allowDrafter: true,
    allowPle: true,
  }),
  nemochonk_95b_compact_16gb_hybrid: Object.freeze({
    family: "nemochonk",
    modelTokens: Object.freeze(["compact", "95b", "a7b", "nemochonk", "nano"]),
    preferredExts: Object.freeze([".strata", ".mix1", ".gguf", ".bin"]),
    drafterTokens: Object.freeze(["dmtp5", "dmtp", "partial", "mtp"]),
    allowDrafter: true,
    allowPle: true,
  }),
});

function expandHome(rawPath, homeDir) {
  if (typeof rawPath !== "string") return "";
  const trimmed = rawPath.trim();
  if (!trimmed) return "";
  if (trimmed === "~") return homeDir;
  if (trimmed.startsWith("~/") || trimmed.startsWith("~\\")) {
    return path.join(homeDir, trimmed.slice(2));
  }
  return trimmed;
}

/**
 * Returns deduplicated default Linux model search directories.
 * Supports `STRATA_MODELS_DIR` and colon-separated `STRATA_EXTRA_MODEL_DIRS`,
 * followed by standard user home roots and common Linux mount paths.
 *
 * @param {object} [options]
 * @param {Record<string, string|undefined>} [options.env]
 * @param {string} [options.homedir]
 * @returns {string[]}
 */
export function getDefaultLinuxModelDirs({ env = process.env, homedir = os.homedir() } = {}) {
  const safeHome = typeof homedir === "string" && homedir.trim() ? homedir.trim() : os.homedir();
  const safeEnv = env && typeof env === "object" ? env : {};

  const candidates = [];
  if (typeof safeEnv.STRATA_MODELS_DIR === "string" && safeEnv.STRATA_MODELS_DIR.trim()) {
    candidates.push(expandHome(safeEnv.STRATA_MODELS_DIR, safeHome));
  }

  if (
    typeof safeEnv.STRATA_EXTRA_MODEL_DIRS === "string" &&
    safeEnv.STRATA_EXTRA_MODEL_DIRS.trim()
  ) {
    for (const part of safeEnv.STRATA_EXTRA_MODEL_DIRS.split(":")) {
      const expanded = expandHome(part, safeHome);
      if (expanded) {
        candidates.push(expanded);
      }
    }
  }

  if (safeEnv.STRATA_GLIMMER_MODEL_DIR) candidates.push(expandHome(safeEnv.STRATA_GLIMMER_MODEL_DIR, safeHome));
  candidates.push(
    path.join(safeHome, "models"),
    path.join(safeHome, "muse-glimmer-1.5"),
    path.join(safeHome, ".cache", "strata", "models"),
    path.join(safeHome, ".local", "share", "strata", "models"),
    path.join(safeHome, "Strata", "models"),
    ...COMMON_LINUX_MOUNT_DIRS
  );

  const seen = new Set();
  const result = [];
  for (const dir of candidates) {
    if (!dir) continue;
    const normalized = path.resolve(dir);
    if (!seen.has(normalized)) {
      seen.add(normalized);
      result.push(normalized);
    }
  }
  return result;
}

/**
 * Recommends a curated RX 7800 XT preset ID for a discovered model item.
 * Returns null for non-model items, invalid inputs, or unknown families.
 *
 * @param {{ kind?: string, family?: string }|null|undefined} item
 * @returns {string|null}
 */
export function recommendPresetIdForModel(item) {
  if (!item || typeof item !== "object") return null;
  if (item.kind !== "model") return null;
  const family = typeof item.family === "string" ? item.family.trim().toLowerCase() : "";
  if (!family || !Object.prototype.hasOwnProperty.call(RECOMMENDED_PRESET_BY_FAMILY, family)) {
    return null;
  }
  return RECOMMENDED_PRESET_BY_FAMILY[family];
}

function classifyKind(lowerName) {
  if (
    /(?:^|[^a-z0-9])lora(?:[^a-z0-9]|$)/.test(lowerName) ||
    lowerName.includes("japanese-fix") ||
    lowerName.includes("japanese_fix") ||
    lowerName.includes("antislop") ||
    lowerName.includes("omp-v3") ||
    lowerName.includes("omp_v3") ||
    lowerName.includes("swiftfly") ||
    lowerName.includes("stem_rft") ||
    lowerName.includes("stem-rft") ||
    lowerName.includes("cot_compress") ||
    lowerName.includes("cot-compress") ||
    lowerName.includes("pi-lora") ||
    lowerName.includes("pi_lora") ||
    lowerName.includes("repair-lora") ||
    lowerName.includes("repair_lora") ||
    lowerName.includes("cyber-lora") ||
    lowerName.includes("cyber_lora") ||
    lowerName.includes("uncensored-lora") ||
    lowerName.includes("uncensored_lora")
  ) {
    return "lora";
  }

  if (
    /(?:^|[^a-z0-9])ple(?:[^a-z0-9]|$)/.test(lowerName) ||
    lowerName.includes("per_layer_embed") ||
    lowerName.includes("per-layer-embed") ||
    lowerName.includes("perlayer")
  ) {
    return "ple";
  }

  if (
    /(?:^|[^a-z0-9])(?:dflash-?2?|drafter|draft|dmtp\d*|mtp)(?:[^a-z0-9]|$)/.test(lowerName)
  ) {
    return "drafter";
  }

  return "model";
}

function detectFamily(text) {
  const lower = String(text || "").toLowerCase();
  if (/qwen[-_ ]?4/.test(lower)) return "qwen4";
  if (/muse[-_ ]?glimmer|glimmer/.test(lower)) return "glimmer";
  if (/nemo[-_ ]?chonk/.test(lower)) return "nemochonk";
  return "unknown";
}

function classifyFamily(name, fullPath) {
  const fromName = detectFamily(name);
  if (fromName !== "unknown") return fromName;
  return detectFamily(fullPath);
}

function safeRealpath(fsApi, targetPath) {
  if (typeof fsApi.realpathSync === "function") {
    try {
      return fsApi.realpathSync(targetPath);
    } catch {
      return null;
    }
  }
  return path.resolve(targetPath);
}

function safeStat(fsApi, targetPath) {
  if (typeof fsApi.statSync !== "function") return null;
  try {
    return fsApi.statSync(targetPath);
  } catch {
    return null;
  }
}

function safeReaddir(fsApi, dirPath) {
  if (typeof fsApi.readdirSync !== "function") return null;
  try {
    return fsApi.readdirSync(dirPath, { withFileTypes: true });
  } catch {
    return null;
  }
}

/**
 * Recursively scans existing directories for supported model/PLE/drafter/LoRA files.
 * Safely ignores missing or unreadable directories and avoids symlink loops.
 *
 * @param {object} [options]
 * @param {string[]} [options.dirs]
 * @param {number} [options.maxDepth=3]
 * @param {object} [options.fsApi]
 * @returns {Array<{ kind: 'model'|'ple'|'drafter'|'lora', family: 'qwen4'|'glimmer'|'nemochonk'|'unknown', name: string, path: string, sizeBytes: number, recommendedPresetId?: string|null }>}
 */
export function discoverLinuxModels({
  dirs = getDefaultLinuxModelDirs(),
  maxDepth = 3,
  fsApi = fs,
} = {}) {
  const rootDirs = Array.isArray(dirs) ? dirs : [];
  const depthLimit =
    typeof maxDepth === "number" && Number.isFinite(maxDepth) && maxDepth >= 0
      ? Math.floor(maxDepth)
      : 3;

  const visitedDirs = new Map();
  const seenFiles = new Map();
  const discovered = [];

  function walk(dirPath, depth, knownStat=null) {
    if (depth > depthLimit) return;
    if (typeof dirPath !== "string" || !dirPath.trim()) return;

    const resolvedDir = path.resolve(dirPath);
    const dirStat = knownStat??safeStat(fsApi, resolvedDir);
    if (!dirStat || typeof dirStat.isDirectory !== "function" || !dirStat.isDirectory()) {
      return;
    }

    const canonicalDir = safeRealpath(fsApi, resolvedDir);
    if (!canonicalDir || (visitedDirs.get(canonicalDir)??Infinity)<=depth) {
      return;
    }
    visitedDirs.set(canonicalDir,depth);

    const entries = safeReaddir(fsApi, resolvedDir);
    if (!entries) return;

    for (const entry of entries) {
      const entryName = typeof entry === "string" ? entry : entry?.name;
      if (!entryName || entryName === "." || entryName === "..") continue;

      const fullPath = path.join(resolvedDir, entryName);
      const isDirEntry = typeof entry === "object" && entry !== null && typeof entry.isDirectory === "function" && entry.isDirectory();
      const isSymlinkEntry = typeof entry === "object" && entry !== null && typeof entry.isSymbolicLink === "function" && entry.isSymbolicLink();

      if (isDirEntry) {
        if (depth < depthLimit) {
          walk(fullPath, depth + 1);
        }
        continue;
      }

      let targetStat=null;
      if (isSymlinkEntry) {
        targetStat = safeStat(fsApi, fullPath);
        if (!targetStat) continue;
        if (typeof targetStat.isDirectory === "function" && targetStat.isDirectory()) {
          if (depth < depthLimit) {
            walk(fullPath, depth + 1,targetStat);
          }
          continue;
        }
        if (typeof targetStat.isFile !== "function" || !targetStat.isFile()) {
          continue;
        }
      }

      const ext = path.extname(entryName).toLowerCase();
      if (!SUPPORTED_EXTENSIONS.has(ext)) continue;

      const fileStat = targetStat??safeStat(fsApi, fullPath);
      if (!fileStat || typeof fileStat.isFile !== "function" || !fileStat.isFile() || !Number.isSafeInteger(fileStat.size) || fileStat.size<=0) {
        continue;
      }

      const canonicalFile = safeRealpath(fsApi, fullPath);
      if (!canonicalFile) continue;
      const lowerName = entryName.toLowerCase();
      // Vision readers are auxiliary, never suggest an mmproj as the chat model.
      if(/^mmproj/i.test(entryName))continue;
      const kind=ext===".df2p"?"drafter":classifyKind(lowerName);
      // A split loader discovers siblings from the lexical input. Separate
      // split sets may share a physical first shard (symlinks into packs).
      const split=/^.*-\d{5}-of-\d{5}\.gguf$/i.test(entryName);
      const key=split?fullPath:canonicalFile;
      const previous=seenFiles.get(key);
      if(previous!==undefined&&(discovered[previous].path===canonicalFile||fullPath!==canonicalFile))continue;
      const family = classifyFamily(entryName, fullPath);
      const item = {
        kind,
        family,
        name: entryName,
        path: fullPath,
        sizeBytes: typeof fileStat.size === "number" && Number.isFinite(fileStat.size) ? fileStat.size : 0,
      };
      if (kind === "model") {
        item.recommendedPresetId = recommendPresetIdForModel(item);
      }
      if(previous===undefined){seenFiles.set(key,discovered.length);discovered.push(item);}
      else discovered[previous]=item;
    }
  }

  for (const rootDir of rootDirs) {
    walk(rootDir, 0);
  }

  const kindOrder = { model: 0, ple: 1, drafter: 2, lora: 3 };
  discovered.sort((a, b) => {
    const ka = kindOrder[a.kind] ?? 99;
    const kb = kindOrder[b.kind] ?? 99;
    if (ka !== kb) return ka - kb;
    if (a.family !== b.family) return a.family.localeCompare(b.family);
    const byName = a.name.localeCompare(b.name);
    if (byName !== 0) return byName;
    return a.path.localeCompare(b.path);
  });

  return discovered;
}

function scoreTokenMatches(lowerName, tokens, weight) {
  let score = 0;
  for (const token of tokens) {
    if (lowerName.includes(token)) {
      score += weight;
    }
  }
  return score;
}

function pickBestCandidate(items, scorer) {
  if (!Array.isArray(items) || items.length === 0) return null;
  let best = null;
  let bestScore = -Infinity;

  for (const item of items) {
    const score = scorer(item);
    if (score === null) continue;
    if (
      best === null ||
      score > bestScore ||
      (score === bestScore && (item.sizeBytes || 0) > (best.sizeBytes || 0)) ||
      (score === bestScore && (item.sizeBytes || 0) === (best.sizeBytes || 0) && String(item.path).localeCompare(String(best.path)) < 0)
    ) {
      best = item;
      bestScore = score;
    }
  }

  return best ? best.path : null;
}

/**
 * Automatically suggests `{ model, ple, drafter, loras }` paths for one of the 4 curated
 * RX 7800 XT optimized presets based on discovered local files.
 *
 * @param {Array<{ kind: string, family: string, name: string, path: string, sizeBytes?: number }>} discovered
 * @param {string} presetId
 * @returns {{ model: string|null, ple: string|null, drafter: string|null, loras: string[] }}
 */
export function matchDiscoveredPathsForPreset(discovered, presetId) {
  const empty = { model: null, ple: null, drafter: null, loras: [] };
  if (!Array.isArray(discovered) || discovered.length === 0) {
    return empty;
  }

  const key = typeof presetId === "string" ? presetId.trim() : "";
  const spec = Object.prototype.hasOwnProperty.call(PRESET_MATCH_SPECS, key)
    ? PRESET_MATCH_SPECS[key]
    : null;
  if (!spec) {
    return empty;
  }

  const allModels = discovered.filter((item) => item && item.kind === "model" && typeof item.path === "string");
  const groups=new Map(),models=[];
  for(const item of allModels){
    const name=path.basename(item.path),m=name.match(/^(.*)-(\d{5})-of-(\d{5})(\.gguf)$/i);
    if(!m){models.push(item);continue;}
    const ordinal=Number(m[2]),count=Number(m[3]);
    if(ordinal<1||ordinal>count||count>256)continue;
    const key=path.join(path.dirname(item.path),m[1]+"-00001-of-"+m[3]+m[4]);
    let group=groups.get(key);if(!group)groups.set(key,group={count,parts:new Map()});
    group.parts.set(ordinal,item);
  }
  for(const {parts,count} of groups.values()){
    if(parts.size!==count)continue;
    const bytes=[...parts.values()].reduce((n,item)=>n+(item.sizeBytes??0),0),first=parts.get(1);
    if(first&&Number.isSafeInteger(bytes))models.push({...first,sizeBytes:bytes});
  }
  const ples = discovered.filter((item) => item && item.kind === "ple" && typeof item.path === "string");
  const drafters = discovered.filter((item) => item && item.kind === "drafter" && typeof item.path === "string");
  const loras = discovered.filter((item) => item && item.kind === "lora" && typeof item.path === "string");

  const model = pickBestCandidate(models, (item) => {
    if (item.family !== spec.family) return null;
    const lower = String(item.name || path.basename(item.path)).toLowerCase();
    const ext = path.extname(lower);
    const extIdx = spec.preferredExts.indexOf(ext);
    const extScore = extIdx >= 0 ? (spec.preferredExts.length - extIdx) * 2 : 0;
    return 100 + scoreTokenMatches(lower, spec.modelTokens, 10) + extScore;
  });

  const ple = spec.allowPle
    ? pickBestCandidate(ples, (item) => {
        if (item.family !== spec.family) return null;
        const lower = String(item.name || path.basename(item.path)).toLowerCase();
        return 100 + scoreTokenMatches(lower, spec.modelTokens, 5);
      })
    : null;

  const drafter = spec.allowDrafter
    ? pickBestCandidate(drafters, (item) => {
        const lower = String(item.name || path.basename(item.path)).toLowerCase();
        const tokenScore = scoreTokenMatches(lower, spec.drafterTokens, 10);
        if (item.family === spec.family) {
          return 100 + tokenScore;
        }
        // Allow an unknown-family drafter only when its name clearly matches a preset-specific drafter token.
        if (item.family === "unknown" && tokenScore > 0) {
          return 50 + tokenScore;
        }
        return null;
      })
    : null;

  const matchedLoras = loras
    .filter((item) => item.family === spec.family)
    .map((item) => item.path)
    .sort((a, b) => a.localeCompare(b));

  return {
    model,
    ple,
    drafter,
    loras: matchedLoras,
  };
}
