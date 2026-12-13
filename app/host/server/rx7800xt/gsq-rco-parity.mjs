/**
 * Zone-A RX 7800 XT GSQ-RCO Parity & Qwen4 Build Recognizer
 * Mirrors upstream Niko1221/Strata commit 65edd19ec7 (app/host/server/qwen4.mjs)
 * and provides RX 7800 XT (gfx1101, 14.50 GiB Safe HIP Cap, 0-SSD) profile metadata.
 */

export const QWEN4_STRATA_BUILDS = Object.freeze(['Compact', 'Balanced', 'Ultra']);

export const QWEN4_GSQ_RCO_BUILDS = Object.freeze([
  'GSQ-RCO-IQ2_S',
  'GSQ-RCO-IQ3_XXS',
  'GSQ-RCO-IQ3_S',
]);

export const QWEN4_GGUF_BUILDS = Object.freeze([
  'UD-Q4_K_XL',
  'UD-IQ4_XS',
  'UD-IQ3_XXS',
  'UD-Q5_K_XL',
  'UD-Q6_K_XL',
  'UD-Q8_K_XL',
  ...QWEN4_GSQ_RCO_BUILDS,
]);

export const QWEN4_GGUF_BUILD = QWEN4_GGUF_BUILDS[0];
export const QWEN4_ALL_BUILDS = Object.freeze([...QWEN4_STRATA_BUILDS, ...QWEN4_GGUF_BUILDS]);

const STRATA_BUILD_MAP = Object.assign(Object.create(null), {
  compact: 'Compact',
  balanced: 'Balanced',
  ultra: 'Ultra',
});

const QWEN4_NAMED_RE = /^qwen4-35b-a3b-(compact|balanced|ultra|ud-q4_k_xl|ud-iq4_xs|ud-iq3_xxs|ud-q5_k_xl|ud-q6_k_xl|ud-q8_k_xl|gsq-rco-iq2_s|gsq-rco-iq3_xxs|gsq-rco-iq3_s)$/i;
const QWEN4_STRATA_FILE_RE = /Qwen4-35B-A3B-(Compact|Balanced|Ultra)\.strata$/i;
const QWEN4_TRUNK_FILE_RE = /trunk40-(UD-IQ4_XS|UD-IQ3_XXS|UD-Q5_K_XL|UD-Q6_K_XL|UD-Q8_K_XL|GSQ-RCO-IQ2_S|GSQ-RCO-IQ3_XXS|GSQ-RCO-IQ3_S)\.gguf$/i;
const QWEN4_SHARD_FILE_RE = /Qwen4-35B-A3B-(GSQ-RCO-IQ2_S|GSQ-RCO-IQ3_XXS|GSQ-RCO-IQ3_S)(?:-00001-of-00002)?\.gguf$/i;

export function qwen4GgufBuildOf(model) {
  const w = String(model ?? '').trim().toLowerCase().replace(/^qwen4-35b-a3b-/, '');
  return QWEN4_GGUF_BUILDS.find(b => b.toLowerCase() === w) ?? null;
}

export function isQwen4GgufBuild(model) {
  return qwen4GgufBuildOf(model) !== null;
}

export function isQwen4GsqRcoBuild(model) {
  const b = qwen4GgufBuildOf(model);
  return b !== null && QWEN4_GSQ_RCO_BUILDS.includes(b);
}

export function qwen4ModelArg(config) {
  const list = Array.isArray(config?.args) ? config.args.map(String) : [];
  for (let i = 0; i < list.length; i++) {
    const a = list[i];
    if (a === '--native' || a === '--model') {
      const next = i + 1 < list.length ? list[i + 1] : '';
      return next && !next.startsWith('--') ? next : null;
    }
    if (a.startsWith('--native=') || a.startsWith('--model=')) {
      const val = a.slice(a.indexOf('=') + 1);
      return val && !val.startsWith('--') ? val : null;
    }
  }
  return null;
}

export function qwen4BuildOfConfig(config) {
  const named = QWEN4_NAMED_RE.exec(String(config?.model_name ?? '').trim());
  if (named) {
    return STRATA_BUILD_MAP[named[1].toLowerCase()] ?? qwen4GgufBuildOf(named[1]);
  }
  const file = String(qwen4ModelArg(config) ?? '').trim();
  const strata = QWEN4_STRATA_FILE_RE.exec(file);
  if (strata) return strata[1][0].toUpperCase() + strata[1].slice(1).toLowerCase();
  const trunk = QWEN4_TRUNK_FILE_RE.exec(file);
  if (trunk) return qwen4GgufBuildOf(trunk[1]);
  const shard = QWEN4_SHARD_FILE_RE.exec(file);
  if (shard) return qwen4GgufBuildOf(shard[1]);
  return /\.gguf$/i.test(file) ? QWEN4_GGUF_BUILD : null;
}

export const RX7800XT_GSQ_RCO_PROFILES = Object.freeze([
  Object.freeze({
    id: 'gsq_rco_iq2_s',
    labelKey: 'presetGsqRcoIq2S',
    name: 'GSQ-RCO IQ2_S（超省容量・最大余力）',
    modelName: 'qwen4-35b-a3b-gsq-rco-iq2_s',
    build: 'GSQ-RCO-IQ2_S',
    vramBudgetGib: 14.5,
    zeroSsd: true,
    specCostAllowed: false,
    active: false,
  }),
  Object.freeze({
    id: 'gsq_rco_iq3_xxs',
    labelKey: 'presetGsqRcoIq3Xxs',
    name: 'GSQ-RCO IQ3_XXS（RX 7800 XT 最速推奨 / 85.6% VRAM）',
    modelName: 'qwen4-35b-a3b-gsq-rco-iq3_xxs',
    build: 'GSQ-RCO-IQ3_XXS',
    vramBudgetGib: 14.5,
    zeroSsd: true,
    specCostAllowed: false,
    active: false,
  }),
  Object.freeze({
    id: 'gsq_rco_iq3_s',
    labelKey: 'presetGsqRcoIq3S',
    name: 'GSQ-RCO IQ3_S（高品質・高密度フィット）',
    modelName: 'qwen4-35b-a3b-gsq-rco-iq3_s',
    build: 'GSQ-RCO-IQ3_S',
    vramBudgetGib: 14.5,
    zeroSsd: true,
    specCostAllowed: true,
    active: false,
  }),
]);

export function validateRx7800xtGsqRcoConfig(config, env = {}) {
  const safeEnv = env && typeof env === 'object' ? env : {};
  const build = qwen4BuildOfConfig(config);
  const issues = [];
  if (!build) {
    issues.push('unrecognized_qwen4_build');
    return { ok: false, build: null, isGsqRco: false, issues };
  }
  const isGsqRco = isQwen4GsqRcoBuild(build);
  if (build === 'GSQ-RCO-IQ3_XXS' && String(safeEnv.STRATA_SPEC_COST ?? '') === '1') {
    issues.push('spec_cost_forbidden_on_iq3_xxs');
  }
  if (build === 'GSQ-RCO-IQ2_S' && String(safeEnv.STRATA_SPEC_COST ?? '') === '1') {
    issues.push('spec_cost_forbidden_on_iq2_s');
  }
  if (String(safeEnv.STRATA_HIP_VMM ?? '') === '1') {
    issues.push('hip_vmm_must_be_off');
  }
  if (safeEnv.STRATA_HC_Q8 !== undefined && safeEnv.STRATA_HC_Q8 !== null && String(safeEnv.STRATA_HC_Q8) !== '0') {
    issues.push('hc_q8_must_be_0');
  }
  return { ok: issues.length === 0, build, isGsqRco, issues };
}
