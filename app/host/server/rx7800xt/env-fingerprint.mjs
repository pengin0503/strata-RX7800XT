/**
 * Zone-A Desktop Host environment fingerprint, selective cache quarantine,
 * and Win11/Linux gfx1101 env guardrail checks (#7682 STRATA_DRIVE_TEMP, PR #8737 MTP flags)
 * for AMD Radeon RX 7800 XT (gfx1101) with optional NVIDIA CUDA (sm_86) coexistence.
 */
import { createHash } from 'node:crypto';

const FINGERPRINT_KEYS = Object.freeze([
  'rocmVersion',
  'adrenalinVersion',
  'cudaVersion',
  'nvidiaDriverVersion',
  'modelHash',
  'pleHash',
  'gpuArch',
  'cudaArch',
]);

const QUARANTINE_RULES = Object.freeze({
  rocmVersion: Object.freeze(['hipblaslt_cache', 'miopen_cache']),
  adrenalinVersion: Object.freeze(['hipblaslt_cache', 'miopen_cache']),
  cudaVersion: Object.freeze(['cuda_cache']),
  nvidiaDriverVersion: Object.freeze(['cuda_cache']),
  modelHash: Object.freeze(['prompt_cache', 'strata_snap']),
  pleHash: Object.freeze(['prompt_cache', 'strata_snap']),
  gpuArch: Object.freeze(['hipblaslt_cache', 'miopen_cache', 'prompt_cache', 'strata_snap']),
  cudaArch: Object.freeze(['cuda_cache', 'prompt_cache', 'strata_snap']),
});

export const BLOCKED_MTP_FLAGS = Object.freeze([
  'STRATA_MTP_COND_GRAPH',
  'STRATA_MTP_DUAL_STREAM',
  'STRATA_MTP_FAST_PROB_SAMPLE',
]);

function normalizeField(value, fallback = '') {
  if (value === null || value === undefined) return fallback;
  return String(value).trim();
}

function isFlagEnabled(value) {
  const v = normalizeField(value, '').toLowerCase();
  if (v === '' || v === '0' || v === 'false' || v === 'off' || v === 'no') return false;
  const num = Number(v);
  if (Number.isFinite(num) && num === 0) return false;
  return true;
}

function normalizeConfig(input = {}) {
  const {
    rocmVersion = '',
    adrenalinVersion = '',
    cudaVersion = '',
    nvidiaDriverVersion = '',
    modelHash = '',
    pleHash = '',
    gpuArch = 'gfx1101',
    cudaArch = '',
  } = input && typeof input === 'object' ? input : {};
  return Object.freeze({
    rocmVersion: normalizeField(rocmVersion, ''),
    adrenalinVersion: normalizeField(adrenalinVersion, ''),
    cudaVersion: normalizeField(cudaVersion, ''),
    nvidiaDriverVersion: normalizeField(nvidiaDriverVersion, ''),
    modelHash: normalizeField(modelHash, ''),
    pleHash: normalizeField(pleHash, ''),
    gpuArch: normalizeField(gpuArch, 'gfx1101') || 'gfx1101',
    cudaArch: normalizeField(cudaArch, ''),
  });
}

function resolveFingerprintRecord(input) {
  if (!input || typeof input !== 'object') return computeEnvFingerprint({});
  if (input.config && typeof input.config === 'object') {
    return computeEnvFingerprint(input.config);
  }
  return computeEnvFingerprint(input);
}

export function computeEnvFingerprint(input = {}) {
  const config = normalizeConfig(input);
  const canonicalPayload = JSON.stringify(FINGERPRINT_KEYS.map((key) => [key, config[key]]));
  const fingerprint = createHash('sha256').update(canonicalPayload, 'utf8').digest('hex');
  return Object.freeze({ fingerprint, algorithm: 'sha256', config });
}

export function diffEnvFingerprint(prev, next) {
  const prevRecord = resolveFingerprintRecord(prev);
  const nextRecord = resolveFingerprintRecord(next);

  const changedKeys = [];
  const changes = {};
  const targetSet = new Set();

  for (const key of FINGERPRINT_KEYS) {
    const before = prevRecord.config[key];
    const after = nextRecord.config[key];
    if (before !== after) {
      changedKeys.push(key);
      changes[key] = { before, after };
      for (const target of QUARANTINE_RULES[key] ?? []) targetSet.add(target);
    }
  }

  return {
    changed: changedKeys.length > 0,
    prevFingerprint: prevRecord.fingerprint,
    nextFingerprint: nextRecord.fingerprint,
    changedKeys,
    changes,
    quarantineTargets: Array.from(targetSet),
  };
}

/**
 * Validates RX 7800 XT (gfx1101) environment variables dynamically against:
 *  - #7682: STRATA_DRIVE_TEMP must be unset/empty (0-SSD guard)
 *  - PR #8737: Blocked MTP flags (STRATA_MTP_COND_GRAPH, STRATA_MTP_DUAL_STREAM,
 *    STRATA_MTP_FAST_PROB_SAMPLE) and STRATA_MTP_Q8_SM60 must be unset or "0"
 *  - PR #8737: STRATA_MTP_STOCH_TAU / STRATA_MTP_CONF_TAU require STRATA_SPEC_PROB_GATE="top"
 *  - Platform-aware STRATA_HIP_GRAPH: on Linux, "0", "1", or unset are all OK; Win11 WDDM requires "0"
 *  - Linux gfx1101: STRATA_HIPBLASLT_TABLE must not be "off"
 */
export function validateRx7800xtEnv(env = {}, options = {}) {
  const src = env && typeof env === 'object' ? env : {};
  const opts = options && typeof options === 'object' ? options : {};
  const normalizedPlatform = normalizeField(opts.platform ?? process.platform, 'linux').toLowerCase();
  const isLinux = normalizedPlatform === 'linux';
  const normalizedGpuArch = normalizeField(opts.gpuArch ?? src.STRATA_GPU_ARCH ?? 'gfx1101', 'gfx1101').toLowerCase();
  const checks = [];
  const issues = [];

  const driveTempRaw = normalizeField(src.STRATA_DRIVE_TEMP, '');
  const driveTempOk = driveTempRaw === '';
  checks.push({
    id: 'strata_drive_temp',
    name: 'STRATA_DRIVE_TEMP',
    label: 'STRATA_DRIVE_TEMP unset (#7682 0-SSD guard)',
    ok: driveTempOk,
    detail: driveTempOk ? 'UNSET' : `${driveTempRaw} (#7682 forbidden)`,
  });
  if (!driveTempOk) issues.push('strata_drive_temp_must_be_unset');

  for (const flag of BLOCKED_MTP_FLAGS) {
    const val = normalizeField(src[flag], '');
    const ok = !isFlagEnabled(val);
    checks.push({
      id: flag.toLowerCase(),
      name: flag,
      label: `${flag} unset or 0 (PR #8737)`,
      ok,
      detail: val === '' ? 'UNSET' : val,
    });
    if (!ok) issues.push(`pr8737_blocked_${flag.toLowerCase()}`);
  }

  const sm60Val = normalizeField(src.STRATA_MTP_Q8_SM60, '');
  const sm60Ok = !isFlagEnabled(sm60Val);
  checks.push({
    id: 'strata_mtp_q8_sm60',
    name: 'STRATA_MTP_Q8_SM60',
    label: 'STRATA_MTP_Q8_SM60 unset or 0 (PR #8737 gfx1101)',
    ok: sm60Ok,
    detail: sm60Val === '' ? 'UNSET' : sm60Val,
  });
  if (!sm60Ok) issues.push('pr8737_blocked_strata_mtp_q8_sm60');

  const stochTauEnabled = isFlagEnabled(src.STRATA_MTP_STOCH_TAU);
  const confTauEnabled = isFlagEnabled(src.STRATA_MTP_CONF_TAU);
  if (stochTauEnabled || confTauEnabled) {
    const gate = normalizeField(src.STRATA_SPEC_PROB_GATE, '').toLowerCase();
    const gateOk = gate === 'top';
    checks.push({
      id: 'strata_spec_prob_gate',
      name: 'STRATA_SPEC_PROB_GATE',
      label: 'STRATA_SPEC_PROB_GATE=top required for MTP tau (PR #8737)',
      ok: gateOk,
      detail: gate === '' ? '<unset>' : gate,
    });
    if (!gateOk) issues.push('pr8737_mtp_tau_requires_top_prob_gate');
  }

  const hipGraphRaw = normalizeField(src.STRATA_HIP_GRAPH, '');
  const hipGraphNorm = hipGraphRaw.toLowerCase();
  const hipGraphOk = isLinux
    ? (hipGraphRaw === '' || hipGraphNorm === '0' || hipGraphNorm === '1')
    : (hipGraphNorm === '0');
  checks.push({
    id: 'strata_hip_graph',
    name: 'STRATA_HIP_GRAPH',
    label: isLinux ? 'STRATA_HIP_GRAPH=0|1 or unset (Linux ROCm)' : 'STRATA_HIP_GRAPH=0 (Win11 WDDM)',
    ok: hipGraphOk,
    detail: hipGraphRaw === '' ? '<unset>' : hipGraphRaw,
  });
  if (!hipGraphOk) {
    issues.push(isLinux ? 'invalid_strata_hip_graph' : 'win11_wddm_requires_strata_hip_graph_0');
  }

  if (isLinux && normalizedGpuArch === 'gfx1101') {
    const hipblasltRaw = normalizeField(src.STRATA_HIPBLASLT_TABLE, '');
    const hipblasltNorm = hipblasltRaw.toLowerCase();
    const hipblasltOk = hipblasltNorm !== 'off' && hipblasltNorm !== '0' && hipblasltNorm !== 'false';
    checks.push({
      id: 'strata_hipblaslt_table',
      name: 'STRATA_HIPBLASLT_TABLE',
      label: 'STRATA_HIPBLASLT_TABLE!=off (Linux gfx1101)',
      ok: hipblasltOk,
      detail: hipblasltRaw === '' ? 'on (default)' : hipblasltRaw,
    });
    if (!hipblasltOk) {
      issues.push('linux_gfx1101_hipblaslt_table_disabled');
    }
  }

  return {
    ok: issues.length === 0,
    issues,
    checks,
  };
}
