/**
 * RX 7800 XT (gfx1101, ROCm 10.2) Opt-In Experimental Flags Store & Paired A/B Runner.
 *
 * Manages the opt-in upstream/R44-R47 optimization flags (default OFF), atomic JSON persistence,
 * strict bit-exact + 0-SSD A/B winner evaluation, and safe shell-free execution of
 * `tools/bench_rx7800xt_upstream_optin_ab.py`.
 */
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { homedir, tmpdir } from 'node:os';
import { spawn } from 'node:child_process';
import { StringDecoder } from 'node:string_decoder';

export const OPTIN_FLAG_SPECS = Object.freeze([
  Object.freeze({
    key: 'STRATA_Q8_INPLACE',
    label: 'In-Place Q8_0 Packing',
    pr: 'PR #9013',
    description: '+0 MiB VRAM in-place Q8_0 packing',
    defaultValue: '0',
    category: 'vram',
  }),
  Object.freeze({
    key: 'STRATA_HIP_MMVQ_IL',
    label: 'HIP Wave32 Interleaved MMVQ',
    pr: 'PR #9686',
    description: 'HIP Wave32 interleaved MMVQ kernel',
    defaultValue: '0',
    category: 'decode',
  }),
  Object.freeze({
    key: 'STRATA_HIP_MMVQ_IL_RDNA3',
    label: 'RDNA3 2-Rows/Block MMVQ',
    pr: 'llama.cpp PR #34732',
    description: 'RDNA3 2-rows/block interleaved MMVQ kernel',
    defaultValue: '0',
    category: 'decode',
  }),
  Object.freeze({
    key: 'STRATA_HIP_BF16_SHORT_W32',
    label: 'Wave32 Short BF16 Mat-Vec',
    pr: 'llama.cpp PR #34392',
    description: 'Wave32 1-warp/row short BF16 mat-vec kernel',
    defaultValue: '0',
    category: 'decode',
  }),
  Object.freeze({
    key: 'STRATA_PCIE_FAST_LINK',
    label: 'PCIe Fast-Link Transfer',
    pr: 'PR #8859',
    description: 'PCIe fast-link host/device transfer path',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_SUFFIX_PREFILL_OVERLAP',
    label: 'Suffix Prefill Overlap',
    pr: 'R44',
    description: 'Chunked suffix-drafter prompt-prefix overlap',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_QSA_VERIFY_FUSED',
    label: 'Fused QSA Verify',
    pr: 'R47',
    description: 'Fused QSA speculative verify kernel path',
    defaultValue: '0',
    category: 'decode',
  }),
  Object.freeze({
    key: 'STRATA_SPEC_SAMPLING_COUPLING',
    label: 'Speculative Sampling Coupling',
    pr: 'R47',
    description: 'Coupled speculative sampling verification path',
    defaultValue: '0',
    category: 'decode',
  }),
  Object.freeze({
    key: 'STRATA_TURBOQUANT_KV',
    label: 'TurboQuant Polar/QJL KV',
    pr: 'R47',
    description: 'TurboQuant polar/QJL compressed KV cache',
    defaultValue: '0',
    category: 'vram',
  }),
  Object.freeze({
    key: 'STRATA_KFD_GGUF_PREFETCH',
    label: 'KFD GGUF WILLNEED Prefetch',
    pr: 'rx7800xt-opt',
    description: 'mmap WILLNEED prefetch before KFD model/draft upload',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_SKIP_STEP_GL2_FLUSH',
    label: 'KFD Skip Step-Exit GL2 Flush',
    pr: 'rx7800xt-opt',
    description: 'Skip GL2 flush on compute step-exit releases',
    defaultValue: '0',
    category: 'decode',
  }),
  Object.freeze({
    key: 'STRATA_KFD_VA_REUSE',
    label: 'KFD GPU VA Free-Range Reuse',
    pr: 'rx7800xt-opt',
    description: 'Reuse freed GPU VA ranges in the KFD arena allocator',
    defaultValue: '0',
    category: 'vram',
  }),
  Object.freeze({
    key: 'STRATA_KFD_DROP_GGUF_CACHE',
    label: 'KFD Release Target GGUF Cache After Load',
    pr: 'rx7800xt-opt',
    description: 'Release target GGUF mapping and drop its page cache after KFD upload',
    defaultValue: '0',
    category: 'vram',
  }),
  Object.freeze({
    key: 'STRATA_KFD_STAGING_GAP_FILL',
    label: 'KFD Staging Alignment Gap Zero-Fill',
    pr: 'rx7800xt-opt',
    description: 'Zero-fill staging slab alignment gaps before KFD upload',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_ROTG4_FP16_BUDGET',
    label: 'KFD RotG4 FP16 Budget',
    pr: 'port 36',
    description: 'FP16 budget path for RotG4 2-bit KV decode (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'decode',
  }),
  Object.freeze({
    key: 'STRATA_KFD_GGUF_FAST_SKIP',
    label: 'KFD Buffered GGUF Metadata Skip',
    pr: 'rx7800xt-opt',
    description: 'Buffered GGUF header skip without per-item lseek during KFD model load',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_OVERLAP_TOKENIZER',
    label: 'KFD Overlap Tokenizer Load',
    pr: 'rx7800xt-opt',
    description: 'Parse the GGUF tokenizer on a worker thread while KFD kernels and weights load',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_DIRECT_VRAM_LOAD',
    label: 'KFD Direct Host-Mapped VRAM Load',
    pr: 'rx7800xt-opt',
    description: 'Write target/head slabs and drafter bytes directly through CPU-mapped VRAM (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_STAGING_STREAM_COPY',
    label: 'KFD Streaming Staging Copy',
    pr: 'rx7800xt-opt',
    description: 'Runtime-dispatched streaming stores into GTT staging slots (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_FAST_SSE',
    label: 'KFD Single-Pass SSE JSON Escaping',
    pr: 'rx7800xt-opt',
    description: 'Escape SSE JSON payloads in-place without a temporary string (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_GGUF_MMAP_PARSE',
    label: 'KFD Mmap GGUF Parse Path',
    pr: 'rx7800xt-opt',
    description: 'Memory-backed GGUF cursor and mapped weight-map inspection during KFD load (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_STREAM_REPACK',
    label: 'KFD Stream Repack Load',
    pr: 'rx7800xt-opt',
    description: 'Stream each repacked matrix through two small VRAM slots and let the tile-SOA kernel write the final slab (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_SSE_ASYNC',
    label: 'KFD Async SSE Writer',
    pr: 'Glimmer port 45',
    description: 'Move confirmed SSE bytes off the generation thread onto a bounded single-writer queue (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_TOKENIZER_FLAT_HASH',
    label: 'KFD Flat Tokenizer Hash',
    pr: 'rx7800xt-opt',
    description: 'Flat vocabulary hash path for GGUF BPE tokenizer load (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_KFD_SKIP_ZERO_ALLOC',
    label: 'KFD Skip GPU-Only Zero Alloc',
    pr: 'rx7800xt-opt',
    description: 'Skip CPU mapping and zeroing of GPU-only activation and HSACO buffers at KFD startup (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'vram',
  }),
  Object.freeze({
    key: 'STRATA_KFD_STREAM_COPY_AVX512',
    label: 'KFD AVX-512 Staging Stream Copy',
    pr: 'rx7800xt-opt',
    description: 'Prefer AVX-512 streaming stores when copying into GTT staging slots (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_PF384',
    label: 'KFD 384-Row WMMA Prefill Tile',
    pr: 'rx7800xt-opt',
    description: 'Enable the 384-row WMMA prefill tile path when prefill width is at least 512 (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_KFD_PF128_HOT',
    label: 'KFD PF128 Hot Row Prefill',
    pr: 'rx7800xt-opt',
    description: 'Enable the hot PF128 WMMA row-prefill path when KV codec and prefill gates are eligible (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_KFD_HETERO_CODEC_KV_ESTIMATE',
    label: 'KFD Hetero Codec KV Estimate',
    pr: 'port 46',
    description: 'Pass the selected Global KV codec slab bytes to the heterogeneous 2-GPU split planner (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'vram',
  }),
  Object.freeze({
    key: 'STRATA_KFD_SWA_CHECKPOINT',
    label: 'KFD SWA Tail Checkpoints',
    pr: 'port 44',
    description: 'Reserve GTT SWA ring tail checkpoints for serving prefix reuse (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_KFD_FAST_UTF8',
    label: 'KFD SIMD UTF-8 Request Validation',
    pr: 'rx7800xt-opt',
    description: 'Validate OpenAI request bodies with the SIMD RFC 3629 block validator (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_TOKENIZER_FAST_ENCODE',
    label: 'KFD Fast Tokenizer Pre-Encode',
    pr: 'rx7800xt-opt',
    description: 'Use the self-contained llama4 pre-tokenizer splitter with exact PCRE2 fallback (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_KFD_HTTP_TUNE',
    label: 'KFD HTTP TCP_NODELAY',
    pr: 'rx7800xt-opt',
    description: 'Apply TCP_NODELAY on KFD HTTP client sockets (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'transfer',
  }),
  Object.freeze({
    key: 'STRATA_KFD_QUIET_LEND',
    label: 'KFD No-Lend Prompt Buffers',
    pr: 'rx7800xt-opt',
    description: 'Keep prompt buffers instead of lending cache slots, avoiding per-prompt copy-back on the no-lend KFD class (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_KFD_SYSTEM_PREFIX',
    label: 'KFD System-Prefix Checkpoint',
    pr: 'rx7800xt-opt',
    description: 'Arm the GTT system-prefix ring checkpoint for repeated system prompts on uncompressed FP16 KV (unmeasured on target hardware)',
    defaultValue: '0',
    category: 'prefill',
  }),
  Object.freeze({
    key: 'STRATA_KFD_COMPRESSED_ROLLBACK',
    label: 'KFD Compressed-KV Rollback Guard',
    pr: 'rx7800xt-opt',
    description: 'Enable the port 44 host-side compressed-KV rollback guard/planner (host guard only; unmeasured on target hardware)',
    defaultValue: '0',
    category: 'vram',
  }),
]);

export const OPTIN_FLAG_KEYS = Object.freeze(OPTIN_FLAG_SPECS.map(spec => spec.key));
const OPTIN_FLAG_KEY_SET = new Set(OPTIN_FLAG_KEYS);
const DEFAULT_OPTIN_FLAGS = Object.freeze(
  Object.fromEntries(OPTIN_FLAG_SPECS.map(spec => [spec.key, spec.defaultValue])),
);
const TRUTHY_OPTIN_ENV_VALUES = new Set(['1', 1, true]);
const RE_UTF8_BOM = /^\uFEFF/;
const EMPTY_ARM_ENV = Object.freeze({});

// Derive presets from the spec list so adding an opt-in toggle can never leave a preset
// with a missing key (which would silently drop that flag when a preset is applied).
const presetFromSpecs = (onKeys = new Set()) => Object.freeze(
  Object.fromEntries(OPTIN_FLAG_SPECS.map(spec => [spec.key, onKeys.has(spec.key) ? '1' : '0'])),
);

export const OPTIN_PRESETS = Object.freeze({
  safe_default: presetFromSpecs(),
  vram_saver: presetFromSpecs(new Set(['STRATA_Q8_INPLACE'])),
  max_experimental: presetFromSpecs(new Set(OPTIN_FLAG_KEYS)),
});

const MAX_CAPTURED_OUTPUT_BYTES = 64 * 1024;
const AB_SCRIPT_REL = 'tools/bench_rx7800xt_upstream_optin_ab.py';

export function resolveOptinStorePath(env = process.env) {
  const override = typeof env?.STRATA_RX7800XT_OPTIN_FILE === 'string'
    ? env.STRATA_RX7800XT_OPTIN_FILE.trim()
    : '';
  if (override) return resolve(override);
  return join(homedir(), '.config', 'strata', 'rx7800xt-optin-flags.json');
}

export function validateOptinFlags(flags) {
  if (!flags || typeof flags !== 'object' || Array.isArray(flags)) {
    throw new Error('Opt-in flags must be a plain object.');
  }
  const validated = {};
  for (const key in flags) {
    if (!Object.hasOwn(flags, key)) continue;
    const value = flags[key];
    if (!OPTIN_FLAG_KEY_SET.has(key)) {
      throw new Error(`Unknown RX 7800 XT opt-in flag: ${key}`);
    }
    if (value !== '0' && value !== '1') {
      throw new Error(`Invalid value for ${key}: expected '0' or '1'.`);
    }
    validated[key] = value;
  }
  return validated;
}

export function loadOptinFlags(storePath = resolveOptinStorePath()) {
  if (typeof storePath !== 'string' || !storePath.trim()) return {};
  try {
    if (!existsSync(storePath)) return {};
    const rawFile = readFileSync(storePath, 'utf8');
    const rawText = rawFile.charCodeAt(0) === 0xFEFF ? rawFile.replace(RE_UTF8_BOM, '') : rawFile;
    const parsed = JSON.parse(rawText);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    const source = parsed.flags && typeof parsed.flags === 'object' && !Array.isArray(parsed.flags)
      ? parsed.flags
      : parsed;
    const out = {};
    for (const key in source) {
      if (!Object.hasOwn(source, key)) continue;
      const value = source[key];
      if (OPTIN_FLAG_KEY_SET.has(key) && (value === '0' || value === '1')) {
        out[key] = value;
      }
    }
    return out;
  } catch {
    return {};
  }
}

export function saveOptinFlags(flags, storePath = resolveOptinStorePath()) {
  const validated = validateOptinFlags(flags);
  if (typeof storePath !== 'string' || !storePath.trim()) {
    throw new Error('Invalid opt-in store path.');
  }
  const targetPath = resolve(storePath);
  mkdirSync(dirname(targetPath), { recursive: true });
  const payload = {
    version: 1,
    updatedAt: new Date().toISOString(),
    flags: validated,
  };
  const tmpPath = `${targetPath}.${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}.tmp`;
  try {
    writeFileSync(tmpPath, JSON.stringify(payload, null, 2) + '\n', { encoding: 'utf8', mode: 0o600 });
    renameSync(tmpPath, targetPath);
  } catch (err) {
    try { rmSync(tmpPath, { force: true }); } catch { /* ignore */ }
    throw err;
  }
  return { ...validated };
}

export function normalizeOptinFlagsWithDefaults(savedFlags = {}) {
  if (!savedFlags || typeof savedFlags !== 'object') {
    return { ...DEFAULT_OPTIN_FLAGS };
  }
  const normalized = {};
  for (let i = 0; i < OPTIN_FLAG_SPECS.length; i++) {
    const spec = OPTIN_FLAG_SPECS[i];
    const v = savedFlags[spec.key];
    normalized[spec.key] = (v === '0' || v === '1') ? v : spec.defaultValue;
  }
  return normalized;
}

function extractArmEnv(armRow) {
  // Prefer the first *populated* mapping: a nested `arm.env_overrides: {}`
  // metadata container must not mask the arm's real flat `env_overrides`
  // (which would reject a promoted winner as `no_optin_flags_enabled`).
  const candidates = [
    armRow?.arm?.env_overrides,
    armRow?.env_overrides,
    armRow?.env,
    armRow?.flags,
  ];
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    if (c && typeof c === 'object' && !Array.isArray(c) && Object.keys(c).length > 0) return c;
  }
  return EMPTY_ARM_ENV;
}

function extractArmName(armRow, index) {
  const raw = armRow?.arm?.name ?? armRow?.name ?? `arm_${index}`;
  return String(raw);
}

function isBaselineArm(armRow, name) {
  if (armRow?.arm?.is_baseline === true || armRow?.is_baseline === true) return true;
  if (String(armRow?.verdict ?? '').toUpperCase() === 'BASELINE') return true;
  return name.toLowerCase() === 'baseline';
}

function compareCandidateArms(a, b) {
  return b.candidate.gainPct - a.candidate.gainPct || a.enabledFlags.length - b.enabledFlags.length;
}

/**
 * Inspect a JSON report from `tools/bench_rx7800xt_upstream_optin_ab.py` and promote
 * ONLY arms that strictly pass bit-exact parity, 0-SSD invariance, and positive gain.
 */
export function evaluateAbWinners(report) {
  const winners = {};
  const rejected = [];
  const promotedArmNames = [];
  const rejectedArmNames = [];

  if (!report || typeof report !== 'object') {
    return {
      winners,
      rejected,
      summary: {
        mode: 'invalid',
        totalArms: 0,
        evaluatedArms: 0,
        promotedArms: promotedArmNames,
        rejectedArms: rejectedArmNames,
        winnerCount: 0,
        allGatesPassed: false,
      },
    };
  }

  if (report.mode === 'dry_run') {
    const dryArms = Array.isArray(report.arms) ? report.arms : [];
    return {
      winners,
      rejected,
      summary: {
        mode: 'dry_run',
        totalArms: dryArms.length,
        evaluatedArms: 0,
        promotedArms: promotedArmNames,
        rejectedArms: rejectedArmNames,
        winnerCount: 0,
        allGatesPassed: null,
      },
    };
  }

  const armRows = Array.isArray(report?.summary?.arms)
    ? report.summary.arms
    : (Array.isArray(report?.arms) ? report.arms : []);

  const paired = Array.isArray(report?.summary?.arms);
  const expectedRuns = report.config?.runs;
  const complete = row => row.all_runs_ok === true && Number.isInteger(row.runs_completed)
    && row.runs_completed > 0
    && (!Number.isInteger(expectedRuns) || expectedRuns <= 0 || row.runs_completed === expectedRuns);

  // Single pre-pass separates baseline rows from non-baseline rows without calling extractArmName/isBaselineArm twice
  let baselineCount = 0;
  let baseline = null;
  const nonBaselineRows = [];
  for (let i = 0; i < armRows.length; i++) {
    const row = armRows[i];
    if (!row || typeof row !== 'object') continue;
    const name = extractArmName(row, i);
    if (isBaselineArm(row, name)) {
      if (baselineCount === 0) baseline = row;
      baselineCount += 1;
    } else {
      nonBaselineRows.push({ row, name });
    }
  }

  const validBaseline = baselineCount === 1 && baseline.verdict === 'BASELINE'
    && baseline.bit_exact_ok === true && baseline.zero_ssd_ok === true && complete(baseline)
    && Array.isArray(baseline.gate_failures) && !baseline.gate_failures.length;
  const pairedGatesOk = !paired || (validBaseline && report.summary.all_gates_passed === true);
  const candidates = [];
  const evaluatedArms = nonBaselineRows.length;

  for (let i = 0; i < nonBaselineRows.length; i++) {
    const { row, name } = nonBaselineRows[i];

    const rawBitExact = row.bit_exact !== undefined ? row.bit_exact : row.bit_exact_ok;
    const rawZeroSsd = row.zero_ssd !== undefined ? row.zero_ssd : row.zero_ssd_ok;
    const rawGain = row.gain_pct !== undefined
      ? row.gain_pct
      : (row.decode_tok_s_delta_pct !== undefined ? row.decode_tok_s_delta_pct : row.delta_pct);
    const gainPct = Number.isFinite(rawGain) ? rawGain : null;
    const status = typeof row.status === 'string' ? row.status.trim().toUpperCase() : null;
    const verdict = typeof row.verdict === 'string' ? row.verdict.trim().toUpperCase() : null;
    const gateFailures = Array.isArray(row.gate_failures) ? row.gate_failures : null;

    const reasons = [];
    const reasonSet = new Set();
    const addReason = (reason) => {
      if (!reasonSet.has(reason)) {
        reasonSet.add(reason);
        reasons.push(reason);
      }
    };

    if (gateFailures !== null && gateFailures.length > 0) {
      for (let j = 0; j < gateFailures.length; j++) {
        addReason(String(gateFailures[j]));
      }
    }
    // The Python runner separately decides HOLD, ROLLBACK, REJECT, and
    // PROMOTE. A small positive HOLD is not a winner. Legacy flat reports
    // may omit verdict, but a PASS string is never proof of either gate.
    if (report.mode !== 'execute') addReason('not_executed');
    if (!pairedGatesOk) addReason('paired_gates_failed');
    if ((paired || row.verdict !== undefined) && verdict !== 'PROMOTE') addReason(`verdict:${verdict}`);
    if (row.status !== undefined && status !== 'PASS') addReason(`status:${status}`);
    if ((paired || row.gate_failures !== undefined) && gateFailures === null) addReason('invalid_gate_failures');
    if (paired ? !complete(row) : row.all_runs_ok === false) addReason('incomplete_runs');
    if (row.arm?.wave32_kernels_build === true) addReason('different_engine_build');
    if (row.pswpin_delta_total || row.pswpout_delta_total) addReason('swap_activity');
    const explicitBitExact = typeof rawBitExact === 'boolean' ? rawBitExact : null;
    const explicitZeroSsd = typeof rawZeroSsd === 'boolean' ? rawZeroSsd : null;
    if (explicitBitExact !== true || (paired && row.bit_exact_ok !== true)) {
      addReason(explicitBitExact === null ? 'bit_exact_unverified' : 'bit_exact_failed');
    }
    if (explicitZeroSsd !== true || (paired && row.zero_ssd_ok !== true)) {
      addReason(explicitZeroSsd === null ? 'zero_ssd_unverified' : 'zero_ssd_failed');
    }
    if (!(gainPct > 0)) addReason('non_positive_gain');

    const envMap = extractArmEnv(row);
    const enabledFlags = [];
    let hasUncontrolledFlags = false;
    for (const key in envMap) {
      if (!Object.hasOwn(envMap, key)) continue;
      if (!OPTIN_FLAG_KEY_SET.has(key)) {
        hasUncontrolledFlags = true;
      } else if (TRUTHY_OPTIN_ENV_VALUES.has(envMap[key])) {
        enabledFlags.push(key);
      }
    }

    if (enabledFlags.length === 0) addReason('no_optin_flags_enabled');
    if (hasUncontrolledFlags) addReason('uncontrolled_flags');
    const candidate = { name, gainPct, bitExact: explicitBitExact, zeroSsd: explicitZeroSsd, verdict, status };
    if (reasons.length > 0) {
      rejected.push({ ...candidate, reasons });
      rejectedArmNames.push(name);
    } else {
      candidates.push({ candidate, enabledFlags });
    }
  }

  // Two individually faster arms do not prove their combination. Choose one
  // measured configuration, preferring fewer toggles on an exact tie.
  if (candidates.length > 1) candidates.sort(compareCandidateArms);
  if (candidates.length > 0) {
    const best = candidates[0];
    for (let i = 0; i < best.enabledFlags.length; i++) {
      winners[best.enabledFlags[i]] = '1';
    }
    promotedArmNames.push(best.candidate.name);
    for (let i = 1; i < candidates.length; i++) {
      const alt = candidates[i].candidate;
      rejected.push({ ...alt, reasons: ['not_best_measured_arm'] });
      rejectedArmNames.push(alt.name);
    }
  }

  return {
    winners,
    rejected,
    summary: {
      mode: report.mode ?? 'execute',
      totalArms: armRows.length,
      evaluatedArms,
      promotedArms: promotedArmNames,
      rejectedArms: rejectedArmNames,
      winnerCount: Object.keys(winners).length,
      allGatesPassed: paired ? validBaseline && report.summary.all_gates_passed === true : rejected.length === 0 && evaluatedArms > 0,
    },
  };
}

function validateSafeCliArg(value, fieldName) {
  if (value === undefined || value === null || value === '') return null;
  if (typeof value !== 'string') {
    throw new Error(`${fieldName} must be a string.`);
  }
  const trimmed = value.trim();
  if (!trimmed) return null;
  if (trimmed.includes('\0')) {
    throw new Error(`${fieldName} contains invalid NUL byte.`);
  }
  if (trimmed.startsWith('-')) {
    throw new Error(`${fieldName} must not start with '-'.`);
  }
  return trimmed;
}

/**
 * O(1) amortized bounded output accumulator (avoids O(N * 64KiB) string copy per chunk).
 * Decodes byte chunks with a streaming UTF-8 decoder so Japanese diagnostics split
 * across stdout/stderr data chunks are shown intact in the GUI instead of U+FFFD.
 */
function createBoundedOutputBuffer(maxChars = MAX_CAPTURED_OUTPUT_BYTES) {
  const chunks = [];
  let head = 0;
  let totalChars = 0;
  const decoder = new StringDecoder('utf8');

  const appendText = (text) => {
    if (!text) return;
    if (text.length >= maxChars) {
      chunks.length = 0;
      head = 0;
      chunks.push(text.slice(-maxChars));
      totalChars = maxChars;
      return;
    }
    chunks.push(text);
    totalChars += text.length;
    while (totalChars > maxChars && head < chunks.length) {
      const overflow = totalChars - maxChars;
      const first = chunks[head];
      if (first.length <= overflow) {
        totalChars -= first.length;
        chunks[head] = undefined;
        head += 1;
      } else {
        chunks[head] = first.slice(overflow);
        totalChars -= overflow;
        break;
      }
    }
    if (head > 64 && head * 2 >= chunks.length) {
      chunks.splice(0, head);
      head = 0;
    }
  };

  return {
    append(chunk) {
      if (Buffer.isBuffer(chunk) || ArrayBuffer.isView(chunk)) {
        appendText(decoder.write(chunk));
      } else {
        // A string chunk cannot complete pending partial UTF-8 bytes; drop the
        // trailing U+FFFD produced by decoder.end() instead of showing it in
        // the GUI A/B diagnostics (pristine emitted '警告: 本語ログ' as '警告: ���語ログ').
        appendText(decoder.end().replace(/\uFFFD$/, '') + String(chunk ?? ''));
      }
    },
    toString() {
      // An incomplete multi-byte sequence at stream end (killed subprocess)
      // yields a trailing U+FFFD from decoder.end(); drop it rather than
      // adding a replacement character to the GUI error text.
      const tail = decoder.end().replace(/\uFFFD$/, '');
      if (tail) appendText(tail);
      if (totalChars === 0 || head >= chunks.length) return '';
      let out = head === 0 ? chunks.join('') : chunks.slice(head).join('');
      // Bounded slicing can land between the two halves of a surrogate pair;
      // drop the orphan half instead of exposing an unpaired surrogate.
      if (out.length > 0) {
        const first = out.charCodeAt(0);
        if (first >= 0xDC00 && first <= 0xDFFF) out = out.slice(1);
      }
      if (out.length > 0) {
        const last = out.charCodeAt(out.length - 1);
        if (last >= 0xD800 && last <= 0xDBFF) out = out.slice(0, -1);
      }
      return out;
    },
  };
}

export function createOptinAbRunner({
  repoRoot = process.cwd(),
  storePath = null,
  onReload = null,
  spawnFn = spawn,
  env = process.env,
  cancelKillGraceMs = 3000,
} = {}) {
  const killGraceMs = Math.max(1, Math.floor(Number(cancelKillGraceMs) || 3000));
  let state = {
    status: 'idle',
    startedAt: null,
    finishedAt: null,
    dryRun: false,
    report: null,
    winners: {},
    rejected: [],
    summary: null,
    error: null,
  };
  let applying = false;
  let activeChild = null;
  let activeDone = null;
  let cancelRequested = false;
  let cancelTimer = null;

  function clearCancelTimer() {
    if (cancelTimer !== null) {
      clearTimeout(cancelTimer);
      cancelTimer = null;
    }
  }

  function getState() {
    return {
      status: state.status,
      startedAt: state.startedAt,
      finishedAt: state.finishedAt,
      dryRun: state.dryRun,
      report: state.report,
      winners: { ...state.winners },
      rejected: Array.isArray(state.rejected) ? state.rejected.map(r => ({ ...r })) : [],
      summary: state.summary ? { ...state.summary } : null,
      error: state.error,
    };
  }

  function resolveStore() {
    return storePath ?? resolveOptinStorePath(env);
  }

  function start({ model, engine, runs = 3, dryRun = false } = {}) {
    if (applying) return { ok: false, error: 'applying_winners', detail: 'Wait for the current reload to finish.' };
    if (state.status === 'running') {
      return { ok: false, error: 'already_running', detail: 'An A/B benchmark run is already in progress.', state: getState() };
    }

    const parsedRuns = Number(runs);
    if (!Number.isInteger(parsedRuns) || parsedRuns < 1 || parsedRuns > 20) {
      return { ok: false, error: 'invalid_runs', detail: 'runs must be an integer between 1 and 20.' };
    }

    let modelArg;
    let engineArg;
    try {
      modelArg = validateSafeCliArg(model, 'model');
      engineArg = validateSafeCliArg(engine, 'engine');
    } catch (err) {
      return { ok: false, error: 'invalid_argument', detail: err instanceof Error ? err.message : String(err) };
    }

    const isDryRun = Boolean(dryRun);
    if (!isDryRun && !modelArg) {
      return { ok: false, error: 'missing_model', detail: 'model path is required unless dryRun is true.' };
    }

    const resolvedRepoRoot = resolve(repoRoot);
    const scriptPath = resolve(resolvedRepoRoot, AB_SCRIPT_REL);
    if (!existsSync(scriptPath)) {
      return { ok: false, error: 'benchmark_script_not_found', detail: `Missing ${AB_SCRIPT_REL}` };
    }

    const outJsonPath = join(
      tmpdir(),
      `strata-rx7800xt-optin-ab-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}.json`,
    );

    const args = [scriptPath, '--runs', String(parsedRuns), '--out-json', outJsonPath];
    if (isDryRun) args.push('--dry-run');
    if (modelArg) args.push('--model', modelArg);
    if (engineArg) args.push('--engine', engineArg);

    clearCancelTimer();
    cancelRequested = false;
    state = {
      status: 'running',
      startedAt: new Date().toISOString(),
      finishedAt: null,
      dryRun: isDryRun,
      report: null,
      winners: {},
      rejected: [],
      summary: null,
      error: null,
    };

    activeDone = new Promise(resolveDone => {
      const stdoutBuf = createBoundedOutputBuffer(MAX_CAPTURED_OUTPUT_BYTES);
      const stderrBuf = createBoundedOutputBuffer(MAX_CAPTURED_OUTPUT_BYTES);
      let settled = false;

      const finish = (nextState) => {
        if (settled) return;
        settled = true;
        clearCancelTimer();
        cancelRequested = false;
        activeChild = null;
        try { rmSync(outJsonPath, { force: true }); } catch { /* ignore */ }
        state = nextState;
        resolveDone(getState());
      };

      let child;
      try {
        child = spawnFn('python3', args, {
          cwd: resolvedRepoRoot,
          shell: false,
          windowsHide: true,
          detached: process.platform !== 'win32',
          stdio: ['ignore', 'pipe', 'pipe'],
        });
      } catch (err) {
        finish({
          ...state,
          status: 'error',
          finishedAt: new Date().toISOString(),
          error: err instanceof Error ? err.message : String(err),
        });
        return;
      }

      activeChild = child;
      child.stdout?.on('data', chunk => { stdoutBuf.append(chunk); });
      child.stderr?.on('data', chunk => { stderrBuf.append(chunk); });

      child.on('error', err => {
        if (cancelRequested) {
          finish({
            ...state,
            status: 'canceled',
            finishedAt: new Date().toISOString(),
            error: 'A/B benchmark was canceled.',
          });
          return;
        }
        finish({
          ...state,
          status: 'error',
          finishedAt: new Date().toISOString(),
          error: err instanceof Error ? err.message : String(err),
        });
      });

      child.on('close', code => {
        if (settled) return;
        // A benchmark that exited 0 wrote its report before the GUI cancel landed:
        // never discard a successful run as canceled. A SIGTERM-killed child closes
        // with code === null and is still reported as canceled.
        if (cancelRequested && code !== 0) {
          finish({
            ...state,
            status: 'canceled',
            finishedAt: new Date().toISOString(),
            error: 'A/B benchmark was canceled.',
          });
          return;
        }
        let parsedReport = null;
        try {
          if (existsSync(outJsonPath)) {
            parsedReport = JSON.parse(readFileSync(outJsonPath, 'utf8'));
          }
        } catch {
          parsedReport = null;
        }

        const stderrText = stderrBuf.toString().trim();
        if (parsedReport && typeof parsedReport === 'object') {
          const evaluated = evaluateAbWinners(parsedReport);
          const modeMatches = parsedReport.mode === (isDryRun ? 'dry_run' : 'execute');
          const success = code === 0 && modeMatches;
          finish({
            ...state,
            status: success ? 'completed' : 'error',
            finishedAt: new Date().toISOString(),
            report: parsedReport,
            winners: success ? evaluated.winners : {},
            rejected: evaluated.rejected,
            summary: success ? evaluated.summary : { ...evaluated.summary, promotedArms: [], winnerCount: 0, allGatesPassed: false },
            error: !modeMatches ? 'Unexpected benchmark report mode.' : success ? null : (stderrText.slice(-500) || `Benchmark exited with code ${code}`),
          });
          return;
        }

        const errMsg = stderrText.slice(-500) || stdoutBuf.toString().trim().slice(-500) || `Benchmark process failed (exit ${code ?? 'unknown'}).`;
        finish({
          ...state,
          status: 'error',
          finishedAt: new Date().toISOString(),
          error: errMsg,
        });
      });
    });

    return { ok: true, state: getState(), done: activeDone };
  }

  async function applyWinners({ reload = false } = {}) {
    if (applying) return { ok: false, error: 'applying_winners', detail: 'Wait for the current reload to finish.' };
    if (state.status === 'running') {
      return { ok: false, error: 'benchmark_running', detail: 'Wait for the running A/B benchmark to finish before applying winners.' };
    }
    if (state.status !== 'completed' || !state.report) {
      return { ok: false, error: 'no_completed_run', detail: 'No completed A/B benchmark run available.' };
    }

    const winnerKeys = Object.keys(state.winners);
    if (state.dryRun || winnerKeys.length === 0) {
      return { ok: false, error: 'no_winners', detail: 'There is no measured winning configuration to apply.' };
    }
    const targetStorePath = resolveStore();
    const existing = loadOptinFlags(targetStorePath);
    for (const k in existing) {
      if (Object.hasOwn(existing, k) && existing[k] === '1' && state.winners[k] !== '1') {
        return { ok: false, error: 'untested_combination', detail: 'An existing flag is outside the winning configuration. Turn it off before applying.' };
      }
    }
    const merged = { ...existing, ...state.winners };
    const saved = saveOptinFlags(merged, targetStorePath);
    const normalized = normalizeOptinFlagsWithDefaults(saved);

    let reloaded = false;
    let reloadNote = null;
    if (reload === true) {
      if (typeof onReload === 'function') {
        try {
          applying = true;
          const res = await onReload({ reason: 'optin_ab_apply_winners', flags: normalized });
          reloaded = res?.reloaded !== false;
          reloadNote = typeof res?.reloadNote === 'string'
            ? res.reloadNote
            : (typeof res?.note === 'string' ? res.note : 'Engine reload triggered.');
        } catch (err) {
          reloaded = false;
          reloadNote = `Engine reload failed: ${err instanceof Error ? err.message : String(err)}`;
        } finally { applying = false; }
      } else {
        reloaded = false;
        reloadNote = 'No engine reload hook configured; restart or reload the active model to apply new flags.';
      }
    }

    return {
      ok: true,
      winners: { ...state.winners },
      appliedCount: winnerKeys.length,
      flags: normalized,
      savedFlags: saved,
      storePath: targetStorePath,
      reloaded,
      reloadNote,
    };
  }

  function cancel() {
    if (state.status !== 'running' || !activeChild) return false;
    const child = activeChild;
    // Only 'close' is pending for an already-terminated child; signalling its
    // process group could hit a recycled PID and rewrite a completed run.
    if (child.exitCode != null || child.signalCode != null) return false;
    cancelRequested = true;
    const killWith = (sig) => {
      // The Python A/B harness can spawn engine children; on Linux it leads its
      // own process group so cancel kills the whole group instead of leaving an
      // orphaned benchmark/GPU process behind after GUI cancellation.
      if (process.platform !== 'win32' && Number.isInteger(child.pid) && child.pid > 0) {
        try { process.kill(-child.pid, sig); return; } catch { /* fall back to child */ }
      }
      try { child.kill(sig); } catch { /* already exited */ }
    };
    killWith('SIGTERM');
    // Keep the child attached until 'close'/'error' so isRunning() and start()
    // stay accurate while termination is pending, and escalate if SIGTERM is ignored.
    if (cancelTimer === null) {
      cancelTimer = setTimeout(() => {
        cancelTimer = null;
        if (cancelRequested && activeChild === child && state.status === 'running') {
          killWith('SIGKILL');
        }
      }, killGraceMs);
      cancelTimer.unref?.();
    }
    return true;
  }

  return {
    getState,
    status: getState,
    start,
    cancel,
    dispose: cancel,
    applyWinners,
    waitForCompletion: () => activeDone,
    isRunning: () => activeChild !== null && state.status === 'running',
  };
}
