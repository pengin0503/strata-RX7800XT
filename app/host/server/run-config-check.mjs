/**
 * The run config of a model (strata-<model>.json in the installation folder) is the text file a power user can edit by hand:
 * every engine option goes in "args", every STRATA_* environment flag in "env", the rest are named keys. Changes apply the next
 * time the model starts. This checks the file BEFORE the model starts and says what is wrong in plain words, with the line, so a
 * typo is never a start that just fails.
 *
 * Errors (the start is held back until they are fixed): the file is not valid JSON, or a key the app knows has a value it cannot use.
 * Warnings (the start goes on): a key nothing reads (probably a typo; the nearest real name is offered), an option the app manages itself.
 *
 * Each issue is { level, code, key, line, params, message }: `code` and `params` are what the screen translates (src/lib/run-config-issues.ts),
 * `message` is the same sentence in English for logs and the Details of a refused start.
 */
import { NATIVE_FIELDS, NATIVE_SAMPLING_LIMITS, wholeSamplingField } from './native-settings.mjs';
import { isHy4 } from './hy4.mjs';
import { isInkling } from './inkling.mjs';
import { reportingOsRuntimeProfile, validateRuntimeEnvForProfile } from './rx7800xt/os-runtime-profile.mjs';
import { isRx7800Xt } from './windows-gpu.mjs';

/** Every top-level key a run config may carry: what setup writes, what serve/server.py reads, the app's own fields. */
export const KNOWN_KEYS = new Set([
  ...NATIVE_FIELDS.map(f => f.id),
  'exe', 'args', 'args_written', 'user_args', 'gpus_by', 'cwd', 'tokenizer', 'model_name', 'model', 'arch', 'log', 'lib_dirs', 'port', 'host', 'api_key', 'cuda', 'backend', 'gpu', 'gpus_asked',
  'gpu_roles', 'gpu_cards', 'gpu_none', 'gpu_policy', 'hip_ordinal', 'env', 'env_to_user', 'sampling', 'mcp_servers', 'mcpServers', 'before_load', 'before_load_ignore_failure',
  'before_load_strict', 'before_load_timeout_s', 'cors_origins', 'trusted_origins', 'allowed_hosts', 'open_browser', 'prevent_sleep',
  'max_queue', 'queue_timeout', 'max_tokens', 'min_tokens', 'answer_room', 'threads', 'replicas', 'replica_cpus', 'replica_load_tokens',
  'elastic', 'elastic_idle_s', 'elastic_mib', 'min_free_vram_mib', 'vram_segment_mib', 'slot_save_path', 'telemetry_read_key', 'batch_telemetry',
  'reasoning_effort', 'inkling_thinking_budget', 'inkling_budget_cap', 'reasoning_close_retry', 'think_eos_ban', 'reasoning_soft_landing', 'reasoning_loop_recovery', 'repeat_stop_tokens', 'tool_call_recovery', 'codex_compaction_cache',
  'codex_thread_titles', 'expert_profile_save', 'expert_profile_save_every', 'images', 'vision', 'mmproj', 'draft_vocab', 'ui_resource_profile',
  'nemochonk_dmtp5', 'nemochonk_vision', 'nemochonk_vision_device', 'vision_device', 'vision_mode', 'family', 'nemochonk_plan', 'nemochonk_vision_ram_gib', 'nemochonk_tier', 'conversation_cache_mib',
  'ui_vision_enabled', 'ui_vision_chosen', 'ui_context_chosen', 'ui_budget_work_gib', 'shape_title', 'component', 'native', 'uma', 'remote_expert_opt', 'diffusion_model', 'llm', 'vae', 'quant', 'type', 'url', 'timeout_s',
  'opencc']);

const NATIVE_FIELD_MAP = new Map(NATIVE_FIELDS.map(f => [f.id, f]));
const MANAGED_ARGS = new Set(['--host', '--port', '--api-key']);
const MANAGED_ARG_PREFIXES = [...MANAGED_ARGS].map(f => `${f}=`);
const BOOLS = new Set(['open_browser', 'prevent_sleep', 'elastic', 'env_to_user', 'gpus_asked', 'batch_telemetry', 'tool_call_recovery', 'think_eos_ban', 'reasoning_soft_landing', 'reasoning_loop_recovery', 'inkling_budget_cap']);
const NUMBERS = { port: [1, 65535], max_queue: [0, 4096], queue_timeout: [0.1, 600], threads: [1, 4096], elastic_idle_s: [0, 1e7], min_free_vram_mib: [0, 1e7], inkling_thinking_budget: [0, 1e7], conversation_cache_mib: [0, 1e7] };
const REASONING = ['low', 'medium', 'high', 'none', 'off'];
const HY4_REASONING = ['none', 'off', 'high', 'max'];
// The hand-edited file additionally accepts llama.cpp aliases and unsigned 32-bit seeds.
const SAMPLING = { ...NATIVE_SAMPLING_LIMITS, seed: [1, 4294967295] };
const SAMPLING_ALIASES = { repeat_penalty: 'repetition_penalty', repeat_last_n: 'penalty_last_n' };
const TRUTHY_ENV_RE = /^(?:1|true|on|yes)$/i;
const SAFE_CAP_KEYS = new Set(['elastic_mib', 'vram_segment_mib']);

function distance(a, b) {
  if (a.length < b.length) [a, b] = [b, a];
  const row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = row[0]; row[0] = i;
    for (let j = 1; j <= b.length; j++) { const keep = row[j]; row[j] = Math.min(row[j] + 1, row[j - 1] + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1)); prev = keep; }
  }
  return row[b.length];
}
/** The real key a mistyped one most likely meant, or null. */
export function nearestKey(key, known = KNOWN_KEYS) {
  if (typeof key !== 'string' || !key || key.length > 128 || !known) return null;
  const maxDist = Math.max(2, Math.floor(key.length / 4));
  let best = null, score = Infinity;
  const lower = key.toLowerCase().replace(/[-\s]/g, '_');
  for (const candidate of known) {
    if (typeof candidate !== 'string' || !candidate) continue;
    if (Math.abs(lower.length - candidate.length) > Math.min(maxDist, score)) continue;
    const d = lower === candidate ? 0 : distance(lower, candidate);
    if (d < score) { score = d; best = candidate; if (score === 0) break; }
  }
  return score <= maxDist ? best : null;
}

const stripBom = text => (text.charCodeAt(0) === 0xfeff ? text.slice(1) : text);

function lineAt(text, index) {
  let line = 1;
  const end = Math.min(index, text.length);
  for (let i = 0; i < end; i++) if (text.charCodeAt(i) === 10) line++;
  return line;
}

/** 1-based line of a top-level key in the text, or null.
 * Scans JSON tokens instead of matching line-start indentation, so compact single-line
 * configs and deeply indented keys still report the line in the plain-language notice. */
function lineOf(text, key) {
  if (typeof key !== 'string' || !key || key.length > 256) return null;
  const n = text.length;
  let i = 0;
  const ws = () => {
    while (i < n) {
      const c = text.charCodeAt(i);
      if (c === 32 || c === 9 || c === 10 || c === 13) i++;
      else break;
    }
  };
  ws();
  if (i >= n || text[i] !== '{') return null;
  i++;
  let found = null;
  while (i < n) {
    ws();
    if (text[i] === '}') break;
    if (text[i] === ',') { i++; continue; }
    if (text[i] !== '"') return null;
    const keyStart = i;
    i++;
    while (i < n && text[i] !== '"') i += text[i] === '\\' ? 2 : 1;
    if (i >= n) return null;
    const raw = text.slice(keyStart, ++i);
    ws();
    if (text[i] !== ':') return null;
    let name;
    try { name = JSON.parse(raw); } catch { return null; }
    if (name === key && found === null) found = lineAt(text, keyStart);
    i++;
    ws();
    let depth = 0, inStr = false;
    while (i < n) {
      const c = text[i];
      if (inStr) {
        if (c === '\\') { i += 2; continue; }
        if (c === '"') inStr = false;
        i++;
        continue;
      }
      if (c === '"') { inStr = true; i++; continue; }
      if (c === '{' || c === '[') depth++;
      else if (c === '}' || c === ']') { if (depth === 0) break; depth--; }
      else if (c === ',' && depth === 0) break;
      i++;
    }
  }
  return found;
}

const show = v => { const t = JSON.stringify(v); return t === undefined ? 'nothing' : t.length > 40 ? `${t.slice(0, 37)}…` : t; };

/**
 * Non-blocking RX 7800 XT (gfx1101) HIP environment safety checks.
 * Always flags GPU_MAX_HW_QUEUES on all platforms (degrades 16K prefill / hangs on TheRock #9306).
 * Only flags STRATA_HIP_GRAPH when enabled (=1/true/on/yes) on Windows (win32 / win11_wddm);
 * on Linux ROCm 10.2, STRATA_HIP_GRAPH=1 is safe and recommended.
 */
export function checkRx7800XtWin11Env(env, opts = {}) {
  if (!env || typeof env !== 'object' || Array.isArray(env)) return [];
  const warnings = [];
  const hwQueues = env.GPU_MAX_HW_QUEUES;
  if (typeof hwQueues === 'string' && hwQueues.trim() !== '') {
    warnings.push({
      level: 'warning',
      code: 'win11-hip-hw-queues',
      key: 'env',
      params: { name: 'GPU_MAX_HW_QUEUES', value: show(hwQueues) },
      message: 'GPU_MAX_HW_QUEUES is set; leave it unset to avoid HIP queue instability, 16K prefill regression, and ROCm queue hangs (TheRock #9306).',
    });
  }
  const platform = opts?.profile?.platform ?? opts?.platform ?? process.platform;
  const isWin = platform === 'win32' || opts?.profile?.id === 'win11_wddm' || opts?.profile === 'win11_wddm';
  const hipGraph = env.STRATA_HIP_GRAPH;
  if (isWin && typeof hipGraph === 'string' && TRUTHY_ENV_RE.test(hipGraph.trim())) {
    warnings.push({
      level: 'warning',
      code: 'win11-hip-graph',
      key: 'env',
      params: { name: 'STRATA_HIP_GRAPH', value: show(hipGraph) },
      message: 'STRATA_HIP_GRAPH=1 is unsafe on Windows 11 HIP (RX 7800 XT / gfx1101); set STRATA_HIP_GRAPH=0 or leave it unset.',
    });
  }
  return warnings;
}

function validateRunConfig(text, opts) {
  const { known = KNOWN_KEYS, hardware = null } = opts && typeof opts === 'object' ? opts : {};
  const clean = stripBom(String(text ?? ''));
  const issues = [];
  const add = (level, code, key, params, message) => issues.push({ level, code, key, line: key ? lineOf(clean, key) : null, params, message });
  const checkNumber = (key, field, n, [min, max], whole = false) => {
    if (Number.isFinite(n) && n >= min && n <= max && (!whole || Number.isInteger(n))) return;
    const value = show(n);
    if (min === Number.MIN_VALUE) {
      add('error', 'positive-range', key, { key: field, max, value }, `"${field}" must be greater than 0 and at most ${max}, not ${value}.`);
    } else {
      add('error', whole ? 'whole-range' : 'number-range', key, { key: field, min, max, value },
          `"${field}" must be a ${whole ? 'whole ' : ''}number from ${min} to ${max}, not ${value}.`);
    }
  };
  let config;
  try { config = JSON.parse(clean); }
  catch (e) {
    const position = /position (\d+)/.exec(e.message ?? '');
    const line = position ? lineAt(clean, Number(position[1])) : null;
    issues.push({
      level: 'error', code: 'json', key: null, line, params: { line: line ?? 0 },
      message: `The settings file is not valid JSON${line ? `; look near line ${line}` : ''}. Check for a missing comma between two entries, a comma after the last entry, or a missing quote.`,
    });
    return { ok: false, issues, config: null };
  }
  if (!config || typeof config !== 'object' || Array.isArray(config)) {
    issues.push({ level: 'error', code: 'not-object', key: null, line: null, params: {}, message: 'The settings file must hold one object, { … }, with the settings inside.' });
    return { ok: false, issues, config: null };
  }
  const hasRx7800Xt = Boolean((Array.isArray(hardware?.gpus) && hardware.gpus.some(g => g && isRx7800Xt(g))) || isRx7800Xt(hardware));
  const profile = hasRx7800Xt ? reportingOsRuntimeProfile(opts) : null;
  for (const [key, value] of Object.entries(config)) {
    if (!known.has(key) && !key.startsWith('ui_')) {   // ui_* are the app's own notes in the file (resource profile, picture device)
      const near = nearestKey(key, known);
      add('warning', near ? 'unknown-key-near' : 'unknown-key', key, { key, near: near ?? '' }, `"${key}" is not a setting Strata reads, so it is ignored.${near ? ` Did you mean "${near}"?` : ''}`);
      continue;
    }
    if (value === null) continue;
    if (key === 'args') {
      if (!Array.isArray(value) || value.some(v => typeof v !== 'string' || v.includes('\0'))) add('error', 'args-type', key, {}, '"args" must be a list of quoted text entries, for example ["--ple-io", "mmap"]. Numbers need quotes too.');
      else if (value.some(v => MANAGED_ARGS.has(v) || MANAGED_ARG_PREFIXES.some(p => v.startsWith(p)))) add('warning', 'args-managed', key, {}, 'Strata manages the network address, port and API key itself, so --host, --port and --api-key in "args" are not honoured.');
    } else if (key === 'env') {
      if (!value || typeof value !== 'object' || Array.isArray(value)) add('error', 'env-type', key, {}, '"env" must be an object of names with quoted text values, for example { "STRATA_X": "1" }.');
      else {
        const reportedEnv = new Set();
        for (const [name, v] of Object.entries(value)) {
          if (typeof v !== 'string' || name.includes('\0') || v.includes('\0')) add('error', 'env-value', key, { name }, `"env" entry ${name} must be quoted text, for example "1", not ${show(v)}.`);
        }
        if (profile?.platform === 'win32') {
          for (const w of checkRx7800XtWin11Env(value, { profile })) {
            add(w.level, w.code, w.key, w.params, w.message);
            if (w.params?.name) reportedEnv.add(w.params.name);
          }
        } else if (profile && typeof value.GPU_MAX_HW_QUEUES === 'string') {
          // Queue overrides are discouraged on all platforms; Linux ROCm 10.2 allows HIP graphs.
          const queue = { GPU_MAX_HW_QUEUES: value.GPU_MAX_HW_QUEUES };
          for (const v of validateRuntimeEnvForProfile(profile, queue).violations) {
            add('warning', 'rx7800xt-hip-hw-queues', key, { name: v.key, value: show(v.value) }, v.reasonEn);
            reportedEnv.add(v.key);
          }
        } else if (typeof value.GPU_MAX_HW_QUEUES === 'string' && value.GPU_MAX_HW_QUEUES.trim() !== '') {
          add('warning', 'rx7800xt-hip-hw-queues', key, { name: 'GPU_MAX_HW_QUEUES', value: show(value.GPU_MAX_HW_QUEUES) },
              'GPU_MAX_HW_QUEUES is set; leave it unset to avoid 16K prefill regression and ROCm HIP queue hangs (TheRock #9306).');
          reportedEnv.add('GPU_MAX_HW_QUEUES');
        }
        // D2 + gfx1101 invariants: check ALL forbidden env entries in a hand-edited config,
        // not just GPU_MAX_HW_QUEUES / Windows STRATA_HIP_GRAPH. The operating profile is used
        // when hardware is known; universal all-OS invariants apply even without hardware context.
        for (const v of validateRuntimeEnvForProfile(profile ?? 'linux_rocm_headless', value).violations) {
          if (reportedEnv.has(v.key)) continue;
          add('warning', 'rx7800xt-env-invariant', key, { name: v.key, value: v.value, reason: v.reasonEn },
              `"${v.key}" (${v.value}) violates an RX 7800 XT (gfx1101) runtime invariant: ${v.reasonEn}`);
        }
      }
    } else if (key === 'sampling') {
      if (!value || typeof value !== 'object' || Array.isArray(value)) add('error', 'sampling-type', key, {}, '"sampling" must be an object such as { "temperature": 0.7 }.');
      else for (const [name, n] of Object.entries(value)) {
        if (n === null) continue;
        if (name === 'experimental_speed_projection') { if (typeof n !== 'boolean') add('error', 'bool', key, { key: `sampling.${name}` }, `"sampling.${name}" must be true or false.`); continue; }
        if (name === 'strata_tune') {
          if (typeof n !== 'object' || Array.isArray(n)) add('error', 'object', key, { key: 'sampling.strata_tune' }, '"sampling.strata_tune" must be an object.');
          continue;
        }
        const canonical = Object.hasOwn(SAMPLING_ALIASES, name) ? SAMPLING_ALIASES[name] : name;
        if (name !== canonical && value[canonical] != null) {
          add('error', 'sampling-alias', key, { alias: name, canonical }, `"${name}" and "${canonical}" are the same setting. Keep only one.`);
          continue;
        }
        if (!Object.hasOwn(SAMPLING, canonical)) { add('warning', 'unknown-key', key, { key: `sampling.${name}`, near: '' }, `"sampling.${name}" is not a setting Strata reads, so it is ignored.`); continue; }
        checkNumber(key, `sampling.${name}`, n, SAMPLING[canonical], wholeSamplingField(canonical));
      }
    } else if (NATIVE_FIELD_MAP.has(key)) {
      const f = NATIVE_FIELD_MAP.get(key);
      if (value === '') continue;
      const maxVal = (key === 'parallel' && isInkling(config)) ? 64 : f.max;
      if (f.type === 'number' && (typeof value !== 'number' || !Number.isInteger(value) || value < f.min || value > maxVal)) add('error', 'whole-range', key, { key, min: f.min, max: maxVal, value: show(value) }, `"${key}" must be a whole number from ${f.min} to ${maxVal}, not ${show(value)}.`);
      else if (f.type === 'boolean' && typeof value !== 'boolean') add('error', 'bool', key, { key, value: show(value) }, `"${key}" must be true or false, not ${show(value)}.`);
      else if (f.type === 'enum' && !(key === 'drafting' && ((value === 'dfly2' && isHy4(config)) || (value === 'dspark' && isInkling(config)))) && !f.choices.includes(value)) add('error', 'choice', key, { key, choices: f.choices.join(', '), value: show(value) }, `"${key}" must be one of ${f.choices.join(', ')}, not ${show(value)}.`);
      else if (f.type === 'string' && (typeof value !== 'string' || value.length > 256 || value.includes('\0'))) add('error', 'text', key, { key }, `"${key}" must be text of at most 256 characters.`);
      else if (f.type === 'array') {
        const list = typeof value === 'string' ? value.split(',').map(v => v.trim()).filter(Boolean) : value;
        if (!Array.isArray(list) || list.length > 24 || list.some(v => typeof v !== 'string' || !v.trim() || v.length > 80 || v.includes('\0'))) add('error', 'text', key, { key }, `"${key}" must be a list of short names, for example ["chat", "coding"].`);
      }
      if (key === 'layer_split' && typeof value === 'string' && value !== 'auto') {
        const points = value.split(',').map(Number);
        if (!points.length || points.some((n, i) => !Number.isInteger(n) || n < 1 || n >= 48 || (i > 0 && n <= points[i - 1]))) add('error', 'layer-split', key, {}, '"layer_split" points must increase from 1 to 47, for example "16,32", or be "auto".');
      }
    } else if (BOOLS.has(key)) {
      if (typeof value !== 'boolean') add('error', 'bool', key, { key, value: show(value) }, `"${key}" must be true or false, not ${show(value)}.`);
    } else if (Object.hasOwn(NUMBERS, key)) {
      if (key === 'queue_timeout' && config.max_queue == null) add('error', 'requires', key, { key, needs: 'max_queue' }, '"queue_timeout" requires "max_queue".');
      checkNumber(key, key, value, NUMBERS[key], key === 'max_queue' || key === 'conversation_cache_mib');
    } else if (key === 'nemochonk_dmtp5' || key === 'nemochonk_vision') {   // NemoChonk-Nano-95B-A7B: drafting and vision shard paths
      if (typeof value !== 'string' || !value) add('error', 'text', key, { key }, `"${key}" must be the path of the ${key === 'nemochonk_dmtp5' ? 'DMTP5' : 'Vision'} shard file, in quotes.`);
    } else if (key === 'nemochonk_vision_device' || key === 'vision_device') {   // CPU default on discrete <40 GB (or <22 GiB in RX 7800 XT auto mode); explicit override allowed
      if (!['cpu', 'gpu'].includes(value)) add('error', 'choice', key, { key, choices: 'cpu, gpu', value: show(value) }, `"${key}" must be one of cpu, gpu, not ${show(value)}.`);
    } else if (key === 'vision_mode') {   // Strata 0.2.36 smart vision mode selector
      if (!['auto', 'cpu', 'gpu'].includes(value)) add('error', 'choice', key, { key, choices: 'auto, cpu, gpu', value: show(value) }, `"vision_mode" must be one of auto, cpu, gpu, not ${show(value)}.`);
    } else if (key === 'nemochonk_vision_ram_gib') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) add('error', 'number-range', key, { key, min: 0, max: 1024, value: show(value) }, `"nemochonk_vision_ram_gib" must be a non-negative number, not ${show(value)}.`);
    } else if (key === 'nemochonk_plan') {
      if (!value || typeof value !== 'object' || Array.isArray(value)) add('error', 'object', key, { key }, '"nemochonk_plan" must be an object.');
    } else if (key === 'family' || key === 'nemochonk_tier') {
      if (typeof value !== 'string' || !value) add('error', 'text', key, { key }, `"${key}" must be non-empty text.`);
    } else if (key === 'reasoning_effort') {
      const allowed = !isInkling(config) && isHy4(config) ? HY4_REASONING : REASONING;
      if (!allowed.includes(value)) add('error', 'choice', key, { key, choices: allowed.join(', '), value: show(value) }, `"reasoning_effort" must be one of ${allowed.join(', ')}, not ${show(value)}.`);
    } else if (key === 'gpu') {
      const ok = Number.isInteger(value) && value >= 0 || Array.isArray(value) && value.length > 0 && value.every(n => Number.isInteger(n) && n >= 0);
      if (!ok) add('error', 'gpu', key, {}, '"gpu" must be a graphics card number such as 0, or a list such as [0, 1].');
    } else if (profile && SAFE_CAP_KEYS.has(key) && Number.isFinite(value) && value > profile.vramCapMiB) {
      const capMib = profile.vramCapMiB;
      add('warning', 'rx7800xt-safe-hip-cap', key, { key, capMib, profile: profile.id, value: show(value) },
          `"${key}" (${value} MiB) exceeds the RX 7800 XT (gfx1101) safe HIP cap of ${capMib} MiB for ${profile.id}.`);
    }
  }
  const ok = !issues.some(i => i.level === 'error');
  return { ok, issues, config: ok ? config : null };
}

/**
 * `text` is the file as it is on disk. Returns { ok, issues } where ok means no errors (warnings may remain). Never throws.
 */
export function checkRunConfig(text, options) {
  const { ok, issues } = validateRunConfig(text, options);
  return { ok, issues };
}

/** Validate and parse one captured text value, so callers use the checked snapshot. */
export function checkAndParseRunConfig(text, options) {
  return validateRunConfig(text, options);
}

/** The English lines of the issues, `Line 12: …`, for the Details of a refused start. */
export function describeIssues(issues, level) {
  if (!Array.isArray(issues)) return [];
  return issues.filter(i => i && (!level || i.level === level)).map(i => `${i.line ? `Line ${i.line}: ` : ''}${i.message ?? ''}`);
}
