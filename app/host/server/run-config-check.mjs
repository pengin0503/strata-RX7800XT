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
import { NATIVE_FIELDS } from './native-settings.mjs';
import { isHy4 } from './hy4.mjs';
import { isInkling } from './inkling.mjs';
import { RX_7800_XT_SAFE_HIP_CAP_MIB, isRx7800Xt } from './windows-gpu.mjs';

/** Every top-level key a run config may carry: what setup writes, what serve/server.py reads, the app's own fields. */
export const KNOWN_KEYS = new Set([
  ...NATIVE_FIELDS.map(f => f.id),
  'exe', 'args', 'args_written', 'user_args', 'gpus_by', 'cwd', 'tokenizer', 'model_name', 'model', 'arch', 'log', 'lib_dirs', 'port', 'host', 'api_key', 'cuda', 'backend', 'gpu', 'gpus_asked',
  'gpu_roles', 'gpu_cards', 'gpu_none', 'gpu_policy', 'hip_ordinal', 'env', 'env_to_user', 'sampling', 'mcp_servers', 'mcpServers', 'before_load', 'before_load_ignore_failure',
  'before_load_strict', 'before_load_timeout_s', 'cors_origins', 'trusted_origins', 'allowed_hosts', 'open_browser', 'prevent_sleep',
  'max_queue', 'queue_timeout', 'max_tokens', 'min_tokens', 'answer_room', 'threads', 'replicas', 'replica_cpus', 'replica_load_tokens',
  'elastic', 'elastic_idle_s', 'elastic_mib', 'min_free_vram_mib', 'vram_segment_mib', 'slot_save_path', 'telemetry_read_key', 'batch_telemetry',
  'reasoning_effort', 'inkling_thinking_budget', 'inkling_budget_cap', 'reasoning_close_retry', 'reasoning_loop_recovery', 'repeat_stop_tokens', 'tool_call_recovery', 'codex_compaction_cache',
  'codex_thread_titles', 'expert_profile_save', 'expert_profile_save_every', 'images', 'vision', 'mmproj', 'draft_vocab', 'ui_resource_profile',
  'ui_vision_enabled', 'ui_vision_chosen', 'ui_context_chosen', 'ui_budget_work_gib', 'shape_title', 'component', 'native', 'uma', 'remote_expert_opt', 'diffusion_model', 'llm', 'vae', 'quant', 'type', 'url', 'timeout_s',
]);

const NATIVE_FIELD_MAP = new Map(NATIVE_FIELDS.map(f => [f.id, f]));
const MANAGED_ARGS = new Set(['--host', '--port', '--api-key']);
const MANAGED_ARG_PREFIXES = [...MANAGED_ARGS].map(f => `${f}=`);
const BOOLS = new Set(['open_browser', 'prevent_sleep', 'elastic', 'env_to_user', 'gpus_asked', 'batch_telemetry', 'tool_call_recovery', 'reasoning_loop_recovery', 'inkling_budget_cap']);
const NUMBERS = { port: [1, 65535], max_queue: [0, 1e6], queue_timeout: [0, 1e6], threads: [1, 4096], elastic_idle_s: [0, 1e7], min_free_vram_mib: [0, 1e7], inkling_thinking_budget: [0, 1e7] };
const REASONING = ['low', 'medium', 'high', 'none', 'off'];
const HY4_REASONING = ['none', 'off', 'high', 'max'];
const SAMPLING = { temperature: [0, 10], top_p: [0, 1], top_k: [1, 64], min_p: [0, 1], presence_penalty: [-10, 10], repetition_penalty: [0, 10], repeat_penalty: [0, 10], frequency_penalty: [-10, 10], penalty_last_n: [0, 1048576], repeat_last_n: [0, 1048576], seed: [0, 4294967295] };
const WHOLE = new Set(['top_k', 'penalty_last_n', 'repeat_last_n', 'seed']);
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
    if (Math.abs(lower.length - candidate.length) > Math.min(maxDist, score)) continue;
    const d = lower === candidate ? 0 : distance(lower, candidate);
    if (d < score) { score = d; best = candidate; if (score === 0) break; }
  }
  return score <= maxDist ? best : null;
}

const escape = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const stripBom = text => (text.charCodeAt(0) === 0xfeff ? text.slice(1) : text);

function lineAt(text, index) {
  let line = 1;
  const end = Math.min(index, text.length);
  for (let i = 0; i < end; i++) if (text.charCodeAt(i) === 10) line++;
  return line;
}

/** 1-based line of a top-level key in the text, or null. */
function lineOf(text, key) {
  if (typeof key !== 'string' || !key || key.length > 256) return null;
  const m = new RegExp(`^[ \\t]{0,8}"${escape(key)}"\\s*:`, 'm').exec(text);
  return m ? lineAt(text, m.index) : null;
}

const show = v => { const t = JSON.stringify(v); return t === undefined ? 'nothing' : t.length > 40 ? `${t.slice(0, 37)}…` : t; };

/**
 * Non-blocking Windows 11 / RX 7800 XT (gfx1101) HIP environment safety checks.
 * Flags GPU_MAX_HW_QUEUES when set and STRATA_HIP_GRAPH when enabled (=1/true/on/yes).
 */
export function checkRx7800XtWin11Env(env) {
  if (!env || typeof env !== 'object' || Array.isArray(env)) return [];
  const warnings = [];
  const hwQueues = env.GPU_MAX_HW_QUEUES;
  if (typeof hwQueues === 'string' && hwQueues.trim() !== '') {
    warnings.push({
      level: 'warning',
      code: 'win11-hip-hw-queues',
      key: 'env',
      params: { name: 'GPU_MAX_HW_QUEUES', value: show(hwQueues) },
      message: 'GPU_MAX_HW_QUEUES is set; on Windows 11 RX 7800 XT (gfx1101) it should remain unset to avoid HIP queue instability.',
    });
  }
  const hipGraph = env.STRATA_HIP_GRAPH;
  if (typeof hipGraph === 'string' && TRUTHY_ENV_RE.test(hipGraph.trim())) {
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
        for (const [name, v] of Object.entries(value)) {
          if (typeof v !== 'string' || name.includes('\0') || v.includes('\0')) add('error', 'env-value', key, { name }, `"env" entry ${name} must be quoted text, for example "1", not ${show(v)}.`);
        }
        for (const w of checkRx7800XtWin11Env(value)) add(w.level, w.code, w.key, w.params, w.message);
      }
    } else if (key === 'sampling') {
      if (!value || typeof value !== 'object' || Array.isArray(value)) add('error', 'sampling-type', key, {}, '"sampling" must be an object such as { "temperature": 0.7 }.');
      else for (const [name, n] of Object.entries(value)) {
        if (n === null) continue;
        if (name === 'experimental_speed_projection') { if (typeof n !== 'boolean') add('error', 'bool', key, { key: `sampling.${name}` }, `"sampling.${name}" must be true or false.`); continue; }
        if (!Object.hasOwn(SAMPLING, name)) { add('warning', 'unknown-key', key, { key: `sampling.${name}`, near: '' }, `"sampling.${name}" is not a setting Strata reads, so it is ignored.`); continue; }
        const [lo, hi] = SAMPLING[name];
        const whole = WHOLE.has(name);
        if (typeof n !== 'number' || !Number.isFinite(n) || n < lo || n > hi || (whole && !Number.isInteger(n))) add('error', whole ? 'whole-range' : 'number-range', key, { key: `sampling.${name}`, min: lo, max: hi, value: show(n) }, `"sampling.${name}" must be ${whole ? 'a whole ' : 'a '}number from ${lo} to ${hi}, not ${show(n)}.`);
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
      const [lo, hi] = NUMBERS[key];
      if (typeof value !== 'number' || !Number.isFinite(value) || value < lo || value > hi) add('error', 'number-range', key, { key, min: lo, max: hi, value: show(value) }, `"${key}" must be a number from ${lo} to ${hi}, not ${show(value)}.`);
    } else if (key === 'reasoning_effort') {
      const allowed = !isInkling(config) && isHy4(config) ? HY4_REASONING : REASONING;
      if (!allowed.includes(value)) add('error', 'choice', key, { key, choices: allowed.join(', '), value: show(value) }, `"reasoning_effort" must be one of ${allowed.join(', ')}, not ${show(value)}.`);
    } else if (key === 'gpu') {
      const ok = Number.isInteger(value) && value >= 0 || Array.isArray(value) && value.length > 0 && value.every(n => Number.isInteger(n) && n >= 0);
      if (!ok) add('error', 'gpu', key, {}, '"gpu" must be a graphics card number such as 0, or a list such as [0, 1].');
    } else if (hasRx7800Xt && SAFE_CAP_KEYS.has(key) && typeof value === 'number' && Number.isFinite(value) && value > RX_7800_XT_SAFE_HIP_CAP_MIB) {
      add('warning', 'rx7800xt-safe-hip-cap', key, { key, capMib: RX_7800_XT_SAFE_HIP_CAP_MIB, value: show(value) }, `"${key}" (${value} MiB) exceeds the RX 7800 XT (gfx1101) Windows 11 safe HIP cap of ${RX_7800_XT_SAFE_HIP_CAP_MIB} MiB.`);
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
