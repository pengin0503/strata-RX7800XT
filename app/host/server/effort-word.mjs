/** The level of the menu "Reasoning effort" as the word for `reasoning_effort` that this model knows.
 * Adapted from upstream v0.2.45 app/host/server/effort-word.mjs: the upstream file imports five host model
 * modules (dsv41/glimmer/ling32/nemochonk/qwen4) that the fork does not have, so the same predicates and mapping
 * tables are kept here self-contained (model/quant-independent host backend use). */
const named = (instance, pattern) => pattern.test(String(instance?.model ?? instance?.apiModelId ?? instance?.modelId ?? ''));

function qwen4EffortWord(level) {
  const key = String(level ?? '').toLowerCase().replace(/[^a-z]/g, '');
  if (!key || key === 'undefined') return 'high';
  if (key === 'off' || key === 'none' || key === 'false') return 'off';
  if (key === 'low' || key === 'minimal') return 'low';
  if (key === 'high' || key === 'medium' || key === 'on' || key === 'true') return 'high';
  if (key === 'xhigh' || key === 'extrahigh' || key === 'max') return 'xhigh';
  return 'high';
}

function glimmerEffortWord(level) {
  const key = String(level ?? 'xhigh').toLowerCase();
  if (key === 'off' || key === 'none' || key === 'minimal' || key === 'low') return 'low';
  if (key === 'medium' || key === 'med') return 'medium';
  if (key === 'high') return 'high';
  return 'xhigh';
}

function dsv41EffortWord(level) {
  const key = String(level ?? 'high').toLowerCase();
  if (key === 'off' || key === 'none') return 'none';
  if (key === 'minimal' || key === 'low') return 'low';
  if (key === 'medium' || key === 'med') return 'medium';
  if (key === 'xhigh' || key === 'max' || key === 'maximum') return 'max';
  return 'high';
}

function ling32EffortWord(level) {
  const key = String(level ?? 'off').toLowerCase();
  return key === 'off' || key === 'none' || key === 'undefined' || key === '' ? 'none' : 'high';
}

function nemochonkEffortWord(level) {
  const key = String(level ?? 'high').toLowerCase();
  if (key === 'off' || key === 'none') return 'none';
  if (key === 'low' || key === 'minimal') return 'low';
  if (key === 'max' || key === 'xhigh' || key === 'maximum') return 'max';
  return 'high';
}

function isHy41TwoLevelModel(id) {
  const s = String(id ?? '').trim();
  if (!s) return false;
  return /gsq[-_]?rco/i.test(s) || /(?:^|[-_])(?:iq2_m|iq3_xxs|iq3_s|iq4_xs)$/i.test(s);
}

function isHy41TwoLevelInstance(inst) {
  const live = Array.isArray(inst?.reasoningEfforts)
    ? inst.reasoningEfforts
    : Array.isArray(inst?.metrics?.engine?.reasoning_efforts)
      ? inst.metrics.engine.reasoning_efforts
      : null;
  if (live && live.length > 0) return !live.includes('low') && !live.includes('max');
  return isHy41TwoLevelModel(inst?.model ?? inst?.apiModelId ?? inst?.modelId);
}

function hy41EffortWord(thinking, inst = null) {
  const k = String(thinking ?? 'high').trim().toLowerCase();
  if (k === 'off' || k === 'none' || k === 'no_think' || k === 'disabled' || k === 'false') return 'none';
  if (isHy41TwoLevelInstance(inst)) return 'high';
  if (k === 'low') return 'low';
  if (k === 'max' || k === 'xhigh' || k === 'maximum') return 'max';
  return 'high';
}

export function effortWord(instance, thinking) {
  const level = String(thinking).toLowerCase();
  if (instance?.arch === 'qwen4exp_q4_lite' || named(instance, /^qwen4-35b-a3b/i)) return qwen4EffortWord(level);
  if (/^deepseek/i.test(String(instance?.arch ?? '')) || named(instance, /^deepseek(?:-v4\.1-flash|41)/i)) return dsv41EffortWord(level);
  if (instance?.arch === 'muse-glimmer' || named(instance, /^(?:muse-glimmer|glimmer-)/i)) return glimmerEffortWord(level);
  if (instance?.arch === 'nemochonk' || named(instance, /^nemochonk/i)) return nemochonkEffortWord(level);
  if (instance?.arch === 'ling32' || named(instance, /^ling-3\.2-air/i)) return ling32EffortWord(level);
  if (instance?.arch === 'hy4-flash' || named(instance, /^hy4\.1-flash/i)) return hy41EffortWord(level, instance);
  if (instance?.arch === 'hy4flash' || named(instance, /^hy4-flash/i)) return { off: 'none', max: 'max', xhigh: 'max' }[level] ?? 'high';
  if (instance?.arch === 'inkling2_loop' || named(instance, /^inkling-2-mini/i)) return { off: 'none', xhigh: 'max' }[level] ?? level;
  return { off: 'none', max: 'high', xhigh: 'high' }[level] ?? level;
}
