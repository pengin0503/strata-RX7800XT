/** #6778 / #6621: which model names a client sends are Strata's own catalog ids. The same rule as `strata serve` (terminal/serve/server.py check_model):
 *  a request that names one of these but not the loaded model gets a clear "not loaded" answer, while a placeholder another app sends ("gpt-4o", "claude-5-5-sonnet") is still
 *  served by the one loaded model (#5312). */
const PREFIXES = ['qwen4-', 'swift-', 'qwen36-', 'coder-', 'unsloth-', 'nvfp4-', 'inkling-2-mini', 'hy4-flash', 'qwen3.8-flash-next', 'qwen3.6-', 'qwen3.5-', 'ornith-1.5-'];
const SIZE_NAME = /^(?:(?:ud-)?i?q\d_[0-9a-z_]+(?:-v\d+)?|sq-\d+|gyro-[a-z])$/;
const FAMILY_PREFIX = /^(?:qwen3\.8-flash-next|qwen3\.6-35b-a3b|ornith-1\.5-35b-a3b|hy4-flash|inkling-2-mini)-/;

export const looksLikeStrataModelId = name => {
  if (typeof name !== 'string') return false;
  const asked = name.trim().toLowerCase();
  return !!asked && (PREFIXES.some(p => asked.startsWith(p)) || SIZE_NAME.test(asked));
};

/** True when `asked` is the loaded model's name with or without its family prefix ("qwen3.8-flash-next-iq3_s" and "iq3_s"). */
export const sameModelName = (asked, loaded) => {
  const left = String(asked ?? '').trim().toLowerCase();
  const right = String(loaded ?? '').trim().toLowerCase();
  // Strip at most one side. Identical quant suffixes on two differently
  // qualified names do not identify the same weights.
  return !!left && !!right && (left === right || left.replace(FAMILY_PREFIX, '') === right || right.replace(FAMILY_PREFIX, '') === left);
};

export const notLoadedMessage = (asked, loadedIds) => {
  const shown = String(asked).slice(0, 80);
  const ids = (loadedIds ?? []).filter(Boolean);
  if (!ids.length) return `The model "${shown}" is not loaded.`;
  return `The model "${shown}" is not loaded; currently serving ${ids.map(i => `"${i}"`).join(', ')}. Load "${shown}" in Strata, or send one of the loaded names as "model".`;
};
