/**
 * Does the installed engine read a model's files? The catalog (tools/strata_mcp.py, from setup.py's MODELS) names the first engine
 * that does (`engine_min`, e.g. Gyro: 0.1.45.1, because its expert files are native_experts v5 and the released 0.1.45 stops at v4).
 * An older engine would start the download and then fail on the files, so the app says "needs a newer engine" first.
 */
export function parseEngineVersion(value) {
  if (typeof value !== 'string' && !(typeof value === 'number' && Number.isFinite(value))) return null;
  const m = /^\s*v?(\d+(?:\.\d+){0,3})/.exec(String(value));
  if (!m) return null;
  const parts = m[1].split('.').map(Number);
  return parts.every(n => Number.isSafeInteger(n)) ? parts : null;
}

/** True when `installed` is known and older than `minimum`. An engine built from this checkout ('local') or one whose version cannot be read is never called too old. */
export function engineTooOld(installed, minimum, source = null) {
  if (!minimum || source === 'local') return false;
  const have = parseEngineVersion(installed), need = parseEngineVersion(minimum);
  if (!have || !need) return false;
  for (let i = 0; i < 4; i++) {
    const a = have[i] ?? 0, b = need[i] ?? 0;
    if (a !== b) return a < b;
  }
  return false;
}

/** The catalog with `needsNewerEngine` on every size the installed engine cannot read. */
export function markEngine(catalog, engine) {
  if (!catalog || !Array.isArray(catalog.families)) return catalog;
  const version = engine?.version ?? null, source = engine?.source ?? null;
  return {
    ...catalog,
    families: catalog.families.map(f => {
      if (!f || typeof f !== 'object') return f;
      const sizes = Array.isArray(f.sizes) ? f.sizes : [];
      return { ...f, sizes: sizes.map(s => (s && typeof s === 'object' ? { ...s, needsNewerEngine: engineTooOld(version, s.engine_min, source) } : s)) };
    }),
  };
}

/** The plain sentence for a refused install or load, or null when the engine is new enough. */
export function engineRefusal(catalog, modelId, engine) {
  if (!Array.isArray(catalog?.families)) return null;
  const size = catalog.families.flatMap(f => (Array.isArray(f?.sizes) ? f.sizes : [])).find(s => s?.id === modelId);
  if (!size?.needsNewerEngine) return null;
  return `This model needs a newer engine: ${size.model} needs engine ${size.engine_min} or newer, and this one is ${engine?.version ?? 'older'}. Update the engine in Settings, then try again.`;
}
