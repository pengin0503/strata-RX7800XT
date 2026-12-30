/** Shared opt-in flag spec parsing and load-failure recovery for the RX 7800 XT drawer. */

export interface OptinFlagSpec {
  key: string;
  label?: string;
  pr?: string;
  description?: string;
  defaultValue?: string;
  category?: string;
}
export type OptinFlagsMap = Record<string, boolean>;
export type OptinFlagsWireMap = Record<string, '0' | '1'>;

/** Used only before the server specs arrive or when the first spec fetch fails. */
export const FALLBACK_OPTIN_SPECS: readonly OptinFlagSpec[] = Object.freeze([
  'STRATA_Q8_INPLACE',
  'STRATA_HIP_MMVQ_IL',
  'STRATA_HIP_MMVQ_IL_RDNA3',
  'STRATA_HIP_BF16_SHORT_W32',
  'STRATA_PCIE_FAST_LINK',
].map(key => Object.freeze({ key })));

/**
 * Return an AbortSignal only while it is still live. An already-aborted refresh
 * controller must never be reused by an explicit user retry/apply: passing it to
 * a fetch would cancel the new request immediately and leave the GUI stuck.
 */
export function liveAbortSignal(signal?: AbortSignal | null): AbortSignal | undefined {
  return signal && !signal.aborted ? signal : undefined;
}

export function isFlagTruthy(v: unknown): boolean {
  if (typeof v === 'boolean') return v;
  if (typeof v === 'number') return v !== 0;
  if (typeof v === 'string') {
    const s = v.trim().toLowerCase();
    return s === '1' || s === 'true' || s === 'on' || s === 'yes';
  }
  return false;
}

/** Returns null when the response has no usable spec list so callers can keep their last known specs. */
export function parseOptinSpecs(raw: unknown): readonly OptinFlagSpec[] | null {
  if (!Array.isArray(raw)) return null;
  const seen = new Set<string>();
  const specs: OptinFlagSpec[] = [];
  for (const s of raw) {
    if (!s || typeof s !== 'object' || typeof s.key !== 'string' || !s.key.trim()) continue;
    if (seen.has(s.key)) continue;
    seen.add(s.key);
    specs.push(s as OptinFlagSpec);
  }
  return specs.length > 0 ? specs : null;
}

/** Keep the last known spec set on a failed refresh; fall back only when nothing was ever loaded. */
export function recoverOptinFlagSpecs(
  previous: readonly OptinFlagSpec[] | null | undefined,
): readonly OptinFlagSpec[] {
  return parseOptinSpecs(previous) ?? FALLBACK_OPTIN_SPECS;
}

/**
 * True when `candidate` looks like a partially degraded version of `known`:
 * it retains some previously known toggles but drops at least one, regardless of
 * whether added/unknown keys make it as long as or longer than `known`.
 * A wholly distinct replacement spec set (zero overlap) is not a degraded response.
 */
function isDegradedSpecResponse(
  candidate: readonly OptinFlagSpec[],
  known: readonly OptinFlagSpec[],
): boolean {
  const candidateKeys = new Set(candidate.map(spec => spec.key));
  let overlap = 0;
  for (const spec of known) {
    if (candidateKeys.has(spec.key)) overlap += 1;
  }
  return overlap > 0 && overlap < known.length;
}

/**
 * Resolve a spec payload from a successful response without silently shrinking to the
 * 5-flag fallback or to a degraded subset of the previously loaded toggles (which would
 * drop saved/draft flag keys on the next save).
 */
export function resolveOptinSpecPayload(
  raw: unknown,
  previous: readonly OptinFlagSpec[] | null | undefined,
): { specs: readonly OptinFlagSpec[]; usable: boolean } {
  const parsed = parseOptinSpecs(raw);
  const previousSpecs = parseOptinSpecs(previous);
  if (parsed && !(previousSpecs && isDegradedSpecResponse(parsed, previousSpecs))) {
    return { specs: parsed, usable: true };
  }
  return { specs: recoverOptinFlagSpecs(previous), usable: false };
}

/** Spec-derived offline/recovery presets so degraded refreshes keep full toggle coverage. */
export function deriveFallbackOptinPresets(
  specs: readonly OptinFlagSpec[],
): Readonly<Record<string, OptinFlagsWireMap>> {
  return {
    safe_default: Object.fromEntries(specs.map(spec => [spec.key, '0'])),
    vram_saver: Object.fromEntries(specs.map(spec => [spec.key, spec.key === 'STRATA_Q8_INPLACE' ? '1' : '0'])),
    max_experimental: Object.fromEntries(specs.map(spec => [spec.key, '1'])),
  };
}

export function normalizeOptinFlags(
  raw?: Partial<Record<string, boolean | number | string>> | null,
  specs: readonly OptinFlagSpec[] = FALLBACK_OPTIN_SPECS,
): OptinFlagsMap {
  const out: OptinFlagsMap = {};
  for (const spec of specs) out[spec.key] = isFlagTruthy(raw?.[spec.key]);
  return out;
}

export function serializeOptinFlags(
  flags: Readonly<OptinFlagsMap>,
  specs: readonly OptinFlagSpec[] = FALLBACK_OPTIN_SPECS,
): OptinFlagsWireMap {
  const out: OptinFlagsWireMap = {};
  for (const spec of specs) out[spec.key] = flags[spec.key] ? '1' : '0';
  return out;
}

export function flagsEqual(
  a: Readonly<OptinFlagsMap>,
  b: Readonly<OptinFlagsMap>,
  specs: readonly OptinFlagSpec[] = FALLBACK_OPTIN_SPECS,
): boolean {
  return specs.every(({ key }) => Boolean(a[key]) === Boolean(b[key]));
}

export interface OptinFlagFilter {
  query?: string;
  onlyEnabled?: boolean;
}

/**
 * Narrow the opt-in toggle list in the GUI by keyword (key, label, description,
 * category, PR) and/or enabled state without changing the saved/draft flag maps.
 */
export function filterOptinSpecs(
  specs: readonly OptinFlagSpec[],
  flags: Readonly<OptinFlagsMap>,
  { query = '', onlyEnabled = false }: OptinFlagFilter = {},
): readonly OptinFlagSpec[] {
  const needle = typeof query === 'string' ? query.trim().toLowerCase() : '';
  return specs.filter(spec => {
    if (onlyEnabled && !flags[spec.key]) return false;
    if (!needle) return true;
    return [spec.key, spec.label, spec.description, spec.category, spec.pr]
      .some(v => typeof v === 'string' && v.toLowerCase().includes(needle));
  });
}

/**
 * Rebase an unsaved opt-in draft onto freshly loaded saved flags: keep toggles the
 * person changed, and adopt server values for toggles they did not touch, so a
 * refresh never silently discards an in-progress edit.
 */
export function preserveOptinDraft(
  previousDraft: Readonly<OptinFlagsMap>,
  previousSaved: Readonly<OptinFlagsMap>,
  nextSaved: Readonly<OptinFlagsMap>,
  specs: readonly OptinFlagSpec[],
): OptinFlagsMap {
  const out: OptinFlagsMap = {};
  for (const { key } of specs) {
    const wasChanged = Boolean(previousDraft[key]) !== Boolean(previousSaved[key]);
    out[key] = wasChanged ? Boolean(previousDraft[key]) : Boolean(nextSaved[key]);
  }
  return out;
}
