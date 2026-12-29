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
  const specs = raw.filter((s): s is OptinFlagSpec =>
    Boolean(s) && typeof s === 'object' && typeof s.key === 'string' && Boolean(s.key.trim()));
  return specs.length > 0 ? specs : null;
}

/** Keep the last known spec set on a failed refresh; fall back only when nothing was ever loaded. */
export function recoverOptinFlagSpecs(
  previous: readonly OptinFlagSpec[] | null | undefined,
): readonly OptinFlagSpec[] {
  return parseOptinSpecs(previous) ?? FALLBACK_OPTIN_SPECS;
}

/** Resolve a spec payload from a successful response without silently shrinking to the 5-flag fallback. */
export function resolveOptinSpecPayload(
  raw: unknown,
  previous: readonly OptinFlagSpec[] | null | undefined,
): { specs: readonly OptinFlagSpec[]; usable: boolean } {
  const parsed = parseOptinSpecs(raw);
  if (parsed) return { specs: parsed, usable: true };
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
