import { OS_RUNTIME_PROFILES, reportingOsRuntimeProfile } from './os-runtime-profile.mjs';

export const VRAM_CAP_KEYS = Object.freeze([
  'STRATA_VRAM_CAP_MIB', 'STRATA_HIP_SAFE_CAP_MIB', 'STRATA_SAFE_HIP_CAP_MIB',
]);

// Keep the budget in integer MiB. A manual limit may tighten the reserve,
// including for launchers that still supply one of the earlier variable names.
export function explicitVramCapMiB(env) {
  let cap = null;
  for (const key of VRAM_CAP_KEYS) {
    const value = String(env?.[key] ?? '').trim();
    if (!/^\d+$/.test(value)) continue;
    const n = Number(value);
    if (Number.isSafeInteger(n) && n > 0 && n <= 1048576 && (cap === null || n < cap)) cap = n;
  }
  return cap;
}

// KFD accepts only positive integer MiB. Check every alias before a
// running model is stopped. The driver reads the selected RX's DRM
// connectors, so DISPLAY on the iGPU alone must not lower its budget.
export function kfdVramCapEnv(env) {
  const max = OS_RUNTIME_PROFILES.linux_rocm_headless.vramCapMiB;
  for (const key of VRAM_CAP_KEYS) {
    const raw = env[key];
    if (raw === undefined) continue;
    if (!/^[0-9]+$/.test(raw) || Number(raw) < 1 || Number(raw) > max) {
      throw new RangeError(`${key} must be an integer in [1, ${max}]`);
    }
  }
  const display = String(env.STRATA_OS_PROFILE ?? '').trim() === 'linux_rocm_display'
    || /^(1|yes|true|on)$/i.test(String(env.STRATA_DGPU_DISPLAY ?? '').trim());
  const explicit = explicitVramCapMiB(env);
  if (!display && explicit === null) return {};
  const cap = Math.min(explicit ?? max, display ? OS_RUNTIME_PROFILES.linux_rocm_display.vramCapMiB : max);
  return Object.fromEntries(VRAM_CAP_KEYS.map(key => [key, String(cap)]));
}

export function vramCapMiBForProfile(profile, env) {
  return Math.min(profile.vramCapMiB, explicitVramCapMiB(env) ?? Infinity);
}

// Host services share a startup snapshot. Allow diagnostics to load on an
// unsupported host without selecting another OS profile for a live launch.
const hostProfile = reportingOsRuntimeProfile();
export const VRAM_CAP_MIB = hostProfile
  ? vramCapMiBForProfile(hostProfile, process.env)
  : Math.min(...Object.values(OS_RUNTIME_PROFILES).map(p => p.vramCapMiB));
export const VRAM_CAP_GIB = VRAM_CAP_MIB / 1024;
