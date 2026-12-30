import { memo, useCallback, useEffect, useId, useMemo, useRef, useState, type CSSProperties } from 'react';
import { Btn, Dialog, Panel, PanelHead, Pill, Seg } from '../ui';
import { api } from '../../lib/client';
import { tr } from '../../lib/i18n';
import { useStore } from '../../lib/store';
import { plainFailureText } from '../../lib/plain-errors';
import en from '../../locales/rx7800xt-en.json';
import ja from '../../locales/rx7800xt-ja.json';
import type { Rx7800XtHealth, Rx7800XtHealthLevel } from './Rx7800XtHeaderPill';
import { Rx7800XtMixDesktopBar } from './Rx7800XtMixDesktopBar';
import { Rx7800XtActiveOptStrip } from './Rx7800XtActiveOptStrip';
import { Rx7800XtZeroCliWizard } from './Rx7800XtZeroCliWizard';
import { Rx7800XtZeroCliJobsPanel } from './Rx7800XtZeroCliJobsPanel';
import { Rx7800XtZeroCliDoctorPanel } from './Rx7800XtZeroCliDoctorPanel';
import {
  deriveFallbackOptinPresets,
  FALLBACK_OPTIN_SPECS,
  flagsEqual,
  filterOptinSpecs,
  isFlagTruthy,
  liveAbortSignal,
  normalizeOptinFlags,
  parseOptinSpecs,
  preserveOptinDraft,
  recoverOptinFlagSpecs,
  resolveOptinSpecPayload,
  serializeOptinFlags,
  type OptinFlagSpec,
  type OptinFlagsMap,
} from './optin-flag-recovery';

type DrawerTab = 'health' | 'tune' | 'tools';
type UltraKpiLevel = 'GREEN' | 'YELLOW' | 'RED' | 'UNKNOWN';
type GovernorState = 'normal' | 'guarded' | 'degraded' | 'critical';
type Rx7800XtLocaleKey = keyof typeof en;
type PillTone = 'accent' | 'warn' | 'danger' | 'plain';
type OptinFlagsWireMap = Record<string, '0' | '1'>;
type AbRunStatus = 'idle' | 'running' | 'completed' | 'failed' | 'canceled';

interface ProfileItem { id: string; name: string; labelKey?: Rx7800XtLocaleKey; active?: boolean; }
interface ProfilesResponse { activeId?: string; mtpEnabled?: boolean; mtpRefreshDate?: string; profiles: ProfileItem[]; }
interface BootCheckItem { id: string; label: string; ok: boolean; detail: string; }
interface BootCheckResponse { ok: boolean; items: BootCheckItem[]; }
interface TelemetryResponse {
  source?: string;
  tbp_watts?: number | null;
  t_mem_c?: number | null;
  vram_global_used_mib?: number | null;
  dxgi_budget_mib?: number | null;
  ladder_state?: string;
  session_jpy?: number;
}
interface BilingualText {
  ja: string;
  en: string;
}
interface UltraTelemetryAlert {
  id: string;
  kpi: string;
  code: string;
  severity: UltraKpiLevel;
  title: BilingualText;
  message: BilingualText;
  action: BilingualText;
}
interface UltraTelemetryResponse {
  schemaVersion?: string;
  overall?: {
    level?: UltraKpiLevel;
    scorePct?: number;
    achievedCount?: number;
    evaluatedCount?: number;
    totalKpis?: number;
    allGreen?: boolean;
    statusLabel?: BilingualText;
  };
  kpis?: {
    context?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      targetCtxTokens?: number;
      effectiveCtxTokens?: number | null;
      activeCtxTokens?: number | null;
      zeroSsdMaintained?: boolean;
    };
    cacheHit?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      targetHitRatePct?: number;
      hitRatePct?: number | null;
      topMissReason?: string | null;
    };
    thinkingReduction?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      targetReductionPct?: number;
      reductionPct?: number | null;
      nrpSavedTokens?: number | null;
      earlyExitCount?: number;
      qualityAlerts?: number;
    };
    vramPacking?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      vramCapGib?: number;
      vramCapMib?: number;
      vramUsedGib?: number | null;
      vramUsedMib?: number | null;
      packingPct?: number | null;
      expertResidencyPct?: number | null;
      capExceeded?: boolean;
    };
    hostRamHeadroom?: {
      level?: UltraKpiLevel;
      achieved?: boolean;
      totalRamGib?: number;
      freeRamGib?: number | null;
      greenMinFreeGib?: number;
    };
  };
  alerts?: UltraTelemetryAlert[];
  drawer?: {
    level?: UltraKpiLevel;
    achieved_kpis?: string;
    zero_ssd_ok?: boolean;
    ctx_tokens?: number | null;
    cache_hit_pct?: number | null;
    thinking_reduction_pct?: number | null;
    vram_packing_pct?: number | null;
    expert_residency_pct?: number | null;
    free_ram_gib?: number | null;
  };
  pareto?: {
    dominant?: boolean;
    tier?: string;
    label?: BilingualText;
  };
}
interface GovernorStatusResponse {
  state?: GovernorState;
  reserveMode?: 'default' | 'heavy_dev' | string;
  reservedFreeRamGiB?: number;
  cpuWorkers?: number;
  kvFormat?: string;
  kvSwitchProposed?: boolean;
  inferenceProcessPreserved?: boolean;
  telemetry?: {
    totalRamGiB?: number;
    freeRamGiB?: number;
    vramUsedGiB?: number;
  };
  invariants?: {
    zeroSsd?: boolean;
    vramSafe?: boolean;
    ramHeadroomOk?: boolean;
  };
}
interface OptinFlagsResponse {
  specs?: OptinFlagSpec[];
  presets?: Record<string, OptinFlagsWireMap>;
  flags?: Partial<Record<string, boolean | number | string>>;
  savedFlags?: Partial<Record<string, boolean | number | string>>;
  activeAutoFlags?: Record<string, string | number | boolean>;
  effectiveEnv?: Record<string, string | number | boolean>;
  effectiveFlags?: Record<string, string | number | boolean> | string[];
  activeFlags?: Record<string, string | number | boolean> | string[];
  baselineFlags?: Record<string, string | number | boolean>;
  reloaded?: boolean;
  reloadNote?: string | null;
  updatedAt?: string;
}
interface OptinAbArmResult {
  arm?: string | { name?: string; is_baseline?: boolean };
  name?: string;
  flag?: string;
  gain_pct?: number | null;
  decode_tok_s_delta_pct?: number | null;
  speedupPct?: number | null;
  deltaPct?: number | null;
  speedup_pct?: number | null;
  delta_pct?: number | null;
  bitExact?: boolean | null;
  bit_exact?: boolean | null;
  bit_exact_ok?: boolean | null;
  bitExactOk?: boolean | null;
  zeroSsd?: boolean | null;
  zero_ssd?: boolean | null;
  zero_ssd_ok?: boolean | null;
  zeroSsdOk?: boolean | null;
  winner?: boolean;
}
interface OptinAbStatusResponse {
  status?: AbRunStatus | string;
  dryRun?: boolean;
  runs?: number;
  results?: OptinAbArmResult[];
  arms?: OptinAbArmResult[];
  report?: {
    mode?: string;
    arms?: OptinAbArmResult[];
    summary?: {
      arms?: OptinAbArmResult[];
    };
  } | null;
  winners?: string[] | Record<string, boolean | number | string>;
  error?: string | null;
  updatedAt?: string;
}

const TEMPLATE_VAR_RE = /\{(\d+)\}/g;

const PROFILE_FALLBACK_KEYS: Readonly<Record<string, Rx7800XtLocaleKey>> = {
  balanced_40_40_20: 'presetBalanced404020',
  vram_fast_256k: 'presetVramFast256k',
  max_ctx_1m: 'presetMaxCtx1m',
};

const GOVERNOR_STATE_KEYS: Readonly<Record<GovernorState, Rx7800XtLocaleKey>> = {
  normal: 'ultraGovernorNormal',
  guarded: 'ultraGovernorGuarded',
  degraded: 'ultraGovernorDegraded',
  critical: 'ultraGovernorCritical',
};

const LEVEL_TEXT_KEYS: Readonly<Record<string, Rx7800XtLocaleKey>> = {
  GREEN: 'levelGreen',
  YELLOW: 'levelYellow',
  ORANGE: 'levelOrange',
  RED: 'levelRed',
};

const AB_STATUS_KEYS: Readonly<Record<AbRunStatus, Rx7800XtLocaleKey>> = {
  idle: 'abStatusIdle',
  running: 'abStatusRunning',
  completed: 'abStatusCompleted',
  failed: 'abStatusFailed',
  canceled: 'abStatusCanceled',
};

/** Localized descriptions for the original five flags; newer server specs fall back to their own description. */
const OPTIN_DESC_KEYS: Readonly<Record<string, Rx7800XtLocaleKey>> = {
  STRATA_Q8_INPLACE: 'optinFlagQ8InplaceDesc',
  STRATA_HIP_MMVQ_IL: 'optinFlagMmvqIlDesc',
  STRATA_HIP_MMVQ_IL_RDNA3: 'optinFlagMmvqIlRdna3Desc',
  STRATA_HIP_BF16_SHORT_W32: 'optinFlagBf16ShortW32Desc',
  STRATA_PCIE_FAST_LINK: 'optinFlagPcieFastLinkDesc',
};

const OPTIN_PRESET_LABEL_KEYS: Readonly<Record<string, Rx7800XtLocaleKey>> = {
  safe_default: 'optinPresetSafe',
  vram_saver: 'optinPresetVram',
  max_experimental: 'optinPresetAll',
};
const OPTIN_PRESET_ORDER: readonly string[] = ['safe_default', 'vram_saver', 'max_experimental'];

const BASELINE_ACTIVE_FLAGS: readonly string[] = [
  'STRATA_HIP_GRAPH=1',
  'STRATA_HIPBLASLT_TABLE=on',
  'STRATA_HIP_SAFE_CAP_MIB=15872',
];

const METRIC_ROW_STYLE: CSSProperties = { paddingBlock: 6 };
const M0_STYLE: CSSProperties = { margin: 0 };
const STACK_GAP_14: CSSProperties = { gap: 14 };
const STACK_GAP_12: CSSProperties = { gap: 12 };
const STACK_GAP_8: CSSProperties = { gap: 8 };
const STACK_GAP_2: CSSProperties = { gap: 2 };
const DL_STYLE: CSSProperties = { gap: 2, marginTop: 8, marginBottom: 0 };
const ROW_WRAP_8: CSSProperties = { gap: 8, flexWrap: 'wrap' };
const ROW_WRAP_6: CSSProperties = { gap: 6, flexWrap: 'wrap' };
const ALERT_HEADER_STYLE: CSSProperties = { gap: 6, alignItems: 'center', flexWrap: 'wrap' };
const ACTION_ROW_STYLE: CSSProperties = { gap: 8, marginTop: 10, flexWrap: 'wrap' };
const MT10_STYLE: CSSProperties = { marginTop: 10 };
const MT12_STYLE: CSSProperties = { marginTop: 12 };
const PROFILES_LIST_STYLE: CSSProperties = { gap: 8, marginTop: 8 };
const OPTIN_ROW_STYLE: CSSProperties = { gap: 10, alignItems: 'center', paddingBlock: 4 };
const OPTIN_TEXT_STYLE: CSSProperties = { minWidth: 0, flex: 1 };
const ACTIVE_FLAGS_ROW_STYLE: CSSProperties = { gap: 6, flexWrap: 'wrap', marginTop: 6 };
const AB_TABLE_STYLE: CSSProperties = { width: '100%', fontSize: 12 };

function formatTemplate(template: string, values?: readonly unknown[]): string {
  if (!values) return template;
  return template.replace(TEMPLATE_VAR_RE, (_, index) => String(values[Number(index)] ?? ''));
}

function rxText(language: string | undefined, key: Rx7800XtLocaleKey, values?: readonly unknown[]): string {
  if (!language || language === 'ja') {
    const translated = tr(en[key], values);
    const englishDefault = formatTemplate(en[key], values);
    return translated !== englishDefault ? translated : formatTemplate(ja[key], values);
  }
  return tr(en[key], values);
}

function isFin(v: unknown): v is number {
  return typeof v === 'number' && Number.isFinite(v);
}

function firstFin(...vals: unknown[]): number | null {
  for (const v of vals) {
    if (isFin(v)) return v;
  }
  return null;
}

function extractActiveFlagEntries(
  resp: OptinFlagsResponse | null,
  savedFlags: Readonly<OptinFlagsMap>,
  optinFlagKeySet: ReadonlySet<string>,
): { label: string; isOptin: boolean }[] {
  const seen = new Map<string, { label: string; isOptin: boolean }>();

  const addEntry = (key: string, val: string) => {
    const trimmedKey = key.trim();
    if (!trimmedKey) return;
    seen.set(trimmedKey, {
      label: `${trimmedKey}=${val}`,
      isOptin: optinFlagKeySet.has(trimmedKey),
    });
  };

  const ingest = (source?: Record<string, string | number | boolean> | string[]) => {
    if (!source) return;
    if (Array.isArray(source)) {
      for (const item of source) {
        if (typeof item !== 'string' || !item.trim()) continue;
        const eq = item.indexOf('=');
        if (eq > 0) {
          addEntry(item.slice(0, eq), item.slice(eq + 1));
        } else {
          addEntry(item, '1');
        }
      }
      return;
    }
    for (const [k, v] of Object.entries(source)) {
      if (v === false || v === null || v === undefined || v === '' || v === 0 || v === '0' || v === 'off') {
        seen.delete(k.trim());
        continue;
      }
      addEntry(k, typeof v === 'boolean' ? '1' : String(v));
    }
  };

  for (const base of BASELINE_ACTIVE_FLAGS) {
    const eq = base.indexOf('=');
    addEntry(base.slice(0, eq), base.slice(eq + 1));
  }
  ingest(resp?.activeAutoFlags);
  ingest(resp?.baselineFlags);
  ingest(resp?.effectiveEnv ?? resp?.effectiveFlags ?? resp?.activeFlags);

  for (const key of optinFlagKeySet) {
    if (savedFlags[key]) {
      addEntry(key, '1');
    } else if (!resp?.effectiveEnv && !resp?.effectiveFlags && !resp?.activeFlags) {
      seen.delete(key);
    }
  }

  return Array.from(seen.values());
}

function extractAbArmName(row: OptinAbArmResult, idx: number): string {
  if (typeof row.arm === 'string' && row.arm.trim()) return row.arm.trim();
  if (row.arm && typeof row.arm === 'object' && typeof row.arm.name === 'string' && row.arm.name.trim()) {
    return row.arm.name.trim();
  }
  if (typeof row.name === 'string' && row.name.trim()) return row.name.trim();
  if (typeof row.flag === 'string' && row.flag.trim()) return row.flag.trim();
  return `#${idx + 1}`;
}

function extractAbWinners(raw?: OptinAbStatusResponse['winners']): string[] {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.filter((w): w is string => typeof w === 'string' && w.trim().length > 0);
  }
  if (typeof raw === 'object') {
    return Object.entries(raw)
      .filter(([, v]) => isFlagTruthy(v))
      .map(([k]) => k);
  }
  return [];
}

function normalizeAbStatus(raw?: string): AbRunStatus {
  const s = (raw ?? '').trim().toLowerCase();
  if (s === 'running' || s === 'in_progress') return 'running';
  if (s === 'completed' || s === 'done' || s === 'ok' || s === 'passed') return 'completed';
  if (s === 'failed' || s === 'error') return 'failed';
  if (s === 'canceled' || s === 'cancelled') return 'canceled';
  return 'idle';
}

function abStatusTone(status: AbRunStatus): PillTone {
  if (status === 'completed') return 'accent';
  if (status === 'running') return 'warn';
  if (status === 'failed') return 'danger';
  return 'plain';
}

function formatDeltaPct(val: number | null): string {
  if (!isFin(val)) return '—';
  return `${val >= 0 ? '+' : ''}${val.toFixed(1)}%`;
}

function firstBool(...vals: unknown[]): boolean | null {
  for (const v of vals) {
    if (typeof v === 'boolean') return v;
  }
  return null;
}

function profileLabel(language: string | undefined, profile: ProfileItem): string {
  if (profile.labelKey && Object.prototype.hasOwnProperty.call(en, profile.labelKey)) {
    return rxText(language, profile.labelKey);
  }
  const fallbackKey = PROFILE_FALLBACK_KEYS[profile.id];
  if (fallbackKey && Object.prototype.hasOwnProperty.call(en, fallbackKey)) {
    return rxText(language, fallbackKey);
  }
  return profile.name;
}

function levelTone(level?: Rx7800XtHealthLevel | UltraKpiLevel): PillTone {
  if (level === 'GREEN') return 'accent';
  if (level === 'YELLOW' || level === 'ORANGE') return 'warn';
  if (level === 'RED') return 'danger';
  return 'plain';
}

function formatTokensCompact(tokens?: number | null): string {
  if (!isFin(tokens) || tokens < 0) return '—';
  if (tokens >= 1000 && tokens % 1000 === 0) return `${Math.round(tokens / 1000)}K`;
  return Math.round(tokens).toLocaleString('en-US');
}

const MetricRow = memo(function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="row row--between" style={METRIC_ROW_STYLE}>
      <dt className="small muted">{label}</dt>
      <dd className="strong num" style={M0_STYLE}>{value}</dd>
    </div>
  );
});

export function Rx7800XtDrawer({
  open,
  onClose,
  health,
  onRefreshHealth,
}: {
  open: boolean;
  onClose: () => void;
  health: Rx7800XtHealth | null;
  onRefreshHealth: () => void;
}) {
  const language = useStore((s) => s.language);
  const t = useCallback(
    (key: Rx7800XtLocaleKey, values?: readonly unknown[]) => rxText(language, key, values),
    [language],
  );
  const panelId = useId();
  const activeFlagsId = useId();
  const mountedRef = useRef(true);
  const busyRef = useRef(false);
  const refreshAbortRef = useRef<AbortController | null>(null);
  const [tab, setTab] = useState<DrawerTab>('health');
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [profiles, setProfiles] = useState<ProfilesResponse | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [bootCheck, setBootCheck] = useState<BootCheckResponse | null>(null);
  const [ultraTelemetry, setUltraTelemetry] = useState<UltraTelemetryResponse | null>(null);
  const [governorStatus, setGovernorStatus] = useState<GovernorStatusResponse | null>(null);
  const [optinResp, setOptinResp] = useState<OptinFlagsResponse | null>(null);
  const [lastOptinSpecs, setLastOptinSpecs] = useState<readonly OptinFlagSpec[]>(FALLBACK_OPTIN_SPECS);
  const lastOptinSpecsRef = useRef<readonly OptinFlagSpec[]>(FALLBACK_OPTIN_SPECS);
  const [optinLoadError, setOptinLoadError] = useState('');
  const [savedOptinFlags, setSavedOptinFlags] = useState<OptinFlagsMap>(() => normalizeOptinFlags(null, FALLBACK_OPTIN_SPECS));
  const [draftOptinFlags, setDraftOptinFlags] = useState<OptinFlagsMap>(() => normalizeOptinFlags(null, FALLBACK_OPTIN_SPECS));
  const savedOptinFlagsRef = useRef<OptinFlagsMap>(savedOptinFlags);
  const draftOptinFlagsRef = useRef<OptinFlagsMap>(draftOptinFlags);
  const setSavedOptinFlagsNow = (next: OptinFlagsMap) => {
    savedOptinFlagsRef.current = next;
    setSavedOptinFlags(next);
  };
  const setDraftOptinFlagsNow = (patch: OptinFlagsMap | ((prev: OptinFlagsMap) => OptinFlagsMap)) => {
    const next = typeof patch === 'function' ? patch(draftOptinFlagsRef.current) : patch;
    draftOptinFlagsRef.current = next;
    setDraftOptinFlags(next);
  };
  const [activeFlagsOpen, setActiveFlagsOpen] = useState(true);
  const [optinFilterQuery, setOptinFilterQuery] = useState('');
  const [optinOnlyEnabled, setOptinOnlyEnabled] = useState(false);
  const [abModel, setAbModel] = useState('');
  const abModelPath = abModel.trim();
  const abModelValid = /^\/.+\.mix1?$/i.test(abModelPath);
  const abTicket = useRef(0);
  const [abStatus, setAbStatus] = useState<OptinAbStatusResponse | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      refreshAbortRef.current?.abort();
      refreshAbortRef.current = null;
    };
  }, []);

  const loadInto = useCallback(async <T,>(
    fetcher: (sig?: AbortSignal) => Promise<T>,
    setter: (v: T | null) => void,
    signal?: AbortSignal,
  ) => {
    const sig = signal ?? liveAbortSignal(refreshAbortRef.current?.signal);
    try {
      const data = await fetcher(sig);
      if (mountedRef.current && !sig?.aborted) setter(data && typeof data === 'object' ? data : null);
    } catch {
      if (mountedRef.current && !sig?.aborted) setter(null);
    }
  }, []);

  const loadProfiles = useCallback(
    (signal?: AbortSignal) =>
      loadInto((sig) => (sig ? api.get<ProfilesResponse>('/api/rx7800xt/profiles', sig) : api.get<ProfilesResponse>('/api/rx7800xt/profiles')), setProfiles, signal),
    [loadInto],
  );

  const loadTelemetry = useCallback(
    (signal?: AbortSignal) =>
      loadInto((sig) => (sig ? api.get<TelemetryResponse>('/api/rx7800xt/telemetry', sig) : api.get<TelemetryResponse>('/api/rx7800xt/telemetry')), setTelemetry, signal),
    [loadInto],
  );

  const loadBootCheck = useCallback(
    (signal?: AbortSignal) =>
      loadInto((sig) => (sig ? api.get<BootCheckResponse>('/api/rx7800xt/boot-check', sig) : api.get<BootCheckResponse>('/api/rx7800xt/boot-check')), setBootCheck, signal),
    [loadInto],
  );

  const loadUltraTelemetry = useCallback(
    (signal?: AbortSignal) =>
      loadInto((sig) => api.get<UltraTelemetryResponse>('/api/rx7800xt/ultra/telemetry', sig), setUltraTelemetry, signal),
    [loadInto],
  );

  const loadGovernorStatus = useCallback(
    (signal?: AbortSignal) =>
      loadInto((sig) => api.get<GovernorStatusResponse>('/api/rx7800xt/governor/status', sig), setGovernorStatus, signal),
    [loadInto],
  );

  const loadOptinFlags = useCallback(
    async (signal?: AbortSignal) => {
      const sig = signal ?? liveAbortSignal(refreshAbortRef.current?.signal);
      const recover = () => {
        // Keep the last known spec set, saved flags and unsaved draft coherent
        // instead of silently shrinking to the 5-flag fallback while stale values linger.
        const specs = recoverOptinFlagSpecs(lastOptinSpecsRef.current);
        lastOptinSpecsRef.current = specs;
        setLastOptinSpecs(specs);
        setOptinResp(null);
        setSavedOptinFlagsNow(normalizeOptinFlags(savedOptinFlagsRef.current, specs));
        setDraftOptinFlagsNow(normalizeOptinFlags(draftOptinFlagsRef.current, specs));
        setOptinLoadError(plainFailureText('Could not load opt-in flags.').message);
      };
      try {
        const data = await api.get<OptinFlagsResponse>('/api/rx7800xt/optin-flags', sig);
        if (!mountedRef.current || sig?.aborted) return;
        const parsed = data && typeof data === 'object' ? data : null;
        const { specs, usable } = resolveOptinSpecPayload(parsed?.specs, lastOptinSpecsRef.current);
        if (!usable) {
          recover();
          return;
        }
        setOptinResp(parsed);
        lastOptinSpecsRef.current = specs;
        setLastOptinSpecs(specs);
        const normalized = normalizeOptinFlags(parsed?.flags, specs);
        const nextDraft = preserveOptinDraft(
          draftOptinFlagsRef.current,
          savedOptinFlagsRef.current,
          normalized,
          specs,
        );
        setSavedOptinFlagsNow(normalized);
        setDraftOptinFlagsNow(nextDraft);
        setOptinLoadError('');
      } catch {
        if (!mountedRef.current || sig?.aborted) return;
        recover();
      }
    },
    [],
  );

  const loadAbStatus = useCallback(
    async (signal?: AbortSignal) => {
      const ticket = ++abTicket.current;
      const sig = signal ?? liveAbortSignal(refreshAbortRef.current?.signal);
      try {
        const status = await api.get<OptinAbStatusResponse>('/api/rx7800xt/optin-ab/status', sig);
        if (mountedRef.current && ticket === abTicket.current && !sig?.aborted) setAbStatus(status);
      } catch {
        // A failed refresh must neither stop polling a running job nor enable stale winners.
        if (mountedRef.current && ticket === abTicket.current && !sig?.aborted) {
          setAbStatus(prev => prev?.status === 'running' ? prev : null);
        }
      }
    },
    [],
  );

  useEffect(() => {
    if (!open) {
      refreshAbortRef.current?.abort();
      refreshAbortRef.current = null;
      return;
    }
    const ac = new AbortController();
    refreshAbortRef.current = ac;
    setNotice('');
    setError('');
    if (tab === 'health') {
      void loadTelemetry(ac.signal);
      void loadBootCheck(ac.signal);
      void loadUltraTelemetry(ac.signal);
      void loadGovernorStatus(ac.signal);
    }
    if (tab === 'tune') {
      void loadOptinFlags(ac.signal);
      void loadAbStatus(ac.signal);
    }
    if (tab === 'tools') void loadProfiles(ac.signal);
    return () => {
      ac.abort();
      refreshAbortRef.current?.abort();
      refreshAbortRef.current = null;
    };
  }, [open, tab, loadAbStatus, loadBootCheck, loadGovernorStatus, loadOptinFlags, loadProfiles, loadTelemetry, loadUltraTelemetry]);

  const abState = normalizeAbStatus(abStatus?.status);
  const abRunning = abState === 'running';

  useEffect(() => {
    if (!open || tab !== 'tune' || !abRunning) return;
    let active = false;
    let ac: AbortController | null = null;
    let id: number | null = null;
    const clearTimer = () => {
      if (id !== null) {
        window.clearTimeout(id);
        id = null;
      }
    };
    const pollStatus = async () => {
      if (!active) return;
      ac?.abort();
      const nextAc = new AbortController();
      ac = nextAc;
      await loadAbStatus(nextAc.signal);
      if (active && ac === nextAc && !nextAc.signal.aborted) {
        id = window.setTimeout(pollStatus, 3000);
      }
    };
    const start = (immediate: boolean) => {
      if (active) return;
      active = true;
      if (immediate) void pollStatus();
      else id = window.setTimeout(pollStatus, 3000);
    };
    const stop = () => {
      active = false;
      clearTimer();
      ac?.abort();
      ac = null;
    };
    const hasDoc = typeof document !== 'undefined';
    const onVis = () => (hasDoc && document.visibilityState === 'hidden' ? stop() : start(true));
    if (!hasDoc || document.visibilityState !== 'hidden') start(false);
    if (hasDoc) document.addEventListener('visibilitychange', onVis);
    return () => {
      if (hasDoc) document.removeEventListener('visibilitychange', onVis);
      stop();
    };
  }, [open, tab, abRunning, loadAbStatus]);

  const runAction = useCallback(async (fn: () => Promise<string | void>, okMessage: string) => {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    setNotice('');
    setError('');
    try {
      const customMessage = await fn();
      if (mountedRef.current) setNotice(typeof customMessage === 'string' && customMessage.trim() ? customMessage : okMessage);
    } catch (e) {
      if (mountedRef.current) setError(plainFailureText(e instanceof Error ? e.message : String(e)).message);
    } finally {
      busyRef.current = false;
      if (mountedRef.current) setBusy(false);
    }
  }, []);

  const bootCheckItems = Array.isArray(bootCheck?.items) ? bootCheck.items : [];
  const driveTempCheck = bootCheckItems.find((i) => i && i.id === 'strata_drive_temp');
  const driveTempValue = driveTempCheck
    ? (driveTempCheck.ok ? t('metricDriveTempUnset') : t('metricDriveTempSet', [driveTempCheck.detail]))
    : '—';
  const activeTabLabel = tab === 'health' ? t('tabHealth') : tab === 'tune' ? t('tabTune') : t('tabTools');

  const telemetryVramUsedGib = isFin(telemetry?.vram_global_used_mib) && telemetry.vram_global_used_mib >= 0
    ? telemetry.vram_global_used_mib / 1024
    : null;
  const telemetryBudgetGib = isFin(telemetry?.dxgi_budget_mib) && telemetry.dxgi_budget_mib > 0
    ? telemetry.dxgi_budget_mib / 1024
    : null;
  const healthVramUsed = firstFin(health?.vramUsedGib, telemetryVramUsedGib);
  const healthVramBudget = isFin(health?.vramBudgetGib) && health.vramBudgetGib > 0
    ? health.vramBudgetGib
    : telemetryBudgetGib ?? 15.5;
  const healthVramValue = isFin(healthVramUsed) && healthVramUsed >= 0
    ? `${healthVramUsed.toFixed(2)} / ${healthVramBudget.toFixed(2)} GiB`
    : '—';
  const healthTmemValue = firstFin(health?.tMemC, telemetry?.t_mem_c);

  const ultraCtx = ultraTelemetry?.kpis?.context;
  const ultraCache = ultraTelemetry?.kpis?.cacheHit;
  const ultraThinking = ultraTelemetry?.kpis?.thinkingReduction;
  const ultraVram = ultraTelemetry?.kpis?.vramPacking;
  const ultraRam = ultraTelemetry?.kpis?.hostRamHeadroom;
  const ultraAlerts = Array.isArray(ultraTelemetry?.alerts)
    ? ultraTelemetry.alerts.filter((a): a is UltraTelemetryAlert => Boolean(a && typeof a === 'object' && a.title && a.message && a.action))
    : [];

  const ultraZeroSsdOk =
    ultraCtx?.zeroSsdMaintained ??
    ultraTelemetry?.drawer?.zero_ssd_ok ??
    governorStatus?.invariants?.zeroSsd ??
    (health?.zeroSsdOk !== false);

  const effectiveCtxTokens = firstFin(ultraCtx?.effectiveCtxTokens, ultraTelemetry?.drawer?.ctx_tokens);
  const targetCtxTokens = isFin(ultraCtx?.targetCtxTokens) && ultraCtx.targetCtxTokens > 0 ? ultraCtx.targetCtxTokens : 512_000;
  const ultraContextValue =
    isFin(effectiveCtxTokens) && effectiveCtxTokens >= 0
      ? t('ultraMetricContextValue', [
          formatTokensCompact(effectiveCtxTokens),
          formatTokensCompact(targetCtxTokens),
          ultraZeroSsdOk ? t('ultraZeroSsdBadgeOk') : t('ultraZeroSsdBadgeWarn'),
        ])
      : '—';

  const ultraVramUsedGib = firstFin(
    ultraVram?.vramUsedGib,
    governorStatus?.telemetry?.vramUsedGiB,
    telemetryVramUsedGib,
  );
  const ultraVramCapGib = isFin(ultraVram?.vramCapGib) && ultraVram.vramCapGib > 0
    ? ultraVram.vramCapGib
    : telemetryBudgetGib ?? 15.5;
  const ultraVramPackingPct = firstFin(ultraVram?.packingPct, ultraTelemetry?.drawer?.vram_packing_pct);
  const computedPackingPct = isFin(ultraVramPackingPct)
    ? ultraVramPackingPct
    : isFin(ultraVramUsedGib) && ultraVramUsedGib >= 0 && ultraVramCapGib > 0
      ? (ultraVramUsedGib / ultraVramCapGib) * 100
      : null;
  const ultraVramValue =
    isFin(ultraVramUsedGib) && ultraVramUsedGib >= 0 && isFin(computedPackingPct)
      ? t('ultraMetricVramValue', [
          ultraVramUsedGib.toFixed(2),
          ultraVramCapGib.toFixed(2),
          Math.max(0, computedPackingPct).toFixed(1),
        ])
      : '—';

  const cacheHitPct = firstFin(ultraCache?.hitRatePct, ultraTelemetry?.drawer?.cache_hit_pct);
  const ultraCacheValue =
    isFin(cacheHitPct) ? t('ultraMetricCacheHitValue', [cacheHitPct.toFixed(3)]) : '—';

  const thinkingReductionPct = firstFin(
    ultraThinking?.reductionPct,
    ultraTelemetry?.drawer?.thinking_reduction_pct,
  );
  const thinkingQualityAlerts = isFin(ultraThinking?.qualityAlerts) ? ultraThinking.qualityAlerts : 0;
  const ultraThinkingValue =
    isFin(thinkingReductionPct)
      ? t('ultraMetricThinkingValue', [thinkingReductionPct.toFixed(1), String(thinkingQualityAlerts)])
      : '—';

  const govReserveMode = governorStatus?.reserveMode === 'heavy_dev' ? 'heavy_dev' : 'default';
  const govReservedFreeGib =
    isFin(governorStatus?.reservedFreeRamGiB) ? governorStatus.reservedFreeRamGiB : (govReserveMode === 'heavy_dev' ? 8.5 : 6.5);
  const govModeLabel =
    govReserveMode === 'heavy_dev' ? t('ultraGovernorModeHeavyDev') : t('ultraGovernorModeDefault');
  const govStateKey = governorStatus?.state ? GOVERNOR_STATE_KEYS[governorStatus.state] : undefined;
  const ultraGovernorValue = governorStatus?.state
    ? t('ultraMetricGovernorValue', [
        govStateKey ? t(govStateKey) : '—',
        govReservedFreeGib.toFixed(2),
        govModeLabel,
      ])
    : '—';

  const freeRamGib = firstFin(
    governorStatus?.telemetry?.freeRamGiB,
    ultraRam?.freeRamGib,
    ultraTelemetry?.drawer?.free_ram_gib,
  );
  const totalRamGib =
    isFin(governorStatus?.telemetry?.totalRamGiB) && governorStatus.telemetry.totalRamGiB > 0
      ? governorStatus.telemetry.totalRamGiB
      : isFin(ultraRam?.totalRamGib) && ultraRam.totalRamGib > 0
        ? ultraRam.totalRamGib
        : 32.0;
  const ultraRamHeadroomValue =
    isFin(freeRamGib) && freeRamGib >= 0
      ? t('ultraMetricRamHeadroomValue', [
          freeRamGib.toFixed(2),
          totalRamGib.toFixed(2),
          govReservedFreeGib.toFixed(2),
        ])
      : '—';

  const ultraOverallLevel: UltraKpiLevel =
    ultraTelemetry?.overall?.level ?? ultraTelemetry?.drawer?.level ?? 'UNKNOWN';
  const evaluatedCount = ultraTelemetry?.overall?.evaluatedCount;
  const achievedCount = isFin(ultraTelemetry?.overall?.achievedCount) ? ultraTelemetry.overall.achievedCount : 0;
  const totalKpis = isFin(ultraTelemetry?.overall?.totalKpis) ? ultraTelemetry.overall.totalKpis : 5;
  const ultraScoreBadgeText =
    isFin(evaluatedCount) && evaluatedCount > 0
      ? t('ultraScoreBadge', [String(achievedCount), String(totalKpis)])
      : t('ultraAwaiting');

  const paretoDominant =
    ultraTelemetry?.pareto?.dominant ?? Boolean(ultraTelemetry?.overall?.allGreen);

  const optinSpecs = useMemo<readonly OptinFlagSpec[]>(
    () => parseOptinSpecs(optinResp?.specs) ?? recoverOptinFlagSpecs(lastOptinSpecs),
    [optinResp, lastOptinSpecs],
  );
  const optinFlagKeySet = useMemo(() => new Set(optinSpecs.map(spec => spec.key)), [optinSpecs]);
  const optinPresets = useMemo(() => {
    const raw = optinResp?.presets && typeof optinResp.presets === 'object'
      ? optinResp.presets
      : deriveFallbackOptinPresets(optinSpecs);
    return OPTIN_PRESET_ORDER
      .filter(id => OPTIN_PRESET_LABEL_KEYS[id] && raw[id] && typeof raw[id] === 'object')
      .map(id => ({ id, labelKey: OPTIN_PRESET_LABEL_KEYS[id], flags: normalizeOptinFlags(raw[id], optinSpecs) }));
  }, [optinResp, optinSpecs]);

  const optinDirty = !flagsEqual(draftOptinFlags, savedOptinFlags, optinSpecs);
  const visibleOptinSpecs = useMemo(
    () => filterOptinSpecs(optinSpecs, draftOptinFlags, {
      query: optinFilterQuery,
      onlyEnabled: optinOnlyEnabled,
    }),
    [optinSpecs, draftOptinFlags, optinFilterQuery, optinOnlyEnabled],
  );
  const activeFlagEntries = useMemo(
    () => extractActiveFlagEntries(optinResp, savedOptinFlags, optinFlagKeySet),
    [optinResp, savedOptinFlags, optinFlagKeySet],
  );
  const abResults = useMemo(() => {
    if (Array.isArray(abStatus?.report?.summary?.arms)) return abStatus.report.summary.arms;
    if (Array.isArray(abStatus?.report?.arms)) return abStatus.report.arms;
    if (Array.isArray(abStatus?.results)) return abStatus.results;
    if (Array.isArray(abStatus?.arms)) return abStatus.arms;
    return [];
  }, [abStatus]);
  const abWinners = useMemo(() => extractAbWinners(abStatus?.winners), [abStatus]);

  const profileItems = Array.isArray(profiles?.profiles) ? profiles.profiles : [];
  const currentLevelLabel = t(LEVEL_TEXT_KEYS[health?.level ?? ''] ?? 'levelOffline');
  const sessionCurrencyUnit = !language || language === 'ja' ? '円' : 'JPY';

  return (
    <Dialog
      open={open}
      onClose={onClose}
      sheet
      wide
      title={t('drawerTitle')}
      headerActions={
        <span
          role="status"
          aria-live="polite"
          aria-label={t('pillTooltip', [currentLevelLabel])}
        >
          <Pill tone={levelTone(health?.level)} dot>{currentLevelLabel}</Pill>
        </span>
      }
      actions={
        <>
          <Btn
            size="sm"
            icon="refresh"
            disabled={busy}
            aria-label={t('refresh')}
            aria-busy={busy}
            onClick={() => {
              refreshAbortRef.current?.abort();
              const ac = new AbortController();
              refreshAbortRef.current = ac;
              onRefreshHealth();
              if (tab === 'health') {
                void loadTelemetry(ac.signal);
                void loadBootCheck(ac.signal);
                void loadUltraTelemetry(ac.signal);
                void loadGovernorStatus(ac.signal);
              }
              if (tab === 'tune') {
                void loadOptinFlags(ac.signal);
                void loadAbStatus(ac.signal);
              }
              if (tab === 'tools') void loadProfiles(ac.signal);
            }}
          >
            {t('refresh')}
          </Btn>
          <Btn variant="primary" aria-label={t('close')} onClick={onClose}>{t('close')}</Btn>
        </>
      }
    >
      <div className="stack" style={STACK_GAP_14}>
        <Rx7800XtZeroCliWizard onApplied={() => { onRefreshHealth(); }} />
        <Rx7800XtMixDesktopBar
          selfWireApi
          defaultOpenGuide
          onApplied={() => {
            onRefreshHealth();
          }}
        />
        <Rx7800XtActiveOptStrip />
        <Seg<DrawerTab>
          value={tab}
          onChange={setTab}
          panelId={panelId}
          ariaLabel={t('drawerTitle')}
          options={[
            { value: 'health', label: t('tabHealth'), icon: 'shield' },
            { value: 'tune', label: t('tabTune'), icon: 'gauge' },
            { value: 'tools', label: t('tabTools'), icon: 'sliders' },
          ]}
        />
        {notice ? <p className="small" role="status" aria-live="polite" style={M0_STYLE}>{notice}</p> : null}
        {error ? <p className="small inline-error" role="alert" aria-live="assertive" style={M0_STYLE}>{error}</p> : null}
        <div
          id={panelId}
          role="tabpanel"
          aria-label={activeTabLabel}
          aria-busy={busy}
          tabIndex={0}
          className="stack"
          style={STACK_GAP_12}
        >
          {tab === 'health' ? (
            <>
              <Rx7800XtZeroCliDoctorPanel onRepaired={() => { onRefreshHealth(); void loadBootCheck(); void loadGovernorStatus(); }} />
              <section aria-label={t('healthCardTitle')}>
                <Panel pad>
                  <PanelHead title={t('healthCardTitle')} sub={t('healthCardSub')} icon="activity" />
                  <dl className="stack" style={DL_STYLE}>
                    <MetricRow label={t('metricVram')} value={healthVramValue} />
                    <MetricRow label={t('metricZeroSsd')} value={health?.zeroSsdOk === false ? t('metricZeroSsdWarn') : t('metricZeroSsdOk')} />
                    <MetricRow label={t('metricSdma')} value={isFin(health?.sdmaInflight) && health.sdmaInflight > 0 ? t('metricSdmaBusy', [String(health.sdmaInflight)]) : t('metricSdmaSafe')} />
                    <MetricRow label={t('metricTmem')} value={isFin(healthTmemValue) ? `${healthTmemValue.toFixed(1)} °C` : '—'} />
                    <MetricRow label={t('metricTbp')} value={isFin(telemetry?.tbp_watts) ? `${telemetry.tbp_watts.toFixed(0)} W` : '—'} />
                    <MetricRow label={t('metricCost')} value={isFin(health?.jpyPer1MOut) ? t('metricCostUnit', [health.jpyPer1MOut.toFixed(1)]) : '—'} />
                    <MetricRow label={t('metricSessionJpy')} value={isFin(telemetry?.session_jpy) ? `${telemetry.session_jpy.toFixed(2)} ${sessionCurrencyUnit}` : '—'} />
                    <MetricRow label={t('metricTelemetrySource')} value={telemetry?.source ?? '—'} />
                    <MetricRow label={t('metricDriveTempEnv')} value={driveTempValue} />
                  </dl>
                </Panel>
              </section>
              <section aria-label={t('ultraSectionTitle')}>
                <Panel pad>
                  <div className="row row--between" style={ROW_WRAP_8}>
                    <PanelHead title={t('ultraSectionTitle')} sub={t('ultraSectionSub')} icon="bolt" />
                    <div className="row" style={ROW_WRAP_6}>
                      <Pill tone={levelTone(ultraOverallLevel)} dot>{ultraScoreBadgeText}</Pill>
                      <Pill tone={ultraZeroSsdOk ? 'accent' : 'danger'}>
                        {ultraZeroSsdOk ? t('ultraZeroSsdBadgeOk') : t('ultraZeroSsdBadgeWarn')}
                      </Pill>
                      <Pill tone={paretoDominant ? 'accent' : 'plain'}>
                        {paretoDominant ? t('ultraParetoBadgeDominant') : t('ultraParetoBadgePending')}
                      </Pill>
                    </div>
                  </div>
                  <dl className="stack" style={DL_STYLE}>
                    <MetricRow label={t('ultraMetricContext512k')} value={ultraContextValue} />
                    <MetricRow label={t('ultraMetricVramCap')} value={ultraVramValue} />
                    <MetricRow label={t('ultraMetricCacheHit')} value={ultraCacheValue} />
                    <MetricRow label={t('ultraMetricThinkingSavings')} value={ultraThinkingValue} />
                    <MetricRow label={t('ultraMetricGovernorState')} value={ultraGovernorValue} />
                    <MetricRow label={t('ultraMetricRamHeadroom')} value={ultraRamHeadroomValue} />
                  </dl>
                  <div style={MT10_STYLE}>
                    <p className="small strong" style={{ margin: '0 0 6px' }}>{t('ultraAlertsTitle')}</p>
                    {ultraAlerts.length > 0 ? (
                      <div className="stack" style={STACK_GAP_8} role="status" aria-live="polite">
                        {ultraAlerts.map((alert) => (
                          <div key={alert.id} className="stack" style={STACK_GAP_2}>
                            <div className="row" style={ALERT_HEADER_STYLE}>
                              <Pill tone={levelTone(alert.severity)}>{alert.severity}</Pill>
                              <span className="small strong">{alert.title.ja}</span>
                              <span className="small muted">/ {alert.title.en}</span>
                            </div>
                            <p className="small" style={M0_STYLE}>{alert.message.ja}</p>
                            <p className="small muted" style={M0_STYLE}>{alert.message.en}</p>
                            <p className="small muted" style={M0_STYLE}>{alert.action.ja} / {alert.action.en}</p>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="small muted" style={M0_STYLE}>{t('ultraAlertsNone')}</p>
                    )}
                  </div>
                </Panel>
              </section>
              <section aria-label={t('v0229StatusTitle')}>
                <Panel pad>
                  <div className="row row--between">
                    <PanelHead title={t('v0229StatusTitle')} sub={t('v0229StatusSub')} icon="shield" />
                    <Pill tone="accent">{t('v0229StatusBadge')}</Pill>
                  </div>
                  <dl className="stack" style={DL_STYLE}>
                    <MetricRow label={t('metricDriveTempEnv')} value={driveTempValue} />
                    <MetricRow label={t('v0229Pr8737Label')} value={t('v0229Pr8737Value')} />
                    <MetricRow label={t('v0229BaseW9KldLabel')} value={t('v0229BaseW9KldValue')} />
                    <MetricRow label={t('v0229VramFastLabel')} value={t('v0229VramFastValue')} />
                  </dl>
                </Panel>
              </section>
              <section aria-label={t('rollbackTitle')}>
                <Panel pad>
                  <PanelHead title={t('rollbackTitle')} sub={t('rollbackSub')} icon="refresh" />
                  <div style={MT10_STYLE}>
                    <Btn
                      disabled={busy}
                      aria-busy={busy}
                      aria-label={t('rollbackBtn')}
                      onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/profiles', { action: 'rollback' }); onRefreshHealth(); }, t('rollbackDone'))}
                    >
                      {t('rollbackBtn')}
                    </Btn>
                  </div>
                </Panel>
              </section>
            </>
          ) : null}

          {tab === 'tune' ? (
            <>
              <section aria-label={t('tuneTitle')}>
                <Panel pad>
                  <PanelHead title={t('tuneTitle')} sub={t('tuneSub')} icon="gauge" />
                  <div className="row" style={ACTION_ROW_STYLE}>
                    <Btn
                      variant="primary"
                      disabled={busy}
                      aria-busy={busy}
                      aria-label={t('tuneStart')}
                      onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/tune/start', { minutes: 15 }); }, t('tuneStart'))}
                    >
                      {t('tuneStart')}
                    </Btn>
                    <Btn
                      disabled={busy}
                      aria-busy={busy}
                      aria-label={t('tuneStop')}
                      onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/tune/stop', {}); }, t('tuneStop'))}
                    >
                      {t('tuneStop')}
                    </Btn>
                  </div>
                </Panel>
              </section>

              <section aria-label={t('optinSectionTitle')}>
                <Panel pad>
                  <div className="row row--between" style={ROW_WRAP_8}>
                    <PanelHead title={t('optinSectionTitle')} sub={t('optinSectionSub')} icon="sliders" />
                    {optinDirty ? <Pill badge tone="warn">{t('optinUnsaved')}</Pill> : null}
                  </div>
                  {optinLoadError ? (
                    <div className="row row--between" style={{ ...ALERT_HEADER_STYLE, ...MT10_STYLE }}>
                      <p className="small inline-error" role="alert" style={M0_STYLE}>{optinLoadError}</p>
                      <Btn size="sm" disabled={busy} aria-label={t('refresh')} onClick={() => void loadOptinFlags()}>
                        {t('refresh')}
                      </Btn>
                    </div>
                  ) : null}
                  <div className="row" style={ACTION_ROW_STYLE}>
                    {optinPresets.map((preset) => {
                      const isActive = flagsEqual(draftOptinFlags, preset.flags, optinSpecs);
                      const label = t(preset.labelKey);
                      return (
                        <Btn
                          key={preset.id}
                          size="sm"
                          active={isActive}
                          disabled={busy}
                          aria-pressed={isActive}
                          aria-label={label}
                          onClick={() => setDraftOptinFlagsNow({ ...preset.flags })}
                        >
                          {label}
                        </Btn>
                      );
                    })}
                  </div>
                  <div className="row" style={ROW_WRAP_8}>
                    <input
                      className="st-input"
                      type="search"
                      value={optinFilterQuery}
                      disabled={busy}
                      placeholder={t('optinFilterPlaceholder')}
                      aria-label={t('optinFilterPlaceholder')}
                      onChange={e => setOptinFilterQuery(e.target.value)}
                    />
                    <label className="small muted" style={ROW_WRAP_8}>
                      <input
                        type="checkbox"
                        checked={optinOnlyEnabled}
                        disabled={busy}
                        onChange={e => setOptinOnlyEnabled(e.target.checked)}
                      />
                      {t('optinOnlyEnabled')}
                    </label>
                    <span className="small muted">{t('optinFilterCount', [String(visibleOptinSpecs.length), String(optinSpecs.length)])}</span>
                  </div>
                  <div className="stack" style={PROFILES_LIST_STYLE}>
                    {visibleOptinSpecs.map((flag) => {
                      const checked = draftOptinFlags[flag.key];
                      const descKey = OPTIN_DESC_KEYS[flag.key];
                      return (
                        <div key={flag.key} className="row row--between" style={OPTIN_ROW_STYLE}>
                          <div className="stack" style={{ ...STACK_GAP_2, ...OPTIN_TEXT_STYLE }}>
                            <code className="small strong">{flag.key}</code>
                            <span className="small muted">{descKey ? t(descKey) : (flag.description || flag.label || flag.key)}</span>
                          </div>
                          <button
                            type="button"
                            role="switch"
                            aria-checked={checked}
                            aria-label={t('optinToggleLabel', [flag.key])}
                            className="st-toggle"
                            disabled={busy}
                            onClick={() =>
                              setDraftOptinFlagsNow((prev) => ({
                                ...prev,
                                [flag.key]: !prev[flag.key],
                              }))
                            }
                          />
                        </div>
                      );
                    })}
                  </div>
                  {visibleOptinSpecs.length === 0 ? (
                    <p className="small muted" role="status" style={MT10_STYLE}>{t('optinFilterEmpty')}</p>
                  ) : null}
                  <div className="row" style={ACTION_ROW_STYLE}>
                    <Btn
                      variant="primary"
                      icon="refresh"
                      disabled={busy}
                      aria-busy={busy}
                      aria-label={t('optinApplyReload')}
                      onClick={() =>
                        void runAction(async () => {
                          const res = await api.post<OptinFlagsResponse>('/api/rx7800xt/optin-flags', {
                            flags: serializeOptinFlags(draftOptinFlags, optinSpecs),
                            reload: true,
                          });
                          await loadOptinFlags();
                          onRefreshHealth();
                          return typeof res?.reloadNote === 'string' && res.reloadNote.trim()
                            ? `${t('optinApplyDone')} (${res.reloadNote})`
                            : t('optinApplyDone');
                        }, t('optinApplyDone'))
                      }
                    >
                      {t('optinApplyReload')}
                    </Btn>
                  </div>
                  <div style={MT12_STYLE}>
                    <Btn
                      size="sm"
                      variant="ghost"
                      iconRight="chevron"
                      aria-expanded={activeFlagsOpen}
                      aria-controls={activeFlagsId}
                      onClick={() => setActiveFlagsOpen((v) => !v)}
                    >
                      {t('optinActiveFlagsTitle', [String(activeFlagEntries.length)])}
                    </Btn>
                    {activeFlagsOpen ? (
                      <div id={activeFlagsId} className="row" style={ACTIVE_FLAGS_ROW_STYLE}>
                        {activeFlagEntries.map((entry) => (
                          <Pill key={entry.label} badge tone={entry.isOptin ? 'accent' : 'plain'}>
                            {entry.label}
                          </Pill>
                        ))}
                      </div>
                    ) : null}
                  </div>
                </Panel>
              </section>

              <section aria-label={t('abSectionTitle')}>
                <Panel pad>
                  <div className="row row--between" style={ROW_WRAP_8}>
                    <PanelHead title={t('abSectionTitle')} sub={t('abSectionSub')} icon="bolt" />
                    <Pill tone={abStatusTone(abState)} dot>{t(AB_STATUS_KEYS[abState])}</Pill>
                  </div>
                  <label className="input-field" style={MT12_STYLE}>
                    <span>{t('abModelPath')}</span>
                    <input className="st-input" type="text" value={abModel} disabled={busy || abRunning}
                      placeholder="/models/model.mix" spellCheck={false} autoComplete="off"
                      aria-invalid={Boolean(abModelPath && !abModelValid)}
                      onChange={e => setAbModel(e.target.value)} />
                  </label>
                  <div className="row" style={ACTION_ROW_STYLE}>
                    <Btn
                      variant="primary"
                      icon="play"
                      disabled={busy || abRunning || !abModelValid}
                      aria-busy={busy || abRunning}
                      aria-label={t('abRunBtn')}
                      onClick={() =>
                        void runAction(async () => {
                          const started = await api.post<OptinAbStatusResponse>('/api/rx7800xt/optin-ab/run', { model: abModelPath, runs: 3 });
                          if (mountedRef.current) setAbStatus(started);
                          await loadAbStatus();
                        }, t('abRunStarted'))
                      }
                    >
                      {t('abRunBtn')}
                    </Btn>
                    <Btn
                      disabled={busy || abRunning}
                      aria-busy={busy || abRunning}
                      aria-label={t('abDryRunBtn')}
                      onClick={() =>
                        void runAction(async () => {
                          const started = await api.post<OptinAbStatusResponse>('/api/rx7800xt/optin-ab/run', { dryRun: true, runs: 1, model: abModelValid ? abModelPath : undefined });
                          if (mountedRef.current) setAbStatus(started);
                          await loadAbStatus();
                        }, t('abDryRunStarted'))
                      }
                    >
                      {t('abDryRunBtn')}
                    </Btn>
                    {abRunning ? (
                      <Btn
                        disabled={busy}
                        aria-busy={busy}
                        aria-label={t('abCancelBtn')}
                        onClick={() =>
                          void runAction(async () => {
                            await api.post<OptinAbStatusResponse>('/api/rx7800xt/optin-ab/cancel', {});
                            await loadAbStatus();
                            return t('abCancelDone');
                          }, t('abCancelDone'))
                        }
                      >
                        {t('abCancelBtn')}
                      </Btn>
                    ) : null}
                    <Btn
                      variant="primary"
                      icon="check"
                      disabled={busy || abState !== 'completed' || abStatus?.dryRun || abWinners.length === 0}
                      aria-busy={busy}
                      aria-label={t('abApplyWinnersBtn')}
                      onClick={() =>
                        void runAction(async () => {
                          const res = await api.post<OptinFlagsResponse>('/api/rx7800xt/optin-ab/apply-winners', { reload: true });
                          await loadOptinFlags();
                          await loadAbStatus();
                          onRefreshHealth();
                          return typeof res?.reloadNote === 'string' && res.reloadNote.trim()
                            ? `${t('abApplyWinnersDone')} (${res.reloadNote})`
                            : t('abApplyWinnersDone');
                        }, t('abApplyWinnersDone'))
                      }
                    >
                      {abWinners.length > 0
                        ? t('abApplyWinnersWithCount', [String(abWinners.length)])
                        : t('abApplyWinnersBtn')}
                    </Btn>
                  </div>
                  {abState === 'canceled' ? (
                    <p className="small muted" role="status" style={MT10_STYLE}>{t('abCancelDone')}</p>
                  ) : abStatus?.error ? (
                    <p className="small inline-error" role="alert" style={MT10_STYLE}>{plainFailureText(abStatus.error).message}</p>
                  ) : null}
                  {abWinners.length > 0 ? (
                    <p className="small muted" style={MT10_STYLE}>
                      {t('abWinnersLabel', [abWinners.join(', ')])}
                    </p>
                  ) : null}
                  {abResults.length > 0 ? (
                    <div className="st-tablewrap" style={MT10_STYLE}>
                      <table className="st-table" style={AB_TABLE_STYLE}>
                        <thead>
                          <tr>
                            <th scope="col">{t('abColArm')}</th>
                            <th scope="col" className="num">{t('abColDelta')}</th>
                            <th scope="col">{t('abColBitExact')}</th>
                            <th scope="col">{t('abColZeroSsd')}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {abResults.map((row, idx) => {
                            const armName = extractAbArmName(row, idx);
                            const delta = firstFin(
                              row.gain_pct,
                              row.decode_tok_s_delta_pct,
                              row.speedupPct,
                              row.deltaPct,
                              row.speedup_pct,
                              row.delta_pct,
                            );
                            const bitExact = firstBool(row.bit_exact, row.bit_exact_ok, row.bitExact, row.bitExactOk);
                            const zeroSsd = firstBool(row.zero_ssd, row.zero_ssd_ok, row.zeroSsd, row.zeroSsdOk);
                            return (
                              <tr key={`${armName}-${idx}`}>
                                <td><code className="small">{armName}</code></td>
                                <td className="num">{formatDeltaPct(delta)}</td>
                                <td>
                                  {bitExact === null ? (
                                    '—'
                                  ) : (
                                    <Pill badge tone={bitExact ? 'accent' : 'danger'}>
                                      {bitExact ? t('abPass') : t('abFail')}
                                    </Pill>
                                  )}
                                </td>
                                <td>
                                  {zeroSsd === null ? (
                                    '—'
                                  ) : (
                                    <Pill badge tone={zeroSsd ? 'accent' : 'danger'}>
                                      {zeroSsd ? t('abPass') : t('abFail')}
                                    </Pill>
                                  )}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <p className="small muted" style={MT10_STYLE}>{t('abEmpty')}</p>
                  )}
                </Panel>
              </section>
            </>
          ) : null}

          {tab === 'tools' ? (
            <>
              <Rx7800XtZeroCliJobsPanel />
              <section aria-label={t('profilesTitle')}>
                <Panel pad>
                  <div className="row row--between">
                    <PanelHead title={t('profilesTitle')} icon="sliders" />
                    {profiles?.mtpRefreshDate ? <Pill tone="accent">{t('mtpRefreshBadge')}</Pill> : null}
                  </div>
                  <div className="stack" style={PROFILES_LIST_STYLE}>
                    {profileItems.map((p) => {
                      const label = profileLabel(language, p);
                      return (
                        <div key={p.id} className="row row--between">
                          <span className="small strong">{label}</span>
                          {p.active ? (
                            <Pill tone="accent">{t('profileActive')}</Pill>
                          ) : (
                            <Btn
                              size="sm"
                              disabled={busy}
                              aria-busy={busy}
                              aria-label={`${label}: ${t('profileApply')}`}
                              onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/profiles', { activeId: p.id }); await loadProfiles(); }, t('profileActive'))}
                            >
                              {t('profileApply')}
                            </Btn>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </Panel>
              </section>
              <section aria-label={t('addonsTitle')}>
                <Panel pad>
                  <PanelHead title={t('addonsTitle')} sub={t('addonsSub')} icon="bolt" />
                  <div className="row" style={ACTION_ROW_STYLE}>
                    <Btn size="sm" variant="primary" disabled={busy} aria-busy={busy} aria-label={t('voiceStart')} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/start', {}); }, t('voiceStart'))}>{t('voiceStart')}</Btn>
                    <Btn size="sm" disabled={busy} aria-busy={busy} aria-label={t('voiceBargeIn')} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/barge-in', {}); }, t('voiceBargeIn'))}>{t('voiceBargeIn')}</Btn>
                    <Btn size="sm" disabled={busy} aria-busy={busy} aria-label={t('voiceStop')} onClick={() => void runAction(async () => { await api.post('/api/rx7800xt/voice/stop', {}); }, t('voiceStop'))}>{t('voiceStop')}</Btn>
                  </div>
                  <div style={MT12_STYLE}>
                    <p className="small strong" style={{ margin: '0 0 4px' }}>{t('amdStrataVisionOffTitle')}</p>
                    <p className="small muted" style={M0_STYLE}>{t('amdStrataVisionOffNote')}</p>
                  </div>
                </Panel>
              </section>
            </>
          ) : null}
        </div>
      </div>
    </Dialog>
  );
}
