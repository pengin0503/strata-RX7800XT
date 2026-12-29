import { lazy, Suspense, useCallback, useEffect, useRef, useState, type CSSProperties } from 'react';
import { api } from '../../lib/client';
import { tr } from '../../lib/i18n';
import { useStore } from '../../lib/store';
import en from '../../locales/rx7800xt-en.json';
import ja from '../../locales/rx7800xt-ja.json';

export type Rx7800XtHealthLevel = 'GREEN' | 'YELLOW' | 'ORANGE' | 'RED';

export interface Rx7800XtHealth {
  level: Rx7800XtHealthLevel;
  vramUsedGib?: number;
  vramBudgetGib?: number;
  zeroSsdOk?: boolean;
  sdmaInflight?: number;
  tMemC?: number | null;
  jpyPer1MOut?: number;
  updatedAt?: string;
}

interface OptimizedPresetMeta {
  id?: string;
  labelEn?: string;
  labelJa?: string;
  kvFormat?: string;
  maxContext?: number;
  drafter?: string;
  visionMode?: string;
  pleIo?: string;
}

interface OptimizedPresetsResponse {
  activePresetId?: string | null;
  osProfile?: string | null;
  presets?: readonly OptimizedPresetMeta[] | Record<string, OptimizedPresetMeta>;
  config?: Record<string, unknown> | null;
}

interface ActiveOptimization {
  id: string;
  badge: string;
  cpuVision: boolean;
}

const LazyRx7800XtDrawer = lazy(() =>
  import('./Rx7800XtDrawer').then((m) => ({ default: m.Rx7800XtDrawer })),
);

const POLL_INTERVAL_IDLE_MS = 4000;
const POLL_INTERVAL_OPEN_MS = 2500;

const PRESET_BADGE_LABELS: Record<string, string> = {
  qwen4_35b_k5v4_262k: 'k5v4 262K',
  muse_glimmer_15_30b_dflash2_256k: 'DFlash-2 256K',
  qwen4_35b_k5v4_512k_single: 'k5v4 512K',
  nemochonk_95b_compact_16gb_hybrid: 'NemoChonk 16GB',
};

const DOT_COLORS: Record<Rx7800XtHealthLevel | 'OFFLINE', string> = {
  GREEN: 'var(--st-accent)',
  YELLOW: 'var(--st-warn)',
  ORANGE: 'var(--st-warn)',
  RED: 'var(--st-danger, #dc2626)',
  OFFLINE: 'var(--st-ink-muted)',
};

const PILL_BTN_STYLE: CSSProperties = { gap: 6 };

const DOT_BASE_STYLE: CSSProperties = {
  width: 7,
  height: 7,
  borderRadius: 'var(--st-r-pill, 9999px)',
  display: 'inline-block',
  flexShrink: 0,
};

const DOT_STYLES: Record<Rx7800XtHealthLevel | 'OFFLINE', CSSProperties> = {
  GREEN: { ...DOT_BASE_STYLE, backgroundColor: DOT_COLORS.GREEN },
  YELLOW: { ...DOT_BASE_STYLE, backgroundColor: DOT_COLORS.YELLOW },
  ORANGE: { ...DOT_BASE_STYLE, backgroundColor: DOT_COLORS.ORANGE },
  RED: { ...DOT_BASE_STYLE, backgroundColor: DOT_COLORS.RED },
  OFFLINE: { ...DOT_BASE_STYLE, backgroundColor: DOT_COLORS.OFFLINE },
};

const OPT_BADGE_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  padding: '1px 5px',
  borderRadius: 'var(--st-r-pill, 9999px)',
  fontSize: 10,
  fontWeight: 600,
  lineHeight: 1.3,
  letterSpacing: '0.01em',
  color: 'var(--st-accent)',
  backgroundColor: 'color-mix(in srgb, var(--st-accent) 14%, transparent)',
  border: '1px solid color-mix(in srgb, var(--st-accent) 32%, transparent)',
  whiteSpace: 'nowrap',
  flexShrink: 0,
};

type Rx7800XtPillKey =
  | 'pillLabel'
  | 'pillTooltip'
  | 'levelGreen'
  | 'levelYellow'
  | 'levelOrange'
  | 'levelRed'
  | 'levelOffline';

const LEVEL_KEYS: Record<Rx7800XtHealthLevel | 'OFFLINE', Rx7800XtPillKey> = {
  GREEN: 'levelGreen',
  YELLOW: 'levelYellow',
  ORANGE: 'levelOrange',
  RED: 'levelRed',
  OFFLINE: 'levelOffline',
};

function formatTemplate(template: string, values?: readonly unknown[]): string {
  if (!values) return template;
  return template.replace(/\{(\d+)\}/g, (_, index) => String(values[Number(index)] ?? ''));
}

function rxText(language: string | undefined, key: Rx7800XtPillKey, values?: readonly unknown[]): string {
  if (!language || language === 'ja') {
    const translated = tr(en[key], values);
    const englishDefault = formatTemplate(en[key], values);
    return translated !== englishDefault ? translated : formatTemplate(ja[key], values);
  }
  return tr(en[key], values);
}

function normalizeLevel(raw: unknown): Rx7800XtHealthLevel {
  const upper = String(raw ?? '').toUpperCase();
  if (upper === 'GREEN' || upper === 'YELLOW' || upper === 'ORANGE' || upper === 'RED') return upper;
  return 'GREEN';
}

function sameHealth(a: Rx7800XtHealth | null, b: Rx7800XtHealth): boolean {
  if (!a) return false;
  return (
    a.level === b.level
    && a.vramUsedGib === b.vramUsedGib
    && a.vramBudgetGib === b.vramBudgetGib
    && a.zeroSsdOk === b.zeroSsdOk
    && a.sdmaInflight === b.sdmaInflight
    && a.tMemC === b.tMemC
    && a.jpyPer1MOut === b.jpyPer1MOut
  );
}

function sameOptimization(a: ActiveOptimization | null, b: ActiveOptimization | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.id === b.id && a.badge === b.badge && a.cpuVision === b.cpuVision;
}

function formatCompactCtx(maxContext: number): string {
  if (maxContext >= 524288) return '512K';
  if (maxContext >= 262144) return '262K';
  return `${Math.round(maxContext / 1024)}K`;
}

function findPresetMeta(
  presets: OptimizedPresetsResponse['presets'],
  targetId: string,
): OptimizedPresetMeta | null {
  if (!presets) return null;
  if (Array.isArray(presets)) {
    return presets.find((p) => p && typeof p === 'object' && p.id === targetId) ?? null;
  }
  if (typeof presets === 'object') {
    const presetMap = presets as Record<string, OptimizedPresetMeta>;
    const entry = presetMap[targetId];
    return entry && typeof entry === 'object' ? entry : null;
  }
  return null;
}

function resolvePresetBadge(id: string, meta: OptimizedPresetMeta | null): string {
  if (Object.prototype.hasOwnProperty.call(PRESET_BADGE_LABELS, id)) {
    return PRESET_BADGE_LABELS[id];
  }
  if (meta) {
    const ctx = typeof meta.maxContext === 'number' && meta.maxContext > 0
      ? formatCompactCtx(meta.maxContext)
      : '';
    if (meta.kvFormat && ctx) return `${meta.kvFormat} ${ctx}`;
    if (meta.labelEn && meta.labelEn.trim()) return meta.labelEn.trim().slice(0, 18);
  }
  return id.slice(0, 16);
}

function parseActiveOptimization(data: unknown): ActiveOptimization | null {
  if (!data || typeof data !== 'object' || Array.isArray(data)) return null;
  const resp = data as OptimizedPresetsResponse;
  const rawId = typeof resp.activePresetId === 'string' ? resp.activePresetId.trim() : '';
  if (!rawId) return null;
  const meta = findPresetMeta(resp.presets, rawId);
  const cfgVision = resp.config && typeof resp.config === 'object' ? resp.config.visionMode : undefined;
  const visionMode = String(meta?.visionMode ?? cfgVision ?? '').trim().toLowerCase();
  const cpuVision = visionMode === 'cpu';
  return {
    id: rawId,
    badge: resolvePresetBadge(rawId, meta),
    cpuVision,
  };
}

export function Rx7800XtHeaderPill() {
  const language = useStore((s) => s.language);
  const [health, setHealth] = useState<Rx7800XtHealth | null>(null);
  const [activeOpt, setActiveOpt] = useState<ActiveOptimization | null>(null);
  const [open, setOpen] = useState(false);
  const mountedRef = useRef(true);
  const openRef = useRef(false);
  const manualControllerRef = useRef<AbortController | null>(null);
  const presetControllerRef = useRef<AbortController | null>(null);

  openRef.current = open;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      manualControllerRef.current?.abort();
      manualControllerRef.current = null;
      presetControllerRef.current?.abort();
      presetControllerRef.current = null;
    };
  }, []);

  const pollHealth = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<Rx7800XtHealth>('/api/rx7800xt/health', signal);
      if (!mountedRef.current || signal?.aborted) return;
      if (data && typeof data === 'object' && !Array.isArray(data)) {
        const next: Rx7800XtHealth = { ...data, level: normalizeLevel(data.level) };
        setHealth((prev) => (sameHealth(prev, next) ? prev : next));
      }
    } catch {
      if (mountedRef.current && !signal?.aborted) {
        setHealth((prev) => (prev === null ? prev : null));
      }
    }
  }, []);

  const fetchActivePreset = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await api.get<OptimizedPresetsResponse>('/api/rx7800xt/optimized-presets', signal);
      if (!mountedRef.current || signal?.aborted) return;
      const next = parseActiveOptimization(data);
      setActiveOpt((prev) => (sameOptimization(prev, next) ? prev : next));
    } catch {
      // Gracefully remain silent if the optimized-presets endpoint is offline or 404.
      if (mountedRef.current && !signal?.aborted) {
        setActiveOpt((prev) => (prev === null ? prev : null));
      }
    }
  }, []);

  const refreshHealth = useCallback(() => {
    manualControllerRef.current?.abort();
    const controller = new AbortController();
    manualControllerRef.current = controller;
    void pollHealth(controller.signal);
  }, [pollHealth]);

  const handleOpen = useCallback(() => {
    setOpen(true);
    refreshHealth();
  }, [refreshHealth]);
  const handleClose = useCallback(() => setOpen(false), []);

  useEffect(() => {
    if (open) return;
    presetControllerRef.current?.abort();
    const controller = new AbortController();
    presetControllerRef.current = controller;
    void fetchActivePreset(controller.signal);
    return () => {
      controller.abort();
      if (presetControllerRef.current === controller) {
        presetControllerRef.current = null;
      }
    };
  }, [open, fetchActivePreset]);

  useEffect(() => {
    let active = false;
    let controller: AbortController | null = null;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const clearTimer = () => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
    };
    const tick = () => {
      if (!active) return;
      controller?.abort();
      const nextController = new AbortController();
      controller = nextController;
      void pollHealth(nextController.signal).finally(() => {
        if (active && controller === nextController) {
          const delay = openRef.current ? POLL_INTERVAL_OPEN_MS : POLL_INTERVAL_IDLE_MS;
          timer = setTimeout(tick, delay);
        }
      });
    };
    const start = () => {
      if (active) return;
      active = true;
      tick();
    };
    const stop = () => {
      active = false;
      clearTimer();
      controller?.abort();
      controller = null;
    };
    const hasDoc = typeof document !== 'undefined';
    const onVis = () => (hasDoc && document.visibilityState === 'hidden' ? stop() : start());
    if (!hasDoc || document.visibilityState !== 'hidden') start();
    if (hasDoc) document.addEventListener('visibilitychange', onVis);
    return () => {
      if (hasDoc) document.removeEventListener('visibilitychange', onVis);
      stop();
    };
  }, [pollHealth]);

  const level: Rx7800XtHealthLevel | 'OFFLINE' = health?.level ?? 'OFFLINE';
  const levelLabel = rxText(language, LEVEL_KEYS[level]);
  const baseTooltip = rxText(language, 'pillTooltip', [levelLabel]);
  const tooltip = activeOpt
    ? `${baseTooltip} · ${activeOpt.badge}${activeOpt.cpuVision ? ' (CPU Vision)' : ''}`
    : baseTooltip;
  const pillLabel = rxText(language, 'pillLabel');

  return (
    <>
      <button type="button" className="telemetry__chip" title={tooltip} aria-label={tooltip} aria-haspopup="dialog" aria-expanded={open} onClick={handleOpen} style={PILL_BTN_STYLE}>
        <span aria-hidden="true" style={DOT_STYLES[level]} />
        <span>{pillLabel}</span>
        {activeOpt ? (
          <span style={OPT_BADGE_STYLE} aria-hidden="true">{activeOpt.badge}</span>
        ) : null}
      </button>
      <span className="sr-only" role="status" aria-live="polite">{tooltip}</span>
      {open ? (
        <Suspense fallback={null}>
          <LazyRx7800XtDrawer open={open} onClose={handleClose} health={health} onRefreshHealth={refreshHealth} />
        </Suspense>
      ) : null}
    </>
  );
}
