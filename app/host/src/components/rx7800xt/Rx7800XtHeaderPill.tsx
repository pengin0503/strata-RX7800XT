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

const LazyRx7800XtDrawer = lazy(() =>
  import('./Rx7800XtDrawer').then((m) => ({ default: m.Rx7800XtDrawer })),
);

const POLL_INTERVAL_IDLE_MS = 4000;
const POLL_INTERVAL_OPEN_MS = 2500;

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
    && a.updatedAt === b.updatedAt
  );
}

export function Rx7800XtHeaderPill() {
  const language = useStore((s) => s.language);
  const [health, setHealth] = useState<Rx7800XtHealth | null>(null);
  const [open, setOpen] = useState(false);
  const mountedRef = useRef(true);
  const openRef = useRef(false);
  const manualControllerRef = useRef<AbortController | null>(null);

  openRef.current = open;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      manualControllerRef.current?.abort();
      manualControllerRef.current = null;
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
  const tooltip = rxText(language, 'pillTooltip', [levelLabel]);
  const pillLabel = rxText(language, 'pillLabel');

  return (
    <>
      <button type="button" className="telemetry__chip" title={tooltip} aria-label={tooltip} aria-haspopup="dialog" aria-expanded={open} onClick={handleOpen} style={PILL_BTN_STYLE}>
        <span aria-hidden="true" style={DOT_STYLES[level]} />
        <span>{pillLabel}</span>
      </button>
      {open ? (
        <Suspense fallback={null}>
          <LazyRx7800XtDrawer open={open} onClose={handleClose} health={health} onRefreshHealth={refreshHealth} />
        </Suspense>
      ) : null}
    </>
  );
}
