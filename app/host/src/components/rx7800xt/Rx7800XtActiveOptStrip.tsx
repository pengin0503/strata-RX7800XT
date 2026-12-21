import { memo, useCallback, useEffect, useRef, useState, type CSSProperties } from 'react';
import { api } from '../../lib/client';

export interface ActiveOptPresetEntry {
  id?: string | null;
  kvFormat?: string | null;
  kvFallback?: string | null;
  drafter?: string | null;
  visionMode?: string | null;
  singleStreamOnly?: boolean | null;
}

export interface OptimizedPresetsStatusResponse {
  activePresetId?: string | null;
  osProfile?: string | null;
  presets?: readonly ActiveOptPresetEntry[] | Record<string, ActiveOptPresetEntry> | null;
  config?: {
    kvFormat?: string | null;
    kvFallback?: string | null;
    drafter?: string | null;
    visionMode?: string | null;
    zeroSsd?: boolean | null;
    zeroSsdOk?: boolean | null;
    zeroSsdGuaranteed?: boolean | null;
    env?: {
      STRATA_KV_FP8?: string;
      [key: string]: string | undefined;
    } | null;
    [key: string]: unknown;
  } | null;
}

export interface LinuxPreflightStatusResponse {
  ok?: boolean;
  status?: string;
  platform?: string;
  rocmVersion?: string | null;
  ttmPinnedCapGib?: number | null;
  ttmPinnedPct?: number | null;
  ttm?: {
    pinnedCapGib?: number | null;
    pinnedPct?: number | null;
    totalRamGib?: number | null;
  } | null;
  kvFp8Disabled?: boolean | null;
  env?: {
    STRATA_KV_FP8?: string;
    [key: string]: string | undefined;
  } | null;
  cpuVisionVramGib?: number | null;
  zeroSsd?: boolean | null;
  zeroSsdOk?: boolean | null;
}

export interface Rx7800XtActiveOptStripProps {
  presetsEndpoint?: string;
  preflightEndpoint?: string;
  className?: string;
}

const CONTAINER_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 6,
  padding: '8px 10px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.28))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.05))',
  fontSize: 10.5,
  lineHeight: 1.4,
};

const HEADER_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
};

const TITLE_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 6,
  fontWeight: 600,
  fontSize: 11,
  color: 'var(--st-ink, inherit)',
};

const BADGE_GRID_STYLE: CSSProperties = {
  display: 'flex',
  flexWrap: 'wrap',
  alignItems: 'center',
  gap: 6,
};

const BADGE_BASE_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 4,
  padding: '2px 7px',
  borderRadius: 'var(--st-r-pill, 9999px)',
  fontSize: 10,
  fontWeight: 500,
  background: 'rgba(148, 163, 184, 0.14)',
  color: 'var(--st-ink, inherit)',
  whiteSpace: 'nowrap',
};

const BADGE_OK_STYLE: CSSProperties = {
  ...BADGE_BASE_STYLE,
  background: 'var(--st-accent-soft, rgba(16, 185, 129, 0.14))',
  color: 'var(--st-accent, #059669)',
  fontWeight: 600,
};

const BADGE_WARN_STYLE: CSSProperties = {
  ...BADGE_BASE_STYLE,
  background: 'rgba(245, 158, 11, 0.16)',
  color: '#b45309',
  fontWeight: 600,
};

const BADGE_ERROR_STYLE: CSSProperties = {
  ...BADGE_BASE_STYLE,
  background: 'rgba(239, 68, 68, 0.14)',
  color: '#b91c1c',
  fontWeight: 600,
};

const REFRESH_BUTTON_STYLE: CSSProperties = {
  appearance: 'none',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.35))',
  background: 'transparent',
  color: 'var(--st-ink, inherit)',
  borderRadius: 'var(--st-r-sm, 6px)',
  padding: '2px 8px',
  fontSize: 10,
  fontWeight: 500,
  cursor: 'pointer',
  whiteSpace: 'nowrap',
};

const OFFLINE_NOTE_STYLE: CSSProperties = {
  fontSize: 10,
  color: 'var(--st-ink-muted, #64748b)',
};

function isFiniteNumber(val: unknown): val is number {
  return typeof val === 'number' && Number.isFinite(val);
}

function findActivePreset(resp: OptimizedPresetsStatusResponse | null): ActiveOptPresetEntry | null {
  if (!resp || !resp.presets) return null;
  const activeId = typeof resp.activePresetId === 'string' ? resp.activePresetId.trim() : '';

  if (Array.isArray(resp.presets)) {
    if (activeId) {
      const matched = resp.presets.find((item) => item && item.id === activeId);
      if (matched) return matched;
    }
    return resp.presets[0] ?? null;
  }

  if (typeof resp.presets === 'object') {
    if (activeId && activeId in resp.presets) {
      return resp.presets[activeId] ?? null;
    }
    const firstKey = Object.keys(resp.presets)[0];
    return firstKey ? resp.presets[firstKey] ?? null : null;
  }

  return null;
}

function formatSpecMode(raw?: string | null, presetId?: string | null): string {
  const combined = `${raw ?? ''} ${presetId ?? ''}`.trim().toLowerCase();
  if (combined.includes('dflash2') || combined.includes('dflash-2') || combined.includes('dflash')) {
    return 'DFlash-2';
  }
  if (combined.includes('hybrid') || combined.includes('dmtp')) {
    return 'Hybrid-DMTP';
  }
  if (combined.includes('mtp') || combined.includes('partial')) {
    return 'Partial-MTP';
  }
  if (typeof raw === 'string' && raw.trim().length > 0) {
    return raw.trim();
  }
  return 'Partial-MTP';
}

export const Rx7800XtActiveOptStrip = memo(function Rx7800XtActiveOptStrip({
  presetsEndpoint = '/api/rx7800xt/optimized-presets',
  preflightEndpoint = '/api/rx7800xt/linux-preflight',
  className,
}: Rx7800XtActiveOptStripProps) {
  const mountedRef = useRef(true);
  const [presetsData, setPresetsData] = useState<OptimizedPresetsStatusResponse | null>(null);
  const [preflightData, setPreflightData] = useState<LinuxPreflightStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [offline, setOffline] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);

    const fetchPresets = api
      .get<OptimizedPresetsStatusResponse>(presetsEndpoint, ac.signal)
      .then((resp) => (resp && typeof resp === 'object' ? resp : null))
      .catch(() => null);

    const fetchPreflight = api
      .get<LinuxPreflightStatusResponse>(preflightEndpoint, ac.signal)
      .then((resp) => (resp && typeof resp === 'object' ? resp : null))
      .catch(() => null);

    void Promise.all([fetchPresets, fetchPreflight])
      .then(([nextPresets, nextPreflight]) => {
        if (!mountedRef.current || ac.signal.aborted) return;
        setPresetsData(nextPresets);
        setPreflightData(nextPreflight);
        setOffline(nextPresets === null && nextPreflight === null);
      })
      .finally(() => {
        if (mountedRef.current && !ac.signal.aborted) {
          setLoading(false);
        }
      });

    return () => ac.abort();
  }, [presetsEndpoint, preflightEndpoint, refreshTick]);

  const handleRefresh = useCallback(() => {
    setRefreshTick((t) => t + 1);
  }, []);

  const activePreset = findActivePreset(presetsData);
  const activeConfig = presetsData?.config ?? null;

  const kvFormat =
    (typeof activeConfig?.kvFormat === 'string' && activeConfig.kvFormat.trim()) ||
    (typeof activePreset?.kvFormat === 'string' && activePreset.kvFormat.trim()) ||
    'k5v4';
  const kvFallback =
    (typeof activeConfig?.kvFallback === 'string' && activeConfig.kvFallback.trim()) ||
    (typeof activePreset?.kvFallback === 'string' && activePreset.kvFallback.trim()) ||
    'q8_0';
  const kvBadgeText = kvFormat === kvFallback ? `KV: ${kvFormat}` : `KV: ${kvFormat} / ${kvFallback}`;

  const envFp8 = preflightData?.env?.STRATA_KV_FP8 ?? activeConfig?.env?.STRATA_KV_FP8;
  const kvFp8Disabled =
    preflightData?.kvFp8Disabled === true ||
    envFp8 === '0' ||
    (preflightData?.kvFp8Disabled !== false && envFp8 !== '1');

  const ttmPct = isFiniteNumber(preflightData?.ttmPinnedPct)
    ? preflightData.ttmPinnedPct
    : isFiniteNumber(preflightData?.ttm?.pinnedPct)
      ? preflightData.ttm.pinnedPct
      : 85;
  const ttmCapGib = isFiniteNumber(preflightData?.ttmPinnedCapGib)
    ? preflightData.ttmPinnedCapGib
    : isFiniteNumber(preflightData?.ttm?.pinnedCapGib)
      ? preflightData.ttm.pinnedCapGib
      : null;
  const ttmLabel =
    ttmCapGib !== null && ttmCapGib >= 0
      ? `TTM ${ttmPct}% Cap: ${ttmCapGib.toFixed(2)} GiB`
      : `TTM ${ttmPct}% Cap`;

  const cpuVisionGib =
    isFiniteNumber(preflightData?.cpuVisionVramGib) && preflightData.cpuVisionVramGib >= 0
      ? preflightData.cpuVisionVramGib
      : 0;
  const cpuVisionLabel = `CPU Vision ${cpuVisionGib.toFixed(2)} GiB (VRAM節約)`;

  const specModeLabel = formatSpecMode(
    (typeof activeConfig?.drafter === 'string' ? activeConfig.drafter : null) ?? activePreset?.drafter,
    presetsData?.activePresetId ?? activePreset?.id,
  );

  const zeroSsdFlag =
    preflightData?.zeroSsd ??
    preflightData?.zeroSsdOk ??
    activeConfig?.zeroSsd ??
    activeConfig?.zeroSsdOk ??
    activeConfig?.zeroSsdGuaranteed;
  const zeroSsdOk = zeroSsdFlag !== false;

  return (
    <section
      className={className}
      style={CONTAINER_STYLE}
      role="status"
      aria-live="polite"
      aria-label="RX 7800 XT Linux 最適化ステータス"
      data-testid="rx7800xt-active-opt-strip"
    >
      <div style={HEADER_ROW_STYLE}>
        <div style={TITLE_STYLE}>
          <span>RX 7800 XT 有効最適化</span>
          {offline && !loading ? (
            <span style={OFFLINE_NOTE_STYLE} data-testid="rx7800xt-opt-offline">
              （オフライン・既定値表示）
            </span>
          ) : null}
          {loading ? (
            <span style={OFFLINE_NOTE_STYLE} data-testid="rx7800xt-opt-loading">
              （確認中…）
            </span>
          ) : null}
        </div>
        <button
          type="button"
          style={REFRESH_BUTTON_STYLE}
          disabled={loading}
          onClick={handleRefresh}
          data-testid="rx7800xt-opt-refresh"
        >
          {loading ? '読込中…' : '再読込'}
        </button>
      </div>

      <div style={BADGE_GRID_STYLE}>
        <span style={BADGE_BASE_STYLE} data-testid="rx7800xt-opt-kv">
          {kvBadgeText}
        </span>
        <span
          style={kvFp8Disabled ? BADGE_OK_STYLE : BADGE_ERROR_STYLE}
          data-testid="rx7800xt-opt-kv-fp8"
        >
          STRATA_KV_FP8=0 {kvFp8Disabled ? '✓' : '✗'}
        </span>
        <span style={BADGE_BASE_STYLE} data-testid="rx7800xt-opt-ttm">
          {ttmLabel}
        </span>
        <span
          style={cpuVisionGib === 0 ? BADGE_OK_STYLE : BADGE_WARN_STYLE}
          data-testid="rx7800xt-opt-cpu-vision"
        >
          {cpuVisionLabel}
        </span>
        <span style={BADGE_BASE_STYLE} data-testid="rx7800xt-opt-spec-mtp">
          Spec / MTP: {specModeLabel}
        </span>
        <span
          style={zeroSsdOk ? BADGE_OK_STYLE : BADGE_WARN_STYLE}
          data-testid="rx7800xt-opt-zero-ssd"
        >
          Zero-SSD {zeroSsdOk ? '✓' : '⚠'}
        </span>
      </div>
    </section>
  );
});

export default Rx7800XtActiveOptStrip;
