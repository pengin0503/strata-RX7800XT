import { memo, useCallback, useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import { api } from '../../lib/client';
import { guiFailureText } from '../../lib/plain-errors';

export type Rx7800XtLinuxPreflightStatus = 'READY' | 'WARN' | 'ERROR';

export interface Rx7800XtLinuxPreflightResponse {
  ok?: boolean;
  status?: Rx7800XtLinuxPreflightStatus | string;
  platform?: string;
  rocmVersion?: string | null;
  gpuName?: string | null;
  gfxTarget?: string | null;
  vramTotalGib?: number | null;
  vramTotalMib?: number | null;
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
  recommendationsJa?: readonly string[];
  checkedAt?: string | null;
}

export interface Rx7800XtFixTtmResponse {
  ok?: boolean;
  cancelled?: boolean;
  canceled?: boolean;
  message?: string;
  messageJa?: string;
  error?: string;
  rebootRequired?: boolean;
  exitCode?: number | null;
}

export interface Rx7800XtLinuxPreflightCardProps {
  endpoint?: string;
  compact?: boolean;
  defaultOpenRecommendations?: boolean;
  className?: string;
}

type TtmFixFeedback = {
  kind: 'info' | 'success' | 'warn' | 'error';
  message: string;
};

const STRIP_STYLE: CSSProperties = {
  display: 'flex',
  flexDirection: 'column',
  gap: 6,
  padding: '6px 9px',
  borderRadius: 'var(--st-r-sm, 8px)',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.28))',
  background: 'var(--st-surface-muted, rgba(15, 23, 42, 0.05))',
  fontSize: 10.5,
  lineHeight: 1.4,
};

const TOP_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  justifyContent: 'space-between',
  gap: 8,
  flexWrap: 'wrap',
};

const METRICS_ROW_STYLE: CSSProperties = {
  display: 'flex',
  alignItems: 'center',
  gap: 6,
  flexWrap: 'wrap',
};

const ACTIONS_ROW_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 6,
  flexWrap: 'wrap',
};

const CHIP_STYLE: CSSProperties = {
  display: 'inline-flex',
  alignItems: 'center',
  gap: 4,
  padding: '1px 6px',
  borderRadius: 'var(--st-r-pill, 9999px)',
  fontSize: 10,
  fontWeight: 500,
  background: 'rgba(148, 163, 184, 0.14)',
  color: 'var(--st-ink, inherit)',
  whiteSpace: 'nowrap',
};

const CHIP_OK_STYLE: CSSProperties = {
  ...CHIP_STYLE,
  background: 'var(--st-accent-soft, rgba(16, 185, 129, 0.14))',
  color: 'var(--st-accent, #059669)',
  fontWeight: 600,
};

const CHIP_WARN_STYLE: CSSProperties = {
  ...CHIP_STYLE,
  background: 'rgba(245, 158, 11, 0.16)',
  color: '#b45309',
  fontWeight: 600,
};

const CHIP_ERROR_STYLE: CSSProperties = {
  ...CHIP_STYLE,
  background: 'rgba(239, 68, 68, 0.14)',
  color: '#b91c1c',
  fontWeight: 600,
};

const MINI_BUTTON_STYLE: CSSProperties = {
  appearance: 'none',
  border: '1px solid var(--st-border, rgba(148, 163, 184, 0.35))',
  background: 'transparent',
  color: 'var(--st-ink, inherit)',
  borderRadius: 'var(--st-r-sm, 6px)',
  padding: '2px 7px',
  fontSize: 10,
  fontWeight: 500,
  cursor: 'pointer',
  whiteSpace: 'nowrap',
};

const FIX_TTM_BUTTON_STYLE: CSSProperties = {
  ...MINI_BUTTON_STYLE,
  borderColor: 'rgba(217, 119, 6, 0.55)',
  background: 'rgba(245, 158, 11, 0.16)',
  color: '#92400e',
  fontWeight: 600,
};

const FEEDBACK_BASE_STYLE: CSSProperties = {
  padding: '4px 8px',
  borderRadius: 'var(--st-r-sm, 6px)',
  fontSize: 10.5,
  lineHeight: 1.4,
};

const FEEDBACK_INFO_STYLE: CSSProperties = {
  ...FEEDBACK_BASE_STYLE,
  background: 'rgba(59, 130, 246, 0.10)',
  border: '1px solid rgba(59, 130, 246, 0.30)',
  color: '#1d4ed8',
};

const FEEDBACK_SUCCESS_STYLE: CSSProperties = {
  ...FEEDBACK_BASE_STYLE,
  background: 'rgba(16, 185, 129, 0.12)',
  border: '1px solid rgba(16, 185, 129, 0.35)',
  color: 'var(--st-accent, #047857)',
};

const FEEDBACK_WARN_STYLE: CSSProperties = {
  ...FEEDBACK_BASE_STYLE,
  background: 'rgba(245, 158, 11, 0.14)',
  border: '1px solid rgba(245, 158, 11, 0.40)',
  color: '#92400e',
};

const FEEDBACK_ERROR_STYLE: CSSProperties = {
  ...FEEDBACK_BASE_STYLE,
  background: 'rgba(239, 68, 68, 0.12)',
  border: '1px solid rgba(239, 68, 68, 0.35)',
  color: '#b91c1c',
};

const REC_LIST_STYLE: CSSProperties = {
  margin: 0,
  paddingLeft: 18,
  display: 'flex',
  flexDirection: 'column',
  gap: 3,
  fontSize: 10.5,
  color: 'var(--st-ink-muted, #475569)',
};

function normalizeStatus(raw?: string | null): Rx7800XtLinuxPreflightStatus {
  const upper = typeof raw === 'string' ? raw.trim().toUpperCase() : '';
  if (upper === 'READY' || upper === 'OK' || upper === 'PASS') return 'READY';
  if (upper === 'ERROR' || upper === 'FAIL' || upper === 'BLOCKED') return 'ERROR';
  return 'WARN';
}

function getStatusBadgeStyle(status: Rx7800XtLinuxPreflightStatus): CSSProperties {
  if (status === 'READY') return CHIP_OK_STYLE;
  if (status === 'ERROR') return CHIP_ERROR_STYLE;
  return CHIP_WARN_STYLE;
}

function getFeedbackStyle(kind: TtmFixFeedback['kind']): CSSProperties {
  if (kind === 'success') return FEEDBACK_SUCCESS_STYLE;
  if (kind === 'warn') return FEEDBACK_WARN_STYLE;
  if (kind === 'error') return FEEDBACK_ERROR_STYLE;
  return FEEDBACK_INFO_STYLE;
}

function formatGib(val?: number | null): string | null {
  if (typeof val !== 'number' || !Number.isFinite(val) || val < 0) return null;
  return `${val.toFixed(2)} GiB`;
}

function isCancelText(text: string): boolean {
  const lower = text.toLowerCase();
  return lower.includes('cancel') || lower.includes('dismiss') || lower.includes('キャンセル') || lower.includes('126');
}

export const Rx7800XtLinuxPreflightCard = memo(function Rx7800XtLinuxPreflightCard({
  endpoint = '/api/rx7800xt/linux-preflight',
  compact = true,
  defaultOpenRecommendations = false,
  className,
}: Rx7800XtLinuxPreflightCardProps) {
  const recPanelId = useId();
  const mountedRef = useRef(true);
  const [data, setData] = useState<Rx7800XtLinuxPreflightResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [offline, setOffline] = useState(false);
  const [recsOpen, setRecsOpen] = useState(defaultOpenRecommendations);
  const [refreshTick, setRefreshTick] = useState(0);
  const [fixingTtm, setFixingTtm] = useState(false);
  const [ttmFeedback, setTtmFeedback] = useState<TtmFixFeedback | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    setOffline(false);

    void api
      .get<Rx7800XtLinuxPreflightResponse>(endpoint, ac.signal)
      .then((resp) => {
        if (!mountedRef.current || ac.signal.aborted) return;
        if (!resp || typeof resp !== 'object') {
          setData(null);
          setOffline(true);
          return;
        }
        setData(resp);
        setOffline(false);
      })
      .catch(() => {
        if (!mountedRef.current || ac.signal.aborted) return;
        setData(null);
        setOffline(true);
      })
      .finally(() => {
        if (mountedRef.current && !ac.signal.aborted) {
          setLoading(false);
        }
      });

    return () => ac.abort();
  }, [endpoint, refreshTick]);

  const handleRefresh = useCallback(() => {
    setRefreshTick((t) => t + 1);
  }, []);

  const handleFixTtmGui = useCallback(async () => {
    if (fixingTtm) return;
    setFixingTtm(true);
    setTtmFeedback({
      kind: 'info',
      message: 'GUI認証ダイアログから TTM 85% を設定しています…（端末での sudo は不要です）',
    });

    try {
      const resp = await api.post<Rx7800XtFixTtmResponse>('/api/rx7800xt/gui-actions/fix-ttm', {
        targetPct: 85,
      });
      if (!mountedRef.current) return;

      const respMessage =
        (typeof resp?.messageJa === 'string' && resp.messageJa.trim()) ||
        (typeof resp?.message === 'string' && resp.message.trim()) ||
        '';
      const cancelled =
        Boolean(resp?.cancelled || resp?.canceled) ||
        resp?.exitCode === 126 ||
        (resp?.ok === false && isCancelText(respMessage || resp?.error || ''));

      if (cancelled) {
        setTtmFeedback({
          kind: 'warn',
          message: respMessage || 'GUI認証がキャンセルされました。TTM 設定は変更されていません。',
        });
        return;
      }

      if (resp?.ok === false) {
        setTtmFeedback({
          kind: 'error',
          message: respMessage || guiFailureText(resp?.error, 'TTM 85% のGUI設定に失敗しました。接続を確認して再試行してください。'),
        });
        return;
      }

      const rebootSuffix = resp?.rebootRequired ? '（完全反映のため再起動が必要な場合があります）' : '';
      setTtmFeedback({
        kind: 'success',
        message: `${respMessage || 'TTM 85% をGUIで設定しました。プリフライトを再診断します。'}${rebootSuffix}`,
      });
      setRefreshTick((t) => t + 1);
    } catch (e) {
      if (!mountedRef.current) return;
      const msg = e instanceof Error ? e.message : String(e);
      if (isCancelText(msg)) {
        setTtmFeedback({
          kind: 'warn',
          message: 'GUI認証がキャンセルされました。TTM 設定は変更されていません。',
        });
      } else {
        setTtmFeedback({
          kind: 'error',
          message: `TTM 85% のGUI設定に失敗しました。${guiFailureText(e, '接続を確認して再試行してください。')}`,
        });
      }
    } finally {
      if (mountedRef.current) {
        setFixingTtm(false);
      }
    }
  }, [fixingTtm]);

  if (offline && !loading) {
    return (
      <div
        className={className}
        style={STRIP_STYLE}
        role="status"
        aria-live="polite"
        data-testid="rx7800xt-linux-preflight-offline"
      >
        <div style={TOP_ROW_STYLE}>
          <div style={METRICS_ROW_STYLE}>
            <span style={{ fontWeight: 600, color: 'var(--st-ink-muted, #64748b)' }}>
              Linux Preflight (ROCm 10.2 / TTM 85%)
            </span>
            <span style={CHIP_STYLE}>オフライン（診断API未接続）</span>
          </div>
          <button
            type="button"
            style={MINI_BUTTON_STYLE}
            onClick={handleRefresh}
            data-testid="rx7800xt-linux-preflight-retry"
          >
            再試行
          </button>
        </div>
      </div>
    );
  }

  if (loading && !data) {
    return (
      <div
        className={className}
        style={STRIP_STYLE}
        role="status"
        aria-live="polite"
        data-testid="rx7800xt-linux-preflight-loading"
      >
        <span style={{ color: 'var(--st-ink-muted, #64748b)' }}>
          Linux 環境診断中（ROCm 10.2 / AMDGPU TTM 85%…）
        </span>
      </div>
    );
  }

  if (!data) {
    return null;
  }

  const status = normalizeStatus(data.status);
  const rocmLabel = data.rocmVersion ? `ROCm ${data.rocmVersion}` : 'ROCm 10.2';

  const ttmCapGib =
    typeof data.ttmPinnedCapGib === 'number'
      ? data.ttmPinnedCapGib
      : typeof data.ttm?.pinnedCapGib === 'number'
        ? data.ttm.pinnedCapGib
        : null;
  const ttmPct =
    typeof data.ttmPinnedPct === 'number'
      ? data.ttmPinnedPct
      : typeof data.ttm?.pinnedPct === 'number'
        ? data.ttm.pinnedPct
        : 85;
  const ttmCapLabel = formatGib(ttmCapGib) ?? '—';
  const ttmConfigured = ttmCapGib !== null && ttmCapGib > 0 && ttmPct >= 80;
  const ttmNeedsFix = !ttmConfigured || (status === 'WARN' && ttmPct < 85);

  const vramTotalGib =
    typeof data.vramTotalGib === 'number'
      ? data.vramTotalGib
      : typeof data.vramTotalMib === 'number'
        ? data.vramTotalMib / 1024
        : null;
  const vramLabel = formatGib(vramTotalGib) ?? '16.00 GiB';

  const kvFp8Ok =
    data.kvFp8Disabled === true || data.env?.STRATA_KV_FP8 === '0';

  const cpuVisionGib =
    typeof data.cpuVisionVramGib === 'number' && Number.isFinite(data.cpuVisionVramGib)
      ? data.cpuVisionVramGib
      : 0;
  const cpuVisionLabel = `${cpuVisionGib.toFixed(2)} GiB`;

  const recommendations = Array.isArray(data.recommendationsJa)
    ? data.recommendationsJa.filter((item): item is string => typeof item === 'string' && item.trim().length > 0)
    : [];

  return (
    <div
      className={className}
      style={{
        ...STRIP_STYLE,
        ...(compact ? undefined : { padding: '8px 10px' }),
      }}
      aria-label="Linux ROCm / TTM プリフライト診断"
      data-testid="rx7800xt-linux-preflight-card"
    >
      <div style={TOP_ROW_STYLE}>
        <div style={METRICS_ROW_STYLE}>
          <span style={getStatusBadgeStyle(status)} data-testid="rx7800xt-preflight-status">
            {status}
          </span>
          <span style={{ fontWeight: 600 }}>{rocmLabel}</span>
          <span
            style={ttmNeedsFix ? CHIP_WARN_STYLE : CHIP_STYLE}
            data-testid="rx7800xt-preflight-ttm"
          >
            TTM {ttmPct}% cap: <strong>{ttmCapLabel}</strong>
          </span>
          <span style={CHIP_STYLE} data-testid="rx7800xt-preflight-vram">
            VRAM: <strong>{vramLabel}</strong>
          </span>
          <span
            style={kvFp8Ok ? CHIP_OK_STYLE : CHIP_ERROR_STYLE}
            data-testid="rx7800xt-preflight-kv-fp8"
          >
            STRATA_KV_FP8=0 {kvFp8Ok ? '✓' : '✗'}
          </span>
          <span style={CHIP_OK_STYLE} data-testid="rx7800xt-preflight-cpu-vision">
            CPU Vision {cpuVisionLabel}
          </span>
        </div>

        <div style={ACTIONS_ROW_STYLE}>
          {ttmNeedsFix ? (
            <button
              type="button"
              style={FIX_TTM_BUTTON_STYLE}
              disabled={fixingTtm || loading}
              onClick={() => void handleFixTtmGui()}
              data-testid="rx7800xt-preflight-fix-ttm-btn"
            >
              {fixingTtm ? 'TTM 85% 設定中…' : 'TTM 85% をGUIで設定'}
            </button>
          ) : null}
          {recommendations.length > 0 ? (
            <button
              type="button"
              style={MINI_BUTTON_STYLE}
              aria-expanded={recsOpen}
              aria-controls={recPanelId}
              onClick={() => setRecsOpen((prev) => !prev)}
              data-testid="rx7800xt-preflight-recs-toggle"
            >
              {recsOpen ? '推奨を閉じる ▲' : `推奨事項（${recommendations.length}） ▼`}
            </button>
          ) : null}
          <button
            type="button"
            style={MINI_BUTTON_STYLE}
            disabled={loading || fixingTtm}
            onClick={handleRefresh}
            data-testid="rx7800xt-preflight-refresh"
          >
            {loading ? '更新中…' : '再診断'}
          </button>
        </div>
      </div>

      {ttmFeedback ? (
        <div
          role={ttmFeedback.kind === 'error' ? 'alert' : 'status'}
          aria-live={ttmFeedback.kind === 'error' ? 'assertive' : 'polite'}
          style={getFeedbackStyle(ttmFeedback.kind)}
          data-testid={`rx7800xt-preflight-ttm-feedback-${ttmFeedback.kind}`}
        >
          {ttmFeedback.message}
        </div>
      ) : null}

      {recsOpen && recommendations.length > 0 ? (
        <ul id={recPanelId} style={REC_LIST_STYLE} data-testid="rx7800xt-preflight-recs-list">
          {recommendations.map((rec, idx) => (
            <li key={`${idx}-${rec.slice(0, 24)}`}>{rec}</li>
          ))}
        </ul>
      ) : null}
    </div>
  );
});

export default Rx7800XtLinuxPreflightCard;
