import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { useImeKeys } from '../lib/ime-keys';
import { Btn } from './ui';

export type KldTierCode = 'OFF' | 'GOLD_AUTO_ACCEPT' | 'SILVER_ACCEPTABLE' | 'REJECT';

export interface KldTierInfo {
  tier: KldTierCode;
  label: string;
  shortLabel: string;
  allowed?: boolean;
  deltaKld?: number;
}

export interface AdaptiveBonTelemetry {
  enabled: boolean;
  scheduledN: number;
  totalRuns?: number;
  lastMargin?: number;
  baseWeightDeltaKld?: number;
}

export interface RsdTelemetry {
  enabled: boolean;
  totalSteps?: number;
  acceptRate?: number;
  estimatedFlopsSavingsRatio?: number;
}

export interface VramHeadroomStatus {
  enabled: boolean;
  safeCapMiB: number;
  wddmBudgetMiB?: number;
  headroom?: {
    dedicatedMiB: number;
    sharedMiB: number;
    headroomMiB: number;
    utilizationPct: number;
    withinSafeCap: boolean;
  };
}

export interface LocalRlhfSettings {
  enabled: boolean;
  rlvrEnabled: boolean;
  hybridAlpha: number;
}

export interface LocalRlhfStatus extends LocalRlhfSettings {
  pairCount: number;
  rewardModelStatus: string;
  activeAdapter: string | null;
  deltaKld?: number;
  abMode?: string;
  kldTier?: KldTierInfo;
  adaptiveBon?: AdaptiveBonTelemetry;
  rsd?: RsdTelemetry;
  vram?: VramHeadroomStatus;
}

export const DEFAULT_LOCAL_RLHF_SETTINGS: LocalRlhfSettings = {
  enabled: false,
  rlvrEnabled: false,
  hybridAlpha: 0.6,
};

const DEFAULT_STATUS: LocalRlhfStatus = {
  ...DEFAULT_LOCAL_RLHF_SETTINGS,
  pairCount: 0,
  rewardModelStatus: '未学習',
  activeAdapter: null,
  deltaKld: 0,
  abMode: 'all_turns',
  kldTier: {
    tier: 'OFF',
    label: 'OFF (ΔKLD = 0)',
    shortLabel: 'OFF',
    allowed: true,
    deltaKld: 0,
  },
  adaptiveBon: {
    enabled: false,
    scheduledN: 1,
    totalRuns: 0,
    lastMargin: 0,
    baseWeightDeltaKld: 0,
  },
  rsd: {
    enabled: false,
    totalSteps: 0,
    acceptRate: 0,
    estimatedFlopsSavingsRatio: 0,
  },
  vram: {
    enabled: false,
    safeCapMiB: 14848,
  },
};

const ROUTES = {
  status: '/api/local-rlhf/status',
  settings: '/api/local-rlhf/settings',
  train: '/api/local-rlhf/train',
  rollback: '/api/local-rlhf/rollback',
} as const;

const RANGE_COMMIT_KEYS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'PageUp', 'PageDown']);

function clampAlpha(value: number): number {
  if (!Number.isFinite(value)) return DEFAULT_LOCAL_RLHF_SETTINGS.hybridAlpha;
  return Math.min(1, Math.max(0, Math.round(value * 100) / 100));
}

function kldTierTone(tier: KldTierCode): { color: string; background: string } {
  switch (tier) {
    case 'GOLD_AUTO_ACCEPT':
      return { color: '#14532d', background: '#dcfce7' };
    case 'SILVER_ACCEPTABLE':
      return { color: '#78350f', background: '#fef3c7' };
    case 'REJECT':
      return { color: '#7f1d1d', background: '#fee2e2' };
    case 'OFF':
    default:
      return { color: '#334155', background: '#e2e8f0' };
  }
}

/**
 * Opt-in settings card for Local RLHF (A/B preference + Adaptive BoN/RSD + lightweight RLVR / lm_head LoRA).
 * Strictly OFF by default so disabled users incur ΔKLD = 0 and zero inference overhead.
 */
export function LocalRlhfSetting() {
  const [status, setStatus] = useState<LocalRlhfStatus>(DEFAULT_STATUS);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState('');
  const [error, setError] = useState('');
  const ime = useImeKeys();
  const mounted = useRef(true);
  const opSeq = useRef(0);
  const statusRef = useRef(status);
  statusRef.current = status;
  const refreshController = useRef<AbortController | null>(null);

  const isEnabled = status.enabled === true;

  const mergeStatus = (prev: LocalRlhfStatus, data?: Partial<LocalRlhfStatus> | null): LocalRlhfStatus => {
    const enabled = data?.enabled === true;
    const rawAlpha =
      typeof data?.hybridAlpha === 'number'
        ? data.hybridAlpha
        : typeof (data as { alphaRlvr?: number } | null | undefined)?.alphaRlvr === 'number'
          ? (data as { alphaRlvr: number }).alphaRlvr
          : prev.hybridAlpha;
    const rawRlvr =
      typeof data?.rlvrEnabled === 'boolean'
        ? data.rlvrEnabled
        : typeof (data as { autoTest?: boolean } | null | undefined)?.autoTest === 'boolean'
          ? (data as { autoTest: boolean }).autoTest
          : prev.rlvrEnabled;
    const nextPairCount =
      typeof data?.pairCount === 'number' && Number.isFinite(data.pairCount) && data.pairCount >= 0
        ? Math.floor(data.pairCount)
        : prev.pairCount;
    return {
      ...prev,
      ...data,
      enabled,
      rlvrEnabled: enabled && rawRlvr === true,
      hybridAlpha: clampAlpha(rawAlpha),
      pairCount: nextPairCount,
      rewardModelStatus: typeof data?.rewardModelStatus === 'string' && data.rewardModelStatus ? data.rewardModelStatus : prev.rewardModelStatus,
      activeAdapter: data?.activeAdapter ?? null,
      abMode: data?.abMode ?? prev.abMode ?? 'all_turns',
      deltaKld: enabled ? (typeof data?.deltaKld === 'number' && Number.isFinite(data.deltaKld) ? data.deltaKld : prev.deltaKld ?? 0) : 0,
      kldTier: data?.kldTier ?? (enabled ? prev.kldTier : DEFAULT_STATUS.kldTier),
      adaptiveBon: data?.adaptiveBon ?? prev.adaptiveBon,
      rsd: data?.rsd ?? prev.rsd,
      vram: data?.vram ?? prev.vram,
    };
  };

  const refreshStatus = async (signal?: AbortSignal, expectedSeq?: number) => {
    const data = await api.get<Partial<LocalRlhfStatus>>(ROUTES.status, signal);
    if (!mounted.current || signal?.aborted) return;
    if (expectedSeq !== undefined && expectedSeq !== opSeq.current) return;
    setStatus(prev => mergeStatus(prev, data));
  };

  useEffect(() => {
    mounted.current = true;
    const initSeq = opSeq.current;
    const controller = new AbortController();
    refreshController.current = controller;
    refreshStatus(controller.signal, initSeq)
      .catch(() => {
        if (mounted.current && !controller.signal.aborted) {
          setError('ローカル RLHF の状態を取得できませんでした（現在は OFF・ΔKLD = 0）。');
        }
      })
      .finally(() => {
        if (mounted.current && !controller.signal.aborted) setLoading(false);
      });
    return () => {
      mounted.current = false;
      controller.abort();
      refreshController.current?.abort();
    };
  }, []);

  const persistSettings = async (patch: Partial<LocalRlhfSettings>) => {
    refreshController.current?.abort();
    const seq = ++opSeq.current;
    const current = statusRef.current;
    const nextEnabled = patch.enabled !== undefined ? patch.enabled === true : current.enabled === true;
    const nextSettings: LocalRlhfSettings = {
      enabled: nextEnabled,
      rlvrEnabled: nextEnabled ? (patch.rlvrEnabled ?? current.rlvrEnabled) === true : false,
      hybridAlpha: clampAlpha(patch.hybridAlpha ?? current.hybridAlpha),
    };

    setStatus(prev => ({ ...prev, ...nextSettings }));
    setBusy(true);
    setNotice('');
    setError('');
    try {
      const saved = await api.post<Partial<LocalRlhfStatus> & { status?: Partial<LocalRlhfStatus> }>(
        ROUTES.settings,
        nextSettings,
      );
      if (!mounted.current || seq !== opSeq.current) return;
      const payload = saved?.status ?? saved;
      setStatus(prev => mergeStatus(prev, { ...nextSettings, ...payload }));
      setNotice(
        nextSettings.enabled
          ? 'ローカル RLHF 設定を保存しました（全ターン A/B 比較・Adaptive BoN/RSD 有効）。'
          : 'ローカル RLHF を OFF にしました（ΔKLD = 0・影響ゼロ）。',
      );
    } catch (e) {
      if (mounted.current && seq === opSeq.current) {
        setError(e instanceof Error ? e.message : 'ローカル RLHF 設定の保存に失敗しました。');
      }
    } finally {
      if (mounted.current && seq === opSeq.current) setBusy(false);
    }
  };

  const triggerTrain = async () => {
    const current = statusRef.current;
    if (current.enabled !== true) return;
    refreshController.current?.abort();
    const seq = ++opSeq.current;
    setBusy(true);
    setNotice('');
    setError('');
    try {
      const res = await api.post<{ ok?: boolean; message?: string; status?: Partial<LocalRlhfStatus> }>(
        ROUTES.train,
        {
          rlvrEnabled: current.rlvrEnabled,
          hybridAlpha: clampAlpha(current.hybridAlpha),
        },
      );
      if (!mounted.current || seq !== opSeq.current) return;
      if (res?.status) {
        setStatus(prev => mergeStatus(prev, res.status));
      } else {
        refreshController.current?.abort();
        const controller = new AbortController();
        refreshController.current = controller;
        await refreshStatus(controller.signal, seq);
      }
      if (mounted.current && seq === opSeq.current) {
        setNotice(res?.message ?? '軽量学習（Reward + lm_head LoRA）を実行しました。');
      }
    } catch (e) {
      if (mounted.current && seq === opSeq.current) {
        setError(e instanceof Error ? e.message : '軽量学習の実行に失敗しました。');
      }
    } finally {
      if (mounted.current && seq === opSeq.current) setBusy(false);
    }
  };

  const triggerRollback = async () => {
    refreshController.current?.abort();
    const seq = ++opSeq.current;
    setBusy(true);
    setNotice('');
    setError('');
    try {
      const res = await api.post<{ ok?: boolean; message?: string; status?: Partial<LocalRlhfStatus> }>(
        ROUTES.rollback,
        {},
      );
      if (!mounted.current || seq !== opSeq.current) return;
      if (res?.status) {
        setStatus(prev => mergeStatus(prev, { ...res.status, activeAdapter: null, deltaKld: 0 }));
      } else {
        setStatus(prev => ({ ...prev, activeAdapter: null, deltaKld: 0, kldTier: DEFAULT_STATUS.kldTier }));
        refreshController.current?.abort();
        const controller = new AbortController();
        refreshController.current = controller;
        await refreshStatus(controller.signal, seq).catch(() => undefined);
      }
      if (mounted.current && seq === opSeq.current) {
        setNotice(res?.message ?? 'アダプタを解除し、ΔKLD = 0 の初期状態に戻しました。');
      }
    } catch (e) {
      if (mounted.current && seq === opSeq.current) {
        setError(e instanceof Error ? e.message : 'アダプタ解除に失敗しました。');
      }
    } finally {
      if (mounted.current && seq === opSeq.current) setBusy(false);
    }
  };

  const safeAlpha = clampAlpha(status.hybridAlpha);
  const alphaPercent = Math.round(safeAlpha * 100);
  const abPercent = 100 - alphaPercent;
  const kldTier = status.kldTier ?? DEFAULT_STATUS.kldTier!;
  const tierTone = kldTierTone(isEnabled ? kldTier.tier : 'OFF');
  const rawBonN = status.adaptiveBon?.scheduledN;
  const bonScheduledN = isEnabled ? (typeof rawBonN === 'number' && Number.isFinite(rawBonN) && rawBonN >= 1 ? Math.floor(rawBonN) : 4) : 1;
  const rawAccept = status.rsd?.acceptRate;
  const rsdAcceptPct = typeof rawAccept === 'number' && Number.isFinite(rawAccept) ? Math.min(100, Math.max(0, Math.round(rawAccept * 100))) : 0;
  const rawSavings = status.rsd?.estimatedFlopsSavingsRatio;
  const rsdSavingsPct = typeof rawSavings === 'number' && Number.isFinite(rawSavings) ? Math.min(100, Math.max(0, Math.round(rawSavings * 100))) : 0;
  const rawCap = status.vram?.safeCapMiB;
  const safeCapMiB = typeof rawCap === 'number' && Number.isFinite(rawCap) && rawCap > 0 ? Math.round(rawCap) : 14848;
  const rawHeadroom = status.vram?.headroom?.headroomMiB;
  const headroomMiB = typeof rawHeadroom === 'number' && Number.isFinite(rawHeadroom) ? Math.max(0, Math.round(rawHeadroom)) : undefined;
  const safePairCount = Number.isFinite(status.pairCount) && status.pairCount >= 0 ? Math.floor(status.pairCount) : 0;

  return (
    <section className="st-card stack" aria-label="ローカル RLHF 設定">
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
        <strong>ローカル RLHF（A/B テスト＋軽量強化学習）</strong>
        <span className="xs muted">
          {loading ? '読込中…' : isEnabled ? `ON (${status.abMode ?? 'all_turns'})` : 'OFF (ΔKLD = 0)'}
        </span>
      </div>

      <fieldset className="stack" disabled={busy}>
        <label className="row">
          <input
            type="checkbox"
            role="switch"
            aria-checked={isEnabled}
            checked={isEnabled}
            onChange={e => void persistSettings({ enabled: e.target.checked })}
          />
          <span>ローカル RLHF（A/B テスト＋軽量強化学習）を有効化</span>
        </label>
        <p className="xs muted">
          デフォルト OFF。OFF 時は <code>ΔKLD = 0</code>（モデル重み・推論品質・速度への影響ゼロ）を保証します。
        </p>

        <label className="row" style={{ opacity: isEnabled ? 1 : 0.6 }}>
          <input
            type="checkbox"
            role="switch"
            aria-checked={isEnabled && status.rlvrEnabled}
            checked={isEnabled && status.rlvrEnabled}
            disabled={busy || status.enabled !== true}
            onChange={e => void persistSettings({ rlvrEnabled: e.target.checked })}
          />
          <span>コード自動テスト採点（RLVR）</span>
        </label>

        <label className="input-field" style={{ opacity: isEnabled ? 1 : 0.6 }}>
          <span className="row" style={{ justifyContent: 'space-between' }}>
            <span>ハイブリッド重み（α = {safeAlpha.toFixed(2)}）</span>
            <span className="xs muted">
              自動テスト重視 {alphaPercent}% / 日本語 A/B 評価重視 {abPercent}%
            </span>
          </span>
          <input
            type="range"
            min={0.0}
            max={1.0}
            step={0.05}
            value={safeAlpha}
            disabled={busy || status.enabled !== true}
            aria-label="ハイブリッド重み α（自動テスト重視 vs 日本語 A/B 評価重視）"
            onChange={e => {
              const nextAlpha = clampAlpha(Number(e.target.value));
              setStatus(prev => ({ ...prev, hybridAlpha: nextAlpha }));
            }}
            onMouseUp={e => void persistSettings({ hybridAlpha: clampAlpha(Number((e.target as HTMLInputElement).value)) })}
            {...ime.events}
            onKeyDown={e => {
              if (ime.owns(e) || e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process') {
                if (e.key === 'Enter' || e.key === 'Escape') {
                  e.preventDefault();
                  e.stopPropagation();
                }
              }
            }}
            onKeyUp={e => {
              if (e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process') return;
              if (RANGE_COMMIT_KEYS.has(e.key)) {
                void persistSettings({ hybridAlpha: clampAlpha(Number((e.target as HTMLInputElement).value)) });
              }
            }}
          />
          <span className="row xs muted" style={{ justifyContent: 'space-between' }}>
            <span>0.0（日本語 A/B 評価重視）</span>
            <span>0.6（既定）</span>
            <span>1.0（自動テスト重視）</span>
          </span>
        </label>

        <div className="stack xs" role="region" aria-label="ローカル RLHF 状態">
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">A/B 比較モード</span>
            <strong>{isEnabled ? `全ターン比較 (${status.abMode ?? 'all_turns'})` : '無効 (OFF)'}</strong>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">Adaptive BoN / RSD 状態</span>
            <strong>
              {isEnabled
                ? `BoN N=${bonScheduledN} · RSD 採択 ${rsdAcceptPct}% (FLOPs削減 ${rsdSavingsPct}%)`
                : '待機中 (OFF・N=1)'}
            </strong>
          </div>
          <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
            <span className="muted">Fixed-Baseline ΔKLD ゲート</span>
            <span
              style={{
                padding: '2px 6px',
                borderRadius: '4px',
                fontWeight: 600,
                color: tierTone.color,
                background: tierTone.background,
              }}
            >
              {isEnabled ? (kldTier.label || 'OFF (ΔKLD = 0)') : 'OFF (ΔKLD = 0)'}
            </span>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">RX 7800 XT 安全 VRAM 上限</span>
            <strong>
              {typeof headroomMiB === 'number'
                ? `${safeCapMiB} MiB（残余 ${headroomMiB} MiB）`
                : `${safeCapMiB} MiB Safe HIP Cap`}
            </strong>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">蓄積ペア数</span>
            <strong>{safePairCount} ペア</strong>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">報酬モデル状態</span>
            <strong>{status.rewardModelStatus}</strong>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <span className="muted">適用中 lm_head LoRA アダプタ</span>
            <strong>{status.activeAdapter ? status.activeAdapter : 'なし（ΔKLD = 0）'}</strong>
          </div>
        </div>

        <div className="row" style={{ gap: '8px', flexWrap: 'wrap' }}>
          <Btn
            size="sm"
            variant="primary"
            disabled={busy || status.enabled !== true}
            onClick={() => void triggerTrain()}
          >
            今すぐ軽量学習（Reward + lm_head LoRA）
          </Btn>
          <Btn
            size="sm"
            variant="secondary"
            disabled={busy}
            onClick={() => void triggerRollback()}
          >
            アダプタ解除（ΔKLD=0 に戻す）
          </Btn>
        </div>

        {notice && (
          <span className="xs muted" role="status">
            {notice}
          </span>
        )}
        {error && (
          <span className="xs" role="alert">
            {error}
          </span>
        )}
      </fieldset>
    </section>
  );
}

export default LocalRlhfSetting;
