import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { Btn } from './ui';

export type RlvrTestStatus = 'PASS' | 'FAIL' | 'TIMEOUT';
export type CompareKldTier = 'OFF' | 'GOLD_AUTO_ACCEPT' | 'SILVER_ACCEPTABLE' | 'REJECT';

export interface RlvrAutoTestBadge {
  status: RlvrTestStatus;
  warnings?: number;
  detail?: string;
}

export interface LocalRlhfCandidate {
  id: string;
  title?: string;
  content: string;
  rlvr?: RlvrAutoTestBadge | null;
  rewardScore?: number | null;
}

export interface LocalRlhfBonMeta {
  n: number;
  margin?: number;
  baseWeightDeltaKld?: number;
}

export interface LocalRlhfRsdMeta {
  acceptRate?: number;
  estimatedFlopsSavingsRatio?: number;
}

export interface LocalRlhfKldTierBadge {
  tier: CompareKldTier;
  label?: string;
  deltaKld?: number;
}

export type LocalRlhfVoteChoice = 'A' | 'tie' | 'B';

export interface LocalRlhfCompareCardProps {
  enabled?: boolean;
  pairId: string;
  prompt?: string;
  abMode?: string;
  bonMeta?: LocalRlhfBonMeta | null;
  rsdMeta?: LocalRlhfRsdMeta | null;
  kldTier?: LocalRlhfKldTierBadge | null;
  candidateA: LocalRlhfCandidate;
  candidateB: LocalRlhfCandidate;
  onVoted?: (choice: LocalRlhfVoteChoice) => void;
}

const VOTE_ROUTE = '/api/local-rlhf/vote';

function badgeTone(status: RlvrTestStatus): { label: string; color: string; background: string } {
  switch (status) {
    case 'PASS':
      return { label: 'PASS', color: '#14532d', background: '#dcfce7' };
    case 'FAIL':
      return { label: 'FAIL', color: '#7f1d1d', background: '#fee2e2' };
    case 'TIMEOUT':
      return { label: 'TIMEOUT', color: '#78350f', background: '#fef3c7' };
  }
}

function kldBadgeTone(tier: CompareKldTier): { label: string; color: string; background: string } {
  switch (tier) {
    case 'GOLD_AUTO_ACCEPT':
      return { label: 'GOLD (ΔKLD ≤ 0.001)', color: '#14532d', background: '#dcfce7' };
    case 'SILVER_ACCEPTABLE':
      return { label: 'SILVER (ΔKLD ≤ 0.005)', color: '#78350f', background: '#fef3c7' };
    case 'REJECT':
      return { label: 'REJECT (ΔKLD > 0.005)', color: '#7f1d1d', background: '#fee2e2' };
    case 'OFF':
    default:
      return { label: 'OFF (ΔKLD = 0)', color: '#334155', background: '#e2e8f0' };
  }
}

function CandidatePane({
  slot,
  candidate,
  selected,
}: {
  slot: 'A' | 'B';
  candidate: LocalRlhfCandidate;
  selected: boolean;
}) {
  const badge = candidate.rlvr ? badgeTone(candidate.rlvr.status) : null;
  const warningCount = typeof candidate.rlvr?.warnings === 'number' && Number.isFinite(candidate.rlvr.warnings)
    ? Math.max(0, Math.round(candidate.rlvr.warnings))
    : 0;

  return (
    <article
      className="st-card stack"
      aria-label={`候補 ${slot}`}
      style={{
        padding: '12px',
        border: selected ? '2px solid currentColor' : '1px solid rgba(128, 128, 128, 0.3)',
        borderRadius: '8px',
        minWidth: 0,
      }}
    >
      <header className="row" style={{ justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
        <strong>{candidate.title ?? `候補 ${slot}`}</strong>
        <div className="row xs" style={{ gap: '6px', alignItems: 'center' }}>
          {badge && (
            <span
              title={candidate.rlvr?.detail}
              style={{
                padding: '2px 6px',
                borderRadius: '4px',
                fontWeight: 600,
                color: badge.color,
                background: badge.background,
              }}
            >
              RLVR: {badge.label}（警告 {warningCount}件）
            </span>
          )}
          {typeof candidate.rewardScore === 'number' && Number.isFinite(candidate.rewardScore) && (
            <span className="muted">報酬スコア: {candidate.rewardScore.toFixed(3)}</span>
          )}
        </div>
      </header>
      <div style={{ whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>{candidate.content}</div>
    </article>
  );
}

function LocalRlhfCompareCardBody({
  pairId,
  prompt,
  abMode = 'all_turns',
  bonMeta,
  rsdMeta,
  kldTier,
  candidateA,
  candidateB,
  onVoted,
}: Omit<LocalRlhfCompareCardProps, 'enabled'>) {
  const mountedRef = useRef(true);
  const pairIdRef = useRef(pairId);
  pairIdRef.current = pairId;
  const [busy, setBusy] = useState(false);
  const [voted, setVoted] = useState<LocalRlhfVoteChoice | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);

  useEffect(() => {
    setBusy(false);
    setVoted(null);
    setError('');
  }, [pairId]);

  const submitVote = async (choice: LocalRlhfVoteChoice) => {
    if (busy || voted !== null) return;
    const activePairId = pairId;
    setBusy(true);
    setError('');
    try {
      await api.post(VOTE_ROUTE, {
        pairId: activePairId,
        choice,
        vote: choice,
        candidateAId: candidateA.id,
        candidateBId: candidateB.id,
      });
      if (!mountedRef.current || pairIdRef.current !== activePairId) return;
      setVoted(choice);
      onVoted?.(choice);
    } catch (e) {
      if (!mountedRef.current || pairIdRef.current !== activePairId) return;
      setError(e instanceof Error ? e.message : '評価の送信に失敗しました。');
    } finally {
      if (mountedRef.current && pairIdRef.current === activePairId) {
        setBusy(false);
      }
    }
  };

  const kldTone = kldTier ? kldBadgeTone(kldTier.tier) : null;

  return (
    <section className="st-card stack" aria-label="ローカル RLHF A/B 比較評価">
      <div className="row" style={{ justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
        <div className="row" style={{ gap: '6px', alignItems: 'center', flexWrap: 'wrap' }}>
          <strong>A/B 応答比較（ローカル RLHF）</strong>
          <span className="xs muted">A/B: {abMode}</span>
          {bonMeta && Number.isFinite(bonMeta.n) && (
            <span className="xs muted">
              Adaptive BoN N={bonMeta.n}
              {typeof bonMeta.margin === 'number' && Number.isFinite(bonMeta.margin) ? ` (Δ=${bonMeta.margin.toFixed(3)})` : ''}
            </span>
          )}
          {rsdMeta && typeof rsdMeta.acceptRate === 'number' && Number.isFinite(rsdMeta.acceptRate) && (
            <span className="xs muted">
              RSD 採択 {Math.round(rsdMeta.acceptRate * 100)}%
            </span>
          )}
          {kldTone && (
            <span
              className="xs"
              style={{
                padding: '2px 6px',
                borderRadius: '4px',
                fontWeight: 600,
                color: kldTone.color,
                background: kldTone.background,
              }}
            >
              {kldTier?.label ?? kldTone.label}
            </span>
          )}
        </div>
        {prompt && <span className="xs muted">{prompt}</span>}
      </div>

      <div
        className="local-rlhf-compare-grid"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
          gap: '12px',
        }}
      >
        <CandidatePane slot="A" candidate={candidateA} selected={voted === 'A'} />
        <CandidatePane slot="B" candidate={candidateB} selected={voted === 'B'} />
      </div>

      <div className="row" style={{ gap: '8px', justifyContent: 'center', flexWrap: 'wrap' }}>
        <Btn
          size="sm"
          variant={voted === 'A' ? 'primary' : 'secondary'}
          disabled={busy || voted !== null}
          onClick={() => void submitVote('A')}
        >
          A が良い
        </Btn>
        <Btn
          size="sm"
          variant={voted === 'tie' ? 'primary' : 'secondary'}
          disabled={busy || voted !== null}
          onClick={() => void submitVote('tie')}
        >
          引き分け
        </Btn>
        <Btn
          size="sm"
          variant={voted === 'B' ? 'primary' : 'secondary'}
          disabled={busy || voted !== null}
          onClick={() => void submitVote('B')}
        >
          B が良い
        </Btn>
      </div>

      {voted !== null && (
        <span className="xs muted" role="status">
          評価を記録しました（選択: {voted === 'A' ? 'A が良い' : voted === 'B' ? 'B が良い' : '引き分け'}）。
        </span>
      )}
      {error && (
        <span className="xs" role="alert">
          {error}
        </span>
      )}
    </section>
  );
}

/**
 * Side-by-side 2-column A/B comparison card for Local RLHF voting.
 * Returns null immediately when enabled !== true to guarantee zero DOM cost when OFF.
 */
export function LocalRlhfCompareCard(props: LocalRlhfCompareCardProps) {
  if (props.enabled !== true) return null;
  const { enabled: _enabled, ...rest } = props;
  return <LocalRlhfCompareCardBody {...rest} />;
}

export default LocalRlhfCompareCard;
