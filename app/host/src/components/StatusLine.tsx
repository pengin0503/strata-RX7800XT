import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { activeStatusWords, formatTurnElapsed, isPlayful, useLiveStatus } from '../lib/live-status';
import { extractNativePrefill } from '../lib/live-prefill';
import { useNative } from '../lib/native';
import { getState } from '../lib/store';

const isHidden = () => typeof document !== 'undefined' && document.visibilityState === 'hidden';

/**
 * The line under the newest message while the model works: a live pulse, what stage/action it is doing now,
 * active generation speed, elapsed duration, and token count — plus an amber stall cue if engine & stream sit idle >45s.
 */
export function StatusLine({
  sessionId,
  startedAt,
  tokens,
  tps,
  stageTitle,
  completedStages,
  hasContent,
  hasReasoning,
}: {
  sessionId: string | null;
  startedAt: number;
  tokens?: number;
  tps?: number;
  stageTitle?: string | null;
  completedStages?: number;
  hasContent?: boolean;
  hasReasoning?: boolean;
}) {
  const frame = useLiveStatus(sessionId);
  const nativeSnap = useNative(n => n);
  const engineSnap = (() => {
    const inst = nativeSnap?.instances?.find(i => i.id === nativeSnap.defaultId && i.status === 'ready')
      ?? nativeSnap?.instances?.find(i => i.status === 'ready');
    if (!inst) return '';
    const live = inst.metrics?.live as { state?: string; tps?: number; predicted_per_second?: number; prompt_per_second?: number } | undefined;
    const phase = live?.state ?? inst.phase ?? 'idle';
    const rawSpeed = Number(live?.tps ?? live?.predicted_per_second ?? live?.prompt_per_second ?? 0);
    const speed = Number.isFinite(rawSpeed) && rawSpeed > 0 ? rawSpeed : 0;
    return `${phase}|${speed > 0 ? speed.toFixed(1) : ''}`;
  })();
  const session = sessionId ? getState().sessions.find(s => s.id === sessionId) ?? null : null;
  const prefill = extractNativePrefill(nativeSnap, session, getState().sessions);
  const [enginePhase, engineSpeedRaw] = engineSnap ? engineSnap.split('|') : ['', ''];
  const parsedEngineSpeed = engineSpeedRaw ? Number(engineSpeedRaw) : NaN;
  const engineSpeed = Number.isFinite(parsedEngineSpeed) && parsedEngineSpeed > 0 ? parsedEngineSpeed : null;

  const [now, setNow] = useState(() => Date.now());
  const [rotation, setRotation] = useState(0);
  const lastActivityRef = useRef<number>(Date.now());
  const count = frame?.tokens ?? tokens;

  useEffect(() => {
    lastActivityRef.current = Date.now();
  }, [sessionId, frame?.seq, frame?.receivedAt, count, tps, engineSnap]);

  useEffect(() => {
    if (!frame) return;
    const tick = setInterval(() => { if (!isHidden()) setNow(Date.now()); }, 1000);
    const onVis = () => { if (!isHidden()) setNow(Date.now()); };
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVis);
    return () => {
      clearInterval(tick);
      if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVis);
    };
  }, [!!frame]);

  const playful = !!frame && isPlayful(frame);
  useEffect(() => {
    if (!playful) { setRotation(0); return; }
    const spin = setInterval(() => { if (!isHidden()) setRotation(r => r + 1); }, 3500);
    return () => clearInterval(spin);
  }, [playful]);

  if (!frame) return null;

  const silentSec = Math.floor(Math.max(0, now - lastActivityRef.current) / 1000);
  const stalled = frame.phase === 'waiting' && (!enginePhase || enginePhase === 'idle') && silentSec >= 45;
  const shownTps: number | null = !stalled
    ? (typeof tps === 'number' && Number.isFinite(tps) && tps > 0 ? tps : engineSpeed)
    : null;
  const effectivePhase = (frame.phase === 'answering' && hasContent === false && hasReasoning) ? 'thinking' : frame.phase;
  const label = activeStatusWords(frame, rotation, {
    stageTitle,
    completedStages,
    enginePhase: enginePhase || null,
    tps: shownTps,
    stalledSec: stalled ? silentSec : 0,
    hasContent,
    hasReasoning,
  });
  const tokenText = typeof count === 'number' && Number.isFinite(count) && count > 0 ? tr('{0} tokens', [Math.round(count).toLocaleString()]) : '';

  return (
    <div className="live-status" data-phase={effectivePhase} data-stalled={stalled ? 'true' : undefined} aria-live="off">
      {tr(prefill && (prefill.kind === 'reading' || prefill.kind === 'queued') ? <div className="live-prefill" data-kind={prefill.kind} role="status">
        {prefill.kind === 'reading' ? <>
          <span className="live-prefill__label">{tr('Reading prompt')}{prefill.pct !== null ? ` ${prefill.pct}%` : ''}</span>
          <span className="live-prefill__bar" role="progressbar" aria-label={tr('Reading prompt')} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.max(0, Math.min(100, Math.round(prefill.pct ?? 0)))}><i aria-hidden="true" style={{ transform: `scaleX(${Math.max(0, Math.min(100, prefill.pct ?? 0)) / 100})` }}/></span>
          {prefill.done !== null && prefill.total !== null ? <span className="live-prefill__count">{Math.round(prefill.done).toLocaleString()} / {Math.round(prefill.total).toLocaleString()}</span> : null}
          {prefill.tokPerSec !== null ? <span className="live-prefill__speed">{Math.round(prefill.tokPerSec).toLocaleString()} tok/s</span> : null}
          {prefill.reused !== null && prefill.reused > 0 ? <span className="live-prefill__reused">{Math.round(prefill.reused).toLocaleString()} {tr('cached')}</span> : null}
        </> : <span className="live-prefill__label">{tr('Queued')}{prefill.waitingCount > 1 ? ` (${prefill.waitingCount})` : ''}</span>}
      </div> : null)}
      <span className="live-status__pulse" aria-hidden="true"><i/><i/></span>
      <span className="live-status__verb" role="status" aria-live="polite" key={playful ? rotation : frame.code + String(frame.args?.target ?? '') + (stalled ? ':stalled' : '')} title={label}>{label}</span>
      {shownTps && (frame.phase === 'thinking' || frame.phase === 'preparing' || frame.phase === 'answering' || enginePhase === 'prompt' || enginePhase === 'generating')
        ? <span className="live-status__speed">{shownTps.toFixed(1)} tok/s</span>
        : null}
      <span className="live-status__time">{formatTurnElapsed(startedAt, now)}</span>
      <span className="live-status__tokens">{tokenText}</span>
    </div>
  );
}
