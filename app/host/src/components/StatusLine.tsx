import { useEffect, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import { activeStatusWords, formatTurnElapsed, isPlayful, useLiveStatus } from '../lib/live-status';
import { useNative } from '../lib/native';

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
  const engineSnap = useNative(n => {
    const inst = n?.instances?.find(i => i.id === n.defaultId && i.status === 'ready')
      ?? n?.instances?.find(i => i.status === 'ready');
    if (!inst) return '';
    const live = inst.metrics?.live as { state?: string; tps?: number; predicted_per_second?: number; prompt_per_second?: number } | undefined;
    const phase = live?.state ?? inst.phase ?? 'idle';
    const rawSpeed = Number(live?.tps ?? live?.predicted_per_second ?? live?.prompt_per_second ?? 0);
    const speed = Number.isFinite(rawSpeed) && rawSpeed > 0 ? rawSpeed : 0;
    return `${phase}|${speed > 0 ? speed.toFixed(1) : ''}`;
  });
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
      <span className="live-status__pulse" aria-hidden="true"><i/><i/></span>
      <span className="live-status__verb" key={playful ? rotation : frame.code + String(frame.args?.target ?? '') + (stalled ? ':stalled' : '')} title={label}>{label}</span>
      {shownTps && (frame.phase === 'thinking' || frame.phase === 'preparing' || frame.phase === 'answering' || enginePhase === 'prompt' || enginePhase === 'generating')
        ? <span className="live-status__speed">{shownTps.toFixed(1)} tok/s</span>
        : null}
      <span className="live-status__time">{formatTurnElapsed(startedAt, now)}</span>
      <span className="live-status__tokens">{tokenText}</span>
    </div>
  );
}
