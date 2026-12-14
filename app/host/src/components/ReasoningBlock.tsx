import { useEffect, useMemo, useRef, useState } from 'react';
import { tr } from '../lib/i18n';
import type { ChatMessage } from '../lib/types';
import { atBottom, lastReasoningLine, thoughtDuration } from '../lib/reasoning';
import { formatStepDuration, hasMeaningfulWorkSteps, type WorkLogStep } from '../lib/work-log';
import { Icon } from './ui';
import { Rx7800XtThinkingPanel } from './rx7800xt/Rx7800XtThinkingPanel';
import { extendActiveSessionThinkingBudget, useStore } from '../lib/store';
import { DESKTOP_MIX_UI_PREFS_STORAGE_KEY, loadDesktopMixUiPrefs } from '../lib/mixServeDesktopBridge.mjs';

const PARA_SPLIT_RE = /\r?\n\s*\r?\n/;
const READ_MSG_RE = /^(?:read|reading) your message$/i;
const EMPTY_PARAGRAPHS: string[] = [];
const EMPTY_STEPS: WorkLogStep[] = [];

// Collapsed history rows need neither a store subscription nor a pair of
// window listeners. Only the expanded reasoning detail uses this budget.
function ReasoningDetails({ message, thinking, elapsedMs, onOpenChange }: {
  message: ChatMessage;
  thinking: boolean;
  elapsedMs: number;
  onOpenChange: (next: boolean) => void;
}) {
  const sessionThinkBudget = useStore(
    s => s.sessions.find(sess => sess.id === s.activeSession)?.preferences?.thinkingBudget
  );
  const useFallback = sessionThinkBudget == null;
  const [prefsThinkBudget, setPrefsThinkBudget] = useState<number | undefined>(
    () => useFallback ? loadDesktopMixUiPrefs().thinkBudget : undefined
  );
  useEffect(() => {
    if (!useFallback || typeof window === 'undefined') return undefined;
    const syncPrefs = () => setPrefsThinkBudget(loadDesktopMixUiPrefs().thinkBudget);
    const onStorage = (event: StorageEvent) => {
      if (event.key === null || event.key === DESKTOP_MIX_UI_PREFS_STORAGE_KEY) syncPrefs();
    };
    const onMixConfig = (ev: Event) => {
      const detail = (ev as CustomEvent<{ thinkBudget?: number } | undefined>).detail;
      if (typeof detail?.thinkBudget === 'number' && Number.isFinite(detail.thinkBudget)) {
        setPrefsThinkBudget(detail.thinkBudget);
      } else {
        syncPrefs();
      }
    };
    window.addEventListener('storage', onStorage);
    window.addEventListener('strata:rx7800xt-mix-config', onMixConfig);
    return () => {
      window.removeEventListener('storage', onStorage);
      window.removeEventListener('strata:rx7800xt-mix-config', onMixConfig);
    };
  }, [useFallback]);
  const text = message.reasoning ?? '';
  const tokens = Math.ceil(text.length / 4);
  const budget = sessionThinkBudget ?? prefsThinkBudget ?? 0;
  return <Rx7800XtThinkingPanel
    thinkingText={text}
    thinkingTokens={tokens}
    estimated
    elapsedMs={elapsedMs}
    prefillTokS={message.promptTps ?? null}
    decodeTokS={message.tps ?? null}
    truncated={!thinking && budget > 0 && tokens >= budget}
    currentThinkBudget={budget}
    onOpenChange={onOpenChange}
    onExtendThinking={extendActiveSessionThinkingBudget}
  />;
}

/**
 * Unified quiet reasoning & progress trace above the assistant's answer (Antigravity style):
 * one calm borderless inline row ("Thinking… · 4s ›" while live, "Thought for 9s ›" or "Thought for 24s › · 3 steps" when finished).
 */
export function ReasoningBlock({
  message,
  workSteps,
  totalDurationMs,
}: {
  message: ChatMessage;
  workSteps?: WorkLogStep[];
  totalDurationMs?: number;
}) {
  const text = message.reasoning ?? '';
  const body = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const [stick, setStick] = useState(true);
  const thinking = !!message.streaming && message.reasoningMs === undefined && !message.content;
  const startMs = message.reasoningStartedAt ?? (message.at ? Date.parse(message.at) : NaN);
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!thinking || !Number.isFinite(startMs)) return undefined;
    const tick = () => {
      if (typeof document === 'undefined' || !document.hidden) setNow(Date.now());
    };
    tick();
    const timer = setInterval(tick, 1000);
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', tick);
    return () => {
      clearInterval(timer);
      if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', tick);
    };
  }, [thinking, startMs]);
  useEffect(() => {
    if (!open || !stick || !body.current) return undefined;
    if (typeof requestAnimationFrame !== 'function') {
      body.current.scrollTop = body.current.scrollHeight;
      return undefined;
    }
    const rafId = requestAnimationFrame(() => {
      if (body.current) body.current.scrollTop = body.current.scrollHeight;
    });
    return () => cancelAnimationFrame(rafId);
  }, [text, open, stick]);
  useEffect(() => {
    if (!open) return undefined;
    setStick(true);
    const rafId = requestAnimationFrame(() => {
      if (body.current) body.current.scrollTop = body.current.scrollHeight;
    });
    return () => cancelAnimationFrame(rafId);
  }, [open]);

  const liveTook = thinking && Number.isFinite(startMs) ? thoughtDuration(Math.max(0, now - startMs)) : null;
  const fallbackMs = message.reasoningMs ?? (typeof totalDurationMs === 'number' && Number.isFinite(totalDurationMs) && totalDurationMs >= 1000 ? totalDurationMs : undefined);
  const elapsedMs = thinking && Number.isFinite(startMs) ? Math.max(0, now - startMs) : (fallbackMs ?? 0);
  const took = thoughtDuration(fallbackMs);
  const label = thinking ? lastReasoningLine(text) || tr('Thinking…') : took ? tr('Thought for {0}', [took]) : tr('Reasoning');
  const paragraphs = useMemo(
    () => (open && !panelOpen && text ? text.split(PARA_SPLIT_RE).map(p => p.trim()).filter(Boolean) : EMPTY_PARAGRAPHS),
    [open, panelOpen, text],
  );
  const actionSteps = useMemo(
    () => (hasMeaningfulWorkSteps(workSteps)
      ? (workSteps ?? []).filter(s => s.kind !== 'start' && s.kind !== 'done' && s.kind !== 'think' && !READ_MSG_RE.test(s.title.trim()))
      : EMPTY_STEPS),
    [workSteps],
  );

  return <details className="rz" open={open} data-live={thinking || undefined} data-streaming={message.streaming || undefined} onToggle={e => {
    const nextOpen = e.currentTarget.open;
    setOpen(nextOpen);
    if (!nextOpen) setPanelOpen(false);
  }}>
    <summary>
      <span className="rz__icon" aria-hidden="true"><Icon name="thinking" size={13}/></span>
      <span className="rz__label">{label}</span>
      {liveTook ? <span className="rz__time">{liveTook}</span> : null}
      <Icon name="chevron" size={12} className="rz__chev"/>
      {!thinking && actionSteps.length > 0 ? (
        <span className="rz__steps">{tr(actionSteps.length === 1 ? '1 step' : '{0} steps', [actionSteps.length])}</span>
      ) : null}
    </summary>
    <div className="rz__panel">
      {open && actionSteps.length > 0 ? (
        <ol className="rz__steplist">
          {actionSteps.map(step => (
            <li key={step.key} className="rz__stepitem">
              <Icon name={step.icon} size={12}/>
              <span>{tr(step.title)}</span>
              {step.badge ? <code className="rz__stepbadge">{tr(step.badge)}</code> : null}
              {step.durationMs ? <span className="rz__stepdur">{formatStepDuration(step.durationMs)}</span> : null}
            </li>
          ))}
        </ol>
      ) : null}
      {open ? (
        <div className="rz__body" ref={body} tabIndex={0} aria-label={tr('Model reasoning')} onScroll={e => setStick(atBottom(e.currentTarget))}>
          <ReasoningDetails message={message} thinking={thinking} elapsedMs={elapsedMs} onOpenChange={setPanelOpen}/>
          {!panelOpen ? (paragraphs.length > 1 ? paragraphs.map((para, idx) => <p className="rz__para" key={idx}>{para}</p>) : text) : null}
        </div>
      ) : null}
      {open && thinking && !stick ? <button type="button" className="rz__jump" onClick={() => { setStick(true); }}><Icon name="chevron" size={11}/>{tr('Jump to latest')}</button> : null}
    </div>
  </details>;
}
