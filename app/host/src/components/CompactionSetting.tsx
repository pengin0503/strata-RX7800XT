import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { tr } from '../lib/i18n';
import { Select } from './ui';
import { guiFailureText } from '../lib/plain-errors';

const SETTINGS_FAILURE_FALLBACK = 'The operation could not finish. Check the engine connection and try again.';
const settingFailureText = (raw: unknown) => guiFailureText(raw, tr(SETTINGS_FAILURE_FALLBACK));

/**
 * When the assistant summarises the older part of a chat (the compaction point). What the person chooses here is written
 * into the assistant's profile as `thresholdRatio` / `headroomTokens`; the number that really answers is the smaller of the
 * two, so the line under the controls says it for the model that is loaded now.
 */
interface CompactionView {
  choice: { thresholdRatio: number | null; headroomFraction: number | null };
  effective: { thresholdRatio: number; headroomFraction: number };
  defaults: { thresholdRatio: number; headroomFraction: number };
  source: { thresholdRatio: string; headroomFraction: string };
  model: { name: string; context: number; thresholdTokens: number; percent: number } | null;
}

/** The choices offered as whole percents; the default of 80 is named so the person can find their way back. */
const AT = [60, 70, 75, 80, 85, 90, 95] as const;
/** How much of the room the conversation has is kept free before summarising: less room means it starts later. */
const RESERVE = [{ value: '0.25', label: 'Much more' }, { value: '0.125', label: 'Strata’s usual' }, { value: '0.06', label: 'Less' }, { value: '0.02', label: 'Almost none' }] as const;
const grouped = (n: number) => (Number.isFinite(n) ? n.toLocaleString('en-US') : '—');

export function CompactionSetting() {
  const [view, setView] = useState<CompactionView | null>(null);
  const [problem, setProblem] = useState('');
  const [advanced, setAdvanced] = useState(false);
  const aliveRef = useRef(true);
  const saveSeqRef = useRef(0);
  useEffect(() => {
    aliveRef.current = true;
    api.get<CompactionView>('/api/agent/compaction')
      .then(v => { if (aliveRef.current) setView(v); })
      .catch(error => { if (aliveRef.current) setProblem(settingFailureText(error instanceof Error ? error.message : tr("The choice was not saved."))); });
    return () => { aliveRef.current = false; };
  }, []);
  if (!view) return problem ? <span className="xs" role="alert">{problem}</span> : <span className="xs muted">{tr("Loading…")}</span>;
  const save = async (patch: Record<string, number | null>) => {
    const seq = ++saveSeqRef.current;
    try {
      setProblem('');
      const updated = await api.post<CompactionView>('/api/agent/compaction', patch);
      if (aliveRef.current && seq === saveSeqRef.current) setView(updated);
    } catch (error) {
      if (aliveRef.current && seq === saveSeqRef.current) setProblem(settingFailureText(error instanceof Error ? error.message : tr("The choice was not saved.")));
    }
  };
  const atPercent = view.choice.thresholdRatio !== null && Number.isFinite(view.choice.thresholdRatio) ? Math.round(view.choice.thresholdRatio * 100) : null;
  const reserveFraction = view.choice.headroomFraction !== null && Number.isFinite(view.choice.headroomFraction) ? view.choice.headroomFraction : null;
  const atValue = atPercent === null ? 'auto' : String(atPercent);
  const reserveValue = reserveFraction === null ? 'auto' : String(reserveFraction);
  /** A saved number that is not one of the offered ones (an environment value, an older choice) still has to show. */
  const options = (offered: { value: string; label: string }[], current: number | null, label: (n: number) => string) =>
    current !== null && !offered.some(o => o.value === String(current)) ? [...offered, { value: String(current), label: label(current) }] : offered;
  const atOptions = options(AT.map(p => ({ value: String(p), label: `${p}%` })), atPercent, n => `${n}%`);
  const reserveOptions = options(RESERVE.map(r => ({ value: r.value, label: tr(r.label) })), reserveFraction, n => `${Math.round(n * 100)}%`);
  const defaultAtPct = Number.isFinite(view.defaults.thresholdRatio) ? Math.round(view.defaults.thresholdRatio * 100) : 80;
  const defaultReservePct = Number.isFinite(view.defaults.headroomFraction) ? Math.round(view.defaults.headroomFraction * 100) : 13;
  return <span className="stack">
    <span className="row">
      <Select translateLabels={false} ariaLabel={tr("Start summarizing older messages")} value={atValue}
        options={[{ value: 'auto', label: `${tr("Automatic")} (${defaultAtPct}%)` }, ...atOptions]}
        onChange={value => {
          if (value === 'auto') { void save({ thresholdRatio: null }); return; }
          const parsed = Number(value);
          if (Number.isFinite(parsed)) void save({ thresholdRatio: parsed / 100 });
        }}/>
    </span>
    <details className="xs" open={advanced} onToggle={e => setAdvanced(e.currentTarget.open)}>
      <summary>{tr("Advanced: room kept free")}</summary>
      <span className="row" style={{ marginTop: 6 }}>
        <Select translateLabels={false} ariaLabel={tr("Room kept free before summarizing")} value={reserveValue}
          options={[{ value: 'auto', label: `${tr("Automatic")} (${defaultReservePct}%)` }, ...reserveOptions]}
          onChange={value => {
            if (value === 'auto') { void save({ headroomFraction: null }); return; }
            const parsed = Number(value);
            if (Number.isFinite(parsed)) void save({ headroomFraction: parsed });
          }}/>
      </span>
      <span className="xs muted">{tr("Strata keeps some of the window free so a summary and an answer still fit. Less room starts summarizing later.")}</span>
    </details>
    <span className="xs muted">
      {view.model
        ? tr("On {0} ({1} tokens) that starts at about {2} tokens ({3}% of the window).", [view.model.name, grouped(view.model.context), grouped(view.model.thresholdTokens), view.model.percent])
        : tr("Load a model to see the number for your window.")}
    </span>
    {problem ? <span className="xs" role="alert">{problem}</span> : null}
  </span>;
}
