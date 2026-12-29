import { tr } from '../lib/i18n';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Btn, Dialog, Select } from './ui';
import { TuneRunView, TuneOutcomeCard } from './TuneRunView';
import { failureDetails, readOutcome } from '../lib/tune-outcome';
import { go } from '../lib/store';
import { useImeKeys } from '../lib/ime-keys';
import { nativeAction, useNative, type NativeJob } from '../lib/native';
import { TUNE_BLOCK_TEXT, answerNotice, tunePresetAction, tuneStartBlock, tuneStatus, tuneUndo, type TuneProgress, type TunePreset, type TuneResult, type TuneStatus } from '../lib/native-tune';
import { guiFailureText } from '../lib/plain-errors';

type Phase = 'idle' | 'running' | 'result';

/**
 * Tune model: find the fastest settings for this PC and keep them. The tuner is Strata Control's (the same one the Terminal runs,
 * with the same saved tunings); this dialog only starts it, shows its progress and result in plain words, and lists, switches,
 * renames, deletes and undoes the saved tunings. It reuses the Auto-tune dialog's look.
 */
export function NativeTune({ open, onClose, model, resourceProfile, vision, visionUnavailable = false }: {
    open: boolean;
    onClose: () => void;
    model: string;
    resourceProfile: 'work' | 'performance';
    vision: string;
    /** The engine has no picture reader: the run goes without pictures and the model's own setting is left as it is. */
    visionUnavailable?: boolean;
}) {
    const native = useNative();
    const ime = useImeKeys();
    const mountedRef = useRef(true);
    const busyRef = useRef(false);
    const reloadSeqRef = useRef(0);
    const [status, setStatus] = useState<TuneStatus | null>(null), [error, setError] = useState(''), [busy, setBusy] = useState(false);
    const [mode, setMode] = useState<'quick' | 'thorough'>('quick'), [use, setUse] = useState<'chat' | 'coding'>('chat'), [allowSmall, setAllowSmall] = useState(false);
    const [jobId, setJobId] = useState(''), [renaming, setRenaming] = useState<TunePreset | null>(null), [name, setName] = useState('');
    const running = native?.jobs.find(j => (j.kind === 'autotune' || j.kind === 'recheck') && j.state === 'running');
    const job: NativeJob | undefined = native?.jobs.find(j => j.id === jobId) ?? running;
    const phase: Phase = job?.state === 'running' ? 'running' : job && job.id === jobId ? 'result' : 'idle';
    const other = native?.jobs.find(j => j.state === 'running' && j.kind !== 'autotune' && j.kind !== 'recheck');

    useEffect(() => {
        mountedRef.current = true;
        return () => {
            mountedRef.current = false;
            reloadSeqRef.current += 1;
        };
    }, []);

    const reload = useCallback(async () => {
        const seq = ++reloadSeqRef.current;
        try {
            const next = await tuneStatus(model, resourceProfile, vision);
            if (!mountedRef.current || seq !== reloadSeqRef.current) return;
            setStatus(next);
            setError('');
        } catch (e) {
            if (!mountedRef.current || seq !== reloadSeqRef.current) return;
            setStatus(null);
            setError(e instanceof Error ? e.message : String(e));
        }
    }, [model, resourceProfile, vision]);
    useEffect(() => { if (open && phase !== 'running') void reload(); }, [open, phase, reload, job?.state]);
    useEffect(() => { if (open && running && !jobId) setJobId(running.id); }, [open, running?.id, jobId]);
    useEffect(() => { if (!open) setRenaming(null); }, [open]);

    async function start(kind: 'autotune' | 'recheck') {
        if (busyRef.current) return;
        busyRef.current = true;
        setBusy(true); setError('');
        try {
            const started = await nativeAction<NativeJob>('operations', { kind, args: { model, resourceProfile, vision, ...(visionUnavailable ? { visionUnavailable: true } : {}), mode, use, allowSmallDifferences: allowSmall, presetId: status?.active?.id } });
            if (mountedRef.current) setJobId(started.id);
        } catch (e) { if (mountedRef.current) setError(e instanceof Error ? e.message : String(e)); }
        finally {
            busyRef.current = false;
            if (mountedRef.current) setBusy(false);
        }
    }
    async function act(fn: () => Promise<unknown>) {
        if (busyRef.current) return;
        busyRef.current = true;
        setBusy(true); setError('');
        try { await fn(); if (mountedRef.current) await reload(); }
        catch (e) { if (mountedRef.current) setError(e instanceof Error ? e.message : String(e)); }
        finally {
            busyRef.current = false;
            if (mountedRef.current) setBusy(false);
        }
    }
    function close() { if (phase !== 'running') setJobId(''); setRenaming(null); onClose(); }

    const progress = job?.progress as TuneProgress | undefined;
    const result = job?.state === 'done' ? (job.result as TuneResult | null) : null;
    const ratio = progress && typeof progress.runsPlanned === 'number' && Number.isFinite(progress.runsPlanned) && progress.runsPlanned > 0 && typeof progress.runsDone === 'number' && Number.isFinite(progress.runsDone)
        ? Math.max(0, Math.min(0.96, progress.runsDone / progress.runsPlanned))
        : 0;
    const active = status?.active ?? null;
    const block = tuneStartBlock({ busy, otherRunning: !!other, status, error });
    const tuneFallback = tr("The operation could not finish. Check the engine connection and try again.");
    const tuneError = error ? guiFailureText(error, tuneFallback) : '';
    const tuneErrorBlock = tuneError ? <>{tuneError ? <p className="small inline-error" role="alert">{tuneError}</p> : null}
        {error && error !== tuneError ? <details className="native-settings-diagnostic"><summary className="small">{tr("Details")}</summary><p className="small muted">{error}</p></details> : null}</> : null;
    // The one sentence beside a greyed-out Start tuning, in the footer so it is never below the fold of a scrolling body (the same line serves Tune again and Check again).
    const why = block === 'other' || block === 'loading' || block === 'unreadable' ? <p className="small muted tune-why" role="status">{tr(TUNE_BLOCK_TEXT[block])}</p> : null;

    const notice = (cls?: string, steady?: boolean) => cls ? <p className="small muted">{tr(answerNotice(cls, steady))}</p> : null;
    let body;
    let actions;
    if (phase === 'running') {
        body = <TuneRunView progress={progress} ratio={ratio} saving={false}/>;
        actions = <><Btn onClick={() => { if (job) void act(() => nativeAction(`operations/${job.id}/cancel`)); }} disabled={busy || !job}>{tr("Stop")}</Btn></>;
    } else if (phase === 'result') {
        const outcome = readOutcome(result, job?.state);
        const ok = outcome.tone === 'ok';
        body = <div className="stack"><TuneOutcomeCard outcome={outcome} details={job?.state === 'error' ? (job.details || job.error) : outcome.code === 'failed' || outcome.code === 'busy_pc' ? failureDetails(job?.result as TuneResult | null, native?.hardware) : null}/>{outcome.code === 'faster' ? notice(result?.answers?.class, result?.answers?.default_repeatable) : null}</div>;
        const again = <Btn variant={ok ? undefined : 'primary'} disabled={busy || !!other} onClick={() => void start('autotune')}>{tr(outcome.code === 'faster' || outcome.code === 'already_fastest' || outcome.code === 'still_fast' ? 'Tune again' : 'Try again')}</Btn>;
        actions = <>
            {status?.can_undo && outcome.code === 'faster' ? <Btn disabled={busy} onClick={() => void act(async () => { await tuneUndo(model, resourceProfile, vision); if (mountedRef.current) setJobId(''); })}>{tr("Undo")}</Btn> : null}
            {why}
            <span className="tune-actions-gap"/>
            {ok ? <>{again}<Btn variant="primary" onClick={() => { close(); go('chat'); }}>{tr(outcome.code === 'faster' ? 'Start chatting' : 'Close')}</Btn></> : <><Btn onClick={close}>{tr("Close")}</Btn>{again}</>}
        </>;
    } else {
        const stale = active && status?.state && status.state !== 'fresh';
        const gainPct = typeof active?.gain_pct === 'number' && Number.isFinite(active.gain_pct) && active.gain_pct > 0 ? Math.round(active.gain_pct) : null;
        body = <div className="stack">
            {tuneErrorBlock}
            {block === 'loading' ? <p className="small muted">{tr("Checking for saved tunings\u2026")}</p> : active ? <div><p className="strong">{tr("Saved tuning in use: {0}", [active.name])}</p>
                {gainPct !== null ? <p className="small muted">{tr("+{0}% faster answers", [gainPct])}</p> : null}
                {notice(active.answers?.class, active.answers?.default_repeatable)}
                {stale ? <p className="small">{status?.state === 'hard' ? tr("This PC changed since it was tuned, so these settings are not used until you tune again.") : tr("This PC or the engine changed since it was tuned. A short check takes about 2 minutes.")}</p> : null}</div>
                : status ? <p className="small muted">{tr("No saved tuning for these choices yet.")}</p> : null}
            <p className="small muted">{tr("Strata tries different settings on this PC and keeps the ones that make answers faster. Your model is unloaded while this runs, and the computer will be busy.")}</p>
            <label className="input-field"><span>{tr("How long to spend")}</span><Select value={mode} ariaLabel={tr("How long to spend")} options={[{ value: 'quick', label: 'Quick (about 20 minutes)' }, { value: 'thorough', label: 'Thorough (up to 2 hours)' }]} onChange={v => setMode(v as 'quick' | 'thorough')}/></label>
            <label className="input-field"><span>{tr("What you mostly do")}</span><Select value={use} ariaLabel={tr("What you mostly do")} options={[{ value: 'chat', label: 'Chat' }, { value: 'coding', label: 'Coding with long prompts' }]} onChange={v => setUse(v as 'chat' | 'coding')}/></label>
            <label className="check-label"><input type="checkbox" checked={allowSmall} onChange={e => setAllowSmall(e.target.checked)}/>{tr("Allow settings that change answers very slightly (same quality)")}</label>
            {status && status.presets.length ? <section className="stack"><h2 className="h4">{tr("Saved tunings")}</h2>
                {status.presets.map(p => <div className="row row--between" key={p.id}>
                    <span>{p.name}{p.active ? <small> {'·'} {tr("In use")}</small> : null}</span>
                    <span className="row">{!p.active ? <Btn size="sm" variant="ghost" disabled={busy} onClick={() => void act(() => tunePresetAction(p.id, 'apply'))}>{tr("Use")}</Btn> : null}
                        <Btn size="sm" variant="ghost" disabled={busy} onClick={() => { setRenaming(p); setName(p.name); }}>{tr("Rename")}</Btn>
                        <Btn size="sm" variant="ghost" disabled={busy} onClick={() => void act(() => tunePresetAction(p.id, 'delete'))}>{tr("Delete")}</Btn></span></div>)}
            </section> : null}
            {renaming ? <div className="row"><input className="st-input" aria-label={tr("Name")} value={name} maxLength={80} onChange={e => setName(e.target.value)} {...ime.events} onKeyDown={e => {
                if (ime.owns(e) || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process') {
                    if (e.key === 'Escape' || e.key === 'Process') e.stopPropagation();
                    return;
                }
                if (e.key === 'Enter' && name.trim() && !busy) {
                    e.preventDefault();
                    void act(async () => { await tunePresetAction(renaming.id, 'rename', { name: name.trim() }); if (mountedRef.current) setRenaming(null); });
                } else if (e.key === 'Escape') {
                    e.preventDefault();
                    e.stopPropagation();
                    setRenaming(null);
                }
            }}/><Btn size="sm" variant="primary" disabled={!name.trim() || busy} onClick={() => void act(async () => { await tunePresetAction(renaming.id, 'rename', { name: name.trim() }); if (mountedRef.current) setRenaming(null); })}>{tr("Save")}</Btn><Btn size="sm" onClick={() => setRenaming(null)}>{tr("Cancel")}</Btn></div> : null}
        </div>;
        actions = <>
            {why}
            {status?.can_undo ? <Btn disabled={busy || !!other} onClick={() => void act(async () => { await tuneUndo(model, resourceProfile, vision); })}>{tr("Undo")}</Btn> : null}
            {active && status?.state === 'soft' ? <Btn disabled={busy || !!other} onClick={() => void start('recheck')}>{tr("Check again")}</Btn> : null}
            <Btn variant="primary" icon="gauge" disabled={block !== null} onClick={() => void start('autotune')}>{tr(active ? "Tune again" : "Start tuning")}</Btn></>;
    }
    return <Dialog open={open} wide={phase !== 'idle'} title={phase === 'result' && readOutcome(result, job?.state).code === 'faster' ? tr("Tuned and saved") : tr("Tune this model")} onClose={close} actions={actions}>{body}</Dialog>;
}
