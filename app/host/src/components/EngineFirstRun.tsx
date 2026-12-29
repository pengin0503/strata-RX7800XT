import { tr } from '../lib/i18n';
import { useCallback, useEffect, useRef, useState } from 'react';
import { Brand } from './Brand';
import { Bar, Btn, Icon } from './ui';
import { api } from '../lib/client';
import { useDownloadEta } from '../lib/download-eta';
import type { NativeJob } from '../lib/native';
import { megabytes } from '../lib/format';
import { FirstRunLanguage } from './FirstRunLanguage';
import { firstRunCard } from '../lib/first-run-card';
import { connectOnly } from '../lib/connect-only';
import { completeSetupStep, openSetup, setSettingsSection } from '../lib/store';
import { navigate } from '../lib/router';
import { guiFailureText } from '../lib/plain-errors';

/** What the host says about this PC's engine (GET /api/engine/first-run). */
export interface FirstRunInfo {
    status: 'offer' | 'none' | 'offline' | 'error' | 'installed' | 'wrong-make' | 'unavailable';
    gpus: { name: string; vramGb: number | null }[];
    driver?: string | null;
    offer?: { version: string; bytes: number; variant: string; backend: string | null };
    /** A newer Strata Control in the same feed: the Download takes it too (the Arc fix of 0.2.13.1 came this way). */
    control?: { version: string; bytes: number } | null;
    message?: string | null;
    reasons?: string[];
    details?: string;
    freeBytes?: number;
}

export const mb = megabytes;
/** After the size when the download also brings the newer Strata Control (owner-approved wording, 11-09). */
export const WITH_CONTROL = " (with the Strata setup update)";

/** Shape of `/api/control/status` used to decide whether the first-run engine card should appear. */
export interface ControlStatusEngine {
    engine?: { usable?: boolean; shapes?: { shape?: string; usable?: boolean }[] } | null;
    shapeEngines?: { shape?: string; usable?: boolean }[];
    anyUsableEngine?: boolean;
    engineSetup?: boolean;
}

/**
 * Decide whether the first-run Qwen engine download card should open.
 * Returns `false` when a shape engine (such as `strata-inkling` or `strata-hy4`) is already installed and usable,
 * so users who only installed a shape engine are not prompted to download the 490 MB Qwen engine.
 */
export function engineNeededFromStatus(s: ControlStatusEngine | null | undefined): boolean | null {
    if (!s) return false;
    if (s.engineSetup) return null;
    if (s.anyUsableEngine === true) return false;
    if ((s.shapeEngines ?? []).some(x => x?.usable === true)) return false;
    if ((s.engine?.shapes ?? []).some(x => x?.usable === true)) return false;
    return !!s.engine && s.engine.usable === false;
}

/**
 * Whether this PC still needs its engine. Reads only Control's local answer (no network): the engine is missing and the engine that came
 * with the app is not being unpacked. `null` while that is not known yet.
 */
export function useEngineNeeded(): boolean | null {
    const [needed, setNeeded] = useState<boolean | null>(null);
    useEffect(() => {
        let live = true;
        let controller: AbortController | null = null;
        const ask = () => {
            if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
            controller?.abort();
            const next = new AbortController();
            controller = next;
            void api.get<ControlStatusEngine>('/api/control/status', next.signal).then(s => {
                if (!live || next.signal.aborted) return;
                setNeeded(engineNeededFromStatus(s));
            }, () => { if (live && !next.signal.aborted) setNeeded(false); });
        };
        const onVisible = () => {
            if (typeof document !== 'undefined' && document.visibilityState === 'visible') ask();
        };
        ask();
        const timer = setInterval(ask, 3000);
        if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisible);
        return () => {
            live = false;
            controller?.abort();
            clearInterval(timer);
            if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisible);
        };
    }, []);
    return needed;
}

function gpuLine(info: FirstRunInfo) {
    // the card with the most memory of its own: a processor's graphics listed first is not the card the engine is for (#6015)
    const first = firstRunCard(info.gpus ?? []);
    if (!first) return '';
    const vram = typeof first.vramGb === 'number' && Number.isFinite(first.vramGb) && first.vramGb > 0 ? `, ${Math.round(first.vramGb)} GB` : '';
    const driver = info.driver ? `, driver ${info.driver}` : '';
    return `${first.name}${vram}${driver}`;
}

/**
 * The first-run card: the engine this PC needs, one button to download it, progress, and the offline way (choose a downloaded file).
 * Nothing is downloaded before a button is pressed.
 */
export function EngineFirstRun({ onDone }: { onDone: () => void }) {
    const [info, setInfo] = useState<FirstRunInfo | null>(null);
    const [job, setJob] = useState<NativeJob | null>(null);
    const [busy, setBusy] = useState(false), [problem, setProblem] = useState('');
    const [finished, setFinished] = useState(false);
    const file = useRef<HTMLInputElement>(null);
    const started = useRef(false);
    const lookAbortRef = useRef<AbortController | null>(null);
    const uploadAbortRef = useRef<AbortController | null>(null);

    const mounted = useRef(true);
    useEffect(() => {
        mounted.current = true;
        return () => {
            mounted.current = false;
            lookAbortRef.current?.abort();
            uploadAbortRef.current?.abort();
        };
    }, []);
    const look = useCallback(() => {
        lookAbortRef.current?.abort();
        const controller = new AbortController();
        lookAbortRef.current = controller;
        setInfo(null);
        setProblem('');
        api.get<FirstRunInfo>('/api/engine/first-run', controller.signal).then(v => {
            if (controller.signal.aborted) return;
            if (mounted.current) setInfo(v);
        }, e => {
            if (controller.signal.aborted) return;
            if (mounted.current) setInfo({ status: 'error', gpus: [], message: e instanceof Error ? e.message : String(e) });
        });
    }, []);
    useEffect(() => { look(); }, [look]);

    // follow the download / install job
    useEffect(() => {
        let alive = true;
        let pollController: AbortController | null = null;
        const poll = () => {
            if (!started.current || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) return;
            pollController?.abort();
            const next = new AbortController();
            pollController = next;
            api.get<{ job: NativeJob | null }>('/api/engine/job', next.signal).then(r => {
                if (!alive) return;
                if (next.signal.aborted) return;
                setJob(r?.job ?? null);
                if (r?.job?.state === 'done') setFinished(true);
                if (r?.job && r.job.state !== 'running') started.current = false;
            }, () => { });
        };
        const onVisible = () => {
            if (typeof document !== 'undefined' && document.visibilityState === 'visible') poll();
        };
        const timer = setInterval(poll, 700);
        if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisible);
        return () => {
            alive = false;
            pollController?.abort();
            clearInterval(timer);
            if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisible);
        };
    }, []);

    async function start() {
        setBusy(true);
        setProblem('');
        try {
            started.current = true;
            const created = await api.post<NativeJob>('/api/native/operations', { kind: 'update-engine', args: { firstRun: true, ...(info?.control ? { withControl: true } : {}) } });
            if (!mounted.current) return;
            setJob(created);
        }
        catch (e) {
            started.current = false;
            if (mounted.current) setProblem(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mounted.current) setBusy(false);
        }
    }
    async function chosen(files: FileList | null) {
        const picked = files?.[0];
        if (!picked) return;
        uploadAbortRef.current?.abort();
        const controller = new AbortController();
        uploadAbortRef.current = controller;
        setBusy(true);
        setProblem('');
        try {
            const response = await fetch('/api/engine/from-file', { method: 'POST', headers: { 'x-file-name': picked.name }, body: picked, signal: controller.signal });
            const body = await response.json().catch(() => ({}));
            if (!mounted.current || controller.signal.aborted) return;
            if (!response.ok) throw new Error(body?.error ?? `The file could not be used (${response.status}).`);
            started.current = true;
            setJob(body as NativeJob);
        }
        catch (e) {
            if (mounted.current && !controller.signal.aborted) setProblem(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mounted.current) setBusy(false);
            if (file.current) file.current.value = '';
        }
    }

    // #5529: no engine here, on purpose: setup ends dismissed and Settings > Models opens with a Custom model API connection started
    async function connectOnlyClick(local = false) {
        setBusy(true);
        setProblem('');
        try {
            if (local) {
                await completeSetupStep(1, { onboarding: { step: 1, manual: true } }, true);
                openSetup(false);
                navigate('models', 'local');
                return;
            }
            await connectOnly({ completeSetupStep, openSetup, setSettingsSection, openSettings: () => navigate('chat', undefined, { settings: '1' }) });
        }
        catch (e) {
            if (mounted.current) setProblem(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mounted.current) setBusy(false);
        }
    }
    const running = job?.state === 'running';
    const failed = !!job && (job.state === 'error' || job.state === 'cancelled');
    const failureFallback = tr("The operation could not finish. Check the engine connection and try again.");
    const jobError = job?.error ?? job?.summary ?? '';
    const jobFailure = guiFailureText(jobError, failureFallback);
    const problemFailure = guiFailureText(problem, failureFallback);
    const jobRawDetails = [job?.details, jobError && jobError !== jobFailure ? jobError : ''].filter(Boolean).join('\n');
    // Announce the download stage, not every MB/percent tick.
    const downloadStage = tr(job?.summary ?? 'Downloading the engine');
    const rawPercent = Number(job?.result?.install?.download?.percent ?? 0);
    const percent = Number.isFinite(rawPercent) ? Math.max(0, Math.min(100, rawPercent)) : 0;
    const rawBytes = info?.offer?.bytes ?? 0;
    const bytes = typeof rawBytes === 'number' && Number.isFinite(rawBytes) && rawBytes > 0 ? rawBytes : 0;
    const totalMb = bytes > 0 ? mb(bytes) : 0;
    const doneMb = bytes > 0 ? Math.min(totalMb, Math.max(0, Math.round(totalMb * percent / 100))) : 0;
    const eta = useDownloadEta(running && bytes > 0 ? { done_gb: bytes * percent / 100 / 1e9, remaining_gb: bytes * (100 - percent) / 100 / 1e9 } : undefined, job?.id);
    const cards = (info?.gpus ?? []).filter(g => typeof g?.vramGb === 'number' && Number.isFinite(g.vramGb) && g.vramGb >= 1).length;
    const hidden = <input ref={file} type="file" accept=".gz,.tgz,.xz,.zip" hidden onChange={e => void chosen(e.target.files)}/>;
    const pick = (label: string) => <button type="button" className="onboard-continue-anyway" disabled={busy || running} onClick={() => file.current?.click()}>{tr(label)}</button>;

    let body;
    if (finished) {
        body = <><div className="onboard-welcome-copy"><h1 tabIndex={-1} data-initial-focus>{tr("The engine is ready.")}</h1><p>{tr("Next: pick a model.")}</p></div>
            <footer className="onboard-footer onboard-footer--welcome"><Btn variant="primary" onClick={onDone}>{tr("Continue")}<Icon name="chevron" size={16}/></Btn></footer></>;
    }
    else if (running) {
        body = <><div className="onboard-welcome-copy"><h1 tabIndex={-1} data-initial-focus>{tr("Downloading the engine")}</h1>
            <p aria-live="off">{bytes > 0 && job?.result?.install?.download ? `${doneMb} of ${totalMb} MB${eta ? ' · ' + eta : ''}` : tr(job?.summary ?? 'Starting…')}</p></div>
            <div className="onboard-error" style={{ maxWidth: 520, margin: '0 auto', width: '100%' }}><Bar value={percent} label="Downloading the engine"/><span className="sr-only" role="status" aria-live="polite" key={downloadStage}>{downloadStage}</span><p className="small muted" style={{ textAlign: 'center' }}>{tr("You can close Strata; it continues where it stopped.")}</p></div></>;
    }
    else if (!info) {
        body = <div className="onboard-welcome-copy"><h1 tabIndex={-1} data-initial-focus>{tr("Welcome to Strata")}</h1><p role="status">{tr("Looking at your graphics card…")}</p></div>;
    }
    else {
        const card = gpuLine(info);
        const found = card ? <p>{tr("Strata found your graphics card:")}<br/><strong>{card}</strong>{cards > 1 ? <><br/><span className="small muted">{tr("{0} cards found. Strata uses the first one for the engine; change it later in Settings.", [cards])}</span></> : null}</p>
            : <p>{tr("Strata did not recognise a supported graphics card.")}</p>;
        let main, actions;
        const withoutEngine = <button type="button" className="onboard-continue-anyway" onClick={onDone}>{tr("Continue without an engine")}</button>;
        if (info.status === 'offer' && info.offer) {
            const rawControlBytes = info.control?.bytes ?? 0;
            const controlBytes = typeof rawControlBytes === 'number' && Number.isFinite(rawControlBytes) && rawControlBytes > 0 ? rawControlBytes : 0;
            const hasFreeBytes = typeof info.freeBytes === 'number' && Number.isFinite(info.freeBytes) && info.freeBytes >= 0;
            main = <>{found}<p>{tr("To run models on it, Strata needs one download:")}<br/><strong>{tr("The engine for this card")}: {mb(bytes + controlBytes)} MB{info.control ? tr(WITH_CONTROL) : null}</strong></p>
                {hasFreeBytes && bytes > 0 && info.freeBytes! < bytes * 2.5 ? <p className="small inline-error">{tr("The engine needs about {0} GB of free space on this drive and only {1} GB is free. Free some space, then continue.", [Math.ceil(bytes * 2.5 / 1e9), (info.freeBytes! / 1e9).toFixed(1)])}</p> : null}
                <p className="small muted">{tr("It comes from Strata’s own update server and is checked before it is used. Your models and chats are never touched by it.")}</p></>;
            actions = <><Btn variant="primary" disabled={busy} onClick={() => void start()}>{tr(failed ? 'Continue' : 'Download the engine')}</Btn>{pick("I already have the file…")}</>;
        }
        else if (info.status === 'offline') {
            main = <>{found}<p>{tr("Strata could not reach github.com. Check your connection and try again, or download the engine file on another PC and choose it here.")}</p></>;
            actions = <><Btn variant="primary" disabled={busy} onClick={look}>{tr("Try again")}</Btn>{pick("Choose a downloaded file…")}{withoutEngine}</>;
        }
        else if (info.status === 'error') {
            // The list could not be read (not "no internet", which has its own card above): a first run is not an update, so no word of updates or Settings; the raw reason stays behind Details.
            main = <>{found}<p>{tr("Strata couldn’t read its download list, so it can’t pick an engine yet. Press Try again, or choose another way below.")}</p>{info.details ? <details className="error-detail"><summary className="small">{tr('Details')}</summary><pre className="small muted">{info.details}</pre></details> : null}</>;
            actions = <><Btn variant="primary" disabled={busy} onClick={look}>{tr("Try again")}</Btn>{pick("Choose a downloaded file…")}{withoutEngine}</>;
        }
        else if (info.status === 'wrong-make') {
            main = <>{found}<p>{info.message ?? tr("The engine installed here is for another make of graphics card.")}</p></>;
            actions = <><Btn variant="primary" disabled={busy} onClick={look}>{tr("Try again")}</Btn>{pick("Choose a downloaded file…")}</>;
        }
        else {
            main = <>{found}<p>{tr("Strata can’t pick an engine for this PC from its update list.")}</p>{info.message ? <p className="small muted">{info.message}</p> : null}{(info.reasons ?? []).length ? <ul className="small muted" style={{ textAlign: 'left', display: 'inline-block' }}>{(info.reasons ?? []).map(r => <li key={r}>{r}</li>)}</ul> : null}</>;
            actions = <><Btn variant="primary" disabled={busy} onClick={look}>{tr("Try again")}</Btn>{pick("Choose a downloaded file…")}<button type="button" className="onboard-continue-anyway" onClick={onDone}>{tr("Continue without an engine")}</button></>;
        }
        body = <><div className="onboard-welcome-copy"><h1 tabIndex={-1} data-initial-focus>{tr("Welcome to Strata")}</h1>{main}</div>
            {failed ? <div className="onboard-error" style={{ maxWidth: 560, margin: '0 auto' }}><p role="alert" className="small inline-error">{jobFailure}</p>
                {jobRawDetails ? <details className="error-detail"><summary className="small">{tr('Details')}</summary><pre className="small muted">{jobRawDetails}</pre></details> : null}
                <p className="small muted">{percent >= 100 ? tr("The file was downloaded. Continue tries the install again.") : tr("The download stopped. Continue picks it up where it stopped.")}</p></div> : null}
            {problem ? <div className="onboard-error" style={{ maxWidth: 560, margin: '0 auto' }}><p role="alert" className="small inline-error">{problemFailure}</p>
                {problem !== problemFailure ? <details className="error-detail"><summary className="small">{tr('Details')}</summary><pre className="small muted">{problem}</pre></details> : null}</div> : null}
            <footer className="onboard-footer onboard-footer--welcome">{actions}<Btn disabled={busy || running} onClick={() => void connectOnlyClick(true)}>この PC のモデルを使う</Btn><button type="button" className="onboard-continue-anyway" disabled={busy || running} onClick={() => void connectOnlyClick()}>{tr("Only connect to Strata on another computer")}</button><small>{tr("Nothing is downloaded. You can add the engine later from the Models page.")}</small></footer></>;
    }
    return <div className="setup guided-onboarding" data-step="engine">{hidden}<header className="onboard-header"><Brand variant="lockup" height={22}/><FirstRunLanguage/></header>{body}</div>;
}
