import { localeTag, tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { nativeAction, useNative, type NativeJob } from '../lib/native';
import { Btn, Dialog, ErrorNotice, Select } from './ui';
import { NativeProgress } from './NativeModels';
import { jobErrorText } from '../lib/native-job-diagnostics';
import { SettingsEngine } from './SettingsEngine';
import { openFailures } from '../lib/diagnostic-jobs';
function formatLocalDate(iso: string): string {
    const d = new Date(iso);
    try { return d.toLocaleString(localeTag()); }
    catch { return d.toISOString(); }
}
export function NativeBenchmark({ open, onClose }: {
    open: boolean;
    onClose: () => void;
}) {
    const native = useNative();
    const [selected, setSelected] = useState(''), [error, setError] = useState(''), [jobId, setJobId] = useState(''), [report, setReport] = useState<Record<string, any> | null>(null);
    const mounted = useRef(true);
    useEffect(() => {
        mounted.current = true;
        return () => { mounted.current = false; };
    }, []);
    const instances = Array.isArray(native?.instances) ? native.instances : [];
    const jobs = Array.isArray(native?.jobs) ? native.jobs : [];
    const instance = instances.find(i => i.id === selected) ?? instances.find(i => i.id === native?.defaultId) ?? instances[0];
    const job = jobs.find(j => j.id === jobId), active = jobs.some(j => j.state === 'running');
    useEffect(() => {
        if (!open) return;
        let alive = true;
        const controller = new AbortController();
        void api.get<Record<string, any> | null>('/api/native/benchmark', controller.signal).then(r => { if (alive && !controller.signal.aborted) setReport(r); }).catch(() => { });
        return () => { alive = false; controller.abort(); };
    }, [open]);
    useEffect(() => {
        if (job?.state === 'done' && job.result)
            setReport(job.result);
        if (job?.state === 'error')
            setError(job.error ?? job.summary ?? '');
    }, [job?.state, job?.result, job?.error, job?.summary]);
    async function run() {
        setError('');
        try {
            const started = await nativeAction<NativeJob>('operations', { kind: 'benchmark', args: { instanceId: instance?.id } });
            if (mounted.current && started?.id)
                setJobId(started.id);
        }
        catch (e) {
            if (mounted.current)
                setError(e instanceof Error ? e.message : String(e));
        }
    }
    function download() {
        if (!report || typeof document === 'undefined' || !document.body)
            return;
        const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
        const a = document.createElement('a');
        a.href = url;
        a.download = 'strata-benchmark.json';
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    return <Dialog open={open} title={tr("Measure performance")} onClose={onClose} actions={<><Btn onClick={onClose}>{tr("Close")}</Btn>{tr(job?.state === 'running' ? <Btn onClick={() => void nativeAction(`operations/${job.id}/cancel`).catch(e => { if (mounted.current) setError(e instanceof Error ? e.message : String(e)); })}>{tr("Stop benchmark")}</Btn> : null)}{tr(report ? <Btn icon="download" onClick={download}>{tr("Save report")}</Btn> : null)}<Btn variant="primary" disabled={!instance || instance.status !== 'ready' || active} onClick={() => void run()}>{tr(active ? 'Measuring…' : 'Run short benchmark')}</Btn></>}><div className="stack"><p className="small muted">{tr("A fixed prompt with thinking off and up to 200 output tokens. Usually takes 10\u201360 seconds. Results are measured by your engine.")}</p>{tr(instances.length > 1 ? <Select ariaLabel={tr("Benchmark model")} value={instance?.id ?? ''} options={instances.map(i => ({ value: i.id, label: i.label }))} onChange={setSelected}/> : null)}{tr(!instance ? <p>{tr("Load a native model first.")}</p> : null)}{tr(job?.state === 'running' ? <p role="status">{tr(job.summary)}</p> : null)}{tr(report ? <div className="native-benchmark"><div><span>{tr("Generating")}</span><strong>{tr(report.outputTps != null && Number.isFinite(Number(report.outputTps)) ? Number(report.outputTps).toFixed(1) : '—')} <small>{tr("tok/s")}</small></strong></div><div><span>{tr("Reading")}</span><strong>{tr(report.promptTps != null && Number.isFinite(Number(report.promptTps)) ? Number(report.promptTps).toFixed(0) : '—')} <small>{tr("tok/s")}</small></strong></div><p className="xs muted">{tr(report.model)} · {tr(report.at && Number.isFinite(Date.parse(report.at)) ? formatLocalDate(report.at) : '—')} · {tr(report.settings)}</p></div> : null)}{tr(error ? <ErrorNotice message={error}/> : null)}</div></Dialog>;
}
export function NativeOperations() {
    const native = useNative();
    const [error, setError] = useState(''), [saved, setSaved] = useState(''), [saving, setSaving] = useState(false);
    const [logs, setLogs] = useState<{
        at: string;
        instanceId: string;
        line: string;
    }[]>([]), [showLogs, setShowLogs] = useState(false);
    const mounted = useRef(true);
    useEffect(() => {
        mounted.current = true;
        return () => { mounted.current = false; };
    }, []);
    const jobs = Array.isArray(native?.jobs) ? native.jobs : [];
    const active = jobs.find(j => j.state === 'running');
    useEffect(() => {
        if (!showLogs)
            return;
        let alive = true;
        let inFlight = false;
        let controller: AbortController | null = null;
        let lastKey = '';
        const read = () => {
            if (inFlight || (typeof document !== 'undefined' && document.hidden))
                return;
            inFlight = true;
            controller?.abort();
            const current = new AbortController();
            controller = current;
            void api.get<{
                logs: typeof logs;
            }>('/api/native/logs', current.signal).then(value => {
                if (!alive || current.signal.aborted || !Array.isArray(value?.logs)) return;
                const first = value.logs[0];
                const last = value.logs[value.logs.length - 1];
                const key = `${value.logs.length}:${first?.at ?? ''}:${last?.at ?? ''}:${last?.line ?? ''}`;
                if (key !== lastKey) { lastKey = key; setLogs(value.logs); }
            }).catch(() => { }).finally(() => { inFlight = false; });
        };
        const onVisible = () => {
            if (typeof document !== 'undefined' && document.visibilityState === 'visible') read();
        };
        read();
        const timer = setInterval(read, 2000);
        if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisible);
        return () => {
            alive = false;
            controller?.abort();
            clearInterval(timer);
            if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisible);
        };
    }, [showLogs]);
    // The window cannot save a download, so the host writes the file to Downloads and says where.
    async function saveLogs() {
        if (saving)
            return;
        setSaving(true);
        setSaved('');
        setError('');
        try {
            const result = await api.post<{ path: string }>('/api/native/logs/save', {});
            if (mounted.current && typeof result?.path === 'string')
                setSaved(result.path);
        }
        catch (e) {
            if (mounted.current)
                setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mounted.current)
                setSaving(false);
        }
    }
    return <div className="stack stack--lg native-engine-settings">
 <SettingsEngine />
 <section className="st-card"><div className="section-toolbar"><h2 className="h3">{tr("Diagnostics")}</h2><Btn size="sm" onClick={() => setShowLogs(true)}>{tr("View logs")}</Btn></div><p className="small muted">{tr("Downloads, preparation and engine failures include their original messages here.")}</p>{tr(openFailures(jobs).map(j => <ErrorNotice key={j.id} message={jobErrorText(j, jobs)} detail={j.details}/>))}</section>
 <Dialog open={showLogs} wide compact title={tr("Engine logs")} onClose={() => setShowLogs(false)} actions={<><Btn icon="download" disabled={saving} onClick={() => void saveLogs()}>{tr(saving ? 'Working…' : 'Save logs')}</Btn><Btn variant="primary" onClick={() => setShowLogs(false)}>{tr("Close")}</Btn></>}>
  <pre className="native-log" aria-label={tr("Engine log")}>{logs.length ? logs.map(l => `${l.at} · ${l.line}`).join(String.fromCharCode(10)) : tr('No engine messages yet.')}</pre>
  {tr(saved ? <p className="small" role="status">{tr("Saved to {0}", [saved])}</p> : null)}
 </Dialog>
 {tr(active && typeof active.kind === 'string' && !active.kind.startsWith('update-') ? <NativeProgress job={active}/> : null)}{tr(error ? <ErrorNotice message={error}/> : null)}
 </div>;
}
