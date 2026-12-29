import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { api } from '../lib/client';
import { useNative } from '../lib/native';
import { Btn, Dialog, ErrorNotice } from './ui';
import { NativeProgress } from './NativeModels';
import { jobErrorText } from '../lib/native-job-diagnostics';
import { SettingsEngine } from './SettingsEngine';
import { openFailures } from '../lib/diagnostic-jobs';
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
