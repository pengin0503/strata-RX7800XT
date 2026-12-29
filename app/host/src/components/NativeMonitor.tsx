import {localeTag} from '../lib/i18n';
import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { useNative } from '../lib/native';
import { plainFailureText } from '../lib/plain-errors';
import { ReferenceSpark } from './charts';
import { Screen } from './layout';
import { IconBtn, Select } from './ui';
import { monitorPng } from '../lib/snapshot';
import { SnapshotDialog } from './SnapshotDialog';
const number = (n: any, d = 1) => {
    if (typeof n !== 'number' || !Number.isFinite(n)) return '—';
    try { return n.toLocaleString(localeTag(), { maximumFractionDigits: d }); }
    catch { return n.toFixed(d); }
};
const formatEpochSeconds = (t: number) => {
    const d = new Date(t * 1000);
    if (!Number.isFinite(d.getTime())) return '—';
    try { return d.toLocaleTimeString(localeTag()); }
    catch { return d.toISOString().slice(11, 19); }
};
const requestTime = (t: unknown) => typeof t === 'number' && Number.isFinite(t) ? formatEpochSeconds(t) : '—';
const toGb = (n: unknown) => typeof n === 'number' && Number.isFinite(n) && n >= 0 ? n / 1024 ** 3 : null;
const finiteNum = (n: unknown) => typeof n === 'number' && Number.isFinite(n) ? n : 0;
const validGpuIndices = (gpus: unknown): number[] => Array.isArray(gpus) ? gpus.filter((g): g is number => typeof g === 'number' && Number.isInteger(g) && g >= 0) : [];
export function NativeMonitor() {
    const native = useNative();
    const mountedRef = useRef(true);
    const savingRef = useRef(false);
    const [selection, setSelection] = useState('all'), [snapshot, setSnapshot] = useState(''), [open, setOpen] = useState(false), [saving, setSaving] = useState(false), [error, setError] = useState('');
    const capture = useRef<HTMLDivElement>(null);
    useEffect(() => {
        mountedRef.current = true;
        return () => { mountedRef.current = false; };
    }, []);
    useEffect(() => () => {
        if (snapshot.startsWith('blob:')) {
            try { URL.revokeObjectURL(snapshot); } catch { /* ignore */ }
        }
    }, [snapshot]);
    const instances = Array.isArray(native?.instances) ? native.instances : [], selected = instances.find(i => i.id === selection) ?? (instances.length === 1 ? instances[0] : null), rows = selected ? [selected] : instances;
    const devices = new Map<number, Record<string, any>>();
    const byRecency = [...instances].sort((a, b) => finiteNum(a.metrics?.time) - finiteNum(b.metrics?.time));
    for (const i of byRecency)
        for (const gpu of Array.isArray(i.metrics?.hardware?.gpus) ? i.metrics!.hardware!.gpus : []) {
            if (!gpu || !Number.isInteger(gpu.index) || gpu.index < 0) continue;
            const prev = devices.get(gpu.index);
            if (!prev) devices.set(gpu.index, gpu);
            else {
                const merged: Record<string, any> = { ...prev };
                for (const [k, v] of Object.entries(gpu)) if (v !== undefined && v !== null) merged[k] = v;
                devices.set(gpu.index, merged);
            }
        }
    for (const i of byRecency) {
        const h = i.metrics?.hardware;
        if (!h || h.gpus?.length)
            continue;
        const instGpus = validGpuIndices(i.gpus);
        const index = instGpus.length === 1 ? instGpus[0] : native?.hardware?.gpus?.length === 1 ? native.hardware.gpus[0].index : null;
        if (index != null && Number.isInteger(index) && index >= 0 && !devices.has(index))
            devices.set(index, { util: h.gpu_util, mem_used: h.gpu_mem_used, temp: h.gpu_temp, power: h.gpu_power, mem_total: h.gpu_mem_total });
    }
    const hardware = [...instances].filter(i => i.metrics?.hardware).sort((a, b) => finiteNum(b.metrics?.time) - finiteNum(a.metrics?.time))[0]?.metrics?.hardware;
    const hostGpus = (Array.isArray(native?.hardware?.gpus) ? native!.hardware!.gpus : []).filter(g => g && Number.isInteger(g.index) && g.index >= 0);
    const gpuRows = hostGpus.map(g => {
        const value = devices.get(g.index);
        const memUsedGb = toGb(value?.mem_used);
        const rawTotalGb = toGb(value?.mem_total);
        const memTotalGb = rawTotalGb != null && rawTotalGb > 0 ? rawTotalGb : (typeof g.vram_gb === 'number' && Number.isFinite(g.vram_gb) && g.vram_gb > 0 ? g.vram_gb : null);
        return { g, value, memUsedGb, memTotalGb };
    });
    const totalVramUsedGb = gpuRows.some(r => r.memUsedGb !== null) ? gpuRows.reduce((sum, r) => sum + (r.memUsedGb ?? 0), 0) : null;
    const totalVramCapGb = gpuRows.some(r => r.memTotalGb !== null) ? gpuRows.reduce((sum, r) => sum + (r.memTotalGb ?? 0), 0) : null;
    const toolServers = rows.flatMap(i => (i.metrics?.mcp?.servers ?? []).map((s: any) => ({ ...s, model: i.label, instanceId: i.id })));
    const requests = rows.flatMap(i => (i.metrics?.requests ?? []).map((r: any) => ({ ...r, model: i.apiModelId }))).sort((a, b) => (Number.isFinite(Number(b.time)) ? Number(b.time) : 0) - (Number.isFinite(Number(a.time)) ? Number(a.time) : 0)).slice(0, 20);
    async function save() {
        if (savingRef.current) return;
        savingRef.current = true;
        setOpen(true);
        setSaving(true);
        setError('');
        try {
            if (capture.current) {
                const png = await monitorPng(capture.current);
                if (mountedRef.current) setSnapshot(png);
                else if (png.startsWith('blob:')) {
                    try { URL.revokeObjectURL(png); } catch { /* ignore */ }
                }
            }
        }
        catch (e) {
            if (mountedRef.current) setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            savingRef.current = false;
            if (mountedRef.current) setSaving(false);
        }
    }
    const detail = selected?.metrics, live = detail?.live, last = detail?.requests?.[0];
    const context = live && live.state !== 'idle' ? finiteNum(live.prompt_tokens) + finiteNum(live.generated) : finiteNum(last?.prompt_tokens) + finiteNum(last?.output_tokens);
    const decodeHistory = Array.isArray(detail?.history?.tok_s) ? detail!.history!.tok_s : [];
    const prefillHistory = Array.isArray(detail?.history?.prefill_tok_s_mean) ? detail!.history!.prefill_tok_s_mean : [];
    const nowMs = Date.now();
    const historyTimestamps = decodeHistory.map((_: unknown, i: number) => nowMs - (decodeHistory.length - i - 1) * 1000);
    return <Screen plainHeader title={tr("Monitor")} width="wide" titleDetail={instances.length > 1 ? <Select ariaLabel={tr("Monitor model")} value={selection} options={[{ value: 'all', label: `All models (${instances.length})` }, ...instances.map(i => ({ value: i.id, label: `${i.label} · ${validGpuIndices(i.gpus).map(g => `GPU ${g + 1}`).join(' + ') || 'Automatic'}` }))]} onChange={setSelection}/> : selected?.label} actions={<IconBtn name="image" title={tr("Save Monitor screenshot")} disabled={saving} onClick={() => void save()}/>}><div className="stack stack--lg" ref={capture}>
  <section className="st-card"><h2 className="h3">{tr(instances.length > 1 ? 'Model performance' : 'Model state')}</h2><div className="st-tablewrap"><table className="st-table native-performance-table"><thead><tr><th>{tr("Model / device")}</th><th>{tr("Generating tok/s")}</th><th>{tr("Reading tok/s")}</th><th>{tr("State")}</th><th>{tr("Active / queued")}</th></tr></thead><tbody>{tr(rows.map(i => { const raw = i.metrics, live = raw?.live, last = raw?.requests?.[0], active = live?.state === 'generating', reading = live?.state === 'reading'; const prefillTokS = reading ? live.prefill_tok_s_mean : (typeof last?.prompt_ms === 'number' && Number.isFinite(last.prompt_ms) && last.prompt_ms > 0 ? Math.max(0, finiteNum(last.prompt_tokens) - finiteNum(last.reused)) / (last.prompt_ms / 1000) : null); return <tr key={i.id}><td><button type="button" className="text-btn strong" onClick={() => setSelection(i.id)}>{tr(i.label)}</button><small>{tr(validGpuIndices(i.gpus).map(g => `GPU ${g + 1}`).join(' + ') || 'Automatic GPU')}</small></td><td className="num">{tr(number(active ? live.tok_s : last?.decode_tok_s))}<small>{tr(active ? 'Now' : last ? 'Last request' : 'No request yet')}</small></td><td className="num">{tr(number(prefillTokS, 0))}<small>{tr(reading ? 'Now' : last ? 'Last request' : 'No request yet')}</small></td><td>{tr(i.status === 'ready' ? i.phase : i.status)}{tr(i.error ? <small className="inline-error" role="alert">{tr(plainFailureText(i.error).message)}</small> : null)}</td><td>{tr(live ? live.running ?? (['reading', 'generating'].includes(live.state) ? 1 : 0) : '—')} / {tr(live?.queued ?? '—')}</td></tr>; }))}</tbody></table></div><p className="xs muted">{tr("Speeds come from each engine instance. Missing readings show \u2014.")}</p></section>
  {tr(selected ? <section className="st-card"><div className="section-toolbar"><h2 className="h3">{tr(selected.label)}</h2><span className="small muted">{tr(selected.apiModelId)}</span></div><div className="native-monitor-detail"><div><h3 className="h4">{tr("Speed history")}</h3><ReferenceSpark label={tr("Generation speed")} data={decodeHistory} timestamps={historyTimestamps} secondary={{ data: prefillHistory, label: 'Prompt reading', tone: 'var(--st-chart-prefill)' }} unit="tok/s" tone="var(--st-chart-decode)"/></div><div><h3 className="h4">{tr("Context")}</h3><strong>{tr(detail ? number(context, 0) : '—')} / {tr(number(detail?.engine?.max_context, 0))}</strong><p className="xs muted">{tr("Tokens in this model\u2019s current or last request.")}</p></div><div><h3 className="h4">{tr("Expert cache")}</h3><strong>{tr(number(detail?.engine?.expert_slots, 0))} / {tr(number(detail?.engine?.experts, 0))}</strong><p className="xs muted">{tr("Experts reported by this engine.")}{tr(typeof detail?.engine?.expert_cache_mib === 'number' && Number.isFinite(detail.engine.expert_cache_mib) ? ` ${number(detail.engine.expert_cache_mib / 1024)} GB cached.` : '')}</p></div></div></section> : null)}
  <section className="st-card"><h2 className="h3">{tr("This computer")}</h2><p className="xs muted">{tr("GPU readings include all work on that device. System RAM is shared by all models.")}</p><div className="native-host-metrics"><div><span>{tr("CPU load")}</span><strong>{tr(number(hardware?.cpu_pct ?? hardware?.cpu, 0))}%</strong></div><div><span>{tr("System RAM")}</span><strong>{tr(number(toGb(hardware?.ram_used)))} / {tr(number(toGb(hardware?.ram_total)))}{tr(" GB")}</strong></div><div><span>{tr("Disk read")}</span><strong>{tr(number(hardware?.disk_read_mb))}{tr(" MB/s")}</strong></div>{gpuRows.length > 1 ? <div><span>{tr("Total VRAM")}</span><strong>{tr(number(totalVramUsedGb))} / {tr(number(totalVramCapGb))}{tr(" GB")}</strong></div> : null}</div><div className="st-tablewrap"><table className="st-table"><thead><tr><th>{tr("GPU")}</th><th>{tr("Load")}</th><th>{tr("Memory")}</th><th>{tr("Temperature")}</th><th>{tr("Power")}</th></tr></thead><tbody>{tr(gpuRows.map(({ g, value, memUsedGb, memTotalGb }) => <tr key={g.index}><td>{tr("GPU ")}{tr(g.index + 1)} · {tr(g.name)}</td><td>{tr(number(value?.util, 0))}%</td><td>{tr(number(memUsedGb))} / {tr(number(memTotalGb))}{tr(" GB")}</td><td>{tr(number(value?.temp, 0))}{tr(" \u00B0C")}</td><td>{tr(number(value?.power, 0))}{tr(" W")}</td></tr>))}</tbody></table></div></section>
  {tr(toolServers.length ? <section className="st-card"><h2 className="h3">{tr("Connected tools")}</h2>{tr(toolServers.map((s: any) => <div key={`${s.instanceId}-${s.name}`} className="native-setting-row"><span><strong>{tr(s.name)}</strong><small>{tr(s.model)} · {tr(s.tools?.length ?? 0)}{tr(" tools")}</small>{tr(s.error ? <small className="inline-error" role="alert">{tr(plainFailureText(s.error).message)}</small> : null)}</span><span className="small muted">{tr(s.state ?? s.status ?? 'Configured')}</span></div>))}</section> : null)}
  <section className="st-card"><h2 className="h3">{tr("Recent requests")}</h2><div className="st-tablewrap"><table className="st-table"><thead><tr><th>{tr("Time")}</th><th>{tr("Model")}</th><th>{tr("Prompt")}</th><th>{tr("Reused")}</th><th>{tr("Output")}</th><th>{tr("tok/s")}</th><th>{tr("Duration")}</th></tr></thead><tbody>{tr(requests.length ? requests.map((r, i) => <tr key={`${r.model}-${r.id ?? i}`}><td>{tr(requestTime(r.time))}</td><td>{tr(r.model)}</td><td>{tr(number(r.prompt_tokens, 0))}</td><td>{tr(number(r.reused, 0))}</td><td>{tr(number(r.output_tokens, 0))}</td><td>{tr(number(r.decode_tok_s))}</td><td>{tr(number(r.duration_s))}{tr(" s")}</td></tr>) : <tr><td colSpan={7}>{tr("No requests yet")}</td></tr>)}</tbody></table></div></section>
 </div><SnapshotDialog open={open} data={snapshot} pending={saving} error={error} onClose={() => setOpen(false)} onRetry={() => void save()}/></Screen>;
}
