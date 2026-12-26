import { tr } from '../lib/i18n';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Icon, type IconName } from './ui';
import { contextTokens } from '../lib/experience';
import { ContextRing } from './ContextRing';
import { Popover } from './Popover';
import { chatMetrics, compactTokens, elapsed } from '../lib/chat-metrics';
import { useStore } from '../lib/store';
import { Num } from './Num';
import { refreshNative, useNative } from '../lib/native';
import type { Hardware, MonitorState, Session } from '../lib/types';
import { api } from '../lib/client';
import { roomBeforeSummary, type CompactionModel } from '../lib/compaction-room';
function Chip({ icon, visual, label, live, title, children }: {
    icon?: IconName;
    /** The same words with the number as a moving element (the plain `label` stays for assistive technology). */
    live?: ReactNode;
    visual?: ReactNode;
    label: string;
    title: string;
    children: ReactNode;
}) {
    const [open, setOpen] = useState(false);
    const ref = useRef<HTMLButtonElement>(null);
    return <><button ref={ref} className="telemetry__chip" aria-label={tr("{0} \u2014 show details", [title])} aria-description={tr(label)} aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(v => !v)}>{tr(visual ?? (icon ? <Icon name={icon} size={14}/> : null))}{live ?? tr(label)}</button>{tr(open ? <Popover anchor={ref.current} title={tr(title)} onClose={() => setOpen(false)} above>{tr(children)}</Popover> : null)}</>;
}
function Row({ label, value }: {
    label: string;
    value: ReactNode;
}) { return <div className="telepop__row"><span className="telepop__label">{tr(label)}</span><span className="telepop__value num">{tr(value)}</span></div>; }

const fin = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const finNonNeg = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null);
const finPos = (v: unknown): number | null => { const n = Number(v); return Number.isFinite(n) && n > 0 ? n : null; };
const toGb = (b: unknown) => (typeof b === 'number' && Number.isFinite(b) && b >= 0 ? b / 1024 ** 3 : null);

function resolveSystemTelemetry(
    hw: MonitorState['hardware'] | undefined,
    nhw: Record<string, unknown> | undefined,
    hardware: Hardware | null | undefined,
) {
    const gpus = Array.isArray(hw?.gpus) ? hw.gpus : [];
    const gpuUtils = gpus.map(g => finNonNeg(g?.utilizationPct)).filter((v): v is number => v !== null);
    const gpuMemUsed = gpus.map(g => finNonNeg(g?.memoryUsedGb)).filter((v): v is number => v !== null);
    const gpuMemTotal = gpus.map(g => finPos(g?.memoryTotalGb)).filter((v): v is number => v !== null);
    const gpuTemps = gpus.map(g => fin(g?.temperatureC)).filter((v): v is number => v !== null);
    const hwGpusVram = (Array.isArray(hardware?.gpus) ? hardware.gpus : [])
        .map(g => finPos(g?.vramGb))
        .filter((v): v is number => v !== null);

    const cpuLoad = finNonNeg(nhw?.cpu_pct) ?? finNonNeg(nhw?.cpu) ?? finNonNeg(hw?.cpuLoad);
    const gpuLoad = finNonNeg(nhw?.gpu_util) ?? finNonNeg(hw?.gpuLoad) ?? (gpuUtils.length > 0 ? gpuUtils.reduce((a, b) => a + b, 0) / gpuUtils.length : null);
    const vramUsedGb = toGb(nhw?.gpu_mem_used) ?? finNonNeg(hw?.vramUsedGb) ?? (gpuMemUsed.length > 0 ? gpuMemUsed.reduce((a, b) => a + b, 0) : null);
    const vramTotalGb =
        finPos(toGb(nhw?.gpu_mem_total)) ??
        finPos(hw?.vramTotalGb) ??
        (gpuMemTotal.length > 0 ? gpuMemTotal.reduce((a, b) => a + b, 0) : null) ??
        finPos(hardware?.accelerator?.combinedVramGb) ??
        finPos(hardware?.accelerator?.usableVramGb) ??
        (hwGpusVram.length > 0 ? hwGpusVram.reduce((a, b) => a + b, 0) : 0);
    const ramUsedGb = toGb(nhw?.ram_used) ?? finNonNeg(hw?.ramUsedGb) ?? finNonNeg(hardware?.memory?.usedGb);
    const ramTotalGb = finPos(toGb(nhw?.ram_total)) ?? finPos(hw?.ramTotalGb) ?? finPos(hardware?.memory?.totalGb) ?? 0;
    const gpuTempC = fin(nhw?.gpu_temp) ?? fin(hw?.gpuTempC) ?? (gpuTemps.length > 0 ? Math.max(...gpuTemps) : null);
    return { cpuLoad, gpuLoad, vramUsedGb, vramTotalGb, ramUsedGb, ramTotalGb, gpuTempC };
}
export function ChatTelemetry({ session }: {
    session: Session | null;
}) {
    const monitor = useStore(s => s.monitor);
    const hardware = useStore(s => s.hardware);
    const engine = useStore(s => s.engine);
    // The context shown is the one the loaded model runs with (the engine's own --max-context), not a catalog or settings default.
    const native = useNative();
    const running = native?.instances.find(i => i.id === native.defaultId && i.status === 'ready') ?? native?.instances.find(i => i.status === 'ready');
    const runningContext = running ? finPos(running.metrics?.engine?.max_context) ?? finPos(running.context) ?? undefined : undefined;
    // While a reply is being written the durations keep counting once a second; the readings come from the Monitor's own stream.
    const [now, setNow] = useState(() => Date.now());
    const working = !!session?.messages.some(x => x.streaming);
    useEffect(() => {
        if (!working) return;
        const tick = () => { if (typeof document === 'undefined' || !document.hidden) setNow(Date.now()); };
        tick();
        const t = setInterval(tick, 1000);
        if (typeof document !== 'undefined') document.addEventListener('visibilitychange', tick);
        return () => { clearInterval(t); if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', tick); };
    }, [working]);
    const m = chatMetrics(session, monitor, runningContext ?? (engine ? contextTokens(engine.beginner.contextLength) : undefined), now);
    // #5091: where the assistant starts summarising older messages by itself, from the host (the figure the agent decides on), shown beside the room left.
    const [compaction, setCompaction] = useState<CompactionModel | null>(null);
    useEffect(() => {
        let alive = true;
        const ac = new AbortController();
        api.get<{ model?: CompactionModel | null }>('/api/agent/compaction', ac.signal)
            .then(v => { if (alive && !ac.signal.aborted) setCompaction(v?.model ?? null); })
            .catch(() => { if (alive && !ac.signal.aborted) setCompaction(null); });
        return () => { alive = false; ac.abort(); };
    }, [m.max]);
    // The host's figure is for the local model that answers now; a chat on a cloud or API model is summarised by that route's own rules, so it gets no row.
    const remoteChat = session?.messages.filter(x => x.role === 'assistant').at(-1)?.remoteModel === true;
    const room = roomBeforeSummary(m.used, m.max, remoteChat ? null : compaction);
    const speed = m.speed;
    if (!m.hasReplies)
        return null;
    const int = (n: number) => (Number.isFinite(n) ? String(Math.round(n)) : '—');
    const PLACE = '';
    /** A translated sentence with its number as a moving element: the words around the number keep the language's own order. */
    const around = (template: string, before: string, node: ReactNode) => { const [head, tail = ''] = tr(template, [before, PLACE]).split(PLACE); return <>{head}{node}{tail}</>; };
    const approx = m.estimated ? tr('≈ ') : tr('');
    const dur = (n: number) => elapsed(n);
    const { cpuLoad, gpuLoad, vramUsedGb, vramTotalGb, ramUsedGb, ramTotalGb, gpuTempC } = resolveSystemTelemetry(
        monitor?.hardware,
        running?.metrics?.hardware as Record<string, unknown> | undefined,
        hardware,
    );
    const safeCtxPct = m.pct !== null && Number.isFinite(m.pct) ? Math.min(100, Math.max(0, m.pct)) : null;
    const hasSystemMetrics = cpuLoad !== null || gpuLoad !== null || vramUsedGb !== null || vramTotalGb > 0 || ramUsedGb !== null || ramTotalGb > 0;
    const fmtGb = (used: number | null, total: number) => used !== null && total > 0 ? `${used.toFixed(1)}/${Math.round(total)} GB` : total > 0 ? `${Math.round(total)} GB` : tr('—');
    const cpuChip = cpuLoad !== null ? `${Math.round(cpuLoad)}%` : tr('—');
    const gpuChip = gpuLoad !== null ? `${Math.round(gpuLoad)}%` : tr('—');
    const vramChip = fmtGb(vramUsedGb, vramTotalGb);
    const ramChip = fmtGb(ramUsedGb, ramTotalGb);
    return <div className="telemetry xs muted" aria-label={tr("Chat statistics")}>
    <Chip icon="gauge" label={tr("{0}{1} tok/s{2}", [approx, speed === null || !Number.isFinite(speed) ? tr('—') : Math.round(speed), m.streaming ? tr('') : tr(' · last reply')])} live={around(m.streaming ? "{0}{1} tok/s" : "{0}{1} tok/s · last reply", approx, <Num value={speed} format={int}/>)} title={tr("Session statistics")}>{tr(m.estimated ? <p className="xs muted">{tr("Live estimate from response length and elapsed time. Final usage comes from the engine.")}</p> : null)}<Row label={tr("Thinking time")} value={<Num value={m.thinkMs} format={dur}/>}/><Row label={tr("Writing time")} value={<Num value={m.writeMs} format={dur}/>}/><Row label={tr("Tool time")} value={<Num value={m.toolMs} format={dur}/>}/><Row label={tr("Average time to first token")} value={m.ttft === null ? tr('Not reported') : <Num value={m.ttft} format={dur}/>}/><Row label={tr("Latest response speed")} value={speed === null ? tr('Not reported') : <>{<Num value={speed} format={int}/>}{tr(' tokens/s')}</>}/><Row label={tr("Prompt reading")} value={m.promptSpeed === null ? tr('Not reported') : <>{<Num value={m.promptSpeed} format={int}/>}{tr(' tokens/s')}</>}/><Row label={tr("Turns / tool calls")} value={<><Num value={m.turns} format={int}/> / <Num value={m.steps} format={int}/></>}/></Chip>
    <Chip icon="memory" label={tr("{0}{1} total tokens", [approx, compactTokens(m.total)])} live={around("{0}{1} total tokens", approx, <Num value={m.total} format={compactTokens}/>)} title={tr("Token usage")}><Row label={tr("Total in this chat")} value={<Num value={m.total} format={compactTokens}/>}/><Row label={tr("Input tokens")} value={<Num value={m.input} format={compactTokens}/>}/><Row label={tr("Output tokens")} value={<Num value={m.output} format={compactTokens}/>}/></Chip>
    <Chip visual={<ContextRing percent={safeCtxPct}/>} label={tr(safeCtxPct === null ? '—' : `${Math.round(safeCtxPct)}% of context`)} live={safeCtxPct === null ? undefined : <><Num value={safeCtxPct} format={int}/>{tr('% of context')}</>} title={tr("Context length")}><Row label={tr("Context used")} value={safeCtxPct === null ? tr('Not reported') : <><Num value={safeCtxPct} format={int}/>%</>}/><div className="context-meter" role="meter" aria-label={tr("Context window used")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={safeCtxPct !== null ? Math.round(safeCtxPct) : undefined}><span style={{ width: `${safeCtxPct ?? 0}%` }}/></div><Row label={tr("Current context")} value={<Num value={m.used} format={compactTokens}/>}/><Row label={tr("Context limit")} value={<Num value={m.max} format={compactTokens}/>}/><Row label={tr("Space remaining")} value={m.used !== null && m.max !== null ? <Num value={Math.max(0, m.max - m.used)} format={compactTokens}/> : '—'}/>{tr(room !== null ? <Row label={tr("Room left before older messages are summarized")} value={<Num value={room} format={compactTokens}/>}/> : null)}</Chip>
    {tr(hasSystemMetrics ? <Chip icon="activity" label={tr("CPU {0} · GPU {1} · VRAM {2} · RAM {3}", [cpuChip, gpuChip, vramChip, ramChip])} title={tr("System load")}><Row label={tr("CPU load")} value={cpuLoad === null ? tr('Not reported') : `${Math.round(cpuLoad)}%`}/><Row label={tr("GPU load")} value={gpuLoad === null ? tr('Not reported') : `${Math.round(gpuLoad)}%`}/><Row label={tr("VRAM used")} value={vramUsedGb !== null && vramTotalGb > 0 ? `${vramUsedGb.toFixed(1)} / ${vramTotalGb.toFixed(1)} GB` : vramTotalGb > 0 ? `${vramTotalGb.toFixed(1)} GB` : tr('Not reported')}/><Row label={tr("System RAM")} value={ramUsedGb !== null && ramTotalGb > 0 ? `${ramUsedGb.toFixed(1)} / ${ramTotalGb.toFixed(1)} GB` : ramTotalGb > 0 ? `${ramTotalGb.toFixed(1)} GB` : tr('Not reported')}/>{tr(gpuTempC !== null ? <Row label={tr("GPU temperature")} value={`${Math.round(gpuTempC)}°C`}/> : null)}</Chip> : null)}
  </div>;
}

export function HeaderContextMeter({ session }: { session: Session | null }) {
    const [open, setOpen] = useState(false);
    const ref = useRef<HTMLButtonElement>(null);
    const monitor = useStore(s => s.monitor);
    const hardware = useStore(s => s.hardware);
    const engine = useStore(s => s.engine);
    const native = useNative();
    const running = native?.instances.find(i => i.id === native.defaultId && i.status === 'ready') ?? native?.instances.find(i => i.status === 'ready');
    const runningContext = running ? finPos(running.metrics?.engine?.max_context) ?? finPos(running.context) ?? undefined : undefined;
    const [now, setNow] = useState(() => Date.now());
    const working = !!session?.messages.some(x => x.streaming);
    useEffect(() => {
        if (!working) return;
        const tick = () => { if (typeof document === 'undefined' || !document.hidden) setNow(Date.now()); };
        tick();
        const t = setInterval(tick, 1000);
        if (typeof document !== 'undefined') document.addEventListener('visibilitychange', tick);
        return () => { clearInterval(t); if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', tick); };
    }, [working]);
    useEffect(() => {
        if (!open) return;
        let alive = true;
        let inFlight = false;
        const poll = () => {
            if (!alive || inFlight || (typeof document !== 'undefined' && document.visibilityState === 'hidden')) return;
            inFlight = true;
            void Promise.resolve(refreshNative()).catch(() => {}).finally(() => { inFlight = false; });
        };
        poll();
        if (!working) return () => { alive = false; };
        const t = setInterval(poll, 700);
        return () => { alive = false; clearInterval(t); };
    }, [open, working]);
    const m = chatMetrics(session, monitor, runningContext ?? (engine ? contextTokens(engine.beginner.contextLength) : undefined), now);
    if (m.max === null && !m.hasReplies)
        return null;
    const int = (n: number) => (Number.isFinite(n) ? String(Math.round(n)) : '—');
    const fmtTps = (n: number) => (!Number.isFinite(n) ? '—' : n >= 100 ? String(Math.round(n)) : n.toFixed(1));
    const dur = (n: number) => elapsed(n);
    const fmtCompact = (n: number | null) => n === null || !Number.isFinite(n) ? '0' : compactTokens(n);
    const rawUsed = m.used ?? m.total ?? 0;
    const usedVal = Number.isFinite(rawUsed) && rawUsed > 0 ? rawUsed : 0;
    const maxVal = finPos(m.max);
    const pct = maxVal ? Math.min(100, Math.max(0, (100 * usedVal) / maxVal)) : 0;
    const tone = pct >= 90 ? 'danger' : pct >= 75 ? 'warn' : 'good';
    const readout = maxVal ? `${fmtCompact(usedVal)} / ${fmtCompact(maxVal)}` : fmtCompact(usedVal);

    const rawLive = running?.metrics?.live;
    const lastReq = running?.metrics?.requests?.[0];
    const isReadingLive = working && (rawLive?.state === 'reading' || monitor?.phase === 'reading');
    const isGeneratingLive = working && (rawLive?.state === 'generating' || monitor?.phase === 'generating' || monitor?.phase === 'thinking');
    const promptMs = finPos(lastReq?.prompt_ms);
    const promptTok = finNonNeg(Number(lastReq?.prompt_tokens ?? 0)) ?? 0;
    const reusedTok = finNonNeg(Number(lastReq?.reused ?? 0)) ?? 0;
    const lastReqPpts = lastReq && promptMs
        ? (Math.max(0, promptTok - reusedTok) || promptTok) / (promptMs / 1000)
        : null;
    const liveDecodeTps: number | null =
        isGeneratingLive && finPos(rawLive?.tok_s)
            ? finPos(rawLive?.tok_s)
            : working && finPos(m.speed)
                ? m.speed
                : m.hasReplies && finPos(m.speed)
                    ? m.speed
                    : finPos(lastReq?.decode_tok_s);
    const livePromptTps: number | null =
        isReadingLive && finPos(rawLive?.prefill_tok_s_mean)
            ? finPos(rawLive?.prefill_tok_s_mean)
            : working && finPos(monitor?.promptTps)
                ? monitor!.promptTps
                : finPos(m.promptSpeed)
                    ? m.promptSpeed
                    : finPos(lastReqPpts);
    const showSpeeds = working || liveDecodeTps !== null || livePromptTps !== null;

    const { cpuLoad, gpuLoad, vramUsedGb, vramTotalGb, ramUsedGb, ramTotalGb, gpuTempC } = resolveSystemTelemetry(
        monitor?.hardware,
        running?.metrics?.hardware as Record<string, unknown> | undefined,
        hardware,
    );
    const vramPct = vramUsedGb !== null && vramTotalGb > 0 ? Math.min(100, Math.max(0, (100 * vramUsedGb) / vramTotalGb)) : null;
    const ramPct = ramUsedGb !== null && ramTotalGb > 0 ? Math.min(100, Math.max(0, (100 * ramUsedGb) / ramTotalGb)) : null;
    return <>
      <button
        ref={ref}
        type="button"
        className="header-context-meter"
        data-tone={tone}
        data-live={working || undefined}
        aria-label={tr("{0} \u2014 show details", [tr("Context length")])}
        aria-haspopup="dialog"
        aria-expanded={open}
        title={tr("Context length")}
        onClick={() => setOpen(v => !v)}
      >
        {showSpeeds ? (
          <span className="header-speed-group">
            {liveDecodeTps !== null ? (
              <span className="header-speed-item" data-active={isGeneratingLive || undefined}>
                <Num value={liveDecodeTps} format={fmtTps}/>{' tok/s'}
              </span>
            ) : null}
            {liveDecodeTps !== null && livePromptTps !== null ? <span className="header-speed-sep" aria-hidden="true">·</span> : null}
            {livePromptTps !== null ? (
              <span className="header-speed-item" data-active={isReadingLive || undefined}>
                <Num value={livePromptTps} format={int}/>{' ppts'}
              </span>
            ) : null}
            <span className="header-speed-divider" aria-hidden="true"/>
          </span>
        ) : null}
        <span className="header-context-meter__nums">{readout}</span>
        {m.max ? (
          <span className="header-context-meter__track" aria-hidden="true">
            <i style={{ width: `${usedVal > 0 ? Math.max(14, pct) : 14}%` }} data-empty={usedVal === 0 || undefined}/>
          </span>
        ) : null}
      </button>
      {tr(open ? (
        <Popover anchor={ref.current} title={tr("Context length")} width={312} onClose={() => setOpen(false)}>
          <div className="ctx-pop-hero">
            <div className="ctx-pop-hero__head">
              <span className="ctx-pop-hero__usage">
                <strong><Num value={usedVal} format={compactTokens}/></strong>
                {m.max !== null ? <span className="ctx-pop-hero__max">{' / '}<Num value={m.max} format={compactTokens}/></span> : null}
              </span>
              <span className="ctx-pop-hero__pct">
                {(() => { const safeMPct = finNonNeg(m.pct); return safeMPct === null ? (maxVal ? `${Math.round(pct)}%` : tr('Not reported')) : <><Num value={Math.min(100, safeMPct)} format={int}/>%</>; })()}
              </span>
            </div>
            <div className="context-meter" data-tone={tone} role="meter" aria-label={tr("Context window used")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(pct)}>
              <span style={{ width: `${usedVal > 0 ? Math.max(2, pct) : 0}%` }}/>
            </div>
          </div>
          {tr(m.hasReplies ? (
            <div className="ctx-pop-tiles">
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("Thinking time")}</span>
                <strong className="ctx-pop-tile__val"><Num value={m.thinkMs} format={dur}/></strong>
              </div>
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("Writing time")}</span>
                <strong className="ctx-pop-tile__val"><Num value={m.writeMs} format={dur}/></strong>
              </div>
            </div>
          ) : null)}
          <div className="telepop__group ctx-pop-system">
            <div className="telepop__subhead">{tr("System load")}</div>
            <div className="ctx-pop-tiles">
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("GPU load")}</span>
                <strong className="ctx-pop-tile__val">
                  {gpuLoad === null ? tr('Not reported') : `${Math.round(gpuLoad)}%`}
                  {gpuTempC !== null ? <small className="ctx-pop-tile__sub">{' · '}{Math.round(gpuTempC)}°C</small> : null}
                </strong>
              </div>
              <div className="ctx-pop-tile">
                <span className="ctx-pop-tile__label">{tr("CPU load")}</span>
                <strong className="ctx-pop-tile__val">{cpuLoad === null ? tr('Not reported') : `${Math.round(cpuLoad)}%`}</strong>
              </div>
            </div>
            <div className="ctx-pop-bars">
              <div className="ctx-pop-bar">
                <div className="ctx-pop-bar__head">
                  <span>{tr("VRAM used")}</span>
                  <strong>{vramUsedGb !== null && vramTotalGb > 0 ? `${vramUsedGb.toFixed(1)} / ${vramTotalGb.toFixed(1)} GB` : vramTotalGb > 0 ? `${vramTotalGb.toFixed(1)} GB` : tr('Not reported')}</strong>
                </div>
                {vramPct !== null ? <div className="ctx-pop-bar__track" aria-hidden="true"><i style={{ width: `${Math.max(3, vramPct)}%` }}/></div> : null}
              </div>
              <div className="ctx-pop-bar">
                <div className="ctx-pop-bar__head">
                  <span>{tr("System RAM")}</span>
                  <strong>{ramUsedGb !== null && ramTotalGb > 0 ? `${ramUsedGb.toFixed(1)} / ${ramTotalGb.toFixed(1)} GB` : ramTotalGb > 0 ? `${ramTotalGb.toFixed(1)} GB` : tr('Not reported')}</strong>
                </div>
                {ramPct !== null ? <div className="ctx-pop-bar__track" aria-hidden="true"><i style={{ width: `${Math.max(3, ramPct)}%` }}/></div> : null}
              </div>
            </div>
          </div>
        </Popover>
      ) : null)}
    </>;
}
