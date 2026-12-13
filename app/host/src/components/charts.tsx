import { tr } from '../lib/i18n';
import { useState } from 'react';
import { referencePaths } from '../lib/monitor-chart';
/** Original Monitor chart geometry, including the separate prefill line and sensor gaps. */
export function ReferenceSpark({ data, maximum, tone = 'var(--st-accent)', secondary, label, unit, timestamps }: {
    data: (number | null | undefined)[];
    maximum?: number;
    tone?: string;
    secondary?: {
        data: (number | null | undefined)[];
        label: string;
        tone: string;
    };
    label: string;
    unit: string;
    timestamps: number[];
}) {
    const [hover, setHover] = useState<number | null>(null);
    const safeData = Array.isArray(data) ? data : [];
    const safeSecondary = secondary && Array.isArray(secondary.data) ? secondary : undefined;
    const activeHover = hover !== null && hover >= 0 && hover < safeData.length ? hover : null;
    const primary = referencePaths(safeData, maximum), other = safeSecondary ? referencePaths(safeSecondary.data) : null;
    const empty = !safeData.some(value => typeof value === 'number' && Number.isFinite(value)) && !safeSecondary?.data.some(value => typeof value === 'number' && Number.isFinite(value));
    const value = (values: (number | null | undefined)[]) => activeHover !== null && typeof values[activeHover] === 'number' && Number.isFinite(values[activeHover]) ? `${Math.round(values[activeHover]! * 10) / 10} ${unit}` : 'Unavailable';
    const lastTs = timestamps?.at(-1);
    const hoverTs = activeHover !== null ? timestamps?.[activeHover] : undefined;
    const ago = typeof lastTs === 'number' && Number.isFinite(lastTs) && typeof hoverTs === 'number' && Number.isFinite(hoverTs) ? Math.max(0, Math.round((lastTs - hoverTs) / 1000)) : 0;
    const hoverX = activeHover !== null && safeData.length > 1 ? (activeHover / (safeData.length - 1)) * 100 : null;
    const line = (paths: ReturnType<typeof referencePaths>['paths'], color: string) => paths.map((path, i) => <g key={i} style={{ color }}><path d={path.area} fill="currentColor" opacity=".12"/><path d={path.line} fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" strokeLinecap="round" vectorEffect="non-scaling-stroke"/></g>);
    return <div className="spark monitor-spark" tabIndex={safeData.length > 1 ? 0 : undefined} role="group" aria-label={tr("{0}, last 60 seconds. Use arrow keys to inspect samples.", [label])} onMouseMove={event => {
            const rect = event.currentTarget.getBoundingClientRect();
            if (Number.isFinite(rect.width) && rect.width > 0 && safeData.length > 0)
                setHover(Math.round(Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * (safeData.length - 1)));
        }} onMouseLeave={() => setHover(null)} onFocus={() => { if (safeData.length > 0) setHover(safeData.length - 1); }} onBlur={() => setHover(null)} onKeyDown={event => {
            if (event.nativeEvent.isComposing || event.nativeEvent.keyCode === 229 || event.keyCode === 229 || event.key === 'Process')
                return;
            if (!safeData.length || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key))
                return;
            event.preventDefault();
            setHover(current => event.key === 'Home' ? 0 : event.key === 'End' ? safeData.length - 1 : Math.max(0, Math.min(safeData.length - 1, (current ?? safeData.length - 1) + (event.key === 'ArrowLeft' ? -1 : 1))));
        }}>
    <svg viewBox="0 0 100 32" preserveAspectRatio="none" role="img" aria-label={tr("{0}, last 60 seconds", [label])}>
 {tr(empty ? <path d="M0,28 L100,28" fill="none" stroke="var(--st-line)" strokeDasharray="3 3" strokeWidth="1" vectorEffect="non-scaling-stroke"/> : null)}
      {tr(line(primary.paths, tone))}{tr(other && safeSecondary ? line(other.paths, safeSecondary.tone) : null)}
      {tr(hoverX !== null && Number.isFinite(hoverX) ? <line x1={hoverX} x2={hoverX} y1="2" y2="32" stroke={tone} strokeWidth="1" opacity=".45" vectorEffect="non-scaling-stroke"/> : null)}
    </svg>
    {tr(activeHover !== null ? <span className="spark__readout num" role="status">{tr(safeSecondary ? 'Decode: ' : '')}{tr(value(safeData))}{tr(safeSecondary ? ` · ${safeSecondary.label}: ${value(safeSecondary.data)}` : '')}<span className="spark__ago"> · {tr(ago ? `${ago}s ago` : 'now')}</span></span> : null)}
  </div>;
}
/**
 * Charts — drawn to the kit's own recipes.
 *
 * `Spark` is the reference sparkline (area at 12% + 1.5px line, 100×28 box).
 * `Gauge` is the reference 270° arc: r=50, stroke 10, dasharray 235.6 / 314.2,
 * rotated 135°, solid accent stroke — no gradients.
 */
export function Spark({ data, height = 28, tone = 'var(--st-accent)', domain, axisLabel, unit, timestamps, reference = false, }: {
    data: number[];
    height?: number;
    tone?: string;
    /**
     * A shared vertical range, in the series' own units.
     *
     * Scaling each sparkline to its own min and max makes a flat 2 tok/s series
     * and a spiky 200 tok/s one draw the identical picture, which is the opposite
     * of what putting them side by side is for. Passing one domain for a group
     * makes their shapes comparable.
     */
    domain?: [
        number,
        number
    ];
    /** Spoken and hover description of the span, e.g. "last 60 seconds". */
    axisLabel?: string;
    /**
     * Names the value on hover, e.g. "tok/s". Without it the readout still
     * appears — a bare figure is more useful than nothing — but a number with no
     * unit on a chart that could be measuring anything is only half an answer.
     */
    unit?: string;
    /** Actual sample times; index spacing is used only for untimed miniatures. */
    timestamps?: number[];
    /** Match the live GitHub interface's 100×32 geometry and line weight. */
    reference?: boolean;
}) {
    const [hover, setHover] = useState<number | null>(null);
    const safeHeight = typeof height === 'number' && Number.isFinite(height) && height > 0 ? height : 28;
    const series = Array.isArray(data) && data.length > 1 ? data.map(v => typeof v === 'number' && Number.isFinite(v) ? v : 0) : [0, 0];
    const validDomain = domain && Number.isFinite(domain[0]) && Number.isFinite(domain[1]);
    const max = validDomain ? domain[1] : Math.max(...series);
    const min = validDomain ? domain[0] : Math.min(...series);
    const rawSpan = max - min;
    const span = Number.isFinite(rawSpan) && rawSpan > 0 ? rawSpan : 1;
    const timed = Array.isArray(timestamps) && timestamps.length === series.length && timestamps.every(t => typeof t === 'number' && Number.isFinite(t)) && timestamps.at(-1)! > timestamps[0];
    const timeSpan = timed ? timestamps!.at(-1)! - timestamps![0] : 0;
    const points = series.map((v, i) => {
        const rawX = timed && Number.isFinite(timeSpan) && timeSpan > 0 ? ((timestamps![i] - timestamps![0]) / timeSpan) * 100 : (i / (series.length - 1)) * 100;
        const x = Number.isFinite(rawX) ? Math.max(0, Math.min(100, rawX)) : 0;
        const rawY = reference ? 30 - ((v - min) / span) * 26 : 25 - ((v - min) / span) * 22;
        const y = Number.isFinite(rawY) ? rawY : (reference ? 30 : 25);
        return [x, y] as const;
    });
    const flat = !Number.isFinite(rawSpan) || rawSpan < 0.05;
    const line = points.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(reference ? 2 : 1)} ${(reference ? p[1] : flat ? 26 : p[1]).toFixed(reference ? 2 : 1)}`).join('');
    const bottom = reference ? 32 : 28;
    const area = `${line}L100 ${bottom}L0 ${bottom}Z`;
    /**
     * Which sample the pointer is nearest.
     *
     * The chart is stretched to its container (`preserveAspectRatio="none"`), so
     * the pointer's fraction of the width maps directly to an index — no need to
     * read the rendered geometry back.
     */
    const onMove = (e: React.MouseEvent<HTMLDivElement>) => {
        const r = e.currentTarget.getBoundingClientRect();
        if (!Number.isFinite(r.width) || r.width <= 0)
            return;
        const frac = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
        setHover(points.reduce((best, point, i) => Math.abs(point[0] / 100 - frac) < Math.abs(points[best][0] / 100 - frac) ? i : best, 0));
    };
    const activeHover = hover !== null && hover >= 0 && hover < points.length ? hover : null;
    const shown = activeHover !== null ? series[activeHover] : null;
    const sparkLastTs = timestamps?.at(-1);
    const sparkHoverTs = activeHover !== null ? timestamps?.[activeHover] : undefined;
    const secondsAgo = activeHover !== null ? (typeof sparkLastTs === 'number' && Number.isFinite(sparkLastTs) && typeof sparkHoverTs === 'number' && Number.isFinite(sparkHoverTs) ? Math.max(0, Math.round((sparkLastTs - sparkHoverTs) / 1000)) : series.length - 1 - activeHover) : 0;
    return (<div className="spark" style={{ height: safeHeight }} onMouseMove={onMove} onMouseLeave={() => setHover(null)} tabIndex={0} role="group" aria-label={tr("{0}. Use arrow keys to inspect samples.", [axisLabel ?? 'Chart'])} onFocus={() => setHover(series.length - 1)} onBlur={() => setHover(null)} onKeyDown={e => {
            if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process')
                return;
            if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key))
                return;
            e.preventDefault();
            setHover(current => e.key === 'Home' ? 0 : e.key === 'End' ? series.length - 1 : Math.max(0, Math.min(series.length - 1, (current ?? series.length - 1) + (e.key === 'ArrowLeft' ? -1 : 1))));
        }}>
      <svg viewBox={`0 0 100 ${bottom}`} preserveAspectRatio="none" style={{ width: '100%', height: safeHeight, color: tone }} role="img" aria-label={tr(axisLabel ?? `${series.length} samples`)}>
        {tr(flat && !reference ? null : <path d={area} fill="currentColor" opacity="0.12"/>)}
        <path d={line} fill="none" stroke="currentColor" strokeWidth={reference ? 1.6 : 1.5} strokeLinecap="round" strokeLinejoin="round" opacity={flat && !reference ? 0.35 : 1} vectorEffect="non-scaling-stroke"/>
        {tr(activeHover !== null && !flat && Number.isFinite(points[activeHover][0]) ? (
        /* The marker uses the same 100×28 space as the line, so it lands on
           the sample rather than near it. */
        <line x1={points[activeHover][0]} x2={points[activeHover][0]} y1={2} y2={bottom} stroke="currentColor" strokeWidth={1} opacity={0.45} vectorEffect="non-scaling-stroke"/>) : null)}
      </svg>
      {tr(shown !== null ? (<span className="spark__readout num" role="status">
          {tr(Math.round(shown * 10) / 10)}
          {tr(unit ? ` ${unit}` : '')}
          <span className="spark__ago"> · {tr(secondsAgo === 0 ? 'now' : `${secondsAgo}s ago`)}</span>
        </span>) : null)}
    </div>);
}
const ARC = 235.6; // 270° of a r=50 circle
const CIRC = 314.2;
export function Gauge({ value, size = 150, label, sub, tone = 'var(--st-accent)', }: {
    value: number; // 0..100
    size?: number;
    label?: string;
    sub?: string;
    tone?: string;
}) {
    const safeSize = typeof size === 'number' && Number.isFinite(size) && size > 0 ? size : 150;
    const clamped = typeof value === 'number' && Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : 0;
    const dash = (ARC * clamped) / 100;
    return (<div className="st-gauge" style={{ width: safeSize, height: safeSize }}>
      <svg viewBox="0 0 120 120" width={safeSize} height={safeSize} role="img" aria-label={tr(label ?? `${Math.round(clamped)}%`)}>
        <circle className="st-gauge__track" cx="60" cy="60" r="50" fill="none" strokeWidth="10" strokeLinecap="round" strokeDasharray={`${ARC} ${CIRC}`} transform="rotate(135 60 60)"/>
        <circle className="st-gauge__fill" cx="60" cy="60" r="50" fill="none" stroke={tone} strokeWidth="10" strokeLinecap="round" strokeDasharray={`${dash} ${CIRC}`} transform="rotate(135 60 60)" style={{ transition: 'stroke-dasharray 400ms var(--st-ease)', opacity: dash >= 3 ? 1 : 0 }}/>
      </svg>
      <div className="gauge__readout">
        <span style={{ fontSize: safeSize * 0.2, fontWeight: 900, lineHeight: 1, fontVariantNumeric: 'tabular-nums' }}>
          {tr(label ?? `${Math.round(clamped)}%`)}
        </span>
        {tr(sub ? <span style={{ fontSize: 12, fontWeight: 500, color: 'var(--st-ink-muted)' }}>{tr(sub)}</span> : null)}
      </div>
    </div>);
}
