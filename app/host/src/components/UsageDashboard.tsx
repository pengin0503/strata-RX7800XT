import { localeTag, tr } from '../lib/i18n';
import { useMemo, useState } from 'react';
import { Btn, Icon } from './ui';
import { useNative } from '../lib/native';
import { go, useStore } from '../lib/store';
import { tokens } from '../lib/format';
import { calendarDays, usageDashboard, type UsagePeriod } from '../lib/usage-dashboard';

const colors = ['#10a37f', '#19b68c', '#34c89f', '#60d6b3', '#8ee3c7', '#bceee0'];
const safeNum = (n: unknown) => typeof n === 'number' && Number.isFinite(n) ? n : 0;

export function UsageDashboard({ loaded }: {
    loaded: boolean;
    onPickPrompt?: (prompt: string) => void;
}) {
    const native = useNative(), remoteModel = useStore(s => s.remoteModel);
    const canChat = loaded || !!remoteModel || !!native?.instances.some(i => i.id === native.defaultId && i.status === 'ready');
    const sessions = useStore(s => s.sessions), library = useStore(s => s.library);
    const [tab, setTab] = useState<'overview' | 'models'>('overview'), [period, setPeriod] = useState<UsagePeriod>('all'), [expanded, setExpanded] = useState(false);
    const now = new Date();
    const usage = useMemo(() => usageDashboard(sessions, period), [sessions, period]);
    const label = (id: string | null) => library?.variants.find(v => v.id === id)?.family ?? id ?? '—';
    const start = new Date(now);
    start.setHours(0, 0, 0, 0);
    const earliest = [...usage.days.keys()].sort()[0];
    const rawEarliest = earliest ? new Date(`${earliest}T00:00:00`) : null;
    const earliestDate = rawEarliest && Number.isFinite(rawEarliest.getTime()) ? rawEarliest : null;
    const rawSpan = period === '7d' ? 7 : period === '30d' ? 30 : earliestDate ? (Date.UTC(start.getFullYear(), start.getMonth(), start.getDate()) - Date.UTC(earliestDate.getFullYear(), earliestDate.getMonth(), earliestDate.getDate())) / 86400000 + 1 : 91;
    const span = Number.isFinite(rawSpan) && rawSpan >= 1 ? rawSpan : 91;
    start.setDate(start.getDate() - span + 1);
    const chartDays = calendarDays(start, now);
    const heatStart = new Date(start);
    if (span > 365)
        heatStart.setDate(heatStart.getDate() + (span - 365));
    if (span < 182)
        heatStart.setDate(heatStart.getDate() - (182 - span));
    heatStart.setDate(heatStart.getDate() - heatStart.getDay());
    const heatDays = calendarDays(heatStart, now);
    while (heatDays.length % 7)
        heatDays.push('');
    const weeks = Math.max(1, heatDays.length / 7);
    const maxMessages = Math.max(1, ...[...usage.days.values()].map(d => safeNum(d.messages)));
    // Up to 90 columns. Longer ranges are grouped into consecutive date bins.
    const binSize = Math.max(1, Math.ceil(chartDays.length / 90));
    const bins = Array.from({ length: Math.ceil(chartDays.length / binSize) }, (_, i) => {
        const dates = chartDays.slice(i * binSize, (i + 1) * binSize), amounts: Record<string, number> = {};
        for (const date of dates)
            for (const [id, n] of Object.entries(usage.days.get(date)?.models ?? {}))
                amounts[id] = (amounts[id] ?? 0) + safeNum(n);
        return { dates, amounts, total: Object.values(amounts).reduce((n, v) => n + v, 0) };
    });
    const binCount = Math.max(1, bins.length);
    const maxTokens = Math.max(1, ...bins.map(b => safeNum(b.total)));
    const safeTotal = safeNum(usage.total);
    const dateLabel = (key: string) => {
        if (!key) return '';
        const d = new Date(`${key}T00:00:00`);
        if (!Number.isFinite(d.getTime())) return '';
        try { return d.toLocaleDateString(localeTag(), { month: 'short', day: 'numeric' }); }
        catch { return key; }
    };
    const peak = (() => {
        if (usage.peakHour === null || !Number.isFinite(usage.peakHour)) return '—';
        try { return new Date(2026, 0, 1, usage.peakHour).toLocaleTimeString(localeTag(), { hour: 'numeric', minute: '2-digit' }); }
        catch { return `${String(Math.floor(usage.peakHour)).padStart(2, '0')}:00`; }
    })();
    return <section className="usage-home" aria-label={tr("Usage dashboard")}>
    <div className="usage-home__head"><h2>{tr("What do we start with?")}</h2></div>
    <div className="usage-card">
      <div className="usage-card__toolbar"><div role="tablist" aria-label={tr("Usage view")}>{(['overview', 'models'] as const).map(v => <button key={v} role="tab" id={`usage-tab-${v}`} aria-controls="usage-content" aria-selected={tab === v} tabIndex={tab === v ? 0 : -1} onKeyDown={e => {
                if (e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process')
                    return;
                if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) {
                    e.preventDefault();
                    const next = e.key === 'Home' ? 'overview' : e.key === 'End' ? 'models' : tab === 'overview' ? 'models' : 'overview';
                    setTab(next);
                    document.getElementById(`usage-tab-${next}`)?.focus();
                }
            }} onClick={() => setTab(v)}><Icon name={v === 'overview' ? 'activity' : 'models'} size={16}/>{tr(v === 'overview' ? 'Overview' : 'Models')}</button>)}</div><div role="group" aria-label={tr("Usage period")}>{(['all', '30d', '7d'] as const).map(v => <button key={v} aria-pressed={period === v} onClick={() => setPeriod(v)}>{tr(v === 'all' ? 'All' : v)}</button>)}</div></div>
      <div id="usage-content" role="tabpanel" aria-labelledby={`usage-tab-${tab}`}>
        {tab === 'overview' ? <><dl className="usage-stats">
            <div><dt><Icon name="chat" size={17}/>{tr("Sessions")}</dt><dd>{safeNum(usage.sessions).toLocaleString(localeTag())}</dd></div>
            <div><dt><Icon name="layers" size={17}/>{tr("Messages")}</dt><dd>{safeNum(usage.messages).toLocaleString(localeTag())}</dd></div>
            <div><dt><Icon name="bolt" size={17}/>{tr("Total tokens")}</dt><dd>{tokens(safeTotal)}</dd></div>
          </dl>
          <div className="usage-activity" data-long={weeks > 30 || undefined}>
            <div className="usage-calendar" style={{ maxWidth: weeks * 12 }}>
              <div className="usage-heatmap" style={{
                gridTemplateColumns: `repeat(${weeks},minmax(0,1fr))`,
                aspectRatio: `${weeks} / 7`,
              }} role="img" aria-label={tr("Daily message activity. {0} active days in this period.", [safeNum(usage.activeDays)])}>
                {heatDays.map((date, i) => {
                  const n = safeNum(usage.days.get(date)?.messages);
                  const outside = chartDays[0] && date < chartDays[0] && period !== 'all';
                  return <span key={date || `pad-${i}`} aria-hidden="true"
                    data-level={!n ? 0 : Math.min(4, Math.ceil(n / maxMessages * 4))}
                    data-empty={!date || undefined}
                    title={date ? tr(outside ? `${dateLabel(date)}: outside selected period` : `${dateLabel(date)}: ${n} messages`) : undefined}/>;
                })}
              </div>
              <div className="usage-heatmap__legend">
                <span>{dateLabel(heatDays[0] ?? '')} – {dateLabel(chartDays.at(-1) ?? '')}</span>
                <span>{tr('Fewer messages')}<i data-level="0"/><i data-level="1"/><i data-level="2"/><i data-level="3"/><i data-level="4"/>{tr('More messages')}</span>
              </div>
            </div>
            <dl className="usage-details">
              <div><dt>{tr("Active days")}</dt><dd>{safeNum(usage.activeDays).toLocaleString(localeTag())}</dd></div>
              <div><dt>{tr("Peak hour")}</dt><dd>{peak}</dd></div>
              <div><dt>{tr("Favorite model")}</dt><dd title={label(usage.favorite)}>{label(usage.favorite)}</dd></div>
            </dl>
          </div>
        </> : <>
          <svg className="usage-model-chart" viewBox="0 0 700 210" role="img" aria-label={tr("Reported token usage by model over time. {0} tokens.", [safeTotal.toLocaleString()])}>
            {(safeTotal ? [0, .5, 1] : [0]).map(f => <g key={f}><line x1="48" y1={175 - f * 145} x2="686" y2={175 - f * 145}/><text x="38" y={179 - f * 145} textAnchor="end">{tokens(Math.round(maxTokens * f))}</text></g>)}
            {bins.map((bin, i) => { let y = 175; const width = 638 / binCount; return <g key={bin.dates[0] ?? i}><title>{dateLabel(bin.dates[0] ?? '')}{bin.dates.length > 1 ? ` – ${dateLabel(bin.dates.at(-1) ?? '')}` : ''}: {bin.total.toLocaleString(localeTag())}{tr(" tokens")}</title>{usage.models.map((model, m) => { const h = safeNum(bin.amounts[model.id]) / maxTokens * 145; y -= h; return h > 0 ? <rect key={model.id} x={48 + i * width + 1} y={y} width={Math.max(1, width - 2)} height={h} fill={colors[m % colors.length]}/> : null; })}</g>; })}
            {bins.length > 0 ? [0, Math.floor((bins.length - 1) / 2), bins.length - 1].filter((n, i, a) => n >= 0 && n < bins.length && a.indexOf(n) === i).map(i => <text key={i} x={48 + (i + .5) * 638 / binCount} y="200" textAnchor={i === 0 ? 'start' : i === bins.length - 1 ? 'end' : 'middle'}>{dateLabel(bins[i].dates[0] ?? '')}</text>) : null}
          </svg>
          {usage.models.length ? <div className="usage-model-list">{usage.models.slice(0, expanded ? undefined : 6).map((model, i) => <div key={model.id}><span className="usage-model-name"><i style={{ background: colors[i % colors.length] }}/>{label(model.id)}<small>{library?.variants.find(v => v.id === model.id)?.quant}</small></span><span className="muted">{tokens(safeNum(model.input))}{tr(" in \u00B7 ")}{tokens(safeNum(model.output))}{tr(" out")}</span><strong>{((safeNum(model.input) + safeNum(model.output)) / Math.max(1, safeTotal) * 100).toFixed(1)}%</strong></div>)}{usage.models.length > 6 ? <button className="usage-show-more" onClick={() => setExpanded(v => !v)}>{tr(expanded ? 'Show less' : `Show ${usage.models.length - 6} more`)}</button> : null}</div> : <p className="usage-empty muted">{tr("No reported model usage in this period.")}</p>}
        </>}
      </div>
    </div>
    {!canChat ? <Btn variant="primary" onClick={() => go('models')}>{tr("Choose a model")}</Btn> : null}
  </section>;
}
