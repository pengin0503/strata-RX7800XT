import { DecimalInput } from './DecimalInput';
import { tr } from '../lib/i18n';
import {nativeSettingsResponse,nativeSettingsValues} from '../lib/native-settings-response';
import { describeChange, type TunedChange } from '../lib/tune-values';
import { useEffect, useRef, useState } from 'react';
import type { KeyboardEvent } from 'react';
import { api } from '../lib/client';
import { refreshNative, useNative, type NativeField } from '../lib/native';
import { Btn, ErrorNotice, Icon, Select, Slider } from './ui';
import { CHAT_BUDGET_STEPS, formatThinkingBudget } from '../lib/store';
import { draftingChoices } from '../lib/drafting';
import { NativeMcpEditor } from './NativeMcpEditor';
import { choiceOptions, choiceValue, isNumberChoice, withChoice } from '../lib/speed-choice';
import { HY4_FAMILY, INKLING_FAMILY } from '../lib/native-catalog';
import { useImeKeys } from '../lib/ime-keys';
/** Native engine fields that apply only to the Qwen Flash-Next engine (strata-hy4 ignores them). */
const HY4_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'parallel', 'effort_position', 'anthropic_thinking']);
/** Native engine fields that Inkling-2-Mini (strata-inkling) ignores — no thinking mode, and `parallel` (1..64) IS shown! */
const INKLING_HIDDEN_FIELDS = new Set(['mtp', 'batchMtp', 'layer_split', 'gpu_order', 'split_skip_if_fits', 'vram_elastic', 'vram_reserve_mib', 'prompt_cache_spread', 'vision_tokens', 'vision_min_tokens', 'reasoning_budget_tokens', 'effort_position', 'anthropic_thinking']);
/** One of the speed features: what it is called, what it does, whether it is on by default, and the engine environment it writes outside its default (server/native-settings.mjs). */
interface SpeedSwitch {
    id: string;
    label: string;
    hint: string;
    default: 'on' | 'off';
    env: Record<string, string>;
    /** What an earlier test build wrote for the same state: it reads as set, and goes with it. */
    legacy?: Record<string, string>;
    /** The Expert settings group the row is in (Speed when not given). */
    group?: string;
    /** The two option names instead of On / Off (only the route tail skip choice has them since 0.2.17: its default option's word is "Off (default)"). */
    words?: { on: string; off: string };
    /** A value to choose instead of on / off (STRATA_ROUTE_TAIL_SKIP): [value, word] besides the default, which writes no entry. */
    choices?: [string, string][];
    /** Shown under the dropdown while a choice that is its own number is picked. */
    choiceNote?: string;
}
const switchGroup = (sw: SpeedSwitch) => sw.group ?? 'Speed';
const switchHas = (entries: Record<string, string> | undefined, env: Record<string, string> | undefined) => !!entries && Object.keys(entries).length > 0 && Object.entries(entries).every(([name, value]) => env?.[name] === value);
const switchIsSet = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchHas(sw.env, env) || switchHas(sw.legacy, env);
const switchIsOn = (sw: SpeedSwitch, env: Record<string, string> | undefined) => switchIsSet(sw, env) !== (sw.default === 'on');
const stopImeComposingKey = (ime: ReturnType<typeof useImeKeys>, e: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    if (ime.owns(e) || e.nativeEvent.isComposing || e.keyCode === 229 || e.key === 'Process') {
        if (e.key === 'Enter' || e.key === 'Escape') {
            e.preventDefault();
            e.stopPropagation();
        }
        return true;
    }
    return false;
};
export function NativeSettings({ model }: {
    model: string;
}) {
    const native = useNative();
    const ime = useImeKeys();
    const mounted = useRef(true);
    const modelRef = useRef(model);
    modelRef.current = model;
    useEffect(() => {
        mounted.current = true;
        return () => { mounted.current = false; };
    }, []);
    const [revision,setRevision]=useState(0);
    const [hints, setHints] = useState<Record<string, string>>({});   // a field's hint worded for this model (the Drafting size)
    const [switches, setSwitches] = useState<SpeedSwitch[]>([]);   // the speed switches that apply to this model on this PC
    const [tuned, setTuned] = useState<{ preset: { name: string } | null; changed: TunedChange[] } | null>(null);
    const [values, setValues] = useState<Record<string, any>>({}), [mcp, setMcp] = useState('{}'), [original, setOriginal] = useState(''), [text, setText] = useState(''), [tab, setTab] = useState('fields'), [pending, setPending] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState(''), [query, setQuery] = useState('');
    const valuesRef = useRef(values);
    valuesRef.current = values;
    const saveSeq = useRef(0);
    useEffect(() => {
        let active = true;
        const controller = new AbortController();
        saveSeq.current++;
        setPending(false);
        setOriginal('');
        setValues({});
        valuesRef.current = {};
        setText('');
        setMcp('{}');
        setError('');
        setNotice('');
        void api.get<{
            values: Record<string, any>;
            mcp: Record<string, any>;
            tuned?: { preset: { name: string } | null; changed: TunedChange[] } | null;
            hints?: Record<string, string>;
            speedSwitches?: SpeedSwitch[];
        }>(`/api/native/models/${encodeURIComponent(model)}/settings`, controller.signal).then(input => {
            if (!active || !mounted.current || controller.signal.aborted)
                return;
            setSwitches(input.speedSwitches ?? []);
            setTuned(input.tuned ?? null);
            setHints(input.hints ?? {});
            const value = nativeSettingsResponse(input);
            valuesRef.current = value.values;
            setValues(value.values);
            setText(JSON.stringify(value.values, null, 2));
            setMcp(JSON.stringify(value.mcp ?? {}, null, 2));
            setOriginal(JSON.stringify({ values: value.values, mcp: value.mcp ?? {} }));
        }).catch(e => {
            if (active && mounted.current && !controller.signal.aborted)
                setError(e instanceof Error ? e.message : String(e));
        });
        return () => { active = false; controller.abort(); };
    }, [model,revision]);
    const change = (id: string, value: any) => { const next = { ...valuesRef.current, [id]: value }; valuesRef.current = next; setValues(next); setText(JSON.stringify(next, null, 2)); setNotice(''); };
    /** The default removes the switch's environment entries, the other state writes them: the model's file then carries nothing for a default launch. */
    const changeSwitch = (sw: SpeedSwitch, on: boolean) => { const env = { ...(valuesRef.current.env ?? {}) }; const write = on !== (sw.default === 'on'); for (const [name, value] of Object.entries(sw.env)) { if (write) env[name] = value; else delete env[name]; } if (!write) for (const name of Object.keys(sw.legacy ?? {})) delete env[name]; change('env', env); };
    async function save() {
        const targetModel = model;
        const seq = ++saveSeq.current;
        setPending(true);
        setError('');
        try {
            const parsed = nativeSettingsValues(tab === 'json' ? JSON.parse(text) : valuesRef.current);
            const tools = JSON.parse(mcp);
            let baseValues: Record<string, any> | undefined;
            try { baseValues = JSON.parse(original || '{"values":{}}')?.values; } catch { baseValues = undefined; }
            const input = await api.patch<{
                values: Record<string, any>;
                mcp: Record<string, any>;
            }>(`/api/native/models/${encodeURIComponent(targetModel)}/settings`, { values: parsed, mcp: tools, base: baseValues });
            if (!mounted.current || modelRef.current !== targetModel)
                return;
            const result = nativeSettingsResponse(input);
            valuesRef.current = result.values;
            setValues(result.values);
            setMcp(JSON.stringify(result.mcp, null, 2));
            setText(JSON.stringify(result.values, null, 2));
            setOriginal(JSON.stringify({ values: result.values, mcp: result.mcp }));
            setNotice('Saved. Load the model again to apply these settings. A backup of the previous configuration was kept.');
            await refreshNative(true);
        }
        catch (e) {
            if (mounted.current && modelRef.current === targetModel)
                setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mounted.current && seq === saveSeq.current)
                setPending(false);
        }
    }
    function chooseTab(next: string) {
        if (tab === 'json') {
            try {
                const parsed = nativeSettingsValues(JSON.parse(text));
                valuesRef.current = parsed;
                setValues(parsed);
                setError('');
            }
            catch {
                setError('Fix the JSON before changing tabs.');
                return;
            }
        }
        setTab(next);
    }
    const dirty = (() => {
        try {
            return original !== JSON.stringify({ values: tab === 'json' ? JSON.parse(text) : values, mcp: JSON.parse(mcp) });
        }
        catch {
            return true;
        }
    })();
    if (!original) return <details className="native-settings" open={!!error}>
      <summary className="native-settings__summary"><span>{tr('Native engine settings')}</span><Icon name="chevron" size={14} className="native-settings__chev"/></summary>
      {error ? <><ErrorNotice message={tr('Couldn’t load model settings.')} next={tr('Check that the engine is connected and this model is installed, then try again.')} onRetry={() => setRevision(value => value + 1)}/><details className="native-settings-diagnostic"><summary className="small">{tr('Details')}</summary><p className="small muted">{error}</p></details></> : <p className="small muted" role="status">{tr('Reading saved settings…')}</p>}
    </details>;
    const family = (native?.catalog?.families ?? []).find(f => Array.isArray(f?.sizes) && f.sizes.some(s => s.id === model))?.family ?? null;
    const isHy4 = family === HY4_FAMILY || /^hy4-flash/i.test(model);
    const isInkling = family === INKLING_FAMILY || /^inkling-2-mini/i.test(model);
    const draftingOpts = isHy4 ? ['dfly2', 'off'] : isInkling ? ['dflash2', 'off'] : draftingChoices(family, native?.capabilities?.dflash2);
    const draftingOffered = !!draftingOpts;
    const rows = (native?.fields ?? []).filter(f => (f.id !== 'drafting' || draftingOffered) && (!isHy4 || !HY4_HIDDEN_FIELDS.has(f.id)) && (!isInkling || !INKLING_HIDDEN_FIELDS.has(f.id)) && `${tr(f.label)} ${f.id} ${tr(f.group)}`.toLowerCase().includes(query.toLowerCase())).map(f => f.id === 'drafting' && draftingOpts ? { ...f, choices: draftingOpts } : f);
    const switchRows = switches.filter(sw => `${tr(sw.label)} ${sw.id} ${tr(switchGroup(sw))}`.toLowerCase().includes(query.toLowerCase()));
    // A choice switch (owner, 0.2.16: STRATA_ROUTE_TAIL_SKIP): the default writes no entry, every other choice writes its value (src/lib/speed-choice.ts). 0.2.17: the default is Off, On is 7.
    const choiceRow = (sw: SpeedSwitch) => { const known = choiceValue(sw, values.env), numbered = isNumberChoice(sw, known);
        return <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small>{tr(numbered && sw.choiceNote ? <small>{tr(sw.choiceNote)}</small> : null)}</span><Select ariaLabel={tr(sw.label)} value={known} options={choiceOptions(sw)} onChange={v => change('env', withChoice(sw, valuesRef.current.env, v))}/></label>; };
    const switchRow = (sw: SpeedSwitch) => sw.choices?.length ? choiceRow(sw) : <label className="native-setting-row" key={sw.id}><span><strong>{tr(sw.label)}</strong><small>{tr(sw.hint)}</small></span><Select ariaLabel={tr(sw.label)} value={switchIsOn(sw, values.env) ? 'on' : 'off'} options={sw.words ? [{ value: sw.default, label: sw.words[sw.default] }, { value: sw.default === 'on' ? 'off' : 'on', label: sw.words[sw.default === 'on' ? 'off' : 'on'] }] : sw.default === 'on' ? [{ value: 'on', label: 'On (recommended)' }, { value: 'off', label: 'Off' }] : [{ value: 'off', label: 'Off (recommended)' }, { value: 'on', label: 'On' }]} onChange={v => changeSwitch(sw, v === 'on')}/></label>;
    return <details className="native-settings"><summary className="native-settings__summary"><span>{tr("Native engine settings")}</span><Icon name="chevron" size={14} className="native-settings__chev"/></summary>{tr(tuned?.changed?.length ? <div className="native-tuned"><p className="small"><strong>{tr("Your tuning '{0}' sets", [tuned.preset?.name ?? ''])}</strong></p><ul>{tuned.changed.map(c => { const d = describeChange(c); return <li key={c.flag}><span>{d.name}</span><b>{d.now || tr('off')}</b>{d.was !== null ? <small className="muted">{tr("was {0}", [d.was])}</small> : null}</li>; })}</ul></div> : null)}<p className="small muted">{tr("Settings for this model. Blank values use Strata\u2019s defaults.")}</p><div className="native-settings__toolbar"><div className="editor-tabs" role="tablist" aria-label={tr("Native settings editor")}>{tr(['fields', 'json', 'tools'].map(t => <button key={t} role="tab" aria-selected={tab === t} onClick={() => chooseTab(t)}>{tr(t === 'fields' ? 'Parameters' : t === 'json' ? 'JSON' : 'MCP tools')}</button>))}</div>{tr(tab === 'fields' ? <input className="st-input native-settings__search" type="search" aria-label={tr("Search native parameters")} placeholder={tr("Search parameters…")} value={query} onChange={e => setQuery(e.target.value)} {...ime.events} onKeyDown={e => { stopImeComposingKey(ime, e); }}/> : null)}</div>
  {tr(tab === 'fields' ? <>{tr(['Responses', 'GPU & memory', 'Serving', 'Image reading', 'Tools', 'Recovery'].map(group => rows.some(f => f.group === group) || switchRows.some(sw => switchGroup(sw) === group) ? <section className="native-settings-group" key={group}><h3 className="h4">{tr(group)}</h3>{tr(rows.filter(f => f.group === group).map(f => <label className="native-setting-row" key={f.id}><span><strong>{tr(f.label)}</strong>{tr(f.supported === false ? <small>{tr("Requires a newer Strata installation.")}</small> : f.hint ? <small>{tr(hints[f.id] ?? f.hint)}</small> : null)}</span><NativeFieldInput field={f} value={values[f.id]} onChange={v => change(f.id, v)}/></label>))}{tr(switchRows.filter(sw => switchGroup(sw) === group).map(switchRow))}</section> : null))}{tr(switchRows.some(sw => switchGroup(sw) === 'Speed') ? <section className="native-settings-group"><h3 className="h4">{tr("Speed")}</h3>{tr(switchRows.filter(sw => switchGroup(sw) === 'Speed').map(switchRow))}</section> : null)}<section className="native-settings-group"><h3 className="h4">{tr("Sampling")}</h3>{tr([['temperature', 'Temperature'], ['top_p', 'Top-p'], ['top_k', 'Top-k'], ['min_p', 'Min-p'], ['repetition_penalty', 'Repetition penalty'], ['presence_penalty', 'Presence penalty'], ['frequency_penalty', 'Frequency penalty'], ['penalty_last_n', 'Penalty window'], ['seed', 'Seed']].map(([id, label]) => { const tempValue = values.sampling?.temperature ?? null; const setSampling = (n: number | null) => { const sampling = { ...valuesRef.current.sampling }; if (n === null) delete sampling[id]; else sampling[id] = n; change('sampling', sampling); }; return <label className="native-setting-row" key={id}><span><strong>{tr(label)}</strong></span>{id === 'temperature' ? <span className="native-budget-field"><Slider value={tempValue === null || !Number.isFinite(Number(tempValue)) ? 0 : Number(tempValue)} min={0} max={2} step={0.05} formatValue={v => v.toFixed(2)} ariaLabel={tr("Native {0}", [label])} onChange={v => setSampling(Math.round(v * 100) / 100)}/><DecimalInput ariaLabel={tr("Native {0}", [label])} value={tempValue} onChange={setSampling}/></span> : <DecimalInput ariaLabel={tr("Native {0}", [label])} value={values.sampling?.[id] ?? null} onChange={setSampling}/>}</label>; }))}</section></> : tab === 'json' ? <><p className="small muted">{tr("Engine arguments and STRATA environment flags are editable here. Program paths and network access remain managed by the host.")}</p><textarea className="st-input native-json" aria-label={tr("Native configuration JSON")} spellCheck={false} value={text} onChange={e => { setText(e.target.value); setNotice(''); }} {...ime.events} onKeyDown={e => { stopImeComposingKey(ime, e); }}/></> : <><p className="small muted">{tr("Add local programs or HTTP MCP servers. Connected tools can read or change the resources you give them access to. Enable tools in chat when you want the model to use them.")}</p><NativeMcpEditor text={mcp} onChange={value => { setMcp(value); setNotice(''); }}/><details><summary className="small">{tr("Configuration example")}</summary><pre className="native-example">{'{\n  "files": {\n    "command": "npx",\n    "args": ["-y", "@modelcontextprotocol/server-filesystem", "/your/folder"],\n    "disabled": false\n  }\n}'}</pre><p className="xs muted">{tr("Saved credentials are masked. Keep the mask to preserve an existing value; type a new value to replace it.")}</p></details></>)}
  <div className="native-settings-actions"><Btn disabled={pending || !original || !dirty} variant="primary" onClick={() => void save()}>{tr(pending ? 'Saving…' : 'Save settings')}</Btn><Btn disabled={pending} onClick={() => { try { const saved = JSON.parse(original || '{"values":{},"mcp":{}}'); const vals = saved?.values ?? {}; const savedMcp = saved?.mcp ?? {}; valuesRef.current = vals; setValues(vals); setText(JSON.stringify(vals, null, 2)); setMcp(JSON.stringify(savedMcp, null, 2)); setError(''); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } }}>{tr("Restore saved")}</Btn></div>{tr(notice ? <p role="status" className="small">{tr(notice)}</p> : null)}{tr(error ? <ErrorNotice message={error} onRetry={() => setRevision(value => value + 1)}/> : null)}
 </details>;
}
function NativeFieldInput({ field, value, onChange }: {
    field: NativeField;
    value: any;
    onChange: (v: any) => void;
}) {
    const ime = useImeKeys();
    if (field.type === 'array')
        return <NativeAliases field={field} value={value} onChange={onChange}/>;
    if (field.type === 'boolean')
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value === null || value === undefined ? '' : String(value)} options={[{ value: '', label: 'Default' }, { value: 'true', label: 'On' }, { value: 'false', label: 'Off' }]} onChange={v => onChange(v === '' ? null : v === 'true')}/>;
    if (field.type === 'enum')
        return <Select disabled={field.supported === false} ariaLabel={tr(field.label)} value={value ?? ''} options={[{ value: '', label: 'Default' }, ...(field.choices ?? []).map(v => ({ value: v, label: v }))]} onChange={v => onChange(v || null)}/>;
    if (field.id === 'reasoning_budget_tokens')
        return <span className="native-budget-field"><Slider value={value === null || value === undefined || value === '' || !Number.isFinite(Number(value)) ? 0 : Number(value)} steps={CHAT_BUDGET_STEPS} formatValue={formatThinkingBudget} ariaLabel={tr(field.label)} disabled={field.supported === false} onChange={onChange}/><DecimalInput disabled={field.supported === false} ariaLabel={tr(field.label)} placeholder={tr("Default")} value={value === null || value === undefined || value === '' || !Number.isFinite(Number(value)) ? null : Number(value)} onChange={onChange}/></span>;
    if (field.type === 'number')
        return <DecimalInput disabled={field.supported === false} ariaLabel={tr(field.label)} placeholder={tr("Default")} value={value === null || value === undefined || value === '' || !Number.isFinite(Number(value)) ? null : Number(value)} onChange={onChange}/>;
    return <input disabled={field.supported === false} className="st-input" aria-label={tr(field.label)} placeholder={tr("Default")} value={Array.isArray(value) ? value.join(', ') : value ?? ''} onChange={e => { const raw = e.target.value; onChange(raw === '' ? null : raw); }} {...ime.events} onKeyDown={e => { stopImeComposingKey(ime, e); }}/>;
}
function NativeAliases({ field, value, onChange }: {
    field: NativeField;
    value: any;
    onChange: (value: any) => void;
}) { const ime = useImeKeys(); const serialized = Array.isArray(value) ? value.join(', ') : ''; const [draft, setDraft] = useState(serialized); useEffect(() => setDraft(serialized), [serialized]); return <input className="st-input" aria-label={tr(field.label)} disabled={field.supported === false} placeholder={tr("chat, coding")} value={draft} onChange={e => setDraft(e.target.value)} onBlur={() => onChange(draft.trim() ? draft.split(',').map(v => v.trim()).filter(Boolean) : null)} {...ime.events} onKeyDown={e => { stopImeComposingKey(ime, e); }}/>; }
