import { tr } from '../lib/i18n';
import { modelFamilyIcon } from '../lib/model-icons';
import { useEffect, useId, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { Bar, Btn, Dialog, ErrorNotice, Icon } from './ui';
import { go, useLifecycle, loadVariant, selectRemoteModel, setSettingsSection, useStore } from '../lib/store';
import { pickerEffectiveInstance, pickerGroups, pickerNativeModels, pickerNativeName, pickerVersionState } from '../lib/model-picker';
import { versionFit } from '../lib/model-versions';
import type { ModelVariant } from '../lib/types';
import { sizeGb } from '../lib/format';
import { contextTokens } from '../lib/experience';
import { nativeAction, useNative } from '../lib/native';
import { plainFailureText } from '../lib/plain-errors';
import { saveLastLoadedModel } from '../lib/mixServeDesktopBridge.mjs';

const safeDiskGb = (gb: number) => sizeGb(Number.isFinite(gb) && gb >= 0 ? gb : 0);
const formatGpus = (gpus: unknown): string =>
    (Array.isArray(gpus) ? gpus : [])
        .filter((g): g is number => typeof g === 'number' && Number.isFinite(g) && g >= 0)
        .map(g => `GPU ${g + 1}`)
        .join(' + ') || 'Automatic GPU';
const persistLastModel = (model: { path: string; name: string; plePath: null; format: string; loadedAt: string }) => {
    try { saveLastLoadedModel(model); } catch { /* WebKitGTK localStorage */ }
};

/** The loaded model is shared by all chats; switching uses the existing lifecycle gates. */
export function ChatModelPicker() {
    const native = useNative(), remote = useStore(s => s.remoteModel);
    return native?.instances?.length && !remote ? <NativeChatModelPicker /> : <LegacyChatModelPicker />;
}
function NativeChatModelPicker() {
    const native = useNative(), providers = useStore(s => s.providers), streaming = useStore(s => s.streaming);
    const [open, setOpen] = useState(false), [error, setError] = useState('');
    const ref = useRef<HTMLButtonElement>(null);
    const mounted = useRef(true);
    const actionSeq = useRef(0);
    useEffect(() => {
        mounted.current = true;
        return () => { mounted.current = false; };
    }, []);
    const instances = Array.isArray(native?.instances) ? native.instances : [];
    const connections = Array.isArray(providers?.connections) ? providers.connections : [];
    const { current } = pickerEffectiveInstance(instances, native?.defaultId);
    const activateInstance = (i: (typeof instances)[number]) => {
        const seq = ++actionSeq.current;
        setError('');
        void nativeAction(`instances/${i.id}/default`).then(() => {
            if (!mounted.current || seq !== actionSeq.current) return;
            persistLastModel({ path: i.model, name: i.label, plePath: null, format: 'native', loadedAt: new Date().toISOString() });
            setOpen(false);
        }).catch(e => {
            if (mounted.current && seq === actionSeq.current) setError(plainFailureText(e instanceof Error ? e.message : String(e)).message);
        });
    };
    return <><button className="chat-model-badge chat-model-picker" ref={ref} aria-label={tr("Choose model: {0}", [current?.label ?? 'Native model'])} aria-haspopup="menu" aria-expanded={open} onClick={() => { setError(''); setOpen(v => !v); }}><Icon name="models" size={16}/><span>{tr(current?.label ?? 'Native model')}</span><Icon name="chevron" size={12}/></button>{tr(open ? <FloatingMenu anchor={ref.current} title={tr("Chat model")} width={340} onClose={() => { setOpen(false); setError(''); }}>{tr(instances.filter(i => i.status !== 'error').map(i => <button className="menu__item" role="menuitemradio" aria-checked={current?.id === i.id} disabled={streaming || i.status !== 'ready'} key={i.id} onClick={() => activateInstance(i)}><Icon name="models"/><span><strong>{tr(i.label)}</strong>{tr(i.custom ? <span className="version-tag version-tag--custom">{tr("Custom")}</span> : null)}<small>{tr(formatGpus(i.gpus))}</small></span>{tr(current?.id === i.id ? <Icon name="check" size={16} className="menu__check"/> : null)}</button>))}{tr(connections.flatMap(c => (Array.isArray(c.models) ? c.models : []).map(m => <button className="menu__item" role="menuitem" disabled={streaming} key={`${c.id}-${m.id}`} onClick={() => { selectRemoteModel({ connectionId: c.id, modelId: m.id }); setOpen(false); }}><Icon name="link"/>{m.name} · {c.name}</button>)))}<button className="menu__item" role="menuitem" onClick={() => { setOpen(false); go('models'); }}>{tr("Manage models")}</button>{tr(error ? <p className="small inline-error" role="alert">{tr(error)}</p> : null)}</FloatingMenu> : null)}</>;
}
function LegacyChatModelPicker() {
    const native = useNative();
    const library = useStore(s => s.library), hardware = useStore(s => s.hardware), engine = useStore(s => s.engine);
    const providers = useStore(s => s.providers), remote = useStore(s => s.remoteModel), streaming = useStore(s => s.streaming);
    const connections = Array.isArray(providers?.connections) ? providers.connections : [];
    const connection = connections.find(c => c.id === remote?.connectionId);
    const apiModel = (Array.isArray(connection?.models) ? connection.models : []).find(m => m.id === remote?.modelId);
    const lifecycle = useLifecycle();
    const [open, setOpen] = useState(false), [selected, setSelected] = useState<string | null>(null);
    const [pending, setPending] = useState(false), [error, setError] = useState('');
    const [expanded, setExpanded] = useState<string[]>([]);
    const groupsId = useId();
    const trigger = useRef<HTMLButtonElement>(null);
    const mounted = useRef(true);
    const actionSeq = useRef(0);
    useEffect(() => {
        mounted.current = true;
        return () => { mounted.current = false; };
    }, []);
    const nativeInstances = Array.isArray(native?.instances) ? native.instances : [];
    const running = library?.variants?.find(v => v.id === library.loaded);
    const version = library?.variants?.find(v => v.id === selected);
    const groups = library && library.mode !== 'real' ? pickerGroups(library) : [];   // real engine: its own models (installedNative) only
    const installedNative = pickerNativeModels(native?.installed?.models, native?.instances);
    const status = version ? pickerVersionState(version, library?.loaded ?? null) : null;
    const tooBig = !!version && library?.mode === 'real' && versionFit(version, hardware, contextTokens(engine?.beginner?.contextLength ?? '32K')).zone === 'too-big';
    const rawPct = version?.progress?.pct;
    const safePct = typeof rawPct === 'number' && Number.isFinite(rawPct) ? Math.min(100, Math.max(0, rawPct)) : 0;
    // Announce the stage, not every percent tick: keying on the stage mounts a fresh live region only when it changes.
    const switchStage = status?.busy ? tr(version?.progress?.stage ?? status.label) : '';
    async function apply() {
        if (!version || pending)
            return;
        const target = version;
        setPending(true);
        setError('');
        try {
            const success = await loadVariant(target.id);
            if (!mounted.current)
                return;
            if (!success)
                throw new Error('The version could not load. Try again when the engine is ready.');
            persistLastModel({ path: target.id, name: target.name, plePath: null, format: target.quant, loadedAt: new Date().toISOString() });
            selectRemoteModel(null);
            setSelected(null);
        }
        catch (e) {
            if (mounted.current)
                setError(plainFailureText(e instanceof Error ? e.message : String(e)).message);
        }
        finally {
            if (mounted.current)
                setPending(false);
        }
    }
    function activateNativeInstance(i: (typeof nativeInstances)[number]) {
        const seq = ++actionSeq.current;
        setError('');
        void nativeAction(`instances/${i.id}/default`).then(() => {
            if (!mounted.current || seq !== actionSeq.current) return;
            persistLastModel({ path: i.model, name: i.label, plePath: null, format: 'native', loadedAt: new Date().toISOString() });
            selectRemoteModel(null);
            setOpen(false);
        }).catch(e => {
            if (mounted.current && seq === actionSeq.current) setError(plainFailureText(e instanceof Error ? e.message : String(e)).message);
        });
    }
    function chooseVersion(v: ModelVariant) {
        setOpen(false);
        if (pickerVersionState(v, library?.loaded ?? null).running)
            selectRemoteModel(null);
        else {
            setSelected(v.id);
            setError('');
        }
    }
    function versionOption(v: ModelVariant) {
        const state = pickerVersionState(v, library?.loaded ?? null);
        return <button key={v.id} role="menuitemradio" disabled={streaming || state.busy} aria-checked={state.running && !apiModel} className="menu__item model-picker-option" onClick={() => chooseVersion(v)}>
      <span><strong>{tr(v.name)}</strong><span className="model-picker-spec"> · {tr(v.quant)} · {tr(safeDiskGb(v.diskGb))}</span></span>
      <span className="model-picker-state">{tr(state.label)}</span>
    </button>;
    }
    return <>
    <button ref={trigger} className="chat-model-badge chat-model-picker" aria-label={tr("Choose model: {0}", [apiModel?.name ?? (running?.local ? running.name : running?.family) ?? 'No model loaded'])} title={tr(apiModel ? `${connection?.name ?? ''} · ${apiModel.id}` : 'View and switch models')} disabled={!library && !providers} aria-haspopup="menu" aria-expanded={open} onClick={() => { setError(''); setOpen(v => !v); }}><Icon name={apiModel ? 'link' : modelFamilyIcon(running?.family ?? groups[0]?.family)} size={16}/><span>{tr(apiModel?.name ?? (running?.local ? running.name : running?.family) ?? groups[0]?.family ?? 'No model loaded')}</span><Icon name="chevron" size={12}/></button>
    {tr(open ? <FloatingMenu anchor={trigger.current} title={tr("Models")} width={380} onClose={() => { setOpen(false); setError(''); }}>
      {tr(nativeInstances.filter(i => i.status !== 'error').map(i => <button key={i.id} className="menu__item" role="menuitem" disabled={streaming || i.status !== 'ready'} onClick={() => activateNativeInstance(i)}><Icon name="models"/><span>{tr(i.label)}<small>{tr(formatGpus(i.gpus))}</small></span></button>))}<p className="model-picker-heading">{tr("Local models")}</p>
      {tr(installedNative.map(m => <button key={m.config || m.model} className="menu__item model-picker-option model-picker-api" role="menuitem" disabled={streaming} onClick={() => { setOpen(false); go('models'); }}><span><strong>{tr(pickerNativeName(m))}</strong><small>{tr(m.custom ? "Custom · Not loaded. Open Models to load it." : "Downloaded, not loaded. Open Models to load it.")}</small></span></button>))}
      {tr(!groups.length && !installedNative.length ? <p className="model-picker-empty">{tr("No local models downloaded yet.")}</p> : null)}
      {tr(groups.map(({ family, versions }, index) => {
                const main = versions[0];
                if (!main)
                    return null;
                const state = pickerVersionState(main, library?.loaded ?? null);
                const others = versions.slice(1), isExpanded = expanded.includes(family), id = `${groupsId}-${index}`;
                return <div key={family} role="group" aria-label={tr(family)} className="model-picker-group">
          <div className="model-picker-family-row">
            <button role="menuitemradio" disabled={streaming || state.busy} aria-checked={state.running && !apiModel} className="menu__item model-picker-family" onClick={() => chooseVersion(main)}>
              <Icon name={modelFamilyIcon(family)} size={20}/>
              <span className="model-picker-family-copy"><strong>{tr(family)}</strong><small><span>{tr(main.name)}</span><span>{tr(main.quant)} · {tr(safeDiskGb(main.diskGb))}</span></small></span>
              <span className="model-picker-state">{tr(state.running && !apiModel ? <Icon name="check" size={14}/> : null)}{tr(state.label)}</span>
            </button>
            {tr(others.length ? <button role="menuitem" className="menu__item model-picker-expand" aria-label={tr("Downloaded versions for {0}", [family])} aria-expanded={isExpanded} aria-controls={isExpanded ? id : undefined} onClick={() => setExpanded(current => isExpanded ? current.filter(f => f !== family) : [...current, family])}><Icon name="chevron" size={14}/></button> : null)}
          </div>
          {tr(isExpanded && others.length ? <div id={id} className="model-picker-versions">{tr(others.map(versionOption))}</div> : null)}
        </div>;
            }))}
      {tr(connections.map(c => <div key={c.id}><p className="model-picker-heading">{c.name}</p>{tr((Array.isArray(c.models) ? c.models : []).map(m => <button key={m.id} role="menuitemradio" disabled={streaming} aria-checked={remote?.connectionId === c.id && remote.modelId === m.id} className="menu__item model-picker-option model-picker-api" onClick={() => { selectRemoteModel({ connectionId: c.id, modelId: m.id }); setOpen(false); }}><span><strong>{m.name}</strong><small>{tr(m.id)}</small></span><span className="model-picker-state">{tr(remote?.connectionId === c.id && remote.modelId === m.id ? <Icon name="check" size={15}/> : 'API')}</span></button>))}</div>))}
      <button role="menuitem" className="menu__item model-picker-manage" onClick={() => { setOpen(false); setSettingsSection('Models'); go('settings'); }}><Icon name="plus" size={16}/>{tr("Manage API models")}</button>
      {tr(error ? <p className="small inline-error" role="alert">{tr(error)}</p> : null)}
    </FloatingMenu> : null)}
    <Dialog open={!!version} compact title={tr(status?.busy ? `${status.label} ${version?.name ?? ''}` : `Switch to ${version?.name ?? ''}?`)} onClose={() => !pending && setSelected(null)} actions={<><Btn disabled={pending} onClick={() => setSelected(null)}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={pending || status?.busy || !status?.installed || tooBig || !lifecycle.allowed} onClick={() => void apply()}>{tr(pending ? 'Working…' : status?.busy ? status.label : status?.action)}</Btn></>}>
      {tr(version ? <div className="stack stack--sm"><p><strong>{tr(version.family)}</strong><br /><span className="small muted">{tr(version.name)} · {tr(version.quant)} · {tr(safeDiskGb(version.diskGb))}</span></p>
        <p className="small">{tr("This switches the model version for all chats. Your conversations stay saved.")}</p>
        {tr(status?.busy ? <><Bar value={safePct} label={tr(version.progress?.stage ?? status.label)}/><span className="sr-only" role="status" aria-live="polite" key={switchStage}>{switchStage}</span></> : null)}
        {tr(tooBig ? <p className="small inline-error" role="alert">{tr("This version needs more memory at the current context. Choose a smaller version or reduce context in Engine.")}</p> : null)}
        {tr(!lifecycle.allowed ? <p className="small muted" role="status">{tr(lifecycle.reason)}</p> : null)}
        {tr(error || version.error ? <ErrorNotice message={error || version.error!}/> : null)}
      </div> : null)}
    </Dialog>
  </>;
}
