import { tr } from '../lib/i18n';
import { modelFamilyIcon } from '../lib/model-icons';
import { useEffect, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { DictationControl } from './DictationControl';
import { Rx7800XtContextRing, type OsProfileId } from './rx7800xt/Rx7800XtContextRing';
import { ModeDuotoneIcon } from './ModeDuotoneIcon';
import { Btn, Dialog, Icon, ErrorNotice, Slider, type IconName } from './ui';
import { MOD } from '../lib/commands';
import { CHAT_BUDGET_STEPS, formatThinkingBudget, pushToast, setChatDefaults, setChatPreferences, useStore } from '../lib/store';
import { artifactFromUrl, type PreviewArtifact } from '../lib/artifacts';
import type { ChatMode, Session } from '../lib/types';
import { attachChatPhoto } from '../lib/chat-photos';
import { uploadChatFile, FILE_ACCEPT } from '../lib/chat-attach-file';
import { useNative } from '../lib/native';
import { pictureStatus } from '../lib/pictures';
import { busyDropKind } from '../lib/busy-drop';
import { useImeKeys } from '../lib/ime-keys';
const modes: {
    value: ChatMode;
    icon: IconName;
    label: string;
    hint: string;
}[] = [
    { value: 'chat', icon: 'chat', label: 'Chat only', hint: 'Just talk — cannot read your files or run commands' },
    { value: 'manual', icon: 'shield', label: 'Ask first', hint: 'Asks your permission before running commands or editing files' },
    { value: 'plan', icon: 'search', label: 'Read only', hint: 'Reads files and plans steps without changing anything' },
    { value: 'bypass', icon: 'bolt', label: 'Auto', hint: 'Reads, edits files, and runs commands automatically' },
];
const efforts = ['Off', 'Low', 'Medium', 'High', 'Max'];
const hy4Efforts = ['Off', 'High', 'Max'];
const textTypes = /\.(txt|md|markdown|csv|tsx?|jsx?|py|json|css|rs|go|sh|html?|ya?ml|toml|xml|log)$/i;
const photoTypes = /\.(png|jpe?g|webp|gif|svg)$/i;
function previewId(): string {
    return typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `preview_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}
export function ComposerControls({ session, onPreview, onAttach, onAttachFile, onError, onSlash, streaming, draft, onDraft }: {
    draft: string;
    onDraft: (text: string) => void;
    session: Session | null;
    onPreview: (a: PreviewArtifact) => void;
    streaming: boolean;
    onAttach: (name: string, text: string) => void;
    onAttachFile?: (file: { name: string; kind: 'pdf' }) => void;
    onError: (error: string) => void;
    onSlash: () => void;
}) {
    const remoteModel = useStore(s => s.remoteModel);
    const hardwarePlatform = useStore(s => s.hardware?.host?.platform);
    const defaultMode = useStore(s => s.chatDefaults.mode);
    const native = useNative();
    const ime = useImeKeys();
    const nativeModel = native?.instances?.find(i => i.id === native.defaultId);
    const [toolsOpen, setToolsOpen] = useState(false);
    const library = useStore(s => s.library);
    const loaded = library?.variants?.find(v => v.id === library.loaded);
    const remote = useStore(s => s.remoteModel), providers = useStore(s => s.providers);
    const apiModel = providers?.connections?.find(c => c.id === remote?.connectionId)?.models?.find(m => m.id === remote?.modelId);
    const [menu, setMenu] = useState(false), [preferences, setPreferences] = useState<'mode' | 'thinking' | null>(null), [reading, setReading] = useState(false);
    const [budgetExpanded, setBudgetExpanded] = useState(false);
    const mountedRef = useRef(true);
    useEffect(() => {
        mountedRef.current = true;
        return () => { mountedRef.current = false; };
    }, []);

    // The mode menu prints 1–3 beside its rows. They were decoration: make those
    // keys pick the mode while the menu is open, and leave modified keys to the app.
    useEffect(() => {
        if (preferences !== 'mode')
            return;
        const onKey = (event: KeyboardEvent) => {
            if (event.isComposing || event.keyCode === 229 || event.key === 'Process' || event.metaKey || event.ctrlKey || event.altKey)
                return;
            const option = modes[Number(event.key) - 1];
            if (!option)
                return;
            event.preventDefault();
            setChatPreferences(session?.id, { mode: option.value });
            setChatDefaults({ mode: option.value });
            setPreferences(null);
        };
        window.addEventListener('keydown', onKey);
        return () => window.removeEventListener('keydown', onKey);
    }, [preferences, session?.id]);
    const [urlOpen, setUrlOpen] = useState(false), [url, setUrl] = useState(''), [error, setError] = useState('');
    const files = useRef<HTMLInputElement>(null), folder = useRef<HTMLInputElement>(null), previewFile = useRef<HTMLInputElement>(null);
    const trigger = useRef<HTMLButtonElement>(null), modeTrigger = useRef<HTMLButtonElement>(null), thinkingTrigger = useRef<HTMLButtonElement>(null);
    const attachLatest = useRef(onAttach);
    attachLatest.current = onAttach;
    const addFilesLatest = useRef<(files: File[]) => Promise<void>>(async () => { });
    // A model on an API takes a reasoning effort when its provider says it can think (OpenRouter's model list); otherwise the provider decides.
    const apiOnlyDefault = !!apiModel && apiModel.thinks !== true;
    const pictures = pictureStatus(native, remoteModel, providers);
    const isHy4Active = (!remoteModel && !!nativeModel && (nativeModel.arch === 'hy4flash' || /^hy4-flash/i.test(nativeModel.model) || /^hy4-flash/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^hy4-flash/i.test(apiModel.id));
    const isInklingActive = (!remoteModel && !!nativeModel && (nativeModel.arch === 'inkling2_loop' || /^inkling-2-mini/i.test(nativeModel.model) || /^inkling-2-mini/i.test(nativeModel.apiModelId ?? ''))) || (!!apiModel && /^inkling-2-mini/i.test(apiModel.id));   // Inkling's default level is Low (0.2.21)
    const activeEfforts = isHy4Active ? hy4Efforts : efforts;
    const mode = modes.find(m => m.value === (session?.preferences?.mode ?? defaultMode)) ?? modes.find(m => m.value === 'manual') ?? modes[0];
    const effort = activeEfforts.includes(session?.preferences?.thinking ?? '') ? session!.preferences!.thinking! : (isHy4Active ? 'High' : isInklingActive ? 'Low' : 'Medium');
    const budget = session?.preferences?.thinkingBudget ?? 0;
    const tokensIn = typeof session?.tokensIn === 'number' && Number.isFinite(session.tokensIn) ? session.tokensIn : 0;
    const tokensOut = typeof session?.tokensOut === 'number' && Number.isFinite(session.tokensOut) ? session.tokensOut : 0;
    const usedTokens = Math.max(0, tokensIn + tokensOut);
    const promptTokens = draft ? Math.ceil(draft.length / 4) : 0;
    const defaultOsProfile: OsProfileId = hardwarePlatform === 'win32'
        ? 'windows_11_wddm'
        : 'ubuntu_2404_display';
    const shortcut = MOD === '⌘' ? '⌘⇧A' : 'Ctrl+Shift+A';
    function submitUrl() {
        const trimmed = url.trim();
        if (!trimmed)
            return;
        const a = artifactFromUrl(trimmed);
        if (!a || !/^https?:\/\//i.test(trimmed)) {
            setError('Enter a full http:// or https:// address.');
            return;
        }
        onPreview(a);
        setUrlOpen(false);
        setUrl('');
    }
    async function openFile(selected: File | undefined) {
        if (!selected)
            return;
        if (selected.size > 20 * 1024 * 1024) {
            onError('Choose a file smaller than 20 MB.');
            return;
        }
        const isPdf = /\.pdf$/i.test(selected.name), isImage = photoTypes.test(selected.name), isTable = /\.csv$/i.test(selected.name), isCode = /\.(tsx?|jsx?|py|json|css|rs|go|sh)$/i.test(selected.name), isHtml = /\.html?$/i.test(selected.name);
        try {
            const payload = isPdf || isImage ? { url: URL.createObjectURL(selected) } : { content: await selected.text() };
            if (!mountedRef.current)
                return;
            onPreview({ id: previewId(), kind: isPdf ? 'pdf' : isImage ? 'image' : isTable ? 'table' : isCode ? 'code' : isHtml ? 'website' : 'markdown', title: selected.name, ...payload });
        }
        catch {
            if (mountedRef.current)
                onError('Could not read the file.');
        }
    }
    async function addFiles(selected: File[], directory = false) {
        if (!selected.length)
            return;
        setReading(true);
        onError('');
        const texts: string[] = [];
        let bytes = 0;
        let skipped = 0;
        try {
            for (const file of selected.slice(0, 64)) {
                if (!mountedRef.current)
                    return;
                const path = file.webkitRelativePath || file.name;
                if (directory && /(^|\/)(node_modules|\.git|\.strata)(\/|$)/.test(path)) {
                    skipped++;
                    continue;
                }
                if (!directory && photoTypes.test(file.name) && pictures.ok) {
                    await attachChatPhoto(file, session?.id);
                    continue;
                }
                if (!directory && session?.id && /\.pdf$/i.test(file.name) && file.size <= 12 * 1024 * 1024) {
                    // A PDF goes to the chat's folder and is named in the next message; "Open a file" still previews it.
                    const saved = await uploadChatFile(file, session.id);
                    if (!mountedRef.current)
                        return;
                    if (onAttachFile)
                        onAttachFile({ name: saved.name, kind: 'pdf' });
                    else
                        pushToast('success', 'PDF added', `${saved.name} is in this chat. Ask about it in your next message.`);
                    continue;
                }
                if (!directory && (photoTypes.test(file.name) || /\.pdf$/i.test(file.name))) {
                    await openFile(file);
                    if (!mountedRef.current)
                        return;
                    if (photoTypes.test(file.name))
                        onError(`${pictures.ok ? '' : tr(pictures.message)} ${tr('It is open in preview.')}`);
                    continue;
                }
                if (!textTypes.test(file.name) || bytes + file.size > 256 * 1024) {
                    skipped++;
                    continue;
                }
                const text = await file.text();
                if (!mountedRef.current)
                    return;
                if (text.includes('\u0000')) {
                    skipped++;
                    continue;
                }
                bytes += file.size;
                texts.push(`File: ${path}\n\n${text}`);
            }
            if (!mountedRef.current)
                return;
            if (texts.length)
                attachLatest.current(directory ? (selected[0]?.webkitRelativePath?.split('/')[0] || 'Folder') : selected.filter(f => textTypes.test(f.name)).map(f => f.name).join(', '), texts.join('\n\n'));
            skipped += Math.max(0, selected.length - 64);
            if (skipped)
                onError(`${skipped} file${skipped === 1 ? ' was' : 's were'} skipped. Add up to 64 text files, with 256 KB of text in total. Photos and PDFs can be opened separately.`);
        }
        catch {
            if (mountedRef.current)
                onError('Some files could not be read. Try adding them separately.');
        }
        finally {
            if (mountedRef.current)
                setReading(false);
        }
    }
    addFilesLatest.current = files => addFiles(files);
    useEffect(() => {
        folder.current?.setAttribute('webkitdirectory', '');
        const key = (e: KeyboardEvent) => {
            if (e.isComposing || e.keyCode === 229 || e.key === 'Process') return;
            if (!e.defaultPrevented && (e.metaKey || e.ctrlKey) && e.shiftKey && !e.altKey && e.key.toLowerCase() === 'a' && !document.querySelector('.dialog-layer') && !streaming && !reading) {
                e.preventDefault();
                files.current?.click();
            }
        };
        const website = () => { setUrlOpen(true); setError(''); };
        const preview = () => previewFile.current?.click();
        const dropped = (e: Event) => {
            const detail = (e as CustomEvent<File[]>).detail;
            const incoming = Array.isArray(detail) ? detail : [];
            if (!streaming && !reading) { void addFilesLatest.current(incoming); return; }
            // #5960: not taken while an answer is written or a file is read; it used to vanish without a word.
            const kind = busyDropKind(incoming);
            if (kind === 'picture') pushToast('warn', tr('Picture not added'), tr('Strata is still busy with this chat. Add the picture again when it is done.'));
            else if (kind === 'file') pushToast('warn', tr('The file was not added'), tr('Try dropping it again.'));
        };
        window.addEventListener('strata:drop-files', dropped);
        window.addEventListener('keydown', key);
        window.addEventListener('strata:open-website', website);
        window.addEventListener('strata:open-preview', preview);
        return () => { window.removeEventListener('strata:drop-files', dropped); window.removeEventListener('keydown', key); window.removeEventListener('strata:open-website', website); window.removeEventListener('strata:open-preview', preview); };
    }, [streaming, reading]);
    return <>
    <Dialog open={toolsOpen} compact title={tr("Enable connected tools?")} onClose={() => setToolsOpen(false)} actions={<><Btn onClick={() => setToolsOpen(false)}>{tr("Keep tools off")}</Btn><Btn variant="primary" onClick={() => { setChatPreferences(session?.id, mode.value === 'chat' || mode.value === 'plan' ? { useTools: true, mode: 'manual' } : { useTools: true }); setToolsOpen(false); }}>{tr("Enable tools")}</Btn></>}><p>{tr("Connected servers can act on the resources you configured. Calls run automatically when the model chooses them, and their results appear in chat.")}</p><p className="small muted">{tr(mode.value === 'chat' || mode.value === 'plan' ? "This switches this conversation to Ask first mode. Servers:" : "Uses your current conversation mode. Servers:")}{' '}{tr((nativeModel?.metrics?.mcp?.servers ?? []).map((s: any) => s.name).join(', '))}.</p></Dialog>
    <input ref={files} type="file" multiple hidden accept={FILE_ACCEPT} onChange={e => { void addFiles(Array.from(e.target.files ?? [])); e.target.value = ''; }}/>
    <input ref={folder} type="file" multiple hidden onChange={e => { void addFiles(Array.from(e.target.files ?? []), true); e.target.value = ''; }}/>
    <input ref={previewFile} type="file" hidden onChange={e => { void openFile(e.target.files?.[0]); e.target.value = ''; }}/>
    <button ref={trigger} className="composer-add" aria-label={tr("Add or open")} title={tr("Add or open")} disabled={reading || streaming} aria-haspopup="menu" aria-expanded={menu} onClick={() => { setPreferences(null); setMenu(v => !v); }}><Icon name="plus" size={20}/></button>
    {<button ref={thinkingTrigger} className="composer-choice composer-effort" disabled={apiOnlyDefault} title={tr(apiOnlyDefault ? "Reasoning uses the API provider’s defaults." : undefined)} aria-label={tr("Reasoning effort: {0}", [apiOnlyDefault ? tr('Provider default') : effort])} aria-haspopup="dialog" aria-expanded={preferences === 'thinking'} onClick={() => { setMenu(false); if (preferences !== 'thinking') setBudgetExpanded(budget !== 0); setPreferences(v => v === 'thinking' ? null : 'thinking'); }}><Icon name="thinking" size={15}/><span>{tr(apiOnlyDefault ? 'Default' : effort)}</span><Icon name="chevron" size={12}/></button>}
    <button ref={modeTrigger} className="composer-choice composer-mode" aria-label={tr("Mode: {0}", [tr(mode.label)])} aria-haspopup="menu" aria-expanded={preferences === 'mode'} onClick={() => { setMenu(false); setPreferences(v => v === 'mode' ? null : 'mode'); }}><ModeDuotoneIcon mode={mode.value} size={15}/><span>{tr(mode.label)}</span><Icon name="chevron" size={12}/></button>
    <span className="spacer"/>
    {tr(!remoteModel && nativeModel?.metrics?.mcp?.servers?.length ? <button className="composer-choice" aria-label={tr("Use connected MCP tools")} aria-pressed={session?.preferences?.useTools === true} onClick={() => session?.preferences?.useTools ? setChatPreferences(session.id, { useTools: false }) : setToolsOpen(true)}><Icon name="skills" size={16}/>{tr("Tools")}{tr(session?.preferences?.useTools ? ' on' : '')}</button> : null)}
    <DictationControl draft={draft} onDraft={onDraft} sessionId={session?.id} disabled={streaming}/>
    {!remoteModel && (
      <Rx7800XtContextRing
        usedTokens={usedTokens}
        promptText={draft}
        promptTokens={promptTokens}
        osProfile={defaultOsProfile}
        overrides={session?.preferences?.rx7800xtOverrides ?? null}
        onOverridesChange={next => setChatPreferences(session?.id, { rx7800xtOverrides: next })}
      />
    )}
    {tr(menu ? <FloatingMenu anchor={trigger.current} title={tr("Add or open")} width={292} onClose={() => setMenu(false)}>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); files.current?.click(); }}><Icon name="attach"/><span>{tr("Add files or photos")}</span><kbd className="menu-shortcut">{tr(shortcut)}</kbd></button>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); folder.current?.click(); }}><Icon name="folder-plus"/>{tr("Add folder")}</button>
      <button role="menuitem" className="menu__item" onClick={() => { setMenu(false); onSlash(); }}><span className="slash-command-icon" aria-hidden="true">/</span>{tr("Slash commands")}</button>
    </FloatingMenu> : null)}
    {tr(preferences ? <FloatingMenu anchor={preferences === 'mode' ? modeTrigger.current : thinkingTrigger.current} title={tr(preferences === 'mode' ? 'Mode' : 'Reasoning effort')} width={preferences === 'mode' ? 364 : 280} interactive={preferences === 'thinking'} onClose={() => setPreferences(null)}>
      {tr(preferences === 'mode' ? <>{tr(modes.map((option, index) => <button key={option.value} role="menuitemradio" aria-checked={mode.value === option.value} className="menu__item composer-mode-option" onClick={() => { setChatPreferences(session?.id, { mode: option.value }); setChatDefaults({ mode: option.value }); setPreferences(null); }}><span className="composer-mode-icon" aria-hidden="true"><ModeDuotoneIcon mode={option.value} size={21}/></span><span className="composer-mode-copy"><strong>{tr(option.label)}</strong><small>{tr(option.hint)}</small></span>{tr(mode.value === option.value ? <Icon name="check" size={16} className="composer-mode-check"/> : null)}<kbd className="menu-shortcut">{tr(index + 1)}</kbd></button>))}</> : <><div className="reasoning-menu-model"><Icon name={apiModel ? 'link' : modelFamilyIcon(loaded?.family ?? nativeModel?.label)} size={18}/><strong>{tr(apiModel?.name ?? (nativeModel && nativeModel.status === 'ready' ? nativeModel.label : null) ?? loaded?.family ?? 'No model loaded')}</strong></div><p className="composer-menu-heading">{tr("Reasoning effort")}</p><Slider value={Math.max(0, activeEfforts.indexOf(effort))} steps={activeEfforts.map((_, index) => index)} formatValue={index => activeEfforts[index] ?? effort} ariaLabel="Reasoning effort" disabled={apiOnlyDefault} onChange={index => { const option = activeEfforts[index]; if (option) setChatPreferences(session?.id, { thinking: option }); }}/><div className="composer-slider-endpoints" aria-hidden="true"><span>{tr(activeEfforts[0])}</span><span>{tr(activeEfforts[activeEfforts.length - 1])}</span></div>{tr(apiModel ? null : <details className="disclosure" open={budgetExpanded} onToggle={e => setBudgetExpanded(e.currentTarget.open)}><summary className="composer-menu-heading">{tr("Token limit")}</summary><Slider value={budget} steps={CHAT_BUDGET_STEPS} formatValue={formatThinkingBudget} ariaLabel="Token limit" disabled={effort === 'Off'} onChange={value => setChatPreferences(session?.id, { thinkingBudget: value })}/></details>)}</>)}
    </FloatingMenu> : null)}

    <Dialog open={urlOpen} title={tr("Open a website")} onClose={() => setUrlOpen(false)} actions={<><Btn onClick={() => setUrlOpen(false)}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={!url.trim()} onClick={submitUrl}>{tr("Open preview")}</Btn></>}><div className="form-stack"><label className="input-field"><span>{tr("Website address")}</span><input className="st-input" type="url" aria-invalid={!!error} value={url} onChange={e => { setUrl(e.target.value); setError(''); }} {...ime.events} onKeyDown={e => {
                if (ime.owns(e) || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process') {
                    if (e.key === 'Enter' || e.key === 'Escape') {
                        e.preventDefault();
                        e.stopPropagation();
                    }
                    return;
                }
                if (e.key === 'Enter') {
                    e.preventDefault();
                    submitUrl();
                }
            }} placeholder={tr("https://example.com")}/></label>{tr(error ? <ErrorNotice message={error}/> : null)}</div></Dialog>
  </>;
}
