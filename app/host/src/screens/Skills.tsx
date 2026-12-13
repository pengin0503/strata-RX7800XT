import { tr } from '../lib/i18n';
/** Quiet skill rows; all editing lives in one focused dialog. */
import { useEffect, useRef, useState } from 'react';
import type { KeyboardEvent } from 'react';
import { Btn, Dialog, Empty, Icon, IconBtn, Select, ErrorNotice } from '../components/ui';
import { Screen } from '../components/layout';
import { api } from '../lib/client';
import { pageIsOnThisComputer, postWithFolderFallback } from '../lib/folder-pick';
import { useImeKeys } from '../lib/ime-keys';
import { deleteSkill, editSkill, loadSkills, toggleSkill, useStore } from '../lib/store';
import type { Skill } from '../lib/types';
export function SkillsScreen() {
    const skills = useStore(s => s.skills) ?? [];
    const workspaces = useStore(s => s.workspaces) ?? [];
    const workspace = useStore(s => s.activeWorkspace);
    const [query, setQuery] = useState('');
    const [pending, setPending] = useState<string | null>(null);
    const [error, setError] = useState('');
    const [tab, setTab] = useState<'details' | 'instructions'>('details');
    const [editing, setEditing] = useState<Skill | null>(null);
    const [confirmDelete, setConfirmDelete] = useState<Skill | null>(null);
    const [triggers, setTriggers] = useState('');
    const ime = useImeKeys();
    const mountedRef = useRef(true);
    const pendingRef = useRef(false);
    useEffect(() => {
        mountedRef.current = true;
        return () => { mountedRef.current = false; };
    }, []);
    const guardImeKeyDown = (e: KeyboardEvent<HTMLInputElement | HTMLTextAreaElement>) => {
        if (ime.owns(e) || e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process') {
            if (e.key === 'Escape' || e.key === 'Enter')
                e.stopPropagation();
            return;
        }
    };
    const normalizedQuery = (query ?? '').toLowerCase();
    const visible = skills.filter(s => {
        const name = s.name ?? '';
        const desc = s.description ?? '';
        return `${s.source === 'bundled' ? tr(name) : name} ${s.source === 'bundled' ? tr(desc) : desc} ${(s.triggers ?? []).join(' ')}`.toLowerCase().includes(normalizedQuery);
    });
    async function action(id: string, fn: () => Promise<void>) {
        if (pendingRef.current)
            return;
        pendingRef.current = true;
        setPending(id || '__new__');
        setError('');
        try {
            await fn();
        }
        catch (e) {
            if (mountedRef.current)
                setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            pendingRef.current = false;
            if (mountedRef.current)
                setPending(null);
        }
    }
    async function add() {
        // The folder window opens on the computer that runs Strata. From a page on another computer there is nothing to see, so say so instead of waiting.
        if (!pageIsOnThisComputer(window.location.hostname))
            throw new Error(tr("Adding a skill opens a folder window on the computer that runs Strata. Open Strata on that computer to add one."));
        const result = await postWithFolderFallback<{
            cancelled?: boolean;
            added?: string;
        }>('/api/skills/add') as {
            cancelled?: boolean;
            added?: string;
        };
        if (!result?.cancelled)
            await loadSkills();
    }
    /** A skill written here: a name, what it is for, and the instructions. Saved as a folder the assistant reads; it is there for the next message. */
    function openNew() { setTab('details'); setEditing({ id: '', name: '', description: '', body: '', triggers: [], enabled: true, source: 'created', onlyIn: null, sizeKb: 0, useCount: 0, lastUsedAt: null } as unknown as Skill); setTriggers(''); setError(''); }
    function openEditor(skill: Skill) { setTab('details'); setEditing({ ...skill }); setTriggers((skill.triggers ?? []).join(', ')); setError(''); }
    function closeEditor() {
        if (!pending && !pendingRef.current) {
            setEditing(null);
            setError('');
        }
    }
    async function save() {
        if (!editing)
            return;
        const name = (editing.name ?? '').trim();
        const description = (editing.description ?? '').trim();
        const body = editing.body ?? '';
        const parsedTriggers = triggers.split(',').map(t => t.trim()).filter(Boolean);
        if (!editing.id) {
            await api.post('/api/skills', {
                name,
                description,
                body,
                enabled: editing.enabled,
                triggers: parsedTriggers,
                onlyIn: editing.onlyIn ?? null,
            });
            await loadSkills();
            if (mountedRef.current)
                setEditing(null);
            return;
        }
        await editSkill(editing.id, { name, description, body, triggers: parsedTriggers, enabled: editing.enabled, onlyIn: editing.onlyIn ?? null });
        if (mountedRef.current)
            setEditing(null);
    }
    return <Screen title={tr("Skills")} titleDetail={tr("Manage your skills library")} actions={<><Btn icon="plus" variant="primary" disabled={!!pending} onClick={openNew}>{tr("New skill")}</Btn><Btn icon="folder-plus" disabled={!!pending} onClick={() => void action('add', add)}>{tr("Add skill")}</Btn><input className="st-input skills-header-search" type="search" aria-label={tr("Search skills")} placeholder={tr("Search skills…")} value={query} {...ime.events} onKeyDown={guardImeKeyDown} onChange={e => setQuery(e.target.value)}/><IconBtn name="refresh" title={tr("Refresh skills")} disabled={!!pending} onClick={() => void action('refresh', loadSkills)}/></>}>
    <div className="skills-page">{tr(error && !editing ? <ErrorNotice message={error} action={tr("Retry")} onRetry={() => void action('refresh', loadSkills)} onDismiss={() => setError('')}/> : null)}
      {tr((['bundled', 'added'] as const).map(group => { const rows = visible.filter(s => group === 'bundled' ? s.source === 'bundled' : s.source !== 'bundled'); return rows.length ? <section className="skill-group" aria-label={tr(group === 'bundled' ? 'Built-in skills' : 'Added skills')} key={group}>{tr(group === 'added' ? <h3 className="h4">{tr("Added skills")}</h3> : null)}<div>{tr(rows.map(s => <article className="skill-row" key={s.id} data-disabled={!s.enabled || undefined}><span className="skill-symbol"><Icon name="skills" size={26}/></span><div className="skill-copy"><h3 className="h4">{s.source === 'bundled' ? tr(s.name ?? '') : (s.name ?? '')}</h3><p className="small muted">{s.source === 'bundled' ? tr(s.description ?? '') : (s.description ?? '')}</p>{tr(s.onlyIn ? <span className="xs muted">{tr(s.onlyIn === workspace ? 'This workspace' : `Only in ${workspaces.find(w => w.id === s.onlyIn)?.name ?? 'another workspace'}`)}</span> : null)}</div><div className="skill-row-actions"><IconBtn name="pencil" title={tr("Edit {0}", [s.name ?? ''])} disabled={!!pending} onClick={() => openEditor(s)}/><IconBtn name="trash" title={tr("Delete {0}", [s.name ?? ''])} disabled={!!pending} onClick={() => setConfirmDelete(s)}/><button type="button" className="st-toggle" role="switch" aria-checked={s.enabled} aria-label={tr("Enable {0}", [s.name ?? ''])} disabled={!!pending} onClick={() => void action(s.id, () => toggleSkill(s.id, !s.enabled))}/></div></article>))}</div></section> : null; }))}
      {tr(!visible.length ? <Empty icon="skills" title={tr(skills.length ? 'No matching skills' : 'No skills yet')} body={skills.length ? 'Try another search.' : 'Write a new skill or add a folder containing SKILL.md.'} action={tr(skills.length ? <Btn onClick={() => setQuery('')}>{tr('Clear search')}</Btn> : <><Btn variant="primary" onClick={openNew}>{tr('New skill')}</Btn><Btn onClick={() => void action('add', add)}>{tr('Add skill')}</Btn></>)}/> : null)}
      
    </div>
    <Dialog open={!!confirmDelete} compact title={tr("Delete skill?")} onClose={() => { if (!pending && !pendingRef.current) setConfirmDelete(null); }} actions={<><Btn disabled={!!pending} onClick={() => setConfirmDelete(null)}>{tr("Cancel")}</Btn><Btn variant="danger" disabled={!!pending} onClick={() => { if (!confirmDelete) return; const target = confirmDelete; void action(target.id, async () => { await deleteSkill(target.id); if (mountedRef.current) setConfirmDelete(null); }); }}>{tr(pending === confirmDelete?.id ? 'Deleting…' : 'Delete skill')}</Btn></>}>
      <p>{confirmDelete?.source === 'bundled' ? tr('Remove "{0}" from your library?', [tr(confirmDelete.name ?? '')]) : tr('Remove "{0}" from your library? A backup copy is kept in skills-removed.', [confirmDelete?.name ?? ''])}</p>
    </Dialog>
    <Dialog open={!!editing} title={tr(editing && !editing.id ? 'New skill' : 'Edit skill')} onClose={closeEditor} actions={<>{editing && (!(editing.name ?? '').trim() || !(editing.body ?? '').trim()) ? <span className="xs muted" style={{ marginRight: 'auto' }}>{tr("Add a name and instructions to save.")}</span> : null}<Btn disabled={!!pending} onClick={closeEditor}>{tr("Cancel")}</Btn><Btn variant="primary" disabled={!!pending || !(editing?.name ?? '').trim() || !(editing?.body ?? '').trim()} onClick={() => { if (!editing) return; void action(editing.id || '__new__', save); }}>{tr(pending ? 'Saving…' : editing && !editing.id ? 'Save skill' : 'Save changes')}</Btn></>}>
      {tr(editing ? <><div className="editor-tabs" role="tablist" aria-label={tr("Skill editor sections")}>{tr((['details', 'instructions'] as const).map(t => <button type="button" key={t} id={`skill-tab-${t}`} role="tab" aria-selected={tab === t} aria-controls={`skill-panel-${t}`} tabIndex={tab === t ? 0 : -1} onClick={() => setTab(t)} onKeyDown={e => {
                    if (e.nativeEvent.isComposing || e.nativeEvent.keyCode === 229 || e.keyCode === 229 || e.key === 'Process')
                        return;
                    if (['ArrowLeft', 'ArrowRight'].includes(e.key)) {
                        e.preventDefault();
                        const next = tab === 'details' ? 'instructions' : 'details';
                        setTab(next);
                        document.getElementById(`skill-tab-${next}`)?.focus();
                    }
                }}>{tr(t === 'details' ? 'Details' : 'Instructions')}</button>))}</div><div className="form-stack settings-tab-panel" role="tabpanel" id={`skill-panel-${tab}`} aria-labelledby={`skill-tab-${tab}`}>
      {tr(tab === 'details' ? <><div className="skill-detail-grid skill-detail-grid--name"><label className="input-field"><span>{tr("Name")}</span><input className="st-input" maxLength={120} value={editing.name ?? ''} {...ime.events} onKeyDown={guardImeKeyDown} onChange={e => setEditing({ ...editing, name: e.target.value })}/></label><div className="input-field skill-enable-field"><span>{tr("Enabled")}</span><button type="button" className="st-toggle" role="switch" aria-label={tr("Skill enabled")} aria-checked={editing.enabled} onClick={() => setEditing({ ...editing, enabled: !editing.enabled })}/></div></div><label className="input-field"><span>{tr("Description")}</span><textarea className="st-input skill-desc-input" rows={2} maxLength={500} value={editing.description ?? ''} {...ime.events} onKeyDown={guardImeKeyDown} onChange={e => setEditing({ ...editing, description: e.target.value })}/></label>
        <div className="skill-detail-grid"><div className="input-field"><span id="skill-scope-label">{tr("Available in")}</span><Select ariaLabel={tr("Skill workspace scope")} value={editing.onlyIn ?? 'all'} options={[{ value: 'all', label: 'All workspaces' }, ...workspaces.map(w => ({ value: w.id, label: w.name }))]} onChange={value => setEditing({ ...editing, onlyIn: value === 'all' ? null : value })}/></div>
        <label className="input-field"><span>{tr("Trigger phrases")}</span><textarea className="st-input skill-triggers-input" rows={2} value={triggers} {...ime.events} onKeyDown={guardImeKeyDown} onChange={e => setTriggers(e.target.value)} placeholder={tr("review this, check my code")}/><small className="muted">{tr("Separate phrases with commas.")}</small></label></div>
        </> : <label className="input-field"><span className="sr-only">{tr("Instructions")}</span><textarea className="st-input skill-instructions" rows={10} maxLength={64000} value={editing.body ?? ''} {...ime.events} onKeyDown={guardImeKeyDown} onChange={e => setEditing({ ...editing, body: e.target.value })}/></label>)}
        {tr(editing.id ? <p className="xs muted">{tr("Changes are saved in Strata. The original skill file stays intact.")}</p> : null)}{tr(error ? <ErrorNotice message={error} action={tr("Retry")} onRetry={() => void action('refresh', loadSkills)} onDismiss={() => setError('')}/> : null)}</div></> : null)}
    </Dialog>
  </Screen>;
}
