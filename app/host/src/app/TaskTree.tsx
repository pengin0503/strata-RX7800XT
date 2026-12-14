import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { Btn, Dialog, Icon, IconBtn } from '../components/ui';
import { api } from '../lib/client';
import { navigate, href, useLocation } from '../lib/router';
import { blankTask, type Task } from '../lib/tasks';
import { TaskEditor } from '../components/TaskEditor';
import { pushToast, setNavOpen } from '../lib/store';
import { useBoard } from '../lib/use-board';
type TaskLeaf = Task & {
    id: string;
};
export function TaskTree({ collapsed }: {
    collapsed: boolean;
}) {
    const [editor, setEditor] = useState<Task | null>(null);
    const location = useLocation();
    const { board } = useBoard();
    const [storedOpen, setStoredOpen] = useState<string | null>(() => {
        try {
            return localStorage.getItem('strata.tasks-open');
        }
        catch {
            return null;
        }
    });
    const [tasks, setTasks] = useState<TaskLeaf[]>([]), [remove, setRemove] = useState<TaskLeaf | null>(null), [error, setError] = useState(''), [busy, setBusy] = useState(false);
    const open = storedOpen === 'true' ? true : storedOpen === 'false' ? false : tasks.length > 0;
    const [leaving, setLeaving] = useState<string | null>(null);
    const mountedRef = useRef(true);
    const leavingRef = useRef<string | null>(null), animationTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
    const lastTasksSigRef = useRef('');
    useEffect(() => {
        mountedRef.current = true;
        let alive = true;
        let controller: AbortController | null = null;
        const refresh = () => {
            if (!alive || (typeof document !== 'undefined' && document.visibilityState === 'hidden'))
                return;
            controller?.abort();
            const next = new AbortController();
            controller = next;
            void api.get<{
                tasks: TaskLeaf[];
            }>('/api/tasks', next.signal).then(r => {
                if (alive && mountedRef.current && !next.signal.aborted && !leavingRef.current) {
                    const filtered = Array.isArray(r?.tasks) ? r.tasks.filter(t => t && !t.archived) : [];
                    const sig = JSON.stringify(filtered);
                    if (sig !== lastTasksSigRef.current) {
                        lastTasksSigRef.current = sig;
                        setTasks(filtered);
                    }
                    setError('');
                }
            }).catch(e => {
                if (!alive || !mountedRef.current || next.signal.aborted || (e instanceof Error && e.name === 'AbortError'))
                    return;
                setError(e instanceof Error ? e.message : String(e));
            });
        };
        const onVisible = () => {
            if (typeof document !== 'undefined' && document.visibilityState === 'visible')
                refresh();
        };
        refresh();
        const timer = setInterval(refresh, 5000);
        window.addEventListener('strata:tasks', refresh);
        if (typeof document !== 'undefined')
            document.addEventListener('visibilitychange', onVisible);
        return () => {
            alive = false;
            mountedRef.current = false;
            leavingRef.current = null;
            controller?.abort();
            clearInterval(timer);
            if (animationTimer.current) {
                clearTimeout(animationTimer.current);
                animationTimer.current = null;
            }
            window.removeEventListener('strata:tasks', refresh);
            if (typeof document !== 'undefined')
                document.removeEventListener('visibilitychange', onVisible);
        };
    }, []);
    async function deleteTask() {
        if (!remove || busy)
            return;
        const task = remove;
        setBusy(true);
        setError('');
        try {
            await api.patch(`/api/tasks/${encodeURIComponent(task.id)}`, { archived: true, enabled: false });
            if (!mountedRef.current)
                return;
            leavingRef.current = task.id;
            setLeaving(task.id);
            setRemove(null);
            pushToast('success', 'Task removed');
            if (location.param === task.id)
                navigate('tasks');
            if (animationTimer.current)
                clearTimeout(animationTimer.current);
            animationTimer.current = setTimeout(() => {
                animationTimer.current = null;
                leavingRef.current = null;
                if (!mountedRef.current)
                    return;
                lastTasksSigRef.current = '';
                setTasks(ts => ts.filter(t => t.id !== task.id));
                setLeaving(null);
                window.dispatchEvent(new Event('strata:tasks'));
            }, 240);
        }
        catch (e) {
            if (mountedRef.current)
                setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (mountedRef.current)
                setBusy(false);
        }
    }
    // A dialog opened from the narrow-window menu closes the menu first (QA F03: the form opened behind it and the keyboard stayed there). The dialogs
    // live here, so they stay mounted while the menu is closed.
    const dialogs = <>
    {editor ? <TaskEditor task={editor} onClose={() => setEditor(null)}/> : null}
    <Dialog open={!!remove} compact title={tr("Remove this task?")} onClose={() => !busy && setRemove(null)} actions={<><Btn disabled={busy} onClick={() => setRemove(null)}>{tr("Keep task")}</Btn><Btn variant="danger" disabled={busy} onClick={() => void deleteTask()}>{tr(busy ? 'Removing…' : 'Remove task')}</Btn></>}><div className="stack stack--sm"><p><strong>“{remove?.title}”</strong>{tr(" will stop running and be removed.")}</p></div>{error ? <p className="inline-error" role="alert">{tr(error)}</p> : null}</Dialog>
  </>;
    if (collapsed)
        return dialogs;
    return <section className="task-tree" aria-label={tr("Scheduled tasks")}>
    <div className="ws__head"><button className="navgroup__label task-tree__heading" aria-expanded={open} onClick={() => { const next = !open; setStoredOpen(String(next)); try { localStorage.setItem('strata.tasks-open', String(next)); } catch { /* ignore storage errors */ } }}>{tr("Tasks")}{board?.need ? <span className="navcount" title={tr("{0} need your attention", [board.need])}><span className="sr-only">{tr("{0} need your attention", [board.need])}</span><span aria-hidden="true">{board.need}</span></span> : null}<Icon name="chevron" size={12} className={`ws__chev ${open ? 'is-open' : ''}`}/></button><div className="ws__tools"><IconBtn name="plus" title={tr("Add a task")} onClick={() => { setNavOpen(false); setEditor(blankTask()); }}/></div></div>
    {open ? <div className="navsessions"><div className="ws__session row task-tree-row"><a className="navsession" href={href('tasks')} aria-current={location.route === 'tasks' && !location.param && location.query.get('view') !== 'board' ? 'page' : undefined} onClick={() => setNavOpen(false)}><Icon name="clock" size={15}/><span className="navsession__title">{tr("Scheduled tasks")}</span></a></div><div className="ws__session row task-tree-row"><a className="navsession" href="#/tasks?view=board" aria-current={location.route === 'tasks' && !location.param && location.query.get('view') === 'board' ? 'page' : undefined} onClick={() => setNavOpen(false)}><Icon name="panel" size={15}/><span className="navsession__title">{tr("Task board")}</span></a></div>{tasks.map(t => <div className="ws__session row task-tree-row" data-leaving={leaving === t.id || undefined} key={t.id}><a className="navsession" href={href('tasks', t.id)} aria-current={location.route === 'tasks' && location.param === t.id ? 'page' : undefined} title={t.title}><span className="navsession__title">{t.title}</span>{board?.problemTasks?.includes(t.id) ? <span className="navsession__dot navsession__dot--warn" role="img" aria-label={tr("Needs attention")} title={tr("Needs attention")}/> : null}{!t.enabled ? <Icon name="clock" size={12}/> : null}</a><button className="st-btn st-btn--icon session-overflow" aria-label={tr("Edit task {0}", [t.title])} title={tr("Edit {0}", [t.title])} disabled={t.status === 'running'} onClick={() => { setNavOpen(false); setEditor({ ...t }); }}><Icon name="pencil" size={15}/></button><button className="st-btn st-btn--icon session-overflow" aria-label={tr("Delete task {0}", [t.title])} disabled={t.status === 'running'} title={tr(t.status === 'running' ? 'Stop this task before deleting' : `Delete ${t.title}`)} onClick={() => { setNavOpen(false); setRemove(t); setError(''); }}><Icon name="trash" size={15}/></button></div>)}{!tasks.length ? <p className="small muted ws__empty">{tr("No tasks yet")}</p> : null}{error && !remove ? <p className="xs inline-error">{tr("Couldn\u2019t load tasks.")}</p> : null}</div> : null}
    {dialogs}
  </section>;
}
