import { tr } from '../lib/i18n';
import { useEffect, useRef, useState } from 'react';
import { FloatingMenu } from './FloatingMenu';
import { Icon } from './ui';
import { artifactIcon, artifactLabel, safePreviewUrl, type PreviewArtifact } from '../lib/artifacts';
import { api } from '../lib/client';
export function ArtifactCard({ artifact: a, onPreview }: {
    artifact: PreviewArtifact;
    onPreview: (a: PreviewArtifact) => void;
}) {
    const [menu, setMenu] = useState(false), [busy, setBusy] = useState(false), [error, setError] = useState('');
    const trigger = useRef<HTMLButtonElement>(null);
    const mounted = useRef(true);
    const abortRef = useRef<AbortController | null>(null);
    useEffect(() => {
        mounted.current = true;
        return () => {
            mounted.current = false;
            abortRef.current?.abort();
            abortRef.current = null;
        };
    }, []);
    const url = a.url ? safePreviewUrl(a.url) : null;
    const origin = typeof location !== 'undefined' && location.origin && location.origin !== 'null' ? location.origin : null;
    const parsedUrl = (() => {
        if (!url) return null;
        try { return new URL(url, origin ?? undefined); }
        catch { return null; }
    })();
    const localPath = parsedUrl && origin && parsedUrl.origin === origin && parsedUrl.pathname.startsWith('/examples/') ? parsedUrl.pathname : null;
    const canReveal = !!localPath || a.content !== undefined || !!url?.startsWith('blob:');
    async function open(action: 'open' | 'reveal') {
        if (busy) return;
        setMenu(false);
        setError('');
        if (!canReveal && url && action === 'open') {
            // The app window has no handler for a new window, so window.open does nothing there: the host opens the address in the default browser (#4721).
            api.post('/api/artifacts/open', { action: 'open', url }).catch(() => { window.open(url, '_blank', 'noopener,noreferrer'); });
            return;
        }
        abortRef.current?.abort();
        const controller = new AbortController();
        abortRef.current = controller;
        setBusy(true);
        try {
            const body: Record<string, string> = { action, name: a.title };
            if (localPath)
                body.path = localPath;
            else if (a.content !== undefined)
                body.content = a.content;
            else if (url?.startsWith('blob:')) {
                const resp = await fetch(url, { signal: controller.signal });
                if (!resp.ok) throw new Error('Could not read this file.');
                const blob = await resp.blob();
                body.base64 = await new Promise<string>((resolve, reject) => {
                    const r = new FileReader();
                    const onAbort = () => r.abort();
                    controller.signal.addEventListener('abort', onAbort, { once: true });
                    r.onload = () => { controller.signal.removeEventListener('abort', onAbort); resolve(String(r.result ?? '').split(',')[1] ?? ''); };
                    r.onerror = () => { controller.signal.removeEventListener('abort', onAbort); reject(new Error('Could not read this file.')); };
                    r.onabort = () => { controller.signal.removeEventListener('abort', onAbort); reject(new Error('Could not read this file.')); };
                    if (controller.signal.aborted) { controller.signal.removeEventListener('abort', onAbort); reject(new Error('Could not read this file.')); return; }
                    r.readAsDataURL(blob);
                });
            }
            else
                throw new Error('No local file is available.');
            await api.post('/api/artifacts/open', body, controller.signal);
        }
        catch (e) {
            if (mounted.current && !controller.signal.aborted)
                setError(e instanceof Error ? e.message : String(e));
        }
        finally {
            if (abortRef.current === controller) abortRef.current = null;
            if (mounted.current) setBusy(false);
        }
    }
    const isLocalHtml = a.kind === 'website' && (a.content !== undefined || !!url?.startsWith('/'));
    const kindBadge = isLocalHtml ? 'HTML' : tr(artifactLabel(a.kind));
    const lineCount = a.content ? a.content.replace(/\n$/, '').split('\n').length : 0;
    const hostHint = !a.content && parsedUrl && url && !url.startsWith('/') && !url.startsWith('blob:')
        ? parsedUrl.hostname.replace(/^www\./, '')
        : '';
    const subDetail = lineCount > 1 ? tr("{0} lines", [lineCount]) : hostHint;
    return <div className="artifact-card-wrap"><div className="artifact-card"><button type="button" className="artifact-card__open" onClick={() => onPreview(a)} aria-label={tr("Open {0} in sidebar", [a.title])}><span className="artifact-card__icon"><Icon name={isLocalHtml ? 'computer' : artifactIcon(a)} size={16}/></span><span className="artifact-card__body"><strong>{a.title}</strong><small><span className="artifact-card__badge">{kindBadge}</span>{subDetail ? <span className="artifact-card__sub">{subDetail}</span> : null}</small></span><span className="artifact-card__cta" aria-hidden="true"><Icon name="panel" size={13}/><span>{tr("Open")}</span></span></button><button ref={trigger} type="button" className="st-btn st-btn--icon artifact-card__more" aria-label={tr("Options for {0}", [a.title])} title={tr("Options for {0}", [a.title])} aria-haspopup="menu" aria-expanded={menu} disabled={busy} onClick={() => setMenu(v => !v)}><Icon name="ellipsis" size={15}/></button></div>{tr(error ? <p className="xs inline-error" role="alert">{tr(error)}</p> : null)}{tr(menu ? <FloatingMenu anchor={trigger.current} title={tr("Open {0}", [a.title])} onClose={() => setMenu(false)}><button type="button" role="menuitem" className="menu__item" onClick={() => { setMenu(false); onPreview(a); }}><Icon name="panel"/>{tr("Open in sidebar")}</button><button type="button" role="menuitem" className="menu__item" disabled={!canReveal} title={tr(!canReveal ? 'This website has no local file' : undefined)} onClick={() => void open('reveal')}><Icon name="folder"/>{tr("Show in file explorer")}</button><button type="button" role="menuitem" className="menu__item" onClick={() => void open('open')}><Icon name="computer"/>{tr("Open in default app")}</button>{tr(!canReveal ? <p className="composer-menu-note xs muted">{tr("Websites open in your default browser.")}</p> : a.content !== undefined || a.url?.startsWith('blob:') ? <p className="composer-menu-note xs muted">{tr("Opens a local copy of this preview.")}</p> : null)}</FloatingMenu> : null)}</div>;
}
