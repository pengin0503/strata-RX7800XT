/**
 * One formula of an answer (#3268), drawn by KaTeX. KaTeX and its fonts are bundled with the app (no network) and load as a separate
 * chunk the first time an answer holds math, so a chat without math pays nothing. Until the chunk is there, and if it cannot load,
 * the formula shows as its source text, as before.
 */
import { useEffect, useState } from 'react';

type Katex = typeof import('katex').default;
let loading: Promise<Katex> | null = null;
const drawn = new Map<string, string>();

function loadKatex(): Promise<Katex> {
    loading ??= Promise.all([import('katex'), import('katex/dist/katex.min.css')]).then(([module]) => module.default, err => { loading = null; throw err; });
    return loading;
}

function draw(katex: Katex, tex: string, display: boolean): string | null {
    const safeTex = typeof tex === 'string' ? tex : '';
    const key = (display ? 'D' : 'I') + safeTex;
    const known = drawn.get(key);
    if (known !== undefined)
        return known;
    // trust stays off (no \href, \url, \includegraphics); a broken formula is shown as its source, not as an error page
    try {
        const html = katex.renderToString(safeTex, { displayMode: display, throwOnError: false, strict: 'ignore', trust: false, maxSize: 30, maxExpand: 500 });
        if (drawn.size > 400)
            drawn.clear();
        drawn.set(key, html);
        return html;
    } catch {
        return null;
    }
}

const source = (tex: string, display: boolean) => (display ? `$$${tex}$$` : `$${tex}$`);

export function MathView({ tex, display }: { tex: string; display: boolean }) {
    const safeTex = typeof tex === 'string' ? tex : '';
    const [html, setHtml] = useState<string | null>(() => drawn.get((display ? 'D' : 'I') + safeTex) ?? null);
    useEffect(() => {
        let live = true;
        const cached = drawn.get((display ? 'D' : 'I') + safeTex) ?? null;
        setHtml(cached);
        if (cached !== null) return;
        loadKatex().then(katex => { if (live) setHtml(draw(katex, safeTex, display)); }).catch(() => { if (live) setHtml(null); });
        return () => { live = false; };
    }, [safeTex, display]);
    const cls = display ? 'md-math md-math--display' : 'md-math';
    if (html === null)
        return <code className={cls + ' md-math--source'}>{source(safeTex, display)}</code>;
    return <span className={cls} dangerouslySetInnerHTML={{ __html: html }}/>;
}
