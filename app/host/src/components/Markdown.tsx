import { tr } from '../lib/i18n';
import { useStore } from '../lib/store';
import { CopyBtn } from './CopyBtn';
/** Safe, dependency-free rendering of the Markdown structures used in answers. */
import { Fragment, memo, useMemo, useState, type ReactNode } from 'react';
import { CodePreviewBtn } from './CodePreviewBtn';
import { codePreview } from '../lib/code-preview';
import { codeLanguageLabel } from '../lib/code-language';
import type { PreviewArtifact } from '../lib/artifacts';
import { SyntaxCode } from './SyntaxCode';
import { Icon } from './ui';
import { MathView } from './MathView';
import { displayBlock, hasMath, splitMath } from '../lib/math';
import { imagePlan } from '../lib/markdown-images';
import { splitLinks } from '../lib/autolink';
import { closesFence, openFence, type MarkdownFence } from '../lib/markdown-fence';
const FILE_BADGES: Record<string, string> = {
    ts: 'TS', tsx: 'TS', mts: 'TS', cts: 'TS',
    js: 'JS', jsx: 'JS', mjs: 'JS', cjs: 'JS',
    css: '{}', scss: '{}', less: '{}',
    json: '{}', jsonc: '{}', jsonl: '{}',
    html: '<>', htm: '<>', vue: '<>', svelte: '<>',
    md: 'MD', mdx: 'MD', txt: 'TXT', rst: 'MD',
    py: 'PY', pyi: 'PY', ipynb: 'PY',
    rs: 'RS', go: 'GO',
    c: 'C', cc: 'C++', cpp: 'C++', cxx: 'C++', cu: 'CU', cuh: 'CU', h: 'H', hpp: 'C++',
    sh: 'SH', bash: 'SH', zsh: 'SH', ps1: 'PS', bat: 'BAT', cmd: 'CMD',
    yaml: 'YML', yml: 'YML', toml: 'CFG', ini: 'CFG', xml: 'XML', sql: 'SQL',
    pdf: 'PDF', png: 'IMG', jpg: 'IMG', jpeg: 'IMG', webp: 'IMG', gif: 'IMG', svg: 'SVG',
    strata: 'MDL', gguf: 'MDL', safetensors: 'MDL',
};
const NON_FILE_WORDS = /^(node|next|nuxt|vue|react|solid|three|chart|d3|p5|nw|express|bun|deno)\.js$/i;
const WHITESPACE_RE = /\s/;
const SCHEME_URI_RE = /^[a-z]{2,}[a-z0-9+.-]*:\/\//i;
const FILE_LOC_CAPTURE_RE = /^(.*?)(:\d+(?::\d+)?(?:-L?\d+)?|#L\d+(?:-L?\d+)?)$/i;
const FILE_LOC_SUFFIX_RE = /(:\d+(?::\d+)?(?:-L?\d+)?|#L\d+(?:-L?\d+)?)$/i;
const SPECIAL_CFG_FILE_RE = /^(Dockerfile|Makefile|CMakeLists\.txt)$/i;
const FILE_EXT_RE = /^[A-Za-z0-9_.-]+\.([A-Za-z0-9]+)$/;
const TRAILING_SEP_RE = /[\\/]+$/;
const SEP_SPLIT_RE = /[\\/]+/;
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;
const MAILTO_RE = /^mailto:/i;
const HTTP_RE = /^https?:\/\//i;
const INLINE_SPLIT_RE = /(!\[[^\]]*\]\([^\s)]+\)|`[^`]+`|\*\*[^*]+\*\*|\*[^*\n]+\*|\[[^\]]+\]\([^\s)]+\))/g;
const INLINE_IMAGE_RE = /^!\[([^\]]*)\]\(([^\s)]+)\)$/;
const INLINE_LINK_RE = /^\[([^\]]+)\]\(([^)]+)\)$/;
const FILE_URI_RE = /^file:\/\/\/?/i;
const CODE_SPAN_SPLIT_RE = /(`[^`]+`)/g;
const TOOL_CALL_START_RE = /^\s*<tool_call>/;
const TOOL_CALL_TAG_RE = /<function=|<parameter=/;
const LINE_SPLIT_RE = /\r\n|\r|\n/;
const HEADING_RE = /^(#{1,6})\s+(.+)$/;
const UL_ITEM_RE = /^\s*[-*+]\s+\S/;
const OL_ITEM_RE = /^\s*\d+[.)]\s+\S/;
const UL_CAPTURE_RE = /^\s*[-*+]\s+(.+)$/;
const OL_CAPTURE_RE = /^\s*\d+[.)]\s+(.+)$/;
const ANY_LIST_ITEM_RE = /^\s*([-*+]|\d+[.)])\s+\S/;
const TASK_ITEM_RE = /^\[([ xX])\]\s+(.+)$/;
const BLOCKQUOTE_RE = /^>\s?/;
const TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}/;
const TABLE_EDGE_PIPE_RE = /^\||\|$/g;
const TABLE_CENTER_RE = /^:-+:$/;
const TABLE_RIGHT_RE = /^-+:$/;
const HARD_BREAK_RE = /( {2,}|\\)$/;
const STEP_LEAD_RE = /^Step\s+\d+\s*[:—–-]\s+\S/i;

function parseTableCells(row: string): string[] {
    return row.trim().replace(TABLE_EDGE_PIPE_RE, '').split('|').map(s => s.trim());
}
export interface InlineFileRef {
    badge: string;
    dir: string;
    name: string;
    loc: string;
}
export function parseInlineFileRef(raw: string): InlineFileRef | null {
    if (!raw || raw.length > 260 || WHITESPACE_RE.test(raw) || SCHEME_URI_RE.test(raw))
        return null;
    const locMatch = raw.match(FILE_LOC_CAPTURE_RE);
    const pathPart = locMatch ? locMatch[1] : raw;
    const loc = locMatch ? locMatch[2] : '';
    const slash = Math.max(pathPart.lastIndexOf('/'), pathPart.lastIndexOf('\\'));
    const dir = slash >= 0 ? pathPart.slice(0, slash + 1) : '';
    const name = slash >= 0 ? pathPart.slice(slash + 1) : pathPart;
    if (!name || (!dir && NON_FILE_WORDS.test(name)))
        return null;
    if (SPECIAL_CFG_FILE_RE.test(name))
        return { badge: 'CFG', dir, name, loc };
    if (name.startsWith('.') && !dir)
        return null;
    const extMatch = name.match(FILE_EXT_RE);
    if (!extMatch)
        return null;
    const badge = FILE_BADGES[extMatch[1].toLowerCase()];
    if (!badge)
        return null;
    return { badge, dir, name, loc };
}
interface FileClickHandlers {
    onOpenFile?: (filePath: string, fileName: string) => void;
    onOpenFolder?: (filePath: string, dirPath: string) => void;
}
function stripFileLoc(raw: string): string {
    return raw.replace(FILE_LOC_SUFFIX_RE, '');
}
export function compactDirLabel(dir: string, maxLen = 28): string {
    if (!dir || dir.length <= maxLen) return dir;
    const sep = dir.includes('\\') && !dir.includes('/') ? '\\' : '/';
    const parts = dir.replace(TRAILING_SEP_RE, '').split(SEP_SPLIT_RE).filter(Boolean);
    if (parts.length <= 2) return dir;
    const lastTwo = `${parts.at(-2)}${sep}${parts.at(-1)}${sep}`;
    if (lastTwo.length + 2 <= maxLen) return `…${sep}${lastTwo}`;
    return `…${sep}${parts.at(-1)}${sep}`;
}
function iconForFileBadge(badge: string): 'image' | 'model-file' | 'file' {
    if (badge === 'IMG' || badge === 'SVG') return 'image';
    if (badge === 'MDL') return 'model-file';
    return 'file';
}
function renderFileSpan(info: InlineFileRef, key: number | string, rawPath: string, title?: string, handlers?: FileClickHandlers): ReactNode {
    const cleanPath = stripFileLoc(rawPath || `${info.dir}${info.name}`);
    const shownDir = compactDirLabel(info.dir);
    const canOpenFolder = !!(info.dir && handlers?.onOpenFolder);
    const canOpenFile = !!handlers?.onOpenFile;
    return (<code key={key} className="md-code md-code--file" title={title || (shownDir !== info.dir ? cleanPath : undefined)}>
      <Icon name={iconForFileBadge(info.badge)} size={13} className="md-file__icon"/>
      {info.dir ? (canOpenFolder
        ? <button type="button" className="md-file__dir md-file__dir--btn" title={`${tr("Show in folder")} (${info.dir})`} onClick={() => handlers!.onOpenFolder!(cleanPath, info.dir)}>{shownDir}</button>
        : <span className="md-file__dir" title={info.dir}>{shownDir}</span>) : null}
      {canOpenFile
        ? <button type="button" className="md-file__name md-file__name--btn" title={tr("Open {0} in sidebar", [info.name])} onClick={() => handlers!.onOpenFile!(cleanPath, info.name)}>{info.name}</button>
        : <span className="md-file__name">{info.name}</span>}
      {info.loc ? <span className="md-file__loc">{info.loc}</span> : null}
    </code>);
}
function safeLinkHref(raw: string): { href: string; external: boolean } | null {
    const trimmed = raw.trim();
    if (!trimmed || CONTROL_CHAR_RE.test(trimmed)) return null;
    if (trimmed.startsWith('#')) return { href: trimmed, external: false };
    if (MAILTO_RE.test(trimmed)) return { href: trimmed, external: false };
    if (HTTP_RE.test(trimmed)) {
        try {
            const u = new URL(trimmed);
            if ((u.protocol === 'http:' || u.protocol === 'https:') && u.hostname)
                return { href: u.href, external: true };
        } catch {
            return null;
        }
    }
    return null;
}
function renderInlineCode(code: string, key: number | string, handlers?: FileClickHandlers): ReactNode {
    const fileRef = parseInlineFileRef(code);
    if (fileRef)
        return renderFileSpan(fileRef, key, code, fileRef.dir ? code : undefined, handlers);
    return <code key={key} className="md-code">{code}</code>;
}
function inlineMarks(text: string, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers): ReactNode {
    return text.split(INLINE_SPLIT_RE).map((part, i) => {
        const image = part.match(INLINE_IMAGE_RE);
        if (image) {
            const plan = imagePlan(image[2], imageSession);
            if (plan.kind === 'img')
                return <img key={i} src={plan.src} alt={image[1]} className="md-image" loading="lazy" referrerPolicy="no-referrer"/>;
            if (plan.kind === 'link') {
                const safe = safeLinkHref(plan.href);
                if (safe && safe.external)
                    return <a key={i} href={safe.href} target="_blank" rel="noopener noreferrer" onClick={e => { if (onOpenLink) {
                        e.preventDefault();
                        onOpenLink(safe.href);
                    } }}>{image[1] || safe.href}</a>;
            }
            return <Fragment key={i}>{image[1] || part}</Fragment>;
        }
        if (part.startsWith('`') && part.endsWith('`'))
            return renderInlineCode(part.slice(1, -1), i, handlers);
        if (part.startsWith('**') && part.endsWith('**'))
            return <strong key={i}>{part.slice(2, -2)}</strong>;
        if (part.startsWith('*') && part.endsWith('*'))
            return <em key={i}>{part.slice(1, -1)}</em>;
        const link = part.match(INLINE_LINK_RE);
        if (link && FILE_URI_RE.test(link[2])) {
            let decoded = link[2].replace(FILE_URI_RE, '');
            try { decoded = decodeURIComponent(decoded); } catch { /* keep raw */ }
            const fromLabel = parseInlineFileRef(link[1]);
            const labelRef = fromLabel ?? parseInlineFileRef(decoded);
            if (labelRef) {
                const shown = fromLabel ?? { ...labelRef, dir: '', name: link[1] };
                return renderFileSpan(shown, i, decoded, decoded, handlers);
            }
            return <code key={i} className="md-code md-code--file" title={decoded}><Icon name="file" size={13} className="md-file__icon"/><span className="md-file__name">{link[1]}</span></code>;
        }
        if (link) {
            const safe = safeLinkHref(link[2]);
            if (safe)
                return <a key={i} href={safe.href} target={safe.external ? '_blank' : undefined} rel={safe.external ? 'noopener noreferrer' : undefined} onClick={e => { if (onOpenLink && safe.external) {
                    e.preventDefault();
                    onOpenLink(safe.href);
                } }}>{link[1]}</a>;
            return <Fragment key={i}>{link[1]}</Fragment>;
        }
        // #6000: a web address written as plain text is a link too (lib/autolink.ts), opened the same way
        return <Fragment key={i}>{splitLinks(part).map((piece, j) => {
            const safe = piece.href ? safeLinkHref(piece.href) : null;
            return safe && safe.external
                ? <a key={j} href={safe.href} target="_blank" rel="noopener noreferrer" onClick={e => { if (onOpenLink) {
                    e.preventDefault();
                    onOpenLink(safe.href);
                } }}>{piece.text}</a>
                : <Fragment key={j}>{piece.text}</Fragment>;
        })}</Fragment>;
    });
}
/** Text with its inline marks and, outside code spans, its math (#3268). Math is cut out first: a * or _ inside a formula is not emphasis. */
function inline(text: string, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers): ReactNode {
    // A triple-backtick run at the start of a line can also be the opener of an inline code span.
    const leading = /^[ \t]*(\x60{3,})/.exec(text);
    if (leading) {
        const openingEnd = leading[0].length;
        const rest = text.slice(openingEnd);
        for (const run of rest.matchAll(/\x60+/g)) {
            if (run[0].length !== leading[1].length) continue;
            const code = rest.slice(0, run.index);
            return <>
                {leading[0].slice(0, -leading[1].length)}
                {renderInlineCode(code, 'leading-code', handlers)}
                {inlineText(rest.slice(run.index + run[0].length), onOpenLink, imageSession, handlers)}
            </>;
        }
    }
    return inlineText(text, onOpenLink, imageSession, handlers);
}
function inlineText(text: string, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers): ReactNode {
    if (!hasMath(text))
        return inlineMarks(text, onOpenLink, imageSession, handlers);
    return text.split(CODE_SPAN_SPLIT_RE).map((chunk, c) => {
        if (chunk.length > 1 && chunk.startsWith('`') && chunk.endsWith('`'))
            return <Fragment key={c}>{inlineMarks(chunk, onOpenLink, imageSession, handlers)}</Fragment>;
        return <Fragment key={c}>{splitMath(chunk).map((part, p) => part.kind === 'math'
            ? <MathView key={p} tex={part.tex} display={part.display}/>
            : <Fragment key={p}>{inlineMarks(part.text, onOpenLink, imageSession, handlers)}</Fragment>)}</Fragment>;
    });
}
/**
 * A tool call the model wrote as plain text that nothing ran (the server could not read it, or named a tool that is not there): a block that starts a
 * line with <tool_call> and holds a <function= or <parameter= tag. It reaches the answer as raw markup, which is never what a person wants to read, so it
 * is shown as one collapsed line that opens to the raw text. Only a block that starts its line counts: the same tag inside a code block (a fence takes
 * its lines first) or in the middle of a sentence stays as written, so a reply that talks about the format still shows it. A block that is not closed
 * yet (the reply is still streaming) runs to the end of the text. `rest` is what follows the closing tag on its line.
 */
export function failedCall(lines: string[], at: number): { raw: string; end: number; rest: string } | null {
    const start = lines[at].match(TOOL_CALL_START_RE);
    if (!start)
        return null;
    const out: string[] = [];
    let end = lines.length - 1, rest = '';
    for (let j = at; j < lines.length; j++) {
        const from = j === at ? start[0].length : 0;
        const close = lines[j].indexOf('</tool_call>', from);
        if (close >= 0) {
            out.push(lines[j].slice(0, close + '</tool_call>'.length));
            rest = lines[j].slice(close + '</tool_call>'.length).trim();
            end = j;
            break;
        }
        out.push(lines[j]);
    }
    const raw = out.join('\n');
    return TOOL_CALL_TAG_RE.test(raw) ? { raw: raw.trim(), end, rest } : null;
}
/** Does this line continue the paragraph above it, or does it start a block of its own? */
export function continuesParagraph(lines: string[], at: number): boolean {
    const line = lines[at];
    if (!line.trim() || openFence(line) || failedCall(lines, at) || HEADING_RE.test(line) || UL_ITEM_RE.test(line) || OL_ITEM_RE.test(line) || BLOCKQUOTE_RE.test(line))
        return false;
    if (line.includes('|') && at + 1 < lines.length && TABLE_SEP_RE.test(lines[at + 1]))
        return false;
    return !displayBlock(lines, at);
}
const CodeFenceBlock = memo(function CodeFenceBlock({ language, code, lineCount, preview, onPreview, onClosePreview }: {
    language: string;
    code: string;
    lineCount: number;
    preview: PreviewArtifact | null;
    onPreview?: (a: PreviewArtifact) => void;
    onClosePreview?: (id: string) => void;
}) {
    useStore(s => s.language);
    const [wrap, setWrap] = useState(false);
    const displayLang = codeLanguageLabel(language) || tr('code');
    const multiLine = lineCount >= 6;
    return (<div className="st-code" data-wrapped={wrap || undefined}>
      <div className="st-code__head">
        <span className="st-code__lang">
          <i className="st-code__dot" aria-hidden="true"/>
          <span className="st-code__name">{displayLang}</span>
          {lineCount >= 4 ? <small className="st-code__lines">{tr('{0} lines', [lineCount])}</small> : null}
        </span>
        <span className="st-code__actions">
          {lineCount >= 2 ? (<button type="button" className={`st-btn st-btn--icon st-code__wrap${wrap ? ' is-on' : ''}`} data-open={wrap || undefined} aria-pressed={wrap} aria-label={wrap ? 'Unwrap lines' : 'Wrap lines'} title={wrap ? 'Unwrap lines' : 'Wrap lines'} onClick={() => setWrap(v => !v)}>
              <Icon name={wrap ? 'contract' : 'expand'} size={15}/>
            </button>) : null}
          {tr(preview && onPreview ? <CodePreviewBtn artifact={preview} onPreview={onPreview} onClose={onClosePreview}/> : null)}
          <CopyBtn text={code} label="Code" title="Copy code" size={15}/>
        </span>
      </div>
      <SyntaxCode text={code} language={language} lineNumbers={multiLine} wrap={wrap}/>
    </div>);
}, (a, b) => a.language === b.language && a.code === b.code && a.lineCount === b.lineCount && a.preview?.id === b.preview?.id && a.preview?.content === b.preview?.content && a.onPreview === b.onPreview && a.onClosePreview === b.onClosePreview);
function listIndent(line: string): number {
    let n = 0;
    for (let k = 0; k < line.length; k++) {
        if (line[k] === ' ') n += 1;
        else if (line[k] === '\t') n += 2;
        else break;
    }
    return n;
}
function parseList(lines: string[], startAt: number, onOpenLink?: (url: string) => void, imageSession?: string | null, handlers?: FileClickHandlers): { node: ReactNode; next: number } | null {
    const first = lines[startAt];
    const baseIndent = listIndent(first);
    const ordered = OL_ITEM_RE.test(first);
    const re = ordered ? OL_CAPTURE_RE : UL_CAPTURE_RE;
    const items: ReactNode[] = [];
    const key = startAt;
    let i = startAt;
    while (i < lines.length) {
        const cur = lines[i];
        if (!cur.trim())
            break;
        const ind = listIndent(cur);
        if (ind < baseIndent || ind > baseIndent + 1 || !re.test(cur))
            break;
        const itemKey = i;
        const rawBody = cur.replace(re, '$1');
        const taskMatch = !ordered ? rawBody.match(TASK_ITEM_RE) : null;
        const parts: ReactNode[] = [];
        if (taskMatch) {
            const checked = taskMatch[1].toLowerCase() === 'x';
            parts.push(<span key="task" className="md-task-box" data-checked={checked ? 'true' : undefined} aria-hidden="true">{checked ? '✓' : ''}</span>);
            parts.push(<Fragment key="body">{tr(inline(taskMatch[2], onOpenLink, imageSession, handlers))}</Fragment>);
        }
        else {
            parts.push(<Fragment key="body">{tr(inline(rawBody, onOpenLink, imageSession, handlers))}</Fragment>);
        }
        i++;
        while (i < lines.length && lines[i].trim()) {
            const subIndent = listIndent(lines[i]);
            if (subIndent < baseIndent + 2)
                break;
            if (ANY_LIST_ITEM_RE.test(lines[i])) {
                const sub = parseList(lines, i, onOpenLink, imageSession, handlers);
                if (!sub || sub.next <= i)
                    break;
                parts.push(sub.node);
                i = sub.next;
                continue;
            }
            if (!continuesParagraph(lines, i))
                break;
            parts.push(' ');
            parts.push(<Fragment key={`c${i}`}>{tr(inline(lines[i].trim(), onOpenLink, imageSession, handlers))}</Fragment>);
            i++;
        }
        items.push(<li key={itemKey}>{tr(parts)}</li>);
    }
    if (i === key)
        return null;
    return { node: ordered ? <ol key={key}>{tr(items)}</ol> : <ul key={key}>{tr(items)}</ul>, next: i };
}
/** Split long Markdown into immutable completed top-level segments + active streaming tail so streaming renders in O(L) instead of O(L^2). */
export function splitMarkdownSegments(text: string): string[] {
    const lines = (typeof text === 'string' ? text : '').split(LINE_SPLIT_RE);
    if (lines.length < 16)
        return [lines.join('\n')];
    let mathHoldFrom = lines.length;
    let fenceCheck: MarkdownFence | null = null;
    let openMathDelim = '';
    let openMathLine = -1;
    for (let k = 0; k < lines.length; k++) {
        const raw = lines[k];
        if (fenceCheck) {
            if (closesFence(raw, fenceCheck)) fenceCheck = null;
            continue;
        }
        fenceCheck = openFence(raw);
        if (fenceCheck)
            continue;
        const trimmed = raw.trim();
        if (!openMathDelim) {
            const d = trimmed.startsWith('$$') ? '$$' : trimmed.startsWith('\\[') ? '\\[' : '';
            if (d) {
                const closeDelim = d === '$$' ? '$$' : '\\]';
                const rest = trimmed.slice(2);
                if (rest.indexOf(closeDelim) < 0) {
                    openMathDelim = closeDelim;
                    openMathLine = k;
                }
            }
        }
        else if (k - openMathLine >= 60) {
            openMathDelim = '';
            openMathLine = -1;
        }
        else if (trimmed.indexOf(openMathDelim) >= 0) {
            openMathDelim = '';
            openMathLine = -1;
        }
    }
    if (openMathDelim && openMathLine >= 0)
        mathHoldFrom = openMathLine;

    const segments: string[] = [];
    let segStart = 0;
    let segChars = 0;
    let inFence: MarkdownFence | null = null;
    let inToolCall = false;
    for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (inFence) {
            if (closesFence(line, inFence)) inFence = null;
            segChars += line.length + 1;
            continue;
        }
        inFence = openFence(line);
        if (inFence) {
            segChars += line.length + 1;
            continue;
        }
         {
            if (!inToolCall && TOOL_CALL_START_RE.test(line)) {
                if (!line.includes('</tool_call>', line.indexOf('<tool_call>') + 11))
                    inToolCall = true;
            }
            else if (inToolCall && line.includes('</tool_call>')) {
                inToolCall = false;
            }
        }
        if (i > segStart && i < mathHoldFrom && !inFence && !inToolCall && line.trim() !== '' && lines[i - 1].trim() === '' && segChars >= 600) {
            segments.push(lines.slice(segStart, i).join('\n'));
            segStart = i;
            segChars = 0;
        }
        segChars += line.length + 1;
    }
    segments.push(lines.slice(segStart).join('\n'));
    return segments;
}

interface MarkdownProps {
    text: string;
    onOpenLink?: (url: string) => void;
    /** Where an HTML or Markdown code block can be shown in the sidebar: the message it belongs to, and the handlers that open and close a preview. */
    previewId?: string;
    onPreview?: (a: PreviewArtifact) => void;
    onClosePreview?: (id: string) => void;
    /** The chat whose folder a picture path in the answer is read from (the host serves only files inside it). */
    imageSession?: string | null;
    onOpenFile?: (filePath: string, fileName: string) => void;
    onOpenFolder?: (filePath: string, dirPath: string) => void;
}

const MarkdownSegment = memo(function MarkdownSegment({ text, onOpenLink, previewId, onPreview, onClosePreview, imageSession, onOpenFile, onOpenFolder }: MarkdownProps) {
    useStore(s => s.language);
    const fileHandlers: FileClickHandlers | undefined = useMemo(
        () => (onOpenFile || onOpenFolder ? { onOpenFile, onOpenFolder } : undefined),
        [onOpenFile, onOpenFolder],
    );
    const nodes: ReactNode[] = [];
    // A file written on Windows has \r\n: the \r stays at the end of every line, where `.` does not match it, so a list line was never taken and the
    // list loop below never moved on (an endless loop that filled the page's memory, found in the sidebar preview). Line ends are read as one.
    const lines = (typeof text === 'string' ? text : '').split(LINE_SPLIT_RE);
    for (let i = 0; i < lines.length;) {
        const line = lines[i];
        if (!line.trim()) {
            i++;
            continue;
        }
        const fence = openFence(line);
        if (fence) {
            const language = fence.info;
            const body: string[] = [];
            const key = i++;
            while (i < lines.length && !closesFence(lines[i], fence))
                body.push(lines[i++]);
            i++;
            const code = body.join('\n');
            const preview = previewId && onPreview ? codePreview(previewId, language, code) : null;
            nodes.push(<CodeFenceBlock key={key} language={language} code={code} lineCount={body.length} preview={preview} onPreview={onPreview} onClosePreview={onClosePreview}/>);
            continue;
        }
        const call = failedCall(lines, i);
        if (call) {
            nodes.push(<details className="md-failedcall" key={i}><summary>{tr('A tool call that could not run')}</summary><pre className="md-failedcall__raw">{call.raw}</pre></details>);
            if (call.rest) {
                lines[call.end] = call.rest;
                i = call.end;
            }
            else
                i = call.end + 1;
            continue;
        }
        const block = displayBlock(lines, i);
        if (block) {
            nodes.push(<div className="md-math-block" key={i}><MathView tex={block.tex.trim()} display/></div>);
            i += block.used;
            continue;
        }
        const heading = line.match(HEADING_RE);
        if (heading) {
            const Tag = heading[1].length <= 2 ? 'h2' : heading[1].length === 3 ? 'h3' : 'h4';
            nodes.push(<Tag key={i}>{tr(inline(heading[2], onOpenLink, imageSession, fileHandlers))}</Tag>);
            i++;
            continue;
        }
        if (UL_ITEM_RE.test(line) || OL_ITEM_RE.test(line)) {
            const parsed = parseList(lines, i, onOpenLink, imageSession, fileHandlers);
            if (!parsed) {
                nodes.push(<p key={i}>{line}</p>);
                i++;
                continue;
            }
            nodes.push(parsed.node);
            i = parsed.next;
            continue;
        }
        if (line.includes('|') && i + 1 < lines.length && TABLE_SEP_RE.test(lines[i + 1])) {
            const header = parseTableCells(line);
            const aligns = parseTableCells(lines[i + 1]).map(s => TABLE_CENTER_RE.test(s) ? 'center' as const : TABLE_RIGHT_RE.test(s) ? 'right' as const : undefined);
            const rows: string[][] = [];
            const key = i;
            i += 2;
            while (i < lines.length && lines[i].includes('|'))
                rows.push(parseTableCells(lines[i++]));
            nodes.push(<div className="md-table-wrap" key={key}><table className="md-table"><thead><tr>{tr(header.map((c, j) => <th key={j} style={aligns[j] ? { textAlign: aligns[j] } : undefined}>{tr(inline(c, onOpenLink, imageSession, fileHandlers))}</th>))}</tr></thead><tbody>{tr(rows.map((r, j) => <tr key={j}>{tr(r.map((c, k) => <td key={k} style={aligns[k] ? { textAlign: aligns[k] } : undefined}>{tr(inline(c, onOpenLink, imageSession, fileHandlers))}</td>))}</tr>))}</tbody></table></div>);
            continue;
        }
        if (BLOCKQUOTE_RE.test(line)) {
            const quoteKey = i;
            const quoteLines: ReactNode[] = [];
            while (i < lines.length && BLOCKQUOTE_RE.test(lines[i])) {
                const qText = lines[i++].replace(BLOCKQUOTE_RE, '');
                if (quoteLines.length) quoteLines.push(<br key={`qb-${i}`}/>);
                quoteLines.push(<Fragment key={`qt-${i}`}>{tr(inline(qText, onOpenLink, imageSession, fileHandlers))}</Fragment>);
            }
            nodes.push(<blockquote key={quoteKey}>{quoteLines}</blockquote>);
            continue;
        }
        // One paragraph: a single newline inside it is a soft break (a space); two spaces or a backslash at the end of a line is a hard break (#3818).
        const key = i, parts: ReactNode[] = [];
        let current = line;
        i++;
        while (true) {
            const hard = HARD_BREAK_RE.test(current);
            parts.push(<Fragment key={parts.length}>{tr(inline(current.replace(HARD_BREAK_RE, ''), onOpenLink, imageSession, fileHandlers))}</Fragment>);
            if (i >= lines.length || !continuesParagraph(lines, i))
                break;
            parts.push(hard ? <br key={`b${parts.length}`}/> : ' ');
            current = lines[i++].trimStart();
        }
        const isStepLead = parts.length === 1 && STEP_LEAD_RE.test(line.trim());
        nodes.push(isStepLead ? <p key={key} className="md-step-lead">{tr(parts)}</p> : <p key={key}>{tr(parts)}</p>);
    }
    return <>{tr(nodes)}</>;
});

export const Markdown = memo(function Markdown(props: MarkdownProps) {
    const segments = useMemo(() => splitMarkdownSegments(props.text), [props.text]);
    if (segments.length === 1)
        return <MarkdownSegment {...props} text={segments[0]}/>;
    return <>{segments.map((seg, idx) => <MarkdownSegment key={idx} {...props} text={seg}/>)}</>;
});
