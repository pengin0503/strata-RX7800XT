import { useCallback, useEffect, useRef, useState } from 'react';
import type { RefObject, MutableRefObject } from 'react';
import { localeTag, tr } from '../lib/i18n';
import { duration, tokens, tps } from '../lib/format';
import { fileAction, previewOf } from '../lib/deliverables';
import { plainFailureText } from '../lib/plain-errors';
import { getState, pushToast, setPreviewTabClosed } from '../lib/store';
import { scrollBehavior } from '../lib/responsive';
import { DEFAULT_PREVIEW_FRACTION, PREVIEW_SPLIT_KEY } from '../lib/preview-layout';
import { allCodePreviews, setSelectedPreviewId } from '../lib/code-preview';
import { closePreviewTab } from '../lib/preview-tabs';
import { endPreviewDeferral } from '../lib/recovery';
import { closeBrowserSession } from '../lib/browser-view';
import { syncDraftToResume } from '../lib/ui-resume';
import { timeSkipTabId, type TimeSkipRun } from '../lib/time-skip';
import { FOLLOW_SLACK, PILL_DISTANCE, distanceFromBottom, promptPosition } from '../lib/follow-scroll';
import { applyPromptHeight } from '../lib/collapsible-prompt';
import type { IconName } from '../components/ui';
import type { PreviewArtifact } from '../lib/artifacts';
import type { ChatMessage, Session } from '../lib/types';
import type { Quote, QuoteSource } from '../lib/quotes';

export interface ComposerHandle {
  setDraft(value: string): void;
  getDraft(): string;
}

export interface ComposerAttachment {
  id: string;
  name: string;
  kind: 'text' | 'pdf';
  content?: string;
}

export interface PreviewTab {
  id: string;
  title: string;
  icon: IconName;
  controls: string;
}

export interface SelectionPopup {
  text: string;
  messageId: string;
  role: 'user' | 'assistant';
  x: number;
  y: number;
}

export interface BranchRequest {
  messageId: string;
  initialTitle: string;
}

export interface ComposerProps {
  composerRef: RefObject<ComposerHandle | null>;
  loaded: boolean;
  streaming: boolean;
  onSubmit: (
    rawDraft: string,
    actions: { setDraft: (v: string) => void; clearAttachments: () => void; getDraft: () => string },
    attachments?: ComposerAttachment[],
  ) => void;
  onKey: (e: React.KeyboardEvent) => void;
  session: Session | null;
  onPreview: (a: PreviewArtifact) => void;
  textareaRef: RefObject<HTMLTextAreaElement | null>;
}

export interface MessageViewProps {
  message: ChatMessage;
  isLast: boolean;
  chatMode?: string;
  onEditPrompt: (text: string) => void;
  onPreview: (a: PreviewArtifact) => void;
  onClosePreview: (id: string) => void;
  onOpenLink: (url: string) => void;
  onOpenFile: (filePath: string, fileName: string, messageText?: string) => void;
  onOpenFolder: (filePath: string, dirPath: string) => void;
  onRequestBranch: (messageId: string) => void;
  onOpenTimeSkip: (id: string) => void;
  timeSkipDone: boolean;
  timeSkipReal?: boolean;
  timeSkipRun?: TimeSkipRun;
}

export interface SentQuotesProps {
  quotes: string[];
  numbered?: { n: number; role: 'user' | 'assistant' }[];
  sources?: QuoteSource[];
  exists?: (id: string) => boolean;
}

export const NO_PARKED: string[] = [];
export const NO_QUOTES: Quote[] = [];

const MAX_TRACKED_ENTRIES = 200;
const MD_TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$/;
const EDGE_PIPE_RE = /^\s*\|\s*|\s*\|\s*$/g;
const INNER_PIPE_RE = /\s*\|\s*/g;
const MULTI_SPACE_RE = /\s+/g;
const CODE_FENCE_RE = /```([^\r\n`]*)\r?\n([\s\S]*?)```/g;
const WHITESPACE_SPLIT_RE = /\s+/;
const HTML_EXT_RE = /^html?$/i;
const MD_EXT_RE = /^(md|mdx|markdown)$/i;
const TRAILING_SLASH_RE = /[\\/]+$/;

export function pruneMap<K, V>(map: Map<K, V>, max = MAX_TRACKED_ENTRIES): void {
  while (map.size > max) {
    const first = map.keys().next();
    if (first.done) break;
    map.delete(first.value);
  }
}

export function safeRandomId(): string {
  try {
    if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function')
      return crypto.randomUUID();
  } catch { }
  return `att-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function readSavedDraft(key: string): string {
  try {
    const saved = sessionStorage.getItem(key);
    if (saved && !saved.trim()) {
      sessionStorage.removeItem(key);
      return '';
    }
    return saved ?? '';
  } catch {
    return '';
  }
}

export function writeSavedDraft(key: string, value: string): void {
  try {
    if (value) sessionStorage.setItem(key, value);
    else sessionStorage.removeItem(key);
  } catch { }
}

export function getSavedDraftRaw(key: string): string | null {
  try {
    return sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

function flushDraftToStorage(key: string, value: string): void {
  const previous = getSavedDraftRaw(key);
  writeSavedDraft(key, value);
  try { syncDraftToResume(key, value, previous); } catch { }
}

export function cleanQuotePreview(raw: string): string {
  return (raw ?? '')
    .split('\n')
    .filter(line => !MD_TABLE_SEP_RE.test(line))
    .map(line => line.replace(EDGE_PIPE_RE, '').replace(INNER_PIPE_RE, ' · '))
    .join(' ')
    .replace(MULTI_SPACE_RE, ' ')
    .trim();
}

export function buildSubmissionText(rawDraft: string, attachments?: ComposerAttachment[]): string {
  const list = attachments ?? [];
  const pdfNote = list.filter(a => a.kind === 'pdf').map(a => `Attached PDF: ${a.name}`).join('\n');
  const extraText = list.filter(a => a.kind === 'text' && a.content).map(a => a.content).join('\n\n');
  return [pdfNote, extraText, rawDraft.trim()].filter(Boolean).join('\n\n');
}

export function isFinitePositive(n: unknown): n is number {
  return typeof n === 'number' && Number.isFinite(n) && n > 0;
}

export function isImeComposingEvent(
  e: { isComposing?: boolean; keyCode?: number; which?: number; key?: string } | null | undefined,
): boolean {
  return Boolean(e && (e.isComposing || e.keyCode === 229 || e.which === 229 || e.key === 'Process'));
}

export function formatResponseStatsParts(m: Pick<ChatMessage, 'tokens' | 'tps' | 'durationMs' | 'demo'>): string[] {
  const parts: string[] = [];
  if (isFinitePositive(m.tokens)) parts.push(tr(`${tokens(m.tokens)} tokens`));
  if (isFinitePositive(m.tps)) parts.push(tr(`${tps(m.tps)} tok/s`));
  if (isFinitePositive(m.durationMs)) parts.push(duration(m.durationMs));
  if (parts.length && m.demo) parts.push(tr('Example'));
  return parts;
}

export function formatMessageTimestamp(at: string | undefined, followUp: boolean, sentTime: string): { title: string; label: string } {
  const ms = at ? Date.parse(at) : Number.NaN;
  if (!Number.isFinite(ms)) return { title: '', label: sentTime ? tr(sentTime) : '' };
  const date = new Date(ms);
  const tag = localeTag();
  let titleText = '';
  let timeText = '';
  try { titleText = date.toLocaleString(tag); } catch { titleText = date.toLocaleString(); }
  if (followUp) {
    try { timeText = date.toLocaleTimeString(tag, { timeStyle: 'medium' }); }
    catch { try { timeText = date.toLocaleTimeString(tag); } catch { timeText = date.toLocaleTimeString(); } }
  }
  return {
    title: tr(titleText),
    label: followUp ? timeText : tr(sentTime),
  };
}

export function readSelectionPopup(
  el: HTMLElement | null,
  measure: () => { scale: number; viewport: { width: number; height: number } },
): SelectionPopup | null {
  if (typeof window === 'undefined' || typeof window.getSelection !== 'function') return null;
  const sel = window.getSelection();
  if (!sel || sel.isCollapsed || !sel.rangeCount || !el || !el.isConnected) return null;
  let range: Range;
  try { range = sel.getRangeAt(0); } catch { return null; }
  const node = range.commonAncestorContainer;
  const host = (node instanceof Element ? node : node.parentElement)?.closest('.st-msg');
  const text = sel.toString().trim();
  if (!host || !el.contains(host) || text.length < 2) return null;
  const rect = range.getBoundingClientRect();
  const measured = measure();
  const scale = Number.isFinite(measured?.scale) && measured.scale > 0 ? measured.scale : 1;
  const vw = Number.isFinite(measured?.viewport?.width) ? measured.viewport.width : 0;
  const x = Math.min(Math.max(8, vw - 96 * scale), Math.max(8, rect.left)) / scale;
  const y = Math.max(8, rect.top - 40 * scale) / scale;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
  return {
    text,
    messageId: host.getAttribute('data-message-id') ?? '',
    role: host.classList.contains('st-msg--user') ? 'user' : 'assistant',
    x,
    y,
  };
}

function getLastPromptMetrics(el: HTMLElement | null) {
  if (!el?.isConnected) return null;
  const prompts = el.querySelectorAll('.st-msg--user');
  const last = prompts.item(prompts.length - 1);
  if (!last) return null;
  const clearance = el.closest<HTMLElement>('.chatcol')?.style.getPropertyValue('--st-composer-clearance');
  return promptPosition(
    el.getBoundingClientRect(), (last.querySelector('.st-bubble') ?? last).getBoundingClientRect(),
    el.clientHeight, parseFloat(getComputedStyle(el).paddingTop) || 0, parseFloat(clearance ?? '') || 24,
  );
}

export function computePromptOffset(el: HTMLElement | null): 'up' | 'down' | null {
  return getLastPromptMetrics(el)?.direction ?? null;
}

export function scrollElementToLastPrompt(el: HTMLElement | null, behavior: ScrollBehavior = scrollBehavior()): void {
  const m = getLastPromptMetrics(el);
  if (!m || !el) return;
  const nextTop = Math.max(0, el.scrollTop + m.delta);
  if (!Number.isFinite(nextTop)) return;
  if (typeof el.scrollTo === 'function') el.scrollTo({ top: nextTop, behavior });
  else el.scrollTop = nextTop;
}

export function restoreSessionScroll(
  el: HTMLElement,
  session: Session,
  saved: number | undefined,
): { pinned: boolean; awayFromBottom: boolean; lastPromptOff: 'up' | 'down' | null } {
  const validSaved = typeof saved === 'number' && Number.isFinite(saved) && saved >= 0 ? saved : undefined;
  el.scrollTop = validSaved ?? (session.showcase ? 0 : el.scrollHeight);
  const dist = distanceFromBottom(el);
  const pinned = validSaved !== undefined ? dist <= FOLLOW_SLACK : !session.showcase;
  return {
    pinned,
    awayFromBottom: validSaved !== undefined ? dist > PILL_DISTANCE : false,
    lastPromptOff: computePromptOffset(el),
  };
}

export function collectSessionPreviews(session: Session | null): PreviewArtifact[] {
  const msgs = Array.isArray(session?.messages) ? session.messages : [];
  const byId = new Map<string, PreviewArtifact>();
  for (const m of msgs) {
    if (m.artifacts) {
      for (const a of m.artifacts) byId.set(a.id, a);
    }
  }
  for (const m of msgs) {
    if (m.role === 'assistant' && !m.streaming && typeof m.content === 'string' && m.content) {
      for (const a of allCodePreviews(m.id, m.content)) byId.set(a.id, a);
    }
  }
  return [...byId.values()];
}

export function computeExtraPreviewTabs(
  session: Session | null,
  plan: { id: string; state: string } | null | undefined,
  browserView: { active?: boolean; steps?: { id: string }[] } | null | undefined,
  liveBrowserId: string,
  planTabId: string,
) {
  const msgs = Array.isArray(session?.messages) ? session.messages : [];
  const closedSet = new Set(session?.closedPreviews ?? []);
  const allTimeSkipRuns = session?.timeSkips ?? [];
  let timeSkipRuns: TimeSkipRun[];
  if (allTimeSkipRuns.length) {
    const assistantRunIds = new Set<string>();
    for (const m of msgs) {
      if (m.role === 'assistant' && m.timeSkipId) assistantRunIds.add(m.timeSkipId);
    }
    timeSkipRuns = allTimeSkipRuns.filter(
      run => assistantRunIds.has(run.id) && (!run.job || (run.job.files?.length ?? 0) > 0),
    );
  } else {
    timeSkipRuns = [];
  }
  const runTabs: PreviewTab[] = timeSkipRuns
    .map((run, i) => ({
      id: timeSkipTabId(run.id),
      title: timeSkipRuns.length > 1 ? `Time-skip ${i + 1}` : 'Time-skip',
      icon: 'branch' as const,
      controls: 'time-skip-content',
    }))
    .filter(tab => !closedSet.has(tab.id));
  const planTab: PreviewTab[] = plan && plan.state !== 'rejected' && !closedSet.has(planTabId)
    ? [{ id: planTabId, title: 'Plan', icon: 'check' as const, controls: 'plan-content' }]
    : [];
  const browserTab: PreviewTab[] = browserView?.active
    ? [{ id: liveBrowserId, title: tr('Browser'), icon: 'computer' as const, controls: 'browser-content' }]
    : [];
  return {
    allTimeSkipRuns,
    timeSkipRuns,
    runTabs,
    planTab,
    browserTab,
    extraTabs: [...browserTab, ...runTabs, ...planTab],
  };
}

const FENCE_LANG_MAP: Record<string, string[]> = {
  ts: ['ts', 'typescript', 'tsx'], tsx: ['tsx', 'typescript', 'ts'],
  js: ['js', 'javascript', 'jsx', 'mjs', 'cjs'], jsx: ['jsx', 'javascript', 'js'], mjs: ['mjs', 'js', 'javascript'],
  css: ['css', 'scss', 'less'], scss: ['scss', 'css'],
  html: ['html', 'htm'], htm: ['htm', 'html'],
  md: ['md', 'markdown', 'mdx'], py: ['py', 'python'], json: ['json', 'jsonc'],
};

export function resolveInlineFileFallback(
  filePath: string,
  fileName: string,
  messageText: string | undefined,
  sid: string | undefined,
): PreviewArtifact | null {
  if (!messageText) return null;
  const ext = (fileName.split('.').pop() ?? '').toLowerCase();
  const fences: { lang: string; code: string }[] = [];
  for (const match of messageText.matchAll(CODE_FENCE_RE)) {
    fences.push({ lang: match[1].trim().split(WHITESPACE_SPLIT_RE)[0]?.toLowerCase() ?? '', code: match[2] });
  }
  const wanted = FENCE_LANG_MAP[ext] ?? (ext ? [ext] : []);
  const hit = fences.find(f => wanted.includes(f.lang)) ?? (fences.length === 1 ? fences[0] : undefined);
  if (!hit) return null;
  const kind = HTML_EXT_RE.test(ext) ? 'website' : MD_EXT_RE.test(ext) ? 'markdown' : 'code';
  return { id: `inline:${sid ?? 'chat'}:${filePath}`, kind, title: fileName, content: hit.code, at: Date.now() };
}

export function openInlineFileForSession(
  sid: string | undefined,
  filePath: string,
  fileName: string,
  messageText: string | undefined,
  mountedRef: RefObject<boolean>,
  openPreview: (item: PreviewArtifact) => void,
): void {
  const fallback = (err?: unknown) => {
    const hit = resolveInlineFileFallback(filePath, fileName, messageText, sid);
    if (hit) { openPreview(hit); return; }
    if (err) pushToast('info', tr('The file has no preview'), plainFailureText(err instanceof Error ? err.message : String(err)).message);
  };
  if (!sid) { fallback(); return; }
  void previewOf(sid, { path: filePath, name: fileName }).then(
    item => { if (mountedRef.current && getState().activeSession === sid) openPreview(item); },
    err => { if (mountedRef.current && getState().activeSession === sid) fallback(err); },
  );
}

export function openInlineFolderForSession(sid: string | undefined, filePath: string, dirPath: string): void {
  if (!sid) return;
  const cleanDir = dirPath.replace(TRAILING_SLASH_RE, '');
  void fileAction
    .open(sid, filePath, 'folder')
    .catch(() => (cleanDir ? fileAction.open(sid, cleanDir, 'app') : Promise.reject(new Error('No folder'))))
    .catch(err => {
      pushToast('info', tr('The folder was not opened'), plainFailureText(err instanceof Error ? err.message : String(err)).message);
    });
}

export function closePreviewTabWithCleanup(opts: {
  id: string;
  sessionId: string | undefined;
  liveBrowserId: string;
  previews: PreviewArtifact[];
  extraTabs: PreviewTab[];
  selectedPreview: string | null;
  revokeUrl: (url: string | undefined) => void;
  setPreviews: (items: PreviewArtifact[]) => void;
  setSelectedPreview: (id: string | null) => void;
  setExpanded: (v: boolean) => void;
  onEmptyFocus: () => void;
}): void {
  if (opts.sessionId && opts.id === opts.liveBrowserId)
    void closeBrowserSession(opts.sessionId);
  const closing = opts.previews.find(p => p.id === opts.id);
  opts.revokeUrl(closing?.url);
  const next = closePreviewTab([...opts.previews.map(p => ({ id: p.id })), ...opts.extraTabs], opts.selectedPreview, opts.id);
  opts.setPreviews(opts.previews.filter(p => p.id !== opts.id));
  opts.setSelectedPreview(next.selected);
  setPreviewTabClosed(opts.sessionId, opts.id, true, next.selected);
  if (!next.items.length) {
    opts.setExpanded(false);
    opts.onEmptyFocus();
  }
}

export function useMountedRef(): RefObject<boolean> {
  const ref = useRef(true);
  useEffect(() => {
    ref.current = true;
    return () => { ref.current = false; };
  }, []);
  return ref;
}

export function useBrowserStepAutoOpen(
  sessionId: string | undefined,
  liveBrowserId: string,
  browserView: { active?: boolean; steps?: { id: string }[] } | null | undefined,
  setSelectedPreview: (id: string | null) => void,
): void {
  const latestStepId = browserView?.active ? (browserView.steps?.at(-1)?.id ?? 'active') : '';
  const seenRef = useRef<string>('');
  useEffect(() => {
    if (!sessionId || !liveBrowserId || !latestStepId) return;
    const key = `${sessionId}:${latestStepId}`;
    if (seenRef.current === key) return;
    seenRef.current = key;
    endPreviewDeferral();
    setPreviewTabClosed(sessionId, liveBrowserId, false, liveBrowserId);
    setSelectedPreview(liveBrowserId);
  }, [sessionId, liveBrowserId, latestStepId, setSelectedPreview]);
}

export function useSelectedPreviewSync(resolvedPreview: string | null, setupVisible: boolean): void {
  useEffect(() => {
    setSelectedPreviewId(setupVisible ? null : resolvedPreview);
    return () => setSelectedPreviewId(null);
  }, [resolvedPreview, setupVisible]);
}

function safeRevokeObjectUrl(url: string): void {
  if (typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
    try { URL.revokeObjectURL(url); } catch { }
  }
}

export function useBlobUrls() {
  const localUrls = useRef<Set<string>>(new Set());
  const revokeAll = useCallback(() => {
    for (const url of localUrls.current) safeRevokeObjectUrl(url);
    localUrls.current.clear();
  }, []);
  const revokeUrl = useCallback((url: string | undefined) => {
    if (!url?.startsWith('blob:')) return;
    safeRevokeObjectUrl(url);
    localUrls.current.delete(url);
  }, []);
  const trackUrl = useCallback((url: string | undefined) => {
    if (!url?.startsWith('blob:') || localUrls.current.has(url)) return;
    localUrls.current.add(url);
    while (localUrls.current.size > MAX_TRACKED_ENTRIES) {
      const oldest = localUrls.current.values().next().value;
      if (!oldest) break;
      localUrls.current.delete(oldest);
      safeRevokeObjectUrl(oldest);
    }
  }, []);
  const retainOnly = useCallback((keep: ReadonlySet<string>) => {
    for (const url of localUrls.current) {
      if (!keep.has(url)) {
        safeRevokeObjectUrl(url);
        localUrls.current.delete(url);
      }
    }
  }, []);
  useEffect(() => revokeAll, [revokeAll]);
  return { revokeUrl, trackUrl, retainOnly, revokeAll };
}

export function useFocusFrame() {
  const frameRef = useRef(0);
  const schedule = useCallback((fn: () => void) => {
    if (typeof requestAnimationFrame !== 'function') { fn(); return; }
    if (frameRef.current && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(frameRef.current);
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = 0;
      fn();
    });
  }, []);
  useEffect(() => () => {
    if (frameRef.current && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(frameRef.current);
      frameRef.current = 0;
    }
  }, []);
  return schedule;
}

export function useComposerDraft(
  sessionId: string | undefined,
  textareaRef: RefObject<HTMLTextAreaElement | null>,
  composerRef: RefObject<ComposerHandle | null>,
  getCap: () => number,
) {
  const draftKey = `strata.chat-draft.${sessionId ?? 'new'}`;
  const [draft, setDraftState] = useState(() => readSavedDraft(draftKey));
  const draftRef = useRef(draft);
  draftRef.current = draft;
  const [attachedFiles, setAttachedFiles] = useState<ComposerAttachment[]>([]);
  const attachedRef = useRef(attachedFiles);
  attachedRef.current = attachedFiles;
  const persistTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pendingDraftRef = useRef<{ key: string; value: string } | null>(null);
  const resizeFrame = useRef(0);
  const getCapRef = useRef(getCap);
  getCapRef.current = getCap;
  const expandedRef = useRef(false);
  const foldStateRef = useRef({ foldable: false, folded: false });
  const [foldState, setFoldState] = useState(foldStateRef.current);

  const scheduleResize = useCallback(() => {
    const el = textareaRef.current;
    if (!el || !el.isConnected) return;
    const cap = getCapRef.current();
    const apply = () => {
      const target = textareaRef.current;
      if (!target || !target.isConnected) return;
      const result = applyPromptHeight(target, {
        cap,
        style: typeof getComputedStyle === 'function' ? getComputedStyle(target) : null,
        expanded: expandedRef.current,
      });
      if (result.foldable !== foldStateRef.current.foldable || result.folded !== foldStateRef.current.folded) {
        foldStateRef.current = { foldable: result.foldable, folded: result.folded };
        setFoldState(foldStateRef.current);
      }
    };
    if (typeof requestAnimationFrame !== 'function') { apply(); return; }
    if (resizeFrame.current && typeof cancelAnimationFrame === 'function') cancelAnimationFrame(resizeFrame.current);
    resizeFrame.current = requestAnimationFrame(() => { resizeFrame.current = 0; apply(); });
  }, [textareaRef]);

  const toggleFold = useCallback(() => {
    expandedRef.current = !expandedRef.current;
    scheduleResize();
  }, [scheduleResize]);

  useEffect(() => {
    setDraftState(readSavedDraft(draftKey));
    setAttachedFiles([]);
    scheduleResize();
    return () => {
      if (persistTimer.current) {
        clearTimeout(persistTimer.current);
        persistTimer.current = null;
        if (pendingDraftRef.current) {
          flushDraftToStorage(pendingDraftRef.current.key, pendingDraftRef.current.value);
          pendingDraftRef.current = null;
        }
      }
      if (resizeFrame.current && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(resizeFrame.current);
        resizeFrame.current = 0;
      }
    };
  }, [draftKey, scheduleResize]);

  useEffect(() => {
    window.addEventListener('resize', scheduleResize);
    return () => window.removeEventListener('resize', scheduleResize);
  }, [scheduleResize]);

  const persistDraft = useCallback((value: string, immediate: boolean) => {
    if (persistTimer.current) { clearTimeout(persistTimer.current); persistTimer.current = null; }
    if (immediate) {
      pendingDraftRef.current = null;
      flushDraftToStorage(draftKey, value);
      return;
    }
    pendingDraftRef.current = { key: draftKey, value };
    persistTimer.current = setTimeout(() => {
      persistTimer.current = null;
      pendingDraftRef.current = null;
      flushDraftToStorage(draftKey, value);
    }, 250);
  }, [draftKey]);

  const setDraft = useCallback((value: string) => {
    if (!value) expandedRef.current = false;
    draftRef.current = value;
    setDraftState(value);
    persistDraft(value, value === '');
    scheduleResize();
  }, [persistDraft, scheduleResize]);

  const actionsRef = useRef({ setDraft, getDraft: () => draftRef.current });
  actionsRef.current = { setDraft, getDraft: () => draftRef.current };
  useEffect(() => {
    composerRef.current = actionsRef.current;
    return () => { if (composerRef.current === actionsRef.current) composerRef.current = null; };
  }, [composerRef, setDraft]);

  const clearDraft = useCallback(() => setDraft(''), [setDraft]);
  const clearAttachments = useCallback(() => setAttachedFiles([]), []);
  return { draft, draftRef, setDraft, setDraftState, attachedFiles, attachedRef, setAttachedFiles, persistDraft, scheduleResize, actionsRef, clearDraft, clearAttachments, foldable: foldState.foldable, folded: foldState.folded, toggleFold };
}

export function useSplitPane(splitRef: RefObject<HTMLDivElement | null>, sessionId: string | undefined) {
  const [splitWidth, setSplitWidth] = useState(0);
  const [previewFraction, setPreviewFraction] = useState(() => {
    try {
      const saved = localStorage.getItem(PREVIEW_SPLIT_KEY);
      const parsed = saved ? Number(saved) : Number.NaN;
      return Number.isFinite(parsed) && parsed > 0 && parsed < 1 ? parsed : DEFAULT_PREVIEW_FRACTION;
    } catch {
      return DEFAULT_PREVIEW_FRACTION;
    }
  });
  useEffect(() => {
    if (!Number.isFinite(previewFraction) || previewFraction <= 0 || previewFraction >= 1) return undefined;
    const timer = setTimeout(() => {
      try { localStorage.setItem(PREVIEW_SPLIT_KEY, String(previewFraction)); } catch { }
    }, 180);
    return () => clearTimeout(timer);
  }, [previewFraction]);
  useEffect(() => {
    const node = splitRef.current;
    if (!node || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(entries => {
      const entry = entries[0];
      if (entry && Number.isFinite(entry.contentRect.width)) setSplitWidth(entry.contentRect.width);
    });
    ro.observe(node);
    return () => ro.disconnect();
  }, [splitRef, sessionId]);
  const [expanded, setExpanded] = useState(false);
  useEffect(() => { setExpanded(false); }, [sessionId]);
  useEffect(() => {
    if (!expanded) return;
    const exit = (e: KeyboardEvent) => {
      if (isImeComposingEvent(e)) return;
      if (e.key === 'Escape') setExpanded(false);
    };
    document.addEventListener('keydown', exit);
    return () => document.removeEventListener('keydown', exit);
  }, [expanded]);
  return { splitWidth, previewFraction, setPreviewFraction, expanded, setExpanded };
}

export function useJustFinished(streaming: boolean): boolean {
  const [justFinished, setJustFinished] = useState(false);
  const wasStreaming = useRef(false);
  useEffect(() => {
    if (wasStreaming.current && !streaming) {
      setJustFinished(true);
      const t = setTimeout(() => setJustFinished(false), 700);
      wasStreaming.current = streaming;
      return () => clearTimeout(t);
    }
    wasStreaming.current = streaming;
    return undefined;
  }, [streaming]);
  return justFinished;
}

export function useFocusModeNav(
  focusMode: boolean,
  scroller: RefObject<HTMLDivElement | null>,
  pinned: MutableRefObject<boolean>,
  setAwayFromBottom: (v: boolean) => void,
) {
  useEffect(() => {
    if (!focusMode) return undefined;
    const onKey = (e: KeyboardEvent) => {
      if (isImeComposingEvent(e)) return;
      const el = scroller.current;
      if (!el || !el.isConnected) return;
      const atLatest = () => {
        pinned.current = true;
        el.scrollTo({ top: el.scrollHeight, behavior: scrollBehavior() });
      };
      if ((e.metaKey || e.ctrlKey) && e.key === 'ArrowDown') {
        e.preventDefault();
        atLatest();
        return;
      }
      if (!e.altKey || (e.key !== 'ArrowUp' && e.key !== 'ArrowDown')) return;
      e.preventDefault();
      const turns = el.querySelectorAll<HTMLElement>('.st-msg--user');
      if (!turns.length) return;
      const top = el.scrollTop;
      const TURN_OFFSET = 16;
      const seen = TURN_OFFSET + 24;
      let next: HTMLElement | undefined;
      if (e.key === 'ArrowDown') {
        for (let i = 0; i < turns.length; i++) {
          if (turns[i].offsetTop > top + seen) { next = turns[i]; break; }
        }
      } else {
        for (let i = turns.length - 1; i >= 0; i--) {
          if (turns[i].offsetTop < top - seen) { next = turns[i]; break; }
        }
      }
      if (next) {
        pinned.current = false;
        el.scrollTo({ top: Math.max(0, next.offsetTop - TURN_OFFSET), behavior: scrollBehavior() });
        setAwayFromBottom(true);
      } else if (e.key === 'ArrowDown') {
        atLatest();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [focusMode, scroller, pinned, setAwayFromBottom]);
}

export function useComposerClearance(wrapRef: RefObject<HTMLDivElement | null>) {
  useEffect(() => {
    const el = wrapRef.current;
    const host = el?.closest<HTMLElement>('.chatcol');
    if (!el || !host || typeof ResizeObserver === 'undefined') return undefined;
    const syncClearance = () => {
      if (!el.isConnected || !host.isConnected) return;
      const wrapBox = el.getBoundingClientRect();
      const rawScale = el.offsetWidth > 0 && wrapBox.width > 0 ? wrapBox.width / el.offsetWidth : 1;
      const scale = Number.isFinite(rawScale) && rawScale > 0 ? rawScale : 1;
      const h = Math.ceil(wrapBox.height / scale);
      if (Number.isFinite(h) && h > 0) host.style.setProperty('--st-composer-clearance', `${h + 28}px`);
      const capsule = el.querySelector<HTMLElement>('.st-composer');
      if (capsule && wrapBox.height > 0) {
        const capBox = capsule.getBoundingClientRect();
        const under = Math.max(12, Math.ceil((wrapBox.bottom - capBox.bottom) / scale) + 6);
        if (Number.isFinite(under)) host.style.setProperty('--st-under-composer', `${under}px`);
      }
    };
    syncClearance();
    const ro = new ResizeObserver(syncClearance);
    ro.observe(el);
    return () => ro.disconnect();
  }, [wrapRef]);
}

export function useSlashOutsideClick(
  slashQuery: string | null,
  slashHostRef: RefObject<HTMLDivElement | null>,
  textareaRef: RefObject<HTMLTextAreaElement | null>,
  onDismiss: () => void,
) {
  useEffect(() => {
    if (slashQuery === null) return;
    const outside = (event: PointerEvent) => {
      const target = event.target;
      if ((target instanceof Node && slashHostRef.current?.contains(target)) || target === textareaRef.current) return;
      onDismiss();
    };
    document.addEventListener('pointerdown', outside);
    return () => document.removeEventListener('pointerdown', outside);
  }, [slashQuery, slashHostRef, textareaRef, onDismiss]);
}
