import { useEffect, useSyncExternalStore } from 'react';
import { api } from './client';

export interface BrowserViewport {
  width: number;
  height: number;
  preset: 'desktop' | 'tablet' | 'mobile' | 'custom';
}

export interface BrowserCursor {
  x: number;
  y: number;
  visible: boolean;
  label: string | null;
  clicking: boolean;
  clickSeq: number;
}

export interface BrowserHighlight {
  x: number;
  y: number;
  width: number;
  height: number;
  label?: string;
  tone?: 'inspect' | 'warn' | 'ok';
}

export interface BrowserStep {
  id: string;
  at: number;
  kind: string;
  label: string;
  detail?: string;
}

export interface BrowserViewState {
  sessionId: string;
  active: boolean;
  status: 'browsing' | 'inspecting' | 'updating' | 'idle';
  url: string;
  displayUrl: string;
  title: string;
  isLocalStage: boolean;
  stageHtml: string | null;
  viewport: BrowserViewport;
  cursor: BrowserCursor;
  highlight: BrowserHighlight | null;
  steps: BrowserStep[];
  consoleErrors: string[];
  updatedAt: number;
  frame?: string | null;
}

const views = new Map<string, BrowserViewState>();
const fetched = new Set<string>();
const listeners = new Set<() => void>();

function subscribeBrowserViews(fn: () => void): () => void {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}

function notify() {
  for (const fn of [...listeners]) {
    try { fn(); } catch { /* ignore listener error */ }
  }
}

export function browserTabId(sessionId: string): string {
  return `browser:${sessionId}`;
}

function validViewport(v: unknown): v is BrowserViewport {
  return Boolean(
    v && typeof v === 'object'
    && Number.isFinite((v as BrowserViewport).width) && (v as BrowserViewport).width > 0
    && Number.isFinite((v as BrowserViewport).height) && (v as BrowserViewport).height > 0,
  );
}

function validCursor(c: unknown): c is BrowserCursor {
  return Boolean(
    c && typeof c === 'object'
    && Number.isFinite((c as BrowserCursor).x)
    && Number.isFinite((c as BrowserCursor).y),
  );
}

export function applyBrowserViewEvent(raw: unknown): void {
  if (!raw || typeof raw !== 'object') return;
  const incoming = raw as Partial<BrowserViewState>;
  const sid = typeof incoming.sessionId === 'string' ? incoming.sessionId : '';
  if (!sid) return;
  const prev = views.get(sid);
  const active = incoming.active === true;
  const next: BrowserViewState = {
    sessionId: sid,
    active,
    status: incoming.status ?? prev?.status ?? 'browsing',
    url: typeof incoming.url === 'string' ? incoming.url : (prev?.url ?? ''),
    displayUrl: typeof incoming.displayUrl === 'string' ? incoming.displayUrl : (prev?.displayUrl ?? ''),
    title: typeof incoming.title === 'string' ? incoming.title : (prev?.title ?? 'Live Browser'),
    isLocalStage: typeof incoming.isLocalStage === 'boolean' ? incoming.isLocalStage : (prev?.isLocalStage ?? false),
    stageHtml: active ? (incoming.stageHtml !== undefined ? incoming.stageHtml : (prev?.stageHtml ?? null)) : null,
    viewport: validViewport(incoming.viewport) ? incoming.viewport : (prev?.viewport ?? { width: 1280, height: 800, preset: 'desktop' }),
    cursor: validCursor(incoming.cursor) ? incoming.cursor : (prev?.cursor ?? { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 }),
    highlight: active ? (incoming.highlight !== undefined ? incoming.highlight : (prev?.highlight ?? null)) : null,
    steps: Array.isArray(incoming.steps) ? incoming.steps : (prev?.steps ?? []),
    consoleErrors: Array.isArray(incoming.consoleErrors) ? incoming.consoleErrors : (prev?.consoleErrors ?? []),
    updatedAt: typeof incoming.updatedAt === 'number' && Number.isFinite(incoming.updatedAt) ? incoming.updatedAt : Date.now(),
    frame: active ? (typeof incoming.frame === 'string' && incoming.frame ? incoming.frame : prev?.frame ?? null) : null,
  };
  views.set(sid, next);
  fetched.add(sid);
  notify();
}

export function useBrowserView(sessionId: string | undefined): BrowserViewState | null {
  const view = useSyncExternalStore(
    subscribeBrowserViews,
    () => (sessionId ? views.get(sessionId) ?? null : null),
    () => null,
  );

  useEffect(() => {
    if (!sessionId || fetched.has(sessionId)) return;
    let cancelled = false;
    let settled = false;
    fetched.add(sessionId);
    api.get<{ state: BrowserViewState | null }>(`/api/visual-browser/state?sessionId=${encodeURIComponent(sessionId)}`)
      .then(res => {
        settled = true;
        if (!cancelled && fetched.has(sessionId) && res?.state) applyBrowserViewEvent(res.state);
      })
      .catch(() => {
        settled = true;
        if (!views.has(sessionId)) fetched.delete(sessionId);
      });
    return () => {
      cancelled = true;
      if (!settled && !views.has(sessionId)) fetched.delete(sessionId);
    };
  }, [sessionId]);

  return view;
}

export async function setBrowserViewport(sessionId: string, preset: 'desktop' | 'tablet' | 'mobile'): Promise<void> {
  const res = await api.post<{ state: BrowserViewState | null }>('/api/visual-browser/viewport', { sessionId, preset });
  if (res?.state) applyBrowserViewEvent(res.state);
}

export function hasActiveBrowserView(sessionId: string): boolean {
  return views.get(sessionId)?.active === true;
}

export function forgetBrowserView(sessionId: string): void {
  const had = views.delete(sessionId);
  fetched.delete(sessionId);
  if (had) notify();
}

export function getBrowserViewState(sessionId: string): BrowserViewState | null {
  return views.get(sessionId) ?? null;
}

export async function closeBrowserSession(sessionId: string): Promise<void> {
  forgetBrowserView(sessionId);
  await api.post('/api/visual-browser/close', { sessionId }).catch(() => undefined);
}
