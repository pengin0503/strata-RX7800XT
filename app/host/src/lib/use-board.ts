import { useEffect, useMemo, useState } from 'react';
import { api } from './client';
import { boardCards, boardNeedCount, type BoardPending, type BoardResult } from './board';
import { liveChatIds, loopChatIds, useStore } from './store';
import type { Task } from './tasks';

/**
 * What the board and the sidebar's count read: the host's tasks and its waiting approvals (asked every few seconds, by one timer however
 * many parts of the page use them), turned into cards together with the chats in this browser.
 */
interface Shared { tasks: Task[]; pending: BoardPending[] | null; ready: boolean; error: string }
let shared: Shared = { tasks: [], pending: null, ready: false, error: '' };
let lastSharedSig = '';
const listeners = new Set<() => void>();
let timer: ReturnType<typeof setInterval> | null = null;
let inFlight = false;
let queued = false;
const isHidden = () => typeof document !== 'undefined' && document.visibilityState === 'hidden';

function commitShared(next: Shared): boolean {
  let sig = '';
  try { sig = JSON.stringify(next); } catch { sig = String(Date.now()); }
  if (sig === lastSharedSig) return false;
  lastSharedSig = sig;
  shared = next;
  return true;
}

async function refresh() {
  if (inFlight) return;
  inFlight = true;
  let changed = false;
  try {
    const [tasks, waiting] = await Promise.all([
      api.get<{ tasks: Task[] }>('/api/tasks'),
      api.get<{ chats: { chatId: string; folder: string | null; pending: { callId: string; at: number }[] }[] }>('/api/agent/pending').catch(() => null),
    ]);
    changed = commitShared({
      tasks: Array.isArray(tasks?.tasks) ? tasks.tasks : [],
      // Unknown (the host did not answer) is not the same as "nothing waits": the chats' own cards are trusted then.
      pending: waiting && Array.isArray(waiting.chats) ? waiting.chats.filter(c => c && Array.isArray(c.pending)).map(c => { const times = c.pending.map(p => p.at).filter(Number.isFinite); const prevAt = shared.pending?.find(p => p.chatId === c.chatId)?.at; return { chatId: c.chatId, folder: c.folder, callIds: c.pending.map(p => p.callId), at: times.length ? Math.min(...times) : (prevAt ?? Date.now()) }; }) : null,
      ready: true, error: '',
    });
  } catch (e) {
    changed = commitShared({ ...shared, ready: true, error: e instanceof Error ? e.message : String(e) });
  } finally {
    inFlight = false;
    if (changed) {
      for (const l of [...listeners]) { try { l(); } catch { /* ignore listener error */ } }
    }
    if (queued) {
      queued = false;
      if (listeners.size) void refresh();
    }
  }
}

/** Ask now (after an action), instead of waiting for the next tick. */
export function refreshBoard() {
  if (inFlight) { queued = true; return; }
  void refresh();
}
const pollBoard = () => { if (!isHidden()) void refresh(); };
const onBoardVisibility = () => { if (!isHidden() && listeners.size) void refresh(); };

function subscribe(listener: () => void) {
  listeners.add(listener);
  if (listeners.size === 1) {
    if (!isHidden()) void refresh();
    if (!timer) timer = setInterval(pollBoard, 4000);
    if (typeof window !== 'undefined') window.addEventListener('strata:tasks', refreshBoard);
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onBoardVisibility);
  }
  return () => {
    listeners.delete(listener);
    if (!listeners.size) {
      queued = false;
      if (timer) {
        clearInterval(timer);
        timer = null;
      }
      if (typeof window !== 'undefined') window.removeEventListener('strata:tasks', refreshBoard);
      if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onBoardVisibility);
    }
  };
}

/** Sidebar badge count only: skips plainLine() regexes and card construction during 11 Hz streaming. */
export function useBoardNeed(): number {
  const [, tick] = useState(0);
  useEffect(() => subscribe(() => tick(n => n + 1)), []);
  const sessions = useStore(s => s.sessions), live = useStore(s => s.liveChats);
  const [minute, setMinute] = useState(() => Math.floor(Date.now() / 60_000));
  useEffect(() => { const t = setInterval(() => { if (!isHidden()) setMinute(Math.floor(Date.now() / 60_000)); }, 30_000); return () => clearInterval(t); }, []);
  return useMemo(
    () => boardNeedCount({ tasks: shared.tasks, sessions, liveChats: liveChatIds(), loopChats: loopChatIds(), pending: shared.pending, now: Date.now() }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [shared, sessions, live, minute],
  );
}

export function useBoard(): { board: BoardResult; ready: boolean; error: string; tasks: Task[] } {
  const [, tick] = useState(0);
  useEffect(() => subscribe(() => tick(n => n + 1)), []);
  const sessions = useStore(s => s.sessions), activeSession = useStore(s => s.activeSession), live = useStore(s => s.liveChats);
  // The clock moves the "waiting 4 min" labels and the seven-day window on, without needing a new fetch.
  const [minute, setMinute] = useState(() => Math.floor(Date.now() / 60_000));
  useEffect(() => { const t = setInterval(() => { if (!isHidden()) setMinute(Math.floor(Date.now() / 60_000)); }, 30_000); return () => clearInterval(t); }, []);
  const board = useMemo(
    () => boardCards({ tasks: shared.tasks, sessions, liveChats: liveChatIds(), loopChats: loopChatIds(), pending: shared.pending, activeSession, now: Date.now() }),
    // `live` (how many chats are mid-turn) changes whenever a turn starts or ends; the shared snapshot changes by object identity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [shared, sessions, activeSession, live, minute],
  );
  return { board, ready: shared.ready, error: shared.error, tasks: shared.tasks };
}
