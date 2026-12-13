import { api, ApiError } from './client';
import { shortTitle } from './title-text';
import { addToQuotes } from './quotes';
import type { AgentAnswer, AgentAsk } from './agent-ask';
import { showcaseMessages, SHOWCASE_AGENTS } from './chat-showcase';
import { LOOP_USAGE, type LoopCommand } from './loop';
import { LoopScheduler } from './loop-runner';
import { planApprove } from './plan';
import { forkFields, isForkJob, TIME_SKIP_DURATION, timeSkipTabId, withTimeSkipResult, type TimeSkipFile, type TimeSkipJob, type TimeSkipRun, type TimeSkipVersion } from './time-skip';
import { PREVIEW_EXAMPLES } from './artifacts';
import { deleteStoredChatPhotos, dropChatPhotoQueue } from './chat-photos';
import { taskHandoverMessage, taskHandoverTitle, chatHandoverMessage, chatHandoverTitle } from './task-handover';
import type { Task } from './tasks';
import { copyChatFolder, folderCopied } from './chat-folder';
import { saveUiResumeSnapshot } from './ui-resume';
import { closeBrowserSession, forgetBrowserView, hasActiveBrowserView } from './browser-view';
import { createSessionWriter, exportSessions, PENDING_KEY, type SaveResult } from './session-persist';
import { createHttpTransport, keepLastMomentCopy } from './chat-sync';
import { copyText } from './clipboard';
import { tr } from './i18n';
import { navigate, type Route } from './router';
import { moveSessionToWorkspace, workspaceIdForSession } from './session-workspace';
import {
  browserStorage,
  plainTimeSkipError,
  safeSessionStorageSet,
  uid,
  type LiveTurn,
  type StoreCore,
  type Toast,
} from './store-types';
import type { Session, ToolCall } from './types';

export interface SessionsDeps {
  pushToast: (tone: Toast['tone'], title: string, body?: string, action?: Toast['action']) => string;
  dismissToast: (id: string) => void;
  go: (route: Route, param?: string) => void;
  loadWorkspaceFiles: () => Promise<void>;
  newSession: () => Session;
  sendMessage: (text: string, options?: Record<string, unknown>) => Promise<void>;
  answerAgentTool: (sessionId: string, messageId: string, tool: ToolCall, approved: boolean) => void;
  takeOverTurns: () => Promise<void>;
  pruneExpiredArchivedSessions: () => number;
  releasedMessages: Map<string, string[]>;
}

const TS_TERMINAL = ['completed', 'cancelled', 'failed', 'interrupted'];
const TS_WORKING = () => tr('Working on a copy of your files. Follow the progress in the sidebar.');
const TS_READY = () => tr('The result is ready. Switch between Original and Updated, or compare them side by side.');

export function createSessionsController(core: StoreCore, deps: SessionsDeps) {
  const chatTransport = createHttpTransport();
  let saveToast: string | null = null;
  /** Tracks sessions deleted locally so an in-flight applyChatChange GET cannot resurrect them. */
  const locallyDeletedSessions = new Set<string>();

  const sessionWriter = createSessionWriter({
    transport: chatTransport,
    delayMs: 15_000,
    maxDelayMs: 30_000,
    enabled: false,
    onResult: (result: SaveResult) => {
      const state = core.getState();
      if (result.ok) {
        browserStorage.removeItem(PENDING_KEY);
        if (state.sessionSave) core.set({ sessionSave: null });
        if (saveToast) { deps.dismissToast(saveToast); saveToast = null; }
        return;
      }
      const real = result.failed.filter(f => f.reason !== 'offline');
      if (!real.length) return;
      const failedIds = sessionWriter.unsaved().map(s => s.id);
      const reason = real[0].reason === 'offline' ? 'other' : real[0].reason;
      const was = state.sessionSave;
      if (!was || was.reason !== reason || was.failedIds.join() !== failedIds.join()) {
        core.set({ sessionSave: { failedIds, reason } });
      }
      if (!was && !saveToast) {
        saveToast = deps.pushToast(
          'error',
          'Some chats could not be saved',
          tr("Strata's chat storage is full, so the newest changes to {0} chat(s) are only in this window. Delete old chats to make room; they then save by themselves.", [failedIds.length]),
          {
            label: 'Copy unsaved chats',
            run: () => {
              const text = unsavedSessionsJson();
              if (text) {
                try {
                  void Promise.resolve(copyText(text, '', { toast: (tone, title, body) => { deps.pushToast(tone, title, body || undefined); } }))
                    .catch(() => { deps.pushToast('error', 'Could not copy unsaved chats'); });
                } catch { deps.pushToast('error', 'Could not copy unsaved chats'); }
              }
            },
          },
        );
      }
    },
  });

  function unsavedSessionsJson(): string | null {
    const unsaved = sessionWriter.unsaved();
    return unsaved.length ? exportSessions(unsaved) : null;
  }

  function persistSessions(sessions: Session[], soon = false) {
    sessionWriter.schedule(sessions);
    if (!soon) void sessionWriter.flush();
  }

  function flushSessions(): Promise<SaveResult> {
    return sessionWriter.flush();
  }

  function leavingPage() {
    // Drain any pending rAF-coalesced stream buffers so tokens are not lost on unmount/pagehide.
    for (const turn of core.liveTurns.values()) {
      try { turn.flush?.(); } catch { /* ignore */ }
    }
    const state = core.getState();
    try {
      saveUiResumeSnapshot({
        activeSession: state.activeSession,
        remoteModel: state.remoteModel,
        previewOpen: state.sessions.find(s => s.id === state.activeSession)?.previewOpen ?? null,
      });
    } catch { /* restricted WebKitGTK storage */ }
    void sessionWriter.flush();
    const unconfirmed = sessionWriter.notOnHost();
    if (unconfirmed.length) {
      try { keepLastMomentCopy(browserStorage, unconfirmed); } catch { /* restricted storage */ }
    }
  }

  if (typeof window !== 'undefined' && typeof document !== 'undefined' && window.addEventListener) {
    window.addEventListener('pagehide', leavingPage);
    document.addEventListener?.('visibilitychange', () => { if (document.visibilityState === 'hidden') leavingPage(); });
    const archiveSweep = setInterval(() => { deps.pruneExpiredArchivedSessions(); }, 60 * 60 * 1000);
    (archiveSweep as unknown as { unref?: () => void }).unref?.();
  }

  async function applyChatChange(id: string, rev: number | null, deleted: boolean) {
    const state = core.getState();
    const here = state.sessions.find(s => s.id === id);
    if (deleted) {
      locallyDeletedSessions.delete(id);
      const damaged = state.damagedChats.includes(id) ? state.damagedChats.filter(d => d !== id) : null;
      if (here && !core.liveTurns.has(id) && !sessionWriter.dirty(here)) {
        sessionWriter.forget(id);
        core.set({
          sessions: state.sessions.filter(s => s.id !== id),
          ...(state.activeSession === id ? { activeSession: null } : {}),
          ...(damaged ? { damagedChats: damaged } : {}),
        });
      } else if (damaged) {
        core.set({ damagedChats: damaged });
      }
      return;
    }
    if (locallyDeletedSessions.has(id)) return;
    if (rev !== null && sessionWriter.rev(id) >= rev) return;
    if (here && (core.liveTurns.has(id) || sessionWriter.dirty(here))) return;
    const got = await chatTransport.get(id).catch(() => null);
    if (!got) return;
    if (locallyDeletedSessions.has(id)) return;
    const latestState = core.getState();
    const fresh = latestState.sessions.find(s => s.id === id);
    if (fresh && (core.liveTurns.has(id) || sessionWriter.dirty(fresh))) return;
    const repaired = core.fixSession(got.session);
    sessionWriter.adopt(repaired, got.rev);
    const next = fresh
      ? latestState.sessions.map(s => (s.id === id ? repaired : s))
      : [...latestState.sessions, repaired].sort((a, b) => (a.createdAt < b.createdAt ? 1 : -1));
    core.set({ sessions: next });
  }

  async function syncChatsFromHost() {
    const list = await chatTransport.list().catch(() => null);
    if (!list) return;
    const onHost = new Set(list.chats.map(c => c.id));
    for (const entry of list.chats) await applyChatChange(entry.id, entry.rev, false);
    for (const s of core.getState().sessions) {
      if (!onHost.has(s.id) && sessionWriter.rev(s.id) > 0) await applyChatChange(s.id, null, true);
    }
    core.set({ damagedChats: list.damaged ?? [], newerChats: list.newer ?? [] });
    sessionWriter.enable();
  }

  function patchSession(id: string, fn: (s: Session) => Session, soon = true) {
    const cur = core.getState().sessions;
    let found = false;
    const sessions = cur.map((s) => {
      if (s.id !== id) return s;
      found = true;
      return fn(s);
    });
    if (!found) return;
    persistSessions(sessions, soon);
    core.set({ sessions });
  }

  /* --------------------------------------------------- parked / quotes / asks */

  function parkMessage(sessionId: string, text: string) {
    const clean = text.trim();
    if (!clean) return;
    core.set(s => ({ parked: { ...s.parked, [sessionId]: [...(s.parked[sessionId] ?? []), clean] } }));
  }

  function takeParked(sessionId: string, index = 0): string | undefined {
    const list = core.getState().parked[sessionId] ?? [];
    if (index < 0 || index >= list.length) return undefined;
    const rest = list.filter((_, i) => i !== index);
    const next = { ...core.getState().parked };
    if (rest.length) next[sessionId] = rest; else delete next[sessionId];
    core.set({ parked: next });
    return list[index];
  }

  function addQuote(sessionId: string, text: string, messageId: string, role: 'user' | 'assistant') {
    const state = core.getState();
    const list = state.quotes[sessionId] ?? [];
    const next = addToQuotes(list, { text, messageId, role });
    if (next.length !== list.length) core.set({ quotes: { ...state.quotes, [sessionId]: next } });
  }

  function removeQuote(sessionId: string, id: string) {
    const state = core.getState();
    const rest = (state.quotes[sessionId] ?? []).filter(q => q.id !== id);
    const next = { ...state.quotes };
    if (rest.length) next[sessionId] = rest; else delete next[sessionId];
    core.set({ quotes: next });
  }

  function clearQuotes(sessionId: string) {
    const state = core.getState();
    if (!state.quotes[sessionId]) return;
    const next = { ...state.quotes };
    delete next[sessionId];
    core.set({ quotes: next });
  }

  function setAsks(sessionId: string, list: AgentAsk[]) {
    const next = { ...core.getState().agentAsks };
    if (list.length) next[sessionId] = list; else delete next[sessionId];
    core.set({ agentAsks: next });
  }

  function removeAgentAsk(sessionId: string, callId?: string) {
    const cur = core.getState().agentAsks[sessionId];
    const rest = callId === undefined ? [] : (cur ?? []).filter(a => a.callId !== callId);
    if ((cur?.length ?? 0) !== rest.length) setAsks(sessionId, rest);
  }

  async function answerAgentAsk(sessionId: string, callId: string, answers: AgentAnswer[] | null) {
    try {
      await api.post('/api/chat/answer', { sessionId, callId, ...(answers ? { answers } : { skip: true }) });
      removeAgentAsk(sessionId, callId);
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) {
        removeAgentAsk(sessionId, callId);
        deps.pushToast('info', 'Question closed', error.message || 'That question was already answered, or the assistant moved on.');
        return;
      }
      throw error;
    }
  }

  /* ---------------------------------------------------------- session CRUD */

  function togglePin(id: string) {
    const sessions = core.getState().sessions.map((s) => (s.id === id ? { ...s, pinned: !s.pinned } : s));
    persistSessions(sessions);
    core.set({ sessions });
  }

  function setChatPreferences(id: string | undefined, preferences: NonNullable<Session['preferences']>) {
    const sessionId = id ?? deps.newSession().id;
    patchSession(sessionId, s => ({ ...s, preferences: { ...s.preferences, ...preferences } }), false);
    if (preferences.mode && core.liveTurns.get(sessionId)?.agent) {
      void api.post('/api/chat/mode', { sessionId, mode: preferences.mode }).catch(() => undefined);
    }
  }

  function setPreviewTabClosed(sessionId: string | undefined, artifactId: string, closed: boolean, selected: string | null) {
    if (!sessionId) return;
    patchSession(sessionId, s => ({
      ...s,
      closedPreviews: closed ? [...new Set([...(s.closedPreviews ?? []), artifactId])] : (s.closedPreviews ?? []).filter(id => id !== artifactId),
      previewOpen: selected ?? undefined,
    }), false);
  }

  function setPreviewPanelClosed(sessionId: string | undefined) {
    if (!sessionId) return;
    if (hasActiveBrowserView(sessionId)) void closeBrowserSession(sessionId);
    patchSession(sessionId, s => (s.previewOpen === undefined ? s : { ...s, previewOpen: undefined }), false);
  }

  function createChatShowcase() {
    const session = deps.newSession();
    const at = new Date().toISOString();
    patchSession(session.id, s => ({
      ...s, title: 'Chat showcase · code, tools & media', showcase: true, statsAvailable: true,
      tokensIn: 28000000, tokensOut: 4000000, messages: showcaseMessages(at), agents: SHOWCASE_AGENTS, showcaseAgentStates: true,
    }));
    deps.go('chat', session.id);
  }

  function createSubagentExample() {
    const session = deps.newSession();
    const now = Date.now();
    patchSession(session.id, s => ({
      ...s, title: 'Subagent preview', showcase: true, showcaseAgentStates: true,
      agents: [
        { id: 'example-layout', name: 'Layout review', description: 'Checking spacing and component alignment.', status: 'working', durationMs: 39000, tokens: 12600, updatedAt: now },
        { id: 'example-interactions', name: 'Interaction review', description: 'Checking menus, controls and keyboard navigation.', status: 'working', durationMs: 21000, tokens: 8400, updatedAt: now },
        { id: 'example-copy', name: 'Copy review', description: 'Labels and descriptions reviewed.', status: 'completed', durationMs: 18000, tokens: 4200, updatedAt: now },
      ],
      messages: [{ id: uid('m'), role: 'assistant', at: new Date(now).toISOString(), example: true, content: 'Open the subagent count above to inspect this example run. Each row shows status, token usage and elapsed time.' }],
    }));
    deps.go('chat', session.id);
  }

  function createPreviewExamples() {
    const session = deps.newSession();
    const at = new Date().toISOString();
    patchSession(session.id, s => ({
      ...s, title: 'Design review · six previews', previewOpen: 'sample-website',
      messages: [
        { id: uid('m'), role: 'user', at, content: 'Open six different output types so I can iterate on the preview design.' },
        { id: uid('m'), role: 'assistant', at, demo: true, content: 'Here is a design-review workspace for Fieldnotes: a website, PDF, Markdown brief, cover image, TypeScript file and release table.\n\nAll six are loaded in the panel on the right. Switch tabs to explore each view while keeping this conversation in place.', artifacts: PREVIEW_EXAMPLES },
      ],
    }));
    deps.go('chat', session.id);
  }

  function continueTaskInNewChat(task: Task) {
    const session = deps.newSession();
    deps.go('chat', session.id);
    void deps.sendMessage(taskHandoverMessage(task), { title: taskHandoverTitle(task), markdown: true });
  }

  function markRead(id: string) {
    const at = new Date().toISOString();
    const sessions = core.getState().sessions.map((s) => (s.id === id ? { ...s, lastReadAt: at } : s));
    persistSessions(sessions);
    core.set({ sessions });
  }

  function selectSession(id: string) {
    const state = core.getState();
    const target = state.sessions.find(s => s.id === id);
    const workspace = workspaceIdForSession(state.workspaces, target);
    const change = workspace && workspace !== state.activeWorkspace;
    core.set(change ? { activeSession: id, activeWorkspace: workspace } : { activeSession: id });
    try {
      saveUiResumeSnapshot({ activeSession: id, remoteModel: core.getState().remoteModel, previewOpen: target?.previewOpen ?? null });
    } catch { /* restricted storage */ }
    if (change) void deps.loadWorkspaceFiles();
    markRead(id);
  }

  function deleteSession(id: string) {
    locallyDeletedSessions.add(id);
    // Abort any live turn for this session so streaming/liveChats never stay stuck.
    const activeTurn = core.liveTurns.get(id);
    if (activeTurn) {
      activeTurn.abort.abort();
      core.markTurn(id, null, activeTurn);
    }
    loopScheduler.stop(id);
    deps.releasedMessages.delete(id);
    removeAgentAsk(id);
    clearQuotes(id);
    for (const key of [...timeSkipTimers.keys()]) {
      if (key.startsWith(`${id}:`)) {
        clearTimeout(timeSkipTimers.get(key));
        timeSkipTimers.delete(key);
      }
    }
    const state = core.getState();
    const removed = state.sessions.find((s) => s.id === id);
    const sessions = state.sessions.filter((s) => s.id !== id);
    const parked = { ...state.parked };
    delete parked[id];
    persistSessions(sessions);
    core.set({
      sessions,
      parked,
      activeSession: state.activeSession === id ? (sessions[0]?.id ?? null) : state.activeSession,
    });
    if (hasActiveBrowserView(id)) void closeBrowserSession(id);
    else forgetBrowserView(id);
    dropChatPhotoQueue(id);
    if (removed) {
      const keptPhotoIds = new Set(sessions.flatMap(s => s.messages.flatMap(m => (m.photos ?? []).map(p => p.id))));
      const orphanPhotoIds = removed.messages.flatMap(m => (m.photos ?? []).map(p => p.id)).filter(pid => !keptPhotoIds.has(pid));
      if (orphanPhotoIds.length) void deleteStoredChatPhotos(orphanPhotoIds);
    }
    void api.post('/api/agent/chat/forget', { chatId: id }).catch(() => undefined);
  }

  function moveSession(id: string, workspaceId: string): boolean {
    const state = core.getState();
    const result = moveSessionToWorkspace(state.sessions, id, state.workspaces, workspaceId, new Set(liveChatIds()));
    if (result.refused) return false;
    persistSessions(result.sessions);
    const follow = state.activeSession === id && state.activeWorkspace !== workspaceId;
    core.set(follow ? { sessions: result.sessions, activeWorkspace: workspaceId } : { sessions: result.sessions });
    if (follow) void deps.loadWorkspaceFiles();
    return true;
  }

  function renameSession(id: string, title: string) {
    const sessions = core.getState().sessions.map((s) => (s.id === id ? { ...s, title, defaultTitle: false } : s));
    persistSessions(sessions);
    core.set({ sessions });
  }

  function dismissAgent(sessionId: string, agentId: string) {
    patchSession(sessionId, s => ({
      ...s,
      agents: (s.agents ?? []).filter(a => a.id !== agentId),
      dismissedAgentIds: [...new Set([...(s.dismissedAgentIds ?? []), agentId])].slice(-200),
    }), false);
  }

  /* --------------------------------------------------------------- Time-skip */

  const timeSkipTimers = new Map<string, ReturnType<typeof setTimeout>>();

  function scheduleTimeSkip(sessionId: string, run: TimeSkipRun) {
    const timerId = `${sessionId}:${run.id}`;
    clearTimeout(timeSkipTimers.get(timerId));
    if (run.completedAt || run.job) return;
    timeSkipTimers.set(timerId, setTimeout(() => {
      timeSkipTimers.delete(timerId);
      const session = core.getState().sessions.find(s => s.id === sessionId);
      const current = session?.timeSkips?.find(r => r.id === run.id);
      if (!current || current.startedAt !== run.startedAt || !session?.messages.some(m => m.timeSkipId === run.id && m.role === 'assistant')) return;
      patchSession(sessionId, s => ({
        ...s,
        updatedAt: new Date().toISOString(),
        timeSkips: s.timeSkips?.map(r => (r.id === run.id ? { ...r, completedAt: run.startedAt + TIME_SKIP_DURATION } : r)),
        messages: s.messages.map(m => (m.timeSkipId === run.id && m.role === 'assistant' ? { ...m, content: 'The updated result is ready. Switch between Original and Updated, or compare them side by side. This example uses sample outputs and simulated checks.' } : m)),
      }));
    }, Number.isFinite(run.startedAt) ? Math.max(0, run.startedAt + TIME_SKIP_DURATION - Date.now()) : 0));
  }

  function replayTimeSkip(sessionId: string, runId: string) {
    const run = core.getState().sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
    if (!run) return;
    const next = { ...run, startedAt: Date.now(), completedAt: undefined, retainedVersion: undefined };
    patchSession(sessionId, s => ({
      ...s,
      timeSkips: s.timeSkips?.map(r => (r.id === runId ? next : r)),
      messages: s.messages.map(m => (m.timeSkipId === runId && m.role === 'assistant' ? { ...m, content: 'Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks.' } : m)),
    }));
    scheduleTimeSkip(sessionId, next);
  }

  function setTimeSkipResult(sessionId: string, runId: string, version: TimeSkipVersion) {
    const run = core.getState().sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
    if (!run) return;
    if (run.job) { void keepTimeSkip(sessionId, runId, version); return; }
    const next = withTimeSkipResult(run, version, Date.now());
    if (next === run) return;
    patchSession(sessionId, s => ({ ...s, timeSkips: s.timeSkips?.map(r => (r.id === runId ? next : r)) }));
  }

  function patchRun(sessionId: string, runId: string, fn: (run: TimeSkipRun) => TimeSkipRun, content?: string) {
    patchSession(sessionId, s => ({
      ...s,
      updatedAt: new Date().toISOString(),
      timeSkips: s.timeSkips?.map(r => (r.id === runId ? fn(r) : r)),
      messages: content === undefined ? s.messages : s.messages.map(m => (m.timeSkipId === runId && m.role === 'assistant' ? { ...m, content } : m)),
    }));
  }

  function applyTimeSkipEvent(data: Record<string, unknown>) {
    const id = typeof data.id === 'string' ? data.id : '';
    if (!id) return;
    for (const session of core.getState().sessions) {
      const run = session.timeSkips?.find(r => r.job?.id === id);
      if (!run || run.completedAt) continue;
      patchRun(session.id, run.id, r => ({
        ...r,
        job: { ...r.job!, ...(typeof data.phase === 'string' ? { phase: data.phase as TimeSkipJob['phase'] } : {}), activity: data.activity as TimeSkipJob['activity'], ...forkFields(data) },
      }));
    }
  }

  function timeSkipEnding(job: TimeSkipJob, files: TimeSkipFile[]): string {
    if (job.phase === 'failed') return tr('Time-skip stopped. {0} Your files were not changed.', [plainTimeSkipError(job.error)]);
    if (job.phase === 'cancelled' || job.phase === 'interrupted') return tr('Time-skip was stopped before it finished. Your files were not changed.');
    if (!files.length) return tr('The assistant did not change anything, so there is nothing to compare. Your files were not changed.');
    return isForkJob(job) ? tr('Both versions are ready. Compare A and B, then keep one.') : TS_READY();
  }

  async function startTimeSkipReal(prompt: string) {
    const state = core.getState();
    const sessionId = state.activeSession ?? deps.newSession().id;
    const run: TimeSkipRun = {
      id: uid('ts'),
      prompt,
      startedAt: Date.now(),
      job: { id: '', phase: 'queued', attempts: [], checkpoints: [], selectedCheckpoint: null, decision: null, needsUserReview: false, error: null },
    };
    const at = new Date().toISOString();
    patchSession(sessionId, s => ({
      ...s,
      defaultTitle: false,
      title: s.messages.length ? s.title : shortTitle(prompt),
      updatedAt: at,
      timeSkips: [...(s.timeSkips ?? []), run],
      messages: [
        ...s.messages,
        { id: uid('m'), role: 'user', at, content: '/time-skip ' + prompt, timeSkipId: run.id },
        { id: uid('m'), role: 'assistant', at, timeSkipId: run.id, content: TS_WORKING() },
      ],
    }));
    deps.go('chat', sessionId);
    const turn: LiveTurn = { abort: new AbortController(), agent: false };
    core.markTurn(sessionId, turn);
    try {
      const latest = core.getState();
      const started = await api.post<{ run: TimeSkipJob }>('/api/timeskip/start', {
        prompt, sessionId, workspaceId: latest.activeWorkspace, attempts: 1, ...(latest.remoteModel ? { remoteModel: latest.remoteModel } : {}),
      });
      if (turn.abort.signal.aborted || core.liveTurns.get(sessionId) !== turn) {
        core.markTurn(sessionId, null, turn);
        return;
      }
      patchRun(sessionId, run.id, r => ({ ...r, job: started.run }));
      void followTimeSkip(sessionId, run.id, turn);
    } catch (e) {
      if (!turn.abort.signal.aborted && core.liveTurns.get(sessionId) === turn) {
        const message = plainTimeSkipError(e instanceof Error ? e.message : String(e));
        patchRun(sessionId, run.id, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, phase: 'failed', error: message } }), tr('Time-skip could not start. {0}', [message]));
      }
      core.markTurn(sessionId, null, turn);
    }
  }

  const sleepAbortable = (ms: number, signal?: AbortSignal) => new Promise<void>(resolve => {
    if (signal?.aborted) { resolve(); return; }
    const onAbort = () => { clearTimeout(t); resolve(); };
    const t = setTimeout(() => { signal?.removeEventListener('abort', onAbort); resolve(); }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });

  const followingTimeSkips = new Set<string>();
  async function followTimeSkip(sessionId: string, runId: string, ownedTurn?: LiveTurn) {
    const key = sessionId + ':' + runId;
    if (followingTimeSkips.has(key)) return;
    followingTimeSkips.add(key);
    const signal = ownedTurn?.abort.signal;
    let misses = 0;
    try {
      for (;;) {
        if (signal?.aborted) return;
        const run = core.getState().sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
        if (!run?.job?.id || run.completedAt) return;
        let job: TimeSkipJob | null = null;
        try { job = (await api.get<{ run: TimeSkipJob }>('/api/timeskip/status?id=' + encodeURIComponent(run.job.id), signal)).run; misses = 0; }
        catch { if (signal?.aborted) return; misses += 1; }
        if (signal?.aborted) return;
        if (job && TS_TERMINAL.includes(job.phase)) {
          let files: TimeSkipFile[] = [], extra: Partial<TimeSkipJob> = {};
          for (let tryNo = 0; tryNo < 4; tryNo++) {
            if (signal?.aborted) return;
            try {
              const found = await api.get<{ files: TimeSkipFile[]; applyAttempt: number | null; more: number }>('/api/timeskip/files?id=' + encodeURIComponent(job.id), signal);
              files = found.files; extra = { files: found.files, applyAttempt: found.applyAttempt, moreFiles: found.more };
              break;
            } catch { if (signal?.aborted) return; await sleepAbortable(700 * (tryNo + 1), signal); }
          }
          if (signal?.aborted) return;
          const finished = { ...job, ...forkFields(job as unknown as Record<string, unknown>) };
          patchRun(sessionId, runId, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, ...finished, ...extra } }), timeSkipEnding(finished, files));
          if (files.length > 0 && !['failed', 'cancelled', 'interrupted'].includes(finished.phase)) {
            patchSession(sessionId, s => ({ ...s, previewOpen: timeSkipTabId(runId) }));
          }
          return;
        }
        if (job) {
          const live = { ...job, ...forkFields(job as unknown as Record<string, unknown>) };
          patchRun(sessionId, runId, r => ({ ...r, job: { ...r.job!, ...live } }));
        }
        if (misses >= 6) {
          patchRun(sessionId, runId, r => ({ ...r, completedAt: Date.now(), job: { ...r.job!, phase: 'interrupted' } }), tr('Time-skip lost contact with the app and stopped. Your files were not changed.'));
          return;
        }
        await sleepAbortable(2000, signal);
      }
    } finally {
      followingTimeSkips.delete(key);
      core.markTurn(sessionId, null, ownedTurn);
    }
  }

  async function stopTimeSkip(sessionId: string, runId: string) {
    const id = core.getState().sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId)?.job?.id;
    if (id) await api.post('/api/timeskip/stop', { id }).catch(() => undefined);
  }

  async function keepTimeSkip(sessionId: string, runId: string, version: TimeSkipVersion) {
    const run = core.getState().sessions.find(s => s.id === sessionId)?.timeSkips?.find(r => r.id === runId);
    const job = run?.job;
    if (!run || !job?.id || !job.phase || !TS_TERMINAL.includes(job.phase)) return;
    if ((run.retainedVersion ?? 'original') === version && !(isForkJob(job) && run.retainedVersion === undefined)) {
      patchRun(sessionId, runId, r => ({ ...r, retainedVersion: version }));
      return;
    }
    try {
      if (isForkJob(job)) await api.post('/api/timeskip/apply', { id: job.id, which: version === 'original' ? 'a' : 'b' });
      else if (version === 'updated') await api.post('/api/timeskip/apply', { id: job.id, attempt: job.applyAttempt ?? null });
      else await api.post('/api/timeskip/apply', { id: job.id, restore: true });
      patchRun(sessionId, runId, r => ({ ...r, retainedVersion: version }));
      deps.pushToast('success', version === 'updated' ? tr('The update is now in your files') : tr('Your original files are back'));
    } catch (e) {
      deps.pushToast('error', tr('Your files were not changed'), plainTimeSkipError(e instanceof Error ? e.message : String(e)));
    }
  }

  function startTimeSkipDemo(prompt: string) {
    if (!prompt) { deps.pushToast('info', 'Add a prompt after /time-skip', 'For example: /time-skip Make a launch plan for my app'); return; }
    const sessionId = core.getState().activeSession ?? deps.newSession().id;
    const run: TimeSkipRun = { id: uid('ts'), prompt, startedAt: Date.now() };
    const at = new Date().toISOString();
    patchSession(sessionId, s => ({
      ...s,
      defaultTitle: false,
      title: s.messages.length ? s.title : shortTitle(prompt),
      updatedAt: at,
      timeSkips: [...(s.timeSkips ?? []), run],
      previewOpen: timeSkipTabId(run.id),
      messages: [
        ...s.messages,
        { id: uid('m'), role: 'user', at, content: `/time-skip ${prompt}`, timeSkipId: run.id },
        { id: uid('m'), role: 'assistant', at, example: true, timeSkipId: run.id, content: 'Revising the saved draft. Follow the result in the sidebar. This example uses sample outputs and simulated checks; it doesn’t run your model.' },
      ],
    }));
    scheduleTimeSkip(sessionId, run);
    deps.go('chat', sessionId);
  }

  /* ------------------------------------------ stop, retry, branch, rewind */

  function stopSession(sessionId: string) {
    const turn = core.liveTurns.get(sessionId);
    if (!sessionId || !turn) {
      removeAgentAsk(sessionId);
      return;
    }
    const abort = () => {
      try { turn.flush?.(); } catch { /* ignore */ }
      turn.abort.abort();
      removeAgentAsk(sessionId);
    };
    void api.post<{ stopped: boolean; ended?: string }>('/api/chat/stop', { sessionId }).then(
      result => {
        if (turn.abort.signal.aborted || core.liveTurns.get(sessionId) !== turn) return;
        if (!result.stopped && result.ended !== 'unconfirmed') abort();
        else {
          const fallback = setTimeout(() => { if (core.liveTurns.get(sessionId) === turn) abort(); }, 30000);
          turn.abort.signal.addEventListener('abort', () => clearTimeout(fallback), { once: true });
        }
      },
      () => { if (!turn.abort.signal.aborted && core.liveTurns.get(sessionId) === turn) abort(); },
    );
  }

  function stopStreaming() {
    const id = core.getState().activeSession;
    if (id) stopSession(id);
  }

  function stopChat(id: string) {
    stopSession(id);
  }

  function branchFrom(messageId: string, customTitle?: string): string | null {
    const state = core.getState();
    const sessionId = state.activeSession;
    if (!sessionId) return null;
    const source = state.sessions.find((s) => s.id === sessionId);
    if (!source) return null;
    const at = source.messages.findIndex((m) => m.id === messageId);
    if (at < 0) return null;

    const now = new Date().toISOString();
    const named = customTitle?.trim();
    const branch: Session = {
      ...source,
      id: uid('s'),
      title: named ? named : `${source.title} (branch)`,
      defaultTitle: false,
      createdAt: now,
      updatedAt: now,
      messages: source.messages.slice(0, at + 1).map((m) => ({ ...m, id: uid('m') })),
      tokensIn: 0,
      tokensOut: source.messages.slice(0, at + 1).reduce((n, m) => n + (typeof m.tokens === 'number' && Number.isFinite(m.tokens) ? m.tokens : 0), 0),
      statsAvailable: false,
    };
    const sessions = [branch, ...state.sessions];
    persistSessions(sessions);
    core.set({ sessions, activeSession: branch.id });
    for (const run of branch.timeSkips ?? []) scheduleTimeSkip(branch.id, run);
    navigate('chat', branch.id);
    void copyChatFolder(source.id, branch.id);
    return branch.id;
  }

  function rewindTo(messageId: string): string | null {
    const state = core.getState();
    if (state.streaming) return null;
    const source = state.sessions.find(s => s.id === state.activeSession);
    const at = source?.messages.findIndex(m => m.id === messageId) ?? -1;
    if (!source || at < 0) return null;
    const prompt = source.messages[at].content;
    const branchId = branchFrom(messageId);
    if (!branchId) return null;
    patchSession(branchId, s => ({
      ...s,
      messages: s.messages.slice(0, -1),
      tokensIn: 0,
      tokensOut: s.messages.slice(0, -1).reduce((n, m) => n + (typeof m.tokens === 'number' && Number.isFinite(m.tokens) ? m.tokens : 0), 0),
    }));
    safeSessionStorageSet(`strata.chat-draft.${branchId}`, prompt);
    return prompt;
  }

  async function retryLast(messageId?: string) {
    const state = core.getState();
    const source = state.sessions.find(s => s.id === state.activeSession);
    if (!source || state.streaming) return;
    const end = messageId ? source.messages.findIndex(m => m.id === messageId) : source.messages.length - 1;
    const user = source.messages.slice(0, end + 1).reverse().find(m => m.role === 'user');
    if (!user) return;
    const prompt = rewindTo(user.id);
    if (prompt !== null) {
      const nextActive = core.getState().activeSession;
      if (nextActive) safeSessionStorageSet(`strata.chat-draft.${nextActive}`, '');
      await folderCopied(nextActive);
      await deps.sendMessage(prompt);
    }
  }

  async function continueLast() {
    const state = core.getState();
    const sessionId = state.activeSession;
    if (!sessionId || state.streaming) return;
    const session = state.sessions.find((s) => s.id === sessionId);
    const last = session?.messages[session.messages.length - 1];
    if (!last || last.role !== 'assistant' || !last.content.trim()) return;
    await deps.sendMessage('Continue from where you left off. Do not repeat what you have already written.');
  }

  /* --------------------------------------------------------- /loop & board */

  function addNote(sessionId: string, content: string) {
    const at = new Date().toISOString();
    patchSession(sessionId, s => ({
      ...s,
      updatedAt: at,
      messages: [...s.messages, { id: uid('m'), role: 'assistant', at, content, local: true }],
    }));
  }

  const lastAnswer = (sessionId: string) =>
    [...(core.getState().sessions.find(s => s.id === sessionId)?.messages ?? [])]
      .reverse()
      .find(m => m.role === 'assistant' && !m.local);

  const loopScheduler = new LoopScheduler({
    async send(sessionId, { text, shown }) {
      const before = lastAnswer(sessionId)?.id;
      await deps.sendMessage(text, { fromLoop: true, shown, title: shortTitle(shown) });
      const answer = lastAnswer(sessionId);
      if (!answer || answer.id === before || answer.streaming) return { answered: false, text: '', failed: false };
      return { answered: true, text: answer.content ?? '', failed: !!answer.error };
    },
    note: addNote,
    exists: sessionId => core.getState().sessions.some(s => s.id === sessionId),
    ready: sessionId => core.getState().activeSession === sessionId && !core.getState().streaming,
    now: () => Date.now(),
    setTimer: (fn, ms) => setTimeout(fn, ms),
    clearTimer: handle => clearTimeout(handle as ReturnType<typeof setTimeout>),
    track: (sessionId, loop) => patchSession(sessionId, s => ({ ...s, loop })),
  });

  function loopIsRunning(sessionId: string | null): boolean { return loopScheduler.isRunning(sessionId); }
  function liveChatIds(): string[] { return [...core.liveTurns.keys()]; }
  function loopChatIds(): string[] { return loopScheduler.ids(); }
  function stopLoop(id: string) {
    if (loopScheduler.stop(id)) addNote(id, tr('The loop is stopped.'));
  }

  function dismissChat(id: string) {
    const sessions = core.getState().sessions.map(s => (s.id === id ? { ...s, ackedAt: new Date().toISOString() } : s));
    persistSessions(sessions);
    core.set({ sessions });
  }

  function answerChatTool(sessionId: string, messageId: string, toolId: string, approved: boolean) {
    const tool = core.getState().sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === messageId)?.tools?.find(t => t.id === toolId);
    if (tool?.live && tool.state === 'proposed') deps.answerAgentTool(sessionId, messageId, tool, approved);
  }

  function continueChatInNewChat(sessionId: string) {
    const old = core.getState().sessions.find(s => s.id === sessionId);
    if (!old) return;
    const session = deps.newSession();
    deps.go('chat', session.id);
    void deps.sendMessage(chatHandoverMessage(old), { title: chatHandoverTitle(old), markdown: true });
  }

  async function runLoopCommand(command: LoopCommand) {
    const sessionId = core.getState().activeSession ?? deps.newSession().id;
    const say = (content: string) => { addNote(sessionId, content); deps.go('chat', sessionId); };
    if (command.kind === 'help') { say(tr(command.problem) + '\n\n' + tr(LOOP_USAGE)); return; }
    if (command.kind === 'status') { say(loopScheduler.describe(sessionId) ?? tr('No loop is running in this chat.') + '\n\n' + tr(LOOP_USAGE)); return; }
    if (command.kind === 'stop') { say(loopScheduler.stop(sessionId) ? tr('The loop is stopped.') : tr('No loop is running in this chat.')); return; }
    deps.go('chat', sessionId);
    await loopScheduler.start(sessionId, command);
  }

  async function resumeGoal() { await deps.sendMessage('', { goalAction: 'resume' }); }

  async function approvePlan(sessionId: string, planId: string) {
    const { prompt } = await planApprove(sessionId, planId);
    if (core.getState().sessions.find(s => s.id === sessionId)?.preferences?.mode === 'plan') {
      setChatPreferences(sessionId, { mode: 'manual' });
    }
    if (prompt) await deps.sendMessage(prompt, { shown: tr('Approved the plan.') });
  }

  async function startPlanGoal(planId: string) { await deps.sendMessage('', { planId }); }

  function resolveTool(messageId: string, toolId: string, approved: boolean) {
    const state = core.getState();
    const sessionId = state.activeSession;
    if (!sessionId) return;
    const tool = state.sessions.find(s => s.id === sessionId)?.messages.find(m => m.id === messageId)?.tools?.find(t => t.id === toolId);
    if (tool?.live) {
      if (tool.state === 'proposed') deps.answerAgentTool(sessionId, messageId, tool, approved);
      return;
    }
    patchSession(sessionId, (s) => ({
      ...s,
      messages: s.messages.map((m) =>
        m.id === messageId
          ? {
              ...m,
              tools: (m.tools ?? []).map((t) =>
                t.id === toolId
                  ? {
                      ...t,
                      state: approved ? 'done' : 'denied',
                      durationMs: undefined,
                      result: approved ? 'Approval recorded. Nothing was executed.' : 'Denied. Nothing ran.',
                    }
                  : t,
              ),
            }
          : m,
      ),
    }));
  }

  /* --------------------------------------------------- resume & reconcile */

  let sessionsResumed = false;

  async function reconcileAgentTools() {
    const open = (t: ToolCall) => t.live && (t.state === 'proposed' || t.state === 'running');
    for (const session of core.getState().sessions) {
      if (core.liveTurns.has(session.id)) continue;
      if (!session.messages.some(m => m.tools?.some(open))) continue;
      let waiting = new Set<string>();
      try {
        const r = await api.get<{ pending: { callId: string }[] }>(`/api/agent/pending?chatId=${encodeURIComponent(session.id)}`);
        waiting = new Set(r.pending.map(p => p.callId));
      } catch {
        continue;
      }
      if (core.liveTurns.has(session.id)) continue;
      patchSession(session.id, sess => ({
        ...sess,
        messages: sess.messages.map(m =>
          m.tools?.some(open)
            ? {
                ...m,
                tools: m.tools.map(t =>
                  open(t) && !waiting.has(t.id)
                    ? { ...t, state: 'error' as const, result: 'The page closed before this finished. Check the workspace to see what it did.' }
                    : t,
                ),
              }
            : m,
        ),
      }));
    }
  }

  async function resumeSessions() {
    if (sessionsResumed) return;
    sessionsResumed = true;
    const state = core.getState();
    for (const session of state.sessions) {
      for (const run of session.timeSkips ?? []) {
        scheduleTimeSkip(session.id, run);
        if (run.job && !run.completedAt) {
          const turn: LiveTurn = { abort: new AbortController(), agent: false };
          core.markTurn(session.id, turn);
          void followTimeSkip(session.id, run.id, turn);
        }
      }
    }
    if (core.getState().sessions.some(s => s.loop?.state === 'running')) {
      const sessions = core.getState().sessions.map(s =>
        s.loop?.state === 'running'
          ? { ...s, loop: { ...s.loop, state: 'ended' as const, endedWhy: 'closed' as const, endedAt: Date.parse(s.updatedAt) || Date.now() } }
          : s,
      );
      persistSessions(sessions);
      core.set({ sessions });
    }
    await deps.takeOverTurns();
    void reconcileAgentTools();
  }

  return {
    chatTransport, sessionWriter, loopScheduler,
    unsavedSessionsJson, persistSessions, flushSessions,
    applyChatChange, syncChatsFromHost, patchSession,
    parkMessage, takeParked, addQuote, removeQuote, clearQuotes, setAsks, removeAgentAsk, answerAgentAsk,
    togglePin, setChatPreferences, setPreviewTabClosed, setPreviewPanelClosed,
    createChatShowcase, createSubagentExample, createPreviewExamples, continueTaskInNewChat,
    markRead, selectSession, deleteSession, moveSession, renameSession, dismissAgent,
    replayTimeSkip, setTimeSkipResult, applyTimeSkipEvent, startTimeSkipReal, followTimeSkip,
    stopTimeSkip, keepTimeSkip, startTimeSkipDemo,
    stopSession, stopStreaming, stopChat, branchFrom, rewindTo, retryLast, continueLast,
    loopIsRunning, liveChatIds, loopChatIds, stopLoop, dismissChat, answerChatTool,
    continueChatInNewChat, runLoopCommand, resumeGoal, approvePlan, startPlanGoal, resolveTool,
    resumeSessions,
  };
}
