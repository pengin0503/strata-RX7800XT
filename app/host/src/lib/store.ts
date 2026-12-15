import { useSyncExternalStore } from 'react';
import { workspaceIdForSession } from './session-workspace';
import { shortTitle } from './title-text';
import { DEFAULT_CONTENT_FS, DEFAULT_UI_SCALE, SIZE_DEFAULTS_VERSION, savedSizes } from './default-sizes';
import { detectLanguage } from './language-detect';
import { HIDE_FAILED_TOOLS_BY_DEFAULT } from './features';
import { validWhileBusy } from './while-busy';
import { validReplyWidth, type ReplyWidth } from './reply-width';
import { repairSession } from './session-repair';
import { takeQuoteSources } from './quotes';
import { readAsk } from './agent-ask';
import { chatFailure, plainFailureText } from './plain-errors';
import { SHOWCASE_AGENTS } from './chat-showcase';
import { settleAgents, updateAgent } from './agents';
import { parseLoop } from './loop';
import { applyStatusFrame, clearStatus } from './live-status';
import { approvalNeeded, questionAsked, workFinished } from './attention';
import { applyGoalFrame } from './goal';
import { tidyAnswer } from './answer-text';
import { appendText, mergeDeliverable, readDeliverable, readGroup, readSkills, upsertGroup } from './deliverables';
import { applyPlanFrame, applyQueueFrame, queueMessage } from './plan';
import { timeSkipPrompt } from './time-skip';
import type { PreviewArtifact } from './artifacts';
import { lifecyclePolicy } from './lifecycle';
import {
  clearLastLoadedModel,
  loadDesktopMixUiPrefs,
  loadLastLoadedModel,
  saveDesktopMixUiPrefs,
  type DesktopMixRuntimeConfig,
  type RememberedModelRecord,
} from './mixServeDesktopBridge.mjs';
import { newestServingState } from './serving-state';
import { photoData, uploadChatPhotos, photoHistorySlots, pendingChatPhotos, takeChatPhotos } from './chat-photos';
import { readHistoryPictures, lostPicturesNote } from './history-pictures';
import { nativeAction, nativeState, rememberedTarget } from './native';
import { pictureStatus } from './pictures';
import { noModelNotice } from './no-model';
import { endPreviewDeferral } from './recovery';
import { hydrateInitialUiResume, readUiResume } from './ui-resume';
import { mcpToolsPatch } from './mcp-tools-switch';
import { purgeMigratedBrowserSessions, readBrowserSessions, HOST_FLAG_KEY } from './session-persist';
import { hydrateChats } from './chat-sync';
import { setTranslationLanguage, tr, validLanguage } from './i18n';
import { api, ApiError, streamPost } from './client';
import type { ChatMessage, RemoteModelSelection, ServingState, Session, ToolCall } from './types';
import {
  ARCHIVED_CHAT_RETENTION_MS,
  browserStorage,
  CHAT_BUDGET_CHOICES,
  CHAT_BUDGET_STEPS,
  formatThinkingBudget,
  CHAT_DEFAULTS,
  CHAT_EFFORT_CHOICES,
  CHAT_MODE_CHOICES,
  CONTENT_FONT_RANGE,
  CONTENT_FS_MAX,
  CONTENT_FS_MIN,
  createInitialAppState,
  isUnread,
  plainTimeSkipError,
  PREFS_KEY,
  PREFS_KEY_V1,
  safeLocalStorageGet,
  safeLocalStorageRemove,
  safeLocalStorageSet,
  splitExpiredArchivedSessions,
  stampLegacyArchivedSessions,
  uid,
  validChatDefaults,
  type AppState,
  type ChatDefaults,
  type LiveTurn,
  type Prefs,
  type StoreCore,
  type Toast,
} from './store-types';
import {
  applyActivityUpdate,
  applyAgentToolDraftFrame,
  applyAgentToolFrame,
  applyDoneMessageFrame,
  applyDoneSessionFrame,
  applyNativeToolFrame,
  applyResyncFrame,
  applyStartFrame,
  applyStatsFrame,
  bootstrapTiming,
  buildAutoTunePayload,
  createEngineAndUiActions,
  createStreamCoalescer,
  getWithRetry,
  resolveDefaultThinking,
  scheduleAutoChatTitle,
} from './store-stream';
import { createSessionsController } from './store-sessions';

export {
  ARCHIVED_CHAT_RETENTION_MS,
  bootstrapTiming,
  CHAT_BUDGET_CHOICES,
  CHAT_BUDGET_STEPS,
  formatThinkingBudget,
  CHAT_DEFAULTS,
  CHAT_EFFORT_CHOICES,
  CHAT_MODE_CHOICES,
  CONTENT_FONT_RANGE,
  getWithRetry,
  isUnread,
  plainTimeSkipError,
  splitExpiredArchivedSessions,
  stampLegacyArchivedSessions,
};
export type { AppState, ChatDefaults, Prefs, Toast };

const CTRL_CHARS_RE = /[\x00-\x1f]/g;
const CURRENCY_CODE_RE = /^[A-Za-z]{3}$/;
const SAFE_FILENAME_RE = /[<>:"/\\|?*\x00-\x1f]/g;

const PREFS_DEFAULTS: Prefs = {
  language: 'en',
  fontFamily: '',
  theme: 'system',
  contrast: 'standard',
  rail: false,
  focus: false,
  contentFontSize: DEFAULT_CONTENT_FS,
  density: 'comfortable',
  replyWidth: 'comfortable',
  motion: 'system',
  transparency: 'translucent',
  uiScale: DEFAULT_UI_SCALE,
  electricityPrice: 0,
  electricityCurrency: '',
  doneSound: false,
  approvalNotify: false,
  numberQuotes: false,
  autoUpdateCheck: false,
  lastAutoUpdateCheckAt: 0,
  autoChatTitle: false,
  whileBusy: 'wait',
  chatDefaults: CHAT_DEFAULTS,
  shareTelemetry: false,
};

function fixSession(raw: Session): Session {
  const session = repairSession(raw);
  return {
    ...session,
    ...(session.showcase && !session.showcaseAgentStates ? { agents: SHOWCASE_AGENTS, showcaseAgentStates: true } : {}),
    ...(!session.showcase && session.agents ? { agents: settleAgents(session.agents) } : {}),
    messages: (session.messages ?? []).map(message => message.streaming ? {
      ...message,
      streaming: false,
      error: message.error ?? 'Response interrupted. Ask again to retry; the partial answer is kept.',
    } : message),
  };
}

function loadSessions(): Session[] {
  try {
    if (browserStorage.getItem(HOST_FLAG_KEY) === '1') return [];
    return readBrowserSessions(browserStorage).sessions.map(fixSession);
  } catch {
    return [];
  }
}

function loadPrefs(): Prefs {
  for (const key of [PREFS_KEY, PREFS_KEY_V1]) {
    try {
      const raw = safeLocalStorageGet(key);
      if (!raw) continue;
      const rawParsed: unknown = JSON.parse(raw);
      if (!rawParsed || typeof rawParsed !== 'object' || Array.isArray(rawParsed)) continue;
      const parsed = rawParsed as Partial<Prefs>;
      const price = Number(parsed.electricityPrice);
      const checkedAt = Number(parsed.lastAutoUpdateCheckAt);
      const theme = parsed.theme === 'light' || parsed.theme === 'dark' || parsed.theme === 'system' ? parsed.theme : PREFS_DEFAULTS.theme;
      const savedContrast: unknown = parsed.contrast;
      const contrast = savedContrast === 'increased' || savedContrast === 'high' ? 'increased' : PREFS_DEFAULTS.contrast;
      const density = parsed.density === 'comfortable' || parsed.density === 'compact' ? parsed.density : PREFS_DEFAULTS.density;
      const motion = parsed.motion === 'system' || parsed.motion === 'reduced' ? parsed.motion : PREFS_DEFAULTS.motion;
      const transparency = parsed.transparency === 'translucent' || parsed.transparency === 'opaque' ? parsed.transparency : PREFS_DEFAULTS.transparency;
      return {
        ...PREFS_DEFAULTS,
        ...parsed,
        language: validLanguage(parsed.language) ? parsed.language : 'en',
        fontFamily: typeof parsed.fontFamily === 'string' ? parsed.fontFamily.slice(0, 128).replace(CTRL_CHARS_RE, '') : '',
        theme,
        contrast,
        rail: parsed.rail === true,
        focus: parsed.focus === true,
        density,
        motion,
        transparency,
        ...savedSizes(parsed, CONTENT_FS_MIN, CONTENT_FS_MAX),
        sizeDefaults: SIZE_DEFAULTS_VERSION,
        electricityPrice: Number.isFinite(price) && price > 0 && price < 1000 ? price : 0,
        electricityCurrency: typeof parsed.electricityCurrency === 'string' && CURRENCY_CODE_RE.test(parsed.electricityCurrency) ? parsed.electricityCurrency.toUpperCase() : '',
        doneSound: parsed.doneSound === true,
        approvalNotify: parsed.approvalNotify === true,
        numberQuotes: parsed.numberQuotes === true,
        hideFailedTools: typeof parsed.hideFailedTools === 'boolean' ? parsed.hideFailedTools : undefined,
        autoUpdateCheck: parsed.autoUpdateCheck === true,
        lastAutoUpdateCheckAt: Number.isFinite(checkedAt) ? checkedAt : 0,
        autoChatTitle: parsed.autoChatTitle === true,
        whileBusy: validWhileBusy(parsed.whileBusy) ? parsed.whileBusy : 'wait',
        replyWidth: validReplyWidth(parsed.replyWidth),
        chatDefaults: validChatDefaults(parsed.chatDefaults),
        shareTelemetry: parsed.shareTelemetry === true,
      };
    } catch {
      /* fall through to the next key */
    }
  }
  const tags = typeof navigator === 'undefined' ? [] : navigator.languages?.length ? navigator.languages : [navigator.language];
  return { ...PREFS_DEFAULTS, language: detectLanguage(tags) ?? 'en' };
}

const prefs = loadPrefs();
let hideFailedToolsChosen = typeof prefs.hideFailedTools === 'boolean';
void setTranslationLanguage(prefs.language);

let lastApprovalNotice = '';

let state: AppState = createInitialAppState(
  prefs,
  loadSessions(),
  prefs.hideFailedTools ?? HIDE_FAILED_TOOLS_BY_DEFAULT,
);

const listeners = new Set<() => void>();
const liveTurns = new Map<string, LiveTurn>();
const releasedMessages = new Map<string, string[]>();
const noticed = new Set<string>();

function set(patch: Partial<AppState> | ((s: AppState) => Partial<AppState>)) {
  const before = state.activeSession;
  const next = typeof patch === 'function' ? patch(state) : patch;
  state = { ...state, ...next };
  if (state.activeSession !== before) {
    const chosen = state.sessions.find(s => s.id === state.activeSession)?.preferences?.remoteModel ?? null;
    state = { ...state, remoteModel: 'remoteModel' in next ? state.remoteModel : chosen, streaming: !!state.activeSession && liveTurns.has(state.activeSession) };
  }
  for (const l of listeners) l();
}

function subscribe(l: () => void) {
  listeners.add(l);
  return () => listeners.delete(l);
}

export function getState(): AppState { return state; }

export function useStore<T>(selector: (s: AppState) => T): T {
  return useSyncExternalStore(subscribe, () => selector(state), () => selector(state));
}

function markTurn(sessionId: string, turn: LiveTurn | null, expected?: LiveTurn) {
  if (turn) {
    liveTurns.set(sessionId, turn);
  } else if (!expected || liveTurns.get(sessionId) === expected) {
    liveTurns.delete(sessionId);
  }
  set({ streaming: !!state.activeSession && liveTurns.has(state.activeSession), liveChats: liveTurns.size });
  if (typeof document !== 'undefined') {
    document.documentElement.dataset.streaming = liveTurns.size ? 'true' : 'false';
  }
}

/* ------------------------------------------------------------------- prefs */

function applyPrefs() {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  void setTranslationLanguage(state.language);
  root.lang = state.language === 'zh' ? 'zh-CN' : state.language;
  root.dir = state.language === 'he' ? 'rtl' : 'ltr';
  if (state.fontFamily) root.style.setProperty('--st-font', `${JSON.stringify(state.fontFamily)},system-ui,-apple-system,"Segoe UI",sans-serif`);
  else root.style.removeProperty('--st-font');
  root.dataset.theme = state.theme === 'system' ? (typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light') : state.theme;
  document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')?.setAttribute('content', root.dataset.theme === 'dark' ? '#0e1113' : '#f9fafb');
  root.dataset.contrast = state.contrast;
  root.dataset.density = state.density;
  root.dataset.measure = state.replyWidth;
  root.style.setProperty('--st-content-fs', `${state.contentFontSize}px`);
  root.style.setProperty('--st-ui-scale', '1');
  if (!Number.isFinite(state.uiScale) || state.uiScale <= 0 || state.uiScale === 1) root.style.removeProperty('zoom');
  else root.style.setProperty('zoom', String(state.uiScale));
  if (state.motion === 'system') delete root.dataset.motion; else root.dataset.motion = state.motion;
  if (state.focus) root.dataset.focus = 'true'; else delete root.dataset.focus;
  if (state.transparency === 'opaque') root.dataset.transparency = 'opaque'; else delete root.dataset.transparency;
}

function savePrefs() {
  const snapshot: Prefs = {
    sizeDefaults: SIZE_DEFAULTS_VERSION,
    language: state.language,
    fontFamily: state.fontFamily,
    theme: state.theme,
    contrast: state.contrast,
    rail: state.rail,
    focus: state.focus,
    contentFontSize: state.contentFontSize,
    density: state.density,
    replyWidth: state.replyWidth,
    motion: state.motion,
    transparency: state.transparency,
    uiScale: state.uiScale,
    electricityPrice: state.electricityPrice,
    electricityCurrency: state.electricityCurrency,
    doneSound: state.doneSound,
    approvalNotify: state.approvalNotify,
    numberQuotes: state.numberQuotes,
    hideFailedTools: hideFailedToolsChosen ? state.hideFailedTools : undefined,
    autoUpdateCheck: state.autoUpdateCheck,
    lastAutoUpdateCheckAt: state.lastAutoUpdateCheckAt,
    autoChatTitle: state.autoChatTitle,
    whileBusy: state.whileBusy,
    chatDefaults: state.chatDefaults,
    shareTelemetry: state.shareTelemetry,
  };
  safeLocalStorageSet(PREFS_KEY, JSON.stringify(snapshot));
  applyPrefs();
}

export const UI_SCALES = [0.9, 1, 1.1, 1.25, 1.5, 1.75, 2] as const;

export function resetAppearance() {
  set({
    fontFamily: PREFS_DEFAULTS.fontFamily,
    theme: PREFS_DEFAULTS.theme,
    contrast: PREFS_DEFAULTS.contrast,
    contentFontSize: PREFS_DEFAULTS.contentFontSize,
    density: PREFS_DEFAULTS.density,
    replyWidth: PREFS_DEFAULTS.replyWidth,
    motion: PREFS_DEFAULTS.motion,
    transparency: PREFS_DEFAULTS.transparency,
    uiScale: PREFS_DEFAULTS.uiScale,
  });
  savePrefs();
}

export function setReplyWidth(replyWidth: ReplyWidth) {
  set({ replyWidth: validReplyWidth(replyWidth) });
  savePrefs();
}

export function setNumberQuotes(numberQuotes: boolean) {
  set({ numberQuotes: numberQuotes === true });
  savePrefs();
}

export function setHideFailedTools(hideFailedTools: boolean) {
  hideFailedToolsChosen = true;
  set({ hideFailedTools: hideFailedTools === true });
  savePrefs();
}

/* ----------------------------------------------------- controller wiring */

const core: StoreCore = { getState, set, liveTurns, markTurn, savePrefs, applyPrefs, fixSession };

export function lifecycleStatus(s = state) {
  return lifecyclePolicy({ connected: s.connection === 'live', streaming: !!s.streaming || s.liveChats > 0, stats: s.serving?.stats, busy: s.busy });
}

export function useLifecycle() {
  const connected = useStore(s => s.connection === 'live');
  const streaming = useStore(s => !!s.streaming || s.liveChats > 0);
  const stats = useStore(s => s.serving?.stats);
  const busy = useStore(s => s.busy);
  return lifecyclePolicy({ connected, streaming, stats, busy });
}

export function lifecycleAvailable(): boolean {
  const result = lifecycleStatus();
  if (!result.allowed) engineUi.pushToast('warn', 'Model change unavailable', result.reason);
  return result.allowed;
}

async function announcePortNotice() {
  try {
    const shell = await api.get<{ portNotice: { wanted: number; used: number; terminal?: boolean; reserved?: boolean } | null }>('/api/shell');
    if (shell.portNotice?.terminal) pushToast('warn', tr('A model is already running from the Terminal'), tr('A model started with strata launch is using port {0}, so Strata opened on port {1} instead. The Terminal’s page on port {0} asks for its own API key, and this app does not use that page. To load a model here, stop the Terminal’s one first (strata launch --stop). Your chats stay on disk; only window preferences depend on the port.', [shell.portNotice.wanted, shell.portNotice.used]));
    else if (shell.portNotice?.reserved) pushToast('warn', tr('Port {0} is reserved by the system', [shell.portNotice.wanted]), tr('Nothing is using port {0}, but the system keeps it back; on Windows this is often WSL (mirrored networking), Hyper-V or Docker. Strata started on port {1} and will use it again next time, so your chats and settings stay in one place. To choose a port yourself, open Settings and set App port. Your chats stay on disk; only window preferences depend on the port.', [shell.portNotice.wanted, shell.portNotice.used]));
    else if (shell.portNotice) pushToast('warn', tr('Strata could not use its port'), tr('Port {0} is used by another program, so Strata started on port {1}. Your chats stay on disk; close the other program and restart Strata to return to port {0}.', [shell.portNotice.wanted, shell.portNotice.used]));
  } catch { /* a browser or an older host has no shell */ }
}

const engineUi = createEngineAndUiActions(core, {
  lifecycleStatus,
  lifecycleAvailable,
  loadChatsFromHost: () => loadChatsFromHost(),
  enableSessionWriter: () => sessCtrl.sessionWriter.enable(),
  applyChatChange: (id, rev, deleted) => sessCtrl.applyChatChange(id, rev, deleted),
  applyTimeSkipEvent: (data) => sessCtrl.applyTimeSkipEvent(data),
  patchSession: (id, fn, soon) => sessCtrl.patchSession(id, fn, soon),
  sendMessage: (text, options) => sendMessage(text, options),
  takeOverTurns: () => takeOverTurns(),
  announcePortNotice,
});

const sessCtrl = createSessionsController(core, {
  pushToast: engineUi.pushToast,
  dismissToast: engineUi.dismissToast,
  go: engineUi.go,
  loadWorkspaceFiles: engineUi.loadWorkspaceFiles,
  newSession: () => newSession(),
  sendMessage: (text, options) => sendMessage(text, options),
  answerAgentTool,
  takeOverTurns: () => takeOverTurns(),
  pruneExpiredArchivedSessions: () => pruneExpiredArchivedSessions(),
  releasedMessages,
});

const { sessionWriter, chatTransport, loopScheduler, patchSession, persistSessions, setAsks } = sessCtrl;

export const {
  pushToast, holdToast, releaseToast, dismissToast,
  setConfigDraft, setNavOpen, setSettingsSection, openSetup, setPalette, setShortcuts,
  setTheme, toggleRail, setLanguage, setFontFamily, setFocus, toggleFocus,
  setShareTelemetry, setContentFontSize, setDensity, setMotion, setTransparency,
  setElectricity, setWhileBusy, setDoneSound, setApprovalNotify, setAutoUpdateCheck,
  markAutoUpdateChecked, setAutoChatTitle, setChatDefaults, setUiScale, setContrast, go,
  saveModelConnection, removeModelConnection,
  bootstrap, refreshHardware, selectImageModel, installImageModel, cancelImageModel, applyImageModel,
  installVariant, cancelInstall, loadVariant, unloadModel, removeVariant, waitForInstalled,
  saveEngine, restartEngine, dismissActionError, resetEngine, validateEngine, exportEngine,
  setCloudflare, setLocalSharing, setServingAccess, pauseServing, cancelRequest,
  completeSetupStep, completeSetup, setSkills, loadSkills, loadWorkspaceFiles,
  toggleSkill, editSkill, deleteSkill, scopeSkill,
  pickWorkspace, addWorkspace, renameWorkspace, removeWorkspace,
  loadRuntimeModel, runtimeModelAction, changeModelDirectory, addLocalModel,
} = engineUi;

export const {
  unsavedSessionsJson, flushSessions, applyChatChange,
  parkMessage, takeParked, addQuote, removeQuote, clearQuotes, removeAgentAsk, answerAgentAsk,
  togglePin, setChatPreferences, setPreviewTabClosed, setPreviewPanelClosed,
  createChatShowcase, createSubagentExample, createPreviewExamples, continueTaskInNewChat,
  markRead, selectSession, deleteSession, moveSession, renameSession, dismissAgent,
  replayTimeSkip, setTimeSkipResult, followTimeSkip, stopTimeSkip, keepTimeSkip,
  stopSession, stopStreaming, stopChat, branchFrom, rewindTo, retryLast, continueLast,
  loopIsRunning, liveChatIds, loopChatIds, stopLoop, dismissChat, answerChatTool,
  continueChatInNewChat, resumeGoal, approvePlan, startPlanGoal, resolveTool,
} = sessCtrl;

/* ------------------------------------------- remote model & serving switch */

export function selectRemoteModel(remoteModel: RemoteModelSelection | null) {
  if (state.streaming) return;
  if (remoteModel && !state.providers?.connections.some(c => c.id === remoteModel.connectionId && c.models.some(m => m.id === remoteModel.modelId))) return;
  set({ remoteModel });
  const id = state.activeSession;
  if (id) patchSession(id, s => ({ ...s, preferences: { ...s.preferences, remoteModel } }));
  safeLocalStorageRemove('strata.remote-model.v1');
}

export async function setMcpTools(model: string, on: boolean) {
  const result = await api.patch<ServingState>('/api/serving', mcpToolsPatch(model, on));
  set({ serving: newestServingState(state.serving, result) });
}

/* ------------------------------------------- archive, workspace & sessions */

export function pruneExpiredArchivedSessions(_now = Date.now()): number {
  return 0;
}

export function toggleArchive(id: string, nowIso = new Date().toISOString()) {
  patchSession(id, (s) => {
    const nextArchived = !s.archived;
    return { ...s, archived: nextArchived, archivedAt: nextArchived ? nowIso : undefined };
  }, false);
}

export function setActiveWorkspace(id: string) {
  set({ activeWorkspace: id });
  void loadWorkspaceFiles();
}

let chatsRead = false;
export async function loadChatsFromHost() {
  if (chatsRead) { await sessCtrl.syncChatsFromHost(); return; }
  const result = await hydrateChats({
    transport: chatTransport, browser: browserStorage, current: state.sessions,
    isLive: id => liveTurns.has(id),
  });
  if (result.offline) {
    if (!state.sessions.length) { try { set({ sessions: readBrowserSessions(browserStorage).sessions.map(fixSession) }); } catch { /* none */ } }
    for (const s of state.sessions) sessionWriter.adopt(s, null);
    sessionWriter.enable();
    pruneExpiredArchivedSessions();
    return;
  }
  chatsRead = true;
  try { purgeMigratedBrowserSessions(browserStorage); } catch { /* restricted WebKitGTK storage */ }
  const sessions = result.sessions.map(fixSession);
  for (const s of sessions) {
    const rev = result.revs.get(s.id);
    if (rev !== undefined && !result.recovered.includes(s.id)) sessionWriter.adopt(s, rev);
  }
  set({ sessions, damagedChats: result.damaged, newerChats: result.newer });
  const resumed = hydrateInitialUiResume(endPreviewDeferral) ?? readUiResume();
  if (!state.activeSession && resumed?.activeSession && sessions.some(s => s.id === resumed.activeSession)) {
    set({ activeSession: resumed.activeSession });
  }
  sessionWriter.schedule(sessions);
  sessionWriter.enable();
  pruneExpiredArchivedSessions();
  void sessCtrl.resumeSessions();
}

export async function deleteDamagedChat(id: string) {
  try {
    await chatTransport.remove(id);
    set({ damagedChats: state.damagedChats.filter(d => d !== id) });
    // dmg09: toast after delete
    pushToast('success', tr('{0} was deleted. Your other chats are not affected.', [`${id}.json`]));
  } catch (e) {
    pushToast('error', 'The chat file could not be deleted', e instanceof Error ? e.message : String(e));
  }
}

export function newSession(): Session {
  const now = new Date().toISOString();
  const session: Session = {
    id: uid('s'),
    title: 'New conversation',
    defaultTitle: true,
    createdAt: now,
    updatedAt: now,
    messages: [],
    workspace: state.workspaces.find(w => w.id === state.activeWorkspace)?.path ?? state.workspacePath,
    tokensIn: 0,
    tokensOut: 0,
    preferences: { ...state.chatDefaults, ...(state.remoteModel ? { remoteModel: state.remoteModel } : {}) },
  };
  const sessions = [session, ...state.sessions];
  persistSessions(sessions);
  set({ sessions, activeSession: session.id });
  return session;
}

/* ------------------------------------------- agent follow-up, asks & steer */

function recordAgentFollowUp(sessionId: string, value: { id?: unknown; text?: unknown; at?: unknown } | null | undefined, replyId: string): string | null {
  if (typeof value?.id !== 'string' || typeof value.text !== 'string' || typeof value.at !== 'string') return null;
  const { id, text, at } = value;
  const message: ChatMessage = { id, role: 'user', content: text, at };
  const continuationId = uid('m');
  let recorded = false;
  patchSession(sessionId, session => {
    if (session.messages.some(existing => existing.id === message.id)) return session;
    const quotes = takeQuoteSources(message.content);
    const next = quotes ? { ...message, quotes } : message;
    const replyIndex = session.messages.findIndex(existing => existing.id === replyId);
    if (replyIndex < 0) return { ...session, updatedAt: new Date().toISOString(), messages: [...session.messages, next] };
    const reply = session.messages[replyIndex];
    const continuation: ChatMessage = { id: continuationId, role: 'assistant', content: '', at, streaming: true };
    recorded = true;
    return { ...session, updatedAt: new Date().toISOString(), messages: [...session.messages.slice(0, replyIndex), { ...reply, streaming: false }, next, continuation, ...session.messages.slice(replyIndex + 1)] };
  });
  return recorded ? continuationId : null;
}

export async function steerMessage(sessionId: string, message: string): Promise<boolean> {
  try {
    await api.post('/api/chat/steer', { sessionId, message });
    return true;
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) return false;
    throw error;
  }
}

export function addAgentAsk(sessionId: string, frame: { callId?: unknown; questions?: unknown; agentName?: unknown }) {
  const ask = readAsk(frame);
  if (ask && loopScheduler.isRunning(sessionId)) { void answerAgentAsk(sessionId, ask.callId, null).catch(() => {}); return; }
  if (!ask) return;
  const currentAsks = state.agentAsks[sessionId] ?? [];
  const known = currentAsks.some(a => a.callId === ask.callId);
  setAsks(sessionId, [...currentAsks.filter(a => a.callId !== ask.callId), ask]);
  if (!known) void questionAsked(state.approvalNotify);
}

/* --------------------------------------- context recovery & chat export */

function failedExchange(): { prompt: string; sessionId: string } | null {
  const sessionId = state.activeSession;
  const chat = state.sessions.find(s => s.id === sessionId);
  if (!sessionId || !chat || state.streaming) return null;
  const reply = chat.messages[chat.messages.length - 1], ask = chat.messages[chat.messages.length - 2];
  return reply?.role === 'assistant' && reply.error && ask?.role === 'user' ? { prompt: ask.content, sessionId } : null;
}

function dropFailedExchange(sessionId: string) {
  patchSession(sessionId, s => ({ ...s, messages: s.messages.slice(0, -2) }));
}

export async function summarizeAndContinue() {
  if (!failedExchange()) return;
  await sendMessage('/compact');
  await sendMessage('Please answer my last message now.');
}

export async function sendOversized(mode: 'file' | 'preview') {
  const failed = failedExchange();
  if (!failed) return;
  let reply: { message?: string };
  try {
    const n = nativeState();
    reply = await api.post<{ message?: string }>('/api/chat/oversize', { sessionId: failed.sessionId, mode, text: failed.prompt, nativeModelId: n?.instances.length ? n.defaultId : undefined });
  } catch {
    pushToast('error', 'The message could not be prepared. Try a shorter message.');
    return;
  }
  if (!reply.message) return;
  dropFailedExchange(failed.sessionId);
  await sendMessage(reply.message);
}

export function startNewChat() {
  const session = newSession();
  go('chat', session.id);
}

export function exportConversation() {
  const session = state.sessions.find(s => s.id === state.activeSession);
  if (!session) return;
  const text = '# ' + session.title + '\n\n' + session.messages.map(m => '## ' + m.role + '\n\n' + (m.role === 'assistant' ? tidyAnswer(m.content) : m.content)).join('\n\n');
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown' }));
  const rawSafeName = session.title.replace(SAFE_FILENAME_RE, '').trim().slice(0, 60);
  const safeName = !rawSafeName || rawSafeName === '.' || rawSafeName === '..' ? 'conversation' : rawSafeName;
  const a = document.createElement('a'); a.href = url; a.download = safeName + '.md'; a.style.display = 'none';
  try {
    document.body.append(a);
    a.click();
  } finally {
    a.remove();
    setTimeout(() => { try { URL.revokeObjectURL(url); } catch { } }, 1000);
  }
}

/* --------------------------------------------------------------- streaming */

export async function sendMessage(text: string, options: { fromLoop?: boolean; goalAction?: 'resume'; planId?: string; shown?: string; title?: string; markdown?: boolean; reattach?: string; requestId?: string; wake?: boolean } = {}) {
  const reattach = options.reattach;
  if (state.streaming && !reattach) {
    const waiting = state.activeSession, line = text.trim();
    if (waiting && line && !options.planId && !options.goalAction) {
      try { if (!(await queueMessage(waiting, line))) pushToast('info', 'The assistant is still answering', 'Send your message when it has finished.'); }
      catch (e) { pushToast('error', 'The message was not queued', plainFailureText(e instanceof Error ? e.message : String(e)).message); }
    }
    return;
  }
  const resume = options.goalAction === 'resume';
  const planStart = options.planId;
  const trimmedText = text.trim();
  const loopCommand = options.fromLoop || resume || planStart || reattach ? null : parseLoop(trimmedText);
  if (loopCommand) { await sessCtrl.runLoopCommand(loopCommand); return; }
  const demoPrompt = resume || planStart || reattach ? null : timeSkipPrompt(trimmedText);
  if (demoPrompt !== null) {
    if (demoPrompt && (state.remoteModel || nativeState()?.instances.some(i => i.status === 'ready'))) void sessCtrl.startTimeSkipReal(demoPrompt);
    else if (state.connection === 'live' && demoPrompt) pushToast('info', 'Load a model first', 'Time-skip works on a loaded model. Choose one on the Models tab, then try again.');
    else if (state.connection === 'connecting' && demoPrompt) pushToast('info', 'Still starting up', 'Time-skip needs the app to finish starting. Try again in a moment.');
    else sessCtrl.startTimeSkipDemo(demoPrompt);
    return;
  }
  const native = nativeState();
  if (state.connection === 'live' && !reattach) {
    if (!native && !state.remoteModel && !state.library?.loaded) { pushToast('info', 'Still starting up', 'Strata is still checking your models. Try again in a moment.'); return; }
    const why = noModelNotice(native, { remote: !!state.remoteModel, libraryLoaded: !!state.library?.loaded });
    if (why) { pushToast('info', why.title, why.message); return; }
  }
  const pictureCheck = pictureStatus(native, state.remoteModel, state.providers);
  if (!reattach && pendingChatPhotos(state.activeSession).length && !pictureCheck.ok) { pushToast('error', 'This model cannot read pictures', tr(pictureCheck.message)); return; }
  const pictures = reattach ? [] : takeChatPhotos(state.activeSession);
  const body = trimmedText || (pictures.length ? 'Describe this picture.' : '');
  if (!body && !resume && !planStart && !reattach) return;

  let sessionId = reattach ?? state.activeSession;
  if (!sessionId) sessionId = newSession().id;
  if (liveTurns.has(sessionId)) {
    if (!reattach) return;
    const prev = liveTurns.get(sessionId);
    if (prev) { prev.abort.abort(); markTurn(sessionId, null, prev); }
  }

  const currentSess = state.sessions.find(s => s.id === sessionId);
  const currentMsgs = currentSess?.messages ?? [];
  const quoteSources = takeQuoteSources(body);
  const nowIso = new Date().toISOString();
  const userMsg: ChatMessage = { id: uid('m'), role: 'user', content: options.shown ?? body, at: nowIso, ...(pictures.length ? { photos: pictures } : {}), ...(options.markdown ? { markdown: true } : {}), ...(quoteSources ? { quotes: quoteSources } : {}) };
  const lastReply = reattach ? currentMsgs.at(-1) : undefined;
  const resumedReply = lastReply?.role === 'assistant' && (!options.wake || lastReply.requestId === options.requestId) ? lastReply : undefined;
  let assistantId = resumedReply?.id ?? uid('m');
  const assistantMsg: ChatMessage = { id: assistantId, role: 'assistant', content: '', at: nowIso, streaming: true };

  // Local native chat has a tokenizer and reports an explicit context overflow.
  // A fixed message count silently discarded even very short earlier turns.
  // Keep the remote provider's existing history policy and skip reattach work.
  const localNative = !state.remoteModel && native?.instances?.some(i => i.status === 'ready');
  const eligible = (m: ChatMessage) =>
    !m.timeSkipId && !m.local && (m.role === 'user' || m.role === 'assistant') && m.content.trim();
  const prior = reattach ? [] : localNative ? currentMsgs.filter(eligible) : (() => {
    // A remote model only receives the last 40 eligible turns; stop scanning once
    // they are found instead of filtering a thousand-message history first.
    const recent: ChatMessage[] = [];
    for (let i = currentMsgs.length - 1; i >= 0 && recent.length < 40; --i) {
      if (eligible(currentMsgs[i])) recent.push(currentMsgs[i]);
    }
    return recent.reverse();
  })();
  const provisionalTitle = shortTitle(body);
  const shouldAutoTitle = !reattach && !resume && !planStart && !options.title && prior.length === 0 && currentMsgs.length === 0;
  let turnFinished = false;

  patchSession(sessionId, (s) => reattach ? ({
    ...s,
    messages: resumedReply ? s.messages.map(m => m.id === resumedReply.id ? { ...m, streaming: true } : m) : [...s.messages, assistantMsg],
  }) : ({
    ...s,
    defaultTitle: false,
    title: s.messages.length === 0 && !resume && !planStart ? (options.title ?? provisionalTitle) : s.title,
    updatedAt: nowIso,
    messages: [...s.messages, ...(resume || planStart ? [] : [userMsg]), assistantMsg],
  }));

  const turnAbort = new AbortController();
  const turn: LiveTurn = { abort: turnAbort, agent: false };
  const isCurrentTurn = () => liveTurns.get(sessionId) === turn;
  markTurn(sessionId, turn);

  const patchAssistant = (fn: (m: ChatMessage) => ChatMessage) =>
    patchSession(sessionId, (s) => ({ ...s, updatedAt: new Date().toISOString(), messages: s.messages.map((m) => (m.id === assistantId ? fn(m) : m)) }));

  const started = performance.now();
  const imageSlots = photoHistorySlots(prior, pictures.length);
  const applyReasoning = (text: string) => patchAssistant((m) => ({ ...m, reasoning: (m.reasoning ?? '') + text, reasoningStartedAt: m.reasoningStartedAt ?? Date.now() }));
  const estimatedInputTokens = Math.ceil((body.length + prior.reduce((n, p) => n + p.content.length, 0)) / 4);
  const applyDelta = (text: string) => patchAssistant((m) => {
    const content = tidyAnswer(m.content + text);
    const reasoningMs = m.reasoningStartedAt && m.reasoningMs === undefined
      ? Math.max(0, Date.now() - m.reasoningStartedAt)
      : m.reasoningMs;
    const count = Math.max(1, Math.ceil((content.length + (m.reasoning?.length ?? 0)) / 4));
    return {
      ...m,
      content,
      ...(reasoningMs !== undefined ? { reasoningMs } : {}),
      ...(m.blocks ? { blocks: appendText(m.blocks, text) } : {}),
      tokens: m.usageSource === 'estimated' && m.tps ? m.tokens : count,
      inputTokens: m.inputTokens ?? estimatedInputTokens,
      usageSource: 'estimated',
    };
  });
  const coalescer = createStreamCoalescer({
    onDelta: applyDelta,
    onReasoning: applyReasoning,
    canWrite: () => liveTurns.get(sessionId) === turn && state.sessions.some(s => s.id === sessionId),
  });
  let waitingTimer: ReturnType<typeof setTimeout> | null = null;
  const flushWaiting = () => {
    if (waitingTimer !== null) { clearTimeout(waitingTimer); waitingTimer = null; }
    coalescer.flushWaiting();
  };
  turn.flush = flushWaiting;
  const queueText = (kind: 'reasoning' | 'delta', text: string) => {
    if (!coalescer.queueText(kind, text)) waitingTimer ??= setTimeout(flushWaiting, 90);
  };
  try {
    const history = reattach ? undefined : await (async () => {
      let missing = false;
      const built = await Promise.all(prior.map(async (m, index) => {
        const included = pictureCheck.ok ? (m.photos ?? []).filter((_, p) => imageSlots.has(`${index}:${p}`)) : [];
        const omitted = (m.photos ?? []).filter(p => !included.includes(p));
        const { found, lost } = await readHistoryPictures(included, photoData);
        if (lost.length) missing = true;
        const text = m.content + (omitted.length ? `\n[Earlier pictures: ${omitted.map(p => p.name).join(', ')}. Their pixels are outside this model's image context; ask to reattach them if needed.]` : '') + lostPicturesNote(lost);
        return { role: m.role, content: found.length ? [{ type: 'text', text }, ...found.map(f => ({ type: 'image_url', image_url: { url: f.url } }))] : text };
      }));
      if (missing) pushToast('warn', 'Some earlier pictures are missing', 'Pictures from earlier messages are no longer stored in this browser, so the model does not see them in this answer. Attach them again if they matter.');
      return built;
    })();
    if (turnAbort.signal.aborted) return;
    const imageIds = !reattach && pictures.length ? await uploadChatPhotos(pictures, sessionId) : undefined;
    if (turnAbort.signal.aborted) return;
    const latestSess = state.sessions.find(s => s.id === sessionId);
    const latestPrefs = latestSess?.preferences;
    const latestNative = nativeState();
    await streamPost(
      reattach ? '/api/chat/attach' : planStart ? '/api/plan/start-goal' : '/api/chat/stream',
      reattach ? { sessionId, ...(options.requestId ? { requestId: options.requestId } : {}) } : {
        sessionId,
        ...(planStart ? { planId: planStart } : {}),
        ...(resume ? { goalAction: 'resume' } : planStart ? {} : { message: body }),
        history,
        model: state.library?.loaded ?? state.library?.current ?? null,
        remoteModel: state.remoteModel,
        nativeModelId: latestNative?.instances.length ? latestNative.defaultId : undefined,
        ...(imageIds ? { imageIds } : {}),
        useTools: latestPrefs?.useTools === true,
        ...(latestPrefs?.agent === false ? { agent: false } : {}),
        thinking: resolveDefaultThinking(state, sessionId),
        thinkingBudget: latestPrefs?.thinkingBudget ?? 0,
        mode: latestPrefs?.mode ?? 'manual',
        ...buildAutoTunePayload(state, sessionId, body),
        workspaceId: workspaceIdForSession(state.workspaces, latestSess) ?? state.activeWorkspace,
      },
      (frame) => {
        if (turnAbort.signal.aborted || !isCurrentTurn()) return;
        if (frame.type === 'delta' && typeof frame.key === 'string') frame = { ...frame, text: tr(frame.key, Array.isArray(frame.values) ? frame.values : undefined) };
        const type = frame.type as string;
        if (type === 'delta' || type === 'reasoning') { queueText(type, String(frame.text ?? '')); return; }
        flushWaiting();
        if (type === 'start' && frame.agent === true) { const t = liveTurns.get(sessionId); if (t) t.agent = true; }
        if (type === 'start' && frame.resumed === true) patchAssistant(m => ({ ...m, error: undefined, errorCode: undefined }));
        if (type === 'queued') {
          patchAssistant(m => ({ ...m, requestId: String(frame.requestId) }));
        } else if (type === 'start') {
          patchAssistant((m) => applyStartFrame(m, frame));
        } else if (type === 'resync') {
          patchAssistant(m => applyResyncFrame(m, frame));
        } else if (type === 'status') {
          applyStatusFrame(sessionId, frame as Record<string, unknown>);
          const statusText = typeof frame.text === 'string' ? frame.text.trim() : '';
          if (statusText) patchAssistant(m => applyActivityUpdate(m, statusText));
          if (frame.code === 'waiting-approval' && lastApprovalNotice !== `${sessionId}:${String(frame.seq)}`) {
            lastApprovalNotice = `${sessionId}:${String(frame.seq)}`;
            const tool = (frame.args as { tool?: unknown } | undefined)?.tool;
            void approvalNeeded(state.approvalNotify, typeof tool === 'string' ? tool : '');
          }
        } else if (type === 'goal') {
          applyGoalFrame(sessionId, frame.goal);
        } else if (type === 'plan') {
          applyPlanFrame(sessionId, frame.plan);
          const planned = frame.plan as { id?: unknown } | null;
          if (frame.event === 'proposed' && planned && typeof planned.id === 'string') { const pid = planned.id; patchAssistant(m => ({ ...m, planId: pid })); }
        } else if (type === 'agent-follow-up') {
          const { id, text, at } = (frame.message ?? {}) as { id?: unknown; text?: unknown; at?: unknown };
          const continuation = recordAgentFollowUp(sessionId, { id, text, at }, assistantId);
          if (continuation) assistantId = continuation;
        } else if (type === 'queued-message') {
          applyQueueFrame(sessionId, frame.queue);
          const sent = frame.message as { text?: unknown } | undefined;
          if (frame.state === 'delivered' && sent && typeof sent.text === 'string') {
            const before = assistantId; assistantId = uid('m');
            const deliveredAt = new Date().toISOString();
            const quotes = takeQuoteSources(sent.text);
            const next: ChatMessage = { id: assistantId, role: 'assistant', content: '', at: deliveredAt, streaming: true };
            patchSession(sessionId, sess => ({ ...sess, messages: [...sess.messages.map(m => m.id === before ? { ...m, streaming: false } : m), { id: uid('m'), role: 'user', content: sent.text as string, at: deliveredAt, ...(quotes ? { quotes } : {}) }, next] }));
          }
        } else if (type === 'queued-release') {
          const left = Array.isArray(frame.messages) ? frame.messages.flatMap(q => (q && typeof (q as { text?: unknown }).text === 'string' ? [String((q as { text: string }).text)] : [])) : [];
          if (left.length) releasedMessages.set(sessionId, [...(releasedMessages.get(sessionId) ?? []), ...left].slice(-50));
        } else if (type === 'plan-step') {
          /* handled via plan frame */
        } else if (type === 'notice') {
          const code = String(frame.code ?? 'notice');
          if (!noticed.has(code)) { if (noticed.size >= 200) noticed.clear(); noticed.add(code); pushToast('info', 'Agent', plainFailureText(String(frame.message ?? '')).message); }
        } else if (type === 'agent-question') {
          addAgentAsk(sessionId, frame);
        } else if (type === 'agent-question-end') {
          removeAgentAsk(sessionId, String(frame.callId ?? ''));
        } else if (type === 'agent-tool-draft') {
          patchAssistant(m => applyAgentToolDraftFrame(m, frame));
        } else if (type === 'agent-tool') {
          patchAssistant(m => applyAgentToolFrame(m, frame.tool as ToolCall));
        } else if (type === 'agent') {
          const id = typeof (frame.agent as { id?: unknown } | undefined)?.id === 'string' ? (frame.agent as { id: string }).id : '';
          patchSession(sessionId, s => id && s.dismissedAgentIds?.includes(id) ? s : ({ ...s, agents: updateAgent(s.agents ?? [], frame.agent) }));
        } else if (type === 'deliverable') {
          const file = readDeliverable(frame);
          if (file) patchAssistant(m => ({ ...m, deliverables: mergeDeliverable(m.deliverables, file) }));
        } else if (type === 'skills-used') {
          const skills = readSkills(frame);
          if (skills.length) patchAssistant(m => ({ ...m, skills }));
        } else if (type === 'activity-group') {
          const group = readGroup(frame);
          if (group) patchAssistant(m => ({ ...m, blocks: upsertGroup(m.blocks ?? (m.content ? appendText(undefined, m.content) : undefined), group) }));
        } else if (type === 'artifacts' && Array.isArray(frame.artifacts)) {
          patchAssistant(m => ({ ...m, artifacts: frame.artifacts as PreviewArtifact[] }));
        } else if (type === 'native-tool') {
          patchAssistant(m => applyNativeToolFrame(m, frame));
        } else if (type === 'tool') {
          const tool = frame.tool as ChatMessage['tools'] extends (infer T)[] | undefined ? T : never;
          patchAssistant((m) => ({ ...m, tools: [...(m.tools ?? []), { ...tool, state: 'proposed' }] }));
        } else if (type === 'stats') {
          patchAssistant((m) => applyStatsFrame(m, frame));
        } else if (type === 'context') {
          const used = Number(frame.contextTokens), max = Number(frame.contextMax);
          if (Number.isFinite(used) && used > 0) patchAssistant((m) => ({ ...m, contextUsed: used, ...(Number.isFinite(max) && max > 0 ? { contextMax: max } : {}) }));
        } else if (type === 'error') {
          clearStatus(sessionId);
          const failure = typeof frame.key === 'string' ? null : chatFailure(String(frame.message ?? 'Engine error'));
          const said = typeof frame.key === 'string' ? tr(frame.key, Array.isArray(frame.values) ? frame.values : undefined) : failure!.message;
          const detail = typeof frame.details === 'string' && frame.details ? frame.details : failure && failure.kind !== 'plain' && failure.detail && failure.detail !== said ? failure.detail : undefined;
          patchAssistant((m) => ({ ...m, drafts: undefined, error: said, streaming: false, ...(typeof frame.code === 'string' ? { errorCode: frame.code } : {}), ...(detail ? { errorDetail: detail } : {}) }));
          turnFinished = true;
        } else if (type === 'done') {
          clearStatus(sessionId);
          const rawDur = Number(frame.durationMs);
          workFinished(state.doneSound, Number.isFinite(rawDur) && rawDur >= 0 ? rawDur : Math.max(0, performance.now() - started));
          patchSession(sessionId, (sess) => {
            const withDoneMsg: Session = {
              ...sess,
              updatedAt: new Date().toISOString(),
              messages: sess.messages.map((m) => (m.id === assistantId ? applyDoneMessageFrame(m, frame, started) : m)),
            };
            return applyDoneSessionFrame(withDoneMsg, frame);
          });
          turnFinished = true;
          flushSessions();
        }
      },
      turnAbort.signal,
    );
  } catch (err) {
    if (isCurrentTurn()) {
      flushWaiting();
      if (reattach && (err as { status?: number } | null)?.status === 404) {
        patchAssistant((m) => ({ ...m, streaming: false, drafts: undefined }));
      } else if (!turnAbort.signal.aborted && (err as { name?: string } | null)?.name !== 'AbortError') {
        patchAssistant((m) => ({ ...m, streaming: false, drafts: undefined, error: err instanceof Error ? err.message : 'Engine error' }));
        pushToast('error', 'Generation failed', err instanceof Error ? err.message : undefined);
      } else {
        patchAssistant((m) => ({ ...m, streaming: false, drafts: undefined }));
      }
    }
    turnFinished = true;
  } finally {
    const owned = isCurrentTurn();
    if (waitingTimer !== null) { clearTimeout(waitingTimer); waitingTimer = null; }
    if (owned && !turnAbort.signal.aborted) coalescer.flushWaiting();
    coalescer.cancel();
    if (owned && !turnFinished) {
      patchAssistant((m) => (m.streaming ? { ...m, streaming: false, drafts: undefined } : m));
    }
    if (owned) {
      flushSessions();
      if (turnFinished && state.autoChatTitle && shouldAutoTitle) {
        scheduleAutoChatTitle(core, sessionId, assistantId, provisionalTitle, body, renameSession);
      }
      clearStatus(sessionId);
    }
    markTurn(sessionId, null, turn);
    if (owned) {
      removeAgentAsk(sessionId);
      const next = releasedMessages.get(sessionId)?.shift();
      if (next !== undefined) {
        if (!releasedMessages.get(sessionId)?.length) releasedMessages.delete(sessionId);
        if (state.sessions.some(s => s.id === sessionId)) setTimeout(() => { if (state.sessions.some(s => s.id === sessionId) && !liveTurns.has(sessionId)) void sendMessage(next); }, 0);
      }
    }
  }
}

/* ------------------------------------------- tool grants & turn takeover */

function answerAgentTool(sessionId: string, messageId: string, tool: ToolCall, approved: boolean) {
  const setState = (state_: ToolCall['state'], result?: string) => patchSession(sessionId, s => ({
    ...s,
    messages: s.messages.map(m => m.id === messageId ? { ...m, tools: (m.tools ?? []).map(t => t.id === tool.id ? { ...t, state: state_, ...(result !== undefined ? { result } : {}) } : t) } : m),
  }));
  setState(approved ? 'running' : 'denied');
  api.post('/api/chat/approval', { sessionId, toolId: tool.id, decision: approved ? 'approve' : 'deny' }).catch(error => {
    if (error instanceof ApiError && error.status === 409) setState('error', error.message);
    else setState('proposed');
    pushToast('error', 'That answer was not delivered', error instanceof Error ? error.message : undefined);
  });
}

export function bootOnce() {
  if ((globalThis as { __strataBooted?: boolean }).__strataBooted) return;
  (globalThis as { __strataBooted?: boolean }).__strataBooted = true;
  void bootstrap();
}

let takeOverInFlight: Promise<void> | null = null;
function takeOverTurns(): Promise<void> {
  if (takeOverInFlight) return takeOverInFlight;
  const p = runTakeOverTurns().finally(() => { if (takeOverInFlight === p) takeOverInFlight = null; });
  takeOverInFlight = p;
  return p;
}
async function runTakeOverTurns() {
  let running: { chatId: string; requestId?: string; wake?: boolean }[] = [];
  let woken: { chatId: string; requestId: string }[] = [];
  try {
    const active = await api.get<{ turns: { chatId: string; requestId?: string; wake?: boolean }[]; woken?: { chatId: string; requestId: string }[] }>('/api/chat/active');
    running = active.turns;
    woken = active.woken ?? [];
  } catch { /* an older host, or none reachable */ }
  const live = new Set(running.map(t => t.chatId));
  for (const t of running) if (state.sessions.some(s => s.id === t.chatId) && !liveTurns.has(t.chatId)) void sendMessage('', { reattach: t.chatId, ...(t.wake && t.requestId ? { requestId: t.requestId, wake: true } : {}) });
  const wokenByChat = new Map<string, string[]>();
  for (const w of woken) if (state.sessions.some(s => s.id === w.chatId) && !live.has(w.chatId)) wokenByChat.set(w.chatId, [...(wokenByChat.get(w.chatId) ?? []), w.requestId]);
  for (const [chatId, requestIds] of wokenByChat) if (!liveTurns.has(chatId)) void requestIds.reduce<Promise<unknown>>((before, requestId) => before.then(() => sendMessage('', { reattach: chatId, requestId, wake: true })), Promise.resolve());
  const cut = state.sessions.filter(s => !live.has(s.id) && !liveTurns.has(s.id)).slice().sort((a, b) => (a.updatedAt < b.updatedAt ? 1 : -1)).slice(0, 12).flatMap(s => {
    const last = s.messages[s.messages.length - 1];
    return last?.role === 'assistant' && last.requestId && last.usageSource === undefined && !last.local ? [{ id: s.id, requestId: last.requestId }] : [];
  });
  await Promise.allSettled(cut.map(c => sendMessage('', { reattach: c.id, requestId: c.requestId })));
}

if (typeof matchMedia === 'function') {
  const mq = matchMedia('(prefers-color-scheme: dark)');
  const onScheme = () => { if (state.theme === 'system') applyPrefs(); };
  if (typeof mq?.addEventListener === 'function') mq.addEventListener('change', onScheme);
  else mq?.addListener?.(onScheme);
}

export function extendActiveSessionThinkingBudget(nextBudget: number) {
  if (!Number.isFinite(nextBudget)) return;
  const clamped = Math.max(256, Math.min(4096, Math.round(nextBudget)));
  try {
    const mixPrefs = loadDesktopMixUiPrefs();
    saveDesktopMixUiPrefs({ ...mixPrefs, thinkBudget: clamped });
  } catch { /* restricted WebKitGTK storage */ }
  if (state.activeSession) setChatPreferences(state.activeSession, { thinkingBudget: clamped });
}

let rxReloadInFlight = false;
if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('strata:rx7800xt-mix-config', (ev: Event) => {
    const detail = (ev as CustomEvent<Partial<DesktopMixRuntimeConfig> | undefined>).detail;
    if (!detail) return;
    const patch: NonNullable<Session['preferences']> = {};
    // Legacy callers may send the full config. The bar sends budget only:
    // changing it should not reset a separate temperature or context choice.
    if (detail.budget) {
      const cur = state.sessions.find(s => s.id === state.activeSession);
      patch.rx7800xtOverrides = {
        ...(cur?.preferences?.rx7800xtOverrides ?? {}),
        ...(Number.isFinite(detail.temperature) ? { temperature: detail.temperature } : {}),
        ...(Number.isFinite(detail.budget.nCtx) && detail.budget.nCtx > 0 ? { nCtx: detail.budget.nCtx } : {}),
        ...(typeof detail.budget.osProfile === 'string' && detail.budget.osProfile ? { osProfile: detail.budget.osProfile } : {}),
      };
    }
    if (typeof detail.thinkBudget === 'number' && Number.isFinite(detail.thinkBudget) && detail.thinkBudget >= 0) {
      patch.thinkingBudget = detail.thinkBudget;
    }
    if (Object.keys(patch).length) setChatPreferences(state.activeSession ?? undefined, patch);
  });

  window.addEventListener('strata:rx7800xt-reload-model', (ev: Event) => {
    if (rxReloadInFlight) return;
    let detail = (ev as CustomEvent<RememberedModelRecord | undefined>).detail ?? null;
    if (!detail) { try { detail = loadLastLoadedModel(); } catch { detail = null; } }
    if (!detail?.path) { try { clearLastLoadedModel(); } catch { } go('models'); return; }
    const finish = () => { rxReloadInFlight = false; };
    const target = rememberedTarget(detail, nativeState(), state.library?.variants);
    // The catalog may still be booting. Do not erase a valid model id just
    // because this snapshot cannot resolve it yet.
    if (!target) { go('models'); return; }
    rxReloadInFlight = true;
    if ('variant' in target) {
      void loadVariant(target.variant).then(ok => {
        if (ok) selectRemoteModel(null);
        else go('models');
      }).catch(() => { go('models'); }).finally(finish);
      return;
    }
    const action = 'instance' in target
      ? nativeAction(`instances/${target.instance}/default`)
      : nativeAction('operations', { kind: 'load', args: { model: target.native } });
    void action.then(() => { selectRemoteModel(null); }).catch(() => { go('models'); }).finally(finish);
  });
}
