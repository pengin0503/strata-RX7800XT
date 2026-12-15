import { api, ApiError, onEvent, type StreamEvent } from './client';
import { sessionContextUsed } from './chat-metrics';
import { estimate, execution, contextTokens } from './experience';
import { applyGoalFrame } from './goal';
import { catalogLoaded, loadCatalog, setTranslationLanguage, validLanguage, type Language } from './i18n';
import { applyNativeEvent, nativeState } from './native';
import { applyPlanFrame, applyQueueFrame } from './plan';
import { navigate, type Route } from './router';
import { newestServingState } from './serving-state';
import { workspaceIdForSession } from './session-workspace';
import { approvalNeeded, workFinished } from './attention';
import { applyBrowserViewEvent } from './browser-view';
import { WINDOW_ID } from './chat-sync';
import { postWithFolderFallback } from './folder-pick';
import { updateAgent } from './agents';
import { appendText } from './deliverables';
import { tidyAnswer } from './answer-text';
import { isProgressiveActivityUpdate } from './work-log';
import { validWhileBusy, type WhileBusy } from './while-busy';
import { applyManualAutoTuneOverrides, computeZeroConfigAutoTune, type OsProfileId } from './zeroConfigAutoTuner.mjs';
import { saveLastLoadedModel } from './mixServeDesktopBridge.mjs';
import {
  CONTENT_FS_MAX,
  CONTENT_FS_MIN,
  safeSessionStorageRemove,
  safeSessionStorageSet,
  uid,
  validChatDefaults,
  type AppState,
  type ChatDefaults,
  type StoreCore,
  type Toast,
} from './store-types';
import type {
  ChatMessage,
  EngineConfig,
  Hardware,
  ImageModelChoice,
  ImageModelLibrary,
  ModelConnectionDraft,
  ModelLibrary,
  ModelProviders,
  MonitorState,
  RuntimeModels,
  ServingState,
  Session,
  SetupState,
  Skill,
  ToolCall,
  ToolDraft,
  Workspace,
  WorkspaceFile,
} from './types';

const CTRL_CHARS_RE = /[\x00-\x1f]/g;
const CURRENCY_CODE_RE = /^[A-Za-z]{3}$/;
const INKLING_MINI_RE = /^inkling-2-mini/i;

const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e));
const finNum = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) ? v : undefined);

/* ------------------------------------------- rAF leading-edge text coalescer */

export interface StreamCoalescerOptions {
  onDelta: (text: string) => void;
  onReasoning: (text: string) => void;
  /** Guards against stale chat ID / deleted session / superseded turn writeback. */
  canWrite?: () => boolean;
  raf?: (cb: () => void) => number;
  cancelRaf?: (id: number) => void;
}

export interface StreamCoalescer {
  /**
   * Queues text. Returns `true` if flushed immediately (leading edge) or
   * scheduled via rAF; returns `false` if no rAF is available so the caller
   * can arm a fallback timer.
   */
  queueText: (kind: 'reasoning' | 'delta', text: string) => boolean;
  /** Synchronously drains any buffered text and cancels any pending rAF. */
  flushWaiting: () => void;
  /** Cancels any pending rAF and discards buffered text (e.g. deleted session). */
  cancel: () => void;
}

export function createStreamCoalescer(opts: StreamCoalescerOptions): StreamCoalescer {
  const waiting: { kind: 'reasoning' | 'delta'; chunks: string[] }[] = [];
  let cancelScheduled: (() => void) | null = null;
  let hasFlushedFirst = false;
  let lastKind: 'reasoning' | 'delta' | null = null;

  const getRaf = () => opts.raf ?? (typeof requestAnimationFrame === 'function' ? requestAnimationFrame : null);
  const getCancelRaf = () => opts.cancelRaf ?? (typeof cancelAnimationFrame === 'function' ? cancelAnimationFrame : null);

  const clearScheduled = () => {
    if (cancelScheduled !== null) {
      const cancel = cancelScheduled;
      cancelScheduled = null;
      cancel();
    }
  };

  const flushWaiting = () => {
    clearScheduled();
    if (!waiting.length) return;
    const pending = waiting.splice(0);
    if (opts.canWrite && !opts.canWrite()) return;
    for (const item of pending) {
      const text = item.chunks.length === 1 ? item.chunks[0] : item.chunks.join('');
      if (item.kind === 'delta') opts.onDelta(text);
      else opts.onReasoning(text);
    }
  };

  const scheduleRaf = (): boolean => {
    if (cancelScheduled !== null) return true;
    const raf = getRaf();
    if (typeof raf !== 'function') return false;
    let fired = false;
    const id = raf(() => {
      fired = true;
      cancelScheduled = null;
      flushWaiting();
    });
    if (!fired) {
      const cancelRaf = getCancelRaf();
      cancelScheduled = () => { if (typeof cancelRaf === 'function') cancelRaf(id); };
    }
    return true;
  };

  const queueText = (kind: 'reasoning' | 'delta', text: string): boolean => {
    if (!text) return true;
    const last = waiting[waiting.length - 1];
    if (last && last.kind === kind) last.chunks.push(text);
    else waiting.push({ kind, chunks: [text] });
    const leading = !hasFlushedFirst || (lastKind === 'reasoning' && kind === 'delta');
    hasFlushedFirst = true;
    lastKind = kind;
    if (leading) {
      flushWaiting();
      return true;
    }
    return scheduleRaf();
  };

  const cancel = () => {
    clearScheduled();
    waiting.length = 0;
  };

  return { queueText, flushWaiting, cancel };
}

/* ----------------------------------------------------- stream frame helpers */

export function buildAutoTunePayload(state: AppState, sessionId: string, body: string): Record<string, unknown> {
  if (state.remoteModel) return {};
  const cur = state.sessions.find(s => s.id === sessionId);
  const osProfile: OsProfileId = state.hardware?.host?.platform === 'win32'
    ? 'windows_11_wddm'
    : 'ubuntu_2404_display';
  const native = nativeState();
  const active = native?.instances?.find(i => i.id === native.defaultId && i.status === 'ready');
  const tuned = applyManualAutoTuneOverrides(
    computeZeroConfigAutoTune({
      promptText: body,
      usedTokens: sessionContextUsed(cur),
      currentCtx: active?.metrics?.engine?.max_context ?? active?.context,
      promptTokens: Math.ceil(body.length / 4),
      osProfile,
    }),
    cur?.preferences?.rx7800xtOverrides ?? null,
  );
  return {
    rx7800xtAutoTune: {
      // Do not turn an automatic preview into a new sampling default.
      ...(Number.isFinite(cur?.preferences?.rx7800xtOverrides?.temperature)
        ? { temperature: tuned.temperature } : {}),
      n_ctx: tuned.nCtx,
      n_batch: tuned.nBatch,
      n_ubatch: tuned.nUbatch,
      draft_n: tuned.draftN,
      os_profile: tuned.osProfile,
    },
  };
}

export function applyActivityUpdate(m: ChatMessage, text: string): ChatMessage {
  const existing = m.activity;
  const prev = existing?.at(-1);
  if (prev && prev.text === text) return m;
  const now = Date.now();
  if (!existing || !existing.length) {
    return { ...m, activity: [{ text, at: now }] };
  }
  const prev2 = existing.at(-2);
  if (prev2 && isProgressiveActivityUpdate(prev2.text, text) && isProgressiveActivityUpdate(prev!.text, text)) {
    const activity = existing.slice(-80);
    activity[activity.length - 1] = { text, at: now };
    return { ...m, activity };
  }
  const base = existing.length >= 80 ? existing.slice(-79) : existing;
  return { ...m, activity: [...base, { text, at: now }] };
}

export function applyResyncFrame(m: ChatMessage, frame: Record<string, unknown>): ChatMessage {
  const said = String(frame.content ?? '');
  const thought = String(frame.reasoning ?? '');
  let next = m;
  if (said) {
    next = said.startsWith(next.content)
      ? { ...next, content: tidyAnswer(said), ...(next.blocks && said.length > next.content.length ? { blocks: appendText(next.blocks, said.slice(next.content.length)) } : {}) }
      : { ...next, content: tidyAnswer(said), blocks: undefined };
  }
  if (thought && thought.length >= (next.reasoning ?? '').length) {
    next = { ...next, reasoning: thought, reasoningStartedAt: next.reasoningStartedAt ?? Date.now() };
  }
  return next;
}

export function applyAgentToolDraftFrame(m: ChatMessage, frame: Record<string, unknown>): ChatMessage {
  const d = frame.draft as (ToolDraft & { done?: boolean }) | undefined;
  if (!d || typeof d.id !== 'string') return m;
  const { done, ...view } = d;
  if (done && !m.drafts?.some(x => x.id === d.id)) return m;
  const rest = (m.drafts ?? []).filter(x => x.id !== d.id);
  return { ...m, drafts: done ? (rest.length ? rest : undefined) : [...rest, view] };
}

export function applyAgentToolFrame(m: ChatMessage, tool: ToolCall): ChatMessage {
  const existing = m.tools?.find(t => t.id === tool.id);
  const next: ToolCall = { ...existing, ...tool, live: true };
  return { ...m, tools: existing ? m.tools!.map(t => (t.id === tool.id ? next : t)) : [...(m.tools ?? []), next] };
}

export function applyNativeToolFrame(m: ChatMessage, frame: Record<string, unknown>): ChatMessage {
  const event = frame.event as { event: string; id: string; name?: string; arguments?: Record<string, unknown>; text?: string; ok?: boolean; ms?: number };
  if (!event?.id) return m;
  const existing = m.tools?.find(t => t.id === event.id);
  const nextTool = {
    ...existing,
    id: event.id,
    name: event.name ?? existing?.name ?? 'Connected tool',
    args: event.arguments ?? existing?.args ?? {},
    preview: 'Authorized connected tool',
    effect: 'Access configured in the MCP server',
    scope: 'connected' as const,
    state: event.event === 'result' ? (event.ok ? 'done' as const : 'error' as const) : 'running' as const,
    result: event.text,
    durationMs: event.ms,
  };
  return {
    ...m,
    tools: existing
      ? m.tools!.map(t => (t.id === nextTool.id ? nextTool : t))
      : [...(m.tools ?? []), nextTool],
  };
}

export function applyStatsFrame(m: ChatMessage, frame: Record<string, unknown>): ChatMessage {
  return {
    ...m,
    tokens: finNum(frame.tokensOut) ?? m.tokens,
    tps: finNum(frame.tps) ?? m.tps,
    promptTps: finNum(frame.promptTps) ?? m.promptTps,
  };
}

export function scheduleAutoChatTitle(
  core: StoreCore,
  sessionId: string,
  assistantId: string,
  provisionalTitle: string,
  body: string,
  renameSession: (id: string, title: string) => void,
) {
  const state = core.getState();
  const sessNow = state.sessions.find(s => s.id === sessionId);
  const reply = sessNow?.messages.find(m => m.id === assistantId);
  if (sessNow && sessNow.title === provisionalTitle && reply && !reply.error && reply.content.trim()) {
    const n = nativeState();
    void api.post<{ title: string | null }>('/api/chat/title', {
      prompt: body,
      answer: reply.content.slice(0, 800),
      nativeModelId: n?.instances.length ? n.defaultId : undefined,
      remoteModel: state.remoteModel,
    }).then(res => {
      const nextTitle = typeof res?.title === 'string' ? res.title.trim() : '';
      const latest = core.getState().sessions.find(s => s.id === sessionId);
      if (nextTitle && latest && latest.title === provisionalTitle) {
        renameSession(sessionId, nextTitle);
      }
    }).catch(() => {});
  }
}

/* ------------------------------------------- transport & engine controller */

/** QAGUI 0213: how long one start-up GET may take, how often it is tried, and the pause between tries (a test may shorten them). */
export const bootstrapTiming = { timeoutMs: 8000, tries: 3, backoffMs: 400 };

/** One GET with a time limit, tried again after a timeout, a lost connection or a host error. A refusal (4xx) is final. */
export async function getWithRetry<T>(path: string): Promise<T> {
  const { timeoutMs, tries, backoffMs } = bootstrapTiming;
  const maxTries = Math.max(1, Number.isFinite(tries) ? tries : 1);
  let last: unknown;
  for (let attempt = 0; attempt < maxTries; attempt++) {
    if (attempt) await new Promise(r => setTimeout(r, backoffMs * 2 ** (attempt - 1)));
    const abort = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([
        api.get<T>(path, abort.signal),
        new Promise<never>((_, reject) => {
          timer = setTimeout(() => { abort.abort(); reject(new Error(`No answer from ${path}`)); }, timeoutMs);
        }),
      ]);
    } catch (err) {
      last = err;
      if (err instanceof ApiError && err.status >= 400 && err.status < 500) throw err;
    } finally {
      clearTimeout(timer);
    }
  }
  throw last;
}

export interface EngineDeps {
  lifecycleStatus: (s?: AppState) => { allowed: boolean; reason?: string };
  lifecycleAvailable: () => boolean;
  loadChatsFromHost: () => Promise<void>;
  enableSessionWriter: () => void;
  applyChatChange: (id: string, rev: number | null, deleted: boolean) => Promise<void>;
  applyTimeSkipEvent: (data: Record<string, unknown>) => void;
  patchSession: (id: string, fn: (s: Session) => Session, soon?: boolean) => void;
  sendMessage: (text: string, options?: Record<string, unknown>) => Promise<void>;
  takeOverTurns: () => Promise<void>;
  announcePortNotice: () => Promise<void>;
}

export function createEngineAndUiActions(core: StoreCore, deps: EngineDeps) {
  const setPref = (patch: Partial<AppState>) => { core.set(patch); core.savePrefs(); };
  const setBusy = (key: string, value: boolean) => core.set(s => ({ busy: { ...s.busy, [key]: value } }));
  const applyServing = (result: ServingState) => core.set({ serving: newestServingState(core.getState().serving, result) });

  /* ---------------------------------------------------------------- toasts */
  const toastTimers = new Map<string, ReturnType<typeof setTimeout>>();
  const TOAST_MS = 5200;

  function dismissToast(id: string) {
    const t = toastTimers.get(id);
    if (t) clearTimeout(t);
    toastTimers.delete(id);
    if (!core.getState().toasts.some((x) => x.id === id && !x.leaving)) return;
    core.set((s) => ({ toasts: s.toasts.map((x) => (x.id === id ? { ...x, leaving: true } : x)) }));
    setTimeout(() => {
      if (core.getState().toasts.some((x) => x.id === id)) {
        core.set((s) => ({ toasts: s.toasts.filter((x) => x.id !== id) }));
      }
    }, 340);
  }

  function pushToast(tone: Toast['tone'], title: string, body?: string, action?: Toast['action']): string {
    const state = core.getState();
    const existing = !action
      ? state.toasts.find((t) => !t.leaving && t.tone === tone && t.title === title && (t.body ?? '') === (body ?? '') && !t.action)
      : undefined;
    if (existing) {
      const prev = toastTimers.get(existing.id);
      if (prev) clearTimeout(prev);
      toastTimers.set(existing.id, setTimeout(() => dismissToast(existing.id), TOAST_MS));
      return existing.id;
    }
    const id = uid('toast');
    const next = [...state.toasts, { id, tone, title, body, ...(action ? { action } : {}) }];
    const overflow = next.length > 3 ? next.slice(0, next.length - 3) : [];
    for (const gone of overflow) {
      const t = toastTimers.get(gone.id);
      if (t) clearTimeout(t);
      toastTimers.delete(gone.id);
    }
    core.set({ toasts: overflow.length ? next.slice(-3) : next });
    if (!action) toastTimers.set(id, setTimeout(() => dismissToast(id), TOAST_MS));
    return id;
  }

  function holdToast(id: string) {
    const t = toastTimers.get(id);
    if (t) clearTimeout(t);
    toastTimers.delete(id);
  }

  function releaseToast(id: string) {
    if (toastTimers.has(id)) return;
    if (!core.getState().toasts.some((t) => t.id === id && !t.leaving)) return;
    toastTimers.set(id, setTimeout(() => dismissToast(id), TOAST_MS));
  }

  /* ------------------------------------------------------------ UI & prefs */

  function setConfigDraft(configDraft: string | null) {
    core.set({ configDraft });
    if (configDraft === null) safeSessionStorageRemove('strata.config-draft.v1');
    else safeSessionStorageSet('strata.config-draft.v1', configDraft);
  }

  function setNavOpen(navOpen: boolean) { core.set({ navOpen }); }
  function setSettingsSection(settingsSection: AppState['settingsSection']) { core.set({ settingsSection }); }
  function openSetup(open: boolean) { core.set({ setupOpen: open }); }
  function setPalette(open: boolean) { core.set({ paletteOpen: open }); }
  function setShortcuts(open: boolean) { core.set({ shortcutsOpen: open }); }

  function setTheme(theme: 'dark' | 'light' | 'system') { setPref({ theme }); }
  function toggleRail() { setPref({ rail: !core.getState().rail }); }

  let languageRequest = 0;
  let shellAnnounced = false;
  function rememberShellLanguage(language: Language) {
    api.post('/api/shell/prefs', { language }).catch(() => undefined);
  }
  function setLanguage(language: Language) {
    if (!validLanguage(language)) return;
    const request = ++languageRequest;
    const apply = () => {
      if (request !== languageRequest) return;
      setTranslationLanguage(language);
      setPref({ language });
      rememberShellLanguage(language);
    };
    if (catalogLoaded(language)) apply();
    else void loadCatalog(language).then(apply).catch(() => {});
  }

  function setFontFamily(fontFamily: string) {
    setPref({ fontFamily: fontFamily.trim().slice(0, 128).replace(CTRL_CHARS_RE, '') });
  }
  function setFocus(focus: boolean) { setPref({ focus }); }
  function toggleFocus() { setFocus(!core.getState().focus); }
  function setShareTelemetry(on: boolean) { setPref({ shareTelemetry: on }); }
  function setContentFontSize(px: number) {
    if (!Number.isFinite(px)) return;
    setPref({ contentFontSize: Math.min(CONTENT_FS_MAX, Math.max(CONTENT_FS_MIN, Math.round(px))) });
  }
  function setDensity(density: 'comfortable' | 'compact') { setPref({ density }); }
  function setMotion(motion: 'system' | 'full' | 'reduced') { setPref({ motion }); }
  function setTransparency(transparency: 'translucent' | 'opaque') { setPref({ transparency }); }
  function setElectricity(price: number, currency: string) {
    const ok = Number.isFinite(price) && price > 0 && price < 1000;
    setPref({
      electricityPrice: ok ? Math.round(price * 10000) / 10000 : 0,
      electricityCurrency: CURRENCY_CODE_RE.test(currency) ? currency.toUpperCase() : '',
    });
  }
  function setWhileBusy(whileBusy: WhileBusy) {
    if (validWhileBusy(whileBusy)) setPref({ whileBusy });
  }
  function setDoneSound(doneSound: boolean) { setPref({ doneSound }); }
  function setApprovalNotify(approvalNotify: boolean) { setPref({ approvalNotify }); }
  function setAutoUpdateCheck(autoUpdateCheck: boolean) { setPref({ autoUpdateCheck: autoUpdateCheck === true }); }
  function markAutoUpdateChecked(at = Date.now()) { setPref({ lastAutoUpdateCheckAt: Number.isFinite(at) ? at : Date.now() }); }
  function setAutoChatTitle(autoChatTitle: boolean) { setPref({ autoChatTitle: autoChatTitle === true }); }
  function setChatDefaults(patch: Partial<ChatDefaults>) {
    setPref({ chatDefaults: validChatDefaults({ ...core.getState().chatDefaults, ...patch }) });
  }
  function setUiScale(uiScale: number) { if (Number.isFinite(uiScale) && uiScale > 0) setPref({ uiScale }); }
  function setContrast(contrast: 'standard' | 'increased') { setPref({ contrast }); }

  function go(route: Route, param?: string) {
    navigate(route, param);
    if (core.getState().focus && route !== 'chat' && route !== 'settings') setFocus(false);
    core.set({ paletteOpen: false, navOpen: false });
  }

  /* ------------------------------------------------------------ providers */

  function applyProviders(providers: ModelProviders) {
    core.set({ providers });
  }
  async function saveModelConnection(draft: ModelConnectionDraft) {
    applyProviders(await api.post<ModelProviders>('/api/model-providers', draft));
  }
  async function removeModelConnection(id: string) {
    applyProviders(await api.del<ModelProviders>(`/api/model-providers/${encodeURIComponent(id)}`));
  }

  function libraryResponse(data: ModelLibrary): ModelLibrary {
    if (!data || !Array.isArray(data.variants)) throw new Error('The engine returned an incomplete model list. Retry the operation.');
    return data;
  }

  /* ------------------------------------------------------------- transport */

  function applyEvent(e: StreamEvent) {
    const data = e.data as Record<string, unknown>;
    if (!data || typeof data !== 'object') return;
    const state = core.getState();
    switch (e.event) {
      case 'monitor':
        core.set({ monitor: data as unknown as MonitorState });
        break;
      case 'skills':
        if (Array.isArray(data)) core.set({ skills: data as unknown as Skill[] });
        break;
      case 'models':
        if (Array.isArray(data.variants)) core.set({ library: data as unknown as ModelLibrary });
        break;
      case 'runtime':
        core.set({ runtime: data as unknown as RuntimeModels });
        break;
      case 'native':
        applyNativeEvent(data);
        break;
      case 'image-models':
        if (Array.isArray(data.variants)) core.set({ imageModels: data as unknown as ImageModelLibrary });
        break;
      case 'providers':
        applyProviders(data as unknown as ModelProviders);
        break;
      case 'goal':
        if (typeof data.chatId === 'string') applyGoalFrame(data.chatId, data.goal);
        break;
      case 'chat-wake':
        if (typeof data.chatId === 'string' && typeof data.requestId === 'string' && state.sessions.some(s => s.id === data.chatId) && !core.liveTurns.has(data.chatId)) {
          void deps.sendMessage('', { reattach: data.chatId, requestId: data.requestId, wake: true });
        }
        break;
      case 'plan':
        if (typeof data.chatId === 'string') applyPlanFrame(data.chatId, data.plan);
        break;
      case 'queue':
        if (typeof data.chatId === 'string') applyQueueFrame(data.chatId, data.queue);
        break;
      case 'timeskip':
        deps.applyTimeSkipEvent(data);
        break;
      case 'engine':
        core.set({ engine: data as unknown as EngineConfig });
        break;
      case 'serving':
        applyServing(data as unknown as ServingState);
        break;
      case 'setup':
        core.set({ setup: data as unknown as SetupState });
        break;
      case 'task': {
        const t = data as unknown as { title?: string; status?: string; attention?: string | null; error?: string | null };
        if (t.status === 'error') pushToast('error', 'Task failed', String(t.title ?? ''));
        else if (t.attention) { pushToast('warn', 'Task needs your yes', String(t.title ?? '')); void approvalNeeded(state.approvalNotify, String(t.title ?? '')); }
        else if (t.status === 'done') { pushToast('success', 'Task finished', String(t.title ?? '')); workFinished(state.doneSound, Infinity); }
        break;
      }
      case 'chats':
        if (typeof data.id === 'string' && data.from !== WINDOW_ID) {
          void deps.applyChatChange(data.id, typeof data.rev === 'number' ? data.rev : null, data.deleted === true);
        }
        break;
      case 'agent':
        if (typeof data.sessionId === 'string') {
          deps.patchSession(data.sessionId, s => ({ ...s, agents: updateAgent(s.agents ?? [], data.agent) }));
        }
        break;
      case 'browser-view':
        applyBrowserViewEvent(data);
        break;
      default:
        break;
    }
  }

  let closeEvents: (() => void) | null = null;
  let bootstrapSeq = 0;
  let eventsSeq = 0;
  let bootstrapInFlight: Promise<void> | null = null;

  async function runBootstrap(): Promise<void> {
    const seq = ++bootstrapSeq;
    core.applyPrefs();
    try {
      let chatsTimer: ReturnType<typeof setTimeout> | undefined;
      await Promise.race([
        deps.loadChatsFromHost(),
        new Promise<never>((_, reject) => {
          chatsTimer = setTimeout(() => reject(new Error('The chats did not load in time')), bootstrapTiming.timeoutMs);
        }),
      ]).catch(() => { deps.enableSessionWriter(); }).finally(() => clearTimeout(chatsTimer));

      const soft = <T,>(path: string) => getWithRetry<T>(path).catch(() => null);
      const late = {
        hardware: soft<Hardware>('/api/hardware'),
        monitor: soft<MonitorState>('/api/monitor'),
        skills: soft<Skill[]>('/api/skills'),
        providers: soft<ModelProviders>('/api/model-providers'),
        imageModels: soft<ImageModelLibrary>('/api/image-models'),
        runtime: soft<RuntimeModels>('/api/runtime'),
      };
      const [setup, library, engine, serving, workspaceState] = await Promise.all([
        getWithRetry<SetupState>('/api/setup'),
        getWithRetry<ModelLibrary>('/api/models'),
        getWithRetry<EngineConfig>('/api/engine'),
        getWithRetry<ServingState>('/api/serving'),
        getWithRetry<{ workspaces: Workspace[] }>('/api/workspaces'),
      ]);
      if (seq !== bootstrapSeq) return;
      const cur = core.getState();
      core.set({
        ready: true,
        setup,
        library: libraryResponse(library),
        engine,
        serving: newestServingState(cur.serving, serving),
        workspacePath: workspaceState.workspaces[0]?.path ?? '',
        workspaces: workspaceState.workspaces,
        activeWorkspace: workspaceState.workspaces.some(w => w.id === cur.activeWorkspace)
          ? cur.activeWorkspace
          : workspaceIdForSession(workspaceState.workspaces, cur.sessions.find(s => s.id === cur.activeSession)) ?? workspaceState.workspaces[0]?.id ?? null,
        connection: 'live',
      });
      void late.hardware.then(hardware => { if (hardware && seq === bootstrapSeq) core.set({ hardware }); });
      void late.monitor.then(monitor => { if (monitor && seq === bootstrapSeq) core.set({ monitor }); });
      void late.skills.then(skills => { if (skills && seq === bootstrapSeq) core.set({ skills }); });
      void late.providers.then(providers => { if (providers && seq === bootstrapSeq) applyProviders(providers); });
      void late.imageModels.then(imageModels => { if (imageModels && seq === bootstrapSeq) core.set({ imageModels }); });
      void late.runtime.then(runtime => { if (runtime && seq === bootstrapSeq) core.set({ runtime }); });
      if (!shellAnnounced) {
        shellAnnounced = true;
        void deps.announcePortNotice();
        rememberShellLanguage(core.getState().language);
      }
      closeEvents?.();
      const evSeq = ++eventsSeq;
      let reconnect = false;
      closeEvents = onEvent(
        (ev) => { if (evSeq === eventsSeq) applyEvent(ev); },
        (status) => {
          if (evSeq !== eventsSeq) return;
          if (status === 'offline') reconnect = true;
          if (status === 'live' && reconnect) {
            reconnect = false;
            void bootstrap().then(() => deps.takeOverTurns()).catch(() => {});
            return;
          }
          core.set({ connection: status });
        },
      );
      if (typeof window !== 'undefined' && !setup.complete && !setup.dismissed && !window.location.hash.includes('setup')) {
        navigate('setup');
      }
    } catch (err) {
      if (seq !== bootstrapSeq) return;
      core.set({ ready: true, connection: 'offline' });
      pushToast(
        'error',
        'Engine host unreachable',
        err instanceof Error ? err.message : 'Start it with `npm run host` and reload.',
      );
    }
  }

  function bootstrap(): Promise<void> {
    if (bootstrapInFlight) return bootstrapInFlight;
    const p = runBootstrap().finally(() => {
      if (bootstrapInFlight === p) bootstrapInFlight = null;
    });
    bootstrapInFlight = p;
    return p;
  }

  /* -------------------------------------------- models, engine, workspaces */

  let modelOpInFlight = false;
  let modelOpSeq = 0;
  let workspaceFilesSeq = 0;
  let workspaceFilesAbort: AbortController | null = null;

  async function refreshHardware() {
    setBusy('hardware', true);
    try { core.set({ hardware: await api.get<Hardware>('/api/hardware?reprobe=1') }); }
    finally { setBusy('hardware', false); }
  }

  function modelFits(id: string) {
    const state = core.getState();
    const model = state.library?.variants.find(v => v.id === id);
    if (state.library?.mode === 'real' && model && state.hardware && state.engine && ['too-large', 'unsupported'].includes(estimate(model, state.hardware, execution(Object.fromEntries(state.engine.expert.map(p => [p.id, p.value])), contextTokens(state.engine.beginner.contextLength))).fit)) {
      pushToast('warn', 'Choose a smaller model', 'The estimated memory requirement exceeds this computer.');
      return false;
    }
    return true;
  }

  async function selectImageModel(selected: ImageModelChoice) {
    setBusy('image:select', true);
    try { core.set({ imageModels: await api.patch<ImageModelLibrary>('/api/image-models', { selected }) }); }
    finally { setBusy('image:select', false); }
  }
  async function installImageModel(id: Exclude<ImageModelChoice, 'off'>) {
    core.set({ imageModels: await api.post<ImageModelLibrary>(`/api/image-models/${id}/install`) });
  }
  async function cancelImageModel(id: Exclude<ImageModelChoice, 'off'>) {
    core.set({ imageModels: await api.post<ImageModelLibrary>(`/api/image-models/${id}/cancel`) });
  }
  async function applyImageModel() {
    core.set({ imageModels: await api.post<ImageModelLibrary>('/api/image-models/apply') });
  }

  async function installVariant(id: string) {
    const busyKey = `install:${id}`;
    if (core.getState().busy[busyKey]) return false;
    setBusy(busyKey, true);
    try {
      const library = libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/install`));
      core.set({ library });
      const complete = library.variants.find(v => v.id === id)?.state === 'installed';
      pushToast(complete ? 'success' : 'info', complete ? 'Files installed' : library.mode === 'simulated' ? 'Example installation started' : 'Download started', complete ? 'Load the model to start a request.' : 'Progress is shown in Models.');
      return true;
    } catch (err) {
      pushToast('error', 'Download failed', err instanceof Error ? err.message : undefined);
      return false;
    } finally {
      setBusy(busyKey, false);
    }
  }

  async function cancelInstall(id: string) {
    try { core.set({ library: libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/cancel`)) }); }
    catch (e) { pushToast('error', 'Cancel failed', errMsg(e)); }
  }

  async function loadVariant(id: string) {
    if (!modelFits(id)) return false;
    if (!deps.lifecycleAvailable()) return false;
    const busyKey = `load:${id}`;
    if (modelOpInFlight || core.getState().busy[busyKey]) return false;
    const opSeq = ++modelOpSeq;
    modelOpInFlight = true;
    core.set((s) => ({ busy: { ...s.busy, [busyKey]: true }, actionError: null }));
    try {
      const library = libraryResponse(await api.post<ModelLibrary>(`/api/models/${id}/load`));
      if (opSeq !== modelOpSeq) return false;
      core.set({ library });
      const model = library.variants.find(v => v.id === id);
      if (library.loaded !== id || model?.state !== 'loaded') throw new Error(model?.error ?? 'The model did not finish loading.');
      try {
        saveLastLoadedModel({
          path: model?.id ?? id,
          name: model?.name ?? id,
          plePath: null,
          format: model?.quant ?? 'mix',
          loadedAt: new Date().toISOString(),
        });
      } catch { /* restricted WebKitGTK storage */ }
      pushToast('success', library.mode === 'simulated' ? 'Example model ready' : 'Model loaded', library.mode === 'simulated' ? 'Answers are simulated samples, not from a real model.' : 'Ready for a request.');
      return true;
    } catch (err) {
      const message = err instanceof Error ? err.message : 'The model did not load.';
      core.set({
        actionError: {
          label: 'Could not load model',
          message,
          retry: () => void loadVariant(id),
        },
      });
      pushToast('error', 'Could not load model', message);
      return false;
    } finally {
      if (opSeq === modelOpSeq) modelOpInFlight = false;
      setBusy(busyKey, false);
    }
  }

  async function unloadModel() {
    if (!deps.lifecycleAvailable()) return false;
    if (modelOpInFlight || core.getState().busy.unload) return false;
    const opSeq = ++modelOpSeq;
    modelOpInFlight = true;
    setBusy('unload', true);
    try {
      const previousInstance = core.getState().runtime?.defaultId;
      const library = libraryResponse(await api.post<ModelLibrary>('/api/models/unload'));
      const runtime = await api.get<RuntimeModels>('/api/runtime');
      core.set({ runtime, library });
      if (previousInstance ? runtime.instances.some(i => i.id === previousInstance) : library.loaded !== null) {
        throw new Error('The engine still reports this model instance as loaded.');
      }
      pushToast('info', 'Model unloaded', library.mode === 'simulated' ? 'Example load state cleared.' : 'Model memory released.');
      return true;
    } catch (err) {
      pushToast('error', 'Unload failed', errMsg(err));
      return false;
    } finally {
      if (opSeq === modelOpSeq) modelOpInFlight = false;
      setBusy('unload', false);
    }
  }

  async function removeVariant(id: string) {
    if (core.getState().library?.loaded === id && !deps.lifecycleAvailable()) return false;
    const local = !!core.getState().library?.variants.find(v => v.id === id)?.local;
    try {
      const library = libraryResponse(await api.del<ModelLibrary>(`/api/models/${id}`));
      core.set({ library });
      const remaining = library.variants.find(v => v.id === id);
      if (remaining && remaining.state !== 'available') throw new Error('The model files were not removed.');
      pushToast('success', local ? 'Local model removed' : 'Files removed', local ? 'The original GGUF files are kept.' : library.mode === 'simulated' ? 'Example install state cleared.' : 'Model files removed from disk.');
      return true;
    } catch (e) {
      pushToast('error', 'Remove failed', errMsg(e));
      return false;
    }
  }

  async function waitForInstalled(id: string) {
    const deadline = Date.now() + 60 * 60 * 1000;
    while (Date.now() < deadline) {
      const v = core.getState().library?.variants.find(x => x.id === id);
      if (v && (v.state === 'installed' || v.state === 'loaded')) return;
      if (!v || v.state === 'available' || v.state === 'error') throw new Error(v?.error ?? 'Download cancelled.');
      await new Promise(resolve => setTimeout(resolve, 500));
    }
    throw new Error('Download timed out. Try again from Models.');
  }

  async function saveEngine(patch: Partial<EngineConfig> | Record<string, unknown>, silent = false, requireIdle = false) {
    if (requireIdle) {
      const status = deps.lifecycleStatus();
      if (!status.allowed) throw new Error(status.reason);
    }
    const engine = await api.patch<EngineConfig>('/api/engine', patch);
    core.set({ engine, actionError: null });
    if (!silent) pushToast('success', 'Settings saved', 'Load settings take effect on the next load. Sampling defaults affect the next request.');
    return engine;
  }

  async function restartEngine() {
    if (core.getState().library?.mode === 'simulated') {
      pushToast('info', 'Restart unavailable with the example engine', 'Save settings for the next load.');
      return false;
    }
    if (!deps.lifecycleAvailable()) return false;
    if (modelOpInFlight || core.getState().busy.restart) return false;
    const opSeq = ++modelOpSeq;
    modelOpInFlight = true;
    core.set((s) => ({ busy: { ...s.busy, restart: true }, actionError: null }));
    try {
      const engine = await api.post<EngineConfig>('/api/engine/restart');
      core.set({ engine });
      if (!engine.engine.running) throw new Error(engine.engine.error ?? 'The engine is not running. Load a model before applying settings.');
      pushToast('success', 'Engine restarted', 'Warm-up takes a few seconds.');
      return true;
    } catch (err) {
      core.set({
        actionError: {
          label: 'Restart failed',
          message: err instanceof Error ? err.message : 'The engine did not come back up.',
          retry: () => void restartEngine(),
        },
      });
      pushToast('error', 'Restart failed', err instanceof Error ? err.message : undefined);
      return false;
    } finally {
      if (opSeq === modelOpSeq) modelOpInFlight = false;
      setBusy('restart', false);
    }
  }

  function dismissActionError() { core.set({ actionError: null }); }
  async function resetEngine() {
    core.set({ engine: await api.post<EngineConfig>('/api/engine/reset') });
    pushToast('info', 'Back to recommended', 'Every value returned to the safe default.');
  }
  async function validateEngine(draft?: unknown) {
    return api.post<{ ok: boolean; issues: { level: 'warn' | 'error'; message: string }[]; predicted?: EngineConfig['predicted'] }>('/api/engine/validate', draft ?? {});
  }
  async function exportEngine() {
    return api.get<Record<string, unknown>>('/api/engine/export');
  }

  async function setCloudflare(body: { action: 'start' | 'stop' | 'prepare'; mode?: 'quick' | 'domain'; hostname?: string; token?: string }) {
    applyServing(await api.post<ServingState>('/api/serving/tunnel', body));
  }
  async function setLocalSharing(enabled: boolean) {
    applyServing(await api.post<ServingState>('/api/serving/share', { enabled }));
  }
  async function setServingAccess(patch: { otherDevices?: boolean; apiKey?: string | null }) {
    applyServing(await api.patch<ServingState>('/api/serving', patch));
  }
  async function pauseServing(paused: boolean) {
    applyServing(await api.patch<ServingState>('/api/serving', { pauseServing: paused }));
  }
  async function cancelRequest(id: string) {
    applyServing(await api.post<ServingState>(`/api/serving/requests/${id}/cancel`));
  }

  async function completeSetupStep(step: number, choices?: SetupState['choices'], dismissed = false) {
    core.set({ setup: await api.post<SetupState>('/api/setup/step', { step, choices, dismissed, flowVersion: 2 }) });
  }
  async function completeSetup() {
    core.set({ setup: await api.post<SetupState>('/api/setup/complete') });
  }

  async function setSkills(skills: Skill[]) { core.set({ skills }); }
  async function loadSkills() { core.set({ skills: await api.get<Skill[]>('/api/skills') }); }

  async function loadWorkspaceFiles() {
    const reqSeq = ++workspaceFilesSeq;
    workspaceFilesAbort?.abort();
    const ac = new AbortController();
    workspaceFilesAbort = ac;
    const activeWs = core.getState().activeWorkspace;
    try {
      const data = await api.get<{ path: string; entries: WorkspaceFile[] }>(`/api/workspace${activeWs ? '?root=' + encodeURIComponent(activeWs) : ''}`, ac.signal);
      if (reqSeq !== workspaceFilesSeq || ac.signal.aborted) return;
      core.set({ files: data.entries, workspacePath: data.path });
    } catch {
      /* offline or superseded request */
    }
  }

  async function toggleSkill(id: string, enabled: boolean) {
    core.set({ skills: await api.patch<Skill[]>(`/api/skills/${encodeURIComponent(id)}`, { enabled }) });
  }
  async function editSkill(id: string, patch: Pick<Skill, 'name' | 'description' | 'body' | 'triggers' | 'enabled' | 'onlyIn'>) {
    core.set({ skills: await api.patch<Skill[]>(`/api/skills/${encodeURIComponent(id)}`, patch) });
  }
  async function deleteSkill(id: string) {
    core.set({ skills: await api.del<Skill[]>(`/api/skills/${encodeURIComponent(id)}`) });
  }
  async function scopeSkill(id: string, workspaceId: string | null) {
    core.set({ skills: await api.patch<Skill[]>(`/api/skills/${encodeURIComponent(id)}`, { onlyIn: workspaceId }) });
  }

  async function pickWorkspace(): Promise<string | null> {
    const res = await postWithFolderFallback<{ path?: string; cancelled?: boolean }>('/api/workspaces/pick') as { path?: string };
    return res.path ?? null;
  }
  async function addWorkspace(path: string) {
    try {
      const ws = await api.post<Workspace>('/api/workspaces', { path });
      core.set(s => ({ workspaces: [...s.workspaces, ws] }));
      pushToast('success', 'Workspace added', `Strata can now read files in ${ws.name}.`);
    } catch (err) {
      pushToast('error', "Couldn't add that folder", errMsg(err));
    }
  }
  async function renameWorkspace(id: string, name: string) {
    try {
      const ws = await api.patch<Workspace>(`/api/workspaces/${id}`, { name });
      core.set(s => ({ workspaces: s.workspaces.map(w => (w.id === id ? { ...w, name: ws.name } : w)) }));
    } catch (err) {
      pushToast('error', "Couldn't rename that workspace", errMsg(err));
    }
  }
  async function removeWorkspace(id: string) {
    try {
      await api.del(`/api/workspaces/${id}`);
      core.set(s => {
        const workspaces = s.workspaces.filter((w) => w.id !== id);
        return { workspaces, ...(s.activeWorkspace === id ? { activeWorkspace: workspaces[0]?.id ?? null } : {}) };
      });
    } catch (err) {
      pushToast('error', "Couldn't remove that workspace", errMsg(err));
    }
  }

  async function loadRuntimeModel(body: unknown) {
    const result = await api.post<{ state: RuntimeModels; instance: { id: string } }>('/api/runtime/load', body);
    core.set({ runtime: result.state });
    return result.instance.id;
  }
  async function runtimeModelAction(id: string, action: 'unload' | 'default') {
    core.set({ runtime: await api.post<RuntimeModels>(`/api/runtime/${id}/${action}`) });
  }
  async function changeModelDirectory(directory: string, unload: boolean) {
    setBusy('modelDirectory', true);
    try {
      const result = await api.post<{ library: ModelLibrary; imageModels: ImageModelLibrary; runtime: RuntimeModels; hardware: Hardware; setup: SetupState }>('/api/storage/models-directory', { directory, unload });
      core.set(result);
      return result;
    } finally {
      setBusy('modelDirectory', false);
    }
  }
  async function addLocalModel(path: string, name?: string) {
    const result = await api.post<{ library: ModelLibrary; variantId: string }>('/api/local-models', { path, name });
    core.set({ library: result.library });
    return result.variantId;
  }

  return {
    pushToast, holdToast, releaseToast, dismissToast,
    setConfigDraft, setNavOpen, setSettingsSection, openSetup, setPalette, setShortcuts,
    setTheme, toggleRail, setLanguage, setFontFamily, setFocus, toggleFocus,
    setShareTelemetry, setContentFontSize, setDensity, setMotion, setTransparency,
    setElectricity, setWhileBusy, setDoneSound, setApprovalNotify, setAutoUpdateCheck,
    markAutoUpdateChecked, setAutoChatTitle, setChatDefaults, setUiScale, setContrast, go,
    applyProviders, saveModelConnection, removeModelConnection,
    bootstrap, refreshHardware, selectImageModel, installImageModel, cancelImageModel, applyImageModel,
    installVariant, cancelInstall, loadVariant, unloadModel, removeVariant, waitForInstalled,
    saveEngine, restartEngine, dismissActionError, resetEngine, validateEngine, exportEngine,
    setCloudflare, setLocalSharing, setServingAccess, pauseServing, cancelRequest,
    completeSetupStep, completeSetup, setSkills, loadSkills, loadWorkspaceFiles,
    toggleSkill, editSkill, deleteSkill, scopeSkill,
    pickWorkspace, addWorkspace, renameWorkspace, removeWorkspace,
    loadRuntimeModel, runtimeModelAction, changeModelDirectory, addLocalModel,
  };
}

export function resolveDefaultThinking(state: AppState, sessionId: string): string {
  const pref = state.sessions.find(s => s.id === sessionId)?.preferences?.thinking;
  if (pref) return pref;
  const n = nativeState();
  const i: any = n?.instances.find((x: any) => x.id === n.defaultId) ?? n?.instances[0];
  return !state.remoteModel && !!i && (i.arch === 'inkling2_loop' || INKLING_MINI_RE.test(String(i.model ?? i.apiModelId ?? '')))
    ? 'Low'
    : 'Medium';
}

export function applyStartFrame(m: ChatMessage, frame: Record<string, unknown>): ChatMessage {
  const ctxMax = Number(frame.contextMax);
  return {
    ...m,
    demo: frame.demo === true,
    remoteModel: frame.remoteModel === true,
    requestId: typeof frame.requestId === 'string' ? frame.requestId : m.requestId,
    model: typeof frame.model === 'string' ? frame.model : m.model,
    contextMax: Number.isFinite(ctxMax) && ctxMax > 0 ? ctxMax : m.contextMax,
    skillsUsed: Array.isArray(frame.skills) ? frame.skills.map(String) : [],
  };
}

export function applyDoneMessageFrame(m: ChatMessage, frame: Record<string, unknown>, started: number): ChatMessage {
  const rawDur = Number(frame.durationMs);
  return {
    ...m,
    streaming: false,
    drafts: undefined,
    durationMs: Number.isFinite(rawDur) && rawDur >= 0 ? rawDur : Math.max(0, performance.now() - started),
    tokens: finNum(frame.tokensOut),
    ttftMs: finNum(frame.ttftMs),
    inputTokens: finNum(frame.tokensIn),
    contextUsed: finNum(frame.contextTokens),
    usageSource: frame.usageSource === 'reported' || frame.usageSource === 'demo' ? frame.usageSource : 'unavailable',
    tps: finNum(frame.tps) ?? m.tps,
    promptTps: finNum(frame.promptTps) ?? m.promptTps,
  };
}

export function applyDoneSessionFrame(sess: Session, frame: Record<string, unknown>): Session {
  const addIn = finNum(frame.tokensIn) ?? 0;
  const addOut = finNum(frame.tokensOut) ?? 0;
  return {
    ...sess,
    tokensIn: (Number.isFinite(sess.tokensIn) ? sess.tokensIn : 0) + addIn,
    tokensOut: (Number.isFinite(sess.tokensOut) ? sess.tokensOut : 0) + addOut,
    statsAvailable: finNum(frame.tokensIn) !== undefined
      && finNum(frame.tokensOut) !== undefined
      && sess.messages.every(m => m.role !== 'assistant' || m.streaming || typeof m.inputTokens === 'number'),
  };
}
