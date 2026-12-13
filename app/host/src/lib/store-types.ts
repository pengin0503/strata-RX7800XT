import type { WhileBusy } from './while-busy';
import type { ReplyWidth } from './reply-width';
import type { Quote } from './quotes';
import type { AgentAsk } from './agent-ask';
import type { StorageLike } from './session-persist';
import { tr, type Language } from './i18n';
import type {
  Workspace,
  EngineConfig,
  Hardware,
  ModelLibrary,
  RuntimeModels,
  ImageModelLibrary,
  ModelProviders,
  RemoteModelSelection,
  MonitorState,
  ServingState,
  Session,
  ChatMode,
  SetupState,
  Skill,
  WorkspaceFile,
} from './types';

export interface Toast {
  id: string;
  tone: 'info' | 'success' | 'warn' | 'error';
  title: string;
  body?: string;
  leaving?: boolean;
  /** A button under the text. A toast with one stays until it is dismissed. */
  action?: { label: string; run: () => void };
}

/** What a new conversation starts with, before the person changes it in that chat's own composer.
 *  These are the values a chat with no preference falls back to today, so leaving them untouched
 *  keeps a new chat exactly as it was. */
export interface ChatDefaults {
  mode: ChatMode;
  /** The reasoning effort name the composer shows ('Off' … 'Max'). */
  thinking: string;
  /** The most tokens one reply may spend thinking; 0 = no limit. */
  thinkingBudget: number;
}

export interface AppState {
  language: Language;
  fontFamily: string;
  configDraft: string | null;
  navOpen: boolean;
  ready: boolean;
  connection: 'connecting' | 'live' | 'offline';
  theme: 'dark' | 'light' | 'system';
  contrast: 'standard' | 'increased';
  rail: boolean;
  /** Distraction-free reading: chrome recedes, the transcript narrows. */
  focus: boolean;
  /** Conversation prose size in px, 10–22. Does not touch the UI chrome. */
  contentFontSize: number;
  density: 'comfortable' | 'compact';
  /** How wide the text of an answer may run (#5066). */
  replyWidth: ReplyWidth;
  motion: 'system' | 'full' | 'reduced';
  /** Translucent materials, or flat surfaces for anyone who prefers them. */
  transparency: 'translucent' | 'opaque';
  /** Chrome scale, independent of the conversation's reading size. */
  uiScale: number;
  /** Price of one kWh for the Monitor's cost line (0 = not set) and the currency the person picked instead of the detected one ('' = automatic) (#3628). */
  electricityPrice: number;
  electricityCurrency: string;
  /** Opt-in: a short sound when a task finishes (#3586). */
  doneSound: boolean;
  /** Opt-in: a desktop notification when Manual mode waits for an approval (#3477). */
  approvalNotify: boolean;
  /** #5993: a message that quotes two or more passages numbers them and names who wrote each (off by default). */
  numberQuotes: boolean;
  /** #7184: tool calls that failed are not drawn in the conversation (Settings > General > Hide failed steps). Starts at features.ts HIDE_FAILED_TOOLS_BY_DEFAULT. */
  hideFailedTools: boolean;
  /** Opt-in: quietly check once per day on startup for a newer Strata release. */
  autoUpdateCheck: boolean;
  lastAutoUpdateCheckAt: number;
  /** Opt-in: replace the provisional first-message chat title with a short LLM-generated title. */
  autoChatTitle: boolean;
  /** What Enter does while an answer is being written: wait, send after, or interrupt (#4783). */
  whileBusy: WhileBusy;
  /** What a new conversation starts with (Settings → General): mode, reasoning effort, thinking limit. */
  chatDefaults: ChatDefaults;
  /** Governs anonymous usage reporting. Nothing is sent in this build; the
   *  choice is recorded so a version that does offer it starts from it. */
  shareTelemetry: boolean;
  paletteOpen: boolean;
  shortcutsOpen: boolean;
  settingsSection: 'Appearance' | 'Models' | 'Context and memory' | 'Tools' | 'Storage' | 'Engine' | 'About';
  hardware: Hardware | null;
  library: ModelLibrary | null;
  imageModels: ImageModelLibrary | null;
  runtime: RuntimeModels | null;
  providers: ModelProviders | null;
  remoteModel: RemoteModelSelection | null;
  engine: EngineConfig | null;
  serving: ServingState | null;
  monitor: MonitorState | null;
  setup: SetupState | null;
  skills: Skill[];
  files: WorkspaceFile[];
  workspacePath: string;
  workspaces: Workspace[];
  /** Id of the workspace the file tree is scoped to. */
  activeWorkspace: string | null;
  /** First run, and "run setup again", both present the wizard as a modal. */
  setupOpen: boolean;
  sessions: Session[];
  activeSession: string | null;
  streaming: boolean;
  /** Messages the person sent while an answer was being written, waiting to go when it ends (Send after, Interrupt), by chat (#4783). */
  parked: Record<string, string[]>;
  /** The passages quoted into the message being written, by chat, in the order they were quoted (#4785). */
  quotes: Record<string, Quote[]>;
  /** The questions the agent asked the person and is waiting for, by chat (#4244). */
  agentAsks: Record<string, AgentAsk[]>;
  /** Chats with a turn in flight. `streaming` is about the open chat; this is about all of them. */
  liveChats: number;
  toasts: Toast[];
  /** Files the model has been granted read access to, and when. */
  touchedPaths: Record<string, string>;
  /** The last action that failed, kept until it is retried or dismissed.
   *  A toast disappears after five seconds; a failure the reader has not dealt
   *  with should not. */
  actionError: { message: string; label: string; retry: () => void } | null;
  busy: Record<string, boolean>;
  /** Set while the host cannot write some chats (disk full, no permission); null when every chat is saved (#5192).
   *  The chats stay whole in memory and are tried again at every save; `unsavedSessionsJson()` gives them as text.
   *  A host that does not answer is not this: those saves are simply retried. */
  sessionSave: { failedIds: string[]; reason: 'disk-full' | 'permission' | 'other' } | null;
  /** The chat files the host has a name for but cannot read (a hand-edited file, a truncated one, a format from a later release) (#5421).
   *  They are not chats: nothing is in memory for them. The sidebar lists them so the person can delete one. */
  damagedChats: string[];
  /** Chats saved by a newer Strata: listed with a note to update Strata, never offered for deletion (#5421 review). */
  newerChats: string[];
}

export interface Prefs {
  /** Which default sizes this save was made with (see SIZE_DEFAULTS_VERSION). */
  sizeDefaults?: number;
  language: Language;
  fontFamily: string;
  theme: 'dark' | 'light' | 'system';
  contrast: 'standard' | 'increased';
  rail: boolean;
  focus: boolean;
  contentFontSize: number;
  density: 'comfortable' | 'compact';
  /** How wide the text of an answer may run (#5066). */
  replyWidth: ReplyWidth;
  motion: 'system' | 'full' | 'reduced';
  transparency: 'translucent' | 'opaque';
  uiScale: number;
  electricityPrice: number;
  electricityCurrency: string;
  doneSound: boolean;
  approvalNotify: boolean;
  numberQuotes: boolean;
  /** #7184: only stored once the person has chosen; until then the default (features.ts) applies, so changing that default reaches everyone who never touched it. */
  hideFailedTools?: boolean;
  autoUpdateCheck?: boolean;
  lastAutoUpdateCheckAt?: number;
  autoChatTitle?: boolean;
  /** What Enter does while an answer is being written: wait, send after, or interrupt (#4783). */
  whileBusy: WhileBusy;
  /** What a new conversation starts with: its mode, reasoning effort and thinking limit. */
  chatDefaults: ChatDefaults;
  /** Governs anonymous usage reporting. Nothing is sent in this build; the
   *  choice is recorded so a version that does offer it starts from it. */
  shareTelemetry: boolean;
}

export interface LiveTurn {
  abort: AbortController;
  agent: boolean;
  /** Flushes any pending rAF-coalesced tokens synchronously before abort/pagehide. */
  flush?: () => void;
}

export interface StoreCore {
  getState: () => AppState;
  set: (patch: Partial<AppState> | ((s: AppState) => Partial<AppState>)) => void;
  liveTurns: Map<string, LiveTurn>;
  markTurn: (sessionId: string, turn: LiveTurn | null, expected?: LiveTurn) => void;
  savePrefs: () => void;
  applyPrefs: () => void;
  fixSession: (raw: Session) => Session;
}

export const PREFS_KEY = 'strata.prefs.v2';
/** What the model has been allowed to read, kept across restarts. */
export const TOUCHED_KEY = 'strata.touched.v1';
/** Kept one release so downgrading does not lose the theme and sidebar state. */
export const PREFS_KEY_V1 = 'strata.prefs.v1';

export const CONTENT_FS_MIN = 10;
export const CONTENT_FS_MAX = 22;
export const CONTENT_FONT_RANGE = { min: CONTENT_FS_MIN, max: CONTENT_FS_MAX };

export const CHAT_MODE_CHOICES: ChatMode[] = ['chat', 'manual', 'plan', 'bypass'];
export const CHAT_EFFORT_CHOICES = ['Off', 'Low', 'Medium', 'High', 'Max'];
/** The thinking-budget slider's detent steps (0 = no limit). Includes 768: 512 runs out and 1024 overshoots for the models pen tunes (Qwen4-35B-A3B / Qwen3.8-Flash-Next). Kept under the old name too, so existing imports keep working. */
export const CHAT_BUDGET_STEPS: number[] = [0, 256, 512, 768, 1024, 2048, 4096, 8192, 16384, 32768];
export const CHAT_BUDGET_CHOICES: number[] = CHAT_BUDGET_STEPS;
/** The most a chat's thinking budget may be set to from the composer/defaults sliders. */
export const CHAT_BUDGET_MAX = 32768;

/** A stored budget is kept as written when it is any integer in range (768 survives a reload); out of range clamps to the nearest bound instead of silently resetting to "no limit". */
export function validThinkingBudget(value: unknown): number {
  const n = Number(value);
  if (!Number.isFinite(n)) return 0;
  return Math.min(CHAT_BUDGET_MAX, Math.max(0, Math.round(n)));
}
/** How a budget reads wherever it is shown: 0 is "No limit", whole thousands read as K (2048 → "2K"), anything else is the number itself (768 stays "768"). */
export function formatThinkingBudget(value: number): string {
  if (!value) return tr('No limit');
  return value >= 1024 && value % 1024 === 0 ? `${value / 1024}K` : String(value);
}
export const CHAT_DEFAULTS: ChatDefaults = { mode: 'manual', thinking: 'Medium', thinkingBudget: 0 };

export const ARCHIVED_CHAT_RETENTION_MS = 7 * 24 * 60 * 60 * 1000;

/** Keep only what the composer can actually offer: a hand-edited or older stored value must not leave a chat showing a choice that does nothing. */
export function validChatDefaults(value: unknown): ChatDefaults {
  const raw = (value && typeof value === 'object' && !Array.isArray(value) ? value : {}) as Partial<ChatDefaults>;
  const thinking = typeof raw.thinking === 'string' && CHAT_EFFORT_CHOICES.includes(raw.thinking) ? raw.thinking : CHAT_DEFAULTS.thinking;
  return {
    mode: CHAT_MODE_CHOICES.includes(raw.mode as ChatMode) ? raw.mode as ChatMode : CHAT_DEFAULTS.mode,
    thinking,
    thinkingBudget: validThinkingBudget(raw.thinkingBudget),
  };
}

export function uid(prefix = 'id'): string {
  return `${prefix}_${Math.random().toString(36).slice(2, 10)}${Date.now().toString(36).slice(-4)}`;
}

/* ------------------------------------------- safe WebKitGTK storage wrappers */

export function safeLocalStorageGet(key: string): string | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function safeLocalStorageSet(key: string, value: string): boolean {
  try {
    if (typeof localStorage === 'undefined') return false;
    localStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

export function safeLocalStorageRemove(key: string): void {
  try {
    if (typeof localStorage !== 'undefined') localStorage.removeItem(key);
  } catch {
    /* SecurityError / restricted WebKitGTK WebView */
  }
}

export function safeSessionStorageGet(key: string): string | null {
  try {
    return typeof sessionStorage === 'undefined' ? null : sessionStorage.getItem(key);
  } catch {
    return null;
  }
}

export function safeSessionStorageSet(key: string, value: string): boolean {
  try {
    if (typeof sessionStorage === 'undefined') return false;
    sessionStorage.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

export function safeSessionStorageRemove(key: string): void {
  try {
    if (typeof sessionStorage !== 'undefined') sessionStorage.removeItem(key);
  } catch {
    /* SecurityError / restricted WebKitGTK WebView */
  }
}

/**
 * localStorage wrapper safe against SecurityError, QuotaExceededError, and
 * non-browser environments (e.g. restricted WebKitGTK WebView or Node tests).
 */
export const browserStorage: StorageLike = {
  getItem: key => safeLocalStorageGet(key),
  setItem: (key, value) => { safeLocalStorageSet(key, value); },
  removeItem: key => { safeLocalStorageRemove(key); },
  key: index => {
    try {
      return typeof localStorage === 'undefined' ? null : localStorage.key(index);
    } catch {
      return null;
    }
  },
  get length() {
    try {
      return typeof localStorage === 'undefined' ? 0 : localStorage.length;
    } catch {
      return 0;
    }
  },
};

/* ----------------------------------------------------- pure session helpers */

export function splitExpiredArchivedSessions(
  sessions: Session[],
  now = Date.now(),
  liveIds: ReadonlySet<string> = new Set(),
): { kept: Session[]; expired: Session[] } {
  const kept: Session[] = [];
  const expired: Session[] = [];
  const safeNow = Number.isFinite(now) ? now : Date.now();
  for (const s of sessions ?? []) {
    if (!s) continue;
    if (!s.archived || liveIds.has(s.id)) {
      kept.push(s);
      continue;
    }
    // Only a chat that records WHEN it was archived can expire. A chat archived before archivedAt existed (0.2.23 and older) has no date: it
    // is never judged by its last update or its creation (that would delete every old archived chat at the first start); it is stamped first.
    const at = s.archivedAt ? Date.parse(s.archivedAt) : NaN;
    if (Number.isFinite(at) && safeNow - at >= ARCHIVED_CHAT_RETENTION_MS) {
      expired.push(s);
    } else {
      kept.push(s);
    }
  }
  return { kept, expired };
}

/**
 * The archived chats that carry no archivedAt (archived by 0.2.23 or older) get archivedAt = now, so their seven days start now and a chat
 * archived long ago is never deleted at the first start of the version that expires them. Returns the same list when none needs it.
 */
export function stampLegacyArchivedSessions(sessions: Session[], nowIso: string): { sessions: Session[]; stamped: number } {
  if (!Array.isArray(sessions)) return { sessions: [], stamped: 0 };
  let stamped = 0;
  const next = sessions.map((s) => {
    if (!s || !s.archived || s.archivedAt) return s;
    stamped++;
    return { ...s, archivedAt: nowIso };
  });
  return { sessions: stamped ? next : sessions, stamped };
}

/**
 * Whether a conversation has moved on since it was last looked at.
 *
 * The active conversation is never unread: you are looking at it, or its reply
 * is arriving in front of you.
 */
export function isUnread(s: Session, activeSession: string | null): boolean {
  if (!s || s.id === activeSession) return false;
  if (!s.lastReadAt) return Array.isArray(s.messages) && s.messages.length > 0;
  if (typeof s.updatedAt !== 'string' || typeof s.lastReadAt !== 'string') return false;
  return s.updatedAt > s.lastReadAt;
}

/** The Time-skip job's error in a sentence a person can use. */
export function plainTimeSkipError(raw: string | null | undefined): string {
  const text = String(raw ?? '').trim();
  if (!text) return tr('Something went wrong.');
  const afterExit = /\(exit \d+\):\s*([\s\S]*)$/.exec(text);
  const body = (afterExit?.[1] ?? text).replace(/^\w*Error:\s*/, '').trim();
  if (/destination changed|refusing to overwrite/i.test(body)) return tr('Your files changed after this trial started, so nothing was overwritten. Run Time-skip again.');
  if (/too big/i.test(body)) return tr('This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.');
  if (/folder of your own/i.test(body)) return tr('Time-skip works on a folder of your own. Choose a workspace folder for this chat, then try again.');
  if (/Load a model|model first/i.test(body)) return tr('Load a model first, then try Time-skip again.');
  if (/needs the Strata app|could not be reached/i.test(body)) return tr('The assistant could not be reached. Try again.');
  return body.length > 300 ? body.slice(0, 299) + '…' : body;
}

export function createInitialAppState(
  prefs: Prefs,
  sessions: Session[],
  hideFailedTools: boolean,
): AppState {
  return {
    language: prefs.language,
    fontFamily: prefs.fontFamily,
    configDraft: safeSessionStorageGet('strata.config-draft.v1'),
    navOpen: false,
    ready: false,
    connection: 'connecting',
    shareTelemetry: prefs.shareTelemetry,
    theme: prefs.theme,
    contrast: prefs.contrast,
    rail: prefs.rail,
    focus: prefs.focus,
    contentFontSize: prefs.contentFontSize,
    density: prefs.density,
    replyWidth: prefs.replyWidth,
    motion: prefs.motion,
    transparency: prefs.transparency,
    uiScale: prefs.uiScale,
    electricityPrice: prefs.electricityPrice,
    electricityCurrency: prefs.electricityCurrency,
    doneSound: prefs.doneSound,
    approvalNotify: prefs.approvalNotify,
    numberQuotes: prefs.numberQuotes,
    hideFailedTools,
    autoUpdateCheck: prefs.autoUpdateCheck === true,
    lastAutoUpdateCheckAt: typeof prefs.lastAutoUpdateCheckAt === 'number' && Number.isFinite(prefs.lastAutoUpdateCheckAt) ? prefs.lastAutoUpdateCheckAt : 0,
    autoChatTitle: prefs.autoChatTitle === true,
    whileBusy: prefs.whileBusy,
    parked: {},
    quotes: {},
    agentAsks: {},
    chatDefaults: prefs.chatDefaults,
    paletteOpen: false,
    shortcutsOpen: false,
    settingsSection: 'Appearance',
    hardware: null,
    library: null,
    imageModels: null,
    runtime: null,
    providers: null,
    remoteModel: null,
    engine: null,
    serving: null,
    monitor: null,
    setup: null,
    skills: [],
    files: [],
    workspacePath: '',
    workspaces: [],
    activeWorkspace: null,
    setupOpen: false,
    sessions: Array.isArray(sessions) ? sessions : [],
    sessionSave: null,
    damagedChats: [],
    newerChats: [],
    activeSession: null,
    streaming: false,
    liveChats: 0,
    toasts: [],
    touchedPaths: (() => {
      try {
        const parsed = JSON.parse(safeLocalStorageGet(TOUCHED_KEY) ?? '{}');
        return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
          ? parsed as Record<string, string>
          : {};
      } catch {
        return {};
      }
    })(),
    actionError: null,
    busy: {},
  };
}
