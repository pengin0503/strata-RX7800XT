/**
 * Persistent UI resume state (`strata.ui-resume.v1`) across desktop app restarts and seamless updates.
 *
 * Keeps track of the open route/window, active chat session, selected API model, open sidebar preview tab,
 * scroll offset, and unsent composer drafts (`sessionStorage` wipes when the Tauri process exits).
 * Upstream v0.2.45 Web UI R4: edits are also committed to the host's SQLite journal with a
 * monotonic version and the version this window saw, so a delayed write from another window
 * cannot overwrite a newer draft or revive a cleared one.
 */

import { readJournal, saveResumeRow } from './draft-journal';

export const UI_RESUME_KEY = 'strata.ui-resume.v1';
export const MAX_DRAFT_LENGTH = 65_536;
const DRAFT_PREFIX = 'strata.chat-draft.';
const MAX_DRAFTS = 24;
const MAX_DRAFT_CHARS = MAX_DRAFT_LENGTH;
const UPDATE_WINDOW_MS = 2 * 60 * 60 * 1000;
const SESSION_WINDOW_MS = 7 * 24 * 60 * 60 * 1000;

export interface UiResumeSnapshot {
  hash: string;
  activeSession: string | null;
  remoteModel: { connectionId: string; modelId: string } | null;
  previewOpen?: string | null;
  drafts: Record<string, string>;
  scrollTop?: number;
  fromUpdate?: boolean;
  savedAt: number;
  locationAt?: number;
  editedAt?: Record<string, number>;
}

function trimDrafts(drafts: Record<string, string>, times?: Record<string, number>): Record<string, string> {
  const keys = Object.keys(drafts);
  if (keys.length > MAX_DRAFTS) {
    if (times) keys.sort((a, b) => (times[a] ?? 0) - (times[b] ?? 0));
    for (const k of keys.slice(0, keys.length - MAX_DRAFTS)) delete drafts[k];
  }
  return drafts;
}

function writeResumeSafe(snapshot: UiResumeSnapshot): void {
  if (typeof localStorage === 'undefined') return;
  try {
    localStorage.setItem(UI_RESUME_KEY, JSON.stringify(snapshot));
  } catch {
    // QuotaExceededError: retry once without bulky drafts so route/session/fromUpdate still persist.
    if (Object.keys(snapshot.drafts).length > 0) {
      try {
        localStorage.setItem(UI_RESUME_KEY, JSON.stringify({ ...snapshot, drafts: {} }));
      } catch {
        /* private mode or disabled storage */
      }
    }
  }
}

export function readUiResume(maxAgeMs = SESSION_WINDOW_MS): UiResumeSnapshot | null {
  try {
    if (typeof localStorage === 'undefined') return null;
    const raw = localStorage.getItem(UI_RESUME_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<UiResumeSnapshot>;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed) || typeof parsed.savedAt !== 'number') return null;
    const age = Date.now() - parsed.savedAt;
    if (!Number.isFinite(age) || age < 0 || age > maxAgeMs) return null;
    const drafts = parsed.drafts && typeof parsed.drafts === 'object' && !Array.isArray(parsed.drafts)
      ? Object.fromEntries(Object.entries(parsed.drafts).filter((entry): entry is [string, string] => typeof entry[1] === 'string'))
      : {};
    const editedAt = parsed.editedAt && typeof parsed.editedAt === 'object' && !Array.isArray(parsed.editedAt)
      ? parsed.editedAt
      : {};
    for (const key of Object.keys(drafts)) {
      const edited = editedAt[key] ??= parsed.savedAt;
      if (Date.now() - edited > SESSION_WINDOW_MS) delete drafts[key];
    }
    return {
      hash: typeof parsed.hash === 'string' ? parsed.hash : '',
      activeSession: typeof parsed.activeSession === 'string' && parsed.activeSession ? parsed.activeSession : null,
      remoteModel: parsed.remoteModel && typeof parsed.remoteModel === 'object' && !Array.isArray(parsed.remoteModel)
        && typeof parsed.remoteModel.connectionId === 'string' && typeof parsed.remoteModel.modelId === 'string'
        ? { connectionId: parsed.remoteModel.connectionId, modelId: parsed.remoteModel.modelId }
        : null,
      previewOpen: typeof parsed.previewOpen === 'string' ? parsed.previewOpen : null,
      drafts,
      ...(typeof parsed.scrollTop === 'number' && Number.isFinite(parsed.scrollTop) && parsed.scrollTop >= 0 ? { scrollTop: parsed.scrollTop } : {}),
      fromUpdate: parsed.fromUpdate === true,
      savedAt: parsed.savedAt,
      locationAt: parsed.locationAt,
      editedAt,
    };
  } catch {
    return null;
  }
}

function collectDrafts(existing: Record<string, string> = {}, times?: Record<string, number>): Record<string, string> {
  const out: Record<string, string> = { ...existing };
  try {
    if (typeof sessionStorage === 'undefined') return trimDrafts(out, times);
    for (let i = 0; i < sessionStorage.length; i++) {
      const k = sessionStorage.key(i);
      if (!k || !k.startsWith(DRAFT_PREFIX)) continue;
      const v = sessionStorage.getItem(k);
      if (v && v.length <= MAX_DRAFT_CHARS) out[k] = v;
      else delete out[k];
    }
  } catch {
    /* ignore storage errors */
  }
  return trimDrafts(out, times);
}

export function saveUiResumeSnapshot(options: {
  hash?: string;
  activeSession?: string | null;
  remoteModel?: { connectionId: string; modelId: string } | null;
  previewOpen?: string | null;
  scrollTop?: number;
  fromUpdate?: boolean;
} = {}): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const prev = readUiResume();
    const keepUpdateFlag = options.fromUpdate === true
      || (options.fromUpdate === undefined && prev?.fromUpdate === true && Date.now() - prev.savedAt < 60_000);
    const currentHash = options.hash ?? (typeof window !== 'undefined' ? window.location.hash : prev?.hash ?? '');
    const activeSession = options.activeSession !== undefined ? options.activeSession : (prev?.activeSession ?? null);
    const effectiveHash = (!currentHash || currentHash === '#' || currentHash === '#/' || currentHash === '#/chat') && activeSession
      ? `#/chat/${activeSession}`
      : currentHash;
    const nextScrollTop = typeof options.scrollTop === 'number' && Number.isFinite(options.scrollTop) && options.scrollTop >= 0
      ? options.scrollTop
      : (options.scrollTop === undefined ? prev?.scrollTop : undefined);
    const moved = prev?.hash !== effectiveHash || prev?.activeSession !== activeSession;
    const now = Date.now();
    const next: UiResumeSnapshot = {
      hash: effectiveHash,
      activeSession,
      remoteModel: options.remoteModel !== undefined ? options.remoteModel : (prev?.remoteModel ?? null),
      previewOpen: options.previewOpen !== undefined ? options.previewOpen : (prev?.previewOpen ?? null),
      drafts: collectDrafts(prev?.drafts, prev?.editedAt),
      ...(nextScrollTop !== undefined ? { scrollTop: nextScrollTop } : {}),
      fromUpdate: keepUpdateFlag,
      savedAt: now,
      locationAt: moved ? now : prev?.locationAt,
      editedAt: prev?.editedAt,
    };
    if (moved) saveResumeRow('location', /^#\/chat(?:[/?]|$)/.test(effectiveHash) ? activeSession ?? '' : '', now);
    writeResumeSafe(next);
  } catch {
    /* quota or disabled storage */
  }
}

/**
 * Sync one composer draft edit to the shared journal. Returns false when the
 * value is too large to persist (the local draft still works in this window).
 * A clear with an older `previousValue` cannot clear a draft edited in another
 * window since this window restored it.
 */
export function syncDraftToResume(draftKey: string, value: string, previousValue?: string | null): boolean {
  if (!draftKey || typeof draftKey !== 'string') return false;
  const marker = 'strata.overflow.' + draftKey;
  const overflow = value.length > MAX_DRAFT_CHARS;
  try {
    if (typeof localStorage === 'undefined') return false;
    const prev = readUiResume();
    const drafts = { ...(prev?.drafts ?? {}) };
    const keep = value && !overflow;
    if (prev && previousValue !== undefined && (drafts[draftKey] || prev.editedAt?.[draftKey])
        && (drafts[draftKey] || '') !== (previousValue || '')) {
      if (drafts[draftKey] || !previousValue || previousValue.length <= MAX_DRAFT_CHARS ||
          (typeof sessionStorage !== 'undefined' && sessionStorage.getItem(marker) !== String(prev.editedAt?.[draftKey]))) return false;
      if (overflow) return false;
    }
    const editedAt = { ...(prev?.editedAt ?? {}) };
    delete editedAt[draftKey];
    editedAt[draftKey] = Math.max(Date.now(), (prev?.editedAt?.[draftKey] ?? 0) + 1);
    const keys = Object.keys(editedAt);
    if (keys.length > 48) delete editedAt[keys[0]];
    saveResumeRow(draftKey, keep ? value : '', editedAt[draftKey], prev?.editedAt?.[draftKey]);
    if (keep) drafts[draftKey] = value;
    else delete drafts[draftKey];
    trimDrafts(drafts, editedAt);
    const next: UiResumeSnapshot = {
      hash: prev?.hash ?? (typeof window !== 'undefined' ? window.location.hash : ''),
      activeSession: prev?.activeSession ?? null,
      remoteModel: prev?.remoteModel ?? null,
      previewOpen: prev?.previewOpen ?? null,
      drafts,
      ...(prev?.scrollTop !== undefined ? { scrollTop: prev.scrollTop } : {}),
      fromUpdate: prev?.fromUpdate === true,
      savedAt: Date.now(),
      locationAt: prev?.locationAt,
      editedAt,
    };
    writeResumeSafe(next);
    if (typeof sessionStorage !== 'undefined') {
      if (overflow) sessionStorage.setItem(marker, String(editedAt[draftKey]));
      else if (previousValue && previousValue.length > MAX_DRAFT_CHARS) sessionStorage.removeItem(marker);
    }
    return !overflow;
  } catch {
    return false;
  }
}

let bootHydrated = false;
let bootedSnapshot: UiResumeSnapshot | null = null;

/**
 * Restore unsent drafts into `sessionStorage` and, when starting at a bare URL (`http://127.0.0.1:<port>/` with no hash),
 * put back the saved route/chat hash before the router mounts.
 */
export function hydrateInitialUiResume(onUpdateResume?: () => void): UiResumeSnapshot | null {
  if (bootHydrated) return bootedSnapshot;
  bootHydrated = true;
  const snap = readUiResume();
  bootedSnapshot = snap;
  if (!snap) return null;
  try {
    if (typeof sessionStorage !== 'undefined') {
      for (const [k, v] of Object.entries(snap.drafts)) {
        if (!k.startsWith(DRAFT_PREFIX) || !v) continue;
        try {
          if (!sessionStorage.getItem(k)) sessionStorage.setItem(k, v);
        } catch {
          /* skip individual entry if sessionStorage quota is tight */
        }
      }
    }
  } catch {
    /* ignore */
  }
  const isRecentUpdate = snap.fromUpdate === true && Date.now() - snap.savedAt <= UPDATE_WINDOW_MS;
  try {
    if (typeof window !== 'undefined') {
      const bare = !window.location.hash || window.location.hash === '#' || window.location.hash === '#/';
      if (bare && snap.hash && snap.hash.startsWith('#/')) {
        const hash = /^#\/setup(?:[/?]|$)/.test(snap.hash)
          ? snap.activeSession ? '#/chat/' + encodeURIComponent(snap.activeSession) : '#/chat'
          : snap.hash;
        window.history.replaceState(null, '', snap.hash.startsWith('#/setup') ? hash : snap.hash);
      }
    }
  } catch {
    /* ignore */
  }
  if (isRecentUpdate) {
    writeResumeSafe({ ...snap, fromUpdate: false });
    onUpdateResume?.();
  }
  return snap;
}

/** Read acknowledged edits from the host before routing and before the first composer mount. */
export async function prepareUiResume(): Promise<void> {
  try {
    const rows = await readJournal();
    if (!rows.length) return;
    const snap: UiResumeSnapshot = readUiResume() ?? {
      hash: '', activeSession: null, remoteModel: null, drafts: {}, savedAt: 0,
    };
    for (const { key, value, edited } of rows) {
      if (!Number.isSafeInteger(edited) || Date.now() - edited > SESSION_WINDOW_MS) continue;
      if (key === 'location') {
        if (edited > (snap.locationAt ?? snap.savedAt)) {
          snap.hash = value ? '#/chat/' + value : '#/chat';
          snap.activeSession = value || null;
          snap.locationAt = edited;
        }
      } else if (key.startsWith(DRAFT_PREFIX) && edited > (snap.editedAt?.[key] ?? 0)) {
        if (value) snap.drafts[key] = value;
        else delete snap.drafts[key];
        (snap.editedAt ??= {})[key] = edited;
        try {
          if (typeof sessionStorage !== 'undefined' && !sessionStorage.getItem(key)) {
            if (value) sessionStorage.setItem(key, value);
            else sessionStorage.removeItem(key);
          }
        } catch { /* ignore */ }
      }
    }
    trimDrafts(snap.drafts, snap.editedAt);
    snap.savedAt = Math.min(Date.now(), Math.max(snap.savedAt, ...rows.map(row => row.edited)));
    writeResumeSafe(snap);
  } catch { /* disabled browser storage or unavailable host */ }
}

/** Test hook: allow repeated hydration scenarios in one process. */
export function resetUiResumeForTests() {
  bootHydrated = false;
  bootedSnapshot = null;
}
