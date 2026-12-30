/**
 * Live prompt-processing (prefill) progress for the chat status line
 * (upstream v0.2.45 prefill progress display).
 *
 * Reads the active native Serve instance's `/metrics` live snapshot
 * (`prompt_read`, `prompt_total`, `prefill_tok_s_mean`, `reused`, `slots`, `waiting`),
 * keeps a short per-turn memory so a metric sample gap never blanks the turn, and
 * distinguishes reading / queued / busy without claiming a live reading when the
 * numbers belong to another conversation.
 */

export interface LivePrefillInfo {
  kind: 'reading' | 'queued' | 'busy';
  done: number | null;
  total: number | null;
  pct: number | null;
  tokPerSec: number | null;
  reused: number | null;
  elapsedS: number | null;
  waitingCount: number;
  promptTokens: number | null;
  generatedTokens: number | null;
  contextUsed: number | null;
  liveContext: boolean;
  sampledAt?: number;
}

export interface PrefillInstanceLike {
  id?: string;
  status?: string;
  phase?: string;
  metrics?: Record<string, any> | null;
}

export interface PrefillNativeLike {
  defaultId?: string | null;
  instances?: PrefillInstanceLike[];
}

export interface PrefillMessageLike {
  id?: string;
  role?: string;
  at?: string;
  content?: string;
  streaming?: boolean;
  remoteModel?: boolean;
  tokens?: number;
  reasoning?: string;
  tools?: { state?: string }[];
  agentTurn?: boolean;
  contextUsed?: number;
}

export interface PrefillSessionLike {
  id: string;
  messages?: PrefillMessageLike[];
}

const finiteNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);
const posNum = (v: unknown): number | null => (finiteNum(v) && v > 0 ? v : null);
const nonNegNum = (v: unknown): number | null => (finiteNum(v) && v >= 0 ? v : null);
const num = (v: unknown): number | null => {
  if (finiteNum(v)) return v;
  if (typeof v === 'string' && v.trim() && Number.isFinite(Number(v))) return Number(v);
  return null;
};

interface LiveSlot {
  state?: string;
  prompt_tokens?: number;
  prompt_read?: number;
  generated?: number;
}

interface TurnPrefillMemory {
  tokPerSec: number | null;
  promptTokens: number | null;
  reused: number | null;
  updatedAt: number;
}

const turnPrefillMemory = new Map<string, TurnPrefillMemory>();

function rememberTurnPrefill(key: string, tokPerSec: number | null, promptTokens: number | null, reused: number | null, now: number): TurnPrefillMemory {
  const prev = turnPrefillMemory.get(key);
  const next: TurnPrefillMemory = {
    tokPerSec: tokPerSec ?? prev?.tokPerSec ?? null,
    promptTokens: promptTokens ?? prev?.promptTokens ?? null,
    reused: reused ?? prev?.reused ?? null,
    updatedAt: now,
  };
  turnPrefillMemory.set(key, next);
  if (turnPrefillMemory.size > 32) {
    const oldest = turnPrefillMemory.keys().next().value;
    if (oldest) turnPrefillMemory.delete(oldest);
  }
  return next;
}

/** Clears cached per-turn prefill readings (all turns when omitted, or one specific turn key). */
export function clearTurnPrefillMemory(turnKey?: string) {
  if (turnKey) turnPrefillMemory.delete(turnKey);
  else turnPrefillMemory.clear();
}

/** Engine `metrics.time` can be epoch seconds or milliseconds. */
function engineTime(value: unknown): number | undefined {
  const n = num(value);
  if (n === null || n <= 0) return undefined;
  return n < 1e11 ? n * 1000 : n;
}

function lastChatReply(session: PrefillSessionLike | null): PrefillMessageLike | null {
  const list = session?.messages;
  if (!Array.isArray(list) || !list.length) return null;
  for (let i = list.length - 1; i >= 0; i--) {
    const m = list[i];
    if (m && m.role === 'assistant') return m;
  }
  return null;
}

export function chatInstance(native: PrefillNativeLike | undefined | null): PrefillInstanceLike | undefined {
  if (!native || !Array.isArray(native.instances)) return undefined;
  return native.instances.find(i => i.id === (native as { defaultId?: string | null }).defaultId && i.status === 'ready')
    ?? native.instances.find(i => i.status === 'ready');
}

export function extractInstancePrefill(instance: PrefillInstanceLike | undefined | null): Omit<LivePrefillInfo, 'kind' | 'liveContext'> & {
  state: 'reading' | 'queued' | 'busy' | 'idle';
  runningCount: number;
  outsideSlots: number;
} | null {
  if (!instance || instance.status !== 'ready') return null;
  const live = instance.metrics?.live;
  if (!live || typeof live !== 'object') return null;

  const sampledAt = engineTime(instance.metrics?.time);
  const slots = Array.isArray(live.slots) ? (live.slots as LiveSlot[]) : [];
  const readingSlot = slots.find(s => s && s.state === 'reading');
  const decodingSlot = slots.find(s => s && (s.state === 'decoding' || s.state === 'generating' || s.state === 'thinking'));

  const waiting = (nonNegNum(live.waiting) ?? 0) + (nonNegNum(live.queued) ?? 0);
  const outsideSlots = nonNegNum(live.outside_slots) ?? 0;
  const runningCount = nonNegNum(live.running) ?? (live.state === 'reading' || live.state === 'generating' || live.state === 'thinking' ? 1 : 0);
  const rawState = String(live.state ?? instance.phase ?? 'idle');

  const isReading = rawState === 'reading' || !!readingSlot;
  const isGenerating = rawState === 'generating' || rawState === 'thinking' || !!decodingSlot;
  const isQueued = rawState === 'queued' || (!isReading && !isGenerating && waiting > 0);

  if (!isReading && !isGenerating && !isQueued && runningCount <= 0) return null;

  const total = posNum(live.prompt_total) ?? posNum(readingSlot?.prompt_tokens) ?? (isReading ? posNum(live.prompt_tokens) : null);
  const done = nonNegNum(live.prompt_read) ?? nonNegNum(readingSlot?.prompt_read) ?? (isReading && total !== null ? 0 : null);
  const pct = done !== null && total !== null && total > 0 ? Math.max(0, Math.min(100, Math.round((done / total) * 100))) : null;
  const reused = nonNegNum(live.reused);
  const elapsedS = posNum(live.elapsed_s);

  const promptTokens =
    posNum(live.prompt_tokens) ??
    posNum(decodingSlot?.prompt_tokens) ??
    posNum(readingSlot?.prompt_tokens) ??
    total;
  const generatedTokens =
    nonNegNum(live.generated) ??
    nonNegNum(decodingSlot?.generated);
  const contextUsed = promptTokens !== null ? promptTokens + (generatedTokens ?? 0) : null;

  let tokPerSec = posNum(live.prefill_tok_s_mean);
  if (tokPerSec === null && isReading && done !== null && done > 0 && elapsedS !== null && elapsedS >= 0.3) {
    const fresh = reused !== null && reused < done ? done - reused : done;
    if (fresh > 0) tokPerSec = Math.round((fresh / elapsedS) * 10) / 10;
  }

  return {
    state: isReading ? 'reading' : isQueued ? 'queued' : 'busy',
    done, total, pct, tokPerSec, reused, elapsedS,
    waitingCount: waiting, runningCount, outsideSlots,
    promptTokens, generatedTokens, contextUsed, sampledAt,
  };
}

function activeTurnRequestStats(instance: PrefillInstanceLike | undefined | null, turnStartedAt: number): { tokPerSec: number | null; promptTokens: number | null } {
  const list = Array.isArray(instance?.metrics?.requests) ? (instance!.metrics!.requests as Record<string, unknown>[]) : [];
  if (!list.length || !Number.isFinite(turnStartedAt) || turnStartedAt <= 0) return { tokPerSec: null, promptTokens: null };
  // Engine metrics.requests is chronological: scanning newest first avoids attributing an
  // older request's prefill speed / prompt size to the current turn. Newest wins per field.
  let tokPerSec: number | null = null, promptTokens: number | null = null;
  for (let i = list.length - 1; i >= 0; i--) {
    const r = list[i];
    if (!r || typeof r !== 'object') continue;
    const at = engineTime(r.time);
    if (at !== undefined && at + 1000 < turnStartedAt) continue;
    const prompt = posNum(r.prompt_tokens);
    const promptMs = posNum(r.prompt_ms);
    const reused = nonNegNum(r.reused) ?? 0;
    if (promptTokens === null && prompt !== null) promptTokens = prompt;
    if (tokPerSec === null && prompt !== null && promptMs !== null && prompt > reused) {
      tokPerSec = Math.round(((prompt - reused) / (promptMs / 1000)) * 10) / 10;
    }
    if (tokPerSec !== null && promptTokens !== null) break;
  }
  return { tokPerSec, promptTokens };
}

/** Live prefill progress for the currently streaming local chat turn. */
export function extractNativePrefill(
  native: PrefillNativeLike | null,
  session: PrefillSessionLike | null,
  allSessions?: readonly PrefillSessionLike[] | null,
  now = Date.now(),
): LivePrefillInfo | null {
  if (!session || !native) return null;
  const reply = lastChatReply(session);
  if (!reply?.streaming || reply.remoteModel) return null;

  const instance = chatInstance(native);
  const info = extractInstancePrefill(instance);
  const turnKey = `${session.id}:${reply.id ?? ''}`;
  const myStartedAt = Date.parse(reply.at ?? '') || now;
  const isMultiStep = !!(reply.agentTurn || reply.tools?.length);

  if (!info || (info.sampledAt && now - info.sampledAt >= 15_000)) {
    const cached = turnPrefillMemory.get(turnKey);
    const reqFallback = activeTurnRequestStats(instance, myStartedAt);
    const tokPerSec = cached?.tokPerSec ?? reqFallback.tokPerSec;
    const useHistoricalContext = !isMultiStep && reply.contextUsed == null;
    const promptTokens = cached?.promptTokens ?? (useHistoricalContext ? reqFallback.promptTokens : null);
    const generated = isMultiStep ? null : nonNegNum(reply.tokens);
    const contextUsed = useHistoricalContext && promptTokens !== null ? promptTokens + (generated ?? 0) : null;
    if (tokPerSec === null && contextUsed === null) return null;
    return {
      kind: 'busy', done: null, total: null, pct: null, tokPerSec,
      reused: cached?.reused ?? null, elapsedS: null, waitingCount: 0,
      promptTokens, generatedTokens: generated, contextUsed,
      liveContext: false, sampledAt: cached?.updatedAt,
    };
  }

  const hasOutput = !!(
    reply.content?.trim() || reply.reasoning?.trim() || (reply.tokens ?? 0) > 0 ||
    reply.tools?.some(t => t.state === 'done' || t.state === 'running')
  );

  let hasEarlierStreamingLocal = false;
  if (allSessions && allSessions.length > 1) {
    for (const other of allSessions) {
      if (other.id === session.id) continue;
      const otherReply = lastChatReply(other);
      if (!otherReply?.streaming || otherReply.remoteModel) continue;
      const otherStartedAt = Date.parse(otherReply.at ?? '') || 0;
      if (otherStartedAt > 0 && otherStartedAt < myStartedAt) { hasEarlierStreamingLocal = true; break; }
    }
  }

  const queuedBehindOther = !hasOutput && (
    info.state === 'queued' ||
    (hasEarlierStreamingLocal && (info.waitingCount > 0 || info.outsideSlots > 0 || info.runningCount > 1 || info.state === 'reading'))
  );

  if (queuedBehindOther) {
    return {
      kind: 'queued', done: null, total: null, pct: null, tokPerSec: null, reused: null,
      elapsedS: info.elapsedS, waitingCount: Math.max(1, info.waitingCount),
      promptTokens: null, generatedTokens: null, contextUsed: null,
      liveContext: false, sampledAt: info.sampledAt,
    };
  }

  const ownsLiveMetrics = !queuedBehindOther && (info.state === 'reading' || (!hasEarlierStreamingLocal && info.runningCount <= 1));
  const livePrompt = ownsLiveMetrics ? info.promptTokens : null;
  const liveTokPerSec = ownsLiveMetrics ? info.tokPerSec : null;
  const reqFallback = ownsLiveMetrics && (liveTokPerSec === null || (!isMultiStep && livePrompt === null))
    ? activeTurnRequestStats(instance, myStartedAt)
    : { tokPerSec: null, promptTokens: null };
  const remembered = rememberTurnPrefill(
    turnKey, liveTokPerSec ?? reqFallback.tokPerSec,
    livePrompt ?? (isMultiStep ? null : reqFallback.promptTokens),
    ownsLiveMetrics ? info.reused : null, now,
  );
  const hasLiveContext = livePrompt !== null;
  const promptTokens = livePrompt ?? remembered.promptTokens;
  const generatedTokens = ownsLiveMetrics
    ? (info.generatedTokens !== null ? info.generatedTokens : (isMultiStep ? 0 : nonNegNum(reply.tokens)))
    : (isMultiStep ? null : nonNegNum(reply.tokens));
  const contextUsed = hasLiveContext
    ? livePrompt + (generatedTokens ?? 0)
    : (!isMultiStep && reply.contextUsed == null && promptTokens !== null ? promptTokens + (generatedTokens ?? 0) : null);
  const liveContext = hasLiveContext && contextUsed !== null;
  const tokPerSec = liveTokPerSec ?? remembered.tokPerSec;

  if (info.state === 'reading') {
    return {
      kind: 'reading', done: info.done, total: info.total, pct: info.pct, tokPerSec,
      reused: info.reused ?? remembered.reused, elapsedS: info.elapsedS,
      waitingCount: info.waitingCount, promptTokens, generatedTokens, contextUsed,
      liveContext, sampledAt: info.sampledAt,
    };
  }

  return {
    kind: 'busy', done: null, total: null, pct: null, tokPerSec,
    reused: remembered.reused, elapsedS: info.elapsedS,
    waitingCount: info.waitingCount, promptTokens, generatedTokens, contextUsed,
    liveContext, sampledAt: info.sampledAt,
  };
}
