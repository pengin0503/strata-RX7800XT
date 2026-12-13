/**
 * Zone-A (<600 ms) full-duplex Japanese voice conversation controller
 * for RX 7800 XT (0 MiB VRAM / CPU-only ONNX with VOICEVOX#1691 leak guard).
 */
export const VOICE_ONNX_SESSION_OPTIONS = Object.freeze({
  intraOpNumThreads: 4,
  interOpNumThreads: 1,
  enableCpuMemArena: false,
  enableMemPattern: false,
  executionProviders: Object.freeze(['cpu']),
});

export const VOICE_RAM_ESTIMATE_GIB = 0.68;
export const MAX_VOICE_TEXT_CHARS = 8192;
export const MAX_CHUNK_CHARS = 512;

export const VOICE_ENGINE_STATES = Object.freeze([
  'unloaded',
  'idle',
  'listening',
  'speaking',
  'interrupted',
]);

const PRIMARY_SENTENCE_RE = /[^。！？!?\n]+[。！？!?]*[」』）)】\]"'”’]*/gu;
const SECONDARY_DELIMITERS = new Set(['、', '，', ',', '；', ';', '：', ':', '・', '…', '—', '―', ' ', '　']);

function charLength(str) {
  return Array.from(str).length;
}

function splitLongSegment(segment, minChars, maxChars) {
  const result = [];
  const chars = Array.from(segment.trim());
  let start = 0;
  const end = chars.length;

  while (end - start > maxChars) {
    let splitIdx = -1;
    for (let i = start + maxChars - 1; i >= start + minChars - 1; i -= 1) {
      if (SECONDARY_DELIMITERS.has(chars[i])) {
        splitIdx = i + 1;
        break;
      }
    }
    if (splitIdx === -1) {
      for (let i = start + minChars - 2; i >= start; i -= 1) {
        if (SECONDARY_DELIMITERS.has(chars[i])) {
          splitIdx = i + 1;
          break;
        }
      }
    }
    if (splitIdx === -1) splitIdx = start + maxChars;

    const head = chars.slice(start, splitIdx).join('').trim();
    if (head.length > 0) result.push(head);
    start = splitIdx;
    while (start < end && (chars[start] === ' ' || chars[start] === '　')) start += 1;
  }

  if (end > start) {
    const tail = chars.slice(start, end).join('').trim();
    if (tail.length > 0) result.push(tail);
  }
  return result;
}

export function splitJapaneseUtteranceChunks(text, options = {}) {
  if (typeof text !== 'string') return [];
  const { minChars = 12, maxChars = 48 } = options && typeof options === 'object' ? options : {};
  const normalized = text.replace(/\r\n?/g, '\n').replace(/[ \t\f\v]+/g, ' ').trim();
  if (normalized.length === 0) return [];
  let bounded = normalized;
  if (normalized.length > MAX_VOICE_TEXT_CHARS) {
    const boundedChars = Array.from(normalized);
    if (boundedChars.length > MAX_VOICE_TEXT_CHARS) {
      bounded = boundedChars.slice(0, MAX_VOICE_TEXT_CHARS).join('');
    }
  }

  const safeMax = Number.isFinite(maxChars) && maxChars >= 1 ? Math.min(MAX_CHUNK_CHARS, Math.floor(maxChars)) : 48;
  const safeMin = Number.isFinite(minChars) && minChars >= 1 ? Math.min(Math.floor(minChars), safeMax) : Math.min(12, safeMax);

  const rawSegments = [];
  for (const line of bounded.split('\n')) {
    const trimmedLine = line.trim();
    if (!trimmedLine) continue;
    const matches = trimmedLine.match(PRIMARY_SENTENCE_RE);
    if (!matches) continue;
    for (const seg of matches) {
      const cleaned = seg.trim();
      if (!cleaned) continue;
      if (cleaned.length > safeMax && charLength(cleaned) > safeMax) {
        rawSegments.push(...splitLongSegment(cleaned, safeMin, safeMax));
      } else {
        rawSegments.push(cleaned);
      }
    }
  }
  if (rawSegments.length <= 1) return rawSegments;

  const merged = [];
  const mergedLens = [];
  let buffer = '';
  let bufferLen = 0;
  for (const seg of rawSegments) {
    const segLen = charLength(seg);
    if (!buffer) {
      buffer = seg;
      bufferLen = segLen;
      continue;
    }
    if (bufferLen < safeMin && bufferLen + segLen <= safeMax) {
      buffer += seg;
      bufferLen += segLen;
    } else {
      merged.push(buffer);
      mergedLens.push(bufferLen);
      buffer = seg;
      bufferLen = segLen;
    }
  }
  if (buffer) {
    const lastIdx = merged.length - 1;
    if (lastIdx >= 0 && bufferLen < safeMin && mergedLens[lastIdx] + bufferLen <= safeMax) {
      merged[lastIdx] += buffer;
    } else {
      merged.push(buffer);
    }
  }
  return merged;
}

function normalizeGuardDecision(decision) {
  if (!decision || typeof decision !== 'object') return { allowed: true, reason: null, raw: decision ?? null };
  const allowed =
    typeof decision.admitted === 'boolean' ? decision.admitted
      : typeof decision.allowed === 'boolean' ? decision.allowed
        : typeof decision.allow === 'boolean' ? decision.allow
          : typeof decision.ok === 'boolean' ? decision.ok
            : true;
  let reason = null;
  if (!allowed) {
    if (typeof decision.reason === 'string' && decision.reason.length > 0) reason = decision.reason;
    else if (Array.isArray(decision.reasons) && decision.reasons.length > 0) reason = decision.reasons.join('; ');
    else if (typeof decision.code === 'string' && decision.code.length > 0) reason = decision.code;
    else if (typeof decision.message === 'string' && decision.message.length > 0) reason = decision.message;
    else reason = 'ram_guard_denied';
  }
  return { allowed, reason, raw: decision };
}

export function createVoiceEngine(options = {}) {
  const { ramGuard = null, idleUnloadMs = 120_000, nowFn = Date.now, onStateChange = null } =
    options && typeof options === 'object' ? options : {};
  if (typeof nowFn !== 'function') throw new TypeError('nowFn must be a function');
  const safeIdleUnloadMs = Number.isFinite(idleUnloadMs) && idleUnloadMs >= 0 ? idleUnloadMs : 120_000;
  function safeNow() {
    const ts = nowFn();
    return typeof ts === 'number' && Number.isFinite(ts) ? ts : Date.now();
  }
  let state = 'unloaded';
  let loadedAt = null;
  let lastActiveAt = null;
  let lastInterruptedAt = null;
  let lastUnloadedAt = null;
  let lastUnloadReason = null;
  let lastGuardDecision = null;
  let utteranceSeq = 0;
  let bargeInCount = 0;
  let activeSpeech = null;

  function transition(nextState, timestamp, reason) {
    const prevState = state;
    state = nextState;
    if (typeof onStateChange === 'function' && prevState !== nextState) {
      onStateChange({ from: prevState, to: nextState, timestamp, reason });
    }
    return prevState;
  }

  function cancelActiveSpeech(reason) {
    if (!activeSpeech) return { canceled: false, canceledUtteranceId: null };
    const speech = activeSpeech;
    activeSpeech = null;
    if (!speech.aborted) { speech.aborted = true; speech.controller.abort(reason); }
    return { canceled: true, canceledUtteranceId: speech.id };
  }

  function acquire(opts = {}) {
    const { ctxTokens = 0, workloads = [], ramUsedGiB } = opts && typeof opts === 'object' ? opts : {};
    const now = safeNow();
    if (ramGuard && typeof ramGuard.evaluate === 'function') {
      const rawDecision = ramGuard.evaluate({ reqGiB: VOICE_RAM_ESTIMATE_GIB, requestModality: 'voice', ctxTokens, workloads, ramUsedGiB });
      const normalized = normalizeGuardDecision(rawDecision);
      lastGuardDecision = normalized.raw;
      if (!normalized.allowed) {
        return { ok: false, allowed: false, state, reason: normalized.reason, decision: normalized.raw, timestamp: now };
      }
    } else {
      lastGuardDecision = null;
    }
    if (state === 'unloaded') {
      loadedAt = now;
      lastActiveAt = now;
      lastUnloadReason = null;
      transition('idle', now, 'acquire');
    } else {
      lastActiveAt = now;
    }
    return { ok: true, allowed: true, state, ramEstimateGiB: VOICE_RAM_ESTIMATE_GIB, onnxOptions: VOICE_ONNX_SESSION_OPTIONS, decision: lastGuardDecision, timestamp: now };
  }

  function startListening() {
    const now = safeNow();
    if (state === 'unloaded') return { ok: false, state, reason: 'engine_unloaded', timestamp: now };
    if (state === 'speaking') cancelActiveSpeech('start_listening');
    lastActiveAt = now;
    transition('listening', now, 'start_listening');
    return { ok: true, state, timestamp: now };
  }

  function startSpeaking(text, chunkOptions) {
    const now = safeNow();
    if (state === 'unloaded') return { ok: false, state, reason: 'engine_unloaded', utteranceId: null, chunks: [], abortSignal: null, timestamp: now };
    if (typeof text === 'string' && (text.length > MAX_VOICE_TEXT_CHARS * 2 || (text.length > MAX_VOICE_TEXT_CHARS && charLength(text) > MAX_VOICE_TEXT_CHARS))) {
      return { ok: false, state, reason: 'utterance_too_long', utteranceId: null, chunks: [], abortSignal: null, timestamp: now };
    }
    const chunks = splitJapaneseUtteranceChunks(text, chunkOptions);
    if (chunks.length === 0) return { ok: false, state, reason: 'empty_utterance', utteranceId: null, chunks: [], abortSignal: null, timestamp: now };
    if (activeSpeech) cancelActiveSpeech('superseded');
    utteranceSeq += 1;
    const controller = new AbortController();
    activeSpeech = { id: utteranceSeq, text, chunks, startedAt: now, aborted: false, controller };
    lastActiveAt = now;
    transition('speaking', now, 'start_speaking');
    return { ok: true, state, utteranceId: activeSpeech.id, chunks: [...chunks], abortSignal: controller.signal, timestamp: now };
  }

  function finishSpeaking(utteranceId) {
    const now = safeNow();
    if (state !== 'speaking' || !activeSpeech) return { ok: false, state, reason: 'not_speaking', timestamp: now };
    if (utteranceId !== undefined && activeSpeech.id !== utteranceId) return { ok: false, state, reason: 'utterance_id_mismatch', timestamp: now };
    activeSpeech = null;
    lastActiveAt = now;
    transition('idle', now, 'finish_speaking');
    return { ok: true, state, timestamp: now };
  }

  function bargeIn() {
    const now = safeNow();
    if (state === 'unloaded') return { ok: false, state, previousState: 'unloaded', intermediateState: null, canceled: false, canceledUtteranceId: null, reason: 'engine_unloaded', timestamp: now };
    const previousState = state;
    const { canceled, canceledUtteranceId } = cancelActiveSpeech('barge_in');
    bargeInCount += 1;
    lastInterruptedAt = now;
    lastActiveAt = now;
    transition('interrupted', now, 'barge_in');
    transition('listening', now, 'barge_in_resume_listening');
    return { ok: true, previousState, intermediateState: 'interrupted', state, canceled, canceledUtteranceId, timestamp: now };
  }

  function unload(reason = 'manual') {
    const now = safeNow();
    const { canceled, canceledUtteranceId } = cancelActiveSpeech(`unload:${reason}`);
    loadedAt = null;
    lastUnloadedAt = now;
    lastUnloadReason = reason;
    transition('unloaded', now, reason);
    return { ok: true, state, reason, canceled, canceledUtteranceId, timestamp: now };
  }

  function checkIdleTimeout() {
    const now = safeNow();
    if (state === 'idle' && safeIdleUnloadMs > 0 && lastActiveAt !== null && now - lastActiveAt >= safeIdleUnloadMs) {
      const res = unload('idle_timeout');
      return { unloaded: true, state: res.state, reason: 'idle_timeout', timestamp: now };
    }
    return { unloaded: false, state, reason: null, timestamp: now };
  }

  function status() {
    const now = safeNow();
    const idleElapsedMs = state === 'idle' && lastActiveAt !== null ? Math.max(0, now - lastActiveAt) : 0;
    return Object.freeze({
      state,
      loaded: state !== 'unloaded',
      ramEstimateGiB: VOICE_RAM_ESTIMATE_GIB,
      onnxOptions: VOICE_ONNX_SESSION_OPTIONS,
      idleUnloadMs: safeIdleUnloadMs,
      loadedAt,
      lastActiveAt,
      idleElapsedMs,
      lastInterruptedAt,
      lastUnloadedAt,
      lastUnloadReason,
      bargeInCount,
      activeUtteranceId: activeSpeech ? activeSpeech.id : null,
      activeChunkCount: activeSpeech ? activeSpeech.chunks.length : 0,
      lastGuardDecision,
    });
  }

  return Object.freeze({ acquire, startListening, startSpeaking, finishSpeaking, bargeIn, unload, checkIdleTimeout, status });
}
