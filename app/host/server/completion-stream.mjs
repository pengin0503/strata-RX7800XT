/**
 * SSE completion framing and end-of-stream decision (upstream v0.2.45/46 X01/X02).
 *
 * Two failure modes this isolates from the transport:
 *  - an engine sends `finish_reason` and keeps the HTTP connection open for its final
 *    `usage` / `timings` frame (or never closes at all): the reader must wait a bounded
 *    time for those trailers and then let go, not hang the turn forever;
 *  - a truncated or malformed stream must not be mistaken for a clean `[DONE]` finish.
 *
 * Pure over an injected reader: no sockets, no host state, no timers left behind.
 */
export const MAX_SSE_LINE_CHARS = 4 * 1024 * 1024;
/** Milliseconds to wait for trailing frames after the first finish_reason (X02). */
export const TRAIL_WAIT_MS = 1000;
/** Bounded wait for reader.cancel() when the deadline wins a blocked read. */
export const CANCEL_WAIT_MS = 1000;

/**
 * Read an OpenAI-style SSE completion from `reader`.
 *
 * `onEvent(parsed)` receives each valid JSON `data:` frame; malformed frames are
 * counted and skipped so a partial line never kills an otherwise good answer.
 * Returns `{ doneSignal, finishReason, trailTimedOut, frames, invalidFrames }`.
 *
 * The trail deadline starts on the FIRST frame with a `finish_reason` and is never
 * extended by duplicate finish reasons or later frames. `[DONE]` ends the stream at
 * once. `signal` aborts immediately. Every timer is cleared on every exit path.
 */
export async function readCompletionStream({
  reader,
  signal,
  onEvent,
  trailWaitMs = TRAIL_WAIT_MS,
  timer = setTimeout,
  clearTimer = clearTimeout,
  now = Date.now,
  fatalUtf8 = false,
  strictFrames = false,
  cancelOnTermination = true,
}) {
  const decoder = new TextDecoder('utf-8', { fatal: fatalUtf8 });
  let pending = '';
  let endedWithCR = false;
  let eventParts = [];
  let eventChars = 0;
  let doneSignal = false;
  let eofBeforeDone = false;
  let finishReason = null;
  let trailDeadline = null;
  let trailTimer = null;
  let wakeTrail = null;
  let activeAbort = null;
  let trailTimedOut = false;
  let frames = 0;
  let invalidFrames = 0;
  let failed=false;

  const clearTrail = () => {
    if (trailTimer !== null) {
      clearTimer(trailTimer);
      trailTimer = null;
    }
    wakeTrail = null;
  };

  const armTrail = () => {
    if (trailDeadline !== null) return;
    trailDeadline = now() + trailWaitMs;
  };

  const scheduleTrailTimer = () => {
    if (trailDeadline === null || trailTimer !== null) return;
    const remaining = trailDeadline - now();
    if (remaining <= 0) { wakeTrail?.(); return; }
    trailTimer = timer(() => { wakeTrail?.(); }, remaining);
    trailTimer?.unref?.();
  };

  // One listener for the whole generation, not one registration/removal
  // per network read. Only the current blocked reader has a reject callback.
  const onAbort = () => activeAbort?.(signal.reason ?? new Error('Aborted'));
  const raceWithAbort = (promise) => {
    if (!signal) return promise;
    if (signal.aborted) {
      // read() may synchronously cause an abort while returning a rejected
      // promise. Observe that promise even though the abort has won.
      void promise.catch(()=>{});
      return Promise.reject(signal.reason ?? new Error('Aborted'));
    }
    return new Promise((resolve, reject) => {
      activeAbort = reject;
      promise.then(
        (value) => { if(activeAbort===reject)activeAbort=null; resolve(value); },
        (err) => { if(activeAbort===reject)activeAbort=null; reject(err); },
      );
    });
  };

  // Race one read against the fixed deadline. When the deadline wins, the
  // underlying read is cancelled below so no reader or socket is left dangling.
  const readWithDeadline = (readPromise) => {
    if (trailDeadline === null) return readPromise;
    const remaining = trailDeadline - now();
    if (remaining <= 0) {
      void readPromise.catch(()=>{});
      return Promise.resolve({ trailTimeout: true });
    }
    return new Promise((resolve, reject) => {
      wakeTrail = () => {
        wakeTrail = null;
        trailTimer = null;
        resolve({ trailTimeout: true });
      };
      scheduleTrailTimer();
      readPromise.then(
        (value) => { wakeTrail = null; resolve(value); },
        (err) => { clearTrail(); reject(err); },
      );
    });
  };

  const cancelBounded = async () => {
    if (typeof reader.cancel !== 'function') return;
    let cancelTimer = null;
    try {
      await Promise.race([
        Promise.resolve(reader.cancel()).catch(() => {}),
        new Promise((resolve) => {
          cancelTimer = timer(resolve, CANCEL_WAIT_MS);
          cancelTimer?.unref?.();
        }),
      ]);
    } catch { /* already closed */ } finally {
      if (cancelTimer !== null) clearTimer(cancelTimer);
    }
  };

  const invalidFrame = () => {
    if (strictFrames) throw new Error('Partial output is preserved: invalid SSE frame in engine stream.');
    invalidFrames++;
  };
  const dispatch = parsed => {
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      invalidFrame();
      return;
    }
    if (parsed.error) {
      throw new Error(typeof parsed.error === 'string' ? parsed.error : (parsed.error.message ?? 'Inference failed.'));
    }
    frames++;
    const reason = parsed.choices?.[0]?.finish_reason;
    if (reason) finishReason = reason;
    onEvent?.(parsed);
    signal?.throwIfAborted();
    if (reason) armTrail();
  };
  const flushEvent = () => {
    if (!eventParts.length) return;
    const payload = eventParts.join('\n');
    eventParts = [];
    eventChars = 0;
    let obj;
    try { obj = JSON.parse(payload); } catch { invalidFrame(); return; }
    dispatch(obj);
  };
  try {
    signal?.addEventListener('abort', onAbort, { once: true });
    for (;;) {
      signal?.throwIfAborted();
      if (trailDeadline !== null && now() >= trailDeadline) {
        trailTimedOut = true;
        break;
      }
      const next = await raceWithAbort(readWithDeadline(Promise.resolve(reader.read())));
      if (next.trailTimeout) {
        trailTimedOut = true;
        break;
      }
      const { done, value } = next;
      let chunk;
      try {
        chunk = done ? decoder.decode() + '\n' : decoder.decode(value, { stream: true });
      } catch {
        throw new Error('Partial output is preserved: invalid UTF-8 in engine stream.');
      }
      // SSE permits CR, LF or CRLF. A CRLF split across network reads is
      // one separator, not a blank line that prematurely flushes a multi-line event.
      if (chunk.length) {
        const followsCR = endedWithCR;
        endedWithCR = chunk.endsWith('\r');
        if (followsCR && chunk.startsWith('\n')) chunk = chunk.slice(1);
        if (chunk.includes('\r')) chunk = chunk.replace(/\r\n?/g, '\n');
      }
      if (done && !doneSignal && !trailTimedOut) eofBeforeDone = true;
      signal?.throwIfAborted();
      let start = 0, idx;
      // Scan only new text. Searching the accumulated prefix on every read
      // repeatedly flattens large, fragmented tool and content frames.
      while ((idx = chunk.indexOf('\n', start)) >= 0) {
        if (pending.length + idx - start > MAX_SSE_LINE_CHARS) {
          throw new Error('Partial output is preserved: invalid stream event exceeded maximum line buffer size.');
        }
        const trimmed = (pending + chunk.slice(start, idx)).trim();
        pending = '';
        start = idx + 1;
        if (!trimmed) { flushEvent(); continue; }
        if (!trimmed.startsWith('data:')) continue;
        const payload = trimmed.slice(5).trim();
        if (payload === '[DONE]') {
          flushEvent();
          doneSignal = true;
          break;
        }
        // Complete JSON lines dispatch immediately (local engines may omit blank
        // separators). Accumulate a fragmented SSE event until its blank line;
        // parse it once rather than rescanning every prefix.
        if (!eventParts.length) {
          let obj;
          try { obj = JSON.parse(payload); } catch { /* multi-line or invalid */ }
          if (obj !== undefined) { dispatch(obj); continue; }
        }
        eventChars += payload.length + (eventParts.length ? 1 : 0);
        if (eventChars > MAX_SSE_LINE_CHARS) {
          throw new Error('Partial output is preserved: invalid stream event exceeded maximum line buffer size.');
        }
        eventParts.push(payload);
      }
      if (done) flushEvent();
      if (done || doneSignal) break;
      if (start < chunk.length) pending += chunk.slice(start);
      if (pending.length > MAX_SSE_LINE_CHARS) {
        throw new Error('Partial output is preserved: invalid stream event exceeded maximum line buffer size.');
      }
    }
    if (trailTimedOut && strictFrames && (pending.trim() || eventParts.length)) {
      throw new Error('Partial output is preserved: incomplete SSE trailer at deadline.');
    }
  } catch(err){
    failed=true;
    throw err;
  } finally {
    clearTrail();
    signal?.removeEventListener('abort', onAbort);
    activeAbort = null;
    if (cancelOnTermination && (failed || trailTimedOut || signal?.aborted)) await cancelBounded();
  }
  return { doneSignal, finishReason, trailTimedOut, eofBeforeDone, frames, invalidFrames };
}
