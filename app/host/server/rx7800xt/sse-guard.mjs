/**
 * Round 25 Track 10 / Round 26 Track 5:
 * Node host SSE backpressure, writable-guard, and AbortController lifecycle hardening.
 *
 * Designed for the RX 7800 XT Windows 11 0-SSD 32 GiB RAM cap:
 *   - Never writes to ended/destroyed/closed responses.
 *   - Respects `res.write() === false`, `res.writableNeedDrain`, and `res.writableLength` caps
 *     by dropping subsequent events until `'drain'` fires, preventing unbounded heap/buffer
 *     growth from slow or stalled SSE clients.
 *   - Evicts chronically stalled clients after `maxConsecutiveDrops`.
 *   - Tears down listeners, timers, and `AbortController` signals cleanly on
 *     `req.on('close')`, `res.on('close')`, `res.on('finish')`, and `res.on('error')`.
 */

export const DEFAULT_MAX_WRITABLE_BYTES = 256 * 1024; // 256 KiB per-client hard ceiling
export const DEFAULT_MAX_CONSECUTIVE_DROPS = 32;
export const DEFAULT_MAX_SSE_CLIENTS = 64;

const SSE_NEWLINE_RE = /[\r\n]+/g;
const SSE_LINE_SPLIT_RE = /\r\n|\r|\n/g;
const EMPTY_OPTS = Object.freeze({});
const UNSERIALIZABLE_SSE_PAYLOAD = '{"error":"unserializable_sse_payload"}';

function sanitizeSseHeaderValue(value) {
  const s = typeof value === 'string' ? value : String(value);
  if (!s.includes('\n') && !s.includes('\r')) return s;
  return s.replace(SSE_NEWLINE_RE, ' ');
}

function parseBoundedNonNegativeInt(value, fallback) {
  if (typeof value === 'number') {
    if (value >= 0 && Number.isFinite(value)) return Math.floor(value);
    return fallback;
  }
  if (value === null || value === undefined || value === '') return fallback;
  const n = Number(value);
  if (!Number.isFinite(n) || n < 0) return fallback;
  return Math.floor(n);
}

export const SSE_HEADERS = Object.freeze({
  'Content-Type': 'text/event-stream; charset=utf-8',
  'Cache-Control': 'no-cache, no-store',
  Connection: 'keep-alive',
  'X-Accel-Buffering': 'no',
});

/** Per-ServerResponse backpressure state stored in a WeakMap so GC reclaims closed responses. */
const resStateMap = new WeakMap();

function removeEventListenerCompat(emitter, event, fn) {
  if (!emitter) return;
  if (typeof emitter.off === 'function') emitter.off(event, fn);
  else if (typeof emitter.removeListener === 'function') emitter.removeListener(event, fn);
}

function getOrCreateState(res) {
  let state = resStateMap.get(res);
  if (!state) {
    state = {
      draining: false,
      writtenCount: 0,
      droppedCount: 0,
      consecutiveDrops: 0,
      bytesWritten: 0,
      drainCleanup: null,
    };
    resStateMap.set(res, state);
  }
  return state;
}

function clearDrainWait(state) {
  if (typeof state.drainCleanup === 'function') {
    const fn = state.drainCleanup;
    state.drainCleanup = null;
    try { fn(); } catch { /* ignore */ }
  }
  state.draining = false;
}

/**
 * Returns true if `res` can safely accept a `.write()` call right now.
 * Compatible with both real `http.ServerResponse` and minimal test mocks.
 */
export function isResWritable(res) {
  if (!res || typeof res.write !== 'function') return false;
  if (res.writableEnded || res.destroyed || res.closed) return false;
  if (res.writable === false) return false;
  if (res.socket && res.socket.destroyed) return false;
  return true;
}

/**
 * Formats an SSE frame safely:
 *   - Strips CR/LF from `event` and `id` to prevent frame injection.
 *   - Serializes non-string `data` with JSON.stringify (with circular-reference fallback).
 *   - Splits multi-line string payloads into compliant `data: ...` lines.
 */
export function formatSseFrame(event, data, options) {
  const safeOpts = options && typeof options === 'object' ? options : null;
  const id = safeOpts?.id;
  const retry = safeOpts?.retry;
  let frame = '';
  if (id !== undefined && id !== null) {
    frame += `id: ${sanitizeSseHeaderValue(id)}\n`;
  }
  if (event !== undefined && event !== null && event !== '') {
    frame += `event: ${sanitizeSseHeaderValue(event)}\n`;
  }
  if (Number.isInteger(retry) && retry >= 0) {
    frame += `retry: ${retry}\n`;
  }
  if (typeof data === 'string') {
    if (!data.includes('\n') && !data.includes('\r')) {
      return `${frame}data: ${data}\n\n`;
    }
    return `${frame}data: ${data.replace(SSE_LINE_SPLIT_RE, '\ndata: ')}\n\n`;
  }
  let serialized;
  try {
    serialized = JSON.stringify(data ?? null) ?? 'null';
  } catch {
    serialized = UNSERIALIZABLE_SSE_PAYLOAD;
  }
  // JSON.stringify escapes raw CR/LF, and UNSERIALIZABLE_SSE_PAYLOAD has none.
  return `${frame}data: ${serialized}\n\n`;
}

/** Returns a read-only diagnostic snapshot of backpressure counters for `res`. */
export function getSseBackpressureState(res) {
  const state = res ? resStateMap.get(res) : null;
  if (!state) {
    return {
      draining: false,
      writtenCount: 0,
      droppedCount: 0,
      consecutiveDrops: 0,
      bytesWritten: 0,
    };
  }
  return {
    draining: state.draining,
    writtenCount: state.writtenCount,
    droppedCount: state.droppedCount,
    consecutiveDrops: state.consecutiveDrops,
    bytesWritten: state.bytesWritten,
  };
}

function attachDrainListener(res, state, onDrain) {
  if (typeof res.once !== 'function') {
    return;
  }
  if (typeof state.drainCleanup === 'function') return;

  const handleDrain = () => {
    clearDrainWait(state);
    state.consecutiveDrops = 0;
    if (typeof onDrain === 'function') {
      try { onDrain(); } catch { /* ignore observer errors */ }
    }
  };
  const handleEnd = () => {
    clearDrainWait(state);
  };

  res.once('drain', handleDrain);
  res.once('close', handleEnd);
  res.once('finish', handleEnd);
  res.once('error', handleEnd);

  state.drainCleanup = () => {
    removeEventListenerCompat(res, 'drain', handleDrain);
    removeEventListenerCompat(res, 'close', handleEnd);
    removeEventListenerCompat(res, 'finish', handleEnd);
    removeEventListenerCompat(res, 'error', handleEnd);
  };
}

/**
 * Safely writes a single SSE event to `res` with writable-guard and backpressure
 * drop/drain protection.
 */
function writeSseEventInternal(
  res,
  event,
  data,
  maxWritableBytes,
  maxConsecutiveDrops,
  onDrain,
  onDrop,
  onEvict,
  preformattedFrame,
  preformattedByteLength,
  frameOpts,
) {
  if (!isResWritable(res)) {
    const existing = res ? resStateMap.get(res) : null;
    if (existing) clearDrainWait(existing);
    return {
      ok: false,
      written: false,
      backpressured: false,
      dropped: false,
      closed: true,
      evicted: false,
      droppedCount: existing?.droppedCount ?? 0,
      consecutiveDrops: existing?.consecutiveDrops ?? 0,
      reason: 'not_writable',
    };
  }

  const state = getOrCreateState(res);
  const bufferExceeded =
    maxWritableBytes > 0 &&
    typeof res.writableLength === 'number' &&
    Number.isFinite(res.writableLength) &&
    res.writableLength >= maxWritableBytes;
  const needDrain = res.writableNeedDrain === true;

  if (state.draining || bufferExceeded || needDrain) {
    if ((bufferExceeded || needDrain) && !state.draining) {
      state.draining = true;
      attachDrainListener(res, state, onDrain);
    }
    state.droppedCount += 1;
    state.consecutiveDrops += 1;
    const evicted = maxConsecutiveDrops > 0 && state.consecutiveDrops >= maxConsecutiveDrops;
    const reason = bufferExceeded ? 'writable_buffer_limit' : 'backpressure_draining';

    if (typeof onDrop === 'function') {
      try {
        onDrop({
          event,
          reason,
          droppedCount: state.droppedCount,
          consecutiveDrops: state.consecutiveDrops,
        });
      } catch { /* ignore observer errors */ }
    }
    if (evicted && typeof onEvict === 'function') {
      try {
        onEvict({
          event,
          reason: 'max_consecutive_drops',
          droppedCount: state.droppedCount,
          consecutiveDrops: state.consecutiveDrops,
        });
      } catch { /* ignore observer errors */ }
    }

    return {
      ok: false,
      written: false,
      backpressured: true,
      dropped: true,
      closed: false,
      evicted,
      droppedCount: state.droppedCount,
      consecutiveDrops: state.consecutiveDrops,
      reason,
    };
  }

  const frame = typeof preformattedFrame === 'string'
    ? preformattedFrame
    : formatSseFrame(event, data, frameOpts);
  let writeResult;
  try {
    writeResult = res.write(frame);
  } catch (error) {
    clearDrainWait(state);
    return {
      ok: false,
      written: false,
      backpressured: false,
      dropped: false,
      closed: true,
      evicted: false,
      droppedCount: state.droppedCount,
      consecutiveDrops: state.consecutiveDrops,
      reason: 'write_error',
      error,
    };
  }

  state.writtenCount += 1;
  state.bytesWritten +=
    typeof preformattedByteLength === 'number'
      ? preformattedByteLength
      : Buffer.byteLength(frame, 'utf8');
  state.consecutiveDrops = 0;

  if (writeResult === false) {
    state.draining = true;
    attachDrainListener(res, state, onDrain);
    return {
      ok: true,
      written: true,
      backpressured: true,
      dropped: false,
      closed: false,
      evicted: false,
      droppedCount: state.droppedCount,
      consecutiveDrops: 0,
      reason: 'backpressure_entered',
    };
  }

  return {
    ok: true,
    written: true,
    backpressured: false,
    dropped: false,
    closed: false,
    evicted: false,
    droppedCount: state.droppedCount,
    consecutiveDrops: 0,
    reason: 'ok',
  };
}

export function writeSseEvent(res, event, data, options) {
  const safeOpts = options && typeof options === 'object' ? options : EMPTY_OPTS;
  const maxWritableBytes = safeOpts.maxWritableBytes === undefined
    ? DEFAULT_MAX_WRITABLE_BYTES
    : parseBoundedNonNegativeInt(safeOpts.maxWritableBytes, DEFAULT_MAX_WRITABLE_BYTES);
  const maxConsecutiveDrops = safeOpts.maxConsecutiveDrops === undefined
    ? DEFAULT_MAX_CONSECUTIVE_DROPS
    : parseBoundedNonNegativeInt(safeOpts.maxConsecutiveDrops, DEFAULT_MAX_CONSECUTIVE_DROPS);
  return writeSseEventInternal(
    res,
    event,
    data,
    maxWritableBytes,
    maxConsecutiveDrops,
    safeOpts.onDrain ?? null,
    safeOpts.onDrop ?? null,
    safeOpts.onEvict ?? null,
    safeOpts._preformattedFrame ?? null,
    safeOpts._preformattedByteLength ?? null,
    safeOpts,
  );
}

export function waitForDrain(res, options) {
  const safeOpts = options && typeof options === 'object' ? options : EMPTY_OPTS;
  const signal = safeOpts.signal ?? null;
  const timeoutMs = parseBoundedNonNegativeInt(safeOpts.timeoutMs, 0);
  if (!isResWritable(res)) {
    return Promise.resolve({ drained: false, reason: 'closed' });
  }
  if (signal?.aborted) {
    return Promise.resolve({ drained: false, reason: 'aborted' });
  }
  const state = resStateMap.get(res);
  if (!state?.draining && !(typeof res.writableNeedDrain === 'boolean' && res.writableNeedDrain)) {
    return Promise.resolve({ drained: true, reason: 'ready' });
  }
  if (typeof res.once !== 'function') {
    return Promise.resolve({ drained: false, reason: 'unsupported_emitter' });
  }

  return new Promise((resolve) => {
    let settled = false;
    let timer = null;

    const finish = (result) => {
      if (settled) return;
      settled = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      removeEventListenerCompat(res, 'drain', onDrain);
      removeEventListenerCompat(res, 'close', onClosed);
      removeEventListenerCompat(res, 'finish', onClosed);
      removeEventListenerCompat(res, 'error', onClosed);
      signal?.removeEventListener?.('abort', onAbort);
      resolve(result);
    };

    const onDrain = () => finish({ drained: true, reason: 'drain' });
    const onClosed = () => finish({ drained: false, reason: 'closed' });
    const onAbort = () => finish({ drained: false, reason: 'aborted' });

    res.once('drain', onDrain);
    res.once('close', onClosed);
    res.once('finish', onClosed);
    res.once('error', onClosed);
    signal?.addEventListener?.('abort', onAbort, { once: true });

    if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
      timer = setTimeout(() => finish({ drained: false, reason: 'timeout' }), timeoutMs);
    }
  });
}

export function createSseStream(req, res, options) {
  const safeOpts = options && typeof options === 'object' ? options : EMPTY_OPTS;
  const {
    headers = null,
    writeHeaders = true,
    evictClosesResponse = true,
    onClose = null,
    onDrop = null,
    onEvict = null,
  } = safeOpts;
  const maxWritableBytes = parseBoundedNonNegativeInt(
    safeOpts.maxWritableBytes,
    DEFAULT_MAX_WRITABLE_BYTES,
  );
  const maxConsecutiveDrops = parseBoundedNonNegativeInt(
    safeOpts.maxConsecutiveDrops,
    DEFAULT_MAX_CONSECUTIVE_DROPS,
  );
  const abortController =
    safeOpts.abortController && typeof safeOpts.abortController.abort === 'function' && safeOpts.abortController.signal
      ? safeOpts.abortController
      : new AbortController();
  const heartbeatMs = parseBoundedNonNegativeInt(safeOpts.heartbeatMs, 0);

  let isClosed = false;
  let closeReason = null;
  let heartbeatTimer = null;

  // Flat [emitter, event, fn, ...] triples avoid allocating a closure per listener.
  const detachTriples = [];
  const listenOnce = (emitter, event, fn) => {
    if (!emitter || typeof emitter.on !== 'function') return;
    emitter.on(event, fn);
    detachTriples.push(emitter, event, fn);
  };

  function close(reason = 'closed') {
    if (isClosed) return false;
    isClosed = true;
    closeReason = reason;

    if (heartbeatTimer !== null) {
      clearInterval(heartbeatTimer);
      heartbeatTimer = null;
    }

    while (detachTriples.length >= 3) {
      const fn = detachTriples.pop();
      const ev = detachTriples.pop();
      const emitter = detachTriples.pop();
      try { removeEventListenerCompat(emitter, ev, fn); } catch { /* ignore */ }
    }

    const state = res ? resStateMap.get(res) : null;
    if (state) clearDrainWait(state);

    if (!abortController.signal.aborted) {
      try { abortController.abort(reason); } catch { /* ignore */ }
    }

    if (typeof onClose === 'function') {
      try { onClose(reason); } catch { /* ignore observer errors */ }
    }
    return true;
  }

  const onReqClose = () => {
    if (
      req?.complete === true &&
      req?.aborted === false &&
      res?.socket &&
      !res.socket.destroyed &&
      !res.writableEnded
    ) {
      return;
    }
    close('req_close');
  };
  const onReqAborted = () => close('req_aborted');
  const onReqError = () => close('req_error');
  const onResClose = () => close('res_close');
  const onResFinish = () => close('res_finish');
  const onResError = () => close('res_error');

  listenOnce(req, 'close', onReqClose);
  listenOnce(req, 'aborted', onReqAborted);
  listenOnce(req, 'error', onReqError);
  listenOnce(res, 'close', onResClose);
  listenOnce(res, 'finish', onResFinish);
  listenOnce(res, 'error', onResError);

  if (res?.socket && res.socket !== req && res.socket !== res) {
    const onSocketClose = () => close('socket_close');
    const onSocketError = () => close('socket_error');
    listenOnce(res.socket, 'close', onSocketClose);
    listenOnce(res.socket, 'error', onSocketError);
  }

  if (writeHeaders && res && typeof res.writeHead === 'function' && !res.headersSent && !res.writableEnded && !res.destroyed) {
    try {
      res.writeHead(200, headers && typeof headers === 'object' ? { ...SSE_HEADERS, ...headers } : { ...SSE_HEADERS });
    } catch {
      close('write_head_error');
    }
  }

  if (!isResWritable(res)) {
    close('not_writable');
  } else if (heartbeatMs > 0 && Number.isFinite(heartbeatMs)) {
    heartbeatTimer = setInterval(() => {
      if (isClosed || !isResWritable(res)) {
        close('heartbeat_closed');
        return;
      }
      sendComment('keepalive');
    }, heartbeatMs);
    heartbeatTimer.unref?.();
  }

  function send(event, data, sendOpts) {
    if (isClosed) {
      const existing = res ? resStateMap.get(res) : null;
      return {
        ok: false,
        written: false,
        backpressured: false,
        dropped: false,
        closed: true,
        evicted: false,
        droppedCount: existing ? existing.droppedCount : 0,
        consecutiveDrops: existing ? existing.consecutiveDrops : 0,
        reason: 'stream_closed',
      };
    }

    let result;
    if (sendOpts && typeof sendOpts === 'object') {
      const effMaxBytes = sendOpts.maxWritableBytes === undefined
        ? maxWritableBytes
        : parseBoundedNonNegativeInt(sendOpts.maxWritableBytes, DEFAULT_MAX_WRITABLE_BYTES);
      const effMaxDrops = sendOpts.maxConsecutiveDrops === undefined
        ? maxConsecutiveDrops
        : parseBoundedNonNegativeInt(sendOpts.maxConsecutiveDrops, DEFAULT_MAX_CONSECUTIVE_DROPS);
      result = writeSseEventInternal(
        res,
        event,
        data,
        effMaxBytes,
        effMaxDrops,
        sendOpts.onDrain ?? null,
        sendOpts.onDrop !== undefined ? sendOpts.onDrop : onDrop,
        sendOpts.onEvict !== undefined ? sendOpts.onEvict : onEvict,
        sendOpts._preformattedFrame ?? null,
        sendOpts._preformattedByteLength ?? null,
        sendOpts,
      );
    } else {
      result = writeSseEventInternal(
        res,
        event,
        data,
        maxWritableBytes,
        maxConsecutiveDrops,
        null,
        onDrop,
        onEvict,
        null,
        null,
        null,
      );
    }

    if (result.closed) {
      close(result.reason);
    } else if (result.evicted) {
      close('evicted_slow_client');
      if (evictClosesResponse && res && !res.writableEnded && !res.destroyed) {
        try {
          if (typeof res.destroy === 'function') res.destroy();
          else if (typeof res.end === 'function') res.end();
        } catch { /* ignore */ }
      }
    }

    return result;
  }

  function sendComment(text = '') {
    if (isClosed || !isResWritable(res)) {
      close('not_writable');
      return false;
    }
    const state = getOrCreateState(res);
    const bufferExceeded =
      maxWritableBytes > 0 &&
      typeof res.writableLength === 'number' &&
      Number.isFinite(res.writableLength) &&
      res.writableLength >= maxWritableBytes;
    if (state.draining || bufferExceeded || res.writableNeedDrain === true) {
      if (!state.draining) {
        state.draining = true;
        attachDrainListener(res, state);
      }
      return false;
    }
    const safeLine = sanitizeSseHeaderValue(text);
    try {
      const ok = res.write(`: ${safeLine}\n\n`);
      if (ok === false) {
        state.draining = true;
        attachDrainListener(res, state);
      }
      return true;
    } catch {
      close('write_error');
      return false;
    }
  }

  function end(event, data, sendOpts) {
    if (isClosed) return false;
    if (event !== undefined && isResWritable(res)) {
      const frame = formatSseFrame(event, data, sendOpts);
      try {
        if (typeof res.end === 'function') res.end(frame);
        else res.write(frame);
        const state = getOrCreateState(res);
        state.writtenCount += 1;
        state.bytesWritten += Buffer.byteLength(frame, 'utf8');
      } catch {
        close('end_error');
        return false;
      }
    } else if (res && !res.writableEnded && !res.destroyed && typeof res.end === 'function') {
      try { res.end(); } catch { /* ignore */ }
    }
    close('ended');
    return true;
  }

  return {
    req,
    res,
    controller: abortController,
    signal: abortController.signal,
    get closed() { return isClosed; },
    get closeReason() { return closeReason; },
    send,
    sendComment,
    end,
    close,
    waitForDrain: (opts) => waitForDrain(
      res,
      opts && typeof opts === 'object' ? { signal: abortController.signal, ...opts } : { signal: abortController.signal },
    ),
    stats: () => {
      const state = res ? resStateMap.get(res) : null;
      return {
        closed: isClosed,
        closeReason,
        draining: state ? state.draining : false,
        writtenCount: state ? state.writtenCount : 0,
        droppedCount: state ? state.droppedCount : 0,
        consecutiveDrops: state ? state.consecutiveDrops : 0,
        bytesWritten: state ? state.bytesWritten : 0,
      };
    },
  };
}

export function createSseHub(options) {
  const safeOpts = options && typeof options === 'object' ? options : EMPTY_OPTS;
  const maxClients = parseBoundedNonNegativeInt(safeOpts.maxClients, DEFAULT_MAX_SSE_CLIENTS);
  const maxWritableBytes = parseBoundedNonNegativeInt(
    safeOpts.maxWritableBytes,
    DEFAULT_MAX_WRITABLE_BYTES,
  );
  const maxConsecutiveDrops = parseBoundedNonNegativeInt(
    safeOpts.maxConsecutiveDrops,
    DEFAULT_MAX_CONSECUTIVE_DROPS,
  );
  const heartbeatMs = parseBoundedNonNegativeInt(safeOpts.heartbeatMs, 0);
  const evictClosesResponse = safeOpts.evictClosesResponse ?? true;
  const streams = new Set();

  function subscribe(req, res, opts) {
    if (maxClients > 0 && streams.size >= maxClients) {
      return null;
    }
    const safeSubOpts = opts && typeof opts === 'object' ? opts : EMPTY_OPTS;
    let streamRef = null;
    const userOnClose = safeSubOpts.onClose;
    streamRef = createSseStream(req, res, {
      maxWritableBytes,
      maxConsecutiveDrops,
      heartbeatMs,
      evictClosesResponse,
      ...safeSubOpts,
      onClose: (reason) => {
        if (streamRef) streams.delete(streamRef);
        if (typeof userOnClose === 'function') userOnClose(reason);
      },
    });
    if (!streamRef.closed) {
      streams.add(streamRef);
    }
    return streamRef;
  }

  function broadcast(event, data, sendOpts) {
    if (streams.size === 0) {
      return { sent: 0, dropped: 0, closed: 0, evicted: 0, activeClients: 0 };
    }
    const hasSendOpts = sendOpts && typeof sendOpts === 'object';
    const sharedFrame = formatSseFrame(event, data, hasSendOpts ? sendOpts : null);
    const sharedByteLength = Buffer.byteLength(sharedFrame, 'utf8');
    const mergedOpts = hasSendOpts
      ? {
          ...sendOpts,
          _preformattedFrame: sharedFrame,
          _preformattedByteLength: sharedByteLength,
        }
      : {
          _preformattedFrame: sharedFrame,
          _preformattedByteLength: sharedByteLength,
        };
    let sent = 0;
    let dropped = 0;
    let closed = 0;
    let evicted = 0;
    if (streams.size === 1) {
      const stream = streams.values().next().value;
      const result = stream.send(event, data, mergedOpts);
      if (result.written) sent = 1;
      if (result.dropped) dropped = 1;
      if (result.closed) closed = 1;
      if (result.evicted) evicted = 1;
      if (stream.closed) streams.delete(stream);
      return { sent, dropped, closed, evicted, activeClients: streams.size };
    }
    for (const stream of [...streams]) {
      const result = stream.send(event, data, mergedOpts);
      if (result.written) sent += 1;
      if (result.dropped) dropped += 1;
      if (result.closed) closed += 1;
      if (result.evicted) evicted += 1;
      if (stream.closed) streams.delete(stream);
    }
    return { sent, dropped, closed, evicted, activeClients: streams.size };
  }

  function closeAll(reason = 'hub_shutdown') {
    for (const stream of [...streams]) {
      stream.close(reason);
      if (stream.res && !stream.res.writableEnded && !stream.res.destroyed && typeof stream.res.end === 'function') {
        try { stream.res.end(); } catch { /* ignore */ }
      }
    }
    streams.clear();
  }

  return {
    get size() { return streams.size; },
    subscribe,
    broadcast,
    closeAll,
    stats: () => {
      const clients = new Array(streams.size);
      let idx = 0;
      for (const s of streams) {
        clients[idx++] = s.stats();
      }
      return {
        activeClients: streams.size,
        maxClients,
        clients,
      };
    },
  };
}
