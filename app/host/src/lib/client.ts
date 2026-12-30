import { userError } from './format';
import { monitorStream } from './monitor-stream';
/** Thin HTTP client for the Strata host. Zero deps, works in browser and Electron renderer. */

const BASE = (globalThis as { __STRATA_HOST__?: string }).__STRATA_HOST__ ?? '';

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly body?: unknown,
  ) {
    super(userError(message));
    this.name = 'ApiError';
  }
}

function extractErrorMessage(text: string, data: unknown, parseErr: boolean, fallbackLabel: string): string {
  const rawErr = !parseErr && data && typeof data === 'object' ? (data as { error?: unknown }).error : undefined;
  const errMsg = typeof rawErr === 'string' && rawErr.trim() ? rawErr.trim() : undefined;
  const trimmed = text.trim();
  const textFallback = !parseErr ? undefined : trimmed.startsWith('<') ? undefined : trimmed.slice(0, 240) || undefined;
  return errMsg ?? textFallback ?? fallbackLabel;
}

async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method,
    signal,
    headers: body === undefined ? undefined : { 'content-type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  let data: unknown = undefined;
  let parseErr = false;
  if (text) {
    try {
      data = JSON.parse(text) as unknown;
    } catch {
      parseErr = true;
    }
  }
  if (!res.ok) {
    const message = extractErrorMessage(text, data, parseErr, `Request failed (${res.status} ${res.statusText})`);
    throw new ApiError(message, res.status, parseErr ? text : data);
  }
  if (parseErr) {
    throw new ApiError(`Invalid JSON response (${res.status} ${res.statusText})`, res.status, text);
  }
  return data as T;
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) => request<T>('GET', path, undefined, signal),
  post: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('POST', path, body, signal),
  patch: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('PATCH', path, body, signal),
  put: <T>(path: string, body?: unknown, signal?: AbortSignal) => request<T>('PUT', path, body, signal),
  del: <T>(path: string, signal?: AbortSignal) => request<T>('DELETE', path, undefined, signal),
};

export interface StreamEvent {
  event: string;
  data: Record<string, unknown>;
}

function parseObjectFrame(raw: string): Record<string, unknown> | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : null;
  } catch {
    return null;
  }
}

/** Subscribe to the host event stream. Returns an unsubscribe function. */
export function onEvent(handler: (e: StreamEvent) => void, onStatus?: (s: 'live' | 'offline') => void) {
  let source: EventSource | undefined;
  let reconnectTimer: ReturnType<typeof setTimeout> | undefined;
  let reconnectDelayMs = 2000;
  let closed = false;
  let seenAt = Date.now();
  let wakeGraceUntil = 0;
  let wakeTimer: ReturnType<typeof setTimeout> | undefined;
  const clearWakeTimer = () => {
    if (wakeTimer !== undefined) { clearTimeout(wakeTimer); wakeTimer = undefined; }
  };
  const names = ['engine', 'monitor', 'models', 'native', 'image-models', 'media-jobs', 'runtime', 'providers', 'serving', 'download', 'log', 'setup', 'skills', 'task', 'goal', 'timeskip', 'plan', 'queue', 'chats', 'chat-wake', 'browser-view'];
  // X14 (v0.2.46): monitor deltas are default-OFF; opt in with ?monitor=delta.
  const monitorDelta = typeof location !== 'undefined' && new URLSearchParams(location.search).get('monitor') === 'delta';
  const monitor = monitorStream(
    data => handler({ event: 'monitor', data }),
    signal => api.get('/api/monitor?monitor=delta', signal),
  );
  const scheduleReconnect = () => {
    if (closed || reconnectTimer !== undefined) return;
    const delay = reconnectDelayMs;
    reconnectDelayMs = Math.min(15000, reconnectDelayMs * 2);
    reconnectTimer = setTimeout(() => {
      reconnectTimer = undefined;
      connect();
    }, delay);
  };
  const connect = () => {
    if (closed) return;
    if (reconnectTimer !== undefined) { clearTimeout(reconnectTimer); reconnectTimer = undefined; }
    source?.close();
    source = undefined;
    if (monitorDelta) monitor.reset();
    seenAt = Date.now();
    wakeGraceUntil = 0;
    clearWakeTimer();
    let current: EventSource;
    try {
      current = new EventSource(`${BASE}/api/events${monitorDelta ? '?monitor=delta' : ''}`);
    } catch {
      onStatus?.('offline');
      scheduleReconnect();
      return;
    }
    source = current;
    for (const name of names) {
      current.addEventListener(name, ((ev: MessageEvent) => {
        if (closed || source !== current) return;
        seenAt = Date.now();
        wakeGraceUntil = 0;
        clearWakeTimer();
        reconnectDelayMs = 2000;
        const data = parseObjectFrame(String(ev.data ?? ''));
        if (data) handler({ event: name, data });
      }) as EventListener);
    }
    if (monitorDelta) {
      current.addEventListener('monitor-update', ((ev: MessageEvent) => {
        if (closed || source !== current) return;
        seenAt = Date.now();
        wakeGraceUntil = 0;
        clearWakeTimer();
        reconnectDelayMs = 2000;
        try { monitor.receive(JSON.parse(String(ev.data ?? ''))); } catch { /* Retry on the next base frame. */ }
      }) as EventListener);
    }
    current.addEventListener('open', () => {
      if (closed || source !== current) return;
      seenAt = Date.now();
      wakeGraceUntil = 0;
      clearWakeTimer();
      reconnectDelayMs = 2000;
      onStatus?.('live');
    });
    current.addEventListener('error', () => {
      if (closed || source !== current) return;
      onStatus?.('offline');
      if (current.readyState === EventSource.CLOSED) scheduleReconnect();
    });
    current.addEventListener('message', ev => {
      if (closed || source !== current) return;
      seenAt = Date.now();
      wakeGraceUntil = 0;
      clearWakeTimer();
      reconnectDelayMs = 2000;
      const data = parseObjectFrame(String((ev as MessageEvent).data ?? ''));
      if (data) handler({ event: 'message', data });
    });
  };
  connect();
  // The host sends monitor frames each second. Some proxies leave a dead SSE
  // socket open, so silence must also invalidate readings and retry the stream.
  const WAKE_GRACE_MS = 3000;
  const checkStale = () => {
    if (closed || reconnectTimer !== undefined) return;
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
    const now = Date.now();
    if (now < wakeGraceUntil || now - seenAt <= 10000) return;
    onStatus?.('offline');
    connect();
  };
  const watchdog = setInterval(checkStale, 5000);
  const onVisible = () => {
    if (typeof document === 'undefined') return;
    if (document.visibilityState === 'hidden') {
      clearWakeTimer();
      return;
    }
    if (document.visibilityState === 'visible' && !closed && reconnectTimer === undefined) {
      if (Date.now() - seenAt > 10000) {
        // Give a healthy socket time to deliver the next 1 s host heartbeat before declaring offline.
        wakeGraceUntil = Date.now() + WAKE_GRACE_MS;
        clearWakeTimer();
        wakeTimer = setTimeout(() => {
          wakeTimer = undefined;
          checkStale();
        }, WAKE_GRACE_MS);
      }
    }
  };
  if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisible);
  return () => {
    closed = true;
    if (monitorDelta) monitor.reset();
    clearInterval(watchdog);
    clearWakeTimer();
    if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisible);
    if (reconnectTimer !== undefined) { clearTimeout(reconnectTimer); reconnectTimer = undefined; }
    source?.close();
    source = undefined;
  };
}

/** POST a JSON body and consume an NDJSON/SSE-ish stream of JSON frames. */
export async function streamPost(
  path: string,
  body: unknown,
  onFrame: (frame: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${BASE}${path}`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    const text = await res.text().catch(() => '');
    let data: unknown = undefined;
    let parseErr = false;
    if (text) {
      try { data = JSON.parse(text) as unknown; }
      catch { parseErr = true; }
    }
    const message = extractErrorMessage(text, data, parseErr, `Stream failed (${res.status})`);
    throw new ApiError(message, res.status, parseErr ? text : data);
  }
  const MAX_STREAM_LINE_CHARS = 16 * 1024 * 1024;
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let streamDone = false;
  const onAbort = () => { void reader.cancel().catch(() => {}); };
  if (signal) {
    if (signal.aborted) {
      onAbort();
    } else {
      signal.addEventListener('abort', onAbort, { once: true });
    }
  }
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        streamDone = true;
        break;
      }
      if (signal?.aborted) break;
      buffer += decoder.decode(value, { stream: true });
      let start = 0;
      let idx: number;
      while ((idx = buffer.indexOf('\n', start)) >= 0) {
        if (idx - start > MAX_STREAM_LINE_CHARS) {
          throw new ApiError('Stream frame exceeded maximum size', 413);
        }
        const line = buffer.slice(start, idx).trim();
        start = idx + 1;
        if (!line) continue;
        const parsed = parseObjectFrame(line);
        if (parsed) onFrame(parsed);
        if (signal?.aborted) return;
      }
      if (start > 0) buffer = buffer.slice(start);
      if (buffer.length > MAX_STREAM_LINE_CHARS) {
        throw new ApiError('Stream frame exceeded maximum size', 413);
      }
    }
    if (!signal?.aborted) {
      buffer += decoder.decode();
      const tail = buffer.trim();
      if (tail) {
        const parsed = parseObjectFrame(tail);
        if (parsed) onFrame(parsed);
      }
    }
  } finally {
    signal?.removeEventListener('abort', onAbort);
    if (!streamDone && !signal?.aborted) void reader.cancel().catch(() => {});
    try { reader.releaseLock(); } catch { /* ignore release errors on cancelling stream */ }
  }
}
