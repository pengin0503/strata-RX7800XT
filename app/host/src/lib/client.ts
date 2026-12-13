import { userError } from './format';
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

/** Subscribe to the host event stream. Returns an unsubscribe function. */
export function onEvent(handler: (e: StreamEvent) => void, onStatus?: (s: 'live' | 'offline') => void) {
  let source: EventSource | undefined;
  let reconnectTimer: ReturnType<typeof setTimeout> | undefined;
  let closed = false;
  let seenAt = Date.now();
  const names = ['engine', 'monitor', 'models', 'native', 'image-models', 'runtime', 'providers', 'serving', 'download', 'log', 'setup', 'skills', 'task', 'goal', 'timeskip', 'plan', 'queue', 'chats', 'chat-wake', 'browser-view'];
  const scheduleReconnect = () => {
    if (closed || reconnectTimer !== undefined) return;
    reconnectTimer = setTimeout(() => {
      reconnectTimer = undefined;
      connect();
    }, 2000);
  };
  const connect = () => {
    if (closed) return;
    if (reconnectTimer !== undefined) { clearTimeout(reconnectTimer); reconnectTimer = undefined; }
    source?.close();
    source = undefined;
    seenAt = Date.now();
    let current: EventSource;
    try {
      current = new EventSource(`${BASE}/api/events`);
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
        try { handler({ event: name, data: JSON.parse(ev.data) as Record<string, unknown> }); }
        catch { /* Ignore malformed frames without losing valid state. */ }
      }) as EventListener);
    }
    current.addEventListener('open', () => { if (closed || source !== current) return; seenAt = Date.now(); onStatus?.('live'); });
    current.addEventListener('error', () => {
      if (closed || source !== current) return;
      onStatus?.('offline');
      if (current.readyState === EventSource.CLOSED) scheduleReconnect();
    });
    current.addEventListener('message', ev => {
      if (closed || source !== current) return;
      seenAt = Date.now();
      try { handler({ event: 'message', data: JSON.parse((ev as MessageEvent).data) as Record<string, unknown> }); }
      catch { /* Ignore malformed frames. */ }
    });
  };
  connect();
  // The host sends monitor frames each second. Some proxies leave a dead SSE
  // socket open, so silence must also invalidate readings and retry the stream.
  const watchdog = setInterval(() => {
    if (closed || Date.now() - seenAt <= 10000) return;
    onStatus?.('offline');
    connect();
  }, 5000);
  return () => {
    closed = true;
    clearInterval(watchdog);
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
        const line = buffer.slice(start, idx).trim();
        start = idx + 1;
        if (!line) continue;
        try {
          onFrame(JSON.parse(line) as Record<string, unknown>);
        } catch {
          /* ignore partial frame */
        }
      }
      if (start > 0) buffer = buffer.slice(start);
      if (buffer.length > MAX_STREAM_LINE_CHARS) {
        throw new ApiError('Stream frame exceeded maximum size', 413);
      }
    }
    if (!signal?.aborted) {
      buffer += decoder.decode();
      if (buffer.trim()) {
        try {
          onFrame(JSON.parse(buffer.trim()) as Record<string, unknown>);
        } catch {
          /* ignore */
        }
      }
    }
  } finally {
    signal?.removeEventListener('abort', onAbort);
    if (!streamDone) void reader.cancel().catch(() => {});
    try { reader.releaseLock(); } catch { /* ignore release errors on cancelling stream */ }
  }
}
