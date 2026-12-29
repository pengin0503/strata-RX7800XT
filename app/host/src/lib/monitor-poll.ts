/**
 * Visibility-aware polling for the Monitor screen (upstream v0.2.45 P1a).
 *
 * While the host app is hidden there is no reason to keep a monitor timer alive or an old request in flight:
 * the timer is cleared when hidden, one fresh read is issued on resume, and a new read always aborts the
 * previous one so slow snapshots cannot pile up.
 */
export interface VisibilityDocument {
  visibilityState?: string;
  addEventListener(type: 'visibilitychange', listener: () => void): void;
  removeEventListener(type: 'visibilitychange', listener: () => void): void;
}

export interface VisibilityPollOptions {
  intervalMs: number;
  request: (signal: AbortSignal) => void;
  document?: VisibilityDocument | null;
  setInterval?: typeof setInterval;
  clearInterval?: typeof clearInterval;
  makeController?: () => AbortController;
}

export function createVisibilityPoll(options: VisibilityPollOptions) {
  const {
    intervalMs, request, document: doc = typeof document === 'undefined' ? null : document,
    setInterval: schedule = setInterval, clearInterval: cancel = clearInterval,
    makeController = () => new AbortController(),
  } = options;
  let timer: ReturnType<typeof setInterval> | null = null;
  let inFlight: AbortController | null = null;

  const ask = () => {
    inFlight?.abort();
    const controller = makeController();
    inFlight = controller;
    request(controller.signal);
  };

  const start = () => {
    if (timer !== null) return;
    ask();
    timer = schedule(ask, intervalMs);
  };

  const stop = () => {
    if (timer !== null) {
      cancel(timer);
      timer = null;
    }
    inFlight?.abort();
    inFlight = null;
  };

  const onVisibility = () => {
    if (doc && doc.visibilityState === 'hidden') stop();
    else start();
  };

  /** Starts polling if visible and listens for visibility changes; returns the cleanup for `useEffect`. */
  const attach = () => {
    if (!doc || doc.visibilityState !== 'hidden') start();
    doc?.addEventListener('visibilitychange', onVisibility);
    return () => {
      doc?.removeEventListener('visibilitychange', onVisibility);
      stop();
    };
  };

  return { ask, start, stop, onVisibility, attach };
}
