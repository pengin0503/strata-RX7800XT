import { useEffect, useState } from 'react';

/** Milliseconds since `since` (an ISO time), re-read every second while `on`; null when there is no start time. */
export function useElapsed(since: string | undefined, on = true): number | null {
  const start = since ? Date.parse(since) : NaN;
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!on || !Number.isFinite(start)) return undefined;
    const tick = () => {
      if (typeof document === 'undefined' || document.visibilityState !== 'hidden') setNow(Date.now());
    };
    tick();
    const timer = setInterval(tick, 1000);
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', tick);
    return () => {
      clearInterval(timer);
      if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', tick);
    };
  }, [on, start]);
  return Number.isFinite(start) ? Math.max(0, now - start) : null;
}
