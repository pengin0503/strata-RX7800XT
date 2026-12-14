import { useEffect, useState } from 'react';
import { api } from './client';

/**
 * True while the host is still unpacking the engine that came inside the app (the first start; about a minute, longer on a busy disk).
 * The model list and the setup wait for it, so the page would otherwise sit on "Getting your setup ready…" with no reason given.
 */
export function useEngineUnpacking(active: boolean): boolean {
  const [unpacking, setUnpacking] = useState(false);
  useEffect(() => {
    if (!active) return undefined;
    let live = true;
    let controller: AbortController | undefined;
    const ask = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'hidden') return;
      controller?.abort();
      const current = new AbortController();
      controller = current;
      void api.get<{ engineSetup?: boolean }>('/api/control/status', current.signal).then(s => { if (live && !current.signal.aborted) setUnpacking(s?.engineSetup === true); }, () => {});
    };
    const onVisible = () => {
      if (typeof document !== 'undefined' && document.visibilityState === 'visible') ask();
    };
    ask();
    const timer = setInterval(ask, 2000);
    if (typeof document !== 'undefined') document.addEventListener('visibilitychange', onVisible);
    return () => {
      live = false;
      controller?.abort();
      clearInterval(timer);
      if (typeof document !== 'undefined') document.removeEventListener('visibilitychange', onVisible);
    };
  }, [active]);
  return unpacking;
}
