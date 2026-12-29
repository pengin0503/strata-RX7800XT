/** Fast SQLite conversation history search (upstream v0.2.45 desktop intake). */
import { useEffect, useState } from 'react';

export interface HistoryHit {
  id: string;
  title: string;
  updatedAt: string | null;
  messageId: string | null;
  seq: number;
  excerpt: string;
}

export async function queryHistory(q: string, signal?: AbortSignal): Promise<HistoryHit[]> {
  const term = q.trim();
  if (!term) return [];
  const url = `/api/chats/search?q=${encodeURIComponent(term)}&limit=20`;
  const res = await fetch(url, { headers: { 'x-strata-client': 'ui' }, signal, cache: 'no-store' });
  if (!res.ok) return [];
  const data = await res.json().catch(() => null) as { results?: unknown } | null;
  if (!data || !Array.isArray(data.results)) return [];
  return data.results.filter((x): x is HistoryHit => !!x && typeof x === 'object' && typeof (x as HistoryHit).id === 'string'
    && typeof (x as HistoryHit).excerpt === 'string');
}

/** Debounced search against the host's SQLite FTS5 index. */
export function useHistorySearch(q: string, enabled: boolean): { results: HistoryHit[]; loading: boolean } {
  const [results, setResults] = useState<HistoryHit[]>([]);
  const [loading, setLoading] = useState(false);
  useEffect(() => {
    if (!enabled || q.trim().length < 2) { setResults([]); setLoading(false); return; }
    const controller = new AbortController();
    setLoading(true);
    const timer = setTimeout(() => {
      queryHistory(q, controller.signal).then(hits => {
        if (!controller.signal.aborted) { setResults(hits); setLoading(false); }
      }).catch(() => { if (!controller.signal.aborted) { setResults([]); setLoading(false); } });
    }, 140);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [q, enabled]);
  return { results, loading };
}
