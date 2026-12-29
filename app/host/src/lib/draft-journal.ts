/** The host keeps one small change per row in its SQLite WAL. The profile ID
 * belongs to this browser origin, never to the workspace or to a model connection. */
import { hostToken } from './host-token.ts';

const path = '/api/ui-resume';
type Row = { key: string; value: string; edited: number };
const receipts = new Map<string, number>();
const latest = new Map<string, Row>();
const busy = new Set<string>();
let enabled = false;
let headers: Record<string, string> | undefined;

// localStorage may lose the first few seconds of a brand new profile. Commit
// just the profile identifier in IndexedDB before letting the user type.
async function profile() {
  const name = 'strata.resume-profile';
  let id: string | null = null;
  try { id = localStorage.getItem(name); }
  catch { /* Restricted WebKitGTK WebView: keep the IndexedDB identity instead. */ }
  if (id) return id;
  try {
    id = await new Promise<string>((resolve, reject) => {
      const open = indexedDB.open(name, 1);
      open.onupgradeneeded = () => open.result.createObjectStore('identity');
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const db = open.result;
        const tx = db.transaction('identity', 'readwrite');
        const store = tx.objectStore('identity'), read = store.get('id');
        let value: string;
        read.onsuccess = () => {
          value = read.result || crypto.randomUUID();
          if (!read.result) store.put(value, 'id');
        };
        tx.oncomplete = () => resolve(value);
        tx.onabort = () => reject(tx.error);
        db.close();
      };
    });
  } catch { id = crypto.randomUUID(); }
  try { localStorage.setItem(name, id); }
  catch { /* Storage disabled: the IndexedDB or in-memory ID still works for this window. */ }
  return id;
}

/** Only startup may hydrate. Later edits must present the version this window actually saw. */
export async function readJournal(): Promise<Row[]> {
  if (!(document.querySelector('meta[name="strata-token"]') || hostToken()) || !crypto.randomUUID) return [];
  let timeout: ReturnType<typeof setTimeout>;
  const load = async () => {
    headers = { 'x-strata-client': 'ui', 'x-strata-window': await profile() };
    enabled = true;
    const res = await fetch(path, { headers, cache: 'no-store', signal: AbortSignal.timeout(1000) });
    if (!res.ok) {
      if ([404, 405, 409].includes(res.status)) enabled = false;
      return [];
    }
    const data = await res.json().catch(() => null);
    if (!Array.isArray(data?.rows)) { enabled = false; return []; }
    return data.rows as Row[];
  };
  try {
    const rows = await Promise.race([load(), new Promise<Row[]>(resolve => { timeout = setTimeout(() => resolve([]), 1000); })]);
    for (const row of rows) {
      receipts.set(row.key, row.edited);
      latest.set(row.key, row);
    }
    return rows;
  } catch { return []; }
  finally { clearTimeout(timeout!); }
}

// Keep each unacknowledged operation idempotent, including its original base.
// Coalesce later edits behind it. Dropping a lost ack could invalidate every
// subsequent write, including a clear after Send.
async function commit(row: Row): Promise<void> {
  const { key, edited } = row;
  busy.add(key);
  let base = receipts.get(key) ?? 0;
  let delay = 750;
  while (enabled && latest.has(key) && Date.now() - edited <= 7 * 86400_000) {
    const body = JSON.stringify({ ...row, base });
    try {
      const res = await fetch(path, {
        method: 'PUT', headers: { ...headers, 'content-type': 'application/json' },
        body, keepalive: body.length < 16_000, signal: AbortSignal.timeout(4000),
      });
      if (res.ok) {
        const ack = await res.json().catch(() => null);
        if (ack?.edited === edited) {
          if (latest.has(key)) receipts.set(key, edited);
        } else enabled = false;
        break;
      }
      if ([404, 405].includes(res.status)) enabled = false;
      if (res.status === 409 && base && (await res.json().catch(() => null))?.code === 'stale-draft') {
        // Another window can prune this key. Only retry as a create if absent.
        const check = await fetch(path, { headers, cache: 'no-store', signal: AbortSignal.timeout(4000) });
        if (check.ok) {
          const rows = (await check.json().catch(() => null))?.rows;
          if (Array.isArray(rows) && !rows.some(r => r.key === key)) {
            base = 0;
            receipts.delete(key);
            continue;
          }
        }
      }
      if (res.status < 500) break;
    } catch { /* Retry a transient outage while this window has pending work. */ }
    await new Promise(resolve => setTimeout(resolve, delay));
    delay = Math.min(delay * 2, 30_000);
  }
  busy.delete(key);
  const queued = latest.get(key);
  if (enabled && queued && queued !== row) void commit(queued);
}

export function saveResumeRow(key: string, value: string, edited: number, observed = 0) {
  if (!enabled || latest.get(key)?.value === value || (!value && !latest.has(key) && !observed)) return;
  if (!latest.has(key) && observed) receipts.set(key, observed);
  const row = { key, value, edited: Math.max(edited, (latest.get(key)?.edited ?? 0) + 1) };
  latest.delete(key);
  latest.set(key, row);
  if (latest.size > 24 && key !== 'location') {
    const prefix = key.startsWith('strata.chat-draft.') ? 'strata.chat-draft.' : 'strata.unsent-files.';
    const saved = [...latest.keys()].filter(k => k.startsWith(prefix));
    for (const k of saved.slice(0, -24)) {
      latest.delete(k);
      receipts.delete(k);
    }
  }
  if (!busy.has(key)) void commit(row);
}

/** Test hook: forget in-memory acknowledgement state between scenarios. */
export function resetResumeJournalForTests() {
  receipts.clear(); latest.clear(); busy.clear(); enabled = false; headers = undefined;
}
