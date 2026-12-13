/**
 * Files dropped on the app window (Linux and macOS).
 *
 * The page cannot read a dragged file there: WebKit gives it the drag events but no files. The app shell sees the drop with the real paths and
 * hands them to the host with its shell secret (POST /api/app/drop); the host reads the files and keeps them for a short time under
 * unguessable ids; the page asks for each id once (GET /api/app/drop/<id>) and attaches the files as if they had been dropped in a browser.
 * Only regular files up to MAX_BYTES, at most MAX_FILES per drop; folders and anything else are skipped.
 */
import { randomUUID } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { basename, extname, isAbsolute } from 'node:path';

export const MAX_FILES = 10, MAX_BYTES = 25 * 1024 * 1024, KEEP_MS = 2 * 60_000;
const MAX_HELD_FILES = 50;
const MAX_HELD_BYTES = 100 * 1024 * 1024;

const TYPES = Object.assign(Object.create(null), {
  png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp', bmp: 'image/bmp',
  txt: 'text/plain', md: 'text/markdown', markdown: 'text/markdown', csv: 'text/csv', json: 'application/json', log: 'text/plain',
  html: 'text/html', htm: 'text/html', xml: 'text/xml', yaml: 'text/yaml', yml: 'text/yaml', pdf: 'application/pdf',
});
export const typeOfName = name => TYPES[extname(String(name ?? '')).slice(1).toLowerCase()] ?? 'application/octet-stream';

export function createNativeDrops({ now = Date.now, read = readFile, info = stat } = {}) {
  const held = new Map();   // id -> { name, type, bytes, at }
  let heldBytes = 0;
  const dropEntry = (id, entry) => {
    held.delete(id);
    heldBytes = Math.max(0, heldBytes - (entry?.bytes?.length ?? 0));
  };
  const sweep = () => {
    const t = now();
    for (const [id, f] of held) if (t - f.at > KEEP_MS) dropEntry(id, f);
  };
  const evictFor = incomingBytes => {
    for (const [id, f] of held) {
      if (held.size < MAX_HELD_FILES && heldBytes + incomingBytes <= MAX_HELD_BYTES) break;
      dropEntry(id, f);
    }
  };
  return {
    /** Read the dropped paths; answer what the page may ask for: [{ id, name, type, size }]. */
    async add(paths) {
      sweep();
      const out = [];
      for (const raw of (Array.isArray(paths) ? paths : []).slice(0, MAX_FILES)) {
        const path = typeof raw === 'string' ? raw : '';
        if (!path || path.includes('\0') || !isAbsolute(path)) continue;
        try {
          const st = await info(path);
          if (!st.isFile() || st.size > MAX_BYTES) continue;
          const bytes = await read(path);
          if (!bytes || bytes.length > MAX_BYTES) continue;
          const id = randomUUID();
          const name = basename(path);
          const type = typeOfName(name);
          evictFor(bytes.length);
          held.set(id, { name, type, bytes, at: now() });
          heldBytes += bytes.length;
          out.push({ id, name, type, size: bytes.length });
        } catch { /* an unreadable file is skipped, the rest still arrive */ }
      }
      return out;
    },
    /** One use per id. */
    take(id) {
      sweep();
      const f = held.get(id);
      if (f) dropEntry(id, f);
      return f ?? null;
    },
  };
}
