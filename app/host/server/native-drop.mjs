/**
 * Files dropped on the app window (Linux and macOS).
 *
 * The page cannot read a dragged file there: WebKit gives it the drag events but no files. The app shell sees the drop with the real paths and
 * hands them to the host with its shell secret (POST /api/app/drop); the host reads the files and keeps them for a short time under
 * unguessable ids; the page asks for each id once (GET /api/app/drop/<id>) and attaches the files as if they had been dropped in a browser.
 * Only regular files up to MAX_BYTES, at most MAX_FILES per drop; folders and anything else are skipped.
 * Multi-GiB local model files (.gguf, .strata, .mix) are classified by path without reading bytes into RAM.
 */
import { randomUUID } from 'node:crypto';
import { readFile, stat } from 'node:fs/promises';
import { basename, extname, isAbsolute } from 'node:path';

export const MAX_FILES = 10, MAX_BYTES = 25 * 1024 * 1024, KEEP_MS = 2 * 60_000;
const MAX_HELD_FILES = 50;
const MAX_HELD_BYTES = 100 * 1024 * 1024;

export const LOCAL_MODEL_EXTS = new Set(['.gguf', '.strata', '.mix', '.mix1']);

function isValidAbsolutePath(filePath) {
  if (typeof filePath !== 'string' || !filePath || filePath.includes('\0')) return false;
  return isAbsolute(filePath) || /^[A-Za-z]:[\\/]/.test(filePath);
}

function droppedFileName(filePath) {
  const parts = filePath.split(/[\\/]/).filter(Boolean);
  return parts.length ? parts[parts.length - 1] : basename(filePath);
}

/** True for absolute, valid paths ending in .gguf, .strata, or .mix (case-insensitive, no null bytes). */
export function isLocalModelPath(filePath) {
  if (!isValidAbsolutePath(filePath)) return false;
  return LOCAL_MODEL_EXTS.has(extname(filePath).toLowerCase());
}

/** Synchronously extract local model descriptors [{ path, name, ext }] without reading model bytes into RAM. */
export function extractDroppedModelPaths(paths) {
  const out = [];
  const seen = new Set();
  for (const raw of (Array.isArray(paths) ? paths : []).slice(0, MAX_FILES)) {
    if (!isLocalModelPath(raw) || seen.has(raw)) continue;
    seen.add(raw);
    out.push({ path: raw, name: droppedFileName(raw), ext: extname(raw).toLowerCase() });
  }
  return out;
}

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
    /** Separate dropped paths into local model descriptors (never read into RAM) and regular attachment paths. */
    classify(paths) {
      const modelPaths = [];
      const attachmentPaths = [];
      const seenModels = new Set();
      for (const raw of (Array.isArray(paths) ? paths : []).slice(0, MAX_FILES)) {
        const path = typeof raw === 'string' ? raw : '';
        if (!isValidAbsolutePath(path)) continue;
        if (isLocalModelPath(path)) {
          if (!seenModels.has(path)) {
            seenModels.add(path);
            modelPaths.push({ path, name: droppedFileName(path), ext: extname(path).toLowerCase() });
          }
        } else {
          attachmentPaths.push(path);
        }
      }
      return { modelPaths, attachmentPaths };
    },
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
