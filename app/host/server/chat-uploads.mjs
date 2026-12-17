/**
 * Files and pictures dropped or pasted into a chat.
 *
 * `POST /api/chat/upload?sessionId=&name=` takes the bytes in any of three forms: multipart/form-data (one or more files), a JSON body
 * { name, dataUrl } (a pasted or read picture), or the raw bytes with the file's type. A picture is kept as an upload the next message
 * can name (imageIds) and is shown again by its id; any other file is saved inside the chat's folder under .strata/attachments and named
 * in the next message (@path), so the assistant reads it. Nothing is ever written outside those two places.
 */

import { randomUUID } from 'node:crypto';
import { existsSync, lstatSync, mkdirSync, readFileSync, readdirSync, realpathSync, renameSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { basename, extname, join, sep } from 'node:path';

export const IMAGE_TYPES = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp' };
export const MAX_UPLOAD_BYTES = 12 * 1024 * 1024;
export const MAX_IMAGE_BYTES = 6 * 1024 * 1024;
export const MAX_IMAGES = 4;

const safeName = name => String(name ?? 'file').replace(/[\\/:*?"<>|\x00-\x1f]/g, '_').replace(/^\.+/, '').slice(0, 120) || 'file';
const SAFE_ID_RE = /^[A-Za-z0-9_-]{1,128}$/;
const PNG_MAGIC = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
const JPEG_MAGIC = Buffer.from([255, 216, 255]);
let atomicSeq = 0;

function atomicWriteSync(filePath, content) {
  const tmp = `${filePath}.tmp-${process.pid}-${++atomicSeq}`;
  try {
    writeFileSync(tmp, content);
    renameSync(tmp, filePath);
  } catch (err) {
    try { rmSync(tmp, { force: true }); } catch { /* ignore cleanup error */ }
    throw err;
  }
}

/** The files of a multipart/form-data body: [{ name, type, bytes }]. */
export function parseMultipart(body, contentType, maxFiles = 10) {
  const m = /boundary=(?:"([^"]+)"|([^;]+))/i.exec(String(contentType ?? ''));
  const rawBoundary = (m?.[1] ?? m?.[2] ?? '').trim();
  if (!rawBoundary) throw new Error('This upload is not readable. Try again.');
  const buf = Buffer.isBuffer(body) ? body : Buffer.from(body ?? '');
  const boundary = Buffer.from('--' + rawBoundary);
  const files = [];
  let at = buf.indexOf(boundary);
  while (at >= 0) {
    const next = buf.indexOf(boundary, at + boundary.length);
    if (next < 0) break;
    let part = buf.subarray(at + boundary.length, next);
    if (part.subarray(0, 2).toString() === '\r\n') part = part.subarray(2);
    const head = part.indexOf('\r\n\r\n');
    if (head > 0) {
      const headers = part.subarray(0, head).toString('utf8');
      let data = part.subarray(head + 4);
      if (data.subarray(-2).toString() === '\r\n') data = data.subarray(0, -2);
      const file = /filename="([^"]*)"/i.exec(headers);
      if (file) {
        if (files.length >= maxFiles) throw new Error('Drop up to ten files at a time.');
        files.push({ name: file[1] || 'file', type: (/content-type:\s*([^\r\n;]+)/i.exec(headers)?.[1] ?? 'application/octet-stream').trim().toLowerCase(), bytes: Buffer.from(data) });
      }
    }
    at = next;
  }
  if (!files.length) throw new Error('No file was in this upload.');
  return files;
}

const typeFromBytes = b => (b.length >= 8 && b.subarray(0, 8).equals(PNG_MAGIC) ? 'image/png' : b.length >= 3 && b.subarray(0, 3).equals(JPEG_MAGIC) ? 'image/jpeg' : b.length >= 12 && b.subarray(0, 4).toString() === 'RIFF' && b.subarray(8, 12).toString() === 'WEBP' ? 'image/webp' : null);

export function createUploads({ dir, folderOf, attachments }) {
  mkdirSync(dir, { recursive: true });
  const index = new Map();   // id -> { id, chatId, name, type, size, file }
  const metaFile = id => join(dir, id + '.json');
  const load = id => {
    if (!SAFE_ID_RE.test(id)) return null;
    if (index.has(id)) return index.get(id);
    try {
      const m = JSON.parse(readFileSync(metaFile(id), 'utf8'));
      if (!m || typeof m !== 'object' || Array.isArray(m)) return null;
      index.set(id, m); return m;
    } catch { return null; }
  };

  /** Store one file; returns what the page needs to show it. */
  function saveOne(chatId, f) {
    const bytes = Buffer.isBuffer(f.bytes) ? f.bytes : Buffer.from(f.bytes ?? '');
    if (bytes.length > MAX_UPLOAD_BYTES) throw Object.assign(new Error(`"${safeName(f.name)}" is bigger than ${MAX_UPLOAD_BYTES / 1024 / 1024} MB.`), { code: 'too-big' });
    // A picture is recognised by its first bytes, not by the name or the type the sender claimed.
    const real = typeFromBytes(bytes);
    if (real) {
      if (bytes.length > MAX_IMAGE_BYTES) throw Object.assign(new Error(`The picture "${safeName(f.name)}" is bigger than ${MAX_IMAGE_BYTES / 1024 / 1024} MB. Choose a smaller one.`), { code: 'too-big' });
      const id = randomUUID();
      const file = join(dir, id + '.' + IMAGE_TYPES[real]);
      atomicWriteSync(file, bytes);
      const meta = { id, chatId, name: safeName(f.name), type: real, size: bytes.length, file, kind: 'image' };
      try {
        atomicWriteSync(metaFile(id), JSON.stringify(meta));
      } catch (err) {
        try { rmSync(file, { force: true }); } catch { /* ignore cleanup error */ }
        throw err;
      }
      index.set(id, meta);
      return { id, kind: 'image', name: meta.name, type: real, size: meta.size, url: `/api/chat/upload/${id}` };
    }
    if (/^image\//i.test(f.type)) throw Object.assign(new Error(`"${safeName(f.name)}" is a picture type the model cannot read. Use PNG, JPEG or WebP.`), { code: 'bad-image' });
    const root = folderOf(chatId);
    if (typeof root !== 'string' || !root || root.includes('\0')) throw Object.assign(new Error('Attachment folder is outside this chat workspace.'), { code: 'outside' });
    const target = join(root, '.strata', 'attachments');
    mkdirSync(target, { recursive: true });
    const realRoot = realpathSync(root);
    const realTarget = realpathSync(target);
    const rootPrefix = realRoot.endsWith(sep) ? realRoot : realRoot + sep;
    if (realTarget !== realRoot && !realTarget.startsWith(rootPrefix)) throw Object.assign(new Error('Attachment folder is outside this chat workspace.'), { code: 'outside' });
    const baseSafe = safeName(f.name);
    const ext = extname(baseSafe);
    const stem = basename(baseSafe, ext) || 'file';
    let name = baseSafe, n = 1;
    while (existsSync(join(realTarget, name))) name = safeName(`${stem.slice(0, 100)}-${++n}${ext}`);
    const path = join(realTarget, name);
    atomicWriteSync(path, bytes);
    attachments.add(chatId, path);
    return { id: null, kind: 'file', name, type: f.type, size: bytes.length, path, attached: true };
  }

  return {
    /** Accept a request body in any of the three forms. */
    accept(chatId, { body, contentType, name }) {
      const ct = String(contentType ?? '');
      let files;
      if (/^multipart\/form-data/i.test(ct)) files = parseMultipart(body, ct);
      else if (/^application\/json/i.test(ct)) {
        let j;
        try {
          const rawJson = Buffer.isBuffer(body) ? body.toString('utf8') : String(body ?? '');
          j = JSON.parse(rawJson || '{}');
        } catch {
          throw new Error('This upload is not readable. Try again.');
        }
        if (!j || typeof j !== 'object') throw new Error('This upload is not readable. Try again.');
        const list = Array.isArray(j.files) ? j.files : [j];
        if (list.length > 10) throw new Error('Drop up to ten files at a time.');
        files = list.map(x => {
          if (!x || typeof x !== 'object') throw new Error('A picture must be sent as a data address (data:image/png;base64,...).');
          const m = /^data:([^;,]+);base64,([A-Za-z0-9+/=]+)$/.exec(String(x.dataUrl ?? x.url ?? ''));
          if (!m) throw new Error('A picture must be sent as a data address (data:image/png;base64,...).');
          return { name: x.name ?? 'Picture', type: m[1], bytes: Buffer.from(m[2], 'base64') };
        });
      } else files = [{ name: name ?? 'file', type: ct || 'application/octet-stream', bytes: Buffer.isBuffer(body) ? body : Buffer.from(body ?? '') }];
      if (files.length > 10) throw new Error('Drop up to ten files at a time.');
      return files.map(f => saveOne(chatId, f));
    },
    /** The picture of an upload as { bytes, type, name }, for the page and for the model. */
    image(id) {
      if (typeof id !== 'string' || !id) return null;
      const m = load(id);
      if (!m || m.kind !== 'image' || typeof m.file !== 'string' || m.file.includes('\0')) return null;
      try {
        const realDir = realpathSync(dir);
        const realFile = realpathSync(m.file);
        const dirPrefix = realDir.endsWith(sep) ? realDir : realDir + sep;
        if (!realFile.startsWith(dirPrefix) || !lstatSync(realFile).isFile()) return null;
        return { bytes: readFileSync(realFile), type: m.type, name: m.name, chatId: m.chatId };
      } catch { return null; }
    },
    /** The pictures a message names (imageIds), as data addresses the engine and the agent take. */
    dataUrls(chatId, ids) {
      const list = Array.isArray(ids) ? ids : [];
      if (list.length > MAX_IMAGES) throw new Error(`Attach up to ${MAX_IMAGES} pictures per message.`);
      return list.map(id => {
        const img = this.image(id);
        if (!img || (img.chatId && chatId && img.chatId !== chatId)) throw new Error('A picture is no longer available. Attach it again.');
        return { url: `data:${img.type};base64,${img.bytes.toString('base64')}`, name: img.name };
      });
    },
    /** Remove uploads older than a day (the folder never grows without end). */
    sweep(maxAgeMs = 24 * 3600_000) {
      const ttlMs = Number.isFinite(maxAgeMs) ? maxAgeMs : 24 * 3600_000;
      const now = Date.now();
      let removed = 0;
      for (const f of readdirSync(dir)) {
        const p = join(dir, f);
        try {
          const st = lstatSync(p);
          if (st.isFile() && now - st.mtimeMs > ttlMs) {
            unlinkSync(p);
            const dot = f.lastIndexOf('.');
            if (dot > 0) index.delete(f.slice(0, dot));
            removed += 1;
          }
        } catch { /* gone already */ }
      }
      return removed;
    },
  };
}
