/**
 * The chats, saved by the host as files (owner decision 11-04: the browser's 5 MB storage limit is gone).
 *
 *   <data folder>/chats/index.json         { v: 1, chats: [{ id, rev, createdAt, updatedAt, bytes, title }] }
 *   <data folder>/chats/<id>.json          { "v": 1, "rev": N, "savedAt": ISO, "session": { ...the chat exactly as the page sent it... } }
 *   <data folder>/chats/conflicts/         the version a later save displaced when two windows saved the same chat from an older copy
 *
 * - One file per chat. A save writes a temporary file next to it, flushes it and renames it over the chat: a crash or a full disk
 *   in the middle leaves the older file whole. Temporary files left by a crash are removed at the next start.
 * - `rev` counts the saves of a chat. A save that names a `baseRev` older than the stored one (a second window saved first) is still
 *   written, but the version it displaces is kept in conflicts/ first, so nothing is lost.
 * - The index is a derived list. At start it is rebuilt from the chat files, which own their revisions even if the last index write
 *   failed; a file that cannot be read is reported and left exactly as it is.
 * - Nothing is cut: the chat is stored byte for byte as received (a text splice, no re-serialising).
 * - Owner-only: the folder is created private (POSIX 0700 and files 0600; on Windows the folder gets a protected ACL that its files
 *   inherit), the same level as the rest of the profile.
 */
import { mkdirSync, readdirSync, readFileSync, lstatSync, unlinkSync } from 'node:fs';
import { open, readFile, rename, unlink, mkdir, copyFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { sameInterruptedSnapshot } from './interrupted-snapshot.mjs';

export const CHAT_FORMAT = 1;
const ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/;
const RESERVED = /^(con|prn|aux|nul|com\d|lpt\d|index|import|conflicts)(\.|$)/i;
const KEEP_CONFLICTS = 5;
let tempSequence=0;
const activeTemps=new Set();

export class ChatStoreError extends Error {
  constructor(message, status, code) { super(message); this.status = status; this.code = code; }
}

/** The disk operations, replaceable in tests to make a disk full, a permission failure or a crash in the middle of a write. */
export const realIo = {
  async writeFile(path, text, { sync = true } = {}) {
    const handle = await open(path, 'wx', 0o600);
    try { await handle.writeFile(text, 'utf8'); if (sync !== false) await handle.sync(); } finally { await handle.close(); }
  },
  rename, unlink, copyFile, readFile, readdir, mkdir,
};

export const validChatId = id => typeof id === 'string' && ID.test(id) && !RESERVED.test(id);

/** Map a failed disk operation to what the page is told: a full disk and a refused write are different words for the same "not saved". */
export function storeFailure(error) {
  if (error instanceof ChatStoreError) return error;
  const code = error?.code;
  if (code === 'ENOSPC' || code === 'EDQUOT' || code === 'EFBIG') return new ChatStoreError('The disk is full.', 507, 'disk-full');
  if (code === 'EACCES' || code === 'EPERM' || code === 'EROFS') return new ChatStoreError('Strata may not write its chat folder.', 403, 'permission');
  return new ChatStoreError(error?.message ?? 'The chat could not be written.', 500, code ?? 'write-failed');
}

export function createChatStore(opts = {}) {
  const { dir, io = realIo, privateDir = () => {}, now = () => new Date() } = opts && typeof opts === 'object' ? opts : {};
  if (typeof dir !== 'string' || !dir.trim() || dir.includes('\0')) {
    throw new ChatStoreError('A valid chat store directory is required.', 500, 'bad-dir');
  }
  const root = join(dir, 'chats');
  const conflictsDir = join(root, 'conflicts');
  try { mkdirSync(root, { recursive: true, mode: 0o700 }); } catch (e) { throw storeFailure(e); }
  try { privateDir(root); } catch { /* the folder is inside the profile; the tighter ACL is best effort */ }
  let index = new Map();   // id -> entry
  let indexDirty = false;
  const damaged = new Set();
  const newer = new Set();   // chats saved by a newer Strata (format above CHAT_FORMAT): listed, never deleted or overwritten (#5421 review)
  const NEWER_TEXT = 'This chat was saved by a newer version of Strata. Update Strata to open it.';

  const fileOf = id => join(root, `${id}.json`);
  const bytesOf = text => Buffer.byteLength(text, 'utf8');
  const stamp = id => {
    const st=lstatSync(fileOf(id),{bigint:true});
    if(!st.isFile())throw new Error('Not a regular chat file.');
    return [st.dev,st.ino,st.size,st.mtimeNs,st.ctimeNs].map(String).join(':');
  };
  const textOrNull=v=>typeof v==='string'?v:null;
  const entryOf = (id, rev, session, bytes, identity) => ({ id, rev, createdAt: textOrNull(session?.createdAt), updatedAt: textOrNull(session?.updatedAt), bytes, title: typeof session?.title === 'string' ? session.title.slice(0, 200) : '', identity });

  // A chain, so saves of one host never overlap: the file, the index and the conflicts folder change one save at a time.
  let chain = Promise.resolve();
  const queue = work => { const run = chain.then(work, work); chain = run.catch(() => {}); return run; };

  function loadSync() {
    // Temporary files from a write that never finished. Another host can
    // open the same profile during a save, so leave a live writer alone.
    const alive=pid=>{try{process.kill(pid,0);return true;}catch(err){return err?.code!=='ESRCH';}};
    let names = [];
    try { names = readdirSync(root); } catch { /* empty */ }
    for (const name of names) { const m=name.match(/\.tmp-(\d+)-\d+$/);if(m){const file=join(root,name),pid=Number(m[1]);if(pid===process.pid?!activeTemps.has(file):!alive(pid))try{unlinkSync(file);}catch{/* left */}} }
    const files = names.filter(n => n.endsWith('.json') && n !== 'index.json' && !/\.tmp-/.test(n)).map(n => n.slice(0, -5)).filter(validChatId);
    const map = new Map();
    // A chat rename can succeed before its index write fails or the host exits. Even a valid index can be behind for an existing id:
    // recover from the chat envelope so the next save cannot reuse a revision or miss an older window's conflict. Such a chat file is
    // never older than the index (the index is written after the chat), so an index entry is still used for a file that is older than
    // the index and has the size the index recorded: a start reads only the chats saved since (#5359 review: no full read of a large history).
    let saved = null;
    try {
      const path = join(root, 'index.json');
      const parsed = JSON.parse(readFileSync(path, 'utf8'));
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed) && parsed.v === CHAT_FORMAT && Array.isArray(parsed.chats)) {
        saved = new Map(parsed.chats.filter(e => e && typeof e === 'object' && !Array.isArray(e) && validChatId(e.id) && Number.isInteger(e.rev) && e.rev >= 1 && Number.isFinite(e.bytes) && e.bytes >= 0).map(e => [e.id, e]));

      }
    } catch { /* every chat is read below */ }
    for (const id of files) {
      const known = saved?.get(id);
      try {
        const identity=stamp(id);
        if(known?.identity===identity){map.set(id,{...known,createdAt:textOrNull(known.createdAt),updatedAt:textOrNull(known.updatedAt),title:typeof known.title==='string'?known.title.slice(0,200):''});continue;}
        const raw = readFileSync(fileOf(id), 'utf8');
        if(stamp(id)!==identity)throw new Error('Chat changed during index read.');
        const parsed = JSON.parse(raw);
        if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new Error('not a chat file');
        // A chat saved by a newer Strata (a higher format) is not damaged: it is kept apart, never offered for deletion, never overwritten.
        if (Number.isInteger(parsed.v) && parsed.v > CHAT_FORMAT) { newer.add(id); continue; }
        if (parsed.v !== CHAT_FORMAT || !parsed.session || typeof parsed.session !== 'object' || Array.isArray(parsed.session) || parsed.session.id !== id) throw new Error('not a chat file');
        const rev = Number.isInteger(parsed.rev) && parsed.rev >= 1 ? parsed.rev : 1;
        map.set(id, entryOf(id, rev, parsed.session, bytesOf(raw),identity));
      } catch { damaged.add(id); }
    }
    index = map;
  }
  loadSync();

  async function writeAtomic(path, text, { sync = true } = {}) {
    const temp = `${path}.tmp-${process.pid}-${++tempSequence}`;
    activeTemps.add(temp);
    try {
      await io.writeFile(temp, text, { sync });
      for (let attempt = 0; ; attempt++) {
        try { await io.rename(temp, path); break; }
        catch (e) { if (attempt >= 5 || !['EPERM', 'EBUSY', 'EACCES'].includes(e?.code)) throw e; await new Promise(r => { const t = setTimeout(r, 40 * (attempt + 1)); t.unref?.(); }); }   // an antivirus scan holds the file for a moment on Windows
      }
    } catch (e) {
      if(e?.code!=='EEXIST')try { await io.unlink(temp); } catch { /* nothing to remove */ }
      throw e;
    } finally {activeTemps.delete(temp);}
  }

  async function writeIndex() {
    indexDirty = false;
    const list = [...index.values()];
    try { await writeAtomic(join(root, 'index.json'), JSON.stringify({ v: CHAT_FORMAT, savedAt: now().toISOString(), chats: list }), { sync: true }); }
    catch { indexDirty = true; /* only a list: it is rebuilt from the files when it does not match */ }
  }

  async function keepDisplaced(id, rev) {
    try {
      await io.mkdir(conflictsDir, { recursive: true, mode: 0o700 });
      await io.copyFile(fileOf(id), join(conflictsDir, `${id}.rev${rev}.json`));
      const prefix = `${id}.rev`;
      const mine = (await io.readdir(conflictsDir))
        .filter(n => n.startsWith(prefix) && /^\d+\.json$/.test(n.slice(prefix.length)))
        .sort((a, b) => Number(a.slice(prefix.length, -5)) - Number(b.slice(prefix.length, -5)));
      for (const old of mine.slice(0, Math.max(0, mine.length - KEEP_CONFLICTS))) { try { await io.unlink(join(conflictsDir, old)); } catch { /* left */ } }
    } catch (e) {
      throw storeFailure(e);   // not saved rather than saved over the only copy of the other window's work
    }
  }

  return {
    root,
    /** The chats, newest first. */
    list() {
      const chats = [...index.values()].sort((a, b) => String(b.createdAt ?? '').localeCompare(String(a.createdAt ?? '')) || a.id.localeCompare(b.id)).map(({identity,...entry})=>entry);
      return { v: CHAT_FORMAT, chats, damaged: [...damaged], newer: [...newer] };
    },
    has: id => index.has(id),
    rev: id => index.get(id)?.rev ?? 0,
    identity: id => index.get(id)?.identity ?? null,
    /** The stored file text of a chat ({"v","rev","savedAt","session"}), or null. */
    async read(id) {
      if (!validChatId(id) || !index.has(id)) return null;
      try { return await io.readFile(fileOf(id), 'utf8'); }
      catch (e) { if (e?.code === 'ENOENT') { index.delete(id); indexDirty = true; return null; } throw storeFailure(e); }
    },
    /**
     * Save one chat. `sessionText` is the chat's JSON as the page wrote it. Resolves { id, rev, bytes, conflict }.
     * Rejects with a ChatStoreError (status 400 for a chat that is not a chat, 507 disk full, 403 refused, 500 other): nothing was changed.
     */
    save(id, sessionText, { baseRev = null, durable = true, onlyIfAbsent=false,returnIndexText=false } = {}) {
      if (!validChatId(id)) return Promise.reject(new ChatStoreError('That is not a chat id.', 400, 'bad-id'));
      if (newer.has(id)) return Promise.reject(new ChatStoreError(NEWER_TEXT, 409, 'newer-format'));
      if (typeof sessionText !== 'string') return Promise.reject(new ChatStoreError('The chat must be JSON.', 400, 'bad-json'));
      let session;
      try { session = JSON.parse(sessionText); } catch { return Promise.reject(new ChatStoreError('The chat must be JSON.', 400, 'bad-json')); }
      if (!session || typeof session !== 'object' || Array.isArray(session) || session.id !== id) return Promise.reject(new ChatStoreError('The chat does not match its id.', 400, 'bad-chat'));
      const body = sessionText.trim();
      return queue(async () => {
        const current = index.get(id);
        if(onlyIfAbsent&&current)return {id,skipped:true};
        const rev = (current?.rev ?? 0) + 1;
        let conflict = false;
        if (current && baseRev !== null && Number(baseRev) !== current.rev) {
          // X15: a generating host copy displaced by the same request's interrupted local copy is one chat, not a conflict.
          let sameInterrupted = false;
          if (typeof io.readFile === 'function') {
            let displacedText;
            try { displacedText = await io.readFile(fileOf(id), 'utf8'); }
            catch (e) { if (e?.code !== 'ENOENT') throw storeFailure(e); }
            if (displacedText) {
              try { sameInterrupted = sameInterruptedSnapshot(JSON.parse(displacedText).session, session); }
              catch { /* damaged displaced file: keep it as a conflict */ }
            }
          }
          if (!sameInterrupted) { conflict = true; await keepDisplaced(id, current.rev); }
        }
        const text = `{"v":${CHAT_FORMAT},"rev":${rev},"savedAt":${JSON.stringify(now().toISOString())},"session":${body}}`;
        const sync = durable !== false;
        try { await writeAtomic(fileOf(id), text, { sync }); } catch (e) { throw storeFailure(e); }
        const bytes = bytesOf(text);
        let identity;try{identity=stamp(id);}catch{}
        index.set(id, entryOf(id, rev, session, bytes,identity));
        damaged.delete(id);
        // Periodic streaming checkpoints skip fsync and defer index.json rewrites when the chat is already indexed (#7435).
        if (!sync && current) indexDirty = true;
        else await writeIndex();
        const result={ id, rev, bytes, conflict };
        if(returnIndexText)Object.defineProperty(result,'indexText',{value:text,enumerable:false});
        return result;
      });
    },
    /** Delete a chat (the person deleted it). A chat that is not there is already gone. */
    remove(id) {
      if (!validChatId(id)) return Promise.reject(new ChatStoreError('That is not a chat id.', 400, 'bad-id'));
      if (newer.has(id)) return Promise.reject(new ChatStoreError(NEWER_TEXT, 409, 'newer-format'));
      return queue(async () => {
        try { await io.unlink(fileOf(id)); } catch (e) { if (e?.code !== 'ENOENT') throw storeFailure(e); }
        try {
          const prefix = `${id}.rev`;
          const conflictNames = await io.readdir(conflictsDir);
          for (const name of conflictNames) {
            if (name.startsWith(prefix) && /^\d+\.json$/.test(name.slice(prefix.length))) {
              try { await io.unlink(join(conflictsDir, name)); } catch { /* already gone */ }
            }
          }
        } catch (e) {
          if (e?.code !== 'ENOENT') { /* best effort cleanup */ }
        }
        const had = index.delete(id);
        // A chat the start-up read could not parse is in `damaged`, never in `index`: its file is now gone,
        // so the list must forget it too, or the page keeps showing an id with nothing behind it (#5421).
        const hadDamaged=damaged.delete(id);
        if(had||hadDamaged||indexDirty)await writeIndex();
        return { id, removed: had };
      });
    },
    /** Chats from the browser's old storage: every one the host does not have yet is saved; the ones it has are left alone. */
    async importMany(sessions) {
      const imported = [], skipped = [], failed = [];
      for (const session of Array.isArray(sessions) ? sessions : []) {
        const id = session?.id;
        if (!validChatId(id)) { failed.push({ id: String(id ?? ''), error: 'not a chat id' }); continue; }
        if (index.has(id)) { skipped.push(id); continue; }
        try { const result=await this.save(id, JSON.stringify(session),{onlyIfAbsent:true}); (result.skipped?skipped:imported).push(id); }
        catch (e) { failed.push({ id, error: e.message, code: e.code }); if (e.code === 'disk-full') break; }
      }
      return { imported, skipped, failed };
    },
    /** Persist any deferred index metadata updates before shutdown. */
    flushIndex: () => queue(async () => { if (indexDirty) await writeIndex(); }),
    /** Wait until every save queued so far is on disk (tests, shutdown). */
    idle: () => chain,
  };
}

/**
 * Drain any in-flight HTTP chat saves and then wait for chatStore's write queue to flush to disk,
 * bounded by `timeoutMs` so host shutdown never drops the last edit or hangs indefinitely (#6661).
 */
export async function drainChatStore(chatStore, opts) {
  const { inFlight = [], timeoutMs = 5000 } = opts && typeof opts === 'object' ? opts : {};
  const limit = Number.isFinite(timeoutMs) && timeoutMs > 0 ? Math.floor(timeoutMs) : 5000;
  let timer;
  const wait = (async () => {
    const active = inFlight && typeof inFlight[Symbol.iterator] === 'function' ? [...inFlight] : [];
    if (active.length) await Promise.allSettled(active);
    if (chatStore && typeof chatStore.flushIndex === 'function') await chatStore.flushIndex();
    if (chatStore && typeof chatStore.idle === 'function') await chatStore.idle();
    return true;
  })();
  wait.catch(() => {});
  const timedOut = new Promise(resolve => {
    timer = setTimeout(() => resolve(false), limit);
    timer.unref?.();
  });
  try {
    const drained = await Promise.race([wait, timedOut]);
    return { drained };
  } finally {
    clearTimeout(timer);
  }
}
