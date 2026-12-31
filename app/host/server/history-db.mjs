/**
 * SQLite history database for the desktop app (upstream v0.2.45 intake).
 *
 * The chat files in <data>/chats remain authoritative. This WAL database holds two
 * derived/auxiliary sets that must survive a restart or a seamless update:
 *   - ui_resume: unsent composer drafts, attachment counts and the last open chat,
 *     keyed by a per-window profile so two windows cannot overwrite each other.
 *   - chat_index / chat_messages / chat_fts: a fast trigram FTS5 index over the
 *     visible text of saved conversations for search (no file bodies, tool args or
 *     attachment names ever enter the index).
 *
 * Everything is private (0600), bounded (aged resume rows are pruned) and deleted
 * with its chat: the `clear_chat_draft` trigger removes drafts when a chat id is
 * marked deleted, and the search index removes rows on save/delete/import.
 */
import { chmodSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { ChatStoreError } from './chat-store.mjs';

export const HISTORY_DB_NAME = 'history.sqlite';
const WEEK = 7 * 86400_000;

export const HISTORY_SCHEMA = `
  CREATE TABLE IF NOT EXISTS deleted (id TEXT COLLATE NOCASE PRIMARY KEY);
  CREATE TABLE IF NOT EXISTS ui_resume (
    profile TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, edited INTEGER NOT NULL,
    PRIMARY KEY (profile, key)
  );
  CREATE TRIGGER IF NOT EXISTS clear_chat_draft AFTER INSERT ON deleted BEGIN
    DELETE FROM ui_resume WHERE key = 'strata.chat-draft.' || NEW.id
      OR key = 'strata.unsent-files.' || NEW.id
      OR (key = 'location' AND value = NEW.id);
  END;
  CREATE TABLE IF NOT EXISTS chat_index (
    id TEXT PRIMARY KEY, rev INTEGER NOT NULL, saved TEXT, title TEXT NOT NULL,
    updatedAt TEXT, digest TEXT NOT NULL, sourceIdentity TEXT
  );
  CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT NOT NULL, seq INTEGER NOT NULL, role TEXT NOT NULL, messageId TEXT NOT NULL,
    content TEXT NOT NULL, PRIMARY KEY (id, seq)
  );
  CREATE VIRTUAL TABLE IF NOT EXISTS chat_fts USING fts5(
    id UNINDEXED, seq UNINDEXED, content, tokenize='trigram'
  );
`;

/** Open (or create) the profile's SQLite history database. */
export function openHistoryDb(dir, { now = () => Date.now() } = {}) {
  if (typeof dir !== 'string' || !dir.trim() || dir.includes('\0')) {
    throw new ChatStoreError('A valid chat store directory is required.', 500, 'bad-dir');
  }
  const path = join(dir, 'chats', HISTORY_DB_NAME);
  let db;
  try {
    mkdirSync(join(dir, 'chats'), { recursive: true, mode: 0o700 });
    db = new DatabaseSync(path);
    db.exec('PRAGMA journal_mode = WAL');
    db.exec('PRAGMA busy_timeout = 5000');
    db.exec('PRAGMA foreign_keys = ON');
    db.exec(HISTORY_SCHEMA);
    // Older versions indexed tool/system message bodies even though the
    // history search is for visible user/assistant text. Clean that derived
    // data once, including on existing profiles whose chat digest is unchanged.
    const version=db.prepare('PRAGMA user_version').get().user_version;
    if(version<2){
      db.exec(`BEGIN IMMEDIATE;
        DELETE FROM chat_fts WHERE EXISTS(
          SELECT 1 FROM chat_messages m WHERE m.id=chat_fts.id AND m.seq=chat_fts.seq AND m.role NOT IN ('user','assistant')
        );
        DELETE FROM chat_messages WHERE role NOT IN ('user','assistant');
        PRAGMA user_version=2;
        COMMIT;`);
    }
    if(version<3){
      if(!db.prepare('PRAGMA table_info(chat_index)').all().some(col=>col.name==='sourceIdentity'))
        db.exec('ALTER TABLE chat_index ADD COLUMN sourceIdentity TEXT');
      db.exec('PRAGMA user_version=3');
    }
    // SQL candidate admission must check all query terms before LIMIT.
    // Cache the split for successive rows of a search; each text is folded once.
    let previousQuery=null,terms=[];
    db.function('strata_contains',{deterministic:true},(content,query)=>{
      if(typeof content!=='string'||typeof query!=='string')return 0;
      if(query!==previousQuery){previousQuery=query;terms=query.split(' ').filter(Boolean);}
      const lower=content.toLowerCase();
      return terms.every(term=>lower.includes(term))?1:0;
    });
    try { chmodSync(path, 0o600); } catch { /* best effort on filesystems without POSIX modes */ }
  } catch (e) {
    try { db?.close(); } catch { /* ignore */ }
    throw new ChatStoreError(`Could not open the conversation history database: ${e.message}`, 500, 'history-db');
  }
  const markDeleted = id => db.prepare('INSERT OR IGNORE INTO deleted (id) VALUES (?)').run(id);
  const isDeleted = id => !!db.prepare('SELECT 1 FROM deleted WHERE id=?').get(id);
  const purge = () => db.prepare('DELETE FROM ui_resume WHERE edited < ?').run(now() - WEEK);
  const close = () => { try { db.close(); } catch { /* already closed */ } };
  return { db, path, close, markDeleted, isDeleted, purge };
}
