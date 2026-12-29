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
  PRAGMA user_version = 1;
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
    updatedAt TEXT, digest TEXT NOT NULL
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
