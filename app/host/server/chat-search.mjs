/**
 * Fast SQLite conversation history search (upstream v0.2.45 desktop intake).
 *
 * The chat files remain authoritative; this module maintains a bounded FTS5
 * trigram index of visible message text in the profile's history.sqlite WAL.
 * Trigram FTS5 narrows candidates in O(log n) including Japanese/CJK, while a
 * phrase verification pass produces an exact excerpt and never reports a false
 * positive. File bodies, tool arguments and attachment metadata are never indexed.
 */
import { createHash } from 'node:crypto';
import { validChatId } from './chat-store.mjs';

const MAX_QUERY = 200;
const MAX_RESULTS = 50;
const MAX_CANDIDATES = 600;
const MAX_MESSAGE_CHARS = 4000;
const MAX_MESSAGES_PER_CHAT = 4000;

const digest = text => createHash('sha256').update(text).digest('hex');

export function normalizeQuery(raw) {
  if (typeof raw !== 'string') return '';
  return raw.replace(/\s+/g, ' ').trim().slice(0, MAX_QUERY).toLowerCase();
}

function findMatch(text, query) {
  const lower = text.toLowerCase();
  const at = lower.indexOf(query);
  if (at >= 0) return { at, length: query.length };
  const parts = query.split(' ').filter(Boolean);
  if (parts.length < 2) return null;
  let first = -1;
  for (const part of parts) {
    const i = lower.indexOf(part);
    if (i < 0) return null;
    if (first < 0) first = i;
  }
  return { at: first, length: parts[0].length };
}

function excerpt(text, query) {
  const hit = findMatch(text, query);
  if (!hit) return '';
  const { at, length } = hit;
  const from = Math.max(0, at - 40);
  const to = Math.min(text.length, at + length + 80);
  return (from ? '…' : '') + text.slice(from, to).replace(/[\r\n\t]+/g, ' ') + (to < text.length ? '…' : '');
}

/** Replace one chat's index rows atomically. Returns true when the index changed. */
export function indexChat(historyDb, id, rawText) {
  if (!validChatId(id) || typeof rawText !== 'string') return false;
  const db = historyDb?.db;
  if (!db) return false;
  let envelope;
  try { envelope = JSON.parse(rawText); } catch { return false; }
  if (!envelope || typeof envelope !== 'object' || Array.isArray(envelope)) return false;
  const rev = Number.isInteger(envelope.rev) && envelope.rev >= 1 ? envelope.rev : 1;
  const session = envelope.session;
  if (!session || typeof session !== 'object' || Array.isArray(session)) return false;
  const sum = digest(rawText);
  const known = db.prepare('SELECT digest FROM chat_index WHERE id=?').get(id);
  if (known?.digest === sum) return false;
  const title = typeof session.title === 'string' ? session.title.slice(0, 200) : '';
  const messages = Array.isArray(session.messages) ? session.messages : [];
  db.exec('BEGIN IMMEDIATE');
  try {
    db.prepare('DELETE FROM chat_fts WHERE id=?').run(id);
    db.prepare('DELETE FROM chat_messages WHERE id=?').run(id);
    db.prepare('DELETE FROM chat_index WHERE id=?').run(id);
    db.prepare('INSERT INTO chat_index (id,rev,saved,title,updatedAt,digest) VALUES (?,?,?,?,?,?)')
      .run(id, rev, typeof envelope.savedAt === 'string' ? envelope.savedAt : null, title,
        typeof session.updatedAt === 'string' ? session.updatedAt : null, sum);
    const insertMessage = db.prepare('INSERT INTO chat_messages (id,seq,role,messageId,content) VALUES (?,?,?,?,?)');
    const insertFts = db.prepare('INSERT INTO chat_fts (id,seq,content) VALUES (?,?,?)');
    const cap = Math.min(messages.length, MAX_MESSAGES_PER_CHAT);
    for (let seq = 0; seq < cap; seq++) {
      const m = messages[seq];
      if (!m || typeof m !== 'object') continue;
      const content = typeof m.content === 'string' ? m.content.slice(0, MAX_MESSAGE_CHARS) : '';
      if (!content) continue;
      const role = typeof m.role === 'string' ? m.role.slice(0, 24) : '';
      const messageId = typeof m.id === 'string' ? m.id.slice(0, 128) : '';
      insertMessage.run(id, seq, role, messageId, content);
      insertFts.run(id, seq, content);
    }
    db.exec('COMMIT');
  } catch (e) { try { db.exec('ROLLBACK'); } catch { /* already rolled back */ } throw e; }
  return true;
}

/** Remove a chat from the index and mark its drafts for deletion. */
export function removeChatIndex(historyDb, id) {
  if (!validChatId(id)) return false;
  const db = historyDb?.db;
  if (!db) return false;
  db.exec('BEGIN IMMEDIATE');
  try {
    db.prepare('DELETE FROM chat_fts WHERE id=?').run(id);
    db.prepare('DELETE FROM chat_messages WHERE id=?').run(id);
    db.prepare('DELETE FROM chat_index WHERE id=?').run(id);
    historyDb.markDeleted(id);
    db.exec('COMMIT');
  } catch (e) { try { db.exec('ROLLBACK'); } catch { /* already rolled back */ } throw e; }
  return true;
}

/**
 * Bring the SQLite index up to date with the authoritative chat files.
 * Bounded by `limit` chats per call so a large history never blocks startup.
 */
export async function syncChatIndex(historyDb, chatStore, { limit = 500 } = {}) {
  const list = chatStore?.list?.()?.chats ?? [];
  const db = historyDb?.db;
  if (!db) return { indexed: 0, removed: 0, pending: 0 };
  const known = new Map(db.prepare('SELECT id,digest FROM chat_index').all().map(r => [r.id, r.digest]));
  let removed = 0, indexed = 0;
  for (const id of known.keys()) {
    if (!list.some(c => c.id === id)) { removeChatIndex(historyDb, id); removed++; }
  }
  const budget = Math.max(1, Math.min(2000, Number(limit) || 500));
  for (const entry of list) {
    if (!validChatId(entry?.id)) continue;
    if (known.has(entry.id)) continue;
    const raw = await chatStore.read?.(entry.id);
    if (raw === null || raw === undefined) continue;
    if (indexChat(historyDb, entry.id, raw)) indexed++;
    if (indexed + removed >= budget) break;
  }
  return { indexed, removed, pending: Math.max(0, list.length - known.size - indexed) };
}

/** Search indexed conversations for `raw`; returns one ranked excerpt per chat. */
export function searchChatIndex(historyDb, raw, { limit = MAX_RESULTS } = {}) {
  const query = normalizeQuery(raw);
  if (!query) return [];
  const db = historyDb?.db;
  if (!db) return [];
  const cap = Math.max(1, Math.min(MAX_RESULTS, Number(limit) || MAX_RESULTS));
  const parts = query.split(' ').filter(Boolean);
  // Longest >=3-char token drives the trigram FTS5 index (trigrams need 3 chars).
  const token = parts.slice().sort((a, b) => b.length - a.length).find(p => p.length >= 3);
  const rows = [];
  if (token) {
    const match = '"' + token.replaceAll('"', '""') + '"';
    for (const r of db.prepare(`SELECT id, seq, bm25(chat_fts) AS rank FROM chat_fts WHERE chat_fts MATCH ? ORDER BY rank LIMIT ?`).all(match, MAX_CANDIDATES)) {
      rows.push(r);
    }
  } else {
    // Short (1–2 char) queries fall back to a bounded LIKE scan of the indexed text.
    const part = parts.slice().sort((a, b) => b.length - a.length)[0] ?? query;
    for (const r of db.prepare(`SELECT id, seq, 0 AS rank FROM chat_messages WHERE instr(lower(content), ?) > 0 LIMIT ?`).all(part, MAX_CANDIDATES)) {
      rows.push(r);
    }
  }
  const getMessage = db.prepare('SELECT messageId,content FROM chat_messages WHERE id=? AND seq=?');
  const getTitle = db.prepare('SELECT title,updatedAt FROM chat_index WHERE id=?');
  const seen = new Set();
  const results = [];
  for (const row of rows) {
    if (seen.has(row.id)) continue;
    seen.add(row.id);
    const msg = getMessage.get(row.id, row.seq);
    if (!msg) continue;
    const sample = excerpt(msg.content, query);
    if (!sample) continue;
    const meta = getTitle.get(row.id);
    results.push({
      id: row.id,
      title: meta?.title ?? '',
      updatedAt: meta?.updatedAt ?? null,
      messageId: msg.messageId || null,
      seq: row.seq,
      excerpt: sample,
      rank: row.rank,
    });
    if (results.length >= cap) break;
  }
  // Newest conversations first among equally relevant hits.
  results.sort((a, b) => String(b.updatedAt ?? '').localeCompare(String(a.updatedAt ?? '')) || a.rank - b.rank);
  return results;
}
