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
export function indexChat(historyDb, id, rawText, {authoritative=false,sourceIdentity=null}={}) {
  if (!validChatId(id) || typeof rawText !== 'string') return false;
  const db = historyDb?.db;
  if (!db) return false;
  const sum = digest(rawText);
  const known = db.prepare('SELECT digest,rev,sourceIdentity FROM chat_index WHERE id=?').get(id);
  if(known?.digest === sum){
    if(sourceIdentity!==null&&known.sourceIdentity!==sourceIdentity){
      db.prepare('UPDATE chat_index SET sourceIdentity=? WHERE id=?').run(sourceIdentity,id);
      return true;
    }
    return false;
  }
  let envelope;
  try { envelope = JSON.parse(rawText); } catch { return false; }
  if (!envelope || typeof envelope !== 'object' || Array.isArray(envelope) || envelope.v!==1) return false;
  const rev = Number.isSafeInteger(envelope.rev) && envelope.rev >= 1 ? envelope.rev : 1;
  const session = envelope.session;
  if (!session || typeof session !== 'object' || Array.isArray(session) || session.id!==id) return false;
  // Delayed reads from an older save must not replace the newly indexed
  // revision. Startup repair can explicitly index the current disk version.
  if(!authoritative&&known&&known.rev>rev)return false;
  const title = typeof session.title === 'string' ? session.title.slice(0, 200) : '';
  const messages = Array.isArray(session.messages) ? session.messages : [];

  db.exec('BEGIN IMMEDIATE');
  try {
    const old=new Map(db.prepare('SELECT seq,role,messageId,content FROM chat_messages WHERE id=?').all(id).map(row=>[row.seq,row]));
    const insertMessage = db.prepare('INSERT INTO chat_messages (id,seq,role,messageId,content) VALUES (?,?,?,?,?) ON CONFLICT(id,seq) DO UPDATE SET role=excluded.role,messageId=excluded.messageId,content=excluded.content');
    const insertFts = db.prepare('INSERT INTO chat_fts (id,seq,content) VALUES (?,?,?)');
    let removeFts=null,ftsRows=null;
    const eraseFts=seq=>{
      // One scan only when an existing message changed or disappeared.
      // Delete by rowid, not by scanning the unindexed id/seq for each row.
      if(!ftsRows){
        ftsRows=new Map();
        for(const {seq,rowid} of db.prepare('SELECT seq,rowid FROM chat_fts WHERE id=?').all(id)){
          const k=Number(seq);let rows=ftsRows.get(k);if(!rows)ftsRows.set(k,rows=[]);rows.push(rowid);
        }
        removeFts=db.prepare('DELETE FROM chat_fts WHERE rowid=?');
      }
      for(const rowid of ftsRows.get(seq)??[])removeFts.run(rowid);
    };
    const cap = Math.min(messages.length, MAX_MESSAGES_PER_CHAT);
    for (let seq = 0; seq < cap; seq++) {
      const m = messages[seq];
      if (!m || typeof m !== 'object' || !['user','assistant'].includes(m.role)) continue;
      const content = typeof m.content === 'string' ? m.content.slice(0, MAX_MESSAGE_CHARS) : '';
      if (!content) continue;
      const role=m.role;
      const messageId = typeof m.id === 'string' ? m.id.slice(0, 128) : '';
      const prior=old.get(seq);old.delete(seq);
      if(!prior||prior.content!==content){
        if(prior)eraseFts(seq);
        insertFts.run(id,seq,content);
      }
      if(!prior||prior.content!==content||prior.role!==role||prior.messageId!==messageId)
        insertMessage.run(id,seq,role,messageId,content);
    }
    if(old.size){
      const removeMessage=db.prepare('DELETE FROM chat_messages WHERE id=? AND seq=?');
      for(const seq of old.keys()){eraseFts(seq);removeMessage.run(id,seq);}
    }
    db.prepare(`INSERT INTO chat_index (id,rev,saved,title,updatedAt,digest,sourceIdentity) VALUES (?,?,?,?,?,?,?)
      ON CONFLICT(id) DO UPDATE SET rev=excluded.rev,saved=excluded.saved,title=excluded.title,
        updatedAt=excluded.updatedAt,digest=excluded.digest,sourceIdentity=excluded.sourceIdentity`)
      .run(id, rev, typeof envelope.savedAt === 'string' ? envelope.savedAt : null, title,
        typeof session.updatedAt === 'string' ? session.updatedAt : null, sum,sourceIdentity);
    db.exec('COMMIT');
  } catch (e) { try { db.exec('ROLLBACK'); } catch { /* already rolled back */ } throw e; }
  return true;
}

/** Remove a chat from the index and mark its drafts for deletion. */
export function removeChatIndex(historyDb, id, {deleted=true}={}) {
  if (!validChatId(id)||!historyDb?.db) return false;
  return removeChatIndexes(historyDb,[{id,deleted}])===1;
}
function removeChatIndexes(historyDb,rows){
  if(!rows.length)return 0;
  const db=historyDb.db,ids=rows.map(r=>r.id);
  const marks=ids.map(()=>'?').join(',');
  db.exec('BEGIN IMMEDIATE');
  try {
    db.prepare(`DELETE FROM chat_fts WHERE id IN (${marks})`).run(...ids);
    db.prepare(`DELETE FROM chat_messages WHERE id IN (${marks})`).run(...ids);
    db.prepare(`DELETE FROM chat_index WHERE id IN (${marks})`).run(...ids);
    for(const row of rows)if(row.deleted)historyDb.markDeleted(row.id);
    db.exec('COMMIT');
  } catch (e) { try { db.exec('ROLLBACK'); } catch { /* already rolled back */ } throw e; }
  return rows.length;
}

/**
 * Bring the SQLite index up to date with the authoritative chat files.
 * Bounded by `limit` chats per call so a large history never blocks startup.
 */
export async function syncChatIndex(historyDb, chatStore, { limit = 500 } = {}) {
  const inventory=chatStore?.list?.()??{};
  const list=Array.isArray(inventory.chats)?inventory.chats:[];
  const db=historyDb?.db;
  if(!db)return {indexed:0,removed:0,pending:0};
  const current=new Map(list.filter(c=>validChatId(c?.id)).map(c=>[c.id,c]));
  const protectedIds=new Set([...(inventory.newer??[]),...(inventory.damaged??[])]);
  const known=new Map(db.prepare('SELECT id,rev,sourceIdentity FROM chat_index').all().map(r=>[r.id,r]));
  const identity=id=>typeof chatStore.identity==='function'?chatStore.identity(id):null;
  const matches=(entry,row)=>row&&row.rev===entry.rev&&(identity(entry.id)===null||row.sourceIdentity===identity(entry.id));
  const budget=Math.max(1,Math.min(2000,Math.floor(Number(limit)||500)));
  let removed=0,indexed=0,attempted=0;
  const stale=[];
  for(const id of known.keys()){
    if(current.has(id))continue;
    if(stale.length>=budget)break;
    stale.push({id,deleted:!protectedIds.has(id)});
  }
  if(stale.length){
    removed=removeChatIndexes(historyDb,stale);attempted+=removed;
    for(const {id} of stale)known.delete(id);
  }
  for(const entry of current.values()){
    if(matches(entry,known.get(entry.id)))continue;
    if(attempted>=budget)break;
    attempted++;
    const before=typeof chatStore.rev==='function'?chatStore.rev(entry.id):entry.rev;
    if(!before)continue;
    const beforeIdentity=identity(entry.id);
    const raw=await chatStore.read?.(entry.id);
    if(raw===null||raw===undefined)continue;
    // The await above permits a save/delete on another window. Do not
    // repopulate an older/deleted row from the completed disk read.
    if((typeof chatStore.rev==='function'&&chatStore.rev(entry.id)!==before)||identity(entry.id)!==beforeIdentity)continue;
    if(indexChat(historyDb,entry.id,raw,{authoritative:true,sourceIdentity:beforeIdentity}))indexed++;
    const saved=db.prepare('SELECT rev,sourceIdentity FROM chat_index WHERE id=?').get(entry.id);
    if(saved)known.set(entry.id,saved);
  }
  let pending=0;
  for(const [id,entry] of current)if(!matches(entry,known.get(id)))pending++;
  const stalePending=[...known.keys()].filter(id=>!current.has(id)).length;
  return {indexed,removed,pending,stalePending};
}

/** Search indexed conversations for `raw`; returns one ranked excerpt per chat. */
export function searchChatIndex(historyDb, raw, { limit = MAX_RESULTS,allowId=()=>true } = {}) {
  const query = normalizeQuery(raw);
  if (!query) return [];
  const db = historyDb?.db;
  if (!db) return [];
  const cap = Math.max(1, Math.min(MAX_RESULTS, Number(limit) || MAX_RESULTS));
  const parts = query.split(' ').filter(Boolean);
  // Longest >=3-char token drives the trigram FTS5 index (trigrams need 3 chars).
  const ordered=parts.map(p=>({p,n:[...p].length})).sort((a,b)=>b.n-a.n);
  const tokens=ordered.filter(t=>t.n>=3).map(t=>t.p);
  // Join candidate content and title in SQL: two per-row round trips and
  // repeated statement dispatch are unnecessary. Require all terms before the
  // candidate cap so short/multipart searches cannot starve their actual hits.
  const columns='m.id,m.seq,m.messageId,m.content,i.title,i.updatedAt';
  let rows;
  if(tokens.length){
    const match=tokens.map(token=>'"'+token.replaceAll('"','""')+'"').join(' AND ');
    rows=db.prepare(`SELECT ${columns},bm25(chat_fts) AS rank
      FROM chat_fts JOIN chat_messages m ON m.id=chat_fts.id AND m.seq=chat_fts.seq
      JOIN chat_index i ON i.id=m.id
      WHERE chat_fts MATCH ? AND strata_contains(m.content,?) ORDER BY rank LIMIT ?`).all(match,query,MAX_CANDIDATES);
  }else{
    rows=db.prepare(`SELECT ${columns},0 AS rank FROM chat_messages m
      JOIN chat_index i ON i.id=m.id WHERE strata_contains(m.content,?) LIMIT ?`).all(query,MAX_CANDIDATES);
  }
  const seen = new Set();
  const results = [];
  for (const row of rows) {
    if (seen.has(row.id)||!allowId(row.id)) continue;
    const sample = excerpt(row.content, query);
    if (!sample) continue;
    seen.add(row.id);
    results.push({
      id: row.id,
      title: row.title ?? '',
      updatedAt: row.updatedAt ?? null,
      messageId: row.messageId || null,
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
