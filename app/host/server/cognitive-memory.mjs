/**
 * Strata Cognitive Memory Store (Tier 2 Episodic & Procedural Memory).
 *
 * Backed by Node's built-in `node:sqlite` (WAL + FTS5 BM25) with 256-dim L2-normalized Int8
 * semantic feature-hashed embeddings, Reciprocal Rank Fusion (RRF), file-citation staleness
 * verification, deduplication, and post-turn procedural/episodic auto-consolidation.
 */
import { createHash, randomUUID } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { isAbsolute, join, relative, resolve } from 'node:path';

let DatabaseSync = null;
try {
  ({ DatabaseSync } = await import('node:sqlite'));
} catch {
  DatabaseSync = null;
}

const VECTOR_DIM = 256;
const RRF_K = 60;
const MAX_MEMORIES_PER_SCOPE = 500;
const CONTENT_LIMIT = 4000;
const TITLE_LIMIT = 160;
const VALID_SCOPES = new Set(['workspace', 'global']);
const VALID_KINDS = new Set(['convention', 'architecture', 'decision', 'bugfix', 'preference', 'fact']);
const STANDING_KINDS = new Set(['convention', 'preference', 'architecture']);
const PRIORITY_KIND = Object.freeze({ convention: 0, preference: 1, architecture: 2, decision: 3, bugfix: 4, fact: 5 });

const BACKSLASH_RE = /\\/g;
const TRAILING_SLASH_RE = /\/+$/;
const TOKEN_RE = /[\p{L}\p{N}_]{2,}/gu;
const STEM_SUFFIX_1_RE = /(?:ing|tion|sion|ment|ness|able|ible)$/u;
const STEM_SUFFIX_2_RE = /(?:ies)$/u;
const STEM_SUFFIX_3_RE = /(?:es|ed|s)$/u;
const NON_FTS_CHAR_RE = /[^a-z0-9_]/gi;
const LINE_SPLIT_RE = /\r?\n/;
const HYPHEN_RE = /-/g;
const WHITESPACE_RUN_RE = /\s+/g;
const CONVENTION_PATTERNS = [
  /(?:remember(?:\s+(?:our|this|the))?\s+(?:project\s+)?convention|project\s+convention|naming\s+convention|coding\s+rule)\s*[:\-–]?\s*([^\r\n]{8,280})/i,
  /\b(?:from now on|in this (?:repo|project|workspace),?\s+always|all\s+[a-z0-9_-]+\s+(?:codes?|names?|files?|functions?)\s+must\s+(?:start|end|use)\b)([^\r\n]{4,240})/i,
];
const REMEMBER_PREFIX_RE = /^remember\s+(?:that\s+)?/i;
const TRAILING_PUNCT_RE = /[.:;,\s]+$/;
const BUGFIX_SIGNAL_RE = /(?:fixed|pass|resolved|added|updated|verified)/i;

const FNV_SEED_1 = (0x811c9dc5 ^ 17) >>> 0;
const FNV_SEED_2 = (0x811c9dc5 ^ 131) >>> 0;
// Pre-hashed 'g:' prefix (charCodes 103, 58) for zero-allocation 4-gram hashing.
const G_PREFIX_H1 = Math.imul((Math.imul(FNV_SEED_1 ^ 103, 0x01000193) >>> 0) ^ 58, 0x01000193) >>> 0;
const G_PREFIX_H2 = Math.imul((Math.imul(FNV_SEED_2 ^ 103, 0x01000193) >>> 0) ^ 58, 0x01000193) >>> 0;

/** Domain concept groups so semantic paraphrases map onto shared latent dimensions alongside n-grams. */
const SYNONYM_CONCEPTS = [
  ['error', 'err', 'exception', 'failure', 'fault', 'code', 'prefix'],
  ['convention', 'rule', 'standard', 'style', 'naming', 'policy', 'must', 'always'],
  ['cache', 'lru', 'ttl', 'expire', 'expiry', 'evict', 'eviction', 'stale'],
  ['test', 'spec', 'verify', 'check', 'assert', 'fuzz', 'invariant', 'pytest'],
  ['auth', 'token', 'key', 'secret', 'bearer', 'permission', 'credential'],
  ['memory', 'remember', 'recall', 'persist', 'session', 'history', 'context'],
  ['review', 'audit', 'inspect', 'bug', 'defect', 'leak', 'boundary'],
  ['build', 'compile', 'bundle', 'package', 'deploy', 'release'],
  ['database', 'sqlite', 'sql', 'query', 'index', 'schema', 'table'],
  ['ui', 'sidebar', 'modal', 'button', 'header', 'theme', 'dark', 'light', 'css'],
];

const CONCEPT_LOOKUP = new Map();
SYNONYM_CONCEPTS.forEach((group, idx) => {
  for (const word of group) CONCEPT_LOOKUP.set(word, `concept:${idx}`);
});

export function normalizeWorkspaceKey(workspacePath) {
  if (!workspacePath || typeof workspacePath !== 'string' || workspacePath.includes('\0') || !workspacePath.trim()) return '';
  const resolved = resolve(workspacePath.trim()).replace(BACKSLASH_RE, '/').replace(TRAILING_SLASH_RE, '');
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

function tokenize(text) {
  return String(text ?? '')
    .toLowerCase()
    .match(TOKEN_RE) ?? [];
}

function lightStem(word) {
  if (word.length <= 4) return word;
  return word
    .replace(STEM_SUFFIX_1_RE, '')
    .replace(STEM_SUFFIX_2_RE, 'y')
    .replace(STEM_SUFFIX_3_RE, '');
}

function addHashedFeature(accum, feature, weight) {
  let h1 = FNV_SEED_1;
  let h2 = FNV_SEED_2;
  for (let i = 0; i < feature.length; i++) {
    const c = feature.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ c, 0x01000193) >>> 0;
  }
  accum[h1 & 255] += (h2 & 1) === 0 ? weight : -weight;
}

function addChar4Gram(accum, word, offset, weight) {
  let h1 = G_PREFIX_H1;
  let h2 = G_PREFIX_H2;
  const end = offset + 4;
  for (let i = offset; i < end; i++) {
    const c = word.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ c, 0x01000193) >>> 0;
  }
  accum[h1 & 255] += (h2 & 1) === 0 ? weight : -weight;
}

/**
 * Deterministic 256-dim L2-normalized Int8 semantic embedding combining words, stems,
 * word bigrams, character 4-grams (for identifiers like `ERR_STRATA_KV_` / `ttl_lru`),
 * and domain concept clusters.
 */
export function embedTextInt8(text) {
  const accum = new Float32Array(VECTOR_DIM);
  const words = tokenize(text);
  const wordLen = words.length;
  let stem = wordLen > 0 ? lightStem(words[0]) : '';

  for (let i = 0; i < wordLen; i++) {
    const w = words[i];
    addHashedFeature(accum, `w:${w}`, 2.0);
    if (stem !== w) addHashedFeature(accum, `s:${stem}`, 1.4);
    const concept = CONCEPT_LOOKUP.get(w) ?? CONCEPT_LOOKUP.get(stem);
    if (concept) addHashedFeature(accum, concept, 1.8);
    let nextStem = '';
    if (i + 1 < wordLen) {
      nextStem = lightStem(words[i + 1]);
      addHashedFeature(accum, `bi:${stem}_${nextStem}`, 1.2);
    }
    if (w.length >= 4) {
      const maxJ = Math.min(w.length - 4, 20);
      for (let j = 0; j <= maxJ; j++) {
        addChar4Gram(accum, w, j, 0.55);
      }
    }
    stem = nextStem;
  }

  let normSq = 0;
  for (let i = 0; i < VECTOR_DIM; i++) normSq += accum[i] * accum[i];
  const out = new Int8Array(VECTOR_DIM);
  if (normSq <= 1e-9) return out;
  const invNorm = 127 / Math.sqrt(normSq);
  for (let i = 0; i < VECTOR_DIM; i++) {
    out[i] = Math.max(-127, Math.min(127, Math.round(accum[i] * invNorm)));
  }
  return out;
}

export function cosineInt8(a, b) {
  if (!a || !b || a.length !== VECTOR_DIM || b.length !== VECTOR_DIM) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < VECTOR_DIM; i++) {
    const va = a[i], vb = b[i];
    dot += va * vb;
    na += va * va;
    nb += vb * vb;
  }
  if (na === 0 || nb === 0) return 0;
  return dot / Math.sqrt(na * nb);
}

function extractFtsTerms(query) {
  const tokens = tokenize(query);
  if (!tokens.length) return [];
  const seen = new Set();
  const terms = [];
  for (let i = 0; i < tokens.length && terms.length < 16; i++) {
    const t = tokens[i].replace(NON_FTS_CHAR_RE, '');
    if (t.length >= 2 && !seen.has(t)) {
      seen.add(t);
      terms.push(t);
    }
  }
  return terms;
}

function toFtsQuery(query) {
  const terms = extractFtsTerms(query);
  if (!terms.length) return '';
  return terms.map(t => `"${t}"*`).join(' OR ');
}

function resolveCitationPath(raw, workspacePath, rootCache = null) {
  if (!raw || raw.includes('\0')) return null;
  if (isAbsolute(raw)) return resolve(raw);
  if (!workspacePath || String(workspacePath).includes('\0')) return null;
  let root;
  if (rootCache) {
    if (rootCache.root === undefined) rootCache.root = resolve(workspacePath);
    root = rootCache.root;
  } else {
    root = resolve(workspacePath);
  }
  const full = resolve(root, raw);
  const rel = relative(root, full);
  if (!rel || rel.startsWith('..') || isAbsolute(rel)) return null;
  if (existsSync(full)) {
    try {
      let realRoot;
      if (rootCache) {
        if (rootCache.realRoot === undefined) {
          try { rootCache.realRoot = realpathSync(root); } catch { rootCache.realRoot = null; }
        }
        if (rootCache.realRoot === null) return null;
        realRoot = rootCache.realRoot;
      } else {
        realRoot = realpathSync(root);
      }
      const realFull = realpathSync(full);
      const realRel = relative(realRoot, realFull);
      if (!realRel || realRel.startsWith('..') || isAbsolute(realRel)) return null;
      return realFull;
    } catch { return null; }
  }
  return full;
}

function snapshotFileCitation(filePath, workspacePath, rootCache = null) {
  const raw = String(filePath ?? '').trim();
  if (!raw || raw.includes('\0')) return null;
  const full = resolveCitationPath(raw, workspacePath, rootCache);
  if (!full || !existsSync(full)) return { path: raw, mtimeMs: null, size: null, hash: null };
  try {
    const st = statSync(full);
    if (!st.isFile()) return { path: raw, mtimeMs: null, size: null, hash: null };
    const hash = st.size <= 262144
      ? createHash('sha256').update(readFileSync(full)).digest('hex').slice(0, 16)
      : null;
    return { path: raw, mtimeMs: Math.round(st.mtimeMs), size: st.size, hash };
  } catch {
    return { path: raw, mtimeMs: null, size: null, hash: null };
  }
}

function verifyCitations(citedFiles, workspacePath) {
  if (!Array.isArray(citedFiles) || !citedFiles.length) return { stale: false, staleFiles: [] };
  const staleFiles = [];
  const rootCache = { root: undefined, realRoot: undefined };
  for (let i = 0; i < citedFiles.length; i++) {
    const cite = citedFiles[i];
    if (!cite?.path || typeof cite.path !== 'string' || cite.path.includes('\0')) continue;
    const full = resolveCitationPath(cite.path, workspacePath, rootCache);
    if (!full) continue;
    try {
      if (!existsSync(full)) {
        if (cite.mtimeMs !== null) staleFiles.push(`${cite.path} (deleted)`);
        continue;
      }
      const st = statSync(full);
      if (!st.isFile()) continue;
      if (cite.hash && st.size <= 262144) {
        const nowHash = createHash('sha256').update(readFileSync(full)).digest('hex').slice(0, 16);
        if (nowHash !== cite.hash) staleFiles.push(`${cite.path} (modified)`);
      } else if (cite.size !== null && st.size !== cite.size) {
        staleFiles.push(`${cite.path} (modified)`);
      }
    } catch { /* ignore unreadable path */ }
  }
  return { stale: staleFiles.length > 0, staleFiles };
}

/**
 * Renders a cognitive-memory store result (remember()) into the tool text the model receives:
 * action, memory identity, and one line per truncated field.
 */
export function memoryToolResult(out) {
  const truncationNotice = (out.discarded || []).map(t =>
    `Memory ${t.field} exceeded char limit (${t.limit}), ${t.dropped} chars dropped.`).join('\n');
  return { text: `${out.action === 'updated' ? 'Updated' : 'Saved'} memory [${out.memory.id}] (${out.memory.kind}, ${out.memory.scope}): ${out.memory.title}${truncationNotice ? `\n${truncationNotice}` : ''}` };
}

export function createCognitiveMemoryStore({ dataDir } = {}) {
  if (!dataDir || typeof dataDir !== 'string' || dataDir.includes('\0')) {
    throw new Error('Invalid cognitive memory dataDir.');
  }
  const memoryDir = join(dataDir, 'memory');
  const dbPath = join(memoryDir, DatabaseSync ? 'cognitive.db' : 'cognitive.json');
  let db = null;
  let stmts = null;
  let memRows = null;

  function loadJsonRows() {
    if (memRows) return memRows;
    memRows = new Map();
    if (!existsSync(dbPath)) return memRows;
    try {
      const parsed = JSON.parse(readFileSync(dbPath, 'utf8'));
      if (Array.isArray(parsed)) {
        for (let i = 0; i < parsed.length; i++) {
          const r = parsed[i];
          if (!r || typeof r !== 'object' || typeof r.id !== 'string') continue;
          const emb = typeof r.embedding_b64 === 'string'
            ? Buffer.from(r.embedding_b64, 'base64')
            : Buffer.alloc(VECTOR_DIM);
          memRows.set(r.id, { ...r, embedding: emb });
        }
      }
    } catch { /* corrupt json: start fresh */ }
    return memRows;
  }

  function saveJsonRows() {
    if (!memRows) return;
    mkdirSync(memoryDir, { recursive: true });
    const serialized = [];
    for (const r of memRows.values()) {
      const { embedding, ...rest } = r;
      const buf = Buffer.isBuffer(embedding) ? embedding : Buffer.alloc(VECTOR_DIM);
      serialized.push({ ...rest, embedding_b64: buf.toString('base64') });
    }
    const tmp = `${dbPath}.${process.pid}.${randomUUID().slice(0, 8)}.tmp`;
    writeFileSync(tmp, JSON.stringify(serialized), 'utf8');
    renameSync(tmp, dbPath);
  }

  function safeRowVec(embedding) {
    if (!embedding || !embedding.buffer || embedding.byteLength < VECTOR_DIM) return null;
    return new Int8Array(embedding.buffer, embedding.byteOffset, VECTOR_DIM);
  }

  function ensureDb() {
    if (db && stmts) return stmts;
    mkdirSync(memoryDir, { recursive: true });
    db = new DatabaseSync(dbPath);
    db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA synchronous = NORMAL;
      CREATE TABLE IF NOT EXISTS memories (
        id TEXT PRIMARY KEY,
        scope TEXT NOT NULL,
        workspace_key TEXT NOT NULL,
        workspace_path TEXT NOT NULL,
        kind TEXT NOT NULL,
        title TEXT NOT NULL,
        content TEXT NOT NULL,
        tags_json TEXT NOT NULL DEFAULT '[]',
        citations_json TEXT NOT NULL DEFAULT '[]',
        source TEXT NOT NULL DEFAULT 'tool',
        embedding BLOB NOT NULL,
        use_count INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS idx_memories_scope_ws ON memories(scope, workspace_key);
      CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
        id UNINDEXED,
        title,
        content,
        tags,
        kind
      );
    `);
    stmts = {
      stmtInsert: db.prepare(`
        INSERT INTO memories (id, scope, workspace_key, workspace_path, kind, title, content, tags_json, citations_json, source, embedding, use_count, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
      `),
      stmtUpdate: db.prepare(`
        UPDATE memories
        SET kind = ?, title = ?, content = ?, tags_json = ?, citations_json = ?, source = ?, embedding = ?, updated_at = ?
        WHERE id = ?
      `),
      stmtDelete: db.prepare(`DELETE FROM memories WHERE id = ?`),
      stmtDeleteFts: db.prepare(`DELETE FROM memories_fts WHERE id = ?`),
      stmtInsertFts: db.prepare(`INSERT INTO memories_fts (id, title, content, tags, kind) VALUES (?, ?, ?, ?, ?)`),
      stmtById: db.prepare(`SELECT * FROM memories WHERE id = ?`),
      stmtCandidates: db.prepare(`
        SELECT * FROM memories
        WHERE scope = 'global' OR (scope = 'workspace' AND workspace_key = ?)
        ORDER BY updated_at DESC
      `),
      stmtAll: db.prepare(`SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?`),
      stmtBumpUse: db.prepare(`UPDATE memories SET use_count = use_count + 1 WHERE id = ?`),
      stmtScopeRows: db.prepare(`
        SELECT id, source, use_count, updated_at FROM memories
        WHERE scope = ? AND workspace_key = ?
        ORDER BY CASE WHEN source = 'auto' THEN 0 ELSE 1 END ASC, use_count ASC, updated_at ASC
      `),
      stmtFts: db.prepare(`
        SELECT id, bm25(memories_fts, 0.0, 3.0, 1.5, 2.0, 1.0) AS score
        FROM memories_fts
        WHERE memories_fts MATCH ?
        ORDER BY score ASC
        LIMIT 40
      `),
      stmtWorkspaceIds: db.prepare(`SELECT id FROM memories WHERE scope = 'workspace' AND workspace_key = ?`),
    };
    return stmts;
  }

  const hasDb = () => Boolean(db) || Boolean(memRows?.size) || existsSync(dbPath);

  function hydrateRow(row, workspacePath = null) {
    if (!row) return null;
    let tags = [], citedFiles = [];
    try { const parsed = JSON.parse(row.tags_json); tags = Array.isArray(parsed) ? parsed : []; } catch { tags = []; }
    try { const parsed = JSON.parse(row.citations_json); citedFiles = Array.isArray(parsed) ? parsed.filter(c => c && typeof c === 'object' && typeof c.path === 'string') : []; } catch { citedFiles = []; }
    const check = verifyCitations(citedFiles, workspacePath || row.workspace_path);
    return {
      id: row.id,
      scope: row.scope,
      workspacePath: row.workspace_path || null,
      kind: row.kind,
      title: row.title,
      content: row.content,
      tags,
      citedFiles: citedFiles.map(c => c.path),
      stale: check.stale,
      staleFiles: check.staleFiles,
      source: row.source,
      useCount: row.use_count,
      createdAt: row.created_at,
      updatedAt: row.updated_at,
    };
  }

  function enforceCap(scope, wsKey) {
    if (!DatabaseSync) {
      const storeMap = loadJsonRows();
      const rows = [];
      for (const r of storeMap.values()) {
        if (r.scope === scope && r.workspace_key === wsKey) rows.push(r);
      }
      if (rows.length <= MAX_MEMORIES_PER_SCOPE) return;
      rows.sort((a, b) => (a.source === 'auto' ? 0 : 1) - (b.source === 'auto' ? 0 : 1)
        || (a.use_count ?? 0) - (b.use_count ?? 0)
        || String(a.updated_at ?? '').localeCompare(String(b.updated_at ?? '')));
      const excess = rows.length - MAX_MEMORIES_PER_SCOPE;
      for (let i = 0; i < excess; i++) storeMap.delete(rows[i].id);
      saveJsonRows();
      return;
    }
    const { stmtScopeRows, stmtDelete, stmtDeleteFts } = ensureDb();
    const rows = stmtScopeRows.all(scope, wsKey);
    if (rows.length <= MAX_MEMORIES_PER_SCOPE) return;
    const excess = rows.length - MAX_MEMORIES_PER_SCOPE;
    for (let i = 0; i < excess; i++) {
      stmtDelete.run(rows[i].id);
      stmtDeleteFts.run(rows[i].id);
    }
  }

  function remember({
    title,
    content,
    kind = 'fact',
    scope = 'workspace',
    workspacePath = '',
    tags = [],
    citedFiles = [],
    source = 'tool',
  }) {
    const trimmedContent = String(content ?? '').trim();
    const cleanContent = trimmedContent.slice(0, CONTENT_LIMIT);
    if (!cleanContent) throw new Error('Memory content cannot be empty.');
    const rawTitle = String(title ?? cleanContent.split(LINE_SPLIT_RE)[0] ?? 'Note').trim();
    const cleanTitle = rawTitle.slice(0, TITLE_LIMIT) || 'Note';
    const discarded = [];
    if (trimmedContent.length > cleanContent.length) discarded.push({ field: 'content', limit: CONTENT_LIMIT, dropped: trimmedContent.length - cleanContent.length });
    if (rawTitle.length > cleanTitle.length) discarded.push({ field: 'title', limit: TITLE_LIMIT, dropped: rawTitle.length - cleanTitle.length });
    const normScope = VALID_SCOPES.has(scope) ? scope : (workspacePath ? 'workspace' : 'global');
    const wsKey = normScope === 'workspace' ? normalizeWorkspaceKey(workspacePath) : '';
    const finalScope = normScope === 'workspace' && !wsKey ? 'global' : normScope;
    const normKind = VALID_KINDS.has(kind) ? kind : 'fact';
    const cleanTags = [];
    if (Array.isArray(tags) && tags.length) {
      const seenTags = new Set();
      for (let i = 0; i < tags.length && cleanTags.length < 12; i++) {
        const t = String(tags[i] ?? '').trim().slice(0, 48);
        if (t && !seenTags.has(t)) {
          seenTags.add(t);
          cleanTags.push(t);
        }
      }
    }
    const citations = [];
    if (Array.isArray(citedFiles) && citedFiles.length) {
      const rootCache = { root: undefined, realRoot: undefined };
      for (let i = 0; i < citedFiles.length && citations.length < 12; i++) {
        const f = citedFiles[i];
        const snap = snapshotFileCitation(typeof f === 'string' ? f : f?.path, workspacePath, rootCache);
        if (snap) citations.push(snap);
      }
    }

    const tagsText = cleanTags.join(' ');
    const tagsJson = JSON.stringify(cleanTags);
    const citationsJson = JSON.stringify(citations);
    const combinedText = `${cleanTitle}\n${cleanContent}\n${tagsText}`;
    const vec = embedTextInt8(combinedText);
    const vecBuf = Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength);
    const now = new Date().toISOString();
    const cleanTitleLower = cleanTitle.toLowerCase();
    const cleanContentLower = cleanContent.toLowerCase();
    const rawTitleLower = rawTitle.toLowerCase();
    const trimmedContentLower = trimmedContent.toLowerCase();
    const clobberError = (clobberRow, clobberBy) => {
      const shown = String(clobberRow.title ?? '').length > 72 ? `${String(clobberRow.title).slice(0, 72)}…` : String(clobberRow.title ?? '');
      return new Error(clobberBy === 'title'
        ? `Memory not saved: its title matches [${clobberRow.id}] ("${shown}") only after truncating to ${TITLE_LIMIT} characters, and the content differs, so saving would overwrite a different memory. Re-save with that memory's exact title to update it, or use a distinct title to save a new one.`
        : `Memory not saved: its content matches [${clobberRow.id}] ("${shown}") in the first ${CONTENT_LIMIT} characters only, so saving would overwrite it. Re-save with that memory's exact title to update it, or change the content's opening to save a new one.`);
    };

    if (!DatabaseSync) {
      const storeMap = loadJsonRows();
      let duplicate = null;
      let clobberRow = null;
      let clobberBy = null;
      for (const row of storeMap.values()) {
        if (row.scope !== finalScope || row.workspace_key !== wsKey) continue;
        const rowTitle = String(row.title ?? '');
        const rowContentLower = String(row.content ?? '').trim().toLowerCase();
        const rowVec = safeRowVec(row.embedding);
        const contentExact = trimmedContentLower === rowContentLower;
        if (rowTitle.toLowerCase() === cleanTitleLower) {
          if (rawTitleLower === rowTitle.toLowerCase() || contentExact) { duplicate = row; break; }
          if (!clobberRow) { clobberRow = row; clobberBy = 'title'; }
          continue;
        }
        if (contentExact) { duplicate = row; break; }
        if (cleanContentLower === rowContentLower) {
          if (!clobberRow) { clobberRow = row; clobberBy = 'content'; }
          continue;
        }
        if (rowVec && cosineInt8(vec, rowVec) >= 0.94) { duplicate = row; break; }
      }
      if (!duplicate && clobberRow) throw clobberError(clobberRow, clobberBy);
      if (duplicate) {
        const mergedSource = duplicate.source === 'user' || source === 'user' ? 'user' : source === 'tool' ? 'tool' : duplicate.source;
        const updated = {
          ...duplicate,
          kind: normKind,
          title: cleanTitle,
          content: cleanContent,
          tags_json: tagsJson,
          citations_json: citationsJson,
          source: mergedSource,
          embedding: vecBuf,
          updated_at: now,
        };
        storeMap.set(duplicate.id, updated);
        saveJsonRows();
        return { action: 'updated', memory: hydrateRow(updated, workspacePath), ...(discarded.length ? { discarded } : {}) };
      }
      const id = `mem_${randomUUID().replace(HYPHEN_RE, '').slice(0, 12)}`;
      const created = {
        id,
        scope: finalScope,
        workspace_key: wsKey,
        workspace_path: finalScope === 'workspace' ? String(workspacePath ?? '').trim() : '',
        kind: normKind,
        title: cleanTitle,
        content: cleanContent,
        tags_json: tagsJson,
        citations_json: citationsJson,
        source,
        embedding: vecBuf,
        use_count: 0,
        created_at: now,
        updated_at: now,
      };
      storeMap.set(id, created);
      saveJsonRows();
      enforceCap(finalScope, wsKey);
      return { action: 'created', memory: hydrateRow(created, workspacePath), ...(discarded.length ? { discarded } : {}) };
    }

    const { stmtCandidates, stmtUpdate, stmtDeleteFts, stmtInsertFts, stmtById, stmtInsert } = ensureDb();
    // Deduplicate identical title or near-identical vector in the same scope+workspace
    const existing = stmtCandidates.all(wsKey);
    let duplicate = null;
    let clobberRow = null;
    let clobberBy = null;
    for (let i = 0; i < existing.length; i++) {
      const row = existing[i];
      if (row.scope !== finalScope || row.workspace_key !== wsKey) continue;
      const rowTitle = String(row.title ?? '');
      const rowContentLower = String(row.content ?? '').trim().toLowerCase();
      const rowVec = safeRowVec(row.embedding);
      const contentExact = trimmedContentLower === rowContentLower;
      if (rowTitle.toLowerCase() === cleanTitleLower) {
        if (rawTitleLower === rowTitle.toLowerCase() || contentExact) { duplicate = row; break; }
        if (!clobberRow) { clobberRow = row; clobberBy = 'title'; }
        continue;
      }
      if (contentExact) { duplicate = row; break; }
      if (cleanContentLower === rowContentLower) {
        if (!clobberRow) { clobberRow = row; clobberBy = 'content'; }
        continue;
      }
      if (rowVec && cosineInt8(vec, rowVec) >= 0.94) { duplicate = row; break; }
    }
    if (!duplicate && clobberRow) throw clobberError(clobberRow, clobberBy);

    if (duplicate) {
      const mergedSource = duplicate.source === 'user' || source === 'user' ? 'user' : source === 'tool' ? 'tool' : duplicate.source;
      stmtUpdate.run(normKind, cleanTitle, cleanContent, tagsJson, citationsJson, mergedSource, vecBuf, now, duplicate.id);
      stmtDeleteFts.run(duplicate.id);
      stmtInsertFts.run(duplicate.id, cleanTitle, cleanContent, tagsText, normKind);
      return { action: 'updated', memory: hydrateRow(stmtById.get(duplicate.id), workspacePath), ...(discarded.length ? { discarded } : {}) };
    }

    const id = `mem_${randomUUID().replace(HYPHEN_RE, '').slice(0, 12)}`;
    stmtInsert.run(
      id,
      finalScope,
      wsKey,
      finalScope === 'workspace' ? String(workspacePath ?? '').trim() : '',
      normKind,
      cleanTitle,
      cleanContent,
      tagsJson,
      citationsJson,
      source,
      vecBuf,
      now,
      now,
    );
    stmtInsertFts.run(id, cleanTitle, cleanContent, tagsText, normKind);
    enforceCap(finalScope, wsKey);
    return { action: 'created', memory: hydrateRow(stmtById.get(id), workspacePath), ...(discarded.length ? { discarded } : {}) };
  }

  function recall({ query = '', workspacePath = '', kind = null, limit = 6, touch = true } = {}) {
    if (!hasDb()) return [];
    const wsKey = normalizeWorkspaceKey(workspacePath);
    const rawLimit = typeof limit === 'boolean' ? NaN : Number(limit);
    const maxOut = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.max(1, Math.min(25, Math.floor(rawLimit))) : 6;
    let candidates;
    if (DatabaseSync) {
      const all = ensureDb().stmtCandidates.all(wsKey);
      candidates = kind ? all.filter(r => r.kind === kind) : all;
    } else {
      candidates = [];
      for (const r of loadJsonRows().values()) {
        if ((r.scope === 'global' || (r.scope === 'workspace' && r.workspace_key === wsKey)) && (!kind || r.kind === kind)) {
          candidates.push(r);
        }
      }
      candidates.sort((a, b) => String(b.updated_at ?? '').localeCompare(String(a.updated_at ?? '')));
    }
    if (!candidates.length) return [];

    const trimmedQuery = String(query ?? '').trim();
    if (!trimmedQuery) {
      // Standing recall (e.g., conventions/preferences first, then most recently updated)
      const ranked = [...candidates]
        .sort((a, b) => (PRIORITY_KIND[a.kind] ?? 9) - (PRIORITY_KIND[b.kind] ?? 9) || String(b.updated_at ?? '').localeCompare(String(a.updated_at ?? '')))
        .slice(0, maxOut);
      return ranked.map(r => hydrateRow(r, workspacePath));
    }

    const candidateById = new Map();
    for (let i = 0; i < candidates.length; i++) candidateById.set(candidates[i].id, candidates[i]);
    const rrf = new Map();
    const addRank = (id, rank, weight = 1.0) => {
      if (!candidateById.has(id)) return;
      rrf.set(id, (rrf.get(id) ?? 0) + weight / (RRF_K + rank));
    };

    // 1. Lexical FTS5 BM25 ranking (or in-memory lexical scoring on Node 18 fallback)
    if (DatabaseSync) {
      const ftsQuery = toFtsQuery(trimmedQuery);
      if (ftsQuery) {
        try {
          const bm25Rows = ensureDb().stmtFts.all(ftsQuery);
          for (let idx = 0; idx < bm25Rows.length; idx++) {
            addRank(bm25Rows[idx].id, idx + 1, 1.35);
          }
        } catch { /* fallback to vector + substring */ }
      }
    } else {
      const terms = extractFtsTerms(trimmedQuery);
      if (terms.length) {
        const lexScored = [];
        for (let i = 0; i < candidates.length; i++) {
          const row = candidates[i];
          const titleL = String(row.title ?? '').toLowerCase();
          const contentL = String(row.content ?? '').toLowerCase();
          const tagsL = String(row.tags_json ?? '').toLowerCase();
          const kindL = String(row.kind ?? '').toLowerCase();
          let score = 0;
          for (let t = 0; t < terms.length; t++) {
            const term = terms[t];
            if (titleL.includes(term)) score += 3.0;
            if (contentL.includes(term)) score += 1.5;
            if (tagsL.includes(term)) score += 2.0;
            if (kindL.includes(term)) score += 1.0;
          }
          if (score > 0) lexScored.push({ id: row.id, score });
        }
        lexScored.sort((a, b) => b.score - a.score);
        const lexCap = Math.min(lexScored.length, 40);
        for (let idx = 0; idx < lexCap; idx++) {
          addRank(lexScored[idx].id, idx + 1, 1.35);
        }
      }
    }

    // 2. Dense Int8 Semantic Vector ranking
    const qVec = embedTextInt8(trimmedQuery);
    const vecScored = [];
    for (let i = 0; i < candidates.length; i++) {
      const row = candidates[i];
      const rowVec = safeRowVec(row.embedding);
      if (!rowVec) continue;
      const sim = cosineInt8(qVec, rowVec);
      if (sim > 0.08) vecScored.push({ id: row.id, sim });
    }
    vecScored.sort((a, b) => b.sim - a.sim);
    const vecCap = Math.min(vecScored.length, 40);
    for (let idx = 0; idx < vecCap; idx++) {
      const x = vecScored[idx];
      addRank(x.id, idx + 1, 1.0 + x.sim * 0.5);
    }

    // 3. Always surface standing project conventions/preferences with a mild baseline boost if relevant or workspace-scoped
    const qLower = trimmedQuery.toLowerCase();
    for (let idx = 0; idx < candidates.length; idx++) {
      const row = candidates[idx];
      const titleLower = String(row.title ?? '').toLowerCase();
      if (titleLower.includes(qLower) || qLower.includes(titleLower)) {
        addRank(row.id, 1, 0.9);
      } else if (row.kind === 'convention' || row.kind === 'preference') {
        addRank(row.id, 25 + idx, 0.25);
      }
    }

    let touchedJson = false;
    const ranked = [...rrf.entries()].sort((a, b) => b[1] - a[1]);
    const outCap = Math.min(ranked.length, maxOut);
    const selected = [];
    const bumpStmt = touch && DatabaseSync ? ensureDb().stmtBumpUse : null;
    for (let i = 0; i < outCap; i++) {
      const [id, score] = ranked[i];
      const row = candidateById.get(id);
      if (touch) {
        if (bumpStmt) {
          try { bumpStmt.run(id); } catch { /* ignore */ }
        } else if (row) {
          row.use_count = (row.use_count ?? 0) + 1;
          touchedJson = true;
        }
      }
      selected.push({ ...hydrateRow(row, workspacePath), score: Number(score.toFixed(4)) });
    }
    if (touchedJson) { try { saveJsonRows(); } catch { /* ignore */ } }
    return selected;
  }

  function list({ workspacePath = '', includeAllWorkspaces = false, limit = 50 } = {}) {
    if (!hasDb()) return [];
    const rawLimit = typeof limit === 'boolean' ? NaN : Number(limit);
    const cap = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.max(1, Math.min(200, Math.floor(rawLimit))) : 50;
    if (!DatabaseSync) {
      const wsKey = includeAllWorkspaces ? '' : normalizeWorkspaceKey(workspacePath);
      const filtered = [];
      for (const r of loadJsonRows().values()) {
        if (includeAllWorkspaces || r.scope === 'global' || (r.scope === 'workspace' && r.workspace_key === wsKey)) {
          filtered.push(r);
        }
      }
      filtered.sort((a, b) => String(b.updated_at ?? '').localeCompare(String(a.updated_at ?? '')));
      return filtered.slice(0, cap).map(r => hydrateRow(r, workspacePath));
    }
    const { stmtAll, stmtCandidates } = ensureDb();
    if (includeAllWorkspaces) return stmtAll.all(cap).map(r => hydrateRow(r, workspacePath));
    const wsKey = normalizeWorkspaceKey(workspacePath);
    return stmtCandidates.all(wsKey).slice(0, cap).map(r => hydrateRow(r, workspacePath));
  }

  function forget({ id = null, query = null, workspacePath = '' } = {}) {
    if (!hasDb()) return { removed: 0, ids: [] };
    if (!DatabaseSync) {
      const storeMap = loadJsonRows();
      if (id) {
        const key = String(id);
        if (!storeMap.has(key)) return { removed: 0, ids: [] };
        storeMap.delete(key);
        saveJsonRows();
        return { removed: 1, ids: [key] };
      }
      if (query && String(query).trim()) {
        const hits = recall({ query, workspacePath, limit: 1, touch: false });
        if (!hits.length) return { removed: 0, ids: [] };
        storeMap.delete(hits[0].id);
        saveJsonRows();
        return { removed: 1, ids: [hits[0].id] };
      }
      return { removed: 0, ids: [] };
    }
    const { stmtById, stmtDelete, stmtDeleteFts } = ensureDb();
    if (id) {
      const existing = stmtById.get(String(id));
      if (!existing) return { removed: 0, ids: [] };
      stmtDelete.run(existing.id);
      stmtDeleteFts.run(existing.id);
      return { removed: 1, ids: [existing.id] };
    }
    if (query && String(query).trim()) {
      const hits = recall({ query, workspacePath, limit: 1, touch: false });
      if (!hits.length) return { removed: 0, ids: [] };
      stmtDelete.run(hits[0].id);
      stmtDeleteFts.run(hits[0].id);
      return { removed: 1, ids: [hits[0].id] };
    }
    return { removed: 0, ids: [] };
  }

  /**
   * Build a bounded (`<= 2200` chars) cache-safe memory note to attach to Turn 1's user message,
   * leaving the root `<|im_start|>system` prompt byte-identical across sessions.
   */
  function recallForFirstTurn({ message = '', workspacePath = '', maxChars = 2200 } = {}) {
    const capChars = typeof maxChars === 'number' && Number.isFinite(maxChars) && maxChars > 0 ? Math.floor(maxChars) : 2200;
    const standing = recall({ query: '', workspacePath, limit: 4, touch: false })
      .filter(m => STANDING_KINDS.has(m.kind));
    const queryHits = String(message ?? '').trim()
      ? recall({ query: message, workspacePath, limit: 5, touch: true })
      : [];
    const seen = new Set();
    const merged = [];
    for (let i = 0; i < standing.length; i++) {
      const m = standing[i];
      if (!seen.has(m.id)) { seen.add(m.id); merged.push(m); }
    }
    for (let i = 0; i < queryHits.length; i++) {
      const m = queryHits[i];
      if (!seen.has(m.id)) { seen.add(m.id); merged.push(m); }
    }
    if (!merged.length) return { block: '', memories: [] };

    const header = '[Saved workspace & user memory — historical context; verify against current files if marked modified]';
    const lines = [header];
    let totalLen = header.length;
    const used = [];
    for (let i = 0; i < merged.length; i++) {
      const m = merged[i];
      const staleTag = m.stale ? ` [Verify: ${m.staleFiles.join(', ')}]` : '';
      const entry = `- (${m.kind}) ${m.title}: ${m.content.replace(WHITESPACE_RUN_RE, ' ').trim()}${staleTag}`;
      if (totalLen + entry.length + 1 > capChars) break;
      lines.push(entry);
      totalLen += entry.length + 1;
      used.push({ id: m.id, title: m.title, kind: m.kind, stale: m.stale });
    }
    if (!used.length) return { block: '', memories: [] };
    return { block: lines.join('\n'), memories: used };
  }

  /**
   * Asynchronous post-turn procedural & episodic auto-consolidator:
   *  1. Captures explicit durable conventions/preferences stated by the user even when the model didn't call `memory_remember`.
   *  2. Captures verified multi-step bugfix/RSI resolutions (e.g. failed check -> edit -> green check) with file citations.
   */
  function consolidateTurn({ userMessage = '', assistantAnswer = '', tools = [], workspacePath = '' } = {}) {
    const saved = [];
    const msg = String(userMessage ?? '').trim();
    if (msg && msg.length <= 2000 && !msg.startsWith('SCRIPT:')) {
      for (let i = 0; i < CONVENTION_PATTERNS.length; i++) {
        const m = CONVENTION_PATTERNS[i].exec(msg);
        if (m) {
          const ruleText = m[0].replace(REMEMBER_PREFIX_RE, '').trim().slice(0, 320);
          const alreadyCalledMemory = Array.isArray(tools) && tools.some(t => String(t?.name ?? '').includes('memory_remember'));
          if (!alreadyCalledMemory && ruleText.length >= 12) {
            const title = ruleText.slice(0, 72).replace(TRAILING_PUNCT_RE, '');
            const res = remember({
              title,
              content: ruleText,
              kind: 'convention',
              scope: workspacePath ? 'workspace' : 'global',
              workspacePath,
              source: 'auto',
            });
            saved.push(res.memory);
          }
          break;
        }
      }
    }

    // Episodic RSI / bugfix consolidation: if the turn modified files AND ran shell verification cleanly after >= 4 tool steps
    if (Array.isArray(tools) && tools.length >= 4 && workspacePath) {
      const editedSet = new Set();
      let ranShellOk = false;
      for (let i = 0; i < tools.length; i++) {
        const t = tools[i];
        if (!t || t.state !== 'done') continue;
        if ((t.name === 'edit' || t.name === 'write') && t.preview) {
          const p = String(t.preview).trim();
          if (p) editedSet.add(p);
        } else if (t.name === 'pwsh' || t.name === 'bash') {
          ranShellOk = true;
        }
      }
      if (editedSet.size > 0 && ranShellOk) {
        const answerSummary = String(assistantAnswer ?? '').trim();
        if (answerSummary.length >= 24 && BUGFIX_SIGNAL_RE.test(answerSummary)) {
          const editedFiles = [...editedSet];
          const firstSentence = answerSummary.replace(WHITESPACE_RUN_RE, ' ').slice(0, 260);
          const res = remember({
            title: `Updated ${editedFiles.slice(0, 2).join(', ')}`,
            content: firstSentence,
            kind: 'bugfix',
            scope: 'workspace',
            workspacePath,
            citedFiles: editedFiles.slice(0, 6),
            source: 'auto',
          });
          saved.push(res.memory);
        }
      }
    }
    return saved;
  }

  function forgetWorkspace(workspacePath) {
    if (!hasDb()) return { removed: 0 };
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) return { removed: 0 };
    if (!DatabaseSync) {
      const storeMap = loadJsonRows();
      const ids = [];
      for (const r of storeMap.values()) {
        if (r.scope === 'workspace' && r.workspace_key === wsKey) ids.push(r.id);
      }
      if (!ids.length) return { removed: 0 };
      for (let i = 0; i < ids.length; i++) storeMap.delete(ids[i]);
      saveJsonRows();
      return { removed: ids.length };
    }
    const { stmtDelete, stmtDeleteFts, stmtWorkspaceIds } = ensureDb();
    const rows = stmtWorkspaceIds.all(wsKey);
    if (!rows.length) return { removed: 0 };
    db.exec('BEGIN');
    try {
      for (let i = 0; i < rows.length; i++) {
        const id = rows[i].id;
        stmtDelete.run(id);
        stmtDeleteFts.run(id);
      }
      db.exec('COMMIT');
    } catch (err) {
      try { db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }
    return { removed: rows.length };
  }

  function close() {
    try { db?.close(); } catch { /* ignore */ }
    db = null;
    stmts = null;
    memRows = null;
  }

  return { remember, recall, list, forget, forgetWorkspace, recallForFirstTurn, consolidateTurn, close, dbPath };
}
