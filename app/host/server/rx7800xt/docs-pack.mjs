/**
 * Offline Technical Docs pack engine (Zone A).
 *
 * Scans `%LOCALAPPDATA%\Strata\packs\*.pack.db` (opt-in via `STRATA_DOC_PACKS=1`).
 * Opens SQLite packs read-only (`?mode=ro&immutable=1`, dynamically bounded cache_size <= 8 MiB total,
 * `mmap_size=0`, `query_only=ON`), sanitizes FTS5 queries so `-`/`=`/`:`/`.` never throw, and gracefully
 * falls back to in-memory Okapi BM25 + NFKC + CJK trigram/bigram + identifier sub-token search.
 */
import { existsSync, readdirSync } from 'node:fs';
import { homedir } from 'node:os';
import { basename, join, resolve } from 'node:path';

export const MAX_DOCS_QUERY_CHARS = 512;

const CJK_RUN_RE = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+/g;
const LATIN_TOKEN_RE = /[a-z0-9][a-z0-9_.-]*/g;
const FTS5_MISSING_RE = /no such module:\s*fts5/i;

export const SQLITE_PACK_PRAGMAS = Object.freeze([
  'PRAGMA query_only = ON',
  'PRAGMA cache_size = -8192',
  'PRAGMA mmap_size = 0',
]);

export const DOCS_TOOL_DEFINITIONS = Object.freeze([
  Object.freeze({
    name: 'docs_search',
    description: 'Search offline technical documentation packs (BM25 / FTS5 with CJK trigram support).',
    inputSchema: {
      type: 'object',
      properties: {
        query: { type: 'string' },
        pack: { type: 'string' },
        limit: { type: 'integer', minimum: 1, maximum: 20, default: 5 },
      },
      required: ['query'],
      additionalProperties: false,
    },
  }),
  Object.freeze({
    name: 'docs_read',
    description: 'Read a slice of an offline technical documentation entry by doc_id.',
    inputSchema: {
      type: 'object',
      properties: {
        doc_id: { type: 'string' },
        pack: { type: 'string' },
        offset: { type: 'integer', minimum: 0, default: 0 },
        max_chars: { type: 'integer', minimum: 128, maximum: 16384, default: 4000 },
      },
      required: ['doc_id'],
      additionalProperties: false,
    },
  }),
]);

export function resolvePacksDir(opts) {
  const { env = process.env, platform = process.platform, packsDir } = opts && typeof opts === 'object' ? opts : {};
  const safeEnv = env && typeof env === 'object' ? env : process.env;
  if (typeof packsDir === 'string' && packsDir.trim() && !packsDir.includes('\0')) return resolve(packsDir);
  if (typeof safeEnv.STRATA_DOC_PACKS_DIR === 'string' && safeEnv.STRATA_DOC_PACKS_DIR.trim() && !safeEnv.STRATA_DOC_PACKS_DIR.includes('\0')) {
    return resolve(safeEnv.STRATA_DOC_PACKS_DIR);
  }
  if (platform === 'win32' || safeEnv.LOCALAPPDATA) {
    return join(safeEnv.LOCALAPPDATA || join(homedir(), 'AppData', 'Local'), 'Strata', 'packs');
  }
  return join(homedir(), '.local', 'share', 'Strata', 'packs');
}

export function isDocsPacksEnabled(env = process.env) {
  return String(env?.STRATA_DOC_PACKS ?? '0').trim() === '1';
}

export function toSqliteReadOnlyUri(filePath) {
  const normalized = String(filePath ?? '').replace(/\0/g, '').replace(/\\/g, '/');
  const prefixed = /^[a-zA-Z]:\//.test(normalized) ? `/${normalized}` : normalized;
  const encoded = prefixed
    .replace(/%/g, '%25')
    .replace(/\?/g, '%3F')
    .replace(/#/g, '%23')
    .replace(/;/g, '%3B')
    .replace(/ /g, '%20');
  return `file:${encoded}?mode=ro&immutable=1`;
}

/**
 * Quote every whitespace-delimited term for SQLite FTS5 MATCH so operators like `-`, `=`, `:`, `.`
 * (e.g., `docs-pack`, `STRATA_HC_Q8=0`) never raise FTS5 syntax errors.
 */
export function sanitizeFts5Query(query) {
  const raw = String(query ?? '').replace(/\0/g, '').normalize('NFKC').trim();
  const normalized = raw.length > MAX_DOCS_QUERY_CHARS ? raw.slice(0, MAX_DOCS_QUERY_CHARS).trim() : raw;
  if (!normalized) return '';
  const parts = normalized.split(/\s+/).filter(Boolean);
  if (parts.length === 1 && /^[a-zA-Z0-9_]+$/.test(parts[0])) {
    return parts[0];
  }
  return parts.map(p => `"${p.replace(/"/g, '""')}"`).join(' ');
}

export function tokenizeText(text) {
  const src = String(text ?? '').replace(/\0/g, '').normalize('NFKC').toLowerCase();
  if (!src) return [];
  const tokens = [];
  for (const m of src.matchAll(LATIN_TOKEN_RE)) {
    const full = m[0];
    tokens.push(full);
    if (/[_.-]/.test(full)) {
      for (const sub of full.split(/[_.-]+/)) {
        if (sub.length >= 2 && sub !== full) tokens.push(sub);
      }
    }
  }
  for (const m of src.matchAll(CJK_RUN_RE)) {
    const run = m[0];
    if (run.length <= 2) {
      tokens.push(run);
    } else {
      for (let i = 0; i <= run.length - 3; i++) tokens.push(run.slice(i, i + 3));
      for (let i = 0; i <= run.length - 2; i++) tokens.push(run.slice(i, i + 2));
    }
  }
  return tokens;
}

export class InMemoryDocsIndex {
  constructor(docs = []) {
    this._docs = [];
    this._byKey = new Map();
    this._df = new Map();
    this._avgLen = 1;
    this.addDocuments(docs);
  }

  addDocuments(docs = []) {
    if (!Array.isArray(docs) || docs.length === 0) return;
    let changed = false;
    for (const raw of docs) {
      if (!raw || !raw.doc_id) continue;
      const pack = String(raw.pack ?? 'default');
      const doc = { doc_id: String(raw.doc_id), pack, title: String(raw.title ?? raw.doc_id), url: raw.url ?? null, body: String(raw.body ?? '') };
      const tTok = tokenizeText(doc.title);
      const bTok = tokenizeText(doc.body);
      const tf = new Map();
      for (const t of tTok) tf.set(t, (tf.get(t) ?? 0) + 2);
      for (const t of bTok) tf.set(t, (tf.get(t) ?? 0) + 1);
      const entry = { ...doc, tf, length: tTok.length * 2 + bTok.length };
      const key = `${pack}::${doc.doc_id}`;
      const existing = this._byKey.get(key);
      if (existing) {
        const idx = this._docs.indexOf(existing);
        if (idx >= 0) this._docs[idx] = entry;
        else this._docs.push(entry);
      } else {
        this._docs.push(entry);
      }
      this._byKey.set(key, entry);
      if (!this._byKey.has(`*::${doc.doc_id}`) || this._byKey.get(`*::${doc.doc_id}`) === existing) {
        this._byKey.set(`*::${doc.doc_id}`, entry);
      }
      changed = true;
    }
    if (!changed) return;
    this._df.clear();
    let totalLen = 0;
    for (const d of this._docs) {
      totalLen += d.length;
      for (const term of d.tf.keys()) this._df.set(term, (this._df.get(term) ?? 0) + 1);
    }
    this._avgLen = this._docs.length > 0 ? totalLen / this._docs.length : 1;
  }

  search(query, options = {}) {
    const { pack = null, limit = 5 } = options && typeof options === 'object' ? options : {};
    const boundedQuery = String(query ?? '').slice(0, MAX_DOCS_QUERY_CHARS);
    const qTokens = [...new Set(tokenizeText(boundedQuery))];
    if (!qTokens.length || !this._docs.length) return [];
    const k1 = 1.5;
    const b = 0.75;
    const N = this._docs.length;
    const scored = [];
    for (const d of this._docs) {
      if (pack && d.pack !== pack) continue;
      let score = 0;
      for (const term of qTokens) {
        const tf = d.tf.get(term) ?? 0;
        if (!tf) continue;
        const df = this._df.get(term) ?? 0;
        const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
        score += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (d.length / Math.max(1, this._avgLen)))));
      }
      if (score > 0) {
        scored.push({ doc_id: d.doc_id, pack: d.pack, title: d.title, url: d.url, score: Number(score.toFixed(4)), snippet: d.body.slice(0, 180) });
      }
    }
    scored.sort((a, b) => (b.score - a.score) || a.doc_id.localeCompare(b.doc_id));
    const rawLimit = Number(limit);
    const maxResults = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.max(1, Math.min(20, Math.floor(rawLimit))) : 5;
    return scored.slice(0, maxResults);
  }

  read(docId, options = {}) {
    if (typeof docId !== 'string' || docId.trim() === '') return null;
    const { pack = null, offset = 0, maxChars = 4000 } = options && typeof options === 'object' ? options : {};
    const entry = pack ? this._byKey.get(`${pack}::${docId}`) : this._byKey.get(`*::${docId}`);
    if (!entry) return null;
    const rawOffset = Number(offset);
    const start = Number.isFinite(rawOffset) && rawOffset >= 0 ? Math.floor(rawOffset) : 0;
    const rawMax = Number(maxChars);
    const len = Number.isFinite(rawMax) && rawMax > 0 ? Math.max(128, Math.min(16384, Math.floor(rawMax))) : 4000;
    const content = entry.body.slice(start, start + len);
    return { doc_id: entry.doc_id, pack: entry.pack, title: entry.title, url: entry.url, offset: start, length: content.length, total_chars: entry.body.length, truncated: start + content.length < entry.body.length, content };
  }
}

async function defaultLoadSqlite() {
  try {
    const mod = await import('node:sqlite');
    return mod?.DatabaseSync ? mod : null;
  } catch {
    return null;
  }
}

export function createDocsPackEngine(opts) {
  const { env = process.env, platform = process.platform, packsDir, sqliteLoader = defaultLoadSqlite, fallbackDocs = [] } = opts && typeof opts === 'object' ? opts : {};
  const enabled = isDocsPacksEnabled(env);
  const resolvedDir = resolvePacksDir({ env, platform, packsDir });
  let initialized = false;
  let closed = false;
  let initPromise = null;
  let backend = enabled ? 'uninitialized' : 'disabled';
  let fallbackReason = null;
  const sqliteHandles = [];
  const memoryIndex = new InMemoryDocsIndex(fallbackDocs);

  async function ensureInit() {
    if (initialized || !enabled || closed) return;
    if (!initPromise) {
      initPromise = (async () => {
        try {
          let entries = [];
          if (existsSync(resolvedDir)) {
            try { entries = readdirSync(resolvedDir, { withFileTypes: true }); } catch { entries = []; }
          }
          const dbFiles = entries
            .filter(e => e && !e.isDirectory() && typeof e.name === 'string' && e.name.endsWith('.pack.db') && e.name !== '.pack.db' && !e.name.includes('\0') && !e.name.includes('/') && !e.name.includes('\\'))
            .map(e => e.name)
            .sort()
            .map(f => ({ pack: basename(f, '.pack.db'), path: join(resolvedDir, f) }));
          let sqliteMod = null;
          try { sqliteMod = await sqliteLoader(); } catch { sqliteMod = null; }
          if (closed) return;
          if (!sqliteMod?.DatabaseSync || dbFiles.length === 0) {
            backend = 'memory-bm25';
            fallbackReason = !sqliteMod?.DatabaseSync ? 'node:sqlite unavailable' : 'no .pack.db files found';
            return;
          }
          // Keep total SQLite page cache across all packs bounded <= 8 MiB (well inside <20 MiB RAM cap)
          const perPackCacheKiB = Math.max(256, Math.floor(8192 / Math.max(1, dbFiles.length)));
          const pragmas = [
            'PRAGMA query_only = ON',
            `PRAGMA cache_size = -${perPackCacheKiB}`,
            'PRAGMA mmap_size = 0',
          ];
          let fts5Ok = true;
          for (const file of dbFiles) {
            if (closed) break;
            let db = null;
            try {
              db = new sqliteMod.DatabaseSync(toSqliteReadOnlyUri(file.path), { readOnly: true });
              for (const pragma of pragmas) db.exec(pragma);
              const probe = db.prepare("SELECT sqlite_compileoption_used('ENABLE_FTS5') AS fts5").get();
              if (probe && Number(probe.fts5) === 0) throw new Error('no such module: fts5');
              db.prepare('SELECT doc_id, title FROM docs_fts LIMIT 0').all();
              if (closed) { try { db.close(); } catch {} break; }
              sqliteHandles.push({ pack: file.pack, db });
            } catch (err) {
              if (FTS5_MISSING_RE.test(String(err?.message ?? err))) {
                fts5Ok = false;
                fallbackReason = 'no such module: fts5';
              }
              if (db) try { db.close(); } catch {}
              if (!fts5Ok) break;
            }
          }
          if (!fts5Ok || closed) {
            for (const h of sqliteHandles) try { h.db.close(); } catch {}
            sqliteHandles.length = 0;
          }
          backend = closed ? 'closed' : (fts5Ok && sqliteHandles.length > 0) ? 'sqlite-fts5' : 'memory-bm25';
        } finally {
          initialized = true;
        }
      })();
    }
    await initPromise;
  }

  return {
    tools: DOCS_TOOL_DEFINITIONS,
    get enabled() { return enabled; },
    async status() {
      await ensureInit();
      return { enabled, backend, fallbackReason, packsDir: resolvedDir };
    },
    async search(options = {}) {
      if (!enabled) return { enabled: false, backend: 'disabled', results: [], total: 0 };
      if (closed) return { enabled: true, backend: 'closed', fallbackReason, results: [], total: 0 };
      const { query, pack = null, limit = 5 } = options && typeof options === 'object' ? options : {};
      await ensureInit();
      if (closed) return { enabled: true, backend: 'closed', fallbackReason, results: [], total: 0 };
      const rawLimit = Number(limit);
      const maxResults = Number.isFinite(rawLimit) && rawLimit > 0 ? Math.max(1, Math.min(20, Math.floor(rawLimit))) : 5;
      if (backend === 'sqlite-fts5' && sqliteHandles.length > 0) {
        const qStr = sanitizeFts5Query(query);
        if (!qStr) return { enabled: true, backend, fallbackReason, results: [], total: 0 };
        const merged = [];
        for (const h of sqliteHandles) {
          if (pack && h.pack !== pack) continue;
          try {
            const rows = h.db.prepare(
              'SELECT d.doc_id, d.title, d.url, substr(d.body, 1, 180) AS snippet, bm25(docs_fts) AS rank ' +
              'FROM docs_fts JOIN docs d ON d.doc_id = docs_fts.doc_id ' +
              'WHERE docs_fts MATCH ? ORDER BY rank LIMIT ?'
            ).all(qStr, maxResults);
            for (const r of rows) {
              merged.push({
                doc_id: String(r.doc_id),
                pack: h.pack,
                title: String(r.title ?? r.doc_id),
                url: r.url ?? null,
                score: Number.isFinite(Number(r.rank)) ? Number((-Number(r.rank)).toFixed(4)) : 0,
                snippet: String(r.snippet ?? ''),
              });
            }
          } catch {
            // Skip pack on query error and let other handles proceed
          }
        }
        merged.sort((a, b) => (b.score - a.score) || a.doc_id.localeCompare(b.doc_id));
        const results = merged.slice(0, maxResults);
        return { enabled: true, backend, fallbackReason, results, total: results.length };
      }
      const results = memoryIndex.search(query, { pack, limit: maxResults });
      return { enabled: true, backend, fallbackReason, results, total: results.length };
    },
    async read(options = {}) {
      if (!enabled) return { enabled: false, backend: 'disabled', document: null };
      if (closed) return { enabled: true, backend: 'closed', document: null };
      const { doc_id, pack = null, offset = 0, max_chars = 4000 } = options && typeof options === 'object' ? options : {};
      await ensureInit();
      if (closed) return { enabled: true, backend: 'closed', document: null };
      if (typeof doc_id !== 'string' || doc_id.trim() === '') {
        return { enabled: true, backend, document: null };
      }
      if (backend === 'sqlite-fts5' && sqliteHandles.length > 0) {
        const rawOffset = Number(offset);
        const start = Number.isFinite(rawOffset) && rawOffset >= 0 ? Math.floor(rawOffset) : 0;
        const rawMax = Number(max_chars);
        const len = Number.isFinite(rawMax) && rawMax > 0 ? Math.max(128, Math.min(16384, Math.floor(rawMax))) : 4000;
        for (const h of sqliteHandles) {
          if (pack && h.pack !== pack) continue;
          let row = null;
          try {
            row = h.db.prepare('SELECT doc_id, title, url, body FROM docs WHERE doc_id = ? LIMIT 1').get(doc_id);
          } catch {
            continue;
          }
          if (row) {
            const body = String(row.body ?? '');
            const content = body.slice(start, start + len);
            return {
              enabled: true,
              backend,
              document: {
                doc_id: String(row.doc_id),
                pack: h.pack,
                title: String(row.title ?? row.doc_id),
                url: row.url ?? null,
                offset: start,
                length: content.length,
                total_chars: body.length,
                truncated: start + content.length < body.length,
                content,
              },
            };
          }
        }
        return { enabled: true, backend, document: null };
      }
      return { enabled: true, backend, document: memoryIndex.read(doc_id, { pack, offset, maxChars: max_chars }) };
    },
    close() {
      closed = true;
      for (const h of sqliteHandles) try { h.db.close(); } catch {}
      sqliteHandles.length = 0;
      if (enabled) backend = 'closed';
    },
  };
}
