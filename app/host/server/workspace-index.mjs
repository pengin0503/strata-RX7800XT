/**
 * Strata Hybrid Workspace Code & Symbol Index (Tier 1 Retrieval).
 *
 * Indexes workspace source & documentation files into `<dataDir>/memory/workspaces/<hash>.db`
 * (never polluting the user's git tree). Combines:
 *   1. Exact / prefix AST-lite Symbol Graph matching (`symbols` table)
 *   2. Lexical SQLite FTS5 BM25 ranking (`chunks_fts` table)
 *   3. Dense 256-dim Int8 Semantic Vector similarity (`chunks` table)
 * fused via Reciprocal Rank Fusion (RRF) with contextual `File | Scope | Lines` provenance headers.
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync } from 'node:fs';
import { extname, isAbsolute, join, resolve } from 'node:path';

let DatabaseSync = null;
try {
  ({ DatabaseSync } = await import('node:sqlite'));
} catch {
  DatabaseSync = null;
}

const BACKSLASH_RE = /\\/g;
const TRAILING_SLASH_RE = /\/+$/;
const TOKEN_RE = /[\p{L}\p{N}_]{2,}/gu;
const MD_EXT_RE = /\.mdx?$/i;
const LINE_SPLIT_RE = /\r?\n/;
const NUL_RE = /\0/g;
const QUOTE_NUL_RE = /["\0]/g;
const LIKE_ESCAPE_RE = /[\\%_]/g;
const WIN_DRIVE_RE = /^[A-Za-z]:[\\/]/;
const PATH_SEP_RE = /[\\/]/;

let cosineInt8;
let embedTextInt8;
let normalizeWorkspaceKey;
try {
  ({ cosineInt8, embedTextInt8, normalizeWorkspaceKey } = await import('./cognitive-memory.mjs'));
} catch {
  normalizeWorkspaceKey = (workspacePath) => {
    if (!workspacePath || typeof workspacePath !== 'string' || workspacePath.includes('\0') || !workspacePath.trim()) return '';
    const resolved = resolve(workspacePath.trim()).replace(BACKSLASH_RE, '/').replace(TRAILING_SLASH_RE, '');
    return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
  };
  embedTextInt8 = (text) => {
    const accum = new Float32Array(256);
    const words = String(text ?? '').toLowerCase().match(TOKEN_RE) ?? [];
    for (let wi = 0; wi < words.length; wi++) {
      const w = words[wi];
      let h1 = (0x811c9dc5 ^ 17) >>> 0;
      let h2 = (0x811c9dc5 ^ 131) >>> 0;
      for (let i = 0; i < w.length; i++) {
        const c = w.charCodeAt(i);
        h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
        h2 = Math.imul(h2 ^ c, 0x01000193) >>> 0;
      }
      accum[h1 & 255] += (h2 & 1) === 0 ? 2.0 : -2.0;
    }
    let normSq = 0;
    for (let i = 0; i < 256; i++) normSq += accum[i] * accum[i];
    const out = new Int8Array(256);
    if (normSq <= 1e-9) return out;
    const inv = 127 / Math.sqrt(normSq);
    for (let i = 0; i < 256; i++) out[i] = Math.max(-127, Math.min(127, Math.round(accum[i] * inv)));
    return out;
  };
  cosineInt8 = (a, b) => {
    if (!a || !b || a.length !== 256 || b.length !== 256) return 0;
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < 256; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return na === 0 || nb === 0 ? 0 : dot / Math.sqrt(na * nb);
  };
}

const VECTOR_DIM = 256;
const RRF_K = 60;
const MAX_FILES = 2500;
const MAX_FILE_BYTES = 512 * 1024;
const CHUNK_LINES = 45;
const CHUNK_OVERLAP = 6;
const CHUNK_SNAP_OFFSET = Math.floor(CHUNK_LINES * 0.6);
const SYNC_TTL_MS = 3_000;

const SKIP_DIRS = new Set([
  '.git', '.hg', '.svn', 'node_modules', 'dist', 'build', 'out', 'target',
  '.next', '.nuxt', '.svelte-kit', '.turbo', '.cache', '.venv', 'venv',
  '__pycache__', '.pytest_cache', '.mypy_cache', 'coverage', 'vendor',
]);

const INDEXABLE_EXTS = new Set([
  '.js', '.mjs', '.cjs', '.ts', '.tsx', '.jsx', '.py', '.pyi',
  '.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.cu', '.cuh', '.metal',
  '.rs', '.go', '.java', '.kt', '.swift', '.cs', '.rb', '.php', '.lua',
  '.sh', '.ps1', '.sql', '.graphql', '.proto', '.toml', '.yaml', '.yml',
  '.json', '.md', '.mdx', '.txt', '.css', '.html',
]);

const CODE_SYMBOL_PATTERNS = [
  { kind: 'class', re: /^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?(?:class|struct|interface|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)/ },
  { kind: 'function', re: /^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\*?|def|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)/ },
  { kind: 'const', re: /^\s*export\s+(?:const|let|var|type)\s+([A-Za-z_][A-Za-z0-9_]*)/ },
  { kind: 'method', re: /^\s*(?:async\s+|static\s+|public\s+|private\s+|protected\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*\{/ },
];
const MD_SYMBOL_PATTERNS = [
  { kind: 'heading', re: /^#{1,3}\s+(.+?)\s*$/ },
];

const RESERVED_METHOD_NAMES = new Set(['if', 'for', 'while', 'switch', 'catch', 'return', 'sizeof']);

function normalizePathCheck(p) {
  return String(p ?? '').replace(BACKSLASH_RE, '/').replace(TRAILING_SLASH_RE, '').toLowerCase();
}

function compileBlockedFolders(blockedFolders = []) {
  if (!Array.isArray(blockedFolders) || !blockedFolders.length) return [];
  const compiled = [];
  for (let i = 0; i < blockedFolders.length; i++) {
    const entry = blockedFolders[i];
    const forms = Array.isArray(entry?.forms) ? entry.forms : typeof entry === 'string' ? [entry] : entry?.path ? [entry.path] : [];
    for (let j = 0; j < forms.length; j++) {
      const b = normalizePathCheck(forms[j]);
      if (b) compiled.push(b);
    }
  }
  return compiled;
}

function isBlockedNormalized(absPath, compiledBlocked) {
  if (!compiledBlocked.length) return false;
  const norm = normalizePathCheck(absPath);
  for (let i = 0; i < compiledBlocked.length; i++) {
    const b = compiledBlocked[i];
    if (norm === b || (norm.length > b.length && norm.charCodeAt(b.length) === 47 && norm.startsWith(b))) return true;
  }
  return false;
}

export function extractSymbolsAndScopes(relPath, lines) {
  const patterns = MD_EXT_RE.test(relPath) ? MD_SYMBOL_PATTERNS : CODE_SYMBOL_PATTERNS;
  const symbols = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line || line.length > 240) continue;
    for (let p = 0; p < patterns.length; p++) {
      const { kind, re } = patterns[p];
      const m = re.exec(line);
      if (!m) continue;
      const name = m[1].trim().slice(0, 100);
      if (!name || RESERVED_METHOD_NAMES.has(name)) continue;
      symbols.push({ name, kind, line: i + 1 });
      break;
    }
  }
  return symbols;
}

export function chunkSourceFile(relPath, content) {
  const src = String(content ?? '');
  const lines = src.split(LINE_SPLIT_RE);
  const symbols = extractSymbolsAndScopes(relPath, lines);
  const chunks = [];
  if (!lines.length || !src.trim()) return { symbols, chunks };

  let symIdx = -1;
  const symLen = symbols.length;
  for (let start = 0; start < lines.length;) {
    let end = Math.min(lines.length, start + CHUNK_LINES);
    if (end < lines.length) {
      // Snap chunk break to a blank line or symbol boundary near the end of the window
      const minProbe = start + CHUNK_SNAP_OFFSET;
      for (let probe = end; probe > minProbe; probe--) {
        if (!lines[probe - 1].trim()) { end = probe; break; }
      }
    }
    const startLine = start + 1;
    const endLine = end;
    while (symIdx + 1 < symLen && symbols[symIdx + 1].line <= endLine) symIdx++;
    const activeScope = symIdx >= 0 ? `${symbols[symIdx].kind} ${symbols[symIdx].name}` : '';
    const body = lines.slice(start, end).join('\n').trim();
    if (body) {
      const header = `File: ${relPath}${activeScope ? ` | Scope: ${activeScope}` : ''} | Lines: L${startLine}-L${endLine}`;
      chunks.push({
        relPath,
        scope: activeScope,
        startLine,
        endLine,
        header,
        body: body.slice(0, 3200),
      });
    }
    if (end >= lines.length) break;
    start = Math.max(start + 1, end - CHUNK_OVERLAP);
  }
  return { symbols, chunks };
}

function toFtsQuery(query) {
  const normalized = String(query ?? '').replace(NUL_RE, '').normalize('NFKC').toLowerCase();
  const matches = normalized.match(TOKEN_RE);
  if (!matches) return '';
  const seen = new Set();
  const parts = [];
  for (let i = 0; i < matches.length && parts.length < 16; i++) {
    const t = matches[i].replace(QUOTE_NUL_RE, '');
    if (t.length >= 2 && !seen.has(t)) {
      seen.add(t);
      parts.push(`"${t}"*`);
    }
  }
  return parts.join(' OR ');
}

function escapeLike(value) {
  return String(value ?? '').replace(LIKE_ESCAPE_RE, '\\$&');
}

function isSafeRelPath(rel) {
  if (typeof rel !== 'string' || rel.length === 0 || rel.includes('\0')) return false;
  if (isAbsolute(rel) || rel.charCodeAt(0) === 92 || WIN_DRIVE_RE.test(rel)) return false;
  if (!rel.includes('..')) return true;
  const parts = rel.split(PATH_SEP_RE);
  for (let i = 0; i < parts.length; i++) {
    if (parts[i] === '..') return false;
  }
  return true;
}

export function createWorkspaceIndexManager(opts) {
  const { dataDir, maxOpenDbs = 4 } = opts && typeof opts === 'object' ? opts : {};
  if (typeof dataDir !== 'string' || !dataDir.trim() || dataDir.includes('\0')) {
    throw new Error('A valid dataDir is required for workspace index.');
  }
  const rootDir = join(dataDir, 'memory', 'workspaces');
  const openDbs = new Map();
  const rawLimit = Number(maxOpenDbs);
  const dbLimit = Number.isFinite(rawLimit) && rawLimit >= 1 ? Math.min(32, Math.floor(rawLimit)) : 4;

  function dbPathForKey(wsKey) {
    const hash = createHash('sha256').update(wsKey).digest('hex').slice(0, 16);
    return join(rootDir, `ws_${hash}.db`);
  }

  function openWorkspaceDb(workspacePath) {
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) throw new Error('A valid workspace folder is required for workspace_search.');
    const cached = openDbs.get(wsKey);
    if (cached) {
      openDbs.delete(wsKey);
      openDbs.set(wsKey, cached);
      return cached;
    }

    mkdirSync(rootDir, { recursive: true });
    while (openDbs.size >= dbLimit) {
      const oldestKey = openDbs.keys().next().value;
      const oldest = openDbs.get(oldestKey);
      openDbs.delete(oldestKey);
      try { oldest?.db?.close(); } catch { /* ignore */ }
    }

    if (!DatabaseSync) {
      throw new Error('Workspace SQLite index requires node:sqlite (Node 22.5+).');
    }
    const dbPath = dbPathForKey(wsKey);
    const db = new DatabaseSync(dbPath);
    let stmts;
    try {
      db.exec(`
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        CREATE TABLE IF NOT EXISTS files (
          rel_path TEXT PRIMARY KEY,
          mtime_ms INTEGER NOT NULL,
          size INTEGER NOT NULL,
          sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS symbols (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          rel_path TEXT NOT NULL,
          name TEXT NOT NULL,
          name_lower TEXT NOT NULL,
          kind TEXT NOT NULL,
          line INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_symbols_lower ON symbols(name_lower);
        CREATE INDEX IF NOT EXISTS idx_symbols_path ON symbols(rel_path);
        CREATE TABLE IF NOT EXISTS chunks (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          rel_path TEXT NOT NULL,
          scope TEXT NOT NULL,
          start_line INTEGER NOT NULL,
          end_line INTEGER NOT NULL,
          header TEXT NOT NULL,
          body TEXT NOT NULL,
          embedding BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(rel_path);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
          chunk_id UNINDEXED,
          rel_path,
          scope,
          body
        );
      `);
      stmts = {
        stmtCountChunks: db.prepare('SELECT COUNT(*) AS c FROM chunks'),
        stmtCountFiles: db.prepare('SELECT COUNT(*) AS c FROM files'),
        stmtExistingFiles: db.prepare('SELECT rel_path, mtime_ms, size, sha256 FROM files'),
        stmtDelFile: db.prepare('DELETE FROM files WHERE rel_path = ?'),
        stmtDelSyms: db.prepare('DELETE FROM symbols WHERE rel_path = ?'),
        stmtGetChunkIds: db.prepare('SELECT id FROM chunks WHERE rel_path = ?'),
        stmtDelChunkFts: db.prepare('DELETE FROM chunks_fts WHERE chunk_id = ?'),
        stmtDelChunks: db.prepare('DELETE FROM chunks WHERE rel_path = ?'),
        stmtUpsertFile: db.prepare('INSERT OR REPLACE INTO files (rel_path, mtime_ms, size, sha256) VALUES (?, ?, ?, ?)'),
        stmtInsSym: db.prepare('INSERT INTO symbols (rel_path, name, name_lower, kind, line) VALUES (?, ?, ?, ?, ?)'),
        stmtInsChunk: db.prepare('INSERT INTO chunks (rel_path, scope, start_line, end_line, header, body, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)'),
        stmtInsFts: db.prepare('INSERT INTO chunks_fts (chunk_id, rel_path, scope, body) VALUES (?, ?, ?, ?)'),
        stmtAllChunks: db.prepare('SELECT id, rel_path, scope, start_line, end_line, embedding FROM chunks'),
        stmtFilteredChunks: db.prepare("SELECT id, rel_path, scope, start_line, end_line, embedding FROM chunks WHERE lower(rel_path) LIKE ? ESCAPE '\\'"),
        stmtSym: db.prepare("SELECT rel_path, name, kind, line FROM symbols WHERE name_lower = ? OR name_lower LIKE ? ESCAPE '\\' LIMIT 25"),
        stmtFts: db.prepare(`
          SELECT chunk_id, bm25(chunks_fts, 0.0, 2.5, 2.0, 1.0) AS score
          FROM chunks_fts
          WHERE chunks_fts MATCH ?
          ORDER BY score ASC
          LIMIT 60
        `),
      };
    } catch (err) {
      try { db.close(); } catch { /* ignore */ }
      throw err;
    }
    const handle = { db, dbPath, stmts, lastSyncMs: 0 };
    openDbs.set(wsKey, handle);
    return handle;
  }

  function walkWorkspace(rootPath, compiledBlocked) {
    const found = [];
    const hasBlocked = compiledBlocked.length > 0;
    const walk = (dir, relPrefix, depth) => {
      if (depth > 8 || found.length >= MAX_FILES) return;
      if (hasBlocked && isBlockedNormalized(dir, compiledBlocked)) return;
      let entries;
      try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return; }
      for (let i = 0; i < entries.length; i++) {
        if (found.length >= MAX_FILES) break;
        const entry = entries[i];
        const name = entry.name;
        const isDir = entry.isDirectory();
        if (name.charCodeAt(0) === 46 && name !== '.env.example') {
          if (isDir) continue;
        }
        const full = join(dir, name);
        if (hasBlocked && isBlockedNormalized(full, compiledBlocked)) continue;
        if (isDir) {
          if (SKIP_DIRS.has(name)) continue;
          const nextRel = relPrefix ? `${relPrefix}/${name}` : name;
          walk(full, nextRel, depth + 1);
        } else if (entry.isFile()) {
          const ext = extname(name).toLowerCase();
          if (!INDEXABLE_EXTS.has(ext)) continue;
          try {
            const st = statSync(full);
            if (st.size === 0 || st.size > MAX_FILE_BYTES) continue;
            const rel = relPrefix ? `${relPrefix}/${name}` : name;
            if (!isSafeRelPath(rel)) continue;
            found.push({ full, rel, mtimeMs: Math.round(st.mtimeMs), size: st.size });
          } catch { /* skip unreadable */ }
        }
      }
    };
    walk(rootPath, '', 0);
    return found;
  }

  function syncWorkspace(workspacePath, opts) {
    const { blockedFolders = [], force = false } = opts && typeof opts === 'object' ? opts : {};
    if (typeof workspacePath !== 'string' || !workspacePath.trim() || workspacePath.includes('\0')) {
      return { indexedFiles: 0, updatedFiles: 0, totalChunks: 0 };
    }
    const rootPath = resolve(workspacePath);
    try {
      if (!statSync(rootPath).isDirectory()) return { indexedFiles: 0, updatedFiles: 0, totalChunks: 0 };
    } catch {
      return { indexedFiles: 0, updatedFiles: 0, totalChunks: 0 };
    }
    const handle = openWorkspaceDb(rootPath);
    const { db, stmts } = handle;
    const now = Date.now();
    if (!force && now - handle.lastSyncMs < SYNC_TTL_MS) {
      const countRow = stmts.stmtCountChunks.get();
      const fileRow = stmts.stmtCountFiles.get();
      return { indexedFiles: Number(fileRow?.c ?? 0), updatedFiles: 0, totalChunks: Number(countRow?.c ?? 0) };
    }

    const compiledBlocked = compileBlockedFolders(blockedFolders);
    const diskFiles = walkWorkspace(rootPath, compiledBlocked);
    const existingRows = stmts.stmtExistingFiles.all();
    const existingMap = new Map();
    for (let i = 0; i < existingRows.length; i++) existingMap.set(existingRows[i].rel_path, existingRows[i]);
    const seenPaths = new Set();

    const dropFileChunks = rel => {
      const ids = stmts.stmtGetChunkIds.all(rel);
      for (let i = 0; i < ids.length; i++) stmts.stmtDelChunkFts.run(ids[i].id);
      stmts.stmtDelChunks.run(rel);
      stmts.stmtDelSyms.run(rel);
    };

    let updatedFiles = 0;
    db.exec('BEGIN');
    try {
      for (let i = 0; i < diskFiles.length; i++) {
        const file = diskFiles[i];
        seenPaths.add(file.rel);
        const prev = existingMap.get(file.rel);
        if (prev && prev.mtime_ms === file.mtimeMs && prev.size === file.size) continue;

        let buf;
        try { buf = readFileSync(file.full); } catch { continue; }
        if (buf.includes(0)) continue; // skip binary files disguised with text extensions
        const sha = createHash('sha256').update(buf).digest('hex').slice(0, 24);
        if (prev && prev.sha256 === sha) {
          stmts.stmtUpsertFile.run(file.rel, file.mtimeMs, file.size, sha);
          continue;
        }

        dropFileChunks(file.rel);
        const content = buf.toString('utf8');
        const { symbols, chunks } = chunkSourceFile(file.rel, content);
        stmts.stmtUpsertFile.run(file.rel, file.mtimeMs, file.size, sha);
        for (let s = 0; s < symbols.length; s++) {
          const sym = symbols[s];
          stmts.stmtInsSym.run(file.rel, sym.name, sym.name.toLowerCase(), sym.kind, sym.line);
        }
        for (let c = 0; c < chunks.length; c++) {
          const ch = chunks[c];
          const vec = embedTextInt8(`${ch.header}\n${ch.body}`);
          const vecBuf = Buffer.from(vec.buffer, vec.byteOffset, vec.byteLength);
          const info = stmts.stmtInsChunk.run(ch.relPath, ch.scope, ch.startLine, ch.endLine, ch.header, ch.body, vecBuf);
          stmts.stmtInsFts.run(Number(info.lastInsertRowid), ch.relPath, ch.scope, ch.body);
        }
        updatedFiles++;
      }

      for (let i = 0; i < existingRows.length; i++) {
        const prev = existingRows[i];
        if (!seenPaths.has(prev.rel_path)) {
          dropFileChunks(prev.rel_path);
          stmts.stmtDelFile.run(prev.rel_path);
          updatedFiles++;
        }
      }
      db.exec('COMMIT');
    } catch (err) {
      try { db.exec('ROLLBACK'); } catch { /* ignore */ }
      throw err;
    }

    handle.lastSyncMs = Date.now();
    const totalChunks = Number(stmts.stmtCountChunks.get()?.c ?? 0);
    return { indexedFiles: diskFiles.length, updatedFiles, totalChunks };
  }

  function searchWorkspace(opts) {
    const { workspacePath, query, pathFilter = null, limit = 6, blockedFolders = [] } = opts && typeof opts === 'object' ? opts : {};
    const trimmed = String(query ?? '').replace(NUL_RE, '').trim();
    if (!trimmed) throw new Error('Enter a search query for workspace_search.');
    if (typeof workspacePath !== 'string' || !workspacePath.trim() || workspacePath.includes('\0')) {
      throw new Error('A valid workspace folder is required for workspace_search.');
    }
    const rootPath = resolve(workspacePath);
    const compiledBlocked = compileBlockedFolders(blockedFolders);
    const hasBlocked = compiledBlocked.length > 0;
    if (hasBlocked && isBlockedNormalized(rootPath, compiledBlocked)) {
      throw new Error('This folder is blocked in Settings → Tools.');
    }
    try {
      if (!statSync(rootPath).isDirectory()) return { stats: { indexedFiles: 0, updatedFiles: 0, totalChunks: 0 }, results: [] };
    } catch {
      return { stats: { indexedFiles: 0, updatedFiles: 0, totalChunks: 0 }, results: [] };
    }
    const stats = syncWorkspace(rootPath, { blockedFolders });
    const { db, stmts } = openWorkspaceDb(rootPath);
    const rawMax = Number(limit);
    const maxOut = Number.isFinite(rawMax) && rawMax > 0 ? Math.max(1, Math.min(20, Math.floor(rawMax))) : 6;
    const filterNorm = pathFilter ? String(pathFilter).replace(NUL_RE, '').replace(BACKSLASH_RE, '/').toLowerCase() : null;

    // Phase 1: lightweight metadata + Int8 embeddings only (no header/body strings loaded into V8)
    const allChunks = filterNorm
      ? stmts.stmtFilteredChunks.all(`%${escapeLike(filterNorm)}%`)
      : stmts.stmtAllChunks.all();
    const validChunks = [];
    const chunkById = new Map();
    const chunksByFile = new Map();
    for (let i = 0; i < allChunks.length; i++) {
      const c = allChunks[i];
      if (!isSafeRelPath(c.rel_path)) continue;
      if (hasBlocked && isBlockedNormalized(join(rootPath, c.rel_path), compiledBlocked)) continue;
      validChunks.push(c);
      chunkById.set(c.id, c);
      let list = chunksByFile.get(c.rel_path);
      if (!list) { list = []; chunksByFile.set(c.rel_path, list); }
      list.push(c);
    }
    if (!validChunks.length) return { stats, results: [] };

    const rrf = new Map();
    const addRank = (id, rank, weight = 1.0) => {
      if (!chunkById.has(id)) return;
      rrf.set(id, (rrf.get(id) ?? 0) + weight / (RRF_K + rank));
    };

    // 1. Symbol-Graph Exact & Prefix Match Boost
    const qLower = trimmed.toLowerCase();
    const queryTokens = (qLower.match(TOKEN_RE) ?? []).slice(0, 8);
    if (queryTokens.length) {
      for (let t = 0; t < queryTokens.length; t++) {
        const tok = queryTokens[t];
        const symHits = stmts.stmtSym.all(tok, `${escapeLike(tok)}%`);
        for (let sIdx = 0; sIdx < symHits.length; sIdx++) {
          const sym = symHits[sIdx];
          const fileChunks = chunksByFile.get(sym.rel_path);
          if (!fileChunks) continue;
          const exact = sym.name.toLowerCase() === tok;
          const weight = exact ? 1.8 : 1.1;
          for (let ci = 0; ci < fileChunks.length; ci++) {
            const ch = fileChunks[ci];
            if (sym.line >= ch.start_line && sym.line <= ch.end_line) {
              addRank(ch.id, sIdx + 1, weight);
            }
          }
        }
      }
    }

    // 2. Lexical FTS5 BM25 Ranking
    const ftsQuery = toFtsQuery(trimmed);
    if (ftsQuery) {
      try {
        const ftsRows = stmts.stmtFts.all(ftsQuery);
        for (let idx = 0; idx < ftsRows.length; idx++) {
          addRank(Number(ftsRows[idx].chunk_id), idx + 1, 1.4);
        }
      } catch { /* fallback to vector */ }
    }

    // 3. Dense 256-dim Int8 Semantic Vector Ranking
    const qVec = embedTextInt8(trimmed);
    const vecScored = [];
    for (let i = 0; i < validChunks.length; i++) {
      const ch = validChunks[i];
      const emb = ch.embedding;
      if (!emb || !emb.buffer || emb.byteLength < VECTOR_DIM) continue;
      const cVec = new Int8Array(emb.buffer, emb.byteOffset, VECTOR_DIM);
      const sim = cosineInt8(qVec, cVec);
      if (Number.isFinite(sim) && sim > 0.08) vecScored.push({ id: ch.id, sim });
    }
    vecScored.sort((a, b) => b.sim - a.sim);
    const vecCap = Math.min(vecScored.length, 60);
    for (let idx = 0; idx < vecCap; idx++) {
      const x = vecScored[idx];
      addRank(x.id, idx + 1, 1.0 + x.sim * 0.5);
    }

    // 4. Filename match boost (evaluated once per file rather than per chunk)
    const longTokens = queryTokens.filter(t => t.length >= 4);
    for (const [relPath, fileChunks] of chunksByFile) {
      const relLower = relPath.toLowerCase();
      let matched = relLower.includes(qLower);
      if (!matched) {
        for (let t = 0; t < longTokens.length; t++) {
          if (relLower.includes(longTokens[t])) { matched = true; break; }
        }
      }
      if (matched) {
        for (let ci = 0; ci < fileChunks.length; ci++) addRank(fileChunks[ci].id, 3, 0.75);
      }
    }

    // Deduplicate excessive chunks from the same file (at most 2 per file unless filtered)
    const perFile = new Map();
    const winners = [];
    const ranked = [...rrf.entries()].sort((a, b) => b[1] - a[1]);
    for (let i = 0; i < ranked.length; i++) {
      const [id, score] = ranked[i];
      const ch = chunkById.get(id);
      const count = perFile.get(ch.rel_path) ?? 0;
      if (!filterNorm && count >= 2) continue;
      perFile.set(ch.rel_path, count + 1);
      winners.push({ id, score, ch });
      if (winners.length >= maxOut) break;
    }
    if (!winners.length) return { stats, results: [] };

    // Phase 2: hydrate header, body, end_line ONLY for the winning <= maxOut chunks
    const placeholders = winners.map(() => '?').join(', ');
    const hydratedRows = db.prepare(`SELECT id, end_line, header, body FROM chunks WHERE id IN (${placeholders})`)
      .all(...winners.map(w => w.id));
    const hydratedById = new Map();
    for (let i = 0; i < hydratedRows.length; i++) hydratedById.set(hydratedRows[i].id, hydratedRows[i]);

    const results = [];
    for (let i = 0; i < winners.length; i++) {
      const { id, score, ch } = winners[i];
      const full = hydratedById.get(id);
      if (!full) continue;
      results.push({
        file: ch.rel_path,
        scope: ch.scope || null,
        startLine: ch.start_line,
        endLine: full.end_line,
        header: full.header,
        score: Number.isFinite(score) ? Number(score.toFixed(4)) : 0,
        snippet: full.body,
      });
    }
    return { stats, results };
  }

  function removeWorkspace(workspacePath) {
    const wsKey = normalizeWorkspaceKey(workspacePath);
    if (!wsKey) return false;
    const cached = openDbs.get(wsKey);
    if (cached) {
      openDbs.delete(wsKey);
      try { cached.db.close(); } catch { /* ignore */ }
    }
    const dbPath = cached?.dbPath ?? dbPathForKey(wsKey);
    let removed = false;
    for (const suffix of ['', '-wal', '-shm']) {
      const target = `${dbPath}${suffix}`;
      if (existsSync(target)) {
        try { rmSync(target, { force: true }); removed = true; } catch { /* ignore */ }
      }
    }
    return removed;
  }

  function close() {
    for (const { db } of openDbs.values()) {
      try { db.close(); } catch { /* ignore */ }
    }
    openDbs.clear();
  }

  return { syncWorkspace, searchWorkspace, removeWorkspace, close, _openCount: () => openDbs.size };
}
