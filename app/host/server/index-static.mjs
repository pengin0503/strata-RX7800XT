/**
 * Static asset serving and Linux desktop runtime safety helpers for the Strata host.
 *
 * Centralizes:
 * - Node 18-compatible AbortSignal composition (`combineAbortSignals`), replacing `AbortSignal.any` (Node 20.3+)
 * - Safe JSON object parsing & request body reading (`readJsonObject`, `safeParseJsonObject`) to prevent `JSON.parse("null")` crashes
 * - Path traversal, NUL-byte, percent-decoding, and symlink escape guards (`safeDecodeURIComponent`, `isPathInsideRoot`)
 * - Leak-free file streaming (`streamFileToResponse`) with `error` + `close` FD cleanup
 * - Safe SSE writing (`safeSseWrite`, `safeResEnd`) when clients disconnect mid-stream
 */
import { randomBytes } from 'node:crypto';
import { createReadStream, existsSync, readFileSync, realpathSync, statSync } from 'node:fs';
import { dirname, basename, extname, join, resolve, sep } from 'node:path';
import { InvalidJsonError, error, readBody } from './util.mjs';

export const STATIC_MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.mp4': 'video/mp4',
  '.webm': 'video/webm',
  '.ico': 'image/x-icon',
  '.map': 'application/json; charset=utf-8',
  '.pdf': 'application/pdf',
  '.md': 'text/markdown; charset=utf-8',
};

const escapeHtml = (value) => String(value).replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

/**
 * Node 18-compatible replacement for `AbortSignal.any(...)` (added in Node 20.3.0).
 * Returns `{ signal, cleanup }`; callers should invoke `cleanup()` in a `finally` block
 * so abort listeners on long-lived parent signals never leak.
 */
export function combineAbortSignals(signals) {
  const active = (Array.isArray(signals) ? signals : []).filter(Boolean);
  if (active.length === 0) {
    return { signal: new AbortController().signal, cleanup: () => {} };
  }
  if (active.length === 1) {
    return { signal: active[0], cleanup: () => {} };
  }
  const controller = new AbortController();
  for (const sig of active) {
    if (sig.aborted) {
      controller.abort(sig.reason);
      return { signal: controller.signal, cleanup: () => {} };
    }
  }
  const cleanups = [];
  const cleanup = () => {
    while (cleanups.length) {
      try { cleanups.pop()(); } catch { /* ignore */ }
    }
  };
  for (const sig of active) {
    const onAbort = () => {
      cleanup();
      if (!controller.signal.aborted) controller.abort(sig.reason);
    };
    sig.addEventListener('abort', onAbort, { once: true });
    cleanups.push(() => sig.removeEventListener('abort', onAbort));
  }
  return { signal: controller.signal, cleanup };
}

/**
 * Decode a URI component safely, rejecting malformed `%` sequences and embedded NUL bytes (`\0`).
 */
export function safeDecodeURIComponent(value) {
  if (typeof value !== 'string') return { ok: false, value: '' };
  try {
    const decoded = decodeURIComponent(value);
    if (decoded.includes('\0')) return { ok: false, value: '' };
    return { ok: true, value: decoded };
  } catch {
    return { ok: false, value: '' };
  }
}

/**
 * Parse a JSON string and ensure the result is a non-null plain object (not `null`, array, or primitive).
 */
export function safeParseJsonObject(raw, fallback = null) {
  if (typeof raw !== 'string') return fallback;
  try {
    const parsed = JSON.parse(raw);
    if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed;
    return fallback;
  } catch {
    return fallback;
  }
}

/**
 * Read a JSON request body and verify it is a non-null plain object.
 * Prevents `JSON.parse("null")`, `"string"`, `123`, or `[]` from causing TypeErrors in route handlers.
 */
export async function readJsonObject(req, limit = 4 * 1024 * 1024) {
  const body = await readBody(req, limit);
  if (body === null || typeof body !== 'object' || Array.isArray(body)) {
    throw new InvalidJsonError('Body must be a JSON object');
  }
  return body;
}

/**
 * Verify `candidatePath` stays inside `rootDir` (rejecting NUL bytes, sibling-prefix bypasses
 * like `/dist-evil` matching `/dist`, and symlink escapes when the target exists).
 */
export function isPathInsideRoot(candidatePath, rootDir) {
  if (typeof candidatePath !== 'string' || typeof rootDir !== 'string') return false;
  if (candidatePath.includes('\0') || rootDir.includes('\0')) return false;
  const resolvedRoot = resolve(rootDir);
  const resolvedTarget = resolve(candidatePath);
  const rootPrefix = resolvedRoot.endsWith(sep) ? resolvedRoot : resolvedRoot + sep;
  if (resolvedTarget !== resolvedRoot && !resolvedTarget.startsWith(rootPrefix)) return false;
  if (existsSync(resolvedRoot)) {
    try {
      const realRoot = realpathSync(resolvedRoot);
      const realPrefix = realRoot.endsWith(sep) ? realRoot : realRoot + sep;
      let probe = resolvedTarget;
      while (!existsSync(probe)) {
        const parent = dirname(probe);
        if (parent === probe) break;
        probe = parent;
      }
      if (existsSync(probe)) {
        const realProbe = realpathSync(probe);
        if (realProbe !== realRoot && !realProbe.startsWith(realPrefix)) return false;
      }
    } catch {
      return false;
    }
  }
  return true;
}

/**
 * Write a chunk to an SSE/NDJSON response only when the socket is still open.
 * Returns `true` if written, `false` if the client already disconnected.
 */
export function safeSseWrite(res, chunk) {
  if (!res || res.writableEnded || res.destroyed || res.closed) return false;
  try {
    res.write(chunk);
    return true;
  } catch {
    return false;
  }
}

/** End an HTTP response safely without throwing if already ended/destroyed. */
export function safeResEnd(res) {
  if (!res || res.writableEnded || res.destroyed) return;
  try { res.end(); } catch { /* ignore */ }
}

/**
 * Stream a local file to an HTTP response with full error handling and client-disconnect FD cleanup.
 * Prevents leaked file descriptors on Linux when a browser aborts a download or range request.
 */
export function streamFileToResponse(req, res, filePath, { status = 200, headers = {}, start, end } = {}) {
  res.writeHead(status, headers);
  if (req.method === 'HEAD') {
    safeResEnd(res);
    return;
  }
  const opts = Number.isSafeInteger(start) && Number.isSafeInteger(end) && start >= 0 && end >= start
    ? { start, end }
    : undefined;
  const stream = createReadStream(filePath, opts);
  const cleanup = () => {
    if (!stream.destroyed) stream.destroy();
  };
  res.once('close', cleanup);
  req.once('close', () => {
    if (!res.writableEnded) cleanup();
  });
  stream.once('error', () => {
    cleanup();
    if (!res.headersSent) {
      error(res, 500, 'Could not read file.');
    } else {
      safeResEnd(res);
    }
  });
  stream.pipe(res);
}

/**
 * Create the static file handler for the built web app (`DIST`).
 */
export function createStaticHandler({ distDir, guard }) {
  const resolvedDist = resolve(distDir);

  return async function staticFile(req, res, rawPath) {
    if (!existsSync(resolvedDist)) {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(
        `<!doctype html><meta charset="utf-8"><title>Strata</title>
       <body style="font:16px/1.6 -apple-system,system-ui;background:#0e1113;color:#eef1f3;padding:48px">
       <h1 style="margin:0 0 8px">Strata host is running</h1>
       <p style="color:#8e979f">No built web app found at <code>${escapeHtml(resolvedDist)}</code>.</p>
       <p>For development run <code>npm run dev</code> (Vite on :5199 proxies /api here).<br>
       For a single port run <code>npm run build:web &amp;&amp; npm run serve</code>.</p>
       <p style="color:#8e979f">API: <a style="color:#4ade80" href="/api/health">/api/health</a> ·
       <a style="color:#4ade80" href="/api/hardware">/api/hardware</a> ·
       <a style="color:#4ade80" href="/v1/models">/v1/models</a></p></body>`,
      );
      return;
    }

    const decoded = safeDecodeURIComponent(rawPath);
    if (!decoded.ok) return error(res, 400, 'Invalid path');
    const cleanPath = decoded.value.replace(/\\/g, '/');
    const relPath = cleanPath.replace(/^\/+/, '');
    let file = resolve(resolvedDist, relPath);
    if (!isPathInsideRoot(file, resolvedDist)) return error(res, 403, 'Forbidden');

    let stats = null;
    if (existsSync(file)) {
      try { stats = statSync(file); } catch { stats = null; }
    }
    if (!stats || stats.isDirectory()) {
      if (extname(cleanPath)) return error(res, 404, 'Asset not found');
      const index = join(resolvedDist, 'index.html');
      if (!existsSync(index) || !isPathInsideRoot(index, resolvedDist)) return error(res, 404, 'Not found');
      file = index;
      try { stats = statSync(file); } catch { return error(res, 404, 'Not found'); }
    }

    if (basename(file).toLowerCase() === 'index.html') {
      // #7130: the page carries this launch's token (only for the host's own page) and may not be framed by another site.
      let html;
      try {
        html = readFileSync(file, 'utf8');
      } catch {
        return error(res, 500, 'Could not read file.');
      }
      const nonce = randomBytes(16).toString('base64');
      const injectedHtml = guard.mayHaveToken(req) ? guard.inject(html) : html;
      const renderedHtml = injectedHtml.replace(
        /<script(?=\s|>)(?![^>]*\b(?:src|nonce)\s*=)/gi,
        `<script nonce="${nonce}"`,
      );
      const body = Buffer.from(renderedHtml, 'utf8');
      res.writeHead(200, {
        'content-type': 'text/html; charset=utf-8',
        'cache-control': 'no-store',
        'content-length': body.length,
        'x-frame-options': 'SAMEORIGIN',
        'content-security-policy': `default-src 'self'; script-src 'self' 'nonce-${nonce}'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'self'`,
      });
      res.end(req.method === 'HEAD' ? undefined : body);
      return;
    }

    const type = STATIC_MIME[extname(file).toLowerCase()] ?? 'application/octet-stream';
    const size = stats.size;
    const headers = {
      'content-type': type,
      'cache-control': 'public, max-age=3600',
      'accept-ranges': 'bytes',
    };
    if (req.headers.range) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range);
      const start = match?.[1] ? Number(match[1]) : match?.[2] ? Math.max(0, size - Number(match[2])) : NaN;
      const end = match?.[1] && match?.[2] ? Math.min(size - 1, Number(match[2])) : size - 1;
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start > end || start < 0 || start >= size) {
        res.writeHead(416, { 'content-range': `bytes */${size}` });
        res.end();
        return;
      }
      streamFileToResponse(req, res, file, {
        status: 206,
        headers: { ...headers, 'content-range': `bytes ${start}-${end}/${size}`, 'content-length': end - start + 1 },
        start,
        end,
      });
      return;
    }
    streamFileToResponse(req, res, file, {
      status: 200,
      headers: { ...headers, 'content-length': size },
    });
  };
}

/** Read-only metadata previews must stop queuing work when their consumer leaves. */
export function responseLifetime(res) {
  const controller=new AbortController();
  const onClose=()=>{if(!res.writableEnded)controller.abort(new Error('Model inspection request cancelled.'));};
  res.once?.('close',onClose);
  if(res.destroyed||res.closed)onClose();
  return {signal:controller.signal,cleanup:()=>res.off?.('close',onClose)};
}
