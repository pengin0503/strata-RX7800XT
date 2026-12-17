/** Shared helpers for the Strata host. */
import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { whichCommand } from './platform-paths.mjs';

export const exec = promisify(execFile);
export const uid = (prefix = 'id') => `${prefix}_${randomUUID().slice(0, 8)}`;
export const nowIso = () => new Date().toISOString();
export const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
export const round = (n, d = 1) => Number(n.toFixed(d));

export function json(res, status, body) {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'content-length': Buffer.byteLength(payload),
    'cache-control': 'no-store',
  });
  res.end(payload);
}

export function error(res, status, message, extra = {}) {
  json(res, status, { error: message, ...extra });
}

/**
 * Two secrets compared in constant time (#4535). Both sides are hashed first, so the comparison always runs over two
 * 32-byte digests: neither the content nor the length of the given value can end it early. Anything that is not a
 * non-empty string never matches (an empty secret is "not set", not "equal to an empty header").
 */
export function sameSecret(given, wanted) {
  const ok = typeof given === 'string' && typeof wanted === 'string' && given.length > 0 && wanted.length > 0;
  const digest = value => createHash('sha256').update(typeof value === 'string' ? value : '', 'utf8').digest();
  return timingSafeEqual(digest(given), digest(wanted)) && ok;
}

/**
 * The request's URL, or null when the request cannot be read as one (#4397). The Host header is the caller's: an empty
 * value, one with a space, a path, credentials or an unclosed bracket used to make `new URL` throw before the routing
 * try/catch and end the whole process. A missing Host (HTTP/1.0) is read as localhost; a good one keeps its port and IPv6 form.
 */
export function requestUrl(req) {
  const host = req.headers?.host;
  try {
    let authority = 'localhost';
    if (host !== undefined) {
      if (typeof host !== 'string' || !host.trim() || /[\s/?#@\\]/.test(host)) return null;
      const base = new URL(`http://${host}`);
      if (!base.host || base.username || base.password || base.search || base.hash || base.pathname !== '/') return null;
      authority = host;
    }
    const rawUrl = req.url ?? '/';
    if (
      typeof rawUrl !== 'string'
      || !rawUrl.startsWith('/')
      || rawUrl.startsWith('//')
      || rawUrl.includes('\0')
      || /%00/i.test(rawUrl)
      || rawUrl.includes('\\')
    ) return null;
    const base = new URL(`http://${authority}`);
    const parsed = new URL(rawUrl, base);
    if (parsed.host !== base.host) return null;
    return parsed;
  } catch {
    return null;
  }
}

/** The answer to a request that could not be read as a URL: bounded, and the connection closes. */
export function badRequest(res) {
  if (res.headersSent) return res.end();
  const payload = '{"error":"bad_host"}';
  res.writeHead(400, { 'content-type': 'application/json; charset=utf-8', 'content-length': Buffer.byteLength(payload), 'cache-control': 'no-store', connection: 'close' });
  res.end(payload);
}

export class InvalidJsonError extends Error {}
export class PayloadTooLargeError extends Error {
  constructor(message = 'Request body too large') {
    super(message);
    this.name = 'PayloadTooLargeError';
    this.status = 413;
    this.code = 'too-big';
  }
}

export async function readBody(req, limit = 4 * 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    size += buf.length;
    if (size > limit) throw new PayloadTooLargeError('Request body too large');
    chunks.push(buf);
  }
  if (!chunks.length) return {};
  const raw = Buffer.concat(chunks).toString('utf8');
  try {
    return JSON.parse(raw);
  } catch {
    throw new InvalidJsonError('Body must be JSON');
  }
}

/** Run a command, returning stdout or '' when it is missing or fails. */
export async function probe(cmd, args = [], timeout = 4000) {
  try {
    const { stdout } = await exec(cmd, args, { timeout, maxBuffer: 4 * 1024 * 1024, windowsHide: true });
    return stdout.trim();
  } catch {
    return '';
  }
}

/** Where `binary` is on PATH, or null. `/usr/bin/env which` on POSIX, System32\where.exe on Windows (first match). */
export async function which(binary, { env = process.env, platform = process.platform, run = probe } = {}) {
  const { command, args } = whichCommand(binary, env, platform);
  const out = await run(command, args);
  return out.split(/\r?\n/)[0].trim() || null;
}

/**
 * What may wait, unsent, for one event stream client (#6153). A window that stops reading (a hidden or suspended WebView, a frozen tab) leaves
 * its socket open, and Node keeps every frame it cannot send in memory. The host sends a monitor frame of about 100 KB every second, so one such
 * window filled the host's 4 GB heap in about 9 hours. A snapshot that the next one replaces is not queued behind an unsent one; any other
 * event may queue up to this much, then the client is let go: the page reconnects by itself and asks for the state again.
 */
export const EVENT_BACKLOG_MAX = 4 * 1024 * 1024;
export const EVENT_CLIENTS_MAX = 64;
/** Events that are a full snapshot of the current state: a client that is behind loses nothing by missing one. */
const REPLACEABLE = new Set(['monitor']);

/** Minimal SSE hub. */
export class EventHub {
  #clients = new Set();
  #pings = new Map();
  #cleanups = new Map();

  #drop(res) {
    const ping = this.#pings.get(res);
    if (ping) {
      clearInterval(ping);
      this.#pings.delete(res);
    }
    const cleanup = this.#cleanups.get(res);
    if (cleanup) {
      res.off?.('close', cleanup);
      res.off?.('error', cleanup);
      this.#cleanups.delete(res);
    }
    this.#clients.delete(res);
  }

  add(res) {
    if (!res || res.destroyed || res.writableEnded) return;
    if (this.#clients.size >= EVENT_CLIENTS_MAX) {
      const oldest = this.#clients.values().next().value;
      if (oldest) {
        this.#drop(oldest);
        try { oldest.destroy?.(); } catch {}
      }
    }
    res.writeHead(200, {
      'content-type': 'text/event-stream; charset=utf-8',
      'cache-control': 'no-cache, no-transform',
      connection: 'keep-alive',
      'x-accel-buffering': 'no',
    });
    res.write(': connected\n\n');
    if (res.destroyed || res.writableEnded) return;
    this.#clients.add(res);
    const ping = setInterval(() => {
      if (res.destroyed || res.writableEnded) { this.#drop(res); return; }
      if (res.writableNeedDrain) return;
      try { res.write(': ping\n\n'); } catch { this.#drop(res); }
    }, 15000);
    ping.unref?.();
    this.#pings.set(res, ping);
    const cleanup = () => this.#drop(res);
    this.#cleanups.set(res, cleanup);
    res.once('close', cleanup);
    res.once('error', cleanup);
  }

  send(event, payload) {
    if (!this.#clients.size) return;
    const safeEvent = String(event).replace(/[\r\n]+/g, '');
    const frame = `event: ${safeEvent}\ndata: ${JSON.stringify(payload ?? null)}\n\n`;
    for (const res of this.#clients) {
      try {
        if (res.destroyed || res.writableEnded) { this.#drop(res); continue; }
        if (res.writableNeedDrain && REPLACEABLE.has(safeEvent)) continue;
        if (res.writableLength > EVENT_BACKLOG_MAX) { this.#drop(res); res.destroy?.(); continue; }
        res.write(frame);
      } catch {
        this.#drop(res);
      }
    }
  }

  get size() {
    return this.#clients.size;
  }
}

/** The raw bytes of a request body (an upload), up to `limit`. */
export async function readRaw(req, limit = 16 * 1024 * 1024) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    size += buf.length;
    if (size > limit) throw new PayloadTooLargeError('That upload is too big.');
    chunks.push(buf);
  }
  return Buffer.concat(chunks);
}
