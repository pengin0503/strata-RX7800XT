/**
 * Zero-dependency Chrome DevTools Protocol (CDP) controller for Strata's Live Sidebar Visual Browser.
 *
 * Launches installed Chrome, Microsoft Edge, or Chromium headless (`--headless=new`), streams live
 * viewport frames (`Page.startScreencast` + explicit post-action captures), animates virtual cursor
 * movements and `@eN` element inspection highlights over SSE (`event: browser-view`), and hosts a
 * stateless sandboxed HTML stage so the assistant can visually inspect and iterate on websites and
 * local HTML deliverables right inside the right-hand sidebar.
 */

import { spawn } from 'node:child_process';
import { endTreeThenKill, ownGroup } from './process-tree.mjs';
import { randomBytes, randomUUID } from 'node:crypto';
import { existsSync, lstatSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { request as httpRequest } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { findBrowser } from './agent/browser-probe.mjs';
import { externalEnvironment } from './external-env.mjs';
import { createDuckDuckGoSearch } from './web-search-ddg.mjs';
import {
  DESIGN_AUDIT_EXPRESSION,
  SNAPSHOT_EXPRESSION,
  formatDesignAuditForModel,
  formatSnapshotForModel,
  renderSearchResultsHtml,
  resolveRefExpression,
} from './visual-browser-snapshot.mjs';

export const VIEWPORT_PRESETS = Object.freeze({
  desktop: { width: 1280, height: 800, mobile: false, preset: 'desktop' },
  tablet: { width: 820, height: 1080, mobile: true, preset: 'tablet' },
  mobile: { width: 390, height: 844, mobile: true, preset: 'mobile' },
});

export const MAX_SESSIONS = 2;
export const SCREENCAST_IDLE_MS = 10_000;
export const TEMP_DIR_MAX_AGE_MS = 2 * 3600_000;
const IDLE_TTL_MS = 5 * 60 * 1000;
const EMPTY_BUF = Buffer.alloc(0);
const EMPTY_OBJ = Object.freeze({});
const CHROME_BASE_ARGS = Object.freeze([
  '--headless=new',
  '--remote-debugging-port=0',
  '--remote-allow-origins=*',
  '--no-first-run',
  '--no-default-browser-check',
  '--disable-background-networking',
  '--disable-sync',
  '--disable-extensions',
  '--disable-default-apps',
  '--disable-popup-blocking',
  '--mute-audio',
  '--hide-scrollbars',
  '--disable-gpu-sandbox',
]);
const MAX_WS_MESSAGE_BYTES = 64 * 1024 * 1024;
const LINE_SPLIT_RE = /\r?\n/;
const DEVTOOLS_PORT_RE = /^\d{2,5}$/;
const DEVTOOLS_PATH_RE = /^\/devtools\/browser\/[\w-]+$/;
const SCHEME_PREFIX_RE = /^[a-zA-Z][a-zA-Z0-9+.-]*:/;
const BACKSLASH_RE = /\\/g;
const IPV4_MAPPED_HEX_RE = /^::ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/;
const IPV4_MAPPED_DEC_RE = /^::ffff:\d+\.\d+\.\d+\.\d+$/;
const METADATA_IPV4_RE = /^169\.254\./;
const LOOPBACK_IPV4_RE = /^127\./;
const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '0.0.0.0', '::1', '::']);
const DEVTOOLS_LISTENING_RE = /DevTools listening on (ws:\/\/127\.0\.0\.1:\d+\/[^\r\n]+)/i;
const WS_SCHEME_RE = /^ws:/i;
const HTTP_SCHEME_RE = /^https?:\/\//i;
const HTML_EXT_RE = /\.html?$/i;
const LEADING_AT_RE = /^@/;
const ESCAPE_ATTR_RE = /["\\]/g;
const SCROLL_KEY_RE = /^(PageDown|PageUp|ArrowDown|ArrowUp|Home|End| )$/i;

/** The browser's DevTools address from the `DevToolsActivePort` file in its profile folder (line 1 the port, line 2 the path), or null while it is not there. */
export function readDevToolsPortFile(profileDir) {
  try {
    const [port, path] = readFileSync(join(profileDir, 'DevToolsActivePort'), 'utf8').split(LINE_SPLIT_RE, 2);
    return DEVTOOLS_PORT_RE.test(port ?? '') && DEVTOOLS_PATH_RE.test(path ?? '') ? `ws://127.0.0.1:${port}${path}` : null;
  } catch { return null; }
}

/** Delete stale `strata-vbrowser-*` folders in `tmpdir()` older than `maxAgeMs` (default 2 hours). */
export function sweepTempDirs({ baseDir = tmpdir(), maxAgeMs = TEMP_DIR_MAX_AGE_MS, now = Date.now } = {}) {
  let swept = 0;
  let entries = [];
  try { entries = readdirSync(baseDir, { withFileTypes: true }); } catch { return 0; }
  const ageMs = Number.isFinite(maxAgeMs) && maxAgeMs >= 0 ? maxAgeMs : TEMP_DIR_MAX_AGE_MS;
  const cutoff = now() - ageMs;
  for (const entry of entries) {
    if (!entry.isDirectory() || !entry.name.startsWith('strata-vbrowser-')) continue;
    const full = join(baseDir, entry.name);
    try {
      if (statSync(full).mtimeMs <= cutoff) {
        rmSync(full, { recursive: true, force: true });
        swept++;
      }
    } catch { /* in use or already gone */ }
  }
  return swept;
}
const BLOCKED_HOSTS = new Set([
  '169.254.169.254',
  '100.100.100.200',
  'metadata.google.internal',
  'metadata.internal',
  '[fd00:ec2::254]',
]);

const sleep = ms => new Promise(r => setTimeout(r, ms));

/** Minimal RFC-6455 loopback WebSocket fallback in case `globalThis.WebSocket` is absent on older Node builds. */
function connectWebSocket(wsUrl, timeoutMs = 10_000) {
  const connectTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 10_000;
  if (typeof globalThis.WebSocket === 'function') {
    return new Promise((resolvePromise, rejectPromise) => {
      let settled = false;
      const ws = new globalThis.WebSocket(wsUrl);
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        try { ws.close(); } catch {}
        rejectPromise(new Error(`WebSocket connection timed out: ${wsUrl}`));
      }, connectTimeout);
      timer.unref?.();
      const onOpen = () => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        ws.removeEventListener('error', onErr);
        resolvePromise({
          send: text => ws.send(text),
          onMessage: fn => ws.addEventListener('message', e => fn(typeof e.data === 'string' ? e.data : Buffer.from(e.data).toString('utf8'))),
          onClose: fn => ws.addEventListener('close', fn),
          close: () => { try { ws.close(); } catch {} },
        });
      };
      const onErr = err => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        ws.removeEventListener('open', onOpen);
        rejectPromise(err?.error ?? new Error(`WebSocket connection failed: ${wsUrl}`));
      };
      ws.addEventListener('open', onOpen, { once: true });
      ws.addEventListener('error', onErr, { once: true });
    });
  }
  return new Promise((resolvePromise, rejectPromise) => {
    let settled = false;
    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      fn(value);
    };
    const parsed = new URL(wsUrl);
    const key = randomBytes(16).toString('base64');
    const req = httpRequest({
      hostname: parsed.hostname,
      port: Number(parsed.port) || (parsed.protocol === 'wss:' ? 443 : 80),
      path: parsed.pathname + parsed.search,
      headers: {
        Connection: 'Upgrade',
        Upgrade: 'websocket',
        'Sec-WebSocket-Version': '13',
        'Sec-WebSocket-Key': key,
      },
    });
    const timer = setTimeout(() => {
      req.destroy(new Error(`WebSocket connection timed out: ${wsUrl}`));
      finish(rejectPromise, new Error(`WebSocket connection timed out: ${wsUrl}`));
    }, connectTimeout);
    timer.unref?.();
    req.on('error', err => finish(rejectPromise, err));
    req.on('response', res => {
      res.resume();
      finish(rejectPromise, new Error(`WebSocket upgrade failed with HTTP ${res.statusCode ?? 0}: ${wsUrl}`));
    });
    req.on('upgrade', (_res, socket) => {
      const listeners = [];
      const closeListeners = [];
      let closed = false;
      let buf = EMPTY_BUF;
      let frag = [];
      let fragBytes = 0;
      const emitClose = () => {
        if (closed) return;
        closed = true;
        for (const fn of [...closeListeners]) { try { fn(); } catch {} }
        listeners.length = 0;
        closeListeners.length = 0;
      };
      socket.on('error', () => { try { socket.destroy(); } catch {} });
      socket.on('data', chunk => {
        if (buf.length + chunk.length > MAX_WS_MESSAGE_BYTES + 16) { socket.destroy(); return; }
        buf = buf.length === 0 ? chunk : Buffer.concat([buf, chunk]);
        while (buf.length >= 2) {
          const b0 = buf[0], b1 = buf[1];
          const fin = (b0 & 0x80) !== 0;
          const opcode = b0 & 0x0f;
          const masked = (b1 & 0x80) !== 0;
          let len = b1 & 0x7f;
          let offset = 2;
          if (len === 126) {
            if (buf.length < 4) return;
            len = buf.readUInt16BE(2);
            offset = 4;
          } else if (len === 127) {
            if (buf.length < 10) return;
            const bigLen = buf.readBigUInt64BE(2);
            if (bigLen > 64n * 1024n * 1024n) { socket.destroy(); return; }
            len = Number(bigLen);
            offset = 10;
          }
          if (len > MAX_WS_MESSAGE_BYTES) { socket.destroy(); return; }
          const maskLen = masked ? 4 : 0;
          const payloadStart = offset + maskLen;
          const frameEnd = payloadStart + len;
          if (buf.length < frameEnd) return;
          if (opcode === 0x8) { buf = frameEnd === buf.length ? EMPTY_BUF : buf.subarray(frameEnd); socket.end(); return; }
          if (opcode === 0xa) { buf = frameEnd === buf.length ? EMPTY_BUF : buf.subarray(frameEnd); continue; }
          if (!masked && fin && frag.length === 0 && opcode !== 0x9) {
            const full = buf.toString('utf8', payloadStart, frameEnd);
            buf = frameEnd === buf.length ? EMPTY_BUF : buf.subarray(frameEnd);
            if (listeners.length === 1) {
              try { listeners[0](full); } catch {}
            } else if (listeners.length > 1) {
              for (const fn of [...listeners]) { try { fn(full); } catch {} }
            }
            continue;
          }
          const payload = Buffer.from(buf.subarray(payloadStart, frameEnd));
          if (masked) {
            const mask = buf.subarray(offset, offset + 4);
            for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3];
          }
          buf = frameEnd === buf.length ? EMPTY_BUF : buf.subarray(frameEnd);
          if (opcode === 0x9) {
            if (!socket.destroyed && socket.writable && payload.length <= 125) {
              const mask = randomBytes(4);
              const pong = Buffer.allocUnsafe(6 + payload.length);
              pong[0] = 0x8a;
              pong[1] = 0x80 | payload.length;
              mask.copy(pong, 2);
              for (let i = 0; i < payload.length; i++) pong[6 + i] = payload[i] ^ mask[i & 3];
              socket.write(pong);
            }
            continue;
          }
          fragBytes += payload.length;
          if (fragBytes > MAX_WS_MESSAGE_BYTES) { frag = []; fragBytes = 0; socket.destroy(); return; }
          frag.push(payload);
          if (fin) {
            const full = (frag.length === 1 ? frag[0] : Buffer.concat(frag)).toString('utf8');
            frag = [];
            fragBytes = 0;
            if (listeners.length === 1) {
              try { listeners[0](full); } catch {}
            } else if (listeners.length > 1) {
              for (const fn of [...listeners]) { try { fn(full); } catch {} }
            }
          }
        }
      });
      socket.on('close', emitClose);
      const send = text => {
        if (closed || socket.destroyed || !socket.writable) throw new Error('Browser connection closed.');
        const byteLen = Buffer.byteLength(text, 'utf8');
        const mask = randomBytes(4);
        const headLen = byteLen < 126 ? 2 : byteLen < 65536 ? 4 : 10;
        const frame = Buffer.allocUnsafe(headLen + 4 + byteLen);
        frame[0] = 0x81;
        if (headLen === 2) {
          frame[1] = 0x80 | byteLen;
        } else if (headLen === 4) {
          frame[1] = 0x80 | 126;
          frame.writeUInt16BE(byteLen, 2);
        } else {
          frame[1] = 0x80 | 127;
          frame.writeBigUInt64BE(BigInt(byteLen), 2);
        }
        mask.copy(frame, headLen);
        const outOffset = headLen + 4;
        frame.write(text, outOffset, byteLen, 'utf8');
        const m0 = mask[0], m1 = mask[1], m2 = mask[2], m3 = mask[3];
        let i = 0;
        for (; i + 3 < byteLen; i += 4) {
          frame[outOffset + i] ^= m0;
          frame[outOffset + i + 1] ^= m1;
          frame[outOffset + i + 2] ^= m2;
          frame[outOffset + i + 3] ^= m3;
        }
        for (; i < byteLen; i++) frame[outOffset + i] ^= mask[i & 3];
        socket.write(frame);
      };
      finish(resolvePromise, {
        send,
        onMessage: fn => listeners.push(fn),
        onClose: fn => closeListeners.push(fn),
        close: () => { try { socket.destroy(); } catch {} },
      });
    });
    req.end();
  });
}

function resolveWorkspaceRoot(workspacePath) {
  try {
    const root = realpathSync(workspacePath);
    return { root, prefix: root.endsWith(sep) ? root : root + sep };
  } catch {
    return null;
  }
}

/**
 * Resolve a relative/target file path for safe writes inside `workspacePath`.
 * Rejects NUL bytes, path traversal, symlinks (including dangling symlinks) pointing outside the workspace, and non-regular files.
 */
export function resolveSafeWorkspaceWritePath(workspacePath, filePath) {
  if (!workspacePath || !filePath) return null;
  const fp = String(filePath);
  if (fp.includes('\0')) return null;
  const ws = resolveWorkspaceRoot(workspacePath);
  if (!ws) return null;
  const { root, prefix } = ws;
  const full = resolve(root, fp);
  const parent = resolve(full, '..');
  if (full === root || !full.startsWith(prefix) || !existsSync(parent)) return null;
  let realParent;
  try {
    realParent = realpathSync(parent);
  } catch {
    return null;
  }
  const parentInside = realParent === root || realParent.startsWith(prefix);
  if (!parentInside) return null;
  let lst = null;
  try {
    lst = lstatSync(full);
  } catch (err) {
    if (err?.code !== 'ENOENT') return null;
  }
  if (lst) {
    if (lst.isSymbolicLink()) {
      try {
        const realFull = realpathSync(full);
        if (!realFull.startsWith(prefix)) return null;
      } catch {
        return null;
      }
    } else if (!lst.isFile()) {
      return null;
    }
  }
  return full;
}

/** Validate that a target URL cannot SSRF internal Strata ports, cloud metadata, or files outside the chat workspace. */
export function validateBrowserTarget(rawUrl, { hostPort, forbiddenPorts = [], workspacePath = null } = {}) {
  const input = String(rawUrl ?? '').trim();
  if (!input) throw new Error('Provide a URL or HTML file path to open.');
  if (input.includes('\0')) throw new Error('Invalid browser URL.');

  const hasScheme = SCHEME_PREFIX_RE.test(input);
  if (workspacePath && !hasScheme && !input.startsWith('//')) {
    const ws = resolveWorkspaceRoot(workspacePath);
    if (ws) {
      const { root, prefix } = ws;
      const full = resolve(root, input);
      let real = null;
      try { real = realpathSync(full); } catch { real = null; }
      if (real) {
        const inside = real === root || real.startsWith(prefix);
        if (!inside) throw new Error('Browser access outside the current workspace folder is blocked.');
        return { url: pathToFileURL(real).href, displayUrl: input, localFile: real };
      }
    }
  }

  let parsed;
  try {
    parsed = new URL(hasScheme ? input : `https://${input}`);
  } catch {
    throw new Error(`Invalid browser URL: ${input}`);
  }

  if (parsed.protocol === 'file:') {
    if (!workspacePath) throw new Error('Local file:// URLs require an active workspace folder.');
    const ws = resolveWorkspaceRoot(workspacePath);
    if (!ws) throw new Error('Local file:// URLs require an active workspace folder.');
    const { root, prefix } = ws;
    let targetPath;
    try { targetPath = realpathSync(new URL(parsed.href)); } catch { throw new Error('That local file does not exist.'); }
    if (targetPath !== root && !targetPath.startsWith(prefix)) {
      throw new Error('Browser file:// access outside the chat workspace folder is blocked.');
    }
    return { url: parsed.href, displayUrl: targetPath.slice(root.length + 1).replace(BACKSLASH_RE, '/') || parsed.pathname, localFile: targetPath };
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(`Unsupported browser protocol "${parsed.protocol}" (use https://, http://, or a workspace HTML file).`);
  }

  const host = parsed.hostname.toLowerCase();
  const bareHost = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  let mappedIpv4 = null;
  const v4HexMatch = IPV4_MAPPED_HEX_RE.exec(bareHost);
  if (v4HexMatch) {
    const hi = Number.parseInt(v4HexMatch[1], 16);
    const lo = Number.parseInt(v4HexMatch[2], 16);
    mappedIpv4 = `${(hi >> 8) & 255}.${hi & 255}.${(lo >> 8) & 255}.${lo & 255}`;
  } else if (IPV4_MAPPED_DEC_RE.test(bareHost)) {
    mappedIpv4 = bareHost.slice(7);
  }
  const effectiveHost = mappedIpv4 ?? bareHost;
  if (BLOCKED_HOSTS.has(host) || BLOCKED_HOSTS.has(effectiveHost) || METADATA_IPV4_RE.test(effectiveHost)) {
    throw new Error('Access to cloud metadata addresses is blocked.');
  }

  const isLoopback =
    LOOPBACK_HOSTS.has(effectiveHost) ||
    effectiveHost.endsWith('.localhost') ||
    LOOPBACK_IPV4_RE.test(effectiveHost);
  if (isLoopback) {
    const port = Number(parsed.port || (parsed.protocol === 'https:' ? 443 : 80));
    if (forbiddenPorts.includes(port)) {
      throw new Error('Access to internal Strata engine or bridge ports is blocked.');
    }
    if (hostPort && port === Number(hostPort) && !parsed.pathname.startsWith('/api/visual-browser/stage/')) {
      throw new Error('Access to Strata internal API routes from the visual browser is blocked.');
    }
  }

  return { url: parsed.href, displayUrl: parsed.href, localFile: null };
}

class CdpConnection {
  constructor(ws) {
    this.ws = ws;
    this.seq = 0;
    this.pending = new Map();
    this.events = new Map();
    this.closed = false;

    ws.onMessage(raw => {
      let msg;
      try { msg = JSON.parse(raw); } catch { return; }
      if (!msg || typeof msg !== 'object') return;
      if (msg.id) {
        const entry = this.pending.get(msg.id);
        if (!entry) return;
        clearTimeout(entry.timer);
        this.pending.delete(msg.id);
        if (msg.error) entry.reject(new Error(msg.error.message || 'CDP command failed'));
        else entry.resolve(msg.result ?? {});
        return;
      }
      if (msg.method) {
        const list = this.events.get(msg.method);
        if (list) {
          const params = msg.params ?? EMPTY_OBJ;
          for (let i = 0; i < list.length; i++) {
            try { list[i](params); } catch {}
          }
        }
      }
    });

    ws.onClose(() => {
      this.closed = true;
      for (const p of this.pending.values()) {
        clearTimeout(p.timer);
        p.reject(new Error('Browser connection closed.'));
      }
      this.pending.clear();
    });
  }

  send(method, params = {}, timeoutMs = 20_000) {
    if (this.closed) return Promise.reject(new Error('Browser connection closed.'));
    const ms = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 20_000;
    const id = ++this.seq;
    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectPromise(new Error(`Browser action timed out (${method}).`));
      }, ms);
      timer.unref?.();
      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, timer });
      try {
        this.ws.send(JSON.stringify({ id, method, params }));
      } catch (err) {
        clearTimeout(timer);
        this.pending.delete(id);
        rejectPromise(err);
      }
    });
  }

  call(method, params = {}, timeoutMs = 20_000) {
    return this.send(method, params, timeoutMs);
  }

  on(method, fn) {
    const list = this.events.get(method);
    if (list) list.push(fn);
    else this.events.set(method, [fn]);
  }

  close() {
    this.closed = true;
    for (const p of this.pending.values()) {
      clearTimeout(p.timer);
      p.reject(new Error('Browser connection closed.'));
    }
    this.pending.clear();
    this.events.clear();
    this.ws.close();
  }
}

const KEY_SPECS = Object.freeze({
  Enter: Object.freeze({ key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' }),
  Tab: Object.freeze({ key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 }),
  Escape: Object.freeze({ key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27 }),
  Backspace: Object.freeze({ key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8 }),
  Delete: Object.freeze({ key: 'Delete', code: 'Delete', windowsVirtualKeyCode: 46 }),
  ArrowDown: Object.freeze({ key: 'ArrowDown', code: 'ArrowDown', windowsVirtualKeyCode: 40 }),
  ArrowUp: Object.freeze({ key: 'ArrowUp', code: 'ArrowUp', windowsVirtualKeyCode: 38 }),
  ArrowLeft: Object.freeze({ key: 'ArrowLeft', code: 'ArrowLeft', windowsVirtualKeyCode: 37 }),
  ArrowRight: Object.freeze({ key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39 }),
  PageDown: Object.freeze({ key: 'PageDown', code: 'PageDown', windowsVirtualKeyCode: 34 }),
  PageUp: Object.freeze({ key: 'PageUp', code: 'PageUp', windowsVirtualKeyCode: 33 }),
  Space: Object.freeze({ key: ' ', code: 'Space', windowsVirtualKeyCode: 32, text: ' ' }),
});

function keySpec(key) {
  if (Object.hasOwn(KEY_SPECS, key)) return KEY_SPECS[key];
  const s = String(key);
  return { key: s, code: s, windowsVirtualKeyCode: s.toUpperCase().charCodeAt(0) || 0 };
}

export function createVisualBrowserManager({
  hostPort = () => 8787,
  forbiddenPorts = () => [],
  publish = () => {},
  findBrowserImpl = findBrowser,
  searcher = null,
  animationDelayMs = 560,
  maxSessions = MAX_SESSIONS,
  screencastIdleMs = SCREENCAST_IDLE_MS,
  sweepOnInit = true,
} = {}) {
  if (sweepOnInit) {
    try { sweepTempDirs(); } catch { /* best effort */ }
  }
  let activeSearcher = searcher;
  const sessionCap = Number.isFinite(maxSessions) && maxSessions >= 1 ? Math.floor(maxSessions) : MAX_SESSIONS;
  /** @type {Map<string, any>} */
  const sessions = new Map();
  /** @type {Map<string, { sessionId: string, html: string, title: string }>} */
  const stagePages = new Map();

  function publicView(sess, includeFrame = true) {
    const view = {
      sessionId: sess.sessionId,
      active: sess.active,
      status: sess.status,
      url: sess.url,
      displayUrl: sess.displayUrl,
      title: sess.title,
      isLocalStage: sess.isLocalStage,
      stageHtml: sess.isLocalStage ? sess.stageHtml : null,
      viewport: sess.viewport,
      cursor: sess.cursor,
      highlight: sess.highlight,
      steps: sess.steps.slice(-12),
      consoleErrors: sess.consoleErrors.slice(-6),
      updatedAt: sess.updatedAt,
    };
    if (includeFrame && sess.frame) view.frame = sess.frame;
    return view;
  }

  function emit(sess, includeFrame = true, now = Date.now()) {
    sess.updatedAt = now;
    publish(publicView(sess, includeFrame));
  }

  function touchIdle(sess) {
    if (sess.idleTimer) clearTimeout(sess.idleTimer);
    sess.idleTimer = setTimeout(() => { void closeSession(sess.sessionId); }, IDLE_TTL_MS);
    sess.idleTimer.unref?.();
  }

  function armScreencastIdle(sess) {
    if (sess.screencastTimer) clearTimeout(sess.screencastTimer);
    if (!(screencastIdleMs > 0)) return;
    sess.screencastTimer = setTimeout(() => {
      sess.screencastTimer = null;
      if (!sess.active || !sess.cdp || sess.cdp.closed || !sess.screencastActive) return;
      sess.screencastActive = false;
      sess.cdp.send('Page.stopScreencast', {}, 2000).catch(() => {});
    }, screencastIdleMs);
    sess.screencastTimer.unref?.();
  }

  async function ensureScreencast(sess) {
    if (!sess.cdp || sess.cdp.closed) return;
    if (!sess.screencastActive) {
      sess.screencastActive = true;
      await sess.cdp.send('Page.startScreencast', {
        format: 'jpeg',
        quality: 74,
        maxWidth: 1280,
        maxHeight: 900,
        everyNthFrame: 1,
      }, 4000).catch(() => { sess.screencastActive = false; });
    }
    armScreencastIdle(sess);
  }

  function addStep(sess, kind, label, detail = '') {
    sess.steps.push({ id: randomUUID().slice(0, 8), at: Date.now(), kind, label, ...(detail ? { detail } : {}) });
    if (sess.steps.length > 24) sess.steps.shift();
  }

  async function spawnCdpSession(sess) {
    const found = findBrowserImpl();
    if (!found.found || !found.path) {
      throw new Error('No Chrome, Microsoft Edge, or Chromium browser was found on this computer.');
    }
    const profileDir = mkdtempSync(join(tmpdir(), 'strata-vbrowser-'));
    sess.profileDir = profileDir;
    const args = [
      ...CHROME_BASE_ARGS,
      `--user-data-dir=${profileDir}`,
      `--window-size=${sess.viewport.width},${sess.viewport.height}`,
    ];
    if (process.platform === 'linux' && (process.env.CI || process.env.GITHUB_ACTIONS)) {
      args.push('--no-sandbox', '--disable-dev-shm-usage');
    }
    args.push('about:blank');
    const proc = spawn(found.path, args, { env: externalEnvironment(), windowsHide: true, detached: ownGroup(), stdio: ['ignore', 'ignore', 'pipe'] });
    sess.proc = proc;

    let ws = null;
    let cdp = null;
    try {
      const browserWsUrl = await new Promise((resolvePromise, rejectPromise) => {
        let stderr = '', settled = false;
        const finish = (fn, value) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          clearInterval(poll);
          proc.stderr?.off('data', onData);
          proc.off('error', onError);
          proc.off('exit', onExit);
          proc.stderr?.resume();
          fn(value);
        };
        const timer = setTimeout(() => finish(rejectPromise, new Error(`${found.name} did not open its DevTools port in time.`)), 15_000);
        timer.unref?.();
        const onData = chunk => {
          stderr += chunk.toString('utf8');
          if (stderr.length > 32_768) stderr = stderr.slice(-16_384);
          const m = DEVTOOLS_LISTENING_RE.exec(stderr);
          if (m) finish(resolvePromise, m[1].trim());
        };
        const onError = err => finish(rejectPromise, err);
        const onExit = code => {
          if (code === 0) return;                          /* a hand-over, not a failure: the port file or the timeout decides */
          finish(rejectPromise, new Error(`${found.name} exited early (code ${code}).`));
        };
        /* A browser with a pending update (Chrome or Edge that was updated while it kept running) hands the start over to a new process and the first one
         * exits with code 0, so its stderr never says "DevTools listening". The browser always writes DevToolsActivePort into its profile folder: read that too. */
        const poll = setInterval(() => { const url = readDevToolsPortFile(profileDir); if (url) finish(resolvePromise, url); }, 100);
        poll.unref?.();
        proc.stderr?.on('data', onData);
        proc.on('error', onError);
        proc.on('exit', onExit);
      });

      const cdpOrigin = new URL(browserWsUrl).origin.replace(WS_SCHEME_RE, 'http:');
      let pageWsUrl = null;
      for (let attempt = 0; attempt < 20; attempt++) {
        try {
          const res = await fetch(`${cdpOrigin}/json/list`, { signal: AbortSignal.timeout(2500) });
          if (res.ok) {
            const targets = await res.json();
            const page = Array.isArray(targets) ? targets.find(t => t && t.type === 'page' && t.webSocketDebuggerUrl) : null;
            if (page) { pageWsUrl = page.webSocketDebuggerUrl; break; }
          }
        } catch { /* wait for target */ }
        await sleep(120);
      }
      if (!pageWsUrl) {
        const res = await fetch(`${cdpOrigin}/json/new?about:blank`, { method: 'PUT', signal: AbortSignal.timeout(3000) });
        if (res.ok) {
          const created = await res.json().catch(() => null);
          pageWsUrl = created?.webSocketDebuggerUrl ?? null;
        }
      }
      if (!pageWsUrl) throw new Error(`${found.name} did not expose a DevTools page target.`);
      ws = await connectWebSocket(pageWsUrl);
      cdp = new CdpConnection(ws);
      sess.cdp = cdp;

      await cdp.send('Page.enable');
      await cdp.send('Runtime.enable');
      await cdp.send('DOM.enable');
      await cdp.send('Emulation.setDeviceMetricsOverride', {
        width: sess.viewport.width,
        height: sess.viewport.height,
        deviceScaleFactor: 1,
        mobile: sess.viewport.preset !== 'desktop',
      });

      cdp.on('Runtime.consoleAPICalled', params => {
        if (params.type === 'error' && Array.isArray(params.args) && params.args.length > 0) {
          let text = '';
          for (let i = 0; i < params.args.length; i++) {
            const a = params.args[i];
            const part = a?.value ?? a?.description ?? '';
            if (!part) continue;
            text = text ? `${text} ${part}` : String(part);
            if (text.length >= 220) {
              text = text.slice(0, 220);
              break;
            }
          }
          if (text) {
            sess.consoleErrors.push(text);
            if (sess.consoleErrors.length > 20) sess.consoleErrors.shift();
          }
        }
      });
      cdp.on('Runtime.exceptionThrown', params => {
        const desc = params.exceptionDetails?.exception?.description || params.exceptionDetails?.text || '';
        if (desc) {
          const raw = typeof desc === 'string' ? desc : String(desc);
          const nl = raw.indexOf('\n');
          const firstLine = (nl === -1 ? raw : raw.slice(0, nl)).slice(0, 220);
          sess.consoleErrors.push(firstLine);
          if (sess.consoleErrors.length > 20) sess.consoleErrors.shift();
        }
      });
      cdp.on('Page.screencastFrame', params => {
        if (params.sessionId !== undefined) {
          cdp.send('Page.screencastFrameAck', { sessionId: params.sessionId }).catch(() => {});
        }
        if (params.data) {
          const now = Date.now();
          sess.frame = `data:image/jpeg;base64,${params.data}`;
          if (now - (sess.lastFrameEmitAt ?? 0) >= 90) {
            sess.lastFrameEmitAt = now;
            emit(sess, true, now);
          }
        }
      });

      await ensureScreencast(sess);
    } catch (err) {
      try { cdp?.close(); } catch {}
      if (!cdp) { try { ws?.close(); } catch {} }
      sess.cdp = null;
      if (Number.isInteger(proc?.pid) && proc.pid > 0) endTreeThenKill(proc, 2000);
      else { try { proc.kill('SIGTERM'); } catch {} }
      sess.proc = null;
      try { rmSync(profileDir, { recursive: true, force: true }); } catch {}
      sess.profileDir = null;
      throw err;
    }
  }

  async function ensureSession(sessionId) {
    const id = String(sessionId || 'default');
    let sess = sessions.get(id);
    if (!sess) {
      while (sessions.size >= sessionCap) {
        let oldest = null;
        for (const s of sessions.values()) {
          if (!oldest || s.updatedAt < oldest.updatedAt) oldest = s;
        }
        if (!oldest) break;
        await closeSession(oldest.sessionId);
      }
      const stageToken = randomBytes(16).toString('hex');
      sess = {
        sessionId: id,
        stageToken,
        active: true,
        status: 'browsing',
        url: 'about:blank',
        displayUrl: '',
        title: 'Live Browser',
        isLocalStage: false,
        stageHtml: null,
        viewport: { ...VIEWPORT_PRESETS.desktop },
        cursor: { x: 640, y: 360, visible: false, label: null, clicking: false, clickSeq: 0 },
        highlight: null,
        frame: null,
        steps: [],
        consoleErrors: [],
        updatedAt: Date.now(),
        lastFrameEmitAt: 0,
        cdp: null,
        proc: null,
        profileDir: null,
        idleTimer: null,
        screencastTimer: null,
        screencastActive: false,
        starting: null,
      };
      sessions.set(id, sess);
    }
    sess.active = true;
    touchIdle(sess);
    if (!sess.cdp || sess.cdp.closed) {
      if (!sess.starting) {
        sess.starting = spawnCdpSession(sess).finally(() => { sess.starting = null; });
      }
      await sess.starting;
      if (sessions.get(id) !== sess) {
        try { sess.cdp?.close(); } catch {}
        sess.cdp = null;
        if (sess.proc) {
          if (Number.isInteger(sess.proc.pid) && sess.proc.pid > 0) endTreeThenKill(sess.proc, 2000);
          else { try { sess.proc.kill('SIGTERM'); } catch {} }
          sess.proc = null;
        }
        if (sess.profileDir) {
          const dir = sess.profileDir;
          sess.profileDir = null;
          setTimeout(() => { try { rmSync(dir, { recursive: true, force: true }); } catch {} }, 800).unref?.();
        }
        throw new Error('Browser session was closed while starting.');
      }
    } else {
      await ensureScreencast(sess);
    }
    return sess;
  }

  async function captureFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return null;
    try {
      const shot = await sess.cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 78 }, 8000);
      if (shot?.data) {
        sess.frame = `data:image/jpeg;base64,${shot.data}`;
        sess.lastFrameEmitAt = Date.now();
        return sess.frame;
      }
    } catch { /* ignore transient navigation frame miss */ }
    return sess.frame;
  }

  async function captureLlmFrame(sess) {
    if (!sess.cdp || sess.cdp.closed) return sess.frame;
    try {
      const vw = Math.max(320, sess.viewport?.width || 1280);
      const vh = Math.max(320, sess.viewport?.height || 800);
      const scale = vw > 800 ? Math.round((800 / vw) * 100) / 100 : 1;
      const shot = await sess.cdp.send('Page.captureScreenshot', {
        format: 'jpeg',
        quality: 62,
        clip: { x: 0, y: 0, width: vw, height: vh, scale },
      }, 6000);
      if (shot?.data) return `data:image/jpeg;base64,${shot.data}`;
    } catch { /* fall back to standard frame */ }
    return sess.frame;
  }

  async function evaluate(sess, expression) {
    const res = await sess.cdp.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (res?.exceptionDetails) {
      throw new Error(res.exceptionDetails.text || 'Script evaluation error in browser.');
    }
    return res?.result?.value;
  }

  async function takeSnapshot(sess) {
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    if (snap) {
      sess.title = snap.title || sess.title;
      if (!sess.isLocalStage) {
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
    }
    await captureFrame(sess);
    emit(sess, true);
    return snap;
  }

  async function waitForLoad(sess, timeoutMs = 8000) {
    const start = Date.now();
    await sleep(180);
    while (Date.now() - start < timeoutMs) {
      try {
        const state = await evaluate(sess, 'document.readyState');
        if (state === 'complete' || state === 'interactive') break;
      } catch { /* navigation in flight */ }
      await sleep(140);
    }
    await sleep(220);
  }

  async function resolveTarget(sess, { ref, x, y }) {
    if (ref) {
      const info = await evaluate(sess, resolveRefExpression(ref));
      if (!info) throw new Error(`Element @${String(ref).replace(LEADING_AT_RE, '')} is no longer on the page. Call browser_snapshot to refresh refs.`);
      return info;
    }
    if (typeof x === 'number' && Number.isFinite(x) && typeof y === 'number' && Number.isFinite(y)) {
      return {
        ref: null,
        tag: 'point',
        type: '',
        label: `(${Math.round(x)}, ${Math.round(y)})`,
        rect: { x: Math.round(x - 14), y: Math.round(y - 14), width: 28, height: 28 },
        center: { x: Math.round(x), y: Math.round(y) },
      };
    }
    throw new Error('Provide either an element `ref` (e.g. "e2") from browser_snapshot or `x` and `y` coordinates.');
  }

  async function glideCursor(sess, target, actionLabel, tone = 'inspect') {
    const rawX = Number.isFinite(target?.center?.x) ? target.center.x : Math.round(sess.viewport.width / 2);
    const rawY = Number.isFinite(target?.center?.y) ? target.center.y : Math.round(sess.viewport.height / 2);
    const cx = Math.max(4, Math.min(sess.viewport.width - 4, rawX));
    const cy = Math.max(4, Math.min(sess.viewport.height - 4, rawY));
    const dist = sess.cursor.visible ? Math.hypot(cx - sess.cursor.x, cy - sess.cursor.y) : 0;
    if (!sess.cursor.visible || dist < 56) {
      const startX = Math.max(24, Math.min(sess.viewport.width - 24, cx > sess.viewport.width * 0.5 ? cx - 140 : cx + 140));
      const startY = Math.max(24, Math.min(sess.viewport.height - 24, cy > sess.viewport.height * 0.35 ? cy - 95 : cy + 95));
      sess.cursor = { ...sess.cursor, x: startX, y: startY, visible: true, label: null, clicking: false };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 130));
    }
    sess.cursor = {
      ...sess.cursor,
      x: cx,
      y: cy,
      visible: true,
      label: actionLabel,
      clicking: false,
    };
    sess.highlight = target.rect ? { ...target.rect, label: actionLabel, tone } : null;
    emit(sess, false);
    await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: cx, y: cy, button: 'none' }).catch(() => {});
    if (animationDelayMs > 0) await sleep(animationDelayMs);
    return { cx, cy };
  }

  function stageUrlFor(sess, title = 'Design Preview') {
    const port = Number(typeof hostPort === 'function' ? hostPort() : hostPort);
    return `http://127.0.0.1:${port}/api/visual-browser/stage/${sess.stageToken}?t=${Date.now()}#${encodeURIComponent(title)}`;
  }

  async function scanLoadedPage(sess, snap, label = 'Reading page') {
    const vw = sess.viewport.width || 1280;
    const vh = sess.viewport.height || 800;
    await captureFrame(sess);
    sess.cursor = {
      ...sess.cursor,
      x: Math.round(vw * 0.16),
      y: Math.round(vh * 0.14),
      visible: true,
      label,
      clicking: false,
    };
    emit(sess, true);
    if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 140));

    let secondary = null;
    if (Array.isArray(snap?.elements)) {
      let seenVisible = 0;
      for (let i = 0; i < snap.elements.length; i++) {
        const e = snap.elements[i];
        if (e?.inViewport && e.rect?.width > 8 && e.rect?.height > 8) {
          if (++seenVisible === 2) { secondary = e; break; }
        }
      }
    }
    const waypoints = [];
    waypoints.push({ x: Math.round(vw * 0.42), y: Math.round(vh * 0.25), label });
    if (secondary?.rect) {
      waypoints.push({
        x: Math.round(secondary.rect.x + Math.min(secondary.rect.width, 160) / 2),
        y: Math.round(secondary.rect.y + Math.min(secondary.rect.height, 44) / 2),
        label,
      });
    }
    for (const wp of waypoints) {
      sess.cursor = {
        ...sess.cursor,
        x: Math.max(16, Math.min(vw - 16, wp.x)),
        y: Math.max(16, Math.min(vh - 16, wp.y)),
        visible: true,
        label: wp.label,
        clicking: false,
      };
      emit(sess, false);
      if (animationDelayMs > 0) await sleep(Math.min(animationDelayMs, 340));
    }
  }

  async function openStageHtml(sess, { html, title = 'HTML Preview', filePath = null, stepLabel = 'Loaded HTML preview' }) {
    stagePages.set(sess.stageToken, { sessionId: sess.sessionId, html: String(html), title });
    sess.isLocalStage = true;
    sess.stageHtml = String(html);
    sess.displayUrl = filePath ? String(filePath) : `${title}.html`;
    sess.title = title;
    sess.status = 'browsing';
    sess.consoleErrors = [];
    sess.highlight = null;
    const url = stageUrlFor(sess, title);
    sess.url = url;
    addStep(sess, 'open', stepLabel, sess.displayUrl);
    emit(sess, false);
    await sess.cdp.send('Page.navigate', { url });
    await waitForLoad(sess, 6000);
    const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
    await scanLoadedPage(sess, snap, `Viewing ${title}`);
    return snap;
  }

  async function closeSession(sessionId) {
    const sess = sessions.get(String(sessionId));
    if (!sess) return;
    sessions.delete(String(sessionId));
    stagePages.delete(sess.stageToken);
    if (sess.idleTimer) { clearTimeout(sess.idleTimer); sess.idleTimer = null; }
    if (sess.screencastTimer) { clearTimeout(sess.screencastTimer); sess.screencastTimer = null; }
    sess.screencastActive = false;
    sess.active = false;
    sess.status = 'idle';
    sess.highlight = null;
    sess.cursor = { ...sess.cursor, visible: false, clicking: false, label: null };
    if (sess.cdp && !sess.cdp.closed) {
      try { await sess.cdp.call('Browser.close', {}, 400); } catch {}
    }
    try { sess.cdp?.close(); } catch {}
    sess.cdp = null;
    if (sess.proc) {
      const p = sess.proc;
      sess.proc = null;
      if (Number.isInteger(p.pid) && p.pid > 0) endTreeThenKill(p, 2000);
      else { try { p.kill('SIGTERM'); } catch {} }
    }
    if (sess.profileDir) {
      const userDataDir = sess.profileDir;
      sess.profileDir = null;
      setTimeout(() => { try { rmSync(userDataDir, { recursive: true, force: true }); } catch {} }, 800).unref?.();
      setTimeout(() => { try { rmSync(userDataDir, { recursive: true, force: true }); } catch {} }, 3000).unref?.();
    }
    emit(sess, false);
  }

  return {
    available() {
      return findBrowserImpl();
    },

    getStagePage(stageToken) {
      return stagePages.get(String(stageToken)) ?? null;
    },

    getState(sessionId) {
      const sess = sessions.get(String(sessionId));
      return sess ? publicView(sess, true) : null;
    },

    async close(sessionId) {
      if (sessionId) await closeSession(sessionId);
      else await Promise.allSettled([...sessions.keys()].map(id => closeSession(id)));
    },

    async search(sessionId, { query, maxResults = 8 }, signal) {
      const q = String(query ?? '').trim();
      if (!q) throw new Error('Provide a search query.');
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      addStep(sess, 'search', `Searching "${q.slice(0, 48)}"`);
      emit(sess, false);
      if (!activeSearcher) activeSearcher = createDuckDuckGoSearch();
      const found = await activeSearcher.search({ query: q, maxResults }, signal);
      const sources = found.sources ?? [];
      const html = renderSearchResultsHtml(q, sources);
      stagePages.set(sess.stageToken, { sessionId: sess.sessionId, html, title: `${q} — Search` });
      sess.isLocalStage = false;
      sess.stageHtml = null;
      sess.displayUrl = `search://${q}`;
      sess.title = `${q} — Web Search`;
      sess.consoleErrors = [];
      await sess.cdp.send('Page.navigate', { url: stageUrlFor(sess, q) });
      await waitForLoad(sess, 4000);
      const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
      await scanLoadedPage(sess, snap, `Results for "${q.slice(0, 28)}"`);
      return {
        query: q,
        sources,
        snapshot: snap,
        text: formatSnapshotForModel(snap, sess.consoleErrors),
      };
    },

    async open(sessionId, { url, html, title, workspacePath = null } = {}) {
      const sess = await ensureSession(sessionId);
      if (typeof html === 'string' && html.trim()) {
        const snap = await openStageHtml(sess, { html, title: title || 'HTML Design', stepLabel: `Opened ${title || 'HTML preview'}` });
        return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
      }
      const raw = String(url ?? '').trim();
      if (workspacePath && raw && !raw.includes('\0') && !HTTP_SCHEME_RE.test(raw)) {
        const ws = resolveWorkspaceRoot(workspacePath);
        if (ws) {
          const { root, prefix } = ws;
          const candidate = resolve(root, raw);
          let real = null;
          try { real = realpathSync(candidate); } catch { real = null; }
          if (real && (real === root || real.startsWith(prefix)) && HTML_EXT_RE.test(extname(real)) && statSync(real).isFile()) {
            const fileHtml = readFileSync(real, 'utf8');
            const snap = await openStageHtml(sess, { html: fileHtml, title: title || raw, filePath: raw, stepLabel: `Opened ${raw}` });
            return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
          }
        }
      }
      const checked = validateBrowserTarget(raw, {
        hostPort: typeof hostPort === 'function' ? hostPort() : hostPort,
        forbiddenPorts: typeof forbiddenPorts === 'function' ? forbiddenPorts() : forbiddenPorts,
        workspacePath,
      });
      sess.isLocalStage = false;
      sess.stageHtml = null;
      sess.url = checked.url;
      sess.displayUrl = checked.displayUrl;
      sess.status = 'browsing';
      sess.consoleErrors = [];
      sess.highlight = null;
      addStep(sess, 'open', `Opening ${checked.displayUrl.slice(0, 60)}`);
      emit(sess, false);
      await sess.cdp.send('Page.navigate', { url: checked.url });
      await waitForLoad(sess, 9000);
      const snap = await evaluate(sess, SNAPSHOT_EXPRESSION);
      if (snap) {
        sess.title = snap.title || sess.title;
        sess.url = snap.url || sess.url;
        sess.displayUrl = snap.url || sess.displayUrl;
      }
      await scanLoadedPage(sess, snap, 'Reading page');
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async snapshot(sessionId) {
      const sess = await ensureSession(sessionId);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors), frame: sess.frame };
    },

    async hover(sessionId, { ref, x, y }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      const target = await resolveTarget(sess, { ref, x, y });
      const desc = target.label ? `"${target.label.slice(0, 32)}"` : `@${target.ref}`;
      addStep(sess, 'hover', `Checking ${desc}`);
      await glideCursor(sess, target, `Checking ${desc}${target.ref ? ` · @${target.ref}` : ''}`, 'inspect');
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async click(sessionId, { ref, x, y, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref, x, y });
      if (mode === 'plan' && (target.tag === 'button' || target.type === 'submit') && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks submitting external buttons or forms.');
      }
      const prevUrl = sess.url;
      const desc = target.label ? `"${target.label.slice(0, 32)}"` : `@${target.ref}`;
      addStep(sess, 'click', `Clicking ${desc}`);
      const { cx, cy } = await glideCursor(sess, target, `Clicking ${desc}${target.ref ? ` · @${target.ref}` : ''}`, 'inspect');
      sess.cursor = { ...sess.cursor, clicking: true, clickSeq: (sess.cursor.clickSeq ?? 0) + 1 };
      emit(sess, false);
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 });
      await sleep(90);
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: cx, y: cy, button: 'left', clickCount: 1 });
      if (animationDelayMs > 50) await sleep(Math.min(animationDelayMs, 260));
      sess.cursor = { ...sess.cursor, clicking: false };
      await waitForLoad(sess, 4500);
      const snap = await takeSnapshot(sess);
      if (snap?.url && snap.url !== prevUrl && !sess.isLocalStage) {
        sess.highlight = null;
        await scanLoadedPage(sess, snap, null);
      }
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async type(sessionId, { ref, text, submit = false, clear = true, mode = 'manual' }) {
      const sess = await ensureSession(sessionId);
      if (mode === 'plan' && !sess.isLocalStage) {
        throw new Error('Plan (read-only) mode blocks typing into external web forms.');
      }
      sess.status = 'browsing';
      const target = await resolveTarget(sess, { ref });
      if (target.type === 'password') {
        throw new Error('Typing into password fields is blocked for safety.');
      }
      const desc = target.label ? `"${target.label.slice(0, 28)}"` : `@${target.ref}`;
      addStep(sess, 'type', `Typing into ${desc}`);
      const { cx, cy } = await glideCursor(sess, target, `Typing in ${desc}`, 'inspect');
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: cx, y: cy, button: 'left', clickCount: 1 });
      await sess.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: cx, y: cy, button: 'left', clickCount: 1 });
      if (clear && target.ref) {
        await evaluate(sess, `(() => {
          const el = document.querySelector(${JSON.stringify(`[data-strata-ref="${String(target.ref).replace(ESCAPE_ATTR_RE, '\\$&')}"]`)});
          if (el && ('value' in el)) { el.focus(); el.value = ''; el.dispatchEvent(new Event('input', { bubbles: true })); }
        })()`);
      }
      await sess.cdp.send('Input.insertText', { text: String(text ?? '') });
      if (submit) {
        const enter = keySpec('Enter');
        await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', ...enter });
        await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...enter });
        await waitForLoad(sess, 5000);
      } else {
        await sleep(160);
      }
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async press(sessionId, { key }) {
      const sess = await ensureSession(sessionId);
      const spec = keySpec(key);
      if (SCROLL_KEY_RE.test(spec.key)) {
        sess.highlight = null;
      }
      addStep(sess, 'press', `Pressing ${spec.key}`);
      await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyDown', ...spec });
      await sess.cdp.send('Input.dispatchKeyEvent', { type: 'keyUp', ...spec });
      await sleep(220);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async scroll(sessionId, { direction = 'down', amount = 520, ref = null } = {}) {
      const sess = await ensureSession(sessionId);
      if (ref) {
        const target = await resolveTarget(sess, { ref });
        addStep(sess, 'scroll', `Scrolling to @${target.ref}`);
        await glideCursor(sess, target, `Scrolled to @${target.ref}`, 'inspect');
      } else {
        sess.highlight = null;
        const rawAmt = typeof amount === 'boolean' ? NaN : Number(amount);
        const amt = Number.isFinite(rawAmt) ? Math.min(100_000, Math.abs(rawAmt)) : 520;
        const dy = direction === 'up' ? -amt : direction === 'top' ? -999999 : direction === 'bottom' ? 999999 : amt;
        addStep(sess, 'scroll', `Scrolling ${direction}`);
        await evaluate(sess, `window.scrollBy({ top: ${dy}, behavior: 'instant' })`);
        await sleep(200);
      }
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async setViewport(sessionId, { preset = 'desktop', width, height }) {
      const sess = await ensureSession(sessionId);
      const base = VIEWPORT_PRESETS[preset] ?? VIEWPORT_PRESETS.desktop;
      const w = Number.isInteger(width) && width >= 320 && width <= 1920 ? width : base.width;
      const h = Number.isInteger(height) && height >= 320 && height <= 1600 ? height : base.height;
      sess.viewport = { width: w, height: h, preset: VIEWPORT_PRESETS[preset] ? preset : 'custom' };
      addStep(sess, 'viewport', `Viewport ${w}×${h} (${sess.viewport.preset})`);
      await sess.cdp.send('Emulation.setDeviceMetricsOverride', {
        width: w,
        height: h,
        deviceScaleFactor: 1,
        mobile: preset === 'mobile' || preset === 'tablet' || w < 768,
      });
      await sleep(220);
      const snap = await takeSnapshot(sess);
      return { snapshot: snap, text: formatSnapshotForModel(snap, sess.consoleErrors) };
    },

    async inspectDesign(sessionId) {
      const sess = await ensureSession(sessionId);
      sess.status = 'inspecting';
      addStep(sess, 'inspect', `Auditing layout & contrast (${sess.viewport.width}×${sess.viewport.height})`);
      emit(sess, false);
      await evaluate(sess, SNAPSHOT_EXPRESSION);
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      const sweepTargets = [];
      const auditIssues = audit?.issues ?? [];
      for (let i = 0; i < auditIssues.length && sweepTargets.length < 3; i++) {
        const item = auditIssues[i];
        sweepTargets.push({
          label: item.kind === 'low-contrast' ? 'Contrast issue' : item.kind === 'horizontal-overflow' ? 'Overflow detected' : 'Checking issue',
          tone: 'warn',
          rect: item.rect,
        });
      }
      const auditRegions = audit?.regions ?? [];
      for (let i = 0; i < auditRegions.length && sweepTargets.length < 4 && i < 3; i++) {
        const reg = auditRegions[i];
        sweepTargets.push({
          label: `Checking ${reg.label.toLowerCase()}`,
          tone: 'inspect',
          rect: reg.rect,
        });
      }

      for (const item of sweepTargets) {
        if (!item.rect) continue;
        const center = {
          x: Math.round(item.rect.x + item.rect.width / 2),
          y: Math.round(item.rect.y + Math.min(item.rect.height, 140) / 2),
        };
        await glideCursor(sess, { rect: item.rect, center }, item.label, item.tone);
      }

      sess.highlight = audit?.issues?.[0]?.rect
        ? { ...audit.issues[0].rect, label: audit.issues[0].summary.slice(0, 48), tone: 'warn' }
        : { x: 16, y: 16, width: sess.viewport.width - 32, height: Math.min(80, sess.viewport.height - 32), label: 'Visual audit passed', tone: 'ok' };

      await captureFrame(sess);
      const llmFrame = await captureLlmFrame(sess);
      emit(sess, true);
      return {
        audit,
        frame: sess.frame,
        llmFrame,
        text: formatDesignAuditForModel(audit, sess.consoleErrors),
      };
    },

    async updateHtml(sessionId, { html, title = 'Improved Design', filePath = null, workspacePath = null, mode = 'manual' }) {
      const content = String(html ?? '');
      if (!content.trim()) throw new Error('Provide the updated HTML content.');
      const sess = await ensureSession(sessionId);
      sess.status = 'updating';
      let savedRelative = null;
      if (filePath && workspacePath && mode !== 'plan') {
        const fp = String(filePath);
        const safeFull = resolveSafeWorkspaceWritePath(workspacePath, fp);
        if (safeFull) {
          writeFileSync(safeFull, content, 'utf8');
          savedRelative = fp;
        }
      }
      const snap = await openStageHtml(sess, {
        html: content,
        title,
        filePath: savedRelative,
        stepLabel: `Updated ${savedRelative || title}`,
      });
      const audit = await evaluate(sess, DESIGN_AUDIT_EXPRESSION);
      await captureFrame(sess);
      emit(sess, true);
      return {
        snapshot: snap,
        audit,
        savedFile: savedRelative,
        frame: sess.frame,
        text: `Live HTML updated in sidebar (${title}${savedRelative ? ` -> ${savedRelative}` : ''}).\n${formatDesignAuditForModel(audit, sess.consoleErrors)}\n\n${formatSnapshotForModel(snap, sess.consoleErrors)}`,
      };
    },
  };
}
