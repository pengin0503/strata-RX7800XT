#!/usr/bin/env node
/**
 * Stdio JSON-RPC MCP server exposing Strata's Live Sidebar Visual Browser tools (`strata-visual-browser`)
 * to the Agent Harness. Proxies calls to the host's `/api/visual-browser/call` loopback endpoint so
 * every browser step streams live viewport frames, cursor glide trajectories, and `@eN` highlights
 * directly into the open chat's right-hand sidebar.
 */

import { VISUAL_BROWSER_TOOLS } from '../visual-browser-tools.mjs';

const API_BASE = (process.env.STRATA_VISUAL_BROWSER_API || '').replace(/\/+$/, '');
const TOKEN = process.env.STRATA_VISUAL_BROWSER_TOKEN || '';
const MAX_FRAME_BYTES = 16 * 1024 * 1024;
const MAX_HEADER_BYTES = 8 * 1024;
const CALL_TIMEOUT_MS = 60_000;
const LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '::1', '[::1]']);

function validateLoopbackBase(base) {
  let parsed;
  try { parsed = new URL(base); } catch { return null; }
  if ((parsed.protocol !== 'http:' && parsed.protocol !== 'https:') || !LOOPBACK_HOSTS.has(parsed.hostname)) {
    return null;
  }
  return base;
}

function write(msg, framed) {
  const payload = JSON.stringify(msg);
  if (framed) {
    const body = Buffer.from(payload, 'utf8');
    process.stdout.write(`Content-Length: ${body.length}\r\n\r\n`);
    process.stdout.write(body);
  } else {
    process.stdout.write(`${payload}\n`);
  }
}

async function callHostTool(name, args) {
  if (!API_BASE || !TOKEN) {
    throw new Error('Visual browser bridge is not configured on this host.');
  }
  const safeBase = validateLoopbackBase(API_BASE);
  if (!safeBase) {
    throw new Error('Visual browser bridge must target a loopback host.');
  }
  const safeName = typeof name === 'string' && name.trim() ? name.trim() : '';
  if (!safeName) throw new Error('Visual browser tool name is required.');
  const safeArgs = args && typeof args === 'object' && !Array.isArray(args) ? args : {};

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), CALL_TIMEOUT_MS);
  timer.unref?.();
  try {
    const response = await fetch(`${safeBase}/call`, {
      method: 'POST',
      redirect: 'error',
      headers: {
        'content-type': 'application/json',
        authorization: `Bearer ${TOKEN}`,
      },
      body: JSON.stringify({ name: safeName, args: safeArgs }),
      signal: controller.signal,
    });
    const raw = await response.json().catch(() => null);
    const body = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw : {};
    if (!response.ok) {
      throw new Error(body.error || `Visual browser failed (${response.status}).`);
    }
    const content = [{ type: 'text', text: String(body.text ?? 'Done.') }];
    if (body.includeImage === true && typeof body.frame === 'string' && body.frame.startsWith('data:image/jpeg;base64,')) {
      content.push({
        type: 'image',
        data: body.frame.slice('data:image/jpeg;base64,'.length),
        mimeType: 'image/jpeg',
      });
    }
    return { content };
  } finally {
    clearTimeout(timer);
  }
}

async function handle(rawText, framed) {
  const trimmed = rawText.trim();
  if (!trimmed) return;
  let req;
  try { req = JSON.parse(trimmed); } catch { return; }
  if (!req || typeof req !== 'object' || Array.isArray(req) || req.id === undefined || req.id === null) return;

  try {
    if (req.method === 'initialize') {
      write({
        jsonrpc: '2.0',
        id: req.id,
        result: {
          protocolVersion: req.params?.protocolVersion ?? '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: 'strata-visual-browser', version: '1.0.0' },
        },
      }, framed);
      return;
    }
    if (req.method === 'ping') {
      write({ jsonrpc: '2.0', id: req.id, result: {} }, framed);
      return;
    }
    if (req.method === 'tools/list') {
      write({
        jsonrpc: '2.0',
        id: req.id,
        result: {
          tools: VISUAL_BROWSER_TOOLS.map(t => ({
            name: t.name,
            description: t.description,
            inputSchema: t.parameters,
          })),
        },
      }, framed);
      return;
    }
    if (req.method === 'tools/call') {
      const name = req.params?.name;
      const args = req.params?.arguments ?? {};
      try {
        const result = await callHostTool(name, args);
        write({ jsonrpc: '2.0', id: req.id, result }, framed);
      } catch (err) {
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            isError: true,
            content: [{ type: 'text', text: String(err?.message ?? err) }],
          },
        }, framed);
      }
      return;
    }
    write({ jsonrpc: '2.0', id: req.id, error: { code: -32601, message: `Method not found: ${req.method}` } }, framed);
  } catch (err) {
    write({ jsonrpc: '2.0', id: req.id, error: { code: -32000, message: String(err?.message ?? err) } }, framed);
  }
}

process.stdout.on('error', err => {
  if (err?.code === 'EPIPE') process.exit(0);
});

let buf = Buffer.alloc(0);
let pending = 0;
let closed = false;
let exiting = false;

function maybeExit() {
  if (!closed || pending > 0 || exiting) return;
  exiting = true;
  if (process.stdout.writable && !process.stdout.writableEnded) {
    process.stdout.write('', () => process.exit(0));
  } else {
    process.exit(0);
  }
}

function dispatch(rawText, framed) {
  pending++;
  void handle(rawText, framed).finally(() => {
    pending--;
    maybeExit();
  });
}

function findHeaderEnd(buffer) {
  const crlf = buffer.indexOf('\r\n\r\n');
  const lf = buffer.indexOf('\n\n');
  if (crlf !== -1 && (lf === -1 || crlf < lf)) return { index: crlf, sepLen: 4 };
  if (lf !== -1) return { index: lf, sepLen: 2 };
  return null;
}

function drainBuffer() {
  while (buf.length > 0) {
    let start = 0;
    while (start < buf.length && (buf[start] === 0x0d || buf[start] === 0x0a)) start++;
    if (start > 0) buf = buf.subarray(start);
    if (buf.length === 0) break;

    const prefix = buf.subarray(0, Math.min(buf.length, 32)).toString('latin1');
    if (/^content-length\s*:/i.test(prefix)) {
      const headerEnd = findHeaderEnd(buf);
      if (!headerEnd) {
        if (buf.length > MAX_HEADER_BYTES) buf = Buffer.alloc(0);
        break;
      }
      if (headerEnd.index > MAX_HEADER_BYTES) {
        buf = buf.subarray(headerEnd.index + headerEnd.sepLen);
        continue;
      }
      const headerText = buf.subarray(0, headerEnd.index).toString('latin1');
      const match = /^content-length\s*:\s*(\d+)\s*$/im.exec(headerText);
      const contentLength = match ? Number(match[1]) : -1;
      const bodyStart = headerEnd.index + headerEnd.sepLen;
      if (!Number.isSafeInteger(contentLength) || contentLength < 0 || contentLength > MAX_FRAME_BYTES) {
        buf = buf.subarray(bodyStart);
        continue;
      }
      if (buf.length < bodyStart + contentLength) break;
      const body = buf.subarray(bodyStart, bodyStart + contentLength).toString('utf8');
      buf = buf.subarray(bodyStart + contentLength);
      if (body.trim()) dispatch(body, true);
      continue;
    }

    const nl = buf.indexOf(0x0a);
    if (nl === -1) {
      if (buf.length > MAX_FRAME_BYTES) buf = Buffer.alloc(0);
      break;
    }
    const lineBuf = buf.subarray(0, nl);
    buf = buf.subarray(nl + 1);
    if (lineBuf.length > MAX_FRAME_BYTES) continue;
    const line = lineBuf.toString('utf8').trim();
    if (line) dispatch(line, false);
  }
}

process.stdin.on('data', chunk => {
  const part = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
  if (buf.length + part.length > MAX_FRAME_BYTES + MAX_HEADER_BYTES) {
    buf = Buffer.alloc(0);
    return;
  }
  buf = buf.length === 0 ? part : Buffer.concat([buf, part]);
  drainBuffer();
});

process.stdin.on('end', () => {
  if (buf.length > 0 && buf.length <= MAX_FRAME_BYTES) {
    const tail = buf.toString('utf8').trim();
    if (tail && !/^content-length\s*:/i.test(tail)) dispatch(tail, false);
    buf = Buffer.alloc(0);
  }
  closed = true;
  maybeExit();
});
process.stdin.on('close', () => {
  closed = true;
  maybeExit();
});
