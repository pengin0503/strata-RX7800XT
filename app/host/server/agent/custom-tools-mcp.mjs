#!/usr/bin/env node
/**
 * The app's own tool server for the tools a person writes in Settings -> Tools.
 *
 *   node custom-tools-mcp.mjs instructions <tools.json>   one tool per instruction tool: calling it returns the person's text
 *   node custom-tools-mcp.mjs commands     <tools.json>   one tool per command tool: calling it runs the person's command
 *
 * It speaks the Model Context Protocol over stdio (both newline-delimited JSON-RPC and Content-Length framed JSON-RPC), the transport
 * the Harness's MCP client uses for a program it starts. The file is re-read on every request, so a change in Settings is seen without
 * restarting anything. The assistant's text for a command tool reaches the command in the STRATA_INPUT environment variable (never
 * spliced into the command line, so it cannot add commands of its own). A command runs in the shell that suits it (PowerShell for a
 * Windows command that reads as PowerShell, cmd.exe for the rest, sh elsewhere), in its own folder or the one the assistant names, gets
 * 2 minutes unless its tool allows more (up to an hour) and 20,000 characters of output (custom-command-run.mjs).
 */
import { readFileSync } from 'node:fs';
import { runCommand } from './custom-command-run.mjs';

const MAX_FRAME_BYTES = 10 * 1024 * 1024;
const MAX_HEADER_BYTES = 8 * 1024;

const [mode, file] = process.argv.slice(2);
if (!['instructions', 'commands'].includes(mode) || !file) { console.error('usage: custom-tools-mcp.mjs instructions|commands <tools.json>'); process.exit(2); }

const load = () => {
  try {
    const parsed = JSON.parse(readFileSync(file, 'utf8'));
    const section = parsed && typeof parsed === 'object' ? parsed[mode] : null;
    return section && typeof section === 'object' && !Array.isArray(section) ? section : {};
  } catch {
    return {};
  }
};

const schema = mode === 'commands'
  ? { type: 'object', properties: {
    input: { type: 'string', description: 'Text to give the command (optional).' },
    cwd: { type: 'string', description: 'The folder to run the command in (optional). Give the working folder of this chat when the command uses relative paths.' },
  }, additionalProperties: false }
  : { type: 'object', properties: {}, additionalProperties: false };

function listTools() {
  return Object.entries(load()).filter(([, t]) => t && typeof t === 'object' && !Array.isArray(t)).map(([name, t]) => ({ name, description: String(t.description ?? ''), inputSchema: schema, annotations: mode === 'instructions' ? { readOnlyHint: true } : {} }));
}

async function call(name, args) {
  const safeArgs = args && typeof args === 'object' && !Array.isArray(args) ? args : {};
  const tools = load();
  const t = Object.hasOwn(tools, name) ? tools[name] : null;
  if (!t || typeof t !== 'object' || Array.isArray(t)) return { isError: true, content: [{ type: 'text', text: 'That tool is no longer available.' }] };
  if (mode === 'instructions') return { content: [{ type: 'text', text: String(t.text ?? '') }] };
  const r = await runCommand({ command: String(t.command ?? ''), input: safeArgs.input, callCwd: safeArgs.cwd, cwd: t.cwd, shell: t.shell, timeoutSec: t.timeoutSec });
  return { isError: !r.ok, content: [{ type: 'text', text: r.text }] };
}

function send(message, framed) {
  const payload = JSON.stringify({ jsonrpc: '2.0', ...message });
  if (framed) {
    const body = Buffer.from(payload, 'utf8');
    process.stdout.write(`Content-Length: ${body.length}\r\n\r\n`);
    process.stdout.write(body);
  } else {
    process.stdout.write(`${payload}\n`);
  }
}

async function handle(rawText, framed) {
  let msg;
  try { msg = JSON.parse(rawText); } catch { return; }
  if (!msg || typeof msg !== 'object' || Array.isArray(msg)) return;
  const { id, method, params } = msg;
  if (id === undefined) return;                                  // notifications need no answer
  try {
    if (method === 'initialize') {
      return send({ id, result: { protocolVersion: params?.protocolVersion ?? '2024-11-05', capabilities: { tools: { listChanged: false } }, serverInfo: { name: `strata-${mode}`, version: '1.0.0' } } }, framed);
    }
    if (method === 'ping') return send({ id, result: {} }, framed);
    if (method === 'tools/list') return send({ id, result: { tools: listTools() } }, framed);
    if (method === 'tools/call') return send({ id, result: await call(String(params?.name ?? ''), params?.arguments ?? {}) }, framed);
    return send({ id, error: { code: -32601, message: `Method not found: ${method}` } }, framed);
  } catch (e) {
    return send({ id, error: { code: -32603, message: String(e?.message ?? e) } }, framed);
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
    // Strip leading whitespace/newlines between messages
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
