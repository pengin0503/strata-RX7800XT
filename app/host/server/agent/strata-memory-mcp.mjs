#!/usr/bin/env node
/**
 * Stdio JSON-RPC MCP server exposing Strata's Cognitive Memory & Hybrid Workspace Index tools
 * (`strata-memory`) to the Agent Harness. Proxies calls to the host's `/api/internal/memory/call`
 * loopback endpoint with a per-launch 256-bit bearer token.
 */
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const API_BASE = process.env.STRATA_MEMORY_API || '';
const TOKEN = process.env.STRATA_MEMORY_TOKEN || '';
const LOOPBACK_HOST = /^(?:localhost|127(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}|\[::1\]|::1)$/i;
const MAX_MCP_BODY_BYTES = 16 * 1024 * 1024;

export const STRATA_MEMORY_TOOLS = [
  {
    name: 'memory_remember',
    description: 'Save a durable project convention, user preference, architectural decision, or verified bugfix lesson so future chat sessions remember it automatically.',
    annotations: { readOnlyHint: false },
    parameters: {
      type: 'object',
      properties: {
        title: { type: 'string', description: 'Short summary title (e.g. "KV error code prefix").' },
        content: { type: 'string', description: 'Clear, self-contained convention, decision, or lesson to persist.' },
        kind: { type: 'string', enum: ['convention', 'preference', 'architecture', 'decision', 'bugfix', 'fact'], description: 'Category of memory (default: convention).' },
        scope: { type: 'string', enum: ['workspace', 'global'], description: '"workspace" for this folder only (default), or "global" across all projects.' },
        workspace_path: { type: 'string', description: 'Working folder path for workspace-scoped memories (optional; defaults to active workspace).' },
        cited_files: { type: 'array', items: { type: 'string' }, description: 'Optional relative or absolute file paths this note depends on, used for staleness checks.' },
      },
      required: ['content'],
      additionalProperties: false,
    },
  },
  {
    name: 'memory_recall',
    description: 'Search saved cross-session workspace and global memories using hybrid BM25 + semantic vector retrieval.',
    annotations: { readOnlyHint: true },
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Keywords or question to recall relevant conventions, past decisions, or bugfixes.' },
        kind: { type: 'string', enum: ['convention', 'preference', 'architecture', 'decision', 'bugfix', 'fact'], description: 'Optional filter by memory kind.' },
        workspace_path: { type: 'string', description: 'Optional working folder path.' },
        limit: { type: 'integer', minimum: 1, maximum: 20, description: 'Maximum results to return (default: 6).' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'memory_list',
    description: 'List saved cross-session memories for the current workspace and global scope.',
    annotations: { readOnlyHint: true },
    parameters: {
      type: 'object',
      properties: {
        workspace_path: { type: 'string', description: 'Optional working folder path.' },
        limit: { type: 'integer', minimum: 1, maximum: 50, description: 'Maximum memories to list (default: 20).' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'memory_forget',
    description: 'Delete an outdated or unwanted saved memory by ID or matching query.',
    annotations: { readOnlyHint: false },
    parameters: {
      type: 'object',
      properties: {
        id: { type: 'string', description: 'Exact memory ID (e.g. "mem_...") to delete.' },
        query: { type: 'string', description: 'If ID is unknown, deletes the top matching memory for this query.' },
        workspace_path: { type: 'string', description: 'Optional working folder path.' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'workspace_search',
    description: 'Hybrid codebase search combining AST symbol definitions, SQLite FTS5 BM25, and semantic vectors via Reciprocal Rank Fusion (RRF). Returns ranked file + scope + line-range code excerpts in one call.',
    annotations: { readOnlyHint: true },
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Symbol name, concept, error message, or architectural question to search for.' },
        workspace_path: { type: 'string', description: 'Workspace folder path to search (optional; defaults to active workspace).' },
        path_filter: { type: 'string', description: 'Optional substring filter on relative file path (e.g. "server/agent" or ".py").' },
        limit: { type: 'integer', minimum: 1, maximum: 15, description: 'Maximum ranked code excerpts to return (default: 6).' },
      },
      required: ['query'],
      additionalProperties: false,
    },
  },
];

const TOOL_NAMES = new Set(STRATA_MEMORY_TOOLS.map(t => t.name));

function resolveLoopbackBase(rawBase) {
  let u;
  try { u = new URL(rawBase); } catch { return null; }
  if ((u.protocol !== 'http:' && u.protocol !== 'https:') || !LOOPBACK_HOST.test(u.hostname)) return null;
  return `${u.origin}${u.pathname.replace(/\/+$/, '')}`;
}

async function callHostTool(name, args) {
  if (typeof name !== 'string' || !TOOL_NAMES.has(name)) {
    throw new Error(`Unknown memory tool: ${String(name ?? '')}`);
  }
  if (!API_BASE || !TOKEN) {
    throw new Error('Strata cognitive memory bridge is not configured on this host.');
  }
  const base = resolveLoopbackBase(API_BASE);
  if (!base) {
    throw new Error('Strata cognitive memory bridge endpoint must be a loopback HTTP(S) URL.');
  }
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), 30_000);
  timer.unref?.();
  try {
    const response = await fetch(`${base}/call`, {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        authorization: `Bearer ${TOKEN}`,
      },
      body: JSON.stringify({ name, args: args && typeof args === 'object' && !Array.isArray(args) ? args : {} }),
      signal: ac.signal,
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body?.error || `Memory tool failed (${response.status}).`);
    }
    return { content: [{ type: 'text', text: String(body.text ?? 'Done.') }] };
  } finally {
    clearTimeout(timer);
  }
}

const isEntrypoint = Boolean(process.argv[1]) && (
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href ||
  process.argv[1].endsWith('strata-memory-mcp.mjs')
);

if (isEntrypoint) {
  let useContentLength = false;
  let buffer = Buffer.alloc(0);
  let inFlight = 0;
  let stdinClosed = false;

  process.stdout.on('error', err => {
    if (err?.code === 'EPIPE') process.exit(0);
  });

  function write(msg) {
    const json = JSON.stringify(msg);
    if (useContentLength) {
      process.stdout.write(`Content-Length: ${Buffer.byteLength(json, 'utf8')}\r\n\r\n${json}`);
    } else {
      process.stdout.write(`${json}\n`);
    }
  }

  function maybeExit() {
    if (!stdinClosed || inFlight !== 0) return;
    process.exitCode = 0;
    process.stdout.write('', () => process.exit(0));
  }

  async function handleMessage(raw) {
    let req;
    try { req = JSON.parse(raw); } catch {
      write({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } });
      return;
    }
    if (!req || typeof req !== 'object' || Array.isArray(req)) {
      write({ jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } });
      return;
    }
    if (req.id === undefined || req.id === null) return;
    if (typeof req.method !== 'string') {
      write({ jsonrpc: '2.0', id: req.id, error: { code: -32600, message: 'Invalid Request' } });
      return;
    }

    inFlight += 1;
    try {
      if (req.method === 'initialize') {
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            protocolVersion: '2024-11-05',
            capabilities: { tools: {} },
            serverInfo: { name: 'strata-memory', version: '1.0.0' },
          },
        });
        return;
      }
      if (req.method === 'ping') {
        write({ jsonrpc: '2.0', id: req.id, result: {} });
        return;
      }
      if (req.method === 'tools/list') {
        write({
          jsonrpc: '2.0',
          id: req.id,
          result: {
            tools: STRATA_MEMORY_TOOLS.map(t => ({
              name: t.name,
              description: t.description,
              annotations: t.annotations,
              inputSchema: t.parameters,
            })),
          },
        });
        return;
      }
      if (req.method === 'tools/call') {
        const name = req.params?.name;
        const args = req.params?.arguments ?? {};
        try {
          const result = await callHostTool(name, args);
          write({ jsonrpc: '2.0', id: req.id, result });
        } catch (err) {
          write({
            jsonrpc: '2.0',
            id: req.id,
            result: {
              isError: true,
              content: [{ type: 'text', text: String(err?.message ?? err) }],
            },
          });
        }
        return;
      }
      write({ jsonrpc: '2.0', id: req.id, error: { code: -32601, message: `Method not found: ${req.method}` } });
    } catch (err) {
      write({ jsonrpc: '2.0', id: req.id, error: { code: -32000, message: String(err?.message ?? err) } });
    } finally {
      inFlight -= 1;
      maybeExit();
    }
  }

  function drainBuffer() {
    while (buffer.length > 0) {
      if (useContentLength) {
        let start = 0;
        while (start < buffer.length && (buffer[start] === 0x0d || buffer[start] === 0x0a)) start += 1;
        if (start > 0) buffer = buffer.subarray(start);
        if (buffer.length === 0) return;
      }
      const head = buffer.subarray(0, Math.min(buffer.length, 64)).toString('ascii');
      if (useContentLength || /^(?:Content-Length|Content-Type):/i.test(head)) {
        const sep = buffer.indexOf('\r\n\r\n');
        if (sep === -1) return;
        const headers = buffer.subarray(0, sep).toString('ascii');
        const match = /(?:^|\r\n)Content-Length:\s*(\d+)(?:\r\n|$)/i.exec(headers);
        if (!match) {
          buffer = buffer.subarray(sep + 4);
          write({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Invalid Content-Length header' } });
          continue;
        }
        const bodyLen = Number(match[1]);
        if (!Number.isSafeInteger(bodyLen) || bodyLen < 0 || bodyLen > MAX_MCP_BODY_BYTES) {
          buffer = buffer.subarray(sep + 4);
          write({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Content-Length out of range' } });
          continue;
        }
        const totalLen = sep + 4 + bodyLen;
        if (buffer.length < totalLen) return;
        useContentLength = true;
        const body = buffer.subarray(sep + 4, totalLen).toString('utf8');
        buffer = buffer.subarray(totalLen);
        void handleMessage(body);
        continue;
      }
      const nl = buffer.indexOf(0x0a);
      if (nl === -1) return;
      const line = buffer.subarray(0, nl).toString('utf8').trim();
      buffer = buffer.subarray(nl + 1);
      if (line) void handleMessage(line);
    }
  }

  process.stdin.on('data', chunk => {
    buffer = Buffer.concat([buffer, Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)]);
    drainBuffer();
  });
  process.stdin.on('end', () => {
    const trailing = buffer.toString('utf8').trim();
    buffer = Buffer.alloc(0);
    if (trailing && !/^Content-Length:/i.test(trailing)) void handleMessage(trailing);
    stdinClosed = true;
    maybeExit();
  });
}
