#!/usr/bin/env python3
"""Invariants and Node ESM behavioral tests for R54 Stream 2:
Desktop Host Inference, Turn Routing, Workspace Indexing & Cognitive Memory.

Covers:
  - app/host/server/inference.mjs
  - app/host/server/index-turns.mjs
  - app/host/server/workspace-index.mjs
  - app/host/server/cognitive-memory.mjs
"""

from __future__ import annotations

import json
import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("STRATA_WORK_ROOT", str(Path(__file__).resolve().parent.parent)))
SERVER_DIR = ROOT / "app" / "host" / "server"
OWNED_MODULES = (
    "inference.mjs",
    "index-turns.mjs",
    "workspace-index.mjs",
    "cognitive-memory.mjs",
)

_BATCH_SENTINEL = "__STRATA_BATCH_RESULT__:"

_BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, unlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const serverDir = process.argv[1];
const ownedModules = JSON.parse(process.argv[2]);
const modUrl = name => pathToFileURL(`${serverDir}/${name}`).href;

const results = { syntax: {}, esm_runtime: { ok: false } };

for (const name of ownedModules) {
  const fullPath = join(serverDir, name);
  try {
    const src = readFileSync(fullPath, 'utf8');
    new vm.SourceTextModule(src, { identifier: fullPath });
    results.syntax[name] = { ok: true };
  } catch (err) {
    results.syntax[name] = { ok: false, error: String(err?.stack || err) };
  }
}

try {
  const inference = await import(modUrl('inference.mjs'));
  const indexTurns = await import(modUrl('index-turns.mjs'));
  const wsIndex = await import(modUrl('workspace-index.mjs'));
  const cogMem = await import(modUrl('cognitive-memory.mjs'));

  const tmpBase = mkdtempSync(join(tmpdir(), 'strata-r54-s2-'));
  try {
    // -------------------------------------------------------------------------
    // 1. inference.mjs
    // -------------------------------------------------------------------------
    {
      const expectedExports = [
        'chatModelId',
        'currentBackend',
        'detectBackend',
        'estimateTokens',
        'inferenceLine',
        'proxyCompletion',
        'requiresRealEngine',
        'strataChatOptions',
        'streamChat',
      ].sort();
      assert.deepEqual(Object.keys(inference).sort(), expectedExports);

      assert.equal(inference.chatModelId(null), null);
      assert.equal(inference.chatModelId([]), null);
      assert.equal(inference.chatModelId(['', null, 'bge-small', 'qwen3-8b']), 'qwen3-8b');
      assert.equal(inference.chatModelId(['bge-large', 'whisper-v3']), 'bge-large');

      assert.deepEqual(
        inference.strataChatOptions({ model: 'hy4-flash-q4', thinking: 'medium', thinkingBudget: 4096 }),
        { reasoning_effort: 'high', reasoning_budget_tokens: 4096 },
      );
      assert.deepEqual(
        inference.strataChatOptions({ model: 'hy4-flash-q4', thinking: 'off', thinkingBudget: 4096 }),
        { reasoning_effort: 'none' },
      );
      assert.deepEqual(
        inference.strataChatOptions({ model: 'inkling-2-mini', thinking: 'xhigh', thinkingBudget: 999999 }),
        { reasoning_effort: 'max', reasoning_budget_tokens: 262144 },
      );
      assert.deepEqual(
        inference.strataChatOptions({ model: 'generic-llm', thinking: 'low', thinkingBudget: 0, rx7800xtAutoTune: { temperature: 0 } }),
        { reasoning_effort: 'low', reasoning_budget_tokens: 0, rx7800xtAutoTune: { temperature: 0 } },
      );

      assert.equal(inference.estimateTokens(''), 1);
      assert.equal(inference.estimateTokens('12345678'), 2);
      assert.equal(
        inference.inferenceLine({ backend: { kind: 'unavailable', name: 'No Strata engine' }, engine: { usable: true, engine: { version: '1.2' } }, settled: true }),
        'Strata engine 1.2 is installed; no model is loaded yet',
      );
      assert.equal(
        inference.inferenceLine({ settled: false }),
        'unpacking the bundled engine… (about a minute the first time)',
      );

      // Live loopback SSE test for proxyCompletion
      let capturedBody = null;
      const srv = createServer((req, res) => {
        let body = '';
        req.on('data', c => { body += c; });
        req.on('end', () => {
          capturedBody = JSON.parse(body);
          res.writeHead(200, { 'content-type': 'text/event-stream', connection: 'close' });
          res.write('data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n\n');
          res.write('data: {"strata_mcp":{"tool":"read_file","status":"ok"}}\n\n');
          res.write('data: {"choices":[{"delta":{"content":"hello "}}]}\n\n');
          res.write('data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":4}},"timings":{"predicted_per_second":88.5,"prompt_per_second":640.0}}\n\n');
          res.write('data: [DONE]\n\n');
          res.end();
        });
      });
      await new Promise(r => srv.listen(0, '127.0.0.1', r));
      const port = srv.address().port;
      try {
        const frames = [];
        const result = await inference.proxyCompletion({
          baseUrl: `http://127.0.0.1:${port}/v1`,
          message: 'hi',
          history: [
            { role: 'user', content: 'prev' },
            { role: 'invalid-role', content: 'skip' },
            { role: 'assistant', content: 'reply' },
          ],
          systemPrompt: 'sys',
          images: [{ url: 'data:image/png;base64,AA==' }],
          extra: { rx7800xtAutoTune: { temperature: 0 } },
          onFrame: f => frames.push(f),
        });
        assert.equal(capturedBody.temperature, 0);
        assert.equal(capturedBody.messages.length, 4);
        assert.equal(capturedBody.messages[0].role, 'system');
        assert.equal(capturedBody.messages[1].role, 'user');
        assert.equal(capturedBody.messages[2].role, 'assistant');
        assert.ok(Array.isArray(capturedBody.messages[3].content));
        assert.equal(capturedBody.messages[3].content.length, 2);
        assert.equal(result.tokensIn, 12);
        assert.equal(result.tokensOut, 5);
        assert.equal(result.cachedTokens, 4);
        assert.equal(result.tps, 88.5);
        assert.equal(result.promptTps, 640);
        assert.equal(result.finishReason, 'stop');
        assert.equal(result.usageSource, 'reported');
        assert.ok(frames.some(f => f.type === 'reasoning' && f.text === 'think '));
        assert.ok(frames.some(f => f.type === 'native-tool' && f.event.tool === 'read_file'));
        assert.ok(frames.some(f => f.type === 'delta' && f.text === 'hello '));
        assert.ok(frames.some(f => f.type === 'done' && f.tokensOut === 5));
      } finally {
        await new Promise(r => { srv.close(r); srv.closeAllConnections?.(); });
      }
    }

    // -------------------------------------------------------------------------
    // 2. cognitive-memory.mjs
    // -------------------------------------------------------------------------
    {
      const expectedExports = [
        'cosineInt8',
        'createCognitiveMemoryStore',
        'embedTextInt8',
        'normalizeWorkspaceKey',
      ].sort();
      assert.deepEqual(Object.keys(cogMem).sort(), expectedExports);

      const v1 = cogMem.embedTextInt8('ERR_STRATA_KV_EXPIRED cache eviction boundary');
      const v2 = cogMem.embedTextInt8('ERR_STRATA_KV_EXPIRED cache eviction boundary');
      const v3 = cogMem.embedTextInt8('cache ttl lru stale eviction');
      const v4 = cogMem.embedTextInt8('banana smoothie recipe kitchen');
      assert.equal(v1.length, 256);
      assert.deepEqual(Array.from(v1), Array.from(v2));
      for (let i = 0; i < 256; i++) assert.ok(v1[i] >= -127 && v1[i] <= 127);
      assert.ok(cogMem.cosineInt8(v1, v2) > 0.999);
      assert.ok(cogMem.cosineInt8(v1, v3) > cogMem.cosineInt8(v1, v4));
      assert.equal(cogMem.cosineInt8(null, v1), 0);

      const memDataDir = join(tmpBase, 'mem-data');
      const wsDir = join(tmpBase, 'mem-ws');
      mkdirSync(wsDir, { recursive: true });
      const citedFile = join(wsDir, 'rules.txt');
      writeFileSync(citedFile, 'v1 content', 'utf8');

      const memStore = cogMem.createCognitiveMemoryStore({ dataDir: memDataDir });
      const r1 = memStore.remember({
        title: 'Error Code Convention',
        content: 'All cache errors must start with ERR_STRATA_KV_',
        kind: 'convention',
        scope: 'workspace',
        workspacePath: wsDir,
        tags: ['errors', 'cache', 'errors'],
        citedFiles: ['rules.txt'],
        source: 'user',
      });
      assert.equal(r1.action, 'created');
      assert.deepEqual(r1.memory.tags, ['errors', 'cache']);
      assert.equal(r1.memory.stale, false);

      // Duplicate title updates in place and keeps 'user' source precedence
      const r2 = memStore.remember({
        title: 'error code convention',
        content: 'All cache errors must start with ERR_STRATA_KV_ and include reason',
        kind: 'convention',
        scope: 'workspace',
        workspacePath: wsDir,
        citedFiles: ['rules.txt'],
        source: 'auto',
      });
      assert.equal(r2.action, 'updated');
      assert.equal(r2.memory.id, r1.memory.id);
      assert.equal(r2.memory.source, 'user');

      // Modify cited file -> stale detection triggers
      writeFileSync(citedFile, 'v2 modified content', 'utf8');
      const recalled = memStore.recall({ query: 'ERR_STRATA_KV_ convention', workspacePath: wsDir, limit: 5 });
      assert.equal(recalled.length, 1);
      assert.equal(recalled[0].stale, true);
      assert.ok(recalled[0].staleFiles[0].includes('modified'));

      // recallForFirstTurn respects maxChars budget
      const ft = memStore.recallForFirstTurn({ message: 'check error codes', workspacePath: wsDir, maxChars: 600 });
      assert.ok(ft.block.length > 0 && ft.block.length <= 600);
      assert.equal(ft.memories.length, 1);

      // Delete cited file -> deleted stale marker
      unlinkSync(citedFile);
      const listed = memStore.list({ workspacePath: wsDir, limit: 10 });
      assert.equal(listed.length, 1);
      assert.ok(listed[0].staleFiles[0].includes('deleted'));

      // consolidateTurn captures explicit convention + 4-step bugfix
      const consolidated = memStore.consolidateTurn({
        userMessage: 'Remember our project convention: always use strict equality in host modules.',
        assistantAnswer: 'Fixed the caching bug and verified all unit tests pass cleanly.',
        tools: [
          { name: 'read', state: 'done', preview: 'a.mjs' },
          { name: 'edit', state: 'done', preview: 'src/cache.mjs' },
          { name: 'edit', state: 'done', preview: 'src/cache.mjs' },
          { name: 'bash', state: 'done', preview: 'npm test' },
        ],
        workspacePath: wsDir,
      });
      assert.equal(consolidated.length, 2);
      assert.equal(consolidated[0].kind, 'convention');
      assert.equal(consolidated[1].kind, 'bugfix');

      const forgotOne = memStore.forget({ id: r1.memory.id, workspacePath: wsDir });
      assert.equal(forgotOne.removed, 1);
      const forgotWs = memStore.forgetWorkspace(wsDir);
      assert.equal(forgotWs.removed, 2);
      assert.equal(memStore.list({ workspacePath: wsDir }).length, 0);
      memStore.close();
    }

    // -------------------------------------------------------------------------
    // 3. workspace-index.mjs
    // -------------------------------------------------------------------------
    {
      const expectedExports = [
        'chunkSourceFile',
        'createWorkspaceIndexManager',
        'extractSymbolsAndScopes',
      ].sort();
      assert.deepEqual(Object.keys(wsIndex).sort(), expectedExports);

      const code = [
        'export class CacheManager {',
        '  async getEntry(key) {',
        '    if (key) { return null; }',
        '  }',
        '}',
        ...Array.from({ length: 42 }, (_, i) => `const line${i} = ${i};`),
        '',
        'export function evictOldest(items) {',
        '  return items.shift();',
        '}',
      ].join('\n');
      const { symbols, chunks } = wsIndex.chunkSourceFile('src/cache.mjs', code);
      assert.deepEqual(
        symbols.map(s => `${s.kind}:${s.name}`),
        ['class:CacheManager', 'method:getEntry', 'function:evictOldest'],
      );
      assert.ok(chunks.length >= 2);
      assert.equal(chunks[0].scope, 'method getEntry');
      assert.equal(chunks[chunks.length - 1].scope, 'function evictOldest');

      const md = '# Top Heading\n\nSome paragraph.\n\n## Sub Heading\n\nMore text.\n';
      const mdRes = wsIndex.chunkSourceFile('README.md', md);
      assert.deepEqual(mdRes.symbols.map(s => s.name), ['Top Heading', 'Sub Heading']);

      assert.throws(() => wsIndex.createWorkspaceIndexManager({ dataDir: '' }), /valid dataDir/);
      const mgr = wsIndex.createWorkspaceIndexManager({ dataDir: join(tmpBase, 'ws-idx') });
      assert.equal(mgr._openCount(), 0);
      assert.equal(mgr.removeWorkspace(''), false);
      mgr.close();
    }

    // -------------------------------------------------------------------------
    // 4. index-turns.mjs
    // -------------------------------------------------------------------------
    {
      assert.equal(typeof indexTurns.SYSTEM_PROMPT, 'string');
      assert.equal(typeof indexTurns.createTurnSubsystem, 'function');

      const hostDataDir = join(tmpBase, 'host-data');
      const wsDir = join(tmpBase, 'host-ws');
      mkdirSync(join(hostDataDir, 'skills', 'custom-lint'), { recursive: true });
      writeFileSync(join(hostDataDir, 'skills', 'custom-lint', 'SKILL.md'), '# Custom Lint\nRun lint checks.\n', 'utf8');
      mkdirSync(join(wsDir, 'src'), { recursive: true });
      mkdirSync(join(wsDir, 'node_modules', 'pkg'), { recursive: true });
      writeFileSync(join(wsDir, 'README.md'), '# Hello\n', 'utf8');
      writeFileSync(join(wsDir, 'src', 'app.mjs'), 'export const x = 1;\n', 'utf8');
      writeFileSync(join(wsDir, 'node_modules', 'pkg', 'index.js'), 'module.exports = 1;\n', 'utf8');

      const hubEvents = [];
      const consolidatedCalls = [];
      const memStore = cogMem.createCognitiveMemoryStore({ dataDir: hostDataDir });
      const state = { workspaces: [{ id: 'ws1', path: wsDir }], skillState: [], activeAgentWorkspaceId: 'root' };
      const agentCalls = [];
      const fakeAgent = {
        sessionOf: () => null,
        stop: async () => {},
        compactCommand: async opts => { agentCalls.push(['compact', opts.message]); return { tokensOut: 1 }; },
        goalCommand: async opts => { agentCalls.push(['goal', opts.line]); return { tokensOut: 2 }; },
        planCommand: async opts => { agentCalls.push(['plan', opts.line]); return { tokensOut: 3 }; },
        researchCommand: async opts => { agentCalls.push(['research', opts.line]); return { tokensOut: 4 }; },
        runTurn: async opts => {
          agentCalls.push(['turn', opts.message]);
          opts.onFrame({ type: 'agent-tool', tool: { id: 't1', name: 'edit', state: 'running', preview: 'src/app.mjs' } });
          opts.onFrame({ type: 'agent-tool', tool: { id: 't2', name: 'bash', state: 'running', preview: 'npm test' } });
          opts.onFrame({ type: 'agent-tool', tool: { id: 't1', name: 'edit', state: 'done', preview: 'src/app.mjs' } });
          opts.onFrame({ type: 'delta', text: 'Done!' });
          return { tokensOut: 5 };
        },
      };
      const sub = indexTurns.createTurnSubsystem({
        HERE: serverDir,
        WORKSPACE: wsDir,
        CONTROL: null,
        store: { DATA_DIR: hostDataDir, get: () => ({ removedSkills: [], skillEdits: {}, skillPreferences: {} }) },
        hub: { send: (ev, payload) => hubEvents.push([ev, payload]) },
        models: { REAL: false },
        monitor: {},
        serving: { open: () => ({ id: 'req1' }), mark: () => {}, finish: () => {} },
        native: {
          hasLive: () => false,
          state: () => ({ defaultId: 'inst1' }),
          resolveInstance: () => ({ id: 'inst1', apiModelId: 'model-a', gpus: [0] }),
        },
        agentTools: { profileView: () => ({ blockedFolders: [] }) },
        modelProviders: { withSecrets: () => [] },
        visionProbe: { check: async () => {} },
        cognitiveMemoryStore: {
          remember: (...a) => memStore.remember(...a),
          recall: (...a) => memStore.recall(...a),
          list: (...a) => memStore.list(...a),
          forget: (...a) => memStore.forget(...a),
          recallForFirstTurn: (...a) => memStore.recallForFirstTurn(...a),
          consolidateTurn: arg => { consolidatedCalls.push(arg); return []; },
        },
        workspaceIndexManager: {},
        requestQueue: {},
        chatFolders: new Map(),
        chatAttachments: { take: () => [] },
        userRules: { promptBlock: () => '' },
        runtimeState: () => {},
        state,
        getAgent: () => fakeAgent,
        getRuntimeModels: () => ({}),
        getTimeskip: () => ({ status: () => null, stop: async () => false }),
      });

      assert.ok(state.skillState.some(s => s.id === 'commit-messages'));
      assert.ok(state.skillState.some(s => s.id === 'my-custom-lint'));

      // noteSkillUse fast-path on empty vs non-empty
      const prevEvents = hubEvents.length;
      sub.noteSkillUse([]);
      assert.equal(hubEvents.length, prevEvents);
      sub.noteSkillUse([{ id: 'commit-messages' }]);
      assert.equal(hubEvents.length, prevEvents + 1);
      assert.equal(state.skillState.find(s => s.id === 'commit-messages').useCount, 1);

      // clientName detection
      assert.equal(sub.clientName({ headers: { 'x-strata-client': 'Custom' } }), 'Custom');
      assert.equal(sub.clientName({ headers: { 'user-agent': 'curl/8.5' } }), 'curl');
      assert.equal(sub.clientName({ headers: { 'user-agent': 'python-httpx/0.27' } }), 'Python client');
      assert.equal(sub.clientName({ headers: { 'user-agent': 'undici' } }), 'Node client');
      assert.equal(sub.clientName({ headers: { 'user-agent': 'Strata/1.0' } }), 'Strata chat');
      assert.equal(sub.clientName({ headers: {} }), 'Local client');

      // readableCandidates & workspaceListing
      const cands = sub.readableCandidates(wsDir);
      assert.ok(cands.includes('README.md'));
      assert.ok(cands.some(p => p.replace(/\\/g, '/') === 'src/app.mjs'));
      assert.ok(!cands.some(p => p.includes('node_modules')));

      const listing = sub.workspaceListing(wsDir);
      assert.equal(listing.entries[0].kind, 'dir');
      assert.equal(listing.entries[0].path, 'src');
      assert.ok(listing.entries.some(e => e.path === 'README.md' && e.kind === 'file'));
      assert.ok(!listing.entries.some(e => e.path.includes('node_modules')));

      // executeCognitiveMemoryTool round-trip
      const saveMsg = sub.executeCognitiveMemoryTool('memory_remember', { title: 'Style', content: 'Prefer tabs', kind: 'preference' }, wsDir);
      assert.ok(saveMsg.text.includes('Saved memory'));
      const listMsg = sub.executeCognitiveMemoryTool('memory_list', {}, wsDir);
      assert.ok(listMsg.text.includes('Style'));

      // runAgentTurn O(1) tool dedup + slash commands
      const writtenLines = [];
      const fakeRes = { writableEnded: false, destroyed: false, write: s => { writtenLines.push(s); return true; } };
      const ctrl = new AbortController();
      await sub.runAgentTurn({ res: fakeRes, controller: ctrl, chatId: 'c1', body: {}, message: 'hello agent', workspaceId: 'ws1' });
      await new Promise(r => setImmediate(r));
      assert.equal(consolidatedCalls.length, 1);
      assert.equal(consolidatedCalls[0].tools.length, 2);
      assert.equal(consolidatedCalls[0].tools[0].id, 't1');
      assert.equal(consolidatedCalls[0].tools[0].state, 'done');
      assert.equal(consolidatedCalls[0].assistantAnswer, 'Done!');

      await sub.runAgentTurn({ res: fakeRes, controller: ctrl, chatId: 'c1', body: {}, message: '/compact', workspaceId: 'ws1' });
      await sub.runAgentTurn({ res: fakeRes, controller: ctrl, chatId: 'c1', body: {}, message: '/goal ship it', workspaceId: 'ws1' });
      assert.deepEqual(agentCalls.slice(-2), [['compact', '/compact'], ['goal', 'ship it']]);

      // createTuning().job() hex validation
      const tuning = sub.createTuning({ repoRoot: wsDir, python: 'python3' });
      assert.equal(tuning.job('not-hex!'), null);

      memStore.close();
    }

    results.esm_runtime = { ok: true, marker: 'ALL_ESM_PARITY_CHECKS_PASSED' };
  } finally {
    rmSync(tmpBase, { recursive: true, force: true });
  }
} catch (err) {
  results.esm_runtime = { ok: false, error: String(err?.stack || err) };
}

console.log('__STRATA_BATCH_RESULT__:' + JSON.stringify(results));
"""


def _run_batched_node() -> dict:
    proc = subprocess.run(
        [
            "node",
            "--experimental-vm-modules",
            "--no-warnings",
            "--input-type=module",
            "-e",
            _BATCHED_NODE_SCRIPT,
            str(SERVER_DIR),
            json.dumps(list(OWNED_MODULES)),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Batched Node ESM harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_BATCH_SENTINEL):
            return json.loads(line[len(_BATCH_SENTINEL):])
    raise AssertionError(f"Missing batch result sentinel in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


class HostInferenceWorkspaceInvariantsTest(unittest.TestCase):
    _batch_results: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._batch_results = _run_batched_node()

    def test_node_syntax_check_all_owned_modules(self) -> None:
        syntax = self._batch_results.get("syntax", {})
        for name in OWNED_MODULES:
            path = SERVER_DIR / name
            self.assertTrue(path.is_file(), f"Missing module: {path}")
            entry = syntax.get(name, {})
            self.assertTrue(
                entry.get("ok"),
                f"node syntax check failed for {name}:\n{entry.get('error', 'missing result')}",
            )

    def test_static_optimization_invariants(self) -> None:
        inf_src = (SERVER_DIR / "inference.mjs").read_text(encoding="utf-8")
        self.assertIn("const TRAILING_SLASHES_RE =", inf_src)
        self.assertIn("const VALID_MESSAGE_ROLES = new Set(", inf_src)
        self.assertIn("const HY4_FLASH_RE =", inf_src)
        self.assertIn("const INKLING2_MINI_RE =", inf_src)
        self.assertIn("function extractModelIds(", inf_src)
        self.assertNotIn("['system', 'user', 'assistant'].includes(", inf_src)

        turns_src = (SERVER_DIR / "index-turns.mjs").read_text(encoding="utf-8")
        self.assertIn("const BUNDLED_SKILLS = Object.freeze(", turns_src)
        self.assertIn("const TERMINAL_TRIAL_PHASES = new Set(", turns_src)
        self.assertIn("const seenToolIdx = memoryEnabled ? new Map() : null", turns_src)
        self.assertIn("function lastNonEmptyLine(", turns_src)
        self.assertNotIn("seenTools.findIndex(", turns_src)
        self.assertNotIn("['completed', 'cancelled', 'failed', 'interrupted'].includes(", turns_src)

        ws_src = (SERVER_DIR / "workspace-index.mjs").read_text(encoding="utf-8")
        self.assertIn("const CODE_SYMBOL_PATTERNS =", ws_src)
        self.assertIn("const MD_SYMBOL_PATTERNS =", ws_src)
        self.assertIn("function compileBlockedFolders(", ws_src)
        self.assertIn("function isBlockedNormalized(", ws_src)
        self.assertIn("while (symIdx + 1 < symLen", ws_src)
        self.assertIn("stmtAllChunks:", ws_src)

        mem_src = (SERVER_DIR / "cognitive-memory.mjs").read_text(encoding="utf-8")
        self.assertIn("const PRIORITY_KIND = Object.freeze(", mem_src)
        self.assertIn("const STANDING_KINDS = new Set(", mem_src)
        self.assertIn("const CONVENTION_PATTERNS =", mem_src)
        self.assertIn("function addChar4Gram(", mem_src)
        self.assertIn("function extractFtsTerms(", mem_src)
        self.assertIn("stmtFts:", mem_src)
        self.assertNotIn("lines.join('\\n').length", mem_src)

    def test_esm_runtime_parity_and_behavior(self) -> None:
        res = self._batch_results.get("esm_runtime", {})
        self.assertTrue(
            res.get("ok"),
            f"Node ESM behavioral parity failed:\n{res.get('error', 'missing result')}",
        )
        self.assertEqual(res.get("marker"), "ALL_ESM_PARITY_CHECKS_PASSED")


if __name__ == "__main__":
    unittest.main()
