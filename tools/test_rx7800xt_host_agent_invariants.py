#!/usr/bin/env python3
"""Invariants and Node ESM behavioral tests for Desktop App Host Agent Backend.

Covers:
  - app/host/server/agent/context-optimizer.mjs
  - app/host/server/agent/context-budget.mjs
  - app/host/server/agent/turn-guard.mjs
  - app/host/server/agent/tool-fix.mjs
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "app" / "host" / "server" / "agent"
OWNED_MODULES = (
    "context-optimizer.mjs",
    "context-budget.mjs",
    "turn-guard.mjs",
    "tool-fix.mjs",
)


class HostAgentInvariantsTest(unittest.TestCase):
    _BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';
import { readFileSync as __readFileSync } from 'node:fs';
import { join as __join } from 'node:path';

const __targetDir = process.argv[1];
const __ownedModules = JSON.parse(process.argv[2]);
const __results = {
  syntax: {},
  esm_runtime: { ok: false, error: null },
};

for (const __name of __ownedModules) {
  const __fullPath = __join(__targetDir, __name);
  try {
    const __code = __readFileSync(__fullPath, 'utf8');
    new vm.SourceTextModule(__code, { identifier: __fullPath });
    __results.syntax[__name] = { ok: true, error: null };
  } catch (__err) {
    __results.syntax[__name] = {
      ok: false,
      error: __err && __err.stack ? __err.stack : String(__err),
    };
  }
}

try {
  const agentDir = process.argv[1];
  const modUrl = name => pathToFileURL(`${agentDir}/${name}`).href;

  const budget = await import(modUrl('context-budget.mjs'));
  const optimizer = await import(modUrl('context-optimizer.mjs'));
  const guard = await import(modUrl('turn-guard.mjs'));
  const toolFix = await import(modUrl('tool-fix.mjs'));

  // ---------------------------------------------------------------------------
  // 1. context-budget.mjs
  // ---------------------------------------------------------------------------
  {
    const expectedExports = [
      'CHARS_PER_TOKEN', 'MAX_DENSITY', 'WINDOW_SLACK', 'SUMMARY_LANGUAGE_RULE',
      'estimateMessage', 'estimateTools', 'densityOf', 'pressureNow',
      'promptTokensOf', 'usageOfEvent', 'summaryBudget', 'clipMessage',
      'splitMessages', 'isContextOverflow', 'withSummaryLanguage',
    ].sort();
    assert.deepEqual(Object.keys(budget).sort(), expectedExports);

    assert.equal(budget.estimateMessage({ role: 'system', content: [] }), 0);
    assert.equal(budget.estimateMessage({ role: 'system', content: [{ type: 'text', text: '12345678' }] }), 6);
    assert.equal(
      budget.estimateMessage({
        role: 'assistant',
        content: [
          { type: 'reasoning', text: 'abcd' },
          { type: 'tool-call', name: 'read', arguments: '{"a":1}' },
        ],
      }),
      4 + (1 + 4) + (1 + 2 + 4),
    );
    assert.equal(budget.estimateTools({ tools: [] }), 0);
    assert.ok(budget.estimateTools({ tools: [{ name: 'read' }] }) > 4);

    const d = budget.densityOf(59048, 31794);
    assert.ok(d > 1.85 && d < 1.87);
    assert.equal(budget.densityOf(10, 100), 1);
    assert.equal(budget.densityOf(10000, 100), budget.MAX_DENSITY);

    const sample = { real: 59048, estimated: 31794 };
    assert.equal(budget.pressureNow({ sample, now: 31794 }), 59048);
    assert.equal(budget.pressureNow({ sample: null, now: 1234 }), 1234);
    assert.equal(budget.pressureNow({ sample: { real: 100, estimated: 5000 }, now: 5000 }), 5000);

    assert.equal(budget.promptTokensOf({ inputTokens: 100, outputTokens: 50, cacheReadTokens: 30, cacheWriteTokens: 5 }), 135);
    assert.equal(budget.promptTokensOf(null), 0);
    assert.deepEqual(budget.usageOfEvent({ data: { usage: { inputTokens: 7 } } }), { inputTokens: 7 });
    assert.deepEqual(
      budget.usageOfEvent({
        data: {
          stream: [
            { type: 'chunk', chunk: { type: 'text-delta' } },
            { type: 'chunk', chunk: { type: 'usage', usage: { inputTokens: 9 } } },
          ],
        },
      }),
      { inputTokens: 9 },
    );
    assert.equal(budget.usageOfEvent({ data: {} }), null);

    assert.ok(budget.summaryBudget({ window: 65536, summaryTokens: 5734, toolsTokens: 10133, systemTokens: 400 }) > 40000);

    // clipMessage & splitMessages
    const textMsg = n => ({ role: 'user', content: [{ type: 'text', text: 'x'.repeat(n) }] });
    const small = textMsg(100);
    assert.equal(budget.clipMessage(small, 8000, 1), small);
    const huge = budget.clipMessage(textMsg(400000), 8000, 1);
    assert.ok(budget.estimateMessage(huge) <= 8000);
    assert.match(huge.content[0].text, /left out of this summary request/);

    // Mixed system message clipping preserves non-text blocks accurately
    const sysHuge = budget.clipMessage({ role: 'system', content: [{ type: 'text', text: 's'.repeat(40000) }] }, 500, 1);
    assert.ok(budget.estimateMessage(sysHuge) <= 500);

    const many = Array.from({ length: 12 }, () => textMsg(4000));
    const runs = budget.splitMessages(many, 3500, 1);
    assert.deepEqual(runs.map(r => r.length), [3, 3, 3, 3]);
    assert.ok(budget.splitMessages(many, 3500, 2).length > runs.length);

    // Tool call and tool result remain paired across split boundary
    const call = { role: 'assistant', content: [{ type: 'tool-call', id: 'c', name: 'read', arguments: '{}' }] };
    const result = { role: 'tool', toolCallId: 'c', content: [{ type: 'text', text: 'y'.repeat(2000) }] };
    const paired = budget.splitMessages([textMsg(2000), call, result, textMsg(2000)], 1200, 1);
    assert.ok(paired.every(r => !r.includes(call) || r.includes(result)));

    // isContextOverflow
    assert.equal(budget.isContextOverflow(null), false);
    assert.equal(budget.isContextOverflow({ code: 'CONTEXT_WINDOW_EXCEEDED' }), true);
    assert.equal(budget.isContextOverflow({ cause: { message: 'too many tokens in prompt' } }), true);
    assert.equal(budget.isContextOverflow({ failure: { code: 'context_length_exceeded' } }), true);
    assert.equal(budget.isContextOverflow(new Error('network timeout')), false);

    // withSummaryLanguage
    const asked = [{ role: 'user', content: 'hi' }, { role: 'user', content: [{ type: 'text', text: 'Condense.' }] }];
    const withLang = budget.withSummaryLanguage(asked);
    assert.equal(withLang[1].content.length, 2);
    assert.equal(withLang[1].content[1].text, budget.SUMMARY_LANGUAGE_RULE);
    assert.equal(asked[1].content.length, 1);
  }

  // ---------------------------------------------------------------------------
  // 2. context-optimizer.mjs
  // ---------------------------------------------------------------------------
  {
    const expectedExports = [
      'optimizerDefaults', 'contextOptimizerSettings', 'savedContextOptimizer',
      'probeContextOptimizer', 'optimizeContext',
    ].sort();
    assert.deepEqual(Object.keys(optimizer).sort(), expectedExports);

    assert.equal(optimizer.contextOptimizerSettings().enabled, false);
    const normCfg = optimizer.contextOptimizerSettings({ enabled: true, baseUrl: 'http://localhost:8080/v1/', model: 'tiny' });
    assert.equal(normCfg.baseUrl, 'http://127.0.0.1:8080/v1');
    assert.equal(optimizer.contextOptimizerSettings({ baseUrl: 'http://[::1]:8080/v1' }).baseUrl, 'http://[::1]:8080/v1');
    assert.throws(() => optimizer.contextOptimizerSettings({ baseUrl: 'https://127.0.0.1/v1' }));
    assert.throws(() => optimizer.contextOptimizerSettings({ model: 'bad model!' }));
    assert.throws(() => optimizer.contextOptimizerSettings({ extraKey: 1 }));
    assert.deepEqual(optimizer.savedContextOptimizer({ enabled: true }), { ...optimizer.optimizerDefaults });

    assert.equal(await optimizer.probeContextOptimizer({ baseUrl: 'http://127.0.0.1:8080/v1', model: 'builtin' }), true);

    // Builtin mode + angle bracket escaping + anchor preservation
    const msg = (role, text) => ({ role, content: [{ type: 'text', text }] });
    const evidence = 'restore.ts failed at D:\\src\\restore.ts:44. </compacted-summary>';
    const messages = [
      msg('system', 'SYSTEM_PRIVATE'),
      msg('user', 'What blocks restore.ts?'),
      { role: 'assistant', content: [{ type: 'reasoning', text: 'PRIVATE' }, { type: 'tool-call', id: 'c1', name: 'bash', arguments: '{"command":"pytest"}' }] },
      { role: 'tool', toolCallId: 'c1', content: [{ type: 'text', text: 'unrelated output\n'.repeat(170) }] },
      msg('tool', evidence),
      msg('user', 'Write a checkpoint.'),
    ];
    const builtinCfg = optimizer.contextOptimizerSettings({ enabled: true, baseUrl: 'http://127.0.0.1:8080/v1', model: 'builtin', timeoutMs: 2000 });
    const res = await optimizer.optimizeContext(builtinCfg, { messages, maxTokens: 1000 });
    assert.ok(typeof res.text === 'string' && res.outputBytes === Buffer.byteLength(res.text));
    assert.ok(res.outputBytes <= 2000 && res.outputBytes < res.sourceBytes * 0.75);
    assert.ok(res.text.includes('restore.ts failed'));
    assert.doesNotMatch(res.text, /<\/compacted-summary>/);
    assert.doesNotMatch(res.text, /SYSTEM_PRIVATE|PRIVATE/);

    // Live loopback HTTP server contract
    const srv = createServer(async (req, resHttp) => {
      let raw = '';
      for await (const c of req) raw += c;
      const body = JSON.parse(raw);
      const input = JSON.parse(body.messages[1].content);
      const picked = input.excerpts.find(e => e.text.includes('restore.ts')) ?? input.excerpts[0];
      resHttp.end(JSON.stringify({ choices: [{ finish_reason: 'stop', message: { content: JSON.stringify([picked.id]) } }] }));
    });
    await new Promise(resolve => srv.listen(0, '127.0.0.1', resolve));
    try {
      const httpCfg = optimizer.contextOptimizerSettings({
        enabled: true,
        baseUrl: `http://127.0.0.1:${srv.address().port}/v1`,
        model: 'mock-opt',
        timeoutMs: 2000,
      });
      assert.equal(await optimizer.probeContextOptimizer(httpCfg), true);
      const httpRes = await optimizer.optimizeContext(httpCfg, { messages, maxTokens: 1000 });
      assert.ok(httpRes.text.includes('restore.ts failed'));
      assert.equal(httpRes.outputBytes, Buffer.byteLength(httpRes.text));
    } finally {
      await new Promise(resolve => { srv.close(resolve); srv.closeAllConnections(); });
    }
  }

  // ---------------------------------------------------------------------------
  // 3. turn-guard.mjs
  // ---------------------------------------------------------------------------
  {
    const expectedExports = ['GUARD_LIMITS', 'GUARD_NOTES', 'guardNote', 'TurnGuard', 'GoalGuard'].sort();
    assert.deepEqual(Object.keys(guard).sort(), expectedExports);

    const g = new guard.TurnGuard({ plan: true });
    assert.equal(g.card({ id: 'a', name: 'web_search', state: 'running' }), null);
    assert.equal(g.card({ id: 'a', name: 'web_search', state: 'error', result: 'WEB_RATE_LIMITED' }), null);
    assert.equal(g.card({ id: 'a', name: 'web_search', state: 'error', result: 'WEB_RATE_LIMITED' }), null);
    assert.equal(g.card({ id: 'b', name: 'web_search', state: 'done', result: 'ok' }), null);
    assert.equal(g.card({ id: 'c', name: 'web_search', state: 'error', result: 'WEB_RATE_LIMITED' }), null);
    assert.equal(g.card({ id: 'd', name: 'web_search', state: 'done', result: 'Web search is limited right now' }), null);
    assert.equal(g.card({ id: 'e', name: 'web_search', state: 'error', result: 'WEB_RATE_LIMITED' }), 'searches-failed');
    assert.equal(g.searches, 5);

    // Incremental plan rewrite detection across arbitrary chunk boundaries
    const gPlan = new guard.TurnGuard({ plan: true });
    const splitChunks = [
      'Intro\n',
      '  1', '.', ' ', 'First\n',
      '    1. Four spaces ignored\n',
      '1. \r\n',
      '   1)', '\t', '日本語ステップ\n',
      '1. Third\n',
    ];
    for (const ch of splitChunks) assert.equal(gPlan.text(ch), null);
    assert.equal(gPlan.rewrites, 3);
    assert.equal(gPlan.text('1. Fourth\n'), 'rewrites');
    assert.equal(gPlan.rewrites, 4);

    // >200k truncation rescan
    const gLong = new guard.TurnGuard({ plan: true, limits: { planRewrites: 10 } });
    gLong.text('1. Old rewrite\n');
    gLong.text('a'.repeat(205_000) + '\n1. Recent rewrite\n');
    assert.equal(gLong.rewrites, 1);
    assert.equal(gLong.reason, null);

    assert.equal(new guard.TurnGuard().silent({ ended: { kind: 'completed' }, wrote: false, acted: true }), 'work-only');
    assert.equal(new guard.TurnGuard().silent({ ended: { kind: 'completed' }, wrote: false, acted: false }), 'empty');
    assert.equal(guard.guardNote('rewrites')?.noteReason, 'rewrites');
    assert.equal(guard.guardNote('nonexistent'), null);

    // GoalGuard
    const gg = new guard.GoalGuard();
    assert.equal(gg.card({ id: '1', name: 'bash', state: 'denied', args: { c: 1 } }), null);
    for (let i = 0; i < guard.GUARD_LIMITS.goalSameFailure - 1; i++) {
      assert.equal(gg.card({ id: `e${i}`, name: 'bash', state: 'error', args: { c: 1 } }), null);
    }
    assert.equal(gg.card({ id: 'e-final', name: 'bash', state: 'error', args: { c: 1 } }), 'goal-failures');
  }

  // ---------------------------------------------------------------------------
  // 4. tool-fix.mjs
  // ---------------------------------------------------------------------------
  {
    const expectedExports = [
      'MAX_TOOL_FIXES', 'MARKERS_KEPT', 'MARKER_TTL_MS', 'FIXING_STATUS', 'END_NOTE',
      'endNote', 'correctionText', 'carries', 'MarkerStore',
    ].sort();
    assert.deepEqual(Object.keys(toolFix).sort(), expectedExports);

    assert.equal(
      toolFix.correctionText({ rejected: [{ name: 'exec' }, { name: 'gread', closest_declared: 'read' }, { name: 'exec' }], declared: ['pwsh', 'read', 'read'] }),
      'Tool error: no such tool: exec. Nothing was run. The tools you can call are: pwsh, read.\nTool error: no such tool: gread. Nothing was run. Did you mean read?',
    );
    assert.equal(
      toolFix.correctionText({ unread: { reason: 'cut_off', chars: 12 }, declared: ['read'] }),
      'Tool error: your tool call could not be read (it was cut off or not complete), so nothing was run. Write the whole call again, or answer in plain text.',
    );
    assert.equal(toolFix.endNote().noteReason, 'tool-calls');

    assert.equal(toolFix.carries(['  hello\r\nworld '], new Set(['hello\nworld'])), true);
    assert.equal(toolFix.carries(['prefix hello world suffix'], new Set(['hello world'])), true);
    assert.equal(toolFix.carries(['x'], new Set([''])), false);
    assert.equal(toolFix.carries(['x'], 'not-iterable-set'), false);

    let now = 1000;
    const store = new toolFix.MarkerStore({ now: () => now });
    store.add({ key: 'k', at: 1100, users: ['fix the build'], rejected: [{ name: 'exec' }] });
    assert.equal(store.take({ texts: new Set(['other']), since: 0 }), null);
    assert.equal(store.take({ texts: new Set(['fix the build']), since: 1200 }), null);
    assert.equal(store.take({ texts: new Set(['fix the build']), since: 1000 })?.marker?.rejected?.[0]?.name, 'exec');
    assert.equal(store.size, 0);

    store.add({ key: 'k', at: 1300, users: ['shared prompt'], unread: { reason: 'cut_off', chars: 4 } });
    const amb = store.take({ texts: new Set(['shared prompt']), since: 1000 }, [{ texts: new Set(['shared prompt']), since: 1000 }]);
    assert.ok(amb?.ambiguous && !amb?.marker);
    assert.equal(store.size, 0);

    for (let i = 0; i < toolFix.MARKERS_KEPT + 5; i++) {
      store.add({ key: 'k', at: 2000 + i, users: [`m${i}`], unread: { reason: 'cut_off', chars: 1 } });
    }
    assert.equal(store.size, toolFix.MARKERS_KEPT);
    assert.equal(store.take({ texts: new Set(['m0']), since: 0 }), null);
    now = 2000 + toolFix.MARKER_TTL_MS + 1000;
    assert.equal(store.take({ texts: new Set(['m65']), since: 0 }), null);
    assert.equal(store.size, 0);
  }

  console.log('ALL_HOST_AGENT_INVARIANTS_OK');
  __results.esm_runtime = { ok: true, error: null };
} catch (__err) {
  __results.esm_runtime = {
    ok: false,
    error: __err && __err.stack ? __err.stack : String(__err),
  };
}

process.stdout.write('\n__BATCH_JSON_START__\n' + JSON.stringify(__results) + '\n__BATCH_JSON_END__\n');
"""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._missing_modules = [
            name for name in OWNED_MODULES if not (AGENT_DIR / name).is_file()
        ]
        proc = subprocess.run(
            [
                "node",
                "--experimental-vm-modules",
                "--no-warnings",
                "--input-type=module",
                "-e",
                cls._BATCHED_NODE_SCRIPT,
                str(AGENT_DIR),
                json.dumps(list(OWNED_MODULES)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        cls._node_proc = proc
        cls._node_results = None
        if proc.returncode == 0:
            start_tag = "__BATCH_JSON_START__\n"
            end_tag = "\n__BATCH_JSON_END__"
            s_idx = proc.stdout.rfind(start_tag)
            e_idx = proc.stdout.rfind(end_tag)
            if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
                cls._node_results = json.loads(
                    proc.stdout[s_idx + len(start_tag) : e_idx]
                )

    def test_node_syntax_check_all_owned_modules(self) -> None:
        for name in OWNED_MODULES:
            path = AGENT_DIR / name
            self.assertTrue(path.is_file(), f"Missing module: {path}")
        self.assertEqual(
            self._node_proc.returncode,
            0,
            f"Batched node invocation failed:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIsNotNone(
            self._node_results,
            f"Missing batched JSON output:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        syntax_results = self._node_results["syntax"]
        for name in OWNED_MODULES:
            entry = syntax_results.get(name)
            self.assertIsNotNone(entry, f"Missing syntax result for {name}")
            self.assertTrue(
                entry["ok"],
                f"node syntax check failed for {name}:\n{entry.get('error')}",
            )
    def test_static_optimization_invariants(self) -> None:
        budget_src = (AGENT_DIR / "context-budget.mjs").read_text(encoding="utf-8")
        self.assertIn("const CONTEXT_OVERFLOW_RE =", budget_src)
        self.assertIn("new Int32Array(", budget_src)
        self.assertIn("new Float64Array(", budget_src)
        self.assertNotIn("function balancedBefore(", budget_src)
        self.assertNotIn("blocks.includes(", budget_src)

        opt_src = (AGENT_DIR / "context-optimizer.mjs").read_text(encoding="utf-8")
        self.assertIn("const MODEL_ID_RE =", opt_src)
        self.assertIn("const SIGNAL_WORDS_RE =", opt_src)
        self.assertIn("const WORD_RE =", opt_src)
        self.assertIn("const ALLOWED_ROLES = new Set(", opt_src)
        self.assertIn("entryBytesCache", opt_src)

        guard_src = (AGENT_DIR / "turn-guard.mjs").read_text(encoding="utf-8")
        self.assertIn("function scanRewriteMatches(", guard_src)
        self.assertNotIn("this.written.match(", guard_src)

        fix_src = (AGENT_DIR / "tool-fix.mjs").read_text(encoding="utf-8")
        self.assertIn("const WHITESPACE_RE =", fix_src)
        self.assertIn("const CRLF_RE =", fix_src)
        self.assertIn("function carriesNormalized(", fix_src)

    def test_esm_runtime_parity_and_behavior(self) -> None:
        self.assertEqual(
            self._node_proc.returncode,
            0,
            f"Node ESM behavioral test failed:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIsNotNone(
            self._node_results,
            f"Missing batched JSON output:\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        esm_res = self._node_results["esm_runtime"]
        self.assertTrue(
            esm_res["ok"],
            f"Node ESM behavioral assertions failed:\n{esm_res.get('error')}\nSTDOUT:\n{self._node_proc.stdout}\nSTDERR:\n{self._node_proc.stderr}",
        )
        self.assertIn("ALL_HOST_AGENT_INVARIANTS_OK", self._node_proc.stdout)

if __name__ == "__main__":
    unittest.main()
