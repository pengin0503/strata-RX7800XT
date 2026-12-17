#!/usr/bin/env python3
"""Invariants and Node ESM behavioral tests for Desktop Agent Bridge & Turn Event Streaming.

Covers:
  - app/host/server/agent/agent-bridge.mjs
  - app/host/server/agent/agent-bridge-turn-events.mjs
  - app/host/server/agent/agent-bridge-controls.mjs
  - app/host/server/agent/events.mjs
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGENT_DIR = ROOT / "app" / "host" / "server" / "agent"
OWNED_MODULES = (
    "agent-bridge.mjs",
    "agent-bridge-turn-events.mjs",
    "agent-bridge-controls.mjs",
    "events.mjs",
)


class AgentBridgeInvariantsTest(unittest.TestCase):
    _BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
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

  const events = await import(modUrl('events.mjs'));
  const controlsMod = await import(modUrl('agent-bridge-controls.mjs'));
  const turnEventsMod = await import(modUrl('agent-bridge-turn-events.mjs'));
  const bridgeMod = await import(modUrl('agent-bridge.mjs'));

  // ---------------------------------------------------------------------------
  // 1. events.mjs
  // ---------------------------------------------------------------------------
  {
    const expectedExports = [
      'LAUNCHED_TEXT', 'NOT_IN_MODE', 'NO_CARD', 'TurnProjector',
      'baselineItems', 'callSignature', 'friendlyFailure', 'isContextFailure',
      'outcomeText', 'parseArguments', 'plainToolError', 'presentTool',
      'resultText', 'toolScope', 'toolVerb', 'withPlain',
    ].sort();
    assert.deepEqual(Object.keys(events).sort(), expectedExports);

    assert.equal(events.toolScope('bash'), 'shell');
    assert.equal(events.toolScope('write'), 'write');
    assert.equal(events.toolScope('read'), 'read');
    assert.equal(events.toolScope('mcp__custom__ping'), 'connected');

    assert.equal(events.toolVerb('read', 'running'), 'Reading a file');
    assert.equal(events.toolVerb('read', 'done'), 'Read a file');
    assert.equal(events.toolVerb('read', 'error'), "Couldn't read the file");
    assert.equal(events.toolVerb('mcp__browser__browser_click', 'done'), 'Clicked on the page');
    assert.equal(events.toolVerb('mcp__strata-visual-browser__click', 'running'), 'Clicking on the page');
    assert.equal(events.toolVerb('mcp__strata-memory__memory_recall', 'done'), 'Recalled memory');
    assert.equal(events.toolVerb('mcp__strata-instructions__my_guide', 'running'), 'Reading your instructions');
    assert.equal(events.toolVerb('mcp__strata-commands__run_build', 'error'), 'Your tool failed');
    assert.equal(events.toolVerb('unknown_tool', 'done'), 'Used a tool');

    const cardRead = events.presentTool({ callId: 'c1', name: 'read', args: { file_path: 'a.txt' } });
    assert.equal(cardRead.verb, 'Reading a file');
    assert.equal(cardRead.target, 'a.txt');
    assert.equal(cardRead.scope, 'read');

    const cardEval = events.presentTool({ callId: 'c2', name: 'mcp__browser__browser_evaluate', args: { code: '1+1' } });
    assert.equal(cardEval.preview, '');
    assert.equal(cardEval.target, '');

    const cardUnknown = events.presentTool({ callId: 'c3', name: 'mcp__foo__bar', args: { query: 'hi' } });
    assert.equal(cardUnknown.target, 'mcp__foo__bar');
    assert.equal(cardUnknown.preview, 'hi');

    // callSignature key-order invariance & circular guard
    assert.equal(
      events.callSignature({ id: '1', name: 'read', args: { b: 2, a: [1, { y: 2, x: 1 }] } }),
      events.callSignature({ id: '2', name: 'read', args: { a: [1, { x: 1, y: 2 }], b: 2 } }),
    );
    const circ = {};
    circ.self = circ;
    assert.equal(events.callSignature({ id: 'c9', name: 'bash', args: circ }), 'bash\u0000?c9');
    assert.equal(events.callSignature(null), '\u0000');

    // plainToolError & withPlain
    assert.match(events.plainToolError('ENOTFOUND example.com'), /web page could not be opened/);
    assert.match(events.plainToolError('missing required property foo'), /wrong way/);
    assert.match(events.plainToolError('unknown or no longer available'), /skill is not available/);
    assert.match(events.plainToolError('file has not been read'), /read again first/);
    assert.match(events.plainToolError('EACCES permission denied'), /did not allow/);
    assert.match(events.plainToolError('command timed out'), /took too long/);
    assert.match(events.plainToolError('model does not declare image input'), /Picture reading is off/);
    assert.match(events.plainToolError('cannot read extension'), /could not be read/);
    assert.equal(events.plainToolError('ordinary failure'), null);
    assert.match(events.withPlain('Error: command timed out'), /^This took too long and was stopped\.\n\nDetails: command timed out$/);
    assert.equal(events.withPlain('plain msg'), 'plain msg');

    // outcomeText
    assert.equal(events.outcomeText('bash', '  ', { command: 'xdg-open foo.html' }), events.LAUNCHED_TEXT);
    assert.equal(events.outcomeText('bash', '(no output)', { command: 'ls' }), 'The command finished without any error. It printed nothing, so there is nothing more to show.');
    assert.equal(
      events.outcomeText('pwsh', 'hello\n[stderr]\nCannot create type. Only core types are supported in this language mode.\nCannotCreateTypeConstrainedLanguage\n', { command: 'echo hello' }),
      'hello',
    );
    assert.equal(events.outcomeText('read', '(no output)', {}), '(no output)');

    // resultText
    assert.equal(events.resultText({ content: [] }), '(no output)');
    assert.equal(events.resultText({ content: [{ type: 'text', text: '  ok  ' }] }), 'ok');
    assert.equal(events.resultText({ content: [{ type: 'image' }] }), '[image]');
    assert.equal(events.resultText({ content: [{ type: 'text', text: 'a' }, { type: 'image' }, { type: 'text', text: 'b' }] }), 'a\n[image]\nb');

    // TurnProjector streaming, tool lifecycle, supersede, and finish
    const statuses = [];
    const proj = new events.TurnProjector({ startedAt: 1000, policy: 'ask', window: 10000, catchUp: true });
    proj.onStatus = u => statuses.push(u);

    let out = proj.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a1', chunk: { type: 'reasoning-delta', text: 'think1' } } });
    assert.deepEqual(out.filter(f => f.type === 'reasoning'), [{ type: 'reasoning', text: 'think1' }]);
    out = proj.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a2', chunk: { type: 'reasoning-delta', text: 'think2' } } });
    assert.deepEqual(out.filter(f => f.type === 'reasoning'), [{ type: 'reasoning', text: '\n\nthink2' }]);

    out = proj.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a2', chunk: { type: 'text-delta', text: 'Hello ' } } });
    assert.deepEqual(out.filter(f => f.type === 'delta'), [{ type: 'delta', text: 'Hello ' }]);
    out = proj.consume({ type: 'event', event: { type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'Hello world' }] } } } });
    assert.deepEqual(out, [{ type: 'delta', text: 'world' }]);

    out = proj.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a2', chunk: { type: 'usage', usage: { inputTokens: 100, cacheReadTokens: 200, cacheWriteTokens: 50, outputTokens: 40 } } } });
    assert.equal(proj.tokensIn, 350);
    assert.equal(proj.tokensOut, 40);
    assert.equal(proj.contextTokens, 390);
    assert.equal(out[0].type, 'context');

    // Failed call followed by identical succeeding call with reordered keys -> supersedes failed call
    proj.consume({ type: 'event', event: { type: 'tool/call', time: 1100, data: { callId: 't1', name: 'read', arguments: '{"b":2,"a":1}' } } });
    proj.consume({ type: 'event', event: { type: 'tool/result', time: 1200, data: { message: { toolCallId: 't1', isError: true, content: [{ type: 'text', text: 'EACCES' }] } } } });
    assert.equal(proj.errorTools.has('t1'), true);
    assert.equal(proj.tools.get('t1').card.state, 'error');

    proj.consume({ type: 'event', event: { type: 'tool/call', time: 1300, data: { callId: 't2', name: 'read', arguments: '{"a":1,"b":2}' } } });
    const resFrames = proj.consume({ type: 'event', event: { type: 'tool/result', time: 1400, data: { message: { toolCallId: 't2', isError: false, content: [{ type: 'text', text: 'file contents' }] } } } });
    assert.equal(resFrames.length, 2);
    assert.equal(resFrames[0].tool.id, 't2');
    assert.equal(resFrames[0].tool.state, 'done');
    assert.equal(resFrames[1].tool.id, 't1');
    assert.equal(resFrames[1].tool.superseded, true);
    assert.equal(proj.errorTools.size, 0);

    proj.consume({ type: 'event', event: { type: 'turn/end', data: { reason: { kind: 'completed' } } } });
    const doneFrames = proj.finish({ model: 'test-model', contextMax: 10000 });
    assert.equal(doneFrames.at(-1).type, 'done');
    assert.equal(doneFrames.at(-1).finishReason, 'stop');
    assert.equal(doneFrames.at(-1).tokensIn, 350);
    assert.equal(doneFrames.at(-1).tokensOut, 40);

    // baselineItems & failure helpers
    const base = events.baselineItems({ activeAttempt: { attemptId: 'b1', stream: [{ type: 'text-chunks', index: 0, texts: ['a', 'b'] }] } });
    assert.equal(base.length, 2);
    assert.equal(events.isContextFailure({ message: 'exceeds the context limit' }), true);
    assert.match(events.friendlyFailure({ message: 'ECONNREFUSED 127.0.0.1' }), /not reachable/);
    assert.match(events.friendlyFailure({ message: '401 invalid api key' }), /rejected the credentials/);
  }

  // ---------------------------------------------------------------------------
  // 2. agent-bridge-controls.mjs
  // ---------------------------------------------------------------------------
  {
    assert.deepEqual(Object.keys(controlsMod).sort(), ['createBridgeControls']);

    const pending = new Map();
    const questions = new Map();
    const queues = new Map();
    const chats = new Map();
    const answered = [];
    const rpcCalls = [];
    const fakeRt = {
      clientId: 'cli-1',
      hp: { running: true },
      gw: {
        answerEvent: async args => { answered.push(args); },
        rpc: async (method, params) => {
          rpcCalls.push({ method, params });
          if (method === 'commands/execute' && params.line === '/compact') {
            return { result: { kind: 'success', text: 'Compacted conversation.' } };
          }
          if (method === 'commands/execute' && params.line === '/strata-context') {
            return { result: { kind: 'success', text: JSON.stringify({ tokens: 4000, window: 16000 }) } };
          }
          return { messageId: 'm1' };
        },
      },
    };
    const sessionMap = { chat1: { sessionId: 'sess-1', cwd: '/tmp' } };
    const turn = {
      mode: 'manual',
      goalRun: true,
      stopping: false,
      finished: false,
      projector: { policy: 'ask' },
      children: new Map([['helper-1', { id: 'helper-1', done: false }]]),
      announceQueue: () => {},
    };
    chats.set('chat1', { id: 'chat1', turn, last: null });

    const controls = controlsMod.createBridgeControls({
      allowWork: () => {},
      getRt: () => fakeRt,
      getStarting: () => null,
      sessionMap,
      chats,
      chat: id => chats.get(id),
      plans: new Map(),
      queues,
      queueView: id => (queues.get(id) ?? []).map(({ id: mid, text, at, deliverAt }) => ({ id: mid, text, at, deliverAt })),
      pending,
      questions,
      onQueue: () => {},
      scheduleIdleReap: () => {},
      notifyIdle: () => {},
      interruptChild: async () => {},
      applyMode: async () => {},
      ensureRuntime: async () => ({ rt: fakeRt }),
      armWake: () => {},
      localInstances: () => [],
      log: () => {},
      sayKey: () => ({}),
      stop: async () => ({ stopped: true }),
      close: async () => {},
      root: '/tmp',
      checkpointDir: '/tmp',
      pauseMarker: '/tmp/pause',
      helperStopMs: 1000,
      startTimeoutMs: 1000,
      controlRpcMs: 1000,
      getUpdatePaused: () => false,
      setUpdatePaused: () => {},
      getPreparation: () => undefined,
      setPreparation: () => {},
    });

    // messageHelper validation
    await assert.rejects(() => controls.messageHelper({ chatId: 'chat1', helperId: 'helper-1', text: '   ' }), /helper-empty|Type a few words/);
    await assert.rejects(() => controls.messageHelper({ chatId: 'chat1', helperId: 'bad id!', text: 'hi' }), /helper-unknown|not known/);

    // queueMessage & cancelQueued
    const q1 = controls.queueMessage({ chatId: 'chat1', text: 'next step' });
    assert.equal(q1.queue.length, 1);
    const q2 = controls.cancelQueued({ chatId: 'chat1', id: q1.message.id });
    assert.equal(q2.queue.length, 0);

    // approve helper callId (split-free indexOf(':'))
    pending.set('helper-1:call-9', { sessionId: 'helper-1', eventId: 'ev-9', callId: 'call-9' });
    const appRes = await controls.approve({ chatId: 'chat1', callId: 'helper-1:call-9', decision: 'approve' });
    assert.deepEqual(appRes, { ok: true });
    assert.equal(answered.at(-1).eventId, 'ev-9');
    assert.equal(answered.at(-1).outcome, 'allowed-once');

    // setMode settles remaining pending approvals
    pending.set('sess-1:call-10', { sessionId: 'sess-1', eventId: 'ev-10', callId: 'call-10' });
    const modeRes = await controls.setMode('chat1', 'bypass');
    assert.equal(modeRes.applied, true);
    assert.equal(modeRes.settled, 1);
    assert.equal(pending.size, 0);

    // compactChat & summarizedNote
    const cmp = await controls.compactChat(fakeRt, 'sess-1');
    assert.equal(cmp.ok, true);
    assert.equal(cmp.before.tokens, 4000);
    const note = controls.summarizedNote({ tokens: 8000, window: 16000 }, { tokens: 2000, window: 16000 }, 0);
    assert.deepEqual(note.values, [50, 13]);
  }

  // ---------------------------------------------------------------------------
  // 3. agent-bridge-turn-events.mjs
  // ---------------------------------------------------------------------------
  {
    assert.deepEqual(Object.keys(turnEventsMod).sort(), ['createTurnOrchestrator']);

    const emitted = [];
    let finalAns = false;
    const projector = new events.TurnProjector({ startedAt: Date.now(), policy: 'ask', window: 16000 });
    const turn = {
      live: false,
      lastSeq: -1,
      finished: false,
      stopping: false,
      parentOpen: true,
      advancing: false,
      goalRun: false,
      children: new Map(),
      subagentCalls: new Map(),
      pendingSteers: new Map(),
      steerAdmissions: new Set(),
      settleTimer: null,
    };
    const orch = turnEventsMod.createTurnOrchestrator({
      chatId: 'c1',
      sessionId: 's1',
      workspacePath: '/tmp',
      runtime: { gw: { openStream: () => ({ close() {} }), rpc: async () => ({}) } },
      turn,
      projector,
      reporter: { set: () => {}, clear: () => {} },
      progress: { observe: () => null, observeStream: () => null },
      written: { all: '', step: '' },
      fix: { texts: new Set(), since: 0, count: 0, waiting: false, ended: null },
      emit: f => emitted.push(f),
      finishTurn: async () => {},
      trip: () => {},
      showFollowUp: () => {},
      knownChildren: new Map(),
      chats: new Map(),
      plans: new Map(),
      queues: new Map(),
      queueView: () => [],
      pending: new Map(),
      questions: new Map(),
      toolMarkers: { take: () => null },
      boundedRpc: async () => ({}),
      interruptChild: async () => {},
      goalObject: () => null,
      onGoal: () => {},
      onPlan: () => {},
      onQueue: () => {},
      planTask: null,
      planBrief: false,
      researchTopic: null,
      helperStopMs: 1000,
      log: () => {},
      getUpdatePaused: () => false,
      getHideDeltas: () => false,
      setHideDeltas: () => {},
      getFinalAnswer: () => finalAns,
      setFinalAnswer: v => { finalAns = v; },
      getRecoveryPrompts: () => 0,
      incRecoveryPrompts: () => {},
      requestId: 'req-1',
    });

    // Activate turn via user/message
    orch.handle({ type: 'event', event: { seq: 1, type: 'user/message', data: { source: { rpcId: 'req-1' } } } });
    assert.equal(turn.live, true);
    // Duplicate seq is ignored
    orch.handle({ type: 'event', event: { seq: 1, type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'dup' }] } } } });
    assert.equal(finalAns, false);

    // Streaming chunk + final assistant/message
    orch.handle({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'a1', chunk: { type: 'text-delta', text: 'Hi' } } });
    orch.handle({ type: 'event', event: { seq: 2, type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'Hi!' }] } } } });
    assert.equal(finalAns, true);
    assert.equal(emitted.filter(f => f.type === 'delta').map(f => f.text).join(''), 'Hi!');

    // Non-subagent tool/result fast path
    orch.handle({ type: 'event', event: { seq: 3, type: 'tool/result', data: { message: { toolCallId: 'non-sub', content: [{ type: 'text', text: 'big output' }] } } } });

    // Subagent notice detection via agent/inbox/spliced
    const fakeChild = { id: 'child-uuid-1', done: true, noticed: false, endedAt: Date.now(), cp: { agent: () => ({ id: 'child-uuid-1' }) } };
    turn.children.set('child-uuid-1', fakeChild);
    orch.handle({ type: 'event', event: { seq: 4, type: 'agent/inbox/spliced', data: { text: 'Background subagent child-uuid-1 finished' } } });
    assert.equal(fakeChild.noticed, true);
  }

  // ---------------------------------------------------------------------------
  // 4. agent-bridge.mjs
  // ---------------------------------------------------------------------------
  {
    const expectedExports = [
      'AgentUnavailable', 'MAX_RECOVERY_PROMPTS', 'WOKEN_KEPT', 'agentProvider',
      'agentUnreachable', 'createAgentBridge', 'createSessionWhenReady',
      'goalEnding', 'imageParts', 'plainAgentFailure', 'plainBlocker',
      'plainGoalError', 'plainTurnFailure', 'withEarlierConversation',
    ].sort();
    assert.deepEqual(Object.keys(bridgeMod).sort(), expectedExports);

    const tmpDir = mkdtempSync(join(tmpdir(), 'strata-bridge-test-'));
    const keepAlive = setInterval(() => {}, 1000);
    try {
      let streamCbs = null;
      let perm = 'default';
      const bridge = bridgeMod.createAgentBridge({
        dataDir: tmpDir,
        localInstances: () => [{ id: 'inst-1', name: 'TestLocal', modelId: 'qwen-test', baseUrl: 'http://127.0.0.1:18080/v1', key: 'k', contextWindow: 16384, vision: false, shaped: false }],
        connections: () => [],
        defaultLocalId: () => 'inst-1',
        startRuntimeImpl: async profile => ({
          profile,
          generation: 1,
          clientId: 'client-1',
          hp: { running: true, stop: async () => {} },
          gw: {
            close: () => {},
            rpc: async (method, params) => {
              if (method === 'session/create') return { sessionId: 'sess-live-1' };
              if (method === 'commands/execute' && String(params?.line ?? '').startsWith('/permission ')) {
                perm = String(params.line).slice('/permission '.length).trim();
                return { result: { kind: 'success', text: 'ok' } };
              }
              if (method === 'session/projections') return { values: { permissions: { currentValue: perm } } };
              if (method === 'session/selectModel') return {};
              if (method === 'goals/get') return null;
              if (method === 'session/prompt') {
                queueMicrotask(() => {
                  streamCbs.onItem({ type: 'event', event: { seq: 1, type: 'user/message', data: { source: { rpcId: params.request.requestId } } } });
                  streamCbs.onItem({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: 'att-1', chunk: { type: 'text-delta', text: 'Done!' } } });
                  streamCbs.onItem({ type: 'event', event: { seq: 2, type: 'assistant/message', data: { message: { content: [{ type: 'text', text: 'Done!' }] } } } });
                  streamCbs.onItem({ type: 'event', event: { seq: 3, type: 'turn/end', data: { reason: { kind: 'completed' } } } });
                });
                return {};
              }
              return {};
            },
            openStream: (_name, _params, cbs) => {
              streamCbs = cbs;
              queueMicrotask(() => cbs.onItem({ type: 'snapshot', cursor: 0, records: [] }));
              return { close: () => {} };
            },
          },
        }),
      });

      const frames = [];
      const res = await bridge.runTurn({
        chatId: 'chat-e2e',
        message: 'Say hi',
        workspacePath: tmpDir,
        mode: 'bypass',
        onFrame: f => frames.push(f),
      });
      assert.equal(res.error, false);
      assert.equal(res.sessionId, 'sess-live-1');
      assert.equal(frames.filter(f => f.type === 'delta').map(f => f.text).join(''), 'Done!');
      assert.equal(frames.at(-1).type, 'done');
      assert.equal(frames.at(-1).finishReason, 'stop');
      assert.deepEqual(bridge.runningTurns(), []);
      assert.deepEqual(bridge.pendingFor('chat-e2e'), []);
      await bridge.close();
    } finally {
      clearInterval(keepAlive);
      rmSync(tmpDir, { recursive: true, force: true });
    }
  }

  console.log('ALL_AGENT_BRIDGE_PARITY_ASSERTIONS_PASSED');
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
        events_src = (AGENT_DIR / "events.mjs").read_text(encoding="utf-8")
        self.assertIn("const VERB_ENTRY_CACHE = new Map();", events_src)
        self.assertIn("const BROWSER_CODE_TOOLS = new Set(", events_src)
        self.assertIn("const ERR_NETWORK_RE =", events_src)
        self.assertIn("const PWSH_CLM_STDERR_RE =", events_src)
        self.assertIn("const ANSWERING_STATUS = Object.freeze(", events_src)
        self.assertIn("const MODEL_WORKING_STATUS = Object.freeze(", events_src)
        self.assertIn("this.errorTools = new Set();", events_src)
        self.assertIn("const rawResult = resultText(d.message);", events_src)
        self.assertNotIn("this.running = this.running.filter(", events_src)
        self.assertNotIn("[...this.emittedText.values()].pop()", events_src)

        controls_src = (AGENT_DIR / "agent-bridge-controls.mjs").read_text(encoding="utf-8")
        self.assertIn("const LIVE_HELPER_EVENTS = new Set(", controls_src)
        self.assertIn("const HELPER_ID_RE =", controls_src)
        self.assertIn("const HELPER_GONE_RE =", controls_src)
        self.assertIn("const COMPACT_NOT_FOUND_RE =", controls_src)
        self.assertIn("const COMPACTED_PREFIX_RE =", controls_src)
        self.assertIn("const COMPACT_BUSY_RE =", controls_src)
        self.assertIn("const COMPACT_NOOP_RE =", controls_src)
        self.assertNotIn("callStr.split(':')", controls_src)

        turn_events_src = (AGENT_DIR / "agent-bridge-turn-events.mjs").read_text(encoding="utf-8")
        self.assertIn("const SUBAGENT_TOOL_NAMES = new Set(", turn_events_src)
        self.assertIn("const STARTED_SUBAGENT_RE =", turn_events_src)
        self.assertIn("const WHITESPACE_RUN_RE =", turn_events_src)
        self.assertIn("const BLANK_LINE_SPLIT_RE =", turn_events_src)
        self.assertIn("function hasActiveChild()", turn_events_src)
        self.assertNotIn("[...turn.children.values()].some(", turn_events_src)
        self.assertNotIn("[...turn.children.values()].filter(", turn_events_src)

        bridge_src = (AGENT_DIR / "agent-bridge.mjs").read_text(encoding="utf-8")
        self.assertIn("const TOOL_RESET_FIX_STATES = new Set(", bridge_src)
        self.assertIn("const TOOL_DONE_OR_ERROR_STATES = new Set(", bridge_src)
        self.assertIn("const READ_ONLY_TOOL_NAMES = new Set(", bridge_src)
        self.assertIn("const HY4_FLASH_RE =", bridge_src)
        self.assertIn("const INKLING_MINI_RE =", bridge_src)
        self.assertIn("const HY4_PROMOTE_LEVELS = new Set(", bridge_src)
        self.assertIn("const COMPACT_AFTER_REASONS = new Set(", bridge_src)
        self.assertIn("function hasActiveChild(turn)", bridge_src)
        self.assertNotIn("[...turn.children.values()].every(", bridge_src)
        self.assertNotIn("[...pending.values()].filter(", bridge_src)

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
        self.assertIn("ALL_AGENT_BRIDGE_PARITY_ASSERTIONS_PASSED", self._node_proc.stdout)

if __name__ == "__main__":
    unittest.main()
