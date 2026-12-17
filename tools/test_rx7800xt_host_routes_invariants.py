#!/usr/bin/env python3
"""Invariants and Node ESM behavioral tests for R55 Stream 1:
Desktop Host HTTP Routing & Server Core.

Covers:
  - app/host/server/index.mjs
  - app/host/server/index-routes-core.mjs
  - app/host/server/index-routes-agent.mjs
  - app/host/server/index-routes-workspace.mjs
"""

from __future__ import annotations

import os
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(os.environ.get("STRATA_WORK_ROOT", str(Path(__file__).resolve().parent.parent)))
SERVER_DIR = ROOT / "app" / "host" / "server"
OWNED_MODULES = (
    "index.mjs",
    "index-routes-core.mjs",
    "index-routes-agent.mjs",
    "index-routes-workspace.mjs",
)


class HostRoutesInvariantsTest(unittest.TestCase):
    _BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { Readable } from 'node:stream';
import { pathToFileURL } from 'node:url';
import path from 'node:path';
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
  const serverDir = process.env.STRATA_TEST_SERVER_DIR;
  const modUrl = (name) => pathToFileURL(path.join(serverDir, name)).href;

  const { createCoreApiRoutes } = await import(modUrl('index-routes-core.mjs'));
  const { createAgentAndOpenAiRoutes } = await import(modUrl('index-routes-agent.mjs'));
  const { createWorkspaceApiRoutes } = await import(modUrl('index-routes-workspace.mjs'));

  function makeReq({ method = 'GET', url = '/', headers = {}, body = null, remoteAddress = '127.0.0.1' } = {}) {
    const chunks = body === null ? [] : [Buffer.from(typeof body === 'string' ? body : JSON.stringify(body), 'utf8')];
    const req = Readable.from(chunks);
    req.method = method;
    req.url = url;
    req.headers = { ...headers };
    req.socket = { remoteAddress };
    return req;
  }

  class MockRes extends EventEmitter {
    constructor() {
      super();
      this.statusCode = 200;
      this.headers = {};
      this.headersSent = false;
      this.writableEnded = false;
      this.destroyed = false;
      this.closed = false;
      this.chunks = [];
    }
    setHeader(k, v) { this.headers[k.toLowerCase()] = v; }
    writeHead(status, headers = {}) {
      this.statusCode = status;
      for (const [k, v] of Object.entries(headers)) this.headers[k.toLowerCase()] = v;
      this.headersSent = true;
      return this;
    }
    write(chunk) {
      this.chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(String(chunk), 'utf8'));
      return true;
    }
    end(chunk) {
      if (chunk !== undefined) this.write(chunk);
      this.writableEnded = true;
      this.emit('finish');
      this.emit('close');
      return this;
    }
    text() { return Buffer.concat(this.chunks).toString('utf8'); }
    json() { return JSON.parse(this.text()); }
  }

  const makeUrl = (raw) => new URL(raw, 'http://127.0.0.1:8791');

  // =========================================================================
  // 1. Core API routes (index-routes-core.mjs)
  // =========================================================================
  {
    const chatBody = JSON.stringify({ id: 'c1', title: '日本語テスト 🚀' });
    const state = {
      storageChanging: false,
      modelOperations: 0,
      bundledEngineSettled: true,
      latestVisualChatId: null,
      workspaces: [{ id: 'root', name: 'Workspace', path: '/tmp/ws-root' }],
    };
    let cancelledOp = null;
    const handleCore = createCoreApiRoutes({
      HERE: '/tmp', ROOT: '/tmp', DIST: '/tmp/dist', PORT: 8791, HOST: '127.0.0.1', WORKSPACE: '/tmp/ws-root',
      hub: { size: 2, send() {}, add() {} },
      store: { DATA_DIR: '/tmp', HOME: '/tmp', MODELS_DIR: '/tmp/m', get: () => ({}), update() {} },
      chatStore: {
        list: () => [{ id: 'c1' }],
        read: async (id) => (id === 'c1' ? chatBody : null),
        save: async () => ({ rev: 2 }),
        remove: async () => ({ deleted: true }),
        rev: () => 1,
      },
      trackChatSave: (fn) => fn(),
      helperRecords: { forget() {} },
      modelProviders: { list: () => ({ connections: [] }), save: () => ({}), remove: () => ({}) },
      withPictureAnswers: (x) => x,
      imageModels: { library: () => ({}), busy: () => false },
      control: null,
      appUi: { state: () => ({ mode: 'browser' }), quit: () => ({ ok: true, status: 200 }) },
      appVersion: () => 'dev',
      appUpdater: null,
      shellNotifier: null,
      shellState: () => ({}),
      native: {
        state: () => ({
          instances: [],
          jobs: [
            { id: 'j1', kind: 'update-engine', state: 'done' },
            { id: 'j2', kind: 'download-model', state: 'done' },
            { id: 'j3', kind: 'install-engine-file', state: 'running' },
            { id: 'j4', kind: 'other', state: 'done' },
          ],
        }),
        cancel: async (id) => { cancelledOp = id; return { cancelled: id }; },
        hasLive: () => false,
      },
      agent: { forget() {} },
      agentTools: { profileView: () => ({ blockedFolders: [] }) },
      visualBrowser: { available: () => ({ found: false }), getState: () => null },
      visualBrowserToken: 'tok-vb',
      activeVisualTurns: new Map(),
      cognitiveMemoryToken: 'tok-mem',
      cognitiveMemoryStore: { list: () => [], recall: () => [], forget: ({ id }) => ({ id }) },
      workspaceIndexManager: { searchWorkspace: () => ({ hits: [] }) },
      executeCognitiveMemoryTool: () => ({ ok: true }),
      hardware: { detect: async () => ({ gpus: [] }), cachedHardware: () => ({ gpus: [] }) },
      models: { REAL: false, library: () => ({ loaded: null }), directoryBusy: () => false },
      engine: { config: async () => ({ engine: { version: '1.0' } }) },
      monitor: { watch() {}, watchDrives() {}, snapshot: () => ({ cpu: 12 }) },
      serving: { state: () => ({ requests: [] }), cancel: (id) => ({ cancelled: id }) },
      supervisor: { status: () => ({ running: false }), logs: () => [] },
      runtimeModels: { state: () => ({ instances: [] }), libraryState: (x) => x },
      runtimeState: () => ({ instances: [] }),
      setupState: () => ({ complete: true }),
      currentBackend: () => 'rocm',
      detectBackend: async () => ({ kind: 'rocm' }),
      localShare: {},
      cloudflare: {},
      connector: {},
      chatFolders: {},
      nativeDrops: { take: () => null },
      shutdown: () => {},
      state,
    });

    // Chats: 403 without x-strata-client
    {
      const res = new MockRes();
      await handleCore(makeReq({ method: 'GET', url: '/api/chats/c1' }), res, '/api/chats/c1', 'GET', makeUrl('/api/chats/c1'));
      assert.equal(res.statusCode, 403);
    }
    // Chats: single UTF-8 encode returns exact byte length for multi-byte UTF-8
    {
      const res = new MockRes();
      await handleCore(
        makeReq({ method: 'GET', url: '/api/chats/c1', headers: { 'x-strata-client': 'app' } }),
        res, '/api/chats/c1', 'GET', makeUrl('/api/chats/c1'),
      );
      assert.equal(res.statusCode, 200);
      assert.equal(res.headers['content-length'], Buffer.byteLength(chatBody, 'utf8'));
      assert.equal(res.text(), chatBody);
    }
    // storageChanging guard blocks non-GET mutations (409) but allows GET /api/health and /api/chats
    {
      state.storageChanging = true;
      const resPost = new MockRes();
      await handleCore(makeReq({ method: 'POST', url: '/api/memory', body: {} }), resPost, '/api/memory', 'POST', makeUrl('/api/memory'));
      assert.equal(resPost.statusCode, 409);

      const resHealth = new MockRes();
      await handleCore(makeReq({ method: 'GET', url: '/api/health' }), resHealth, '/api/health', 'GET', makeUrl('/api/health'));
      assert.equal(resHealth.statusCode, 200);
      assert.equal(resHealth.json().ok, true);
      state.storageChanging = false;
    }
    // Reverse scan on /api/engine/job returns newest matching job (j3)
    {
      const res = new MockRes();
      await handleCore(makeReq({ method: 'GET', url: '/api/engine/job' }), res, '/api/engine/job', 'GET', makeUrl('/api/engine/job'));
      assert.equal(res.statusCode, 200);
      assert.equal(res.json().job.id, 'j3');
    }
    // Native route dispatch + 404 unknown native action
    {
      const resCancel = new MockRes();
      await handleCore(makeReq({ method: 'POST', url: '/api/native/operations/op-42/cancel' }), resCancel, '/api/native/operations/op-42/cancel', 'POST', makeUrl('/api/native/operations/op-42/cancel'));
      assert.equal(resCancel.statusCode, 200);
      assert.equal(cancelledOp, 'op-42');

      const resUnknown = new MockRes();
      await handleCore(makeReq({ method: 'GET', url: '/api/native/does-not-exist' }), resUnknown, '/api/native/does-not-exist', 'GET', makeUrl('/api/native/does-not-exist'));
      assert.equal(resUnknown.statusCode, 404);
    }
    // /api/memory rejects path outside known workspaces
    {
      const res = new MockRes();
      await handleCore(makeReq({ method: 'GET', url: '/api/memory?workspacePath=/etc' }), res, '/api/memory', 'GET', makeUrl('/api/memory?workspacePath=/etc'));
      assert.equal(res.statusCode, 403);
    }
    // Unmatched route returns false
    {
      const res = new MockRes();
      const handled = await handleCore(makeReq({ method: 'GET', url: '/api/unmatched-core' }), res, '/api/unmatched-core', 'GET', makeUrl('/api/unmatched-core'));
      assert.equal(handled, false);
    }
  }

  // =========================================================================
  // 2. Agent & OpenAI/Anthropic routes (index-routes-agent.mjs)
  // =========================================================================
  {
    let savedChatCalls = 0;
    let lastTurnMessage = null;
    const { handleAgentApi, openai } = createAgentAndOpenAiRoutes({
      WORKSPACE: '/tmp/ws-root',
      store: { get: () => ({ agentChat: {}, serving: {} }), update() {} },
      hub: { send() {} },
      native: { state: () => ({ instances: [], jobs: [] }), hasLive: () => false },
      agent: {
        status: () => ({ state: 'ready' }),
        setMode: async (sid, mode) => ({ sessionId: sid, mode }),
        approve: async (arg) => ({ ok: true, ...arg }),
        isRunning: () => false,
        helperState: () => null,
        runningTurns: () => [],
        wokenTurns: () => [],
      },
      agentTools: { view: () => ({}), update: (x) => x, addCustom: (x) => x, editCustom: (id, x) => ({ id, ...x }), removeCustom: (id) => ({ id }) },
      modelProviders: {},
      models: { REAL: false },
      serving: { authorized: () => true, v1OriginRefused: () => false },
      runtimeState: () => ({
        mode: 'single',
        instances: [{ id: 'inst-1', apiModelId: 'qwen-test', family: 'qwen', loadedAt: '2026-12-17T00:00:00Z', gpuIds: ['0'] }],
      }),
      compactionView: () => ({ effective: { thresholdRatio: 0.7 } }),
      optimizerSettings: () => ({ enabled: false }),
      helperRecords: {
        read: () => ({ h1: { archived: true }, h2: { archived: false } }),
        archive: (_sid, ids, arch) => ({ ids, archived: arch }),
      },
      chatFolders: {},
      savedChat: async () => { savedChatCalls++; return { agents: [] }; },
      chatHelperRow: () => null,
      runTurn: async ({ message, onFrame }) => {
        lastTurnMessage = message;
        onFrame({ type: 'delta', text: 'Hello ' });
        onFrame({ type: 'delta', text: '"world"\n!' });
        onFrame({ type: 'done', tokensIn: 12, tokensOut: 4 });
        return {};
      },
      clientName: () => 'test-client',
      trialByChat: new Map(),
      stopTrial: async () => true,
      state: {},
      shellNotifier: null,
    });

    // Context optimizer loopback check + 405 on wrong method
    {
      const resRemote = new MockRes();
      await handleAgentApi(
        makeReq({ method: 'GET', url: '/api/agent/context-optimizer', remoteAddress: '192.168.1.50' }),
        resRemote, '/api/agent/context-optimizer', 'GET', makeUrl('/api/agent/context-optimizer'),
      );
      assert.equal(resRemote.statusCode, 403);

      const resLocal = new MockRes();
      await handleAgentApi(
        makeReq({ method: 'GET', url: '/api/agent/context-optimizer', remoteAddress: '127.0.0.1' }),
        resLocal, '/api/agent/context-optimizer', 'GET', makeUrl('/api/agent/context-optimizer'),
      );
      assert.equal(resLocal.statusCode, 200);

      const resMethod = new MockRes();
      await handleAgentApi(
        makeReq({ method: 'DELETE', url: '/api/agent/context-optimizer', remoteAddress: '::1' }),
        resMethod, '/api/agent/context-optimizer', 'DELETE', makeUrl('/api/agent/context-optimizer'),
      );
      assert.equal(resMethod.statusCode, 405);
    }

    // /api/chat/mode and /api/chat/approval Set validation
    {
      const resBad = new MockRes();
      await handleAgentApi(
        makeReq({ method: 'POST', url: '/api/chat/mode', body: { sessionId: 's1', mode: 'invalid' } }),
        resBad, '/api/chat/mode', 'POST', makeUrl('/api/chat/mode'),
      );
      assert.equal(resBad.statusCode, 400);

      const resGood = new MockRes();
      await handleAgentApi(
        makeReq({ method: 'POST', url: '/api/chat/mode', body: { sessionId: 's1', mode: 'plan' } }),
        resGood, '/api/chat/mode', 'POST', makeUrl('/api/chat/mode'),
      );
      assert.equal(resGood.statusCode, 200);
      assert.equal(resGood.json().mode, 'plan');
    }

    // /api/chat/helpers restore skips savedChat and deduplicates helperIds
    {
      savedChatCalls = 0;
      const res = new MockRes();
      await handleAgentApi(
        makeReq({ method: 'POST', url: '/api/chat/helpers', body: { sessionId: 'chat_1234', action: 'restore', helperIds: ['h1', 'h1', 'h2'] } }),
        res, '/api/chat/helpers', 'POST', makeUrl('/api/chat/helpers'),
      );
      assert.equal(res.statusCode, 200);
      assert.equal(savedChatCalls, 0);
      assert.deepEqual(res.json(), { ids: ['h1'], archived: false });
    }

    // OpenAI /v1/chat/completions non-streaming: reverse user-message scan + chunk join
    {
      const res = new MockRes();
      await openai(
        makeReq({
          method: 'POST',
          url: '/v1/chat/completions',
          body: {
            model: 'qwen-test',
            stream: false,
            messages: [
              { role: 'user', content: 'first prompt' },
              { role: 'assistant', content: 'first reply' },
              { role: 'user', content: 'latest prompt' },
            ],
          },
        }),
        res, '/v1/chat/completions', 'POST', 'app',
      );
      assert.equal(res.statusCode, 200);
      assert.equal(lastTurnMessage, 'latest prompt');
      const body = res.json();
      assert.equal(body.choices[0].message.content, 'Hello "world"\n!');
      assert.equal(body.usage.total_tokens, 16);
    }

    // OpenAI /v1/chat/completions streaming: pre-serialized envelope produces valid JSON SSE chunks + [DONE]
    {
      const res = new MockRes();
      await openai(
        makeReq({
          method: 'POST',
          url: '/v1/chat/completions',
          body: { model: 'qwen-test', stream: true, messages: [{ role: 'user', content: 'stream me' }] },
        }),
        res, '/v1/chat/completions', 'POST', 'app',
      );
      assert.equal(res.statusCode, 200);
      assert.equal(res.headers['content-type'], 'text/event-stream; charset=utf-8');
      const raw = res.text();
      assert.ok(raw.endsWith('data: [DONE]\n\n'));
      const dataLines = raw.split('\n\n').filter(Boolean).map((block) => block.replace(/^data: /, ''));
      assert.equal(dataLines.at(-1), '[DONE]');
      const parsed = dataLines.slice(0, -1).map((line) => JSON.parse(line));
      assert.equal(parsed[0].choices[0].delta.role, 'assistant');
      assert.equal(parsed[1].choices[0].delta.content, 'Hello ');
      assert.equal(parsed[2].choices[0].delta.content, '"world"\n!');
      assert.equal(parsed[3].choices[0].finish_reason, 'stop');
    }

    // Anthropic /v1/messages streaming: pre-serialized delta + message_stop
    {
      const res = new MockRes();
      await openai(
        makeReq({
          method: 'POST',
          url: '/v1/messages',
          body: { model: 'qwen-test', stream: true, system: 'Be brief', messages: [{ role: 'user', content: 'hi' }] },
        }),
        res, '/v1/messages', 'POST', 'app',
      );
      assert.equal(res.statusCode, 200);
      const raw = res.text();
      assert.ok(raw.includes('event: message_start\n'));
      assert.ok(raw.includes('event: content_block_delta\n'));
      assert.ok(raw.endsWith('event: message_stop\ndata: {"type":"message_stop"}\n\n'));
      const blocks = raw.split('\n\n').filter(Boolean);
      const delta1 = JSON.parse(blocks[1].split('\n')[1].replace(/^data: /, ''));
      const delta2 = JSON.parse(blocks[2].split('\n')[1].replace(/^data: /, ''));
      assert.equal(delta1.delta.text, 'Hello ');
      assert.equal(delta2.delta.text, '"world"\n!');
    }

    // Invalid JSON error formatting on /v1/chat/completions vs /v1/messages
    {
      const resOai = new MockRes();
      await openai(makeReq({ method: 'POST', url: '/v1/chat/completions', body: '{bad-json' }), resOai, '/v1/chat/completions', 'POST', 'app');
      assert.equal(resOai.statusCode, 400);
      assert.equal(resOai.json().error.code, 'invalid_json');

      const resAnth = new MockRes();
      await openai(makeReq({ method: 'POST', url: '/v1/messages', body: '{bad-json' }), resAnth, '/v1/messages', 'POST', 'app');
      assert.equal(resAnth.statusCode, 400);
      assert.equal(resAnth.json().type, 'error');
    }
  }

  // =========================================================================
  // 3. Workspace API routes (index-routes-workspace.mjs)
  // =========================================================================
  {
    let taskListCalls = 0;
    let storeGetCalls = 0;
    let executedTask = null;
    let removedWorkspacePath = null;
    const state = {
      skillState: [{ id: 'my-demo', name: 'Demo', enabled: true, onlyIn: null }],
      workspaces: [
        { id: 'root', name: 'Root', path: '/tmp/ws-root' },
        { id: 'ws_2', name: 'Second', path: '/tmp/ws-two' },
      ],
    };
    const handleWs = createWorkspaceApiRoutes({
      ROOT: '/tmp/app-root',
      PORT: 8791,
      WORKSPACE: '/tmp/ws-root',
      insideApp: () => false,
      hub: { send() {} },
      store: {
        HOME: '/tmp',
        DATA_DIR: '/tmp',
        get: () => { storeGetCalls++; return { skillEdits: {} }; },
        update() {},
      },
      models: { REAL: false },
      native: { state: () => ({ defaultId: null }) },
      agent: { isRunning: () => false },
      supervisor: { status: () => ({ running: false, backend: 'rocm' }) },
      modelProviders: {},
      visionProbe: {},
      tuning: { jobs: () => [], stateDir: () => '/tmp', job: () => null },
      forkTs: { list: () => [], has: () => false },
      timeskip: { list: () => [], stateDir: () => '/tmp', status: () => null },
      tasks: {
        list: () => {
          taskListCalls++;
          return [
            { id: 't1', archived: false },
            { id: 't2', archived: true },
          ];
        },
        execute: (id) => { executedTask = id; },
        stop() {},
        put: (x) => x,
        remove: (id) => ({ id }),
      },
      chatFolders: { info: () => null },
      chatRoot: () => '/tmp/ws-root',
      chatAttachments: { list: () => [] },
      uploads: { image: () => null },
      nativeDrops: {},
      userRules: { read: () => ({ text: '', revision: 1 }) },
      workspaceIndexManager: { removeWorkspace: (p) => { removedWorkspacePath = p; } },
      cognitiveMemoryStore: { forgetWorkspace() {} },
      runTurn: async () => {},
      skills: () => [],
      syncAgentSkills() {},
      workspaceListing: (p) => ({ root: p, entries: [] }),
      saveWorkspaces() {},
      CREATED_SKILLS: '/tmp/skills',
      TIMESKIP_REVISE: null,
      INTERNAL_SECRET: 'secret',
      timeskipChoices: new Map(),
      TIMESKIP_CHOICE_CAP: 10,
      trials: new Map(),
      trialByChat: new Map(),
      trialActivity: () => null,
      watchTrial() {},
      stopTrial: async () => true,
      state,
    });

    // /api/tasks/:id/run calls tasks.list() only once per request
    {
      taskListCalls = 0;
      const resRun = new MockRes();
      await handleWs(makeReq({ method: 'POST', url: '/api/tasks/t1/run' }), resRun, '/api/tasks/t1/run', 'POST', makeUrl('/api/tasks/t1/run'));
      assert.equal(resRun.statusCode, 202);
      assert.equal(executedTask, 't1');
      assert.equal(taskListCalls, 1);

      taskListCalls = 0;
      const resArch = new MockRes();
      await handleWs(makeReq({ method: 'POST', url: '/api/tasks/t2/run' }), resArch, '/api/tasks/t2/run', 'POST', makeUrl('/api/tasks/t2/run'));
      assert.equal(resArch.statusCode, 400);
      assert.equal(taskListCalls, 1);
    }

    // /api/skills/:id PATCH updates skill with a single store.get()
    {
      storeGetCalls = 0;
      const res = new MockRes();
      await handleWs(
        makeReq({ method: 'PATCH', url: '/api/skills/my-demo', body: { enabled: false } }),
        res, '/api/skills/my-demo', 'PATCH', makeUrl('/api/skills/my-demo'),
      );
      assert.equal(res.statusCode, 200);
      assert.equal(storeGetCalls, 1);
      assert.equal(state.skillState[0].enabled, false);
    }

    // /api/workspaces/:id PATCH and DELETE (protects first workspace, cleans up removed workspace)
    {
      const resPatch = new MockRes();
      await handleWs(
        makeReq({ method: 'PATCH', url: '/api/workspaces/ws_2', body: { name: 'Renamed' } }),
        resPatch, '/api/workspaces/ws_2', 'PATCH', makeUrl('/api/workspaces/ws_2'),
      );
      assert.equal(resPatch.statusCode, 200);
      assert.equal(resPatch.json().name, 'Renamed');

      const resDelRoot = new MockRes();
      await handleWs(makeReq({ method: 'DELETE', url: '/api/workspaces/root' }), resDelRoot, '/api/workspaces/root', 'DELETE', makeUrl('/api/workspaces/root'));
      assert.equal(resDelRoot.statusCode, 400);

      const resDelTwo = new MockRes();
      await handleWs(makeReq({ method: 'DELETE', url: '/api/workspaces/ws_2' }), resDelTwo, '/api/workspaces/ws_2', 'DELETE', makeUrl('/api/workspaces/ws_2'));
      assert.equal(resDelTwo.statusCode, 200);
      assert.equal(removedWorkspacePath, '/tmp/ws-two');
      assert.equal(state.workspaces.length, 1);
    }

    // /api/workspace/file rejects traversal outside workspace
    {
      const res = new MockRes();
      await handleWs(
        makeReq({ method: 'GET', url: '/api/workspace/file?path=../../etc/passwd' }),
        res, '/api/workspace/file', 'GET', makeUrl('/api/workspace/file?path=../../etc/passwd'),
      );
      assert.equal(res.statusCode, 400);
    }

    // Unmatched route returns false
    {
      const res = new MockRes();
      const handled = await handleWs(makeReq({ method: 'GET', url: '/api/unmatched-ws' }), res, '/api/unmatched-ws', 'GET', makeUrl('/api/unmatched-ws'));
      assert.equal(handled, false);
    }
  }

  console.log('ALL_HOST_ROUTES_ESM_ASSERTIONS_PASSED');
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
            name for name in OWNED_MODULES if not (SERVER_DIR / name).is_file()
        ]
        env = dict(os.environ)
        env["STRATA_TEST_SERVER_DIR"] = str(SERVER_DIR)
        proc = subprocess.run(
            [
                "node",
                "--experimental-vm-modules",
                "--no-warnings",
                "--input-type=module",
                "-e",
                cls._BATCHED_NODE_SCRIPT,
                str(SERVER_DIR),
                json.dumps(list(OWNED_MODULES)),
            ],
            env=env,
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
            path = SERVER_DIR / name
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
        index_src = (SERVER_DIR / "index.mjs").read_text(encoding="utf-8")
        self.assertIn("const READ_ONLY_METHODS = new Set(", index_src)
        self.assertIn("const ACTIVE_REQUEST_STATES = new Set(", index_src)
        self.assertIn("const MODEL_OPERATION_PATH_RE =", index_src)
        self.assertIn("const MODEL_OPERATION_EXEMPT_PATHS = new Set(", index_src)
        self.assertIn("const NDJSON_STREAM_HEADERS = Object.freeze(", index_src)
        self.assertIn("const HY4_FLASH_RE =", index_src)
        self.assertIn("const INKLING2_MINI_RE =", index_src)
        self.assertIn("const HY4_EFFORT_MAP = Object.freeze(", index_src)
        self.assertNotIn("Object.entries(guard.cors(", index_src)
        self.assertNotIn(".flatMap(m => m?.artifacts", index_src)
        self.assertNotIn("!['GET', 'OPTIONS'].includes(method)", index_src)

        core_src = (SERVER_DIR / "index-routes-core.mjs").read_text(encoding="utf-8")
        self.assertIn("const READ_ONLY_METHODS = new Set(", core_src)
        self.assertIn("const ACTIVE_REQUEST_STATES = new Set(", core_src)
        self.assertIn("const ENGINE_JOB_KINDS = new Set(", core_src)
        self.assertIn("const CHATS_ROUTE_RE =", core_src)
        self.assertIn("const MODEL_ROUTE_RE =", core_src)
        self.assertIn("const exactRoutes = new Map(", core_src)
        self.assertIn("const exactAnyMethodRoutes = new Map(", core_src)
        self.assertIn("const nativeExactRoutes = new Map(", core_src)
        self.assertIn("const buf = Buffer.from(text, 'utf8');", core_src)
        self.assertNotIn("jobs.filter(j => kinds.includes(", core_src)

        agent_src = (SERVER_DIR / "index-routes-agent.mjs").read_text(encoding="utf-8")
        self.assertIn("const LOOPBACK_REMOTE_ADDRESSES = new Set(", agent_src)
        self.assertIn("const HELPER_ACTIONS = new Set(", agent_src)
        self.assertIn("const APPROVAL_DECISIONS = new Set(", agent_src)
        self.assertIn("const CHAT_MODES = new Set(", agent_src)
        self.assertIn("const NATIVE_V1_POST_PATHS = new Set(", agent_src)
        self.assertIn("const INTERNAL_AGENT_LLM_RE =", agent_src)
        self.assertIn("const CUSTOM_TOOL_ROUTE_RE =", agent_src)
        self.assertIn("const SSE_STREAM_HEADERS = Object.freeze(", agent_src)
        self.assertIn("const ANTHROPIC_DELTA_PREFIX =", agent_src)
        self.assertIn("const ANTHROPIC_MESSAGE_STOP_CHUNK =", agent_src)
        self.assertIn("const exactRoutes = new Map(", agent_src)
        self.assertNotIn("[...messages].reverse().find(", agent_src)

        ws_src = (SERVER_DIR / "index-routes-workspace.mjs").read_text(encoding="utf-8")
        self.assertIn("const TASK_ROUTE_RE =", ws_src)
        self.assertIn("const SKILL_ID_ROUTE_RE =", ws_src)
        self.assertIn("const UPLOAD_ID_ROUTE_RE =", ws_src)
        self.assertIn("const BEAT_NDJSON_LINE =", ws_src)
        self.assertIn("const exactRoutes = new Map(", ws_src)
        self.assertIn("const exactAnyMethodRoutes = new Map(", ws_src)
        self.assertNotIn("Object.fromEntries(state.skillState.map(", ws_src)

    def test_node_esm_behavioral_invariants(self) -> None:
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
        self.assertIn("ALL_HOST_ROUTES_ESM_ASSERTIONS_PASSED", self._node_proc.stdout)

if __name__ == "__main__":
    unittest.main()
