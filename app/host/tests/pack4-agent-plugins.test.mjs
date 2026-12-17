import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  mcpRows,
  compactionHeadroom,
  compactionThreshold,
  connectionReasoningFormat,
  connectionReasoningEfforts,
  routeFor,
} from '../server/agent/profile.mjs';
import { PlanStore, stepObjective } from '../server/agent/plan.mjs';
import {
  isWithin,
  FolderClaims,
  DeliverableTracker,
  groupLine,
  ActivityGroups,
} from '../server/agent/deliverables.mjs';
import { createAgentTools } from '../server/agent/tools-settings.mjs';
import {
  samplingFromExpert,
  isPrivateHost,
  markersOf,
  requestFacts,
  createLlmProxy,
  pruneSupersededToolImages,
} from '../server/agent/llm-shape.mjs';
import { createGoalsAndPlans } from '../server/agent/agent-bridge-goals.mjs';
import {
  agentProvider,
  combineSignals,
  beforeAbort,
  safeParseJsonObject,
  goalEnding,
  withEarlierConversation,
} from '../server/agent/agent-bridge-util.mjs';
import {
  isReadOnlyShell,
  pathForm,
  blockedFolderIn,
  apply as applyGate,
} from '../server/agent/plugins/strata-gate.mjs';
import { apply as applyContext } from '../server/agent/plugins/strata-context.mjs';

test('profile.mjs guards Infinity/NaN timeouts, NUL bytes, and null inputs', () => {
  const env = {};
  const skipped = [];
  const rows = mcpRows({
    good: { command: 'node\0', args: ['a\0b'], cwd: '/tmp\0/dir', timeoutSec: Infinity, env: { K: 'v\0x' } },
    badArr: ['not', 'an', 'object'],
    emptyAfterNul: { command: '\0  ' },
  }, env, skipped);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].config.command, 'node');
  assert.deepEqual(rows[0].config.args, ['ab']);
  assert.equal(rows[0].config.cwd, '/tmp/dir');
  assert.equal(rows[0].config.toolCallTimeoutMs, undefined);
  assert.equal(env.STRATA_MCP_0_E_K, 'vx');
  assert.equal(skipped.some(s => s.name === 'emptyAfterNul' && s.why === 'address'), true);

  assert.ok(Number.isFinite(compactionHeadroom(32768, Number.NaN)));
  assert.ok(Number.isFinite(compactionHeadroom(32768, Infinity)));
  assert.ok(Number.isFinite(compactionThreshold(32768, Number.NaN)));
  assert.equal(connectionReasoningFormat(null), 'default');
  assert.equal(connectionReasoningEfforts(null, null), null);
  assert.equal(routeFor(null, { instanceId: 'x' }), null);
});

test('plan.mjs PlanStore guards JSON.parse("null")/non-arrays, NUL paths, and bounds map size', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-plan-test-'));
  try {
    const fNull = join(dir, 'null.json');
    writeFileSync(fNull, 'null');
    assert.equal(new PlanStore(fNull).plans.size, 0);

    const fStr = join(dir, 'str.json');
    writeFileSync(fStr, '"abc"');
    assert.equal(new PlanStore(fStr).plans.size, 0);

    const fObj = join(dir, 'obj.json');
    writeFileSync(fObj, '{"chatId":"x"}');
    assert.equal(new PlanStore(fObj).plans.size, 0);

    const nulStore = new PlanStore(join(dir, 'bad\0.json'));
    assert.equal(nulStore.file, null);

    const bounded = new PlanStore(null);
    for (let i = 0; i < 520; i++) {
      bounded.create(`c-${i}`, { title: `T${i}`, steps: [{ id: 's1', text: 'a', detail: '', state: 'pending', summary: null }] });
    }
    assert.equal(bounded.plans.size, 500);
    assert.equal(bounded.get('c-0'), null);
    assert.ok(bounded.get('c-519'));

    assert.equal(stepObjective({ title: 'T', steps: [{ text: 'a' }] }, Number.NaN), '');
    assert.equal(stepObjective({ title: 'T', steps: [{ text: 'a' }] }, 99), '');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('deliverables.mjs guards NUL bytes, path traversal, NaN counts, and bounded sets', () => {
  assert.equal(isWithin('/tmp/a', '/tmp/a/b'), true);
  assert.equal(isWithin('/tmp/a', '/tmp/a\0/b'), false);
  assert.equal(isWithin('/tmp/a\0', '/tmp/a/b'), false);
  assert.equal(isWithin('/tmp/a', '/tmp/ab'), false);

  const dir = mkdtempSync(join(tmpdir(), 'strata-deliv-test-'));
  try {
    const tracker = new DeliverableTracker(dir);
    assert.equal(tracker.check('file\0.txt'), null);
    assert.equal(tracker.check('../outside.txt'), null);

    const nulTracker = new DeliverableTracker(`${dir}\0bad`);
    assert.equal(nulTracker.root, null);

    const claims = new FolderClaims();
    claims.begin(`${dir}\0`, 'c1');
    assert.equal(claims.ownerOf(`${dir}\0`, 'a.txt'), null);

    assert.equal(groupLine({ edit: 1, read: Number.NaN }, Number.NaN, Infinity), 'Edited a file');
    assert.equal(groupLine(null, 1, 2), '');

    const emitted = [];
    const groups = new ActivityGroups({ emit: f => emitted.push(f) });
    groups.card({ id: 't1', name: 'edit', state: 'done' }, { path: 'a.txt', name: 'a.txt', kind: 'text', status: 'created', added: Number.NaN, removed: Infinity });
    assert.equal(emitted.at(-1).added, 0);
    assert.equal(emitted.at(-1).removed, 0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('tools-settings.mjs rejects boolean timeoutSec, non-object payloads, and probes browser once', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-tools-test-'));
  try {
    let saved = null;
    let probeCalls = 0;
    const tools = createAgentTools({
      read: () => saved,
      write: v => { saved = v; },
      dataDir: dir,
      browser: () => { probeCalls += 1; return { found: true, name: 'Chrome', path: '/usr/bin/chrome', cli: '/cli.js' }; },
      platform: 'linux',
    });

    assert.throws(() => tools.addCustom({ name: 'bad', about: 'desc', kind: 'command', command: 'echo 1', timeoutSec: true }), /1 to 3600/);
    assert.throws(() => tools.addCustom({ name: 'bad2', about: 'desc', kind: 'command', command: 'echo 1', timeoutSec: Infinity }), /1 to 3600/);
    assert.throws(() => tools.addCustom(null), /short name/);

    // Array or null update should not throw
    assert.ok(tools.update(null));
    assert.ok(tools.update([]));

    probeCalls = 0;
    tools.profileView();
    assert.equal(probeCalls, 1);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('llm-shape.mjs guards boolean maxTokens, invalid IPv4, JSON.parse("null"), and proxy origin SSRF', async () => {
  assert.equal(samplingFromExpert({ 'sample.maxTokens': true }), null);
  assert.equal(samplingFromExpert(null), null);
  assert.equal(samplingFromExpert([]), null);
  assert.equal(isPrivateHost('http://127.999.0.1:8080'), false);
  assert.equal(isPrivateHost('http://127.0.0.1:8080'), true);
  assert.equal(markersOf(null), null);
  assert.equal(markersOf([]), null);
  assert.deepEqual(requestFacts('null'), { users: [], declared: [] });
  assert.deepEqual(requestFacts('[1,2,3]'), { users: [], declared: [] });

  const msgs = [
    { role: 'system', content: 'sys' },
    { role: 'tool', content: [{ type: 'image_url', image_url: { url: 'a' } }] },
    { role: 'tool', content: [{ type: 'image_url', image_url: { url: 'b' } }] },
  ];
  assert.equal(pruneSupersededToolImages(msgs, Number.NaN).length, 3);

  // Proxy origin / NUL guard
  const handler = createLlmProxy({ targetOf: () => 'http://127.0.0.1:18080/v1', samplingNow: () => null });
  const server = http.createServer((req, res) => {
    const rest = req.url.replace(/^\/proxy/, '');
    handler(req, res, 'strata-local', rest);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  try {
    const { port } = server.address();
    const res = await fetch(`http://127.0.0.1:${port}/proxy@evil.example/v1/chat/completions`, { method: 'POST', body: '{}' });
    assert.equal(res.status, 400);
  } finally {
    server.closeAllConnections?.();
    await new Promise(r => server.close(r));
  }
});

test('agent-bridge-goals.mjs guards null/array views, NaN rounds, and NUL bytes', () => {
  const plans = new PlanStore(null);
  plans.create('c1', { title: 'Init', steps: [{ id: 's1', text: 'One', detail: '', state: 'pending', summary: null }] });
  const api = createGoalsAndPlans({
    allowWork: () => {},
    boundedRpc: async () => null,
    getRt: () => null,
    sessionMap: {},
    persist: () => {},
    chats: new Map(),
    plans,
    tools: () => ({ off: new Set() }),
    onGoal: () => {},
    onPlan: () => {},
    planBrief: false,
    runTurn: async () => ({}),
  });
  assert.equal(api.goalObject(null), null);
  assert.equal(api.goalObject([]), null);
  const g = api.goalObject({ objective: 'Fix', phase: 'active', roundsStarted: Number.NaN, maxGoalRounds: Infinity });
  assert.equal(g.round, 0);
  assert.equal(g.maxRounds, null);
  assert.match(api.describeGoal(null), /No goal is set/);

  api.setPlanBriefing('c1', 'hello\0world');
  assert.equal(plans.get('c1').briefing, 'helloworld');
  api.skipStep('c1', Number.NaN, 'skip');
  assert.equal(plans.get('c1').steps[0].state, 'pending');
});

test('agent-bridge-util.mjs Node 18 combineSignals, beforeAbort, and safeParseJsonObject', async () => {
  assert.equal(agentProvider(null), '');
  assert.equal(goalEnding(null), '');
  assert.equal(withEarlierConversation(null, 'hi'), 'hi');

  assert.equal(safeParseJsonObject('null'), null);
  assert.equal(safeParseJsonObject('[1,2]'), null);
  assert.equal(safeParseJsonObject('"str"'), null);
  assert.deepEqual(safeParseJsonObject('{"a":1}'), { a: 1 });

  const a = new AbortController();
  const b = new AbortController();
  const { signal, cleanup } = combineSignals([a.signal, b.signal, null, {}]);
  assert.equal(signal.aborted, false);
  b.abort(new Error('stop-b'));
  assert.equal(signal.aborted, true);
  assert.equal(signal.reason?.message, 'stop-b');
  cleanup();

  assert.equal(await beforeAbort(() => 42, null), 42);
  await assert.rejects(() => beforeAbort(() => 42, signal), /stop-b/);
});

test('strata-gate.mjs rejects NUL-byte shell commands and NUL-byte blocked folder bypasses', () => {
  assert.equal(isReadOnlyShell('ls -la'), true);
  assert.equal(isReadOnlyShell('ls\0; rm -rf /'), false);
  assert.equal(pathForm('/secret\0/file.txt'), '/secret/file.txt');

  const blocked = [{ shown: '/secret', forms: ['/secret'] }];
  assert.equal(blockedFolderIn({ arguments: { path: '/secret\0/keys.pem' } }, blocked), '/secret');

  // apply handles null config without throwing
  const listeners = [];
  applyGate({
    on: (_ev, fn) => listeners.push(fn),
    inject: () => {},
    sessions: { get: () => null },
    permissionPresets: { current: () => 'strata-manual' },
    approval: { request: async () => 'denied', overrideOf: () => 'ask' },
  }, null);
  assert.equal(listeners.length, 1);
});

test('strata-context.mjs guards null config and non-finite measurements', async () => {
  let cmdHandler = null;
  const meter = { measure: () => ({ totalTokens: Number.NaN, surfaceTokens: 0, nodes: [] }) };
  const llm = {
    stream: async function* () {},
    prepareCall: async () => {},
    resolveModelInfo: async () => ({ context: { contextWindow: Infinity } }),
  };
  applyContext({
    on: () => {},
    inject: (_deps, fn) => fn({ commands: { register: c => { cmdHandler = c.handler; } } }),
    tokenMeter: meter,
    llm,
  }, null);
  assert.ok(cmdHandler);
  const res = await cmdHandler({ agent: { session: { id: 's1', requestHeader: () => ({ config: { provider: 'p', model: 'm' } }) } } });
  assert.equal(res.kind, 'success');
  assert.deepEqual(JSON.parse(res.text), { tokens: 0, window: 0 });
});

test('ChatHelpers.ts and ChatParts.tsx include Japanese IME, blob cleanup, NaN/Invalid Date, and DOM guards', () => {
  const helpers = readFileSync(new URL('../src/screens/ChatHelpers.ts', import.meta.url), 'utf8');
  const parts = readFileSync(new URL('../src/screens/ChatParts.tsx', import.meta.url), 'utf8');

  assert.match(helpers, /export function isImeComposingEvent/);
  assert.match(helpers, /e\.key === 'Process'/);
  assert.match(helpers, /e\.which === 229/);
  assert.match(helpers, /safeRevokeObjectUrl/);
  assert.match(helpers, /URL\.revokeObjectURL/);
  assert.match(helpers, /validSaved = typeof saved === 'number' && Number\.isFinite\(saved\)/);
  assert.match(helpers, /target instanceof Node/);
  assert.doesNotMatch(helpers, /AbortSignal\.any/);

  assert.match(parts, /isImeComposingEvent\(e\.nativeEvent\)/);
  assert.match(parts, /!Number\.isFinite\(selection\.x\) \|\| !Number\.isFinite\(selection\.y\)/);
  assert.match(parts, /type="button" className="timeskip-chat-card"/);
  assert.match(parts, /document\.querySelector\(`\[data-message-id="\$\{escaped\}"\]`\)/);
  assert.doesNotMatch(parts, /AbortSignal\.any/);
});
