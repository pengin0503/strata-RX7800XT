import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { TurnProjector, parseArguments, presentTool } from '../server/agent/events.mjs';
import { ChildProjector } from '../server/agent/children.mjs';
import { optimizeContext, probeContextOptimizer } from '../server/agent/context-optimizer.mjs';
import { resolveHarness } from '../server/agent/harness-runtime.mjs';

const ROOT = resolve(import.meta.dirname ?? new URL('.', import.meta.url).pathname, '..');

test('events.mjs parseArguments and presentTool guard against JSON.parse("null") and arrays', () => {
  assert.deepEqual(parseArguments('null'), {});
  assert.deepEqual(parseArguments('[]'), {});
  assert.deepEqual(parseArguments('42'), {});
  assert.deepEqual(parseArguments(['a']), {});
  assert.deepEqual(parseArguments({ file_path: 'a.txt' }), { file_path: 'a.txt' });
  const card = presentTool({ callId: 'c1', name: 'read', args: ['not-an-object'] });
  assert.deepEqual(card.args, {});
});

test('TurnProjector bounds tools, streams, asked, and running while preserving decode() totals', () => {
  const proj = new TurnProjector();
  for (let i = 0; i < 620; i++) {
    proj.consume({ type: 'event', event: { type: 'tool/call', time: i * 10, data: { callId: `call-${i}`, name: 'read', arguments: JSON.stringify({ file_path: `f${i}.txt` }) } } });
    proj.consume({ type: 'event', event: { type: 'approval/asked', time: i * 10 + 1, data: { id: `ask-${i}`, callId: `call-${i}`, reason: 'check' } } });
    proj.consume({ type: 'event', event: { type: 'approval/decided', time: i * 10 + 2, data: { id: `ask-${i}`, outcome: 'allowed-once' } } });
    proj.consume({ type: 'event', event: { type: 'tool/result', time: i * 10 + 5, data: { message: { toolCallId: `call-${i}`, content: [{ type: 'text', text: 'ok' }] } } } });
    proj.consume({ type: 'assistant-stream', frame: { type: 'chunk', attemptId: `att-${i}`, chunk: { type: 'text-delta', text: 'hello' } } });
  }
  assert.ok(proj.tools.size <= 500, `tools.size=${proj.tools.size} should be <= 500`);
  assert.ok(proj.streams.size <= 500, `streams.size=${proj.streams.size} should be <= 500`);
  assert.equal(proj.asked.size, 0, 'resolved approvals should be deleted from asked');
  assert.equal(proj.running.length, 0);
  const decoded = proj.decode();
  assert.ok(decoded.tokens >= 620, `archived stream tokens should be preserved (got ${decoded.tokens})`);
});

test('ChildProjector bounds tools/asked and guards durationMs against non-finite endedAt', () => {
  let now = 1000;
  const cp = new ChildProjector({ id: 'child-1', name: 'Helper', now: () => now });
  for (let i = 0; i < 260; i++) {
    now += 10;
    cp.consume({ type: 'event', event: { type: 'tool/call', time: now, data: { callId: `c-${i}`, name: 'read', arguments: '{"file_path":"x"}' } } });
    cp.consume({ type: 'event', event: { type: 'approval/asked', time: now, data: { id: `a-${i}`, callId: `c-${i}`, reason: 'ok' } } });
    cp.consume({ type: 'event', event: { type: 'approval/decided', time: now, data: { id: `a-${i}`, outcome: 'allowed-once' } } });
    cp.consume({ type: 'event', event: { type: 'tool/result', time: now, data: { message: { toolCallId: `c-${i}`, content: [{ type: 'text', text: 'done' }] } } } });
  }
  assert.ok(cp.tools.size <= 200, `child tools.size=${cp.tools.size} should be <= 200`);
  assert.equal(cp.asked.size, 0, 'resolved child approvals should be deleted from asked');

  cp.status = 'completed';
  cp.endedAt = undefined;
  const row = cp.agent();
  assert.ok(Number.isFinite(row.durationMs) && row.durationMs >= 0, `durationMs must be finite non-negative, got ${row.durationMs}`);
});

test('context-optimizer.mjs works on Node 18 without AbortSignal.any', async () => {
  const ok = await probeContextOptimizer({ enabled: true, baseUrl: 'http://127.0.0.1:18500/v1', model: 'builtin', timeoutMs: 5000 });
  assert.equal(ok, true);
  const res = await optimizeContext({ enabled: true, baseUrl: 'http://127.0.0.1:18500/v1', model: 'builtin', timeoutMs: 5000 }, { messages: [] });
  assert.equal(res.reason, 'insufficient-history');
});

test('harness-runtime.mjs uses process-tree SIGTERM->SIGKILL and detached ownGroup on Linux', () => {
  const src = readFileSync(resolve(ROOT, 'server/agent/harness-runtime.mjs'), 'utf8');
  assert.match(src, /import \{ endTree, endTreeThenKill, groupAlive, ownGroup \} from '\.\.\/process-tree\.mjs'/);
  assert.match(src, /detached:\s*ownGroup\(\)/);
  assert.match(src, /endTreeThenKill\(child,\s*graceMs\)/);
  assert.match(src, /process\.kill\(-pid,\s*'SIGTERM'\)/);
  const missing = resolveHarness({ env: {}, componentsDir: null, bundledDir: null });
  assert.equal(missing.ok, false);
});

test('TSX screens & App have no AbortSignal.any, have Japanese IME guards, mountedRef, and Invalid Date/NaN protection', () => {
  const appSrc = readFileSync(resolve(ROOT, 'src/app/App.tsx'), 'utf8');
  assert.doesNotMatch(appSrc, /AbortSignal\.any\s*\(/, 'App.tsx must not use AbortSignal.any');
  assert.match(appSrc, /mountedRef/, 'App.tsx ConnectionBar should guard async updates with mountedRef');

  const sidebarSrc = readFileSync(resolve(ROOT, 'src/app/Sidebar.tsx'), 'utf8');
  assert.match(sidebarSrc, /useImeKeys/, 'Sidebar.tsx should use useImeKeys for Japanese IME safety');
  assert.match(sidebarSrc, /key === 'Process'/, 'Sidebar.tsx should guard Process key');
  assert.match(sidebarSrc, /cancelAnimationFrame/, 'Sidebar.tsx should cancel pending RAF on unmount');

  const settingsSrc = readFileSync(resolve(ROOT, 'src/screens/Settings.tsx'), 'utf8');
  assert.match(settingsSrc, /e\.key === 'Process'/, 'Settings.tsx tablist should guard Process key');

  const monitorSrc = readFileSync(resolve(ROOT, 'src/screens/Monitor.tsx'), 'utf8');
  assert.match(monitorSrc, /formatClock/, 'Monitor.tsx should guard Invalid Date formatting');
  assert.match(monitorSrc, /URL\.revokeObjectURL/, 'Monitor.tsx should revoke blob screenshot URLs');
  assert.match(monitorSrc, /new AbortController\(\)/, 'Monitor.tsx polling should abort on unmount');

  const modelRunSrc = readFileSync(resolve(ROOT, 'src/screens/ModelRun.tsx'), 'utf8');
  assert.match(modelRunSrc, /mountedRef/, 'ModelRun.tsx should guard async state updates with mountedRef');
  assert.match(modelRunSrc, /useImeKeys/, 'ModelRun.tsx save-profile input should guard Japanese IME');
  assert.match(modelRunSrc, /fmtFixed/, 'ModelRun.tsx should guard toFixed against NaN');

  const chatSrc = readFileSync(resolve(ROOT, 'src/screens/Chat.tsx'), 'utf8');
  assert.match(chatSrc, /e\.key === 'Process'/, 'Chat.tsx scroller keyDown should guard Process key');
});
