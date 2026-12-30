/**
 * Opt-in A/B cancel: on Linux the Python benchmark runs as a detached process-group
 * leader so cancelling from the GUI kills the whole group (including any spawned
 * engine children) instead of leaving orphaned benchmark/GPU work behind.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { createOptinAbRunner } from '../server/rx7800xt/optin-control.mjs';

function fakeAbRepo() {
  const root = mkdtempSync(join(tmpdir(), 'strata-optin-ab-group-'));
  mkdirSync(join(root, 'tools'), { recursive: true });
  writeFileSync(join(root, 'tools', 'bench_rx7800xt_upstream_optin_ab.py'), '# fixture\n');
  return root;
}

function fakeChild(pid) {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.pid = pid;
  child.exitCode = null;
  child.kills = [];
  child.kill = (sig) => { child.kills.push(sig); return true; };
  return child;
}

async function withProcessKillSpy(fn) {
  const original = process.kill;
  const calls = [];
  process.kill = (pid, sig) => { calls.push([pid, sig]); return true; };
  try {
    return await fn(calls);
  } finally {
    process.kill = original;
  }
}

test('cancel sends SIGTERM/SIGKILL to the detached A/B process group', async () => {
  if (process.platform === 'win32') return;
  const repoRoot = fakeAbRepo();
  const child = fakeChild(43210);
  let spawnOpts = null;
  try {
    await withProcessKillSpy(async (calls) => {
      const runner = createOptinAbRunner({
        repoRoot,
        cancelKillGraceMs: 10,
        spawnFn: (_cmd, _args, opts) => { spawnOpts = opts; return child; },
      });
      const started = runner.start({ runs: 1, dryRun: true });
      assert.equal(started.ok, true);
      assert.equal(spawnOpts.detached, true, 'A/B child must lead its own process group');

      assert.equal(runner.cancel(), true);
      assert.deepEqual(calls, [[-43210, 'SIGTERM']]);
      assert.deepEqual(child.kills, [], 'group kill succeeds without signalling only the leader');

      await new Promise(resolve => setTimeout(resolve, 60));
      assert.deepEqual(calls, [[-43210, 'SIGTERM'], [-43210, 'SIGKILL']],
        'SIGKILL escalation also targets the whole group');
      assert.equal(runner.isRunning(), true, 'still running until the group leader closes');

      child.emit('close', null);
      const done = await started.done;
      assert.equal(done.status, 'canceled');
    });
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('cancel falls back to child.kill when the process group cannot be signalled', async () => {
  if (process.platform === 'win32') return;
  const repoRoot = fakeAbRepo();
  const child = fakeChild(43211);
  const original = process.kill;
  process.kill = () => { throw Object.assign(new Error('ESRCH'), { code: 'ESRCH' }); };
  try {
    const runner = createOptinAbRunner({
      repoRoot,
      cancelKillGraceMs: 10,
      spawnFn: () => child,
    });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);
    assert.equal(runner.cancel(), true);
    assert.deepEqual(child.kills, ['SIGTERM']);
    await new Promise(resolve => setTimeout(resolve, 60));
    assert.deepEqual(child.kills, ['SIGTERM', 'SIGKILL']);
    child.emit('close', null);
    const done = await started.done;
    assert.equal(done.status, 'canceled');
  } finally {
    process.kill = original;
    rmSync(repoRoot, { recursive: true, force: true });
  }
});
