/**
 * Cancellation escalation safety: when a child has already terminated and only
 * its 'close' event is pending, GUI cancel must not signal a (possibly recycled)
 * process-group PID and must not rewrite a successful completion as canceled.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { createOptinAbRunner } from '../server/rx7800xt/optin-control.mjs';
import { createZeroCliJobRunner } from '../server/rx7800xt/zero-cli-job-runner.mjs';

function fakeChild(pid, { exitCode = null, signalCode = undefined } = {}) {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.pid = pid;
  child.exitCode = exitCode;
  child.signalCode = signalCode;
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

function fakeAbRepo() {
  const root = mkdtempSync(join(tmpdir(), 'strata-optin-ab-exited-'));
  mkdirSync(join(root, 'tools'), { recursive: true });
  writeFileSync(join(root, 'tools', 'bench_rx7800xt_upstream_optin_ab.py'), '# fixture\n');
  return root;
}

test('A/B cancel ignores an already-terminated child and preserves a 0-exit completion', async () => {
  if (process.platform === 'win32') return;
  const repoRoot = fakeAbRepo();
  const child = fakeChild(52100, { exitCode: 0 });
  try {
    await withProcessKillSpy(async (calls) => {
      const runner = createOptinAbRunner({
        repoRoot,
        cancelKillGraceMs: 10,
        spawnFn: () => child,
      });
      const started = runner.start({ runs: 1, dryRun: true });
      assert.equal(started.ok, true);
      assert.equal(runner.cancel(), false, 'cancel must not claim an already-exited run');
      assert.deepEqual(calls, [], 'no group signal to an exited PID');
      assert.deepEqual(child.kills, []);
      child.emit('close', 0);
      const done = await started.done;
      assert.notEqual(done.status, 'canceled', 'successful completion is not rewritten as canceled');
    });
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('A/B close after SIGTERM cancel still reports canceled on code null', async () => {
  if (process.platform === 'win32') return;
  const repoRoot = fakeAbRepo();
  const child = fakeChild(52101);
  try {
    await withProcessKillSpy(async () => {
      const runner = createOptinAbRunner({
        repoRoot,
        cancelKillGraceMs: 10000,
        spawnFn: () => child,
      });
      const started = runner.start({ runs: 1, dryRun: true });
      assert.equal(runner.cancel(), true);
      child.signalCode = 'SIGTERM';
      child.emit('close', null);
      const done = await started.done;
      assert.equal(done.status, 'canceled');
    });
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('Zero-CLI cancel does not signal an already-terminated job and keeps its completion', async () => {
  const child = fakeChild(6190, { signalCode: 'SIGTERM' });
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    spawnImpl: () => child,
  });
  const job = runner.startJob('rebuild_app', { target: 'typecheck' });
  assert.equal(runner.getJob(job.id).status, 'running');
  await withProcessKillSpy(async (calls) => {
    const after = runner.cancelJob(job.id);
    assert.equal(after.status, 'running', 'an already-exited job is not marked canceled');
    assert.deepEqual(calls, [], 'no process-group signal sent to an exited PID');
    assert.deepEqual(child.kills, []);
  });
  child.emit('close', 0);
  assert.equal(runner.getJob(job.id).status, 'succeeded');
});
