/**
 * RX 7800 XT opt-in A/B runner: cancel() must keep the run accurately marked as
 * running until the child actually exits, escalate to SIGKILL if SIGTERM is
 * ignored, and settle as canceled so a new run can start immediately.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { createOptinAbRunner } from '../server/rx7800xt/optin-control.mjs';

function fakeAbRepo() {
  const root = mkdtempSync(join(tmpdir(), 'strata-optin-ab-cancel-'));
  mkdirSync(join(root, 'tools'), { recursive: true });
  writeFileSync(join(root, 'tools', 'bench_rx7800xt_upstream_optin_ab.py'), '# fixture\n');
  return root;
}

function fakeChild() {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.kills = [];
  child.kill = (sig) => { child.kills.push(sig); return true; };
  return child;
}

test('cancel keeps the A/B run running until close, settles as canceled, and allows a fresh run', async () => {
  const repoRoot = fakeAbRepo();
  const first = fakeChild();
  const second = fakeChild();
  const children = [first, second];
  try {
    const runner = createOptinAbRunner({ repoRoot, spawnFn: () => children.shift() });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);
    assert.equal(runner.isRunning(), true);

    assert.equal(runner.cancel(), true);
    assert.deepEqual(first.kills, ['SIGTERM']);
    // The child has not exited yet: the GUI must still see a running A/B job
    // and a repeated start must be rejected instead of spawning a second child.
    assert.equal(runner.isRunning(), true);
    assert.equal(runner.getState().status, 'running');
    assert.equal(runner.start({ runs: 1, dryRun: true }).error, 'already_running');
    assert.equal(children.length, 1, 'no second child spawned while cancellation is pending');
    assert.equal(runner.cancel(), true, 'a second cancel still targets the live child');

    first.emit('close', 1);
    const done = await started.done;
    assert.equal(done.status, 'canceled');
    assert.ok(done.finishedAt, 'canceled run records finishedAt');
    assert.equal(runner.isRunning(), false);
    assert.equal(runner.cancel(), false);

    const restarted = runner.start({ runs: 1, dryRun: true });
    assert.equal(restarted.ok, true);
    assert.equal(runner.isRunning(), true);
    second.emit('close', 0);
    await restarted.done;
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('cancel escalates to SIGKILL when the A/B child ignores SIGTERM', async () => {
  const repoRoot = fakeAbRepo();
  const child = fakeChild();
  let sigkillSeen;
  const killed = new Promise(resolve => { sigkillSeen = resolve; });
  child.kill = (sig) => {
    child.kills.push(sig);
    if (sig === 'SIGKILL') sigkillSeen();
    return true;
  };
  try {
    const runner = createOptinAbRunner({
      repoRoot,
      spawnFn: () => child,
      cancelKillGraceMs: 10,
    });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);
    assert.equal(runner.cancel(), true);

    await Promise.race([
      killed,
      new Promise((_, reject) => setTimeout(() => reject(new Error('SIGKILL escalation did not fire')), 500)),
    ]);
    assert.deepEqual(child.kills, ['SIGTERM', 'SIGKILL']);
    assert.equal(runner.isRunning(), true, 'still running until the killed child closes');

    child.emit('close', null);
    const done = await started.done;
    assert.equal(done.status, 'canceled');
    assert.ok(done.finishedAt);
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('cancel on an idle A/B runner is a no-op', () => {
  const repoRoot = fakeAbRepo();
  try {
    const runner = createOptinAbRunner({ repoRoot, spawnFn: fakeChild });
    assert.equal(runner.cancel(), false);
    assert.equal(runner.isRunning(), false);
    assert.equal(runner.getState().status, 'idle');
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});
