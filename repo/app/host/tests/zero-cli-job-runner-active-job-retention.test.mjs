/**
 * Zero-CLI job runner: active jobs must never be evicted from the GUI history,
 * and truncated trailing UTF-8 bytes on flush must not produce U+FFFD lines.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';

import { createZeroCliJobRunner } from '../server/rx7800xt/zero-cli-job-runner.mjs';

function fakeChild() {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.pid = 5150;
  child.exitCode = null;
  child.kills = [];
  child.kill = (sig) => { child.kills.push(sig); return true; };
  return child;
}

test('running jobs stay visible and cancellable beyond maxHistory', () => {
  const children = [];
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    maxHistory: 1,
    spawnImpl: () => {
      const child = fakeChild();
      children.push(child);
      return child;
    },
  });

  const first = runner.startJob('rebuild_app', { target: 'build' });
  const second = runner.startJob('quick_bench', { runs: 1 });
  assert.equal(runner.listJobs().length, 2, 'both active jobs remain in GUI history');
  assert.equal(runner.getJob(first.id).status, 'running');
  assert.equal(runner.getJob(second.id).status, 'running');

  const canceledFirst = runner.cancelJob(first.id);
  assert.equal(canceledFirst.status, 'canceled');
  assert.deepEqual(children[0].kills.includes('SIGTERM'), true);
  children[0].emit('close', null);

  const third = runner.startJob('rebuild_app', { target: 'check' });
  assert.ok(runner.getJob(second.id), 'the other active job is still visible');
  assert.ok(runner.getJob(third.id), 'the new active job is visible');
  assert.equal(runner.getJob(first.id), null, 'the finished job is pruned');
  assert.equal(runner.listJobs().length, 2);

  children[1].emit('close', 0);
  children[2].emit('close', 0);
});

test('incomplete trailing UTF-8 bytes at flush do not show U+FFFD in job logs', () => {
  const child = fakeChild();
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    spawnImpl: () => child,
  });
  const job = runner.startJob('rebuild_app', { target: 'build' });

  const full = Buffer.from('警告: 日本語', 'utf8');
  // Cut inside the 3-byte sequence of '本' (11 bytes ends right after '日').
  const cut = Buffer.byteLength('警告: 日', 'utf8') + 1;
  child.stdout.emit('data', full.subarray(0, cut));
  child.emit('close', 0);

  const done = runner.getJob(job.id);
  assert.equal(done.status, 'succeeded');
  assert.deepEqual(done.logs, ['警告: 日']);
  assert.ok(!done.logs.some(line => line.includes('\uFFFD')));
});
