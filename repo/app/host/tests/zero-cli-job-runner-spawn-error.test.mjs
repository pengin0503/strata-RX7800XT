/**
 * Zero-CLI job runner: synchronous spawn failures become visible failed jobs
 * instead of unhandled exceptions, and normal process lifecycle stays intact.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';

import { createZeroCliJobRunner } from '../server/rx7800xt/zero-cli-job-runner.mjs';

function fakeChild() {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.pid = 4242;
  child.exitCode = null;
  return child;
}

test('synchronous spawn errors are recorded as failed job snapshots', () => {
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    maxHistory: 2,
    spawnImpl: () => {
      throw Object.assign(new Error('spawn ENOENT'), { code: 'ENOENT' });
    },
  });

  const first = runner.startJob('quick_bench', {});
  assert.equal(first.status, 'failed');
  assert.equal(first.exitCode, null);
  assert.equal(first.progressHint, null);
  assert.match(first.finishedAt, /^\d{4}-\d{2}-\d{2}T/);
  assert.match(first.summaryJa, /起動に失敗しました: spawn ENOENT/);
  assert.deepEqual(first.logs, ['[error] spawn ENOENT']);
  assert.equal(runner.listJobs().length, 1);
  assert.equal(runner.getJob(first.id).status, 'failed');

  const second = runner.startJob('rebuild_app', { target: 'typecheck' });
  assert.equal(second.status, 'failed');
  assert.equal(runner.listJobs().length, 2, 'history capped at maxHistory');
  assert.equal(runner.listJobs()[0].id, second.id);

  const third = runner.startJob('quick_bench', { runs: 1 });
  assert.equal(third.status, 'failed');
  assert.equal(runner.listJobs().length, 2);
  assert.equal(runner.getJob(first.id), null, 'oldest finished job evicted');
  assert.equal(runner.getJob(third.id).status, 'failed');
});

test('normal spawn lifecycle still records stdout, progress hints, and success', () => {
  const child = fakeChild();
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    spawnImpl: () => child,
  });

  const job = runner.startJob('rebuild_app', { target: 'build' });
  assert.equal(job.status, 'running');
  assert.equal(job.exitCode, null);
  child.stdout.emit('data', Buffer.from('step 1/4 25%\n'));
  child.stderr.emit('data', Buffer.from('warn: partial\n'));
  assert.deepEqual(runner.getJob(job.id).logs, ['step 1/4 25%', 'warn: partial']);
  assert.equal(runner.getJob(job.id).progressHint, '25%');
  child.emit('close', 0);
  const done = runner.getJob(job.id);
  assert.equal(done.status, 'succeeded');
  assert.equal(done.exitCode, 0);
  assert.match(done.summaryJa, /完了しました/);
});
