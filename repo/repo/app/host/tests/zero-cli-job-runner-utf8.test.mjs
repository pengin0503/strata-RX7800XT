/**
 * Zero-CLI job runner: Japanese UTF-8 log lines split across stdout/stderr
 * chunk boundaries must be decoded intact, and partial trailing lines flushed.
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

test('multi-byte Japanese characters split across data chunks are decoded intact', () => {
  const child = fakeChild();
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    spawnImpl: () => child,
  });

  const job = runner.startJob('rebuild_app', { target: 'build' });
  const line = Buffer.from('LoRA マージ: 日文ログ 50%\n', 'utf8');
  // Split inside the 3-byte UTF-8 sequence of 'マ' and again inside '文'.
  const splitA = line.indexOf(0xe3) + 1;
  const splitB = line.indexOf(0xe6, splitA) + 2;
  child.stdout.emit('data', line.subarray(0, splitA));
  child.stdout.emit('data', line.subarray(splitA, splitB));
  child.stdout.emit('data', line.subarray(splitB));

  const logs = runner.getJob(job.id).logs;
  assert.deepEqual(logs, ['LoRA マージ: 日文ログ 50%']);
  assert.ok(!logs[0].includes('\uFFFD'), 'no UTF-8 replacement characters in displayed logs');
  assert.equal(runner.getJob(job.id).progressHint, '50%');

  child.emit('close', 0);
  assert.equal(runner.getJob(job.id).status, 'succeeded');
});

test('partial trailing lines and string chunks still flush cleanly on close', () => {
  const child = fakeChild();
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    spawnImpl: () => child,
  });
  const job = runner.startJob('quick_bench', { runs: 1 });

  child.stdout.emit('data', 'step 1/3\nstep 2/3\n');
  child.stderr.emit('data', Buffer.from('警告: 途中', 'utf8'));
  child.emit('close', 0);

  const done = runner.getJob(job.id);
  assert.equal(done.status, 'succeeded');
  assert.deepEqual(done.logs, ['step 1/3', 'step 2/3', '警告: 途中']);
  assert.equal(done.progressHint, '2/3');
});
