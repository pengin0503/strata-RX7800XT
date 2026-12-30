// Zero-CLI job runner: progress hints fall back to step counts when a bogus
// percent appears, and a spawn implementation returning no child must fail visibly.
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { createZeroCliJobRunner } from '../server/rx7800xt/zero-cli-job-runner.mjs';

function makeFakeChild() {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.pid = 4242;
  child.kill = () => true;
  return child;
}

test('out-of-range percent falls back to the valid step count on the same log line', () => {
  const child = makeFakeChild();
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/tmp/strata-zero-cli-test',
    spawnImpl: () => child,
  });
  const job = runner.startJob('rebuild_app', { target: 'typecheck' });
  child.stdout.emit('data', Buffer.from('step 3/10: 105% done\n'));
  assert.equal(runner.getJob(job.id).progressHint, '3/10');
  child.stdout.emit('data', Buffer.from('完了 80%\n'));
  assert.equal(runner.getJob(job.id).progressHint, '80%');
  child.emit('close', 0);
  assert.equal(runner.getJob(job.id).status, 'succeeded');
});

test('spawn returning no child process produces a failed snapshot instead of a stuck running job', () => {
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/tmp/strata-zero-cli-test',
    spawnImpl: () => null,
  });
  const job = runner.startJob('rebuild_app', { target: 'typecheck' });
  const snapshot = runner.getJob(job.id);
  assert.equal(snapshot.status, 'failed');
  assert.ok(snapshot.finishedAt);
  assert.match(snapshot.logs.join('\n'), /\[error\] spawn returned no child process/);
});
