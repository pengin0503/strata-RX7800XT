/**
 * Zero-CLI job runner: cancellation must flush buffered partial log lines to the
 * GUI immediately and freeze the last running progress hint.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';

import { createZeroCliJobRunner } from '../server/rx7800xt/zero-cli-job-runner.mjs';

function fakeChild() {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.pid = 6180;
  child.exitCode = null;
  child.kills = [];
  child.kill = (sig) => { child.kills.push(sig); return true; };
  return child;
}

test('cancel flushes a buffered partial line even if the child ignores SIGTERM', () => {
  const child = fakeChild();
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    spawnImpl: () => child,
  });
  const job = runner.startJob('rebuild_app', { target: 'build' });

  child.stdout.emit('data', Buffer.from('LoRA マージ 50%\n途中', 'utf8'));
  assert.equal(runner.getJob(job.id).progressHint, '50%');

  const canceled = runner.cancelJob(job.id);
  assert.equal(canceled.status, 'canceled');
  assert.ok(canceled.logs.includes('途中'), 'partial line is visible immediately on cancel');
  assert.ok(!canceled.logs.some(line => line.includes('\uFFFD')));
  assert.ok(child.kills.includes('SIGTERM'));
  const finishedAt = canceled.finishedAt;

  // Child keeps writing after cancellation (e.g. ignores SIGTERM): logs remain
  // available, but the displayed progress and finish timestamp stay frozen.
  child.stdout.emit('data', Buffer.from(' 完了 100%\n', 'utf8'));
  const after = runner.getJob(job.id);
  assert.equal(after.status, 'canceled');
  assert.equal(after.progressHint, '50%', 'canceled job must not display post-cancel progress');
  assert.equal(after.finishedAt, finishedAt);
  assert.ok(after.logs.some(line => line.includes('完了 100%')));
});

test('cancel flushes stderr remainder without adding U+FFFD for split Japanese bytes', () => {
  const child = fakeChild();
  const runner = createZeroCliJobRunner({
    workspaceRoot: '/workspace',
    spawnImpl: () => child,
  });
  const job = runner.startJob('rebuild_app', { target: 'typecheck' });

  const bytes = Buffer.from('警告: 本語ログ', 'utf8');
  // Cut inside the 3-byte sequence of '本'.
  const cut = Buffer.byteLength('警告: ', 'utf8') + 1;
  child.stderr.emit('data', bytes.subarray(0, cut));

  const canceled = runner.cancelJob(job.id);
  assert.deepEqual(canceled.logs, ['警告: ']);
  assert.ok(!canceled.logs.some(line => line.includes('\uFFFD')));
});
