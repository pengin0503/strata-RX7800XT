import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { executeCommand, spawnProgramProcess } from '../server/native-control-spawn.mjs';

function child() {
  return Object.assign(new EventEmitter(), { stdout: new EventEmitter(), stderr: new EventEmitter() });
}

test('Git status includes output delivered after exit and split UTF-8 bytes', async () => {
  const proc = child();
  const result = executeCommand(() => proc, () => {}, 'git', ['status'], '.');
  const bytes = Buffer.from(' M 設定.json\n');
  proc.emit('exit', 0);
  proc.stdout.emit('data', bytes.subarray(0, 4));
  proc.stdout.emit('data', bytes.subarray(4));
  proc.emit('close', 0);
  assert.equal(await result, bytes.toString());
});

test('setup finishes only after its final unterminated diagnostic is recorded', async () => {
  const proc = child();
  const lines = [];
  const result = spawnProgramProcess(() => proc, { id: 'test' }, (_, line) => lines.push(line),
    () => {}, 'setup', [], '.').then(() => lines.push('done'));
  proc.emit('exit', 0);
  await Promise.resolve();
  proc.stderr.emit('data', Buffer.from('完了'));
  proc.stderr.emit('end');
  proc.emit('close', 0);
  await result;
  assert.deepEqual(lines, ['完了', 'done']);
});

test('oversized command output cannot be mistaken for a successful complete result', async () => {
  const proc = child();
  const result = executeCommand(() => proc, () => {}, 'git', ['status'], '.');
  proc.stdout.emit('data', 'x'.repeat(100001));
  proc.emit('exit', 0);
  proc.emit('close', 0);
  await assert.rejects(result, /output exceeded/);
});
