import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { modelLoadLog } from '../server/model-load-log.mjs';

function dataDir(t) {
  const dir = mkdtempSync(join(tmpdir(), 'model-load-log-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

function entries(dir) {
  return readFileSync(join(dir, 'model-load.log'), 'utf8')
    .split('\n')
    .filter(Boolean)
    .map(line => JSON.parse(line));
}

test('modelLoadLog is a no-op without a data directory', () => {
  for (const dataDir of [undefined, null, '', false]) {
    assert.doesNotThrow(() => modelLoadLog(dataDir, 'start', '/models/a.gguf', new Error('boom')));
  }
});

test('modelLoadLog appends private JSONL records with exact event, path and error tail', t => {
  const dir = dataDir(t);
  modelLoadLog(dir, 'register', '/models/a.gguf', undefined);
  modelLoadLog(dir, 'start', '/models/a.gguf', { message: 'gpu-init-failed' });
  modelLoadLog(dir, 'exit', '/models/b.gguf', 'plain string failure');

  const log = entries(dir);
  assert.equal(log.length, 3);
  assert.deepEqual(log.map(e => [e.event, e.path, e.detail]), [
    ['register', '/models/a.gguf', ''],
    ['start', '/models/a.gguf', 'gpu-init-failed'],
    ['exit', '/models/b.gguf', 'plain string failure'],
  ]);
  for (const e of log) {
    assert.ok(!Number.isNaN(Date.parse(e.time)), e.time);
    assert.match(e.time, /^\d{4}-\d{2}-\d{2}T/);
  }
  assert.equal(statSync(join(dir, 'model-load.log')).mode & 0o777, 0o600);
});

test('modelLoadLog keeps only the last 16384 characters of an oversized error detail', t => {
  const dir = dataDir(t);
  const tail = 'END-OF-ERROR';
  const message = 'X'.repeat(20000) + tail;
  modelLoadLog(dir, 'preview', '/models/big.gguf', new Error(message));
  const [entry] = entries(dir);
  assert.equal(entry.detail.length, 16384);
  assert.equal(entry.detail, message.slice(-16384));
  assert.ok(entry.detail.endsWith(tail));
  assert.ok(entry.detail.startsWith('X'));

  modelLoadLog(dir, 'preview', '/models/big.gguf', 'Y'.repeat(16385) + tail);
  assert.equal(entries(dir)[1].detail, ('Y'.repeat(16385) + tail).slice(-16384));
});

test('modelLoadLog rotates at 512 KiB and never at 512 KiB minus one', t => {
  const dir = dataDir(t);
  const file = join(dir, 'model-load.log');
  const rotated = file + '.1';
  const threshold = 512 * 1024;

  writeFileSync(file, 'A'.repeat(threshold - 1));
  modelLoadLog(dir, 'start', '/models/first.gguf', undefined);
  assert.equal(statSync(rotated, { throwIfNoEntry: false }), undefined);
  const firstLine = readFileSync(file, 'utf8').slice(threshold - 1);
  assert.equal(JSON.parse(firstLine).event, 'start');

  // Exactly at the threshold the old content is rotated before appending.
  writeFileSync(file, 'B'.repeat(threshold));
  modelLoadLog(dir, 'ready', '/models/second.gguf', undefined);
  assert.equal(readFileSync(rotated, 'utf8'), 'B'.repeat(threshold));
  const second = entries(dir);
  assert.equal(second.length, 1);
  assert.equal(second[0].event, 'ready');
  assert.equal(second[0].path, '/models/second.gguf');

  // Further small writes append to the fresh file and leave the rotation intact.
  modelLoadLog(dir, 'exit', '/models/second.gguf', 'stopped');
  assert.equal(entries(dir).length, 2);
  assert.equal(readFileSync(rotated, 'utf8'), 'B'.repeat(threshold));
});

test('modelLoadLog warns and does not throw when the target cannot be written', t => {
  const dir = dataDir(t);
  const blocker = join(dir, 'not-a-directory');
  writeFileSync(blocker, 'occupied');
  const warnings = [];
  const original = console.warn;
  console.warn = (...args) => warnings.push(args);
  try {
    assert.doesNotThrow(() => modelLoadLog(join(blocker, 'sub'), 'start', '/models/a.gguf', undefined));
  } finally {
    console.warn = original;
  }
  assert.equal(warnings.length, 1);
  assert.equal(warnings[0][0], 'Cannot write model-load.log');
});
