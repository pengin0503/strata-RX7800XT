/**
 * RX 7800 XT opt-in A/B runner: captured subprocess output shown as GUI error
 * diagnostics must decode UTF-8 across chunk boundaries without U+FFFD or
 * unpaired surrogates at the bounded-buffer truncation edges.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { createOptinAbRunner } from '../server/rx7800xt/optin-control.mjs';

function fakeAbRepo() {
  const root = mkdtempSync(join(tmpdir(), 'strata-optin-ab-utf8-'));
  mkdirSync(join(root, 'tools'), { recursive: true });
  writeFileSync(join(root, 'tools', 'bench_rx7800xt_upstream_optin_ab.py'), '# fixture\n');
  return root;
}

function fakeChild() {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stderr = new EventEmitter();
  child.kill = () => true;
  return child;
}

function emitByteByByte(emitter, text) {
  const buf = Buffer.from(text, 'utf8');
  for (let i = 0; i < buf.length; i += 1) {
    emitter.emit('data', buf.subarray(i, i + 1));
  }
}

test('A/B stderr split across UTF-8 byte boundaries reaches the GUI intact', async () => {
  const repoRoot = fakeAbRepo();
  const child = fakeChild();
  try {
    const runner = createOptinAbRunner({ repoRoot, spawnFn: () => child });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);

    emitByteByByte(child.stdout, 'A/B ベンチ開始\n');
    const message = 'LoRA マージ失敗: 日本語ログ 50%';
    emitByteByByte(child.stderr, `${message}\n`);
    child.emit('close', 1);

    const done = await started.done;
    assert.equal(done.status, 'error');
    assert.equal(done.error, message);
    assert.ok(!done.error.includes('\uFFFD'), 'no UTF-8 replacement characters in GUI error');
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('bounded A/B output keeps complete Unicode characters at the truncation edge', async () => {
  const repoRoot = fakeAbRepo();
  const child = fakeChild();
  try {
    const runner = createOptinAbRunner({ repoRoot, spawnFn: () => child });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);

    const buf = Buffer.from('絵文字😀ログ', 'utf8');
    // Emit enough data to exceed the 64 KiB capture cap, then finish with a
    // split multibyte sequence plus a surrogate-pair-sensitive tail.
    for (let i = 0; i < 12000; i += 1) child.stderr.emit('data', buf);
    const tail = Buffer.from('😀完了\n', 'utf8');
    const cut = tail.indexOf(0xf0) + 2;
    child.stderr.emit('data', tail.subarray(0, cut));
    child.stderr.emit('data', tail.subarray(cut));
    child.emit('close', 1);

    const done = await started.done;
    assert.equal(done.status, 'error');
    const err = done.error;
    assert.ok(!err.includes('\uFFFD'), 'no UTF-8 replacement characters in truncated GUI error');
    assert.ok(!/^[\uDC00-\uDFFF]/.test(err), 'no orphan low surrogate at start');
    assert.ok(!/[\uD800-\uDBFF]$/.test(err), 'no orphan high surrogate at end');
    assert.ok(err.includes('😀'), 'trailing emoji decoded intact');
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('string chunks and mixed byte/string output stay readable', async () => {
  const repoRoot = fakeAbRepo();
  const child = fakeChild();
  try {
    const runner = createOptinAbRunner({ repoRoot, spawnFn: () => child });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);

    child.stderr.emit('data', Buffer.from('警告: ', 'utf8'));
    child.stderr.emit('data', '日本語ログ\n');
    child.emit('close', 1);

    const done = await started.done;
    assert.equal(done.status, 'error');
    assert.equal(done.error, '警告: 日本語ログ');
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('string chunk after an incomplete UTF-8 byte sequence drops trailing U+FFFD', async () => {
  const repoRoot = fakeAbRepo();
  const child = fakeChild();
  try {
    const runner = createOptinAbRunner({ repoRoot, spawnFn: () => child });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);

    const partial = Buffer.from('警告: 本', 'utf8');
    child.stderr.emit('data', partial.subarray(0, Buffer.byteLength('警告: ', 'utf8') + 1));
    child.stderr.emit('data', '語ログ 50%\n');
    child.emit('close', 1);

    const done = await started.done;
    assert.equal(done.status, 'error');
    assert.equal(done.error, '警告: 語ログ 50%');
    assert.ok(!done.error.includes('\uFFFD'));
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});

test('incomplete multibyte tail at stream end does not add U+FFFD to GUI error', async () => {
  const repoRoot = fakeAbRepo();
  const child = fakeChild();
  try {
    const runner = createOptinAbRunner({ repoRoot, spawnFn: () => child });
    const started = runner.start({ runs: 1, dryRun: true });
    assert.equal(started.ok, true);

    const bytes = Buffer.from('完了: 日本語', 'utf8');
    child.stderr.emit('data', bytes.subarray(0, Buffer.byteLength('完了: ', 'utf8') + 1));
    child.emit('close', 1);

    const done = await started.done;
    assert.equal(done.status, 'error');
    assert.equal(done.error, '完了:');
    assert.ok(!done.error.includes('\uFFFD'));
  } finally {
    rmSync(repoRoot, { recursive: true, force: true });
  }
});
