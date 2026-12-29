/** Direct unit tests for server/private-file.mjs: POSIX owner-only file and directory permissions. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { chmodSync, lstatSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { makePrivate, makePrivateDir } from '../server/private-file.mjs';

const POSIX = { platform: 'linux' };
const modeOf = p => lstatSync(p).mode & 0o777;

function scratch() {
  const dir = mkdtempSync(join(tmpdir(), 'strata-private-file-test-'));
  return { dir, cleanup: () => rmSync(dir, { recursive: true, force: true }) };
}

test('makePrivate sets 0600 on a regular file', () => {
  const { dir, cleanup } = scratch();
  try {
    const file = join(dir, 'secret.json');
    writeFileSync(file, 'token');
    chmodSync(file, 0o644);
    assert.equal(modeOf(file), 0o644);
    assert.equal(makePrivate(file, POSIX), undefined);
    assert.equal(modeOf(file), 0o600);
    // Idempotent on an already-private file.
    makePrivate(file, POSIX);
    assert.equal(modeOf(file), 0o600);
  } finally {
    cleanup();
  }
});

test('makePrivateDir sets 0700 only on a real directory', () => {
  const { dir, cleanup } = scratch();
  try {
    const folder = join(dir, 'private');
    mkdirSync(folder);
    chmodSync(folder, 0o755);
    assert.equal(modeOf(folder), 0o755);
    assert.equal(makePrivateDir(folder, POSIX), undefined);
    assert.equal(modeOf(folder), 0o700);
  } finally {
    cleanup();
  }
});

test('makePrivate refuses a symlink and leaves its target permissions untouched', () => {
  const { dir, cleanup } = scratch();
  try {
    const target = join(dir, 'target.txt');
    const link = join(dir, 'link.txt');
    writeFileSync(target, 'shared');
    chmodSync(target, 0o644);
    symlinkSync(target, link);
    assert.throws(() => makePrivate(link, POSIX), /symbolic link/);
    assert.equal(modeOf(target), 0o644);
    assert.ok(lstatSync(link).isSymbolicLink());
  } finally {
    cleanup();
  }
});

test('makePrivateDir refuses symlinks and regular files without changing their mode', () => {
  const { dir, cleanup } = scratch();
  try {
    const targetDir = join(dir, 'target-dir');
    const dirLink = join(dir, 'dir-link');
    mkdirSync(targetDir);
    chmodSync(targetDir, 0o755);
    symlinkSync(targetDir, dirLink);
    assert.throws(() => makePrivateDir(dirLink, POSIX), /symbolic link/);
    assert.equal(modeOf(targetDir), 0o755);

    const file = join(dir, 'plain.txt');
    writeFileSync(file, 'data');
    chmodSync(file, 0o644);
    assert.throws(() => makePrivateDir(file, POSIX), /non-directory/);
    assert.equal(modeOf(file), 0o644);
  } finally {
    cleanup();
  }
});

test('both helpers reject invalid paths before touching the filesystem', () => {
  const badPaths = ['', null, undefined, 123, {}, 'with\0nul', join(tmpdir(), 'bad\0path')];
  for (const path of badPaths) {
    for (const fn of [makePrivate, makePrivateDir]) {
      assert.throws(() => fn(path, POSIX), err => err instanceof TypeError && err.message === 'Invalid file path.');
    }
  }
});
