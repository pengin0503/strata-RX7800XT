import { describe, it, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { gzipSync } from 'node:zlib';

import {
  ZERO_CLI_SETTINGS_FILENAME,
  createZeroCliSettingsStore,
  inspectPatchFile,
} from '../server/rx7800xt/zero-cli-settings-store.mjs';

function makeTempDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'strata-zero-cli-settings-'));
}

describe('zero-cli-settings-store', () => {
  let tmpDir;

  beforeEach(() => {
    tmpDir = makeTempDir();
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('loads default schema when settings file does not exist', () => {
    const store = createZeroCliSettingsStore({ workspaceRoot: tmpDir });
    const state = store.load();

    assert.equal(store.filePath, path.join(tmpDir, ZERO_CLI_SETTINGS_FILENAME));
    assert.equal(state.version, 1);
    assert.equal(state.onboardingCompleted, false);
    assert.equal(state.onboardingCompletedAt, null);
    assert.deepEqual(state.customModelDirs, []);
    assert.equal(state.autoStartLastModel, false);
    assert.equal(state.lastPatchApplied, null);
    assert.equal(typeof state.updatedAt, 'string');
    assert.ok(!Number.isNaN(Date.parse(state.updatedAt)));
  });

  it('persists changes cleanly across separate store instances', () => {
    const filePath = path.join(tmpDir, 'nested', 'custom-zero-cli.json');
    const storeA = createZeroCliSettingsStore({ filePath });
    const saved = storeA.save({
      autoStartLastModel: true,
      lastPatchApplied: 'rx7800xt-rocm102.patch.gz',
      customModelDirs: [path.join(tmpDir, 'models-a')],
    });

    assert.equal(saved.autoStartLastModel, true);
    assert.equal(saved.lastPatchApplied, 'rx7800xt-rocm102.patch.gz');

    const storeB = createZeroCliSettingsStore({ filePath });
    const loaded = storeB.load();
    assert.equal(loaded.version, 1);
    assert.equal(loaded.autoStartLastModel, true);
    assert.equal(loaded.lastPatchApplied, 'rx7800xt-rocm102.patch.gz');
    assert.deepEqual(loaded.customModelDirs, [path.resolve(path.join(tmpDir, 'models-a'))]);
  });

  it('adds, normalizes, deduplicates, and removes customModelDirs', () => {
    const homeDir = path.join(tmpDir, 'home');
    const store = createZeroCliSettingsStore({ workspaceRoot: tmpDir, homeDir });

    const dirOne = path.join(tmpDir, 'models-one');
    store.addModelDir(`${dirOne}/`);
    store.addModelDir(path.join(dirOne, '.', 'sub', '..'));
    store.addModelDir('~/my-models');
    const afterAdd = store.addModelDir(path.join(homeDir, 'my-models'));

    assert.deepEqual(afterAdd.customModelDirs, [
      path.resolve(dirOne),
      path.resolve(path.join(homeDir, 'my-models')),
    ]);

    assert.throws(() => store.addModelDir(''), { code: 'INVALID_MODEL_DIR' });
    assert.throws(() => store.addModelDir('   '), { code: 'INVALID_MODEL_DIR' });
    assert.throws(() => store.addModelDir(null), { code: 'INVALID_MODEL_DIR' });
    assert.throws(() => store.addModelDir(123), { code: 'INVALID_MODEL_DIR' });

    const afterRemove = store.removeModelDir(`${dirOne}/`);
    assert.deepEqual(afterRemove.customModelDirs, [
      path.resolve(path.join(homeDir, 'my-models')),
    ]);

    const afterMissingRemove = store.removeModelDir(path.join(tmpDir, 'does-not-exist'));
    assert.deepEqual(afterMissingRemove.customModelDirs, [
      path.resolve(path.join(homeDir, 'my-models')),
    ]);
  });

  it('marks onboarding completed and resets to safe defaults', () => {
    const store = createZeroCliSettingsStore({ workspaceRoot: tmpDir });
    store.addModelDir(path.join(tmpDir, 'models-keep'));
    store.save({ autoStartLastModel: true, lastPatchApplied: 'fix.patch' });

    const completed = store.completeOnboarding();
    assert.equal(completed.onboardingCompleted, true);
    assert.equal(typeof completed.onboardingCompletedAt, 'string');
    assert.ok(!Number.isNaN(Date.parse(completed.onboardingCompletedAt)));

    const completedAgain = store.completeOnboarding();
    assert.equal(completedAgain.onboardingCompletedAt, completed.onboardingCompletedAt);

    const reset = store.resetToSafeDefaults();
    assert.equal(reset.version, 1);
    assert.equal(reset.onboardingCompleted, false);
    assert.equal(reset.onboardingCompletedAt, null);
    assert.deepEqual(reset.customModelDirs, []);
    assert.equal(reset.autoStartLastModel, false);
    assert.equal(reset.lastPatchApplied, null);

    const reloaded = createZeroCliSettingsStore({ workspaceRoot: tmpDir }).load();
    assert.deepEqual(reloaded.customModelDirs, []);
    assert.equal(reloaded.onboardingCompleted, false);
    assert.equal(reloaded.autoStartLastModel, false);
  });

  it('recovers gracefully from corrupt JSON on disk', () => {
    const filePath = path.join(tmpDir, ZERO_CLI_SETTINGS_FILENAME);
    fs.writeFileSync(filePath, '{not valid json!!!', 'utf8');

    const store = createZeroCliSettingsStore({ workspaceRoot: tmpDir });
    const state = store.load();
    assert.equal(state.version, 1);
    assert.equal(state.onboardingCompleted, false);
    assert.deepEqual(state.customModelDirs, []);
  });
});

describe('inspectPatchFile', () => {
  let tmpDir;

  beforeEach(() => {
    tmpDir = makeTempDir();
  });

  afterEach(() => {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  });

  it('validates a valid .patch.gz file by gzip magic bytes', () => {
    const patchPath = path.join(tmpDir, 'strata-fix.patch.gz');
    const content = gzipSync(Buffer.from('diff --git a/foo.c b/foo.c\n--- a/foo.c\n+++ b/foo.c\n'));
    fs.writeFileSync(patchPath, content);

    const res = inspectPatchFile(patchPath);
    assert.equal(res.ok, true);
    assert.equal(res.format, 'gzip_patch');
    assert.equal(res.fileName, 'strata-fix.patch.gz');
    assert.equal(res.sizeBytes, content.length);
    assert.ok(res.messageJa.includes('.patch.gz'));
  });

  it('rejects a .patch.gz file without gzip magic bytes', () => {
    const patchPath = path.join(tmpDir, 'fake.patch.gz');
    fs.writeFileSync(patchPath, 'plain text pretending to be gzip');

    const res = inspectPatchFile(patchPath);
    assert.equal(res.ok, false);
    assert.equal(res.format, 'invalid');
    assert.equal(res.fileName, 'fake.patch.gz');
  });

  it('validates a valid .patch file with unified diff headers', () => {
    const patchPath = path.join(tmpDir, 'rocm-fix.patch');
    const body = [
      'diff --git a/src/main.cpp b/src/main.cpp',
      '--- a/src/main.cpp',
      '+++ b/src/main.cpp',
      '@@ -1,3 +1,4 @@',
      ' int main() {',
      '+  return 0;',
      ' }',
    ].join('\n');
    fs.writeFileSync(patchPath, body, 'utf8');

    const res = inspectPatchFile(patchPath);
    assert.equal(res.ok, true);
    assert.equal(res.format, 'plain_patch');
    assert.equal(res.fileName, 'rocm-fix.patch');
    assert.equal(res.sizeBytes, Buffer.byteLength(body, 'utf8'));
  });

  it('validates a valid .diff file without diff --git line', () => {
    const patchPath = path.join(tmpDir, 'simple.diff');
    const body = '--- a/file.txt\n+++ b/file.txt\n@@ -1 +1 @@\n-old\n+new\n';
    fs.writeFileSync(patchPath, body, 'utf8');

    const res = inspectPatchFile(patchPath);
    assert.equal(res.ok, true);
    assert.equal(res.format, 'plain_patch');
    assert.equal(res.fileName, 'simple.diff');
  });

  it('rejects an invalid text file with .patch extension', () => {
    const patchPath = path.join(tmpDir, 'notes.patch');
    fs.writeFileSync(patchPath, 'just some random text notes\nno diff header here\n', 'utf8');

    const res = inspectPatchFile(patchPath);
    assert.equal(res.ok, false);
    assert.equal(res.format, 'invalid');
    assert.equal(res.fileName, 'notes.patch');
  });

  it('rejects missing files, directories, and unsupported extensions', () => {
    const missing = inspectPatchFile(path.join(tmpDir, 'missing.patch.gz'));
    assert.equal(missing.ok, false);
    assert.equal(missing.format, 'invalid');
    assert.equal(missing.sizeBytes, 0);

    const dirRes = inspectPatchFile(tmpDir);
    assert.equal(dirRes.ok, false);
    assert.equal(dirRes.format, 'invalid');

    const txtPath = path.join(tmpDir, 'readme.txt');
    fs.writeFileSync(txtPath, 'diff --git a/a b/a\n', 'utf8');
    const unsupported = inspectPatchFile(txtPath);
    assert.equal(unsupported.ok, false);
    assert.equal(unsupported.format, 'invalid');

    const empty = inspectPatchFile('   ');
    assert.equal(empty.ok, false);
    assert.equal(empty.format, 'invalid');
  });

  it('rejects truncated or corrupt gzip patches that only carry the magic bytes', () => {
    const patchPath = path.join(tmpDir, 'truncated.patch.gz');
    const valid = gzipSync(Buffer.from('diff --git a/foo.c b/foo.c\n--- a/foo.c\n+++ b/foo.c\n'));
    fs.writeFileSync(patchPath, valid.subarray(0, 8));

    const res = inspectPatchFile(patchPath);
    assert.equal(res.ok, false);
    assert.equal(res.format, 'invalid');
    assert.ok(res.messageJa.includes('破損'), 'plain-language corruption message for the GUI');
  });

  it('rejects a gzip archive that does not contain a unified diff', () => {
    const patchPath = path.join(tmpDir, 'notes.patch.gz');
    fs.writeFileSync(patchPath, gzipSync(Buffer.from('just some random notes\n', 'utf8')));

    const res = inspectPatchFile(patchPath);
    assert.equal(res.ok, false);
    assert.equal(res.format, 'invalid');
    assert.ok(res.messageJa.includes('diff'), 'plain-language diff header message for the GUI');
  });
});
