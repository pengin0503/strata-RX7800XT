// D7 (design 2026-12-30 Strata v0.2.45/0.2.46): Linux permission / read-only storage
// errors get Linux-specific owner, permission, mount and read-only guidance instead of
// the Windows security-software sentence. Offline only; loads the TS helper directly
// with Node's type stripping and verifies every GUI locale carries the four strings.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { plainFailure, plainFailureText } from '../src/lib/plain-errors.ts';

const languages = ['en', 'zh', 'ja', 'de', 'es', 'ru', 'pt', 'ko', 'fr', 'he'];
const gui = Object.fromEntries(languages.map(l => [l, JSON.parse(readFileSync(new URL(`../src/locales/gui-${l}.json`, import.meta.url), 'utf8'))]));

test('Linux EACCES/EPERM describe owner, permissions and mount, without suggesting deletion', () => {
  for (const raw of [
    'server_exited: model load failed: open /models/Qwen4.gguf: Permission denied (EACCES)',
    'server_exited: EPERM: operation not permitted, open /models/config.json',
    'model load: Permission denied',
  ]) {
    const f = plainFailure(raw);
    assert.equal(f.kind, 'linux-permission', raw);
    assert.match(f.message, /permission/i);
    assert.match(f.next, /owner/i);
    assert.match(f.next, /permissions/i);
    assert.match(f.next, /mount/i);
    assert.match(f.next, /try again/i);
    assert.doesNotMatch(`${f.message} ${f.next}`, /\bdelete\b|\bremove\b|security software/i, 'no auto-delete advice');
    assert.equal(f.detail, raw.trim());
  }
});

test('Linux EROFS says the location is read-only and asks to make it writable', () => {
  for (const raw of [
    'server_exited: write /models/config.json: EROFS (read-only file system)',
    'EROFS: read-only file system, open /mnt/win-k-models/settings.json',
  ]) {
    const f = plainFailure(raw);
    assert.equal(f.kind, 'read-only-filesystem', raw);
    assert.match(f.message, /read-only/i);
    assert.match(f.next, /writable/i);
    assert.match(f.next, /try again/i);
    assert.doesNotMatch(`${f.message} ${f.next}`, /\bdelete\b|\bremove\b/i, 'no auto-delete advice');
    assert.equal(f.detail, raw.trim());
  }
});

test('Windows blocked-code and PermissionError rules are unchanged', () => {
  const win = plainFailure('server_exited (exit code 0xC0000022)');
  assert.equal(win.kind, 'blocked');
  assert.match(win.message, /security software stopped/);
  const settings = plainFailure('cannot read profile (PermissionError)');
  assert.equal(settings.kind, 'access');
  assert.match(settings.message, /settings file/);
});

test('Linux permission and read-only messages are translated in all GUI locales', () => {
  const keys = ['gf07', 'gf08', 'gf09', 'gf10'];
  for (const key of keys) assert.ok(gui.en[key], `gui-en has ${key}`);
  for (const l of languages) {
    for (const key of keys) {
      assert.ok(gui[l][key], `${l} has ${key}`);
      if (l !== 'en') assert.notEqual(gui[l][key], gui.en[key], `${l}.${key} is translated`);
    }
  }
  assert.match(gui.ja.gf07, /権限/);
  assert.match(gui.ja.gf08, /所有者/);
  assert.match(gui.ja.gf08, /マウント/);
  assert.match(gui.ja.gf08, /もう一度/);
  assert.match(gui.ja.gf09, /読み取り専用/);
  assert.match(gui.ja.gf10, /もう一度/);
  const shown = plainFailureText('EROFS: read-only file system');
  assert.match(shown.message, /read-only/i);
  assert.equal(shown.detail, 'EROFS: read-only file system');
});
