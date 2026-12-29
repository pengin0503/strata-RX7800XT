// One-click RX 7800 XT Zero-CLI wizard alerts explain failures in plain words, never raw fetch/API text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const wizard = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtZeroCliWizard.tsx', import.meta.url), 'utf8');
const fallback = '環境チェックに接続できませんでした。アプリが起動しているか確認してください。';

test('wizard alerts route every caught and server-reported failure through guiFailureText', () => {
  assert.match(wizard, /import \{ guiFailureText \} from '\.\.\/\.\.\/lib\/plain-errors';/);
  assert.equal((wizard.match(/guiFailureText\(/g) ?? []).length, 8);
  assert.doesNotMatch(wizard, /err instanceof Error\s*\?\s*err\.message/);
  assert.match(wizard, /\{preflightError \? <p style=\{ERROR_STYLE\} role="alert">\{preflightError\}<\/p>/);
  assert.match(wizard, /\{modelsError \? <p style=\{ERROR_STYLE\} role="alert">\{modelsError\}<\/p>/);
});

test('first-run settings load failure shows a plain-language alert and a direct retry', () => {
  assert.match(wizard, /const loadSettings = useCallback\(/);
  assert.match(wizard, /setSettingsError\(guiFailureText\(err, '初期設定の状態を読み込めませんでした。/);
  assert.match(wizard, /setSettingsError\(''\)/);
  assert.equal((wizard.match(/settingsError \? \(/g) ?? []).length, 2, 'alert in both minimized bar and open wizard');
  assert.equal((wizard.match(/onClick=\{\(\) => void loadSettings\(\)\}/g) ?? []).length, 2);
  assert.match(wizard, /data-testid="rx7800xt-zero-cli-wizard-minimized"[\s\S]*?settingsError \?/);
  const settingsFallback = '初期設定の状態を読み込めませんでした。アプリが起動しているか確認してください。';
  assert.equal(guiFailureText(new TypeError('Failed to fetch'), settingsFallback), settingsFallback);
  assert.equal(guiFailureText(new Error('ERR_CONNECTION_REFUSED'), settingsFallback), settingsFallback);
  const oom = guiFailureText(new Error('HTTP 500: {"error":"server_exited (exit code 137)"}'), settingsFallback);
  assert.match(oom, /ran low on memory/);
  assert.doesNotMatch(oom, /HTTP 500|137/);
});

test('browser network errors use the plain Japanese fallback instead of TypeError text', () => {
  for (const err of [
    new TypeError('Failed to fetch'),
    new Error('NetworkError when attempting to fetch resource.'),
    new Error('Load failed'),
  ]) assert.equal(guiFailureText(err, fallback), fallback);
  assert.equal(guiFailureText('', fallback), fallback);
});

test('technical API errors become plain words while Japanese host sentences pass through', () => {
  const oom = guiFailureText(new Error('HTTP 500: {"error":"server_exited (exit code 137)"}'), fallback);
  assert.match(oom, /ran low on memory/);
  assert.doesNotMatch(oom, /HTTP 500|137/);
  const plain = 'TTM 85% の自動設定に失敗しました。';
  assert.equal(guiFailureText(plain, fallback), plain);
});
