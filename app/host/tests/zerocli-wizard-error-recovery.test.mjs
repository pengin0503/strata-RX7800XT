// One-click RX 7800 XT Zero-CLI wizard alerts explain failures in plain words, never raw fetch/API text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const wizard = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtZeroCliWizard.tsx', import.meta.url), 'utf8');
const fallback = '環境チェックに接続できませんでした。アプリが起動しているか確認してください。';

test('wizard alerts route every caught and server-reported failure through guiFailureText', () => {
  assert.match(wizard, /import \{ guiFailureText \} from '\.\.\/\.\.\/lib\/plain-errors';/);
  assert.equal((wizard.match(/guiFailureText\(/g) ?? []).length, 7);
  assert.doesNotMatch(wizard, /err instanceof Error\s*\?\s*err\.message/);
  assert.match(wizard, /\{preflightError \? <p style=\{ERROR_STYLE\} role="alert">\{preflightError\}<\/p>/);
  assert.match(wizard, /\{modelsError \? <p style=\{ERROR_STYLE\} role="alert">\{modelsError\}<\/p>/);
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
