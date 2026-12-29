// One-click RX 7800 XT drawer actions explain failures in plain words instead of raw API text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { plainFailureText } from '../src/lib/plain-errors.ts';

const drawer = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtDrawer.tsx', import.meta.url), 'utf8');

test('drawer action failures go through plainFailureText before the alert', () => {
  assert.match(drawer, /import \{ plainFailureText \} from '\.\.\/\.\.\/lib\/plain-errors';/);
  assert.match(drawer, /setError\(plainFailureText\(e instanceof Error \? e\.message : String\(e\)\)\.message\)/);
  assert.match(drawer, /\{error \? <p className="small inline-error" role="alert"/);
});

test('plain Japanese host errors pass through unchanged while technical errors become plain words', () => {
  assert.equal(plainFailureText('RX 7800 XT のプロファイルが見つかりません。').message,
    'RX 7800 XT のプロファイルが見つかりません。');
  const oom = plainFailureText('HTTP 500: {"error":"server_exited (exit code 137)"}');
  assert.match(oom.message, /ran low on memory/);
  assert.doesNotMatch(oom.message, /HTTP 500|137/);
  assert.ok(oom.next, 'a concrete next step');
});
