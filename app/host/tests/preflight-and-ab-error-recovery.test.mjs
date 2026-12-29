// One-click TTM 85% preflight fix and A/B drawer errors are announced in plain words, not raw fetch/API text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText, plainFailureText } from '../src/lib/plain-errors.ts';

const read = name => readFileSync(new URL(`../src/components/rx7800xt/${name}`, import.meta.url), 'utf8');
const preflight = read('Rx7800XtLinuxPreflightCard.tsx');
const drawer = read('Rx7800XtDrawer.tsx');

test('preflight TTM feedback reduces server and fetch failures to plain Japanese with a next step', () => {
  assert.match(preflight, /import \{ guiFailureText \} from '\.\.\/\.\.\/lib\/plain-errors';/);
  assert.match(preflight, /respMessage \|\| guiFailureText\(resp\?\.error, 'TTM 85% のGUI設定に失敗しました。接続を確認して再試行してください。'\)/);
  assert.match(preflight, /`TTM 85% のGUI設定に失敗しました。\$\{guiFailureText\(e, '接続を確認して再試行してください。'\)\}`/);
  assert.doesNotMatch(preflight, /const msg = e instanceof Error \? e\.message : String\(e\);[\s\S]{0,600}failed: \$\{msg\}/);
  assert.match(preflight, /role=\{ttmFeedback\.kind === 'error' \? 'alert' : 'status'\}/);
  assert.equal(`TTM 85% のGUI設定に失敗しました。${guiFailureText(new TypeError('Failed to fetch'), '接続を確認して再試行してください。')}`,
    'TTM 85% のGUI設定に失敗しました。接続を確認して再試行してください。');
});

test('A/B status error in the drawer goes through plainFailureText before its alert', () => {
  assert.match(drawer, /\{abStatus\?\.error \? \(\s*<p className="small inline-error" role="alert" style=\{MT10_STYLE\}>\{plainFailureText\(abStatus\.error\)\.message\}<\/p>/);
  assert.match(plainFailureText('HTTP 500: {"error":"server_exited (exit code 137)"}').message, /ran low on memory/);
});
