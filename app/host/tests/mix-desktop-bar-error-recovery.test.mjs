// RX 7800 XT desktop bar error toasts explain failures in plain words instead of raw API/fetch text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const bar = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx', import.meta.url), 'utf8');

test('every error toast reduces its cause through guiFailureText before the alert', () => {
  assert.match(bar, /import \{ guiFailureText \} from '\.\.\/\.\.\/lib\/plain-errors';/);
  assert.equal((bar.match(/guiFailureText\(/g) ?? []).length, 7); // 1 import + 6 call sites
  assert.doesNotMatch(bar, /const msg = e instanceof Error \? e\.message : String\(e\);/);
  assert.match(bar, /role=\{toast\.kind === 'error' \? 'alert' : 'status'\}/);
});

test('known technical failures keep a plain sentence and a next step in the toast', () => {
  const fallback = '接続を確認して再試行してください。';
  const toast = `フォルダ追加に失敗しました。${guiFailureText(new TypeError('Failed to fetch'), fallback)}`;
  assert.equal(toast, `フォルダ追加に失敗しました。${fallback}`);
  const oom = `GUIジョブの開始に失敗しました。${guiFailureText(new Error('HTTP 500: {"error":"server_exited (exit code 137)"}'), fallback)}`;
  assert.match(oom, /ran low on memory/);
  assert.doesNotMatch(oom, /HTTP 500|137|Failed to fetch/);
});
