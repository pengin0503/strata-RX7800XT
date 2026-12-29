// RX 7800 XT background jobs panel errors are announced in plain language, not raw fetch/API text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const panel = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtZeroCliJobsPanel.tsx', import.meta.url), 'utf8');

test('every catch and patch-validation alert reduces its cause through guiFailureText', () => {
  assert.match(panel, /import \{ guiFailureText \} from '\.\.\/\.\.\/lib\/plain-errors';/);
  assert.equal((panel.match(/guiFailureText\(/g) ?? []).length, 5);
  assert.doesNotMatch(panel, /const msg = err instanceof Error \? err\.message : String\(err\);/);
  assert.match(panel, /\{error \? \(\s*<p className="small" role="alert" aria-live="assertive"/);
});

test('network and technical errors become a plain sentence with a next step', () => {
  const fallback = '接続を確認して再試行してください。';
  assert.equal(`ジョブ一覧の取得に失敗しました。${guiFailureText(new TypeError('Failed to fetch'), fallback)}`,
    `ジョブ一覧の取得に失敗しました。${fallback}`);
  const oom = `パッチ適用処理に失敗しました。${guiFailureText(new Error('HTTP 500: {"error":"server_exited (exit code 137)"}'), fallback)}`;
  assert.match(oom, /ran low on memory/);
  assert.doesNotMatch(oom, /HTTP 500|137/);
});
