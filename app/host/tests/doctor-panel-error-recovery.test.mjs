// RX 7800 XT doctor panel shows plain-language failure banners, with raw text under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const doctor = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtZeroCliDoctorPanel.tsx', import.meta.url), 'utf8');

test('doctor report and action failures route through guiFailureText', () => {
  assert.match(doctor, /import \{ guiFailureText \} from '\.\.\/\.\.\/lib\/plain-errors'/);
  assert.equal((doctor.match(/guiFailureText\(raw, '接続を確認して再試行してください。'\)/g) ?? []).length, 2);
  assert.match(doctor, /setError\(`診断情報の取得に失敗しました。\$\{plain\}`\)/);
  assert.doesNotMatch(doctor, /診断情報の取得に失敗しました: \$\{extractErrorMessage\(err\)\}/);
  assert.doesNotMatch(doctor, /setError\(extractErrorMessage\(err\)\)/);
});

test('raw technical text stays available under Details and is cleared on retry', () => {
  assert.match(doctor, /const \[errorDetail, setErrorDetail\] = useState\(''\)/);
  assert.equal((doctor.match(/setErrorDetail\(plain !== raw \? raw : ''\)/g) ?? []).length, 2);
  assert.match(doctor, /<details className="error-detail"><summary className="small">詳細<\/summary><pre className="small muted">\{errorDetail\}<\/pre><\/details>/);
  assert.equal((doctor.match(/setErrorDetail\(''\);/g) ?? []).length, 2);
});

test('browser fetch failures become the Japanese next-step sentence', () => {
  assert.equal(guiFailureText(new Error('Failed to fetch'), '接続を確認して再試行してください。'), '接続を確認して再試行してください。');
});
