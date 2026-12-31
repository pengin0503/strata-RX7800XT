// One-click model switching and monitor error readouts show plain language and announce failures.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { plainFailureText } from '../src/lib/plain-errors.ts';

const read = name => readFileSync(new URL(`../src/components/${name}`, import.meta.url), 'utf8');

test('wrapped launcher errors are reduced to plain words before the model picker shows them', () => {
  const plain = plainFailureText('HTTP 400: {"error":"strata-glimmer-kfd exited early (137)"}');
  assert.match(plain.message, /ran low on memory/);
  assert.doesNotMatch(plain.message, /137|exited early|\{"error"/);
});

test('model picker, monitor and loaded-model errors use plain words and alert semantics', () => {
  const picker = read('ChatModelPicker.tsx');
  assert.match(picker, /import \{ plainFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.equal((picker.match(/setError\(plainFailureText\(/g) ?? []).length, 3, 'all three catch paths');
  assert.doesNotMatch(picker, /setError\(e instanceof Error \? e\.message/);
  assert.equal((picker.match(/className="small inline-error" role="alert"/g) ?? []).length, 2, 'both catch paths remain errors');
  assert.match(picker, /tooBig \? <p className="small inline-error" role="status"/, 'memory estimate is advisory, not a failed load');

  const monitor = read('NativeMonitor.tsx');
  assert.match(monitor, /className="inline-error" role="alert">\{tr\(plainFailureText\(i\.error\)\.message\)\}/);
  const models = read('NativeModels.tsx');
  assert.match(models, /className="inline-error" role="alert">\{tr\(plainFailureText\(i\.error\)\.message\)\}/);
});
