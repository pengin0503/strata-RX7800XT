// One-click engine connection, job cancellation and model-switch dialogs announce plain-language failures.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { plainFailureText } from '../src/lib/plain-errors.ts';

const native = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
const picker = readFileSync(new URL('../src/components/ChatModelPicker.tsx', import.meta.url), 'utf8');

test('engine connection error and stop failure are plain words with a live alert role', () => {
  assert.match(native, /\{tr\(native\?\.error \? <p className="small inline-error" role="alert">\{tr\(plainFailureText\(native\.error\)\.message\)\}<\/p> : null\)\}/);
  assert.match(native, /setError\(plainFailureText\(e instanceof Error \? e\.message : String\(e\)\)\.message\)/);
  const oom = plainFailureText('server_exited (exit code 137)').message;
  assert.match(oom, /ran low on memory/);
  assert.doesNotMatch(oom, /137/);
});

test('model-switch dialog memory and lifecycle warnings are announced', () => {
  assert.match(picker, /\{tr\(tooBig \? <p className="small inline-error" role="alert">/);
  assert.match(picker, /\{tr\(!lifecycle\.allowed \? <p className="small muted" role="status">/);
});
