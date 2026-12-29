// Connected-tools errors in Monitor use the same announced plain language as model errors.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { plainFailureText } from '../src/lib/plain-errors.ts';

const monitor = readFileSync(new URL('../src/components/NativeMonitor.tsx', import.meta.url), 'utf8');

test('connected tools errors are announced and reduced to plain words', () => {
  assert.match(monitor, /s\.error \? <small className="inline-error" role="alert">\{tr\(plainFailureText\(s\.error\)\.message\)\}<\/small>/);
  assert.doesNotMatch(monitor, /className="inline-error">\{tr\(s\.error\)\}/);
  assert.equal((monitor.match(/role="alert"/g) ?? []).length, 2, 'instance and tool server errors (snapshot dialog has its own)');
});

test('tool-server failures become plain sentences with a next step', () => {
  const missing = plainFailureText('spawn C:/tools/mcp.exe ENOENT');
  assert.match(missing.message, /could not find a file/);
  assert.doesNotMatch(missing.message, /ENOENT|spawn C:/);
  assert.ok(missing.next, 'a concrete next step');
});
