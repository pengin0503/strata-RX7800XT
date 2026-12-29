// One-click model load/unload failure alerts use plain words; raw HTTP/ENOENT text stays under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const native = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');
const FALLBACK = 'The operation could not finish. Check the engine connection and try again.';

test('model load/unload/plan errors are reduced through guiFailureText with a catalogued fallback', () => {
  assert.match(native, /import \{ guiFailureText, plainFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.ok(native.includes(`const LOAD_FAILURE_FALLBACK = '${FALLBACK}';`));
  assert.match(native, /const loadFailureText = \(raw: unknown\) => guiFailureText\(raw, LOAD_FAILURE_FALLBACK\);/);
  assert.match(native, /setError\(loadFailureText\(e\)\)/);
  assert.match(native, /setLoadedError\(loadFailureText\(e\)\)/);
  assert.match(native, /<ErrorNotice message=\{loadFailureText\(job\.error \?\? job\.summary \?\? ''\)\}/);
  assert.doesNotMatch(native, /<ErrorNotice message=\{job\.error \?\? job\.summary\}/);
});

test('dismissible alerts keep their existing wiring and job details stay under Details', () => {
  assert.match(native, /<ErrorNotice message=\{loadedError\}[^\n]*onDismiss=\{\(\) => setLoadedError\(''\)\}\/>/);
  assert.match(native, /<ErrorNotice message=\{error\} onDismiss=\{\(\) => setError\(''\)\}\/>/);
  assert.match(native, /job\.details \?\? ''\]\.filter\(Boolean\)\.join\('\\n'\) \|\| undefined/);
});

test('browser fetch and JSON HTTP bodies become plain sentences', () => {
  assert.equal(guiFailureText(new Error('Failed to fetch'), FALLBACK), FALLBACK);
  assert.equal(
    guiFailureText('HTTP 400: {"error":"The file is incomplete."}', FALLBACK),
    'The file is incomplete.',
  );
});
