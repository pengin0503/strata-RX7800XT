// Local model import and provider settings failures announce plain sentences; raw technical text stays under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const read = p => readFileSync(new URL('../src/components/' + p, import.meta.url), 'utf8');
const dialog = read('LocalModelImport.tsx');
const providers = read('SettingsModels.tsx');
const FALLBACK = 'The operation could not finish. Check the engine connection and try again.';

test('local model import errors go through guiFailureText with a catalogued fallback', () => {
  assert.match(dialog, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors';/);
  assert.match(dialog, /const importFailureText = \(raw: unknown\) => guiFailureText\(raw, tr\(IMPORT_FAILURE_FALLBACK\)\);/);
  assert.match(dialog, /const plainError = error \? importFailureText\(error\) : '';/);
  assert.match(dialog, /<ErrorNotice message=\{plainError\} detail=\{plainError !== error \? error : undefined\}/);
  assert.equal((dialog.match(/setError\(e instanceof Error \? e\.message : String\(e\)\)/g) ?? []).length, 3);
});

test('provider settings errors go through guiFailureText while preserving raw details', () => {
  assert.match(providers, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors';/);
  assert.match(providers, /const modelsFailureText = \(raw: unknown\) => guiFailureText\(raw, tr\(MODELS_FAILURE_FALLBACK\)\);/);
  assert.match(providers, /const plainError = error \? modelsFailureText\(error\) : '';/);
  assert.match(providers, /const errorDetail = plainError && plainError !== error \? error : undefined;/);
  assert.equal((providers.match(/<ErrorNotice message=\{plainError\} detail=\{errorDetail\}\/>/g) ?? []).length, 2);
  assert.doesNotMatch(providers, /<ErrorNotice message=\{error\}\/>/);
});

test('browser fetch failures become the catalogued sentence and known rules keep their wording', () => {
  assert.equal(guiFailureText(new Error('Failed to fetch'), FALLBACK), FALLBACK);
  assert.equal(guiFailureText('HTTP 401: {"error":"Invalid API key."}', FALLBACK), 'Invalid API key.');
});
