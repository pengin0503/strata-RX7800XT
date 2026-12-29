// Settings engine/storage/tools failures show plain sentences; raw HTTP/ENOENT text stays under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const read = name => readFileSync(new URL(`../src/components/${name}.tsx`, import.meta.url), 'utf8');
const engine = read('SettingsEngine'), storage = read('SettingsStorage'), tools = read('SettingsTools');
const FALLBACK = 'The operation could not finish. Check the engine connection and try again.';

test('engine switch and delete failures route through guiFailureText with raw details', () => {
  assert.match(engine, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.ok(engine.includes(`const SETTINGS_FAILURE_FALLBACK = '${FALLBACK}';`));
  assert.match(engine, /const message = guiFailureText\(raw, SETTINGS_FAILURE_FALLBACK\);/);
  assert.match(engine, /setError\(settingsFailure\(e\)\)/);
  assert.doesNotMatch(engine, /setError\(\{ message: e instanceof Error \? e\.message : String\(e\)/);
});

test('storage directory and version deletion alerts route through guiFailureText', () => {
  assert.match(storage, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.equal((storage.match(/<ErrorNotice message=\{settingsFailureText\(/g) ?? []).length, 2);
  assert.doesNotMatch(storage, /<ErrorNotice message=\{directoryError\}\/>/);
  assert.doesNotMatch(storage, /<ErrorNotice message=\{error\}\/>/);
});

test('tools list, save and form failures route through guiFailureText', () => {
  assert.match(tools, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.equal((tools.match(/<ErrorNotice message=\{tr\(settingsFailureText\(error\)\)\}/g) ?? []).length, 2);
  assert.match(tools, /role="alert">\{tr\(settingsFailureText\(formError\)\)\}<\/p>/);
  assert.equal(guiFailureText(new Error('Failed to fetch'), FALLBACK), FALLBACK);
  assert.equal(guiFailureText('Give the tool a short name: letters, numbers, spaces or hyphens.', FALLBACK),
    'Give the tool a short name: letters, numbers, spaces or hyphens.');
});
