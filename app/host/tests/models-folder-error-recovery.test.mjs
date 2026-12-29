// Models folder move errors show a plain-language sentence; raw HTTP/ENOENT text stays under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const dialog = readFileSync(new URL('../src/components/ModelsFolderDialog.tsx', import.meta.url), 'utf8');
const FALLBACK = 'The operation could not finish. Check the engine connection and try again.';

test('models folder catch blocks route through guiFailureText with a catalogued fallback', () => {
  assert.match(dialog, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.ok(dialog.includes(`const FOLDER_FAILURE_FALLBACK = '${FALLBACK}';`));
  assert.equal((dialog.match(/setError\(folderFailure\(e\)\)/g) ?? []).length, 5);
  assert.doesNotMatch(dialog, /setError\(\{ message: e instanceof Error \? e\.message : String\(e\)/);
});

test('raw technical text is preserved under Failure Details only when distinct', () => {
  assert.match(dialog, /const message = guiFailureText\(raw, FOLDER_FAILURE_FALLBACK\);/);
  assert.match(dialog, /\[message !== raw \? raw : '', bodyDetails \?\? ''\]\.filter\(Boolean\)\.join\('\\n'\)/);
  assert.match(dialog, /<div className="error-notice" role="alert">.*<details className="error-detail">/s);
});

test('browser fetch and ENOENT failures produce plain sentences', () => {
  assert.equal(guiFailureText(new Error('Failed to fetch'), FALLBACK), FALLBACK);
  assert.equal(
    guiFailureText('ENOENT: no such file or directory', FALLBACK),
    'Strata could not find a file it needs to start the engine.',
  );
  assert.equal(guiFailureText('Choose what to do with your models.', FALLBACK), 'Choose what to do with your models.');
});
