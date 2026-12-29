// Engine update dialogs, card and Settings > About show plain-language failures, with raw text under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText, plainFailureText } from '../src/lib/plain-errors.ts';

const src = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8');
const dialog = src('src/components/EngineUpdateDialog.tsx');
const card = src('src/components/EngineUpdateCard.tsx');
const settings = src('src/components/SettingsUpdates.tsx');

test('engine update dialog routes action, restart and job errors through guiFailureText', () => {
  assert.match(dialog, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.match(dialog, /const errorPlain = error \? guiFailureText\(error, updateFallback\) : ''/);
  assert.match(dialog, /const failedRestartPlain = failedRestart\?\.error \? guiFailureText\(failedRestart\.error,/);
  assert.match(dialog, /const jobErrorText = job\?\.state === 'error' \? guiFailureText\(job\.error \?\? job\.summary \?\? ''/);
  assert.match(dialog, /role="alert">\{errorPlain\}<\/p>/);
  assert.match(dialog, /<p>\{jobErrorText\}<\/p>/);
  assert.match(dialog, /<p className="small muted">\{failedRestartPlain\}<\/p>/);
  assert.doesNotMatch(dialog, /role="alert"[^>]*>\{tr\(error\)\}/);
  assert.doesNotMatch(dialog, /<p>\{tr\(job\.error \?\? job\.summary\)\}<\/p>/);
  assert.match(dialog, /\{failedRestart\.error && failedRestart\.error !== failedRestartPlain \? <details/);
});

test('engine update card and Settings > About use plain failure sentences', () => {
  assert.match(card, /setError\(guiFailureText\(e, tr\("The operation could not finish\. Check the engine connection and try again\."\)\)\)/);
  assert.match(settings, /setError\(guiFailureText\(e, tr\('The operation could not finish\. Check the engine connection and try again\.'\)\)\)/);
  assert.match(settings, /setError\(guiFailureText\(e, tr\('Could not check for updates\. Try again\.'\)\)\)/);
  assert.match(settings, /: plainFailureText\(rawFailureText\)\.message/);
  assert.match(settings, /\{rawFailureText && rawFailureText !== failureText \? <details className="native-settings-diagnostic">/);
});

test('raw installer errors become plain sentences while browser fetch failures use the screen fallback', () => {
  const fallback = 'The update could not be started.';
  assert.equal(guiFailureText('Failed to fetch', fallback), fallback);
  assert.match(guiFailureText('spawn C:/x/strata.exe ENOENT', fallback), /could not find a file/i);
  assert.match(plainFailureText('SHA256 mismatch for engine.gguf').message, /safety check/i);
});
