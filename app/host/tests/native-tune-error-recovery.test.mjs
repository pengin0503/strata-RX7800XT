// Native tuning dialog and badge show plain-language failures, keeping raw text available to experts.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const src = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8');
const tune = src('src/components/NativeTune.tsx');
const badge = src('src/components/NativeTuneBadge.tsx');

test('NativeTune routes its error state through guiFailureText and preserves raw text under Details', () => {
  assert.match(tune, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.match(tune, /const tuneError = error \? guiFailureText\(error, tuneFallback\) : ''/);
  assert.match(tune, /role="alert">\{tuneError\}<\/p>/);
  assert.match(tune, /\{error && error !== tuneError \? <details className="native-settings-diagnostic">/);
  assert.doesNotMatch(tune, /role="alert">\{error\}<\/p>/);
});

test('NativeTuneBadge uses a plain alert and keeps the raw failure in its title', () => {
  assert.match(badge, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.match(badge, /const badgeError = error \? guiFailureText\(error,/);
  assert.match(badge, /<span className="inline-error" role="alert" title=\{error && error !== badgeError \? error : undefined\}> \{badgeError\}<\/span>/);
  assert.doesNotMatch(badge, /role="alert"[^>]*> \{error\}<\/span>/);
});

test('fallback copy is already catalogued in English', () => {
  const en = JSON.parse(src('src/locales/en.json'));
  assert.ok(Object.values(en).includes('The operation could not finish. Check the engine connection and try again.'));
  assert.equal(guiFailureText('Failed to fetch', 'The operation could not finish. Check the engine connection and try again.'),
    'The operation could not finish. Check the engine connection and try again.');
});
