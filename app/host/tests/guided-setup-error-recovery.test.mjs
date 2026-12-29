// Onboarding setup failures show plain language with raw text under Details, keeping storage guidance intact.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const setup = readFileSync(new URL('../src/components/GuidedSetup.tsx', import.meta.url), 'utf8');

test('OnboardingError routes non-storage failures through guiFailureText without duplicating plain text', () => {
  assert.match(setup, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.match(setup, /const plain = guiFailureText\(detail\.message, tr\("The operation could not finish\. Check the engine connection and try again\."\)\)/);
  assert.match(setup, /<ErrorNotice message=\{plain\} detail=\{plain !== detail\.message \? detail\.message : undefined\}\/>/);
  assert.match(setup, /if \(!detail\.storage\)/);
});

test('storage-specific onboarding guidance and its Choose another folder action stay intact', () => {
  assert.match(setup, /<div className="onboard-storage-error" role="alert">/);
  assert.match(setup, /<strong>\{tr\(detail\.title\)\}<\/strong><p>\{tr\(detail\.message\)\}<\/p><small>\{tr\(detail\.next\)\}<\/small>/);
});

test('browser fetch and wrapped JSON errors become plain sentences', () => {
  const fallback = 'The operation could not finish. Check the engine connection and try again.';
  assert.equal(guiFailureText('Failed to fetch', fallback), fallback);
  assert.notEqual(guiFailureText('HTTP 500: {"error":"ENOENT: no such file"}', fallback), 'HTTP 500: {"error":"ENOENT: no such file"}');
});
