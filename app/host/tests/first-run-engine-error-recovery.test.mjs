// First-run engine download / file-import alerts show plain language, with raw text kept under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const firstRun = readFileSync(new URL('../src/components/EngineFirstRun.tsx', import.meta.url), 'utf8');

test('first-run job failure and file-import problem alerts route through guiFailureText', () => {
  assert.match(firstRun, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors'/);
  assert.match(firstRun, /const jobFailure = guiFailureText\(jobError, failureFallback\)/);
  assert.match(firstRun, /const problemFailure = guiFailureText\(problem, failureFallback\)/);
  assert.match(firstRun, /<p role="alert" className="small inline-error">\{jobFailure\}<\/p>/);
  assert.match(firstRun, /<p role="alert" className="small inline-error">\{problemFailure\}<\/p>/);
  assert.doesNotMatch(firstRun, /role="alert"[^>]*>\{job\?\.error \?\? job\?\.summary\}/);
  assert.doesNotMatch(firstRun, /role="alert"[^>]*>\{problem\}/);
});

test('raw technical text stays available under Details without duplicating the plain message', () => {
  assert.match(firstRun, /const jobRawDetails = \[job\?\.details, jobError && jobError !== jobFailure \? jobError : ''\]\.filter\(Boolean\)\.join\('\\n'\)/);
  assert.match(firstRun, /\{jobRawDetails \? <details className="error-detail">/);
  assert.match(firstRun, /\{problem !== problemFailure \? <details className="error-detail">/);
});

test('browser fetch errors and wrapped host errors become plain sentences', () => {
  const fallback = 'The engine setup could not be finished.';
  assert.equal(guiFailureText(new Error('Failed to fetch'), fallback), fallback);
  assert.notEqual(guiFailureText('HTTP 400: {"error":"ENOENT: no such file"}', fallback), 'HTTP 400: {"error":"ENOENT: no such file"}');
  assert.match(guiFailureText('out of memory', fallback), /memory/i);
});
