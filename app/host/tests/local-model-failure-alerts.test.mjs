// One-click local model check/prepare errors announce a plain sentence; raw technical text stays under Details.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const screen = readFileSync(new URL('../src/components/NativeLocalModel.tsx', import.meta.url), 'utf8');
const FALLBACK = 'The operation could not finish. Check the engine connection and try again.';

test('local model failure sentences go through guiFailureText with the catalogued fallback', () => {
  assert.match(screen, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors';/);
  assert.ok(screen.includes(`const LOCAL_FAILURE_FALLBACK = '${FALLBACK}';`));
  assert.match(screen, /const localFailureText = \(raw: unknown\) => guiFailureText\(raw, tr\(LOCAL_FAILURE_FALLBACK\)\);/);
});

test('raw catch text stays in state for Details while a plain alert is rendered', () => {
  assert.equal((screen.match(/setError\(e instanceof Error \? e\.message : String\(e\)\)/g) ?? []).length, 3);
  assert.match(screen, /\{error \? <div className="local-failure-alert"><p className="small inline-error" role="alert">\{localFailureText\(error\)\}<\/p><LoadFailure detail=\{error\}\/><\/div> : null\}/);
  assert.match(screen, /\{active \? <NativeProgress job=\{active\}\/> : job\?\.state === 'error' \? <div className="local-failure-alert"><p className="small inline-error" role="alert">\{localFailureText\(job\.error \?\? job\.summary \?\? ''\)\}<\/p><LoadFailure detail=\{\[job\.error \?\? job\.summary, job\.details\]\.filter\(Boolean\)\.join\('\\n'\)\}\/><\/div>/);
});

test('browser fetch failures and JSON HTTP bodies become plain sentences', () => {
  assert.equal(guiFailureText(new Error('Failed to fetch'), FALLBACK), FALLBACK);
  assert.equal(guiFailureText('NetworkError when attempting to fetch resource.', FALLBACK), FALLBACK);
  assert.equal(guiFailureText('HTTP 400: {"error":"The file is incomplete."}', FALLBACK), 'The file is incomplete.');
  assert.equal(guiFailureText('Give this model a name.', FALLBACK), 'Give this model a name.');
});
