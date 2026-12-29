// RX 7800 XT header pill announces health-level transitions to assistive tech without polling noise.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const pill = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtHeaderPill.tsx', import.meta.url), 'utf8');

test('health tooltip is exposed through a polite live region alongside the labelled pill button', () => {
  assert.match(pill, /<button type="button" className="telemetry__chip" title=\{tooltip\} aria-label=\{tooltip\}/);
  assert.match(pill, /<span className="sr-only" role="status" aria-live="polite">\{tooltip\}<\/span>/);
});

test('health and preset polling deduplicate identical payloads so the live region only fires on change', () => {
  assert.match(pill, /setHealth\(\(prev\) => \(sameHealth\(prev, next\) \? prev : next\)\)/);
  assert.match(pill, /setActiveOpt\(\(prev\) => \(sameOptimization\(prev, next\) \? prev : next\)\)/);
});
