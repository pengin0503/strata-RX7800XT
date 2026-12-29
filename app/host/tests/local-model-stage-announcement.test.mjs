// Local model rescan, preset save and engine-switch checks announce their stage to assistive tech.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const screen = readFileSync(new URL('../src/components/NativeLocalModel.tsx', import.meta.url), 'utf8');

test('a keyed sr-only polite live region announces every silent local-model stage', () => {
  assert.match(screen, /const localStage = discovering \? 'Rescanning local models…'\s*: presetBusy \? 'Saving RX 7800 XT optimization settings…'\s*: pending && selected && !checked \? 'Checking the model file…' : '';/);
  assert.match(screen, /<span className="sr-only" role="status" aria-live="polite" key=\{localStage\}>\{localStage\}<\/span>/);
});

test('the existing preset save notice contract stays intact', () => {
  assert.match(screen, /\{presetNotice \? <p className="xs local-preset-notice" role="status">\{presetNotice\}<\/p> : null\}/);
});
