// One-click model switch, folder move and first-run engine download announce stage changes without tick noise.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8');
const picker = src('src/components/ChatModelPicker.tsx');
const folder = src('src/components/ModelsFolderDialog.tsx');
const firstRun = src('src/components/EngineFirstRun.tsx');

test('model version switch announces its stage beside the progress bar', () => {
  assert.match(picker, /const switchStage = status\?\.busy \? tr\(version\?\.progress\?\.stage \?\? status\.label\) : ''/);
  assert.match(picker, /<span className="sr-only" role="status" aria-live="polite" key=\{switchStage\}>\{switchStage\}<\/span>/);
});

test('model folder move announces the file being copied while GB and ETA ticks stay silent', () => {
  assert.match(folder, /const moveStage = progress \? tr\('Now copying: \{0\}, file \{1\} of \{2\}'/);
  assert.match(folder, /<span className="sr-only" role="status" aria-live="polite" key=\{moveStage\}>\{moveStage\}<\/span>/);
  assert.match(folder, /<div className="models-free__row small" aria-live="off">/);
});

test('first-run engine download announces the stage while MB and ETA ticks stay silent', () => {
  assert.match(firstRun, /const downloadStage = tr\(job\?\.summary \?\? 'Downloading the engine'\)/);
  assert.match(firstRun, /<span className="sr-only" role="status" aria-live="polite" key=\{downloadStage\}>\{downloadStage\}<\/span>/);
  assert.match(firstRun, /<p aria-live="off">\{bytes > 0/);
});

test('announcement strings are catalogued in English', () => {
  const en = JSON.parse(src('src/locales/en.json'));
  const fix = JSON.parse(src('src/locales/fix-en.json'));
  assert.ok(Object.values(en).includes('Now copying: {0}, file {1} of {2}'));
  assert.ok(Object.values(en).includes('Moving your models'));
  assert.ok(Object.values(fix).includes('Downloading the engine'));
});
