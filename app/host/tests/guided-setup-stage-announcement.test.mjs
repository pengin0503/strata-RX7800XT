// Guided setup download announces stage changes politely while percent/GB/ETA ticks stay silent.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8');
const setup = src('src/components/GuidedSetup.tsx');

test('setup download stage is announced in a polite live region keyed on the stage', () => {
  assert.match(setup, /const setupDownloadStage = preparing \? tr\(guidedStatusText\(installJob\?\.result\?\.install, progress\)\) : '';/);
  assert.match(setup, /<span className="sr-only" role="status" aria-live="polite" key=\{setupDownloadStage\}>\{setupDownloadStage\}<\/span>/);
});

test('visible stage line is unchanged while percent/GB ticks and ETA stay silent', () => {
  assert.match(setup, /<strong className="onboard-download-status">\{tr\(guidedStatusText\(installJob\?\.result\?\.install, progress\)\)\}<\/strong>/);
  assert.match(setup, /<div className="onboard-progress-meta"><span aria-live="off">/);
  assert.match(setup, /<span aria-live="off">\{eta\}/);
});

test('announced stage strings come from the existing guided status catalog', () => {
  assert.match(setup, /import \{[^}]*guidedStatusText[^}]*\} from '\.\.\/lib\/download-eta'/);
  const eta = src('src/lib/download-eta.ts');
  const en = JSON.parse(src('src/locales/en.json'));
  const fix = JSON.parse(src('src/locales/fix-en.json'));
  const values = new Set([...Object.values(en), ...Object.values(fix)]);
  for (const sentence of ['Preparing your model…', 'Downloading model files…', 'Downloading the engine for this PC…']) {
    assert.ok(eta.includes(sentence), sentence);
    assert.ok(values.has(sentence), `catalog: ${sentence}`);
  }
});
