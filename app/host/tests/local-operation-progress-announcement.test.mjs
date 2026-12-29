// One-click local load announces its model and phase without per-second elapsed tick noise.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { operationLabels } from '../src/lib/local-launch.ts';

const card = readFileSync(new URL('../src/components/GlimmerLocalCard.tsx', import.meta.url), 'utf8');

test('operation step is a polite live region carrying the phase, while elapsed ticks stay silent', () => {
  assert.match(card, /<p className="native-progress__step" role="status" aria-live="polite" title=\{operation\.modelPath\}>\{operation\.modelPath\.split\('\/'\)\.pop\(\)\}<span className="sr-only">\{phase \? ` · \$\{phase\}` : ''\}<\/span><\/p>/);
  assert.match(card, /<p className="native-progress__numbers" aria-live="off">\{phase\} · \{elapsed\} 秒経過<\/p>/);
  assert.match(card, /const phase = operation\?\.phase === 'connecting' \? 'チャットの接続を確認中' : operation \? operationLabels\[operation\.phase\] : undefined;/);
});

test('every operation phase shown in the live label has a plain Japanese label', () => {
  assert.deepEqual(Object.keys(operationLabels).sort(), ['cancelling', 'checking', 'loading', 'releasing', 'stopping']);
  for (const label of Object.values(operationLabels)) assert.match(label, /\S/);
});
