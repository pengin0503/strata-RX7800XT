// Job progress announces stage changes without re-announcing per-update GB/percent/ETA numbers.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const models = readFileSync(new URL('../src/components/NativeModels.tsx', import.meta.url), 'utf8');

test('static UI audit is clean', () => {
  const res = spawnSync(process.execPath, ['scripts/audit-ui.mjs'], { cwd: root, encoding: 'utf8' });
  assert.equal(res.status, 0, res.stdout + res.stderr);
  assert.match(res.stdout, /ui audit: clean/);
});

test('NativeProgress announces only the step, not the changing numbers and ETA', () => {
  assert.match(models, /<section className="st-card native-progress" aria-live="off" data-state=\{job\.state\}>/);
  assert.match(models, /<p className="native-progress__step" role="status" aria-live="polite">\{words\}<\/p>/);
  const progressBlock = models.slice(models.indexOf('export function NativeProgress'));
  assert.match(progressBlock, /role="progressbar" aria-label=\{words\} aria-valuemin=\{0\} aria-valuemax=\{100\} aria-valuenow=\{percent \?\? undefined\}/);
});
