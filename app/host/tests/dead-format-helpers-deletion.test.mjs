// Deletion duty: superseded formatting and kept-state helpers have no consumers in the GUI.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const src = name => readFileSync(new URL(`../${name}`, import.meta.url), 'utf8');
const format = src('src/lib/format.ts');
const kept = src('src/lib/kept-state.ts');

function sources(dir) {
  const out = [];
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...sources(p));
    else if (/\.tsx?$/.test(e.name)) out.push({ path: p, text: readFileSync(p, 'utf8') });
  }
  return out;
}

test('superseded format helpers are deleted while live helpers stay', () => {
  for (const dead of ['gbShort', 'uptime', 'fitFor', 'FIT_LABEL', 'downloadMinutes', 'export type Fit']) {
    assert.doesNotMatch(format, new RegExp(`\\b${dead}\\b`), `${dead} still present`);
  }
  for (const live of ['gb', 'fileSize', 'sizeGb', 'pct', 'num', 'tps', 'clockTime', 'relTime', 'relTimeShort', 'duration', 'tokens', 'contextLabel', 'clamp', 'cx', 'formatModelName', 'userError', 'megabytes']) {
    assert.match(format, new RegExp(`export (?:const|function) ${live}\\b`), `${live} missing`);
  }
});

test('kept-state keeps only the live hook', () => {
  assert.match(kept, /export function useKept<T>/);
  assert.doesNotMatch(kept, /\bkeptValue\b|\bforgetKept\b/);
});

test('no GUI source imports the deleted helpers', () => {
  const dead = ['gbShort', 'uptime', 'fitFor', 'FIT_LABEL', 'downloadMinutes', 'keptValue', 'forgetKept'];
  for (const { path, text } of sources(new URL('../src', import.meta.url).pathname)) {
    for (const name of dead) assert.doesNotMatch(text, new RegExp(`\\b${name}\\b`), `${path} still references ${name}`);
  }
});
