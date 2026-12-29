// Saved-settings feedback uses a defined theme token and announces the save to assistive tech.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const read = p => readFileSync(new URL(p, import.meta.url), 'utf8');

test('static UI audit stays clean after moving the preset notice into the stylesheet', () => {
  const res = spawnSync(process.execPath, ['scripts/audit-ui.mjs'], { cwd: root, encoding: 'utf8' });
  assert.equal(res.status, 0, res.stdout + res.stderr);
  assert.match(res.stdout, /ui audit: clean/);
});

test('RX 7800 XT optimization save notice uses a theme-aware token and is announced', () => {
  const model = read('../src/components/NativeLocalModel.tsx');
  assert.match(model, /\{presetNotice \? <p className="xs local-preset-notice" role="status">\{presetNotice\}<\/p> : null\}/);
  assert.doesNotMatch(model, /var\(--st-ok/);
  const css = read('../src/styles/local-picker.css');
  assert.match(css, /\.local-preset-notice \{ margin: 0; color: var\(--st-accent-text\); \}/);
});

test('no component or stylesheet references the undefined --st-ok token', () => {
  const files = readdirSync(new URL('../src', import.meta.url), { recursive: true });
  for (const file of files) {
    if (typeof file !== 'string' || !/\.(tsx?|css)$/.test(file)) continue;
    assert.doesNotMatch(read('../src/' + file), /var\(--st-ok\b/, `${file} must not use undefined --st-ok`);
  }
});
