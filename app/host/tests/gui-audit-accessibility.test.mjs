// GUI environment: static UI audit gate + accessible live status / prefill progress semantics.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const read = p => readFileSync(new URL(p, import.meta.url), 'utf8');

test('static UI audit is clean (no undefined tokens, raw durations, or layout transitions)', () => {
  const res = spawnSync(process.execPath, ['scripts/audit-ui.mjs'], { cwd: root, encoding: 'utf8' });
  assert.equal(res.status, 0, res.stdout + res.stderr);
  assert.match(res.stdout, /ui audit: clean/);
});

test('prefill progress bar announces progress and animates transform, not width', () => {
  const status = read('../src/components/StatusLine.tsx');
  const css = read('../src/styles/app.css');
  assert.match(status, /className="live-prefill__bar"\s+role="progressbar"/);
  assert.match(status, /aria-valuemin=\{0\}\s+aria-valuemax=\{100\}\s+aria-valuenow=/);
  assert.match(status, /aria-hidden="true"\s+style=\{\{\s*transform: `scaleX\(/);
  assert.match(css, /\.live-prefill__bar i \{[^}]*width: 100%;[^}]*transform-origin: left;[^}]*transition: transform var\(--st-t-local\)/);
  assert.doesNotMatch(css, /transition:\s*width\s+\d+m?s/);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\) \{ \.live-prefill__bar i \{ transition: none; \} \}/);
});

test('status verb is a polite live region so phase changes are announced without per-second timer noise', () => {
  const status = read('../src/components/StatusLine.tsx');
  assert.match(status, /className="live-status__verb"\s+role="status"\s+aria-live="polite"/);
  assert.match(status, /className="live-status"[^>]*aria-live="off"/);
});

test('local-picker live readout uses a defined theme token instead of an undefined --st-ok var', () => {
  const picker = read('../src/styles/local-picker.css');
  assert.match(picker, /\.local-live \.local-line strong \{ color: var\(--st-accent-text\); \}/);
  assert.doesNotMatch(picker, /var\(--st-ok/);
});
