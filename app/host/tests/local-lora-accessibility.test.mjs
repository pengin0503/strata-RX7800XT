// Live LoRA intensity sliders are named for screen readers; dead chat-registration condition removed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const card = readFileSync(new URL('../src/components/GlimmerLocalCard.tsx', import.meta.url), 'utf8');

test('static UI audit is clean', () => {
  const res = spawnSync(process.execPath, ['scripts/audit-ui.mjs'], { cwd: root, encoding: 'utf8' });
  assert.equal(res.status, 0, res.stdout + res.stderr);
  assert.match(res.stdout, /ui audit: clean/);
});

test('every live LoRA range input has an accessible name and value text', () => {
  assert.match(card, /aria-label=\{`LoRA \$\{l\.path\.split\('\/'\)\.pop\(\)\} の強度`\}/);
  assert.match(card, /aria-valuetext=\{`\$\{l\.scale\.toFixed\(1\)\}×`\}/);
  const ranges = card.match(/<input\s+type="range"[\s\S]*?\/>/g) ?? [];
  assert.equal(ranges.length, 1);
  for (const r of ranges) {
    assert.match(r, /aria-label=/);
    assert.match(r, /aria-valuetext=/);
  }
});

test('chat-registration failure message no longer hides behind an always-true condition', () => {
  assert.match(card, /connectionError \|\| \(!selection && st\.lastError\)\s*\|\| '接続一覧にモデルが見つかりません。'/);
  assert.doesNotMatch(card, /\(!selection \|\| providers\)/);
});
