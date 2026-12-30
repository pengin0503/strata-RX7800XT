/**
 * GUI cancellation for the paired A/B benchmark:
 * - the drawer exposes a Cancel control and renders the canceled status as a normal state, not an error
 * - every RX 7800 XT locale carries plain-language cancel strings
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const drawer = readFileSync(join(here, '../src/components/rx7800xt/Rx7800XtDrawer.tsx'), 'utf8');
const localesDir = [
  join(here, '../src/locales'),
  join(here, '../../../../app/host/src/locales'),
].find(dir => existsSync(dir));

test('drawer exposes A/B cancellation and renders canceled status without an error alert', () => {
  assert.match(drawer, /type AbRunStatus = 'idle' \| 'running' \| 'completed' \| 'failed' \| 'canceled';/);
  assert.match(drawer, /canceled: 'abStatusCanceled'/);
  assert.match(drawer, /s === 'canceled' \|\| s === 'cancelled'\) return 'canceled';/);
  assert.match(drawer, /api\.post<OptinAbStatusResponse>\('\/api\/rx7800xt\/optin-ab\/cancel', \{\}\)/);
  assert.match(drawer, /await loadAbStatus\(\);\s*return t\('abCancelDone'\);/);
  assert.match(drawer, /\{abRunning \? \([\s\S]*?t\('abCancelBtn'\)[\s\S]*?\) : null\}/);
  assert.match(drawer, /\{abState === 'canceled' \? \([\s\S]*?role="status"[\s\S]*?t\('abCancelDone'\)[\s\S]*?\) : abStatus\?\.error \?/);
});

test('every RX 7800 XT locale defines cancel button, done notice, and canceled status', () => {
  const files = readdirSync(localesDir).filter(f => /^rx7800xt-[a-z]+\.json$/.test(f));
  assert.ok(files.length >= 10);
  for (const file of files) {
    const data = JSON.parse(readFileSync(join(localesDir, file), 'utf8'));
    for (const key of ['abCancelBtn', 'abCancelDone', 'abStatusCanceled']) {
      assert.equal(typeof data[key], 'string', `${file} defines ${key}`);
      assert.ok(data[key].trim(), `${file} ${key} is non-empty`);
    }
  }
});
