// Reloading Zero-CLI onboarding settings must resync the autostart checkbox to
// the server's value (including false), never leaving a stale checked box.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const wizard = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtZeroCliWizard.tsx', import.meta.url), 'utf8');

test('settings reload always syncs autostart checkbox to the server value', () => {
  const loadBlock = /const loadSettings = useCallback\(([\s\S]*?)\n\s*\},\s*\[settingsEndpoint, forceOpen\],/.exec(wizard);
  assert.ok(loadBlock, 'loadSettings callback found');
  assert.match(loadBlock[1], /setAutostartChecked\(data\.autostartEnabled === true\)/);
  assert.doesNotMatch(loadBlock[1], /if \(data\.autostartEnabled === true\)\s*\{\s*setAutostartChecked\(true\)/);
});
