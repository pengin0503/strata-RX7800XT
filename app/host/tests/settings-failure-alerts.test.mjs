// Settings controls show plain-language failure sentences instead of raw browser/HTTP text.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { guiFailureText } from '../src/lib/plain-errors.ts';

const read = name => readFileSync(new URL('../src/components/' + name, import.meta.url), 'utf8');
const FALLBACK = 'The operation could not finish. Check the engine connection and try again.';
const files = [
  'CompactionSetting.tsx',
  'ContextOptimizerSetting.tsx',
  'PromptCacheSpreadSetting.tsx',
  'RamReserveSetting.tsx',
  'ModelPortSetting.tsx',
  'HelperLimitSetting.tsx',
];

test('every settings control routes catch failures through guiFailureText with the catalogued fallback', () => {
  for (const name of files) {
    const src = read(name);
    assert.match(src, /import \{ guiFailureText \} from '\.\.\/lib\/plain-errors';/, name);
    assert.ok(src.includes(`const SETTINGS_FAILURE_FALLBACK = '${FALLBACK}';`), name);
    assert.match(src, /const settingFailureText = \(raw: unknown\) => guiFailureText\(raw, tr\(SETTINGS_FAILURE_FALLBACK\)\);/, name);
    assert.match(src, /set(Error|Problem)\(settingFailureText\(/, name);
    assert.doesNotMatch(src, /set(Error|Problem)\((?:e instanceof Error \? )?(?:e|error)\.message/, name + ' must not display raw error text');
  }
});

test('contextual human sentences still pass through and browser fetch failures become the fallback', () => {
  assert.equal(guiFailureText('Choose a port between 1024 and 65535, or leave it empty.', FALLBACK), 'Choose a port between 1024 and 65535, or leave it empty.');
  assert.equal(guiFailureText(new Error('Failed to fetch'), FALLBACK), FALLBACK);
  assert.equal(guiFailureText('HTTP 500: {"error":"The choice was not saved."}', FALLBACK), 'The choice was not saved.');
});
