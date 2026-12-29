/**
 * Model picker defaults: a failed default instance must not be shown as the
 * active chat model, and installed entries without an ID must still dedupe.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { pickerEffectiveInstance, pickerNativeModels } from '../src/lib/model-picker.ts';

const picker = readFileSync(new URL('../src/components/ChatModelPicker.tsx', import.meta.url), 'utf8');

test('pickerEffectiveInstance skips errored defaults and selects a ready fallback', () => {
  const instances = [
    { id: 'broken', label: 'Broken', status: 'error' },
    { id: 'healthy', label: 'Healthy', status: 'ready' },
    { id: 'loading', label: 'Loading', status: 'loading' },
  ];
  assert.deepEqual(pickerEffectiveInstance(instances, 'broken'), { current: instances[1], defaultFailed: true });
  assert.deepEqual(pickerEffectiveInstance(instances, 'healthy'), { current: instances[1], defaultFailed: false });
  assert.deepEqual(pickerEffectiveInstance(instances, null), { current: instances[1], defaultFailed: false });
  assert.deepEqual(pickerEffectiveInstance([instances[0]], 'broken'), { current: null, defaultFailed: true });
  assert.deepEqual(pickerEffectiveInstance([instances[2]], 'loading'), { current: instances[2], defaultFailed: false });
  assert.deepEqual(pickerEffectiveInstance(undefined, 'x'), { current: null, defaultFailed: false });
});

test('pickerNativeModels dedupes installed entries that lack a model/config path', () => {
  const installed = [
    { display_name: 'My Merge', custom: true, ready: true },
    { display_name: 'my merge', custom: true, ready: true },
    { display_name: 'Other Merge', custom: true, ready: true },
    { display_name: '', ready: true },
    { display_name: '   ', ready: true },
  ];
  assert.deepEqual(pickerNativeModels(installed, []).map(m => m.display_name), ['My Merge', 'Other Merge']);
});

test('native chat picker resolves the displayed model through pickerEffectiveInstance', () => {
  assert.match(picker, /import \{ pickerEffectiveInstance,[\s\S]*\} from '\.\.\/lib\/model-picker';/);
  assert.match(picker, /const \{ current \} = pickerEffectiveInstance\(instances, native\?\.defaultId\);/);
});
