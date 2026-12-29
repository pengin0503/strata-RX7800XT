// Deletion duty: qwen4.ts keeps only the composer's live exports; dead backend/fit crutches are gone.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { QWEN4_EFFORT_MENU, QWEN4_DEFAULT_EFFORT_MENU, isQwen4Model } from '../src/lib/qwen4.ts';

const lib = readFileSync(new URL('../src/lib/qwen4.ts', import.meta.url), 'utf8');
const composer = readFileSync(new URL('../src/components/ComposerControls.tsx', import.meta.url), 'utf8');

test('composer imports from qwen4.ts resolve to the surviving runtime exports', () => {
  assert.deepEqual(QWEN4_EFFORT_MENU, ['Off', 'Low', 'High', 'X-High']);
  assert.equal(QWEN4_DEFAULT_EFFORT_MENU, 'High');
  assert.equal(isQwen4Model('qwen4exp_q4_lite', null), true);
  assert.equal(isQwen4Model(null, 'qwen4-35b-a3b-ud-q4_k_xl'), true);
  assert.equal(isQwen4Model('other', 'other'), false);
  assert.match(composer, /import \{ QWEN4_EFFORT_MENU, QWEN4_DEFAULT_EFFORT_MENU, isQwen4Model \} from '\.\.\/lib\/qwen4';/);
});

test('dead cross-backend fit tables and switches are deleted, not exported', () => {
  assert.equal((lib.match(/^export /gm) ?? []).length, 3);
  for (const dead of ['QWEN4_LOOP_READY', 'QWEN4_STRATA_SYCL_READY', 'QWEN4_KV_BACKEND_CHOICES', 'QWEN4_PARALLEL_CHOICES', 'QWEN4_ON_MAIN_SWITCH', 'Metal', 'SYCL'])
    assert.doesNotMatch(lib, new RegExp(dead));
});
