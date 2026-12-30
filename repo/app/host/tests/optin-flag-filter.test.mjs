/**
 * GUI opt-in flag search/enable-only filtering: narrow 36+ toggles without
 * touching saved or draft state, and show plain-language results in every locale.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { filterOptinSpecs } from '../src/components/rx7800xt/optin-flag-recovery.ts';

const here = dirname(fileURLToPath(import.meta.url));
const drawer = readFileSync(join(here, '../src/components/rx7800xt/Rx7800XtDrawer.tsx'), 'utf8');
const localesDir = [
  join(here, '../src/locales'),
  join(here, '../../../../app/host/src/locales'),
].find(dir => existsSync(dir));

const SPECS = Object.freeze([
  { key: 'STRATA_Q8_INPLACE', label: 'In-Place Q8_0 Packing', description: '+0 MiB VRAM in-place packing', category: 'vram', pr: 'PR #9013' },
  { key: 'STRATA_KFD_FAST_SSE', label: 'Fast SSE Escaping', description: 'ASCII-run JSON escaping', category: 'decode', pr: 'rx7800xt-opt' },
  { key: 'STRATA_KFD_FAST_UTF8', label: 'SIMD UTF-8', description: 'AVX2 UTF-8 validation', category: 'decode', pr: 'rx7800xt-opt' },
]);
const FLAGS = Object.freeze({
  STRATA_Q8_INPLACE: false,
  STRATA_KFD_FAST_SSE: true,
  STRATA_KFD_FAST_UTF8: true,
});

test('filterOptinSpecs matches key, label, description, category and PR case-insensitively', () => {
  assert.equal(filterOptinSpecs(SPECS, FLAGS).length, 3, 'empty filter keeps all specs in order');
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: '  q8_inplace  ' }).map(s => s.key), ['STRATA_Q8_INPLACE']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: 'SIMD' }).map(s => s.key), ['STRATA_KFD_FAST_UTF8']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: 'ascii-run' }).map(s => s.key), ['STRATA_KFD_FAST_SSE']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: 'VRAM' }).map(s => s.key), ['STRATA_Q8_INPLACE']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: 'decode' }).map(s => s.key), ['STRATA_KFD_FAST_SSE', 'STRATA_KFD_FAST_UTF8']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: 'PR #9013' }).map(s => s.key), ['STRATA_Q8_INPLACE']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: 'no-such-flag' }), []);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { query: null }), [...SPECS], 'non-string query is ignored');
});

test('filterOptinSpecs combines keyword and enabled-only without mutating inputs', () => {
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { onlyEnabled: true }).map(s => s.key),
    ['STRATA_KFD_FAST_SSE', 'STRATA_KFD_FAST_UTF8']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { onlyEnabled: true, query: 'fast' }).map(s => s.key),
    ['STRATA_KFD_FAST_SSE', 'STRATA_KFD_FAST_UTF8']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { onlyEnabled: true, query: 'UTF-8' }).map(s => s.key),
    ['STRATA_KFD_FAST_UTF8']);
  assert.deepEqual(filterOptinSpecs(SPECS, FLAGS, { onlyEnabled: true, query: 'q8' }), []);
  assert.equal(SPECS.length, 3, 'source spec array unchanged');
  assert.equal(FLAGS.STRATA_Q8_INPLACE, false, 'flag map unchanged');
});

test('drawer wires the filter controls, count, empty state and localized strings', () => {
  assert.match(drawer, /filterOptinSpecs,/);
  assert.match(drawer, /const \[optinFilterQuery, setOptinFilterQuery\] = useState\(''\);/);
  assert.match(drawer, /const \[optinOnlyEnabled, setOptinOnlyEnabled\] = useState\(false\);/);
  assert.match(drawer, /const visibleOptinSpecs = useMemo\(/);
  assert.match(drawer, /\{visibleOptinSpecs\.map\(\(flag\) =>/);
  assert.match(drawer, /type="search"/);
  assert.match(drawer, /type="checkbox"/);
  assert.match(drawer, /t\('optinFilterCount', \[String\(visibleOptinSpecs\.length\), String\(optinSpecs\.length\)\]\)/);
  assert.match(drawer, /\{visibleOptinSpecs\.length === 0 \? \([\s\S]*?t\('optinFilterEmpty'\)/);
});

test('every RX 7800 XT locale defines the opt-in filter strings', () => {
  const files = readdirSync(localesDir).filter(f => /^rx7800xt-[a-z]+\.json$/.test(f));
  assert.ok(files.length >= 10);
  for (const file of files) {
    const data = JSON.parse(readFileSync(join(localesDir, file), 'utf8'));
    for (const key of ['optinFilterPlaceholder', 'optinOnlyEnabled', 'optinFilterCount', 'optinFilterEmpty']) {
      assert.equal(typeof data[key], 'string', `${file} defines ${key}`);
      assert.ok(data[key].trim(), `${file} ${key} is non-empty`);
    }
    assert.match(data.optinFilterCount, /\{0\}.*\{1\}/, `${file} count uses both placeholders`);
  }
});
