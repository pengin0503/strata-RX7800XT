/**
 * Opt-in panel error recovery: keep the last known spec set and unsaved draft
 * coherent when /api/rx7800xt/optin-flags fails, and offer a plain-language retry.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
  deriveFallbackOptinPresets,
  FALLBACK_OPTIN_SPECS,
  flagsEqual,
  isFlagTruthy,
  liveAbortSignal,
  normalizeOptinFlags,
  parseOptinSpecs,
  preserveOptinDraft,
  recoverOptinFlagSpecs,
  resolveOptinSpecPayload,
  serializeOptinFlags,
} from '../src/components/rx7800xt/optin-flag-recovery.ts';

const drawer = readFileSync(new URL('../src/components/rx7800xt/Rx7800XtDrawer.tsx', import.meta.url), 'utf8');

const SERVER_SPECS = [
  ...FALLBACK_OPTIN_SPECS,
  { key: 'STRATA_KFD_GGUF_PREFETCH', description: 'Prefetch GGUF' },
  { key: 'STRATA_KFD_DROP_GGUF_CACHE', description: 'Release GGUF cache' },
];

test('parseOptinSpecs ignores malformed entries and returns null when the spec list is unusable', () => {
  assert.equal(parseOptinSpecs(null), null);
  assert.equal(parseOptinSpecs({ specs: SERVER_SPECS }), null);
  assert.equal(parseOptinSpecs([]), null);
  assert.equal(parseOptinSpecs([{ key: '' }, null, 42]), null);
  assert.deepEqual(parseOptinSpecs([{ key: ' STRATA_A ', label: 'A' }, { key: 'STRATA_B' }]).map(s => s.key),
    [' STRATA_A ', 'STRATA_B']);
  assert.equal(parseOptinSpecs(SERVER_SPECS).length, SERVER_SPECS.length);
  assert.deepEqual(
    parseOptinSpecs([{ key: 'STRATA_A', label: 'first' }, { key: 'STRATA_A', label: 'duplicate' }, { key: 'STRATA_B' }]),
    [{ key: 'STRATA_A', label: 'first' }, { key: 'STRATA_B' }],
    'duplicate spec keys keep the first entry so serialization cannot collide');
});

test('recoverOptinFlagSpecs keeps the last known spec set on a failed refresh', () => {
  assert.deepEqual(recoverOptinFlagSpecs(null).map(s => s.key), FALLBACK_OPTIN_SPECS.map(s => s.key));
  assert.deepEqual(recoverOptinFlagSpecs([]).map(s => s.key), FALLBACK_OPTIN_SPECS.map(s => s.key));
  assert.deepEqual(recoverOptinFlagSpecs(SERVER_SPECS), SERVER_SPECS);
});

test('resolveOptinSpecPayload flags unusable spec payloads instead of silently shrinking', () => {
  assert.deepEqual(resolveOptinSpecPayload(SERVER_SPECS, FALLBACK_OPTIN_SPECS),
    { specs: SERVER_SPECS, usable: true });
  for (const bad of [null, undefined, { specs: SERVER_SPECS }, [], [{ key: '' }, null]]) {
    assert.deepEqual(resolveOptinSpecPayload(bad, SERVER_SPECS),
      { specs: SERVER_SPECS, usable: false });
  }
  assert.deepEqual(resolveOptinSpecPayload([], null),
    { specs: FALLBACK_OPTIN_SPECS, usable: false });
});

test('resolveOptinSpecPayload rejects a degraded subset of the last known specs', () => {
  assert.deepEqual(resolveOptinSpecPayload(FALLBACK_OPTIN_SPECS, SERVER_SPECS),
    { specs: SERVER_SPECS, usable: false });
  assert.deepEqual(
    resolveOptinSpecPayload(SERVER_SPECS.slice(0, -1), SERVER_SPECS),
    { specs: SERVER_SPECS, usable: false },
    'one missing toggle from a successful response must not drop stored/draft flag keys');
  assert.deepEqual(
    resolveOptinSpecPayload([...SERVER_SPECS, { key: 'STRATA_A_NEW' }], SERVER_SPECS).usable,
    true,
    'a superset response from the server is accepted');
  assert.deepEqual(
    resolveOptinSpecPayload([{ key: 'STRATA_RENAMED' }], SERVER_SPECS),
    { specs: [{ key: 'STRATA_RENAMED' }], usable: true },
    'a distinct replacement spec set is not a degraded subset');

  // Recovering from the degraded subset keeps every previously known key serializable.
  const { specs } = resolveOptinSpecPayload(FALLBACK_OPTIN_SPECS, SERVER_SPECS);
  const draft = normalizeOptinFlags({ STRATA_KFD_DROP_GGUF_CACHE: true }, specs);
  assert.equal(Object.keys(serializeOptinFlags(draft, specs)).length, SERVER_SPECS.length);
  assert.equal(serializeOptinFlags(draft, specs).STRATA_KFD_DROP_GGUF_CACHE, '1');
});

test('resolveOptinSpecPayload rejects partial drops even when unknown specs pad the list', () => {
  const degradedSameLength = [
    ...SERVER_SPECS.slice(0, -1),
    { key: 'STRATA_UNKNOWN_PADDED' },
  ];
  const degradedLonger = [
    ...SERVER_SPECS.slice(0, -1),
    { key: 'STRATA_UNKNOWN_PADDED' },
    { key: 'STRATA_UNKNOWN_EXTRA' },
  ];
  for (const candidate of [degradedSameLength, degradedLonger]) {
    assert.deepEqual(
      resolveOptinSpecPayload(candidate, SERVER_SPECS),
      { specs: SERVER_SPECS, usable: false },
      'added unknown keys must not mask a dropped previously-known toggle');
    const { specs } = resolveOptinSpecPayload(candidate, SERVER_SPECS);
    assert.equal(Object.keys(serializeOptinFlags(normalizeOptinFlags({}, specs), specs)).length,
      SERVER_SPECS.length);
  }
  assert.deepEqual(
    resolveOptinSpecPayload([...SERVER_SPECS].reverse(), SERVER_SPECS),
    { specs: [...SERVER_SPECS].reverse(), usable: true },
    'reordering the full known set is a usable response');
  assert.equal(
    resolveOptinSpecPayload([{ key: 'STRATA_RENAMED_A' }, { key: 'STRATA_RENAMED_B' }], SERVER_SPECS).usable,
    true,
    'a zero-overlap replacement spec set is not a partially degraded response');
});

test('fallback presets match every recovered spec and the server preset policy', () => {
  const presets = deriveFallbackOptinPresets(SERVER_SPECS);
  assert.deepEqual(Object.keys(presets).sort(), ['max_experimental', 'safe_default', 'vram_saver']);
  for (const name of Object.keys(presets)) {
    assert.deepEqual(Object.keys(presets[name]).sort(), SERVER_SPECS.map(s => s.key).sort());
  }
  for (const spec of SERVER_SPECS) {
    assert.equal(presets.safe_default[spec.key], '0');
    assert.equal(presets.max_experimental[spec.key], '1');
    assert.equal(presets.vram_saver[spec.key], spec.key === 'STRATA_Q8_INPLACE' ? '1' : '0');
  }
});

test('normalizing saved and draft flags against recovered specs preserves unsaved edits without shrinking', () => {
  const saved = normalizeOptinFlags({ STRATA_KFD_DROP_GGUF_CACHE: '1', STRATA_Q8_INPLACE: '0' }, SERVER_SPECS);
  const draft = { ...saved, STRATA_KFD_DROP_GGUF_CACHE: false, STRATA_Q8_INPLACE: true };
  const specs = recoverOptinFlagSpecs(SERVER_SPECS);

  assert.equal(Object.keys(normalizeOptinFlags(draft, specs)).length, SERVER_SPECS.length);
  assert.equal(flagsEqual(draft, saved, specs), false, 'unsaved change stays visible');
  assert.deepEqual(serializeOptinFlags(draft, specs), {
    STRATA_Q8_INPLACE: '1',
    STRATA_HIP_MMVQ_IL: '0',
    STRATA_HIP_MMVQ_IL_RDNA3: '0',
    STRATA_HIP_BF16_SHORT_W32: '0',
    STRATA_PCIE_FAST_LINK: '0',
    STRATA_KFD_GGUF_PREFETCH: '0',
    STRATA_KFD_DROP_GGUF_CACHE: '0',
  });
  assert.deepEqual(serializeOptinFlags(saved, specs), {
    STRATA_Q8_INPLACE: '0',
    STRATA_HIP_MMVQ_IL: '0',
    STRATA_HIP_MMVQ_IL_RDNA3: '0',
    STRATA_HIP_BF16_SHORT_W32: '0',
    STRATA_PCIE_FAST_LINK: '0',
    STRATA_KFD_GGUF_PREFETCH: '0',
    STRATA_KFD_DROP_GGUF_CACHE: '1',
  });
  assert.equal(isFlagTruthy('yes'), true);
  assert.equal(isFlagTruthy('off'), false);
});

test('preserveOptinDraft keeps unsaved edits across a refresh and adopts untouched server values', () => {
  const saved = normalizeOptinFlags({ STRATA_Q8_INPLACE: '0', STRATA_KFD_GGUF_PREFETCH: '0' }, SERVER_SPECS);
  const draft = { ...saved, STRATA_Q8_INPLACE: true };
  const nextSaved = normalizeOptinFlags({ STRATA_Q8_INPLACE: '0', STRATA_KFD_GGUF_PREFETCH: '1' }, SERVER_SPECS);
  const rebased = preserveOptinDraft(draft, saved, nextSaved, SERVER_SPECS);

  assert.equal(rebased.STRATA_Q8_INPLACE, true, 'unsaved toggle survives refresh');
  assert.equal(rebased.STRATA_KFD_GGUF_PREFETCH, true, 'untouched toggle follows server');
  assert.equal(Object.keys(rebased).length, SERVER_SPECS.length);
  assert.equal(flagsEqual(rebased, nextSaved, SERVER_SPECS), false, 'dirty state stays visible');

  const clean = preserveOptinDraft(saved, saved, nextSaved, SERVER_SPECS);
  assert.deepEqual(clean, nextSaved, 'a clean draft matches the refreshed saved flags');
});

test('drawer wires recovery helper, plain-language alert, retry, and signaled refreshes', () => {
  assert.match(drawer, /preserveOptinDraft\(/);
  assert.match(drawer, /setDraftOptinFlagsNow\(nextDraft\)/);
  assert.match(drawer, /from '\.\/optin-flag-recovery';/);
  assert.match(drawer, /recoverOptinFlagSpecs\(lastOptinSpecsRef\.current\)/);
  assert.match(drawer, /resolveOptinSpecPayload\(parsed\?\.specs, lastOptinSpecsRef\.current\)/);
  assert.match(drawer, /if \(!usable\) \{\s*recover\(\);\s*return;/);
  assert.match(drawer, /deriveFallbackOptinPresets\(optinSpecs\)/);
  assert.doesNotMatch(drawer, /OPTIN_PRESETS_FALLBACK/);
  assert.match(drawer, /setOptinLoadError\(plainFailureText\(/);
  assert.match(drawer, /\{optinLoadError \? \([\s\S]*?role="alert"[\s\S]*?void loadOptinFlags\(\)/);
  assert.match(drawer, /void loadBootCheck\(ac\.signal\);\s*void loadUltraTelemetry\(ac\.signal\);\s*void loadGovernorStatus\(ac\.signal\);/);
  assert.match(drawer, /liveAbortSignal\(refreshAbortRef\.current\?\.signal\)/);
  assert.match(drawer, /refreshAbortRef\.current = ac;/);
  assert.match(drawer, /refreshAbortRef\.current\?\.abort\(\);\s*refreshAbortRef\.current = null;/);
  assert.equal((drawer.match(/liveAbortSignal\(refreshAbortRef\.current\?\.signal\)/g) || []).length, 3,
    'every loader drops an already-aborted refresh signal');
});

test('liveAbortSignal drops an aborted refresh controller but keeps a live one', () => {
  assert.equal(liveAbortSignal(undefined), undefined);
  assert.equal(liveAbortSignal(null), undefined);

  const aborted = new AbortController();
  aborted.abort();
  assert.equal(liveAbortSignal(aborted.signal), undefined,
    'explicit retry/apply must fetch fresh instead of reusing an aborted refresh');

  const live = new AbortController();
  assert.equal(liveAbortSignal(live.signal), live.signal,
    'an active refresh stays cancellable');
  live.abort();
  assert.equal(liveAbortSignal(live.signal), undefined);
});
