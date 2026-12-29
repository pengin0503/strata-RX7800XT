import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import {
  DEFAULT_CHUNK_SIZE,
  deterministicTokenize,
  toRadixUnits,
  normalizeLineEndings,
  parsePositiveInt,
  parseNonNegativeInt,
  resolveEnvFingerprintString,
  canonicalJsonStringify,
  canonicalizeValue,
  sha256Hex,
} from '../server/rx7800xt/radix-prefix-canonical.mjs';

// Independent reference segmentation of the documented grammar, used to check
// that the single-pass FNV-1a scanner agrees on every token boundary.
const TOKEN_GRAMMAR =
  /[\u3040-\u30ff\u3400-\u9fff]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u3040-\u30ff\u3400-\u9fff]+|\s+/g;
const FNV_PRIME = 0x01000193;

function referenceTokens(text) {
  const normalized = normalizeLineEndings(text);
  return (normalized.match(TOKEN_GRAMMAR) ?? []).map(segment => {
    let h = Math.imul(0x811c9dc5 ^ segment.charCodeAt(0), FNV_PRIME);
    for (let i = 1; i < segment.length; i++) {
      h = Math.imul(h ^ segment.charCodeAt(i), FNV_PRIME);
    }
    return h >>> 0;
  });
}

test('integer env parsers enforce strict lower bounds and floor fractional values', () => {
  assert.equal(parsePositiveInt('16', 1), 16);
  assert.equal(parsePositiveInt(4.9, 1), 4);
  assert.equal(parsePositiveInt('0008', 1), 8);
  for (const bad of ['0', '-1', -3, 0, NaN, Infinity, -Infinity, '', 'abc', null, undefined]) {
    assert.equal(parsePositiveInt(bad, 7), 7, `positive ${String(bad)}`);
  }
  assert.equal(parseNonNegativeInt('0', 5), 0);
  assert.equal(parseNonNegativeInt(3.8, 5), 3);
  assert.equal(parseNonNegativeInt('', 5), 0);
  assert.equal(parseNonNegativeInt(null, 5), 0);
  for (const bad of ['-1', -0.1, NaN, Infinity, 'abc', undefined]) {
    assert.equal(parseNonNegativeInt(bad, 5), 5, `non-negative ${String(bad)}`);
  }
});

test('normalizeLineEndings collapses CRLF and lone CR without touching LF', () => {
  assert.equal(DEFAULT_CHUNK_SIZE, 1);
  assert.equal(normalizeLineEndings('a\nb'), 'a\nb');
  assert.equal(normalizeLineEndings('a\r\nb\rc'), 'a\nb\nc');
  assert.equal(normalizeLineEndings(null), '');
  assert.equal(normalizeLineEndings(undefined), '');
});

test('deterministicTokenize matches exact FNV-1a segment hashes for CJK, words, punctuation and whitespace', () => {
  assert.deepEqual(deterministicTokenize(''), []);
  // 'a' is a single ASCII word: (0x811c9dc5 ^ 97) * 0x01000193 >>> 0.
  assert.deepEqual(deterministicTokenize('a'), [3826002220]);
  assert.deepEqual(deterministicTokenize('Hello, 世界!'), [
    4116459851, 688690635, 621580159, 325154089, 3380744107, 604802540,
  ]);
  // CRLF normalization means "  a\r\nb" tokenizes identically to "  a\nb".
  assert.deepEqual(deterministicTokenize('  a\r\nb'), [2982523533, 3826002220, 252472541, 3876335077]);
  assert.deepEqual(deterministicTokenize('  a\r\nb'), deterministicTokenize('  a\nb'));
  // Single-char CJK/Kana tokens vs contiguous ASCII runs and contiguous symbol runs.
  const mixed = 'foo_1\tbar\r\n日本語++-- 漢字';
  assert.deepEqual(deterministicTokenize(mixed), referenceTokens(mixed));
  // Whitespace-only text produces one whitespace token per run, never an empty list.
  assert.deepEqual(deterministicTokenize(' \t '), referenceTokens(' \t '));
});

test('toRadixUnits splits exact full chunks and preserves the partial trailing token slice', () => {
  assert.deepEqual(toRadixUnits([]), { units: [], tailTokens: [] });
  assert.deepEqual(toRadixUnits(null), { units: [], tailTokens: [] });
  const tokens = [...deterministicTokenize('foo_1\tbar\r\n日本語'), 11, 22, 33];
  assert.equal(tokens.length, 10);

  // chunkSize=1: every token is a unit, no tail.
  const singles = toRadixUnits(tokens);
  assert.equal(singles.units.length, 10);
  assert.deepEqual(singles.tailTokens, []);
  assert.deepEqual(singles.units[0], { key: tokens[0], tokenCount: 1 });
  assert.deepEqual(singles.units[9], { key: tokens[9], tokenCount: 1 });

  // chunkSize=4: 2 full hashed chunks (8 tokens) + 2 trailing tokens.
  const chunked = toRadixUnits(tokens, 4);
  const expectedKey = (start) => `c4:${createHash('sha256')
    .update(tokens.slice(start, start + 4).join(','), 'utf8')
    .digest('hex')
    .slice(0, 16)}`;
  assert.deepEqual(chunked.units, [
    { key: expectedKey(0), tokenCount: 4 },
    { key: expectedKey(4), tokenCount: 4 },
  ]);
  assert.deepEqual(chunked.tailTokens, [22, 33]);

  // Exact multiple produces no tail; oversized chunk produces no full units.
  assert.deepEqual(toRadixUnits(tokens.slice(0, 8), 4).tailTokens, []);
  assert.deepEqual(toRadixUnits(tokens, 16), { units: [], tailTokens: tokens });
  // Invalid chunk sizes fall back to 1 rather than dividing by zero or looping forever.
  for (const bad of [0, -3, NaN, Infinity, 'bad']) {
    assert.equal(toRadixUnits(tokens, bad).units.length, 10, `chunkSize=${String(bad)}`);
  }
});

test('canonicalJsonStringify sorts object keys and schema required arrays deterministically', () => {
  const a = { z: 1, a: { d: 4, b: 2 }, required: ['b', 'a'] };
  const b = { a: { b: 2, d: 4 }, required: ['a', 'b'], z: 1 };
  assert.equal(canonicalJsonStringify(a), '{"a":{"b":2,"d":4},"required":["a","b"],"z":1}');
  assert.equal(canonicalJsonStringify(a), canonicalJsonStringify(b));
  assert.equal(
    canonicalJsonStringify(a, { sortSchemaRequired: false }),
    '{"a":{"b":2,"d":4},"required":["b","a"],"z":1}',
  );
  // Non-string arrays under "required" keep their original order.
  assert.equal(canonicalJsonStringify({ required: [2, 1] }), '{"required":[2,1]}');
  assert.equal(canonicalJsonStringify({ required: ['b', 1, 'a'] }), '{"required":["b",1,"a"]}');
  // Non-finite numbers, functions, undefined and circular references are handled safely.
  assert.equal(canonicalJsonStringify({ x: NaN, y: Infinity, z: undefined, w: () => 1 }), '{"x":null,"y":null}');
  const cyclic = { a: 1 };
  cyclic.self = cyclic;
  assert.equal(canonicalJsonStringify(cyclic), '{"a":1,"self":"[Circular]"}');
  assert.deepEqual(canonicalizeValue({ n: NaN, dt: new Date('2026-01-02T03:04:05.000Z') }), {
    n: null,
    dt: '2026-01-02T03:04:05.000Z',
  });
});

test('resolveEnvFingerprintString selects named profiles or hashes canonical fingerprints', () => {
  assert.equal(resolveEnvFingerprintString(null), 'default');
  assert.equal(resolveEnvFingerprintString('   '), 'default');
  assert.equal(resolveEnvFingerprintString('  linux_rocm_headless  '), 'linux_rocm_headless');
  assert.equal(resolveEnvFingerprintString({ fingerprint: '  custom  ' }), 'custom');
  assert.equal(resolveEnvFingerprintString({ fingerprint: '  ' }), 'default');
  const fingerprint = { b: 2, a: 1 };
  assert.equal(resolveEnvFingerprintString(fingerprint), sha256Hex('{"a":1,"b":2}'));
});
