import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  spliceReTokenizedPrefix,
  createRadixPrefixCache,
} from '../server/rx7800xt/radix-prefix-cache.mjs';

const VOCAB = new Map([
  [1, 'sys'],
  [2, ': '],
  [3, 'chunk'],
  [4, 'Z'],
  [5, 'Near'],
  [6, 'ZN'],
  [7, 'ear'],
  [8, ' is'],
  [9, ' ready'],
  [10, ' next'],
  [11, ' turn'],
  [12, '\n'],
  [13, '\n\n'],
  [14, 'user:'],
  [15, ' hi'],
  [20, '<'],
  [21, 'tool_call>'],
  [22, '<tool_call>'], // special USER_DEFINED token
  [23, '</think>'],    // special USER_DEFINED token
  [24, ' done'],
  [30, Buffer.from([0xe3, 0x81])], // first 2 bytes of 'あ' (U+3042)
  [31, Buffer.from([0x82])],       // last 1 byte of 'あ'
  [32, Buffer.from([0xe3])],       // first 1 byte of 'あ'
  [33, Buffer.from([0x81, 0x82])], // last 2 bytes of 'あ'
  [34, 'です'],
  [40, ''], // empty piece
  [50, 'foo'],
  [51, 'barbaz'],
  [52, 'foob'],
  [53, 'arQUX'],
]);

const SPECIAL_IDS = new Set([22, 23]);
const decodeToken = (id) => (VOCAB.has(id) ? VOCAB.get(id) : null);

describe('spliceReTokenizedPrefix (PR #512 server-text-reuse port)', () => {
  it('splices cached tokens across a BPE boundary split shift and preserves new tail', () => {
    // Cached: ["sys", ": ", "chunk", "Z", "Near", " is", " ready"]
    const cached = [1, 2, 3, 4, 5, 8, 9];
    // Incoming: ["sys", ": ", "chunk", "ZN", "ear", " is", " ready", " next", " turn"]
    const incoming = [1, 2, 3, 6, 7, 8, 9, 10, 11];

    const res = spliceReTokenizedPrefix(cached, incoming, { decodeToken });
    assert.equal(res.spliced, true);
    assert.equal(res.reason, 'spliced');
    assert.equal(res.originalPrefixLen, 3);
    assert.equal(res.splicedPrefixLen, 7);
    assert.equal(res.incomingResumeIndex, 7);
    assert.equal(res.reusedTokens, 4);
    assert.deepEqual(res.tokens, [1, 2, 3, 4, 5, 8, 9, 10, 11]);
    // Decoded UTF-8 bytes must be 100% identical to incoming
    const decodedIncoming = Buffer.concat(incoming.map((t) => Buffer.from(decodeToken(t))));
    const decodedSpliced = Buffer.concat(res.tokens.map((t) => Buffer.from(decodeToken(t))));
    assert.equal(decodedSpliced.equals(decodedIncoming), true);
  });

  it('recovers trailing turn-boundary whitespace re-tokenization (\\n+\\n vs \\n\\n)', () => {
    const cached = [1, 2, 3, 12, 12];
    const incoming = [1, 2, 3, 13, 14, 15];

    const res = spliceReTokenizedPrefix(cached, incoming, { decodeToken });
    assert.equal(res.spliced, true);
    assert.equal(res.originalPrefixLen, 3);
    assert.equal(res.splicedPrefixLen, 5);
    assert.equal(res.incomingResumeIndex, 4);
    assert.equal(res.reusedTokens, 2);
    assert.deepEqual(res.tokens, [1, 2, 3, 12, 12, 14, 15]);
  });

  it('handles multi-byte UTF-8 characters split across different byte pieces', () => {
    // 'あ' (E3 81 82) split as [E3 81]+[82] in cached vs [E3]+[81 82] in incoming
    const cached = [1, 30, 31, 34];
    const incoming = [1, 32, 33, 34, 10];

    const res = spliceReTokenizedPrefix(cached, incoming, { decodeToken });
    assert.equal(res.spliced, true);
    assert.equal(res.originalPrefixLen, 1);
    assert.equal(res.splicedPrefixLen, 4);
    assert.equal(res.reusedTokens, 3);
    assert.deepEqual(res.tokens, [1, 30, 31, 34, 10]);
  });

  it('blocks splice when cached plain-text spells a special token in incoming (gate 71 guard)', () => {
    // Cached has plain text "<" + "tool_call>", incoming has special token <tool_call> (22)
    const cached = [1, 20, 21, 24];
    const incoming = [1, 22, 24, 10];

    const res = spliceReTokenizedPrefix(cached, incoming, {
      decodeToken,
      specialTokens: SPECIAL_IDS,
    });
    assert.equal(res.spliced, false);
    assert.equal(res.reason, 'no_aligned_boundary');
    assert.deepEqual(res.tokens, incoming);
  });

  it('blocks splice when cached special token matches plain-text spelling in incoming', () => {
    const cached = [1, 22, 24];
    const incoming = [1, 20, 21, 24, 10];

    const res = spliceReTokenizedPrefix(cached, incoming, {
      decodeToken,
      isSpecialToken: (t) => SPECIAL_IDS.has(t),
    });
    assert.equal(res.spliced, false);
    assert.deepEqual(res.tokens, incoming);
  });

  it('allows splice across matching special token IDs at identical byte offsets', () => {
    // BPE split before matching special token 23 ("</think>")
    const cached = [1, 4, 5, 23, 24];
    const incoming = [1, 6, 7, 23, 24, 10];

    const res = spliceReTokenizedPrefix(cached, incoming, {
      decodeToken,
      specialTokens: SPECIAL_IDS,
    });
    assert.equal(res.spliced, true);
    assert.equal(res.splicedPrefixLen, 5);
    assert.deepEqual(res.tokens, [1, 4, 5, 23, 24, 10]);
  });

  it('preserves media tokens inside common prefix [0, p) and aborts if media appears after p', () => {
    // Media placeholder (-1) inside common prefix [0, 2) -> safe to splice text tail
    const cachedSafe = [1, -1, 4, 5, 8];
    const incomingSafe = [1, -1, 6, 7, 8, 10];
    const okRes = spliceReTokenizedPrefix(cachedSafe, incomingSafe, { decodeToken });
    assert.equal(okRes.spliced, true);
    assert.deepEqual(okRes.tokens, [1, -1, 4, 5, 8, 10]);

    // Media placeholder after common prefix -> must abort cleanly
    const cachedMediaAfter = [1, 4, 5, -1, 8];
    const incomingMediaAfter = [1, 6, 7, 8, 10];
    const abortRes1 = spliceReTokenizedPrefix(cachedMediaAfter, incomingMediaAfter, { decodeToken });
    assert.equal(abortRes1.spliced, false);
    assert.equal(abortRes1.reason, 'media_after_prefix');

    const abortRes2 = spliceReTokenizedPrefix([1, 4, 5, 8], [1, 6, 7, null, 8], { decodeToken });
    assert.equal(abortRes2.spliced, false);
    assert.equal(abortRes2.reason, 'media_after_prefix');
  });

  it('handles invalid / undecodable tokens gracefully without throwing (gate 71 regression)', () => {
    const throwingDecode = (id) => {
      if (id === 999999999) throw new RangeError('token id out of vocab range');
      return decodeToken(id);
    };
    const res = spliceReTokenizedPrefix([1, 4, 5], [1, 999999999, 7], {
      decodeToken: throwingDecode,
    });
    assert.equal(res.spliced, false);
    assert.equal(res.reason, 'undecodable_token');
    assert.deepEqual(res.tokens, [1, 999999999, 7]);
  });

  it('returns unspliced when bytes diverge before reaching an incoming token boundary', () => {
    // "foo"+"barbaz" vs "foob"+"arQUX" -> diverges at 'b' vs 'Q', never reaches boundary after "arQUX"
    const res = spliceReTokenizedPrefix([1, 50, 51], [1, 52, 53], { decodeToken });
    assert.equal(res.spliced, false);
    assert.equal(res.reason, 'no_aligned_boundary');
    assert.deepEqual(res.tokens, [1, 52, 53]);
  });

  it('stops walking on empty cached pieces and honors enabled=false', () => {
    const emptyRes = spliceReTokenizedPrefix([1, 40, 4, 5], [1, 6, 7], { decodeToken });
    assert.equal(emptyRes.spliced, false);

    const disabledRes = spliceReTokenizedPrefix([1, 4, 5], [1, 6, 7, 10], {
      decodeToken,
      enabled: false,
    });
    assert.equal(disabledRes.spliced, false);
    assert.equal(disabledRes.reason, 'disabled');
  });
});

describe('RadixPrefixCache end-to-end cached-token splice integration', () => {
  it('avoids KV prefix cache bust on re-tokenized re-sent turn and records telemetry', () => {
    const cache = createRadixPrefixCache({
      decodeToken,
      specialTokens: SPECIAL_IDS,
      enableTextReuse: true,
    });

    // Turn 1: caches 7 tokens ending with sampled split "Z"+"Near"
    const t1 = cache.prepareRequest(
      'sess-agent',
      { systemPrompt: 'You are helpful.', messages: [{ role: 'user', content: 'hi' }] },
      { prefixTokens: [1, 2, 3, 4, 5, 8, 9] },
    );
    assert.equal(t1.lcp.matchedTokens, 0);
    assert.equal(t1.cacheBusted, false);

    // Turn 2: client re-sends Turn 1 text -> canonical tokenizer emits "ZN"+"ear" + new tail [10, 11]
    const t2 = cache.prepareRequest(
      'sess-agent',
      {
        systemPrompt: 'You are helpful.',
        messages: [
          { role: 'user', content: 'hi' },
          { role: 'assistant', content: 'chunkZNear is ready' },
          { role: 'user', content: 'next turn' },
        ],
      },
      { prefixTokens: [1, 2, 3, 6, 7, 8, 9, 10, 11] },
    );
    assert.equal(t2.textReuse?.spliced, true);
    assert.equal(t2.textReuse?.reusedTokens, 4);
    assert.equal(t2.lcp.matchedTokens, 7);
    assert.equal(t2.cacheBusted, false);
    assert.deepEqual(t2.tokens, [1, 2, 3, 4, 5, 8, 9, 10, 11]);

    const metrics = cache.getMetrics();
    assert.equal(metrics.textReuseSpliceCount, 1);
    assert.equal(metrics.textReuseRecoveredTokens, 4);
    assert.equal(metrics.cacheBustCount, 0);
  });

  it('respects STRATA_SERVER_TEXT_REUSE=0 kill switch and detects cache bust when disabled', () => {
    const prev = process.env.STRATA_SERVER_TEXT_REUSE;
    process.env.STRATA_SERVER_TEXT_REUSE = '0';
    try {
      const cache = createRadixPrefixCache({ decodeToken });
      cache.prepareRequest('sess-off', { systemPrompt: 'S' }, { prefixTokens: [1, 2, 3, 4, 5, 8, 9] });
      const t2 = cache.prepareRequest(
        'sess-off',
        { systemPrompt: 'S' },
        { prefixTokens: [1, 2, 3, 6, 7, 8, 9, 10] },
      );
      assert.equal(t2.textReuse, null);
      assert.equal(t2.lcp.matchedTokens, 3);
      assert.equal(t2.cacheBusted, true);
      assert.equal(cache.getMetrics().textReuseSpliceCount, 0);
    } finally {
      if (prev === undefined) delete process.env.STRATA_SERVER_TEXT_REUSE;
      else process.env.STRATA_SERVER_TEXT_REUSE = prev;
    }
  });

  it('supports pre-decoded tokenPieces arrays without a decodeToken callback', () => {
    const cache = createRadixPrefixCache({ enableTextReuse: true });
    cache.prepareRequest(
      'sess-pieces',
      { systemPrompt: 'S' },
      {
        prefixTokens: [101, 102, 103, 104],
        tokenPieces: ['hello', ' ', '\n', '\n'],
      },
    );
    const t2 = cache.prepareRequest(
      'sess-pieces',
      { systemPrompt: 'S' },
      {
        prefixTokens: [101, 102, 205, 206],
        tokenPieces: ['hello', ' ', '\n\n', 'next'],
      },
    );
    assert.equal(t2.textReuse?.spliced, true);
    assert.equal(t2.lcp.matchedTokens, 4);
    assert.deepEqual(t2.tokens, [101, 102, 103, 104, 206]);
  });
});
