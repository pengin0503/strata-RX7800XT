#!/usr/bin/env python3
"""R54 Stream 4 invariants & behavioral parity tests for RX 7800 XT host prefix-KV, radix cache, and SSE guard."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RX_DIR = REPO_ROOT / "app" / "host" / "server" / "rx7800xt"

OWNED_MJS_FILES = (
    "radix-prefix-cache.mjs",
    "radix-prefix-canonical.mjs",
    "prefix-kv-cascade.mjs",
    "sse-guard.mjs",
)

_BATCH_SENTINEL = "__STRATA_BATCH_RESULT__:"

_BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const rxDir = process.argv[1];
const ownedFiles = JSON.parse(process.argv[2]);
const modUrl = name => pathToFileURL(join(rxDir, name)).href;

const results = { syntax: {} };

for (const fname of ownedFiles) {
  const fpath = join(rxDir, fname);
  try {
    const src = readFileSync(fpath, 'utf8');
    new vm.SourceTextModule(src, { identifier: fpath });
    results.syntax[fname] = { ok: true };
  } catch (err) {
    results.syntax[fname] = { ok: false, error: String(err?.stack || err) };
  }
}

async function runCase(name, fn) {
  try {
    const extra = await fn();
    results[name] = { ok: true, ...(extra || {}) };
  } catch (err) {
    results[name] = { ok: false, error: String(err?.stack || err) };
  }
}

await runCase('canonicalization', async () => {
  const {
    normalizeLineEndings,
    canonicalizeValue,
    canonicalJsonStringify,
    canonicalizeTools,
    extractAndDeferVolatileMetadata,
    canonicalizeSystemPrompt,
    deterministicTokenize,
    toRadixUnits,
    compactToolOutputDeterministic,
    WriteOnceToolCompactor,
    SessionPrefixGuard,
  } = await import(modUrl('radix-prefix-canonical.mjs'));

  assert.equal(typeof canonicalJsonStringify, 'function');
  assert.equal(normalizeLineEndings('plain linux text'), 'plain linux text');
  assert.equal(normalizeLineEndings('a\r\nb\rc\r\r\nd'), 'a\nb\nc\n\nd');

  const circ = { b: 2, a: 1, required: ['z', 'a', 'm'], nan: Number.NaN, big: 42n };
  circ.self = circ;
  const canon = canonicalizeValue(circ);
  assert.deepEqual(Object.keys(canon), ['a', 'b', 'big', 'nan', 'required', 'self']);
  assert.deepEqual(canon.required, ['a', 'm', 'z']);
  assert.equal(canon.nan, null);
  assert.equal(canon.big, '42');
  assert.equal(canon.self, '[Circular]');

  const emptyTools = canonicalizeTools([]);
  assert.equal(emptyTools.canonicalJson, '[]');
  assert.equal(emptyTools.hash.length, 64);

  const tools = [
    { type: 'function', function: { name: 'zeta', parameters: { required: ['b', 'a'], type: 'object' } } },
    { type: 'function', function: { name: 'alpha', parameters: { type: 'object', properties: { y: 1, x: 2 } } } },
  ];
  const ct = canonicalizeTools(tools);
  assert.equal(ct.tools[0].function.name, 'alpha');
  assert.equal(ct.tools[1].function.name, 'zeta');
  assert.equal(ct.canonicalJson, JSON.stringify(ct.tools));

  const cleanMeta = extractAndDeferVolatileMetadata('Hello world\nCurrent Time: 2026-12-17T15:00:00Z\nLine 2');
  assert.equal(cleanMeta.volatileCount, 1);
  assert.equal(cleanMeta.stableText, 'Hello world\nLine 2');
  assert.ok(cleanMeta.deferredSuffix.includes('Current Time: 2026-12-17T15:00:00Z'));

  const xmlMeta = canonicalizeSystemPrompt('Sys\n<environment_details>cwd=/tmp</environment_details>\n\n\n\nBody');
  assert.equal(xmlMeta.volatileCount, 1);
  assert.equal(xmlMeta.stableSystemPrompt, 'Sys\n\nBody');

  const toks = deterministicTokenize('Hello 世界 123!');
  assert.ok(toks.length >= 5);
  const u1 = toRadixUnits(toks, 1);
  assert.equal(u1.units.length, toks.length);
  assert.equal(u1.tailTokens.length, 0);
  const u4 = toRadixUnits([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 4);
  assert.equal(u4.units.length, 2);
  assert.deepEqual(u4.tailTokens, [9, 10]);

  const bigLines = [];
  for (let i = 0; i < 120; i++) {
    bigLines.push(i === 55 ? 'ERROR: failure at app.mjs:42' : `log line ${i} payload-xxxxxxxxxxxxxxxxxxxx`);
  }
  const compacted = compactToolOutputDeterministic(bigLines.join('\n'), { maxChars: 1024, headLines: 4, tailLines: 4 });
  assert.equal(compacted.truncated, true);
  assert.ok(compacted.text.includes('ERROR: failure at app.mjs:42'));
  assert.ok(compacted.text.includes('lines omitted'));

  const woc = new WriteOnceToolCompactor({ maxChars: 512 });
  const r1 = woc.compact('call-1', bigLines.join('\n'));
  const r2 = woc.compact('call-1', 'completely different text');
  assert.equal(r1.fromWriteOnceCache, false);
  assert.equal(r2.fromWriteOnceCache, true);
  assert.equal(r1.text, r2.text);
  assert.equal(woc.verifyByteIdentical('call-1', r2.text), true);

  const guard = new SessionPrefixGuard({ defaultReasoningEffort: 'high' });
  const g1 = guard.enforce('s1', { preserve_thinking: false, reasoning_effort: 'medium' });
  assert.equal(g1.payload.preserve_thinking, true);
  assert.equal(g1.lockedReasoningEffort, 'medium');
  const g2 = guard.enforce('s1', { reasoning_effort: 'low' });
  assert.equal(g2.blocked, true);
  assert.equal(g2.payload.reasoning_effort, 'medium');
});

await runCase('radix_tree', async () => {
  const {
    RadixTree,
    StrataSnapPromotionFilter,
    RadixPrefixCache,
    spliceReTokenizedPrefix,
  } = await import(modUrl('radix-prefix-cache.mjs'));

  // 1. RadixTree insert, edge split token conservation, and heap eviction order (including parent cascade)
  const tree = new RadixTree({ maxCachedTokens: 100000, chunkSize: 1 });
  tree.insert([1, 2, 3, 4, 5, 6]);       // tick 1
  tree.insert([1, 2, 3, 7, 8, 9]);       // splits [1,2,3] at tick 2; [4,5,6] stays tick 1, [7,8,9] tick 2
  tree.insert([10, 11, 12, 13]);         // tick 3
  assert.equal(tree.totalCachedTokens, 13);

  // Touch b3 to make it newest (tick 4)
  const m = tree.matchPrefix([10, 11, 12, 13]);
  assert.equal(m.isExact, true);
  assert.equal(m.matchedTokens, 4);

  // Evict 9 tokens: must evict [4,5,6] (3 tok, tick 1), then [7,8,9] (3 tok, tick 2),
  // which exposes parent [1,2,3] (3 tok, tick 2) as an evictable leaf and evicts it next!
  const ev = tree.evict(9);
  assert.equal(ev.evictedTokens, 9);
  assert.equal(ev.evictedNodes, 3);
  assert.equal(ev.exhausted, false);
  assert.equal(tree.totalCachedTokens, 4);
  assert.equal(tree.matchPrefix([10, 11, 12, 13], { touch: false }).matchedTokens, 4);
  assert.equal(tree.matchPrefix([1, 2, 3], { touch: false }).matchedTokens, 0);

  // Stress test: 250 branches under tight token cap
  const stressTree = new RadixTree({ maxCachedTokens: 200, chunkSize: 1 });
  for (let i = 0; i < 250; i++) {
    stressTree.insert([1000, 1001, i, i + 1000, i + 2000]);
  }
  assert.ok(stressTree.totalCachedTokens <= 200);
  assert.ok(stressTree.evictedNodes > 0);

  // 2. StrataSnapPromotionFilter 2-hit promotion + LRU index/disk eviction + import/export parity
  const snap = new StrataSnapPromotionFilter({ minTokens: 100, maxIndexEntries: 3, maxDiskBytes: 1000 });
  const r1a = snap.recordPrefix({ envFingerprint: 'fp1', prefixHash: 'h1', tokenCount: 200, estimatedSnapBytes: 600 });
  assert.equal(r1a.diskWriteBytes, 0);
  assert.equal(r1a.promoted, false);
  const r1b = snap.recordPrefix({ envFingerprint: 'fp1', prefixHash: 'h1', tokenCount: 200, estimatedSnapBytes: 600 });
  assert.equal(r1b.justPromoted, true);
  assert.equal(r1b.diskWriteBytes, 600);

  snap.recordPrefix({ envFingerprint: 'fp1', prefixHash: 'h2', tokenCount: 200, estimatedSnapBytes: 600 });
  const r2b = snap.recordPrefix({ envFingerprint: 'fp1', prefixHash: 'h2', tokenCount: 200, estimatedSnapBytes: 600 });
  assert.equal(r2b.justPromoted, true);
  assert.equal(r2b.evictedSnaps.length, 1);
  assert.equal(snap.isPromoted('fp1', 'h1'), false);
  assert.equal(snap.isPromoted('fp1', 'h2'), true);

  const exported = snap.exportIndex();
  const snap2 = new StrataSnapPromotionFilter({ minTokens: 100, maxIndexEntries: 3, maxDiskBytes: 1000 });
  snap2.importIndex(exported);
  assert.equal(snap2.isPromoted('fp1', 'h2'), true);
  assert.equal(snap2.stats().diskUsedBytes, 600);

  // 3. Multi-turn RadixPrefixCache with volatile metadata + tool_calls -> 0 cache busts
  const cache = new RadixPrefixCache({ maxCachedTokens: 65536 });
  const baseTools = [{ type: 'function', function: { name: 'read_file', parameters: { type: 'object', required: ['path'] } } }];
  const t1 = cache.prepareRequest('sess-1', {
    systemPrompt: 'System\nCurrent Time: 2026-12-17T10:00:00Z',
    tools: baseTools,
    messages: [
      { role: 'user', content: 'Inspect repo' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'c1', function: { name: 'read_file', arguments: { b: 2, a: 1 } } }] },
      { role: 'tool', tool_call_id: 'c1', name: 'read_file', content: 'ok' },
    ],
  });
  const t2 = cache.prepareRequest('sess-1', {
    systemPrompt: 'System\nCurrent Time: 2026-12-17T10:05:00Z',
    tools: baseTools,
    messages: [
      { role: 'user', content: 'Inspect repo' },
      { role: 'assistant', content: '', tool_calls: [{ id: 'c1', function: { name: 'read_file', arguments: { a: 1, b: 2 } } }] },
      { role: 'tool', tool_call_id: 'c1', name: 'read_file', content: 'ok' },
      { role: 'user', content: 'Next step' },
    ],
  });
  assert.equal(t2.cacheBusted, false);
  assert.equal(t2.lcp.matchedTokens, t1.tokens.length);

  // 4. spliceReTokenizedPrefix BPE boundary recovery & special-token guard
  const sp = spliceReTokenizedPrefix([1, 2, 3], [1, 4, 5, 6], {
    cachedPieces: ['hello', 'Z', 'Near'],
    incomingPieces: ['hello', 'ZN', 'ear', '!'],
  });
  assert.equal(sp.spliced, true);
  assert.deepEqual(sp.tokens, [1, 2, 3, 6]);
  assert.equal(sp.reusedTokens, 2);
});

await runCase('prefix_kv_cascade', async () => {
  const {
    GIB,
    KV_TIERS,
    computeCanonicalPrefixHash,
    estimateKvBytes,
    createPrefixKvCascade,
  } = await import(modUrl('prefix-kv-cascade.mjs'));

  // 1. Strict 0-SSD cannot be disabled
  assert.throws(() => createPrefixKvCascade({ zeroSsd: false }), RangeError);

  // 2. Short & multi-chunk (>4096) prefix hash determinism
  const shortHash1 = computeCanonicalPrefixHash([1, 2, 3, 4]);
  const shortHash2 = computeCanonicalPrefixHash([1, 2, 3, 4]);
  assert.equal(shortHash1, shortHash2);
  const longToks = Array.from({ length: 5000 }, (_, i) => i + 1);
  const longHash = computeCanonicalPrefixHash(longToks);
  assert.equal(longHash.length, 64);

  // 3. Tier byte estimates
  const t0b = estimateKvBytes({ tokenCount: 1000, tier: KV_TIERS.TIER0_HOT_K8V4 });
  const t1b = estimateKvBytes({ tokenCount: 1000, tier: KV_TIERS.TIER1_WARM_BLOCK_GTQ });
  const t2b = estimateKvBytes({ tokenCount: 1000, tier: KV_TIERS.TIER2_COLD_KVZIP_SNAP });
  assert.ok(t2b < t1b && t1b < t0b);

  // 4. Cascade hysteresis + O(1) incremental metrics parity vs listSessions()
  const ctrl = createPrefixKvCascade({
    hostRamTotalGiB: 32,
    minFreeRamGiB: 6.5,
    hysteresisLowGiB: 22.5,
    hysteresisHighGiB: 24.0,
    admissionCapGiB: 24.5,
    hardCapGiB: 25.5,
  });

  function assertMetricsParity() {
    const m = ctrl.getMetrics();
    const list = ctrl.listSessions();
    const expectedTiers = {
      [KV_TIERS.TIER0_HOT_K8V4]: 0,
      [KV_TIERS.TIER1_WARM_BLOCK_GTQ]: 0,
      [KV_TIERS.TIER2_COLD_KVZIP_SNAP]: 0,
    };
    let expectedVramNosi = 0;
    for (const s of list) {
      expectedTiers[s.physicalTier] += 1;
      expectedVramNosi += s.vramNosiBytes;
    }
    assert.deepEqual(m.tierCounts, expectedTiers);
    assert.equal(m.vramNosiAllocatedBytes, expectedVramNosi);
    assert.equal(m.zeroSsdInvariantHeld, true);
    assert.equal(m.ssdBytesRead, 0);
    assert.equal(m.ssdBytesWritten, 0);
    assert.equal(m.ssdReadsDuringDecode, 0);
    assert.equal(m.freeRamInvariantHeld, true);
  }

  // Admit 4 inactive 6 GiB sessions (= 24.0 GiB -> triggers cascade on 4th) + 1 active session
  for (let i = 1; i <= 4; i++) {
    const res = ctrl.admitSession({
      sessionId: `s${i}`,
      prefixTokens: [i, i + 10, i + 20],
      k8v4Bytes: 6 * GIB,
      active: i === 4,
    });
    assert.equal(res.admitted, true);
    assertMetricsParity();
  }

  // Demote s2 explicitly to Tier 2 with importanceScores
  ctrl.demoteSessionToTier2('s2', { importanceScores: [0.1, 0.9, 0.5, 0.9, 0.2, 0.8] });
  assertMetricsParity();

  // Lookup demoted s2 prefix -> 0 cache bust, 0 SSD reads
  const lk = ctrl.lookupPrefix([2, 12, 22], { sessionId: 's2', isDecode: true });
  assert.equal(lk.hit, true);
  assert.equal(lk.cacheBust, false);
  assert.equal(lk.ssdReadsDuringDecode, 0);

  // Strict prefix mutation rejected
  assert.throws(() => ctrl.admitSession({ sessionId: 's4', prefixTokens: [999, 1000], k8v4Bytes: 6 * GIB }));

  // Monotonic prefix extension accepted
  const ext = ctrl.admitSession({ sessionId: 's4', prefixTokens: [4, 14, 24, 34], k8v4Bytes: 6 * GIB, active: true });
  assert.equal(ext.admitted, true);
  assert.equal(ext.cacheBusted, false);
  assertMetricsParity();

  // Deactivate s4, reactivate s2 (promotes from Tier 2 -> Tier 0)
  ctrl.setSessionActive('s4', false);
  assertMetricsParity();
  const act = ctrl.setSessionActive('s2', true);
  assert.equal(act.promoted, true);
  assert.equal(act.cacheBusted, false);
  assert.equal(act.ssdReadsDuringDecode, 0);
  assertMetricsParity();

  // Evict s1
  assert.equal(ctrl.evictSession('s1'), true);
  assertMetricsParity();
});

await runCase('sse_guard', async () => {
  const {
    formatSseFrame,
    writeSseEvent,
    createSseStream,
    createSseHub,
    getSseBackpressureState,
  } = await import(modUrl('sse-guard.mjs'));

  assert.equal(typeof writeSseEvent, 'function');
  // 1. formatSseFrame parity (single-line, CR/LF injection guard, multi-line, circular payload)
  assert.equal(formatSseFrame('token', 'hello'), 'event: token\ndata: hello\n\n');
  assert.equal(
    formatSseFrame('tok\r\ninj', 'line1\r\nline2\nline3', { id: '1\n2', retry: 500 }),
    'id: 1 2\nevent: tok inj\nretry: 500\ndata: line1\ndata: line2\ndata: line3\n\n',
  );
  const circ = {};
  circ.self = circ;
  assert.equal(
    formatSseFrame('err', circ),
    'event: err\ndata: {"error":"unserializable_sse_payload"}\n\n',
  );

  // 2. Mock response with backpressure, drain recovery, and slow-client eviction
  class MockRes extends EventEmitter {
    constructor() {
      super();
      this.chunks = [];
      this.writableEnded = false;
      this.destroyed = false;
      this.closed = false;
      this.writable = true;
      this.writableLength = 0;
      this.writableNeedDrain = false;
      this.nextWriteReturn = true;
      this.headersSent = false;
    }
    writeHead() { this.headersSent = true; }
    write(chunk) {
      this.chunks.push(chunk);
      return this.nextWriteReturn;
    }
    end(chunk) {
      if (chunk) this.chunks.push(chunk);
      this.writableEnded = true;
      this.emit('finish');
    }
    destroy() {
      this.destroyed = true;
      this.emit('close');
    }
  }

  const req1 = new EventEmitter();
  const res1 = new MockRes();
  const stream1 = createSseStream(req1, res1, { maxConsecutiveDrops: 2 });
  assert.equal(stream1.send('token', 'a').reason, 'ok');
  res1.nextWriteReturn = false;
  const bp = stream1.send('token', 'b');
  assert.equal(bp.written, true);
  assert.equal(bp.backpressured, true);
  assert.equal(bp.reason, 'backpressure_entered');
  const d1 = stream1.send('token', 'c');
  assert.equal(d1.dropped, true);
  assert.equal(d1.evicted, false);
  res1.nextWriteReturn = true;
  res1.emit('drain');
  assert.equal(stream1.send('token', 'd').reason, 'ok');
  assert.equal(stream1.sendComment('ping\nline'), true);
  assert.ok(res1.chunks.some((c) => c === ': ping line\n\n'));

  // Eviction after maxConsecutiveDrops
  res1.nextWriteReturn = false;
  stream1.send('token', 'e');
  stream1.send('token', 'f');
  const ev = stream1.send('token', 'g');
  assert.equal(ev.evicted, true);
  assert.equal(stream1.closed, true);
  assert.equal(stream1.signal.aborted, true);

  // 3. Hub broadcast single-client fast path & multi-client shared frame/byteLength parity
  const hub = createSseHub({ maxClients: 4 });
  const rA = new MockRes();
  const sA = hub.subscribe(new EventEmitter(), rA);
  const b1 = hub.broadcast('delta', { t: 'hello 世界' });
  assert.equal(b1.sent, 1);
  const expectedFrame = formatSseFrame('delta', { t: 'hello 世界' });
  assert.equal(getSseBackpressureState(rA).bytesWritten, Buffer.byteLength(expectedFrame, 'utf8'));

  const rB = new MockRes();
  const sB = hub.subscribe(new EventEmitter(), rB);
  const b2 = hub.broadcast('delta', 'world');
  assert.equal(b2.sent, 2);
  assert.equal(rA.chunks.length, 2);
  assert.equal(rB.chunks.length, 1);
  hub.closeAll();
  assert.equal(hub.size, 0);
  assert.equal(sA.closed, true);
  assert.equal(sB.closed, true);
});

console.log('__STRATA_BATCH_RESULT__:' + JSON.stringify(results));
"""


def _run_batched_node() -> dict:
    proc = subprocess.run(
        [
            "node",
            "--experimental-vm-modules",
            "--no-warnings",
            "--input-type=module",
            "-e",
            _BATCHED_NODE_SCRIPT,
            str(RX_DIR),
            json.dumps(list(OWNED_MJS_FILES)),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Batched Node ESM harness failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_BATCH_SENTINEL):
            return json.loads(line[len(_BATCH_SENTINEL):])
    raise AssertionError(f"Missing batch result sentinel in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


class TestRx7800xtHostPrefixSseInvariants(unittest.TestCase):
    _batch_results: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._batch_results = _run_batched_node()

    def test_node_syntax_check_all_four_modules(self) -> None:
        syntax = self._batch_results.get("syntax", {})
        for fname in OWNED_MJS_FILES:
            fpath = RX_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing owned module: {fpath}")
            entry = syntax.get(fname, {})
            self.assertTrue(
                entry.get("ok"),
                f"node syntax check failed for {fname}: {entry.get('error', 'missing result')}",
            )

    def test_static_optimization_and_safety_invariants(self) -> None:
        canonical_src = (RX_DIR / "radix-prefix-canonical.mjs").read_text(encoding="utf-8")
        cache_src = (RX_DIR / "radix-prefix-cache.mjs").read_text(encoding="utf-8")
        cascade_src = (RX_DIR / "prefix-kv-cascade.mjs").read_text(encoding="utf-8")
        sse_src = (RX_DIR / "sse-guard.mjs").read_text(encoding="utf-8")

        # Hoisted regexes / constants in radix-prefix-canonical.mjs
        for token in (
            "CRLF_OR_CR_RE",
            "EXCESS_NEWLINES_RE",
            "DETERMINISTIC_TOKEN_RE",
            "EMPTY_TOOLS_HASH",
            "canonicalizeValueInternal",
        ):
            self.assertIn(token, canonical_src)

        # Min-heap eviction & hoisted env set in radix-prefix-cache.mjs
        for token in (
            "FALSEY_ENV_VALUES",
            "heapPushVictim",
            "heapPopVictim",
            "isEarlierEvictVictim",
        ):
            self.assertIn(token, cache_src)

        # 0-SSD invariant, hoisted chunk constant, incremental tierCounts in prefix-kv-cascade.mjs
        for token in (
            "PREFIX_HASH_CHUNK_SIZE",
            "EMPTY_PROTECTED_SET",
            "computeCanonicalPrefixHashValidated",
            "zeroSsd: true",
            "zeroSsd invariant cannot be disabled",
            "tierCountsSnapshot",
        ):
            self.assertIn(token, cascade_src)

        # Hoisted SSE regexes & constant fallback in sse-guard.mjs
        for token in (
            "SSE_NEWLINE_RE",
            "SSE_LINE_SPLIT_RE",
            "UNSERIALIZABLE_SSE_PAYLOAD",
            "sanitizeSseHeaderValue",
            "_preformattedByteLength",
        ):
            self.assertIn(token, sse_src)

    def test_canonicalization_and_compactor_parity(self) -> None:
        res = self._batch_results.get("canonicalization", {})
        self.assertTrue(res.get("ok"), res.get("error", "canonicalization case failed"))

    def test_radix_tree_heap_eviction_snap_and_splice_parity(self) -> None:
        res = self._batch_results.get("radix_tree", {})
        self.assertTrue(res.get("ok"), res.get("error", "radix_tree case failed"))

    def test_prefix_kv_cascade_invariants_and_metrics_parity(self) -> None:
        res = self._batch_results.get("prefix_kv_cascade", {})
        self.assertTrue(res.get("ok"), res.get("error", "prefix_kv_cascade case failed"))

    def test_sse_guard_throughput_backpressure_and_hub_parity(self) -> None:
        res = self._batch_results.get("sse_guard", {})
        self.assertTrue(res.get("ok"), res.get("error", "sse_guard case failed"))


if __name__ == "__main__":
    unittest.main()
