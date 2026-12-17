#!/usr/bin/env python3
"""R58 Stream 10 invariants & batched Node ESM behavioral tests for RX 7800 XT host modules.

Covers:
  - app/host/server/rx7800xt/radix-prefix-cache.mjs
  - app/host/server/rx7800xt/prefix-kv-cascade.mjs
  - app/host/server/rx7800xt/multitask-governor.mjs
  - app/host/server/rx7800xt/router.mjs
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rx7800xt_test_helpers import REPO_ROOT, extract_function_body, read_repo_text

RX_REL_DIR = Path("app/host/server/rx7800xt")
RX_DIR = REPO_ROOT / RX_REL_DIR

OWNED_MODULES = (
    "radix-prefix-cache.mjs",
    "prefix-kv-cascade.mjs",
    "multitask-governor.mjs",
    "router.mjs",
)

_BATCH_SENTINEL = "__STRATA_S10_BATCH__:"
_BATCH_CACHE: dict | None = None

_BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const rxDir = process.argv[1];
const ownedModules = JSON.parse(process.argv[2]);
const modUrl = (name) => pathToFileURL(join(rxDir, name)).href;

const results = { syntax: {} };

for (const name of ownedModules) {
  const fullPath = join(rxDir, name);
  try {
    const code = readFileSync(fullPath, 'utf8');
    new vm.SourceTextModule(code, { identifier: fullPath });
    results.syntax[name] = { ok: true };
  } catch (err) {
    results.syntax[name] = { ok: false, error: String(err?.stack || err) };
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

// ---------------------------------------------------------------------------
// 1. radix-prefix-cache.mjs
// ---------------------------------------------------------------------------
await runCase('radix_prefix_cache', async () => {
  const mod = await import(modUrl('radix-prefix-cache.mjs'));
  for (const exp of [
    'RadixNode',
    'RadixTree',
    'StrataSnapPromotionFilter',
    'RadixPrefixCache',
    'createRadixPrefixCache',
    'normalizePromptRequest',
    'spliceReTokenizedPrefix',
  ]) {
    assert.equal(typeof mod[exp], 'function', `Missing export: ${exp}`);
  }

  // Verify tracked _leaves stays 100% in sync with actual tree leaves across splits & evictions
  const collectActualLeaves = (root) => {
    const actual = new Set();
    const stack = [root];
    while (stack.length > 0) {
      const n = stack.pop();
      if (!n.isRoot && n.children.size === 0) actual.add(n);
      for (const c of n.children.values()) stack.push(c);
    }
    return actual;
  };
  const assertLeavesSynced = (tree) => {
    const actual = collectActualLeaves(tree.root);
    assert.equal(tree._leaves.size, actual.size, 'tracked _leaves size mismatch');
    for (const leaf of actual) {
      assert.ok(tree._leaves.has(leaf), `missing leaf id=${leaf.id} in _leaves`);
    }
  };

  const tree = new mod.RadixTree({ maxCachedTokens: 120, chunkSize: 1 });
  tree.insert([1, 2, 3, 4, 5]);
  assertLeavesSynced(tree);
  tree.insert([1, 2, 3, 6, 7]); // mid-edge split
  assertLeavesSynced(tree);
  tree.insert([1, 2, 8, 9]); // second split
  assertLeavesSynced(tree);
  const one = tree.evictOneLeaf();
  assert.ok(one && one.freedTokens === 2);
  assertLeavesSynced(tree);
  const ev = tree.evict(4);
  assert.ok(ev.evictedTokens >= 4);
  assertLeavesSynced(tree);
  for (let i = 0; i < 80; i++) {
    tree.insert([100, 101, i, i + 500, i + 900]);
  }
  assert.ok(tree.totalCachedTokens <= 120);
  assertLeavesSynced(tree);
  tree.clear();
  assert.equal(tree._leaves.size, 0);

  // Single-pass _decomposed reuse in prepareRequest (including splice path with tokenPieces)
  const cache = mod.createRadixPrefixCache({ maxCachedTokens: 4096, chunkSize: 4 });
  const t1 = cache.prepareRequest(
    's1',
    { systemPrompt: 'Sys', messages: [{ role: 'user', content: 'hi' }] },
    {
      prefixTokens: [10, 20, 30, 40, 50],
      tokenPieces: ['hi', ' ', 'Z', 'Near', '!'],
      recordSnap: false,
    },
  );
  assert.equal(t1.lcp.matchedTokens, 0);
  assert.equal(t1.insert.insertedTokens, 5);

  const t2 = cache.prepareRequest(
    's1',
    { systemPrompt: 'Sys', messages: [{ role: 'user', content: 'hi' }, { role: 'user', content: 'next' }] },
    {
      prefixTokens: [10, 20, 31, 41, 50, 60],
      tokenPieces: ['hi', ' ', 'ZN', 'ear', '!', '?'],
      recordSnap: false,
    },
  );
  assert.equal(t2.textReuse?.spliced, true);
  assert.deepEqual(t2.tokens, [10, 20, 30, 40, 50, 60]);
  assert.equal(t2.lcp.matchedTokens, 5);
  assert.equal(t2.cacheBusted, false);

  // StrataSnapPromotionFilter O(1) _promotedCount parity across all transitions
  const snap = new mod.StrataSnapPromotionFilter({ minTokens: 10, maxIndexEntries: 2, maxDiskBytes: 100 });
  snap.recordPrefix({ envFingerprint: 'fpA', prefixHash: 'a', tokenCount: 20, estimatedSnapBytes: 60 });
  assert.equal(snap.stats().promotedCount, 0);
  snap.recordPrefix({ envFingerprint: 'fpA', prefixHash: 'a', tokenCount: 20, estimatedSnapBytes: 60 });
  assert.equal(snap.stats().promotedCount, 1);
  snap.recordPrefix({ envFingerprint: 'fpA', prefixHash: 'b', tokenCount: 20, estimatedSnapBytes: 60 });
  snap.recordPrefix({ envFingerprint: 'fpA', prefixHash: 'b', tokenCount: 20, estimatedSnapBytes: 60 });
  assert.equal(snap.stats().promotedCount, 1); // 'a' demoted by disk quota
  const exported = snap.exportIndex();
  const snap2 = new mod.StrataSnapPromotionFilter({ minTokens: 10, maxIndexEntries: 2, maxDiskBytes: 100 });
  snap2.importIndex(exported);
  assert.equal(snap2.stats().promotedCount, 1);
  const pruned = snap2.pruneByEnvFingerprint('fpB');
  assert.equal(pruned.prunedCount, 2);
  assert.equal(snap2.stats().promotedCount, 0);
});

// ---------------------------------------------------------------------------
// 2. prefix-kv-cascade.mjs
// ---------------------------------------------------------------------------
await runCase('prefix_kv_cascade', async () => {
  const mod = await import(modUrl('prefix-kv-cascade.mjs'));
  for (const exp of [
    'GIB',
    'MIB',
    'KV_TIERS',
    'CODECS',
    'RX7800XT_DEFAULTS',
    'computeCanonicalPrefixHash',
    'estimateKvBytes',
    'createPrefixKvCascade',
  ]) {
    assert.ok(exp in mod, `Missing export: ${exp}`);
  }

  const cascade = mod.createPrefixKvCascade();
  const tokens = [1, 2, 3, 4, 5];
  const a1 = cascade.admitSession({ sessionId: 'u32-sess', prefixTokens: tokens, k8v4Bytes: 100 * mod.MIB });
  assert.equal(a1.admitted, true);
  // Mutating caller array must not affect internal prefix snapshot
  tokens[0] = 999;
  assert.throws(
    () => cascade.admitSession({ sessionId: 'u32-sess', prefixTokens: [999, 2, 3, 4, 5, 6], k8v4Bytes: 120 * mod.MIB }),
    /STRATA_PREFIX_STRICT/,
  );
  const a2 = cascade.admitSession({ sessionId: 'u32-sess', prefixTokens: [1, 2, 3, 4, 5, 6], k8v4Bytes: 120 * mod.MIB });
  assert.equal(a2.admitted, true);
  assert.equal(a2.updated, true);

  // >UINT32 safe-integer fallback parity
  const bigTok = 0x100000001;
  const aBig = cascade.admitSession({ sessionId: 'big-sess', prefixTokens: [bigTok, 2], k8v4Bytes: 50 * mod.MIB });
  assert.equal(aBig.admitted, true);
  const aBig2 = cascade.admitSession({ sessionId: 'big-sess', prefixTokens: [bigTok, 2, 3], k8v4Bytes: 60 * mod.MIB });
  assert.equal(aBig2.admitted, true);

  // Top-K min-heap parity for computeKvzipRetention (n=200, tied scores, retentionRatio=0.25)
  cascade.setSessionActive('u32-sess', false);
  const scores = new Array(200);
  for (let i = 0; i < 200; i++) {
    scores[i] = (i * 17) % 19; // deliberate ties across indices
  }
  const t2 = cascade.demoteSessionToTier2('u32-sess', { retentionRatio: 0.25, importanceScores: scores });
  const naive = Array.from({ length: 200 }, (_, i) => i)
    .sort((a, b) => (scores[b] - scores[a]) || (a - b))
    .slice(0, 50)
    .sort((a, b) => a - b);
  assert.deepEqual(t2.kvzip.retainedIndices, naive);
  assert.equal(t2.ssdBytesWritten, 0);
  assert.equal(t2.cacheBusted, false);

  // runCascade with Set / empty protectedSessionIds & listSessions parity
  const rep = cascade.runCascade({ protectedSessionIds: new Set(['big-sess']) });
  assert.equal(rep.cacheBusts, 0);
  assert.equal(cascade.listSessions().length, 2);
  assert.equal(cascade.getMetrics().zeroSsdInvariantHeld, true);
});

// ---------------------------------------------------------------------------
// 3. multitask-governor.mjs
// ---------------------------------------------------------------------------
await runCase('multitask_governor', async () => {
  const mod = await import(modUrl('multitask-governor.mjs'));
  for (const exp of [
    'GOVERNOR_STATES',
    'STATE_ORDER',
    'HYSTERESIS_BANDS_GIB',
    'parseLinuxMeminfoGiB',
    'classifyForegroundTask',
    'analyzeForegroundWorkloads',
    'resolveReservedFreeRamGiB',
    'normalizeTelemetry',
    'checkInvariants',
    'evaluateHysteresisState',
    'planDegradationLadder',
    'createMultitaskGovernor',
  ]) {
    assert.ok(exp in mod, `Missing export: ${exp}`);
  }

  // Empty-workload fast-path & empty-probe guard
  const emptyFg = mod.analyzeForegroundWorkloads([], 1.25);
  assert.equal(emptyFg.activeCount, 0);
  assert.equal(emptyFg.totalRamGiB, 0);
  assert.equal(emptyFg.deltaRamGiB, -1.25);
  assert.equal(emptyFg.spikeDetected, false);
  assert.equal(mod.classifyForegroundTask({}), 'other');
  assert.equal(mod.classifyForegroundTask({ name: 'gradlew' }), 'gradle_neoforge');

  // round2 parity via normalizeTelemetry (half-way rounding & integer preservation)
  const norm = mod.normalizeTelemetry({ totalRamGiB: 32, freeRamGiB: 10.125, vramUsedGiB: 12.005 });
  assert.equal(norm.valid, true);
  assert.equal(norm.freeRamGiB, 10.13);
  assert.equal(norm.ramUsedGiB, 21.87);

  // Pre-clamped reserve targets + inline pressured 4-step degradation
  const gov = mod.createMultitaskGovernor({ defaultReserveGiB: 7.0, heavyDevReserveGiB: 9.0, recoveryHoldMs: 1000 });
  const r1 = gov.evaluate({
    nowMs: 100,
    freeRamGiB: 6.0,
    vramUsedGiB: 14.1,
    pagefileUsedGiB: 0,
    ioReadMBps: 0,
    foregroundTasks: [{ id: 'ide1', name: 'vscode', ramGiB: 2.0, cpuLoadPct: 50 }],
    voiceOcrWorkers: [{ id: 'v1', kind: 'voice', idle: true, ramGiB: 0.5, vramGiB: 0.2, lastUsedAt: 1 }],
    conversationSlots: [{ id: 's1', active: false, ramGiB: 1.0, vramGiB: 0.1, lastUsedAt: 2 }],
  });
  assert.equal(r1.reserveMode, 'heavy_dev');
  assert.equal(r1.reservedFreeRamGiB, 9);
  assert.equal(r1.state, mod.GOVERNOR_STATES.CRITICAL);
  assert.deepEqual(
    r1.actions.map((a) => a.action),
    [
      'release_idle_voice_ocr',
      'evict_inactive_slot_to_strata_snap',
      'propose_kv_format_switch',
      'throttle_cpu_workers',
    ],
  );
});

// ---------------------------------------------------------------------------
// 4. router.mjs
// ---------------------------------------------------------------------------
await runCase('router', async () => {
  const { createRx7800xtRouter, handleRx7800xtRoute } = await import(modUrl('router.mjs'));
  assert.equal(typeof createRx7800xtRouter, 'function');
  assert.equal(typeof handleRx7800xtRoute, 'function');

  const mockReq = (method, url, body = undefined, remoteAddress = '127.0.0.1') => {
    const req = new EventEmitter();
    req.method = method;
    req.url = url;
    req.headers = {};
    req.socket = { remoteAddress };
    if (body !== undefined) req.body = body;
    return req;
  };
  const mockRes = () => {
    const res = new EventEmitter();
    res.statusCode = 0;
    res.headersSent = false;
    res.writableEnded = false;
    res.destroyed = false;
    res._chunks = [];
    res.writeHead = (code) => { res.statusCode = code; res.headersSent = true; };
    res.end = (chunk) => { if (chunk !== undefined) res._chunks.push(String(chunk)); res.writableEnded = true; };
    res.json = () => JSON.parse(res._chunks.join(''));
    return res;
  };

  const router = createRx7800xtRouter({
    platform: 'linux',
    env: {},
    linuxTelemetryProvider: async () => ({
      source: 'sysfs',
      gpu: { powerW: 120, tMemC: 66, vramUsedMiB: 8192, vramCapMiB: 15360 },
    }),
  });

  // Query-less fast-path (EMPTY_URL)
  const rHealth = mockRes();
  await router(mockReq('GET', '/api/rx7800xt/health'), rHealth);
  assert.equal(rHealth.statusCode, 200);
  assert.equal(rHealth.json().level, 'GREEN');

  const rTel = mockRes();
  await router(mockReq('GET', '/api/rx7800xt/telemetry'), rTel);
  assert.equal(rTel.statusCode, 200);
  assert.equal(rTel.json().t_mem_c, 66);

  // Query-string path still parses query overrides
  const rTelQ = mockRes();
  await router(mockReq('GET', '/api/rx7800xt/telemetry?tMemC=79'), rTelQ);
  assert.equal(rTelQ.statusCode, 200);
  assert.equal(rTelQ.json().t_mem_c, 79);

  // Ultra telemetry fast-path (no query) + prefix-cache plan/stats round-trip
  const rPlan = mockRes();
  await router(
    mockReq('POST', '/api/rx7800xt/prefix-cache/plan', {
      sessionId: 'r-s1',
      systemPrompt: 'Sys',
      messages: [{ role: 'user', content: 'hello' }],
      recordSnap: false,
    }),
    rPlan,
  );
  assert.equal(rPlan.statusCode, 200);
  assert.equal(rPlan.json().ok, true);

  const rUltra = mockRes();
  await router(mockReq('GET', '/api/rx7800xt/ultra/telemetry'), rUltra);
  assert.equal(rUltra.statusCode, 200);
  assert.equal(rUltra.json().ok, true);
  assert.equal(rUltra.json().sources.prefixCache.requestsProcessed, 1);

  // Loopback-only (403), invalid URL (400), not found (404)
  const r403 = mockRes();
  await router(mockReq('GET', '/api/rx7800xt/health', undefined, '192.168.1.5'), r403);
  assert.equal(r403.statusCode, 403);

  const r400 = mockRes();
  await router(mockReq('GET', 'http://[bad'), r400);
  assert.equal(r400.statusCode, 400);

  const r404 = mockRes();
  await router(mockReq('GET', '/api/rx7800xt/does-not-exist'), r404);
  assert.equal(r404.statusCode, 404);
});

console.log('__STRATA_S10_BATCH__:' + JSON.stringify(results));
"""


def _get_batch_results() -> dict:
    global _BATCH_CACHE
    if _BATCH_CACHE is None:
        proc = subprocess.run(
            [
                "node",
                "--experimental-vm-modules",
                "--no-warnings",
                "--input-type=module",
                "-e",
                _BATCHED_NODE_SCRIPT,
                str(RX_DIR),
                json.dumps(list(OWNED_MODULES)),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Batched Node ESM test failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(_BATCH_SENTINEL):
                _BATCH_CACHE = json.loads(line[len(_BATCH_SENTINEL):])
                break
        if _BATCH_CACHE is None:
            raise AssertionError(f"Missing batch sentinel in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return _BATCH_CACHE


class TestRx7800xtHostRxModulesInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.batch = _get_batch_results()

    def test_all_owned_mjs_syntax_ok(self) -> None:
        syntax = self.batch.get("syntax", {})
        for name in OWNED_MODULES:
            self.assertTrue((RX_DIR / name).is_file(), f"Missing module: {name}")
            entry = syntax.get(name, {})
            self.assertTrue(entry.get("ok"), f"Syntax failure in {name}: {entry.get('error')}")

    def test_static_r58_optimization_invariants(self) -> None:
        cache_src = read_repo_text(RX_REL_DIR / "radix-prefix-cache.mjs")
        cascade_src = read_repo_text(RX_REL_DIR / "prefix-kv-cascade.mjs")
        gov_src = read_repo_text(RX_REL_DIR / "multitask-governor.mjs")
        router_src = read_repo_text(RX_REL_DIR / "router.mjs")

        # radix-prefix-cache.mjs: tracked _leaves, Floyd heapify, _decomposed reuse, O(1) _promotedCount
        for tok in ("this._leaves = new Set()", "function heapifyVictims(", "_decomposed", "this._promotedCount"):
            self.assertIn(tok, cache_src)

        # prefix-kv-cascade.mjs: Uint32Array internal token snapshot, computeTierBytesFast, min-heap top-K
        for tok in ("snapshotPrefixTokensInternal", "computeTierBytesFast", "isWorseKvzipCandidate", "new Uint32Array("):
            self.assertIn(tok, cascade_src)

        # multitask-governor.mjs: zero-string round2, pre-clamped reserve targets, inline pressured
        for tok in ("clampReserveTargets", "resolveReservedFromTargets", "Math.floor(scaled + 0.5)"):
            self.assertIn(tok, gov_src)
        plan_body = extract_function_body(gov_src, "export function planDegradationLadder(", literal=True)
        self.assertNotIn("const stillPressured = () =>", plan_body)

        # router.mjs: hoisted EMPTY_URL / RESOLVED_EMPTY_OBJ and query-less fast-path
        for tok in ("EMPTY_URL", "EMPTY_SEARCH_PARAMS", "RESOLVED_EMPTY_OBJ"):
            self.assertIn(tok, router_src)
        handle_body = extract_function_body(router_src, "return async function handleRx7800xtRoute(", literal=True)
        self.assertIn("routeTable.get(rawUrl)", handle_body)
        self.assertIn("routeTable.get(path)", handle_body)

    def test_radix_prefix_cache_behavioral_parity(self) -> None:
        res = self.batch.get("radix_prefix_cache", {})
        self.assertTrue(res.get("ok"), res.get("error", "radix_prefix_cache failed"))

    def test_prefix_kv_cascade_behavioral_parity(self) -> None:
        res = self.batch.get("prefix_kv_cascade", {})
        self.assertTrue(res.get("ok"), res.get("error", "prefix_kv_cascade failed"))

    def test_multitask_governor_behavioral_parity(self) -> None:
        res = self.batch.get("multitask_governor", {})
        self.assertTrue(res.get("ok"), res.get("error", "multitask_governor failed"))

    def test_router_behavioral_parity(self) -> None:
        res = self.batch.get("router", {})
        self.assertTrue(res.get("ok"), res.get("error", "router failed"))


if __name__ == "__main__":
    unittest.main()
