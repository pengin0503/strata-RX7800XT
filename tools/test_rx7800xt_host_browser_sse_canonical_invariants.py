#!/usr/bin/env python3
"""R59 Stream 10 invariants & behavioral parity tests for host visual-browser, SSE guard,
thermal roofline shifter, and radix prefix canonical modules.
"""

from __future__ import annotations

import json
import subprocess
import unittest

from tools.rx7800xt_test_helpers import REPO_ROOT, read_repo_text

OWNED_MJS_PATHS = (
    "app/host/server/visual-browser.mjs",
    "app/host/server/rx7800xt/sse-guard.mjs",
    "app/host/server/rx7800xt/thermal-roofline-shifter.mjs",
    "app/host/server/rx7800xt/radix-prefix-canonical.mjs",
)

_BATCH_SENTINEL = "__STRATA_R59_S10_BATCH__:"

_BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, utimesSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const repoRoot = process.argv[1];
const ownedRelPaths = JSON.parse(process.argv[2]);
const modUrl = rel => pathToFileURL(join(repoRoot, rel)).href;

const results = { syntax: {} };

for (const rel of ownedRelPaths) {
  const full = join(repoRoot, rel);
  try {
    const src = readFileSync(full, 'utf8');
    new vm.SourceTextModule(src, { identifier: full });
    results.syntax[rel] = { ok: true };
  } catch (err) {
    results.syntax[rel] = { ok: false, error: String(err?.stack || err) };
  }
}

async function runCase(name, fn) {
  try {
    await fn();
    results[name] = { ok: true };
  } catch (err) {
    results[name] = { ok: false, error: String(err?.stack || err) };
  }
}

await runCase('visual_browser', async () => {
  const mod = await import(modUrl('app/host/server/visual-browser.mjs'));
  const expectedExports = [
    'MAX_SESSIONS',
    'SCREENCAST_IDLE_MS',
    'TEMP_DIR_MAX_AGE_MS',
    'VIEWPORT_PRESETS',
    'createVisualBrowserManager',
    'readDevToolsPortFile',
    'sweepTempDirs',
    'validateBrowserTarget',
  ].sort();
  assert.deepEqual(Object.keys(mod).sort(), expectedExports);

  const scratch = mkdtempSync(join(tmpdir(), 'strata-r59-s10-vb-'));
  try {
    const prof = join(scratch, 'prof');
    mkdirSync(prof, { recursive: true });
    writeFileSync(join(prof, 'DevToolsActivePort'), '9222\n/devtools/browser/test-id\nextra-line\n');
    assert.equal(mod.readDevToolsPortFile(prof), 'ws://127.0.0.1:9222/devtools/browser/test-id');

    const stale = join(scratch, 'strata-vbrowser-old');
    const fresh = join(scratch, 'strata-vbrowser-new');
    mkdirSync(stale);
    mkdirSync(fresh);
    const oldSec = (Date.now() - 10_000_000) / 1000;
    utimesSync(stale, oldSec, oldSec);
    assert.equal(mod.sweepTempDirs({ baseDir: scratch, maxAgeMs: 60_000 }), 1);

    const wsDir = join(scratch, 'ws');
    mkdirSync(wsDir);
    const htmlFile = join(wsDir, 'demo.html');
    writeFileSync(htmlFile, '<h1>ok</h1>');
    const localRes = mod.validateBrowserTarget('demo.html', { workspacePath: wsDir });
    assert.equal(localRes.displayUrl, 'demo.html');
    assert.ok(localRes.url.startsWith('file://'));

    assert.throws(() => mod.validateBrowserTarget('http://169.254.169.254/latest/meta-data/'), /metadata/i);
    assert.throws(() => mod.validateBrowserTarget('http://[::ffff:169.254.169.254]/'), /metadata/i);
    assert.throws(() => mod.validateBrowserTarget('http://127.0.0.1:9999/', { forbiddenPorts: [9999] }), /blocked/i);
    assert.throws(() => mod.validateBrowserTarget('http://127.0.0.1:8787/api/internal', { hostPort: 8787 }), /blocked/i);
    const stageOk = mod.validateBrowserTarget('http://127.0.0.1:8787/api/visual-browser/stage/tok', { hostPort: 8787 });
    assert.ok(stageOk.url.includes('/api/visual-browser/stage/tok'));

    let browserProbeCalls = 0;
    const mgr = mod.createVisualBrowserManager({
      sweepOnInit: false,
      findBrowserImpl: () => { browserProbeCalls += 1; return { found: false }; },
    });
    assert.equal(mgr.getState('missing'), null);
    assert.equal(mgr.getStagePage('missing'), null);
    assert.deepEqual(mgr.available(), { found: false });
    assert.equal(browserProbeCalls, 1);
    await mgr.close();
  } finally {
    rmSync(scratch, { recursive: true, force: true });
  }
});

await runCase('sse_guard', async () => {
  const mod = await import(modUrl('app/host/server/rx7800xt/sse-guard.mjs'));
  const expectedExports = [
    'DEFAULT_MAX_CONSECUTIVE_DROPS',
    'DEFAULT_MAX_SSE_CLIENTS',
    'DEFAULT_MAX_WRITABLE_BYTES',
    'SSE_HEADERS',
    'createSseHub',
    'createSseStream',
    'formatSseFrame',
    'getSseBackpressureState',
    'isResWritable',
    'waitForDrain',
    'writeSseEvent',
  ].sort();
  assert.deepEqual(Object.keys(mod).sort(), expectedExports);

  // formatSseFrame parity: JSON, multi-line strings, CR/LF/CRLF, circular fallback, header injection
  assert.equal(mod.formatSseFrame('msg', { a: 1, s: 'x\ny' }), 'event: msg\ndata: {"a":1,"s":"x\\ny"}\n\n');
  assert.equal(mod.formatSseFrame('e\r\ninject', 'line1\r\nline2\rline3\n', { id: '1\n2', retry: 500 }),
    'id: 1 2\nevent: e inject\nretry: 500\ndata: line1\ndata: line2\ndata: line3\ndata: \n\n');
  const circ = {};
  circ.self = circ;
  assert.ok(mod.formatSseFrame('c', circ).includes('unserializable_sse_payload'));

  function makeMockReqRes(writeReturn = true) {
    const req = new EventEmitter();
    const res = new EventEmitter();
    res.headersSent = false;
    res.writableEnded = false;
    res.destroyed = false;
    res.writable = true;
    res.writableLength = 0;
    res.writableNeedDrain = false;
    res.chunks = [];
    res.writeHead = () => { res.headersSent = true; };
    res.write = (chunk) => { res.chunks.push(chunk); return writeReturn; };
    res.end = (chunk) => { if (chunk) res.chunks.push(chunk); res.writableEnded = true; };
    res.destroy = () => { res.destroyed = true; };
    return { req, res };
  }

  // Stream backpressure, drain, eviction, and listener detach
  const { req: req1, res: res1 } = makeMockReqRes(false);
  const stream1 = mod.createSseStream(req1, res1, { maxConsecutiveDrops: 2 });
  assert.equal(req1.listenerCount('close'), 1);
  assert.equal(res1.listenerCount('close'), 1);
  const w1 = stream1.send('tok', { t: 1 });
  assert.equal(w1.written, true);
  assert.equal(w1.backpressured, true);
  const w2 = stream1.send('tok', { t: 2 });
  assert.equal(w2.dropped, true);
  assert.equal(w2.evicted, false);
  res1.emit('drain');
  assert.equal(stream1.stats().draining, false);
  assert.equal(stream1.stats().consecutiveDrops, 0);
  stream1.close('done');
  assert.equal(req1.listenerCount('close'), 0);
  assert.equal(res1.listenerCount('close'), 0);
  const afterClose = stream1.send('tok', { t: 3 });
  assert.equal(afterClose.closed, true);
  assert.equal(afterClose.reason, 'stream_closed');

  // Hub multi-client broadcast with shared preformatted frame & stats
  const hub = mod.createSseHub({ maxClients: 4 });
  const c1 = makeMockReqRes(true);
  const c2 = makeMockReqRes(true);
  hub.subscribe(c1.req, c1.res);
  hub.subscribe(c2.req, c2.res);
  const bcast = hub.broadcast('delta', { v: 'hello' });
  assert.equal(bcast.sent, 2);
  assert.equal(bcast.activeClients, 2);
  assert.equal(c1.res.chunks[0], c2.res.chunks[0]);
  assert.equal(hub.stats().clients.length, 2);
  hub.closeAll();
  assert.equal(hub.size, 0);
});

await runCase('thermal_roofline_shifter', async () => {
  const mod = await import(modUrl('app/host/server/rx7800xt/thermal-roofline-shifter.mjs'));
  const expectedExports = [
    'DEFAULT_TOKENS_PER_20_TURN_TASK',
    'GEARS',
    'GEAR_ORDER',
    'JOULES_PER_KWH',
    'JPY_PER_KWH',
    'PPT_LIMIT_W',
    'T_JUNCTION_CRIT_C',
    'T_JUNCTION_WARN_C',
    'T_MEM_CAP_C',
    'computePowerEfficiency',
    'createThermalRooflineShifter',
  ].sort();
  assert.deepEqual(Object.keys(mod).sort(), expectedExports);

  const eff = mod.computePowerEfficiency({ tokPerSec: 100, gpuPowerW: 200, cpuPowerW: 50 });
  assert.equal(eff.valid, true);
  assert.equal(eff.totalPowerW, 250);
  assert.ok(Math.abs(eff.tokPerWatt - 0.4) < 1e-12);
  assert.equal(mod.computePowerEfficiency(null).valid, false);
  assert.equal(mod.computePowerEfficiency({ tokPerSec: 0, gpuPowerW: 100 }).valid, false);

  const shifter = mod.createThermalRooflineShifter({ cooldownHoldTicks: 2, maxHistory: 3 });
  // Nominal turbo
  const d1 = shifter.update({ tMemC: 60, tJunctionC: 70, gpuPowerW: 160, tokPerSec: 110 });
  assert.equal(d1.gear, mod.GEARS.TURBO_PEAK);
  assert.equal(d1.thermalSafe, true);
  assert.equal(d1.predictedTMemC, 60);

  // Predictive slope triggers THERMAL_GUARD (76 + (76-70)*1.5 = 85 >= 83)
  shifter.update({ tMemC: 70, tJunctionC: 75, gpuPowerW: 170, tokPerSec: 105 });
  const d3 = shifter.update({ tMemC: 76, tJunctionC: 80, gpuPowerW: 180, tokPerSec: 100 });
  assert.equal(d3.gear, mod.GEARS.THERMAL_GUARD);
  assert.equal(d3.reason, 'predictive_slope_thermal_guard');
  assert.equal(d3.predictedTMemC, 85);

  // Critical recovery on cap breach
  const d4 = shifter.update({ tMemC: 84, tJunctionC: 90, gpuPowerW: 190, tokPerSec: 90 });
  assert.equal(d4.gear, mod.GEARS.COOL_RECOVERY);
  assert.equal(d4.reason, 't_mem_cap_recovery');

  // Ring buffer wraparound order check (maxHistory = 3 -> ticks 2, 3, 4)
  const hist = shifter.getHistory();
  assert.deepEqual(hist.map(h => h.tick), [2, 3, 4]);

  // Cooldown step-up requires 2 consecutive cool ticks
  const d5 = shifter.update({ tMemC: 70, tJunctionC: 80, gpuPowerW: 140, tokPerSec: 95 });
  assert.equal(d5.gear, mod.GEARS.COOL_RECOVERY);
  assert.equal(d5.reason, 'cooldown_hold_pending');
  const d6 = shifter.update({ tMemC: 70, tJunctionC: 80, gpuPowerW: 140, tokPerSec: 95 });
  assert.equal(d6.gear, mod.GEARS.THERMAL_GUARD);
  assert.equal(d6.reason, 'cooldown_step_up');

  // Fail-closed on NaN telemetry
  const d7 = shifter.update({ tMemC: Number.NaN, tJunctionC: 70, gpuPowerW: 150 });
  assert.equal(d7.gear, mod.GEARS.COOL_RECOVERY);
  assert.equal(d7.telemetryValid, false);
  assert.equal(d7.efficiency.valid, false);

  shifter.reset();
  assert.equal(shifter.getState().tickCount, 0);
  assert.equal(shifter.getHistory().length, 0);
});

await runCase('radix_prefix_canonical', async () => {
  const mod = await import(modUrl('app/host/server/rx7800xt/radix-prefix-canonical.mjs'));
  const expectedExports = [
    'DEFAULT_CHUNK_SIZE',
    'DEFAULT_COMPACTOR_MAX_ENTRIES',
    'DEFAULT_MAX_CACHED_TOKENS',
    'DEFAULT_MAX_PARTIAL_TAILS_PER_NODE',
    'DEFAULT_MAX_SESSIONS',
    'DEFAULT_MAX_VIOLATIONS_PER_SESSION',
    'DEFAULT_SNAP_MAX_DISK_BYTES',
    'DEFAULT_SNAP_MAX_INDEX_ENTRIES',
    'DEFAULT_SNAP_MIN_TOKENS',
    'SessionPrefixGuard',
    'VRAM_USAGE_MIB',
    'WriteOnceToolCompactor',
    'canonicalJsonStringify',
    'canonicalizeSystemPrompt',
    'canonicalizeTools',
    'canonicalizeValue',
    'compactToolOutputDeterministic',
    'deterministicTokenize',
    'extractAndDeferVolatileMetadata',
    'normalizeLineEndings',
    'parseNonNegativeInt',
    'parsePositiveInt',
    'resolveEnvFingerprintString',
    'sha256Hex',
    'toRadixUnits',
  ].sort();
  assert.deepEqual(Object.keys(mod).sort(), expectedExports);

  // Bit-for-bit parity: canonicalJsonStringify(x) === JSON.stringify(canonicalizeValue(x))
  const circObj = {
    z: 1,
    a: [undefined, () => {}, Symbol('s'), null, -0, NaN, Infinity, 99n, new Date('2026-12-17T00:00:00.000Z'), new Date(NaN)],
    required: ['c', 'a', 'b'],
    nested: { required: ['b', 42, 'a'], skipFn: () => {}, skipUndef: undefined, ok: true },
    emptyArr: [],
    emptyObj: {},
  };
  circObj.self = circObj;
  for (const sample of [
    null,
    undefined,
    true,
    false,
    0,
    -0,
    NaN,
    Infinity,
    42n,
    'hello "world"\n',
    [],
    {},
    circObj,
  ]) {
    assert.equal(mod.canonicalJsonStringify(sample), JSON.stringify(mod.canonicalizeValue(sample)));
  }

  // Bit-for-bit parity: zero-substring deterministicTokenize vs reference regex
  const REF_RE = /[\u3040-\u30ff\u3400-\u9fff]|[A-Za-z0-9_]+|[^\sA-Za-z0-9_\u3040-\u30ff\u3400-\u9fff]+|\s+/g;
  const refTokenize = (text) => {
    const norm = mod.normalizeLineEndings(text);
    if (!norm) return [];
    return (norm.match(REF_RE) ?? []).map((str) => {
      let h = 0x811c9dc5;
      for (let j = 0; j < str.length; j++) {
        h ^= str.charCodeAt(j);
        h = Math.imul(h, 0x01000193) >>> 0;
      }
      return h;
    });
  };
  for (const txt of [
    '',
    'Hello_World 123!!!',
    '日本語テストひらがなカタカナ\u3000全角スペース\u00a0NBSP\ufeffBOM',
    'line1\r\nline2\rline3\t\v\f  ---===>>> 🚀🎉',
    'function foo(x_1, y_2) { return x_1 + y_2; }\n',
  ]) {
    assert.deepEqual(mod.deterministicTokenize(txt), refTokenize(txt));
  }

  // Volatile metadata pre-filter & extraction parity
  assert.equal(mod.extractAndDeferVolatileMetadata('plain immutable prompt').volatileCount, 0);
  const headingMeta = mod.extractAndDeferVolatileMetadata('Intro\n## Current Time\n2026-12-17\n# Stable');
  assert.equal(headingMeta.volatileCount, 1);
  assert.equal(headingMeta.stableText, 'Intro\n# Stable');
  const jpColonMeta = mod.extractAndDeferVolatileMetadata('Body\n現在時刻：2026-12-17 17:00\nTail');
  assert.equal(jpColonMeta.volatileCount, 1);
  assert.equal(jpColonMeta.stableText, 'Body\nTail');

  // WriteOnceToolCompactor LRU eviction + verifyByteIdentical fast-path
  const woc = new mod.WriteOnceToolCompactor({ maxEntries: 2, maxChars: 256 });
  const a = woc.compact('k1', 'short output 1');
  woc.compact('k2', 'short output 2');
  assert.equal(woc.verifyByteIdentical('k1', a.text), true); // touches k1 -> k2 is oldest
  assert.equal(woc.verifyByteIdentical('k1', 'mismatch'), false);
  woc.compact('k3', 'short output 3'); // evicts k2
  assert.equal(woc.has('k2'), false);
  assert.equal(woc.has('k1'), true);
  assert.equal(woc.has('k3'), true);
  assert.equal(woc.stats().evictions, 1);

  // SessionPrefixGuard O(1) violation ring buffer wraparound order & LRU session eviction
  const guard = new mod.SessionPrefixGuard({ maxSessions: 2, maxViolationsPerSession: 3 });
  guard.enforce('s1', { reasoning_effort: 'high' });
  guard.enforce('s1', { reasoning_effort: 'low' });
  guard.enforce('s1', { reasoning_effort: 'medium' });
  guard.enforce('s1', { reasoning_effort: 'minimal' });
  guard.enforce('s1', { reasoning_effort: 'none' });
  const s1State = guard.getSessionState('s1');
  assert.deepEqual(s1State.violations.map(v => v.requested), ['medium', 'minimal', 'none']);
  guard.enforce('s2', { reasoning_effort: 'high' });
  guard.enforce('s3', { reasoning_effort: 'high' });
  assert.equal(guard.getSessionState('s1'), null);
  assert.equal(guard.stats().activeSessions, 2);
});

process.stdout.write('\n' + '__STRATA_R59_S10_BATCH__:' + JSON.stringify(results) + '\n');
"""


class TestRx7800xtHostBrowserSseCanonicalInvariants(unittest.TestCase):
    _batch_results: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            [
                "node",
                "--experimental-vm-modules",
                "--input-type=module",
                "-e",
                _BATCHED_NODE_SCRIPT,
                str(REPO_ROOT),
                json.dumps(list(OWNED_MJS_PATHS)),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Batched Node check failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith(_BATCH_SENTINEL):
                payload = json.loads(line[len(_BATCH_SENTINEL) :])
                break
        if payload is None:
            raise AssertionError(f"Missing batch sentinel in Node output:\n{proc.stdout}\n{proc.stderr}")
        cls._batch_results = payload

    def test_all_owned_mjs_modules_parse_cleanly(self) -> None:
        syntax = self._batch_results.get("syntax", {})
        for rel in OWNED_MJS_PATHS:
            entry = syntax.get(rel, {})
            self.assertTrue(entry.get("ok"), f"{rel}: {entry.get('error', 'missing syntax result')}")

    def test_static_optimization_invariants(self) -> None:
        vb_src = read_repo_text("app/host/server/visual-browser.mjs")
        for token in ("CHROME_BASE_ARGS", "EMPTY_OBJ", "resolveWorkspaceRoot", "activeSearcher"):
            self.assertIn(token, vb_src)

        sse_src = read_repo_text("app/host/server/rx7800xt/sse-guard.mjs")
        for token in ("EMPTY_OPTS", "SSE_LINE_SPLIT_RE", "writeSseEventInternal", "detachTriples"):
            self.assertIn(token, sse_src)

        trs_src = read_repo_text("app/host/server/rx7800xt/thermal-roofline-shifter.mjs")
        for token in (
            "computePowerEfficiencyScalar",
            "normalizeTelemetryInto",
            "evaluateDownshiftTargetInto",
            "normScratch",
            "downshiftScratch",
        ):
            self.assertIn(token, trs_src)

        can_src = read_repo_text("app/host/server/rx7800xt/radix-prefix-canonical.mjs")
        for token in (
            "canonicalJsonStringifyInternal",
            "applyVolatilePattern",
            "classifyTokenChar",
            "isJsWhitespace",
            "violationHead",
        ):
            self.assertIn(token, can_src)

    def test_visual_browser_runtime_parity(self) -> None:
        res = self._batch_results.get("visual_browser", {})
        self.assertTrue(res.get("ok"), res.get("error", "visual_browser failed"))

    def test_sse_guard_runtime_parity(self) -> None:
        res = self._batch_results.get("sse_guard", {})
        self.assertTrue(res.get("ok"), res.get("error", "sse_guard failed"))

    def test_thermal_roofline_shifter_runtime_parity(self) -> None:
        res = self._batch_results.get("thermal_roofline_shifter", {})
        self.assertTrue(res.get("ok"), res.get("error", "thermal_roofline_shifter failed"))

    def test_radix_prefix_canonical_runtime_parity(self) -> None:
        res = self._batch_results.get("radix_prefix_canonical", {})
        self.assertTrue(res.get("ok"), res.get("error", "radix_prefix_canonical failed"))


if __name__ == "__main__":
    unittest.main()
