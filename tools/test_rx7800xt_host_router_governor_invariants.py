#!/usr/bin/env python3
"""Hardware-free structural, optimization, 0-SSD/VRAM safety, default-OFF opt-in,
and Node ESM behavioral parity tests for R55 Stream 3:
RX 7800 XT Host Router, Multitask Governor, RAM Guard & Opt-In Control.

Covers:
  - app/host/server/rx7800xt/router.mjs
  - app/host/server/rx7800xt/multitask-governor.mjs
  - app/host/server/rx7800xt/ram-guard.mjs
  - app/host/server/rx7800xt/optin-control.mjs
"""
from __future__ import annotations

import json
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RX_DIR = ROOT / "app" / "host" / "server" / "rx7800xt"

ROUTER_MJS = RX_DIR / "router.mjs"
GOVERNOR_MJS = RX_DIR / "multitask-governor.mjs"
RAM_GUARD_MJS = RX_DIR / "ram-guard.mjs"
OPTIN_MJS = RX_DIR / "optin-control.mjs"

OWNED_MJS = (
    ROUTER_MJS,
    GOVERNOR_MJS,
    RAM_GUARD_MJS,
    OPTIN_MJS,
)

_BATCH_SENTINEL = "__STRATA_BATCH_RESULT__:"
_BATCHED_CACHE: dict | None = None

_BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { EventEmitter } from 'node:events';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const repoRoot = process.argv[1];
const rxDir = process.argv[2];
const ownedNames = JSON.parse(process.argv[3]);
const modUrl = name => pathToFileURL(path.join(rxDir, name)).href;

const results = { syntax: {} };

for (const name of ownedNames) {
  const fullPath = path.join(rxDir, name);
  try {
    const src = fs.readFileSync(fullPath, 'utf8');
    new vm.SourceTextModule(src, { identifier: fullPath });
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

await runCase('ram_guard', async () => {
  const {
    VRAM_CAP_GIB,
    RAM_HARD_CAP_GIB,
    BLOCK_GTQ_SUGGESTION,
    parseLinuxMeminfoGiB,
    evaluateHysteresis,
    is940kK8v4Request,
    checkMemoryCaps,
    planEvictions,
    createRamGuard,
  } = await import(modUrl('ram-guard.mjs'));

  // 1. parseLinuxMeminfoGiB
  const mem = parseLinuxMeminfoGiB('MemTotal:       33554432 kB\nMemAvailable:   16777216 kB\n');
  assert.equal(mem.totalGiB, 32);
  assert.equal(mem.freeGiB, 16);
  assert.equal(mem.usedGiB, 16);
  assert.equal(mem.source, 'proc_meminfo');
  assert.equal(parseLinuxMeminfoGiB('invalid'), null);

  // 2. Hysteresis band transitions
  assert.equal(evaluateHysteresis(20.0, 'normal'), 'normal');
  assert.equal(evaluateHysteresis(24.0, 'normal'), 'soft_pressure');
  assert.equal(evaluateHysteresis(23.0, 'soft_pressure'), 'soft_pressure');
  assert.equal(evaluateHysteresis(22.5, 'soft_pressure'), 'normal');
  assert.equal(evaluateHysteresis(25.0, 'normal'), 'hard_refusal');
  assert.equal(evaluateHysteresis(23.0, 'hard_refusal'), 'soft_pressure');

  // 3. Caps check (primary VRAM, RAM, secondary GPU)
  assert.equal(checkMemoryCaps({ ramUsedGiB: 20, vramUsedGib: 14.5 }).ok, true);
  assert.equal(checkMemoryCaps({ ramUsedGiB: 20, vramUsedGib: 14.51 }).vramCapExceeded, true);
  assert.equal(checkMemoryCaps({ ramUsedGiB: 25.51, vramUsedGib: 10 }).ramCapExceeded, true);
  const secFail = checkMemoryCaps({ ramUsedGiB: 10, vramUsedGib: 10, secondaryVramUsedGib: 11.2 });
  assert.equal(secFail.ok, false);
  assert.equal(secFail.secondaryVramCapExceeded, true);

  // 4. Fast-path admitted with zero evictions
  const fast = planEvictions({ ramUsedGiB: 18.0, reqGiB: 2.0, workloads: [{ id: 'v1', kind: 'voice', idle: true, ramGiB: 1.0 }] });
  assert.equal(fast.admitted, true);
  assert.equal(fast.code, 'admitted');
  assert.equal(fast.evictions.length, 0);

  // 5. 5-step eviction order + mutex respecting secondary_cuda offload
  const workloads = [
    { id: 'rag-b', kind: 'rag', ramGiB: 0.6, lastUsedAt: 20 },
    { id: 'chat-late', kind: 'multi_chat', active: false, ramGiB: 0.5, lastUsedAt: 30 },
    { id: 'chat-early', kind: 'multi_chat', active: false, ramGiB: 0.5, lastUsedAt: 10 },
    { id: 'voice-idle', kind: 'voice', idle: true, ramGiB: 0.8, lastUsedAt: 5 },
    { id: 'vis-primary', kind: 'vision', ramGiB: 0.4, lastUsedAt: 15 },
    { id: 'vis-secondary', kind: 'vision', device: 'secondary_cuda', ramGiB: 0.4, lastUsedAt: 1 },
  ];
  const ev = planEvictions({
    ramUsedGiB: 24.2,
    reqGiB: 2.0,
    workloads,
    ctxTokens: 512000,
    requestModality: 'voice',
    secondaryGpuOffload: true,
  });
  assert.equal(ev.admitted, true);
  assert.equal(ev.code, 'admitted_with_eviction');
  assert.deepEqual(ev.evictions.map(e => [e.step, e.id]), [
    [1, 'voice-idle'],
    [2, 'chat-early'],
    [2, 'chat-late'],
    [4, 'vis-primary'],
  ]);

  // 6. 940k k8v4 refusal suggests Block-GTQ 3.5b
  assert.equal(is940kK8v4Request({ ctxTokens: 940000, kvCacheType: 'k8v4' }), true);
  const ref940 = planEvictions({ ramUsedGiB: 24.4, reqGiB: 1.5, ctxTokens: 940000, kvCacheType: 'k8v4' });
  assert.equal(ref940.admitted, false);
  assert.equal(ref940.code, 'refuse_940k_k8v4');
  assert.equal(ref940.suggestion, BLOCK_GTQ_SUGGESTION);

  // 7. createRamGuard fail-closed on throwing sampler
  const guard = createRamGuard({ sampleRamFn: () => { throw new Error('boom'); } });
  const st = guard.status();
  assert.equal(st.state, 'hard_refusal');
  assert.equal(st.usedGiB, RAM_HARD_CAP_GIB);
  assert.equal(st.invalidSample, true);

  return { vramCap: VRAM_CAP_GIB };
});

await runCase('multitask_governor', async () => {
  const {
    GOVERNOR_STATES,
    KV_FORMAT_BLOCK_GTQ,
    KV_FORMAT_K8V4,
    DEFAULT_CPU_WORKERS,
    THROTTLED_CPU_WORKERS,
    createMultitaskGovernor,
    analyzeForegroundWorkloads,
  } = await import(modUrl('multitask-governor.mjs'));

  // 1. Single-pass foreground workload analysis
  const fg = analyzeForegroundWorkloads([
    { id: 'g1', name: 'gradlew build', ramGiB: 2.0, cpuLoadPct: 75 },
    { id: 'b1', name: 'firefox', ramGiB: 1.5, cpuLoadPct: 10 },
    { id: 'off', name: 'vscode', active: false, ramGiB: 3.0 },
  ], 1.0);
  assert.equal(fg.activeCount, 2);
  assert.equal(fg.totalRamGiB, 3.5);
  assert.equal(fg.deltaRamGiB, 2.5);
  assert.equal(fg.hasHeavyDev, true);
  assert.equal(fg.hasHeavyForeground, true);
  assert.equal(fg.spikeDetected, true);
  assert.equal(fg.highCpuBuild, true);

  // 2. Stateful escalation, 4-step degradation, 0-SSD strict fail-closed, and step-by-step recovery
  const gov = createMultitaskGovernor({ recoveryHoldMs: 5000, maxHistoryEntries: 5 });

  // Escalate to critical via 0-SSD pagefile breach (strict invariant)
  const rCrit = gov.evaluate({
    nowMs: 1000,
    freeRamGiB: 5.5,
    vramUsedGiB: 14.2,
    pagefileUsedGiB: 0.1,
    ioReadMBps: 0,
    voiceOcrWorkers: [{ id: 'w1', kind: 'voice', idle: true, ramGiB: 0.8, vramGiB: 0.2, lastUsedAt: 10 }],
    conversationSlots: [{ id: 'slot/A', active: false, ramGiB: 1.2, vramGiB: 0.1, lastUsedAt: 5 }],
  });
  assert.equal(rCrit.state, GOVERNOR_STATES.CRITICAL);
  assert.equal(rCrit.invariants.zeroSsdOk, false);
  assert.equal(rCrit.inferenceProcessPreserved, true);
  const actNames = rCrit.actions.map(a => a.action);
  assert.deepEqual(actNames, [
    'release_idle_voice_ocr',
    'evict_inactive_slot_to_strata_snap',
    'propose_kv_format_switch',
    'throttle_cpu_workers',
  ]);
  assert.equal(rCrit.cpuWorkers, THROTTLED_CPU_WORKERS);
  assert.equal(rCrit.kvSwitchProposed, true);
  assert.equal(rCrit.actions.every(a => a.zeroSsdRead === true), true);

  // Step-by-step recovery: CRITICAL -> DEGRADED -> GUARDED -> NORMAL
  let r = gov.evaluate({ nowMs: 2000, freeRamGiB: 12.0, vramUsedGiB: 12.0, pagefileUsedGiB: 0, ioReadMBps: 0 });
  assert.equal(r.state, GOVERNOR_STATES.CRITICAL);
  assert.equal(r.transitionReason, 'recovery_hold_pending');

  r = gov.evaluate({ nowMs: 7000, freeRamGiB: 12.0, vramUsedGiB: 12.0, pagefileUsedGiB: 0, ioReadMBps: 0 });
  assert.equal(r.state, GOVERNOR_STATES.DEGRADED);

  r = gov.evaluate({ nowMs: 8000, freeRamGiB: 12.0, vramUsedGiB: 12.0, pagefileUsedGiB: 0, ioReadMBps: 0 });
  assert.equal(r.state, GOVERNOR_STATES.DEGRADED);
  r = gov.evaluate({ nowMs: 13000, freeRamGiB: 12.0, vramUsedGiB: 12.0, pagefileUsedGiB: 0, ioReadMBps: 0 });
  assert.equal(r.state, GOVERNOR_STATES.GUARDED);
  assert.equal(r.cpuWorkers, DEFAULT_CPU_WORKERS);
  assert.equal(r.kvSwitchProposed, false);

  r = gov.evaluate({ nowMs: 14000, freeRamGiB: 12.0, vramUsedGiB: 12.0, pagefileUsedGiB: 0, ioReadMBps: 0 });
  r = gov.evaluate({ nowMs: 19000, freeRamGiB: 12.0, vramUsedGiB: 12.0, pagefileUsedGiB: 0, ioReadMBps: 0 });
  assert.equal(r.state, GOVERNOR_STATES.NORMAL);
  assert.ok(r.actions.some(a => a.action === 'restore_strata_snap_slots'));
  assert.ok(r.actions.some(a => a.action === 'allow_voice_ocr_prewarm'));

  // 3. Ring-buffer history wrap-around parity (maxHistoryEntries = 5, 12 evaluations total)
  for (let t = 20000; t <= 24000; t += 1000) {
    gov.evaluate({ nowMs: t, freeRamGiB: 14.0, vramUsedGiB: 11.0, pagefileUsedGiB: 0, ioReadMBps: 0 });
  }
  const hist = gov.history;
  assert.equal(Array.isArray(hist), true);
  assert.equal(hist.length, 5);
  assert.equal(gov.getSnapshot().historyLength, 5);
  assert.deepEqual(hist.map(h => h.nowMs), [20000, 21000, 22000, 23000, 24000]);

  gov.reset();
  assert.equal(gov.history.length, 0);
  assert.equal(gov.getSnapshot().historyLength, 0);
  assert.equal(gov.state, GOVERNOR_STATES.NORMAL);

  return { kvRestore: KV_FORMAT_K8V4, kvBlockGtq: KV_FORMAT_BLOCK_GTQ };
});

await runCase('optin_control', async () => {
  const {
    OPTIN_FLAG_SPECS,
    OPTIN_PRESETS,
    validateOptinFlags,
    loadOptinFlags,
    saveOptinFlags,
    normalizeOptinFlagsWithDefaults,
    evaluateAbWinners,
    createOptinAbRunner,
  } = await import(modUrl('optin-control.mjs'));

  // 1. Default-OFF invariants
  for (const spec of OPTIN_FLAG_SPECS) {
    assert.equal(spec.defaultValue, '0');
    assert.equal(OPTIN_PRESETS.safe_default[spec.key], '0');
  }
  const defaults = normalizeOptinFlagsWithDefaults({});
  assert.equal(Object.values(defaults).every(v => v === '0'), true);
  assert.equal(Object.keys(defaults).length, OPTIN_FLAG_SPECS.length);

  // 2. Validation & persistence + UTF-8 BOM
  assert.throws(() => validateOptinFlags({ UNKNOWN_FLAG: '1' }));
  assert.throws(() => validateOptinFlags({ STRATA_Q8_INPLACE: '2' }));

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'r55-optin-'));
  try {
    const storePath = path.join(tmpDir, 'flags.json');
    saveOptinFlags({ STRATA_Q8_INPLACE: '1' }, storePath);
    assert.deepEqual(loadOptinFlags(storePath), { STRATA_Q8_INPLACE: '1' });
    // Write UTF-8 BOM and verify loadOptinFlags strips it
    const raw = fs.readFileSync(storePath, 'utf8');
    fs.writeFileSync(storePath, '\uFEFF' + raw, 'utf8');
    assert.deepEqual(loadOptinFlags(storePath), { STRATA_Q8_INPLACE: '1' });

    // 3. evaluateAbWinners strict gates & best-arm selection
    const report = {
      mode: 'execute',
      config: { runs: 3 },
      summary: {
        all_gates_passed: true,
        arms: [
          {
            arm: { name: 'baseline', is_baseline: true, env_overrides: {} },
            verdict: 'BASELINE',
            bit_exact_ok: true,
            zero_ssd_ok: true,
            all_runs_ok: true,
            runs_completed: 3,
            gate_failures: [],
          },
          {
            arm: { name: 'q8_inplace', env_overrides: { STRATA_Q8_INPLACE: '1' } },
            verdict: 'PROMOTE',
            status: 'PASS',
            bit_exact_ok: true,
            zero_ssd_ok: true,
            all_runs_ok: true,
            runs_completed: 3,
            gate_failures: [],
            gain_pct: 4.5,
          },
          {
            arm: { name: 'mmvq_faster', env_overrides: { STRATA_HIP_MMVQ_IL: '1' } },
            verdict: 'PROMOTE',
            status: 'PASS',
            bit_exact_ok: true,
            zero_ssd_ok: true,
            all_runs_ok: true,
            runs_completed: 3,
            gate_failures: [],
            gain_pct: 7.2,
          },
          {
            arm: { name: 'swap_bad', env_overrides: { STRATA_PCIE_FAST_LINK: '1' } },
            verdict: 'PROMOTE',
            status: 'PASS',
            bit_exact_ok: true,
            zero_ssd_ok: true,
            all_runs_ok: true,
            runs_completed: 3,
            gate_failures: [],
            pswpin_delta_total: 4,
            gain_pct: 20.0,
          },
          {
            arm: { name: 'uncontrolled', env_overrides: { STRATA_Q8_INPLACE: '1', ROGUE_ENV: '1' } },
            verdict: 'PROMOTE',
            status: 'PASS',
            bit_exact_ok: true,
            zero_ssd_ok: true,
            all_runs_ok: true,
            runs_completed: 3,
            gate_failures: [],
            gain_pct: 15.0,
          },
        ],
      },
    };
    const evaluated = evaluateAbWinners(report);
    assert.deepEqual(evaluated.winners, { STRATA_HIP_MMVQ_IL: '1' });
    assert.deepEqual(evaluated.summary.promotedArms, ['mmvq_faster']);
    assert.equal(evaluated.summary.allGatesPassed, true);
    const rejByName = Object.fromEntries(evaluated.rejected.map(r => [r.name, r.reasons]));
    assert.ok(rejByName.swap_bad.includes('swap_activity'));
    assert.ok(rejByName.uncontrolled.includes('uncontrolled_flags'));
    assert.ok(rejByName.q8_inplace.includes('not_best_measured_arm'));

    // 4. createOptinAbRunner CLI argument validation & bounded output buffer stress
    const runner = createOptinAbRunner({
      repoRoot,
      storePath,
      spawnFn: (_cmd, args) => {
        const child = new EventEmitter();
        child.stdout = new EventEmitter();
        child.stderr = new EventEmitter();
        const outIdx = args.indexOf('--out-json');
        const outPath = args[outIdx + 1];
        setImmediate(() => {
          for (let i = 0; i < 40; i++) {
            child.stdout.emit('data', Buffer.from('x'.repeat(4096)));
            child.stderr.emit('data', 'e'.repeat(4096));
          }
          fs.writeFileSync(outPath, JSON.stringify(report), 'utf8');
          child.emit('close', 0);
        });
        return child;
      },
    });
    const badArg = runner.start({ model: '-evil', runs: 3 });
    assert.equal(badArg.ok, false);
    assert.equal(badArg.error, 'invalid_argument');

    const started = runner.start({ model: 'dummy.gguf', runs: 3 });
    assert.equal(started.ok, true);
    const finalState = await started.done;
    assert.equal(finalState.status, 'completed');
    assert.deepEqual(finalState.winners, { STRATA_HIP_MMVQ_IL: '1' });

    // Existing store has STRATA_Q8_INPLACE='1' outside winner -> must reject untested_combination
    const blocked = await runner.applyWinners();
    assert.equal(blocked.ok, false);
    assert.equal(blocked.error, 'untested_combination');

    // Clear store to safe_default -> applyWinners succeeds
    saveOptinFlags(OPTIN_PRESETS.safe_default, storePath);
    const applied = await runner.applyWinners();
    assert.equal(applied.ok, true);
    assert.equal(applied.appliedCount, 1);
    assert.equal(applied.flags.STRATA_HIP_MMVQ_IL, '1');
    assert.equal(applied.flags.STRATA_Q8_INPLACE, '0');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

await runCase('router', async () => {
  const { createRx7800xtRouter } = await import(modUrl('router.mjs'));

  function mockReq(method, url, body, opts = {}) {
    const req = new EventEmitter();
    req.method = method;
    req.url = url;
    req.headers = opts.headers ?? {};
    req.socket = { remoteAddress: opts.remoteAddress ?? '127.0.0.1' };
    if (body !== undefined) req.body = body;
    return req;
  }

  function mockRes() {
    const res = new EventEmitter();
    res.headersSent = false;
    res.writableEnded = false;
    res.destroyed = false;
    res.statusCode = null;
    res.headers = {};
    res.chunks = [];
    res.writeHead = (status, headers) => {
      res.statusCode = status;
      res.headers = headers ?? {};
      res.headersSent = true;
    };
    res.write = (chunk) => {
      res.chunks.push(String(chunk));
      return true;
    };
    res.end = (chunk) => {
      if (chunk !== undefined) res.chunks.push(String(chunk));
      res.writableEnded = true;
    };
    res.json = () => JSON.parse(res.chunks.join(''));
    res.text = () => res.chunks.join('');
    return res;
  }

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'r55-router-'));
  try {
    const storePath = path.join(tmpDir, 'optin.json');
    let reloadCalls = 0;
    const router = createRx7800xtRouter({
      env: { STRATA_HC_Q8: '0' },
      platform: 'linux',
      optinStorePath: storePath,
      engineReloadHook: async () => {
        reloadCalls += 1;
        return { reloaded: true, reloadNote: 'ok' };
      },
      healthProvider: async () => ({ vramUsedGib: 11.2, zeroSsdOk: true }),
      linuxTelemetryProvider: async () => ({
        source: 'sysfs',
        gpu: { powerW: 185, tMemC: 72, vramUsedMiB: 11468, vramCapMiB: 15360 },
      }),
      ultraTelemetryProvider: async () => ({ configuredCtxTokens: 131072, activeCtxTokens: 16384 }),
    });

    // 1. Loopback-only enforcement
    const rNonLoop = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/health', undefined, { remoteAddress: '192.168.1.5' }), rNonLoop);
    assert.equal(rNonLoop.statusCode, 403);
    assert.equal(rNonLoop.json().error, 'loopback_only');

    const rFwd = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/health', undefined, { headers: { 'x-forwarded-for': '10.0.0.1' } }), rFwd);
    assert.equal(rFwd.statusCode, 403);

    // 2. 404 on unknown route / method
    const r404 = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/does-not-exist'), r404);
    assert.equal(r404.statusCode, 404);
    const rPut = mockRes();
    await router(mockReq('PUT', '/api/rx7800xt/health'), rPut);
    assert.equal(rPut.statusCode, 404);

    // 3. Health + Profiles switch & rollback
    const rHealth = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/health'), rHealth);
    assert.equal(rHealth.statusCode, 200);
    assert.equal(rHealth.json().zeroSsdOk, true);

    const rProfSet = mockRes();
    await router(mockReq('POST', '/api/rx7800xt/profiles', { activeId: 'vram_fast_256k' }), rProfSet);
    assert.equal(rProfSet.statusCode, 200);
    assert.equal(rProfSet.json().activeId, 'vram_fast_256k');

    const rProfRb = mockRes();
    await router(mockReq('POST', '/api/rx7800xt/profiles', { action: 'rollback' }), rProfRb);
    assert.equal(rProfRb.statusCode, 200);
    assert.equal(rProfRb.json().rolledBackTo, 'balanced_40_40_20');

    // 4. Opt-in flags default-OFF GET + preset POST + reload hook
    const rOptGet = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/optin-flags'), rOptGet);
    assert.equal(rOptGet.statusCode, 200);
    assert.equal(Object.values(rOptGet.json().flags).every(v => v === '0'), true);

    const rOptPost = mockRes();
    await router(mockReq('POST', '/api/rx7800xt/optin-flags', { preset: 'vram_saver', reload: true }), rOptPost);
    assert.equal(rOptPost.statusCode, 200);
    assert.equal(rOptPost.json().flags.STRATA_Q8_INPLACE, '1');
    assert.equal(rOptPost.json().reloaded, true);
    assert.equal(reloadCalls, 1);

    // 5. Governor status & evaluate
    const rGovEval = mockRes();
    await router(mockReq('POST', '/api/rx7800xt/governor/evaluate', {
      nowMs: 1000,
      freeRamGiB: 12.0,
      vramUsedGiB: 11.0,
      pagefileUsedGiB: 0,
      ioReadMBps: 0,
    }), rGovEval);
    assert.equal(rGovEval.statusCode, 200);
    assert.equal(rGovEval.json().state, 'normal');

    const rGovStat = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/governor/status'), rGovStat);
    assert.equal(rGovStat.statusCode, 200);
    assert.equal(rGovStat.json().historyLength, 1);

    // 6. Concurrent ultra telemetry aggregation
    const rUltra = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/ultra/telemetry'), rUltra);
    assert.equal(rUltra.statusCode, 200);
    assert.equal(rUltra.json().ok, true);
    assert.equal(rUltra.json().sources.telemetrySource, 'linux-sysfs');

    // 7. Voice event ring buffer wrap-around (>50 events -> last 10 returned in order)
    const rVoiceStart = mockRes();
    await router(mockReq('POST', '/api/rx7800xt/voice/start', {}), rVoiceStart);
    assert.equal(rVoiceStart.statusCode, 200);
    for (let i = 1; i <= 55; i++) {
      const rSpeak = mockRes();
      await router(mockReq('POST', '/api/rx7800xt/voice/speak', { text: `utterance-${i}` }), rSpeak);
      assert.equal(rSpeak.statusCode, 200);
    }
    const rVoiceEv = mockRes();
    await router(mockReq('GET', '/api/rx7800xt/voice/events?once=1'), rVoiceEv);
    assert.equal(rVoiceEv.statusCode, 200);
    const sseText = rVoiceEv.text();
    const dataLine = sseText.split('\n').find(l => l.startsWith('data: '));
    assert.ok(dataLine);
    const snapPayload = JSON.parse(dataLine.slice(6));
    assert.equal(snapPayload.recentEvents.length, 10);

    // 8. Payload too large (413) & invalid JSON (400)
    const r413 = mockRes();
    await router(mockReq('POST', '/api/rx7800xt/profiles', undefined, { headers: { 'content-length': String(2 * 1024 * 1024) } }), r413);
    assert.equal(r413.statusCode, 413);
    const r400 = mockRes();
    await router(mockReq('POST', '/api/rx7800xt/profiles', '{bad-json'), r400);
    assert.equal(r400.statusCode, 400);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

console.log('__STRATA_BATCH_RESULT__:' + JSON.stringify(results));
"""


def _get_batched_node_results() -> dict:
    global _BATCHED_CACHE
    if _BATCHED_CACHE is None:
        proc = subprocess.run(
            [
                "node",
                "--experimental-vm-modules",
                "--no-warnings",
                "--input-type=module",
                "-e",
                _BATCHED_NODE_SCRIPT,
                ROOT.as_posix(),
                str(RX_DIR),
                json.dumps([p.name for p in OWNED_MJS]),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Batched Node ESM parity script failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        parsed = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(_BATCH_SENTINEL):
                parsed = json.loads(line[len(_BATCH_SENTINEL):])
                break
        if parsed is None:
            raise AssertionError(f"Missing batch result sentinel in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        _BATCHED_CACHE = parsed
    return _BATCHED_CACHE


def _strip_js_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"(?<!:)//[^\n]*", "", src)
    return src


def _extract_fn_body(src: str, signature_prefix: str) -> str:
    idx = src.find(signature_prefix)
    if idx < 0:
        raise AssertionError(f"Signature not found: {signature_prefix}")
    paren_start = src.find("(", idx)
    search_from = idx
    if paren_start >= 0:
        pdepth = 0
        for j in range(paren_start, len(src)):
            if src[j] == "(":
                pdepth += 1
            elif src[j] == ")":
                pdepth -= 1
                if pdepth == 0:
                    search_from = j + 1
                    break
    brace_start = src.find("{", search_from)
    if brace_start < 0:
        raise AssertionError(f"Opening brace not found for: {signature_prefix}")
    depth = 0
    for i in range(brace_start, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[brace_start + 1 : i]
    raise AssertionError(f"Unclosed brace for: {signature_prefix}")


class TestNodeSyntaxCheck(unittest.TestCase):
    _batch_results: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._batch_results = _get_batched_node_results()

    def test_all_owned_mjs_pass_node_check(self) -> None:
        syntax = self._batch_results.get("syntax", {})
        for path in OWNED_MJS:
            self.assertTrue(path.is_file(), f"Missing owned file: {path}")
            entry = syntax.get(path.name, {})
            self.assertTrue(
                entry.get("ok"),
                f"node syntax check failed for {path.name}: {entry.get('error', 'missing result')}",
            )


class TestStaticOptimizationAndSafetyInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = {p.name: p.read_text(encoding="utf-8") for p in OWNED_MJS}
        cls.code = {name: _strip_js_comments(txt) for name, txt in cls.raw.items()}

    def test_router_o1_dispatch_ring_buffer_and_hoisted_constants(self) -> None:
        code = self.code["router.mjs"]
        self.assertIn("const JSON_RESPONSE_HEADERS = Object.freeze(", code)
        self.assertIn("const LINUX_ROCM_DEFAULT_ENTRIES = Object.freeze(", code)
        self.assertIn("const OPTIN_PRESET_KEYS = Object.freeze(", code)
        self.assertIn("const getRoutes = new Map([", code)
        self.assertIn("const postRoutes = new Map([", code)
        self.assertIn("const voiceEventRing = new Array(VOICE_EVENT_LOG_CAPACITY);", code)
        self.assertNotIn("voiceEventLog.shift()", code)
        # Ensure linear if/else route chain is gone from handleRx7800xtRoute
        handle_body = _extract_fn_body(code, "return async function handleRx7800xtRoute(")
        self.assertIn("routeTable.get(path)", handle_body)
        self.assertNotIn("if (method === 'GET' && path ===", handle_body)
        # Ensure single-chunk readJsonBody avoids Buffer.concat
        body_fn = _extract_fn_body(code, "async function readJsonBody(")
        self.assertIn("chunks.length === 1 ? chunks[0] : Buffer.concat(chunks, totalBytes)", body_fn)
        # Ensure loopback-only guard remains intact
        self.assertIn("isLoopbackReq(req)", handle_body)
        self.assertIn("403, { error: 'loopback_only' }", handle_body)

    def test_multitask_governor_o1_state_map_ring_history_and_hoisted_regexes(self) -> None:
        code = self.code["multitask-governor.mjs"]
        self.assertIn("const STATE_INDEX = new Map(", code)
        self.assertNotIn("STATE_ORDER.indexOf(", code)
        self.assertNotIn("STATE_ORDER.includes(", code)
        self.assertIn("const RE_MEM_TOTAL_KB =", code)
        self.assertIn("const RE_MEM_AVAILABLE_KB =", code)
        self.assertIn("const RE_SLOT_ID_INVALID =", code)
        self.assertIn("const RE_SLOT_ID_TRIM_UNDERSCORE =", code)
        self.assertIn("const RE_TRAILING_SLASHES =", code)
        self.assertIn("const VOICE_OCR_WORKER_KINDS = new Set(", code)
        self.assertIn("const historyRing = new Array(safeMaxHistory);", code)
        self.assertNotIn("history.splice(", code)
        self.assertNotIn("new Set(offloadedSlots.keys())", code)
        # Strict 0-SSD & VRAM caps preserved
        self.assertIn("export const VRAM_CAP_GIB = 14.50;", code)
        self.assertIn("export const PAGEFILE_CAP_GIB = 0;", code)
        self.assertIn("export const IO_READ_CAP_MBPS = 0;", code)
        self.assertIn("inferenceProcessPreserved: true", code)

    def test_ram_guard_hoisted_regexes_single_pass_and_caps(self) -> None:
        code = self.code["ram-guard.mjs"]
        self.assertIn("const RE_MEM_TOTAL_KB =", code)
        self.assertIn("const RE_MEM_AVAILABLE_KB =", code)
        self.assertIn("const RE_PROFILE_940K_K8V4 =", code)
        self.assertIn("const RE_KV_K8V4 =", code)
        # Single-pass partitioning in planEvictions (no repeated .filter() scans)
        plan_body = _extract_fn_body(code, "export function planEvictions(")
        self.assertNotIn(".filter(", plan_body)
        # Strict caps preserved
        self.assertIn("export const VRAM_CAP_GIB = 14.50;", code)
        self.assertIn("export const VRAM_CAP_MIB = 14848;", code)
        self.assertIn("export const RAM_HARD_CAP_GIB = 25.50;", code)
        self.assertIn("ADMISSION_MAX: 24.50", code)
        self.assertIn("HARD_REFUSE: 25.00", code)

    def test_optin_control_default_off_hoisted_sets_and_bounded_buffer(self) -> None:
        code = self.code["optin-control.mjs"]
        self.assertIn("const DEFAULT_OPTIN_FLAGS = Object.freeze(", code)
        self.assertIn("const TRUTHY_OPTIN_ENV_VALUES = new Set(", code)
        self.assertIn("const RE_UTF8_BOM =", code)
        self.assertIn("function createBoundedOutputBuffer(", code)
        self.assertNotIn("function appendBounded(", code)
        self.assertIn("shell: false", code)
        self.assertIn("renameSync(tmpPath, targetPath)", code)
        self.assertIn("mode: 0o600", code)
        # All specs must default to '0'
        default_vals = re.findall(r"defaultValue:\s*'([^']+)'", code)
        self.assertGreaterEqual(len(default_vals), 9)
        self.assertTrue(all(v == "0" for v in default_vals), f"Non-zero optin defaults found: {default_vals}")


class TestNodeEsmBehavioralParity(unittest.TestCase):
    _batch_results: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._batch_results = _get_batched_node_results()

    def test_ram_guard_parity_and_5_step_evictions(self) -> None:
        res = self._batch_results.get("ram_guard", {})
        self.assertTrue(res.get("ok"), res.get("error", "ram_guard case failed"))

    def test_multitask_governor_parity_ring_history_and_0ssd(self) -> None:
        res = self._batch_results.get("multitask_governor", {})
        self.assertTrue(res.get("ok"), res.get("error", "multitask_governor case failed"))

    def test_optin_control_default_off_and_ab_winner_gates(self) -> None:
        res = self._batch_results.get("optin_control", {})
        self.assertTrue(res.get("ok"), res.get("error", "optin_control case failed"))

    def test_router_o1_dispatch_voice_ring_optin_and_ultra_telemetry(self) -> None:
        res = self._batch_results.get("router", {})
        self.assertTrue(res.get("ok"), res.get("error", "router case failed"))


if __name__ == "__main__":
    unittest.main()
