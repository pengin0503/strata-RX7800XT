#!/usr/bin/env python3
"""Invariants and Node ESM behavioral parity tests for R57 Stream 10:
Desktop Host Runtime & Hardware Backend Optimization & Slimming.

Covers:
  - app/host/server/control-runtime.mjs
  - app/host/server/hardware.mjs
  - app/host/server/monitor.mjs
  - app/host/server/models.mjs
  - app/host/server/engine.mjs
"""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "app/host/server"
TARGET_FILES: tuple[str, ...] = (
    "control-runtime.mjs",
    "hardware.mjs",
    "monitor.mjs",
    "models.mjs",
    "engine.mjs",
)

_BATCH_SENTINEL = "__STRATA_S10_RESULT__:"

_BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const serverDir = process.argv[1];
const targetNames = JSON.parse(process.argv[2]);
const modUrl = name => pathToFileURL(path.join(serverDir, name)).href;

const results = { syntax: {} };

for (const name of targetNames) {
  const fullPath = path.join(serverDir, name);
  try {
    new vm.SourceTextModule(readFileSync(fullPath, 'utf8'), { identifier: fullPath });
    results.syntax[name] = { ok: true };
  } catch (err) {
    results.syntax[name] = { ok: false, error: String(err?.stack || err) };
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

await runCase('control_runtime', async () => {
  const mod = await import(modUrl('control-runtime.mjs'));

  assert.ok(mod.bundledPython('/opt/ctl', 'linux').endsWith(path.join('python', 'bin', 'python3')));
  assert.ok(mod.bundledPython('C:\\ctl', 'win32').endsWith(path.join('python', 'python.exe')));
  assert.equal(mod.componentsDirectory({ env: { STRATA_COMPONENTS_DIR: '/x/comp' } }), '/x/comp');

  // sourceServerEnvironment strips STRATA_API_KEY
  const srvEnv = mod.sourceServerEnvironment({ STRATA_API_KEY: 'secret', FOO: 'bar' });
  assert.equal('STRATA_API_KEY' in srvEnv, false);
  assert.equal(srvEnv.FOO, 'bar');
  assert.equal(srvEnv.PYTHONUTF8, '1');

  // controlEnvironment strips user Python vars and enforces STRATA_NO_ACQUIRE unless acquire=true
  const ctlEnv = mod.controlEnvironment({ dir: '/ctl' }, {
    env: { PYTHONPATH: '/bad', VIRTUAL_ENV: '/venv', STRATA_API_KEY: 'k', KEEP: '1' },
    components: '/comp/c',
  });
  assert.equal('PYTHONPATH' in ctlEnv, false);
  assert.equal('VIRTUAL_ENV' in ctlEnv, false);
  assert.equal('STRATA_API_KEY' in ctlEnv, false);
  assert.equal(ctlEnv.STRATA_NO_ACQUIRE, '1');
  assert.equal(ctlEnv.STRATA_EXIT_WITH_PARENT, undefined);
  assert.equal(ctlEnv.KEEP, '1');

  const acqEnv = mod.controlEnvironment({ dir: '/ctl' }, { env: {}, components: '/comp/c', acquire: true });
  assert.equal('STRATA_NO_ACQUIRE' in acqEnv, false);
  assert.equal(acqEnv.STRATA_EXIT_WITH_PARENT, '1');

  const instEnv = mod.installerEnvironment({ dir: '/ctl' }, { env: {}, components: '/comp/c', installDir: '/inst', modelPort: 9090 });
  assert.equal(instEnv.STRATA_CONTROL_INSTALL, '1');
  assert.equal(instEnv.STRATA_INSTALL_DIR, '/inst');
  assert.equal(instEnv.STRATA_MODEL_PORT, '9090');
  assert.equal(instEnv.STRATA_NO_DEFAULT_PORT, '1');

  assert.equal(mod.controlCallName(['runtime', 'stop', '--profile', 'web-1', '--wait', '30']), 'runtime stop (profile web-1)');
  assert.equal(mod.controlCallName(['runtime', 'stop', '--profile', '../evil']), 'runtime stop');

  // findControl deduplicates identical candidate dirs
  const tmp = mkdtempSync(path.join(os.tmpdir(), 's10-ctl-'));
  try {
    const ctlDir = path.join(tmp, 'control');
    mkdirSync(path.join(ctlDir, 'python', 'bin'), { recursive: true });
    mkdirSync(path.join(ctlDir, 'strata_control'), { recursive: true });
    writeFileSync(path.join(ctlDir, 'python', 'bin', 'python3'), '');
    writeFileSync(path.join(ctlDir, 'strata.py'), '');
    writeFileSync(path.join(ctlDir, 'BUNDLE.json'), '\uFEFF{"version":"0.2.19"}');
    let existsCalls = 0;
    const found = mod.findControl({
      env: { STRATA_CONTROL_DIR: ctlDir },
      platform: 'linux',
      hostDir: path.join(tmp, 'host'),
      components: path.join(tmp, 'empty-comp'),
      exists: p => { existsCalls++; return p.startsWith(ctlDir); },
    });
    assert.equal(found?.bundle?.version, '0.2.19');
    assert.equal(existsCalls, 3, 'duplicate STRATA_CONTROL_DIR and ../control should only be probed once');
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }

  // runCli JSONL streaming with multi-line chunk & O(last-line) result extraction
  const events = [];
  const fakeSpawn = () => {
    const child = Object.assign(new EventEmitter(), {
      stdout: new EventEmitter(),
      stderr: new EventEmitter(),
      kill() {},
    });
    queueMicrotask(() => {
      child.stdout.emit('data', 'noise\n{"event":"progress","done":1}\r\n{"event":"result","ok":true,"n":42}\n');
      child.stderr.emit('data', 'warn1\n\nfinal stderr line\r\n');
      child.emit('close', 0);
    });
    return child;
  };
  const runRes = await mod.runCli(
    { dir: '/tmp', python: 'python3', cli: '/tmp/strata.py' },
    ['update', '--output', 'jsonl'],
    { spawnProcess: fakeSpawn, onLine: ev => events.push(ev) },
  );
  assert.equal(runRes.code, 0);
  assert.equal(events.length, 2);
  assert.deepEqual(runRes.json, { event: 'result', ok: true, n: 42 });

  // createControl callOk & updateCheck dedup & moveModels/resumeModelsMove
  let calls = 0;
  const ctl = mod.createControl({
    control: { dir: '/tmp', python: 'python3', cli: '/tmp/strata.py', bundle: { version: '1.0.0' } },
    run: async (args) => {
      calls++;
      if (args[0] === 'update') return { code: 0, json: { ok: true, latest: '1.0.1' }, text: '', stderr: '' };
      if (args[0] === 'models' && args[1] === 'move') return { code: 0, json: { ok: true, event: 'result', moved: 1 }, text: '', stderr: '' };
      return { code: 0, json: { ok: true, args }, text: '', stderr: '' };
    },
  });
  const [u1, u2] = await Promise.all([ctl.updateCheck({ feed: 'f' }), ctl.updateCheck({ feed: 'f' })]);
  assert.equal(calls, 1);
  assert.equal(u1.latest, '1.0.1');
  assert.equal(u2.latest, '1.0.1');
  assert.equal((await ctl.engines()).ok, true);
  assert.equal((await ctl.rollbackEngine()).ok, true);
  assert.equal((await ctl.moveModels('/a', '/b')).moved, 1);
  assert.equal((await ctl.resumeModelsMove('/a')).moved, 1);
});

await runCase('hardware', async () => {
  const mod = await import(modUrl('hardware.mjs'));
  assert.equal(mod.RTX_3060_SAFE_CUDA_CAP_MIB, 11264);
  assert.equal(mod.isRtx3060('NVIDIA GeForce RTX 3060'), true);
  assert.equal(mod.isRtx3060({ name: 'RX 7800 XT', arch: 'gfx1101' }), false);
  assert.equal(mod.isRtx3060({ name: 'GPU', arch: 'sm_86' }), true);

  const prev = process.env.STRATA_TEST_HARDWARE;
  try {
    process.env.STRATA_TEST_HARDWARE = JSON.stringify({
      totalGb: 64,
      freeGb: 48,
      gpus: [
        { id: 'amd:0', vendor: 'amd', name: 'AMD Radeon RX 7800 XT', vramGb: 16, backend: 'rocm', arch: 'gfx1101', unified: false },
        { id: 'nv:0', vendor: 'nvidia', name: 'NVIDIA GeForce RTX 3060', vramGb: 12, backend: 'cuda', arch: 'sm_86', unified: false },
      ],
    });
    mod.invalidate();
    assert.equal(mod.cachedHardware(), null);
    // Concurrent detect() calls coalesce onto one inflight probe
    const [h1, h2] = await Promise.all([mod.detect(), mod.detect()]);
    assert.equal(h1, h2, 'concurrent detect() must share the same inflight result');
    assert.equal(mod.cachedHardware(), h1);
    assert.equal(h1.accelerator.backend, 'rocm');
    assert.equal(h1.accelerator.multiGpu, true);
    assert.equal(h1.accelerator.discreteGpuCount, 2);
    assert.equal(h1.accelerator.combinedVramGb, 28);
    assert.equal(h1.accelerator.heterogeneousMultiGpu, true);
    assert.equal(h1.accelerator.secondaryGpus[0].safeCudaCapMib, 11264);
    assert.equal(h1.verdict.ok, true);
  } finally {
    if (prev === undefined) delete process.env.STRATA_TEST_HARDWARE;
    else process.env.STRATA_TEST_HARDWARE = prev;
    mod.invalidate();
  }
});

await runCase('monitor', async () => {
  const mod = await import(modUrl('monitor.mjs'));
  mod.setContextMax(32768);
  mod.setContext({ system: 1000, tools: 500, messages: 2500 });
  let snap = mod.snapshot();
  assert.equal(snap.context.usedTokens, 4000);
  assert.equal(snap.context.parts.tools, 500);

  mod.setRecordedContext({ tokensIn: 1200, tokensOut: 300, usageSource: 'engine', requestId: 'r1', sessionId: 's1' });
  snap = mod.snapshot();
  assert.equal(snap.context.usedTokens, 1500);
  assert.equal(snap.telemetry.context, 'engine');

  mod.resetContext();
  assert.equal(mod.snapshot().context.usedTokens, 0);

  mod.beginReading(100, 'm1');
  assert.equal(mod.snapshot().phase, 'reading');
  mod.progressReading(100);
  assert.equal(mod.snapshot().phase, 'thinking');
  mod.beginGenerating();
  mod.progressOutput(42);
  snap = mod.snapshot();
  assert.equal(snap.phase, 'generating');
  assert.equal(snap.generation.done, 42);
  mod.record({ tokensIn: 100, tokensOut: 40, ttftMs: 120, cachedTokens: 80, tps: 55.2 });
  snap = mod.snapshot();
  assert.equal(snap.totals.tokensIn, 100);
  assert.equal(snap.totals.tokensOut, 40);
  assert.equal(snap.totals.cachedTokens, 80);
  assert.equal(snap.totals.uncachedTokens, 20);
  assert.equal(snap.totals.avgTps, 55.2);
  assert.equal(snap.totals.ttftMs, 120);
  mod.queueWaiting(3);
  assert.equal(mod.snapshot().queue.waiting, 3);
  mod.idle();
  assert.equal(mod.snapshot().phase, 'idle');
  assert.equal(mod.currentOutputTps(), 0);
});

await runCase('models', async () => {
  const mod = await import(modUrl('models.mjs'));
  assert.equal(typeof mod.newDownloadId(), 'string');
  assert.equal(mod.pathFor(null), null);
  assert.equal(mod.isOnDisk('nonexistent-model-id'), false);
  assert.equal(mod.diskUsage('nonexistent-model-id'), 0);
  assert.equal(mod.runtimeState('nonexistent-model-id'), 'available');
  const lib = mod.library();
  assert.ok(Array.isArray(lib.variants));
  assert.equal(typeof lib.disk.usedGb, 'number');
  assert.equal(typeof lib.disk.freeGb, 'number');
  assert.equal(typeof mod.directoryBusy(), 'boolean');
});

await runCase('engine', async () => {
  const mod = await import(modUrl('engine.mjs'));
  mod.markRunning('rocm');
  let info = mod.engineInfo();
  assert.equal(info.running, true);
  assert.equal(info.backend, 'rocm');
  assert.equal(info.timer, undefined);
  mod.markStopped();
  assert.equal(mod.engineInfo().running, false);

  const list = mod.params();
  assert.ok(Array.isArray(list) && list.length > 0);
  const sampleParam = list.find(p => p.id.startsWith('sample.'));
  assert.equal(sampleParam?.applies, 'Next request');

  // predict with RX 7800 XT safeHipCapGb and multi-GPU CUDA vision note
  const hw = {
    memory: { totalGb: 64 },
    cpu: { cores: 8 },
    accelerator: {
      backend: 'rocm', usableVramGb: 16, unified: false, safeHipCapGb: 14.5,
      multiGpu: true, secondaryGpus: [{ backend: 'cuda', name: 'RTX 3060' }],
    },
  };
  const fakeVariant = { id: 'v1', label: 'TestModel', weightsGb: 13.5, kvKbPerToken: 64, contextMax: 32768, diskGb: 13.5 };
  const pred = mod.predict({ priority: 'coding', contextLength: '32k', readImages: true, gpuIdle: 'never' }, hw, fakeVariant, { 'ctx.kvMode': 'FP16' });
  assert.equal(pred.responseSpeed, 'Focused sampling');
  assert.ok(pred.notes.some(n => n.includes('Secondary CUDA GPU VRAM')));

  const val = await mod.validate({
    beginner: { priority: 'invalid-priority', contextLength: '32k', readImages: true, gpuIdle: 'never' },
    expert: [{ id: 'perf.threads', value: 1.5 }, { id: '__proto__', value: 'bad' }],
  });
  assert.equal(val.ok, false);
  assert.ok(val.issues.some(i => i.key === 'priority'));
  assert.ok(val.issues.some(i => i.key === 'readImages'));
  assert.ok(val.issues.some(i => i.key === 'perf.threads'));

  const exported = await mod.exportConfig();
  assert.equal(exported.schema, 'strata.engine/1');
  assert.equal(typeof exported.expert, 'object');
});

console.log('__STRATA_S10_RESULT__:' + JSON.stringify(results));
"""


class TestHostRuntimeHwInvariants(unittest.TestCase):
    _batch: dict

    @classmethod
    def setUpClass(cls) -> None:
        proc = subprocess.run(
            ["node", "--experimental-vm-modules", "--input-type=module", "-e", _BATCHED_NODE_SCRIPT, str(SERVER_DIR), json.dumps(list(TARGET_FILES))],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Batched Node check failed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        payload = None
        for line in proc.stdout.splitlines():
            if line.startswith(_BATCH_SENTINEL):
                payload = json.loads(line[len(_BATCH_SENTINEL):])
                break
        if payload is None:
            raise RuntimeError(f"Missing batch sentinel in stdout:\n{proc.stdout}\n{proc.stderr}")
        cls._batch = payload

    def test_syntax_all_target_modules(self) -> None:
        for name in TARGET_FILES:
            entry = self._batch["syntax"][name]
            self.assertTrue(entry["ok"], f"Syntax check failed for {name}: {entry.get('error')}")

    def test_runtime_behavior_cases(self) -> None:
        for case in ("control_runtime", "hardware", "monitor", "models", "engine"):
            entry = self._batch[case]
            self.assertTrue(entry["ok"], f"Behavioral test '{case}' failed: {entry.get('error')}")

    def test_static_optimization_and_safety_invariants(self) -> None:
        ctl_src = (SERVER_DIR / "control-runtime.mjs").read_text(encoding="utf-8")
        hw_src = (SERVER_DIR / "hardware.mjs").read_text(encoding="utf-8")
        mon_src = (SERVER_DIR / "monitor.mjs").read_text(encoding="utf-8")
        mod_src = (SERVER_DIR / "models.mjs").read_text(encoding="utf-8")
        eng_src = (SERVER_DIR / "engine.mjs").read_text(encoding="utf-8")

        # control-runtime.mjs: hoisted regexes/constants, O(last-line) scans, candidate dedup
        self.assertIn("STRIPPED_CONTROL_ENV_KEYS", ctl_src)
        self.assertIn("function lastJsonObjectLine(", ctl_src)
        self.assertIn("const seenDirs = new Set()", ctl_src)

        # hardware.mjs: inflight dedup & parallel Linux probes
        self.assertIn("let inflight = null;", hw_src)
        self.assertIn("if (inflight) return inflight;", hw_src)
        self.assertIn("const CPUINFO_BLOCK_RE =", hw_src)

        # monitor.mjs: cached topology index, zero-alloc aggregate, preserved test contracts
        self.assertIn("function getDeviceIndex(devices)", mon_src)
        self.assertIn("const ACTIVE_PHASES = new Set(", mon_src)
        self.assertIn("addEnergy(meteredPowerW(reportedPowerW(hardwareSnapshot().gpus)),", mon_src)
        self.assertIn("powerW:reportedPowerW(readings),powerLimitW:reportedPowerW(readings,'powerLimitW'),", mon_src)
        self.assertIn("STRATA_REAL_ENGINE==='1'&&Date.now()<drivesUntil&&Date.now()-hostStartedAt>DRIVES_AFTER_MS?readTemperatures()", mon_src)

        # models.mjs: single-pass disk helper & single-snapshot emitAndReturn
        self.assertIn("function variantDiskInfo(", mod_src)
        self.assertIn("function emitAndReturn()", mod_src)

        # engine.mjs: hoisted Sets/Objects, cached dynamic import, preserved locale-catalogs contract
        self.assertIn("const MAPPED_EXPERT_IDS = new Set(", eng_src)
        self.assertIn("const SAMPLING_FLAGS = new Set(", eng_src)
        self.assertIn("const EXPERT_LIMITS = Object.freeze(", eng_src)
        self.assertIn("async function getPathFor()", eng_src)
        self.assertIn("const addError = (key, message) => issues.push({ level: 'error', key, message: `${key}: ${message}` });", eng_src)


if __name__ == "__main__":
    unittest.main()
