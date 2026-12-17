#!/usr/bin/env python3
"""Invariants and Node ESM behavioral parity tests for R55 Stream 4:
RX 7800 XT Linux ROCm Telemetry, Ultra Telemetry KPIs & Thermal Roofline Shifter.

Covers model-agnostic and quant-agnostic optimizations in:
  - app/host/server/rx7800xt/linux-rocm-telemetry.mjs
  - app/host/server/rx7800xt/ultra-telemetry.mjs
  - app/host/server/rx7800xt/ultra-telemetry-kpis.mjs
  - app/host/server/rx7800xt/thermal-roofline-shifter.mjs
"""
from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RX_DIR = ROOT / "app/host/server/rx7800xt"
LINUX_ROCM_MJS = RX_DIR / "linux-rocm-telemetry.mjs"
ULTRA_TELEMETRY_MJS = RX_DIR / "ultra-telemetry.mjs"
ULTRA_KPIS_MJS = RX_DIR / "ultra-telemetry-kpis.mjs"
THERMAL_SHIFTER_MJS = RX_DIR / "thermal-roofline-shifter.mjs"

TARGET_MJS_FILES: tuple[Path, ...] = (
    LINUX_ROCM_MJS,
    ULTRA_TELEMETRY_MJS,
    ULTRA_KPIS_MJS,
    THERMAL_SHIFTER_MJS,
)

_BATCH_SENTINEL = "__STRATA_BATCH_RESULT__:"

_BATCHED_NODE_SCRIPT = r"""
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const rxDir = process.argv[1];
const targetNames = JSON.parse(process.argv[2]);
const modUrl = name => pathToFileURL(path.join(rxDir, name)).href;

const results = { syntax: {} };

for (const name of targetNames) {
  const fullPath = path.join(rxDir, name);
  try {
    const src = readFileSync(fullPath, 'utf8');
    new vm.SourceTextModule(src, { identifier: fullPath });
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

await runCase('linux_rocm_telemetry', async () => {
  const mod = await import(modUrl('linux-rocm-telemetry.mjs'));

  // 1. Scalar parsers & bounds
  assert.equal(mod.normalizeHexId(' 0x1002\n'), '0x1002');
  assert.equal(mod.normalizeHexId('747E'), '0x747e');
  assert.equal(mod.normalizeHexId('not-hex'), null);

  assert.equal(mod.parseStrictNumber('42.5'), 42.5);
  assert.equal(mod.parseStrictNumber(-0), 0);
  assert.equal(mod.parseStrictNumber('N/A'), null);
  assert.equal(mod.parseStrictNumber(-1), null);
  assert.equal(mod.parseStrictNumber(NaN), null);
  assert.equal(mod.parseStrictNumber(151, { min: 0, max: 150 }), null);

  assert.equal(mod.parsePpDpmSclkMhz('0: 500Mhz\n1: 2124Mhz *\n2: 2500Mhz\n'), 2124);
  assert.equal(mod.parsePpDpmSclkMhz('0: 500Mhz\n1: 2124Mhz\n'), null);

  // 2. NVIDIA CSV parsing
  const nv = mod.parseNvidiaSmiCsv(
    '0, NVIDIA GeForce RTX 3060, 00000000:08:00.0, 58, 112.4, 6144, 12288, 72, 1777\n' +
    '1, NVIDIA Mock, 00000000:09:00.0, [N/A], [Not Supported], 13000, 12288, 0, 1000\n'
  );
  assert.equal(nv.length, 2);
  assert.equal(nv[0].pciSlot, '0000:08:00.0');
  assert.equal(nv[0].vramUsedMiB, 6144);
  assert.equal(nv[1].tempC, null);
  assert.equal(nv[1].powerW, null);
  assert.equal(nv[1].vramUsedMiB, null); // > 1.05 * total rejected

  // 3. amd-smi & rocm-smi JSON parsing (rejects iGPU < 15 GiB)
  const amdJson = JSON.stringify([
    {
      bdf: '0000:0d:00.0',
      market_name: 'AMD Radeon Graphics',
      mem_usage: { total_vram: { value: 512, unit: 'MB' }, used_vram: { value: 120, unit: 'MB' } },
      temperature: { edge: { value: 40, unit: 'C' }, hotspot: { value: 45, unit: 'C' }, mem: { value: 44, unit: 'C' } },
      power: { socket_power: { value: 15, unit: 'W' } },
    },
    {
      bdf: '00000000:03:00.0',
      device_id: '0x747e',
      market_name: 'AMD Radeon RX 7800 XT',
      mem_usage: { total_vram: { value: 16, unit: 'GiB' }, used_vram: { value: 14336, unit: 'MiB' } },
      temperature: { edge: { value: 62000, unit: 'mC' }, hotspot: { value: 78, unit: '°C' }, mem: { value: 76, unit: 'C' } },
      power: { socket_power: { value: 195000, unit: 'mW' } },
      usage: { gfx_activity: { value: 94, unit: '%' } },
    },
  ]);
  const parsedAmd = mod.parseAmdSmiJson(amdJson, { pciSlot: '0000:03:00.0' });
  assert.equal(parsedAmd.edgeTempC, 62);
  assert.equal(parsedAmd.junctionTempC, 78);
  assert.equal(parsedAmd.tMemC, 76);
  assert.equal(parsedAmd.powerW, 195);
  assert.equal(parsedAmd.vramUsedMiB, 14336);
  assert.equal(parsedAmd.vramTotalMiB, 16384);
  assert.equal(parsedAmd.gpuBusyPercent, 94);
  assert.equal(parsedAmd.pciSlot, '0000:03:00.0');

  const rocmJson = JSON.stringify({
    card0: { 'PCI Bus': '0000:0d:00.0', 'VRAM Total Memory (B)': String(512 * 1024 * 1024) },
    card1: {
      'PCI Bus': '0000:03:00.0',
      'Device ID': '0x747e',
      'Temperature (Sensor edge) (C)': '60',
      'Temperature (Sensor junction) (C)': '77',
      'Temperature (Sensor memory) (C)': '74',
      'Average Graphics Package Power (W)': '188.5',
      'VRAM Total Memory (B)': String(16 * 1024 * 1024 * 1024),
      'VRAM Total Used Memory (B)': String(14000 * 1024 * 1024),
      'GPU use (%)': '88',
    },
  });
  const parsedRocm = mod.parseRocmSmiJson(rocmJson, { pciSlot: '0000:03:00.0' });
  assert.equal(parsedRocm.tMemC, 74);
  assert.equal(parsedRocm.powerW, 188.5);
  assert.equal(parsedRocm.vramUsedMiB, 14000);

  // 4. Synthetic sysfs + /proc/meminfo end-to-end test
  const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'r55-s4-sysfs-'));
  try {
    const drm = path.join(tmp, 'sys', 'class', 'drm');
    // card0: Ryzen iGPU (512 MiB) -> MUST be rejected
    await fs.mkdir(path.join(drm, 'card0', 'device'), { recursive: true });
    await fs.writeFile(path.join(drm, 'card0', 'device', 'vendor'), '0x1002\n');
    await fs.writeFile(path.join(drm, 'card0', 'device', 'device'), '0x164e\n');
    await fs.writeFile(path.join(drm, 'card0', 'device', 'uevent'), 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0d:00.0\n');
    await fs.writeFile(path.join(drm, 'card0', 'device', 'mem_info_vram_total'), String(512 * 1024 * 1024));

    // card1: Discrete RX 7800 XT (16 GiB, headless connectors)
    const dev1 = path.join(drm, 'card1', 'device');
    const hw1 = path.join(dev1, 'hwmon', 'hwmon3');
    await fs.mkdir(hw1, { recursive: true });
    await fs.writeFile(path.join(dev1, 'vendor'), '0x1002\n');
    await fs.writeFile(path.join(dev1, 'device'), '0x747e\n');
    await fs.writeFile(path.join(dev1, 'uevent'), 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n');
    await fs.writeFile(path.join(dev1, 'mem_info_vram_total'), String(16 * 1024 * 1024 * 1024));
    await fs.writeFile(path.join(dev1, 'mem_info_vram_used'), String(14336 * 1024 * 1024));
    await fs.writeFile(path.join(dev1, 'gpu_busy_percent'), '92\n');
    await fs.writeFile(path.join(dev1, 'pp_dpm_sclk'), '0: 500Mhz\n1: 2210Mhz *\n');
    await fs.writeFile(path.join(hw1, 'name'), 'amdgpu\n');
    await fs.writeFile(path.join(hw1, 'temp1_label'), 'edge\n');
    await fs.writeFile(path.join(hw1, 'temp2_label'), 'junction\n');
    await fs.writeFile(path.join(hw1, 'temp3_label'), 'mem\n');
    await fs.writeFile(path.join(hw1, 'temp1_input'), '61000\n');
    await fs.writeFile(path.join(hw1, 'temp2_input'), '79000\n');
    await fs.writeFile(path.join(hw1, 'temp3_input'), '76000\n');
    await fs.writeFile(path.join(hw1, 'power1_average'), '192000000\n');

    await fs.mkdir(path.join(drm, 'card1-DP-1'), { recursive: true });
    await fs.writeFile(path.join(drm, 'card1-DP-1', 'status'), 'disconnected\n');
    await fs.mkdir(path.join(drm, 'card1-HDMI-A-1'), { recursive: true });
    await fs.writeFile(path.join(drm, 'card1-HDMI-A-1', 'status'), 'disconnected\n');

    const meminfoPath = path.join(tmp, 'meminfo');
    await fs.writeFile(
      meminfoPath,
      'MemTotal:       33554432 kB\nMemFree:        10485760 kB\nMemAvailable:   16777216 kB\nSwapTotal:       8388608 kB\nSwapFree:        8388608 kB\n'
    );

    const reader = mod.createLinuxRocmTelemetryReader({
      sysRoot: path.join(tmp, 'sys'),
      procMeminfoPath: meminfoPath,
      now: () => new Date('2026-12-17T06:00:00.000Z'),
    });
    const snap = await reader.readSnapshot({ tokensPerSec: 85.0 });
    assert.equal(snap.source, 'sysfs');
    assert.equal(snap.profile, 'linux_rocm_headless');
    assert.equal(snap.vramCapMiB, 15872);
    assert.equal(snap.device.cardName, 'card1');
    assert.equal(snap.gpu.tMemC, 76);
    assert.equal(snap.gpu.powerW, 192);
    assert.equal(snap.gpu.sclkMhz, 2210);
    assert.equal(snap.system.zeroSsdCompliant, true);
    assert.equal(snap.health.ok, true);
    assert.equal(snap.health.failClosed, false);

    // Switch connector to connected -> display profile (15360 MiB)
    await fs.writeFile(path.join(drm, 'card1-DP-1', 'status'), 'connected\n');
    const snapDisp = await reader.readSnapshot({ tokensPerSec: 85.0 });
    assert.equal(snapDisp.profile, 'linux_rocm_display');
    assert.equal(snapDisp.vramCapMiB, 15360);
    assert.deepEqual(snapDisp.device.connectedConnectors, ['card1-DP-1']);

    // Swap usage > 0 -> zeroSsdCompliant === false
    await fs.writeFile(
      meminfoPath,
      'MemTotal:       33554432 kB\nMemAvailable:   16777216 kB\nSwapTotal:       8388608 kB\nSwapFree:        8388604 kB\n'
    );
    const memSwap = await mod.readProcMeminfo(meminfoPath);
    assert.equal(memSwap.zeroSsdCompliant, false);
    assert.ok(memSwap.swapUsedMiB > 0);
  } finally {
    await fs.rm(tmp, { recursive: true, force: true });
  }
});

await runCase('ultra_telemetry', async () => {
  const ut = await import(modUrl('ultra-telemetry.mjs'));

  // 1. All-GREEN single sample
  const green = ut.evaluateUltraTelemetry({
    timestampMs: 1700000000000,
    configuredCtxTokens: 512000,
    activeCtxTokens: 128000,
    ssdWriteBytes: 0,
    lcpMatchedTokens: 99999,
    totalPromptTokens: 100000,
    baselineThinkingTokens: 1000,
    actualThinkingTokens: 400,
    earlyExitCount: 3,
    qualityAlerts: 0,
    vramUsedMib: 14000,
    vramCapMib: 14848,
    residentExperts: 90,
    totalExperts: 100,
    totalRamGib: 32,
    freeRamGib: 10.5,
  });
  assert.equal(green.overall.level, 'GREEN');
  assert.equal(green.overall.allGreen, true);
  assert.equal(green.overall.achievedCount, 5);
  assert.equal(green.alerts.length, 0);
  assert.equal(green.drawer.achieved_kpis, '5/5');

  // 2. RED alerts & sorting (VRAM cap exceeded + 0-SSD violation + quality alert + RAM critical)
  const red = ut.evaluateUltraTelemetry({
    configuredCtxTokens: 512000,
    ssdWriteBytes: 4096,
    lcpMatchedTokens: 99000,
    totalPromptTokens: 100000,
    missReasons: ['Tool-Schema Change', { reason: 'timestamp nonce', count: 3 }],
    baselineThinkingTokens: 1000,
    actualThinkingTokens: 400,
    qualityAlerts: 2,
    vramUsedMib: 15200,
    vramCapMib: 16000, // clamped to 14848
    freeRamGib: 4.2,
  });
  assert.equal(red.overall.level, 'RED');
  assert.equal(red.kpis.vramPacking.vramCapMib, 14848);
  assert.equal(red.kpis.vramPacking.capExceeded, true);
  assert.equal(red.kpis.context.zeroSsdMaintained, false);
  assert.equal(red.kpis.cacheHit.topMissReason, 'timestamp_nonce');
  assert.equal(red.drawer.critical_count, 5);

  // 3. Rolling window ring-buffer wrap-around, maxWindowMs expiry, pushBatch truncation, reset
  let fakeNow = 10000;
  const agg = ut.createUltraTelemetryAggregator({
    windowSize: 4,
    maxWindowMs: 5000,
    maxBatchSize: 5,
    now: () => fakeNow,
  });

  // Push 10 samples via batch -> truncated to 5, then ring holds last 4
  const batch = Array.from({ length: 10 }, (_, i) => ({
    timestampMs: 10000 + i * 100,
    configuredCtxTokens: 512000,
    lcpMatchedTokens: 99999,
    totalPromptTokens: 100000,
    baselineThinkingTokens: 1000,
    actualThinkingTokens: 450,
    vramUsedMib: 13500 + i * 50,
    freeRamGib: 8.0 - i * 0.1,
  }));
  const bRes = agg.pushBatch(batch);
  assert.equal(bRes.dropped, 5);
  assert.equal(bRes.ingested, 5);
  assert.equal(agg.getSampleCount(), 4);

  fakeNow = 10900;
  const snap = agg.getSnapshot();
  assert.equal(snap.window.sampleCount, 4);
  assert.equal(snap.window.spanMs, 300); // timestamps 10600..10900
  assert.equal(snap.kpis.vramPacking.peakVramUsedMib, 13950);
  assert.equal(snap.kpis.hostRamHeadroom.minFreeRamGib, 7.1);
  assert.equal(snap.overall.level, 'GREEN');

  // Advance clock past maxWindowMs -> all 4 entries expire
  fakeNow = 20000;
  const emptySnap = agg.getSnapshot();
  assert.equal(emptySnap.window.sampleCount, 0);
  assert.equal(emptySnap.overall.level, 'UNKNOWN');

  agg.reset();
  assert.equal(agg.getSampleCount(), 0);
});

await runCase('thermal_roofline_shifter', async () => {
  const tprs = await import(modUrl('thermal-roofline-shifter.mjs'));

  // 1. Power efficiency valid & fail-closed
  const eff = tprs.computePowerEfficiency({ tokPerSec: 100, gpuPowerW: 200, cpuPowerW: 50 });
  assert.equal(eff.valid, true);
  assert.equal(eff.totalPowerW, 250);
  assert.equal(eff.tokPerWatt, 0.4);
  assert.equal(eff.gpuTokPerWatt, 0.5);

  const effBad = tprs.computePowerEfficiency({ tokPerSec: 0, gpuPowerW: 200 });
  assert.equal(effBad.valid, false);
  assert.equal(effBad.jpyPer1MTokens, Infinity);

  // 2. Proactive downshift, predictive guard, hysteresis, cooldown 1-step upshift, ring wrap, fail-closed
  const shifter = tprs.createThermalRooflineShifter({
    cooldownHoldTicks: 2,
    maxHistory: 5,
  });

  let d = shifter.update({ tMemC: 60, tJunctionC: 70, gpuPowerW: 160, tokPerSec: 95 });
  assert.equal(d.gear, 'TURBO_PEAK');
  assert.equal(d.prefillTile, '128x64');
  assert.equal(d.targetPptW, 212);
  assert.equal(d.reason, 'turbo_nominal');

  // Warm into OPTIMAL_EFFICIENCY
  d = shifter.update({ tMemC: 75, tJunctionC: 82, gpuPowerW: 185, tokPerSec: 92 });
  assert.equal(d.gear, 'OPTIMAL_EFFICIENCY');
  assert.equal(d.reason, 'roofline_optimal_efficiency');

  // Rapid rise triggers predictive THERMAL_GUARD (78 + (78-75)*1.5 = 82.5 < 83; 79 + (79-75)*1.5 = 85 >= 83)
  d = shifter.update({ tMemC: 79, tJunctionC: 85, gpuPowerW: 190, tokPerSec: 90 });
  assert.equal(d.gear, 'THERMAL_GUARD');
  assert.equal(d.prefillTile, '64x64');
  assert.equal(d.cpuWorkers, 4);
  assert.equal(d.reason, 'predictive_slope_thermal_guard');

  // Breach T_mem >= 84 -> COOL_RECOVERY
  d = shifter.update({ tMemC: 84, tJunctionC: 92, gpuPowerW: 195, tokPerSec: 85 });
  assert.equal(d.gear, 'COOL_RECOVERY');
  assert.equal(d.reason, 't_mem_cap_recovery');

  // Hysteresis deadband (80 > exitRecoveryTMemC=78) -> hold
  d = shifter.update({ tMemC: 80, tJunctionC: 88, gpuPowerW: 160, tokPerSec: 86 });
  assert.equal(d.gear, 'COOL_RECOVERY');
  assert.equal(d.reason, 'hysteresis_hold');

  // Cool below exitRecovery (<= 78): 1st tick pending, 2nd tick steps up 1 gear to THERMAL_GUARD
  d = shifter.update({ tMemC: 72, tJunctionC: 80, gpuPowerW: 150, tokPerSec: 88 });
  assert.equal(d.gear, 'COOL_RECOVERY');
  assert.equal(d.reason, 'cooldown_hold_pending');
  assert.equal(d.cooldownHold.heldTicks, 1);

  d = shifter.update({ tMemC: 70, tJunctionC: 78, gpuPowerW: 145, tokPerSec: 89 });
  assert.equal(d.gear, 'THERMAL_GUARD');
  assert.equal(d.reason, 'cooldown_step_up');

  // Fail-closed on NaN telemetry -> immediate COOL_RECOVERY
  d = shifter.update({ tMemC: NaN, tJunctionC: 75, gpuPowerW: 150, tokPerSec: 85 });
  assert.equal(d.gear, 'COOL_RECOVERY');
  assert.equal(d.telemetryValid, false);
  assert.equal(d.thermalSafe, false);
  assert.equal(d.reason, 'fail_closed_invalid_t_mem');

  // Ring buffer wrap-around: 8 ticks pushed, maxHistory=5 -> ticks 4..8 in exact order
  const hist = shifter.getHistory();
  assert.equal(hist.length, 5);
  assert.deepEqual(hist.map((h) => h.tick), [4, 5, 6, 7, 8]);
  assert.equal(shifter.getState().historyLength, 5);

  shifter.reset();
  assert.equal(shifter.getState().gear, 'TURBO_PEAK');
  assert.equal(shifter.getState().historyLength, 0);
  assert.deepEqual(shifter.getHistory(), []);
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
            json.dumps([p.name for p in TARGET_MJS_FILES]),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Batched Node ESM verification failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(_BATCH_SENTINEL):
            return json.loads(line[len(_BATCH_SENTINEL):])
    raise AssertionError(f"Missing batch result sentinel in stdout:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


class TestRx7800XtHostTelemetryInvariants(unittest.TestCase):
    _batch_results: dict = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls._batch_results = _run_batched_node()

    def test_node_syntax_check_all_targets(self) -> None:
        syntax = self._batch_results.get("syntax", {})
        for path in TARGET_MJS_FILES:
            self.assertTrue(path.is_file(), f"Missing target file: {path}")
            entry = syntax.get(path.name, {})
            self.assertTrue(
                entry.get("ok"),
                f"node syntax check failed for {path.name}: {entry.get('error', 'missing result')}",
            )

    def test_static_hoisting_and_o1_ring_buffer_invariants(self) -> None:
        lrt_src = LINUX_ROCM_MJS.read_text(encoding="utf-8")
        ut_src = ULTRA_TELEMETRY_MJS.read_text(encoding="utf-8")
        kpis_src = ULTRA_KPIS_MJS.read_text(encoding="utf-8")
        tprs_src = THERMAL_SHIFTER_MJS.read_text(encoding="utf-8")

        # Hoisted regexes and constant lookup tables in linux-rocm-telemetry.mjs
        for token in (
            "const RE_HEX_PREFIXED =",
            "const RE_MEMINFO_LINE =",
            "const RE_SCLK_MHZ =",
            "const AMD_SMI_MEM_UNIT_TO_MIB =",
            "const AMD_SMI_POWER_UNIT_TO_W =",
            "const AMD_SMI_TEMP_UNITS =",
            "const MEMINFO_TARGET_KEYS =",
            "const CORE_TELEMETRY_FIELDS =",
            "async function scanDrmCards(",
        ):
            self.assertIn(token, lrt_src, f"Missing hoisted symbol {token} in linux-rocm-telemetry.mjs")

        # Hoisted regexes and precomputed target constants in ultra-telemetry-kpis.mjs
        for token in (
            "const RE_CONTROL_CHARS =",
            "const RE_WHITESPACE_OR_HYPHEN =",
            "const TARGET_HIT_RATE_PCT =",
            "const TARGET_THINKING_REDUCTION_PCT =",
        ):
            self.assertIn(token, kpis_src, f"Missing hoisted symbol {token} in ultra-telemetry-kpis.mjs")

        # O(1) circular ring buffers (no O(N) Array.splice(0, ...) head shifts)
        self.assertNotIn("entries.splice(0,", ut_src)
        self.assertIn("const ring = new Array(safeWindowSize);", ut_src)
        self.assertNotIn("history.splice(0,", tprs_src)
        self.assertIn("const historyRing = new Array(maxHistory);", tprs_src)

        # Precomputed gear profiles and hold reasons in thermal-roofline-shifter.mjs
        for token in (
            "const GEAR_INDEX_BY_NAME =",
            "const HOLD_REASONS =",
            "const DEFAULT_THRESHOLD_KEYS =",
            "const gearProfiles =",
            "const gearTargetPptW =",
        ):
            self.assertIn(token, tprs_src, f"Missing precomputed symbol {token} in thermal-roofline-shifter.mjs")

        # Safety thresholds preserved verbatim
        self.assertIn("export const T_MEM_CAP_C = 84;", tprs_src)
        self.assertIn("export const T_JUNCTION_WARN_C = 100;", tprs_src)
        self.assertIn("export const T_JUNCTION_CRIT_C = 110;", tprs_src)
        self.assertIn("export const PPT_LIMIT_W = 212;", tprs_src)
        self.assertIn("export const JPY_PER_KWH = 31;", tprs_src)
        self.assertIn("VRAM_CAP_MIB: 14_848", kpis_src)
        self.assertIn("CONTEXT_TARGET_TOKENS: 512_000", kpis_src)
        self.assertIn("CACHE_HIT_TARGET_RATE: 0.99999", kpis_src)
        self.assertIn("vramCapMiB: 15360", lrt_src)
        self.assertIn("vramCapMiB: 15872", lrt_src)

    def test_linux_rocm_telemetry_behavioral_parity(self) -> None:
        res = self._batch_results.get("linux_rocm_telemetry", {})
        self.assertTrue(res.get("ok"), res.get("error", "linux_rocm_telemetry case failed"))

    def test_ultra_telemetry_and_kpis_behavioral_parity(self) -> None:
        res = self._batch_results.get("ultra_telemetry", {})
        self.assertTrue(res.get("ok"), res.get("error", "ultra_telemetry case failed"))

    def test_thermal_roofline_shifter_behavioral_parity(self) -> None:
        res = self._batch_results.get("thermal_roofline_shifter", {})
        self.assertTrue(res.get("ok"), res.get("error", "thermal_roofline_shifter case failed"))


if __name__ == "__main__":
    unittest.main()
