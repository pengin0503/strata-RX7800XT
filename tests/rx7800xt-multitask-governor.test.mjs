import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import * as guard from '../app/host/server/rx7800xt/ram-guard.mjs';

import {
  TOTAL_DDR5_GIB,
  DEFAULT_RESERVED_FREE_RAM_GIB,
  HEAVY_DEV_RESERVED_FREE_RAM_GIB,
  VRAM_CAP_GIB,
  VRAM_CAP_MIB,
  PAGEFILE_CAP_GIB,
  IO_READ_CAP_MBPS,
  DEFAULT_CPU_WORKERS,
  THROTTLED_CPU_WORKERS,
  KV_512K_CTX_TOKENS,
  KV_FORMAT_K8V4,
  KV_FORMAT_BLOCK_GTQ,
  STRATA_SNAP_EXT,
  GOVERNOR_STATES,
  DEFAULT_RECOVERY_HOLD_MS,
  sampleHostMemoryGiB,
  classifyForegroundTask,
  analyzeForegroundWorkloads,
  resolveReservedFreeRamGiB,
  normalizeTelemetry,
  checkInvariants,
  createMultitaskGovernor,
} from '../app/host/server/rx7800xt/multitask-governor.mjs';

describe('multitask-governor: constants, workload classification & reserved free RAM', () => {
  it('exposes exact RX 7800 XT / 32 GiB DDR5 / 0-SSD invariants', () => {
    assert.equal(TOTAL_DDR5_GIB, 32.00);
    assert.equal(DEFAULT_RESERVED_FREE_RAM_GIB, 6.50);
    assert.equal(HEAVY_DEV_RESERVED_FREE_RAM_GIB, 8.50);
    assert.equal(VRAM_CAP_GIB, guard.VRAM_CAP_GIB);
    assert.equal(VRAM_CAP_MIB, guard.VRAM_CAP_MIB);
    assert.equal(PAGEFILE_CAP_GIB, 0);
    assert.equal(IO_READ_CAP_MBPS, 0);
    assert.equal(DEFAULT_CPU_WORKERS, 6);
    assert.equal(THROTTLED_CPU_WORKERS, 4);
    assert.equal(KV_512K_CTX_TOKENS, 512_000);
    assert.equal(KV_FORMAT_K8V4, 'k8v4');
    assert.equal(KV_FORMAT_BLOCK_GTQ, 'Block-GTQ 3.5b');
    assert.equal(STRATA_SNAP_EXT, '.strata-snap');

    const hostMem = sampleHostMemoryGiB();
    assert.equal(typeof hostMem.totalRamGiB, 'number');
    assert.ok(hostMem.totalRamGiB > 0);
    assert.ok(hostMem.freeRamGiB >= 0);
    assert.ok(hostMem.ramUsedGiB >= 0);
  });

  it('classifies IDE, NeoForge Gradle, RimWorld C#, browser, game, and voice/OCR workloads', () => {
    assert.equal(classifyForegroundTask({ name: 'gradlew neoforge build' }), 'gradle_neoforge');
    assert.equal(classifyForegroundTask({ process: 'dotnet', command: 'msbuild RimWorld.csproj' }), 'rimworld_csharp');
    assert.equal(classifyForegroundTask({ name: 'IntelliJ IDEA', process: 'idea64' }), 'ide');
    assert.equal(classifyForegroundTask({ name: 'Google Chrome', process: 'chrome' }), 'browser');
    assert.equal(classifyForegroundTask({ name: 'Minecraft ATM10', process: 'javaw' }), 'game');
    assert.equal(classifyForegroundTask({ name: 'Local OCR Worker' }), 'voice_ocr');
    assert.equal(classifyForegroundTask({ name: 'notepad.exe' }), 'other');

    const fgDev = analyzeForegroundWorkloads([
      { name: 'VSCode', process: 'code', ramGiB: 1.80 },
      { name: 'NeoForge Gradle Daemon', process: 'gradle', ramGiB: 3.20, cpuLoadPct: 75 },
    ], 1.00);
    assert.equal(fgDev.hasHeavyDev, true);
    assert.equal(fgDev.highCpuBuild, true);
    assert.equal(fgDev.totalRamGiB, 5.00);
    assert.equal(fgDev.deltaRamGiB, 4.00);
    assert.equal(fgDev.spikeDetected, true);

    const autoHeavy = resolveReservedFreeRamGiB({ profile: 'auto', foregroundAnalysis: fgDev });
    assert.deepEqual(autoHeavy, { mode: 'heavy_dev', reservedFreeRamGiB: 8.50 });

    const autoDefault = resolveReservedFreeRamGiB({
      profile: 'auto',
      foregroundAnalysis: analyzeForegroundWorkloads([{ name: 'Chrome', ramGiB: 1.20 }]),
    });
    assert.deepEqual(autoDefault, { mode: 'default', reservedFreeRamGiB: 6.50 });
  });
});

describe('multitask-governor: strict 0-SSD / VRAM within profile / Pagefile == 0 / IO Read == 0 invariants', () => {
  it('immediately escalates to critical on VRAM over budget, Pagefile > 0, IO Read > 0, or invalid telemetry', () => {
    const okSample = normalizeTelemetry({ ramUsedGiB: 22.00, vramUsedGiB: VRAM_CAP_GIB, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(checkInvariants(okSample, 6.50).ok, true);

    const vramBreach = normalizeTelemetry({ ramUsedGiB: 20.00, vramUsedGiB: VRAM_CAP_GIB + 1 / 1024, pagefileUsedGiB: 0, ioReadMBps: 0 });
    const vramCheck = checkInvariants(vramBreach, 6.50);
    assert.equal(vramCheck.ok, false);
    assert.equal(vramCheck.vramOk, false);
    assert.ok(vramCheck.violations.includes('vram_cap_exceeded'));

    const pfBreach = normalizeTelemetry({ ramUsedGiB: 20.00, vramUsedGiB: 12.00, pagefileUsedGiB: 0.01, ioReadMBps: 0 });
    const pfCheck = checkInvariants(pfBreach, 6.50);
    assert.equal(pfCheck.zeroSsdOk, false);
    assert.ok(pfCheck.violations.includes('pagefile_nonzero'));

    const ioBreach = normalizeTelemetry({ ramUsedGiB: 20.00, vramUsedGiB: 12.00, pagefileUsedGiB: 0, ioReadMBps: 0.5 });
    const ioCheck = checkInvariants(ioBreach, 6.50);
    assert.equal(ioCheck.zeroSsdOk, false);
    assert.ok(ioCheck.violations.includes('io_read_nonzero'));

    const small = normalizeTelemetry({ ramUsedGiB: 20, pagefileUsedGiB: 1 / 1024, ioReadMBps: 0.001 });
    assert.deepEqual(checkInvariants(small).violations, ['pagefile_nonzero', 'io_read_nonzero']);

    const gov = createMultitaskGovernor({ nowFn: () => 10_000 });
    const res = gov.evaluate({ ramUsedGiB: Number.NaN, vramUsedGiB: 12.00, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(res.state, GOVERNOR_STATES.CRITICAL);
    assert.equal(res.inferenceProcessPreserved, true);
    assert.ok(res.invariants.violations.includes('invalid_telemetry'));

    assert.throws(() => gov.evaluate({ nowMs: Number.NaN, ramUsedGiB: 20 }), RangeError);
  });
});

describe('multitask-governor: 4-state hysteresis & anti-chatter behavior', () => {
  it('escalates immediately across normal -> guarded -> degraded -> critical and resists boundary chatter', () => {
    let now = 1_000_000;
    const gov = createMultitaskGovernor({
      nowFn: () => now,
      recoveryHoldMs: DEFAULT_RECOVERY_HOLD_MS,
    });

    // 1. Nominal: free = 10.00 GiB (margin = +3.50 GiB) -> normal
    let r = gov.evaluate({ freeRamGiB: 10.00, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.NORMAL);
    assert.equal(r.maxAllowedRamUsedGiB, 25.50);

    // 2. Headroom drops below +1.50 GiB (free = 7.50, margin = +1.00) -> guarded
    now += 1000;
    r = gov.evaluate({ freeRamGiB: 7.50, vramUsedGiB: 12.80, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.GUARDED);

    // 3. Free recovers slightly to 8.20 (margin = +1.70 < +2.25 exit band) -> stays guarded (no chatter)
    now += 10_000;
    r = gov.evaluate({ freeRamGiB: 8.20, vramUsedGiB: 12.80, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.GUARDED);
    assert.equal(r.transitionReason, 'hysteresis_hold');

    // 4. Breaches 6.50 GiB reserve (free = 6.20, margin = -0.30) -> degraded
    now += 1000;
    r = gov.evaluate({ freeRamGiB: 6.20, vramUsedGiB: 13.80, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.DEGRADED);

    // 5. Severe deficit (free = 4.90, margin = -1.60 <= -1.50) -> critical
    now += 1000;
    r = gov.evaluate({ freeRamGiB: 4.90, vramUsedGiB: 14.10, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.CRITICAL);
    assert.equal(r.inferenceProcessPreserved, true);

    // 6. Stepwise recovery requires holding recovery margins for recoveryHoldMs
    // Eligible for critical -> degraded (margin >= -0.50, vram <= 14.25), starts hold timer
    now += 1000;
    r = gov.evaluate({ freeRamGiB: 10.50, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.CRITICAL);
    assert.equal(r.transitionReason, 'recovery_hold_pending');

    // Before holdMs elapses -> still critical
    now += 3000;
    r = gov.evaluate({ freeRamGiB: 10.50, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.CRITICAL);

    // After holdMs -> steps down 1 level: critical -> degraded
    now += 2000;
    r = gov.evaluate({ freeRamGiB: 10.50, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.DEGRADED);

    // Next hold cycle -> degraded -> guarded
    now += 1000;
    r = gov.evaluate({ freeRamGiB: 10.50, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.DEGRADED);
    now += DEFAULT_RECOVERY_HOLD_MS;
    r = gov.evaluate({ freeRamGiB: 10.50, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.GUARDED);

    // Final hold cycle -> guarded -> normal
    now += 1000;
    r = gov.evaluate({ freeRamGiB: 10.50, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.GUARDED);
    now += DEFAULT_RECOVERY_HOLD_MS;
    r = gov.evaluate({ freeRamGiB: 10.50, vramUsedGiB: 12.50, pagefileUsedGiB: 0, ioReadMBps: 0 });
    assert.equal(r.state, GOVERNOR_STATES.NORMAL);
  });
});

describe('multitask-governor: 4-step degradation ladder & auto-recovery E2E', () => {
  it('stops at Step 1 when releasing idle Voice/OCR is sufficient and never touches active Voice/OCR or active slots', () => {
    const gov = createMultitaskGovernor({ nowFn: () => 5000 });
    const res = gov.evaluate({
      freeRamGiB: 6.10, // deficit 0.40 GiB under 6.50 default reserve
      vramUsedGiB: 13.00,
      pagefileUsedGiB: 0,
      ioReadMBps: 0,
      voiceOcrWorkers: [
        { id: 'voice-active', kind: 'voice', idle: false, ramGiB: 1.00, vramGiB: 0.40, lastUsedAt: 100 },
        { id: 'ocr-idle-old', kind: 'ocr', idle: true, ramGiB: 0.60, vramGiB: 0.20, lastUsedAt: 50 },
        { id: 'voice-idle-new', kind: 'voice', idle: true, ramGiB: 0.80, vramGiB: 0.30, lastUsedAt: 200 },
      ],
      conversationSlots: [
        { id: 'chat-main', active: true, ramGiB: 2.00, lastUsedAt: 300 },
        { id: 'chat-bg', active: false, ramGiB: 1.50, lastUsedAt: 10 },
      ],
    });

    assert.equal(res.state, GOVERNOR_STATES.DEGRADED);
    assert.equal(res.inferenceProcessPreserved, true);
    assert.deepEqual(res.actions.map((a) => a.action), ['release_idle_voice_ocr']);
    assert.equal(res.actions[0].targetId, 'ocr-idle-old');
    assert.equal(res.projectedFreeRamGiB, 6.70);
    assert.equal(res.cpuWorkers, 6);
    assert.equal(res.kvSwitchProposed, false);
  });

  it('executes full 4-step degradation during NeoForge Gradle / RimWorld C# build and auto-recovers after build finishes', () => {
    let now = 2_000_000;
    const gov = createMultitaskGovernor({
      nowFn: () => now,
      recoveryHoldMs: 5_000,
      snapDir: 'cache/strata-snaps',
    });

    const workers = [
      { id: 'ocr-idle', kind: 'ocr', idle: true, ramGiB: 0.50, vramGiB: 0.20, lastUsedAt: 10 },
      { id: 'voice-idle', kind: 'voice', idle: true, ramGiB: 0.60, vramGiB: 0.20, lastUsedAt: 20 },
      { id: 'voice-live', kind: 'voice', idle: false, ramGiB: 0.80, vramGiB: 0.30, lastUsedAt: 30 },
    ];
    const slots = [
      { id: 'slot-active-512k', active: true, ramGiB: 4.00, vramGiB: 2.00, lastUsedAt: 500 },
      { id: 'slot-bg-rimworld', active: false, ramGiB: 1.10, vramGiB: 0.00, lastUsedAt: 100 },
      { id: 'slot-bg-minecraft', active: false, ramGiB: 0.90, vramGiB: 0.00, lastUsedAt: 200 },
    ];

    // Heavy dev session begins: IDE + Minecraft NeoForge Gradle + RimWorld C# build
    // Auto reserve jumps 6.50 -> 8.50 GiB; free RAM drops to 5.00 GiB (margin -3.50 -> critical)
    const heavyRes = gov.evaluate({
      freeRamGiB: 5.00,
      vramUsedGiB: 14.30,
      pagefileUsedGiB: 0,
      ioReadMBps: 0,
      ctxTokens: 512_000,
      kvFormat: 'k8v4',
      foregroundTasks: [
        { name: 'VSCode', process: 'code', ramGiB: 1.80, cpuLoadPct: 15 },
        { name: 'Minecraft NeoForge Gradle', process: 'gradlew', ramGiB: 3.40, cpuLoadPct: 80 },
        { name: 'RimWorld C# Build', process: 'dotnet', ramGiB: 1.20, cpuLoadPct: 55 },
      ],
      voiceOcrWorkers: workers,
      conversationSlots: slots,
    });

    assert.equal(heavyRes.reserveMode, 'heavy_dev');
    assert.equal(heavyRes.reservedFreeRamGiB, 8.50);
    assert.equal(heavyRes.maxAllowedRamUsedGiB, 23.50);
    assert.equal(heavyRes.state, GOVERNOR_STATES.CRITICAL);
    assert.equal(heavyRes.inferenceProcessPreserved, true);
    assert.equal(heavyRes.invariants.zeroSsdOk, true);
    assert.equal(heavyRes.invariants.vramOk, true);

    // Verify all 4 degradation steps fired in deterministic order without touching active voice/slot
    const steps = heavyRes.actions.map((a) => a.step);
    assert.deepEqual(steps, [1, 1, 2, 2, 3, 4]);

    const step1Targets = heavyRes.actions.filter((a) => a.step === 1).map((a) => a.targetId);
    assert.deepEqual(step1Targets, ['ocr-idle', 'voice-idle']);

    const step2Actions = heavyRes.actions.filter((a) => a.step === 2);
    assert.deepEqual(
      step2Actions.map((a) => ({ id: a.targetId, snapPath: a.snapPath, zeroSsdRead: a.zeroSsdRead })),
      [
        { id: 'slot-bg-rimworld', snapPath: 'cache/strata-snaps/slot-bg-rimworld.strata-snap', zeroSsdRead: true },
        { id: 'slot-bg-minecraft', snapPath: 'cache/strata-snaps/slot-bg-minecraft.strata-snap', zeroSsdRead: true },
      ],
    );

    const step3 = heavyRes.actions.find((a) => a.step === 3);
    assert.equal(step3.action, 'propose_kv_format_switch');
    assert.equal(step3.fromKvFormat, 'k8v4');
    assert.equal(step3.toKvFormat, 'Block-GTQ 3.5b');
    assert.equal(step3.nonDisruptive, true);

    const step4 = heavyRes.actions.find((a) => a.step === 4);
    assert.equal(step4.action, 'throttle_cpu_workers');
    assert.equal(step4.fromWorkers, 6);
    assert.equal(step4.toWorkers, 4);
    assert.equal(gov.cpuWorkers, 4);

    // Builds finish and foreground tasks close; RAM frees up to 12.00 GiB, VRAM drops to 12.20 GiB
    const cleanInput = () => ({
      freeRamGiB: 12.00,
      vramUsedGiB: 12.20,
      pagefileUsedGiB: 0,
      ioReadMBps: 0,
      ctxTokens: 512_000,
      foregroundTasks: [],
    });

    // Step down 1: critical -> degraded
    now += 1000;
    let rec = gov.evaluate(cleanInput());
    assert.equal(rec.reserveMode, 'default');
    assert.equal(rec.reservedFreeRamGiB, 6.50);
    assert.equal(rec.state, GOVERNOR_STATES.CRITICAL);
    now += 5000;
    rec = gov.evaluate(cleanInput());
    assert.equal(rec.state, GOVERNOR_STATES.DEGRADED);

    // Step down 2: degraded -> guarded (restores CPU 4 -> 6 & proposes KV k8v4 restore)
    now += 1000;
    gov.evaluate(cleanInput());
    now += 5000;
    rec = gov.evaluate(cleanInput());
    assert.equal(rec.state, GOVERNOR_STATES.GUARDED);
    assert.equal(rec.cpuWorkers, 6);
    assert.ok(rec.actions.some((a) => a.action === 'restore_cpu_workers' && a.fromWorkers === 4 && a.toWorkers === 6));
    assert.ok(rec.actions.some((a) => a.action === 'propose_kv_format_restore' && a.toKvFormat === 'k8v4'));

    // Step down 3: guarded -> normal (restores .strata-snap slots & allows Voice/OCR prewarm)
    now += 1000;
    gov.evaluate(cleanInput());
    now += 5000;
    rec = gov.evaluate(cleanInput());
    assert.equal(rec.state, GOVERNOR_STATES.NORMAL);
    assert.ok(rec.actions.some((a) => a.action === 'restore_strata_snap_slots' && a.slots.length === 2));
    assert.ok(rec.actions.some((a) => a.action === 'allow_voice_ocr_prewarm' && a.workerIds.length === 2));

    const snap = gov.getSnapshot();
    assert.equal(snap.state, GOVERNOR_STATES.NORMAL);
    assert.equal(snap.cpuWorkers, 6);
    assert.equal(snap.offloadedSlots.length, 0);
    assert.equal(snap.releasedWorkerIds.length, 0);

    gov.reset();
    assert.equal(gov.getSnapshot().historyLength, 0);
  });
});
