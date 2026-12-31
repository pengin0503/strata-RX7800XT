import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  RX_7800_XT_SAFE_HIP_CAP_MIB,
  RX_7800_XT_SAFE_HIP_CAP_GB,
  isRx7800Xt,
  safeHipCapHeadroom,
  parseDxAdapters,
  windowsOtherGpus,
  createWindowsGpuReader,
} from '../server/windows-gpu.mjs';
import { originalDashboard, mergeOwnReading, rx7800XtHeadroom } from '../server/monitor-dashboard.mjs';
import { detect, invalidate } from '../server/hardware.mjs';
import { checkRunConfig, checkAndParseRunConfig, checkRx7800XtWin11Env } from '../server/run-config-check.mjs';
import { detectOsRuntimeProfile } from '../server/rx7800xt/os-runtime-profile.mjs';
import { nativeFixture } from './helpers/native-fixture.mjs';
import { createAutoTune } from '../server/native-autotune.mjs';

test('RX 7800 XT (gfx1101) safe HIP cap constants and device detection', () => {
  assert.equal(RX_7800_XT_SAFE_HIP_CAP_MIB, 14848);
  assert.equal(RX_7800_XT_SAFE_HIP_CAP_GB, 14.5);
  assert.equal(isRx7800Xt('AMD Radeon RX 7800 XT'), true);
  assert.equal(isRx7800Xt('gfx1101'), true);
  assert.equal(isRx7800Xt({ name: 'AMD Radeon RX 7800 XT', vendor: 'amd' }), true);
  assert.equal(isRx7800Xt({ name: 'AMD GPU', arch: 'gfx1101' }), true);
  assert.equal(isRx7800Xt('AMD Radeon RX 9070 XT'), false);
  assert.equal(isRx7800Xt('NVIDIA GeForce RTX 4090'), false);
  assert.equal(isRx7800Xt(null), false);
});

test('safeHipCapHeadroom reports accurate 14848 MiB headroom, overCap, and null-safe unavailable state', () => {
  const under = safeHipCapHeadroom(10,{capMib:14848});
  assert.deepEqual(under, {
    capMib: 14848,
    capGb: 14.5,
    usedMib: 10240,
    headroomMib: 4608,
    headroomGb: 4.5,
    utilizationPct: 69,
    overCap: false,
  });

  const exact = safeHipCapHeadroom(14.5,{capMib:14848});
  assert.equal(exact.usedMib, 14848);
  assert.equal(exact.headroomMib, 0);
  assert.equal(exact.overCap, false);

  const over = safeHipCapHeadroom(15,{capMib:14848});
  assert.equal(over.usedMib, 15360);
  assert.equal(over.headroomMib, -512);
  assert.equal(over.headroomGb, -0.5);
  assert.equal(over.overCap, true);

  const missing = safeHipCapHeadroom(null,{capMib:14848});
  assert.deepEqual(missing, {
    capMib: 14848,
    capGb: 14.5,
    usedMib: null,
    headroomMib: null,
    headroomGb: null,
    utilizationPct: null,
    overCap: false,
  });
});

test('windowsOtherGpus maps RX 7800 XT via O(1) index, handles duplicate adapter names, and drops virtual adapters', () => {
  const dx = parseDxAdapters(JSON.stringify([
    { Description: 'AMD Radeon RX 7800 XT', VendorId: '4098', Luid: '78001', Dedicated: String(16 * 1024 ** 3), Software: '0' },
    { Description: 'AMD Radeon RX 7800 XT', VendorId: '4098', Luid: '78002', Dedicated: String(16 * 1024 ** 3), Software: '0' },
    { Description: 'Microsoft Basic Render Driver', VendorId: '5140', Luid: '1', Dedicated: '0', Software: '1' },
  ]));
  const cards = windowsOtherGpus([
    { Name: 'AMD Radeon RX 7800 XT', PNPDeviceID: 'PCI-RX7800XT-0' },
    { Name: 'AMD Radeon RX 7800 XT', PNPDeviceID: 'PCI-RX7800XT-1' },
    { Name: 'Parsec Virtual Display Adapter', PNPDeviceID: 'ROOT-PARSEC' },
  ], dx);
  assert.equal(cards.length, 2);
  assert.notEqual(cards[0].luid, cards[1].luid);
  assert.equal(cards[0].vramGb, 16);
  assert.equal(cards[1].vramGb, 16);
});

test('createWindowsGpuReader expires stale readings after 6 * intervalSec', () => {
  let clock = 1000;
  let proc = null;
  const reader = createWindowsGpuReader({
    intervalSec: 2,
    now: () => clock,
    spawnFn: () => { proc = new EventEmitter(); proc.stdout = new EventEmitter(); proc.kill = () => {}; return proc; },
  });
  reader.read('luid_0x00000000_0x000130b1');
  proc.stdout.emit('data', 'G luid_0x00000000_0x000130b1 62 10737418240 580\n');
  assert.equal(reader.read('luid_0x00000000_0x000130b1')?.temperatureC, 58);
  clock += 12_000;
  assert.equal(reader.read('luid_0x00000000_0x000130b1'), null, 'stale reading expires at 6 * intervalSec');
  reader.stop();
});

const activeProfile = ['linux', 'win32'].includes(process.platform) ? detectOsRuntimeProfile() : null;

test('monitor-dashboard reports profile-specific safeHipCap headroom for RX 7800 XT and omits it for other cards', () => {
  const rx = { id: 'amd:0', index: 0, vendor: 'amd', name: 'AMD Radeon RX 7800 XT', vramGb: 16, unified: false, backend: 'vulkan' };
  const fallback = { context: { maxTokens: 32768 }, hardware: { gpus: [], vramTotalGb: 16 }, history: [], totals: {}, telemetry: {} };
  const raw = {
    engine: { max_context: 32768 },
    live: { state: 'generating', tok_s: 36 },
    hardware: { gpu_mem_used: 12 * 1024 ** 3, gpu_mem_total: 16 * 1024 ** 3, gpu_util: 88, gpu_temp: 64 },
    history: { tok_s: [35, 36] },
    requests: [],
  };
  const mapped = originalDashboard(raw, { gpus: [rx] }, fallback);
  if (activeProfile) {
    assert.equal(mapped.hardware.safeHipCap.capMib, activeProfile.vramCapMiB);
    assert.equal(mapped.hardware.safeHipCap.usedMib, 12288);
    assert.equal(mapped.hardware.safeHipCap.headroomMib, activeProfile.vramCapMiB - 12288);
    assert.equal(mapped.hardware.safeHipCap.headroomGb, activeProfile.vramCapGiB - 12);
    assert.equal(mapped.hardware.safeHipCap.overCap, false);
  } else assert.equal(mapped.hardware.safeHipCap, undefined);

  const other = { id: 'nvidia:0', index: 0, vendor: 'nvidia', name: 'NVIDIA GeForce RTX 4090', vramGb: 24, unified: false, backend: 'cuda' };
  const mappedOther = originalDashboard(raw, { gpus: [other] }, fallback);
  assert.equal(mappedOther.hardware.safeHipCap, undefined);
  assert.equal(rx7800XtHeadroom([other], 12), null);

  const merged = mergeOwnReading({ id: 'amd:0', source: 'engine', temperatureC: null, memoryUsedGb: 12 }, { id: 'amd:0', source: 'sensor', temperatureC: 61, utilizationPct: 80 });
  assert.equal(merged.source, 'engine');
  assert.equal(merged.memoryUsedGb, 12);
  assert.equal(merged.temperatureC, 61);
  assert.equal(merged.utilizationPct, 80);
});

test('hardware.detect annotates RX 7800 XT accelerator with the active profile’s safe HIP cap', async () => {
  const prev = process.env.STRATA_TEST_HARDWARE;
  try {
    invalidate();
    process.env.STRATA_TEST_HARDWARE = JSON.stringify({
      totalGb: 32,
      freeGb: 22,
      gpus: [{ id: 'amd:0', index: 0, vendor: 'amd', name: 'AMD Radeon RX 7800 XT', vramGb: 16, unified: false, backend: 'vulkan' }],
    });
    const hw = await detect({ force: true });
    assert.equal(hw.accelerator.safeHipCapMib, activeProfile?.vramCapMiB);
    assert.equal(hw.accelerator.safeHipCapGb, activeProfile?.vramCapGiB);
    assert.equal(hw.memory.totalGb, 32);
    assert.equal(hw.verdict.ok, true);

    process.env.STRATA_TEST_HARDWARE = JSON.stringify({
      totalGb: 32,
      freeGb: 22,
      gpus: [{ id: 'nv:0', index: 0, vendor: 'nvidia', name: 'NVIDIA GeForce RTX 4080', vramGb: 16, unified: false, backend: 'cuda' }],
    });
    const otherHw = await detect({ force: true });
    assert.equal(otherHw.accelerator.safeHipCapMib, undefined);
  } finally {
    if (prev === undefined) delete process.env.STRATA_TEST_HARDWARE;
    else process.env.STRATA_TEST_HARDWARE = prev;
    invalidate();
  }
});

test('run-config-check emits non-blocking Windows 11 RX 7800 XT warnings for GPU_MAX_HW_QUEUES, STRATA_HIP_GRAPH=1, and >14848 MiB caps', () => {
  const safeCfg = JSON.stringify({ env: { STRATA_HIP_GRAPH: '0' }, elastic_mib: 14848 }, null, 2);
  const rxHw = { gpus: [{ name: 'AMD Radeon RX 7800 XT', vendor: 'amd' }] };
  assert.deepEqual(checkRunConfig(safeCfg, { hardware: rxHw, platform: 'win32', env: {} }), { ok: true, issues: [] });

  const unsafeEnvCfg = JSON.stringify({
    env: { GPU_MAX_HW_QUEUES: '4', STRATA_HIP_GRAPH: '1' },
    elastic_mib: 15360,
  }, null, 2);
  const checked = checkAndParseRunConfig(unsafeEnvCfg, { hardware: rxHw, platform: 'win32', env: {} });
  assert.equal(checked.ok, true, 'safety warnings must remain non-blocking');
  assert.ok(checked.config);
  assert.deepEqual(checked.issues.map(i => [i.level, i.code]), [
    ['warning', 'win11-hip-hw-queues'],
    ['warning', 'win11-hip-graph'],
    ['warning', 'rx7800xt-safe-hip-cap'],
  ]);

  // Without RX 7800 XT hardware context, >14848 MiB elastic_mib is not flagged.
  const nonRx = checkRunConfig(JSON.stringify({ elastic_mib: 20000 }));
  assert.deepEqual(nonRx, { ok: true, issues: [] });

  assert.equal(checkRx7800XtWin11Env({ STRATA_HIP_GRAPH: '0' }, { platform: 'win32' }).length, 0);
  assert.equal(checkRx7800XtWin11Env({ GPU_MAX_HW_QUEUES: '2', STRATA_HIP_GRAPH: 'true' }, { platform: 'win32' }).length, 2);
  // On Linux ROCm, STRATA_HIP_GRAPH=true is allowed; only GPU_MAX_HW_QUEUES is flagged.
  assert.deepEqual(
    checkRx7800XtWin11Env({ GPU_MAX_HW_QUEUES: '2', STRATA_HIP_GRAPH: 'true' }, { platform: 'linux' }).map(w => w.code),
    ['win11-hip-hw-queues'],
  );
});

test('GPU headroom and config warnings follow the same display, headless and WDDM profile', () => {
  const hardware = { gpus: [{ name: 'AMD Radeon RX 7800 XT',vramGb:16 }] };
  for (const [platform, display, cap] of [['linux', '1', 15360], ['linux', '0', 15872], ['win32', '1', 14848]]) {
    const opts = { hardware, platform, env: { STRATA_DGPU_DISPLAY: display } };
    const report = rx7800XtHeadroom(hardware.gpus, 12, opts);
    assert.equal(report.capMib, cap);
    assert.equal(report.headroomMib, cap - 12288);
    const cfg = { env: { STRATA_HIP_GRAPH: '1' }, elastic_mib: cap, vram_segment_mib: cap + 1 };
    const check = checkRunConfig(JSON.stringify(cfg), opts);
    assert.equal(check.ok, true);
    assert.deepEqual(check.issues.map(i => i.code), platform === 'win32'
      ? ['win11-hip-graph', 'rx7800xt-safe-hip-cap'] : ['rx7800xt-safe-hip-cap']);
    assert.equal(check.issues.at(-1).params.capMib, cap);
    assert.equal(check.issues.at(-1).key, 'vram_segment_mib');
  }
  const linux = { hardware, platform: 'linux', env: {} };
  const queue = checkRunConfig('{"env":{"GPU_MAX_HW_QUEUES":"2","STRATA_HIP_GRAPH":"1"}}', linux);
  assert.equal(queue.ok, true);
  assert.deepEqual(queue.issues.map(i => i.code), ['rx7800xt-hip-hw-queues']);
  const bad = { hardware, platform: 'linux', env: { STRATA_OS_PROFILE: 'win11_wddm' } };
  assert.equal(rx7800XtHeadroom(hardware.gpus, 12, bad), null);
  assert.deepEqual(checkRunConfig('{"elastic_mib":20000}', bad), { ok: true, issues: [] });
});

test('native settings file uses the discovered graphics card for non-blocking cap advice', async () => {
  const f = nativeFixture();
  try {
    f.setHardware({ ram_gb: 32, gpus: [{ index: 0, name: 'AMD Radeon RX 7800 XT', vram_gb: 16 }] });
    await f.control.refresh(true);
    writeFileSync(join(f.repo, 'strata-iq2_xs.json'), '{"elastic_mib":16000}');
    const result = f.control.settingsFile('iq2_xs');
    assert.equal(result.ok, true);
    assert.equal(result.issues[0]?.params.capMib, activeProfile?.vramCapMiB);
  } finally { await f.cleanup(); }
});

test('native-autotune skips duplicate status parses and rejects non-JSON stdout ending in digits', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-w3-09-'));
  try {
    let progressCalls = 0;
    const tuner = createAutoTune({
      workDir: dir,
      pollMs: 25,
      launcher: () => ({ command: 'fake-strata', prefix: [], cwd: dir, env: {} }),
      spawnProcess: (_cmd, args) => {
        const child = new EventEmitter();
        child.stdout = new EventEmitter();
        child.stderr = new EventEmitter();
        child.kill = () => {};
        const statusIdx = args.indexOf('--status-file');
        if (statusIdx >= 0) {
          writeFileSync(args[statusIdx + 1], JSON.stringify({ state: 'running', stage: 'rounds', minutes_left: 4, runs_done: 1, runs_planned: 4 }));
          setTimeout(() => {
            child.stdout.emit('data', Buffer.from(JSON.stringify({ ok: true, result: { outcome: 'default_confirmed', preset: { name: 'RX7800XT' } } })));
            child.emit('close', 0);
          }, 110);
        } else {
          setTimeout(() => {
            child.stdout.emit('data', Buffer.from('plain output 0'));
            child.stderr.emit('data', Buffer.from('boom line\n'));
            child.emit('close', 1);
          }, 10);
        }
        return child;
      },
    });

    const job = { id: 'abcdef123456', state: 'running', progress: null, process: null };
    const res = await tuner.start(job, 'auto', { configPath: join(dir, 'cfg.json') }, { onProgress: () => { progressCalls++; } });
    assert.equal(progressCalls, 1, 'identical status file is parsed and emitted once across multiple poll ticks');
    assert.match(res.summary, /already the fastest/);

    const bad = await tuner.run(['presets', 'list']);
    assert.equal(bad.json, null, 'non-JSON text ending in a digit must not parse as JSON');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
