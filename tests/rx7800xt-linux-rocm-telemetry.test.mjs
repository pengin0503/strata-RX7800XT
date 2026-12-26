import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {
  RX7800XT_CONSTANTS,
  TELEMETRY_SCHEMA_VERSION,
  discoverRx7800XtCard,
  detectDisplayProfile,
  readProcMeminfo,
  computePowerEfficiency,
  parseAmdSmiJson,
  parseRocmSmiJson,
  createLinuxRocmTelemetryReader,
  readLinuxRocmTelemetry,
} from '../app/host/server/rx7800xt/linux-rocm-telemetry.mjs';

const GIB = 1024 * 1024 * 1024;
const MIB = 1024 * 1024;

/**
 * Creates an isolated temporary mock filesystem for sysfs + /proc/meminfo tests.
 */
async function createMockEnv(t) {
  const root = await mkdtemp(path.join(os.tmpdir(), 'strata-rocm-telemetry-'));
  t.after(async () => {
    await rm(root, { recursive: true, force: true });
  });
  const sysRoot = path.join(root, 'sys');
  const procMeminfoPath = path.join(root, 'proc', 'meminfo');
  await mkdir(path.join(sysRoot, 'class', 'drm'), { recursive: true });
  await mkdir(path.dirname(procMeminfoPath), { recursive: true });
  return { root, sysRoot, procMeminfoPath };
}

async function writeMockFile(filePath, content) {
  await mkdir(path.dirname(filePath), { recursive: true });
  await writeFile(filePath, String(content), 'utf8');
}

/**
 * Populates a mock DRM card under `${sysRoot}/class/drm/${cardName}`.
 */
async function populateMockCard(sysRoot, cardName, spec) {
  const drmDir = path.join(sysRoot, 'class', 'drm');
  const deviceDir = path.join(drmDir, cardName, 'device');
  await mkdir(deviceDir, { recursive: true });

  if (spec.vendor !== undefined) await writeMockFile(path.join(deviceDir, 'vendor'), `${spec.vendor}\n`);
  if (spec.device !== undefined) await writeMockFile(path.join(deviceDir, 'device'), `${spec.device}\n`);
  if (spec.uevent !== undefined) await writeMockFile(path.join(deviceDir, 'uevent'), spec.uevent);
  if (spec.productName !== undefined) {
    await writeMockFile(path.join(deviceDir, 'product_name'), `${spec.productName}\n`);
  }
  if (spec.vramTotalBytes !== undefined) {
    await writeMockFile(path.join(deviceDir, 'mem_info_vram_total'), `${spec.vramTotalBytes}\n`);
  }
  if (spec.vramUsedBytes !== undefined) {
    await writeMockFile(path.join(deviceDir, 'mem_info_vram_used'), `${spec.vramUsedBytes}\n`);
  }
  if (spec.gpuBusyPercent !== undefined) {
    await writeMockFile(path.join(deviceDir, 'gpu_busy_percent'), `${spec.gpuBusyPercent}\n`);
  }

  if (spec.hwmon) {
    const hwmonDir = path.join(deviceDir, 'hwmon', spec.hwmon.dirName || 'hwmon1');
    await mkdir(hwmonDir, { recursive: true });
    await writeMockFile(path.join(hwmonDir, 'name'), `${spec.hwmon.name || 'amdgpu'}\n`);
    for (const [file, val] of Object.entries(spec.hwmon.files || {})) {
      await writeMockFile(path.join(hwmonDir, file), `${val}\n`);
    }
  }

  for (const [connectorSuffix, status] of Object.entries(spec.connectors || {})) {
    await writeMockFile(path.join(drmDir, `${cardName}-${connectorSuffix}`, 'status'), `${status}\n`);
  }
}

const HEALTHY_MEMINFO = [
  'MemTotal:       33554432 kB', // 32.000 GiB
  'MemFree:        12000000 kB',
  'MemAvailable:   18874368 kB', // 18.000 GiB -> 14.000 GiB used
  'SwapTotal:       8388608 kB', // 8192 MiB
  'SwapFree:        8388608 kB', // 0 MiB used (strict 0-SSD)
].join('\n');

test('Dual-GPU filtering: selects RX 7800 XT (card1) and strictly ignores Ryzen 7 9700X iGPU (card0)', async (t) => {
  const { sysRoot, procMeminfoPath } = await createMockEnv(t);
  await writeMockFile(procMeminfoPath, HEALTHY_MEMINFO);

  // card0 = Ryzen 7 9700X iGPU (vendor 0x1002, 512 MiB VRAM, intentionally bogus hot temps)
  await populateMockCard(sysRoot, 'card0', {
    vendor: '0x1002',
    device: '0x13c0',
    uevent: 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:12:00.0\n',
    vramTotalBytes: 512 * MIB,
    vramUsedBytes: 128 * MIB,
    gpuBusyPercent: 5,
    hwmon: {
      dirName: 'hwmon0',
      files: {
        temp1_input: 99000,
        temp2_input: 105000,
        temp3_input: 110000,
        power1_average: 25000000,
      },
    },
    connectors: {
      'HDMI-A-1': 'connected',
    },
  });

  // card1 = AMD Radeon RX 7800 XT (gfx1101, 0x1002:0x747e, 16 GiB VRAM)
  await populateMockCard(sysRoot, 'card1', {
    vendor: '0x1002',
    device: '0x747e',
    uevent: 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n',
    vramTotalBytes: 16 * GIB,
    vramUsedBytes: 14200 * MIB,
    gpuBusyPercent: 94,
    hwmon: {
      dirName: 'hwmon2',
      files: {
        temp1_input: 58000,
        temp2_input: 73500,
        temp3_input: 78000,
        power1_average: 198500000, // 198.5 W
      },
    },
    connectors: {
      'DP-1': 'connected',
      'HDMI-A-1': 'disconnected',
    },
  });

  const card = await discoverRx7800XtCard(sysRoot);
  assert.ok(card);
  assert.equal(card.cardName, 'card1');
  assert.equal(card.vendorId, '0x1002');
  assert.equal(card.deviceId, '0x747e');
  assert.equal(card.pciSlot, '0000:03:00.0');

  let amdSmiCalled = false;
  const snapshot = await readLinuxRocmTelemetry({
    sysRoot,
    procMeminfoPath,
    tokensPerSec: 42.5,
    now: () => new Date('2026-12-09T02:00:00.000Z'),
    execCommand: async () => {
      amdSmiCalled = true;
      return { stdout: '[]' };
    },
  });

  assert.equal(amdSmiCalled, false, 'amd-smi fallback must not run when sysfs is complete');
  assert.equal(snapshot.schemaVersion, TELEMETRY_SCHEMA_VERSION);
  assert.equal(snapshot.source, 'sysfs');
  assert.equal(snapshot.profile, 'linux_rocm_display');
  assert.equal(snapshot.displayAttached, true);
  assert.equal(snapshot.vramCapMiB, 15360);
  assert.deepEqual(snapshot.device.connectedConnectors, ['card1-DP-1']);

  // Verify RX 7800 XT values (and NOT iGPU's 99/105/110°C)
  assert.equal(snapshot.gpu.edgeTempC, 58);
  assert.equal(snapshot.gpu.junctionTempC, 73.5);
  assert.equal(snapshot.gpu.tMemC, 78);
  assert.equal(snapshot.gpu.powerW, 198.5);
  assert.equal(snapshot.gpu.vramUsedMiB, 14200);
  assert.equal(snapshot.gpu.vramTotalMiB, 16384);
  assert.equal(snapshot.gpu.vramHeadroomMiB, 1160);
  assert.equal(snapshot.gpu.gpuBusyPercent, 94);

  // Verify /proc/meminfo & 0-SSD
  assert.equal(snapshot.system.ramTotalGiB, 32);
  assert.equal(snapshot.system.ramUsedGiB, 14);
  assert.equal(snapshot.system.swapUsedMiB, 0);
  assert.equal(snapshot.system.zeroSsdCompliant, true);

  // Verify 31 JPY/kWh power cost & tok/s/W
  assert.equal(snapshot.efficiency.jpyPerKwh, 31);
  assert.equal(snapshot.efficiency.jpyPerHour, 6.1535);
  assert.equal(snapshot.efficiency.tokensPerSecPerWatt, 0.2141);

  // Verify TPRS normalized payload
  assert.equal(snapshot.tprs.t_mem_c, 78);
  assert.equal(snapshot.tprs.t_mem_over_limit, false);
  assert.equal(snapshot.tprs.power_over_limit, false);
  assert.equal(snapshot.tprs.vram_over_cap, false);
  assert.equal(snapshot.tprs.zero_ssd_ok, true);
  assert.equal(snapshot.tprs.fail_closed, false);
  assert.equal(snapshot.health.ok, true);
});

test('Display output auto-detection: all disconnected -> linux_rocm_headless (15,872 MiB cap) + power1_input fallback', async (t) => {
  const { sysRoot, procMeminfoPath } = await createMockEnv(t);
  await writeMockFile(procMeminfoPath, HEALTHY_MEMINFO);

  // iGPU drives the monitor; RX 7800 XT is headless compute
  await populateMockCard(sysRoot, 'card0', {
    vendor: '0x1002',
    device: '0x164e',
    uevent: 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:12:00.0\n',
    vramTotalBytes: 2 * GIB,
    connectors: { 'DP-1': 'connected' },
  });

  await populateMockCard(sysRoot, 'card1', {
    vendor: '0x1002',
    device: '0x747e',
    uevent: 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n',
    vramTotalBytes: 16 * GIB,
    vramUsedBytes: 15600 * MIB, // > 15,360 display cap, <= 15,872 headless cap
    gpuBusyPercent: 99,
    hwmon: {
      dirName: 'hwmon1',
      files: {
        temp1_input: 61000,
        temp2_input: 79000,
        temp3_input: 82000,
        power1_input: 210000000, // 210 W via power1_input fallback
      },
    },
    connectors: {
      'DP-1': 'disconnected',
      'DP-2': 'disconnected',
      'HDMI-A-1': 'disconnected',
      'Writeback-1': 'unknown',
    },
  });

  const display = await detectDisplayProfile('card1', sysRoot);
  assert.equal(display.profile, 'linux_rocm_headless');
  assert.equal(display.displayAttached, false);
  assert.equal(display.vramCapMiB, 15872);

  const snapshot = await readLinuxRocmTelemetry({ sysRoot, procMeminfoPath });
  assert.equal(snapshot.profile, 'linux_rocm_headless');
  assert.equal(snapshot.vramCapMiB, 15872);
  assert.equal(snapshot.gpu.powerW, 210);
  assert.equal(snapshot.tprs.vram_over_cap, false);
  assert.equal(snapshot.health.ok, true);
});

test('amd-smi --json fallback: recovers missing sysfs hwmon while filtering out iGPU in JSON output', async (t) => {
  const { sysRoot, procMeminfoPath } = await createMockEnv(t);
  await writeMockFile(procMeminfoPath, HEALTHY_MEMINFO);

  // RX 7800 XT present in sysfs, but hwmon directory & vram_used/gpu_busy are missing
  await populateMockCard(sysRoot, 'card1', {
    vendor: '0x1002',
    device: '0x747e',
    uevent: 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n',
    vramTotalBytes: 16 * GIB,
    connectors: { 'DP-1': 'disconnected' },
  });

  const mockAmdSmiJson = JSON.stringify([
    {
      gpu: 0,
      bdf: '0000:12:00.0',
      market_name: 'AMD Radeon Graphics',
      temperature: {
        edge: { value: 45, unit: 'C' },
        hotspot: { value: 48, unit: 'C' },
        mem: { value: 42, unit: 'C' },
      },
      power: { socket_power: { value: 18, unit: 'W' } },
      mem_usage: {
        total_vram: { value: 512, unit: 'MB' },
        used_vram: { value: 120, unit: 'MB' },
      },
      usage: { gfx_activity: { value: 2, unit: '%' } },
    },
    {
      gpu: 1,
      bdf: '0000:03:00.0',
      market_name: 'AMD Radeon RX 7800 XT',
      temperature: {
        edge: { value: 60, unit: 'C' },
        hotspot: { value: 76, unit: 'C' },
        mem: { value: 80, unit: 'C' },
      },
      power: { socket_power: { value: 205.4, unit: 'W' } },
      mem_usage: {
        total_vram: { value: 16384, unit: 'MB' },
        used_vram: { value: 14900, unit: 'MB' },
      },
      usage: { gfx_activity: { value: 97, unit: '%' } },
    },
  ]);

  const invoked = [];
  const reader = createLinuxRocmTelemetryReader({
    sysRoot,
    procMeminfoPath,
    execCommand: async (cmd, args) => {
      invoked.push([cmd, args]);
      return { stdout: mockAmdSmiJson, stderr: '' };
    },
  });

  const snapshot = await reader.readSnapshot({ tokensPerSec: 41.08 });
  assert.deepEqual(invoked, [['amd-smi', ['metric', '--json']]]);
  assert.equal(snapshot.source, 'sysfs+amd-smi');
  assert.equal(snapshot.gpu.edgeTempC, 60);
  assert.equal(snapshot.gpu.junctionTempC, 76);
  assert.equal(snapshot.gpu.tMemC, 80);
  assert.equal(snapshot.gpu.powerW, 205.4);
  assert.equal(snapshot.gpu.vramUsedMiB, 14900);
  assert.equal(snapshot.gpu.gpuBusyPercent, 97);
  assert.equal(snapshot.efficiency.tokensPerSecPerWatt, 0.2);
  assert.equal(snapshot.health.failClosed, false);
  assert.equal(snapshot.health.ok, true);
});

test('Fail-closed on anomalous NaN / negative / sentinel sensor readings and non-zero swap', async (t) => {
  const { sysRoot, procMeminfoPath } = await createMockEnv(t);

  // Swap used = 256 MiB -> violates strict 0-SSD invariant
  await writeMockFile(
    procMeminfoPath,
    [
      'MemTotal:       33554432 kB',
      'MemAvailable:   16777216 kB',
      'SwapTotal:       8388608 kB',
      'SwapFree:        8126464 kB', // 262144 kB = 256 MiB used
    ].join('\n')
  );

  await populateMockCard(sysRoot, 'card1', {
    vendor: '0x1002',
    device: '0x747e',
    uevent: 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n',
    vramTotalBytes: 16 * GIB,
    vramUsedBytes: -1024, // negative -> invalid
    gpuBusyPercent: 105, // > 100 -> invalid
    hwmon: {
      dirName: 'hwmon1',
      files: {
        temp1_input: 'NaN',
        temp2_input: -5000,
        temp3_input: 'N/A',
        power1_average: 4294967295000, // corrupted sentinel > 1000W -> invalid
      },
    },
    connectors: { 'DP-1': 'connected' },
  });

  const snapshot = await readLinuxRocmTelemetry({
    sysRoot,
    procMeminfoPath,
    execCommand: async () => {
      throw new Error('amd-smi not installed');
    },
  });

  assert.equal(snapshot.gpu.edgeTempC, null);
  assert.equal(snapshot.gpu.junctionTempC, null);
  assert.equal(snapshot.gpu.tMemC, null);
  assert.equal(snapshot.gpu.powerW, null);
  assert.equal(snapshot.gpu.vramUsedMiB, null);
  assert.equal(snapshot.gpu.gpuBusyPercent, null);

  assert.equal(snapshot.system.swapUsedMiB, 256);
  assert.equal(snapshot.system.zeroSsdCompliant, false);

  assert.equal(snapshot.efficiency.jpyPerHour, null);
  assert.equal(snapshot.efficiency.tokensPerSecPerWatt, null);

  assert.equal(snapshot.tprs.fail_closed, true);
  assert.equal(snapshot.tprs.t_mem_over_limit, true);
  assert.equal(snapshot.tprs.power_over_limit, true);
  assert.equal(snapshot.tprs.vram_over_cap, true);
  assert.equal(snapshot.tprs.zero_ssd_ok, false);
  assert.equal(snapshot.health.ok, false);
  assert.equal(snapshot.health.failClosed, true);
  assert.ok(snapshot.health.anomalies.includes('invalid_sysfs_temp1_input'));
  assert.ok(snapshot.health.anomalies.includes('invalid_sysfs_temp2_input'));
  assert.ok(snapshot.health.anomalies.includes('invalid_sysfs_power1_average'));
  assert.ok(snapshot.health.anomalies.includes('invalid_sysfs_mem_info_vram_used'));
  assert.ok(snapshot.health.anomalies.includes('amd_smi_exec_failed'));
});

test('Thermal / PPT limit breach flags TPRS over-limit even when sensors are valid', async (t) => {
  const { sysRoot, procMeminfoPath } = await createMockEnv(t);
  await writeMockFile(procMeminfoPath, HEALTHY_MEMINFO);

  await populateMockCard(sysRoot, 'card1', {
    vendor: '0x1002',
    device: '0x747e',
    uevent: 'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n',
    vramTotalBytes: 16 * GIB,
    vramUsedBytes: 14000 * MIB,
    gpuBusyPercent: 100,
    hwmon: {
      dirName: 'hwmon1',
      files: {
        temp1_input: 68000,
        temp2_input: 88000,
        temp3_input: 86000, // > 84°C limit
        power1_average: 215000000, // > 212W PPT limit
      },
    },
    connectors: { 'DP-1': 'disconnected' },
  });

  const snapshot = await readLinuxRocmTelemetry({ sysRoot, procMeminfoPath });
  assert.equal(snapshot.health.failClosed, false);
  assert.equal(snapshot.tprs.t_mem_c, 86);
  assert.equal(snapshot.tprs.t_mem_over_limit, true);
  assert.equal(snapshot.tprs.power_w, 215);
  assert.equal(snapshot.tprs.power_over_limit, true);
  assert.equal(snapshot.health.ok, false);
});

test('Pure helpers: computePowerEfficiency, parseAmdSmiJson, and readProcMeminfo edge cases', async (t) => {
  const { procMeminfoPath } = await createMockEnv(t);

  // computePowerEfficiency fail-closed on NaN / negative / zero power
  assert.deepEqual(computePowerEfficiency({ powerW: Number.NaN, tokensPerSec: 40 }), {
    jpyPerKwh: RX7800XT_CONSTANTS.DEFAULT_JPY_PER_KWH,
    jpyPerHour: null,
    tokensPerSec: 40,
    tokensPerSecPerWatt: null,
    jpyPer1kTokens: null,
  });
  assert.deepEqual(computePowerEfficiency({ powerW: -10, tokensPerSec: 40 }), {
    jpyPerKwh: 31,
    jpyPerHour: null,
    tokensPerSec: 40,
    tokensPerSecPerWatt: null,
    jpyPer1kTokens: null,
  });
  const okEff = computePowerEfficiency({ powerW: 200, tokensPerSec: 50, jpyPerKwh: 31 });
  assert.equal(okEff.jpyPerHour, 6.2);
  assert.equal(okEff.tokensPerSecPerWatt, 0.25);

  // parseAmdSmiJson rejects iGPU-only output
  const igpuOnly = JSON.stringify([
    {
      bdf: '0000:12:00.0',
      mem_usage: { total_vram: { value: 2, unit: 'GB' }, used_vram: { value: 0.5, unit: 'GB' } },
      temperature: { edge: { value: 40, unit: 'C' } },
    },
  ]);
  assert.equal(parseAmdSmiJson(igpuOnly), null);
  assert.equal(parseAmdSmiJson('not valid json'), null);

  // readProcMeminfo rejects missing file fail-closed
  const missingMem = await readProcMeminfo(path.join(procMeminfoPath, 'nonexistent'));
  assert.equal(missingMem.zeroSsdCompliant, false);
  assert.equal(missingMem.swapUsedMiB, null);
  assert.ok(missingMem.anomalies.includes('missing_proc_meminfo'));
});

test('CLI failure cooldown prevents repeated amd-smi/rocm-smi/nvidia-smi spawns during polling window', async () => {
  const root = await mkdtemp(path.join(os.tmpdir(), 'strata-rx7800xt-cooldown-'));
  try {
    const sysRoot = path.join(root, 'sys');
    const procMeminfoPath = path.join(root, 'meminfo');
    await writeFile(procMeminfoPath, 'MemTotal:       32768000 kB\nMemAvailable:   24000000 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\n');

    let currentMs = Date.parse('2026-12-12T10:00:00.000Z');
    const calls = [];
    const reader = createLinuxRocmTelemetryReader({
      sysRoot,
      procMeminfoPath,
      now: () => new Date(currentMs),
      smiFailureCooldownMs: 30_000,
      execCommand: async (cmd) => {
        calls.push(cmd);
        throw new Error(`${cmd} ENOENT`);
      },
    });

    const snap1 = await reader.readSnapshot({ includeSecondaryNvidia: true });
    assert.deepEqual(calls, ['amd-smi', 'rocm-smi', 'nvidia-smi']);
    assert.ok(snap1.tprs.anomalies.includes('amd_smi_exec_failed'));

    // Poll again 4 seconds later -> all 3 CLIs must be skipped due to cooldown
    currentMs += 4_000;
    const snap2 = await reader.readSnapshot({ includeSecondaryNvidia: true });
    assert.deepEqual(calls, ['amd-smi', 'rocm-smi', 'nvidia-smi']);
    assert.ok(snap2.tprs.anomalies.includes('amd_smi_cooldown'));

    // Advance past 30s cooldown -> CLIs are retried once
    currentMs += 31_000;
    await reader.readSnapshot({ includeSecondaryNvidia: true });
    assert.deepEqual(calls, ['amd-smi', 'rocm-smi', 'nvidia-smi', 'amd-smi', 'rocm-smi', 'nvidia-smi']);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('only positive evidence for every connector grants the headless budget', async (t) => {
  const { sysRoot } = await createMockEnv(t);
  const cap = async () => (await detectDisplayProfile('card1', sysRoot)).vramCapMiB;
  assert.equal(await cap(), 15360);
  const dir = path.join(sysRoot, 'class', 'drm');
  await writeMockFile(path.join(dir, 'card1-DP-1', 'status'), 'disconnected');
  await mkdir(path.join(dir, 'card1-DP-2'));
  assert.equal(await cap(), 15360);
  for (const status of ['unknown', '', 'connected', 'disconnected']) {
    await writeMockFile(path.join(dir, 'card1-DP-2', 'status'), status);
    assert.equal(await cap(), status === 'disconnected' ? 15872 : 15360);
  }
});

test('one swap page and fractional sensor overruns are not rounded to compliant', async (t) => {
  const env = await createMockEnv(t);
  await writeMockFile(env.procMeminfoPath, HEALTHY_MEMINFO.replace('SwapFree:        8388608', 'SwapFree:        8388604'));
  await populateMockCard(env.sysRoot, 'card0', {
    vendor: '0x1002', device: '0x747e', vramTotalBytes: 16 * GIB,
    vramUsedBytes: 15360 * MIB + 4096, gpuBusyPercent: 0, connectors: { 'DP-1': 'connected' },
    hwmon: { files: { temp1_input: 40000, temp2_input: 60000, temp3_input: 84001, power1_average: 212000001 } },
  });
  const { system, tprs, health } = await readLinuxRocmTelemetry(env);
  assert.equal(system.swapUsedMiB, 4 / 1024);
  assert.equal(tprs.zero_ssd_ok, false);
  assert.equal(tprs.t_mem_over_limit, true);
  assert.equal(tprs.power_over_limit, true);
  assert.equal(tprs.vram_over_cap, true);
  assert.equal(health.ok, false);
});

test('inconsistent, fractional or duplicate swap counters cannot certify zero spill', async (t) => {
  const { procMeminfoPath } = await createMockEnv(t);
  for (const input of [
    HEALTHY_MEMINFO.replaceAll('8388608', '8388608.1'),
    HEALTHY_MEMINFO.replaceAll('8388608', '9007199254740993'),
    HEALTHY_MEMINFO + '\nSwapFree: 8388608 kB',
  ]) {
    await writeMockFile(procMeminfoPath, input);
    const mem = await readProcMeminfo(procMeminfoPath);
    assert.equal(mem.zeroSsdCompliant, false);
    assert.equal(mem.swapUsedMiB, null);
  }
});

test('do not import measurements from another discrete card on either SMI backend', () => {
  const target = {pciSlot: '0001:03:00.0'};
  for (const [parse, format] of [
    [parseAmdSmiJson, (bus) => [{bus, device_id: '0x747e', mem_temp_c: 67}]],
    [parseRocmSmiJson, (bus) => ({card0: {bdf: bus, 'Device ID': '0x747e', 'Temperature (Sensor memory) (C)': 67}})],
  ]) {
    assert.equal(parse(JSON.stringify(format('0000:03:00.0')), target), null);
    const match = parse(JSON.stringify(format('00000001:03:00.0')), target);
    assert.equal(match.tMemC, 67);
    assert.equal(match.pciSlot, target.pciSlot);
  }
});

test('partial responses fill only missing fields and preserve each source', async (t) => {
  const env = await createMockEnv(t);
  await writeMockFile(env.procMeminfoPath, HEALTHY_MEMINFO);
  await populateMockCard(env.sysRoot, 'card1', {
    vendor:'0x1002', device:'0x747e', uevent:'DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n',
    vramTotalBytes: 16 * GIB, vramUsedBytes: 12345 * MIB, gpuBusyPercent: 77,
  });
  const commands = [];
  const reader = createLinuxRocmTelemetryReader({...env, execCommand: async cmd => {
    commands.push(cmd);
    return JSON.stringify(cmd === 'amd-smi' ? [{bdf:'0000:03:00.0', power_w:112}] : {
      card0: {'PCI Bus':'0000:03:00.0', 'Temperature (Sensor memory) (C)':63, 'Power (W)': 50, 'GPU use (%)':90},
    });
  }});
  const snapshot = await reader.readSnapshot();
  assert.deepEqual(commands, ['amd-smi', 'rocm-smi']);
  assert.equal(snapshot.source, 'sysfs+amd-smi+rocm-smi');
  assert.equal(snapshot.gpu.powerW, 112);
  assert.equal(snapshot.gpu.gpuBusyPercent, 77);
  assert.equal(snapshot.gpu.tMemC, 63);
});

test('partial secondary metrics must not masquerade as an aggregate or disappear', async (t) => {
  const env = await createMockEnv(t);
  await writeMockFile(env.procMeminfoPath, HEALTHY_MEMINFO);
  await populateMockCard(env.sysRoot, 'card1', { vendor:'0x10de', device:'0x2503', uevent:'PCI_SLOT_NAME=0000:02:00.0' });
  let csv = '0,RTX 3060,00000000:02:00.0,41,11,201,12288,7,1500\n1,RTX 3060,00000000:09:00.0,41,11,N/A,12288,7,1500';
  const reader = createLinuxRocmTelemetryReader({...env, execCommand: async cmd => cmd === 'nvidia-smi' ? csv : '{}'});
  const first = await reader.readSnapshot();
  assert.equal(first.multiGpu.secondaryVramUsedMiB, null);
  assert.equal(first.multiGpu.secondaryVramTotalMiB, 24576);
  csv = '';
  const second = await reader.readSnapshot();
  assert.equal(second.secondaryGpus.length, 1);
  assert.equal(second.secondaryGpus[0].pciSlot, '0000:02:00.0');
  assert.equal(second.multiGpu.secondaryVramTotalMiB, null);
});

test('AMD SMI accepts documented metric units and legacy scalars, not unrelated units', () => {
  const read = (power, temperature, memory = 44) => parseAmdSmiJson(JSON.stringify([{
    device_id:'0x747e', power:{socket_power:power}, temperature:{mem:temperature},
    mem_usage:{used_vram:memory},
  }]));
  for (const [power, temp, vram] of [
    [150, 81, 44],
    [{value:150,unit:'W'}, {value:81,unit:'C'}, {value:44,unit:'MB'}],
    [{value:150000,unit:'mW'}, {value:81,unit:'°C'}, {value:44 * MIB,unit:'B'}],
    [{value:150e6,unit:'µW'}, {value:81000,unit:'mC'}, {value:44,unit:'MiB'}],
    [{value:150e6,unit:'μW'}, {value:81000,unit:'m°C'}, {value:44,unit:'MiB'}],
  ]) {
    const r = read(power, temp, vram);
    assert.deepEqual([r.powerW, r.tMemC, r.vramUsedMiB], [150, 81, 44]);
  }
  const bad = read({value:1,unit:'kW'}, {value:110,unit:'F'}, {value:1,unit:'TB'});
  assert.deepEqual([bad.powerW, bad.tMemC, bad.vramUsedMiB], [null, null, null]);
  const invalid = read({value:20,unit:[]}, {value:90,unit:1}, {value:13,unit:true});
  assert.deepEqual([invalid.powerW, invalid.tMemC, invalid.vramUsedMiB], [null, null, null]);
});
