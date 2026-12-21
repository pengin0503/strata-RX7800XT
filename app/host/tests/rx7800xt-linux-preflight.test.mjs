import test from 'node:test';
import assert from 'node:assert/strict';
import { collectLinuxRocmPreflight } from '../server/rx7800xt/linux-rocm-preflight.mjs';

function createMockFs(files = {}, dirs = {}) {
  return {
    readFileSync(filePath) {
      if (Object.prototype.hasOwnProperty.call(files, filePath)) {
        return files[filePath];
      }
      const err = new Error(`ENOENT: no such file or directory, open '${filePath}'`);
      err.code = 'ENOENT';
      throw err;
    },
    readdirSync(dirPath) {
      if (Object.prototype.hasOwnProperty.call(dirs, dirPath)) {
        return dirs[dirPath];
      }
      const err = new Error(`ENOENT: no such file or directory, scandir '${dirPath}'`);
      err.code = 'ENOENT';
      throw err;
    },
  };
}

function createHealthyExecSync() {
  return (cmd) => {
    if (cmd.startsWith('rocminfo')) {
      return 'ROCm version: 10.2.0\nName: gfx1101\nMarketing Name: AMD Radeon RX 7800 XT';
    }
    if (cmd.startsWith('hipcc')) {
      return 'HIP version: 10.2.40000\nAMD clang version 18.0.0';
    }
    throw new Error(`Unexpected command: ${cmd}`);
  };
}

const HEALTHY_OS = { platform: () => 'linux' };
const HEALTHY_ENV = {
  STRATA_KV_FP8: '0',
  STRATA_NO_ARENA_THP: '1',
};

test('healthy Ubuntu 24.04 + RX 7800 XT + ROCm 10.2 returns READY', () => {
  const pagesLimit = 8388608; // 32 GiB
  const expectedPinnedBytes = Math.floor((pagesLimit * 4096 * 85) / 100);
  const fsApi = createMockFs(
    {
      '/sys/module/ttm/parameters/pages_limit': `${pagesLimit}\n`,
      '/sys/class/drm/card0/device/mem_info_vram_total': '17179869184\n',
      '/sys/fs/cgroup/memory.stat': [
        'anon 1073741824',
        'file 4294967296',
        'inactive_file 2147483648',
        'active_file 2147483648',
        'slab_reclaimable 536870912',
      ].join('\n'),
    },
    {
      '/sys/class/drm': ['card0', 'card0-DP-1', 'renderD128'],
    },
  );

  const result = collectLinuxRocmPreflight({
    fsApi,
    env: HEALTHY_ENV,
    execSyncFn: createHealthyExecSync(),
    osApi: HEALTHY_OS,
  });

  assert.equal(result.ok, true);
  assert.equal(result.platform, 'linux');
  assert.equal(result.status, 'READY');
  assert.equal(result.recommendationsJa.length, 0);

  assert.equal(result.ttm.ttmPagesLimit, pagesLimit);
  assert.equal(result.ttm.ttmLimitGib, 32);
  assert.equal(result.ttm.pinnedRamCap85Bytes, expectedPinnedBytes);
  assert.equal(result.ttm.pinnedRamCap85Gib, 27.2);
  assert.equal(result.ttm.status, 'OK');

  assert.equal(result.vram.available, true);
  assert.equal(result.vram.totalBytes, 17179869184);
  assert.equal(result.vram.totalGib, 16);
  assert.equal(result.vram.isRx7800xt16Gib, true);
  assert.equal(result.vram.belowVisionGpuThreshold, true);
  assert.equal(result.vram.recommendedVisionMode, 'cpu');

  assert.equal(result.cgroup.version, 'v2');
  assert.equal(result.cgroup.reclaimablePageCacheBytes, 4294967296);
  assert.equal(result.cgroup.slabReclaimableBytes, 536870912);

  assert.equal(result.envChecks.ok, true);
  assert.equal(result.rocm.rocminfoAvailable, true);
  assert.equal(result.rocm.hipccAvailable, true);
  assert.equal(result.rocm.hipccVersion, '10.2.40000');
  assert.equal(result.rocm.rocmVersion, '10.2.0');
});

test('low TTM pages_limit triggers WARN with Japanese remediation', () => {
  const pagesLimit = 2097152; // 8 GiB (< 16 GiB threshold)
  const fsApi = createMockFs(
    {
      '/sys/module/ttm/parameters/pages_limit': `${pagesLimit}\n`,
      '/sys/class/drm/card0/device/mem_info_vram_total': '17179869184\n',
      '/sys/fs/cgroup/memory.stat': 'file 1073741824\n',
    },
    {
      '/sys/class/drm': ['card0'],
    },
  );

  const result = collectLinuxRocmPreflight({
    fsApi,
    env: HEALTHY_ENV,
    execSyncFn: createHealthyExecSync(),
    osApi: HEALTHY_OS,
  });

  assert.equal(result.ok, false);
  assert.equal(result.status, 'WARN');
  assert.equal(result.ttm.status, 'WARN');
  assert.equal(result.ttm.ttmLimitGib, 8);
  assert.equal(result.ttm.pinnedRamCap85Gib, 6.8);
  assert.ok(result.recommendationsJa.some(msg => msg.includes('TTM上限') && msg.includes('pages_limit')));
});

test('STRATA_KV_FP8=1 violation triggers WARN with Japanese remediation', () => {
  const fsApi = createMockFs(
    {
      '/sys/module/ttm/parameters/pages_limit': '8388608\n',
      '/sys/class/drm/card0/device/mem_info_vram_total': '17179869184\n',
      '/sys/fs/cgroup/memory.stat': 'file 2147483648\n',
    },
    {
      '/sys/class/drm': ['card0'],
    },
  );

  const result = collectLinuxRocmPreflight({
    fsApi,
    env: { STRATA_KV_FP8: '1', STRATA_NO_ARENA_THP: '0' },
    execSyncFn: createHealthyExecSync(),
    osApi: HEALTHY_OS,
  });

  assert.equal(result.ok, false);
  assert.equal(result.status, 'WARN');
  assert.equal(result.envChecks.ok, false);
  assert.equal(result.envChecks.STRATA_KV_FP8.ok, false);
  assert.equal(result.envChecks.STRATA_KV_FP8.actual, '1');
  assert.equal(result.envChecks.STRATA_NO_ARENA_THP.ok, false);
  assert.ok(result.recommendationsJa.some(msg => msg.includes('STRATA_KV_FP8=1') && msg.includes('STRATA_KV_FP8=0')));
  assert.ok(result.recommendationsJa.some(msg => msg.includes('STRATA_NO_ARENA_THP=1')));
});

test('cgroup v1 memory.stat fallback parses reclaimablePageCacheBytes correctly', () => {
  const fsApi = createMockFs(
    {
      '/sys/module/ttm/parameters/pages_limit': '6291456\n', // 24 GiB
      '/sys/class/drm/card1/device/mem_info_vram_total': '17179869184\n',
      '/sys/fs/cgroup/memory/memory.stat': [
        'cache 3221225472',
        'rss 536870912',
        'total_cache 3221225472',
      ].join('\n'),
    },
    {
      '/sys/class/drm': ['card1'],
    },
  );

  const result = collectLinuxRocmPreflight({
    fsApi,
    env: HEALTHY_ENV,
    execSyncFn: createHealthyExecSync(),
    osApi: HEALTHY_OS,
  });

  assert.equal(result.status, 'READY');
  assert.equal(result.cgroup.version, 'v1');
  assert.equal(result.cgroup.available, true);
  assert.equal(result.cgroup.sourcePath, '/sys/fs/cgroup/memory/memory.stat');
  assert.equal(result.cgroup.reclaimablePageCacheBytes, 3221225472);
  assert.equal(result.cgroup.reclaimablePageCacheGib, 3);
});

test('cgroup v2 parses inactive_file + active_file when file key is absent', () => {
  const fsApi = createMockFs(
    {
      '/sys/module/ttm/parameters/pages_limit': '4194304\n', // 16 GiB
      '/sys/class/drm/card0/device/mem_info_vram_total': '17179869184\n',
      '/sys/fs/cgroup/memory.stat': [
        'inactive_file 1073741824',
        'active_file 536870912',
      ].join('\n'),
    },
    {
      '/sys/class/drm': ['card0'],
    },
  );

  const result = collectLinuxRocmPreflight({
    fsApi,
    env: HEALTHY_ENV,
    execSyncFn: createHealthyExecSync(),
    osApi: HEALTHY_OS,
  });

  assert.equal(result.status, 'READY');
  assert.equal(result.cgroup.version, 'v2');
  assert.equal(result.cgroup.reclaimablePageCacheBytes, 1610612736);
  assert.equal(result.cgroup.reclaimablePageCacheGib, 1.5);
});

test('missing sysfs files and missing ROCm binaries degrade gracefully without throwing', () => {
  const emptyFs = createMockFs({}, {});
  const failingExecSync = () => {
    throw new Error('command not found');
  };

  const result = collectLinuxRocmPreflight({
    fsApi: emptyFs,
    env: {},
    execSyncFn: failingExecSync,
    osApi: { platform: () => 'linux' },
  });

  assert.equal(result.ok, false);
  assert.equal(result.platform, 'linux');
  assert.equal(result.status, 'ERROR');
  assert.equal(result.ttm.available, false);
  assert.equal(result.ttm.ttmPagesLimit, null);
  assert.equal(result.vram.available, false);
  assert.equal(result.vram.recommendedVisionMode, 'cpu');
  assert.equal(result.cgroup.available, false);
  assert.equal(result.cgroup.reclaimablePageCacheBytes, null);
  assert.equal(result.rocm.rocminfoAvailable, false);
  assert.equal(result.rocm.hipccAvailable, false);
  assert.equal(result.envChecks.ok, false);
  assert.ok(result.recommendationsJa.length >= 4);
});
