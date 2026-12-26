/**
 * Linux-only ROCm 10.2 & AMDGPU TTM 85% Preflight Diagnostics (Track 7).
 *
 * Pure Node ESM module with zero external dependencies.
 * Inspects AMDGPU TTM page limits, DRM VRAM totals, cgroup v1/v2 page cache,
 * Strata runtime environment variables, and ROCm toolchain availability.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execSync } from 'node:child_process';

const PAGE_SIZE_BYTES = 4096;
const GIB_BYTES = 1024 ** 3;
const RX7800XT_VRAM_BYTES = 17179869184; // 16 GiB exact
const VISION_GPU_THRESHOLD_GIB = 22;
const VISION_GPU_THRESHOLD_BYTES = VISION_GPU_THRESHOLD_GIB * GIB_BYTES;
const DEFAULT_TTM_WARN_THRESHOLD_GIB = 16;

const TTM_PAGES_LIMIT_PATH = '/sys/module/ttm/parameters/pages_limit';
const DRM_CLASS_PATH = '/sys/class/drm';
const CGROUP_V2_STAT_PATH = '/sys/fs/cgroup/memory.stat';
const CGROUP_V1_STAT_PATH = '/sys/fs/cgroup/memory/memory.stat';

function round2(value) {
  return Number(value.toFixed(2));
}

function safeReadText(fsApi, filePath) {
  try {
    const raw = fsApi.readFileSync(filePath, 'utf8');
    return typeof raw === 'string' ? raw : String(raw);
  } catch {
    return null;
  }
}

function parseStrictNonNegativeInt(raw) {
  if (raw === null || raw === undefined) return null;
  const trimmed = String(raw).trim();
  if (!/^\d+$/.test(trimmed)) return null;
  const num = Number(trimmed);
  return Number.isSafeInteger(num) ? num : null;
}

function parseKeyValueStat(raw) {
  const map = new Map();
  if (!raw) return map;
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const match = trimmed.match(/^([A-Za-z0-9_]+)\s+(\d+)$/);
    if (!match) continue;
    const value = Number(match[2]);
    if (Number.isSafeInteger(value)) {
      map.set(match[1], value);
    }
  }
  return map;
}

function inspectTtm(fsApi, recommendationsJa, { minHealthyGib = DEFAULT_TTM_WARN_THRESHOLD_GIB } = {}) {
  const raw = safeReadText(fsApi, TTM_PAGES_LIMIT_PATH);
  const ttmPagesLimit = parseStrictNonNegativeInt(raw);

  if (ttmPagesLimit === null) {
    recommendationsJa.push(
      `AMDGPU TTMページ上限 (${TTM_PAGES_LIMIT_PATH}) を読み取れませんでした。Linux環境でamdgpuドライバが有効か、またはsysfsの読み取り権限を確認してください。`,
    );
    return {
      available: false,
      sourcePath: TTM_PAGES_LIMIT_PATH,
      ttmPagesLimit: null,
      ttmLimitBytes: null,
      ttmLimitGib: null,
      pinnedRamCap85Bytes: null,
      pinnedRamCap85Gib: null,
      status: 'UNKNOWN',
    };
  }

  const ttmLimitBytes = ttmPagesLimit * PAGE_SIZE_BYTES;
  const ttmLimitGib = round2(ttmLimitBytes / GIB_BYTES);
  const pinnedRamCap85Bytes = Math.floor((ttmPagesLimit * PAGE_SIZE_BYTES * 85) / 100);
  const pinnedRamCap85Gib = round2(pinnedRamCap85Bytes / GIB_BYTES);

  if (ttmPagesLimit === 0) {
    recommendationsJa.push(
      'TTM pages_limit が 0 になっています。GRUBまたはmodprobe設定で `ttm.pages_limit` / `amdgpu.gttsize` を適切に設定してください。',
    );
    return {
      available: true,
      sourcePath: TTM_PAGES_LIMIT_PATH,
      ttmPagesLimit,
      ttmLimitBytes,
      ttmLimitGib,
      pinnedRamCap85Bytes,
      pinnedRamCap85Gib,
      status: 'ERROR',
    };
  }

  if (ttmLimitGib < minHealthyGib) {
    recommendationsJa.push(
      `TTM上限が ${ttmLimitGib} GiB（85%固定RAM上限: ${pinnedRamCap85Gib} GiB）と低く設定されています。推奨値（${minHealthyGib} GiB以上）へ引き上げるため、/etc/modprobe.d/amdgpu.conf 等で \`options ttm pages_limit=...\` を調整し再起動してください。`,
    );
    return {
      available: true,
      sourcePath: TTM_PAGES_LIMIT_PATH,
      ttmPagesLimit,
      ttmLimitBytes,
      ttmLimitGib,
      pinnedRamCap85Bytes,
      pinnedRamCap85Gib,
      status: 'WARN',
    };
  }

  return {
    available: true,
    sourcePath: TTM_PAGES_LIMIT_PATH,
    ttmPagesLimit,
    ttmLimitBytes,
    ttmLimitGib,
    pinnedRamCap85Bytes,
    pinnedRamCap85Gib,
    status: 'OK',
  };
}

function listDrmCards(fsApi) {
  try {
    if (typeof fsApi.readdirSync === 'function') {
      const entries = fsApi.readdirSync(DRM_CLASS_PATH);
      if (Array.isArray(entries)) {
        return entries
          .map(entry => (typeof entry === 'string' ? entry : entry?.name))
          .filter(name => typeof name === 'string' && /^card\d+$/.test(name))
          .sort((a, b) => Number(a.slice(4)) - Number(b.slice(4)));
      }
    }
  } catch {
    // Fall back to direct probing if readdirSync fails.
  }
  return ['card0', 'card1', 'card2', 'card3'];
}

function inspectVram(fsApi, recommendationsJa) {
  const cardNames = listDrmCards(fsApi);
  const cards = [];

  for (const card of cardNames) {
    const vramPath = path.posix.join(DRM_CLASS_PATH, card, 'device', 'mem_info_vram_total');
    const raw = safeReadText(fsApi, vramPath);
    const totalBytes = parseStrictNonNegativeInt(raw);
    if (totalBytes !== null) {
      cards.push({
        card,
        sourcePath: vramPath,
        totalBytes,
        totalGib: round2(totalBytes / GIB_BYTES),
      });
    }
  }

  if (cards.length === 0) {
    recommendationsJa.push(
      `VRAM情報 (${DRM_CLASS_PATH}/card*/device/mem_info_vram_total) を検出できませんでした。安全のためVisionモードはCPU ('cpu') を推奨します。`,
    );
    return {
      available: false,
      card: null,
      sourcePath: null,
      totalBytes: null,
      totalGib: null,
      isRx7800xt16Gib: false,
      belowVisionGpuThreshold: true,
      visionThresholdGib: VISION_GPU_THRESHOLD_GIB,
      recommendedVisionMode: 'cpu',
      cards: [],
      status: 'UNKNOWN',
    };
  }

  // Prefer RX 7800 XT exact 16 GiB card if multiple GPUs exist, otherwise largest VRAM card.
  const selected =
    cards.find(c => c.totalBytes === RX7800XT_VRAM_BYTES) ??
    cards.reduce((best, cur) => (cur.totalBytes > best.totalBytes ? cur : best), cards[0]);

  const isRx7800xt16Gib = selected.totalBytes === RX7800XT_VRAM_BYTES;
  const belowVisionGpuThreshold = selected.totalBytes < VISION_GPU_THRESHOLD_BYTES;
  const recommendedVisionMode = belowVisionGpuThreshold ? 'cpu' : 'gpu';

  return {
    available: true,
    card: selected.card,
    sourcePath: selected.sourcePath,
    totalBytes: selected.totalBytes,
    totalGib: selected.totalGib,
    isRx7800xt16Gib,
    belowVisionGpuThreshold,
    visionThresholdGib: VISION_GPU_THRESHOLD_GIB,
    recommendedVisionMode,
    cards,
    status: 'OK',
  };
}

function inspectCgroup(fsApi, recommendationsJa) {
  const v2Raw = safeReadText(fsApi, CGROUP_V2_STAT_PATH);
  if (v2Raw !== null) {
    const stats = parseKeyValueStat(v2Raw);
    const inactiveFile = stats.get('inactive_file') ?? null;
    const activeFile = stats.get('active_file') ?? null;
    const fileBytes = stats.get('file') ?? null;
    const slabReclaimableBytes = stats.get('slab_reclaimable') ?? null;

    const reclaimablePageCacheBytes =
      fileBytes !== null
        ? fileBytes
        : inactiveFile !== null || activeFile !== null
          ? (inactiveFile ?? 0) + (activeFile ?? 0)
          : null;

    return {
      available: true,
      version: 'v2',
      sourcePath: CGROUP_V2_STAT_PATH,
      reclaimablePageCacheBytes,
      reclaimablePageCacheGib:
        reclaimablePageCacheBytes !== null ? round2(reclaimablePageCacheBytes / GIB_BYTES) : null,
      inactiveFileBytes: inactiveFile,
      activeFileBytes: activeFile,
      slabReclaimableBytes,
      status: reclaimablePageCacheBytes !== null ? 'OK' : 'UNKNOWN',
    };
  }

  const v1Raw = safeReadText(fsApi, CGROUP_V1_STAT_PATH);
  if (v1Raw !== null) {
    const stats = parseKeyValueStat(v1Raw);
    const cacheBytes = stats.get('cache') ?? stats.get('total_cache') ?? null;
    const inactiveFile = stats.get('inactive_file') ?? stats.get('total_inactive_file') ?? null;
    const activeFile = stats.get('active_file') ?? stats.get('total_active_file') ?? null;

    const reclaimablePageCacheBytes =
      cacheBytes !== null
        ? cacheBytes
        : inactiveFile !== null || activeFile !== null
          ? (inactiveFile ?? 0) + (activeFile ?? 0)
          : null;

    return {
      available: true,
      version: 'v1',
      sourcePath: CGROUP_V1_STAT_PATH,
      reclaimablePageCacheBytes,
      reclaimablePageCacheGib:
        reclaimablePageCacheBytes !== null ? round2(reclaimablePageCacheBytes / GIB_BYTES) : null,
      inactiveFileBytes: inactiveFile,
      activeFileBytes: activeFile,
      slabReclaimableBytes: null,
      status: reclaimablePageCacheBytes !== null ? 'OK' : 'UNKNOWN',
    };
  }

  recommendationsJa.push(
    `cgroup memory.stat (${CGROUP_V2_STAT_PATH} / ${CGROUP_V1_STAT_PATH}) を読み取れませんでした。回収可能ページキャッシュの監視が制限されます。`,
  );
  return {
    available: false,
    version: null,
    sourcePath: null,
    reclaimablePageCacheBytes: null,
    reclaimablePageCacheGib: null,
    inactiveFileBytes: null,
    activeFileBytes: null,
    slabReclaimableBytes: null,
    status: 'UNKNOWN',
  };
}

function inspectEnvChecks(env, recommendationsJa) {
  const safeEnv = env ?? {};
  const kvFp8Actual = safeEnv.STRATA_KV_FP8 ?? null;
  const kvFp8Ok = kvFp8Actual === '0';

  if (!kvFp8Ok) {
    recommendationsJa.push(
      kvFp8Actual === '1'
        ? 'STRATA_KV_FP8=1 が設定されています。RX 7800 XT / ROCm 10.2環境では品質低下や不安定化を避けるため `STRATA_KV_FP8=0` を設定してください。'
        : `STRATA_KV_FP8 が '${kvFp8Actual ?? '<未設定>'}' です。安定動作のため \`STRATA_KV_FP8=0\` を明示的に設定してください。`,
    );
  }

  const noArenaThpActual = safeEnv.STRATA_NO_ARENA_THP ?? null;
  const noArenaThpOk = noArenaThpActual === '1';

  if (!noArenaThpOk) {
    recommendationsJa.push(
      `STRATA_NO_ARENA_THP が '${noArenaThpActual ?? '<未設定>'}' です。THPアリーナ干渉によるメモリ肥大化・遅延を防ぐため \`STRATA_NO_ARENA_THP=1\` を設定してください。`,
    );
  }

  const items = [
    {
      name: 'STRATA_KV_FP8',
      expected: '0',
      actual: kvFp8Actual,
      ok: kvFp8Ok,
    },
    {
      name: 'STRATA_NO_ARENA_THP',
      expected: '1',
      actual: noArenaThpActual,
      ok: noArenaThpOk,
    },
  ];

  return {
    ok: kvFp8Ok && noArenaThpOk,
    status: kvFp8Ok && noArenaThpOk ? 'OK' : 'WARN',
    STRATA_KV_FP8: { expected: '0', actual: kvFp8Actual, ok: kvFp8Ok },
    STRATA_NO_ARENA_THP: { expected: '1', actual: noArenaThpActual, ok: noArenaThpOk },
    items,
  };
}

function runProbe(execSyncFn, command) {
  try {
    const out = execSyncFn(command, {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 5000,
    });
    return { ok: true, output: typeof out === 'string' ? out.trim() : String(out ?? '').trim() };
  } catch {
    return { ok: false, output: '' };
  }
}

function inspectRocm(execSyncFn, recommendationsJa) {
  const rocminfoProbe = runProbe(execSyncFn, 'rocminfo');
  const hipccProbe = runProbe(execSyncFn, 'hipcc --version');

  const rocminfoAvailable = rocminfoProbe.ok;
  const hipccAvailable = hipccProbe.ok;

  const hipVersionMatch = hipccProbe.output.match(/HIP version:\s*([0-9]+\.[0-9]+(?:\.[0-9]+)?[^\s]*)/i);
  const hipccVersion = hipVersionMatch ? hipVersionMatch[1] : null;
  const rocmVersionMatch =
    rocminfoProbe.output.match(/ROCm\s*(?:version)?[:\s]+([0-9]+\.[0-9]+(?:\.[0-9]+)?)/i) ??
    hipVersionMatch;
  const rocmVersion = rocmVersionMatch ? rocmVersionMatch[1] : null;

  if (!rocminfoAvailable) {
    recommendationsJa.push(
      '`rocminfo` が見つからないか実行に失敗しました。ROCm 10.2ランタイムをインストールし、PATHに `/opt/rocm/bin` を追加してください。',
    );
  }
  if (!hipccAvailable) {
    recommendationsJa.push(
      '`hipcc` が見つからないか実行に失敗しました。HIP開発ツールキット (ROCm 10.2) を確認し、PATHに `/opt/rocm/bin` を追加してください。',
    );
  }

  let status = 'OK';
  if (!rocminfoAvailable && !hipccAvailable) {
    status = 'ERROR';
  } else if (!rocminfoAvailable || !hipccAvailable) {
    status = 'WARN';
  }

  return {
    rocminfoAvailable,
    hipccAvailable,
    hipccVersion,
    rocmVersion,
    status,
  };
}

export function collectLinuxRocmPreflight({
  fsApi = fs,
  env = process.env,
  execSyncFn = execSync,
  osApi = os,
} = {}) {
  const recommendationsJa = [];
  const hostPlatform = typeof osApi?.platform === 'function' ? osApi.platform() : process.platform;

  if (hostPlatform !== 'linux') {
    recommendationsJa.push(
      `現在のホストOS (${hostPlatform}) はLinuxではありません。このプリフライト診断はLinux ROCm 10.2環境専用です。`,
    );
  }

  const ttm = inspectTtm(fsApi, recommendationsJa);
  const vram = inspectVram(fsApi, recommendationsJa);
  const cgroup = inspectCgroup(fsApi, recommendationsJa);
  const envChecks = inspectEnvChecks(env, recommendationsJa);
  const rocm = inspectRocm(execSyncFn, recommendationsJa);

  const hasError = ttm.status === 'ERROR' || rocm.status === 'ERROR';
  const hasWarn =
    ttm.status === 'WARN' ||
    ttm.status === 'UNKNOWN' ||
    vram.status === 'UNKNOWN' ||
    cgroup.status === 'UNKNOWN' ||
    !envChecks.ok ||
    rocm.status === 'WARN';

  const status = hasError ? 'ERROR' : hasWarn ? 'WARN' : 'READY';
  const ok = status === 'READY';

  return {
    ok,
    platform: 'linux',
    status,
    ttm,
    vram,
    cgroup,
    envChecks,
    rocm,
    recommendationsJa,
  };
}
