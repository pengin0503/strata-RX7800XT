// Wave 17 deletion duty: zero-consumer GUI declarations and dead public surface stay removed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const read = rel => readFileSync(new URL(rel, root), 'utf8');

const DELETED = Object.freeze({
  'server/agent/preset.mjs': ['REMOVED_DELEGATION_IDS'],
  'server/wddm-vram-supervisor.mjs': ['RX7800XT_TOTAL_VRAM_MIB'],
  'server/windows-gpu.mjs': ['rx7800xtHeadroom'],
});

const PRIVATE_NOW = Object.freeze({
  'src/components/CopyBtn.tsx': ['MenuCloseContext'],
  'src/components/DownloadParts.tsx': ['InstallPart'],
  'src/components/GoalBar.tsx': ['goalStatusText'],
  'src/components/GpuRoles.tsx': ['noteLine'],
  'src/components/LocalRlhfSetting.tsx': ['KldTierInfo', 'AdaptiveBonTelemetry', 'RsdTelemetry', 'VramHeadroomStatus'],
  'src/components/LocalRlhfCompareCard.tsx': ['RlvrAutoTestBadge', 'LocalRlhfBonMeta', 'LocalRlhfRsdMeta', 'LocalRlhfKldTierBadge'],
  'src/components/Num.tsx': ['useTweened'],
  'src/components/SubagentRow.tsx': ['HelperThreadItem'],
  'src/components/TaskBoard.tsx': ['cardTime'],
  'src/lib/agent-pause.ts': ['hostIsPaused'],
  'src/lib/benchmark-card.ts': ['dataUrlToBlob'],
});

const LIVE = Object.freeze({
  'src/components/CopyBtn.tsx': ['CopyBtn', 'CopyMenuItem'],
  'src/components/DownloadParts.tsx': ['DownloadParts'],
  'src/components/GoalBar.tsx': ['GoalBar'],
  'src/components/GpuRoles.tsx': ['GpuRoles'],
  'src/components/LocalRlhfSetting.tsx': ['KldTierCode', 'LocalRlhfSettings', 'DEFAULT_LOCAL_RLHF_SETTINGS'],
  'src/components/LocalRlhfCompareCard.tsx': ['CompareKldTier', 'LocalRlhfCandidate'],
  'src/components/Num.tsx': ['Num'],
  'src/components/SubagentRow.tsx': ['SubagentRow'],
  'src/components/TaskBoard.tsx': ['TaskBoard'],
  'src/lib/agent-pause.ts': ['announcePaused', 'pauseForUpdate'],
  'src/lib/benchmark-card.ts': ['renderBenchCardPng', 'saveBenchCardFile'],
  'server/agent/preset.mjs': ['REMOVED_PLUGIN_IDS'],
  'server/wddm-vram-supervisor.mjs': ['RX7800XT_WDDM_BUDGET_MIB', 'RX7800XT_SAFE_HIP_CAP_MIB'],
  'server/windows-gpu.mjs': ['safeHipCapHeadroom', 'luidName'],
});

test('dead wave-17 GUI declarations are gone while live neighbors remain', () => {
  for (const [rel, names] of Object.entries(DELETED)) {
    const src = read(rel);
    for (const name of names) {
      assert.doesNotMatch(src, new RegExp(`\\b${name}\\b`), `${rel} must not contain ${name}`);
    }
    for (const name of LIVE[rel]) {
      assert.match(src, new RegExp(`\\b${name}\\b`), `${rel} must keep ${name}`);
    }
  }
  for (const [rel, names] of Object.entries(PRIVATE_NOW)) {
    const src = read(rel);
    for (const name of names) {
      assert.doesNotMatch(src, new RegExp(`export\\s+(?:interface|type|function|const|async function)\\s+${name}\\b`),
        `${rel} must not export ${name}`);
      assert.match(src, new RegExp(`(?:interface|type|function|const|async function)\\s+${name}\\b`),
        `${rel} still uses ${name} privately`);
    }
    for (const name of LIVE[rel]) {
      assert.match(src, new RegExp(`\\b${name}\\b`), `${rel} must keep ${name}`);
    }
  }
});

test('no app, host server, or test file references the wave-17 deleted declarations', () => {
  const allDead = Object.values(DELETED).flat();
  for (const dir of ['src', 'server', 'tests']) {
    for (const entry of readdirSync(new URL(dir, root), { recursive: true })) {
      if (typeof entry !== 'string' || !/\.(tsx?|mjs|js)$/.test(entry)) continue;
      const rel = dir + '/' + entry;
      if (rel === 'tests/dead-gui-exports-deletion-wave17.test.mjs') continue;
      const text = read(rel);
      for (const name of allDead) {
        assert.doesNotMatch(text, new RegExp(`\\b${name}\\b`), `${rel} must not reference ${name}`);
      }
    }
  }
});

test('modified host server modules still import cleanly', async () => {
  const preset = await import('../server/agent/preset.mjs');
  const vram = await import('../server/wddm-vram-supervisor.mjs');
  const gpu = await import('../server/windows-gpu.mjs');
  assert.deepEqual(preset.REMOVED_PLUGIN_IDS, ['tool-schedule', 'planning']);
  assert.equal(vram.RX7800XT_SAFE_HIP_CAP_MIB, 14848);
  assert.equal(typeof gpu.safeHipCapHeadroom, 'function');
  assert.equal(typeof gpu.luidName, 'function');
});
