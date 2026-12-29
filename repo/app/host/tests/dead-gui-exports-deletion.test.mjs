// Zero-consumer GUI exports and their private helpers are deleted; live neighbors remain intact.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const read = rel => readFileSync(new URL(rel, root), 'utf8');

const DEAD = Object.freeze({
  'src/components/ui.tsx': ['MetricGrid'],
  'src/lib/answer-text.ts': ['isTidy'],
  'src/lib/chat-folder.ts': ['hasInitiallyChosenFolder', 'useFolderInitiallyChosen', 'markFolderInitiallyChosen', 'INITIAL_FOLDER_KEY'],
  'src/lib/experience.ts': ['durationText'],
  'src/lib/time-skip.ts': ['timeSkipNeedsReview'],
  'server/rx7800xt/os-runtime-profile.mjs': ['resolveOsRuntimeProfile'],
  'server/rx7800xt/gsq-rco-parity.mjs': ['QWEN4_ALL_BUILDS', 'isQwen4GgufBuild'],
  'server/rx7800xt/ultra-telemetry-kpis.mjs': ['worstLevel'],
  'server/rx7800xt/voice-engine.mjs': ['VOICE_ENGINE_STATES'],
  'server/rx7800xt/docs-pack.mjs': ['SQLITE_PACK_PRAGMAS'],
  'server/rx7800xt/ram-guard.mjs': ['SECONDARY_RTX3060_VRAM_CAP_MIB'],
});

const LIVE = Object.freeze({
  'src/components/ui.tsx': ['ErrorNotice'],
  'src/lib/answer-text.ts': ['tidyAnswer'],
  'src/lib/chat-folder.ts': ['useChatFolder', 'copyChatFolder'],
  'src/lib/experience.ts': ['sourceText'],
  'src/lib/time-skip.ts': ['timeSkipCheckOutcomes'],
  'server/rx7800xt/os-runtime-profile.mjs': ['detectOsRuntimeProfile'],
  'server/rx7800xt/gsq-rco-parity.mjs': ['qwen4GgufBuildOf'],
  'server/rx7800xt/ultra-telemetry-kpis.mjs': ['LEVEL_RANK'],
  'server/rx7800xt/voice-engine.mjs': ['MAX_VOICE_TEXT_CHARS'],
  'server/rx7800xt/docs-pack.mjs': ['DOCS_TOOL_DEFINITIONS'],
  'server/rx7800xt/ram-guard.mjs': ['SECONDARY_RTX3060_VRAM_CAP_GIB'],
});

test('dead GUI exports and their private helpers are gone while live neighbors remain', () => {
  for (const [rel, names] of Object.entries(DEAD)) {
    const src = read(rel);
    for (const name of names) {
      assert.doesNotMatch(src, new RegExp(`\\b${name}\\b`), `${rel} must not contain ${name}`);
    }
    for (const name of LIVE[rel]) {
      assert.match(src, new RegExp(`\\b${name}\\b`), `${rel} must keep ${name}`);
    }
  }
});

test('no app, host server, or test file references the deleted symbols', () => {
  const allDead = Object.values(DEAD).flat();
  for (const dir of ['src', 'server', 'tests']) {
    for (const entry of readdirSync(new URL(dir, root), { recursive: true })) {
      if (typeof entry !== 'string' || !/\.(tsx?|mjs|js)$/.test(entry)) continue;
      const rel = dir + '/' + entry;
      if (rel === 'tests/dead-gui-exports-deletion.test.mjs') continue;
      const text = read(rel);
      for (const name of allDead) {
        assert.doesNotMatch(text, new RegExp(`\\b${name}\\b`), `${rel} must not reference ${name}`);
      }
    }
  }
});
