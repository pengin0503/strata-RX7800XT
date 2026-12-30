// Wave 16 deletion duty: zero-consumer GUI declarations and dead public surface stay removed.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const read = rel => readFileSync(new URL(rel, root), 'utf8');

const DELETED = Object.freeze({
  'src/lib/custom-models.ts': ['CUSTOM_BADGE'],
  'server/models.mjs': ['diskUsage', 'loadedVariant', 'newDownloadId'],
  'server/agent/llm-shape.mjs': ['MARKER_FIELDS'],
  'server/agent/profile.mjs': ['compactionChoice'],
  'server/agent/strata-runtime.mjs': ['maintainHarness', 'setArchived', 'pathToFileURL'],
  'server/agent/tools-settings.mjs': ['INSTRUCTIONS_SERVER'],
  'server/supervisor.mjs': ['describeCommand', 'currentPort'],
  'server/windows-poll.mjs': ['stopPowerShellLoops'],
});

const PRIVATE_NOW = Object.freeze({
  'src/lib/fuzzy.ts': ['FuzzyResult', 'fuzzyMatch'],
  'src/lib/session-log.ts': ['sessionLog'],
});

const LIVE = Object.freeze({
  'src/lib/custom-models.ts': ['customVersion', 'customGroupOf'],
  'src/lib/fuzzy.ts': ['highlight', 'parseScope', 'rank'],
  'src/lib/session-log.ts': ['downloadSessionLog'],
  'server/models.mjs': ['pathFor', 'init', 'runtimeState'],
  'server/agent/llm-shape.mjs': ['markersOf'],
  'server/agent/profile.mjs': ['thresholdRatio', 'setCompactionChoice'],
  'server/agent/strata-runtime.mjs': ['verifyComponent', 'identifyHarness'],
  'server/agent/tools-settings.mjs': ['COMMANDS_SERVER', 'SEARCH_PROVIDERS'],
  'server/supervisor.mjs': ['isRunning', 'logs'],
  'server/windows-poll.mjs': ['untrackWithHost'],
});

test('dead wave-16 GUI declarations are gone while live neighbors remain', () => {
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
      assert.doesNotMatch(src, new RegExp(`export\\s+(?:interface|function|const|async function)\\s+${name}\\b`),
        `${rel} must not export ${name}`);
      assert.match(src, new RegExp(`\\b${name}\\b`), `${rel} still uses ${name} privately`);
    }
    for (const name of LIVE[rel]) {
      assert.match(src, new RegExp(`\\b${name}\\b`), `${rel} must keep ${name}`);
    }
  }
});

test('no app, host server, or test file references the wave-16 deleted declarations', () => {
  const allDead = Object.values(DELETED).flat().filter(name => name !== 'pathToFileURL');
  for (const dir of ['src', 'server', 'tests']) {
    for (const entry of readdirSync(new URL(dir, root), { recursive: true })) {
      if (typeof entry !== 'string' || !/\.(tsx?|mjs|js)$/.test(entry)) continue;
      const rel = dir + '/' + entry;
      if (rel === 'tests/dead-gui-exports-deletion-wave16.test.mjs') continue;
      const text = read(rel);
      for (const name of allDead) {
        assert.doesNotMatch(text, new RegExp(`\\b${name}\\b`), `${rel} must not reference ${name}`);
      }
    }
  }
});

test('modified host server modules still import cleanly', async () => {
  const models = await import('../server/models.mjs');
  const profile = await import('../server/agent/profile.mjs');
  const runtime = await import('../server/agent/strata-runtime.mjs');
  const tools = await import('../server/agent/tools-settings.mjs');
  const supervisor = await import('../server/supervisor.mjs');
  assert.equal(typeof models.pathFor, 'function');
  assert.doesNotMatch(read('server/models.mjs'), /\buid\b/, 'models.mjs no longer imports unused uid');
  assert.equal(typeof profile.thresholdRatio, 'function');
  assert.equal(typeof runtime.verifyComponent, 'function');
  assert.equal(tools.COMMANDS_SERVER, 'strata-commands');
  assert.equal(typeof supervisor.isRunning, 'function');
});
