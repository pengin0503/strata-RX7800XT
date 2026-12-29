// Dead EngineExperience dial/profile/preview components have zero consumers and are deleted.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('..', import.meta.url);
const read = rel => readFileSync(new URL(rel, root), 'utf8');
const src = read('src/components/EngineExperience.tsx');
const dead = ['ProfileChoice', 'TuningDials', 'WorkloadChoice', 'ExperienceDetails', 'PerformancePreview', 'Dial', 'MemoryBudget', 'formatNumber', 'angleAt', 'point'];

test('dead EngineExperience exports and their private helpers are gone', () => {
  for (const name of dead) {
    assert.doesNotMatch(src, new RegExp(`\\b${name}\\b`), `${name} must be deleted`);
  }
  assert.doesNotMatch(src, /tuning-controls|useImeKeys|PointerEvent|useId/);
});

test('the live DemoTest, SpeedPair and ModelRun import remain intact', () => {
  assert.match(src, /export function SpeedPair\(/);
  assert.match(src, /export function DemoTest\(/);
  assert.match(read('src/screens/ModelRun.tsx'), /import \{ DemoTest \} from '\.\.\/components\/EngineExperience';/);
});

test('no app or test file references the deleted components', () => {
  for (const dir of ['src', 'tests', 'server', 'scripts']) {
    for (const entry of readdirSync(new URL(dir, root), { recursive: true })) {
      if (typeof entry !== 'string' || !/\.(tsx?|mjs|js)$/.test(entry)) continue;
      const rel = dir + '/' + entry;
      if (rel === 'src/components/EngineExperience.tsx' || rel === 'tests/dead-engine-experience-deletion.test.mjs') continue;
      const text = read(rel);
      for (const name of dead) {
        if (/^(ProfileChoice|TuningDials|WorkloadChoice|ExperienceDetails|PerformancePreview|Dial|MemoryBudget)$/.test(name))
          assert.doesNotMatch(text, new RegExp(`\\b${name}\\b`), `${rel} must not reference ${name}`);
      }
    }
  }
});

test('dead lib modules with zero app or server consumers are deleted', () => {
  const deleted = ['tuning-controls.ts', 'use-elapsed.ts'];
  for (const rel of deleted) {
    assert.throws(() => read(`src/lib/${rel}`), /ENOENT/, `${rel} must be deleted`);
  }
  for (const dir of ['src', 'tests', 'server', 'scripts']) {
    for (const entry of readdirSync(new URL(dir, root), { recursive: true })) {
      if (typeof entry !== 'string' || !/\.(tsx?|mjs|js)$/.test(entry)) continue;
      if (dir + '/' + entry === 'tests/dead-engine-experience-deletion.test.mjs') continue;
      const text = read(dir + '/' + entry);
      for (const name of deleted) {
        assert.doesNotMatch(text, new RegExp(`${name.replace('.', '\\.')}|${name.replace(/\.ts$/, '')}`),
          `${dir}/${entry} must not import the deleted ${name}`);
      }
    }
  }
});
