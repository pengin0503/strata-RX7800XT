// Dead SSD streaming plan classifier removed from native-fit.ts; live fit helpers stay intact.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { transform } from 'esbuild';

const root = resolve(import.meta.dirname, '..');
const fit = readFileSync(resolve(root, 'src/lib/native-fit.ts'), 'utf8');
const { code } = await transform(fit, { loader: 'ts', format: 'esm' });
const live = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);

function allSources(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const p = resolve(dir, name);
    const st = statSync(p);
    if (st.isDirectory()) {
      if (!['node_modules', '.git', 'tmp', 'dist'].includes(name)) out.push(...allSources(p));
    } else if (/\.(ts|tsx|mjs|js)$/.test(name)) out.push(p);
  }
  return out;
}

test('ssdStreamingMode and its plan types are gone from the host source tree', () => {
  assert.doesNotMatch(fit, /SsdStreamingMode|SsdStreamingPlan|ssdStreamingMode/);
  assert.equal('ssdStreamingMode' in live, false);
  const files = [...allSources(resolve(root, 'src')), ...allSources(resolve(root, 'server')),
                 ...allSources(resolve(root, '../../tests'))];
  for (const p of files) {
    assert.doesNotMatch(readFileSync(p, 'utf8'), /\bssdStreamingMode\b/, p);
  }
});

test('live native-fit helpers remain exported and usable', () => {
  for (const name of ['cardRoomGb', 'pooledVramGb', 'runCards', 'fitOn', 'versionFit', 'contextCacheGb']) {
    assert.equal(typeof live[name], 'function', name);
  }
  assert.equal(live.cardRoomGb([{ vram_gb: 11.9 }, { uma: true, dedicated_gb: 64, vram_gb: 95.8 }]), 64);
  assert.equal(live.pooledVramGb([{ vram_gb: 16 }, { vram_gb: 12 }, { integrated: true, vram_gb: 8 }]), 28);
});
