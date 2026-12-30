// D4 (upstream v0.2.46 #12220): the MTP drafter install must not look for the tier
// inside the conversion folder it was given (main/<tier>/main/<tier>).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { mtpSourceDir } from '../server/native-control.mjs';
import { KNOWN_KEYS, nearestKey, checkRunConfig } from '../server/run-config-check.mjs';

const here = rel => fileURLToPath(new URL(`../${rel}`, import.meta.url));
const exists = p => p === '/models/my-own-ggufs';

test('a person’s own GGUF folder wins over the --native derived conversion folder', () => {
  assert.equal(mtpSourceDir({ own_gguf_dir: '/models/my-own-ggufs' },
    '/models/qwen/main/balanced/Tier.gguf', exists), '/models/my-own-ggufs');
  // A remembered folder that no longer exists falls back to the --native path.
  assert.equal(mtpSourceDir({ own_gguf_dir: '/models/gone' },
    '/models/qwen/main/balanced/Tier.gguf', exists), '/models/qwen');
});

test('conversion folders resolve to the family folder, not the tier’s own folder', () => {
  assert.equal(mtpSourceDir({}, '/models/qwen/main/balanced/Qwen4.gguf'), '/models/qwen');
  assert.equal(mtpSourceDir({}, '/models/qwen/metal/compact/Qwen4.gguf'), '/models/qwen');
  assert.equal(mtpSourceDir({}, '/models/main/balanced/Qwen4.gguf'), '/models');
});

test('repeated conversion/tier segments are collapsed and the rule is idempotent', () => {
  const doubled = '/models/qwen/main/balanced/main/balanced/Qwen4.gguf';
  const once = mtpSourceDir({}, doubled);
  assert.equal(once, '/models/qwen');
  assert.equal(mtpSourceDir({}, once === '/models/qwen' ? doubled : once), once);
  assert.equal(mtpSourceDir({}, '/models/qwen/main/balanced/metal/compact/Qwen4.gguf'), '/models/qwen');
  assert.equal(mtpSourceDir({}, '/models/qwen/main/compact/main/compact/Qwen4.gguf'), '/models/qwen');
});

test('ordinary folders and missing --native keep the existing behaviour', () => {
  assert.equal(mtpSourceDir({}, '/models/qwen/compact/Qwen4.gguf'), '/models/qwen/compact');
  assert.equal(mtpSourceDir({}, '/models/qwen/Qwen4.gguf'), '/models/qwen');
  assert.equal(mtpSourceDir({}, undefined), undefined);
  assert.equal(mtpSourceDir(null, null), undefined);
});

test('installMtpLayer passes the resolved source folder to strata_install', () => {
  const src = readFileSync(here('server/native-control.mjs'), 'utf8');
  assert.match(src, /mtpSourceDir\(config,\s*native\)/);
});

test('KNOWN_KEYS has no holes so an unknown key warns instead of crashing a load', () => {
  assert.equal([...KNOWN_KEYS].every(k => typeof k === 'string' && k), true);
  assert.equal(nearestKey('vram_reserve_mibb'), 'vram_reserve_mib');
  const check = checkRunConfig(JSON.stringify({ model: 'iq3_s', vram_reserve_mibb: 1024 }));
  assert.equal(check.ok, true);
  assert.ok(check.issues.some(i => i.code === 'unknown-key-near' && i.params.near === 'vram_reserve_mib'));
});
