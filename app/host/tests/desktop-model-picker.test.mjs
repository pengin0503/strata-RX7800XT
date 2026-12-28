import test from 'node:test';
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { ggufFixture } from './helpers/local-gguf.mjs';
import { desktopModels, previewDesktopModel } from '../server/desktop-model-picker.mjs';

function files(t) {
  const dir = mkdtempSync(join(tmpdir(), 'model-picker-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const items = [];
  function add(name, arch, extra) {
    const path = join(dir, name);
    ggufFixture(path, { arch, ...extra });
    items.push({ kind: 'model', path, name });
    return path;
  }
  return { dir, items, add };
}
const noImport = () => assert.fail('unexpected native import');

test('renamed Glimmer is routed by metadata from file and folder, never by display name', async t => {
  const { dir, add } = files(t);
  const path = add('renamed.gguf', 'muse-glimmer');
  add('side.gguf', 'dflash');
  for (const input of [path, dir]) {
    const result = await previewDesktopModel(input, noImport);
    assert.equal(result.localModel.engine, 'glimmer');
    assert.equal(result.localModel.path, path);
  }
});

test('one row per complete set, keep unknown architectures, exclude auxiliaries and damaged files', async t => {
  const { dir, items, add } = files(t);
  const first = add('q-00001-of-00002.gguf', 'qwen4exp', { splitCount: 2, splitNo: 0 });
  const second = add('q-00002-of-00002.gguf', 'qwen4exp', { splitCount: 2, splitNo: 1 });
  const any = add('Glimmer.gguf', 'newarch');
  add('orphan-00001-of-00002.gguf', 'qwen4exp', { splitCount: 2, splitNo: 0 });
  add('reader.gguf', 'clip');
  add('broken.gguf', 'muse-glimmer', { truncate: 64 });
  add('whatever.gguf', 'dflash');
  const rows = desktopModels(items);
  assert.deepEqual(rows.map(x => x.path).sort(), [first, any].sort());
  assert.equal(rows.find(x => x.path === first).shards, 2);
  assert.equal((await previewDesktopModel(second, noImport)).localModel.path, first);
  assert.equal((await previewDesktopModel(any, noImport)).localModel.engine, 'llama');
  assert.equal((await previewDesktopModel(dir, noImport)).choices.length, 2);
});

test('non-GGUF inputs keep their native preparation path', async t => {
  const { dir } = files(t);
  const path = join(dir, 'fresh.mix');
  writeFileSync(path, 'mock');
  assert.deepEqual(await previewDesktopModel(path, file => ({ file })), { path, preview: { file: path } });
});

test('local GGUF uses only the selected file, a loopback server and a dedicated chat selection', async t => {
  const { createGlimmerLauncher } = await import('../server/glimmer-launcher.mjs');
  const { createModelProviders } = await import('../server/model-providers.mjs');
  const { readFileSync } = await import('node:fs');
  const { dir, add } = files(t);
  const modelPath = add('custom build.gguf', 'not-in-any-catalog', { context: 512 });
  assert.equal(desktopModels([{ kind: 'model', path: modelPath }])[0].engine, 'llama');
  const modelProviders = createModelProviders({ directory: dir });
  const bin = join(dir, 'mock-server');
  writeFileSync(bin, `#!/usr/bin/env node
const args = process.argv;
const get = flag => args[args.indexOf(flag)+1];
if (get('--model') !== ${JSON.stringify(modelPath)} || get('--host') !== '127.0.0.1' ||
    args.includes('--dflash-model') || get('--ctx-size') !== '512') process.exit(3);
require('node:http').createServer((req,res) => {
  if(req.url !== '/v1/models') return res.writeHead(404).end();
  res.end(JSON.stringify({data:[{id:get('--alias')}]}));
}).listen(+get('--port'),get('--host'));
`, { mode: 0o755 });
  const launcher = createGlimmerLauncher({ modelProviders, dataDir: dir, llamaBin: bin });
  t.after(() => launcher.stop());
  const config = { backend: 'llama', modelPath, ctx: 512, port: 0 };
  const live = await launcher.start(config);
  assert.equal(live.live.backend, 'llama-server');
  assert.equal(live.activeConfig.modelPath, modelPath);
  assert.equal(modelProviders.resolve(live.chatSelection).model.contextMax, 512);
  await assert.rejects(launcher.start({ ...config, modelPath: join(dir, 'missing.gguf') }));
  assert.equal((await launcher.status()).managedPid, live.managedPid);
  assert.equal((await launcher.stop()).running, false);
  writeFileSync(bin, '#!/bin/sh\necho missing-tensor >&2\nexit 1\n');
  await assert.rejects(launcher.start(config), /missing-tensor/);
  assert.match(readFileSync(join(dir, 'model-load.log'), 'utf8'), /missing-tensor/);
});
