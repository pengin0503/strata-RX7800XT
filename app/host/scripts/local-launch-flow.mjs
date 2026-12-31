// Run after npm run build. Uses an isolated home and a controllable mock
// llama-server, so cancelling a load never touches a real model or chat.
import { chromium } from 'playwright-core';
import { requireChromium } from './browser.mjs';
import { ggufFixture } from '../tests/helpers/local-gguf.mjs';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { tmpdir } from 'node:os';
import { once } from 'node:events';
import { fork } from 'node:child_process';
import { createServer } from 'node:net';
import assert from 'node:assert/strict';

const executablePath = requireChromium();
const cwd = resolve(import.meta.dirname, '..');
const home = mkdtempSync(join(tmpdir(), 'strata-picker-'));
const model = join(home, 'models', 'Picker-Smoke.gguf');
const bin = join(home, 'llama-server');
mkdirSync(join(home, 'data'));
mkdirSync(join(home, 'models'));
writeFileSync(join(home, 'data', 'state.json'), JSON.stringify({ setup: { complete: true, dismissed: true } }));
ggufFixture(model);
writeFileSync(bin, `#!/usr/bin/env node
if (process.argv.includes('--help')) {
  console.log('--device --split-mode --gpu-layers --tensor-split --fit --lazy-mode');
  process.exit(0);
}
if (process.argv.includes('--list-devices')) {
  console.log('  ROCm0: AMD Radeon RX 7800 XT (16368 MiB, 15000 MiB free)');
  process.exit(0);
}
console.error('load_tensors: offloaded 49/49 layers to GPU');
console.error('load_tensors: ROCm0 model buffer size = 5.00 MiB');
const arg = key => process.argv[process.argv.indexOf(key) + 1];
const exists = require('node:fs').existsSync;
if (exists(arg('--model') + '.fail')) {
  console.error('VRAM alloc failed at layer 14: Allocation exceeds RX 7800 XT hard 0-swap VRAM cap');
  process.exit(1);
}
require('node:http').createServer((req,res) => {
  const ready = exists(arg('--model') + '.ready');
  res.end(JSON.stringify({data:ready ? [{id:arg('--alias')}] : []}));
}).listen(+arg('--port'), '127.0.0.1');
`, { mode: 0o755 });

const socket = createServer().listen(0, '127.0.0.1');
await once(socket, 'listening');
const { port } = socket.address();
await new Promise(resolve => socket.close(resolve));
const host = fork('server/index.mjs', ['--dist', 'dist'], { cwd, env: {
  ...process.env, HOME: home, STRATA_HOME: home, STRATA_PORT: String(port), STRATA_WORKSPACE: home,
  STRATA_LLAMA_SERVER_BIN: bin, STRATA_MODELS_DIR: join(home, 'models'), STRATA_REAL_ENGINE: '0',
  STRATA_FORCE_DEMO: '1', STRATA_NO_ACQUIRE: '1', STRATA_COMPONENTS_DIR: join(home, 'components'),
}});
let browser, page;
try {
  await once(host, 'message', { signal: AbortSignal.timeout(15000) });
  browser = await chromium.launch({ executablePath, args: ['--disable-gpu'] });
  page = await browser.newPage({ locale: 'ja-JP', viewport: { width: 1320, height: 910 } });
  page.setDefaultTimeout(10000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const base = 'http://127.0.0.1:' + port;
  const button = name => page.getByRole('button', { name, exact: true });
  const status = async () => (await fetch(base + '/api/glimmer/status')).json();
  await page.goto(base + '/#/models/local');
  await page.locator('.local-row').filter({ hasText: 'Picker Smoke' }).click();
  await button('読み込んでチャット').click();
  await button('キャンセル').waitFor();
  const id = (await status()).operation.id;
  await page.reload();
  await button('キャンセル').waitFor();
  assert.equal((await status()).operation.id, id);
  if (process.env.STRATA_FLOW_SHOTS) await page.screenshot({ path: join(process.env.STRATA_FLOW_SHOTS, 'loading.png') });
  await button('キャンセル').click();
  await page.getByText('読み込みをキャンセルしました。').waitFor();
  assert.equal((await status()).managedPid, null);
  await page.setViewportSize({ width: 720, height: 880 });
  writeFileSync(model + '.fail', '');
  await button('読み込む').click();
  await page.getByText(/メモリが不足/).first().waitFor();
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
  if (process.env.STRATA_FLOW_SHOTS) await page.screenshot({ path: join(process.env.STRATA_FLOW_SHOTS, 'error.png') });
  rmSync(model + '.fail');
  writeFileSync(model + '.ready', '');
  await button('読み込んでチャット').click();
  await page.waitForURL(/#\/chat\//);
  const running = await status();
  assert.ok(running.chatSelection.modelId.startsWith('strata-local-'));
  await page.goto(base + '/#/models/local');
  await button('停止').waitFor();
  // Drop only the test connection from the temporary host. Re-registering
  // must leave the already loaded process untouched.
  const deleted = await page.evaluate(async id =>
    (await fetch('/api/model-providers/' + id, { method: 'DELETE' })).ok,
    running.chatSelection.connectionId);
  assert.ok(deleted);
  await button('接続を再試行').click();
  await page.waitForURL(/#\/chat\//);
  const restored = await status();
  assert.equal(restored.managedPid, running.managedPid);
  assert.notEqual(restored.chatSelection.connectionId, running.chatSelection.connectionId);
  await page.goto(base + '/#/models/local');
  await button('停止').click();
  await button('読み込む').waitFor();
  assert.equal((await status()).running, false);
  // Loading another model's settings must not overwrite the running Swift context.
  await page.route('**/api/glimmer/status', async route => {
    const response = await route.fetch();
    const data = await response.json();
    await route.fulfill({ response, json: { ...data, running: true,
      activeConfig: { backend: 'swift', modelPath: '/models/other.gguf', preset: 'code' },
      live: { backend: 'Swift', max_ctx: 131072, loras: [] },
    } });
  });
  await page.reload();
  await page.locator('.local-live').waitFor();
  assert.match(await page.locator('.local-live').innerText(), /Swift · 128K · DFlash-2 Q8/);
  assert.deepEqual(errors, []);
  console.log('PASS: load, reload, cancel, failure, retry into chat, reconnect, stop');
} catch (err) {
  if (page) console.error((await page.locator('body').innerText()).slice(-1000));
  throw err;
} finally {
  await browser?.close();
  if (host.exitCode === null && !host.signalCode) {
    const exit = once(host, 'exit');
    host.kill();
    await exit;
  }
  rmSync(home, { recursive: true, force: true });
}
