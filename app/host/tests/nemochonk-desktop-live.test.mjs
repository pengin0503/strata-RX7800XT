import './helpers/isolate-profile.mjs';
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { within } from './helpers/within.mjs';

const binary = process.env.STRATA_NANO_TEST_LLAMA_SERVER;
const model = process.env.STRATA_NANO_TEST_GGUF;

async function port() {
  const socket = createServer();
  socket.listen(0, '127.0.0.1');
  await once(socket, 'listening');
  const result = socket.address().port;
  await new Promise((done, fail) => socket.close(err => err ? fail(err) : done()));
  return result;
}

async function ready(base, child, path, label) {
  for (let attempt = 0; attempt < 300; attempt++) {
    assert.equal(child.exitCode, null, `${label} exited before startup`);
    try {
      if ((await fetch(base + path, { signal: AbortSignal.timeout(1500) })).ok) return;
    } catch { /* The process is still starting. */ }
    await delay(100);
  }
  assert.fail(`${label} never became ready`);
}

test('Desktop discovers a local GGUF and streams actual llama.cpp output', {
  skip: !binary || !model ? 'requires an explicit llama-server and a small local GGUF' : false,
  timeout: 90_000,
}, async t => {
  const home = mkdtempSync(join(tmpdir(), 'strata-nano-live-'));
  const children = [];
  t.after(async () => {
    for (const child of children.reverse()) {
      if (child.exitCode !== null || child.signalCode !== null) continue;
      const done = once(child, 'exit');
      child.kill('SIGKILL');
      await within(done, 5000, 'stop smoke-test child');
    }
    rmSync(home, { recursive: true, force: true });
  });
  const modelPort = await port();
  const modelBase = `http://127.0.0.1:${modelPort}`;
  const exec = (command, args, options) => {
    const child = spawn(command, args, { stdio: 'inherit', ...options });
    children.push(child);
    return child;
  };
  const sidecar = exec('python3', [
    resolve(import.meta.dirname, '../../../scripts/nemochonk_desktop_real.py'),
    '--llama-server', binary, '--model', model, '--port', String(modelPort),
    '--ctx', '512', '--gpu-layers', '0', '--threads', '2',
  ]);
  await ready(modelBase, sidecar, '/health', 'llama-server');

  const hostPort = await port(), hostBase = `http://127.0.0.1:${hostPort}`;
  const env = {
    ...process.env, STRATA_HOME: home, STRATA_MODELS_DIR: join(home, 'models'),
    STRATA_WORKSPACE: join(home, 'work'), STRATA_SETTINGS_FILE: join(home, 'settings.json'),
    STRATA_COMPONENTS_DIR: join(home, 'components'), STRATA_CONTROL_DIR: join(home, 'no-control'),
    STRATA_HARNESS_DIR: join(home, 'no-harness'), STRATA_NATIVE_REPO: join(home, 'no-repo'),
    STRATA_PORT: String(hostPort), STRATA_SHARE_PORT: String(await port()),
    STRATA_TUNNEL_PORT: String(await port()), STRATA_BIND: '127.0.0.1',
    STRATA_REAL_ENGINE: '0', STRATA_AGENT: 'off', STRATA_NO_ACQUIRE: '1',
  };
  const host = exec(process.execPath, ['--import', './tests/helpers/acquire-spy.mjs', 'server/index.mjs'], {
    cwd: resolve(import.meta.dirname, '..'), env,
  });
  await ready(hostBase, host, '/api/health', 'Strata host');

  async function post(path, payload) {
    const response = await fetch(hostBase + path, {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify(payload), signal: AbortSignal.timeout(40_000),
    });
    const body = await response.text();
    assert.equal(response.status, 200, body);
    return body;
  }
  const id = 'nemochonk-nano-95b';
  const draft = { kind: 'custom', name: 'Local Nano', baseUrl: modelBase + '/v1',
    protocol: 'openai-chat', reasoningFormat: 'default', apiKey: '', models: [] };
  const { models } = JSON.parse(await post('/api/model-providers/discover', draft));
  assert.ok(models.some(m => m.id === id), JSON.stringify(models));
  const { connections } = JSON.parse(await post('/api/model-providers', {
    ...draft, models: [{ id, name: 'NemoChonk', vision: false, reasoning: false, maxOutput: 16 }],
  }));
  const frames = (await post('/api/chat/stream', {
    message: 'Once upon a time', maxTokens: 16, history: [], mode: 'bypass',
    agent: false, useTools: false, remoteModel: { connectionId: connections[0].id, modelId: id },
  })).trim().split('\n').map(JSON.parse);
  assert.ok(!frames.some(f => f.type === 'error'), JSON.stringify(frames));
  assert.ok(frames.some(f => f.type === 'delta' && f.text?.trim()), JSON.stringify(frames));
  assert.equal(frames.at(-1).type, 'done', JSON.stringify(frames));
});
