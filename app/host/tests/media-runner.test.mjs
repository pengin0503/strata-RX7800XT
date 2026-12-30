// app/host/tests/media-runner.test.mjs
// Offline tests for the real backend process runner. Every I/O boundary is
// injected: no process is spawned, no socket is bound, no GPU is used.
import test from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import {
  discoverBackend, mapMediaError, createRealMediaRunner, BACKEND_ENV,
} from '../server/media-runner.mjs';
import { createMediaIntegration, parseProgressLine } from '../server/media-integration.mjs';

class FakeStream extends EventEmitter {
  write(chunk) { this.emit('data', Buffer.from(chunk)); }
  end() { this.emit('end'); }
}

class FakeChild extends EventEmitter {
  constructor({ onKill } = {}) {
    super();
    this.stdout = new FakeStream();
    this.stderr = new FakeStream();
    this.exitCode = null;
    this.signalCode = null;
    this.signals = [];
    this.onKill = onKill;
  }
  kill(signal = 'SIGTERM') {
    this.signals.push(signal);
    this.onKill?.(signal, this);
    return true;
  }
  finish(code = 0, signal = null) {
    this.exitCode = code;
    this.signalCode = signal;
    this.emit('close', code, signal);
  }
}

function makeExists(set) {
  return p => set.has(p);
}

test('backend discovery: configured path, env vars, default dirs and plain failure', () => {
  const env = {
    HOME: '/home/tester',
    STRATA_SDCPP_BIN: '/custom/sd-cli',
    QWENTTS_BIN: '/opt/qwentts/build/bin/qwentts-cli',
    STRATA_MEDIA_BIN_DIR: '/media/bin',
  };
  const found = new Set([
    '/custom/sd-cli',
    '/opt/qwentts/build/bin/qwentts-cli',
    '/media/bin/sd-cli',
    '/usr/local/bin/qwentts-cli',
  ]);
  const exists = makeExists(found);
  assert.deepEqual(BACKEND_ENV.sdcpp.slice(0, 1), ['STRATA_SDCPP_BIN']);
  assert.equal(discoverBackend('sdcpp', { env, exists }).path, '/custom/sd-cli');
  assert.equal(discoverBackend('sdcpp', { env, exists }).source, 'env:STRATA_SDCPP_BIN');
  assert.equal(discoverBackend('qwentts', { env, exists }).source, 'env:QWENTTS_BIN');
  const dirHit = discoverBackend('sdcpp', { env: { HOME: '/home/tester', STRATA_MEDIA_BIN_DIR: '/media/bin' }, exists });
  assert.equal(dirHit.path, '/media/bin/sd-cli');
  assert.equal(dirHit.source, 'discovered');
  const defaultHit = discoverBackend('qwentts', { env: {}, exists, home: '/home/tester' });
  assert.equal(defaultHit.path, '/usr/local/bin/qwentts-cli');
  const override = discoverBackend('sdcpp', { env, exists, explicitPath: '/pinned/sd-cli' });
  assert.equal(override.ok, false);
  assert.match(override.reason, /\/pinned\/sd-cli/);
  const pinned = discoverBackend('sdcpp', { env, exists: makeExists(new Set([...found, '/pinned/sd-cli'])), explicitPath: '/pinned/sd-cli' });
  assert.equal(pinned.source, 'configured');
  const missing = discoverBackend('qwentts', { env: {}, exists: () => false });
  assert.equal(missing.ok, false);
  assert.match(missing.reason, /STRATA_QWENTTS_BIN/);
  assert.equal(discoverBackend('bogus', { env, exists }).ok, false);
});

test('real runner streams line-buffered progress and extracts output path', async () => {
  const exists = makeExists(new Set(['/opt/bin/sd-cli']));
  let spawned = null;
  let child = null;
  const spawn = (cmd, args, opts) => {
    spawned = { cmd, args, opts };
    child = new FakeChild();
    return child;
  };
  const env = { HOME: '/h', GPU_MAX_HW_QUEUES: '4', HSA_OVERRIDE_GFX_VERSION: '11.0.0', STRATA_DRIVE_TEMP: '/should-not-leak', STRATA_SDCPP_BIN: '/opt/bin/sd-cli' };
  const runner = createRealMediaRunner({ env, exists, spawn });
  const lines = [];
  const done = runner.run({
    id: 'r1', backend: 'sdcpp', args: ['-m', 'model.gguf', '-p', 'cat'],
    request: { task: 'image-t2i' },
    onProgress: line => lines.push(line),
  });
  await Promise.resolve();
  assert.equal(spawned.cmd, '/opt/bin/sd-cli');
  assert.deepEqual(spawned.args, ['-m', 'model.gguf', '-p', 'cat']);
  assert.equal('STRATA_DRIVE_TEMP' in spawned.opts.env, false, 'zero SSD spill guard must strip drive temp');
  assert.equal(spawned.opts.env.GPU_MAX_HW_QUEUES, undefined);
  assert.equal(spawned.opts.env.HSA_OVERRIDE_GFX_VERSION, undefined);
  assert.equal(env.GPU_MAX_HW_QUEUES, '4');
  assert.equal(spawned.opts.stdio.join(','), 'ignore,pipe,pipe');

  child.stdout.write('loading model\n| 2/4 -');
  child.stderr.write('[WARN] vulkan device\n');
  child.stdout.write(' 2.0s/it\n');
  child.stdout.write('Saved to: /tmp/out.png\n');
  child.finish(0);
  const result = await done;
  assert.equal(result.output, '/tmp/out.png');
  assert.equal(result.exitCode, 0);
  assert.equal(result.path, '/opt/bin/sd-cli');
  assert.deepEqual(lines, [
    'loading model', '[WARN] vulkan device', '| 2/4 - 2.0s/it', 'Saved to: /tmp/out.png',
  ]);
  const parsed = lines.map(parseProgressLine).filter(Boolean);
  assert.deepEqual(parsed, [{ step: 2, total: 4, pct: 50 }]);
  assert.equal(runner.snapshot().activeIds.length, 0);
});

test('real runner cancel sends SIGTERM then SIGKILL and maps to cancelled state', async () => {
  const exists = makeExists(new Set(['/opt/bin/qwentts-cli']));
  let child = null;
  const spawn = () => { child = new FakeChild(); return child; };
  const runner = createRealMediaRunner({
    env: { STRATA_QWENTTS_BIN: '/opt/bin/qwentts-cli' },
    exists, spawn, killGraceMs: 5,
  });
  const svc = createMediaIntegration({ enabled: true, runner, runnerMode: 'real' });
  const jobPromise = svc.start({
    modality: 'tts', task: 'tts-ja', modelId: 'qwen3-tts-1.7b', quant: 'int4',
    allowUnverified: true, text: 'こんにちは',
  });
  await Promise.resolve();
  assert.equal(svc.snapshot().activeId, 'media-1');
  assert.equal(runner.snapshot().activeIds.length, 1);
  assert.equal(svc.cancel('media-1').ok, true);
  assert.deepEqual(child.signals, ['SIGTERM']);
  child.finish(null, 'SIGTERM');
  const out = await jobPromise;
  assert.equal(out.job.state, 'cancelled');
  assert.equal(out.job.error, '');
  assert.equal(svc.snapshot().activeId, null);

  // Escalation when the child ignores SIGTERM
  const second = runner.run({ id: 'r2', backend: 'qwentts', args: [] });
  await Promise.resolve();
  runner.cancel('r2', { cancelled: false });
  await new Promise(resolve => setTimeout(resolve, 20));
  assert.deepEqual(child.signals.slice(-2), ['SIGTERM', 'SIGKILL']);
  child.finish(null, 'SIGKILL');
  await assert.rejects(second, /cancelled/i);
});

test('plain-language error mapping covers spawn, OOM, model, GPU, option and exit', async () => {
  assert.match(mapMediaError({ code: 'ENOENT', backend: 'sdcpp', path: '/x/sd-cli' }).message, /not found at \/x\/sd-cli/);
  assert.match(mapMediaError({ code: 'EACCES', path: '/x/sd' }).message, /permission denied/);
  assert.match(mapMediaError({ tail: ['hipErrorOutOfMemory: cannot allocate'] }).message, /Ran out of GPU or host memory/);
  assert.match(mapMediaError({ tail: ['failed to load model from gguf'] }).message, /Model file could not be loaded/);
  assert.match(mapMediaError({ tail: ['VK_ERROR_DEVICE_LOST'] }).message, /GPU backend could not initialize/);
  assert.match(mapMediaError({ tail: ['unknown option: --bogus', 'usage: sd-cli'] }).message, /rejected a command-line option/);
  assert.match(mapMediaError({ code: 2, tail: ['fatal: bad seed'] }).message, /exited with code 2: fatal: bad seed/);
  assert.match(mapMediaError({ cancelled: true }).message, /Media job cancelled/);

  const exists = makeExists(new Set(['/opt/bin/sd-cli']));
  let spawnThrows = true;
  let lastChild = null;
  const runner = createRealMediaRunner({
    env: { STRATA_SDCPP_BIN: '/opt/bin/sd-cli' }, exists,
    spawn: () => {
      if (spawnThrows) { const e = new Error('spawn'); e.code = 'ENOENT'; throw e; }
      lastChild = new FakeChild();
      return lastChild;
    },
  });
  await assert.rejects(runner.run({ id: 'e1', backend: 'sdcpp', args: [] }), /Backend executable not found/);
  spawnThrows = false;
  const svc = createMediaIntegration({ enabled: true, runner, runnerMode: 'real' });
  const bad = svc.start({ modality: 'image', task: 'image-t2i', modelId: 'qwen-image-2512', quant: 'int4' });
  await Promise.resolve();
  assert.ok(lastChild);
  lastChild.stderr.write('hipErrorOutOfMemory: cannot allocate');
  lastChild.finish(1);
  const out = await bad;
  assert.equal(out.ok, false);
  assert.equal(out.job.state, 'error');
  assert.match(out.job.error, /Ran out of GPU or host memory/);
});

test('default-OFF gates: no binary spawned without explicit real runner', async () => {
  const svc = createMediaIntegration({ enabled: false, runner: null, runnerMode: 'off' });
  assert.equal(svc.catalog().runnerMode, 'off');
  assert.equal(svc.catalog().runnerAvailable, false);
  const blocked = await svc.start({ modality: 'image', modelId: 'qwen-image-2512', quant: 'int4' });
  assert.equal(blocked.ok, false);
  assert.match(blocked.reason, /disabled/);
  const enabledNoRunner = createMediaIntegration({ enabled: true, runner: null, runnerMode: 'off' });
  const blocked2 = await enabledNoRunner.start({ modality: 'image', modelId: 'qwen-image-2512', quant: 'int4' });
  assert.equal(blocked2.ok, false);
  assert.match(blocked2.reason, /no media backend runner configured/);
});
