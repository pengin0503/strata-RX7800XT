// app/host/tests/media-integration.test.mjs
// Offline tests for the default-OFF media backend integration layer.
// No GPU, no process spawn, no localhost bind, no bundled binaries.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BACKENDS, MODELS, RX_CAP_MIB, RTX_CAP_MIB, RAM_CAP_MIB,
  modelById, planVramPlacement, estimatePhaseMib, selectMediaModel,
  parseProgressLine, buildBackendArgs, createMediaIntegration,
} from '../server/media-integration.mjs';

test('backend catalog declares comparison facts and verification status', () => {
  assert.deepEqual(Object.keys(BACKENDS), ['sdcpp', 'qwentts', 'comfyui']);
  for (const b of Object.values(BACKENDS)) {
    assert.equal(b.multiGpuSplit, false);
    assert.equal(b.verification, 'PRIMARY-UNVERIFIED');
  }
  assert.ok(MODELS.length >= 10);
  assert.ok(modelById('qwen-image-2512').primary);
  assert.ok(modelById('qwen-image-edit-2511').primary);
  assert.ok(modelById('qwen3-tts-1.7b').primary);
  assert.ok(modelById('wan22-a14b').primary);
  assert.equal(modelById('missing'), null);
});

test('VRAM placement enforces LLM exclusion/eviction and 0-swap guard', () => {
  assert.equal(RX_CAP_MIB, 15872);
  assert.equal(RTX_CAP_MIB, 12288);
  assert.equal(RAM_CAP_MIB, 32768);
  const keep = planVramPlacement({ peakMib: 9000, llmVramMib: 5000 });
  assert.equal(keep.ok, true);
  assert.equal(keep.effectivePolicy, 'keep');
  assert.equal(keep.evictLlm, false);
  const shrink = planVramPlacement({ peakMib: 12000, llmVramMib: 7000 });
  assert.equal(shrink.effectivePolicy, 'shrink');
  assert.equal(shrink.shrinkLlm, true);
  const unload = planVramPlacement({ peakMib: 15000, llmVramMib: 8000 });
  assert.equal(unload.effectivePolicy, 'unload');
  assert.equal(unload.evictLlm, true);
  assert.equal(unload.ok, true);
  assert.equal(planVramPlacement({ peakMib: 20000 }).ok, false);
  assert.equal(planVramPlacement({ peakMib: 9000, policy: 'keep', llmVramMib: 12000 }).ok, false);
  assert.equal(planVramPlacement({ peakMib: 9000, ramMib: 1024 }).ok, false);
  assert.equal(planVramPlacement({ peakMib: -1 }).ok, false);
  assert.equal(planVramPlacement({ peakMib: 9000, policy: 'bogus' }).ok, false);
});

test('model/quant selection gates unverified Japanese, voice clone and editing', () => {
  assert.equal(estimatePhaseMib(modelById('wan22-a14b'), 'int4'), 9650 + 254 + 2048);
  assert.equal(estimatePhaseMib(modelById('qwen-image-2.1-turbo'), 'fp8'), null);
  const allowed = selectMediaModel({ modality: 'tts', modelId: 'qwen3-tts-1.7b', quant: 'int4' });
  assert.equal(allowed.ok, true);
  assert.equal(allowed.backend, 'qwentts');
  assert.deepEqual(allowed.warnings, []);
  const smallClone = selectMediaModel({ modality: 'tts', task: 'tts-voice-clone', modelId: 'qwen3-tts-0.6b', quant: 'int4' });
  assert.equal(smallClone.ok, true);
  assert.equal(selectMediaModel({ modality: 'image', task: 'image-edit', modelId: 'qwen-image-edit-2511', quant: 'int4' }).ok, true);
  const edit = selectMediaModel({ modality: 'image', task: 'image-inpaint', modelId: 'qwen-image-2512', quant: 'int4' });
  assert.equal(edit.ok, false);
  assert.match(edit.reason, /does not support image-inpaint/);
  assert.equal(selectMediaModel({ modality: 'image', task: 'image-edit', modelId: 'qwen-image-2.1-turbo', quant: 'int4', allowUnverified: true }).ok, true);
  const clone = selectMediaModel({ modality: 'tts', task: 'tts-voice-clone', modelId: 'kokoro-82m', quant: 'fp16', allowUnverified: true });
  assert.equal(clone.ok, false);
  assert.equal(selectMediaModel({ modality: 'video', modelId: 'wan22-a14b', quant: 'int4' }).ok, true);
  assert.equal(selectMediaModel({ modality: 'video', modelId: 'wan22-a14b', quant: 'fp8' }).ok, false);
  assert.equal(selectMediaModel({ modality: 'image', modelId: 'wan22-a14b', quant: 'int4' }).ok, false);
  assert.equal(selectMediaModel({ modality: 'tts', modelId: 'missing' }).ok, false);
});

test('progress parsing handles sd.cpp / qwentts / percent formats', () => {
  assert.deepEqual(parseProgressLine('| 3/8 - 1.2s/it'), { step: 3, total: 8, pct: 37.5 });
  assert.deepEqual(parseProgressLine('step 5 of 10'), { step: 5, total: 10, pct: 50 });
  assert.deepEqual(parseProgressLine('progress: 42.5%'), { pct: 42.5 });
  assert.equal(parseProgressLine('loading model'), null);
  assert.equal(parseProgressLine('| 9/8 -'), null);
});

test('CLI arg construction includes editing and tiling control points', () => {
  const sd = buildBackendArgs({
    backend: 'sdcpp', model: modelById('qwen-image-2512'), quant: 'int4',
    placement: { peakMib: 18000 },
    request: { task: 'image-inpaint', prompt: 'a fox', negativePrompt: 'blur', imagePath: '/tmp/base.png', maskPath: '/tmp/mask.png', width: 1024, height: 1024, steps: 8, tiling: true },
  });
  assert.ok(sd.includes('--image') && sd.includes('/tmp/base.png'));
  assert.ok(sd.includes('--mask') && sd.includes('/tmp/mask.png'));
  assert.ok(sd.includes('--vae-tiling'));
  assert.ok(sd.includes('--sigmas') === false);
  const sig = buildBackendArgs({ backend: 'sdcpp', model: modelById('qwen-image-2.1-turbo'), quant: 'int4', request: { sigmas: '1.0,0.5,0.0' } });
  assert.ok(sig.includes('--sigmas') && sig.includes('1.0,0.5,0.0'));
  const tts = buildBackendArgs({ backend: 'qwentts', model: modelById('qwen3-tts-1.7b'), quant: 'int4', request: { text: 'こんにちは', refAudio: '/tmp/voice.wav', outPath: '/tmp/out.wav' } });
  assert.ok(tts.includes('--ref-audio') && tts.includes('/tmp/voice.wav'));
  assert.ok(tts.includes('こんにちは'));
});

test('default-OFF integration refuses jobs and exposes catalog', async () => {
  const svc = createMediaIntegration();
  assert.equal(svc.enabled, false);
  assert.equal(svc.catalog().enabled, false);
  assert.equal(svc.snapshot().runnerAvailable, false);
  const res = await svc.start({ modality: 'image', modelId: 'qwen-image-2512', quant: 'int4', allowUnverified: true });
  assert.equal(res.ok, false);
  assert.match(res.reason, /disabled/);
});

test('fake backend: lifecycle, progress, single-flight and cancel', async () => {
  const events = [];
  let shouldCancel = false;
  const runner = {
    async run({ onProgress, token }) {
      onProgress('| 2/4 -');
      onProgress('| 4/4 -');
      while (!token.cancelled && !shouldCancel) await new Promise(resolve => setTimeout(resolve, 2));
      return { output: '/tmp/out.png' };
    },
    cancel() { shouldCancel = true; },
  };
  const svc = createMediaIntegration({ enabled: true, runner, emit: s => events.push(s.activeId) });
  const first = svc.start({ modality: 'image', task: 'image-t2i', modelId: 'qwen-image-2.1-turbo', quant: 'int4', gpuPolicy: 'unload' });
  const second = await svc.start({ modality: 'image', modelId: 'qwen-image-2.1-turbo', quant: 'int4' });
  assert.equal(second.ok, false);
  assert.match(second.reason, /already running/);
  const snap = svc.snapshot();
  assert.equal(snap.activeId, 'media-1');
  assert.equal(snap.jobs[0].gpuPolicy, 'unload');
  assert.equal(snap.jobs[0].progress, 100);
  assert.equal(svc.cancel('media-1').ok, true);
  const done = await first;
  assert.equal(done.job.state, 'cancelled');
  assert.equal(svc.snapshot().activeId, null);
  assert.equal(svc.snapshot().jobs[0].state, 'cancelled');
  assert.ok(events.includes('media-1'));
  assert.equal(svc.cancel('media-1').ok, false);
  assert.equal(svc.cancel('media-999').ok, false);
});

test('fake backend: error propagation and successful completion', async () => {
  const runner = {
    async run({ request }) {
      if (request.fail) throw new Error('backend exit 1');
      return { output: '/tmp/speech.wav' };
    },
  };
  const svc = createMediaIntegration({ enabled: true, runner });
  const bad = await svc.start({ modality: 'tts', modelId: 'qwen3-tts-1.7b', quant: 'int4', allowUnverified: true, fail: true });
  assert.equal(bad.ok, false);
  assert.equal(bad.job.state, 'error');
  assert.match(bad.job.error, /backend exit 1/);
  const good = await svc.start({ modality: 'image', modelId: 'qwen-image-2.1-turbo', quant: 'int4' });
  assert.equal(good.ok, true);
  assert.equal(good.job.state, 'done');
  assert.deepEqual(good.job.result, { output: '/tmp/speech.wav' });
});
