// app/host/tests/media-catalog.test.mjs
// Offline tests for the verified media catalog, download state and
// disk/VRAM/RAM/capacity checks. No network, GPU, process or socket.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  VERIFIED_SOURCES, VERIFICATION_TAG, ADDITIONAL_MODELS,
  applyVerifiedCatalog, checkModelFit, createDownloadStateStore, diskFreeMibOf,
  defaultQuantFor,
} from '../server/media-catalog.mjs';
import {
  MODELS, modelById, selectMediaModel, createMediaIntegration,
} from '../server/media-integration.mjs';

test('verified HF API facts: exact ids, tasks and apache-2.0 licenses', () => {
  assert.equal(VERIFICATION_TAG, 'VERIFIED-HF-API-2026-12-30');
  const expected = [
    ['Qwen/Qwen-Image-2512', 'qwen-image-2512', 'text-to-image'],
    ['Qwen/Qwen-Image-Edit-2511', 'qwen-image-edit-2511', 'image-to-image (edit)'],
    ['Tongyi-MAI/Z-Image-Turbo', 'z-image-turbo', 'text-to-image'],
    ['Qwen/Qwen3-TTS-12Hz-1.7B-Base', 'qwen3-tts-1.7b', 'voice-clone, languages incl ja'],
    ['Qwen/Qwen3-TTS-12Hz-0.6B-Base', 'qwen3-tts-0.6b', 'voice-clone, languages incl ja'],
    ['Wan-AI/Wan2.2-T2V-A14B', 'wan22-a14b', 'text-to-video'],
  ];
  assert.deepEqual(VERIFIED_SOURCES.map(v => [v.hfId, v.modelId, v.task]), expected);
  for (const v of VERIFIED_SOURCES) {
    assert.equal(v.license, 'apache-2.0');
    const m = modelById(v.modelId);
    assert.ok(m, `missing catalog entry ${v.modelId}`);
    assert.equal(m.hfId, v.hfId);
    assert.equal(m.license, 'apache-2.0');
    assert.equal(m.verification, VERIFICATION_TAG);
  }
  assert.equal(modelById('qwen3-tts-1.7b').requirements.japanese, 'verified');
  assert.equal(modelById('qwen3-tts-1.7b').requirements.voiceClone, 'verified');
  assert.equal(modelById('qwen3-tts-0.6b').requirements.voiceClone, 'verified');
  assert.equal(modelById('qwen-image-edit-2511').requirements.editing, 'verified');
  assert.equal(modelById('qwen-image-2512').caps.includes('image-edit'), false);
  assert.equal(modelById('z-image-turbo').caps.includes('image-edit'), false);
  assert.equal(modelById('wan22-a14b').caps.includes('video-t2v'), true);
});

test('remaining unverified entries keep their unverified tags', () => {
  assert.equal(modelById('flux2-klein').verification, 'PRIMARY-UNVERIFIED');
  assert.equal(modelById('chatterbox-multilingual').verification, 'PRIMARY-UNVERIFIED');
  assert.equal(modelById('pocket-tts').verification, 'PRIMARY-UNVERIFIED');
  assert.equal(modelById('kokoro-82m').verification, 'PRIMARY-UNVERIFIED');
  assert.equal(modelById('hunyuanvideo-1.5').verification, 'PRIMARY-UNVERIFIED');
  assert.equal(modelById('wan22-ti2v-5b').verification, 'REPO-DOC');
  const applied = applyVerifiedCatalog([modelById('flux2-klein')]);
  assert.equal(applied[0].verification, 'PRIMARY-UNVERIFIED');
  assert.equal(ADDITIONAL_MODELS.length, 2);
  const unverifiedSelection = selectMediaModel({ modality: 'image', modelId: 'flux2-klein', quant: 'int4' });
  assert.ok(unverifiedSelection.warnings.some(w => w.includes('not confirmed from primary source')));
});

test('editing, Japanese and voice clone gating follows verified facts', () => {
  assert.equal(selectMediaModel({ modality: 'image', task: 'image-edit', modelId: 'qwen-image-edit-2511', quant: 'int4' }).ok, true);
  assert.equal(selectMediaModel({ modality: 'image', task: 'image-i2i', modelId: 'qwen-image-edit-2511', quant: 'int4' }).ok, true);
  assert.equal(selectMediaModel({ modality: 'image', task: 'image-t2i', modelId: 'qwen-image-2512', quant: 'int4' }).ok, true);
  assert.equal(selectMediaModel({ modality: 'image', task: 'image-t2i', modelId: 'z-image-turbo', quant: 'int4' }).ok, true);
  assert.equal(selectMediaModel({ modality: 'image', task: 'image-edit', modelId: 'qwen-image-2512', quant: 'int4' }).ok, false);
  assert.equal(selectMediaModel({ modality: 'tts', task: 'tts-ja', modelId: 'qwen3-tts-1.7b', quant: 'int4' }).ok, true);
  assert.equal(selectMediaModel({ modality: 'tts', task: 'tts-voice-clone', modelId: 'qwen3-tts-0.6b', quant: 'int4' }).ok, true);
  assert.equal(selectMediaModel({ modality: 'tts', task: 'tts-voice-clone', modelId: 'kokoro-82m', quant: 'fp16', allowUnverified: true }).ok, false);
  assert.equal(selectMediaModel({ modality: 'video', task: 'video-t2v', modelId: 'wan22-a14b', quant: 'int4' }).ok, true);
});

test('disk + VRAM fit check for RX 16 GB, RTX 12 GB, RAM 32 GB and system-wide swap telemetry', () => {
  // qwen-image-edit-2511 Q4_K_M estimate 12500 + 700 VAE + 2048 scratch
  const model = modelById('qwen-image-edit-2511');
  assert.equal(defaultQuantFor(model), 'int4');
  const fit = checkModelFit({ model, quant: 'int4', diskFreeMib: 40000, llmVramMib: 4000 });
  assert.equal(fit.ok, true);
  assert.equal(fit.peakMib, 12500 + 700 + 2048);
  assert.equal(fit.requiredDiskMib, Math.ceil(12500 * 1.15) + 512);
  assert.equal(fit.diskOk, true);
  assert.equal(fit.fitsRx, true);
  assert.equal(fit.fitsRtx, false); // > 12288 MiB
  assert.equal(fit.swapBytes, 0);
  assert.equal(checkModelFit({ model, quant: 'int4', diskFreeMib: 1000 }).diskOk, false);
  assert.equal(checkModelFit({ model, quant: 'int4', diskFreeMib: null }).ok, false);
  assert.equal(checkModelFit({ model, quant: 'int4', diskFreeMib: 40000, swapBytes: 4096 }).ok, true);
  assert.equal(checkModelFit({ model, quant: 'int4', diskFreeMib: 40000, ramMib: 1024 }).ok, false);
  assert.equal(checkModelFit({ model, quant: 'fp16', diskFreeMib: 100000 }).fitsRx, false);
  // TTS sidecar fits RTX 3060 12 GB while LLM occupies RX
  const tts = modelById('qwen3-tts-1.7b');
  const sidecar = checkModelFit({ model: tts, quant: 'int4', diskFreeMib: 40000, llmVramMib: 12000, llmRtxVramMib: 0 });
  assert.equal(sidecar.ok, true);
  assert.equal(sidecar.fitsRtx, true);
  assert.equal(sidecar.fitsRx, true);
});

test('download-state ledger: refresh, transitions and validation', () => {
  const present = new Set(['/models/qwen-image-edit-2511-int4.gguf']);
  const store = createDownloadStateStore({
    modelsDir: '/models',
    statfs: () => ({ bavail: 10000, bsize: 4096 }),
    exists: p => present.has(p),
    now: () => 1234,
  });
  assert.equal(store.diskFreeMib(), Math.floor(10000 * 4096 / 1048576));
  assert.equal(diskFreeMibOf('/models', () => ({ bavail: 10000, bsize: 4096 })), store.diskFreeMib());
  assert.equal(store.snapshot('qwen-image-edit-2511', 'int4').state, 'downloaded');
  assert.equal(store.snapshot('qwen3-tts-1.7b', 'int4').state, 'not-downloaded');
  assert.equal(store.set('qwen3-tts-1.7b', 'int4', { state: 'downloading', progress: 25 }).ok, true);
  assert.equal(store.snapshot('qwen3-tts-1.7b', 'int4').progress, 25);
  assert.equal(store.snapshot('qwen3-tts-1.7b', 'int4').updatedAt, 1234);
  assert.equal(store.set('qwen3-tts-1.7b', 'int4', { state: 'downloaded', progress: 100 }).entry.state, 'downloaded');
  assert.equal(store.set('qwen3-tts-1.7b', 'int4', { state: 'error', note: 'SHA mismatch' }).entry.note, 'SHA mismatch');
  assert.equal(store.set('qwen3-tts-1.7b', 'int4', { state: 'bogus' }).ok, false);
  assert.deepEqual(store.states, ['not-downloaded', 'downloading', 'downloaded', 'error']);
  assert.equal(store.entries().length, 1);
});

test('integration catalog exposes verified entries, fit, download state and swap telemetry', async () => {
  const svc = createMediaIntegration({
    enabled: true,
    modelsDir: '/models',
    diskFreeMib: 40000,
    swapBytes: 0,
    statfs: () => ({ bavail: 10000, bsize: 4096 }),
    exists: () => false,
    runner: { async run() { return { output: '/tmp/out.wav' }; } },
  });
  const c = svc.catalog();
  assert.equal(c.verifiedSources.length, 6);
  assert.equal(c.swapBytes, 0);
  assert.equal(c.downloadEnabled, false);
  assert.equal(c.rxCapMib, 15872);
  assert.equal(c.rtxCapMib, 12288);
  assert.equal(c.ramMib, 32768);
  assert.ok(c.backends.every(b => b.binary.ok === false && b.binary.reason.includes(b.envVar)));
  const editEntry = c.models.find(m => m.id === 'qwen-image-edit-2511');
  assert.equal(editEntry.hfId, 'Qwen/Qwen-Image-Edit-2511');
  assert.equal(editEntry.license, 'apache-2.0');
  assert.equal(editEntry.download.state, 'not-downloaded');
  assert.equal(editEntry.fit.ok, true);
  assert.equal(svc.checkFit({ modelId: 'qwen-image-edit-2511' }).ok, true);
  assert.equal(svc.checkFit({ modelId: 'qwen-image-edit-2511', diskFreeMib: 10 }).ok, false);
  assert.equal(svc.setDownloadState('qwen-image-edit-2511', 'int4', { state: 'downloading', progress: 40 }).ok, true);
  assert.equal(svc.downloadState('qwen-image-edit-2511', 'int4').progress, 40);
  const ok = await svc.start({ modality: 'image', task: 'image-edit', modelId: 'qwen-image-edit-2511', quant: 'int4', imagePath: '/tmp/in.png' });
  assert.equal(ok.ok, true);
  assert.equal(ok.job.backend, 'sdcpp');

  for (const usage of [8192, null]) {
    const service = createMediaIntegration({
      enabled: true, swapBytes: () => usage, diskFreeMib: 40000,
      runner: { async run() { return {}; } },
    });
    const result = await service.start({ modality: 'tts', modelId: 'qwen3-tts-1.7b', quant: 'int4', text: 'こんにちは' });
    assert.equal(result.ok, true, result.reason);
    const catalog = service.catalog();
    assert.equal(catalog.swapBytes, usage);
    assert.equal(catalog.models.find(m => m.id === 'qwen3-tts-1.7b').fit.swapBytes, usage);
    assert.equal(service.checkFit({ modelId: 'qwen3-tts-1.7b' }).swapBytes, usage);
  }
});
