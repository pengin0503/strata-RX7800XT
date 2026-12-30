/**
 * app/host/server/media-integration.mjs
 *
 * Default-OFF integration layer for existing media backends (no in-Strata
 * DiT/VAE/vocoder implementation, per pen decision 2026-12-30 15:01 JST).
 *
 * Backends: stable-diffusion.cpp (image + video), qwentts.cpp / llama.cpp
 * (Qwen3-TTS), ComfyUI (alternative). This module never spawns a process or
 * binds a socket by itself: an injected `runner` performs execution, so all
 * scheduling, model/quant selection, argument construction, progress parsing
 * and VRAM exclusion logic can be verified offline with a fake backend.
 *
 * Verification tags (no network in this environment; only api.github.com for
 * pushing):
 *   [REPO-DOC]         - stated in docs/MEDIA_MODEL_SPEC_*.md in this fork.
 *   [PRIMARY-UNVERIFIED] - from knowledge of public model cards / repos; not
 *                          re-checked against a primary source here.
 *   [ESTIMATE]         - analytic byte/VRAM estimate, not a hardware measurement.
 * GPU NOT RUN; no performance claims.
 */

import {
  VERIFIED_AT, VERIFICATION_TAG, VERIFIED_SOURCES, ADDITIONAL_MODELS,
  applyVerifiedCatalog, defaultQuantFor, checkModelFit, createDownloadStateStore,
  diskFreeMibOf, RX_CAP_MIB as CATALOG_RX_CAP, RTX_CAP_MIB as CATALOG_RTX_CAP,
  RAM_CAP_MIB as CATALOG_RAM_CAP,
} from './media-catalog.mjs';

export const RX_CAP_MIB = 15872;   // headless cap (15360 display)
export const RTX_CAP_MIB = 12288;  // RTX 3060 12 GiB
export const RAM_CAP_MIB = 32768;  // 32 GiB DDR5, 0 B swap

export const BACKENDS = Object.freeze({
  sdcpp: Object.freeze({
    id: 'sdcpp',
    title: 'stable-diffusion.cpp (sd-cli)',
    envVar: 'STRATA_SDCPP_BIN',
    modality: ['image', 'video'],
    weights: 'GGUF',
    vendors: 'Vulkan / CUDA (ROCm path unverified)',
    multiGpuSplit: false, // heterogeneous 2-GPU split not available in upstream sd.cpp [PRIMARY-UNVERIFIED]
    gui: 'CLI process per job; integrate behind Strata host',
    verification: 'PRIMARY-UNVERIFIED',
  }),
  qwentts: Object.freeze({
    id: 'qwentts',
    title: 'qwentts.cpp / llama.cpp Qwen3-TTS (GGML)',
    envVar: 'STRATA_QWENTTS_BIN',
    modality: ['tts'],
    weights: 'GGUF',
    vendors: 'Vulkan / ROCm / CUDA (Japanese support unverified)',
    multiGpuSplit: false,
    gui: 'CLI process per job; sidecar on RTX 3060',
    verification: 'PRIMARY-UNVERIFIED',
  }),
  comfyui: Object.freeze({
    id: 'comfyui',
    title: 'ComfyUI (ROCm Python node stack)',
    modality: ['image', 'video', 'tts'],
    weights: 'safetensors / GGUF via custom nodes',
    vendors: 'ROCm / CUDA (Python stack + node GUI)',
    multiGpuSplit: false,
    gui: 'External node UI; heavier maintenance, not recommended as primary',
    verification: 'PRIMARY-UNVERIFIED',
  }),
});

// Each entry: caps (task ids), quants (analytic MiB estimates), requirements
// (primary-source verification status of Japanese / voice cloning / editing).
// Verified HF API facts (2026-12-30) are applied in MODELS below.
const RAW_MODELS = [
  {
    id: 'qwen-image-2512', modality: 'image', backend: 'sdcpp', primary: true,
    title: 'Qwen-Image-2512 (20B MMDiT + Qwen2.5-VL-7B)',
    license: 'Apache-2.0 [PRIMARY-UNVERIFIED]',
    caps: ['image-t2i', 'image-i2i', 'image-inpaint', 'image-edit'],
    requirements: { editing: 'unverified', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 40000, fp8: 20000, int4: 12500 },
    teMib: { fp16: 15000, fp8: 7500, int4: 4500 },
    vaeMib: 700,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Preferred quality + editing family; confirm editing/GGUF pack and VRAM from model card before download.',
  },
  {
    id: 'z-image-turbo', modality: 'image', backend: 'sdcpp', primary: false,
    title: 'Z-Image-Turbo (6B S3-DiT, distilled)',
    license: 'Apache-2.0 [PRIMARY-UNVERIFIED]',
    caps: ['image-t2i', 'image-i2i'],
    requirements: { editing: 'unverified', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 12000, fp8: 6000, int4: 3800 },
    teMib: { fp16: 12000, fp8: 6000, int4: 3500 },
    vaeMib: 500,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Runner-up: smallest resident DiT; instruction-edit support unverified.',
  },
  {
    id: 'flux2-klein', modality: 'image', backend: 'sdcpp', primary: false,
    title: 'FLUX.2 Klein 4B / 9B',
    license: 'Apache-2.0 [PRIMARY-UNVERIFIED]',
    caps: ['image-t2i', 'image-i2i'],
    requirements: { editing: 'unverified', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 8000, fp8: 4000, int4: 2500 },
    teMib: { fp16: 18000, fp8: 9000, int4: 5500 },
    vaeMib: 600,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Compact alternative; large TE drives Phase-1 VRAM.',
  },
  {
    id: 'qwen-image-2.1-turbo', modality: 'image', backend: 'sdcpp', primary: false,
    title: 'Qwen-Image-2.1-Turbo (7.115B Causal-MMDiT)',
    license: 'Qwen Research (weights) / Apache-2.0 (code) [REPO-DOC]',
    caps: ['image-t2i', 'image-i2i', 'image-edit'],
    requirements: { editing: 'verified', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 14230, fp8: null, int4: 4200 },
    teMib: { fp16: 17534, fp8: null, int4: 5030 },
    vaeMib: 697,
    verification: 'REPO-DOC',
    note: 'Already wired via terminal/serve/images.py; Q8_0 7640 MiB and Q4_K_M 4200 MiB [REPO-DOC].',
  },
  {
    id: 'qwen3-tts-1.7b', modality: 'tts', backend: 'qwentts', primary: true,
    title: 'Qwen3-TTS 1.7B (voice design / clone)',
    license: 'Apache-2.0 [PRIMARY-UNVERIFIED]',
    caps: ['tts', 'tts-ja', 'tts-voice-clone'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'unverified' },
    quants: { fp16: 3480, fp8: 1740, int4: 1050 },
    teMib: { fp16: 0, fp8: 0, int4: 0 },
    vaeMib: 0,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Primary TTS candidate only if Japanese + voice cloning are confirmed from the official card.',
  },
  {
    id: 'chatterbox-multilingual', modality: 'tts', backend: 'qwentts', primary: false,
    title: 'Chatterbox Multilingual (voice clone)',
    license: 'MIT [PRIMARY-UNVERIFIED]',
    caps: ['tts', 'tts-ja', 'tts-voice-clone'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'unverified' },
    quants: { fp16: null, fp8: null, int4: null },
    teMib: { fp16: 0, fp8: 0, int4: 0 },
    vaeMib: 0,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Runner-up if Qwen3-TTS Japanese/clone check fails; exact size and backend support unverified.',
  },
  {
    id: 'pocket-tts', modality: 'tts', backend: 'qwentts', primary: false,
    title: 'Pocket TTS (streaming)',
    license: 'UNVERIFIED',
    caps: ['tts'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'unverified' },
    quants: { fp16: null, fp8: null, int4: null },
    teMib: { fp16: 0, fp8: 0, int4: 0 },
    vaeMib: 0,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Conditional: dropped as primary until Japanese, voice cloning and license are verified.',
  },
  {
    id: 'kokoro-82m', modality: 'tts', backend: 'qwentts', primary: false,
    title: 'Kokoro-82M (fixed style voices)',
    license: 'Apache-2.0 [PRIMARY-UNVERIFIED]',
    caps: ['tts'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'no' },
    quants: { fp16: 164, fp8: 82, int4: 50 },
    teMib: { fp16: 0, fp8: 0, int4: 0 },
    vaeMib: 0,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Dropped as primary: fixed voices, no voice cloning; Japanese unverified.',
  },
  {
    id: 'wan22-a14b', modality: 'video', backend: 'sdcpp', primary: true,
    title: 'Wan 2.2 T2V/I2V-A14B (2-expert timestep MoE)',
    license: 'Apache 2.0 [REPO-DOC]',
    caps: ['video-t2v', 'video-i2v'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 28000, fp8: 14000, int4: 9650 },
    teMib: { fp16: 11400, fp8: 6500, int4: 3660 },
    vaeMib: 254,
    verification: 'REPO-DOC',
    note: '14B active per expert, Q4_K_M 9.65 GB/expert, one monotonic expert switch [REPO-DOC].',
  },
  {
    id: 'wan22-ti2v-5b', modality: 'video', backend: 'sdcpp', primary: false,
    title: 'Wan 2.2 TI2V-5B (dense)',
    license: 'Apache 2.0 [REPO-DOC]',
    caps: ['video-t2v', 'video-i2v'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 10000, fp8: 5000, int4: 3430 },
    teMib: { fp16: 11400, fp8: 6500, int4: 3660 },
    vaeMib: 1410,
    verification: 'REPO-DOC',
    note: 'Fast resident runner-up: Q8_0 5.40 GB / Q4_K_M 3.43 GB, 1280x704 [REPO-DOC].',
  },
  {
    id: 'ltx25-distilled', modality: 'video', backend: 'sdcpp', primary: false,
    title: 'LTX-2.5 Distilled (22B synchronized A/V)',
    license: 'LTX-2.x Community (<$10M revenue; derivative terms) [REPO-DOC]',
    caps: ['video-t2v', 'video-audio'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 42020, fp8: null, int4: 12000 },
    teMib: { fp16: 26260, fp8: null, int4: 8388 },
    vaeMib: 1810,
    verification: 'REPO-DOC',
    note: 'UD-Q3_K_XL 12.00 GB / Q4_K_M 13.58 GB; 48 kHz BWE vocoder [REPO-DOC].',
  },
  {
    id: 'hunyuanvideo-1.5', modality: 'video', backend: 'sdcpp', primary: false,
    title: 'HunyuanVideo 1.5 (~8.3B DiT)',
    license: 'UNVERIFIED',
    caps: ['video-t2v'],
    requirements: { editing: 'n/a', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 16600, fp8: 8300, int4: 5000 },
    teMib: { fp16: 15000, fp8: 7500, int4: 4500 },
    vaeMib: 500,
    verification: 'PRIMARY-UNVERIFIED',
    note: 'Alternative single-DiT video model; license, exact topology and sd.cpp support unverified.',
  },
];

export const MODELS = Object.freeze([
  ...applyVerifiedCatalog(RAW_MODELS),
  ...ADDITIONAL_MODELS,
]);

export { VERIFIED_AT, VERIFICATION_TAG, VERIFIED_SOURCES, checkModelFit, createDownloadStateStore, defaultQuantFor };

export const MODALITY_TASK = Object.freeze({
  image: 'image-t2i',
  tts: 'tts',
  video: 'video-t2v',
});

export function modelById(id) {
  return MODELS.find(m => m.id === id) ?? null;
}

/**
 * Analytic VRAM placement and LLM exclusion/eviction decision.
 * Does not touch the GPU; returns the policy control point consumed by the host
 * before starting a media backend process.
 */
export function planVramPlacement({
  peakMib,
  llmVramMib = 0,
  rxCapMib = RX_CAP_MIB,
  rtxCapMib = RTX_CAP_MIB,
  ramMib = RAM_CAP_MIB,
  policy = 'auto',
  backend = 'sdcpp',
} = {}) {
  const peak = Number(peakMib);
  const llm = Number(llmVramMib);
  if (!Number.isFinite(peak) || peak <= 0 || !Number.isFinite(llm) || llm < 0)
    return { ok: false, reason: 'invalid VRAM estimate' };
  if (!['auto', 'keep', 'shrink', 'unload'].includes(policy))
    return { ok: false, reason: 'unknown gpu_policy' };

  const fitsRxAlone = peak <= rxCapMib;
  const fitsRtxAlone = peak <= rtxCapMib;
  const fitsWithLlm = peak + llm <= rxCapMib;
  const fitsShrunk = peak + llm * 0.5 <= rxCapMib;
  const hostRamAdequate = ramMib >= peak * 0.5; // streaming / pinned GTT upper bound
  let effective = policy;
  if (policy === 'auto') {
    effective = fitsWithLlm ? 'keep' : fitsShrunk ? 'shrink' : 'unload';
  }
  const allowed = (effective === 'keep' && fitsWithLlm) ||
                  (effective === 'shrink' && fitsShrunk) ||
                  (effective === 'unload' && fitsRxAlone);
  return {
    ok: allowed && hostRamAdequate,
    effectivePolicy: effective,
    fitsRxAlone,
    fitsRtxAlone,
    fitsWithLlm,
    evictLlm: effective === 'unload',
    shrinkLlm: effective === 'shrink',
    peakMib: peak,
    rxCapMib,
    rtxCapMib,
    ramMib,
    swapGuard: hostRamAdequate,
    multiGpuSplit: !!BACKENDS[backend]?.multiGpuSplit,
    reason: !fitsRxAlone
      ? 'media phase exceeds RX 7800 XT VRAM cap; reduce quant or stream blocks'
      : !hostRamAdequate
        ? 'host RAM below streaming/pinned-GTT requirement; 0 B swap invariant at risk'
        : allowed ? 'phase fits target cap under selected gpu_policy' : 'selected gpu_policy cannot fit alongside LLM',
  };
}

/** Estimate peak VRAM of one media phase (weights + TE if same phase + scratch). */
export function estimatePhaseMib(model, quant, scratchMib = 2048) {
  const w = model.quants[quant];
  if (!Number.isFinite(w)) return null;
  const te = model.teMib[quant] ?? 0;
  return w + model.vaeMib + scratchMib;
}

/**
 * Select a model/quant for a task with explicit verification gating.
 * `allowUnverified` must be true to plan with primary-source-unverified claims
 * (Japanese, voice cloning, editing); the returned `warnings` always list them.
 */
export function selectMediaModel({
  modality,
  task = MODALITY_TASK[modality],
  modelId,
  quant = 'int4',
  allowUnverified = false,
  scratchMib = 2048,
  llmVramMib = 0,
  policy = 'auto',
} = {}) {
  const model = modelById(modelId);
  if (!model) return { ok: false, reason: 'unknown model id' };
  if (model.modality !== modality) return { ok: false, reason: 'model modality mismatch' };
  const wantedTask = task || MODALITY_TASK[modality];
  if (!model.caps.includes(wantedTask)) return { ok: false, reason: `model does not support ${wantedTask}` };
  const weightMib = model.quants[quant];
  if (!Number.isFinite(weightMib)) return { ok: false, reason: `quant "${quant}" unavailable for ${modelId}` };
  const peakMib = estimatePhaseMib(model, quant, scratchMib);
  const placement = planVramPlacement({ peakMib, llmVramMib, policy, backend: model.backend });
  const warnings = [];
  if (model.verification !== 'REPO-DOC' && model.verification !== VERIFICATION_TAG)
    warnings.push(`${modelId}: architecture/size/license not confirmed from primary source`);
  for (const key of ['editing', 'japanese', 'voiceClone']) {
    const status = model.requirements[key];
    if (status === 'unverified' && (key !== 'japanese' || modality === 'tts') && (key !== 'editing' || modality === 'image'))
      warnings.push(`${key}: unverified from primary source`);
  }
  if (model.requirements.voiceClone === 'no' && (wantedTask === 'tts-voice-clone' || wantedTask === 'tts-ja'))
    return { ok: false, reason: 'model has no voice cloning support' };
  const unverifiedRequired = (modality === 'tts' &&
    (model.requirements.japanese !== 'verified' || model.requirements.voiceClone !== 'verified')) ||
    (modality === 'image' && wantedTask !== 'image-t2i' && model.requirements.editing !== 'verified');
  if (unverifiedRequired && !allowUnverified)
    return { ok: false, reason: 'required capability not verified from primary source; pass allowUnverified to plan anyway', warnings, model: model.id, placement };
  return { ok: placement.ok, model: model.id, backend: model.backend, quant,
    weightMib, peakMib, placement, warnings, reason: placement.reason };
}

/** Parse progress from sd.cpp / qwentts / generic CLI output lines. */
export function parseProgressLine(line) {
  if (typeof line !== 'string') return null;
  const stepOf = /(?:\|\s*(\d+)\/(\d+)\s*-|step\s+(\d+)\s*(?:\/|of)\s*(\d+))/i.exec(line);
  if (stepOf) {
    const step = Number(stepOf[1] ?? stepOf[3]);
    const total = Number(stepOf[2] ?? stepOf[4]);
    if (total > 0 && step >= 0 && step <= total)
      return { step, total, pct: Math.round((step / total) * 1000) / 10 };
  }
  const pct = /progress\s*[:=]?\s*(\d+(?:\.\d+)?)\s*%/.exec(line);
  if (pct) {
    const v = Number(pct[1]);
    if (Number.isFinite(v) && v >= 0 && v <= 100) return { pct: v };
  }
  return null;
}

/** Build CLI arguments for a selected backend (no process execution). */
export function buildBackendArgs({ backend, model, quant, request = {}, placement }) {
  if (backend === 'sdcpp') {
    const args = ['-m', request.modelPath || `${model.id}-${quant}.gguf`];
    if (request.vaePath) args.push('--vae', request.vaePath);
    if (request.llmPath) args.push('--llm', request.llmPath);
    if (request.task === 'image-i2i' || request.task === 'image-inpaint' || request.task === 'image-edit')
      args.push('--image', request.imagePath || '');
    if (request.task === 'image-inpaint') args.push('--mask', request.maskPath || '');
    if (request.prompt) args.push('-p', request.prompt);
    if (request.negativePrompt) args.push('-n', request.negativePrompt);
    if (request.width) args.push('-W', String(request.width));
    if (request.height) args.push('-H', String(request.height));
    if (request.steps) args.push('--steps', String(request.steps));
    if (request.sigmas) args.push('--sigmas', request.sigmas);
    if (Number.isFinite(request.seed)) args.push('-s', String(request.seed));
    if (request.tiling || placement?.peakMib > 12000) args.push('--vae-tiling');
    if (request.frames) args.push('--frames', String(request.frames));
    return args;
  }
  if (backend === 'qwentts') {
    const args = ['-m', request.modelPath || `${model.id}-${quant}.gguf`];
    if (request.text) args.push('-p', request.text);
    if (request.voicePath) args.push('--voice', request.voicePath);
    if (request.refAudio) args.push('--ref-audio', request.refAudio);
    if (request.outPath) args.push('-o', request.outPath);
    if (Number.isFinite(request.seed)) args.push('-s', String(request.seed));
    return args;
  }
  return [];
}

/**
 * Create the media job manager. Default-OFF (`enabled: false`) and runner-free:
 * `start` refuses to execute until both are supplied, so the GUI and API can be
 * wired without changing behavior or spawning any binary in this environment.
 */
export function createMediaIntegration({
  enabled = false,
  runner = null,
  runnerMode = runner ? 'injected' : 'off',
  emit = () => {},
  rxCapMib = RX_CAP_MIB,
  rtxCapMib = RTX_CAP_MIB,
  ramMib = RAM_CAP_MIB,
  llmVramMib = 0,
  llmRtxVramMib = 0,
  modelsDir = '',
  diskFreeMib = null,
  swapBytes = 0,
  statfs,
  exists,
  now,
} = {}) {
  const jobs = [];
  const cancels = new Map();
  let seq = 0;
  let activeId = null;
  const downloads = createDownloadStateStore({ modelsDir, statfs, exists, now });
  const liveSwapBytes = () => (typeof swapBytes === 'function' ? swapBytes() : swapBytes);
  const freeDiskMib = () => Number.isFinite(diskFreeMib) ? diskFreeMib : downloads.diskFreeMib();

  const backendBinaries = () => {
    const discovered = runner?.snapshot?.().binaries ?? null;
    return Object.fromEntries(Object.values(BACKENDS).map(b => [b.id,
      discovered?.[b.id] ?? {
        ok: false, backend: b.id,
        reason: `Backend executable not configured; set ${b.envVar} after building ${b.title}.`,
      },
    ]));
  };

  const checkFit = ({
    modelId, quant, diskFreeMib: overrideDisk = null,
    llmVramMib: overrideLlm = llmVramMib,
    llmRtxVramMib: overrideLlmRtx = llmRtxVramMib,
    swapBytes: overrideSwap = swapBytes,
    policy = 'auto',
  } = {}) => {
    const model = modelById(modelId);
    const q = quant ?? defaultQuantFor(model);
    return checkModelFit({
      model, quant: q,
      diskFreeMib: overrideDisk ?? freeDiskMib(),
      llmVramMib: overrideLlm, llmRtxVramMib: overrideLlmRtx,
      swapBytes: overrideSwap, rxCapMib, rtxCapMib, ramMib, policy,
    });
  };

  const snapshot = () => ({
    enabled,
    activeId,
    runnerAvailable: !!runner,
    runnerMode,
    jobs: jobs.slice(-32),
  });
  const catalog = () => {
    const binaries = backendBinaries();
    const free = freeDiskMib();
    return {
      enabled,
      runnerAvailable: !!runner,
      runnerMode,
      backends: Object.values(BACKENDS).map(b => ({ ...b, binary: binaries[b.id] })),
      models: MODELS.map(m => {
        const quant = defaultQuantFor(m);
        return {
          ...m,
          defaultQuant: quant,
          download: downloads.snapshot(m.id, quant),
          fit: checkModelFit({
            model: m, quant, diskFreeMib: free,
            llmVramMib, llmRtxVramMib, swapBytes,
            rxCapMib, rtxCapMib, ramMib,
          }),
        };
      }),
      caps: rxCapMib,
      rxCapMib, rtxCapMib, ramMib,
      diskFreeMib: free,
      swapBytes: liveSwapBytes(),
      swapGuard: (() => { const s = liveSwapBytes(); return s !== null && s !== undefined && Number.isFinite(Number(s)) && Number(s) === 0; })(),
      zeroSwapGuard: true,
      downloadEnabled: false,
      verifiedAt: VERIFIED_AT,
      verifiedSources: VERIFIED_SOURCES,
      downloadStates: downloads.states,
      binaries,
      verificationNote: `${VERIFICATION_TAG}: HF repo id, task and license verified for listed models; all MiB figures are [ESTIMATE]. Remaining PRIMARY-UNVERIFIED items require model-card / official README / license confirmation before download; no GPU measurements.`,
    };
  };

  function cancel(id) {
    const job = jobs.find(j => j.id === id);
    if (!job || ['done', 'error', 'cancelled'].includes(job.state)) return { ok: false, reason: 'job not active' };
    const token = cancels.get(id);
    if (token) token.cancelled = true;
    try { runner?.cancel?.(id, token); } catch { /* runner cancel failure does not block state */ }
    job.state = 'cancelled';
    job.finishedAt = Date.now();
    if (activeId === id) activeId = null;
    emit(snapshot());
    return { ok: true, job };
  }

  async function start(request = {}) {
    if (!enabled) return { ok: false, reason: 'media integration is disabled' };
    if (!runner) return { ok: false, reason: 'no media backend runner configured (binary not bundled)' };
    if (activeId) return { ok: false, reason: `job ${activeId} is already running`, activeId };
    const currentSwap = liveSwapBytes();
    const swap = currentSwap === null || currentSwap === undefined ? NaN : Number(currentSwap);
    if (!Number.isFinite(swap) || swap !== 0)
      return { ok: false, reason: `OS swap is active or unknown (${currentSwap} bytes); 0 B swap invariant violated` };
    const modality = request.modality;
    if (!['image', 'tts', 'video'].includes(modality))
      return { ok: false, reason: 'modality must be image, tts or video' };
    const task = request.task || MODALITY_TASK[modality];
    const selection = selectMediaModel({
      modality, task, modelId: request.modelId, quant: request.quant || 'int4',
      allowUnverified: !!request.allowUnverified, llmVramMib, policy: request.gpuPolicy || 'auto',
    });
    if (!selection.ok) return selection;
    const fit = checkFit({ modelId: selection.model, quant: selection.quant });
    if (freeDiskMib() !== null && !fit.diskOk) return { ok: false, reason: fit.reason, fit };
    const args = buildBackendArgs({
      backend: selection.backend,
      model: modelById(selection.model),
      quant: selection.quant,
      request,
      placement: selection.placement,
    });
    const id = `media-${++seq}`;
    const token = { cancelled: false, id };
    cancels.set(id, token);
    const job = {
      id, modality, task, model: selection.model, backend: selection.backend,
      quant: selection.quant, gpuPolicy: selection.placement.effectivePolicy,
      warnings: selection.warnings, state: 'running', progress: 0,
      error: '', result: null, args, startedAt: Date.now(), finishedAt: null,
    };
    jobs.push(job);
    activeId = id;
    emit(snapshot());
    try {
      const result = await runner.run({
        id, backend: selection.backend, model: selection.model,
        quant: selection.quant, args, request, token,
        onProgress: line => {
          if (token.cancelled) return;
          const p = typeof line === 'string' ? parseProgressLine(line) : line;
          if (p && Number.isFinite(p.pct)) job.progress = Math.min(100, Math.max(0, p.pct));
          emit(snapshot());
        },
      });
      if (token.cancelled) return { ok: false, job, reason: 'cancelled' };
      job.state = 'done';
      job.progress = 100;
      job.result = result ?? null;
      job.finishedAt = Date.now();
    } catch (err) {
      job.state = token.cancelled ? 'cancelled' : 'error';
      job.error = token.cancelled ? '' : (err instanceof Error ? err.message : String(err));
      job.finishedAt = Date.now();
    } finally {
      cancels.delete(id);
      if (activeId === id) activeId = null;
      emit(snapshot());
    }
    return { ok: job.state === 'done', job };
  }

  return {
    enabled, catalog, snapshot, start, cancel,
    checkFit,
    downloadState: (modelId, quant) => downloads.snapshot(modelId, quant),
    setDownloadState: (modelId, quant, patch) => downloads.set(modelId, quant, patch),
    downloadEntries: () => downloads.entries(),
  };
}
