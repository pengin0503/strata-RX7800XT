/**
 * app/host/server/media-catalog.mjs
 *
 * Verified model/backend catalog, download-state ledger and disk/VRAM/zero-swap
 * fit checks for the Strata media GUI. Pure offline logic: no network download,
 * no process spawn, no GPU call.
 *
 * Verification source (supplied by Muse via Hugging Face API, 2026-12-30):
 *   VERIFIED-HF-API-2026-12-30 — repo id, task and apache-2.0 license confirmed
 *   from primary HF metadata. Byte sizes / VRAM figures remain [ESTIMATE] and
 *   are NOT presented as measurements. All other models keep their prior
 *   [REPO-DOC] / [PRIMARY-UNVERIFIED] / [UNVERIFIED] tags.
 *
 * Target hardware: RX 7800 XT 15,872 MiB headless / 15,360 MiB display,
 * RTX 3060 12,288 MiB, 32 GiB RAM, 0 B swap. GPU NOT RUN; no perf claims.
 */

import { statfsSync as defaultStatfs, existsSync as defaultExists } from 'node:fs';
import path from 'node:path';

export const VERIFIED_AT = '2026-12-30';
export const VERIFICATION_TAG = 'VERIFIED-HF-API-2026-12-30';
export const RX_CAP_MIB = 15872;
export const RTX_CAP_MIB = 12288;
export const RAM_CAP_MIB = 32768;

/** Primary-source facts verified via HF API by Muse (2026-12-30). */
export const VERIFIED_SOURCES = Object.freeze([
  Object.freeze({
    hfId: 'Qwen/Qwen-Image-2512', modelId: 'qwen-image-2512',
    task: 'text-to-image', license: 'apache-2.0',
    note: 'HF API primary-source metadata; editing is a separate model (Qwen/Qwen-Image-Edit-2511).',
  }),
  Object.freeze({
    hfId: 'Qwen/Qwen-Image-Edit-2511', modelId: 'qwen-image-edit-2511',
    task: 'image-to-image (edit)', license: 'apache-2.0',
    note: 'HF API primary-source metadata; satisfies the editing requirement.',
  }),
  Object.freeze({
    hfId: 'Tongyi-MAI/Z-Image-Turbo', modelId: 'z-image-turbo',
    task: 'text-to-image', license: 'apache-2.0',
    note: 'HF API primary-source metadata; editing support not claimed here.',
  }),
  Object.freeze({
    hfId: 'Qwen/Qwen3-TTS-12Hz-1.7B-Base', modelId: 'qwen3-tts-1.7b',
    task: 'voice-clone, languages incl ja', license: 'apache-2.0',
    note: 'HF API primary-source metadata; CustomVoice and VoiceDesign variants also apache-2.0.',
  }),
  Object.freeze({
    hfId: 'Qwen/Qwen3-TTS-12Hz-0.6B-Base', modelId: 'qwen3-tts-0.6b',
    task: 'voice-clone, languages incl ja', license: 'apache-2.0',
    note: 'HF API primary-source metadata; CustomVoice and VoiceDesign variants also apache-2.0.',
  }),
  Object.freeze({
    hfId: 'Wan-AI/Wan2.2-T2V-A14B', modelId: 'wan22-a14b',
    task: 'text-to-video', license: 'apache-2.0',
    note: 'HF API primary-source metadata; repo-doc size/topology from MEDIA_MODEL_SPEC_WAN_2_2.md.',
  }),
]);

const VERIFIED_BY_MODEL = Object.freeze(Object.fromEntries(
  VERIFIED_SOURCES.map(v => [v.modelId, v]),
));

/** New catalog entries for verified HF repos missing from the wave30 catalog. */
export const ADDITIONAL_MODELS = Object.freeze([
  {
    id: 'qwen-image-edit-2511', modality: 'image', backend: 'sdcpp', primary: true,
    title: 'Qwen-Image-Edit-2511 (image-to-image / edit)',
    hfId: 'Qwen/Qwen-Image-Edit-2511',
    license: 'apache-2.0',
    caps: ['image-i2i', 'image-edit'],
    requirements: { editing: 'verified', japanese: 'unverified', voiceClone: 'n/a' },
    quants: { fp16: 40000, fp8: 20000, int4: 12500 }, // [ESTIMATE]
    teMib: { fp16: 15000, fp8: 7500, int4: 4500 },     // [ESTIMATE]
    vaeMib: 700,                                        // [ESTIMATE]
    verification: VERIFICATION_TAG,
    note: 'Verified from HF API (2026-12-30): image-to-image (edit), apache-2.0. Weight/TE/VAE MiB are [ESTIMATE], not hardware measurements.',
  },
  {
    id: 'qwen3-tts-0.6b', modality: 'tts', backend: 'qwentts', primary: false,
    title: 'Qwen3-TTS-12Hz-0.6B-Base (Japanese + voice clone)',
    hfId: 'Qwen/Qwen3-TTS-12Hz-0.6B-Base',
    license: 'apache-2.0',
    caps: ['tts', 'tts-ja', 'tts-voice-clone'],
    requirements: { editing: 'n/a', japanese: 'verified', voiceClone: 'verified' },
    quants: { fp16: 1200, fp8: 600, int4: 360 }, // [ESTIMATE]
    teMib: { fp16: 0, fp8: 0, int4: 0 },
    vaeMib: 0,
    verification: VERIFICATION_TAG,
    note: 'Verified from HF API (2026-12-30): voice-clone, languages incl ja, apache-2.0 (CustomVoice / VoiceDesign also apache-2.0). Sizes [ESTIMATE].',
  },
]);

/**
 * Apply the verified primary-source facts to the existing catalog without
 * changing unverified tags on any other model. Sizes stay [ESTIMATE].
 */
export function applyVerifiedCatalog(models) {
  return models.map(raw => {
    const v = VERIFIED_BY_MODEL[raw.id];
    if (!v) return raw;
    const next = { ...raw, hfId: v.hfId, license: v.license, verification: VERIFICATION_TAG };
    if (raw.id === 'qwen-image-2512') {
      // Text-to-image verified; editing is provided by Qwen-Image-Edit-2511.
      next.caps = ['image-t2i'];
      next.note = 'Verified from HF API (2026-12-30): text-to-image, apache-2.0. For editing use Qwen/Qwen-Image-Edit-2511; MiB values are [ESTIMATE].';
    } else if (raw.id === 'z-image-turbo') {
      next.caps = ['image-t2i'];
      next.note = 'Verified from HF API (2026-12-30): text-to-image, apache-2.0. Editing not claimed; MiB values are [ESTIMATE].';
    } else if (raw.id === 'qwen3-tts-1.7b') {
      next.title = 'Qwen3-TTS-12Hz-1.7B-Base (Japanese + voice clone)';
      next.requirements = { ...raw.requirements, japanese: 'verified', voiceClone: 'verified' };
      next.caps = ['tts', 'tts-ja', 'tts-voice-clone'];
      next.note = 'Verified from HF API (2026-12-30): voice-clone, languages incl ja, apache-2.0 (CustomVoice / VoiceDesign also apache-2.0). Sizes [ESTIMATE].';
    } else if (raw.id === 'wan22-a14b') {
      next.caps = ['video-t2v'];
      next.note = 'Verified from HF API (2026-12-30): text-to-video, apache-2.0; single-expert Q4_K_M 9.65 GB/expert [REPO-DOC]. No video performance measurement.';
    }
    return next;
  });
}

export function defaultQuantFor(model) {
  if (!model) return 'int4';
  for (const q of ['int4', 'fp8', 'fp16']) {
    if (Number.isFinite(model.quants?.[q])) return q;
  }
  return Object.keys(model.quants ?? {}).find(q => Number.isFinite(model.quants[q])) ?? 'int4';
}

export function diskFreeMibOf(dir, statfs = defaultStatfs) {
  try {
    const s = statfs(dir);
    const bytes = Number(s.bavail) * Number(s.bsize);
    return Number.isFinite(bytes) && bytes >= 0 ? Math.floor(bytes / 1048576) : null;
  } catch { return null; }
}

/**
 * Disk + VRAM + RAM + zero-swap fit check for one model/quant.
 * `swapBytes > 0` always fails: AGENTS.md hard invariant is OS swap = 0 B.
 */
export function checkModelFit({
  model,
  quant = defaultQuantFor(model),
  diskFreeMib = null,
  llmVramMib = 0,
  llmRtxVramMib = 0,
  swapBytes = 0,
  rxCapMib = RX_CAP_MIB,
  rtxCapMib = RTX_CAP_MIB,
  ramMib = RAM_CAP_MIB,
  scratchMib = 2048,
  policy = 'auto',
} = {}) {
  if (!model) return { ok: false, reason: 'unknown model', zeroSwapGuard: true };
  const weightMib = model.quants?.[quant];
  if (!Number.isFinite(weightMib)) return { ok: false, reason: `quant "${quant}" unavailable`, zeroSwapGuard: true };
  const peakMib = weightMib + (model.vaeMib ?? 0) + scratchMib;
  const requiredDiskMib = Math.ceil(weightMib * 1.15) + 512; // download staging + temp headroom
  const diskKnown = Number.isFinite(diskFreeMib) && diskFreeMib >= 0;
  const diskOk = diskKnown ? diskFreeMib >= requiredDiskMib : false;
  const fitsRx = peakMib <= rxCapMib;
  const fitsRtx = peakMib <= rtxCapMib - llmRtxVramMib;
  const swap = swapBytes === null || swapBytes === undefined ? NaN : Number(swapBytes);
  const swapOk = Number.isFinite(swap) && swap === 0;
  const ramOk = Number.isFinite(ramMib) && ramMib >= peakMib * 0.5;
  const warnings = [];
  if (!diskKnown) warnings.push('disk free space unknown; run a fit check with a models directory');
  else if (!diskOk) warnings.push(`need ${requiredDiskMib} MiB free disk for ${quant} weights plus staging`);
  if (!swapOk) warnings.push(`OS swap active (${swapBytes} bytes); 0 B swap invariant violated`);
  if (!ramOk) warnings.push('host RAM below streaming/pinned-GTT requirement');
  if (model.verification !== VERIFICATION_TAG && model.verification !== 'REPO-DOC')
    warnings.push(`${model.id}: primary-source verification still pending`);
  let reason = 'fits RX 7800 XT / RTX 3060 / 32 GiB RAM with zero swap';
  if (!swapOk) reason = `OS swap is active (${swapBytes} bytes); 0 B swap invariant violated — unload the chat model and free RAM before downloading or starting media`;
  else if (!diskOk) reason = diskKnown
    ? `insufficient disk space: ${requiredDiskMib} MiB required, ${diskFreeMib} MiB free`
    : 'disk free space unknown';
  else if (!fitsRx && !fitsRtx) reason = 'weights exceed both 16 GB RX and 12 GB RTX single-phase caps; choose a smaller quantization';
  else if (!ramOk) reason = 'host RAM below streaming/pinned-GTT requirement; 0 B swap at risk';
  return {
    ok: swapOk && diskOk && ramOk && (fitsRx || fitsRtx),
    model: model.id, quant, weightMib, peakMib,
    requiredDiskMib, diskFreeMib: diskKnown ? diskFreeMib : null, diskOk,
    rxCapMib, rtxCapMib, ramMib, fitsRx, fitsRtx,
    swapBytes: swap, swapGuard: swapOk, zeroSwapGuard: true,
    llmVramMib, llmRtxVramMib, policy, warnings, reason,
  };
}

const DOWNLOAD_STATES = Object.freeze(['not-downloaded', 'downloading', 'downloaded', 'error']);

/**
 * Local download-state ledger. Reflects files already present in `modelsDir`
 * and explicit state transitions (downloading / downloaded / error / reset);
 * it never performs a network download.
 */
export function createDownloadStateStore({
  modelsDir = '',
  statfs = defaultStatfs,
  exists = defaultExists,
  now = Date.now,
} = {}) {
  const states = new Map();
  const key = (modelId, quant) => `${modelId}:${quant}`;
  const expectedPath = (modelId, quant) => modelsDir ? path.join(modelsDir, `${modelId}-${quant}.gguf`) : '';

  function snapshot(modelId, quant = 'int4') {
    const k = key(modelId, quant);
    const rec = states.get(k);
    const present = !!expectedPath(modelId, quant) && exists(expectedPath(modelId, quant));
    if (rec) {
      if (rec.state === 'downloaded' && expectedPath(modelId, quant) && !present) {
        return { ...rec, state: 'not-downloaded', bytes: 0, progress: null };
      }
      return { ...rec };
    }
    return {
      model: modelId, quant,
      state: present ? 'downloaded' : 'not-downloaded',
      path: expectedPath(modelId, quant),
      bytes: 0, progress: null, updatedAt: null, note: '',
    };
  }

  function set(modelId, quant, patch = {}) {
    const safeId = String(modelId ?? '');
    const safeQuant = String(quant ?? '');
    if (!/^[a-z0-9][a-z0-9._-]{0,63}$/i.test(safeId) || !/^[a-z0-9][a-z0-9._-]{0,31}$/i.test(safeQuant))
      return { ok: false, reason: 'invalid modelId or quant' };
    const state = patch.state ?? snapshot(safeId, safeQuant).state;
    if (!DOWNLOAD_STATES.includes(state))
      return { ok: false, reason: `unknown download state "${state}"` };
    const rec = {
      model: safeId, quant: safeQuant, state,
      path: expectedPath(safeId, safeQuant),
      bytes: Number.isFinite(patch.bytes) ? Math.max(0, Number(patch.bytes)) : 0,
      progress: Number.isFinite(patch.progress) ? Math.min(100, Math.max(0, Number(patch.progress))) : null,
      updatedAt: now(),
      note: typeof patch.note === 'string' ? patch.note.slice(0, 300) : '',
    };
    states.set(key(modelId, quant), rec);
    return { ok: true, entry: rec };
  }

  return {
    states: DOWNLOAD_STATES,
    modelsDir,
    diskFreeMib: () => modelsDir ? diskFreeMibOf(modelsDir, statfs) : null,
    snapshot,
    set,
    entries: () => [...states.values()].map(e => ({ ...e })),
  };
}
