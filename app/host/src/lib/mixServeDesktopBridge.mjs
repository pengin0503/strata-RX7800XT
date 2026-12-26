// Phase C Desktop App bridge for RX 7800 XT (gfx1101) on Ubuntu 24.04.5 LTS & Win11.
// Keeps Desktop UI presets, KV auto-selection, 256K prefill chunk cap, slider bounds,
// last-loaded model persistence, thinking speed formatting, and temperature > 0 MTP
// rejection-sampling in exact parity with terminal/serve/mix_serve_adapter.py.

export const DESKTOP_OS_CAPS_MIB = Object.freeze({
  windows_11_wddm: 14848,
  ubuntu_2404_display: 15360,
  ubuntu_2404_headless: 15872,
  linux_rocm_display: 15360,
  linux_rocm_headless: 15872,
});

export const DESKTOP_KV_MIB_PER_1K = Object.freeze({
  fp16: 20.0,
  int8: 11.0,
  k8v4: 7.68,
});

export const DESKTOP_THINK_BUDGET_SLIDER = Object.freeze({
  min: 256,
  max: 4096,
  step: 128,
  default: 768,
});

export const DESKTOP_TEMPERATURE_SLIDER = Object.freeze({
  min: 0.0,
  max: 1.2,
  step: 0.05,
  default: 0.6,
});

export const DESKTOP_LORA_SCALE_SLIDER = Object.freeze({
  min: 0.0,
  max: 2.0,
  step: 0.05,
  default: 1.0,
});

export const DESKTOP_LORA_PRESETS = Object.freeze({
  japanese_fix: Object.freeze({
    id: "japanese_fix",
    labelJa: "日本語Fix LoRA",
    defaultFilename: "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 240,
  }),
  japanese_fix_lite: Object.freeze({
    id: "japanese_fix_lite",
    labelJa: "日本語Fix 軽量版 LoRA",
    defaultFilename: "Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 32,
  }),
  omp_v3: Object.freeze({
    id: "omp_v3",
    labelJa: "omp-v3 LoRA",
    defaultFilename: "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
    scale: 1.0,
    estimatedVramMib: 48,
  }),
  antislop_v2: Object.freeze({
    id: "antislop_v2",
    labelJa: "AntiSlop v2 LoRA",
    defaultFilename: "Qwen4-35B-A3B-AntiSlop-v2.gguf",
    scale: 1.0,
    estimatedVramMib: 26,
  }),
  swiftfly_2_0: Object.freeze({
    id: "swiftfly_2_0",
    labelJa: "Swiftfly 2.0 LoRA",
    defaultFilename: "Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
    scale: 0.7,
    estimatedVramMib: 43,
  }),
  stem_rft_v4: Object.freeze({
    id: "stem_rft_v4",
    labelJa: "STEM RFT v4 LoRA",
    defaultFilename: "qwen4_stem_rft_v4.gguf",
    scale: 0.5,
    estimatedVramMib: 2,
  }),
  cot_compress_rft: Object.freeze({
    id: "cot_compress_rft",
    labelJa: "CoT圧縮 RFT LoRA",
    defaultFilename: "qwen4_cot_compress_rft.gguf",
    scale: 0.8,
    estimatedVramMib: 2,
  }),
  pi_coding_070: Object.freeze({
    id: "pi_coding_070",
    labelJa: "Pi Coding LoRA",
    defaultFilename: "Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
    scale: 0.5,
    estimatedVramMib: 48,
  }),
  uncensored_r2: Object.freeze({
    id: "uncensored_r2",
    labelJa: "Uncensored r2 LoRA",
    defaultFilename: "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
    scale: 0.35,
    estimatedVramMib: 138,
  }),
  heretic_v3: Object.freeze({
    id: "heretic_v3",
    labelJa: "Uncensored Heretic v3 LoRA",
    defaultFilename: "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 190.4,
  }),
  cyber_uncensored: Object.freeze({
    id: "cyber_uncensored",
    labelJa: "Cyber Uncensored LoRA",
    defaultFilename: "Qwen4-35B-A3B-Cyber-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 69.94,
  }),
  uncensored_repair: Object.freeze({
    id: "uncensored_repair",
    labelJa: "Uncensored Repair LoRA",
    defaultFilename: "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 53.07,
  }),
});

function makeLoraStackEntry(preset, scaleOverride, vramOverride) {
  return Object.freeze({
    path: preset.defaultFilename,
    scale: scaleOverride !== undefined ? scaleOverride : preset.scale,
    enabled: true,
    label: preset.labelJa,
    estimatedVramMib: vramOverride !== undefined ? vramOverride : preset.estimatedVramMib,
  });
}

export const DESKTOP_LORA_STACK_PRESETS = Object.freeze({
  ja_fix_plus_omp_v3: Object.freeze({
    id: "ja_fix_plus_omp_v3",
    labelJa: "日本語Fix + omp-v3 おすすめセット",
    descriptionJa:
      "日本語出力の改善（Japanese-Fix LoRA）と推論品質・指示追従（omp-v3 LoRA）を併用する推奨2段構成（約288 MiB）",
    estimatedVramMib: 288,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3),
    ]),
  }),
  ja_lite_omp_antislop: Object.freeze({
    id: "ja_lite_omp_antislop",
    labelJa: "軽量日本語Fix + omp-v3 + AntiSlop + STEM/CoT（省VRAM 5段）",
    descriptionJa:
      "軽量版日本語Fix・omp-v3・AntiSlop v2・STEM RFT v4・CoT圧縮を組み合わせた省VRAM5段構成（約110 MiB）",
    estimatedVramMib: 110,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix_lite, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3, 0.8),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.antislop_v2, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.stem_rft_v4, 0.5),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.cot_compress_rft, 0.8),
    ]),
  }),
  ja_fix_omp_swiftfly_stem: Object.freeze({
    id: "ja_fix_omp_swiftfly_stem",
    labelJa: "日本語Fix + omp-v3 + Swiftfly + STEM RFT（推奨4段）",
    descriptionJa:
      "日本語改善・推論品質にSwiftfly 2.0とSTEM RFT v4を加えた推奨4段構成（約333 MiB）",
    estimatedVramMib: 333,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.swiftfly_2_0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.stem_rft_v4),
    ]),
  }),
  ja_fix_omp_coding_max: Object.freeze({
    id: "ja_fix_omp_coding_max",
    labelJa: "日本語Fix + omp-v3 + コーディング特化（5段）",
    descriptionJa:
      "推奨4段構成にPi Coding LoRAを追加したコーディング特化5段構成（約381 MiB）",
    estimatedVramMib: 381,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.swiftfly_2_0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.stem_rft_v4),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.pi_coding_070),
    ]),
  }),
  ja_fix_omp_all_alpha: Object.freeze({
    id: "ja_fix_omp_all_alpha",
    labelJa: "日本語Fix + omp-v3 + 全載せ+α（7段フルスタック）",
    descriptionJa:
      "全7種のLoRAを統合適用するフルスタック構成（約521 MiB）",
    estimatedVramMib: 521,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.swiftfly_2_0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.stem_rft_v4),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.cot_compress_rft),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.pi_coding_070),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.uncensored_r2),
    ]),
  }),
  ja_heretic_v3_omp_antislop: Object.freeze({
    id: "ja_heretic_v3_omp_antislop",
    labelJa: "Flagship JA + Uncensored Heretic v3 + OMP v3 + AntiSlop v2",
    descriptionJa:
      "軽量日本語Fix・Uncensored Heretic v3（2/208 refusals）・omp-v3・AntiSlop v2・STEM RFT v4・CoT圧縮のフラッグシップ6段構成（300.4 MiB FP16 / 159.59 MiB Q8_0）",
    estimatedVramMib: 300.4,
    estimatedQ8_0VramMib: 159.59,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix_lite, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.heretic_v3, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3, 0.8),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.antislop_v2, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.stem_rft_v4, 0.5),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.cot_compress_rft, 0.8),
    ]),
  }),
  ja_cyber_coding_uncensored: Object.freeze({
    id: "ja_cyber_coding_uncensored",
    labelJa: "JA + Cyber Uncensored コーディング特化（6段）",
    descriptionJa:
      "軽量日本語Fix・Cyber Uncensored・omp-v3・Swiftfly 2.0・Pi Coding・STEM RFT v4の開発/セキュリティ特化6段構成（242.94 MiB FP16 / 129.06 MiB Q8_0）",
    estimatedVramMib: 242.94,
    estimatedQ8_0VramMib: 129.06,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix_lite, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.cyber_uncensored, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3, 0.7),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.swiftfly_2_0, 0.6),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.pi_coding_070, 0.5),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.stem_rft_v4, 0.5),
    ]),
  }),
  ja_atomic_uncensored_repair: Object.freeze({
    id: "ja_atomic_uncensored_repair",
    labelJa: "JA + Atomic Uncensored + Repair 修復セット（5段）",
    descriptionJa:
      "軽量日本語Fix・Uncensored LoRA・Uncensored Repair LoRA・omp-v3・AntiSlop v2の修復併用5段構成（212.14 MiB FP16 / 112.7 MiB Q8_0）",
    estimatedVramMib: 212.14,
    estimatedQ8_0VramMib: 112.7,
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix_lite, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.uncensored_r2, 1.0, 53.07),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.uncensored_repair, 1.0, 53.07),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3, 0.8),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.antislop_v2, 1.0),
    ]),
  }),
  all_in_one_super_lora: Object.freeze({
    id: "all_in_one_super_lora",
    labelJa: "All-in-One Super-LoRA フラッグシップ（9段統合）",
    descriptionJa:
      "軽量日本語Fix・Heretic v3・Repair・omp-v3・AntiSlop v2・Swiftfly 2.0・Pi Coding・STEM RFT v4・CoT圧縮の全9種を統合するフラッグシップ構成（394.22 MiB FP16 / 209.43 MiB Q8_0）",
    estimatedVramMib: 394.22,
    estimatedQ8_0VramMib: 209.43,
    recommendedMergeMethod: "knots",
    recommendedOutDtype: "q8_0",
    entries: Object.freeze([
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.japanese_fix_lite, 1.0, 32.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.heretic_v3, 1.0, 190.4),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.uncensored_repair, 1.0, 3.82),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.omp_v3, 0.8, 48.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.antislop_v2, 1.0, 26.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.swiftfly_2_0, 0.6, 43.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.pi_coding_070, 0.5, 48.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.stem_rft_v4, 0.5, 1.0),
      makeLoraStackEntry(DESKTOP_LORA_PRESETS.cot_compress_rft, 0.8, 2.0),
    ]),
  }),
});

export const DESKTOP_LORA_MERGE_METHODS = Object.freeze([
  "additive",
  "ties",
  "dare",
  "orthogonal",
  "knots",
]);

export const DESKTOP_LORA_OUT_DTYPES = Object.freeze([
  "f16",
  "q8_0",
]);

function makeTaskRoute(id, labelJa, labelEn, descriptionJa, recommendedMethod, roleScales) {
  const roleToPreset = {
    japanese_fix: DESKTOP_LORA_PRESETS.japanese_fix,
    omp_v3: DESKTOP_LORA_PRESETS.omp_v3,
    antislop_v2: DESKTOP_LORA_PRESETS.antislop_v2,
    swiftfly: DESKTOP_LORA_PRESETS.swiftfly_2_0,
    stem_rft_v4: DESKTOP_LORA_PRESETS.stem_rft_v4,
    cot_compress: DESKTOP_LORA_PRESETS.cot_compress_rft,
    pi_lora: DESKTOP_LORA_PRESETS.pi_coding_070,
    uncensored: DESKTOP_LORA_PRESETS.uncensored_r2,
    heretic_v3: DESKTOP_LORA_PRESETS.heretic_v3,
    cyber_uncensored: DESKTOP_LORA_PRESETS.cyber_uncensored,
  };
  const entries = Object.freeze(
    Object.entries(roleScales)
      .filter(([, scale]) => scale > 0)
      .map(([role, scale]) => {
        const preset = roleToPreset[role];
        return Object.freeze({
          path: preset.defaultFilename,
          scale,
          enabled: true,
          label: preset.labelJa,
          estimatedVramMib: preset.estimatedVramMib,
        });
      })
  );
  return Object.freeze({
    id,
    labelJa,
    labelEn,
    descriptionJa,
    recommendedMethod,
    scales: Object.freeze({ ...roleScales }),
    entries,
  });
}

// Parity with TASK_LORA_ROUTE_PROFILES in terminal/serve/mix_serve_adapter.py
export const DESKTOP_LORA_TASK_ROUTES = Object.freeze({
  vision: makeTaskRoute(
    "vision",
    "画像・マルチモーダル",
    "Vision / Multimodal",
    "視覚エンコーダとの干渉を抑えたマルチモーダル向け安全構成",
    "orthogonal",
    {
      japanese_fix: 1.0,
      omp_v3: 0.6,
      antislop_v2: 0.7,
      swiftfly: 0.5,
      stem_rft_v4: 0.0,
      cot_compress: 0.3,
      pi_lora: 0.0,
      uncensored: 0.0,
      heretic_v3: 0.5,
      cyber_uncensored: 0.0,
    }
  ),
  coding: makeTaskRoute(
    "coding",
    "コード生成・デバッグ",
    "Coding",
    "Pi Coding LoRAとomp-v3/Swiftflyを直交合成する開発向け構成",
    "orthogonal",
    {
      japanese_fix: 1.0,
      omp_v3: 0.7,
      antislop_v2: 0.8,
      swiftfly: 0.6,
      stem_rft_v4: 0.5,
      cot_compress: 0.5,
      pi_lora: 0.8,
      uncensored: 0.2,
      heretic_v3: 0.0,
      cyber_uncensored: 1.0,
    }
  ),
  math_stem: makeTaskRoute(
    "math_stem",
    "STEM・数学・科学推論",
    "Math / STEM",
    "STEM RFT v4とCoT圧縮を中心に数理推論を強化する構成",
    "orthogonal",
    {
      japanese_fix: 1.0,
      omp_v3: 0.7,
      antislop_v2: 0.6,
      swiftfly: 0.7,
      stem_rft_v4: 1.0,
      cot_compress: 0.6,
      pi_lora: 0.4,
      uncensored: 0.0,
      heretic_v3: 0.5,
      cyber_uncensored: 0.0,
    }
  ),
  japanese_chat: makeTaskRoute(
    "japanese_chat",
    "日本語チャット",
    "Japanese Chat",
    "日本語出力品質と指示追従を重視した日常会話構成",
    "orthogonal",
    {
      japanese_fix: 1.0,
      omp_v3: 0.8,
      antislop_v2: 1.0,
      swiftfly: 0.5,
      stem_rft_v4: 0.2,
      cot_compress: 0.4,
      pi_lora: 0.0,
      uncensored: 0.3,
      heretic_v3: 1.0,
      cyber_uncensored: 0.0,
    }
  ),
  uncensored_creative: makeTaskRoute(
    "uncensored_creative",
    "創作・制約緩和ライティング",
    "Uncensored Creative",
    "日本語FixとUncensored r2を協調適用する創作向け構成",
    "ties",
    {
      japanese_fix: 1.0,
      omp_v3: 0.6,
      antislop_v2: 1.0,
      swiftfly: 0.4,
      stem_rft_v4: 0.0,
      cot_compress: 0.2,
      pi_lora: 0.0,
      uncensored: 1.0,
      heretic_v3: 1.0,
      cyber_uncensored: 0.0,
    }
  ),
  fast_reasoning: makeTaskRoute(
    "fast_reasoning",
    "高速・圧縮推論",
    "Fast Reasoning",
    "CoT圧縮とSwiftfly 2.0を優先し高速推論を行う構成",
    "orthogonal",
    {
      japanese_fix: 1.0,
      omp_v3: 0.7,
      antislop_v2: 0.9,
      swiftfly: 0.8,
      stem_rft_v4: 0.6,
      cot_compress: 1.0,
      pi_lora: 0.3,
      uncensored: 0.0,
      heretic_v3: 0.8,
      cyber_uncensored: 0.0,
    }
  ),
  full_synergy: makeTaskRoute(
    "full_synergy",
    "全載せシナジー構成",
    "Full Synergy",
    "全7種のLoRAをバランス良く統合適用するフルスタック構成",
    "orthogonal",
    {
      japanese_fix: 1.0,
      omp_v3: 0.6,
      antislop_v2: 1.0,
      swiftfly: 0.5,
      stem_rft_v4: 0.5,
      cot_compress: 0.5,
      pi_lora: 0.4,
      uncensored: 0.35,
      heretic_v3: 1.0,
      cyber_uncensored: 0.0,
    }
  ),
});

export const LAST_LOADED_MODEL_STORAGE_KEY = "strata.rx7800xt.lastLoadedModel.v1";
export const DESKTOP_MIX_UI_PREFS_STORAGE_KEY = "strata.rx7800xt.mixUiPrefs.v1";

export const DESKTOP_MIX_PRESETS = Object.freeze({
  chat: Object.freeze({
    id: "chat",
    labelJa: "普段使い",
    labelEn: "Daily Chat",
    temperature: 0.6,
    thinkBudget: 768,
    nCtx: 32768,
    kvFormat: "auto",
    frspecProfile: "48k-ja",
    mtpRejectionSampling: true,
  }),
  code: Object.freeze({
    id: "code",
    labelJa: "コード開発",
    labelEn: "Coding",
    temperature: 0.15,
    thinkBudget: 1536,
    nCtx: 65536,
    kvFormat: "auto",
    frspecProfile: "default",
    mtpRejectionSampling: true,
  }),
  deep: Object.freeze({
    id: "deep",
    labelJa: "深い推論",
    labelEn: "Deep Reasoning",
    temperature: 0.35,
    thinkBudget: 2048,
    nCtx: 98304,
    kvFormat: "auto",
    frspecProfile: "48k-ja",
    mtpRejectionSampling: true,
  }),
  longctx: Object.freeze({
    id: "longctx",
    labelJa: "長文読解 (192K–256K)",
    labelEn: "Long Context",
    temperature: 0.35,
    thinkBudget: 768,
    nCtx: 196608,
    kvFormat: "k8v4",
    frspecProfile: "48k-ja",
    mtpRejectionSampling: true,
  }),
});

// Measured Qwen4-35B-A3B-mix-s resident weights (12.437 GiB) + fixed runtime/state (~0.44 GiB).
const MIX_S_BASE_WEIGHTS_MIB = 12.437 * 1024.0;
const MIX_S_RUNTIME_FIXED_MIB = 0.44 * 1024.0;
const PEAK_VRAM_SAFETY_MARGIN_MIB = 512.0;
const PREFILL_SCRATCH_MIB_PER_TOKEN = 0.45;
const PREFILL_CHUNK_LADDER = Object.freeze([2048, 1536, 1024, 512, 256]);

function resolveStorage(storage) {
  // WebKitGTK can throw on the localStorage property itself, even before getItem.
  try {
    const store = storage ?? globalThis.localStorage;
    return store && typeof store.getItem === "function" && typeof store.setItem === "function" ? store : null;
  } catch {
    return null;
  }
}

export function clampThinkBudget(value) {
  // Zero is the explicit no-cap sentinel, not an undersized finite budget.
  if (optionalSetting(value) === 0) return 0;
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return DESKTOP_THINK_BUDGET_SLIDER.default;
  }
  const snapped = Math.round(num / DESKTOP_THINK_BUDGET_SLIDER.step) * DESKTOP_THINK_BUDGET_SLIDER.step;
  return Math.min(DESKTOP_THINK_BUDGET_SLIDER.max, Math.max(DESKTOP_THINK_BUDGET_SLIDER.min, snapped));
}

export function clampTemperature(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return DESKTOP_TEMPERATURE_SLIDER.default;
  }
  const snapped = Math.round(num / DESKTOP_TEMPERATURE_SLIDER.step) * DESKTOP_TEMPERATURE_SLIDER.step;
  const clamped = Math.min(DESKTOP_TEMPERATURE_SLIDER.max, Math.max(DESKTOP_TEMPERATURE_SLIDER.min, snapped));
  return Number(clamped.toFixed(2));
}

export function extendThinkingBudget(current, mode = "step") {
  const base = clampThinkBudget(current);
  if (base === 0) return 0;
  const next = mode === "double" ? base * 2 : base + 512;
  return clampThinkBudget(next);
}

export function clampLoraScale(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) {
    return DESKTOP_LORA_SCALE_SLIDER.default;
  }
  const snapped = Math.round(num / DESKTOP_LORA_SCALE_SLIDER.step) * DESKTOP_LORA_SCALE_SLIDER.step;
  const clamped = Math.min(DESKTOP_LORA_SCALE_SLIDER.max, Math.max(DESKTOP_LORA_SCALE_SLIDER.min, snapped));
  return Number(clamped.toFixed(2));
}

export function normalizeDesktopMixLoras(loras) {
  if (!Array.isArray(loras)) return [];
  const out = [];
  for (const item of loras) {
    if (!item || typeof item !== "object") continue;
    const path = typeof item.path === "string" ? item.path.trim() : "";
    const label = typeof item.label === "string" && item.label.trim()
      ? item.label.trim()
      : (path.split(/[\\/]/).filter(Boolean).pop() || "");
    const normalized = {
      path,
      scale: clampLoraScale(item.scale),
      enabled: item.enabled !== false,
      label,
    };
    const est = Number(item.estimatedVramMib);
    if (Number.isFinite(est) && est > 0) {
      normalized.estimatedVramMib = est;
    }
    out.push(normalized);
  }
  return out;
}

export function estimateDesktopLorasVramMib(loras) {
  if (!Array.isArray(loras) || loras.length === 0) return 0;
  let total = 0;
  for (const item of loras) {
    if (!item || typeof item !== "object") continue;
    const enabled = item.enabled !== false;
    const path = typeof item.path === "string" ? item.path.trim() : "";
    const scale = clampLoraScale(item.scale);
    if (!enabled || path.length === 0 || scale === 0) continue;

    const explicit = Number(item.estimatedVramMib);
    if (Number.isFinite(explicit) && explicit > 0) {
      total += explicit;
      continue;
    }

    const filename = (path.split(/[\\/]/).filter(Boolean).pop() || path).toLowerCase();
    if (filename.includes("heretic-v3") || filename.includes("heretic_v3")) {
      total += 190.4;
    } else if (filename.includes("heretic")) {
      total += 240;
    } else if (filename.includes("cyber-lora") || filename.includes("cyber_lora")) {
      total += 69.94;
    } else if (filename.includes("japanese-fix") || filename.includes("japanese_fix")) {
      total += 32;
    } else if (filename.includes("antislop")) {
      total += 26;
    } else if (filename.includes("omp-v3")) {
      total += 48;
    } else if (filename.includes("swiftfly")) {
      total += 43;
    } else if (
      filename.includes("stem_rft") ||
      filename.includes("stem-rft") ||
      filename.includes("cot_compress") ||
      filename.includes("cot-compress")
    ) {
      total += 2;
    } else if (filename.includes("uncensored-repair") || filename.includes("uncensored_repair")) {
      total += 53.07;
    } else if (filename.includes("uncensored-lora") || filename.includes("uncensored_lora")) {
      total += 138;
    } else if (filename.includes("pi-lora") || filename.includes("pi_lora")) {
      total += 48;
    } else {
      total += 64;
    }
  }
  return Number(total.toFixed(2));
}

export function validateDesktopMixLoras(loras) {
  if (!Array.isArray(loras) || loras.length === 0) {
    return { valid: true, warnings: [] };
  }
  const warnings = [];
  const seenNormalizedPaths = new Set();

  loras.forEach((item, index) => {
    if (!item || typeof item !== "object") return;
    const enabled = item.enabled !== false;
    const path = typeof item.path === "string" ? item.path.trim() : "";

    if (enabled && path.length === 0) {
      warnings.push(`LoRA #${index + 1}: path is empty`);
      return;
    }

    if (path.length === 0) {
      return;
    }

    if (!/\.(gguf|lhl)$/i.test(path)) {
      warnings.push(`LoRA #${index + 1} (${path}): unsupported extension (expected .gguf or .lhl)`);
    }

    const normalizedPath = path.replace(/\\/g, "/").toLowerCase();
    if (seenNormalizedPaths.has(normalizedPath)) {
      warnings.push(`LoRA #${index + 1} (${path}): duplicate path`);
    } else {
      seenNormalizedPaths.add(normalizedPath);
    }
  });

  return {
    valid: warnings.length === 0,
    warnings,
  };
}

function isUncensoringAdapterFilename(rawPath) {
  const filename = (String(rawPath || "").split(/[\\/]/).filter(Boolean).pop() || String(rawPath || "")).toLowerCase();
  if (!filename) return false;
  if (filename.includes("repair-lora") || filename.includes("repair_lora")) {
    return false;
  }
  return (
    filename.includes("uncensored") ||
    filename.includes("heretic") ||
    filename.includes("abliterated") ||
    filename.includes("cyber-lora") ||
    filename.includes("cyber_lora")
  );
}

function coerceLoraEntriesForConflictCheck(loras) {
  if (!Array.isArray(loras)) return [];
  const entries = [];
  for (const item of loras) {
    if (typeof item === "string") {
      const text = item.trim();
      if (!text) continue;
      let path = text;
      let scale = 1.0;
      const atIdx = text.lastIndexOf("@");
      if (atIdx > 0) {
        const candPath = text.slice(0, atIdx).trim();
        const candScale = Number(text.slice(atIdx + 1).trim());
        if (candPath && Number.isFinite(candScale)) {
          path = candPath;
          scale = candScale;
        }
      }
      entries.push({ path, scale: clampLoraScale(scale), enabled: true, label: path.split(/[\\/]/).filter(Boolean).pop() || path });
    } else if (item && typeof item === "object") {
      const path = typeof item.path === "string" ? item.path.trim() : "";
      const scale = clampLoraScale(item.scale);
      const enabled = item.enabled !== false;
      const label =
        typeof item.label === "string" && item.label.trim()
          ? item.label.trim()
          : (path.split(/[\\/]/).filter(Boolean).pop() || "");
      entries.push({ path, scale, enabled, label });
    }
  }
  return entries;
}

export function detectDoubleUncensoringConflict(loras) {
  const entries = coerceLoraEntriesForConflictCheck(loras);
  const conflictingAdapters = [];

  for (const item of entries) {
    if (!item.enabled || !item.path || item.scale <= 0.5) continue;
    if (isUncensoringAdapterFilename(item.path)) {
      conflictingAdapters.push({
        path: item.path,
        scale: item.scale,
        label: item.label,
      });
    }
  }

  const hasConflict = conflictingAdapters.length >= 2;
  const warning = hasConflict
    ? `Double-uncensoring conflict: ${conflictingAdapters
        .map((a) => `${a.path}@${a.scale}`)
        .join(", ")} are active with scale > 0.5. Keep only one uncensoring adapter above 0.5 (repair-lora excluded).`
    : null;
  const warningJa = hasConflict
    ? `二重Uncensored干渉警告: ${conflictingAdapters
        .map((a) => `${a.label || a.path} (@${a.scale.toFixed(2)})`)
        .join(" + ")} が倍率 > 0.5 で同時有効です。片方を 0.5 以下にするか解除してください。`
    : null;

  return {
    hasConflict,
    conflictingAdapters,
    warning,
    warningJa,
  };
}

export function formatDesktopMixLorasEnv(loras) {
  const active = normalizeDesktopMixLoras(loras).filter((item) => item.enabled && item.path.length > 0);
  if (active.length === 0) return "";
  return active.map((item) => `${item.path}@${item.scale}`).join(";");
}

export function formatDesktopMixCliFlags(loras) {
  const active = normalizeDesktopMixLoras(loras).filter((item) => item.enabled && item.path.length > 0);
  if (active.length === 0) return [];
  const flags = [];
  for (const item of active) {
    if (item.scale === 1) {
      flags.push("--lora", item.path);
    } else {
      flags.push("--lora-scaled", item.path, String(item.scale));
    }
  }
  return flags;
}

export function buildLoraScaleApiRequest(index, scale) {
  if (typeof index !== "number" || !Number.isInteger(index) || index < 0) {
    throw new RangeError(`LoRA index must be a non-negative integer, got: ${index}`);
  }
  const normalizedIndex = index === 0 ? 0 : index;
  return {
    method: "POST",
    path: "/v1/loras/scale",
    body: {
      index: normalizedIndex,
      scale: clampLoraScale(scale),
    },
  };
}

function shellQuoteArg(arg) {
  const str = String(arg);
  if (/^[A-Za-z0-9_./:@=-]+$/.test(str)) {
    return str;
  }
  return `"${str.replace(/(["\\$`])/g, "\\$1")}"`;
}

function classifyLoraRole(path) {
  const lower = String(path || "").toLowerCase();
  if (lower.includes("heretic-v3") || lower.includes("heretic_v3")) return "heretic_v3";
  if (lower.includes("heretic")) return "japanese_fix";
  if (lower.includes("cyber-lora") || lower.includes("cyber_lora")) return "cyber_uncensored";
  if (lower.includes("japanese-fix") || lower.includes("japanese_fix")) return "japanese_fix_lite";
  if (lower.includes("antislop")) return "antislop_v2";
  if (lower.includes("uncensored-repair") || lower.includes("uncensored_repair")) return "uncensored_repair";
  if (lower.includes("uncensored-lora") || lower.includes("uncensored_lora")) return "uncensored_r2";
  if (lower.includes("omp-v3")) return "omp_v3";
  if (lower.includes("swiftfly")) return "swiftfly_2_0";
  if (lower.includes("stem_rft") || lower.includes("stem-rft")) return "stem_rft_v4";
  if (lower.includes("cot_compress") || lower.includes("cot-compress")) return "cot_compress_rft";
  if (lower.includes("pi-lora") || lower.includes("pi_lora")) return "pi_coding_070";
  return "custom";
}

export function computeDesktopLoraSynergyScore(loras, osProfile = "ubuntu_2404_headless") {
  const resolvedOs =
    osProfile && Object.prototype.hasOwnProperty.call(DESKTOP_OS_CAPS_MIB, osProfile)
      ? osProfile
      : "ubuntu_2404_headless";
  const safeCapMib = resolveDesktopSafeCapMib(resolvedOs);

  const normalized = normalizeDesktopMixLoras(loras).filter(
    (item) => item.enabled && item.path.length > 0
  );
  const active = normalized.filter((item) => item.scale > 0);
  const activeCount = active.length;

  const loraVramMib = estimateDesktopLorasVramMib(active);
  const q8_0VramMib = loraVramMib > 0 ? Number((loraVramMib * (34.0 / 64.0)).toFixed(2)) : 0;
  const q8_0SavingsMib = Number((loraVramMib - q8_0VramMib).toFixed(2));
  const q8_0SavingsPct = loraVramMib > 0 ? Number(((q8_0SavingsMib / loraVramMib) * 100.0).toFixed(2)) : 0;

  const fusedKernelGain =
    activeCount > 1 ? Number((1.0 + 0.08 * (activeCount - 1)).toFixed(4)) : 1.0;

  let multiplicativeSynergyIndex = 1.0;
  if (activeCount > 0) {
    let mult = 1.0;
    for (const sp of active) {
      mult *= 1.0 + 0.15 * Math.min(Math.max(sp.scale, 0.0), 1.5);
    }
    mult *= 1.0 + 0.05 * Math.max(0, activeCount - 1);
    multiplicativeSynergyIndex = Number(mult.toFixed(4));
  }

  const baseResidentMib = MIX_S_BASE_WEIGHTS_MIB + MIX_S_RUNTIME_FIXED_MIB + loraVramMib;
  const vramHeadroomMib = Number((safeCapMib - baseResidentMib).toFixed(2));
  const fitsVram = vramHeadroomMib >= PEAK_VRAM_SAFETY_MARGIN_MIB;

  if (activeCount === 0) {
    return {
      activeCount: 0,
      totalAdapters: normalized.length,
      osProfile: resolvedOs,
      safeCapMib,
      loraVramMib: 0,
      q8_0VramMib: 0,
      q8_0SavingsMib: 0,
      q8_0SavingsPct: 0,
      fusedKernelGain: 1.0,
      multiplicativeSynergyIndex: 1.0,
      vramHeadroomMib,
      effectiveScaleSum: 0,
      synergyScore: 1,
      interferenceRisk: 0,
      recommendedMethod: "additive",
      recommendedOutDtype: "f16",
      fitsVram,
      warnings: [],
    };
  }

  const effectiveScaleSum = Number(
    active.reduce((acc, item) => acc + item.scale, 0).toFixed(4)
  );
  const roles = active.map((item) => classifyLoraRole(item.path));
  const warnings = [];

  let retention = 1.0;
  if (activeCount > 1) {
    retention *= Math.pow(0.95, activeCount - 1);
  }
  if (roles.includes("japanese_fix") && roles.includes("uncensored_r2")) {
    retention *= 0.88;
    warnings.push("Japanese-Fix (Heretic) and Uncensored-r2 share alignment directions; orthogonal or TIES merge recommended.");
  }
  if (roles.includes("omp_v3") && roles.includes("swiftfly_2_0")) {
    retention *= 0.94;
  }
  if (effectiveScaleSum > 2.5) {
    const excess = effectiveScaleSum - 2.5;
    retention *= Math.max(0.55, 1.0 - excess * 0.12);
    warnings.push(`High cumulative LoRA scale (${effectiveScaleSum.toFixed(2)}); consider scaling down or orthogonal projection.`);
  }
  if (!fitsVram) {
    retention *= 0.75;
    warnings.push(
      `LoRA VRAM (${loraVramMib} MiB) exceeds ${resolvedOs} safety margin (${vramHeadroomMib.toFixed(0)} MiB headroom); use --out-dtype q8_0.`
    );
  }

  const synergyScore = Number(Math.max(0, Math.min(1, retention)).toFixed(4));
  const interferenceRisk = Number((1 - synergyScore).toFixed(4));

  let recommendedMethod = "additive";
  if (activeCount >= 2) {
    recommendedMethod = activeCount >= 5 && synergyScore < 0.65 ? "ties" : "orthogonal";
  }
  const recommendedOutDtype = !fitsVram || loraVramMib >= 256 ? "q8_0" : "f16";

  return {
    activeCount,
    totalAdapters: normalized.length,
    osProfile: resolvedOs,
    safeCapMib,
    loraVramMib,
    q8_0VramMib,
    q8_0SavingsMib,
    q8_0SavingsPct,
    fusedKernelGain,
    multiplicativeSynergyIndex,
    vramHeadroomMib,
    effectiveScaleSum,
    synergyScore,
    interferenceRisk,
    recommendedMethod,
    recommendedOutDtype,
    fitsVram,
    warnings,
  };
}

export function buildLoraRouteApiRequest(taskIntent = "full_synergy", hasImages = false) {
  const rawIntent = typeof taskIntent === "string" ? taskIntent.trim().toLowerCase() : "";
  const imagesPresent = Boolean(hasImages);
  const resolvedKey = imagesPresent
    ? "vision"
    : Object.prototype.hasOwnProperty.call(DESKTOP_LORA_TASK_ROUTES, rawIntent)
      ? rawIntent
      : "full_synergy";
  const route = DESKTOP_LORA_TASK_ROUTES[resolvedKey];

  return {
    method: "POST",
    path: "/v1/loras/route",
    body: {
      task_intent: route.id,
      has_images: imagesPresent,
      recommended_method: route.recommendedMethod,
      scales: { ...route.scales },
      loras: route.entries.map((entry) => ({
        path: entry.path,
        scale: entry.scale,
      })),
    },
  };
}

export function buildLoraMergeCliCommand(
  loras,
  {
    method = "orthogonal",
    outPath = "merged_lora.gguf",
    outDtype = "f16",
    svdEnergy = undefined,
  } = {}
) {
  const cleanMethod = String(method ?? "orthogonal").trim().toLowerCase();
  if (!DESKTOP_LORA_MERGE_METHODS.includes(cleanMethod)) {
    throw new RangeError(
      `Unsupported LoRA merge method '${method}' (expected one of: ${DESKTOP_LORA_MERGE_METHODS.join(", ")})`
    );
  }
  const cleanOutDtype = String(outDtype ?? "f16").trim().toLowerCase();
  if (!DESKTOP_LORA_OUT_DTYPES.includes(cleanOutDtype)) {
    throw new RangeError(
      `Unsupported LoRA outDtype '${outDtype}' (expected one of: ${DESKTOP_LORA_OUT_DTYPES.join(", ")})`
    );
  }
  const cleanOutPath =
    typeof outPath === "string" && outPath.trim() ? outPath.trim() : "merged_lora.gguf";

  const active = normalizeDesktopMixLoras(loras).filter(
    (item) => item.enabled && item.path.length > 0 && item.scale > 0
  );
  if (active.length < 2) {
    throw new RangeError(
      `buildLoraMergeCliCommand requires at least 2 active LoRAs, got ${active.length}`
    );
  }

  const argv = [
    "python3",
    "scripts/mix_lora_merge.py",
    "merge",
    ...active.map((item) => `${item.path}@${item.scale}`),
    "-o",
    cleanOutPath,
    "--method",
    cleanMethod,
    "--out-dtype",
    cleanOutDtype,
  ];

  let resolvedSvdEnergy = null;
  if (svdEnergy !== undefined && svdEnergy !== null && svdEnergy !== "") {
    const numEnergy = Number(svdEnergy);
    if (!Number.isFinite(numEnergy) || numEnergy <= 0 || numEnergy > 1) {
      throw new RangeError(`svdEnergy must be in (0, 1], got: ${svdEnergy}`);
    }
    resolvedSvdEnergy = Number(numEnergy.toFixed(4));
    argv.push("--svd-energy", String(resolvedSvdEnergy));
  }

  return {
    script: "scripts/mix_lora_merge.py",
    argv,
    command: argv.map(shellQuoteArg).join(" "),
    method: cleanMethod,
    outPath: cleanOutPath,
    outDtype: cleanOutDtype,
    svdEnergy: resolvedSvdEnergy,
    inputCount: active.length,
  };
}

export function buildSuperLoraCliCommand(
  presetId = "all_in_one_super_lora",
  {
    method = "knots",
    normCapRatio = 1.35,
    sparseLayerBoost = 1.15,
    svdEnergy = 0.99,
    outDtype = "q8_0",
    q8RefineIters = 2,
    pruneThreshold = 1e-4,
    rankBudgetMib = undefined,
    outputPath = undefined,
    outPath = undefined,
  } = {}
) {
  const cleanPresetId = String(presetId ?? "all_in_one_super_lora").trim();
  if (!Object.prototype.hasOwnProperty.call(DESKTOP_LORA_STACK_PRESETS, cleanPresetId)) {
    throw new RangeError(
      `Unknown LoRA stack preset '${presetId}' (expected one of: ${Object.keys(DESKTOP_LORA_STACK_PRESETS).join(", ")})`
    );
  }
  const cleanMethod = String(method ?? "knots").trim().toLowerCase();
  if (!DESKTOP_LORA_MERGE_METHODS.includes(cleanMethod)) {
    throw new RangeError(
      `Unsupported LoRA merge method '${method}' (expected one of: ${DESKTOP_LORA_MERGE_METHODS.join(", ")})`
    );
  }
  const numNormCapRatio = Number(normCapRatio);
  if (!Number.isFinite(numNormCapRatio) || numNormCapRatio <= 0) {
    throw new RangeError(`normCapRatio must be finite and > 0, got: ${normCapRatio}`);
  }
  const resolvedNormCapRatio = Number(numNormCapRatio.toFixed(4));

  const numSparseLayerBoost = Number(sparseLayerBoost);
  if (!Number.isFinite(numSparseLayerBoost) || numSparseLayerBoost <= 0) {
    throw new RangeError(`sparseLayerBoost must be finite and > 0, got: ${sparseLayerBoost}`);
  }
  const resolvedSparseLayerBoost = Number(numSparseLayerBoost.toFixed(4));

  const numEnergy = Number(svdEnergy);
  if (!Number.isFinite(numEnergy) || numEnergy <= 0 || numEnergy > 1) {
    throw new RangeError(`svdEnergy must be in (0, 1], got: ${svdEnergy}`);
  }
  const resolvedSvdEnergy = Number(numEnergy.toFixed(4));

  const cleanOutDtype = String(outDtype ?? "q8_0").trim().toLowerCase();
  if (!DESKTOP_LORA_OUT_DTYPES.includes(cleanOutDtype)) {
    throw new RangeError(
      `Unsupported LoRA outDtype '${outDtype}' (expected one of: ${DESKTOP_LORA_OUT_DTYPES.join(", ")})`
    );
  }

  if (typeof q8RefineIters !== "number" || !Number.isInteger(q8RefineIters) || q8RefineIters < 0) {
    throw new RangeError(`q8RefineIters must be a non-negative integer, got: ${q8RefineIters}`);
  }
  const resolvedQ8RefineIters = cleanOutDtype === "q8_0" ? q8RefineIters : null;

  const numPruneThreshold = Number(pruneThreshold);
  if (typeof pruneThreshold === "boolean" || !Number.isFinite(numPruneThreshold) || numPruneThreshold < 0) {
    throw new RangeError(`pruneThreshold must be finite and >= 0, got: ${pruneThreshold}`);
  }
  const resolvedPruneThreshold = numPruneThreshold;

  let resolvedRankBudgetMib = null;
  if (rankBudgetMib !== undefined && rankBudgetMib !== null && rankBudgetMib !== "") {
    const numRankBudget = Number(rankBudgetMib);
    if (!Number.isFinite(numRankBudget) || numRankBudget <= 0) {
      throw new RangeError(`rankBudgetMib must be finite and > 0, got: ${rankBudgetMib}`);
    }
    resolvedRankBudgetMib = Number(numRankBudget.toFixed(4));
  }

  const rawOutPath = outputPath !== undefined ? outputPath : outPath;
  const resolvedOutputPath =
    typeof rawOutPath === "string" && rawOutPath.trim() ? rawOutPath.trim() : null;

  const argv = [
    "python3",
    "scripts/mix_lora_tool.py",
    "build-super-lora",
    "--preset",
    cleanPresetId,
    "--method",
    cleanMethod,
    "--norm-cap-ratio",
    String(resolvedNormCapRatio),
    "--sparse-layer-boost",
    String(resolvedSparseLayerBoost),
    "--svd-energy",
    String(resolvedSvdEnergy),
    "--out-dtype",
    cleanOutDtype,
  ];
  if (resolvedQ8RefineIters !== null) {
    argv.push("--q8-refine-iters", String(resolvedQ8RefineIters));
  }
  argv.push("--prune-threshold", String(resolvedPruneThreshold));
  if (resolvedRankBudgetMib !== null) {
    argv.push("--rank-budget-mib", String(resolvedRankBudgetMib));
  }
  if (resolvedOutputPath) {
    argv.push("-o", resolvedOutputPath);
  }

  return {
    script: "scripts/mix_lora_tool.py",
    argv,
    command: argv.map(shellQuoteArg).join(" "),
    presetId: cleanPresetId,
    method: cleanMethod,
    normCapRatio: resolvedNormCapRatio,
    sparseLayerBoost: resolvedSparseLayerBoost,
    svdEnergy: resolvedSvdEnergy,
    outDtype: cleanOutDtype,
    q8RefineIters: resolvedQ8RefineIters,
    pruneThreshold: resolvedPruneThreshold,
    rankBudgetMib: resolvedRankBudgetMib,
    outputPath: resolvedOutputPath,
  };
}

export function buildVerifySuperLoraCliCommand(
  mergedPath,
  osProfile = "ubuntu_2404_display"
) {
  const cleanMergedPath = typeof mergedPath === "string" ? mergedPath.trim() : "";
  if (!cleanMergedPath) {
    throw new RangeError(`mergedPath must be a non-empty string, got: ${mergedPath}`);
  }
  const cleanOsProfile = String(osProfile ?? "ubuntu_2404_display").trim();
  if (!Object.prototype.hasOwnProperty.call(DESKTOP_OS_CAPS_MIB, cleanOsProfile)) {
    throw new RangeError(
      `Unknown OS profile '${osProfile}' (expected one of: ${Object.keys(DESKTOP_OS_CAPS_MIB).join(", ")})`
    );
  }

  const argv = [
    "python3",
    "scripts/mix_lora_tool.py",
    "verify-super-lora",
    cleanMergedPath,
    "--os-profile",
    cleanOsProfile,
  ];

  return {
    script: "scripts/mix_lora_tool.py",
    argv,
    command: argv.map(shellQuoteArg).join(" "),
    mergedPath: cleanMergedPath,
    osProfile: cleanOsProfile,
  };
}

export function buildAutoTuneSuperLoraCliCommand(
  presetId = "all_in_one_super_lora",
  osProfile = "ubuntu_2404_display"
) {
  const cleanPresetId = String(presetId ?? "all_in_one_super_lora").trim();
  if (!Object.prototype.hasOwnProperty.call(DESKTOP_LORA_STACK_PRESETS, cleanPresetId)) {
    throw new RangeError(
      `Unknown LoRA stack preset '${presetId}' (expected one of: ${Object.keys(DESKTOP_LORA_STACK_PRESETS).join(", ")})`
    );
  }
  const cleanOsProfile = String(osProfile ?? "ubuntu_2404_display").trim();
  if (!Object.prototype.hasOwnProperty.call(DESKTOP_OS_CAPS_MIB, cleanOsProfile)) {
    throw new RangeError(
      `Unknown OS profile '${osProfile}' (expected one of: ${Object.keys(DESKTOP_OS_CAPS_MIB).join(", ")})`
    );
  }

  const argv = [
    "python3",
    "scripts/bench_mix_lora.py",
    "--auto-tune-super-lora",
    "--preset",
    cleanPresetId,
    "--os-profile",
    cleanOsProfile,
  ];

  return {
    script: "scripts/bench_mix_lora.py",
    argv,
    command: argv.map(shellQuoteArg).join(" "),
    presetId: cleanPresetId,
    osProfile: cleanOsProfile,
  };
}

export function saveLastLoadedModel(model, storage) {
  const store = resolveStorage(storage);
  if (!store || !model || typeof model.path !== "string" || model.path.trim() === "") {
    return null;
  }
  const cleanPath = model.path.trim();
  const fallbackName = cleanPath.split(/[\\/]/).filter(Boolean).pop() || cleanPath;
  const record = {
    path: cleanPath,
    name: typeof model.name === "string" && model.name.trim() ? model.name.trim() : fallbackName,
    plePath: typeof model.plePath === "string" && model.plePath.trim() ? model.plePath.trim() : null,
    format: typeof model.format === "string" && model.format.trim() ? model.format.trim() : "auto",
    loadedAt: typeof model.loadedAt === "string" && model.loadedAt.trim()
      ? model.loadedAt.trim()
      : new Date().toISOString(),
  };
  try {
    store.setItem(LAST_LOADED_MODEL_STORAGE_KEY, JSON.stringify(record));
    return record;
  } catch {
    return null;
  }
}

export function loadLastLoadedModel(storage) {
  const store = resolveStorage(storage);
  if (!store) return null;
  try {
    const raw = store.getItem(LAST_LOADED_MODEL_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed.path !== "string" || parsed.path.trim() === "") {
      return null;
    }
    const cleanPath = parsed.path.trim();
    const fallbackName = cleanPath.split(/[\\/]/).filter(Boolean).pop() || cleanPath;
    return {
      path: cleanPath,
      name: typeof parsed.name === "string" && parsed.name.trim() ? parsed.name.trim() : fallbackName,
      plePath: typeof parsed.plePath === "string" && parsed.plePath.trim() ? parsed.plePath.trim() : null,
      format: typeof parsed.format === "string" && parsed.format.trim() ? parsed.format.trim() : "auto",
      loadedAt: typeof parsed.loadedAt === "string" ? parsed.loadedAt : "",
    };
  } catch {
    return null;
  }
}

export function clearLastLoadedModel(storage) {
  const store = resolveStorage(storage);
  if (!store || typeof store.removeItem !== "function") return;
  try {
    store.removeItem(LAST_LOADED_MODEL_STORAGE_KEY);
  } catch {
    // ignore storage errors
  }
}

function normalizeLoraMergeMethod(value) {
  const method = typeof value === "string" ? value.trim().toLowerCase() : "";
  return DESKTOP_LORA_MERGE_METHODS.includes(method) ? method : "orthogonal";
}

function optionalSetting(value) {
  if (typeof value !== "number" && !(typeof value === "string" && value.trim())) return undefined;
  const n = Number(value);
  return Number.isFinite(n) ? n : undefined;
}

function normalizeDesktopMixUiPrefs(prefs, fallbackMethod = "orthogonal") {
  const thinkBudget = optionalSetting(prefs.thinkBudget);
  const temperature = optionalSetting(prefs.temperature);
  return {
    alwaysShowMixBar: prefs.alwaysShowMixBar === true,
    presetId: typeof prefs.presetId === "string" && Object.hasOwn(DESKTOP_MIX_PRESETS, prefs.presetId)
      ? prefs.presetId : "chat",
    thinkBudget: thinkBudget === undefined ? undefined : clampThinkBudget(thinkBudget),
    temperature: temperature === undefined ? undefined : clampTemperature(temperature),
    kvFormat: ["auto", "fp16", "int8", "k8v4"].includes(prefs.kvFormat) ? prefs.kvFormat : "auto",
    loras: normalizeDesktopMixLoras(prefs.loras),
    loraAutoRoute: prefs.loraAutoRoute === true,
    loraMergeMethod: normalizeLoraMergeMethod(prefs.loraMergeMethod ?? fallbackMethod),
  };
}

export function loadDesktopMixUiPrefs(storage, fallbackMethod) {
  const store = resolveStorage(storage);
  try {
    const raw = store?.getItem(DESKTOP_MIX_UI_PREFS_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : null;
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      return normalizeDesktopMixUiPrefs(parsed, fallbackMethod);
    }
  } catch { /* no usable preferences */ }
  return normalizeDesktopMixUiPrefs({}, fallbackMethod);
}

export function saveDesktopMixUiPrefs(prefs, storage) {
  const store = resolveStorage(storage);
  if (!store || !prefs || typeof prefs !== "object") return null;
  const clean = normalizeDesktopMixUiPrefs(prefs);
  try {
    store.setItem(DESKTOP_MIX_UI_PREFS_STORAGE_KEY, JSON.stringify(clean));
    return clean;
  } catch {
    return null;
  }
}

export function formatThinkingSpeedSummary({
  thinkingTokens = 0,
  elapsedMs = 0,
  prefillTokS = null,
  decodeTokS = null,
  truncated = false,
  estimated = false,
} = {}) {
  const rawTokens = Number(thinkingTokens);
  const tokens = Number.isFinite(rawTokens) ? Math.max(0, Math.floor(rawTokens)) : 0;
  const rawElapsed = Number(elapsedMs);
  const sec = Number.isFinite(rawElapsed) ? Math.max(0, rawElapsed / 1000) : 0;
  const secStr = sec >= 10 ? sec.toFixed(1) : sec.toFixed(2);
  const limit = truncated ? (estimated ? "（上限の目安）" : "（上限到達）") : "";
  const headerLabelJa = `思考 ${estimated ? "推定" : ""}${tokens} tok・${secStr}秒${limit}`;

  const speedParts = [];
  if (Number.isFinite(Number(prefillTokS)) && Number(prefillTokS) > 0) {
    speedParts.push(`PP ${Number(prefillTokS).toFixed(0)}`);
  }
  if (Number.isFinite(Number(decodeTokS)) && Number(decodeTokS) > 0) {
    speedParts.push(`TG ${Number(decodeTokS).toFixed(1)}`);
  }
  const speedBadge = speedParts.length > 0 ? `${speedParts.join(" / ")} tok/s` : "";

  return {
    headerLabelJa,
    speedBadge,
    isTruncated: Boolean(truncated),
  };
}

export function resolveDesktopSafeCapMib(osProfile = "ubuntu_2404_headless") {
  if (osProfile && Object.prototype.hasOwnProperty.call(DESKTOP_OS_CAPS_MIB, osProfile)) {
    return DESKTOP_OS_CAPS_MIB[osProfile];
  }
  return DESKTOP_OS_CAPS_MIB.ubuntu_2404_headless;
}

export function selectDesktopKvFormat(nCtx, requested = "auto") {
  const fmt = String(requested ?? "auto").trim().toLowerCase();
  if (fmt === "fp8") {
    throw new Error("KV format 'fp8' is forbidden (STRATA_KV_FP8=0 invariant).");
  }
  if (fmt === "auto") {
    if (nCtx <= 32768) return "fp16";
    if (nCtx <= 98304) return "int8";
    return "k8v4";
  }
  if (!Object.prototype.hasOwnProperty.call(DESKTOP_KV_MIB_PER_1K, fmt)) {
    throw new Error(`Unsupported KV format: ${requested}`);
  }
  return fmt;
}

export function computeDesktopMixVramBudget({
  nCtx = 32768,
  kvFormat = "auto",
  osProfile = "ubuntu_2404_display",
  requestedChunk = 2048,
  loraVramMib = 0,
} = {}) {
  const safeCtx = Math.max(1024, Math.floor(Number(nCtx) || 32768));
  const resolvedKv = selectDesktopKvFormat(safeCtx, kvFormat);
  const safeCapMib = resolveDesktopSafeCapMib(osProfile);
  const safeLoraMib =
    Number.isFinite(Number(loraVramMib)) && Number(loraVramMib) > 0
      ? Number(loraVramMib)
      : 0;
  const residentMib =
    MIX_S_BASE_WEIGHTS_MIB +
    MIX_S_RUNTIME_FIXED_MIB +
    (safeCtx / 1024.0) * DESKTOP_KV_MIB_PER_1K[resolvedKv] +
    safeLoraMib;
  const ceilingMib = safeCapMib - PEAK_VRAM_SAFETY_MARGIN_MIB;

  const capReq = Math.max(256, Math.floor(Number(requestedChunk) || 2048));
  const candidates = PREFILL_CHUNK_LADDER.filter((c) => c <= capReq);
  const ladder = candidates.length > 0 ? candidates : [256];

  let prefillChunk = ladder[ladder.length - 1];
  let estimatedPeakMib = residentMib + prefillChunk * PREFILL_SCRATCH_MIB_PER_TOKEN;
  let fitsWithMargin = false;

  for (const chunk of ladder) {
    const peak = residentMib + chunk * PREFILL_SCRATCH_MIB_PER_TOKEN;
    if (peak <= ceilingMib) {
      prefillChunk = chunk;
      estimatedPeakMib = peak;
      fitsWithMargin = true;
      break;
    }
  }

  return {
    osProfile: Object.prototype.hasOwnProperty.call(DESKTOP_OS_CAPS_MIB, osProfile)
      ? osProfile
      : "ubuntu_2404_headless",
    safeCapMib,
    nCtx: safeCtx,
    kvFormat: resolvedKv,
    prefillChunk,
    loraVramMib: Number(safeLoraMib.toFixed(2)),
    residentMib: Number(residentMib.toFixed(2)),
    estimatedPeakMib: Number(estimatedPeakMib.toFixed(2)),
    fitsWithMargin,
    // A MIX-S VRAM estimate cannot prove model placement or OS swap state.
    zeroSsdGuaranteed: false,
  };
}

export function buildDesktopMixRuntimeConfig({
  presetId = "chat",
  osProfile = "ubuntu_2404_display",
  nCtx,
  kvFormat,
  thinkBudget,
  temperature,
  frspecProfile,
  loras = [],
} = {}) {
  const preset = typeof presetId === "string" && Object.hasOwn(DESKTOP_MIX_PRESETS, presetId)
    ? DESKTOP_MIX_PRESETS[presetId] : DESKTOP_MIX_PRESETS.chat;
  const targetCtx = Number.isFinite(Number(nCtx)) && Number(nCtx) > 0 ? Number(nCtx) : preset.nCtx;
  const targetKv = kvFormat ?? preset.kvFormat;
  const targetTemp =
    optionalSetting(temperature) >= 0
      ? clampTemperature(temperature)
      : preset.temperature;
  const targetThink =
    optionalSetting(thinkBudget) >= 0
      ? clampThinkBudget(thinkBudget)
      : preset.thinkBudget;
  const targetFrspec = frspecProfile || preset.frspecProfile;

  const activeLoras = normalizeDesktopMixLoras(loras).filter((item) => item.enabled && item.path.length > 0);
  const loraVramMib = estimateDesktopLorasVramMib(activeLoras);

  const budget = computeDesktopMixVramBudget({
    nCtx: targetCtx,
    kvFormat: targetKv,
    osProfile,
    loraVramMib,
  });

  const isWin11 = budget.osProfile === "windows_11_wddm";
  const mtpMode = targetTemp > 0 ? "rejection" : "greedy";

  const env = {
    STRATA_HC_Q8: "0",
    STRATA_KV_FP8: "0",
    STRATA_HIP_SAFE_CAP_MIB: String(budget.safeCapMib),
    STRATA_HIP_GRAPH: isWin11 ? "0" : "1",
    STRATA_MIX_DEDUP_MOE: "1",
    STRATA_MIX_FUSE_DENSE_PROJ: "1",
    STRATA_MIX_PREFILL_CHUNK: String(budget.prefillChunk),
    STRATA_THINK_DEFAULT_BUDGET: String(targetThink),
    STRATA_MTP_FRSPEC_PROFILE: targetFrspec,
    STRATA_SPEC_PROB: mtpMode === "rejection" ? "1" : "0",
  };
  if (targetFrspec === "default") {
    env.STRATA_MTP_FRSPEC_48K = "1";
  }
  const loraEnv = formatDesktopMixLorasEnv(activeLoras);
  if (loraEnv) {
    env.STRATA_MIX_LORAS = loraEnv;
  }
  const loraBadge = activeLoras.length > 0 ? ` | LoRA:${activeLoras.length}` : "";

  return {
    presetId: preset.id,
    labelJa: preset.labelJa,
    labelEn: preset.labelEn,
    temperature: targetTemp,
    thinkBudget: targetThink,
    frspecProfile: targetFrspec,
    mtpMode,
    loras: activeLoras,
    budget,
    env,
    unsetEnv: ["STRATA_DRIVE_TEMP"],
    summaryBadgeJa: `${preset.labelJa} | KV:${budget.kvFormat.toUpperCase()} | 思考:${targetThink === 0 ? '上限なし' : targetThink} | Temp:${targetTemp.toFixed(2)} | Chunk:${budget.prefillChunk}${loraBadge} | MIX-S予測`,
  };
}

// Track 11: Curated 1-click RX 7800 XT (gfx1101, 16GB VRAM) optimized model presets.
// Aligned with configs/qwen4_35b_rx7800xt_16gb.json and docs/QWEN4_35B_RX7800XT_16GB_RECIPE.md.
export const RX7800XT_OPTIMIZED_PRESETS = Object.freeze({
  qwen4_35b_k5v4_262k: Object.freeze({
    id: "qwen4_35b_k5v4_262k",
    labelJa: "Qwen4-35B-A3B 262K 推奨",
    labelEn: "Qwen4-35B-A3B 262K Recommended",
    family: "qwen4",
    badgeJa: "おすすめ・普段使い",
    kvFormat: "k5v4",
    kvFallback: "k8v4",
    maxContext: 262144,
    pleIo: "direct",
    pleIoFallback: "auto",
    maxRunningShallow: 8,
    maxRunningDeep64k: 4,
    maxRunningUltra: 1,
    drafter: "hybrid-dmtp",
    visionMode: "cpu",
    vramReserveMib: 512,
    vramReserveMibWin11: 1280,
    singleStreamOnly: false,
    recommendedForJa: "チャット・コーディング・長文読解（最大262K）",
    descriptionJa:
      "RX 7800 XT 16GBの標準推奨構成。k5v4 KVキャッシュ（262Kで約1.52 GiB）とNVMeダイレクトPLE（--ple-io direct）、CPU Vision（0.00 GiB VRAM）により、ホットExpert帯域を守りながら快適に動作します。",
  }),
  muse_glimmer_15_30b_dflash2_256k: Object.freeze({
    id: "muse_glimmer_15_30b_dflash2_256k",
    labelJa: "Muse Glimmer 1.5 30B DFlash-2 256K",
    labelEn: "Muse Glimmer 1.5 30B DFlash-2 256K",
    family: "muse-glimmer",
    badgeJa: "高速ドラフト・256K",
    kvFormat: "q8_0",
    kvFallback: "k8v4",
    maxContext: 262144,
    pleIo: "auto",
    pleIoFallback: "none",
    maxRunningShallow: 4,
    maxRunningDeep64k: 2,
    maxRunningUltra: 1,
    drafter: "dflash2",
    visionMode: "cpu",
    vramReserveMib: 512,
    vramReserveMibWin11: 1280,
    singleStreamOnly: false,
    recommendedForJa: "高速応答・創作・マルチターン対話（256K）",
    descriptionJa:
      "Muse Glimmer 1.5 30B向けの256K最適化構成。q8_0 KVキャッシュとDFlash-2投機デコード、CPU Vision（0.00 GiB VRAM）で安定性と応答速度を両立します。",
  }),
  qwen4_35b_k5v4_512k_single: Object.freeze({
    id: "qwen4_35b_k5v4_512k_single",
    labelJa: "Qwen4-35B-A3B 512K 単一ストリーム",
    labelEn: "Qwen4-35B-A3B 512K Single-Stream",
    family: "qwen4",
    badgeJa: "超長文・1セッション専用",
    kvFormat: "k5v4",
    kvFallback: "k8v4",
    maxContext: 524288,
    pleIo: "direct",
    pleIoFallback: "auto",
    maxRunningShallow: 1,
    maxRunningDeep64k: 1,
    maxRunningUltra: 1,
    drafter: "hybrid-dmtp",
    visionMode: "cpu",
    vramReserveMib: 512,
    vramReserveMibWin11: 1280,
    singleStreamOnly: true,
    recommendedForJa: "リポジトリ全体解析・巨大ドキュメント読解（512K）",
    descriptionJa:
      "512K超長文を単一ストリームで安全に扱う構成。複数スロットのKV競合を防ぐため同時実行数を1に制限し、k5v4 + --ple-io direct + CPU Vision（0.00 GiB VRAM）でVRAM枯渇を回避します。",
  }),
  nemochonk_95b_compact_16gb_hybrid: Object.freeze({
    id: "nemochonk_95b_compact_16gb_hybrid",
    labelJa: "NemoChonk-Nano-95B-A7B Compact 16GB ハイブリッド",
    labelEn: "NemoChonk-Nano-95B-A7B Compact (35.53 GiB) 16 GB Hybrid",
    family: "nemochonk",
    badgeJa: "0.2.36・Fast Partial-MTP",
    kvFormat: "k5v4",
    kvFallback: "k8v4",
    maxContext: 131072,
    pleIo: "auto",
    pleIoFallback: "none",
    maxRunningShallow: 2,
    maxRunningDeep64k: 1,
    maxRunningUltra: 1,
    drafter: "dmtp5-partial",
    visionMode: "cpu",
    vramReserveMib: 512,
    vramReserveMibWin11: 1280,
    singleStreamOnly: false,
    recommendedForJa: "95B-A7B 16GB Hybrid・マルチモーダル（最大128K）",
    descriptionJa:
      "Strata 0.2.36 NemoChonk-Nano-95B-A7B Compact（35.53 GiB）向けの16GBハイブリッド構成。k5v4 KVキャッシュ（128K）、Fast Partial-MTP（--drafter dmtp5-partial）、およびCPU Vision（--vision-mode cpu、VRAM 0.00 GiB）で省VRAM動作を実現します。",
  }),
});

function resolveOptimizedPreset(presetId) {
  const key = typeof presetId === "string" ? presetId.trim() : "";
  if (!key || !Object.prototype.hasOwnProperty.call(RX7800XT_OPTIMIZED_PRESETS, key)) {
    throw new RangeError(
      `Unknown RX 7800 XT optimized preset '${presetId}' (expected one of: ${Object.keys(RX7800XT_OPTIMIZED_PRESETS).join(", ")})`
    );
  }
  return RX7800XT_OPTIMIZED_PRESETS[key];
}

export function applyOptimizedPreset(currentConfig, presetId) {
  const preset = resolveOptimizedPreset(presetId);
  const base =
    currentConfig && typeof currentConfig === "object" && !Array.isArray(currentConfig)
      ? currentConfig
      : {};
  const isWin11 = base.osProfile === "windows_11_wddm";
  const vramReserveMib = isWin11 ? preset.vramReserveMibWin11 : preset.vramReserveMib;
  const prevEnv =
    base.env && typeof base.env === "object" && !Array.isArray(base.env) ? base.env : {};

  return {
    ...base,
    optimizedPresetId: preset.id,
    kvFormat: preset.kvFormat,
    maxContext: preset.maxContext,
    nCtx: preset.maxContext,
    pleIo: preset.pleIo,
    maxRunningShallow: preset.maxRunningShallow,
    maxRunningDeep64k: preset.maxRunningDeep64k,
    maxRunningUltra: preset.maxRunningUltra,
    drafter: preset.drafter,
    ...(preset.visionMode ? { visionMode: preset.visionMode } : {}),
    vramReserveMib,
    singleStreamOnly: preset.singleStreamOnly,
    env: {
      ...prevEnv,
      STRATA_NO_ARENA_THP: "1",
      STRATA_KV_FP8: "0",
    },
  };
}

export function getPresetLaunchArgs(presetId, paths = {}) {
  const preset = resolveOptimizedPreset(presetId);
  const opts = paths && typeof paths === "object" && !Array.isArray(paths) ? paths : {};
  const isWin11 = opts.osProfile === "windows_11_wddm";
  const vramReserveMib = isWin11 ? preset.vramReserveMibWin11 : preset.vramReserveMib;
  const visionMode =
    typeof opts.visionMode === "string" && opts.visionMode.trim()
      ? opts.visionMode.trim()
      : preset.visionMode;
  const args = [];

  if (typeof opts.mixPath === "string" && opts.mixPath.trim()) {
    args.push("--mix", opts.mixPath.trim());
  } else if (typeof opts.modelPath === "string" && opts.modelPath.trim()) {
    const cleanModel = opts.modelPath.trim();
    args.push(/\.mix1?$/i.test(cleanModel) ? "--mix" : "--model", cleanModel);
  }

  if (typeof opts.plePath === "string" && opts.plePath.trim()) {
    args.push("--ple", opts.plePath.trim());
  }

  args.push(
    "--ple-io",
    preset.pleIo,
    "--kv",
    preset.kvFormat,
    "--max-ctx",
    String(preset.maxContext),
    "--vram-reserve-mib",
    String(vramReserveMib),
    "--max-running-shallow",
    String(preset.maxRunningShallow),
    "--max-running-deep-64k",
    String(preset.maxRunningDeep64k),
    "--drafter",
    preset.drafter
  );

  if (typeof visionMode === "string" && visionMode.trim()) {
    args.push("--vision-mode", visionMode.trim());
  }

  if (Array.isArray(opts.loras) && opts.loras.length > 0) {
    args.push(...formatDesktopMixCliFlags(opts.loras));
  }

  if (opts.serve !== false) {
    args.push("--serve");
  }

  return args;
}

