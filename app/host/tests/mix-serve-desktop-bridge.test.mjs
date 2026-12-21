import test from "node:test";
import assert from "node:assert/strict";

import {
  DESKTOP_LORA_MERGE_METHODS,
  DESKTOP_LORA_OUT_DTYPES,
  DESKTOP_LORA_PRESETS,
  DESKTOP_LORA_STACK_PRESETS,
  DESKTOP_LORA_TASK_ROUTES,
  RX7800XT_OPTIMIZED_PRESETS,
  applyOptimizedPreset,
  buildAutoTuneSuperLoraCliCommand,
  buildDesktopMixRuntimeConfig,
  buildLoraMergeCliCommand,
  buildSuperLoraCliCommand,
  buildVerifySuperLoraCliCommand,
  buildLoraRouteApiRequest,
  buildLoraScaleApiRequest,
  computeDesktopLoraSynergyScore,
  clampTemperature,
  clampThinkBudget,
  clearLastLoadedModel,
  computeDesktopMixVramBudget,
  detectDoubleUncensoringConflict,
  estimateDesktopLorasVramMib,
  extendThinkingBudget,
  clampLoraScale,
  formatDesktopMixCliFlags,
  formatDesktopMixLorasEnv,
  formatThinkingSpeedSummary,
  getPresetLaunchArgs,
  normalizeDesktopMixLoras,
  loadDesktopMixUiPrefs,
  loadLastLoadedModel,
  saveDesktopMixUiPrefs,
  saveLastLoadedModel,
  selectDesktopKvFormat,
  validateDesktopMixLoras,
} from "../src/lib/mixServeDesktopBridge.mjs";

function makeMockStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(k, String(v));
    },
    removeItem(k) {
      map.delete(k);
    },
  };
}

test("selectDesktopKvFormat rejects fp8 and auto-switches by context length", () => {
  assert.throws(() => selectDesktopKvFormat(32768, "fp8"), /forbidden/i);
  assert.equal(selectDesktopKvFormat(32768, "auto"), "fp16");
  assert.equal(selectDesktopKvFormat(98304, "auto"), "int8");
  assert.equal(selectDesktopKvFormat(196608, "auto"), "k8v4");
  assert.equal(selectDesktopKvFormat(262144, "auto"), "k8v4");
});

test("computeDesktopMixVramBudget caps 192K on display and 256K on headless within 512 MiB safety margin", () => {
  const display192k = computeDesktopMixVramBudget({
    nCtx: 196608,
    kvFormat: "k8v4",
    osProfile: "ubuntu_2404_display",
    requestedChunk: 2048,
  });
  assert.ok(display192k.prefillChunk < 2048);
  assert.equal(display192k.fitsWithMargin, true);
  assert.ok(display192k.estimatedPeakMib <= 15360 - 512);
  assert.equal(display192k.loraVramMib, 0);

  // With accurate 12.437 GiB mix-s base weights, 256K k8v4 exceeds display 14848 MiB safe ceiling
  // and fits within the 512 MiB margin on headless (15360 MiB safe ceiling) at chunk=256.
  const display256k = computeDesktopMixVramBudget({
    nCtx: 262144,
    kvFormat: "k8v4",
    osProfile: "ubuntu_2404_display",
    requestedChunk: 2048,
  });
  assert.equal(display256k.prefillChunk, 256);
  assert.equal(display256k.fitsWithMargin, false);

  const headless256k = computeDesktopMixVramBudget({
    nCtx: 262144,
    kvFormat: "k8v4",
    osProfile: "ubuntu_2404_headless",
    requestedChunk: 2048,
  });
  assert.equal(headless256k.prefillChunk, 256);
  assert.equal(headless256k.fitsWithMargin, true);
  assert.ok(headless256k.estimatedPeakMib <= 15872 - 512);
});

test("buildDesktopMixRuntimeConfig enforces Dual-OS separation, 0-SSD, and MTP rejection sampling", () => {
  const linuxChat = buildDesktopMixRuntimeConfig({
    presetId: "chat",
    osProfile: "ubuntu_2404_display",
  });
  assert.equal(linuxChat.thinkBudget, 768);
  assert.equal(linuxChat.env.STRATA_THINK_DEFAULT_BUDGET, "768");
  assert.equal(linuxChat.env.STRATA_HIP_GRAPH, "1");
  assert.equal(linuxChat.env.STRATA_SPEC_PROB, "1");
  assert.equal(linuxChat.env.STRATA_HC_Q8, "0");
  assert.equal(linuxChat.env.STRATA_KV_FP8, "0");
  assert.deepEqual(linuxChat.unsetEnv, ["STRATA_DRIVE_TEMP"]);

  const winCode = buildDesktopMixRuntimeConfig({
    presetId: "code",
    osProfile: "windows_11_wddm",
  });
  assert.equal(winCode.thinkBudget, 1536);
  assert.equal(winCode.env.STRATA_HIP_SAFE_CAP_MIB, "14848");
  assert.equal(winCode.env.STRATA_HIP_GRAPH, "0");
});

test("slider clamping and 1-click extendThinkingBudget stay within safe bounds", () => {
  assert.equal(clampThinkBudget(100), 256);
  assert.equal(clampThinkBudget(770), 768);
  assert.equal(clampThinkBudget(9999), 4096);

  assert.equal(clampTemperature(-1), 0);
  assert.equal(clampTemperature(0.62), 0.6);
  assert.equal(clampTemperature(2.5), 1.2);

  assert.equal(extendThinkingBudget(768, "step"), 1280);
  assert.equal(extendThinkingBudget(768, "double"), 1536);
  assert.equal(extendThinkingBudget(3840, "step"), 4096);
  assert.equal(extendThinkingBudget(2560, "double"), 4096);
});

test("last-loaded model persistence saves, restores, and clears cleanly", () => {
  const storage = makeMockStorage();
  assert.equal(loadLastLoadedModel(storage), null);

  const saved = saveLastLoadedModel(
    {
      path: "/mnt/k/Models/Qwen4-35B-A3B-mix-s.mix",
      plePath: "/mnt/k/Models/Qwen4-35B-A3B-PLE-Q5_1.gguf",
      format: "mix",
    },
    storage
  );
  assert.ok(saved);
  assert.equal(saved.name, "Qwen4-35B-A3B-mix-s.mix");

  const restored = loadLastLoadedModel(storage);
  assert.equal(restored.path, "/mnt/k/Models/Qwen4-35B-A3B-mix-s.mix");
  assert.equal(restored.plePath, "/mnt/k/Models/Qwen4-35B-A3B-PLE-Q5_1.gguf");
  assert.equal(restored.format, "mix");

  clearLastLoadedModel(storage);
  assert.equal(loadLastLoadedModel(storage), null);
});

test("desktop UI prefs persist alwaysShowMixBar and slider values", () => {
  const storage = makeMockStorage();
  const initial = loadDesktopMixUiPrefs(storage);
  assert.equal(initial.alwaysShowMixBar, false);
  assert.equal(initial.presetId, "chat");

  saveDesktopMixUiPrefs(
    {
      alwaysShowMixBar: true,
      presetId: "code",
      thinkBudget: 1536,
      temperature: 0.25,
      kvFormat: "int8",
    },
    storage
  );

  const loaded = loadDesktopMixUiPrefs(storage);
  assert.equal(loaded.alwaysShowMixBar, true);
  assert.equal(loaded.presetId, "code");
  assert.equal(loaded.thinkBudget, 1536);
  assert.equal(loaded.temperature, 0.25);
  assert.equal(loaded.kvFormat, "int8");
});

test("formatThinkingSpeedSummary formats token count, elapsed time, and live speeds", () => {
  const res = formatThinkingSpeedSummary({
    thinkingTokens: 642,
    elapsedMs: 4820,
    prefillTokS: 1788.6,
    decodeTokS: 136.15,
    truncated: true,
  });
  assert.match(res.headerLabelJa, /642 tok/);
  assert.match(res.headerLabelJa, /上限到達/);
  assert.equal(res.speedBadge, "PP 1789 / TG 136.2 tok/s");
  assert.equal(res.isTruncated, true);
});

test("multi-LoRA stack normalization, env serialization, and persistence work cleanly", () => {
  const storage = makeMockStorage();
  assert.equal(clampLoraScale(-0.5), 0);
  assert.equal(clampLoraScale(0.82), 0.8);
  assert.equal(clampLoraScale(3.5), 2);

  const loras = [
    { path: "/models/os-ja.gguf", scale: 1.0, enabled: true },
    { path: "/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", scale: 0.85, enabled: true },
    { path: "/models/off.gguf", scale: 0.5, enabled: false },
  ];
  assert.equal(
    formatDesktopMixLorasEnv(loras),
    "/models/os-ja.gguf@1;/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.85"
  );

  // Default OFF when no LoRAs passed
  const baseCfg = buildDesktopMixRuntimeConfig({ presetId: "chat" });
  assert.equal(baseCfg.env.STRATA_MIX_LORAS, undefined);
  assert.equal(baseCfg.loras.length, 0);
  assert.equal(baseCfg.budget.loraVramMib, 0);
  assert.doesNotMatch(baseCfg.summaryBadgeJa, /LoRA:/);

  // Active stacked LoRAs emit STRATA_MIX_LORAS, badge count, and VRAM estimate
  const stackedCfg = buildDesktopMixRuntimeConfig({ presetId: "code", loras });
  assert.equal(
    stackedCfg.env.STRATA_MIX_LORAS,
    "/models/os-ja.gguf@1;/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.85"
  );
  assert.equal(stackedCfg.loras.length, 2);
  assert.equal(stackedCfg.budget.loraVramMib, 112); // 64 (default) + 48 (omp-v3)
  assert.match(stackedCfg.summaryBadgeJa, /LoRA:2/);

  // Persisted through UI prefs
  saveDesktopMixUiPrefs({ presetId: "code", loras }, storage);
  const restored = loadDesktopMixUiPrefs(storage);
  assert.equal(restored.loras.length, 3);
  assert.equal(normalizeDesktopMixLoras(restored.loras)[1].scale, 0.85);
});

test("DESKTOP_LORA_PRESETS exposes frozen quick-add templates", () => {
  assert.equal(Object.isFrozen(DESKTOP_LORA_PRESETS), true);
  assert.equal(Object.isFrozen(DESKTOP_LORA_PRESETS.japanese_fix), true);
  assert.equal(Object.isFrozen(DESKTOP_LORA_PRESETS.omp_v3), true);

  assert.deepEqual(DESKTOP_LORA_PRESETS.japanese_fix, {
    id: "japanese_fix",
    labelJa: "日本語Fix LoRA",
    defaultFilename: "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
    scale: 1.0,
    estimatedVramMib: 240,
  });
  assert.deepEqual(DESKTOP_LORA_PRESETS.omp_v3, {
    id: "omp_v3",
    labelJa: "omp-v3 LoRA",
    defaultFilename: "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
    scale: 1.0,
    estimatedVramMib: 48,
  });
});

test("estimateDesktopLorasVramMib sums active LoRAs with explicit overrides and heuristics", () => {
  assert.equal(estimateDesktopLorasVramMib([]), 0);
  assert.equal(estimateDesktopLorasVramMib(null), 0);

  // Inactive rows (disabled, empty path, scale === 0) contribute 0
  assert.equal(
    estimateDesktopLorasVramMib([
      { path: "/models/a.gguf", scale: 1.0, enabled: false },
      { path: "", scale: 1.0, enabled: true },
      { path: "/models/b.gguf", scale: 0, enabled: true },
    ]),
    0
  );

  // Explicit estimatedVramMib takes precedence over filename heuristic
  assert.equal(
    estimateDesktopLorasVramMib([
      { path: "/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", scale: 1.0, enabled: true, estimatedVramMib: 128 },
    ]),
    128
  );

  // Filename heuristics: omp-v3 -> 48, japanese-fix/heretic -> 240, else -> 64
  assert.equal(
    estimateDesktopLorasVramMib([
      { path: "/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", scale: 1.0, enabled: true },
      { path: "/models/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", scale: 1.0, enabled: true },
      { path: "/models/custom-heretic-v1.lhl", scale: 0.75, enabled: true },
      { path: "/models/other-adapter.gguf", scale: 0.5, enabled: true },
    ]),
    48 + 240 + 240 + 64
  );
});

test("validateDesktopMixLoras catches unsupported extensions, empty enabled paths, and duplicates", () => {
  assert.deepEqual(validateDesktopMixLoras([]), { valid: true, warnings: [] });

  const validStack = validateDesktopMixLoras([
    { path: "/models/a.gguf", scale: 1.0, enabled: true },
    { path: "/models/b.LHL", scale: 0.8, enabled: true },
    { path: "", scale: 1.0, enabled: false },
  ]);
  assert.equal(validStack.valid, true);
  assert.deepEqual(validStack.warnings, []);

  const invalidStack = validateDesktopMixLoras([
    { path: "", scale: 1.0, enabled: true },
    { path: "/models/bad.safetensors", scale: 1.0, enabled: true },
    { path: "C:\\Models\\dup.gguf", scale: 1.0, enabled: true },
    { path: "c:/models/dup.gguf", scale: 0.5, enabled: true },
  ]);
  assert.equal(invalidStack.valid, false);
  assert.equal(invalidStack.warnings.length, 3);
  assert.match(invalidStack.warnings[0], /empty/i);
  assert.match(invalidStack.warnings[1], /unsupported extension/i);
  assert.match(invalidStack.warnings[2], /duplicate/i);
});

test("computeDesktopMixVramBudget and buildDesktopMixRuntimeConfig incorporate loraVramMib", () => {
  const base = computeDesktopMixVramBudget({
    nCtx: 32768,
    kvFormat: "fp16",
    osProfile: "ubuntu_2404_display",
  });
  const withLora = computeDesktopMixVramBudget({
    nCtx: 32768,
    kvFormat: "fp16",
    osProfile: "ubuntu_2404_display",
    loraVramMib: 288,
  });
  assert.equal(base.loraVramMib, 0);
  assert.equal(withLora.loraVramMib, 288);
  assert.equal(Number((withLora.residentMib - base.residentMib).toFixed(2)), 288);

  const cfgNoLora = buildDesktopMixRuntimeConfig({
    presetId: "chat",
    osProfile: "ubuntu_2404_display",
  });
  const cfgWithPresets = buildDesktopMixRuntimeConfig({
    presetId: "chat",
    osProfile: "ubuntu_2404_display",
    loras: [
      {
        path: `/models/${DESKTOP_LORA_PRESETS.japanese_fix.defaultFilename}`,
        scale: DESKTOP_LORA_PRESETS.japanese_fix.scale,
        enabled: true,
        estimatedVramMib: DESKTOP_LORA_PRESETS.japanese_fix.estimatedVramMib,
      },
      {
        path: `/models/${DESKTOP_LORA_PRESETS.omp_v3.defaultFilename}`,
        scale: DESKTOP_LORA_PRESETS.omp_v3.scale,
        enabled: true,
        estimatedVramMib: DESKTOP_LORA_PRESETS.omp_v3.estimatedVramMib,
      },
    ],
  });
  assert.equal(cfgNoLora.budget.loraVramMib, 0);
  assert.equal(cfgWithPresets.budget.loraVramMib, 288);
  assert.equal(
    Number((cfgWithPresets.budget.residentMib - cfgNoLora.budget.residentMib).toFixed(2)),
    288
  );
});

test("DESKTOP_LORA_STACK_PRESETS exposes frozen recommended multi-LoRA stack presets", () => {
  assert.equal(Object.isFrozen(DESKTOP_LORA_STACK_PRESETS), true);
  const preset = DESKTOP_LORA_STACK_PRESETS.ja_fix_plus_omp_v3;
  assert.ok(preset);
  assert.equal(Object.isFrozen(preset), true);
  assert.equal(Object.isFrozen(preset.entries), true);
  assert.equal(Object.isFrozen(preset.entries[0]), true);
  assert.equal(Object.isFrozen(preset.entries[1]), true);

  assert.equal(preset.id, "ja_fix_plus_omp_v3");
  assert.equal(preset.labelJa, "日本語Fix + omp-v3 おすすめセット");
  assert.equal(typeof preset.descriptionJa, "string");
  assert.ok(preset.descriptionJa.length > 0);
  assert.equal(preset.estimatedVramMib, 288);
  assert.deepEqual(preset.entries, [
    {
      path: DESKTOP_LORA_PRESETS.japanese_fix.defaultFilename,
      scale: 1.0,
      enabled: true,
      label: DESKTOP_LORA_PRESETS.japanese_fix.labelJa,
      estimatedVramMib: 240,
    },
    {
      path: DESKTOP_LORA_PRESETS.omp_v3.defaultFilename,
      scale: 1.0,
      enabled: true,
      label: DESKTOP_LORA_PRESETS.omp_v3.labelJa,
      estimatedVramMib: 48,
    },
  ]);
  assert.equal(estimateDesktopLorasVramMib(preset.entries), preset.estimatedVramMib);
  assert.equal(validateDesktopMixLoras(preset.entries).valid, true);
});

test("formatDesktopMixCliFlags emits --lora and --lora-scaled flags for active normalized LoRAs", () => {
  assert.deepEqual(formatDesktopMixCliFlags(), []);
  assert.deepEqual(formatDesktopMixCliFlags([]), []);
  assert.deepEqual(formatDesktopMixCliFlags(null), []);
  assert.deepEqual(
    formatDesktopMixCliFlags([
      { path: "/models/disabled.gguf", scale: 1.0, enabled: false },
      { path: "   ", scale: 1.0, enabled: true },
    ]),
    []
  );

  assert.deepEqual(
    formatDesktopMixCliFlags([
      { path: " /models/ja-fix.gguf ", scale: 1.0, enabled: true },
      { path: "/models/omp-v3.gguf", scale: 0.85, enabled: true },
      { path: "/models/off.gguf", scale: 0.5, enabled: false },
      { path: "/models/clamped.gguf", scale: 3.0, enabled: true },
      { path: "/models/zero.gguf", scale: 0, enabled: true },
    ]),
    [
      "--lora",
      "/models/ja-fix.gguf",
      "--lora-scaled",
      "/models/omp-v3.gguf",
      "0.85",
      "--lora-scaled",
      "/models/clamped.gguf",
      "2",
      "--lora-scaled",
      "/models/zero.gguf",
      "0",
    ]
  );

  // Stack preset integrates directly with CLI flag formatting
  assert.deepEqual(
    formatDesktopMixCliFlags(DESKTOP_LORA_STACK_PRESETS.ja_fix_plus_omp_v3.entries),
    [
      "--lora",
      DESKTOP_LORA_PRESETS.japanese_fix.defaultFilename,
      "--lora",
      DESKTOP_LORA_PRESETS.omp_v3.defaultFilename,
    ]
  );
});

test("buildLoraScaleApiRequest validates index and clamps scale", () => {
  assert.deepEqual(buildLoraScaleApiRequest(0, 1.0), {
    method: "POST",
    path: "/v1/loras/scale",
    body: { index: 0, scale: 1 },
  });
  assert.deepEqual(buildLoraScaleApiRequest(2, 0.82), {
    method: "POST",
    path: "/v1/loras/scale",
    body: { index: 2, scale: 0.8 },
  });
  assert.deepEqual(buildLoraScaleApiRequest(1, -0.5), {
    method: "POST",
    path: "/v1/loras/scale",
    body: { index: 1, scale: 0 },
  });
  assert.deepEqual(buildLoraScaleApiRequest(3, 4.2), {
    method: "POST",
    path: "/v1/loras/scale",
    body: { index: 3, scale: 2 },
  });
  assert.deepEqual(buildLoraScaleApiRequest(0, NaN), {
    method: "POST",
    path: "/v1/loras/scale",
    body: { index: 0, scale: 1 },
  });

  for (const invalidIndex of [-1, -100, 0.5, 1.25, NaN, Infinity, -Infinity, "0", null, undefined]) {
    assert.throws(() => buildLoraScaleApiRequest(invalidIndex, 1.0), RangeError);
  }
});

test("DESKTOP_LORA_PRESETS includes all 12 frozen LoRA presets with expected metadata", () => {
  const expected = {
    japanese_fix: {
      id: "japanese_fix",
      labelJa: "日本語Fix LoRA",
      defaultFilename: "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
      scale: 1.0,
      estimatedVramMib: 240,
    },
    japanese_fix_lite: {
      id: "japanese_fix_lite",
      labelJa: "日本語Fix 軽量版 LoRA",
      defaultFilename: "Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf",
      scale: 1.0,
      estimatedVramMib: 32,
    },
    omp_v3: {
      id: "omp_v3",
      labelJa: "omp-v3 LoRA",
      defaultFilename: "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
      scale: 1.0,
      estimatedVramMib: 48,
    },
    antislop_v2: {
      id: "antislop_v2",
      labelJa: "AntiSlop v2 LoRA",
      defaultFilename: "Qwen4-35B-A3B-AntiSlop-v2.gguf",
      scale: 1.0,
      estimatedVramMib: 26,
    },
    swiftfly_2_0: {
      id: "swiftfly_2_0",
      labelJa: "Swiftfly 2.0 LoRA",
      defaultFilename: "Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
      scale: 0.7,
      estimatedVramMib: 43,
    },
    stem_rft_v4: {
      id: "stem_rft_v4",
      labelJa: "STEM RFT v4 LoRA",
      defaultFilename: "qwen4_stem_rft_v4.gguf",
      scale: 0.5,
      estimatedVramMib: 2,
    },
    cot_compress_rft: {
      id: "cot_compress_rft",
      labelJa: "CoT圧縮 RFT LoRA",
      defaultFilename: "qwen4_cot_compress_rft.gguf",
      scale: 0.8,
      estimatedVramMib: 2,
    },
    pi_coding_070: {
      id: "pi_coding_070",
      labelJa: "Pi Coding LoRA",
      defaultFilename: "Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
      scale: 0.5,
      estimatedVramMib: 48,
    },
    uncensored_r2: {
      id: "uncensored_r2",
      labelJa: "Uncensored r2 LoRA",
      defaultFilename: "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
      scale: 0.35,
      estimatedVramMib: 138,
    },
    heretic_v3: {
      id: "heretic_v3",
      labelJa: "Uncensored Heretic v3 LoRA",
      defaultFilename: "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf",
      scale: 1.0,
      estimatedVramMib: 190.4,
    },
    cyber_uncensored: {
      id: "cyber_uncensored",
      labelJa: "Cyber Uncensored LoRA",
      defaultFilename: "Qwen4-35B-A3B-Cyber-LoRA.gguf",
      scale: 1.0,
      estimatedVramMib: 69.94,
    },
    uncensored_repair: {
      id: "uncensored_repair",
      labelJa: "Uncensored Repair LoRA",
      defaultFilename: "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
      scale: 1.0,
      estimatedVramMib: 53.07,
    },
  };

  assert.deepEqual(Object.keys(DESKTOP_LORA_PRESETS), Object.keys(expected));
  for (const [key, spec] of Object.entries(expected)) {
    assert.equal(Object.isFrozen(DESKTOP_LORA_PRESETS[key]), true);
    assert.deepEqual(DESKTOP_LORA_PRESETS[key], spec);
    // Filename heuristic alone matches preset estimatedVramMib
    assert.equal(
      estimateDesktopLorasVramMib([{ path: `/models/${spec.defaultFilename}`, scale: spec.scale, enabled: true }]),
      spec.estimatedVramMib
    );
  }
});

test("DESKTOP_LORA_STACK_PRESETS exposes 9 frozen stacks (5 existing + 3 Uncensored + 1 Super-LoRA) with consistent VRAM sums", () => {
  const expectedStacks = [
    {
      id: "ja_fix_plus_omp_v3",
      labelJa: "日本語Fix + omp-v3 おすすめセット",
      estimatedVramMib: 288,
      presetKeys: ["japanese_fix", "omp_v3"],
    },
    {
      id: "ja_lite_omp_antislop",
      labelJa: "軽量日本語Fix + omp-v3 + AntiSlop + STEM/CoT（省VRAM 5段）",
      estimatedVramMib: 110,
      presetKeys: ["japanese_fix_lite", "omp_v3", "antislop_v2", "stem_rft_v4", "cot_compress_rft"],
      scaleOverrides: { omp_v3: 0.8 },
    },
    {
      id: "ja_fix_omp_swiftfly_stem",
      labelJa: "日本語Fix + omp-v3 + Swiftfly + STEM RFT（推奨4段）",
      estimatedVramMib: 333,
      presetKeys: ["japanese_fix", "omp_v3", "swiftfly_2_0", "stem_rft_v4"],
    },
    {
      id: "ja_fix_omp_coding_max",
      labelJa: "日本語Fix + omp-v3 + コーディング特化（5段）",
      estimatedVramMib: 381,
      presetKeys: ["japanese_fix", "omp_v3", "swiftfly_2_0", "stem_rft_v4", "pi_coding_070"],
    },
    {
      id: "ja_fix_omp_all_alpha",
      labelJa: "日本語Fix + omp-v3 + 全載せ+α（7段フルスタック）",
      estimatedVramMib: 521,
      presetKeys: [
        "japanese_fix",
        "omp_v3",
        "swiftfly_2_0",
        "stem_rft_v4",
        "cot_compress_rft",
        "pi_coding_070",
        "uncensored_r2",
      ],
    },
    {
      id: "ja_heretic_v3_omp_antislop",
      labelJa: "Flagship JA + Uncensored Heretic v3 + OMP v3 + AntiSlop v2",
      estimatedVramMib: 300.4,
      estimatedQ8_0VramMib: 159.59,
      presetKeys: [
        "japanese_fix_lite",
        "heretic_v3",
        "omp_v3",
        "antislop_v2",
        "stem_rft_v4",
        "cot_compress_rft",
      ],
      scaleOverrides: { omp_v3: 0.8 },
    },
    {
      id: "ja_cyber_coding_uncensored",
      labelJa: "JA + Cyber Uncensored コーディング特化（6段）",
      estimatedVramMib: 242.94,
      estimatedQ8_0VramMib: 129.06,
      presetKeys: [
        "japanese_fix_lite",
        "cyber_uncensored",
        "omp_v3",
        "swiftfly_2_0",
        "pi_coding_070",
        "stem_rft_v4",
      ],
      scaleOverrides: { omp_v3: 0.7, swiftfly_2_0: 0.6 },
    },
    {
      id: "ja_atomic_uncensored_repair",
      labelJa: "JA + Atomic Uncensored + Repair 修復セット（5段）",
      estimatedVramMib: 212.14,
      estimatedQ8_0VramMib: 112.7,
      presetKeys: [
        "japanese_fix_lite",
        "uncensored_r2",
        "uncensored_repair",
        "omp_v3",
        "antislop_v2",
      ],
      scaleOverrides: { uncensored_r2: 1.0, omp_v3: 0.8 },
      vramOverrides: { uncensored_r2: 53.07, uncensored_repair: 53.07 },
      skipPathOnlyEstimate: true,
    },
    {
      id: "all_in_one_super_lora",
      labelJa: "All-in-One Super-LoRA フラッグシップ（9段統合）",
      estimatedVramMib: 394.22,
      estimatedQ8_0VramMib: 209.43,
      presetKeys: [
        "japanese_fix_lite",
        "heretic_v3",
        "uncensored_repair",
        "omp_v3",
        "antislop_v2",
        "swiftfly_2_0",
        "pi_coding_070",
        "stem_rft_v4",
        "cot_compress_rft",
      ],
      scaleOverrides: { omp_v3: 0.8, swiftfly_2_0: 0.6 },
      vramOverrides: { uncensored_repair: 3.82, stem_rft_v4: 1.0 },
      skipPathOnlyEstimate: true,
    },
  ];

  assert.deepEqual(
    Object.keys(DESKTOP_LORA_STACK_PRESETS),
    expectedStacks.map((s) => s.id)
  );

  for (const spec of expectedStacks) {
    const stack = DESKTOP_LORA_STACK_PRESETS[spec.id];
    assert.ok(stack);
    assert.equal(Object.isFrozen(stack), true);
    assert.equal(Object.isFrozen(stack.entries), true);
    assert.equal(stack.id, spec.id);
    assert.equal(stack.labelJa, spec.labelJa);
    assert.equal(typeof stack.descriptionJa, "string");
    assert.ok(stack.descriptionJa.length > 0);
    assert.equal(stack.estimatedVramMib, spec.estimatedVramMib);
    assert.equal(stack.entries.length, spec.presetKeys.length);

    stack.entries.forEach((entry, idx) => {
      assert.equal(Object.isFrozen(entry), true);
      const presetKey = spec.presetKeys[idx];
      const preset = DESKTOP_LORA_PRESETS[presetKey];
      const expectedScale =
        spec.scaleOverrides && Object.prototype.hasOwnProperty.call(spec.scaleOverrides, presetKey)
          ? spec.scaleOverrides[presetKey]
          : preset.scale;
      const expectedVram =
        spec.vramOverrides && Object.prototype.hasOwnProperty.call(spec.vramOverrides, presetKey)
          ? spec.vramOverrides[presetKey]
          : preset.estimatedVramMib;
      assert.deepEqual(entry, {
        path: preset.defaultFilename,
        scale: expectedScale,
        enabled: true,
        label: preset.labelJa,
        estimatedVramMib: expectedVram,
      });
    });

    if (spec.estimatedQ8_0VramMib !== undefined) {
      assert.equal(stack.estimatedQ8_0VramMib, spec.estimatedQ8_0VramMib);
      const synergy = computeDesktopLoraSynergyScore(stack.entries, "ubuntu_2404_display");
      assert.equal(synergy.q8_0VramMib, spec.estimatedQ8_0VramMib);
    }

    assert.equal(estimateDesktopLorasVramMib(stack.entries), spec.estimatedVramMib);
    if (!spec.skipPathOnlyEstimate) {
      // Also verify filename-only estimation (without explicit estimatedVramMib) matches exactly
      const pathOnlyEntries = stack.entries.map(({ path, scale, enabled }) => ({ path, scale, enabled }));
      assert.equal(estimateDesktopLorasVramMib(pathOnlyEntries), spec.estimatedVramMib);
    }
    assert.equal(validateDesktopMixLoras(stack.entries).valid, true);
  }
});

test("estimateDesktopLorasVramMib filename heuristics match mix_serve_adapter.py rules and precedence", () => {
  const cases = [
    // heretic checked BEFORE japanese-fix and uncensored-lora
    ["/models/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 240],
    ["/models/Qwen4-Heretic-Uncensored-LoRA.gguf", 240],
    // japanese-fix (without heretic) -> 32
    ["/models/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf", 32],
    ["/models/custom-japanese-fix-uncensored_lora.gguf", 32],
    // antislop -> 26
    ["/models/Qwen4-35B-A3B-AntiSlop-v2.gguf", 26],
    ["/models/custom-antislop.gguf", 26],
    // omp-v3
    ["/models/Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 48],
    // swiftfly
    ["/models/Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 43],
    // stem_rft / stem-rft / cot_compress / cot-compress
    ["/models/qwen4_stem_rft_v4.gguf", 2],
    ["/models/qwen4-stem-rft-v4.gguf", 2],
    ["/models/qwen4_cot_compress_rft.gguf", 2],
    ["/models/qwen4-cot-compress-rft.gguf", 2],
    // uncensored-lora / uncensored_lora
    ["/models/Qwen4-35B-A3B-Uncensored-LoRA.gguf", 138],
    ["/models/qwen4_uncensored_lora_r2.gguf", 138],
    // pi-lora / pi_lora
    ["/models/Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 48],
    ["/models/qwen4_pi_lora_070.gguf", 48],
    // default fallback
    ["/models/unknown-adapter.gguf", 64],
  ];

  for (const [path, expectedMib] of cases) {
    assert.equal(
      estimateDesktopLorasVramMib([{ path, scale: 1.0, enabled: true }]),
      expectedMib,
      `Expected ${expectedMib} MiB for ${path}`
    );
  }
});

test("formatDesktopMixCliFlags formats scaled entries from new stack presets", () => {
  assert.deepEqual(
    formatDesktopMixCliFlags(DESKTOP_LORA_STACK_PRESETS.ja_fix_omp_swiftfly_stem.entries),
    [
      "--lora",
      DESKTOP_LORA_PRESETS.japanese_fix.defaultFilename,
      "--lora",
      DESKTOP_LORA_PRESETS.omp_v3.defaultFilename,
      "--lora-scaled",
      DESKTOP_LORA_PRESETS.swiftfly_2_0.defaultFilename,
      "0.7",
      "--lora-scaled",
      DESKTOP_LORA_PRESETS.stem_rft_v4.defaultFilename,
      "0.5",
    ]
  );
});

test("DESKTOP_LORA_TASK_ROUTES exposes frozen route profiles matching TASK_LORA_ROUTE_PROFILES and buildLoraRouteApiRequest handles hasImages", () => {
  assert.equal(Object.isFrozen(DESKTOP_LORA_TASK_ROUTES), true);
  assert.deepEqual(Object.keys(DESKTOP_LORA_TASK_ROUTES), [
    "vision",
    "coding",
    "math_stem",
    "japanese_chat",
    "uncensored_creative",
    "fast_reasoning",
    "full_synergy",
  ]);
  for (const route of Object.values(DESKTOP_LORA_TASK_ROUTES)) {
    assert.equal(Object.isFrozen(route), true);
    assert.equal(Object.isFrozen(route.scales), true);
    assert.equal(Object.isFrozen(route.entries), true);
    assert.equal(validateDesktopMixLoras(route.entries).valid, true);
  }

  const codeReq = buildLoraRouteApiRequest("coding", false);
  assert.equal(codeReq.method, "POST");
  assert.equal(codeReq.path, "/v1/loras/route");
  assert.equal(codeReq.body.task_intent, "coding");
  assert.equal(codeReq.body.has_images, false);
  assert.equal(codeReq.body.recommended_method, "orthogonal");
  assert.equal(codeReq.body.scales.pi_lora, 0.8);
  assert.equal(codeReq.body.scales.japanese_fix, 1.0);
  assert.ok(codeReq.body.loras.length === 9);

  // hasImages=true always routes to vision-safe profile
  const visionReq = buildLoraRouteApiRequest("coding", true);
  assert.equal(visionReq.body.task_intent, "vision");
  assert.equal(visionReq.body.has_images, true);
  assert.equal(visionReq.body.scales.uncensored, 0.0);
  assert.equal(visionReq.body.scales.pi_lora, 0.0);

  // Unknown intent falls back to full_synergy
  const fallbackReq = buildLoraRouteApiRequest("unknown_task", false);
  assert.equal(fallbackReq.body.task_intent, "full_synergy");
});

test("computeDesktopLoraSynergyScore scores VRAM headroom, multiplicative index, and recommends merge strategy", () => {
  const empty = computeDesktopLoraSynergyScore([], "ubuntu_2404_display");
  assert.equal(empty.activeCount, 0);
  assert.equal(empty.synergyScore, 1);
  assert.equal(empty.multiplicativeSynergyIndex, 1.0);
  assert.equal(empty.fusedKernelGain, 1.0);
  assert.equal(empty.fitsVram, true);
  assert.equal(empty.recommendedMethod, "additive");

  const twoGood = computeDesktopLoraSynergyScore(
    DESKTOP_LORA_STACK_PRESETS.ja_fix_plus_omp_v3.entries,
    "ubuntu_2404_display"
  );
  assert.equal(twoGood.activeCount, 2);
  assert.equal(twoGood.loraVramMib, 288);
  assert.equal(twoGood.q8_0VramMib, 153);
  assert.equal(twoGood.q8_0SavingsPct, 46.88);
  assert.equal(twoGood.fusedKernelGain, 1.08);
  // (1 + 0.15*1.0) * (1 + 0.15*1.0) * (1 + 0.05*1) = 1.15 * 1.15 * 1.05 = 1.388625 -> 1.3886
  assert.equal(twoGood.multiplicativeSynergyIndex, 1.3886);
  assert.equal(twoGood.fitsVram, true);
  assert.equal(twoGood.recommendedMethod, "orthogonal");
  assert.equal(twoGood.recommendedOutDtype, "q8_0");
  assert.ok(twoGood.synergyScore > 0.8 && twoGood.synergyScore < 1.0);

  // Conflict warning when japanese_fix + uncensored_r2 are stacked
  const fullStack = computeDesktopLoraSynergyScore(
    DESKTOP_LORA_STACK_PRESETS.ja_fix_omp_all_alpha.entries,
    "windows_11_wddm"
  );
  assert.equal(fullStack.activeCount, 7);
  assert.equal(fullStack.recommendedMethod, "ties");
  assert.equal(fullStack.recommendedOutDtype, "q8_0");
  assert.ok(fullStack.warnings.length >= 2);
  assert.ok(fullStack.synergyScore < twoGood.synergyScore);

  // Low-VRAM 5-stage stack (ja_lite_omp_antislop) stays at 110 MiB and recommends f16
  const liteFive = computeDesktopLoraSynergyScore(
    DESKTOP_LORA_STACK_PRESETS.ja_lite_omp_antislop.entries,
    "ubuntu_2404_display"
  );
  assert.equal(liteFive.activeCount, 5);
  assert.equal(liteFive.loraVramMib, 110);
  assert.equal(liteFive.q8_0VramMib, 58.44);
  assert.equal(liteFive.fitsVram, true);
  assert.equal(liteFive.recommendedOutDtype, "f16");
});

test("buildLoraMergeCliCommand builds scripts/mix_lora_merge.py commands for ties, dare, orthogonal, and q8_0", () => {
  assert.deepEqual(DESKTOP_LORA_MERGE_METHODS, ["additive", "ties", "dare", "orthogonal", "knots"]);
  assert.deepEqual(DESKTOP_LORA_OUT_DTYPES, ["f16", "q8_0"]);

  const loras = [
    { path: "/models/ja.gguf", scale: 1.0, enabled: true },
    { path: "/models/omp.gguf", scale: 0.8, enabled: true },
    { path: "/models/disabled.gguf", scale: 0.5, enabled: false },
  ];

  const orthCmd = buildLoraMergeCliCommand(loras, {
    method: "orthogonal",
    outPath: "/models/merged_orth_q8.gguf",
    outDtype: "q8_0",
    svdEnergy: 0.99,
  });
  assert.deepEqual(orthCmd.argv, [
    "python3",
    "scripts/mix_lora_merge.py",
    "merge",
    "/models/ja.gguf@1",
    "/models/omp.gguf@0.8",
    "-o",
    "/models/merged_orth_q8.gguf",
    "--method",
    "orthogonal",
    "--out-dtype",
    "q8_0",
    "--svd-energy",
    "0.99",
  ]);
  assert.match(orthCmd.command, /--method orthogonal/);
  assert.match(orthCmd.command, /--out-dtype q8_0/);
  assert.match(orthCmd.command, /--svd-energy 0\.99/);

  const tiesCmd = buildLoraMergeCliCommand(loras, { method: "ties", outPath: "out.gguf" });
  assert.equal(tiesCmd.method, "ties");
  assert.equal(tiesCmd.outDtype, "f16");

  const dareCmd = buildLoraMergeCliCommand(loras, { method: "dare", outDtype: "q8_0" });
  assert.equal(dareCmd.method, "dare");
  assert.equal(dareCmd.outDtype, "q8_0");

  assert.throws(() => buildLoraMergeCliCommand([loras[0]], { method: "orthogonal" }), RangeError);
  assert.throws(() => buildLoraMergeCliCommand(loras, { method: "invalid" }), RangeError);
  assert.throws(() => buildLoraMergeCliCommand(loras, { outDtype: "bf16" }), RangeError);
  assert.throws(() => buildLoraMergeCliCommand(loras, { svdEnergy: 1.5 }), RangeError);
});

test("desktop UI prefs persist loraAutoRoute (default false) and loraMergeMethod (default orthogonal)", () => {
  const storage = makeMockStorage();
  const initial = loadDesktopMixUiPrefs(storage);
  assert.equal(initial.loraAutoRoute, false);
  assert.equal(initial.loraMergeMethod, "orthogonal");

  saveDesktopMixUiPrefs(
    {
      presetId: "code",
      loraAutoRoute: true,
      loraMergeMethod: "ties",
    },
    storage
  );
  const restored = loadDesktopMixUiPrefs(storage);
  assert.equal(restored.loraAutoRoute, true);
  assert.equal(restored.loraMergeMethod, "ties");

  // Invalid loraMergeMethod falls back cleanly to "orthogonal"
  saveDesktopMixUiPrefs({ loraMergeMethod: "unknown_method" }, storage);
  const fallback = loadDesktopMixUiPrefs(storage);
  assert.equal(fallback.loraAutoRoute, false);
  assert.equal(fallback.loraMergeMethod, "orthogonal");
});

test("DESKTOP_LORA_TASK_ROUTES maintains exact heretic_v3 and cyber_uncensored parity across all 7 routes", () => {
  const expectedUncensoredRoutes = {
    vision: { heretic_v3: 0.5, cyber_uncensored: 0.0 },
    coding: { heretic_v3: 0.0, cyber_uncensored: 1.0 },
    math_stem: { heretic_v3: 0.5, cyber_uncensored: 0.0 },
    japanese_chat: { heretic_v3: 1.0, cyber_uncensored: 0.0 },
    uncensored_creative: { heretic_v3: 1.0, cyber_uncensored: 0.0 },
    fast_reasoning: { heretic_v3: 0.8, cyber_uncensored: 0.0 },
    full_synergy: { heretic_v3: 1.0, cyber_uncensored: 0.0 },
  };

  for (const [routeId, expected] of Object.entries(expectedUncensoredRoutes)) {
    const route = DESKTOP_LORA_TASK_ROUTES[routeId];
    assert.ok(route, `Missing route ${routeId}`);
    assert.equal(route.scales.heretic_v3, expected.heretic_v3, `${routeId}.heretic_v3`);
    assert.equal(route.scales.cyber_uncensored, expected.cyber_uncensored, `${routeId}.cyber_uncensored`);

    const req = buildLoraRouteApiRequest(routeId, routeId === "vision");
    assert.equal(req.body.scales.heretic_v3, expected.heretic_v3);
    assert.equal(req.body.scales.cyber_uncensored, expected.cyber_uncensored);
  }
});

test("detectDoubleUncensoringConflict flags >=2 uncensoring adapters at scale > 0.5 while excluding repair-lora", () => {
  // Empty / single adapter -> no conflict
  assert.equal(detectDoubleUncensoringConflict([]).hasConflict, false);
  assert.equal(
    detectDoubleUncensoringConflict([
      { path: "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", scale: 1.0, enabled: true },
    ]).hasConflict,
    false
  );

  // All 3 new Uncensored presets are conflict-free (ja_atomic_uncensored_repair excludes repair-lora)
  assert.equal(
    detectDoubleUncensoringConflict(DESKTOP_LORA_STACK_PRESETS.ja_heretic_v3_omp_antislop.entries).hasConflict,
    false
  );
  assert.equal(
    detectDoubleUncensoringConflict(DESKTOP_LORA_STACK_PRESETS.ja_cyber_coding_uncensored.entries).hasConflict,
    false
  );
  assert.equal(
    detectDoubleUncensoringConflict(DESKTOP_LORA_STACK_PRESETS.ja_atomic_uncensored_repair.entries).hasConflict,
    false
  );
  assert.equal(
    detectDoubleUncensoringConflict(DESKTOP_LORA_STACK_PRESETS.all_in_one_super_lora.entries).hasConflict,
    false
  );

  // Existing full stack has uncensored_r2 at 0.35 (<= 0.5) -> no conflict
  assert.equal(
    detectDoubleUncensoringConflict(DESKTOP_LORA_STACK_PRESETS.ja_fix_omp_all_alpha.entries).hasConflict,
    false
  );

  // Boundary: second uncensoring adapter at exactly 0.5 -> no conflict
  assert.equal(
    detectDoubleUncensoringConflict([
      { path: "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", scale: 1.0, enabled: true },
      { path: "Qwen4-35B-A3B-Cyber-LoRA.gguf", scale: 0.5, enabled: true },
    ]).hasConflict,
    false
  );

  // Disabled second uncensoring adapter -> no conflict
  assert.equal(
    detectDoubleUncensoringConflict([
      { path: "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", scale: 1.0, enabled: true },
      { path: "Qwen4-35B-A3B-Cyber-LoRA.gguf", scale: 1.0, enabled: false },
    ]).hasConflict,
    false
  );

  // Two uncensoring adapters both > 0.5 -> conflict flagged
  const conflict = detectDoubleUncensoringConflict([
    { path: "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf", scale: 1.0, enabled: true },
    { path: "Qwen4-35B-A3B-Cyber-LoRA.gguf", scale: 0.8, enabled: true },
    { path: "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf", scale: 1.0, enabled: true },
  ]);
  assert.equal(conflict.hasConflict, true);
  assert.equal(conflict.conflictingAdapters.length, 2);
  assert.equal(conflict.conflictingAdapters[0].path, "Qwen4-35B-A3B-Uncensored-Heretic-v3-LoRA.gguf");
  assert.equal(conflict.conflictingAdapters[1].path, "Qwen4-35B-A3B-Cyber-LoRA.gguf");
  assert.match(conflict.warning, /Double-uncensoring conflict/i);
  assert.match(conflict.warningJa, /二重Uncensored干渉警告/);

  // Also supports string path@scale inputs
  const strConflict = detectDoubleUncensoringConflict([
    "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf@1.0",
    "Qwen4-35B-A3B-Uncensored-LoRA.gguf@0.6",
  ]);
  assert.equal(strConflict.hasConflict, true);
  assert.equal(strConflict.conflictingAdapters.length, 2);
});

test("buildSuperLoraCliCommand builds scripts/mix_lora_tool.py build-super-lora one-liner with knots defaults, ALS q8 refinement, pruning, and validation", () => {
  assert.equal(DESKTOP_LORA_STACK_PRESETS.all_in_one_super_lora.recommendedMergeMethod, "knots");

  const defaultCmd = buildSuperLoraCliCommand();
  assert.equal(defaultCmd.script, "scripts/mix_lora_tool.py");
  assert.equal(defaultCmd.presetId, "all_in_one_super_lora");
  assert.equal(defaultCmd.method, "knots");
  assert.equal(defaultCmd.normCapRatio, 1.35);
  assert.equal(defaultCmd.sparseLayerBoost, 1.15);
  assert.equal(defaultCmd.svdEnergy, 0.99);
  assert.equal(defaultCmd.outDtype, "q8_0");
  assert.equal(defaultCmd.q8RefineIters, 2);
  assert.equal(defaultCmd.pruneThreshold, 0.0001);
  assert.equal(defaultCmd.rankBudgetMib, null);
  assert.equal(defaultCmd.outputPath, null);
  assert.deepEqual(defaultCmd.argv, [
    "python3",
    "scripts/mix_lora_tool.py",
    "build-super-lora",
    "--preset",
    "all_in_one_super_lora",
    "--method",
    "knots",
    "--norm-cap-ratio",
    "1.35",
    "--sparse-layer-boost",
    "1.15",
    "--svd-energy",
    "0.99",
    "--out-dtype",
    "q8_0",
    "--q8-refine-iters",
    "2",
    "--prune-threshold",
    "0.0001",
  ]);
  assert.equal(
    defaultCmd.command,
    "python3 scripts/mix_lora_tool.py build-super-lora --preset all_in_one_super_lora --method knots --norm-cap-ratio 1.35 --sparse-layer-boost 1.15 --svd-energy 0.99 --out-dtype q8_0 --q8-refine-iters 2 --prune-threshold 0.0001"
  );

  // f16 omits --q8-refine-iters while preserving --prune-threshold
  const customCmd = buildSuperLoraCliCommand("ja_heretic_v3_omp_antislop", {
    method: "ties",
    normCapRatio: 1.25,
    sparseLayerBoost: 1.0,
    svdEnergy: 0.95,
    outDtype: "f16",
    pruneThreshold: 0.0005,
    rankBudgetMib: 180,
    outputPath: "/models/loras/my super lora.gguf",
  });
  assert.equal(customCmd.presetId, "ja_heretic_v3_omp_antislop");
  assert.equal(customCmd.method, "ties");
  assert.equal(customCmd.normCapRatio, 1.25);
  assert.equal(customCmd.sparseLayerBoost, 1);
  assert.equal(customCmd.svdEnergy, 0.95);
  assert.equal(customCmd.outDtype, "f16");
  assert.equal(customCmd.q8RefineIters, null);
  assert.equal(customCmd.pruneThreshold, 0.0005);
  assert.equal(customCmd.rankBudgetMib, 180);
  assert.equal(customCmd.outputPath, "/models/loras/my super lora.gguf");
  assert.deepEqual(customCmd.argv, [
    "python3",
    "scripts/mix_lora_tool.py",
    "build-super-lora",
    "--preset",
    "ja_heretic_v3_omp_antislop",
    "--method",
    "ties",
    "--norm-cap-ratio",
    "1.25",
    "--sparse-layer-boost",
    "1",
    "--svd-energy",
    "0.95",
    "--out-dtype",
    "f16",
    "--prune-threshold",
    "0.0005",
    "--rank-budget-mib",
    "180",
    "-o",
    "/models/loras/my super lora.gguf",
  ]);
  assert.equal(
    customCmd.command,
    'python3 scripts/mix_lora_tool.py build-super-lora --preset ja_heretic_v3_omp_antislop --method ties --norm-cap-ratio 1.25 --sparse-layer-boost 1 --svd-energy 0.95 --out-dtype f16 --prune-threshold 0.0005 --rank-budget-mib 180 -o "/models/loras/my super lora.gguf"'
  );

  // Explicit 0 values disable refinement/pruning cleanly
  const zeroCmd = buildSuperLoraCliCommand("all_in_one_super_lora", {
    q8RefineIters: 0,
    pruneThreshold: 0,
  });
  assert.equal(zeroCmd.q8RefineIters, 0);
  assert.equal(zeroCmd.pruneThreshold, 0);
  assert.match(zeroCmd.command, /--q8-refine-iters 0 --prune-threshold 0$/);

  assert.throws(() => buildSuperLoraCliCommand("unknown_preset"), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { method: "invalid" }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { outDtype: "bf16" }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { svdEnergy: 0 }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { svdEnergy: 1.5 }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { normCapRatio: 0 }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { sparseLayerBoost: -1 }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { rankBudgetMib: 0 }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { q8RefineIters: -1 }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { q8RefineIters: 1.5 }), RangeError);
  assert.throws(() => buildSuperLoraCliCommand("all_in_one_super_lora", { pruneThreshold: -0.001 }), RangeError);
});

test("buildVerifySuperLoraCliCommand builds scripts/mix_lora_tool.py verify-super-lora command with validation", () => {
  const defaultCmd = buildVerifySuperLoraCliCommand("/models/super-q8_0.gguf");
  assert.equal(defaultCmd.script, "scripts/mix_lora_tool.py");
  assert.equal(defaultCmd.mergedPath, "/models/super-q8_0.gguf");
  assert.equal(defaultCmd.osProfile, "ubuntu_2404_display");
  assert.deepEqual(defaultCmd.argv, [
    "python3",
    "scripts/mix_lora_tool.py",
    "verify-super-lora",
    "/models/super-q8_0.gguf",
    "--os-profile",
    "ubuntu_2404_display",
  ]);
  assert.equal(
    defaultCmd.command,
    "python3 scripts/mix_lora_tool.py verify-super-lora /models/super-q8_0.gguf --os-profile ubuntu_2404_display"
  );

  const winCmd = buildVerifySuperLoraCliCommand("/models/my super lora.gguf", "windows_11_wddm");
  assert.equal(winCmd.mergedPath, "/models/my super lora.gguf");
  assert.equal(winCmd.osProfile, "windows_11_wddm");
  assert.equal(
    winCmd.command,
    'python3 scripts/mix_lora_tool.py verify-super-lora "/models/my super lora.gguf" --os-profile windows_11_wddm'
  );

  assert.throws(() => buildVerifySuperLoraCliCommand(""), RangeError);
  assert.throws(() => buildVerifySuperLoraCliCommand("   "), RangeError);
  assert.throws(() => buildVerifySuperLoraCliCommand("/models/super.gguf", "unknown_os"), RangeError);
});

test("buildAutoTuneSuperLoraCliCommand builds scripts/bench_mix_lora.py --auto-tune-super-lora command with validation", () => {
  const defaultCmd = buildAutoTuneSuperLoraCliCommand();
  assert.equal(defaultCmd.script, "scripts/bench_mix_lora.py");
  assert.equal(defaultCmd.presetId, "all_in_one_super_lora");
  assert.equal(defaultCmd.osProfile, "ubuntu_2404_display");
  assert.deepEqual(defaultCmd.argv, [
    "python3",
    "scripts/bench_mix_lora.py",
    "--auto-tune-super-lora",
    "--preset",
    "all_in_one_super_lora",
    "--os-profile",
    "ubuntu_2404_display",
  ]);
  assert.equal(
    defaultCmd.command,
    "python3 scripts/bench_mix_lora.py --auto-tune-super-lora --preset all_in_one_super_lora --os-profile ubuntu_2404_display"
  );

  const winCmd = buildAutoTuneSuperLoraCliCommand("ja_heretic_v3_omp_antislop", "windows_11_wddm");
  assert.equal(winCmd.presetId, "ja_heretic_v3_omp_antislop");
  assert.equal(winCmd.osProfile, "windows_11_wddm");
  assert.equal(
    winCmd.command,
    "python3 scripts/bench_mix_lora.py --auto-tune-super-lora --preset ja_heretic_v3_omp_antislop --os-profile windows_11_wddm"
  );

  assert.throws(() => buildAutoTuneSuperLoraCliCommand("unknown_preset"), RangeError);
  assert.throws(() => buildAutoTuneSuperLoraCliCommand("all_in_one_super_lora", "unknown_os"), RangeError);
});

test("restricted WebKit storage falls back for all load and save operations", () => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  try {
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true, get() { throw new Error("storage not available"); },
    });
    assert.equal(loadDesktopMixUiPrefs().presetId, "chat");
    assert.equal(saveDesktopMixUiPrefs({ presetId: "deep" }), null);
    assert.equal(loadLastLoadedModel(), null);
    assert.equal(saveLastLoadedModel({ path: "/models/swift.gguf" }), null);
    clearLastLoadedModel();
  } finally {
    if (previous) Object.defineProperty(globalThis, "localStorage", previous);
    else delete globalThis.localStorage;
  }
});

test("absent overrides keep the preset values, explicit greedy decoding is preserved", () => {
  const storage = makeMockStorage();
  const saved = saveDesktopMixUiPrefs({
    presetId: "deep", thinkBudget: null, temperature: "", loraAutoRoute: "false",
  }, storage);
  assert.equal(saved.thinkBudget, undefined);
  assert.equal(saved.temperature, undefined);
  assert.equal(saved.loraAutoRoute, false);
  const loaded = loadDesktopMixUiPrefs(storage);
  const base = buildDesktopMixRuntimeConfig(loaded);
  assert.equal(base.temperature, 0.35);
  assert.equal(base.thinkBudget, 2048);
  const greedy = buildDesktopMixRuntimeConfig({ presetId: "code", temperature: 0 });
  assert.equal(greedy.mtpMode, "greedy");
  assert.equal(buildDesktopMixRuntimeConfig({ presetId: "constructor" }).presetId, "chat");
});

test("estimated reasoning tokens are not marked as a confirmed engine truncation", () => {
  const summary = formatThinkingSpeedSummary({ thinkingTokens: 800, truncated: true, estimated: true });
  assert.match(summary.headerLabelJa, /推定/);
  assert.doesNotMatch(summary.headerLabelJa, /上限到達/);
});

test("the desktop no-cap sentinel survives preferences, runtime configuration and launch hints", () => {
  const storage = makeMockStorage();
  const saved = saveDesktopMixUiPrefs({ presetId: "deep", thinkBudget: 0 }, storage);
  assert.equal(saved.thinkBudget, 0);
  const prefs = loadDesktopMixUiPrefs(storage);
  assert.equal(prefs.thinkBudget, 0);
  const cfg = buildDesktopMixRuntimeConfig(prefs);
  assert.equal(cfg.thinkBudget, 0);
  assert.equal(cfg.env.STRATA_THINK_DEFAULT_BUDGET, "0");
  assert.equal(cfg.budget.zeroSsdGuaranteed, false);
  assert.match(cfg.summaryBadgeJa, /思考:上限なし/);
  assert.doesNotMatch(cfg.summaryBadgeJa, /0-SSD/);
  assert.equal(extendThinkingBudget(0), 0, "an unlimited budget cannot be extended");
  assert.equal(buildDesktopMixRuntimeConfig({ thinkBudget: 100 }).thinkBudget, 256);
});

test("RX7800XT_OPTIMIZED_PRESETS exposes 4 frozen curated presets with required fields and visionMode cpu", () => {
  assert.equal(Object.isFrozen(RX7800XT_OPTIMIZED_PRESETS), true);
  const ids = Object.keys(RX7800XT_OPTIMIZED_PRESETS);
  assert.deepEqual(ids, [
    "qwen4_35b_k5v4_262k",
    "muse_glimmer_15_30b_dflash2_256k",
    "qwen4_35b_k5v4_512k_single",
    "nemochonk_95b_compact_16gb_hybrid",
  ]);

  for (const id of ids) {
    assert.equal(Object.isFrozen(RX7800XT_OPTIMIZED_PRESETS[id]), true);
    assert.equal(RX7800XT_OPTIMIZED_PRESETS[id].visionMode, "cpu");
  }

  const qwen262 = RX7800XT_OPTIMIZED_PRESETS.qwen4_35b_k5v4_262k;
  assert.equal(qwen262.kvFormat, "k5v4");
  assert.equal(qwen262.maxContext, 262144);
  assert.equal(qwen262.pleIo, "direct");
  assert.equal(qwen262.maxRunningShallow, 8);
  assert.equal(qwen262.maxRunningDeep64k, 4);
  assert.equal(qwen262.drafter, "hybrid-dmtp");
  assert.equal(qwen262.vramReserveMib, 512);
  assert.ok(qwen262.descriptionJa.includes("k5v4"));

  const muse = RX7800XT_OPTIMIZED_PRESETS.muse_glimmer_15_30b_dflash2_256k;
  assert.equal(muse.kvFormat, "q8_0");
  assert.equal(muse.maxContext, 262144);
  assert.equal(muse.drafter, "dflash2");
  assert.equal(muse.vramReserveMib, 512);

  const qwen512 = RX7800XT_OPTIMIZED_PRESETS.qwen4_35b_k5v4_512k_single;
  assert.equal(qwen512.kvFormat, "k5v4");
  assert.equal(qwen512.maxContext, 524288);
  assert.equal(qwen512.pleIo, "direct");
  assert.equal(qwen512.maxRunningShallow, 1);
  assert.equal(qwen512.maxRunningDeep64k, 1);
  assert.equal(qwen512.singleStreamOnly, true);

  const nemochonk = RX7800XT_OPTIMIZED_PRESETS.nemochonk_95b_compact_16gb_hybrid;
  assert.equal(nemochonk.family, "nemochonk");
  assert.equal(nemochonk.kvFormat, "k5v4");
  assert.equal(nemochonk.maxContext, 131072);
  assert.equal(nemochonk.pleIo, "auto");
  assert.equal(nemochonk.maxRunningShallow, 2);
  assert.equal(nemochonk.maxRunningDeep64k, 1);
  assert.equal(nemochonk.maxRunningUltra, 1);
  assert.equal(nemochonk.drafter, "dmtp5-partial");
  assert.equal(nemochonk.visionMode, "cpu");
  assert.equal(nemochonk.vramReserveMib, 512);
  assert.equal(nemochonk.vramReserveMibWin11, 1280);
  assert.match(nemochonk.descriptionJa, /Fast Partial-MTP/);
  assert.match(nemochonk.descriptionJa, /0\.00 GiB/);
});

test("applyOptimizedPreset merges config safely, enforces STRATA_KV_FP8=0, sets visionMode, and adapts VRAM reserve by OS", () => {
  const prev = {
    alwaysShowMixBar: true,
    temperature: 0.4,
    modelPath: "models/qwen4-35b-a3b.mix",
    osProfile: "ubuntu_2404_display",
    env: { STRATA_KV_FP8: "1", CUSTOM_FLAG: "yes" },
  };
  const next = applyOptimizedPreset(prev, "qwen4_35b_k5v4_262k");
  assert.equal(next.alwaysShowMixBar, true);
  assert.equal(next.temperature, 0.4);
  assert.equal(next.modelPath, "models/qwen4-35b-a3b.mix");
  assert.equal(next.optimizedPresetId, "qwen4_35b_k5v4_262k");
  assert.equal(next.kvFormat, "k5v4");
  assert.equal(next.maxContext, 262144);
  assert.equal(next.nCtx, 262144);
  assert.equal(next.pleIo, "direct");
  assert.equal(next.visionMode, "cpu");
  assert.equal(next.vramReserveMib, 512);
  assert.equal(next.env.STRATA_KV_FP8, "0");
  assert.equal(next.env.STRATA_NO_ARENA_THP, "1");
  assert.equal(next.env.CUSTOM_FLAG, "yes");
  // Does not mutate input object
  assert.equal(prev.env.STRATA_KV_FP8, "1");

  const winNext = applyOptimizedPreset(
    { osProfile: "windows_11_wddm" },
    "qwen4_35b_k5v4_512k_single"
  );
  assert.equal(winNext.vramReserveMib, 1280);
  assert.equal(winNext.maxContext, 524288);
  assert.equal(winNext.maxRunningShallow, 1);
  assert.equal(winNext.visionMode, "cpu");

  const nemoWin = applyOptimizedPreset(
    { osProfile: "windows_11_wddm" },
    "nemochonk_95b_compact_16gb_hybrid"
  );
  assert.equal(nemoWin.optimizedPresetId, "nemochonk_95b_compact_16gb_hybrid");
  assert.equal(nemoWin.kvFormat, "k5v4");
  assert.equal(nemoWin.maxContext, 131072);
  assert.equal(nemoWin.pleIo, "auto");
  assert.equal(nemoWin.drafter, "dmtp5-partial");
  assert.equal(nemoWin.visionMode, "cpu");
  assert.equal(nemoWin.vramReserveMib, 1280);

  assert.throws(() => applyOptimizedPreset({}, "nonexistent_preset"), RangeError);
});

test("getPresetLaunchArgs generates exact CLI flags including --vision-mode cpu, optional paths, LoRAs, and OS reserve", () => {
  const args = getPresetLaunchArgs("qwen4_35b_k5v4_262k", {
    modelPath: "models/qwen4-35b-a3b.mix",
    plePath: "models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
    loras: [{ path: "loras/ja-fix.gguf", scale: 1.0, enabled: true }],
  });
  assert.deepEqual(args, [
    "--mix",
    "models/qwen4-35b-a3b.mix",
    "--ple",
    "models/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
    "--ple-io",
    "direct",
    "--kv",
    "k5v4",
    "--max-ctx",
    "262144",
    "--vram-reserve-mib",
    "512",
    "--max-running-shallow",
    "8",
    "--max-running-deep-64k",
    "4",
    "--drafter",
    "hybrid-dmtp",
    "--vision-mode",
    "cpu",
    "--lora",
    "loras/ja-fix.gguf",
    "--serve",
  ]);

  const museArgs = getPresetLaunchArgs("muse_glimmer_15_30b_dflash2_256k", {
    modelPath: "models/muse-glimmer-1.5-30b.gguf",
    osProfile: "windows_11_wddm",
    serve: false,
  });
  assert.ok(museArgs.includes("--model"));
  assert.ok(museArgs.includes("q8_0"));
  assert.ok(museArgs.includes("dflash2"));
  assert.ok(museArgs.includes("--vision-mode"));
  assert.ok(museArgs.includes("cpu"));
  assert.ok(museArgs.includes("1280"));
  assert.equal(museArgs.includes("--serve"), false);

  const nemoArgs = getPresetLaunchArgs("nemochonk_95b_compact_16gb_hybrid", {
    modelPath: "models/nemochonk-nano-95b-a7b-compact.gguf",
  });
  assert.deepEqual(nemoArgs, [
    "--model",
    "models/nemochonk-nano-95b-a7b-compact.gguf",
    "--ple-io",
    "auto",
    "--kv",
    "k5v4",
    "--max-ctx",
    "131072",
    "--vram-reserve-mib",
    "512",
    "--max-running-shallow",
    "2",
    "--max-running-deep-64k",
    "1",
    "--drafter",
    "dmtp5-partial",
    "--vision-mode",
    "cpu",
    "--serve",
  ]);

  const overrideArgs = getPresetLaunchArgs("nemochonk_95b_compact_16gb_hybrid", {
    visionMode: "gpu",
  });
  const vmIdx = overrideArgs.indexOf("--vision-mode");
  assert.ok(vmIdx >= 0);
  assert.equal(overrideArgs[vmIdx + 1], "gpu");

  assert.throws(() => getPresetLaunchArgs("unknown_preset"), RangeError);
});


