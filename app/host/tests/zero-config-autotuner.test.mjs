import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_INITIAL_CTX,
  OS_PROFILES,
  classifyPromptIntent,
  resolveDynamicContext,
  resolveBatchSizes,
  resolveAdaptiveDraftN,
  computeZeroConfigAutoTune,
  applyManualAutoTuneOverrides,
  computeContextRingState,
} from "../src/lib/zeroConfigAutoTuner.mjs";

test("classifyPromptIntent routes code, analysis, creative, and default chat at 0 latency", () => {
  assert.equal(classifyPromptIntent("Fix this TypeScript compile error in App.tsx").id, "code");
  assert.equal(classifyPromptIntent("Compare mix-s and mix-m VRAM trade-off").id, "analysis");
  assert.equal(classifyPromptIntent("短いSF小説の冒頭を創作して").id, "creative");
  assert.equal(classifyPromptIntent("こんにちは、今日の天気は？").id, "chat");
  assert.equal(classifyPromptIntent("").id, "chat");
});

test("resolveDynamicContext proposes larger tiers without claiming measured SSD use and fails safe on unknown OS profile", () => {
  assert.equal(DEFAULT_INITIAL_CTX, 32768);

  const stay = resolveDynamicContext({
    usedTokens: 4000,
    currentCtx: 8192,
    osProfile: "ubuntu_2404_headless",
  });
  assert.equal(stay.activeCtx, 8192);
  assert.equal(stay.autoExpanded, false);
  assert.equal(stay.vramBudgetMib, OS_PROFILES.ubuntu_2404_headless.vramBudgetMib);
  assert.equal(stay.zeroSsdGuaranteed, false);

  const grow = resolveDynamicContext({
    usedTokens: 7000,
    currentCtx: 8192,
    osProfile: "ubuntu_2404_headless",
  });
  assert.equal(grow.activeCtx, 32768);
  assert.equal(grow.autoExpanded, true);

  assert.equal(OS_PROFILES.windows_11_wddm.safeCeilingMib, 14336);
  assert.equal(OS_PROFILES.ubuntu_2404_display.safeCeilingMib, 14848);
  assert.equal(OS_PROFILES.ubuntu_2404_headless.safeCeilingMib, 15360);

  const winCap = resolveDynamicContext({
    usedTokens: 220000,
    currentCtx: 65536,
    osProfile: "windows_11_wddm",
  });
  assert.equal(winCap.activeCtx, 131072);
  assert.equal(winCap.maxCtx, 131072);
  assert.equal(winCap.vramBudgetMib, 14848);

  const displayCap = resolveDynamicContext({
    usedTokens: 220000,
    currentCtx: 65536,
    osProfile: "ubuntu_2404_display",
  });
  assert.equal(displayCap.activeCtx, 196608);
  assert.equal(displayCap.maxCtx, 196608);

  const unknownProfile = resolveDynamicContext({
    usedTokens: 220000,
    currentCtx: 65536,
    osProfile: "corrupted_profile_name",
  });
  assert.equal(unknownProfile.osProfile, "windows_11_wddm");
  assert.equal(unknownProfile.vramBudgetMib, 14848);
  assert.equal(unknownProfile.activeCtx, 131072);

  for (const protoKey of ["toString", "constructor"]) {
    const protoProfile = resolveDynamicContext({
      usedTokens: 220000,
      currentCtx: 65536,
      osProfile: protoKey,
    });
    assert.equal(protoProfile.osProfile, "windows_11_wddm");
    assert.equal(protoProfile.maxCtx, 131072);
  }
});

test("resolveBatchSizes scales n_batch and n_ubatch with prompt length", () => {
  assert.deepEqual(resolveBatchSizes(256), { nBatch: 512, nUbatch: 256 });
  assert.deepEqual(resolveBatchSizes(1500), { nBatch: 1024, nUbatch: 512 });
  assert.deepEqual(resolveBatchSizes(6000), { nBatch: 2048, nUbatch: 512 });
  assert.deepEqual(resolveBatchSizes(16000), { nBatch: 2048, nUbatch: 1024 });
});

test("resolveAdaptiveDraftN applies EWMA smoothing and bounds draft_n to 0..6", () => {
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.15 }).draftN, 0);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.35 }).draftN, 2);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.55 }).draftN, 4);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.72 }).draftN, 5);
  assert.equal(resolveAdaptiveDraftN({ observedAcceptanceRate: 0.9 }).draftN, 6);

  const smoothed = resolveAdaptiveDraftN({
    observedAcceptanceRate: 0.2,
    previousEwma: 0.8,
    alpha: 0.3,
  });
  assert.equal(smoothed.ewmaAcceptanceRate, 0.62);
  assert.equal(smoothed.draftN, 4);
});

test("computeContextRingState builds agy-style silent ring geometry and hover tooltip", () => {
  const autoTune = computeZeroConfigAutoTune({
    promptText: "Refactor the ROCm HIP kernel launcher script",
    usedTokens: 7000,
    promptTokens: 1200,
    currentCtx: 8192,
    osProfile: "ubuntu_2404_headless",
    observedAcceptanceRate: 0.75,
  });

  assert.equal(autoTune.intent, "code");
  assert.equal(autoTune.temperature, 0.15);
  assert.equal(autoTune.nCtx, 32768);
  assert.equal(autoTune.autoExpanded, true);
  assert.equal(autoTune.nBatch, 1024);
  assert.equal(autoTune.draftN, 5);

  const ring = computeContextRingState({ usedTokens: 7000, autoTune, radius: 8 });
  assert.equal(ring.percent, 85);
  assert.equal(ring.tierLabel, "8K");
  assert.equal(ring.tone, "near-cap");
  assert.ok(ring.circumference > 50);
  assert.ok(ring.strokeDashoffset < ring.circumference);
  assert.match(ring.tooltipText, /Auto: Code/);
  assert.match(ring.tooltipText, /T=0\.15/);
  assert.match(ring.tooltipText, /Launch plan: 32K/);
  assert.match(ring.tooltipText, /MTP n=5/);
  assert.doesNotMatch(ring.tooltipText, /0-SSD/);
});

test("applyManualAutoTuneOverrides clamps Dual-OS bounds and resists NaN/Infinity inputs", () => {
  const base = computeZeroConfigAutoTune({
    promptText: "Debug HIP kernel",
    usedTokens: 4000,
    osProfile: "ubuntu_2404_headless",
  });

  const overridden = applyManualAutoTuneOverrides(base, {
    temperature: 0.9,
    nCtx: 262144,
    draftN: 9,
    osProfile: "windows_11_wddm",
  });

  assert.equal(overridden.isOverridden, true);
  assert.equal(overridden.osProfile, "windows_11_wddm");
  assert.equal(overridden.vramBudgetMib, 14848);
  assert.equal(overridden.nCtx, 131072);
  assert.equal(overridden.draftN, 6);
  assert.equal(overridden.temperature, 0.9);

  const malformed = applyManualAutoTuneOverrides(base, {
    temperature: Number.NaN,
    nCtx: Number.POSITIVE_INFINITY,
    draftN: Number.NaN,
    osProfile: "constructor",
  });
  assert.equal(malformed.isOverridden, false);
  assert.equal(malformed.temperature, base.temperature);
  assert.equal(malformed.nCtx, base.nCtx);
  assert.equal(malformed.draftN, base.draftN);

  const coerced = applyManualAutoTuneOverrides(base, {
    temperature: "",
    nCtx: null,
    draftN: false,
  });
  assert.equal(coerced.isOverridden, false);
  assert.equal(coerced.temperature, base.temperature);
  assert.equal(coerced.nCtx, base.nCtx);
  assert.equal(coerced.draftN, base.draftN);
});

test("strict isNumericInput rejects Infinity, boolean, whitespace-only, array, and Symbol without coercing or throwing", () => {
  const base = computeZeroConfigAutoTune({
    promptText: "Debug HIP kernel",
    usedTokens: 4000,
    osProfile: "ubuntu_2404_headless",
  });

  const invalidInputs = [Infinity, -Infinity, true, false, "   ", [], Symbol("x")];
  for (const bad of invalidInputs) {
    const overridden = applyManualAutoTuneOverrides(base, {
      temperature: bad,
      nCtx: bad,
      draftN: bad,
    });
    assert.equal(overridden.isOverridden, false);
    assert.equal(overridden.temperature, base.temperature);
    assert.equal(overridden.nCtx, base.nCtx);
    assert.equal(overridden.draftN, base.draftN);

    const dyn = resolveDynamicContext({
      usedTokens: bad,
      currentCtx: bad,
      growThresholdRatio: bad,
    });
    assert.equal(dyn.activeCtx, 8192);
    assert.equal(dyn.autoExpanded, false);

    assert.deepEqual(resolveBatchSizes(bad), { nBatch: 512, nUbatch: 256 });

    const draft = resolveAdaptiveDraftN({
      observedAcceptanceRate: bad,
      previousEwma: bad,
      alpha: bad,
    });
    assert.equal(draft.ewmaAcceptanceRate, 0.65);
    assert.equal(draft.draftN, 5);

    const ring = computeContextRingState({ usedTokens: bad, autoTune: base, radius: bad });
    assert.equal(ring.usedTokens, 0);
    assert.equal(ring.radius, 8);
  }
});

test("context planning includes the incoming prompt without counting it as resident history", () => {
  const tuned = computeZeroConfigAutoTune({
    usedTokens: 8000, promptTokens: 25000, currentCtx: 32768, osProfile: "ubuntu_2404_display",
  });
  assert.equal(tuned.nCtx, 65536);
  assert.equal(computeContextRingState({ usedTokens: 8000, autoTune: tuned }).usedTokens, 8000);
  assert.equal(computeZeroConfigAutoTune({ usedTokens: 3000, promptTokens: 0, currentCtx: 8192 }).nCtx, 8192);
  assert.equal(computeZeroConfigAutoTune({ usedTokens: 3000, promptTokens: 190000, osProfile: "windows_11_wddm" }).nCtx, 131072);
});

test("planned context and manual tiers never inflate the running engine window", () => {
  const base = computeZeroConfigAutoTune({
    usedTokens: 30000, currentCtx: 32768, osProfile: "ubuntu_2404_display",
  });
  assert.equal(base.nCtx, 65536);
  for (const autoTune of [base, applyManualAutoTuneOverrides(base, { nCtx: 196608 })]) {
    const ring = computeContextRingState({ usedTokens: 30000, autoTune });
    assert.equal(ring.activeCtx, 32768);
    assert.equal(ring.percent, 92);
    assert.equal(ring.tone, "near-cap");
    assert.equal(autoTune.zeroSsdGuaranteed, false);
    assert.doesNotMatch(ring.tooltipText, /0-SSD/);
  }
  const small = computeZeroConfigAutoTune({ currentCtx: 4096, usedTokens: 3500 });
  assert.equal(computeContextRingState({ usedTokens: 3500, autoTune: small }).percent, 85);
});
