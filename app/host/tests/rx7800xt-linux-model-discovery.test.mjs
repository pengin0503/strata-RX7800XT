import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { after, before, describe, it } from "node:test";

import {
  discoverLinuxModels,
  getDefaultLinuxModelDirs,
  matchDiscoveredPathsForPreset,
  recommendPresetIdForModel,
} from "../server/rx7800xt/linux-model-discovery.mjs";

function writeFixture(root, relPath, sizeBytes = 64) {
  const fullPath = path.join(root, relPath);
  fs.mkdirSync(path.dirname(fullPath), { recursive: true });
  fs.writeFileSync(fullPath, Buffer.alloc(sizeBytes, 0x41));
  return fullPath;
}

describe("getDefaultLinuxModelDirs", () => {
  it("returns STRATA_MODELS_DIR, standard Linux roots, and mounted model paths in order, deduplicated", () => {
    const dirs = getDefaultLinuxModelDirs({
      homedir: "/home/tester",
      env: { STRATA_MODELS_DIR: "/mnt/nvme/strata-models/" },
    });

    assert.deepEqual(dirs, [
      "/mnt/nvme/strata-models",
      "/home/tester/models",
      "/home/tester/muse-glimmer-1.5",
      "/home/tester/.cache/strata/models",
      "/home/tester/.local/share/strata/models",
      "/home/tester/Strata/models",
      "/mnt/k-drive/Models",
      "/mnt/k-drive",
      "/mnt/models",
    ]);
  });

  it("supports colon-separated STRATA_EXTRA_MODEL_DIRS with tilde expansion and deduplication", () => {
    const dirs = getDefaultLinuxModelDirs({
      homedir: "/home/tester",
      env: {
        STRATA_MODELS_DIR: "/mnt/nvme/strata-models/",
        STRATA_EXTRA_MODEL_DIRS: " ~/custom-models/ : : /mnt/k-drive/Models/ : /data/llm-cache/ ",
      },
    });

    assert.deepEqual(dirs, [
      "/mnt/nvme/strata-models",
      "/home/tester/custom-models",
      "/mnt/k-drive/Models",
      "/data/llm-cache",
      "/home/tester/models",
      "/home/tester/muse-glimmer-1.5",
      "/home/tester/.cache/strata/models",
      "/home/tester/.local/share/strata/models",
      "/home/tester/Strata/models",
      "/mnt/k-drive",
      "/mnt/models",
    ]);
  });

  it("expands tilde and deduplicates duplicate STRATA_MODELS_DIR", () => {
    const dirs = getDefaultLinuxModelDirs({
      homedir: "/home/tester",
      env: { STRATA_MODELS_DIR: "~/models/" },
    });

    assert.deepEqual(dirs, [
      "/home/tester/models",
      "/home/tester/muse-glimmer-1.5",
      "/home/tester/.cache/strata/models",
      "/home/tester/.local/share/strata/models",
      "/home/tester/Strata/models",
      "/mnt/k-drive/Models",
      "/mnt/k-drive",
      "/mnt/models",
    ]);
  });

  it("omits empty STRATA_MODELS_DIR and empty STRATA_EXTRA_MODEL_DIRS", () => {
    const dirs = getDefaultLinuxModelDirs({
      homedir: "/home/tester",
      env: { STRATA_MODELS_DIR: "   ", STRATA_EXTRA_MODEL_DIRS: " : : " },
    });

    assert.deepEqual(dirs, [
      "/home/tester/models",
      "/home/tester/muse-glimmer-1.5",
      "/home/tester/.cache/strata/models",
      "/home/tester/.local/share/strata/models",
      "/home/tester/Strata/models",
      "/mnt/k-drive/Models",
      "/mnt/k-drive",
      "/mnt/models",
    ]);
  });
});

describe("recommendPresetIdForModel", () => {
  it("maps known model families to their curated RX 7800 XT preset IDs", () => {
    assert.equal(
      recommendPresetIdForModel({ kind: "model", family: "nemochonk" }),
      "nemochonk_95b_compact_16gb_hybrid"
    );
    assert.equal(
      recommendPresetIdForModel({ kind: "model", family: "glimmer" }),
      "muse_glimmer_15_30b_dflash2_256k"
    );
    assert.equal(
      recommendPresetIdForModel({ kind: "model", family: "qwen4" }),
      "qwen4_35b_k5v4_262k"
    );
    assert.equal(recommendPresetIdForModel({ kind: "model", family: "unknown" }), null);
  });

  it("returns null for non-model items or invalid inputs", () => {
    assert.equal(recommendPresetIdForModel({ kind: "ple", family: "qwen4" }), null);
    assert.equal(recommendPresetIdForModel({ kind: "drafter", family: "glimmer" }), null);
    assert.equal(recommendPresetIdForModel({ kind: "lora", family: "qwen4" }), null);
    assert.equal(recommendPresetIdForModel(null), null);
    assert.equal(recommendPresetIdForModel(undefined), null);
    assert.equal(recommendPresetIdForModel({}), null);
  });
});

describe("discoverLinuxModels", () => {
  let tmpRoot;
  let modelsRoot;
  let files;

  before(() => {
    tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "strata-rx7800xt-disc-"));
    modelsRoot = path.join(tmpRoot, "models");

    files = {
      qwen4Mix: writeFixture(modelsRoot, "qwen4/Qwen4-35B-A3B-k5v4.mix1", 4096),
      qwen4Gguf: writeFixture(modelsRoot, "qwen4/Qwen4-35B-A3B-Q4_K_M.gguf", 2048),
      qwen4Ple: writeFixture(modelsRoot, "qwen4/ple.bin", 1024),
      qwen4LoraJa: writeFixture(
        modelsRoot,
        "qwen4/loras/Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf",
        512
      ),
      qwen4LoraStem: writeFixture(modelsRoot, "qwen4/loras/qwen4_stem_rft_v4.gguf", 256),
      qwen4LoraAntiSlop: writeFixture(modelsRoot, "qwen4/loras/Qwen4-35B-A3B-AntiSlop-v2.gguf", 300),
      glimmerModel: writeFixture(modelsRoot, "glimmer/Muse-Glimmer-1.5-30B-Q4_K_M.gguf", 3072),
      glimmerDrafter: writeFixture(modelsRoot, "glimmer/muse-glimmer-1.5-30b-dflash2.gguf", 768),
      nemoModel: writeFixture(
        modelsRoot,
        "nemochonk/NemoChonk-Nano-95B-A7B-Compact.strata",
        8192
      ),
      nemoDrafter: writeFixture(modelsRoot, "nemochonk/nemochonk-dmtp5-partial.bin", 640),
      unknownModel: writeFixture(modelsRoot, "misc/Generic-7B-Q4_K_M.gguf", 128),
      tooDeep: writeFixture(modelsRoot, "a/b/c/d/Qwen4-too-deep.gguf", 128),
      ignoredReadme: writeFixture(modelsRoot, "qwen4/README.txt", 32),
      ignoredConfig: writeFixture(modelsRoot, "qwen4/config.json", 32),
    };

    // Create a symlink loop back to modelsRoot
    fs.symlinkSync(modelsRoot, path.join(modelsRoot, "qwen4", "loop_to_root"));
    // Create a duplicate symlink to an existing file
    fs.symlinkSync(files.qwen4Mix, path.join(modelsRoot, "qwen4_mix_alias.mix1"));
  });

  after(() => {
    if (tmpRoot && fs.existsSync(tmpRoot)) {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it("discovers, classifies, attaches recommendedPresetId to models, deduplicates, ignores unsupported files, and survives symlink loops", () => {
    const discovered = discoverLinuxModels({
      dirs: [modelsRoot, path.join(modelsRoot, "qwen4"), path.join(tmpRoot, "does-not-exist")],
      maxDepth: 3,
    });

    const byName = new Map(discovered.map((item) => [item.name, item]));

    // Unsupported extensions and files beyond maxDepth are excluded
    assert.equal(byName.has("README.txt"), false);
    assert.equal(byName.has("config.json"), false);
    assert.equal(byName.has("Qwen4-too-deep.gguf"), false);

    // Duplicate canonical symlink is deduplicated
    assert.equal(
      discovered.filter((item) => item.name === "qwen4_mix_alias.mix1").length,
      0
    );

    assert.deepEqual(byName.get("Qwen4-35B-A3B-k5v4.mix1"), {
      kind: "model",
      family: "qwen4",
      name: "Qwen4-35B-A3B-k5v4.mix1",
      path: files.qwen4Mix,
      sizeBytes: 4096,
      recommendedPresetId: "qwen4_35b_k5v4_262k",
    });

    assert.deepEqual(byName.get("ple.bin"), {
      kind: "ple",
      family: "qwen4",
      name: "ple.bin",
      path: files.qwen4Ple,
      sizeBytes: 1024,
    });

    assert.deepEqual(byName.get("Muse-Glimmer-1.5-30B-Q4_K_M.gguf"), {
      kind: "model",
      family: "glimmer",
      name: "Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
      path: files.glimmerModel,
      sizeBytes: 3072,
      recommendedPresetId: "muse_glimmer_15_30b_dflash2_256k",
    });

    assert.deepEqual(byName.get("muse-glimmer-1.5-30b-dflash2.gguf"), {
      kind: "drafter",
      family: "glimmer",
      name: "muse-glimmer-1.5-30b-dflash2.gguf",
      path: files.glimmerDrafter,
      sizeBytes: 768,
    });

    assert.deepEqual(byName.get("NemoChonk-Nano-95B-A7B-Compact.strata"), {
      kind: "model",
      family: "nemochonk",
      name: "NemoChonk-Nano-95B-A7B-Compact.strata",
      path: files.nemoModel,
      sizeBytes: 8192,
      recommendedPresetId: "nemochonk_95b_compact_16gb_hybrid",
    });

    assert.deepEqual(byName.get("nemochonk-dmtp5-partial.bin"), {
      kind: "drafter",
      family: "nemochonk",
      name: "nemochonk-dmtp5-partial.bin",
      path: files.nemoDrafter,
      sizeBytes: 640,
    });

    assert.deepEqual(byName.get("Generic-7B-Q4_K_M.gguf"), {
      kind: "model",
      family: "unknown",
      name: "Generic-7B-Q4_K_M.gguf",
      path: files.unknownModel,
      sizeBytes: 128,
      recommendedPresetId: null,
    });

    assert.equal(byName.get("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf")?.kind, "lora");
    assert.equal(byName.get("Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf")?.family, "qwen4");
    assert.equal(byName.get("qwen4_stem_rft_v4.gguf")?.kind, "lora");
    assert.equal(byName.get("Qwen4-35B-A3B-AntiSlop-v2.gguf")?.kind, "lora");
  });

  it("ignores unreadable directories returned by fsApi", () => {
    const fakeFs = {
      statSync() {
        return { isDirectory: () => true, isFile: () => false };
      },
      realpathSync(p) {
        return p;
      },
      readdirSync() {
        const err = new Error("EACCES: permission denied");
        err.code = "EACCES";
        throw err;
      },
    };

    const discovered = discoverLinuxModels({
      dirs: ["/root/private-models"],
      fsApi: fakeFs,
    });
    assert.deepEqual(discovered, []);
  });

  it("matches all 4 curated presets accurately", () => {
    const discovered = discoverLinuxModels({ dirs: [modelsRoot], maxDepth: 3 });

    const qwen262k = matchDiscoveredPathsForPreset(discovered, "qwen4_35b_k5v4_262k");
    assert.equal(qwen262k.model, files.qwen4Mix);
    assert.equal(qwen262k.ple, files.qwen4Ple);
    assert.equal(qwen262k.drafter, null);
    assert.deepEqual(
      qwen262k.loras,
      [files.qwen4LoraAntiSlop, files.qwen4LoraJa, files.qwen4LoraStem].sort((a, b) =>
        a.localeCompare(b)
      )
    );

    const qwen512k = matchDiscoveredPathsForPreset(discovered, "qwen4_35b_k5v4_512k_single");
    assert.equal(qwen512k.model, files.qwen4Mix);
    assert.equal(qwen512k.ple, files.qwen4Ple);
    assert.equal(qwen512k.drafter, null);
    assert.equal(qwen512k.loras.length, 3);

    const glimmer = matchDiscoveredPathsForPreset(
      discovered,
      "muse_glimmer_15_30b_dflash2_256k"
    );
    assert.equal(glimmer.model, files.glimmerModel);
    assert.equal(glimmer.ple, null);
    assert.equal(glimmer.drafter, files.glimmerDrafter);
    assert.deepEqual(glimmer.loras, []);

    const nemo = matchDiscoveredPathsForPreset(
      discovered,
      "nemochonk_95b_compact_16gb_hybrid"
    );
    assert.equal(nemo.model, files.nemoModel);
    assert.equal(nemo.ple, null);
    assert.equal(nemo.drafter, files.nemoDrafter);
    assert.deepEqual(nemo.loras, []);

    const unknown = matchDiscoveredPathsForPreset(discovered, "nonexistent_preset");
    assert.deepEqual(unknown, { model: null, ple: null, drafter: null, loras: [] });
  });
});
