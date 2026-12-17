# RX 7800 XT Swift Native — PLE / +12 GB VRAM / MTP / DFlash2 / LoRA Reference Guide

- **Last Updated**: `2026-12-17`
- **Active Engine & Model Stack**: Native `strata` GGUF executable (`q4_lite`), **Swift Qwen4 Heretic GSQ-RCO `IQ3_XXS`** single-GGUF trunk, direct `Q8_0` PLE, Swift-matched `mtp-heretic` native `Q4_K/Q4_K` pack, and `95,324-ID` JA+Code draft vocabulary (see `docs/NEXT_ACTION.md` Session 5: **194.44 tok/s Code / 168.65 tok/s JA**, 100% ALL-RESIDENT `10,240/10,240`).
- **Scope Note**: `strata-mix` (`mix-s` / `mix-m`) is retired/historical and **not** used in this active Swift workflow.

## 1. PLE Precision (`Q8_0` vs `BF16` when adding +12 GB RTX 3060 VRAM)

- **Recommendation**: Keep PLE at **`Q8_0`** (or **`Q5_1` / 14.31 GiB** only if prioritizing strict 0-SSD RAM residency within 32 GB DDR5 alongside desktop apps). Do **not** upgrade PLE to `BF16`.
- **Quality**: Unsloth UD3.1 Engram evaluation (`docs/RX7800XT_PHASE_H_X_GITHUB_SYNTHESIS.md`) shows `IQ4_NL` (11.52 GB) → `Q8_0` reduces mean KLD by ~6%, while **`BF16` provides no further quality gain**.
- **Capacity & Architecture**: `BF16` PLE is ~2× `Q8_0` (~40+ GB), which neither fits in RTX 3060 12 GB (`11,264 MiB` safe cap) nor in 32 GB DDR5 RAM without SSD paging. In addition, `STRATA_MIXED_SPLIT=ON` (`docs/SWIFT_MIXED_NATIVE_CONFIG.md`) keeps the 128-wide `--ple-gguf` `Q8_0` table on host/SSD rather than in a unified GPU VRAM pool.

## 2. Using +12 GB VRAM (RTX 3060 via OCuLink) & Model / Quantization Choices

- **Option A — Speed-First Co-Residency (Recommended for daily use)**:
  - Keep the main Swift `IQ3_XXS` model resident on RX 7800 XT 16 GB at full speed (`194.44 tok/s` Code / `168.65 tok/s` JA with `--graph 1` and speculative decoding).
  - Offload auxiliary workloads to RTX 3060 12 GB: Vision encoder, image generation (`qwen-image-2.1-turbo-Q6_K`, ~6.3 GB), embeddings/reranker, or a fast 4B–12B sidecar model.
- **Option B — Capacity / Precision-First Heterogeneous Split (`STRATA_MIXED_SPLIT=ON`)**:
  - Splits one native Swift `IQ3_XXS` model across RTX 3060 (CUDA prefix layers) and RX 7800 XT (HIP tail layers) over host RAM (`docs/SWIFT_MIXED_NATIVE_CONFIG.md`; validates the 120 trunk expert tensor shapes/types/extents).
  - **Trade-off**: Frees VRAM for much larger KV caches (or higher-precision quants if split support is extended beyond `IQ3_XXS`), but runs serial text (`--spec 1`, no MTP, no HIP Graph, `HSA_ENABLE_SDMA=0`) with host-memory boundary copies—so decode `tok/s` will typically be slower than single RX 7800 XT. Measure on real hardware once OCuLink arrives.

## 3. MTP & Multi-Step DFlash2 (Swift Native)

- **Active 1-Step MTP**:
  - Use the Swift-matched **`mtp-heretic` native `Q4_K/Q4_K`** pack (not the older `mtp-rt-q4` reference) paired with the **`95,324-ID` JA+Code draft vocabulary** (`--draft-vocab`, `+0.17 MiB` VRAM, `+4.2%–12.0%` JA/code decode).
  - Keep default-ON `q4_lite` optimizations: `#8285` elastic `Q4Mtp::init` (`-240 MiB` at 128K / `-496 MiB` at 256K) and `#8284` native BF16 router & GDN `a/b` (`-47.7 MiB`).
  - **Swift Spec Width Rule** (`docs/NEXT_ACTION.md`): Keep `--spec 5` fixed (to avoid the width-3 vs width-5 crossover divergence) and vary `--mtp-max-t` (`1` vs `3`).
- **Multi-Step DFlash2 (Session 5 Bring-Up)**:
  - Following the Session 5 72-block LDS-safe `rdna_gr_bf16_fused` fix (`STRATA_GR_BF16_FUSED=1`), **DFlash2 Q4 (`RadixArk/Qwen4-35B-A3B-Dflash2` → `dflash2-q4.df2p`, `392 MiB` VRAM)** runs on RX 7800 XT with **0 stalls** at **`155.99 tok/s` (`cap4`) / `158.55 tok/s` (`cap6`)**.
  - Next high-upside candidates tracked in `docs/NEXT_ACTION.md` (targeting `300–500+ tok/s`): **`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`** and **`BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2`** converted via `terminal/tools/dflash2_pack.py --q4_0 --q4_0-selector`.

## 4. LoRA & Sampling Recommendations (Swift Native)

- **Status Note**: Per `docs/AGY_LAST_HANDOFF.md` and `docs/NEXT_ACTION.md`, active LoRA benchmarking is currently paused by the owner (`no LoRA` focus). Use the following when re-enabling LoRA on Swift:
- **Japanese LoRA**: **`Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf`** (`114.56 MiB` FP16, 22L dense+MoE r2 + `lm_head` r5).
- **STEM / Reasoning LoRA**: **`qwen4_stem_rft_v4.gguf`** (dense-only; omit `--native-head-gguf` when converting).
- **Execution Path**: Offline merge via `python3 tools/native_lora.py` (`docs/NATIVE_LORA.md`) for zero runtime LoRA multiplication overhead while keeping MTP connected (preserve dense BF16 where the pack requires it; full Super-LoRA still needs SSM alpha/beta support). Use `tools/rx7800xt_lora_scale_sweep_eval.py` for scale sweeps (`0.0–1.25`, `en_regression_kld <= 0.01`).
- **Sampling & Precision Guardrails**:
  - Keep `STRATA_HC_Q8=0` and `STRATA_KV_FP8=0` as reference baselines.
  - **SmallTide Phase-Aware Sampling**: `thinking_temperature=0.9`, answer `temperature=0.6` (`0.94–0.97` at 200K–300K context) to boost reasoning benchmarks and avoid thinking loops.
  - With `--native-head-gguf strata/output-head-ja.gguf`, keep `top_k <= 40` (recommended `20`) or `min_p >= 0.01` (recommended `0.05`) and `presence_penalty=0.0` in Thinking mode.
