# Wave 30 — Image / TTS / Video Model Support Design + Generic Kernels (2026-12-30)

> **Status**: design (amended by §8: integrate existing backends, no in-Strata DiT/VAE/vocoder) + generic offline-verified C++ libraries and default-OFF backend integration layer. **GPU NOT RUN. No performance claims, no speedup numbers, no measured latencies.** All VRAM/RAM figures below are *analytic byte estimates* (`params × bytes/param`, decimal GB for published weight sizes; MiB/GiB for budgets), not hardware measurements.
> **Target HW**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CU, Wave32, 64 MiB MALL, 15,872 MiB headless / 15,360 MiB display cap) + NVIDIA RTX 3060 12 GiB (`sm_86`, OCuLink Gen3 x4) + Ryzen 7 9700X + 32 GiB DDR5-5600 + Ubuntu 24.04.5 LTS / ROCm 10.2 + **0 B swap**. Desktop GUI only for the pen; all work here is CPU/offline.
> **Base**: fork head `6b6d2c0` family (`rx7800xt-opt`).

## Verification legend (required by brief)

| Tag | Meaning |
| :--- | :--- |
| **[VERIFIED-HF-API-2026-12-30]** | Primary-source fact verified by Muse via the Hugging Face API on 2026-12-30: exact HF repo id, task/capability and `apache-2.0` license. Scope is limited to those fields; param counts, quant pack availability, VRAM byte estimates and runtime behavior remain **[ESTIMATE]** / **[KNOWLEDGE — UNVERIFIED]** where tagged. |
| **[REPO-DOC]** | Parameter count, topology, quant pack size, license or schedule is stated in a model spec already in this repo (cited by path). |
| **[KNOWLEDGE — UNVERIFIED]** | From agent knowledge of public model cards as of late 2026; **no model card in repo docs and no network access was used**. Exact param counts, quant sizes, license text and architecture details for these models MUST be re-verified from upstream model cards before any download or implementation. |
| **[ESTIMATE]** | Derived arithmetically from the tagged param count (`2 B/param` FP16/BF16, `1 B/param` FP8, `0.55–0.65 B/param` for 4-bit K-quants with mixed-precision embeddings/norms), or from activation/KV buffer algebra. Not measured. |

Weights are **not** cached in the 32 GiB host RAM together with a 16 GB DiT; the design relies on strict phase isolation (§5) and the zero-swap invariants of `AGENTS.md`.

---

## 1. Modality decisions: best model + runner-up

### 1.1 Image generation (T2I / I2I / RGBA)

| Rank | Model | Params (DiT / TE / VAE) | FP16/BF16 | FP8 | INT4 (Q4_K_M class) | License | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BEST (T2I)** | **Qwen/Qwen-Image-2512** (20B MMDiT + Qwen2.5-VL-7B TE + 16ch 2D VAE; topology **[KNOWLEDGE — UNVERIFIED]**) | ~20B DiT, ~7B VLM TE, ~0.3–0.7B VAE **[KNOWLEDGE — UNVERIFIED]** | DiT ~40 GB, TE ~15 GB, VAE ~1 GB **[ESTIMATE]** | DiT ~20 GB, TE ~7.5 GB **[ESTIMATE]** | DiT ~11–13 GB, TE ~4.5 GB, VAE ~0.3 GB **[ESTIMATE]** | **apache-2.0** **[VERIFIED-HF-API-2026-12-30]** | text-to-image + license **[VERIFIED-HF-API-2026-12-30]**; sizes/topology **[KNOWLEDGE — UNVERIFIED]** |
| **BEST (editing)** | **Qwen/Qwen-Image-Edit-2511** (image-to-image / instruction edit) | ~20B class MMDiT **[KNOWLEDGE — UNVERIFIED]** | ~40 GB **[ESTIMATE]** | ~20 GB **[ESTIMATE]** | ~11–13 GB **[ESTIMATE]** | **apache-2.0** **[VERIFIED-HF-API-2026-12-30]** | image-to-image (edit) + license **[VERIFIED-HF-API-2026-12-30]**; sizes **[ESTIMATE]** |
| **Runner-up (fast / 16 GB native)** | **Tongyi-MAI/Z-Image-Turbo** (6B S3-DiT, distilled ~8-step, Qwen-class TE; topology **[KNOWLEDGE — UNVERIFIED]**) | ~6B DiT, ~4–7B TE, ~0.2–0.5B VAE **[KNOWLEDGE — UNVERIFIED]** | DiT ~12 GB, TE ~8–14 GB **[ESTIMATE]** | DiT ~6 GB, TE ~4–7 GB **[ESTIMATE]** | DiT ~3.5–4 GB, TE ~2.5–4.5 GB **[ESTIMATE]** | **apache-2.0** **[VERIFIED-HF-API-2026-12-30]** | text-to-image + license **[VERIFIED-HF-API-2026-12-30]**; sizes/topology **[KNOWLEDGE — UNVERIFIED]**; editing **UNVERIFIED** |
| **Alternative (small/quality)** | **FLUX.2 Klein** (4B / 9B rectified-flow DiT + text encoder + 16ch VAE) | 4B or 9B DiT, ~8–12B TE, ~0.3B VAE **[KNOWLEDGE — UNVERIFIED]** | 4B ~8 GB / 9B ~18 GB DiT; TE ~16–24 GB **[ESTIMATE]** | 4B ~4 GB / 9B ~9 GB DiT **[ESTIMATE]** | 4B ~2.4 GB / 9B ~5.3 GB DiT **[ESTIMATE]** | Apache-2.0 (Klein — **UNVERIFIED**) | **[KNOWLEDGE — UNVERIFIED]** |

**Selection rationale (design-level, unmeasured):** `Qwen/Qwen-Image-2512` is verified as text-to-image + apache-2.0 **[VERIFIED-HF-API-2026-12-30]** and is the quality target for complex text rendering / typography; its DiT is *estimated* at ~11–13 GB INT4 **[ESTIMATE]** which would fit a single 15,872 MiB phase on the RX 7800 XT with its Qwen2.5-VL TE evicted in Phase 1. Pen's mandatory **editing** condition is met by the separately verified `Qwen/Qwen-Image-Edit-2511` (image-to-image edit, apache-2.0 **[VERIFIED-HF-API-2026-12-30]**); do not claim editing for `Qwen-Image-2512` itself. `Tongyi-MAI/Z-Image-Turbo` is the runner-up and the *first* image target to bring up: its 6B DiT in FP8/Q4 **[ESTIMATE]** leaves enough 16 GB VRAM headroom to validate the generic sampler, attention, RoPE and VAE tiling stack before tackling a 20B DiT; its editing support is **UNVERIFIED**. FLUX.2 Klein 4B remains an unverified compact alternative. **Note**: this repo already ships a fully specified, different-generation image stack (`Qwen-Image-2.1` / `Turbo`, 7.115B Causal-MMDiT + Qwen3-VL-8B + 64ch RGBA VAE, **[REPO-DOC]** `docs/MEDIA_MODEL_SPEC_QWEN_IMAGE_2_1.md`, `docs/RX7800XT_UNIFIED_MEDIA_ENGINE_DESIGN.md`) and an actual `sd-cli` serving path (`terminal/serve/images.py`); that existing path is preserved and is the parity baseline for any new model.

**Candidate pipeline components (image):**
- **Text / VL encoder**: Qwen2.5-VL-7B (2512), Qwen-class VL/LLM (Z-Image-Turbo, **UNVERIFIED**), T5/CLIP-or-Qwen TE (FLUX.2 Klein, **UNVERIFIED**). Runs alone in Phase 1, emits `[tokens, hidden]`, hard-evicted before DiT.
- **DiT**: MMDiT / S3-DiT / single- or dual-stream rectified-flow transformer with patchify (typically 2×2 or 1×16×16 tokens), timestep AdaLN modulation, multi-axis mRoPE, QK-Norm.
- **VAE**: 2D or 3D causal convolutional VAE, 8×–16× spatial downsample; 2048² decode requires feathered tiling on 16 GB VRAM (see `docs/MEDIA_MODEL_SPEC_QWEN_IMAGE_2_1.md` §4 Issue #5 purple-seam rule **[REPO-DOC]**).
- **Vocoder**: none (PNG / RGBA output; alpha-floor clamp and never JPEG-convert RGBA **[REPO-DOC]**).

### 1.2 TTS (text-to-speech / streaming audio)

| Rank | Model | Params | FP16 | FP8 | INT4 | License | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BEST** | **Qwen/Qwen3-TTS-12Hz-1.7B-Base** and **Qwen/Qwen3-TTS-12Hz-0.6B-Base** (voice-clone, languages incl **ja**; CustomVoice & VoiceDesign variants also apache-2.0; internal architecture **[KNOWLEDGE — UNVERIFIED]**) | ~0.6B / ~1.7B **[KNOWLEDGE — UNVERIFIED]** | 1.2 GB / 3.4 GB **[ESTIMATE]** | 0.6 GB / 1.7 GB **[ESTIMATE]** | 0.4 GB / 1.0 GB **[ESTIMATE]** | **apache-2.0** **[VERIFIED-HF-API-2026-12-30]** | voice-clone + ja + license **[VERIFIED-HF-API-2026-12-30]**; sizes/architecture **[KNOWLEDGE — UNVERIFIED]** |
| **Runner-up (tiny / very fast CPU+GPU)** | **Kokoro-82M** (style-vector conditioned transformer + ISTFTNet vocoder) | 82M **[KNOWLEDGE — UNVERIFIED]** | ~164 MB **[ESTIMATE]** | ~82 MB **[ESTIMATE]** | ~50 MB **[ESTIMATE]** | Apache-2.0 (weights+code — **UNVERIFIED**) | **[KNOWLEDGE — UNVERIFIED]** |
| **Alternative (streaming)** | **Pocket TTS** (small low-latency streaming TTS) | exact size **UNVERIFIED** (order 0.1–0.3B) | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | **UNVERIFIED** | **[KNOWLEDGE — UNVERIFIED]** |

**Selection rationale:** `Qwen/Qwen3-TTS-12Hz-1.7B-Base` and `Qwen/Qwen3-TTS-12Hz-0.6B-Base` satisfy pen's mandatory Japanese + voice-clone conditions and apache-2.0 license **[VERIFIED-HF-API-2026-12-30]** (CustomVoice and VoiceDesign variants also apache-2.0); their INT4 footprint is *estimated* under 1 GB **[ESTIMATE]**, suitable as an RTX 3060 sidecar while the RX 7800 XT runs an image/video job. Exact checkpoint sizes, architecture and runtime quality remain **[KNOWLEDGE — UNVERIFIED]** until a pack is downloaded. Kokoro-82M is **dropped as primary** (fixed voices, no voice cloning; Apache-2.0 and Japanese **UNVERIFIED**). Pocket TTS stays a conditional streaming candidate (everything **UNVERIFIED**), and Chatterbox Multilingual stays runner-up pending primary-source verification.

**Candidate pipeline components (TTS):**
- **Text / phoneme front-end**: tokenizer + G2P / phoneme alignment (Qwen3-TTS uses a text tokenizer; Kokoro uses espeak-ng phonemes + style vector **[KNOWLEDGE — UNVERIFIED]**).
- **Acoustic model**: autoregressive codec/Talker decoder (Qwen3-TTS) or non-autoregressive duration-aligned transformer (Kokoro-82M) **[KNOWLEDGE — UNVERIFIED]**.
- **Vocoder**: neural codec decoder (Qwen3-TTS) or ISTFTNet (Kokoro-82M) **[KNOWLEDGE — UNVERIFIED]**; target 24/48 kHz mono/stereo PCM.
- **Streaming**: fixed-frame chunk planner (§4.3) with overlap-add window/hop and deterministic flush; no GPU sync per phoneme.

### 1.3 Video (T2V / I2V / optionally synchronized A/V)

| Rank | Model | Params (DiT / TE / VAE / Vocoder) | FP16/BF16 | FP8 | INT4 (Q4_K_M / UD-Q3_K_XL) | License | Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **BEST (quality)** | **Wan-AI/Wan2.2-T2V-A14B** (text-to-video; 2-expert timestep MoE, 27B total / 14B active; umT5-XXL 5.7B; Wan2.1-VAE 16ch) | 27B total DiT (14B active), 5.7B TE, 0.254 GB VAE **[REPO-DOC]** | ~54 GB total / ~28 GB active DiT; TE ~11.4 GB; VAE 0.254 GB **[REPO-DOC + ESTIMATE]** | ~27 GB total / ~14 GB active; TE ~6.3–6.7 GB **[REPO-DOC]** | `Q4_K_M` 9.65 GB / expert, `Q5_K_M` 10.8 GB / expert; TE `Q4_K_M` ~3.66 GB **[REPO-DOC]** | **apache-2.0** **[VERIFIED-HF-API-2026-12-30]** + **[REPO-DOC]** | text-to-video + license **[VERIFIED-HF-API-2026-12-30]**; sizes/topology `docs/MEDIA_MODEL_SPEC_WAN_2_2.md` **[REPO-DOC]**; `I2V-A14B` is a separate **UNVERIFIED** repo |
| **Runner-up (fast resident / unified TI2V)** | **Wan 2.2 `TI2V-5B`** (dense 30L DiT + Wan2.2-VAE 48ch) | 5B DiT, 5.7B umT5-XXL, 1.41 GB VAE **[REPO-DOC]** | ~10 GB DiT (exact 5B×2), TE 11.4 GB, VAE 1.41 GB **[REPO-DOC + ESTIMATE]** | ~5 GB DiT, TE 6.3 GB **[ESTIMATE + REPO-DOC]** | `Q8_0` 5.40 GB / `Q4_K_M` 3.43 GB DiT; TE 3.66 GB **[REPO-DOC]** | **Apache 2.0** **[REPO-DOC]** | `docs/MEDIA_MODEL_SPEC_WAN_2_2.md` |
| **Synchronized A/V specialist** | **LTX-2.5 (22B Distilled AV-DiT)** | 48L dual-stream ~14B video + ~5B audio, Gemma 4 12B TE, ConvVAE 1.45 GB, Audio VAE+Vocoder 0.36 GB, x2 upscaler 1.00 GB **[REPO-DOC]** | DiT 42.02 GB + Gemma 26.26 GB split pack **[REPO-DOC]** | **UNVERIFIED** (no RDNA3 FP8 MMA; avoid fp8 packs) | `UD-Q3_K_XL` 12.00 GB / `Q4_K_M` 13.58 GB / `UD-Q4_K_XL` 14.00 GB DiT; Gemma `Q4_K` ~8.38 GiB **[REPO-DOC]** | LTX-2.x Community License (<$10M revenue; native C++ runtime is a Derivative) **[REPO-DOC]** | `docs/MEDIA_MODEL_SPEC_LTX_2_5.md` |
| **Compact single-GPU option** | **HunyuanVideo 1.5** (~8.3B DiT + VLM TE + 3D causal VAE) | ~8.3B DiT **[KNOWLEDGE — UNVERIFIED]** | ~16.6 GB DiT, TE ~14–15 GB **[ESTIMATE]** | ~8.3 GB DiT **[ESTIMATE]** | ~5 GB DiT **[ESTIMATE]** | **UNVERIFIED** (Hunyuan community vs Apache-2.0 must be checked on card) | **[KNOWLEDGE — UNVERIFIED]** |

**Selection rationale:** `Wan-AI/Wan2.2-T2V-A14B` is the best *video* model for this fork: text-to-video + `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**, complete on-disk spec in `docs/MEDIA_MODEL_SPEC_WAN_2_2.md`, and its **timestep-level 2-expert MoE** requires only one 14B expert resident at a time (`t >= 875` / `900` high-noise, then one monotonic swap to low-noise **[REPO-DOC]**), fitting 15,872 MiB at `Q4_K_M` (9.65 GB expert + 3,584 MiB activations ≈ 13,234 MiB **[REPO-DOC]**). For synchronized audio+video, LTX-2.5 Distilled is the only candidate with a fully specified AV-DiT, BF16 audio/cross-modality attention rule and 48 kHz BWE vocoder in repo docs **[REPO-DOC]**, but its license has derivative obligations. HunyuanVideo 1.5 is a smaller 8.3B alternative if the Wan A14B dual-expert streaming complexity is deferred; all of its numbers are **[KNOWLEDGE — UNVERIFIED]**.

**Candidate pipeline components (video):**
- **Text encoder**: `umT5-XXL` (24L encoder-only, `shared_pos=false`, `text_len=512`) for Wan 2.2 **[REPO-DOC]**; Gemma 4 12B + multi-layer feature extractor + 1D connector for LTX-2.5 **[REPO-DOC]**; VLM TE for HunyuanVideo 1.5 **[UNVERIFIED]**.
- **DiT**: Wan 3D-RoPE `(44,42,42)` FP64 phase accumulation, 6-way FP32 AdaLN, `(1,2,2)` Conv3d patchify, up to 75,600 tokens at `1280×720×81f` **[REPO-DOC]**; LTX-2.5 48-block asymmetric dual-stream with 1D continuous-time `A↔V` RoPE anchored to `frame_rate=24.0` **[REPO-DOC]**.
- **VAE**: Wan2.1 `4×8×8` 16ch (`F % 4 == 1`) or Wan2.2 `4×16×16` 48ch (`1280×704`, `F % 4 == 1`, `CACHE_T=2` causal Conv3d) **[REPO-DOC]**; LTX-2.5 `8×32×32` 128ch `ConvVAE` (`F % 8 == 1`) **[REPO-DOC]**.
- **Vocoder**: none for Wan 2.2; `LTX2VocoderWithBWE` (BigVGAN v2 `snake`) → 48 kHz stereo PCM for LTX-2.5 **[REPO-DOC]**.

---

## 2. Existing Strata kernels and infrastructure to reuse

All paths below exist in this fork at the design base; no new backend is required to start.

| Existing asset | Reuse in media pipeline | Evidence |
| :--- | :--- | :--- |
| `engine/src/kfd_native/` — `KfdDriver`, `VramAllocator`, `pm4_ib_engine.hpp`, `sdma_v6_engine.hpp`, `hsaco_elf_loader.hpp`, `kfd_sdma_pipeline.hpp` | Phase-isolated VRAM alloc/free, PM4 compute ring + static IB dispatch, SDMA v6 double-buffered block streaming, direct ELF load (no HIP/ROCr in the media path) | `docs/RX7800XT_UNIFIED_MEDIA_ENGINE_DESIGN.md` §2–3 |
| `engine/src/kfd_native/kfd_hetero_2gpu.hpp`, `cuda_ffn_sm86.cu`, `docs/KFD_2GPU_RELAY.md` | 2-GPU FFN/attention offload to RTX 3060 `sm_86`; heterogeneous slot planner and zero-replay relay precedent | `docs/NEXT_ACTION.md` real HW records |
| `engine/include/strata/core/infinity_cache_tiling_planner.hpp`, `proofs/lean/Rx7800xtMallSwizzle.lean` | MALL-friendly swizzled tile schedule (`G=8/16`) for weight-resident GEMMs and VAE tile staging | `docs/RX7800XT_UNIFIED_MEDIA_ENGINE_DESIGN.md` §3.1; `docs/NEXT_ACTION.md` |
| `engine/include/strata/prefill/` (`fused_tile_rule.hpp`, `gdn_chunk.hpp`, `paged_kv.hpp`) + `engine/src/kfd_native/kfd_pf64_prefill.hpp` | Tiled online-softmax FlashAttention and FP64 phase math precedent for Wan 3D RoPE `(44,42,42)` | `docs/MEDIA_MODEL_SPEC_WAN_2_2.md` §2.2 |
| `engine/src/image/vae/safetensors_lite.hpp` | Zero-copy safetensors header/offset reader for DiT/VAE/TE weights (GGUF reader in `engine/src/artifact/gguf_reader.cpp` complements it) | `engine/src/image/vae/` |
| `terminal/tools/image/gate/` (`dit_ref.py`, `vae_ref.py`, `te_ref.py`, `sampler_ref.py`, `test_*`) | Bit-exact CPU reference harness (noise tables, RoPE SHA, sampler float32 loop, VAE decode) for offline regression gates | `terminal/tools/image/gate/test_sampler_ref.py`, `test_qi21_sampler.py` |
| `terminal/tools/image/sdcpp_native/qwen_image_2_1_native.hpp`, `sdcpp_vae/`, `sdcpp_noise/` | Existing native DiT / VAE / deterministic Philox noise implementations to generalize | `terminal/serve/images.py` header comment |
| `terminal/serve/images.py` + `terminal/serve/test_images.py` + `terminal/serve/test_mcp_media.py` | Serving contract (`POST /v1/images/generations`, `gpu_policy` keep/shrink/unload/auto, `max_n`, `max_side`), process-per-job VRAM release | `terminal/serve/images.py` |
| `tools/vram_ram_packer_512k.py` (`secondary_gpu_vram_mib`) | Extend packer's 2-GPU VRAM/RAM accounting with media phase arenas | `tools/vram_ram_packer_512k.py` |
| `proofs/lean/StrataMediaEngineProofs.lean` | Lean 4 proofs for media phase arena / tile invariants | `docs/RX7800XT_UNIFIED_MEDIA_ENGINE_DESIGN.md` header |

---

## 3. Generic model- and quantization-independent kernels needed

The guiding constraint: **RDNA3 (`gfx1101`) has no hardware FP8/NVFP4 MMA**. Every quant pack reduces to BF16/FP16 WMMA tiles (`v_wmma_f32_16x16x16_bf16`/`f16`) with weight dequant in VGPRs; the same kernel must accept Q4_K_M, Q5_K_M, Q8_0, INT8-ConvRot and BF16 without model-specific specializations **[REPO-DOC]** `docs/RX7800XT_UNIFIED_MEDIA_ENGINE_DESIGN.md` §3.1.

| # | Kernel / library family | Generic contract (model- & quant-independent) | Notes from repo specs |
| :--- | :--- | :--- | :--- |
| 1 | **GEMM** | `C[M,N] = dequant(W[q,N,K]) · X[M,K]` with tile `(BM,BN,BK)`, MALL X-group swizzle, fused bias/AdaLN scale, WMMA BF16/FP16; quant tag as a runtime dequant functor | Shared across all DiT/TE/VAE linears; keep norms, modulation and `time_text_embed` in BF16/FP32 **[REPO-DOC]** |
| 2 | **Attention** | Tiled online-softmax FlashAttention over `(Q,K,V, mask, rope_meta)` in `O(L)` VRAM; supports causal prefix mask, full 3D joint attention, cross-attention, and BF16 high-precision audio/cross-modality path | `Qwen-Image` hybrid-granularity causal + timestep-invariant prefix KV cache (0.5 MiB/tok BF16, 1.0625 GiB Q8_0 / 0.5625 GiB Q4_0 per 4,096 tokens **[REPO-DOC]**); Wan up to 75,600 tokens **[REPO-DOC]**; LTX audio attn BF16 mandatory **[REPO-DOC]** |
| 3 | **Convolution** | `Conv2d`/`Conv3d` im2col-free direct tiling + `CausalConv3d` with `CACHE_T` frame ring; generic dilation/padding/group/stride descriptor | Wan `CACHE_T=2` keeps VAE peak independent of `F` **[REPO-DOC]**; LTX `ConvVAE` mandatory over `DiffVAE` **[REPO-DOC]** |
| 4 | **Norm / modulation** | Fused RMSNorm + QK-Norm + FP32 AdaLN (`norm(x).fp32 * (1 + scale) + shift`), parameterized by number of modulation chunks (1/2/6/9) | Qwen shared `modulation.1.weight` emits scale+gate only **[REPO-DOC]**; Wan 6-way FP32 AdaLN **[REPO-DOC]**; LTX 9 precomputed distilled sigmas **[REPO-DOC]** |
| 5 | **RoPE** | Unified multi-axis rotary kernel `(cos,sin)` generated from axis splits and an FP64 phase accumulator; axis config `[16,56,56]` (Qwen 2.1 mRoPE), `[44,42,42]` (Wan 3D), `(x,y,t)` + 1D continuous-time audio `(t)` (LTX) | Wan `rope_apply` forces FP64 to prevent long-sequence phase drift **[REPO-DOC]** |
| 6 | **Sampler / scheduler** | **Implemented in this wave**: `engine/include/strata/media/flow_scheduler.hpp` — fixed sigma tables, uniform + resolution-dependent shift, sd.cpp-compatible discrete-flow Euler step, Euler/Heun/order-2 multistep, CFG guidance, sigma→timestep and MoE boundary crossing | Offline C++23 unit tests `engine/tests/media_flow_scheduler_test.cpp` |
| 7 | **VAE tiling** | **Implemented in this wave**: `engine/include/strata/media/vae_tile_planner.hpp` — feathered 2D tile grid with border discard + FP32 partition-of-unity blend, VRAM budget selection, 3D causal frame chunking with `CACHE_T` continuity, `4n+1` frame validation | Offline C++23 unit tests `engine/tests/media_vae_tile_planner_test.cpp` |
| 8 | **Streaming / audio chunks** | **Implemented in this wave**: `engine/include/strata/media/audio_chunk_planner.hpp` — token→PCM sample chunk planner with overlap-add window/hop and final flush, A/V continuous-time sync anchor | Offline C++23 unit tests `engine/tests/media_audio_chunk_planner_test.cpp` |
| 9 | **Weight streamer** | `SdmaBlockStreamer`: `O_DIRECT` → pinned GTT (2 host rings) → SDMA v6 → 2 VRAM rings, overlapping block `i+1` prefetch with compute on block `i`; zero page-cache duplication under 0 B swap | Enables LTX-2.5 `Q4_K_M` (13.58 GB) on 16 GB VRAM **[REPO-DOC]** |

**Why C++23 header-only pure libraries for items 6–8:** they are independent of GPU, HIP/ROCm, CUDA, quant layouts and model checkpoints; they can be shared by `kfd_native`, `sd-cli` native patches and host tools alike; they carry zero runtime cost until called and change no existing default behavior ("pure library", no default-OFF flag needed).

---

## 4. Phase-isolated 2-GPU split plan (RX 7800 XT 16 GB + RTX 3060 12 GB, 32 GB RAM)

Hardware: RX 7800 XT headless cap **15,872 MiB** (display **15,360 MiB**), RTX 3060 **12,288 MiB** (`sm_86`) on OCuLink Gen3 x4, 32 GiB host RAM, swap 0 B. Treat the two cards as **two disjoint phase arenas**, not a single flat 28 GB address space: each phase owns its weights on one card, the other card is either idle or holds a small independent sidecar (TTS / text encoder / VAE tile buffer). Cross-GPU tensor traffic is limited to compact conditioning tensors (<64 MiB) and optional FFN/attention block results over the existing `KFD_2GPU_RELAY` path; no intermediate full-resolution latent ping-pong across Gen3 x4.

| Phase | RX 7800 XT (`gfx1101`, 15,872 MiB) | RTX 3060 (`sm_86`, 12,288 MiB) | Host RAM / I/O |
| :--- | :--- | :--- | :--- |
| **0 — Index** | none | none | `safetensors_lite.hpp` / GGUF header + tensor hash plan, `O_DIRECT` offsets, **0 tensor allocations** |
| **1 — Text / VL encoder** | Qwen2.5-VL-7B Q4_K_M ~4.5 GB **[ESTIMATE]** (or umT5-XXL Q4_K_M 3.66 GB / Gemma 4 Q4_K 8.38 GiB **[REPO-DOC]**) + ≤2,048 MiB KV/act | idle, or **TTS sidecar** (Qwen3-TTS 1.7B INT4 ~1.0 GB **[ESTIMATE]**) for concurrent voice output | tokenizer + ≤64 MiB condensed prompt embedding; **hard barrier**: unmap + `madvise(MADV_DONTNEED)` |
| **2 — DiT denoise** | **Image first target** Z-Image-Turbo 6B FP8 ~6 GB or Q4 ~3.5 GB **[ESTIMATE]**; **image quality target** Qwen-Image-2512 20B Q4 ~11–13 GB **[ESTIMATE]**, or existing Qwen-Image-2.1 Q8_0 7.64 GB **[REPO-DOC]**; **video** Wan2.2 TI2V-5B Q8_0 5.40 GB or A14B single expert Q4_K_M 9.65 GB **[REPO-DOC]**; prefix/self-attn KV + activations ≤2.5–3.5 GiB | **Optional split** for DiT FFN/attention on `sm_86` using `kfd_hetero_2gpu.hpp` relay: offload a fixed subset of FFN experts/blocks (~2–4 GB), keeping cross-GPU bytes per step bounded; or hold high-noise expert prefetch staging | `SdmaBlockStreamer` pinned GTT only for streamed packs (LTX-2.5 `Q4_K_M`, Wan expert switch); **zero simultaneous dual-expert RAM residency** |
| **2b — MoE expert switch (Wan A14B)** | free high-noise expert VRAM + host pages, then stream low-noise expert ONCE at `t < 875`/`900` **[REPO-DOC]** | unused (never hold both experts in 32 GB RAM) | 1 monotonic `O_DIRECT` → SDMA v6 transfer; flush any TeaCache/MagCache state at the boundary **[REPO-DOC]** |
| **3 — Upscaler (LTX-2.5 only)** | x2 spatial latent upscaler 1.00 GB **[REPO-DOC]** → 3-step Stage-2 distilled schedule | idle | hard barrier before Phase 4 |
| **4 — VAE decode / vocoder** | Tiled 2D VAE (e.g. 512 px tile / 384 stride, 16 px border discard, FP32 blend **[REPO-DOC]**) or 3D causal VAE with `CACHE_T=2` ring (≤4,096 MiB tile arena) | Audio VAE 0.36 GB + 48 kHz BWE vocoder **[REPO-DOC]** or TTS vocoder (~0.1–0.3 GB **[ESTIMATE]**) in parallel with video decode | tile weight accumulator + final PNG / MP4 (H.264/HEVC + AAC/FLAC 48 kHz) / WAV |

**Hard rules:**
1. **Phase barrier**: no Phase `N+1` allocation until Phase `N` VRAM is unmapped (`kfd_driver.hpp` `unmap_memory_from_gpu` + `free_memory`) and host pages released; `vm.swappiness=0`, swap 0 B, `STRATA_DRIVE_TEMP` unset.
2. **No full-video latent host staging**: `CACHE_T=2` streaming means peak VRAM is independent of frame count `F`.
3. **TTS concurrency**: because Qwen3-TTS/Kokoro are <1 GB INT4, a TTS job can share the RTX 3060 during image Phase 2 without touching RX 7800 XT VRAM; audio frame/chunk planner emits 48 kHz PCM incrementally.

---

## 5. GUI / host integration points

| Surface | Existing anchor | Extension for new models |
| :--- | :--- | :--- |
| HTTP generation endpoint | `POST /v1/images/generations` in `terminal/serve/images.py`; `terminal/serve/test_images.py`, `test_mcp_media.py` | Add `model` selector (`z-image-turbo`, `qwen-image-2512`, `flux2-klein`, plus existing `qwen-image-2.1-turbo`) and `mode` (`t2i`/`i2i`/`t2v`/`i2v`/`tts`); preserve `gpu_policy` (`auto`/`keep`/`shrink`/`unload`) and `response_format` (`b64_json`/`url`) |
| Unified media endpoint (design contract) | `docs/RX7800XT_UNIFIED_MEDIA_ENGINE_DESIGN.md` §4: `POST /v1/media/generate`, SSE progress `{phase, step, total_steps, vram_mib, rss_mib, swap_bytes}` | Same schema extended for `tts` (chunk index, sample rate) and `video` (`num_frames`, `fps`); SSE drives live GUI telemetry |
| Native control / single-flight | `app/host/src/lib/native.ts`, `app/host/tests/native-action.test.mjs`, `app/host/server/native-control-health.mjs` | Reuse in-flight POST dedup and cancel coalescing for media start/stop so double-click cannot overlap phase transitions |
| Desktop telemetry ring | `app/host/src/components/rx7800xt/Rx7800XtContextRing.tsx` | Render media phase + `vram_mib` + `swap_bytes` guard (0 B invariant) alongside LLM context telemetry |
| Setup / model picker | `terminal/tools/image/install.py`, `tools/image/qimage.py` | Model card verification (size, license, quant), SHA pin, and `max_side`/VRAM-cap planner before enabling a new model |
| Offline parity gates | `terminal/tools/image/gate/test_sampler_ref.py`, `test_vae_ref.py`, `test_dit_ref.py`, `test_te_ref.py` | Extend reference vectors to new models; **no GPU needed** for scheduler/tile/chunk math tests |

---

## 6. Phased implementation order and measurement gates

All gates below are **pass/fail conditions to be measured later on real hardware**; no performance target or speedup is claimed here. `GPU NOT RUN` for this wave.

| Phase | Scope | Offline gate (CPU-only, done in this wave) | Hardware gate (future, not run) |
| :--- | :--- | :--- | :--- |
| **P0 — Generic math** | `flow_scheduler.hpp`, `vae_tile_planner.hpp`, `audio_chunk_planner.hpp` + standalone C++23 tests | compile clean with `g++ -std=c++23 -Wall -Wextra -Werror`; all assertions PASS; patch apply/reverse PASS; API-only push | n/a |
| **P1 — Z-Image-Turbo bring-up** | Reuse existing `sd.cpp` / native DiT path; text-to-image + license **[VERIFIED-HF-API-2026-12-30]**, verify remaining card sizes/architecture/GGUF pack **[KNOWLEDGE — UNVERIFIED]**; wire `flow_scheduler` + `vae_tile_planner` | CPU scheduler/tiling parity against `terminal/tools/image/gate/sampler_ref.py` and existing VAE ref | `1024×1024` T2I, `swap == 0 B`, `peak VRAM ≤ 15,872 MiB`, bit-exact vs sd.cpp reference at matched seed/sigma, no tile seams; record latency (no target here) |
| **P2 — Qwen-Image-2512 / Qwen-Image-Edit-2511** | text-to-image / image-to-image edit + `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**; verify 20B DiT / 7B VLM / VAE sizes and packs **[KNOWLEDGE — UNVERIFIED]**; 4-phase arena; MMDiT prefix KV cache; feathered RGBA VAE | phase budget planner unit tests; alpha-floor + RGBA preservation tests | `1024×1024` and `2048×2048` T2I/I2I/RGBA; `swap == 0 B`; cap compliance; visual/text-render quality eval |
| **P3 — TTS sidecar** | Qwen3-TTS 1.7B/0.6B Japanese + voice-clone + `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**; Kokoro-82M card **[UNVERIFIED]**; streaming chunk planner; 48 kHz PCM output | chunk coverage/overlap-add partition-of-unity tests; deterministic flush tests | audio continuity at chunk boundaries, no clicks, `swap == 0 B`, RTX 3060 sidecar coexists with RX image job |
| **P4 — Wan 2.2 video** | Reuse `docs/MEDIA_MODEL_SPEC_WAN_2_2.md`; `TI2V-5B` first, then `A14B` MoE single-swap; 3D causal VAE `CACHE_T=2`; FP64 3D RoPE | `F % 4 == 1`, `1280×704`, cache continuity, MoE boundary crossing tests | `1280×704×121f` (5B) and `832×480×81f` / `1280×720×81f` (A14B Q4_K_M); `swap == 0 B` across expert swap; exact token/latent parity vs reference |
| **P5 — LTX-2.5 AV + 2-GPU split** | Reuse `docs/MEDIA_MODEL_SPEC_LTX_2_5.md`; SDMA v6 block streaming; BF16 audio/cross-modality attn; ConvVAE + BWE vocoder; optional `kfd_hetero_2gpu` FFN offload | SDMA ring descriptor tests, A/V sync anchor tests | `960×544×121f` distilled 8-step + Stage-2 upscale; lip/transient sync check; `swap == 0 B`, VRAM cap |
| **P6 — GUI + HunyuanVideo 1.5** | Host SSE progress, context ring, model picker; verify HunyuanVideo 1.5 card **[UNVERIFIED]** before scheduling | host JS unit tests for progress schema, native action dedup | E2E desktop generation + A/B on matched seeds/prompts; record (do not assume) throughput |

**Global adoption gates (from `AGENTS.md`):** zero unintended SSD spill / OS swap (`0 B`), `KLD ≤ 0.006` where a logit-comparable text encoder is involved, Needle 3/3 for the coexisting LLM path, deterministic output hashes on fixed seed, and no deletion of `docs/history/`, `docs/bench-results/`, `docs/research/` or `PROGRESS.md`.

---

## 7. Verified primary-source notes and remaining unverified claims ledger

### 7.1 Verified by Muse via Hugging Face API (2026-12-30) — **[VERIFIED-HF-API-2026-12-30]**

| HF repo id | Verified task / capability | Verified license | Scope of verification |
| :--- | :--- | :--- | :--- |
| `Qwen/Qwen-Image-2512` | text-to-image | `apache-2.0` | Repo id, task, license only (no editing claim) |
| `Qwen/Qwen-Image-Edit-2511` | image-to-image (edit) | `apache-2.0` | Repo id, task, license only |
| `Tongyi-MAI/Z-Image-Turbo` | text-to-image | `apache-2.0` | Repo id, task, license only (no editing claim) |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | voice-clone, languages incl `ja` | `apache-2.0` | Repo id, capability, license; CustomVoice / VoiceDesign variants also `apache-2.0` |
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | voice-clone, languages incl `ja` | `apache-2.0` | Repo id, capability, license; CustomVoice / VoiceDesign variants also `apache-2.0` |
| `Wan-AI/Wan2.2-T2V-A14B` | text-to-video | `apache-2.0` | Repo id, task, license only |

These notes replace the earlier `UNVERIFIED` tags on the exact facts above in §1, §8.2 and in `app/host/server/media-catalog.mjs`. **No weight sizes, quant pack filenames, SHA pins, VRAM measurements or runtime quality claims were verified by the HF API call.**

### 7.2 Remaining unverified claims (must be resolved before download / hardware run)

1. **Qwen-Image-2512 / Qwen-Image-Edit-2511**: exact DiT param count (~20B), Qwen2.5-VL-7B TE identity, VAE channels/scale, native resolution grid, distilled/fixed sigma schedule, GGUF pack availability and SHA — **[KNOWLEDGE — UNVERIFIED]**.
2. **Z-Image-Turbo**: exact 6B DiT topology (S3-DiT), exact text encoder identity/size, VAE compression, 8-step sigma table, editing/inpainting support, GGUF pack availability — **[KNOWLEDGE — UNVERIFIED]**.
3. **FLUX.2 Klein**: 4B/9B variants, exact TE (T5/Qwen class), VAE channel count, Apache-2.0 license — **[KNOWLEDGE — UNVERIFIED]**.
4. **Qwen3-TTS 1.7B / 0.6B Base**: exact checkpoint sizes, codec/Talker architecture, sample rate, GGUF/qwentts.cpp pack availability and Japanese voice quality — **[KNOWLEDGE — UNVERIFIED]** (capability + license are **[VERIFIED-HF-API-2026-12-30]**).
5. **Kokoro-82M**: exact 82M param split, ISTFTNet vocoder, Japanese support, Apache-2.0 code and voice dataset consent terms — **[KNOWLEDGE — UNVERIFIED]**.
6. **Pocket TTS**: everything (param count, architecture, license, Japanese, voice cloning, sample rate, streaming API) — **[KNOWLEDGE — UNVERIFIED]**.
7. **HunyuanVideo 1.5**: 8.3B DiT, VLM TE identity, VAE compression, exact license, sd.cpp support — **[KNOWLEDGE — UNVERIFIED]**.
8. **Wan 2.2 / LTX-2.5 / Qwen-Image-2.1**: sizes/topology from repo docs cited inline **[REPO-DOC]**, but no upstream quant-pack re-check; `Wan-AI/Wan2.2-T2V-A14B` task + license now **[VERIFIED-HF-API-2026-12-30]**, and `I2V-A14B` / `TI2V-5B` remain **[REPO-DOC]** / **UNVERIFIED** respectively.

No network access beyond `api.github.com` (for pushing via `gh_commit.py`) was used in this wave, and no GPU was run.

---

## 8. Followup amendment (pen decisions, 2026-12-30 14:59–15:01 JST)

> This section supersedes §1.2's TTS runner-up, §1.3's video scope, and §5's "native engine plan" where they conflict with pen's later decisions. **No in-Strata DiT / VAE / vocoder implementation.** Integrate the current best *existing* backends and verify claims from primary sources; report unverified claims honestly.

### 8.1 Mandatory conditions (owner)

| Modality | Hard condition from pen | Consequence |
| :--- | :--- | :--- |
| **Image** | txt2img **plus editing** (img2img / inpainting / instruction editing) is a condition for the primary candidate | Fixed-T2I-only models cannot be primary; editing capability must be verified from the model card / official README before choosing |
| **TTS** | **Japanese + voice cloning are mandatory**; recent small models are expected, fixed-voice-only candidates must not be primary | Kokoro-82M is explicitly **dropped as primary**; Japanese and voice cloning must be confirmed from the official card, else marked `[UNVERIFIED]` and gated in code |
| **Video** | No resolution/length specified; pick the best realistic ceiling on RX 7800 XT 16 GB + RTX 3060 12 GB + 32 GB RAM | Quality ceiling = Wan 2.2 A14B (single-expert phase, Apache 2.0 `[REPO-DOC]`); A/V ceiling = LTX-2.5 Distilled `[REPO-DOC]` |
| **All** | GUI only; VRAM coexistence/exclusion with the LLM; do not waste time/money; no perf claims; GPU NOT RUN | Model/quant-independent integration layer + offline tests; no backend binary bundled, no hardware measurements |

### 8.2 Primary-source verification status (network constraint)

This workspace has **no outbound network except `api.github.com` for `gh_commit.py` pushes**. Therefore no Hugging Face model card, official repository README or LICENSE text could be fetched in this wave. Tag semantics here:

- **[REPO-DOC]** — stated in a spec file/fixture already inside `repo/` (e.g. `docs/MEDIA_MODEL_SPEC_WAN_2_2.md`, `docs/MEDIA_MODEL_SPEC_LTX_2_5.md`, `docs/MEDIA_MODEL_SPEC_QWEN_IMAGE_2_1.md`, `app/host/server/image-catalog.json`). Verified locally, not re-checked externally.
- **[VERIFIED-HF-API-2026-12-30]** — exact HF repo id, task/capability and `apache-2.0` license verified by Muse via Hugging Face API on 2026-12-30 (§7.1). Replaces the earlier `UNVERIFIED` tag on those specific facts; sizes/topology remain **[ESTIMATE]** / **[KNOWLEDGE — UNVERIFIED]**.
- **[PRIMARY-UNVERIFIED]** — known from public model cards / search snippets / agent knowledge but **not verified against a primary source in this session**. Must be checked on the official model card, official repo README and LICENSE before any download. All weight sizes marked `[ESTIMATE]` are byte algebra, not measurements.
- **[UNVERIFIED]** — neither repo-doc nor card checked (license, exact topology, quant availability unknown).

**Candidate decision table (minimum set requested by pen):**

| Modality | Primary | Runner-up | Dropped / conditional and why |
| :--- | :--- | :--- | :--- |
| **Image** | **Qwen/Qwen-Image-2512** (text-to-image, `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**, INT4 ~11–13 GB DiT `[ESTIMATE]`) + **Qwen/Qwen-Image-Edit-2511** (image-to-image edit, `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**) satisfy both T2I and pen's mandatory editing condition. Ready-to-wire repo baseline: **Qwen-Image-2.1-Turbo** 7.115B `[REPO-DOC]` with T2I/I2I/RGBA edit and pinned Q4/Q8 GGUF in `app/host/server/image-catalog.json` `[REPO-DOC]` | **Tongyi-MAI/Z-Image-Turbo** (text-to-image, `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**, 6B distilled, ~3.5–6 GB INT4/FP8 DiT `[ESTIMATE]`; editing support **PRIMARY-UNVERIFIED**); **FLUX.2 Klein** 4B/9B (Apache-2.0 **PRIMARY-UNVERIFIED**, TE-heavy) | T2I-only or unverified-edit packs cannot be primary under pen's editing condition |
| **TTS** | **Qwen/Qwen3-TTS-12Hz-1.7B-Base** and **Qwen/Qwen3-TTS-12Hz-0.6B-Base** (voice-clone, languages incl `ja`, `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**; CustomVoice / VoiceDesign also `apache-2.0`; ~3.4 GB / ~1.2 GB FP16 and ~1.0 GB / ~0.4 GB INT4 `[ESTIMATE]`) | **Chatterbox Multilingual** (multilingual + voice clone; exact size, Japanese and backend support **PRIMARY-UNVERIFIED**) | **Kokoro-82M** — **dropped as primary**: fixed style voices, no voice cloning; Japanese **PRIMARY-UNVERIFIED**. **Pocket TTS** — conditional: Japanese, voice cloning, license and size all **UNVERIFIED** |
| **Video** | **Wan-AI/Wan2.2-T2V-A14B** (text-to-video, `apache-2.0` **[VERIFIED-HF-API-2026-12-30]**; 14B active single-expert MoE, `Q4_K_M` 9.65 GB/expert `[REPO-DOC]`; no resolution/length ceiling imposed) | **Wan 2.2 TI2V-5B** (`Q8_0` 5.40 GB / `Q4_K_M` 3.43 GB, 1280×704 `[REPO-DOC]`); **LTX-2.5 Distilled** (`UD-Q3_K_XL` 12.00 GB, synchronized A/V + 48 kHz BWE vocoder, community license obligations `[REPO-DOC]`) | **HunyuanVideo 1.5** — alternative only: license, topology and sd.cpp support **PRIMARY-UNVERIFIED** |

### 8.3 Build-in-Strata vs integrate-existing-backend comparison

| Axis | Custom DiT/VAE/vocoder in Strata | **stable-diffusion.cpp (`sd-cli`)** | **qwentts.cpp / llama.cpp Qwen3-TTS** | **ComfyUI** |
| :--- | :--- | :--- | :--- | :--- |
| Heterogeneous 2-GPU (RX 7800 XT + RTX 3060) | Theoretical phase/split control (§4), needs full multi-GPU scheduler + relay from scratch | Sidecar/single-card only; native multi-GPU split **PRIMARY-UNVERIFIED / likely unsupported** | RTX 3060 sidecar while RX runs image/video; no split needed | External Python process; multi-GPU placement via env/CUDA/Vulkan **PRIMARY-UNVERIFIED** |
| GUI-only UX | Full native GUI, but must build all UI from scratch | Process-per-job behind Strata GUI; progress/error parsed from CLI | Process-per-job behind Strata GUI; WAV/PCM output | External node GUI (Python stack), not Strata-native |
| LLM VRAM coexistence / exclusion | Custom phase barriers + packer integration | Host `gpu_policy` keep/shrink/unload before spawn; process exit frees VRAM cleanly | Tiny sidecar fits RTX 3060, avoids RX/LLM contention | Python process lifetime + cached models obscure VRAM ownership |
| Model-follow speed | Poor: every new architecture/DiT/VAE/vocoder needs new kernels | Good: GGUF/quant packs land quickly in upstream sd.cpp | Good: GGML/GGUF Qwen3-TTS in upstream repo | Best: node/comfy packs follow releases fastest |
| Optimization leverage | Full stack control, but huge maintenance and no near-term bring-up | Integration layer + targeted fork for multi-GPU/FP8 dequant/MoE switch | Integration layer + streaming chunking | Integration layer only; fork means maintaining Python stack |
| Maintenance | Very high (DiT/TE/VAE/vocoder + quant + 2-GPU) | Moderate (CLI contract + GGUF packs) | Low–moderate | High (Python env, ROCm wheels, node graph compatibility) |
| Verification status | n/a | sd.cpp features from search snippets **PRIMARY-UNVERIFIED**; existing repo serving path `terminal/serve/images.py` **[REPO-DOC]** | qwentts.cpp / llama.cpp Vulkan/ROCm + 10-language claims **PRIMARY-UNVERIFIED** | ROCm support from search snippets **PRIMARY-UNVERIFIED** |

**Recommendation:** **integrate existing backends — `stable-diffusion.cpp` for image + video and `qwentts.cpp`/`llama.cpp` for TTS — behind a Strata-owned, model/quant-independent integration layer.** ComfyUI stays an optional alternative only if a required model cannot be served by sd.cpp; custom in-Strata DiT/VAE/vocoder implementation is explicitly rejected per pen's decision. This maximizes following current models and avoids duplicating upstream work while keeping placement, tiling/chunk planning, job scheduling and VRAM exclusion under Strata control.

### 8.4 Implemented integration layer (default-OFF, offline verified)

Pushed together with this design amendment:

- `app/host/server/media-integration.mjs` — backend/model catalog with `[REPO-DOC]` vs `[PRIMARY-UNVERIFIED]` tags; capability gating (Japanese / voice cloning / editing require `allowUnverified` when card confirmation is missing, with explicit warnings); `planVramPlacement` (LLM `keep`/`shrink`/`unload` exclusion, RX 15,872 MiB / RTX 12,288 MiB / RAM 32 GiB / 0-swap guard); CLI arg builder (`--vae-tiling`, `--image`, `--mask`, `--sigmas`, `--ref-audio`); `parseProgressLine`; single-flight `createMediaIntegration` with cancel, progress and error snapshots, injected `runner` (fake backend in tests).
- `app/host/server/index-routes-core.mjs` + `app/host/server/index.mjs` — `/api/media/config`, `/api/media/jobs`, `/api/media/start`, `/api/media/:id/cancel`, all 404 when `STRATA_MEDIA_STUDIO !== '1'`; no runner/binary is instantiated by default.
- `app/host/src/screens/MediaStudio.tsx`, `app/host/src/app/App.tsx`, `app/host/src/app/Sidebar.tsx`, `app/host/src/lib/features.ts` (`MEDIA_STUDIO_VISIBLE = false`), `app/host/src/lib/router.ts`, `app/host/src/lib/client.ts` — GUI entry for image gen/edit, TTS, video with model/quant selection, VRAM policy and job progress/error display; hidden by default until a real backend runner is attached.
- `app/host/tests/media-integration.test.mjs` — **8/8 offline `node --test` checks PASS** (no GPU, no process spawn, no localhost bind); plus the 3 C++20/23 offline header test suites in §3 items 6–8.

**Cannot be done in this environment (not mixed with the above):** bundling `sd-cli` / `qwentts.cpp` / ComfyUI binaries; downloading or verifying upstream model cards, official READMEs and LICENSE files (no network); any GPU run, VRAM measurement, latency or quality claim. **Remaining work:** attach and smoke-test real backend binaries on target hardware, confirm primary-source claims for each primary/runner-up candidate, download SHA-pinned packs, wire the GUI flag and host runner once verified, then run the hardware gates in §6.

### 8.5 Optimization split

- **Model/quant-independent integration layer (owned by Strata, done/planned here):** flow sigma scheduling, feathered VAE tiling and 3D frame chunking, audio crossfade chunk planning, A/V sync anchors (`flow_scheduler.hpp`, `vae_tile_planner.hpp`, `audio_chunk_planner.hpp`); backend placement via `gpu_policy` keep/shrink/unload, single-flight job scheduling, progress/error abstraction, model/quant selection with verification gating, cache/phase release between jobs.
- **Backend-fork-only optimizations (listed, not implemented):** heterogeneous 2-GPU phase/FFN split inside `stable-diffusion.cpp`; Wan A14B single monotonic MoE expert swap and `SdmaBlockStreamer`; RDNA3 FP8→BF16/FP16 dequant WMMA path; VL text-encoder + RGBA editing pipeline in sd.cpp; qwentts.cpp ROCm/streaming audio chunk output. Each requires a fork of the upstream backend and is tracked separately from the integration layer.

### 8.6 Wave 32 integration status (real runner + verified GUI catalog)

Following the 2026-12-30 primary-source verification (§7.1), wave 32 implemented two further integration-layer items on top of §8.4, still behind the double default-OFF gate `STRATA_MEDIA_STUDIO=1` + `STRATA_MEDIA_RUNNER=real`:

1. **Real backend runner** (`app/host/server/media-runner.mjs`): `discoverBackend` resolves an explicit configured path (`STRATA_SDCPP_BIN` / `STRATA_QWENTTS_BIN` or `STRATA_MEDIA_BIN_DIR`) or common Linux install directories; `createRealMediaRunner` spawns the discovered binary with `STRATA_DRIVE_TEMP` stripped, line-buffers stdout/stderr into `onProgress`, extracts output paths, sends SIGTERM→SIGKILL on cancel, and maps spawn/exit failures to plain-language messages (not found, permission denied, OOM, model load, GPU init, bad option, exit code). The injected fake runner remains for offline tests; no binary is bundled.
2. **Model/backend management in the GUI** (`app/host/server/media-catalog.mjs`, `media-integration.mjs`, `index-routes-core.mjs`, `app/host/src/screens/MediaStudio.tsx`): catalog entries carry the **[VERIFIED-HF-API-2026-12-30]** HF repo ids, tasks and `apache-2.0` licenses (§7.1) while all other entries keep their `[PRIMARY-UNVERIFIED]` / `[UNVERIFIED]` / `[REPO-DOC]` tags; local download-state ledger (no network downloader in this build), disk/VRAM/RAM fit checks for RX 15,872 MiB + RTX 12,288 MiB + RAM 32 GiB, `/proc/meminfo`-backed 0 B swap guard that refuses job starts when swap is active, backend binary discovery status, and `/api/media/models`, `/api/media/models/check-fit`, `/api/media/download-state` routes gated by `STRATA_MEDIA_STUDIO=1`.

**Still outstanding (not done here):** downloading SHA-pinned GGUF packs, attaching real `sd-cli` / `qwentts` binaries on target hardware, GPU/VRAM/latency/audio quality measurements, and resolving every remaining item in §7.2 from primary sources. **GPU NOT RUN; no performance claims.**
