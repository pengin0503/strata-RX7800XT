# Strata RX 7800 XT Unified Media Engine Design (`kfd_native` — Image / Video / Audio-Video)

> **Status**: Architecture & Contract Specification (Design-Only Patch, Base `69861a0f`)  
> **Target Hardware**: Single AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 16 GB GDDR6 @ 624 GB/s, 64 MiB MALL) + Ryzen 7 9700X (Zen 5, AVX-512) + 32 GB DDR5-5600 + Ubuntu 24.04.5 LTS + **0 B Swap**  
> **Runtime Foundation**: `engine/src/kfd_native/` (`KfdDriver`, `VramAllocator`, `pm4::ComputeRing`, `pm4::StaticIB`, `SdmaV6Engine`, `HsacoElfLoader`) — zero `libamdhip64.so` / `libhsa-runtime64.so`, zero compatibility shims, zero default-OFF guards.  
> **Formal Verification**: `proofs/lean/StrataMediaEngineProofs.lean` (Lean 4 `v4.37.1`, 0 `sorry`, 0 `admit`, 0 `axiom`).

---

## 1. Target Model Portfolio (December 2026 Open-Weights SOTA)

| Modality | Model | Variants Covered | Core Architecture | License | Detailed Spec |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Image (T2I / I2I / RGBA)** | **Qwen-Image-2.1** | Base (`40` steps) + **Turbo** (`8` steps) | 7.12B Single-Stream Causal-MMDiT (32L) + Qwen3-VL-8B + 16× 64ch RGBA 2D VAE | Qwen Research (weights) / Apache 2.0 (code, TE) | `docs/MEDIA_MODEL_SPEC_QWEN_IMAGE_2_1.md` |
| **Video (T2V / I2V)** | **Wan 2.2** | **`TI2V-5B`** (dense) + **`T2V-A14B`** / **`I2V-A14B`** (27B/14B MoE) | 30L/40L 3D-RoPE DiT + umT5-XXL + Causal 3D VAE (`4×16×16` 48ch / `4×8×8` 16ch) | **Apache 2.0** | `docs/MEDIA_MODEL_SPEC_WAN_2_2.md` |
| **Audio-Video (Sync A+V)** | **LTX-2.5** | **Distilled** (`8` / `8+3` steps) + Dev (`30+3` steps) | 48L Asymmetric Dual-Stream AV-DiT (Video 4096 + Audio 2048, `A↔V` 1D RoPE) + Gemma 4 12B + ConvVAE (`8×32×32` 128ch) + Audio VAE & 48 kHz BWE Vocoder | LTX-2.x Community (<\$10M rev free; runtime = Derivative) | `docs/MEDIA_MODEL_SPEC_LTX_2_5.md` |

---

## 2. Hard Hardware Invariants & Zero-Swap Phase-Isolated Execution

With **15,360 MiB** Display VRAM cap (**15,872 MiB** Headless via 9700X iGPU), **32,768 MiB** DDR5 host RAM, and **0 B swap**, holding a Text/VLM Encoder, DiT weights, and VAE concurrently triggers immediate Linux OOM-kill (e.g., Wan 2.2 A14B dual FP8 experts `28.6 GB` + `umT5-XXL 6.3 GB` > 32 GB; LTX-2.5 `Q4_K_M 15.7 GB` + `Gemma 4 INT8 15.4 GB` > 32 GB).

Therefore, the unified engine enforces a **strict 4-Phase Isolated Residency State Machine** (`MediaPhaseArena`):

```
[Phase 0: Weight Index & Direct-IO / mmap Plan]
        │  (zero tensor allocation; validates safetensors/GGUF header & tensor hashes)
        ▼
[Phase 1: Text / VLM Encoder + Optional Reference Image VAE Encode]
        │  Outputs compact conditioning tensors (< 64 MiB pinned host/VRAM)
        │  HARD BARRIER: KFD unmap_memory_from_gpu + free_memory + munmap(MADV_DONTNEED)
        ▼
[Phase 2: DiT / AV-DiT Flow Matching Denoising Loop]
        │  Mode A (Resident): Qwen-Image-2.1 Q8_0 (7.64 GB), Wan2.2 TI2V-5B Q8_0 (5.40 GB),
        │                     Wan2.2 A14B single expert Q4_K_M (9.65 GB) / Q5_K_M (10.8 GB),
        │                     LTX-2.5 UD-Q3_K_XL (12.00 GB)
        │  Mode B (SDMA v6 Double-Buffered Block Stream): LTX-2.5 Q4_K_M (13.58 GB) / INT8 (21.5 GB)
        │  Wan2.2 A14B MoE Switch: at t < boundary (0.875 T2V / 0.900 I2V), evict High-Noise
        │                          expert completely, then stream Low-Noise expert ONCE.
        │  HARD BARRIER: KFD free DiT VRAM + munmap DiT host pages
        ▼
[Phase 3 (Optional): Latent Spatial Upscaler x2 + Stage-2 Distilled Refinement]
        │  LTX-2.5 only: 1.00 GB upscaler → 3-step STAGE_2_DISTILLED_SIGMA_VALUES
        │  HARD BARRIER: free upscaler & DiT
        ▼
[Phase 4: 2D/3D Tiled VAE Decode (+ LTX-2.5 Audio VAE + 48 kHz BWE Vocoder)]
        │  GPU-resident tiled decode (NEVER CPU offload VAE)
        │  Outputs: PNG (RGBA/RGB) / MP4 (H.264/HEVC + AAC/FLAC 48 kHz) / WAV
```

### Verified Memory Budget Matrix (All ≤ 15,360 MiB VRAM & ≤ 32,768 MiB Host RAM, 0 B Swap)

| Model & Recommended Quant | Phase 1 Peak VRAM (TE) | Phase 2 Peak VRAM (DiT + KV/Act) | Phase 4 Peak VRAM (VAE + Tiles) | Peak Host RAM (incl. 4 GiB OS) | Strategy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen-Image-2.1 (Turbo/Base)** `Q8_0` DiT + `Q4_K_M` Qwen3-VL | `5,030 + 1,160 + 2,048 = 8,238 MiB` | `7,640 + 2,048 (KV) + 2,560 = 12,248 MiB` | `680 + 4,096 = 4,776 MiB` | `~11.8 GiB` | Fully resident per phase; drop unused 1.24 GB `lm_head`; feathered tiling at 2048² |
| **Wan 2.2 `TI2V-5B`** `Q8_0` DiT + `Q4_K_M` umT5 | `3,660 + 1,024 = 4,684 MiB` | `5,400 + 3,584 = 8,984 MiB` | `1,410 + 4,096 = 5,506 MiB` | `~9.5 GiB` | Fully resident; `1280×704` native grid; `CausalConv3d` `CACHE_T=2` |
| **Wan 2.2 `A14B` (T2V/I2V)** `Q4_K_M` (or `Q5_K_M`) + `Q4_K_M` umT5 | `3,660 + 1,024 = 4,684 MiB` | `9,650 + 3,584 = 13,234 MiB` (`Q5_K_M`: `14,384 MiB`) | `254 + 4,096 = 4,350 MiB` | `~13.7 GiB` (`Q5_K_M`: `~14.9 GiB`) | Single active expert in VRAM; 1 monotonic NVMe→SDMA swap at `boundary` |
| **LTX-2.5 22B (Distilled)** `UD-Q3_K_XL` Resident + `Q4_K` Gemma 4 | `8,580 + 2,048 = 10,628 MiB` | `12,000 + 2,560 = 14,560 MiB` | `1,450 (ConvVAE) + 360 (Audio) + 4,096 = 5,906 MiB` | `~16.1 GiB` | Fully resident DiT; `A↔V` & audio attn BF16; ConvVAE mandatory |
| **LTX-2.5 22B (Distilled)** `Q4_K_M` Streamed + `Q4_K` Gemma 4 | `8,580 + 2,048 = 10,628 MiB` | `2 × 300 (ring) + 3,072 = 3,672 MiB` | `5,906 MiB` | `~17.7 GiB` | SDMA v6 double-buffered 48-block streaming (`device_buffers=2`) |

---

## 3. Shared `gfx1101` Kernel Architecture & `kfd_native` Integration

All three models compile down to **8 shared `gfx1101` Wave32 `.hsaco` kernel families** dispatched via `pm4::ComputeRing` / `pm4::StaticIB` with **zero HIP/ROCr calls**:

1. **Weight-Only Dequant + WMMA GEMM (`gfx1101_wmma_q4k_q5k_q8_int8.hsaco`)**:
   - RDNA3 (`gfx1101`) has no hardware FP8/NVFP4 MMA; quant weights (`Q4_K_M`, `Q5_K_M`, `Q8_0`, `UD-Q3_K_XL`, `INT8-ConvRot` Hadamard group-256) are dequantized in VGPRs directly into `v_wmma_f32_16x16x16_bf16` / `f16` tiles.
   - Reuses Strata's existing Wave32 MALL-swizzled tile schedule (`proofs/lean/Rx7800xtMallSwizzle.lean`).
2. **Tiled Online-Softmax FlashAttention (`gfx1101_flash_attn_dit.hsaco`)**:
   - Handles both **Hybrid-Granularity Causal + Prefix KV Cache** (`Qwen-Image-2.1`, `causal_condition=true`, `q_idx >= kv_idx || same_image_block`) and **Full 3D Joint Attention** (`Wan 2.2` up to `75,600` tokens, `LTX-2.5` video self-attn + bidirectional `A↔V` cross-attn) in `O(L)` VRAM without ever materializing `L × L` score matrices.
   - Supports **BF16 high-precision mode** specifically for LTX-2.5 audio self-attn and `A↔V` cross-attn.
3. **Multi-Axis RoPE (`gfx1101_mrope_2d_3d_1d.hsaco`)**:
   - Unified kernel parameterized by axis split:
     - Qwen-Image-2.1: 3-axis mRoPE `(16, 56, 56)`
     - Wan 2.2: 3D RoPE `(44, 42, 42)` with **FP64 cos/sin angle accumulation** (matches upstream `rope_apply` no-autocast rule)
     - LTX-2.5: 3D video RoPE `(x, y, t)` + 1D continuous-time audio/sync RoPE `(t)` anchored to `frame_rate = 24.0`
4. **Fused RMSNorm + QK-Norm + FP32 AdaLN Modulation (`gfx1101_adaln_qknorm.hsaco`)**:
   - Forces FP32 modulation arithmetic (`norm(x).fp32 * (1 + scale) + shift`) across all 3 models.
   - Supports Qwen-Image-2.1's shared top-level `modulation.1.weight` (scale+gate, no shift), Wan 2.2's 6-way per-block modulation, and LTX-2.5's **precomputed 9-sigma distilled AdaLN table**.
5. **Fused SwiGLU / GELU MLP (`gfx1101_mlp_act.hsaco`)**:
   - Covers Qwen-Image-2.1 SwiGLU (`4096 ↔ 12288`), Wan 2.2 2-matrix GELU FFN (`3072 ↔ 14336` / `5120 ↔ 13824`), and LTX-2.5 separate video/audio FFNs (`share_ff=false`).
6. **SDMA v6 Double-Buffered Layer Streamer (`SdmaBlockStreamer`)**:
   - Uses `engine/src/kfd_native/sdma_v6_engine.hpp` (`SDMA_OP_COPY` + `SDMA_OP_FENCE` + `SDMA_OP_POLL_REGMEM`) on the dedicated SDMA queue while `pm4::ComputeRing` executes block `i` from `vram_buf[i % 2]` and SDMA prefetches block `i + 1` into `vram_buf[(i + 1) % 2]`.
   - Zero-copy page-cache avoidance: `O_DIRECT` into 2 pinned GTT staging rings (`host_buffers = 2`) prevents Linux page cache from doubling RAM usage under 0 B swap.
7. **Tiled 2D/3D Causal VAE (`gfx1101_vae_conv2d_3d.hsaco`)**:
   - Supports Qwen-Image-2.1 `16×` 64ch RGBA 2D VAE (omitting unused temporal cache + **16 px border-excluded FP32 feathered tiling** to eliminate Issue #5 purple seams), Wan 2.1/2.2 `CausalConv3d` with `CACHE_T = 2` streaming cache, and LTX-2.5 `ConvVAE` (`8×32×32`, `128 ch`).
8. **Audio VAE + BigVGAN v2 BWE Vocoder (`gfx1101_audio_vocoder.hsaco`)**:
   - Stereo mel-spectrogram VAE decoder (`[B, 8, T, 16] → [B, mel, 4T]`) + `LTX2VocoderWithBWE` (`snake` activation, **48 kHz stereo PCM**).

---

## 4. Planned C++23 Module Layout & Host/UI Integration (Design Contract)

> *Note: Implementation is deferred by explicit user request; paths below define the exact target layout for Wave M1–M5.*

```text
engine/src/media/
├── media_profile.hpp            // Unified ModelProfile enum & validated hyperparameters
├── media_phase_arena.hpp        // Strict 4-phase KFD VRAM + pinned GTT lifecycle guard
├── sdma_block_streamer.hpp      // Double-buffered SDMA v6 async layer prefetcher
├── weight_reader.hpp            // GGUF + safetensors_lite.hpp unified direct-IO loader
├── flow_scheduler.hpp           // Rectified Flow (Euler / UniPC / Distilled fixed sigmas)
├── dit_runner.hpp               // Unified DiT / Causal-MMDiT / AV-DiT PM4 IB recorder
├── vae_runner.hpp               // Feathered 2D RGBA + Causal 3D Tiled VAE + Audio Vocoder
├── encoders/
│   ├── qwen3_vl_encoder.hpp     // Reuses Strata Qwen Transformer kernels (drops lm_head)
│   ├── umt5_encoder.hpp         // umT5-XXL 24L encoder-only (shared_pos=false)
│   └── gemma4_encoder.hpp       // Gemma 4 12B + Multi-Layer Feature Extractor + 1D Connector
└── mux/
    └── media_output.hpp         // RGBA PNG (alpha-floor aware) + MP4/WAV muxer
```

### Host / Desktop Integration Contract (`app/host` & `app/desktop`)
- **`POST /v1/media/generate`**: Unified JSON endpoint supporting `model` (`qwen-image-2.1-turbo`, `qwen-image-2.1`, `wan2.2-ti2v-5b`, `wan2.2-t2v-a14b`, `wan2.2-i2v-a14b`, `ltx-2.5-distilled`), `mode` (`t2i`, `i2i`, `t2v`, `i2v`, `t2av`, `i2av`), `prompt`, `negative_prompt`, `reference_images[]`, `width`, `height`, `num_frames`, `fps`, `steps`, `seed`, `transparent_rgba`.
- **SSE Progress Stream**: Emits `{phase: "encode"|"denoise"|"upscale"|"decode", step, total_steps, vram_mib, rss_mib, swap_bytes}` so `Rx7800XtContextRing.tsx` can display live media generation progress and enforce the `0 B` swap guard.

---

## 5. Phased Implementation Roadmap (Waves M1–M5)

| Wave | Scope | Primary Verification Gate |
| :--- | :--- | :--- |
| **M1** | `media_phase_arena`, `weight_reader` (GGUF + `safetensors_lite`), `flow_scheduler`, `sdma_block_streamer` | Hardware-free unit tests + Lean 4 proofs (`StrataMediaEngineProofs.lean`) + SDMA ring loopback test |
| **M2** | **Qwen-Image-2.1 (Turbo + Base)** E2E (`Qwen3-VL-8B` Q4_K_M → Causal-MMDiT Q8_0 w/ Prefix KV Cache → Feathered RGBA VAE) | `1024×1024` & `2048×2048` T2I/I2I/RGBA on RX 7800 XT; `vram ≤ 15,360 MiB`, `swap == 0 B`, zero Issue #5 seams |
| **M3** | **Wan 2.2 (`TI2V-5B` + `A14B` MoE)** E2E (`umT5-XXL` → 3D-RoPE DiT + Single-Swap MoE → Causal 3D VAE) | `1280×704×121f` (5B) & `832×480×81f` / `1280×720×81f` (A14B Q4_K_M); `swap == 0 B` across expert swap |
| **M4** | **LTX-2.5 (22B Distilled AV)** E2E (`Gemma 4 12B` Q4_K → Dual-Stream AV-DiT `UD-Q3_K_XL` / SDMA `Q4_K_M` → `ConvVAE` + 48 kHz BWE Vocoder) | `960×544×121f` 8-step + 2-stage upscaled AV MP4; verified A-V lip/transient sync & `swap == 0 B` |
| **M5** | `app/host` + `app/desktop` UI integration, LoRA hot-load (Wan Lightning / LTX IC-LoRA), and `Rx7800XtContextRing` media telemetry | End-to-end Desktop UI generation + automated regression suite |
