# Model Specification: LTX-2.5 (22B Synchronized Audio-Video DiT) (`kfd_native` RX 7800 XT)

> **Primary Sources**: [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), [Lightricks/LTX-2.5-Diffusers](https://huggingface.co/Lightricks/LTX-2.5-Diffusers), [ltx-core README](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/README.md), [ltx-pipelines constants.py](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-pipelines/src/ltx_pipelines/utils/constants.py), [Paiton RDNA4 README](https://github.com/Eliovp-BV/paiton-vllm-plugin/blob/main/models/LTX-2.5/README.md), [Oflight VRAM analysis](https://www.oflight.co.jp/en/columns/ltx-2-5-requirements-vram-local-2026), [VDF.AI GGUF benchmarks](https://vdf.ai/blog/ltx-2-5-local-comfyui/)

---

## 1. Variants, Repos & License

| Variant / Component | Repo ID | Size / Notes |
| :--- | :--- | :--- |
| **Official Split Pack (gated)** | `Lightricks/LTX-2.5` | `dev` & `distilled` BF16 DiT (`42.02 GB`), Gemma 4 12B (`26.26 GB`), `ConvVAE` (`1.45 GB`), `Audio VAE+Vocoder` (`0.36 GB`), x2 Spatial Upscaler (`1.00 GB`) |
| **Community GGUF DiT** | `unsloth/LTX-2.5-GGUF`, `Abiray/LTX-2.5-Distilled-GGUF` | **`UD-Q3_K_XL` (12.00 GB, LPIPS 0.310)**, **`Q4_K_M` (13.58 GB)**, **`UD-Q4_K_XL` (14.00 GB)** |
| **Community GGUF TE** | `elix3r/gemma4-12b-with-proj-ltx-2.5-GGUF` | **`Q4_K` (~8.38 GiB)** retaining LTX-2.5 multi-layer projections |
| **License** | [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) | Free commercial/personal use under **\$10M annual revenue**. **Note**: Native C++23 runtime implementing LTX-2.x counts as a Derivative under §1.5(ii) and inherits license terms. |

---

## 2. Asymmetric Dual-Stream Audio-Video DiT (`LTX2VideoTransformer3DModel`)

- **Structure**: **48** shared dual-stream transformer blocks (`transformer_blocks.0..47`), asymmetric video (~14B) + audio (~5B) streams (~21–22B in Comfy split pack):
  - **Video Stream**: `32` heads × `128` head_dim → **`hidden_size = 4096`**, `cross_attention_dim = 4096`, `caption_channels = 3840`.
  - **Audio Stream**: `32` heads × `64` head_dim → **`audio_inner_dim = 2048`**, `audio_out_channels = 128`, `share_ff = false` (separate FFN per modality).
- **4-Stage Block Execution Order (per layer)**:
  1. **Within-Modality Self-Attention**: `RMSNorm → AdaLN → Self-Attn` (Video: **3D RoPE `(x, y, t)`**; Audio: **1D temporal RoPE `(t)`**).
  2. **Text Cross-Attention**: Video attends to `[B, T, 4096]`; Audio attends to `[B, T, 2048]`.
  3. **Bidirectional `A↔V` Cross-Attention**: `RMSNorm → Cross-Modality AdaLN → A↔V Cross-Attn` with **1D continuous-time temporal RoPE `(t)`** anchored to `frame_rate = 24.0` (maps 3 Hz video latent frames and ~25 Hz audio tokens to absolute seconds for sub-frame lip/transient sync).
  4. **Separate Modality FFNs**: `RMSNorm → AdaLN → FFN` (video FFN and audio FFN independent).
- **Mixed-Precision Sync Invariant (RDNA3)**:
  - Video linear GEMMs use quantized weights (`UD-Q3_K_XL` / `Q4_K_M`) dequantized to BF16/FP16 WMMA.
  - **Audio Self-Attention and Bidirectional `A↔V` Cross-Attention MUST stay in BF16** to prevent audio-video sync drift and metallic vocal artifacts.
  - On the distilled schedule, **precompute all 9 AdaLN modulation vectors once** before Step 0.

---

## 3. Text Encoder & Modality Connectors (`Gemma 4 12B`)

- **3-Stage Pipeline**:
  1. **Fine-tuned Gemma 4 12B** (extracts hidden states from **all** decoder layers `[B, T, D, L]`).
     - **Tokenizer Quirk**: Gemma 4 assets do not auto-prepend `<bos>`; `LTXGemmaTokenizer` MUST explicitly prepend `<bos>` and **NOT** append `<eos>`.
  2. **Multi-Layer Feature Extractor**: Mean-centered scaling across all layers → flatten `[B, T, D×L]` → learnable linear projection `W`.
  3. **Modality-Specific `Embeddings1DConnector`**: Bidirectional transformer with learnable thinking-token registers outputting:
     - Video context: `[B, seq_len, 4096]`
     - Audio context: `[B, seq_len, 2048]`
- **Zero-Swap Isolation**: Run `Gemma 4 12B Q4_K (~8.38 GiB)` alone in Phase 1, emit the two compact context tensors (< 16 MiB total), and **hard-free / `munmap` all Gemma 4 VRAM & host RAM** before touching DiT weights.

---

## 4. Video 3D `ConvVAE` + Audio VAE & 48 kHz BWE Vocoder

- **Video 3D VAE Compression**:
  - **Spatial**: **`32×`** (`W, H` divisible by 32; divisible by **64** for two-stage x2 upsampling).
  - **Temporal**: **`8×`** (`F' = 1 + (F - 1) / 8`; `F % 8 == 1`, e.g., `121f → 16` latent frames at 24 fps ≈ 5.0 s).
  - **Latent Channels**: **`128`**.
  - **Mandatory Decoder Choice (`ConvVAE` vs `DiffVAE`)**: Target **`ltx-2.5-video-vae-conv-bf16.safetensors` (`1.45 GB`, deterministic `ConvVideoDecoder`)** on RX 7800 XT. Do **not** default to `DiffVAE` (`NADiffusionDecoder`, `1.47 GB`), which depends on NATTEN neighborhood attention and causes post-sampling OOM spikes on 16 GB GPUs.
- **Audio VAE & Vocoder (`ltx-2.5-audio-vae-bf16.safetensors`, `0.36 GB`)**:
  - Stereo mel-spectrogram VAE: `[B, 8, T_a, 16] → [B, mel_bins, 4 * T_a]` (`4×` temporal, `8 ch × 16 mel = 128` flattened dim, ~`1/25 s` per token).
  - **`LTX2VocoderWithBWE`** (BigVGAN v2 bandwidth-extension vocoder with `snake` activation): outputs **48,000 Hz (48 kHz) stereo PCM** waveform, muxed directly with the 24 fps decoded video stream.

---

## 5. Exact Distilled Flow Matching Schedules (Unguided `CFG = 1.0`)

Distilled LTX-2.5 runs **unguided** (`guidance_scale = 1.0`, `audio_guidance_scale = 1.0`, `stg_scale = 0.0`, `modality_scale = 1.0` → **1 forward pass per step**) with fixed sigma arrays (`use_dynamic_shifting = false`):

- **Stage 1 (8 Euler steps, 9 sigmas)**:
  `[1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]`
- **Stage 2 (after `1.00 GB` x2 spatial latent upscaler, 3 Euler steps, 4 sigmas)**:
  `[0.909375, 0.725, 0.421875, 0.0]` (re-noised at `noise_scale = 0.909375`)
- **Tiled Data-Parallel Stage 2**: `[0.625, 0.4, 0.0]`

---

## 6. Two Execution Modes on RX 7800 XT (15,360 MiB VRAM / 32 GB RAM / 0 B Swap)

1. **Fast Resident Mode (Recommended Default)**:
   - DiT: `UD-Q3_K_XL` (`12.00 GB`, LPIPS `0.310`) or `Q3_K_M` (`11.30 GB`) resident in VRAM (`~14.56 GiB` peak incl. activations), zero PCIe traffic during denoising.
2. **Maximum-Quality SDMA v6 Streaming Mode**:
   - DiT: `Q4_K_M` (`13.58 GB`) or `UD-Q4_K_XL` (`14.00 GB`) streamed block-by-block across all 48 blocks using `SdmaV6Engine` (`device_buffers = 2`, `host_buffers = 2` pinned GTT via `O_DIRECT`). Per-block size `< 300 MiB`, so VRAM ring footprint is only `~600 MiB` + `~3.0 GiB` activations (`~3.67 GiB` total VRAM) and host RAM stays `~17.7 GiB` (`< 32 GiB`, **0 B swap**).
   - *Note*: Avoid Blackwell-only `NVFP4` (`18.72 GB`) and ComfyUI-specific `int8-convrot` (`21.50 GB`) on RDNA3.
