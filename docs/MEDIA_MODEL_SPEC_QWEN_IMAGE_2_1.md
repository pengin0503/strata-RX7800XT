# Model Specification: Qwen-Image-2.1 & Qwen-Image-2.1-Turbo (`kfd_native` RX 7800 XT)

> **Primary Sources**: [QwenLM/Qwen-Image-2.1](https://github.com/QwenLM/Qwen-Image-2.1/blob/main/README.md), [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo), [arXiv:2612.18943v1](https://arxiv.org/html/2612.18943v1), [ai.satyajit.si teardown](https://ai.satyajit.si/articles/qwen-image-2-1), [vLLM-Omni recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Qwen/Qwen-Image-2.1.md), [sd.cpp docs](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/qwen_image_2.1.md)

---

## 1. Variants, Repos & License

| Variant | Hugging Face Repo | Steps / CFG | License |
| :--- | :--- | :--- | :--- |
| **Base** | `Qwen/Qwen-Image-2.1` | 40 steps (`true_cfg_scale = 1.0`) | Qwen Research License (non-commercial weights; Apache-2.0 code & TE) |
| **Turbo (Primary Target)** | `Qwen/Qwen-Image-2.1-Turbo` | **8 fixed steps** (`CFG = 1.0` strictly) | Same |
| **Quant Packs** | `unsloth/Qwen-Image-2.1-Turbo-GGUF`, `Comfy-Org/Qwen-Image-2.1` | `Q8_0` (7.64 GB), `INT8-ConvRot` (7.26 GB), `Q4_K_M` (4.20 GB) | Same |

---

## 2. DiT Backbone (`QwenImage21Transformer2DModel` — Causal-MMDiT)

- **Exact Size**: `7,115,124,736` params (`297` tensors, all `BF16`, **zero bias tensors**, `14,230,249,472` B).
- **Topology**: **32-layer Single-Stream DiT** (text, reference-image latents, and target-image latents concatenated into a single token stream).
- **Dimensions**:
  - `hidden_size = 4096`, `num_attention_heads = 32`, `attention_head_dim = 128`
  - `in_channels = 64`, `out_channels = 64`, `context_in_dim = 4096`, `patch_size = 1` (1 token = 16×16 pixels)
  - Token counts: `1024×1024` → **`4,096`** tokens; `2048×2048` → **`16,384`** tokens.
- **MLP**: SwiGLU `mlp_ratio = 3` (`4096 ↔ 12288`), 3 matrices per block (`gate_layer`, `proj`, `out`, 67.9% of DiT params). `txt_in` uses RMSNorm + GELU.
- **QK-Norm**: Per-block `norm_q` and `norm_k` of shape `[128]`.
- **RoPE**: 3-axis mRoPE `axes_dims_rope = [16, 56, 56]` (`16 + 56 + 56 = 128`).
- **Shared Top-Level Modulation**: Single `modulation.1.weight` `[16384, 4096]` shared across all 32 blocks (blocks hold zero modulation weights; emits **scale + gate only, no shift**). Final `norm_out.linear.weight` `[4096, 4096]` emits scale only.

### Hybrid-Granularity Causal Attention & Exact Prefix KV Cache
- **Attention Mask**: `allowed(q, k) = (q >= k) || same_image_block(q, k)`. Text tokens are token-causal; each image chunk is internally bidirectional and causal across chunks; target image is the final chunk.
- **Timestep-Invariant Prefix**: Prefix tokens (system prompt + reference latents + prompt) use fixed `t = 0`; only target tokens use current `t`. Therefore, post-RoPE prefix K/V `(B, prefix_tokens, 32, 128)` is computed **once at Step 0** and cached losslessly across Steps `1..N-1`.
- **Exact KV Cache Budget (32 layers)**:
  - `BF16/FP16`: `2 × 4096 × 2 × 32 = 524,288 B/token` (**0.5 MiB/tok**; `4,096` tokens = **2.0 GiB**).
  - `Q8_0`: **1.0625 GiB** per `4,096` tokens.
  - `Q4_0`: **0.5625 GiB** per `4,096` tokens.
- **Multi-Ref Constraint on 16 GB VRAM**: 4× 1024px reference images consume `8.13 GiB` in BF16 KV cache. On RX 7800 XT (`15,360 MiB` cap), automatically switch prefix KV cache to `Q8_0` when `prefix_tokens > 4,096` and to `Q4_0` (or `Q4_K_M` DiT) when `prefix_tokens > 8,192`.

---

## 3. Text & Vision-Language Encoder (`Qwen3-VL-8B-Instruct`)

- **Specs**: `8,767,123,696` params (`36` layers, `hidden_size = 4096`, `intermediate_size = 12288`, `32` Q heads / `8` KV heads GQA, `head_dim = 128`, `rope_theta = 5,000,000`, `mrope_interleaved = true`; Vision tower `27` layers, `hidden = 1152`, `patch = 16`, `spatial_merge = 2`).
- **Mandatory Optimization (`lm_head` Drop)**: `tie_word_embeddings: false` leaves an unused `622,329,856`-param `lm_head` (`1.24 GB` BF16). The `kfd_native` loader skips `lm_head` completely.
- **I2I / Multi-Ref Editing Path**:
  - Composite up to `K = 10` reference images over a **white background** (RGB) before feeding `Qwen3-VL-8B`.
  - Extract final hidden states, then **replace visual token positions in-place** with the RGBA VAE latent tokens `z_k` (`[u; z_1..z_K; c]`).
- **RX 7800 XT Footprint**: `GGUF Q4_K_M` (`5.03 GB`) + `mmproj` (`0.75 GB Q8_0` / `1.16 GB F16`) → runs in Phase 1 (`~8.2 GiB` peak VRAM), outputs compact `[T, 4096]` conditioning tensor, then **hard-evicts all TE VRAM & host pages** before Phase 2.

---

## 4. 2D RGBA VAE (`AutoencoderKLQwenImage21`) & Transparent PNG Handling

- **Specs**: `in_channels = 4`, `out_channels = 4`, `z_dim = 64`, **`scale_factor_spatial = 16`**, `base_dim = 96`, `decoder_base_dim = 144`, `337.7M` params (`259.0M` decoder / `78.7M` encoder), **`0.68 GB` BF16**.
- **Transparent PNG Prompt Trigger**:
  `"This is an RGBA image with transparency. <description>. The image has alpha channel and the background is transparent."`
- **Mandatory RGBA Post-Processing Rules**:
  1. Never strip alpha or convert via JPEG: transparent background pixels carry saturated purple RGB `(153, 56, 195)` behind low alpha.
  2. **Alpha floor clamp**: Transparent regions often decode to `alpha = 1` instead of `0`. Apply soft threshold (`alpha <= 2 → 0`) before premultiplication/PNG export.
- **Issue #5 Seam-Free Tiled Decode (`2048×2048` on 16 GB VRAM)**:
  - Omit unused single-frame temporal feature cache (reduces untiled `2048²` decode peak from `26.87 GiB → 15.28 GiB`).
  - Because `15.28 GiB` sits right on the `15,360 MiB` cap, enable **feathered spatial tiling** for `max(W, H) > 1536`: `512 px` tiles, `384 px` stride (25% overlap), **discarding outer 16 px internal tile borders** and blending in **FP32** to eliminate Diffusers Issue #5 purple vertical seams.

---

## 5. Flow Matching Schedules & Quantization Selection

- **Turbo Fixed 8-Step `sample_sigmas`** (hardcoded; `CFG = 1.0`):
  `[1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]`
- **Base Resolution-Dependent Shift**: `base_shift = 0.5`, `max_shift = 0.9` (anchored at `256` and `8,192` tokens), `shift_terminal = 0.02`, `40` steps, `true_cfg_scale = 1.0`.
- **Supported Native 2K Grids (multiples of 32)**: `2048×2048`, `2400×1792`, `1792×2400`, `2528×1696`, `1696×2528`, `2752×1536`, `1536×2752`.
- **Recommended RX 7800 XT Quant**:
  1. **Quality Default**: **`GGUF Q8_0`** (`7.64 GB`, Turbo LPIPS `0.036`) or **`INT8-ConvRot`** (`7.26 GB`, Hadamard group-256, Turbo LPIPS `0.037`).
  2. **High Multi-Ref / 2K Headroom**: **`GGUF Q5_K_M`** (`5.39 GB`, LPIPS `0.074`) or **`Q4_K_M`** (`4.20 GB`).
  3. Keep `norms`, `modulation`, `time_text_embed`, `img_in`, `txt_in`, `proj_out` in `BF16`/`FP32`. Avoid `unsloth FP8` (`torchao` `_weight_qdata` layout + no native RDNA3 FP8 MMA).
