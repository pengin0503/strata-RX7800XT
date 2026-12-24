# Model Specification: Wan 2.2 (`TI2V-5B`, `T2V-A14B`, `I2V-A14B`) (`kfd_native` RX 7800 XT)

> **Primary Sources**: [Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), [Wan-AI/Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B), [Wan-AI/Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B), [Wan2.2 Source Walkthrough](https://blog.leeguoo.com/en/posts/wan22-how-video-generation-works/), [Wan2.2 Source Gotchas](https://blog.leeguoo.com/en/posts/wan22-source-code-deep-dive/), [QuantStack GGUF](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF)

---

## 1. Variants, Repos & License

| Variant | Hugging Face Repo | Task / Structure | License |
| :--- | :--- | :--- | :--- |
| **`Wan2.2-TI2V-5B`** (Fast Resident) | `Wan-AI/Wan2.2-TI2V-5B` | Unified T2V + I2V, single dense 5B DiT + Wan2.2-VAE | Apache 2.0 |
| **`Wan2.2-T2V-A14B`** (High Quality T2V) | `Wan-AI/Wan2.2-T2V-A14B` | 2-expert timestep MoE (27B total / 14B active) + Wan2.1-VAE | Apache 2.0 |
| **`Wan2.2-I2V-A14B`** (High Quality I2V) | `Wan-AI/Wan2.2-I2V-A14B` | 2-expert timestep MoE (27B total / 14B active) + Wan2.1-VAE | **Apache 2.0** |
| **GGUF Quants** | `QuantStack/Wan2.2-*-GGUF`, `unsloth/Wan2.2-TI2V-5B-GGUF` | `TI2V-5B`: `Q8_0` 5.40 GB / `Q4_K_M` 3.43 GB; `A14B`: `Q4_K_M` 9.65 GB/expert, `Q5_K_M` 10.8 GB/expert | Apache 2.0 |

---

## 2. DiT Backbone (`WanModel`) & Single-Swap Timestep MoE

| Hyperparameter | `TI2V-5B` | `T2V-A14B` (per expert) | `I2V-A14B` (per expert) |
| :--- | :--- | :--- | :--- |
| `num_layers` | **30** | **40** | **40** |
| `dim` (`hidden_size`) | **3072** | **5120** | **5120** |
| `num_heads` / `head_dim` | **24 / 128** | **40 / 128** | **40 / 128** |
| `ffn_dim` (2-matrix GELU) | **14336** | **13824** | **13824** |
| `in_dim` / `out_dim` | **48 / 48** | **16 / 16** | **36 / 16** (`16 noise + 4 mask + 16 img`) |
| `patch_size` (`Conv3d`) | `(1, 2, 2)` | `(1, 2, 2)` | `(1, 2, 2)` |
| `freq_dim` / `text_len` / `qk_norm` | `256` / `512` / `true` (`RMSNorm`) | `256` / `512` / `true` | `256` / `512` / `true` |

### Critical Architecture Rules for `kfd_native`
1. **Timestep-Level 2-Expert MoE (Zero Token Routing)**:
   - `A14B` uses a deterministic scalar threshold against `num_train_timesteps = 1000`:
     - **`T2V-A14B`**: `t >= 875` (`boundary = 0.875`) → `high_noise_model`; `t < 875` → `low_noise_model`.
     - **`I2V-A14B`**: `t >= 900` (`boundary = 0.900`) → `high_noise_model`; `t < 900` → `low_noise_model`.
   - Because `t` decreases monotonically, **only ONE 14B expert is resident at a time**, and the expert swap happens **exactly once per generation**.
   - **Zero-Swap Hard Rule (32 GB RAM)**: Never hold both experts in host RAM simultaneously (`28.6 GB` FP8 + `umT5 6.3 GB` > 32 GB → OOM-kill). On transition `t < boundary`, free High-Noise VRAM + `munmap(MADV_DONTNEED)`, then stream Low-Noise expert directly via `O_DIRECT` → pinned GTT → `SdmaV6Engine`.
2. **3D RoPE Precision Rule**:
   - `head_dim = 128` splits across `(T, H, W)` as **`(44, 42, 42)`**.
   - Upstream `rope_apply` forces **FP64** complex phase computation (no autocast) to prevent long-sequence phase drift. The `gfx1101_mrope_2d_3d_1d.hsaco` kernel computes `(cos, sin)` in FP64 (or double-double) before applying to `q, k`.
3. **FP32 6-Way AdaLN**:
   - Sinusoidal `t (256)` → `Linear → SiLU → Linear → SiLU → Linear(dim*6)` + per-block `modulation`, chunked into `e[0..5]` (shift/scale/gate for Self-Attn and FFN). All AdaLN arithmetic is forced to **FP32**.
4. **Full 3D Joint Attention Token Count**:
   - At `A14B 1280×720×81f`: latent `(16, 21, 90, 160)` → after `(1, 2, 2)` patchify = **`75,600` tokens** (`21 × 45 × 80`). Materializing `75,600²` FP16 scores would cost `11.4 GB/head`; tiled online-softmax FlashAttention (`gfx1101_flash_attn_dit.hsaco`) is mandatory.

---

## 3. Text Encoder (`umT5-XXL`) & I2V Conditioning

- **Text Encoder**: `umT5-XXL` encoder-only (~5.7B, 24 layers, `shared_pos = false`, `text_len = 512`, `text_dim = 4096`).
- **Footprint**: `BF16` = 11.4 GB | `FP8` = 6.3–6.7 GB | **`GGUF Q4_K_M` = ~3.66 GB** (recommended for Phase 1).
- **Phase 1 Lifecycle**: Encode positive + negative prompt once into two `[512, 4096]` FP16 tensors (`~4.2 MB` each), then **completely free/unmap umT5** before Phase 2.
- **I2V Conditioning**:
  - **`I2V-A14B`**: No CLIP vision encoder. Concatenate `[noisy_latent (16), mask (4), vae_img_latent (16)]` → `in_dim = 36`.
  - **`TI2V-5B`**: Keeps `in_dim = 48`; pins VAE-encoded reference image into latent frame 0 with binary mask.

---

## 4. 3D Causal VAE (`4n + 1` Frame Rule & `CACHE_T = 2`)

| VAE | Models | Compression `(T, H, W)` | Channels | Size | Native Resolutions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Wan2.1 VAE** | `T2V-A14B`, `I2V-A14B` | **`4 × 8 × 8`** | **16** | **254 MB** (FP16) | `1280×720`, `832×480` |
| **Wan2.2 VAE** | **`TI2V-5B` only** | **`4 × 16 × 16`** | **48** | **1.41 GB** | **`1280×704`** (`720 % 32 ≠ 0`!) |

- **Strict Invariants**:
  1. `num_frames` MUST satisfy `F % 4 == 1` (`T_lat = (F - 1) / 4 + 1`: `81f → 21`, `121f → 31`).
  2. `TI2V-5B` spatial dims MUST be multiples of **32** (`16 × patch 2`); `1280×720` is invalid — enforce **`1280×704`**.
  3. Apply per-channel `mean`/`std` normalization matching the exact VAE (16-elem vs 48-elem; never mix VAEs).
  4. **`CausalConv3d` Streaming**: Temporal padding is causal `(2 * pad_t, 0)` with `CACHE_T = 2` cached frames per chunk, keeping decode peak VRAM independent of total video length `F`. Run GPU-resident with spatial tiling at 720p (never offload VAE to CPU).

---

## 5. Flow Matching Schedule & Lightning LoRAs

- **Default Solver**: `FlowUniPCMultistepScheduler` (`solver_order = 2`) or Euler; pass `shift` to `set_timesteps(steps, shift=shift)` (never rely on constructor default `shift = 1`): `σ' = shift * σ / (1 + (shift - 1) * σ)`.
- **Official Defaults**:
  - `TI2V-5B`: `50` steps, `shift = 5.0`, `CFG = 5.0`, `24 fps`, `121f`.
  - `T2V-A14B`: `40` steps, `shift = 12.0` (`26/40` steps High-Noise), `CFG = (low=3.0, high=4.0)`, `16 fps`, `81f`.
  - `I2V-A14B`: `40` steps, `shift = 5.0`, `CFG = (3.5, 3.5)`, `16 fps`, `81f`.
- **Fast Path (`LightX2V` / `Wan2.2-Lightning`)**: Rank-64 8-step (preferred over 4-step to avoid pixel drift) separate high/low LoRAs allow **`CFG = 1.0`** (halving compute per step). Any TeaCache/MagCache state MUST flush on the MoE boundary switch.
