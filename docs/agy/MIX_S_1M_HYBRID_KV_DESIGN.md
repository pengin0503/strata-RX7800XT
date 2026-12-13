# `mix-s` 1M Context Hybrid KV Architecture (Step 1: QSA Tiered KV → Step 2: Cold-Only RoPE-Protected Compression)

- **Date**: 2026-12-10
- **Target**: `MistVVK/Qwen4-35B-A3B-MIX1` (`Qwen4-35B-A3B-mix-s.mix`, `12.437 GiB` VRAM) + `Q5_1` PLE (`14.31 GiB` RAM) on RX 7800 XT (`gfx1101`, 16 GiB VRAM) + Ryzen 7 9700X + 32 GB DDR5-5600 (Ubuntu 24.04.5 LTS, ROCm 10.2, strict 0-SSD)
- **User Targets**:
  - Optimized Decode (MTP on): **`>= 100 tok/s`** (Code & Japanese)
  - Context: **256K** baseline (100% VRAM resident under iGPU headless: `12.44 + 1.92 = 14.36 GiB`) → **1M (`1,048,576` tokens)** within **~1.0–1.5 GiB VRAM hot KV** + **32 GB RAM strict 0-SSD**
- **Autonomy Note for `agy` (Neon)**: Treat this as a physics/budget blueprint and existing-asset map, not a rigid procedural lock. All new paths must be opt-in (default OFF) and gated by A/B measurement.

---

## 1. Why Simple Uniform KV Quantization Fails at 1M (Physics)

`Qwen4-35B-A3B` has 10 QSA (Full Sparse Attention) layers × `2` KV heads × `256` head_dim (30 GDN layers have fixed `~61.4 MiB` FP32 recurrent state independent of context length):

| Uniform KV Format | 256K Footprint | 1M (`1,024K`) Footprint | Quality / Practicality |
| :--- | :---: | :---: | :--- |
| `k8v4` (`7.68 MiB/1K`) | `1.92 GiB` | `7.68 GiB` | Baseline near-lossless (fits 256K in VRAM under iGPU headless `15.00 GiB`) |
| `k4v4` | `1.28 GiB` | `5.12 GiB` | Mild–moderate long-context degradation; still exceeds 2 GiB VRAM budget |
| `k4v2` | `0.96 GiB` | `3.84 GiB` | Near practical quality floor; still > 2 GiB |
| `k2v2` | `0.64 GiB` | `2.56 GiB` | Key dot-product collapses; severe Needle-in-a-Haystack degradation |

- **Dense RAM KV is also non-viable for `100 tok/s`**: Streaming `1.92 GiB` (256K) or `7.68 GiB` (1M) every decode token over PCIe 4.0 x16 (`~25 GB/s` effective) caps decode at `~13 tok/s` (256K) or `~3 tok/s` (1M).
- **The unlock**: `Qwen4-35B-A3B` uses **QSA (Sparse Attention) with a dedicated indexer**, so each decode step only attends to a small top-k subset of past blocks.

---

## 2. Existing In-Repo Assets to Reuse (`rx7800xt-opt`)

Before writing new kernels, check and reuse what is already in the repository:

- **QSA sparse selection & indexer**:
  - `engine/src/kernels/qsa_topk_active_parity.cpp`
  - `engine/src/kernels/qsa_select_long_parity.cpp`
  - `engine/src/kernels/qsa_two_pass_parity.cpp`
  - `engine/src/kernels/qsa_scores_gfx1100_parity.cpp`
- **Hybrid / streamed / elastic KV infrastructure**:
  - `engine/src/kernels/kv_hybrid_parity.cpp`
  - `engine/src/kernels/kv_stream_parity.cpp`
  - `engine/src/kernels/kv_window_parity.cpp`
  - `engine/src/q4lite/q4_kv_elastic.cu` / `q4_kv_elastic.hpp`
  - `--kv-resident` & `--yarn-orig-ctx 1048576` (`#8373`)
- **`gfx1101` Hadamard KV kernel**:
  - `engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh`
- **Reference budgets & prior two-tier KV work**:
  - `docs/RX7800XT_ULTRA_512K_ROADMAP_R30.md` (`NOSI` + `LeanSparse` + `Block-GTQ 3.5b` / `octave_k3v4`)
  - `tools/vram_ram_packer_512k.py`
  - `docs/AGY_BRIEF_TWOTIER_KV_FOLLOWUP.md`

---

## 3. Two-Step Rollout Plan (Combine ① + Mild ②)

### Step 1 (Primary): QSA Two-Tier Hybrid KV (`k8v4` Hot VRAM + `k8v4` Cold RAM)
Wire QSA-selected paged fetch + `--kv-resident` into the `mix-s` (`mix_main.cpp`) execution path with **zero quantization loss**:

- **VRAM Budget (`~13.7–14.2 GiB` — fits Ubuntu Display `14.50 GiB` safe ceiling)**:
  - `mix-s` resident weights: `12.44 GiB`
  - Hot KV ring (`k8v4`, recent + sink + LRU QSA-hit blocks): **`1.00–1.50 GiB`** (≈ 128K–192K tokens hot in VRAM)
  - `LeanSparse` 4-bit 1M QSA indexer: **`~0.17 GiB`**
  - Active GDN 30-layer FP32 state: `0.06 GiB`
- **RAM Budget (`~24.44 GiB` — fits 32 GB DDR5 with strict 0-SSD)**:
  - OS + host baseline: `~2.45 GiB`
  - `Q5_1` PLE: `14.31 GiB`
  - Full 1M `k8v4` KV parent pool (pinned/host): **`7.68 GiB`**
- **Behavior**: Hot turns stay 100% in VRAM at `100+ tok/s`; cold historical blocks selected by the QSA indexer are fetched on-demand from DDR5 RAM.

### Step 2 (Mild ② Enhancement): Cold-Tier-Only RoPE-Protected Rotation Quantization (No Aggressive Eviction)
Once Step 1 is stable and verified, compress **only the RAM cold parent pool** while keeping **VRAM Hot KV in `k8v4`** and **zero token eviction** (preserving coding variable names / Needle recall):

- **Format**: `Block-GTQ 3.5b` / `octave_k3v4` style (**RoPE 64d protected at 4–5 bit** + **NoPE 192d Hadamard-rotated 3-bit** + norm-preserving scale; reject unprotected uniform 3-bit K).
- **RAM Budget Drop (`~24.44 GiB → ~21.45 GiB`)**:
  - 1M cold KV parent pool shrinks from `7.68 GiB` → **`~4.69 GiB`** (`-3.0 GiB` RAM recovered → **`~10.5 GiB` free RAM** for multitasking).
  - Cold-page PCIe fetch volume drops by **~39%**, reducing tail latency on cold QSA hits.
- **Quality Impact**: Expected marginal KLD `~+0.0004–0.00086` nats on cold pages only, zero token loss.

---

## 4. Verification & Adoption Gates

1. **Opt-in & Safety**: Default OFF; OFF must remain bit-identical to baseline `mix-s`.
2. **Strict 0-SSD**: `pswpin == 0`, `pswpout == 0`, `pgmajfault == 0` across 256K, 512K, and 1M runs.
3. **Quality Gate**:
   - Step 1 marginal KLD vs full VRAM `k8v4`: `~0.000` (exact parity).
   - Step 2 marginal KLD vs Step 1: `<= 0.001` (hard reject if `> 0.005`), plus 256K/512K/1M Needle-in-a-Haystack recall check (code identifiers + Japanese).
4. **Throughput Gate**:
   - Hot-window decode (MTP on): **`>= 100 tok/s`** (Code & JA).
   - Cold-hit 512K–1M decode: record p50/p95 tok/s and PCIe fetch stalls via `rocprofv3` (`M10`/`M13`).
