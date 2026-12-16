# R22 Lane 04: QSA Flash-Decode Split-KV 60-CU Scheduler & Deterministic Online-Softmax Merge

- **Target**: `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, AMD Radeon RX 7800 XT `gfx1101`, 60 CUs, Wave32, 64 MiB MALL, ROCm 10.2)
- **Track**: Track A Exact (`Delta-KLD = 0.0`, `< 1e-6` parity vs single-pass FlashAttention, 0-ULP deterministic reduction)
- **Opt-In Flag**: `STRATA_R22_QSA_SPLITKV_60CU=0` (strict default-OFF)
- **Date**: 2026-12-16
- **Status**: Host-verified (C++20 reference, partitioner, accounting, and parity suite passing with `-Wall -Wextra`); **default-OFF** pending physical RX 7800 XT A/B gate.

## 1. Problem: 60-CU Underutilization During Long-Context Batch=1 Decode

With GQA head-group KV reuse, each workgroup processes one KV head and all $G = H_q / H_k$ query heads sharing that KV head so $K$ and $V$ are streamed from VRAM/MALL once per KV head rather than $G$ times. At `batch = 1` with $H_k \in \{4, 8\}$ KV heads, unsplit Flash-Decode launches only $B \cdot H_k$ workgroups across RX 7800 XT's 60 CUs:
- **$H_k = 4$** (`G = 8` for `Hq = 32`): 4 workgroups -> **6.7% CU occupancy** (**93.3% CUs idle**).
- **$H_k = 8$** (`G = 4` for `Hq = 32`): 8 workgroups -> **13.3% CU occupancy** (**86.7% CUs idle**).

Both configurations leave more than 85% of the GPU's compute units and memory-request concurrency idle across 4K–32K context decode.

## 2. Two-Phase Split-KV Design & Deterministic Merge

Implemented in `engine/include/strata/kernels/r22_qsa_flash_decode_splitkv.hpp`:

1. **Exact 60-CU Split-KV Partitioner (`plan_split_kv`)**:
   - Computes $S = \operatorname{clamp}(\lceil (C_{\text{target}} \cdot W_{\text{target}}) / (B \cdot H_k) \rceil,\; 1,\; \min(S_{\max}, \lfloor L / L_{\min} \rfloor, L))$ with $C_{\text{target}} = 60$, $L_{\min} = 256$, $S_{\max} = 64$.
   - Partitions $[0, L)$ into $S$ contiguous, non-overlapping, non-empty ranges aligned to `kv_tile_tokens = 32` (Wave32 KV tile granularity) at every interior boundary whenever $\lceil L / 32 \rceil \ge S$.
   - Automatically falls back to `ExecutionPath::UnsplitFallback` ($S = 1$, 0 B partial buffer) when `enabled == false` or when $L < 2 L_{\min}$.

2. **Phase 1 — GQA Head-Group KV-Reuse Online Softmax (`splitkv_phase1_gqa_online_softmax`)**:
   - Launches $B \cdot H_k \cdot S$ workgroups (`60` WGs for $H_k=4$, `64` WGs for $H_k=8$).
   - Each workgroup streams $K[b, h_k, \text{start}..\text{end})$ and $V[b, h_k, \text{start}..\text{end})$ once into `alignas(16)` LDS (`SplitKvPhase1LdsBlock`, **1,408 B** per workgroup, 2.15% of 64 KiB CU LDS) and updates all $G$ query heads in the group.
   - Writes compact 16-byte `SplitKvPartialHeader` (`max_logit`, `sum_exp`, `token_count`, `split_idx`) plus unnormalized FP32 `acc[D]` (528 B/record at $D = 128$) into a MALL-resident partial workspace.

3. **Phase 2 — Deterministic Left-to-Right Milakov-Gimelshein Merge (`splitkv_phase2_deterministic_merge`)**:
   - Reduces splits strictly in ascending order $s = 0, 1, \dots, S-1$ inside `alignas(16)` LDS (`SplitKvMergeLdsBlock`, **1,536 B** per workgroup, 2.34% of 64 KiB CU LDS), avoiding atomic contention and workgroup-completion-order non-determinism:
     $$m_{\text{new}} = \max(m_{\text{acc}}, m_s), \quad \alpha = e^{m_{\text{acc}} - m_{\text{new}}}, \quad \beta = e^{m_s - m_{\text{new}}}$$
     $$l_{\text{acc}} \leftarrow l_{\text{acc}} \cdot \alpha + l_s \cdot \beta, \quad o_{\text{acc}} \leftarrow o_{\text{acc}} \cdot \alpha + \text{acc}_s \cdot \beta$$
   - Final normalization $O = o_{\text{acc}} / l_{\text{acc}}$ executes once after split $S - 1$, yielding 0-ULP repeatability across runs and overflow immunity under large logits.

## 3. Verified Host Metrics (`B=1`, `Hq=32`, `D=128`, RX 7800 XT 60 CUs)

Compiled and verified via `g++ -std=c++20 -O2 -Wall -Wextra` (`engine/tests/r22_qsa_flash_decode_splitkv_test.cpp`):

| $H_k$ | GQA Reuse | SeqLen | Splits | WGs (Unsplit -> Split) | CU Occupancy (Unsplit -> Split) | Occupancy Gain | Partial Buffer | % of 64 MiB MALL | Max Abs Error | Max $\Delta$-KLD | Argmax Drift |
| ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8x | 4,096 | 15 | 4 -> 60 | 6.7% -> 100.0% | **15.0x** | 247.5 KiB | 0.378% | `8.75e-08` | `7.42e-15` | 0 |
| 4 | 8x | 8,192 | 15 | 4 -> 60 | 6.7% -> 100.0% | **15.0x** | 247.5 KiB | 0.378% | `1.01e-07` | `7.47e-15` | 0 |
| 4 | 8x | 16,384 | 15 | 4 -> 60 | 6.7% -> 100.0% | **15.0x** | 247.5 KiB | 0.378% | `9.41e-08` | `9.09e-15` | 0 |
| 4 | 8x | 32,768 | 15 | 4 -> 60 | 6.7% -> 100.0% | **15.0x** | 247.5 KiB | 0.378% | `1.29e-07` | `8.04e-15` | 0 |
| 8 | 4x | 4,096 | 8 | 8 -> 64 | 13.3% -> 100.0% | **7.5x** | 132.0 KiB | 0.201% | `9.31e-08` | `9.44e-15` | 0 |
| 8 | 4x | 8,192 | 8 | 8 -> 64 | 13.3% -> 100.0% | **7.5x** | 132.0 KiB | 0.201% | `1.06e-07` | `9.61e-15` | 0 |
| 8 | 4x | 16,384 | 8 | 8 -> 64 | 13.3% -> 100.0% | **7.5x** | 132.0 KiB | 0.201% | `7.17e-08` | `7.41e-15` | 0 |
| 8 | 4x | 32,768 | 8 | 8 -> 64 | 13.3% -> 100.0% | **7.5x** | 132.0 KiB | 0.201% | `8.89e-08` | `9.39e-15` | 0 |

Additional verified checks:
- **Worst-case parity across 4K–32K matrix**: `1.295e-07` (`< 1e-6`), **worst-case Delta-KLD**: `9.607e-15` (`0` argmax drift), **0-ULP** bit-identical repeat determinism.
- **Edge & stress tests**: 8 unaligned/short sequence lengths (`1..1025`), sharp logits (`±12`, `< 1e-6`), extreme overflow-immunity logits (`±80`, `< 1e-5`, `0` NaN/Inf, `0` argmax drift), and `batch = 2` (`8` splits).
- **LDS footprints**: `SplitKvPhase1LdsBlock = 1,408 B` (`alignas(16)`), `SplitKvMergeLdsBlock = 1,536 B` (`alignas(16)`), `SplitKvPartialHeader = 16 B` (`alignas(16)`).

## 4. Hard Invariant Compliance & Physical RX 7800 XT A/B Gate

- **Default-OFF Opt-In**: `QsaSplitKvConfig{}.enabled == false` enforced via `static_assert`; runtime env switch `STRATA_R22_QSA_SPLITKV_60CU=0` defaults OFF without cached static env reads or raw integer parsing.
- **Alignment & Safety**: Every LDS/partial struct and array member is `alignas(16)` with compile-time `static_assert`s on `alignof`, `sizeof % 16 == 0`, and `offsetof % 16 == 0`; zero unsafe cross-lane DPP flags.
- **Required Physical A/B Gate Before Default-ON**:
  1. Greedy-decode parity on RX 7800 XT (`gfx1101`, ROCm 10.2) across 4K–32K contexts: `Delta-KLD = 0.0`, `0-SSD` spill under `STRATA_HIP_SAFE_CAP_MIB=15872`.
  2. `audit_shared_align.py` clean (`P0=0 P1=0 P2=0`) on the HIP device kernel instantiation.
  3. Paired alternating A/B decode benchmark (`N >= 5` runs, warm MALL) demonstrating statistically significant long-context decode `tok/s` gain with zero short-context regression.
