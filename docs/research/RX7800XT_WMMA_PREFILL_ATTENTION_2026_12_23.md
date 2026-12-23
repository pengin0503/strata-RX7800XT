# RX 7800 XT (`gfx1101`) WMMA FlashAttention-2 Prefill (W12) — 2026-12-23

- **Target:** `KLDQ-v4 MCKP-IQ3_S` + DFlash-2 `INT4-Q4_K`, Ubuntu 24.04.5 LTS + ROCm 10.2 (`gfx1101`, display cap 15360 MiB, `SWAP = (0, 0)`).
- **Goal:** Eliminate the attention prefill bottleneck identified by the 8K profile (SWA + Global Q8 attention = 46.2% of prefill kernel time) using RDNA3 WMMA.

## 1. Implementation

New header: `engine/src/glimmer/hip/glimmer_w12_wmma_prefill_gfx1101.hpp`.

- **Tile:** BM = 16 queries × BN = 16 keys, D = 128; 4 Wave32 per CTA (128 threads), each wave handles a different Q head sharing the same KV head (16:1 GQA), all waves share staged K/V.
- **WMMA orientation:** Score `S^T[16 keys][16 queries] = K[16][128] × Q^T[128][16]`; Value `O^T[16 dims][16 queries] = V^T[16][16] × P^T[16][16]`. This keeps per-lane softmax state to one `(m, l)` pair per query column and avoids score/P LDS round trips.
- **V loading:** cooperative global load with fixed dim per thread into transposed `s_VT[128 dims][24 halfs]` (padding ensures conflict-free uint4 fragment reads).
- **Softmax:** causal + SWA window + finite guard; row max/sum via peer XOR-16 exchange (`strata::core::wave32_shfl_xor_f32<16>`); probabilities packed to half2 and peer-exchanged as 4 words; P^T B-fragment assembled directly in registers.
- **Epilogue:** after staging 16×32 f32 blocks in the freed `s_Q` region, rows are normalized and sigmoid-gated and written to `out_f32` / `out_f16` and optionally fused INT8 + scale (`out_q8`/`out_q8_scale`, same layout as `quantize_f16_to_i8_packed`) for IQ3 i8-WMMA.
- **KV formats:** template `<bool Q8KV>` supports FP16 KV (SWA/global) and 136 B/head Q8_0 KV (scales + int8 dequantized to FP16 on load).
- **Resources:** logical LDS 27,904 B (aligned 28,160 B), VGPR 248, scratch 0 B, spills 0. Occupancy 2 CTAs/CU (8 waves/CU), LDS-limited.
- **Dispatch (opt-in):**
  - `STRATA_GLIMMER_SWA_WMMA_PREFILL=1` in `launch_gqa_attn_causal_gated_batched`
  - `STRATA_GLIMMER_GLOBAL_Q8_WMMA=1` in `launch_gqa_attn_flash2_q8_prefill`
  - Both only for **M ≥ 32** (prefill chunks); decode/verify (M ≤ 16) stays on the existing Split-K paths.
- **Shared helpers:** reuses `hip_common::gfx_half16_t` / `hip_common::load_half16_lds` (moved to `glimmer_device_common.cuh`), `wave32_shfl_xor_*`, and is registered in `docs/MODEL_DEDUP_ARCHITECTURE.md`.

## 2. Correctness & microbenchmark

`glimmer_swa_test` extended with CPU FP32 references (Q rounded to FP16 to isolate layout; both FP16 and Q8 KV; f32/f16/q8 epilogues; tail rows 19/65; ring wrap cap=2560; indirect `d_pos_ptr`) and scalar GPU parity:

- CPU reference: max_abs 1.35e-5 .. 3.45e-4 (FP32/FP16 outputs); INT8 dequant reconstruction max_abs 2.07e-4 .. 7.30e-4.
- vs scalar GPU kernel (M=32..512, base=4096, window=2048, cap=2560): max_abs ≤ 1.235e-5, rel L2 ≈ 2.11–2.15e-4.
- Per-layer timing (warm, base 4096, SWA window 2048):

| M | W12 WMMA | scalar shared-KV | speedup |
|---:|---:|---:|---:|
| 32 | 0.413 ms | 0.807 ms | 1.95× |
| 64 | 0.444 ms | 1.508 ms | 3.40× |
| 128 | 0.457 ms | 2.478 ms | 5.42× |
| 256 | 0.874 ms | 4.463 ms | 5.10× |
| 512 | 1.531 ms | 8.183 ms | 5.34× |

## 3. End-to-end (KLDQ-v4 MCKP-IQ3_S, 3.78K prompt, ctx 6144, temp 0)

- Prefill: **8,730.6 / 8,808.6 ms (433.19 / 429.35 tok/s) → 6,584.2 / 6,629.7 ms (574.40 / 570.46 tok/s)**, ~**+32.4%**; generated token ID `21752` identical.
- 4.5K Needle (n = 0 / 250 / 500, `--ctx 8192 --max-tokens 24`): both arms retrieve `735291` 3/3; 24 generated IDs identical per position; prefill 8,736 / 8,794 / 8,828 ms → 6,567 / 6,595 / 6,635 ms.
- Decode 64-token code prompt: 107.99 → 107.96 tok/s (decode path unchanged; M ≤ 16 threshold preserved).
- Logit dump A/B on 3.78K prompt (16 rows): KL mean 7.7e-40, max 5.6e-39, top-1 100% (`compare_logit_files` PASS).
- `pswpin/pswpout = 0`, `/proc/swaps` empty.

## 4. Post-WMMA 3.78K Prefill profile (`rocprofv3`, total kernel 6,301.8 ms)

| Kernel | Calls | ms | % |
|---|---:|---:|---:|
| `gemm_wmma_iq3s_tile16_f16_pf64_kernel` | 800 | 2306.4 | 36.6 |
| `gemm_wmma_iq3xxs_pf64_kernel` | 984 | 1622.1 | 25.7 |
| `gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel` | 144 | 883.5 | 14.0 |
| `gemm_wmma_q4k_kernel` | 937 | 586.0 | 9.3 |
| `w12_gqa_attn_prefill_kernel` | 416 | 422.2 | 6.7 |
| `gemm_wmma_q5k_tile16_f16_kernel` | 576 | 260.8 | 4.1 |
| rest | — | 220.8 | 3.5 |

Attention is no longer the leading cost. Next targets are IQ3_S PF64 GEMM (`36.6%`), IQ3_XXS PF64 (`25.7%`) and fused gate/up (`14.0%`).

**Neutral/reverted follow-up:** IQ3_S PF64 with pre-converted FP16 grid LUT (`uint2 s_grid_h2[512]`, 4 KiB LDS) + 4-subblock qs/sg prefetch + half2 `db` multiply + `unroll 1`/`sched_barrier(0)` gave 3.78K prefill 6,541.2 / 6,562.3 ms → 6,514.6 / 6,551.8 ms (+0.3–0.4%, within noise), token ID 21752 identical. Reverted; IQ3_S PF64 needs a structural change rather than LUT/prefetch alone.

## 5. Gates

- `glimmer_swa_test` PASS (including new WMMA f16+q8 cases)
- `strata-glimmer --self-test` 20/20
- `glimmer_test_suite` 130/130
- `check_kernel_dedup.py` & `--check-env-hygiene`: 0 violations
- Lean 4 `StrataOptProofs.lean`: PASS (new `w12_wmma_prefill_lds_and_alias_bounds`)
- `ci_hardware_free_all.py --quick`: PASS
- Flags remain **opt-in default OFF** pending broader 32K/256K and independent-task validation before default promotion.
