# Phone session 2026-12-15: Swift optimization scan (no hardware measurements)

## Scope and state

- Base commit: `1e6357e9b91af01ebac3296beb3cb5fcdf414706` (`rx7800xt-opt`, Swift suffix lookup update)
- Working branch: `phone/20261215-candidate`
- Environment: Android/Termux host only; no ROCm GPU or RX 7800 XT. No new throughput, KLD, or Needle results were collected, and no engine source was changed in this session.

## Hardware-free checks run on the phone host

| Check | Result |
|---|---|
| `python3 tools/ci_hardware_free_all.py --quick --strict` | 8 PASS, 0 FAIL, 2 SKIPPED |
| `python3 -m unittest serve.test_prompt_encoder` | 7 tests OK |
| `python3 -m unittest tests.terminal.test_diet_l2_l3.TokenizerAndServeDietTests` | 4 tests OK |
| `weight_staging_test` (host build) | PASS |
| `suffix_drafter_test` (host build) | OK |

These checks only confirm the existing checkout; they are not hardware performance evidence.

## Current Swift bottleneck map (existing ledger/profile, not re-measured here)

At the 2026-12-13 Swift baseline (`~14.24 ms/round`):

- HC BF16 `rdna_gr_up` + `rdna_gr_down`: `2.129 ms/round` (~17%): bandwidth-bound (~680 MB/round).
- `native_mmvq_multi_kernel`: `2.016 ms/round` (~16%): 206 launches/round.
- Routed MoE `native_down_lds` + `native_gu_lds`: `1.756 ms/round` (~14%): IQ3_XXS unpack.
- Target Q6_K `lm_head`: `0.914 ms/round` (7.3%): ~415 MB/round.
- GDN state replay / step / conv: `0.770 ms/round` (6.2%).
- MTP draft Q6_K head: `0.664 ms/round` (5.3% of round; ~39% of 1.72 ms MTP).
- Router / QSA projections: `1.146 ms/round` (~9.2%).
- Copy / wait / commit: `0.551 ms/round` (~4.4%).

## Prioritized candidates already identified

### 1. Existing opt-in paths to A/B on gfx1101 first

- Same-input dense projection fusion: `STRATA_FUSE_DENSE_PROJ=1`.
- Packed Wave32 Q4_0 draft head: `--mtp-q4 head` + `STRATA_MTP_Q4_PACKED=1`.
- QSA early exit / Shelf aggregation: `STRATA_QSA_PREFIX=1`, `STRATA_SHELF_QSA_WAVE=1`, `STRATA_SHELF_QSA_DENSE=1`.
- Suffix / n-gram alternatives: `STRATA_MTP_AUTOSAM=1`, `STRATA_SHELF_NGRAM=1`, `STRATA_SHELF_PERIODIC=1`.
- Packed Q8_0 PLE transfer/image: `STRATA_PLE_Q8_TRANSFER=1`, `STRATA_PLE_Q8_IMAGE=1`.
- GDN / commit switches: `STRATA_GDN_COMMIT_SPLIT`, rolling/history, `STRATA_COMMIT_BATCH`.

### 2. New high-value implementation targets

1. MTP acceptance rate (largest short-JA lever): draft-only self-distillation / adaptive speculative depth / suffix-assisted speculation. Target verifier stays unchanged.
2. HC/GR kernel work: H01 shared coefficient computation across CTAs, H07 unused prefill mixer FP32 store elimination, H02 q8 tail fusion, H06 GR upmix LDS padding XOR.
3. Prefill: H08 GDN alpha/beta single projection + epilogue; H09 prefill RMS+RoPE LDS reload removal.
4. Short-context QSA identity skip (`1-G02`), mindful of fixed HIP Graph shape constraints.
5. Long-context QSA pruning/split top-k (`3-K02`, `3-K01`), only with exact ID parity and KLD <= 0.006 / Needle 3/3 gates.
6. Host/startup: tokenizer two-generation piece cache + count-only encoding (`S02`/`S03`), non-pinned CPU conversion scratch (`R03`), coalesced weight reads (`R09`).

## Unmerged candidate branches observed on origin

- `origin/perf/compact-mapped`: compact mapped transfers, QSA token state packing, MTP attention row reuse, QSA gate -> vector Q8_1 fusion, strided norm-RoPE reuse, MTP projection sharing, unified gfx1101 MMVQ dispatch.
- `origin/perf/mtp-map`: draft vocabulary remapping fused into HIP split top-probability reduction.
- `origin/perf/repeat-bitmap`: repeated history scan reductions in coupled sampling / MIX repeat penalties.

All three are unmerged and require real gfx1101 parity and A/B validation before any default change.

## Dead ends not to retry unchanged

`STRATA_HC_Q8=1`, `STRATA_KV_FP8=1`, `STRATA_L2_PF=2`, `STRATA_QSA_SEL_BATCH=64`, `GPU_MAX_HW_QUEUES` overrides, and the previously logged rejected kernel variants remain rejected; see `docs/RX7800XT_MEASURED_LEDGER.md`.

## Next hardware-side order

Run the Swift A/B procedure in `docs/SWIFT_Q4LITE_AB.md` on Ubuntu/ROCm 10.2 with the same Swift trunk, PLE Q8_0 direct, MTP Q4 and 95,324-token draft vocabulary:

1. Dense projection fusion and packed Q4 draft head, one switch at a time.
2. QSA prefix / Shelf wave and dense QSA arms.
3. PLE Q8_0 transfer/image arms.
4. Then review the unmerged perf branches and measure any adopted combination with exact IDs, KLD <= 0.006, Needle 3/3, zero swap/unintended spill.
