# R20: adversarial integration, Day-0 and heterogeneous execution

Base: 8aabcf195a1d79126f0737f9486cd7d36d0b663c (rx7800xt-opt).
Linux, gfx1101 native KFD/ROCm 10.2 compiler, sm_86 CUDA on OCuLink PCIe
Gen3 x4, 16+12 GiB VRAM, 32 GiB RAM; no swap or implicit SSD spill.
The previous R19 implementation is not a performance receipt. Hardware
qualification and long-context quality gates remain necessary.

## Implemented and checked

| Boundary | Actual defect and remedy |
|---|---|
| Native MoE W7 singleton | Existing default top-8, no-shared path did even/odd accumulation and skipped the canonical sequential FMA/zero-weight rule; an exact cancellation fixture with 1/8 weights and values [2^25,1,-2^25,0,...] produced 0.125 instead of 0. Corrected ordered accumulation with one lane per column (32 columns/wave instead of one). Zero-weight behavior follows the baseline. |
| Native Wave32 router W5 | Non-gfx1101 HIP fallback returned lane-local sum/max/min. Implemented actual lane reduction and added an independent full-32-lane board fixture. No claim of physical GPU parity. |
| Mixed FFN and LM | Old logic selected the legacy vocabulary split before testing FFN and host pin capacity, discarding feasible combined splits. Joint resource decision checks all three real capacities; retains a fitting qualified legacy split and restores optional head screen when falling back to FFN-only. Optional `STRATA_KFD_HETERO_JOINT_PLAN=1` ranks viable alternatives by FFN plus LM stage cost. |
| Gen3 cost | Small fenced packet measurement contained wire serialization, which was added again. Subtract packet payload/rate by direction before using residual fixed cost, preserve raw measurements and do not substitute incomplete calibrations. |
| Model intake and adapters | Remove unsupported fixed 4096 layer/8192 head/100000 expert caps in Desktop GGUF introspection; distinguish unavailable KV geometry from runnable model, do not allocate arrays from declared scalar layer count. Shared attention geometry feeds preview and external split estimate with actual wire ledger. Registry checks the advertised local adapter/wire/symbol contract without rejecting binary receipts simply for advertising additional formats. |
| API and Desktop sampling | HTTP request validation had a signed-64 limit while native READY negotiation and config accepted uint64 seeds; exact numeric or decimal-string HTTP values are now preserved through uint64. Desktop config accepts top_k=0 or larger valid int32 and full penalty window=-1, using exact JS numeric bounds for its input path. Legacy sampler wire selection remains explicit. |
| Desktop configuration and placement | Bound-file diagnostic reader reports invalid JSON with the line rather than throwing before validation. Physical GPU receipts retain bus/UUID, disambiguate AMD ordinal 0 and CUDA ordinal 0, and avoid inventing an assigned card for ambiguity. Legacy homogeneous ordinal-only inventory resolves a unique exact index, not array sort order. |
| Measurement | Decompose actual reported decode rounds into wall-ms/round and decode-tokens/round. Do not infer counts from rounded averages, equate them to acceptance, or compare a mismatched workload/termination. Include both metrics in paired report with a delta only for matched output/model/workload, execution mode, token counts and finish reason. |

R19 generic Checks additionally had 6 new server failures and 3 visible Desktop
failures compared with earlier run. All six server tests are covered by
real sampler negotiation in queue stubs and current valid/invalid boundaries,
not bypassed. The Desktop source guard now checks the actual finite
total-VRAM/free fallback; the two runtime defects are repaired. We do not
remove pre-existing non-target failures or claim the full generic Checks
workflow is green.

## Verification done in Dot cloud

- Core: W7 ordered cancellation fixture, 42/42 W7, 1082/1082 MoE host; W5 host
  groups and Router 5 groups, CUDA-path HIP translation units and Wave32 board
  fixture compiled with ROCm 10.2 to gfx1101/gfx1100 (10 objects). Actual board
  execution is pending. The pre-existing router source check now validates the
  actual gfx1101+wave32 runtime gate rather than an outdated guard spelling.
- Mixed: 81 conditions matched exhaustive lawful FFN/vocab oracle; 45 choose
  split, 9 improve the *modeled* objective versus previous distance heuristic.
  Actual capacity fixture held explicit FFN=4 with feasible AMD prefix <=65536,
  where earlier 131328 or full AMD does not fit. Linux KFD host C++23 suite,
  production CUDA-enabled KFD TU GCC14 syntax, Gen3 Python 7/7. No board speed.
- Day0: imported actual GGUF fixtures declaring 10001 layers/16384 heads/100001
  experts and a physically small header declaring 4294967295 layers without
  allocating declaration-sized arrays; no fake memory estimate. Actual adapter
  receipt with 80 formats. Six focused Node suites 92 pass, one real-binary
  skip. Root integrated related GGUF tests 58 pass/one real-binary skip.
- API: original six failed tests reproduced (two assertion failures and six
  subtest errors), repaired; targeted 51/51 including exact uint64 HTTP range
  and actual subprocess READY -> GEN. Legacy seed capability unchanged.
- Desktop: baseline above reproduced, focused 68/68 green, includes physical
  mixed ordinal and both native settings/raw run config sample boundaries.
- KFD harness: 63/63, including the historical 4E/4F arithmetic fixture.

## Re-evaluate the real evidence before selecting kernels

Source: [2026-12-31 measured ledger](../RX7800XT_MEASURED_LEDGER.md),
Wave 4E `final_256k_aq4` and Wave 4F `w4f_v2_aq4`.
The 247999 input-token/256 generated-token runs concern Swift HIP + CUDA
DFlash2, not Nano95B, not a native-KFD 256K-prefill receipt. Wave 4F added
a reserve parameter and reports 175 MiB desktop EGL, 10201/10240 resident,
and continuation past EOS. The answer compared through EOS is 34/34 exact,
but this does **not** establish equal 256-token generation semantics.

| Metric | Wave 4E | Wave 4F |
|---|---:|---:|
| Fresh input E2E tok/s | 3844.47 | 4067.26 |
| Decode wall (ms) | 1408.8 | 2023.8 |
| Reported rounds | 79 | 117 |
| Wall ms / reported round | 17.8329 | 17.2974 |
| Decoded 256 tokens / reported rounds | 3.2405 | 2.1880 |
| E2E decode tok/s | 181.72 | 126.49 |
| CUDA draft component (ms/r, reported) | 1.972 | 1.549 |

Use the explicitly counted 256/79 rather than transplanting the ledger's
3.27 tok/r (different accepted-token accounting). Faster per-round execution
did not translate into a faster measured output sequence. Comparison across
the post-EOS differing workload is diagnostic, not a regression proof.

At 4F's observed 2.188 tokens/round, even the impossible optimistic assumption
that the entire 1.549ms CUDA draft component could be removed from the critical
path gives about 139 tok/s. Attaining 260 tok/s at that same yield would
require <=8.42ms/r; at 17.30ms/r it would require >=4.50 tokens/r. These are
algebraic conditional objectives, not throughput predictions. 1000 tok/s at
17.30ms/r would require 17.3 committed tokens/r; the actual draft/verify
geometry must change for that target, not just another micro-tuning pass.
At longer contexts compare late-output 1K bins; quality or stopping policy
must not be traded for an easier token-rate denominator.

A measured 69.6/74.6 TF dense GEMM microbenchmark is already ~93% of its
stated peak, not the whole-model roofline. The 4F measured 256K prefill wall
is 60.9744s, compute 60.5063s, refill 0.4679s and reported host component
1.687s; the host component may overlap GPU work, so summing everything or
subtracting it as idle would be wrong. The 8K 12000 tok/s target is a
different workload. Do not claim long-prompt floor from short-prompt peaks.

Gen3 measured 3.19/3.38 decimal GB/s means 1 MiB wire payload alone takes
~0.329/0.310ms in the two directions. A 1 GiB repeated move is ~337/318ms
before fencing/staging; keeping weights resident, sending activation tiles
only, and overlapping independent work has more leverage than more copying.
Never assume bidirectional bandwidth doubles or that all transfers can overlap.

## Next architecture stages (ordered by leverage, not by model name)

1. **One executable graph/placement contract.** Resolve every operator via
   physical tensor role/encoding, shape/strides, accumulation semantics,
   available backend symbol and scratch/lifetime. The route receipt binds
   actual model/artifact, GPU PCI/UUID and route, while unknown estimates
   may select a tested generic path or a trusted external engine rather
   than reject the model by name. Keep verified current specializations.
2. **One resource and critical-path ledger.** Represent persistent rows
   (AMD/CUDA/RAM), shared owners, per-stage transient scratch, pinned relay
   and KV lifetime. Compute capacity against measured free resources and
   OS headroom; stage-aware cost is an objective, not a veto. Plan long
   prefill and decode separately without duplicating weights. Calibrate
   direction-specific wire rates and fencing in the actual machine. Use a
   dedicated receipt to verify each alternative actually ran.
3. **Round-yield first, not draft time only.** With a fixed model/draft and
   EOS policy, record proposed/verified/committed/rejected IDs, actual
   decision counts, branch width and time by 1K generated bin; match exact
   prefix and termination, separately compare pre-EOS and sustained long
   generation. Verify current default vs each new candidate singly. Use
   complete sample, KLD <=0.005, Needle 3/3, no rollovers/swap and real
   memory/physical GPU identity before default promotion.
4. **Day-0 compatibility / qualification.** Inspect real header/shards
   without downloading full weights when possible; test every graph op's
   typed shapes with small fixtures, then first valid inference, warm
   decode and paired 8K/32K/256K/long-reasoning checks. Only add a new
   architecture-specific operator after measuring an uncovered gap. No
   automatic SSD offload, reduced reasoning budget or model-label veto.
5. **Efficient board development.** Incremental affected TUs/HSACO,
   fast invariant/fixture smoke, one paired candidate screen at a time,
   then full qualification (no needless reload). Counter analysis must
   bind the same measurement window, agent, clocks and committed/fresh
   token basis. Use tools/rocm_measured_roofline.py for real counters and
   kfd_unified_bench.py for explicit decode-round decomposition. Report
   causal bottlenecks only when measured, rather than add dozens of
   speculative kernel flags.

New joint ranking is opt-in, no GPU speed claim for R20. The recommended
next expensive board pass is a controlled long-output 4E/4F-compatible
comparison and independent A/B of the corrected W7 on actual gfx1101
and the new capacity-first planner, measuring round yield alongside time.

Desktop TypeScript noEmit succeeded.
