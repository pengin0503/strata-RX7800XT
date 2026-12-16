# Swift R8: bytes and rounds per **committed** token

**Decision:** stop sweeping kernel parameters. Remove weight passes and
unproductive verification rounds. On the [first-objective hardware and
quality contract](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
even an ideal single pass over the modeled projections is too large for
260 plain tok/s *if those bytes traverse GDDR every token*. The priority
is exact reuse or a smaller representation, not a claim of measured
bandwidth saturation. No new RX 7800 XT counters or throughput here.

## What the device already showed

[Ledger, Dec 15 Sessions 2/3](../RX7800XT_MEASURED_LEDGER.md): Ubuntu
24.04.5, ROCm 10.2, display 15,360 MiB, mode 5 COMPUTE, Swift Heretic
IQ3_XXS, HC BF16, direct Q8_0 PLE. Do not pool the mtp-rt-q4 and
mtp-heretic stacks. [Router equivalence changed after those
runs](SWIFT_RX7800XT_MEASURED_FOLLOWUP_2026_12_16.md); retime the current
revision. These factors compare the recorded clocks to the goals, not
candidate improvements.

| Separate workload | Recorded tok/s | First objective | Required factor |
|---|---:|---:|---:|
| S2 Code true T1 | 92.10 | 260 | 2.82× |
| S3 Code T3, median of 3 × 256 | 156.06 | 1,000 | 6.41× |
| S3 JA T3, median of 3 × 256 | 127.67 | 1,000 | 7.83× |
| S2 fresh 8K | 3,858.49 | 12,000 | 3.11× |
| S3 fresh 32,767 rows | 3,793.80 | 11,000 | 2.90× |
| S3 decode after 32K (Needle 3/3) | 111.99 | 950 | 8.48× |

Plain Code needs 10.858 → 3.846 ms/token. S3's separate `--spec 2`
75.13 row is not evidence of true T1. S3 recovered 400 expert slots;
fetch time fell 1.015 → 0.484 ms/round. The reported dense MMVQ + BF16
(3.73) and HC (2.21 ms/round) motivate measuring weight traffic, **not**
adding GPU durations to wall time. Switching to 48K draft IDs reduced
the printed 2.42 to 1.66 tokens/round; widening the one-layer draft
to 4/5/6 lost speed. Keep the 95,324 JA+Code draft subset as control.

**Denominator check.** The printed yield is `(rounds + accepted) / rounds`.
The last window may extend beyond EOS or the output budget. In a
[separate auto-power dataset](../bench-results/swift-cap-20261215.json)
at `25ef78e4`, the six Code jobs `gb1..3` and `gc1..3` all emit 256 IDs
(hash prefix `51db8196917e`). Respectively they have 111+146 and 113+144
rounds+accepts, **257**, not 256. True yields are 256/111 and 256/113.
The faster set (median 2,041.3 → 1,963.9 ms) had **lower** yield but
fewer RAM blobs (3,487 → 1,665). This is not a controlled estimate of
the time per copy. Never multiply the S3 swap's rounded 2.42 by a
different run's median to infer exact milliseconds/round.

**Prefill.** 3,858.49 × 2.1231 is consistent with 8,192 timed rows;
the rounded ledger does not supply all prompt IDs. Native
[generate](../../engine/src/program/generate.cpp) times `n_prompt - 1`:
a new 8,192-ID job has 8,191 rows (682.583 ms allowed), whereas 8,192
fresh rows allow 682.667 ms. Keep TTFT separate. The S2 GPU interval
was 1,996 ms; the 127.1 ms difference is not a diagnosed host stall.
Even granting that *all* MoE 511, GDN 489 and QSA 404 ms could disappear
as disjoint critical-path work with everything else unchanged leaves
719.1 ms. They can overlap; HC (329) and router/shared (111) also
matter. Eliminate cross-family intermediates and repeated packing rather
than concentrating on one dispatch. The matrix-only proxy below gives
5,617,909,760 ops/row excluding the output projection, two per FMA.
At 12,000 this needs 67.415 TOP/s, 90.4% of a **hypothetical** uniform
74.6 TFLOP/s FP16 path, before recurrence, attention interactions,
unpacking and transfers. Mixed operations need their own calibration.

## Rebuild the projection inventory (not a DRAM counter)

```sh
python3 tools/swift_projection_budget.py
# Optional: original first shard or its first 11,006,688 bytes; audit requires NumPy.
python3 tools/swift_projection_budget.py --header "$PUBLIC_FIRST_SHARD" --audit-hc
```

[Public first shard](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF/blob/6e756eda6afacf513878395e435ba72364288f1d/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf),
[SHA and per-layer quant types](swift_deep_device_2026_12_14/swift_header.json),
[shape/type histogram](../../tools/swift_projection_budget.py). The header
was checked against the histogram and all 120 expert tensors, not a
local user's post-pack weights. Cross-check actual pack fingerprints
before applying it to a run. Use [GGML block geometry](../../terminal/tools/gguf_reader.py),
[split trunk](../../terminal/tools/qwen4_split_gguf.py), [compat-BF16 pack](../../terminal/tools/iq_pack.py)
(HC expanded, router narrowed), `STRATA_HC_Q8=0` and the
[native BF16 K/V → Q8_0 runtime copies](../../engine/src/core/native_dense.cpp),
not both the canonical and GEMV copies. Assume one GPU, full target
head, full indexer query, one stream of each distinct projection per
window, 40 layers, 8 unique routed experts of 256 per layer per row.

| Projection family | T1 logical bytes |
|---|---:|
| HC attention + FFN | 676,331,520 |
| GDN | 641,138,688 |
| Target output incl. final HC | 425,566,208 |
| Routed gate/up/down | 378,404,864 |
| QSA | 201,719,808 |
| Shared | 133,857,280 |
| Router | 41,943,040 |
| PLE projections | 41,943,040 |
| **Total** | **2,540,904,448** |

This excludes embeddings, norms, state, KV, draft, activation traffic,
cache-line padding, re-reads and transfer overhead. Caching, placement,
different layouts, partial execution and cross-window reuse change
physical traffic. For example, skipping just the ten indexer Q matrices
on an eligible dense-identity QSA path leaves 2,519,932,928 bytes.
[AMD raw bandwidth](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html)
is 624 GB/s decimal, **not** the marketed effective rate. Under the
one-GDDR-stream assumption the plain limit is 245.58 tok/s and the
260 budget is 2,400,000,000 B: **140,904,448 B over**. Even generously
keeping 64 MiB permanently cached still leaves 73,795,584 B over.

**First structural test: exact compressed HC replay.** The original Q8_0
blocks occupy 359,301,120 B. Reconstruct the *same* BF16 operand in the
consumer, without materializing a second global buffer or changing
dot-product order. Potential saving 317,030,400 B → total 2,223,874,048 B,
still requiring 578.21 GB/s at 260 before other work. `--audit-hc` compared
an integer significand/nearest-even reconstruction with actual `iq_pack`:
all 63,488 finite half scales × 256 signed codes (16,252,928 patterns)
matched including signed zero; both rejected 2,048 nonfinite scales.
Truncation disagreed 7,957,544 times. This is a CPU conversion proof
only. Require roundtrip identity against loaded weights or fall back;
a fused GPU consumer, occupancy, output parity and speed are unproven.
Do not revive S3's slower, drifting `STRATA_HC_Q8=1` arithmetic.

**Speculative model.** Common C = 2,162,499,584 B, routed R = 378,404,864 B.
If top-8 subsets are uniform and independent *between rows*, the mean
distinct payload is `B(T) = C + 32 R [1 - (31/32)^T]`. At 1,000 tok/s,
commits per round must equal or exceed round milliseconds. Ignoring all
other work, T3 needs 5.229 commits (impossible in 3); even identical
routes and 3/3 commits give only 736.75 tok/s under this model. T8 and
T16 need 7.818 and 11.195 commits respectively under independent routing.
These are not observed routes or a recommendation to force large T.
Jointly reduce common bytes, avoid low-yield rows and share repeated
experts. Judge by committed output divided by full wall time.

## Replace assumptions with evidence

Replay one matched **native one-shot** command as a separate diagnostic
(the benchmark harness may sanitize instrumentation); do not force a
width cycle, batch, split, prune routes, or enable QSA query omission.

```sh
STRATA_ROUTE_STATS=1:layers STRATA_DECODE_WALL_RECEIPT=1 \
  "$GENERATE" "${native_args[@]}" > "$PRIVATE_PROFILE"
python3 tools/swift_projection_budget.py --route-log "$PRIVATE_PROFILE"
```

Keep stdout private (prompt and output IDs). [Route stats](../../engine/src/core/verify_record.inl)
sum first occurrences within each window by width, layer and row, read
back once after the timed drain. [Selection](../../engine/src/core/verify_record_ffn.inl)
precedes any dynamic truncation; this is an **unpruned router model**,
not executed rows or PCIe/GDDR bytes. Check the launch settings separately.
Multiply each count by its own native blob size, not a padded slot or
an unweighted average. Divide the sum plus `C × rounds` by actual emitted
tokens. Missing coverage (including unrecorded multi-group widths),
wrong layouts or inconsistent summaries block analysis.

Legacy `decode` sums round times. The optional host wall receipt starts
before the loop, includes the first-token round, gaps and final
`apply_pending`/`wait_commit` drain, and excludes startup, prefill and
the diagnostic readback. Do not add TTFT, drain, or GPU time again.
Compare projection estimates and clock gaps **within** a diagnostic;
confirm improvements separately with instrumentation off.

```sh
python3 tools/rocm_measured_roofline.py --trace timeline.json --counters counters.json \
  --calibration calibration.json --target-tok-s 260
```

Use [the measured-window schema](SWIFT_MEASURED_CAMPAIGN_2026_12_14.md#phase-4-measured-roofline-not-static-peak-estimates).
For target inversion require calibration `agent` equal to trace agent and
matching non-empty `clock_profile` in counters and calibration. Supply
exactly one of `committed_tokens` or `fresh_prefill_tokens` for the
identical hash-bound GPU interval. Use 1,000 or 12,000 for the respective
short speculative or 8K workloads. Require real read **plus write** DRAM
bytes and operations on the same convention as empirical calibration.
Conditional time = max(bytes/BW, ops/rate), not their sum. Invert each
rate separately by target tok/s; missing counters or utilization above
calibration suppress the numeric budget. An uncovered interval need not
be a CPU stall. Do not substitute this static inventory or GPU trace rate
for physical end-to-end evidence.

Promote only with repeated matched, alternating controls on the current
revision, pinned assets, equal prompt/output IDs for exact paths, quality
and KLD checks, Needle and long-thinking controls, no spill or swap.
Native 1,048,576 context and 24-hour stability remain independent gates.
