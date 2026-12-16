# Swift: distinguish useful speculative work from wider verification

Session 5's [measured ledger](../RX7800XT_MEASURED_LEDGER.md) supplies two
separate controls. The following derives work budgets from the reported short
runs; it is not a new measurement or an estimate of achieved speed.

| Session 5 control | Committed tok/s | ms/round | Implied committed tokens/round |
| --- | ---: | ---: | ---: |
| Swift MTP + suffix, Code | 194.44 | 12.42 | 2.415 |
| Swift MTP + suffix, JA | 168.65 | 12.34 | 2.081 |
| DFlash2 Q4, cap4 | 155.99 | 12.82 | 2.000 |
| DFlash2 Q4, cap6 | 158.55 | 13.68 | 2.169 |

At the Code round cost of 12.42 ms, even five committed tokens per round
would be only about 403 tok/s. At its measured acceptance, 1,000 tok/s would
require about 2.415 ms/round. Neither changing only the window width nor
treating verification of rejected rows as free can close the gap. When wider
windows are profitable, the hardware objective is to reduce target reads,
discarded work and launch/commit time **while** increasing true committed
tokens/round. The original [first targets and quality gates](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
are unchanged.

## What the trace can tell us

An eligible `--decode-bin-tokens` run now separates each bin's verified
rows, rows outside the emitted prefix after a rejection, and accepted
outputs clipped by the generation limit. It also groups counts and whole
round timing by actual width and the trace's suffix tag. Do not give an
untagged window a drafter name based on this flag alone. The initial token
belongs to TTFT and is not in these bins. Times include entire windows,
not individual rows; there is no proportional speedup claim based on row
counts. Compare only matched runs with identical prompt and output limits,
asset hashes, placement, and quality gates. Fixed arms that do not support
tracing still have unmeasured late bins.

## Where to invest based on that evidence

1. **If width rises but committed tokens/round do not:** keep requests at
   a measured width; improve draft selection or remove noncommitted state
   work without changing the accepted trajectory. A width-only gain has
   to survive both code and Japanese plus 32K + 8K continuation. Include
   accepted depth, source and full verification quality controls.
2. **If unchanged-width rounds are slower late in a long generation:**
   compare QSA/KV and PLE logical movement against separately profiled
   launches and continuous VRAM/GTT telemetry. Compare plain T1 and the
   fixed speculative path independently. End-of-run VRAM alone cannot
   show an earlier spill.
3. **If measured cost follows resident weight traffic even at T1:** start
   with Compact HC versus BF16 at identical actual expert placement and
   the same display mode. Separately measure fresh prefill, since a
   materialized HC view costs traffic even when decode saves it. Use the
   [Compact HC paired runbook](SWIFT_MTP_COMPACT_HC_R28_2026_12_16.md).

A CPU simulation, accounting counter, HIP compile or trace does not promote
an opt-in. Require RX 7800 XT timing, quality and stability evidence before
changing defaults.

## R29 routes prepared for those checks

| Area | Actual change | Scope of evidence |
| --- | --- | --- |
| Serial MTP | [Prepare rows once](SWIFT_MTP_SERIAL_META_R29_2026_12_16.md), then reuse the positions in continuation graphs. The fixed T3 short and long A/B varies only the metadata switch and checks completed routes and entire verifier output. | Typical two-draft round: one fewer staging launch. Three input rows, 16 heads, two proposals: 332 → 20 logical mapped payload bytes. CPU and gfx1101 build evidence, not PCIe counters. |
| DFlash2 Top-16 | [Retain each lane's best remaining candidate](SWIFT_DFLASH2_TOPK_R29_2026_12_16.md) and rescan only the winning lane. Global merge, vocabulary and score order are unchanged. | For 95,324 vocabulary IDs: 23,840 → at most 1,580 local candidate inspections per workgroup. This is exact selection inside DFlash2, not vocabulary screening or measured inference speed. |
| GDN prefill | [Compose convolution history with packed inline Gram gates](SWIFT_PREFILL_DISPATCH_AUDIT_R27_2026_12_16.md) rather than paying for both sets of intermediate work. | Eligible 8K layer: 4 MiB less intermediate read/write versus the conv bundle, or one less launch versus the inline-Gram path. Two baselines for one change; do not add the savings. |
| Strict paged QSA | Extend exact shared endpoint/page lookups to the existing paged route without changing resolve/copy grouping. If the mapped path cannot run, rebuild the original dense IDs before fallback. | Eligible 8K mixed chunk: 8,392,704 fewer logical ID write bytes and one fewer dense selector launch per layer, now in the strict paged route. Not a new resident-mode gain. |
| Compact HC | [Cache Up views during one layer-major visit](SWIFT_LM_COMPACT_HC_UP_VIEWS_2026_12_16.md), with independent attention and FFN lifetimes. If 4 MiB more scratch is unavailable, retain stock staging and the original plan. | At 8,192 rows, 512-row chunks and 4,096-row superchunks, 1,280 → 160 restores; 5,120 → 640 MiB logical BF16 writes. This does not change the GEMM or its order. |
| Resident PLE | Decode eligible warm Q8_0/CP2 rows directly during scalar issue/collect, incremental and partial windows. Keep raw tickets for the R21 dedup or ordinary fallback. | 64 MiB resident fixture and 35,000 windows: CPU median 92.48 → 69.08 ms (T1) and 285.62 → 208.67 ms (T3); no SSD reads and exact outputs. Not engine throughput. |
| Server and tokenizer | Compact long native prompt wire serialization and join cached detokenized pieces in bounded groups. Cold misses use the original order; protocol, errors and UTF-8 behavior remain intact. | CPU isolated, 1,048,576 IDs: prompt CSV 117.73 → 87.61 ms; warm detokenization 166.28 → 67.23 ms. Not GPU prefill, decode or cold end-to-end latency. |

Keep the unmeasured GPU switches default-off. A component's route receipt
or a reduction in logical bytes is necessary for causal attribution, not
enough to confirm that the complete workload got faster.
