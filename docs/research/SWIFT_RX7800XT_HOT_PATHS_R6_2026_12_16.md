# Swift hot paths: second measured-baseline follow-through

Base: `49d755a`. The [architecture targets](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
are unchanged: 260 ordinary and 1,000 committed speculative tok/s, 12,000
fresh 8K prefill tok/s, 1,048,576 native context, higher task quality and
24-hour stability. This work has **no new physical RX 7800 XT benchmark**.
The [measured ledger](../RX7800XT_MEASURED_LEDGER.md) is the speed source.

| Bottleneck from the physical profile | Change | Current evidence and cost |
|---|---|---|
| HC, 2.21 ms per reported round | Pair two Up workgroups and share the partial fold; use one group to normalize and write the outputs. | Up to 40 MiB of duplicate **logical** FP32 partial reads across 80 eligible halves per token. T1 BF16 device compilation: VGPR 54→50 and LDS 1,332→1,584 B, scratch 0. A larger group is not necessarily faster. |
| Short speculative yield, no improvement from widening the tested one-layer draft | [Direct MTP residual rows](SWIFT_MTP_DIRECT_ROWS.md): borrow verified residuals, preserve the chosen accepted row, reuse the single-stream routed Q8_1 input. | For T=3 and two draft steps, 397,856 logical copy bytes and up to three launches removed; 1,260 CPU flow replays under ASan/UBSan. Keep the full 95,324-ID subset and the same acceptance law. |
| Fresh 8K GDN, 489 ms in the recorded GPU interval | [Register L2 normalization](SWIFT_GDN_REGISTER_L2.md): normalize Q/K before their only global store; retain the original tap and reduction order. | Removes 11.25 GiB of source-level intermediate accesses across 30 layers at 8,192 batched positions; this is not a DRAM counter. Adds one barrier in the tile; gfx1101 code grows, VGPR 35→32, no scratch. |
| Long post-prefill generation, 111.99 committed tok/s after 32K in Session 3 | Switch the later QSA selection passes to one CTA histogram once the winning prefix contains at most 512 weighted cells. | Across 32 synthetic ReLU-shaped rows the histogram fold visits 786,432→532,480 bins; all-tie fallback keeps the previous schedule. Compared with prefix-only gfx1101: VGPR 66→62, static `ds_bpermute` 15→0, no scratch; code size increases. No attention or candidate is dropped. |

These four paths are individually opt-in. The physical matrix is in the
[standalone A/B runbook](../SWIFT_Q4LITE_AB.md#isolate-the-next-swift-hot-paths)
and [long runner](../SWIFT_LONG_AB.md). Use `--arm qsa-compact --max-context
40960` for the matched 32K + 8K continuation and short controls; A already
uses prefix-gated QSA. The compact route is for its eligible register
selector, not a claimed 1M kernel. Keep fresh 8K, late per-1K bins, exact
greedy output and sampled logits, full held-out reasoning/JA/code, Needle,
swap/spill and the independent soak gate. Do not shorten the prompt or budget.

## Host-side measurement overhead

The long suite parses the pinned input once (rather than one prepare parse
plus one for each of the four long modes). It still checks the file identity,
the budget per mode, and every child prompt echo. A synthetic CLI transcript
with 917,504 input and 131,072 output IDs used the same full IDs and produced
byte-identical condensed receipts. Python tracemalloc peak for digest plus
stdout validation/condensation fell from 90,280,242 to 12,913,935 bytes
(85.7%) excluding the existing reference lists. This is not model RAM or
GPU throughput. No raw prompt is written to the results disk in this mode.
