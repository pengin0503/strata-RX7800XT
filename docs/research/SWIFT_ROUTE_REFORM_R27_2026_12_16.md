# Swift: runtime-route coverage and work removal (R27)

Baseline: `rx7800xt-opt` at `4b1146e`. Target remains the [full performance,
quality, context and stability specification](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md).
Build/host checks and synthetic timings do not establish results on the
physical RX 7800 XT. New experimental numerical/kernel routes are not
made default.

## Reproduce and inspect

- Run `python3 tools/swift_route_inventory.py --summary` or export the full
  JSON. It distinguishes isolated A/B axes from common settings, scoped
  source reads, and test-only research contracts. A quoted include scan
  cannot know an active build or real runtime route.
- Try the new [standalone comparisons](SWIFT_ROUTE_INVENTORY.md#r27-newly-matched-board-time-contrasts)
  one at a time. The [long harness](../SWIFT_LONG_AB.md#fixed-placement-same-binary-decode-arms)
  also accepts fixed-placement candidates that are eligible on both short
  inputs and 32K. It pins the binary, assets and prompts, keeps the two
  full continuations, and does not fake late-by-1K timing for arms that
  deliberately disallow tracing. Each fixed-placement summary binds the
  underlying per-case report and all-window quality digest.
- Candidate-only setup flags are not evidence. QSA wide masks require all
  ten layers on a completed solo replay, PFG requires actual S23 results
  for both projections or a successful fused launch on all forty layers,
  and MTP live chunks must account for every offered serial T3 draft.
  Require identical sampled logits/IDs where designated, fixed placement,
  and zero unintended expert file reads or swap. T4 confidence-elision
  accounting now admits the actual third proposal but rejects excess.
- Compare task quality and long-context retrieval separately from the
  sampled parity window. One untraced 8K continuation is not one million
  native cells or 24-hour stability.

The deeper subsystem reviews record retained and rejected paths:
[Decode/MTP](SWIFT_DECODE_MTP_RUNTIME_INVENTORY_R27_2026_12_16.md),
[Prefill](SWIFT_PREFILL_DISPATCH_AUDIT_R27_2026_12_16.md), and
[QSA/KV](SWIFT_QSA_KV_RUNTIME_INVENTORY_2026_12_16.md).

## Removed work / corrected behavior

| Area | Change and boundary |
| --- | --- |
| Native MTP | Resolve and validate the 26 actually consumed dense tensors with typed geometry at load; remove hot name searches and dead Q4 conversion of the unused index tensor. Bound draft-vocabulary cardinality before allocation. Do not zero-fill dense input immediately before a complete file read. Own the pending tail event and adaptive state per drafter; do not restage a no-proposal request or touch host staging while a previous DMA still owns it. |
| Long QSA/KV | Replace repeated generic planning scans only for the contiguous records produced by the prefill walks. Preserve paged resolve and attention spans, MALL boundaries and generic fallback. Fix stale CLOCK tags at epoch rollover without adding a normal-path barrier. See the [runtime inventory](SWIFT_QSA_KV_RUNTIME_INVENTORY_2026_12_16.md). |
| GDN Prefill | Inline gate/β generation into the already scheduled packed-factors Gram stage; at 8,192 processed rows remove a launch and 4 MiB logical read/write per eligible layer. Separately combine conv bundle with shared inverse norms, reducing the producer from three launches to one in that comparison. Neither result is a DRAM or wall-time measurement. |
| Packed draft head | Opt-in exact packed winner-only reducer drops confidence exponentials/sum scratch only under the existing no-consumer policy. Full 95,324-row projection, local tie order and target verifier remain intact; compared against the same packed head with probabilities in a fixed T4 arm. |
| H11P / Prefill | Add product-path gate/up/H/down parity fixtures across ragged IQ3 batch tails; test short-B, fold variants, and packed scale carry independently. The scale candidate reduces source-issued per-lane/item scale reads from 31 to 8 in gate/up and 7 to 2 in down, with unchanged static register/LDS allocations in analyzed kernels. This is a derived instruction schedule, not DRAM telemetry. The existing shared-PFG fusion now has positive receipts on both sides. |
| Model and PLE loading | Map the same validated GGUF descriptor, and refuse direct-file access through a different inode. For eligible aligned independent Linux direct reads, use the caller buffer instead of a bounce copy. Apply host/cgroup RAM headroom to both PLE resident modes. For contiguous HC BF16 reads, reuse the validated descriptor position and overwrite-only scratch; no unnecessary seek or initial zero-fill. Sized expert cache constructs actual slot metadata and final pinned staging once, without temporary byte-shaped slots. |
| Serve / terminal | Optionally reuse the immutable pinned MTP expert image on repeated eligible prompt-room loans; reclaim still uploads exact bytes. Reduce chunked HTTP body reassembly, align backed-up per-token logprobs without rescanning consumed text, omit transient streaming envelopes on the unobserved JSON Responses path, and surface an unfinished native reply as a failure. In catalog setup, skip repeated discovery and stat work only when it cannot change file availability or disk-fit decisions. |
| Measurement | Verify the size and identity of both quality dumps and compare the complete byte-ordered rejected windows on exact arms. Drop the unused second-pass dump comparator. Reject mismatched modes, missing evidence, late route fallback and differing schedules rather than ranking the comparison. |

Host-only examples: 49,431 contiguous span cases matched the checked QSA
planner; 8K planner-only medians were about 188 → 4.5 µs in one
synthetic ten-layer fixture. Aligned O_DIRECT tests delivered 3,072,000
bytes directly to the caller and kept the unaligned bounce path.
CPU synthetic serving medians were 433 → 3.6 ms for 2,048 backed-up
logprob fragments and 154 → 10.3 ms for a 32,768-fragment final-only
response. A 16 MiB chunked fixture lowered traced peak Python allocation
from 33.6 to 18.6 MB. These are fixture-level host results, not inference
tok/s, and are not additive.

## Multi-request prompt-room snapshot check

This serving optimization needs persistent weights across requests; the
fresh-process Decode runner is not an equivalent test. With a matching
single-device Linux HIP native MTP server, use `--serve`, a fixed cache
and prefill chunk, `--suffix-draft 0`, and no batching/cache adaptation.
Hold `STRATA_MTP_ROOM_MIN=4096` fixed; vary only
`STRATA_MTP_ROOM_REUSE_SNAPSHOT=0/1` in fresh servers, alternating order.
On each server send three serial `GEN 128 ckpt=0 temperature=0 <IDs>`
requests with distinct long prefixes (at least 8,192 IDs), wait for each
`DONE`, and close with `QUIT`. Require `RESUME` to leave at least 4,096
fresh IDs and check both room-open and reclaim receipts for each eligible
prompt. A short control below the room threshold must not lend the bank.

A must never log reuse. In B, the first eligible lend takes its snapshot;
the second must log `strata mtp: reused prompt room expert snapshot bytes=N`
with the actual immutable bank size. The marker is once per bank, not a
per-request count. Each reclaim still uploads the identical bytes. Match
IDs and accepted/offered counts, record individual cold and repeat lend
timings, and keep ordinary prefill/TTFT and decode separate. That marker
and the host mock do not substitute for physical latencies.

## Still open

- Resolve unclassified source-only reads in the inventory by actual
  dispatch and eligibility. Do not enable diagnostic switches or every
  numbered research header indiscriminately. The 33 numbered headers in
  the scanned R19–R24 set do not supply a production path by themselves.
- The 131K decode-only contrast does not cover the older combined
  wide-mask prefill path; that requires its own baseline and witness.
  Fixed Top-M and unproven prefix pruning remain rejected because they
  can change selected cells or the target's output.
- No gfx1101 board was present in the cloud run. Physical timings, quality
  gates, 1M native execution, and 24-hour stability are still open.
