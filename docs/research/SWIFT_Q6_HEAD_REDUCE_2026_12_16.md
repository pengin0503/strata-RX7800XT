# Swift Q6_K target head: reduce before storing

For the ordinary native greedy T=1 path on gfx1101 only, an opt-in
kernel still evaluates every one of the 248,320 Q6_K logits. It keeps
the 2,048-input Q8_1 fragments as a wave works through 32 consecutive
complete output rows, preserving the baseline dot products, FMA/reduce
order and tie handling. Each group emits an eight-byte score/ID record
with an accumulated nonfinite bit, not 32 FP32 logits. A second stage
combines the existing 16 guard stripes, including losing/invalid
groups, and publishes the winning ID. No shortened vocabulary, score
pruning or adaptive stopping is involved.

The normal logit buffer is retained for fallbacks and downstream
requests. The greedy path uses only 62,080 B of intermediate writes and
62,080 B of follow-up reads instead of 993,280 B each. This is
**1,862,400 B less logical roundtrip traffic per eligible token**, not a
new VRAM saving. The original weight tensor still contains 417,177,600 B.
Lanes cooperatively load each superblock's 192 QL/QH payload bytes
rather than issue 512 bytes of overlapping requests. Cache
coalescing and added shuffles mean neither number is a DRAM counter.
There is no GPU wall-time claim.

The fast path needs the raw native resident Q6_K head and the usual
greedy/nonfinite guard. Split, packed, host, LoRA, sampling, and other
incompatible paths fall back to the full projection. Requests that
need full logits still obtain the reference view via verifier replay.
The normal full-logits file is not evidence that the on-device
candidate chose correctly, so the native parity fixture separately
compares the chosen ID and all 16 flags with the complete baseline.

Use the standalone [Swift A/B](../SWIFT_Q4LITE_AB.md) arm
`--arm q6-head-reduce --decode-wall-receipt`, or the long suite with
the same arm and pinned inputs. This compares the raw NT v1 control at
equal context and expert placement; it is not a comparison against
every optional Q6 kernel. The runner requires an actual dispatch
receipt and identical emitted IDs; before promotion run
`ctest -R q6_head_reduce_parity` on gfx1101 and then compare physical
wall time and quality, including long generation. The flag
`STRATA_Q6_HEAD_REDUCE=1` is default-off.
