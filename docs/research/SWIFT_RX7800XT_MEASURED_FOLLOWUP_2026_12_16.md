# Swift RX 7800 XT: measured follow-up, December 16

The first objective in
[the architecture specification](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md)
is unchanged. These changes are candidates for its speed and quality goals,
not target results.

## Physical evidence used

[Session 2 and Session 3](../RX7800XT_MEASURED_LEDGER.md) used the Linux
display cap of 15,360 MiB with ROCm 10.2 and the Swift Heretic IQ3_XXS trunk,
direct Q8_0 PLE, and 95,324 JA+Code draft IDs. Session 3 reports Code
**156.06** and JA **127.67** committed tok/s (T=3, three samples each), and
32K prefill **3,793.80** tok/s / post-prefill decode **111.99** tok/s /
Needle **3/3**. Session 2 records true plain T=1 Code **92.10** tok/s
under its selected flags, and fresh 8K **3,858.49** tok/s wall-clock
(2,123.1 ms). The 8K MoE portion was 511 ms; GDN 489 ms, QSA 404 ms and HC
329 ms on the reported GPU timeline. The non-headless and alternate-draft
runs are not interchangeable. Neither the GPU-only 8K figure nor the
short-context speculative figure represents ordinary decode.

The latest T=3 run used a Swift-matched drafter. Keep the 95K subset;
the 48K test reduced accepted/committed yield from 2.42 to 1.66 tokens per
round and the one-layer drafter slowed down at widths 4, 5 and 6. Do not
re-enable HC Q8, streamed GR, or approximate routes based on theory alone.

## Changes to test separately

- **Dense plain decode.** Single-column same-input Wave32 projection pairing
  targets the reported 3.73 ms/round Dense MMVQ + BF16 GEMV family. Use
  `--arm dense-t1-pair` to compare true T=1 with no drafter, suffix or lookup
  on either side. The marker must come from the actual 2048×(8192+4096)
  GDN dispatch; an environment variable alone is insufficient. Under the
  matched runner flags, at most 70 eligible pairs become 70 launches instead
  of 140; the actual model dispatch can be lower. This counts launches for
  the affected projections, not total launches or measured latency.
- **Packed draft head.** The [ordered packed head](SWIFT_MTP_Q4_PACKED.md)
  rebalances the 95K projection without fewer vocabulary rows or deeper
  speculation. It preserves the original softmax chains and launches, but
  increases intermediate logit traffic. Compare `--arm mtp-q4-ordered`
  and keep draft-head requantization identical on both sides.
- **Fresh and long prefill.** The [H11P IQ3 wide-load path](SWIFT_GFX1101_H11P_SHORT_B.md)
  targets the largest measured 8K mixer cost. A/B with
  `--arm h11p-iq3-wide` keeps B-short and GPU-only routing matched.
  Verify 8K wall-clock and a 32K boundary/Needle case, not just kernel time.
- **Router correctness.** The real-number cancellation proof does not imply
  equality after the legacy FP32 probability rounding. With seven logits
  at 1, two logits at 0 and 1e-8, and the remaining logits at -5, the last
  selected expert at k=8 changes from ID 7 to ID 8 in the logit-first route.
  The default again ranks rounded probabilities, including ID ties.
  `STRATA_HIP_ROUTER_LOGIT_FIRST=1` reproduces the previous experiment only.
  The Session 3 throughput must not be attributed to the repaired default.

Use the [content-pinned input receipt flow](../SWIFT_Q4LITE_AB.md#repeat-the-measured-layout-swift-heretic-comparison)
for the real GGUF-in-place trunk and Q4_K/Q4_K MTP. The old harness's packed
expert or Q4_0 draft checks remain unchanged when that flow is not selected.
Controls for T=3, native geometry, device/VRAM policy and matching artifacts
do not infer a physical throughput gain.

## Promotion evidence

On the same physical board, run at least three alternating pairs per arm
with separate short Japanese and code controls, fresh 8K, 32K Needle, and
long thinking/continuation. Keep model/hash, cap, power profile, context,
seed and QA inputs matched; record fallback behavior, effective GPU slots,
TTFT, sustained per-bin decode, KLD, Needle, swap and unintended spill.
Do not use a shorter reasoning budget to hide slowdown. Existing task-quality
screens show why: thinking-512 raised reasoning from 5/6 to 6/6 but total
passed fell 16/18→15/18 with a language leak and code truncation. Keep that
independent quality test and the 24-hour gate. No new physical timing or
quality result is claimed in this follow-up.
