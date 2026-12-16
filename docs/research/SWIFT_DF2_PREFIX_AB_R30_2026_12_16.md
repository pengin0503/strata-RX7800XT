# DFlash2 causal-prefix replay: matched cap-4 and cap-6 checks

Compare each cap with its own control on Linux with one RX 7800 XT
(gfx1101). This checks the Q4_0 DFlash2-only drafter with the same Q4_0
selector and the same pruned target vocabulary on both sides. It does
not compare DFlash2 to MTP or choose the better cap. The candidate is
opt-in, not a default/promotion recommendation.

Use the native `q4_lite` executable, an in-place Swift IQ3_XXS pack,
its exactly matching trunk and Q8_0 PLE GGUFs, a fixed expert profile
and a local Q4_0-selector DFlash2 pack. Add the DFlash2 pack's relative
path and SHA-256 to the existing `inputs_sha256` in-place receipt.
Keep the exact draft vocabulary in it too. The runner checks the DF2P index for Q4_0 projection matrices and both Q4_0 selector codebooks rather than relying on the startup summary. Omit `--mtp`; this
comparison has no MTP fallback and does not need any MTP files.

```bash
for cap in 4 6; do
  python3 tools/bench_swift_q4lite.py --arm df2-causal-prefix \
    --binary "$STRATA" --pack "$SWIFT_PACK" --native "$SWIFT_TRUNK" \
    --ple "$PLE_Q8_0" --profile "$EXPERT_PROFILE" --vocab "$DRAFT_VOCAB" \
    --df2-pack "$DFLASH2_PACK" --df2-cap "$cap" \
    --inplace-receipt "$ASSET_RECEIPT" --receipt-root "$ASSET_ROOT" \
    --expert-cache-slots "$MATCHED_SLOTS" --decode-wall-receipt \
    --tokens "$PROMPT_IDS" --max-context "$CONTEXT" --max-new 256 \
    --repeats 3 --scratch-dir /dev/shm --out "$RESULTS/cap${cap}" || break
done
```

Keep at least 100 MiB free in the quality-dump directory. Use a fresh
output path each time. Run the same pair separately on Japanese and
code, then on a long prompt/long-thinking workload, with full output
budgets and enough final-window context headroom. If the cache budget
differs from actual verified placement, also use
`--uniform-slot-budget` and keep both values fixed. A dry run checks
inputs/commands, not execution.

- Both sides pin causal attention, the same HIP graph, no fork,
  identical greedy output limits, disabled confidence cuts, suffix,
  lookup chains, expert adaptation and pipeline windows. Only
  `STRATA_DF2_CAUSAL_PREFIX=0/1` changes. Cap 4 and cap 6 separately
  request three and five DFlash2 predictions per post-TTFT window.
- A positive per-process completion record must cover the whole fixed
  schedule: `completed == rounds - 1`, full-width offers in every
  such window and zero ineligible draws. A device or pack startup line,
  a graph allocation, or matching final text cannot stand in for this
  record. Both sides must agree on the ordered draft-ID and FP32
  probability digest, the output IDs and acceptance distribution.
- The separate eight-output verifier capture compares every ordered
  logit row exactly, even rejected rows. The timed runs carry no logit
  dump or timing trace. Use committed tokens per decode wall second
  (including final drain); prefill, TTFT and whole decode are separate.
  Native GPU and actual expert placement must match, with no measured
  file spill or swap activity.

The full-cap control still launches all eight physical query rows.
The candidate may remove work only in the final draft layer. The
reference and candidate report the same logical active count, and the
route mode and full completion counters distinguish what ran. This
runner is not proof of actual DRAM traffic, 1M completion, or a speedup.
