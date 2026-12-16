# Swift RX 7800 XT route and evidence inventory

Run from the current checkout:

```bash
python3 tools/swift_route_inventory.py --summary
python3 tools/swift_route_inventory.py > swift-route-inventory.json
```

The inventory reads the same `ARMS` and resolved `arm_env()` maps as
[`bench_swift_q4lite.py`](../../tools/bench_swift_q4lite.py). The long suite has
[its own eligibility filter](../../tools/bench_swift_long.py). A flag used to
hold both sides constant is not an A/B axis. Exporting an unregistered
`STRATA_*` flag into the runner does not work: inherited overrides are stripped.

| What must be proven | Source of truth |
| --- | --- |
| Flag read / candidate dispatch | Resolved native source, build target and exact arm conditions. A quoted include or literal is only a discovery lead. |
| Candidate actually ran | Arm-specific launch/completion receipts in a pinned A/B run. A startup message, positive synthetic receipt or graph capture alone is insufficient. |
| Physical performance and quality | Paired target-board run with matching binaries/model/profile/prompt, route and placement receipts, exact output or designated quality gate, zero unintended spill, and preserved raw logs. See the [A/B guide](../SWIFT_Q4LITE_AB.md) and [historical measured ledger](../RX7800XT_MEASURED_LEDGER.md). |
| Release/default adoption | Measured performance, matching KLD/Needle and long/short regressions, and stability under the [unchanged target](RX7800XT_DECODE_200_ARCHITECTURE_REDESIGN_2026_12_15.md). |

The scanner checks 33 numbered R19/R20/R21/R22/R24 **headers** as a separate
scope. A test-only include path shows a prototype was exercised in a fixture,
not that the engine launches it. It follows local quoted includes, does not
evaluate compiler flags, and cannot distinguish old upstream, backend-specific,
or default-ON flags from currently useful experiments without manual reading.
The R22 generic arm catalog is advisory; it does not prove these names are
present in the active Swift binary. Do not translate counts into throughput.

## R27: newly matched board-time contrasts

| Candidate | Actual board case and evidence |
| --- | --- |
| `mtp-attn-live-chunks` | Fixed native Q4_K T3, 32,768-cell draft window, 95,324 IDs, matching V2 merge and no suffix/split/batch. The runner requires completed eligible attention for **every** offered proposal on both sides, not a capture marker. |
| `pf-shared-pfg`, `pf-shared-pfg-padded` | Two independent S23 contrasts, exact 8,192 fresh prefilled rows (8,193 prompt IDs), fixed slots, pinned assets. Both arms must report the actual reference or paired kernel route on all 40 layers with the same stride. Compile-time MMQ or another GEMM fallback cannot count. |
| `qsa-wide-masks` | Decode-only switch; the legacy combined prefill/decode switch is held off. Run plain T1 with an input of at least 131,072 IDs, resident INT8 and a wide allocation, e.g. 262,144 cells. Require a completed ten-layer route on both sides and exact sampled logits and all output IDs. |
| `mtp-q4-packed-ids` | Isolated native T4 with the **same** packed Q4 head in both arms and no ordered/lookup/suffix path. Verify completed no-confidence contrast and full rejected-window logits, not only greedy IDs. |
| `gdn-gram-gate` | Both sides run Gram, decay and packed factors. Compare the standalone gate/β producer with the Gram-inline producer; matched launch schedule and full eligible GDN layer receipts. |
| `gdn-conv-bundle-norm` | Both sides run conv norm-once, then test the bundled vs separate gate/history launches. Do not compare this against a control that repeats normalization. |
| `h11p-iq3-scale-reuse` | Match wide IQ3, short-B, chunk and expert schedules. Test reuse independently from fold, zero-tail and multi-flag bundles. |

The JSON `standalone_registry_coverage` records which of the contrasts can
also run the short and 32K controls, and which require standalone inputs.
For paths with different admission conditions, a reachable flag is not
enough: retain the source read in the queue until both reference and
candidate have observable execution. The legacy wide-mask **prefill**
route is one such independent entry. Event-wait controls such as
`STRATA_PREFILL_COPY_WAIT_DEDUPE` are not generic default-OFF arms (HIP
defaults depend on the issuer path). Keep source-only discovery separate
from production implementation and measured wins.

The checked-in [Swift Linux display-cap receipt](../bench-results/swift-cap-20261215.json)
pins `mtp-rt-q4`. It is not an in-place receipt for Session 3's
`mtp-heretic` or proof of today's candidate; generate a fresh manifest from
the exact local files before measuring. Older Windows/other GPU records
remain historical, not replacements for matched Ubuntu/gfx1101 evidence.
