# Fixed-width Swift draft work deletion (R8)

Two **independent, off-by-default** native CLI experiments on the
[Session 3 layout](../RX7800XT_MEASURED_LEDGER.md). Keep greedy T=3,
both proposals, the entire 95,324-ID draft subset, the verified target
and output/reasoning budget. Neither path implies measured speed,
model-quality parity, or a recommendation for general deployment.

## Remove unused confidence

With `STRATA_MTP_ID_ONLY=1`, the draft head still projects every row.
The normal argmax compares *local* indices (including ties and no-value
fallback), then maps only its final winner. Nothing requests a confidence:
the publish kernel receives a null probability pointer. Relative to
argmax + mapped top-probability, two full drafts save two launches,
190,648 per-logit exponentials and 762,592 bytes of logical logit reads,
not measured DRAM bytes. No VRAM allocation change. ROCm 10.2 gfx1101
compiled both mapped and baseline reductions at VGPR 14, SGPR 24, zero
private bytes and spills. Run `verify_parity --selftest` on device before
adoption. The ID-only arm must preserve the acceptance histogram too.

## Conditional neural tail relay

With `STRATA_MTP_TAIL_RELAY=1`, keep the ordinary first neural proposal.
Index only the prompt and committed output IDs. Before waiting on the first
result, require a matching seven-token anchor, or the same three-token
anchor and two successors seen together twice. Compare actual IDs; bucket
collisions can only replace entries. The second successor must be in the
loaded draft subset. Only on a witnessed offer is the host obliged to wait
before launching the next graph. If the first neural ID agrees, prefetch
the witnessed second token and omit its *whole* neural step, including its
attention, experts and draft head. A Q6_K 2048-wide head alone is
95,324 × 1,680 = 160,144,320 logical bytes per omitted pass. This is not a
memory-speed estimate. The 8,192-entry host index is 352 KiB on x86-64,
plus a vocabulary bitmap; index construction is part of startup.

The real K/V catch-up always runs for every accepted target row. The
omitted cell was provisional and the next catch-up writes it before
attention. Both candidates must still pass the unchanged target prefix
test. If only proposal zero passes, suspend relay for 64 appended IDs.
The target-equivalence argument assumes causal, shape-invariant greedy
verification. Draft acceptance, grouping and routing can change; actual
GPU equality and task performance must be checked, not assumed. Do not
treat this as an exact reproduction of the old *draft* sequence.

## Replay and counterexample

```sh
g++ -std=c++20 -O2 -Iengine/include engine/tests/spec_lookup_handoff_replay.cpp \
    engine/src/spec/{draft_policy,suffix_drafter,draft_source}.cpp -o /tmp/lookup_replay
/tmp/lookup_replay docs/bench-results/2026-10-07-community-arc-b65-v01402/benchy-{short,long}.ids | grep '^relay '
```

CPU opportunity model, 20 paired seeds, synthetic positional errors
(roughly 80% and 75% correct) and assumed in-subset fixture IDs.
Counts below are sums, not measured tokens/s. The perfect-neural negative
control deliberately asserts that fewer neural passes can cost more total
target rounds.

| Fixture | Target rounds A→B | Neural steps A→B | Relays / probes |
|---|---:|---:|---:|
| Historical long half continuation | 9,229→9,228 | 18,418→18,278 | 138 / 225 |
| Historical long middle copy | 6,133→5,741 | 12,226→7,940 | 3,502 / 4,363 |
| Synthetic 32K + 8K novel or distant copy | 68,870→68,870 | 137,700→137,700 | 0 / 0 |
| Synthetic 32K + 8K recent copy | 68,870→63,823 | 137,700→83,913 | 43,693 / 54,659 |
| Repeated anchors with conflicts, perfect neural | 116,080→117,780 | 232,120→225,160 | 10,360 / 10,360 |

## Physical screen

Use [the matched Swift commands](../SWIFT_Q4LITE_AB.md) with
`--session3-controls --arm mtp-id-only` or
`--session3-controls --arm mtp-tail-relay`. Use the standalone
`bench_swift_q4lite.py`, untraced, with room for two additional verifier
cells. Do not combine with `STRATA_MTP_ROUND_CHAIN`, confidence rules,
sampled requests, forced/pipeline chains, explicit suffix/lookup, Q4
draft-head conversion or probability traces. No serial service/batch
changes. Measure short JA/code and long copy/edit/novel workloads
separately. The harness requires unique B-only counters, complete
two-proposal windows, actual timed relay hits on that arm, exact committed
prefix logits and matching output IDs. A no-hit run is **not evidence of a
win**. Keep raw logs for no-hit overhead and compare total wall time,
accepted/attempted tokens, KLD, Needle, zero spill/swap, task quality and
sustained stability independently. No RX 7800 XT run was available here.

The relay's accepted counter describes verifier decisions, not emitted IDs: EOS
and the final output cap can clip a verified tail.
