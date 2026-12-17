# Swift expert route map and VRAM placement

This is for the native Qwen4 Swift 40-layer, 256-routed-expert, top-8
geometry. It does not prune experts, rewrite GGUF, change routing, or
change a default. It complements the
[online learned-profile collector](SWIFT_Q4LITE_AB.md#t4-7-collect-a-swift-candidate-before-measuring):
the offline candidate has an inspectable route map and gives each training
domain equal weight, even if one produced much longer completions.

## Collect decode traces separately from timing

1. Freeze the native GGUF, profile, tokenizer, build, and sampling settings.
   Use fresh plain T1 one-shot runs with `--spec 5 --mtp-max-t 1
   --suffix-draft 0 --lookup-max-t 0 --lookup-chain 0 --pipeline-windows 0`,
   no draft model, and the usual expert pool (not `--no-pool`). Add
   `--dump-routing PATH` with a new path per request. For collection use
   `STRATA_VERIFY_ALL_RESIDENT=0`, `STRATA_VERIFY_DEVICE_HITS=0`,
   `STRATA_VERIFY_DEVICE_PLAN=0`; leave speculative, zero-copy mailbox,
   and custom router experiments unset. This keeps host-observed decode
   routes available; do not time the capture itself. The existing
   [trace collector](../terminal/tools/collect_profile_traces.py) can produce
   the same file format in routing mode; its stock prompt wrapper is not
   intended to sample long reasoning. For those samples supply properly
   templated Swift token IDs directly.
2. Use disjoint prompts for training and holdout in Japanese, code, and
   long reasoning. Keep independent source documents across both splits,
   not neighboring excerpts of the same document. Retain the successful
   engine logs and the token/binary/model hashes with the traces. The tool
   rejects byte-identical traces, malformed IDs and unequal layer coverage;
   it cannot prove a prompt was independent or infer a model hash from a
   trace. These logs describe observed **decode** routes, not prefill or
   model-wide usage. A training zero means only “not observed.”
3. Make a manifest alongside the paths (replace the placeholder with the
   SHA-256 of the actual GGUF). File paths are relative to the manifest.

```json
{
  "model_sha256": "<64 lowercase hex digits>",
  "domains": {
    "ja": {"train": ["ja-train.trace"], "holdout": ["ja-held.trace"]},
    "code": {"train": ["code-train.trace"], "holdout": ["code-held.trace"]},
    "long_reasoning": {"train": ["think-train.trace"], "holdout": ["think-held.trace"]}
  }
}
```

```bash
python3 terminal/tools/swift_expert_placement.py \
  --manifest routes/manifest.json --baseline /data/Swift-Heretic/expert-profile.bin \
  --slots 32 64 128 192 256 --out results/swift-route-map
```

Use a full existing **native** STRP as baseline (not a tuner's other
STRP dialect). The output directory must not exist. It will contain:

- `candidate.strp`: all 10,240 pairs, with exact training-frequency
  scores normalized within each domain. Ties retain baseline order
  within a layer. No held-out data is used for ranking.
- `expert_counts.csv`: train/holdout counts and candidate rank for every
  layer and expert, per domain.
- `report.json`: hashes, coverage by domain and per-layer slot budget,
  observed zero-count entries, and worst-domain movement. Optional
  `--layer-bytes` takes 40 comma-separated runtime expert sizes; it
  adds logical missed-weight bytes, **not** PCIe measurements.

## Test one placement change on the board

Use `--arm profile --candidate-profile results/swift-route-map/candidate.strp`
in the [existing A/B runner](SWIFT_Q4LITE_AB.md#t4-7-collect-a-swift-candidate-before-measuring)
with the same baseline. Use `--expert-cache-slots` equal to **40 times**
the chosen per-layer budget in both arms, and verify that both native
logs actually reached the same per-layer allocation. Choose the budget
from the deployment's memory limit, not from the best held-out result.
Test a separate matched run for short JA/code and the long-context case
that loses expert slots to KV. Don't alter expert blob formats or enable
learning during A/B. Compare exact IDs/quality, native hit and PCIe/file
counters, TTFT and late decode speed. Different GPU/CPU residency can
change rounding, even though all weights are retained. Keep the original
profile if quality regresses, or if an offline gain does not repeat on the
board. At 256 slots per layer, both full profiles already cover every
expert and a reordering cannot improve their steady-state route coverage.

## Screen 100 configurations without tuning on holdout

When there are at least two training traces from each domain, use the
separate search tool. Decide the hardware budget first: `--budget 64` is
2,560 slots over 40 layers, not a tuning result.

```bash
python3 terminal/tools/swift_expert_search.py \
  --manifest routes/manifest.json --baseline /data/Swift-Heretic/expert-profile.bin \
  --check-model /data/Swift-Heretic/trunk40.gguf \
  --budget 64 --out results/swift-placement-search
```

The development grid is five ranking rules at 20 fixed uniform budgets
(100 configurations); an off-grid requested budget adds five. The
rules are equal-domain frequency, pooled frequency, equal-trace frequency
within domains, support across independent captures, and median-domain
frequency. Development uses up to five deterministic folds of the
**training** traces. The report includes duplicate placement detection:
identical resident sets at the same budget are not distinct solutions.

Only a policy at the preselected budget can win. A winner must improve the
mean development-domain coverage without a decline in any domain; order
by worst-domain gain, then mean. The tool fits that one policy on all
training traces and screens it once on holdout. If it loses a holdout
domain, or makes no gain, no STRP is emitted and no runner-up is tried.
Do not use a rejected holdout repeatedly to tune the rules. A surviving
STRP is still only a physical A/B candidate.

Trace list entries can also be objects such as
`{"path":"case.trace","prompt_ids":"case.ids","rows_per_layer":256}`.
The search normalizes and hashes the supplied token IDs so reformatting
an identical prompt cannot pass as an independent example. A supplied
`rows_per_layer` must agree with the trace even if a truncated capture
happened to end on a full-layer boundary. A caller can also supply an
already normalized `prompt_ids_sha256` (little-endian uint32 IDs);
`search.json` distinguishes a declared hash from a checked file.
`--check-model` verifies the model before replaying trace files, outside
timing. Board capture entries also contain a `trace_sha256` and
`ordered_t1`: a changed trace or a same-length trace with shuffled layers
is rejected. These checks bind files to the receipt, not to independent
provenance; preserve the capture logs.

The online learned-profile sorting path also skips comparison sorting
when all heat values tie, preserving the same placement order: residency
tier first, then first occurrence in the prior profile, then layer/expert
order. Nonuniform heat still uses the original ordering.

At startup, dense STRP rosters validate duplicate IDs with a bounded
bitmap instead of sorting. A full Swift roster takes 1,280 bytes of
validation scratch; sparse or large rosters retain the prior sort checks.
The Python tools also check the baseline file length before reading its
80 KiB profile, so pointing them at the GGUF by mistake does not allocate
space for the model.

## Automated board capture

Use the same pinned native assets as the A/B runner (the shared preflight
also verifies the declared MTP/vocabulary files; capture does not launch
the drafter). Create a corpus JSON whose values are Swift token ID file
paths, relative to that JSON:

```json
{
  "ja": {"train": ["ja-1.ids", "ja-2.ids"], "holdout": ["ja-3.ids"]},
  "code": {"train": ["code-1.ids", "code-2.ids"], "holdout": ["code-3.ids"]},
  "long_reasoning": {"train": ["think-1.ids", "think-2.ids"], "holdout": ["think-3.ids"]}
}
```

With the [A/B asset flags](SWIFT_Q4LITE_AB.md#repeat-the-measured-layout-swift-heretic-comparison)
in `common`, run:

```bash
python3 tools/capture_swift_routes.py "${common[@]}" \
  --corpus /data/Swift-Heretic/route-corpus.json --expert-cache-slots 2560 \
  --max-new 256 --out results/swift-capture --dry-run
```

Remove `--dry-run` on the target GPU. Dry run checks inputs but creates
no directory and does not start inference. The collector uses a fixed
one-shot T1 decode with the host routing log enabled, pins assets, copies
normalized input IDs, checks explicit GPU/slot receipts, and requires
exactly one route row per layer per generated token. It rejects a partial
trace even if the recorded layers are internally balanced, and publishes
`routes.json` only after the entire corpus succeeds. The runner keeps
individual logs in the fresh output directory for diagnosis; it never
updates the baseline or counts these instrumented runs as timings. Use
the resulting manifest with the offline search above.

## Implementation changes, not search-condition counts

The first capture/placement pass made seven independent changes. The sweep's parameter combinations,
fixtures, documentation and CI registration are **not** counted as code
improvements.

1. Sort only nonzero-heat experts in predominantly cold learned profiles;
   merge untouched experts in their exact previous order.
2. Do not allocate a full prior-rank array if there is no prior profile.
3. Capture a pinned, validated corpus in one command and publish only a
   complete search-ready manifest, instead of stitching logs manually.
4. Reject duplicate or invalid prompts before scanning large GGUF assets.
5. Validate capture receipts without recalculating per-expert hit counters.
6. Reuse fold simulations and fingerprints when policies give identical
   placements.
7. Refit only the selected ranking policy for the final holdout.

CPU comparisons and fake-engine capture are validations of those paths
only. They do not establish RX 7800 XT throughput or model quality.

The next pass changed the actual host planning and capture/replay paths:

1. Emit resident expert kind, destination, and token in one traversal.
2. Avoid a division per routed row in single-token and power-of-two top-K plans.
3. Do not build unused host resident-blob pointers for device-planned hits.
4. Write contiguous native trace batches with the same IDs, weights and layout.
5. Report trace write/flush failures rather than a successful partial dump.
6. Bind each trace to its captured hash and check it on replay.
7. Verify the sequential 40-layer order and actual emitted record count for T1.
8. Share a bounded packed-ID normalizer across capture and replay.
9. Reuse canonical token formatting to verify the echo without re-parsing the prompt.
10. Reject a mismatched model before reading route records.
11. Reject duplicate or invalid prompt identity before opening that trace.
12. Aggregate each training trace once for fold counts and routing support.
13. Accumulate only newly added ranked slots at each legacy coverage budget.

Hardware-free checks compare the dispatch row plan and trace bytes, not
device output or throughput. No GPU default is promoted.
