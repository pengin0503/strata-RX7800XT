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
