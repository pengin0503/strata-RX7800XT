# KFD tree16 history and draft vocabulary

2026-12-25 · [Linux-ROCm10.2-headless] · RX 7800 XT gfx1101 · branch `rx7800xt-opt`

The KFD runner now limits history proposals to the common continuation of the longest matches and gives recently used prompt IDs space in the Q6_K draft head. [Source survey](../../research/RX7800XT_KFD_UPSTREAM_PORTS_2026_12_25.md) and [design](../../superpowers/specs/2026-12-25-kfd-history-vocabulary-design.md) cover the independent adaptations. No prompt names, language rules, model names or benchmark labels select these optimizations.

## Matched comparison after integration

Both builds use Muse Glimmer 1.5 30B KLDQ-v4 MCKP IQ3_S and its INT4 Q4_K DFlash-2 draft, greedy verification, Release and offline Wave32 HSACOs. [Reference hashes](remote.json) and [candidate hashes](merged.json) include both GGUFs. Compare `72cd6bfdf` with two shared corrections against `a3dc36e5e`. One correction lets Clang allocate the two identity masks for the cross-half permute. The original instruction failed to assemble with two different literal operands. The second applies the same [chat guard fix](#direct-answer-regression) to both arms. The final candidate includes the history and slice changes, attention partition fix and removal of the unused KFD event. The four HSACOs outside DFlash had matching .text sections.

Rates pool tokens over summed stage time. Milliseconds include prefill and decode, averaged per pass over each suite. They exclude model loading. Decode counts tokens after the first prediction. Rounds come from the runner or from tokens divided by its reported mean acceptance, rounded to the nearest integer.

| Suite | Passes | Decode tokens/pass | Rounds/pass | Prefill tok/s | Decode tok/s | Change | Stage ms/pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| PF64 fixed | 2 | 512 | 85 → 83 | 192.396 → 191.527 | 129.321 → 131.935 | +2.02% | 5180.6 → 5107.7 |
| PF64 chat | 2 | 359 | 83 → 76 | 342.230 → 340.905 | 90.932 → 98.623 | +8.46% | 5587.2 → 5285.7 |
| New six | 2 | 345 | 61 → 46 | 576.667 → 577.105 | 117.285 → 156.190 | +33.17% | 6621.3 → 5885.8 |
| Existing eight | 1 | 576 | 92 → 81 | 713.596 → 714.860 | 125.283 → 142.080 | +13.41% | 22086.5 → 21512.0 |

The fixed suite uses four raw prompts with 129 generated tokens each. The six PF64 chats use the existing template, EOS/EOT stops and 96-token budgets. The runs include two samples from each side ([second candidate](merged-repeat.json), [second reference](remote-repeat.json)). [New prompts](merged-held.json) and [their reversed order](merged-reverse.json) alternate which build runs first on each case. These six were introduced after the slice policy was fixed. [Eight additional requests](merged-practical.json) exercise existing workloads including a partial edit and an 8192-token waybill. All practical cases use automatic prefill width. These rates do not measure fresh 8K prefill throughput or the maximum supported context.

### What changed for users

| Task | Reference → candidate rounds | Answer check on both builds |
|---|---:|---|
| Japanese notice | 8 → 7 | Omits the recipient and errand and shortens the venue. |
| Japanese quotation | 8 → 5 | Copies records 8339–8341 including ideographic spaces. |
| Partial Python edit | 7 → 3 | Handles empty input but also changes spacing outside the edit. |
| First value per key | 8 → 5 | Logic and example look correct. Adds unwanted Markdown fences. |
| Scheduling | 15 → 15 | Correct unique order M, B, Z, Y. |
| Inventory | 15 → 11 | Correct equation and result of 96. |

These are manual checks of the saved answers. The existing multi-step arithmetic case still reaches its length limit on both sides. Text parity includes these failures and gives no evidence of higher answer accuracy.

### Data movement

The sorted mapping keeps the first 32,768 rows. The last 16,384 prioritize recent prompt tiles then fill unused space in ID order. A null map uses contiguous rows, including full vocabulary with `--df2-shortlist 0`. Rows stay resident. The host uploads at most 12 KiB of indices once per request at the default width. The GPU restores original IDs before selector scoring. Logit scratch drops from 15 × 202,048 to 15 × 49,152 floats, saving 8.749 MiB gross or 8.737 MiB after a populated map. The previous GPU path also projected 49,152 rows per draft. The main savings come from fewer verification passes. No physical DRAM byte counter was used.

## Fidelity and limits

### Common arithmetic and independent baselines

The [first integrated comparison](prefix-kl.json) stopped at the quote after a maximum KL of 0.0265502 despite matching generated IDs. That comparison used [the earlier kernel](prefix.json) and the [same new requests](prefix-held.json). Repeating the same binary produced identical logits. The original combined build and the integrated one also matched on the quote, while the two references diverged when their copy decisions changed. The earlier split divided the committed prefix, merged four states and then appended the live tree nodes. That moved a fixed key between reductions as the draft boundary changed.

The new tree16 split partitions the entire visible interval. The last wave adds any tree suffix before the four-way reduction. At 512 visible keys even the smallest partition fits all 16 tree positions. This applies to both packed and two-head paths. [Range and overlap tests](../../../engine/src/kfd_native/tests/test_kfd_wave_abcd_ports.cpp), the [Lean bound](../../../proofs/lean/StrataKfdWavePortsProofs.lean) and the [independent history search](history_oracle.cpp) cover the CPU invariants. The search matched 22,368 windows including 10,145 tied longest matches.

[Logit evidence](order-kl.json) uses `--no-head-screen` to collect 202,048 logits for the initial prediction and every accepted position. Each row must be finite, have the expected argmax and match the other build's token stream. The 11 prompts also matched the screened output hashes. The root-only control disables draft proposals and commits one target token per round using the same tree16 math with unused rows padded. Its throughput is irrelevant. Ordinary scalar decode is checked separately on a short chat. KL is evaluated as KL(reference || candidate) in natural logs. These are execution differences at fixed quantization. No full precision quality estimate was made.

| Comparator | Equal logit rows | Same greedy ID | Maximum KL | Decision |
|---|---:|---:|---:|---|
| One root per step with the same arithmetic | 753/753 | 753/753 | 0 | Pass |
| Original `d354bb1b4` | 551/753 | 753/753 | 0.002212113 | Pass against 0.006 |
| Concurrent `72cd6bfdf` with shared corrections | 551/753 | 753/753 | 0.018429901 | Above 0.006, reported separately |

Both nonzero maxima occurred on the 73-token quotation. The owner selected the first two comparisons for adoption. The [regression guard](guard.json) uses the original reference. All 14 unified prompt hashes matched, including wrap and short Needle 3/3, as did both runs of the six new cases and all eight existing pairs. No evidence of million-token retrieval follows from this test.

The [tile diagnostic](tiles.json) compares against full Q6_K projections on the Japanese and quotation requests. All 1,505,280 sliced logits across widths 49,152 and 1,024 and all 960 top-16 entries matched, including IDs and scores. At the default width there were 21 winning entries outside the contiguous cut. This diagnostic maps the first logits and flushes GL2 for the host read. The production runner avoids this readback.

Peak sampled board memory across these runs was 15,008.582 MiB. The [session entry](session.jsonl) rounds up to the next MiB.

### Stability

A repeat at 19:23 JST aborted during token embedding allocation/SDMA transfer. The kernel logged one gfxhub page fault for a runner during that interval. Both suites were rerun. A separate, reproducible `Free signal BO is not allowed` message occurred even in `bench_kfd_4chain_gfx1101 --probe-only`, where strace showed EPERM on the final free. The driver registered a signal event but polls coherent sequence words. Removing the registration eliminated that EPERM. The [lifecycle check](lifecycle.md) passed 128 SDMA-only processes and 16 PM4 plus SDMA processes. The single page fault's cause is unproven.

The board used the existing manual performance profile and reported a −60 mV voltage offset. No clock or voltage setting was changed. All display connectors on the RX 7800 XT were disconnected. The cap was 15,872 MiB. The OS swap file remained enabled with zero usage and zero changes to pswpin/pswpout. `STRATA_DRIVE_TEMP` was unset. No unintended spill was observed. Telemetry sampled the timing runs at 50 ms intervals. Peaks can fall between samples. Logit probes were excluded from timing and VRAM sampling. There was no independent block I/O trace.

### Verification outside the timing loop

Both C++23 tests passed in Release and with AddressSanitizer and UndefinedBehaviorSanitizer. Lean checked the wave bounds. The quick repository CI passed 17 checks with two full suites skipped. Full CI is red. Isolated `git archive` extracts of `72cd6bfdf` and `a3dc36e5e` each reported 46 failures and 14 errors in 1,661 Python tests. The sets of failing test names were identical. Both extracts lack Git metadata and also failed the directory status check. All 204 Node tests passed on both when run outside the sandbox. Earlier sandbox runs failed both Python and Node.

## Direct answer regression

Upstream changed during this experiment. [Before fixing the guard](pre-guard-smoke.json), the 24-token direct chat returned different IDs in four of seven comparisons. Its budget fired the guard on token one, then the first speculative round delayed insertion by different amounts. [Longer diagnostic](guard-diagnostic.json) recorded six spurious channel tokens at offset 64 on c2 and 108 on math. See [original reference](pre-guard-remote.json), [original combined build](pre-guard-merged.json) and [practical runs](pre-guard-merged-practical.json). Do not mix those timings into the matched results.

`render_direct_answer_prompt` already ends with `assistant to=user`. The guard now waits for an actual self channel. It leaves room for a complete bridge and an answer. Scalar and speculative decoding consume the pending ID before replacing it, keeping KV one token behind generation even on a channel transition. Native tests cover forced input order, failed commits, late headers, hard cap and repetition. The [short smoke test](smoke.json) compares all emitted IDs and stop tokens in nine configurations against non-speculative decoding.

## Isolated experiments before the upstream update

| Build on d354bb1b4 | PF64 fixed tok/s | PF64 chat tok/s | Decision |
|---|---:|---:|---|
| [Base](base.json) | 130.542 | 91.576 | Original execution and contiguous head. |
| [History](hist.json) | 132.026 | 91.544 | 70fd346af. Fixed r3 improved from 14 to 12 rounds, r1 cost an extra round. |
| [Slice including synthetic BOS](slice.json) | 128.656 | 99.690 | Rejected. CSV rose to 15 rounds. |
| [Combined](nobos.json) | 132.652 | 99.044 | 562239535. Ignore only the prepended BOS. |
| [40,960 rows](slice40.json) | 132.606 | 99.168 | Same rounds, no reliable reason to reduce coverage. |
| [Vocabulary alone](vocab.json) | 129.165 | 100.197 | Better on c2 by one round, worse on r3 by two. |

[History pairs](pilot.json) cut the 8K waybill from six rounds to five, with no edit regression. [First slice trial](slice-pairs.json) included BOS. [Ablation](combined-vocab.json) shows that vocabulary selection accounts for most of the six new cases' gains. History saved an extra neural draft on quote and stock and two target passes on r3. [Reversed fixed/chat runs](repeat-final.json) against [their reference](repeat-base.json), [fresh pairs](held.json), [reversed pairs](reverse.json), [practical pairs](practical.json) and [aligned logits](livekl.json) are archived separately from the post-integration gate.

## Replay

From the repository root, run `python3 docs/bench-results/kfd-history-vocabulary-20261225/report.py` to check the saved reports. For actual hardware replay, run `bash docs/bench-results/kfd-history-vocabulary-20261225/replay.sh` with the named GGUFs installed at the runner's default paths. It extracts snapshots into a fresh temporary directory and prints the path. Run just one GPU experiment at a time. The [comparison](compare.py), [instrumentation](probe.sh) and [tile check](verify_tiles.py) keep diagnostics separate from production runners.

For the earlier ablations, build the table revisions using the same CMake commands in [replay.sh](replay.sh) without applying the shared fixes. Apply [include-bos.patch](include-bos.patch) in an extracted 562239535 snapshot to replay the rejected slice. Use `--shortlist 40960` in the unified harness for the narrower trial. For vocabulary alone, reverse the 70fd346af diff on just `engine/src/kfd_native/{kfd_df2_wave_bc.hpp,strata_glimmer_kfd.cpp}` in a 562239535 snapshot and build the runner with the combined HSACOs. Use [pairs.py](../kfd-affine-history-20261225/pairs.py) for the two pilots.
