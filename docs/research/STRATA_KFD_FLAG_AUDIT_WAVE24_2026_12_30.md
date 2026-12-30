# STRATA_KFD_* flag audit — wave24 reconciliation + measurement plan (2026-12-30)

Scope: every `STRATA_KFD_*` symbol at current fork tip
`a9eaf27dc7037b345af45f1c86721c619ce90de8` on `pengin0503/strata-RX7800XT`
(`rx7800xt-opt`). Read-only audit: **no code deleted**. GPU NOT RUN; every
item below is a target-hardware A/B procedure, not a measurement or a
performance claim. Canonical per-flag detail and evidence remain in
[STRATA_KFD_FLAG_AUDIT_2026_12_30.md](STRATA_KFD_FLAG_AUDIT_2026_12_30.md);
the prior wave reconciliation is
[STRATA_KFD_FLAG_AUDIT_WAVE23_2026_12_30.md](STRATA_KFD_FLAG_AUDIT_WAVE23_2026_12_30.md).

## Tip delta since wave23 reconciliation

GitHub API compare `359a31e...a9eaf27` shows 7 commits after the wave23 audit:
`8cad308` (X15), `d1fdf22` (checkpoint), `0ea7864` (D5),
`fb8d146` (checkpoint), `14bf2b3` (D6), `488eb6b` (checkpoint), and
`a9eaf27` (X28 bounded logprobs selection). Their changed paths are limited to
`app/host/*`, `PROGRESS.md`, `engine/src/program/generate.cpp`,
`engine/src/program/generate_logprobs.hpp`, and
`engine/tests/core/logprobs_topk_test.cpp`; none adds, removes, renames, or
reclassifies a `STRATA_KFD_*` symbol. X28 introduces no
`STRATA_KFD_*` flag (it adds bounded top-20 logprob selection with legacy
fallback).

A full-tree code scan at the tip finds **51 distinct `STRATA_KFD_*` symbols**,
matching the canonical audit exactly:

| Class | Count | Default stance | Notes |
|---|---:|---|---|
| Design-origin runtime flags | **14** | Mostly default-OFF opt-in; `NO_LM_SPLIT` / `ROTG4_LEGACY` are opt-outs, `PREFILL_CANCEL` is a default-ON correctness fix | Traceable to design docs (`RX7800XT_GLIMMER_PORTS_36_47.md`, Design 1/2, v0.2.45-46 designs). Priority to keep and measure. |
| Upstream-inherited `QUIET*` | **6** | ON (class-gated) or OFF (`QUIET_LEND`) | From upstream v0.2.45 `engine/include/strata/core/kfd_quiet.hpp`; class gate is Linux integrated gfx11 (`gfx1103`/`gfx1150`/`gfx1151`), so **no-op on gfx1101**. |
| Ad-hoc fork-worker opt-ins | **21** | Unmeasured opt-ins | Added by waves 4–18 without a prior design document. Useful ones may stay; no default flip without A/B evidence. |
| Non-runtime symbols | **10** | Excluded | `BUILD_DIR`, `HSACO_BUILD_DIR` (test/runner env), `DEVICE`/`GLOBAL`/`HOST_DEVICE`/`SHARED` (macro aliases), `ENABLE_CUDA_SM86` (CMake option), `HAS_CUDA_SM86` (compile define), `X86_TARGET_ATTRS` (target macro), `UNKNOWN` (invalid-key test token). |

No wave24 commit adds/removes a `STRATA_KFD_*` flag, so the 41 runtime
symbols = 14 design-origin + 6 `QUIET*` + 21 ad-hoc split is unchanged.

## Reconciliation of the prior wave23 reconciliation

The canonical 41-symbol list matches the tree; the wave23 grouped tables had
four presentation errors that this reconciliation corrects:

- **`STRATA_KFD_PF128` does not exist in the tree.** It has zero code
  occurrences at the tip and was a wave23 table artifact; it is not counted in
  the 14 design-origin flags.
- **`STRATA_KFD_SSE_ASYNC` is design-origin** (port 45, async SSE writer in
  `kfd_http_server.hpp`), not an ad-hoc fork-worker flag.
- **`STRATA_KFD_SKIP_STEP_GL2_FLUSH` is ad-hoc** (wave9, default GL2 flush ON,
  `=1` skips it in `pm4_ib_engine.hpp` / `strata_glimmer_kfd.cpp`) and must be
  in the ad-hoc measurement table; the wave23 table omitted it from that
  table even though the live-GUI section listed it.
- **`STRATA_KFD_PREFILL_CANCEL` is design-origin** (port 34 default-ON
  cancellation correctness fix), not an ad-hoc exception.

The actual tile flags in the tree are `STRATA_KFD_PF384` and
`STRATA_KFD_PF128_HOT` (both design-origin, port 47 / Citri wiring), not
`STRATA_KFD_PF128`.

## Design-origin flags (14) — keep, measure first

| Flag | Default / trigger | Current-tip A/B purpose |
|---|---|---|
| `STRATA_KFD_ROTG4_FP16_BUDGET` | OFF; `=1` | 1-GPU 38,401-token `--kv-2bit`: unset vs `=1`; `[PORT36]` budget/slab, peak VRAM, TTFT/prefill/decode, exact IDs, KLD/Needle. |
| `STRATA_KFD_HETERO_CODEC_KV_ESTIMATE` | OFF; `=1` | 2-GPU mixed plan: unset vs `=1`; `[PORT46]` k/screen, startup VRAM headroom, ctx 458,751/752/753 boundary, exact IDs, KLD/Needle. |
| `STRATA_KFD_COMPRESSED_ROLLBACK` | OFF; `=1` | Host-side guard/planner only, unarmed (device snapshot/restore not implemented): verify byte-identical outputs/logs today; no perf A/B until armed. |
| `STRATA_KFD_PF384` | OFF; `=1` | 38,401-input single-shot (FP16 and RotG4 separately): unset vs `=1`; prefill ms, tile trace/tails, exact IDs, KLD/Needle. |
| `STRATA_KFD_PF128_HOT` | OFF; `=1` | Compressed 38,401-token prompt: unset vs `=1`; prefill tok/s, hot-row 128-row tile trace, exact IDs, KLD/Needle, no extra resident screen. |
| `STRATA_KFD_PREFILL_CANCEL` | ON; `=0` disables | Interrupted-input/cancel smoke only (no perf claim): verify prefill stops promptly, no stale partial-KV reuse, next-request TTFT, exact IDs/KLD/Needle. |
| `STRATA_KFD_SSE_ASYNC` | OFF; `=1` | Serve normal/slow/stalled readers: unset vs `=1`; send-time distribution, byte-identical frames, backpressure, next-request wait, abort/RST, KLD/Needle. |
| `STRATA_KFD_SYSTEM_PREFIX` | OFF; `=1` | Serve repeated system prompt A→B→A: unset vs `=1`; reused tokens/reprefill, TTFT, output/logit match, GTT, KLD/Needle. |
| `STRATA_KFD_SWA_CHECKPOINT` | OFF; `=1` | FP16 rollback across SWA boundary: unset vs `=1`; reused tokens, TTFT, output/logit match, GTT peak, KLD/Needle. |
| `STRATA_KFD_CHAT_CACHE_MIB` | 0 (OFF); integer 0..1024 | Long serve A→B→A chats: unset/0 vs 576 vs 1024; GTT/VRAM/RAM peak, park/restore ms, A-return TTFT, exact outputs, KLD/Needle. |
| `STRATA_KFD_CHAT_CACHE_SLOTS` | 1; integer 1..16 | 1 vs 2–3 parked conversations: GTT bytes, eviction/hit behavior, park/restore latency, exact outputs, KLD/Needle; keep budgets additive with `SWA_CHECKPOINT`. |
| `STRATA_KFD_ROTG4_LEGACY` | OFF (Split-K ON); `=1` opts out | 1-GPU IQ3_S / 2-GPU Q4_K_M: unset vs `=1`; Verify16 ms/r, decode tok/s, scratch VRAM, exact IDs, KLD/Needle. |
| `STRATA_KFD_NO_LM_SPLIT` | OFF (split ON); `=1` disables | 2-GPU Q4_K_M: unset vs `=1`; `lm_head_q6k+red` ms, Verify16 ms/r, AMD VRAM, exact IDs, KLD/Needle. |
| `STRATA_KFD_LM_V_AMD` | 131328; aligned numeric override | 2-GPU Q4_K_M sweep default 131328 vs nearby 128/32-aligned values: `lm_head` ms, Verify16 ms/r, AMD VRAM, exact IDs, KLD/Needle. |

## Upstream-inherited `QUIET*` flags (6) — class-gated no-op on gfx1101

`STRATA_KFD_QUIET`, `STRATA_KFD_QUIET_LOAD`, `STRATA_KFD_QUIET_EXIT`,
`STRATA_KFD_QUIET_XFER`, `STRATA_KFD_QUIET_NOREG` (ON when the integrated-gfx11
class gate matches; `=0` disables), and `STRATA_KFD_QUIET_LEND` (OFF; `=1`
enables under the same class). The class gate is Linux integrated
`gfx1103`/`gfx1150`/`gfx1151`, so on RX 7800 XT (`gfx1101`) only verify the
no-op trace; A/B reset/stability and prompt-buffer behavior on the matching
integrated class, not gfx1101.

## Ad-hoc fork-worker flags (21) — corrected grouped measurement plan

| Cluster | Flags | A/B procedure (startup/serve, one flag at a time unless noted) |
|---|---|---|
| Upload/load (11) | `STRATA_KFD_GGUF_PREFETCH`, `STRATA_KFD_DROP_GGUF_CACHE`, `STRATA_KFD_STAGING_GAP_FILL`, `STRATA_KFD_STREAM_REPACK`, `STRATA_KFD_REPACK_STREAM_MIB`, `STRATA_KFD_DIRECT_VRAM_LOAD`, `STRATA_KFD_STAGING_STREAM_COPY`, `STRATA_KFD_STREAM_COPY_AVX512`, `STRATA_KFD_STAGING_COPY_THREADS`, `STRATA_KFD_SDMA_SLOT_MIB`, `STRATA_KFD_SKIP_ZERO_ALLOC` | Cold vs warm page cache startup; load+repack ms, `[SDMA UPLOAD]` packets/stalls, `[KFD DIRECT VRAM]` / `[KFD STREAM REPACK]` bytes, host RSS/GTT/VRAM peak, exact IDs, KLD/Needle. Respect dependencies: `STRATA_KFD_DIRECT_VRAM_LOAD` only with `STRATA_KFD_STREAM_REPACK=1`; `STRATA_KFD_STREAM_COPY_AVX512` only with `STRATA_KFD_STAGING_STREAM_COPY=1`; sweep `STRATA_KFD_REPACK_STREAM_MIB` (8..128), `STRATA_KFD_SDMA_SLOT_MIB` (4..128), `STRATA_KFD_STAGING_COPY_THREADS` (1..8) over their valid ranges; `STRATA_KFD_SKIP_ZERO_ALLOC` watch uninitialized IB/kernarg artifacts. |
| Metadata/tokenizer (6) | `STRATA_KFD_GGUF_MMAP_PARSE`, `STRATA_KFD_GGUF_FAST_SKIP`, `STRATA_KFD_OVERLAP_TOKENIZER`, `STRATA_KFD_TOKENIZER_FLAT_HASH`, `STRATA_KFD_TOKENIZER_FAST_ENCODE`, `STRATA_KFD_FAST_UTF8` | Parse/encode/request-validation CPU ms, tokenizer parity and exact token IDs, KLD/Needle. `STRATA_KFD_OVERLAP_TOKENIZER` is disabled when `STRATA_KFD_GGUF_MMAP_PARSE=1`; do not combine them in the same A/B. `STRATA_KFD_FAST_UTF8` also check invalid/truncated UTF-8 parity. |
| Serving/wire (2) | `STRATA_KFD_FAST_SSE`, `STRATA_KFD_HTTP_TUNE` | Real serve chat/text streams: host CPU, first-byte/token latency, recv syscalls/throughput, exact wire bytes/stop strings, exact IDs, KLD/Needle. `STRATA_KFD_HTTP_TUNE` needs a real socket; `STRATA_KFD_FAST_SSE` (escaping/no-stop emit) is distinct from design-origin `STRATA_KFD_SSE_ASYNC` (writer scheduling). |
| GPU step flush (1) | `STRATA_KFD_SKIP_STEP_GL2_FLUSH` | Fixed decode/verify prompts: unset vs `=1`; ms/r, tok/s, exact IDs, KLD/Needle, and verify no stale-cache corruption after SDMA drains (default flush is ON). |
| GPU VA (1) | `STRATA_KFD_VA_REUSE` | Repeated load/unload/serve restart: startup ms, VRAM fragmentation/failures, exact IDs, KLD/Needle. |

Total ad-hoc: 11 + 6 + 2 + 1 + 1 = **21**.

## GUI reachability (live vs nested) at current tip

- Live root `app/host/server/rx7800xt/optin-control.mjs` exposes **6** KFD
  toggles: `GGUF_PREFETCH`, `SKIP_STEP_GL2_FLUSH`, `VA_REUSE`,
  `DROP_GGUF_CACHE`, `STAGING_GAP_FILL`, `ROTG4_FP16_BUDGET`.
- `glimmer-launcher.mjs` reads/validates `STRATA_KFD_CHAT_CACHE_MIB` from the
  environment only (no GUI toggle).
- The tracked nested duplicate `repo/app/host/server/rx7800xt/optin-control.mjs`
  lists **27** KFD keys (the root 6 plus 21 nested-only keys: 7 design-origin,
  13 ad-hoc, and `STRATA_KFD_QUIET_LEND`). It is **not imported** by live root
  `app/`; nested-only keys are environment-only, not live-GUI reachable. No
  pruning or deletion is performed by this audit.

## Measurement protocol and gates (all flags)

1. Fix model / quantization / HSACO / prompt IDs / draft / seed / clock / GPU
   placement and record first-run vs warm-run separately; change **one** flag
   at a time and alternate A/B pairs.
2. Separate short chat, 8K prefill, 64K FP16 and 128K INT8; never average
   cache hits with fresh prefill. Record TTFT, prefill tok/s (fresh only),
   decode tok/s, ms/r, accepted drafts, concurrent resident experts, both
   GPUs' VRAM, host pinned RAM and file/SSD reads.
3. Quality and stability gates: exact token IDs / logits for semantically
   identical paths; otherwise `KLD <= 0.006` + Needle `3/3`; `SWAP=(0,0)` and
   unintended SSD spill `0 B`; no GPU fault/timeout.
4. Keep every unmeasured candidate default-OFF until a repeatable gain beyond
   run-to-run noise is measured. No speedup figure is inferred from this audit.
