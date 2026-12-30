# STRATA_KFD_* flag audit — wave23 reconciliation + measurement plan (2026-12-30)

Scope: every `STRATA_KFD_*` symbol in the fork at base `104102a` plus wave23
commits `2daf0b4`, `851cbc8`, `b413138` on `pengin0503/strata-RX7800XT`
(`rx7800xt-opt`). Read-only audit: **no code deleted**. GPU NOT RUN; every
item below is a target-hardware A/B procedure, not a measurement or a
performance claim. Canonical per-flag detail and evidence remain in
[STRATA_KFD_FLAG_AUDIT_2026_12_30.md](STRATA_KFD_FLAG_AUDIT_2026_12_30.md).

## Verified inventory

A full-tree symbol scan finds **51 distinct `STRATA_KFD_*` symbols**:

| Class | Count | Default stance | Notes |
|---|---:|---|---|
| Design-origin runtime flags | **14** | Mostly default-OFF opt-in; `NO_LM_SPLIT` / `ROTG4_LEGACY` / `PREFILL_CANCEL` are opt-outs / correctness | Traceable to design docs (`RX7800XT_GLIMMER_PORTS_36_47.md`, Design 1/2, v0.2.45-46 designs). Priority to keep and measure. |
| Upstream-inherited `QUIET*` | **6** | ON (class-gated) or OFF (`QUIET_LEND`) | From upstream v0.2.45 `engine/include/strata/core/kfd_quiet.hpp`; class gate is Linux integrated gfx11 (gfx1103/1150/1151), so **no-op on gfx1101**. |
| Ad-hoc fork-worker opt-ins | **21** | Unmeasured opt-ins (except default-on `PREFILL_CANCEL` correctness fix) | Added by waves 4–18 without a prior design document. Useful ones may stay; no default flip without A/B evidence. |
| Non-runtime symbols | **10** | Excluded | Build/test env, CMake option/define, macro aliases (`_DEVICE`, `_GLOBAL`, `_HOST_DEVICE`, `_SHARED`, `_X86_TARGET_ATTRS`), and an invalid-key test token `_UNKNOWN`. |

Wave23 implementation items add **no `STRATA_KFD_*` flags**: they introduce
serve-side opt-ins `STRATA_YIELDS_MAX` (default 2),
`STRATA_SERVE_WAIT_UNREAD_TOKENS` (default OFF) and
`STRATA_REPLICAS_SPEED_ROUTE` (default OFF). The canonical audit's 41/6/21/10
split therefore still matches the tree exactly.

## Design-origin flags (14) — keep, measure first

| Flag | Origin / purpose | Target-hardware A/B (one variable at a time) |
|---|---|---|
| `STRATA_KFD_ROTG4_FP16_BUDGET` | Port 36, single-shot FP16 Global-KV budget (default OFF) | 1-GPU 38,401-token `--kv-2bit`: unset vs `=1`; `[PORT36]` budget/slab, peak VRAM, TTFT/prefill/decode, exact IDs, KLD/Needle. |
| `STRATA_KFD_HETERO_CODEC_KV_ESTIMATE` | Port 46, 2-GPU split planner uses codec slab (default OFF) | 2-GPU mixed plan: unset vs `=1`; `[PORT46]` k/screen, startup headroom, ctx 458,751–753 boundaries, exact IDs, KLD/Needle. |
| `STRATA_KFD_COMPRESSED_ROLLBACK` | Port 44, host-side guard/planner only (unarmed, behavior-identical) | Confirm no behavioral delta; device snapshot/restore is not implemented, so no perf A/B until armed. |
| `STRATA_KFD_PF128`, `STRATA_KFD_PF384`, `STRATA_KFD_PF128_HOT` | Port 29 / 38.4K tile paths (default OFF) | 38,401-input single-shot, FP16 vs RotG4 separately: prefill ms, `[PF]` path, exact IDs, KLD/Needle. |
| `STRATA_KFD_SWA_CHECKPOINT`, `STRATA_KFD_SYSTEM_PREFIX`, `STRATA_KFD_CHAT_CACHE_MIB`, `STRATA_KFD_CHAT_CACHE_SLOTS` | Design B / C / port 47 cache and checkpoint budgets | Long multi-turn + shared system prefix + chat eviction: park/GTT bytes, TTFT, reuse count, exact IDs, KLD/Needle; keep budgets additive. |
| `STRATA_KFD_PREFILL_CANCEL` | Default-on cancellation correctness fix | Interrupted-input smoke only (no perf claim); verify no stale KV write after cancel. |
| `STRATA_KFD_ROTG4_LEGACY` | Opt-out of Design 1 RotG4 Split-K (split ON by default) | 2-GPU Q4_K_M: unset vs `=1`; `lm_head_q6k+red`, Verify16 ms/r, exact IDs, KLD/Needle. |
| `STRATA_KFD_NO_LM_SPLIT`, `STRATA_KFD_LM_V_AMD` | Design 2 Pillar 2C 65/35 vocab split opt-out / row override (aligned to 128/32) | 2-GPU Q4_K_M: unset vs `=1` and aligned row sweep; Verify16 ms/r, AMD VRAM, exact IDs, KLD/Needle. |

## Ad-hoc fork-worker flags (21) — grouped measurement plan

| Cluster | Flags | A/B procedure (startup / serve, one flag at a time unless noted) |
|---|---|---|
| Upload/load (11) | `GGUF_PREFETCH`, `DROP_GGUF_CACHE`, `STAGING_GAP_FILL`, `STREAM_REPACK`, `REPACK_STREAM_MIB`, `DIRECT_VRAM_LOAD`, `STAGING_STREAM_COPY`, `STREAM_COPY_AVX512`, `STAGING_COPY_THREADS`, `SDMA_SLOT_MIB`, `SKIP_ZERO_ALLOC` | Cold vs warm page cache startup; load+repack ms, `[SDMA UPLOAD]` packets/stalls, host RSS/GTT/VRAM peak, exact IDs, KLD/Needle. Respect dependencies: `DIRECT_VRAM_LOAD` only with `STREAM_REPACK=1`; `STREAM_COPY_AVX512` only with `STAGING_STREAM_COPY=1`; `REPACK_STREAM_MIB`/`SDMA_SLOT_MIB`/`STAGING_COPY_THREADS` swept over their valid ranges. |
| Metadata/tokenizer (6) | `GGUF_MMAP_PARSE`, `GGUF_FAST_SKIP`, `OVERLAP_TOKENIZER`, `TOKENIZER_FLAT_HASH`, `TOKENIZER_FAST_ENCODE`, `FAST_UTF8` | Parse/encode/validation CPU ms, tokenizer parity and exact token IDs, KLD/Needle; `OVERLAP_TOKENIZER` is disabled when `GGUF_MMAP_PARSE` is set, so do not combine them in the same A/B. |
| Serving (3) | `SSE_ASYNC`, `FAST_SSE`, `HTTP_TUNE` | Real serve chat streams: first-byte/token latency, host CPU, exact wire bytes/stop strings, exact IDs, KLD/Needle; `HTTP_TUNE` needs a real socket, `FAST_SSE` is distinct from `SSE_ASYNC`. (`PREFILL_CANCEL` is design-origin, listed above.) |
| GPU VA (1) | `VA_REUSE` | Repeated load/unload/restart: startup ms, VRAM fragmentation/failures, exact IDs, KLD/Needle. |

`STRATA_KFD_QUIET*` (6) are upstream-inherited, class-gated to integrated gfx11,
and cannot be meaningfully A/B'd on the RX 7800 XT (`gfx1101`); only verify the
no-op trace there.

## GUI reachability (live vs nested)

- Live root opt-in panel `app/host/server/rx7800xt/optin-control.mjs` exposes
  **6** KFD toggles: `GGUF_PREFETCH`, `SKIP_STEP_GL2_FLUSH`, `VA_REUSE`,
  `DROP_GGUF_CACHE`, `STAGING_GAP_FILL`, `ROTG4_FP16_BUDGET`.
- `glimmer-launcher.mjs` additionally reads `STRATA_KFD_CHAT_CACHE_MIB` (env
  only; error localized in `local-launch.ts`).
- `PREFILL_CANCEL` (`engine/src/glimmer/glimmer_serve_sse_utils.hpp`) is
  reachable from the Glimmer server path, not the GUI panel.
- The tracked duplicate nested tree `repo/app/host/server/rx7800xt/optin-control.mjs`
  lists 27 KFD keys (root 6 + 21 nested-only) but is **not imported** by the
  live root `app/`; nested-only keys are environment-only, not live-GUI toggles.
  No pruning or deletion is performed by this audit.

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
