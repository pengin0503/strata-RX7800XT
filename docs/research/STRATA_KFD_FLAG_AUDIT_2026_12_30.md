# STRATA_KFD_* flag audit (2026-12-30, wave20-ds-audit)

Scope: every `STRATA_KFD_*` symbol in the fork at `rx7800xt-opt` base `902eef8`
(read-only audit; **no code was deleted**). Hardware was not run; all
measurement plans below are target-hardware A/B procedures, not measurements.
Gates for every A/B: same model / quantization / HSACO / prompt IDs / draft /
seed / clock / GPU placement, one variable at a time; exact token IDs or
`KLD <= 0.006` + Needle `3/3` as applicable; `SWAP=(0,0)` and unintended
SSD spill `0 B`; no GPU fault/timeout. Keep default-OFF until a repeatable
gain beyond noise is measured.

## Split

41 runtime environment flags/settings (`41` = `14` design-origin + `6`
upstream-inherited baseline + `21` ad-hoc fork-worker opt-ins). Ten further
`STRATA_KFD_*` symbols are build/test/macro names, not runtime opt-ins
(Appendix A).

- **Design-origin (14):** traceable to a design document (ports `01-47`,
  v0.2.45 / v0.2.46 port design, extended/runtime design, or the 2026-12-28
  engine/KV designs). These are the priority to keep and measure.
- **Upstream-inherited (6):** `STRATA_KFD_QUIET*` family already present in
  upstream Strata v0.2.45 (`engine/include/strata/core/kfd_quiet.hpp`); its
  class gate is Linux integrated gfx11 (gfx1103/gfx1150/gfx1151), so it is a
  no-op on the RX 7800 XT (gfx1101) target. Not fork ad-hoc; cannot be
  measured on gfx1101.
- **Ad-hoc fork-worker (21):** added by waves 4-18 as unmeasured opt-in
  micro-optimizations with no prior design document. Useful ones may stay
  (brief: no deletions); each needs a concrete target A/B before any default
  flip or keep/remove decision.

## GUI reachability (live root `app/`)

Live GUI opt-in panel is `app/host/server/rx7800xt/optin-control.mjs`; it
exposes **6** KFD flags: `GGUF_PREFETCH`, `SKIP_STEP_GL2_FLUSH`, `VA_REUSE`,
`DROP_GGUF_CACHE`, `STAGING_GAP_FILL`, `ROTG4_FP16_BUDGET`.
`glimmer-launcher.mjs` additionally reads/validates `STRATA_KFD_CHAT_CACHE_MIB`
from the environment (no GUI toggle; error message is localized in
`local-launch.ts`). All other flags are environment-only unless noted.

Note: the branch also tracks a duplicate nested tree at
`repo/app/host/server/rx7800xt/optin-control.mjs`, whose opt-in spec lists 27
KFD flags (the root 6 + 21 nested-only). It is a path-mistake artifact from
earlier GUI waves and is not imported by the live root `app/`; nested-only
entries are **not** live-GUI reachable. No deletion is performed by this audit.

## Design-origin flags (14)

| Flag | Default / trigger | Purpose and code path | Design source | GUI reach | Target-hardware A/B plan |
|---|---|---|---|---|---|
| `STRATA_KFD_ROTG4_FP16_BUDGET` | OFF; `=1` | Port 36 single-shot FP16 Global-KV budget from selected RotG4 codec slab (`kfd_single_shot_fp16_budget.hpp`; `strata_glimmer_kfd.cpp:1244`). | `RX7800XT_GLIMMER_PORTS_36_47.md#p36`; `NEXT_ACTION.md` | Root opt-in + nested | 1-GPU 38,401-token single-shot `--kv-2bit`, same ctx, PF64, no head screen; unset vs `=1`: `[PORT36]` budget/slab log, peak VRAM, TTFT/prefill/decode, exact IDs, KLD/Needle. |
| `STRATA_KFD_HETERO_CODEC_KV_ESTIMATE` | OFF; `=1` | Port 46 pass actual codec slab / aligned FP16 bytes to 2-GPU FFN split planner (`kfd_hetero_codec_kv_estimate.hpp`; `strata_glimmer_kfd.cpp:1473`). | `RX7800XT_GLIMMER_PORTS_36_47.md#p46` | Nested-only (not live) | 2-GPU mixed plan with synthetic/real model: unset vs `=1`: `[PORT46]` k/screen/log, startup VRAM headroom, ctx 458,751/752/753 and >458,752 boundary, exact IDs, KLD/Needle. |
| `STRATA_KFD_COMPRESSED_ROLLBACK` | OFF; `=1` | Port 44 host-side guard/planner only; device snapshot/restore kernel not implemented, so unarmed and behavior-identical to OFF (`kfd_compressed_rollback.hpp`; `strata_glimmer_kfd.cpp:5088`). | `RX7800XT_GLIMMER_PORTS_36_47.md#p44` | Nested-only (not live) | Host guard only: verify unset vs `=1` byte-identical outputs/logs today. After device kernel lands: edit 1..64 tokens at a compression boundary, measure reused rows/TTFT, logits/KLD, Needle. |
| `STRATA_KFD_PF128_HOT` | OFF; `=1` | Port 47 allows 128-row W12 prefill tiles in first 2,112 hot rows before first eviction (`strata_glimmer_kfd.cpp:639,2030,4464`). | `RX7800XT_GLIMMER_PORTS_36_47.md#p47` (wave3) | Nested-only (not live) | Compressed serve 38,401-token prompt: unset vs `=1`: prefill tok/s, tile trace at 2,111/2,112/2,113, exact IDs, KLD/Needle, no extra resident screen. |
| `STRATA_KFD_PREFILL_CANCEL` | ON; `=0` disables | Port 34 prefill cancellation on dead SSE keepalive with partial-KV invalidation (`strata_glimmer_kfd.cpp:642,4689`). Default-on bug/UX fix. | 2026-12-28-glimmer-kv-and-serving-ports-design `#cancel` (wave3) | Env-only (default ON) | Abort client during prefill, unset vs `=0`: verify prefill stops promptly, next-request TTFT, no stale partial KV reuse, normal requests exact IDs/KLD/Needle. |
| `STRATA_KFD_SSE_ASYNC` | OFF; `=1` | Port 45 bounded single-writer async SSE queue preserving byte order/backpressure (`kfd_http_server.hpp:144+`). | `RX7800XT_GLIMMER_PORTS_36_47.md#p45` (wave4) | Nested-only (not live) | Serve normal/slow/stalled readers: unset vs `=1`: send-time distribution, first body arrival, final receive, next-request wait, byte-identical frames, abort/RST, KLD/Needle. |
| `STRATA_KFD_SYSTEM_PREFIX` | OFF; `=1` | Port 35 system-prefix SWA/draft ring checkpoint (`kfd_swa_checkpoint.hpp`; `strata_glimmer_kfd.cpp:657,3965,4006`). | 2026-12-28-glimmer-kv-and-serving-ports-design `#system` (wave4) | Nested-only (not live) | Serve repeated system prompt A→B→A: unset vs `=1`: reuse tokens/reprefill, TTFT, output/logit match, KLD/Needle; check diff from `SWA_CHECKPOINT`. |
| `STRATA_KFD_SWA_CHECKPOINT` | OFF; `=1` | 2-slot GTT SWA/draft tail checkpoints past a ring wrap (`kfd_swa_checkpoint.hpp`; upstream v0.2.45 #11615; `strata_glimmer_kfd.cpp:654,3989`). | 2026-12-29 v0.2.45 port design P0-3 (#11615) | Nested-only (not live) | Serve FP16 rollback across SWA boundary: unset vs `=1`: reused tokens, TTFT, output/logit match, KLD/Needle, GTT peak; pair with chat-cache tests. |
| `STRATA_KFD_CHAT_CACHE_MIB` | 0 (OFF); integer 0..1024 (serve mode) | Bounded GTT conversation park byte budget (`kfd_chat_park.hpp:23`; `strata_glimmer_kfd.cpp:895`). | 2026-12-28-glimmer-engine-ports-design; `REVIEW_01_35` #02; `KFD_RX7800XT.md` | Launcher env validation only (no toggle) | Serve A→B→A long chats: unset/0 vs 576 vs 1024: GTT/VRAM/RAM peak, park/restore ms, A-return TTFT, exact outputs, KLD/Needle. |
| `STRATA_KFD_CHAT_CACHE_SLOTS` | 1; integer 1..16 (serve mode) | Number of parked conversations in the bounded GTT budget (`kfd_chat_park.hpp:33`; `strata_glimmer_kfd.cpp:900`). | 2026-12-29 v0.2.45 port design P0-3 | Env-only | Serve 1 vs 2-3 parked conversations: GTT bytes, eviction/hit behavior, park/restore latency, exact outputs, KLD/Needle; keep independent of `SWA_CHECKPOINT`. |
| `STRATA_KFD_PF384` | OFF; `=1` | Adds 384-row prefill tile path (`strata_glimmer_kfd.cpp:637,2036,2425,3320,4478`). | `RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md` (Citri wiring) | Nested-only (not live) | Prompts 384..511 and tails 384 mod 512: unset vs `=1`: prefill tok/s, tile trace, exact IDs, KLD/Needle; ensure `max_prefill_m>=512` gate. |
| `STRATA_KFD_ROTG4_LEGACY` | OFF (new Split-K ON); `=1` forces legacy single-wave | Opt-out fallback from Design 1 cooperative 2-pass RotG4 Split-K to old single-wave decode (`strata_glimmer_kfd.cpp:1005`). | `RX7800XT_ROTG4_COOP_AND_LMHEAD_2GPU_DESIGN_2026_12_28.md` Design 1; measured ledger | Env-only (opt-out) | 1-GPU IQ3_S compressed: unset vs `=1`: Verify16 ms/r, decode tok/s, 4.06 MiB scratch VRAM, exact IDs, KLD/Needle. |
| `STRATA_KFD_NO_LM_SPLIT` | OFF (split ON); `=1` disables | Disable Pillar 2C 65/35 202K `Q6_K` vocab-parallel LM head (`strata_glimmer_kfd.cpp:1437`). | Same design doc Design 2 (Pillar 2C); measured ledger | Env-only (opt-out) | 2-GPU Q4_K_M: unset vs `=1`: `lm_head_q6k+red` ms, Verify16 ms/r, peak AMD VRAM, exact IDs, KLD/Needle. |
| `STRATA_KFD_LM_V_AMD` | 131328; numeric override | Override AMD vocab rows in Pillar 2C split; validates 128/32 alignment and bounds (`strata_glimmer_kfd.cpp:1445`). | Same design doc Design 2 (Pillar 2C) | Env-only | 2-GPU Q4_K_M sweep default 131328 vs nearby aligned values: `lm_head` ms, Verify16 ms/r, AMD VRAM, exact IDs, KLD/Needle. |

## Upstream-inherited flags (6)

All live in upstream v0.2.45 `engine/include/strata/core/kfd_quiet.hpp` and apply
only to Linux integrated gfx11 class (`gfx1103` / `gfx1150` / `gfx1151`) to
avoid queue eviction/reset on memory pressure. On the RX 7800 XT (`gfx1101`)
the class gate is false, so `QUIET`/`LOAD`/`EXIT`/`XFER`/`NOREG` are no-ops and
cannot be measured on target hardware. `QUIET_LEND` is opt-in under the same
class; it is also listed in the nested-only GUI spec.

| Flag | Default / trigger | Purpose | Measurement plan |
|---|---|---|---|
| `STRATA_KFD_QUIET` | ON (class-gated); `=0` disables all quiet fixes | Master switch for integrated gfx11 quiet fixes (`KFD` here is legacy naming; used by `generate.cpp`/`prefill.cpp`/`pinned.cu`). | Verify no-op trace on gfx1101; on gfx1103/1150/1151 Linux compare unset vs `=0` for resets/load stability. |
| `STRATA_KFD_QUIET_LOAD` | ON (class-gated); `=0` disables | Load-order/settle moves for first prompt buffers. | Same integrated gfx11 class only; reset/stability A/B. |
| `STRATA_KFD_QUIET_EXIT` | ON (class-gated); `=0` disables | Signal teardown drains GPU waits/arena unregister before exit. | Same integrated gfx11 class only; exit/reset A/B. |
| `STRATA_KFD_QUIET_XFER` | ON (class-gated); `=0` disables | Sets `GPU_PINNED_MIN_XFER_SIZE` before HIP starts. | Same integrated gfx11 class only; pinned-copy/reset A/B. |
| `STRATA_KFD_QUIET_NOREG` | ON in Radeon 780M class; `=0` disables; `STRATA_ARENA_PIN_GIB`/`STRATA_UMA_REGISTER=1` wins | Unregistered UMA expert arena / no mlock. | Same integrated gfx11 class only; arena residency/reset A/B. |
| `STRATA_KFD_QUIET_LEND` | OFF; `=1` enables | Keeps prompt buffers instead of lending expert slots. | Same integrated gfx11 class only; prompt refill/TTFT A/B. |

## Ad-hoc fork-worker flags (21)

No prior design document names these flags; each came from an unmeasured
opt-in micro-opt wave. Measurement plans are concrete target-hardware A/Bs;
none authorizes a default flip without hardware evidence.

| Flag | Wave / source | Default / trigger | Purpose / overlap | GUI reach | Target-hardware A/B plan |
|---|---|---|---|---|---|
| `STRATA_KFD_GGUF_PREFETCH` | wave9/11 | OFF; `=1` | `posix_fadvise(WILLNEED)` target + drafter GGUF readahead (`glimmer_weight_loader.hpp:56`; main:1124; df2:338). | Root opt-in + nested | Cold page cache startup: unset vs `=1`: load/TTFT, page-cache reads/RSS, exact IDs, KLD/Needle. Distinct phase from `DROP_GGUF_CACHE`. |
| `STRATA_KFD_DROP_GGUF_CACHE` | wave10 | OFF; `=1` | Release target GGUF mapping/drop clean page cache after upload (`glimmer_weight_loader.hpp:80`; main:2269). | Root opt-in + nested | After load: unset vs `=1`: host RSS/page-cache, multi-turn TTFT/tok/s, exact IDs/KLD/Needle; verify no later mapped-weight touch. |
| `STRATA_KFD_STAGING_GAP_FILL` | wave10 | OFF; `=1` | Zero-fill 256-byte slab alignment gaps to merge staging runs (`kfd_sdma_pipeline.hpp:219`; main:1377+). | Root opt-in + nested | Startup load time / SDMA packet count unset vs `=1`, exact IDs/KLD/Needle; likely small gain, check no stale-gap reads. |
| `STRATA_KFD_VA_REUSE` | wave9 | OFF; `=1` | Reuse freed GPU VA ranges in `GpuVaArena` (`vram_allocator.hpp:91`; `kfd_driver.hpp:378`). | Root opt-in + nested | Repeated load/unload/serve restart: unset vs `=1`: startup time, VRAM fragmentation/failures, exact IDs smoke, KLD/Needle. |
| `STRATA_KFD_SKIP_STEP_GL2_FLUSH` | wave9 | Default flush ON; `=1` skips | Keeps 64 MiB MALL hot across compute steps via non-GL2 release (`pm4_ib_engine.hpp:76`; main:682). | Root opt-in + nested | Decode/verify fixed prompts unset vs `=1`: ms/r, tok/s, exact IDs, KLD/Needle, no stale-cache corruption after SDMA drains. |
| `STRATA_KFD_STREAM_REPACK` | wave6 | OFF; `=1` | Streaming Tile-SOA repack into final slabs, no temp copy-back (`kfd_sdma_pipeline.hpp:63`; main:1586+). | Nested-only (not live) | Startup unset vs `=1`: `load+repack+IB`, `[KFD STREAM REPACK]`, peak VRAM, exact IDs/KLD/Needle, no fence timeout. |
| `STRATA_KFD_REPACK_STREAM_MIB` | wave8 | 32 MiB default; power-of-two 8..128 MiB | Slot size for `STREAM_REPACK` (`kfd_sdma_pipeline.hpp:46`; main:675). | Env-only | With `STREAM_REPACK=1`: 8/16/32/64/128: startup load, packet/stall counts, GTT peak, exact IDs/KLD/Needle. |
| `STRATA_KFD_DIRECT_VRAM_LOAD` | wave7/11 | OFF; `=1` | Write repacked slabs/head/drafter straight through CPU-mapped VRAM instead of GTT+SDMA (`kfd_sdma_pipeline.hpp:73`; main:857+). | Nested-only (not live) | With `STREAM_REPACK=1`: unset vs `=1`: `[KFD DIRECT VRAM]` bytes, load+repack time, exact IDs/KLD/Needle, no stale-slot/fault; requires ReBAR. |
| `STRATA_KFD_STAGING_STREAM_COPY` | wave7 | OFF; `=1` | Non-temporal streaming stores for host→GTT staging copy (`kfd_sdma_pipeline.hpp:102`; main:1353+). | Nested-only (not live) | Startup unset vs `=1`: host-copy time, `[SDMA UPLOAD]`, exact IDs/KLD/Needle; overlaps `STREAM_COPY_AVX512`. |
| `STRATA_KFD_STREAM_COPY_AVX512` | wave13 | OFF; `=1` | Prefer AVX-512 backend when `STAGING_STREAM_COPY=1` (`kfd_sdma_pipeline.hpp:115,196`). | Nested-only (not live) | With `STAGING_STREAM_COPY=1`: default AVX2 vs `=1` on Ryzen 9700X: host copy time, exact byte/ID parity; EPYC host showed AVX-512 ~8% slower. |
| `STRATA_KFD_STAGING_COPY_THREADS` | wave8/9 | 1; strict integer 1..8 | Multi-thread host staging copy (thread count) (`kfd_sdma_pipeline.hpp:225`; main:865+). | Env-only | Startup unset/1 vs 2/4/8: load time, host copy throughput, exact IDs/KLD/Needle; check small chunks stay single-threaded. |
| `STRATA_KFD_SDMA_SLOT_MIB` | wave8 | 16 MiB default; power-of-two 4..128 MiB | GTT staging ring slot size (`kfd_sdma_pipeline.hpp:822`; main:1324). | Env-only | Startup unset/16 vs 8/32/64: load time, `[SDMA UPLOAD]` packets/stalls, GTT/VRAM peak, exact IDs/KLD/Needle. |
| `STRATA_KFD_SKIP_ZERO_ALLOC` | wave5/7/9/10/11 | OFF; `=1` | Skip zeroing fully overwritten CPU-mapped buffers/HSACO/staging (`vram_allocator.hpp:84`; main:680,1521; `kfd_hsaco_registry.hpp:164`). | Nested-only (not live) | Startup unset vs `=1`: load time, peak VRAM/GTT, exact IDs/KLD/Needle; watch uninitialized IB/kernarg/relay artifacts. |
| `STRATA_KFD_GGUF_MMAP_PARSE` | wave5 | OFF; `=1` | Memory-backed mapped GGUF metadata/tokenizer parse path (`strata_glimmer_kfd.cpp:660,1143,1155`). | Nested-only (not live) | Startup unset vs `=1`: load/tokenizer parse time, file opens/RSS, tokenizer parity, exact IDs/KLD/Needle. Overlaps `GGUF_FAST_SKIP`. |
| `STRATA_KFD_GGUF_FAST_SKIP` | wave12/13 | OFF; `=1` | Buffered skip of GGUF metadata string/number ranges (`glimmer_gguf_schema.hpp:42,479`; tokenizer:498). | Nested-only (not live) | Startup metadata parse/load time unset vs `=1`: tokenizer parity, exact IDs/KLD/Needle. |
| `STRATA_KFD_OVERLAP_TOKENIZER` | wave12 | OFF; `=1` | Parse tokenizer on worker thread during KFD/HSACO/weight load (`glimmer_tokenizer.hpp:118`; main:912). | Nested-only (not live) | Multi-req serve startup: unset vs `=1`: startup wall time/TTFT, tokenizer parity, exact IDs/KLD/Needle; only applies `multi_req_mode && !fit_batch_kv && !mmap_parse`. |
| `STRATA_KFD_TOKENIZER_FLAT_HASH` | wave12/13/18 | OFF; `=1` | Flat open-addressing vocab/merge tables (`glimmer_tokenizer.hpp:111,502,522`). | Nested-only (not live) | Tokenizer load time/RSS unset vs `=1`, encode parity/token IDs, KLD/Needle; host-only startup gain. |
| `STRATA_KFD_TOKENIZER_FAST_ENCODE` | wave17 | OFF; `=1` | Manual llama4/llama4o splitter + stack BPE workspace when PCRE2 Unicode table matches (`glimmer_tokenizer.hpp:127,565`). | Nested-only (not live) | Prompt-encode CPU ms unset vs `=1` (Japanese/code/ASCII), token IDs exact parity, KLD/Needle. |
| `STRATA_KFD_FAST_UTF8` | wave17 | OFF; `=1` | SSE2/AVX2 RFC-3629 UTF-8 validator for OpenAI JSON bodies (`glimmer_utf8.hpp:47`; request:70,220). | Nested-only (not live) | Request validation CPU ms unset vs `=1`, invalid/truncated parity, exact IDs/KLD/Needle. |
| `STRATA_KFD_FAST_SSE` | wave5/14/18 | OFF; `=1` | Single-pass JSON escaping / direct no-stop SSE emit (`kfd_http_server.hpp:227,659`; `glimmer_serve_sse_utils.hpp:109`). | Nested-only (not live) | Serve chat/text streams: unset vs `=1`: host CPU/first-token latency, exact wire bytes/stop strings/invalid UTF-8, KLD/Needle. Distinct from `SSE_ASYNC`. |
| `STRATA_KFD_HTTP_TUNE` | wave4 | OFF; `=1` | `TCP_NODELAY` + 64 KiB recv buffer vs 4 KiB (`kfd_http_server.hpp:158,658`). | Nested-only (not live) | Serve over real socket: unset vs `=1`: first-byte/token latency, recv syscalls, throughput, exact bytes/IDs/KLD/Needle. |

## Overlap and duplicate notes

- **Upload/load path cluster:** `STREAM_REPACK` + `REPACK_STREAM_MIB` +
  `DIRECT_VRAM_LOAD` + `STAGING_STREAM_COPY` + `STREAM_COPY_AVX512` +
  `STAGING_COPY_THREADS` + `SDMA_SLOT_MIB` + `STAGING_GAP_FILL` +
  `SKIP_ZERO_ALLOC` all touch startup weight movement. They are not identical,
  but they interact; A/B them one at a time and record the combination.
  `DIRECT_VRAM_LOAD` is active only with `STREAM_REPACK=1`;
  `STREAM_COPY_AVX512` only selects a backend under `STAGING_STREAM_COPY=1`.
- **Metadata/tokenizer cluster:** `GGUF_PREFETCH` (page cache readahead),
  `GGUF_MMAP_PARSE` (mapped metadata parse), `GGUF_FAST_SKIP` (buffered skip),
  `OVERLAP_TOKENIZER` (worker-thread load), `TOKENIZER_FLAT_HASH` /
  `TOKENIZER_FAST_ENCODE` (tokenizer build/encode), `FAST_UTF8` (request
  validation). `GGUF_MMAP_PARSE` and `GGUF_FAST_SKIP` overlap metadata loading;
  `OVERLAP_TOKENIZER` is disabled when `GGUF_MMAP_PARSE` is set.
- **Serving cluster:** `SSE_ASYNC` (writer scheduling), `FAST_SSE` (escaping /
  no-stop emit), `HTTP_TUNE` (socket/read buffer), `PREFILL_CANCEL` (default-on
  abort bug fix). Different layers, same request path.
- **Chat reuse cluster:** `CHAT_CACHE_MIB`, `CHAT_CACHE_SLOTS`,
  `SWA_CHECKPOINT`, `SYSTEM_PREFIX` are documented as independent switches;
  keep their GTT/park budgets additive and test together only after singles.
- **Budget/split cluster:** `ROTG4_FP16_BUDGET` (port 36, single-shot FP16
  budget) and `HETERO_CODEC_KV_ESTIMATE` (port 46, hetero split estimate) are
  companions, not duplicates. `NO_LM_SPLIT` / `LM_V_AMD` control the LM-head
  split selected by Design 2; `ROTG4_LEGACY` opts out of Design 1 Split-K.
- **QUIET family:** `STRATA_KFD_QUIET` is a class-level master gate and
  `QUIET_LOAD/EXIT/XFER/NOREG=0` are per-fix overrides; `QUIET_LEND=1` opts in
  under the same class. They overlap in scope but are upstream-inherited.
- **GUI duplicate path:** tracked nested `repo/app/.../optin-control.mjs`
  duplicates/extends the live root spec (27 vs 6 KFD keys). Audit-only note;
  do not treat nested-only keys as live-GUI reachable.

## Appendix A — non-runtime `STRATA_KFD_*` symbols (excluded)

`STRATA_KFD_BUILD_DIR` and `STRATA_KFD_HSACO_BUILD_DIR` (test/runner env),
`STRATA_KFD_DEVICE` / `_GLOBAL` / `_HOST_DEVICE` / `_SHARED` (macro aliases in
`tools/patches/hip_prototypes/linux_rocm_kfd_fastpath_gfx1101.cuh`),
`STRATA_KFD_ENABLE_CUDA_SM86` (CMake option), `STRATA_KFD_HAS_CUDA_SM86`
(compile define), `STRATA_KFD_X86_TARGET_ATTRS` (x86 target attribute macro),
`STRATA_KFD_UNKNOWN` (invalid-key test token in GUI coverage test).

## Appendix B — recommendations (no deletions this wave)

1. Keep the 14 design-origin flags and prioritize their listed A/Bs on RX 7800
   XT; port 36/46/44 notes already mark unmeasured/default-OFF status.
2. Keep the 6 upstream-inherited `QUIET*` flags as upstream behavior; do not
   tune them for gfx1101 where their class gate is false.
3. Treat the 21 ad-hoc flags as unmeasured opt-ins: keep useful ones, but no
   default flips without the listed hardware A/B; `PREFILL_CANCEL` remains the
   only default-on correctness fix.
4. Report the live-vs-nested GUI spec duplication separately before any GUI
   pruning; this wave makes no deletions.
