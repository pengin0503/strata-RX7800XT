# SWIFT R53 — 10-Way Desktop Tool-Use & Multi-Turn End-to-End Optimization (Model- & Quant-Agnostic)

- **Date**: 2026-12-17
- **Base Commit**: `1cc9e9a8af4ba8ec549042a4ccf98e88db457db8` (`rx7800xt-opt`)
- **Cumulative Package**: R52 (10-way core engine) + R53 (10-way Desktop tool-use & multi-turn end-to-end) = **20-way cumulative patch**
- **Target Hardware**: Single AMD Radeon RX 7800 XT (`gfx1101`, 16 GiB VRAM, Wave32, 64 MiB MALL) + Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5) on Ubuntu 24.04.5 LTS / ROCm 10.2
- **Target Workload**: Single resident model in Desktop app with broad tool-use (local files/commands, web/browser search, MCP) and multi-turn conversations (vision/image loading lower priority)
- **Invariants**: `Delta-KLD = 0.0`, `0-SSD` swap safety, zero visual/UI changes, `engine/src/split/` and `engine/src/inkling2/` untouched, zero `static const ... std::getenv`, zero raw `atoi(getenv)`, RDNA3 static audits `P0=0 P1=0 P2=0`

## R53 10-Way Disjoint Optimization Streams

1. **Stream 1 — GGUF Reader (`engine/src/artifact/gguf_reader.cpp`)**
   - Switched header-only CLI open from `Mapping::Eager` to `Mapping::OnPayload`, avoiding unnecessary payload `mmap`/`madvise` on warm header hits.
   - Added single-pass offset sortedness detection (`offsets_sorted`) to validate sorted GGUF tensor directories with zero auxiliary vector allocation and zero `std::sort`; replaced pointer-chasing fallback sort with pre-reserved inline `OffsetEntry`.
   - Eliminated duplicate `block_geometry()` switch dispatch per tensor, added power-of-two bitmask alignment fast path, overflow/underflow guards, and `split.no`/`split.count` wire-type validation.
   - Verification: `g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined` (`gguf_reader_test.cpp` PASS, 4/4 differential CLI checks bit-exact), `tools/test_rx7800xt_gguf_reader_invariants.py` (7/7 PASS).

2. **Stream 2 — Conversation File & Disk Persistence (`engine/src/core/conversation_{file.cpp,file_io.inl,disk.cpp}`)**
   - Switched `In::buffer()` and `FileReader::part()` to `resize_for_overwrite()` with zero-byte early exits, eliminating redundant zero-fill page faults on K/V session restore.
   - Coalesced fixed-width header/metadata/trailer I/O and hashing, added O(1) sizing pass in `Out::buffer()`, and raised `kStreamBufBytes` from 256 KiB to 1 MiB using reusable non-zero-filled buffers with `O_CLOEXEC`, `POSIX_FADV_SEQUENTIAL`, and `POSIX_FADV_DONTNEED` (`0-SSD` safe).
   - Verification: `g++ -std=c++20 -fsyntax-only -Wall -Wextra` (0 warnings), standalone `conversation_file_test.cpp` (218 checks PASS), `tools/test_rx7800xt_conversation_disk_invariants.py` (13/13 PASS).

3. **Stream 3 — Universal Prefill Pipeline (`engine/src/prefill/prefill{.cpp,_run.inl,_run_chunk_setup.inl,_staging.inl}`)**
   - Double-buffered `PinnedUpload` (2-slot ping-pong with `cudaEventDisableTiming` + non-blocking `cudaEventQuery` fast path) and `Stager::start()` swap capacity reuse.
   - Hoisted 17 per-run/per-chunk scratch containers onto `Prefill::Impl::run_scratch` and hoisted per-run env flags & layer indices out of the chunk loop.
   - Guarded `KvDrain` / PLE stream syncs with `active` + `cudaStreamQuery == cudaErrorNotReady` and zero-byte H2D guards; eliminated raw `std::atoi(getenv)` and static atomic env cache.
   - Verification: `tools/test_rx7800xt_prefill_pipeline_invariants.py` (24/24 PASS).

4. **Stream 4 — Generation Driver & Adaptive Slot Control (`engine/src/program/generate{.cpp,_adapt.hpp,_slot.hpp,_env_config.hpp}`)**
   - Eliminated all 63 raw `std::atoi` calls via `strtol`/`strtoll`/`strtod`-based `env_cfg::parse_*` and dynamic per-turn `DecodeEnvSnapshot::capture()`.
   - Added O(1) per-layer early exit and `partial_sort`/`sort_top` in `Ranking` (`generate_adapt.hpp`), `needs_token_hook()`/`emitted_batch()` fast paths in `generate_slot.hpp`, and hoisted scratch vectors out of decode/adapt loops in `generate.cpp`.
   - Verification: `generate_adapt_test.cpp` & `generate_slot_test.cpp` (`-Werror` PASS), `tools/test_rx7800xt_generate_driver_invariants.py` (9/9 PASS).

5. **Stream 5 — Mix Runtime Init, Prefill & Workspace (`engine/src/mix/mix_{runtime_prefill.inl,runtime_init.inl,prefill_workspace.hpp}`)**
   - Added bounded RAII `PrefillWorkspaceCache` (128 MiB GPU / 128 MiB pinned host default retention, releasing smaller arenas before `hipMalloc` and oversized arenas on exit to protect 16 GiB VRAM), accounted retained capacity in ubatch headroom, elided redundant `p_rctr` zero-fills, and eliminated integer division in host-router scatter.
   - Switched primary stream to `hipStreamNonBlocking`, removed 30 redundant per-layer `gdn_state_reset()` calls after bulk `hipMemsetAsync`, coalesced hybrid KV VRAM/pinned slabs, guarded PLE allocations with `if (has_ple)`, and switched LoRA uploads to async `hipMemcpyAsync`.
   - Verification: `mix_prefill_workspace_test.cpp` (256 combinations PASS), `tools/test_rx7800xt_mix_prefill_init_invariants.py` (4/4 PASS).

6. **Stream 6 — Expert Source, Direct Prefetch & Residency (`engine/src/core/expert_source{.cpp,_file_io.inl,_prefetch_direct.inl,_resident.inl}`)**
   - Replaced static-latched env caches and raw `std::atoi` calls with dynamic `expert_source_env_bool` / `expert_source_env_size`.
   - Replaced O(N×M) `io_jobs_` duplicate scans with O(1) `unordered_set`, added lock-free fast paths for empty queues/pending slots, bounded `Batch` and `free_bufs` recycling, O(1) swap-and-pop in `wait_async()`, sorted `zc_keys_` binary search, single-pass `ram_install()` compaction, and zero-byte/null guards.
   - Verification: `g++ -std=c++20 -fsyntax-only -Wall -Wextra` (0 warnings), `tools/test_rx7800xt_expert_source_invariants.py` (17/17 PASS).

7. **Stream 7 — Serve HTTP, Chat & SSE Streaming API (`terminal/serve/server_parts/{chat_api,http_api,http_sampling}.py`, `terminal/serve/responses.py`)**
   - Prebuilt `_SSE_JSON_ENCODER` and `_SSE_EVENT_PREFIX_CACHE`, eliminated double `memoryview` allocations in `_CoalescingSseWfile.write`, and replaced `copy.deepcopy` / `io.StringIO` in `responses.py` with `_clone_json_value` and fragment lists.
   - Added fast-path block tracking in `anthropic_collect`, single-pass `LogprobEntries.spell`/`take`, and hoisted `frozenset` / early-return paths in `http_sampling.py`.
   - Verification: `tools/test_rx7800xt_serve_http_api_invariants.py` (15/15 PASS), existing serve regression suites (212/212 PASS).

8. **Stream 8 — Tool-Use Structured Output, Loop Guard, MCP & Context Compression (`terminal/serve/{structured,loop_guard,mcp,context_compress}.py`)**
   - Added bounded thread-safe `_SCHEMA_CACHE` (128 entries) and regex-driven `repair_latex_escapes` / `extract_json` in `structured.py` (8.46× / 13.19× / 1.86× host microbenchmark speedups).
   - Cached `LoopDetector` tables via `lru_cache` and replaced O(N²) `buf[m.end():]` slicing with `pos`-based regex scanning in `loop_guard.py`.
   - Cached `McpHub.routes()` / `template_tools()` per server state, switched JSON-RPC serialization to compact separators, and removed 50 ms polling when `cancel is None` in `mcp.py` (4.20×).
   - Added O(1) `isascii()` token-estimation fast path and bracket-pair / HTML / log early exits in `context_compress.py` (2.90× on logs, 1.62× on `auto_watermark_index`).
   - Verification: `tools/test_rx7800xt_tool_structured_invariants.py` (12/12 PASS), existing serve suites (113/113 PASS).

9. **Stream 9 — Engine IPC Bridge, Line Process & Session Save Retry (`terminal/serve/{mix_serve_adapter,line_process,session_save_retry}.py`, `terminal/serve/server_parts/engines_mix.py`)**
   - Direct `"T <id>"` hot path in `parse_mix_serve_line` (1.52×), block prefix checking without full list slice copies, and best-effort Linux 1 MiB `F_SETPIPE_SZ` pipe sizing in `line_process.py`.
   - Optimized `matching_tokens` (1.13×), O(1) tail-boundary reject in `validate_resume_prefix_extension`, cached `ByteTokenizer` regex/UTF-8 bytes (2.26×), and cached `required_mib` + immediate `same_process()` exit in `session_save_retry.py`.
   - Verification: `tools/test_rx7800xt_serve_adapter_invariants.py` (15/15 PASS), existing serve suites (84/84 PASS).

10. **Stream 10 — Desktop Host Agent Backend ESM (`app/host/server/agent/{context-optimizer,context-budget,turn-guard,tool-fix}.mjs`)**
    - Pure backend ESM optimizations (zero UI/visual edits): O(N) `Int32Array`/`Float64Array` `splitMessages()` (5× faster), additive UTF-8 entry cache in `optimizeContext()` (1.56× faster), O(delta) streaming state machine in `TurnGuard.text()` (23× faster on 2,000 streamed lines), and Set-accelerated `MarkerStore` / lazy tool-list formatting in `tool-fix.mjs`.
    - Verification: `node --check` (4/4 PASS), `tools/test_rx7800xt_host_agent_invariants.py` (3/3 PASS).

## Integrated Verification Summary (VM / Hardware-Free)
- `python3 -m unittest discover -s tools -p 'test_rx7800xt*.py'`: **360/360 PASS** (6.644s)
- `python3 tools/ci_hardware_free_all.py --quick`: **8/8 PASS** (`untouched_dirs`: 0 violations across `engine/src/split/` and `engine/src/inkling2/`)
- Env hygiene across all 46 modified `engine/src/` & `engine/include/` files: **0** `static const ... std::getenv`, **0** raw `atoi(getenv)`
- `python3 -m py_compile` (12 modified serve `.py` files) & `node --check` (4 modified host `.mjs` files): **PASS**
- RDNA3 static audits (`audit_shared_align.py --fail-on P2`, `audit_rdna3_roofline.py --fail-on P2 --audit`) on modified `.cu` files (`pinned.cu`, `device.cu`): **P0=0, P1=0, P2=0**
- Physical RX 7800 XT (`gfx1101`) end-to-end tok/s, TTFT, and 0-SSD telemetry remain to be measured on-device after applying the cumulative patch.
