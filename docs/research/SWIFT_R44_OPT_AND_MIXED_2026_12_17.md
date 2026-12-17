# Swift R44: shelf chunked prompt ingest port, MixedGPU transport fast-path, and invariant hardening

Exact starting point: `9fbe060f1ae9038c73a39fe30eebb7ed7d106c85` on `rx7800xt-opt`.

## 1. Shelf-ported chunked prompt ingestion & batched prefetch (`SuffixDrafter`)

- Adapted `kusuriya-labs/shelf` commit `67a74ad5` (`perf(serve): MTP の入力履歴を GPU の事前充填と並行して登録する`) to `strata::spec::SuffixDrafter`:
  - Added `SuffixDrafter::ingest_prompt_prefix(const int64_t* ids, size_t prefix_len, size_t budget)` and dynamic opt-in gate `STRATA_SUFFIX_PREFILL_OVERLAP=1` (default OFF, never `static const`-cached).
  - Wired into `engine/src/program/generate.cpp` inside the serve prefill chunk loop (skipped for `max_new == 1` or when lookup is disabled), capping each chunk's ingestion budget to `max(4096, 4 * chunk_rows)`.
  - Added 32-element batched `__builtin_prefetch(..., 1, 2)` loops to `auto_sam_` (`STRATA_MTP_AUTOSAM=1`) and `shelf2_`/`shelf4_` (`STRATA_SHELF_NGRAM=1`) in `append_ids()`, matching the default trigram table's prefetch pattern while preserving bit-identical hash insertion order and bucket state.
- Synthetic CPU microbenchmark (`131,072`-token prompt, 5-run mean, `-O3 -DNDEBUG`):
  - Post-prefill `set_prompt()` finalization latency:
    - `default`: `1.472 ms` → `0.0881 ms`
    - `auto_sam`: `0.389 ms` → `0.0869 ms`
    - `shelf_2_4`: `0.596 ms` → `0.0760 ms`
  - These are host CPU indexing timings, not GPU throughput claims.

## 2. RX 7800 XT + RTX 3060 MixedGPU transport fast-path (`engine/mixed_split`)

- Optimistic non-blocking I/O in `engine/mixed_split/src/front_link.cpp` (`send_frame`, `write_rest`, `read_exact`):
  - Attempts `sendmsg`/`send`/`recvmsg` with `MSG_DONTWAIT` directly before falling back to `poll()` on `EAGAIN`/`EWOULDBLOCK`, eliminating redundant per-frame `poll()` syscalls on ready local `AF_UNIX` sockets while preserving exact deadline and `timeout_ms == 0` semantics.
- Zero per-RPC heap reallocation in `serve_loop()`:
  - Reuses a single `Frame` and `std::vector<int32_t>` token buffer across `Op::Run`, `Op::PlRun`, `Op::Prefill`, and `Op::PfStart` iterations.
- Synthetic local `AF_UNIX` T=1 benchmark (2,000 steps / 4,000 RPCs, `-O3 -DNDEBUG`):
  - `50.846 ms` total (`25.423 us/step`, `12.712 us/RPC`).

## 3. Hard invariant cleanup & CI regression guards

- Replaced the last remaining `static const ... std::getenv` + `std::atoi` calls in `engine/src/kernels/cuda/qsa_scores_gfx1100_test.cu` with a dynamic `std::strtol`-based helper.
- Added automated invariant regression tests in `tools/test_rx7800xt_invariants.py`:
  - `test_zero_static_const_getenv_and_raw_atoi_getenv` (scans `engine/src`, `engine/include`, `engine/mixed_split`).
  - `test_r44_suffix_prefill_overlap_default_off_and_wired`.

## Verification

- C++ ASan + UBSan:
  - `suffix_drafter_test` (including all 3 index modes `default`/`auto_sam`/`shelf_2_4`, chunk widths `1/7/64/2048`, prompt lengths `0..16384`, and mid-prefill cancellation recovery): PASS.
  - `mixed_split_tests` with real `mixed_split_mock_worker` subprocess (including 200-step sustained T=1 loop and `timeout_ms == 0` edge case): PASS.
- Hardware-free CI & Node/Python suites: verified clean against `tools/ci_hardware_free_all.py`, `tools/test_rx7800xt_invariants.py`, and Desktop App RX 7800 XT UX tests.
- Physical RX 7800 XT (+ RTX 3060) A/B validation is still required before promoting `STRATA_SUFFIX_PREFILL_OVERLAP=1` to default.
