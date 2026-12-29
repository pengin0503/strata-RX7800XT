# NemoChonk KFD implementation plan

> For agentic workers, use superpowers:subagent-driven-development or superpowers:executing-plans. Check each step after verification.

**Goal** — Resolve real Nano GGUF tensors, assign each routed expert once across RX, RTX and RAM, and execute with native KFD.

**Architecture** — Use the native reader and exact GGML layouts to generate immutable placement tables. Separate host routing from device dispatch and validate actual kernels against ncx before claiming inference or performance.

**Tech Stack** — Linux C++23, gfx1101 PM4/SDMA v6, offline HSACO, sm_86 CUDA.

**Spec** — [Mixed GPU design](../specs/2026-12-29-nemochonk-mixed-gpu-design.md)

## Global constraints

No AMD HIP or ROCr runtime. RX caps 15360/15872 MiB, RTX cap 11 GiB, host cap 28 GiB, subject to actual free space and scratch. Zero unintended SSD reads during inference and zero swap. No synthetic replies. Keep all board results unmeasured until tested.

## Review focus

- Reject truncated or overlapping tensors, including a corrupt final pair.
- Respect 40 GGUF blocks and physical up/down types, including trailing singleton dimensions.
- Account for alignment, runtime reserves, host pressure and exact capacity boundaries.
- Reject repeated or out-of-range route IDs and stale or incomplete results.
- Stop on requested peer loss, never report single-card performance as mixed.

## 1. GGUF decoding

- [x] In engine/src/nemochonk/tests/test_gguf_reader.cpp assert type 18 maps to IQ3_XXS and 256 elements consume 98 bytes. Test bad row widths, type 16 and 23, and existing malformed files. Reproduce with the original --inspect-gguf.
- [x] Share the exact type table in nemochonk_checkpoint_loader.hpp and nemochonk_gguf_reader.hpp, separate from estimated codec bits. Update tests that encode fictional type identifiers. Run the reader, checkpoint and mapper tests and commit.

## 2. KFD placement and routing

- [x] In engine/src/kfd_native/tests/test_nemochonk.cpp exercise missing/duplicate experts, overflow, unequal projection strides, and budgets including a one-byte deficit. Compile with g++ -std=c++23 -Iengine/include and observe failure.
- [x] Add kfd_nemochonk.hpp with a placement builder consuming the GGUF directory and byte caps. Store both absolute ranges per expert and its tier. Dispatch Top-10 via the immutable table and restore FP32 rows in router order. Test all-local, all-peer, mixed, duplicate and invalid inputs.
- [x] Add a dedicated strata_nemochonk_kfd.cpp and CMake target. Compare per-category totals with terminal/tools/gguf_reader.py on all candidate headers. Report planned bytes separately from measured residency. Commit code and tests.

## 3. Device execution and quality

- [ ] Test bounded transfers and generation IDs using a host fixture. Build gfx1101 HSACO and sm_86 kernels with the existing KFD and CUDA tools. Verify launch, timeout and failure behavior before chaining device work.
- [ ] Validate routing, paired expert GEMVs and squared ReLU, then GDP/DSA, residuals, vocabulary and sampling with identical inputs and intermediate values from upstream ncx. Require real forward results before exposing generation.
- [ ] On the board compare RX alone and mixed in alternating order. Record KLD ≤ 0.006, Needle 3/3, stability, swap and storage I/O, prefill, decode and matched Japanese/code quality. Record blockers and commands in docs/NEXT_ACTION.md and docs/RX7800XT_MEASURED_LEDGER.md and commit.
