# Rank-owned MoE direct combine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement task-by-task.

**Goal:** Eliminate the materialized CPU parts copy in partial-residency verification, retaining arithmetic and fences.

**Architecture:** Reuse the existing device hit list and ordered CPU doorbell. A shared source-selection helper selects one owner per rank, and the existing vector combine kernel is specialized on the direct-source contract. No new full output slab. Keep old paths for ineligible inputs.

**Tech Stack:** C++17, HIP gfx1101, existing CUDA source and hardware-free tests.

**Spec:** docs/NEXT_ACTION.md, Architectural experiments, first experiment.

## Global constraints
- Linux HIP first; preserve Linux CUDA sm_86, CPU and split-device fallbacks.
- Same model bytes and rank order. KLD <= 0.006, needle 3/3, stability and zero unintended spill for adoption.
- Initial scope is single-group device hit planning (no PCIe expert share), aligned compiled top-k, 2..8 tokens, existing fused-hit path, no remote/profiling/device-plan/gated path.
- STRATA_MOE_RANK_DIRECT=1 is experimental, capture-time, default OFF.

## Review focus
- GPU-owned negative zero: preserve 0.0f + hit, not bare hit.
- Stale/uninitialized non-owner: never read it; test null pointer and NaN poison.
- Duplicate experts with distinct ranks: use entry list, not expert identity; existing device hit planner tests.
- Partial last CTA, no/all/mixed hits and graph replay: compare baseline byte-for-byte.
- Preserve CPU doorbell, side-stream joins and old paths. No actual allocation reclamation until every consumer lifetime is proven.

### Task 1: source contract and direct consumer
- [x] Write failing host test for signed zero (baseline direct selection returned negative zero, exit 134).
- [x] Implement moe_rank_source<V>(bool hit,const V* cpu,const V* gpu,int64_t at) in engine/include/strata/kernels/moe_rank_source.hpp.
- [x] Run focused host test O2 warnings-as-errors and ASan/UBSan; 9180 vector-column reductions and non-owner null pointer checks pass.
- [x] Specialize combine_k10_vec4_hits<Direct> in engine/src/kernels/cuda/native_moe.cu; expose native_moe_combine_multi_rank_direct with same parameters as hits_added.
- [x] Extend device_hits_plan_test.cpp and native_multi_parity.cpp (mapped, NaN poison, graph replay).
- [ ] Run full host CI and HIP parity on target; GPU compiler/runtime absent remotely.

### Task 2: wire into verifier and validate
- [x] Select only dev_hits and existing fused-hit eligibility, Linux HIP, G=1, no device-plan or balancing, aligned mapped CPU and GPU source.
- [x] Keep wait_flag_ge before direct combine, keep shared-stream joins; skip CPU row copy only in direct arm.
- [ ] A/B same binary STRATA_MOE_RANK_DIRECT=0/1 with STRATA_VERIFY_DEVICE_HITS=1, --pcie-frac 0, STRATA_FUSE_HITS=1, native combine enabled, eligible windows, verify dispatch trace.
- [ ] Measure actual CPU misses, kernel counts, gfx1101 timeline, VRAM traffic, KLD/Needle and spill, then repeat other model/quantization.
- [x] Inspect host plan P.dst: VRAM and staged PCIe groups append rank entries, count includes both; preserve flagA/B/CPU ordering. Extend opt-in to eligible whole-stage host-plan path, excluding peer scatter and split/batch/device-plan/adaptive paths.\n- [ ] Reclaim slab only with producer/lifetime proof and measured win; GPU parity and target performance remain required.
