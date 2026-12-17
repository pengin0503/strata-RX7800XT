# Swift R45 Optimization & MixedGPU Zero-Copy RPC (2026-12-17)

Base commit: `9fbe060f1ae9038c73a39fe30eebb7ed7d106c85` (`rx7800xt-opt`, stacked on R44).

## Summary of Changes

### 1. Wave32 Parallel Gumbel-Max Reduction in `sampler.cu` (`Delta-KLD = 0.0`)
- **Files**: `engine/src/kernels/cuda/sampler.cu`, `engine/src/core/coupled_draft_test.cpp`
- **Problem**: In `sampled_tail_warp` when `p.gumbel` is active (Gumbel-Max speculative sampling coupling, matching `kusuriya-labs/shelf` `25938e73`), candidate scoring ran serially on `lane == 0` over `0..n_keep-1` (`__logf`, `gumbel_u01`, `log(u)` in FP64) while the other 31 lanes of the RDNA3 Wave32 sat idle.
- **Change**:
  - Added `shfl_xor_f64<M>` using 2×`int32` `__builtin_memcpy` + `shfl_xor_i32<M>` (safe across both HIP Wave32 and CUDA, zero `bound_ctrl=false` DPP hazards).
  - Parallelized the `if (p.gumbel)` loop across all 32 lanes (`for (int i = lane; i < n_keep; i += kWarpSize)`), followed by a 5-stage XOR butterfly reduction (`M = 16, 8, 4, 2, 1`) with deterministic lowest-index tie-breaking (`ov > bv || (ov == bv && oi < bi)`).
  - Preserves exact bit-for-bit equivalence to the prior serial `r > best` scan (`Delta-KLD = 0.0`).
- **Verification**: Added Section 6 to `engine/src/core/coupled_draft_test.cpp` verifying bit-exact equivalence between the 5-stage Wave32 XOR butterfly reduction and serial `r > best` scan across `n_keep` in `{0, 1, 2, 7, 16, 31, 32, 33, 48, 64}`, forced score ties, and `<= -1.0` fallback cases (ASan+UBSan: `907463 checks, 0 failed`).

### 2. Zero-Copy / Zero-Alloc Steady-State RPC in `engine/mixed_split` (RX 7800 XT + RTX 3060)
- **Files**: `engine/mixed_split/include/strata/mixed_split/front_link.hpp`, `engine/mixed_split/src/front_link.cpp`
- **Problem**: Every MixedGPU decode RPC (`run`, `commit`, `prefill`, `pl_run`, `pl_commit`, `pl_undo`, etc.) previously allocated a temporary `std::vector<uint8_t>` payload on the client, copied the struct/vector bytes into it, and allocated another `Frame` for the reply on every token step.
- **Change**:
  - Added `send_frame_raw(int fd, MsgKind kind, const void* payload, uint32_t payload_len, ...)` using scatter/gather `struct iovec iov[2]` (`FrameHeader` + caller buffer directly, no intermediate `std::vector` copy) with optimistic `MSG_DONTWAIT` fast-path.
  - Added reusable `RemoteFrontStage::reply_` buffer and `RemoteFrontStage::call_raw(...)`.
  - Converted `send_reply`, `send_frame`, and all `RemoteFrontStage` RPC methods (`run`, `commit`, `prefill`, `session`, `images`, `pl_run`, `pl_commit`, `pl_undo`, `prefill_start`, `prefill_wait`, `shutdown`) to zero-copy/zero-alloc `call_raw` / `send_frame_raw`.
- **Host Microbenchmark (`-O3 -DNDEBUG`, 2,000 T=1 steps = 4,000 RPCs over loopback `AF_UNIX`)**:
  - Host loopback latency: `50.456–55.845 ms` (`25.228–27.922 µs/step`, `12.614–13.961 µs/RPC`, kernel context-switch dominated) with **0 heap allocations per steady-state RPC** on both client and worker paths (eliminating allocator lock contention and tail-latency jitter during dual-GPU decode).

### 3. Invariant Gate Extension
- **File**: `tools/test_rx7800xt_invariants.py`
- Added `test_r45_gumbel_wave32_butterfly_and_mixed_zerocopy` pinning `shfl_xor_f64`, Wave32 strided loop + lowest-index tie-break, zero `bound_ctrl=false` in `sampler.cu`, and `send_frame_raw`/`call_raw`/`iovec[2]` in `front_link.{hpp,cpp}`.

## Hardware-Free Verification Matrix
- `mixed_split_tests` + `mock_worker` (ASan+UBSan, `-Wall -Wextra`): PASS
- `suffix_drafter_test` (ASan+UBSan, `-Wall -Wextra`): PASS
- `coupled_draft_test` (ASan+UBSan, `-Wall -Wextra`): PASS (`907463 checks, 0 failed`)
- `tools/test_rx7800xt_invariants.py`: PASS
- `tools/ci_hardware_free_all.py --quick`: PASS
- `tools/audit_shared_align.py` on touched `.cu` files (`sampler.cu`, `qsa_scores_gfx1100_test.cu`): `P0=0 P1=0 P2=0`
- MixedGPU Python tests (`test_strata_mixed_native_config`, `test_swift_mixed_stage_plan`): PASS
- Desktop App Node tests (`rx7800xt-desktop-ux-optin`, `rx7800xt-desktop-opt-e2e`, `speed-switches`): PASS
