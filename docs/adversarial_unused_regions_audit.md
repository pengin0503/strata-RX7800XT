# Read-Only Adversarial Audit of Unused / Frozen Engine Regions

- **Audit Date**: 2026-12-18 (Round 2 Track 9, base `ad70743`)
- **Scope**: Read-only static audit of inactive or frozen engine subtrees (`engine/src/{mix,split,tp,inkling2,ling32,qwen35}/` and `engine/mixed_split/`).
- **Zero-Touch Guarantee**: **0 lines modified** in any of these directories. This document serves as a permanent activation checklist if/when any subtree is later enabled on RX 7800 XT (gfx1101, ROCm 10.2) or multi-GPU hosts.

## Summary Matrix

| Region | Files / LOC | Shared Align (`audit_shared_align.py`) | Primary Activation Risks |
| --- | ---: | --- | --- |
| `engine/src/mix/` | 17 / 12,015 | P0=0, P1=0, P2=0 | Unvalidated `std::atoi` env parsing (`mix_l2_pf.hpp:25`). |
| `engine/src/split/` | 86 / 27,365 | **P0=45**, P1=0, P2=7 | Frozen zero-touch dir; 45 unaligned `__shared__` arrays (TheRock#10272 risk); `popen()` shell call (`tools/fnx_run.cpp:429`); unwrapped `cudaDeviceSynchronize()` (`src/engine_common.cu:448`); 19 `std::atoi` sites. |
| `engine/src/tp/` | 2 / 298 | N/A (0 CUDA/HIP) | CUDA/NCCL-only (no HIP/RCCL shim); uninitialized `rank_` in error path (`mpi_runtime.cpp:15,31`); strict `version != NCCL_VERSION_CODE` check (`nccl_session.cpp:18`); self-peer deadlock allowed (`nccl_session.cpp:85-97`). |
| `engine/src/inkling2/` | 129 / 133,182 | **P0=576** (HIP: **284**), P1=0, P2=6 | Frozen zero-touch dir; 284 P0 unaligned `__shared__` arrays in `hip/` alone (`hip/ink_hip_codecs.hip.h:1184-1432`); 153 `std::atoi` sites including HTTP/protocol slot parsing (`ink_serve.h:323,373-374,834,852`); 22 divisor-guard-sensitive sites (`cuda/ink_kernels.cuh:968`). |
| `engine/src/ling32/` | 18 / 7,857 | P0=0, P1=0, P2=0 | Wave32 DPP intrinsics (`__builtin_amdgcn_update_dpp`) hardcoded in `ling32_mla_exp_hip.cu:60,70` (require gfx11/gfx12 Wave32 guard); unchecked `std::atoi` on CSV/CLI inputs (`ling32_vision_run.hpp:247,252`). |
| `engine/src/qwen35/` | 18 / 8,246 | P0=0, P1=0, P2=0 | 21 `std::atoi` env/CLI parsers (`q36_engine.cu:202,250,252`) silently map malformed values to `0`; division by `head_dim` (`q36_engine_state.cuh:343`) requires non-zero metadata validation prior to kernel launch. |
| `engine/mixed_split/` | 17 / 3,773 | P0=0, P1=0, P2=0 | `F_ADD_SEALS` return value ignored (`src/shared_region.cpp:70`) and `adopt()` does not verify `F_SEAL_SHRINK` via `F_GET_SEALS` (`src/shared_region.cpp:75-88`, SIGBUS risk if peer shrinks fd); hung worker is never signalled on drain timeout (`src/worker_process.cpp:94,199-201`, orphaned GPU VRAM risk). |

## Detailed Findings by Region

### 1. `engine/src/mix/`
- **`engine/src/mix/mix_l2_pf.hpp:25`**: `c.mode = std::atoi(v);` parses environment configuration without range or syntax validation (invalid strings silently coerce to `0`). Replace with bounded `std::strtol` + explicit mode validation before enabling in production.
- **Alignment / GPU API**: `audit_shared_align.py` reports 0 findings; all inspected `hipMemcpy`/`hipMalloc` calls are wrapped in `check_hip(...)`.

### 2. `engine/src/split/` (Zero-Touch Frozen)
- **TheRock#10272 LDS Alignment (P0 x 45)**: 45 `__shared__` arrays lack 16-byte alignment in translation units performing 16-byte vector accesses (e.g., `engine/src/split/src/dense.cuh:185` `td`, `engine/src/split/src/gdn_prompt.cuh:17` `red`, `engine/src/split/src/gdn_prompt.cuh:90` `xs`). Must be annotated with `__align__(16)` / `STRATA_SHARED_ALIGN16` if ever ported to gfx1101 HIP.
- **`engine/src/split/tools/fnx_run.cpp:429`**: Uses `popen("git -C '" FNX_DIR "' ...")` invoking `/bin/sh`; if `FNX_DIR` contains shell metacharacters or quotes, command injection / parsing breaks occur. Prefer `posix_spawn` / `execvp`.
- **`engine/src/split/src/engine_common.cu:448`**: Unchecked `cudaDeviceSynchronize();` discards asynchronous kernel errors.
- **`engine/src/split/src/gguf.cpp:133`, `tools/fnx_run.cpp:460,469`**: Unchecked `std::atoi` on env/CLI integers (19 sites total).

### 3. `engine/src/tp/`
- **`engine/src/tp/mpi_runtime.cpp:15,31`**: `rank_` is populated on line 16 (`MPI_Comm_rank`), after line 15 (`MPI_Comm_set_errhandler`). If line 15 fails, `check()` calls `fail()` which prints `rank_` before initialization (UB). Zero-initialize `rank_ = -1` in the class declaration or initializer list.
- **`engine/src/tp/nccl_session.cpp:18`**: Exact `version != NCCL_VERSION_CODE` check rejects minor/patch runtime upgrades and blocks RCCL drop-in compatibility.
- **`engine/src/tp/nccl_session.cpp:85-97`**: `send()` and `receive()` validate `0 <= peer < size_` but allow `peer == rank_`, which deadlocks outside a grouped send/recv.
- **Backend Portability**: Directly binds CUDA (`cudaError_t`, `cudaEvent_t`) and NCCL (`ncclConfig_t`); requires a HIP/RCCL abstraction layer before activation on AMD GPUs.

### 4. `engine/src/inkling2/` (Zero-Touch Frozen)
- **TheRock#10272 LDS Alignment (P0 x 576 total; P0 x 284 in `hip/`)**: Extensive unaligned `__shared__` arrays in files with 16-byte vector ops, including `engine/src/inkling2/hip/ink_hip_codecs.hip.h:1184,1185,1318,1319,1432` (`sXd`, `sWs`, `s_e4m3`) and `engine/src/inkling2/cuda/ink_5060ti_fp8.cuh:107,127,208` (`sm`).
- **`engine/src/inkling2/ink_serve.h:323,373-374,834,852`**: Uses `std::atoi` directly on network/protocol fields (`slot`, `hold_budget`, `hold_token_id`); malformed or negative/overflowing values silently coerce to `0` or wrap. Replace with strict `std::from_chars` + bounds checks before exposing the server loop.
- **`engine/src/inkling2/hip/ink_hip_backend.hip.cpp:806,973-974`**: `std::atoi` used on `STRATA_INK_ALLOW_IGPU` and `STRATA_INK_MAX_PREFILL_CHUNK` (153 `atoi` sites across `inkling2/`).
- **`engine/src/inkling2/cuda/ink_kernels.cuh:968`**: Integer division `c / (C / n_heads)` assumes `C >= n_heads` (if `C < n_heads`, `C / n_heads == 0` causes division-by-zero).

### 5. `engine/src/ling32/`
- **`engine/src/ling32/ling32_mla_exp_hip.cu:60,70`**: Uses RDNA3 Wave32 `__builtin_amdgcn_update_dpp` reductions; ensure compile-time `#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32` guard (or equivalent gfx11/gfx12 check) so Wave64 targets fail at compile time rather than silently misreducing.
- **`engine/src/ling32/ling32_vision_run.hpp:247,252`**: `std::atoi` on parsed prompt/token IDs without error checking; invalid tokens silently become token ID `0`.

### 6. `engine/src/qwen35/`
- **`engine/src/qwen35/q36_engine.cu:202,250,252`**: 21 `std::atoi` call sites for env vars and CLI flags (`--max-new`, `--pool-workers`, etc.) silently coerce malformed inputs to `0`.
- **`engine/src/qwen35/q36_engine_state.cuh:343`**: `const size_t rows = elems / head_dim;` requires an explicit `head_dim > 0` invariant check at model-load time to prevent division-by-zero on corrupt metadata.

### 7. `engine/mixed_split/`
- **`engine/mixed_split/src/shared_region.cpp:70,75-88`**: `create()` ignores the return value of `fcntl(fd, F_ADD_SEALS, ...)`, and `adopt()` verifies `fstat` size equality without verifying `F_GET_SEALS` includes `F_SEAL_SHRINK`. A faulty or hostile peer passing an unsealed descriptor could truncate it after `adopt()`, triggering `SIGBUS` during CPU access or GPU DMA.
- **`engine/mixed_split/src/worker_process.cpp:94,199-201`**: When a front-stage worker does not exit within `drain_ms_`, `finish()` and `~WorkerProcess()` intentionally refrain from signalling it (`SIGTERM`/`SIGKILL`), which can leave an orphaned process holding GPU VRAM until manual cleanup.
- **`engine/mixed_split/probe/shared_handoff_probe.cu:80`**: `std::atoi(argv[3])` for device ordinal without validation.

## Activation Checklist (Pre-Merge Requirements)
1. Run `python3 tools/audit_shared_align.py <region> --fail-on P0` and resolve all P0 LDS alignment findings before enabling any HIP kernel on gfx1101.
2. Replace `std::atoi` on untrusted CLI, env, and protocol fields with `std::from_chars` / bounded `std::strtol`.
3. Verify `F_SEAL_SHRINK` in `SharedRegion::adopt()` and add an opt-in escalation policy (`SIGTERM` -> grace -> `SIGKILL`) for hung `WorkerProcess` children before using `engine/mixed_split/` in long-lived desktop sessions.
4. Keep `engine/src/split/` and `engine/src/inkling2/` under the CI zero-touch freeze until explicitly unfrozen in `tools/ci_hardware_free_all.py` (`FORBIDDEN_UNTOUCHED_DIRS`).

## Frozen `.github/workflows/` Notes (Read-Only per Repo Invariant)

`.github/workflows/` is frozen by `test_github_workflows_have_zero_uncommitted_changes`. When workflows are updated in a dedicated PR, address:
- `.github/workflows/hardware-free-tests.yml:130`: `for script in tools/*.sh` lacks `shopt -s nullglob` (literal glob passed to `bash -n` if `tools/*.sh` is empty).
- `.github/workflows/docker-images.yml:108-114`: `Summary` step interpolates `${{ inputs.release_tag }}` / `${{ inputs.push }}` / `${{ matrix.flavor }}` directly in `run:` instead of via `env:`.
