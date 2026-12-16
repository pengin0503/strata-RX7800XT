# R24 GPU-MCU Lane 03 (Phase 1): Resident Micro-FSM & Lifecycle Contract

## Target Platform
- **Repository:** `pengin0503/strata-RX7800XT`
- **GPU Architecture:** AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, Wave32)
- **Resident Launch Geometry:** 1 CTA × 256 threads (8 Wave32 waves), `__launch_bounds__(256, 1)`
- **Hardware LDS Cap:** 65,536 bytes (64 KiB) per CTA
- **OS / Runtime:** Ubuntu 24.04.5 LTS, ROCm 10.2
- **Namespace:** `strata::r24::gpu_mcu`

## 1. Compact LDS Arena Layout (`FsmLdsArena`)

All structures in `FsmLdsArena` enforce `alignas(16)` and compile-time `static_assert` checks against both the 64 KiB RDNA3 hardware limit (`kRdna3MaxLdsBytes = 65536`) and the 32 KiB core FSM target (`kCoreFsmLdsTargetBytes = 32768`), reserving over 50 KiB of per-CTA LDS headroom for cooperative In-WGP tasks.

| Component | Element Size | Count | Total Bytes | Alignment | Purpose |
|---|---:|---:|---:|---:|---|
| `FsmConfig` | 128 B | 1 | 128 B | 16 B | Queue doorbells/bases, layer/node counts, timeouts, spin limit |
| `FsmRunContext` | 96 B | 1 | 96 B | 16 B | Active epoch, layer/node PC, loop counter, fault & telemetry state |
| `WgpMailbox` | 320 B | 1 | 320 B | 16 B | 8-wave Wave32 ack/status, signal shadows, top-k router & steering mailbox |
| `PlanNode` | 32 B | 64 | 2,048 B | 16 B | Compact FSM instruction graph nodes |
| `KernargSource` | 32 B | 64 | 2,048 B | 16 B | Base pointer, per-layer stride, patch metadata, dynamic override |
| `VariantEntry` | 32 B | 32 | 1,024 B | 16 B | Kernel object descriptors, grid/workgroup dims, LDS/private sizes |
| `RetainedPacket` | 64 B | 32 | 2,048 B | 16 B | 64-byte HSA AQL dispatch / barrier-AND packet templates |
| `LayerScheduleEntry` | 32 B | 64 | 2,048 B | 16 B | Multi-layer schedule table supporting 40-layer single-epoch execution |
| `scratch` | 1 B | 4,096 | 4,096 B | 16 B | Scratchpad for In-WGP router, HC4 combine, spec & monitor staging |
| **Total `FsmLdsArena`** | — | — | **13,856 B (13.53 KiB)** | **16 B** | **51,680 B (50.47 KiB) headroom under 64 KiB cap** |

## 2. Node Instruction Set Flags

| Flag | Bit | Behavior |
|---|---:|---|
| `kNodeDispatch` | `1 << 0` | Materializes `RetainedPacket` + `VariantEntry` + strided `KernargSource` and submits to worker queue |
| `kNodeWait` | `1 << 1` | Waits on completion signal using 3-stage backoff policy |
| `kNodeWaitChain` | `1 << 2` | Waits on chained dispatch completion with periodic `stop_requested` polling |
| `kNodeChainCapable` | `1 << 3` | Marks dispatch eligible for device-side chaining without host round-trip |
| `kNodeForceBarrier` | `1 << 4` | Issues barrier-AND / workgroup synchronization point |
| `kNodeDynamicMoE` | `1 << 5` | Selects active expert variant mask dynamically |
| `kNodeInWgpRouter` | `1 << 6` | Executes cooperative In-WGP top-k routing using `WgpMailbox` |
| `kNodeInWgpCombineHc4` | `1 << 7` | Executes In-WGP HC4 combine using LDS `scratch` |
| `kNodeInWgpSpecAccept` | `1 << 8` | Records speculative decoding token verification/acceptance |
| `kNodeInWgpSpecDraft` | `1 << 9` | Executes speculative decoding draft step |
| `kNodeInWgpMonitorSteer` | `1 << 10` | Updates runtime monitor/steering state in `WgpMailbox` |
| `kNodeLoopBranch` | `1 << 11` | Conditional intra-layer branch to `branch_target` bounded by `aux_param0` |
| `kNodeEnd` | `1 << 12` | Terminates current layer node sequence |

## 3. Multi-Layer Single-Epoch Execution

`LayerScheduleEntry[64]` stores per-layer node slices (`start_node`, `node_count`), KV cache slot index, MoE routing mask, weight base, and `layer_kernarg_delta`. During a single `run_epoch()` call, `execute_epoch_in_lds()` iterates across all `config.num_layers` (default `40`) layers in LDS, patching each dispatched packet's `kernarg_address` as:

```
kernarg_address = dynamic_override_ptr != 0
    ? dynamic_override_ptr
    : base_ptr + layer_idx * layer_stride_bytes + layer_kernarg_delta
```

This eliminates host round-trips across all 40 transformer layers while maintaining deterministic per-layer addressing.

## 4. 3-Stage `WaitChain` Backoff Policy

`execute_wait_chain_backoff()` and `device_wait_chain_sleep()` enforce the RDNA3 power- and fabric-friendly 3-stage backoff schedule:

- `spins < 32` → `s_sleep(2)` (`__builtin_amdgcn_s_sleep(2)`)
- `32 <= spins < 128` → `s_sleep(16)` (`__builtin_amdgcn_s_sleep(16)`)
- `spins >= 128` → `s_sleep(127)` (`__builtin_amdgcn_s_sleep(127)`)
- Every `4,096` spins (`kWaitStopPollIntervalSpins`), polls `control->stop_requested` with acquire semantics and exits cleanly with `WaitChainOutcome::kStopRequested` if asserted.
- If `spins` reaches `config.spin_limit`, faults deterministically with `FsmFaultCode::kWaitChainSpinLimit`.

## 5. Strict Lifecycle & Multi-Tier Quarantine Contract

`MicroFsmController` governs the resident kernel lifecycle via `FsmControlBlock`:

1. **`start()`**:
   - Sets `started = 2 (kLaunchPending)`, resets `stop_requested = 0` and `fault_code = 0`, and launches the 1-CTA × 256 resident FSM.
   - Polls for device `started == 1 (kRunning)` within `boot_timeout_ms` (default **2,000 ms**).
   - On timeout: sets `poisoned = true` and returns `LifecycleStatus::kBootTimeout`.
2. **`run_epoch(ExecMode)`**:
   - Rejects execution if `poisoned == true` or `started != 1`.
   - Advances `epoch` via `next_nonzero_epoch()` (strictly non-zero 32-bit unsigned, wrapping `UINT32_MAX -> 1`).
   - Monitors `completed_epoch == epoch` or `fault_code != 0` within `exec_timeout_ms` (**10,000 ms** for `ExecMode::kMtp`, **15,000 ms** for `ExecMode::kBatch`).
   - On timeout: marks `poisoned = true` and returns `LifecycleStatus::kExecTimeout`.
3. **`stop()`**:
   - Sets `stop_requested = 1` (release) and rings the stop doorbell if provided.
   - Waits for `started == 0 (kStopped)` for **5,000 ms**; if unconfirmed, re-asserts `stop_requested = 1` and retries for an additional **5,000 ms**.
   - Once `started == 0` is confirmed, runs `drain_after_producer_stop()` (barrier-AND drain on both `control_queue` and `worker_queue`).
   - If stop times out or drain fails: marks `poisoned = true` and skips unsafe teardown.
4. **Multi-Tier `shutdown()` & RAII Destructor Guard**:
   - **Clean Release (`QuarantineStatus::kReleasedClean`)**: Only when `!poisoned && started == 0 && drain_completed`, frees worker/control queues, code object, and VRAM arena.
   - **Poisoned Quarantine (`QuarantineStatus::kRetainedPoisoned`)**: If stop is unconfirmed (`poisoned == true`, `started != 0`, or `!drain_completed`), **refuses** to free VRAM arenas, queues, or code objects to prevent GPU page faults / PCIe hangs on `gfx1101`. `~MicroFsmController()` invokes `shutdown()` automatically.

## 6. Hard Invariants & Verification

- `alignas(16)` enforced via `static_assert` on all LDS, packet, schedule, and control structures.
- **Zero** `static const ... std::getenv`, **zero** raw `atoi(getenv)`, and **zero** DPP `bound_ctrl=false`.
- Verified with `g++ -std=c++20 -O2 -Wall -Wextra` (0 warnings, all 6 test suites PASS):
  1. 64 KiB LDS budget & 16-byte alignment assertions
  2. 3-stage `WaitChain` backoff & 4,096-spin periodic `stop_requested` polling
  3. Normal boot → multi-epoch (MTP & Batch) → stop → drain → clean free
  4. Boot timeout quarantine (verified 0 frees, 0 drains)
  5. Run fault → unconfirmed stop (primary + retry) → quarantine (verified 0 frees)
  6. 40-layer single-epoch schedule execution exercising all 13 node flags
