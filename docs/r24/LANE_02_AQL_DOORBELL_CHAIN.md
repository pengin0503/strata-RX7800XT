# R24 GPU-MCU Lane 02: AQL Packet Publication, Doorbell Controller & Dual-Lane Chain Counter

- **Target**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, Wave32)
- **Platform**: Ubuntu 24.04.5 LTS, ROCm 10.2
- **Namespace**: `strata::r24::gpu_mcu`
- **Header**: `engine/gpu_mcu/r24_aql_doorbell_chain.hpp`
- **Verification**: `tests/r24_aql_doorbell_chain_test.cpp`

## 1. Architecture Overview

Lane 02 implements the clean-room, header-only C++20 AQL dispatch publication path, hardware doorbell controller, kernarg slot layout contract, dual-lane chain counter synchronization, and wraparound-safe epoch arithmetic for the R24 GPU-MCU runtime.

### Device (`gfx1101`) vs. Host Primitives

Under `#ifdef __HIPCC__` (device compile), `strata::r24::gpu_mcu::primitives` lowers directly to RDNA3 ISA / Clang scoped atomics:
- `__scoped_atomic_store_n` / `__scoped_atomic_load_n` with `__MEMORY_SCOPE_SYSTEM`
- `__builtin_amdgcn_s_sleep` for bounded spin-wait backoff
- `s_waitcnt vmcnt(0) lgkmcnt(0)` before system-visible completion and doorbell stores
- `buffer_gl0_inv` before polling consumer `read_index` or chain completion counters

On host builds, the same API maps to C++20 `std::atomic_ref` with explicit memory ordering (`relaxed`, `acquire`, `release`), `std::atomic_thread_fence`, and a deterministic sleep counter for unit testing.

## 2. 64-Byte AQL Dispatch Packet & Two-Phase Publication

`AqlDispatchPacket` is strictly `alignas(64)` and `sizeof == 64` (verified via `static_assert` on size, alignment, standard layout, trivial copyability, and field offsets). `RetainedPacket<KernargTag>` caches pre-encoded dispatch templates (defaulting to Wave32 `workgroup_size_x = 32`) and emits packets using the HSA two-phase publication protocol:

1. **Phase 1 (Invalidate)**: Store `kAqlInvalidDw0 (1u)` with `relaxed` ordering to `slot->dw0`.
2. **Phase 2 (Populate)**: Write offsets `4..63` (`workgroup_size_*`, `grid_size_*`, `private_segment_size`, `group_segment_size`, `kernel_object`, `kernarg_address`, `completion_signal`).
3. **Phase 3 (Commit)**: Store `final_dw0` (packed packet type, barrier bit, acquire/release fence scope, and `setup` dimensions) with `release` ordering to `slot->dw0`, then advance `write_index` with `release` ordering.

## 3. Kernarg Slot Layout Contract & `McuChainRec`

Every kernarg slot enforces a fixed 416-byte minimum stride (`kMinKernargSlotStride = 416`, 16-byte aligned):

| Byte Range | Region | Alignment | Size |
| :--- | :--- | :--- | :--- |
| `[0, explicit_size)` | Explicit kernel arguments | 16 B base | Variable |
| `[hidden_offset, hidden_offset + 24)` | `HiddenKernargBlock` | 8 B | 24 B |
| `[launch_meta_offset, launch_meta_offset + 16)` | `LaunchMetaBlock` | 16 B | 16 B |
| `[0, 384)` | Combined payload limit (`<= 384 B`) | — | `<= 384 B` |
| `[384, 416)` | `McuChainRec` (trailing chain metadata) | 16 B | 32 B |

`McuChainRec` (`alignas(16)`, `sizeof == 32`) carries:
- `magic = 0x5354524143484E31ULL` (`"STRACHN1"`)
- `target` (64-bit chain counter target value)
- `ctr_ptr` (64-bit address of Lane 0 or Lane 1 completion counter)
- `xor_checksum = magic ^ target ^ ctr_ptr`

`DualLaneChainBank` allocates two cache-line-isolated (`alignas(64)`) counter slots (`ChainLane::Lane0`, `ChainLane::Lane1`) so independent command chains never false-share or block each other. `execute_epilogue_from_slot` validates `magic`, non-null `ctr_ptr`, and `xor_checksum` before publishing `target`; any corruption is rejected without modifying the counter.

## 4. Hardware Doorbell Controller

`AqlDoorbellQueue` manages a power-of-two AQL ring buffer with `cached_read_index` and bounded spin reservation (`max_spins`):
- **`DoorbellMode::PerPacket`**: Rings the hardware doorbell after every published packet.
- **`DoorbellMode::Coalesce`**: Suppresses doorbell writes until `coalesce_batch` (default `8`) packets accumulate, ringing once per batch plus on explicit `flush_doorbell()` for tail packets.
- **`DoorbellMode::FirstOnly`**: Rings the doorbell once on the first packet of a burst and suppresses subsequent rings until `reset_first_only_state()` or `flush_doorbell()`.

## 5. Wraparound-Safe Counter & Epoch Arithmetic

- **64-bit Chain Counter Pending Check**: `((completed - target) >> 63u) != 0u` (modular half-space `< 2^63`).
- **32-bit Host-FSM Epoch**: Wraps `UINT32_MAX -> 1u`, skipping `0u` (`1..UINT32_MAX`), with modular non-zero half-space pending comparison.
- **32-bit & 64-bit Barrier Epochs**: Half-space comparisons `((a - b) >> 31u) != 0u` and `((a - b) >> 63u) != 0u`.

## 6. Hard Invariants Compliance

- All packet, counter, queue, and chain structures enforce `alignas(16)` or `alignas(64)`.
- Zero `static const ... std::getenv` usage.
- Zero raw `atoi(getenv)` usage.
- Zero DPP `bound_ctrl=false` usage.
