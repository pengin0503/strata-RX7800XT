# Lane 01 (Phase 1): gfx1101 CU/WGP Partitioning & Occupancy Gate

- **Target Repository**: `pengin0503/strata-RX7800XT`
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA3, 30 WGP / 60 CU, 4 SIMD/WGP, Wave32, 1,536 VGPR/SIMD, 16 GiB GDDR6)
- **OS / Runtime**: Ubuntu 24.04.5 LTS, ROCm 10.2
- **Header**: `engine/gpu_mcu/r24_gfx1101_cu_partition.hpp` (`namespace strata::r24::gpu_mcu`)
- **Tests**: `tests/r24_gfx1101_cu_partition_test.cpp`

## 1. Hardware Constants (`gfx1101`)

| Constant | Value | Notes |
| --- | --- | --- |
| `kRequiredWgps` | `30` | Workgroup Processors on RX 7800 XT |
| `kCusPerWgp` | `2` | Adjacent CU pair per WGP |
| `kTotalCus` | `60` | Total Compute Units (`30 * 2`) |
| `kSimdsPerWgp` | `4` | 4 SIMD32 units per WGP (120 total SIMDs) |
| `kWaveSize` | `32` | Native RDNA3 Wave32 |
| `kMaxWavesPerSimd` | `16` | 64 max resident waves per WGP |
| `kVgprsPerSimd` | `1536` | Physical VGPRs per SIMD |
| `kVgprAllocGranularity` | `24` | gfx1101 VGPR allocation step |
| `kMaxCtaLdsBytes` | `65536` | 64 KiB RDNA3 per-CTA LDS cap |
| `kWgpLdsBytes` | `131072` | 128 KiB per-WGP total LDS |
| `kLdsAllocGranularity` | `1024` | 1 KiB LDS allocation granularity |
| `kStrictCoopCtaTarget` | `120` | 30 WGP * 4 SIMD/WGP strict coop grid |

## 2. Partition Modes

1. **Exclusive 1-WGP Isolation (`shared_wgp = false`)**:
   - **Control**: WGP 0 — HIP bit `0` (`0x00000001u`), HSA/AQL CU `0..1` (`0x0000000000000003ull`).
   - **Worker**: WGP `1..29` — HIP bits `1..29` (`0x3FFFFFFEu`), HSA/AQL CU `2..59` (`0x0FFFFFFFFFFFFFFCull`).
   - **Invariant**: Strict disjointness `(control & worker) == 0` on both HIP WGP and AQL CU masks.
2. **Shared WGP 0 (`shared_wgp = true`)**:
   - **Control**: WGP 0 — HIP bit `0` (`0x00000001u`), HSA/AQL CU `0..1` (`0x0000000000000003ull`).
   - **Worker**: WGP `0..29` — HIP bits `0..29` (`0x3FFFFFFFu`), HSA/AQL CU `0..59` (`0x0FFFFFFFFFFFFFFFull`).
   - **Invariant**: Strict inclusion `(control & worker) == control` on both HIP WGP and AQL CU masks.

## 3. Strict Validators & Runtime Hooks

- `aql_cu_mask_is_wgp_paired(uint64_t cu_mask)`: Rejects any mask with out-of-range bits (`>= 60`) or any WGP where only one of the two adjacent CUs (`2*w`, `2*w+1`) is enabled.
- `verify_hip_cu_mask_readback(...)`: Enforces exact equality between requested and `hipExtStreamGetCUMask` readback words and requires zero bits in upper words. On mismatch, the stream is immediately destroyed.
- `validate_gfx1101_device(const DeviceProps&)`: Cleanly rejects non-`gfx1101`, non-30-WGP, non-60-CU, non-Wave32, or mismatched LDS/VGPR devices.
- `#ifdef __HIPCC__` provides `HipRuntimeBackend` calling `hipExtStreamCreateWithCUMask`, `hipExtStreamGetCUMask`, and `hsa_amd_queue_cu_set_mask` (when `<hsa/hsa_ext_amd.h>` is present), while `create_and_verify_stream_with_backend` and `apply_aql_cu_mask_with_backend` allow full CPU unit testing via mock backends.

## 4. Conservative Shared-WGP Deadlock-Free Occupancy Gate

`compute_shared_wgp_capacity(worker_spec, control_spec, workload, required_coop_ctas)` computes:

- `exclusive_blocks_per_wgp`: Bounded by `kMaxWavesPerSimd`, `kVgprsPerSimd` (granularity 24), `kWgpLdsBytes` (granularity 1024), and `kMaxCtasPerWgp` (32), after enforcing `lds_bytes_per_block <= 65536` (64 KiB per-CTA cap).
- `shared_blocks_wgp0`: Conservatively subtracts the control CTA's worst-case per-SIMD wave and VGPR footprint from every SIMD on WGP 0 and reserves `control_lds_alloc` from WGP 0's 128 KiB LDS, guaranteeing `control_lds + shared_blocks_wgp0 * worker_lds <= 131072`.
- `total_coop_capacity = 29 * exclusive_blocks_per_wgp + 1 * shared_blocks_wgp0`.
- **Fallback / Refusal Policy**:
  - `WorkloadClass::BatchDecode`: Automatically falls back to `FallbackToExclusive29Wgp` if `shared_blocks_wgp0 == 0` (and refuses only if the worker cannot run even on an exclusive WGP).
  - `WorkloadClass::StrictCoop120`: Refuses launch (`FallbackDecision::RefuseLaunch`, `ValidationStatus::InsufficientCoopCapacity`) whenever `total_coop_capacity < required_coop_ctas` (default 120), preventing cooperative launch deadlocks.

## 5. Hard Invariants Compliance

- `alignas(16)` enforced via `static_assert` on all 7 runtime structs (`DeviceProps`, `PartitionConfig`, `PartitionMasks`, `KernelResourceSpec`, `SharedWgpCapacityReport`, `CuMaskReadbackResult`, `PartitionRuntimeState`).
- **Default-OFF opt-in**: `PartitionConfig::enable_gpu_mcu = false`, `shared_wgp = false`.
- **Zero** `static const ... std::getenv`, **zero** `atoi(getenv(...))` (uses dynamic `std::getenv` + `std::from_chars`), and **zero** DPP `bound_ctrl=false`.
