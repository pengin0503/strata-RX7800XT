#include "engine/gpu_mcu/r24_gfx1101_cu_partition.hpp"

#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {

using namespace strata::r24::gpu_mcu;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, std::string_view name) {
  if (cond) {
    ++g_passed;
    std::cout << "[PASS] " << name << "\n";
  } else {
    ++g_failed;
    std::cerr << "[FAIL] " << name << "\n";
  }
}

struct MockBackend {
  using StreamHandle = uint32_t;
  using QueueHandle = uint32_t;

  uint32_t next_stream = 1u;
  uint32_t stored_stream_mask = 0u;
  uint32_t forced_readback_override = 0u;
  bool use_readback_override = false;
  bool fail_create = false;
  bool fail_readback = false;
  uint32_t destroyed_count = 0u;
  uint64_t stored_aql_mask = 0ull;

  bool create_stream_with_cu_mask(
      StreamHandle* stream, uint32_t cu_mask_size, const uint32_t* cu_mask) noexcept {
    if (fail_create || cu_mask_size == 0u || cu_mask == nullptr) {
      return false;
    }
    *stream = next_stream++;
    stored_stream_mask = cu_mask[0];
    return true;
  }

  bool get_stream_cu_mask(
      StreamHandle /*stream*/, uint32_t cu_mask_size, uint32_t* cu_mask) noexcept {
    if (fail_readback || cu_mask_size == 0u || cu_mask == nullptr) {
      return false;
    }
    cu_mask[0] = use_readback_override ? forced_readback_override : stored_stream_mask;
    return true;
  }

  void destroy_stream(StreamHandle /*stream*/) noexcept {
    ++destroyed_count;
  }

  bool set_queue_cu_mask(
      QueueHandle /*queue*/, uint32_t num_cu_mask_count, const uint32_t* cu_mask) noexcept {
    if (num_cu_mask_count != kAqlCuMaskWords || cu_mask == nullptr) {
      return false;
    }
    stored_aql_mask = join_aql_cu_mask_u32({cu_mask[0], cu_mask[1]});
    return true;
  }
};

void test_hardware_constants_and_alignment() {
  check(kRequiredWgps == 30u, "kRequiredWgps == 30");
  check(kCusPerWgp == 2u && kTotalCus == 60u, "kCusPerWgp == 2 && kTotalCus == 60");
  check(kSimdsPerWgp == 4u && kWaveSize == 32u && kMaxWavesPerSimd == 16u,
        "SIMD/Wave constants match gfx1101");
  check(kVgprsPerSimd == 1536u && kVgprAllocGranularity == 24u,
        "VGPR constants match gfx1101");
  check(kMaxCtaLdsBytes == 65536u && kWgpLdsBytes == 131072u && kLdsAllocGranularity == 1024u,
        "LDS constants match gfx1101 (64 KiB CTA / 128 KiB WGP)");
  check(alignof(DeviceProps) == 16u && alignof(PartitionConfig) == 16u &&
            alignof(PartitionMasks) == 16u && alignof(KernelResourceSpec) == 16u &&
            alignof(SharedWgpCapacityReport) == 16u && alignof(CuMaskReadbackResult) == 16u &&
            alignof(PartitionRuntimeState) == 16u,
        "All runtime structs enforce alignas(16)");
}

void test_exclusive_and_shared_partitions() {
  const PartitionMasks excl = build_partition_masks(false);
  check(validate_partition_masks(excl) == ValidationStatus::Ok, "Exclusive masks validate cleanly");
  check(excl.hip_control_wgp_mask == 0x00000001u, "Exclusive control HIP mask == bit 0");
  check(excl.hip_worker_wgp_mask == 0x3FFFFFFEu, "Exclusive worker HIP mask == bits 1..29");
  check((excl.hip_control_wgp_mask & excl.hip_worker_wgp_mask) == 0u,
        "Exclusive HIP masks strictly disjoint");
  check(excl.aql_control_cu_mask == 0x0000000000000003ull, "Exclusive control AQL mask == CU 0..1");
  check(excl.aql_worker_cu_mask == 0x0FFFFFFFFFFFFFFCull, "Exclusive worker AQL mask == CU 2..59");
  check((excl.aql_control_cu_mask & excl.aql_worker_cu_mask) == 0ull,
        "Exclusive AQL masks strictly disjoint");
  check(popcount_u32(excl.hip_worker_wgp_mask) == 29u && popcount_u64(excl.aql_worker_cu_mask) == 58u,
        "Exclusive worker covers 29 WGPs / 58 CUs");

  const PartitionMasks shared = build_partition_masks(true);
  check(validate_partition_masks(shared) == ValidationStatus::Ok, "Shared masks validate cleanly");
  check(shared.hip_control_wgp_mask == 0x00000001u, "Shared control HIP mask == bit 0");
  check(shared.hip_worker_wgp_mask == 0x3FFFFFFFu, "Shared worker HIP mask == bits 0..29");
  check((shared.hip_control_wgp_mask & shared.hip_worker_wgp_mask) == shared.hip_control_wgp_mask,
        "Shared HIP masks enforce inclusion");
  check((shared.aql_control_cu_mask & shared.aql_worker_cu_mask) == shared.aql_control_cu_mask,
        "Shared AQL masks enforce inclusion");
  check(popcount_u32(shared.hip_worker_wgp_mask) == 30u && popcount_u64(shared.aql_worker_cu_mask) == 60u,
        "Shared worker covers 30 WGPs / 60 CUs");

  // Negative checks: broken disjointness & broken inclusion
  PartitionMasks bad_excl = excl;
  bad_excl.hip_worker_wgp_mask = kAllWgpMask;
  bad_excl.aql_worker_cu_mask = kAllCuMask;
  check(validate_partition_masks(bad_excl) == ValidationStatus::DisjointnessViolation,
        "Exclusive mode rejects overlapping control/worker masks");

  PartitionMasks bad_shared = shared;
  bad_shared.hip_worker_wgp_mask = kExclusiveWorkerWgpMask;
  bad_shared.aql_worker_cu_mask = kExclusiveWorkerCuMask;
  check(validate_partition_masks(bad_shared) == ValidationStatus::InclusionViolation,
        "Shared mode rejects non-inclusive worker mask");
}

void test_aql_wgp_pairing_validator() {
  check(aql_cu_mask_is_wgp_paired(0x0000000000000003ull), "CU 0..1 paired (WGP 0)");
  check(aql_cu_mask_is_wgp_paired(kExclusiveWorkerCuMask), "CU 2..59 paired (WGP 1..29)");
  check(aql_cu_mask_is_wgp_paired(kAllCuMask), "CU 0..59 paired (all 30 WGPs)");
  check(!aql_cu_mask_is_wgp_paired(0x0000000000000001ull), "Rejects unpaired CU 0 alone");
  check(!aql_cu_mask_is_wgp_paired(0x0000000000000002ull), "Rejects unpaired CU 1 alone");
  check(!aql_cu_mask_is_wgp_paired(0x0FFFFFFFFFFFFFFEull), "Rejects WGP 0 missing CU 0");
  check(!aql_cu_mask_is_wgp_paired(0x3000000000000003ull), "Rejects out-of-range CU bits >= 60");

  const auto roundtrip = aql_cu_mask_to_wgp_mask(wgp_mask_to_aql_cu_mask(0x2A555555u));
  check(roundtrip.has_value() && *roundtrip == 0x2A555555u, "WGP <-> AQL CU mask roundtrip");
  check(!aql_cu_mask_to_wgp_mask(0x0000000000000005ull).has_value(),
        "aql_cu_mask_to_wgp_mask returns nullopt on unpaired mask");
}

void test_device_property_validator() {
  const DeviceProps canonical = make_canonical_gfx1101_props();
  check(validate_gfx1101_device(canonical) == ValidationStatus::Ok,
        "Canonical gfx1101 device accepted");

  DeviceProps with_features = canonical;
  with_features.set_arch_name("gfx1101:sramecc-:xnack-");
  check(validate_gfx1101_device(with_features) == ValidationStatus::Ok,
        "gfx1101 with target feature suffix accepted");

  DeviceProps wrong_wgp = canonical;
  wrong_wgp.wgp_count = 48u;  // e.g., gfx1100 RX 7900 XTX
  wrong_wgp.cu_count = 96u;
  check(validate_gfx1101_device(wrong_wgp) == ValidationStatus::InvalidWgpCount,
        "Rejects non-30-WGP device");

  DeviceProps wrong_wave = canonical;
  wrong_wave.wave_size = 64u;
  check(validate_gfx1101_device(wrong_wave) == ValidationStatus::InvalidWaveSize,
        "Rejects Wave64 device");

  DeviceProps wrong_arch = canonical;
  wrong_arch.set_arch_name("gfx1100");
  check(validate_gfx1101_device(wrong_arch) == ValidationStatus::UnsupportedArch,
        "Rejects non-gfx1101 arch");
}

void test_shared_wgp_occupancy_gate() {
  const KernelResourceSpec ctrl = default_control_kernel_spec();  // 32t, 48 VGPR, 4 KiB LDS

  // Case A: Balanced 128-thread, 96-VGPR, 16 KiB LDS worker
  // Exclusive WGP: waves=16 blocks, LDS=128/16=8 blocks -> 8 blocks/WGP
  // Shared WGP 0: rem LDS=124 KiB -> 124/16=7 blocks; rem VGPRs=1488 -> 15 waves/SIMD -> 15 blocks -> 7 blocks
  // Total coop = 29*8 + 7 = 239 >= 120
  const KernelResourceSpec balanced{128u, 96u, 16384u, 0u};
  const SharedWgpCapacityReport rep_a =
      compute_shared_wgp_capacity(balanced, ctrl, WorkloadClass::StrictCoop120, 120u);
  check(rep_a.status == ValidationStatus::Ok &&
            rep_a.exclusive_blocks_per_wgp == 8u &&
            rep_a.shared_blocks_wgp0 == 7u &&
            rep_a.total_coop_capacity == 239u &&
            rep_a.wgp0_total_lds_bytes == (4096u + 7u * 16384u) &&
            rep_a.decision == FallbackDecision::UseSharedWgp0,
        "Balanced worker: 8 excl/WGP, 7 shared/WGP0, 239 total coop -> UseSharedWgp0");

  // Case B: Heavy 128-thread, 192-VGPR, 32 KiB LDS worker
  // Exclusive WGP: LDS=128/32=4 blocks -> 29*4 = 116
  // Shared WGP 0: rem LDS=124 KiB -> 124/32=3 blocks -> total_coop = 119 < 120!
  // StrictCoop120 MUST refuse; BatchDecode allows UseSharedWgp0 (since shared_blocks_wgp0=3 > 0).
  const KernelResourceSpec heavy_32k{128u, 192u, 32768u, 0u};
  const SharedWgpCapacityReport rep_b_strict =
      compute_shared_wgp_capacity(heavy_32k, ctrl, WorkloadClass::StrictCoop120, 120u);
  check(rep_b_strict.exclusive_blocks_per_wgp == 4u &&
            rep_b_strict.shared_blocks_wgp0 == 3u &&
            rep_b_strict.total_coop_capacity == 119u &&
            rep_b_strict.status == ValidationStatus::InsufficientCoopCapacity &&
            rep_b_strict.decision == FallbackDecision::RefuseLaunch,
        "Heavy 32 KiB LDS worker: 119 < 120 coop CTAs -> StrictCoop120 refuses");

  // Case C: Per-CTA 64 KiB LDS worker + 4 KiB control LDS on WGP 0
  // Exclusive WGP: 128/64 = 2 blocks; Shared WGP 0: (128-4)/64 = 1 block
  // Now test 64 KiB worker + 64 KiB control -> rem LDS = 64 KiB -> 1 block (total 128 KiB <= 128 KiB)
  // Test 64 KiB worker + 65 KiB (illegal) -> CtaLdsCapExceeded!
  const KernelResourceSpec illegal_lds{128u, 64u, 65537u, 0u};
  const SharedWgpCapacityReport rep_c =
      compute_shared_wgp_capacity(illegal_lds, ctrl, WorkloadClass::BatchDecode, 120u);
  check(rep_c.status == ValidationStatus::CtaLdsCapExceeded &&
            !rep_c.cta_lds_cap_ok &&
            rep_c.decision == FallbackDecision::RefuseLaunch,
        "Rejects >64 KiB per-CTA LDS worker");

  // Case D: Batch Decode automatic fallback to Exclusive 29 WGP when WGP 0 cannot fit any worker block
  // Control uses 64 KiB LDS + 1440 VGPRs (e.g., 15 waves * 96 VGPR), leaving 96 VGPRs/SIMD.
  // Worker needs 120 VGPRs (granularity 24) -> fits on exclusive WGPs, 0 blocks on WGP 0!
  const KernelResourceSpec heavy_ctrl{32u, 1440u, 4096u, 0u};
  const KernelResourceSpec vgpr_worker{128u, 120u, 8192u, 0u};
  const SharedWgpCapacityReport rep_d =
      compute_shared_wgp_capacity(vgpr_worker, heavy_ctrl, WorkloadClass::BatchDecode, 120u);
  check(rep_d.status == ValidationStatus::Ok &&
            rep_d.exclusive_blocks_per_wgp > 0u &&
            rep_d.shared_blocks_wgp0 == 0u &&
            rep_d.decision == FallbackDecision::FallbackToExclusive29Wgp,
        "BatchDecode auto-falls back to Exclusive 29 WGP when WGP 0 has 0 shared slots");
}

void test_default_off_opt_in_and_planner() {
  const DeviceProps dev = make_canonical_gfx1101_props();
  const KernelResourceSpec worker{128u, 96u, 16384u, 0u};

  PartitionConfig default_cfg{};
  check(!default_cfg.enable_gpu_mcu && !default_cfg.shared_wgp, "PartitionConfig defaults to OFF");

  const PartitionRuntimeState disabled = plan_partition(dev, default_cfg, worker);
  check(disabled.status == ValidationStatus::DisabledByDefault,
        "Planner respects default-OFF opt-in");

  PartitionConfig enabled_excl = default_cfg;
  enabled_excl.enable_gpu_mcu = true;
  enabled_excl.shared_wgp = false;
  const PartitionRuntimeState st_excl = plan_partition(dev, enabled_excl, worker);
  check(st_excl.status == ValidationStatus::Ok &&
            !st_excl.masks.shared_wgp &&
            st_excl.capacity.decision == FallbackDecision::UseExclusive29Wgp,
        "Planner produces valid Exclusive 29-WGP state when opted in");

  check(!parse_opt_in_bool(""), "Empty opt-in string parses false");
  check(!parse_opt_in_bool("0") && !parse_opt_in_bool("false"), "0/false parse false");
  check(parse_opt_in_bool("1") && parse_opt_in_bool("true"), "1/true parse true");
  check(parse_opt_in_u32("120", 60u) == 120u && parse_opt_in_u32("abc", 60u) == 60u,
        "Safe u32 parser handles valid and malformed inputs without atoi");
}

void test_hip_readback_and_aql_backend_hooks() {
  MockBackend backend{};
  MockBackend::StreamHandle stream = 0u;
  CuMaskReadbackResult rb{};

  const ValidationStatus ok = create_and_verify_stream_with_backend(
      backend, kExclusiveWorkerWgpMask, &stream, &rb);
  check(ok == ValidationStatus::Ok && rb.status == ValidationStatus::Ok &&
            rb.readback_wgp_mask == kExclusiveWorkerWgpMask && backend.destroyed_count == 0u,
        "HIP stream creation + exact readback match succeeds");

  // Simulate driver returning mismatched CU mask -> must detect & destroy stream
  backend.use_readback_override = true;
  backend.forced_readback_override = kAllWgpMask;
  const ValidationStatus mismatch = create_and_verify_stream_with_backend(
      backend, kExclusiveWorkerWgpMask, &stream, &rb);
  check(mismatch == ValidationStatus::ReadbackMismatch && backend.destroyed_count == 1u,
        "HIP readback mismatch detected and stream cleaned up");

  // AQL queue mask hook
  const ValidationStatus aql_ok = apply_aql_cu_mask_with_backend(backend, 1u, kExclusiveWorkerCuMask);
  check(aql_ok == ValidationStatus::Ok && backend.stored_aql_mask == kExclusiveWorkerCuMask,
        "AQL queue CU mask hook accepts valid WGP-paired mask");

  const ValidationStatus aql_bad = apply_aql_cu_mask_with_backend(backend, 1u, 0x0000000000000005ull);
  check(aql_bad == ValidationStatus::UnpairedAqlCuMask,
        "AQL queue CU mask hook rejects unpaired CU mask");
}

}  // namespace

int main() {
  test_hardware_constants_and_alignment();
  test_exclusive_and_shared_partitions();
  test_aql_wgp_pairing_validator();
  test_device_property_validator();
  test_shared_wgp_occupancy_gate();
  test_default_off_opt_in_and_planner();
  test_hip_readback_and_aql_backend_hooks();

  std::cout << "Summary: " << g_passed << " passed, " << g_failed << " failed.\n";
  return (g_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
