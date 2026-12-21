// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for engine/src/kernels/hip/swift_hipgraph_contract_w4_gfx1101.hpp.
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/kernels/hip tests/test_swift_hipgraph_contract_w4.cpp -o /tmp/test_w4_t5 && /tmp/test_w4_t5 && rm -f /tmp/test_w4_t5

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "swift_hipgraph_contract_w4_gfx1101.hpp"

namespace w4 = strata::kernels::swift_hipgraph_w4;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Compile-time constexpr verification of Gfx1101KernelContract
constexpr w4::Gfx1101KernelSpec kConstexprPass{
    "swift_moe_dec_w3", 128u, 96u, 0u, 0u, 2u, 4u, 2u, 2u};
static_assert(w4::Gfx1101KernelContract::validate(kConstexprPass).ok(),
              "valid Wave32 kernel must pass constexpr validation");
static_assert(w4::Gfx1101KernelContract::validate(kConstexprPass).vgpr_waves_per_simd == 4u);
static_assert(w4::Gfx1101KernelContract::validate(kConstexprPass).lds_wgs_per_cu == 2u);
static_assert(w4::Gfx1101KernelContract::validate(kConstexprPass).waves_per_wg == 4u);

constexpr w4::Gfx1101KernelSpec kConstexprScrFail{
    "bad_scr", 256u, 256u, 16384u, 64u, 2u, 0u, 0u, 0u};
static_assert(w4::Gfx1101KernelContract::validate(kConstexprScrFail).status ==
              w4::ContractStatus::kScratchSpill);

void test_env_default_and_parsing() {
    unsetenv("STRATA_SWIFT_GRAPH_GUARD_W4");
    check(!w4::swift_graph_guard_w4_enabled(),
          "STRATA_SWIFT_GRAPH_GUARD_W4 unset must default to 0 (false)");

    check(!w4::env_enabled_value(nullptr), "nullptr must be disabled");
    check(!w4::env_enabled_value(""), "empty string must be disabled");
    check(!w4::env_enabled_value("0"), "\"0\" must be disabled");
    check(!w4::env_enabled_value("2"), "\"2\" must be disabled");
    check(!w4::env_enabled_value("10"), "\"10\" must be disabled");
    check(!w4::env_enabled_value("true"), "\"true\" must be disabled");
    check(w4::env_enabled_value("1"), "\"1\" must be enabled");

    setenv("STRATA_SWIFT_GRAPH_GUARD_W4", "1", 1);
    check(w4::swift_graph_guard_w4_enabled(),
          "STRATA_SWIFT_GRAPH_GUARD_W4=1 must enable");
    unsetenv("STRATA_SWIFT_GRAPH_GUARD_W4");

    std::printf("[PASS] env_default_and_parsing\n");
}

void test_slab_alignment_and_12_heterogeneous_buffers() {
    struct BufSpec {
        const char* name;
        std::size_t bytes;
        std::size_t align;
    };

    const std::array<BufSpec, 12> kBuffers = {{
        {"q8_act",         36u,       256u},
        {"router_logits",  1024u,     256u},
        {"moe_ids",        64u,       512u},
        {"moe_weights",    128u,      256u},
        {"gate_tile",      16385u,    256u},
        {"up_tile",        16383u,    1024u},
        {"swiglu_q81",     4608u,     256u},
        {"qsa_partial_m",  17u,       256u},
        {"qsa_partial_l",  33u,       256u},
        {"qsa_partial_o",  32768u,    4096u},
        {"gdn_state_tmp",  12289u,    256u},
        {"lmhead_top_k",   7u,        256u},
    }};

    w4::SwiftGraphSlabPlanner<16> planner;
    std::array<std::size_t, 12> offsets{};
    std::array<std::size_t, 12> indices{};

    for (std::size_t i = 0; i < kBuffers.size(); ++i) {
        const w4::SlabStatus st = planner.reserve(
            kBuffers[i].name, kBuffers[i].bytes, kBuffers[i].align,
            &offsets[i], &indices[i]);
        check(st == w4::SlabStatus::kOk, "reserve must succeed for heterogeneous buffer");
        check(indices[i] == i, "returned region index must match insertion order");
        check((offsets[i] % w4::kMallAlignBytes) == 0u, "offset must be 256B aligned");
        check((offsets[i] % kBuffers[i].align) == 0u, "offset must honor requested alignment");
    }

    // Exact expected total calculation
    std::size_t expected_cursor = 0u;
    for (std::size_t i = 0; i < kBuffers.size(); ++i) {
        const std::size_t mask = kBuffers[i].align - 1u;
        expected_cursor = (expected_cursor + mask) & ~mask;
        check(offsets[i] == expected_cursor, "offset must match deterministic bump formula");
        expected_cursor += kBuffers[i].bytes;
    }
    const std::size_t expected_total = (expected_cursor + 255u) & ~std::size_t{255u};

    std::size_t total_bytes = 0u;
    check(planner.finalize(&total_bytes) == w4::SlabStatus::kOk, "finalize must succeed");
    check(planner.is_finalized(), "planner must report finalized");
    check(total_bytes == expected_total, "finalized total must match exact aligned total");
    check(planner.total_bytes() == expected_total, "total_bytes() must match finalized total");
    check(planner.region_count() == 12u, "region_count must be 12");
    check(planner.verify_disjoint_and_aligned(), "verify_disjoint_and_aligned must pass");

    // Exhaustive pairwise non-overlap check across all 12 buffers
    for (std::size_t i = 0; i < kBuffers.size(); ++i) {
        const std::size_t a0 = offsets[i];
        const std::size_t a1 = a0 + kBuffers[i].bytes;
        check(a1 <= total_bytes, "region end must not exceed total_bytes");
        for (std::size_t j = i + 1u; j < kBuffers.size(); ++j) {
            const std::size_t b0 = offsets[j];
            const std::size_t b1 = b0 + kBuffers[j].bytes;
            const bool disjoint = (a1 <= b0) || (b1 <= a0);
            check(disjoint, "all 12 buffers must be pairwise disjoint");
        }
    }

    // Lookup by name and capture-safe pointer arithmetic
    const w4::SlabRegion* found = planner.find_region("qsa_partial_o");
    check(found != nullptr && found->offset == offsets[9], "find_region must locate qsa_partial_o");
    check(planner.find_region("does_not_exist") == nullptr, "missing region must return nullptr");

    alignas(256) std::array<std::byte, 128u * 1024u> backing{};
    check(total_bytes <= backing.size(), "backing buffer must fit planned slab");
    check(planner.validate_slab(backing.data(), total_bytes) == w4::SlabStatus::kOk,
          "validate_slab must accept properly aligned and sized slab");
    check(planner.validate_slab(nullptr, total_bytes) == w4::SlabStatus::kNullBasePointer,
          "validate_slab must reject null pointer");
    check(planner.validate_slab(backing.data() + 16u, total_bytes) ==
              w4::SlabStatus::kMisalignedBasePointer,
          "validate_slab must reject misaligned base pointer");
    check(planner.validate_slab(backing.data(), total_bytes - 1u) == w4::SlabStatus::kSlabTooSmall,
          "validate_slab must reject undersized slab");

    void* p0 = planner.resolve_ptr(backing.data(), 0u);
    void* p9 = planner.resolve_ptr(backing.data(), 9u);
    check(p0 == backing.data() + offsets[0], "resolve_ptr(0) must match offset 0");
    check(p9 == backing.data() + offsets[9], "resolve_ptr(9) must match offset 9");
    check(planner.resolve_ptr(backing.data(), 12u) == nullptr, "out-of-range index returns null");
    check(planner.resolve_as<uint32_t>(backing.data(), 0u) != nullptr, "resolve_as<uint32_t> fits");
    check(planner.resolve_as<std::array<uint8_t, 64>>(backing.data(), 11u) == nullptr,
          "resolve_as must reject type larger than region");

    std::printf("[PASS] slab_alignment_and_12_heterogeneous_buffers (total=%zu B)\n", total_bytes);
}

void test_slab_capture_guard_and_errors() {
    w4::SwiftGraphSlabPlanner<2> planner;

    // Invalid parameters
    check(planner.reserve("zero", 0u) == w4::SlabStatus::kZeroSize,
          "reserve must reject 0-byte region");
    check(planner.reserve("small_align", 64u, 128u) == w4::SlabStatus::kInvalidAlignment,
          "reserve must reject alignment < 256 B");
    check(planner.reserve("non_pow2", 64u, 384u) == w4::SlabStatus::kInvalidAlignment,
          "reserve must reject non-power-of-two alignment");

    // Capture guard rejection via RAII scope
    {
        w4::SwiftGraphSlabPlanner<2>::ScopedCaptureGuard guard(planner);
        check(planner.is_capture_active(), "capture mode must be active inside guard");
        check(planner.reserve("during_cap", 256u) == w4::SlabStatus::kCaptureActive,
              "reserve must fail during HIP-Graph capture");
        check(planner.finalize() == w4::SlabStatus::kCaptureActive,
              "finalize must fail during HIP-Graph capture");
    }
    check(!planner.is_capture_active(), "capture mode must clear when guard exits");

    // Reserve to capacity, verify overflow & post-finalize guards
    check(planner.reserve("r0", 128u) == w4::SlabStatus::kOk, "r0 reserve must succeed");
    check(planner.reserve("r1", 256u) == w4::SlabStatus::kOk, "r1 reserve must succeed");
    check(planner.reserve("r2", 64u) == w4::SlabStatus::kCapacityExceeded,
          "reserve past MaxRegions must fail");

    alignas(256) std::array<std::byte, 4096u> backing{};
    check(planner.validate_slab(backing.data(), backing.size()) == w4::SlabStatus::kNotFinalized,
          "validate_slab before finalize must fail");
    check(planner.resolve_ptr(backing.data(), 0u) == nullptr,
          "resolve_ptr before finalize must return null");

    check(planner.finalize() == w4::SlabStatus::kOk, "finalize must succeed");
    check(planner.finalize() == w4::SlabStatus::kAlreadyFinalized,
          "double finalize must fail");
    check(planner.reserve("late", 64u) == w4::SlabStatus::kAlreadyFinalized,
          "reserve after finalize must fail");

    // resolve_ptr remains allowed during HIP-Graph capture!
    {
        w4::SwiftGraphSlabPlanner<2>::ScopedCaptureGuard guard(planner);
        check(planner.resolve_ptr(backing.data(), 1u) != nullptr,
              "resolve_ptr must remain usable during HIP-Graph capture");
    }

    // Overflow check
    w4::SwiftGraphSlabPlanner<4> ov;
    check(ov.reserve("huge", static_cast<std::size_t>(-1) - 16u) == w4::SlabStatus::kOk,
          "first huge reserve ok");
    check(ov.reserve("wrap", 1024u) == w4::SlabStatus::kOverflow,
          "overflowing reserve must return kOverflow");

    ov.reset();
    check(ov.region_count() == 0u && ov.total_bytes() == 0u && !ov.is_finalized(),
          "reset must clear planner state");

    std::printf("[PASS] slab_capture_guard_and_errors\n");
}

void test_gfx1101_contract_tiers_and_regressions() {
    // VGPR -> waves/SIMD tier boundaries
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(0u) == 0u, "VGPR=0 invalid");
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(64u) == 4u, "VGPR=64 -> 4+");
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(128u) == 4u, "VGPR=128 -> 4+");
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(129u) == 3u, "VGPR=129 -> 3");
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(176u) == 3u, "VGPR=176 -> 3");
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(177u) == 2u, "VGPR=177 -> 2");
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(256u) == 2u, "VGPR=256 -> 2");
    check(w4::Gfx1101KernelContract::vgpr_to_waves_per_simd(257u) == 0u, "VGPR=257 invalid");

    // LDS -> WG/CU tier boundaries
    check(w4::Gfx1101KernelContract::lds_to_wgs_per_cu(0u) == 2u, "LDS=0 -> 2 WG/CU");
    check(w4::Gfx1101KernelContract::lds_to_wgs_per_cu(32768u) == 2u, "LDS=32768 -> 2 WG/CU");
    check(w4::Gfx1101KernelContract::lds_to_wgs_per_cu(32769u) == 1u, "LDS=32769 -> 1 WG/CU");
    check(w4::Gfx1101KernelContract::lds_to_wgs_per_cu(65536u) == 1u, "LDS=65536 -> 1 WG/CU");
    check(w4::Gfx1101KernelContract::lds_to_wgs_per_cu(65537u) == 0u, "LDS=65537 invalid");

    // Valid Wave 2-4 kernels
    {
        const w4::Gfx1101KernelSpec spec{
            "swiglu_q81_epilogue_w32", 128u, 64u, 0u, 0u, 1u, 4u, 2u, 1u};
        const auto r = w4::Gfx1101KernelContract::validate(spec);
        check(r.ok(), "swiglu_q81_epilogue_w32 must pass");
        check(r.waves_per_wg == 4u, "128 threads -> 4 waves/WG");
        check(r.vgpr_waves_per_simd == 4u, "VGPR=64 -> 4+ waves/SIMD");
        check(r.lds_wgs_per_cu == 2u, "LDS=0 -> 2 WG/CU");
    }
    {
        const w4::Gfx1101KernelSpec spec{
            "qsa_flash_dec_w3", 256u, 160u, 49152u, 0u, 2u, 3u, 1u, 2u};
        const auto r = w4::Gfx1101KernelContract::validate(spec);
        check(r.ok(), "qsa_flash_dec_w3 must pass");
        check(r.waves_per_wg == 8u, "256 threads -> 8 waves/WG");
        check(r.vgpr_waves_per_simd == 3u, "VGPR=160 -> 3 waves/SIMD");
        check(r.lds_wgs_per_cu == 1u, "LDS=48KB -> 1 WG/CU");
    }

    // Rejection cases
    {
        const w4::Gfx1101KernelSpec spec{"bad_block0", 0u, 96u, 0u, 0u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kInvalidBlockX,
              "block_x=0 must fail");
    }
    {
        const w4::Gfx1101KernelSpec spec{"bad_wave64_partial", 48u, 96u, 0u, 0u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kInvalidBlockX,
              "non-Wave32 multiple block_x=48 must fail");
    }
    {
        const w4::Gfx1101KernelSpec spec{"regressed_vgpr256_scr", 256u, 256u, 16384u, 32u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kScratchSpill,
              "VGPR=256 / SCR>0 must fail with kScratchSpill");
    }
    {
        const w4::Gfx1101KernelSpec spec{"vgpr_over", 128u, 300u, 0u, 0u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kVgprExceeded,
              "VGPR=300 must fail with kVgprExceeded");
    }
    {
        const w4::Gfx1101KernelSpec spec{"lds_over", 128u, 96u, 70000u, 0u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kLdsExceeded,
              "LDS=70KB must fail with kLdsExceeded");
    }
    {
        const w4::Gfx1101KernelSpec spec{
            "vgpr_floor_fail", 128u, 200u, 0u, 0u, 2u, 3u, 0u, 0u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kMinWavesPerSimdViolation,
              "VGPR=200 (2 waves/SIMD) with min=3 must fail");
    }
    {
        const w4::Gfx1101KernelSpec spec{
            "lds_floor_fail", 128u, 96u, 40960u, 0u, 2u, 0u, 2u, 0u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kMinWgsPerCuViolation,
              "LDS=40KB (1 WG/CU) with min=2 must fail");
    }
    {
        // Regression guard: 1-wave/row BF16 MMVF must be rejected when min_waves_per_row=2
        const w4::Gfx1101KernelSpec spec{
            "bf16_mmvf_1wave_row_regression", 128u, 96u, 0u, 0u, 1u, 4u, 2u, 2u};
        check(w4::Gfx1101KernelContract::validate(spec).status ==
                  w4::ContractStatus::kInsufficientWavesPerRow,
              "1-wave/row BF16 MMVF regression must be rejected");
    }

    std::printf("[PASS] gfx1101_contract_tiers_and_regressions\n");
}

} // namespace

int main() {
    test_env_default_and_parsing();
    test_slab_alignment_and_12_heterogeneous_buffers();
    test_slab_capture_guard_and_errors();
    test_gfx1101_contract_tiers_and_regressions();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL TESTS PASSED (test_swift_hipgraph_contract_w4)\n");
    return 0;
}
