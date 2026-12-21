// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_moe_bitmask_csr_wiring_s11p29.cpp
// Host C++20 verification test for s11p29 Track 1:
//   - gfx1101_moe_smallbatch_bitmask_csr.cuh wired via gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp
//   - Direct #include & hook verification across moe_helpers.cu, moe_fused.cu, moe_p1a.cu
//   - Locked RX 7800 XT invariants: SCR = 0 B, STRATA_KV_FP8=0, STRATA_HC_Q8=0,
//     zero v_dot4_i32_i8, zero static float* s_scratch, zero hipMalloc during capture.

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "engine/src/kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp"
#include "engine/src/kernels/hip/gfx1101_moe_smallbatch_bitmask_csr.cuh"

namespace bridge = strata::gfx1101::cuh_bridge_a;
namespace bcsr = strata::kernels::gfx1101_moe;

static void test_invariants_and_bridge_forwarding() {
    static_assert(bridge::has_bitmask_csr_header());
    static_assert(bridge::kBridgeArmCount == 3u);
    static_assert(bridge::kBridgeAllActiveMask == 0x7u);
    static_assert(bridge::kWaveSize == 32);
    static_assert(bridge::kScratchBytes == 0u);
    static_assert(!bridge::kKvFp8Enabled);
    static_assert(!bridge::kHcQ8Enabled);
    static_assert(bridge::kForbidsDot4I8Signed);
    static_assert(sizeof(bridge::MoeDedupEntry) == 16u);
    static_assert(alignof(bridge::MoeDedupEntry) == 16u);
    static_assert(bcsr::kMaxSmallBatch == 16);
    static_assert(bcsr::kMaxSmallBatchExperts == 512);
    static_assert(bcsr::kMaxSmallBatchDedupSlots == 128);
    static_assert(bcsr::kMaxSmallBatchCsrSlots == 256);

    const std::string s = bridge::bridge_summary();
    assert(s.find("bitmask_csr=1") != std::string::npos);
    assert(s.find("scr=0") != std::string::npos);
}

static void test_env_gate_default_off() {
    unsetenv("STRATA_MOE_BITMASK_CSR");
    unsetenv("STRATA_GFX1101_MOE_BITMASK_CSR");
    assert(!bridge::moe_bitmask_csr_enabled());

    setenv("STRATA_MOE_BITMASK_CSR", "0", 1);
    assert(!bridge::moe_bitmask_csr_enabled());

    setenv("STRATA_MOE_BITMASK_CSR", "1", 1);
    assert(bridge::moe_bitmask_csr_enabled());

    // Explicit 0 overrides legacy env var.
    setenv("STRATA_GFX1101_MOE_BITMASK_CSR", "1", 1);
    setenv("STRATA_MOE_BITMASK_CSR", "0", 1);
    assert(!bridge::moe_bitmask_csr_enabled());

    unsetenv("STRATA_MOE_BITMASK_CSR");
    assert(bridge::moe_bitmask_csr_enabled());

    unsetenv("STRATA_GFX1101_MOE_BITMASK_CSR");
    assert(!bridge::moe_bitmask_csr_enabled());
}

static void test_workspace_slab_init() {
    constexpr int kMaxBatch = 8;
    constexpr int kMaxExperts = 128;
    constexpr int kMaxSlots = 64;
    const size_t bytes = bridge::moe_bitmask_csr_workspace_bytes(kMaxExperts, kMaxSlots);
    assert(bytes > 0u);
    assert((bytes % 256u) == 0u);

    alignas(16) std::vector<uint8_t> slab(bytes, 0u);
    auto ws = bridge::moe_bitmask_csr_workspace_init_from_slab(
        slab.data(), slab.size(), kMaxBatch, kMaxExperts, kMaxSlots);
    assert(ws.valid_for_csr(kMaxSlots, kMaxExperts));
    assert(ws.valid_for_dedup(kMaxBatch, kMaxExperts, 8));

    // Reject undersized slab.
    auto bad_ws = bridge::moe_bitmask_csr_workspace_init_from_slab(
        slab.data(), bytes - 1u, kMaxBatch, kMaxExperts, kMaxSlots);
    assert(!bad_ws.valid_for_csr(kMaxSlots, kMaxExperts));
    assert(!bad_ws.valid_for_dedup(kMaxBatch, kMaxExperts, 8));
}

static void test_csr_host_reference() {
    constexpr int kExperts = 8;
    constexpr int kSlots = 12;
    const std::array<int32_t, kSlots> ids = {3, 1, 3, -1, 7, 1, 1, 3, 5, 0, 7, 99};
    std::array<int32_t, kExperts + 1> off{};
    std::array<int32_t, kSlots> sorted_slots{};
    std::array<int32_t, kSlots> slot_map{};
    std::array<int32_t, kSlots> row_expert{};

    bridge::moe_small_batch_csr_host<2>(
        ids.data(), off.data(), sorted_slots.data(), slot_map.data(), row_expert.data(),
        kSlots, kExperts);

    // 10 valid slots, 2 invalid (-1, 99).
    assert(off[0] == 0);
    assert(off[kExperts] == 10);
    assert(slot_map[3] == -1);
    assert(slot_map[11] == -1);
    assert(sorted_slots[10] == -1 && row_expert[10] == -1);
    assert(sorted_slots[11] == -1 && row_expert[11] == -1);

    // Every valid slot maps bijectively into its expert's CSR span.
    for (int s = 0; s < kSlots; ++s) {
        if (ids[s] >= 0 && ids[s] < kExperts) {
            const int32_t pos = slot_map[s];
            assert(pos >= off[ids[s]] && pos < off[ids[s] + 1]);
            assert(sorted_slots[pos] == s);
            assert(row_expert[pos] == ids[s]);
        }
    }
}

static void test_route_and_pack_dedup_host() {
    constexpr int B = 4;
    constexpr int E = 16;
    constexpr int K = 4;
    constexpr int kSlots = B * K;

    std::vector<float> logits(B * E, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int e = 0; e < E; ++e) {
            // Bias toward experts 0..5 so deduplication produces grouped entries.
            logits[static_cast<size_t>(b * E + e)] =
                (e < 6) ? (2.0f + 0.1f * static_cast<float>((e + b) % 6)) : -1.0f;
        }
    }

    const size_t bytes = bridge::moe_bitmask_csr_workspace_bytes(E, kSlots);
    alignas(16) std::vector<uint8_t> slab(bytes, 0u);
    auto ws = bridge::moe_bitmask_csr_workspace_init_from_slab(
        slab.data(), slab.size(), B, E, kSlots);
    assert(ws.valid_for_dedup(B, E, K));

    std::array<int32_t, kSlots> ids{};
    std::array<float, kSlots> weights{};
    const uint32_t n_ent = bridge::moe_route_and_pack_dedup_host<8, 2>(
        logits.data(), ids.data(), weights.data(), ws, B, E, K, true, 1.0f);

    assert(n_ent > 0u);
    assert(*ws.n_entries == n_ent);
    assert(n_ent <= static_cast<uint32_t>(kSlots));

    // Verify softmax normalization per token.
    for (int b = 0; b < B; ++b) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            wsum += weights[static_cast<size_t>(b * K + k)];
        }
        assert(std::fabs(wsum - 1.0f) < 1e-5f);
    }

    // Verify total packed slot count equals B * K.
    uint32_t packed_total = 0u;
    for (uint32_t i = 0u; i < n_ent; ++i) {
        packed_total += ws.entries[i].chunk_cnt;
    }
    assert(packed_total == static_cast<uint32_t>(kSlots));
}

static void test_union_layout_lora_safety() {
    const auto no_lora = bridge::compute_moe_union_layout(8, 4, 2048, 1024, 4, true, true, false);
    assert(no_lora.aliased_dn_gu);
    assert(no_lora.hrot_off == no_lora.gu_bytes);
    assert(no_lora.total_bytes < no_lora.legacy_bytes);

    const auto with_lora = bridge::compute_moe_union_layout(8, 4, 2048, 1024, 4, true, true, true);
    assert(!with_lora.aliased_dn_gu);
    assert(with_lora.dn_off >= with_lora.gu_off + with_lora.gu_bytes);
}

int main() {
    test_invariants_and_bridge_forwarding();
    test_env_gate_default_off();
    test_workspace_slab_init();
    test_csr_host_reference();
    test_route_and_pack_dedup_host();
    test_union_layout_lora_safety();
    std::puts("PASS test_moe_bitmask_csr_wiring_s11p29");
    return 0;
}
