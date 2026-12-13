// engine/tests/zen5_mall_shadow_cache_test.cpp
//
// Standalone C++20 unit tests for Pack 24 Lane 6 (Original Novel Hybrid #13):
// Zen5-MALL-ShadowCache (Dual-Tier GPU-MALL + Zen 5 L3-Aligned DDR5 Hot-Weight & KV Mirror).

#include "strata/core/zen5_mall_shadow_cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

namespace {

int g_tests_passed = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

bool approx_eq(double a, double b, double eps = 1e-6) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= eps;
}

void test_dynamic_env_toggle() {
    using namespace strata::core;

    // Default OFF when unset.
    set_env_var(kEnvZen5MallShadowCache, nullptr);
    set_env_var(kEnvZen5MallKvFp8, nullptr);
    set_env_var(kEnvZen5MallHcQ8, nullptr);
    CHECK(!zen5_mall_shadow_cache_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kEnvZen5MallShadowCache, "1");
    CHECK(zen5_mall_shadow_cache_enabled());

    // Non-"1" values disable dynamically (proves NEVER static const-cached).
    set_env_var(kEnvZen5MallShadowCache, "0");
    CHECK(!zen5_mall_shadow_cache_enabled());

    set_env_var(kEnvZen5MallShadowCache, "true");
    CHECK(!zen5_mall_shadow_cache_enabled());

    set_env_var(kEnvZen5MallShadowCache, "");
    CHECK(!zen5_mall_shadow_cache_enabled());

    // Re-enable to prove repeated dynamic toggling works.
    set_env_var(kEnvZen5MallShadowCache, "1");
    CHECK(zen5_mall_shadow_cache_enabled());

    // Verify *_if_enabled APIs respect live toggle.
    Zen5MallShadowCache cache;
    ShadowBlockDesc desc{};
    desc.block_id = 101ULL;
    desc.size_bytes = 1ULL << 20;
    desc.initial_tier = ShadowTier::Tier1VramResident;

    set_env_var(kEnvZen5MallShadowCache, "0");
    CHECK(cache.register_block_if_enabled(desc) == ShadowCacheStatus::FeatureDisabled);
    const auto off_step = cache.step_maintenance_if_enabled();
    CHECK(off_step.status == ShadowCacheStatus::FeatureDisabled);
    CHECK(off_step.zero_ssd_pass);

    set_env_var(kEnvZen5MallShadowCache, "1");
    CHECK(cache.register_block_if_enabled(desc) == ShadowCacheStatus::Ok);
    const auto on_step = cache.step_maintenance_if_enabled();
    CHECK(on_step.status == ShadowCacheStatus::Ok);
    CHECK(on_step.zero_ssd_pass);

    set_env_var(kEnvZen5MallShadowCache, nullptr);
    ++g_tests_passed;
}

void test_hardware_topology_single_and_dual_gpu() {
    using namespace strata::core;

    constexpr auto single = DualGpuZen5Topology::rx7800xt_zen5_single();
    CHECK(single.is_valid());
    CHECK(!single.is_dual_gpu());
    CHECK(single.rx7800xt.mall_total_bytes == (64ULL << 20));
    CHECK(single.rx7800xt.mall_usable_pin_cap_bytes == (52ULL << 20));
    CHECK(single.rx7800xt.vram_total_bytes == (16ULL << 30));
    CHECK(single.total_vram_bytes() == (16ULL << 30));
    CHECK(single.zen5.l3_bytes == (32ULL << 20));
    CHECK(single.zen5.l2_bytes == (8ULL << 20));
    CHECK(single.zen5.ddr5_total_bytes == (32ULL << 30));
    CHECK(single.zen5.cacheline_bytes == 64ULL);
    CHECK(single.zen5.avx512_vector_bytes == 64ULL);

    constexpr auto dual = DualGpuZen5Topology::rx7800xt_rtx3060_zen5_dual();
    CHECK(dual.is_valid());
    CHECK(dual.is_dual_gpu());
    CHECK(dual.rtx3060.vram_total_bytes == (12ULL << 30));
    CHECK(dual.rtx3060.l2_bytes == (3ULL << 20));
    CHECK(dual.total_vram_bytes() == (28ULL << 30));  // 16 GiB + 12 GiB = 28 GiB Dual-GPU
    CHECK(dual.usable_vram_bytes() == ((14848ULL + 11264ULL) << 20));

    // Reject MALL pin cap exceeding 52 MiB safety cap.
    DualGpuZen5Topology bad_mall = single;
    bad_mall.rx7800xt.mall_usable_pin_cap_bytes = 56ULL << 20;
    CHECK(!bad_mall.is_valid());

    ++g_tests_passed;
}

void test_zen5_l3_aligned_nt_prefetch_plan() {
    using namespace strata::core;

    constexpr Zen5HostHardwareSpec zen5{};

    // Small block (64 KiB): below 512 KiB per-core L2/2 threshold -> temporal streaming OK.
    const auto small_plan = compute_zen5_nt_prefetch_plan(65537ULL, 3ULL, zen5);
    CHECK(small_plan.valid);
    CHECK((small_plan.aligned_bytes % 64ULL) == 0ULL);
    CHECK(small_plan.aligned_bytes == 65600ULL);
    CHECK((small_plan.l3_aligned_slot_bytes % 4096ULL) == 0ULL);
    CHECK(small_plan.l3_color_offset_bytes == 3ULL * 64ULL);
    CHECK(small_plan.avx512_stream_vectors == small_plan.aligned_bytes / 64ULL);
    CHECK(small_plan.nt_prefetch_distance_lines >= 4u);
    CHECK(small_plan.nt_prefetch_distance_lines <= 64u);
    CHECK(small_plan.nt_prefetch_distance_bytes ==
          static_cast<std::uint64_t>(small_plan.nt_prefetch_distance_lines) * 64ULL);
    CHECK(!small_plan.use_non_temporal_streaming);
    CHECK(small_plan.estimated_ddr5_stream_us > 0.0);

    // Large block (4 MiB): exceeds 512 KiB threshold -> non-temporal AVX-512 streaming enabled.
    const auto large_plan = compute_zen5_nt_prefetch_plan(4ULL << 20, 65ULL, zen5);
    CHECK(large_plan.valid);
    CHECK(large_plan.aligned_bytes == (4ULL << 20));
    CHECK(large_plan.l3_aligned_slot_bytes == (4ULL << 20));
    CHECK(large_plan.l3_color_offset_bytes == 64ULL);  // 65 % 64 == 1 -> 64B offset
    CHECK(large_plan.use_non_temporal_streaming);
    CHECK(large_plan.avx512_stream_vectors == ((4ULL << 20) / 64ULL));

    // Zero-byte block rejected cleanly.
    const auto zero_plan = compute_zen5_nt_prefetch_plan(0ULL, 0ULL, zen5);
    CHECK(!zero_plan.valid);

    ++g_tests_passed;
}

void test_zero_ssd_pass_and_kv_fp8_hc_q8_guards() {
    using namespace strata::core;

    set_env_var(kEnvZen5MallKvFp8, "0");
    set_env_var(kEnvZen5MallHcQ8, "0");

    // 1. Policy with allow_nvme_spill=true or enforce_zero_ssd_pass=false must be rejected.
    ShadowCachePolicy bad_nvme_policy{};
    bad_nvme_policy.allow_nvme_spill = true;
    CHECK(!bad_nvme_policy.is_valid());
    Zen5MallShadowCache bad_cache(DualGpuZen5Topology::rx7800xt_zen5_single(), bad_nvme_policy);
    CHECK(bad_cache.validate_policy_and_env() == ShadowCacheStatus::RejectedNvmeSpill);

    // 2. Direct placement or tier move to NVMe must be rejected.
    Zen5MallShadowCache cache;
    ShadowBlockDesc nvme_desc{};
    nvme_desc.block_id = 1ULL;
    nvme_desc.size_bytes = 1ULL << 20;
    nvme_desc.initial_tier = ShadowTier::NvmeDiskForbidden;
    CHECK(cache.register_block(nvme_desc) == ShadowCacheStatus::RejectedNvmeSpill);

    ShadowBlockDesc ok_desc{};
    ok_desc.block_id = 2ULL;
    ok_desc.size_bytes = 1ULL << 20;
    ok_desc.kind = ShadowBlockKind::KvCachePage;
    ok_desc.kv_precision = KvCachePrecision::Fp16;
    ok_desc.initial_tier = ShadowTier::Tier2Zen5Ddr5Shadow;
    CHECK(cache.register_block(ok_desc) == ShadowCacheStatus::Ok);
    CHECK(cache.request_tier_move(2ULL, ShadowTier::NvmeDiskForbidden) ==
          ShadowCacheStatus::RejectedNvmeSpill);

    // 3. FP8 KV cache and Q8 hyper-connection precision rejected at entry level.
    ShadowBlockDesc fp8_desc = ok_desc;
    fp8_desc.block_id = 3ULL;
    fp8_desc.kv_precision = KvCachePrecision::Fp8Forbidden;
    CHECK(cache.register_block(fp8_desc) == ShadowCacheStatus::RejectedKvFp8Policy);

    ShadowBlockDesc hc_q8_desc{};
    hc_q8_desc.block_id = 4ULL;
    hc_q8_desc.size_bytes = 1ULL << 20;
    hc_q8_desc.kind = ShadowBlockKind::HyperConnectionProj;
    hc_q8_desc.hc_precision = HcWeightPrecision::Q8Forbidden;
    CHECK(cache.register_block(hc_q8_desc) == ShadowCacheStatus::RejectedHcQ8Policy);

    // 4. Runtime env violation of STRATA_KV_FP8=1 or STRATA_HC_Q8=1 rejected dynamically.
    set_env_var(kEnvZen5MallKvFp8, "1");
    CHECK(!zen5_mall_kv_fp8_policy_ok());
    ShadowBlockDesc valid_desc = ok_desc;
    valid_desc.block_id = 5ULL;
    CHECK(cache.register_block(valid_desc) == ShadowCacheStatus::RejectedKvFp8Policy);
    CHECK(cache.step_maintenance().status == ShadowCacheStatus::RejectedKvFp8Policy);
    set_env_var(kEnvZen5MallKvFp8, "0");
    CHECK(zen5_mall_kv_fp8_policy_ok());

    set_env_var(kEnvZen5MallHcQ8, "1");
    CHECK(!zen5_mall_hc_q8_policy_ok());
    CHECK(cache.register_block(valid_desc) == ShadowCacheStatus::RejectedHcQ8Policy);
    set_env_var(kEnvZen5MallHcQ8, nullptr);
    CHECK(zen5_mall_hc_q8_policy_ok());

    // 5. DDR5 exhaustion rejects cleanly instead of spilling to NVMe.
    DualGpuZen5Topology tight = DualGpuZen5Topology::rx7800xt_zen5_single();
    tight.zen5.ddr5_usable_shadow_bytes = 8ULL << 20;  // 8 MiB shadow cap
    Zen5MallShadowCache tight_cache(tight);
    ShadowBlockDesc b1{};
    b1.block_id = 10ULL;
    b1.size_bytes = 6ULL << 20;
    b1.initial_tier = ShadowTier::Tier2Zen5Ddr5Shadow;
    CHECK(tight_cache.register_block(b1) == ShadowCacheStatus::Ok);

    ShadowBlockDesc b2 = b1;
    b2.block_id = 11ULL;
    b2.size_bytes = 4ULL << 20;  // 6 + 4 = 10 MiB > 8 MiB -> must reject, NEVER spill to NVMe
    CHECK(tight_cache.register_block(b2) == ShadowCacheStatus::RejectedCapacityNoNvme);

    const auto st = tight_cache.stats();
    CHECK(st.nvme_bytes_used == 0ULL);
    CHECK(st.zero_ssd_pass_intact);
    CHECK(st.nvme_spill_rejections == 1ULL);

    ++g_tests_passed;
}

void test_mall_52mib_cap_and_dual_gpu_placement() {
    using namespace strata::core;

    DualGpuZen5Topology dual = DualGpuZen5Topology::rx7800xt_rtx3060_zen5_dual();
    // Shrink VRAM caps for fast deterministic spillover testing while keeping 52 MiB MALL cap.
    dual.rx7800xt.vram_usable_bytes = 128ULL << 20;  // 128 MiB
    dual.rtx3060.vram_usable_bytes = 64ULL << 20;    // 64 MiB

    Zen5MallShadowCache cache(dual);

    // Pin two 24 MiB blocks into Tier 0 MALL (48 MiB <= 52 MiB).
    for (std::uint64_t id = 1; id <= 2; ++id) {
        ShadowBlockDesc d{};
        d.block_id = id;
        d.size_bytes = 24ULL << 20;
        d.initial_tier = ShadowTier::Tier0MallHotPin;
        d.initial_heat = 0.95;
        CHECK(cache.register_block(d) == ShadowCacheStatus::Ok);
        const auto* e = cache.find_block(id);
        CHECK(e != nullptr);
        CHECK(e->tier == ShadowTier::Tier0MallHotPin);
        CHECK(e->gpu_device == GpuTargetDevice::Rx7800XtGfx1101);
    }
    CHECK(cache.stats().mall_used_bytes == (48ULL << 20));

    // Third 8 MiB Tier 0 request would be 56 MiB > 52 MiB MALL cap -> falls back to Tier 1 VRAM!
    ShadowBlockDesc mall_overflow{};
    mall_overflow.block_id = 3ULL;
    mall_overflow.size_bytes = 8ULL << 20;
    mall_overflow.initial_tier = ShadowTier::Tier0MallHotPin;
    mall_overflow.initial_heat = 0.90;
    CHECK(cache.register_block(mall_overflow) == ShadowCacheStatus::Ok);
    const auto* e3 = cache.find_block(3ULL);
    CHECK(e3 != nullptr);
    CHECK(e3->tier == ShadowTier::Tier1VramResident);
    CHECK(e3->gpu_device == GpuTargetDevice::Rx7800XtGfx1101);
    CHECK(cache.stats().mall_used_bytes == (48ULL << 20));

    // Fill remaining RX 7800 XT VRAM (48 + 8 = 56 MiB used; 72 MiB left).
    ShadowBlockDesc fill_rx{};
    fill_rx.block_id = 4ULL;
    fill_rx.size_bytes = 72ULL << 20;
    fill_rx.initial_tier = ShadowTier::Tier1VramResident;
    CHECK(cache.register_block(fill_rx) == ShadowCacheStatus::Ok);
    CHECK(cache.find_block(4ULL)->gpu_device == GpuTargetDevice::Rx7800XtGfx1101);

    // Next 32 MiB Tier 1 block spills onto optional RTX 3060 (sm_86) secondary GPU!
    ShadowBlockDesc spill_rtx{};
    spill_rtx.block_id = 5ULL;
    spill_rtx.size_bytes = 32ULL << 20;
    spill_rtx.initial_tier = ShadowTier::Tier1VramResident;
    CHECK(cache.register_block(spill_rtx) == ShadowCacheStatus::Ok);
    const auto* e5 = cache.find_block(5ULL);
    CHECK(e5 != nullptr);
    CHECK(e5->tier == ShadowTier::Tier1VramResident);
    CHECK(e5->gpu_device == GpuTargetDevice::Rtx3060Sm86);

    // RTX 3060 block cannot pin to RX 7800 XT MALL.
    CHECK(cache.request_tier_move(5ULL, ShadowTier::Tier0MallHotPin) ==
          ShadowCacheStatus::HysteresisHeld);

    // Fill remaining RTX 3060 VRAM (32 MiB) and verify next Tier 1 overflows to Tier 2 DDR5 shadow.
    ShadowBlockDesc fill_rtx{};
    fill_rtx.block_id = 6ULL;
    fill_rtx.size_bytes = 32ULL << 20;
    fill_rtx.initial_tier = ShadowTier::Tier1VramResident;
    CHECK(cache.register_block(fill_rtx) == ShadowCacheStatus::Ok);
    CHECK(cache.find_block(6ULL)->gpu_device == GpuTargetDevice::Rtx3060Sm86);

    ShadowBlockDesc overflow_ddr5{};
    overflow_ddr5.block_id = 7ULL;
    overflow_ddr5.size_bytes = 16ULL << 20;
    overflow_ddr5.initial_tier = ShadowTier::Tier1VramResident;
    CHECK(cache.register_block(overflow_ddr5) == ShadowCacheStatus::Ok);
    CHECK(cache.find_block(7ULL)->tier == ShadowTier::Tier2Zen5Ddr5Shadow);
    CHECK(cache.find_block(7ULL)->gpu_device == GpuTargetDevice::NoneHostOnly);

    const auto st = cache.stats();
    CHECK(st.mall_used_bytes <= (52ULL << 20));
    CHECK(st.rx7800xt_vram_used_bytes == (128ULL << 20));
    CHECK(st.rtx3060_vram_used_bytes == (64ULL << 20));
    CHECK(st.nvme_bytes_used == 0ULL);
    CHECK(st.zero_ssd_pass_intact);

    ++g_tests_passed;
}

void test_hysteresis_promotion_demotion_and_clean_vs_dirty_eviction() {
    using namespace strata::core;

    ShadowCachePolicy policy{};
    policy.pcie_cooldown_steps = 8ULL;
    policy.mall_cooldown_steps = 4ULL;
    policy.idle_decay_per_step = 0.65;
    policy.keep_ddr5_shadow_mirror = true;

    Zen5MallShadowCache cache(DualGpuZen5Topology::rx7800xt_zen5_single(), policy);

    // Register a clean HotWeight in Tier 2 with heat in the deadband (0.50).
    ShadowBlockDesc hot_w{};
    hot_w.block_id = 100ULL;
    hot_w.size_bytes = 4ULL << 20;
    hot_w.kind = ShadowBlockKind::HotWeight;
    hot_w.initial_tier = ShadowTier::Tier2Zen5Ddr5Shadow;
    hot_w.initial_heat = 0.50;
    CHECK(cache.register_block(hot_w) == ShadowCacheStatus::Ok);

    // Step once with access inside deadband -> stays in Tier 2 (no premature promotion).
    CHECK(cache.record_access(100ULL, 0.55) == ShadowCacheStatus::Ok);
    auto s1 = cache.step_maintenance();
    CHECK(s1.status == ShadowCacheStatus::Ok);
    CHECK(cache.find_block(100ULL)->tier == ShadowTier::Tier2Zen5Ddr5Shadow);

    // Hammer with hot accesses -> promotes Tier 2 -> Tier 1 -> Tier 0 (MALL).
    for (int i = 0; i < 6; ++i) {
        CHECK(cache.record_access(100ULL, 1.0) == ShadowCacheStatus::Ok);
    }
    auto s2 = cache.step_maintenance();
    CHECK(s2.promotions_t2_to_t1 == 1u);
    CHECK(s2.promotions_t1_to_t0 == 1u);
    CHECK(s2.pcie_bytes_transferred == (4ULL << 20));
    CHECK(cache.find_block(100ULL)->tier == ShadowTier::Tier0MallHotPin);

    // Let block go completely idle -> demotes Tier 0 -> Tier 1 after MALL cooldown,
    // then Tier 1 -> Tier 2 after PCIe cooldown with ZERO D2H bytes (clean DDR5 shadow mirror!).
    const std::uint64_t pcie_before_evict = cache.stats().total_pcie_bytes_transferred;
    bool hit_cooldown_block = false;
    for (int i = 0; i < 12; ++i) {
        const auto s = cache.step_maintenance();
        if (s.cooldown_blocked > 0u) {
            hit_cooldown_block = true;
        }
    }
    CHECK(hit_cooldown_block);
    CHECK(cache.find_block(100ULL)->tier == ShadowTier::Tier2Zen5Ddr5Shadow);
    CHECK(cache.stats().clean_shadow_evictions >= 1ULL);
    // Clean eviction transferred zero additional PCIe bytes!
    CHECK(cache.stats().total_pcie_bytes_transferred == pcie_before_evict);

    // Now test a DIRTY KV cache page in Tier 1 -> demotion MUST write back over PCIe.
    ShadowBlockDesc kv_page{};
    kv_page.block_id = 200ULL;
    kv_page.size_bytes = 2ULL << 20;
    kv_page.kind = ShadowBlockKind::KvCachePage;
    kv_page.kv_precision = KvCachePrecision::Bf16;
    kv_page.initial_tier = ShadowTier::Tier1VramResident;
    kv_page.initial_heat = 0.20;
    CHECK(cache.register_block(kv_page) == ShadowCacheStatus::Ok);
    CHECK(cache.record_access(200ULL, 0.10, /*dirty_write=*/true) == ShadowCacheStatus::Ok);

    const std::uint64_t pcie_before_dirty = cache.stats().total_pcie_bytes_transferred;
    const auto s_dirty = cache.step_maintenance();
    CHECK(s_dirty.demotions_t1_to_t2 == 1u);
    CHECK(s_dirty.pcie_bytes_transferred == (2ULL << 20));
    CHECK(cache.stats().total_pcie_bytes_transferred == pcie_before_dirty + (2ULL << 20));
    CHECK(cache.find_block(200ULL)->tier == ShadowTier::Tier2Zen5Ddr5Shadow);
    CHECK(!cache.find_block(200ULL)->shadow_mirror_dirty);

    ++g_tests_passed;
}

void test_pcie_cooldown_and_bandwidth_throttling() {
    using namespace strata::core;

    ShadowCachePolicy policy{};
    policy.pcie_cooldown_steps = 8ULL;
    policy.max_pcie_bytes_per_step = 8ULL << 20;  // 8 MiB/step cap

    Zen5MallShadowCache cache(DualGpuZen5Topology::rx7800xt_zen5_single(), policy);

    // Register 3 hot 6 MiB blocks in Tier 2 -> only 1 can promote per step due to 8 MiB/step cap!
    for (std::uint64_t id = 1; id <= 3; ++id) {
        ShadowBlockDesc d{};
        d.block_id = id;
        d.size_bytes = 6ULL << 20;
        d.initial_tier = ShadowTier::Tier2Zen5Ddr5Shadow;
        d.initial_heat = 0.90;
        CHECK(cache.register_block(d) == ShadowCacheStatus::Ok);
        CHECK(cache.record_access(id, 1.0) == ShadowCacheStatus::Ok);
    }

    const auto step1 = cache.step_maintenance();
    CHECK(step1.promotions_t2_to_t1 == 1u);
    CHECK(step1.pcie_bw_blocked == 2u);
    CHECK(step1.pcie_bytes_transferred == (6ULL << 20));

    // Block 1 just transitioned at step 1; attempting immediate demotion at step 1 must be blocked.
    CHECK(cache.request_tier_move(1ULL, ShadowTier::Tier2Zen5Ddr5Shadow) ==
          ShadowCacheStatus::BlockedByCooldown);

    // Advance 8 steps so cooldown expires, keeping block 2 and 3 hot so they promote on steps 2 & 3.
    for (int i = 0; i < 8; ++i) {
        CHECK(cache.record_access(2ULL, 1.0) == ShadowCacheStatus::Ok);
        CHECK(cache.record_access(3ULL, 1.0) == ShadowCacheStatus::Ok);
        (void)cache.step_maintenance();
    }
    CHECK(cache.find_block(2ULL)->tier != ShadowTier::Tier2Zen5Ddr5Shadow);
    CHECK(cache.find_block(3ULL)->tier != ShadowTier::Tier2Zen5Ddr5Shadow);

    // Cooldown for block 1 (last transition step 1, now step 9 -> 9 - 1 == 8 >= 8) has elapsed!
    CHECK(cache.request_tier_move(1ULL, ShadowTier::Tier2Zen5Ddr5Shadow) == ShadowCacheStatus::Ok);
    CHECK(cache.find_block(1ULL)->tier == ShadowTier::Tier2Zen5Ddr5Shadow);
    CHECK(cache.stats().cooldown_blocked_transitions >= 1ULL);
    CHECK(cache.stats().pcie_bw_blocked_transitions >= 2ULL);

    ++g_tests_passed;
}

void test_mall_eviction_hysteresis_margin_and_cleanup() {
    using namespace strata::core;

    ShadowCachePolicy policy{};
    policy.mall_cooldown_steps = 1ULL;
    policy.mall_eviction_hysteresis_margin = 0.15;

    Zen5MallShadowCache cache(DualGpuZen5Topology::rx7800xt_zen5_single(), policy);

    // Fill 48 MiB of 52 MiB MALL cap with two 24 MiB blocks at heat 0.78.
    for (std::uint64_t id = 1; id <= 2; ++id) {
        ShadowBlockDesc d{};
        d.block_id = id;
        d.size_bytes = 24ULL << 20;
        d.initial_tier = ShadowTier::Tier0MallHotPin;
        d.initial_heat = 0.78;
        CHECK(cache.register_block(d) == ShadowCacheStatus::Ok);
    }

    // Challenger in Tier 1 at heat 0.88: beats 0.78 by only 0.10 < 0.15 margin -> held!
    ShadowBlockDesc c1{};
    c1.block_id = 3ULL;
    c1.size_bytes = 16ULL << 20;
    c1.initial_tier = ShadowTier::Tier1VramResident;
    c1.initial_heat = 0.88;
    CHECK(cache.register_block(c1) == ShadowCacheStatus::Ok);
    CHECK(cache.request_tier_move(3ULL, ShadowTier::Tier0MallHotPin) ==
          ShadowCacheStatus::HysteresisHeld);

    // Heat challenger up to >= 0.95 (beats 0.78 by >= 0.17 >= 0.15) -> evicts coldest MALL pin!
    for (int i = 0; i < 6; ++i) {
        CHECK(cache.record_access(3ULL, 1.0) == ShadowCacheStatus::Ok);
    }
    CHECK(cache.find_block(3ULL)->heat_score >= 0.95);
    CHECK(cache.request_tier_move(3ULL, ShadowTier::Tier0MallHotPin) == ShadowCacheStatus::Ok);
    CHECK(cache.find_block(3ULL)->tier == ShadowTier::Tier0MallHotPin);
    CHECK(cache.stats().mall_used_bytes == (40ULL << 20));  // 24 + 16 = 40 MiB <= 52 MiB

    // Edge cases: duplicate ID, NaN heat, zero size, remove_block reclamation.
    CHECK(cache.register_block(c1) == ShadowCacheStatus::RejectedDuplicateId);

    ShadowBlockDesc bad_nan{};
    bad_nan.block_id = 99ULL;
    bad_nan.size_bytes = 4096ULL;
    bad_nan.initial_heat = std::numeric_limits<double>::quiet_NaN();
    CHECK(cache.register_block(bad_nan) == ShadowCacheStatus::RejectedInvalidArgs);

    ShadowBlockDesc bad_zero{};
    bad_zero.block_id = 100ULL;
    bad_zero.size_bytes = 0ULL;
    CHECK(cache.register_block(bad_zero) == ShadowCacheStatus::RejectedInvalidArgs);

    CHECK(cache.remove_block(1ULL) == ShadowCacheStatus::Ok);
    CHECK(cache.remove_block(2ULL) == ShadowCacheStatus::Ok);
    CHECK(cache.remove_block(3ULL) == ShadowCacheStatus::Ok);
    CHECK(cache.remove_block(3ULL) == ShadowCacheStatus::NotFound);

    const auto empty_stats = cache.stats();
    CHECK(empty_stats.total_blocks == 0ULL);
    CHECK(empty_stats.mall_used_bytes == 0ULL);
    CHECK(empty_stats.rx7800xt_vram_used_bytes == 0ULL);
    CHECK(empty_stats.ddr5_shadow_used_bytes == 0ULL);
    CHECK(empty_stats.nvme_bytes_used == 0ULL);
    CHECK(empty_stats.zero_ssd_pass_intact);
    CHECK(approx_eq(static_cast<double>(empty_stats.mall_cap_bytes),
                    static_cast<double>(52ULL << 20)));

    ++g_tests_passed;
}


void test_adversarial_regressions_pack25() {
    using namespace strata::core;

    // Regression 1: Atomic MALL eviction — never partially evict when total reclaimable < needed.
    {
        ShadowCachePolicy pol{};
        pol.mall_cooldown_steps = 0ULL;
        pol.mall_eviction_hysteresis_margin = 0.15;
        Zen5MallShadowCache cache(DualGpuZen5Topology::rx7800xt_zen5_single(), pol);

        ShadowBlockDesc a{};
        a.block_id = 1ULL;
        a.size_bytes = 24ULL << 20;
        a.initial_tier = ShadowTier::Tier0MallHotPin;
        a.initial_heat = 0.50;
        CHECK(cache.register_block(a) == ShadowCacheStatus::Ok);

        ShadowBlockDesc b{};
        b.block_id = 2ULL;
        b.size_bytes = 24ULL << 20;
        b.initial_tier = ShadowTier::Tier0MallHotPin;
        b.initial_heat = 0.90;
        CHECK(cache.register_block(b) == ShadowCacheStatus::Ok);

        // Challenger C needs 40 MiB (beats A by 0.45 >= 0.15, does NOT beat B: 0.95 < 1.05).
        // Free (4 MiB) + A (24 MiB) = 28 MiB < 40 MiB -> must return HysteresisHeld WITHOUT evicting A!
        ShadowBlockDesc c{};
        c.block_id = 3ULL;
        c.size_bytes = 40ULL << 20;
        c.initial_tier = ShadowTier::Tier1VramResident;
        c.initial_heat = 0.95;
        CHECK(cache.register_block(c) == ShadowCacheStatus::Ok);
        CHECK(cache.request_tier_move(3ULL, ShadowTier::Tier0MallHotPin) ==
              ShadowCacheStatus::HysteresisHeld);
        CHECK(cache.find_block(1ULL)->tier == ShadowTier::Tier0MallHotPin);
        CHECK(cache.find_block(2ULL)->tier == ShadowTier::Tier0MallHotPin);
        CHECK(cache.stats().mall_used_bytes == (48ULL << 20));
    }

    // Regression 2: Alignment overflow near UINT64_MAX & float-to-uint64 UB on huge BDP.
    {
        Zen5HostHardwareSpec host{};
        const auto ovf_plan = compute_zen5_nt_prefetch_plan(
            std::numeric_limits<std::uint64_t>::max() - 10ULL, 0ULL, host);
        CHECK(!ovf_plan.valid);

        Zen5HostHardwareSpec huge_host{};
        huge_host.ddr5_bandwidth_gbps = 1e20;
        huge_host.ddr5_latency_ns = 1e20;
        CHECK(huge_host.is_valid());
        const auto huge_plan = compute_zen5_nt_prefetch_plan(1ULL << 20, 0ULL, huge_host);
        CHECK(huge_plan.valid);
        CHECK(huge_plan.nt_prefetch_distance_lines == 64u);
    }

    // Regression 3: +Inf rejected by hardware spec is_valid() validators.
    {
        Rx7800XtHardwareSpec rx{};
        rx.pcie_effective_gbps = std::numeric_limits<double>::infinity();
        CHECK(!rx.is_valid());

        Rtx3060HardwareSpec rtx{};
        rtx.enabled = true;
        rtx.pcie_effective_gbps = std::numeric_limits<double>::infinity();
        CHECK(!rtx.is_valid());

        Zen5HostHardwareSpec z5{};
        z5.ddr5_bandwidth_gbps = std::numeric_limits<double>::infinity();
        CHECK(!z5.is_valid());
        z5.ddr5_bandwidth_gbps = 75.0;
        z5.ddr5_latency_ns = std::numeric_limits<double>::infinity();
        CHECK(!z5.is_valid());
    }

    // Regression 4: record_access rejects NaN/Inf intensity & subnormals flush to 0.0.
    {
        Zen5MallShadowCache cache;
        ShadowBlockDesc d{};
        d.block_id = 10ULL;
        d.size_bytes = 4096ULL;
        d.initial_tier = ShadowTier::Tier2Zen5Ddr5Shadow;
        d.initial_heat = 0.60;
        CHECK(cache.register_block(d) == ShadowCacheStatus::Ok);
        CHECK(cache.record_access(10ULL, std::numeric_limits<double>::quiet_NaN()) ==
              ShadowCacheStatus::RejectedInvalidArgs);
        CHECK(cache.record_access(10ULL, std::numeric_limits<double>::infinity()) ==
              ShadowCacheStatus::RejectedInvalidArgs);
        CHECK(approx_eq(cache.find_block(10ULL)->heat_score, 0.60));
        CHECK(zen5_mall_detail::clamp_unit(std::numeric_limits<double>::denorm_min()) == 0.0);
    }

    // Regression 5: STRATA_ALLOW_SSD_KV_SPILL=1, invalid ShadowTier enum, oversized T2->T0 zero-PCIe reject.
    {
        Zen5MallShadowCache cache;
        set_env_var(kEnvZen5MallAllowSsdSpill, "1");
        CHECK(!zen5_mall_zero_ssd_env_ok());
        CHECK(cache.validate_policy_and_env() == ShadowCacheStatus::RejectedNvmeSpill);
        set_env_var(kEnvZen5MallAllowSsdSpill, nullptr);

        ShadowBlockDesc bad_tier{};
        bad_tier.block_id = 20ULL;
        bad_tier.size_bytes = 4096ULL;
        bad_tier.initial_tier = static_cast<ShadowTier>(99);
        CHECK(cache.register_block(bad_tier) == ShadowCacheStatus::RejectedInvalidArgs);

        ShadowBlockDesc big{};
        big.block_id = 21ULL;
        big.size_bytes = 60ULL << 20;  // Exceeds 52 MiB MALL cap
        big.initial_tier = ShadowTier::Tier2Zen5Ddr5Shadow;
        CHECK(cache.register_block(big) == ShadowCacheStatus::Ok);
        CHECK(cache.request_tier_move(21ULL, static_cast<ShadowTier>(99)) ==
              ShadowCacheStatus::RejectedInvalidArgs);
        CHECK(cache.request_tier_move(21ULL, ShadowTier::Tier0MallHotPin) ==
              ShadowCacheStatus::RejectedCapacityNoNvme);
        CHECK(cache.find_block(21ULL)->tier == ShadowTier::Tier2Zen5Ddr5Shadow);
        CHECK(cache.stats().total_pcie_bytes_transferred == 0ULL);
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_hardware_topology_single_and_dual_gpu();
    test_zen5_l3_aligned_nt_prefetch_plan();
    test_zero_ssd_pass_and_kv_fp8_hc_q8_guards();
    test_mall_52mib_cap_and_dual_gpu_placement();
    test_hysteresis_promotion_demotion_and_clean_vs_dirty_eviction();
    test_pcie_cooldown_and_bandwidth_throttling();
    test_mall_eviction_hysteresis_margin_and_cleanup();
    test_adversarial_regressions_pack25();

    std::cout << "zen5_mall_shadow_cache_test: ALL " << g_tests_passed << " TESTS PASSED\n";
    return 0;
}
