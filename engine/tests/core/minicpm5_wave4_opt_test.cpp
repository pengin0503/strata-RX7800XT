#include "strata/core/minicpm5_hotset_rebalancer.hpp"
#include "strata/core/minicpm5_runtime_flags.hpp"
#include "strata/kernels/minicpm5_dspark_rdna3.hpp"
#include "strata/kernels/minicpm5_octave_kv_rdna3.hpp"
#include "strata/kernels/minicpm5_rdna3.hpp"
#include "strata/kernels/minicpm5_zen5_cold_expert.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

#define W4_CHECK(cond)                                                            \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define W4_NEAR(a, b, tol)                                                                  \
    do {                                                                                    \
        const double _va = static_cast<double>(a);                                          \
        const double _vb = static_cast<double>(b);                                          \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (tol)) {   \
            std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| > %g\n",                          \
                         __FILE__, __LINE__, _va, _vb, static_cast<double>(tol));           \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

void set_env_portable(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val != nullptr ? val : "");
#else
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

constexpr std::array<const char*, 12> kAll12Flags = {
    strata::minicpm5::kEnvRdna3Fa,
    strata::minicpm5::kEnvMoeRdna3,
    strata::minicpm5::kEnvDualStream,
    strata::minicpm5::kEnvNtMall,
    strata::minicpm5::kEnvPrefetchRoute,
    strata::minicpm5::kEnvDspark,
    strata::minicpm5::kEnvOctaveKv,
    strata::minicpm5::kEnvHotsetRebalance,
    strata::minicpm5::kEnvZen5ColdExpert,
    strata::minicpm5::kEnvTrustKlTopk,
    strata::minicpm5::kEnvMonomoe,
    strata::minicpm5::kEnvOsTune,
};

void clear_all_flags() {
    for (const char* key : kAll12Flags) {
        set_env_portable(key, nullptr);
    }
    set_env_portable(strata::minicpm5::kEnvDsparkQuantMode, nullptr);
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, nullptr);
    set_env_portable("STRATA_MINICPM5_DSPARK_CONF_THRES", nullptr);
    set_env_portable(strata::kernels::minicpm5_zen5::kEnvResidentPin, nullptr);
    set_env_portable(strata::kernels::minicpm5_zen5::kEnvStrictZeroSsd, nullptr);
}

// -----------------------------------------------------------------------------
// Suite 1: Runtime Flags Invariants (12 flags default-OFF, Delta-KLD = 0.0)
// -----------------------------------------------------------------------------
void test_runtime_flags_and_default_off_kld() {
    clear_all_flags();

    // First-access cached runtime flags must all be OFF.
    W4_CHECK(!strata::minicpm5::any_opt_enabled());
    W4_CHECK(!strata::minicpm5::rdna3_fa());
    W4_CHECK(!strata::minicpm5::moe_rdna3());
    W4_CHECK(!strata::minicpm5::dual_stream());
    W4_CHECK(!strata::minicpm5::nt_mall());
    W4_CHECK(!strata::minicpm5::prefetch_route());
    W4_CHECK(!strata::minicpm5::dspark());
    W4_CHECK(!strata::minicpm5::octave_kv());
    W4_CHECK(!strata::minicpm5::hotset_rebalance());
    W4_CHECK(!strata::minicpm5::zen5_cold_expert());
    W4_CHECK(!strata::minicpm5::trustkl_topk());
    W4_CHECK(!strata::minicpm5::monomoe());
    W4_CHECK(!strata::minicpm5::os_tune());
    W4_CHECK(strata::minicpm5::trustkl_k_min() == 12);
    W4_CHECK(std::strcmp(strata::minicpm5::dspark_quant_mode(), "bf16") == 0);

    // Header-level helpers must all default OFF.
    W4_CHECK(!strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env().any_enabled());
    W4_CHECK(!strata::kernels::minicpm5_dspark::is_dspark_enabled());
    W4_CHECK(!strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
    W4_CHECK(!strata::core::is_minicpm5_hotset_rebalance_enabled());
    W4_CHECK(!strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());

    // Non-"1" values must never enable any flag.
    for (const char* non_one : {"", "0", "true", "false", "yes", "on", "2", "-1"}) {
        for (const char* key : kAll12Flags) {
            set_env_portable(key, non_one);
            W4_CHECK(!strata::minicpm5::detail::parse_opt_in_flag(key));
        }
        W4_CHECK(!strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env().any_enabled());
        W4_CHECK(!strata::kernels::minicpm5_dspark::is_dspark_enabled());
        W4_CHECK(!strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
        W4_CHECK(!strata::core::is_minicpm5_hotset_rebalance_enabled());
        W4_CHECK(!strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());
    }

    // Exact "1" enables each flag via parser & header helpers.
    for (const char* key : kAll12Flags) {
        set_env_portable(key, "1");
        W4_CHECK(strata::minicpm5::detail::parse_opt_in_flag(key));
    }
    const auto guards_on = strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env();
    W4_CHECK(guards_on.rdna3_fa && guards_on.moe_rdna3 && guards_on.dual_stream &&
             guards_on.nt_mall && guards_on.prefetch_route);
    W4_CHECK(strata::kernels::minicpm5_dspark::is_dspark_enabled());
    W4_CHECK(strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
    W4_CHECK(strata::core::is_minicpm5_hotset_rebalance_enabled());
    W4_CHECK(strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());

    // Parameterized env parsers (trustkl_k_min clamped [12..16], dspark_quant).
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, "8");
    W4_CHECK(strata::minicpm5::detail::parse_trustkl_k_min() == 12);
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, "14");
    W4_CHECK(strata::minicpm5::detail::parse_trustkl_k_min() == 14);
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, "24");
    W4_CHECK(strata::minicpm5::detail::parse_trustkl_k_min() == 16);
    set_env_portable(strata::minicpm5::kEnvDsparkQuantMode, "q4_k_m");
    W4_CHECK(strata::minicpm5::detail::parse_dspark_quant_mode() ==
             strata::minicpm5::DSparkQuantMode::Q4_K_M);

    clear_all_flags();

    // Verify Delta-KLD = 0.0 invariant across all subsystems when disabled.
    W4_NEAR(strata::kernels::minicpm5_octave_kv::MiniCPM5OctaveSpec::kDeltaKldWhenDisabled, 0.0, 1e-12);
    const auto octave_off = strata::kernels::minicpm5_octave_kv::MiniCPM5OctaveKvConfig::from_env();
    W4_CHECK(!octave_off.enabled);
    W4_NEAR(octave_off.delta_kld_budget, 0.0, 1e-12);

    const strata::core::MiniCpm5ElasticRebalancer rebalancer_off(
        strata::core::MiniCpm5RebalanceConfig::for_platform(strata::core::MiniCpm5Platform::LinuxRocm102, false));
    const auto off_plan = rebalancer_off.plan_for_context(262144u, strata::core::MiniCpm5KvPrecision::Q4_0);
    W4_CHECK(!off_plan.enabled);
    W4_NEAR(off_plan.delta_kld, 0.0, 1e-12);

    const auto dspark_off = strata::kernels::minicpm5_dspark::DSparkPolicy::resolve_dynamic(
        false, 128u, 0.0f, 0.0f);
    W4_CHECK(!dspark_off.enabled);
    W4_CHECK(dspark_off.block_size == 0u);
}

// -----------------------------------------------------------------------------
// Suite 2: RDNA 3 Wave32 WMMA FA + Fused Gated-Attn + 160E Router + Dual-Stream
// -----------------------------------------------------------------------------
void test_rdna3_wave32_fa_gated_router_and_dual_stream() {
    using namespace strata::kernels::minicpm5_rdna3;

    // 2a. Fused Gated-Attn + RoPE + RMSNorm LDS contract & GDDR6 savings
    constexpr uint32_t Sq = 2u;
    FusedGatedAttnLdsContract lds_cfg{};
    lds_cfg.seq_len = Sq;
    lds_cfg.pos_offset = 17u;
    lds_cfg.gate_mode = AttentionGateMode::kElementwise;
    W4_CHECK(!lds_cfg.can_dispatch(RuntimeGuards::all_disabled()));

    RuntimeGuards fa_guards{};
    fa_guards.rdna3_fa = true;
    fa_guards.nt_mall = true;
    fa_guards.dual_stream = true;
    fa_guards.prefetch_route = true;
    W4_CHECK(lds_cfg.can_dispatch(fa_guards));

    const auto bw_off = estimate_fused_gated_attn_gddr6_savings(128u, RuntimeGuards::all_disabled());
    W4_CHECK(!bw_off.enabled);
    W4_CHECK(bw_off.total_roundtrip_bytes_saved == 0ull);

    const auto bw_on = estimate_fused_gated_attn_gddr6_savings(128u, fa_guards);
    W4_CHECK(bw_on.enabled);
    W4_CHECK(bw_on.bytes_saved_per_token == 28ull * 4096ull * 2ull);
    W4_CHECK(bw_on.roundtrip_bytes_saved_per_token == 2ull * bw_on.bytes_saved_per_token);

    constexpr uint32_t Q = MiniCpm5Spec::kQueryProjSize;  // 4096
    std::vector<float> attn_out(Sq * Q);
    std::vector<float> gate(Sq * Q);
    for (size_t i = 0; i < attn_out.size(); ++i) {
        attn_out[i] = 0.35f * std::sin(static_cast<float>(i) * 0.041f);
        gate[i]     = 1.25f * std::cos(static_cast<float>(i) * 0.029f);
    }
    const auto parity_elem = verify_fused_gated_attn_parity(attn_out.data(), gate.data(), lds_cfg);
    W4_CHECK(parity_elem.passed);
    W4_CHECK(parity_elem.max_abs_diff <= 1e-5f);

    lds_cfg.gate_mode = AttentionGateMode::kPerHead;
    const auto parity_head = verify_fused_gated_attn_parity(attn_out.data(), gate.data(), lds_cfg);
    W4_CHECK(parity_head.passed);

    // 2b. 160-expert top-16 sigmoid router + exp_probs_b.bias + 3.66 scaling
    std::array<float, MiniCpm5Spec::kNumRoutedExperts> logits{};
    std::array<float, MiniCpm5Spec::kNumRoutedExperts> bias{};
    for (uint32_t e = 0u; e < MiniCpm5Spec::kNumRoutedExperts; ++e) {
        logits[e] = -1.0f + 0.03f * static_cast<float>((e * 37u) % 160u);
        bias[e]   = (e < 16u) ? 0.5f : -0.2f;
    }
    const auto routed = route_top16_160e_ref(logits.data(), bias.data());
    double weight_sum = 0.0;
    for (uint32_t i = 0u; i < MiniCpm5Spec::kTopKExperts; ++i) {
        W4_CHECK(routed.selected[i].expert_id < MiniCpm5Spec::kNumRoutedExperts);
        W4_CHECK(routed.selected[i].weight > 0.0f);
        weight_sum += static_cast<double>(routed.selected[i].weight);
    }
    W4_NEAR(weight_sum, static_cast<double>(MiniCpm5Spec::kRoutedScaleFactor), 1e-4);

    // 2c. Dual-stream (8 CU shared + 52 CU routed) + LES 1.0 + NT-MALL (>32K KV)
    MallWorkingSetInput mall_long{};
    mall_long.active_seq_len = 65536u;
    mall_long.layer_is_moe = true;
    const auto ds_plan = build_dual_stream_moe_plan(5u, false, mall_long, logits.data(), fa_guards);
    W4_CHECK(ds_plan.dual_stream_enabled);
    W4_CHECK(ds_plan.hip_graph_safe);
    W4_CHECK(ds_plan.shared_cu_budget == 8u);
    W4_CHECK(ds_plan.routed_cu_budget == 52u);
    W4_CHECK(ds_plan.mall_policy.routed_expert_weights == MallCacheHint::kNonTemporal);
    W4_CHECK(ds_plan.mall_policy.kv_cache_read == MallCacheHint::kNonTemporal);
    W4_CHECK(ds_plan.les_prefetch.enabled);
    W4_CHECK(ds_plan.les_prefetch.target_prefetch_layer == 6u);
    W4_CHECK(ds_plan.les_prefetch.prefetch_count == 16u);
}

// -----------------------------------------------------------------------------
// Suite 3: Adaptive DSpark Speculative Tree, Ring Tap Cache & Lossless Verify
// -----------------------------------------------------------------------------
void test_dspark_adaptive_tree_and_lossless_verify() {
    using namespace strata::kernels::minicpm5_dspark;

    // 3a. FeatureTapRingCache for layers [1, 7, 13, 19, 25]
    W4_CHECK(is_dspark_capture_layer(1u) && is_dspark_capture_layer(25u));
    W4_CHECK(!is_dspark_capture_layer(0u) && !is_dspark_capture_layer(27u));

    FeatureTapRingCache ring(32u);
    std::vector<float> tap_vec(MiniCPM5DSparkSpec::kTargetHiddenSize, 1.25f);
    for (uint64_t pos = 100ull; pos < 104ull; ++pos) {
        for (uint32_t layer : MiniCPM5DSparkSpec::kCaptureLayers) {
            W4_CHECK(ring.store_layer_tap(pos, layer, tap_vec.data(), MiniCPM5DSparkSpec::kTargetHiddenSize));
        }
        W4_CHECK(ring.has_full_tap(pos));
    }
    const uint32_t reused = ring.reuse_accepted_prefix(100ull, 2u);
    W4_CHECK(reused == 2u);
    W4_CHECK(ring.has_full_tap(100ull));
    W4_CHECK(ring.has_full_tap(101ull));
    W4_CHECK(!ring.has_full_tap(102ull));  // invalidated rejected speculative pos
    W4_CHECK(!ring.has_full_tap(103ull));

    // 3b. Adaptive temperature-aware policy & short-output guard (<= 16 tokens)
    const auto p_short = DSparkPolicy::resolve_dynamic(true, 16u, 0.0f, 0.0f);
    W4_CHECK(!p_short.enabled);
    W4_CHECK(p_short.bypassed_short_output);

    const auto p_greedy = DSparkPolicy::resolve_dynamic(true, 128u, 0.0f, 0.0f);
    W4_CHECK(p_greedy.enabled);
    W4_CHECK(p_greedy.block_size == 7u);
    W4_CHECK(p_greedy.max_branch == 1u);

    const auto p_creative = DSparkPolicy::resolve_dynamic(true, 128u, 0.1f, 0.7f);
    W4_CHECK(p_creative.enabled);
    W4_CHECK(p_creative.block_size == 5u);
    W4_CHECK(p_creative.max_branch == 3u);

    // 3c. MarkovSpecTree construction & lossless greedy verification (Delta-KLD = 0.0)
    const auto tree_cfg = MarkovTreeConfig::from_temperature(0.7f, ReasoningMode::Thinking, WorkloadDomain::Code);
    MarkovSpecTree tree{};
    tree.reset(42);
    const int32_t n1 = tree.try_add_child(0u, 101, 0.72f, tree_cfg);
    const int32_t n2 = tree.try_add_child(0u, 102, 0.40f, tree_cfg);
    W4_CHECK(n1 > 0 && n2 > 0);
    const int32_t n3 = tree.try_add_child(static_cast<uint32_t>(n1), 201, 0.80f, tree_cfg);
    W4_CHECK(n3 > 0);
    W4_CHECK(tree.expected_accepted_tokens() > 2.0);

    std::array<int32_t, MarkovSpecTree::kMaxNodes> target_argmax{};
    target_argmax.fill(-1);
    target_argmax[0] = 101;
    target_argmax[static_cast<size_t>(n1)] = 201;
    target_argmax[static_cast<size_t>(n3)] = 999;  // bonus token mismatch ends chain
    const auto vres = tree.verify_greedy(500ull, target_argmax);
    W4_CHECK(vres.accepted_draft == 2u);
    W4_CHECK(vres.accepted_total == 3u);
    W4_CHECK(vres.next_kv_pos == 503ull);

    // 3d. Block-7 greedy verifier
    const std::array<int32_t, 7> d7 = {10, 20, 30, 40, 50, 60, 70};
    const std::array<int32_t, 8> t8 = {10, 20, 30, 40, 99, 60, 70, 80};
    const auto b7 = verify_block7_greedy(1000ull, d7, t8);
    W4_CHECK(b7.accepted_draft == 4u);
    W4_CHECK(b7.accepted_total == 5u);
    W4_CHECK(b7.next_kv_pos == 1005ull);
}

// -----------------------------------------------------------------------------
// Suite 4: 3-Tier Paged KV (128 Sinks + 2048 Recent + Polar OctaveKV)
//          & 0-SSD 256K/512K VRAM/RAM Budgets (Linux ROCm 10.2 & Win11 WDDM)
// -----------------------------------------------------------------------------
void test_3tier_paged_kv_and_0ssd_budgets() {
    using namespace strata::kernels::minicpm5_octave_kv;
    using namespace strata::core;

    // 4a. FWHT-128 & Polar 3.0 / 3.5 roundtrip verification
    std::array<float, 128> k_vec{};
    for (size_t i = 0; i < 128; ++i) {
        k_vec[i] = std::sin(static_cast<float>(i) * 0.17f) * 2.0f;
    }
    const auto fwht_res = verify_fwht_128_roundtrip(k_vec.data());
    W4_CHECK(fwht_res.passed);
    W4_CHECK(fwht_res.max_abs_err <= 1e-5f);
    W4_CHECK(fwht_res.cosine_similarity > 0.99999);

    const auto polar_res = verify_polar_30_35_roundtrip(k_vec.data(), 1e-5f, 0.990, 0.970);
    W4_CHECK(polar_res.fwht.passed);
    W4_CHECK(polar_res.polar30.cosine_similarity >= 0.970);
    W4_CHECK(polar_res.polar35.cosine_similarity >= 0.990);

    // 4b. 3-Tier Paged KV (128 sink + 2048 recent + Polar OctaveKV) classification
    constexpr uint64_t kSeqLen200 = 200ull * 16ull;  // 3200 tokens
    W4_CHECK(is_block_protected_sink(0ull, 16u));
    W4_CHECK(is_block_protected_sink(7ull * 16ull, 16u));
    W4_CHECK(!is_block_protected_sink(8ull * 16ull, 16u));
    W4_CHECK(is_block_protected_recent(199ull * 16ull, 16u, kSeqLen200));
    W4_CHECK(!is_block_protected_recent((200ull - 129ull) * 16ull, 16u, kSeqLen200));

    std::vector<PagedKvBlockMeta> pages(200u);
    for (uint32_t p = 0u; p < 200u; ++p) {
        pages[p].block_id = p;
        pages[p].start_token = static_cast<uint64_t>(p) * 16ull;
        pages[p].token_count = 16u;
        pages[p].attention_score = 0.05f;
        pages[p].tier = KvBlockTier::ProtectedRecent;
    }
    PagedKvPolicyConfig kv_pol = PagedKvPolicyConfig::disabled();
    kv_pol.enabled = true;
    kv_pol.target_ctx_tokens = kSeqLen200;
    kv_pol.max_resident_blocks = 200u;
    kv_pol.compressed_mode = KvCompressionMode::OctavePolar3_5;
    const auto kv_stats = apply_paged_kv_eviction_promotion(pages.data(), 200u, kSeqLen200, kv_pol);
    W4_CHECK(kv_stats.protected_sink_blocks == 8u);
    W4_CHECK(kv_stats.protected_recent_blocks == 128u);
    W4_CHECK(kv_stats.compressed_blocks == 64u);
    W4_CHECK(kv_stats.evicted_blocks == 0u);

    // 4c. Exact 256K & 512K 0-SSD VRAM & DDR5 RAM budgets across Linux & Win11
    const auto p1a = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx256K, TargetWeightQuant::Q5_K_M,
        KvCompressionMode::Q4_0, ProtectedWindowFormat::F16, true);
    W4_CHECK(p1a.fits_linux_1550gib);

    const auto p1b = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx256K, TargetWeightQuant::Q5_K_M,
        KvCompressionMode::OctavePolar3_5, ProtectedWindowFormat::F16, true);
    W4_CHECK(p1b.fits_linux_1550gib);
    W4_CHECK(p1b.fits_win11_1450gib);

    const auto p2a = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx512K, TargetWeightQuant::Q5_K_M,
        KvCompressionMode::OctavePolar3_0, ProtectedWindowFormat::Q8_0, true);
    W4_CHECK(p2a.total_kv_bytes < p2a.baseline_q8_kv_bytes);
    W4_CHECK(p2a.savings_vs_f16_bytes > 0);
    const auto p2a_nodraft = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx512K, TargetWeightQuant::Q5_K_M,
        KvCompressionMode::OctavePolar3_0, ProtectedWindowFormat::Q8_0, false);
    W4_CHECK(p2a_nodraft.fits_linux_1550gib);

    const auto p3a = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx512K, TargetWeightQuant::Q4_K_M_IQ4_NL,
        KvCompressionMode::Q4_0, ProtectedWindowFormat::Q8_0, true);
    W4_CHECK(p3a.fits_linux_1550gib);

    const auto p3b = evaluate_vram_budget(
        MiniCPM5OctaveSpec::kCtx512K, TargetWeightQuant::Q4_K_M_IQ4_NL,
        KvCompressionMode::OctavePolar3_0, ProtectedWindowFormat::Q8_0, true);
    W4_CHECK(p3b.fits_linux_1550gib);
    W4_CHECK(p3b.fits_win11_1450gib);

    // Elastic rebalancer strict 0-SSD & SwapUsed == 0 for 256K and 512K on both OSes
    for (MiniCpm5Platform plat : {MiniCpm5Platform::LinuxRocm102, MiniCpm5Platform::Win11Wddm}) {
        const MiniCpm5ElasticRebalancer rebalancer(MiniCpm5RebalanceConfig::for_platform(plat, true));
        for (uint32_t ctx : {262144u, 524288u}) {
            const auto plan = rebalancer.plan_for_context(ctx, MiniCpm5KvPrecision::Q4_0);
            W4_CHECK(plan.enabled && plan.valid && plan.vram_cap_ok && plan.zero_ssd_ok);
            W4_CHECK(plan.swap_used_bytes == 0ull);
            W4_CHECK(plan.ram_spill_bytes <= minicpm5_ram_spill_cap_bytes(plat));
            W4_NEAR(plan.delta_kld, 0.0, 1e-12);
        }
    }
}

// -----------------------------------------------------------------------------
// Suite 5: Zen 5 Core Pinning (Cores 0..6 Workers, Core 7 HIP) + MIRA Hot-Stage
// -----------------------------------------------------------------------------
void test_zen5_scheduler_and_mira_cache() {
    using namespace strata::kernels::minicpm5_zen5;
    using namespace strata::core;

    const auto pin = plan_ryzen7_9700x_core_pinning();
    W4_CHECK(pin.physical_cores == 8u);
    W4_CHECK(pin.worker_count == 7u);
    W4_CHECK(pin.worker_core_start == 0u && pin.worker_core_end == 6u);
    W4_CHECK(pin.gpu_hip_dispatch_core == 7u);
    W4_CHECK((pin.worker_affinity_mask & pin.gpu_affinity_mask) == 0ull);

    const auto spin_lin = plan_zen5_adaptive_spin(false);
    const auto spin_win = plan_zen5_adaptive_spin(true);
    W4_CHECK(spin_lin.hot_spin_iters > 0u);
    W4_CHECK(spin_win.yield_after_us < spin_lin.yield_after_us);

    // MIRA 85% HOT / 15% STAGE probationary cache promotion & eviction
    MiniCpm5MiraHotStageCache mira;
    MiniCpm5MiraConfig mcfg{};
    mcfg.enabled = true;
    mcfg.hot_ratio = 0.85;
    mcfg.promote_threshold = 2u;
    W4_CHECK(mira.init(100u, mcfg, 27u, 160u));
    W4_CHECK(mira.total_capacity() == 2700);
    W4_CHECK(mira.hot_capacity() == 2295);
    W4_CHECK(mira.stage_capacity() == 405);

    const auto miss_admit = mira.access(0u, 42u);
    W4_CHECK(!miss_admit.hit);
    W4_CHECK(miss_admit.admitted_to_stage);
    W4_CHECK(miss_admit.partition == MiniCpm5MiraPartition::Stage);

    const auto promote_hit = mira.access(0u, 42u);
    W4_CHECK(promote_hit.hit);
    W4_CHECK(promote_hit.promoted);
    W4_CHECK(promote_hit.partition == MiniCpm5MiraPartition::Hot);
}

}  // namespace

int main() {
    test_runtime_flags_and_default_off_kld();
    test_rdna3_wave32_fa_gated_router_and_dual_stream();
    test_dspark_adaptive_tree_and_lossless_verify();
    test_3tier_paged_kv_and_0ssd_budgets();
    test_zen5_scheduler_and_mira_cache();

    if (g_failures > 0) {
        std::fprintf(stderr, "minicpm5_wave4_opt_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("minicpm5_wave4_opt_test: ALL 5 SUITES PASSED\n");
    return 0;
}
