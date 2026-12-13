// engine/tests/adaptive_attention_autotuner_test.cpp
//
// Pack 26 Lane 6: Unit tests for Adaptive-Attention-AutoTuner
// (Universal Split-KV & Wave32/Warp32 Tile Auto-Tuner).

#include "strata/core/adaptive_attention_autotuner.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val == nullptr ? "" : val);
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

struct ScopedEnvGuard {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnvGuard(const char* k, const char* new_val) : key(k) {
        if (const char* cur = std::getenv(k); cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(k, new_val);
    }

    ~ScopedEnvGuard() {
        if (had_old) {
            set_env_var(key.c_str(), old_val.c_str());
        } else {
            set_env_var(key.c_str(), nullptr);
        }
    }
};

using namespace strata::core;

void test_dynamic_env_toggle() {
    ScopedEnvGuard guard(kAdaptiveAttnTuneEnvToggle, nullptr);
    CHECK(!adaptive_attn_autotune_enabled());

    set_env_var(kAdaptiveAttnTuneEnvToggle, "0");
    CHECK(!adaptive_attn_autotune_enabled());

    set_env_var(kAdaptiveAttnTuneEnvToggle, "");
    CHECK(!adaptive_attn_autotune_enabled());

    set_env_var(kAdaptiveAttnTuneEnvToggle, "true");
    CHECK(!adaptive_attn_autotune_enabled());

    set_env_var(kAdaptiveAttnTuneEnvToggle, "2");
    CHECK(!adaptive_attn_autotune_enabled());

    set_env_var(kAdaptiveAttnTuneEnvToggle, "1");
    CHECK(adaptive_attn_autotune_enabled());

    // Flip back to 0 to prove NEVER static-cached.
    set_env_var(kAdaptiveAttnTuneEnvToggle, "0");
    CHECK(!adaptive_attn_autotune_enabled());

    // Verify select_tile_if_enabled respects dynamic toggle.
    AdaptiveAttnTuneAutoTuner tuner;
    const auto arch = AdaptiveAttnTuneArchSpec::rx7800xt_gfx1101();
    AdaptiveAttnTuneGeometry geom{};
    geom.n_q_heads = 32u;
    geom.n_kv_heads = 8u;
    geom.head_dim = 128u;
    geom.seq_len = 4096u;
    geom.batch_size = 1u;

    const auto off_plan = tuner.select_tile_if_enabled(arch, geom);
    CHECK(off_plan.status == AdaptiveAttnTuneStatus::DisabledFallback);
    CHECK(off_plan.source == AdaptiveAttnTuneSelectionSource::DisabledBaseline);
    CHECK(!off_plan.env_enabled);
    CHECK(!off_plan.used_autotuner);
    CHECK(off_plan.chosen_score.feasible);
    CHECK(off_plan.chosen_score.lds_bytes <= kAdaptiveAttnTuneRx7800XtLdsBytes);

    set_env_var(kAdaptiveAttnTuneEnvToggle, "1");
    const auto on_plan = tuner.select_tile_if_enabled(arch, geom);
    CHECK(on_plan.status == AdaptiveAttnTuneStatus::Ok);
    CHECK(on_plan.env_enabled);
    CHECK(on_plan.used_autotuner);
    CHECK(on_plan.chosen_score.feasible);
}

void test_strict_policy_invariants() {
    ScopedEnvGuard g_toggle(kAdaptiveAttnTuneEnvToggle, "1");
    ScopedEnvGuard g_fp8(kAdaptiveAttnTuneEnvKvFp8, "0");
    ScopedEnvGuard g_hc(kAdaptiveAttnTuneEnvHcQ8, "0");
    ScopedEnvGuard g_ssd(kAdaptiveAttnTuneEnvAllowSsdSpill, "0");

    CHECK(adaptive_attn_tune_kv_fp8_policy_ok());
    CHECK(adaptive_attn_tune_hc_q8_policy_ok());
    CHECK(adaptive_attn_tune_zero_ssd_policy_ok());

    AdaptiveAttnTuneAutoTuner tuner;
    const auto rx = AdaptiveAttnTuneArchSpec::rx7800xt_gfx1101();
    AdaptiveAttnTuneGeometry geom{};
    geom.n_q_heads = 32u;
    geom.n_kv_heads = 8u;
    geom.head_dim = 128u;
    geom.seq_len = 2048u;
    geom.batch_size = 1u;

    // 1. Reject FP8 KV dtypes explicitly.
    geom.kv_dtype = AdaptiveAttnTuneKvDtype::Fp8E4M3;
    CHECK(tuner.validate_request(rx, geom) == AdaptiveAttnTuneStatus::RejectedFp8Kv);
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedFp8Kv);

    geom.kv_dtype = AdaptiveAttnTuneKvDtype::Fp8E5M2;
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedFp8Kv);

    // 2. Reject runtime STRATA_KV_FP8=1 even for FP16 geometry and even when autotune=0.
    geom.kv_dtype = AdaptiveAttnTuneKvDtype::Fp16;
    set_env_var(kAdaptiveAttnTuneEnvKvFp8, "1");
    CHECK(!adaptive_attn_tune_kv_fp8_policy_ok());
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedFp8Kv);
    set_env_var(kAdaptiveAttnTuneEnvToggle, "0");
    CHECK(tuner.select_tile_if_enabled(rx, geom).status == AdaptiveAttnTuneStatus::RejectedFp8Kv);
    set_env_var(kAdaptiveAttnTuneEnvKvFp8, "0");
    set_env_var(kAdaptiveAttnTuneEnvToggle, "1");

    // 3. Reject HC_Q8 via struct flag and env var.
    geom.enable_hc_q8 = true;
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedHcQ8);
    geom.enable_hc_q8 = false;

    set_env_var(kAdaptiveAttnTuneEnvHcQ8, "1");
    CHECK(!adaptive_attn_tune_hc_q8_policy_ok());
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedHcQ8);
    set_env_var(kAdaptiveAttnTuneEnvHcQ8, "0");

    // 4. Reject SSD spill (0-SSD PASS) via struct flag and env var.
    geom.allow_ssd_spill = true;
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedSsdSpill);
    geom.allow_ssd_spill = false;

    set_env_var(kAdaptiveAttnTuneEnvAllowSsdSpill, "1");
    CHECK(!adaptive_attn_tune_zero_ssd_policy_ok());
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedSsdSpill);
    set_env_var(kAdaptiveAttnTuneEnvAllowSsdSpill, "0");

    // 5. Valid FP16/BF16/Q8_0/Q4_0 pass cleanly.
    for (const auto dt : {AdaptiveAttnTuneKvDtype::Fp16,
                          AdaptiveAttnTuneKvDtype::Bf16,
                          AdaptiveAttnTuneKvDtype::Fp32,
                          AdaptiveAttnTuneKvDtype::Q8_0,
                          AdaptiveAttnTuneKvDtype::Q4_0}) {
        geom.kv_dtype = dt;
        const auto plan = tuner.select_tile(rx, geom);
        CHECK(plan.status == AdaptiveAttnTuneStatus::Ok);
        CHECK(plan.zero_ssd_pass);
        CHECK(plan.kv_fp8_disabled);
        CHECK(plan.hc_q8_disabled);
    }
}

void test_model_agnostic_geometries_and_odd_head_dims() {
    ScopedEnvGuard g_toggle(kAdaptiveAttnTuneEnvToggle, "1");
    AdaptiveAttnTuneAutoTuner tuner;
    const auto rx = AdaptiveAttnTuneArchSpec::rx7800xt_gfx1101();
    const auto rtx = AdaptiveAttnTuneArchSpec::rtx3060_sm86();

    struct GeomCase {
        std::uint32_t q_heads;
        std::uint32_t kv_heads;
        std::uint32_t head_dim;
        std::uint32_t seq_len;
        std::uint32_t batch;
        std::uint32_t q_len;
        AdaptiveAttnTuneLayout expected_layout;
    };

    const std::vector<GeomCase> cases = {
        {32u, 32u, 64u, 2048u, 1u, 1u, AdaptiveAttnTuneLayout::Mha},
        {32u, 8u, 80u, 4096u, 1u, 1u, AdaptiveAttnTuneLayout::Gqa},
        {40u, 8u, 96u, 8192u, 2u, 1u, AdaptiveAttnTuneLayout::Gqa},
        {32u, 8u, 128u, 16384u, 1u, 1u, AdaptiveAttnTuneLayout::Gqa},
        {24u, 4u, 192u, 4096u, 1u, 1u, AdaptiveAttnTuneLayout::Gqa},
        {16u, 2u, 256u, 8192u, 1u, 1u, AdaptiveAttnTuneLayout::Gqa},
        {32u, 1u, 128u, 8192u, 1u, 1u, AdaptiveAttnTuneLayout::Mqa},
        {16u, 1u, 80u, 4096u, 4u, 1u, AdaptiveAttnTuneLayout::Mqa},
        {1u, 1u, 64u, 1024u, 1u, 1u, AdaptiveAttnTuneLayout::SingleHead},
        {12u, 4u, 72u, 1024u, 1u, 128u, AdaptiveAttnTuneLayout::Gqa},   // Prefill + odd dim 72
        {16u, 4u, 320u, 2048u, 1u, 1u, AdaptiveAttnTuneLayout::Gqa},    // Future large odd dim 320
        {8u, 2u, 512u, 2048u, 1u, 1u, AdaptiveAttnTuneLayout::Gqa},     // Very large head dim 512
        {8u, 2u, 1024u, 1024u, 1u, 1u, AdaptiveAttnTuneLayout::Gqa},    // Max head dim 1024
    };

    for (const auto& c : cases) {
        AdaptiveAttnTuneGeometry geom{};
        geom.n_q_heads = c.q_heads;
        geom.n_kv_heads = c.kv_heads;
        geom.head_dim = c.head_dim;
        geom.seq_len = c.seq_len;
        geom.batch_size = c.batch;
        geom.q_len = c.q_len;

        CHECK(geom.classify_layout() == c.expected_layout);

        const auto rx_plan = tuner.select_tile(rx, geom);
        CHECK(rx_plan.status == AdaptiveAttnTuneStatus::Ok);
        CHECK(rx_plan.layout == c.expected_layout);
        CHECK(rx_plan.chosen_score.feasible);
        CHECK(rx_plan.chosen_score.lds_bytes <= kAdaptiveAttnTuneRx7800XtLdsBytes);
        CHECK(std::isfinite(rx_plan.effective_latency_us) && rx_plan.effective_latency_us > 0.0);
        CHECK(rx_plan.chosen_score.padded_head_dim >= c.head_dim);

        const auto rtx_plan = tuner.select_tile(rtx, geom);
        CHECK(rtx_plan.status == AdaptiveAttnTuneStatus::Ok);
        CHECK(rtx_plan.layout == c.expected_layout);
        CHECK(rtx_plan.chosen_score.feasible);
        CHECK(rtx_plan.chosen_score.lds_bytes <= kAdaptiveAttnTuneRtx3060SharedMemBytes);
        CHECK(std::isfinite(rtx_plan.effective_latency_us) && rtx_plan.effective_latency_us > 0.0);
    }

    // Verify bank-conflict-free padding on multiples of 64 vs non-multiples.
    CHECK(adaptive_attn_tune_detail::compute_padded_head_dim(64u) == 72u);
    CHECK(adaptive_attn_tune_detail::compute_padded_head_dim(80u) == 80u);
    CHECK(adaptive_attn_tune_detail::compute_padded_head_dim(96u) == 96u);
    CHECK(adaptive_attn_tune_detail::compute_padded_head_dim(128u) == 136u);
    CHECK(adaptive_attn_tune_detail::compute_padded_head_dim(192u) == 200u);
    CHECK(adaptive_attn_tune_detail::compute_padded_head_dim(256u) == 264u);

    // Invalid geometries must be rejected.
    AdaptiveAttnTuneGeometry bad{};
    bad.n_q_heads = 32u;
    bad.n_kv_heads = 6u;  // Not divisible
    bad.head_dim = 128u;
    bad.seq_len = 1024u;
    bad.batch_size = 1u;
    CHECK(tuner.select_tile(rx, bad).status == AdaptiveAttnTuneStatus::InvalidGeometry);

    bad.n_kv_heads = 8u;
    bad.head_dim = 0u;
    CHECK(tuner.select_tile(rx, bad).status == AdaptiveAttnTuneStatus::InvalidGeometry);

    bad.head_dim = kAdaptiveAttnTuneMaxHeadDim + 1u;
    CHECK(tuner.select_tile(rx, bad).status == AdaptiveAttnTuneStatus::InvalidGeometry);

    bad.head_dim = 128u;
    bad.seq_len = 0u;
    CHECK(tuner.select_tile(rx, bad).status == AdaptiveAttnTuneStatus::InvalidGeometry);
}

void test_hardware_lds_caps_split_kv_and_mall_residency() {
    AdaptiveAttnTuneAutoTuner tuner;
    const auto rx = AdaptiveAttnTuneArchSpec::rx7800xt_gfx1101();
    const auto rtx = AdaptiveAttnTuneArchSpec::rtx3060_sm86();

    // 1. Verify LDS cap difference between RX 7800 XT (64 KiB) and RTX 3060 (48 KiB).
    AdaptiveAttnTuneGeometry geom{};
    geom.n_q_heads = 32u;
    geom.n_kv_heads = 8u;
    geom.head_dim = 128u;
    geom.seq_len = 4096u;
    geom.batch_size = 1u;

    // tile_q=16 (decode -> 0 Q LDS), tile_kv=64, num_stages=2, padded_hd=136:
    // kv_lds = 4 * 64 * 136 * 2 = 69632 > 64 KiB -> infeasible on both.
    // tile_q=16, tile_kv=64, num_stages=1:
    // kv_lds = 2 * 64 * 136 * 2 = 34816 <= 48 KiB -> feasible on both.
    // tile_q=32 (Q LDS = 32*136*2 = 8704), tile_kv=32, num_stages=2 (KV = 4*32*136*2 = 34816) -> ~44 KiB <= 48 KiB.
    // tile_q=64 (Q LDS = 17408), tile_kv=64, num_stages=1 (KV = 34816) -> ~52 KiB: fits 64 KiB RX, exceeds 48 KiB RTX!
    const AdaptiveAttnTuneTileConfig big_lds_tile{64u, 64u, 1u, 1u};
    const auto rx_score = tuner.score_candidate(rx, geom, big_lds_tile);
    const auto rtx_score = tuner.score_candidate(rtx, geom, big_lds_tile);
    CHECK(rx_score.feasible);
    CHECK(rx_score.lds_bytes > kAdaptiveAttnTuneRtx3060SharedMemBytes);
    CHECK(rx_score.lds_bytes <= kAdaptiveAttnTuneRx7800XtLdsBytes);
    CHECK(!rtx_score.feasible);

    // 2. Verify Split-KV activates on low-CTA MQA long-context decode to saturate 60 CUs.
    AdaptiveAttnTuneGeometry mqa_long{};
    mqa_long.n_q_heads = 32u;
    mqa_long.n_kv_heads = 1u;
    mqa_long.head_dim = 128u;
    mqa_long.seq_len = 16384u;
    mqa_long.batch_size = 1u;
    mqa_long.q_len = 1u;

    const auto mqa_plan = tuner.select_tile(rx, mqa_long);
    CHECK(mqa_plan.status == AdaptiveAttnTuneStatus::Ok);
    CHECK(mqa_plan.chosen_tile.split_k > 1u);
    CHECK(mqa_plan.chosen_score.total_grid_ctas >= mqa_plan.chosen_tile.split_k);

    // 3. Verify MALL residency ratio reflects the 52 MiB RX 7800 XT MALL budget.
    AdaptiveAttnTuneGeometry small_kv{};
    small_kv.n_q_heads = 32u;
    small_kv.n_kv_heads = 8u;
    small_kv.head_dim = 128u;
    small_kv.seq_len = 2048u;  // 8 * 2 * 2048 * 128 * 2 = 8 MiB < 52 MiB -> ratio == 1.0
    small_kv.batch_size = 1u;

    AdaptiveAttnTuneGeometry huge_kv = small_kv;
    huge_kv.seq_len = 32768u;  // 128 MiB > 52 MiB -> ratio < 1.0

    const auto small_plan = tuner.select_tile(rx, small_kv);
    const auto huge_plan = tuner.select_tile(rx, huge_kv);
    CHECK(small_plan.chosen_score.mall_residency_ratio > 0.99);
    CHECK(huge_plan.chosen_score.mall_residency_ratio < 0.50);

    // 4. Verify custom future GPU architecture works and invalid arch fails cleanly.
    AdaptiveAttnTuneArchSpec future_gpu = AdaptiveAttnTuneArchSpec::rx7800xt_gfx1101();
    future_gpu.arch = AdaptiveAttnTuneArch::Custom;
    future_gpu.arch_name = "future_arch";
    future_gpu.compute_units = 96u;
    future_gpu.lds_bytes_per_block = 98304u;
    future_gpu.lds_bytes_per_cu = 98304u;
    CHECK(tuner.select_tile(future_gpu, mqa_long).status == AdaptiveAttnTuneStatus::Ok);

    AdaptiveAttnTuneArchSpec bad_arch = future_gpu;
    bad_arch.compute_units = 0u;
    CHECK(tuner.select_tile(bad_arch, mqa_long).status == AdaptiveAttnTuneStatus::InvalidArch);
}

void test_online_ema_feedback_cache_and_guards() {
    AdaptiveAttnTuneCacheOptions opts{};
    opts.max_shape_entries = 4u;
    opts.max_tiles_per_shape = 3u;
    opts.ema_alpha = 0.5;
    opts.min_samples_to_override = 2u;

    AdaptiveAttnTuneAutoTuner tuner(opts);
    const auto rx = AdaptiveAttnTuneArchSpec::rx7800xt_gfx1101();

    AdaptiveAttnTuneGeometry geom{};
    geom.n_q_heads = 32u;
    geom.n_kv_heads = 8u;
    geom.head_dim = 128u;
    geom.seq_len = 3000u;  // Quantizes to seq_len_bucket = 4096
    geom.batch_size = 1u;

    const auto initial_plan = tuner.select_tile(rx, geom);
    CHECK(initial_plan.status == AdaptiveAttnTuneStatus::Ok);
    CHECK(initial_plan.source == AdaptiveAttnTuneSelectionSource::Analytical);
    CHECK(tuner.cache_stats().cache_misses == 1u);

    // Pick a different feasible candidate tile and feed faster hardware measurements.
    const auto all_candidates = tuner.evaluate_candidates(rx, geom);
    CHECK(all_candidates.size() >= 3u);
    AdaptiveAttnTuneTileConfig alt_tile = all_candidates[1].tile;
    if (alt_tile == initial_plan.chosen_tile) {
        alt_tile = all_candidates[2].tile;
    }

    // NaN / Inf / <= 0 measurements must be rejected cleanly.
    CHECK(tuner.record_latency(rx, geom, alt_tile, std::numeric_limits<double>::quiet_NaN()) ==
          AdaptiveAttnTuneStatus::InvalidMeasurement);
    CHECK(tuner.record_latency(rx, geom, alt_tile, std::numeric_limits<double>::infinity()) ==
          AdaptiveAttnTuneStatus::InvalidMeasurement);
    CHECK(tuner.record_latency(rx, geom, alt_tile, -std::numeric_limits<double>::infinity()) ==
          AdaptiveAttnTuneStatus::InvalidMeasurement);
    CHECK(tuner.record_latency(rx, geom, alt_tile, 0.0) ==
          AdaptiveAttnTuneStatus::InvalidMeasurement);
    CHECK(tuner.record_latency(rx, geom, alt_tile, -12.5) ==
          AdaptiveAttnTuneStatus::InvalidMeasurement);
    CHECK(tuner.cache_stats().rejected_updates == 5u);
    CHECK(tuner.cache_stats().total_updates == 0u);

    // Infeasible tile (exceeds LDS) must also be rejected.
    const AdaptiveAttnTuneTileConfig impossible_tile{128u, 256u, 1u, 3u};
    CHECK(tuner.record_latency(rx, geom, impossible_tile, 10.0) ==
          AdaptiveAttnTuneStatus::NoFeasibleTile);

    // 1st valid sample: below min_samples_to_override (2), so analytical still wins.
    CHECK(tuner.record_latency(rx, geom, alt_tile, 20.0) == AdaptiveAttnTuneStatus::Ok);
    const auto after_one = tuner.select_tile(rx, geom);
    CHECK(after_one.source == AdaptiveAttnTuneSelectionSource::Analytical);

    // 2nd valid sample: EMA = 0.5 * 10.0 + 0.5 * 20.0 = 15.0 us, sample_count = 2 -> overrides!
    CHECK(tuner.record_latency(rx, geom, alt_tile, 10.0) == AdaptiveAttnTuneStatus::Ok);

    // Query with a nearby seq_len (3500 -> same quantized bucket 4096) to verify signature sharing.
    AdaptiveAttnTuneGeometry nearby_geom = geom;
    nearby_geom.seq_len = 3500u;
    CHECK(AdaptiveAttnTuneShapeKey::from_geometry(rx, geom) ==
          AdaptiveAttnTuneShapeKey::from_geometry(rx, nearby_geom));

    const auto refined_plan = tuner.select_tile(rx, nearby_geom);
    CHECK(refined_plan.status == AdaptiveAttnTuneStatus::Ok);
    CHECK(refined_plan.source == AdaptiveAttnTuneSelectionSource::EmaFeedbackCache);
    CHECK(refined_plan.chosen_tile == alt_tile);
    CHECK(std::fabs(refined_plan.effective_latency_us - 15.0) < 1e-9);
    CHECK(refined_plan.feedback_samples == 2u);

    // Verify lookup_best_feedback stats.
    AdaptiveAttnTuneFeedbackRecord rec{};
    CHECK(tuner.lookup_best_feedback(refined_plan.shape_key, rec));
    CHECK(rec.tile == alt_tile);
    CHECK(std::fabs(rec.min_latency_us - 10.0) < 1e-9);
    CHECK(std::fabs(rec.max_latency_us - 20.0) < 1e-9);
    CHECK(rec.sample_count == 2u);

    // Test bounded LRU cache eviction (max_shape_entries == 4).
    for (std::uint32_t i = 0u; i < 10u; ++i) {
        AdaptiveAttnTuneGeometry g = geom;
        g.n_q_heads = 8u + i * 8u;
        g.n_kv_heads = 8u;
        const auto p = tuner.select_tile(rx, g);
        CHECK(p.status == AdaptiveAttnTuneStatus::Ok);
        CHECK(tuner.record_latency(rx, g, p.chosen_tile, 25.0 + static_cast<double>(i)) ==
              AdaptiveAttnTuneStatus::Ok);
    }
    const auto stats = tuner.cache_stats();
    CHECK(stats.shape_entries <= 4u);
    CHECK(stats.evictions >= 6u);

    // Test per-shape tile cap (max_tiles_per_shape == 3).
    AdaptiveAttnTuneGeometry cap_geom = geom;
    cap_geom.n_q_heads = 16u;
    cap_geom.n_kv_heads = 4u;
    const auto cap_cands = tuner.evaluate_candidates(rx, cap_geom);
    CHECK(cap_cands.size() >= 5u);
    for (std::size_t i = 0u; i < 5u; ++i) {
        CHECK(tuner.record_latency(rx, cap_geom, cap_cands[i].tile,
                                   100.0 - static_cast<double>(i) * 10.0) ==
              AdaptiveAttnTuneStatus::Ok);
    }
    AdaptiveAttnTuneFeedbackRecord best_cap{};
    CHECK(tuner.lookup_best_feedback(AdaptiveAttnTuneShapeKey::from_geometry(rx, cap_geom),
                                     best_cap));
    CHECK(best_cap.tile == cap_cands[4].tile);
    CHECK(std::fabs(best_cap.ema_latency_us - 60.0) < 1e-9);

    tuner.clear_cache();
    CHECK(tuner.cache_stats().shape_entries == 0u);
    CHECK(tuner.cache_stats().total_tile_records == 0u);
}

void test_adversarial_overflow_enum_subnormal_and_zero_ssd_regressions() {
    ScopedEnvGuard g_toggle(kAdaptiveAttnTuneEnvToggle, "1");
    ScopedEnvGuard g_zssd(kAdaptiveAttnTuneEnvZeroSsdPass, "1");
    AdaptiveAttnTuneAutoTuner tuner;
    const auto rx = AdaptiveAttnTuneArchSpec::rx7800xt_gfx1101();

    // 1. ceil_div_u32 / align_up_u32 overflow safety at UINT32_MAX.
    constexpr std::uint32_t kMaxU32 = std::numeric_limits<std::uint32_t>::max();
    CHECK(adaptive_attn_tune_detail::ceil_div_u32(kMaxU32, 16u) == (1u + (kMaxU32 - 1u) / 16u));
    CHECK(adaptive_attn_tune_detail::align_up_u32(kMaxU32, 16u) == kMaxU32);
    CHECK(adaptive_attn_tune_detail::align_up_u32(kMaxU32, 256u) == kMaxU32);

    // 2. Huge caller-supplied tile_q / tile_kv must NEVER wrap uint32 LDS bytes below cap.
    AdaptiveAttnTuneGeometry geom{};
    geom.n_q_heads = 32u;
    geom.n_kv_heads = 8u;
    geom.head_dim = 128u;
    geom.seq_len = 4096u;
    geom.batch_size = 1u;

    const AdaptiveAttnTuneTileConfig wrap_split_tile{16u, 0x10000000u, 16u, 1u};
    CHECK(!tuner.score_candidate(rx, geom, wrap_split_tile).feasible);
    const AdaptiveAttnTuneTileConfig wrap_lds_tile{0x01000000u, 0x01000000u, 1u, 1u};
    CHECK(!tuner.score_candidate(rx, geom, wrap_lds_tile).feasible);

    // 3. Extreme geometry + large Custom CU count must not overflow raw_ctas or divide by zero.
    AdaptiveAttnTuneArchSpec huge_arch = rx;
    huge_arch.arch = AdaptiveAttnTuneArch::Custom;
    huge_arch.compute_units = 0x80000000u;
    AdaptiveAttnTuneGeometry huge_geom = geom;
    huge_geom.batch_size = 0x10000000u;
    huge_geom.q_len = 0x10000000u;
    const AdaptiveAttnTuneTileConfig small_tile{16u, 32u, 1u, 1u};
    const auto extreme_score = tuner.score_candidate(huge_arch, huge_geom, small_tile);
    CHECK(extreme_score.feasible);
    CHECK(extreme_score.total_grid_ctas == kMaxU32);
    CHECK(std::isfinite(extreme_score.wave_tail_efficiency));
    CHECK(std::isfinite(extreme_score.estimated_latency_us) && extreme_score.estimated_latency_us > 0.0);

    // 4. Unvalidated enum arch & subnormal float arch specs must be rejected.
    AdaptiveAttnTuneArchSpec bad_enum_arch = rx;
    bad_enum_arch.arch = static_cast<AdaptiveAttnTuneArch>(99u);
    CHECK(tuner.validate_request(bad_enum_arch, geom) == AdaptiveAttnTuneStatus::InvalidArch);

    AdaptiveAttnTuneArchSpec subnormal_arch = rx;
    subnormal_arch.mem_bandwidth_gbps = std::numeric_limits<double>::denorm_min();
    CHECK(tuner.validate_request(subnormal_arch, geom) == AdaptiveAttnTuneStatus::InvalidArch);

    // 5. Subnormal latency measurement must be rejected.
    CHECK(tuner.record_latency(rx, geom, small_tile, std::numeric_limits<double>::denorm_min()) ==
          AdaptiveAttnTuneStatus::InvalidMeasurement);

    // 6. STRATA_ZERO_SSD_PASS=0 must be rejected as RejectedSsdSpill.
    set_env_var(kAdaptiveAttnTuneEnvZeroSsdPass, "0");
    CHECK(!adaptive_attn_tune_zero_ssd_policy_ok());
    CHECK(tuner.select_tile(rx, geom).status == AdaptiveAttnTuneStatus::RejectedSsdSpill);
    set_env_var(kAdaptiveAttnTuneEnvZeroSsdPass, "1");
    CHECK(adaptive_attn_tune_zero_ssd_policy_ok());
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_strict_policy_invariants();
    test_model_agnostic_geometries_and_odd_head_dims();
    test_hardware_lds_caps_split_kv_and_mall_residency();
    test_online_ema_feedback_cache_and_guards();
    test_adversarial_overflow_enum_subnormal_and_zero_ssd_regressions();

    if (g_failures == 0) {
        std::printf("[PASS] adaptive_attention_autotuner_test: all tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] adaptive_attention_autotuner_test: %d failure(s)\n", g_failures);
    return 1;
}
