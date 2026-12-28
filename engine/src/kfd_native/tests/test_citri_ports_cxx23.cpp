#include "../../glimmer/hip/int8_wmma_prefill_64x64.hpp"
#include <chrono>
#include <limits>
#include "../kfd_chat_park.hpp"
#include "../kfd_http_server.hpp"
#include "../kfd_pf64_prefill.hpp"
#include "../kfd_sdma_pipeline.hpp"
#include "../kfd_shared_row_attn.hpp"
#include "../../glimmer/glimmer_dflash2_adaptive_width.hpp"
#include "../../glimmer/glimmer_muse_tool_parser.hpp"
#include "../../glimmer/glimmer_serve_prefix_reuse.hpp"
#include "../../glimmer/glimmer_w9_q4k_scale_probe_bf16_sel_gfx1101.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace strata::kfd;

static void test_gpu_state_clear_packets() {
    struct MockLayer { uint64_t k_cache; uint64_t v_cache; };
    std::vector<MockLayer> layers(strata::glimmer::GlimmerConfig::kNumLayers);
    uint64_t va = 0x1000000ull;
    for (uint32_t i = 0; i < strata::glimmer::GlimmerConfig::kNumLayers; ++i) {
        layers[i].k_cache = va; va += 0x10000ull;
        layers[i].v_cache = va; va += 0x10000ull;
    }
    const uint64_t draft_va = 0x8000000ull;
    const uint64_t swa_bytes = 4096u;
    const uint64_t global_bytes = 65536u;
    const uint64_t draft_bytes = 8192u;
    const auto plan = ChatParkPlan::build(layers, swa_bytes, global_bytes, draft_va, draft_bytes, 16);
    assert(plan.count == strata::glimmer::GlimmerConfig::kNumLayers * 2 + 1);

    const auto clr = plan.clear_packets(0x9000000ull, 42u, /*include_global=*/false);
    assert(clr.has_value());
    assert(clr->bytes_cleared > draft_bytes);
    assert(clr->count > 0u);
    assert((clr->words[0] & 0xFFu) == 11u); // SDMA v6 OP_CONST_FILL = 11

    // Unaligned fence must be rejected.
    assert(!plan.clear_packets(0x9000002ull, 42u, false).has_value());
    std::puts("[PASS] test_gpu_state_clear_packets");
}

static void test_background_snapshot_worker() {
    BackgroundSnapshotWorker worker;
    assert(worker.state() == StagingOwner::Idle);
    assert(can_transition_staging(StagingOwner::Failed, StagingOwner::Idle) == false);
    assert(can_transition_staging(StagingOwner::HostCopying, StagingOwner::GpuWriting) == false);

    std::atomic<int> copied{0};
    assert(worker.begin_snapshot_copy([&] { copied.fetch_add(1); }, /*fg=*/false));
    assert(worker.wait_idle());
    assert(copied.load() == 1);
    assert(worker.async_snapshots() == 1u);

    assert(worker.begin_snapshot_copy([&] { copied.fetch_add(10); }, /*fg=*/true));
    assert(copied.load() == 11);
    assert(worker.foreground_fallbacks() == 1u);
    assert(worker.state() == StagingOwner::Idle);

    worker.mark_failed();
    assert(worker.state() == StagingOwner::Failed);
    assert(!worker.wait_idle());
    assert(!worker.begin_snapshot_copy([&] { copied.fetch_add(100); }, false));
    assert(copied.load() == 11);
    std::puts("[PASS] test_background_snapshot_worker");
}

static void test_http_telemetry_json() {
    strata::kfd::http_serve::KfdServeStatus st;
    st.gpu_clears = 3u;
    st.async_snapshots = 5u;
    st.snapshot_fg_fallbacks = 1u;
    st.tool_namespace_remaps = 2u;
    const std::string json = st.to_json();
    assert(json.find("\"gpu_clears\":3") != std::string::npos);
    assert(json.find("\"async_snapshots\":5") != std::string::npos);
    assert(json.find("\"snapshot_fg_fallbacks\":1") != std::string::npos);
    assert(json.find("\"tool_namespace_remaps\":2") != std::string::npos);
    std::puts("[PASS] test_http_telemetry_json");
}

static void test_dflash2_pr25_cost_model() {
    using namespace strata::glimmer::adaptive_width;
    VerifyWidthCostConfig cfg;
    for (uint32_t pos = 0; pos <= 65536; pos += 512) {
        const float v8 = verify_ms(pos, false, cfg);
        const float v16 = verify_ms(pos, true, cfg);
        assert(v16 >= v8);
        if (pos > 0) {
            assert(v8 >= verify_ms(pos - 512, false, cfg));
            assert(v16 >= verify_ms(pos - 512, true, cfg));
        }
    }
    assert(trusted_prob(0.0f, 0, cfg) == 0.0f);
    assert(trusted_prob(1.0f, 0, cfg) == 1.0f);
    assert(trusted_prob(0.5f, 0, cfg) > 0.0f && trusted_prob(0.5f, 0, cfg) < 1.0f);

    // Moderate branch sum (0.08) triggers 16-row verify under PR #25's 0.308 ms RX7800XT gap.
    const float extra_probs[4] = {0.02f, 0.02f, 0.02f, 0.02f};
    const auto d = select_verify_width(0, extra_probs, false, 0.0f, 0.0975f, cfg);
    assert(d.width == kWidthFull);
    assert(!d.run_rest_lattice);

    // Zero branch gain stays at 8-row verify.
    const float zero_probs[2] = {0.0f, 0.0f};
    const auto d8 = select_verify_width(2048, zero_probs, false, 0.0f, 0.0975f, cfg);
    assert(d8.width == kWidthSmall);
    std::puts("[PASS] test_dflash2_pr25_cost_model");
}

static void test_prefill_int8_spec_and_pf384() {
    static_assert(kInt8Wmma64x64x128.lds_bytes_normal == 10496u);
    static_assert(kInt8Wmma64x64x128.lds_bytes_swiglu == 12544u);
    static_assert(kInt8Wmma64x64x128.lds_bytes_swiglu <= 32768u);
    static_assert(kInt8Wmma64x64x128.scratch_bytes == 0u);
    static_assert(single_tail_tile(350, false) == 0);
    static_assert(single_tail_tile(350, true) == 384);
    static_assert(pf64_tile_width(350, 512, false) == 512);
    static_assert(pf64_tile_width(350, 512, true) == 384);
    std::puts("[PASS] test_prefill_int8_spec_and_pf384");
}

static void test_swa_ring_chunk_helper() {
    const int32_t ring = 2080;
    const int32_t window = 2048;
    const int32_t chunk_keys = 32;
    for (int32_t last : {0, 15, 2079, 2080, 2095, 6247}) {
        const int32_t q_bottom = std::max(0, last - 15);
        const int32_t q_top = last;
        for (int32_t c = 0; c < ring; c += chunk_keys) {
            bool brute_any = false;
            bool brute_all = true;
            for (int32_t s = c; s < std::min(c + chunk_keys, ring); ++s) {
                const int32_t pos = SwaRingChunkHelper::position_of(s, last, ring);
                const bool in_range = (pos >= 0 && pos <= last);
                const bool vis = in_range && (pos <= q_top) && (q_bottom < pos + window);
                if (vis) brute_any = true;
                for (int32_t q = q_bottom; q <= q_top; ++q) {
                    if (!(in_range && pos <= q && q - pos < window)) brute_all = false;
                }
            }
            if (brute_any) {
                assert(SwaRingChunkHelper::chunk_visible(c, chunk_keys, last, ring, q_bottom, q_top, window));
            }
            if (SwaRingChunkHelper::chunk_is_whole(c, chunk_keys, last, ring, q_bottom, q_top, window)) {
                assert(brute_all);
            }
        }
    }
    std::puts("[PASS] test_swa_ring_chunk_helper");
}

static void test_q4k_row_strips_16() {
    using namespace strata::glimmer::w9_q4k_bf16;
    constexpr std::size_t rows = 16;
    constexpr std::size_t cols = 256;
    std::vector<BlockQ4K> uniform(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        uniform[r].d = fp32_to_fp16_rne(0.25f);
        uniform[r].dmin = fp32_to_fp16_rne(0.125f);
        std::array<uint8_t, kQ4KSubBlocks> sc, mn;
        sc.fill(static_cast<uint8_t>(r + 1));
        mn.fill(static_cast<uint8_t>(r % 5));
        pack_q4k_scales_mins_6bit(sc, mn, uniform[r].scales);
        for (std::size_t i = 0; i < kQ4KQuantBytes; ++i) {
            uniform[r].qs[i] = static_cast<uint8_t>((r + i) & 0xFFu);
        }
    }
    std::vector<uint32_t> dst(528, 0u);
    assert(repack_q4k_row_strips_16(uniform.data(), rows, cols, dst.data(), dst.size()) == 0);
    // Mixed block must return -2.
    auto mixed = uniform;
    std::array<uint8_t, kQ4KSubBlocks> sc{1, 2, 1, 1, 1, 1, 1, 1};
    std::array<uint8_t, kQ4KSubBlocks> mn{0, 0, 0, 0, 0, 0, 0, 0};
    pack_q4k_scales_mins_6bit(sc, mn, mixed[3].scales);
    assert(repack_q4k_row_strips_16(mixed.data(), rows, cols, dst.data(), dst.size()) == -2);
    // Misaligned dims must return -1.
    assert(repack_q4k_row_strips_16(uniform.data(), 15, cols, dst.data(), dst.size()) == -1);
    std::puts("[PASS] test_q4k_row_strips_16");
}

static void test_prefix_checkpoints_and_tool_namespace() {
    using namespace strata::glimmer::serve_prefix;
    const std::vector<int32_t> toks = {1, 2, 3, 99, 4, 5, 6};
    assert(compute_system_end(toks, 99) == 4U);
    assert(compute_system_end(toks, 777) == 0U);
    const auto qe = compute_question_edge(20000U, 0U, 4U);
    assert(qe.has_value() && *qe > 16384U && *qe < 20000U);
    assert((*qe - 16384U) % 512U == 0U);

    const std::vector<size_t> cps = {4U, 8192U, 16384U, 24576U};
    const auto kept = thin_checkpoints(cps, 32768U, 4U);
    assert(!kept.empty() && kept.front() == 4U && kept.back() == 32768U);

    using namespace strata::glimmer::muse_tool;
    const std::string_view tools[] = {"get_weather", "functions.get_time", "shell"};
    const auto r1 = resolve_tool_name("get_weather.get_weather", "get_weather", tools);
    assert(r1.has_value() && r1->name == "get_weather" && r1->remapped);
    const auto r2 = resolve_tool_name("get_time", "functions.get_time", tools);
    assert(r2.has_value() && r2->name == "functions.get_time" && r2->remapped);
    const auto r3 = resolve_tool_name("functions.get_weather", "", tools);
    assert(!r3.has_value());
    const auto r4 = resolve_tool_name("shell.execute", "shell", tools);
    assert(!r4.has_value());
    std::puts("[PASS] test_prefix_checkpoints_and_tool_namespace");
}

static void test_r1_adversarial_regressions() {
    // 1. BackgroundSnapshotWorker: mark_failed inside worker must NOT wake wait_idle before fn() finishes!
    {
        strata::kfd::BackgroundSnapshotWorker w;
        std::atomic<bool> fn_finished{false};
        assert(w.begin_snapshot_copy([&] {
            w.mark_failed();
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            fn_finished.store(true, std::memory_order_release);
        }, /*foreground_fallback=*/false));
        assert(!w.wait_idle());
        assert(fn_finished.load(std::memory_order_acquire));
        assert(w.state() == strata::kfd::StagingOwner::Failed);
    }

    // 2. SwaRingChunkHelper: wrapped earlier-run whole chunk + domain guards
    {
        using H = strata::kfd::SwaRingChunkHelper;
        assert(H::position_of(-1, 100, 2048) == -1);
        assert(H::position_of(0, -1, 2048) == -1);
        assert(H::position_of(0, 100, 0) == -1);
        assert(!H::chunk_visible(0, 0, 100, 2048, 90, 100, 2048));
        assert(!H::chunk_is_whole(0, 64, 100, 2048, 90, 100, 0));
        assert(H::chunk_is_whole(512, 64, 2500, 2048, 2000, 2500, 2048));
        assert(!H::chunk_is_whole(448, 64, 2500, 2048, 2000, 2500, 2048));
        assert(!H::chunk_is_whole(512, 64, 452, 2048, 400, 452, 2048));
    }

    // 3. PF384 planning consistency across effective_prefill_tile, single_wmma_tail, dual_prefill_tail
    {
        using namespace strata::kfd;
        assert(effective_prefill_tile(512, 350, true, true, true, true) == 512);
        assert(pf64_tile_width(350, 256, true) == 256);
        assert(pf64_tile_width(350, 512, true) == 384);
        assert(select_pf64_prefill_rows(400, 400, 512, true, true) == 384);
        assert(select_pf64_prefill_rows(400, 400, 384, true, true) == 256);
        assert(single_wmma_tail(320, 512, 512, true) == 320);
        const auto dt = dual_prefill_tail(360, 512, 512, true);
        assert(dt.live == 360 && dt.ms == 386);
    }

    // 4. DFlash-2 adaptive width: NaN/Inf/zero-pace/hysteresis clamp safety
    {
        using namespace strata::glimmer::adaptive_width;
        AdaptiveWidthConfig bad_cfg = make_default_config(true);
        bad_cfg.grow_threshold = 12.0f;
        AdaptiveDraftWidthController ctrl{bad_cfg};
        for (int i = 0; i < 20; ++i) (void)ctrl.record_round(1, kWidthFull);
        assert(ctrl.current_width(kWidthFull) == kWidthSmall);
        for (int i = 0; i < 30; ++i) (void)ctrl.record_round(kWidthSmall, kWidthSmall);
        assert(ctrl.current_width(kWidthFull) == kWidthFull);
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();
        assert(trusted_prob(nan_v, 0U) == 0.0f);
        assert(trusted_prob(1.0f - 1e-8f, 0U) <= 1.0f && std::isfinite(trusted_prob(1.0f - 1e-8f, 0U)));
        VerifyWidthCostConfig bad_cost{};
        bad_cost.init_pace_ms = 0.0f;
        const float extras[2] = {nan_v, inf_v};
        const auto d = select_verify_width(10000U, extras, true, nan_v, nan_v, bad_cost);
        assert(d.width == kWidthSmall || d.width == kWidthFull);
        assert(std::isfinite(d.est_ms));
    }

    // 5. Prefix reuse: zero spacing/align guard & thin_checkpoints exact spacing
    {
        using namespace strata::glimmer::serve_prefix;
        CheckpointScheduleConfig zero_cfg{};
        zero_cfg.spacing = 0U;
        assert(!compute_question_edge(20000U, 0U, 4U, zero_cfg).has_value());
        zero_cfg.spacing = 8192U;
        zero_cfg.question_edge_align = 0U;
        assert(!compute_question_edge(20000U, 0U, 4U, zero_cfg).has_value());

        const std::vector<size_t> cps = {8192U, 16384U, 24576U};
        const auto kept = thin_checkpoints(cps, 32768U, 0U);
        assert(kept.size() >= 3U && kept.back() == 32768U);
    }

    // 6. Tool parser: trailing dot must NOT match another trailing-dot tool
    {
        using namespace strata::glimmer::muse_tool;
        assert(last_segment("foo.").empty());
        assert(last_segment(".").empty());
        const std::string_view tools[] = {"bar."};
        assert(!resolve_tool_name("foo.", "bar.", tools).has_value());
    }

    // 7. INT8 WMMA 64x64 host reference with negative signed int8 values
    {
        using namespace strata::glimmer::hip::int8_wmma;
        std::vector<int8_t> a(64 * 128, -2);
        std::vector<int8_t> b(64 * 128, 3);
        std::vector<float> c(64 * 64, 0.0f);
        Int8WmmaPrefillArgs args{a.data(), b.data(), nullptr, nullptr, c.data(), 64, 64, 128};
        int8_wmma_prefill_host_ref(args);
        assert(c[0] == -768.0f && c[63 * 64 + 63] == -768.0f);
    }

    std::puts("[PASS] test_r1_adversarial_regressions");
}

int main() {
    test_gpu_state_clear_packets();
    test_background_snapshot_worker();
    test_http_telemetry_json();
    test_dflash2_pr25_cost_model();
    test_prefill_int8_spec_and_pf384();
    test_swa_ring_chunk_helper();
    test_q4k_row_strips_16();
    test_prefix_checkpoints_and_tool_namespace();
    test_r1_adversarial_regressions();
    std::puts("ALL 9 CITRI PORT C++23 TEST SUITES PASSED!");
    return 0;
}
