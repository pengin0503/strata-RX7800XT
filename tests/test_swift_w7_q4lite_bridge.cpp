// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w7_q4lite_bridge.cpp
//
// Host unit test for Wave 7 q4lite callsite wiring bridge:
//   engine/src/q4lite/swift_w7_q4lite_callsite_bridge_gfx1101.hpp
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I engine/src/q4lite tests/test_swift_w7_q4lite_bridge.cpp -o /tmp/test_swift_w7_q4lite_bridge && /tmp/test_swift_w7_q4lite_bridge

#include "swift_w7_q4lite_callsite_bridge_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace bridge = strata::q4lite::swift_w7_q4lite_bridge;
namespace gdn_w6 = strata::q4lite::swift_asm_gdn_state_w6;
namespace qsa_w6 = strata::q4lite::swift_rdna3_asm_qsa_k5v4_w6;
namespace head_w6 = strata::spec::swift_w6;
namespace persist_w6 = strata::kernels::swift_asm_persistent_w6;

static int g_tests_passed = 0;
static int g_tests_failed = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_tests_failed;                                                  \
            return false;                                                      \
        }                                                                      \
    } while (0)

struct ScopedEnv {
    const char* name;
    explicit ScopedEnv(const char* n, const char* val) : name(n) {
        if (val == nullptr) {
            unsetenv(name);
        } else {
            setenv(name, val, 1);
        }
        bridge::reset_cached_flags_for_test();
    }
    ~ScopedEnv() {
        unsetenv(name);
        bridge::reset_cached_flags_for_test();
    }
};

static bool clear_all_bridge_envs() {
    unsetenv("STRATA_SWIFT_W7_Q4LITE_WIRE");
    unsetenv("STRATA_KV_FP8");
    unsetenv("STRATA_HC_Q8");
    unsetenv("STRATA_SWIFT_ASM_GDN_STATE_W6");
    unsetenv("STRATA_SWIFT_ASM_QSA_K5V4_W6");
    unsetenv("STRATA_SWIFT_ASM_HEAD2BIT_W6");
    unsetenv("STRATA_SWIFT_ASM_PERSISTENT_W6");
    bridge::reset_cached_flags_for_test();
    return true;
}

static bool test_contract_and_env_flags() {
    clear_all_bridge_envs();

    // Default-ON when unset
    const auto st_def = bridge::query_contract_status();
    CHECK(st_def.master_wire_on, "master wire must default ON");
    CHECK(st_def.kv_fp8_zero, "STRATA_KV_FP8 unset must count as 0");
    CHECK(st_def.hc_q8_zero, "STRATA_HC_Q8 unset must count as 0");
    CHECK(st_def.gdn_on && st_def.qsa_on && st_def.head2bit_on && st_def.persistent_on,
          "all 4 bridges must default ON");
    CHECK(st_def.lds_bytes == 0u, "LDS must be 0 B");
    CHECK(st_def.scratch_bytes == 0u, "SCR must be 0 B");
    CHECK(st_def.dynamic_alloc_bytes == 0u, "dynamic alloc must be 0 B");

    // Master kill-switch
    {
        ScopedEnv e("STRATA_SWIFT_W7_Q4LITE_WIRE", "0");
        const auto st = bridge::query_contract_status();
        CHECK(!st.master_wire_on, "master wire must turn OFF on \"0\"");
        CHECK(!st.gdn_on && !st.qsa_on && !st.head2bit_on && !st.persistent_on,
              "master kill-switch must disable all 4 bridges");
    }

    // Forbidden mode guards: STRATA_KV_FP8=1 and STRATA_HC_Q8=1
    {
        ScopedEnv e("STRATA_KV_FP8", "1");
        const auto st = bridge::query_contract_status();
        CHECK(!st.kv_fp8_zero, "STRATA_KV_FP8=1 must fail safety check");
        CHECK(!st.gdn_on && !st.qsa_on && !st.head2bit_on && !st.persistent_on,
              "STRATA_KV_FP8=1 must disable bridges");
    }
    {
        ScopedEnv e("STRATA_HC_Q8", "1");
        const auto st = bridge::query_contract_status();
        CHECK(!st.hc_q8_zero, "STRATA_HC_Q8=1 must fail safety check");
        CHECK(!st.gdn_on && !st.qsa_on && !st.head2bit_on && !st.persistent_on,
              "STRATA_HC_Q8=1 must disable bridges");
    }

    // Individual Wave 6 kill-switches
    {
        ScopedEnv e("STRATA_SWIFT_ASM_GDN_STATE_W6", "0");
        CHECK(!bridge::gdn_bridge_enabled(), "GDN W6 kill-switch must disable bridge 1");
        CHECK(bridge::qsa_k5v4_bridge_enabled(), "GDN kill-switch must not affect QSA");
    }
    {
        ScopedEnv e("STRATA_SWIFT_ASM_QSA_K5V4_W6", "0");
        CHECK(!bridge::qsa_k5v4_bridge_enabled(), "QSA W6 kill-switch must disable bridge 2");
        CHECK(bridge::head2bit_bridge_enabled(), "QSA kill-switch must not affect head2bit");
    }
    {
        ScopedEnv e("STRATA_SWIFT_ASM_HEAD2BIT_W6", "0");
        CHECK(!bridge::head2bit_bridge_enabled(), "head2bit W6 kill-switch must disable bridge 3");
        CHECK(bridge::persistent_bridge_enabled(), "head2bit kill-switch must not affect persistent");
    }
    {
        ScopedEnv e("STRATA_SWIFT_ASM_PERSISTENT_W6", "0");
        CHECK(!bridge::persistent_bridge_enabled(), "persistent W6 kill-switch must disable bridge 4");
        CHECK(bridge::gdn_bridge_enabled(), "persistent kill-switch must not affect GDN");
    }

    std::printf("[PASS] test_contract_and_env_flags\n");
    return true;
}

static bool test_bridge_gdn_state_parity_and_killswitch() {
    clear_all_bridge_envs();

    constexpr int H = 2;
    constexpr int D = 32;
    constexpr int T = 3;
    const std::size_t state_sz = static_cast<std::size_t>(H) * D * D;
    const std::size_t vec_sz = static_cast<std::size_t>(T) * H * D;
    const std::size_t th_sz = static_cast<std::size_t>(T) * H;

    std::vector<float> s_init(state_sz), s_ref(state_sz), s_bridge(state_sz);
    std::vector<float> q(vec_sz), k(vec_sz), v(vec_sz);
    std::vector<float> a_vals(th_sz), b_vals(th_sz);
    std::vector<float> dt_bias(H), neg_exp_a_log(H);
    std::vector<float> y_ref(vec_sz, 0.0f), y_bridge(vec_sz, 0.0f);

    for (std::size_t i = 0; i < state_sz; ++i) {
        s_init[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.25f;
    }
    s_ref = s_init;
    s_bridge = s_init;
    for (std::size_t i = 0; i < vec_sz; ++i) {
        q[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.5f;
        k[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.5f;
        v[i] = std::cos(static_cast<float>(i) * 0.17f) * 0.5f;
    }
    for (std::size_t i = 0; i < th_sz; ++i) {
        a_vals[i] = -0.2f + 0.1f * static_cast<float>(i);
        b_vals[i] = 0.3f - 0.15f * static_cast<float>(i);
    }
    for (int h = 0; h < H; ++h) {
        dt_bias[static_cast<std::size_t>(h)] = 0.1f * static_cast<float>(h + 1);
        neg_exp_a_log[static_cast<std::size_t>(h)] = -0.5f - 0.25f * static_cast<float>(h);
    }

    // Reference direct call
    gdn_w6::swift_gdn_state_asm_w6_host_ref(
        s_ref.data(), q.data(), k.data(), v.data(),
        a_vals.data(), b_vals.data(), dt_bias.data(), neg_exp_a_log.data(),
        y_ref.data(), H, D, T);

    // Bridged call
    const bool ok = bridge::dispatch_gdn_state_w6_host(
        s_bridge.data(), q.data(), k.data(), v.data(),
        a_vals.data(), b_vals.data(), dt_bias.data(), neg_exp_a_log.data(),
        y_bridge.data(), H, D, T);
    CHECK(ok, "dispatch_gdn_state_w6_host must succeed when enabled");

    float max_y_err = 0.0f;
    float max_s_err = 0.0f;
    for (std::size_t i = 0; i < vec_sz; ++i) {
        CHECK(std::isfinite(y_bridge[i]), "GDN output must be finite");
        const float err = std::fabs(y_bridge[i] - y_ref[i]);
        if (err > max_y_err) max_y_err = err;
    }
    for (std::size_t i = 0; i < state_sz; ++i) {
        CHECK(std::isfinite(s_bridge[i]), "GDN state must be finite");
        const float err = std::fabs(s_bridge[i] - s_ref[i]);
        if (err > max_s_err) max_s_err = err;
    }
    CHECK(max_y_err == 0.0f, "GDN output must be bit-exact vs W6 host ref");
    CHECK(max_s_err == 0.0f, "GDN state must be bit-exact vs W6 host ref");

    // Kill-switch verification
    {
        ScopedEnv e("STRATA_SWIFT_W7_Q4LITE_WIRE", "0");
        const bool disabled = bridge::dispatch_gdn_state_w6_host(
            s_bridge.data(), q.data(), k.data(), v.data(),
            a_vals.data(), b_vals.data(), dt_bias.data(), neg_exp_a_log.data(),
            y_bridge.data(), H, D, T);
        CHECK(!disabled, "GDN dispatch must return false when master kill-switch is 0");
    }

    // Invalid geometry rejection
    CHECK(!bridge::dispatch_gdn_state_w6_host(
              s_bridge.data(), q.data(), k.data(), v.data(),
              a_vals.data(), b_vals.data(), dt_bias.data(), neg_exp_a_log.data(),
              y_bridge.data(), H, 33, T),
          "odd head_dim must be rejected");

    std::printf("[PASS] test_bridge_gdn_state_parity_and_killswitch (max_y_err=%.6g, max_s_err=%.6g)\n",
                static_cast<double>(max_y_err), static_cast<double>(max_s_err));
    return true;
}

static bool test_bridge_qsa_k5v4_parity_and_killswitch() {
    clear_all_bridge_envs();

    constexpr int n_tokens = 4;
    std::array<float, qsa_w6::kWaveSize> q{};
    for (int i = 0; i < qsa_w6::kWaveSize; ++i) {
        q[static_cast<std::size_t>(i)] = std::sin(static_cast<float>(i) * 0.23f) * 1.2f;
    }

    std::vector<uint32_t> k_packed(static_cast<std::size_t>(n_tokens) * qsa_w6::kK5Words, 0u);
    std::vector<uint32_t> v_packed(static_cast<std::size_t>(n_tokens) * qsa_w6::kV4Words, 0u);
    std::vector<float> k_scales(n_tokens, 0.0f);
    std::vector<float> v_scales(n_tokens, 0.0f);

    for (int t = 0; t < n_tokens; ++t) {
        std::array<uint8_t, qsa_w6::kBlockElems> k5_codes{};
        std::array<uint8_t, qsa_w6::kBlockElems> v4_codes{};
        for (int i = 0; i < qsa_w6::kBlockElems; ++i) {
            k5_codes[static_cast<std::size_t>(i)] = static_cast<uint8_t>((i * 7 + t * 5) & 0x1Fu);
            v4_codes[static_cast<std::size_t>(i)] = static_cast<uint8_t>((i * 3 + t * 2) & 0x0Fu);
        }
        qsa_w6::pack_k5_v4_block(
            k5_codes, v4_codes,
            k_packed.data() + t * qsa_w6::kK5Words,
            v_packed.data() + t * qsa_w6::kV4Words);
        k_scales[static_cast<std::size_t>(t)] = 0.05f * static_cast<float>(t + 1);
        v_scales[static_cast<std::size_t>(t)] = 0.1f * static_cast<float>(t + 1);
    }

    const float q_scale = 0.05f;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(qsa_w6::kWaveSize));

    const auto out_ref = qsa_w6::swift_qsa_k5v4_asm_w6_host(
        q, k_packed.data(), v_packed.data(), k_scales.data(), v_scales.data(),
        q_scale, inv_sqrt_d, n_tokens);

    std::array<float, qsa_w6::kWaveSize> out_bridge{};
    const bool ok = bridge::dispatch_qsa_k5v4_w6_host(
        q, k_packed.data(), v_packed.data(), k_scales.data(), v_scales.data(),
        q_scale, inv_sqrt_d, n_tokens, out_bridge);
    CHECK(ok, "dispatch_qsa_k5v4_w6_host must succeed when enabled");

    float max_err = 0.0f;
    for (int i = 0; i < qsa_w6::kWaveSize; ++i) {
        CHECK(std::isfinite(out_bridge[static_cast<std::size_t>(i)]), "QSA output must be finite");
        const float err = std::fabs(
            out_bridge[static_cast<std::size_t>(i)] - out_ref[static_cast<std::size_t>(i)]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err == 0.0f, "QSA output must be bit-exact vs W6 host ref");

    // Kill-switch verification
    {
        ScopedEnv e("STRATA_SWIFT_W7_Q4LITE_WIRE", "0");
        CHECK(!bridge::dispatch_qsa_k5v4_w6_host(
                  q, k_packed.data(), v_packed.data(), k_scales.data(), v_scales.data(),
                  q_scale, inv_sqrt_d, n_tokens, out_bridge),
              "QSA dispatch must return false when master kill-switch is 0");
    }

    std::printf("[PASS] test_bridge_qsa_k5v4_parity_and_killswitch (max_err=%.6g)\n",
                static_cast<double>(max_err));
    return true;
}

static bool test_bridge_head2bit_parity_and_killswitch() {
    clear_all_bridge_envs();

    // 1. Pre-scored Top-16 screening path (with ties and duplicate IDs)
    constexpr int m_slots = 2;
    constexpr int top_k = 128;
    std::vector<float> scores(static_cast<std::size_t>(m_slots) * top_k);
    std::vector<int32_t> ids(static_cast<std::size_t>(m_slots) * top_k);
    for (int s = 0; s < m_slots; ++s) {
        for (int i = 0; i < top_k; ++i) {
            const std::size_t idx = static_cast<std::size_t>(s) * top_k + static_cast<std::size_t>(i);
            scores[idx] = static_cast<float>((i * 13 + s * 7) % 50) * 0.5f;
            ids[idx] = (i == 10 || i == 20) ? 777 : (s * 1000 + i);
        }
    }

    std::vector<float> val_ref(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, 0.0f);
    std::vector<int32_t> tok_ref(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, -1);
    for (int s = 0; s < m_slots; ++s) {
        CHECK(head_w6::swift_head2bit_topk16_screen_host(
                  scores.data() + s * top_k,
                  ids.data() + s * top_k,
                  top_k,
                  val_ref.data() + s * head_w6::kTopKOut,
                  tok_ref.data() + s * head_w6::kTopKOut),
              "direct W6 topk16 ref must succeed");
    }

    std::vector<float> val_bridge(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, 0.0f);
    std::vector<int32_t> tok_bridge(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, -1);
    CHECK(bridge::dispatch_head2bit_topk16_w6_host(
              scores.data(), ids.data(), m_slots, top_k,
              val_bridge.data(), tok_bridge.data()),
          "dispatch_head2bit_topk16_w6_host must succeed");

    for (std::size_t i = 0; i < val_ref.size(); ++i) {
        CHECK(val_bridge[i] == val_ref[i], "head2bit topk16 value must be bit-exact");
        CHECK(tok_bridge[i] == tok_ref[i], "head2bit topk16 token id must be bit-exact");
    }

    // 2. Full 2-bit packed scoring + Top-16 screening path
    constexpr int pk = 64;
    constexpr int n_words = 2;
    std::vector<uint32_t> w2bit(static_cast<std::size_t>(m_slots) * pk * n_words);
    std::vector<uint32_t> act_i8x4(static_cast<std::size_t>(m_slots) * n_words * 4u);
    std::vector<float> d_w(static_cast<std::size_t>(m_slots) * pk, 0.25f);
    std::vector<float> d_act(m_slots, 0.125f);
    std::vector<float> zero_w(static_cast<std::size_t>(m_slots) * pk, 1.5f);
    std::vector<int32_t> sum_act(m_slots, 3);
    std::vector<int32_t> cand_ids(static_cast<std::size_t>(m_slots) * pk);

    for (std::size_t i = 0; i < w2bit.size(); ++i) {
        w2bit[i] = static_cast<uint32_t>(0x1B6CE493u ^ (static_cast<uint32_t>(i) * 2654435761u));
    }
    for (std::size_t i = 0; i < act_i8x4.size(); ++i) {
        act_i8x4[i] = head_w6::pack_4xi8(
            static_cast<int8_t>((i + 1) & 7),
            static_cast<int8_t>(-static_cast<int>((i + 2) & 7)),
            static_cast<int8_t>((i + 3) & 7),
            static_cast<int8_t>(-static_cast<int>((i + 4) & 7)));
    }
    for (std::size_t i = 0; i < cand_ids.size(); ++i) {
        cand_ids[i] = static_cast<int32_t>(100 + i);
    }

    std::vector<float> pv_ref(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, 0.0f);
    std::vector<int32_t> pt_ref(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, -1);
    std::vector<float> pv_br(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, 0.0f);
    std::vector<int32_t> pt_br(static_cast<std::size_t>(m_slots) * head_w6::kTopKOut, -1);

    CHECK(head_w6::swift_head2bit_screen_host_ref(
              w2bit.data(), act_i8x4.data(), d_w.data(), d_act.data(), zero_w.data(),
              sum_act.data(), cand_ids.data(), pv_ref.data(), pt_ref.data(),
              m_slots, pk, n_words),
          "direct W6 packed head2bit ref must succeed");
    CHECK(bridge::dispatch_head2bit_screen_w6_host(
              w2bit.data(), act_i8x4.data(), d_w.data(), d_act.data(), zero_w.data(),
              sum_act.data(), cand_ids.data(), pv_br.data(), pt_br.data(),
              m_slots, pk, n_words),
          "dispatch_head2bit_screen_w6_host must succeed");

    for (std::size_t i = 0; i < pv_ref.size(); ++i) {
        CHECK(pv_br[i] == pv_ref[i], "head2bit packed value must be bit-exact");
        CHECK(pt_br[i] == pt_ref[i], "head2bit packed token id must be bit-exact");
    }

    // Kill-switch check
    {
        ScopedEnv e("STRATA_SWIFT_W7_Q4LITE_WIRE", "0");
        CHECK(!bridge::dispatch_head2bit_topk16_w6_host(
                  scores.data(), ids.data(), m_slots, top_k,
                  val_bridge.data(), tok_bridge.data()),
              "head2bit topk16 dispatch must return false when master kill-switch is 0");
        CHECK(!bridge::dispatch_head2bit_screen_w6_host(
                  w2bit.data(), act_i8x4.data(), d_w.data(), d_act.data(), zero_w.data(),
                  sum_act.data(), cand_ids.data(), pv_br.data(), pt_br.data(),
                  m_slots, pk, n_words),
              "head2bit packed dispatch must return false when master kill-switch is 0");
    }

    std::printf("[PASS] test_bridge_head2bit_parity_and_killswitch (topk16+packed exact match)\n");
    return true;
}

static bool test_bridge_persistent_dispatch_and_killswitch() {
    clear_all_bridge_envs();

    persist_w6::PersistentRing60CuPlan plan{};
    CHECK(bridge::prepare_persistent_ring_plan(plan, /*waves_per_cu=*/4u, /*num_layers=*/4u),
          "prepare_persistent_ring_plan must succeed");
    CHECK(plan.validate(), "prepared ring plan must be valid");
    CHECK((reinterpret_cast<std::uintptr_t>(&plan) % persist_w6::kSlabAlignmentBytes) == 0u,
          "ring plan must be 256-byte aligned");

    // Epoch stepping
    uint64_t seen_epoch = 0u;
    CHECK(bridge::dispatch_persistent_epoch_step(plan, &seen_epoch),
          "epoch step must succeed");
    CHECK(seen_epoch == 1u && plan.epoch == 2u, "epoch must advance monotonically from 1 to 2");

    // Uniform 60-CU simulation
    persist_w6::PersistentSimConfig cfg_u{};
    cfg_u.cost_model = persist_w6::TileCostModel::Uniform;
    persist_w6::PersistentSimResult res_u{};
    CHECK(bridge::dispatch_persistent_60cu_sim_host(plan, cfg_u, res_u),
          "uniform 60-CU simulation must succeed");
    CHECK(res_u.ok && res_u.duplicate_claims == 0u && res_u.lost_tiles == 0u &&
              res_u.epoch_strictly_monotonic && res_u.stage_order_preserved,
          "uniform sim must have exact-once tile coverage and monotonic epochs");

    // SkewedHeavyTail 60-CU simulation
    persist_w6::PersistentSimConfig cfg_s{};
    cfg_s.cost_model = persist_w6::TileCostModel::SkewedHeavyTail;
    cfg_s.skew_factor = 16u;
    persist_w6::PersistentSimResult res_s{};
    CHECK(bridge::dispatch_persistent_60cu_sim_host(plan, cfg_s, res_s),
          "skewed 60-CU simulation must succeed");
    CHECK(res_s.ok && res_s.duplicate_claims == 0u && res_s.lost_tiles == 0u &&
              res_s.epoch_strictly_monotonic && res_s.stage_order_preserved,
          "skewed sim must have exact-once tile coverage and monotonic epochs");

    // Kill-switch check
    {
        ScopedEnv e("STRATA_SWIFT_W7_Q4LITE_WIRE", "0");
        CHECK(!bridge::prepare_persistent_ring_plan(plan, 4u, 4u),
              "prepare_persistent_ring_plan must return false when master kill-switch is 0");
        CHECK(!bridge::dispatch_persistent_epoch_step(plan, &seen_epoch),
              "dispatch_persistent_epoch_step must return false when master kill-switch is 0");
        CHECK(!bridge::dispatch_persistent_60cu_sim_host(plan, cfg_u, res_u),
              "dispatch_persistent_60cu_sim_host must return false when master kill-switch is 0");
    }

    std::printf("[PASS] test_bridge_persistent_dispatch_and_killswitch "
                "(uniform_tiles=%llu, skewed_tiles=%llu, dup=0, lost=0)\n",
                static_cast<unsigned long long>(res_u.total_tiles_executed),
                static_cast<unsigned long long>(res_s.total_tiles_executed));
    return true;
}

int main() {
    auto run = [](bool (*fn)()) {
        if (fn()) {
            ++g_tests_passed;
        }
    };

    run(test_contract_and_env_flags);
    run(test_bridge_gdn_state_parity_and_killswitch);
    run(test_bridge_qsa_k5v4_parity_and_killswitch);
    run(test_bridge_head2bit_parity_and_killswitch);
    run(test_bridge_persistent_dispatch_and_killswitch);

    std::printf("\nSUMMARY: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
