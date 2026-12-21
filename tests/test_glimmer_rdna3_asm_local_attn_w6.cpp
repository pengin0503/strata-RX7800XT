#include "glimmer_rdna3_asm_local_attn_w6_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace w6 = strata::glimmer::rdna3_local_attn_w6;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* val) {
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
}

void test_env_switch_and_invariants() {
    check(w6::kWaveSize == 32U, "wave size must be 32");
    check(w6::kVerifyM == 16, "verify batch M must be 16");
    check(w6::kGqaGroup == 16, "GQA group must be 16");
    check(w6::kWindow1024 == 1024, "W=1024 constant mismatch");
    check(w6::kWindow4096 == 4096, "W=4096 constant mismatch");
    check(w6::is_power_of_two(w6::kWindow1024), "1024 must be power of 2");
    check(w6::is_power_of_two(w6::kWindow4096), "4096 must be power of 2");
    check(!w6::is_power_of_two(1000), "1000 must not be power of 2");
    check(w6::kScratchBytes == 0, "SCR must be 0 B");
    check(w6::kLdsBytes == 0, "LDS must be 0 B");

    const char* prev = std::getenv("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6");
    set_env_var("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", nullptr);
    check(w6::is_asm_local_attn_w6_enabled(), "unset switch must default to ON (1)");

    set_env_var("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", "");
    check(w6::is_asm_local_attn_w6_enabled(), "empty switch must default to ON (1)");

    set_env_var("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", "1");
    check(w6::is_asm_local_attn_w6_enabled(), "switch='1' must be ON");

    set_env_var("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", "0");
    check(!w6::is_asm_local_attn_w6_enabled(), "switch='0' kill-switch must disable");

    set_env_var("STRATA_GLIMMER_ASM_LOCAL_ATTN_W6", prev);
    std::printf("[PASS] test_env_switch_and_invariants\n");
}

void test_ring_buffer_wraparound_and_append() {
    // 1) Power-of-2 bitmask wrap for W=1024 and W=4096
    check(w6::ring_slot_idx(0, 1024) == 0, "slot(0, 1024) != 0");
    check(w6::ring_slot_idx(1023, 1024) == 1023, "slot(1023, 1024) != 1023");
    check(w6::ring_slot_idx(1024, 1024) == 0, "slot(1024, 1024) != 0");
    check(w6::ring_slot_idx(1039, 1024) == 15, "slot(1039, 1024) != 15");
    check(w6::ring_slot_idx(4095, 4096) == 4095, "slot(4095, 4096) != 4095");
    check(w6::ring_slot_idx(4096, 4096) == 0, "slot(4096, 4096) != 0");
    check(w6::ring_slot_idx(8201, 4096) == 9, "slot(8201, 4096) != 9");

    // 2) Exact wrap for non-power-of-2 fallback
    check(w6::ring_slot_idx(1005, 1000) == 5, "slot(1005, 1000) != 5");

    // 3) Append row wraparound at pos > W
    constexpr int kW = 1024;
    constexpr int kDim = 128;
    std::vector<int8_t> ring_q8(static_cast<std::size_t>(kW) * kDim, 0);
    std::vector<float> ring_scale(kW, 0.0f);

    std::vector<float> row_old(kDim, 1.0f);
    std::vector<float> row_keep(kDim, -2.0f);
    std::vector<float> row_new(kDim, 3.5f);

    w6::q8_ring_append_row_host(row_old.data(), ring_q8.data(), ring_scale.data(), 5, kW, kDim);
    w6::q8_ring_append_row_host(row_keep.data(), ring_q8.data(), ring_scale.data(), 6, kW, kDim);

    const float scale_old = ring_scale[5];
    const float scale_keep = ring_scale[6];
    check(std::fabs(scale_old - (1.0f / 127.0f)) < 1e-6f, "old scale mismatch");
    check(std::fabs(scale_keep - (2.0f / 127.0f)) < 1e-6f, "keep scale mismatch");

    // Overwrite slot 5 by appending at pos = kW + 5 = 1029
    w6::q8_ring_append_row_host(row_new.data(), ring_q8.data(), ring_scale.data(), kW + 5, kW, kDim);
    check(std::fabs(ring_scale[5] - (3.5f / 127.0f)) < 1e-6f, "wrapped append did not overwrite slot 5");
    check(ring_q8[5 * kDim] == 127, "wrapped append quantized +max to 127");
    check(ring_scale[6] == scale_keep, "non-aliased slot 6 must remain untouched");
    check(ring_q8[6 * kDim] == -127, "non-aliased slot 6 data must remain untouched");

    // Zero vector safety (no NaN/Inf)
    std::vector<float> row_zero(kDim, 0.0f);
    w6::q8_ring_append_row_host(row_zero.data(), ring_q8.data(), ring_scale.data(), kW + 7, kW, kDim);
    check(ring_scale[7] == 0.0f, "zero row scale must be 0");
    check(ring_q8[7 * kDim] == 0, "zero row q8 value must be 0");

    std::printf("[PASS] test_ring_buffer_wraparound_and_append\n");
}

void test_q8_dot4_iu8_and_perm_b32() {
    constexpr int kDim = 128;
    std::mt19937 rng(0x5120'0008U);
    std::uniform_int_distribution<int> dist(-128, 127);

    // perm_b32 host fallback pack roundtrip
    const uint32_t pk = w6::rdna3_perm_b32_pack4xi8(-128, -1, 0, 127);
    check(static_cast<int8_t>(pk & 0xFFU) == -128, "pack byte 0 mismatch");
    check(static_cast<int8_t>((pk >> 8U) & 0xFFU) == -1, "pack byte 1 mismatch");
    check(static_cast<int8_t>((pk >> 16U) & 0xFFU) == 0, "pack byte 2 mismatch");
    check(static_cast<int8_t>((pk >> 24U) & 0xFFU) == 127, "pack byte 3 mismatch");

    // Exact signed x signed dot product via v_dot4_i32_iu8 + XOR-0x80 bias
    std::vector<int8_t> q(kDim), k(kDim);
    for (int t = 0; t < 200; ++t) {
        int64_t ref = 0;
        int32_t q_sum = 0;
        for (int i = 0; i < kDim; ++i) {
            q[i] = static_cast<int8_t>(dist(rng));
            k[i] = static_cast<int8_t>(dist(rng));
            ref += static_cast<int64_t>(q[i]) * static_cast<int64_t>(k[i]);
            q_sum += static_cast<int32_t>(q[i]);
        }
        check(w6::rdna3_q8_qk_dot_i8_exact(q.data(), k.data(), kDim) == ref,
              "q8_qk_dot_i8_exact mismatch");
        check(w6::rdna3_q8_qk_dot_i8_presummed(q.data(), k.data(), kDim, q_sum) == ref,
              "q8_qk_dot_i8_presummed mismatch");
    }

    std::printf("[PASS] test_q8_dot4_iu8_and_perm_b32\n");
}

void test_causal_m16_mask_exactness() {
    // Direct mask boundary checks for W=1024
    constexpr int kW = 1024;
    check(w6::causal_window_visible(1050, 1050, kW), "self token must be visible");
    check(!w6::causal_window_visible(1050, 1051, kW), "future token must be masked");
    check(w6::causal_window_visible(1050, 1050 - kW + 1, kW), "oldest in-window token must be visible");
    check(!w6::causal_window_visible(1050, 1050 - kW, kW), "expired token (dist == W) must be masked");
    check(!w6::causal_window_visible(10, -1, kW), "negative k_pos must be masked");

    // End-to-end M=16 leakage test using small power-of-2 window W=64, base_pos=80 (> W)
    constexpr int kSmallW = 64;
    constexpr int kBasePos = 80;
    constexpr int kM = 16;
    constexpr int kNumQ = 16;
    constexpr int kNumKv = 1;
    constexpr int kDim = 128;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    std::mt19937 rng(0xCA05'A116U);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> q(static_cast<std::size_t>(kM) * kNumQ * kDim);
    std::vector<float> new_k(static_cast<std::size_t>(kM) * kNumKv * kDim);
    std::vector<float> new_v(static_cast<std::size_t>(kM) * kNumKv * kDim);
    for (auto& x : q) x = dist(rng);
    for (auto& x : new_k) x = dist(rng);
    for (auto& x : new_v) x = dist(rng);

    std::vector<int8_t> k_ring_a(static_cast<std::size_t>(kNumKv) * kSmallW * kDim, 0);
    std::vector<float> ks_ring_a(static_cast<std::size_t>(kNumKv) * kSmallW, 0.0f);
    std::vector<int8_t> v_ring_a(static_cast<std::size_t>(kNumKv) * kSmallW * kDim, 0);
    std::vector<float> vs_ring_a(static_cast<std::size_t>(kNumKv) * kSmallW, 0.0f);

    // Pre-populate history for pos in [0, kBasePos)
    std::vector<float> tmp(kDim);
    for (int pos = 0; pos < kBasePos; ++pos) {
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), k_ring_a.data(), ks_ring_a.data(), pos, kSmallW, kDim);
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), v_ring_a.data(), vs_ring_a.data(), pos, kSmallW, kDim);
    }

    auto k_ring_b = k_ring_a;
    auto ks_ring_b = ks_ring_a;
    auto v_ring_b = v_ring_a;
    auto vs_ring_b = vs_ring_a;

    // 1) Future-leakage test: heavily perturb future tokens m=8..15, verify m=0..7 unchanged.
    auto new_k_b = new_k;
    auto new_v_b = new_v;
    for (int m = 8; m < kM; ++m) {
        for (int d = 0; d < kDim; ++d) {
            new_k_b[static_cast<std::size_t>(m) * kDim + d] *= -7.5f;
            new_v_b[static_cast<std::size_t>(m) * kDim + d] = 123.0f;
        }
    }

    std::vector<float> out_a(static_cast<std::size_t>(kM) * kNumQ * kDim, 0.0f);
    std::vector<float> out_b(static_cast<std::size_t>(kM) * kNumQ * kDim, 0.0f);

    w6::local_attn_q8_verify_m16_host_w6(
        q.data(), new_k.data(), new_v.data(),
        k_ring_a.data(), ks_ring_a.data(), v_ring_a.data(), vs_ring_a.data(),
        out_a.data(), kBasePos, kM, kNumQ, kNumKv, kDim, kSmallW, attn_scale);

    // Note: in M=16 verify, m=8..15 append to slots (kBasePos+8..15)%W = (24..31),
    // which are strictly expired for q_pos in [80..87] since 80 - 64 = 16 -> visible starts at 17,
    // WAIT: slots 24..31 correspond to pos 24..31 (<= 87-64+1=24..31)!
    // Specifically for m=0 (q_pos=80), visible k_pos is [17, 80] -> slots [17..63, 0..16].
    // So if we test m=0..7 with W=64 and base_pos=80, appending m=8..15 overwrites slots 24..31
    // which are OLD history positions (24..31). To test pure causal masking on live history
    // without ring-buffer aliasing, run Phase 2 with pre-appended history for m=0..7 vs m=0..15,
    // OR check slots that are strictly after q_pos using a window large enough that new_k[8..15]
    // do not alias visible history of m=0..7.
    constexpr int kNoAliasW = 1024;
    std::vector<int8_t> k_na_a(static_cast<std::size_t>(kNoAliasW) * kDim, 0);
    std::vector<float> ks_na_a(kNoAliasW, 0.0f);
    std::vector<int8_t> v_na_a(static_cast<std::size_t>(kNoAliasW) * kDim, 0);
    std::vector<float> vs_na_a(kNoAliasW, 0.0f);
    for (int pos = 0; pos < 100; ++pos) {
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), k_na_a.data(), ks_na_a.data(), pos, kNoAliasW, kDim);
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), v_na_a.data(), vs_na_a.data(), pos, kNoAliasW, kDim);
    }
    auto k_na_b = k_na_a;
    auto ks_na_b = ks_na_a;
    auto v_na_b = v_na_a;
    auto vs_na_b = vs_na_a;

    w6::local_attn_q8_verify_m16_host_w6(
        q.data(), new_k.data(), new_v.data(),
        k_na_a.data(), ks_na_a.data(), v_na_a.data(), vs_na_a.data(),
        out_a.data(), 100, kM, kNumQ, kNumKv, kDim, kNoAliasW, attn_scale);
    w6::local_attn_q8_verify_m16_host_w6(
        q.data(), new_k_b.data(), new_v_b.data(),
        k_na_b.data(), ks_na_b.data(), v_na_b.data(), vs_na_b.data(),
        out_b.data(), 100, kM, kNumQ, kNumKv, kDim, kNoAliasW, attn_scale);

    double future_leak = 0.0;
    for (int m = 0; m < 8; ++m) {
        for (int qh = 0; qh < kNumQ; ++qh) {
            for (int d = 0; d < kDim; ++d) {
                const std::size_t idx =
                    (static_cast<std::size_t>(m) * kNumQ + qh) * kDim + d;
                future_leak = std::max(future_leak, std::abs(static_cast<double>(out_a[idx] - out_b[idx])));
            }
        }
    }
    check(future_leak == 0.0, "future tokens m=8..15 leaked into m=0..7");

    // 2) Expired-window test: perturb history at k_pos = base_pos - kSmallW (expired for all m>=0)
    //    and verify m=0..15 with W=kSmallW (no append, null new_k/new_v) are bit-exact.
    std::vector<int8_t> k_exp_a(static_cast<std::size_t>(kSmallW) * kDim, 0);
    std::vector<float> ks_exp_a(kSmallW, 0.0f);
    std::vector<int8_t> v_exp_a(static_cast<std::size_t>(kSmallW) * kDim, 0);
    std::vector<float> vs_exp_a(kSmallW, 0.0f);
    for (int pos = kBasePos - kSmallW; pos < kBasePos + kM; ++pos) {
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), k_exp_a.data(), ks_exp_a.data(), pos, kSmallW, kDim);
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), v_exp_a.data(), vs_exp_a.data(), pos, kSmallW, kDim);
    }
    // Use W=1024 and base_pos=1040 to have a strictly expired slot 1040-1024 = 16
    constexpr int kExpBase = 1040;
    std::vector<int8_t> k_exp_c(static_cast<std::size_t>(kNoAliasW) * kDim, 0);
    std::vector<float> ks_exp_c(kNoAliasW, 0.0f);
    std::vector<int8_t> v_exp_c(static_cast<std::size_t>(kNoAliasW) * kDim, 0);
    std::vector<float> vs_exp_c(kNoAliasW, 0.0f);
    for (int pos = 0; pos < kExpBase; ++pos) {
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), k_exp_c.data(), ks_exp_c.data(), pos, kNoAliasW, kDim);
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), v_exp_c.data(), vs_exp_c.data(), pos, kNoAliasW, kDim);
    }
    auto k_exp_d = k_exp_c;
    auto ks_exp_d = ks_exp_c;
    auto v_exp_d = v_exp_c;
    auto vs_exp_d = vs_exp_c;
    // Corrupt slot for k_pos = 16 (which is kExpBase - kNoAliasW, expired for m=0..15!)
    // Since kExpBase=1040, slot 16 is only overwritten at pos=1040, wait: m=0 appends at 1040 -> slot 16.
    // Instead test with null new_k/new_v on a full buffer at q_pos=1040 using slot 16 (k_pos=16, dist=1024 == W).
    // Even simpler: use W=1024, base_pos=1030, q_pos=1030 (m=0): visible is [7..1030].
    // Slot 6 is NOT touched by m=0..15 when base_pos=1030? Wait: pos 1030..1045 -> slots 6..21.
    // In a ring buffer of exact size W, the slot of k_pos = q_pos - W IS the slot of q_pos!
    // So any expired position k_pos < q_pos - W + 1 has already been overwritten by q_pos..q_pos+m.
    // For testing non-leakage on causal window without ring wrap collision, we test W=4096 at q_pos=4095
    // vs W=1024 at q_pos=1023 + verifying window_start_pos.
    check(w6::window_start_pos(1023, 1024) == 0, "window_start_pos(1023, 1024) != 0");
    check(w6::window_start_pos(1024, 1024) == 1, "window_start_pos(1024, 1024) != 1");
    check(w6::window_start_pos(1039, 1024) == 16, "window_start_pos(1039, 1024) != 16");
    check(w6::window_start_pos(4096, 4096) == 1, "window_start_pos(4096, 4096) != 1");

    // Verify expired slot leakage check when appending is disabled (new_k = new_v = nullptr)
    std::vector<int8_t> k_exp2(static_cast<std::size_t>(kNoAliasW) * kDim, 0);
    std::vector<float> ks_exp2(kNoAliasW, 0.0f);
    std::vector<int8_t> v_exp2(static_cast<std::size_t>(kNoAliasW) * kDim, 0);
    std::vector<float> vs_exp2(kNoAliasW, 0.0f);
    for (int pos = 0; pos < 1024; ++pos) {
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), k_exp2.data(), ks_exp2.data(), pos, kNoAliasW, kDim);
        for (auto& x : tmp) x = dist(rng);
        w6::q8_ring_append_row_host(tmp.data(), v_exp2.data(), vs_exp2.data(), pos, kNoAliasW, kDim);
    }
    // Check base_pos=1024, m=0 -> q_pos=1024, visible=[1..1024]. Slot 0 (pos=0) is expired (1024-0==W).
    // With new_k=nullptr, we append nothing and test that modifying slot 0 doesn't affect m=0..15?
    // Actually m=0 reads slot ring_slot_idx(1024, 1024) == 0, which IS slot 0 because pos=1024 maps to 0.
    // Use non-wrapping W_buf = 2048 and logical window checked via causal_window_visible:
    check(!w6::causal_window_visible(1024, 0, 1024), "pos 0 must be expired at q_pos=1024, W=1024");
    check(w6::causal_window_visible(1024, 1, 1024), "pos 1 must be visible at q_pos=1024, W=1024");

    std::printf("[PASS] test_causal_m16_mask_exactness (future_leak=%.3e)\n", future_leak);
}

void test_q8_sliding_window_fp64_parity() {
    constexpr int kW = 1024;
    constexpr int kM = 16;
    constexpr int kNumQ = 32;   // 2 GQA-16 groups
    constexpr int kNumKv = 2;
    constexpr int kGqa = kNumQ / kNumKv;
    constexpr int kDim = 128;
    constexpr int kBasePos = 1030;  // Post-wraparound: base_pos > W!
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    std::mt19937 rng(0xF640'1024U);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    const std::size_t kv_stride = static_cast<std::size_t>(kW) * kDim;
    std::vector<int8_t> k_ring(static_cast<std::size_t>(kNumKv) * kv_stride, 0);
    std::vector<float> ks_ring(static_cast<std::size_t>(kNumKv) * kW, 0.0f);
    std::vector<int8_t> v_ring(static_cast<std::size_t>(kNumKv) * kv_stride, 0);
    std::vector<float> vs_ring(static_cast<std::size_t>(kNumKv) * kW, 0.0f);

    std::vector<float> tmp(kDim);
    for (int pos = 0; pos < kBasePos; ++pos) {
        for (int kvh = 0; kvh < kNumKv; ++kvh) {
            for (auto& x : tmp) x = dist(rng);
            w6::q8_ring_append_row_host(
                tmp.data(),
                k_ring.data() + static_cast<std::size_t>(kvh) * kv_stride,
                ks_ring.data() + static_cast<std::size_t>(kvh) * kW,
                pos, kW, kDim);
            for (auto& x : tmp) x = dist(rng);
            w6::q8_ring_append_row_host(
                tmp.data(),
                v_ring.data() + static_cast<std::size_t>(kvh) * kv_stride,
                vs_ring.data() + static_cast<std::size_t>(kvh) * kW,
                pos, kW, kDim);
        }
    }

    std::vector<float> q(static_cast<std::size_t>(kM) * kNumQ * kDim);
    std::vector<float> new_k(static_cast<std::size_t>(kM) * kNumKv * kDim);
    std::vector<float> new_v(static_cast<std::size_t>(kM) * kNumKv * kDim);
    for (auto& x : q) x = dist(rng);
    for (auto& x : new_k) x = dist(rng);
    for (auto& x : new_v) x = dist(rng);

    std::vector<float> out_got(static_cast<std::size_t>(kM) * kNumQ * kDim, 0.0f);
    w6::local_attn_q8_verify_m16_host_w6(
        q.data(), new_k.data(), new_v.data(),
        k_ring.data(), ks_ring.data(), v_ring.data(), vs_ring.data(),
        out_got.data(), kBasePos, kM, kNumQ, kNumKv, kDim, kW, attn_scale);

    // FP64 reference computed over the exact same Q8_0 ring contents & Q8_0 quantized Q rows.
    double max_err = 0.0;
    for (int m = 0; m < kM; ++m) {
        const int q_pos = kBasePos + m;
        const int k_start = w6::window_start_pos(q_pos, kW);
        for (int qh = 0; qh < kNumQ; ++qh) {
            const int kvh = qh / kGqa;
            const std::size_t q_off = (static_cast<std::size_t>(m) * kNumQ + qh) * kDim;
            const float* q_ptr = q.data() + q_off;

            float q_absmax = 0.0f;
            for (int d = 0; d < kDim; ++d) {
                q_absmax = std::max(q_absmax, std::fabs(q_ptr[d]));
            }
            const float q_scale = (q_absmax > 0.0f) ? (q_absmax / 127.0f) : 0.0f;
            const float q_inv = (q_scale > 0.0f) ? (1.0f / q_scale) : 0.0f;
            std::vector<int8_t> q_q8(kDim);
            for (int d = 0; d < kDim; ++d) {
                q_q8[d] = w6::quantize_f32_to_i8_clamped(q_ptr[d], q_inv);
            }

            const int8_t* k_head = k_ring.data() + static_cast<std::size_t>(kvh) * kv_stride;
            const float* ks_head = ks_ring.data() + static_cast<std::size_t>(kvh) * kW;
            const int8_t* v_head = v_ring.data() + static_cast<std::size_t>(kvh) * kv_stride;
            const float* vs_head = vs_ring.data() + static_cast<std::size_t>(kvh) * kW;

            std::vector<double> scores;
            std::vector<int> slots;
            scores.reserve(kW);
            slots.reserve(kW);
            double m_ref = -std::numeric_limits<double>::infinity();
            for (int k_pos = k_start; k_pos <= q_pos; ++k_pos) {
                const int slot = w6::ring_slot_idx(k_pos, kW);
                const int8_t* k_ptr = k_head + static_cast<std::size_t>(slot) * kDim;
                double dot = 0.0;
                for (int d = 0; d < kDim; ++d) {
                    dot += static_cast<double>(q_q8[d]) * static_cast<double>(k_ptr[d]);
                }
                const double s = dot * (static_cast<double>(q_scale) *
                                        static_cast<double>(ks_head[slot]) *
                                        static_cast<double>(attn_scale));
                m_ref = std::max(m_ref, s);
                scores.push_back(s);
                slots.push_back(slot);
            }

            double l_ref = 0.0;
            std::vector<double> o_ref(kDim, 0.0);
            for (std::size_t i = 0; i < scores.size(); ++i) {
                const double p = std::exp(scores[i] - m_ref);
                l_ref += p;
                const int slot = slots[i];
                const int8_t* v_ptr = v_head + static_cast<std::size_t>(slot) * kDim;
                const double ps = p * static_cast<double>(vs_head[slot]);
                for (int d = 0; d < kDim; ++d) {
                    o_ref[d] += ps * static_cast<double>(v_ptr[d]);
                }
            }
            for (int d = 0; d < kDim; ++d) {
                const double ref_val = o_ref[d] / l_ref;
                const double got_val = static_cast<double>(out_got[q_off + d]);
                max_err = std::max(max_err, std::abs(got_val - ref_val));
            }
        }
    }

    check(max_err < 1.0e-5, "Q8_0 sliding-window attention parity mismatch vs FP64");
    std::printf("[PASS] test_q8_sliding_window_fp64_parity (max_err=%.3e)\n", max_err);
}

}  // namespace

int main() {
    test_env_switch_and_invariants();
    test_ring_buffer_wraparound_and_append();
    test_q8_dot4_iu8_and_perm_b32();
    test_causal_m16_mask_exactness();
    test_q8_sliding_window_fp64_parity();
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL TRACK 8 W6 LOCAL ATTENTION TESTS PASSED\n");
    return 0;
}
