// tests/test_speed_quality_s11p34.cpp
// Wave s11p34: Standalone C++20 Speed + Numerical Quality Microbenchmark & Regression Gate.
// Compiles cleanly under -std=c++20 -O2 -Wall -Wextra -Werror (and ASan/UBSan).

#include "core/kv_disk_quality.hpp"
#include "core/verify_logprob_rows.hpp"
#include "glimmer/glimmer_dflash2_adaptive_tree.hpp"
#include "glimmer/glimmer_dflash2_speculative.hpp"
#include "glimmer/glimmer_gpu_sampler.hpp"
#include "glimmer/glimmer_kv_page_compactor.hpp"
#include "glimmer/glimmer_mtp_tree_spec.hpp"
#include "glimmer/glimmer_prefix_radix_cache.hpp"
#include "glimmer/glimmer_q8_1_quant_fast.hpp"
#include "glimmer/glimmer_quant_dequant.hpp"
#include "glimmer/glimmer_radix_topk_safe_sample.hpp"
#include "glimmer/glimmer_turboquant_kv.hpp"
#include "glimmer/glimmer_vocab_shortlist_lmhead.hpp"
#include "kernels/hip/gdn_numerical_guard_gfx1101.hpp"
#include "kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

uint32_t ref_crc32c_1byte(const void* data, size_t len, uint32_t seed = 0u) noexcept {
    static const std::array<uint32_t, 256> tbl = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~seed;
    for (size_t i = 0; i < len; ++i) crc = tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    return ~crc;
}

uint16_t ref_fp32_to_fp16_rne(float f) noexcept {
    if (!std::isfinite(f) || f == 0.0f) return 0U;
    uint32_t bits = 0U;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16U) & 0x8000U);
    const int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127;
    uint32_t mant = bits & 0x7FFFFFU;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFU);
    if (exp < -25) return 0U;
    if (exp < -14) {
        mant |= 0x800000U;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t half = 1U << (shift - 1U);
        const uint32_t rem = mant & ((1U << shift) - 1U);
        uint32_t sub = mant >> shift;
        if (rem > half || (rem == half && (sub & 1U) != 0U)) ++sub;
        return (sub == 0U) ? 0U : static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
    }
    uint32_t hexp = static_cast<uint32_t>(exp + 15);
    uint32_t hmant = mant >> 13U;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (hmant & 1U) != 0U)) {
        ++hmant;
        if (hmant == 0x400U) {
            hmant = 0U;
            ++hexp;
            if (hexp >= 31U) return static_cast<uint16_t>(sign | 0x7BFFU);
        }
    }
    return static_cast<uint16_t>(sign | (hexp << 10U) | hmant);
}

void test_1_crc32c_and_kv_codec() {
    using namespace strata::kernels;
    // Standard Castagnoli check vector "123456789" -> 0xE3069283
    const char* vec = "123456789";
    expect_true(kv_disk_crc32c(vec, 9) == 0xE3069283u, "CRC32C check vector 123456789");

    // Bit-exact vs 1-byte reference across all tail lengths 0..127 and 4096 B
    std::vector<uint8_t> buf(4096);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    for (size_t len = 0; len <= 127; ++len) {
        const uint32_t got = kv_disk_crc32c(buf.data(), len, 0x12345678u);
        const uint32_t exp = ref_crc32c_1byte(buf.data(), len, 0x12345678u);
        expect_true(got == exp, "CRC32C bit-exact tail length");
    }
    expect_true(kv_disk_crc32c(buf.data(), 4096) == ref_crc32c_1byte(buf.data(), 4096),
                "CRC32C bit-exact 4KiB");

    // Throughput benchmark: 4096 B x 2048 = 8 MiB
    constexpr int kCrcIters = 2048;
    uint32_t sink_crc = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kCrcIters; ++it) {
        sink_crc ^= kv_disk_crc32c(buf.data(), buf.size(), static_cast<uint32_t>(it));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double crc_sec = std::chrono::duration<double>(t1 - t0).count();
    const double crc_gbs = (static_cast<double>(kCrcIters) * 4096.0) / (crc_sec * 1e9);

    // K8V4-WHT-Asym quality + throughput
    std::array<int8_t, 2048> v_in{};
    for (size_t i = 0; i < 2048; ++i) {
        int v = static_cast<int>((i * 29u) % 21u) - 10;
        if ((i % 32u) == 7u) v = (i % 64u == 7u) ? 120 : -118;  // heavy-tailed outlier channel
        v_in[i] = static_cast<int8_t>(v);
    }
    std::array<uint8_t, kKvDiskV4CodeBytes> v_code{};
    std::array<KvDiskV4GroupMeta, kKvDiskV4GroupsPerBlock> metas{};
    std::array<int8_t, 2048> v_dec{};
    kv_disk_encode_v4_wht_asym(v_in.data(), v_code.data(), metas.data());
    kv_disk_decode_v4_wht_asym(v_code.data(), metas.data(), v_dec.data());

    double sq = 0.0;
    for (size_t i = 0; i < 2048; ++i) {
        const double d = static_cast<double>(v_in[i]) - static_cast<double>(v_dec[i]);
        sq += d * d;
    }
    const double rmse = std::sqrt(sq / 2048.0);
    expect_true(rmse < 2.0, "K8V4-WHT-Asym outlier RMSE < 2.0");

    constexpr int kCodecIters = 1024;
    const auto te0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kCodecIters; ++it) {
        kv_disk_encode_v4_wht_asym(v_in.data(), v_code.data(), metas.data());
    }
    const auto te1 = std::chrono::steady_clock::now();
    const double enc_gbs = (static_cast<double>(kCodecIters) * 2048.0) /
                           (std::chrono::duration<double>(te1 - te0).count() * 1e9);

    const auto td0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kCodecIters; ++it) {
        kv_disk_decode_v4_wht_asym(v_code.data(), metas.data(), v_dec.data());
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double dec_gbs = (static_cast<double>(kCodecIters) * 2048.0) /
                           (std::chrono::duration<double>(td1 - td0).count() * 1e9);

    std::printf("[s11p34] CRC32C=%.2f GB/s (sink=%u) | V4-WHT-Asym enc=%.2f GB/s dec=%.2f GB/s rmse=%.4f\n",
                crc_gbs, static_cast<unsigned>(sink_crc), enc_gbs, dec_gbs, rmse);
}

void test_2_cody_waite_rope_and_gdn() {
    // 1M-token RoPE phase accuracy (pure FP32 Cody-Waite vs FP64 mod 2*pi)
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    constexpr int64_t kPos = 1000000;
    double max_err = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double freq_d = std::pow(1000000.0, -static_cast<double>(2 * i) / 128.0);
        const float freq_hi = static_cast<float>(freq_d);
        const float freq_lo = static_cast<float>(freq_d - static_cast<double>(freq_hi));
        const float ang_cw = strata::kernels::hip_fused_t7::rope_angle_cody_waite_f32(kPos, freq_hi, freq_lo);
        const double ang_ref = std::remainder(static_cast<double>(kPos) * freq_d, kTwoPi);
        double diff = std::fabs(static_cast<double>(ang_cw) - ang_ref);
        if (diff > kTwoPi * 0.5) diff = std::fabs(diff - kTwoPi);
        if (diff > max_err) max_err = diff;
    }
    expect_true(max_err < 1e-6, "Pure-FP32 Cody-Waite RoPE 1M-token max phase error < 1e-6 rad");

    // GDN Cody-Waite decay accuracy across [-80, 0]
    double max_rel = 0.0;
    for (int k = 0; k <= 800; ++k) {
        const float g = -0.1f * static_cast<float>(k);
        const float got = strata::kernels::gdn_num::safe_gdn_decay(g);
        const double ref = std::exp(static_cast<double>(g));
        expect_true(got >= 0.0f && got <= 1.0f, "GDN decay contractive in [0, 1]");
        if (ref > 1e-34) {
            const double rel = std::fabs(static_cast<double>(got) - ref) / ref;
            if (rel > max_rel) max_rel = rel;
        }
    }
    expect_true(max_rel < 2e-6, "GDN Cody-Waite decay relative error < 2e-6");
    expect_true(strata::kernels::gdn_num::safe_gdn_decay(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
                "GDN decay NaN -> 0");
    std::printf("[s11p34] RoPE-1M Cody-Waite max_err=%.3e rad | GDN-decay max_rel=%.3e\n", max_err, max_rel);
}

void test_3_q8_1_avx2_and_fp16_rne() {
    using namespace strata::glimmer::q8_fast;
    std::vector<float> x(2048);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.5f;
    }
    std::vector<uint8_t> out((x.size() / 32U) * 36U);
    expect_true(quantize_row_q8_1_fast(x, out), "Q8_1 fast quantize succeeded");
    expect_true(verify_q8_1_sum_invariant(out, x.size()), "Q8_1 sum invariant verified");

    // Branchless FP32 -> FP16 RNE exactness vs reference across edge + random values
    const float edge_vals[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 65504.0f, -65504.0f, 70000.0f, -70000.0f,
        6.103515625e-5f, 3.0517578125e-5f, 5.9604644775390625e-8f, 1e-9f,
        1.00048828125f, 1.00146484375f,
        std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()
    };
    for (float v : edge_vals) {
        const uint16_t got = strata::glimmer::quant::fp32_to_fp16_safe(v);
        const uint16_t ref = ref_fp32_to_fp16_rne(v);
        expect_true(got == ref, "Branchless FP16 RNE edge exact match");
    }
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-200.0f, 200.0f);
    for (int i = 0; i < 4096; ++i) {
        const float v = dist(rng);
        expect_true(strata::glimmer::quant::fp32_to_fp16_safe(v) == ref_fp32_to_fp16_rne(v),
                    "Branchless FP16 RNE random exact match");
    }
}

void test_4_speculative_and_sampler() {
    using namespace strata::glimmer;
    // P0 DFlash-2 hook layer alignment with DFlash2Config::kTargetLayerIds
    expect_true(dflash2::kDefaultHookLayers == DFlash2Config::kTargetLayerIds,
                "DFlash-2 kDefaultHookLayers matches DFlash2Config::kTargetLayerIds");
    dflash2::DeviceHookRingState ring{};
    for (size_t i = 0; i < DFlash2Config::kNumHookLayers; ++i) {
        expect_true(ring.hook_layers[i] == DFlash2Config::kTargetLayerIds[i],
                    "DeviceHookRingState::hook_layers aligned");
    }

    // DFlash-2 O(V) cursor verification + zero-probability strict rejection
    dflash2::DraftBlock draft{};
    draft.draft_len = 2U;
    draft.tokens[0] = 1U;
    draft.tokens[1] = 2U;
    draft.proposal_dists[0].count = 2U;
    draft.proposal_dists[0].token_ids[0] = 1U;
    draft.proposal_dists[0].probs[0] = 0.8f;
    draft.proposal_dists[0].token_ids[1] = 0U;
    draft.proposal_dists[0].probs[1] = 0.2f;
    draft.proposal_dists[1].count = 1U;
    draft.proposal_dists[1].token_ids[0] = 2U;
    draft.proposal_dists[1].probs[0] = 1.0f;

    std::vector<std::vector<float>> target_probs = {
        {0.5f, 0.0f, 0.5f, 0.0f},  // p[tok=1] == 0.0 -> MUST reject
        {0.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f}
    };
    dflash2::DraftSamplingParams sp{};
    sp.temperature = 1.0f;
    std::mt19937_64 rng(7);
    std::array<std::span<const float>, 3> target_spans = {target_probs[0], target_probs[1], target_probs[2]};
    const auto vres = dflash2::verify_block_lossless(10U, draft, target_spans, sp, rng);
    expect_true(vres.accepted_count == 0U, "DFlash-2 zero-prob token rejected");
    expect_true(vres.bonus_token == 0U || vres.bonus_token == 2U, "DFlash-2 residual bonus valid");

    // Radix Top-K greedy O(n) fast-path vs top-k=1
    constexpr size_t kVocab = 32768;
    std::vector<float> logits(kVocab, -2.0f);
    logits[12345] = 9.5f;
    logits[7] = std::numeric_limits<float>::quiet_NaN();
    const auto t0 = std::chrono::steady_clock::now();
    const auto greedy = safe_topk_topp_normalize(logits.data(), kVocab, 64U, 0.9f, 0.05f, 0.0f);
    const auto t1 = std::chrono::steady_clock::now();
    const double greedy_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    expect_true(greedy.indices.size() == 1U && greedy.indices[0] == 12345U, "Radix greedy fast-path argmax");
    expect_true(greedy.sanitized_count == 1U, "Radix greedy fast-path tracks sanitized_count");

    // Sampler repetition penalty deduplication
    std::vector<float> rep_logits = {4.0f, 4.0f, -2.0f};
    const std::array<int32_t, 4> dup_recent = {0, 0, 0, 1};
    gpu_sampler::detail::apply_repetition_penalty(rep_logits, dup_recent, 2.0f);
    expect_true(std::fabs(rep_logits[0] - 2.0f) < 1e-6f && std::fabs(rep_logits[1] - 2.0f) < 1e-6f,
                "Repetition penalty deduplicates repeated recent tokens");

    // verify_logprob_rows fail-fast on NaN
    const float bad_row[4] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 2.0f, 3.0f};
    const int32_t tgt[1] = {1};
    std::string err;
    FILE* tmp = std::tmpfile();
    expect_true(tmp != nullptr, "tmpfile open");
    if (tmp != nullptr) {
        const bool ok = strata::core::detail::write_logprob_rows(bad_row, 4, tgt, 1, 0, -1, 1, tmp, err);
        expect_true(!ok, "write_logprob_rows fails fast on NaN maxv");
        std::fclose(tmp);
    }

    std::printf("[s11p34] Radix greedy 32k vocab=%.1f us\n", greedy_us);
}

void test_5_turboquant_and_runtime() {
    using namespace strata::glimmer::turboquant;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::array<float, kHeadDim> q{};
    for (float& v : q) v = nd(rng);

    constexpr size_t kNumKeys = 256;
    std::vector<BlockTurbo3_0> keys3(kNumKeys);
    std::vector<BlockTurbo4_0> keys4(kNumKeys);
    std::array<float, kHeadDim> kvec{};
    for (size_t i = 0; i < kNumKeys; ++i) {
        for (float& v : kvec) v = nd(rng);
        quantize_turbo3_0(kvec.data(), keys3[i]);
        quantize_turbo4_0(kvec.data(), keys4[i]);
    }

    // Verify PreparedTurboQuery exact parity with dot_q_turbo3_k / dot_q_turbo4_k
    const auto pq = prepare_turbo_query(q.data());
    float max_diff3 = 0.0f, max_diff4 = 0.0f;
    for (size_t i = 0; i < kNumKeys; ++i) {
        const float d3_ref = dot_q_turbo3_k(q.data(), keys3[i]);
        const float d3_opt = dot_prepared_q_turbo3_k(pq, keys3[i]);
        max_diff3 = std::max(max_diff3, std::fabs(d3_ref - d3_opt));
        const float d4_ref = dot_q_turbo4_k(q.data(), keys4[i]);
        const float d4_opt = dot_prepared_q_turbo4_k(pq, keys4[i]);
        max_diff4 = std::max(max_diff4, std::fabs(d4_ref - d4_opt));
    }
    expect_true(max_diff3 < 1e-5f, "PreparedTurboQuery Turbo3 exact parity");
    expect_true(max_diff4 < 1e-5f, "PreparedTurboQuery Turbo4 exact parity");

    // Measure PreparedTurboQuery speedup over 256 keys
    float sink_dot = 0.0f;
    const auto t_ref0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < kNumKeys; ++i) sink_dot += dot_q_turbo4_k(q.data(), keys4[i]);
    const auto t_ref1 = std::chrono::steady_clock::now();

    const auto t_opt0 = std::chrono::steady_clock::now();
    const auto pq2 = prepare_turbo_query(q.data());
    for (size_t i = 0; i < kNumKeys; ++i) sink_dot += dot_prepared_q_turbo4_k(pq2, keys4[i]);
    const auto t_opt1 = std::chrono::steady_clock::now();

    const double ref_us = std::chrono::duration<double, std::micro>(t_ref1 - t_ref0).count();
    const double opt_us = std::chrono::duration<double, std::micro>(t_opt1 - t_opt0).count();
    std::printf("[s11p34] Turbo4 256-key dot: ref=%.1f us vs PreparedTurboQuery=%.1f us (%.2fx, sink=%.2f)\n",
                ref_us, opt_us, (opt_us > 0.0 ? ref_us / opt_us : 0.0), static_cast<double>(sink_dot));

    // Branchless nearest_centroid_2bit / 3bit monotonic bounds
    expect_true(nearest_centroid_2bit(-10.0f) == 0U && nearest_centroid_2bit(10.0f) == 3U,
                "Branchless nearest_centroid_2bit bounds");
    expect_true(nearest_centroid_3bit(-10.0f) == 0U && nearest_centroid_3bit(10.0f) == 7U,
                "Branchless nearest_centroid_3bit bounds");

    // RadixPrefixCache skip-first-page parity
    strata::glimmer::radix::RadixCacheConfig pcfg{};
    pcfg.page_tokens = 4U;
    pcfg.max_pages = 64U;
    strata::glimmer::radix::RadixPrefixCache pcache(pcfg);
    std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<uint32_t> pids = {10U, 11U, 12U};
    const auto ins = pcache.insert_prefix(toks, pids);
    expect_true(ins.inserted_pages == 3U, "RadixPrefixCache insert_prefix");
    const auto m = pcache.match_prefix(toks);
    expect_true(m.matched_tokens == 12U && m.matched_page_ids.size() == 3U,
                "RadixPrefixCache skip-first-page full match");

    // KvPageCompactor partial_sort eviction order
    strata::glimmer::kv_compact::CompactorConfig ccfg{};
    ccfg.max_pages = 32U;
    ccfg.sink_pages = 2U;
    ccfg.recent_pages = 2U;
    strata::glimmer::kv_compact::KvPageCompactor comp(ccfg);
    for (uint32_t i = 0; i < 12U; ++i) {
        const auto pid = comp.append_page();
        expect_true(pid != strata::glimmer::kv_compact::kInvalidPage, "Compactor append_page");
        comp.record_attention_mass(i, static_cast<float>(i + 1U));
    }
    const auto ev = comp.evict_cold_pages(24U);
    expect_true(ev.target_met && ev.evicted_count == 4U, "KvPageCompactor partial_sort eviction");
}

}  // namespace

int main() {
    test_1_crc32c_and_kv_codec();
    test_2_cody_waite_rope_and_gdn();
    test_3_q8_1_avx2_and_fp16_rne();
    test_4_speculative_and_sampler();
    test_5_turboquant_and_runtime();
    if (g_failures != 0) {
        std::fprintf(stderr, "S11P34_FAILURES=%d\n", g_failures);
        return 1;
    }
    std::printf("ALL_S11P34_SPEED_QUALITY_PASS\n");
    return 0;
}
