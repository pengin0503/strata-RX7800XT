// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/tests/pr19_w2_sampler_rope_test.cpp
// PR #19 Wave 2 Lane W2-04: Ultra-Fast Sampler, RoPE & Elementwise Fusion Verification Suite
// Win11 MSVC/Clang-CL + Linux GCC/Clang portable (C++17, -Wall -Wextra -Werror clean).

#include "strata/core/frontier_sampler.hpp"
#include "strata/kernels/rope.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d (%s): %s\n", __FILE__, __LINE__, __func__, (msg));  \
        }                                                                                          \
    } while (0)

void set_env_portable(const char* name, const char* value) {
#if defined(_WIN32)
    (void) _putenv_s(name, value ? value : "");
#else
    if (value == nullptr || value[0] == '\0') {
        (void) unsetenv(name);
    } else {
        (void) setenv(name, value, 1);
    }
#endif
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string resolve_repo_file(const std::string& rel_path) {
    const char* prefixes[] = {"", "../", "../../", "../../../", "../../../../"};
    for (const char* p : prefixes) {
        const std::string candidate = std::string(p) + rel_path;
        std::ifstream ifs(candidate);
        if (ifs.good()) return candidate;
    }
    return rel_path;
}

double compute_kld(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
    const size_t n = p_logits.size();
    double max_p = -std::numeric_limits<double>::infinity();
    double max_q = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (p_logits[i] > max_p) max_p = p_logits[i];
        if (q_logits[i] > max_q) max_q = q_logits[i];
    }
    double sum_p = 0.0, sum_q = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_p += std::exp(static_cast<double>(p_logits[i]) - max_p);
        sum_q += std::exp(static_cast<double>(q_logits[i]) - max_q);
    }
    double kld = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = std::exp(static_cast<double>(p_logits[i]) - max_p) / sum_p;
        const double q = std::exp(static_cast<double>(q_logits[i]) - max_q) / sum_q;
        if (p > 0.0) kld += p * std::log(p / q);
    }
    return kld;
}

// 1. Default OFF bit-exact passthrough & env parsing invariants
void test_off_bit_exact_and_env() {
    set_env_portable("STRATA_SAMPLER_EES", nullptr);
    set_env_portable("STRATA_SAMPLER_EDT", nullptr);
    set_env_portable("STRATA_SAMPLER_CCD", nullptr);
    set_env_portable("STRATA_SAMPLER_EES_TOP_M", nullptr);

    const auto env_cfg = strata::core::frontier_sampler_config_from_env();
    CHECK(!env_cfg.any_enabled(), "Env config must default OFF (any_enabled == false)");
    CHECK(env_cfg.ees_top_m == strata::core::kDefaultEesTopM, "Default top_m must be 256");

    // Negative / malformed env values must fall back safely to defaults
    set_env_portable("STRATA_SAMPLER_EES_TOP_M", "-5");
    set_env_portable("STRATA_SAMPLER_EDT_T0", "nan");
    const auto bad_cfg = strata::core::frontier_sampler_config_from_env();
    CHECK(bad_cfg.ees_top_m == strata::core::kDefaultEesTopM, "Negative top_m env must be rejected");
    CHECK(bad_cfg.edt_t0 == strata::core::kDefaultEdtT0, "NaN float env must be rejected");
    set_env_portable("STRATA_SAMPLER_EES_TOP_M", nullptr);
    set_env_portable("STRATA_SAMPLER_EDT_T0", nullptr);

    std::vector<float> orig(4096);
    std::vector<float> lower(4096);
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 2.5f);
    for (size_t i = 0; i < orig.size(); ++i) {
        orig[i] = dist(rng);
        lower[i] = dist(rng);
    }
    std::vector<float> work = orig;
    strata::core::FrontierSamplerScratch scratch;
    const auto res = strata::core::apply_frontier_sampler(work.data(), work.size(), env_cfg, scratch, lower.data());
    CHECK(res.passthrough, "OFF fast-path must set passthrough=true");
    CHECK(std::memcmp(work.data(), orig.data(), orig.size() * sizeof(float)) == 0, "OFF must be bit-exact");
    CHECK(compute_kld(orig, work) == 0.0, "OFF delta-KLD must be strictly 0.0");
    std::printf("[PASS] (1) Default OFF bit-exact passthrough (dKLD=0.0) & env validation\n");
}

// 2. EES / EDT / CCD individual & composed fused pipeline parity
void test_ees_edt_ccd_fused_parity() {
    std::mt19937 rng(7800);
    std::normal_distribution<float> bg(-5.0f, 1.5f);
    constexpr size_t kV = 2048;
    std::vector<float> upper(kV), lower(kV);
    for (size_t i = 0; i < kV; ++i) {
        upper[i] = bg(rng);
        lower[i] = bg(rng);
    }
    // Uncertain head so CCD triggers, followed by EDT and EES
    upper[10] = 8.0f; lower[10] = 9.0f;
    upper[20] = 7.7f; lower[20] = 2.0f;
    upper[30] = 7.4f; lower[30] = 3.0f;
    upper[40] = 7.1f; lower[40] = 1.0f;
    upper[50] = 6.5f; lower[50] = 0.0f;

    strata::core::FrontierSamplerConfig cfg;
    cfg.ccd_enabled = true;
    cfg.edt_enabled = true;
    cfg.ees_enabled = true;
    cfg.ees_top_m = 128;

    // Sequential reference: apply_ccd -> apply_edt -> apply_ees
    std::vector<float> seq = upper;
    strata::core::FrontierSamplerScratch scratch_seq;
    float p1_seq = 0.0f;
    size_t plaus_seq = 0;
    const bool ccd_ok = strata::core::apply_ccd(seq.data(), lower.data(), kV, cfg, scratch_seq, &p1_seq, &plaus_seq);
    CHECK(ccd_ok, "Sequential CCD must trigger on uncertain logits");
    float ent_seq = 0.0f;
    const float t_seq = strata::core::apply_edt(seq.data(), kV, cfg, scratch_seq, &ent_seq);
    const size_t k_seq = strata::core::apply_ees(seq.data(), kV, cfg.ees_top_m, scratch_seq);

    // Composed fused pipeline
    std::vector<float> fused = upper;
    strata::core::FrontierSamplerScratch scratch_fused;
    scratch_fused.reserve(cfg.ees_top_m);
    const auto res = strata::core::apply_frontier_sampler(fused.data(), kV, cfg, scratch_fused, lower.data());

    CHECK(!res.passthrough && res.ccd_applied && res.edt_applied && res.ees_applied,
          "Fused pipeline must apply CCD, EDT, and EES");
    CHECK(res.ccd_plausible_count == plaus_seq, "Fused CCD plausible count must match sequential");
    CHECK(std::fabs(res.ccd_top1_prob - p1_seq) < 1e-6f, "Fused CCD p_top1 must match sequential");
    CHECK(std::fabs(res.edt_entropy - ent_seq) < 1e-5f, "Fused EDT entropy must match sequential");
    CHECK(std::fabs(res.edt_t_eff - t_seq) < 1e-6f, "Fused EDT T_eff must match sequential");
    CHECK(res.ees_k_star == k_seq, "Fused EES k* must match sequential");

    for (size_t i = 0; i < kV; ++i) {
        if (std::isfinite(seq[i]) || std::isfinite(fused[i])) {
            CHECK(std::isfinite(seq[i]) && std::isfinite(fused[i]) && std::fabs(seq[i] - fused[i]) < 1e-5f,
                  "Fused output logits must match sequential CCD->EDT->EES");
        }
    }
    std::printf("[PASS] (2) Fused CCD->EDT->EES parity matches sequential (plaus=%zu, T=%.4f, k*=%zu)\n",
                res.ccd_plausible_count, res.edt_t_eff, res.ees_k_star);
}

// 3. Edge cases: empty vocab, nullptr, V=1, NaN, +inf, -inf, zero t_min
void test_edge_cases_nan_inf_empty() {
    strata::core::FrontierSamplerConfig cfg;
    cfg.ees_enabled = true;
    cfg.edt_enabled = true;
    cfg.ccd_enabled = true;
    strata::core::FrontierSamplerScratch scratch;
    scratch.reserve(256);

    // Empty vocab & nullptr
    const auto r_empty = strata::core::apply_frontier_sampler(nullptr, 0, cfg, scratch, nullptr);
    CHECK(r_empty.passthrough, "Empty/null input must safely passthrough");
    CHECK(strata::core::apply_ees(nullptr, 0, 256, scratch) == 0, "apply_ees(null, 0) must return 0");
    CHECK(strata::core::apply_edt(nullptr, 0, cfg, scratch) == 1.0f, "apply_edt(null, 0) must return 1.0f");
    CHECK(!strata::core::apply_ccd(nullptr, nullptr, 0, cfg, scratch), "apply_ccd(null, 0) must return false");

    // V=1 single token
    {
        std::vector<float> one = {3.5f};
        std::vector<float> one_low = {1.0f};
        const auto r = strata::core::apply_frontier_sampler(one.data(), 1, cfg, scratch, one_low.data());
        CHECK(!r.passthrough && r.ees_k_star == 1 && std::isfinite(one[0]), "V=1 must stay finite with k*=1");
    }

    // All-NaN & all--inf logits must not crash or emit NaN telemetry
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> all_nan(32, qnan);
        std::vector<float> all_ninf(32, ninf);
        CHECK(strata::core::apply_ees(all_nan.data(), all_nan.size(), 16, scratch) == 0,
              "All-NaN EES must return 0");
        CHECK(strata::core::apply_ees(all_ninf.data(), all_ninf.size(), 16, scratch) == 0,
              "All--inf EES must return 0");
    }

    // Mixed +inf / NaN / finite logits: +inf must NOT poison active_m!
    {
        const float pinf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> mixed(64, 0.0f);
        mixed[0] = pinf;
        mixed[1] = qnan;
        mixed[5] = 9.0f;
        const size_t k_star = strata::core::apply_ees(mixed.data(), mixed.size(), 32, scratch);
        CHECK(k_star == 1 && mixed[5] == 9.0f && !std::isfinite(mixed[0]),
              "Mixed +inf/NaN/finite must exclude +inf/NaN and retain finite peak token 5");
    }

    // Zero t_min guard in apply_edt (no div-by-zero)
    {
        strata::core::FrontierSamplerConfig zcfg;
        zcfg.edt_enabled = true;
        zcfg.edt_t_min = 0.0f;
        zcfg.edt_t_max = 0.0f;
        std::vector<float> v = {1.0f, 2.0f, 3.0f};
        (void) strata::core::apply_edt(v.data(), v.size(), zcfg, scratch);
        for (float x : v) CHECK(std::isfinite(x), "Zero t_min must not produce Inf/NaN logits");
    }

    std::printf("[PASS] (3) Edge cases (empty, null, V=1, all-NaN, all--inf, +inf poison guard, zero t_min)\n");
}

// 4. V=248,320 latency benchmark & zero-allocation verification
void test_perf_v248320() {
    constexpr size_t kV = 248320;
    constexpr int kWarmup = 15;
    constexpr int kIters = 150;

    std::mt19937 rng(4242);
    std::normal_distribution<float> bg(-6.0f, 1.5f);
    std::vector<float> base_conf(kV), base_uncert(kV), lower(kV);
    for (size_t i = 0; i < kV; ++i) {
        const float v = bg(rng);
        base_conf[i] = v;
        base_uncert[i] = v;
        lower[i] = bg(rng);
    }
    base_conf[1000] = 14.0f; base_conf[2000] = 11.5f;
    base_uncert[1000] = 12.0f; base_uncert[2000] = 11.7f; base_uncert[3000] = 11.4f; base_uncert[4000] = 11.1f;

    strata::core::FrontierSamplerConfig cfg;
    cfg.ees_enabled = true;
    cfg.ees_top_m = 256;
    cfg.edt_enabled = true;
    cfg.ccd_enabled = true;

    strata::core::FrontierSamplerScratch scratch;
    scratch.reserve(256);
    const auto* top_m_ptr_before = scratch.top_m.data();
    const auto* probs_ptr_before = scratch.probs.data();

    std::vector<float> work(kV);
    volatile size_t sink = 0;
    auto run_bench = [&](const std::vector<float>& src, const char* label) -> double {
        for (int i = 0; i < kWarmup; ++i) {
            std::memcpy(work.data(), src.data(), kV * sizeof(float));
            sink += strata::core::apply_frontier_sampler(work.data(), kV, cfg, scratch, lower.data()).ees_k_star;
        }
        double total_us = 0.0;
        for (int i = 0; i < kIters; ++i) {
            std::memcpy(work.data(), src.data(), kV * sizeof(float));
            const auto t0 = std::chrono::steady_clock::now();
            sink += strata::core::apply_frontier_sampler(work.data(), kV, cfg, scratch, lower.data()).ees_k_star;
            const auto t1 = std::chrono::steady_clock::now();
            total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        const double avg_us = total_us / static_cast<double>(kIters);
        std::printf("[PERF] (4) V=%zu %s: %.2f us/token\n", kV, label, avg_us);
        return avg_us;
    };

    const double us_conf = run_bench(base_conf, "confident (CCD skip)");
    const double us_uncert = run_bench(base_uncert, "uncertain (fused CCD+EDT+EES)");
    (void) sink;

    CHECK(scratch.top_m.data() == top_m_ptr_before && scratch.probs.data() == probs_ptr_before,
          "Scratch buffers must incur zero reallocations after reserve(256)");
    CHECK(us_conf < 1000.0, "Confident V=248320 latency must be < 1000 us/token");
    CHECK(us_uncert < 1000.0, "Uncertain V=248320 latency must be < 1000 us/token");
}

// 5. RoPE host pair math & CUDA/HIP kernel contract verification
void test_rope_math_and_kernel_contracts() {
    // Verify rope_neox_pair orthogonality (norm preservation) and exact inverse
    const float a = 1.75f, b = -2.25f;
    const float ang = 0.6180339f;
    const float c = std::cos(ang), s = std::sin(ang);
    float oa = 0.0f, ob = 0.0f;
    strata::kernels::rope_neox_pair(a, b, c, s, oa, ob);
    const float norm_in = a * a + b * b;
    const float norm_out = oa * oa + ob * ob;
    CHECK(std::fabs(norm_in - norm_out) < 1e-5f, "rope_neox_pair must preserve L2 norm");
    float ra = 0.0f, rb = 0.0f;
    strata::kernels::rope_neox_pair(oa, ob, c, -s, ra, rb);
    CHECK(std::fabs(ra - a) < 1e-5f && std::fabs(rb - b) < 1e-5f, "Inverse rotation must recover (a, b)");

    // Kernel source contracts: sampler.cu, rope.cu, elementwise.cu
    const std::string sampler_src = read_text_file(resolve_repo_file("engine/src/kernels/cuda/sampler.cu"));
    const std::string rope_src = read_text_file(resolve_repo_file("engine/src/kernels/cuda/rope.cu"));
    const std::string ew_src = read_text_file(resolve_repo_file("engine/src/kernels/cuda/elementwise.cu"));

    CHECK(!sampler_src.empty() && !rope_src.empty() && !ew_src.empty(),
          "Must be able to read sampler.cu, rope.cu, and elementwise.cu");

    // Wave32 kWarpFullMask & no raw 0xFFFFFFFFu in shuffle calls
    CHECK(sampler_src.find("kWarpFullMask") != std::string::npos, "sampler.cu must define/use kWarpFullMask");
    CHECK(ew_src.find("kWarpFullMask") != std::string::npos, "elementwise.cu must define/use kWarpFullMask");
    CHECK(sampler_src.find("__shfl_down_sync(0xFFFFFFFFu") == std::string::npos,
          "sampler.cu must not hardcode raw 0xFFFFFFFFu in shuffles");
    CHECK(ew_src.find("__shfl_down_sync(0xFFFFFFFFu") == std::string::npos,
          "elementwise.cu must not hardcode raw 0xFFFFFFFFu in shuffles");

    // gfx1101 __launch_bounds__ in all three kernel files
    CHECK(sampler_src.find("__gfx1101__") != std::string::npos &&
              sampler_src.find("__launch_bounds__") != std::string::npos,
          "sampler.cu must configure gfx1101 __launch_bounds__");
    CHECK(rope_src.find("__gfx1101__") != std::string::npos &&
              rope_src.find("__launch_bounds__") != std::string::npos,
          "rope.cu must configure gfx1101 __launch_bounds__");
    CHECK(ew_src.find("#if defined(__HIP_PLATFORM_AMD__)\n#define STRATA_EW_LAUNCH_BOUNDS") != std::string::npos &&
              ew_src.find("__AMDGCN_WAVEFRONT_SIZE == 32") != std::string::npos &&
              ew_src.find("__global__ void STRATA_EW_LAUNCH_BOUNDS") != std::string::npos,
          "elementwise.cu must configure gfx1101 __launch_bounds__");

    // Vectorized float4 load/store helpers & factored warp reductions
    CHECK(sampler_src.find("float4") != std::string::npos &&
              sampler_src.find("block_reduce_first") != std::string::npos,
          "sampler.cu must have float4 fast-path and factored block_reduce_first");
    CHECK(rope_src.find("float4") != std::string::npos &&
              rope_src.find("copy_tail_f32") != std::string::npos,
          "rope.cu must have vectorized float4 load/store and copy_tail_f32");
    CHECK(ew_src.find("scale_f4_kernel") != std::string::npos &&
              ew_src.find("add_f4_kernel") != std::string::npos &&
              ew_src.find("wave32_sum") != std::string::npos,
          "elementwise.cu must have float4 scale/add kernels and wave32_sum");

    // NaN/Inf & zero-norm guards
    CHECK(sampler_src.find("isfinite(mx)") != std::string::npos &&
              sampler_src.find("p.penalty_repeat > 0.0f") != std::string::npos,
          "sampler.cu must guard NaN/Inf logits and zero repeat penalty");
    CHECK(rope_src.find("write_cs_guarded") != std::string::npos,
          "rope.cu must guard NaN/Inf cos/sin table entries");
    CHECK(ew_src.find("mean_sq > 0.0f && isfinite(mean_sq)") != std::string::npos,
          "elementwise.cu must guard RMSNorm against zero-norm division and NaN/Inf");

    std::printf("[PASS] (5) RoPE math & Wave32/gfx1101/float4/NaN-guard kernel contracts verified\n");
}

}  // namespace

int main() {
    test_off_bit_exact_and_env();
    test_ees_edt_ccd_fused_parity();
    test_edge_cases_nan_inf_empty();
    test_perf_v248320();
    test_rope_math_and_kernel_contracts();

    if (g_failures == 0) {
        std::printf("\nALL PR #19 W2-04 SAMPLER/ROPE/ELEMENTWISE TESTS PASSED (%d checks, 0 failures)\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "\nPR #19 W2-04 TESTS FAILED (%d failures / %d checks)\n", g_failures, g_checks);
    return 1;
}
