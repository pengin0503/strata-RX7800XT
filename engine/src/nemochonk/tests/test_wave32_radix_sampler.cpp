// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// Standalone C++20 host verification tests for Phase 9 Item 4A:
// Shared GPU-Resident RDNA3 Wave32 Radix-Select Top-P / Min-P / Top-K Sampler
// (`engine/src/kernels/hip/gfx1101_wave32_radix_sampler.cuh`).

#include "gfx1101_wave32_radix_sampler.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
#include <vector>

namespace {

using namespace strata::gfx1101::sampler;

int g_tests_run = 0;
int g_tests_passed = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void run_test(const char* name, void (*fn)()) {
    const int before = g_failures;
    ++g_tests_run;
    fn();
    if (g_failures == before) {
        ++g_tests_passed;
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
    }
}

// Independent naive O(V log V) std::sort-based reference sampler (zero calls to
// compute_radix_filtered_probs_host) using the exact same Philox4x32-10 draw u.
int32_t reference_sort_sample(std::span<const float> logits, const SamplerConfig& cfg) {
    const int32_t V = (cfg.vocab_size > 0 &&
                       static_cast<std::size_t>(cfg.vocab_size) <= logits.size())
                          ? cfg.vocab_size
                          : static_cast<int32_t>(logits.size());
    if (V <= 0) {
        return -1;
    }

    // Check for +Inf logits first.
    std::vector<int32_t> pos_inf_ids;
    float max_logit = -std::numeric_limits<float>::infinity();
    int32_t best_id = -1;
    for (int32_t i = 0; i < V; ++i) {
        const float v = logits[static_cast<std::size_t>(i)];
        if (std::isnan(v)) {
            continue;
        }
        if (std::isinf(v) && v > 0.0f) {
            pos_inf_ids.push_back(i);
        }
        if (v > max_logit) {
            max_logit = v;
            best_id = i;
        }
    }

    const bool greedy = (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f);
    if (best_id < 0) {
        if (greedy) {
            return 0;
        }
        const double u = philox_uniform_f64(cfg.seed, cfg.step);
        const int32_t pick = static_cast<int32_t>(u * static_cast<double>(V));
        return std::min(std::max(pick, 0), V - 1);
    }
    if (greedy) {
        return pos_inf_ids.empty() ? best_id : pos_inf_ids.front();
    }
    if (!pos_inf_ids.empty()) {
        const double u = philox_uniform_f64(cfg.seed, cfg.step);
        const std::size_t idx = std::min<std::size_t>(
            static_cast<std::size_t>(u * static_cast<double>(pos_inf_ids.size())),
            pos_inf_ids.size() - 1u);
        return pos_inf_ids[idx];
    }

    const double inv_temp = 1.0 / static_cast<double>(cfg.temperature);
    const double min_p_val = (std::isfinite(cfg.min_p) && cfg.min_p > 0.0f)
                                 ? static_cast<double>(cfg.min_p)
                                 : 0.0;
    const double log_min_p = (min_p_val > 0.0) ? std::log(min_p_val) : -std::numeric_limits<double>::infinity();

    struct Cand {
        int32_t id;
        float logit;
        double w;
    };
    std::vector<Cand> cands;
    cands.reserve(static_cast<std::size_t>(V));
    for (int32_t i = 0; i < V; ++i) {
        const float v = logits[static_cast<std::size_t>(i)];
        if (!std::isfinite(v)) {
            continue;
        }
        const double scaled = (static_cast<double>(v) - static_cast<double>(max_logit)) * inv_temp;
        if (min_p_val > 0.0 && scaled < log_min_p) {
            continue;
        }
        cands.push_back(Cand{i, v, std::exp(scaled)});
    }
    if (cands.empty()) {
        return best_id;
    }

    // Sort descending by logit, ascending by token_id on ties.
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.logit != b.logit) {
            return a.logit > b.logit;
        }
        return a.id < b.id;
    });

    // Apply top_k.
    if (cfg.top_k > 0 && static_cast<std::size_t>(cfg.top_k) < cands.size()) {
        cands.resize(static_cast<std::size_t>(cfg.top_k));
    }

    // Normalize after min_p + top_k, then apply top_p nucleus truncation.
    double z = 0.0;
    for (const auto& c : cands) {
        z += c.w;
    }
    if (std::isfinite(cfg.top_p) && cfg.top_p > 0.0f && cfg.top_p < 1.0f && z > 0.0) {
        const double target = static_cast<double>(cfg.top_p) * z;
        double cum = 0.0;
        std::size_t keep = 0u;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].w;
            if (cum >= target) {
                ++keep;
                break;
            }
        }
        cands.resize(std::max<std::size_t>(1u, keep));
    }

    // Re-sort kept candidates in ascending token_id order and draw with Philox u.
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.id < b.id;
    });
    double z_final = 0.0;
    for (const auto& c : cands) {
        z_final += c.w;
    }
    const double u = philox_uniform_f64(cfg.seed, cfg.step);
    double running = 0.0;
    for (const auto& c : cands) {
        running += c.w / z_final;
        if (running > u) {
            return c.id;
        }
    }
    return cands.back().id;
}

// 1. Greedy sampling (temperature <= 0.0f), tie-breaking, and PCIe 4-byte contract.
void test_greedy_and_pcie_contract() {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float ninf_v = -std::numeric_limits<float>::infinity();
    const std::vector<float> logits = {nan_v, -3.5f, 4.25f, 4.25f, 1.0f, ninf_v};

    SamplerConfig cfg = SamplerConfig::nemochonk_default(42ULL, 0ULL);
    cfg.temperature = 0.0f;
    cfg.vocab_size = static_cast<int32_t>(logits.size());

    for (uint64_t step = 0; step < 32; ++step) {
        cfg.step = step;
        const SampleResult r = sample_logits_host(logits, cfg);
        check(r.token_id == 2, "greedy must pick highest finite logit with lowest id on tie");
        check(r.selected_logit == 4.25f, "greedy selected_logit mismatch");
        check(r.selected_prob == 1.0, "greedy selected_prob must be 1.0");
        check(r.kept_candidates == 1, "greedy kept_candidates must be 1");
        check(r.pcie_transfer_bytes == 4u, "pcie_transfer_bytes must be exactly 4 bytes");
    }

    // Negative temperature also behaves as greedy.
    cfg.temperature = -1.0f;
    const SampleResult r_neg = sample_logits_host(logits, cfg);
    check(r_neg.token_id == 2, "negative temperature must behave as greedy");
    check(r_neg.pcie_transfer_bytes == 4u, "negative temp pcie_transfer_bytes must be 4");
}

// 2. min_p = 0.005 filtering (Mistral 5 NemoChonk defaults).
void test_min_p_filtering() {
    // At temperature=1.0, max_logit=10.0:
    //   token 0: 10.0  -> exp(0)     = 1.0      (kept)
    //   token 1:  9.0  -> exp(-1)    = 0.3679   (kept)
    //   token 2:  5.0  -> exp(-5)    = 0.00674  (>= 0.005, kept)
    //   token 3:  4.0  -> exp(-6)    = 0.00248  (< 0.005, PRUNED)
    //   token 4:  0.0  -> exp(-10)   = 4.5e-5   (< 0.005, PRUNED)
    //   token 5: -5.0  -> exp(-15)   = 3.1e-7   (< 0.005, PRUNED)
    const std::vector<float> logits = {10.0f, 9.0f, 5.0f, 4.0f, 0.0f, -5.0f};
    SamplerConfig cfg = SamplerConfig::nemochonk_default(12345ULL, 0ULL);
    cfg.vocab_size = static_cast<int32_t>(logits.size());

    check(cfg.temperature == 1.0f, "NemoChonk default temperature must be 1.0");
    check(cfg.top_p == 1.0f, "NemoChonk default top_p must be 1.0");
    check(cfg.min_p == 0.005f, "NemoChonk default min_p must be 0.005");

    std::array<int, 6> counts{};
    constexpr int kDraws = 4000;
    for (int s = 0; s < kDraws; ++s) {
        cfg.step = static_cast<uint64_t>(s);
        const SampleResult r = sample_logits_host(logits, cfg);
        check(r.pcie_transfer_bytes == 4u, "min_p draw pcie_transfer_bytes must be 4");
        check(r.kept_candidates == 3, "min_p=0.005 must keep exactly 3 candidates");
        check(r.token_id >= 0 && r.token_id <= 2, "min_p=0.005 must never draw pruned tail tokens");
        const int32_t ref_tok = reference_sort_sample(logits, cfg);
        check(r.token_id == ref_tok, "radix sampler must match sort reference bit-for-bit on min_p");
        ++counts[static_cast<std::size_t>(r.token_id)];
    }
    check(counts[0] > counts[1] && counts[1] > counts[2] && counts[2] > 0,
          "min_p empirical frequencies must follow exp(-delta) ordering");
    check(counts[3] == 0 && counts[4] == 0 && counts[5] == 0,
          "pruned tokens must have zero samples");
}

// 3. top_p nucleus truncation (including boundary ties and tiny top_p).
void test_top_p_truncation() {
    // Logits: {4.0, 3.0, 2.0, 1.0, 0.0, -1.0}
    // Softmax(T=1): p0~0.632, p1~0.233, p2~0.086, p3~0.032, p4~0.012, p5~0.004
    // top_p = 0.80 -> p0 (0.632) + p1 (0.233) = 0.865 >= 0.80 -> keeps ONLY {0, 1}.
    const std::vector<float> logits = {4.0f, 3.0f, 2.0f, 1.0f, 0.0f, -1.0f};
    SamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_p = 0.80f;
    cfg.min_p = 0.0f;
    cfg.top_k = 0;
    cfg.seed = 98765ULL;
    cfg.vocab_size = static_cast<int32_t>(logits.size());

    std::set<int32_t> seen;
    for (uint64_t step = 0; step < 1000; ++step) {
        cfg.step = step;
        const SampleResult r = sample_logits_host(logits, cfg);
        check(r.kept_candidates == 2, "top_p=0.80 must keep exactly 2 tokens");
        check(r.token_id == 0 || r.token_id == 1, "top_p=0.80 must only draw from {0, 1}");
        check(r.token_id == reference_sort_sample(logits, cfg),
              "top_p radix sampler must match sort reference bit-for-bit");
        seen.insert(r.token_id);
    }
    check(seen.count(0) == 1 && seen.count(1) == 1, "top_p=0.80 must sample both nucleus tokens");

    // Tiny top_p = 0.01 must still keep at least the top-1 token.
    cfg.top_p = 0.01f;
    for (uint64_t step = 0; step < 50; ++step) {
        cfg.step = step;
        const SampleResult r = sample_logits_host(logits, cfg);
        check(r.kept_candidates == 1 && r.token_id == 0,
              "tiny top_p must keep top-1 token only");
    }

    // Tied logits at the top_p boundary: 4 equal logits of 2.0 (each p=0.25).
    // top_p = 0.45 -> needs 2 tokens -> deterministic lowest ids {0, 1}.
    const std::vector<float> tied = {2.0f, 2.0f, 2.0f, 2.0f};
    cfg.top_p = 0.45f;
    cfg.vocab_size = 4;
    for (uint64_t step = 0; step < 200; ++step) {
        cfg.step = step;
        const SampleResult r = sample_logits_host(tied, cfg);
        check(r.kept_candidates == 2, "tied top_p=0.45 must keep 2 tokens");
        check(r.token_id == 0 || r.token_id == 1, "tied top_p must break ties to lowest token_ids");
        check(r.token_id == reference_sort_sample(tied, cfg),
              "tied top_p must match sort reference bit-for-bit");
    }
}

// 4. top_k truncation (including ties at the K-th boundary + combined filters).
void test_top_k_and_combined_filters() {
    // Tokens at indices {7, 3, 5, 1} have highest logits {5.0, 4.0, 4.0, 4.0}.
    // With top_k = 3, must keep {7 (5.0), 1 (4.0), 3 (4.0)} — index 5 loses tie to 1 and 3!
    const std::vector<float> logits = {
        0.5f, 4.0f, 1.0f, 4.0f, 2.0f, 4.0f, -2.0f, 5.0f, 3.0f, -1.0f
    };
    SamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_p = 1.0f;
    cfg.min_p = 0.0f;
    cfg.top_k = 3;
    cfg.seed = 0xCAFEBABEULL;
    cfg.vocab_size = static_cast<int32_t>(logits.size());

    std::set<int32_t> seen;
    for (uint64_t step = 0; step < 1000; ++step) {
        cfg.step = step;
        const SampleResult r = sample_logits_host(logits, cfg);
        check(r.kept_candidates == 3, "top_k=3 must keep exactly 3 candidates");
        check(r.token_id == 7 || r.token_id == 1 || r.token_id == 3,
              "top_k=3 tie-break must keep {7, 1, 3} and exclude 5");
        check(r.token_id == reference_sort_sample(logits, cfg),
              "top_k radix sampler must match sort reference bit-for-bit");
        seen.insert(r.token_id);
    }
    check(seen.size() == 3, "all 3 top_k candidates should be sampled");

    // Combined min_p + top_k + top_p.
    cfg.temperature = 0.8f;
    cfg.min_p = 0.05f;
    cfg.top_k = 5;
    cfg.top_p = 0.85f;
    for (uint64_t step = 0; step < 300; ++step) {
        cfg.step = step;
        const SampleResult r = sample_logits_host(logits, cfg);
        check(r.token_id == reference_sort_sample(logits, cfg),
              "combined min_p+top_k+top_p must match sort reference bit-for-bit");
    }
}

// 5. Full production vocabulary sizes: NemoChonk 131,072 + Qwen4 151,936 & 248,320.
void test_production_vocab_sizes_and_pcie_savings() {
    auto verify_vocab = [](int32_t vocab_size, SamplerConfig cfg, const char* label) {
        std::vector<float> logits(static_cast<std::size_t>(vocab_size), -12.0f);
        // Inject realistic peaked distribution near head, middle, and tail of vocab.
        const int32_t idx_a = 17;
        const int32_t idx_b = vocab_size / 2 + 13;
        const int32_t idx_c = vocab_size - 7;
        const int32_t idx_d = vocab_size - 1;
        logits[static_cast<std::size_t>(idx_a)] = 8.5f;
        logits[static_cast<std::size_t>(idx_b)] = 8.1f;
        logits[static_cast<std::size_t>(idx_c)] = 7.4f;
        logits[static_cast<std::size_t>(idx_d)] = 6.9f;

        cfg.vocab_size = vocab_size;
        const uint64_t expected_saved =
            static_cast<uint64_t>(vocab_size) * sizeof(float) - 4ULL;

        for (uint64_t step = 0; step < 25; ++step) {
            cfg.step = step;
            const SampleResult r = sample_logits_host(logits, cfg);
            check(r.pcie_transfer_bytes == 4u, label);
            check(r.host_logits_saved_bytes == expected_saved, label);
            check(r.token_id == idx_a || r.token_id == idx_b ||
                      r.token_id == idx_c || r.token_id == idx_d,
                  label);
            check(r.token_id == reference_sort_sample(logits, cfg), label);
        }

        // Greedy check on full vocab.
        SamplerConfig greedy = cfg;
        greedy.temperature = 0.0f;
        const SampleResult rg = sample_logits_host(logits, greedy);
        check(rg.token_id == idx_a, label);
        check(rg.pcie_transfer_bytes == 4u, label);
    };

    verify_vocab(kNemoChonkVocabSize,
                 SamplerConfig::nemochonk_default(101ULL, 0ULL),
                 "NemoChonk 131,072 vocab failed");
    verify_vocab(kQwen4Vocab152k,
                 SamplerConfig::qwen4_152k(0.7f, 0.95f, 0.005f, 40, 202ULL, 0ULL),
                 "Qwen4 151,936 vocab failed");
    verify_vocab(kQwen4Vocab248k,
                 SamplerConfig::qwen4_248k(0.7f, 0.95f, 0.005f, 40, 303ULL, 0ULL),
                 "Qwen4 248,320 vocab failed");
}

// 6. Determinism across identical seeds & zero global mutable state.
void test_determinism_and_stateless_prng() {
    const std::vector<float> logits = {1.0f, 1.2f, 1.4f, 1.6f, 1.8f, 2.0f, 1.9f, 1.7f};
    SamplerConfig cfg_a = SamplerConfig::nemochonk_default(0x123456789ABCDEF0ULL, 0ULL);
    cfg_a.vocab_size = static_cast<int32_t>(logits.size());
    SamplerConfig cfg_b = cfg_a;
    SamplerConfig cfg_c = SamplerConfig::nemochonk_default(0xFEDCBA9876543210ULL, 0ULL);
    cfg_c.vocab_size = static_cast<int32_t>(logits.size());

    bool any_diff = false;
    for (uint64_t step = 0; step < 200; ++step) {
        cfg_a.step = step;
        cfg_b.step = step;
        cfg_c.step = step;
        const SampleResult ra = sample_logits_host(logits, cfg_a);
        const SampleResult rb = sample_logits_host(logits, cfg_b);
        const SampleResult rc = sample_logits_host(logits, cfg_c);
        check(ra.token_id == rb.token_id, "identical (seed, step) must yield identical token_id");
        check(ra.selected_prob == rb.selected_prob, "identical (seed, step) must yield identical prob");
        if (ra.token_id != rc.token_id) {
            any_diff = true;
        }
    }
    check(any_diff, "distinct seeds must produce divergent token streams");

    // Uniform range check on Philox4x32-10.
    double sum = 0.0;
    constexpr int kSamples = 10000;
    for (int i = 0; i < kSamples; ++i) {
        const double u = philox_uniform_f64(777ULL, static_cast<uint64_t>(i));
        check(u >= 0.0 && u < 1.0, "philox_uniform_f64 must be in [0.0, 1.0)");
        sum += u;
    }
    const double mean = sum / static_cast<double>(kSamples);
    check(std::abs(mean - 0.5) < 0.02, "philox_uniform_f64 mean must be near 0.5");
}

// 7. NaN / +Inf / -Inf / all-NaN / extreme logit shift invariance safety.
void test_nan_inf_and_shift_safety() {
    const float nan_v  = std::numeric_limits<float>::quiet_NaN();
    const float pinf_v = std::numeric_limits<float>::infinity();
    const float ninf_v = -std::numeric_limits<float>::infinity();

    // A. Mixed NaN and -Inf with valid finite logits.
    {
        const std::vector<float> logits = {nan_v, ninf_v, 3.0f, nan_v, 3.0f, ninf_v};
        SamplerConfig cfg = SamplerConfig::nemochonk_default(55ULL, 0ULL);
        cfg.vocab_size = static_cast<int32_t>(logits.size());
        for (uint64_t step = 0; step < 100; ++step) {
            cfg.step = step;
            const SampleResult r = sample_logits_host(logits, cfg);
            check(r.token_id == 2 || r.token_id == 4, "NaN/-Inf must never be sampled");
            check(std::isfinite(r.selected_prob) && std::abs(r.selected_prob - 0.5) < 1e-12,
                  "finite probability must be 0.5 on two equal finite logits");
        }
    }

    // B. Multiple +Inf logits: greedy picks lowest id; stochastic splits uniformly.
    {
        const std::vector<float> logits = {10.0f, pinf_v, 100.0f, pinf_v, nan_v};
        SamplerConfig cfg = SamplerConfig::nemochonk_default(88ULL, 0ULL);
        cfg.vocab_size = static_cast<int32_t>(logits.size());
        cfg.temperature = 0.0f;
        check(sample_logits_host(logits, cfg).token_id == 1,
              "greedy with +Inf must pick lowest +Inf index");

        cfg.temperature = 1.0f;
        int cnt1 = 0;
        int cnt3 = 0;
        for (uint64_t step = 0; step < 200; ++step) {
            cfg.step = step;
            const SampleResult r = sample_logits_host(logits, cfg);
            check(r.token_id == 1 || r.token_id == 3, "+Inf stochastic must only sample +Inf indices");
            if (r.token_id == 1) ++cnt1;
            if (r.token_id == 3) ++cnt3;
        }
        check(cnt1 > 0 && cnt3 > 0, "stochastic +Inf must sample both +Inf tokens");
    }

    // C. All-NaN / all--Inf safe fallback (no NaN, valid in-bounds token_id).
    {
        const std::vector<float> all_bad = {nan_v, ninf_v, nan_v, ninf_v};
        SamplerConfig cfg = SamplerConfig::nemochonk_default(99ULL, 0ULL);
        cfg.vocab_size = static_cast<int32_t>(all_bad.size());
        for (uint64_t step = 0; step < 50; ++step) {
            cfg.step = step;
            const SampleResult r = sample_logits_host(all_bad, cfg);
            check(r.token_id >= 0 && r.token_id < 4, "all-NaN fallback must stay in [0, V)");
            check(std::isfinite(r.selected_prob), "all-NaN fallback prob must be finite");
        }
        cfg.temperature = 0.0f;
        check(sample_logits_host(all_bad, cfg).token_id == 0, "greedy all-NaN fallback must be 0");
    }

    // D. Shift invariance (+1e6f) with zero overflow/underflow.
    {
        const std::vector<float> base = {1.0f, 2.5f, 3.0f, 0.5f, -1.0f};
        std::vector<float> shifted = base;
        for (float& x : shifted) {
            x += 1.0e6f;
        }
        SamplerConfig cfg = SamplerConfig::qwen4_152k(0.9f, 0.9f, 0.005f, 4, 777ULL, 0ULL);
        cfg.vocab_size = static_cast<int32_t>(base.size());
        for (uint64_t step = 0; step < 50; ++step) {
            cfg.step = step;
            const SampleResult r_base = sample_logits_host(base, cfg);
            const SampleResult r_shift = sample_logits_host(shifted, cfg);
            check(r_base.token_id == r_shift.token_id,
                  "logits shifted by +1e6f must yield identical sampled token");
        }
    }
}

// 8. Wave32 ballot + mbcnt_lo prefix compaction emulation & radix key order.
void test_wave32_ballot_mbcnt_and_radix_keys() {
    std::array<bool, static_cast<std::size_t>(kWaveSize)> preds{};
    for (int lane = 0; lane < kWaveSize; ++lane) {
        preds[static_cast<std::size_t>(lane)] = ((lane % 3) == 0);
    }
    uint32_t mask = 0u;
    uint32_t total = 0u;
    const auto prefix = wave32_ballot_mbcnt_prefix_emulated(preds, mask, total);

    uint32_t expected_running = 0u;
    for (int lane = 0; lane < kWaveSize; ++lane) {
        const std::size_t idx = static_cast<std::size_t>(lane);
        check(prefix[idx] == expected_running, "Wave32 mbcnt_lo prefix mismatch");
        if (preds[idx]) {
            ++expected_running;
        }
    }
    check(total == expected_running && total == 11u, "Wave32 ballot popcount mismatch");

    // Verify order-preserving float_to_ordered_u32 roundtrip & strict monotonicity.
    const std::array<float, 10> vals = {
        -1.0e20f, -100.0f, -1.5f, -1.0e-30f, -0.0f, +0.0f, 1.0e-30f, 1.5f, 100.0f, 1.0e20f
    };
    for (std::size_t i = 0; i < vals.size(); ++i) {
        const uint32_t k = float_to_ordered_u32(vals[i]);
        const float rt = ordered_u32_to_float(k);
        check(rt == vals[i], "ordered_u32_to_float roundtrip mismatch");
        if (i > 0) {
            const uint32_t k_prev = float_to_ordered_u32(vals[i - 1]);
            if (vals[i - 1] == 0.0f && vals[i] == 0.0f) {
                check(k_prev == k, "-0.0f and +0.0f must map to the same canonical radix key");
            } else {
                check(k_prev < k, "float_to_ordered_u32 must be strictly monotonic");
            }
        }
    }
}


// 9. P1: Empty (V==0), single-token (V==1), and temperature=NaN/+Inf guard tests.
void test_empty_single_and_invalid_temperature_guards() {
    // Empty span (V == 0) must return token_id == -1 without OOB access.
    {
        SamplerConfig cfg = SamplerConfig::nemochonk_default(11ULL, 0ULL);
        cfg.vocab_size = 0;
        const SampleResult r = sample_logits_host(std::span<const float>{}, cfg);
        check(r.token_id == -1, "empty logits must return token_id == -1");
        check(r.host_logits_saved_bytes == 0ULL, "empty logits saved bytes must be 0");
    }

    // Single-token vocab (V == 1) must always return token 0 with prob 1.0.
    {
        const std::vector<float> one = {-4.5f};
        SamplerConfig cfg = SamplerConfig::nemochonk_default(22ULL, 0ULL);
        cfg.vocab_size = 1;
        for (uint64_t step = 0; step < 16; ++step) {
            cfg.step = step;
            const SampleResult r = sample_logits_host(one, cfg);
            check(r.token_id == 0, "single-token vocab must pick token 0");
            check(r.kept_candidates == 1, "single-token vocab kept_candidates must be 1");
            check(std::abs(r.selected_prob - 1.0) < 1e-12, "single-token prob must be 1.0");
            check(r.token_id == reference_sort_sample(one, cfg),
                  "single-token must match independent sort reference");
        }
    }

    // Non-finite temperatures (NaN, +Inf, -Inf) must remain finite and in-bounds.
    {
        const std::vector<float> logits = {1.0f, 5.0f, 3.0f, 2.0f};
        const float temps[3] = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };
        for (float t : temps) {
            SamplerConfig cfg = SamplerConfig::nemochonk_default(33ULL, 5ULL);
            cfg.vocab_size = static_cast<int32_t>(logits.size());
            cfg.temperature = t;
            const SampleResult r = sample_logits_host(logits, cfg);
            check(r.token_id >= 0 && r.token_id < 4, "non-finite temp must pick valid token");
            check(std::isfinite(r.selected_prob), "non-finite temp must produce finite prob");
        }
    }
}

}  // namespace

int main() {
    run_test("greedy_and_pcie_contract", test_greedy_and_pcie_contract);
    run_test("min_p_filtering", test_min_p_filtering);
    run_test("top_p_truncation", test_top_p_truncation);
    run_test("top_k_and_combined_filters", test_top_k_and_combined_filters);
    run_test("production_vocab_sizes_and_pcie_savings", test_production_vocab_sizes_and_pcie_savings);
    run_test("determinism_and_stateless_prng", test_determinism_and_stateless_prng);
    run_test("nan_inf_and_shift_safety", test_nan_inf_and_shift_safety);
    run_test("wave32_ballot_mbcnt_and_radix_keys", test_wave32_ballot_mbcnt_and_radix_keys);
    run_test("empty_single_and_invalid_temperature_guards", test_empty_single_and_invalid_temperature_guards);

    std::printf("\nSummary: %d/%d tests passed (%d failures)\n",
                g_tests_passed, g_tests_run, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
