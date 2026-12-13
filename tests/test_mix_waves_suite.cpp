// Consolidated C++20 ASan/UBSan behavioral test suite for strata-mix Waves 1-18.
// Replaces fragmented per-wave C++ test files while preserving full behavioral coverage.

#include "strata/core/gfx11_extra.hpp"
#include "mix_l2_pf.hpp"
#include "mix_lossless_sampler.hpp"
#include "mix_spec_prob.hpp"
#include "mix_track1_4_runtime_facade.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fails = 0;
#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            ++g_fails;                                                                             \
        }                                                                                          \
    } while (0)

void set_env(const char* k, const char* v) { setenv(k, v, 1); }
void unset_env(const char* k) { unsetenv(k); }

// --- Wave 18 (#8 SPEC_PROB): Config, Gate, Draft Sampling (Full + FR-Spec), Exact Rejection ---
void test_wave18_spec_prob() {
    unset_env("STRATA_SPEC_PROB");
    unset_env("STRATA_SPEC_MIN_TEMP");
    unset_env("STRATA_SPEC_PROB_DT");
    unset_env("STRATA_SPEC_PROB_GATE");
    {
        const auto cfg = strata::mix::SpecProbConfig::from_env();
        CHECK(!cfg.enabled);
        CHECK(!cfg.active_for(strata::mix::SamplerConfig::ja_chat()));
    }

    set_env("STRATA_SPEC_PROB", "1");
    set_env("STRATA_SPEC_MIN_TEMP", "0.10");
    set_env("STRATA_SPEC_PROB_DT", "0.40");
    set_env("STRATA_SPEC_PROB_GATE", "0.35");
    {
        const auto cfg = strata::mix::SpecProbConfig::from_env();
        CHECK(cfg.enabled);
        CHECK(std::fabs(cfg.min_temp - 0.10f) < 1e-5f);
        CHECK(std::fabs(cfg.draft_temp - 0.40f) < 1e-5f);
        CHECK(std::fabs(cfg.accept_gate - 0.35f) < 1e-5f);
        CHECK(!cfg.active_for(strata::mix::SamplerConfig::exact_greedy()));
        CHECK(cfg.active_for(strata::mix::SamplerConfig::code_json()));
        CHECK(std::fabs(cfg.effective_draft_temp(strata::mix::SamplerConfig::ja_chat()) - 0.40f) < 1e-5f);

        strata::mix::SpecProbGate gate;
        for (int r = 0; r < 7; ++r) gate.record(3, 0, cfg);
        CHECK(!gate.tripped);  // below gate_min_rounds=8
        gate.record(3, 0, cfg);
        CHECK(gate.tripped);
        CHECK(gate.accept_rate() < 0.01f);
    }
    unset_env("STRATA_SPEC_PROB");
    unset_env("STRATA_SPEC_MIN_TEMP");
    unset_env("STRATA_SPEC_PROB_DT");
    unset_env("STRATA_SPEC_PROB_GATE");

    // Draft sampling: full vocab & FR-Spec subset
    std::mt19937_64 rng(42);
    const std::vector<float> logits = {1.0f, 3.0f, 0.5f, -1.0f, 2.0f, 0.0f};
    std::vector<float> q_full;
    const int32_t d_full = strata::mix::sample_spec_prob_draft(
        logits.data(), static_cast<int>(logits.size()), nullptr, 6, 0.8f, rng, q_full);
    CHECK(d_full >= 0 && d_full < 6);
    CHECK(q_full.size() == 6);
    float sum_q = 0.0f;
    for (float x : q_full) sum_q += x;
    CHECK(std::fabs(sum_q - 1.0f) < 1e-4f);

    const int32_t fr_ids[3] = {10, 25, 99};
    const float fr_logits[3] = {0.2f, 2.5f, 1.1f};
    std::vector<float> q_fr;
    const int32_t d_fr = strata::mix::sample_spec_prob_draft(
        fr_logits, 3, fr_ids, 128, 0.7f, rng, q_fr);
    CHECK(d_fr == 10 || d_fr == 25 || d_fr == 99);
    CHECK(q_fr.size() == 128);
    CHECK(q_fr[0] == 0.0f && q_fr[10] > 0.0f && q_fr[25] > 0.0f && q_fr[99] > 0.0f);
    float sum_fr = q_fr[10] + q_fr[25] + q_fr[99];
    CHECK(std::fabs(sum_fr - 1.0f) < 1e-4f);

    // Exact acceptance when p == q (100% accept + bonus)
    strata::mix::SamplerConfig scfg;
    scfg.temperature = 0.8f;
    scfg.top_k = 6;
    scfg.top_p = 1.0f;
    scfg.min_p = 0.0f;
    scfg.repeat_penalty = 1.0f;
    const std::vector<int32_t> hist{};
    const auto p_exact = strata::mix::LosslessSampler::compute_dense_probs(logits, hist, scfg);
    const std::vector<std::vector<float>> q_rows = {p_exact, p_exact};
    const int32_t drafts[2] = {1, 4};
    std::vector<float> flat_target(3 * 6);
    for (int r = 0; r < 3; ++r) {
        std::copy(logits.begin(), logits.end(), flat_target.begin() + r * 6);
    }
    const auto res_all = strata::mix::verify_spec_prob_round(
        drafts, 2, q_rows, flat_target.data(), 6, hist, scfg, rng);
    CHECK(res_all.all_accepted);
    CHECK(res_all.num_accepted == 2);
    CHECK(res_all.tokens.size() == 3);
    CHECK(res_all.tokens[0] == 1 && res_all.tokens[1] == 4);
    CHECK(res_all.tokens[2] >= 0 && res_all.tokens[2] < 6);

    // Disjoint support: q puts 100% on token 3, target strongly favors token 1 -> rejects at 0 and resamples from p
    std::vector<float> q_bad(6, 0.0f);
    q_bad[3] = 1.0f;
    const std::vector<std::vector<float>> q_bad_rows = {q_bad};
    const int32_t bad_draft[1] = {3};
    std::vector<float> sharp_target = {-20.0f, 10.0f, -20.0f, -20.0f, -20.0f, -20.0f,
                                       -20.0f, 10.0f, -20.0f, -20.0f, -20.0f, -20.0f};
    const auto res_rej = strata::mix::verify_spec_prob_round(
        bad_draft, 1, q_bad_rows, sharp_target.data(), 6, hist, scfg, rng);
    CHECK(!res_rej.all_accepted);
    CHECK(res_rej.num_accepted == 0);
    CHECK(res_rej.rejected_index == 0);
    CHECK(res_rej.tokens.size() == 1 && res_rej.tokens[0] == 1);
}

// --- Wave 18 (#12 L2_PF): Range Planner & MiB Budget Cap ---
void test_wave18_l2_pf() {
    unset_env("STRATA_MIX_L2_PF");
    unset_env("STRATA_L2_PF_MIB");
    {
        const auto cfg = strata::mix::MixL2PfConfig::from_env();
        CHECK(!cfg.enabled());
        CHECK(cfg.cap_bytes == (4ull << 20));
    }
    set_env("STRATA_MIX_L2_PF", "2");
    set_env("STRATA_L2_PF_MIB", "2");
    {
        const auto cfg = strata::mix::MixL2PfConfig::from_env();
        CHECK(cfg.enabled());
        CHECK(cfg.mode == 2);
        CHECK(cfg.cap_bytes == (2ull << 20));
    }
    unset_env("STRATA_MIX_L2_PF");
    unset_env("STRATA_L2_PF_MIB");

    alignas(64) uint8_t buf0[4096]{}, buf1[4096]{}, buf2[4096]{};
    const strata::mix::MixL2PfRange ranges[4] = {
        {nullptr, 1024},
        {buf0, 1024},
        {buf1, 2048},
        {buf2, 4096},
    };
    const auto pf = strata::mix::build_mix_l2_prefetch_set(ranges, 4, 2560);
    CHECK(pf.n == 2);  // buf0 (1024) + capped buf1 (1536) == 2560; buf2 skipped
    CHECK(pf.total_bytes == 2560);
    CHECK(pf.bytes[0] == 1024);
    CHECK(pf.bytes[1] == 1536);
}

// --- Wave 17: Linux ROCm 10.2 STRATA_GFX1101_V7=1 parity ---
void test_wave17_gfx11_extra() {
    set_env("STRATA_GFX1101_V7", "1");
    const auto v7 = strata::core::gfx11_discrete_exact_env("gfx1101", /*windows=*/false);
    unset_env("STRATA_GFX1101_V7");
    bool has_queues = false, has_hsa_sdma = false, has_pal = false;
    for (const auto& kv : v7) {
        if (kv.first == "GPU_MAX_HW_QUEUES") has_queues = true;
        if (kv.first == "HSA_ENABLE_SDMA_GPU_POLL" && kv.second == "1") has_hsa_sdma = true;
        if (kv.first.rfind("AMD_PAL_", 0) == 0) has_pal = true;
    }
    CHECK(!has_queues);
    CHECK(!has_pal);
    CHECK(has_hsa_sdma);
}

// --- Waves 1-16: Track 1-4 Runtime Facade & Lossless Sampler ---
void test_track14_facade_and_sampler() {
    strata::mix::Track14RuntimeConfig cfg;
    cfg.enable_lossless_sampler = true;
    cfg.sampler_preset = strata::mix::SamplerPreset::JaChat;
    cfg.enable_composite_drafter = true;
    strata::mix::Track14RuntimeFacade facade(cfg);
    CHECK(facade.active_sampler_config().temperature > 0.0f);

    for (int32_t t : {10, 20, 30, 10, 20}) facade.append_emitted_token(t);
    const auto prop = facade.propose_speculative_step(2);
    CHECK(prop.proposed_tokens.size() <= 2);

    std::mt19937_64 rng(7);
    const std::vector<float> lg = {0.1f, 5.0f, 0.2f, 0.3f};
    const std::vector<int32_t> h = {1, 1, 1};
    const int32_t greedy_tok = strata::mix::LosslessSampler::sample(
        lg, h, strata::mix::SamplerConfig::exact_greedy(), rng);
    CHECK(greedy_tok == 1);
}

}  // namespace

int main() {
    test_wave18_spec_prob();
    test_wave18_l2_pf();
    test_wave17_gfx11_extra();
    test_track14_facade_and_sampler();
    if (g_fails != 0) {
        std::fprintf(stderr, "test_mix_waves_suite: %d FAIL(s)\n", g_fails);
        return 1;
    }
    std::printf("test_mix_waves_suite: PASS\n");
    return 0;
}
