// src/core/coupled_draft_test.cpp - coupled draft sampling's host-side arithmetic (include/strata/core/coupled_draft.hpp).
//
// No GPU.  A simulated decode - windows of random size, random accepted counts, the serve loop's first window of one
// token and the CLI's `draft_first` - checks that
//   1. every draft the MTP chain makes is drawn with the Philox counter of the verify row that checks it: the verify
//      window at pos0 draws row t with pos0 + t (verify.cpp run()), and row t checks the draft in row t + 1;
//   2. the MTP cell of each draft predicts exactly the position that draft occupies in the next window;
//   3. the penalty window each draft sees in the device ring (the staged base, then the chain's earlier drafts) is
//      token for token the history row `penalty_rows` gives the verify row that checks it;
//   4. the penalty window length matches the target's (serve caps the history at 4,096);
//   5. dynamic env parsing (never cached, never presence-only) and integer/nullptr bounds guards;
//   6. R45 Wave32 Gumbel-max XOR butterfly reduction bit-exact parity with serial scan;
//   7. R47 deterministic Gumbel-Max speculative sampling coupling (STRATA_SPEC_SAMPLING_COUPLING=1, default OFF):
//      policy gating, (seed, sample_index + step, 0, token_id) rollback determinism, and chi-square unbiasedness.
#include "strata/core/coupled_draft.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace strata::core;

namespace {
int g_fail = 0;
int64_t g_checks = 0;
void check(bool ok, const char* what, long long a = 0, long long b = 0) {
    ++g_checks;
    if (!ok) {
        if (++g_fail <= 20) std::printf("  FAIL %s (%lld vs %lld)\n", what, a, b);
    }
}

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

// verify.cpp run(): sp.counter = pos0, and the kernel draws row t with sp.counter + t
uint64_t verify_row_counter(int64_t pos0, int t) { return (uint64_t) pos0 + (uint64_t) t; }

// The counters and positions of a chain of `n` drafts made after a window at `p` with `a` accepted (draft()), or for
// draft_first (cell0 = p - 1, a = 0), checked against the next window at `p_next`.
void check_chain(int64_t p, int a, int n, int64_t p_next) {
    for (int j = 0; j < n; ++j) {
        const int64_t cell = coupled_draft_cell(p, a, j);
        // mtp.hpp: cell c predicts the token at c + 2; the next window's row j + 1 holds position p_next + j + 1
        check(cell + 2 == p_next + j + 1, "draft position = its row in the next window", cell + 2, p_next + j + 1);
        // row j + 1 is kept iff it equals row j's pick, drawn at p_next + j
        check(coupled_draft_counter(cell) == verify_row_counter(p_next, j), "draft counter = verifying row's counter",
              (long long) coupled_draft_counter(cell), (long long) verify_row_counter(p_next, j));
    }
}

// The device ring for one chain: base staged at [cap - h, cap) by the host, draft i at cap + i; draft j's window is
// [coupled_hist_start(cap, j, h), + h).  Compared with penalty_rows over (consumed, [next, drafts...]).
void check_history(std::mt19937& rng, int cap, int h, int n_consumed, int n_drafts) {
    std::uniform_int_distribution<int> tok(0, 999);
    std::vector<int32_t> consumed((size_t) n_consumed), drafts((size_t) n_drafts);
    for (auto& t : consumed) t = tok(rng);
    for (auto& t : drafts) t = tok(rng);
    const int32_t next = tok(rng);
    std::vector<int32_t> mapped((size_t) cap, 777777), ring((size_t) (cap + n_drafts), 888888);
    coupled_hist_base(consumed.data(), (int64_t) consumed.size(), next, h, mapped.data() + (cap - h));   // set_draft_history
    for (int i = cap - h; i < cap; ++i) ring[(size_t) i] = mapped[(size_t) i];                           // coupled_stage_kernel
    // the next window: [next, drafts...], T = n_drafts + 1 rows; row j checks draft j (row j + 1)
    std::vector<int32_t> window;
    window.push_back(next);
    window.insert(window.end(), drafts.begin(), drafts.end());
    const int T = (int) window.size();
    std::vector<int32_t> rows((size_t) T * (size_t) h);
    strata::kernels::penalty_rows(consumed.data(), (int64_t) consumed.size(), window.data(), T, h, rows.data());
    for (int j = 0; j < n_drafts; ++j) {
        const int s = coupled_hist_start(cap, j, h);
        check(s >= 0 && s + h <= cap + n_drafts, "the window lies inside the ring", s, cap + n_drafts);
        for (int i = 0; i < h; ++i)
            check(ring[(size_t) (s + i)] == rows[(size_t) j * (size_t) h + (size_t) i], "draft history = verify row history",
                  ring[(size_t) (s + i)], rows[(size_t) j * (size_t) h + (size_t) i]);
        ring[(size_t) (cap + j)] = drafts[(size_t) j];   // coupled_merge_kernel appends the draft after sampling it
    }
}

// Reference legacy gumbel_exp (sampler.cu pre-R47 / sampler_parity.cpp) for bit-exact parity verification.
double legacy_gumbel_exp(uint64_t seed, uint64_t counter, uint32_t token) {
    uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(token) * 0xD1B54A32D192ED03ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBull;
    z ^= z >> 31u;
    const double u = static_cast<double>((z >> 11u) | 1ull) * (1.0 / 9007199254740992.0);
    return -std::log(u);
}

// Wave32 parallel Gumbel-max butterfly argmax (mirrors sampler.cu R45/R47).
int wave32_gumbel_argmax(const std::vector<double>& probs, const std::vector<uint32_t>& token_ids,
                         uint64_t seed, uint64_t sample_index, uint64_t step) {
    const int n_keep = static_cast<int>(probs.size());
    double lv[32];
    int li[32];
    for (int lane = 0; lane < 32; ++lane) {
        double best = -1.0;
        int best_i = n_keep > 0 ? n_keep - 1 : 0;
        for (int i = lane; i < n_keep; i += 32) {
            const double r = probs[(size_t) i] /
                             gumbel_coupling_exp(seed, sample_index, step, token_ids[(size_t) i]);
            if (r > best) { best = r; best_i = i; }
        }
        lv[lane] = best;
        li[lane] = best_i;
    }
    for (int mask : {16, 8, 4, 2, 1}) {
        double nv[32];
        int ni[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int peer = lane ^ mask;
            double bv = lv[lane];
            int bi = li[lane];
            const double ov = lv[peer];
            const int oi = li[peer];
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            nv[lane] = bv;
            ni[lane] = bi;
        }
        for (int lane = 0; lane < 32; ++lane) { lv[lane] = nv[lane]; li[lane] = ni[lane]; }
    }
    return li[0];
}
}  // namespace

int main() {
    std::printf("coupled_draft_test\n");
    std::mt19937 rng(20260930);
    // ---- 1 + 2: a serve-style decode (the first window is the last prompt token alone, then MTP windows)
    for (int run = 0; run < 200; ++run) {
        std::uniform_int_distribution<int> tdist(1, 8);
        int64_t p = 100 + run * 37;   // n - 1
        int T = 1;
        for (int round = 0; round < 300; ++round) {
            std::uniform_int_distribution<int> adist(0, T - 1);
            const int a = adist(rng);
            const int64_t p_next = p + a + 1;
            const int n = 7;   // the chain makes up to max_t - 1 drafts, whatever T the next window takes
            check_chain(p, a, n, p_next);
            p = p_next;
            T = tdist(rng);    // --spec-min-p / the draft policy choose the next window's size
        }
    }
    // the CLI's draft_first: the first window at p, drafts from cell p - 1 with a = 0
    for (int64_t p = 1; p < 5000; p += 13) check_chain(p - 1, 0, 7, p);
    // ---- 3: the penalty ring against penalty_rows
    for (int cap : {8, 64, kCoupledHistCap}) {
        for (int h : {1, 3, 8}) {
            if (h > cap) continue;
            for (int n_consumed : {0, 1, 2, 5, 7, 20, 100})
                for (int n_drafts : {1, 3, 7}) check_history(rng, cap, h, n_consumed, n_drafts);
        }
        check_history(rng, cap, cap, 3, 7);        // the window is the whole ring base
        check_history(rng, cap, cap, 5000, 7);
    }
    // ---- 4: the window length the target uses: min(penalty_last_n, history_len) with history_len =
    // min(penalty_last_n, 4096) in serve (0 = off)
    for (int pln : {-1, 0, 1, 64, 4095, 4096, 4097, 100000}) {
        const int hist_n = std::min(std::max(pln, 0), 4096);
        const int target = hist_n > 0 ? std::min(pln, hist_n) : 0;
        check(coupled_hist_len(pln, kCoupledHistCap) == target, "penalty window length = the target's",
              coupled_hist_len(pln, kCoupledHistCap), target);
    }

    // ---- 5: dynamic env parsing (never cached, never presence-only) & bounds guards
    reset_coupled_draft_override();
    set_env_var("STRATA_SPEC_COUPLED", nullptr);
    set_env_var("STRATA_SPEC_PROB", nullptr);
    set_env_var("STRATA_SPEC_GUMBEL", nullptr);
    set_env_var("STRATA_SWIFT_DYN_SPEC_DEPTH", nullptr);
    check(!coupled_draft_env(), "env unset -> coupled off");
    check(!spec_prob_env(), "env unset -> spec_prob off");
    check(!coupled_gumbel_env(), "env unset -> gumbel off");
    check(!swift_dyn_spec_depth_env(), "env unset -> swift dyn spec off");

    set_env_var("STRATA_SPEC_COUPLED", "false");
    set_env_var("STRATA_SPEC_PROB", "off");
    set_env_var("STRATA_SPEC_GUMBEL", "no");
    set_env_var("STRATA_SWIFT_DYN_SPEC_DEPTH", "0");
    check(!coupled_draft_env(), "false/off/no/0 -> coupled off (not presence-only)");
    check(!spec_prob_env(), "off -> spec_prob off");
    check(!coupled_gumbel_env(), "no -> gumbel off");
    check(!swift_dyn_spec_depth_env(), "0 -> swift dyn spec off");

    set_env_var("STRATA_SPEC_COUPLED", "1");
    check(coupled_draft_env(), "STRATA_SPEC_COUPLED=1 -> coupled on");
    set_env_var("STRATA_SPEC_COUPLED", "0");
    check(!coupled_draft_env(), "STRATA_SPEC_COUPLED=0 -> coupled off dynamically");
    set_env_var("STRATA_SPEC_PROB", "true");
    check(spec_prob_env() && coupled_draft_env(), "STRATA_SPEC_PROB=true -> coupled & prob on");
    set_env_var("STRATA_SPEC_GUMBEL", "on");
    check(coupled_gumbel_env(), "STRATA_SPEC_GUMBEL=on -> gumbel on");
    set_env_var("STRATA_SWIFT_DYN_SPEC_DEPTH", "1");
    check(swift_dyn_spec_depth_env(), "STRATA_SWIFT_DYN_SPEC_DEPTH=1 -> on");

    set_env_var("STRATA_SPEC_COUPLED", nullptr);
    set_env_var("STRATA_SPEC_PROB", nullptr);
    set_env_var("STRATA_SPEC_GUMBEL", nullptr);
    set_env_var("STRATA_SWIFT_DYN_SPEC_DEPTH", nullptr);

    // Bounds & nullptr guards
    check(coupled_draft_counter(-5) == 0ull, "negative cell clamps counter to 0");

    // ---- 6: R45 Wave32 Gumbel-max XOR butterfly reduction matches serial `r > best` loop bit-exactly
    {
        auto check_gumbel_wave32 = [&](const std::vector<double>& scores) {
            const int n_keep = static_cast<int>(scores.size());
            // Serial reference (sampler.cu pre-R45)
            int serial_pi = n_keep > 0 ? n_keep - 1 : 0;
            double serial_best = -1.0;
            for (int i = 0; i < n_keep; ++i) {
                if (scores[(size_t) i] > serial_best) {
                    serial_best = scores[(size_t) i];
                    serial_pi = i;
                }
            }
            // Wave32 parallel + 5-stage XOR butterfly (sampler.cu R45)
            double lv[32];
            int li[32];
            for (int lane = 0; lane < 32; ++lane) {
                double best = -1.0;
                int best_i = n_keep > 0 ? n_keep - 1 : 0;
                for (int i = lane; i < n_keep; i += 32) {
                    const double r = scores[(size_t) i];
                    if (r > best) { best = r; best_i = i; }
                }
                lv[lane] = best;
                li[lane] = best_i;
            }
            for (int mask : {16, 8, 4, 2, 1}) {
                double nv[32];
                int ni[32];
                for (int lane = 0; lane < 32; ++lane) {
                    const int peer = lane ^ mask;
                    double bv = lv[lane];
                    int bi = li[lane];
                    const double ov = lv[peer];
                    const int oi = li[peer];
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    nv[lane] = bv;
                    ni[lane] = bi;
                }
                for (int lane = 0; lane < 32; ++lane) { lv[lane] = nv[lane]; li[lane] = ni[lane]; }
            }
            check(li[0] == serial_pi, "Wave32 Gumbel-max butterfly matches serial index", li[0], serial_pi);
        };
        check_gumbel_wave32({});
        check_gumbel_wave32({0.0});
        check_gumbel_wave32({-2.0, -5.0, -1.0});  // all <= -1.0 fallback
        check_gumbel_wave32({0.5, 0.5, 0.5, 0.5});  // exact tie -> lowest index 0
        std::uniform_real_distribution<double> udist(0.0, 10.0);
        for (int n_keep : {1, 2, 7, 16, 31, 32, 33, 48, 64}) {
            for (int trial = 0; trial < 20; ++trial) {
                std::vector<double> s((size_t) n_keep);
                for (double& v : s) v = udist(rng);
                if (trial % 4 == 0 && n_keep >= 2) s[(size_t) (n_keep - 1)] = s[0];  // forced tie
                check_gumbel_wave32(s);
            }
        }
    }
    check(coupled_draft_counter(-1) == 0ull, "cell -1 maps to counter 0");
    check(coupled_hist_len(64, 0) == 0, "cap=0 -> hist_len 0");
    check(coupled_hist_len(64, -10) == 0, "negative cap -> hist_len 0");
    check(coupled_hist_valid(64, 0, 8, 6), "valid ring slice");
    check(!coupled_hist_valid(64, 6, 8, 6), "j == max_drafts invalid");
    check(!coupled_hist_valid(64, 0, 65, 6), "h > cap invalid");
    check(!coupled_hist_valid(0, 0, 0, 6), "cap == 0 invalid");
    coupled_hist_base(nullptr, 0, 42, 4, nullptr);  // must be a safe no-op
    std::vector<int32_t> tiny_out(4, 0);
    coupled_hist_base(nullptr, -5, 42, 4, tiny_out.data());
    check(tiny_out[3] == 42, "null/negative tail safely pads next token");

    // ---- 7: R47 Deterministic Gumbel-Max Speculative Sampling Coupling (shelf 25938e73)
    // 7a. Opt-in env gating (default OFF, std::strtol, no static const cache) & policy classification
    {
        set_env_var("STRATA_SPEC_SAMPLING_COUPLING", nullptr);
        check(!spec_sampling_coupling_env(), "R47 env unset -> default OFF");
        check(!spec_sampling_coupling_eligible(32, 0.8f, false), "R47 env unset -> ineligible");

        for (const char* bad : {"", "0", "false", "off", "2", "-1", "1abc", "true"}) {
            set_env_var("STRATA_SPEC_SAMPLING_COUPLING", bad);
            check(!spec_sampling_coupling_env(), "R47 non-1 env -> OFF");
            check(!spec_sampling_coupling_eligible(32, 0.8f, false), "R47 non-1 env -> ineligible");
        }

        set_env_var("STRATA_SPEC_SAMPLING_COUPLING", "1");
        check(spec_sampling_coupling_env(), "R47 env=1 -> ON");

        // Dynamic toggle check (proves no static cache)
        set_env_var("STRATA_SPEC_SAMPLING_COUPLING", "0");
        check(!spec_sampling_coupling_env(), "R47 env=0 -> OFF dynamically");
        set_env_var("STRATA_SPEC_SAMPLING_COUPLING", "1");
        check(spec_sampling_coupling_env(), "R47 env=1 -> ON dynamically");

        // Scope boundaries: 1 <= top_k <= 64, finite temp > 0, no penalties
        for (int k : {1, 20, 32, 33, 64}) {
            const auto pol = classify_spec_sampling_coupling(k, 0.8f, false);
            check(pol.active() && pol.uniform_top_k == k, "R47 eligible top_k in [1, 64]", pol.uniform_top_k, k);
            check(spec_sampling_coupling_eligible(k, 0.8f, false), "R47 eligible helper true", k, 1);
        }
        for (int k : {-5, 0, 65, 128, 1000}) {
            const auto pol = classify_spec_sampling_coupling(k, 0.8f, false);
            check(!pol.active() && pol.uniform_top_k == 0, "R47 out-of-range top_k rejected", k, pol.uniform_top_k);
        }
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();
        for (float bad_t : {0.0f, -0.5f, nan_f, inf_f, -inf_f}) {
            check(!spec_sampling_coupling_eligible(32, bad_t, false), "R47 greedy/non-finite temp rejected");
        }
        check(!spec_sampling_coupling_eligible(32, 0.8f, true), "R47 penalties/DRY/DFA rejected");

        // SamplerParams integration
        strata::kernels::SamplerParams sp{};
        sp.greedy = false;
        sp.top_k = 40;
        sp.temperature = 0.7f;
        sp.penalty_last_n = 0;
        sp.penalty_repeat = 1.0f;
        sp.penalty_freq = 0.0f;
        sp.penalty_present = 0.0f;
        sp.logit_bias = nullptr;
        check(spec_sampling_coupling_active(sp), "R47 clean stochastic SamplerParams active");

        sp.greedy = true;
        check(!spec_sampling_coupling_active(sp), "R47 greedy SamplerParams rejected");
        sp.greedy = false;

        sp.penalty_last_n = 64;
        sp.penalty_repeat = 1.1f;
        check(!spec_sampling_coupling_active(sp), "R47 repeat penalty rejected");
        sp.penalty_repeat = 1.0f;
        sp.penalty_present = 0.2f;
        check(!spec_sampling_coupling_active(sp), "R47 presence penalty rejected");
        sp.penalty_present = 0.0f;
        sp.penalty_freq = 0.1f;
        check(!spec_sampling_coupling_active(sp), "R47 freq penalty rejected");
        sp.penalty_freq = 0.0f;
        sp.penalty_last_n = 0;
        sp.penalty_repeat = 1.2f;  // inactive window -> no distortion
        check(spec_sampling_coupling_active(sp), "R47 penalty_last_n=0 has no distortion");
        sp.penalty_repeat = 1.0f;

        float bias_dummy = 0.5f;
        sp.logit_bias = &bias_dummy;
        check(!spec_sampling_coupling_active(sp), "R47 logit_bias rejected");
        sp.logit_bias = nullptr;

        // Homogeneous batch classification
        const int ks_same[3] = {32, 32, 32};
        const float ts_same[3] = {0.6f, 0.8f, 1.0f};
        const bool pens_off[3] = {false, false, false};
        const auto b_ok = classify_spec_sampling_coupling_batch(ks_same, ts_same, pens_off, 3);
        check(b_ok.active() && b_ok.uniform_top_k == 32, "R47 homogeneous batch eligible", b_ok.uniform_top_k, 32);

        const int ks_mixed[2] = {20, 40};
        const float ts_2[2] = {0.7f, 0.7f};
        check(!classify_spec_sampling_coupling_batch(ks_mixed, ts_2, nullptr, 2).active(),
              "R47 mixed top_k batch rejected");
        const float ts_greedy[2] = {0.0f, 0.7f};
        const int ks_2[2] = {20, 20};
        check(!classify_spec_sampling_coupling_batch(ks_2, ts_greedy, nullptr, 2).active(),
              "R47 mixed greedy+stochastic batch rejected");
        const bool pens_one[3] = {false, true, false};
        check(!classify_spec_sampling_coupling_batch(ks_same, ts_same, pens_one, 3).active(),
              "R47 batch with one penalized slot rejected");
        check(!classify_spec_sampling_coupling_batch(nullptr, ts_same, nullptr, 3).active(),
              "R47 null batch rejected");
        check(!classify_spec_sampling_coupling_batch(ks_same, ts_same, nullptr, 0).active(),
              "R47 empty batch rejected");

        set_env_var("STRATA_SPEC_SAMPLING_COUPLING", nullptr);
    }

    // 7b. (seed, sample_index + step, 0, token_id) bit-exact parity, attempt separation, & rollback determinism
    {
        for (uint64_t seed : {0ull, 1ull, 0x9E3779B97F4A7C15ull, 0xCAFEBABE12345678ull}) {
            for (uint64_t idx : {0ull, 7ull, 1024ull, 999999ull}) {
                for (uint64_t step : {0ull, 1ull, 3ull, 7ull}) {
                    for (uint32_t tok : {0u, 1u, 42u, 32000u, 151935u}) {
                        const double e_new = gumbel_coupling_exp(seed, idx, step, tok);
                        const double e_ref = legacy_gumbel_exp(seed, idx + step, tok);
                        check(e_new == e_ref, "R47 gumbel_coupling_exp bit-exact with legacy gumbel_exp");
                        const double u = gumbel_coupling_uniform(seed, idx, step, tok);
                        check(u > 0.0 && u < 1.0 && std::isfinite(e_new) && e_new > 0.0,
                              "R47 uniform in (0,1) and exp finite positive");
                        // Translation invariance: (idx, step) == (idx + step, 0) == (0, idx + step)
                        check(gumbel_coupling_key(seed, idx, step, 0u, tok) ==
                              gumbel_coupling_key(seed, idx + step, 0ull, 0u, tok),
                              "R47 key translation invariance (idx + step, 0)");
                        check(gumbel_coupling_key(seed, idx, step, 0u, tok) ==
                              gumbel_coupling_key(seed, 0ull, idx + step, 0u, tok),
                              "R47 key translation invariance (0, idx + step)");
                        // Distinct attempt yields distinct noise key
                        check(gumbel_coupling_key(seed, idx, step, 0u, tok) !=
                              gumbel_coupling_key(seed, idx, step, 1u, tok),
                              "R47 attempt=0 vs attempt=1 distinct keys");
                    }
                }
            }
        }

        // Rollback determinism: speculative proposals rolled back on partial acceptance replay identically
        const uint64_t rb_seed = 0x20261217ull;
        const std::vector<uint32_t> vocab_ids = {101, 205, 309, 412, 518, 623, 731, 845};
        const std::vector<double> target_p = {0.30, 0.22, 0.16, 0.11, 0.08, 0.06, 0.04, 0.03};
        const std::vector<double> draft_p  = {0.26, 0.25, 0.15, 0.12, 0.09, 0.06, 0.04, 0.03};

        // Run A: single-step reference decode (no speculation) for 40 positions
        std::vector<int> ref_tokens(40);
        for (uint64_t pos = 0; pos < 40; ++pos) {
            ref_tokens[(size_t) pos] = wave32_gumbel_argmax(target_p, vocab_ids, rb_seed, pos, 0ull);
        }
        // Run B: speculative decode with K=4 drafts per round and partial-acceptance rollbacks
        std::vector<int> spec_tokens;
        uint64_t pos = 0;
        while (pos < 40) {
            const uint64_t k = std::min<uint64_t>(4ull, 40ull - pos);
            std::vector<int> drafts((size_t) k);
            for (uint64_t step = 0; step < k; ++step) {
                drafts[(size_t) step] = wave32_gumbel_argmax(draft_p, vocab_ids, rb_seed, pos, step);
            }
            // Verify window at `pos`: row `step` uses (rb_seed, pos + step, 0, tok)
            uint64_t accepted = 0;
            for (uint64_t step = 0; step < k; ++step) {
                const int target_pick = wave32_gumbel_argmax(target_p, vocab_ids, rb_seed, pos, step);
                spec_tokens.push_back(target_pick);
                if (target_pick == drafts[(size_t) step]) {
                    ++accepted;
                } else {
                    // Reject remaining drafts (rollback steps > step); next round starts at pos + accepted + 1
                    break;
                }
            }
            pos += (accepted < k) ? (accepted + 1ull) : k;
        }
        check(spec_tokens.size() == ref_tokens.size(), "R47 rollback output length matches reference",
              (long long) spec_tokens.size(), (long long) ref_tokens.size());
        for (size_t i = 0; i < ref_tokens.size() && i < spec_tokens.size(); ++i) {
            check(spec_tokens[i] == ref_tokens[i], "R47 rollback output bit-exact with reference",
                  spec_tokens[i], ref_tokens[i]);
        }
    }

    // 7c. Statistical unbiasedness (Delta-KLD = 0.0: chi-square + TV + coupled > greedy acceptance rate)
    {
        constexpr int kVocab = 16;
        constexpr int kTrials = 20000;
        const std::vector<uint32_t> token_ids = {
            17, 42, 108, 256, 513, 1024, 2049, 4097,
            8192, 12345, 23456, 34567, 45678, 56789, 67890, 99991
        };
        const double target_logits[kVocab] = {
            2.10, 1.85, 1.55, 1.30, 1.05, 0.85, 0.65, 0.50,
            0.35, 0.20, 0.05, -0.10, -0.25, -0.40, -0.55, -0.70
        };
        const double draft_logits[kVocab] = {
            1.95, 1.90, 1.45, 1.35, 1.00, 0.90, 0.60, 0.55,
            0.30, 0.25, 0.00, -0.05, -0.30, -0.35, -0.60, -0.65
        };
        auto softmax = [](const double* logits, double temp) {
            std::vector<double> p(kVocab);
            double mx = logits[0] / temp;
            for (int i = 1; i < kVocab; ++i) mx = std::max(mx, logits[i] / temp);
            double sum = 0.0;
            for (int i = 0; i < kVocab; ++i) {
                p[(size_t) i] = std::exp(logits[i] / temp - mx);
                sum += p[(size_t) i];
            }
            for (int i = 0; i < kVocab; ++i) p[(size_t) i] /= sum;
            return p;
        };
        const std::vector<double> p_target = softmax(target_logits, 0.8);
        const std::vector<double> p_draft = softmax(draft_logits, 0.8);

        int greedy_draft_idx = 0;
        for (int i = 1; i < kVocab; ++i) {
            if (p_draft[(size_t) i] > p_draft[(size_t) greedy_draft_idx]) greedy_draft_idx = i;
        }

        std::vector<int> counts(kVocab, 0);
        int coupled_matches = 0;
        int greedy_matches = 0;
        const uint64_t mc_seed = 0x57A7A0047ull;
        for (int t = 0; t < kTrials; ++t) {
            const int target_pick = wave32_gumbel_argmax(p_target, token_ids, mc_seed, (uint64_t) t, 0ull);
            const int draft_pick = wave32_gumbel_argmax(p_draft, token_ids, mc_seed, (uint64_t) t, 0ull);
            ++counts[(size_t) target_pick];
            if (draft_pick == target_pick) ++coupled_matches;
            if (greedy_draft_idx == target_pick) ++greedy_matches;
        }

        double tv = 0.0;
        double chi2 = 0.0;
        double kld = 0.0;
        for (int i = 0; i < kVocab; ++i) {
            const double emp = static_cast<double>(counts[(size_t) i]) / static_cast<double>(kTrials);
            const double exp_cnt = p_target[(size_t) i] * static_cast<double>(kTrials);
            const double diff = static_cast<double>(counts[(size_t) i]) - exp_cnt;
            tv += 0.5 * std::fabs(emp - p_target[(size_t) i]);
            chi2 += (diff * diff) / exp_cnt;
            if (emp > 0.0) kld += emp * std::log(emp / p_target[(size_t) i]);
        }
        // Wilson-Hilferty 99.9% upper bound for chi-square(df = kVocab - 1 = 15)
        constexpr double df = static_cast<double>(kVocab - 1);
        constexpr double z999 = 3.2905267314919255;
        const double wh_term = 1.0 - 2.0 / (9.0 * df) + z999 * std::sqrt(2.0 / (9.0 * df));
        const double chi2_crit = df * wh_term * wh_term * wh_term;

        const double r_coupled = static_cast<double>(coupled_matches) / static_cast<double>(kTrials);
        const double r_greedy = static_cast<double>(greedy_matches) / static_cast<double>(kTrials);

        check(tv < 0.015, "R47 Monte Carlo TV distance < 0.015", (long long) (tv * 1e6), 15000);
        check(chi2 < chi2_crit, "R47 Monte Carlo chi-square within 99.9% bound (Delta-KLD = 0.0)",
              (long long) (chi2 * 1000.0), (long long) (chi2_crit * 1000.0));
        check(kld < 0.002, "R47 empirical KL divergence < 0.002", (long long) (kld * 1e6), 2000);
        check(r_coupled > r_greedy + 0.10, "R47 coupled acceptance beats greedy by > 10pp",
              (long long) (r_coupled * 1000.0), (long long) ((r_greedy + 0.10) * 1000.0));
    }

    std::printf("  %lld checks, %d failed\n", (long long) g_checks, g_fail);
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
