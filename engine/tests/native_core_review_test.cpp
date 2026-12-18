// Hardware-free regressions for native core, speculative decode and Q4 host sampling.
#include "strata/core/expert_cache.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/program/terminal_verify_commit.hpp"
#include "strata/spec/window_rule.hpp"
#include "strata/spec/df2_calibrated_prefix.hpp"
#include "strata/spec/mtp_fixed_t3.hpp"
#include "strata/spec/mtp_no_unused_prob.hpp"
#include "strata/spec/mtp_lookup_handoff.hpp"
#include "strata/spec/wide_lookup_chain.hpp"
#include "strata/core/mtp_distill.hpp"
#include "../src/core/verify_logprob_rows.hpp"
#include "../src/q4lite/q4_sampling.hpp"
#include <cerrno>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>

#define STRATA_EC_NO_VMM 1
namespace strata::core {
namespace {
#include "../src/core/expert_cache_lfu_env.inl"
}
#include "../src/core/expert_cache_vmm_profile.inl"
}
#undef STRATA_EC_NO_VMM

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return false; } } while (0)
namespace {
using namespace strata::core;
using Ranking = std::vector<std::pair<int32_t, int32_t>>;
namespace fs = std::filesystem;

bool profile_checks(const std::string& path) {
    std::string err;
    const Ranking original{{0, 0}, {0, 1}, {1, 1}};
    int64_t slots = 0;
    Ranking ranked;
    CHECK(write_expert_profile(path, 2, 2, original, err));
    CHECK(read_expert_profile(path, 2, 2, ranked, slots, err));
    CHECK(ranked == original && slots == 3);
    fs::resize_file(path, 24 + original.size() * 4 - 1);
    CHECK(!read_expert_profile(path, 2, 2, ranked, slots, err));
    CHECK(ranked == original && slots == 3);
    CHECK(write_expert_profile(path, 2, 2, original, err));
    CHECK(!write_expert_profile(path, 2, 2, {{0, 1}, {0, 1}}, err));
    CHECK(read_expert_profile(path, 2, 2, ranked, slots, err));
    CHECK(ranked == original && slots == 3);
    for (uint16_t bad : {1, 2}) {
        auto* f = std::fopen(path.c_str(), "r+b");
        CHECK(f && !std::fseek(f, 24 + 4, SEEK_SET));
        const uint16_t row[2] = {bad, 1};  // duplicate final entry or outside layer range
        CHECK(std::fwrite(row, 2, 2, f) == 2 && !std::fclose(f));
        CHECK(!read_expert_profile(path, 2, 2, ranked, slots, err));
        CHECK(ranked == original && slots == 3);
    }
    // Sparse rosters use the sorted fallback, dense Swift rosters use
    // the bitmap. Both must leave previous outputs intact on rejection.
    for (const int experts : {8, 256}) {
        const Ranking expected{{0, 0}, {0, 1}};
        CHECK(write_expert_profile(path, 1, experts, expected, err));
        CHECK(read_expert_profile(path, 1, experts, ranked, slots, err));
        CHECK(ranked == expected && slots == 2);
        auto* f = std::fopen(path.c_str(), "r+b");
        CHECK(f && !std::fseek(f, 24 + 4, SEEK_SET));
        const uint16_t row[2] = {};
        CHECK(std::fwrite(row, 2, 2, f) == 2 && !std::fclose(f));
        CHECK(!read_expert_profile(path, 1, experts, ranked, slots, err));
        CHECK(err == "read_expert_profile: duplicate ranked pair" && ranked == expected && slots == 2);
    }
    return true;
}
bool tied_profile_ranking() {
    std::string err;
    const Ranking prior{{1, 2}, {0, 1}, {0, 1}, {-1, 0}, {0, 0}, {1, 9}};
    const Ranking first{{1, 2}, {0, 1}, {0, 0}, {0, 2}, {1, 0}, {1, 1}};
    for (const auto& heat : {std::vector<double>{}, std::vector<double>(3, -0.0),
                             std::vector<double>(6, 6.0)}) {
        CHECK(rank_learned_profile(2, 3, {}, heat, prior) == first);
    }
    // Residency is the primary key when LFU is OFF. Check both buckets,
    // including prior duplicates and a short non-resident tail.
#if !defined(_WIN32)
    CHECK(setenv("STRATA_EXPERT_CACHE_LFU_GUARD", "0", 1) == 0);
    CHECK(rank_learned_profile(2, 3, {0, 1, 1, 0}, {}, prior) ==
          (Ranking{{0, 1}, {0, 2}, {1, 2}, {0, 0}, {1, 0}, {1, 1}}));
    CHECK(setenv("STRATA_EXPERT_CACHE_LFU_GUARD", "1", 1) == 0);
    CHECK(rank_learned_profile(2, 3, {0, 1, 1, 0}, {}, prior) == first);
    CHECK(rank_learned_profile(2, 3, {0, 1, 1, 0}, std::vector<double>(6, 1.0), prior) ==
          (Ranking{{0, 1}, {0, 2}, {1, 2}, {0, 0}, {1, 0}, {1, 1}}));
    CHECK(unsetenv("STRATA_EXPERT_CACHE_LFU_GUARD") == 0);
#endif
    // A single unequal finite value must still beat the prior rank.
    CHECK(rank_learned_profile(2, 3, {}, {0, 0, 7}, prior).front() == (std::pair<int32_t, int32_t>{0, 2}));
    return true;
}
bool sparse_profile_ranking() {
    std::string err;
    const Ranking prior{{1, 2}, {0, 1}, {0, 1}, {-1, 0}, {0, 0}, {1, 9}};
    // Positives, signed zero, missing heat and nonfinite values span the
    // same primary tier. The only equal-key ordering is prior then index.
    std::vector<double> heat(1024, 0.0);
    heat[1] = 3;
    heat[2] = -4;
    heat[3] = -0.0;
    heat[4] = std::numeric_limits<double>::quiet_NaN();
    heat[5] = std::numeric_limits<double>::infinity();
    const auto r = rank_learned_profile(4, 256, {}, heat, prior);
    CHECK(r.size() == 1024 && (r.front() == std::pair<int32_t, int32_t>{0, 1}));
    CHECK((r[1] == std::pair<int32_t, int32_t>{1, 2}) &&
          (r[2] == std::pair<int32_t, int32_t>{0, 0}));
    CHECK((r[1021] == std::pair<int32_t, int32_t>{0, 2}) &&
          (r[1022] == std::pair<int32_t, int32_t>{0, 4}) &&
          (r[1023] == std::pair<int32_t, int32_t>{0, 5}));
    return true;
}
bool distill_checks(const std::string& path) {
    using namespace strata::core::mtp_distill;
    constexpr size_t rows = 2051; // two full chunks plus a tail
    std::vector<int32_t> ids(rows);
    for (size_t i = 0; i < rows; ++i) ids[i] = (int32_t) i;
    std::vector<uint8_t> base(18 * rows, 0);
    auto h = header(32, (int) rows, ids, base);
    std::string err;
    for (int mode = 0; mode < 7; ++mode) {
        auto data = base;
        if (mode != 6) {
            data[0] = 10;
            data[1024 * 18 + 1] = 25;
            data[18 * (rows - 1)] = 5;
        }
        if (mode == 1) data.back() ^= 1;             // altered final codes; CRC valid
        if (mode == 2) data[18 * (rows - 1) + 1] = 0x7c; // FP16 infinity
        h[4] = crc(data.data(), data.size());
        if (mode == 3) ++h[4];
        if (mode == 4) data.pop_back();
        if (mode == 5) data.push_back(0);
        auto* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite("SMTPOUT1", 1, 8, f) == 8 && std::fwrite(h.data(), 4, 5, f) == 5);
        CHECK(std::fwrite(data.data(), 1, data.size(), f) == data.size() && !std::fclose(f));
        size_t changed = 98;
        auto candidate = base;
        const auto* storage = candidate.data();
        if (mode == 0 || mode == 6) {
            CHECK(load(path.c_str(), h, candidate, err, &changed));
            CHECK(candidate == data && changed == (mode == 0 ? 3u : 0u));
            CHECK(storage == candidate.data());
        } else {
            CHECK(!load(path.c_str(), h, candidate, err, &changed));
            CHECK(candidate == base && changed == 98);
        }
    }
    return true;
}
bool fixed_t3_checks() {
    using namespace strata::spec;
    auto selected = [](const char* id, const char* relay, const char* graph = nullptr,
                       bool eligible = true, int width = 3, int vocab = 95324) {
        return fixed_t3_mode(id, relay, graph, eligible, width, vocab);
    };
    CHECK(selected(nullptr, nullptr) == FixedT3::off);
    CHECK(selected("1", nullptr) == FixedT3::ids);
    CHECK(selected("0", "1") == FixedT3::relay);
    CHECK(selected("1", "1") == FixedT3::off);
    CHECK(selected("10", nullptr) == FixedT3::off);
    CHECK(selected("1", "0", "1") == FixedT3::off);
    CHECK(selected(nullptr, "1", nullptr, false) == FixedT3::off);
    CHECK(selected(nullptr, "1", nullptr, true, 2) == FixedT3::off);
    CHECK(selected("1", nullptr, nullptr, true, 3, 48000) == FixedT3::off);

    MtpTailRelay h;
    CHECK(!h.offer());
    // Single short matches don't qualify, identical repeats do. The
    // second ID is conditional on a real, agreeing neural first ID.
    h.start();
    for (int id : {1,2,3,4,5,1,2,3}) h.append(id);
    CHECK(!h.offer());
    for (int id : {4,5,1,2,3}) h.append(id);
    auto o = h.offer();
    CHECK(o && o.tail_for(4) == 5 && o.tail_for(0) == -1 && o.tail_for(-1) == -1);
    for (int id : {4,6,1,2,3}) h.append(id);
    CHECK(!h.offer());  // conflicting evidence revoked the short match
    h.start();
    for (int id : {1,2,3,4,5,6,7,8,0,1,2,3,4,5,6,7}) h.append(id);
    CHECK(h.offer().tail_for(8) == 0);
    h.verdict(0);   // first draft rejected: tail not evaluated
    CHECK(h.offer().tail_for(8) == 0);
    h.verdict(1);   // first accepted, second rejected: cool down
    CHECK(!h.offer());
    for (int i = 0; i < 16; ++i)
        for (int id : {8,0,1,2,3,4,5,6,7}) h.append(id);
    CHECK(h.offer().tail_for(8) == 0);
    h.start();
    CHECK(!h.offer());  // never leak previous prompt state

    // Fixed-width target. Inject both first/second mismatches, EOS and
    // output limits. Only target-covered emissions may enter history.
    for (int first_ok = 0; first_ok <= 1; ++first_ok)
        for (int tail_ok = 0; tail_ok <= 1; ++tail_ok)
            for (int eos = 0; eos <= 12; ++eos)
                for (int cap = 1; cap <= 12; ++cap) {
                    h.start();
                    for (int id : {1,2,3,4,5,6,7,8,9,1,2,3,4,5,6,7}) h.append(id);
                    const int target[] = {first_ok ? 8 : 99, tail_ok ? 9 : 88, 10,11,12,13,14,15,16,17,18,19,20,21};
                    int written = 0;
                    while (written < cap && (!eos || written < eos)) {
                        const int neural = written == 0 ? 8 : target[written];
                        const int shortcut = h.offer().tail_for(neural);
                        CHECK(written != 0 || shortcut == 9);
                        const int second = shortcut >= 0 ? shortcut : target[written + 1];
                        int kept = 1 + (neural == target[written] ? 1 + (second == target[written + 1]) : 0);
                        if (shortcut >= 0) h.verdict(kept - 1);
                        kept = serve_stop_bound(kept, cap - written, target + written, [&](int32_t id) {
                            return eos && id == target[eos - 1];
                        });
                        for (int j = 0; j < kept; ++j) {
                            const int emitted = (j == 0 && kept > 1) ? neural : (j == 1 && kept > 2) ? second : target[written];
                            CHECK(emitted == target[written]);
                            h.append(emitted);
                            ++written;
                        }
                    }
                    CHECK(written == (eos ? std::min(cap, eos) : cap));
                }
    return true;
}

bool mtp_unused_prob_checks() {
    using namespace strata::spec;
    MtpConfidenceUse use;
    use.serial_native_greedy = true;
    CHECK(mtp_unused_prob_mode("0", use) == 0 && mtp_unused_prob_mode("1", use) == 1);
    for (const char* flag : {static_cast<const char*>(nullptr), "", "1 ", "01", "on", "2"})
        CHECK(mtp_unused_prob_mode(flag, use) < 0);
    bool MtpConfidenceUse::* blockers[] = {&MtpConfidenceUse::policy, &MtpConfidenceUse::diagnostic,
                                           &MtpConfidenceUse::lookup_chain, &MtpConfidenceUse::other_drafter};
    for (auto bit : blockers) {
        auto needed = use;
        needed.*bit = true;
        CHECK(mtp_unused_prob_mode("1", needed) < 0);
    }
    for (auto field : {&MtpConfidenceUse::min_probability, &MtpConfidenceUse::product_cut,
                       &MtpConfidenceUse::cumulative_mass}) {
        for (double value : {0.01, -1.0, std::numeric_limits<double>::quiet_NaN()}) {
            auto needed = use; needed.*field = value;
            CHECK(mtp_unused_prob_mode("1", needed) < 0);
        }
    }
    use.serial_native_greedy = false;
    CHECK(mtp_unused_prob_mode("1", use) < 0);
    const float probabilities[] = {0.01f, 0.95f, 0.5f, 0.0f};
    for (int cap : {2, 3, 4, 5})
        for (bool first : {false, true}) {
            WindowRuleIn w{};
            w.use_mtp = w.draft_on = true; w.cap = cap; w.start = cap + 2; w.first_window = first;
            w.dprob = probabilities;
            const auto reference = choose_window(w);
            w.dprob = nullptr;
            CHECK(choose_window(w) == reference);
        }
    return true;
}
bool window_checks() {
    using strata::spec::verify_room;
    // Native GEN: 32K + 8K at the eight-row admission margin. Six valid
    // output tokens still remain, but a 16-row lookup no longer fits.
    CHECK(verify_room(16, 40953, 40968) == 15);
    CHECK(verify_room(16, 40958, 40968) == 10);
    CHECK(verify_room(8, 40958, 40968) == 8);
    CHECK(verify_room(16, 40968, 40968) == 0);
    CHECK(verify_room(16, -1, 40968) == 0);
    // Static and elastic Q4 MTP: the refresh may accept every row, then
    // immediately run K-1 more steps before its first host-visible result.
    for (int k = 1; k <= 8; ++k)
        for (int left = 0; left <= 32; ++left)
            for (int n = 2; n <= 16; ++n) {
                const int ctx = std::numeric_limits<int>::max();
                const int room = verify_room(n, ctx - left, ctx, k - 1);
                CHECK(room == std::clamp(left - (k - 1), 0, n));
                for (int keep = 1; keep <= room; ++keep)
                    CHECK(keep + k - 1 <= left);
            }
    return true;
}
bool mtp_lookup_handoff_checks() {
    using strata::spec::MtpLookupHandoff;
    MtpLookupHandoff h;
    int probes = 0, neural = 0, kv_only = 0;
    auto prep = [&](bool enabled, bool stopped, int room, int n, int m,
                    int source, int picked, int pad, bool catchup_ok = true) {
        return h.prepare(enabled, stopped, 3, room,
                         [&] { ++probes; return MtpLookupHandoff::Probe{n, m, source}; },
                         [&](int, int) { return MtpLookupHandoff::Pick{picked, pad}; },
                         [&](int rows) { ++kv_only; return rows == picked && catchup_ok; },
                         [&] { ++neural; return true; });
    };
    CHECK(prep(false, false, 8, 7, 40, 1, 8, 0) && neural == 1 && probes == 0);
    CHECK(prep(true, false, 8, 7, 7, 1, 8, 0) && neural == 2 && probes == 1);
    CHECK(prep(true, false, 8, 7, 40, 2, 8, 0) && neural == 3);   // numerical proposal
    CHECK(prep(true, false, 8, 7, 40, 1, 2, 0) && neural == 4);   // smaller than MTP
    CHECK(prep(true, false, 8, 7, 40, 1, 0, 0) && neural == 5);   // policy chose MTP
    CHECK(prep(true, false, 8, 6, 40, 1, 8, 1) && neural == 6);   // padding
    CHECK(prep(true, false, 8, 6, 40, 1, 8, 0) && neural == 7);   // insufficient IDs
    CHECK(prep(true, false, 7, 7, 40, 3, 8, 0) && neural == 8);   // does not fit
    CHECK(prep(true, false, 8, 7, 40, 3, 8, 0) && h.kv_only_rows() == 8 &&
          h.probe().count == 7 && kv_only == 1 && h.bypasses() == 1 && neural == 8);
    CHECK(!prep(true, false, 8, 7, 40, 1, 8, 0, false) && h.kv_only_rows() == 0 &&
          kv_only == 2 && h.bypasses() == 1 && neural == 8);
    CHECK(prep(true, true, 8, 7, 40, 1, 8, 0) && h.kv_only_rows() == 0 &&
          h.probe().count < 0 && neural == 8 && probes == 9);
    // One false witness must fall back until a real MTP-backed lookup
    // verifies at least its first proposal. Plain MTP success is not evidence.
    CHECK(prep(true, false, 8, 7, 40, 1, 8, 0));
    h.observe(true, 1);
    CHECK(prep(true, false, 8, 7, 40, 1, 8, 0) && h.kv_only_rows() == 0);
    h.observe(false, 3);
    CHECK(prep(true, false, 8, 7, 40, 1, 8, 0) && h.kv_only_rows() == 0);
    h.observe(true, 2);
    CHECK(prep(true, false, 8, 7, 40, 1, 8, 0) && h.kv_only_rows() == 8);
    return true;
}
// Deterministic target: its next output is the input+1, but a wrong
// proposed row is not part of the committed history and must not leak
// into the next MTP window. Exercise a neural -> lookup -> neural handoff.
bool mtp_lookup_replay_checks() {
    using Handoff = strata::spec::MtpLookupHandoff;
    for (int depth = 0; depth < 8; ++depth)
        for (int cap = 1; cap <= 12; ++cap)
            for (int eos : {103, 106, 110, -1})
                for (bool stop : {false, true}) {
                    Handoff h;
                    std::vector<int> in{100}, target_state, mtp_state, output;
                    int next = 100;
                    bool stopped = false, saw_eos = false;
                    for (int round = 0; (int) output.size() < cap && !saw_eos && !stopped; ++round) {
                        std::vector<int> y;
                        for (int x : in) y.push_back(x + 1);
                        const bool lookup = h.kv_only_rows() > 0;
                        int accepted = 1;
                        while (accepted < (int) in.size() && in[accepted] == y[accepted - 1]) ++accepted;
                        if (round == 1 && lookup && stop) {
                            // STOP between verify and commit owns no part of the lookup.
                            CHECK(target_state == mtp_state && target_state.size() == 1);
                            stopped = true;
                            continue;
                        }
                        accepted = strata::core::serve_stop_bound(accepted, cap - (int) output.size(), y.data(),
                                                                   [&](int tok) { return tok == eos; });
                        CHECK(in[0] == next && accepted >= 1);
                        output.insert(output.end(), y.begin(), y.begin() + accepted);
                        target_state.insert(target_state.end(), in.begin(), in.begin() + accepted);
                        saw_eos = output.back() == eos;
                        h.observe(lookup, accepted);
                        const bool finished = saw_eos || (int) output.size() == cap;
                        next = output.back();
                        std::vector<int> next_window{next};
                        auto refresh = [&] {
                            mtp_state.insert(mtp_state.end(), in.begin(), in.begin() + accepted);
                            return mtp_state == target_state;
                        };
                        CHECK(h.prepare(round == 0, finished, 3, 8,
                                        [] { return Handoff::Probe{7, 12, 1}; },
                                        [](int, int) { return Handoff::Pick{8, 0}; },
                                        [&](int rows) {
                                            for (int j = 1; j < rows; ++j)
                                                next_window.push_back(next + j + (j > depth ? 999 : 0));
                                            return refresh();
                                        },
                                        [&] {
                                            next_window.push_back(next + 1);
                                            next_window.push_back(next + 2);
                                            return refresh();
                                        }));
                        in = std::move(next_window);
                    }
                    const int expected = stopped ? 1 : eos > 0 ? std::min(cap, eos - 100) : cap;
                    CHECK((int) output.size() == expected);
                    CHECK(target_state.size() == output.size());
                    for (int i = 0; i < expected; ++i)
                        CHECK(target_state[i] == 100 + i && output[i] == 101 + i);
                    CHECK(!h.requires_final_upkeep(false));
                    CHECK(h.requires_final_upkeep(true) == (cap > 1));
                    // The last output remains pending; upkeep never consumes
                    // it, or the speculative rows of a discarded STOP window.
                    if (h.requires_final_upkeep(true)) {
                        mtp_state.insert(mtp_state.end(), target_state.begin() + (long) mtp_state.size(), target_state.end());
                        CHECK(mtp_state == target_state);
                    }
                    CHECK(mtp_state.size() <= target_state.size());
                    CHECK(std::equal(mtp_state.begin(), mtp_state.end(), target_state.begin()));
                }
    return true;
}
bool wide_lookup_chain_checks() {
    using namespace strata::spec;
    for (int cap = 1; cap <= 16; ++cap)
        for (int actual = 0; actual <= cap; ++actual)
            for (int prefix = 1; prefix <= 8; ++prefix)
                for (int requested = 0; requested <= 18; ++requested) {
                    const int old = std::max(0, std::min({requested, 7, actual - prefix}));
                    const int expanded = std::max(0, std::min(requested, actual - prefix));
                    CHECK(lookup_chain_budget(requested, prefix, actual, false) == old);
                    CHECK(lookup_chain_budget(requested, prefix, actual, true) == expanded);
                }
    CHECK(lookup_chain_budget(13, 3, 16, true) == 13);
    CHECK(lookup_chain_budget(13, 3, 16, false) == 7);
    WideLookupChainUse s;
    CHECK(!s.requires_final_upkeep(true));
    for (int kept = 1; kept <= 16; ++kept) s.record(3, 13, kept);
    CHECK(s.windows == 16 && s.max_width == 16);
    CHECK(s.requires_final_upkeep(true) && !s.requires_final_upkeep(false));
    CHECK(s.offered_beyond_legacy == 96 && s.committed_beyond_legacy == 21);
    s.record(8, 7, 15);
    CHECK(s.windows == 16 && s.offered_beyond_legacy == 96 && s.committed_beyond_legacy == 21);
    return true;
}
bool q4_sampling_checks() {
    using namespace strata::q4lite;
    SpecSampling q;
    q.think_start_id = 4;
    q.think_end_id = 5;
    const auto env = PhaseSamplingState::from_params(1.f, 0.f, 0.f);
    auto thinking = q.phase_for({4, 5, 4}, env);
    auto answer = q.phase_for({4, 5}, env);
    CHECK(q.needs_row_logits(thinking) && !q.needs_row_logits(answer));
    CHECK(thinking.observe_token(5) && !q.needs_row_logits(thinking));
    CHECK(answer.observe_token(4) && q.needs_row_logits(answer));
    q.answer_temp = .2f;
    CHECK(q.phase_for({4}, env).effective_temp(0.f) == 0.f);
    CHECK(q.phase_for({5}, env).effective_temp(0.f) == .2f);
    CHECK(!q.needs_row_logits(thinking));
    // A speculative suffix is visible only to rows after it. The same
    // prefix fed one token at a time must produce exactly these penalties.
    q.pen_repeat = 2.f;
    q.pen_freq = .5f;
    q.pen_present = .25f;
    CHECK(q.needs_row_logits(thinking));
    const std::vector<int> seq{0, 1, 2, 1, 1, 2, 3, 0};
    std::vector<int> scratch;
    for (int last : {-1, 0, 1, 3, 8, std::numeric_limits<int>::max()})
        for (int from : {-1, 2, 8, 9})
            for (int split = 0; split <= 8; ++split) {
                q.pen_last_n = last;
                q.pen_from = from;
                std::vector<float> a{2.f, -1.f, 3.f, 0.f}, b = a;
                apply_pen_window(a.data(), 4, q, seq.data(), split, seq.data() + split, 8 - split, scratch);
                apply_penalties(b.data(), 4, q, seq, scratch);
                CHECK(a == b);
                const int lo = std::min(8, std::max({0, from, last < 0 ? 0 : 8 - last}));
                const int count = std::count(seq.begin() + lo, seq.end(), 1);
                CHECK(a[1] == (count ? -2.25f - .5f * count : -1.f));
            }
    return true;
}
bool terminal_commit_checks() {
    using strata::program::TerminalVerifyStop;
    using strata::program::terminal_verify_commit;
    int checked = 0;
    for (int width = 1; width <= 8; ++width)
        for (int kept = 1; kept <= width; ++kept)
            for (int rem = 1; rem <= width + 1; ++rem)
                for (int ep = -1; ep < width; ++ep)
                    for (bool deferred : {false, true}) {
                        int ids[8] = {};
                        if (ep >= 0) ids[ep] = 42;
                        const auto stop = [](int x) { return x == 42; };
                        int saved = 0;
                        bool eos = false;
                        // This is the one-shot CLI emission loop, not the
                        // proposed graph-liveness decision.
                        while (saved < kept && saved < rem && !eos) eos = stop(ids[saved++]);
                        const auto cut = terminal_verify_commit(deferred, width, kept, rem, ids, stop);
                        const bool discard = deferred && width > 1 && (eos || saved == rem);
                        CHECK((cut.reason != TerminalVerifyStop::None) == discard);
                        if (discard) {
                            CHECK(cut.emitted == saved);
                            CHECK(cut.reason == (eos ? TerminalVerifyStop::Eos : TerminalVerifyStop::Budget));
                        }
                        ++checked;
                    }
    CHECK(checked > 2000);
    auto stop = [](int) { return true; };
    int valid[] = {1, 2};
    CHECK(terminal_verify_commit(true, 2, 1, 0, valid, stop).reason == TerminalVerifyStop::None);
    CHECK(terminal_verify_commit(true, 2, 3, 1, valid, stop).reason == TerminalVerifyStop::None);
    CHECK(terminal_verify_commit(true, 2, 1, 1, static_cast<int*>(nullptr), stop).reason == TerminalVerifyStop::None);
    return true;
}
bool df2_calibrated_prefix_checks() {
    using strata::spec::Df2CalibratedPrefix;
    Df2CalibratedPrefix low, high;
    CHECK(!low.load_costs("1"));
    CHECK(!low.load_costs("1,0"));
    CHECK(!low.load_costs("1,nan"));
    CHECK(!low.load_costs("1,inf"));
    CHECK(!low.load_costs("1,2,"));
    CHECK(!low.load_costs("1,2,3,4,5,6,7,8,9"));
    CHECK(low.load_costs("1,1.16,1.25,1.31,1.5,1.7,2,2.3"));
    CHECK(high.load_costs("1,1.16,1.25,1.31,1.5,1.7,2,2.3"));
    const float misses[] = {.06f,.73f,.73f,.73f,.73f,.73f,.73f};
    const float hits[] = {.96f,.96f,.96f,.96f,.96f,.96f,.96f};
    for (int i = 0; i < 12; ++i) {
        CHECK(low.choose(6, misses) == 6);
        low.observe(6, 0, misses);
        CHECK(high.choose(6, hits) == 6);
        high.observe(6, 5, hits);
    }
    CHECK(low.probability(.73f) == double(.73f)); // after rejection, there is no observation for later drafts
    CHECK(low.choose(6, misses) == 1);
    CHECK(high.choose(6, hits) == 6);
    CHECK(high.choose(3, hits) <= 3);
    CHECK(low.choose(1, misses) == 1);
    CHECK(low.choose(9, misses) == 9);
    const float invalid[] = {.1f, std::numeric_limits<float>::quiet_NaN()};
    const float outside[] = {.1f, 1.1f};
    CHECK(low.choose(3, invalid) == 3);
    CHECK(low.choose(3, outside) == 3);
    CHECK(low.choose(2, nullptr) == 2);
    low.observe(6, 5, nullptr);
    low.observe(2, -1, misses);
    low.observe(6, 6, misses);
    CHECK(low.rounds() == 12);
    for (int i = 0; i < 3; ++i) {
        CHECK(low.choose(6, misses) == 1);
        low.observe(1, 0, misses);
    }
    CHECK(low.choose(6, misses) == 6); // keep sampling baseline even if width 1 is usually chosen
    low.observe(6, 0, misses);
    CHECK(low.choose(6, misses) == 1);
    CHECK(low.load_costs("1,1.3"));
    CHECK(low.rounds() == 0);
    CHECK(low.choose(6, misses) == 6);

    // Fixed target replay independent of the window policy: a poor drafter
    // rejects the first proposal and the target always emits one correction.
    Df2CalibratedPrefix replay;
    CHECK(replay.load_costs("1,1.16,1.25,1.31,1.5,1.7"));
    unsigned candidate_rows = 0;
    std::vector<uint32_t> reference, actual;
    uint32_t ref_seed = 8, actual_seed = 8;
    auto next = [](uint32_t token) { return token * 1664525u + 1013904223u; };
    for (int i = 0; i < 256; ++i) {
        reference.push_back(ref_seed = next(ref_seed));
        const int w = replay.choose(6, misses);
        candidate_rows += w;
        const auto target = next(actual_seed);
        const auto proposed = target ^ 1u; // known rejection
        const int accepted = w > 1 && proposed == target ? 1 : 0;
        CHECK(accepted == 0);
        actual.push_back(actual_seed = target);
        replay.observe(w, accepted, misses);
    }
    CHECK(reference == actual);
    CHECK(candidate_rows == 396); // 12 warm-up rounds plus 16 baseline probes
    return true;
}

bool score_checks() {
    std::string err;
    std::unique_ptr<FILE, int (*)(FILE*)> out(std::tmpfile(), &std::fclose);
    CHECK(out);
    const auto max = std::numeric_limits<float>::max();
    const float logits[] = {1000.f, 0.f, 0.f, max, max, max};
    const int32_t targets[] = {2, 1};
    CHECK(detail::write_logprob_rows(logits, 3, targets, 2, 17, 0, 1, out.get(), err));
    std::rewind(out.get());
    for (int i = 0; i < 2; ++i) {
        long long pos, winner;
        int target, hit, first;
        double lp, best, extra, without, first_lp;
        CHECK(std::fscanf(out.get(), "%lld %d %lf %lld %lf %d %lf %lf %d:%lf",
                          &pos, &target, &lp, &winner, &best, &hit, &extra, &without, &first, &first_lp) == 10);
        CHECK(pos == 17 + i && target == targets[i] && !hit && winner == 0 && first == winner);
        CHECK(std::abs(without + std::log(2.0)) < 1e-8);
        const double expected = i == 0 ? 0.0 : -std::log(3.0);
        CHECK(std::abs(lp - (i == 0 ? -1000.0 : expected)) < 1e-8);
        CHECK(std::abs(best - expected) < 1e-8 && std::abs(extra - best) < 1e-8);
        CHECK(std::abs(first_lp - expected) < 1e-6);
    }
    std::rewind(out.get());
    const float invalid[] = {0.f, std::numeric_limits<float>::quiet_NaN(), 1.f};
    CHECK(!detail::write_logprob_rows(invalid, 3, targets, 1, 17, 0, 2, out.get(), err));
    CHECK(!err.empty());
#if defined(__linux__)
    std::unique_ptr<FILE, int (*)(FILE*)> full(std::fopen("/dev/full", "w"), &std::fclose);
    if (full) CHECK(!detail::write_logprob_rows(logits, 3, targets, 1, 17, 0, 0, full.get(), err));
#endif
    return true;
}
} // namespace

int main() {
    const auto dir = fs::temp_directory_path() /
        ("strata-native-core-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) return 1;
    const auto path = (dir / "test.bin").string();
    const bool ok = profile_checks(path) && tied_profile_ranking() && sparse_profile_ranking() && distill_checks(path) && score_checks() && fixed_t3_checks() && mtp_unused_prob_checks() && window_checks() && q4_sampling_checks() && mtp_lookup_handoff_checks() &&
                    mtp_lookup_replay_checks() && wide_lookup_chain_checks() && terminal_commit_checks() && df2_calibrated_prefix_checks();
    fs::remove_all(dir);
    return ok ? 0 : 1;
}
