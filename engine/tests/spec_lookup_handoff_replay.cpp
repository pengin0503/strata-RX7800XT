// Offline opportunity replay; see docs/research/SWIFT_MTP_LOOKUP_HANDOFF_2026_12_15.md.
#include "strata/core/serve_stop_bound.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/mtp_lookup_handoff.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/wide_lookup_chain.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

namespace {
using namespace strata::spec;
struct Counts { int rounds = 0, neural = 0, bypasses = 0, early_misses = 0; };

Counts simulate(const std::vector<int32_t>& history, const std::vector<int32_t>& reference,
                bool arm, int mode, unsigned seed) {
    constexpr int mtp_rows = 3, width = 5;
    SuffixDrafter sfx(3, 64, history.size() + reference.size() + 16, mode == 1 ? 4 : 0, mode == 2);
    sfx.append(history.data(), history.size());
    DraftPolicy policy(width);
    const double costs[width] = {12.0, 13.0, 14.0, 15.0, 16.0};   // illustrative, not measured
    policy.set_fixed_costs(costs, width);
    MtpLookupHandoff handoff;
    int32_t suffix[width]{}, mtp[mtp_rows]{};
    Counts n;
    int pos = 0, mock_kv = 0;
    const int end = static_cast<int>(reference.size());
    const auto probe = [&] {
        const int k = sfx.propose(width - 1, suffix);
        return MtpLookupHandoff::Probe{k, sfx.last_match(), sfx.last_source()};
    };
    while (pos < end) {
        ++n.rounds;
        int rows = n.rounds == 1 ? 1 : mtp_rows;
        int match = 0;
        bool lookup = false;
        if (handoff.kv_only_rows()) {
            rows = handoff.kv_only_rows();
            match = handoff.probe().match;
            lookup = true;
        } else if (pos > 0) {
            const auto obs = handoff.probe().count >= 0 ? handoff.probe() : probe();
            match = obs.match;
            if (obs.count > 0 && mtp[0] == suffix[0]) {
                const auto pick = policy.choose(mtp_rows, obs.count, match);
                if (pick.lookup) { rows = pick.t; lookup = true; }
            }
        }
        int a = 0;
        while (a < rows - 1 && pos + a < end && (lookup ? suffix[a] : mtp[a]) == reference[pos + a]) ++a;
        handoff.observe(lookup, a + 1);
        if (handoff.kv_only_rows() && a == 0) ++n.early_misses;
        const int keep = std::min(a + 1, end - pos);
        sfx.append(reference.data() + pos, keep);
        if (mock_kv != pos) std::abort();   // verify observes every required prefix row
        pos += keep;
        const bool at_end = pos == end;
        const bool ok = handoff.prepare(arm, at_end, mtp_rows, width, probe,
                         [&](int k, int m) {
                             const auto pick = policy.choose(mtp_rows, k, m);
                             return MtpLookupHandoff::Pick{pick.lookup ? pick.t : 0, pick.pad};
                         },
                         [&](int) { mock_kv += keep; return true; },
                         [&] {
                             ++n.neural;
                             mock_kv += keep;
                             // Paired, position-seeded proposal independent of
                             // which source arrived at this position.
                             for (int j = 0; j < mtp_rows - 1; ++j) {
                                 unsigned q = static_cast<unsigned>(pos + j) * 2654435761u + seed;
                                 q ^= q >> 16;
                                 mtp[j] = pos + j < end ? reference[pos + j] + (q % 10 < 3 ? 1000000 : 0) : -1;
                             }
                             return true;
                         });
        if (!ok) std::abort();
        if (n.rounds > 1 && !at_end) policy.observe(lookup, rows, a, match, costs[rows - 1]);
    }
    n.bypasses = static_cast<int>(handoff.bypasses());
    return n;
}

void compare(const std::vector<int32_t>& history, const std::vector<int32_t>& target, bool copy) {
    for (int mode : {0, 1, 2}) {
        Counts sum[2]{};
        for (unsigned seed = 0; seed < 20; ++seed)
            for (bool arm : {false, true}) {
                const auto c = simulate(history, target, arm, mode, seed);
                auto& q = sum[arm];
                q.rounds += c.rounds; q.neural += c.neural;
                q.bypasses += c.bypasses; q.early_misses += c.early_misses;
            }
        std::printf("history=%zu target=%zu copy=%d mode=%d rounds=%d/%d neural=%d/%d bypass=%d reject0=%d\n",
                    history.size(), target.size(), copy, mode, sum[0].rounds, sum[1].rounds,
                    sum[0].neural, sum[1].neural, sum[1].bypasses, sum[1].early_misses);
    }
}
// A real indexed suffix behind a two-token neural bridge. There is
// no plain suffix at the root because only the root ID is shared there.
void wide_chain_replay() {
    constexpr int prefix = 3, room = 16;
    std::vector<int32_t> history{71, 72, 73};
    for (int32_t t = 400; t < 430; ++t) history.push_back(t);
    history.insert(history.end(), {700, 701, 702, 400});
    SuffixDrafter suffix(3, 64, 512);
    suffix.append(history.data(), history.size());
    PromptLookupSource source(suffix);
    history.insert(history.end(), {401, 402});
    int32_t offered[15]{};
    if (suffix.propose(room - 1, offered) != 0) std::abort();   // no root lookup
    DraftPolicy policy(room);
    double costs[room];
    for (int t = 0; t < room; ++t) costs[t] = 11.0 + 0.12 * t;
    policy.set_fixed_costs(costs, room);
    // Identical prior evidence from accepted ordinary seven-token chains.
    for (int n = 0; n < 48; ++n) policy.observe_chain(prefix, 7, 9, 3, costs[9]);
    for (bool wide : {false, true}) {
        int match = 0, src = -1;
        const int k = propose_from_sources(source, history.data(), (int) history.size(), prefix - 1,
                            lookup_chain_budget(13, prefix, room, wide), 3, offered, &match, &src);
        const int chosen = policy.chain(prefix, 1.0, k, match);
        if (match != 3 || src != 0 || k != (wide ? 13 : 7) || chosen != k) std::abort();
        for (int j = 0; j < k; ++j) if (offered[j] != 403 + j) std::abort();
        WideLookupChainUse proof;
        for (int reject = 0; reject < prefix + k; ++reject)
            for (int cap = 1; cap <= room; ++cap)
                for (int eos : {-1, 402, 408, 415}) {
                    std::vector<int32_t> verify_rows{400, 401, 402}, outputs;
                    verify_rows.insert(verify_rows.end(), offered, offered + k);
                    // Corrupt the first rejected input. Each provisional
                    // output is computed from its causal input row.
                    if (reject + 1 < (int) verify_rows.size()) verify_rows[(size_t) reject + 1] = -1;
                    for (const int32_t t : verify_rows) outputs.push_back(t + 1);
                    int accepted = 0;
                    while (accepted + 1 < (int) verify_rows.size() && outputs[accepted] == verify_rows[accepted + 1]) ++accepted;
                    if (accepted != reject) std::abort();
                    const int keep = strata::core::serve_stop_bound(accepted + 1, cap, outputs.data(),
                                                                    [&](int t) { return t == eos; });
                    for (int t = 0; t < keep; ++t)
                        if (verify_rows[t] != 400 + t || outputs[t] != 401 + t) std::abort();
                    if (keep > cap || (eos >= 0 && outputs[keep - 1] > eos)) std::abort();
                    proof.record(prefix, k, keep);
                }
        std::printf("neural+indexed: cap=%d actual_proposals=%d verifier_rows=%d, extra_kept_over_matrix=%lld\n",
                    wide ? 13 : 7, k, prefix + k, (long long) proof.committed_beyond_legacy);
    }
}
}  // namespace

int main(int argc, char** argv) {
    wide_chain_replay();
    for (int i = 1; i < argc; ++i) {
        std::ifstream f(argv[i]);
        std::string text;
        std::getline(f, text);
        std::replace(text.begin(), text.end(), ',', ' ');
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t t; in >> t;) ids.push_back(t);
        if (ids.empty()) { std::fprintf(stderr, "empty ID fixture: %s\n", argv[i]); return 1; }
        const size_t half = ids.size() / 2, third = ids.size() / 3;
        compare({ids.begin(), ids.begin() + half}, {ids.begin() + half, ids.end()}, false);
        compare(ids, {ids.begin() + third, ids.begin() + 2 * ids.size() / 3}, true);
    }
    // Unique tokens isolate long-context placement from text recurrence.
    // This is synthetic and says nothing about actual Swift acceptance.
    std::vector<int32_t> long_prompt(32768), novel(8192);
    for (int i = 0; i < 32768; ++i) long_prompt[i] = i + 100;
    for (int i = 0; i < 8192; ++i) novel[i] = i + 40000;
    compare(long_prompt, novel, false);
    compare(long_prompt, {long_prompt.begin() + 2048, long_prompt.begin() + 10240}, true);
}
