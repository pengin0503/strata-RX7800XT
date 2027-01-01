// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// End-to-end host test for engine/src/spec/swift_spec_unified_dispatch.hpp
// verifying all 3 Strata 0.2.36 speculative optimization headers:
//   1. DualOrderSuffixDrafter (n=3 + LONG_ORDER=8 + cursor + propose_after)
//   2. Partial-MTP Hot-64 budgeter + prior-sorted expert selection + PingPongGraphDepthPlan
//   3. ConfidenceCalibrator8Bin + RenewalRewardDraftGate + should_skip_spec_rollback + spec_allow_cpu_experts
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror tests/test_spec_0236_wired.cpp -o /tmp/test_spec_0236_wired && /tmp/test_spec_0236_wired

#include "../engine/src/spec/swift_spec_unified_dispatch.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::spec;
using namespace strata::spec::unified_dispatch;

void test_dispatch_metadata() {
    const uint32_t mask = active_module_mask();
    assert((mask & kStrata0236Mask) == kStrata0236Mask);
    assert(kSpecModuleCount == 7u);
    assert(kAllSpecModulesMask == 0x7fu);
    const std::string summary = dispatch_summary();
    assert(summary.find("dual_suffix+partial_mtp+spec_policy") != std::string::npos);
}

void test_compact_prompt() {
    using D = DualOrderSuffixDrafter;
    D reference(false), candidate(true);
    const auto same = [](D::MatchMeta a, D::MatchMeta b) {
        return a.match_len == b.match_len && a.end_pos == b.end_pos &&
               a.used_long_order == b.used_long_order && a.from_cursor == b.from_cursor &&
               a.in_prompt == b.in_prompt;
    };
    std::mt19937 rng(173);
    for (int n : {0, 1, 2, 3, 7, 8, 9, 16, 512, 16384, 65536, 65537, 3}) {
        for (int alphabet : {1, 7, 100003}) {
            std::vector<int32_t> input(n);
            for (auto& token : input) token = static_cast<int32_t>(rng() % alphabet) - 3;
            reference.reset(input);
            candidate.reset(input);
            assert(candidate.compact_prompt_bytes() <= 32 * input.size());
            if (alphabet == 1 && n >= 16384) assert(candidate.compact_prompt_bytes() < 12 * input.size());
            assert((candidate.compact_prompt_bytes() != 0) == (n >= 3));
            auto snapshot = candidate;
            candidate.reset();
            candidate = snapshot;
            for (int j = 0; j < 180; ++j) {
                D::MatchMeta a, b;
                assert(reference.propose(15, &a) == candidate.propose(15, &b));
                assert(same(a, b));
                int32_t x[17], y[17];
                const int len = std::min(j % 10, n);
                const auto l = reference.propose_after(input.data(), len, x, 17, &a);
                assert(l == candidate.propose_after(input.data(), len, y, 17, &b));
                assert(std::equal(x, x + l, y) && same(a, b));
                const auto t = n && j % 23 ? input[(j + n / 2) % n] : -1;
                reference.append_token(t);
                candidate.append_token(t);
            }
        }
    }
}

void test_dual_suffix_drafter() {
    DualOrderSuffixDrafter d;
    // Prompt has both an 8-gram pattern followed by [100, 101, 102]
    // and a later 3-gram pattern matching the tail followed by [200, 201].
    const std::vector<int32_t> prompt = {
        1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102,
        9, 9, 9, 6, 7, 8, 200, 201,
        1, 2, 3, 4, 5, 6, 7, 8
    };
    d.reset(prompt);
    assert(d.size() == prompt.size());
    assert(d.prompt_len() == prompt.size());

    DualOrderSuffixDrafter::MatchMeta meta{};
    auto draft = d.propose(3, &meta);
    assert(draft.size() == 3);
    assert(meta.used_long_order);
    assert(meta.match_len >= DualOrderSuffixDrafter::kLongOrder);
    assert(meta.in_prompt);
    assert(draft[0] == 100 && draft[1] == 101 && draft[2] == 102);

    // Advance cursor with matching committed token
    d.append_token(100);
    DualOrderSuffixDrafter::MatchMeta meta_cur{};
    int32_t buf[2] = {};
    const size_t n_cur = d.propose(buf, 2, &meta_cur);
    assert(n_cur == 2);
    assert(meta_cur.from_cursor);
    assert(buf[0] == 101 && buf[1] == 102);

    // Non-mutating propose_after using MTP tail [6, 7, 8] -> matches [1..8] or [6..8]
    const size_t sz_before = d.size();
    const int64_t cur_before = d.cursor_pos();
    const int32_t tail[] = {9, 9, 9, 6, 7, 8};
    int32_t ext[2] = {};
    DualOrderSuffixDrafter::MatchMeta meta_after{};
    const size_t n_ext = d.propose_after(tail, 6, ext, 2, &meta_after);
    assert(n_ext == 2);
    assert(ext[0] == 200 && ext[1] == 201);
    assert(!meta_after.from_cursor);
    assert(d.size() == sz_before);
    assert(d.cursor_pos() == cur_before);

    // Short-order fallback when only 3-gram matches
    DualOrderSuffixDrafter d2;
    const std::vector<int32_t> p2 = {10, 20, 30, 40, 50, 99, 10, 20, 30};
    d2.reset(p2);
    DualOrderSuffixDrafter::MatchMeta m2{};
    auto r2 = d2.propose(2, &m2);
    assert(r2.size() == 2);
    assert(!m2.used_long_order);
    assert(m2.match_len == 3);
    assert(r2[0] == 40 && r2[1] == 50);
}

void test_shared_ngram_epoch() {
    SharedNgram8Cache cache;
    int32_t prompt[] = {3,1,4,1,5,9,2,6,53,58,97}, out[3]{};
    assert(!cache.lookup(prompt,8,out,3));
    for (int k=0; k<7; ++k) {
        cache.set_epoch(k%2);
        assert(!cache.lookup(prompt,8,out,3));
        cache.insert(prompt,11);
        assert(cache.lookup(prompt,8,out,3)==3 && out[1]==58);
        int32_t alt[] = {3,1,4,1,5,9,2,6,-1};
        cache.insert(alt,9);
        assert(cache.lookup(prompt,8,out,3)==1 && out[0]==-1);
        cache.set_epoch(k%2);
        assert(cache.lookup(prompt,8,out,3)==1);
    }
    cache.clear();
    assert(!cache.lookup(prompt,8,out,3));
}

void test_hot_prior_order() {
    std::mt19937 rng(42);
    for (unsigned n=1; n<90; n+=3) {
        std::vector<float> v(n);
        for (unsigned i=0; i<n; ++i) v[i]=i%9==1 ? std::numeric_limits<float>::quiet_NaN() :
            (i%9==3 ? -std::numeric_limits<float>::infinity() : float(rng()%9));
        std::vector<uint32_t> oracle(n), got(n);
        std::iota(oracle.begin(), oracle.end(), 0u);
        std::stable_sort(oracle.begin(),oracle.end(),[&](auto a,auto b) {
            return !std::isnan(v[a]) && (std::isnan(v[b]) || v[a]>v[b]);
        });
        for (unsigned k : {1u,n/2,n,n+1}) {
            const auto count=select_prior_sorted_hot_experts(v.data(),n,k,got.data());
            assert(count==std::min(n,k) && std::equal(got.begin(),got.begin()+count,oracle.begin()));
        }
    }
}

void test_unbounded_draft_request() {
    DualOrderSuffixDrafter d;
    d.reset(std::vector<int32_t>{1,2,3,7,8,9,1,2,3});
    const auto result = d.propose(std::numeric_limits<size_t>::max());
    assert((result == std::vector<int32_t>{7,8,9,1,2,3}));
}

void test_partial_mtp_budget_and_graph_plan() {
    // RX 7800 XT 16 GiB -> Fast Partial-MTP Hot-64
    constexpr uint64_t k16GiB = 16ULL * kBytesPerGiB;
    constexpr uint64_t k24GiB = 24ULL * kBytesPerGiB;

    const auto cfg16 = plan_partial_mtp_for_vram(k16GiB);
    assert(cfg16.use_partial_mtp);
    assert(cfg16.hot_experts == 64u);
    assert(cfg16.topk == 6u);
    assert(cfg16.proxy_total_rows == 33280u);
    assert(cfg16.proxy_tiles == 1040u);
    assert(cfg16.saved_bytes_vs_full_mtp > 0ULL);
    assert(cfg16.selected_mtp_expert_bytes + cfg16.saved_bytes_vs_full_mtp == cfg16.full_mtp_expert_bytes);

    // 24 GiB -> Full MTP all-512
    const auto cfg24 = plan_partial_mtp_for_vram(k24GiB);
    assert(!cfg24.use_partial_mtp);
    assert(cfg24.hot_experts == 512u);
    assert(cfg24.topk == 10u);
    assert(cfg24.saved_bytes_vs_full_mtp == 0ULL);

    // Prior-sorted expert selection with tie-break and NaN handling
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float freqs[] = {0.1f, qnan, 0.5f, 0.5f, 0.2f};
    uint32_t ids[3] = {};
    const uint32_t written = select_prior_sorted_hot_experts(freqs, 5u, 3u, ids);
    assert(written == 3u);
    assert(ids[0] == 2u && ids[1] == 3u && ids[2] == 4u);

    // Ping-pong hipGraph depth plan for depths 1..7 + clamping
    for (uint32_t d = 1u; d <= 7u; ++d) {
        const auto plan = PingPongGraphDepthPlan::build(d, (d % 2u) == 0u);
        assert(plan.is_valid());
        assert(plan.max_depth == d);
        assert(plan.num_buffers == 2u);
        assert(plan.dynamic_hip_malloc_during_capture == 0u);
    }
    const auto clamped = PingPongGraphDepthPlan::build(99u, false);
    assert(clamped.is_valid() && clamped.max_depth == 7u);
}

void test_spec_policy() {
    // ConfidenceCalibrator8Bin
    ConfidenceCalibrator8Bin cal;
    assert(ConfidenceCalibrator8Bin::bin_index(0.10f) == 0);
    assert(ConfidenceCalibrator8Bin::bin_index(std::numeric_limits<float>::quiet_NaN()) == 0);
    assert(ConfidenceCalibrator8Bin::bin_index(0.99f) == 7);

    const double before = cal.calibrate(0, 0.90f);
    for (int i = 0; i < 10; ++i) {
        cal.update_prob(0, 0.90f, false);
    }
    const double after = cal.calibrate(0, 0.90f);
    assert(after < before);
    assert(cal.best_chain_prob() > 0.5);

    // RenewalRewardDraftGate
    const auto dec_good = RenewalRewardDraftGate::evaluate(
        /*expected_tokens_cur=*/1.0,
        /*survival_cur=*/1.0,
        /*p_hat_next=*/0.9,
        /*spent_draft_ms=*/0.0,
        /*step_draft_ms=*/0.2,
        /*verify_cur_ms=*/10.0,
        /*verify_next_ms=*/10.5,
        /*next_size_fresh=*/true);
    assert(dec_good.continue_drafting);
    assert(dec_good.rate_next > dec_good.rate_current);

    const auto dec_bad = RenewalRewardDraftGate::evaluate(
        1.0, 1.0, 0.05, 0.0, 0.5, 10.0, 14.0, true);
    assert(!dec_bad.continue_drafting);

    const double probs[] = {0.95, 0.90, 0.85, 0.10};
    const double verify_ms[] = {10.0, 10.4, 10.8, 12.0};
    double best_rate = 0.0;
    const int best_k = RenewalRewardDraftGate::select_best_depth(probs, 4, verify_ms, 0.2, 4, &best_rate);
    assert(best_k >= 1 && best_k <= 3);
    assert(best_rate > 0.0);

    // should_skip_spec_rollback
    assert(should_skip_spec_rollback(4u, 4u));
    assert(!should_skip_spec_rollback(3u, 4u));

    // spec_allow_cpu_experts
    assert(!spec_allow_cpu_experts(0.5f, true, 0));
    assert(spec_allow_cpu_experts(0.95f, false, 1));
    assert(spec_allow_cpu_experts(0.50f, true, -1));
    assert(!spec_allow_cpu_experts(0.90f, true, -1));
    assert(!spec_allow_cpu_experts(0.50f, false, -1));
    assert(!spec_allow_cpu_experts(std::numeric_limits<float>::quiet_NaN(), true, -1));
}

void test_unified_context_e2e() {
    Spec0236Context ctx;
    ctx.init_for_vram(16ULL * kBytesPerGiB, 5u, true);
    assert(ctx.mtp_budget.use_partial_mtp);
    assert(ctx.graph_plan.is_valid());
    assert(ctx.graph_plan.max_depth == 5u);
    assert(ctx.graph_plan.steps[0].reuse_anchor);

    const std::vector<int32_t> prompt = {11, 12, 13, 14, 15, 16, 17, 18, 42, 43, 11, 12, 13, 14, 15, 16, 17, 18};
    ctx.dual_suffix.reset(prompt);
    DualOrderSuffixDrafter::MatchMeta meta{};
    auto draft = ctx.dual_suffix.propose(2, &meta);
    assert(draft.size() == 2 && meta.used_long_order);

    const double p_hat = ctx.calibrator.calibrate(0, 0.95f);
    assert(ctx.gate.should_continue(1.0, 1.0, p_hat, 0.0, 10.0, 10.5, true));
    assert(Spec0236Context::should_skip_rollback(2u, 2u));
    assert(Spec0236Context::allow_cpu_experts(0.60f, true, -1));
}

}  // namespace

int main() {
    test_dispatch_metadata();
    test_compact_prompt();
    test_dual_suffix_drafter();
    test_unbounded_draft_request();
    test_shared_ngram_epoch();
    test_hot_prior_order();
    test_partial_mtp_budget_and_graph_plan();
    test_spec_policy();
    test_unified_context_e2e();
    std::printf("PASS test_spec_0236_wired: all 3 Strata 0.2.36 modules + unified dispatch verified\n");
    return 0;
}
