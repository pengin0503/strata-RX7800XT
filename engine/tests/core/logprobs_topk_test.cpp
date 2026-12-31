// X28 (upstream v0.2.45/46 #11529): offline CPU parity test for bounded top-k logprob selection.
// Build: g++ -std=c++23 -O2 -Iengine/src/program engine/tests/core/logprobs_topk_test.cpp -o /tmp/logprobs_topk_test
#include "generate_logprobs.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using strata::program::logprobs::SelectStatus;
using strata::program::logprobs::kMaxBoundedK;
using strata::program::logprobs::select_top_bounded;

// The exact legacy selection in engine/src/program/generate.cpp::emit_lp_line.
static std::vector<int32_t> legacy_topk(const std::vector<float>& row, int k) {
    if (k <= 0 || row.empty()) return {};
    const int kk = std::min<int>(k, static_cast<int>(row.size()));
    std::vector<int32_t> ord(row.size());
    for (std::size_t v = 0; v < row.size(); ++v) ord[v] = static_cast<int32_t>(v);
    std::partial_sort(ord.begin(), ord.begin() + kk, ord.end(), [&](int32_t a, int32_t b) {
        const float va = row[static_cast<std::size_t>(a)], vb = row[static_cast<std::size_t>(b)];
        const bool fa = std::isfinite(va), fb = std::isfinite(vb);
        return fa != fb ? fa : (fa && va > vb);
    });
    return std::vector<int32_t>(ord.begin(), ord.begin() + kk);
}

static void check_distinct_vocab() {
    constexpr std::size_t kVocab = 248320;  // Qwen4 vocabulary
    std::vector<float> row(kVocab);
    for (std::size_t i = 0; i < kVocab; ++i) row[i] = static_cast<float>(i) * 0.000125f - 20.0f;
    std::mt19937 rng(42);
    std::shuffle(row.begin(), row.end(), rng);
    for (int k = 1; k <= kMaxBoundedK; ++k) {
        std::vector<int32_t> id;
        std::vector<float> val;
        assert(select_top_bounded(row, k, id, val) == SelectStatus::Bounded);
        const auto want = legacy_topk(row, k);
        assert(id == want);
        assert(val.size() == want.size());
        for (std::size_t j = 0; j < want.size(); ++j)
            assert(val[j] == row[static_cast<std::size_t>(want[j])]);
    }
    std::puts("PASS distinct 248320-vocab k=1..20 exact ID/value parity");
}

static void check_boundaries() {
    // k <= 0, empty row, k > vocab, k > 20.
    std::vector<float> small{3.0f, 1.0f, 2.0f};
    std::vector<int32_t> id{99};
    std::vector<float> val{99.0f};
    assert(select_top_bounded(small, 0, id, val) == SelectStatus::Bounded);
    assert(id.empty() && val.empty());
    assert(select_top_bounded(small, -3, id, val) == SelectStatus::Bounded);
    assert(id.empty() && val.empty());
    std::vector<float> empty;
    assert(select_top_bounded(empty, 5, id, val) == SelectStatus::Bounded);
    assert(id.empty() && val.empty());
    assert(select_top_bounded(small, 21, id, val) == SelectStatus::Fallback);
    assert(id.empty() && val.empty());
    assert(select_top_bounded(small, 4, id, val) == SelectStatus::Bounded);
    assert((id == std::vector<int32_t>{0, 2, 1}));
    // Repeated calls must not leak state.
    assert(select_top_bounded(small, 2, id, val) == SelectStatus::Bounded);
    assert((id == std::vector<int32_t>{0, 2}));
    std::puts("PASS k/vocab boundaries and repeated-call isolation");
}

static void check_nonfinite_and_ties() {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::vector<int32_t> id;
    std::vector<float> val;

    for (const float bad : {inf, -inf, nan}) {
        std::vector<float> row{1.0f, bad, 5.0f, 2.0f};
        assert(select_top_bounded(row, 2, id, val) == SelectStatus::Fallback);
        assert(id.empty() && val.empty());
    }
    // Tie inside top-k and tie at the k / k+1 boundary must fall back.
    assert(select_top_bounded(std::vector<float>{5.0f, 5.0f, 1.0f}, 2, id, val) == SelectStatus::Fallback);
    assert(select_top_bounded(std::vector<float>{7.0f, 5.0f, 5.0f, 1.0f}, 2, id, val) == SelectStatus::Fallback);
    // A tie strictly outside top-k cannot affect the selected set.
    assert(select_top_bounded(std::vector<float>{9.0f, 7.0f, 3.0f, 3.0f, 1.0f}, 2, id, val) == SelectStatus::Bounded);
    assert((id == std::vector<int32_t>{0, 1}));
    // Ties are never chosen by the bounded path: compare fallback against legacy on a tied row.
    std::vector<float> tied{4.0f, 9.0f, 4.0f, 9.0f, 2.0f};
    assert(select_top_bounded(tied, 3, id, val) == SelectStatus::Fallback);
    assert(legacy_topk(tied, 3).size() == 3);
    std::puts("PASS non-finite rows, top-k/boundary ties and safe outside ties");
}

static void check_ties_that_leave_the_cutoff() {
    std::mt19937 rng(4123);
    std::vector<int32_t> id;
    std::vector<float> val;
    for (int trial=0;trial<10000;++trial) {
        std::vector<float> row(37);
        for (auto& f:row) f=float(rng()%32);
        const int k=1+(rng()%20);
        auto sorted=row;
        std::sort(sorted.begin(),sorted.end(),std::greater<float>());
        bool ambiguous=false;
        for(int i=1;i<=k;++i) if(sorted[i-1]==sorted[i]) ambiguous=true;
        const auto st=select_top_bounded(row,k,id,val);
        assert((st==SelectStatus::Fallback)==ambiguous);
        if(!ambiguous) assert(id==legacy_topk(row,k));
    }
    std::puts("PASS 10000 final cutoff tie classifications");
}

int main() {
    check_distinct_vocab();
    check_boundaries();
    check_nonfinite_and_ties();
    check_ties_that_leave_the_cutoff();
    std::puts("logprobs_topk_test: ALL PASS");
    return 0;
}
