#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <iterator>
#include <string>
#include <vector>

namespace strata::core::detail {

struct LogprobWindow { int first, end; };
inline LogprobWindow scored_window(const int32_t* ids, int n, int64_t vocab) {
    auto valid = [=](int32_t id) { return id >= 0 && id < vocab; };
    int first = 0;
    while (first < n && !valid(ids[first])) ++first;
    while (n > first && !valid(ids[n-1])) --n;
    return {first,n};
}

struct LogprobSums { double sum = 0.0, without = 0.0; };

inline LogprobSums logprob_ordered_sums(const float* row, int64_t vocab, double maxv, int64_t omit) {
    // Wave s11p33: Neumaier compensated FP64 summation eliminates O(V*eps) drift across 248k-262k vocab.
    auto neumaier = [](double& sum, double& comp, double v) noexcept {
        const double t = sum + v;
        comp += (std::fabs(sum) >= std::fabs(v)) ? ((sum - t) + v) : ((v - t) + sum);
        sum = t;
    };
    LogprobSums r;
    double sum_c = 0.0, without_c = 0.0;
    if (omit < 0 || row[omit] == -std::numeric_limits<float>::infinity()) {
        for (int64_t i = 0; i < vocab; ++i) neumaier(r.sum, sum_c, std::exp(double(row[i]) - maxv));
        r.sum += sum_c;
        if (omit >= 0) r.without = r.sum;  // omitting an exactly zero exponential
        return r;
    }
    // Until the omitted term, both ordered reductions have identical state.
    for (int64_t i = 0; i < omit; ++i)
        neumaier(r.sum, sum_c, std::exp(double(row[i]) - maxv));
    r.without = r.sum;
    without_c = sum_c;
    neumaier(r.sum, sum_c, std::exp(double(row[omit]) - maxv));
    for (int64_t i = omit + 1; i < vocab; ++i) {
        const double e = std::exp(double(row[i]) - maxv);
        neumaier(r.sum, sum_c, e);
        neumaier(r.without, without_c, e);
    }
    r.sum += sum_c;
    r.without += without_c;
    return r;
}

// Generate index values on demand so partial_sort_copy retains only k
// entries while using the usual library heap maintenance and ordering.
struct LogprobTokenIds {
    using iterator_category = std::input_iterator_tag;
    using value_type = int32_t;
    using difference_type = int64_t;
    using pointer = void;
    using reference = int32_t;
    int64_t id;
    int32_t operator*() const noexcept { return (int32_t) id; }
    LogprobTokenIds& operator++() noexcept { ++id; return *this; }
    LogprobTokenIds operator++(int) noexcept { LogprobTokenIds before = *this; ++id; return before; }
    bool operator==(const LogprobTokenIds& other) const noexcept { return id == other.id; }
    bool operator!=(const LogprobTokenIds& other) const noexcept { return !(*this == other); }
};

// Input has already passed the softmax validity check.
inline void choose_logprob_topk(const float* row, int64_t vocab, int64_t k, std::vector<int32_t>& order) {
    order.resize((size_t) k);
    std::partial_sort_copy(LogprobTokenIds{0}, LogprobTokenIds{vocab}, order.begin(), order.end(),
        [&](int32_t a, int32_t b) { return row[a] != row[b] ? row[a] > row[b] : a < b; });
}

// Host-only scoring for the verifier's token-forcing and top-k diagnostics.
inline bool write_logprob_rows(const float* logits, int64_t vocab, const int32_t* targets,
                               int T, int64_t pos0, int32_t extra_id, int topk,
                               std::FILE* out, std::string& err) {
    if (logits == nullptr || targets == nullptr || out == nullptr || vocab <= 0 || T <= 0 ||
        pos0 > std::numeric_limits<int64_t>::max() - (T-1)) {
        err = "window_logprobs: invalid arguments";
        return false;
    }
    const bool has_extra = extra_id >= 0 && extra_id < vocab;
    const auto k = (std::min)(static_cast<int64_t>(topk), vocab);
    thread_local std::vector<int32_t> order;
    for (int t = 0; t < T; ++t) {
        const float* row = logits + (size_t) t * (size_t) vocab;
        const int32_t tgt = targets[t];
        if (tgt < 0 || tgt >= vocab) continue;
        int64_t top = 0;
        float top_val = row[0];
        // Wave s11p38: fast-fail NaN/+Inf anywhere in the row during the max scan.
        bool row_bad = std::isnan(top_val) || (std::isinf(top_val) && top_val > 0.0f);
        for (int64_t v = 1; v < vocab && !row_bad; ++v) {
            const float rv = row[v];
            if (std::isnan(rv) || (std::isinf(rv) && rv > 0.0f)) {
                row_bad = true;
                break;
            }
            if (rv > top_val) {
                top = v;
                top_val = rv;
            }
        }
        const double maxv = row_bad ? static_cast<double>(NAN) : static_cast<double>(top_val);
        // Wave s11p34: fail fast on non-finite maxv before launching 262k std::exp calls.
        if (!std::isfinite(maxv)) {
            err = "window_logprobs: invalid logits at position " + std::to_string(pos0 + t);
            return false;
        }
        const bool masked_score = has_extra && tgt != extra_id;
        const auto sums = logprob_ordered_sums(row, vocab, maxv, masked_score ? extra_id : -1);
        const double sum = sums.sum;
        // Negative-infinity masks are fine, but NaN, +inf and entirely
        // masked rows do not define probabilities or a sortable ordering.
        if (!std::isfinite(sum) || sum <= 0.0) {
            err = "window_logprobs: invalid logits at position " + std::to_string(pos0 + t);
            return false;
        }
        const double logsum = std::log(sum);
        // Subtract the maximum *first*: maxv + logsum can round back to maxv.
        auto lp = [&](int64_t id) { return ((double) row[id] - maxv) - logsum; };
        double without = NAN;
        if (masked_score) {
            double sum_without = sums.without;
            double pivot = maxv;
            // Wave s11p33: widen recenter trigger to 1e-16 so masked distributions keep full mantissa precision.
            if (sum_without < 1.0e-16) {
                // An overwhelmingly likely extra token can underflow every
                // other exponential. Recenter the masked distribution only then.
                pivot = -std::numeric_limits<double>::infinity();
                for (int64_t v = 0; v < vocab; ++v)
                    if (v != extra_id) pivot = (std::max)(pivot, (double) row[v]);
                if (std::isfinite(pivot)) {
                    // Wave s11p34: Neumaier compensated FP64 summation on recentered masked row.
                    double s_acc = 0.0;
                    double s_comp = 0.0;
                    for (int64_t v = 0; v < vocab; ++v) {
                        if (v != extra_id) {
                            const double term = std::exp((double) row[v] - pivot);
                            const double t_sum = s_acc + term;
                            if (std::fabs(s_acc) >= std::fabs(term)) {
                                s_comp += (s_acc - t_sum) + term;
                            } else {
                                s_comp += (term - t_sum) + s_acc;
                            }
                            s_acc = t_sum;
                        }
                    }
                    sum_without = s_acc + s_comp;
                }
            }
            if (sum_without > 0.0) without = ((double) row[tgt] - pivot) - std::log(sum_without);
        }
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     lp(tgt), (long long) top, -logsum, (int) (top == tgt), has_extra ? lp(extra_id) : NAN,
                     without);
        if (k == 1) {
            std::fprintf(out, "\t%lld:%.6f", (long long) top, -logsum);
        } else if (k > 1) {
            choose_logprob_topk(row, vocab, k, order);
            for (int64_t j = 0; j < k; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], lp(order[(size_t) j]));
        }
        std::fputc('\n', out);
    }
    if (std::fflush(out) != 0 || std::ferror(out)) {
        err = "window_logprobs: could not write diagnostics";
        return false;
    }
    return true;
}

}  // namespace strata::core::detail
