#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace strata::core::detail {

// Host-only scoring for the verifier's token-forcing and top-k diagnostics.
inline bool write_logprob_rows(const float* logits, int64_t vocab, const int32_t* targets,
                               int T, int64_t pos0, int32_t extra_id, int topk,
                               std::FILE* out, std::string& err) {
    const bool has_extra = extra_id >= 0 && extra_id < vocab;
    const auto k = std::min<int64_t>(topk, vocab);
    thread_local std::vector<int32_t> order;
    for (int t = 0; t < T; ++t) {
        const float* row = logits + (size_t) t * (size_t) vocab;
        const int32_t tgt = targets[t];
        if (tgt < 0 || tgt >= vocab) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < vocab; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        double sum = 0.0, sum_without = 0.0;
        for (int64_t v = 0; v < vocab; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != extra_id) sum_without += e;
        }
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
        if (has_extra && tgt != extra_id) {
            double pivot = maxv;
            if (sum_without < std::numeric_limits<double>::min()) {
                // An overwhelmingly likely extra token can underflow every
                // other exponential. Recenter the masked distribution only then.
                pivot = -std::numeric_limits<double>::infinity();
                for (int64_t v = 0; v < vocab; ++v)
                    if (v != extra_id) pivot = std::max(pivot, (double) row[v]);
                if (std::isfinite(pivot)) {
                    sum_without = 0.0;
                    for (int64_t v = 0; v < vocab; ++v)
                        if (v != extra_id) sum_without += std::exp((double) row[v] - pivot);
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
            order.resize((size_t) vocab);
            for (int64_t v = 0; v < vocab; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
                return row[a] != row[b] ? row[a] > row[b] : a < b;
            });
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
