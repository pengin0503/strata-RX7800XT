// src/spec/draft_policy.cpp - see include/strata/spec/draft_policy.hpp.
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/sam_drafter.hpp"
#include "swift_spec_unified_dispatch.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <limits>
#include <iomanip>
#include <locale>
#include <string_view>
#include <span>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <utility>

namespace strata::spec {
namespace {

// The shape of a round's cost by window size, relative to one token, used only for sizes not measured yet (the
// measured round times replace it). Between the RTX 5070's measured curves: +10 ms per token with every missed expert
// on the CPU (bench/results/2026-09-27-spec/window-cost), flatter with the default CPU/DMA split.
// (sizes 9-16, above the measured curves: +0.4 a token)
constexpr double kShape[DraftPolicy::kMaxT + 1] = {0.0, 1.0, 1.35, 1.7, 2.05, 2.45, 2.85, 3.25, 3.6,
                                                   4.0, 4.4, 4.8, 5.2, 5.6, 6.0, 6.4, 6.8};
constexpr double kInvShape[DraftPolicy::kMaxT + 1] = {
    0.0, 1.0 / 1.0, 1.0 / 1.35, 1.0 / 1.7, 1.0 / 2.05, 1.0 / 2.45, 1.0 / 2.85, 1.0 / 3.25, 1.0 / 3.6,
    1.0 / 4.0, 1.0 / 4.4, 1.0 / 4.8, 1.0 / 5.2, 1.0 / 5.6, 1.0 / 6.0, 1.0 / 6.4, 1.0 / 6.8};
constexpr double kCostAlpha = 0.1;    // EMA weight of a new round time
constexpr double kTokAlpha = 0.05;    // EMA weight of a new MTP window outcome
constexpr double kCalDecay = 0.995;   // the MTP probability -> acceptance table fades slowly
constexpr double kDecay = 0.97;       // lookup counts: older windows fade
// Before a bucket has data: the longer the match, the likelier its continuation (llama.cpp's lookup decoding gates
// on the same thing); worth 4 observations, so a few real windows override it
constexpr double kPriorQ[DraftPolicy::kBuckets] = {0.75, 0.88, 0.93, 0.96};
constexpr double kPriorN = 4.0;
constexpr int kProbes = 3;       // a lookup window size is tried this often before its guessed cost can veto it
// A size not measured for this many rounds is tried again when a confident lookup could use it: its cost was set in
// one stretch (a prompt's cache refill, say) and, priced high, it would never be measured again (#1252)
constexpr double kStaleRounds = 300.0;

// STRATA_SPEC_FIXED=1 and STRATA_SPEC_FIXED_TABLE="T1,T2,.." (round ms of windows of 1, 2, .. rows): an expert's fixed table for every
// context bucket, read once per process (the measured table of --draft-costs is the normal source).
struct FixedEnv {
    bool on = false;
    double ms[DraftPolicy::kMaxT] = {};
    int n = 0;
};
FixedEnv fixed_env_uncached() {
    FixedEnv c;
    const char* e = std::getenv("STRATA_SPEC_FIXED");
    c.on = e != nullptr && e[0] == '1' && e[1] == '\0';
    if (const char* tab = std::getenv("STRATA_SPEC_FIXED_TABLE"); c.on && tab != nullptr && tab[0] != '\0') {
        for (const char* q = tab; *q != '\0' && c.n < DraftPolicy::kMaxT;) {
            const char* seg_end = q;
            while (*seg_end != '\0' && *seg_end != ',') ++seg_end;
            const char* s = q;
            while (s < seg_end && std::isspace(static_cast<unsigned char>(*s))) ++s;
            const char* e_trim = seg_end;
            while (e_trim > s && std::isspace(static_cast<unsigned char>(*(e_trim - 1)))) --e_trim;
            double v = 0.0;
            const auto fc = std::from_chars(s, e_trim, v);
            const bool ok = (s < e_trim && fc.ec == std::errc() && fc.ptr == e_trim && std::isfinite(v) && v > 0.0);
            c.ms[c.n++] = ok ? v : 0.0;
            q = (*seg_end == ',') ? (seg_end + 1) : seg_end;
        }
    }
    return c;
}

const FixedEnv& fixed_env() {
    static const FixedEnv c = fixed_env_uncached();
    return c;
}

inline bool is_valid_ms(double ms) { return std::isfinite(ms) && ms > 0.0; }
inline double sanitize_prob(double p) { return std::isfinite(p) ? std::clamp(p, 0.0, 1.0) : 0.0; }

thread_local std::vector<float> tls_scratch;


// Samples grow one round at a time. Exact reserve(n) at every new high-water
// mark reallocated the scratch vector repeatedly during cost learning.
void prepare_scratch(std::vector<float>& buf, size_t n) {
    buf.clear();
    if (buf.capacity() < n) {
        constexpr size_t cap = 2u * CostLearner::kKeep;  // fresh + late
        buf.reserve(std::max(n, std::min(cap, buf.capacity() * 2)));
    }
}

struct StateEffectHint {
    const CostLearner* learner = nullptr;
    int bucket = -1;
    int min_n = 0;
    bool value = false;
};
thread_local StateEffectHint tls_se_hint;

struct ScopedStateEffectHint {
    StateEffectHint prev;
    ScopedStateEffectHint(const CostLearner* l, int b, int m, bool v) : prev(tls_se_hint) {
        tls_se_hint = {l, b, m, v};
    }
    ~ScopedStateEffectHint() { tls_se_hint = prev; }
};

// CostLearner::add is the sole writer and stores only positive finite floats.
// Keep fresh and late together logically (in that order); no pooled scratch or
// repeated validation is needed. Subranges keep the original drift split.
struct Samples {
    std::span<const float> fresh, late;
    size_t size() const { return fresh.size() + late.size(); }
    Samples slice(size_t offset, size_t count) const {
        const size_t begin = std::min(offset, fresh.size());
        const size_t nf = std::min(count, fresh.size() - begin);
        return {fresh.subspan(begin, nf), late.subspan(offset - begin, count - nf)};
    }
    void fill_scratch() const {
        prepare_scratch(tls_scratch, size());
        if (!fresh.empty()) tls_scratch.insert(tls_scratch.end(), fresh.begin(), fresh.end());
        if (!late.empty()) tls_scratch.insert(tls_scratch.end(), late.begin(), late.end());
    }
};

Samples pool_slice(const std::vector<float>& f, const std::vector<float>& l, bool pooled) {
    return {f, pooled ? std::span<const float>(l) : std::span<const float>{}};
}

inline void ema_step(double& avg, double& n, double alpha, double sample) {
    avg = n > 0.0 ? (1.0 - alpha) * avg + alpha * sample : sample;
    n += 1.0;
}

double trimmed_mean(Samples data) {
    const size_t m = data.size();
    if (m == 0) return 0.0;
    const size_t k = (size_t) ((double) m * CostLearner::kTrim);
    if (k == 0 || 2 * k >= m) {
        double s = 0.0;
        for (float x : data.fresh) s += x;
        for (float x : data.late) s += x;
        return s / (double) m;
    }
    data.fill_scratch();
    auto beg = tls_scratch.begin();
    const auto lo = beg + (std::ptrdiff_t) k;
    const auto hi = beg + (std::ptrdiff_t) (m - k);
    std::nth_element(beg, lo, tls_scratch.end());
    std::nth_element(lo, hi, tls_scratch.end());
    double s = 0.0;
    for (auto it = lo; it != hi; ++it) s += *it;
    return s / (double) (m - 2 * k);
}

double trimmed_mean(const std::vector<float>& v) { return trimmed_mean(Samples{v, {}}); }

// Computes trimmed mean, median, and >2*median spike count from a single scratch pass
// (avoids re-copying and re-filtering data in CostLearner::check).
double trimmed_mean_with_median_and_spikes(Samples data,
                                           double& out_med, size_t& out_spikes) {
    out_med = 0.0;
    out_spikes = 0;
    const size_t m = data.size();
    data.fill_scratch();
    if (m == 0) return 0.0;
    const size_t k = (size_t) ((double) m * CostLearner::kTrim);
    auto beg = tls_scratch.begin();
    const auto mid = beg + (std::ptrdiff_t) (m / 2);
    double tm = 0.0;
    if (k == 0 || 2 * k >= m) {
        double s = 0.0;
        for (size_t i = 0; i < m; ++i) s += tls_scratch[i];
        tm = s / (double) m;
        std::nth_element(beg, mid, tls_scratch.end());
    } else {
        const auto lo = beg + (std::ptrdiff_t) k;
        const auto hi = beg + (std::ptrdiff_t) (m - k);
        std::nth_element(beg, lo, tls_scratch.end());
        std::nth_element(lo, hi, tls_scratch.end());
        double s = 0.0;
        for (auto it = lo; it != hi; ++it) s += *it;
        tm = s / (double) (m - 2 * k);
        // [beg, lo) <= [lo, hi) <= [hi, end) and k <= m/2 < m - k, so the median lies in [lo, hi).
        std::nth_element(lo, mid, hi);
    }
    const double med = *mid;
    out_med = med;
    if (is_valid_ms(med)) {
        const double threshold = 2.0 * med;
        size_t spikes = 0;
        // Every element in [0, m/2] is <= med < 2 * med when med > 0.
        for (size_t i = m / 2 + 1; i < m; ++i) spikes += (tls_scratch[i] > threshold) ? 1 : 0;
        out_spikes = spikes;
    }
    return tm;
}


double exact_median(Samples data) {
    const size_t m = data.size();
    data.fill_scratch();
    if (m == 0) return 0.0;
    const auto mid = tls_scratch.begin() + (std::ptrdiff_t) (m / 2);
    std::nth_element(tls_scratch.begin(), mid, tls_scratch.end());
    if (m & 1u) return (double) *mid;
    const float lo = *std::max_element(tls_scratch.begin(), mid);
    return 0.5 * ((double) lo + (double) *mid);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------- CostLearner

static_assert(CostLearner::kMaxT == DraftPolicy::kMaxT && CostLearner::kCtxBuckets == DraftPolicy::kCtxBuckets, "one table shape");

void CostLearner::add(int bucket, int t, double ms, double busy_age_s) {
    if (!is_valid_ms(ms)) return;
    const float fms = static_cast<float>(ms);
    if (!std::isfinite(fms) || !(fms > 0.0f)) return;
    bucket = std::clamp(bucket, 0, kCtxBuckets - 1);
    t = std::clamp(t, 1, kMaxT);
    const bool late = std::isfinite(busy_age_s) && busy_age_s > kFreshS;   // a GPU that has been busy for long can run in another state than a request after a pause finds it
    auto& counter = late ? late_ : rounds_;
    if (counter < std::numeric_limits<int64_t>::max()) ++counter;
    auto& v = (late ? late_s_ : s_)[(size_t) bucket][(size_t) t];
    if ((int) v.size() < kKeep) {
        if (v.empty()) v.reserve(64);
        v.push_back(fms);
    }
}

void CostLearner::reset() {
    for (auto& b : s_)
        for (auto& v : b) v.clear();
    for (auto& b : late_s_)
        for (auto& v : b) v.clear();
    rounds_ = 0;
    late_ = 0;
}

bool CostLearner::state_effect(int bucket, int min_n) const {
    if (bucket < 0 || bucket >= kCtxBuckets) return false;
    if (tls_se_hint.learner == this && tls_se_hint.bucket == bucket && tls_se_hint.min_n == min_n) return tls_se_hint.value;
    const int need = std::max(1, min_n);
    if (rounds_ < need || late_ < need) return false;
    for (int t = 1; t <= kMaxT; ++t) {
        const auto& f = s_[(size_t) bucket][(size_t) t];
        const auto& l = late_s_[(size_t) bucket][(size_t) t];
        if ((int) f.size() < need || (int) l.size() < need) continue;
        const double tf = trimmed_mean(f), tl = trimmed_mean(l);
        if (tf > 0.0 && std::fabs(tl - tf) / tf > kStateTol) return true;
    }
    return false;
}

std::array<std::vector<float>, CostLearner::kMaxT + 1> CostLearner::sets(int bucket, bool pooled) const {
    std::array<std::vector<float>, kMaxT + 1> out;
    if (bucket < 0 || bucket >= kCtxBuckets) return out;
    for (int t = 1; t <= kMaxT; ++t) {
        const auto& f = s_[(size_t) bucket][(size_t) t];
        const auto& l = late_s_[(size_t) bucket][(size_t) t];
        auto& dst = out[(size_t) t];
        dst.reserve(f.size() + (pooled ? l.size() : 0));
        dst.assign(f.begin(), f.end());
        if (pooled && !l.empty()) dst.insert(dst.end(), l.begin(), l.end());
    }
    return out;
}

bool CostLearner::state_known(int bucket, int min_n) const {
    if (bucket < 0 || bucket >= kCtxBuckets) return false;
    const int need = std::max(1, min_n);
    if (rounds_ < need || late_ < need) return false;
    for (int t = 1; t <= kMaxT; ++t)
        if ((int) s_[(size_t) bucket][(size_t) t].size() >= need && (int) late_s_[(size_t) bucket][(size_t) t].size() >= need) return true;
    return false;
}

int CostLearner::usable(int bucket, int t, int min_n) const {
    if (bucket < 0 || bucket >= kCtxBuckets || t < 1 || t > kMaxT) return 0;
    int n = (int) s_[(size_t) bucket][(size_t) t].size();
    const auto late = late_s_[(size_t) bucket][(size_t) t].size();
    if (late && !state_effect(bucket, min_n)) n += static_cast<int>(late);
    return n;
}

int CostLearner::samples(int bucket, int t) const {
    if (bucket < 0 || bucket >= kCtxBuckets || t < 1 || t > kMaxT) return 0;
    return (int) s_[(size_t) bucket][(size_t) t].size();
}

std::vector<double> CostLearner::table(int bucket, int min_n, int upto) const {
    std::vector<double> out;
    if (bucket < 0 || bucket >= kCtxBuckets) return out;
    const bool pooled = !state_effect(bucket, min_n);
    const int need = std::max(1, min_n);
    int top = 0;
    std::array<double, kMaxT + 1> got{};
    int seen[kMaxT];
    int n_seen = 0;
    for (int t = 1; t <= kMaxT; ++t) {
        const auto& f = s_[(size_t) bucket][(size_t) t];
        const auto& l = late_s_[(size_t) bucket][(size_t) t];
        const size_t total_cnt = f.size() + (pooled ? l.size() : 0);
        if (total_cnt > 0) top = t;
        if ((int) total_cnt >= need) {
            const auto data = pool_slice(f, l, pooled);
            const double tm = trimmed_mean(data);
            if (is_valid_ms(tm)) {
                got[(size_t) t] = tm;
                seen[n_seen++] = t;
            }
        }
    }
    if (top == 0 || n_seen == 0) return out;
    top = std::max(top, std::min(upto, kMaxT));
    out.reserve((size_t) top);
    // the cost of an unmeasured size from the measured ones: linear between two, the prior shape below them, above them the straight line with the
    // steeper of the last segment's slope and the slope over all measured sizes (never flatter than the measured trend)
    const auto fill = [&](int t) {
        int lo = 0, hi = 0;
        for (int i = 0; i < n_seen; ++i) {
            const int u = seen[i];
            if (u < t) lo = u;
            if (u > t && hi == 0) hi = u;
        }
        if (lo > 0 && hi > 0) return got[(size_t) lo] + (got[(size_t) hi] - got[(size_t) lo]) * (t - lo) / (double) (hi - lo);
        if (hi > 0) return got[(size_t) hi] * kShape[t] * kInvShape[hi];
        if (n_seen < 2) return got[(size_t) lo] * kShape[t] * kInvShape[lo];
        const int u2 = seen[n_seen - 1], u1 = seen[n_seen - 2], u0 = seen[0];
        const double slope = std::max({0.0, (got[(size_t) u2] - got[(size_t) u1]) / (double) (u2 - u1), (got[(size_t) u2] - got[(size_t) u0]) / (double) (u2 - u0)});
        return got[(size_t) u2] + slope * (t - u2);
    };
    for (int t = 1; t <= top; ++t) {
        if (got[(size_t) t] > 0.0) {
            out.push_back(got[(size_t) t]);
            continue;
        }
        double v = fill(t);
        if (!is_valid_ms(v)) v = kShape[t];
        const auto& f = s_[(size_t) bucket][(size_t) t];
        const auto& l = late_s_[(size_t) bucket][(size_t) t];
        const size_t total_cnt = f.size() + (pooled ? l.size() : 0);
        if ((int) total_cnt >= kWeakN) {   // a few rounds: their median counts when it is not below the trend and not far above it (a stalled handful does not)
            const auto data = pool_slice(f, l, pooled);
            const double med = exact_median(data);
            if (std::isfinite(med) && med >= v && med <= kWeakMax * v) {
                v = med;
                got[(size_t) t] = med;
                int pos = n_seen;
                while (pos > 0 && seen[pos - 1] > t) {
                    seen[pos] = seen[pos - 1];
                    --pos;
                }
                seen[pos] = t;
                ++n_seen;
            }
        }
        out.push_back(v);
    }
    for (size_t i = 1; i < out.size(); ++i) out[i] = std::max(out[i], out[i - 1]);   // more rows never cost less
    return out;
}

CostLearner::Verdict CostLearner::check(int64_t min_rounds, int min_n) const {
    Verdict v;
    char b[160];
    bool any = false, every_bucket_ok = true, effect = false;
    const int need = std::max(1, min_n);
    for (int k = 0; k < kCtxBuckets; ++k) {
        bool has = false, measured = false;
        double prev_ms = 0.0;
        int prev_t = 0;
        const bool eff = state_effect(k, min_n);
        effect = effect || eff;
        for (int t = 1; t <= kMaxT; ++t) {
            const auto& f = s_[(size_t) k][(size_t) t];
            const auto& l = late_s_[(size_t) k][(size_t) t];
            const size_t total_cnt = f.size() + (!eff ? l.size() : 0);
            has = has || total_cnt > 0;
            if ((int) total_cnt < need) continue;
            measured = true;
            if (!v.why.empty()) continue;  // still count coverage; only the first disturbance is reported
            const auto data = pool_slice(f, l, !eff);
            const size_t cnt = total_cnt;
            double med = 0.0;
            size_t spikes = 0;
            const double tm = (cnt >= 2u * static_cast<size_t>(need))
                                  ? trimmed_mean_with_median_and_spikes(data, med, spikes)
                                  : trimmed_mean(data);
            if (!is_valid_ms(tm)) continue;
            if (prev_t > 0 && tm < prev_ms * (1.0 - kOrderSlack) && v.why.empty()) {
                std::snprintf(b, sizeof b, "bucket %d: T%d %.2f ms below T%d %.2f ms", k, t, tm, prev_t, prev_ms);
                v.disturbed = true;
                v.why = b;
            }
            prev_ms = tm;
            prev_t = t;
            if (!v.why.empty() || cnt < 2u * static_cast<size_t>(need)) continue;
            const size_t h = cnt / 2;
            const double a = trimmed_mean(data.slice(0, h));
            const double c = trimmed_mean(data.slice(h, cnt - h));
            if (a > 0.0 && std::fabs(c - a) / a > kDriftMax && v.why.empty()) {
                std::snprintf(b, sizeof b, "bucket %d: T%d first half %.2f ms, second half %.2f ms", k, t, a, c);
                v.disturbed = true;
                v.why = b;
            }
            if (!is_valid_ms(med)) continue;
            if ((double) spikes > kSpikeMax * (double) cnt && v.why.empty()) {
                std::snprintf(b, sizeof b, "bucket %d: T%d %zu of %zu rounds above twice the median %.2f ms", k, t, spikes, cnt, med);
                v.disturbed = true;
                v.why = b;
            }
        }
        any = any || measured;
        if (has && !measured) every_bucket_ok = false;
    }
    // no state effect: every round counts.  With one: the fresh rounds, or, for a stretch that never paused (one long burst keeps only its first kFreshS
    // seconds), kFallbackFactor x the quota in rounds of any age when the fresh ones are at least 1 / kFallbackShare of the quota
    const int64_t total_rounds = (late_ > std::numeric_limits<int64_t>::max() - rounds_)
                                     ? std::numeric_limits<int64_t>::max()
                                     : (rounds_ + late_);
    const bool enough = (min_rounds <= 0) ||
                        (effect ? (rounds_ >= min_rounds ||
                                   (total_rounds / kFallbackFactor >= min_rounds &&
                                    rounds_ >= min_rounds / kFallbackShare + (min_rounds % kFallbackShare != 0)))
                                : total_rounds >= min_rounds);
    v.ready = enough && any && every_bucket_ok;
    return v;
}

// ---------------------------------------------------------------------------------------------------- the table file

namespace {
constexpr const char* kCostFileHead = "strata-draft-costs 2";   // 2: learned from the rounds of the first seconds of a busy run; a version 1 file is learned again
// the path as UTF-8 (the server passes it so); on Windows a plain std::string would be read in the ANSI code page
std::filesystem::path utf8_path(const std::string& s) { return std::filesystem::path(std::u8string(s.begin(), s.end())); }
std::string one_line(std::string s) {
    for (char& c : s)
        if (c == '\n' || c == '\r') c = ' ';
    return s;
}
}  // namespace

bool read_cost_file(const std::string& path, const std::string& key, CostFile& result, std::string& why) {
    result = CostFile{};
    CostFile out;   // commit only after validating the complete file, including "end"
    std::ifstream f(utf8_path(path), std::ios::binary);
    if (!f) { why = "no table file yet"; return false; }
    std::string line;
    if (!std::getline(f, line) || line != kCostFileHead) { why = "not a table file of this format"; return false; }
    if (!std::getline(f, line) || line.rfind("key ", 0) != 0) { why = "the file has no key"; return false; }
    if (line.substr(4) != one_line(key)) { why = "learned on another machine or with other settings"; return false; }
    bool ended = false, any = false, seen_state = false, seen_reqs = false;
    std::array<bool, CostLearner::kCtxBuckets> seen_real{};
    while (std::getline(f, line)) {
        if (line == "end") { ended = true; break; }
        std::string_view fields(line);
        auto word = [&]() -> std::string_view {
            const auto n = fields.find(' ');
            const auto value = fields.substr(0, n);
            fields.remove_prefix(n == fields.npos ? fields.size() : n + 1);
            while (!fields.empty() && fields.front() == ' ') fields.remove_prefix(1);
            return value;
        };
        auto number = [](std::string_view value, auto& x) {
            if (value.empty()) return false;
            const auto* end = value.data() + value.size();
            const auto r = std::from_chars(value.data(), end, x);
            return r.ec == std::errc{} && r.ptr == end && std::isfinite(x);
        };
        const auto tag = word();
        if (tag == "share" || tag == "pcie") {
            auto& v = tag == "share" ? out.cpu_share : out.pcie_frac;
            if (v >= 0.0 || !number(fields, v) || v < 0.0 || v > 1.0) {
                why = tag == "share" ? "a malformed share" : "a malformed PCIe share";
                return false;
            }
            continue;
        }
        if (tag == "state") {
            if (seen_state || (fields != "0" && fields != "1")) { why = "a malformed state"; return false; }
            seen_state = true;
            out.state_effect = fields == "1";
            continue;
        }
        if (tag == "fresh") {
            if (out.fresh || fields != "1") { why = "a malformed fresh mark"; return false; }
            out.fresh = true;
            continue;
        }
        if (tag == "reqs") {
            if (seen_reqs || !number(fields, out.reqs) || out.reqs < 0 || out.reqs > 1000000) {
                why = "a malformed request count";
                return false;
            }
            seen_reqs = true;
            continue;
        }
        unsigned b = 0;
        if (!number(word(), b) || b >= CostLearner::kCtxBuckets) { why = "a malformed bucket"; return false; }
        if (tag == "real") {
            if (seen_real[b] || !number(fields, out.real[b]) || (out.real[b] >> CostLearner::kMaxT)) {
                why = "a malformed real mark";
                return false;
            }
            seen_real[b] = true;
            continue;
        }
        if (tag == "rc" || tag == "cal") {
            unsigned t = 0;
            if (!number(word(), t) || !t || t > CostLearner::kMaxT) { why = "a malformed window size"; return false; }
            if (tag == "rc") {
                double& cost = out.real_cost[b][t];
                if (cost != 0.0 || !number(fields, cost) || cost <= 0.0 || cost >= 1e5) {
                    why = "a malformed real cost";
                    return false;
                }
                continue;
            }
            auto& ca = out.cal[b][t];
            if (ca.n || !number(word(), ca.n) || ca.n <= 0 || ca.n > 100000 ||
                !number(word(), ca.sum) || ca.sum <= 0.0 || ca.sum >= 1e9) {
                why = "a malformed calibration line";
                return false;
            }
            // Legacy lines carry only count + sum. If ANY samples are
            // present, require all of them; never silently replace a
            // damaged median with the mean.
            while (!fields.empty()) {
                double v = 0.0;
                if (ca.nv >= CalAcc::kVals || !number(word(), v) || v <= 0.0 || v >= 1e6) {
                    why = "a malformed calibration value";
                    return false;
                }
                ca.vals[(size_t) ca.nv++] = v;
            }
            if (ca.nv != 0 && ca.nv != ca.n) { why = "a partial calibration sample"; return false; }
            continue;
        }
        if (tag != "bucket" || !out.tables[b].empty()) { why = "a malformed line"; return false; }
        auto& v = out.tables[b];
        v.reserve(CostLearner::kMaxT);
        for (;;) {
            const auto comma = fields.find(',');
            double x = 0;
            if (!number(fields.substr(0, comma), x) || x <= 0.0 || x >= 1e5) { why = "a malformed table"; return false; }
            if (v.size() >= CostLearner::kMaxT) { why = "a table of the wrong length"; return false; }
            v.push_back(x);
            if (comma == fields.npos) break;
            fields.remove_prefix(comma + 1);
        }
        any = true;
    }
    if (!ended || any == out.fresh || f.peek() != std::char_traits<char>::eof() || f.bad()) {
        why = "incomplete or trailing table data";
        return false;
    }
    out.key = key;
    result = std::move(out);
    return true;
}

bool write_cost_file(const std::string& path, const CostFile& c, std::string& why) {
    // Never replace a usable table with a shape read_cost_file cannot load.
    bool any = false;
    for (const auto& table : c.tables) {
        if (table.size() > CostLearner::kMaxT) { why = "a table of the wrong length"; return false; }
        any = any || !table.empty();
    }
    if (any == c.fresh) { why = "inconsistent draft cost table state"; return false; }
    // The reader validates the rounded decimals, not the source doubles.
    // Reject an invalid replacement *before* opening the temporary file.
    auto fits = [](double value, int digits, double limit) {
        if (!is_valid_ms(value) || value >= limit) return false;
        char buf[32];
        const auto r = std::to_chars(buf, buf + sizeof(buf), value, std::chars_format::fixed, digits);
        if (r.ec != std::errc{}) return false;
        double written = 0.0;
        return std::from_chars(buf, r.ptr, written).ec == std::errc{} && written > 0.0 && written < limit;
    };
    if (c.reqs < 0 || c.reqs > 1000000) { why = "a malformed request count"; return false; }
    for (size_t k = 0; k < c.tables.size(); ++k) {
        if (c.real[k] >> CostLearner::kMaxT) { why = "a malformed real mark"; return false; }
        for (double cost : c.tables[k])
            if (!fits(cost, 3, 1e5)) { why = "a malformed table"; return false; }
        for (int t = 1; t <= CostLearner::kMaxT; ++t) {
            if (c.real[k] >> (t - 1) & 1u) {
                if (!fits(c.real_cost[k][t], 4, 1e5)) { why = "a malformed real cost"; return false; }
                continue;
            }
            const auto& a = c.cal[k][t];
            if (a.n < 0 || a.n > 100000 || (a.n && !fits(a.sum, 4, 1e9)) ||
                (a.nv && (a.nv != a.n || a.nv > CalAcc::kVals))) {
                why = "a malformed calibration line";
                return false;
            }
            for (int i = 0; i < a.nv; ++i)
                if (!fits(a.vals[i], 4, 1e6)) { why = "a malformed calibration value"; return false; }
        }
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p = utf8_path(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    if (ec) { why = "could not make the folder (" + ec.message() + ")"; return false; }
    fs::path tmp = p;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { why = "could not write the file"; return false; }
        f.imbue(std::locale::classic());
        f << kCostFileHead << "\nkey " << one_line(c.key) << "\n" << std::fixed << std::setprecision(3);
        for (int k = 0; k < CostLearner::kCtxBuckets; ++k) {
            if (c.tables[k].empty()) continue;
            f << "bucket " << k << " ";
            for (size_t i = 0; i < c.tables[k].size(); ++i) f << (i ? "," : "") << c.tables[k][i];
            f << "\n";
        }
        if (c.state_effect) f << "state 1\n";
        if (c.reqs > 0) f << "reqs " << c.reqs << "\n";
        if (c.fresh) f << "fresh 1\n";
        f << std::setprecision(4);
        for (int k = 0; k < CostLearner::kCtxBuckets; ++k) {
            if (c.real[k] != 0u) f << "real " << k << " " << c.real[k] << "\n";
            for (int t = 1; t <= CostLearner::kMaxT; ++t)
                if (c.real[k] >> (t - 1) & 1u)
                    f << "rc " << k << " " << t << " " << c.real_cost[k][t] << "\n";
            for (int t = 1; t <= CostLearner::kMaxT; ++t) {
                const auto& a = c.cal[k][t];
                if (!a.n || (c.real[k] >> (t - 1) & 1u)) continue;
                f << "cal " << k << " " << t << " " << a.n << " " << a.sum;
                for (int i = 0; i < a.nv; ++i) f << " " << a.vals[i];
                f << "\n";
            }
        }
        f << std::setprecision(3);
        if (std::isfinite(c.cpu_share) && c.cpu_share >= 0.0) {
            const double sh = (std::min)(c.cpu_share, 1.0);
            f << "share " << (sh == 0.0 ? 0.0 : sh) << "\n";
        }
        if (std::isfinite(c.pcie_frac) && c.pcie_frac >= 0.0) {
            const double pc = (std::min)(c.pcie_frac, 1.0);
            f << "pcie " << (pc == 0.0 ? 0.0 : pc) << "\n";
        }
        f << "end\n";
        f.close();   // include delayed errors from the final flush/close before rename
        if (!f) { why = "could not write the file"; fs::remove(tmp, ec); return false; }
    }
    fs::rename(tmp, p, ec);   // replaces an older file whole (MoveFileEx with REPLACE_EXISTING on Windows)
    if (ec) { why = "could not replace the file (" + ec.message() + ")"; fs::remove(tmp, ec); return false; }
    return true;
}

void mark_learned_real(CostFile& cf) {
    for (int k = 0; k < CostLearner::kCtxBuckets; ++k) {
        std::vector<double>& tab = cf.tables[(size_t) k];
        const size_t lim = (std::min)(tab.size(), static_cast<size_t>(CostLearner::kMaxT));
        for (size_t i = 0; i < lim; ++i) {
            const double v = std::round(tab[i] * 1000.0) / 1000.0;
            if (!is_valid_ms(v)) continue;   // never for a valid table; the size then stays not real (held, as before)
            tab[i] = v;
            cf.real[(size_t) k] |= 1u << i;
            cf.real_cost[(size_t) k][i + 1] = v;
        }
    }
}

// ---------------------------------------------------------------------------------------------------- DraftPolicy

DraftPolicy::DraftPolicy(int max_t, double margin)
    : max_t_(std::clamp(max_t, 1, kMaxT)), margin_((std::isfinite(margin) && margin > 0.0) ? margin : 0.0) {
    const FixedEnv& f = fixed_env();
    if (f.on)
        for (int k = 0; k < kCtxBuckets; ++k) set_fixed_costs(f.n > 0 ? f.ms : nullptr, f.n, k);
}

void DraftPolicy::set_fixed_costs(const double* ms, int n, int bucket) {
    if (!fixed_ && !live_saved_) {   // the live costs at this point: start_calibration() may hand them back
        live_cost_ = cost_;
        live_n_ = cost_n_;
        live_saved_ = true;
    }
    fixed_ = true;
    held_table_ = false;
    held_.clear();
    held_begin_ = 0;
    bucket = std::clamp(bucket, 0, kCtxBuckets - 1);
    n = ms ? std::clamp(n, 0, kMaxT) : 0;
    fixed_n_[(size_t) bucket] = n;
    for (int t = 1; t <= kMaxT; ++t) {   // the table replaces what was measured; sizes past its end scale from it (cost_ms)
        const bool in = t <= n && is_valid_ms(ms[t - 1]);
        cost_[bucket][t] = in ? ms[t - 1] : 0.0;
        cost_n_[bucket][t] = in ? 1e6 : 0.0;
        learned_[(size_t) bucket][(size_t) t] = cost_[bucket][t];
    }
}

void DraftPolicy::set_sizes(unsigned mask) { sizes_ = mask | 2u; }

void DraftPolicy::disable(int t) {
    if (t > 1 && t <= kMaxT) sizes_ &= ~(1u << t);
}

int DraftPolicy::fit(int t) const {
    const int hi = std::min(t, max_t_);
    if (hi <= 1) return 1;
    const uint32_t mask = static_cast<uint32_t>(sizes_) & ((2u << hi) - 1u) & ~1u;
    return mask ? (31 - std::countl_zero(mask)) : 1;
}

int DraftPolicy::bucket(int match) {
    return match < 6 ? 0 : match < 12 ? 1 : match < 24 ? 2 : 3;
}

double DraftPolicy::lookup_rate(int match) const {
    const int b = bucket(match);
    const double den = ok_[b] + bad_[b] + kPriorN;
    return den > 0.0 ? sanitize_prob((ok_[b] + kPriorN * kPriorQ[b]) / den) : kPriorQ[b];
}

double DraftPolicy::cost_ms(int t) const {
    CostGuess guess;
    return cost_ms_cached(t, guess);
}

double DraftPolicy::cost_ms_cached(int t, CostGuess& guess) const {
    t = std::clamp(t, 1, kMaxT);
    if (cost_n_[bk_][t] > 0 && is_valid_ms(cost_[bk_][t])) return cost_[bk_][t];
    if (!guess.ready) {
        double num = 0.0, den = 0.0;
        for (int u = 1; u <= kMaxT; ++u)
            if (cost_n_[bk_][u] > 0 && is_valid_ms(cost_[bk_][u])) {
                const double w = std::min(cost_n_[bk_][u], 20.0);
                num += w * cost_[bk_][u] * kInvShape[u];
                den += w;
            }
        guess = {num, den, true};
    }
    // Keep multiply then divide; caching num/den would change rounding.
    const double res = guess.den > 0.0 ? (guess.num * kShape[t]) / guess.den : kShape[t];
    return is_valid_ms(res) ? res : kShape[t];
}

double DraftPolicy::clamp_sample(int t, double ms) const {
    if (!robust_ && is_valid_ms(ms)) return ms;
    t = std::clamp(t, 1, kMaxT);
    if (!is_valid_ms(ms)) return cost_ms(t);
    if (cost_n_[bk_][t] == 0) {
        // the first use of a width captures its graph: that round says nothing about its cost, the guess from the other widths stands in
        double num = 0.0, den = 0.0;
        bool any_measured = false;
        for (int u = 1; u <= kMaxT; ++u) {
            if (cost_n_[bk_][u] > 0) {
                any_measured = true;
                if (is_valid_ms(cost_[bk_][u])) {
                    const double w = std::min(cost_n_[bk_][u], 20.0);
                    num += w * cost_[bk_][u] * kInvShape[u];
                    den += w;
                }
            }
        }
        if (!any_measured) return ms;
        const double res = den > 0.0 ? (num * kShape[t]) / den : kShape[t];
        return is_valid_ms(res) ? res : kShape[t];
    }
    return std::min(ms, 2.0 * cost_ms(t));
}

void DraftPolicy::seed_costs(const double* ms, int n, double weight, int bucket) {
    if (fixed_ || ms == nullptr || n <= 0 || !is_valid_ms(weight)) return;
    bucket = std::clamp(bucket, 0, kCtxBuckets - 1);
    for (int t = 1; t <= std::min(n, kMaxT); ++t)
        if (is_valid_ms(ms[t - 1]) && cost_n_[bucket][t] == 0) {
            cost_[bucket][t] = ms[t - 1];
            cost_n_[bucket][t] = weight;
        }
}

void DraftPolicy::set_context(long long pos) {
    if (!robust_) return;
    const int nb = pos < 6000 ? 0 : pos < 24000 ? 1 : 2;
    if (nb == bk_) return;
    bool has = false;
    for (int t = 1; t <= kMaxT; ++t) has = has || cost_n_[nb][t] > 0;
    if (!has) {   // nothing measured at this length yet: the nearest bucket that has data is the prior (one sample's worth)
        for (int d = 1; d < kCtxBuckets && !has; ++d)
            for (const int src : {nb - d, nb + d}) {
                if (src < 0 || src >= kCtxBuckets || has) continue;
                for (int t = 1; t <= kMaxT; ++t)
                    if (cost_n_[src][t] > 0) {
                        cost_[nb][t] = cost_[src][t];
                        cost_n_[nb][t] = 1.0;
                        last_[nb][t] = rounds_;
                        has = true;
                    }
            }
    }
    bk_ = nb;
}

std::string DraftPolicy::cost_table_text() const {
    std::string out;
    out.reserve(256);
    char b[64];
    for (int k = 0; k < kCtxBuckets; ++k) {
        bool any = false;
        for (int t = 1; t <= kMaxT; ++t) any = any || cost_n_[k][t] > 0;
        if (!any) continue;
        out += (out.empty() ? "" : " | ");
        out += k == 0 ? "ctx<6K:" : k == 1 ? "ctx<24K:" : "ctx>=24K:";
        for (int t = 1; t <= kMaxT; ++t)
            if (cost_n_[k][t] > 0) {
                std::snprintf(b, sizeof b, " T%d:%.2f(n=%.0f)", t, cost_[k][t], cost_n_[k][t]);
                out += b;
            }
    }
    return out;
}

bool DraftPolicy::stale(int t) const { return t >= 1 && t <= kMaxT && !fixed_ && cost_n_[bk_][t] > 0 && rounds_ - last_[bk_][t] > kStaleRounds; }

double DraftPolicy::mtp_tokens(int t) const {
    t = std::clamp(t, 1, kMaxT);
    if (mtp_n_[t] > 0 && std::isfinite(mtp_tok_[t]) && mtp_tok_[t] > 0.0) return mtp_tok_[t];
    return 1.0 + 0.7 * (t - 1);       // before any MTP window of this size: a typical acceptance
}

DraftPolicy::Pick DraftPolicy::choose(int t_mtp, int lookup_k, int match, int pad_cap) const {
    CostGuess guess;
    return choose_cached(t_mtp, lookup_k, match, pad_cap, guess);
}

DraftPolicy::Pick DraftPolicy::choose_cached(int t_mtp, int lookup_k, int match, int pad_cap, CostGuess& guess) const {
    Pick p;
    p.t = std::clamp(t_mtp, 1, max_t_);
    if (lookup_k <= 0) return p;
    if (learning_ && !fixed_) {   // a learning stretch measures the sizes it has too few rounds of, when a proposal is long enough for one
        const int s = explore_size(lookup_k, pad_cap);
        if (s > 0) {
            p.lookup = true;
            p.t = s;
            p.pad = std::max(0, s - 1 - lookup_k);
            return p;
        }
    }
    const int t_full = fit(std::min(lookup_k, max_t_ - 1) + 1);
    if (t_full <= 1) return p;
    const double c_base = cost_ms_cached(p.t, guess);
    const double base = is_valid_ms(c_base) ? mtp_tokens(p.t) / c_base : 0.0;
    const double q = lookup_rate(match);
    double e = 1.0, qi = 1.0, best = 0.0;
    int best_t = 0;
    const uint32_t allowed_mask = static_cast<uint32_t>(sizes_);
    for (int k = 1; k < t_full; ++k) {
        qi *= q;
        e += qi;
        if (!((allowed_mask >> (k + 1)) & 1u)) continue;
        const double ck = cost_ms_cached(k + 1, guess);
        const double r = is_valid_ms(ck) ? e / ck : 0.0;
        if (std::isfinite(r) && r > best) { best = r; best_t = k + 1; }
    }
    const bool need_probe = !fixed_ && t_full > 1 &&
        (cost_n_[bk_][t_full] - delayed_n_[bk_][t_full] + tried_[bk_][t_full] < kProbes || stale(t_full));
    const int bkt = bucket(match);
    if (best_t > 0 && best > base * (1.0 + margin_)) {
        p.lookup = true;
        p.t = best_t;
        // A prior or a stale measurement must not permanently hide a wider size.
        if (best_t < t_full && q >= 0.85 && need_probe) p.t = t_full;
        declined_[(size_t) bkt] = 0;
        return p;
    }
    // a guessed cost can keep the policy from ever measuring a size: the first few times a confident lookup would
    // need a size not measured yet, it is tried (verification keeps the output; only the one round's speed is at stake)
    if (t_full > p.t && need_probe && q >= 0.85) {
        p.lookup = true;
        p.t = t_full;
        declined_[(size_t) bkt] = 0;
        return p;
    }
    // D3 (#8501): re-probe suffix lookup after 24 consecutive declined offers in this match bucket so an early
    // prose stretch cannot permanently disable lookup until restart when the session moves to edits/code.
    if (!fixed_ && lookup_k >= 2 && ++declined_[(size_t) bkt] >= 24) {
        const int probe_k = std::min(lookup_k, std::min(7, max_t_ - 1));
        const int probe_t = fit(probe_k + 1);
        if (probe_t > 1) {
            declined_[(size_t) bkt] = 0;
            p.lookup = true;
            p.t = probe_t;
        }
    }
    return p;
}

DraftPolicy::Pick DraftPolicy::choose_hybrid(int t_mtp, int lookup_k, int match, bool is_sam, int pad_cap) const {
    CostGuess guess;
    Pick p = choose_cached(t_mtp, lookup_k, match, pad_cap, guess);
    if (p.lookup || !is_sam || lookup_k < 2) return p;
    // Check cheap local gates before scanning environment variables on every decode step.
    const int limit = std::min(lookup_k, max_t_ - 1);
    if (limit < 2) return p;  // existing hybrid admission, independent of the allowed sizes
    const int max_k = fit(limit + 1) - 1;
    if (max_k <= 0) return p;
    const double q = lookup_rate(match);
    if (q < 0.85) return p;
    if (!swift_sam_hybrid_enabled()) return p;
    const int skip_min = swift_sam_hybrid_skip_min_active(/*is_dflash2=*/false);
    if (match < skip_min) return p;

    const double c_base = cost_ms_cached(p.t, guess);
    const double base_rate = is_valid_ms(c_base) ? (mtp_tokens(p.t) / c_base) : 0.0;
    // Bypassing MTP avoids the sequential draft head pass (~10-15% of a short verify round on RX 7800 XT).
    const double bypass_cost_factor = std::clamp(0.88 + 0.04 * (1.0 - task_vocab_scale_), 0.82, 0.96);

    double e = 1.0, qi = 1.0, best_rate = 0.0;
    int best_t = 0;
    const uint32_t allowed_mask = static_cast<uint32_t>(sizes_);
    for (int k = 1; k <= max_k; ++k) {
        qi *= q;
        e += qi;
        if (!((allowed_mask >> (k + 1)) & 1u)) continue;
        const double ck = cost_ms_cached(k + 1, guess) * bypass_cost_factor;
        const double r = is_valid_ms(ck) ? (e / ck) : 0.0;
        if (std::isfinite(r) && r > best_rate) {
            best_rate = r;
            best_t = k + 1;
        }
    }
    if (best_t >= 2 && (best_rate > base_rate || (match >= skip_min + 2 && q >= 0.88))) {
        p.lookup = true;
        p.t = best_t;
        p.pad = 0;
    }
    return p;
}

bool DraftPolicy::explore_ok() const {
    const double age = busy_age_ < 0.0 ? 0.0 : busy_age_;
    if (age <= CostLearner::kFreshS) return true;     // a fresh round: it counts on every machine
    return learner_.state_known(bk_, 20) && !learner_.state_effect(bk_, 20);   // a late round counts only where the stretch has shown no state effect
}

int DraftPolicy::explore_next(int reach, int skip) const {
    const int64_t r_tot = static_cast<int64_t>(learner_.rounds()) + static_cast<int64_t>(learner_.late_rounds());
    if (r_tot < kExploreAfter || forced_total_ >= kExploreBudget) return 0;
    const double age = busy_age_ < 0.0 ? 0.0 : busy_age_;
    const bool fresh = age <= CostLearner::kFreshS;
    bool se_known = false, se_val = false;
    if (!fresh) {
        if (!learner_.state_known(bk_, 20)) return 0;
        se_val = learner_.state_effect(bk_, 20);
        if (se_val) return 0;
        se_known = true;
    }
    const int hi = std::min(reach, max_t_);
    for (int s = 2; s <= hi; ++s) {
        if (s == skip || !allowed(s) || forced_[(size_t) s] >= kExplorePerSize) continue;
        if (learner_.samples(bk_, s) >= kExploreN) continue;
        if (learner_.late_rounds() > 0) {
            if (!se_known) {
                se_val = learner_.state_effect(bk_, 20);
                se_known = true;
            }
            if (!se_val) {
                ScopedStateEffectHint hint(&learner_, bk_, 20, false);
                if (learner_.usable(bk_, s, 20) >= kExploreN) continue;
            }
        }
        ++forced_[(size_t) s];
        ++forced_total_;
        return s;
    }
    return 0;
}

int DraftPolicy::explore_size(int lookup_k, int pad_cap) const {
    return explore_next(std::min(max_t_ - 1, std::max(lookup_k, pad_cap)) + 1, 0);
}

int DraftPolicy::explore_lookup(int cap) const {
    if (!learning_ || fixed_) return 0;
    return explore_next(cap, 0);
}

int DraftPolicy::explore_window(int t, int cap) const {
    if (!learning_ || fixed_) return 0;
    return explore_next(cap, t);
}

void DraftPolicy::observe_forced(int t, double round_ms) {
    t = std::clamp(t, 1, kMaxT);
    const bool valid_ms = is_valid_ms(round_ms);
    if (learning_ && valid_ms) learner_.add(bk_, t, round_ms, busy_age_);
    if (valid_ms && !fixed_) {
        round_ms = clamp_sample(t, round_ms);
        const double alpha = robust_ ? std::max(kCostAlpha, 1.0 / (cost_n_[bk_][t] + 1.0)) : kCostAlpha;
        ema_step(cost_[bk_][t], cost_n_[bk_][t], alpha, round_ms);
        last_[bk_][t] = rounds_;
    }
    rounds_ += 1.0;
}

void DraftPolicy::reset_learning() {
    learner_.reset();
    forced_total_ = 0;
    forced_.fill(0);
}

void DraftPolicy::reset_lookup_ema() {
    ok_.fill(0.0);
    bad_.fill(0.0);
    cok_.fill(0.0);
    cbad_.fill(0.0);
}

void DraftPolicy::observe(bool lookup, int t, int accepted, int match, double round_ms) {
    // Capture/prefill-contended batch rounds have no reliable per-slot cost.
    // They still spend one lookup probe; do not record a zero-millisecond cost.
    if (lookup && round_ms == 0.0 && !fixed_) {
        observe_committed(lookup, t, accepted, match);
        return;
    }
    t = std::clamp(t, 1, kMaxT);
    const bool valid_ms = is_valid_ms(round_ms);
    if (learning_ && valid_ms) learner_.add(bk_, t, round_ms, busy_age_);
    if (calib_on_ && valid_ms) calib_add(bk_, t, round_ms, busy_age_);
    if (valid_ms && !fixed_) {
        round_ms = clamp_sample(t, round_ms);
        const double alpha = robust_ ? std::max(kCostAlpha, 1.0 / (cost_n_[bk_][t] + 1.0)) : kCostAlpha;   // a running mean for the first samples
        ema_step(cost_[bk_][t], cost_n_[bk_][t], alpha, round_ms);
        last_[bk_][t] = rounds_;
    }
    record_outcome(lookup, t, accepted, match, false);
}

// ---- calibration of a fixed table against real requests (see the header)

void DraftPolicy::apply_table() {
    if (!fixed_) return;   // a held table: cost_ is the live cost, not touched
    for (int k = 0; k < kCtxBuckets; ++k) {
        const int n = fixed_n_[(size_t) k];
        if (n <= 0) continue;
        // a size that is not real (real requests never reached it in kCalibReqs requests): its learned cost x the mean (real / learned) of the real sizes of
        // 2 or more rows, so it is not left at a price that the sizes next to it have left (size 1 stays); no real size of 2+ rows: its learned cost
        double sum = 0.0;
        int cnt = 0;
        for (int t = 2; t <= n; ++t)
            if ((real_[(size_t) k] >> (t - 1) & 1u) && is_valid_ms(real_cost_[(size_t) k][(size_t) t]) &&
                is_valid_ms(learned_[(size_t) k][(size_t) t])) {
                sum += real_cost_[(size_t) k][(size_t) t] / learned_[(size_t) k][(size_t) t];
                ++cnt;
            }
        const double r = (cnt > 0 && std::isfinite(sum) && sum > 0.0) ? sum / cnt : 1.0;
        for (int t = 1; t <= n; ++t) {
            if (real_[(size_t) k] >> (t - 1) & 1u) cost_[(size_t) k][(size_t) t] = real_cost_[(size_t) k][(size_t) t];
            else cost_[(size_t) k][(size_t) t] = learned_[(size_t) k][(size_t) t] * (t >= 2 ? r : 1.0);
        }
        // more rows never cost less.  An inversion is repaired from the trusted side: a size that is only guessed (not real), or that sits below another real size, is
        // LOWERED to the price of the next larger size first (a cold first-use round or a live value taken at take-over made it too high; raising every larger size to it,
        // as a forward pass alone does, made one 20 ms 2-row price of the srv118 table the price of every size from 2 to 7 rows and the policy took 12-row windows);
        // a real size above an unreached next size is left, and the forward pass then lifts that guess to it
        for (int t = n - 1; t >= 1; --t) {
            const bool real_t = real_[(size_t) k] >> (t - 1) & 1u, real_next = real_[(size_t) k] >> t & 1u;
            if (cost_[(size_t) k][(size_t) t] > cost_[(size_t) k][(size_t) t + 1] && (!real_t || real_next))
                cost_[(size_t) k][(size_t) t] = cost_[(size_t) k][(size_t) t + 1];
        }
        for (int t = 2; t <= n; ++t)
            if (cost_[(size_t) k][(size_t) t] < cost_[(size_t) k][(size_t) t - 1]) cost_[(size_t) k][(size_t) t] = cost_[(size_t) k][(size_t) t - 1];
    }
}

void DraftPolicy::start_calibration(bool state_effect, const std::array<unsigned, kCtxBuckets>& real,
                                    const std::array<std::array<CalAcc, kMaxT + 1>, kCtxBuckets>& cal,
                                    const std::array<std::array<double, kMaxT + 1>, kCtxBuckets>& real_cost, int reqs) {
    reqs_ = std::max(reqs, 0);
    calib_fresh_only_ = state_effect;
    real_ = real;
    cal_ = cal;
    real_cost_ = real_cost;
    for (int k = 0; k < kCtxBuckets; ++k)   // a mark without a cost (a damaged file) is no mark
        for (int t = 1; t <= kMaxT; ++t)
            if ((real_[(size_t) k] >> (t - 1) & 1u) && !is_valid_ms(real_cost_[(size_t) k][(size_t) t])) real_[(size_t) k] &= ~(1u << (t - 1));
    apply_table();
    calib_dirty_ = false;
    calib_on_ = false;
    for (int k = 0; k < kCtxBuckets; ++k) {
        const int n = fixed_n_[(size_t) k];
        for (int t = 1; t <= n; ++t)
            if (!(real_[(size_t) k] >> (t - 1) & 1u)) calib_on_ = true;
    }
    // not calibrated: live costs decide, as without a table, until kCalibReqs requests have collected real rounds (a size real requests do not reach
    // would hold the table back for good)
    if (calib_on_ && reqs_ < kCalibReqs && fixed_ && live_saved_) hold_table();
}

void DraftPolicy::start_passive(const CostFile& cf, int n) {
    passive_ = true;
    calib_fresh_only_ = true;   // see the header: only the first seconds of a busy run count, no detection of a load-time effect
    real_ = {};
    real_[0] = cf.real[0];
    cal_ = {};
    cal_[0] = cf.cal[0];
    real_cost_ = {};
    real_cost_[0] = cf.real_cost[0];
    learned_ = {};
    fixed_n_ = {};
    fixed_n_[0] = std::clamp(n, 1, kMaxT);
    for (int t = 1; t <= kMaxT; ++t)   // a mark without a cost (a damaged file) is no mark; a size past the table length is none
        if ((real_[0] >> (t - 1) & 1u) && (!is_valid_ms(real_cost_[0][(size_t) t]) || t > fixed_n_[0])) real_[0] &= ~(1u << (t - 1));
    reqs_ = std::max(cf.reqs, 0);
    held_table_ = true;
    fixed_ = false;
    calib_on_ = true;
    calib_dirty_ = false;
}

void DraftPolicy::take_over_passive() {
    const int bk_was = bk_;
    for (int k = 0; k < kCtxBuckets; ++k) {
        const int n = fixed_n_[(size_t) k];
        for (int t = 1; t <= n; ++t) {
            double v;
            if (real_[(size_t) k] >> (t - 1) & 1u) v = real_cost_[(size_t) k][(size_t) t];   // a real size: its own cost
            else if (cost_n_[k][t] > 0 && cost_[k][t] > 0.0) v = cost_[k][t];                  // a size never reached 16 rounds: what the live estimator has now
            else {
                bk_ = k;
                v = cost_ms(t);   // never measured: the policy's own prior, as without a table
                bk_ = bk_was;
            }
            if (!(v > 0.0)) v = t > 1 ? learned_[(size_t) k][(size_t) t - 1] : 1.0;
            learned_[(size_t) k][(size_t) t] = v;
        }
    }
    passive_ = false;
}

void DraftPolicy::hold_table() {
    for (int k = 0; k < kCtxBuckets; ++k) {
        if (fixed_n_[(size_t) k] <= 0) continue;
        cost_[(size_t) k] = live_cost_[(size_t) k];
        cost_n_[(size_t) k] = live_n_[(size_t) k];
    }
    fixed_ = false;
    held_table_ = true;
    held_.clear();
    held_begin_ = 0;
}

void DraftPolicy::use_table() {
    fixed_ = true;
    apply_table();   // every size is real: its real cost
    for (int k = 0; k < kCtxBuckets; ++k) {
        const int n = fixed_n_[(size_t) k];
        if (n <= 0) continue;
        for (int t = 1; t <= kMaxT; ++t) {
            const bool in = t <= n && cost_[(size_t) k][(size_t) t] > 0.0;
            if (!in) cost_[(size_t) k][(size_t) t] = 0.0;
            cost_n_[(size_t) k][(size_t) t] = in ? 1e6 : 0.0;
        }
    }
    fixed_ = true;
    held_table_ = false;
    held_.clear();
    held_begin_ = 0;
}

void DraftPolicy::calib_add(int bucket, int t, double ms, double age) {
    static_assert(kCalibN <= CalAcc::kVals, "a size's rounds are all kept for the median");
    if (!is_valid_ms(ms)) return;
    if (bucket < 0 || bucket >= kCtxBuckets || t < 1 || t > fixed_n_[(size_t) bucket]) return;
    if (real_[(size_t) bucket] >> (t - 1) & 1u) return;
    if (calib_fresh_only_ && std::isfinite(age) && age > CostLearner::kFreshS) return;   // the table is what rounds of the first seconds of a busy run cost
    double base = learned_[(size_t) bucket][(size_t) t];
    if (!(base > 0.0) && passive_) base = cost_n_[bucket][t] > 0 ? cost_[bucket][t] : 0.0;   // no learned table: the live cost of the size is the reference
    if (!(base > 0.0)) return;
    CalAcc& a = cal_[(size_t) bucket][(size_t) t];
    if (a.n >= kCalibN) return;
    const double r = std::clamp(ms, kCalibLo * base, kCalibHi * base);   // one stalled round moves the mean by at most (kCalibHi - 1) / kCalibN
    a.sum += r;
    if (a.nv == a.n && a.n < CalAcc::kVals) a.vals[(size_t) a.nv++] = r;   // the rounds are kept: the price is their median
    a.n += 1;
    calib_dirty_ = true;
}

bool DraftPolicy::calibrate(CostFile& cf, std::string& report) {
    report.clear();
    if (!calib_on_ && !calib_dirty_) return false;
    if (held_table_) ++reqs_;   // a request that ran while the table is held back
    char b[96];
    bool changed = calib_dirty_ || held_table_, replaced = false;   // a held table: the request count changed
    for (int k = 0; k < kCtxBuckets; ++k) {
        const int n = fixed_n_[(size_t) k];
        for (int t = 1; t <= n; ++t) {
            if (real_[(size_t) k] >> (t - 1) & 1u) continue;
            CalAcc& a = cal_[(size_t) k][(size_t) t];
            if (a.n < kCalibN) continue;
            double v = a.sum / a.n;   // a file from before the kept rounds: the mean
            if (a.nv == a.n && a.n > 0 && a.nv <= CalAcc::kVals) {   // the median of the rounds: a cold first use, a stall, another process move a mean, not a median
                std::array<double, CalAcc::kVals> s = a.vals;
                bool all_finite = true;
                for (int i = 0; i < a.nv; ++i)
                    if (!std::isfinite(s[(size_t) i])) { all_finite = false; break; }
                if (all_finite) {
                    const auto mid = s.begin() + a.nv / 2;
                    std::nth_element(s.begin(), mid, s.begin() + a.nv);
                    v = (a.nv & 1) ? *mid : 0.5 * (*std::max_element(s.begin(), mid) + *mid);
                } else {
                    v = 0.0;
                }
            }
            if (!is_valid_ms(v)) { a = CalAcc{}; continue; }
            const double base = learned_[(size_t) k][(size_t) t];
            if (!(base > 0.0) || (v >= kCalibOkLo * base && v <= kCalibOkHi * base)) {   // no learned cost (passive): the clamped rounds are taken as they are
                if (base > 0.0) std::snprintf(b, sizeof b, "%s%d rows %.2f -> %.2f", report.empty() ? "" : ", ", t, base, v);
                else std::snprintf(b, sizeof b, "%s%d rows real %.2f", report.empty() ? "" : ", ", t, v);
                report += b;
                real_cost_[(size_t) k][(size_t) t] = v;
                real_[(size_t) k] |= 1u << (t - 1);
                replaced = true;
            }
            a = CalAcc{};   // replaced, or disturbed (rounds dropped, collected again)
        }
    }
    if (replaced && fixed_) {   // the table is in use with sizes that were not reached: their scaled costs follow the real sizes
        std::array<std::array<double, kMaxT + 1>, kCtxBuckets> before = cost_;
        apply_table();
        for (int k = 0; k < kCtxBuckets; ++k)
            for (int t = 1; t <= fixed_n_[(size_t) k]; ++t)
                if (!(real_[(size_t) k] >> (t - 1) & 1u) && std::fabs(cost_[(size_t) k][(size_t) t] - before[(size_t) k][(size_t) t]) > 0.005) {
                    std::snprintf(b, sizeof b, "%s%d rows (not real yet) %.2f -> %.2f", report.empty() ? "" : ", ", t, before[(size_t) k][(size_t) t], cost_[(size_t) k][(size_t) t]);
                    report += b;
                }
    }
    for (int k = 0; k < kCtxBuckets; ++k) {
        const int n = fixed_n_[(size_t) k];
        if (n <= 0) continue;
        if (!(passive_ && !fixed_)) cf.tables[(size_t) k].assign(learned_[(size_t) k].begin() + 1, learned_[(size_t) k].begin() + 1 + n);   // the file keeps the learned costs
        cf.real[(size_t) k] = real_[(size_t) k];
        for (int t = 0; t <= kMaxT; ++t) {
            cf.cal[(size_t) k][(size_t) t] = cal_[(size_t) k][(size_t) t];
            cf.real_cost[(size_t) k][(size_t) t] = real_cost_[(size_t) k][(size_t) t];
        }
    }
    cf.state_effect = calib_fresh_only_;
    cf.reqs = reqs_;
    cf.fresh = passive_;
    calib_dirty_ = false;
    calib_on_ = false;
    for (int k = 0; k < kCtxBuckets; ++k)
        for (int t = 1; t <= fixed_n_[(size_t) k]; ++t)
            if (!(real_[(size_t) k] >> (t - 1) & 1u)) calib_on_ = true;
    // the last size is calibrated, or kCalibReqs requests have not reached the rest: the table decides from the next round on
    if (held_table_ && (!calib_on_ || reqs_ >= kCalibReqs)) {
        if (passive_) {
            take_over_passive();
            for (int k = 0; k < kCtxBuckets; ++k) {
                const int n = fixed_n_[(size_t) k];
                if (n > 0) cf.tables[(size_t) k].assign(learned_[(size_t) k].begin() + 1, learned_[(size_t) k].begin() + 1 + n);
            }
            cf.fresh = false;
            changed = true;
        }
        use_table();
        if (calib_on_) report += std::string(report.empty() ? "" : ", ") + "table in use, sizes real requests did not reach keep a scaled learned cost";
    }
    return changed || replaced;
}

void DraftPolicy::observe_committed(bool lookup, int t, int accepted, int match) {
    record_outcome(lookup, std::clamp(t, 1, kMaxT), accepted, match, true);
}

void DraftPolicy::record_outcome(bool lookup, int t, int accepted, int match, bool untimed) {
    accepted = std::clamp(accepted, 0, t - 1);
    rounds_ += 1.0;
    if (lookup) {
        if (untimed) {
            tried_[bk_][t] += 1.0;
            last_[bk_][t] = rounds_;   // tried now: not stale within this generation
        }
        const int b = bucket(match);
        ok_[b] = kDecay * ok_[b] + accepted;
        bad_[b] = kDecay * bad_[b] + (accepted < t - 1 ? 1.0 : 0.0);
    } else {
        ema_step(mtp_tok_[t], mtp_n_[t], kTokAlpha, accepted + 1.0);
    }
}

void DraftPolicy::defer_cost(int64_t end, int t, double round_ms) {
    if (is_valid_ms(round_ms) && (learning_ || calib_on_ || !fixed_)) {
        if (held_.capacity() == 0) held_.reserve(16);
        held_.push_back({end, bk_, std::clamp(t, 1, kMaxT), round_ms, busy_age_});
    }
}

void DraftPolicy::apply_costs(int64_t committed) {
    if (held_.empty()) return;
    size_t n = held_begin_;
    const int bucket_now = bk_;
    for (; n < held_.size() && held_[n].end < committed; ++n) {
        const HeldCost& h = held_[n];
        if (learning_) learner_.add(h.bucket, h.t, h.ms, h.age);
        if (calib_on_) calib_add(h.bucket, h.t, h.ms, h.age);
        if (fixed_) continue;
        bk_ = h.bucket;   // observe()'s update, in the bucket the round ran in
        const double ms = clamp_sample(h.t, h.ms);
        const double alpha = robust_ ? std::max(kCostAlpha, 1.0 / (cost_n_[bk_][h.t] + 1.0)) : kCostAlpha;
        ema_step(cost_[bk_][h.t], cost_n_[bk_][h.t], alpha, ms);
        delayed_n_[bk_][h.t] += 1.0;   // a round already counted by observe_committed
        last_[bk_][h.t] = rounds_;
    }
    bk_ = bucket_now;
    if (n == held_.size()) {
        held_.clear();
        held_begin_ = 0;
    } else if (n >= held_.size() - n) {
        // At most one surviving item moves for each observation consumed.
        held_.erase(held_.begin(), held_.begin() + static_cast<std::ptrdiff_t>(n));
        held_begin_ = 0;
    } else {
        held_begin_ = n;
    }
}

namespace {
int p_bucket(double p) {
    const double sp = sanitize_prob(p);
    const int b = (int) (sp * 8.0);
    return b < 0 ? 0 : b > 7 ? 7 : b;
}
}  // namespace

// Until a bucket has data a draft is as likely to hold as the MTP says (worth kPriorN observations); measured
// acceptance of the MTP chain is not the same as its own softmax (code and thinking text are over-confident).
double DraftPolicy::draft_rate(double p) const {
    const double centre = sanitize_prob(p);
    const int b = p_bucket(centre);
    const double den = pa_n_[b] + kPriorN;
    return den > 0.0 ? sanitize_prob((pa_ok_[b] + kPriorN * centre) / den) : centre;
}

void DraftPolicy::observe_probs(const float* p, int n, int accepted) {
    if (p == nullptr || n <= 0) return;
    // draft j was reached when the drafts before it held; it held when j < accepted
    const int limit = std::min(n, accepted + 1);
    for (int j = 0; j < limit; ++j) {
        const float pj = p[j];
        if (!std::isfinite(pj)) continue;
        const int b = p_bucket(pj);
        pa_ok_[b] = kCalDecay * pa_ok_[b] + (j < accepted ? 1.0 : 0.0);
        pa_n_[b] = kCalDecay * pa_n_[b] + 1.0;
    }
}

bool DraftPolicy::keep_draft(ChainState& st, int idx, float p, int cap) const {
    if (idx < 0 || idx >= kMaxT - 1) return false;
    cap = std::clamp(cap, 1, max_t_);
    CostGuess guess;
    if (idx == 0) {
        st = ChainState{};
        const double c1 = cost_ms_cached(1, guess);
        st.best_v = is_valid_ms(c1) ? 1.0 / c1 : 0.0;
    }
    const double a = draft_rate(p);
    st.q *= a;
    st.e += st.q;
    const double gain_mult = 1.0 + margin_ / 3.0;
    const int rows = idx + 2;
    if (rows <= cap) {
        const double cr = cost_ms_cached(rows, guess);
        const double v = is_valid_ms(cr) ? st.e / cr : 0.0;
        if (std::isfinite(v) && v > st.best_v * gain_mult) {
            st.best_v = v;
            st.best_rows = rows;
        }
        // a width not measured yet is tried a few times when the chain is likely to hold that far
        if (!fixed_ && cost_n_[bk_][rows] < kProbes && st.q >= 0.15) st.best_rows = rows;
    }
    st.kept = st.best_rows - 1;
    if (rows + 1 > cap) return false;                       // no row left for another draft
    // one or two more drafts, each as likely to hold as this one did, could they beat the best width so far?
    const double qa = st.q * a;
    const double e1 = st.e + qa;
    const double c1 = cost_ms_cached(rows + 1, guess);
    const double v1 = is_valid_ms(c1) ? e1 / c1 : 0.0;
    const double c2 = rows + 2 <= cap ? cost_ms_cached(rows + 2, guess) : 0.0;
    const double v2 = (rows + 2 <= cap && is_valid_ms(c2)) ? (e1 + qa * a) / c2 : 0.0;
    const double vmax = std::max(v1, v2);
    return (std::isfinite(vmax) && vmax > st.best_v * gain_mult) || (!fixed_ && cost_n_[bk_][rows + 1] < kProbes && qa >= 0.15);
}

double DraftPolicy::chain_rate(int match) const {
    // prior: a chained draft is a lookup continuing the MTP's drafts - weaker evidence than a plain match of that length
    constexpr double kChainPrior[kBuckets] = {0.45, 0.65, 0.8, 0.9};
    const int b = bucket(match);
    const double den = cok_[b] + cbad_[b] + kPriorN;
    return den > 0.0 ? sanitize_prob((cok_[b] + kPriorN * kChainPrior[b]) / den) : kChainPrior[b];
}

int DraftPolicy::chain(int t_mtp, double p_mtp, int k_avail, int match) const {
    t_mtp = std::clamp(t_mtp, 1, max_t_);
    const int max_k = std::min(k_avail, max_t_ - t_mtp);
    if (max_k <= 0) return 0;
    const int t_full = fit(t_mtp + max_k), k_full = t_full - t_mtp;
    if (k_full <= 0) return 0;
    CostGuess guess;
    const double e0 = mtp_tokens(t_mtp);
    const double c0 = cost_ms_cached(t_mtp, guess);
    const double base = is_valid_ms(c0) ? e0 / c0 : 0.0;
    const double c = chain_rate(match);
    p_mtp = sanitize_prob(p_mtp);
    double gain = 0.0, ci = 1.0, best = 0.0;
    int best_k = 0;
    const uint32_t allowed_mask = static_cast<uint32_t>(sizes_);
    for (int k = 1; k <= k_full; ++k) {
        ci *= c;
        gain += ci;
        if (!((allowed_mask >> (t_mtp + k)) & 1u)) continue;
        const double ck = cost_ms_cached(t_mtp + k, guess);
        const double r = is_valid_ms(ck) ? (e0 + p_mtp * gain) / ck : 0.0;
        if (std::isfinite(r) && r > best) { best = r; best_k = k; }
    }
    if (best_k > 0 && best > base * (1.0 + margin_)) {
        // As choose(): a profitable shorter chain must not keep a stale full size from being measured again.
        if (best_k < k_full && p_mtp * c >= 0.6 && stale(t_full)) return k_full;
        return best_k;
    }
    // as choose(): a size whose cost is only guessed is tried a few times when the continuation looks likely
    if (!fixed_ && k_full > 0 && (cost_n_[bk_][t_full] < kProbes || stale(t_full)) && p_mtp * c >= 0.6) return k_full;
    return 0;
}

void DraftPolicy::observe_chain(int t_mtp, int k, int accepted, int match, double round_ms) {
    t_mtp = std::clamp(t_mtp, 1, kMaxT);
    k = std::clamp(k, 0, kMaxT - t_mtp);
    const int t = t_mtp + k;
    accepted = std::clamp(accepted, 0, t - 1);
    const bool valid_ms = is_valid_ms(round_ms);
    if (learning_ && valid_ms) learner_.add(bk_, t, round_ms, busy_age_);
    // A chain is a real, timed verifier window, unlike a forced filler.
    if (calib_on_ && valid_ms) calib_add(bk_, t, round_ms, busy_age_);
    if (valid_ms && !fixed_) {
        round_ms = clamp_sample(t, round_ms);
        const double alpha = robust_ ? std::max(kCostAlpha, 1.0 / (cost_n_[bk_][t] + 1.0)) : kCostAlpha;   // a running mean for the first samples
        ema_step(cost_[bk_][t], cost_n_[bk_][t], alpha, round_ms);
        last_[bk_][t] = rounds_;
    }
    rounds_ += 1.0;
    // the MTP part is an ordinary MTP window as far as its own drafts go
    const int mtp_acc = std::min(accepted, t_mtp - 1);
    ema_step(mtp_tok_[t_mtp], mtp_n_[t_mtp], kTokAlpha, mtp_acc + 1.0);
    if (k <= 0 || accepted < t_mtp - 1) return;   // the chain was never reached: it says nothing about the lookup
    const int b = bucket(match), ok = accepted - (t_mtp - 1);
    const bool full_chain_accept = unified_dispatch::Spec0236Context::should_skip_rollback(
        static_cast<uint32_t>(ok), static_cast<uint32_t>(k));
    cok_[b] = kDecay * cok_[b] + ok;
    cbad_[b] = kDecay * cbad_[b] + (full_chain_accept ? 0.0 : 1.0);
}


// ---------------------------------------------------------------------------------------------------- Batch MTP Arena Safeguard (shelf 95e6ecf6)
// Uniform auto-arena margin (820 MiB base + 332 MiB runtime headroom = 1152 MiB / 1.125 GiB) and
// lazy grow-only verify-row bank sizing (grows only when active_verify_rows > allocated_rows, never shrinks).

constexpr size_t kBatchMtpAutoArenaBaseMarginBytes = 820ull * 1024ull * 1024ull;
constexpr size_t kBatchMtpAutoArenaRuntimeHeadroomBytes = 332ull * 1024ull * 1024ull;
constexpr size_t kBatchMtpAutoArenaMarginBytes =
    kBatchMtpAutoArenaBaseMarginBytes + kBatchMtpAutoArenaRuntimeHeadroomBytes;

size_t batch_mtp_auto_arena_margin_bytes() noexcept {
    return kBatchMtpAutoArenaMarginBytes;
}

bool batch_mtp_compute_auto_arena_capacity(size_t free_bytes, size_t extra_margin_bytes,
                                           size_t* out_capacity_bytes) noexcept {
    if (out_capacity_bytes == nullptr) return false;
    *out_capacity_bytes = 0u;
    if (free_bytes == 0u) return false;
    const PartialMtpConfig mtp_plan = plan_partial_mtp_for_vram(static_cast<uint64_t>(free_bytes));
    constexpr size_t kMaxSz = ~size_t{0u};
    const size_t margin = (extra_margin_bytes <= (kMaxSz - kBatchMtpAutoArenaMarginBytes))
                              ? (kBatchMtpAutoArenaMarginBytes + extra_margin_bytes)
                              : kMaxSz;
    if (extra_margin_bytes != 0u && free_bytes <= margin) return false;
    const size_t cap = (free_bytes > margin) ? (free_bytes - margin) : (free_bytes / 2u);
    if (cap == 0u || mtp_plan.hot_experts == 0u) return false;
    *out_capacity_bytes = cap;
    return true;
}

uint32_t batch_mtp_verify_bank_rows(uint32_t active_verify_rows, uint32_t allocated_rows) noexcept {
    return active_verify_rows > allocated_rows ? active_verify_rows : allocated_rows;
}

bool batch_mtp_should_grow_verify_bank(uint32_t active_verify_rows, uint32_t allocated_rows,
                                       uint32_t max_rows) noexcept {
    if (active_verify_rows == 0u || active_verify_rows > max_rows) return false;
    return active_verify_rows > allocated_rows;
}

}  // namespace strata::spec
