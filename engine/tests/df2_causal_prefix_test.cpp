// Hardware-free dependency/mutation oracle; not an AMD WMMA numerical oracle.
// Stock keeps anchor + seven masks through the whole final layer. The exact
// cut leaves all attention inputs intact, removes only unconsumed outputs,
// and retains the previous physical row through both temporal convolutions.
#include "strata/kernels/df2_causal_prefix.hpp"
#include "strata/core/dflash2_selector_layout.hpp"
#include "strata/kernels/dflash2_mask.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <utility>

using strata::kernels::df2_block_key_visible;
using strata::kernels::df2_causal_prefix;
using strata::kernels::Df2CausalPrefix;

namespace {
constexpr int R = 8, D = 32, C = 128, S = 2048, V = 32;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();
static_assert(sizeof(float) == sizeof(uint32_t));
const float poison = [] {
    const uint32_t bits = 0x7fc12345u;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}();
using Row = std::array<float, D>;
using Plane = std::array<Row, R>;
using Logits = std::array<float, V>;

#define CHECK(b) do { if (!(b)) { std::fprintf(stderr, "df2 host oracle line %d: %s\n", __LINE__, #b); std::exit(1); } } while (0)
bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
bool same(const Row& a, const Row& b) {
    return std::equal(a.begin(), a.end(), b.begin(), [](float x, float y) { return same(x, y); });
}

struct Inputs {
    int anchor, window;
    bool causal;
    std::array<int64_t, S> tag{};
    Plane values{}, query{};
    uint32_t seed;
    Inputs(int a, int w, bool c, uint32_t z) : anchor(a), window(w), causal(c), seed(z) {
        const auto base = int64_t{23} << 32;
        for (int j = std::max(0, anchor - window); j < anchor; ++j)
            tag[j % S] = ((j % 11 == 0 ? base - (int64_t{1} << 32) : base) | j);
        for (auto* plane : {&values, &query}) for (auto& row : *plane) for (auto& x : row) {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            x = float(int(seed & 63u) - 32) / 32.0f;
        }
    }
};

enum class Fault { None, DropKvs, SliceAnchor, RebaseFinal, SkipOutput };

// Replay separate softmax partials and the ordered chunk merge. Computed
// values are synthetic; once a score is masked, its positive-zero weight
// still multiplies the original value as in the device PV operation.
Row attention(const Inputs& x, int row, int key_rows) {
    struct Part { Row sum{}; float m = neg_inf, count = 0.0f; };
    std::array<Part, 17> parts{};
    const int lo = std::max(0, x.anchor - (x.window - 1)), ctx = x.anchor - lo;
    const int n = ctx + key_rows;
    for (int chunk = 0; chunk * C < n; ++chunk) {
        auto& part = parts[chunk];
        const auto score = [&](int k) {
            if (k >= n) return neg_inf;
            const int pos = lo + k;
            if (k < ctx && (pos <= x.anchor + row - x.window ||
                x.tag[pos % S] != ((int64_t{23} << 32) | pos))) return neg_inf;
            if (k >= ctx && !df2_block_key_visible(x.causal, row, k - ctx)) return neg_inf;
            const int key = k < ctx ? pos : k - ctx;
            return std::fma(x.query[row][key & (D - 1)], float((key & 7) - 3) * 0.25f, row * 0.125f);
        };
        for (int i = 0; i < C; ++i) part.m = std::fmax(part.m, score(chunk * C + i));
        for (int i = 0; i < C; ++i) {
            const int k = chunk * C + i;
            const float s = score(k), p = s == neg_inf ? 0.0f : std::exp(s - part.m);
            part.count += p;
            for (int d = 0; d < D; ++d) {
                const float v = k >= n ? 0.0f : k < ctx ? std::ldexp(float(((lo+k+d) % 31) - 15), -4)
                                                       : x.values[k-ctx][d];
                part.sum[d] = std::fma(p, v, part.sum[d]);
            }
        }
    }
    float cm = neg_inf;
    for (const auto& p : parts) cm = std::fmax(cm, p.m);
    float denom = 0.0f;
    Row out{};
    for (const auto& p : parts) if (p.m != neg_inf) {
        const float w = std::exp(p.m - cm);
        denom += p.count * w;
        for (int d = 0; d < D; ++d) out[d] = std::fma(p.sum[d], w, out[d]);
    }
    for (auto& v : out) v = denom > 0.0f ? v / denom : 0.0f;
    return out;
}

Row q8(const Row& src) {
    float absmax = 0;
    for (float x : src) absmax = std::fmax(absmax, std::fabs(x));
    Row out = src;
    for (float& v : out) {
        // Preserve nonfinite values as dependency witnesses, rather than
        // guessing the accelerator's float-to-int sentinel behavior.
        if (std::isfinite(v) && std::isfinite(absmax))
            v = absmax == 0 ? 0.0f : std::nearbyint(v * (127.0f / absmax)) * (absmax / 127.0f);
    }
    return out;
}

Row conv_norm(const Plane& x, int b, int begin, const Row& residual) {
    Row out{};
    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        float f = std::fma(0.75f, x[b][d], 0.0f);
        if (b > begin) f = std::fma(float((d % 3) + 1) / 8.0f, x[b-1][d], f);
        out[d] = f + residual[d];
        sum = std::fma(out[d], out[d], sum);
    }
    const float norm = 1.0f / std::sqrt(sum / D + 1.0e-6f);
    for (float& v : out) v *= norm;
    return out;
}

struct Result {
    Plane merged{}, final{};
    std::array<Logits, R-1> unary{};
    std::array<float, R-1> probability{};
    std::array<int, R-1> picks{};
};

Result run(const Inputs& x, Df2CausalPrefix slice, int drafts, Fault fault = Fault::None) {
    Result out;
    for (auto* p : {&out.merged, &out.final}) for (auto& r : *p) r.fill(poison);
    Plane proj = out.merged, mlp = out.merged;
    const int n = slice.active_rows;
    for (int b = 0; b < n; ++b) {
        out.merged[b] = q8(attention(x, b, fault == Fault::DropKvs ? n : R));
        for (int d = 0; d < D; ++d) proj[b][d] = std::fma(0.5f, out.merged[b][d], out.merged[b][d ^ 1]);
    }
    if (fault == Fault::SliceAnchor) proj[0].fill(0.f);
    for (int b = 0; b < n; ++b) {
        const auto h = q8(conv_norm(proj, b, 0, x.query[b]));
        for (int d = 0; d < D; ++d) {
            const float g = h[d];
            mlp[b][d] = h[d ^ 3] * g / (1.f + std::exp(-g));
        }
    }
    // Skip storing the anchor's final norm, NOT its earlier projection
    // or MLP row. Keep the absolute b in the causal tap address.
    for (int b = slice.final_begin; b < n; ++b) {
        if (fault == Fault::SkipOutput && b == 1) continue;
        const int begin = fault == Fault::RebaseFinal ? slice.final_begin : 0;
        out.final[b] = conv_norm(mlp, b, begin, x.values[b]);
    }
    int prev = 11;
    for (int b = 1; b <= drafts; ++b) {
        const auto h = q8(out.final[b]);
        auto& unary = out.unary[b-1];
        for (int t = 0; t < V; ++t) unary[t] = std::fma(h[(t >> 1) & 31], 0.5f, h[(t >> 1) ^ 7]);
        std::array<int, V> ids{};
        std::iota(ids.begin(), ids.end(), 0);
        // Keep equal logits in original token order and order NaNs last.
        const auto finite_score = [](float v) { return std::isnan(v) ? neg_inf : v; };
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int z) { return finite_score(unary[a]) > finite_score(unary[z]); });
        float best = neg_inf, z = 0.0f;
        int pick = ids[0];
        std::array<float, 16> score{};
        for (int i = 0; i < 16; ++i) {
            score[i] = finite_score(unary[ids[i]] + std::ldexp(float((ids[i] ^ prev) & 15), -5));
            if (score[i] > best) { best = score[i]; pick = ids[i]; }
        }
        for (float v : score) z += (v == neg_inf ? 0.0f : std::exp(v - best));
        out.picks[b-1] = prev = pick;
        out.probability[b-1] = z > 0 ? 1.f / z : 0.f;
    }
    return out;
}

bool compare(const Result& control, const Result& candidate, int drafts) {
    for (int b = 1; b <= drafts; ++b)
        if (!same(control.final[b], candidate.final[b]) ||
            !same(control.unary[b-1], candidate.unary[b-1]) || control.picks[b-1] != candidate.picks[b-1] ||
            !same(control.probability[b-1], candidate.probability[b-1])) return false;
    return true;
}
}

int main() {
    // The selector dispatch uses one storage layout for both codebooks.
    using strata::core::dflash2_selector_codebooks_compatible;
    for (const auto pred : {"bf16", "q4_0", "q8_0", "f32", "Q4_0", ""})
        for (const auto succ : {"bf16", "q4_0", "q8_0", "f32", "Q4_0", ""})
            CHECK(dflash2_selector_codebooks_compatible(pred, succ) ==
                  ((std::string_view(pred) == "bf16" || std::string_view(pred) == "q4_0") &&
                   std::string_view(pred) == succ));
    // Each physical attention query tile holds 16 query/head pairs:
    // exactly four anchor/mask rows. HalfQueries keeps wave 0 and 1
    // (both 16-key S tiles and both 64-dimension output halves).
    // Verify active prefix merge addresses against the stock flat grid,
    // including the last of 17 partial chunks and a lane at every edge.
    for (int drafts = 1; drafts <= 6; ++drafts) {
        const auto p = df2_causal_prefix(true, true, true, 2048, drafts);
        const int nq = p.active_rows * 4, phys_q_s = nq <= 16 ? 16 : 32;
        CHECK(nq <= phys_q_s);
        std::array<std::array<int, 32>, 32> writes{};
        for (int wave = 0; wave < phys_q_s / 8; ++wave) for (int lane = 0; lane < 32; ++lane)
            for (int cell = 0; cell < 8; ++cell)
                ++writes[(wave / 2) * 16 + 2 * cell + lane / 16][(wave % 2) * 16 + lane % 16];
        for (int row = 0; row < phys_q_s; ++row)
            for (int col = 0; col < 32; ++col) CHECK(writes[row][col] == 1);
        for (int groups : {1, 4, 8}) for (int g = 0; g < groups; ++g) for (int q = 0; q < nq; ++q) {
            const int flat = 32*g + q;
            const auto old_offset = (16*groups*32 + (flat >> 5)*32 + (flat & 31)) * 130;
            const auto new_offset = (16*groups*32 + g*32 + q) * 130;
            CHECK(old_offset == new_offset);
        }
    }
    for (int bits = 0; bits < 8; ++bits) for (int width : {0, 2047, 2048, 2049, 2560}) for (int d = -1; d <= 9; ++d) {
        const auto p = df2_causal_prefix(bits & 1, bits & 2, bits & 4, width, d);
        const bool candidate = bits == 7 && width == 2048 && 1 <= d && d <= 6;
        CHECK(p.active_rows == (candidate ? d+1 : R) && p.final_begin == (candidate ? 1 : 0));
        CHECK(p.final_rows() == (candidate ? d : R));
    }
    unsigned cases = 0;
    for (int anchor : {0, 1, 31, 32, 120, 121, 127, 128, 129, 2047, 2050, 4096}) {
        for (int window : {33, 129, S}) for (int drafts = 1; drafts <= 6; ++drafts) {
            const Inputs x(anchor, window, true, uint32_t(117 + anchor + drafts * 4099));
            const auto plan = df2_causal_prefix(true, true, true, 2048, drafts);
            const auto base = run(x, {}, drafts);
            const auto trial = run(x, plan, drafts);
            CHECK(compare(base, trial, drafts));
            CHECK(same(trial.final[0][0], poison));
            for (int r = 0; r <= drafts; ++r) CHECK(same(base.merged[r], trial.merged[r]));
            for (int r = drafts + 1; r < R; ++r) for (float v : trial.final[r]) CHECK(same(v, poison));
            ++cases;
        }
    }
    const auto trial = df2_causal_prefix(true, true, true, 2048, 1);
    const Inputs causal(127, S, true, 199);
    const auto base = run(causal, {}, 1);
    for (Fault mutation : {Fault::SliceAnchor, Fault::RebaseFinal, Fault::SkipOutput})
        CHECK(!compare(base, run(causal, trial, 1, mutation), 1));
    // Masking future scores is insufficient: padded P*V can still
    // see an exceptional value within the live attention chunk.
    // FINITE FP32 overflow to binary16 Inf creates the same negative.
    const auto overflow = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(65536.0f));
    CHECK(std::isinf(overflow));
    for (float tail : {poison, overflow, neg_inf}) {
        auto x = causal;
        x.anchor = 120;
        // Context length 120+8 is exactly one chunk; retain P*V's
        // zero-weight tail in the live chunk for the counterexample.
        x.values[7][5] = tail;
        const auto stock = run(x, {}, 1);
        CHECK(std::isnan(stock.merged[1][5]));
        CHECK(compare(stock, run(x, trial, 1), 1));
        CHECK(!compare(stock, run(x, trial, 1, Fault::DropKvs), 1));
        CHECK(std::isfinite(run(x, trial, 1, Fault::DropKvs).merged[1][5]));
    }
    const Inputs bidirectional(120, S, false, 199);
    CHECK(!compare(run(bidirectional, {}, 1), run(bidirectional, trial, 1, Fault::DropKvs), 1));
    std::printf("DF2 causal final-prefix oracle: %u bitwise differentials, 440 admissions, 7 negative counterexamples\n", cases);
}
