// Hardware-free indexing/recurrence oracle. This does not validate a
// device compiler's exp approximation, shuffle or barrier implementation.
#include "strata/kernels/gdn_rolling_layout.hpp"
#include "strata/kernels/gdn_conv_fusion.hpp"
#include "strata/kernels/gdn_commit_log.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/prefill/gdn_gram.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace {
using strata::kernels::gdn_rolling::locate;
using Column = std::array<float, 128>;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

// The native prompt scan uses interleaved heads (vh % HK), not the
// separate q4lite mixer's adjacent pairing. Check every writer, including
// partial 16-row tiles, against that consumer rather than the producer.
void check_prefill_gram() {
    using namespace strata::prefill;
    // Combining HalfV/direct stores requires the full packed-factor scan and shared RMS.
    for (int mask = 0; mask < 16; ++mask) {
        const auto mode = [mask](int i) { return mask & (1<<i) ? GdnOnceRoute::once : GdnOnceRoute::control; };
        for (const char* flag : {"1", "0", "01", ""}) {
            auto actual = gdn_compact_scan_route(flag, true, false, false, 2048, 16, 32,
                                                 mode(0), mode(1), mode(2), mode(3));
            const auto expect = mask != 15 ? GdnOnceRoute::other : gdn_once_route(flag, true, false, false, 2048, 16, 32);
            CHECK(actual == expect);
        }
    }
    // The FP32 path must not steal a serial, fused, non-Swift or
    // short call. An ineligible control may not emit a positive receipt.
    for (int bits = 0; bits < 32; ++bits) {
        for (const char* opt : {"0", "1", "01", "1 ", ""}) {
            const auto route = gdn_fp32_route(opt, bits&1, bits&2, bits&4 ? 1 : 0, 8192,
                                               bits&8 ? 8 : 16, bits&16 ? 64 : 32);
            CHECK(route == (bits != 1 ? GdnOnceRoute::other :
                *opt == '0' && !opt[1] ? GdnOnceRoute::control :
                *opt == '1' && !opt[1] ? GdnOnceRoute::once : GdnOnceRoute::other));
        }
    }
    CHECK(gdn_fp32_route(nullptr, true, false, 0, 4096, 16, 32) == GdnOnceRoute::other);
    CHECK(gdn_fp32_route("1", true, false, 0, 2047, 16, 32) == GdnOnceRoute::other);
    // Synthetic addresses only; test exact-end adjacency, all 26 pairs
    // involving writes, partial overlap and read-only sharing.
    {
        float* ptr[9];
        const auto valid = [&] {
            return gdn_fp32_disjoint(2048, ptr[0], ptr[4], ptr[5], ptr[1],
                                     {ptr[6], ptr[7], ptr[8], ptr[2], ptr[3]});
        };
        for (int i = 0; i < 9; ++i) ptr[i] = reinterpret_cast<float*>(uintptr_t(i+1) << 27);
        CHECK(valid());
        for (int i = 0; i < 9; ++i) {
            auto saved = ptr[i];
            ptr[i] = nullptr;
            CHECK(!valid());
            ptr[i] = reinterpret_cast<float*>(UINTPTR_MAX - 3);
            CHECK(!valid());
            for (int j = 0; j < i && j < 4; ++j) {
                ptr[i] = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(ptr[j]) + 4);
                CHECK(!valid());
            }
            ptr[i] = saved;
        }
        ptr[8] = ptr[7];
        ptr[2] = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(ptr[1]) + 2048*8192*4);
        CHECK(valid());
    }
    // Full and partial native H16 and FP32 tiles. Visit in reverse to expose any dependency
    // on the last CTA publishing history after the first has consumed it.
    CHECK(gdn_bundle_route("1", true, false, false, 2048, 16, 32) == GdnOnceRoute::once);
    CHECK(gdn_bundle_route("0", true, false, false, 8192, 16, 32) == GdnOnceRoute::control);
    std::vector<int> sizes{8191, 8192, 32767, 32768};
    for (int t = 2048; t <= 2112; ++t) sizes.push_back(t);
    for (int T : sizes) {
        CHECK(gdn_bundle_route("1", true, false, false, T, 16, 32) == GdnOnceRoute::once);
        CHECK(gdn_fp32_route("1", true, false, 0, T, 16, 32) == GdnOnceRoute::once);
        std::vector<int> gates(T * 32), history(8192);
        for (int tile = (T - 1) / 64; tile >= 0; --tile)
            for (int block = 0; block < 64; ++block) for (int lane = 0; lane < 128; ++lane) {
                const int c = block * 128 + lane;
                const auto i = gdn_bundle_gate(tile, block, lane, T);
                if (i >= 0) {
                    CHECK(i < T * 32 && i / 32 / 64 == tile);
                    ++gates[i];
                }
                if (gdn_bundle_history_owner(tile)) {
                    CHECK(tile == 0);
                    ++history[c];
                    for (int j = 0; j < 3; ++j)
                        CHECK(gdn_bundle_tail(T, c, j) == int64_t(T - 3 + j) * 8192 + c);
                }
            }
        // Clamped dummy inputs never become a real tap. Count every
        // live output once and replay all three halo inputs for each.
        int published = 0;
        for (int t0 = 0; t0 < T; t0 += 64) {
            int a = t0-3, b = t0-2, c = t0-1;
            for (int tb = t0; tb < t0+64 && tb < T; tb += 16) {
                for (int j = 0; j < 16; ++j) {
                    int x = int(gdn_bundle_row(tb+j, T));
                    CHECK(x >= 0 && x < T);
                    if (tb+j < T) {
                        CHECK(x == published && a == x-3 && b == x-2 && c == x-1);
                        ++published;
                    }
                    a = b; b = c; c = x;
                }
            }
        }
        CHECK(published == T);
        for (int n : gates) CHECK(n == 1);
        for (int n : history) CHECK(n == 1);
    }
    // No intermediate gates disappear unless the downstream scan reads
    // packed factors. A requested convolution bundle keeps only history.
    for (unsigned bits = 0; bits < 8; ++bits) {
        auto mode = [bits](unsigned n) { return bits & (1u << n) ? GdnOnceRoute::once : GdnOnceRoute::control; };
        const auto admitted = gdn_gram_gate_route("1", true, false, false, 8191, 16, 32,
                                                   mode(0), mode(1), mode(2));
        CHECK((admitted == GdnOnceRoute::once) == (bits == 7));
    }
    CHECK(gdn_gram_gate_route("1", false, false, false, 8191, 16, 32,
                              GdnOnceRoute::once, GdnOnceRoute::once, GdnOnceRoute::once) == GdnOnceRoute::other);
    // A factor can occupy only a wholly dead +0 word in the
    // strict upper P triangle. Cross-validate all factor addresses
    // and restore the logical positive zero image.
    uint32_t tile[256], padded[256];
    for (unsigned word = 0; word < 256; ++word)
        tile[word] = 0x87654321u & gdn_causal_p_mask(word);
    for (auto& word : padded) word = 0x87654321u;
    int owners[256]{};
    for (int plane = 0; plane < 3; ++plane)
        for (int lane = 0; lane < 16; ++lane) {
            const auto i = gdn_factor_slot(plane, lane);
            CHECK(i >= 128 && i < 256 && gdn_causal_p_mask(i) == 0);
            CHECK(++owners[i] == 1);
            padded[i] = 0xf0 | (plane << 8) | (lane << 16);
        }
    for (unsigned words = 0; words < 256; ++words)
        CHECK((padded[words] & gdn_causal_p_mask(words)) == tile[words]);
    for (int plane = 0; plane < 3; ++plane)
        for (int lane = 0; lane < 16; ++lane)
            CHECK(padded[gdn_factor_slot(plane, lane)] ==
                  (0xf0u | (unsigned(plane) << 8) | (unsigned(lane) << 16)));
    auto pick = [](const char* mode, bool gfx = true, bool swizzle = false, bool split = false,
                   int64_t rows = 2048, int hk = 16, int hv = 32) {
        return gdn_gram_route(mode, gfx, swizzle, split, rows, hk, hv);
    };
    CHECK(pick(nullptr) == GdnGramRoute::other);
    for (auto invalid : {"", "01", "-1", "10", "1 ", "true"}) CHECK(pick(invalid) == GdnGramRoute::other);
    CHECK(pick("0") == GdnGramRoute::control);
    CHECK(pick("1") == GdnGramRoute::once);
    for (auto mode : {"0", "1"}) {
        CHECK(pick(mode, false) == GdnGramRoute::other);
        CHECK(pick(mode, true, true) == GdnGramRoute::other);
        CHECK(pick(mode, true, false, true) == GdnGramRoute::other);
        CHECK(pick(mode, true, false, false, 2047) == GdnGramRoute::other);
        CHECK(pick(mode, true, false, false, 8192, 16, 48) == GdnGramRoute::other);
        CHECK(pick(mode, true, false, false, 8192, 8, 16) == GdnGramRoute::other);
    }
    // Distinct input tags expose a wrong key or a crossed half-wave.
    // Model the two DPP rows and each WMMA cell owner, including all tails;
    // actual WMMA/exp/FP16 results are checked separately on device.
    for (int tail = 1; tail <= 16; ++tail) {
        int seen[32] = {};
        for (int bx = 0; bx < 8; ++bx) for (int w = 0; w < 2; ++w) {
            const int qh = gdn_gram_key(bx, w);
            CHECK(qh >= 0 && qh < 16);
            auto tag = [=](int t, int h) { return t < tail ? 32 * t + h + 1 : 0; };
            int sg[32], sa[2][16][16] = {};
            for (int l = 0; l < 32; ++l) {
                const int vh = gdn_gram_value(qh, l >> 4);
                CHECK(vh >= 0 && vh < 32 && qh == vh % 16);
                if ((l & 15) == 0) ++seen[vh];
                sg[l] = tag(l & 15, vh);
            }
            for (int offset = 1; offset < 16; offset *= 2)
                for (int l = 31; l >= 0; --l) if ((l & 15) >= offset) sg[l] += sg[l - offset];
            for (int l = 0; l < 32; ++l) for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + (l >> 4), c = l & 15;
                const int gram = tag(t, qh) * tag(c, qh);
                for (int p = 0; p < 2; ++p) sa[p][t][c] = gram + sg[p * 16 + t];
            }
            for (int p = 0; p < 2; ++p) {
                const int vh = gdn_gram_value(qh, p);
                int prefix = 0;
                for (int t = 0; t < 16; ++t) {
                    prefix += tag(t, vh);
                    for (int c = 0; c < 16; ++c)
                        CHECK(sa[p][t][c] == tag(t, vh % 16) * tag(c, vh % 16) + prefix);
                }
            }
        }
        for (int n : seen) CHECK(n == 1);
    }
}

// Compare the single-writer decay pair with the old column-wise
// computation. Keep the gate scan on its 16-lane DPP tree, including the
// zero-padded tail: its lane 15 need not equal the last *live* prefix.
void check_prefill_decay() {
    using namespace strata::prefill;
    int changed_tail = 0;
    for (int tail = 1; tail <= 16; ++tail) for (int seed = 0; seed < 64; ++seed) {
        float g[16] = {};
        for (int l = 0; l < tail; ++l)
            g[l] = seed == 0 ? -0.f : seed == 1 ? -96.f :
                   -float((seed * 3181 + l * 547) % 1731) / float(l % 3 ? 877 : 243);
        for (int k = 1; k < 16; k *= 2)
            for (int l = 15; l >= 0; --l) g[l] += l < k ? 0.f : g[l - k];
        float eg[16], ed[16];
        int calls = 0;
        for (int l = 0; l < 16; ++l)
            gdn_scan_decay(eg[l], ed[l], g[l], g[15], [&](float x) { ++calls; return std::exp(x); });
        CHECK(calls == 32);
        changed_tail += eg[15] != eg[tail - 1];
        for (int lane = 0; lane < 32; ++lane) {
            const float last = std::exp(g[15]);
            CHECK(!std::memcmp(&last, &eg[15], sizeof(float)));
            for (int v = 0; v < 8; ++v) {
                const int t = 2 * v + (lane >> 4);
                const float prefix = std::exp(g[t]), suffix = std::exp(g[15] - g[t]);
                CHECK(!std::memcmp(&prefix, &eg[t], sizeof(float)));
                CHECK(!std::memcmp(&suffix, &ed[t], sizeof(float)));
            }
        }
    }
    CHECK(changed_tail > 0);
}

// Each 8-lane cluster solves eight rows. Its DPP8 broadcasts must
// preserve the even/odd accumulator ownership and the original ordered
// eight-wave sum, including partial tiles with padded rows.
void check_prefill_rms() {
    using namespace strata::prefill;
    for (int seed = 0; seed < 64; ++seed) {
        float sn[16][8], tiled[128], scale[32];
        for (int w = 0; w < 8; ++w) for (int t = 0; t < 16; ++t) {
            sn[t][w] = seed == 0 ? 0.0f : seed == 1 ? (w == 0 ? 16777216.f : 1.f)
                         : float((seed * 107 + w * 155 + t * 47) % 585) / float(71 + t);
            tiled[gdn_rms_offset(w, t)] = sn[t][w];
        }
        auto rs = [](float s) { return 1.f / std::sqrt(std::fma(s, 1.f / 128, 1e-6f)); };
        for (int lane = 0; lane < 32; ++lane) {
            const int t = gdn_rms_owner(lane);
            CHECK(0 <= t && t < 16);
            float s = tiled[t];
            for (int w = 1; w < 8; ++w) s += tiled[gdn_rms_offset(w, t)];
            scale[lane] = rs(s);
        }
        for (int lane = 0; lane < 32; ++lane) for (int v = 0; v < 8; ++v) {
            const auto& q = sn[2 * v + (lane >> 4)];
            const float ref = rs(q[0] + q[1] + q[2] + q[3] + q[4] + q[5] + q[6] + q[7]);
            const unsigned peer = (gdn_rms_broadcast(v) >> (3 * (lane & 7))) & 7u;
            const float got = scale[(lane & ~7) | peer];
            CHECK(!std::memcmp(&ref, &got, sizeof(float)));
        }
    }
}

// The H16 convolution uses one ordered four-wave sum per row.
void check_prefill_conv_norm() {
    using namespace strata::prefill;
    int reassociation_changes = 0;
    for (int tail = 1; tail <= 16; ++tail) for (int seed = 0; seed < 64; ++seed) {
        std::array<std::array<float, 4>, 16> part{};
        for (int r = 0; r < tail; ++r) for (int w = 0; w < 4; ++w)
            part[r][w] = seed == 0 ? (w == 0 ? 16777216.f : 1.f) :
                         seed == 1 ? std::numeric_limits<float>::denorm_min() * (r + w) :
                         seed == 2 ? -0.0f : float((seed * 107 + r * 41 + w * 509) % 85477) / float(821 + r);
        float inv[16];
        int rsq_count = 0;
        auto rsq = [](float q) { return 1.f / std::sqrt(q); };
        for (int lane = 0; lane < 16; ++lane)
            inv[lane] = gdn_conv_norm_factor(part[lane].data(), 1e-6f, [&](float q) { ++rsq_count; return rsq(q); });
        CHECK(rsq_count == 16);
        for (int r = 0; r < 16; ++r) {
            const auto& p = part[r];
            const float expected = rsq(p[0] + p[1] + p[2] + p[3] + 1e-6f);
            const float wrong = rsq((p[0] + p[1]) + (p[2] + p[3]) + 1e-6f);
            CHECK(!std::memcmp(&expected, &inv[r], sizeof(float)));
            reassociation_changes += std::memcmp(&expected, &wrong, sizeof(float)) != 0;
        }
    }
    CHECK(reassociation_changes > 0);
}

// A Wave32 owns eight output rows per lane. Simulate both the old
// transposed LDS consumer and the new direct ownership, all tail lengths
// and padded strides. A wrong parity must not pass on duplicate data.
void check_prefill_direct_out() {
    using namespace strata::prefill;
    constexpr int s = 128, ld = s + 8;
    for (int keep = 1; keep <= 16; ++keep) {
        float o[16][s], z[16][s];
        for (int t = 0; t < 16; ++t) for (int c = 0; c < s; ++c) {
            o[t][c] = (float((t * 7 + c) % 17) - 8.f) * 0.0625f;
            z[t][c] = (float((t * 11 + c) % 41) - 20.f) * 0.15625f;
        }
        float a[16][ld], b[16][ld];
        std::memset(a, 0x5a, sizeof(a)); std::memset(b, 0x5a, sizeof(b));
        auto value = [&](int t, int c) { return o[t][c] * (1.f / (1.f + std::exp(-z[t][c]))); };
        int wrote[16][s] = {};
        for (int th = 0; th < 256; ++th) {
            const int t = th >> 4, c = (th & 15) * 8;
            if (t < keep) for (int v = 0; v < 8; ++v) a[t][c + v] = value(t, c + v);
            for (int v = 0; v < 8; ++v) {
                const int row = gdn_out_row(th, v), col = gdn_out_col(th);
                CHECK(0 <= row && row < 16 && 0 <= col && col < s);
                if (row < keep) { b[row][col] = value(row, col); ++wrote[row][col]; }
            }
        }
        for (int t = 0; t < 16; ++t) for (int c = 0; c < s; ++c) CHECK(wrote[t][c] == (t < keep));
        CHECK(!std::memcmp(a, b, sizeof(a)));
    }
}

// Each raw P dword contains two FP16 cells from a single row. Check
// all 256 words of T/P with distinct payloads on live and poisoned
// cells; this must not touch T or provide old scratch to the MMA.
void check_prefill_causal_p() {
    using namespace strata::prefill;
    int zero = 0, partial = 0, full = 0;
    for (int word = 0; word < 256; ++word) {
        const int pm = word - 128, row = pm / 8, c = 2 * (pm & 7);
        for (uint32_t bits : {0x55aa7c01u, 0x80008000u, 0x7e01fc00u, 0x12344567u}) {
            const uint32_t expected = pm < 0 ? bits : c < row ? bits : c == row ? bits & 0xffffu : 0u;
            const uint32_t mask = gdn_causal_p_mask(word);
            CHECK((bits & mask) == expected);
        }
        if (pm >= 0) {
            const uint32_t mask = gdn_causal_p_mask(word);
            zero += mask == 0; partial += mask == 0xffffu; full += mask == 0xffffffffu;
        }
    }
    CHECK(zero == 56 && partial == 8 && full == 64);
}

void check_guard() {
    using namespace strata::kernels::gdn_rolling;
    constexpr int hv = 2, c = 512, rows = 4, layers = 3;
    constexpr int state = hv * 128 * 128, stride = state + 3 * c;
    constexpr int hs = rows * c, gb = rows * hv;
    std::vector<float> out(stride * layers), qkv(hs * layers), h(hs * layers), gate(gb * layers), beta(gb * layers);
    int32_t keep = 0;
    auto ok = [&](int64_t ss, int64_t conv, int64_t qs, const float* q, const float* input, const float* g,
                  const float* b, const int32_t* count) {
        return can_fuse(out.data(), ss, conv, q, qs, input, hs, g, b, gb, c, 1, hv, rows, layers, count);
    };
    CHECK(ok(stride, state, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride - 1, state, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state - 1, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs - 1, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, INT64_MAX, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(INT64_MAX, INT64_MAX - 1, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs, nullptr, h.data(), gate.data(), beta.data(), &keep));
    // A one-word overlap with the very last layer still forbids fusion.
    const float* tail = &out.back();
    CHECK(!ok(stride, state, hs, tail, h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), tail, gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), h.data(), tail, beta.data(), &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), h.data(), gate.data(), tail, &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), h.data(), gate.data(), beta.data(), reinterpret_cast<const int32_t*>(tail)));
    for (int width : {c - 1, c, 512 * hv, 512 * hv + 1}) {
        constexpr int max_c = 512 * hv + 1;
        std::vector<float> padded(state + 3 * max_c), a(rows * max_c), b(rows * max_c);
        CHECK(can_fuse(padded.data(), padded.size(), state, a.data(), a.size(), b.data(), b.size(),
                       gate.data(), beta.data(), gb, width, 1, hv, rows, 1, &keep) == (width >= c && width <= 512 * hv));
    }
}

void check_history(int hv, int c) {
    using namespace strata::kernels::gdn_rolling;
    std::vector<float> qkv(16 * c), initial(3 * c + 11);
    for (int i = 0; i < 16 * c; ++i) qkv[i] = float(i + 1);
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = -float(i + 1);
    for (int n = 0; n <= 16; ++n) {
        auto hist = initial;
        std::vector<int> writes(c);
        for (int head = 0; head < hv; ++head) for (int block = 0; block < 4; ++block)
            for (int rg = 0; rg < 4; ++rg) for (int lane = 0; lane < 32; ++lane) {
                const auto ch = channel(head, block, rg, lane);
                if (ch < size_t(c)) ++writes[ch];
                append_history(hist.data(), qkv.data(), c, ch, n);
            }
        for (int i = 0; i < c; ++i) {
            CHECK(writes[i] == 1);
            float a = initial[3 * i], b = initial[3 * i + 1], d = initial[3 * i + 2];
            for (int t = 0; t < n; ++t) { a = b; b = d; d = qkv[t * c + i]; }
            CHECK(hist[3 * i] == a && hist[3 * i + 1] == b && hist[3 * i + 2] == d);
        }
        for (size_t j = 3 * c; j < hist.size(); ++j) CHECK(hist[j] == initial[j]);
    }
}

void reference(Column& s, const float* k, float v, float g, float beta) {
    float sum[4]{};
    for (int i = 0; i < 128; ++i) sum[i/32] = std::fma(s[i], k[i], sum[i/32]);
    const float delta = (v - g * (sum[0] + sum[1] + sum[2] + sum[3])) * beta;
    for (int i = 0; i < 128; ++i) s[i] = std::fma(g, s[i], k[i] * delta);
}

// Group A records [0, first) but never publishes state.  Group B starts
// at the same state, rebuilds that prefix from the log and runs the tail
// normally.  Poison every unused log word: confusing a group, head, row,
// or column must affect the value rather than happen to read another zero.
int check_verifier_replay() {
    namespace log = strata::kernels::gdn_commit_log;
    constexpr int hk = 16, hv = 32, rows = 16, c = 128 * (2 * hk + hv);
    std::vector<float> h(rows * c);
    for (int i = 0; i < int(h.size()); ++i) h[i] = float((i * 59 + 17) % 127 - 63) / 512;
    std::vector<float> record(rows * log::stride(hv), NAN);
    int cases = 0;
    for (int t = 1; t <= rows; ++t) {
        const int first = (t + 1) / 2;
        CHECK(log::prefix_rows(true, 2, t) == (t == 1 ? 0 : first));
        CHECK(!log::prefix_rows(false, 2, t));
        CHECK(!log::prefix_rows(true, 1, t));
        CHECK(!log::prefix_rows(true, 3, t));
        if (t < 2) continue;
        for (int head : {0, 1, 15, 16, 31}) for (int col : {0, 31, 32, 63, 64, 95, 96, 127}) {
            const int qh = STRATA_GDN_QH(head, hk, hv);
            Column base{}, control{}, got{};
            for (int r = 0; r < 128; ++r) base[r] = float((r + col + head) % 117 - 61) / 256;
            control = got = base;
            std::fill(record.begin(), record.end(), NAN);
            for (int j = 0; j < t; ++j) {
                const float* k = h.data() + j * c + (hk + qh) * 128;
                const float v = h[j * c + (2 * hk + head) * 128 + col];
                const float decay = std::exp(-0.03125f * (1 + j)), b = float(j + 2) / 23;
                if (j < first) {
                    float dot[4]{};
                    for (int r = 0; r < 128; ++r) dot[r / 32] = std::fma(control[r], k[r], dot[r / 32]);
                    const float d = (v - decay * (dot[0] + dot[1] + dot[2] + dot[3])) * b;
                    // Independent packed layout (not the reader's helpers).
                    record[j * hv * 129 + head * 128 + col] = d;
                    record[j * hv * 129 + hv * 128 + head] = decay;
                    for (int rg = 0; rg < 4; ++rg) {
                        const auto src = log::prefix_words(j, c, hk, hv, head, qh, rg, col);
                        for (int lane = 0; lane < 32; ++lane) {
                            auto& x = got[rg * 32 + lane];
                            x = log::apply(x, record[src.decay], h[src.key + lane], record[src.delta]);
                        }
                    }
                } else {
                    reference(got, k, v, decay, b);
                }
                reference(control, k, v, decay, b);
                CHECK(std::memcmp(got.data(), control.data(), sizeof(got)) == 0);
                ++cases;
            }
        }
    }
    return cases;
}

// Verify writes factors, not state. Test invalidated windows, each
// prefix, and then another window produced from the committed result.
int check_recorded_factors() {
    namespace factors = strata::kernels::gdn_commit_log;
    constexpr int hv = 4, rows = 16, head = 2, col = 31;
    std::array<Column, rows> keys;
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < 128; ++i) keys[t][i] = float((t * 137 + i * 117) % 919 - 459) / 256;
    std::vector<float> log(2 * rows * factors::stride(hv));
    Column initial{};
    for (int i = 0; i < 128; ++i) initial[i] = float(i - 62) / 4096;
    int cases = 0;
    for (int win : {1, 2, 3, 5, 8, 12, 16}) {
        auto verify = initial;
        std::array<Column, rows + 1> control{};
        control[0] = initial;
        for (int t = 0; t < win; ++t) {
            const float g = std::exp(-0.137f * (t + 1)), b = 0.021f * (t + 3), v = 0.23f * (t - 5);
            float sum[4]{};
            for (int i = 0; i < 128; ++i) sum[i / 32] = std::fma(verify[i], keys[t][i], sum[i / 32]);
            const float d = (v - g * (sum[0] + sum[1] + sum[2] + sum[3])) * b;
            log[factors::delta_word(t, hv, head, col)] = d;
            log[factors::decay_word(t, hv, head)] = g;
            for (int i = 0; i < 128; ++i) verify[i] = factors::apply(verify[i], g, keys[t][i], d);
            control[t + 1] = control[t];
            reference(control[t + 1], keys[t].data(), v, g, b);
            CHECK(std::memcmp(control[t + 1].data(), verify.data(), sizeof(verify)) == 0);
        }
        std::array<int, rows> emitted{};
        for (int t = 0; t < win; ++t) emitted[t] = 100 + t;
        for (int matched = 1; matched <= win; ++matched)
            for (int budget = 1; budget <= win; ++budget)
                for (int eos : {-1, 100, 101, 103, 115})
                    for (bool stop : {false, true}) {
                        auto got = initial;
                        const int kept = stop ? 0 : strata::core::serve_stop_bound(matched, budget, emitted.data(),
                                                                                  [&](int tok) { return tok == eos; });
                        // n=0 is a discarded STOP window; n=1 rejects every draft.
                        for (int t = 0; t < kept; ++t)
                            for (int r = 0; r < 128; ++r) got[r] = factors::apply(got[r],
                                log[factors::decay_word(t, hv, head)], keys[t][r], log[factors::delta_word(t, hv, head, col)]);
                        CHECK(std::memcmp(control[kept].data(), got.data(), sizeof(got)) == 0);

                        // Following window rewrites its factors against the
                        // retained base, not the discarded verify trajectory.
                        float sum[4]{};
                        for (int i = 0; i < 128; ++i) sum[i / 32] = std::fma(got[i], keys[win - 1][i], sum[i / 32]);
                        constexpr float g = 0.92f, b = 0.07f, v = -0.345f;
                        const float d = (v - g * (sum[0] + sum[1] + sum[2] + sum[3])) * b;
                        for (int r = 0; r < 128; ++r) got[r] = factors::apply(got[r], g, keys[win - 1][r], d);
                        auto expected = control[kept];
                        reference(expected, keys[win - 1].data(), v, g, b);
                        CHECK(std::memcmp(expected.data(), got.data(), sizeof(got)) == 0);
                        ++cases;
                    }
    }
    return cases;
}
int check(int hk, int hv) {
    constexpr int max_t = 16;
    const int channels = (2 * hk + hv) * 128 + 7;
    std::vector<float> input(channels * max_t);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = float(int((i * 173 + i / 17) % 1021) - 510) / 8192;
    int columns = 0;
    for (int head = 0; head < hv; ++head) {
#ifdef STRATA_GDN_PAIR_GROUPED
        const int qh = head / (hv / hk);
#else
        const int qh = head % hk;
#endif
        for (int col = 0; col < 128; ++col) {
            for (int rg = 0; rg < 4; ++rg) {
                const auto l = locate(head, col / 32, rg, col % 32, hk, hv);
                CHECK(l.col == col && l.k == (hk + qh) * 128 + rg * 32 + col % 32);
                CHECK(l.v == (2 * hk + head) * 128 + col);
                for (int r = 0; r < 32; ++r)
                    CHECK(l.base + r * l.stride + l.col == size_t(((rg * 32 + r) * hv + head) * 128 + col));
            }
            // Representative wave boundaries. Check every prefix, not
            // only the last state (a stale next row could otherwise hide).
            if (col % 32 != 0 && col % 32 != 31) continue;
            Column ref{}, got{}, keys{};
            for (int i = 0; i < 128; ++i) ref[i] = got[i] = float(i + col - 56) / 1024;
            for (int t = 0; t < max_t; ++t) {
                const float* row = input.data() + t * channels;
                const float gate = std::exp(-0.02f * (t + head + 1));
                const float beta = (t + 1) / 32.f;
                reference(ref, row + (hk + qh) * 128, row[(2 * hk + head) * 128 + col], gate, beta);
                float sums[4]{};
                for (int rg = 0; rg < 4; ++rg) {
                    for (int lane = 0; lane < 32; ++lane)
                        keys[32 * rg + lane] = row[locate(head, col / 32, rg, lane, hk, hv).k];
                    for (int r = 0; r < 32; ++r) {
                        const int i = 32 * rg + r;
                        sums[rg] = std::fma(got[i], keys[i], sums[rg]);
                    }
                }
                const float v = row[locate(head, col / 32, 0, col % 32, hk, hv).v];
                const float delta = (v - gate * (sums[0] + sums[1] + sums[2] + sums[3])) * beta;
                for (int i = 0; i < 128; ++i) got[i] = std::fma(gate, got[i], keys[i] * delta);
                CHECK(std::memcmp(ref.data(), got.data(), sizeof(float) * 128) == 0);
                ++columns;
            }
        }
    }
    return columns;
}
}  // namespace

int main() {
    check_prefill_gram();
    check_prefill_decay();
    check_prefill_rms();
    check_prefill_conv_norm();
    check_prefill_direct_out();
    check_prefill_causal_p();
    check_guard();
    std::printf("%d split-window replay column steps OK\n", check_verifier_replay());
    const int logged_cases = check_recorded_factors();
    check_history(1, 384);
    check_history(6, 1281);
    check_history(32, 16384);
    check_history(48, 10240);
    const int columns = check(1, 1) + check(2, 6) + check(16, 32) + check(16, 48);
    std::printf("%d bitwise host column-prefix comparisons, %d recorded-prefix/successor cases OK\n", columns, logged_cases);
}
