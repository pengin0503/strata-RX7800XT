// Host proof of Swift Down/Up paired CTA ownership and Q8_1 reduction order.
#include "strata/kernels/hc_down_pair.hpp"
#include "strata/kernels/hc_up_pair.hpp"
#include "strata/kernels/hc_up_exact_q8.hpp"
#include "strata/kernels/hc_fold_once.hpp"
#include <array>
#include <cstring>
#include <cmath>
#include <random>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace h = strata::kernels::hc_down_pair;

void check(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::exit(1); }
}

namespace up = strata::kernels::hc_up_pair;
using Values = std::array<float, 32>;

// Emulate the exact lane exchanges used by the device writer. The separate
// MMVQ quantizer starts with eight independent vec4s, not a full-wave XOR.
template<bool Vec4>
float rdna_sum(Values v) {
    for (int step = 0; step < 5; ++step) {
        const auto old = v;
        const int mask = up::sum_offset<Vec4>(step);
        for (int i = 0; i < 32; ++i) v[i] += old[i ^ mask];
    }
    return v[0];
}

float native_sum(Values v, bool vec4) {
    if (vec4)
        for (int i = 0; i < 8; ++i) v[i] = (v[4*i] + v[4*i+1]) + (v[4*i+2] + v[4*i+3]);
    for (int width = vec4 ? 4 : 16; width; width /= 2)
        for (int i = 0; i < width; ++i) v[i] += v[i + width];
    return v[0];
}

void check_up() {
    for (int rows = 0; rows <= 8; ++rows) {
        check(up::eligible(true, true, rows, 2048, 4, 256, false, false) == (rows >= 1 && rows <= 3),
              "only Swift T1..3");
    }
    check(!up::eligible(false, true, 1, 2048, 4, 256, false, false) &&
          !up::eligible(true, false, 1, 2048, 4, 256, false, false) &&
          !up::eligible(true, true, 1, 2560, 4, 320, false, false) &&
          !up::eligible(true, true, 1, 2048, 4, 256, true, false) &&
          !up::eligible(true, true, 1, 2048, 4, 256, false, true), "paired Up fallback policy");
    for (int cols : {16, up::kColumns}) {
        std::array<int, 8192> channels{};
        std::array<int, 2048> writers{};
        for (int bx = 0; bx < 2048 / cols; ++bx) {
            for (int tid = 0; tid < cols * 4 * 4; ++tid) {
                const int row = up::row(tid, bx, cols, 2048);
                check(row >= 0 && row < 8192 && row % 2048 / cols == bx, "CTA owns projected column");
                ++channels[row];
                if (tid < 3 * cols) {
                    const int d = bx * cols + tid % cols;
                    ++writers[d];
                    if (cols == 32)
                        check(d / 32 == bx && tid / 32 == tid / cols && d % 32 == tid % 32,
                              "one whole Q8 block per token wave");
                }
            }
        }
        for (int n : channels) check(n == 4, "one quad per projected value");
        for (int n : writers) check(n == 3, "one output per token");
    }
    check(up::separate_pack(true, false, false) && !up::separate_pack(false, false, false) &&
          !up::separate_pack(true, false, true) && !up::separate_pack(true, true, false),
          "counter-free Q8 destination must never invoke atomic tail");
    std::mt19937 rng(0x7800);
    int differed = 0;
    for (int trial = 0; trial < 4096; ++trial) {
        Values v{};
        for (auto& x : v) x = float(int(rng() % 1001) - 500) / float(1u << (rng() % 24));
        if (trial == 0) { v = {}; v[0] = 1e8f; v[1] = 1.f; v[16] = -1e8f; }
        const float vec = rdna_sum<true>(v), scalar = rdna_sum<false>(v);
        check(vec == native_sum(v, true) && scalar == native_sum(v, false), "native Q8_1 reduction order");
        if (trial == 0) check(vec == 0.0f && scalar == 1.0f, "distinguishable even after half packing");
        differed += vec != scalar;
    }
    check(differed > 0, "scalar and float4 trees must be distinguishable");
    std::printf("HC Up pair: full row coverage, Q8 ownership and 4096 sums (%d distinct float32 trees)\n", differed);
}


static void check_exact_up() {
    namespace ex = strata::kernels::hc_up_exact_q8;
    using namespace strata::kernels;
    alignas(16) uint8_t planar[64]{};
    uint16_t canonical = 1;
    FusedGrArgs plain;
    plain.w_up = &canonical;
    auto exact = plain;
    exact.up_exact_q8 = true;
    exact.q8_up = planar;
    for (int n = 1; n <= 16; ++n) {
        auto a = exact;
        check(ex::peel(a, n) == (n == 1 ? planar : nullptr), "T=1 only");
        check(!a.q8_up && !a.up_exact_q8 && a.w_up == &canonical, "canonical fallback");
    }
    check(ex::compact_blocks(30, 4, 16520) == 72, "T4 LDS cap + compositor reserve");
    check(ex::compact_blocks(60, 4, 12392) == 72, "CU/WGP reporting must not widen Session 5 grid");
    check(ex::compact_blocks(30, 2, 12392) == 48, "register limited launch");
    check(ex::compact_blocks(30, 0, 12392) == 0 && ex::compact_blocks(30, 4, 0) == 0 &&
          ex::compact_blocks(30, 4, 65537) == 0 && ex::compact_blocks(6, 4, 12392) == 0,
          "unknown or insufficient resources use split");
    auto compact = exact;
    compact.w_up = nullptr;
    alignas(16) uint16_t down[16]{};
    compact.w_down = down;
    for (int n = -1; n <= 16; ++n) {
        auto a = compact;
        check(ex::peel(a, n) == (n >= 1 && n <= 8 ? planar : nullptr), "compact narrow windows only");
        check(!a.q8_up && !a.up_exact_q8 && !a.w_up, "compact cannot masquerade as canonical or legacy Q8");
    }
    for (int mode = 0; mode < 9; ++mode) {
        auto a = compact;
        if (mode == 0) a.w_down = nullptr;
        if (mode == 1) a.w_down = down + 1;
        if (mode == 2) a.q8_up = planar + 1;
        if (mode == 3) a.q8_up = nullptr;
        if (mode == 4) a.up_fp16 = true;
        if (mode == 5) a.q8_down = planar;
        if (mode == 6) a.q8_inject = planar;
        if (mode == 7) a.s_down = &a.eps;
        if (mode == 8) a.s_up = &a.eps;
        for (int n = 1; n <= 8; ++n) {
            auto invalid = a;
            check(!ex::peel(invalid, n) && !invalid.q8_up && !invalid.up_exact_q8, "reject invalid compact packet");
        }
    }
    plain.q8_up = planar;
    check(!ex::peel(plain, 1) && plain.q8_up == planar, "leave old Q8 route alone");
    for (int mode = 0; mode < 5; ++mode) {
        auto a = exact;
        if (mode == 0) a.q8_up = planar + 1;
        if (mode == 1) a.q8_up = nullptr;
        if (mode == 2) a.up_fp16 = true;
        if (mode == 3) a.q8_inject = planar;
        if (mode == 4) a.s_up = &a.eps;
        check(!ex::peel(a, 1) && !a.q8_up && !a.up_exact_q8, "strip ineligible exact view");
    }
    for (int f = 0; f < 32; ++f) {
        const ex::Reader policy{bool(f & 2), bool(f & 4), bool(f & 8), bool(f & 16)};
        check(policy.accepts(f & 1, 2048, 4, 256, false) == ((f & 15) == 1), "mirror architecture and flags");
        check(policy.accepts(f & 1, 2048, 4, 256, true) == (f == 1), "compact architecture and flags");
    }
    check(!ex::eligible(true, 2560, 4, 320, false, false, false), "non-Swift fallback");

}

static void check_fold_once() {
    namespace fold = strata::kernels::hc_fold_once;
    using strata::kernels::hc_up_exact_q8::Reader;
    for (int rows = 0; rows <= 16; ++rows) {
        check(!fold::requested(nullptr, nullptr, rows, false, 0, 40, 40), "fold default off");
        for (const char* flag : {"", "0", "true", "10", "1x", " 1"})
            check(!fold::requested(flag, flag, rows, false, 0, 40, 40), "strict fold flags");
        check(fold::requested("1", nullptr, rows, false, 0, 40, 40) == (rows == 1), "full T=1 window only");
        check(fold::requested(nullptr, "1", rows, false, 0, 40, 40) == (rows == 2 || rows == 3),
              "full T=2/3 verifier window only; never a slice of a wider window");
        check(fold::requested("1", "1", rows, false, 0, 40, 40) == (rows >= 1 && rows <= 3),
              "independent controls");
        check(!fold::requested("1", "1", rows, true, 0, 40, 40), "no batch");
        check(!fold::requested("1", "1", rows, false, 1, 40, 40) &&
              !fold::requested("1", "1", rows, false, 0, 39, 40) &&
              !fold::requested("1", "1", rows, false, 0, 48, 48), "no stage subset or other shape");
    }
    for (unsigned flags = 0; flags < 128; ++flags) {
        const Reader reader{bool(flags & 1), bool(flags & 2), bool(flags & 4), bool(flags & 8)};
        check(fold::permitted(reader, !(flags & 16), flags & 32, flags & 64, 2048, 4, 256) == !flags,
              "incompatible HC readers must not enter fold path");
    }
    check(!fold::permitted({}, true, false, false, 2560, 4, 320), "non-Swift shape");
    fold::Receipt receipt;
    for (int h : {1, 0}) for (int l = 39; l >= 0; --l) {
        check(!receipt.complete(), "partial receipt, missing half or layer");
        receipt.record(l, h);
    }
    check(receipt.complete(), "all 80 calls");
    for (auto bad : std::array<std::array<int,2>,5>{{{0,1},{-1,1},{40,0},{1,-1},{1,2}}}) {
        auto copy = receipt;
        copy.record(bad[0], bad[1]);
        check(!copy.complete(), "duplicate or out-of-range call");
    }
    check(!receipt.complete(2), "a split window needs both groups");
    for (int h : {0, 1}) for (int l = 0; l < 40; ++l) {
        check(!receipt.complete(2), "partial second group");
        receipt.record(l, h, 1);
    }
    check(receipt.complete(2) && !receipt.complete(1), "both groups exactly once");
    for (int group : {-1, 0, 1, 2}) {
        auto copy = receipt;
        copy.record(39, 1, group);
        check(!copy.complete(2), "duplicate or invalid group");
    }
    for (int rows : {1, 2, 3}) {
        std::array<bool, 3 * 12> slots{};
        // The producer for token zero must never overwrite another token's
        // unconsumed sum of squares, regardless of CTA execution order.
        for (int t = 0; t < rows; ++t) for (int c = 0; c < 4; ++c) {
            const int i = fold::gate_index(rows, t, c);
            check(i >= 8 * rows && i < 12 * rows && !slots[i], "disjoint gate scratch");
            slots[i] = true;
        }
    }
    // The fixture uses the production FP32 fold but an independent reader
    // layout and FMA recurrence. Include cancellation: a reassociated or
    // reordered tree must fail even where final rounded SiLUs coincide.
    std::mt19937 rng(0x1101);
    auto draw = [&] { return float(int(rng() % 2049) - 1024) / float(1u << (rng() % 24)); };
    unsigned changed = 0;
    for (int trial = 0; trial < 256; ++trial) {
        std::array<float, 8*260> p{};
        std::array<float, 4> rs{};
        for (auto& x : p) x = draw();
        for (auto& x : rs) x = std::fabs(draw());
        for (int j = 0; j < 260; ++j) {
            float ref = 0, reverse = 0;
            for (int c = 0; c < 4; ++c) {
                ref = std::fma(rs[c], p[520*c+j] + p[520*c+260+j], ref);
                const int r = 3 - c;
                reverse = std::fma(rs[r], p[520*r+j] + p[520*r+260+j], reverse);
            }
            const float got = fold::reduce<260>(p.data() + j, rs.data());
            check(std::memcmp(&got, &ref, sizeof(ref)) == 0, "ordered low-rank / inject fold");
            changed += ref != reverse;
        }
    }
    check(changed > 0, "mutation control detects reversed stream order");
    std::printf("HC fold: 66560 ordered FP32 folds, %u reversed-order differences\n", changed);
}

static void check_input_once() {
    namespace fold = strata::kernels::hc_fold_once;
    using strata::kernels::HcInputStage;
    using strata::kernels::FusedGrArgs;
    for (const char* off : {"", "0", "true", "01", "1x", " 1"})
        check(!fold::input_requested(off, true, 8192), "strict input-once opt-in");
    check(!fold::input_requested(nullptr, true, 8192) && !fold::input_requested("1", false, 8192) &&
          !fold::input_requested("1", true, 8191) && fold::input_requested("1", true, 8192),
          "only with a full-sized idle verifier plane and the matching fold");
    using Stage = HcInputStage;
    check(fold::input_mods(nullptr, nullptr, 1) == 0 &&
          fold::input_mods("1", "1", 1) == (Stage::kDownPair | Stage::kLocalQ8) &&
          fold::input_mods("1", "1", 2) == Stage::kLocalQ8 &&
          fold::input_mods("1", "1", 3) == Stage::kLocalQ8 &&
          fold::input_mods("1", "1", 4) == 0 &&
          fold::input_mods("1 ", "01", 1) == 0, "candidate switches admit only exact full-window shapes");
    constexpr int D = 8192;
    alignas(16) static float plane[3*D], scratch[3*D], residual[3*D], norm[D];
    alignas(16) static uint16_t matrix[D*256];
    FusedGrArgs a[3]{};
    for (int t = 0; t < 3; ++t) {
        a[t].R = a[t].R_out = residual + t*D;
        a[t].w_norm = norm;
        a[t].w_down = a[t].w_up = a[t].w_inject = matrix;
    }
    for (int n : {1,2,3}) {
        const size_t count = size_t(n)*D;
        const HcInputStage ok{plane, count};
        check(fold::input_valid(ok, n, 2, a, scratch), "full idle plane");
        check(!fold::input_valid(ok, n, 1, a, scratch) &&
              !fold::input_valid({plane, count-1}, n, 2, a, scratch) &&
              !fold::input_valid({nullptr, count}, n, 2, a, scratch) &&
              !fold::input_valid({plane+1, count}, n, 2, a, scratch) &&
              !fold::input_valid({scratch+4, count}, n, 2, a, scratch) &&
              !fold::input_valid({norm, count}, n, 2, a, scratch) &&
              !fold::input_valid({residual+(n-1)*D, count}, n, 2, a, scratch),
              "reject RW1, short, null, misaligned and overlapping planes");
        a[n-1].mixed = plane + count - 1;
        check(!fold::input_valid(ok, n, 2, a, scratch), "last live scratch element");
        a[n-1].mixed = nullptr;
        a[n-1].apply = true;
        a[n-1].R_out += 1;
        check(!fold::input_valid(ok, n, 2, a, scratch), "only aligned in-place writes");
        a[n-1].apply = false;
        a[n-1].R_out -= 1;
    }
    // The residual is rounded after the FMA, then multiplied by the
    // weight before scaling. Neither reassociation nor separate mul+add
    // is an admissible way to produce an FP32 staging plane.
    std::mt19937 rng(0x1601);
    auto draw = [&] { return float(int(rng()%0x1000000) - 0x800000) * 0x1p-23f; };
    int changed = 0;
    for (int i = 0; i < 32*D; ++i) {
        float r = i == 0 ? -0.0f : draw();
        const float w = draw(), b = draw(), gate = draw();
        const bool apply = i%3 != 0;
        const float residual_ref = apply ? std::fma(b, gate, r) : r;
        const float expected = residual_ref * w;
        const float got = fold::input_word(r, w, apply, b, gate);
        check(!std::memcmp(&r, &residual_ref, sizeof(r)) && !std::memcmp(&got, &expected, sizeof(got)),
              "pending residual and weighted input must both be exact");
        changed += (expected * gate) != ((residual_ref * gate) * w);
    }
    check(changed, "input arithmetic mutation control");
    int baseline = 0, paired = 0;
    for (int slice = 0; slice < 8; ++slice) {
        baseline += h::group_count(260, 2, h::wave_count(false));
        paired += h::group_count(260, 2, h::wave_count(true));
    }
    check((baseline-paired)*1024*4*80 == 20*1024*1024, "20MiB fewer logical input reads for 80 Swift halves");
    std::printf("HC input: 262144 exact residual and weighted pairs; %d reassociated differences\n", changed);
}

int main() {
    check_input_once();
    check_fold_once();
    check_exact_up();
    check_up();
    check(h::can_pair(true, true, 1, 2048, 4, 256, 2), "exact gfx1101 Swift shape with opt-in");
    check(!h::can_pair(false, true, 1, 2048, 4, 256, 2), "default-off");
    check(!h::can_pair(true, false, 1, 2048, 4, 256, 2), "another device");
    check(!h::can_pair(true, true, 2, 2048, 4, 256, 2), "a verifier window wider than one");
    check(!h::can_pair(true, true, 1, 2560, 4, 320, 2), "another geometry");
    check(!h::can_pair(true, true, 1, 2048, 4, 256, 1), "explicit one-row-per-wave control");

    for (bool injection : {false, true}) {
        std::array<bool, 260> stock{};
        std::array<bool, 260> paired{};
        const int rows = 256 + (injection ? 4 : 0), slices = 8;
        uint64_t norm_requested[2]{};
        int active_waves[2]{};
        for (bool pair : {false, true}) {
            auto& outputs = pair ? paired : stock;
            const int waves = h::wave_count(pair);
            check(waves == (pair ? 16 : 8), "8 original waves or 16 combined ones");
            const int groups = h::group_count(rows, 2, waves);
            check(groups == (pair ? 8 : 16) + int(injection), "no dormant final group without inject");
            for (int block = 0; block < groups; ++block) {
                int producers = 0;
                for (int thread = 0; thread < waves * 32; ++thread) {
                    const bool stage = h::stage_lane(pair, thread);
                    check(stage == (thread < 256), "unchanged staging lanes, including the RMS tree");
                    if (stage) ++producers;
                }
                check(producers == 256, "same norm/R/sum stage thread lanes, once per CTA");
                norm_requested[pair] += uint64_t(producers) * 4 * sizeof(float) * slices;
                for (int wave = 0; wave < waves; ++wave) {
                    const int first = h::first_row(block, wave, 2, waves);
                    if (first >= rows) continue;
                    ++active_waves[pair];
                    for (int r : {first, first + 1}) {
                        check(r < rows && !outputs[r], "each output row is owned exactly once");
                        outputs[r] = true;
                    }
                }
            }
        }
        check(stock == paired && active_waves[0] == active_waves[1] && active_waves[0] == rows / 2,
              "active waves and row writers are unchanged");
        for (int i = 0; i < rows; ++i) check(paired[i], "no row or inject hole");
        check(norm_requested[0] - norm_requested[1] == 262144, "exact fetched w_norm footprint delta per half");
    }
    std::puts("HC Down paired CTA: every row, injection tail, 256 norm producer lanes, and 262144 B avoided per half");
}
