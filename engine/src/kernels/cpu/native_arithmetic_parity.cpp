// A token's native expert result must not depend on how many other tokens share its group.
// Compare the invariant entry points with the production singleton dispatch, including SwiGLU.
// Synthetic packed blocks only: no GPU, model download or private fixtures.
#include "ggml.h"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <utility>

namespace cpu = strata::kernels::cpu;
namespace {
constexpr int width = 8;
size_t checked = 0;
bool equal(const std::vector<float> &actual, const std::vector<float> &expected) {
    for (size_t i = 0; i < actual.size(); ++i) {
        ++checked;
        if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float)))
            return false;
    }
    return true;
}

// Invoke the candidate directly (not just through a selector that might fall back).
// Check partial output ranges, row padding, multi-block scales and NT tails.
bool check_lowbit_rows(int ty) {
    if (!cpu::cpu_avx2_ok() || !cpu::pq::flavour_avx2()) return true;
    constexpr int rows=11, tokens=10;
    std::mt19937 rng(4121+ty);
    for (const int n : {256,512,2048}) {
        const auto dot=cpu::pq::traits(ty);
        if (!dot.has_dot()) return false;
        const auto quant=cpu::pq::traits(dot.vec_dot_type);
        if (!quant.has_from_float()) return false;
        const size_t block=ty==10 ? 84 : 110, stride=block*size_t(n/256)+4;
        std::vector<uint8_t> w(stride*rows);
        for (auto& b : w) b=static_cast<uint8_t>(rng());
        for (int r=0;r<rows;++r) for (int i=0;i<n/256;++i) {
            const size_t off=r*stride+i*block+(ty==10?80:108);
            for (int j=0;j<(ty==10?2:1);++j) {
                const uint16_t h=static_cast<uint16_t>((rng() & 0x83ffu) | ((8+(rng()%12)) << 10));
                std::memcpy(w.data()+off+2*j,&h,sizeof h);
            }
        }
        std::vector<float> h(n);
        std::vector<std::vector<uint8_t>> a(tokens,std::vector<uint8_t>(cpu::pq::row_size_of(dot.vec_dot_type,n)));
        std::vector<std::vector<float>> got(tokens,std::vector<float>(rows)), ref=got;
        const void* ap[tokens]; float* out[tokens];
        for (int t=0;t<tokens;++t) {
            for (float& x:h) x=(static_cast<int>(rng()%5001)-2500)/127.f;
            quant.from_float(h.data(),a[t].data(),n); ap[t]=a[t].data(); out[t]=got[t].data();
            for (int r=1;r<rows-1;++r) dot.dot(n,&ref[t][r],w.data()+r*stride,ap[t]);
        }
        for (int nt=1;nt<=tokens;++nt) {
            cpu::kq256_rows(ty,w.data(),stride,n,ap,nt,out,1,rows-1);
            for (int t=0;t<nt;++t) if (!equal(got[t],ref[t])) {
                std::fprintf(stderr,"low-bit row mismatch: type=%d n=%d nt=%d t=%d\n",ty,n,nt,t);
                return false;
            }
        }
    }
    return true;
}

bool check_format(int gu, int down, int ff, bool folded = false, int hidden = 512) {
    cpu::NativeFmt fmt;
    std::string error;
    if (!cpu::native_fmt(gu, down, hidden, ff, fmt, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return false;
    }
    std::vector<float> gu_signs(hidden), down_signs(ff);
    if (folded) {
        for (int i = 0; i < hidden; ++i) gu_signs[i] = i % 3 ? 1.f : -1.f;
        for (int i = 0; i < ff; ++i) down_signs[i] = i % 5 ? 1.f : -1.f;
        fmt.had_block = 128;
        fmt.had_gu = fmt.had_d = true;
        fmt.gu_signs = gu_signs.data();
        fmt.d_signs = down_signs.data();
    }
    std::mt19937 rng(20261016 + gu * 100 + down + ff);
    std::vector<uint8_t> blob(fmt.bytes);
    for (auto &byte : blob)
        byte = static_cast<uint8_t>(rng());
    // Use finite block scales and random packed values. NVFP4 has four UE4M3 sub-block scales.
    const uint16_t scale = 0x2400; // 2^-6; exclude NaN/Inf scales from the random bytes.
    auto scales = [&](size_t first, size_t last, int type) {
        const size_t block = cpu::tq_supported(type) ? cpu::tq_block_bytes(type) : ggml_type_size(static_cast<ggml_type>(type));
        for (size_t at = first; at < last; at += block) {
            if (type == cpu::kNvfp4Type) std::memset(blob.data() + at, 0x28, 4); // finite UE4M3 sub-block scales
            else if (type == 10) {
                std::memcpy(blob.data()+at+80, &scale, 2);
                std::memcpy(blob.data()+at+82, &scale, 2);
            } else if (type == 11) {
                std::memcpy(blob.data()+at+108, &scale, 2);
            } else if (type == 29) { // IQ1_M packs d16 in top nibbles of scales[0..3] at +48
                uint16_t sc[4];
                std::memcpy(sc, blob.data() + at + 48, 8);
                sc[0] = static_cast<uint16_t>((sc[0] & 0x0fffu) | ((scale & 0x000fu) << 12));
                sc[1] = static_cast<uint16_t>((sc[1] & 0x0fffu) | ((scale & 0x00f0u) << 8));
                sc[2] = static_cast<uint16_t>((sc[2] & 0x0fffu) | ((scale & 0x0f00u) << 4));
                sc[3] = static_cast<uint16_t>((sc[3] & 0x0fffu) | (scale & 0xf000u));
                std::memcpy(blob.data() + at + 48, sc, 8);
            } else {
                std::memcpy(blob.data() + at, &scale, sizeof(scale));
                if (type == 12 || type == 7) std::memcpy(blob.data() + at + 2, &scale, sizeof(scale));
            }
        }
    };
    scales(0, fmt.down_off, gu);
    scales(fmt.down_off, fmt.tail_off ? fmt.tail_off : blob.size(), down);
    if (fmt.tail_off) {
        const float tail[4] = {gu == cpu::kNvfp4Type ? .5f : 1.f, gu == cpu::kNvfp4Type ? .75f : 1.f,
                               down == cpu::kNvfp4Type ? 1.25f : 1.f, 0.f};
        std::memcpy(blob.data() + fmt.tail_off, tail, sizeof(tail));
    }

    std::vector<std::vector<uint8_t>> act(width, std::vector<uint8_t>(fmt.act_bytes));
    std::vector<std::vector<uint8_t>> hq(width, std::vector<uint8_t>(fmt.h_bytes));
    std::vector<std::vector<float>> gates(width, std::vector<float>(ff)), downs(width, std::vector<float>(hidden));
    auto solo_gates = gates, solo_downs = downs;
    const void *ap[width], *hp[width];
    float *gp[width], *dp[width], *sg[width], *sd[width];
    for (int t = 0; t < width; ++t) {
        ap[t] = act[t].data();
        hp[t] = hq[t].data();
        gp[t] = gates[t].data();
        dp[t] = downs[t].data();
        sg[t] = solo_gates[t].data();
        sd[t] = solo_downs[t].data();
    }
    for (float amplitude : {0.f, .01f, .3f, 3.f}) {
        std::vector<float> x(hidden), h(ff);
        for (int t = 0; t < width; ++t) {
            for (auto &v : x)
                v = (static_cast<int>(rng() % 2049) - 1024) * amplitude / 1024.f;
            for (auto &v : h)
                v = (static_cast<int>(rng() % 2049) - 1024) * amplitude / 1024.f;
            cpu::native_quant_act(fmt, x.data(), act[t].data());
            cpu::native_quant_h(fmt, h.data(), hq[t].data());
            cpu::native_gu_rows(fmt, blob.data(), ap + t, 1, sg + t, 0, ff);
            cpu::native_down_rows(fmt, blob.data(), hp + t, 1, sd + t, 0, hidden);
        }
        for (int nt = 1; nt <= width; ++nt) {
            cpu::native_gu_rows_invariant(fmt, blob.data(), ap, nt, gp, 0, ff);
            cpu::native_down_rows_invariant(fmt, blob.data(), hp, nt, dp, 0, hidden);
            for (int t = 0; t < nt; ++t) {
                if (!equal(gates[t], solo_gates[t]) || !equal(downs[t], solo_downs[t])) {
                    std::fprintf(stderr, "native arithmetic mismatch: gu=%d down=%d ff=%d nt=%d token=%d scale=%g\n",
                                 gu, down, ff, nt, t, amplitude);
                    return false;
                }
            }
        }
    }
    return true;
}
} // namespace

int main() {
    // Swift q4_lite row geometry. Exercise IQ3 gate/up dispatch and
    // independent IQ3 / IQ4 down policies across all 1..8 group sizes.
    for (int gu : {18, 21})
        for (int down : {18, 21, 20, 23})
            if (!check_format(gu, down, 512, false, 2048)) return 1;

    // 16/17 and IQ4_XS exercise the per-token legacy fallback as well as optimized 18/21/22.
    for (int gu : {16, 17, 18, 21, 22, 23}) {
        if (!check_format(gu, 20, 64) || !check_format(gu, 20, 96) || !check_format(gu, 42, 64))
            return 1;
    }
    // IQ1_S (19), IQ1_M (29), and i-quant down projections (16/19/22/29) at 256-aligned ff: bit-exact AVX-512 VNNI rows.
    for (int ty : {19, 29, 16, 22}) {
        if (!check_format(ty, ty, 256) || !check_format(ty, 20, 256))
            return 1;
    }
    // NVFP4's kernels already preserve singleton arithmetic. Mixed formats also carry scale tails.
    for (auto pair : {std::pair{40, 40}, {40, 20}, {40, 42}, {22, 40}, {23, 40}})
        if (!check_format(pair.first, pair.second, 64)) return 1;
    for (int ty : {10, 11}) if (!check_lowbit_rows(ty)) {
        std::fprintf(stderr,"direct grouped low-bit parity failed, type=%d\n",ty); return 1;
    }
    // STRATA_KQ256 selects grouped kernels only when their target arithmetic matches.
    for (int gu : {10, 11}) for (int down : {10, 11})
        if (!check_format(gu, down, 256)) return 1;
    if (!check_format(12, 7, 64) || !check_format(12, 8, 64)) return 1;
    // 0.2 adds Trellis formats and folded expert inputs. Exercise both their
    // production singleton dispatch and every grouped width through the new API.
    for (int gu : {144, 145, 146})
        for (int down : {20, 144, 145, 146})
            for (bool folded : {false, true})
                if (!check_format(gu, down, 256, folded)) return 1;
    if (!check_format(22, 20, 256, true)) return 1;
    std::printf("native_arithmetic_parity: %zu finite bitwise comparisons passed\n", checked);
}
