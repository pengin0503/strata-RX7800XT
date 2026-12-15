// Reproducible CPU codec proof and public Q8_0 sample accounting.
#include "codec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using namespace hc_exact;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #c); std::exit(1); } } while (false)

// Independent exact construction from the half integer significand and
// the byte. No FP32->BF16 bit-add shortcut. Sign of zero is not dropped.
static uint16_t integer_ref(uint16_t d, int q) {
    const uint32_t sign = (uint32_t(d) ^ (q < 0 ? 0x8000u : 0u)) & 0x8000u;
    const uint32_t e = (d >> 10) & 31, sige = (d & 1023) + (e ? 1024 : 0);
    const uint32_t mant = sige * uint32_t(q < 0 ? -q : q);
    if (!mant) return uint16_t(sign);
    const int top = 31 - std::countl_zero(mant);
    const int shift = top - 7;
    uint32_t sig;
    if (shift > 0) {
        const uint32_t t = mant >> shift, half = 1u << (shift - 1);
        const uint32_t r = mant - (t << shift);
        sig = t + (r > half || (r == half && (t & 1u)));
    } else {
        sig = mant << (-shift);
    }
    const int exp = int(e ? e : 1) - 25 + top + 127;
    // Carry on 0xff->0x100 is an exponent increment.
    return uint16_t(sign | ((exp - 1) * 128 + sig));
}

static void synthetic() {
    size_t n = 0, zero = 0, exact_halves = 0;
    for (unsigned h = 0; h < 65536; ++h) {
        if (!finite_scale(uint16_t(h))) continue;
        const float d = strata::kernels::f32_from_f16(uint16_t(h));
        uint16_t words[32];
        Chunk pack[4]{};
        uint8_t base = 0;
        for (int q = -128; q < 128; ++q) {
            const auto b = lattice_bf16(d, q);
            CHECK(b == integer_ref(uint16_t(h), q));
            CHECK(b == lattice_finite_bf16(d, q));
            words[q & 31] = b;
            zero += (b == 0x8000u);
            if ((q & 31) == 31) {
                CHECK(pack32(words, pack, base));
                for (int j = 0; j < 32; ++j) CHECK(words[j] == unpack8(pack[j >> 3], j & 7, base));
            }
            ++n;
        }
    }
    // Arbitrary BF16 candidate: exhaustive bits with signed zero and two
    // explicit nonpackable classes (non-finite and nonzero subnormal).
    for (unsigned b = 0; b < 65536; ++b) {
        uint16_t words[32]{};
        words[0] = uint16_t(b); words[1] = 0x8000u;
        Chunk pack[4]{};
        uint8_t base = 0xccu;
        const unsigned e = (b >> 7) & 255;
        const bool valid = e != 255 && (e > 0 || !(b & 127));
        if (e == 255) CHECK(!exact_fp16(uint16_t(b)));
        else {
            const float value = strata::kernels::f32_from_bf16(uint16_t(b));
            const auto h = strata::kernels::f16_from_f32(value);
            const bool equal = std::bit_cast<uint32_t>(value) ==
                               std::bit_cast<uint32_t>(strata::kernels::f32_from_f16(h));
            CHECK(equal == exact_fp16(uint16_t(b)));
            exact_halves += equal;
        }
        CHECK(pack32(words, pack, base) == valid);
        if (!valid) CHECK(base == 0xccu);
        else for (int j = 0; j < 32; ++j) CHECK(words[j] == unpack8(pack[j >> 3], j & 7, base));
    }
    uint16_t words[32]{};
    words[0] = 127 << 7; words[1] = 141 << 7;
    Chunk pack[4]{};
    uint8_t base = 0;
    CHECK(pack32(words, pack, base));
    words[1] = 142 << 7;
    const auto old = pack[0];
    CHECK(!pack32(words, pack, base) && !std::memcmp(&old, &pack[0], sizeof(old)) && base == 126);
    CHECK(exact_halves == 8704);
    std::printf("synthetic: %zu bit-exact lattice values (%zu negative zeros), 65536 BF16 raw patterns "
                "(%zu exactly FP16), 14/15 exponent spread boundary\n", n, zero, exact_halves);
}

static void matrix(const uint8_t* src, size_t nblock, size_t k, std::mt19937& gen, const char* half) {
    std::vector<uint16_t> base(nblock * 32);
    size_t packed = 0, samples = 0, exponent_max = 0, e_all_min = 255, e_all_max = 0;
    size_t mismatch_requant = 0, inexact_half = 0, q8_needs_rounding = 0;
    float fmaf_bf = 0.f, fmaf_lattice = 0.f, fmaf_f12 = 0.f;
    for (size_t i = 0; i < nblock; ++i) {
        const auto* p = src + 34 * i;
        const uint16_t h = uint16_t(p[0] | (p[1] << 8));
        CHECK(finite_scale(h));
        Chunk chunk[4]{};
        uint8_t origin = 0;
        const float d = strata::kernels::f32_from_f16(h);
        float v[32], amax = 0.f;
        size_t mn = 255, mx = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = std::bit_cast<int8_t>(p[2+j]);
            uint16_t bits = lattice_bf16(d, q);
            CHECK(bits == integer_ref(h, q));
            base[i*32+j] = bits;
            v[j] = strata::kernels::f32_from_bf16(bits);
            const auto via_fp16 = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(v[j]));
            inexact_half += std::bit_cast<uint32_t>(via_fp16) != std::bit_cast<uint32_t>(v[j]);
            q8_needs_rounding += std::bit_cast<uint32_t>(d * float(q)) != std::bit_cast<uint32_t>(v[j]);
            amax = std::max(amax, std::fabs(v[j]));
            const unsigned e = (bits >> 7) & 255;
            if (e) { mn = std::min(mn, size_t(e)); mx = std::max(mx, size_t(e)); }
        }
        if (mx) {
            exponent_max = std::max(exponent_max, mx - mn);
            e_all_min = std::min(e_all_min, mn);
            e_all_max = std::max(e_all_max, mx);
        }
        // Deliberately compare the *existing* BF16->Q8 row strategy as a
        // negative control: unlike source-lattice reading this may reround
        // both scale and codes. Count changed BF16 values, not model scores.
        const float d_new = amax / 127.f;
        const float id = d_new == 0.f ? 0.f : 1.f / d_new;
        const float d_loaded = strata::kernels::f32_from_f16(strata::kernels::f16_from_f32(d_new));
        for (int j = 0; j < 32; ++j) {
            const int q = int(std::lround(std::min(127.f, std::max(-127.f, id * v[j]))));
            mismatch_requant += lattice_bf16(d_loaded, q) != base[i*32+j];
        }
        if (!pack32(base.data() + i*32, chunk, origin)) continue;
        ++packed;
        if (i % (k / 32) == 0) fmaf_bf = fmaf_lattice = fmaf_f12 = 0.f;
        for (int j = 0; j < 32; ++j) {
            const uint16_t out = unpack8(chunk[j >> 3], j & 7, origin);
            CHECK(out == base[i*32+j]);
            const float a = float(int(gen() & 65535) - 32768) / 32589.f;
            fmaf_bf = std::fma(v[j], a, fmaf_bf);
            fmaf_lattice = std::fma(strata::kernels::f32_from_bf16(integer_ref(h, std::bit_cast<int8_t>(p[2+j]))), a, fmaf_lattice);
            fmaf_f12 = std::fma(strata::kernels::f32_from_bf16(out), a, fmaf_f12);
            CHECK(std::bit_cast<uint32_t>(fmaf_bf) == std::bit_cast<uint32_t>(fmaf_lattice));
            CHECK(std::bit_cast<uint32_t>(fmaf_bf) == std::bit_cast<uint32_t>(fmaf_f12));
            ++samples;
        }
    }
    std::printf("%s: scalar=%zu, packed blocks=%zu/%zu, max per-group exponent span=%zu, whole exponent=%zu..%zu, "
                "requant mismatches=%zu, raw-Q8 needs RNE=%zu, unrepresentable FP16=%zu, "
                "exact FMA checks=%zu, logical bytes BF16=%zu, F12=%zu, Q8 lattice=%zu\n",
                half, nblock*32, packed, nblock, exponent_max, e_all_min, e_all_max, mismatch_requant,
                q8_needs_rounding, inexact_half, samples,
                64*nblock, 49*nblock, 34*nblock);
}

int main(int argc, char** argv) {
    synthetic();
    for (int i = 1; i < argc; ++i) {
        std::vector<uint8_t> slice(4524032);
        std::ifstream f(argv[i], std::ios::binary);
        char more;
        CHECK(f.read(reinterpret_cast<char*>(slice.data()), slice.size()) && !f.get(more));
        constexpr size_t blocks = 8192 * 256 / 32;
        std::mt19937 gen(0x1101);
        std::printf("sample %s\n", argv[i]);
        matrix(slice.data(), blocks, 8192, gen, "down without the separate four inject rows");
        matrix(slice.data() + 2295808, blocks, 256, gen, "up");
    }
}
