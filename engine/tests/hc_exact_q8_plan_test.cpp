#include "strata/kernels/hc_exact_q8.hpp"
#include "strata/kernels/hc_up_exact_q8.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>

namespace h = strata::kernels::hc_exact_q8;

// Independent integer nearest-even oracle, including signed zero.
static uint16_t integer_oracle(uint16_t scale, uint8_t byte) {
    const unsigned e = (scale >> 10) & 31;
    const int q = byte < 128 ? byte : int(byte) - 256;
    const unsigned p = ((scale & 1023) + (e != 0 ? 1024u : 0u)) * (q < 0 ? -q : q);
    const unsigned sign = (scale & 0x8000) ^ (q < 0 ? 0x8000 : 0);
    if (!p) return uint16_t(sign);
    unsigned k = 0;
    while ((p >> (k + 1)) != 0) ++k;
    const unsigned norm = p << (17 - k);
    const unsigned rounded = (norm + 511 + ((norm >> 10) & 1)) >> 10;
    return uint16_t(sign | (((e ? e : 1) + k + 101) * 128 + rounded));
}

int main() {
    unsigned count = 0, truncation = 0;
    for (unsigned half = 0; half < 65536; ++half) {
        if (((half >> 10) & 31) == 31) {
            assert(!h::finite_scale(uint16_t(half)));
            continue;
        }
        assert(h::finite_scale(uint16_t(half)));
        const float scale = strata::kernels::f32_from_f16(uint16_t(half));
        for (unsigned base = 0; base < 256; base += 4) {
            const uint32_t packed = base | ((base+1) << 8) | ((base+2) << 16) | ((base+3) << 24);
            for (unsigned j = 0; j < 4; ++j, ++count) {
                const uint8_t code = uint8_t(base + j);
                const uint16_t oracle = integer_oracle(uint16_t(half), code);
                assert(h::canonical_bf16(scale, code) == oracle);
                assert(strata::kernels::hc_up_exact_q8::operand_bits(scale, packed, j) == uint32_t(oracle) << 16);
                const uint32_t pair = strata::kernels::hc_up_exact_q8::bf16_pair(scale, packed, j & 2u);
                assert(uint16_t(pair >> (16 * (j & 1))) == oracle);
                const float product = scale * float(code < 128 ? code : int(code) - 256);
                uint32_t bits = 0;
                std::memcpy(&bits, &product, sizeof bits);
                truncation += (bits >> 16) != oracle;
            }
        }
    }
    assert(count == 16252928 && truncation == 7957544);
    for (size_t i = 0; i < 40; ++i) {
        assert(h::slot("blk." + std::to_string(i) + ".hc_attn_up.weight") == 2 * i);
        assert(h::slot("blk." + std::to_string(i) + ".hc_ffn_up.weight") == 2 * i + 1);
        assert(h::slot("blk." + std::to_string(i) + ".hc_attn_down.weight", true) == 2 * i);
        assert(h::slot("blk." + std::to_string(i) + ".hc_ffn_down.weight", true) == 2 * i + 1);
        assert(h::slot("blk." + std::to_string(i) + ".hc_ffn_inject.weight", true) == h::kMatrices);
        assert(h::slot("blk." + std::to_string(i) + ".hc_ffn_up.weight", true) == h::kMatrices);
    }
    for (const char* name : {"blk.40.hc_ffn_up.weight", "blk.04.hc_attn_up.weight",
                             "blk.2.hc_ffn_down.weight", "output_hc_up.weight",
                             "blk.99999999.hc_attn_up.weight", "blk..hc_ffn_up.weight"})
        assert(h::slot(name) == h::kMatrices);
    static_assert(h::kMatrixBytes == 2228224 && h::kSlabBytes == 178257920);
    std::array<uint8_t,68> raw{}, out{};
    std::array<uint16_t,64> decoded{};
    for (size_t b = 0; b < 2; ++b) {
        const uint16_t scale = b ? 0x0001 : 0x8000;
        raw[34*b] = uint8_t(scale);
        raw[34*b+1] = uint8_t(scale >> 8);
        for (size_t j = 0; j < 32; ++j) {
            const uint8_t code = uint8_t(b*32 + j + 120);
            raw[34*b+2+j] = code;
            decoded[32*b+j] = integer_oracle(scale, code);
        }
    }
    out.fill(0xa5);
    const auto poison = out;
    auto scratch = out;
    auto fail = [&] (size_t nb, size_t ne, size_t no) {
        assert(!h::encode_matching(raw.data(), nb, decoded.data(), ne, out.data(), no));
        assert(out == poison);
        assert(!h::encode_matching<true>(raw.data(), nb, decoded.data(), ne, scratch.data(), no));
    };
    fail(67, 64, 68); fail(68, 63, 68); fail(68, 64, 67);
    decoded[63] ^= 1;
    fail(68, 64, 68);
    decoded[63] ^= 1;
    raw[35] = 0x7c;
    fail(68, 64, 68);
    raw[35] = 0;
    assert(h::encode_matching(raw.data(), raw.size(), decoded.data(), decoded.size(), out.data(), out.size()));
    scratch.fill(0x5a);
    assert(h::encode_matching<true>(raw.data(), raw.size(), decoded.data(), decoded.size(),
                                    scratch.data(), scratch.size()));
    assert(scratch == out);
    for (size_t b = 0; b < 2; ++b) {
        for (size_t j = 0; j < 32; ++j) assert(out[32*b+j] == raw[34*b+2+j]);
        assert(out[64+2*b] == raw[34*b] && out[65+2*b] == raw[34*b+1]);
    }
    for (unsigned s = 0; s < 8; ++s) for (unsigned p = 0; p < 4; ++p)
        for (unsigned l = 0; l < 32; ++l) {
            const size_t idx = h::down_offset(255, s, p, l);
            const size_t group = h::down_offset(255, s, p, l & ~3u)/32;
            assert(idx/32 == group && idx%32 == (l%4)*8);
            assert(idx == 255*8192 + s*1024 + (p*32+l)*8);
            assert(idx + 8 <= h::kElements);
        }
    std::puts("HC exact Q8 seed, exhaustive BF16 oracle, format, and fail-closed validation: PASS");
}
