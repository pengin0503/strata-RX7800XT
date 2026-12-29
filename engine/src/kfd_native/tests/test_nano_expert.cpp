// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// g++ -std=c++23 -O2 -Iengine/include engine/src/kfd_native/tests/test_nano_expert.cpp engine/src/quant/{types,dequant}.cpp
#include "../nano_expert.hpp"
#include "strata/quant/dequant.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::kfd::nano;
namespace quant = strata::quant;

static void check_blocks(unsigned type) {
    std::mt19937 rng(type);
    const auto bytes = quant::row_bytes(type, 256);
    assert(block_bytes(type) == bytes);
    std::vector<unsigned char> block(bytes);
    for (unsigned i = 0; i < 128; ++i) {
        for (auto& b : block) b = static_cast<unsigned char>(rng());
        // Include zero, subnormal and negative binary16 multipliers.
        block[1] = i < 2 ? 0 : (i & 1 ? 0xac : 0x29);
        if (i == 0) block[0] = 0;
        float expected[256];
        assert(quant::dequant_row(quant::Type(type), block.data(), expected, 256));
        for (unsigned lane = 0; lane < 32; ++lane) {
            auto group = decode(block.data(), type, lane);
            for (unsigned j = 0; j < 8; ++j)
                assert(group.value(j) == expected[lane * 8 + j]);
        }
    }
}

static void check_pair(unsigned u, unsigned d) {
    std::array<unsigned short, 768> x{};
    std::array<float, 4096> h{};
    std::array<float, 768> y{};
    // The only positive result is the very last output, fed by the last
    // hidden unit. Sign masks in the penultimate row must zero the activation.
    x.back() = 0x4180; // BF16 16
    std::vector<unsigned char> w1(4096 * quant::row_bytes(u, 768));
    std::vector<unsigned char> w2(768 * quant::row_bytes(d, 4096));
    auto* last = w1.data() + w1.size() - block_bytes(u);
    auto* prev = last - 3 * block_bytes(u);
    auto* down = w2.data() + w2.size() - block_bytes(d);
    if (u == 39) {
        last[119] = prev[119] = 127; // final E8M0 scale of 1
        last[135] = 0x20; // high nibble, +1
        prev[135] = 0xa0; // high nibble, -1
    } else {
        last[1] = prev[1] = 0x3c; // binary16 1
        if (u == 18) prev[96] = 0x20; // sign bit 21 gives odd parity
        else prev[105] = 0x80;
    }
    if (d == 39) {
        down[119] = 126;
        down[135] = 0x20;
    } else {
        down[1] = 0x38; // binary16 0.5
    }
    Args a{w1.data(), x.data(), h.data(), u, 0};
    Args b{w2.data(), h.data(), y.data(), d, 0};
    assert(reference(a, b));
    float row[256];
    assert(quant::dequant_row(quant::Type(u), last, row, 256));
    float c = 16 * std::tanh(row[255]);
    for (unsigned i = 0; i < h.size() - 1; ++i) assert(h[i] == 0);
    assert(std::abs(h.back() - c*c) < 0.0001f);
    assert(quant::dequant_row(quant::Type(d), down, row, 256));
    for (unsigned i = 0; i < y.size() - 1; ++i) assert(y[i] == 0);
    assert(std::abs(y.back() - c*c*row[255]) < 0.0001f);
    h.front() = 1;
    b.type = 19;
    assert(!reference(a, b) && h.front() == 1);
    b.type = d;
    b.input = x.data();
    assert(!reference(a, b));
    b.input = h.data();
    if (u != 39) {
        w1[1] = 0x7e; // NaN in the first input block must not be hidden by the ReLU
        assert(!reference(a,b));
    }
    a.weights = nullptr;
    assert(!reference(a, b));
}

// Exercise all lanes and all input blocks, with independent row offsets,
// dequantization and a serial FP64 dot. Scales and inputs are dyadic so
// the up projection sums exactly in FP32 regardless of reduction order.
static void check_dense_input() {
    std::mt19937 rng(117);
    std::array<unsigned short, 768> x{};
    std::array<float, 4096> h{};
    std::array<float, 768> y{};
    for (auto& b : x) {
        float v = float(int(rng() % 17) - 8) / 8.f;
        b = static_cast<unsigned short>(std::bit_cast<unsigned>(v) >> 16);
    }
    auto matrix = [&](unsigned type, unsigned width, unsigned rows) {
        std::vector<unsigned char> data(rows * quant::row_bytes(type, width));
        for (auto& b : data) b = static_cast<unsigned char>(rng());
        for (size_t i = 0; i < data.size(); i += quant::row_bytes(type, 256)) {
            data[i] = 0;
            data[i+1] = 0x10; // binary16 2^-11
        }
        return data;
    };
    auto u = matrix(18, 768, 4096);
    auto d = matrix(21, 4096, 768);
    assert(reference({u.data(), x.data(), h.data(), 18, 0},
                     {d.data(), h.data(), y.data(), 21, 0}));
    float row[4096];
    for (unsigned i = 0; i < h.size(); ++i) {
        assert(quant::dequant_row(quant::Type::IQ3_XXS,
               u.data() + i*quant::row_bytes(18, 768), row, 768));
        double sum = 0;
        for (unsigned k = 0; k < x.size(); ++k)
            sum += double(row[k]) * std::bit_cast<float>(unsigned(x[k]) << 16);
        float c = sum > 0 ? 16.f * std::tanh(float(sum) / 16.f) : 0;
        assert(h[i] == c*c);
    }
    for (unsigned i = 0; i < y.size(); ++i) {
        assert(quant::dequant_row(quant::Type::IQ3_S,
               d.data() + i*quant::row_bytes(21, 4096), row, 4096));
        double sum = 0;
        for (unsigned k = 0; k < h.size(); ++k) sum += double(row[k])*h[k];
        assert(std::abs(y[i] - sum) < 1e-5 + 1e-5*std::abs(sum));
    }
}

int main() {
    static_assert(sizeof(Args) == 32);
    static_assert(offsetof(Args, weights) == 0 && offsetof(Args, input) == 8);
    static_assert(offsetof(Args, output) == 16 && offsetof(Args, type) == 24);
    for (auto t : {16u, 17u, 18u, 21u, 22u, 39u}) check_blocks(t);
    // Check the freestanding tanh formula, using host exp2, across the
    // polynomial switch at 2, the negative half-line and saturation.
    for (int i = -512; i <= 131072; ++i) {
        const float v = static_cast<float>(i) / 512.f;
        const double c = i < 0 ? 0 : 16 * std::tanh(double(v) / 16);
        const float y = activate(v);
        assert(y >= 0.f && y <= 256.f);
        assert(std::abs(y - c*c) <= 1.e-6 * c*c);
    }
    assert(!std::isfinite(activate(std::numeric_limits<float>::quiet_NaN())));
    assert(!std::isfinite(activate(-std::numeric_limits<float>::infinity())));
    check_dense_input();
    check_pair(18, 21);
    check_pair(21, 18);
    check_pair(18, 22);
    check_pair(21, 39);
    check_pair(39, 18);
    std::puts("Nano IQ2/IQ3/MXFP4 block and mixed expert tests passed");
}
