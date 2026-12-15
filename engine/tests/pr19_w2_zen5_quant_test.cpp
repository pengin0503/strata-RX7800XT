// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/tests/pr19_w2_zen5_quant_test.cpp - PR #19 Wave 2 Lane W2-10 verification:
// Bit-exact (0 ULP, Delta-KLD = 0) parity and edge-case tests for Zen 5 AVX-512
// dot (1-row ZMM + 4-row x4), activation quantizer (Q8_0/Q8_1/Q8_K), S_K codec,
// and trellis (TQ2_T/TQK6/TQK7/TQK5X/TQK4X) kernels.
// Win11 MSVC/Clang-CL + Linux GCC portable; zero ggml dependency.

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"
#include "strata/kernels/cpu/tq_cpu.hpp"

#include "../src/quant/registry.hpp"
#include "../src/quant/sk_tiers.hpp"
#include "../src/kernels/cpu/tq_states.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace sq = strata::quant;
namespace tq = strata::kernels::cpu;

namespace {

int g_fail = 0;
int g_pass = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++g_fail;                                                 \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
        } else {                                                      \
            ++g_pass;                                                 \
        }                                                             \
    } while (0)

bool same_f32_bits(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

uint16_t f32_to_f16_simple(float v) {
    // Portable IEEE-754 fp32 -> fp16 for test data generation (normal range)
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7BFFu);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

#ifdef STRATA_QUANT_X86_TIERS
// Fill raw quantized blocks with valid finite fp16/e8m0 scales and deterministic random payload bytes.
void fill_valid_weight_blocks(sq::Type type, uint8_t* dst, size_t nbytes, int n, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(0.005f, 0.25f);
    for (size_t i = 0; i < nbytes; ++i) dst[i] = (uint8_t) byte_dist(rng);

    const sq::TypeInfo* ti = sq::type_info(type);
    if (ti == nullptr || ti->blck <= 0 || n <= 0) return;
    const int nb = n / ti->blck;
    const size_t bsz = ti->bytes;

    for (int b = 0; b < nb; ++b) {
        uint8_t* blk = dst + (size_t) b * bsz;
        const float s0 = (byte_dist(rng) & 1 ? -1.0f : 1.0f) * scale_dist(rng);
        const float s1 = (byte_dist(rng) & 1 ? -1.0f : 1.0f) * scale_dist(rng);
        const uint16_t h0 = f32_to_f16_simple(s0);
        const uint16_t h1 = f32_to_f16_simple(s1);

        switch (type) {
            case sq::Type::Q4_0:
            case sq::Type::Q5_0:
            case sq::Type::Q8_0:
            case sq::Type::IQ4_NL:
            case sq::Type::IQ4_XS:
            case sq::Type::IQ3_XXS:
            case sq::Type::IQ3_S:
                std::memcpy(blk, &h0, 2);
                break;
            case sq::Type::Q4_1:
            case sq::Type::Q5_1:
            case sq::Type::Q4_K:
            case sq::Type::Q5_K:
                std::memcpy(blk + 0, &h0, 2);
                std::memcpy(blk + 2, &h1, 2);
                break;
            case sq::Type::Q6_K:
                // d is the last 2 bytes of block_q6_K
                std::memcpy(blk + bsz - 2, &h0, 2);
                break;
            case sq::Type::MXFP4:
                // e8m0 exponent byte in [115..135] (finite non-NaN)
                blk[0] = (uint8_t) (115 + (byte_dist(rng) % 21));
                break;
            case sq::Type::NVFP4:
                // 4 fp8 e4m3 scales in [0x20..0x5F] (positive finite)
                for (int k = 0; k < 4; ++k) blk[k] = (uint8_t) (0x20 + (byte_dist(rng) % 0x40));
                break;
            default:
                std::memcpy(blk, &h0, 2);
                break;
        }
    }
}

void fill_valid_act(sq::Type act_type, uint8_t* dst, int n, std::mt19937& rng) {
    if (n <= 0) return;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> xf((size_t) n);
    for (int i = 0; i < n; ++i) xf[(size_t) i] = nd(rng);
    xf[(size_t) (rng() % (uint32_t) n)] = 19.25f;
    const sq::ActKernel* ak = sq::act_kernel(act_type, sq::Arith::Generic);
    if (ak != nullptr) ak->fn(xf.data(), dst, (int64_t) n);
}

const sq::DotKernel* find_dot(sq::DotTable tbl, sq::Type t) {
    for (int i = 0; i < tbl.n; ++i) {
        if (tbl.v[i].weight == t) return &tbl.v[i];
    }
    return nullptr;
}

const sq::ActKernel* find_act(sq::ActTable tbl, sq::Type t) {
    for (int i = 0; i < tbl.n; ++i) {
        if (tbl.v[i].act == t) return &tbl.v[i];
    }
    return nullptr;
}
#endif

void test_dot_1row_parity(std::mt19937& rng) {
#ifdef STRATA_QUANT_X86_TIERS
    const sq::DotTable t512 = sq::avx512_dot_table();
    const sq::DotTable t2 = sq::avx2_dot_table();

    for (int i = 0; i < t512.n; ++i) {
        const sq::DotKernel& k512 = t512.v[i];
        const sq::DotKernel* k2 = find_dot(t2, k512.weight);
        CHECK(k2 != nullptr, "missing AVX2 reference for %s", k512.name);
        if (k2 == nullptr) continue;

        const sq::TypeInfo* ti = sq::type_info(k512.weight);
        CHECK(ti != nullptr, "missing type_info for %s", k512.name);
        if (ti == nullptr) continue;

        // Zero-length guard check
        float s0 = 123.456f;
        k512.fn(0, &s0, nullptr, nullptr);
        CHECK(s0 == 0.0f, "%s n=0 expected 0.0f, got %g", k512.name, (double) s0);

        // Odd & even block counts + unaligned buffer offset (+3 / +5 bytes)
        const int block_counts[] = {1, 2, 3, 5, 8};
        for (int nb : block_counts) {
            const int n = nb * ti->blck;
            const size_t wb = sq::row_bytes((int) k512.weight, n);
            const size_t ab = sq::row_bytes((int) k512.act, n);
            std::vector<uint8_t> wbuf(wb + 16, 0), abuf(ab + 16, 0);
            uint8_t* wp = wbuf.data() + 3;
            uint8_t* ap = abuf.data() + 5;
            fill_valid_weight_blocks(k512.weight, wp, wb, n, rng);
            fill_valid_act(k512.act, ap, n, rng);

            float r512 = 0.0f, r2 = 0.0f;
            k512.fn(n, &r512, wp, ap);
            k2->fn(n, &r2, wp, ap);
            CHECK(same_f32_bits(r512, r2), "%s nb=%d bit mismatch: avx512=%.9g vs avx2=%.9g",
                  k512.name, nb, (double) r512, (double) r2);
        }
    }
#else
    (void) rng;
#endif
}

void test_dot_x4_parity(std::mt19937& rng) {
#ifdef STRATA_QUANT_X86_TIERS
    const sq::DotX4Table tx4 = sq::avx512_dot_x4_table();
    const sq::DotTable t512 = sq::avx512_dot_table();
    const sq::DotTable t2 = sq::avx2_dot_table();

    for (int i = 0; i < tx4.n; ++i) {
        const sq::DotX4Kernel& kx4 = tx4.v[i];
        const sq::DotKernel* k512 = find_dot(t512, kx4.weight);
        const sq::DotKernel* k2 = find_dot(t2, kx4.weight);
        CHECK(k512 != nullptr && k2 != nullptr, "missing 1-row ref for %s", kx4.name);
        if (k512 == nullptr || k2 == nullptr) continue;

        const sq::TypeInfo* ti = sq::type_info(kx4.weight);
        if (ti == nullptr) continue;

        // Zero-length guard check
        float out0[4] = {1.f, 2.f, 3.f, 4.f};
        kx4.fn(0, out0, nullptr, 0, nullptr);
        CHECK(out0[0] == 0.f && out0[1] == 0.f && out0[2] == 0.f && out0[3] == 0.f,
              "%s n=0 did not zero all 4 outputs", kx4.name);

        // Test odd (1, 3) and even (2, 6) block counts with extra row stride padding
        const int block_counts[] = {1, 2, 3, 6};
        for (int nb : block_counts) {
            const int n = nb * ti->blck;
            const size_t wb = sq::row_bytes((int) kx4.weight, n);
            const size_t stride = wb + 19;  // non-64B-aligned stride to verify unaligned safety
            const size_t ab = sq::row_bytes((int) kx4.act, n);

            std::vector<uint8_t> wbuf(4 * stride + 16, 0), abuf(ab + 16, 0);
            uint8_t* wbase = wbuf.data() + 3;
            uint8_t* ap = abuf.data() + 7;
            for (int r = 0; r < 4; ++r) {
                fill_valid_weight_blocks(kx4.weight, wbase + (size_t) r * stride, wb, n, rng);
            }
            fill_valid_act(kx4.act, ap, n, rng);

            float out4[4] = {};
            kx4.fn(n, out4, wbase, stride, ap);

            for (int r = 0; r < 4; ++r) {
                float ref512 = 0.0f, ref2 = 0.0f;
                k512->fn(n, &ref512, wbase + (size_t) r * stride, ap);
                k2->fn(n, &ref2, wbase + (size_t) r * stride, ap);
                CHECK(same_f32_bits(out4[r], ref512) && same_f32_bits(out4[r], ref2),
                      "%s nb=%d row=%d bit mismatch: x4=%.9g vs 1row512=%.9g vs avx2=%.9g",
                      kx4.name, nb, r, (double) out4[r], (double) ref512, (double) ref2);
            }
        }
    }
#else
    (void) rng;
#endif
}

void test_act_parity(std::mt19937& rng) {
#ifdef STRATA_QUANT_X86_TIERS
    const sq::ActTable a512 = sq::avx512_act_table();
    const sq::ActTable a2 = sq::avx2_act_table();
    const sq::ActTable agen = sq::generic_act_table();

    for (sq::Type t : {sq::Type::Q8_0, sq::Type::Q8_1, sq::Type::Q8_K}) {
        const sq::ActKernel* k512 = find_act(a512, t);
        const sq::ActKernel* kref = (t == sq::Type::Q8_K) ? find_act(agen, t) : find_act(a2, t);
        CHECK(k512 != nullptr && kref != nullptr, "missing act kernel for type %d", (int) t);
        if (k512 == nullptr || kref == nullptr) continue;

        const sq::TypeInfo* ti = sq::type_info(t);
        if (ti == nullptr) continue;

        // Zero-length guard check (must not touch destination or dereference nullptr)
        k512->fn(nullptr, nullptr, 0);
        CHECK(true, "%s k=0 guard", k512->name);

        // All-zeros block (amax == 0)
        {
            const int n = 2 * ti->blck;
            const size_t nb = sq::row_bytes((int) t, n);
            std::vector<float> z((size_t) n, 0.0f);
            std::vector<uint8_t> o512(nb, 0x5A), oref(nb, 0x5A);
            k512->fn(z.data(), o512.data(), n);
            kref->fn(z.data(), oref.data(), n);
            CHECK(std::memcmp(o512.data(), oref.data(), nb) == 0, "%s all-zeros mismatch", k512->name);
        }

        // Tie-breaking sign scan for Q8_K (+amax vs -amax first occurrence)
        if (t == sq::Type::Q8_K) {
            for (int sign_case = 0; sign_case < 2; ++sign_case) {
                const int n = 256;
                const size_t nb = sq::row_bytes((int) t, n);
                std::vector<float> x((size_t) n, 0.25f);
                x[37] = (sign_case == 0) ? 7.5f : -7.5f;
                x[211] = (sign_case == 0) ? -7.5f : 7.5f;
                std::vector<uint8_t> o512(nb, 0), oref(nb, 0);
                k512->fn(x.data(), o512.data(), n);
                kref->fn(x.data(), oref.data(), n);
                CHECK(std::memcmp(o512.data(), oref.data(), nb) == 0,
                      "avx512_q8_K tie-break case %d mismatch", sign_case);
            }
        }

        // Random multi-block + unaligned input float buffer
        {
            const int n = 5 * ti->blck;
            const size_t nb = sq::row_bytes((int) t, n);
            std::normal_distribution<float> nd(0.0f, 3.0f);
            std::vector<float> x((size_t) n + 3, 0.0f);
            for (int i = 0; i < n; ++i) x[(size_t) i + 1] = nd(rng);
            x[17] = -41.5f;

            std::vector<uint8_t> o512(nb, 0), oref(nb, 0);
            k512->fn(x.data() + 1, o512.data(), n);
            kref->fn(x.data() + 1, oref.data(), n);
            CHECK(std::memcmp(o512.data(), oref.data(), nb) == 0, "%s random unaligned mismatch", k512->name);
        }
    }
#else
    (void) rng;
#endif
}

void test_sk_avx512_parity(std::mt19937& rng) {
#if defined(STRATA_SK_X86_TIERS)
    namespace sk = strata::quant::sk;
    const sk::SkCode codes[] = {sk::SkCode::S1_25, sk::SkCode::S2_K, sk::SkCode::S4_K, sk::SkCode::S8_K};
    const size_t nc = 512;  // 2 superblocks of 256
    std::vector<float> xf(nc);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : xf) v = nd(rng);

    std::vector<sk::BlockQ8_1_G64> q_base(nc / sk::SUB_G), q_512(nc / sk::SUB_G);
    sk::base::quantize_q8_1_g64(xf.data(), q_base.data(), nc);
    sk::avx512::quantize_q8_1_g64(xf.data(), q_512.data(), nc);
    CHECK(std::memcmp(q_base.data(), q_512.data(), q_base.size() * sizeof(sk::BlockQ8_1_G64)) == 0,
          "sk::avx512 quantize_q8_1_g64 mismatch vs base");

    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (sk::SkCode code : codes) {
        const size_t sb = sk::superblock_bytes(code);
        const size_t nsb = nc / sk::QK_S;
        std::vector<uint8_t> w(nsb * sb);
        for (size_t s = 0; s < nsb; ++s) {
            uint8_t* b = w.data() + s * sb;
            for (size_t i = 0; i < sb; ++i) b[i] = (uint8_t) byte_dist(rng);
            const uint16_t d = (uint16_t) (0x2C00u | (rng() & 0x03FFu));
            std::memcpy(b, &d, 2);
            for (int g = 0; g < 4; ++g) b[2 + g] = (uint8_t) (1 + (rng() % 255));
        }

        std::vector<float> d_base(nc), d_512(nc);
        sk::base::dequant_sk_row(w.data(), code, d_base.data(), nc);
        sk::avx512::dequant_sk_row(w.data(), code, d_512.data(), nc);
        CHECK(std::memcmp(d_base.data(), d_512.data(), nc * sizeof(float)) == 0,
              "sk::avx512 dequant_sk_row code=%d mismatch vs base", (int) code);

        const float dot_b = sk::base::dot_sk_q8_1_row(w.data(), code, q_base.data(), nc);
        const float dot_5 = sk::avx512::dot_sk_q8_1_row(w.data(), code, q_512.data(), nc);
        CHECK(same_f32_bits(dot_b, dot_5), "sk::avx512 dot_sk_q8_1_row code=%d mismatch: %.9g vs %.9g",
              (int) code, (double) dot_5, (double) dot_b);
    }
#else
    (void) rng;
#endif
}

template <int KB>
void tq_rows_ref_scalar(const int16_t* table, const uint8_t* w, size_t row_bytes, int n,
                        const tq::tq_detail::TqAct* const* a, int nt, float* const* out, int r0, int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 4 * KB;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        float acc[tq::kTqMaxTokens][4] = {};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            const uint8_t* qs = blk + 2;
            const uint64_t wr = tq::tq_detail::tq_wrap<KB>(qs);
            int16_t w16[128];
            for (int step = 0; step < 32; ++step) {
                const uint32_t st = tq::tq_detail::tq_state<KB>(qs, wr, step);
                std::memcpy(w16 + 4 * step, table + 4 * st, 4 * sizeof(int16_t));
            }
            const float dx = tq::tq_detail::tq_half_to_float(tq::tq_detail::tq_ld16(blk));
            for (int t = 0; t < nt; ++t) {
                for (int k = 0; k < 4; ++k) {
                    int32_t s = 0;
                    for (int j = 0; j < 32; ++j) {
                        s += (int32_t) w16[32 * k + j] * (int32_t) a[t]->q[128 * i + 32 * k + j];
                    }
                    const float sc = dx * a[t]->d[4 * i + k];
                    acc[t][k] = std::fmaf((float) s, sc, acc[t][k]);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            out[t][r] = ((acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3])) * (1.0f / 8192.0f);
        }
    }
}

void test_tq_avx512_parity(std::mt19937& rng) {
    // Deterministic 32768 x 4 int16 state table (bounded |w16| <= 16384 as in trellis codebooks)
    std::vector<int16_t> table((tq::tq_detail::kTqStateMask + 1) * 4);
    std::uniform_int_distribution<int> wdist(-16384, 16384);
    for (int16_t& v : table) v = (int16_t) wdist(rng);

    constexpr int kRows = 6;
    constexpr int kN = 384;  // 3 blocks of 128
    std::vector<tq::tq_detail::TqAct> acts(tq::kTqMaxTokens);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::uniform_real_distribution<float> ddist(0.01f, 0.25f);
    const tq::tq_detail::TqAct* aptrs[tq::kTqMaxTokens];
    for (int t = 0; t < tq::kTqMaxTokens; ++t) {
        for (int i = 0; i < kN; ++i) acts[(size_t) t].q[i] = (int16_t) qdist(rng);
        for (int i = 0; i < kN / 32; ++i) acts[(size_t) t].d[i] = ddist(rng);
        aptrs[t] = &acts[(size_t) t];
    }

    auto run_kb = [&](int kb, auto ref_fn) {
        const size_t bsz = (size_t) (2 + 4 * kb);
        const size_t row_bytes = (size_t) (kN / 128) * bsz + 7;  // padded row stride
        std::vector<uint8_t> w((size_t) kRows * row_bytes);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int r = 0; r < kRows; ++r) {
            for (int b = 0; b < kN / 128; ++b) {
                uint8_t* blk = w.data() + (size_t) r * row_bytes + (size_t) b * bsz;
                const uint16_t h = f32_to_f16_simple((bdist(rng) & 1 ? -1.0f : 1.0f) * ddist(rng));
                std::memcpy(blk, &h, 2);
                for (size_t j = 2; j < bsz; ++j) blk[j] = (uint8_t) bdist(rng);
            }
        }

        // Invalid pointers are rejected; valid empty products overwrite with zero.
        {
            std::vector<float> zbuf(kRows, 9.9f);
            float* op[1] = {zbuf.data()};
            tq::tq_detail::tq_rows_avx512(kb, table.data(), nullptr, row_bytes, 0, aptrs, 1, op, 0, kRows);
            const bool untouched = std::all_of(zbuf.begin(), zbuf.end(), [](float v) { return v == 9.9f; });
            CHECK(untouched, "tq_rows_avx512 kb=%d null weights modified outputs", kb);
            tq::tq_detail::tq_rows_avx512(kb, table.data(), w.data(), row_bytes, 0, aptrs, 1, op, 0, kRows);
            const bool all_zero = std::all_of(zbuf.begin(), zbuf.end(), [](float v) { return v == 0.0f; });
            CHECK(all_zero, "tq_rows_avx512 kb=%d n=0 did not zero outputs", kb);
        }

        // Edge case: empty row range r0 == r1 and nt == 0 are safe no-ops
        {
            float sentinel = 42.0f;
            float* op[1] = {&sentinel};
            tq::tq_detail::tq_rows_avx512(kb, table.data(), w.data(), row_bytes, kN, aptrs, 1, op, 2, 2);
            tq::tq_detail::tq_rows_avx512(kb, table.data(), w.data(), row_bytes, kN, aptrs, 0, op, 0, kRows);
            CHECK(sentinel == 42.0f, "tq_rows_avx512 kb=%d empty range modified sentinel", kb);
        }

        for (int nt : {1, 2, 4, 8}) {
            std::vector<float> o_ref((size_t) nt * kRows, -1.0f);
            std::vector<float> o_512((size_t) nt * kRows, -1.0f);
            float* op_ref[tq::kTqMaxTokens];
            float* op_512[tq::kTqMaxTokens];
            for (int t = 0; t < nt; ++t) {
                op_ref[t] = o_ref.data() + (size_t) t * kRows;
                op_512[t] = o_512.data() + (size_t) t * kRows;
            }
            ref_fn(table.data(), w.data(), row_bytes, kN, aptrs, nt, op_ref, 0, 2);
            ref_fn(table.data(), w.data(), row_bytes, kN, aptrs, nt, op_ref, 2, kRows);
            tq::tq_detail::tq_rows_avx512(kb, table.data(), w.data(), row_bytes, kN, aptrs, nt, op_512, 0, 2);
            tq::tq_detail::tq_rows_avx512(kb, table.data(), w.data(), row_bytes, kN, aptrs, nt, op_512, 2, kRows);

            bool exact = true;
            for (size_t idx = 0; idx < o_ref.size(); ++idx) {
                if (!same_f32_bits(o_ref[idx], o_512[idx])) {
                    exact = false;
                    break;
                }
            }
            CHECK(exact, "tq_rows_avx512 kb=%d nt=%d bitwise mismatch vs scalar ref", kb, nt);
        }
    };

    run_kb(8, tq_rows_ref_scalar<8>);
    run_kb(7, tq_rows_ref_scalar<7>);
    run_kb(6, tq_rows_ref_scalar<6>);
    run_kb(5, tq_rows_ref_scalar<5>);
    run_kb(4, tq_rows_ref_scalar<4>);
}

}  // namespace

int main() {
    const sq::Caps& c = sq::caps();
    std::printf("pr19_w2_zen5_quant_test: best_isa=%s avx512=%d vnni=%d\n",
                sq::isa_name(sq::best_isa()), c.avx512, c.avx512_vnni);
    if (!c.avx512 || !c.avx512_vnni) {
        std::printf("pr19_w2_zen5_quant_test: CPU lacks AVX-512+VNNI, skipping AVX-512 execution (PASS)\n");
        return 0;
    }

    std::mt19937 rng(20261206u);
    test_dot_1row_parity(rng);
    test_dot_x4_parity(rng);
    test_act_parity(rng);
    test_sk_avx512_parity(rng);
    test_tq_avx512_parity(rng);

    std::printf("pr19_w2_zen5_quant_test: %d checks passed, %d failures -> %s\n",
                g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
