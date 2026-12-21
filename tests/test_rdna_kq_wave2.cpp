// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Host unit test for engine/src/kernels/hip/rdna_kq_wave2_gfx1101.hpp
// Verifies:
//   1. STRATA_RDNA_KQ_W2 default=0 and strict "1" opt-in parsing.
//   2. T=1 QKV+Z (8192+4096) and Q+K+V (3-proj) row bijection + non-mult-8 tails.
//   3. 1-row/warp, 0 B LDS, SCR = 0 B, NT=false, >=4 blocks/CU on 2048+ rows.
//   4. Bit-exact (0 ULP, memcmp == 0) Q4_K (12) & Q5_K (13) parity vs unfused.

#include "../engine/src/kernels/hip/rdna_kq_wave2_gfx1101.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace strata::kernels::kq_w2;

// Deterministic xorshift32 PRNG (no <random> overhead or lib differences).
struct Rng {
    uint32_t s = 0x12345678u;
    uint32_t next() noexcept {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    uint8_t next_u8() noexcept { return static_cast<uint8_t>(next() & 0xFFu); }
};

uint16_t f32_to_f16_simple(float f) noexcept {
    // Simple IEEE-754 binary32 -> binary16 (normal values, round-to-nearest-even).
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int32_t exp   = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant       = u & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    mant = (mant + 0x00001000u) >> 13;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant & 0x03FFu));
}

void fill_weights(std::vector<uint8_t>& w, int type, int rows, int n_in, Rng& rng) {
    const int bb  = kq_block_bytes(type);
    const int nsb = n_in / kSuperblockElems;
    w.resize(static_cast<size_t>(rows) * static_cast<size_t>(nsb) * static_cast<size_t>(bb));
    for (size_t i = 0; i < w.size(); ++i) w[i] = rng.next_u8();
    // Put well-behaved finite FP16 d and dmin into each superblock header.
    for (int r = 0; r < rows; ++r) {
        for (int sb = 0; sb < nsb; ++sb) {
            uint8_t* b = w.data() + (static_cast<size_t>(r) * nsb + sb) * bb;
            const uint16_t d    = f32_to_f16_simple(0.005f + 0.001f * static_cast<float>(rng.next() & 15u));
            const uint16_t dmin = f32_to_f16_simple(0.002f + 0.001f * static_cast<float>(rng.next() & 7u));
            std::memcpy(b + 0, &d, sizeof(d));
            std::memcpy(b + 2, &dmin, sizeof(dmin));
        }
    }
}

void fill_xq8(std::vector<HostQ81Block>& x, int n_in, Rng& rng) {
    const int nblocks = n_in / kQ81Elems;
    x.resize(static_cast<size_t>(nblocks));
    for (int i = 0; i < nblocks; ++i) {
        x[i].d_f16 = f32_to_f16_simple(0.01f + 0.002f * static_cast<float>(rng.next() & 7u));
        x[i].s_f16 = 0u;
        for (int k = 0; k < 32; ++k) {
            x[i].qs[k] = static_cast<int8_t>(static_cast<int>(rng.next() & 0x7Fu) - 64);
        }
    }
}

void verify_bijection(const KqW2Plan& p) {
    assert(p.valid);
    assert(p.rows_per_warp == 1);
    assert(p.lds_bytes == 0);
    assert(p.scratch_bytes == 0);
    assert(!p.use_nt_loads);

    std::vector<int> hit0(static_cast<size_t>(p.r0), 0);
    std::vector<int> hit1(static_cast<size_t>(p.r1), 0);
    std::vector<int> hit2(static_cast<size_t>(p.r2), 0);

    int valid_count = 0;
    for (int bid = 0; bid < p.total_blocks; ++bid) {
        // Every block must map strictly to a single projection.
        int block_proj = -1;
        for (int warp = 0; warp < kWarpsPerBlock; ++warp) {
            const KqW2Mapping m = map_block_warp_to_proj_row(p, bid, warp);
            assert(m.proj_idx >= 0 && m.proj_idx < p.n_projections);
            if (block_proj < 0) block_proj = m.proj_idx;
            else assert(m.proj_idx == block_proj);
            if (m.valid) {
                ++valid_count;
                if (m.proj_idx == 0) { assert(m.local_row >= 0 && m.local_row < p.r0); hit0[m.local_row]++; }
                if (m.proj_idx == 1) { assert(m.local_row >= 0 && m.local_row < p.r1); hit1[m.local_row]++; }
                if (m.proj_idx == 2) { assert(m.local_row >= 0 && m.local_row < p.r2); hit2[m.local_row]++; }
            }
        }
    }
    assert(valid_count == p.total_rows);
    for (int c : hit0) assert(c == 1);
    for (int c : hit1) assert(c == 1);
    for (int c : hit2) assert(c == 1);
}

void verify_bit_exact_case(int type, int r0, int r1, int r2, int n_in, Rng& rng, const char* label) {
    const KqW2Plan p = plan_kq_w2(type, r0, r1, r2, n_in, 1);
    verify_bijection(p);

    std::vector<uint8_t> w0, w1, w2;
    fill_weights(w0, type, r0, n_in, rng);
    fill_weights(w1, type, r1, n_in, rng);
    if (r2 > 0) fill_weights(w2, type, r2, n_in, rng);

    std::vector<HostQ81Block> x;
    fill_xq8(x, n_in, rng);

    // Unfused reference
    std::vector<float> ref0(r0, 0.0f), ref1(r1, 0.0f), ref2(r2 > 0 ? r2 : 0, 0.0f);
    for (int r = 0; r < r0; ++r) ref0[r] = rdna_kq_row_host_t1(type, w0.data(), x.data(), n_in, r);
    for (int r = 0; r < r1; ++r) ref1[r] = rdna_kq_row_host_t1(type, w1.data(), x.data(), n_in, r);
    for (int r = 0; r < r2; ++r) ref2[r] = rdna_kq_row_host_t1(type, w2.data(), x.data(), n_in, r);

    // Fused wave2 execution
    std::vector<float> got0(r0, -1.0f), got1(r1, -1.0f), got2(r2 > 0 ? r2 : 0, -1.0f);
    const KqW2Args args{
        w0.data(), got0.data(), r0, p.b0,
        w1.data(), got1.data(), r1, p.b1,
        (r2 > 0 ? w2.data() : nullptr), (r2 > 0 ? got2.data() : nullptr), r2
    };
    const bool ok = run_kq_w2_fused_host(p, args, x.data(), n_in);
    assert(ok);

    // Bitwise equality (0 ULP, memcmp == 0)
    assert(std::memcmp(ref0.data(), got0.data(), ref0.size() * sizeof(float)) == 0);
    assert(std::memcmp(ref1.data(), got1.data(), ref1.size() * sizeof(float)) == 0);
    if (r2 > 0) {
        assert(std::memcmp(ref2.data(), got2.data(), ref2.size() * sizeof(float)) == 0);
    }
    std::printf("PASS [bit-exact 0 ULP] %s (type=%d, %d+%d+%d=%d rows, %d blocks, %.2f blk/CU, xq8_saved=%d)\n",
                label, type, r0, r1, r2, p.total_rows, p.total_blocks, p.blocks_per_cu, p.xq8_reads_saved);
}

void test_env_default_and_parsing() {
    unsetenv("STRATA_RDNA_KQ_W2");
    assert(!kq_w2_enabled());
    assert(!env_enabled_value(nullptr));
    assert(!env_enabled_value(""));
    assert(!env_enabled_value("0"));
    assert(!env_enabled_value("2"));
    assert(!env_enabled_value("true"));
    assert(env_enabled_value("1"));
    setenv("STRATA_RDNA_KQ_W2", "1", 1);
    assert(kq_w2_enabled());
    setenv("STRATA_RDNA_KQ_W2", "0", 1);
    assert(!kq_w2_enabled());
    unsetenv("STRATA_RDNA_KQ_W2");
    std::printf("PASS [env] STRATA_RDNA_KQ_W2 default=0 and strict '1' opt-in\n");
}

void test_planner_rejections_and_occupancy() {
    // Reject non-T=1, invalid types, unaligned n_in, bad rows
    assert(!plan_kq_w2(kTypeQ4K, 8192, 4096, 0, 2048, 2).valid);
    assert(!plan_kq_w2(kTypeQ4K, 8192, 4096, 0, 2048, 0).valid);
    assert(!plan_kq_w2(14,       8192, 4096, 0, 2048, 1).valid); // Q6_K rejected
    assert(!plan_kq_w2(kTypeQ4K, 8192, 4096, 0, 255,  1).valid); // not mult 256
    assert(!plan_kq_w2(kTypeQ4K, 0,    4096, 0, 2048, 1).valid);
    assert(!plan_kq_w2(kTypeQ4K, 8192, 0,    0, 2048, 1).valid);
    assert(!plan_kq_w2(kTypeQ4K, 8192, 4096, -1, 2048, 1).valid);

    // Production QKV+Z (8192+4096 = 12,288 rows)
    const KqW2Plan qkvz = plan_kq_w2(kTypeQ4K, 8192, 4096, 0, 2048, 1);
    verify_bijection(qkvz);
    assert(qkvz.total_rows == 12288);
    assert(qkvz.total_blocks == 1536);
    assert(qkvz.b0 == 1024 && qkvz.b1 == 1536);
    assert(qkvz.xq8_reads_saved == 1);
    assert(qkvz.min_proj_blocks_per_cu >= static_cast<double>(kMinBlocksPerCuOn2048));

    // Production Q+K+V (2048+2048+2048 = 6144 rows)
    const KqW2Plan qkv_sym = plan_kq_w2(kTypeQ5K, 2048, 2048, 2048, 2048, 1);
    verify_bijection(qkv_sym);
    assert(qkv_sym.total_rows == 6144);
    assert(qkv_sym.total_blocks == 768);
    assert(qkv_sym.xq8_reads_saved == 2);
    assert(qkv_sym.min_proj_blocks_per_cu >= static_cast<double>(kMinBlocksPerCuOn2048));

    // Asymmetric Q+K+V (2048+512+512)
    const KqW2Plan qkv_gqa = plan_kq_w2(kTypeQ4K, 2048, 512, 512, 2048, 1);
    verify_bijection(qkv_gqa);
    assert(qkv_gqa.total_rows == 3072);
    assert(qkv_gqa.total_blocks == 384);
    assert(qkv_gqa.xq8_reads_saved == 2);
    assert(qkv_gqa.blocks_per_cu >= 4.0);

    // Non-multiple-of-8 tail bijection
    const KqW2Plan tail = plan_kq_w2(kTypeQ5K, 2049, 513, 514, 2048, 1);
    verify_bijection(tail);
    assert(tail.total_blocks == 257 + 65 + 65);

    std::printf("PASS [planner/bijection] QKV+Z (8192+4096), Q+K+V (sym & GQA), tail bijection, 1-row/warp invariant\n");
}

}  // namespace

int main() {
    test_env_default_and_parsing();
    test_planner_rejections_and_occupancy();

    Rng rng;
    // Fast bit-exact checks covering Q4_K (12) and Q5_K (13), 2-proj & 3-proj, aligned & unaligned tails
    verify_bit_exact_case(kTypeQ4K, 64, 32, 0,  512, rng, "Q4_K QKV+Z scaled");
    verify_bit_exact_case(kTypeQ5K, 64, 32, 0,  512, rng, "Q5_K QKV+Z scaled");
    verify_bit_exact_case(kTypeQ4K, 37, 19, 13, 512, rng, "Q4_K Q+K+V tail");
    verify_bit_exact_case(kTypeQ5K, 37, 19, 13, 512, rng, "Q5_K Q+K+V tail");
    verify_bit_exact_case(kTypeQ4K, 128, 64, 64, 1024, rng, "Q4_K Q+K+V 1024-in");
    verify_bit_exact_case(kTypeQ5K, 128, 64, 64, 1024, rng, "Q5_K Q+K+V 1024-in");

    std::printf("ALL TESTS PASSED\n");
    return 0;
}
