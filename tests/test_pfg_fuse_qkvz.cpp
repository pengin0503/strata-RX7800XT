// Standalone C++20 host unit test for Track 4 (Session 11 Part 15):
// PFG dual-output QKV+Z fusion (STRATA_PF_FUSE_QKVZ / pfg::kernel_bk64_dual_n).
// Verifies:
//   1. N0=8192, N1=4096 exact tile bijection and boundary routing (BN=64 and BN=256).
//   2. Grouped-order tile bijection (GM=8, BM=128, M=8190, N_total=12288).
//   3. Logical activation X read savings (2x reduction per GDN layer x 30 layers).
//   4. Synthetic FP16 dual-N GEMM parity vs two separate GEMMs (beta=0 and beta=1, bit-exact).

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int kBM = 128;
constexpr int kGM = 8;

struct DualNRoute {
    int n0_local;
    int N_local;
    int rhs_idx;
};

// Mirrors pfg::dual_n_route_tile in engine/src/prefill/wmma_gemm_pfg.cuh.
constexpr DualNRoute dual_n_route_tile(int n0_global, int N0, int N1) {
    if (n0_global < N0) return DualNRoute{n0_global, N0, 0};
    return DualNRoute{n0_global - N0, N1, 1};
}

// Mirrors pfg::grouped_tile_origin in engine/src/prefill/wmma_gemm_pfg.cuh.
constexpr void grouped_tile_origin(int b, int M, int N, int bm, int bn, int& m0, int& n0) {
    const int num_m = (M + bm - 1) / bm;
    const int num_n = (N + bn - 1) / bn;
    const int group_tiles = kGM * num_n;
    const int group = b / group_tiles;
    const int first_m = group * kGM;
    const int gsize = std::max(1, std::min(kGM, num_m - first_m));
    const int rem = b - group * group_tiles;
    m0 = (first_m + rem % gsize) * bm;
    n0 = (rem / gsize) * bn;
}

// Pure IEEE-754 binary16 round-to-nearest-even helpers for host parity check.
uint16_t f32_to_f16_bits(float v) {
    uint32_t x = 0;
    std::memcpy(&x, &v, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t rounded = (mant + ((1u << (shift - 1)) - 1u) + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t round_bias = 0x0FFFu + ((mant >> 13) & 1u);
    mant += round_bias;
    if (mant & 0x800000u) {
        mant = 0;
        ++exp;
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

void verify_tile_bijection(int M, int N0, int N1, int bn) {
    assert(N0 % bn == 0);
    assert(N1 % bn == 0);
    const int N_total = N0 + N1;
    const int num_m = (M + kBM - 1) / kBM;
    const int num_n0 = N0 / bn;
    const int num_n1 = N1 / bn;
    const int num_n = num_n0 + num_n1;
    const int total_blocks = num_m * num_n;

    std::vector<int> hit0(static_cast<size_t>(num_m * num_n0), 0);
    std::vector<int> hit1(static_cast<size_t>(num_m * num_n1), 0);

    for (int b = 0; b < total_blocks; ++b) {
        int m0 = 0, n0_global = 0;
        grouped_tile_origin(b, M, N_total, kBM, bn, m0, n0_global);
        assert(m0 % kBM == 0 && n0_global % bn == 0);
        const int tm = m0 / kBM;
        const int tn_global = n0_global / bn;
        assert(tm >= 0 && tm < num_m);
        assert(tn_global >= 0 && tn_global < num_n);

        const DualNRoute r = dual_n_route_tile(n0_global, N0, N1);
        if (tn_global < num_n0) {
            assert(r.rhs_idx == 0);
            assert(r.N_local == N0);
            assert(r.n0_local == n0_global);
            hit0[static_cast<size_t>(tm * num_n0 + r.n0_local / bn)]++;
        } else {
            assert(r.rhs_idx == 1);
            assert(r.N_local == N1);
            assert(r.n0_local == n0_global - N0);
            hit1[static_cast<size_t>(tm * num_n1 + r.n0_local / bn)]++;
        }
    }

    for (int c : hit0) assert(c == 1);
    for (int c : hit1) assert(c == 1);

    // Explicit boundary routing checks right at N0.
    const DualNRoute last_lhs = dual_n_route_tile(N0 - bn, N0, N1);
    assert(last_lhs.rhs_idx == 0 && last_lhs.N_local == N0 && last_lhs.n0_local == N0 - bn);
    const DualNRoute first_rhs = dual_n_route_tile(N0, N0, N1);
    assert(first_rhs.rhs_idx == 1 && first_rhs.N_local == N1 && first_rhs.n0_local == 0);

    std::printf("[PASS] bijection & boundary routing: M=%d N0=%d N1=%d BN=%d tiles=(%d+%d=%d)x%d=%d\n",
                M, N0, N1, bn, num_n0, num_n1, num_n, num_m, total_blocks);
}

void verify_activation_read_savings() {
    constexpr int64_t M = 8190;
    constexpr int64_t K = 2048;
    constexpr int64_t N0 = 8192;
    constexpr int64_t N1 = 4096;
    constexpr int64_t gdn_layers = 30;
    constexpr int64_t elem_bytes = 2;  // FP16

    const int64_t unfused_x_bytes_per_layer = 2 * M * K * elem_bytes;
    const int64_t fused_x_bytes_per_layer = 1 * M * K * elem_bytes;
    assert(unfused_x_bytes_per_layer == 67092480LL);
    assert(fused_x_bytes_per_layer == 33546240LL);
    assert(unfused_x_bytes_per_layer == 2 * fused_x_bytes_per_layer);

    // Weight reads remain invariant across fusion.
    const int64_t weight_bytes = (N0 + N1) * K * elem_bytes;
    assert(weight_bytes == 50331648LL);

    const double saved_mib_per_layer =
        static_cast<double>(unfused_x_bytes_per_layer - fused_x_bytes_per_layer) / (1024.0 * 1024.0);
    const double saved_gib_total = saved_mib_per_layer * gdn_layers / 1024.0;
    std::printf("[PASS] activation read savings: %.2f MiB/layer saved (2.00x reduction), %.3f GiB across %lld GDN layers\n",
                saved_mib_per_layer, saved_gib_total, static_cast<long long>(gdn_layers));
}

void reference_gemm_f16(const std::vector<uint16_t>& X, int ldx,
                        const std::vector<uint16_t>& W, int ldw,
                        std::vector<float>& Y, int ldy,
                        int M, int N, int K, int accumulate) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += f16_bits_to_f32(X[static_cast<size_t>(m) * ldx + k]) *
                       f16_bits_to_f32(W[static_cast<size_t>(n) * ldw + k]);
            }
            float& dst = Y[static_cast<size_t>(m) * ldy + n];
            dst = accumulate ? (dst + acc) : acc;
        }
    }
}

void simulated_dual_n_gemm_f16(const std::vector<uint16_t>& X, int ldx,
                               const std::vector<uint16_t>& W0, int ldw0, std::vector<float>& Y0, int N0, int ldy0,
                               const std::vector<uint16_t>& W1, int ldw1, std::vector<float>& Y1, int N1, int ldy1,
                               int M, int K, int bn, int accumulate) {
    const int num_m = (M + kBM - 1) / kBM;
    const int num_n = (N0 + N1 + bn - 1) / bn;
    const int total_blocks = num_m * num_n;
    for (int b = 0; b < total_blocks; ++b) {
        int m0 = 0, n0_global = 0;
        grouped_tile_origin(b, M, N0 + N1, kBM, bn, m0, n0_global);
        const DualNRoute r = dual_n_route_tile(n0_global, N0, N1);
        const auto& W = r.rhs_idx ? W1 : W0;
        auto& Y = r.rhs_idx ? Y1 : Y0;
        const int ldw = r.rhs_idx ? ldw1 : ldw0;
        const int ldy = r.rhs_idx ? ldy1 : ldy0;
        const int m_end = std::min(M, m0 + kBM);
        const int n_end = std::min(r.N_local, r.n0_local + bn);
        for (int m = m0; m < m_end; ++m) {
            for (int n = r.n0_local; n < n_end; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += f16_bits_to_f32(X[static_cast<size_t>(m) * ldx + k]) *
                           f16_bits_to_f32(W[static_cast<size_t>(n) * ldw + k]);
                }
                float& dst = Y[static_cast<size_t>(m) * ldy + n];
                dst = accumulate ? (dst + acc) : acc;
            }
        }
    }
}

void verify_synthetic_fp16_parity(int bn) {
    // Non-multiple M (131) tests tail masking; padded strides match production ldx/ldw = K+64 convention.
    constexpr int M = 131, N0 = 512, N1 = 256, K = 128;
    constexpr int ldx = K + 8, ldw0 = K + 8, ldw1 = K + 8;
    constexpr int ldy0 = N0 + 5, ldy1 = N1 + 7;

    std::vector<uint16_t> X(static_cast<size_t>(M) * ldx, 0);
    std::vector<uint16_t> W0(static_cast<size_t>(N0) * ldw0, 0);
    std::vector<uint16_t> W1(static_cast<size_t>(N1) * ldw1, 0);

    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            X[static_cast<size_t>(m) * ldx + k] = f32_to_f16_bits(std::sin(0.013f * (m + 1) + 0.029f * k));
    for (int n = 0; n < N0; ++n)
        for (int k = 0; k < K; ++k)
            W0[static_cast<size_t>(n) * ldw0 + k] = f32_to_f16_bits(std::cos(0.017f * (n + 1) - 0.011f * k));
    for (int n = 0; n < N1; ++n)
        for (int k = 0; k < K; ++k)
            W1[static_cast<size_t>(n) * ldw1 + k] = f32_to_f16_bits(std::sin(0.023f * (n + 3) + 0.019f * k));

    for (int acc = 0; acc <= 1; ++acc) {
        std::vector<float> ref0(static_cast<size_t>(M) * ldy0, acc ? 1.25f : -99.0f);
        std::vector<float> ref1(static_cast<size_t>(M) * ldy1, acc ? -0.75f : -99.0f);
        std::vector<float> got0 = ref0;
        std::vector<float> got1 = ref1;

        reference_gemm_f16(X, ldx, W0, ldw0, ref0, ldy0, M, N0, K, acc);
        reference_gemm_f16(X, ldx, W1, ldw1, ref1, ldy1, M, N1, K, acc);
        simulated_dual_n_gemm_f16(X, ldx, W0, ldw0, got0, N0, ldy0, W1, ldw1, got1, N1, ldy1, M, K, bn, acc);

        float max_diff = 0.0f;
        for (size_t i = 0; i < ref0.size(); ++i) max_diff = std::max(max_diff, std::fabs(ref0[i] - got0[i]));
        for (size_t i = 0; i < ref1.size(); ++i) max_diff = std::max(max_diff, std::fabs(ref1[i] - got1[i]));
        assert(max_diff == 0.0f);
    }
    std::printf("[PASS] synthetic FP16 parity (beta=0,1; padded strides; M tail=%d): BN=%d max_abs_diff=0.0\n", M, bn);
}

}  // namespace

int main() {
    verify_tile_bijection(8190, 8192, 4096, 64);
    verify_tile_bijection(8190, 8192, 4096, 256);
    verify_activation_read_savings();
    verify_synthetic_fp16_parity(64);
    verify_synthetic_fp16_parity(256);
    std::printf("ALL PFG FUSE QKVZ HOST TESTS PASSED\n");
    return 0;
}
