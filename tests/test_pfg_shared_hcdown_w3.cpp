#include "../engine/src/prefill/pfg_shared_hcdown_w3_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::prefill::pfg_w3;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Compile-time static checks for XOR swizzle bijection and 32-bank conflict freedom.
constexpr bool static_verify_xor_swizzle() {
    // 1) Bijection + self-inverse over all rows [0, 64) and cols [0, 64)
    for (int r = 0; r < kW3TileBm; ++r) {
        bool seen[kW3Bk] = {};
        for (int c = 0; c < kW3Bk; ++c) {
            const int sc = pfg_lds_xor_swizzle_col(r, c);
            if (sc < 0 || sc >= kW3Bk) return false;
            if (seen[sc]) return false;
            seen[sc] = true;
            if (pfg_lds_xor_swizzle_col(r, sc) != c) return false;
        }
    }
    // 2) Row-wise uint4 access: 8 chunks hit all 32 LDS banks with 0 conflicts
    for (int r = 0; r < kW3TileBm; ++r) {
        bool bank_used[kW3LdsBanks] = {};
        for (int chunk = 0; chunk < kW3ChunksPerRow; ++chunk) {
            const int b0 = pfg_lds_bank_for_uint16(r, chunk * kW3VecElems);
            for (int off = 0; off < kW3BanksPerChunk; ++off) {
                const int b = (b0 + off) & (kW3LdsBanks - 1);
                if (bank_used[b]) return false;
                bank_used[b] = true;
            }
        }
    }
    // 3) Column-wise uint4 access: 8 consecutive rows hit all 32 LDS banks with 0 conflicts
    for (int r_base = 0; r_base < kW3TileBm; r_base += 8) {
        for (int chunk = 0; chunk < kW3ChunksPerRow; ++chunk) {
            bool bank_used[kW3LdsBanks] = {};
            for (int dr = 0; dr < 8; ++dr) {
                const int b0 = pfg_lds_bank_for_uint16(r_base + dr, chunk * kW3VecElems);
                for (int off = 0; off < kW3BanksPerChunk; ++off) {
                    const int b = (b0 + off) & (kW3LdsBanks - 1);
                    if (bank_used[b]) return false;
                    bank_used[b] = true;
                }
            }
        }
    }
    return true;
}

static_assert(static_verify_xor_swizzle(), "XOR swizzle must be bijective and 0-bank-conflict across 32 banks");

void test_env_gate() {
    unsetenv("STRATA_PF_PFG_W3");
    check(!pfg_w3_enabled(), "STRATA_PF_PFG_W3 must default to 0 (false)");

    setenv("STRATA_PF_PFG_W3", "0", 1);
    check(!pfg_w3_enabled(), "STRATA_PF_PFG_W3=0 must be false");

    setenv("STRATA_PF_PFG_W3", "1", 1);
    check(pfg_w3_enabled(), "STRATA_PF_PFG_W3=1 must be true");

    unsetenv("STRATA_PF_PFG_W3");
    std::printf("[PASS] env gate STRATA_PF_PFG_W3 default=0, toggle 0/1 ok\n");
}

void test_xor_swizzle_runtime() {
    int max_row_conflicts = 0;
    int max_col_conflicts = 0;
    for (int r = 0; r < kW3TileBm; ++r) {
        std::array<int, kW3LdsBanks> cnt{};
        for (int chunk = 0; chunk < kW3ChunksPerRow; ++chunk) {
            const int b0 = pfg_lds_bank_for_uint16(r, chunk * kW3VecElems);
            for (int off = 0; off < kW3BanksPerChunk; ++off) {
                ++cnt[(b0 + off) & (kW3LdsBanks - 1)];
            }
        }
        for (int c : cnt) max_row_conflicts = std::max(max_row_conflicts, c - 1);
    }
    for (int r_base = 0; r_base < kW3TileBm; r_base += 8) {
        for (int chunk = 0; chunk < kW3ChunksPerRow; ++chunk) {
            std::array<int, kW3LdsBanks> cnt{};
            for (int dr = 0; dr < 8; ++dr) {
                const int b0 = pfg_lds_bank_for_uint16(r_base + dr, chunk * kW3VecElems);
                for (int off = 0; off < kW3BanksPerChunk; ++off) {
                    ++cnt[(b0 + off) & (kW3LdsBanks - 1)];
                }
            }
            for (int c : cnt) max_col_conflicts = std::max(max_col_conflicts, c - 1);
        }
    }
    check(max_row_conflicts == 0, "Row-wise LDS bank conflicts != 0");
    check(max_col_conflicts == 0, "Column-wise LDS bank conflicts != 0");
    check(kW3TileLdsBytes <= kW3MaxLdsBytes, "W3 LDS exceeds 28 KiB");
    std::printf("[PASS] XOR swizzle: bijective, self-inverse, row_conflicts=%d, col_conflicts=%d, LDS=%d B (<= %d B)\n",
                max_row_conflicts, max_col_conflicts, kW3TileLdsBytes, kW3MaxLdsBytes);
}

void test_shared_sigmoid_epilogue() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> d_val(-3.5f, 3.5f);
    std::uniform_real_distribution<float> d_sg(-12.0f, 12.0f);

    double worst_err = 0.0;
    for (int M : {64, 53}) {
        constexpr int N = 64;
        std::vector<float> shared(static_cast<size_t>(M) * N);
        std::vector<float> sg(static_cast<size_t>(M));
        std::vector<float> out(static_cast<size_t>(M) * N, -999.0f);
        for (float& v : shared) v = d_val(rng);
        for (int t = 0; t < M; ++t) sg[t] = d_sg(rng);
        if (M >= 5) {
            sg[0] = -100.0f;
            sg[1] = 100.0f;
            sg[2] = 0.0f;
            sg[3] = -10.0f;
            sg[4] = 10.0f;
        }

        pfg_shared_epilogue_sigmoid_tile_w3(shared.data(), sg.data(), out.data(), M, N, N, N);

        for (int t = 0; t < M; ++t) {
            const double g_ref = (sg[t] < -88.0f) ? 0.0
                               : (sg[t] > 88.0f) ? 1.0
                               : 1.0 / (1.0 + std::exp(-static_cast<double>(sg[t])));
            for (int n = 0; n < N; ++n) {
                const double ref = static_cast<double>(shared[t * N + n]) * g_ref;
                const double err = std::abs(static_cast<double>(out[t * N + n]) - ref);
                worst_err = std::max(worst_err, err);
                const float scalar_val = pfg_shared_epilogue_sigmoid_w3(shared[t * N + n], sg[t]);
                check(scalar_val == out[t * N + n], "Scalar vs tile epilogue mismatch");
            }
        }
    }
    check(worst_err < 1e-6, "Fused sigmoid epilogue max_err >= 1e-6");
    std::printf("[PASS] fused sigmoid(sg) epilogue parity: max_err=%.3e (< 1e-6) on M=64 & tail M=53\n", worst_err);
}

// Simulates the BK=64 XOR-swizzled LDS staging path on host to verify staging + epilogue parity.
void run_hcdown_swizzled_sim(
    const uint16_t* X, int ldx,
    const uint16_t* Wd, const uint16_t* Wi,
    int nd, int ni,
    uint16_t* lo_bf16, float* inj,
    int M, int K, float inv_hc) {
    const int N = nd + ni;
    std::vector<uint16_t> sA(kW3TileBm * kW3Bk);
    std::vector<uint16_t> sB(kW3TileBn * kW3Bk);

    for (int m0 = 0; m0 < M; m0 += kW3TileBm) {
        for (int n0 = 0; n0 < N; n0 += kW3TileBn) {
            std::vector<float> acc(kW3TileBm * kW3TileBn, 0.0f);
            for (int k0 = 0; k0 < K; k0 += kW3Bk) {
                for (int r = 0; r < kW3TileBm; ++r) {
                    const int gm = std::min(m0 + r, M - 1);
                    for (int c = 0; c < kW3Bk; ++c) {
                        const int sc = pfg_lds_xor_swizzle_col(r, c);
                        sA[r * kW3Bk + sc] = X[static_cast<size_t>(gm) * ldx + k0 + c];
                    }
                }
                for (int r = 0; r < kW3TileBn; ++r) {
                    const int gn = std::min(n0 + r, N - 1);
                    const uint16_t* w_row = (gn < nd)
                        ? (Wd + static_cast<size_t>(gn) * K)
                        : (Wi + static_cast<size_t>(gn - nd) * K);
                    for (int c = 0; c < kW3Bk; ++c) {
                        const int sc = pfg_lds_xor_swizzle_col(r, c);
                        sB[r * kW3Bk + sc] = w_row[k0 + c];
                    }
                }
                for (int r = 0; r < kW3TileBm; ++r) {
                    for (int n = 0; n < kW3TileBn; ++n) {
                        float sum = acc[r * kW3TileBn + n];
                        for (int c = 0; c < kW3Bk; ++c) {
                            const float a = pfg_w3_bf16_to_f32(sA[r * kW3Bk + pfg_lds_xor_swizzle_col(r, c)]);
                            const float b = pfg_w3_bf16_to_f32(sB[n * kW3Bk + pfg_lds_xor_swizzle_col(n, c)]);
                            sum = std::fma(a, b, sum);
                        }
                        acc[r * kW3TileBn + n] = sum;
                    }
                }
            }
            for (int r = 0; r < kW3TileBm; ++r) {
                const int gm = m0 + r;
                if (gm >= M) continue;
                for (int n = 0; n < kW3TileBn; ++n) {
                    const int gn = n0 + n;
                    if (gn >= N) continue;
                    const float v = acc[r * kW3TileBn + n];
                    if (gn < nd) {
                        lo_bf16[static_cast<size_t>(gm) * nd + gn] =
                            pfg_w3_f32_to_bf16_rn(pfg_w3_silu(v * inv_hc));
                    } else {
                        inj[static_cast<size_t>(gm) * ni + (gn - nd)] = v;
                    }
                }
            }
        }
    }
}

void test_hcdown_silu_case(int M, int N, int K, int nd) {
    const int ni = N - nd;
    const float inv_hc = 0.25f;
    std::mt19937 rng(1337u + static_cast<unsigned>(M));
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<uint16_t> X(static_cast<size_t>(M) * K);
    std::vector<uint16_t> Wd(static_cast<size_t>(nd) * K);
    std::vector<uint16_t> Wi(static_cast<size_t>(ni) * K);
    for (uint16_t& v : X) v = pfg_w3_f32_to_bf16_rn(dist(rng));
    for (uint16_t& v : Wd) v = pfg_w3_f32_to_bf16_rn(dist(rng));
    for (uint16_t& v : Wi) v = pfg_w3_f32_to_bf16_rn(dist(rng));

    std::vector<uint16_t> lo_ref(static_cast<size_t>(M) * nd, 0);
    std::vector<float> inj_ref(static_cast<size_t>(M) * ni, 0.0f);
    std::vector<uint16_t> lo_sim(static_cast<size_t>(M) * nd, 0);
    std::vector<float> inj_sim(static_cast<size_t>(M) * ni, 0.0f);

    pfg_hcdown_silu_w3_tile_ref(X.data(), K, Wd.data(), Wi.data(), nd, ni, lo_ref.data(), inj_ref.data(), M, K, inv_hc);
    run_hcdown_swizzled_sim(X.data(), K, Wd.data(), Wi.data(), nd, ni, lo_sim.data(), inj_sim.data(), M, K, inv_hc);

    double max_lo_err = 0.0;
    double max_inj_err = 0.0;
    for (size_t i = 0; i < lo_ref.size(); ++i) {
        const float r = pfg_w3_bf16_to_f32(lo_ref[i]);
        const float s = pfg_w3_bf16_to_f32(lo_sim[i]);
        max_lo_err = std::max(max_lo_err, static_cast<double>(std::abs(r - s)));
    }
    for (size_t i = 0; i < inj_ref.size(); ++i) {
        max_inj_err = std::max(max_inj_err, static_cast<double>(std::abs(inj_ref[i] - inj_sim[i])));
    }

    // Also verify against independent double-precision reference.
    double max_lo_f64_err = 0.0;
    double max_inj_f64_err = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            const uint16_t* w_row = (n < nd) ? (Wd.data() + n * K) : (Wi.data() + (n - nd) * K);
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(pfg_w3_bf16_to_f32(X[m * K + k])) *
                       static_cast<double>(pfg_w3_bf16_to_f32(w_row[k]));
            }
            if (n < nd) {
                const double x = acc * inv_hc;
                const double silu = (x < -88.0) ? 0.0 : x / (1.0 + std::exp(-x));
                const float sim = pfg_w3_bf16_to_f32(lo_sim[m * nd + n]);
                max_lo_f64_err = std::max(max_lo_f64_err, std::abs(static_cast<double>(sim) - silu));
            } else {
                max_inj_f64_err = std::max(max_inj_f64_err, std::abs(static_cast<double>(inj_sim[m * ni + (n - nd)]) - acc));
            }
        }
    }

    check(max_lo_err == 0.0, "hcdown_silu lo_bf16 sim vs ref mismatch");
    check(max_inj_err < 1e-6, "hcdown_silu inj sim vs ref mismatch");
    check(max_lo_f64_err < 5e-3, "hcdown_silu lo_bf16 vs fp64 exceeds BF16 rounding bound");
    check(max_inj_f64_err < 1e-5, "hcdown_silu inj vs fp64 exceeds tolerance");
    std::printf("[PASS] hcdown_silu M=%d N=%d K=%d (nd=%d, ni=%d): sim_vs_ref lo=%.2e inj=%.2e, vs_f64 lo=%.2e inj=%.2e\n",
                M, N, K, nd, ni, max_lo_err, max_inj_err, max_lo_f64_err, max_inj_f64_err);
}

} // namespace

int main() {
    test_env_gate();
    test_xor_swizzle_runtime();
    test_shared_sigmoid_epilogue();
    test_hcdown_silu_case(64, 64, 128, 48);
    test_hcdown_silu_case(53, 64, 128, 48);

    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL TRACK 4 PFG W3 HOST TESTS PASSED.\n");
    return 0;
}
