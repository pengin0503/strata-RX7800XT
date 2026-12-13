// SPDX-License-Identifier: MIT
// Compare the binary host dispatch against the original three-state policy.
#include "strata/kernels/kv_mall_hint.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using namespace strata::kernels;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #expr); \
    return 1; \
} } while (false)

// Exercise the HIP chunk selectors with tagged stand-ins for device symbols.
// Distinct tags catch parity runs which accidentally launch NC=4 on both sides.
namespace hip_chunk {
static int reads;
static bool dpp_on;
static bool rdna3_dpp_attn() { ++reads; return dpp_on; }
template<int M, bool Lane = false, bool Swizzle = false, bool Reduce = false, bool Pl = false, bool Nt = false>
int attn_chunk_kernel() { return M * 100 + (Lane ? 10 : Pl ? 20 : 0) + Nt; }
template<int M, int NC, bool Dpp, bool Nt>
int attn_chunk_kernel_pre75() { return M * 100 + NC * 10 + Nt; }
#include "../src/kernels/cuda/qsa_hip_chunk_dispatch.cuh"

template<int M> int check() {
    for (const bool flag : {false, true}) {
        dpp_on = flag;
        for (int kernel : {-1, 0, 1}) {
            reads = 0;
            const bool dpp = qsa_use_rdna3_dpp(kernel);
            CHECK(reads == (kernel < 0));
            CHECK(dpp == (flag && kernel < 0));
            const bool pre = kernel == 1;
            CHECK(STRATA_ATTN_CHUNK_SEL_NT(M, pre, false, false, dpp)() ==
                  M * 100 + (dpp ? 40 : pre ? 80 : 0));
        }
    }
    CHECK(STRATA_ATTN_LANE_SEL(M, false)() == M * 100 + 10);
    CHECK(STRATA_ATTN_LANE_SEL(M, true)() == M * 100 + 11);
    CHECK(STRATA_ATTN_CHUNK_SEL_NT(M, false, true, true, false)() == M * 100 + 21);
    CHECK(STRATA_ATTN_CHUNK_SEL_NT(M, true, true, true, true)() == M * 100 + 41);
    return 0;
}
#undef STRATA_ATTN_CHUNK_SEL_NT
#undef STRATA_ATTN_LANE_SEL
} // namespace hip_chunk

int main() {
    CHECK(hip_chunk::check<0>() == 0 && hip_chunk::check<1>() == 0 && hip_chunk::check<2>() == 0 &&
          hip_chunk::check<3>() == 0 && hip_chunk::check<4>() == 0);
    constexpr uint64_t cap = kUniversalKvMallSafeCapBytes;
    constexpr uint64_t max = ~uint64_t{0};
    CHECK(estimate_kv_working_set_bytes(-1, 1024, 2, 528) == 0);
    CHECK(estimate_kv_working_set_bytes(INT64_MAX, 1024, 2, 528) == max);
    CHECK(estimate_kv_working_set_bytes(1, INT64_MAX, 4, 528) == max);
    CHECK(estimate_kv_working_set_bytes(1, 1024, 2, max) == max);
    for (const char* flag : {"", "1", "0", "true", "false", "Y", "0"}) {
#ifdef _WIN32
        CHECK(_putenv_s(kEnvUniversalKvMallHint, flag) == 0);
#else
        CHECK(setenv(kEnvUniversalKvMallHint, flag, 1) == 0);
#endif
        const bool enabled = universal_kv_mall_hint_enabled();
        CHECK(!kv_mall_stream_nt(cap - 1));
        CHECK(!kv_mall_stream_nt(cap));
        CHECK(kv_mall_stream_nt(cap + 1) == enabled);
        CHECK(kv_mall_stream_nt(max) == enabled);
        // HD=256: FP16, Q8, Q4, mixed K8/V4. Sweep both sides of the boundary.
        for (int bytes : {1024, 528, 288, 408}) {
            for (int nq : {1, 4, 128}) {
                const int64_t cells = static_cast<int64_t>(cap / (nq * 2 * bytes));
                for (int delta : {-1, 0, 1}) {
                    const auto active = estimate_kv_working_set_bytes(nq, cells + delta, 2, bytes);
                    CHECK(kv_mall_stream_nt(active) ==
                          (select_kv_mall_policy(active) == KvMallPolicy::ColdStreamNT));
                }
            }
        }
    }
    std::puts("kv_mall_dispatch_test: PASS");
}
