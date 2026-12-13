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

int main() {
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
