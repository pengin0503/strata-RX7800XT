// Track 9 (s11p28) verification test: CPU PLE AVX2 bridge runtime wiring.
//
// Standalone build & run (scalar and AVX2+FMA):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I. -Iengine/src -Iengine/src/kernels/cpu -Iengine/src/prefill -Iengine/src/kernels/hip -Iengine/src/q4lite tests/test_cpu_ple_runtime_wiring_s11p28.cpp -o /tmp/test_t9_s11p28 && /tmp/test_t9_s11p28
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -mavx2 -mfma -I. -Iengine/src -Iengine/src/kernels/cpu -Iengine/src/prefill -Iengine/src/kernels/hip -Iengine/src/q4lite tests/test_cpu_ple_runtime_wiring_s11p28.cpp -o /tmp/test_t9_s11p28_avx2 && /tmp/test_t9_s11p28_avx2
//
// Linked with q4_ple.cpp:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -DSTRATA_TEST_LINK_Q4_PLE -I. -Iengine/include -Iengine/src -Iengine/src/kernels/cpu -Iengine/src/prefill -Iengine/src/kernels/hip -Iengine/src/q4lite engine/src/q4lite/q4_ple.cpp tests/test_cpu_ple_runtime_wiring_s11p28.cpp -o /tmp/test_t9_s11p28_linked && /tmp/test_t9_s11p28_linked

#include "engine/src/kernels/cpu/ple_avx2_wired_bridge.hpp"

#ifdef STRATA_TEST_LINK_Q4_PLE
#include "strata/q4lite/q4_ple.hpp"
namespace strata::q4lite {
bool ple_avx2_gather_enabled() noexcept;
const char* ple_avx2_gather_backend_name() noexcept;
void ple_gather_dequant_q4_0(const uint8_t* embd_table,
                             size_t row_bytes,
                             const int32_t* token_ids,
                             size_t num_tokens,
                             size_t dim,
                             const float* row_scales,
                             float* out) noexcept;
void ple_gather_dequant_iq4_nl(const uint8_t* embd_table,
                               size_t row_bytes,
                               const int32_t* token_ids,
                               size_t num_tokens,
                               size_t dim,
                               const float* row_scales,
                               float* out) noexcept;
}  // namespace strata::q4lite
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool approx_eq(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol * (1.0f + std::max(std::fabs(a), std::fabs(b)));
}

void test_bridge_dispatch_and_kill_switch() {
    namespace pb = strata::kernels::cpu::ple_bridge;

    ::unsetenv("STRATA_PLE_AVX2_GATHER");
    assert(pb::ple_avx2_gather_enabled());
    assert(pb::parse_ple_avx2_gather_env(nullptr));
    assert(pb::parse_ple_avx2_gather_env(""));
    assert(pb::parse_ple_avx2_gather_env("1"));
    assert(pb::parse_ple_avx2_gather_env("01"));
    assert(!pb::parse_ple_avx2_gather_env("0"));

    ::setenv("STRATA_PLE_AVX2_GATHER", "0", 1);
    assert(!pb::ple_avx2_gather_enabled());
    ::unsetenv("STRATA_PLE_AVX2_GATHER");

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    static_assert(pb::kHaveAvx2Fma, "Expected AVX2+FMA backend enabled");
#else
    static_assert(!pb::kHaveAvx2Fma, "Expected scalar fallback backend");
#endif
    std::printf("s11p28: backend=%s have_avx2_fma=%d\n",
                pb::kActiveBackendName, pb::kHaveAvx2Fma ? 1 : 0);
}

void test_ple_gather_q4_0_and_iq4_nl() {
    namespace pb = strata::kernels::cpu::ple_bridge;
    namespace t9 = strata::kernels::cpu::track9;

    constexpr size_t kNumRows = 12;
    constexpr size_t kDim = 128;
    constexpr size_t kBlocksPerRow = kDim / t9::kBlockElems;
    constexpr size_t kRowBytes = kBlocksPerRow * sizeof(t9::block_q4_0_t);

    std::vector<uint8_t> table(kNumRows * kRowBytes, 0);
    for (size_t r = 0; r < kNumRows; ++r) {
        for (size_t b = 0; b < kBlocksPerRow; ++b) {
            uint8_t* blk = table.data() + r * kRowBytes + b * 18;
            const uint16_t d = (b & 1) ? 0x3800u : 0x3C00u;  // 0.5 / 1.0 in FP16
            std::memcpy(blk, &d, sizeof(d));
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = static_cast<uint8_t>((r * 3 + b + j) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((r * 5 + b + j + 7) & 0x0Fu);
                blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    const int32_t token_ids[7] = {0, 11, 4, 9, 2, 7, 1};
    const float row_scales[7] = {1.0f, -0.5f, 0.25f, 1.5f, -1.25f, 0.75f, 0.5f};

    std::vector<float> q4_default(kDim, 0.0f);
    std::vector<float> q4_forced_scalar(kDim, 0.0f);
    std::vector<float> q4_ref(kDim, 0.0f);

    ::unsetenv("STRATA_PLE_AVX2_GATHER");
    pb::ple_gather_dequant_q4_0(table.data(), kRowBytes, token_ids, 7, kDim, row_scales, q4_default.data());
    ::setenv("STRATA_PLE_AVX2_GATHER", "0", 1);
    pb::ple_gather_dequant_q4_0(table.data(), kRowBytes, token_ids, 7, kDim, row_scales, q4_forced_scalar.data());
    ::unsetenv("STRATA_PLE_AVX2_GATHER");
    t9::ple_gather_dequant_q4_0_scalar(table.data(), kRowBytes, token_ids, 7, kDim, row_scales, q4_ref.data());

    for (size_t i = 0; i < kDim; ++i) {
        assert(approx_eq(q4_default[i], q4_ref[i], 1e-5f));
        assert(approx_eq(q4_forced_scalar[i], q4_ref[i], 0.0f));
    }

    std::vector<float> iq4_default(kDim, 0.0f);
    std::vector<float> iq4_ref(kDim, 0.0f);
    pb::ple_gather_dequant_iq4_nl(table.data(), kRowBytes, token_ids, 7, kDim, row_scales, iq4_default.data());
    t9::ple_gather_dequant_iq4_nl_scalar(table.data(), kRowBytes, token_ids, 7, kDim, row_scales, iq4_ref.data());
    for (size_t i = 0; i < kDim; ++i) {
        assert(approx_eq(iq4_default[i], iq4_ref[i], 1e-4f));
    }

    // Null/zero safety check.
    pb::ple_gather_dequant_q4_0(nullptr, kRowBytes, token_ids, 7, kDim, row_scales, q4_default.data());
    pb::ple_gather_dequant_iq4_nl(table.data(), kRowBytes, token_ids, 0, kDim, row_scales, iq4_default.data());
}

void test_cold_expert_dot_parity() {
    namespace pb = strata::kernels::cpu::ple_bridge;
    namespace t9 = strata::kernels::cpu::track9;

    for (size_t n_blocks : {size_t(0), size_t(1), size_t(2), size_t(7), size_t(16)}) {
        std::vector<t9::block_iq4_nl_t> x(n_blocks);
        std::vector<t9::block_q8_0_t> y(n_blocks);
        for (size_t b = 0; b < n_blocks; ++b) {
            x[b].d = (b % 3 == 0) ? 0x3C00u : 0x3800u;
            y[b].d = (b % 2 == 0) ? 0x3C00u : 0xB800u;  // 1.0 / -0.5
            for (int j = 0; j < 16; ++j) {
                x[b].qs[j] = static_cast<uint8_t>(((b + j * 3) & 0x0Fu) | (((b * 2 + j + 5) & 0x0Fu) << 4));
            }
            for (int j = 0; j < 32; ++j) {
                y[b].qs[j] = static_cast<int8_t>((static_cast<int>(b + j * 7) % 31) - 15);
            }
        }
        const float got = pb::cold_expert_dot_iq4nl_q8_0(x.data(), y.data(), n_blocks);
        const float ref = t9::cold_expert_dot_iq4nl_q8_0_scalar(x.data(), y.data(), n_blocks);
        assert(approx_eq(got, ref, 1e-4f));
    }
}

#ifdef STRATA_TEST_LINK_Q4_PLE
void test_linked_q4_ple_runtime() {
    namespace q4 = strata::q4lite;
    namespace t9 = strata::kernels::cpu::track9;

    ::unsetenv("STRATA_PLE_AVX2_GATHER");
    std::printf("s11p28 linked q4_ple: enabled=%d backend=%s\n",
                q4::ple_avx2_gather_enabled() ? 1 : 0,
                q4::ple_avx2_gather_backend_name());

    // Verify existing PleHash ABI and behavior remain intact.
    q4::PleHash hash;
    hash.init(3, 8, 64, 1024, 42, 0, 0);
    assert(hash.n_heads == 16);
    assert(hash.total_rows > 0);
    const int32_t ctx[2] = {0, 1};
    const int32_t tok[3] = {5, 6, 7};
    uint32_t rows[3 * 16] = {};
    hash.rows(tok, 3, ctx, rows);
    for (uint32_t r : rows) {
        assert(r < hash.total_rows);
    }

    constexpr size_t kNumRows = 8;
    constexpr size_t kDim = 64;
    constexpr size_t kRowBytes = (kDim / t9::kBlockElems) * sizeof(t9::block_q4_0_t);
    std::vector<uint8_t> table(kNumRows * kRowBytes, 0);
    for (size_t r = 0; r < kNumRows; ++r) {
        for (size_t b = 0; b < kDim / t9::kBlockElems; ++b) {
            uint8_t* blk = table.data() + r * kRowBytes + b * 18;
            const uint16_t d = 0x3C00u;
            std::memcpy(blk, &d, sizeof(d));
            for (int j = 0; j < 16; ++j) {
                blk[2 + j] = static_cast<uint8_t>(((r + b + j) & 0x0Fu) | (((r + j + 9) & 0x0Fu) << 4));
            }
        }
    }
    const int32_t ids[4] = {0, 2, 5, 7};
    const float scales[4] = {1.0f, 0.5f, -0.25f, 2.0f};
    std::vector<float> out_q4(kDim, 0.0f), ref_q4(kDim, 0.0f);
    std::vector<float> out_iq4(kDim, 0.0f), ref_iq4(kDim, 0.0f);

    q4::ple_gather_dequant_q4_0(table.data(), kRowBytes, ids, 4, kDim, scales, out_q4.data());
    t9::ple_gather_dequant_q4_0_scalar(table.data(), kRowBytes, ids, 4, kDim, scales, ref_q4.data());
    q4::ple_gather_dequant_iq4_nl(table.data(), kRowBytes, ids, 4, kDim, scales, out_iq4.data());
    t9::ple_gather_dequant_iq4_nl_scalar(table.data(), kRowBytes, ids, 4, kDim, scales, ref_iq4.data());

    for (size_t i = 0; i < kDim; ++i) {
        assert(approx_eq(out_q4[i], ref_q4[i], 1e-5f));
        assert(approx_eq(out_iq4[i], ref_iq4[i], 1e-4f));
    }

    ::setenv("STRATA_PLE_AVX2_GATHER", "0", 1);
    assert(!q4::ple_avx2_gather_enabled());
    assert(std::strcmp(q4::ple_avx2_gather_backend_name(), "scalar-fallback") == 0);
    ::unsetenv("STRATA_PLE_AVX2_GATHER");
}
#endif

}  // namespace

int main() {
    test_bridge_dispatch_and_kill_switch();
    test_ple_gather_q4_0_and_iq4_nl();
    test_cold_expert_dot_parity();
#ifdef STRATA_TEST_LINK_Q4_PLE
    test_linked_q4_ple_runtime();
#endif
    std::printf("PASS: CPU PLE AVX2 runtime wiring (s11p28)\n");
    return 0;
}
