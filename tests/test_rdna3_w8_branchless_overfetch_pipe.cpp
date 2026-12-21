#include "../engine/src/prefill/rdna3_w8_branchless_overfetch_pipe_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace w8 = strata::prefill::w8_overfetch;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}

uint32_t lcg_next(uint32_t& s) noexcept {
    s = s * 1664525u + 1013904223u;
    return s;
}

float lcg_uniform(uint32_t& s, float lo, float hi) noexcept {
    const float u = static_cast<float>(lcg_next(s) >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

bool float_bit_equal(float a, float b) noexcept {
    uint32_t ua = 0;
    uint32_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

void test_contracts_and_kill_switch() {
    check(w8::kW8CuCount == 60, "CU count == 60");
    check(w8::kW8WaveSize == 32, "Wave size == 32");
    check(w8::kW8PipelineStages == 2, "2-stage double-buffered pipeline");
    check(w8::kW8MaxScratchBytes == 0, "SCR == 0 B contract");
    check(w8::kDefaultNativeH11pOverfetchContract.is_valid(), "native_h11p contract valid");
    check(w8::kDefaultMuseMatrixOverfetchContract.is_valid(), "muse_matrix contract valid");

    // Env parser unit checks (default ON, only explicit "0" disables).
    check(w8::parse_w8_branchless_overfetch_env(nullptr), "env nullptr defaults ON");
    check(w8::parse_w8_branchless_overfetch_env(""), "env empty defaults ON");
    check(w8::parse_w8_branchless_overfetch_env("1"), "env '1' ON");
    check(w8::parse_w8_branchless_overfetch_env("true"), "env 'true' ON");
    check(!w8::parse_w8_branchless_overfetch_env("0"), "env '0' OFF");
    check(w8::parse_w8_branchless_overfetch_env("00"), "env '00' stays ON");

    // Verify uncached runtime env kill-switch via setenv/unsetenv.
    ::unsetenv("STRATA_W8_BRANCHLESS_OVERFETCH");
    check(w8::w8_branchless_overfetch_enabled_uncached(), "unsetenv -> enabled");
    ::setenv("STRATA_W8_BRANCHLESS_OVERFETCH", "0", 1);
    check(!w8::w8_branchless_overfetch_enabled_uncached(), "setenv 0 -> disabled");
    ::setenv("STRATA_W8_BRANCHLESS_OVERFETCH", "1", 1);
    check(w8::w8_branchless_overfetch_enabled_uncached(), "setenv 1 -> enabled");
    ::unsetenv("STRATA_W8_BRANCHLESS_OVERFETCH");
}

void test_clamp_stage_branchless() {
    check(w8::rdna3_clamp_stage_branchless(0u, 0u) == 0u, "clamp(0,0)==0");
    check(w8::rdna3_clamp_stage_branchless(1u, 0u) == 0u, "clamp(1,0)==0");
    check(w8::rdna3_clamp_stage_branchless(1u, 6u) == 1u, "clamp(1,6)==1");
    check(w8::rdna3_clamp_stage_branchless(6u, 6u) == 6u, "clamp(6,6)==6");
    check(w8::rdna3_clamp_stage_branchless(7u, 6u) == 6u, "clamp(7,6)==6");
    check(w8::rdna3_clamp_stage_branchless(std::numeric_limits<uint32_t>::max(), 63u) == 63u,
          "clamp(UINT32_MAX,63)==63");
    // Host fallback wait is a safe no-op.
    w8::rdna3_wait_vmcnt_stage1();
    ++g_pass;
}

void test_pipeline_zero_stages() {
    uint32_t fetches = 0u;
    uint32_t computes = 0u;
    w8::BranchlessOverfetchPipeline2Stage<uint32_t> pipe{};
    pipe.run(
        0u,
        [&](uint32_t s) {
            ++fetches;
            return s;
        },
        [&](uint32_t, uint32_t) { ++computes; });
    check(fetches == 0u && computes == 0u, "num_stages==0 performs no fetch or compute");
}

void test_gemm_bit_exact_and_oob_sentinel() {
    constexpr int TILE_M = 8;
    constexpr int TILE_N = 8;
    constexpr int TILE_K = 4;
    constexpr int GUARD_ELEMS = 64;
    constexpr float kSentinel = 1.2345679e30f;

    const std::vector<uint32_t> stage_counts = {1u, 2u, 3u, 7u, 16u, 64u};

    for (uint32_t num_stages : stage_counts) {
        const std::size_t K = static_cast<std::size_t>(num_stages) * static_cast<std::size_t>(TILE_K);
        const std::size_t lda = K + static_cast<std::size_t>(GUARD_ELEMS);
        const std::size_t ldb = static_cast<std::size_t>(TILE_N);
        const std::size_t ldc = static_cast<std::size_t>(TILE_N);

        // Allocate A and B with trailing sentinel guard regions.
        std::vector<float> A(static_cast<std::size_t>(TILE_M) * lda, kSentinel);
        std::vector<float> B((K + static_cast<std::size_t>(GUARD_ELEMS)) * ldb, kSentinel);

        uint32_t seed = 0x13572468u ^ (num_stages * 2654435761u);
        for (int m = 0; m < TILE_M; ++m) {
            for (std::size_t k = 0; k < K; ++k) {
                A[static_cast<std::size_t>(m) * lda + k] = lcg_uniform(seed, -1.5f, 1.5f);
            }
        }
        for (std::size_t k = 0; k < K; ++k) {
            for (int n = 0; n < TILE_N; ++n) {
                B[k * ldb + static_cast<std::size_t>(n)] = lcg_uniform(seed, -1.5f, 1.5f);
            }
        }

        // Strict OOB check on the pipeline itself: track max fetched stage and
        // verify sentinel guard slot is never read.
        uint32_t max_fetched_stage = 0u;
        uint32_t oob_violations = 0u;
        uint32_t computed_count = 0u;
        uint64_t ref_sum = 0u;
        uint64_t brl_sum = 0u;
        std::vector<uint32_t> stage_payload(static_cast<std::size_t>(num_stages) + 1u, 0xDEADBEEFu);
        for (uint32_t s = 0u; s < num_stages; ++s) {
            stage_payload[s] = (s + 1u) * 97u;
        }
        {
            w8::BranchlessOverfetchPipeline2Stage<uint32_t> pipe{};
            pipe.run(
                num_stages,
                [&](uint32_t s) {
                    if (s >= num_stages) {
                        ++oob_violations;
                    }
                    if (s > max_fetched_stage) {
                        max_fetched_stage = s;
                    }
                    return stage_payload[s];
                },
                [&](uint32_t s, uint32_t val) {
                    if (val == 0xDEADBEEFu || val != stage_payload[s]) {
                        ++oob_violations;
                    }
                    ++computed_count;
                    brl_sum += static_cast<uint64_t>(val) * static_cast<uint64_t>(s + 3u);
                });
        }
        {
            w8::BranchlessOverfetchPipeline2Stage<uint32_t> pipe{};
            pipe.run_branched_reference(
                num_stages,
                [&](uint32_t s) { return stage_payload[s]; },
                [&](uint32_t s, uint32_t val) {
                    ref_sum += static_cast<uint64_t>(val) * static_cast<uint64_t>(s + 3u);
                });
        }

        char msg[128];
        std::snprintf(msg, sizeof(msg), "OOB guard clean for num_stages=%u", num_stages);
        check(oob_violations == 0u && max_fetched_stage == num_stages - 1u, msg);
        std::snprintf(msg, sizeof(msg), "computed count == num_stages (%u)", num_stages);
        check(computed_count == num_stages, msg);
        std::snprintf(msg, sizeof(msg), "pipeline checksum exact for num_stages=%u", num_stages);
        check(brl_sum == ref_sum, msg);

        // Compare branched reference vs branchless on BOTH NativeH11p and MuseMatrix.
        std::vector<float> C_ref(static_cast<std::size_t>(TILE_M) * ldc, 0.0f);
        std::vector<float> C_h11p(static_cast<std::size_t>(TILE_M) * ldc, 0.0f);
        std::vector<float> C_muse(static_cast<std::size_t>(TILE_M) * ldc, 0.0f);
        std::vector<float> C_kill(static_cast<std::size_t>(TILE_M) * ldc, 0.0f);

        w8::tiled_gemm_overfetch_f32<TILE_M, TILE_N, TILE_K>(
            A.data(), lda, B.data(), ldb, C_ref.data(), ldc, num_stages,
            w8::ProjectionPath::NativeH11p, /*use_branchless=*/false);
        w8::tiled_gemm_projection_native_h11p<TILE_M, TILE_N, TILE_K>(
            A.data(), lda, B.data(), ldb, C_h11p.data(), ldc, num_stages,
            /*use_branchless=*/true);
        w8::tiled_gemm_projection_muse_matrix<TILE_M, TILE_N, TILE_K>(
            A.data(), lda, B.data(), ldb, C_muse.data(), ldc, num_stages,
            /*use_branchless=*/true);
        w8::tiled_gemm_projection_native_h11p<TILE_M, TILE_N, TILE_K>(
            A.data(), lda, B.data(), ldb, C_kill.data(), ldc, num_stages,
            /*use_branchless=*/false);

        bool exact_h11p = true;
        bool exact_muse = true;
        bool exact_kill = true;
        double max_abs_diff = 0.0;
        for (std::size_t i = 0; i < C_ref.size(); ++i) {
            if (!float_bit_equal(C_ref[i], C_h11p[i])) {
                exact_h11p = false;
            }
            if (!float_bit_equal(C_ref[i], C_muse[i])) {
                exact_muse = false;
            }
            if (!float_bit_equal(C_ref[i], C_kill[i])) {
                exact_kill = false;
            }
            const double d = std::fabs(static_cast<double>(C_ref[i]) - static_cast<double>(C_h11p[i]));
            if (d > max_abs_diff) {
                max_abs_diff = d;
            }
            // Sentinel contamination would produce values ~1e30.
            if (!std::isfinite(C_h11p[i]) || std::fabs(C_h11p[i]) > 1e6f) {
                exact_h11p = false;
            }
            if (!std::isfinite(C_muse[i]) || std::fabs(C_muse[i]) > 1e6f) {
                exact_muse = false;
            }
        }

        std::snprintf(msg, sizeof(msg), "native_h11p bit-exact (0.0 diff) num_stages=%u", num_stages);
        check(exact_h11p && max_abs_diff == 0.0, msg);
        std::snprintf(msg, sizeof(msg), "muse_matrix bit-exact (0.0 diff) num_stages=%u", num_stages);
        check(exact_muse, msg);
        std::snprintf(msg, sizeof(msg), "kill-switch fallback bit-exact num_stages=%u", num_stages);
        check(exact_kill, msg);
    }
}

void test_guard_page_sentinel_untouched() {
    // Place valid stage data in buffer followed by sentinel values representing
    // an unmapped/guard page; verify every overfetch reads strictly <= last_stage.
    constexpr uint32_t kNumStages = 7u;
    constexpr uint32_t kSentinel = 0xCAFEBABEu;
    std::vector<uint32_t> mem(static_cast<std::size_t>(kNumStages) + 8u, kSentinel);
    for (uint32_t i = 0u; i < kNumStages; ++i) {
        mem[i] = 1000u + i;
    }

    uint32_t sentinel_reads = 0u;
    uint32_t last_stage_fetches = 0u;
    w8::BranchlessOverfetchPipeline2Stage<uint32_t> pipe{};
    pipe.run(
        kNumStages,
        [&](uint32_t addr) {
            if (addr >= kNumStages) {
                ++sentinel_reads;
                return kSentinel;
            }
            if (addr == kNumStages - 1u) {
                ++last_stage_fetches;
            }
            return mem[addr];
        },
        [&](uint32_t stage, uint32_t val) {
            if (val != 1000u + stage) {
                ++sentinel_reads;
            }
        });

    check(sentinel_reads == 0u, "guard page sentinel never read");
    // Once for stage=5 prefetching 6, and once for stage=6 overfetching clamped 6.
    check(last_stage_fetches == 2u, "final stage clamped and overfetched twice");
}

}  // namespace

int main() {
    test_contracts_and_kill_switch();
    test_clamp_stage_branchless();
    test_pipeline_zero_stages();
    test_gemm_bit_exact_and_oob_sentinel();
    test_guard_page_sentinel_untouched();

    std::printf("test_rdna3_w8_branchless_overfetch_pipe: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
