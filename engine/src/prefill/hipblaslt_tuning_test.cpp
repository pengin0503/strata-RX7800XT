// src/prefill/hipblaslt_tuning_test.cpp - pure CPU unit tests for hipblaslt_tuning.hpp (#6574).
#include "hipblaslt_tuning.hpp"
#include "mmq_resident_sort.hpp"
#include "prefill_env_config.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static int g_fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fails; } } while (0)

int main() {
    using namespace strata::prefill::hipblaslt;

    // parse_cwsr_enable_value
    CHECK(parse_cwsr_enable_value("0\n") == 0);
    CHECK(parse_cwsr_enable_value("  0  ") == 0);
    CHECK(parse_cwsr_enable_value("1\n") == 1);
    CHECK(parse_cwsr_enable_value("-1\n") == 1);
    CHECK(parse_cwsr_enable_value("") == -1);
    CHECK(parse_cwsr_enable_value("abc") == -1);
    CHECK(parse_cwsr_enable_value("0 extra") == -1);

    // cmdline_has_cwsr_disabled
    CHECK(cmdline_has_cwsr_disabled("BOOT_IMAGE=/vmlinuz ro quiet amdgpu.cwsr_enable=0 splash"));
    CHECK(cmdline_has_cwsr_disabled("amdgpu.cwsr_enable=0"));
    CHECK(!cmdline_has_cwsr_disabled("ro quiet amdgpu.cwsr_enable=1"));
    CHECK(!cmdline_has_cwsr_disabled("ro quiet amdgpu.cwsr_enable=01"));
    CHECK(!cmdline_has_cwsr_disabled(""));

    // gfx1103_hipblaslt_cwsr_safe
    CHECK(!gfx1103_hipblaslt_cwsr_safe("gfx1103", true, 1, false));    // Linux gfx1103 with CWSR active -> unsafe
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", true, 0, false));     // Linux gfx1103 with sysfs cwsr_enable=0 -> safe
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", true, 1, true));      // Linux gfx1103 with cmdline disable -> safe
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", true, -1, false));    // unreadable sysfs -> do not falsely block
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1103", false, 1, false));    // Windows -> safe (no KFD CWSR)
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1151", true, 1, false));     // Strix Halo -> untouched
    CHECK(gfx1103_hipblaslt_cwsr_safe("gfx1100", true, 1, false));     // discrete RDNA3 -> untouched

    // hipblaslt_prelaunch_error
    CHECK(hipblaslt_prelaunch_error(1));   // NOT_INITIALIZED
    CHECK(hipblaslt_prelaunch_error(2));   // ALLOC_FAILED
    CHECK(hipblaslt_prelaunch_error(3));   // INVALID_VALUE
    CHECK(hipblaslt_prelaunch_error(8));   // ARCH_MISMATCH
    CHECK(hipblaslt_prelaunch_error(10));  // NOT_SUPPORTED
    CHECK(!hipblaslt_prelaunch_error(0));  // SUCCESS
    CHECK(!hipblaslt_prelaunch_error(5));  // EXECUTION_FAILED (may have written Y)
    CHECK(!hipblaslt_prelaunch_error(6));  // INTERNAL_ERROR (may have written Y)

    // Every call counts, but each cached key touches the diagnostic set only once.
    {
        struct Shapes {
            int attempts = 0;
            void emplace(InputType, int, int, int, int) { ++attempts; }
        } shapes;
        uint64_t count = 0;
        FallbackRecord contiguous, padded;
        for (int i = 0; i < 10000; ++i)
            contiguous.note(count, shapes, InputType::f16, 512, 3072, 3072, 3072);
        CHECK(count == 10000 && shapes.attempts == 1);
        padded.note(count, shapes, InputType::f16, 512, 3072, 3072, 3072);
        contiguous.note(count, shapes, InputType::f16, 512, 3072, 3072, 3072);
        CHECK(count == 10002 && shapes.attempts == 2);
    }

    // TuningTable load & closest lookup
    {
        const auto tmp = std::filesystem::temp_directory_path() / "strata_hipblaslt_tuning_test.txt";
        {
            std::ofstream out(tmp);
            out << "# test table\n"
                << "STRATA_HIPBLASLT_TUNING_V1 gfx1103 100200\n"
                << "f16 2560 2560 2560 1024 42\n"
                << "f16 2560 2560 2560 4096 99\n";
        }
        TuningTable tbl;
        std::string err;
        CHECK(tbl.load(tmp.string(), "gfx1103", 100200, err));
        CHECK(tbl.rows().size() == 2);
        const TuningRow* r1 = tbl.closest(InputType::f16, 2560, 2560, 2560, 2000);
        CHECK(r1 != nullptr && r1->solution_id == 42);
        const TuningRow* r2 = tbl.closest(InputType::f16, 2560, 2560, 2560, 3500);
        CHECK(r2 != nullptr && r2->solution_id == 99);
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
    }

    // ScopedRunEnv: dynamic per-run snapshot, nested restore, and thread-local isolation
    {
        namespace ec = strata::prefill::env_cfg;
        auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        const char* keys[] = {
            "STRATA_WMMA_GEMM", "STRATA_WMMA_GEMM_V2", "STRATA_RDNA3_WMMA_SWIZZLE", "STRATA_WMMA_BF16",
            "STRATA_PF_GEMM", "STRATA_PF_PAD", "STRATA_PF_SWITCH_MIN_T", "STRATA_DENSE_MMQ",
            "STRATA_DBG_NAN", "STRATA_F16_RANGE", "STRATA_COLD_TRACE",
            "STRATA_PF_SHARED_PFG", "STRATA_PF_W16_CACHE_MIB"
        };
        for (const char* k : keys) set_env(k, nullptr);

        CHECK(ec::active_run_env() == nullptr);
        {
            set_env("STRATA_WMMA_GEMM", "0");
            set_env("STRATA_RDNA3_WMMA_SWIZZLE", "1");  // explicit STRATA_WMMA_GEMM=0 must win
            set_env("STRATA_WMMA_BF16", "0");
            set_env("STRATA_PF_GEMM", "1");
            set_env("STRATA_PF_PAD", "1");
            set_env("STRATA_PF_SWITCH_MIN_T", "256");
            set_env("STRATA_DENSE_MMQ", "1");
            set_env("STRATA_DBG_NAN", "0");
            set_env("STRATA_PF_SHARED_PFG", "0");
            set_env("STRATA_PF_W16_CACHE_MIB", "0");

            const ec::ScopedRunEnv outer;
            const auto* s1 = ec::active_run_env();
            CHECK(s1 != nullptr);
            CHECK(!s1->wmma_v2 && !s1->wmma_on && !s1->wmma_bf16_on);
            CHECK(s1->pf_gemm_on && s1->pf_pad_on && s1->pf_switch_min_t == 256);
            CHECK(s1->dense_mmq_on);
            CHECK(s1->dbg_nan_set && !s1->dbg_nan);
            CHECK(!s1->shared_pfg_on && s1->shared_pfg_is_zero);
            CHECK(s1->w16_cache_set && !s1->w16_cache_nonzero);

            // Thread-local isolation: another thread sees nullptr
            bool other_null = false;
            std::thread t([&]() { other_null = (ec::active_run_env() == nullptr); });
            t.join();
            CHECK(other_null);

            // Nested scope captures mutated env vars, and outer is restored on exit
            set_env("STRATA_WMMA_GEMM", nullptr);
            set_env("STRATA_WMMA_GEMM_V2", "1");
            set_env("STRATA_WMMA_BF16", nullptr);
            set_env("STRATA_PF_SHARED_PFG", "1");
            set_env("STRATA_PF_W16_CACHE_MIB", "512");
            {
                const ec::ScopedRunEnv inner;
                const auto* s2 = ec::active_run_env();
                CHECK(s2 != nullptr && s2 != s1);
                CHECK(s2->wmma_v2 && s2->wmma_on && s2->wmma_bf16_on);
                CHECK(s2->shared_pfg_on && !s2->shared_pfg_is_zero);
                CHECK(s2->w16_cache_set && s2->w16_cache_nonzero);
            }
            CHECK(ec::active_run_env() == s1);
        }
        CHECK(ec::active_run_env() == nullptr);
        for (const char* k : keys) set_env(k, nullptr);
    }

    // Layer-major division-free / branch-hoisted MoE scatter parity (Delta-KLD = 0.0)
    {
        namespace md = strata::prefill::detail;
        std::vector<int32_t> fill;
        for (const int n_exp : {8, 64, 256}) {
            for (const int k : {1, 2, 8}) {
                for (const int tokens : {0, 1, 17, 129}) {
                    const int64_t routes = static_cast<int64_t>(tokens) * k;
                    std::vector<int32_t> ids32(static_cast<size_t>(routes));
                    std::vector<uint8_t> ids8(static_cast<size_t>(routes));
                    std::vector<float> weights(static_cast<size_t>(routes));
                    std::vector<int32_t> cnt(static_cast<size_t>(n_exp), 0);
                    for (int64_t i = 0; i < routes; ++i) {
                        const int32_t e = static_cast<int32_t>((i * 37 + (i / k) * 13) % n_exp);
                        ids32[static_cast<size_t>(i)] = e;
                        ids8[static_cast<size_t>(i)] = static_cast<uint8_t>(e);
                        weights[static_cast<size_t>(i)] = 0.01f * static_cast<float>((i % 97) + 1);
                        ++cnt[static_cast<size_t>(e)];
                    }
                    std::vector<int32_t> off(static_cast<size_t>(n_exp) + 1, 0);
                    for (int e = 0; e < n_exp; ++e) off[static_cast<size_t>(e) + 1] = off[static_cast<size_t>(e)] + cnt[static_cast<size_t>(e)];

                    // Reference division loop
                    std::vector<int32_t> ref_tok(static_cast<size_t>(routes), -1), ref_idx(static_cast<size_t>(routes), -1);
                    std::vector<float> ref_w(static_cast<size_t>(routes), -1.0f);
                    std::vector<int32_t> ref_fill(off.begin(), off.end() - 1);
                    for (int64_t i = 0; i < routes; ++i) {
                        const int32_t p = ref_fill[static_cast<size_t>(ids32[static_cast<size_t>(i)])]++;
                        ref_tok[static_cast<size_t>(p)] = static_cast<int32_t>(i / k);
                        ref_w[static_cast<size_t>(p)] = weights[static_cast<size_t>(i)];
                        ref_idx[static_cast<size_t>(p)] = static_cast<int32_t>(i);
                    }

                    std::vector<int32_t> got_tok32(static_cast<size_t>(routes), -1), got_tok8(static_cast<size_t>(routes), -1);
                    std::vector<float> got_w32(static_cast<size_t>(routes), -1.0f), got_w8(static_cast<size_t>(routes), -1.0f);
                    std::vector<int32_t> got_idx32(static_cast<size_t>(routes), -1), got_idx8(static_cast<size_t>(routes), -1);

                    md::mmq_lm_scatter_rows(ids32.data(), weights.data(), tokens, k, off, fill, got_tok32.data(), got_w32.data());
                    md::mmq_lm_scatter_rows(ids8.data(), weights.data(), tokens, k, off, fill, got_tok8.data(), got_w8.data());
                    md::mmq_lm_scatter_route_idx(ids32.data(), static_cast<int32_t>(routes), off, fill, got_idx32.data());
                    md::mmq_lm_scatter_route_idx(ids8.data(), static_cast<int32_t>(routes), off, fill, got_idx8.data());

                    CHECK(got_tok32 == ref_tok && got_tok8 == ref_tok);
                    CHECK(got_w32 == ref_w && got_w8 == ref_w);
                    CHECK(got_idx32 == ref_idx && got_idx8 == ref_idx);
                }
            }
        }
    }

    if (g_fails == 0) std::printf("hipblaslt_tuning_test: ok\n");
    return g_fails == 0 ? 0 : 1;
}
