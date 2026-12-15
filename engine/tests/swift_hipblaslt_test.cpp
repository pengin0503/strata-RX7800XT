#include "../src/prefill/swift_hipblaslt.hpp"
#include "../src/prefill/prefill_env_config.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <set>
#include <tuple>

using namespace strata::prefill::hipblaslt;

int main() {
    int failures = 0;
#define CHECK(test) do { if (!(test)) { ++failures; std::fprintf(stderr, "line %d: %s\n", __LINE__, #test); } } while (0)
    // Synthetic IDs are used only to check selection. No GPU library or live file.
    const auto run = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() / ("strata-swift-lt-" + std::to_string(run));
    if (!std::filesystem::create_directory(dir)) return 1;
    const auto path = dir / "shapes.txt";
    {
        std::ofstream out(path);
        out << "STRATA_HIPBLASLT_TUNING_V1 gfx1101 100500\n"
               "f16 8192 2048 8192 8192 1\n"
               "f16 8192 2048 8192 16384 2\n"
               "f16 2048 4096 2048 16384 3\n"
               "f16 512 2048 512 8192 4\n"
               "bf16 512 2048 512 8192 5\n"
               "bf16 512 2048 1024 8192 6\n"   // different ldy
               "bf16 2560 320 2560 8192 7\n";   // Flash-Next
    }
    TuningTable table;
    std::string err;
    CHECK(table.load(path.string(), "gfx1101", 100500, err));
    std::filesystem::remove(path);

    // Check is_swift_shape coverage for QKV/O/GDN/MoE/HC shapes
    CHECK(is_swift_shape(InputType::f16, 8192, 2048));
    CHECK(is_swift_shape(InputType::f16, 1024, 2048));
    CHECK(is_swift_shape(InputType::f16, 2048, 8192));
    CHECK(is_swift_shape(InputType::bf16, 4096, 2048));
    CHECK(is_swift_shape(InputType::bf16, 2048, 4096));
    CHECK(is_swift_shape(InputType::bf16, 1024, 2048));
    CHECK(is_swift_shape(InputType::bf16, 2048, 512));
    CHECK(!is_swift_shape(InputType::bf16, 2560, 320));

    std::set<std::tuple<int, int>> kept;
    auto resolve = [&](SwiftShape shape, int tokens) {
        const auto* row = table.closest(shape.type, shape.n, shape.k, shape.n, tokens);
        CHECK(row && kept.emplace(tokens, row->solution_id).second);
    };
    for (const char* flag : {"0", "1oops", ""}) {
        SwiftWarm s;
        s.configure("gfx1101", 100500, table, flag, "1");
        CHECK(!s.enabled && s.probe);
        s.prepare(table, 8192, resolve);
    }
    SwiftWarm wrong_gpu, wrong_version;
    wrong_gpu.configure("gfx1100", 100500, table, "1", "1");
    wrong_version.configure("gfx1101", 100501, table, "1", "1");
    CHECK(!wrong_gpu.enabled && !wrong_version.enabled);
    SwiftWarm s;
    s.configure("gfx1101:xnack-", 100500, table, "1", nullptr);
    CHECK(s.enabled && !s.probe);
    for (auto n : {-1, 0, 32769}) s.prepare(table, n, resolve);
    CHECK(kept.empty());
    s.prepare(table, 16384, resolve);
    s.prepare(table, 16384, resolve); // do not warm a second time
    CHECK(kept.size() == 4 && kept.count({16384, 2}) && !kept.count({16384, 1}));
    s.prepare(table, 6153, resolve);  // irregular tail: do not round the actual T
    CHECK(kept.size() == 8 && kept.count({6153, 1}) && !kept.count({8192, 1}));
    CHECK(kept.count({6153, 4}) && kept.count({6153, 5}) && !kept.count({6153, 6}));
    // Each distinct width has four matching descriptors. The ninth width
    // falls through to normal resolution; it cannot grow the warm cache.
    for (int i = 2; i < SwiftWarm::kMaxWarmLengths; ++i) {
        s.prepare(table, 8000 + i, resolve);
        CHECK(kept.size() == static_cast<size_t>(4 * (i + 1)));
    }
    const size_t at_cap = kept.size();
    s.prepare(table, 8033, resolve);
    CHECK(kept.size() == at_cap);

    // V2 table cross-version compatibility on ROCm 10.2+ (>= 100500) + 32K chunk & MoE/GDN shapes
    const auto v2_path = dir / "shapes_v2.txt";
    {
        std::ofstream out(v2_path);
        out << "STRATA_HIPBLASLT_TUNING_V2 gfx1101 100500\n"
               "f16 1024 2048 1024 32768 11 Cijk_Alik_Bljk_HHS_BH_MT64x128\n"
               "f16 2048 8192 2048 16384 12 Cijk_Alik_Bljk_HHS_BH_MT128x128\n"
               "bf16 4096 2048 4096 32768 13 Cijk_Alik_Bljk_BBS_BH_MT128x128\n"
               "bf16 2048 512 2048 16384 14 Cijk_Alik_Bljk_BBS_BH_MT64x64\n";
    }
    TuningTable v2_table;
    CHECK(v2_table.load(v2_path.string(), "gfx1101", 100502, err));
    std::filesystem::remove(v2_path);
    std::filesystem::remove(dir);

    SwiftWarm v2_warm;
    v2_warm.configure("gfx1101:xnack-", 100502, v2_table, "1", "1");
    CHECK(v2_warm.enabled && v2_warm.probe);
    std::set<std::tuple<int, int>> v2_kept;
    v2_warm.prepare(v2_table, 32768, [&](SwiftShape shape, int tokens) {
        const auto* row = v2_table.closest(shape.type, shape.n, shape.k, shape.n, tokens);
        CHECK(row && v2_kept.emplace(tokens, row->solution_id).second);
    });
    CHECK(v2_kept.size() == 4);
    CHECK(v2_kept.count({32768, 11}) && v2_kept.count({32768, 12}) &&
          v2_kept.count({32768, 13}) && v2_kept.count({32768, 14}));

    // Re-configuring SwiftWarm with incompatible arch/version must clear stale enabled/probe flags
    v2_warm.configure("gfx1100", 100502, v2_table, "1", "1");
    CHECK(!v2_warm.enabled && !v2_warm.probe);
    CHECK(!v2_version_compatible(100499, 100500));
    CHECK(!v2_version_compatible(100500, 100499));
    CHECK(v2_version_compatible(100500, 100502));

#if !defined(_WIN32)
    // Dynamic std::getenv verification for prefill_env_config.hpp (zero static caching, =0/false/off/no parsing)
    namespace env_cfg = strata::prefill::env_cfg;
    unsetenv("STRATA_PLE_COPY_STREAM_GENERIC");
    unsetenv("STRATA_PF_FUSED_BATCH_REL");
    unsetenv("STRATA_PREFILL_COPY_WAIT_DEDUPE");
    unsetenv("STRATA_PLE_WARM_CHUNK");
    unsetenv("STRATA_PF_BATCH");
    setenv("STRATA_PLE_COPY_STREAM_GENERIC", "1", 1);
    CHECK(env_cfg::ple_copy_stream_generic_on());
    setenv("STRATA_PLE_COPY_STREAM_GENERIC", "false", 1);
    CHECK(!env_cfg::ple_copy_stream_generic_on());
    setenv("STRATA_PLE_COPY_STREAM_GENERIC", "true", 1);
    CHECK(env_cfg::ple_copy_stream_generic_on());
    setenv("STRATA_PLE_COPY_STREAM_GENERIC", "0", 1);
    CHECK(!env_cfg::ple_copy_stream_generic_on());
    setenv("STRATA_PF_FUSED_BATCH_REL", "ON", 1);
    CHECK(env_cfg::pf_fused_batch_rel());
    setenv("STRATA_PF_FUSED_BATCH_REL", "OFF", 1);
    CHECK(!env_cfg::pf_fused_batch_rel());
    setenv("STRATA_PLE_WARM_CHUNK", "2048", 1);
    CHECK(env_cfg::ple_warm_chunk() == 2048);
    setenv("STRATA_PLE_WARM_CHUNK", "false", 1);
    CHECK(env_cfg::ple_warm_chunk() == 0);
    setenv("STRATA_PF_BATCH", "32", 1);
    CHECK(env_cfg::pf_batch_override() == 32);
    setenv("STRATA_PF_BATCH", "0", 1);
    CHECK(env_cfg::pf_batch_override() == 0);
    unsetenv("STRATA_PLE_COPY_STREAM_GENERIC");
    unsetenv("STRATA_PF_FUSED_BATCH_REL");
    unsetenv("STRATA_PREFILL_COPY_WAIT_DEDUPE");
    unsetenv("STRATA_PLE_WARM_CHUNK");
    unsetenv("STRATA_PF_BATCH");
    // Preserve STRATA_HC_Q8=0 / STRATA_KV_FP8=0 default-OFF and dynamic std::getenv invariants
    unsetenv("STRATA_HC_Q8");
    unsetenv("STRATA_KV_FP8");
    CHECK(!env_cfg::hc_q8_enabled());
    CHECK(!env_cfg::kv_fp8_enabled());
    setenv("STRATA_HC_Q8", "1", 1);
    setenv("STRATA_KV_FP8", "1", 1);
    CHECK(env_cfg::hc_q8_enabled());
    CHECK(env_cfg::kv_fp8_enabled());
    setenv("STRATA_HC_Q8", "0", 1);
    setenv("STRATA_KV_FP8", "0", 1);
    CHECK(!env_cfg::hc_q8_enabled());
    CHECK(!env_cfg::kv_fp8_enabled());
    unsetenv("STRATA_HC_Q8");
    unsetenv("STRATA_KV_FP8");
#endif

    return failures ? 1 : 0;
}
