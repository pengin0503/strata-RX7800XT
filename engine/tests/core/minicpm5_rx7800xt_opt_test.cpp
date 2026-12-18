#include "strata/kernels/minicpm5_dspark_rdna3.hpp"
#include "strata/kernels/minicpm5_rdna3.hpp"
#include "strata/kernels/minicpm5_octave_kv_rdna3.hpp"
#include "strata/core/minicpm5_hotset_rebalancer.hpp"
#include "strata/kernels/minicpm5_zen5_cold_expert.hpp"
#include "strata/core/minicpm5_trustkl_topk.hpp"
#include "strata/kernels/minicpm5_monomoe_gfx1101.hpp"
#include "strata/platform/minicpm5_os_tune.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace strata::kernels::minicpm5_rdna3;
using namespace strata::kernels::minicpm5_dspark;

int g_failures = 0;

#define M5_CHECK(cond)                                                            \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define M5_NEAR(a, b, tol)                                                        \
    do {                                                                          \
        const double _va = static_cast<double>(a);                                \
        const double _vb = static_cast<double>(b);                                \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (tol)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| > %g\n", __FILE__, __LINE__, _va, _vb, (double)(tol)); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

void set_env_portable(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

void test_all_flags_default_off() {
    const char* keys[] = {
        EnvVarNames::kRdna3Fa,
        EnvVarNames::kMoeRdna3,
        EnvVarNames::kDualStream,
        EnvVarNames::kNtMall,
        EnvVarNames::kPrefetchRoute,
        "STRATA_MINICPM5_DSPARK",
    };
    for (const char* k : keys) set_env_portable(k, nullptr);
    const auto g_off = RuntimeGuards::from_env();
    M5_CHECK(!g_off.any_enabled());
    M5_CHECK(!is_dspark_enabled());

    set_env_portable("STRATA_MINICPM5_DSPARK", "0");
    M5_CHECK(!is_dspark_enabled());
    set_env_portable("STRATA_MINICPM5_DSPARK", "1");
    M5_CHECK(is_dspark_enabled());
    set_env_portable("STRATA_MINICPM5_DSPARK", nullptr);
    M5_CHECK(!is_dspark_enabled());
}

void test_33layer_kv_and_dual_os_vram_budgets() {
    // Target 28L + DSpark 5L = 33L exact GGML KV math
    M5_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::F16)  == 28672ull);
    M5_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::Q8_0) == 15232ull);
    M5_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::K8V4) == 11648ull);
    M5_CHECK(kv_bytes_per_token_layers(28u, KvPrecision::Q4_0) == 8064ull);

    // bartowski Q5_K_M (11,634,537,760 B = 10.8355 GiB) + DSpark BF16 (0.8032 GiB)
    constexpr uint64_t kQ5KMBytes = 11634537760ull;
    const auto b_128k_q8 = estimate_combined_vram(kQ5KMBytes, 131072u, KvPrecision::Q8_0);
    M5_CHECK(b_128k_q8.fits_linux_1550gib);

    const auto b_128k_k8v4 = estimate_combined_vram(kQ5KMBytes, 131072u, KvPrecision::K8V4);
    M5_CHECK(b_128k_k8v4.fits_linux_1550gib);
    M5_CHECK(b_128k_k8v4.fits_win11_1450gib);

    const auto b_256k_q4 = estimate_combined_vram(kQ5KMBytes, 262144u, KvPrecision::Q4_0);
    M5_CHECK(b_256k_q4.fits_linux_1550gib);
}

void test_gated_attention_router_and_dual_stream() {
    // Gated Attention host ref: g=0 => exact 0.5 * attn
    WmmaFaGatedContract fa{};
    fa.seq_q = 1u;
    fa.seq_kv = 4u;
    fa.causal = true;
    fa.pos_offset = 3u;
    std::vector<float> q(32u * 128u, 0.0f);
    std::vector<float> k(4u * 2u * 128u, 0.0f);
    std::vector<float> v(4u * 2u * 128u, 2.0f);
    std::vector<float> g(32u * 128u, 0.0f);
    std::vector<float> out(32u * 128u, 0.0f);
    M5_CHECK(flash_attention_gated_ref(q.data(), k.data(), v.data(), g.data(), out.data(), fa));
    M5_NEAR(out[0], 1.0f, 1e-6);  // sigmoid(0) * 2.0 = 1.0

    // 160E top-16 sigmoid router with 3.66 scaling
    std::array<float, 160u> logits{};
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = std::sin(static_cast<float>(i) * 0.23f);
    const auto r = route_top16_160e_ref(logits.data(), nullptr);
    double sum_w = 0.0;
    for (const auto& s : r.selected) {
        M5_CHECK(s.expert_id < 160u);
        sum_w += s.weight;
    }
    M5_NEAR(sum_w, 3.66, 1e-5);

    // Dual-stream & MALL policy
    RuntimeGuards on{};
    on.dual_stream = true;
    on.nt_mall = true;
    on.prefetch_route = true;
    MallWorkingSetInput mall_in{};
    mall_in.active_seq_len = 131072u;
    const auto plan = build_dual_stream_moe_plan(1u, false, mall_in, logits.data(), on);
    M5_CHECK(plan.dual_stream_enabled && plan.hip_graph_safe);
    M5_CHECK(plan.mall_policy.routed_expert_weights == MallCacheHint::kNonTemporal);
    M5_CHECK(plan.mall_policy.shared_expert_weights == MallCacheHint::kPinHot);
    M5_CHECK(plan.les_prefetch.enabled && plan.les_prefetch.target_prefetch_layer == 2u);
}

void test_dspark_block7_contracts() {
    M5_CHECK(!DSparkPolicy::resolve(false, 512u, 0.0f).enabled);
    const auto p_short = DSparkPolicy::resolve(true, 16u, 0.0f);
    M5_CHECK(!p_short.enabled && p_short.bypassed_short_output);
    M5_CHECK(DSparkPolicy::resolve(true, 512u, 0.0f).block_size == 7u);
    M5_CHECK(DSparkPolicy::resolve(true, 512u, 0.20f).block_size == 5u);
    M5_CHECK(DSparkPolicy::resolve(true, 512u, 0.50f).block_size == 4u);

    const std::array<int32_t, 7> draft = {10, 20, 30, 40, 50, 60, 70};
    for (uint32_t m = 0u; m <= 7u; ++m) {
        std::array<int32_t, 8> target = {10, 20, 30, 40, 50, 60, 70, 80};
        if (m < 7u) target[m] = 999;
        const auto step = verify_block7_greedy(1024ull, draft, target);
        M5_CHECK(step.accepted_draft == m);
        M5_CHECK(step.accepted_total == m + 1u);
        M5_CHECK(step.next_kv_pos == 1024ull + m + 1u);
    }
}

void test_qwen4_ported_headers_default_off_and_contracts() {
    const char* ported_keys[] = {
        "STRATA_MINICPM5_OCTAVE_KV",
        "STRATA_MINICPM5_HOTSET_REBALANCE",
        "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
        "STRATA_MINICPM5_TRUSTKL_TOPK",
        "STRATA_MINICPM5_MONOMOE",
        "STRATA_MINICPM5_OS_TUNE",
    };
    for (const char* k : ported_keys) {
        set_env_portable(k, nullptr);
    }
    M5_CHECK(!strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
    M5_CHECK(!strata::core::is_minicpm5_hotset_rebalance_enabled());
    M5_CHECK(!strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());
    M5_CHECK(!strata::core::minicpm5_trustkl_topk_enabled());
    M5_CHECK(!strata::kernels::minicpm5_monomoe::minicpm5_monomoe_enabled());
    M5_CHECK(!strata::platform::minicpm5_os_tune::os_tune_env_enabled());

    // Verify setting =1 enables each flag cleanly
    for (const char* k : ported_keys) {
        set_env_portable(k, "1");
    }
    M5_CHECK(strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
    M5_CHECK(strata::core::is_minicpm5_hotset_rebalance_enabled());
    M5_CHECK(strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());
    M5_CHECK(strata::core::minicpm5_trustkl_topk_enabled());
    M5_CHECK(strata::kernels::minicpm5_monomoe::minicpm5_monomoe_enabled());
    M5_CHECK(strata::platform::minicpm5_os_tune::os_tune_env_enabled());
    for (const char* k : ported_keys) {
        set_env_portable(k, nullptr);
    }

    // OctaveKV 128-dim head vector roundtrip check
    std::array<float, 128> head{};
    for (size_t i = 0; i < head.size(); ++i) {
        head[i] = std::cos(static_cast<float>(i) * 0.17f) * 2.5f;
    }
    const auto chk = strata::kernels::minicpm5_octave_kv::verify_head128_polar35_roundtrip(head.data(), 0.99);
    M5_CHECK(chk.passed);
    M5_CHECK(chk.cosine_similarity >= 0.99f);
}

}  // namespace

int main() {
    test_all_flags_default_off();
    test_33layer_kv_and_dual_os_vram_budgets();
    test_gated_attention_router_and_dual_stream();
    test_dspark_block7_contracts();
    test_qwen4_ported_headers_default_off_and_contracts();
    if (g_failures > 0) {
        std::fprintf(stderr, "minicpm5_rx7800xt_opt_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("minicpm5_rx7800xt_opt_test: ALL 5 SUITES PASSED\n");
    return 0;
}
