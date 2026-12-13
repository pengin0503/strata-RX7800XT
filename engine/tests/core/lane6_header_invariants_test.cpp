// Adversarial regression tests for Round-4 Lane 6 core header invariants:
//   - Dynamic std::getenv (zero static const caching) across runtime env toggles
//   - RX 7800 XT <= 52 MiB MALL pin budget enforcement
//   - NaN / Inf / uint64 wrap / signed overflow / div-by-zero / strict-weak-ordering safety
#include "strata/core/coupled_draft.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/ink_pin_rule.hpp"
#include "strata/core/low_vram_rules.hpp"
#include "strata/core/mall_kv_lora_fuser.hpp"
#include "strata/core/mapped_pages.hpp"
#include "strata/core/pcie_share_rule.hpp"
#include "strata/core/rdna3_infinity_cache_expert_pin.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/spec_prob.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

int g_failed = 0;

#define CHECK(expr)                                                               \
    do {                                                                          \
        if (!(expr)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);  \
            ++g_failed;                                                           \
        }                                                                         \
    } while (0)

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void test_dynamic_getenv_no_static_caching() {
    // defaults_026.hpp
    set_env_var("STRATA_DEFAULTS", nullptr);
    CHECK(!strata::qwen_defaults_026());
    set_env_var("STRATA_DEFAULTS", "026");
    CHECK(strata::qwen_defaults_026());
    set_env_var("STRATA_DEFAULTS", "027");
    CHECK(!strata::qwen_defaults_026());
    set_env_var("STRATA_DEFAULTS", nullptr);

    // sm75_series.hpp
    set_env_var("STRATA_SM75_PERF", nullptr);
    CHECK(strata::sm75_series());
    set_env_var("STRATA_SM75_PERF", "0");
    CHECK(!strata::sm75_series());
    set_env_var("STRATA_SM75_PERF", "1");
    CHECK(strata::sm75_series());
    set_env_var("STRATA_SM75_PERF", nullptr);

    // mapped_pages.hpp
    set_env_var("STRATA_INK_KEEP_MAPPED_PAGES", nullptr);
    CHECK(!strata::core::keep_mapped_pages());
    set_env_var("STRATA_INK_KEEP_MAPPED_PAGES", "1");
    CHECK(strata::core::keep_mapped_pages());
    set_env_var("STRATA_INK_KEEP_MAPPED_PAGES", "0");
    CHECK(!strata::core::keep_mapped_pages());
    set_env_var("STRATA_INK_KEEP_MAPPED_PAGES", nullptr);

    // emulate.hpp
    set_env_var("STRATA_EMULATE_CC", nullptr);
    CHECK(strata::emulated_cc() == 0);
    set_env_var("STRATA_EMULATE_CC", "86");
    CHECK(strata::emulated_cc() == 86);
    set_env_var("STRATA_EMULATE_CC", "75");
    CHECK(strata::emulated_cc() == 75);
    set_env_var("STRATA_EMULATE_CC", nullptr);
    CHECK(strata::emulated_cc() == 0);

    // coupled_draft.hpp
    strata::core::reset_coupled_draft_override();
    set_env_var("STRATA_SPEC_COUPLED", nullptr);
    set_env_var("STRATA_SPEC_PROB", nullptr);
    CHECK(!strata::core::coupled_draft_env());
    set_env_var("STRATA_SPEC_COUPLED", "1");
    CHECK(strata::core::coupled_draft_env());
    set_env_var("STRATA_SPEC_COUPLED", "0");
    CHECK(!strata::core::coupled_draft_env());
    set_env_var("STRATA_SPEC_PROB", "1");
    CHECK(strata::core::spec_prob_env());
    CHECK(strata::core::coupled_draft_env());
    set_env_var("STRATA_SPEC_PROB", nullptr);
    strata::core::set_coupled_draft(true);
    CHECK(strata::core::coupled_draft_env());
    strata::core::set_coupled_draft(false);
    CHECK(!strata::core::coupled_draft_env());
    strata::core::reset_coupled_draft_override();
    set_env_var("STRATA_SPEC_COUPLED", nullptr);

    // spec_prob.hpp (dynamic + NaN/Inf safe)
    set_env_var("STRATA_SPEC_PROB_GATE", nullptr);
    CHECK(strata::core::spec_gate_pick());
    set_env_var("STRATA_SPEC_PROB_GATE", "top");
    CHECK(!strata::core::spec_gate_pick());
    set_env_var("STRATA_SPEC_PROB_GATE", "pick");
    CHECK(strata::core::spec_gate_pick());
    set_env_var("STRATA_SPEC_PROB_GATE", nullptr);

    set_env_var("STRATA_SPEC_PROB_DT", "nan");
    CHECK(strata::core::spec_draft_temp_scale() == 1.0f);
    set_env_var("STRATA_SPEC_PROB_DT", "inf");
    CHECK(strata::core::spec_draft_temp_scale() == 1.0f);
    set_env_var("STRATA_SPEC_PROB_DT", "0.5");
    CHECK(std::fabs(strata::core::spec_draft_temp_scale() - 0.5f) < 1e-6f);
    set_env_var("STRATA_SPEC_PROB_DT", nullptr);

    set_env_var("STRATA_SPEC_MIN_TEMP", "nan");
    CHECK(strata::core::spec_min_temp() == 0.0f);
    set_env_var("STRATA_SPEC_MIN_TEMP", "-1.0");
    CHECK(strata::core::spec_min_temp() == 0.0f);
    set_env_var("STRATA_SPEC_MIN_TEMP", "0.7");
    CHECK(std::fabs(strata::core::spec_min_temp() - 0.7f) < 1e-6f);
    set_env_var("STRATA_SPEC_MIN_TEMP", nullptr);

    // expert_nibble.hpp (dynamic config() without static const caching)
    set_env_var("STRATA_EXPERT_NIBBLE", nullptr);
    CHECK(!strata::core::nibble::config().on);
    set_env_var("STRATA_EXPERT_NIBBLE", "1");
    CHECK(strata::core::nibble::config().on);
    set_env_var("STRATA_EXPERT_NIBBLE", "0");
    CHECK(!strata::core::nibble::config().on);
    set_env_var("STRATA_EXPERT_NIBBLE", nullptr);
}

void test_mall_52mib_and_ub_safety() {
    // mall_kv_lora_fuser.hpp: RX 7800 XT default budget must be <= 52 MiB
    const auto rx_gpu = strata::core::MallGpuProfile::rx7800xt();
    strata::core::MallKvLoraConfig lora_cfg{};
    const auto lora_plan = strata::core::MallKvLoraFuser::plan(lora_cfg, rx_gpu);
    CHECK(lora_plan.ok());
    CHECK(lora_plan.effective_cache_budget_bytes <= 52ULL * 1024ULL * 1024ULL);

    // rdna3_infinity_cache_expert_pin.hpp: cap > 52 MiB clamped to 52 MiB, NaN comparator & uint64 overflow safe
    strata::core::Rdna3MallConfig cfg{};
    cfg.safe_pin_budget_bytes = 60ULL * strata::core::kMiB;
    cfg.mall_bandwidth_gbs = 0.0;  // adversarial div-by-zero input
    strata::core::Rdna3InfinityCacheExpertPinPlanner planner(cfg);
    CHECK(planner.config().safe_pin_budget_bytes == 52ULL * strata::core::kMiB);

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<strata::core::MallTensorDescriptor> tensors = {
        {1, 0, strata::core::TensorRole::SharedExpert, 8ULL * strata::core::kMiB, qnan},
        {2, 0, strata::core::TensorRole::SharedExpert, std::numeric_limits<uint64_t>::max(), 0.9},
        {3, 0, strata::core::TensorRole::SharedExpert, 4ULL * strata::core::kMiB, 0.8},
        {4, 0, strata::core::TensorRole::RoutedExpert, 16ULL * strata::core::kMiB, qnan},
    };
    const auto summary = planner.plan_with_gate(tensors, true);
    CHECK(summary.pinned_working_set_bytes <= 52ULL * strata::core::kMiB);
    CHECK(summary.pinned_working_set_bytes == 28ULL * strata::core::kMiB);
    CHECK(std::isfinite(summary.effective_aggregate_bw_gbs));
    CHECK(std::isfinite(summary.mtp_off_decode_speedup));

    // ink_pin_rule.hpp: inf/huge STRATA_INK_PIN_GB & uint64 bytes+kFloor wrap safety
    const auto r_inf = strata::ink_pin_rule(true, 1024ULL, 32ULL << 30, "inf");
    CHECK(!r_inf.pin);
    const auto r_huge = strata::ink_pin_rule(true, 1024ULL, 32ULL << 30, "1e30");
    CHECK(r_huge.pin);
    CHECK(r_huge.cap == std::numeric_limits<uint64_t>::max());
    const auto r_wrap = strata::ink_pin_rule(true, std::numeric_limits<uint64_t>::max() - 100ULL, 16ULL << 30, nullptr);
    CHECK(!r_wrap.pin);

    // low_vram_rules.hpp: NaN pin_env + large resident_slots signed overflow safety
    CHECK(strata::core::low_vram_pin_slots(64, 256, "nan") == 0);
    CHECK(strata::core::low_vram_pin_slots(std::numeric_limits<int64_t>::max() / 2, 256, nullptr) == 0);

    // pcie_share_rule.hpp & sm120_series.hpp: NaN/Inf safety
    const double pcie_nan = strata::pcie_share_ceiling(true, false, "nan");
    CHECK(std::isfinite(pcie_nan) && pcie_nan == strata::kPcieCeilingFollow);
    const float rp_nan = strata::route_prior_resolve("nan", false, false, 1e10);
    CHECK(std::isfinite(rp_nan) && rp_nan == 0.0f);
    const float rp_inf = strata::route_prior_resolve("inf", false, false, 1e10);
    CHECK(std::isfinite(rp_inf) && rp_inf == 0.0f);

    // mapped_pages.hpp: pointer + huge size overflow safety
    char buf[16]{};
    CHECK(strata::core::release_mapped_pages(buf, std::numeric_limits<size_t>::max()) == 0);
}

}  // namespace

int main() {
    test_dynamic_getenv_no_static_caching();
    test_mall_52mib_and_ub_safety();
    if (g_failed != 0) {
        std::fprintf(stderr, "lane6_header_invariants_test: %d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::puts("lane6_header_invariants_test: ALL PASSED");
    return 0;
}
