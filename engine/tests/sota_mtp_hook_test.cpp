// engine/tests/sota_mtp_hook_test.cpp
//
// Unit tests for Pack 24 Lane 9: SOTA MTP execution-loop hook (`sota_mtp_hook.hpp`).
// Verifies default-OFF zero-overhead path, dynamic env toggling, 3-module bridging
// (SpeculativeCascadeRouter, PleMallJointPrefetchPlanner, EAGLE-3 DynamicDraftTreeBuilder),
// 0-SSD PASS invariant, 52 MiB MALL cap, FP8 rejection, and one-shot telemetry.

#include "strata/core/sota_mtp_hook.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <atomic>
#include <new>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define STRATA_MTP_TEST_HAS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define STRATA_MTP_TEST_HAS_ASAN 1
#endif

#if !defined(STRATA_MTP_TEST_HAS_ASAN)
namespace {
std::atomic<std::uint64_t> g_mtp_alloc_count{0};
}  // namespace

#if defined(__GNUC__)
__attribute__((noinline))
#endif
void* operator new(std::size_t sz) {
    g_mtp_alloc_count.fetch_add(1, std::memory_order_relaxed);
    void* ptr = std::malloc(sz == 0 ? 1 : sz);
    if (!ptr) throw std::bad_alloc();
    return ptr;
}
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void operator delete(void* ptr) noexcept { std::free(ptr); }
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL [line " << line << "]: " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

struct ScopedEnvReset {
    ScopedEnvReset() { clear_all(); }
    ~ScopedEnvReset() { clear_all(); }

    static void clear_all() {
        set_env_var("STRATA_SPEC_CASCADE_ROUTER", nullptr);
        set_env_var("STRATA_PLE_MALL_PREFETCH", nullptr);
        set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", nullptr);
        set_env_var("STRATA_SOTA_AUTOPILOT", nullptr);
        set_env_var("STRATA_KV_FP8", nullptr);
        set_env_var("STRATA_HC_Q8", nullptr);
        set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
        set_env_var("STRATA_GDN_QUANT_UNSAFE", nullptr);
        strata::core::sota_mtp_reset_telemetry_once_for_test();
    }
};

void test_default_off_strict() {
    ScopedEnvReset env;
    using namespace strata::core;

    CHECK(!sota_mtp_hook_active());

    // Invalid or non-"1" values must remain strictly OFF.
    set_env_var("STRATA_SPEC_CASCADE_ROUTER", "0");
    set_env_var("STRATA_PLE_MALL_PREFETCH", "true");
    set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", "2");
    set_env_var("STRATA_SOTA_AUTOPILOT", "");
    CHECK(!sota_mtp_hook_active());

    SotaMtpDraftStepInput in{};
    in.window_tokens = 4;
    in.accepted_row = 2;
    in.max_draft_steps = 4;
    in.root_token_id = 42;
    in.ple_hidden_dim = 512u;
    in.ple_ready = true;

    const SotaMtpDraftPlan plan = sota_mtp_plan_draft_step(in);
    CHECK(!plan.active);
    CHECK(plan.invariants_ok);
    CHECK(plan.zero_ssd_pass_enforced);
    CHECK(plan.ssd_io_bytes == 0u);
    CHECK(!plan.cascade_router_active);
    CHECK(!plan.ple_mall_prefetch_active);
    CHECK(!plan.eagle3_tree_active);

    // Telemetry must be a 100% no-op when OFF.
    std::FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    if (tmp != nullptr) {
        CHECK(!sota_mtp_emit_telemetry_once(plan, "off_test", tmp));
        std::fseek(tmp, 0, SEEK_END);
        CHECK(std::ftell(tmp) == 0);
        std::fclose(tmp);
    }
}

void test_dynamic_env_toggling() {
    ScopedEnvReset env;
    using namespace strata::core;

    CHECK(!sota_mtp_hook_active());

    set_env_var("STRATA_SPEC_CASCADE_ROUTER", "1");
    CHECK(sota_mtp_hook_active());
    set_env_var("STRATA_SPEC_CASCADE_ROUTER", "0");
    CHECK(!sota_mtp_hook_active());
    set_env_var("STRATA_SPEC_CASCADE_ROUTER", nullptr);

    set_env_var("STRATA_PLE_MALL_PREFETCH", "1");
    CHECK(sota_mtp_hook_active());
    set_env_var("STRATA_PLE_MALL_PREFETCH", nullptr);
    CHECK(!sota_mtp_hook_active());

    set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", "1");
    CHECK(sota_mtp_hook_active());
    set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", "0");
    CHECK(!sota_mtp_hook_active());

    // Autopilot enables all three unless individually overridden to "0".
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    CHECK(sota_mtp_hook_active());
    SotaMtpFlags f = sota_mtp_read_flags();
    CHECK(f.autopilot);
    CHECK(f.spec_cascade_router);
    CHECK(f.ple_mall_prefetch);
    CHECK(!f.eagle3_dynamic_tree);  // Explicitly "0" above

    set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", nullptr);
    f = sota_mtp_read_flags();
    CHECK(f.eagle3_dynamic_tree);

    set_env_var("STRATA_SOTA_AUTOPILOT", "0");
    CHECK(!sota_mtp_hook_active());
}

void test_full_autopilot_bridge_and_invariants() {
    ScopedEnvReset env;
    using namespace strata::core;

    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    CHECK(sota_mtp_hook_active());

    const std::int32_t toks[6] = {100, 200, 100, 300, 200, 400};
    SotaMtpDraftStepInput in{};
    in.window_tokens = 6;
    in.accepted_row = 5;
    in.max_draft_steps = 4;
    in.root_token_id = 400;
    in.layer_index = 0u;
    in.ple_hidden_dim = 2048u;
    in.ple_ready = true;
    in.ngram_match_available = true;
    in.ngram_match_len = 3u;
    in.mtp_eagle_available = true;
    in.layer_compute_us = 150.0;
    in.active_tokens = toks;
    in.active_token_count = 6u;
    in.predicted_moe_experts = 8u;
    in.moe_expert_weight_bytes = 4ULL << 20;  // 4 MiB per expert -> 32 MiB total

    SpeculativeCascadeRouter router;
    const SotaMtpDraftPlan plan = sota_mtp_plan_draft_step(in, &router);

    CHECK(plan.active);
    CHECK(plan.invariants_ok);
    CHECK(plan.zero_ssd_pass_enforced);
    CHECK(!plan.ssd_offload_blocked);
    CHECK(!plan.fp8_rejected);
    CHECK(!plan.mall_cap_clamped);
    CHECK(plan.ssd_io_bytes == 0u);

    // SpeculativeCascadeRouter chose Tier 0 (N-gram hit available on cold start).
    CHECK(plan.cascade_router_active);
    CHECK(plan.cascade_tier == SpecCascadeTier::ZeroCostNgramLookahead);
    CHECK(plan.expected_speedup_vs_tier2 > 1.0);

    // PLE-MALL Joint Prefetch deduplicated 6 tokens -> 4 unique tokens and pinned <= 52 MiB.
    CHECK(plan.ple_mall_prefetch_active);
    CHECK(plan.effective_mall_cap_bytes == kPleMallRx7800XtSafePinBytes);
    CHECK(plan.ple_row_bytes == ple_row_bytes_for_dim(2048u, PleQuantFormat::Q5_1));
    CHECK(plan.unique_ple_tokens == 4u);
    CHECK(plan.pinned_ple_bytes > 0u);
    CHECK(plan.pinned_moe_bytes == 32ULL << 20);
    CHECK(plan.total_pinned_bytes <= kPleMallRx7800XtSafePinBytes);
    CHECK(plan.async_ple_prefetch_scheduled);
    CHECK(plan.prefetch_hidden_ratio >= 0.0 && plan.prefetch_hidden_ratio <= 1.0);

    // EAGLE-3 Dynamic Draft Tree built valid Wave32-tuned topology (<= 16 nodes).
    CHECK(plan.eagle3_tree_active);
    CHECK(plan.tree_topology_valid);
    CHECK(plan.planned_tree_nodes >= 2u && plan.planned_tree_nodes <= kEagle3DefaultMaxNodes);
    CHECK(plan.planned_tree_depth >= 1u && plan.planned_tree_depth <= 4u);
    CHECK(plan.effective_draft_steps == 4u);
}

void test_mall_52mib_cap_and_zero_ssd_pass() {
    ScopedEnvReset env;
    using namespace strata::core;

    set_env_var("STRATA_PLE_MALL_PREFETCH", "1");

    // 1. Over-budget MALL request (128 MiB) on RX 7800 XT must clamp to 52 MiB.
    SotaMtpDraftStepInput in{};
    in.root_token_id = 7;
    in.ple_hidden_dim = 1024u;
    in.ple_ready = true;
    in.target_arch = PleMallTargetArch::Rx7800XtGfx1101;
    in.requested_mall_pin_budget_bytes = 128ULL << 20;  // Exceeds 52 MiB cap
    in.predicted_moe_experts = 16u;
    in.moe_expert_weight_bytes = 8ULL << 20;  // 128 MiB of experts -> must spill to DDR5 RAM, 0 SSD
    in.request_ssd_offload = true;            // Must be blocked

    const SotaMtpDraftPlan plan = sota_mtp_plan_draft_step(in);
    CHECK(plan.active);
    CHECK(plan.invariants_ok);
    CHECK(plan.mall_cap_clamped);
    CHECK(plan.effective_mall_cap_bytes == (52ULL << 20));
    CHECK(plan.total_pinned_bytes <= (52ULL << 20));
    CHECK(plan.ram_spill_bytes > 0u);
    CHECK(plan.zero_ssd_pass_enforced);
    CHECK(plan.ssd_offload_blocked);
    CHECK(plan.ssd_io_bytes == 0u);

    // 2. RTX 3060 (sm_86) cap must clamp to 2.4 MiB L2.
    in.target_arch = PleMallTargetArch::Rtx3060Sm86;
    in.requested_mall_pin_budget_bytes = 16ULL << 20;
    in.request_ssd_offload = false;
    const SotaMtpDraftPlan sm86_plan = sota_mtp_plan_draft_step(in);
    CHECK(sm86_plan.mall_cap_clamped);
    CHECK(sm86_plan.effective_mall_cap_bytes == kPleMallRtx3060L2SafePinBytes);
    CHECK(sm86_plan.total_pinned_bytes <= kPleMallRtx3060L2SafePinBytes);
    CHECK(sm86_plan.ssd_io_bytes == 0u);

    // 3. Env STRATA_ALLOW_SSD_KV_SPILL=1 must fail closed.
    set_env_var("STRATA_ALLOW_SSD_KV_SPILL", "1");
    const SotaMtpDraftPlan ssd_env_plan = sota_mtp_plan_draft_step(in);
    CHECK(!ssd_env_plan.active);
    CHECK(!ssd_env_plan.invariants_ok);
    CHECK(ssd_env_plan.ssd_offload_blocked);
    CHECK(ssd_env_plan.zero_ssd_pass_enforced);
    CHECK(ssd_env_plan.ssd_io_bytes == 0u);
}

void test_fp8_strictly_rejected() {
    ScopedEnvReset env;
    using namespace strata::core;

    set_env_var("STRATA_SOTA_AUTOPILOT", "1");

    // 1. Explicit STRATA_KV_FP8=0 is allowed.
    set_env_var("STRATA_KV_FP8", "0");
    SotaMtpDraftStepInput in{};
    in.max_draft_steps = 3;
    in.root_token_id = 11;
    const SotaMtpDraftPlan ok_plan = sota_mtp_plan_draft_step(in);
    CHECK(ok_plan.active);
    CHECK(ok_plan.invariants_ok);
    CHECK(!ok_plan.fp8_rejected);

    // 2. STRATA_KV_FP8=1 must be rejected fail-closed.
    set_env_var("STRATA_KV_FP8", "1");
    const SotaMtpDraftPlan env_fp8_plan = sota_mtp_plan_draft_step(in);
    CHECK(!env_fp8_plan.active);
    CHECK(!env_fp8_plan.invariants_ok);
    CHECK(env_fp8_plan.fp8_rejected);
    CHECK(env_fp8_plan.ssd_io_bytes == 0u);
    CHECK(env_fp8_plan.cascade_tier == SpecCascadeTier::DirectAutoregressive);

    // 3. Request-level FP8 flag must also be rejected fail-closed.
    set_env_var("STRATA_KV_FP8", nullptr);
    in.request_fp8_kv_or_weights = true;
    const SotaMtpDraftPlan req_fp8_plan = sota_mtp_plan_draft_step(in);
    CHECK(!req_fp8_plan.active);
    CHECK(!req_fp8_plan.invariants_ok);
    CHECK(req_fp8_plan.fp8_rejected);
    CHECK(req_fp8_plan.ssd_io_bytes == 0u);
}

void test_cascade_demotion_disables_eagle3_expansion() {
    ScopedEnvReset env;
    using namespace strata::core;

    set_env_var("STRATA_SPEC_CASCADE_ROUTER", "1");
    set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", "1");

    SpeculativeCascadeRouter router;
    // Feed poor Tier 1 outcomes so router demotes to Tier 2 (DirectAutoregressive).
    for (int i = 0; i < 6; ++i) {
        CHECK(router.record_tier_outcome(SpecCascadeTier::FastMtpEagleDraft, 0.2, 20000.0));
    }
    CHECK(router.is_tier1_demoted());

    SotaMtpDraftStepInput in{};
    in.max_draft_steps = 4;
    in.root_token_id = 99;
    in.ngram_match_available = false;
    in.mtp_eagle_available = true;

    const SotaMtpDraftPlan plan = sota_mtp_plan_draft_step(in, &router);
    CHECK(plan.active);
    CHECK(plan.cascade_router_active);
    CHECK(plan.cascade_tier == SpecCascadeTier::DirectAutoregressive);
    CHECK(plan.effective_draft_steps == 0u);
    CHECK(plan.eagle3_tree_active);
    CHECK(plan.planned_tree_nodes == 1u);
    CHECK(plan.planned_tree_depth == 0u);
    CHECK(plan.tree_topology_valid);
}

void test_telemetry_once_and_edge_sanitization() {
    ScopedEnvReset env;
    using namespace strata::core;

    set_env_var("STRATA_SOTA_AUTOPILOT", "1");

    // Edge inputs: NaN compute time, negative max_draft_steps, nullptr active_tokens with non-zero count.
    SotaMtpDraftStepInput in{};
    in.max_draft_steps = -5;
    in.root_token_id = -1;
    in.ple_hidden_dim = 0u;
    in.ple_ready = false;
    in.layer_compute_us = std::numeric_limits<double>::quiet_NaN();
    in.active_tokens = nullptr;
    in.active_token_count = 10u;

    const SotaMtpDraftPlan plan = sota_mtp_plan_draft_step(in);
    CHECK(plan.active);
    CHECK(plan.invariants_ok);
    CHECK(plan.ssd_io_bytes == 0u);
    CHECK(plan.effective_draft_steps == 0u);
    CHECK(std::isfinite(plan.exposed_ple_stall_us));
    CHECK(std::isfinite(plan.prefetch_hidden_ratio));

    // One-shot telemetry emits exactly once.
    std::FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    if (tmp != nullptr) {
        CHECK(sota_mtp_emit_telemetry_once(plan, "test_site", tmp));
        CHECK(!sota_mtp_emit_telemetry_once(plan, "test_site", tmp));

        std::fseek(tmp, 0, SEEK_END);
        const long len = std::ftell(tmp);
        CHECK(len > 0);
        std::string out(static_cast<std::size_t>(len), '\0');
        std::fseek(tmp, 0, SEEK_SET);
        const std::size_t rd = std::fread(out.data(), 1, out.size(), tmp);
        CHECK(rd == out.size());
        CHECK(out.find("[strata:sota_mtp_hook:test_site]") != std::string::npos);
        CHECK(out.find("zero_ssd_pass=1") != std::string::npos);
        CHECK(out.find("ssd_io=0") != std::string::npos);
        CHECK(out.find("52.00MiB") != std::string::npos);
        std::fclose(tmp);
    }
}


void test_adversarial_regressions_pack25() {
    ScopedEnvReset env;
    using namespace strata::core;

    // Regression 1: Zero heap allocations on OFF path.
    {
        SotaMtpDraftStepInput in{};
        in.window_tokens = 4;
        in.max_draft_steps = 4;
        in.root_token_id = 12;
#if !defined(STRATA_MTP_TEST_HAS_ASAN)
        const std::uint64_t before = g_mtp_alloc_count.load(std::memory_order_relaxed);
#endif
        CHECK(!sota_mtp_hook_active());
        const SotaMtpDraftPlan plan = sota_mtp_plan_draft_step(in);
#if !defined(STRATA_MTP_TEST_HAS_ASAN)
        const std::uint64_t after = g_mtp_alloc_count.load(std::memory_order_relaxed);
        CHECK(after == before);
#endif
        CHECK(!plan.active);
    }

    // Regression 2: Autopilot=1 with all 3 sub-modules explicitly "0" -> hook inactive.
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    set_env_var("STRATA_SPEC_CASCADE_ROUTER", "0");
    set_env_var("STRATA_PLE_MALL_PREFETCH", "0");
    set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", "0");
    CHECK(!sota_mtp_hook_active());
    CHECK(!sota_mtp_plan_draft_step(SotaMtpDraftStepInput{}).active);
    ScopedEnvReset::clear_all();

    // Regression 3: STRATA_HC_Q8=1 and STRATA_GDN_QUANT_UNSAFE=1 fail closed.
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    set_env_var("STRATA_HC_Q8", "1");
    {
        const SotaMtpDraftPlan p_hc = sota_mtp_plan_draft_step(SotaMtpDraftStepInput{});
        CHECK(!p_hc.active);
        CHECK(!p_hc.invariants_ok);
        CHECK(p_hc.ssd_io_bytes == 0u);
    }
    set_env_var("STRATA_HC_Q8", nullptr);

    set_env_var("STRATA_GDN_QUANT_UNSAFE", "1");
    {
        const SotaMtpDraftPlan p_gdn = sota_mtp_plan_draft_step(SotaMtpDraftStepInput{});
        CHECK(!p_gdn.active);
        CHECK(!p_gdn.invariants_ok);
        CHECK(p_gdn.ssd_io_bytes == 0u);
    }
    set_env_var("STRATA_GDN_QUANT_UNSAFE", nullptr);

    // Regression 4: root_token_id = INT32_MAX + NaN outcome metrics -> no signed overflow UB or NaN.
    {
        SotaMtpDraftStepInput in{};
        in.max_draft_steps = 4;
        in.root_token_id = std::numeric_limits<std::int32_t>::max();
        in.record_previous_outcome = true;
        in.recent_accepted_tokens = std::numeric_limits<double>::quiet_NaN();
        in.recent_step_time_us = std::numeric_limits<double>::infinity();
        const SotaMtpDraftPlan plan = sota_mtp_plan_draft_step(in);
        CHECK(plan.active);
        CHECK(plan.invariants_ok);
        CHECK(plan.eagle3_tree_active);
        CHECK(plan.tree_topology_valid);
        CHECK(std::isfinite(plan.expected_speedup_vs_tier2));
        CHECK(std::isfinite(plan.prefetch_hidden_ratio));
        CHECK(std::isfinite(plan.exposed_ple_stall_us));
    }
}

}  // namespace

int main() {
    test_default_off_strict();
    test_dynamic_env_toggling();
    test_full_autopilot_bridge_and_invariants();
    test_mall_52mib_cap_and_zero_ssd_pass();
    test_fp8_strictly_rejected();
    test_cascade_demotion_disables_eagle3_expansion();
    test_telemetry_once_and_edge_sanitization();
    test_adversarial_regressions_pack25();

    if (g_failures == 0) {
        std::cout << "PASS: sota_mtp_hook_test (all checks passed)\n";
        return 0;
    }
    std::cerr << "FAIL: sota_mtp_hook_test (" << g_failures << " failures)\n";
    return 1;
}
