#include "strata/core/minicpm5_hotset_rebalancer.hpp"
#include "strata/core/minicpm5_runtime_flags.hpp"
#include "strata/core/minicpm5_trustkl_topk.hpp"
#include "strata/core/zero_copy_moe_mailbox.hpp"
#include "strata/kernels/minicpm5_dspark_rdna3.hpp"
#include "strata/kernels/minicpm5_monomoe_gfx1101.hpp"
#include "strata/kernels/minicpm5_octave_kv_rdna3.hpp"
#include "strata/kernels/minicpm5_rdna3.hpp"
#include "strata/kernels/minicpm5_zen5_cold_expert.hpp"
#include "strata/platform/minicpm5_os_tune.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define RW_CHECK(cond)                                                            \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

#define RW_NEAR(a, b, tol)                                                        \
    do {                                                                          \
        const double _va = static_cast<double>(a);                                \
        const double _vb = static_cast<double>(b);                                \
        if (!std::isfinite(_va) || !std::isfinite(_vb) || std::fabs(_va - _vb) > (tol)) { \
            std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| > %g\n",                \
                         __FILE__, __LINE__, _va, _vb, static_cast<double>(tol)); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

void set_env_portable(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
#endif
}

constexpr std::array<const char*, 12> kAll12Flags = {
    strata::minicpm5::kEnvRdna3Fa,
    strata::minicpm5::kEnvMoeRdna3,
    strata::minicpm5::kEnvDualStream,
    strata::minicpm5::kEnvNtMall,
    strata::minicpm5::kEnvPrefetchRoute,
    strata::minicpm5::kEnvDspark,
    strata::minicpm5::kEnvOctaveKv,
    strata::minicpm5::kEnvHotsetRebalance,
    strata::minicpm5::kEnvZen5ColdExpert,
    strata::minicpm5::kEnvTrustKlTopk,
    strata::minicpm5::kEnvMonomoe,
    strata::minicpm5::kEnvOsTune,
};

void clear_all_12_flags() {
    for (const char* k : kAll12Flags) {
        set_env_portable(k, nullptr);
    }
    set_env_portable(strata::minicpm5::kEnvDsparkQuantMode, nullptr);
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, nullptr);
}

// -----------------------------------------------------------------------------
// Suite 1: All 12 STRATA_MINICPM5_* flags default-OFF (Delta-KLD = 0.0 invariant)
// -----------------------------------------------------------------------------
void test_all_12_flags_default_off_and_zero_kld() {
    clear_all_12_flags();

    // Verify cached minicpm5_runtime_flags.hpp defaults (must be called while unset)
    RW_CHECK(!strata::minicpm5::any_opt_enabled());
    RW_CHECK(!strata::minicpm5::rdna3_fa());
    RW_CHECK(!strata::minicpm5::moe_rdna3());
    RW_CHECK(!strata::minicpm5::dual_stream());
    RW_CHECK(!strata::minicpm5::nt_mall());
    RW_CHECK(!strata::minicpm5::prefetch_route());
    RW_CHECK(!strata::minicpm5::dspark());
    RW_CHECK(!strata::minicpm5::octave_kv());
    RW_CHECK(!strata::minicpm5::hotset_rebalance());
    RW_CHECK(!strata::minicpm5::zen5_cold_expert());
    RW_CHECK(!strata::minicpm5::trustkl_topk());
    RW_CHECK(!strata::minicpm5::monomoe());
    RW_CHECK(!strata::minicpm5::os_tune());
    RW_CHECK(strata::minicpm5::trustkl_k_min() == 12);
    RW_CHECK(std::strcmp(strata::minicpm5::dspark_quant_mode(), "bf16") == 0);

    // Verify individual header helpers also default OFF when unset
    const auto rdna3_guards = strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env();
    RW_CHECK(!rdna3_guards.any_enabled());
    RW_CHECK(!strata::kernels::minicpm5_dspark::is_dspark_enabled());
    RW_CHECK(!strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
    RW_CHECK(!strata::core::is_minicpm5_hotset_rebalance_enabled());
    RW_CHECK(!strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());
    RW_CHECK(!strata::core::minicpm5_trustkl_topk_enabled());
    RW_CHECK(!strata::kernels::minicpm5_monomoe::minicpm5_monomoe_enabled());
    RW_CHECK(!strata::platform::minicpm5_os_tune::os_tune_env_enabled());

    // Verify "", "0", and "true" do NOT enable opt-in flags (only exact "1")
    for (const char* non_one : {"", "0", "true"}) {
        for (const char* k : kAll12Flags) {
            set_env_portable(k, non_one);
            RW_CHECK(!strata::minicpm5::detail::parse_opt_in_flag(k));
        }
        RW_CHECK(!strata::kernels::minicpm5_rdna3::RuntimeGuards::from_env().any_enabled());
        RW_CHECK(!strata::kernels::minicpm5_dspark::is_dspark_enabled());
        RW_CHECK(!strata::kernels::minicpm5_octave_kv::is_minicpm5_octave_kv_enabled());
        RW_CHECK(!strata::core::is_minicpm5_hotset_rebalance_enabled());
        RW_CHECK(!strata::kernels::minicpm5_zen5::is_zen5_cold_expert_enabled());
        RW_CHECK(!strata::core::minicpm5_trustkl_topk_enabled());
        RW_CHECK(!strata::kernels::minicpm5_monomoe::minicpm5_monomoe_enabled());
        RW_CHECK(!strata::platform::minicpm5_os_tune::os_tune_env_enabled());
    }

    clear_all_12_flags();

    // Verify Delta-KLD = 0.0 invariant when unset
    RW_NEAR(strata::kernels::minicpm5_octave_kv::MiniCPM5OctaveSpec::kDeltaKldWhenDisabled, 0.0, 1e-12);
    const auto octave_off = strata::kernels::minicpm5_octave_kv::MiniCPM5OctaveKvConfig::disabled();
    RW_CHECK(!octave_off.enabled);
    const auto trustkl_off = strata::core::MiniCpm5TrustKlTopKConfig::from_env();
    RW_CHECK(!trustkl_off.enabled);
    RW_NEAR(trustkl_off.effective_kld_cap(), 0.0, 1e-12);
}

// -----------------------------------------------------------------------------
// Suite 2: minicpm5_runtime_flags.hpp env parsing & DSpark bf16 (0.8032 GiB) vs q4_k_m (~0.30 GiB)
// -----------------------------------------------------------------------------
void test_runtime_flags_and_dspark_quant_modes() {
    clear_all_12_flags();

    constexpr uint64_t kBf16Bytes =
        strata::kernels::minicpm5_dspark::MiniCPM5DSparkSpec::kDraftGgufBf16Bytes;  // 862,445,472 B = 0.8032 GiB
    constexpr uint64_t kQ4KmBytes = 322122547ull;                                   // ~0.30 GiB
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

    // Default (unset) -> Bf16 (0.8032 GiB)
    RW_CHECK(strata::minicpm5::detail::parse_dspark_quant_mode() == strata::minicpm5::DSparkQuantMode::Bf16);
    const double bf16_gib = static_cast<double>(kBf16Bytes) / kGiB;
    RW_NEAR(bf16_gib, 0.8032, 0.001);

    // Explicit "bf16" -> Bf16
    set_env_portable(strata::minicpm5::kEnvDsparkQuantMode, "bf16");
    RW_CHECK(strata::minicpm5::detail::parse_dspark_quant_mode() == strata::minicpm5::DSparkQuantMode::Bf16);

    // Explicit "q4_k_m" and "Q4_K_M" -> Q4_K_M (~0.30 GiB, saves ~0.5032 GiB VRAM)
    for (const char* q4_str : {"q4_k_m", "Q4_K_M"}) {
        set_env_portable(strata::minicpm5::kEnvDsparkQuantMode, q4_str);
        RW_CHECK(strata::minicpm5::detail::parse_dspark_quant_mode() == strata::minicpm5::DSparkQuantMode::Q4_K_M);
    }
    const double q4_gib = static_cast<double>(kQ4KmBytes) / kGiB;
    RW_NEAR(q4_gib, 0.30, 0.01);
    RW_CHECK((bf16_gib - q4_gib) > 0.49);

    // Trust-KL K_min env clamping [12, 16]
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, "8");
    RW_CHECK(strata::minicpm5::detail::parse_trustkl_k_min() == 12);
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, "14");
    RW_CHECK(strata::minicpm5::detail::parse_trustkl_k_min() == 14);
    set_env_portable(strata::minicpm5::kEnvTrustKlKMin, "20");
    RW_CHECK(strata::minicpm5::detail::parse_trustkl_k_min() == 16);

    // Verify all 12 flags parse true when set to exact "1"
    for (const char* k : kAll12Flags) {
        set_env_portable(k, "1");
        RW_CHECK(strata::minicpm5::detail::parse_opt_in_flag(k));
    }

    const auto pol_full = strata::kernels::minicpm5_dspark::DSparkPolicy::resolve(true, 512u, 0.0f);
    RW_CHECK(pol_full.enabled && pol_full.block_size == 7u);

    clear_all_12_flags();
}

// -----------------------------------------------------------------------------
// Suite 3: OctaveKV sink (128) + recent (2048) protection invariants at 256K & 512K
// -----------------------------------------------------------------------------
void test_octave_kv_sink_and_recent_invariants() {
    using namespace strata::kernels::minicpm5_octave_kv;

    RW_CHECK(MiniCPM5OctaveSpec::kSinkTokens == 128u);
    RW_CHECK(MiniCPM5OctaveSpec::kRecentWindowTokens == 2048u);
    RW_CHECK(MiniCPM5OctaveSpec::kMaxProtectedTokens == 2176u);

    for (uint64_t seq_len : {MiniCPM5OctaveSpec::kCtx256K, MiniCPM5OctaveSpec::kCtx512K}) {
        // Sink [0, 128) protected
        RW_CHECK(is_token_protected(0ull, seq_len));
        RW_CHECK(is_token_protected(127ull, seq_len));
        // Middle compressed region
        RW_CHECK(!is_token_protected(128ull, seq_len));
        RW_CHECK(!is_token_protected(seq_len / 2ull, seq_len));
        RW_CHECK(!is_token_protected(seq_len - 2049ull, seq_len));
        // Recent window [seq_len - 2048, seq_len) protected
        RW_CHECK(is_token_protected(seq_len - 2048ull, seq_len));
        RW_CHECK(is_token_protected(seq_len - 1ull, seq_len));

        RW_CHECK(count_protected_tokens(seq_len) == 2176ull);

        const auto budget = evaluate_vram_budget(
            seq_len, TargetWeightQuant::Q5_K_M, KvCompressionMode::OctavePolar3_5, ProtectedWindowFormat::F16, true);
        RW_CHECK(budget.protected_tokens == 2176ull);
        RW_CHECK(budget.compressed_tokens == seq_len - 2176ull);
        RW_CHECK(budget.total_kv_bytes < budget.baseline_f16_kv_bytes);
    }
}

// -----------------------------------------------------------------------------
// Suite 4: Trust-KL K=16 -> K_min=12 weight-sum 3.66 preservation & Delta-KLD <= 0.005
// -----------------------------------------------------------------------------
void test_trustkl_k16_to_k12_weight_sum_and_kld() {
    using namespace strata::core;

    // Build 16 active experts summing to 3.66:
    // 12 hot VRAM experts carry ~96% mass, 4 cold RAM experts carry ~4% tail mass.
    std::vector<MiniCpm5ExpertCandidate> candidates(16);
    double raw_weights[16] = {
        0.55, 0.50, 0.45, 0.40, 0.35, 0.30,
        0.26, 0.22, 0.18, 0.14, 0.10, 0.07,
        0.04, 0.04, 0.03, 0.03
    };
    double raw_sum = 0.0;
    for (double w : raw_weights) raw_sum += w;
    for (int i = 0; i < 16; ++i) {
        candidates[static_cast<size_t>(i)] = {
            i,
            raw_weights[i] * (3.66 / raw_sum),
            i < 12  // first 12 hot in VRAM, last 4 cold in RAM
        };
    }

    // 4a. Default-OFF -> zero mutation, Delta-KLD = 0.0, sum = 3.66
    clear_all_12_flags();
    const auto res_off = prune_cold_tail_trustkl(candidates, MiniCpm5TrustKlTopKConfig::from_env());
    RW_CHECK(!res_off.pruning_applied);
    RW_CHECK(res_off.kept_active_count == 16);
    RW_NEAR(res_off.delta_kld_upper_bound, 0.0, 1e-12);
    RW_NEAR(res_off.renormalized_weight_sum, 3.66, 1e-4);

    // 4b. Opt-in Silver preset -> prunes cold tail down to K_min=12, preserves sum=3.66, Delta-KLD <= 0.005
    set_env_portable("STRATA_MINICPM5_TRUSTKL_TOPK", "1");
    auto cfg = MiniCpm5TrustKlTopKConfig::from_env();
    RW_CHECK(cfg.enabled);
    cfg.tail_weight_threshold = 0.045;
    cfg.max_tail_mass = 0.10;
    cfg.kld_cap = 0.005;

    const auto res_on = prune_cold_tail_trustkl(candidates, cfg);
    RW_CHECK(res_on.kept_active_count >= kMiniCpm5MinTopK);
    RW_CHECK(res_on.kept_active_count <= kMiniCpm5BaseTopK);
    RW_CHECK(res_on.delta_kld_upper_bound <= 0.005);
    RW_CHECK(res_on.kld_bound_verified);
    RW_CHECK(res_on.weight_sum_verified);

    double kept_sum = 0.0;
    for (const auto& e : res_on.kept_experts) {
        kept_sum += e.weight;
    }
    RW_NEAR(kept_sum, 3.66, 1e-4);
    RW_NEAR(res_on.renormalized_weight_sum, 3.66, 1e-4);

    clear_all_12_flags();
}

// -----------------------------------------------------------------------------
// Suite 5: Zero-copy 64B cache-line MoE mailbox alignment & lock-free round-trip
// -----------------------------------------------------------------------------
void test_zero_copy_moe_mailbox_alignment_and_roundtrip() {
    using namespace strata::core;

    static_assert(alignof(ZeroCopyMoeMailboxSlot) == 64u, "64B slot alignment");
    static_assert(sizeof(ZeroCopyMoeMailboxSlot) % 64u == 0u, "64B slot size multiple");
    static_assert(offsetof(ZeroCopyMoeMailboxSlot, gpu_req_seq) % 64u == 0u, "64B gpu_req_seq");
    static_assert(offsetof(ZeroCopyMoeMailboxSlot, cpu_done_seq) % 64u == 0u, "64B cpu_done_seq");
    static_assert(offsetof(ZeroCopyMoeMailboxSlot, layer_id) % 64u == 0u, "64B layer_id");
    static_assert(offsetof(ZeroCopyMoeMailboxSlot, hidden_in) % 64u == 0u, "64B hidden_in");
    static_assert(offsetof(ZeroCopyMoeMailboxSlot, cold_out) % 64u == 0u, "64B cold_out");

    ZeroCopyMoeMailboxSlot slot{};
    slot.reset();
    RW_CHECK(reinterpret_cast<std::uintptr_t>(&slot) % 64u == 0u);

    std::array<float, 64> hidden{};
    for (size_t i = 0; i < hidden.size(); ++i) {
        hidden[i] = static_cast<float>(i + 1) * 0.25f;
    }
    const std::array<int32_t, 2> cold_ids = {142, 159};
    const std::array<float, 2> cold_weights = {0.12f, 0.08f};

    std::thread cpu_worker([&]() {
        const uint64_t seq = slot.wait_request(0ull, 64u);
        RW_CHECK(seq == 1ull);
        RW_CHECK(slot.layer_id == 7u);
        RW_CHECK(slot.n_cold_experts == 2u);
        RW_CHECK(slot.cold_expert_ids[0] == 142);
        RW_CHECK(slot.cold_expert_ids[1] == 159);
        for (size_t i = 0; i < 64u; ++i) {
            slot.cold_out[i] = slot.hidden_in[i] * (slot.cold_expert_weights[0] + slot.cold_expert_weights[1]);
        }
        slot.publish_completion(seq);
    });

    const uint64_t req_seq = slot.publish_request(
        7u, 2u, cold_ids.data(), cold_weights.data(), hidden.data(), hidden.size());
    RW_CHECK(req_seq == 1ull);
    slot.wait_completion(req_seq, 64u);
    cpu_worker.join();

    for (size_t i = 0; i < 64u; ++i) {
        RW_NEAR(slot.cold_out[i], hidden[i] * 0.20f, 1e-6);
    }
}

}  // namespace

int main() {
    test_all_12_flags_default_off_and_zero_kld();
    test_runtime_flags_and_dspark_quant_modes();
    test_octave_kv_sink_and_recent_invariants();
    test_trustkl_k16_to_k12_weight_sum_and_kld();
    test_zero_copy_moe_mailbox_alignment_and_roundtrip();

    if (g_failures > 0) {
        std::fprintf(stderr, "minicpm5_runtime_wiring_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("minicpm5_runtime_wiring_test: ALL 5 SUITES PASSED\n");
    return 0;
}
