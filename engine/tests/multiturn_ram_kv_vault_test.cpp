// engine/tests/multiturn_ram_kv_vault_test.cpp
//
// Standalone C++20 unit tests for Pack 26 Lane 5 (Wave 8-3):
// Multi-Turn RAM KV Vault (Content-Addressed Prefix Persistence in Pinned DDR5 RAM).

#include "strata/core/multiturn_ram_kv_vault.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

namespace {

int g_tests_passed = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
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

std::vector<std::uint32_t> make_tokens(std::uint32_t base, std::size_t count) {
    std::vector<std::uint32_t> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(base + static_cast<std::uint32_t>(i));
    }
    return out;
}

void reset_policy_envs() {
    using namespace strata::core;
    set_env_var(kMultiTurnRamVaultEnvToggle, nullptr);
    set_env_var(kMultiTurnRamVaultEnvKvFp8, nullptr);
    set_env_var(kMultiTurnRamVaultEnvHcQ8, nullptr);
    set_env_var(kMultiTurnRamVaultEnvAllowSsdSpill, nullptr);
    set_env_var(kMultiTurnRamVaultEnvZeroSsdPass, nullptr);
    set_env_var(kMultiTurnRamVaultEnvGdnLinearOnly, nullptr);
}

void test_dynamic_env_toggle() {
    using namespace strata::core;
    reset_policy_envs();

    // Default OFF when unset.
    CHECK(!multiturn_ram_kv_vault_enabled());

    // Exact "1" enables dynamically.
    set_env_var(kMultiTurnRamVaultEnvToggle, "1");
    CHECK(multiturn_ram_kv_vault_enabled());

    // Non-"1" values disable dynamically (proves NEVER static const-cached).
    set_env_var(kMultiTurnRamVaultEnvToggle, "0");
    CHECK(!multiturn_ram_kv_vault_enabled());

    set_env_var(kMultiTurnRamVaultEnvToggle, "true");
    CHECK(!multiturn_ram_kv_vault_enabled());

    set_env_var(kMultiTurnRamVaultEnvToggle, "");
    CHECK(!multiturn_ram_kv_vault_enabled());

    // Re-enable dynamically.
    set_env_var(kMultiTurnRamVaultEnvToggle, "1");
    CHECK(multiturn_ram_kv_vault_enabled());

    // Verify *_if_enabled APIs gate on live env state.
    MultiTurnRamKvVault vault;
    MultiTurnRamVaultModelGeometry geom{};
    geom.model_fingerprint = 0x1111222233334444ULL;
    geom.block_tokens = 16U;
    const auto tokens = make_tokens(100U, 32U);

    set_env_var(kMultiTurnRamVaultEnvToggle, "0");
    std::size_t stored = 99U;
    CHECK(vault.store_prefix_sequence_if_enabled(tokens, geom, MultiTurnRamVaultBlockRole::SystemPrompt, 0U, &stored) ==
          MultiTurnRamVaultStatus::FeatureDisabled);
    CHECK(stored == 0U);
    const auto off_match = vault.match_prefix_if_enabled(tokens, geom);
    CHECK(off_match.status == MultiTurnRamVaultStatus::FeatureDisabled);
    CHECK(off_match.zero_ssd_pass);
    const auto off_plan = vault.plan_h2d_restore_if_enabled(off_match, MultiTurnRamVaultGpuProfile::rx7800xt_gfx1101());
    CHECK(off_plan.status == MultiTurnRamVaultStatus::FeatureDisabled);
    CHECK(off_plan.zero_ssd_pass);

    set_env_var(kMultiTurnRamVaultEnvToggle, "1");
    CHECK(vault.store_prefix_sequence_if_enabled(tokens, geom, MultiTurnRamVaultBlockRole::SystemPrompt, 0U, &stored) ==
          MultiTurnRamVaultStatus::Ok);
    CHECK(stored == 2U);
    const auto on_match = vault.match_prefix_if_enabled(tokens, geom);
    CHECK(on_match.status == MultiTurnRamVaultStatus::Ok);
    CHECK(on_match.matched_blocks == 2U);
    CHECK(on_match.zero_ssd_pass);

    reset_policy_envs();
    ++g_tests_passed;
}

void test_zero_ssd_and_policy_invariants() {
    using namespace strata::core;
    reset_policy_envs();

    MultiTurnRamKvVault vault;
    CHECK(multiturn_ram_vault_runtime_policies_ok());

    // Reject config with allow_ssd_spill = true.
    MultiTurnRamVaultConfig bad_cfg{};
    bad_cfg.allow_ssd_spill = true;
    CHECK(!bad_cfg.is_valid());
    CHECK(vault.reconfigure(bad_cfg) == MultiTurnRamVaultStatus::SsdSpillForbidden);

    // Reject block requesting SSD storage tier.
    MultiTurnRamVaultBlockDesc ssd_desc{};
    ssd_desc.block_hash = 0xABC123ULL;
    ssd_desc.model_fingerprint = 0x55ULL;
    ssd_desc.size_bytes = 65536ULL;
    ssd_desc.token_count = 16U;
    ssd_desc.requested_tier = MultiTurnRamVaultStorageTier::SsdDiskForbidden;
    CHECK(vault.put_block(ssd_desc) == MultiTurnRamVaultStatus::SsdSpillForbidden);

    // Reject FP8 KV block (STRATA_KV_FP8=0).
    MultiTurnRamVaultBlockDesc fp8_desc = ssd_desc;
    fp8_desc.requested_tier = MultiTurnRamVaultStorageTier::PinnedDdr5Ram;
    fp8_desc.kv_dtype = MultiTurnRamVaultKvDtype::Fp8Forbidden;
    CHECK(vault.put_block(fp8_desc) == MultiTurnRamVaultStatus::PolicyViolation);

    // Reject HC_Q8 block (STRATA_HC_Q8=0).
    MultiTurnRamVaultBlockDesc hcq8_desc = ssd_desc;
    hcq8_desc.requested_tier = MultiTurnRamVaultStorageTier::PinnedDdr5Ram;
    hcq8_desc.hc_q8_requested = true;
    CHECK(vault.put_block(hcq8_desc) == MultiTurnRamVaultStatus::PolicyViolation);

    // Reject runtime env violations dynamically.
    MultiTurnRamVaultBlockDesc ok_desc = ssd_desc;
    ok_desc.requested_tier = MultiTurnRamVaultStorageTier::PinnedDdr5Ram;

    set_env_var(kMultiTurnRamVaultEnvKvFp8, "1");
    CHECK(!multiturn_ram_vault_kv_fp8_policy_ok());
    CHECK(vault.put_block(ok_desc) == MultiTurnRamVaultStatus::PolicyViolation);
    set_env_var(kMultiTurnRamVaultEnvKvFp8, "0");
    CHECK(multiturn_ram_vault_kv_fp8_policy_ok());

    set_env_var(kMultiTurnRamVaultEnvHcQ8, "1");
    CHECK(!multiturn_ram_vault_hc_q8_policy_ok());
    CHECK(vault.put_block(ok_desc) == MultiTurnRamVaultStatus::PolicyViolation);
    set_env_var(kMultiTurnRamVaultEnvHcQ8, "0");
    CHECK(multiturn_ram_vault_hc_q8_policy_ok());

    set_env_var(kMultiTurnRamVaultEnvAllowSsdSpill, "1");
    CHECK(!multiturn_ram_vault_zero_ssd_policy_ok());
    CHECK(vault.put_block(ok_desc) == MultiTurnRamVaultStatus::SsdSpillForbidden);
    set_env_var(kMultiTurnRamVaultEnvAllowSsdSpill, "0");
    CHECK(multiturn_ram_vault_zero_ssd_policy_ok());

    // Valid insert succeeds once policies are clean.
    CHECK(vault.put_block(ok_desc) == MultiTurnRamVaultStatus::Ok);

    const auto st = vault.stats();
    CHECK(st.ssd_bytes_written == 0ULL);
    CHECK(st.zero_ssd_pass);
    CHECK(st.ssd_spill_rejections >= 3ULL);
    CHECK(st.policy_rejections >= 4ULL);

    reset_policy_envs();
    ++g_tests_passed;
}

void test_model_agnostic_chained_hashing_and_isolation() {
    using namespace strata::core;
    reset_policy_envs();

    // Two distinct model architectures (e.g., 8B GQA FP16 vs 32B GQA Q8_0).
    MultiTurnRamVaultModelGeometry model_a{};
    model_a.model_fingerprint = 0xA100000000000001ULL;
    model_a.num_kv_layers = 32U;
    model_a.num_kv_heads = 8U;
    model_a.head_dim = 128U;
    model_a.block_tokens = 16U;
    model_a.kv_dtype = MultiTurnRamVaultKvDtype::Fp16;

    MultiTurnRamVaultModelGeometry model_b{};
    model_b.model_fingerprint = 0xB200000000000002ULL;
    model_b.num_kv_layers = 64U;
    model_b.num_kv_heads = 4U;
    model_b.head_dim = 128U;
    model_b.block_tokens = 16U;
    model_b.kv_dtype = MultiTurnRamVaultKvDtype::Q8_0;

    CHECK(model_a.is_valid());
    CHECK(model_b.is_valid());
    // Model A: 2 * 32 * 8 * 128 * 16 * 2B = 2 MiB per 16-token block.
    CHECK(model_a.bytes_per_block() == (2ULL << 20));
    // Model B: 2 * 64 * 4 * 128 * 16 * 1B = 1 MiB per 16-token block.
    CHECK(model_b.bytes_per_block() == (1ULL << 20));

    // Shared 48-token prefix (3 blocks), then diverging 4th block.
    auto seq1 = make_tokens(1000U, 64U);
    auto seq2 = seq1;
    seq2[50] += 777U;  // Diverge inside block 3 (tokens 48..63)

    const auto keys1_a = multiturn_ram_vault_compute_prefix_keys(seq1, model_a.block_tokens, model_a.model_fingerprint);
    const auto keys2_a = multiturn_ram_vault_compute_prefix_keys(seq2, model_a.block_tokens, model_a.model_fingerprint);
    const auto keys1_b = multiturn_ram_vault_compute_prefix_keys(seq1, model_b.block_tokens, model_b.model_fingerprint);

    CHECK(keys1_a.size() == 4U);
    CHECK(keys2_a.size() == 4U);
    CHECK(keys1_b.size() == 4U);

    // Blocks 0..2 match identically for Model A; block 3 diverges.
    CHECK(keys1_a[0].block_hash == keys2_a[0].block_hash);
    CHECK(keys1_a[1].block_hash == keys2_a[1].block_hash);
    CHECK(keys1_a[2].block_hash == keys2_a[2].block_hash);
    CHECK(keys1_a[3].block_hash != keys2_a[3].block_hash);
    CHECK(keys1_a[1].parent_hash == keys1_a[0].block_hash);
    CHECK(keys1_a[2].parent_hash == keys1_a[1].block_hash);

    // Identical tokens under Model B produce completely distinct hashes.
    for (std::size_t i = 0; i < 4U; ++i) {
        CHECK(keys1_a[i].block_hash != keys1_b[i].block_hash);
    }

    // Store seq1 for both models in the same vault; verify cross-model isolation + dedup.
    MultiTurnRamKvVault vault;
    CHECK(vault.store_prefix_sequence(seq1, model_a, MultiTurnRamVaultBlockRole::SystemPrompt) ==
          MultiTurnRamVaultStatus::Ok);
    CHECK(vault.store_prefix_sequence(seq1, model_b, MultiTurnRamVaultBlockRole::SystemPrompt) ==
          MultiTurnRamVaultStatus::Ok);
    CHECK(vault.stats().block_count == 8U);

    // Re-storing seq1 for model_a deduplicates all 4 blocks (no RAM growth).
    const std::uint64_t used_before = vault.stats().pinned_ram_used_bytes;
    CHECK(vault.store_prefix_sequence(seq1, model_a, MultiTurnRamVaultBlockRole::SystemPrompt) ==
          MultiTurnRamVaultStatus::Ok);
    CHECK(vault.stats().pinned_ram_used_bytes == used_before);
    CHECK(vault.stats().total_dedup_hits == 4ULL);

    // Prefix match for seq2 under model_a matches exactly 3 blocks (48 tokens), 16 remaining.
    const auto match = vault.match_prefix(seq2, model_a);
    CHECK(match.status == MultiTurnRamVaultStatus::Ok);
    CHECK(match.matched_blocks == 3U);
    CHECK(match.matched_tokens == 48U);
    CHECK(match.remaining_prefill_tokens == 16U);
    CHECK(match.matched_bytes == 3ULL * model_a.bytes_per_block());
    CHECK(std::fabs(match.prefix_hit_ratio - 0.75) < 1e-6);

    ++g_tests_passed;
}

void test_lru_k2_eviction_protects_hot_prefixes_from_thrashing() {
    using namespace strata::core;
    reset_policy_envs();

    // Small pinned RAM cap holding exactly 6 blocks of 1 MiB each.
    constexpr std::uint64_t kBlockSize = 1ULL << 20;
    MultiTurnRamVaultConfig cfg{};
    cfg.pinned_ram_cap_bytes = 6ULL * kBlockSize;
    cfg.correlated_reference_window_ticks = 2ULL;
    cfg.protect_system_and_tool_prefixes = true;

    MultiTurnRamKvVault vault(cfg);

    MultiTurnRamVaultModelGeometry geom{};
    geom.model_fingerprint = 0xC300000000000003ULL;
    geom.num_kv_layers = 32U;
    geom.num_kv_heads = 4U;
    geom.head_dim = 128U;
    geom.block_tokens = 16U;
    geom.kv_dtype = MultiTurnRamVaultKvDtype::Fp16;
    CHECK(geom.bytes_per_block() == kBlockSize);

    // 2-block hot system prompt + 1-block tool schema (total 3 blocks).
    const auto sys_tool_tokens = make_tokens(10U, 48U);
    const auto sys_keys = multiturn_ram_vault_compute_prefix_keys(
        sys_tool_tokens, geom.block_tokens, geom.model_fingerprint);
    CHECK(sys_keys.size() == 3U);

    // Turn 1: insert system + tool prefix blocks.
    CHECK(vault.store_prefix_sequence(sys_tool_tokens, geom, MultiTurnRamVaultBlockRole::SystemPrompt) ==
          MultiTurnRamVaultStatus::Ok);
    CHECK(vault.stats().block_count == 3U);
    // Still K=1 (not yet accessed in a second distinct turn).
    CHECK(!vault.peek(sys_keys[0].block_hash)->is_recurrent_k2());

    // Advance past correlated reference window (new turn 2) and match prefix -> promotes to K=2!
    vault.advance_tick(5ULL);
    const auto m2 = vault.match_prefix(sys_tool_tokens, geom);
    CHECK(m2.matched_blocks == 3U);
    for (const auto& k : sys_keys) {
        const auto* e = vault.peek(k.block_hash);
        CHECK(e != nullptr);
        CHECK(e->is_recurrent_k2());
        CHECK(e->distinct_turn_hits == 2ULL);
    }

    // Now simulate heavy one-off conversation turn thrashing: insert 20 unique one-off blocks!
    for (std::uint32_t i = 0; i < 20U; ++i) {
        MultiTurnRamVaultBlockDesc one_off{};
        one_off.block_hash = 0x90000000ULL + i;
        one_off.parent_hash = sys_keys.back().block_hash;
        one_off.model_fingerprint = geom.model_fingerprint;
        one_off.size_bytes = kBlockSize;
        one_off.block_index = 3U + i;
        one_off.token_count = 16U;
        one_off.kv_dtype = MultiTurnRamVaultKvDtype::Fp16;
        one_off.role = MultiTurnRamVaultBlockRole::ConversationTurn;
        CHECK(vault.put_block(one_off) == MultiTurnRamVaultStatus::Ok);
        CHECK(vault.stats().pinned_ram_used_bytes <= cfg.pinned_ram_cap_bytes);
    }

    // All 3 hot K=2 system/tool prefix blocks MUST still be resident in pinned DDR5 RAM!
    for (const auto& k : sys_keys) {
        CHECK(vault.contains(k.block_hash));
    }

    const auto st = vault.stats();
    CHECK(st.block_count == 6U);
    CHECK(st.pinned_ram_used_bytes == cfg.pinned_ram_cap_bytes);
    CHECK(st.evictions_one_off == 17ULL);
    CHECK(st.evictions_recurrent_k2 == 0ULL);
    CHECK(st.ssd_bytes_written == 0ULL);
    CHECK(st.zero_ssd_pass);

    // Shrink cap dynamically to 2 blocks -> must evict cleanly with 0 SSD writes.
    cfg.pinned_ram_cap_bytes = 2ULL * kBlockSize;
    CHECK(vault.reconfigure(cfg) == MultiTurnRamVaultStatus::Ok);
    CHECK(vault.stats().block_count == 2U);
    CHECK(vault.stats().pinned_ram_used_bytes == 2ULL * kBlockSize);
    CHECK(vault.stats().ssd_bytes_written == 0ULL);

    ++g_tests_passed;
}

void test_lru_k2_correlated_window_and_second_distance_ordering() {
    using namespace strata::core;
    reset_policy_envs();

    constexpr std::uint64_t kBlockSize = 4096ULL;
    MultiTurnRamVaultConfig cfg{};
    cfg.pinned_ram_cap_bytes = 2ULL * kBlockSize;
    cfg.correlated_reference_window_ticks = 4ULL;
    cfg.protect_system_and_tool_prefixes = false;

    MultiTurnRamKvVault vault(cfg);

    auto make_desc = [&](std::uint64_t h) {
        MultiTurnRamVaultBlockDesc d{};
        d.block_hash = h;
        d.model_fingerprint = 0x77ULL;
        d.size_bytes = kBlockSize;
        d.token_count = 16U;
        d.role = MultiTurnRamVaultBlockRole::Generic;
        return d;
    };

    // Insert A and B.
    CHECK(vault.put_block(make_desc(101ULL)) == MultiTurnRamVaultStatus::Ok);
    CHECK(vault.put_block(make_desc(202ULL)) == MultiTurnRamVaultStatus::Ok);

    // Touch B immediately (within correlated window = 4 ticks) -> must NOT become K=2!
    CHECK(vault.put_block(make_desc(202ULL)) == MultiTurnRamVaultStatus::Ok);
    CHECK(!vault.peek(202ULL)->is_recurrent_k2());

    // Advance past correlated window, touch A -> A becomes K=2.
    vault.advance_tick(10ULL);
    CHECK(vault.put_block(make_desc(101ULL)) == MultiTurnRamVaultStatus::Ok);
    CHECK(vault.peek(101ULL)->is_recurrent_k2());
    CHECK(!vault.peek(202ULL)->is_recurrent_k2());

    // Insert C -> B (still K=1) must be evicted, preserving A (K=2).
    CHECK(vault.put_block(make_desc(303ULL)) == MultiTurnRamVaultStatus::Ok);
    CHECK(vault.contains(101ULL));
    CHECK(!vault.contains(202ULL));
    CHECK(vault.contains(303ULL));

    // Promote C to K=2 at a newer second_last_access_tick than A.
    vault.advance_tick(10ULL);
    CHECK(vault.put_block(make_desc(303ULL)) == MultiTurnRamVaultStatus::Ok);
    CHECK(vault.peek(303ULL)->is_recurrent_k2());
    CHECK(vault.peek(101ULL)->second_last_access_tick < vault.peek(303ULL)->second_last_access_tick);

    // Insert D -> among two K=2 blocks (A and C), A has older second_last_access_tick so A evicts.
    CHECK(vault.put_block(make_desc(404ULL)) == MultiTurnRamVaultStatus::Ok);
    CHECK(!vault.contains(101ULL));
    CHECK(vault.contains(303ULL));
    CHECK(vault.contains(404ULL));
    CHECK(vault.stats().evictions_recurrent_k2 == 1ULL);

    ++g_tests_passed;
}

void test_h2d_restore_and_ttft_savings_planner_rx7800xt_and_rtx3060() {
    using namespace strata::core;
    reset_policy_envs();

    MultiTurnRamKvVault vault;
    CHECK(vault.config().is_within_recommended_ram_band());

    // Realistic 8B-class GQA FP16 model: 32 layers, 8 KV heads, 128 head_dim, 16 tokens/block = 2 MiB/block.
    MultiTurnRamVaultModelGeometry geom{};
    geom.model_fingerprint = 0xD400000000000004ULL;
    geom.num_kv_layers = 32U;
    geom.num_kv_heads = 8U;
    geom.head_dim = 128U;
    geom.block_tokens = 16U;
    geom.kv_dtype = MultiTurnRamVaultKvDtype::Fp16;

    // 4096-token cached multi-turn + tool-call prefix (256 blocks = 512 MiB KV), plus 256 new suffix tokens.
    const auto cached_prefix = make_tokens(5000U, 4096U);
    CHECK(vault.store_prefix_sequence(cached_prefix, geom, MultiTurnRamVaultBlockRole::ToolCallHistory) ==
          MultiTurnRamVaultStatus::Ok);

    auto full_turn = cached_prefix;
    const auto suffix = make_tokens(90000U, 256U);
    full_turn.insert(full_turn.end(), suffix.begin(), suffix.end());

    const auto match = vault.match_prefix(full_turn, geom);
    CHECK(match.status == MultiTurnRamVaultStatus::Ok);
    CHECK(match.matched_blocks == 256U);
    CHECK(match.matched_tokens == 4096U);
    CHECK(match.remaining_prefill_tokens == 256U);
    CHECK(match.matched_bytes == (512ULL << 20));  // 512 MiB

    // 1. RX 7800 XT (gfx1101) plan.
    constexpr auto rx7800xt = MultiTurnRamVaultGpuProfile::rx7800xt_gfx1101();
    CHECK(rx7800xt.is_valid());
    const auto rx_plan = vault.plan_h2d_restore(match, rx7800xt, 4ULL << 30);
    CHECK(rx_plan.status == MultiTurnRamVaultStatus::Ok);
    CHECK(rx_plan.gpu_target == MultiTurnRamVaultGpuTarget::Rx7800XtGfx1101);
    CHECK(rx_plan.fits_vram_budget);
    CHECK(rx_plan.recommend_restore);
    CHECK(rx_plan.zero_ssd_pass);
    CHECK(rx_plan.policy_ok);
    CHECK(rx_plan.h2d_restore_latency_ms > 15.0 && rx_plan.h2d_restore_latency_ms < 30.0);
    CHECK(rx_plan.ttft_savings_ms > 1000.0);
    CHECK(rx_plan.ttft_speedup_ratio > 8.0);

    // 2. RTX 3060 (sm_86) plan.
    constexpr auto rtx3060 = MultiTurnRamVaultGpuProfile::rtx3060_sm86();
    CHECK(rtx3060.is_valid());
    const auto nv_plan = vault.plan_h2d_restore(match, rtx3060, 4ULL << 30);
    CHECK(nv_plan.status == MultiTurnRamVaultStatus::Ok);
    CHECK(nv_plan.gpu_target == MultiTurnRamVaultGpuTarget::Rtx3060Sm86);
    CHECK(nv_plan.fits_vram_budget);
    CHECK(nv_plan.recommend_restore);
    CHECK(nv_plan.zero_ssd_pass);
    CHECK(nv_plan.h2d_restore_latency_ms > rx_plan.h2d_restore_latency_ms);  // 22.0 vs 24.5 GB/s
    CHECK(nv_plan.ttft_savings_ms > rx_plan.ttft_savings_ms);                // Slower prefill -> larger absolute savings

    // 3. Dual-GPU (RX 7800 XT + RTX 3060) plan.
    constexpr auto dual = MultiTurnRamVaultGpuProfile::dual_gpu_rx7800xt_rtx3060();
    CHECK(dual.is_valid());
    CHECK(dual.vram_total_bytes == (28ULL << 30));
    const auto dual_plan = vault.plan_h2d_restore(match, dual);
    CHECK(dual_plan.status == MultiTurnRamVaultStatus::Ok);
    CHECK(dual_plan.recommend_restore);

    // 4. Reject recommendation if available VRAM KV budget is smaller than transfer size.
    const auto tight_vram_plan = vault.plan_h2d_restore(match, rtx3060, 128ULL << 20);
    CHECK(tight_vram_plan.status == MultiTurnRamVaultStatus::Ok);
    CHECK(!tight_vram_plan.fits_vram_budget);
    CHECK(!tight_vram_plan.recommend_restore);

    // 5. Zero-match sequence does not recommend restore.
    const auto cold_tokens = make_tokens(777777U, 128U);
    const auto cold_match = vault.match_prefix(cold_tokens, geom);
    CHECK(cold_match.matched_blocks == 0U);
    const auto cold_plan = vault.plan_h2d_restore(cold_match, rx7800xt);
    CHECK(cold_plan.status == MultiTurnRamVaultStatus::Ok);
    CHECK(!cold_plan.recommend_restore);
    CHECK(cold_plan.ttft_savings_ms == 0.0);

    ++g_tests_passed;
}

void test_payload_storage_removal_and_edge_cases() {
    using namespace strata::core;
    reset_policy_envs();

    MultiTurnRamVaultConfig cfg{};
    cfg.pinned_ram_cap_bytes = 32768ULL;
    cfg.store_payload_bytes = true;

    MultiTurnRamKvVault vault(cfg);

    std::vector<std::uint8_t> payload(128U, 0x5AU);
    MultiTurnRamVaultBlockDesc desc{};
    desc.block_hash = 0x55556666ULL;
    desc.model_fingerprint = 0x99ULL;
    desc.size_bytes = 4096ULL;
    desc.token_count = 16U;

    CHECK(vault.put_block(desc, payload.data(), payload.size()) == MultiTurnRamVaultStatus::Ok);
    const auto* e = vault.peek(desc.block_hash);
    CHECK(e != nullptr);
    CHECK(e->payload.size() == 128U);
    CHECK(e->payload[0] == 0x5AU && e->payload[127] == 0x5AU);

    // Oversized block (> RAM cap) rejected cleanly.
    MultiTurnRamVaultBlockDesc huge = desc;
    huge.block_hash = 0x77778888ULL;
    huge.size_bytes = 65536ULL;
    CHECK(vault.put_block(huge) == MultiTurnRamVaultStatus::BlockExceedsRamCap);
    CHECK(!vault.contains(huge.block_hash));

    // Remove existing & missing block.
    CHECK(vault.remove_block(desc.block_hash) == MultiTurnRamVaultStatus::Ok);
    CHECK(vault.remove_block(desc.block_hash) == MultiTurnRamVaultStatus::NotFound);
    CHECK(vault.stats().pinned_ram_used_bytes == 0ULL);
    CHECK(vault.stats().block_count == 0U);

    // Enum name helpers sanity check.
    CHECK(multiturn_ram_vault_status_name(MultiTurnRamVaultStatus::Ok)[0] == 'O');
    CHECK(multiturn_ram_vault_gpu_target_name(MultiTurnRamVaultGpuTarget::Rx7800XtGfx1101)[0] == 'R');

    ++g_tests_passed;
}


void test_adversarial_regressions() {
    using namespace strata::core;
    reset_policy_envs();

    MultiTurnRamKvVault vault;
    MultiTurnRamVaultBlockDesc ok_desc{};
    ok_desc.block_hash = 0xCAFEBABEULL;
    ok_desc.model_fingerprint = 0x1234ULL;
    ok_desc.size_bytes = 4096ULL;
    ok_desc.token_count = 16U;

    // 1. Fail-closed STRATA_ZERO_SSD_PASS=0 and STRATA_GDN_LINEAR_ONLY=0
    set_env_var(kMultiTurnRamVaultEnvZeroSsdPass, "0");
    CHECK(!multiturn_ram_vault_zero_ssd_policy_ok());
    CHECK(!multiturn_ram_vault_runtime_policies_ok());
    CHECK(vault.put_block(ok_desc) == MultiTurnRamVaultStatus::SsdSpillForbidden);
    set_env_var(kMultiTurnRamVaultEnvZeroSsdPass, nullptr);

    set_env_var(kMultiTurnRamVaultEnvGdnLinearOnly, "0");
    CHECK(!multiturn_ram_vault_gdn_linear_only_policy_ok());
    CHECK(!multiturn_ram_vault_runtime_policies_ok());
    CHECK(vault.put_block(ok_desc) == MultiTurnRamVaultStatus::PolicyViolation);
    set_env_var(kMultiTurnRamVaultEnvGdnLinearOnly, nullptr);

    // 2. Unvalidated enum casts: requested_tier bypass, invalid role, invalid gpu target
    {
        MultiTurnRamVaultBlockDesc bad_tier = ok_desc;
        bad_tier.requested_tier = static_cast<MultiTurnRamVaultStorageTier>(99);
        CHECK(vault.put_block(bad_tier) == MultiTurnRamVaultStatus::SsdSpillForbidden);

        MultiTurnRamVaultBlockDesc bad_role = ok_desc;
        bad_role.role = static_cast<MultiTurnRamVaultBlockRole>(99);
        CHECK(vault.put_block(bad_role) == MultiTurnRamVaultStatus::InvalidBlock);

        auto bad_gpu = MultiTurnRamVaultGpuProfile::rtx3060_sm86();
        bad_gpu.target = static_cast<MultiTurnRamVaultGpuTarget>(99);
        CHECK(!bad_gpu.is_valid());
    }

    // 3. Integer overflow in bytes_per_block(): must saturate to UINT64_MAX, never wrap to 0
    {
        MultiTurnRamVaultModelGeometry huge_geom{};
        huge_geom.model_fingerprint = 0x9999ULL;
        huge_geom.num_kv_layers = (std::numeric_limits<std::uint32_t>::max)();
        huge_geom.num_kv_heads = (std::numeric_limits<std::uint32_t>::max)();
        huge_geom.head_dim = (std::numeric_limits<std::uint32_t>::max)();
        huge_geom.block_tokens = (std::numeric_limits<std::uint32_t>::max)();
        huge_geom.kv_dtype = MultiTurnRamVaultKvDtype::Fp16;
        CHECK(huge_geom.bytes_per_block() == (std::numeric_limits<std::uint64_t>::max)());
    }

    // 4. Subnormal / huge float handling in plan_h2d_restore() & GpuProfile::is_valid()
    {
        auto bad_gpu = MultiTurnRamVaultGpuProfile::rx7800xt_gfx1101();
        bad_gpu.pcie_h2d_effective_gbps = std::numeric_limits<double>::denorm_min();
        CHECK(!bad_gpu.is_valid());

        bad_gpu = MultiTurnRamVaultGpuProfile::rx7800xt_gfx1101();
        bad_gpu.dma_setup_overhead_us = 1e308;
        CHECK(!bad_gpu.is_valid());

        MultiTurnRamVaultPrefixMatch m{};
        m.status = MultiTurnRamVaultStatus::Ok;
        m.total_blocks = 4U;
        m.matched_blocks = 2U;
        m.total_tokens = 64U;
        m.matched_tokens = 32U;
        m.remaining_prefill_tokens = 32U;
        m.matched_bytes = 4ULL << 20;

        const auto plan = vault.plan_h2d_restore(
            m,
            MultiTurnRamVaultGpuProfile::rtx3060_sm86(),
            4ULL << 30,
            std::numeric_limits<double>::denorm_min());
        CHECK(plan.status == MultiTurnRamVaultStatus::Ok);
        CHECK(std::isfinite(plan.baseline_prefill_ttft_ms));
        CHECK(std::isfinite(plan.h2d_restore_latency_ms));
        CHECK(std::isfinite(plan.ttft_savings_ms));
        CHECK(std::isfinite(plan.ttft_speedup_ratio));
    }

    reset_policy_envs();
    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_zero_ssd_and_policy_invariants();
    test_model_agnostic_chained_hashing_and_isolation();
    test_lru_k2_eviction_protects_hot_prefixes_from_thrashing();
    test_lru_k2_correlated_window_and_second_distance_ordering();
    test_h2d_restore_and_ttft_savings_planner_rx7800xt_and_rtx3060();
    test_payload_storage_removal_and_edge_cases();
    test_adversarial_regressions();

    std::cout << "PASS: multiturn_ram_kv_vault_test (" << g_tests_passed
              << " test suites passed, 0-SSD PASS, STRATA_KV_FP8=0, STRATA_HC_Q8=0)\n";
    return 0;
}
