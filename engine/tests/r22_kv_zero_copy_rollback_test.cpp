#include "strata/memory/r22_kv_zero_copy_rollback.hpp"

#include <cassert>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace strata::memory::r22;

// Compile-time alignas(16) verification for all public structs.
static_assert(alignof(ZeroCopyRollbackConfig) >= 16, "ZeroCopyRollbackConfig must be alignas(16)");
static_assert(alignof(VramBudgetReport) >= 16, "VramBudgetReport must be alignas(16)");
static_assert(alignof(PhysicalBlockMeta) >= 16, "PhysicalBlockMeta must be alignas(16)");
static_assert(alignof(GdnStateSlot) >= 16, "GdnStateSlot must be alignas(16)");
static_assert(alignof(SpeculativeCheckpoint) >= 16, "SpeculativeCheckpoint must be alignas(16)");
static_assert(alignof(RollbackOutcome) >= 16, "RollbackOutcome must be alignas(16)");
static_assert(alignof(RollbackMetrics) >= 16, "RollbackMetrics must be alignas(16)");
static_assert(alignof(InvariantReport) >= 16, "InvariantReport must be alignas(16)");
static_assert(alignof(PrefixCacheEntry) >= 16, "PrefixCacheEntry must be alignas(16)");

constexpr uint64_t kGoldenInitialDigest = 0x517cc1b727220a95ULL;

void test_env_default_off_and_clamping() {
    unsetenv("STRATA_R22_ZERO_COPY_ROLLBACK");
    unsetenv("STRATA_HIP_SAFE_CAP_MIB");

    ZeroCopyRollbackConfig cfg_default = ZeroCopyRollbackConfig::from_env(false);
    assert(!cfg_default.enabled);
    assert(cfg_default.safe_cap_mib == kHeadlessSafeCapMiB);

    ZeroCopyRollbackConfig cfg_display = ZeroCopyRollbackConfig::from_env(true);
    assert(!cfg_display.enabled);
    assert(cfg_display.safe_cap_mib == kDisplaySafeCapMiB);

    setenv("STRATA_R22_ZERO_COPY_ROLLBACK", "0", 1);
    assert(!ZeroCopyRollbackConfig::from_env(false).enabled);

    setenv("STRATA_R22_ZERO_COPY_ROLLBACK", "1", 1);
    assert(ZeroCopyRollbackConfig::from_env(false).enabled);

    // Dynamic re-read proves env flags are never statically cached.
    setenv("STRATA_R22_ZERO_COPY_ROLLBACK", "0", 1);
    assert(!ZeroCopyRollbackConfig::from_env(false).enabled);

    // Safe-cap clamping: values above hardware safe cap must clamp down.
    setenv("STRATA_HIP_SAFE_CAP_MIB", "24576", 1);
    assert(ZeroCopyRollbackConfig::from_env(false).safe_cap_mib == kHeadlessSafeCapMiB);
    assert(ZeroCopyRollbackConfig::from_env(true).safe_cap_mib == kDisplaySafeCapMiB);

    // Valid lower cap is respected.
    setenv("STRATA_HIP_SAFE_CAP_MIB", "14336", 1);
    assert(ZeroCopyRollbackConfig::from_env(false).safe_cap_mib == 14336ULL);

    unsetenv("STRATA_R22_ZERO_COPY_ROLLBACK");
    unsetenv("STRATA_HIP_SAFE_CAP_MIB");
}

void test_vram_safe_cap_enforcement() {
    // 1. Headless mode (15872 MiB cap): 12288 MiB base + 420 MiB GDN ring (7*60 MiB) + KV pool.
    // Remaining for KV + metadata = 15872 - 12288 - 420 = 3164 MiB.
    // Each block = 16 tokens * 16 KiB = 256 KiB (0.25 MiB). 12000 blocks = 3000 MiB -> fits!
    ZeroCopyRollbackConfig cfg_ok{};
    cfg_ok.enabled = true;
    cfg_ok.display_attached = false;
    cfg_ok.safe_cap_mib = kHeadlessSafeCapMiB;
    cfg_ok.base_vram_reserved_bytes = 12288ULL * kMiB;
    cfg_ok.num_physical_blocks = 12000U;
    cfg_ok.gdn_ring_depth = 7U;
    cfg_ok.gdn_state_bytes = kDefaultGdnStateBytes;

    PagedKvZeroCopyRollbackManager mgr;
    assert(mgr.init(cfg_ok) == InitStatus::Ok);
    assert(mgr.vram_budget().within_safe_cap);
    assert(mgr.vram_budget().total_allocated_bytes <= kHeadlessSafeCapMiB * kMiB);

    // 2. Same config in Display mode (15360 MiB cap):
    // 12288 + 420 + 3000 = 15708 MiB > 15360 MiB -> MUST fail closed (0-SSD spill).
    ZeroCopyRollbackConfig cfg_display_over = cfg_ok;
    cfg_display_over.display_attached = true;
    cfg_display_over.safe_cap_mib = kDisplaySafeCapMiB;
    assert(mgr.init(cfg_display_over) == InitStatus::VramSafeCapExceeded);

    // 3. Headless overflow: 13000 blocks = 3250 MiB -> 12288 + 420 + 3250 = 15958 MiB > 15872 MiB.
    ZeroCopyRollbackConfig cfg_headless_over = cfg_ok;
    cfg_headless_over.num_physical_blocks = 13000U;
    assert(mgr.init(cfg_headless_over) == InitStatus::VramSafeCapExceeded);

    // 4. Display mode fitting strictly within 15360 MiB:
    // 12288 + 420 + 2500 (10000 blocks) = 15208 MiB <= 15360 MiB -> Ok.
    ZeroCopyRollbackConfig cfg_display_ok = cfg_display_over;
    cfg_display_ok.num_physical_blocks = 10000U;
    assert(mgr.init(cfg_display_ok) == InitStatus::Ok);
    assert(mgr.vram_budget().total_allocated_bytes <= kDisplaySafeCapMiB * kMiB);
}

void test_default_off_vs_opt_in_and_double_free_guard() {
    ZeroCopyRollbackConfig cfg{};
    cfg.enabled = false;  // Default-OFF
    cfg.num_physical_blocks = 64U;
    cfg.base_vram_reserved_bytes = 12288ULL * kMiB;

    PagedKvZeroCopyRollbackManager mgr;
    assert(mgr.init(cfg) == InitStatus::Ok);
    assert(!mgr.is_zero_copy_enabled());

    assert(mgr.begin_speculative_step({101, 102, 103, 104}));
    RollbackOutcome off_out = mgr.resolve_speculative_step(1U);
    assert(off_out.ok);
    assert(!off_out.zero_copy_path_used);
    assert(off_out.bytes_memcpy_eliminated_now == 0ULL);
    assert(off_out.new_seq_len == 1U);

    // Enable opt-in zero-copy rollback.
    cfg.enabled = true;
    assert(mgr.init(cfg) == InitStatus::Ok);
    assert(mgr.is_zero_copy_enabled());

    // Prefill 14 tokens so a T=6 step crosses a 16-token block boundary (allocates 1 tail block).
    std::vector<uint64_t> prefill(14);
    for (uint32_t i = 0; i < 14; ++i) {
        prefill[i] = 1000ULL + i;
    }
    assert(mgr.append_committed_tokens(prefill));
    assert(mgr.block_table_size() == 1U);

    const uint64_t pre_digest = mgr.active_gdn_digest();
    const uint32_t pre_ring_idx = mgr.active_gdn_ring_idx();

    assert(mgr.begin_speculative_step({2001, 2002, 2003, 2004, 2005, 2006}));
    assert(mgr.block_table_size() == 2U);

    // Reject all 6 tokens (accepted = 0): tail block must be reclaimed, GDN ring swapped back.
    RollbackOutcome rej_out = mgr.resolve_speculative_step(0U);
    assert(rej_out.ok);
    assert(rej_out.zero_copy_path_used);
    assert(rej_out.accepted_tokens == 0U);
    assert(rej_out.rejected_tokens == 6U);
    assert(rej_out.blocks_reclaimed_now == 1U);
    assert(rej_out.new_seq_len == 14U);
    assert(rej_out.new_block_table_len == 1U);
    assert(rej_out.active_gdn_ring_idx == pre_ring_idx);
    assert(rej_out.restored_gdn_digest == pre_digest);
    const uint64_t expected_saved = kDefaultGdnStateBytes + 6ULL * kDefaultKvBytesPerToken;
    assert(rej_out.bytes_memcpy_eliminated_now == expected_saved);

    // Double-free guard: releasing an already-free block must be blocked cleanly.
    const uint32_t free_bid = 63U;
    assert(!mgr.try_release_block_checked(free_bid));
    assert(mgr.metrics().double_free_attempts_blocked == 1ULL);
    assert(mgr.verify_invariants().ok);
}

struct StressSummary {
    uint64_t cycles = 0;
    uint64_t total_rejections = 0;
    uint64_t total_full_accepts = 0;
    uint64_t total_prefix_pins = 0;
    uint64_t total_prefix_evictions = 0;
    uint64_t total_sequence_resets = 0;
    uint64_t total_bytes_eliminated = 0;
    uint64_t min_bytes_per_rejection = UINT64_MAX;
    uint64_t max_bytes_per_rejection = 0;
    uint64_t state_mismatches = 0;
    uint64_t leak_count = 0;
    uint64_t double_free_count = 0;
};

StressSummary run_10k_randomized_stress_test() {
    ZeroCopyRollbackConfig cfg{};
    cfg.enabled = true;
    cfg.display_attached = false;
    cfg.safe_cap_mib = kHeadlessSafeCapMiB;
    cfg.max_spec_tokens = 6U;
    cfg.gdn_ring_depth = 7U;
    cfg.block_tokens = 16U;
    cfg.num_physical_blocks = 256U;
    cfg.max_prefix_entries = 96U;
    cfg.kv_bytes_per_token = kDefaultKvBytesPerToken;
    cfg.gdn_state_bytes = kDefaultGdnStateBytes;
    cfg.base_vram_reserved_bytes = 12288ULL * kMiB;

    PagedKvZeroCopyRollbackManager mgr;
    assert(mgr.init(cfg) == InitStatus::Ok);

    std::mt19937_64 rng(0x20261216ULL);
    std::uniform_int_distribution<uint32_t> dist_t(1U, 6U);
    std::uniform_int_distribution<uint32_t> dist_action(0U, 99U);
    std::uniform_int_distribution<uint64_t> dist_tok(1ULL, 151936ULL);

    std::vector<uint64_t> golden_tokens;
    uint64_t golden_digest = kGoldenInitialDigest;

    StressSummary summary{};
    constexpr uint64_t kCycles = 10000ULL;

    for (uint64_t cycle = 0; cycle < kCycles; ++cycle) {
        // Keep sequence length bounded well below pool capacity, and exercise resets.
        const uint32_t act = dist_action(rng);
        if (golden_tokens.size() >= 1800U || (act < 4U && !golden_tokens.empty())) {
            mgr.reset_sequence();
            golden_tokens.clear();
            golden_digest = kGoldenInitialDigest;
            ++summary.total_sequence_resets;
        }

        // Occasionally pin completed prefix blocks or evict LRU prefix blocks.
        if (act >= 4U && act < 24U) {
            mgr.pin_completed_prefix_blocks();
        } else if (act >= 24U && act < 38U && mgr.prefix_cache_size() > 0U) {
            const uint32_t evict_n = 1U + static_cast<uint32_t>(rng() % 4U);
            mgr.evict_prefix_lru(evict_n);
        }

        const uint32_t t = dist_t(rng);
        std::vector<uint64_t> draft(t);
        for (uint32_t k = 0; k < t; ++k) {
            draft[k] = dist_tok(rng);
        }

        if (!mgr.begin_speculative_step(draft)) {
            // If pool is tight due to pinned prefixes, reset sequence and retry next cycle.
            mgr.reset_sequence();
            golden_tokens.clear();
            golden_digest = kGoldenInitialDigest;
            ++summary.total_sequence_resets;
            continue;
        }

        std::uniform_int_distribution<uint32_t> dist_acc(0U, t);
        const uint32_t accepted = dist_acc(rng);
        const RollbackOutcome out = mgr.resolve_speculative_step(accepted);
        assert(out.ok);
        assert(out.zero_copy_path_used);

        // Advance independent golden reference by `accepted` tokens only.
        for (uint32_t k = 0; k < accepted; ++k) {
            golden_tokens.push_back(draft[k]);
            golden_digest =
                mix_gdn_state_digest(golden_digest, draft[k], golden_tokens.size());
        }

        if (accepted < t) {
            summary.min_bytes_per_rejection =
                std::min(summary.min_bytes_per_rejection, out.bytes_memcpy_eliminated_now);
            summary.max_bytes_per_rejection =
                std::max(summary.max_bytes_per_rejection, out.bytes_memcpy_eliminated_now);
        }

        // Verify exact state restoration (Delta-KLD = 0.0).
        if (mgr.seq_len() != golden_tokens.size() || mgr.active_gdn_digest() != golden_digest) {
            ++summary.state_mismatches;
        }

        // Verify exact KV token contents at boundary positions (head, recent tail, random spot).
        if (!golden_tokens.empty()) {
            const uint32_t check_positions[3] = {
                0U,
                static_cast<uint32_t>(golden_tokens.size() - 1U),
                static_cast<uint32_t>(rng() % golden_tokens.size()),
            };
            for (uint32_t pos : check_positions) {
                uint64_t got = 0ULL;
                const bool ok_read = mgr.read_kv_token(pos, got);
                if (!ok_read || got != golden_tokens[pos]) {
                    ++summary.state_mismatches;
                }
            }
        }

        // Verify full block/refcount invariants every 25 cycles (plus final cycle).
        if ((cycle % 25ULL) == 0ULL || cycle + 1ULL == kCycles) {
            const InvariantReport inv = mgr.verify_invariants();
            assert(inv.ok);
            summary.leak_count += inv.leaked_blocks;
            summary.double_free_count += inv.double_free_violations;
        }

        ++summary.cycles;
    }

    // Full teardown: release sequence + evict all remaining prefix cache blocks.
    mgr.reset_sequence();
    mgr.evict_prefix_lru(cfg.num_physical_blocks);

    const InvariantReport final_inv = mgr.verify_invariants();
    assert(final_inv.ok);
    assert(mgr.free_block_count() == cfg.num_physical_blocks);
    assert(mgr.prefix_cache_size() == 0U);
    assert(mgr.block_table_size() == 0U);

    summary.leak_count += final_inv.leaked_blocks;
    summary.double_free_count += final_inv.double_free_violations;
    summary.total_rejections = mgr.metrics().total_rejections;
    summary.total_full_accepts = mgr.metrics().total_full_accepts;
    summary.total_prefix_pins = mgr.metrics().prefix_pins;
    summary.total_prefix_evictions = mgr.metrics().prefix_evictions;
    summary.total_bytes_eliminated = mgr.metrics().total_bytes_memcpy_eliminated;

    assert(summary.state_mismatches == 0ULL);
    assert(summary.leak_count == 0ULL);
    assert(summary.double_free_count == 0ULL);
    return summary;
}

}  // namespace

int main() {
    test_env_default_off_and_clamping();
    test_vram_safe_cap_enforcement();
    test_default_off_vs_opt_in_and_double_free_guard();
    const StressSummary s = run_10k_randomized_stress_test();

    const double avg_bytes_per_rej =
        (s.total_rejections > 0ULL)
            ? static_cast<double>(s.total_bytes_eliminated) / static_cast<double>(s.total_rejections)
            : 0.0;
    const double total_gib_eliminated =
        static_cast<double>(s.total_bytes_eliminated) / (1024.0 * 1024.0 * 1024.0);

    std::cout << "=== R22 Lane 06: Paged KV Zero-Copy Rollback & GDN Snapshot Ring Test ===\n";
    std::cout << "PASS: alignas(16) static_asserts (9 structs)\n";
    std::cout << "PASS: default-OFF opt-in (STRATA_R22_ZERO_COPY_ROLLBACK=0) & dynamic env read\n";
    std::cout << "PASS: strict VRAM safe-cap enforcement (15872 MiB headless / 15360 MiB display, 0-SSD spill)\n";
    std::cout << "PASS: double-free guard & boundary rollback exactness (Delta-KLD = 0.0)\n";
    std::cout << "PASS: 10,000-cycle randomized accept/reject/prefix-evict stress test\n";
    std::cout << "  cycles_completed              : " << s.cycles << "\n";
    std::cout << "  total_rejections (acc < T)    : " << s.total_rejections << "\n";
    std::cout << "  total_full_accepts (acc == T) : " << s.total_full_accepts << "\n";
    std::cout << "  total_prefix_pins             : " << s.total_prefix_pins << "\n";
    std::cout << "  total_prefix_evictions        : " << s.total_prefix_evictions << "\n";
    std::cout << "  total_sequence_resets         : " << s.total_sequence_resets << "\n";
    std::cout << "  bytes_eliminated_per_rej_min  : " << s.min_bytes_per_rejection << " B\n";
    std::cout << "  bytes_eliminated_per_rej_max  : " << s.max_bytes_per_rejection << " B\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  bytes_eliminated_per_rej_avg  : " << avg_bytes_per_rej << " B ("
              << (avg_bytes_per_rej / (1024.0 * 1024.0)) << " MiB)\n";
    std::cout << "  total_bytes_eliminated_10k    : " << s.total_bytes_eliminated << " B ("
              << total_gib_eliminated << " GiB)\n";
    std::cout << "  exact_state_mismatches        : " << s.state_mismatches << "\n";
    std::cout << "  10k_cycle_leak_count          : " << s.leak_count << "\n";
    std::cout << "  10k_cycle_double_free_count   : " << s.double_free_count << "\n";
    return 0;
}
