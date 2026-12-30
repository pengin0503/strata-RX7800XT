#include "strata/core/hip_ttm_budget.hpp"

#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_failed;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                          \
    } while (0)

using namespace strata::core;

int main() {
    constexpr uint64_t GiB = 1024ull * 1024ull * 1024ull;
    constexpr uint64_t pages_15g = (15ull * GiB) / 4096ull;
    const uint64_t cap_15g = hip_ttm_total_cap_bytes(pages_15g);
    CHECK(cap_15g > 12ull * GiB && cap_15g < 13ull * GiB);
    CHECK(hip_ttm_total_cap_bytes(0) == 0);
    CHECK(hip_ttm_total_cap_bytes(1ull << 48) == 0);

    // Combined cap is min(85% TTM, MemAvailable); zero available is Unavailable.
    CHECK(combined_pin_cap_bytes(pages_15g, 32ull * GiB) == cap_15g);
    CHECK(combined_pin_cap_bytes(pages_15g, 4ull * GiB) == 4ull * GiB);
    CHECK(combined_pin_cap_bytes(pages_15g, 0) == 0);
    CHECK(combined_pin_cap_bytes(0, 32ull * GiB) == 0);

    // Status separates an unreadable cap from a readable cap with 0 remaining.
    CHECK(pin_budget_status(0, 0).state == PinBudgetState::Unavailable);
    CHECK(pin_budget_status(0, 0).remaining_bytes == 0);
    CHECK(pin_budget_status(cap_15g, cap_15g).state == PinBudgetState::Exhausted);
    CHECK(pin_budget_status(cap_15g, cap_15g + 4ull * GiB).state == PinBudgetState::Exhausted);
    CHECK(pin_budget_status(cap_15g, cap_15g - 1).state == PinBudgetState::Ok);
    CHECK(pin_budget_status(cap_15g, cap_15g - 1).remaining_bytes == 1);

    const uint64_t kv_1m = static_cast<uint64_t>(10.6 * static_cast<double>(GiB));
    CHECK(pin_budget_status(cap_15g, kv_1m).remaining_bytes > 2ull * GiB);
    CHECK(pin_budget_status(cap_15g, kv_1m).remaining_bytes < 2300ull * 1024ull * 1024ull);

    // Cap ±1 boundary and simultaneous KV + Expert reservations.
    PinnedBudget b;
    b.reset();
    b.set_cap(cap_15g);
    CHECK(b.reserve(PinnedBudget::kOwnerKv, kv_1m));
    CHECK(b.owner_bytes(PinnedBudget::kOwnerKv) == kv_1m);
    CHECK(b.reserve(PinnedBudget::kOwnerExpert, cap_15g - kv_1m));
    CHECK(b.status().state == PinBudgetState::Exhausted);
    CHECK(b.status().remaining_bytes == 0);
    CHECK(!b.reserve(PinnedBudget::kOwnerOther, 1));  // zero remaining is never unlimited
    CHECK(!b.reserve(PinnedBudget::kOwnerExpert, 1));
    CHECK(b.reserve(PinnedBudget::kOwnerKv, 0) == false);  // zero-length is a no-op
    CHECK(b.total_pinned() == cap_15g);

    // One release returns the exact owner's bytes; a second release of the same
    // range cannot underflow the owner counter or the shared total.
    b.release(PinnedBudget::kOwnerExpert, cap_15g - kv_1m);
    b.release(PinnedBudget::kOwnerExpert, cap_15g - kv_1m);
    CHECK(b.total_pinned() == kv_1m);
    CHECK(b.owner_bytes(PinnedBudget::kOwnerExpert) == 0);
    CHECK(b.reserve(PinnedBudget::kOwnerOther, cap_15g - kv_1m - 1));
    CHECK(!b.reserve(PinnedBudget::kOwnerExpert, 2));  // 1 byte short
    CHECK(b.reserve(PinnedBudget::kOwnerExpert, 1));   // exact fit
    CHECK(b.status().state == PinBudgetState::Exhausted);

    // Unreadable cap (0) blocks every reservation and is never "unlimited".
    b.set_cap(0);
    CHECK(b.status().state == PinBudgetState::Unavailable);
    CHECK(!b.reserve(PinnedBudget::kOwnerKv, 1));
    b.reset();
    CHECK(b.total_pinned() == 0 && b.cap() == 0);

    // Failed mid-allocation: releasing the owner's reservation restores room.
    b.set_cap(4096);
    CHECK(b.reserve(PinnedBudget::kOwnerKv, 2048));
    CHECK(!b.reserve(PinnedBudget::kOwnerExpert, 2049));
    b.release(PinnedBudget::kOwnerKv, 2048);
    CHECK(b.reserve(PinnedBudget::kOwnerExpert, 2049));
    CHECK(b.status().remaining_bytes == 4096 - 2049);

    // Reload: reset clears all owners and the cap before the next model's sizing.
    b.set_cap(8192);
    CHECK(b.reserve(PinnedBudget::kOwnerKv, 4096));
    b.reset();
    b.set_cap(2048);
    CHECK(b.total_pinned() == 0);
    CHECK(b.reserve(PinnedBudget::kOwnerKv, 2048));

    // Concurrent check+reserve cannot oversubscribe the shared ceiling.
    b.reset();
    b.set_cap(1000);
    std::vector<std::thread> ts;
    std::atomic<int> granted{0};
    for (int t = 0; t < 8; ++t) {
        ts.emplace_back([&, t] {
            for (int i = 0; i < 50; ++i)
                if (b.reserve(t % 2 ? PinnedBudget::kOwnerExpert : PinnedBudget::kOwnerKv, 25))
                    granted.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& th : ts) th.join();
    CHECK(granted.load() == 40);
    CHECK(b.total_pinned() == 1000);
    CHECK(b.status().state == PinBudgetState::Exhausted);

    // Opt-in flag parsing and live Linux readings (non-fatal if sysfs is hidden).
    CHECK(!amd_combined_pin_cap_enabled());
#if defined(__linux__)
    (void) ::setenv("STRATA_PF_COMBINED_PIN_CAP", "1", 1);
    CHECK(amd_combined_pin_cap_enabled());
    (void) ::setenv("STRATA_PF_COMBINED_PIN_CAP", "0", 1);
    CHECK(!amd_combined_pin_cap_enabled());
    (void) ::unsetenv("STRATA_PF_COMBINED_PIN_CAP");
#endif
#if defined(__linux__)
    (void) hip_linux_read_ttm_pages_limit();
    (void) hip_linux_read_mem_available_bytes();
#endif

    std::printf("hip_ttm_budget_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
