// engine/tests/core/ink_hip_promote_policy_test.cpp - the HIP hybrid engine's use of a promoted expert must not depend on timing (no GPU, no HIP).
// The HIP twin of ink_sy_promote_policy_test: the elastic VRAM cache used a copy only if its event had already completed at the time of the
// check (hipEventQuery), so the same routing with other copy timing computed an expert once from VRAM and once on the CPU, which round differently.
// MIT License - Copyright (c) 2026 Strata contributors
#include "ink_hip_promote_policy.h"

#include <cstdio>
#include <random>
#include <vector>

using namespace ink_hip;

namespace {
int failed = 0;
#define CHECK(expr)                                                                         \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);            \
            ++failed;                                                                       \
        }                                                                                   \
    } while (0)

std::vector<int> usable(bool async_poll, const std::vector<bool>& done) {
    std::vector<int> out;
    for (size_t i = 0; i < done.size(); ++i)
        if (ink_hip_promote_usable_now(async_poll, done[i])) out.push_back((int) i);
    return out;
}
}  // namespace

int main() {
    CHECK(!ink_hip_promote_async_poll(nullptr));
    CHECK(!ink_hip_promote_async_poll(""));
    CHECK(!ink_hip_promote_async_poll("0"));
    CHECK(ink_hip_promote_async_poll("1"));

    const auto base = cache_budget(size_t(8) << 30, size_t(4) << 20, false);
    const auto wide = cache_budget(size_t(8) << 30, size_t(4) << 20, true);
    CHECK(base.ring == size_t(256) << 20);
    CHECK(wide.ring == size_t(2) << 30);
    CHECK(!cache_budget(80, 64, true).staging_fits);
    CHECK(!cache_budget(1000, SIZE_MAX, false).staging_fits);
    for (size_t step = 1; step < 320; ++step) {
        for (size_t b = 0; b < 4800; b += 17) {
            const size_t stride = (step + 63u) / 64u * 64u;
            for (bool mode : {false, true}) {
                const auto plan = cache_budget(b, step, mode);
                if (plan.staging_fits) CHECK(plan.ring % stride == 0 && plan.resident + plan.ring + 2 * stride == b);
                else CHECK(plan.ring == 0);
            }
        }
    }
    ProbeEpoch epoch;
    uint64_t a = 0, b = 0;
    epoch.after_fence();
    epoch.claim(a);
    CHECK(epoch.claimed(a) && !epoch.claimed(b));
    epoch.claim(b);
    CHECK(epoch.claimed(a) && epoch.claimed(b));
    epoch.after_fence();
    CHECK(!epoch.claimed(a) && !epoch.claimed(b));
    std::mt19937 rng(11);
    const std::vector<int> all = {0, 1, 2, 3, 4, 5};
    int poll_differs = 0;
    std::vector<int> first_poll;
    for (int t = 0; t < 200; ++t) {
        std::vector<bool> done(6);
        for (size_t i = 0; i < done.size(); ++i) done[i] = (rng() & 1u) != 0;
        CHECK(usable(false, done) == all);   // the default: the same set for every timing
        const std::vector<int> p = usable(true, done);
        if (t == 0) first_poll = p;
        else if (p != first_poll) ++poll_differs;
    }
    CHECK(poll_differs > 0);   // the poll is what depended on timing
    if (failed == 0) std::printf("ink_hip_promote_policy_test: ok\n");
    return failed == 0 ? 0 : 1;
}
