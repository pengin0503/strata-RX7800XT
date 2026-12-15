// These are the actual session price functions, including stage alignment and QSA state layout.
#include "strata/core/geometry.hpp"
#include "strata/core/session.hpp"
#include "strata/core/session_rope_policy.hpp"

#include <cstdint>
#include <cstdio>

using namespace strata::core;

constexpr ModelGeometry kNativeGeometry{};
static_assert(session_with_rope_table(kNativeGeometry, true, true, true, nullptr, nullptr));
static_assert(session_with_rope_table(kNativeGeometry, true, true, true, "0", nullptr));
static_assert(session_with_rope_table(kNativeGeometry, true, true, true, "10", nullptr));
static_assert(session_with_rope_table(kNativeGeometry, true, true, true, "1", "1"));
static_assert(session_with_rope_table(kNativeGeometry, true, true, true, "1", "1x")); // same as native dispatch
static_assert(session_with_rope_table(kNativeGeometry, false, true, true, "1", nullptr));
static_assert(session_with_rope_table(kNativeGeometry, true, false, true, "1", nullptr));
static_assert(session_with_rope_table(kNativeGeometry, true, true, false, "1", nullptr));
static_assert(!session_with_rope_table(kNativeGeometry, true, true, true, "1", "0"));
static_assert([] {
    ModelGeometry other = kNativeGeometry;
    other.n_rot = 32;
    return session_with_rope_table(other, true, true, true, "1", nullptr);
}());

int main() {
    ModelGeometry g = kCompiledGeometry;
    int failed = 0;
    const int64_t cap[] = {32768, 131072, 1048576};
    const int64_t ranges[][2] = {{0, -1}, {0, 2}, {2, 13}, {13, g.n_layers}};
    for (const int64_t cells : cap) {
        for (const auto& range : ranges) {
            const auto old = session_bytes(g, cells, g.n_expert_used, range[0], range[1]);
            const auto next = session_bytes(g, cells, g.n_expert_used, range[0], range[1], /*with_rope=*/false);
            const uint64_t expected = (uint64_t) cells * (g.n_rot / 2) * 2 * sizeof(float);
            if (old != next + expected) ++failed;
            std::printf("ctx=%lld stage=[%lld,%lld) saved=%llu expect=%llu B\n",
                        (long long) cells, (long long) range[0], (long long) range[1],
                        (unsigned long long) (old - next), (unsigned long long) expected);
        }
    }
    g.qsa_interval = g.n_layers + 1;
    if (session_bytes(g, cap[2], g.n_expert_used, 0, -1, false) !=
        session_bytes(g, cap[2], g.n_expert_used)) ++failed;
    return failed ? 1 : 0;
}
