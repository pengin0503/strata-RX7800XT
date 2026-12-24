// Hardware-free C++23 unit test for Wave 2 Linux HIP VMM (#10938) & TTM pin ceiling (#10733/#10612).
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t ttm_pin_cap_bytes(uint64_t limit_bytes) {
    if (limit_bytes == 0) return 0;
    const uint64_t margin = std::max<uint64_t>(1024ull << 20, limit_bytes / 8ull);
    return limit_bytes > margin ? (limit_bytes - margin) : 0;
}

constexpr bool ttm_can_pin(uint64_t cur, uint64_t req, uint64_t cap) {
    return cap == 0 || (cur < cap && req <= cap - cur);
}

constexpr uint64_t ttm_q4s_budget_after_kv(uint64_t ttm_pages, uint64_t kv_host_b) {
    const uint64_t ttm_raw = (ttm_pages * 4096ull / 4ull) * 3ull;
    return ttm_raw > kv_host_b ? (ttm_raw - kv_host_b) : 0;
}

bool hip_keep_kv_from_env(const char* v) {
    return !(v != nullptr && v[0] == '0');
}

struct MockVmmAccess {
    uint64_t base = 0x10000000ull;
    uint64_t gran = 2ull << 20;
    std::vector<bool> bits;
    std::vector<std::pair<uint64_t, uint64_t>> calls;
    int64_t fail_at = -1;

    explicit MockVmmAccess(size_t n) : bits(n, false) {}

    bool set_access(int64_t lo, int64_t hi) {
        if (hi <= lo) return true;
        int64_t i = lo;
        while (i < hi) {
            while (i < hi && bits[static_cast<size_t>(i)]) ++i;
            int64_t run_lo = i;
            while (i < hi && !bits[static_cast<size_t>(i)]) ++i;
            int64_t run_hi = i;
            for (int64_t g = run_lo; g < run_hi; ++g) {
                calls.emplace_back(base + static_cast<uint64_t>(g) * gran, gran);
                if (g == fail_at) return false;
                bits[static_cast<size_t>(g)] = true;
            }
        }
        return true;
    }
};

}  // namespace

int main() {
    assert(ttm_pin_cap_bytes(0) == 0);
    assert(ttm_pin_cap_bytes(1024ull << 20) == 0);
    assert(ttm_pin_cap_bytes(4ull << 30) == (3ull << 30));
    assert(ttm_pin_cap_bytes(16ull << 30) == (14ull << 30));

    assert(ttm_can_pin(0, 14ull << 30, 14ull << 30));
    assert(!ttm_can_pin(14ull << 30, 1, 14ull << 30));
    assert(!ttm_can_pin(std::numeric_limits<uint64_t>::max() - 10, 100, std::numeric_limits<uint64_t>::max()));
    assert(ttm_can_pin(100, 200, 0));

    assert(ttm_q4s_budget_after_kv(4194304ull, 4ull << 30) == (8ull << 30));
    assert(ttm_q4s_budget_after_kv(4194304ull, 20ull << 30) == 0);

    assert(hip_keep_kv_from_env(nullptr));
    assert(hip_keep_kv_from_env(""));
    assert(hip_keep_kv_from_env("1"));
    assert(!hip_keep_kv_from_env("0"));

    {
        MockVmmAccess m(8);
        assert(m.set_access(2, 2));
        assert(m.calls.empty());
        assert(m.set_access(1, 4));
        assert(m.calls.size() == 3);
        for (size_t k = 0; k < m.calls.size(); ++k) {
            assert(m.calls[k].first == m.base + (1 + k) * m.gran);
            assert(m.calls[k].second == m.gran);
        }
        m.calls.clear();
        m.fail_at = 5;
        assert(!m.set_access(0, 7));
        assert(m.bits[0] && m.bits[4] && !m.bits[5] && !m.bits[6]);
        assert(m.calls.size() == 3);
    }
    return 0;
}
