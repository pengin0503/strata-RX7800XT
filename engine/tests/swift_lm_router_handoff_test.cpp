#include "strata/prefill/swift_lm_router_handoff.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #x); std::abort(); } } while (false)

int main() {
    using strata::prefill::swift_lm_router_handoff;
    using strata::prefill::swift_lm_router_mode;
    CHECK(swift_lm_router_mode(nullptr) == -1);
    for (const char* s : {"", "01", "1x", " 2", "3", "true"}) CHECK(swift_lm_router_mode(s) == -1);
    CHECK(swift_lm_router_mode("0") == 0 && swift_lm_router_mode("1") == 1 && swift_lm_router_mode("2") == 2);
    size_t schedules = 0;
    for (int rows : {1, 3, 127, 512, 4095, 4096, 4097, 8192, 16385, 32767})
        for (int mode = -1; mode <= 3; ++mode) for (bool byte_ids : {false, true})
            for (bool alias : {false, true}) for (bool weights_on_gpu : {false, true}) {
                const size_t routes = size_t(rows) * 8, slots = 2 * (routes + 16);
                constexpr uint32_t canary = 0x7fc03a27u;
                std::vector<uint32_t> stock(slots, canary), trial(stock), dev_ids(routes), dev_weights(routes);
                const auto plan = swift_lm_router_handoff(mode, rows, rows + 2, slots, alias, weights_on_gpu);
                CHECK(plan.weights_word_offset() == routes);
                CHECK(plan.mapped_ids == ((mode == 1 || mode == 2) && alias));
                CHECK(plan.mapped_weights == (mode == 2 && alias && !weights_on_gpu));
                auto* ids = reinterpret_cast<uint8_t*>(plan.mapped_ids ? trial.data() : dev_ids.data());
                auto* weights = plan.mapped_weights ? trial.data() + plan.weights_word_offset() : dev_weights.data();
                // Run the production layout's egress plan in multiple sub-chunks.
                for (size_t t = 0; t < size_t(rows); t += 4096) {
                    const size_t end = std::min(size_t(rows), t + 4096) * 8;
                    for (size_t j = t * 8; j < end; ++j) {
                        const uint32_t eid = uint32_t((j * 3 + t * 11) & 255);
                        if (byte_ids) { ids[j] = uint8_t(eid); reinterpret_cast<uint8_t*>(stock.data())[j] = uint8_t(eid); }
                        else { std::memcpy(ids + j * 4, &eid, 4); stock[j] = eid; }
                        // Raw FP32 including +/-0, NaNs and infinities, no arithmetic.
                        constexpr uint32_t ww[] = {0, 0x80000000u, 0x7f800000u, 0xff800000u, 0x7f812345u, 0x7fc00323u, 1, 0x3e800000u};
                        weights[j] = ww[j % 8];
                        if (!weights_on_gpu) stock[routes + j] = ww[j % 8];
                    }
                }
                if (!plan.mapped_ids) std::memcpy(trial.data(), dev_ids.data(), routes * (byte_ids ? 1 : 4));
                if (!plan.mapped_weights && !weights_on_gpu)
                    std::memcpy(trial.data() + routes, dev_weights.data(), routes * 4);
                CHECK(trial == stock);
                CHECK(!swift_lm_router_handoff(mode, rows, rows + 2, 2 * routes - 1, alias, weights_on_gpu).mapped_ids);
                ++schedules;
            }
    for (int64_t rows : {int64_t(-10), int64_t(0), int64_t(9), INT64_MAX})
        CHECK(!swift_lm_router_handoff(2, rows, 8, 128, true, false).mapped_ids);
    std::printf("Swift LM router handoff: %zu full layout schedules pass\n", schedules);
}
