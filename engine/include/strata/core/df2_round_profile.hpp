#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::core {

// Plasm-style phase scoping, bounded reusable signal slots, and harvesting
// only at an existing fence. All names must be static string literals.
// Event creation and destruction stay with the owning device.
template<class Event>
struct Df2RoundProfile {
    // Start, context (4+2L), block (3+13L), head (4); pack validation caps L at 8.
    static constexpr std::size_t capacity = 1 + 4 + 3 + 4 + 15*8;
    std::array<Event,capacity> events{};
    std::vector<std::pair<std::string_view,double>> total;
    std::int64_t rounds = 0, dropped = 0;

    void start() {
        used = 0;
        valid = recording = true;
    }
    void seal() { recording = false; }

    template<class Create, class Record>
    void stamp(const char* name, Create create, Record record) {
        if (!recording || !valid) return;
        if (!name) { valid = false; return; }
        if (used == capacity) { valid = false; return; }
        auto& ev = events[used];
        if ((!ev && (!create(ev) || !ev)) || !record(ev)) { valid = false; return; }
        names[used++] = name;
    }

    // Never bridge an unrecorded boundary or charge an invalid partial
    // round. Reuse the cached name-to-total index when the sequence repeats.
    template<class Elapsed>
    bool harvest(Elapsed elapsed) {
        seal();
        if (!valid || used < 2) { valid = false; used = 0; ++dropped; return false; }
        for (std::size_t i = 1; i < used; ++i) {
            float& dt = times[i];
            if (!elapsed(events[i-1],events[i],dt) || !std::isfinite(dt) || dt < 0) {
                valid = false;
                used = 0;
                ++dropped;
                return false;
            }
        }
        for (std::size_t i = 1; i < used; ++i) {
            auto& slot = slots[i];
            if (slot >= total.size() || total[slot].first.data() != names[i]) {
                const std::string_view name(names[i]);
                slot = 0;
                while (slot < total.size() && total[slot].first != name) ++slot;
                if (slot == total.size()) total.emplace_back(name,0.0);
            }
            total[slot].second += times[i];
        }
        valid = false;
        used = 0;
        ++rounds;
        return true;
    }

private:
    bool valid = false, recording = false;
    std::size_t used = 0;
    std::array<const char*,capacity> names{};
    std::array<std::size_t,capacity> slots{};
    std::array<float,capacity> times{};
};

}  // namespace strata::core
