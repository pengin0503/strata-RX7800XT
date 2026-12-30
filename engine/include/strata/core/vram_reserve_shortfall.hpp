// strata/core/vram_reserve_shortfall.hpp - X23 (upstream reserve shortfall check at request start):
// report the first time a request falls below an explicitly requested --vram-reserve-mib and
// each further drop of at least 128 MiB from the last note.  The watch is per device: free VRAM
// on an RTX 3060 never offsets a shortfall on the AMD card.  Pure CPU, no CUDA:
// tests/core/vram_reserve_shortfall_test.cpp.
#pragma once

#include <cstdint>
#include <string>

namespace strata::core {

constexpr int64_t kReserveShortfallStepMiB = 128;

struct ReserveShortfallNotice {
    bool due = false;
    bool first_below = false;
    bool step_down = false;
    int64_t shortfall_mib = 0;
};

class ReserveShortfallWatch {
public:
    /// `free_mib`: free VRAM of THIS target card at request start (-1: unavailable).
    /// `explicit_reserve_mib`: user-requested --vram-reserve-mib (<=0: no explicit promise).
    ReserveShortfallNotice observe(int64_t free_mib, int64_t explicit_reserve_mib) {
        ReserveShortfallNotice n;
        if (free_mib < 0 || explicit_reserve_mib <= 0) return n;
        if (free_mib >= explicit_reserve_mib) return n;
        n.shortfall_mib = explicit_reserve_mib - free_mib;
        if (!armed_) {
            armed_ = true;
            last_notified_mib_ = free_mib;
            n.due = n.first_below = true;
            return n;
        }
        if (free_mib <= last_notified_mib_ - kReserveShortfallStepMiB) {
            last_notified_mib_ = free_mib;
            n.due = n.step_down = true;
        }
        return n;
    }

    /// Call on engine reload / model switch: the shortfall history belongs to one loaded model.
    void reset() { armed_ = false; last_notified_mib_ = 0; }
    bool armed() const { return armed_; }
    int64_t last_notified_mib() const { return last_notified_mib_; }

private:
    bool armed_ = false;
    int64_t last_notified_mib_ = 0;
};

/// Startup audit record: planned vs actually resident expert slots must be kept distinct from
/// the hit rate; an unknown planned count (-1) is "unknown", never zero shortfall.
struct ExpertSlotAudit {
    int device = 0;
    int64_t planned_slots = -1;
    int64_t actual_slots = -1;
    int64_t total_experts = -1;
    int64_t reserve_mib = -1;
    bool late_priced = false;

    int64_t missing_slots() const {
        if (planned_slots < 0 || actual_slots < 0) return -1;
        return planned_slots > actual_slots ? planned_slots - actual_slots : 0;
    }

    std::string describe() const {
        return "device=" + std::to_string(device) +
               " planned_slots=" + (planned_slots < 0 ? std::string("unknown") : std::to_string(planned_slots)) +
               " actual_slots=" + (actual_slots < 0 ? std::string("unknown") : std::to_string(actual_slots)) +
               " total_experts=" + (total_experts < 0 ? std::string("unknown") : std::to_string(total_experts)) +
               " reserve_mib=" + (reserve_mib < 0 ? std::string("none") : std::to_string(reserve_mib)) +
               " late_priced=" + (late_priced ? "1" : "0") +
               " missing_slots=" + (missing_slots() < 0 ? std::string("unknown") : std::to_string(missing_slots()));
    }
};

}  // namespace strata::core
