// Native serial greedy decode: a witnessed lookup may leave only K/V upkeep
// for the MTP. The target still verifies every proposed token.
#pragma once

#include <cstdint>

namespace strata::spec {

class MtpLookupHandoff {
public:
    struct Probe { int count = -1, match = 0, source = 0; };
    struct Pick { int rows = 0, pad = 0; };
    Probe probe() const noexcept { return probe_; }
    int kv_only_rows() const noexcept { return rows_; }
    int64_t bypasses() const noexcept { return bypasses_; }
    // A lookup can leave no speculative cells at all. A cached
    // conversation needs the final accepted inputs' true MTP K/V, not
    // stale/absent lookahead, even when there is no next draft.
    bool requires_final_upkeep(bool reusable) const noexcept { return reusable && bypasses_ > 0; }

    // Policy's older lookup statistics were conditioned on MTP agreement.
    // After a root-only bypass verdict, require a fresh witnessed success
    // from the ordinary MTP-backed lookup before risking another one.
    void observe(bool lookup, int kept) noexcept {
        if (!lookup) return;
        if (rows_ > 0 && kept < 2) need_witness_ = true;
        if (rows_ == 0 && kept > 1) need_witness_ = false;
    }

    // Called after emitting a committed prefix and before producing the next
    // window. Keep the lookup probe even on a miss to avoid a second search.
    // Publish a K/V-only handoff only after its state update succeeds.
    template<class Lookup, class Choose, class Catchup, class FullDraft>
    bool prepare(bool enabled, bool finished, int mtp_rows, int room, Lookup lookup,
                 Choose choose, Catchup catchup, FullDraft full_draft) {
        probe_ = {};
        rows_ = 0;
        if (finished) return true;
        if (enabled && !need_witness_ && mtp_rows >= 2 && room >= mtp_rows) {
            probe_ = lookup();
            constexpr int kMinWitness = 8;
            if (probe_.count >= mtp_rows - 1 && probe_.match >= kMinWitness &&
                (probe_.source == 1 || probe_.source == 3)) {
                const auto pick = choose(probe_.count, probe_.match);
                if (pick.rows >= mtp_rows && pick.rows <= room &&
                    pick.rows - 1 <= probe_.count && pick.pad == 0) {
                    if (!catchup(pick.rows)) return false;
                    rows_ = pick.rows;
                    ++bypasses_;
                    return true;
                }
            }
        }
        return full_draft();
    }

private:
    Probe probe_;
    int rows_ = 0;
    bool need_witness_ = false;
    int64_t bypasses_ = 0;
};

}  // namespace strata::spec
