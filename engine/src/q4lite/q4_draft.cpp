// src/q4lite/q4_draft.cpp - see q4_draft.hpp.  The lookup, the consensus rule, the SAM hybrid matcher and the numeric progression drafter live in src/spec/suffix_drafter.cpp (shared with the GGUF engine).
#include "q4_draft.hpp"

#include "strata/spec/sam_drafter.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "../kernels/hip/swift_kq_t26_head2bit_w4_gfx1101.hpp"

#include <algorithm>

namespace strata::q4lite {

int numeric_progression_draft(const std::vector<int>& hist, int digit0, int max_k, int* out) {
    return strata::spec::numeric_progression_draft(hist, digit0, max_k, reinterpret_cast<int32_t*>(out));
}

HostDrafter::HostDrafter(const LookupCfg& cfg, size_t capacity_tokens) : cfg_(cfg), cap_(capacity_tokens) {
    sfx_.reset(new strata::spec::SuffixDrafter(std::max(3, cfg_.min_match > 0 ? cfg_.min_match : 3), 64, cap_));
    sfx_->set_consensus(cfg_.cons_single);
    sfx_->set_numeric(cfg_.digit0);
    sfx_->set_shadow_sam(cfg_.sam_hybrid || strata::spec::SuffixDrafter::swift_sam_hybrid_from_env());
}

HostDrafter::~HostDrafter() = default;

bool HostDrafter::sam_hybrid_active() const noexcept {
    return cfg_.sam_hybrid || strata::spec::SuffixDrafter::swift_sam_hybrid_from_env();
}

void HostDrafter::rebuild(const std::vector<int>& seq) {
    sfx_->reset();
    sfx_->append(reinterpret_cast<const int32_t*>(seq.data()), seq.size());
}

void HostDrafter::sync(const std::vector<int>& seq) {
    const size_t have = sfx_->size();
    if (seq.size() < have) { rebuild(seq); return; }
    if (seq.size() > have) sfx_->append(reinterpret_cast<const int32_t*>(seq.data()) + have, seq.size() - have);
}

int HostDrafter::propose(int max_k, int* out, int* src, int* match) {
    if (src != nullptr) *src = kSrcMtp;
    if (match != nullptr) *match = 0;
    if (max_k <= 0 || out == nullptr) return 0;
    const bool sam_on = sam_hybrid_active();
    if (sfx_->shadow_sam_enabled() != sam_on) sfx_->set_shadow_sam(sam_on);

    max_k = std::min(max_k, 15);
    const int n = sfx_->propose(max_k, reinterpret_cast<int32_t*>(out));
    if (n < cfg_.min_len) return 0;
    const int last_src = sfx_->last_source();
    // the lookup is off (min_match 0): only a numeric or active SAM-hybrid proposal counts
    if (last_src == 1 && cfg_.min_match <= 0 && !sam_on) return 0;
    if (src != nullptr) {
        if (last_src == 2) *src = kSrcNumeric;
        else if (last_src == 3) *src = kSrcSam;
        else *src = kSrcLookup;
    }
    if (match != nullptr) *match = sfx_->last_match();
    return n;
}

bool HostDrafter::should_bypass_mtp(int src, int match_len, int draft_len, bool is_dflash2) const noexcept {
    if (!sam_hybrid_active()) return false;
    if (src != kSrcSam && src != kSrcLookup) return false;
    namespace kq_w4 = strata::kernels::swift_kq_t26_head2bit_w4;
    static_assert(kq_w4::kScratchBytes == 0 && kq_w4::kLdsBytes == 0 && kq_w4::kRowsPerWarp == 1,
                  "gfx1101 kq_t26_head2bit_w4 invariant violated");
    const bool kq_t26_on = kq_w4::swift_kq_t26_head2bit_w4_enabled();
    const int kq_t = std::clamp(draft_len, kq_w4::kMinVerifyT, kq_w4::kMaxVerifyT);
    const auto kq_plan = kq_w4::plan_kq_t26(kq_w4::kTypeQ4K, 2048, 2048, kq_t);
    (void) kq_t26_on;
    (void) kq_plan;
    const int skip_min = strata::spec::swift_sam_hybrid_skip_min(is_dflash2);
    return match_len >= skip_min && draft_len >= std::max(2, cfg_.min_len);
}

}  // namespace strata::q4lite
