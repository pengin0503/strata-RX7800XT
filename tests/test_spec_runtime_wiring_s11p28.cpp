// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Track 8 Verification Test: Speculative Decoding Runtime Wiring (s11p28)
// Verifies active wiring of swift_spec_unified_dispatch.hpp across:
//   - engine/src/spec/controller.cpp
//   - engine/src/spec/draft_policy.cpp
//   - engine/src/spec/suffix_drafter.cpp
//   - engine/src/spec/draft_source.cpp
//   - engine/src/q4lite/q4_spec.cu (source-level contract check; no hipcc/nvcc required on host)
//   - engine/src/q4lite/q4_mtp.cu  (source-level contract check; no hipcc/nvcc required on host)

#include "strata/spec/controller.hpp"
#include "strata/spec/draft_policy.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"
#include "swift_spec_unified_dispatch.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace strata::spec {
size_t batch_mtp_auto_arena_margin_bytes() noexcept;
bool batch_mtp_compute_auto_arena_capacity(size_t free_bytes, size_t extra_margin_bytes,
                                           size_t* out_capacity_bytes) noexcept;
}  // namespace strata::spec

namespace {

using namespace strata::spec;
using namespace strata::spec::unified_dispatch;

class DummyDraftSource final : public DraftSource {
public:
    DummyDraftSource(int match_len, std::vector<int32_t> tokens)
        : match_len_(match_len), tokens_(std::move(tokens)) {}

    const char* name() const override { return "dummy"; }

    int propose(const int32_t*, int, int, int max_k, int32_t* out, int* match) override {
        if (!out || max_k <= 0) return 0;
        const int n = std::min<int>(max_k, static_cast<int>(tokens_.size()));
        for (int i = 0; i < n; ++i) out[i] = tokens_[static_cast<size_t>(i)];
        if (match) *match = match_len_;
        return n;
    }

private:
    int match_len_;
    std::vector<int32_t> tokens_;
};

void test_controller_wiring() {
    CostModel cm;
    cm.dense_ms = 5.0;
    cm.cpu_all_miss_ms = 4.0;
    cm.hit_rate = 0.75;
    cm.extra_use_cost = 0.1;
    cm.sync_ms = 0.2;
    cm.lookup_draft_ms = 0.05;
    cm.mtp_draft_ms = 0.4;
    for (int i = 0; i <= K_MAX; ++i) {
        cm.dense_ratio[static_cast<size_t>(i)] = 1.0 + 0.08 * static_cast<double>(i);
        cm.distinct_ratio[static_cast<size_t>(i)] = 1.0 + 0.35 * static_cast<double>(i);
    }

    // Default (toggle OFF): baseline deterministic behavior
    unsetenv("STRATA_SPEC_0236_POLICY");
    Controller c_off(cm, 0.0, 0.05);
    const Choice ch_off = c_off.choose(4, 10, true);
    assert(ch_off.tokens_per_ms > 0.0);

    // Observe full-accept vs partial-accept (exercises should_skip_rollback)
    Choice mtp_choice;
    mtp_choice.source = Source::Mtp;
    mtp_choice.k = 3;
    c_off.observe(mtp_choice, 3, 0);  // full accept -> skip_rollback == true
    c_off.observe(mtp_choice, 1, 0);  // partial accept -> skip_rollback == false

    // Opt-in (STRATA_SPEC_0236_POLICY=1): exercises RenewalRewardDraftGate in choose()
    setenv("STRATA_SPEC_0236_POLICY", "1", 1);
    Controller c_on(cm, 0.0, 0.05);
    const Choice ch_on = c_on.choose(0, 0, true);
    assert(ch_on.tokens_per_ms > 0.0);
    unsetenv("STRATA_SPEC_0236_POLICY");
}

void test_draft_policy_wiring() {
    DraftPolicy dp(6, 0.0);
    dp.observe_chain(2, 2, 3, 12, 10.0);  // full chain accept
    dp.observe_chain(2, 2, 2, 12, 10.5);  // partial chain accept

    size_t cap16 = 0;
    const size_t free16 = 16ULL * kBytesPerGiB;
    assert(batch_mtp_compute_auto_arena_capacity(free16, 0u, &cap16));
    assert(cap16 == free16 - batch_mtp_auto_arena_margin_bytes());

    size_t cap24 = 0;
    const size_t free24 = 24ULL * kBytesPerGiB;
    assert(batch_mtp_compute_auto_arena_capacity(free24, 0u, &cap24));
    assert(cap24 == free24 - batch_mtp_auto_arena_margin_bytes());
}

void test_draft_source_wiring() {
    DummyDraftSource src(8, {10, 11, 12, 13});
    const int32_t tail[] = {1, 2, 3, 4, 5, 6, 7, 8};
    int32_t out[4] = {};
    int match = 0;
    int source = -1;
    bool bypass_mtp = false;

    const int k = propose_hybrid_from_sources(
        src, tail, 8, 0, 4, 3, out, &match, &source, &bypass_mtp, /*is_dflash2=*/true);
    assert(k == 4);
    assert(match == 8);
    assert(source == 0);
    assert(out[0] == 10 && out[3] == 13);
    (void)bypass_mtp;
}

void test_suffix_drafter_wiring() {
    SuffixDrafter sd(3, 32, 4096);
    unsetenv("STRATA_SHARED_NGRAM8_CACHE");
    unsetenv("STRATA_SWIFT_DF2_OVERLAP_W3");
    sd.configure_from_env();

    std::vector<int64_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 1, 2, 3, 4, 5, 6, 7, 8};
    sd.set_prompt(prompt);
    int32_t out[4] = {};
    const int n = sd.propose(3, out);
    assert(n == 3);
    assert(out[0] == 99 && out[1] == 100 && out[2] == 101);
}

void verify_file_contains(const char* path, const std::vector<const char*>& needles) {
    std::ifstream ifs(path);
    assert(ifs.good());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string content = oss.str();
    for (const char* needle : needles) {
        assert(content.find(needle) != std::string::npos);
    }
}

void test_cuda_hip_source_wiring_contracts() {
    verify_file_contains("engine/src/q4lite/q4_spec.cu", {
        "#include \"../spec/swift_spec_unified_dispatch.hpp\"",
        "strata::spec::unified_dispatch::active_module_mask()",
        "strata::spec::PingPongGraphDepthPlan::build",
        "__HIP_PLATFORM_AMD__",
    });
    verify_file_contains("engine/src/q4lite/q4_mtp.cu", {
        "#include \"../spec/swift_spec_unified_dispatch.hpp\"",
        "strata::spec::PingPongGraphDepthPlan::build",
        "strata::spec::plan_partial_mtp_for_vram",
        "strata::spec::unified_dispatch::Spec0236Context::should_skip_rollback",
    });
}

}  // namespace

int main() {
    const uint32_t mask = active_module_mask();
    assert((mask & kStrata0236Mask) == kStrata0236Mask);
    test_controller_wiring();
    test_draft_policy_wiring();
    test_draft_source_wiring();
    test_suffix_drafter_wiring();
    test_cuda_hip_source_wiring_contracts();
    std::printf("PASS test_spec_runtime_wiring_s11p28: all 6 runtime files wired & verified (mask=0x%02x)\n", mask);
    return 0;
}
