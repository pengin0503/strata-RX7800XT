#include "swift_longctx_sdma_trim_w4_gfx1101.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace strata::prefill::swift_longctx_w4;

namespace {

std::set<uint32_t> expand_spans(const std::vector<SdmaPageSpan>& spans) {
    std::set<uint32_t> out;
    for (const auto& sp : spans) {
        assert(sp.page_count >= 1u);
        assert(sp.stride_pages >= 1u);
        for (uint32_t k = 0; k < sp.page_count; ++k) {
            const uint32_t pg = sp.start_page + k * sp.stride_pages;
            const auto [it, inserted] = out.insert(pg);
            (void)it;
            assert(inserted);  // spans must be pairwise disjoint
        }
    }
    return out;
}

void test_env_default_and_parser() {
    unsetenv("STRATA_SWIFT_LONGCTX_W4");
    assert(!swift_longctx_w4_env_enabled());
    assert(!parse_swift_longctx_w4_env(nullptr));
    assert(!parse_swift_longctx_w4_env(""));
    assert(!parse_swift_longctx_w4_env("0"));
    assert(!parse_swift_longctx_w4_env("2"));
    assert(!parse_swift_longctx_w4_env("true"));
    assert(!parse_swift_longctx_w4_env("10"));
    assert(parse_swift_longctx_w4_env("1"));
    std::printf("[PASS] STRATA_SWIFT_LONGCTX_W4 default=0 & strict parser\n");
}

void test_vram_headroom_and_trim_budget() {
    static_assert(kDisplaySafeCapMiB == 15360);
    static_assert(kHeadlessSafeCapMiB == 15872);
    static_assert(kMinFreeHeadroomMiB == 1536);

    // 1. Display mode within budget (no trim required).
    {
        TrimRingConfig cfg{};
        cfg.profile            = VramProfile::Display;
        cfg.base_resident_mib  = 11000;
        cfg.active_kv_mib      = 2000;
        cfg.transient_peak_mib = 800;  // total 13,800 -> free 1,560 >= 1,536
        const auto d = evaluate_kvg_trim_budget(cfg);
        assert(d.cap_mib == 15360);
        assert(d.enforced_headroom_mib == 1536);
        assert(d.effective_budget_mib == 13824);
        assert(d.projected_used_mib == 13800);
        assert(d.free_after_peak_mib == 1560);
        assert(d.headroom_ok);
        assert(!d.trigger_trim);
        assert(d.trim_mib == 0);
        assert(d.post_peak_refill_mib == 0);
        assert(d.swap_zero_safe);
    }

    // 2. Display mode exceeding budget -> trim triggered & deterministic refill.
    //    Caller attempts to weaken min_free_headroom_mib to 512 -> must still enforce 1,536 MiB.
    {
        TrimRingConfig cfg{};
        cfg.profile               = VramProfile::Display;
        cfg.min_free_headroom_mib = 512;
        cfg.base_resident_mib     = 11000;
        cfg.active_kv_mib         = 2400;
        cfg.transient_peak_mib    = 900;      // total 14,300 -> deficit 476 MiB vs 13,824
        cfg.kvg_page_bytes        = 4 * 1024 * 1024;  // 4 MiB pages
        const auto d = evaluate_kvg_trim_budget(cfg);
        assert(d.enforced_headroom_mib == 1536);
        assert(d.effective_budget_mib == 13824);
        assert(!d.headroom_ok);
        assert(d.trigger_trim);
        assert(d.budget_feasible);
        assert(d.swap_zero_safe);
        assert(d.trim_mib == 476);
        assert(d.trim_pages == 119);  // 476 / 4 = 119 pages
        // Post-peak: 11,000 + (2,400 - 476) = 12,924 -> headroom 900 -> full refill of 476 MiB.
        assert(d.post_peak_used_mib == 12924);
        assert(d.post_peak_refill_mib == 476);
        assert(d.post_peak_refill_pages == 119);
    }

    // 3. Same workload on Headless (15,872 MiB) fits without trimming (+512 MiB bonus).
    {
        TrimRingConfig cfg{};
        cfg.profile            = VramProfile::Headless;
        cfg.base_resident_mib  = 11000;
        cfg.active_kv_mib      = 2400;
        cfg.transient_peak_mib = 900;  // total 14,300 -> free 1,572 >= 1,536
        const auto d = evaluate_kvg_trim_budget(cfg);
        assert(d.cap_mib == 15872);
        assert(d.effective_budget_mib == 14336);
        assert(d.free_after_peak_mib == 1572);
        assert(d.headroom_ok);
        assert(!d.trigger_trim);
        assert(d.trim_mib == 0);
        assert(d.swap_zero_safe);
    }

    // 4. Infeasible base + peak exceeding effective budget -> trim clamped to active_kv_mib.
    {
        TrimRingConfig cfg{};
        cfg.profile            = VramProfile::Display;
        cfg.base_resident_mib  = 13000;
        cfg.active_kv_mib      = 500;
        cfg.transient_peak_mib = 1200;  // base+peak = 14,200 > 13,824
        const auto d = evaluate_kvg_trim_budget(cfg);
        assert(d.trigger_trim);
        assert(!d.budget_feasible);
        assert(!d.swap_zero_safe);
        assert(d.trim_mib == 500);
        assert(d.post_peak_refill_mib == 500);
    }

    std::printf("[PASS] Display/Headless >=1,536 MiB VRAM headroom, kvg_trim & post-peak refill\n");
}

void test_double_buffer_ring_alternation() {
    SdmaDoubleBufferRing ring{};
    constexpr uint64_t kSlotCap = 64ULL * 1024ULL * 1024ULL;  // 64 MiB/slot
    ring.reset(kSlotCap);

    assert(ring.in_flight_count() == 0);
    assert(ring.stall_wait_count == 0);

    // Oversized batch must be rejected without advancing slot index.
    uint32_t slot = 99;
    assert(!ring.stage_next(kSlotCap + 1, 1, &slot));
    assert(ring.next_slot_index == 0);

    // Stage 6 batches completing the prior slot before reusing it (zero stalls).
    for (uint32_t i = 0; i < 6; ++i) {
        const uint32_t expected_slot = i % 2u;
        assert(ring.stage_next(1024ULL * (i + 1u), i + 1u, &slot));
        assert(slot == expected_slot);
        assert(ring.slots[slot].generation == i + 1u);
        assert(ring.slots[slot].in_flight);
        if (i >= 1u) {
            // Complete the previous slot so next reuse never stalls.
            assert(ring.complete_slot((slot + 1u) % 2u));
        }
    }
    assert(ring.stall_wait_count == 0);
    assert(ring.in_flight_count() == 1);
    assert(ring.total_descriptors_staged == 21);

    // Reusing an in-flight slot must record a stall wait.
    assert(ring.stage_next(4096, 2, &slot));
    assert(slot == 0);
    assert(ring.in_flight_count() == 2);
    assert(ring.stage_next(4096, 2, &slot));
    assert(slot == 1);
    assert(ring.stall_wait_count == 1);

    assert(!ring.complete_slot(2));
    assert(ring.complete_slot(0));
    assert(ring.complete_slot(1));
    assert(ring.in_flight_count() == 0);

    std::printf("[PASS] 2-slot pinned-host SDMA double-buffer ring alternation & stall tracking\n");
}

void test_page_coalescing_exactness_and_reduction() {
    // 1. Empty and single page.
    {
        const auto empty_res = coalesce_sdma_page_spans({});
        assert(empty_res.spans.empty());
        assert(empty_res.unique_page_count == 0);
        assert(empty_res.descriptor_reduction_ratio() == 0.0);

        const auto single_res = coalesce_sdma_page_spans({42});
        assert(single_res.spans.size() == 1);
        assert(single_res.spans[0].start_page == 42);
        assert(single_res.spans[0].page_count == 1);
        assert(single_res.spans[0].stride_pages == 1);
    }

    // 2. Unsorted + duplicates + gaps + contiguous runs.
    {
        const std::vector<uint32_t> pages = {
            12, 10, 11, 10, 13,   // contiguous 10..13 (4 pages)
            30, 31, 30,           // contiguous 30..31 (2 pages)
            99,                   // isolated 99
            5, 4, 3, 2, 1, 0,     // contiguous 0..5 (6 pages)
        };
        const std::set<uint32_t> expected_set(pages.begin(), pages.end());
        const auto res = coalesce_sdma_page_spans(pages, 64, 1);

        assert(res.input_count == pages.size());
        assert(res.unique_page_count == expected_set.size());
        assert(res.coalesced_descriptors == 4);
        assert(res.descriptor_reduction_ratio() > 0.65);

        assert(res.spans[0].start_page == 0 && res.spans[0].page_count == 6);
        assert(res.spans[1].start_page == 10 && res.spans[1].page_count == 4);
        assert(res.spans[2].start_page == 30 && res.spans[2].page_count == 2);
        assert(res.spans[3].start_page == 99 && res.spans[3].page_count == 1);

        assert(expand_spans(res.spans) == expected_set);
    }

    // 3. max_span_pages splitting.
    {
        std::vector<uint32_t> run;
        for (uint32_t p = 100; p < 110; ++p) run.push_back(p);  // 10 contiguous pages
        const auto res = coalesce_sdma_page_spans(run, 4, 1);
        assert(res.spans.size() == 3);
        assert(res.spans[0].start_page == 100 && res.spans[0].page_count == 4);
        assert(res.spans[1].start_page == 104 && res.spans[1].page_count == 4);
        assert(res.spans[2].start_page == 108 && res.spans[2].page_count == 2);
        assert(expand_spans(res.spans) == std::set<uint32_t>(run.begin(), run.end()));

        // max_span_pages=0 clamps to 1.
        const auto res_one = coalesce_sdma_page_spans(run, 0, 1);
        assert(res_one.spans.size() == run.size());
        assert(expand_spans(res_one.spans) == std::set<uint32_t>(run.begin(), run.end()));
    }

    // 4. Stride-adjacent coalescing with exact page-set coverage.
    {
        const std::vector<uint32_t> strided = {20, 2, 14, 8, 26, 20};  // 2, 8, 14, 20, 26 (stride 6)
        const std::set<uint32_t> expected_set(strided.begin(), strided.end());

        // With max_stride_pages=1 -> no merging (5 spans).
        const auto no_stride = coalesce_sdma_page_spans(strided, 64, 1);
        assert(no_stride.coalesced_descriptors == 5);
        assert(expand_spans(no_stride.spans) == expected_set);

        // With max_stride_pages=8 -> single strided descriptor (stride=6, count=5).
        const auto with_stride = coalesce_sdma_page_spans(strided, 64, 8);
        assert(with_stride.coalesced_descriptors == 1);
        assert(with_stride.spans[0].start_page == 2);
        assert(with_stride.spans[0].page_count == 5);
        assert(with_stride.spans[0].stride_pages == 6);
        assert(expand_spans(with_stride.spans) == expected_set);
        assert(with_stride.descriptor_reduction_ratio() == 0.8);
    }

    // 5. Large burst transfer-count reduction check.
    {
        std::vector<uint32_t> hot;
        for (uint32_t b = 0; b < 8; ++b) {
            const uint32_t base = b * 100u;
            for (uint32_t k = 0; k < 16; ++k) hot.push_back(base + k);
        }
        const auto res = coalesce_sdma_page_spans(hot, 64, 1);
        assert(res.unique_page_count == 128);
        assert(res.coalesced_descriptors == 8);
        assert(res.descriptor_reduction_ratio() == 120.0 / 128.0);
        assert(expand_spans(res.spans) == std::set<uint32_t>(hot.begin(), hot.end()));
        std::printf("  QSA hot-page burst: %zu raw -> %zu coalesced (%.1f%% reduction)\n",
                    res.raw_descriptors,
                    res.coalesced_descriptors,
                    res.descriptor_reduction_ratio() * 100.0);
    }

    std::printf("[PASS] QSA hot-page coalescer exactness & PCIe descriptor reduction\n");
}

}  // namespace

int main() {
    test_env_default_and_parser();
    test_vram_headroom_and_trim_budget();
    test_double_buffer_ring_alternation();
    test_page_coalescing_exactness_and_reduction();
    std::printf("ALL TRACK 4 W4 TESTS PASSED\n");
    return 0;
}
