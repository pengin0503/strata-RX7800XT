#include "../engine/src/prefill/h11p_boverlap_qsa_scan_w3_gfx1101.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::prefill::h11p_w3;

static void test_env_default_and_parser() {
    // Unset / default must be 0 (disabled).
    unsetenv("STRATA_PF_H11P_BOVERLAP_W3");
    assert(!boverlap_w3_env_enabled());
    assert(!parse_boverlap_w3_env(nullptr));
    assert(!parse_boverlap_w3_env(""));
    assert(!parse_boverlap_w3_env("0"));
    assert(!parse_boverlap_w3_env("2"));
    assert(!parse_boverlap_w3_env("true"));
    assert(!parse_boverlap_w3_env("10"));
    assert(parse_boverlap_w3_env("1"));
    std::printf("[PASS] STRATA_PF_H11P_BOVERLAP_W3 default=0 & strict parser\n");
}

static void test_h11p_boverlap_schedule() {
    const int target_types[] = {kTypeIq3Xxs, kTypeIq2Xxs, kTypeIq3S};
    const char* names[] = {"IQ3_XXS", "IQ2_XXS", "IQ3_S"};

    for (size_t i = 0; i < 3; ++i) {
        for (int gu_i = 0; gu_i < 2; ++gu_i) {
            const bool gu = (gu_i == 1);
            H11pBOverlapSchedule::Config cfg{};
            cfg.qtype   = target_types[i];
            cfg.gu      = gu;
            cfg.bk      = 32;
            cfg.b_short = false;
            cfg.w2_db   = true;
            cfg.hgrid   = H11pBOverlapSchedule::default_hgrid_for_w3(target_types[i]);

            const auto m = H11pBOverlapSchedule::evaluate(cfg);
            assert(m.valid);
            assert(m.vgpr_ok && m.est_vgprs <= 176);
            assert(m.lds_ok && m.total_lds_bytes <= 24576);
            assert(m.scratch_ok && m.est_scratch_bytes == 0);
            std::printf("  %s %s (BK=32, BSHORT=0, W2_DB=1): VGPR=%d LDS=%d B SCR=%d B [%s]\n",
                        names[i], gu ? "GU  " : "Down",
                        m.est_vgprs, m.total_lds_bytes, m.est_scratch_bytes, m.reason);
        }
    }

    // Legacy BK=64 (HLD=72) exceeds 24 KiB LDS (36,864 B smem alone) — must report lds_ok=false.
    {
        H11pBOverlapSchedule::Config legacy{};
        legacy.qtype   = kTypeIq3Xxs;
        legacy.gu      = true;
        legacy.bk      = 64;
        legacy.b_short = false;
        legacy.w2_db   = true;
        legacy.hgrid   = true;
        const auto m = H11pBOverlapSchedule::evaluate(legacy);
        assert(!m.lds_ok && !m.valid);
        assert(m.vgpr_ok && m.scratch_ok);
    }

    // IQ2_XS GU with BSHORT=0 + W2_DB=1 exceeds 176 VGPRs (160 + 16 + 3 = 179).
    {
        H11pBOverlapSchedule::Config over{};
        over.qtype   = kTypeIq2Xs;
        over.gu      = true;
        over.bk      = 32;
        over.b_short = false;
        over.w2_db   = true;
        over.hgrid   = false;
        const auto m = H11pBOverlapSchedule::evaluate(over);
        assert(!m.vgpr_ok && !m.valid);
    }

    // Unsupported type / BK must fail cleanly.
    {
        H11pBOverlapSchedule::Config bad_t{};
        bad_t.qtype = 99;
        assert(!H11pBOverlapSchedule::evaluate(bad_t).valid);

        H11pBOverlapSchedule::Config bad_bk{};
        bad_bk.qtype = kTypeIq3Xxs;
        bad_bk.bk    = 48;
        assert(!H11pBOverlapSchedule::evaluate(bad_bk).valid);
    }

    std::printf("[PASS] H11pBOverlapSchedule bounds (IQ3_XXS, IQ2_XXS, IQ3_S)\n");
}

static void test_kstep_plan() {
    const int ks[]  = {1, 31, 32, 33, 63, 64, 65, 2048, 2049, 2079, 4096};
    const int bks[] = {32, 64};

    for (int bk : bks) {
        for (int k : ks) {
            const auto plan = h11p_boverlap_kstep_plan(k, bk);
            assert(plan.K == k && plan.BK == bk);
            assert(plan.num_stages == (k + bk - 1) / bk);
            assert(plan.has_tail == ((k % bk) != 0));
            assert(plan.all_prefetch_in_bounds);
            assert(static_cast<int>(plan.stages.size()) == plan.num_stages);

            int covered = 0;
            for (int s = 0; s < plan.num_stages; ++s) {
                const auto& st = plan.stages[static_cast<size_t>(s)];
                assert(st.stage == s);
                assert(st.k_begin == covered);
                assert(st.k_len > 0 && st.k_len <= bk);
                assert(st.k_begin + st.k_len <= k);
                assert(st.is_tail == (st.k_len < bk));
                assert(st.prefetch_in_bounds);
                if (s + 1 < plan.num_stages) {
                    assert(st.prefetch_b_stage == s + 1);
                    assert(st.prefetch_k_begin >= 0 && st.prefetch_k_begin + st.prefetch_k_len <= k);
                } else {
                    assert(st.prefetch_b_stage == -1);
                    assert(st.prefetch_k_begin == -1);
                    assert(st.prefetch_k_len == 0);
                }
                covered += st.k_len;
            }
            assert(covered == k);
        }
    }

    assert(h11p_boverlap_kstep_plan(0, 32).num_stages == 0);
    assert(h11p_boverlap_kstep_plan(128, 0).num_stages == 0);
    std::printf("[PASS] h11p_boverlap_kstep_plan full K + tail zero-OOB\n");
}

static void test_qsa_page_scan_prefetch() {
    assert(QsaPageScanPrefetchW3::extra_vram_bytes() == 0);
    assert(!QsaPageScanPrefetchW3::is_supported_page_size(0));
    assert(!QsaPageScanPrefetchW3::is_supported_page_size(8));
    assert(!QsaPageScanPrefetchW3::is_supported_page_size(128));

    const int64_t contexts[] = {
        98304,     // 96K
        262144,    // 256K
        524288,    // 512K
        1048576,   // 1M
    };
    const int page_sizes[] = {16, 32, 64};
    const double needle_depths[] = {0.10, 0.50, 0.88};
    const int64_t needle_len = 8;

    for (int64_t ctx : contexts) {
        for (int ps : page_sizes) {
            const int64_t num_pages = (ctx + ps - 1) / ps;
            std::vector<uint8_t> active(static_cast<size_t>(num_pages), 0);

            // Deterministic sparse background (~1 in 37 pages active).
            for (int64_t p = 0; p < num_pages; p += 37) {
                active[static_cast<size_t>(p)] = 1;
            }

            // Place 3 needles at 10%, 50%, 88% depth.
            QsaPageScanPrefetchW3::NeedleSpan needles[3];
            for (int n = 0; n < 3; ++n) {
                const int64_t tok = static_cast<int64_t>(static_cast<double>(ctx) * needle_depths[n]);
                needles[n] = QsaPageScanPrefetchW3::find_needle_pages(tok, needle_len, ps, ctx);
                assert(needles[n].valid);
                for (int64_t p = needles[n].first_page; p <= needles[n].last_page; ++p) {
                    active[static_cast<size_t>(p)] = 1;
                }
            }

            const auto ref  = QsaPageScanPrefetchW3::reference_scan(active.data(), ctx, ps);
            const auto fast = QsaPageScanPrefetchW3::scan_lookahead(active.data(), ctx, ps, 64);

            assert(ref.ok && fast.ok);
            assert(fast.page_size == ps);
            assert(fast.num_tokens == ctx);
            assert(fast.num_pages == num_pages);
            assert(fast.extra_vram_bytes == 0);
            assert(fast.prefetch_oob == 0);
            assert(fast.prefetch_issued == num_pages);
            assert(fast.active_pages == ref.active_pages);
            assert(fast.page_prefix == ref.page_prefix);
            assert(fast.selected_pages == ref.selected_pages);

            // Verify every needle page appears at its exact exclusive prefix slot.
            for (int n = 0; n < 3; ++n) {
                for (int64_t p = needles[n].first_page; p <= needles[n].last_page; ++p) {
                    const int32_t slot = fast.page_prefix[static_cast<size_t>(p)];
                    assert(slot >= 0 && slot < fast.active_pages);
                    assert(fast.selected_pages[static_cast<size_t>(slot)] == static_cast<int32_t>(p));
                }
            }
        }
        std::printf("[PASS] QsaPageScanPrefetchW3 ctx=%lld (page_size 16/32/64, 3 needles 10/50/88%%, 0 OOB, 0 B extra VRAM)\n",
                    static_cast<long long>(ctx));
    }

    // Invalid page size rejected cleanly.
    const uint8_t dummy = 1;
    assert(!QsaPageScanPrefetchW3::scan_lookahead(&dummy, 16, 128).ok);
}

int main() {
    test_env_default_and_parser();
    test_h11p_boverlap_schedule();
    test_kstep_plan();
    test_qsa_page_scan_prefetch();
    std::printf("ALL TRACK 5 W3 HOST TESTS PASSED.\n");
    return 0;
}
