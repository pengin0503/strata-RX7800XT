#pragma once
// RX 7800 XT (gfx1101) Wave 3 native_h11p B-overlap schedule validator and
// 2-stage lookahead QSA block-prefix page scanner for streamed 96K..1M decode.
//
// Pure C++20 host/dispatch header: zero HIP/CUDA device intrinsics,
// zero inline ASM, zero static scratch pointers, zero hipMalloc, SCR = 0 B.
//
// Opt-in toggle: STRATA_PF_H11P_BOVERLAP_W3=0|1 (default 0 for safe A/B).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::prefill::h11p_w3 {

// GGUF/ggml quantization type IDs matching moe_fused_iq_h11p_wave2.hpp / T_*.
inline constexpr int kTypeIq2Xxs = 16;
inline constexpr int kTypeIq2Xs  = 17;
inline constexpr int kTypeIq3Xxs = 18;
inline constexpr int kTypeIq3S   = 21;
inline constexpr int kTypeIq2S   = 22;

// Strict opt-in toggle parser: only exact "1" enables Wave 3.
constexpr bool parse_boverlap_w3_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool boverlap_w3_env_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = parse_boverlap_w3_env(std::getenv("STRATA_PF_H11P_BOVERLAP_W3")) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

// ============================================================================
// 1. H11pBOverlapSchedule — BSHORT=0 double-buffered B overlap validator
// ============================================================================
struct H11pBOverlapSchedule {
    // Track 5 Wave 3 target ceilings on RX 7800 XT (gfx1101, 60 CUs / 30 WGPs).
    static constexpr int kMaxVgprs        = 176;
    static constexpr int kMaxLdsBytes     = 24 * 1024;   // 24,576 B
    static constexpr int kMaxScratchBytes = 0;

    // Tile geometry matching native_h11p_kernel (NW_ROWS=128, TP=2*kTileRows=128).
    static constexpr int kNwRows      = 128;
    static constexpr int kTpRows      = 128;
    static constexpr int kHld32       = 40;   // 32 halves + 8-half pad (16B-aligned uint4 loads)
    static constexpr int kHld64       = 72;   // 64 halves + 8-half pad (legacy BK=64)
    static constexpr int kMaxBatch    = 32;
    static constexpr int kSppBytes    = (kMaxBatch + 1) * static_cast<int>(sizeof(int));
    static constexpr int kSsignBytes  = 16;   // minimal 1x uint4 when sign bits injected in registers
    static constexpr int kAsyncBVgprs = 16;   // uint4 b0, b1, b2, b3 live across WMMA (BSHORT=0)

    static constexpr bool is_supported_qtype(int qtype) noexcept {
        return qtype == kTypeIq2Xxs || qtype == kTypeIq2Xs || qtype == kTypeIq2S ||
               qtype == kTypeIq3Xxs || qtype == kTypeIq3S;
    }

    static constexpr int raw_words(int qtype) noexcept {
        if (qtype == kTypeIq3Xxs || qtype == kTypeIq3S) return 4;
        if (qtype == kTypeIq2Xxs || qtype == kTypeIq2Xs || qtype == kTypeIq2S) return 3;
        return 0;
    }

    // Matches grid_bytes(t) in moe_fused_iq_common.cuh.
    static constexpr int grid_bytes(int qtype) noexcept {
        switch (qtype) {
            case kTypeIq2Xxs: return 256 * 8;    // 2,048 B
            case kTypeIq2Xs:  return 512 * 8;    // 4,096 B
            case kTypeIq2S:   return 1024 * 8;   // 8,192 B
            case kTypeIq3Xxs: return 256 * 4;    // 1,024 B
            case kTypeIq3S:   return 512 * 4;    // 2,048 B
            default:          return 0;
        }
    }

    // Measured Session 10 Wave 1 baselines (gfx1101, BSHORT=1, W2_DB=0, SCR=0):
    //   IQ3_XXS GU:   147 VGPRs
    //   IQ3_XXS Down: 144 VGPRs
    //   IQ2_XXS GU:   157 VGPRs
    // Sibling formats use the same conservative estimates as moe_fused_iq_h11p_wave2.hpp.
    static constexpr int wave1_base_vgprs(int qtype, bool gu) noexcept {
        switch (qtype) {
            case kTypeIq3Xxs: return gu ? 147 : 144;
            case kTypeIq3S:   return gu ? 152 : 148;
            case kTypeIq2Xxs: return gu ? 157 : 150;
            case kTypeIq2Xs:  return gu ? 160 : 153;
            case kTypeIq2S:   return gu ? 160 : 153;
            default:          return 256;
        }
    }

    struct Config {
        int  qtype         = kTypeIq3Xxs;
        bool gu            = true;
        int  bk            = 32;      // 32 (Wave 3 <=24 KiB LDS) or 64 (legacy 36+ KiB LDS)
        bool b_short       = false;   // false => BSHORT=0 (async B overlap with WMMA)
        bool w2_db         = true;    // double-buffered raw weight regs
        bool hgrid         = true;    // FP16 expanded codebook (2 * grid_bytes)
        int  vgpr_override = 0;       // optional measured silicon VGPR count
    };

    struct Metrics {
        int         est_vgprs         = 0;
        int         smem_bytes        = 0;
        int         sgrid_bytes       = 0;
        int         ssign_bytes       = 0;
        int         spp_bytes         = 0;
        int         total_lds_bytes   = 0;
        int         est_scratch_bytes = 0;
        bool        vgpr_ok           = false;
        bool        lds_ok            = false;
        bool        scratch_ok        = false;
        bool        valid             = false;
        const char* reason            = "";
    };

    static constexpr int hld_for_bk(int bk) noexcept {
        if (bk == 32) return kHld32;
        if (bk == 64) return kHld64;
        return 0;
    }

    // Default Wave 3 hgrid policy: use FP16 hgrid where total LDS stays <= 24 KiB.
    static constexpr bool default_hgrid_for_w3(int qtype) noexcept {
        return qtype == kTypeIq3Xxs;
    }

    static constexpr Metrics evaluate(const Config& cfg) noexcept {
        Metrics m{};
        if (!is_supported_qtype(cfg.qtype)) {
            m.reason = "unsupported_qtype";
            return m;
        }
        const int hld = hld_for_bk(cfg.bk);
        if (hld == 0) {
            m.reason = "unsupported_bk";
            return m;
        }

        const int b_extra = cfg.b_short ? 0 : kAsyncBVgprs;
        const int db_extra = cfg.w2_db ? raw_words(cfg.qtype) : 0;
        const int computed_vgprs = wave1_base_vgprs(cfg.qtype, cfg.gu) + b_extra + db_extra;
        m.est_vgprs = (cfg.vgpr_override > 0) ? cfg.vgpr_override : computed_vgprs;

        m.smem_bytes = (kNwRows + kTpRows) * hld * static_cast<int>(sizeof(uint16_t));
        const int gb = grid_bytes(cfg.qtype);
        m.sgrid_bytes = cfg.hgrid ? (2 * gb) : gb;
        m.ssign_bytes = kSsignBytes;
        m.spp_bytes   = kSppBytes;
        m.total_lds_bytes = m.smem_bytes + m.sgrid_bytes + m.ssign_bytes + m.spp_bytes;

        // With register B overlap and VGPR <= 176, flat scratch stays strictly 0 B.
        m.est_scratch_bytes = (m.est_vgprs <= 256) ? 0 : ((m.est_vgprs - 256) * 4);

        m.vgpr_ok    = (m.est_vgprs <= kMaxVgprs);
        m.lds_ok     = (m.total_lds_bytes <= kMaxLdsBytes);
        m.scratch_ok = (m.est_scratch_bytes == kMaxScratchBytes);
        m.valid      = m.vgpr_ok && m.lds_ok && m.scratch_ok;

        if (!m.scratch_ok) {
            m.reason = "scratch_exceeded";
        } else if (!m.vgpr_ok) {
            m.reason = "vgpr_exceeded";
        } else if (!m.lds_ok) {
            m.reason = "lds_exceeded";
        } else {
            m.reason = cfg.b_short ? "valid_b_short" : "valid_boverlap_w3";
        }
        return m;
    }

    static constexpr bool is_valid_w3_overlap(int qtype, bool gu, int bk = 32,
                                              bool w2_db = true) noexcept {
        Config cfg{};
        cfg.qtype   = qtype;
        cfg.gu      = gu;
        cfg.bk      = bk;
        cfg.b_short = false;
        cfg.w2_db   = w2_db;
        cfg.hgrid   = default_hgrid_for_w3(qtype);
        return evaluate(cfg).valid;
    }
};

// Compile-time proofs for target gfx1101 IQ3_XXS / IQ3_S / IQ2_XXS BSHORT=0 Wave 3 configs.
static_assert(H11pBOverlapSchedule::is_valid_w3_overlap(kTypeIq3Xxs, true),
              "IQ3_XXS GU BSHORT=0 W3 must satisfy VGPR<=176, LDS<=24KiB, SCR=0");
static_assert(H11pBOverlapSchedule::is_valid_w3_overlap(kTypeIq3Xxs, false),
              "IQ3_XXS Down BSHORT=0 W3 must satisfy VGPR<=176, LDS<=24KiB, SCR=0");
static_assert(H11pBOverlapSchedule::is_valid_w3_overlap(kTypeIq3S, true),
              "IQ3_S GU BSHORT=0 W3 must satisfy VGPR<=176, LDS<=24KiB, SCR=0");
static_assert(H11pBOverlapSchedule::is_valid_w3_overlap(kTypeIq3S, false),
              "IQ3_S Down BSHORT=0 W3 must satisfy VGPR<=176, LDS<=24KiB, SCR=0");
static_assert(H11pBOverlapSchedule::is_valid_w3_overlap(kTypeIq2Xxs, true),
              "IQ2_XXS GU BSHORT=0 W3 must satisfy VGPR<=176, LDS<=24KiB, SCR=0");
static_assert(H11pBOverlapSchedule::is_valid_w3_overlap(kTypeIq2Xxs, false),
              "IQ2_XXS Down BSHORT=0 W3 must satisfy VGPR<=176, LDS<=24KiB, SCR=0");

// ============================================================================
// 2. h11p_boverlap_kstep_plan(K, BK) — full K + tail plan with zero OOB prefetch
// ============================================================================
struct KStepStage {
    int  stage              = 0;
    int  k_begin            = 0;
    int  k_len              = 0;
    bool is_tail            = false;
    int  w_slot             = 0;      // 0 or 1 double-buffered weight slot
    int  b_slot             = 0;      // 0 or 1 double-buffered B register slot
    int  prefetch_b_stage   = -1;     // -1 when no prefetch should be issued
    int  prefetch_k_begin   = -1;
    int  prefetch_k_len     = 0;
    bool prefetch_in_bounds = true;
};

struct KStepPlan {
    int                     K                      = 0;
    int                     BK                     = 0;
    int                     num_stages             = 0;
    bool                    has_tail               = false;
    bool                    all_prefetch_in_bounds = true;
    std::vector<KStepStage> stages;
};

inline KStepPlan h11p_boverlap_kstep_plan(int K, int BK) {
    KStepPlan plan{};
    plan.K  = K;
    plan.BK = BK;
    if (K <= 0 || BK <= 0) {
        return plan;
    }
    const int ns = ((K - 1) / BK) + 1;
    plan.num_stages = ns;
    plan.has_tail   = (K % BK) != 0;
    plan.stages.reserve(static_cast<size_t>(ns));

    for (int s = 0; s < ns; ++s) {
        KStepStage st{};
        st.stage   = s;
        const int64_t kb64 = static_cast<int64_t>(s) * static_cast<int64_t>(BK);
        st.k_begin = static_cast<int>(kb64);
        st.k_len   = static_cast<int>(std::min<int64_t>(BK, static_cast<int64_t>(K) - kb64));
        st.is_tail = (st.k_len < BK);
        st.w_slot  = s & 1;
        st.b_slot  = s & 1;

        if (s + 1 < ns) {
            st.prefetch_b_stage   = s + 1;
            const int64_t pkb64   = static_cast<int64_t>(s + 1) * static_cast<int64_t>(BK);
            st.prefetch_k_begin   = static_cast<int>(pkb64);
            st.prefetch_k_len     = static_cast<int>(std::min<int64_t>(BK, static_cast<int64_t>(K) - pkb64));
            st.prefetch_in_bounds = (pkb64 >= 0 &&
                                     st.prefetch_k_len > 0 &&
                                     static_cast<int64_t>(st.prefetch_k_len) <= static_cast<int64_t>(K) - pkb64);
        } else {
            st.prefetch_b_stage   = -1;
            st.prefetch_k_begin   = -1;
            st.prefetch_k_len     = 0;
            st.prefetch_in_bounds = true;
        }
        plan.all_prefetch_in_bounds = plan.all_prefetch_in_bounds && st.prefetch_in_bounds;
        plan.stages.push_back(st);
    }
    return plan;
}

// ============================================================================
// 3. QsaPageScanPrefetchW3 — 2-stage lookahead block-prefix page scanner
// ============================================================================
struct QsaPageScanPrefetchW3 {
    static constexpr int    kLookaheadStages = 2;
    static constexpr size_t kExtraVramBytes  = 0;

    static constexpr bool is_supported_page_size(int page_size) noexcept {
        return page_size == 16 || page_size == 32 || page_size == 64;
    }

    static constexpr size_t extra_vram_bytes() noexcept {
        return kExtraVramBytes;
    }

    struct NeedleSpan {
        int64_t first_page = -1;
        int64_t last_page  = -1;
        bool    valid      = false;
    };

    static constexpr NeedleSpan find_needle_pages(int64_t token_pos, int64_t needle_len,
                                                  int page_size, int64_t num_tokens) noexcept {
        NeedleSpan out{};
        if (!is_supported_page_size(page_size) || num_tokens <= 0 || needle_len <= 0 ||
            token_pos < 0 || token_pos >= num_tokens) {
            return out;
        }
        const int64_t end_tok = ((needle_len >= num_tokens - token_pos) ? num_tokens : (token_pos + needle_len)) - 1;
        out.first_page = token_pos / page_size;
        out.last_page  = end_tok / page_size;
        out.valid      = true;
        return out;
    }

    struct ScanResult {
        bool                  ok               = false;
        int                   page_size        = 0;
        int64_t               num_tokens       = 0;
        int64_t               num_pages        = 0;
        int64_t               active_pages     = 0;
        int64_t               prefetch_issued  = 0;
        int64_t               prefetch_oob     = 0;
        size_t                extra_vram_bytes = kExtraVramBytes;
        std::vector<int32_t>  page_prefix;      // exclusive prefix sum, size = num_pages + 1
        std::vector<int32_t>  selected_pages;   // active page indices in ascending order
    };

    // Simple 1-stage reference block-prefix scanner for exact parity verification.
    static ScanResult reference_scan(const uint8_t* page_active, int64_t num_tokens, int page_size) {
        ScanResult res{};
        if (!is_supported_page_size(page_size) || num_tokens < 0) return res;
        const int64_t num_pages = (num_tokens == 0) ? 0 : (((num_tokens - 1) / page_size) + 1);
        res.ok         = (num_pages <= static_cast<int64_t>(INT32_MAX)) && (num_pages == 0 || page_active != nullptr);
        res.page_size  = page_size;
        res.num_tokens = num_tokens;
        res.num_pages  = num_pages;
        if (!res.ok) return res;

        res.page_prefix.assign(static_cast<size_t>(num_pages) + 1u, 0);
        int32_t running = 0;
        for (int64_t p = 0; p < num_pages; ++p) {
            res.page_prefix[static_cast<size_t>(p)] = running;
            if (page_active[p] != 0) {
                res.selected_pages.push_back(static_cast<int32_t>(p));
                ++running;
            }
        }
        res.page_prefix[static_cast<size_t>(num_pages)] = running;
        res.active_pages = running;
        return res;
    }

    // 2-stage lookahead block-prefix scanner:
    // Stage 0 prefetches page_active[p + 2] (when in bounds) into a 2-slot ring.
    // Stage 1 consumes page_active[p], updates exclusive block-prefix, and emits selected page ID.
    // Guarantees zero OOB reads and exact parity with reference_scan().
    static ScanResult scan_lookahead(const uint8_t* page_active, int64_t num_tokens,
                                     int page_size, int64_t block_pages = 64) {
        ScanResult res{};
        if (!is_supported_page_size(page_size) || num_tokens < 0 || block_pages <= 0) return res;
        const int64_t num_pages = (num_tokens == 0) ? 0 : (((num_tokens - 1) / page_size) + 1);
        res.ok         = (num_pages <= static_cast<int64_t>(INT32_MAX)) && (num_pages == 0 || page_active != nullptr);
        res.page_size  = page_size;
        res.num_tokens = num_tokens;
        res.num_pages  = num_pages;
        if (!res.ok) return res;

        res.page_prefix.assign(static_cast<size_t>(num_pages) + 1u, 0);
        int32_t running = 0;

        for (int64_t blk = 0; blk < num_pages; ) {
            const int64_t blk_end = (block_pages >= num_pages - blk) ? num_pages : (blk + block_pages);
            // Prologue: prime 2-stage lookahead ring within [blk, blk_end).
            uint8_t ring[kLookaheadStages] = {0, 0};
            for (int s = 0; s < kLookaheadStages; ++s) {
                const int64_t pf = blk + s;
                if (pf < blk_end) {
                    ring[s] = page_active[pf];
                    ++res.prefetch_issued;
                }
            }

            // Steady-state consume + lookahead prefetch p + kLookaheadStages.
            for (int64_t p = blk; p < blk_end; ++p) {
                const int slot = static_cast<int>((p - blk) % kLookaheadStages);
                const uint8_t active = ring[slot];

                const int64_t pf = p + kLookaheadStages;
                if (pf < blk_end) {
                    if (pf < 0 || pf >= num_pages) {
                        ++res.prefetch_oob;
                    } else {
                        ring[slot] = page_active[pf];
                        ++res.prefetch_issued;
                    }
                }

                res.page_prefix[static_cast<size_t>(p)] = running;
                if (active != 0) {
                    res.selected_pages.push_back(static_cast<int32_t>(p));
                    ++running;
                }
            }
            if (blk_end >= num_pages) break;
            blk = blk_end;
        }
        res.page_prefix[static_cast<size_t>(num_pages)] = running;
        res.active_pages = running;
        return res;
    }
};

}  // namespace strata::prefill::h11p_w3
