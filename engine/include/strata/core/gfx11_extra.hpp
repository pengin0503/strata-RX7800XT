// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// include/strata/core/gfx11_extra.hpp - defaults for discrete RDNA3 (gfx1100 RX 7900 XTX / XT / GRE / W7900 / W7800,
// gfx1101 RX 7800 XT / 7700 XT / W7700, gfx1102 RX 7600 / XT) kept apart from arch_defaults.cpp's main table, following
// gfx12_extra.hpp's structure so every switch and family can be turned off independently.
//
// Off switches:
//   - STRATA_GFX11_DEFAULTS=0       turns off all discrete RDNA3 defaults (exact, WMMA prompt, Q8 HC, CPU share, chunk ceiling, PcieAuto)
//   - STRATA_GFX11_WMMA_DEFAULTS=0  turns off only the rounding-changing matrix-core / Q8 switches while keeping the bitwise-exact switches
//   - STRATA_DEFAULTS=026           restores v0.2.6 behaviour everywhere
//   - Any explicit NAME=0 / NAME=val set by the user always wins and is never overridden.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/defaults_026.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

inline bool gfx11_defaults_disabled(bool defaults026) noexcept {
    if (defaults026) return true;
    const char* off = std::getenv("STRATA_GFX11_DEFAULTS");
    return off != nullptr && off[0] == '0';
}

inline bool gfx11_wmma_defaults_disabled(bool defaults026) noexcept {
    if (gfx11_defaults_disabled(defaults026)) return true;
    const char* woff = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return woff != nullptr && woff[0] == '0';
}

/// Bitwise-exact prompt and decode switches for discrete RDNA3 (gfx1100 / gfx1101 / gfx1102).
/// Note: STRATA_SH_STREAM is intentionally omitted on discrete RDNA3 (avoiding WDDM multi-stream submission overhead on Windows).
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_exact_env(
    const char* gcn_arch, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_defaults_disabled(defaults026)) return t;
    t = {
        // Prompt (bitwise-exact)
        {"STRATA_GDN_HEAD", "1"},
        {"STRATA_GDN_PP", "2"},
        {"STRATA_GDN_CONVL2", "1"},
        {"STRATA_GDN_NOY", "1"},
        {"STRATA_CVEC_FUSE", "1"},
        {"STRATA_PF_PAD", "1"},
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},
        // Decode (bitwise-exact)
        {"STRATA_Q8_PACKED", "1"},
        {"STRATA_Q6_PACKED", "1"},
        {"STRATA_MMVF_ROWS", "1"},
        {"STRATA_ATTN_LANECELL", "1"},
        {"STRATA_ATTN_MERGE_V2", "1"},
        {"STRATA_EXPERT_V2", "1"},
        {"STRATA_EXPERT_V2K", "1"},
        {"STRATA_EXPDEC", "1"},
        {"STRATA_TSUM", "1"},
        {"STRATA_LFUSE", "1"},
        {"STRATA_GDN_SPLIT", "1"},
        {"STRATA_QFUSE", "1"},
        {"STRATA_PLE_BATCH", "1"},
        {"STRATA_HEAD_MIX_MULTI", "1"},
        {"STRATA_SMALL_UNR", "3"},
        {"STRATA_GR_Q32_G", "2"},
        {"STRATA_GR_Q8_PFS", "1"},
    };
    if (windows) {
        // Helper thread launches the verify window while the main thread serves CPU doorbells (prevents WDDM first-window launch stalls),
        // and PAL SDMA enables async DMA copy engines on Windows WDDM so H2D expert transfers overlap compute waves.
        t.push_back({"STRATA_VERIFY_ASYNC_LAUNCH", "1"});
        t.push_back({"GPU_ENABLE_PAL_SDMA", "1"});
        // STRATA_GFX1101_V7=1 (opt-in, default OFF): RX 7800 XT Windows 11 v7.0 low-latency & zero-SSD-I/O bundle.
        // Uses safe GPU_MAX_HW_QUEUES=1 (never 6 per TheRock #9306); user overrides always take precedence.
        const char* v7 = std::getenv("STRATA_GFX1101_V7");
        if (v7 != nullptr && v7[0] == '1') {
            t.push_back({"STRATA_PLE_RAM_NOPIN", "1"});
            t.push_back({"STRATA_PCIE_MIN1", "1"});
            t.push_back({"GPU_MAX_HW_QUEUES", "1"});
            t.push_back({"GPU_STREAMOPS_CP_WAIT", "1"});
            t.push_back({"HSA_ENABLE_SDMA_GPU_POLL", "1"});
            t.push_back({"PAL_ALWAYS_RESIDENT", "1"});
            t.push_back({"HIP_FORCE_DEV_KERNARG", "1"});
            t.push_back({"HSA_ENABLE_MWAITX", "0"});
        }
    } else {
        // Wave 17 Linux ROCm 10.2 parity: STRATA_GFX1101_V7=1 (opt-in, default OFF) applies the Linux-valid
        // low-latency & zero-SSD-I/O subset while omitting Windows-only PAL flags and harmful GPU_MAX_HW_QUEUES=1.
        const char* v7 = std::getenv("STRATA_GFX1101_V7");
        if (v7 != nullptr && v7[0] == '1') {
            t.push_back({"STRATA_PLE_RAM_NOPIN", "1"});
            t.push_back({"STRATA_PCIE_MIN1", "1"});
            t.push_back({"GPU_STREAMOPS_CP_WAIT", "1"});
            t.push_back({"HSA_ENABLE_SDMA_GPU_POLL", "1"});
            t.push_back({"HIP_FORCE_DEV_KERNARG", "1"});
            t.push_back({"HSA_ENABLE_MWAITX", "0"});
        }
    }
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_exact_env(const char* gcn_arch, bool windows) {
    return gfx11_discrete_exact_env(gcn_arch, strata::qwen_defaults_026(), windows);
}

/// KL-validated matrix-core prompt & MoE switches for discrete RDNA3 (gfx1100 / gfx1101 / gfx1102), matching the Windows
/// gfx1151 (Strix Halo) matrix-core set plus PF_P1A_L2 (covering all 48/48 layers of UD-Q4_K_XL / UD-Q5_K_XL),
/// DFLASH_WMMA, and HIP_FAST_DEC (GDN_CHUNKED remains opt-in on gfx11 to keep 4K+ prefill KL <= 0.016).
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_wmma_env(
    const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_wmma_defaults_disabled(defaults026)) return t;
    t = {
        {"STRATA_HIP_WMMA", "1"},
        {"STRATA_PA_FAST", "1"},
        {"STRATA_SELECT_WMMA", "1"},
        {"STRATA_PF_GEMM", "1"},
        {"STRATA_HC_UPMIX", "1"},
        {"STRATA_PF_FUSED", "1"},
        {"STRATA_PF_F16", "2"},
        {"STRATA_PF_DM16", "1"},
        {"STRATA_PF_P1A", "1"},
        {"STRATA_PF_P1A_L2", "1"},
        {"STRATA_DFLASH_WMMA", "1"},
        {"STRATA_HIP_FAST_DEC", "1"},
    };
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_wmma_env(const char* gcn_arch) {
    return gfx11_discrete_wmma_env(gcn_arch, strata::qwen_defaults_026());
}

/// Additional fast paths for the Swift/Qwen4 q4_lite geometry on gfx1101. These are the measured prompt/decode
/// switches from the RX 7800 XT campaign that are not part of the generic discrete-RDNA3 table: fused HC prefill,
/// fused same-input dense projections, RDNA3 K/Q6/Q8 decode GEMVs, and the G=8 QSA prefill attention butterfly.
/// Wave 1 + Wave 2 consolidation adds bit-exact/KLD-safe H01/H02 HC prep+Q32, H08 GDN alpha/beta fusion, 3-K01/3-K02
/// QSA streaming/bound-prune, Shelf QSA dense/radix11/hier/two-stage, CellLoom v2, Q01/R01 slab+pipeline, lossless Shelf
/// n-gram/periodic drafters, MoE/GDN/KV/PLE/Norm/Sampler RDNA3 ports, and Linux-only multi-shape HIP Graph caching.
/// `STRATA_GFX1101_SWIFT_DEFAULTS=0`, STRATA_GFX11_WMMA_DEFAULTS=0, or STRATA_GFX11_DEFAULTS=0 turns the whole set off;
/// NAME=0 turns one off.
inline bool gfx11_swift_defaults_disabled(bool defaults026) noexcept {
    if (gfx11_wmma_defaults_disabled(defaults026)) return true;
    const char* off = std::getenv("STRATA_GFX1101_SWIFT_DEFAULTS");
    return off != nullptr && off[0] == '0';
}

inline std::vector<std::pair<std::string, std::string>> gfx11_swift_env(
    const char* gcn_arch, bool q4_lite_geometry, bool defaults026, bool windows) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!q4_lite_geometry || !strata::kernels::gfx_arch_is(gcn_arch, "gfx1101") ||
        gfx11_swift_defaults_disabled(defaults026))
        return t;
    t = {
        {"STRATA_FUSE_DENSE_PROJ", "1"},
        {"STRATA_Q8_WAVE", "1"},
        {"STRATA_RDNA_Q6K_V2", "1"},
        {"STRATA_RDNA_KQ_ALL", "1"},
        {"STRATA_QSA_PATTN_W32", "1"},
        {"STRATA_PF_HC_FUSE", "1"},
        {"STRATA_RX7800XT_WASTE_CUT", "1"},
        {"STRATA_SHELF_MOE_OPT", "1"},
        // Wave 1 + Wave 2 consolidated safe & high-impact gfx1101 Swift switches (all overridable via NAME=0)
        {"STRATA_RDNA_GR_PREP", "1"},
        {"STRATA_RDNA_GR_Q32", "1"},
        {"STRATA_GDN_AB_FUSE", "1"},
        {"STRATA_QSA_STREAM_SELECT", "1"},
        {"STRATA_QSA_BOUND_PRUNE", "1"},
        {"STRATA_SHELF_QSA_DENSE", "1"},
        {"STRATA_SHELF_QSA_RADIX11", "1"},
        {"STRATA_SHELF_QSA_HIER", "1"},
        {"STRATA_SHELF_QSA_TWO_STAGE", "1"},
        {"STRATA_QSA_CELL_LOOM", "2"},
        {"STRATA_NATIVE_DENSE_SLAB", "1"},
        {"STRATA_PROFILE_FILL_PIPELINE", "1"},
        {"STRATA_SHELF_NGRAM", "1"},
        {"STRATA_SHELF_PERIODIC", "1"},
    };
    if (!windows) {
        t.emplace_back("STRATA_SH_STREAM", "1");
        t.emplace_back("STRATA_HIP_GRAPH_SHAPE_CACHE", "1");
    }
    return t;
}

/// Bit-exact parallel batch-slot stack (--batch / --slots >= 2) on discrete RDNA3 (Linux and Windows).
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_parallel_env(
    const char* gcn_arch, int batch_slots, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (batch_slots < 2 || !strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_defaults_disabled(defaults026)) return t;
    return {
        {"STRATA_CKPT_POOL", "1"},
        {"STRATA_CKPT_POOL_READY", "4"},
        {"STRATA_SLOT_CKPT_MOVE", "1"},
        {"STRATA_SLOT_COPY_DIRECT", "1"},
        {"STRATA_SLOT_COPY_BATCHSYNC", "1"},
        {"STRATA_BATCH_GDN_GROUPS", "1"},
        {"STRATA_BATCH_ATTN_ROWS", "1"},
        {"STRATA_BATCH_SELF_COMMIT", "1"},
        {"STRATA_QSA_SLOTS", "1"},
    };
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_parallel_env(const char* gcn_arch, int batch_slots) {
    return gfx11_discrete_parallel_env(gcn_arch, batch_slots, strata::qwen_defaults_026());
}

/// Single-GPU CPU prefill share default on discrete RDNA3 (up to share_rules::default_share_limit = 3,072 tokens).
inline bool gfx11_prefill_share_default(const char* gcn_arch, bool defaults026) noexcept {
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return false;
    return !gfx11_wmma_defaults_disabled(defaults026);
}

inline bool gfx11_prefill_share_default(const char* gcn_arch) noexcept {
    return gfx11_prefill_share_default(gcn_arch, strata::qwen_defaults_026());
}

/// Bare `--prefill auto` prompt-chunk ceiling for discrete RDNA3 on Linux (and explicit opt-in on Windows via STRATA_GFX11_CHUNK):
/// unset -> 32768 (unless defaults026 -> 0); "16" -> 16384; "0" -> 0 (engine's 8192 / Windows 6144); "1" / "32" / other -> 32768.
inline int64_t gfx11_chunk_ceiling(const char* env, bool defaults026 = false) noexcept {
    if (env == nullptr || env[0] == '\0') return defaults026 ? 0 : 32768;
    if (std::strcmp(env, "16") == 0) return 16384;
    if (env[0] == '0') return 0;
    return 32768;
}

}  // namespace strata::core
