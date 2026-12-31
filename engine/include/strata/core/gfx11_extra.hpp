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
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

namespace strata::core {

inline bool gfx11_defaults_disabled(bool defaults026) noexcept {
    if (defaults026) return true;
    const char* off = std::getenv("STRATA_GFX11_DEFAULTS");
    return off != nullptr && off[0] == '0' && off[1] == '\0';
}

inline bool gfx11_wmma_defaults_disabled(bool defaults026) noexcept {
    if (gfx11_defaults_disabled(defaults026)) return true;
    const char* woff = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
    return woff != nullptr && woff[0] == '0' && woff[1] == '\0';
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
        {"STRATA_PF_GDN_FP32_BUNDLE", "1"},
        {"STRATA_PF_MOE_COMBINE_REUSE", "1"},
        {"STRATA_TOPK_REG_MIN_BLOCKS", "4096"},
        // Decode (bitwise-exact)
        {"STRATA_Q8_PACKED", "1"},
        {"STRATA_Q6_PACKED", "1"},
        {"STRATA_Q6_PACKED_INPLACE", "1"},
        // STRATA_MMVF_ROWS omitted on discrete RDNA3 (64 MiB MALL + 60 CUs): bf16_f32_mmvf_multi_kernel
        // beats bf16_f32_mmvf_rows_kernel by -21% to -50% across n_in={2048,2560,4096}, n_out=128..8192, T=2..6 (0 ULP exact).
#if !(defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP))
        // Disabled in HIP Qwen4 (q4_lite) build (ported from upstream v0.2.38 642d27b6): +17-29% decode without it.
        {"STRATA_ATTN_LANECELL", "1"},
#endif
        {"STRATA_ATTN_MERGE_V2", "1"},
        {"STRATA_ATTN_V3", "1"},
        {"STRATA_SELECT_LONG", "1"},
        {"STRATA_EXPERT_V2", "1"},
        {"STRATA_EXPERT_V2K", "1"},
        {"STRATA_GU_FUSED_N64", "1"},
        {"STRATA_GU_FUSED_OCC", "4"},
        {"STRATA_SIDE_MIXER", "2"},
        {"STRATA_DF_BRANCH", "1"},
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
        // STRATA_GFX1101_V7=1 (opt-in, default OFF): RX 7800 XT (gfx1101) Windows 11 v7.0 low-latency & zero-SSD-I/O bundle.
        // Hard RDNA3 rule: never auto-set GPU_MAX_HW_QUEUES (1 serializes async SDMA/streams; 6 risks contention).
        const char* v7 = std::getenv("STRATA_GFX1101_V7");
        if (v7 != nullptr && v7[0] == '1' && v7[1] == '\0' && gcn_arch != nullptr && std::strstr(gcn_arch, "gfx1101") != nullptr) {
            t.push_back({"STRATA_PLE_RAM_NOPIN", "1"});
            t.push_back({"STRATA_PCIE_MIN1", "1"});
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
        if (v7 != nullptr && v7[0] == '1' && v7[1] == '\0' && gcn_arch != nullptr && std::strstr(gcn_arch, "gfx1101") != nullptr) {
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
        {"STRATA_PF_HCDOWN", "1"},
        {"STRATA_PF_HC_FUSE", "1"},
        {"STRATA_PF_GDN_AB", "1"},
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

/// Cost-aware MTP window (STRATA_SPEC_COST) for discrete RDNA3 in HIP Qwen4 (q4_lite) builds (ported from upstream v0.2.38 642d27b6).
inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_spec_env(const char* gcn_arch, bool defaults026) {
    std::vector<std::pair<std::string, std::string>> t;
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch)) return t;
    if (gfx11_defaults_disabled(defaults026)) return t;
#if defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP)
    t.push_back({"STRATA_SPEC_COST", "1"});
#endif
    return t;
}

inline std::vector<std::pair<std::string, std::string>> gfx11_discrete_spec_env(const char* gcn_arch) {
    return gfx11_discrete_spec_env(gcn_arch, strata::qwen_defaults_026());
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
    if (env[0] == '0' && env[1] == '\0') return 0;
    return 32768;
}

static_assert(::strata::gfx1101::ext_wave4::kWaveSize == 32u, "gfx1101 must be Wave32");
static_assert(::strata::gfx1101::ext_wave4::kNumCUs == 60u, "RX 7800 XT must be 60 CUs");
static_assert(::strata::gfx1101::ext_wave4::kLdsBytesPerCU == 64u * 1024u, "gfx1101 LDS must be 64 KiB/CU");
static_assert(::strata::gfx1101::ext_wave4::kMallBytes == 64ull * 1024ull * 1024ull, "RX 7800 XT MALL must be 64 MiB");

/// Wave s11p75 (Wave 4 Track 7): default-ON discrete RDNA3 MM policy & split-K query.
[[nodiscard]] inline ::strata::gfx1101::ext_wave4::Rdna3MmPolicy gfx11_mm_policy_default(
    const char* gcn_arch, uint32_t batch_n, uint32_t n_interleaved = 1u,
    bool defaults026 = false) noexcept {
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch) || gfx11_defaults_disabled(defaults026)) {
        return ::strata::gfx1101::ext_wave4::Rdna3MmPolicy{1u, n_interleaved, false, false};
    }
    return ::strata::gfx1101::ext_wave4::select_rdna3_mm_policy(batch_n, n_interleaved);
}

[[nodiscard]] inline uint32_t gfx11_split_k_default(
    const char* gcn_arch, uint32_t out_tiles_mn, uint32_t k_blocks,
    uint32_t target_waves_per_cu = 2u, uint32_t max_split_k = 8u,
    bool defaults026 = false) noexcept {
    if (!strata::kernels::gfx_arch_is_discrete_rdna3(gcn_arch) || gfx11_defaults_disabled(defaults026)) {
        return 1u;
    }
    return ::strata::gfx1101::ext_wave4::compute_rdna3_split_k(
        out_tiles_mn, k_blocks, target_waves_per_cu, max_split_k);
}

}  // namespace strata::core
