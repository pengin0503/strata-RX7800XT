#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Heterogeneous 2-GPU Coordinator:
//   Primary dGPU   : AMD Radeon RX 7800 XT (gfx1101, 16 GB, direct /dev/kfd + PM4 + SDMA v6)
//   Secondary dGPU : NVIDIA GeForce RTX 3060 LHR (sm_86, 12 GB, CUDA 13.2)
//
// Formal guarantees (proofs/lean/StrataHetero2GpuProofs.lean, LEAN4_PASS, 0 sorry):
//   - Exact algebraic FFN intermediate split: I = I_amd + I_nv, both multiples of 256.
//   - Zero-extra-VRAM super-block slicing across IQ3_XXS, IQ3_S, Q4_K, Q5_K, Q6_K.
//   - Lock-free double-buffered (slot = l & 1) KFD RELEASE_MEM <-> Host Pinned Relay
//     <-> CUDA cudaMemcpyAsync <-> KFD WAIT_REG_MEM per-layer barrier protocol.
//   - Unlocks 256K UNCOMPRESSED FP16 Global KV (3,328 MiB, KL=0, 0-SSD) inside 15,872 MiB
//     RX 7800 XT VRAM while accelerating M=1 AR decode and M=16/M=32 speculative verify.

#include "ffn_quant_contract.hpp"
#include "hetero_execution_cost.hpp"
#include "kfd_driver.hpp"
#include "pm4_ib_engine.hpp"

#ifdef STRATA_KFD_HAS_CUDA_SM86
#include "cuda_ffn_sm86.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::kfd::hetero {

inline constexpr uint32_t kMaxHeteroLayers = 64u;
inline constexpr uint32_t kQkBlockSize     = ffn_quant::kBlockElements;

inline constexpr uint64_t ggml_raw_block_bytes(uint32_t qt) noexcept {
    return ffn_quant::format(qt).bytes;
}

// Exact COv5 kernarg structs for the 4 hetero post-norm kernels in glimmer_dflash2_gfx1101.hsaco
struct alignas(8) PostNormResNextNormF16I8HeteroArgs {
    uint64_t d_res;
    uint64_t d_sub;
    uint64_t d_ext_sub_f32;
    uint64_t d_ext_sub_f16;
    uint64_t d_w_post;
    uint64_t d_w_next;
    uint64_t d_norm_f32;
    uint64_t d_norm_f16;
    uint64_t d_norm_q8;
    uint64_t d_norm_scale;
    uint64_t d_mirror_q8;
    uint64_t d_mirror_scale;
    int32_t  M;
    int32_t  H;
    float    eps_post;
    float    eps_next;
};

struct alignas(8) PostNormResNextNormBatchedF16HeteroArgs {
    uint64_t d_res;
    uint64_t d_sub;
    uint64_t d_ext_sub_f32;
    uint64_t d_ext_sub_f16;
    uint64_t d_w_post;
    uint64_t d_w_next;
    uint64_t d_norm_f32;
    uint64_t d_norm_f16;
    uint64_t d_mirror_f16;
    uint64_t d_mirror_q8;
    uint64_t d_mirror_scale;
    int32_t  H;
    float    eps_post;
    float    eps_next;
};

struct HeteroSplitPlan {
    bool     enabled{false};
    uint32_t split_blocks{0}; // number of 256-elem intermediate super-blocks on RTX 3060
    int32_t  I_total{0};
    int32_t  I_amd{0};
    int32_t  I_nv{0};
    bool     verify_fp16_d2h{true}; // FP16 D2H for M>=16 verify (half PCIe traffic); M=1 always FP32

    // Auto-select optimal split blocks given workload & 256K FP16 Global KV VRAM budget.
    // Guarantees I_amd % 256 == 0, I_nv % 256 == 0, and both GPUs fit without swap.
    [[nodiscard]] static constexpr HeteroSplitPlan compute(
        int32_t I_total,
        uint32_t requested_blocks,
        bool dflash2_on,
        uint64_t total_ffn_bytes,
        uint64_t amd_non_ffn_plus_kv_plus_overhead_bytes,
        uint64_t amd_vram_cap_bytes,
        uint64_t nv_free_vram_bytes,
        bool verify_fp16_d2h = true,
        HeteroExecutionShape execution = {}) noexcept {
        HeteroSplitPlan plan{};
        if (I_total <= 0 || (I_total % 256) != 0) return plan;
        const uint32_t total_blocks = static_cast<uint32_t>(I_total / 256);
        if (total_blocks < 8u) return plan;

        // Ceil each side independently; actual well-formed FFN tensors divide
        // exactly. Subtract reserves before arithmetic and intersect with the
        // shape before narrowing. Untrusted sizes must never wrap into a fit.
        constexpr uint64_t safety = 192ull << 20, nv_reserve = 384ull << 20;
        if (!total_ffn_bytes || amd_vram_cap_bytes < safety ||
            amd_non_ffn_plus_kv_plus_overhead_bytes > amd_vram_cap_bytes - safety ||
            nv_free_vram_bytes <= nv_reserve) return plan;
        const auto bytes_per_blk_floor = total_ffn_bytes / total_blocks;
        const auto bytes_per_blk = bytes_per_blk_floor + (total_ffn_bytes % total_blocks != 0u);
        const uint64_t amd_budget = amd_vram_cap_bytes - safety - amd_non_ffn_plus_kv_plus_overhead_bytes;
        const auto amd_fit = static_cast<uint32_t>(std::min<uint64_t>(total_blocks, amd_budget / bytes_per_blk));
        const auto min_blocks_for_vram = std::max(1u, total_blocks - amd_fit);
        auto max_blocks_for_nv = static_cast<uint32_t>(std::min<uint64_t>(
            total_blocks - 4u, (nv_free_vram_bytes - nv_reserve) / bytes_per_blk));

        if ((execution.hidden || execution.layers || execution.cuda_batch) && !execution.valid())
            return plan;
        if (execution.valid()) {
            // Monotone in k: each extra block adds resident weights and
            // intermediates. Find the true contiguous feasible range in O(log I).
            uint32_t low = 0, high = max_blocks_for_nv;
            while (low < high) {
                const uint32_t mid = low + (high - low + 1u)/2u;
                const uint64_t reserve = execution.cuda_reserve(mid * kQkBlockSize);
                if (reserve <= nv_free_vram_bytes &&
                    mid <= (nv_free_vram_bytes - reserve)/bytes_per_blk) low = mid;
                else high = mid - 1u;
            }
            max_blocks_for_nv = low;
        }

        uint32_t chosen = requested_blocks;
        if (chosen == 0u) {
            if (min_blocks_for_vram > max_blocks_for_nv) return plan;
            // Quant-aware hardware balance points on RX 7800 XT (624 GB/s) + RTX 3060 (360 GB/s, PCIe Gen3 x4):
            //   Compact FFN (IQ3_XXS/IQ3_S, ~108 MiB/blk):
            //     M=16 Verify: 17 blocks (FP16 D2H, 0.05 ms wait, 35.69 ms/r median, 34.00 ms min)
            //                  or 16 blocks (FP32 D2H)
            //     M=1  AR    : 26 blocks (33.3%, 39.77-40.62 tok/s)
            //   Heavy FFN (Q4_K_M/Q5_K, >= 132 MiB/blk, ~151.6 MiB/blk):
            //     After Q6_K PF128 + Q6_K Verify16 Split-K + Q4/Q5/Q6 NT_STAGGER, k=20 is the
            //     simultaneous sweet spot across PF512 (1,135 tok/s, 1.05% wait), Verify16 (0.11 ms wait),
            //     and M=1 AR (28.44 tok/s); clamped naturally by min_blocks_for_vram (k=22 at 4K+DF2, k=44 at 256K).
            const bool heavy_ffn = (bytes_per_blk_floor >= (132ull << 20));
            const uint32_t reference_blocks = heavy_ffn
                ? 20u
                : (dflash2_on ? (verify_fp16_d2h ? 17u : 16u) : 26u);
            // k was measured at 78 blocks. Other widths inherit a starting
            // fraction, not a measured optimum or an absolute block count.
            const auto k_speed = (total_blocks != 78u && !dflash2_on && execution.valid())
                ? execution.decode_seed(total_blocks, total_ffn_bytes)
                : static_cast<uint32_t>((uint64_t{total_blocks} * reference_blocks + 39u) / 78u);
            chosen = std::min(std::max(k_speed, min_blocks_for_vram), max_blocks_for_nv);
        }
        if (chosen < min_blocks_for_vram || chosen > max_blocks_for_nv || chosen >= total_blocks) {
            return plan;
        }

        plan.enabled         = true;
        plan.split_blocks    = chosen;
        plan.I_total         = I_total;
        plan.I_nv            = static_cast<int32_t>(chosen * kQkBlockSize);
        plan.I_amd           = I_total - plan.I_nv;
        plan.verify_fp16_d2h = verify_fp16_d2h;
        return plan;
    }
};

struct HeteroHeadScreenPlan {
    HeteroSplitPlan plan{};
    bool            use_head_screen{false};
};

// Admit the optional 502 MiB 3-bit LM-Head screen only when reserving it does NOT
// force extra FFN blocks onto RTX 3060 (each extra NV FFN block costs more in
// hetero_wait_nv across Verify16 and PF512 than the ~0.7 ms LM-Head screen saves).
[[nodiscard]] inline constexpr HeteroHeadScreenPlan compute_hetero_split_with_optional_head_screen(
    int32_t I_total,
    uint32_t requested_blocks,
    bool dflash2_on,
    uint64_t total_ffn_bytes,
    uint64_t amd_base_overhead_bytes,
    uint64_t head_screen_reserve_bytes,
    bool allow_head_screen,
    uint64_t amd_vram_cap_bytes,
    uint64_t nv_free_vram_bytes,
    bool verify_fp16_d2h = true,
    HeteroExecutionShape execution = {}) noexcept {
    const auto plan_no_hs = HeteroSplitPlan::compute(
        I_total, requested_blocks, dflash2_on, total_ffn_bytes,
        amd_base_overhead_bytes, amd_vram_cap_bytes, nv_free_vram_bytes, verify_fp16_d2h, execution);
    if (!allow_head_screen || head_screen_reserve_bytes == 0ull) {
        return {plan_no_hs, allow_head_screen && plan_no_hs.enabled};
    }
    if (head_screen_reserve_bytes > amd_vram_cap_bytes ||
        amd_base_overhead_bytes > amd_vram_cap_bytes - head_screen_reserve_bytes) return {plan_no_hs, false};
    const auto plan_with_hs = HeteroSplitPlan::compute(
        I_total, requested_blocks, dflash2_on, total_ffn_bytes,
        amd_base_overhead_bytes + head_screen_reserve_bytes,
        amd_vram_cap_bytes, nv_free_vram_bytes, verify_fp16_d2h, execution);
    if (plan_with_hs.enabled && (!plan_no_hs.enabled || plan_with_hs.split_blocks <= plan_no_hs.split_blocks)) {
        return {plan_with_hs, true};
    }
    return {plan_no_hs, false};
}

[[nodiscard]] inline bool valid_split_weight(std::span<const uint64_t> dims, uint64_t bytes,
                                             uint32_t qt, uint64_t rows, uint64_t cols) noexcept {
    return bytes && dims.size() == 2 && dims[0] == cols && dims[1] == rows &&
           ffn_quant::matrix_bytes(qt, rows, cols) == bytes;
}

// Consecutive destination rows coalesce in the SDMA ring. No intermediate
// CPU tensor or per-row SDMA submission is needed.
template<class Upload>
[[nodiscard]] bool upload_weight_rows(Upload&& upload, const uint8_t* src, uint64_t dst,
                                      uint64_t rows, uint64_t row_bytes, uint64_t stride) {
    for (uint64_t r = 0; r < rows; ++r)
        if (!upload(src + r * stride, dst + r * row_bytes, row_bytes)) return false;
    return true;
}

// Slice raw GGML ffn_down [H, I_total] row-by-row into AMD [H, I_amd] and NV [H, I_nv].
inline bool slice_ffn_down_raw(
    const uint8_t* full_raw, uint32_t qt, int32_t H, int32_t I_total, int32_t I_amd,
    std::vector<uint8_t>& out_amd, std::vector<uint8_t>& out_nv) {
    const uint64_t bb = ggml_raw_block_bytes(qt);
    if (!full_raw || bb == 0 || H <= 0 || I_total <= 0 || I_amd <= 0 || I_amd >= I_total ||
        (I_total % 256) != 0 || (I_amd % 256) != 0) {
        return false;
    }
    const uint64_t nb_tot = static_cast<uint64_t>(I_total / 256);
    const uint64_t nb_amd = static_cast<uint64_t>(I_amd / 256);
    const uint64_t nb_nv  = nb_tot - nb_amd;
    const uint64_t row_tot_b = nb_tot * bb;
    const uint64_t row_amd_b = nb_amd * bb;
    const uint64_t row_nv_b  = nb_nv  * bb;

    out_amd.resize(static_cast<size_t>(H) * row_amd_b);
    out_nv.resize(static_cast<size_t>(H) * row_nv_b);

    for (int32_t r = 0; r < H; ++r) {
        const uint8_t* src_row = full_raw + static_cast<size_t>(r) * row_tot_b;
        std::memcpy(out_amd.data() + static_cast<size_t>(r) * row_amd_b, src_row, row_amd_b);
        std::memcpy(out_nv.data()  + static_cast<size_t>(r) * row_nv_b,  src_row + row_amd_b, row_nv_b);
    }
    return true;
}

// 64B cacheline-isolated per-layer sync block in GttCoherent memory.
struct alignas(64) GttHeteroSyncBlock {
    struct alignas(64) Line {
        volatile uint32_t seq;
        uint32_t          pad[15];
    };
    // +1 slot reserved for optional parallel LM-Head handoff at index num_layers_
    Line in_ready[kMaxHeteroLayers + 1];  // RX 7800 XT RELEASE_MEM -> Host Relay
    Line out_ready[kMaxHeteroLayers + 1]; // Host Relay -> RX 7800 XT WAIT_REG_MEM

    [[nodiscard]] static constexpr uint64_t in_va(uint64_t base_va, uint32_t l) noexcept {
        return base_va + offsetof(GttHeteroSyncBlock, in_ready) + static_cast<uint64_t>(l) * sizeof(Line);
    }
    [[nodiscard]] static constexpr uint64_t out_va(uint64_t base_va, uint32_t l) noexcept {
        return base_va + offsetof(GttHeteroSyncBlock, out_ready) + static_cast<uint64_t>(l) * sizeof(Line);
    }
    void reset_round(uint32_t num_layers) noexcept {
        for (uint32_t l = 0; l < num_layers; ++l) {
            __atomic_store_n(&in_ready[l].seq, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&out_ready[l].seq, 0u, __ATOMIC_RELAXED);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    void release_remaining(uint32_t first, uint32_t count) noexcept {
        for (uint32_t l = first; l < count; ++l)
            __atomic_store_n(&out_ready[l].seq, 1u, __ATOMIC_RELEASE);
    }
};
static_assert(sizeof(GttHeteroSyncBlock::Line) == 64);
static_assert(sizeof(GttHeteroSyncBlock) == (kMaxHeteroLayers + 1) * 128);

// All active paths mirror INT8 inputs with row-major scales. The CUDA
// relay selects a single stream or pipelined chunks from the live row count.
enum class HeteroStepMode : uint8_t { I8_F32, I8_F16 };

struct HeteroGttLayout {
    uint64_t total_bytes{0};
    uint64_t off_sync{0};
    uint64_t off_amd_lm_val{0};
    uint64_t off_x_i8[2]{};
    uint64_t off_x_sc[2]{};
    uint64_t off_y_f32[2]{};
    uint64_t off_y_f16[2]{};

    [[nodiscard]] static constexpr HeteroGttLayout compute(int32_t H, int32_t max_i8_m, int32_t max_pf_m) noexcept {
        HeteroGttLayout L{};
        uint64_t off = 0;
        auto alloc = [&](uint64_t bytes) -> uint64_t {
            off = abi::align_up(off, 256ull);
            const uint64_t p = off;
            off += bytes;
            return p;
        };
        L.off_sync = alloc(sizeof(GttHeteroSyncBlock));
        L.off_amd_lm_val = alloc(32ull * sizeof(float));
        const uint64_t max_m  = static_cast<uint64_t>(max_pf_m > max_i8_m ? max_pf_m : max_i8_m);
        const uint64_t xi8_b  = max_m * static_cast<uint64_t>(H) * sizeof(int8_t);
        const uint64_t xsc_b  = max_m * static_cast<uint64_t>(H >> 5) * sizeof(float);
        const uint64_t yf32_b = max_m * static_cast<uint64_t>(H) * sizeof(float);
        for (int s = 0; s < 2; ++s) {
            L.off_x_i8[s]  = alloc(xi8_b);
            L.off_x_sc[s]  = alloc(xsc_b);
            L.off_y_f32[s] = alloc(yf32_b);
            // One return format per step. Adjacent layers retain distinct slots.
            L.off_y_f16[s] = L.off_y_f32[s];
        }
        L.total_bytes = abi::align_up(off, abi::kGpuPageSize);
        return L;
    }
};

// Emit per-layer KFD PM4 RELEASE_MEM(in_ready[l] = 1) right after post_attn_norm mirror.
inline void emit_pm4_signal_ffn_in_ready(pm4::StaticIB& ib, uint64_t gtt_base_va, uint32_t layer_idx) noexcept {
    // GttCoherent is kAllocUncached, so GL2 flush is unnecessary (keeps 64 MiB MALL hot!).
    // EV_BOTTOM_OF_PIPE_TS ensures post_attn_norm's GTT stores have drained before writing seq=1.
    const uint64_t fva = GttHeteroSyncBlock::in_va(gtt_base_va, layer_idx);
    ib.emit(pm4::pkt3(pm4::OP_RELEASE_MEM, 7u, 0x00u));
    ib.emit((pm4::REL_GCR_GLV_INV | pm4::REL_GCR_GL1_INV) | (pm4::EV_IDX_EOP << 8) | pm4::EV_BOTTOM_OF_PIPE_TS);
    ib.emit(pm4::rel_w2(pm4::REL_DATA_32, pm4::REL_INT_WC_NO_IRQ, 1u));
    ib.emit(static_cast<uint32_t>(fva) & ~3u);
    ib.emit(static_cast<uint32_t>(fva >> 32));
    ib.emit(1u);
    ib.emit(0u);
    ib.emit(0u);
}

// Emit per-layer KFD PM4 WAIT_REG_MEM(out_ready[l] >= 1) right before post_ffn_norm reads ext_sub.
inline void emit_pm4_wait_ffn_out_ready(pm4::StaticIB& ib, uint64_t gtt_base_va, uint32_t layer_idx) noexcept {
    const uint64_t fva = GttHeteroSyncBlock::out_va(gtt_base_va, layer_idx);
    ib.emit_wait_mem32_ge(fva, 1u, 0xFFFF'FFFFu, /*poll_interval=*/1u);
    // Invalidate L0V/L1/GLK so post_ffn_norm sees fresh GTT data (0 GL2/MALL flush!).
    ib.emit_intra_chain_barrier();
}

#ifdef STRATA_KFD_HAS_CUDA_SM86

class Hetero2GpuRuntime {
public:
    Hetero2GpuRuntime() = default;
    ~Hetero2GpuRuntime() { destroy(); }

    Hetero2GpuRuntime(const Hetero2GpuRuntime&) = delete;
    Hetero2GpuRuntime& operator=(const Hetero2GpuRuntime&) = delete;

    bool init(KfdDriver& drv, int cuda_dev, uint32_t num_layers, int32_t H, int32_t I_nv,
              int32_t max_i8_m, int32_t max_pf_m, bool verify_fp16_d2h,
              std::string* err = nullptr,bool zero_init=true,int32_t cuda_batch=kCudaFfnBatch) {
        destroy();
        if (!num_layers || num_layers > kMaxHeteroLayers || max_pf_m <= 0 || max_i8_m <= 0 ||
            cuda_batch<=0||effective_cuda_relay_batch(cuda_batch,max_pf_m)!=cuda_batch) {
            if (err) *err = "Invalid relay layer or batch capacity";
            return false;
        }
        max_rows_   = std::max(max_i8_m, max_pf_m);
        drv_        = &drv;
        num_layers_ = num_layers;
        H_          = H;
        I_nv_       = I_nv;
        layout_     = HeteroGttLayout::compute(H, max_i8_m, max_pf_m);

        // Every byte read from this exchange layout is written before use
        // (sync lines by reset_round, slots by the target/NV kernels).
        auto gres = drv.alloc_buffer(MemoryDomain::GttCoherent, layout_.total_bytes,
                                     /*cpu_map=*/true, abi::kGpuPageSize, false,
                                     zero_init);
        if (!gres) {
            if (err) *err = "GttHeteroExchange alloc failed: " + gres.error().message;
            return false;
        }
        gtt_buf_ = *gres;
        sync_    = reinterpret_cast<GttHeteroSyncBlock*>(static_cast<uint8_t*>(gtt_buf_.host_ptr) + layout_.off_sync);
        sync_->reset_round(num_layers);

        if(!cuda_eng_.init(cuda_dev,num_layers,H,I_nv,cuda_batch,verify_fp16_d2h,err,cuda_batch>kCudaFfnBatch)) {
            drv.free_buffer(gtt_buf_);
            gtt_buf_ = {};
            return false;
        }
        active_ = true;
        return true;
    }

    bool upload_layer(const cuda_ffn::LayerUploadDesc& desc, std::string* err = nullptr) {
        return cuda_eng_.upload_layer(desc, err);
    }

    bool upload_lm_head_q6k(const uint8_t* raw_q6k, int32_t V_nv, int32_t V_offset,
                            float out_mult, std::string* err = nullptr) {
        if (!active_) {
            if (err) *err = "Hetero2GpuRuntime not active";
            return false;
        }
        return cuda_eng_.upload_lm_head_q6k(raw_q6k, V_nv, V_offset, out_mult, err);
    }

    [[nodiscard]] bool lm_head_active() const noexcept {
        return active_ && cuda_eng_.lm_head_ready();
    }

    bool start_worker(std::string* err = nullptr, int32_t replay_rows = 0) {
        if (!active_ || worker_.joinable()) return false;
        if (!cuda_eng_.finalize_uploads(err, replay_rows)) return false;
        pending_ok_ = true;
        stop_req_.store(false, std::memory_order_release);
        job_seq_.store(0, std::memory_order_relaxed);
        done_seq_.store(0, std::memory_order_relaxed);
        worker_ = std::thread([this]() { this->worker_loop(); });
        return true;
    }

    // Arm the background RTX 3060 relay thread BEFORE ringing RX 7800 XT's doorbell.
    // When lm_rows > 0 and n_layers == num_layers_ and LM-Head split is active, the worker
    // also waits on in_ready[num_layers_] and computes the 30% NV LM-Head in parallel with RX 7800 XT.
    [[nodiscard]] bool arm_step(HeteroStepMode mode, int32_t M, uint32_t n_layers,
                                int32_t lm_rows = 0, int32_t lm_row_offset = 0) noexcept {
        if (!active_ || !worker_.joinable() || !n_layers || n_layers > num_layers_ ||
            M < 1 || M > max_rows_) return false;
        // A host fence timeout may return before the worker. Never reset
        // live flags, overwrite its job, or reuse a failed CUDA stream.
        const auto previous = job_seq_.load(std::memory_order_relaxed);
        if (done_seq_.load(std::memory_order_acquire) != previous || !pending_ok_) return false;
        const bool run_lm = (lm_rows > 0) && (n_layers == num_layers_) && cuda_eng_.lm_head_ready();
        if (run_lm && (lm_rows > 32 || lm_row_offset < 0 || lm_row_offset + lm_rows > M)) return false;
        sync_->reset_round(n_layers);
        if (run_lm) {
            __atomic_store_n(&sync_->in_ready[num_layers_].seq, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&sync_->out_ready[num_layers_].seq, 0u, __ATOMIC_RELAXED);
        }
        pending_mode_          = mode;
        pending_m_             = M;
        pending_layers_        = n_layers;
        pending_lm_rows_       = run_lm ? lm_rows : 0;
        pending_lm_row_offset_ = run_lm ? lm_row_offset : 0;
        const uint64_t next = previous + 1ull;
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_seq_.store(next, std::memory_order_release);
        }
        cv_.notify_one();
        return true;
    }

    // Exact KL=0 lexicographic merge of AMD [0, V_amd) and NV [V_amd, V) argmax pairs.
    void merge_lm_argmax(int32_t* amd_ids, int32_t lm_rows) const noexcept {
        if (!lm_head_active() || !amd_ids || lm_rows <= 0 || lm_rows > 32) return;
        const auto* amd_vals = amd_lm_val_host();
        for (int32_t m = 0; m < lm_rows; ++m) {
            const auto nv = nv_lm_out_[static_cast<size_t>(m)];
            const float av = amd_vals[m];
            const int32_t ai = amd_ids[m];
            if (nv.val > av || (nv.val == av && nv.idx < ai)) {
                amd_ids[m] = nv.idx;
            }
        }
    }

    // Wait for the armed relay job to finish (usually already done when RX 7800 XT finishes!).
    [[nodiscard]] bool wait_step_done() noexcept {
        if (!active_) return true;
        const uint64_t target = job_seq_.load(std::memory_order_relaxed);
        while (done_seq_.load(std::memory_order_acquire) < target) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        return pending_ok_;
    }

    // Accessors for PM4 IB construction
    [[nodiscard]] uint64_t gtt_base_va() const noexcept { return gtt_buf_.gpu_va; }
    [[nodiscard]] uint64_t x_i8_va(uint32_t l) const noexcept  { return gtt_buf_.gpu_va + layout_.off_x_i8[l & 1u]; }
    [[nodiscard]] uint64_t x_sc_va(uint32_t l) const noexcept  { return gtt_buf_.gpu_va + layout_.off_x_sc[l & 1u]; }
    [[nodiscard]] uint64_t y_f32_va(uint32_t l) const noexcept { return gtt_buf_.gpu_va + layout_.off_y_f32[l & 1u]; }
    [[nodiscard]] uint64_t y_f16_va(uint32_t l) const noexcept { return gtt_buf_.gpu_va + layout_.off_y_f16[l & 1u]; }
    // Reuse the slot NOT used by layer L-1 (idle slot = num_layers_ & 1u) for final output_norm FP16 GTT mirror (0 extra GTT!)
    [[nodiscard]] uint64_t lm_x_f16_va() const noexcept        { return gtt_buf_.gpu_va + layout_.off_y_f32[num_layers_ & 1u]; }
    [[nodiscard]] uint64_t amd_lm_val_va() const noexcept      { return gtt_buf_.gpu_va + layout_.off_amd_lm_val; }
    [[nodiscard]] const float* amd_lm_val_host() const noexcept {
        return reinterpret_cast<const float*>(static_cast<const uint8_t*>(gtt_buf_.host_ptr) + layout_.off_amd_lm_val);
    }

    [[nodiscard]] uint64_t nv_vram_used_bytes() const noexcept { return cuda_eng_.vram_used_bytes(); }
    [[nodiscard]] double   nv_repack_ms() const noexcept       { return cuda_eng_.repack_ms(); }
    [[nodiscard]] uint64_t total_layers_run() const noexcept   { return total_layers_run_; }
    [[nodiscard]] double   total_nv_ms() const noexcept        { return total_nv_ms_; }
    [[nodiscard]] double   total_wait_in_ms() const noexcept   { return total_wait_in_ms_; }
    [[nodiscard]] bool     active() const noexcept             { return active_; }

    void destroy() noexcept {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_req_.store(true, std::memory_order_release);
            }
            cv_.notify_one();
            worker_.join();
        }
        cuda_eng_.destroy();
        if (drv_ && gtt_buf_.size) {
            drv_->free_buffer(gtt_buf_);
            gtt_buf_ = {};
        }
        sync_   = nullptr;
        drv_    = nullptr;
        active_ = false;
    }

private:
    void worker_loop() noexcept {
        uint64_t handled = 0;
        auto* base = static_cast<uint8_t*>(gtt_buf_.host_ptr);

        while (true) {
            // Brief spin before sleeping so consecutive decode/verify rounds wake in < 0.5 us!
            uint64_t cur = job_seq_.load(std::memory_order_acquire);
            if (cur == handled) {
                for (int spin = 0; spin < 20000 && cur == handled && !stop_req_.load(std::memory_order_relaxed); ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    cur = job_seq_.load(std::memory_order_acquire);
                }
            }
            if (cur == handled) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return stop_req_.load(std::memory_order_acquire) ||
                           job_seq_.load(std::memory_order_acquire) > handled;
                });
                if (stop_req_.load(std::memory_order_acquire) &&
                    job_seq_.load(std::memory_order_acquire) == handled) {
                    break;
                }
                cur = job_seq_.load(std::memory_order_acquire);
            }
            if (cur == handled) continue;

            const HeteroStepMode mode      = pending_mode_;
            const int32_t        M         = pending_m_;
            const uint32_t       L         = pending_layers_;
            const int32_t        lm_rows   = pending_lm_rows_;
            const int32_t        lm_offset = pending_lm_row_offset_;
            bool ok = true;

            for (uint32_t l = 0; l < L; ++l) {
                // 1. Wait for RX 7800 XT RELEASE_MEM(in_ready[l] = 1)
                auto tw0 = std::chrono::steady_clock::now();
                uint32_t spins = 0;
                while (__atomic_load_n(&sync_->in_ready[l].seq, __ATOMIC_ACQUIRE) < 1u) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    if (++spins == 1000000u) {
                        spins = 0;
                        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                        if (elapsed > 10.0 || stop_req_.load(std::memory_order_acquire)) {
                            std::cerr << "[FAIL] Hetero2Gpu relay timeout waiting for RX 7800 XT layer " << l
                                      << " (M=" << M << " mode=" << static_cast<int>(mode) << ")\n";
                            ok = false;
                            break;
                        }
                    }
                }
                if (!ok) {
                    sync_->release_remaining(l, L);
                    break;
                }
                auto tw1 = std::chrono::steady_clock::now();
                total_wait_in_ms_ += std::chrono::duration<double, std::milli>(tw1 - tw0).count();

                // 2. Run RTX 3060 FFN slice directly from double-buffered GttCoherent slot (l & 1)
                const uint32_t s = l & 1u;
                auto tn0 = std::chrono::steady_clock::now();
                const auto* xi8 = reinterpret_cast<const int8_t*>(base + layout_.off_x_i8[s]);
                const auto* xsc = reinterpret_cast<const float*>(base + layout_.off_x_sc[s]);
                const bool fp16 = mode == HeteroStepMode::I8_F16;
                void* y = base + (fp16 ? layout_.off_y_f16[s] : layout_.off_y_f32[s]);
                ok = cuda_eng_.run_layer_i8_batched(l, M, xi8, xsc, /*sc_row_major=*/true, fp16, y);
                auto tn1 = std::chrono::steady_clock::now();
                total_nv_ms_ += std::chrono::duration<double, std::milli>(tn1 - tn0).count();
                ++total_layers_run_;

                if (!ok) {
                    std::cerr << "[FAIL] Hetero2Gpu RTX 3060 execution failed at layer " << l << "\n";
                    // Unblock RX 7800 XT WAIT_REG_MEM so it doesn't hang before exit
                    sync_->release_remaining(l, L);
                    break;
                }

                // 3. Release memory fence & signal RX 7800 XT WAIT_REG_MEM(out_ready[l] >= 1)!
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&sync_->out_ready[l].seq, 1u, __ATOMIC_RELEASE);
            }

            // 4. Optional parallel 30% NV LM-Head argmax (runs concurrently with RX 7800 XT's 70% LM-Head!)
            if (ok && lm_rows > 0 && cuda_eng_.lm_head_ready()) {
                auto tw0 = std::chrono::steady_clock::now();
                uint32_t spins = 0;
                while (__atomic_load_n(&sync_->in_ready[num_layers_].seq, __ATOMIC_ACQUIRE) < 1u) {
#if defined(__x86_64__) || defined(_M_X64)
                    _mm_pause();
#endif
                    if (++spins == 1000000u) {
                        spins = 0;
                        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
                        if (elapsed > 10.0 || stop_req_.load(std::memory_order_acquire)) {
                            std::cerr << "[FAIL] Hetero2Gpu relay timeout waiting for RX 7800 XT LM-Head input\n";
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    const auto* x_f16 = reinterpret_cast<const uint16_t*>(base + layout_.off_y_f32[num_layers_ & 1u])
                                      + static_cast<size_t>(lm_offset) * static_cast<size_t>(H_);
                    ok = cuda_eng_.run_lm_head_argmax(lm_rows, x_f16, nv_lm_out_.data());
                    if (!ok) {
                        std::cerr << "[FAIL] Hetero2Gpu RTX 3060 LM-Head execution failed (M=" << lm_rows << ")\n";
                    }
                }
            }

            pending_ok_ = ok;
            handled = cur;
            done_seq_.store(handled, std::memory_order_release);
        }
    }

    KfdDriver*             drv_{nullptr};
    KfdBuffer              gtt_buf_{};
    GttHeteroSyncBlock*    sync_{nullptr};
    HeteroGttLayout        layout_{};
    cuda_ffn::CudaFfnEngine cuda_eng_{};

    uint32_t num_layers_{0};
    int32_t  max_rows_{0};
    int32_t  H_{0};
    int32_t  I_nv_{0};
    bool     active_{false};

    std::thread             worker_;
    std::mutex              mu_;
    std::condition_variable cv_;
    std::atomic<bool>       stop_req_{false};
    std::atomic<uint64_t>   job_seq_{0};
    std::atomic<uint64_t>   done_seq_{0};

    HeteroStepMode pending_mode_{HeteroStepMode::I8_F32};
    int32_t        pending_m_{1};
    uint32_t       pending_layers_{0};
    int32_t        pending_lm_rows_{0};
    int32_t        pending_lm_row_offset_{0};
    bool           pending_ok_{true};
    std::array<cuda_ffn::LmHeadArgmaxPair, 32> nv_lm_out_{};

    uint64_t total_layers_run_{0};
    double   total_nv_ms_{0.0};
    double   total_wait_in_ms_{0.0};
};

#endif // STRATA_KFD_HAS_CUDA_SM86

} // namespace strata::kfd::hetero
