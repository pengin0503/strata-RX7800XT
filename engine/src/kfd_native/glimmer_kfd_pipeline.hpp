#pragma once

#include "kfd_driver.hpp"
#include "pm4_ib_engine.hpp"
#include "sdma_v6_engine.hpp"
#include "vram_allocator.hpp"

#include <cstdint>

namespace strata::kfd {

// Direct replacement for glimmer_e2e_runner.cpp's 9 hipGraphExec_t handles,
// 43 hipStreamSynchronize calls, and 43 hipMemcpyAsync calls.
struct GlimmerNativePipeline {
    // 9 static PM4 Indirect Buffers replacing all 9 hipGraphExec_t handles:
    pm4::StaticIB ib_decode_m1{};
    pm4::StaticIB ib_verify_m1{};
    pm4::StaticIB ib_verify_m8{};
    pm4::StaticIB ib_verify_m16{};
    pm4::StaticIB ib_verify_pre_tap16{};  // layers 0..tap50_layer -> RELEASE_MEM(seq_tap_done)
    pm4::StaticIB ib_verify_post_tap16{}; // layers tap50_layer..end + LM head -> RELEASE_MEM(seq_verify_done)
    pm4::StaticIB ib_df2_ctx_16{};        // ACE async compute queue: WAIT_REG_MEM(seq_tap_done) -> commit -> RELEASE_MEM(seq_ctx_done)
    pm4::StaticIB ib_draft_m16{};
    pm4::StaticIB ib_draft_m8{};
    pm4::StaticIB ib_verify_tree16{};

    pm4::ComputeRing gfx_ring{};
    pm4::ComputeRing ace_ring{};
    GttControlSlot*  gtt_slot{nullptr};
    uint64_t         gtt_slot_gpu_va{0};
    uint32_t         seq_counter{0};

    // AR Decode M=1: 0 hipMemcpyAsync, 0 hipStreamSynchronize, 1 doorbell ring.
    [[nodiscard]] int32_t run_decode_m1_step(int32_t token_id, int32_t pos,
                                             uint32_t spin_budget = 200000u) noexcept {
        uint32_t seq = ++seq_counter;
        if (seq == 0u) seq = ++seq_counter;
        gtt_slot->token_id = token_id;
        gtt_slot->pos      = pos;
        gtt_slot->seq_in   = seq;
        std::atomic_thread_fence(std::memory_order_release);

        const uint64_t fence_va = gtt_slot_gpu_va + offsetof(GttControlSlot, seq_verify_done);
        gfx_ring.submit_ib_step(ib_decode_m1, fence_va, seq, /*send_irq=*/false);

        if (!spin_wait_gtt_seq(&gtt_slot->seq_verify_done, seq, spin_budget)) {
            return -1;
        }
        return gtt_slot->argmax[0];
    }
};

} // namespace strata::kfd
