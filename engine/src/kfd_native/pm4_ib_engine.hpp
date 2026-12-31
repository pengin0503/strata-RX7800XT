#pragma once

#include <atomic>
#include <cassert>
#include <cstdint>
#include <span>
#include <string_view>

namespace strata::kfd::pm4 {

// Verified GFX11 (gfx1101 / RDNA3) Type-3 PM4 Packet Builder & Static IB Replay Engine.
// Completely replaces hipGraphExec_t and hipLaunchKernelGGL.
inline constexpr uint32_t pkt3(uint32_t op, uint32_t n_payload_dw, uint32_t low = 0x02u) noexcept {
    return (3u << 30) | (((n_payload_dw - 1u) & 0x3FFFu) << 16) | ((op & 0xFFu) << 8) | (low & 0xFFu);
}

inline constexpr uint32_t OP_DISPATCH_DIRECT = 0x15u;
inline constexpr uint32_t OP_WAIT_REG_MEM    = 0x3Cu;
inline constexpr uint32_t OP_INDIRECT_BUFFER = 0x3Fu;
inline constexpr uint32_t OP_EVENT_WRITE     = 0x46u;
inline constexpr uint32_t OP_RELEASE_MEM     = 0x49u;
inline constexpr uint32_t OP_ACQUIRE_MEM     = 0x58u;
inline constexpr uint32_t OP_SET_SH_REG      = 0x76u;

// Compute SH Registers (base 0x2C00)
inline constexpr uint32_t SH_REG_BASE              = 0x2C00u;
inline constexpr uint32_t REG_COMPUTE_START_X      = 0x2E04u;
inline constexpr uint32_t REG_COMPUTE_PGM_LO       = 0x2E0Cu;
inline constexpr uint32_t REG_COMPUTE_PGM_RSRC1    = 0x2E12u;
inline constexpr uint32_t REG_COMPUTE_RES_LIMITS   = 0x2E15u;
inline constexpr uint32_t REG_COMPUTE_PGM_RSRC3    = 0x2E28u;
inline constexpr uint32_t REG_COMPUTE_USER_DATA_0  = 0x2E40u;

// Mandatory on GC 11.0.0..11.0.3 (incl. gfx1101); must be 0 on GC 11.0.4
inline constexpr uint32_t RSRC1_PRIV_GFX1101       = 1u << 20;

// COMPUTE_DISPATCH_INITIATOR bitfields
inline constexpr uint32_t DI_COMPUTE_SHADER_EN     = 1u << 0;
inline constexpr uint32_t DI_FORCE_START_AT_000    = 1u << 2;
inline constexpr uint32_t DI_ORDER_UNORDERED       = 1u << 6;
inline constexpr uint32_t DI_CS_W32_EN             = 1u << 15;

// Events
inline constexpr uint32_t EV_CS_PARTIAL_FLUSH      = 0x07u;
inline constexpr uint32_t EV_BOTTOM_OF_PIPE_TS     = 0x28u;
inline constexpr uint32_t EV_IDX_PARTIAL_FLUSH     = 4u;
inline constexpr uint32_t EV_IDX_EOP               = 5u;

// ACQUIRE_MEM Word 7 GCR_CNTL
// CRITICAL PREFILL / MALL RULE: Intra-chain shader->shader barriers MUST invalidate
// GLV (L0 vector) + GLK (scalar) + GL1 (per-SE L1, required for cross-SE coherence on RDNA3!)
// — NEVER emit GL2_WB | GL2_INV inside a layer chain!
inline constexpr uint32_t ACQ_GCR_GLK_INV          = 1u << 7;
inline constexpr uint32_t ACQ_GCR_GLV_INV          = 1u << 8;
inline constexpr uint32_t ACQ_GCR_GL1_INV          = 1u << 9;
inline constexpr uint32_t ACQ_GCR_GL2_INV          = 1u << 14;
inline constexpr uint32_t ACQ_GCR_GL2_WB           = 1u << 15;
inline constexpr uint32_t ACQ_GCR_INTRA_SHADER     = ACQ_GCR_GLK_INV | ACQ_GCR_GLV_INV | ACQ_GCR_GL1_INV;

// RELEASE_MEM Word 1 GCR_CNTL (note: distinct bit positions from ACQUIRE_MEM!)
inline constexpr uint32_t REL_GCR_GLM_WB           = 1u << 12;
inline constexpr uint32_t REL_GCR_GLM_INV          = 1u << 13;
inline constexpr uint32_t REL_GCR_GLV_INV          = 1u << 14;
inline constexpr uint32_t REL_GCR_GL1_INV          = 1u << 15;
inline constexpr uint32_t REL_GCR_GL2_INV          = 1u << 20;
inline constexpr uint32_t REL_GCR_GL2_WB           = 1u << 21;
inline constexpr uint32_t REL_GCR_SEQ_FWD          = 1u << 22;
inline constexpr uint32_t REL_GCR_STEP_EXIT        =
    REL_GCR_GLM_WB | REL_GCR_GLM_INV | REL_GCR_GLV_INV |
    REL_GCR_GL1_INV | REL_GCR_GL2_INV | REL_GCR_GL2_WB | REL_GCR_SEQ_FWD;

// Default-ON compatibility gate. STRATA_KFD_SKIP_STEP_GL2_FLUSH=1 keeps the
// 64 MiB MALL hot across compute steps by using the non-GL2 release variant
// already used by the DFlash-2 ACE/draft queues. Standalone drains before
// SDMA copies keep their full STEP_EXIT flush.
[[nodiscard]] inline bool step_exit_gl2_flush_enabled(const char* setting) noexcept {
    return !(setting != nullptr && std::string_view(setting) == "1");
}

// RELEASE_MEM Word 2
inline constexpr uint32_t REL_DATA_32              = 1u;
inline constexpr uint32_t REL_DATA_64              = 2u;
inline constexpr uint32_t REL_DATA_GPU_CLK         = 3u;
inline constexpr uint32_t REL_INT_NONE             = 0u;
inline constexpr uint32_t REL_INT_IRQ_WC           = 2u;
inline constexpr uint32_t REL_INT_WC_NO_IRQ        = 3u;

inline constexpr uint32_t rel_w2(uint32_t data_sel, uint32_t int_sel, uint32_t dst_sel = 1u) noexcept {
    return ((data_sel & 0x7u) << 29) | ((int_sel & 0x7u) << 24) | ((dst_sel & 0x3u) << 16);
}

// INDIRECT_BUFFER Word 3
inline constexpr uint32_t IB_VALID                 = 1u << 23;
inline constexpr uint32_t IB_SIZE_MASK             = 0xFFFFFu;

// WAIT_REG_MEM comparison functions (nvd.h)
inline constexpr uint32_t WAIT_FUNC_GE             = 5u;
inline constexpr uint32_t WAIT_MEM_SPACE_MEMORY    = 1u << 4;

struct KernelDispatchDesc {
    uint64_t entry_va{0};    // 256B-aligned ISA entry VA
    uint32_t rsrc1{0};       // OR with RSRC1_PRIV_GFX1101 on gfx1101
    uint32_t rsrc2{0};       // includes LDS_SIZE << 15 & TRAP_PRESENT if CWSR active
    uint32_t rsrc3{0};       // copied from AmdhsaKernelDescriptor::compute_pgm_rsrc3
    uint32_t res_limits{0};
    bool     wave32{true};
};

struct alignas(64) StaticIB {
    uint32_t* cpu_ptr{nullptr};
    uint64_t  gpu_va{0};
    uint32_t  size_dw{0};
    uint32_t  capacity_dw{0};
    bool      has_last_res_limits{false};
    uint32_t  last_res_limits{0};
    bool      has_zero_start_xyz{false};
    bool      failed{false};

    [[nodiscard]] constexpr bool can_emit(uint32_t n) const noexcept {
        return !failed&&cpu_ptr&&size_dw<=capacity_dw&&n<=capacity_dw-size_dw;
    }
    constexpr bool reserve_packet(uint32_t n) noexcept {
        if(!can_emit(n)) {failed=true;return false;}
        return true;
    }
    constexpr void emit(uint32_t dw) noexcept {
        if(!reserve_packet(1))return;
        cpu_ptr[size_dw++] = dw;
    }

    constexpr void emit_sh_reg(uint32_t abs_reg, std::span<const uint32_t> vals) noexcept {
        if (abs_reg<SH_REG_BASE||vals.empty()||vals.size()>0x3fffu||
            !reserve_packet(static_cast<uint32_t>(2u+vals.size()))) {failed=true;return;}
        emit(pkt3(OP_SET_SH_REG, static_cast<uint32_t>(1u + vals.size())));
        emit(abs_reg - SH_REG_BASE);
        for (uint32_t v : vals) emit(v);
    }

    // Minimal shader -> shader barrier: CS_PARTIAL_FLUSH + GLV_INV|GLK_INV (ZERO GL2_WB|GL2_INV)
    constexpr void emit_intra_chain_barrier() noexcept {
        if(!reserve_packet(10))return;
        emit(pkt3(OP_EVENT_WRITE, 1u));
        emit((EV_IDX_PARTIAL_FLUSH << 8) | EV_CS_PARTIAL_FLUSH);

        emit(pkt3(OP_ACQUIRE_MEM, 7u));
        emit(0u);           // reserved MEC
        emit(0xFFFF'FFFFu); // COHER_SIZE_LO
        emit(0x0000'00FFu); // COHER_SIZE_HI
        emit(0u);           // COHER_BASE_LO
        emit(0u);           // COHER_BASE_HI
        emit(10u);          // POLL_INTERVAL
        emit(ACQ_GCR_INTRA_SHADER);
    }

    // Hardware cross-queue wait (replaces hipStreamWaitEvent)
    constexpr void emit_wait_mem32_ge(uint64_t addr_va, uint32_t ref_val,
                                      uint32_t mask = 0xFFFF'FFFFu,
                                      uint32_t poll_interval = 10u) noexcept {
        if(!addr_va||(addr_va&3u)||!reserve_packet(7)){failed=true;return;}
        emit(pkt3(OP_WAIT_REG_MEM, 6u, 0x00u));
        emit(WAIT_MEM_SPACE_MEMORY | WAIT_FUNC_GE);
        emit(static_cast<uint32_t>(addr_va) & ~3u);
        emit(static_cast<uint32_t>(addr_va >> 32));
        emit(ref_val);
        emit(mask);
        emit(poll_interval);
    }

    // Hardware GPU clock timestamp written at EOP into GTT (8B aligned, 0 CPU overhead)
    constexpr void emit_gpu_timestamp(uint64_t dst_va) noexcept {
        if(!dst_va||(dst_va&7u)||!reserve_packet(8)){failed=true;return;}
        emit(pkt3(OP_RELEASE_MEM, 7u, 0x00u));
        emit((EV_IDX_EOP << 8) | EV_BOTTOM_OF_PIPE_TS);
        emit(rel_w2(REL_DATA_GPU_CLK, REL_INT_NONE, 1u));
        emit(static_cast<uint32_t>(dst_va) & ~7u);
        emit(static_cast<uint32_t>(dst_va >> 32));
        emit(0u);
        emit(0u);
        emit(0u);
    }

    // Packet size before writing any dwords. Include the five dispatch
    // registers and OP_DISPATCH_DIRECT, plus optional USER_DATA payload.
    [[nodiscard]] static constexpr uint32_t dispatch_dw(uint32_t user_sgprs) noexcept {
        return 27u+(user_sgprs?2u+user_sgprs:0u);
    }
    [[nodiscard]] constexpr bool can_emit_dispatch(uint32_t user_sgprs) const noexcept {
        return user_sgprs<=16&&can_emit(dispatch_dw(user_sgprs));
    }

    // Return the USER_DATA payload so the builder can relocate the kernarg
    // pointer once the final command length is known.
    constexpr uint32_t* emit_dispatch(const KernelDispatchDesc& k,
                                 uint32_t gx, uint32_t gy, uint32_t gz,
                                 uint32_t bx, uint32_t by, uint32_t bz,
                                 std::span<const uint32_t> user_sgprs,
                                 uint32_t* out_dim_patch_idx = nullptr) noexcept {
        if(!k.entry_va||(k.entry_va&0xffu)||user_sgprs.size()>16||
           !gx||!gy||!gz||!bx||!by||!bz||!reserve_packet(dispatch_dw(static_cast<uint32_t>(user_sgprs.size())))) {
            failed=true;return nullptr;
        }
        const uint64_t pgm = k.entry_va >> 8;
        const uint32_t pgm_w[2]   = {static_cast<uint32_t>(pgm), static_cast<uint32_t>(pgm >> 32)};
        const uint32_t rsrc12[2]  = {k.rsrc1, k.rsrc2};
        const uint32_t rsrc3_w[1] = {k.rsrc3};
        const uint32_t lim_w[1]   = {k.res_limits};
        const uint32_t start_n[6] = {0u, 0u, 0u, bx, by, bz};
        const uint32_t num_t[3]   = {bx, by, bz};

        (void)num_t;
        emit_sh_reg(REG_COMPUTE_PGM_LO, pgm_w);
        emit_sh_reg(REG_COMPUTE_PGM_RSRC1, rsrc12);
        emit_sh_reg(REG_COMPUTE_PGM_RSRC3, rsrc3_w);
        // Always emit RES_LIMITS and START_{X,Y,Z} unconditionally so interleaved/reused
        // StaticIBs never inherit stale SH register state from a prior IB on the same queue.
        emit_sh_reg(REG_COMPUTE_RES_LIMITS, lim_w);
        last_res_limits = k.res_limits;
        has_last_res_limits = true;
        emit_sh_reg(REG_COMPUTE_START_X, start_n);
        has_zero_start_xyz = true;
        uint32_t* payload = nullptr;
        if (!user_sgprs.empty()) {
            emit_sh_reg(REG_COMPUTE_USER_DATA_0, user_sgprs);
            payload = cpu_ptr + size_dw - user_sgprs.size();
        }

        const uint32_t di = DI_COMPUTE_SHADER_EN | DI_FORCE_START_AT_000 |
                            DI_ORDER_UNORDERED | (k.wave32 ? DI_CS_W32_EN : 0u);
        emit(pkt3(OP_DISPATCH_DIRECT, 4u));
        if (out_dim_patch_idx) *out_dim_patch_idx = size_dw;
        emit(gx);
        emit(gy);
        emit(gz);
        emit(di);
        return payload;
    }

    // Pad IB to 8-DWORD (32B) alignment
    constexpr void finalize() noexcept {
        const uint32_t pad=(0u-size_dw)&7u;
        if(!reserve_packet(pad))return;
        for(uint32_t i=0;i<pad;++i)emit(0xFFFF1000u);
    }

    // Keep a dispatchable view of the commands so far. Subsequent commands
    // extend the original IB without changing the prefix length.
    [[nodiscard]] constexpr StaticIB finalized_prefix() noexcept {
        finalize();
        return *this;
    }

};

// Aligned half-open range of complete PM4 packets, in DWORDs.
struct IbRange { uint32_t begin, end; };

struct alignas(64) ComputeRing {
    uint32_t*          ring_dw{nullptr};
    uint32_t           ring_mask_dw{0};
    volatile uint64_t* wptr_mem{nullptr};
    volatile uint64_t* doorbell64{nullptr};
    uint64_t           put_dw{0};
    const volatile uint64_t* rptr_mem{nullptr};

private:
    [[nodiscard]] static constexpr bool valid_stream(const StaticIB& ib) noexcept {
        return !ib.failed&&ib.gpu_va&&!(ib.gpu_va&3u)&&ib.size_dw&&
            ib.size_dw<=ib.capacity_dw&&ib.size_dw<=IB_SIZE_MASK&&!(ib.size_dw&7u)&&
            4ull*ib.size_dw<=UINT64_MAX-ib.gpu_va;
    }
    [[nodiscard]] bool can_submit(uint64_t required_dw) const noexcept {
        const uint64_t capacity=uint64_t(ring_mask_dw)+1u;
        if(!ring_dw||!wptr_mem||!doorbell64||(capacity&(capacity-1u))||
           required_dw>capacity||required_dw>UINT64_MAX-put_dw)
            return false;
        if(rptr_mem) {
            const auto read_dw=__atomic_load_n(rptr_mem,__ATOMIC_ACQUIRE);
            const auto used_dw=(put_dw-read_dw)&ring_mask_dw;
            // Leave one dword unoccupied to distinguish empty and full.
            return required_dw<=uint64_t(ring_mask_dw)-used_dw;
        }
        return true;
    }
    void append_ib(uint64_t va, uint32_t length_dw) noexcept {
        auto push = [&](uint32_t w) noexcept { ring_dw[put_dw++ & ring_mask_dw] = w; };
        push(pkt3(OP_INDIRECT_BUFFER, 3u, 0x00u));
        push(static_cast<uint32_t>(va) & ~3u);
        push(static_cast<uint32_t>(va >> 32));
        push((length_dw & IB_SIZE_MASK) | IB_VALID);
    }

public:
    // Single 4-DWORD IB push + single step-exit RELEASE_MEM (32-bit seq) + single 64-bit doorbell write
    [[nodiscard]] bool submit_ib_step(const StaticIB& ib, uint64_t fence_va, uint32_t fence_val,
                        bool send_irq = false, uint32_t int_ctxid = 0u,
                        bool flush_gl2 = true) noexcept {
        if(!valid_stream(ib)||!fence_va||(fence_va&3u)||!can_submit(12u))return false;
        append_ib(ib.gpu_va, ib.size_dw);
        release_unchecked(fence_va,fence_val,send_irq,int_ctxid,flush_gl2);
        return true;
    }

    // Replay immutable target spans in order with one release and doorbell.
    // Validate before touching the ring so a rejected plan can run in full.
    [[nodiscard]] bool submit_skipping(const StaticIB& ib, std::span<const IbRange> omitted,
                                       uint64_t fence_va, uint32_t fence_val,
                                       const StaticIB* prefix = nullptr,
                                       bool flush_gl2 = true) noexcept {
        if(!valid_stream(ib)||(prefix&&!valid_stream(*prefix))||!fence_va||(fence_va&3u)||
           omitted.size()>uint64_t(ring_mask_dw)/4||
           !can_submit((uint64_t(omitted.size())+1u+(prefix!=nullptr))*4u+8u))
            return false;
        uint32_t from = 0;
        for (const auto [begin, end] : omitted) {
            if (((begin | end) & 7u) || begin <= from || end <= begin || end >= ib.size_dw)
                return false;
            from = end;
        }
        if (prefix) append_ib(prefix->gpu_va, prefix->size_dw);
        from = 0;
        for (const auto [begin, end] : omitted) {
            append_ib(ib.gpu_va + 4ull * from, begin - from);
            from = end;
        }
        append_ib(ib.gpu_va + 4ull * from, ib.size_dw - from);
        release_unchecked(fence_va,fence_val,false,0u,flush_gl2);
        return true;
    }

    // A standalone release drains the shared GL2 after ACE has retired
    // its last context projection and before SDMA touches either KV ring.
    [[nodiscard]] bool submit_release(uint64_t fence_va,uint32_t fence_val,bool send_irq=false,
                        uint32_t int_ctxid=0u,bool flush_gl2=true) noexcept {
        if(!fence_va||(fence_va&3u)||!can_submit(8u))return false;
        release_unchecked(fence_va,fence_val,send_irq,int_ctxid,flush_gl2);
        return true;
    }

private:
    void release_unchecked(uint64_t fence_va,uint32_t fence_val,bool send_irq,
                           uint32_t int_ctxid,bool flush_gl2) noexcept {
        auto push = [&](uint32_t w) noexcept { ring_dw[put_dw++ & ring_mask_dw] = w; };
        const uint32_t gcr = flush_gl2 ? REL_GCR_STEP_EXIT
                                       : (REL_GCR_GLV_INV | REL_GCR_GL1_INV);
        push(pkt3(OP_RELEASE_MEM, 7u, 0x00u));
        push(gcr | (EV_IDX_EOP << 8) | EV_BOTTOM_OF_PIPE_TS);
        push(rel_w2(REL_DATA_32, send_irq ? REL_INT_IRQ_WC : REL_INT_WC_NO_IRQ, 1u));
        push(static_cast<uint32_t>(fence_va) & ~3u);
        push(static_cast<uint32_t>(fence_va >> 32));
        push(fence_val);
        push(0u);
        push(int_ctxid);

        std::atomic_thread_fence(std::memory_order_release);
        *wptr_mem   = put_dw;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_sfence();
#endif
        *doorbell64 = put_dw;
    }

public:
    // Batched Split-Tap pair: IB_a + RELEASE_MEM_a + IB_b + RELEASE_MEM_b with a SINGLE release fence & doorbell!
    [[nodiscard]] bool submit_ib_pair_step(const StaticIB& ib_a, uint64_t fence_va_a, uint32_t fence_val_a, bool flush_gl2_a,
                             const StaticIB& ib_b, uint64_t fence_va_b, uint32_t fence_val_b, bool flush_gl2_b,
                             bool send_irq_b = false, uint32_t int_ctxid = 0u) noexcept {
        if(!valid_stream(ib_a)||!valid_stream(ib_b)||!fence_va_a||!fence_va_b||
           ((fence_va_a|fence_va_b)&3u)||!can_submit(24u))return false;
        auto push = [&](uint32_t w) noexcept {
            ring_dw[put_dw++ & ring_mask_dw] = w;
        };
        auto push_ib_rel = [&](const StaticIB& ib, uint64_t fva, uint32_t fval, bool flush_gl2, bool irq) noexcept {
            push(pkt3(OP_INDIRECT_BUFFER, 3u, 0x00u));
            push(static_cast<uint32_t>(ib.gpu_va) & ~3u);
            push(static_cast<uint32_t>(ib.gpu_va >> 32));
            push((ib.size_dw & IB_SIZE_MASK) | IB_VALID);

            const uint32_t gcr = flush_gl2 ? REL_GCR_STEP_EXIT
                                           : (REL_GCR_GLV_INV | REL_GCR_GL1_INV);
            push(pkt3(OP_RELEASE_MEM, 7u, 0x00u));
            push(gcr | (EV_IDX_EOP << 8) | EV_BOTTOM_OF_PIPE_TS);
            push(rel_w2(REL_DATA_32, irq ? REL_INT_IRQ_WC : REL_INT_WC_NO_IRQ, 1u));
            push(static_cast<uint32_t>(fva) & ~3u);
            push(static_cast<uint32_t>(fva >> 32));
            push(fval);
            push(0u);
            push(int_ctxid);
        };
        push_ib_rel(ib_a, fence_va_a, fence_val_a, flush_gl2_a, false);
        push_ib_rel(ib_b, fence_va_b, fence_val_b, flush_gl2_b, send_irq_b);

        std::atomic_thread_fence(std::memory_order_release);
        *wptr_mem   = put_dw;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_sfence();
#endif
        *doorbell64 = put_dw;
        return true;
    }

    // Hardware cross-queue WAIT_REG_MEM(wait_va >= wait_val) + IB + RELEASE_MEM + 1 doorbell!
    [[nodiscard]] bool submit_wait_ib_step(uint64_t wait_va, uint32_t wait_val,
                             const StaticIB& ib, uint64_t fence_va, uint32_t fence_val,
                             bool send_irq = false, uint32_t int_ctxid = 0u,
                             bool flush_gl2 = false) noexcept {
        const bool waits=wait_val!=0u;
        if(!valid_stream(ib)||!fence_va||(fence_va&3u)||
           (waits&&(!wait_va||(wait_va&3u)))||!can_submit(waits?19u:12u))return false;
        auto push = [&](uint32_t w) noexcept {
            ring_dw[put_dw++ & ring_mask_dw] = w;
        };
        if (wait_va != 0ull && wait_val != 0u) {
            push(pkt3(OP_WAIT_REG_MEM, 6u, 0x00u));
            push(WAIT_MEM_SPACE_MEMORY | WAIT_FUNC_GE);
            push(static_cast<uint32_t>(wait_va) & ~3u);
            push(static_cast<uint32_t>(wait_va >> 32));
            push(wait_val);
            push(0xFFFF'FFFFu);
            push(10u);
        }
        push(pkt3(OP_INDIRECT_BUFFER, 3u, 0x00u));
        push(static_cast<uint32_t>(ib.gpu_va) & ~3u);
        push(static_cast<uint32_t>(ib.gpu_va >> 32));
        push((ib.size_dw & IB_SIZE_MASK) | IB_VALID);

        const uint32_t gcr = flush_gl2 ? REL_GCR_STEP_EXIT
                                       : (REL_GCR_GLV_INV | REL_GCR_GL1_INV);
        push(pkt3(OP_RELEASE_MEM, 7u, 0x00u));
        push(gcr | (EV_IDX_EOP << 8) | EV_BOTTOM_OF_PIPE_TS);
        push(rel_w2(REL_DATA_32, send_irq ? REL_INT_IRQ_WC : REL_INT_WC_NO_IRQ, 1u));
        push(static_cast<uint32_t>(fence_va) & ~3u);
        push(static_cast<uint32_t>(fence_va >> 32));
        push(fence_val);
        push(0u);
        push(int_ctxid);

        std::atomic_thread_fence(std::memory_order_release);
        *wptr_mem   = put_dw;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_sfence();
#endif
        *doorbell64 = put_dw;
        return true;
    }
};

} // namespace strata::kfd::pm4
