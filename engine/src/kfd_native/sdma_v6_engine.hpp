#pragma once

#include <cassert>
#include <cstdint>

namespace strata::kfd::sdma6 {

// Verified against torvalds/linux drivers/gpu/drm/amd/amdgpu/sdma_v6_0_0_pkt_open.h
// and drm-misc commit c379dcf797e5 (CONST_FILL CPV shift = 28).
inline constexpr uint32_t OP_COPY        = 1u;
inline constexpr uint32_t OP_FENCE       = 5u;
inline constexpr uint32_t OP_TRAP        = 6u;
inline constexpr uint32_t OP_POLL_REGMEM = 8u;
inline constexpr uint32_t OP_CONST_FILL  = 11u; // 0xB

inline constexpr uint32_t SUBOP_COPY_LINEAR          = 0u;
inline constexpr uint32_t MTYPE_UC                   = 3u;

enum class PollFunc : uint32_t {
    Always = 0, Lt = 1, Le = 2, Eq = 3, Neq = 4, Ge = 5, Gt = 6
};

struct CommandWriter {
    uint32_t* ptr{nullptr};
    uint32_t  capacity_dw{0};
    uint32_t  count_dw{0};
    bool      failed{false};

    constexpr bool reserve_packet(uint32_t n) noexcept {
        if(failed||!ptr||count_dw>capacity_dw||n>capacity_dw-count_dw) {
            failed=true;count_dw=0;return false;
        }
        return true;
    }
    constexpr void reject() noexcept {failed=true;count_dw=0;}
    [[nodiscard]] constexpr bool valid() const noexcept {return !failed;}
    [[nodiscard]] static constexpr bool valid_bytes(uint64_t va,uint32_t bytes) noexcept {
        return va&&bytes&&bytes<=(1u<<30)&&uint64_t(bytes)-1<=UINT64_MAX-va;
    }
    constexpr void emit(uint32_t dw) noexcept {
        if(!reserve_packet(1))return;
        ptr[count_dw++] = dw;
    }

    // 7 DWORDs; HW count = byte_count - 1
    constexpr void copy_linear(uint64_t src_va, uint64_t dst_va, uint32_t bytes,
                               bool tmz = false, bool cpv = false,
                               uint32_t src_policy = 0u, uint32_t dst_policy = 0u) noexcept {
        if(!valid_bytes(src_va,bytes)||!valid_bytes(dst_va,bytes)||!reserve_packet(7)){reject();return;}
        const uint32_t hdr = (OP_COPY & 0xFFu)
                           | ((SUBOP_COPY_LINEAR & 0xFFu) << 8)
                           | (static_cast<uint32_t>(tmz) << 18)
                           | (static_cast<uint32_t>(cpv) << 19);
        const uint32_t param = ((dst_policy & 0x7u) << 18) | ((src_policy & 0x7u) << 26);
        emit(hdr);
        emit((bytes - 1u) & 0x3FFF'FFFFu);
        emit(param);
        emit(static_cast<uint32_t>(src_va));
        emit(static_cast<uint32_t>(src_va >> 32));
        emit(static_cast<uint32_t>(dst_va));
        emit(static_cast<uint32_t>(dst_va >> 32));
    }

    // 5 DWORDs; CPV is bit 28 (NOT 19)
    constexpr void const_fill(uint64_t dst_va, uint32_t value, uint32_t bytes,
                              uint32_t fillsize = 0u, uint32_t cache_policy = 0u,
                              bool cpv = false) noexcept {
        if(!valid_bytes(dst_va,bytes)||!reserve_packet(5)){reject();return;}
        const uint32_t hdr = (OP_CONST_FILL & 0xFFu)
                           | ((cache_policy & 0x7u) << 24)
                           | (static_cast<uint32_t>(cpv) << 28)
                           | ((fillsize & 0x3u) << 30);
        emit(hdr);
        emit(static_cast<uint32_t>(dst_va));
        emit(static_cast<uint32_t>(dst_va >> 32));
        emit(value);
        emit((bytes - 1u) & 0x3FFF'FFFFu);
    }

    // 4 DWORDs (32-bit write, 4B-aligned VA)
    constexpr void fence32(uint64_t addr_va, uint32_t seq, uint32_t mtype = MTYPE_UC,
                           bool sys = false, bool snp = false) noexcept {
        if(!addr_va||(addr_va&3u)||!reserve_packet(4)){reject();return;}
        const uint32_t hdr = (OP_FENCE & 0xFFu)
                           | ((mtype & 0x7u) << 16)
                           | (static_cast<uint32_t>(sys) << 20)
                           | (static_cast<uint32_t>(snp) << 22);
        emit(hdr);
        emit(static_cast<uint32_t>(addr_va));
        emit(static_cast<uint32_t>(addr_va >> 32));
        emit(seq);
    }

    constexpr void fence64(uint64_t addr_va, uint64_t seq, uint32_t mtype = MTYPE_UC,
                           bool sys = true, bool snp = true) noexcept {
        if(!addr_va||(addr_va&3u)||addr_va>UINT64_MAX-7||!reserve_packet(8)){reject();return;}
        fence32(addr_va, static_cast<uint32_t>(seq), mtype, sys, snp);
        fence32(addr_va + 4ull, static_cast<uint32_t>(seq >> 32), mtype, sys, snp);
    }

    // 2 DWORDs (triggers KFD interrupt)
    constexpr void trap(uint32_t int_context = 0u) noexcept {
        if(!reserve_packet(2))return;
        emit(OP_TRAP & 0xFFu);
        emit(int_context & 0x0FFF'FFFFu);
    }

    // 6 DWORDs (32-bit poll on low word of timeline signal)
    constexpr void poll_mem32(uint64_t addr_va, uint32_t ref_val, uint32_t mask,
                              PollFunc func = PollFunc::Ge,
                              uint16_t interval = 10u, uint16_t retry_count = 0x0FFFu,
                              bool hdp_flush = false, uint32_t cache_policy = 0u) noexcept {
        if(!addr_va||(addr_va&3u)||!reserve_packet(6)){reject();return;}
        const uint32_t hdr = (OP_POLL_REGMEM & 0xFFu)
                           | ((cache_policy & 0x7u) << 20)
                           | (static_cast<uint32_t>(hdp_flush) << 26)
                           | ((static_cast<uint32_t>(func) & 0x7u) << 28)
                           | (1u << 31); // MEM_POLL = 1
        emit(hdr);
        emit(static_cast<uint32_t>(addr_va));
        emit(static_cast<uint32_t>(addr_va >> 32));
        emit(ref_val);
        emit(mask);
        emit(static_cast<uint32_t>(interval) | ((static_cast<uint32_t>(retry_count) & 0xFFFu) << 16));
    }

};

// Preserve order and byte identity while combining neighbouring DMA
// regions into one legal COPY packet. Only coalesce when both addresses
// advance by exactly the same prior byte count.
struct LinearCopyRuns {
    uint64_t src{},dst{};
    uint32_t bytes{};
    constexpr void flush(CommandWriter& w) noexcept {
        if(bytes)w.copy_linear(src,dst,bytes);
        bytes=0;
    }
    constexpr void add(CommandWriter& w,uint64_t s,uint64_t d,uint32_t n) noexcept {
        if(!CommandWriter::valid_bytes(s,n)||!CommandWriter::valid_bytes(d,n)){w.reject();return;}
        if(bytes && n <= (1u<<30)-bytes && s>=src && d>=dst &&
            s-src==bytes && d-dst==bytes &&
            (src<=dst?dst-src:src-dst)>=uint64_t(bytes)+n){bytes+=n;return;}
        flush(w);
        src=s;dst=d;bytes=n;
    }
};

struct ZeroFillRuns {
    uint64_t dst{};
    uint32_t bytes{};
    constexpr void flush(CommandWriter& w) noexcept {
        if(bytes)w.const_fill(dst,0,bytes);
        bytes=0;
    }
    constexpr void add(CommandWriter& w,uint64_t d,uint32_t n) noexcept {
        if(!CommandWriter::valid_bytes(d,n)){w.reject();return;}
        if(bytes && n<=(1u<<30)-bytes && d>=dst && d-dst==bytes){bytes+=n;return;}
        flush(w);
        dst=d;bytes=n;
    }
};

struct TimelineSignals {
    uint64_t sig_h2d{0};
    uint64_t sig_compute{0};
    uint64_t sig_done{0};
};

// Complete zero-CPU mid-step Compute <-> SDMA timeline sequence for one decode step.
constexpr void emit_decode_step_sdma(CommandWriter& w,
                                     uint64_t host_step_state_gtt,
                                     uint64_t dev_step_state,
                                     uint32_t step_state_bytes,
                                     uint64_t dev_argmax_id,
                                     uint64_t host_argmax_gtt,
                                     const TimelineSignals& sig,
                                     uint64_t step) noexcept {
    w.copy_linear(host_step_state_gtt, dev_step_state, step_state_bytes);
    w.fence64(sig.sig_h2d, step, MTYPE_UC);
    w.poll_mem32(sig.sig_compute, static_cast<uint32_t>(step), 0xFFFF'FFFFu,
                 PollFunc::Ge, 10u, 0x0FFFu);
    w.copy_linear(dev_argmax_id, host_argmax_gtt, sizeof(uint32_t));
    w.fence64(sig.sig_done, step, MTYPE_UC);
    w.trap(0u);
}

} // namespace strata::kfd::sdma6
