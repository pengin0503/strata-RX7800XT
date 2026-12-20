#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/mtp_pair_layout.hpp"

namespace strata::core {

enum class MtpFrontTrial : uint8_t { None, Reference, Candidate };

inline MtpFrontTrial mtp_front_trial(const char* flag) {
    if (!flag || (flag[0] != '0' && flag[0] != '1') || flag[1]) return MtpFrontTrial::None;
    return flag[0] == '0' ? MtpFrontTrial::Reference : MtpFrontTrial::Candidate;
}

// Catch-up appends K/V only. The accepted front always rewrites
// every live injection row before the attention/MLP tail consumes it.
struct MtpSlotFronts {
    int catchup, accepted;
    MtpFrontTrial mode;
    MtpSlotFronts(int c, int n, MtpFrontTrial request, bool diagnostics)
        : catchup(c), accepted(n),
          mode(c > 0 && c <= n && !diagnostics ? request : MtpFrontTrial::None) {}
    bool omit() const { return mode == MtpFrontTrial::Candidate; }
    template<class Front>
    bool record(Front front) const {
        return (!catchup || front(true, catchup, omit())) && front(false, accepted, false);
    }
};

struct MtpFrontCoverage {
    int64_t total = 0;
    unsigned seen = 0;
    void note(MtpFrontTrial mode, int rows) {
        if (rows < 0 || unsigned(mode) >= 32u) return;
        total += rows;
        seen |= 1u << unsigned(mode);
    }
    MtpFrontTrial complete() const {
        return seen == (1u << unsigned(MtpFrontTrial::Reference)) ? MtpFrontTrial::Reference :
               seen == (1u << unsigned(MtpFrontTrial::Candidate)) ? MtpFrontTrial::Candidate : MtpFrontTrial::None;
    }
};

inline constexpr bool mtp_qkv_shape(int rows, int width, int kv, int q, int kt, int vt, int qt) {
    return rows == 1 && width == 2048 && kv == 512 && q == 8192 && kt == 8 && vt == 8 && qt == 8;
}
inline constexpr bool mtp_qkv_ready(unsigned mask) { return (mask & 4u) != 0; }
template <class Project>
void mtp_unfused_projections(unsigned mask, int count, Project project) {
    for (int i = 0; i < count && i < 32; ++i)
        if (!(mask & (1u << i))) project(i);
}

// A prefill group contains no neural continuation. Reuse the existing
// serial Wave32 producer with steps=1: write exactly rows front records
// and no tail records. E-4 concatenates [base, 1, ids...] for each group;
// the mapped path stages the same fields in its two existing buffers.
struct MtpPrefillPacket {
    int chunk;
    constexpr int64_t words(int64_t n) const {
        return chunk < 2 || chunk > 8 || n < 0 || n > INT32_MAX ? -1 : n + 2 * ((n+chunk-1)/chunk);
    }
    constexpr int64_t offset(int64_t first) const {
        return (chunk < 2 || chunk > 8 || first < 0) ? -1 : (first + 2 * (first / chunk));
    }
    static void stage(int32_t* base, int32_t* ids, const int32_t* src, int rows, int32_t cell) {
        base[0] = cell;
        base[1] = 1;
        std::copy_n(src, rows, ids);
    }
    void encode(int32_t* dst, const int32_t* src, int64_t n, int64_t cell) const {
        if (!dst || (!src && n > 0) || chunk < 2 || chunk > 8 || n < 0 || cell < 0 || cell > INT32_MAX - n) return;
        for (int64_t i=0; i<n; i+=chunk) {
            const int count = (int)std::min<int64_t>(chunk,n-i);
            stage(dst, dst+2, src+i, count, (int32_t)(cell+i));
            dst += 2 + count;
        }
    }
};

// The old prefill loop skipped only whole groups whose end was <= floor.
// Keep that partition (including a partial group crossing the floor) so
// the projection shapes and all K/V bytes actually consumed stay the same.
// Callers validate cell0 >= 0 and n > 0 before forming any cell positions.
inline constexpr int64_t mtp_first_live_chunk(int64_t n, int64_t cell0, int64_t floor, int chunk) {
    if (chunk <= 0 || floor <= cell0) return 0;
    const int64_t dead = floor - cell0;
    return dead >= n ? n : dead / chunk * chunk;
}

// An ordinary serial tail or a slot batch can use the routed experts'
// read-only Q8_1 input after they run. Do not claim an HC-produced image
// (already reused), a side branch starting before quantization, or S2.
inline bool mtp_reuse_routed_q81(const char* flag, bool native, bool hc_ready, bool early_branch) {
    return native && !hc_ready && !early_branch && flag && flag[0] == '1' && !flag[1];
}

inline MtpFrontTrial mtp_shared_q81_mode(const char* flag, bool native, bool hc_ready, bool early_branch,
                                        bool direct, bool supported) {
    return native && !hc_ready && !early_branch && !direct && supported
        ? mtp_front_trial(flag) : MtpFrontTrial::None;
}

// A serial draft catches up exactly [0, a]. Its graph is keyed by that
// width, so the input to the one-row attention/MLP tail is known at capture.
// Forced chains and full-window catch-up can select an interior row instead.
struct MtpRowFlow {
    bool direct;
    int rows;
    int pair_slot = -1;  // output slot of a tail using the fused publisher
    bool retain_tail = false;  // legacy front remains staged; do not copy the final residual

    bool pair_eligible(const char* flag, int steps, float min_p, bool rule, int64_t base, int64_t cap) const {
        return direct && steps == 2 && min_p == 0.f && !rule && flag && std::strcmp(flag, "1") == 0 &&
               rows >= 1 && rows <= 8 && base >= 0 && base <= INT32_MAX - rows - 1 && base + rows < cap;
    }

    // Only the first leg consumes verifier rows. The next leg reads R_[0]
    // after the first tail, and the continuation step lives at offset rows.
    template<class Record>
    bool record_pair(Record record) const {
        return record(MtpRowFlow{true, rows, 0}, 0, rows - 1) &&
               record(MtpRowFlow{true, 1, 1}, rows, rows);
    }

    static bool eligible(const char* flag, const char* arch, int wave, bool native, bool shared, bool force, bool all) {
        return flag && std::strcmp(flag, "1") == 0 && strata::kernels::gfx_arch_is(arch, "gfx1101") &&
               wave == 32 && native && !shared && !force && !all;
    }

    int front_row() const { return direct ? rows - 1 : 0; }
    // A one-row round (even coupled or forced) can only accept row zero.
    // Its front has already consumed the staged record before the tail
    // reads it. The tail's optional width rewrite cannot affect the front.
    bool needs_tail_record() const { return !direct && rows > 1; }
    int step_row(int max_t) const { return needs_tail_record() ? 2 * max_t - 1 : rows - 1; }

    // The first three entries are always token/step/position. Entry four
    // selects a dynamic row, five stages the device residual, six and seven
    // are only needed when a legacy round can select an interior row.
    const float* stage(const strata::kernels::MappedCopy (&inputs)[7], void* stream) const {
        strata::kernels::copy_from_mapped_multi(inputs, direct ? 3 : needs_tail_record() ? 7 : 5, stream);
        return static_cast<const float*>(direct ? inputs[4].src : inputs[4].dst);
    }

    // Only the hidden RMS reads this pointer, before the same stream writes
    // its new residual. No final residual is needed after the last step.
    bool keep_tail() const { return direct || retain_tail; }
    const float* next(const float* r, const float* rin) const { return keep_tail() ? r : rin; }
    bool reuse_q8(bool native, bool branch) const { return direct && native && !branch; }
};

} // namespace strata::core
