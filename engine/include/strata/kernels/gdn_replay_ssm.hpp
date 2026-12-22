// include/strata/kernels/gdn_replay_ssm.hpp - Wave AA (AA-8): ReplaySSM (arXiv:2610.13778 / vLLM #69180)
// input ring buffer + zero-copy O(1) speculative rollback for Gated DeltaNet (GDN).
//
// Strictly opt-in via STRATA_GDN_REPLAY_SSM=1 (default OFF, Delta-KLD = 0.0 when unset).
// Keeps an FP32 master checkpoint state `h0` (`S x S`) and an `L = 16`-slot ring of `(k, v, gate, beta)` inputs.
// All gates/decays stay in FP32 to guarantee Delta-KLD = 0.0 against sequential recurrence.
// - Standard decode: caches inputs and flushes `h0` periodically when the ring fills.
// - Speculative decode (`N = 1..8`): verifies a draft chain from `h0` into scratch without modifying `h0`;
//   `rollback_to(n_accepted)` rewinds the ring pointer in O(1) with zero state copies.
#ifndef STRATA_KERNELS_GDN_REPLAY_SSM_HPP
#define STRATA_KERNELS_GDN_REPLAY_SSM_HPP

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_GDN_REPLAY_HD __host__ __device__ __forceinline__
#else
#define STRATA_GDN_REPLAY_HD inline
#endif

namespace strata::kernels {

constexpr int kGdnReplayRingCapacity = 16;
constexpr int kGdnReplayMaxSpecN = 8;
constexpr int kGdnReplayStateDim = 128;

// Opt-in runtime switch: STRATA_GDN_REPLAY_SSM=1 (default OFF, Delta-KLD = 0.0 when unset).
inline bool gdn_replay_ssm_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GDN_REPLAY_SSM");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

namespace detail {

STRATA_GDN_REPLAY_HD float gdn_replay_expf(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __expf(x);
#else
    return std::exp(x);
#endif
}

STRATA_GDN_REPLAY_HD float gdn_replay_fmaf(float a, float b, float c) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

STRATA_GDN_REPLAY_HD float gdn_replay_rsqrtf(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

STRATA_GDN_REPLAY_HD bool gdn_replay_isfinite(float x) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

}  // namespace detail

/// Exact FP32 Gated DeltaNet single-step reference matching `fused_gdn.cu`:
///   g      = isfinite(exp(gate)) ? exp(gate) : 0
///   kv[c]  = sum_r S[r, c] * k[r]
///   d[c]   = (v[c] - g * kv[c]) * beta
///   S[r,c] = fma(g, S[r,c], k[r] * d[c])
///   o[c]   = (sum_r S[r, c] * q[r]) / sqrt(S)   (computed if q != nullptr && out_o != nullptr)
/// State layout is row-major `[row * S + col]` (`S * S` FP32 elements).
STRATA_GDN_REPLAY_HD void gdn_step_fp32_ref(float* state, const float* q, const float* k, const float* v,
                                            float gate, float beta, float* out_o,
                                            int S = kGdnReplayStateDim) noexcept {
    const float g_raw = detail::gdn_replay_expf(gate);
    const float g = detail::gdn_replay_isfinite(g_raw) ? g_raw : 0.0f;
    const float inv_sqrt_s = detail::gdn_replay_rsqrtf(static_cast<float>(S));

    for (int col = 0; col < S; ++col) {
        float kv = 0.0f;
        for (int r = 0; r < S; ++r) {
            kv = detail::gdn_replay_fmaf(state[static_cast<std::size_t>(r) * S + col], k[r], kv);
        }
        const float delta = (v[col] - g * kv) * beta;
        float o = 0.0f;
        for (int r = 0; r < S; ++r) {
            const std::size_t idx = static_cast<std::size_t>(r) * S + col;
            const float s_new = detail::gdn_replay_fmaf(g, state[idx], k[r] * delta);
            state[idx] = s_new;
            if (q != nullptr && out_o != nullptr) {
                o = detail::gdn_replay_fmaf(s_new, q[r], o);
            }
        }
        if (q != nullptr && out_o != nullptr) {
            out_o[col] = o * inv_sqrt_s;
        }
    }
}

/// One cached GDN input record in the ReplaySSM ring buffer (all FP32 for Delta-KLD = 0.0).
template <int S = kGdnReplayStateDim>
struct GdnReplaySlot {
    float k[S];
    float v[S];
    float gate;  // FP32 log-decay gate
    float beta;  // FP32 delta-rule step size
};

/// ReplaySSM input ring buffer (`L = 16` slots) + FP32 master checkpoint `h0` (`S x S`).
/// Supports both host unit-testing and device-side usage (no dynamic allocation).
template <int S = kGdnReplayStateDim, int L = kGdnReplayRingCapacity>
struct GdnReplayRing {
    static_assert(S > 0, "GdnReplayRing state dimension S must be positive");
    static_assert(L >= kGdnReplayMaxSpecN, "GdnReplayRing capacity L must hold at least kGdnReplayMaxSpecN tokens");

    float* h0 = nullptr;         // Caller-owned FP32 master checkpoint [S * S]
    GdnReplaySlot<S> slots[L];   // Circular buffer of recent (k, v, gate, beta) inputs
    int head = 0;                // Index of oldest unflushed committed slot
    int committed = 0;           // Number of accepted tokens currently buffered [0..L]
    int spec_len = 0;            // Number of speculative tokens staged past `committed` [0..L-committed]
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    ::strata::gfx1101::ext_wave3::ReplaySsmRingMeta<static_cast<uint32_t>(L)> replay_meta{};
    uint64_t next_step_id = 0ULL;
#endif

    STRATA_GDN_REPLAY_HD void init(float* checkpoint_h0, bool zero_h0 = false) noexcept {
        h0 = checkpoint_h0;
        head = 0;
        committed = 0;
        spec_len = 0;
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        replay_meta = {};
        next_step_id = 0ULL;
#endif
        if (zero_h0 && h0 != nullptr) {
            const int total = S * S;
            for (int i = 0; i < total; ++i) h0[i] = 0.0f;
        }
    }

    STRATA_GDN_REPLAY_HD int size() const noexcept { return committed; }
    STRATA_GDN_REPLAY_HD int capacity() const noexcept { return L; }
    STRATA_GDN_REPLAY_HD int available() const noexcept { return L - committed; }
    STRATA_GDN_REPLAY_HD bool is_full() const noexcept { return committed >= L; }
    STRATA_GDN_REPLAY_HD int staged_spec() const noexcept { return spec_len; }

    /// Fold `n_flush` (default: all `committed`) oldest committed ring entries into FP32 master checkpoint `h0`.
    /// Speculative entries are never folded into `h0`.
    STRATA_GDN_REPLAY_HD void flush_checkpoint(int n_flush = -1) noexcept {
        if (h0 == nullptr || committed <= 0) {
            spec_len = 0;
            return;
        }
        int count = (n_flush < 0 || n_flush > committed) ? committed : n_flush;
        for (int i = 0; i < count; ++i) {
            const GdnReplaySlot<S>& sl = slots[(head + i) % L];
            gdn_step_fp32_ref(h0, nullptr, sl.k, sl.v, sl.gate, sl.beta, nullptr, S);
        }
        head = (head + count) % L;
        committed -= count;
        spec_len = 0;
    }

    /// Append one accepted token's `(k, v, gate, beta)` to the ring. Flushes `h0` automatically if full.
    STRATA_GDN_REPLAY_HD bool push_accepted(const float* k, const float* v, float gate, float beta) noexcept {
        if (h0 == nullptr || k == nullptr || v == nullptr) return false;
        if (committed >= L) {
            flush_checkpoint();
        }
        GdnReplaySlot<S>& dst = slots[(head + committed) % L];
        for (int i = 0; i < S; ++i) {
            dst.k[i] = k[i];
            dst.v[i] = v[i];
        }
        dst.gate = gate;
        dst.beta = beta;
        ++committed;
        spec_len = 0;
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        replay_meta.record(++next_step_id, static_cast<uint32_t>(committed));
#endif
        return true;
    }

    /// Reconstruct the current committed state (`h0` + `committed` ring slots) into `dst_state` (`S * S`).
    /// Does not modify `h0` or ring cursors.
    STRATA_GDN_REPLAY_HD bool materialize_state(float* dst_state) const noexcept {
        if (h0 == nullptr || dst_state == nullptr) return false;
        const int total = S * S;
        for (int i = 0; i < total; ++i) dst_state[i] = h0[i];
        for (int i = 0; i < committed; ++i) {
            const GdnReplaySlot<S>& sl = slots[(head + i) % L];
            gdn_step_fp32_ref(dst_state, nullptr, sl.k, sl.v, sl.gate, sl.beta, nullptr, S);
        }
        return true;
    }

    /// Verify a speculative draft chain of `n_spec` (`1..8`) tokens starting from FP32 checkpoint `h0` + committed ring.
    /// - Never overwrites `h0` with speculative updates (flushes only already-committed entries if ring capacity needs room).
    /// - Stages the `n_spec` speculative inputs into the ring tail so `rollback_to(n_accepted)` is O(1) with zero copies.
    /// - Writes `n_spec` readout vectors (`[n_spec, S]`) into `out_o_chain` using caller-provided `scratch_state` (`S * S`).
    STRATA_GDN_REPLAY_HD bool verify_spec_chain(int n_spec, const float* q_chain, const float* k_chain,
                                                const float* v_chain, const float* gate_chain,
                                                const float* beta_chain, float* out_o_chain,
                                                float* scratch_state) noexcept {
        if (h0 == nullptr || scratch_state == nullptr || q_chain == nullptr || k_chain == nullptr ||
            v_chain == nullptr || gate_chain == nullptr || beta_chain == nullptr || out_o_chain == nullptr) {
            return false;
        }
        if (n_spec < 1 || n_spec > kGdnReplayMaxSpecN || n_spec > L) {
            return false;
        }
        // Flush only committed slots if needed so the ring can stage all `n_spec` draft inputs.
        if (committed + n_spec > L) {
            flush_checkpoint();
        }
        // Reconstruct current committed state into scratch_state without touching h0.
        if (!materialize_state(scratch_state)) return false;

        for (int t = 0; t < n_spec; ++t) {
            const float* qt = q_chain + static_cast<std::size_t>(t) * S;
            const float* kt = k_chain + static_cast<std::size_t>(t) * S;
            const float* vt = v_chain + static_cast<std::size_t>(t) * S;
            const float gt = gate_chain[t];
            const float bt = beta_chain[t];
            float* ot = out_o_chain + static_cast<std::size_t>(t) * S;

            GdnReplaySlot<S>& dst = slots[(head + committed + t) % L];
            for (int i = 0; i < S; ++i) {
                dst.k[i] = kt[i];
                dst.v[i] = vt[i];
            }
            dst.gate = gt;
            dst.beta = bt;

            gdn_step_fp32_ref(scratch_state, qt, kt, vt, gt, bt, ot, S);
        }
        spec_len = n_spec;
        return true;
    }

    /// O(1) speculative commit/rollback: keeps the first `n_accepted` staged speculative tokens
    /// and discards the remaining `spec_len - n_accepted` rejected tokens via pointer rewind only
    /// (zero state copies, zero writes to `h0`). Returns the clamped accepted count.
    STRATA_GDN_REPLAY_HD int rollback_to(int n_accepted) noexcept {
        if (n_accepted < 0) n_accepted = 0;
        if (n_accepted > spec_len) n_accepted = spec_len;
        committed += n_accepted;
        spec_len = 0;
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        for (int a = 0; a < n_accepted; ++a) {
            replay_meta.record(++next_step_id, static_cast<uint32_t>(committed));
        }
#endif
        return n_accepted;
    }
};

}  // namespace strata::kernels

#endif  // STRATA_KERNELS_GDN_REPLAY_SSM_HPP
