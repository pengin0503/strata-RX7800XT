#pragma once

// Opt-in Swift decode GDN + QSA Wave32 DPP header for RX 7800 XT (gfx1101).
// Session 11 Part 16 — Track 5 (Swift & Glimmer ONLY).
//
// Gated strictly behind STRATA_SWIFT_DEC_GDN_QSA_W2=0|1 (default 0 / OFF).
// Constraints:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc / device allocation (HIP-Graph capture safe)
//   - SCR = 0 B, LDS = 0 B (pure Wave32 DPP register reductions)
//
// Two primitives:
//   1. gdn_decode_t26_vec4_state_kernel:
//        1 Wave32 (32 threads) owns 1 column-quad (4 contiguous FP32 columns) of 1 head.
//        Each lane holds 4 rows (r = lane + {0, 32, 64, 96}) x 4 cols = 16 FP32 VGPRs
//        (4 x float4). Loads S ONCE from HBM as 128-bit float4, runs all T=1..6 speculative
//        recurrence steps in registers using Wave32 DPP sum reductions (0 B LDS, 0 barriers),
//        and writes S back ONCE (when write_state != 0), cutting state HBM traffic up to T x.
//   2. qsa_decode_dpp_reduce_w32:
//        Wave32 DPP (__shfl_xor / v_permlanex16_b32 via strata::core::wave32_shfl_xor_f32)
//        associative online-softmax partial merge for (m, l, acc) tuples (0 B LDS, 0 WG barriers
//        for single-wave heads). Safe against -inf / -FLT_MAX masked slots and large logit offsets.

#include "../kernels/hip/rdna3_gfx1101_common.hpp"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "strata/core/hip_wave32_primitives.cuh"
#endif

namespace strata::q4lite::swift_dec_w2 {

inline constexpr int kGdnHeadDim = 128;
inline constexpr int kWave32 = 32;
inline constexpr int kGdnRowsPerLane = kGdnHeadDim / kWave32;  // 4 rows/lane -> 4 x float4 = 16 VGPRs
inline constexpr int kGdnMaxSpecT = 6;
inline constexpr float kNegInfSentinel = -FLT_MAX;

// ---------------------------------------------------------------------------
// Opt-in runtime env gate (default 0 / OFF)
// ---------------------------------------------------------------------------
inline bool swift_dec_gdn_qsa_w2_enabled() {
    return strata::rdna3::env_enabled("STRATA_SWIFT_DEC_GDN_QSA_W2", false);
}

// ---------------------------------------------------------------------------
// Associative online-softmax tuple (m, l, acc) helpers (host + device)
// ---------------------------------------------------------------------------
struct OnlineSoftmaxPartial {
    float m;    // running max logit (-inf / -FLT_MAX when empty/masked)
    float l;    // sum of exp(score - m)
    float acc;  // unnormalized weighted sum sum(exp(score - m) * v)
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
bool is_masked_max(float m) {
    return !(m > kNegInfSentinel) || !std::isfinite(m);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float safe_exp_sub(float x, float m) {
    if (is_masked_max(x) || is_masked_max(m)) return 0.0f;
    const float d = x - m;
    // Clamp extremely negative differences to avoid subnormals/underflow noise.
    return (d < -88.0f) ? 0.0f : std::exp(d);
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
OnlineSoftmaxPartial online_softmax_merge_pair(OnlineSoftmaxPartial a, OnlineSoftmaxPartial b) {
    const bool a_masked = is_masked_max(a.m) || !(a.l > 0.0f) || !std::isfinite(a.l);
    const bool b_masked = is_masked_max(b.m) || !(b.l > 0.0f) || !std::isfinite(b.l);
    if (a_masked && b_masked) return OnlineSoftmaxPartial{kNegInfSentinel, 0.0f, 0.0f};
    if (a_masked) return b;
    if (b_masked) return a;
    const float m_new = (a.m >= b.m) ? a.m : b.m;
    const float wa = safe_exp_sub(a.m, m_new);
    const float wb = safe_exp_sub(b.m, m_new);
    return OnlineSoftmaxPartial{
        m_new,
        a.l * wa + b.l * wb,
        a.acc * wa + b.acc * wb,
    };
}

#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
float online_softmax_finalize(OnlineSoftmaxPartial p) {
    if (is_masked_max(p.m) || !(p.l > 0.0f) || !std::isfinite(p.l)) return 0.0f;
    return p.acc / p.l;
}

// ---------------------------------------------------------------------------
// Host reference implementations (mirroring Wave32 DPP butterfly order)
// ---------------------------------------------------------------------------

// Simulates Wave32 DPP descending butterfly reduction (16 -> 8 -> 4 -> 2 -> 1)
// for a 32-lane online-softmax partial tuple with 0 B LDS and 0 WG barriers.
inline OnlineSoftmaxPartial qsa_decode_dpp_reduce_w32_host(const OnlineSoftmaxPartial lanes[kWave32]) {
    OnlineSoftmaxPartial cur[kWave32];
    for (int i = 0; i < kWave32; ++i) cur[i] = lanes[i];
    for (int offset = 16; offset >= 1; offset >>= 1) {
        OnlineSoftmaxPartial next[kWave32];
        for (int i = 0; i < kWave32; ++i) {
            next[i] = online_softmax_merge_pair(cur[i], cur[i ^ offset]);
        }
        for (int i = 0; i < kWave32; ++i) cur[i] = next[i];
    }
    return cur[0];
}

// Multi-lane (vec4) online-softmax Wave32 DPP merge over K values (e.g. head dim 256).
inline void qsa_decode_dpp_reduce_w32_vec_host(
    const float m_lanes[kWave32],
    const float l_lanes[kWave32],
    const float* acc_lanes,  // [32, vec_dim]
    int vec_dim,
    float* out_acc_norm,     // [vec_dim] normalized output
    float* out_m = nullptr,
    float* out_l = nullptr) {
    float cur_m[kWave32];
    float cur_l[kWave32];
    for (int i = 0; i < kWave32; ++i) {
        cur_m[i] = m_lanes[i];
        cur_l[i] = l_lanes[i];
    }
    // Phase 1: Wave32 DPP max reduction (16 -> 8 -> 4 -> 2 -> 1).
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float next_m[kWave32];
        for (int i = 0; i < kWave32; ++i) {
            const float a = cur_m[i];
            const float b = cur_m[i ^ offset];
            const bool am = is_masked_max(a) || !(cur_l[i] > 0.0f);
            const bool bm = is_masked_max(b) || !(cur_l[i ^ offset] > 0.0f);
            if (am && bm) next_m[i] = kNegInfSentinel;
            else if (am) next_m[i] = b;
            else if (bm) next_m[i] = a;
            else next_m[i] = (a >= b) ? a : b;
        }
        for (int i = 0; i < kWave32; ++i) cur_m[i] = next_m[i];
    }
    const float m_global = cur_m[0];
    float w_lane[kWave32];
    float l_sum = 0.0f;
    for (int i = 0; i < kWave32; ++i) {
        const bool masked = is_masked_max(m_lanes[i]) || !(l_lanes[i] > 0.0f) || !std::isfinite(l_lanes[i]);
        w_lane[i] = masked ? 0.0f : safe_exp_sub(m_lanes[i], m_global);
        cur_l[i] = masked ? 0.0f : (l_lanes[i] * w_lane[i]);
    }
    for (int offset = 16; offset >= 1; offset >>= 1) {
        float next_l[kWave32];
        for (int i = 0; i < kWave32; ++i) next_l[i] = cur_l[i] + cur_l[i ^ offset];
        for (int i = 0; i < kWave32; ++i) cur_l[i] = next_l[i];
    }
    l_sum = cur_l[0];
    const bool ok = !is_masked_max(m_global) && (l_sum > 0.0f) && std::isfinite(l_sum);
    if (out_m) *out_m = ok ? m_global : kNegInfSentinel;
    if (out_l) *out_l = ok ? l_sum : 0.0f;
    for (int d = 0; d < vec_dim; ++d) {
        float lane_v[kWave32];
        for (int i = 0; i < kWave32; ++i) {
            lane_v[i] = (w_lane[i] == 0.0f) ? 0.0f : (acc_lanes[i * vec_dim + d] * w_lane[i]);
        }
        for (int offset = 16; offset >= 1; offset >>= 1) {
            float next_v[kWave32];
            for (int i = 0; i < kWave32; ++i) next_v[i] = lane_v[i] + lane_v[i ^ offset];
            for (int i = 0; i < kWave32; ++i) lane_v[i] = next_v[i];
        }
        out_acc_norm[d] = ok ? (lane_v[0] / l_sum) : 0.0f;
    }
}

// Host model of gdn_decode_t26_vec4_state_kernel (exact float4 register state recurrence).
// State layout matches strata::q4lite / verify_kernels_gdn.cuh:
//   state[((r * h_v) + head) * S + col], where S = 128.
// Reads state ONCE into per-lane float4[4] registers across all T tokens, writes back ONCE
// when write_state is true. Returns number of simulated HBM state loads/stores per element.
inline void gdn_decode_t26_vec4_state_host(
    float* state,        // [S, h_v, S]
    const float* hbuf,   // [T, C] where q=[0,hk*S), k=[hk*S,2*hk*S), v=[2*hk*S,2*hk*S+hv*S)
    int C,
    const float* gate,   // [T, h_v]
    const float* beta,   // [T, h_v]
    float* out_oc,       // [T, h_v, S] unnormalized output * rsqrt(S)
    int h_k,
    int h_v,
    int T,
    bool grouped,
    bool write_state,
    int* out_state_reads_per_head = nullptr,
    int* out_state_writes_per_head = nullptr) {
    constexpr int S = kGdnHeadDim;
    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(S));
    const int qk = S * h_k;
    int reads = 0;
    int writes = 0;

    for (int head = 0; head < h_v; ++head) {
        const int qh = grouped ? (head / (h_v / h_k)) : (head % h_k);
        // Grid X: col4 in [0, S/4) (each Wave32 owns 4 contiguous columns).
        for (int col4 = 0; col4 < S / 4; ++col4) {
            const int c_base = col4 * 4;
            // Register-resident state: [lane 0..31][row_blk 0..3][4 cols].
            float s_reg[kWave32][kGdnRowsPerLane][4];
            // Single HBM load pass (coalesced float4 per lane).
            for (int lane = 0; lane < kWave32; ++lane) {
                for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
                    const int r = rb * kWave32 + lane;
                    const std::size_t off = (static_cast<std::size_t>(r) * h_v + head) * S + c_base;
                    s_reg[lane][rb][0] = state[off + 0];
                    s_reg[lane][rb][1] = state[off + 1];
                    s_reg[lane][rb][2] = state[off + 2];
                    s_reg[lane][rb][3] = state[off + 3];
                }
            }
            reads += S * 4;

            for (int t = 0; t < T; ++t) {
                const float* ht = hbuf + static_cast<std::size_t>(t) * C;
                const float* q_ptr = ht + qh * S;
                const float* k_ptr = ht + qk + qh * S;
                const float* v_ptr = ht + 2 * qk + head * S + c_base;
                const float g = std::exp(gate[t * h_v + head]);
                const float bt = beta[t * h_v + head];

                float kv_part[kWave32][4];
                for (int lane = 0; lane < kWave32; ++lane) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
                        const float kr = k_ptr[rb * kWave32 + lane];
                        a0 = std::fma(s_reg[lane][rb][0], kr, a0);
                        a1 = std::fma(s_reg[lane][rb][1], kr, a1);
                        a2 = std::fma(s_reg[lane][rb][2], kr, a2);
                        a3 = std::fma(s_reg[lane][rb][3], kr, a3);
                    }
                    kv_part[lane][0] = a0;
                    kv_part[lane][1] = a1;
                    kv_part[lane][2] = a2;
                    kv_part[lane][3] = a3;
                }
                // Wave32 DPP butterfly sum reduction (16 -> 8 -> 4 -> 2 -> 1).
                for (int offset = 16; offset >= 1; offset >>= 1) {
                    float next[kWave32][4];
                    for (int lane = 0; lane < kWave32; ++lane) {
                        for (int c = 0; c < 4; ++c) {
                            next[lane][c] = kv_part[lane][c] + kv_part[lane ^ offset][c];
                        }
                    }
                    for (int lane = 0; lane < kWave32; ++lane) {
                        for (int c = 0; c < 4; ++c) kv_part[lane][c] = next[lane][c];
                    }
                }
                float delta[4];
                for (int c = 0; c < 4; ++c) {
                    delta[c] = (v_ptr[c] - g * kv_part[0][c]) * bt;
                }

                float o_part[kWave32][4];
                for (int lane = 0; lane < kWave32; ++lane) {
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
                    for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
                        const int r = rb * kWave32 + lane;
                        const float kr = k_ptr[r];
                        const float qr = q_ptr[r];
                        s_reg[lane][rb][0] = std::fma(g, s_reg[lane][rb][0], kr * delta[0]);
                        s_reg[lane][rb][1] = std::fma(g, s_reg[lane][rb][1], kr * delta[1]);
                        s_reg[lane][rb][2] = std::fma(g, s_reg[lane][rb][2], kr * delta[2]);
                        s_reg[lane][rb][3] = std::fma(g, s_reg[lane][rb][3], kr * delta[3]);
                        o0 = std::fma(s_reg[lane][rb][0], qr, o0);
                        o1 = std::fma(s_reg[lane][rb][1], qr, o1);
                        o2 = std::fma(s_reg[lane][rb][2], qr, o2);
                        o3 = std::fma(s_reg[lane][rb][3], qr, o3);
                    }
                    o_part[lane][0] = o0;
                    o_part[lane][1] = o1;
                    o_part[lane][2] = o2;
                    o_part[lane][3] = o3;
                }
                for (int offset = 16; offset >= 1; offset >>= 1) {
                    float next[kWave32][4];
                    for (int lane = 0; lane < kWave32; ++lane) {
                        for (int c = 0; c < 4; ++c) {
                            next[lane][c] = o_part[lane][c] + o_part[lane ^ offset][c];
                        }
                    }
                    for (int lane = 0; lane < kWave32; ++lane) {
                        for (int c = 0; c < 4; ++c) o_part[lane][c] = next[lane][c];
                    }
                }
                float* oc_ptr = out_oc + (static_cast<std::size_t>(t) * h_v + head) * S + c_base;
                for (int c = 0; c < 4; ++c) {
                    oc_ptr[c] = o_part[0][c] * inv_sqrt_s;
                }
            }

            // Single HBM writeback pass (coalesced float4 per lane).
            if (write_state) {
                for (int lane = 0; lane < kWave32; ++lane) {
                    for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
                        const int r = rb * kWave32 + lane;
                        const std::size_t off = (static_cast<std::size_t>(r) * h_v + head) * S + c_base;
                        state[off + 0] = s_reg[lane][rb][0];
                        state[off + 1] = s_reg[lane][rb][1];
                        state[off + 2] = s_reg[lane][rb][2];
                        state[off + 3] = s_reg[lane][rb][3];
                    }
                }
                writes += S * 4;
            }
        }
    }
    if (out_state_reads_per_head) *out_state_reads_per_head = (h_v > 0) ? (reads / h_v) : 0;
    if (out_state_writes_per_head) *out_state_writes_per_head = (h_v > 0) ? (writes / h_v) : 0;
}

// ---------------------------------------------------------------------------
// Device kernels & Wave32 DPP primitives (gfx1101 / HIP / CUDA)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__) || defined(__HIPCC__)

// Wave32 DPP online-softmax partial merge (0 B LDS, 0 WG barriers for single-wave heads).
// Uses strata::core::wave32_shfl_xor_f32 (v_permlanex16_b32 for Offset=16, DPP row_xmask
// for Offset={1,2,4,8} on gfx11/gfx12 Wave32; __shfl_xor_sync fallback on CUDA/Wave64).
__device__ __forceinline__ OnlineSoftmaxPartial qsa_decode_dpp_reduce_w32(OnlineSoftmaxPartial p) {
#pragma unroll
    for (int step = 0; step < 5; ++step) {
        OnlineSoftmaxPartial other;
        if (step == 0) {
            other.m = strata::core::wave32_shfl_xor_f32<16>(p.m);
            other.l = strata::core::wave32_shfl_xor_f32<16>(p.l);
            other.acc = strata::core::wave32_shfl_xor_f32<16>(p.acc);
        } else if (step == 1) {
            other.m = strata::core::wave32_shfl_xor_f32<8>(p.m);
            other.l = strata::core::wave32_shfl_xor_f32<8>(p.l);
            other.acc = strata::core::wave32_shfl_xor_f32<8>(p.acc);
        } else if (step == 2) {
            other.m = strata::core::wave32_shfl_xor_f32<4>(p.m);
            other.l = strata::core::wave32_shfl_xor_f32<4>(p.l);
            other.acc = strata::core::wave32_shfl_xor_f32<4>(p.acc);
        } else if (step == 3) {
            other.m = strata::core::wave32_shfl_xor_f32<2>(p.m);
            other.l = strata::core::wave32_shfl_xor_f32<2>(p.l);
            other.acc = strata::core::wave32_shfl_xor_f32<2>(p.acc);
        } else {
            other.m = strata::core::wave32_shfl_xor_f32<1>(p.m);
            other.l = strata::core::wave32_shfl_xor_f32<1>(p.l);
            other.acc = strata::core::wave32_shfl_xor_f32<1>(p.acc);
        }
        p = online_softmax_merge_pair(p, other);
    }
    return p;
}

// Coalesced 128-bit float4 state load/store GDN decode kernel for T=2..6 speculative tokens.
//   grid  = dim3(S / 4, h_v)   (32 * 32 = 1024 Wave32 blocks at S=128, h_v=32)
//   block = dim3(32)           (1 Wave32 per block -> 0 B LDS, 0 WG barriers, SCR = 0 B)
// State S is read ONCE via global_load_b128 into 4 x float4 (16 VGPRs/lane), updated across
// all n = (n_keep ? *n_keep : T) tokens entirely in registers, and written back ONCE via
// global_store_b128 when write_state != 0.
static __global__ void __launch_bounds__(kWave32, 8)
gdn_decode_t26_vec4_state_kernel(
    float* __restrict__ state,
    const float* __restrict__ hbuf,
    int C,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ out_oc,
    int h_k,
    int h_v,
    int T,
    const int32_t* __restrict__ n_keep,
    int grouped,
    int write_state) {
    constexpr int S = kGdnHeadDim;
    const int col4 = static_cast<int>(blockIdx.x);   // 0..31
    const int head = static_cast<int>(blockIdx.y);   // 0..h_v-1
    const int lane = static_cast<int>(threadIdx.x);  // 0..31
    const int n = n_keep ? *n_keep : T;
    if (n <= 0) return;

    const int qh = grouped ? (head / (h_v / h_k)) : (head % h_k);
    const int qk = S * h_k;
    const int c_base = col4 * 4;
    const std::size_t row_stride4 = (static_cast<std::size_t>(h_v) * S) >> 2;
    float4* const st4 = reinterpret_cast<float4*>(state) + (static_cast<std::size_t>(head) * S + c_base) / 4;

    // Single coalesced 128-bit HBM state load across all T tokens.
    float4 s[kGdnRowsPerLane];
#pragma unroll
    for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
        const int r = rb * kWave32 + lane;
        s[rb] = st4[static_cast<std::size_t>(r) * row_stride4];
    }

    const float inv_sqrt_s = rsqrtf(static_cast<float>(S));
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + static_cast<std::size_t>(t) * C;
        const float* q_ptr = ht + qh * S;
        const float* k_ptr = ht + qk + qh * S;
        const float4 vv = *reinterpret_cast<const float4*>(ht + 2 * qk + head * S + c_base);
        const float g_in = gate[t * h_v + head];
        const float g = isfinite(g_in) ? __expf(fminf(fmaxf(g_in, -80.0f), 0.0f)) : 0.0f;
        const float bt = beta[t * h_v + head];

        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        float kr_cache[kGdnRowsPerLane];
#pragma unroll
        for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
            const int r = rb * kWave32 + lane;
            const float kr = k_ptr[r];
            kr_cache[rb] = kr;
            kv0 = fmaf(s[rb].x, kr, kv0);
            kv1 = fmaf(s[rb].y, kr, kv1);
            kv2 = fmaf(s[rb].z, kr, kv2);
            kv3 = fmaf(s[rb].w, kr, kv3);
        }
        kv0 = strata::core::wave32_reduce_sum_f32(kv0);
        kv1 = strata::core::wave32_reduce_sum_f32(kv1);
        kv2 = strata::core::wave32_reduce_sum_f32(kv2);
        kv3 = strata::core::wave32_reduce_sum_f32(kv3);

        const float d0 = (vv.x - g * kv0) * bt;
        const float d1 = (vv.y - g * kv1) * bt;
        const float d2 = (vv.z - g * kv2) * bt;
        const float d3 = (vv.w - g * kv3) * bt;

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
            const int r = rb * kWave32 + lane;
            const float kr = kr_cache[rb];
            const float qr = q_ptr[r];
            s[rb].x = fmaf(g, s[rb].x, kr * d0);
            s[rb].y = fmaf(g, s[rb].y, kr * d1);
            s[rb].z = fmaf(g, s[rb].z, kr * d2);
            s[rb].w = fmaf(g, s[rb].w, kr * d3);
            o0 = fmaf(s[rb].x, qr, o0);
            o1 = fmaf(s[rb].y, qr, o1);
            o2 = fmaf(s[rb].z, qr, o2);
            o3 = fmaf(s[rb].w, qr, o3);
        }
        o0 = strata::core::wave32_reduce_sum_f32(o0);
        o1 = strata::core::wave32_reduce_sum_f32(o1);
        o2 = strata::core::wave32_reduce_sum_f32(o2);
        o3 = strata::core::wave32_reduce_sum_f32(o3);

        if (lane == 0) {
            float4* oc4 = reinterpret_cast<float4*>(out_oc + (static_cast<std::size_t>(t) * h_v + head) * S + c_base);
            *oc4 = make_float4(o0 * inv_sqrt_s, o1 * inv_sqrt_s, o2 * inv_sqrt_s, o3 * inv_sqrt_s);
        }
    }

    // Single coalesced 128-bit HBM state writeback across all T tokens.
    if (write_state) {
#pragma unroll
        for (int rb = 0; rb < kGdnRowsPerLane; ++rb) {
            const int r = rb * kWave32 + lane;
            st4[static_cast<std::size_t>(r) * row_stride4] = s[rb];
        }
    }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace strata::q4lite::swift_dec_w2
