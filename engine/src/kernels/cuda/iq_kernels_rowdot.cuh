// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: row_dot sub-warp & MMVQ kernels).
namespace {

// Exclusive RX 7800 XT (gfx1101, Wave32) DPP in-register XOR shuffle/reduction helpers.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "iq_kernels_rowdot.cuh requires Wave32 (gfx1101)");
#endif


template<int O>
__device__ __forceinline__ float iq_shfl_xor_f32(float v) {
    // Safe Wave32 butterfly XOR: permlanex16 (O==16) + GFX11/12 DPP (old=0, bound_ctrl=true),
    // ds_swizzle on RDNA1/2, __shfl_xor on Wave64, __shfl_xor_sync on CUDA.
    // Exact for both sum reductions and non-negative fabsf() max reductions.
    return ::strata::core::wave32_shfl_xor_f32_sum<O>(v);
}
template<int START_OFF>
__device__ __forceinline__ float iq_dpp_sum_f32(float v) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__)
    const unsigned lane = threadIdx.x & 31u;
    const unsigned mask = START_OFF >= 16 ? 0xffffffffu
                        : START_OFF >= 8  ? (0x0000ffffu << (lane & 16u))
                                          : (0x000000ffu << (lane & 24u));
    if constexpr (START_OFF >= 16) v += __shfl_xor_sync(mask, v, 16, 32);
    if constexpr (START_OFF >= 8)  v += __shfl_xor_sync(mask, v, 8, 32);
    if constexpr (START_OFF >= 4)  v += __shfl_xor_sync(mask, v, 4, 32);
    if constexpr (START_OFF >= 2)  v += __shfl_xor_sync(mask, v, 2, 32);
    if constexpr (START_OFF >= 1)  v += __shfl_xor_sync(mask, v, 1, 32);
    return v;
#else
    if constexpr (START_OFF >= 16) v += iq_shfl_xor_f32<16>(v);
    if constexpr (START_OFF >= 8)  v += iq_shfl_xor_f32<8>(v);
    if constexpr (START_OFF >= 4)  v += iq_shfl_xor_f32<4>(v);
    if constexpr (START_OFF >= 2)  v += iq_shfl_xor_f32<2>(v);
    if constexpr (START_OFF >= 1)  v += iq_shfl_xor_f32<1>(v);
    return v;
#endif
}
template<int START_OFF>
__device__ __forceinline__ float iq_dpp_max_f32(float v) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDACC__)
    const unsigned lane = threadIdx.x & 31u;
    const unsigned mask = START_OFF >= 16 ? 0xffffffffu
                        : START_OFF >= 8  ? (0x0000ffffu << (lane & 16u))
                                          : (0x000000ffu << (lane & 24u));
    if constexpr (START_OFF >= 16) v = fmaxf(v, __shfl_xor_sync(mask, v, 16, 32));
    if constexpr (START_OFF >= 8)  v = fmaxf(v, __shfl_xor_sync(mask, v, 8, 32));
    if constexpr (START_OFF >= 4)  v = fmaxf(v, __shfl_xor_sync(mask, v, 4, 32));
    if constexpr (START_OFF >= 2)  v = fmaxf(v, __shfl_xor_sync(mask, v, 2, 32));
    if constexpr (START_OFF >= 1)  v = fmaxf(v, __shfl_xor_sync(mask, v, 1, 32));
    return v;
#else
    if constexpr (START_OFF >= 16) v = fmaxf(v, iq_shfl_xor_f32<16>(v));
    if constexpr (START_OFF >= 8)  v = fmaxf(v, iq_shfl_xor_f32<8>(v));
    if constexpr (START_OFF >= 4)  v = fmaxf(v, iq_shfl_xor_f32<4>(v));
    if constexpr (START_OFF >= 2)  v = fmaxf(v, iq_shfl_xor_f32<2>(v));
    if constexpr (START_OFF >= 1)  v = fmaxf(v, iq_shfl_xor_f32<1>(v));
    return v;
#endif
}
template<int O>
__device__ __forceinline__ uint32_t iq_shfl_xor_u32(uint32_t v) {
#if STRATA_HIP_DEVICE_WAVE32
    if constexpr (O == 16) {
        // Wave s11p39: Match old=0, bound_ctrl=true contract used for O in {1,2,4,8}.
        return (uint32_t) __builtin_amdgcn_permlanex16(0, (int) v, 0x76543210u, 0xfedcba98u, false, true);
    } else if constexpr (O == 1 || O == 2 || O == 4 || O == 8) {
#if STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12
        return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, 0x160 | O, 0xF, 0xF, true);
#else
        return (uint32_t) __builtin_amdgcn_ds_swizzle((int) v, ::strata::core::kWave32DsSwizzleXorPattern<O>);
#endif
    } else {
        return (uint32_t) __shfl_xor((int) v, O, 32);
    }
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return (uint32_t) __shfl_xor((int) v, O, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}
template<int O>
__device__ __forceinline__ uint64_t iq_dpp_sum_u64_step(uint64_t h) {
    const uint32_t lo = iq_shfl_xor_u32<O>((uint32_t) h);
    const uint32_t hi = iq_shfl_xor_u32<O>((uint32_t) (h >> 32));
    return h + (((uint64_t) hi << 32) | (uint64_t) lo);
}
__device__ __forceinline__ uint64_t iq_dpp_sum_u64(uint64_t h) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
    h = iq_dpp_sum_u64_step<16>(h);
    h = iq_dpp_sum_u64_step<8>(h);
    h = iq_dpp_sum_u64_step<4>(h);
    h = iq_dpp_sum_u64_step<2>(h);
    h = iq_dpp_sum_u64_step<1>(h);
    return h;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    return h;
#endif
}

// Lock-free atomic per-device property cache (replaces repeated GetDeviceProperties / DeviceGetAttribute queries).
struct IqDevProps {
    std::atomic<int> state{0};  // 0 = uninit, 1 = populating, 2 = valid, 3 = failed
    int major = 0;
    int minor = 0;
#if defined(__HIPCC__)
    char gcn_arch[64] = {};
#else
    size_t smem_sm = 0;
    size_t smem_reserved = 0;
#endif
};
const IqDevProps* iq_dev_props(int dev) noexcept {
    if (dev < 0 || dev >= 64) return nullptr;
    static IqDevProps cache[64];
    IqDevProps& e = cache[dev];
    int st = e.state.load(std::memory_order_acquire);
    if (st == 2) return &e;
    if (st == 3) return nullptr;
    int expected = 0;
    if (e.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        bool ok = true;
#if defined(__HIPCC__)
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            e.major = p.major;
            e.minor = p.minor;
            std::snprintf(e.gcn_arch, sizeof(e.gcn_arch), "%s", p.gcnArchName);
        } else {
            (void) cudaGetLastError();
            ok = false;
        }
#else
        int maj = 0, mnr = 0, sm = 0, res = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            e.major = maj;
            e.minor = mnr;
            if (cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess && sm > 0)
                e.smem_sm = (size_t) sm;
            else
                (void) cudaGetLastError();
            if (cudaDeviceGetAttribute(&res, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess && res > 0)
                e.smem_reserved = (size_t) res;
            else
                (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
            ok = false;
        }
#endif
        e.state.store(ok ? 2 : 3, std::memory_order_release);
        return ok ? &e : nullptr;
    }
    while ((st = e.state.load(std::memory_order_acquire)) == 1) {}
    return st == 2 ? &e : nullptr;
}

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                              int nb, int lane, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) s[c] = warp_sum(s[c]);
}

// 8-lane sub-warp row dot for K = nb * ipb == 40 (TD == 20, IQ4_NL with n_ff == 640):
// 4 rows per warp (32 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_40_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = t; k < 40; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s16 = 0.0f;
                s16 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], s16);
            }
        }
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    {
        const int k = t + 24, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                float s24 = 0.0f;
                s24 += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
                s[c] = __fadd_rn(s[c], __fadd_rn(s8[c], s24));
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = iq_dpp_sum_f32<4>(s[c]);
        }
    }
}

// 8-lane sub-warp row dot for K = nb * ipb == 20 (TD == 40, NVFP4 with n_ff == 640): 4 rows per warp (32 rows per
// 256-thread block).  Bitwise row_dot_multi's tree: warp_sum adds lane i + 16 (terms k and k + 16; lanes 20-31 hold
// +0) then i + 8, then 4, 2, 1 - so lane t here takes k = t (+ k = t + 16 for t < 4, else + 0) and k = t + 8 (+ 0).
template<int TY, int NC, bool EXACT_N = false>
__device__ __forceinline__ void row_dot_20_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s8[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s8[c] = 0.0f;
    {
        const int k = t + 8, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s8[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(s[c], s16[c]), __fadd_rn(s8[c], 0.0f));
            s[c] = iq_dpp_sum_f32<4>(s[c]);
        }
    }
}

// 16-lane sub-warp row dot for K = nb * ipb == 20 (TD == 42, Q2_0, and TD == 40, NVFP4, with n_ff == 640):
// 2 rows per warp (16 rows per 256-thread block), bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false>
__device__ __forceinline__ void row_dot_20_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s[c], s16[c]);
            s[c] = iq_dpp_sum_f32<8>(s[c]);
        }
    }
}

// 16-lane sub-warp row dot for K = nb * ipb == 80 (all kSplit gate/up formats with n_embd == 2560):
// 2 rows per warp (16 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot_80_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = t; k < 80; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s[c], s16[c]);
            s[c] = iq_dpp_sum_f32<8>(s[c]);
        }
    }
}

// 8-lane sub-warp row dot for K = nb * ipb == 160 (the APR trellis gate/up types at n_embd 2560): 4 rows per warp (32 per
// 256-thread block).  Bitwise row_dot_multi's tree: its lane L sums the calls k = L, L + 32, ... L + 128 in that order, then
// warp_sum adds lane + 16, then + 8, then 4, 2, 1.  Here lane t of 8 keeps the four sums of the lanes t, t + 8, t + 16 and
// t + 24 (v = 0..3) and adds them (v0 + v2) + (v1 + v3), which is what the first two steps give; 3 steps follow.  A trellis
// block is 8 lanes, so lane t always takes lane t of block v + 4 j: its bit offsets are the same for all 20 calls.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_160_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    static_assert(F::ipb == 8 && F::step == 4, "one trellis block is 8 lanes of 4 steps");
    float p[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) p[v][c] = 0.0f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kbx = v + 4 * j, iqs = F::step * t;
            const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) p[v][c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(p[0][c], p[2][c]), __fadd_rn(p[1][c], p[3][c]));
            s[c] = iq_dpp_sum_f32<4>(s[c]);
        }
    }
}

// R29: Planar 16B-aligned SoA view of staged block_q8_1 activations (zero extra LDS bytes: 16 + 16 + 4 = 36 B/block).
// Enables 2 x ds_load_b128 (int4) + pre-converted float d8 instead of 8 x ds_load_b32 + __low2float.
struct Q8_1Planar {
    const int4* __restrict__ qs0;
    const int4* __restrict__ qs1;
    const float* __restrict__ d8;
};

__device__ __forceinline__ float iq_load_planar_u(const Q8_1Planar& x, int idx, int (&u)[8]) {
    const int4 v0 = x.qs0[idx];
    const int4 v1 = x.qs1[idx];
    u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
    u[4] = v1.x; u[5] = v1.y; u[6] = v1.z; u[7] = v1.w;
    return x.d8[idx];
}

template<int TY>
__device__ __forceinline__ float iq_apply_planar(const typename Split<TY>::W& w, const Q8_1Planar& x, int idx) {
    int u[8];
    const float d8 = iq_load_planar_u(x, idx, u);
    return Split<TY>::apply_u(w, u, d8);
}

// 147-verify: row_dot_80_sub16 for two rows (a gate row and its up row) at once, both rows' weight loads of a step issued
// before either is applied; each row's sums are row_dot_80_sub16's, in its order (the same bits).
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot2_80_sub16(const uint8_t* ra, const uint8_t* rb, const block_q8_1* x, const int (&off)[NC],
                                                  int n, int t, float (&sa)[NC], float (&sb)[NC],
                                                  const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) { sa[c] = 0.0f; sb[c] = 0.0f; }
    for (int k = t; k < 80; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                const block_q8_1* xk = x + off[c] + kbx * (F::qk / 32);
                if constexpr (kHasApplyU<TY>) {
                    const block_q8_1& xb = xk[iqs / 2];
                    int u[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) u[j] = get_int_b4(xb.qs, j);
                    const float d8 = __low2float(xb.ds);
                    sa[c] += S::apply_u(wa, u, d8);
                    sb[c] += S::apply_u(wb, u, d8);
                } else {
                    sa[c] += S::apply(wa, xk, iqs);
                    sb[c] += S::apply(wb, xk, iqs);
                }
            }
    }
    float a16[NC], b16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { a16[c] = 0.0f; b16[c] = 0.0f; }
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                const block_q8_1* xk = x + off[c] + kbx * (F::qk / 32);
                if constexpr (kHasApplyU<TY>) {
                    const block_q8_1& xb = xk[iqs / 2];
                    int u[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) u[j] = get_int_b4(xb.qs, j);
                    const float d8 = __low2float(xb.ds);
                    a16[c] += S::apply_u(wa, u, d8);
                    b16[c] += S::apply_u(wb, u, d8);
                } else {
                    a16[c] += S::apply(wa, xk, iqs);
                    b16[c] += S::apply(wb, xk, iqs);
                }
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            sa[c] = __fadd_rn(sa[c], a16[c]);
            sb[c] = __fadd_rn(sb[c], b16[c]);
            sa[c] = iq_dpp_sum_f32<8>(sa[c]);
            sb[c] = iq_dpp_sum_f32<8>(sb[c]);
        }
    }
}

// Bit-exact 16-lane sub-warp row dot for K = nb * ipb == 64 (Qwen4 n_embd 2048): lane t sums k = t, t + 32
// and k = t + 16, t + 48, then merges with __fadd_rn and 4 shuffles (matching 32-lane warp_sum bit for bit).
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot_64_sub16(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                 int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int k = t; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
#pragma unroll
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s16[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s[c], s16[c]);
            s[c] = iq_dpp_sum_f32<8>(s[c]);
        }
    }
}

// Dual-row 16-lane sub-warp row dot for K = nb * ipb == 64 (gate + up pair, bit-exact with row_dot_64_sub16).
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot2_64_sub16(const uint8_t* ra, const uint8_t* rb, const block_q8_1* x, const int (&off)[NC],
                                                  int n, int t, float (&sa)[NC], float (&sb)[NC],
                                                  const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) { sa[c] = 0.0f; sb[c] = 0.0f; }
#pragma unroll
    for (int k = t; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                const block_q8_1* xk = x + off[c] + kbx * (F::qk / 32);
                if constexpr (kHasApplyU<TY>) {
                    const block_q8_1& xb = xk[iqs / 2];
                    int u[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) u[j] = get_int_b4(xb.qs, j);
                    const float d8 = __low2float(xb.ds);
                    sa[c] += S::apply_u(wa, u, d8);
                    sb[c] += S::apply_u(wb, u, d8);
                } else {
                    sa[c] += S::apply(wa, xk, iqs);
                    sb[c] += S::apply(wb, xk, iqs);
                }
            }
    }
    float a16[NC], b16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { a16[c] = 0.0f; b16[c] = 0.0f; }
#pragma unroll
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                const block_q8_1* xk = x + off[c] + kbx * (F::qk / 32);
                if constexpr (kHasApplyU<TY>) {
                    const block_q8_1& xb = xk[iqs / 2];
                    int u[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) u[j] = get_int_b4(xb.qs, j);
                    const float d8 = __low2float(xb.ds);
                    a16[c] += S::apply_u(wa, u, d8);
                    b16[c] += S::apply_u(wb, u, d8);
                } else {
                    a16[c] += S::apply(wa, xk, iqs);
                    b16[c] += S::apply(wb, xk, iqs);
                }
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            sa[c] = __fadd_rn(sa[c], a16[c]);
            sb[c] = __fadd_rn(sb[c], b16[c]);
            sa[c] = iq_dpp_sum_f32<8>(sa[c]);
            sb[c] = iq_dpp_sum_f32<8>(sb[c]);
        }
    }
}

// Bit-exact 8-lane sub-warp row dot for K = nb * ipb == 16 (Qwen4 down n_ff 512): lane t (0..7) computes items
// t and t + 8, merges with __fadd_rn (matching warp_sum's o = 8 step where lanes 16..31 are 0.0f), then 3 shuffles.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot_16_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                                int t, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    float s0[NC], s8[NC];
    {
        const int k = t;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            s0[c] = (EXACT_N || c < n) ? __fadd_rn(0.0f, S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs)) : 0.0f;
    }
    {
        const int k = t + 8;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            s8[c] = (EXACT_N || c < n) ? __fadd_rn(0.0f, S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs)) : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s0[c], s8[c]);
            s[c] = iq_dpp_sum_f32<4>(s[c]);
        }
    }
}

template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot2_80_sub16_planar(const uint8_t* ra, const uint8_t* rb, const Q8_1Planar& x,
                                                         const int (&off)[NC], int n, int t,
                                                         float (&sa)[NC], float (&sb)[NC],
                                                         const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) { sa[c] = 0.0f; sb[c] = 0.0f; }
    for (int k = t; k < 80; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                int u[8];
                const float d8 = iq_load_planar_u(x, off[c] + k, u);
                sa[c] += S::apply_u(wa, u, d8);
                sb[c] += S::apply_u(wb, u, d8);
            }
    }
    float a16[NC], b16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { a16[c] = 0.0f; b16[c] = 0.0f; }
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                int u[8];
                const float d8 = iq_load_planar_u(x, off[c] + k, u);
                a16[c] += S::apply_u(wa, u, d8);
                b16[c] += S::apply_u(wb, u, d8);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            sa[c] = __fadd_rn(sa[c], a16[c]);
            sb[c] = __fadd_rn(sb[c], b16[c]);
            sa[c] = iq_dpp_sum_f32<8>(sa[c]);
            sb[c] = iq_dpp_sum_f32<8>(sb[c]);
        }
    }
}

template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot2_64_sub16_planar(const uint8_t* ra, const uint8_t* rb, const Q8_1Planar& x,
                                                         const int (&off)[NC], int n, int t,
                                                         float (&sa)[NC], float (&sb)[NC],
                                                         const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) { sa[c] = 0.0f; sb[c] = 0.0f; }
#pragma unroll
    for (int k = t; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                int u[8];
                const float d8 = iq_load_planar_u(x, off[c] + k, u);
                sa[c] += S::apply_u(wa, u, d8);
                sb[c] += S::apply_u(wb, u, d8);
            }
    }
    float a16[NC], b16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { a16[c] = 0.0f; b16[c] = 0.0f; }
#pragma unroll
    for (int k = t + 16; k < 64; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W wa = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(ra, kbx, iqs, s_grid);
        const typename S::W wb = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(rb, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) {
                int u[8];
                const float d8 = iq_load_planar_u(x, off[c] + k, u);
                a16[c] += S::apply_u(wa, u, d8);
                b16[c] += S::apply_u(wb, u, d8);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            sa[c] = __fadd_rn(sa[c], a16[c]);
            sb[c] = __fadd_rn(sb[c], b16[c]);
            sa[c] = iq_dpp_sum_f32<8>(sa[c]);
            sb[c] = iq_dpp_sum_f32<8>(sb[c]);
        }
    }
}

template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false,
         bool SWAR_NEG = (STRATA_IQ3_SWAR_NEG != 0), bool NT_LOAD = (STRATA_RDNA3_NT_MOE_LOAD != 0)>
__device__ __forceinline__ void row_dot_16_sub8_planar(const uint8_t* row, const Q8_1Planar& x, const int (&off)[NC],
                                                       int n, int t, float (&s)[NC],
                                                       const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    float s0[NC], s8[NC];
    {
        const int k = t;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            s0[c] = (EXACT_N || c < n) ? __fadd_rn(0.0f, iq_apply_planar<TY>(w, x, off[c] + k)) : 0.0f;
    }
    {
        const int k = t + 8;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = iq_split_load<TY, STAGE_GRID, SWAR_NEG, NT_LOAD>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            s8[c] = (EXACT_N || c < n) ? __fadd_rn(0.0f, iq_apply_planar<TY>(w, x, off[c] + k)) : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(s0[c], s8[c]);
            s[c] = iq_dpp_sum_f32<4>(s[c]);
        }
    }
}

// The sign-mask tables that follow the codebook words in a staged IQ3_XXS / IQ3_S table (see stage_iq_grid): the byte
// masks of every 7-bit sign field (IQ3_XXS, 2 x 128 words at +256) and of a sign byte's bits 0-3 and 4-7 (IQ3_S, 2 x 256
// words at +512).  Split<18>::load<true> and Split<21>::load<true> read them, so every kernel that stages these two
// codebooks (the default kernels through stage_iq_grid, the STRATA_EXPDEC window kernels through EdGrid) fills them too.
__device__ __forceinline__ void stage_iq3xxs_masks(uint32_t* s_buf, int tid, int nthreads) {
    for (int u = tid; u < 128; u += nthreads) {
        const uint32_t s = (uint32_t) u | ((__popc((uint32_t) u) & 1u) << 7);   // 8th sign = parity of the 7
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= ((s >> i) & 1u) * (0xffu << (8 * i));
            mh |= ((s >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[256 + u] = ml;
        s_buf[384 + u] = mh;
    }
}
__device__ __forceinline__ uint32_t iq3s_odd_xor_mask(uint32_t nib) {
    // Expand low 4 bits to 0x00/0x01 bytes, then scale by 0xFE (254) with zero carry.
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t b = __umul24(nib & 0xFu, 0x00204081u) & 0x01010101u;
#else
    const uint32_t b = ((nib & 0xFu) * 0x00204081u) & 0x01010101u;
#endif
    return b * 254u;
}
__device__ __forceinline__ void stage_iq3s_masks(uint32_t* s_buf, int tid, int nthreads) {
#if STRATA_IQ3S_RAW_PAIR
    uint2* s_pair = reinterpret_cast<uint2*>(s_buf + 512);
    for (int u = tid; u < 256; u += nthreads) {
        s_pair[u] = make_uint2(iq3s_odd_xor_mask((uint32_t) u),
                               iq3s_odd_xor_mask((uint32_t) u >> 4));
    }
#else
    for (int u = tid; u < 256; u += nthreads) {
        uint32_t ml = 0, mh = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ml |= (((uint32_t) u >> i) & 1u) * (0xffu << (8 * i));
            mh |= (((uint32_t) u >> (4 + i)) & 1u) * (0xffu << (8 * i));
        }
        s_buf[512 + u] = ml;
        s_buf[768 + u] = mh;
    }
#endif
}

__device__ __forceinline__ void stage_u32_vec128(uint32_t* __restrict__ dst, const void* __restrict__ src,
                                                 int n_u32, int tid, int nthreads) {
    if (((uintptr_t) src & 15u) == 0u && ((uintptr_t) dst & 15u) == 0u && (n_u32 & 3) == 0) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        const int n4 = n_u32 >> 2;
        for (int i = tid; i < n4; i += nthreads) d4[i] = s4[i];
    } else {
        const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
        for (int i = tid; i < n_u32; i += nthreads) dst[i] = s[i];
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
__device__ __forceinline__ const uint32_t* stage_iq_grid(uint32_t* s_buf, int tid, int nthreads) {
    if constexpr (!STAGE_GRID) {
        return nullptr;
    } else if constexpr (TY == 16) {
        stage_u32_vec128(s_buf, iq2xxs_grid, 512, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 17) {
        stage_u32_vec128(s_buf, iq2xs_grid, 1024, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 22) {
        stage_u32_vec128(s_buf, iq2s_grid, 2048, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 29) {
        stage_u32_vec128(s_buf, iq1s_grid_gpu, 2048, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 18) {
        stage_u32_vec128(s_buf, iq3xxs_grid, 256, tid, nthreads);
#if !STRATA_IQ3_SWAR_NEG
        stage_iq3xxs_masks(s_buf, tid, nthreads);
#endif
        iq_sync_lds();
        return s_buf;
    } else if constexpr (kTqType<TY>) {
        // Trellis int8 codebook: 2048 u16 (4 KB = 1024 u32), 128-bit staged into LDS
        stage_u32_vec128(s_buf, tq_lut_i8, 1024, tid, nthreads);
        iq_sync_lds();
        return s_buf;
    } else if constexpr (TY == 21) {
        stage_u32_vec128(s_buf, iq3s_grid, 512, tid, nthreads);
#if !STRATA_IQ3_SWAR_NEG
        stage_iq3s_masks(s_buf, tid, nthreads);
#endif
        iq_sync_lds();
        return s_buf;
    } else {
        return nullptr;
    }
}

template<int TY, bool STAGE_GRID = kStageIqGrid<TY>>
struct IqGridWords {
#if STRATA_IQ3_SWAR_NEG
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 22 || TY == 29) ? 2048 : (TY == 17 || kTqType<TY>) ? 1024 : (TY == 16 || TY == 21) ? 512 : (TY == 18) ? 256 : 4;
#else
    static constexpr int value = !STAGE_GRID ? 4 : (TY == 22 || TY == 29) ? 2048 : (TY == 17 || TY == 21 || kTqType<TY>) ? 1024 : (TY == 16 || TY == 18) ? 512 : 4;
#endif
};

// mmvq_kernel with the columns taken NC at a time.  After warp_sum every lane holds the same sum, so lane c stores
// column c.
// #778: `__shared__ alignas(16)` does not compile for gfx1030 (HIP); the attribute after the declarator does, but nvcc
// with MSVC as host does not take it.  Same layout either way.  #5795 / #5518: the int4 staging arrays of the expdec kernels
// take the same form (ROCm 6.4 and Fedora's ROCm stopped there).
#if defined(__HIPCC__)
#define STRATA_SHARED_ALIGN16(T, name, ...) __shared__ T name[__VA_ARGS__] __attribute__((aligned(16)))
#else
#define STRATA_SHARED_ALIGN16(T, name, ...) __shared__ alignas(16) T name[__VA_ARGS__]
#endif
#define STRATA_SHARED_ALIGN16_U32(name, ...) STRATA_SHARED_ALIGN16(uint32_t, name, __VA_ARGS__)
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_IQ_MMVQ_MULTI_BOUNDS __launch_bounds__(128, 4)
#else
#define STRATA_IQ_MMVQ_MULTI_BOUNDS __launch_bounds__(128)
#endif
template<int TY, int NC, bool STAGE_GRID = kStageIqGrid<TY>, bool EXACT_N = false>
__global__ void STRATA_IQ_MMVQ_MULTI_BOUNDS mmvq_multi_kernel(const uint8_t* __restrict__ w, size_t row_bytes,
                                                         const block_q8_1* __restrict__ x, float* __restrict__ y,
                                                         int n_in, int n_out, int ncols) {
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TY, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TY, STAGE_GRID>(s_grid_buf, threadIdx.y * 32 + threadIdx.x, 128);
    const int row = blockIdx.x * 4 + threadIdx.y;
    if (row >= n_out) return;
    const int lane = threadIdx.x;
    const int nb = n_in / Fmt<TY>::qk, xb = n_in / 32;
    const uint8_t* wr = w + (size_t) row * row_bytes;
    if constexpr (EXACT_N) {
        int off[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) off[c] = c * xb;
        float s[NC];
        row_dot_multi<TY, NC, true, STAGE_GRID>(wr, x, off, NC, nb, lane, s, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (lane == c) y[(size_t) c * n_out + row] = s[c];
    } else {
        for (int c0 = 0; c0 < ncols; c0 += NC) {
            const int n = min(NC, ncols - c0);
            int off[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) off[c] = (c0 + min(c, n - 1)) * xb;
            float s[NC];
            row_dot_multi<TY, NC, false, STAGE_GRID>(wr, x, off, n, nb, lane, s, s_grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c < n && lane == c) y[(size_t) (c0 + c) * n_out + row] = s[c];
        }
    }
}

}  // namespace
