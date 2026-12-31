// Split module from engine/src/prefill/kernels.cu: MoE, QSA, KV-append, cast, and GR-upmix kernels.
// Supports AMD RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 / HIP) and NVIDIA CUDA (sm_86 / sm_80+).
#pragma once

#if defined(__HIPCC__)
static_assert(kGfx1101WaveSize == 32, "prefill MoE/QSA kernels require gfx1101 Wave32");
#endif

__device__ __forceinline__ void qsa_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// ---------------------------------------------------------------- MoE
template <int REG, bool Wave8 = false, class Id = int32_t>
__global__ void __launch_bounds__(256) route_kernel(const float* __restrict__ logits, Id* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    // All 256 IDs fit exactly. NaNs have the finite -FLT_MAX score;
    // the removed marker -INFINITY therefore cannot win a later rank.
    static_assert(sizeof(Id) == 4 || (sizeof(Id) == 1 && REG == 8));
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float wsum = warp_sum(sum);
    const float rcp = (isfinite(wsum) && wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (!isfinite(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    if constexpr (Wave8) {
        // Split the lexicographic reduction into a probability maximum
        // and an ID minimum, each a single-value DPP butterfly. Preserve
        // the FP32 softmax above AND the original per-lane accumulation.
        static_assert(REG == 8);
        int chosen = 0;
#pragma unroll
        for (int rank = 0; rank < KU; ++rank) {
            float best = v[0];
#pragma unroll
            for (int i = 1; i < REG; ++i) best = fmaxf(best, v[i]);
            best = warp_max(best);
            int ex = moe_wave8_candidate(v, best, lane);
            ex = min(ex, warp_xor_i32<16>(ex));
            ex = min(ex, warp_xor_i32<8>(ex));
            ex = min(ex, warp_xor_i32<4>(ex));
            ex = min(ex, warp_xor_i32<2>(ex));
            ex = min(ex, warp_xor_i32<1>(ex));
            moe_wave8_remove(v, ex, lane);
            if ((ex & 31) == lane) selected_sum += best;
            if (rank == lane) { chosen = ex; selected = best; }
        }
        if (lane < KU) ids[t * KU + lane] = chosen;
    } else
    for (int rank = 0; rank < KU; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
        {
            auto step = [&](float ob, int oi) {
                if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
            };
            step(warp_xor_f32<16>(best), warp_xor_i32<16>(ex));
            step(warp_xor_f32<8>(best), warp_xor_i32<8>(ex));
            step(warp_xor_f32<4>(best), warp_xor_i32<4>(ex));
            step(warp_xor_f32<2>(best), warp_xor_i32<2>(ex));
            step(warp_xor_f32<1>(best), warp_xor_i32<1>(ex));
        }
        if ((ex & 31) == lane) { v[ex >> 5] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * KU + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < KU) wout[t * KU + lane] = selected / selected_sum;
}
// Strata blob: gate/up codes [2 F][E / 4 B], down codes [E][F / 4 B], gate/up scales [2 F][E / 64] f16, down scales [E][F / 64] f16
// (E = N, F = FFC: the compiled geometry's; Flash-Next 2560 and 640: [1280][640 B], [2560][160 B], [1280][40], [2560][10])
constexpr int BLOB_GU_ROWS = 2 * (int) FFC, BLOB_ROW_GU = N / 4, BLOB_ROW_D = (int) FFC / 4, BLOB_SC_GU = N / 64, BLOB_SC_D = (int) FFC / 64;
static_assert(N % 64 == 0 && FFC % 64 == 0, "the Strata Q2 blob holds whole 64-weight blocks");
template <bool HALF>
__global__ void __launch_bounds__(256, 4) blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) BLOB_GU_ROWS * BLOB_ROW_GU, O_GU_SC = O_D_CODES + (size_t) N * BLOB_ROW_D,
                     O_D_SC = O_GU_SC + (size_t) BLOB_GU_ROWS * BLOB_SC_GU * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = (int64_t) BLOB_GU_ROWS * BLOB_ROW_GU, n_d = (int64_t) N * BLOB_ROW_D;
    auto dequant4 = [](uint8_t c, const uint8_t* sp, uint16_t* o) {
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    };
    if (i < n_gu) {
        const int64_t row = i / BLOB_ROW_GU, byte = i - row * BLOB_ROW_GU;
        dequant4(blob[i], blob + O_GU_SC + (size_t) (row * BLOB_SC_GU + (byte >> 4)) * 2, gu16 + row * N + (byte << 2));
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / BLOB_ROW_D, byte = j - row * BLOB_ROW_D;
        dequant4(blob[O_D_CODES + j], blob + O_D_SC + (size_t) (row * BLOB_SC_D + (byte >> 4)) * 2, d16 + row * FFC + (byte << 2));
    }
}
__global__ void __launch_bounds__(256, 4) swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FFC) return;
    const int64_t r = i / FFC, k = i - r * FFC;
    const float g = gu[r * (2 * FFC) + 2 * k], u = gu[r * (2 * FFC) + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
// The Volta prompt experts (gemm_iq_f16_grouped): SwiGLU of the gate/up product's rows (gate 0..n_ff, up n_ff..2 n_ff,
// or interleaved) to the FP16 input of the down product, saturated as swiglu_il_kernel
__global__ void __launch_bounds__(256, 4) swiglu_split_f16_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t rows, int n_ff,
                                        bool interleaved) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n_ff) return;
    const int64_t r = i / n_ff, k = i - r * n_ff;
    const float* row = gu + r * 2 * n_ff;
    const float g = interleaved ? row[2 * k] : row[k], u = interleaved ? row[2 * k + 1] : row[n_ff + k];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
__global__ void __launch_bounds__(256, 4) swiglu_pair_kernel(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ h16,
                                   int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FFC) return;
    const float a = g[i];
    h16[i] = hf_sat(a / (1.0f + __expf(-a)) * u[i]);
}
__global__ void __launch_bounds__(256, 4) gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width >> 3;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i - r * per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
__global__ void __launch_bounds__(256, 4) gather_rows16_scalar_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
    uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * width) return;
    const int64_t r = i / width, c = i - r * width;
    dst[i] = x[int64_t(src[r]) * width + c];
}
__global__ void __launch_bounds__(256, 4) moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const float* __restrict__ shared,
                                   const float* __restrict__ sg, float* __restrict__ bo, int64_t T,
                                   const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i - t * N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int64_t r = slot[t * KU + k];
        const float v = row_sd ? Dm[r * N + d] * row_sd[r] : Dm[r * N + d];   // the product scale_down_rows stored
        s = fmaf(w[t * KU + k], v, s);
    }
    bo[i] = s + shared[i] * sigm(sg[t]);
}

// W (X5): four columns per thread, one float4 load per slot; the per-element expression and the k order are unchanged
// (bitwise equal to moe_combine_kernel). Needs 16-byte aligned Dm / shared / bo (N * 4 bytes per row is a multiple of 16).
__global__ void __launch_bounds__(256, 4) moe_combine4_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                    const float* __restrict__ w, const float4* __restrict__ shared,
                                    const float* __restrict__ sg, float4* __restrict__ bo, int64_t T,
                                    const float* __restrict__ row_sd) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // float4 index
    constexpr int64_t N4 = N >> 2;
    if (i >= T * N4) return;
    const int64_t t = i / N4, d = (i - t * N4) << 2;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v[KU];
    float ww[KU];
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        ww[k] = w[t * KU + k];
        const int64_t r = slot[t * KU + k];
        v[k] = *reinterpret_cast<const float4*>(Dm + r * N + d);
        if (row_sd) {   // NVFP4 in MMQ: the row's s_down, as moe_combine_kernel applies it
            const float sd = row_sd[r];
            v[k] = make_float4(v[k].x * sd, v[k].y * sd, v[k].z * sd, v[k].w * sd);
        }
    }
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        s.x = fmaf(ww[k], v[k].x, s.x); s.y = fmaf(ww[k], v[k].y, s.y);
        s.z = fmaf(ww[k], v[k].z, s.z); s.w = fmaf(ww[k], v[k].w, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}

// moe_combine4_kernel with the expert rows as FP16 (fused::dm_f16_used(): the down kernels wrote 2,560 halves a row): the same fmaf order, the rows
// widened to FP32 first.  Half the bytes of the layer's rows, read once.  (Round 0215, from the Strix dm16 patch.)
__global__ void __launch_bounds__(256, 4) moe_combine16_kernel(const uint16_t* __restrict__ Dm, const int32_t* __restrict__ slot,
                                     const float* __restrict__ w, const float4* __restrict__ shared,
                                     const float* __restrict__ sg, float4* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // float4 index
    constexpr int64_t N4 = N >> 2;
    if (i >= T * N4) return;
    const int64_t t = i / N4, d = (i - t * N4) << 2;
    uint2 raw[KU];
    float ww[KU];
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        ww[k] = w[t * KU + k];
        const int64_t r = slot[t * KU + k];
        raw[k] = *reinterpret_cast<const uint2*>(Dm + r * N + d);
    }
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const float a = __half2float(__ushort_as_half((unsigned short) (raw[k].x & 0xffffu))), b = __half2float(__ushort_as_half((unsigned short) (raw[k].x >> 16)));
        const float c = __half2float(__ushort_as_half((unsigned short) (raw[k].y & 0xffffu))), e = __half2float(__ushort_as_half((unsigned short) (raw[k].y >> 16)));
        s.x = fmaf(ww[k], a, s.x); s.y = fmaf(ww[k], b, s.y);
        s.z = fmaf(ww[k], c, s.z); s.w = fmaf(ww[k], e, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}

#if defined(__HIPCC__) && defined(__linux__)
// One CTA owns the token and stages its common route table and gate once.
// Down rows, widening, and rank-ordered FP32 FMAs are unchanged.
template<bool D16>
__global__ void __launch_bounds__(256, 4) moe_combine_reuse_kernel(
    const void* __restrict__ dm, const int32_t* __restrict__ slot, const float* __restrict__ w,
    const float4* __restrict__ shared, const float* __restrict__ sg, float4* __restrict__ bo) {
    constexpr int lanes = 256, n4 = N / 4;
    __shared__ __align__(16) int32_t rows[KU];
    __shared__ __align__(16) float weights[KU], gain;
    const int64_t t = blockIdx.x;
    const int lane = threadIdx.x;
    if (lane < KU) {
        rows[lane] = slot[t * KU + lane];
        weights[lane] = w[t * KU + lane];
    }
    if (lane == 0) gain = sigm(sg[t]);
    STRATA_HIP_LDS_BARRIER();
    const float g = gain;
    const int64_t t_off = t * n4;
#pragma unroll 1
    for (int d = lane; d < n4; d += lanes) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int k = 0; k < KU; ++k) {
            const int64_t r = (int64_t) rows[k] * n4 + d;
            const float wk = weights[k];
            float4 v;
            if constexpr (D16) {
                const uint2 raw = static_cast<const uint2*>(dm)[r];
                const float a = __half2float(__ushort_as_half((unsigned short) (raw.x & 0xffffu)));
                const float b = __half2float(__ushort_as_half((unsigned short) (raw.x >> 16)));
                const float c = __half2float(__ushort_as_half((unsigned short) (raw.y & 0xffffu)));
                const float e = __half2float(__ushort_as_half((unsigned short) (raw.y >> 16)));
                v = make_float4(a, b, c, e);
            } else {
                v = static_cast<const float4*>(dm)[r];
            }
            s.x = fmaf(wk, v.x, s.x); s.y = fmaf(wk, v.y, s.y);
            s.z = fmaf(wk, v.z, s.z); s.w = fmaf(wk, v.w, s.w);
        }
        const int64_t i = t_off + d;
        const float4 sh = shared[i];
        bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
    }
}
#endif

__global__ void __launch_bounds__(256, 4) moe_shared_init_kernel(const float* __restrict__ shared, const float* __restrict__ sg,
                                       float* __restrict__ acc, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    acc[i] = shared[i] * sigm(sg[i / N]);
}
// grid (n_u, ceil(N / 256)): one token of the group per block row, its rows summed in order
__global__ void __launch_bounds__(256, 4) moe_scatter_add_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ u_tok,
                                       const int32_t* __restrict__ u_off, const int32_t* __restrict__ u_rows,
                                       const float* __restrict__ u_w, float* __restrict__ acc) {
    const int64_t u = blockIdx.x;
    const int64_t d = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= N) return;
    float s = 0.0f;
    const int32_t j0 = u_off[u], j1 = u_off[u + 1];
    for (int32_t j = j0; j < j1; ++j) s = fmaf(u_w[j], Dm[(int64_t) u_rows[j] * N + d], s);
    acc[(int64_t) u_tok[u] * N + d] += s;
}

#if defined(__HIPCC__) && defined(__linux__)
// One sigmoid for the entire 2048-wide token. Read/write the two
// disjoint 1024-wide halves with 256 lanes; no partial waves or row tail.
__global__ void __launch_bounds__(256, 4) moe_swift_shared_init_kernel(
    const float4* __restrict__ shared, const float* __restrict__ sg, float4* __restrict__ acc) {
    const int64_t t = blockIdx.x;
    const int lane = threadIdx.x;
    __shared__ float gain;
    if (lane == 0) gain = sigm(sg[t]);
    STRATA_HIP_LDS_BARRIER();
    const float g = gain;
#pragma unroll
    for (int d = lane; d < 512; d += 256) {
        const int64_t i = t * 512 + d;
        const float4 v = shared[i];
        acc[i] = make_float4(v.x * g, v.y * g, v.z * g, v.w * g);
    }
}

// Reimplement the inverse gather and per-token LDS route cache approach
// from Radiance libr3d/r3d_moe_gather.hip for the *partial* groups in
// Strata's layer-major walk. Only the rank indexes the original weights;
// accumulation follows the group's CSR order, not sorted rank order.
// Dm and acc are FP32; neither BF16 narrowing nor global atomics here.
__global__ void __launch_bounds__(256, 4) moe_scatter_device_weights_kernel(
    const float4* __restrict__ dm, const int32_t* __restrict__ tok, const int32_t* __restrict__ off,
    const int32_t* __restrict__ ordered, const float* __restrict__ weights, float4* __restrict__ acc) {
    constexpr int n4 = 2048 / 4;
    const int u = blockIdx.x, tid = threadIdx.x;
    const int t = tok[u], start = off[u], count = off[u + 1] - start;
    const int n_routes = count < 8 ? count : 8;
    __shared__ __align__(16) int row[8];
    __shared__ __align__(16) float weight[8];
    if (tid < n_routes) {  // at most eight routes for this token across all groups
        const int code = ordered[(int64_t) start + tid];
        row[tid] = code >> 3;
        weight[tid] = weights[(int64_t) t * 8 + (code & 7)];
    }
    STRATA_HIP_LDS_BARRIER();
    float4 lo{}, hi{};
    const int64_t out = int64_t(t) * n4 + tid;
    const float4 a = acc[out], b = acc[out + 256];
    for (int j = 0; j < n_routes; ++j) {
        const int64_t src = int64_t(row[j]) * n4 + tid;
        const float w = weight[j];
        const float4 x = dm[src], y = dm[src + 256];
        lo.x = fmaf(w, x.x, lo.x); lo.y = fmaf(w, x.y, lo.y);
        lo.z = fmaf(w, x.z, lo.z); lo.w = fmaf(w, x.w, lo.w);
        hi.x = fmaf(w, y.x, hi.x); hi.y = fmaf(w, y.y, hi.y);
        hi.z = fmaf(w, y.z, hi.z); hi.w = fmaf(w, y.w, hi.w);
    }
    acc[out]       = make_float4(a.x + lo.x, a.y + lo.y, a.z + lo.z, a.w + lo.w);
    acc[out + 256] = make_float4(b.x + hi.x, b.y + hi.y, b.z + hi.z, b.w + hi.w);
}
#endif

// ---------------------------------------------------------------- QSA helpers
__global__ void __launch_bounds__(256, 4) rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ __align__(16) float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    qsa_lds_barrier();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
#if defined(STRATA_USE_HIP) && defined(__linux__)
// E-9 needs neither normalized FP32 image on the FP16 projection path. One
// CTA per (row, branch), with exactly rms_rows_kernel's 256-thread stride,
// accumulation order and block reduction, then to_f16_kernel's conversion.
// Pass widths at runtime as in rms_rows (no constant reciprocal folding).
__global__ void __launch_bounds__(256, 4) draft_rows_f16_kernel(
        const float* __restrict__ emb, const float* __restrict__ residual,
        const float* __restrict__ we, const float* __restrict__ wh,
        uint16_t* __restrict__ en16, uint16_t* __restrict__ hn16,
        int64_t ne, int64_t nh, float eps) {
    __shared__ __align__(16) float sh[32];
    const bool hidden = blockIdx.y != 0;
    const int64_t cols = hidden ? nh : ne;
    const int64_t off = (int64_t) blockIdx.x * cols;
    const float* r = (hidden ? residual : emb) + off;
    const float* w = hidden ? wh : we;
    uint16_t* dst = (hidden ? hn16 : en16) + off;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    qsa_lds_barrier();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) dst[c] = hf_sat(s * r[c] * w[c]);
}
#endif
// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel is 0.1.31's code exactly (the table read is not in it;
// with it merely skipped at run time, the compiled default path changed its results).
template <bool TAB>
__device__ __forceinline__ void rope_pair_cs(strata::kernels::RopeTab rt, const int32_t* mtab, int pos, int pair,
                                             float theta_scale, float freq_scale, float corr_low, float corr_high,
                                             float ext_factor, float mscale, float& c, float& s) {
    const int mp = strata::kernels::mrope_pos(mtab, pos, pair);
    if (!(TAB && strata::kernels::rope_tab_cs(rt, mp, pair, c, s))) {
        const float theta_extrap = (float) mp * powf(theta_scale, (float) pair);
        strata::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
}
template <bool TAB>
__global__ void __launch_bounds__(32, 8) rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            strata::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row - t * heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    rope_pair_cs<TAB>(rt, mtab, (int) (pos0 + t), pair, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, c, s);
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
#if defined(__HIPCC__) && defined(__linux__)
__global__ void __launch_bounds__(128) qsa_rope_chunk_kernel(QsaRopePair* out, int64_t rows, int64_t pos0,
                                                            float theta_scale, strata::kernels::RopeKernelArgs k) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = i / kQsaRopePairs;
    if (t >= rows) return;
    QsaRopePair r;
    rope_pair_cs<false>({}, nullptr, int(pos0 + t), int(i % kQsaRopePairs), theta_scale,
                        k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, r.c, r.s);
    out[i] = r;
}
#endif
// STRATA_QSA_FUSE_NR (default on, =0 runs the chain below as before): rms_rows_kernel + rope_kernel (+ split_q_kernel for
// the query) in ONE pass over a head's row.  The same arithmetic in the same order as the pair: the sum of squares goes
// through the same block_sum, the scaled value is (s * x) * w as a float (the pair stored it and reloaded it), and a
// rotated pair is rotated with rope_kernel's own expressions.  What changes is the traffic: the q chain read and wrote
// the query heads' rows four times (split, norm read, norm write, rope read/write), this reads the source once and writes
// the result once, and the rope runs in the block that already holds the row instead of 32-thread blocks.
// Idea: halo-box/strix-llama.cpp #213 ("fused RMS norm + multi-section RoPE", MIT, The ggml authors); the kernel is ours.
// in[t * in_ts + h * in_hs + d] -> out[t * out_ts + h * dim + d]; in and out may be the same buffer (a block reads its whole
// row before it writes).  dim <= 256 and >= 64; the first 64 dims are rotated (pair, pair + 32).
template <bool TAB, bool PairReload = false, bool SHARE = false>
__global__ void __launch_bounds__(256) rms_rope_rows_kernel(const float* in, int64_t in_ts, int64_t in_hs, float* out,
                                                            int64_t out_ts, const float* __restrict__ w, int64_t heads,
                                                            int64_t dim, float eps, int64_t pos0, float theta_scale,
                                                            float freq_scale, float corr_low, float corr_high,
                                                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                                                            strata::kernels::RopeTab rt, const QsaRopePair* shared_angles = nullptr) {
    __shared__ __align__(16) float sh[32];
    __shared__ __align__(16) float sv[256];
    const int64_t row = blockIdx.x;             // t * heads + h
    const int64_t t = row / heads, h = row - t * heads;
    const int tid = threadIdx.x;
    const int64_t in_base = t * in_ts + h * in_hs;
    const float x = tid < dim ? in[in_base + tid] : 0.0f;
    // rms_rows_kernel: ss += r[c] * r[c] from 0, one column a thread (dim <= 256) = the rounded square.  The empty asm makes the
    // square a value the compiler cannot fold into the first add of block_sum's butterfly (it did: fma(x, x, other lane's
    // square) is another rounding than the sum of two rounded squares; hip_qsa_nr_parity found it on gfx1151, and __fmul_rn
    // does not stop it: it compiles to the same v_fmac).
    float ss = x * x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(ss));
#endif
    const float sc = rsqrtf(block_sum(ss, sh) / (float) dim + eps);
    if constexpr (!PairReload) {
        if (tid < dim) sv[tid] = sc * x * w[tid];
        qsa_lds_barrier();
    }
    float* o = out + t * out_ts + h * dim;
    if (tid < 32) {                             // rope_kernel: one thread a (pair, pair + 32)
        const int pair = tid;
        float c, s;
        if constexpr (SHARE) {
            const QsaRopePair r = shared_angles[t * kQsaRopePairs + pair];
            c = r.c; s = r.s;
        } else {
            rope_pair_cs<TAB>(rt, mtab, (int) (pos0 + t), pair, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, c, s);
        }
        float a, b;
        if constexpr (PairReload) {
            // This lane is the only writer for both columns. All initial RMS
            // reads precede block_sum's barrier. No other lane overwrites the
            // partner; exact same-layout in-place transforms are valid.
            const float partner = in[in_base + pair + 32];
            a = sc * x * w[pair];
            b = sc * partner * w[pair + 32];
        } else {
            a = sv[pair]; b = sv[pair + 32];
        }
        o[pair] = a * c - b * s;
        o[pair + 32] = a * s + b * c;
    } else if (tid >= 64 && tid < dim) {
        if constexpr (PairReload) o[tid] = sc * x * w[tid];
        else o[tid] = sv[tid];
    }
}
using CompiledQsaLegacy = QsaLegacyLayout<strata::core::kCompiledGeometry.n_head, strata::core::kCompiledGeometry.head_dim>;

__global__ void __launch_bounds__(256, 4) split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= CompiledQsaLegacy::elements(T)) return;
    q[i] = qf[CompiledQsaLegacy::query(i)];
}
__global__ void __launch_bounds__(256, 4) gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= CompiledQsaLegacy::elements(T)) return;
    o16[CompiledQsaLegacy::output(i, ld16)] =
        hf(a[i] * (1.0f / (1.0f + expf(-qf[CompiledQsaLegacy::gate(i)]))));
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
template <bool ChunkLocalStage>
__global__ void __launch_bounds__(64, 8) kv_append_kernel(const float* __restrict__ K, const float* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 strata::kernels::KvHostPools host, strata::kernels::KvHostPools stage, int64_t stage_page0) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x_raw = (is_v ? V : K)[t * 512 + kvh * 256 + d];
    const float x = isfinite(x_raw) ? x_raw : 0.0f;
    const int64_t pos = pos0 + t;
    if (pos < 0) return;
    const int64_t pg_idx = pos / page_size;
    const int64_t pg_off = pos - pg_idx * page_size;
    const int64_t page = table[pg_idx];
    const int64_t row = (page * 2 + kvh) * page_size + pg_off;
    const int64_t row_id = (pg_idx * 2 + kvh) * page_size + pg_off;
    const int64_t row_stage = ChunkLocalStage ? row_id - stage_page0 * 2 * page_size : row_id;
    if (k_pool != nullptr) {
        const uint16_t h = hf(x);
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_stage * 256 + d] = h;
        return;
    }
    float a = fabsf(x);
    a = warp_max(a);
    __shared__ __align__(16) float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    qsa_lds_barrier();
    const float amax = fmaxf(wm[0], wm[1]);
    const uint16_t sb = hf(fminf(amax / 127.0f, 65504.0f));
    const float sf = __half2float(__ushort_as_half(sb));
    int q = 0;
    if (isfinite(sf) && sf > 0.0f) { q = __float2int_rn(x / sf); q = q < -127 ? -127 : (q > 127 ? 127 : q); }
    if (host.cold.active())
        q = strata::kernels::kv_cold_store(is_v ? host.v_q : host.k_q, host.cold, row_id * 256 + d, int8_t(q));
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = sb;
    }
    if (host.k_q != nullptr) {
        if (!host.cold.active()) (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = sb;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_stage * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_stage * 4 + g] = sb;
    }
}
__global__ void __launch_bounds__(256, 4) to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
#if defined(__HIPCC__)
        y[i] = hf_sat(x[i]);   // saturated and counted like every other FP16 image (the hc / embedding image on gfx103x)
#else
        y[i] = hf(x[i]);       // CUDA: as it was
#endif
}
__global__ void __launch_bounds__(256, 4) round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void __launch_bounds__(256, 4) to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo,
                               int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t h = act16(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

// S23 (opt-in STRATA_HC_UPMIX=1, gfx11): the hyper-connection read's up projection with gr_mix_r as its epilogue.  The
// up GEMM's FP32 output `gated` (T x D) is never written or read back. A block computes 256-token x 16-column
// tiles for all 4 streams on the matrix cores (FP32 accumulate over K = LR, w_up staged in LDS). Each lane
// already holds the 4 streams' values of its (token, column) - the
// mix (x_c = R * rs * w, sum of x_c * sigmoid(gated_c), / 4) runs in registers, in gr_mix_r_kernel's order.  The
// GEMM sums K in another order than hipBLASLt: rounding-level, hence opt-in and quality-gated.
#if defined(__HIPCC__)
typedef __bf16 um_b16 __attribute__((ext_vector_type(16)));
typedef float um_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ um_f8 um_wmma(um_b16 a, um_b16 b, um_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return pf_wmma_bf16_w32(a, b, c);
#else
    (void) a; (void) b; return c;   // not a gfx11 device pass: never launched (runtime gate)
#endif
}
constexpr int UM_T = 256, UM_D = 16, UM_LD = LR + 8;   // a block: 256 tokens x 16 columns x the 4 streams
template <typename Vec>
__device__ __forceinline__ Vec um_frag_t(const uint16_t* p) {   // 16 x 16-bit (32 bytes, 16-byte aligned)
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(Vec, w);
}
__device__ __forceinline__ um_b16 um_frag(const uint16_t* p) { return um_frag_t<um_b16>(p); }
// The FP16 prompt path (g_act_f16, STRATA_HIP_PROMPT_F16=1): lo16 holds FP16 bits, so the same product runs on the FP16 matrix-core
// builtin; the BF16 w_up rows are converted to FP16 while they are staged (bf_to_hf_conv, the conversion the FP16 GEMM route applies;
// a BF16 value is exact in FP16 above 6e-5).  FP32 accumulate, same K order as the BF16 kernel.
typedef _Float16 um_h16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ um_f8 um_wmma_h(um_h16 a, um_h16 b, um_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; return c;   // not a gfx11 device pass: never launched (runtime gate)
#endif
}
__device__ __forceinline__ um_h16 um_frag_h(const uint16_t* p) { return um_frag_t<um_h16>(p); }
__device__ __forceinline__ uint4 um_image(uint4 v, bool f16) {
    if (f16) {
        auto cvt = [](uint32_t w) -> uint32_t {
            return (uint32_t) bf_to_hf_conv((uint16_t) (w & 0xffffu)) | ((uint32_t) bf_to_hf_conv((uint16_t) (w >> 16)) << 16);
        };
        v.x = cvt(v.x); v.y = cvt(v.y); v.z = cvt(v.z); v.w = cvt(v.w);
    }
    return v;
}
// The block's w_up rows (16 columns x 4 streams x all LR coefficients) are staged in LDS once; each wave streams its own 16
// tokens' lo16 rows from global memory (every A fragment feeds the 4 streams' WMMAs) - one barrier per block.
template <bool Swizzle = false, bool Planar = false>
__global__ void __launch_bounds__(512) gr_upmix_kernel(
        const uint16_t* __restrict__ lo16, const std::conditional_t<Planar, uint8_t, uint16_t>* __restrict__ wu,
        const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
        float* __restrict__ mixed, uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h, int64_t T) {
    if (T <= 0) return;
    __shared__ __align__(16) uint16_t sB[HC * UM_D][UM_LD];
    static_assert(UM_D == 16 && (UM_LD % 8) == 0 && sizeof(sB) <= 65536u,
                  "gr_upmix_kernel LDS tile alignment and gfx1101 64 KiB/CU bound");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    // blocks ordered column-tile fastest: the blocks in flight share a token tile, so the epilogue's R reads run
    // along rows (token-tile fastest scattered them over 512 rows x 40 KB per block: 28 ms instead of 3.7 at 8K)
    int t_blk = blockIdx.y, d_blk = blockIdx.x;
    if constexpr (Swizzle) {
        rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, t_blk, d_blk);
    }
    const int64_t first = (int64_t) t_blk * UM_T + 16 * wave;
    const int d0 = d_blk * UM_D;
    const bool f16 = g_act_f16 != 0;   // uniform: the FP16 prompt path
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if constexpr (Planar) {
        // One lane owns each 32-code group. Restore the BF16 operand as
        // in hc_exact_q8_to_bf16 *before* S23's optional F16 conversion.
        namespace h = strata::kernels::hc_exact_q8;
        using strata::kernels::hc_up_exact_q8::bf16_pair;
        constexpr int groups = int(h::kInput / h::kBlockCodes);
        static_assert(h::kBlockCodes == 32 && 4 * UM_D * groups == 512);
        const int rr = tid / groups, g = tid % groups;
        const int row = (rr / UM_D) * N + d0 + rr % UM_D;
        const int block = row * groups + g;
        const auto* scales = reinterpret_cast<const uint16_t*>(wu + h::kElements);
        const float scale = __half2float(__ushort_as_half(scales[block]));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 q = reinterpret_cast<const uint2*>(wu)[(int64_t) block * 4 + j];
            const uint4 v = make_uint4(bf16_pair(scale, q.x, 0), bf16_pair(scale, q.x, 2),
                                       bf16_pair(scale, q.y, 0), bf16_pair(scale, q.y, 2));
            *reinterpret_cast<uint4*>(&sB[rr][g * 32 + 8 * j]) = um_image(v, f16);
        }
    } else
#endif
    {
        constexpr int LR8 = LR >> 3;
        for (int i = tid; i < HC * UM_D * LR8; i += 512) {
            const int rr = i / LR8, q = i - rr * LR8;
            const int c = rr >> 4, dd = rr & 15;
            const uint4 v = *reinterpret_cast<const uint4*>(wu + (size_t) (c * N + d0 + dd) * LR + 8 * q);
            *reinterpret_cast<uint4*>(&sB[rr][8 * q]) = um_image(v, f16);
        }
    }
    qsa_lds_barrier();
    // Planar blocks reuse the decoded tile across grid-stride token groups.
    // LDS remains read-only: a ragged wave may exit independently. Each
    // wave owns the same 16 positions in every group. Stock takes one pass.
    const int d = d0 + l16;
    float w_c[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) w_c[c] = w[(size_t) c * N + d];
    for (int64_t t0 = first; t0 < T; t0 += int64_t(gridDim.y) * UM_T) {
        const int64_t ta = t0 + l16 < T ? t0 + l16 : T - 1;
        const uint16_t* arow = lo16 + ta * LR;
        um_f8 acc[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) acc[c] = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
        if (f16) {
#pragma unroll
            for (int ks = 0; ks < LR; ks += 16) {
                const um_h16 a = um_frag_h(arow + ks);
#pragma unroll
                for (int c = 0; c < HC; ++c) acc[c] = um_wmma_h(a, um_frag_h(&sB[c * UM_D + l16][ks]), acc[c]);
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < LR; ks += 16) {
                const um_b16 a = um_frag(arow + ks);
#pragma unroll
                for (int c = 0; c < HC; ++c) acc[c] = um_wmma(a, um_frag(&sB[c * UM_D + l16][ks]), acc[c]);
            }
        }
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + 2 * i + hi;
            if (t >= T) continue;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float x = R[t * D + c * N + d] * rs[t * HC + c] * w_c[c];   // gr_mix_r_kernel's order
                s = fmaf(x, sigm(acc[c][i]), s);
            }
            s /= (float) HC;
            if (mixed) mixed[t * N + d] = s;
            if (mixed16) mixed16[t * N + d] = act16(s);
            if (mixed_h) mixed_h[t * N + d] = hf(s);
        }
        if constexpr (!Planar) break;
    }
}

// Wave P3 (STRATA_PF_GR_UPMIX_V2, default ON on gfx1101, =0 disables):
// High-occupancy RDNA3 gr_upmix kernel: 256 threads (8 waves: 4 token waves x 2 D-waves),
// 64 tokens x 32 columns x 4 streams, BK=64 LDS staging for BOTH lo16 (sA) and wu (sB) = 27 KiB LDS
// (2 WG/CU = 4 WG/WGP = 8 waves/SIMD vs old 222-VGPR WG=512 4 waves/SIMD), 100% coalesced 128B lo16/wu/R
// loads, and nontemporal R loads to preserve 64 MiB MALL residency for lo16/wu.
constexpr int UM2_T = 64, UM2_D = 32, UM2_BK = 64, UM2_LD = UM2_BK + 8;
template <bool NT_R, bool F16>
__global__ void __launch_bounds__(256, 2) gr_upmix_v2_kernel(
        const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
        const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
        float* __restrict__ mixed, uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h, int64_t T) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (T <= 0) return;
    static_assert(UM2_D == 32 && LR % UM2_BK == 0, "gr_upmix_v2_kernel geometry");
    __shared__ __align__(16) uint16_t sA[UM2_T][UM2_LD];
    __shared__ __align__(16) uint16_t sB[HC * UM2_D][UM2_LD];
    static_assert(2 * (sizeof(sA) + sizeof(sB)) <= 65536u, "gr_upmix_v2_kernel must fit 2 WG/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave >> 1;  // 0..3 (16 tokens each = 64 tokens)
    const int wn = wave & 1;   // 0..1 (16 cols each = 32 cols)
    const int64_t t_base = (int64_t) blockIdx.y * UM2_T;
    const int d0 = (int) blockIdx.x * UM2_D;
    const int sr = tid >> 3;   // 0..31
    const int sq = tid & 7;    // 0..7 (8 uint16 = 16B per thread, 128B per 8 threads)

    const int64_t ta0 = min(t_base + sr,      T - 1);
    const int64_t ta1 = min(t_base + sr + 32, T - 1);
    const uint16_t* a_p0 = lo16 + ta0 * LR + 8 * sq;
    const uint16_t* a_p1 = lo16 + ta1 * LR + 8 * sq;
    const uint16_t* b_p0 = wu + (size_t) (0 * N + d0 + sr) * LR + 8 * sq;
    const uint16_t* b_p1 = wu + (size_t) (1 * N + d0 + sr) * LR + 8 * sq;
    const uint16_t* b_p2 = wu + (size_t) (2 * N + d0 + sr) * LR + 8 * sq;
    const uint16_t* b_p3 = wu + (size_t) (3 * N + d0 + sr) * LR + 8 * sq;

    auto load_stage = [&](int k0, uint4& ra0, uint4& ra1, uint4& rb0, uint4& rb1, uint4& rb2, uint4& rb3) {
        ra0 = *reinterpret_cast<const uint4*>(a_p0 + k0);
        ra1 = *reinterpret_cast<const uint4*>(a_p1 + k0);
        rb0 = um_image(*reinterpret_cast<const uint4*>(b_p0 + k0), F16);
        rb1 = um_image(*reinterpret_cast<const uint4*>(b_p1 + k0), F16);
        rb2 = um_image(*reinterpret_cast<const uint4*>(b_p2 + k0), F16);
        rb3 = um_image(*reinterpret_cast<const uint4*>(b_p3 + k0), F16);
    };
    auto store_stage = [&](uint4 ra0, uint4 ra1, uint4 rb0, uint4 rb1, uint4 rb2, uint4 rb3) {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq])          = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq])     = ra1;
        *reinterpret_cast<uint4*>(&sB[0 * 32 + sr][8 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&sB[1 * 32 + sr][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[2 * 32 + sr][8 * sq]) = rb2;
        *reinterpret_cast<uint4*>(&sB[3 * 32 + sr][8 * sq]) = rb3;
    };

    uint4 ra0, ra1, rb0, rb1, rb2, rb3;
    load_stage(0, ra0, ra1, rb0, rb1, rb2, rb3);
    store_stage(ra0, ra1, rb0, rb1, rb2, rb3);
    qsa_lds_barrier();

    um_f8 acc0 = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    um_f8 acc1 = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    um_f8 acc2 = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    um_f8 acc3 = um_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int ar = 16 * wm + l16;
    const int br = 16 * wn + l16;
#pragma unroll 1
    for (int k0 = 0; k0 < LR; k0 += UM2_BK) {
        const bool more = k0 + UM2_BK < LR;
        if (more) load_stage(k0 + UM2_BK, ra0, ra1, rb0, rb1, rb2, rb3);
#pragma unroll 1
        for (int ks = 0; ks < UM2_BK; ks += 16) {
            if constexpr (F16) {
                const um_h16 a = um_frag_h(&sA[ar][ks]);
                acc0 = um_wmma_h(a, um_frag_h(&sB[0 * 32 + br][ks]), acc0);
                acc1 = um_wmma_h(a, um_frag_h(&sB[1 * 32 + br][ks]), acc1);
                acc2 = um_wmma_h(a, um_frag_h(&sB[2 * 32 + br][ks]), acc2);
                acc3 = um_wmma_h(a, um_frag_h(&sB[3 * 32 + br][ks]), acc3);
            } else {
                const um_b16 a = um_frag(&sA[ar][ks]);
                acc0 = um_wmma(a, um_frag(&sB[0 * 32 + br][ks]), acc0);
                acc1 = um_wmma(a, um_frag(&sB[1 * 32 + br][ks]), acc1);
                acc2 = um_wmma(a, um_frag(&sB[2 * 32 + br][ks]), acc2);
                acc3 = um_wmma(a, um_frag(&sB[3 * 32 + br][ks]), acc3);
            }
        }
        if (more) {
            qsa_lds_barrier();
            store_stage(ra0, ra1, rb0, rb1, rb2, rb3);
            qsa_lds_barrier();
        }
    }

    const int d = d0 + 16 * wn + l16;
    const int64_t t0 = t_base + 16 * wm;
    const float w0 = w[(size_t) 0 * N + d];
    const float w1 = w[(size_t) 1 * N + d];
    const float w2 = w[(size_t) 2 * N + d];
    const float w3 = w[(size_t) 3 * N + d];
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const int64_t t = t0 + 2 * i + hi;
        if (t >= T) continue;
        const float* rb = R + t * D + d;
        const float* rsb = rs + t * HC;
        const float r0 = NT_R ? __builtin_nontemporal_load(rb + 0 * N) : rb[0 * N];
        const float r1 = NT_R ? __builtin_nontemporal_load(rb + 1 * N) : rb[1 * N];
        const float r2 = NT_R ? __builtin_nontemporal_load(rb + 2 * N) : rb[2 * N];
        const float r3 = NT_R ? __builtin_nontemporal_load(rb + 3 * N) : rb[3 * N];
        float s = fmaf(r0 * rsb[0] * w0, sigm(acc0[i]), 0.0f);
        s = fmaf(r1 * rsb[1] * w1, sigm(acc1[i]), s);
        s = fmaf(r2 * rsb[2] * w2, sigm(acc2[i]), s);
        s = fmaf(r3 * rsb[3] * w3, sigm(acc3[i]), s);
        s = gr_div_hc(s);
        if (mixed) mixed[t * N + d] = s;
        if (mixed16) mixed16[t * N + d] = act16(s);
        if (mixed_h) mixed_h[t * N + d] = hf(s);
    }
#endif
}
#endif
#if !defined(__HIPCC__)
// S23 on CUDA (sm_80+ / sm_86; opt-in STRATA_HC_UPMIX=1): hyper-connection read up-projection + gr_mix_r epilogue.
constexpr int UC_BM = 128, UC_BD = 32;   // tokens, columns a stream
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800   // cp.async, bf16 mma: the kernel is empty before sm_80
constexpr int UC_KC = 32, UC_LD = UC_KC + 8;   // k a slice, a staged row
__device__ __forceinline__ void uc_pf_l2(const float* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ void uc_cp16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(s)), "l"(g));
}
__device__ __forceinline__ void uc_ldm4(unsigned (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void uc_mma(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__global__ void __launch_bounds__(256, 2) gr_upmix_cuda_kernel(const uint16_t* __restrict__ lo16,
                                                              const uint16_t* __restrict__ wu,
                                                              const float* __restrict__ R, const float* __restrict__ rs,
                                                              const float* __restrict__ w, float* __restrict__ mixed,
                                                              uint16_t* __restrict__ mixed16,
                                                              uint16_t* __restrict__ mixed_h,
                                                              int64_t T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint16_t sA[2][UC_BM][UC_LD];
    __shared__ __align__(16) uint16_t sB[2][HC * UC_BD][UC_LD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int64_t t0 = (int64_t) blockIdx.y * UC_BM;
    const int d0 = blockIdx.x * UC_BD;
    for (int i = tid; i < UC_BM * HC; i += 256) {
        const int64_t t = t0 + i / HC;
        if (t < T) uc_pf_l2(R + t * D + (i % HC) * N + d0);
    }
    auto stage = [&](int kc, int buf) {
        for (int i = tid; i < UC_BM * (UC_KC >> 3); i += 256) {
            const int r = i >> 2, q = i & 3;
            const int64_t t = T > 0 ? (t0 + r < T ? t0 + r : T - 1) : 0;
            uc_cp16(&sA[buf][r][q << 3], lo16 + t * LR + kc * UC_KC + (q << 3));
        }
        for (int i = tid; i < HC * UC_BD * (UC_KC >> 3); i += 256) {
            const int r = i >> 2, q = i & 3;
            uc_cp16(&sB[buf][r][q << 3], wu + ((int64_t) (r >> 5) * N + d0 + (r & 31)) * LR + kc * UC_KC + (q << 3));
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int s = 0; s < 2; ++s)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][c][s][i] = 0.0f;
    constexpr int NK = LR / UC_KC;
    stage(0, 0);
    for (int kc = 0; kc < NK; ++kc) {
        const int buf = kc & 1;
        if (kc + 1 < NK) {
            stage(kc + 1, buf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < UC_KC / 16; ++ks) {
            unsigned a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) uc_ldm4(a[mt], &sA[buf][wm * 32 + mt * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                unsigned b[4];
                uc_ldm4(b, &sB[buf][c * UC_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8]);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    uc_mma(acc[mt][c][0], a[mt], b[0], b[1]);
                    uc_mma(acc[mt][c][1], a[mt], b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int64_t t = t0 + wm * 32 + mt * 16 + (lane >> 2) + h * 8;
            if (t >= T) continue;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int d = d0 + wn * 16 + s * 8 + (lane & 3) * 2;
                float sm[2] = {0.0f, 0.0f};
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float2 r2 = *reinterpret_cast<const float2*>(R + t * D + c * N + d);
                    const float2 w2 = *reinterpret_cast<const float2*>(w + c * N + d);
                    const float rsc = rs[t * HC + c];
                    const float x0 = r2.x * rsc * w2.x, x1 = r2.y * rsc * w2.y;
                    sm[0] = fmaf(x0, sigm(acc[mt][c][s][h * 2 + 0]), sm[0]);
                    sm[1] = fmaf(x1, sigm(acc[mt][c][s][h * 2 + 1]), sm[1]);
                }
                sm[0] /= (float) HC;
                sm[1] /= (float) HC;
                if (mixed) *reinterpret_cast<float2*>(mixed + t * N + d) = make_float2(sm[0], sm[1]);
                if (mixed16)
                    *reinterpret_cast<uint32_t*>(mixed16 + t * N + d) =
                        (uint32_t) act16(sm[0]) | ((uint32_t) act16(sm[1]) << 16);
                if (mixed_h)
                    *reinterpret_cast<uint32_t*>(mixed_h + t * N + d) = (uint32_t) hf(sm[0]) | ((uint32_t) hf(sm[1]) << 16);
            }
        }
#endif
}
#endif
