// Included by q36_engine.cu inside anonymous namespace.
// Dual-backend attention & elementwise kernels: RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) + CUDA (sm_86+).
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "q36_engine_kernels_attn requires Wave32 (gfx1101)");
#endif

// WGP-safe LDS-only barrier on RDNA3/4 (waits on lgkmcnt(0) without draining vmcnt); __syncthreads() on CUDA.
__device__ __forceinline__ void q36_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// ------------------------------------------------------------------------------------------------ small kernels
__device__ __forceinline__ float silu(float v) { return v / (1.0f + expf(-v)); }
__device__ __forceinline__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float softplus(float v) { return v > 20.f ? v : log1pf(expf(v)); }

// Pure Wave32 DPP block reduction: 5 in-register DPP ops per wave + 1 LDS broadcast pass (2 lgkmcnt-only barriers).
// Uses only sh[0 .. (blockDim.x >> 5) - 1] (8 floats = 32 B for 256-thread blocks).
__device__ __forceinline__ float block_sum(float v, float* sh) {
    v = q36_warp_sum_f32(v);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int nwaves = blockDim.x >> 5;
    if (lane == 0) sh[wave] = v;
    q36_lds_barrier();
    float r = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < nwaves) r += sh[w];
    }
    if (nwaves > 8) {
        for (int w = 8; w < nwaves; ++w) r += sh[w];
    }
    q36_lds_barrier();
    return r;
}

__device__ __forceinline__ float block_max(float v, float* sh) {
    v = q36_warp_max_f32(v);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int nwaves = blockDim.x >> 5;
    if (lane == 0) sh[wave] = v;
    q36_lds_barrier();
    float r = -INFINITY;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < nwaves) r = fmaxf(r, sh[w]);
    }
    if (nwaves > 8) {
        for (int w = 8; w < nwaves; ++w) r = fmaxf(r, sh[w]);
    }
    q36_lds_barrier();
    return r;
}

/// Orthonormal Fast Walsh-Hadamard transform of one 256-value row held one value per thread (scale 1/16, so the
/// transform is its own inverse).  Ported from include/strata/kernels/kv_q4.hpp (PR #21), the rotation that makes
/// 4-bit KV usable: it spreads a head's outlier channels over all 256 dimensions before the codes are rounded, so
/// one large value in a 32-value block no longer flattens the other 31 to zero.  Needs a 256-thread block; the row
/// must be in shared memory and every thread must reach every call.
/// RX 7800 XT Wave32 DPP hybrid: stages h=1,2,4,8,16 run purely in registers (mov_dpp + permlanex16, zero LDS),
/// and only the 3 inter-wave stages h=32,64,128 touch LDS with lgkmcnt(0)-only barriers.
__device__ __forceinline__ void fwht256_row(float* b) {
    const int i = (int) threadIdx.x;
    float v = b[i];
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    // Intra-wave stages h = 1, 2, 4, 8 via in-register DPP row_xmask
    {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
        v = (i & 1) ? (p - v) : (v + p);
    }
    {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
        v = (i & 2) ? (p - v) : (v + p);
    }
    {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
        v = (i & 4) ? (p - v) : (v + p);
    }
    {
        const float p = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
        v = (i & 8) ? (p - v) : (v + p);
    }
    // Intra-wave stage h = 16 via v_permlanex16_b32
    {
        const int vi = __float_as_int(v);
        const float p = __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false));
        v = (i & 16) ? (p - v) : (v + p);
    }
#else
    // CUDA / generic Wave32 intra-wave butterfly stages h = 1, 2, 4, 8, 16 via warp shuffle
#pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        const float p = __shfl_xor_sync(0xffffffffu, v, h);
        v = (i & h) ? (p - v) : (v + p);
    }
#endif
    // Inter-wave stages h = 32, 64, 128 via LDS with WGP-safe lgkmcnt(0) barriers
    b[i] = v;
    q36_lds_barrier();
    {
        const float p = b[i ^ 32];
        q36_lds_barrier();
        v = (i & 32) ? (p - v) : (v + p);
        b[i] = v;
        q36_lds_barrier();
    }
    {
        const float p = b[i ^ 64];
        q36_lds_barrier();
        v = (i & 64) ? (p - v) : (v + p);
        b[i] = v;
        q36_lds_barrier();
    }
    {
        const float p = b[i ^ 128];
        q36_lds_barrier();
        v = (i & 128) ? (p - v) : (v + p);
        b[i] = v * 0.0625f;
        q36_lds_barrier();
    }
}

/// y[r] = rms(x[r]) * w, one block per row of n.
__global__ void __launch_bounds__(kThreads, 4) k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads / 32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(xr[i], xr[i], s);
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
/// x[r] += y[r]; h[r] = rms(x[r]) * w (one block per row of n): the residual add and the next norm in one launch.
/// out[r * ld_out + i] = rms(x[r * ldx + ..]) * w (one block per row of n): a norm into a slice of a wider row.
__global__ void __launch_bounds__(kThreads, 4) k_rms_ld(const float* x, int ldx, const float* w, float* out, int ld_out, int n, float eps) {
    __shared__ float sh[kThreads / 32];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float* yr = out + (size_t) blockIdx.x * ld_out;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s = fmaf(xr[i], xr[i], s);
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * r * w[i];
}
__global__ void __launch_bounds__(kThreads, 4) k_add_rms(float* x, const float* y, const float* w, float* h, int n, float eps) {
    __shared__ float sh[kThreads / 32];
    float* xr = x + (size_t) blockIdx.x * n;
    const float* yr = y + (size_t) blockIdx.x * n;
    float* hr = h + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s = fmaf(v, v, s);
    }
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hr[i] = xr[i] * r * w[i];
}
/// The MoE block's end for one token row (block per row): x += sum_k w_k part_k (in pick order, FMA after the first
/// product, as native_moe_combine) + sigmoid(sgate) * shared; then, with `wn`, h = rms(x) * wn (the next layer's
/// attention norm).  Replaces combine + gate + add + rms.
__global__ void __launch_bounds__(kThreads, 4) k_moe_out(float* x, const float* parts, const int32_t* prow, const float* wts, int K_,
                          const float* shared, const float* sgate, int sg_stride, const float* wn, float* h, int n,
                          float eps) {
    if (K_ <= 0 || K_ > 16) return;
    __shared__ float sh[kThreads / 32];
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    float* xr = x + (size_t) t * n;
    if (threadIdx.x < K_)   // pick k's row: t * K + k, or its sorted row (`prow`, the prompt's MMQ order)
        pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    q36_lds_barrier();
    const float* wr = wts + (size_t) t * K_;
    const float gs = sigm(sgate[(size_t) t * sg_stride]);
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) acc = fmaf(wr[k], pk[k][i], acc);
        acc = fmaf(gs, shared[(size_t) t * n + i], acc);
        const float v = xr[i] + acc;
        xr[i] = v;
        s = fmaf(v, v, s);
    }
    if (wn == nullptr) return;
    s = block_sum(s, sh);
    const float r = rsqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) t * n + i] = xr[i] * r * wn[i];
}
/// GDN alpha and beta for T <= 8 rows in one launch, their epilogues applied: rows [0, HV) of the output are
/// softplus(alpha . x + dt) * ssm_a, rows [HV, 2 HV) sigmoid(beta . x).  Warp per row (grid (ceil(2 HV / 8), T)).
__global__ void __launch_bounds__(kThreads, 4) k_gdn_ab(const float* Wa, const float* Wb, const float* x, const float* dt, const float* ssm_a,
                         float* alpha, float* beta, int n_in, int HV) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + warp;
    if (o >= 2 * HV) return;
    const bool isb = o >= HV;
    const int r = isb ? o - HV : o;
    const float4* wr = (const float4*) ((isb ? Wb : Wa) + (size_t) r * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    acc = q36_warp_sum_f32(acc);
    if (lane != 0) return;
    if (isb) beta[(size_t) blockIdx.y * HV + r] = sigm(acc);
    else alpha[(size_t) blockIdx.y * HV + r] = softplus(acc + dt[r]) * ssm_a[r];
}
__global__ void __launch_bounds__(kThreads, 4) k_add(float* x, const float* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void __launch_bounds__(kThreads, 4) k_swiglu(const float* g, const float* u, float* h, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = silu(g[i]) * u[i];
}
/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in], n_in a multiple of 128: one warp per row, float4 loads, 8 rows per
/// block (grid (ceil(n_out / 8), T)).
__global__ void __launch_bounds__(kThreads, 4) k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = (const float4*) (W + (size_t) o * n_in);
    const float4* xr = (const float4*) (x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    acc = q36_warp_sum_f32(acc);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}
unsigned rows8(int n) { return (unsigned) ((n + 7) / 8); }
/// GDN gate / beta in place for T rows of HV: alpha -> softplus(alpha + dt) * ssm_a, beta -> sigmoid(beta).
__global__ void __launch_bounds__(kThreads, 4) k_gdn_gb(float* alpha, const float* dt, const float* ssm_a, float* beta, int HV, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= HV * T) return;
    const int h = i % HV;
    alpha[i] = softplus(alpha[i] + dt[h]) * ssm_a[h];
    beta[i] = sigm(beta[i]);
}
/// sh[t] *= sigmoid(gate[t]) (the shared expert's scalar gate), rows of n.
__global__ void __launch_bounds__(kThreads, 4) k_gate_rows(float* sh, const float* gate, int n, int T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) n * T) return;
    sh[i] *= sigm(gate[i / n]);
}

/// Batch rows (several sessions decoded in one window, one token each): row t reads and writes the cache of session
/// slot[t] at cell[t]; its rotary position is cell[t] + delta[t].  Every field null: one session, the rows are its
/// consecutive cells *pos0 + t (the prompt, a verify window, a decode step).
struct RowSel {
    const int32_t* cell = nullptr;   // device [T]
    const int32_t* slot = nullptr;   // device [T]
    const int32_t* delta = nullptr;  // device [T]
    float* const* kc = nullptr;      // device [n_sessions]: this layer's K / V base of each session
    float* const* vc = nullptr;
    float* const* ksc = nullptr;     // --kv int8 / fp4: the same, for each session's K / V scales (null otherwise)
    float* const* vsc = nullptr;
};

/// The attention layer's per-token preparation for T rows at positions *pos0 + t: q (from the [q | gate] pairs) and k
/// RMS-normed per head with their weights, NEOX RoPE over the first n_rot dims, k / v into the cache, the gate kept.
/// Rotary position of a cell: the cell itself (text) plus *rdelta (what the pictures before a text run did not use
/// of their cells, see mrope), or, with `mtab` (a request's prompt cells, device int32 [cell][3] = t, h, w), the
/// interleaved M-RoPE position (llama.cpp's IMROPE with sections 11 / 11 / 10: pair p takes stream p % 3).
/// grid (H + HKV, T), block 256 (HD <= 256).
__global__ void __launch_bounds__(kThreads, 4) k_attn_prep(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                            float* q, float* gate, float* kc, float* vc, int H, int HKV, int HD, int n_rot,
                            const int32_t* pos0, int ctx, float base, float eps, const int32_t* rdelta,
                            const int32_t* mtab, RowSel rs) {
    __shared__ float sh[kThreads / 32];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    q36_lds_barrier();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        kc[((size_t) kh * ctx + pos) * HD + i] = v;
        vc[((size_t) kh * ctx + pos) * HD + i] = vx[((size_t) t * HKV + kh) * HD + i];
    }
}

/// k_attn_prep with the cache in FP16 (--kv fp16): the same arithmetic, one conversion on each store.
/// grid (H + HKV, T), block 256.
__global__ void __launch_bounds__(kThreads, 4) k_attn_prep_h(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                              float* q, float* gate, __half* kc, __half* vc, int H, int HKV, int HD, int n_rot,
                              const int32_t* pos0, int ctx, float base, float eps, const int32_t* rdelta,
                              const int32_t* mtab, RowSel rs) {
    __shared__ float sh[kThreads / 32];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = (__half*) rs.kc[rs.slot[t]];
        vc = (__half*) rs.vc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    if (i < HD) buf[i] = v0 * r * (isq ? qw[i] : kw[i]);
    q36_lds_barrier();
    if (i >= HD) return;
    float v = buf[i];
    const int half = n_rot / 2;
    if (i < n_rot) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        q[((size_t) t * H + head) * HD + i] = v;
        gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
    } else {
        const int kh = head - H;
        const size_t idx = ((size_t) kh * ctx + pos) * HD + i;
        kc[idx] = __float2half(v);
        vc[idx] = __float2half(vx[((size_t) t * HKV + kh) * HD + i]);
    }
}

/// k_attn_prep with the cache in INT8 (--kv int8): one scale per (KV head, cell), symmetric, from the row's largest
/// magnitude (so 127 is the row's own peak: no clipping by construction).  grid (H + HKV, T), block 256.
__global__ void __launch_bounds__(kThreads, 4) k_attn_prep_q8(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                               float* q, float* gate, int8_t* kc, int8_t* vc, float* ksc, float* vsc, int H, int HKV,
                               int HD, int n_rot, const int32_t* pos0, int ctx, float base, float eps,
                               const int32_t* rdelta, const int32_t* mtab, RowSel rs) {
    __shared__ float sh[kThreads / 32];
    __shared__ float buf[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = (int8_t*) rs.kc[rs.slot[t]];
        vc = (int8_t*) rs.vc[rs.slot[t]];
        ksc = rs.ksc[rs.slot[t]];
        vsc = rs.vsc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    buf[i] = i < HD ? v0 * r * (isq ? qw[i] : kw[i]) : 0.f;
    q36_lds_barrier();
    float v = i < HD ? buf[i] : 0.f;
    const int half = n_rot / 2;
    if (i < n_rot && i < HD) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        if (i < HD) {
            q[((size_t) t * H + head) * HD + i] = v;
            gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
        }
    } else {
        const int kh = head - H;
        const size_t idx = ((size_t) kh * ctx + pos) * HD + i;
        const size_t sl = (size_t) kh * ctx + pos;
        const float vv = i < HD ? vx[((size_t) t * HKV + kh) * HD + i] : 0.f;
        float sk = block_max(fabsf(v), sh);
        sk = (sk > 1e-30f && isfinite(sk)) ? sk / 127.f : 1.f;
        if (i < HD) kc[idx] = (int8_t) __float2int_rn(v / sk);
        if (i == 0) ksc[sl] = sk;
        float sv = block_max(fabsf(vv), sh);
        sv = (sv > 1e-30f && isfinite(sv)) ? sv / 127.f : 1.f;
        if (i < HD) vc[idx] = (int8_t) __float2int_rn(vv / sv);
        if (i == 0) vsc[sl] = sv;
    }
}

/// k_attn_prep with the cache in 4 bits (--kv fp4, q4_0 style): one fp16 scale per 32 values, and a warp covers
/// exactly one 32-value block of a row, so the block's peak is a warp shuffle.  The row is rotated into the Hadamard
/// basis first (fwht256_row, ported from kv_q4.hpp) — without it a single outlier channel flattens the other 31
/// values of its block to zero and the cache is useless.  grid (H + HKV, T), block 256.
__global__ void __launch_bounds__(kThreads, 2) k_attn_prep_q4(const float* qg, const float* kx, const float* vx, const float* qw, const float* kw,
                               float* q, float* gate, int8_t* kc, int8_t* vc, __half* ksc, __half* vsc, int H, int HKV,
                               int HD, int n_rot, const int32_t* pos0, int ctx, float base, float eps,
                               const int32_t* rdelta, const int32_t* mtab, RowSel rs) {
    __shared__ float sh[kThreads / 32];
    __shared__ float buf[256], kb[256], vb[256];
    const int head = blockIdx.x, t = blockIdx.y;
    const int pos = rs.cell ? rs.cell[t] : *pos0 + t;
    const int dl = rs.delta ? rs.delta[t] : (rdelta ? *rdelta : 0);
    if (rs.kc) {
        kc = (int8_t*) rs.kc[rs.slot[t]];
        vc = (int8_t*) rs.vc[rs.slot[t]];
        ksc = (__half*) rs.ksc[rs.slot[t]];
        vsc = (__half*) rs.vsc[rs.slot[t]];
    }
    const bool isq = head < H;
    const float* src = isq ? qg + ((size_t) t * H + head) * 2 * HD : kx + ((size_t) t * HKV + head - H) * HD;
    const int i = threadIdx.x;
    const float v0 = i < HD ? src[i] : 0.f;
    const float s = block_sum(v0 * v0, sh);
    const float r = rsqrtf(s / (float) HD + eps);
    buf[i] = i < HD ? v0 * r * (isq ? qw[i] : kw[i]) : 0.f;
    q36_lds_barrier();
    float v = i < HD ? buf[i] : 0.f;
    const int half = n_rot / 2;
    if (i < n_rot && i < HD) {
        const int p = i < half ? i : i - half;
        const int rp = mtab ? __ldg(mtab + (size_t) pos * 3 + p % 3) : pos + dl;
        const float theta = (float) rp * powf(base, -2.0f * (float) p / (float) n_rot);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        v = i < half ? buf[i] * cs - buf[i + half] * sn : buf[i - half] * sn + buf[i] * cs;
    }
    if (isq) {
        if (i < HD) {
            q[((size_t) t * H + head) * HD + i] = v;
            gate[((size_t) t * H + head) * HD + i] = qg[((size_t) t * H + head) * 2 * HD + HD + i];
        }
    } else {
        const int kh = head - H, lane = i & 31;
        kb[i] = i < HD ? v : 0.f;
        vb[i] = i < HD ? vx[((size_t) t * HKV + kh) * HD + i] : 0.f;
        // always, for both: unrotated 4-bit codes are not offered.  K and V are rotated here, the query the same
        // way (<Hq,Hk> = <q,k>), and the output (a mix of rotated V) is rotated back on the way out.
        fwht256_row(kb);
        fwht256_row(vb);
        v = kb[i];
        const float vv = vb[i];
        const size_t base = (size_t) kh * ctx + pos;
        float amk = fabsf(v);
        amk = q36_warp_max_f32(amk);
        const float sk = (amk > 1e-6f && isfinite(amk)) ? amk / 7.f : 1.f;
        const int qk = max(-8, min(7, __float2int_rn(v / sk)));
        const int qkp = q36_warp_pair_hi_i32(qk);
        if (i < HD && (lane & 1) == 0) kc[base * (size_t) (HD / 2) + (size_t) (i >> 1)] = (int8_t) ((qk & 0xF) | ((qkp & 0xF) << 4));
        if (i < HD && lane == 0) ksc[base * (size_t) (HD / 32) + (size_t) (i >> 5)] = __float2half(sk);
        float amv = fabsf(vv);
        amv = q36_warp_max_f32(amv);
        const float sv = (amv > 1e-6f && isfinite(amv)) ? amv / 7.f : 1.f;
        const int qv = max(-8, min(7, __float2int_rn(vv / sv)));
        const int qvp = q36_warp_pair_hi_i32(qv);
        if (i < HD && (lane & 1) == 0) vc[base * (size_t) (HD / 2) + (size_t) (i >> 1)] = (int8_t) ((qv & 0xF) | ((qvp & 0xF) << 4));
        if (i < HD && lane == 0) vsc[base * (size_t) (HD / 32) + (size_t) (i >> 5)] = __float2half(sv);
    }
}

/// Split-K attention, one block per (chunk of 256 cells, query row): query row qi = t * H + h (t from t0) sees the
/// cells [0, *pos0 + t].  Writes the chunk's partial accumulator, max and sum; chunks past the query's cells write
/// nothing (the merge stops before them).  grid (n_chunk, n_rows), block 256, HD == 256.
__global__ void __launch_bounds__(kChunkCells, 2) k_attn_part(const float* q, const float* kc, const float* vc, const int32_t* pos0, int t0, int H,
                            int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads / 32];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kc) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    q36_lds_barrier();
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos) {
        const float4* kp4 = reinterpret_cast<const float4*>(kc + ((size_t) kvh * ctx + p) * HD);
        const float4* qs4 = reinterpret_cast<const float4*>(qs);
        float a = 0.f;
#pragma unroll 8
        for (int i = 0; i < HD / 4; ++i) {
            const float4 qv = qs4[i], kv = kp4[i];
            a = fmaf(qv.x, kv.x, a);
            a = fmaf(qv.y, kv.y, a);
            a = fmaf(qv.z, kv.z, a);
            a = fmaf(qv.w, kv.w, a);
        }
        s = a * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const float* vp = vc + ((size_t) kvh * ctx + p0) * HD + j;
    for (int k = 0; k < n; ++k) acc = fmaf(sc[k], vp[(size_t) k * HD], acc);
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}
/// k_attn_part with the cache in FP16 (--kv fp16): the reader has to match the store, so the half cells are used where
/// they lie (no copy back to fp32).
__global__ void __launch_bounds__(kChunkCells, 2) k_attn_part16(const float* q, const __half* kc, const __half* vc, const int32_t* pos0, int t0, int H,
                              int HKV, int ctx, float scale, int n_chunk, float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads / 32];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kc) {
        kc = (const __half*) rs.kc[rs.slot[t]];
        vc = (const __half*) rs.vc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    q36_lds_barrier();
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos) {
        const __half2* kp2 = reinterpret_cast<const __half2*>(kc + ((size_t) kvh * ctx + p) * HD);
        const float2* qs2 = reinterpret_cast<const float2*>(qs);
        float a = 0.f;
#pragma unroll 8
        for (int i = 0; i < HD / 2; ++i) {
            const float2 qv = qs2[i];
            const float2 kv = __half22float2(kp2[i]);
            a = fmaf(qv.x, kv.x, a);
            a = fmaf(qv.y, kv.y, a);
        }
        s = a * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const __half* vp = vc + ((size_t) kvh * ctx + p0) * HD + j;
    for (int k = 0; k < n; ++k) acc = fmaf(sc[k], __half2float(vp[(size_t) k * HD]), acc);
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}

/// k_attn_part with the cache in INT8 (--kv int8): the row's scale comes out of the dot product (K) or out of the
/// weight (V), so the arithmetic stays float where it matters.
__global__ void __launch_bounds__(kChunkCells, 2) k_attn_part8(const float* q, const int8_t* kc, const int8_t* vc, const float* ksc, const float* vsc,
                             const int32_t* pos0, int t0, int H, int HKV, int ctx, float scale, int n_chunk,
                             float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads / 32];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kc) {
        kc = (const int8_t*) rs.kc[rs.slot[t]];
        vc = (const int8_t*) rs.vc[rs.slot[t]];
        ksc = rs.ksc[rs.slot[t]];
        vsc = rs.vsc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    q36_lds_barrier();
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos) {
        const char4* kp4 = reinterpret_cast<const char4*>(kc + ((size_t) kvh * ctx + p) * HD);
        const float4* qs4 = reinterpret_cast<const float4*>(qs);
        float a = 0.f;
#pragma unroll 8
        for (int i = 0; i < HD / 4; ++i) {
            const float4 qv = qs4[i];
            const char4 kv = kp4[i];
            a = fmaf(qv.x, (float) kv.x, a);
            a = fmaf(qv.y, (float) kv.y, a);
            a = fmaf(qv.z, (float) kv.z, a);
            a = fmaf(qv.w, (float) kv.w, a);
        }
        s = a * ksc[(size_t) kvh * ctx + p] * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const int8_t* vp = vc + ((size_t) kvh * ctx + p0) * HD + j;
    const float* vs = vsc + (size_t) kvh * ctx + p0;
    for (int k = 0; k < n; ++k) acc = fmaf(sc[k] * vs[k], (float) vp[(size_t) k * HD], acc);
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = acc;
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}

/// k_attn_part with the cache in 4 bits (--kv fp4, q4_0 style): one fp16 scale per 32-value block.
__global__ void __launch_bounds__(kChunkCells, 2) k_attn_part4(const float* q, const int8_t* kc, const int8_t* vc, const __half* ksc, const __half* vsc,
                             const int32_t* pos0, int t0, int H, int HKV, int ctx, float scale, int n_chunk,
                             float* pacc, float* pm, float* pl, RowSel rs) {
    constexpr int HD = 256;
    __shared__ float qs[HD], sc[kChunkCells], sh[kThreads / 32], ob[HD];
    const int c = blockIdx.x, row = blockIdx.y;
    const int t = t0 + row / H, h = row % H, kvh = h / (H / HKV);
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    if (rs.kc) {
        kc = (const int8_t*) rs.kc[rs.slot[t]];
        vc = (const int8_t*) rs.vc[rs.slot[t]];
        ksc = (const __half*) rs.ksc[rs.slot[t]];
        vsc = (const __half*) rs.vsc[rs.slot[t]];
    }
    const int p0 = c * kChunkCells;
    if (p0 >= npos) return;
    const int j = threadIdx.x;
    qs[j] = q[((size_t) t * H + h) * HD + j];
    fwht256_row(qs);   // the query into the Hadamard basis too: <Hq, Hk> = <q, k>, so the scores are unchanged
    const int p = p0 + j;
    float s = -INFINITY;
    if (p < npos) {
        const int8_t* kp = kc + ((size_t) kvh * ctx + p) * (HD / 2);
        const __half* ksp = ksc + ((size_t) kvh * ctx + p) * (HD / 32);
        float a = 0.f;
        for (int b = 0; b < HD / 32; ++b) {
            const float bs = __half2float(ksp[b]);
            const int8_t* pk = kp + b * 16;
            float ba = 0.f;
#pragma unroll
            for (int t2 = 0; t2 < 16; ++t2) {
                const int by = (int) (unsigned char) pk[t2];
                int lo = by & 0xF, hi = (by >> 4) & 0xF;
                if (lo > 7) lo -= 16;
                if (hi > 7) hi -= 16;
                const int i0 = b * 32 + t2 * 2;
                ba = fmaf(qs[i0], (float) lo, ba);
                ba = fmaf(qs[i0 + 1], (float) hi, ba);
            }
            a = fmaf(ba, bs, a);
        }
        s = a * scale;
    }
    const float m = block_max(s, sh);
    const float e = p < npos ? expf(s - m) : 0.f;
    sc[j] = e;
    const float l = block_sum(e, sh);
    const int n = min(kChunkCells, npos - p0);
    float acc = 0.f;
    const int8_t* vp = vc + ((size_t) kvh * ctx + p0) * (HD / 2);
    const __half* vs = vsc + ((size_t) kvh * ctx + p0) * (HD / 32);
    for (int k = 0; k < n; ++k) {
        const int by = (int) (unsigned char) vp[(size_t) k * (HD / 2) + (j >> 1)];
        int nib = (by >> ((j & 1) * 4)) & 0xF;
        if (nib > 7) nib -= 16;
        acc = fmaf(sc[k] * __half2float(vs[(size_t) k * (HD / 32) + (j >> 5)]), (float) nib, acc);
    }
    ob[j] = acc;
    fwht256_row(ob);   // back out of the Hadamard basis: the output is a mix of rotated V and H is its own inverse
    const size_t o = (size_t) row * n_chunk + c;
    pacc[o * HD + j] = ob[j];
    if (j == 0) {
        pm[o] = m;
        pl[o] = l;
    }
}

/// The chunks merged, times sigmoid(gate): grid (n_rows), block HD.
__global__ void __launch_bounds__(256, 4) k_attn_merge(const float* pacc, const float* pm, const float* pl, const float* gate,
                             const int32_t* pos0, int t0, int H, int n_chunk, float* out, RowSel rs) {
    constexpr int HD = 256;
    const int row = blockIdx.x, t = t0 + row / H, h = row % H, d = threadIdx.x;
    const int npos = (rs.cell ? rs.cell[t] : *pos0 + t) + 1;
    const int nc = min(n_chunk, max(0, (npos + kChunkCells - 1) / kChunkCells));
    float M = -INFINITY;
    for (int c = 0; c < nc; ++c) M = fmaxf(M, pm[(size_t) row * n_chunk + c]);
    float num = 0.f, den = 0.f;
    if (isfinite(M)) {
        for (int c = 0; c < nc; ++c) {
            const size_t o = (size_t) row * n_chunk + c;
            const float pm_c = pm[o];
            if (!isfinite(pm_c)) continue;
            const float w = expf(pm_c - M);
            num = fmaf(w, pacc[o * HD + d], num);
            den = fmaf(w, pl[o], den);
        }
    }
    const size_t gi = ((size_t) t * H + h) * HD + d;
    out[gi] = den > 0.f ? (num / den) * sigm(gate[gi]) : 0.f;
}
