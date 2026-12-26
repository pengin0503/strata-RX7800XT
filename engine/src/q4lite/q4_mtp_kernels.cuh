// src/q4lite/q4_mtp_kernels.cuh - MTP device kernels, Impl state, lifecycle, and body() split from q4_mtp.cu.
#pragma once

#include "../common/device_math.cuh"

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {

bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

// ---- RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) helpers & opt-in Wave32 toggle (default OFF, ΔKLD = 0.0 when unset)
inline bool mtp_dev_is_warp32(int dev) {
    static std::atomic<int> cache[64];
    const int d = dev < 0 ? 0 : dev;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    cudaDeviceProp prop{};
    const bool ok = cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.warpSize == 32;
    if (d < 64) cache[d].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

inline bool mtp_wave32_enabled() {
    if (!env_is_one("STRATA_Q4_MTP_WAVE32")) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    return mtp_dev_is_warp32(dev);
}

// Opt-in 16 GiB RX 7800 XT tight MTP VRAM mode (default OFF; dynamic env lookup, never static-cached).
inline bool mtp_vram_tight_enabled() {
    return env_is_one("STRATA_MTP_VRAM_TIGHT");
}

inline bool is_aligned16(const void* ptr) {
    return strata::src_common::is_aligned16(ptr);
}

__device__ __forceinline__ void mtp_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// Cached global read for small resident weights (w_up <= 2 MiB stays hot in RX 7800 XT 64 MiB MALL; avoids slc=1 nontemporal bypass).
__device__ __forceinline__ float mtp_cached_f32(const float* p) {
#if defined(__CUDA_ARCH__) && !defined(__HIP_PLATFORM_AMD__)
    return __ldg(p);
#else
    return *p;
#endif
}

// 32-lane sub-wave reduction: canonical Wave32 DPP (permlanex16 + sum-safe row_xmask) on gfx11/gfx12, warp shuffle on CUDA/Wave64 HIP.
__device__ __forceinline__ float mtp_warp32_reduce_sum(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

// 2-stage Wave32 block-256 RMS inverse: 8 wave partials -> Wave 0 DPP sum -> single rsqrtf -> uniform LDS broadcast from sh[0].
__device__ __forceinline__ float mtp_block256_rms_inv_w32(float acc, float* sh, float inv_dim, float eps) {
    acc = mtp_warp32_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    mtp_lds_barrier();
    if (threadIdx.x < 32) {
        float w = (threadIdx.x < 8) ? sh[threadIdx.x] : 0.0f;
        w = mtp_warp32_reduce_sum(w);
        if (threadIdx.x == 0) sh[0] = rsqrtf(w * inv_dim + eps);
    }
    mtp_lds_barrier();
    return sh[0];
}

// ---- small kernels
// out[r][i] = x[r][i] * rsqrt(mean_i x[r][i]^2 + eps) * w[i]   (w = 1 + raw weight; one block per row, any dim)
__global__ void __launch_bounds__(256, 4) rms_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    alignas(16) __shared__ float sh[8];
    const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) acc += xr[i] * xr[i];
    acc = mtp_warp32_reduce_sum(acc);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = acc;
    mtp_lds_barrier();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
        sh[0] = rsqrtf(tot / static_cast<float>(dim) + eps);
    }
    mtp_lds_barrier();
    const float inv = sh[0];
    float* o = out + static_cast<size_t>(blockIdx.x) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) o[i] = xr[i] * inv * w[i];
}
// Opt-in Wave32 vectorized RMSNorm (STRATA_Q4_MTP_WAVE32=1): 128-bit float4 I/O; single-pass register-cached for dim == 2048 (zero local-array spills).
__global__ void __launch_bounds__(256, 4) rms_rows_w32_kernel(const float* __restrict__ x, const float* __restrict__ w, int dim, float eps, float* __restrict__ out) {
    alignas(16) __shared__ float sh[8];
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(blockIdx.x) * dim);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(out + static_cast<size_t>(blockIdx.x) * dim);
    const int dim4 = dim >> 2;
    if (dim == 2048) {
        const float4 v0 = x4[threadIdx.x];
        const float4 v1 = x4[threadIdx.x + 256];
        const float acc = (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w)
                        + (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w);
        const float inv = mtp_block256_rms_inv_w32(acc, sh, 1.0f / 2048.0f, eps);
        const float4 ww0 = w4[threadIdx.x];
        const float4 ww1 = w4[threadIdx.x + 256];
        o4[threadIdx.x] = make_float4(v0.x * inv * ww0.x, v0.y * inv * ww0.y, v0.z * inv * ww0.z, v0.w * inv * ww0.w);
        o4[threadIdx.x + 256] = make_float4(v1.x * inv * ww1.x, v1.y * inv * ww1.y, v1.z * inv * ww1.z, v1.w * inv * ww1.w);
        return;
    }
    if (dim == 8192) {
        float4 vx[8];
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            vx[k] = x4[threadIdx.x + k * 256];
            acc += (vx[k].x * vx[k].x + vx[k].y * vx[k].y) + (vx[k].z * vx[k].z + vx[k].w * vx[k].w);
        }
        const float inv = mtp_block256_rms_inv_w32(acc, sh, 1.0f / 8192.0f, eps);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 ww = w4[threadIdx.x + k * 256];
            o4[threadIdx.x + k * 256] = make_float4(vx[k].x * inv * ww.x, vx[k].y * inv * ww.y, vx[k].z * inv * ww.z, vx[k].w * inv * ww.w);
        }
        return;
    }
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim4; i += 256) {
        const float4 v = x4[i];
        acc += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    const float inv = mtp_block256_rms_inv_w32(acc, sh, 1.0f / static_cast<float>(dim), eps);
    for (int i = threadIdx.x; i < dim4; i += 256) {
        const float4 v = x4[i];
        const float4 ww = w4[i];
        o4[i] = make_float4(v.x * inv * ww.x, v.y * inv * ww.y, v.z * inv * ww.z, v.w * inv * ww.w);
    }
}
// R[t][c][d] = h2[t][c][d] + e2[t][d]      grid (ceil(hc*D/256), n)
__global__ void __launch_bounds__(256, 4) add_bcast_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= hc * D) return;
    const size_t at = static_cast<size_t>(t) * hc * D + i;
    R[at] = h2[at] + e2[static_cast<size_t>(t) * D + (i % D)];
}
// Opt-in Wave32 vectorized broadcast add (STRATA_Q4_MTP_WAVE32=1): removes runtime % D, reuses e2[t][d4] across hc streams, 128-bit float4 I/O.
__global__ void __launch_bounds__(256, 4) add_bcast_w32_kernel(const float* __restrict__ h2, const float* __restrict__ e2, int hc, int D, float* __restrict__ R) {
    const int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = blockIdx.y;
    const float4 ev = reinterpret_cast<const float4*>(e2 + static_cast<size_t>(t) * D)[d4];
    const size_t t_base = static_cast<size_t>(t) * hc * D;
    for (int c = 0; c < hc; ++c) {
        const size_t off = t_base + static_cast<size_t>(c) * D;
        const float4 hv = reinterpret_cast<const float4*>(h2 + off)[d4];
        reinterpret_cast<float4*>(R + off)[d4] = make_float4(hv.x + ev.x, hv.y + ev.y, hv.z + ev.z, hv.w + ev.w);
    }
}
__global__ void __launch_bounds__(256, 2) clamp_ids_kernel(const int* __restrict__ ids, int limit, int n, int* __restrict__ out) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = (ids[i] >= 0 && ids[i] < limit) ? ids[i] : 0;
}
__global__ void __launch_bounds__(32, 1) gather_token_kernel(const int* __restrict__ ids, const int* __restrict__ idx, int count, int* __restrict__ out) {
    if (threadIdx.x == 0) {
        const int i = *idx;
        *out = (i >= 0 && i < count) ? ids[i] : 0;
    }
}
__device__ __forceinline__ float mtp_safe_sigmoid(float x) {
    return strata::src_common::safe_sigmoid_88(x);
}
__device__ __forceinline__ float mtp_safe_silu(float x) {
    return strata::src_common::safe_silu_88(x);
}
__global__ void __launch_bounds__(256, 4) swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { out[i] = mtp_safe_silu(g[i]) * u[i]; }
}
// Opt-in Wave32 vectorized SwiGLU (STRATA_Q4_MTP_WAVE32=1): 128-bit float4 loads/stores, bit-identical math.
__global__ void __launch_bounds__(256, 4) swiglu_w32_kernel(const float* __restrict__ g, const float* __restrict__ u, int n4, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 gv = reinterpret_cast<const float4*>(g)[i];
    const float4 uv = reinterpret_cast<const float4*>(u)[i];
    reinterpret_cast<float4*>(out)[i] = make_float4(
        mtp_safe_silu(gv.x) * uv.x,
        mtp_safe_silu(gv.y) * uv.y,
        mtp_safe_silu(gv.z) * uv.z,
        mtp_safe_silu(gv.w) * uv.w);
}
// Opt-in Wave32 fused hc_down_act + w_up GEMV + hc_mix (STRATA_Q4_MTP_WAVE32=1):
// 1 Wave32 per output feature d, coalesced reads of w_up along hc_rank, zero LDS bank conflicts on st[256], eliminates u[n, hc*D] global traffic (3 launches -> 1).
__global__ void __launch_bounds__(256, 4) hc_up_mix_f32_w32_kernel(
    const float* __restrict__ w_up, const float* __restrict__ t_in, const float* __restrict__ hn,
    int hc, int D, int hc_rank, float* __restrict__ xout) {
    alignas(16) __shared__ float st[256];
    alignas(16) __shared__ float s_out[8];
    const int tok = blockIdx.y;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* t_row = t_in + static_cast<size_t>(tok) * hc_rank;
    for (int r = threadIdx.x; r < hc_rank; r += 256) {
        const float v = t_row[r] * inv_hc;
        st[r] = mtp_safe_silu(v);
    }
    mtp_lds_barrier();
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = blockIdx.x * 8;
    const int d = d0 + wid;
    if (d < D) {
        const size_t tok_hd = static_cast<size_t>(tok) * hc * D;
        const bool vec4_rank = (hc_rank & 3) == 0;
        const int r4_end = hc_rank >> 2;
        const float4* st4 = reinterpret_cast<const float4*>(st);
        float mix = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t row = static_cast<size_t>(c) * D + d;
            const float* w_row = w_up + row * hc_rank;
            float uv = 0.0f;
            if (vec4_rank && ((reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u)) {
                const float4* w4 = reinterpret_cast<const float4*>(w_row);
                for (int r4 = lane; r4 < r4_end; r4 += 32) {
                    const float4 wv = w4[r4];
                    const float4 sv = st4[r4];
                    uv = fmaf(wv.x, sv.x, uv);
                    uv = fmaf(wv.y, sv.y, uv);
                    uv = fmaf(wv.z, sv.z, uv);
                    uv = fmaf(wv.w, sv.w, uv);
                }
            } else {
                for (int r = lane; r < hc_rank; r += 32) uv = fmaf(mtp_cached_f32(w_row + r), st[r], uv);
            }
            uv = mtp_warp32_reduce_sum(uv);
            if (lane == 0) {
                const float sig = mtp_safe_sigmoid(uv);
                mix += sig * hn[tok_hd + row];
            }
        }
        if (lane == 0) s_out[wid] = mix * inv_hc;
    }
    mtp_lds_barrier();
    float* dst = xout + static_cast<size_t>(tok) * D + d0;
    if (d0 + 7 < D && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
        if (threadIdx.x < 2) {
            *reinterpret_cast<float4*>(dst + threadIdx.x * 4) = *reinterpret_cast<const float4*>(s_out + threadIdx.x * 4);
        }
    } else if (threadIdx.x < 8 && d0 + threadIdx.x < D) {
        dst[threadIdx.x] = s_out[threadIdx.x];
    }
}

}  // namespace

struct Q4Mtp::Impl {
    struct Hc { const float *norm = nullptr, *down = nullptr, *up = nullptr, *inject = nullptr; };
    Q4Cfg c;
    int device = 0;
    // weights (fp32)
    float* warena = nullptr;
    size_t warena_bytes = 0;
    const float *emb_n1 = nullptr, *hid_n1 = nullptr, *fc_emb = nullptr, *fc_hid = nullptr;
    Hc ahc, mhc, fhc;
    const float *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w_ix = nullptr;
    const float *router = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr, *sh_gate = nullptr;
    float* gamma = nullptr;     // q_g | k_g | ixq_g | ixk_g (1 + w)
    AttnWeights aw;
    // experts
    uint8_t* sec4 = nullptr;
    ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    uint64_t expert_bytes = 0;
    // runtime
    const GpuModel* tgt = nullptr;
    cudaStream_t s = nullptr;
    int M = 0, max_ctx = 0;
    int last_n = 0;
    AttnShape as;
    AttnState ast;
    AttnScratch asc;
    AttnOptions aopt;
    void* arena = nullptr;      // scratch + KV
    size_t arena_bytes = 0;
    int* d_ids = nullptr;
    int* d_arg = nullptr;
    float *E = nullptr, *Ex = nullptr, *en = nullptr, *e2 = nullptr, *HN = nullptr, *H2 = nullptr, *Rm = nullptr, *hn = nullptr, *u = nullptr, *t = nullptr, *raw = nullptr, *x = nullptr,
          *y = nullptr, *xr = nullptr, *pq = nullptr, *pk = nullptr, *pv = nullptr, *pix = nullptr, *po = nullptr, *rlog = nullptr, *rw = nullptr, *shg = nullptr, *shu = nullptr,
          *sha = nullptr, *shy = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr, *lg = nullptr, *xlast = nullptr;
    int* ridx = nullptr;
    int* moe_ctr = nullptr;
    gpu::GroupWork gw;
    bool have_gw = false;
    double load_seconds = 0;
    std::map<std::string, double> prof;
    long prof_calls = 0;
    // graph-based speculative cycle
    AttnWinDev win;
    AttnVerifyBuf vb;
    int K = 2;
    KvElastic kv_el;
    bool use_kv_el = false;
    bool ensure_kv(int need_cells, std::string& err) {
        if (!use_kv_el) return true;
        if (need_cells > max_ctx) { err = "MTP elastic KV: context full"; return false; }
        const int64_t want = std::max<int64_t>(need_cells, 0);
        if (want <= kv_el.cells_mapped()) return true;
        return kv_el.ensure(want, err);
    }
    bool use_graphs = true;
    int head_rows = 0;              // 0: the full vocabulary
    // embed_tokens on the host (12 GB cards): the drafter keeps its own device copy of the first emb_rows rows (S8_K); other ids embed as id 0 (only the draft quality suffers)
    uint8_t* emb_dev = nullptr;
    int emb_rows = 0;
    int* d_embids = nullptr;
    DevMat screen;                  // the owner's 64K screen head (S4_K [65536, 2048], Section 2 of the target file) + its token ids
    int* d_screen_ids = nullptr;
    void* screen_buf = nullptr;
    int* d_screen_idx = nullptr;
    int screen_rows = 0;
    bool use_screen = false;
    bool subset_active = true;
    float* Rsel = nullptr;          // [hc*D] the drafter's residual streams of the selected row (input of the next draft step)
    int *d_dr = nullptr, *d_pn = nullptr, *d_pos = nullptr, *d_report = nullptr;
    float* d_conf = nullptr;        // [8] the draft head's top-1 probability of each draft of the round (--mtp-conf)
    float* conf_dst = nullptr;       // where the next head pass writes its confidence (nullptr: not computed)
    int* h_report = nullptr;        // pinned
    int* h_ids = nullptr;           // pinned staging [M + 1]: h_ids[0..M-1], h_arg = h_ids + M
    int* h_arg = nullptr;
    cudaEvent_t ev_ids_done = nullptr;
    bool h_ids_inflight = false;
    struct RoundEnv {
        bool valid = false;
        bool w32 = false;
        bool q4_fused_on = true;
        int q4_fused_blk = 4;
    } round_env;
    void reset_round_env() { round_env.valid = false; }
    const RoundEnv& get_round_env() {
        if (!round_env.valid) {
            round_env.w32 = mtp_wave32_enabled();
            round_env.q4_fused_on = strata::core::resolve_fusion_flag("STRATA_Q4_FUSED", /*fallback_mega_fuse=*/true);
            round_env.q4_fused_blk = std::max(1, env_int("Q4_FUSED_BLK", 4));
            round_env.valid = true;
        }
        return round_env;
    }
    cudaGraphExec_t gstep[9] = {nullptr}, gref[17] = {nullptr}, gref_t[17] = {nullptr};
    int gstate_ref_t[17] = {0};
    int tail = 0;                   // --mtp-tail T: refresh only the last T kept rows of a window (0 = all rows, as before)
    int tail_cap = 0;               // allocated row capacity of d_Rtail
    bool vram_tight = false;        // opt-in STRATA_MTP_VRAM_TIGHT=1 (phase-disjoint scratch union)
    float* d_Rtail = nullptr;       // [tail_cap][hc*D] the tail rows
    int* d_aux = nullptr;           // [2]: position of the first tail row, rows kept among the T
    int gstate_step[9] = {0}, gstate_ref[17] = {0};

    template <class SecFn>
    bool body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, SecFn&& sec, std::string& err);
    bool draft_step(int j, std::string& err);
    template <class BodyFn>
    bool run_graph(cudaGraphExec_t& ge, int& state, BodyFn&& body_fn, std::string& err);

    void hc_read(const Hc& w, const float* R, int n, bool inject, float* xout, bool w32) {
        gpu::hc_norm(R, w.norm, n, c.hc, c.D, c.eps, hn, s);
        L::gemv_f32(w.down, c.hc_rank, c.hcD(), hn, n, t, s);
        if (w32 && c.hc_rank <= 256) {
            hc_up_mix_f32_w32_kernel<<<dim3((c.D + 7) >> 3, n), 256, 0, s>>>(w.up, t, hn, c.hc, c.D, c.hc_rank, xout);
        } else {
            gpu::hc_down_act(t, n, c.hc_rank, c.hc, s);
            L::gemv_f32(w.up, c.hcD(), c.hc_rank, t, n, u, s);
            gpu::hc_mix(u, hn, n, c.hc, c.D, xout, s);
        }
        if (inject) L::gemv_f32(w.inject, c.hc, c.hcD(), hn, n, raw, s);
    }
    void moe_routed(int n, bool q4_fused_on, int q4_fused_blk) {
        const int P = n * c.top_k;
        if (n == 1 && q4_fused_on && moe_ctr && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
            gpu::moe_experts_fused(sec4, d_experts, 0, ridx, c.top_k, c.D, c.I_moe, xr, 0.0f, false, gu, ye, moe_ctr, slab_tab, s, q4_fused_blk);
        } else if (n >= 16 && have_gw) {
            gpu::grouped_route(gw, ridx, P, s);
            gpu::grouped_gu(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, xr, gu, s);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::grouped_dn(gw, sec4, d_experts, 0, slab_tab, P, c.top_k, c.D, c.I_moe, act, ye, s);
        } else {
            gpu::moe_gu(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, xr, false, gu, s, slab_tab);
            gpu::moe_act(sec4, d_experts, 0, ridx, gu, n, c.top_k, c.I_moe, 0.0f, false, act, false, s, slab_tab);
            gpu::moe_dn(sec4, d_experts, 0, ridx, n, c.top_k, c.n_exp, c.D, c.I_moe, act, false, ye, s, slab_tab);
        }
    }
};

Q4Mtp::Q4Mtp() : p_(new Impl) {}
Q4Mtp::~Q4Mtp() { destroy(); }

namespace {
// reads a Section 1 tensor as fp32 (BF16 / F32), optionally + 1 (norm weights stored raw)
bool read_vec(const Q4File& f, const std::string& name, int64_t numel, float add, std::vector<float>& v, std::string& err) {
    const TensorInfo* t = f.man().find(name);
    if (!t) { err = "the MTP file has no tensor " + name; return false; }
    if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
    if (!f.read_float(*t, 1, v, err)) return false;
    if (add != 0.0f) for (float& x : v) x += add;
    return true;
}
}  // namespace

bool Q4Mtp::load(const Q4File& f, int device, std::string& err) {
    destroy();
    Impl& I = *p_;
    const auto t0 = std::chrono::steady_clock::now();
    I.c = f.cfg();
    I.device = device;
    const Q4Cfg& c = I.c;
    if (!cu_ok(cudaSetDevice(device), "cudaSetDevice", err)) return false;
    if (f.man().shard_role.rfind("mtp", 0) != 0) { err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')"; return false; }
    // ---- trunk: one fp32 arena
    struct Item { std::string name; int64_t numel; float add; const float** dst; };
    const std::string a = "mtp.layers.0.attn_hyper_connection.", m = "mtp.layers.0.mlp_hyper_connection.", fh = "mtp.hyper_connection_mixer.", sa = "mtp.layers.0.self_attn.", ml = "mtp.layers.0.mlp.";
    const int64_t D = c.D, HD = c.hcD(), R = c.hc_rank;
    std::vector<Item> items = {
        {"mtp.pre_fc_norm_embedding.weight", D, 1.0f, &I.emb_n1}, {"mtp.pre_fc_norm_hidden.weight", HD, 1.0f, &I.hid_n1},
        {"mtp.fc_embedding.weight", D * D, 0, &I.fc_emb}, {"mtp.fc_hidden.weight", D * D, 0, &I.fc_hid},
        {a + "hc_norm.weight", HD, 0, &I.ahc.norm}, {a + "input_mix_weight_down.weight", R * HD, 0, &I.ahc.down}, {a + "input_mix_weight_up.weight", R * HD, 0, &I.ahc.up},
        {a + "block_inject_weight.weight", c.hc * HD, 0, &I.ahc.inject},
        {m + "hc_norm.weight", HD, 0, &I.mhc.norm}, {m + "input_mix_weight_down.weight", R * HD, 0, &I.mhc.down}, {m + "input_mix_weight_up.weight", R * HD, 0, &I.mhc.up},
        {m + "block_inject_weight.weight", c.hc * HD, 0, &I.mhc.inject},
        {fh + "hc_norm.weight", HD, 0, &I.fhc.norm}, {fh + "input_mix_weight_down.weight", R * HD, 0, &I.fhc.down}, {fh + "input_mix_weight_up.weight", R * HD, 0, &I.fhc.up},
        {sa + "q_proj.weight", int64_t(c.n_head) * 2 * c.head_dim * D, 0, &I.wq}, {sa + "k_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wk}, {sa + "v_proj.weight", int64_t(c.kv_dim()) * D, 0, &I.wv},
        {sa + "o_proj.weight", D * c.q_dim(), 0, &I.wo}, {sa + "indexer.index_qk_proj.weight", int64_t(c.ix_heads + c.ix_kv_heads) * c.ix_dim * D, 0, &I.w_ix},
        {ml + "gate.weight", int64_t(c.n_exp) * D, 0, &I.router}, {ml + "shared_expert.gate_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_g},
        {ml + "shared_expert.up_proj.weight", int64_t(c.I_shared) * D, 0, &I.sh_u}, {ml + "shared_expert.down_proj.weight", D * c.I_shared, 0, &I.sh_d},
        {ml + "shared_expert_gate.weight", D, 0, &I.sh_gate},
    };
    size_t total = 0;
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    for (const Item& it : items) total += al(static_cast<size_t>(it.numel) * 4);
    const size_t gam_n = 2 * c.head_dim + 2 * c.ix_dim;
    total += al(gam_n * 4);
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.warena), total), "cudaMalloc (MTP weights)", err)) return false;
    auto fail_load = [&]() { destroy(); return false; };
    I.warena_bytes = total;
    size_t at = 0;
    std::vector<float> v;
    for (const Item& it : items) {
        if (!read_vec(f, it.name, it.numel, it.add, v, err)) return fail_load();
        if (!cu_ok(cudaMemcpy(reinterpret_cast<uint8_t*>(I.warena) + at, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "MTP weights H2D", err)) return fail_load();
        *it.dst = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        at += al(v.size() * 4);
    }
    {   // attention gammas: 1 + w  (q_norm / k_norm [head_dim], indexer q / k layernorm [ix_dim])
        std::vector<float> g;
        const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
        const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
        for (int i = 0; i < 4; ++i) {
            if (!read_vec(f, sa + names[i], lens[i], 1.0f, v, err)) return fail_load();
            g.insert(g.end(), v.begin(), v.end());
        }
        I.gamma = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(I.warena) + at);
        if (!cu_ok(cudaMemcpy(I.gamma, g.data(), g.size() * 4, cudaMemcpyHostToDevice), "MTP gammas H2D", err)) return fail_load();
        I.aw = AttnWeights{I.gamma, I.gamma + c.head_dim, I.gamma + 2 * c.head_dim, I.gamma + 2 * c.head_dim + c.ix_dim};
    }
    // ---- experts: Section 4 as one block, the Section 3 directory (layer 0 only)
    {
        // The sidecar's slabs are [W_gu][pad to 256][W_dn] with NO S_xd prefix (02b_cotrain_mtp.py: the gate-up / down codes were encoded from the FWHT-128-rotated true weights,
        // no activation scale).  The kernels expect fp16 S_xd[I] first and read it as a divisor, so the experts are repacked at load into [S_xd = 1.0 x I][W_gu][pad][W_dn].
        const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
        const size_t sx = static_cast<size_t>(c.I_moe) * 2;
        std::vector<uint8_t> raw(static_cast<size_t>(tot));
        constexpr size_t kStage = 64ull << 20;
        for (uint64_t done = 0; done < tot; done += kStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, tot - done));
            if (!f.reader().read_at(base + done, raw.data() + done, n, err)) return fail_load();
        }
        std::vector<ExpertDesc> desc(c.n_exp);
        std::vector<size_t> at(c.n_exp);
        size_t cur = 0;
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            const size_t gu_b = (static_cast<size_t>(2) * c.I_moe * c.D >> 8) * sk_bytes(en.gu_code_id), dn_b = (static_cast<size_t>(c.D) * c.I_moe >> 8) * sk_bytes(en.dn_code_id);
            if (!sk_bytes(en.gu_code_id) || !sk_bytes(en.dn_code_id) || en.expert_id != static_cast<uint32_t>(e) || en.dn_offset < gu_b ||
                dn_b > en.body_bytes || en.dn_offset > en.body_bytes - dn_b ||
                en.body_bytes > tot || en.body_offset > tot - en.body_bytes) {
                err = "MTP expert " + std::to_string(e) + ": unexpected directory entry";
                return fail_load();
            }
            ExpertDesc d;
            d.gu_code = en.gu_code_id;
            d.dn_code = en.dn_code_id;
            d.dn_off = static_cast<int>(sx + en.dn_offset);
            d.body_bytes = static_cast<int>(al(sx + en.dn_offset + dn_b));
            d.off = cur;
            at[e] = cur;
            cur += static_cast<size_t>(d.body_bytes);
            desc[e] = d;
        }
        std::vector<uint8_t> packed(cur, 0);
        for (int e = 0; e < c.n_exp; ++e) {
            const auto& en = f.expert(0, e);
            uint16_t* sxd = reinterpret_cast<uint16_t*>(packed.data() + at[e]);
            for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;   // fp16 1.0
            const size_t dn_b = (static_cast<size_t>(c.D) * c.I_moe >> 8) * sk_bytes(en.dn_code_id);
            std::memcpy(packed.data() + at[e] + sx, raw.data() + en.body_offset, static_cast<size_t>(en.dn_offset) + dn_b);
        }
        raw.clear();
        raw.shrink_to_fit();
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.sec4), cur), "cudaMalloc (MTP experts)", err) ||
            !cu_ok(cudaMemcpy(I.sec4, packed.data(), cur, cudaMemcpyHostToDevice), "MTP experts H2D", err))
            return fail_load();
        I.expert_bytes = cur;
        std::vector<const uint8_t*> slabs(c.n_exp);
        for (int e = 0; e < c.n_exp; ++e) slabs[e] = I.sec4 + desc[e].off;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_experts), desc.size() * sizeof(ExpertDesc)), "MTP expert table", err) ||
            !cu_ok(cudaMemcpy(I.d_experts, desc.data(), desc.size() * sizeof(ExpertDesc), cudaMemcpyHostToDevice), "MTP expert table H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.slab_tab), slabs.size() * sizeof(void*)), "MTP slab table", err) ||
            !cu_ok(cudaMemcpy(I.slab_tab, slabs.data(), slabs.size() * sizeof(void*), cudaMemcpyHostToDevice), "MTP slab table H2D", err))
            return fail_load();
    }
    I.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Mtp::init(const GpuModel& target, const EngineOptions& eo, cudaStream_t stream, std::string& err) {
    Impl& I = *p_;
    const Q4Cfg& c = I.c;
    if (!I.warena) { err = "Q4Mtp::init before load"; return false; }
    if (!target.embed.p && !target.h_embed) { err = "MTP: the target has no embed_tokens"; return false; }
    if (!cu_ok(cudaSetDevice(eo.device), "cudaSetDevice", err)) return false;
    I.tgt = &target;
    I.s = stream;
    I.M = std::max(eo.max_tokens, 16);
    I.max_ctx = (eo.max_ctx + 3) & ~3;
    I.as.nh = c.n_head; I.as.nkv = c.n_kv; I.as.hd = c.head_dim; I.as.n_rot = c.rope_dim;
    I.as.ixh = c.ix_heads; I.as.ixd = c.ix_dim; I.as.ixb = c.ix_group; I.as.ix_budget = c.ix_budget;
    const size_t M = I.M, D = c.D, HD = c.hcD();
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const bool vram_tight = mtp_vram_tight_enabled();
    I.vram_tight = vram_tight;
    const size_t fl[] = {M * D, M * D, M * D, M * D, M * HD, M * HD, M * HD, M * HD, M * HD, M * c.hc_rank, M * c.hc, M * D, M * D, M * D,
                         M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * I.as.ix_width(), M * c.q_dim(), M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
                         M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D, static_cast<size_t>(c.V), D};
    float** fp[] = {&I.E, &I.Ex, &I.en, &I.e2, &I.HN, &I.H2, &I.Rm, &I.hn, &I.u, &I.t, &I.raw, &I.x, &I.y, &I.xr, &I.pq, &I.pk, &I.pv, &I.pix, &I.po, &I.rlog, &I.rw, &I.shg, &I.shu, &I.sha,
                    &I.shy, &I.sg, &I.gu, &I.act, &I.ye, &I.lg, &I.xlast};
    static_assert(sizeof(fl) / sizeof(fl[0]) == sizeof(fp) / sizeof(fp[0]), "scratch table");
    // Phase-disjoint scratch union sizes for STRATA_MTP_VRAM_TIGHT=1 (single stream, bit-exact, all 256B-aligned):
    //   P1 (Pre-FC):     E, Ex, en, e2, HN, H2
    //   P2 (HC-read):    hn, u, t
    //   P3 (Attention):  pq, pk, pv, pix, po
    //   P4a (MoE-sh):    rlog, shg, shu, sha
    //   P4b (MoE-route): gu, act, ye
    const size_t tight_persist_fl[] = {M * HD, M * c.hc, M * D, M * D, M * D, M * c.top_k, M * D, M, static_cast<size_t>(c.V), D};
    float** tight_persist_fp[] = {&I.Rm, &I.raw, &I.x, &I.y, &I.xr, &I.rw, &I.shy, &I.sg, &I.lg, &I.xlast};
    static_assert(sizeof(tight_persist_fl) / sizeof(tight_persist_fl[0]) == sizeof(tight_persist_fp) / sizeof(tight_persist_fp[0]), "tight persist table");
    const size_t p1_bytes = al(M * D * 4) * 4 + al(M * HD * 4) * 2;
    const size_t p2_bytes = al(M * HD * 4) * 2 + al(M * c.hc_rank * 4);
    const size_t p3_bytes = al(M * 2 * c.q_dim() * 4) + al(M * c.kv_dim() * 4) * 2 + al(M * I.as.ix_width() * 4) + al(M * c.q_dim() * 4);
    const size_t p4a_bytes = al(M * c.n_exp * 4) + al(M * c.I_shared * 4) * 3;
    const size_t p4b_bytes = al(M * c.top_k * 2 * c.I_moe * 4) + al(M * c.top_k * c.I_moe * 4) + al(M * c.top_k * D * 4);
    const size_t union_bytes = std::max({p1_bytes, p2_bytes, p3_bytes, p4a_bytes, p4b_bytes});
    size_t total = al(M * 4) + al(vram_tight ? sizeof(int) : M * 4) + al(M * c.top_k * 4) + al(32 * sizeof(int));   // d_ids, d_arg, ridx, moe_ctr
    if (vram_tight) {
        for (size_t n : tight_persist_fl) total += al(n * 4);
        total += union_bytes;
    } else {
        for (size_t n : fl) total += al(n * 4);
    }
    const int kv_fmt_was = attn_kv_format();
    const bool q4_draft_kv_fp16 = env_starts_one("STRATA_DRAFT_KV_FP16");
    struct KvFmtGuard {
        int prev;
        bool active;
        void restore() {
            if (active) {
                attn_set_kv_format(prev);
                active = false;
            }
        }
        ~KvFmtGuard() { restore(); }
    } kv_fmt_guard{kv_fmt_was, false};
    if (q4_draft_kv_fp16) {
        attn_set_kv_format(kKvFp16);
        kv_fmt_guard.active = true;
    }
    const bool want_kv_el = (eo.kv_elastic != nullptr && q4_elastic_mtp_enabled());
    I.use_kv_el = false;
    int kv_np = 0;
    if (want_kv_el) {
        KvPoolSpec sp[4];
        kv_np = attn_kv_pool_specs(I.as, I.max_ctx, sp);
        std::vector<KvElastic::Pool> pools(static_cast<size_t>(kv_np));
        for (int k = 0; k < kv_np; ++k) {
            pools[static_cast<size_t>(k)].per_cell = sp[k].per_cell;
            pools[static_cast<size_t>(k)].full = sp[k].full;
        }
        I.kv_el.set_source(nullptr);
        const int64_t init_c = q4_elastic_mtp_init_cells(I.max_ctx, eo.kv_init_cells);
        if (!I.kv_el.init(pools, init_c, err)) { I.kv_el.release(); err = "MTP elastic KV: " + err; return false; }
        I.use_kv_el = true;
    }
    auto fail_init = [&]() {
        if (I.s) (void) cudaStreamSynchronize(I.s); else (void) cudaDeviceSynchronize();
        kv_fmt_guard.restore();
        if (I.use_kv_el) { I.kv_el.release(); I.kv_el.set_source(nullptr); I.use_kv_el = false; }
        if (I.ev_ids_done) { cudaEventDestroy(I.ev_ids_done); I.ev_ids_done = nullptr; }
        I.h_ids_inflight = false;
        if (I.h_ids) { cudaFreeHost(I.h_ids); I.h_ids = nullptr; I.h_arg = nullptr; }
        if (I.h_report) { cudaFreeHost(I.h_report); I.h_report = nullptr; }
        if (I.emb_dev) { cudaFree(I.emb_dev); I.emb_dev = nullptr; }
        if (I.d_embids) { cudaFree(I.d_embids); I.d_embids = nullptr; }
        I.emb_rows = 0;
        if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
        I.arena_bytes = 0;
        return false;
    };
    const size_t asc_b = al(attn_scratch_bytes(I.as, I.M, I.max_ctx));
    const size_t ast_b = al(I.use_kv_el ? attn_state_bytes_ext(I.as, I.max_ctx) : attn_state_bytes(I.as, I.max_ctx));
    const size_t win_b = al(attn_win_dev_bytes(I.as)), vb_b = al(attn_verify_bytes(I.as));
    total += asc_b + ast_b + win_b + vb_b + al(HD * 4) + al(96 * 4);
    if (!cu_ok(cudaMalloc(&I.arena, total), "cudaMalloc (MTP scratch + KV)", err)) return fail_init();
    I.arena_bytes = total;
    uint8_t* p = static_cast<uint8_t*>(I.arena);
    auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
    I.d_ids = static_cast<int*>(take(M * 4));
    I.d_arg = static_cast<int*>(take(vram_tight ? sizeof(int) : M * 4));
    I.ridx = static_cast<int*>(take(M * c.top_k * 4));
    I.moe_ctr = static_cast<int*>(take(32 * sizeof(int)));
    if (vram_tight) {
        for (size_t i = 0; i < sizeof(tight_persist_fl) / sizeof(tight_persist_fl[0]); ++i) {
            *tight_persist_fp[i] = static_cast<float*>(take(tight_persist_fl[i] * 4));
        }
        uint8_t* const ubase = static_cast<uint8_t*>(take(union_bytes));
        auto assign_phase = [&](std::initializer_list<std::pair<float**, size_t>> bufs) {
            uint8_t* q = ubase;
            for (const auto& kv : bufs) {
                *kv.first = reinterpret_cast<float*>(q);
                q += al(kv.second * 4);
            }
        };
        assign_phase({{&I.E, M * D}, {&I.Ex, M * D}, {&I.en, M * D}, {&I.e2, M * D}, {&I.HN, M * HD}, {&I.H2, M * HD}});
        assign_phase({{&I.hn, M * HD}, {&I.u, M * HD}, {&I.t, M * c.hc_rank}});
        assign_phase({{&I.pq, M * 2 * c.q_dim()}, {&I.pk, M * c.kv_dim()}, {&I.pv, M * c.kv_dim()}, {&I.pix, M * I.as.ix_width()}, {&I.po, M * c.q_dim()}});
        assign_phase({{&I.rlog, M * c.n_exp}, {&I.shg, M * c.I_shared}, {&I.shu, M * c.I_shared}, {&I.sha, M * c.I_shared}});
        assign_phase({{&I.gu, M * c.top_k * 2 * c.I_moe}, {&I.act, M * c.top_k * c.I_moe}, {&I.ye, M * c.top_k * D}});
    } else {
        for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); ++i) *fp[i] = static_cast<float*>(take(fl[i] * 4));
    }
    if (!attn_scratch_assign(I.as, I.M, I.max_ctx, take(asc_b), I.asc)) { err = "MTP attn scratch"; return fail_init(); }
    bool ast_ok = false;
    if (I.use_kv_el) {
        uint8_t* ext[4] = {nullptr, nullptr, nullptr, nullptr};
        for (int k = 0; k < kv_np; ++k) ext[k] = I.kv_el.pool(k);
        ast_ok = attn_state_assign_ext(I.as, I.max_ctx, take(ast_b), ext, kv_np, I.ast);
    } else {
        ast_ok = attn_state_assign(I.as, I.max_ctx, take(ast_b), I.ast);
    }
    kv_fmt_guard.restore();
    if (!ast_ok) { err = I.use_kv_el ? "MTP attn state (elastic)" : "MTP attn state"; return fail_init(); }
    if (!attn_win_dev_assign(I.as, take(win_b), I.win) || !attn_verify_assign(I.as, take(vb_b), I.vb)) { err = "MTP attn window buffers"; return fail_init(); }
    I.Rsel = static_cast<float*>(take(HD * 4));
    {
        int* ip = static_cast<int*>(take(96 * 4));
        I.d_dr = ip; I.d_pn = ip + 8; I.d_pos = ip + 16; I.d_report = ip + 24; I.d_aux = ip + 64; I.d_conf = reinterpret_cast<float*>(ip + 72);
    }
    if (!I.h_report && !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_report), 40 * sizeof(int)), "MTP pinned report", err)) return fail_init();
    if (!I.h_ids) {
        if (!cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_ids), (static_cast<size_t>(I.M) + 1) * sizeof(int)), "MTP pinned ids", err)) return fail_init();
        I.h_arg = I.h_ids + I.M;
    }
    if (!I.ev_ids_done && !cu_ok(cudaEventCreateWithFlags(&I.ev_ids_done, cudaEventDisableTiming), "MTP ids event", err)) return fail_init();
    I.h_ids_inflight = false;
    if (!target.embed.p) {
        const int rows = std::min(c.V, 65536);
        const size_t rb = static_cast<size_t>(c.D / 256) * 262;
        if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.emb_dev), static_cast<size_t>(rows) * rb), "MTP embedding rows", err) ||
            !cu_ok(cudaMemcpyAsync(I.emb_dev, target.h_embed, static_cast<size_t>(rows) * rb, cudaMemcpyHostToDevice, I.s), "MTP embedding rows H2D", err) ||
            !cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embids), static_cast<size_t>(I.M) * sizeof(int)), "MTP ids", err))
            return fail_init();
        I.emb_rows = rows;
    }
    if (!cu_ok(cudaMemsetAsync(I.moe_ctr, 0, 32 * sizeof(int), I.s), "MTP moe_ctr zero", err)) return fail_init();
    if (!gpu::moe_init(eo.device)) { err = "moe_init failed (MTP)"; return fail_init(); }
    if (!gpu::grouped_alloc(I.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed (MTP)"; return fail_init(); }
    I.have_gw = true;
    reset();
    return cu_ok(cudaStreamSynchronize(I.s), "MTP init", err);
}

void Q4Mtp::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    if (I.s) cudaStreamSynchronize(I.s); else cudaDeviceSynchronize();
    if (I.have_gw) { gpu::grouped_free(I.gw); I.have_gw = false; }
    for (cudaGraphExec_t& g : I.gstep) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (cudaGraphExec_t& g : I.gref_t) if (g) { cudaGraphExecDestroy(g); g = nullptr; }
    for (int& v : I.gstate_ref_t) v = 0;
    if (I.d_Rtail) { cudaFree(I.d_Rtail); I.d_Rtail = nullptr; }
    I.tail = 0;
    I.tail_cap = 0;
    I.vram_tight = false;
    for (int& v : I.gstate_step) v = 0;
    for (int& v : I.gstate_ref) v = 0;
    if (I.ev_ids_done) { cudaEventDestroy(I.ev_ids_done); I.ev_ids_done = nullptr; }
    I.h_ids_inflight = false;
    if (I.h_ids) { cudaFreeHost(I.h_ids); I.h_ids = nullptr; I.h_arg = nullptr; }
    if (I.h_report) { cudaFreeHost(I.h_report); I.h_report = nullptr; }
    if (I.screen_buf) { cudaFree(I.screen_buf); I.screen_buf = nullptr; }
    if (I.emb_dev) { cudaFree(I.emb_dev); I.emb_dev = nullptr; }
    if (I.d_embids) { cudaFree(I.d_embids); I.d_embids = nullptr; }
    I.emb_rows = 0;
    if (I.d_screen_ids) { cudaFree(I.d_screen_ids); I.d_screen_ids = nullptr; }
    if (I.d_screen_idx) { cudaFree(I.d_screen_idx); I.d_screen_idx = nullptr; }
    I.use_screen = false;
    I.screen_rows = 0;
    if (I.use_kv_el) { I.kv_el.release(); I.kv_el.set_source(nullptr); I.use_kv_el = false; }
    if (I.arena) { cudaFree(I.arena); I.arena = nullptr; }
    if (I.warena) { cudaFree(I.warena); I.warena = nullptr; }
    if (I.sec4) { cudaFree(I.sec4); I.sec4 = nullptr; }
    if (I.d_experts) { cudaFree(I.d_experts); I.d_experts = nullptr; }
    if (I.slab_tab) { cudaFree(I.slab_tab); I.slab_tab = nullptr; }
    I.arena_bytes = 0;
    I.warena_bytes = 0;
    I.expert_bytes = 0;
    I.last_n = 0;
}

void Q4Mtp::reset() {
    Impl& I = *p_;
    if (!I.arena) return;
    attn_state_reset(I.as, I.ast, I.s);
    const cudaError_t se = cudaStreamSynchronize(I.s);
    I.h_ids_inflight = false;
    if (se != cudaSuccess) {
        std::fprintf(stderr, "q4lite: Q4Mtp::reset sync failed: %s\n", cudaGetErrorString(se));
    } else if (I.use_kv_el) {
        I.kv_el.shrink_to_initial();
    }
    I.last_n = 0;
}

uint64_t Q4Mtp::bytes() const { return p_->warena_bytes + p_->expert_bytes + p_->arena_bytes + (p_->use_kv_el ? p_->kv_el.mapped_bytes() : 0); }
std::string Q4Mtp::report() const {
    char b[256];
    const char* tight_tag = p_->vram_tight ? " [tight]" : "";
    if (p_->use_kv_el) {
        std::snprintf(b, sizeof b, "MTP: weights %.0f MiB (fp32), experts %.0f MiB, scratch %.0f MiB%s + KV %.0f/%.0f MiB (elastic), load %.1f s",
                      p_->warena_bytes / 1048576.0, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0, tight_tag,
                      p_->kv_el.mapped_bytes() / 1048576.0, p_->kv_el.full_bytes_total() / 1048576.0, p_->load_seconds);
    } else {
        std::snprintf(b, sizeof b, "MTP: weights %.0f MiB (fp32), experts %.0f MiB, scratch + KV %.0f MiB%s, load %.1f s",
                      p_->warena_bytes / 1048576.0, p_->expert_bytes / 1048576.0, p_->arena_bytes / 1048576.0, tight_tag, p_->load_seconds);
    }
    return b;
}

std::string Q4Mtp::profile_report(bool reset) {
    Impl& I = *p_;
    std::string r;
    double tot = 0;
    for (auto& kv : I.prof) tot += kv.second;
    char b[160];
    for (auto& kv : I.prof) {
        std::snprintf(b, sizeof b, "  %-16s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1L, I.prof_calls), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %ld calls\n", tot / std::max(1L, I.prof_calls), I.prof_calls);
    r += b;
    if (reset) { I.prof.clear(); I.prof_calls = 0; }
    return r;
}

const float* Q4Mtp::streams() const { return p_->Rm; }
const float* Q4Mtp::last_stream() const { return p_->last_n > 0 ? p_->Rsel : nullptr; }

// One drafter pass over n rows, launch-only (no host sync, capturable) except the attention call of mode 0.
//   ids_dev  : device token ids of the n rows (the token at position p + 1 of row p)
//   d_R      : device streams [n][hc*D] of the rows (may be Rsel: it is consumed before Rm is written)
//   mode 0   : attn_run at the host position pos0 (prefill chunks; advances the indexer state)
//   mode 1   : attn_window_dev at the device positions set by the caller (draft steps: the indexer tail is not advanced)
//   mode 2   : mode 1 + the commit with *keep_dev rows (the refresh window of a speculative round)
//   afterwards Rsel = row (keep_dev ? *keep_dev - 1 : n - 1) of the drafter's streams; head: its greedy token -> d_tok_out (device int)
template <class SecFn>
bool Q4Mtp::Impl::body(int n, const float* d_R, const int* ids_dev, int mode, int pos0, const int* keep_dev, int* d_tok_out, SecFn&& sec, std::string& err) {
    const Q4Cfg& c = this->c;
    cudaStream_t s = this->s;
    const int D = c.D, HD = c.hcD();
    // e2 = fc_embedding @ rmsnorm(embed[t])   (the embedding rows are stored in the FWHT-128 domain: rotate back)
    if (emb_dev) {
        clamp_ids_kernel<<<1, 256, 0, s>>>(ids_dev, emb_rows, n, d_embids);
        L::embed_s8k(emb_dev, D, d_embids, n, E, s);
    } else {
        L::embed_s8k(tgt->embed.p, D, ids_dev, n, E, s);
    }
    const RoundEnv& renv = get_round_env();
    const bool w32 = renv.w32;
    L::fwht128(E, Ex, n, D, s);
    if (w32 && (D & 3) == 0 && is_aligned16(Ex) && is_aligned16(emb_n1) && is_aligned16(en)) {
        rms_rows_w32_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
    } else {
        rms_rows_kernel<<<n, 256, 0, s>>>(Ex, emb_n1, D, c.eps, en);
    }
    L::gemv_f32(fc_emb, D, D, en, n, e2, s);
    // h2 = fc_hidden @ rmsnorm_flat(R) per stream; Rm = h2 + e2
    sec("embed_fc_emb");
    if (w32 && (HD & 3) == 0 && is_aligned16(d_R) && is_aligned16(hid_n1) && is_aligned16(HN)) {
        rms_rows_w32_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    } else {
        rms_rows_kernel<<<n, 256, 0, s>>>(d_R, hid_n1, HD, c.eps, HN);
    }
    L::gemv_f32(fc_hid, D, D, HN, n * c.hc, H2, s);
    if ((D & 3) == 0 && is_aligned16(H2) && is_aligned16(e2) && is_aligned16(Rm)) {
        add_bcast_w32_kernel<<<dim3(((D >> 2) + 255) >> 8, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    } else {
        add_bcast_kernel<<<dim3((HD + 255) >> 8, n), 256, 0, s>>>(H2, e2, c.hc, D, Rm);
    }
    // attention half
    sec("fc_hid");
    hc_read(ahc, Rm, n, true, x, w32);
    sec("hc_attn");
    L::gemv_f32(wq, 2 * c.q_dim(), D, x, n, pq, s);
    L::gemv_f32(wk, c.kv_dim(), D, x, n, pk, s);
    L::gemv_f32(wv, c.kv_dim(), D, x, n, pv, s);
    L::gemv_f32(w_ix, as.ix_width(), D, x, n, pix, s);
    sec("qkv_gemv");
    if (mode == 0) {
        if (!attn_run(as, aw, ast, asc, pq, pk, pv, pix, n, pos0, po, s, err, aopt, nullptr)) return false;
    } else {
        const bool is_commit = (mode == 2);
        if (!attn_window_dev(as, aw, ast, asc, win, vb, n, pq, pk, pv, pix, po, s, err, /*preserve_tail=*/is_commit)) return false;
        if (is_commit && !attn_window_commit_dev(as, aw, ast, win, vb, n, keep_dev, s, err, /*tail_preserved=*/true)) return false;
    }
    sec("attn_run");
    L::gemv_f32(wo, D, c.q_dim(), po, n, y, s);
    gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    // MoE half
    sec("o_inject");
    hc_read(mhc, Rm, n, true, x, w32);
    sec("hc_mlp");
    L::gemv_f32(router, c.n_exp, D, x, n, rlog, s);
    gpu::route_topk(rlog, n, c.n_exp, c.top_k, c.norm_topk, ridx, rw, s);
    L::gemv_f32(sh_g, c.I_shared, D, x, n, shg, s);
    L::gemv_f32(sh_u, c.I_shared, D, x, n, shu, s);
    const int n_sh = n * c.I_shared;
    if ((n_sh & 3) == 0 && is_aligned16(shg) && is_aligned16(shu) && is_aligned16(sha)) {
        const int n_sh4 = n_sh >> 2;
        swiglu_w32_kernel<<<(n_sh4 + 255) >> 8, 256, 0, s>>>(shg, shu, n_sh4, sha);
    } else {
        swiglu_kernel<<<(n_sh + 255) >> 8, 256, 0, s>>>(shg, shu, n_sh, sha);
    }
    L::gemv_f32(sh_d, D, c.I_shared, sha, n, shy, s);
    L::gemv_f32(sh_gate, 1, D, x, n, sg, s);
    sec("router_shared");
    L::fwht128(x, xr, n, D, s);
    moe_routed(n, renv.q4_fused_on, renv.q4_fused_blk);
    sec("moe_routed");
    if (w32) {
        gpu::moe_merge_inject(ye, rw, shy, sg, raw, n, c.top_k, D, c.hc, Rm, s);
    } else {
        gpu::moe_merge(ye, rw, shy, sg, n, c.top_k, D, y, s);
        gpu::hc_inject(Rm, y, raw, n, c.hc, D, s);
    }
    sec("merge_inject");
    gpu::select_row(Rm, keep_dev, n, HD, Rsel, s);
    if (d_tok_out) {
        // final hyper-connection mixer + the target's lm_head on the selected row
        hc_read(fhc, Rsel, 1, false, x, w32);
        L::fwht128(x, xlast, 1, D, s);
        if (subset_active && use_screen && screen_rows > 0) {
            gemv_dense(screen, xlast, 1, lg, screen_rows, s);
            if (conf_dst) gpu::top1_prob(lg, screen_rows, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, screen_rows, d_screen_idx, 2048, s);
            gather_token_kernel<<<1, 32, 0, s>>>(d_screen_ids, d_screen_idx, screen_rows, d_tok_out);
        } else if (subset_active && head_rows > 0 && head_rows < c.V && tgt->head.qp && tgt->head.ep) {
            // draft head over the first head_rows token ids only (the packed S8_K rows are contiguous): the lm_head read is the biggest part of a drafter pass
            gpu::gemv_s8_split(tgt->head.qp, tgt->head.ep, head_rows, tgt->head.cols, xlast, 1, lg, head_rows, s);
            if (conf_dst) gpu::top1_prob(lg, head_rows, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, head_rows, d_tok_out, 2048, s);
        } else {
            gemv_dense(tgt->head, xlast, 1, lg, c.V, s);
            if (conf_dst) gpu::top1_prob(lg, c.V, conf_dst, s);
            gpu::argmax_rows_q4(lg, 1, c.V, d_tok_out, 2048, s);
        }
    }
    return true;
}

bool Q4Mtp::step(const float* d_R, const int* toks, int n, int pos0, int* next_tok, std::string& err) {
    Impl& I = *p_;
    if (!I.arena) { err = "Q4Mtp::step before init"; return false; }
    I.conf_dst = nullptr;
    if (n < 1 || n > I.M) { err = "MTP step: n out of range"; return false; }
    if (pos0 < 0 || pos0 + n > I.max_ctx) { err = "MTP step: context full"; return false; }
    cudaStream_t s = I.s;
    auto tprev = std::chrono::steady_clock::now();
    auto sec = [&](const char* name) {
        if (!profile) return;
        if (const cudaError_t se = cudaStreamSynchronize(s); se != cudaSuccess) {
            std::fprintf(stderr, "q4lite: MTP profile sync %s failed: %s\n", name, cudaGetErrorString(se));
        }
        const auto t = std::chrono::steady_clock::now();
        I.prof[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    if (!I.ensure_kv(pos0 + n, err)) return false;
    ++I.prof_calls;
    I.reset_round_env();
    if (n == 1) {
        gpu::write_scalar_i32(I.d_ids, toks[0], s);
    } else {
        if (I.h_ids_inflight && !cu_ok(cudaEventSynchronize(I.ev_ids_done), "MTP ids wait", err)) return false;
        std::memcpy(I.h_ids, toks, static_cast<size_t>(n) * sizeof(int));
        if (!cu_ok(cudaMemcpyAsync(I.d_ids, I.h_ids, static_cast<size_t>(n) * sizeof(int), cudaMemcpyHostToDevice, s), "MTP ids H2D", err)) return false;
        if (!cu_ok(cudaEventRecord(I.ev_ids_done, s), "MTP ids record", err)) return false;
        I.h_ids_inflight = true;
    }
    if (!I.body(n, d_R, I.d_ids, 0, pos0, nullptr, next_tok ? I.d_arg : nullptr, sec, err)) return false;
    I.last_n = n;
    if (next_tok) {
        if (!cu_ok(cudaMemcpyAsync(I.h_arg, I.d_arg, sizeof(int), cudaMemcpyDeviceToHost, s), "MTP argmax D2H", err)) return false;
        const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
        I.h_ids_inflight = false;
        if (okf) *next_tok = *I.h_arg;
        sec("head_sync");
        return okf;
    }
    if (profile) {
        const bool okf = cu_ok(cudaStreamSynchronize(s), "MTP step", err);
        I.h_ids_inflight = false;
        sec("head_sync");
        return okf;
    }
    return cu_ok(cudaGetLastError(), "MTP step", err);
}


}  // namespace strata::q4lite
