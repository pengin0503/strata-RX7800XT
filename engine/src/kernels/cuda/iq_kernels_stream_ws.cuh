// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: Stream B, EXPDEC launch, DOWN_WS).
// R37 Lane 08: coalesced uint32_t LDS staging in s27_gu/down, LDS-capacity guard in s27_launch_ts,
// lock-free std::atomic + std::strtol env caches (zero raw atoi/atoll, zero per-dispatch getenv).
namespace {

// ---------------------------------------------------------------- stream B: UD-Q4_K_XL grouped decode experts
// STRATA_EXPERT_V2K=1: s26_gu_l_kernel / s26_down_l_kernel's structure (4 interleaved rows per warp, the chunk's q8_1
// activation rows in LDS, SwiGLU + q8_1 fused, optionally STRATA_TSUM's transposed butterfly) for Q4_K / Q5_K gate/up
// and Q5_1 / Q8_0 down, which otherwise run native_gu_kernel / native_down_kernel (one entry at a time, the weight
// words re-read per column).  Each Fmt<TY>::dot is split into S27<TY>::load (everything that depends on the weight) and
// apply (the activation words and the same integer / float expression), the same impl functions, so a row's lane-strided
// k order, its terms and warp_sum are the old kernels': every output is bitwise the old one's (iq harness, memcmp).

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_S27_LAUNCH_BOUNDS __launch_bounds__(256, 2)
#else
#define STRATA_S27_LAUNCH_BOUNDS __launch_bounds__(256)
#endif
template<int TG, bool LX, int RPW, bool TS>
__global__ void STRATA_S27_LAUNCH_BOUNDS s27_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                     const int32_t* __restrict__ grp_start,
                                                     const int32_t* __restrict__ n_groups,
                                                     const int32_t* __restrict__ ent_tok,
                                                     const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                     float* __restrict__ gate, float* __restrict__ up) {
    using F = Fmt<TG>;
    using S = S27<TG>;
    __shared__ __align__(16) block_q8_1 s_x[LX ? GRP_NC * S26_XMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * GU_ROWS * RPW + warp;
    const bool live = row0 + GU_ROWS * (RPW - 1) < 2 * L.n_ff;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
    int rr[RPW];
    bool upq[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int row = row0 + q * GU_ROWS;
        upq[q] = row >= L.n_ff;
        rr[q] = upq[q] ? row - (int) L.n_ff : row;
        wr[q] = blob + (upq[q] ? L.up_off : 0) + (size_t) rr[q] * L.gu_row;
    }
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* xbase = xq;
        int off[GRP_NC];
        if constexpr (LX) {
            static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 9 uint32_t words");
            if (e > e0) STRATA_HIP_LDS_BARRIER();   // the previous chunk is done with s_x
            // Coalesced 128B/Wave32 uint32_t staging (eliminates strided 36B memcpy and per-iter division).
            const int row_u32 = xb * 9;
            for (int c = 0; c < n; ++c) {
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + c] * xb);
                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_x + c * S26_XMAX);
                for (int i = threadIdx.x; i < row_u32; i += 256) dst_u32[i] = __ldg(src_u32 + i);
            }
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_XMAX;
            xbase = s_x;
            STRATA_HIP_LDS_BARRIER();
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
        }
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            typename S::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) w[q] = S::load(wr[q], kbx, iqs);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += S::apply(w[q], xbase + off[c] + kbx * (F::qk / 32), iqs);
        }
        if constexpr (TS) {
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC) {
                const int c = j % GRP_NC;
#pragma unroll
                for (int q = 0; q < RPW; ++q)
                    if (j / GRP_NC == q && c < n) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = sum;
            }
            continue;
        }
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = s[q][c];
    }
}

template<int TD, bool LX, int RPW, bool TS>
__global__ void STRATA_S27_LAUNCH_BOUNDS s27_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_dst,
                                                       const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                       float* __restrict__ out) {
    using F = Fmt<TD>;
    using S = S27<TD>;
    __shared__ __align__(16) block_q8_1 s_h[LX ? GRP_NC * S26_HMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 8 * RPW + warp;
    const bool live = r0 + 8 * (RPW - 1) < L.n_embd;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) wr[q] = blob + L.down_off + (size_t) (r0 + 8 * q) * L.d_row;
    const int nb = (int) (L.n_ff / F::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* hbase = hq;
        int off[GRP_NC];
        if constexpr (LX) {
            static_assert(sizeof(block_q8_1) == 36, "block_q8_1 must be 9 uint32_t words");
            if (e > e0) STRATA_HIP_LDS_BARRIER();
            // Coalesced 128B/Wave32 uint32_t staging (eliminates strided 36B memcpy and per-iter division).
            const int row_u32 = hb * 9;
            for (int c = 0; c < n; ++c) {
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(hq + (size_t) (e + c) * hb);
                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(s_h + c * S26_HMAX);
                for (int i = threadIdx.x; i < row_u32; i += 256) dst_u32[i] = __ldg(src_u32 + i);
            }
            STRATA_HIP_LDS_BARRIER();
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_HMAX;
            hbase = s_h;
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
        }
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            typename S::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) w[q] = S::load(wr[q], kbx, iqs);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += S::apply(w[q], hbase + off[c] + kbx * (F::qk / 32), iqs);
        }
        if constexpr (TS) {
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            const int q = j / GRP_NC, c = j % GRP_NC;
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC && c < n)
                out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = sum;
            continue;
        }
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c)
                if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = s[q][c];
    }
}

template<int TG, int TD, bool LX, int RG, int RD, bool TS>
void s27_launch(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                const block_q8_1* X, float* gate, float* up, float* h, block_q8_1* hq, float* out, long long nh) {
    if (cap_groups <= 0 || cap_groups > 65535 || nh <= 0 || L.n_ff <= 0 || L.n_embd <= 0) return;
    const dim3 ggu((unsigned) ((2 * L.n_ff + GU_ROWS * RG - 1) / (GU_ROWS * RG)), (unsigned) cap_groups);
    s27_gu_kernel<TG, LX, RG, TS><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    s26_swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, nh);
    const dim3 gd((unsigned) ((L.n_embd + 8 * RD - 1) / (8 * RD)), (unsigned) cap_groups);
    s27_down_kernel<TD, LX, RD, TS><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
template<int TG, int TD>
void s27_launch_ts(bool ts, const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                   const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                   const int32_t* ent_dst, const int32_t* ent_tok, const block_q8_1* X, float* gate, float* up, float* h,
                   block_q8_1* hq, float* out, long long nh) {
    const bool fit_lds = (L.n_embd / 32 <= S26_XMAX) && (L.n_ff / 32 <= S26_HMAX);
    if (fit_lds) {
        if (ts) s27_launch<TG, TD, true, 4, 4, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
        else s27_launch<TG, TD, true, 4, 4, false>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
    } else {
        if (ts) s27_launch<TG, TD, false, 4, 4, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
        else s27_launch<TG, TD, false, 4, 4, false>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
    }
}

// ---- EXPDEC launch: knobs, shapes, rows per block (lock-free std::atomic + std::strtol)
int env_int_or(const char* name, int dflt) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return dflt;
    if (parsed > 2147483647L) return 2147483647;
    if (parsed < -2147483647L - 1L) return (-2147483647 - 1);
    return static_cast<int>(parsed);
}
// read at first use (not at load), so a per-architecture default set at start (nv_defaults.hpp) is seen; native_expert_set_expdec overrides
std::atomic<int> g_expdec{-1};
int expdec_mode() noexcept {
    int v = g_expdec.load(std::memory_order_acquire);
    if (v < 0) {
        v = env_on("STRATA_EXPDEC") ? 1 : 0;
        g_expdec.store(v, std::memory_order_release);
    }
    return v;
}
std::atomic<int> g_expdec_r{env_int_or("STRATA_EXPDEC_R", 1)};          // gate/up rows per lane: 1, 2 (bench: R=1 wins on the 2080 Ti)
std::atomic<int> g_expdec_dr{env_int_or("STRATA_EXPDEC_DR", 4)};        // down rows per lane: 1, 2, 4 (Q2_0: R=4 wins on both cards)
std::atomic<int> g_expdec_minb{env_int_or("STRATA_EXPDEC_MINB", STRATA_EXPDEC_MINB)};   // gate/up __launch_bounds__ min blocks: 2 (<= 128 regs) or 4 (<= 64)
std::atomic<int> g_expdec_d20{env_int_or("STRATA_EXPDEC_D20", 0)};      // 1: EXPDEC also for the IQ4_NL down (bench: no gain, default kernel)
// 1: EXPDEC for the down too (Q2_0; IQ4_NL with _D20).  Default 0: in the engine (nsys of a 131k decode on a 2080 Ti) the Q2_0 down
// with EXPDEC was ~10% slower than the default kernel although the bench alone had it at 0.78.  Read at first use, so a per-architecture
// default set at start (arch_defaults.cpp: gfx12) is seen; native_expert_set_expdec_params overrides.
std::atomic<int> g_expdec_down{-1};
int expdec_down_on() noexcept {
    int v = g_expdec_down.load(std::memory_order_acquire);
    if (v < 0) {
        v = env_int_or("STRATA_EXPDEC_DOWN", 0) != 0 ? 1 : 0;
        g_expdec_down.store(v, std::memory_order_release);
    }
    return v;
}
std::atomic<int> g_expdec_rb{env_int_or("STRATA_EXPDEC_RB", 0)};        // gate/up rows per block (0 = auto)
std::atomic<int> g_expdec_drb{env_int_or("STRATA_EXPDEC_DRB", 0)};      // down rows per block (0 = auto)
std::atomic<int> g_expdec_minblk{env_int_or("STRATA_EXPDEC_MINBLK", 800)};   // auto: the most rows per block that keep this many blocks
int expdec_r() noexcept { return g_expdec_r.load(std::memory_order_relaxed) == 2 ? 2 : 1; }
int expdec_dr() noexcept {
    const int dr = g_expdec_dr.load(std::memory_order_relaxed);
    return dr == 1 || dr == 2 ? dr : 4;
}

bool expdec_gu_ok(const NativeExpertLayout& L) {
    const bool fmt = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22;
    return fmt && L.had_block == 0 && L.tail_off == 0 && L.n_embd == 32 * ED_XB && L.n_ff % 64 == 0 && L.n_ff > 0;
}
bool expdec_down_ok(const NativeExpertLayout& L) {
    return expdec_down_on() && L.had_block == 0 && L.tail_off == 0 &&
           ((L.d_type == 20 && g_expdec_d20.load(std::memory_order_relaxed)) || L.d_type == 42) &&
           L.n_ff == 32 * ED_HB && L.n_embd % 128 == 0 && L.n_embd > 0;
}
// rows per block: `knob` rounded up to the rows per pass, or (0) doubled from one pass while ceil(nrow / rb) x
// cap_groups blocks stay >= g_expdec_minblk (cap_groups: the launch's group rows; every block row g >= n_groups returns)
int expdec_rows_per_block(int nrow, int rpp, int64_t cap_groups, int knob) {
    if (rpp <= 0) return nrow > 0 ? nrow : 1;
    if (nrow <= 0) return rpp;
    if (knob > 0) {
        const int64_t rb64 = ((int64_t) knob + rpp - 1) / rpp * rpp;
        return rb64 > nrow ? nrow : (int) rb64;
    }
    int64_t rb = rpp;
    const int64_t cap = cap_groups > 0 ? cap_groups : 1;
    const int minblk = g_expdec_minblk.load(std::memory_order_relaxed);
    while (rb * 2 <= nrow && (((int64_t) nrow + 2 * rb - 1) / (2 * rb)) * cap >= minblk) rb *= 2;
    return (int) rb;
}

template<int TG, int R, int MINB>
void expdec_gu_r(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                 float* gate, float* up) {
    if (gy <= 0 || gy > 65535 || L.n_ff <= 0) return;
    const int nrow = 2 * (int) L.n_ff;
    const int rb = expdec_rows_per_block(nrow, 16 * R, cap_groups, g_expdec_rb.load(std::memory_order_relaxed));
    const dim3 grid((unsigned) ((nrow + rb - 1) / rb), (unsigned) gy);
    expdec_gu_kernel<TG, R, MINB><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, rb);
}
template<int TG>
void expdec_gu_t(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                 float* gate, float* up) {
    const bool b4 = g_expdec_minb.load(std::memory_order_relaxed) >= 4;
    if (expdec_r() == 2) {
        if (b4) expdec_gu_r<TG, 2, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 2, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        if (b4) expdec_gu_r<TG, 1, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 1, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}
// One line on stderr per (role, format, taken or not), the first time STRATA_EXPDEC=1 meets it: the proof in the
// engine's log that the EXPDEC kernels are the ones launched (or captured into the window's graph), with the
// choices in force.
void expdec_note(const NativeExpertLayout& L, bool gu, bool taken, cudaStream_t s, int64_t gy, int64_t cap_groups) {
    static std::atomic<uint8_t> seen[2][64][2]{};
    const int ty = gu ? L.gu_type : L.d_type;
    if (ty < 0 || ty >= 64 || seen[gu ? 0 : 1][ty][taken ? 1 : 0].exchange(1, std::memory_order_relaxed) != 0) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(s, &cs);
    int dev = -1;
    (void) cudaGetDevice(&dev);
    if (!taken) {
        std::fprintf(stderr, "strata expdec: CUDA%d %s type %d (n_embd %lld, n_ff %lld) not covered: the default kernel runs\n", dev,
                     gu ? "gate/up" : "down", ty, (long long) L.n_embd, (long long) L.n_ff);
        return;
    }
    if (gu) {
        const int R = expdec_r(), rb = expdec_rows_per_block(2 * (int) L.n_ff, 16 * R, cap_groups, g_expdec_rb.load(std::memory_order_relaxed));
        std::fprintf(stderr, "strata expdec: CUDA%d gate/up type %d: expdec_gu_kernel R %d MINB %d, %d rows per block, grid %d x %lld "
                             "(cap %lld groups)%s\n", dev, ty, R, g_expdec_minb.load(std::memory_order_relaxed) >= 4 ? 4 : 2, rb,
                     (2 * (int) L.n_ff + rb - 1) / rb, (long long) gy, (long long) cap_groups,
                     cs != cudaStreamCaptureStatusNone ? ", captured into a graph" : "");
    } else {
        const int R = expdec_dr(), lanes = ty == 20 ? 8 : 16;
        const int rb = expdec_rows_per_block((int) L.n_embd, (256 / lanes) * R, cap_groups, g_expdec_drb.load(std::memory_order_relaxed));
        std::fprintf(stderr, "strata expdec: CUDA%d down type %d: expdec_down_kernel R %d, %d rows per block, grid %d x %lld "
                             "(cap %lld groups)%s\n", dev, ty, R, rb, ((int) L.n_embd + rb - 1) / rb, (long long) gy,
                     (long long) cap_groups, cs != cudaStreamCaptureStatusNone ? ", captured into a graph" : "");
    }
}

// false: EXPDEC is off or does not take this layout (the caller launches the default kernels)
bool expdec_gu(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
               const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, float* gate,
               float* up) {
    if (!expdec_mode() || g_old_kernels) return false;
    if (!expdec_gu_ok(L)) { expdec_note(L, true, false, s, gy, cap_groups); return false; }
    expdec_note(L, true, true, s, gy, cap_groups);
    switch (L.gu_type) {
        case 16: expdec_gu_t<16>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 17: expdec_gu_t<17>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 18: expdec_gu_t<18>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 21: expdec_gu_t<21>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        default: expdec_gu_t<22>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    }
    return true;
}
template<int TD, int R>
void expdec_down_r(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    if (gy <= 0 || gy > 65535 || L.n_embd <= 0) return;
    constexpr int LANES = TD == 20 ? 8 : 16;
    const int nrow = (int) L.n_embd;
    const int rb = expdec_rows_per_block(nrow, (256 / LANES) * R, cap_groups, g_expdec_drb.load(std::memory_order_relaxed));
    const dim3 grid((unsigned) ((nrow + rb - 1) / rb), (unsigned) gy);
    expdec_down_kernel<TD, R><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, rb);
}
template<int TD>
void expdec_down_t(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    switch (expdec_dr()) {
        case 1: expdec_down_r<TD, 1>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 2: expdec_down_r<TD, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: expdec_down_r<TD, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    }
}
bool expdec_down(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    if (!expdec_mode() || g_old_kernels) return false;
    if (!expdec_down_ok(L)) { expdec_note(L, false, false, s, gy, cap_groups); return false; }
    expdec_note(L, false, true, s, gy, cap_groups);
    if (L.d_type == 20) expdec_down_t<20>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else expdec_down_t<42>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    return true;
}

// STRATA_SM86_DOWN_WS (opt-in, default 0 = off): bit-exact sm_86 down kernels for n_ff=640:
//   =1 or =6: IQ4_NL (20) -> sm86_down_iq4nl_clean_kernel (rb=32, 0 stack spill); Q2_0 (42) -> expdec_down_kernel<42,2> (rb=64)
//   =5:       Q2_0-only (expdec_down_kernel<42,2>, rb=64), leaving IQ4_NL on default
// Hoisted into a lock-free atomic cache to eliminate per-dispatch getenv overhead.
int sm86_down_ws_mode() noexcept {
    static std::atomic<int> cached{-1};
    int mode = cached.load(std::memory_order_acquire);
    if (mode < 0) {
        const int v = env_int_or("STRATA_SM86_DOWN_WS", 0);
        mode = (v == 1 || v == 5 || v == 6) ? v : 0;
        cached.store(mode, std::memory_order_release);
    }
    return mode;
}
bool sm86_down_ws_ok(const NativeExpertLayout& L) {
    return (L.d_type == 20 || (L.d_type == 42 && L.n_embd % 2 == 0)) && L.n_ff == 32 * ED_HB && L.n_embd > 0 &&
           L.had_block == 0 && L.d_row == (size_t) (L.d_type == 20 ? 360 : 180);
}
void sm86_down_ws_note(const NativeExpertLayout& L, int mode, cudaStream_t s, int64_t gy, int64_t cap_groups) {
    static std::atomic<uint8_t> seen[64]{};
    if (L.d_type < 0 || L.d_type >= 64 || seen[L.d_type].exchange(1, std::memory_order_relaxed) != 0) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(s, &cs);
    int dev = -1;
    (void) cudaGetDevice(&dev);
    const int rb = L.d_type == 20 ? 32 : 64;
    const char* kname = L.d_type == 20 ? "sm86_down_iq4nl_clean_kernel" : "expdec_down_kernel<42,2>";
    std::fprintf(stderr, "strata sm86-down-ws: CUDA%d down type %d: %s (mode=%d rb=%d), grid %d x %lld (cap %lld)%s\n",
                 dev, L.d_type, kname, mode, rb, ((int) L.n_embd + rb - 1) / rb, (long long) gy, (long long) cap_groups,
                 cs != cudaStreamCaptureStatusNone ? ", captured into a graph" : "");
}
bool sm86_down_ws(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s,
                  const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                  const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    const int mode = sm86_down_ws_mode();
    if (gy <= 0 || gy > 65535 || mode == 0 || g_old_kernels || g_no_sub16_gu || !sm86_down_ws_ok(L)) return false;
    if (mode == 5 && L.d_type != 42) return false;
    sm86_down_ws_note(L, mode, s, gy, cap_groups);
    if (L.d_type == 20) {
        const dim3 grid((unsigned) ((L.n_embd + 31) / 32), (unsigned) gy);
        sm86_down_iq4nl_clean_kernel<<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        const dim3 grid((unsigned) ((L.n_embd + 63) / 64), (unsigned) gy);
        expdec_down_kernel<42, 2><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, 64);
    }
    return true;
}

template<int TG>
void launch_gu(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
               float* gate, float* up) {
    // the sub-16 rows (row_dot_80_sub16 / row_dot_64_sub16) cover 80 dots (n_embd 2560) and opt-in 64 dots (n_embd 2048).
    const int gu_n_calls = (int) ((L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb);
    const bool g_no_sub16_gu = ::strata::kernels::g_no_sub16_gu ||
                               !((L.n_embd == 2560 && gu_n_calls == 80) ||
                                 (g_qwen4_subwarp && L.n_embd == 2048 && (L.n_ff & 7) == 0 && gu_n_calls == 64));
    if constexpr (!kSplit<TG>) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_old_kernels || split_off<TG>()) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if constexpr (kStageIqGrid<TG>) {
        if constexpr (TG == 144 || TG == 145) {   // tq_sub8_on: the 8-lane trellis rows, 32 rows a block
            if (tq_sub8_on() && (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb == 160) {
                dim3 g8 = grid;
                g8.x = (unsigned) ((2 * L.n_ff + 31) / 32);
                native_gu_multi_kernel<TG, true, true><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                return;
            }
        }
        if (!g_stage_grid || ((TG == 18 || TG == 21) && !stage_tables_on()) || (kTqType<TG> && !tq_stage_on())) {
            if (g_no_sub16_gu) native_gu_multi_kernel<TG, false, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else native_gu_multi_kernel<TG, false, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        dim3 sg = grid;
        if constexpr (kTqType<TG>) sg.x = (grid.x + tq_row_chunks() - 1) / tq_row_chunks();   // the staged codebook is paid once per chunks
        if (g_no_sub16_gu) native_gu_multi_kernel<TG, true, false><<<sg, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else native_gu_multi_kernel<TG, true, true><<<sg, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        if (g_no_sub16_gu) native_gu_multi_kernel<TG, false, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else native_gu_multi_kernel<TG, false, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}

// 147-verify: STRATA_GU_SWIGLU=1 runs gate/up, SwiGLU and the q8_1 blocks as native_gu_swiglu_kernel, where launch_gu would
// run native_gu_multi_kernel's 16-lane path (n_embd 2560, the split formats); bitwise the same hq.  Unset: on for a compute
// capability 12.0 card (sm120_series.hpp; RTX PRO 5000, 6 pairs: decode +0.6% story, +0.9% code, +0.5% 8K, 6/6 each, the
// same tokens), off elsewhere; STRATA_GU_SWIGLU=0 turns it off.
bool gu_swiglu_on() {
    static std::atomic<int> env_cached{-2};   // -2 uninit, -1 unset, 0 off, 1 on
    int env = env_cached.load(std::memory_order_acquire);
    if (env == -2) {
        const char* v = std::getenv("STRATA_GU_SWIGLU");
        if (v == nullptr || v[0] == '\0') {
            env = -1;
        } else {
            char* end = nullptr;
            const long parsed = std::strtol(v, &end, 10);
            env = (end != v && parsed != 0) ? 1 : 0;
        }
        env_cached.store(env, std::memory_order_release);
    }
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return false;
#else
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int st = per_dev[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        st = ok && strata::sm12x_default(maj, mnr, strata::kGb10GuSwiglu) ? 2 : 1;
        per_dev[dev].store(st, std::memory_order_release);
    }
    return st == 2;
#endif
}
template<int TG>
bool launch_gu_swiglu(const NativeExpertLayout& L, int64_t gy, cudaStream_t s, const unsigned long long* grp_ptr,
                      const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                      block_q8_1* hq) {
    if constexpr (!kSplit<TG>) {
        return false;
    } else {
        const bool is80 = L.n_embd == 2560 && (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb == 80;
        const bool is64 = g_qwen4_subwarp && L.n_embd == 2048 && (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb == 64;
        if (g_old_kernels || split_off<TG>() || g_no_sub16_gu || L.had_block != 0 || !(is80 || is64) || L.n_ff % 32 != 0 || L.n_ff <= 0) return false;
        const dim3 grid((unsigned) (L.n_ff / 32), (unsigned) gy);
        bool stage = false;
        if constexpr (kStageIqGrid<TG>) stage = g_stage_grid && !((TG == 18 || TG == 21) && !stage_tables_on()) && !(kTqType<TG> && !tq_stage_on());
        if constexpr (kStageIqGrid<TG>) {
            if (is80) {
                if (stage) native_gu_swiglu_kernel<TG, true, 80><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                else native_gu_swiglu_kernel<TG, false, 80><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
            } else {
                if (stage) native_gu_swiglu_kernel<TG, true, 64><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                else native_gu_swiglu_kernel<TG, false, 64><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
            }
        } else {
            if (is80) native_gu_swiglu_kernel<TG, false, 80><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
            else native_gu_swiglu_kernel<TG, false, 64><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        }
        return true;
    }
}

template<int TD>
void launch_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out) {
    const bool no_sub_down = g_no_sub16_gu || (L.n_ff == 512 && !g_qwen4_subwarp);
    if constexpr (!kSplit<TD>) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (g_old_kernels || split_off<TD>()) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if constexpr (kTqType<TD>) {   // the trellis down types: the codebook staged where tq_stage_on() or tq_sub8_on()
        if (tq_stage_on() || tq_sub8_on()) {
            if (no_sub_down) native_down_multi_kernel<TD, false, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else native_down_multi_kernel<TD, true, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
        else if (no_sub_down) native_down_multi_kernel<TD, false, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_multi_kernel<TD, true, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if constexpr (kStageIqGrid<TD> && !kTqType<TD>) {
        const bool stage = g_stage_grid && g_qwen4_subwarp && L.n_ff == 512 && !((TD == 18 || TD == 21) && !stage_tables_on());
        if (no_sub_down) native_down_multi_kernel<TD, false, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else if (stage) native_down_multi_kernel<TD, true, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_multi_kernel<TD, true, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if (no_sub_down) native_down_multi_kernel<TD, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else native_down_multi_kernel<TD, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
// ---------------------------------------------------------------- STRATA_DOWN_WS: the decode down projection, staged
// (opt-in, default off; cc 6.0 only).  native_down_multi_kernel's IQ4_NL (K 40, n_ff 640) and Q2_0 (K 20) rows read each
// weight as 2-byte loads, an item at a time, straight from global memory, and a block (32 / 16 rows) waits on that.
// Here a block copies its rows (IQ4_NL 32, Q2_0 64: 11,520 bytes) into shared memory with 16-byte loads - one round
// trip, all in flight - reads the plan words before the group test and the entries' destination rows before the weights
// land, and then runs the production row dots on the copy: the same 8 / 16-lane sub-warp, lane t, items, float
// expressions and order (row_dot_40_sub8 / row_dot_20_sub16: s += item t (+ t + 32), s16, s8, s24, the __fadd_rn's,
// xor 4..1 / 8..1, * sd).  Two integer-only changes inside an item: the dp4a emulation's byte products are taken from
// the table lookup's bytes with vmad byte selectors (no interleaving byte_perm), and IQ4_NL's lookup uses raw prmt
// selectors (bit 3, sign replicate, only touches the bytes the low/high merge drops; lhsi's nibbles are 0..7, so no
// 0x7777 masks).  An item's int32 sum is the sum of the same int8 x int8 products, so every output is bit for bit
// native_down_multi_kernel's (memcmp equal on all 48 layers of the Swift 1.5 IQ3_S pack, all 512 experts, 1-6
// entries a group and T = 1..4 plans; native_expert_bench checks it against mode 0 and mode 8 by output hash).
#if defined(STRATA_EXPERIMENTAL_SM60) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL)
#define STRATA_DOWN_WS_BUILT 1   // the CUDA build with STRATA_EXPERIMENTAL_SM60 only
#else
#define STRATA_DOWN_WS_BUILT 0
#endif
#if STRATA_DOWN_WS_BUILT
#define STRATA_DWS_VMAD(r, a, sa, b, sb) asm("vmad.s32.s32.s32 %0, %1.b" #sa ", %2.b" #sb ", %0;" : "+r"(r) : "r"(a), "r"(b))

__device__ __forceinline__ uint32_t dws_prmt(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// get_int_from_table_16(q4, kvalues_iq4nl) before its 0x6420 / 0x7531 interleave: t0 = T(v0) T(v16) T(v1) T(v17),
// t1 = T(v2) T(v18) T(v3) T(v19).  low = prmt(T0..7, q) is right for codes < 8, high = prmt(T8..15, q ^ 0x8..) for
// codes >= 8, and the merge with lhsi (nibbles 0..7) takes exactly those bytes - the same bytes as __byte_perm's masked
// selectors give.
__device__ __forceinline__ void dws_iq4_tab(uint32_t q4, int& t0, int& t1) {
    const uint32_t* table32 = (const uint32_t*) kvalues_iq4nl;
    const uint32_t lhsi = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t qx = q4 ^ 0x88888888u;
    t0 = (int) dws_prmt(dws_prmt(table32[0], table32[1], q4), dws_prmt(table32[2], table32[3], qx), lhsi);
    t1 = (int) dws_prmt(dws_prmt(table32[0], table32[1], q4 >> 16), dws_prmt(table32[2], table32[3], qx >> 16), lhsi >> 16);
}

struct DwsIq4W { int t0[2], t1[2]; float dw; };

__device__ __forceinline__ DwsIq4W dws_iq4_load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    DwsIq4W r;
#pragma unroll
    for (int l = 0; l < 2; ++l) dws_iq4_tab((uint32_t) get_int_b2(bq4->qs, iqs + l), r.t0[l], r.t1[l]);
    r.dw = __half2float(bq4->d);
    return r;
}

// = Split<20>::apply(Split<20>::load(...)): x_l = (t0.b0 t0.b2 t1.b0 t1.b2) . q8[l], y_l = (t0.b1 t0.b3 t1.b1 t1.b3) . q8[l + 4]
__device__ __forceinline__ float dws_iq4_apply(const DwsIq4W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int A = q8[l + 0], B = q8[l + 4];
        STRATA_DWS_VMAD(sumi, r.t0[l], 0, A, 0);
        STRATA_DWS_VMAD(sumi, r.t0[l], 2, A, 1);
        STRATA_DWS_VMAD(sumi, r.t1[l], 0, A, 2);
        STRATA_DWS_VMAD(sumi, r.t1[l], 2, A, 3);
        STRATA_DWS_VMAD(sumi, r.t0[l], 1, B, 0);
        STRATA_DWS_VMAD(sumi, r.t0[l], 3, B, 1);
        STRATA_DWS_VMAD(sumi, r.t1[l], 1, B, 2);
        STRATA_DWS_VMAD(sumi, r.t1[l], 3, B, 3);
    }
    const float d = r.dw * __low2float(bq8_1->ds);
    return d * sumi;
}

// row_dot_40_sub8<20, NC, true> (t < 8: its k loop is k = t, t + 32), the five items' words loaded first
template<int NC>
__device__ __forceinline__ void dws_row40(const uint8_t* row, const block_q8_1* x, int t, float (&s)[NC]) {
    const int k0 = t, k1 = t + 32, k2 = t + 16, k3 = t + 8, k4 = t + 24;
    const DwsIq4W w0 = dws_iq4_load(row, k0 / 2, 2 * (k0 % 2));
    const DwsIq4W w1 = dws_iq4_load(row, k1 / 2, 2 * (k1 % 2));
    const DwsIq4W w2 = dws_iq4_load(row, k2 / 2, 2 * (k2 % 2));
    const DwsIq4W w3 = dws_iq4_load(row, k3 / 2, 2 * (k3 % 2));
    const DwsIq4W w4 = dws_iq4_load(row, k4 / 2, 2 * (k4 % 2));
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const block_q8_1* xc = x + 20 * c;
        s[c] = 0.0f;
        s[c] += dws_iq4_apply(w0, xc + k0 / 2, 2 * (k0 % 2));
        s[c] += dws_iq4_apply(w1, xc + k1 / 2, 2 * (k1 % 2));
        {
            float s16 = 0.0f;
            s16 += dws_iq4_apply(w2, xc + k2 / 2, 2 * (k2 % 2));
            s[c] = __fadd_rn(s[c], s16);
        }
        float s8 = 0.0f;
        s8 += dws_iq4_apply(w3, xc + k3 / 2, 2 * (k3 % 2));
        {
            float s24 = 0.0f;
            s24 += dws_iq4_apply(w4, xc + k4 / 2, 2 * (k4 % 2));
            s[c] = __fadd_rn(s[c], __fadd_rn(s8, s24));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
        s[c] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s[c]), 0x164, 0xF, 0xF, true));
        s[c] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s[c]), 0x162, 0xF, 0xF, true));
        s[c] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s[c]), 0x161, 0xF, 0xF, true));
#else
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
#endif
    }
}

// Split<42>::load before its 0x5140 / 0x7362 interleave (qx = qe.b0 qo.b0 qe.b1 qo.b1, qy = qe.b2 qo.b2 qe.b3 qo.b3)
struct DwsQ2W { int qe[4], qo[4]; float d2; };

__device__ __forceinline__ DwsQ2W dws_q2_load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    DwsQ2W r;
    r.d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        r.qe[j] = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        r.qo[j] = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
    }
    return r;
}

// = Split<42>::apply, the 32 products summed in two int32 chains
__device__ __forceinline__ float dws_q2_apply(const DwsQ2W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int a[2] = { 0, 0 };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        int& x = a[j & 1];
        STRATA_DWS_VMAD(x, u, 0, r.qe[j], 0);
        STRATA_DWS_VMAD(x, u, 1, r.qo[j], 0);
        STRATA_DWS_VMAD(x, u, 2, r.qe[j], 1);
        STRATA_DWS_VMAD(x, u, 3, r.qo[j], 1);
        STRATA_DWS_VMAD(x, v, 0, r.qe[j], 2);
        STRATA_DWS_VMAD(x, v, 1, r.qo[j], 2);
        STRATA_DWS_VMAD(x, v, 2, r.qe[j], 3);
        STRATA_DWS_VMAD(x, v, 3, r.qo[j], 3);
    }
    const int sumi = a[0] + a[1];
    const float d8 = __low2float(bq8_1_chunk->ds);
    return r.d2 * d8 * sumi;
}

// row_dot_20_sub16<42, NC, true>
template<int NC>
__device__ __forceinline__ void dws_row20(const uint8_t* row, const block_q8_1* x, int t, float (&s)[NC]) {
    const DwsQ2W w = dws_q2_load(row, t / 2, t % 2);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = 0.0f;
        s[c] += dws_q2_apply(w, x + 20 * c + (t / 2) * 2, t % 2);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16;
        const DwsQ2W w2 = dws_q2_load(row, k / 2, k % 2);
#pragma unroll
        for (int c = 0; c < NC; ++c) s16[c] += dws_q2_apply(w2, x + 20 * c + (k / 2) * 2, k % 2);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = __fadd_rn(s[c], s16[c]);
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
        s[c] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s[c]), 0x168, 0xF, 0xF, true));
        s[c] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s[c]), 0x164, 0xF, 0xF, true));
        s[c] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s[c]), 0x162, 0xF, 0xF, true));
        s[c] += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(s[c]), 0x161, 0xF, 0xF, true));
#else
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
#endif
    }
}

// NC entries of one row; every lane of the sub-warp holds the same sum (butterfly), lane c stores entry c
template<int TD, int NC>
__device__ __forceinline__ void dws_rows(const uint8_t* wr, const block_q8_1* s_hq, int t, float sd, float* __restrict__ out,
                                         const int (&dst)[NC], int64_t n_embd, int r) {
    float s[NC];
    if constexpr (TD == 20) dws_row40<NC>(wr, s_hq, t, s);
    else dws_row20<NC>(wr, s_hq, t, s);
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (t == c) out[(size_t) dst[c] * n_embd + r] = s[c] * sd;
}

// grid (n_embd / RB, gy), 256 threads: RB = 32 IQ4_NL rows (one pass of 8-lane rows) or 64 Q2_0 rows (four passes of
// 16-lane rows); entries NCMAX at a time (1: a T = 1 window, every group one entry; 4: as GRP_NC)
template<int TD, int NCMAX>
__global__ void __launch_bounds__(256, 4) native_down_ws_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups,
                                                                const int32_t* __restrict__ ent_dst,
                                                                const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                float* __restrict__ out) {
    constexpr int LPR = TD == 20 ? 8 : 16, RPP = 256 / LPR, P = TD == 20 ? 1 : 4, RB = RPP * P;
    constexpr int DROW = TD == 20 ? 360 : 180, WB = RB * DROW, NV = (WB / 16 + 255) / 256;
    static_assert(WB % 16 == 0, "16-byte copies");
    STRATA_SHARED_ALIGN16_U32(s_w, WB / 4);
    STRATA_SHARED_ALIGN16_U32(s_hq_buf, NCMAX * 20 * 9);
    const int tid = threadIdx.x, t = tid % LPR, sub = tid / LPR;
    const int r0 = blockIdx.x * RB;
    const int nrow = min(RB, (int) L.n_embd - r0);
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    // the plan words of this block row's first group before the test (gridDim.y <= cap_groups: in bounds)
    int g = blockIdx.y;
    unsigned long long gpu = grp_ptr[g];
    int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int ng = *n_groups;
    for (; g < ng; g += gridDim.y) {   // the group stride, as native_down_multi_kernel
        if (g != (int) blockIdx.y) {
            STRATA_HIP_LDS_BARRIER();
            gpu = grp_ptr[g];
            e0 = grp_start[g];
            e1 = grp_start[g + 1];
        }
        const uint8_t* gp = (const uint8_t*) gpu + L.down_off + (size_t) r0 * DROW;
        const float sd = L.tail_off ? ((const float*) (gpu + L.tail_off))[2] : 1.0f;
        int dst[NCMAX];
#pragma unroll
        for (int c = 0; c < NCMAX; ++c) dst[c] = ent_dst[min(e0 + c, e1 - 1)];
        const int nbytes = nrow * DROW;
        if ((((uintptr_t) gp) & 15) == 0 && (nbytes & 15) == 0) {
            const uint4* src = reinterpret_cast<const uint4*>(gp);
            uint4* dw = reinterpret_cast<uint4*>(s_w);
            uint4 v[NV];
#pragma unroll
            for (int k = 0; k < NV; ++k)
                if (tid + 256 * k < (nbytes >> 4)) v[k] = __ldg(src + tid + 256 * k);
#pragma unroll
            for (int k = 0; k < NV; ++k)
                if (tid + 256 * k < (nbytes >> 4)) dw[tid + 256 * k] = v[k];
        } else {
            const uint16_t* s2 = reinterpret_cast<const uint16_t*>(gp);
            uint16_t* d2 = reinterpret_cast<uint16_t*>(s_w);
            for (int i = tid; i < (nbytes >> 1); i += 256) d2[i] = s2[i];
        }
        for (int e = e0; e < e1; e += NCMAX) {
            const int n = min(NCMAX, e1 - e);
            if (e != e0) {
                STRATA_HIP_LDS_BARRIER();
#pragma unroll
                for (int c = 0; c < NCMAX; ++c) dst[c] = ent_dst[min(e + c, e1 - 1)];
            }
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
            for (int i = tid; i < n * 180; i += 256) s_hq_buf[i] = src[i];
            STRATA_HIP_LDS_BARRIER();
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const int rl = p * RPP + sub;
                if (rl >= nrow) continue;
                const uint8_t* wr = reinterpret_cast<const uint8_t*>(s_w) + rl * DROW;
                const int r = r0 + rl;
                if constexpr (NCMAX == 1) {
                    const int d1[1] = { dst[0] };
                    dws_rows<TD, 1>(wr, s_hq, t, sd, out, d1, L.n_embd, r);
                } else {
                    static_assert(NCMAX == 4, "NCMAX 1 or 4");
                    if (n == 1) {
                        const int d1[1] = { dst[0] };
                        dws_rows<TD, 1>(wr, s_hq, t, sd, out, d1, L.n_embd, r);
                    } else if (n == 2) {
                        const int d2[2] = { dst[0], dst[1] };
                        dws_rows<TD, 2>(wr, s_hq, t, sd, out, d2, L.n_embd, r);
                    } else if (n == 3) {
                        const int d3[3] = { dst[0], dst[1], dst[2] };
                        dws_rows<TD, 3>(wr, s_hq, t, sd, out, d3, L.n_embd, r);
                    } else {
                        const int d4[4] = { dst[0], dst[1], dst[2], dst[3] };
                        dws_rows<TD, 4>(wr, s_hq, t, sd, out, d4, L.n_embd, r);
                    }
                }
            }
        }
    }
}
#undef STRATA_DWS_VMAD

// STRATA_DOWN_WS=1 on a compute capability 6.0 device: the IQ4_NL / Q2_0 down rows at n_ff 640 take
// native_down_ws_kernel (whatever the expert mode: it is bitwise mode 0's, and mode 8's matches mode 0)
bool down_ws_on(const NativeExpertLayout& L) {
    static std::atomic<int> env_cached{-1};
    int env = env_cached.load(std::memory_order_acquire);
    if (env < 0) {
        env = env_on("STRATA_DOWN_WS") ? 1 : 0;
        env_cached.store(env, std::memory_order_release);
    }
    if (!env || g_old_kernels || g_no_sub16_gu || L.n_ff != 640 || (L.d_type != 20 && L.d_type != 42)) return false;
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int st = per_dev[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        st = (major == 6 && minor == 0) ? 2 : 1;
        per_dev[dev].store(st, std::memory_order_release);
    }
    return st == 2;
}

void launch_down_ws(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                    const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    const int rb = L.d_type == 20 ? 32 : 64;
    const dim3 grid((unsigned) ((L.n_embd + rb - 1) / rb), (unsigned) gy);
    const bool one = cap_groups <= 10;   // a T = 1 window: ten groups of one entry
    if (L.d_type == 20) {
        if (one) native_down_ws_kernel<20, 1><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_ws_kernel<20, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        if (one) native_down_ws_kernel<42, 1><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_ws_kernel<42, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}
#endif  // STRATA_DOWN_WS_BUILT


}  // namespace
