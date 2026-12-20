// Split from native_mmvq.cu: validation helpers and packed Q8_0 / Q6_K layouts.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) exclusive.
#pragma once

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_mmvq_packed requires Wave32 on RX 7800 XT (gfx1101)");
#endif

namespace {

inline cudaError_t mmvq_stream_sync(cudaStream_t s) {
    const cudaError_t q = cudaStreamQuery(s);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaStreamSynchronize(s);
}

inline cudaError_t mmvq_event_sync(cudaEvent_t e) {
    const cudaError_t q = cudaEventQuery(e);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaEventSynchronize(e);
}

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_NCOLS) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null HIP stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        const bool use_nt = std::is_same_v<Weight, Q80Block> && dev_class() == 4 &&
                            mmvq_nt_weights_enabled(std::size_t(n_out) * std::size_t(n_in / 32) * sizeof(Weight));
        if (use_nt) {
            native_small_mmvq_kernel<Weight, Qi, false, true><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
        } else {
            native_small_mmvq_kernel<Weight, Qi, false, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
        }
    }
    launch_check();
}

// STRATA_Q8_SM60=1 (opt-in, written for Pascal GP100): every Q8_0 dense matrix and the head get the packed planes
// below and run q8sm60::kernel on them (q8_sm60.cuh) instead of the exact kernels.
bool q8_sm60_on() {
#if defined(__HIPCC__)
    return false;   // a CUDA kernel for one NVIDIA chip: HIP builds never compile it
#else
    const bool yes = mmvq_env_flag("STRATA_Q8_SM60", false);
    if (yes) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata q8 sm60: Q8_0 decode GEMVs on the Pascal kernel (STRATA_Q8_SM60=1)\n");
    }
    return yes;
#endif
}
bool q8_inplace_on() {
    const bool yes = mmvq_env_flag("STRATA_Q8_INPLACE", false);
    if (yes) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata q8 inplace: eligible dense Q8_0 matrices packed in-place (+0 MiB VRAM)\n");
    }
    return yes;
}
#if !defined(__HIPCC__)
int q8_inplace_min_out() {
    const char* e = std::getenv("STRATA_Q8_INPLACE_MIN_OUT");
    const int n = (e && !mmvq_env_disabled(e)) ? mmvq_parse_env_int(e, 0) : 0;
    return n >= 1 ? n : 640;
}
#include "q8_sm60.cuh"
#endif

// ============================ STRATA_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// Lossless load-time repack of a Q8_0 matrix into aligned qs + d planes, read with MALL-preserving cached loads on RDNA3.
// Every output is BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
#if defined(__HIPCC__)
#define STRATA_Q8P_LOAD(p) (*(p))
#else
#define STRATA_Q8P_LOAD(p) __ldcs(p)
#endif
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_q8_0_packed_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    __shared__ alignas(16) float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        const std::size_t row_base = std::size_t(row) * nb;
        const int8_t* row_qs = qs + row_base * 32;
        const half* row_dpl = dpl + row_base;
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const int* p = reinterpret_cast<const int*>(row_qs + std::size_t(kbx) * 32) + kqs;
#if defined(__HIPCC__)
            const uint64_t v64 = STRATA_Q8P_LOAD(reinterpret_cast<const uint64_t*>(p));
            const int v0 = static_cast<int>(static_cast<uint32_t>(v64));
            const int v1 = static_cast<int>(static_cast<uint32_t>(v64 >> 32));
            const float d0 = __half2float(__ushort_as_half(STRATA_Q8P_LOAD(reinterpret_cast<const uint16_t*>(row_dpl + kbx))));
#else
            const int v0 = STRATA_Q8P_LOAD(p);
            const int v1 = STRATA_Q8P_LOAD(p + 1);
            const float d0 = row_dpl[kbx];
#endif
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const uint64_t u64 = load_u64_b2(xb->qs, kqs);
                int sumi = mmvq_dp4a(v0, static_cast<int>(static_cast<uint32_t>(u64)), 0);
                sumi = mmvq_dp4a(v1, static_cast<int>(static_cast<uint32_t>(u64 >> 32)), sumi);
                const float d1 = __low2float(xb->ds);
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        mmvq_lds_barrier();
        if constexpr (TS) {
            if (threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
                constexpr int P = s26ts::pow2_ceil(NCOLS);
                float v[P];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                    for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                    v[j] = tmp[j];
                }
#pragma unroll
                for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
                const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
                const int j = s26ts::tsum_token<P>(int(threadIdx.x));
                if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
            }
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

struct Q8Packed { const int8_t* qs; const half* d; int n_in, n_out; };
std::mutex& q8_packed_mutex() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

inline int q8p_persist_grid() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e_grid = std::getenv("STRATA_Q8P_GRID");
        const int parsed = (e_grid && !mmvq_env_disabled(e_grid)) ? mmvq_parse_env_int(e_grid, 0) : 0;
        v = parsed > 0 ? parsed : (dev_class() == 4 ? 720 : Q8P_PERSIST_GRID);
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

template<int NCOLS>
void q8_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    if (w.n_in <= 0 || w.n_out <= 0) return;
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, q8p_persist_grid()) : w.n_out;
    if (grid <= 0) return;
    if (s26_tsum_on())
        native_q8_0_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                          persist ? grid : w.n_out);
    else
        native_q8_0_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                    persist ? grid : w.n_out);
}

bool q8_packed_shape(int n_in, int n_out) {
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    Q8Packed entry{};
    {
        std::lock_guard<std::mutex> lk(q8_packed_mutex());
        auto& registry = q8_packed_registry();
        if (registry.empty()) return false;
        const auto found = registry.find(weights);
        if (found == registry.end()) return false;
        entry = found->second;
    }
#if !defined(__HIPCC__)
    if ((q8_sm60_on() || q8_inplace_on()) && entry.n_in == n_in && entry.n_out == n_out) {
        validate_shape(n_in, ncols, 32);
        validate_pointer(x_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        // (the kernel takes at most q8sm60::MAX_COLS columns; a 9..16-row window is run in passes, each column bitwise
        // the one-column result, as native_mmvq does for more than MAX_NCOLS)
        bool all = true;
        for (int j = 0; all && j < ncols; j += q8sm60::MAX_COLS) {
            const int nj = ncols - j < q8sm60::MAX_COLS ? ncols - j : q8sm60::MAX_COLS;
            all = q8sm60::launch(entry.qs, entry.d,
                                 static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * std::size_t(n_in / Q8K),
                                 y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, static_cast<cudaStream_t>(stream));
        }
        if (all) {
            launch_check();
            return true;
        }
        if (static_cast<const void*>(entry.qs) == weights) {
            std::fprintf(stderr, "strata q8 inplace: q8sm60 declined in-place tensor (%d x %d, ncols=%d)\n",
                         n_out, n_in, ncols);
            std::abort();
        }
        // a shape the Pascal kernel declines: the exact packed kernel only where it was measured, else the GGUF layout
        if (!q8_packed_shape(n_in, n_out)) return false;
    }
#endif
    const bool in_place = static_cast<const void*>(entry.qs) == weights;
    if (entry.n_in != n_in || entry.n_out != n_out) {
        if (in_place) {
            std::fprintf(stderr,
                         "strata q8 inplace: shape mismatch on in-place tensor (registered %d x %d, called %d x %d, ncols=%d)\n",
                         entry.n_out, entry.n_in, n_out, n_in, ncols);
            std::abort();
        }
        return false;
    }
    if (!in_place && ncols > 1 && !g_multi_exact) return false;   // non-inplace packed = the EXACT layout only
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(entry, x, y, s); break;
        case 2: q8_packed_launch<2>(entry, x, y, s); break;
        case 3: q8_packed_launch<3>(entry, x, y, s); break;
        case 4: q8_packed_launch<4>(entry, x, y, s); break;
        case 5: q8_packed_launch<5>(entry, x, y, s); break;
        case 6: q8_packed_launch<6>(entry, x, y, s); break;
        case 7: q8_packed_launch<7>(entry, x, y, s); break;
        case 8: q8_packed_launch<8>(entry, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: q8_packed_launch<9>(entry, x, y, s); break;
        case 10: q8_packed_launch<10>(entry, x, y, s); break;
        case 11: q8_packed_launch<11>(entry, x, y, s); break;
        case 12: q8_packed_launch<12>(entry, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: q8_packed_launch<13>(entry, x, y, s); break;
        case 14: q8_packed_launch<14>(entry, x, y, s); break;
        case 15: q8_packed_launch<15>(entry, x, y, s); break;
        case 16: q8_packed_launch<16>(entry, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}

// ============================ STRATA_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
int g_q6p_grid_override = 0;   // the self-test's grid sweep (STRATA_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_Q6P_GRID");
        const int g = (e && !mmvq_env_disabled(e)) ? mmvq_parse_env_int(e, 0) : 0;
        v = g > 0 ? g : (dev_class() == 4 ? 720 : 640);
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void native_q6_k_packed_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                          const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    __shared__ alignas(16) float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        const std::size_t row_base = std::size_t(row) * nb;
        const int* row_ql = ql + row_base * 32 + iqs;
        const int* row_qh = qh + row_base * 16 + qh_word;
        const int8_t* row_sc = sc + row_base * 16 + scale_offset;
        const half* row_dpl = dpl + row_base;
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const int vl = STRATA_Q8P_LOAD(row_ql + std::size_t(kbx) * 32);
            const int vh = STRATA_Q8P_LOAD(row_qh + std::size_t(kbx) * 16) >> vh_shift;
            const int vi0 = mmvq_sub32_bytes((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = mmvq_sub32_bytes(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int8_t* scales = row_sc + std::size_t(kbx) * 16;
            const int sc0 = scales[0];
            const int sc1 = scales[4];
#if defined(__HIPCC__)
            const float d = __half2float(__ushort_as_half(STRATA_Q8P_LOAD(reinterpret_cast<const uint16_t*>(row_dpl + kbx))));
#else
            const float d = row_dpl[kbx];
#endif
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby;
                const int u0 = reinterpret_cast<const int*>(xb[bq8_offset].qs)[iqs % 8];
                const int u1 = reinterpret_cast<const int*>(xb[bq8_offset + 2].qs)[iqs % 8];
                const float d80 = __low2float(xb[bq8_offset].ds);
                const float d81 = __low2float(xb[bq8_offset + 2].ds);
                const float sumf = d80 * (mmvq_dp4a(vi0, u0, 0) * sc0) +
                                   d81 * (mmvq_dp4a(vi1, u1, 0) * sc1);
                tmp[j] += d * sumf;
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        mmvq_lds_barrier();
        if constexpr (TS) {
            if (threadIdx.y == 0) {
                constexpr int P = s26ts::pow2_ceil(NCOLS);
                float v[P];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                    for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                    v[j] = tmp[j];
                }
#pragma unroll
                for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
                const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
                const int j = s26ts::tsum_token<P>(int(threadIdx.x));
                if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
            }
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
// Row-local reader uses the legacy global-plane arithmetic and reduction
// order, but differs in address calculations and the lifetime of T1 x.
template<int NCOLS, bool TS, bool Cached>
__launch_bounds__(WARPS * WARP, STRATA_MMVQ_MIN_BLOCKS_HIP4)
__global__ void swift_q6_k_row_packed_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                          const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    constexpr int nb = swift_q6_pack::blocks;
    constexpr int x_stride = swift_q6_pack::width / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    __shared__ alignas(16) float partial[2][WARPS - 1][NCOLS][WARP];
    static_assert(!Cached || NCOLS == 1);
    constexpr int waves = WARPS * WARP / 32;
    constexpr int rounds = swift_q6_pack::blocks / waves;
    static_assert(swift_q6_pack::blocks % waves == 0);
    struct Act { int u0, u1; half2 d0, d1; };
    Act act[Cached ? rounds : 1];
    if constexpr (Cached) {
#pragma unroll
        for (int i = 0; i < rounds; ++i) {
            const auto* xb = x + (tid / 32 + i * waves) * 8 + bq8_offset;
            act[i] = {reinterpret_cast<const int*>(xb[0].qs)[iqs % 8],
                      reinterpret_cast<const int*>(xb[2].qs)[iqs % 8], xb[0].ds, xb[2].ds};
        }
    }
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        const size_t r = std::size_t(row) * swift_q6_pack::row_bytes;
        const int* row_ql = ql + r / sizeof(int) + iqs;
        const int* row_qh = qh + r / sizeof(int) + qh_word;
        const int8_t* row_sc = sc + r + scale_offset;
        const half* row_dpl = dpl + r / sizeof(half);
        // Keep the even/odd-wave partial accumulation order. The explicit
        // two-read layout keeps a whole activation tile live at T1 only.
        auto accum = [&](int kbx, int k) {
            const std::size_t block = kbx;
            const int vl = STRATA_Q8P_LOAD(row_ql + block * 32);
            const int vh = STRATA_Q8P_LOAD(row_qh + block * 16) >> vh_shift;
            const int vi0 = mmvq_sub32_bytes((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = mmvq_sub32_bytes(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int8_t* scales = row_sc + block * 16;
            const int sc0 = scales[0];
            const int sc1 = scales[4];
            const float d = __half2float(__ushort_as_half(
                STRATA_Q8P_LOAD(reinterpret_cast<const uint16_t*>(row_dpl + block))));
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                Act a;
                if constexpr (Cached) a = act[k];
                else {
                    const Q81Block* xb = x + std::size_t(j) * x_stride + kby + bq8_offset;
                    a = {reinterpret_cast<const int*>(xb[0].qs)[iqs % 8],
                         reinterpret_cast<const int*>(xb[2].qs)[iqs % 8], xb[0].ds, xb[2].ds};
                }
                const int u0 = a.u0, u1 = a.u1;
                const float d80 = __low2float(a.d0);
                const float d81 = __low2float(a.d1);
                const float sumf = d80 * (mmvq_dp4a(vi0, u0, 0) * sc0) +
                                   d81 * (mmvq_dp4a(vi1, u1, 0) * sc1);
                tmp[j] += d * sumf;
            }
        };
        if constexpr (Cached) {
#pragma unroll
            for (int k = 0; k < rounds; ++k) accum(tid / 32 + k * waves, k);
        } else {
            for (int kbx = tid / 32; kbx < nb; kbx += waves) accum(kbx, 0);
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        mmvq_lds_barrier();
        if constexpr (TS) {
            if (threadIdx.y == 0) {
                constexpr int P = s26ts::pow2_ceil(NCOLS);
                float v[P];
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                    for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                    v[j] = tmp[j];
                }
#pragma unroll
                for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
                const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
                const int j = s26ts::tsum_token<P>(int(threadIdx.x));
                if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
            }
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}
#endif

bool g_q6_bypass = false;

struct Q6Packed {
    void* base; const int* ql; const int* qh; const int8_t* sc; const half* d;
    int n_in, n_out;
    bool swift_rows = false;
    bool swift_act_cache = false;
};
std::mutex& q6_packed_mutex() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
std::atomic<unsigned> swift_q6_row_regs{0};
#endif

bool has_swift_q6_rows(const void* weights, int type) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if (type == 14 && swift_q6_row_regs.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        const auto& registry = q6_packed_registry();
        const auto it = registry.find(weights);
        return it != registry.end() && it->second.swift_rows;
    }
#endif
    (void)weights; (void)type;
    return false;
}

template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    if (w.n_in <= 0 || w.n_out <= 0) return;
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (grid <= 0) return;
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if (w.swift_rows) {
        auto submit = [&]<bool Cached>() {
            if (s26_tsum_on())
                swift_q6_k_row_packed_kernel<NCOLS, true, Cached><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(
                    w.ql, w.qh, w.sc, w.d, x, y, w.n_out, grid);
            else
                swift_q6_k_row_packed_kernel<NCOLS, false, Cached><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(
                    w.ql, w.qh, w.sc, w.d, x, y, w.n_out, grid);
            strata::dispatch::kernel(strata::dispatch::kHead, Cached ? 67 : 66, 14, w.n_in, w.n_out, NCOLS);
        };
        if constexpr (NCOLS == 1) {
            if (w.swift_act_cache) {
                submit.template operator()<true>();
                return;
            }
        }
        submit.template operator()<false>();
        return;
    }
#endif
    if (s26_tsum_on())
        native_q6_k_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
        native_q6_k_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    Q6Packed entry{};
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        auto& registry = q6_packed_registry();
        if (registry.empty()) return false;
        const auto found = registry.find(weights);
        if (found == registry.end()) return false;
        entry = found->second;
    }
    const bool match = entry.n_in == n_in && entry.n_out == n_out;
    if (entry.swift_rows) {
        if (!match) throw std::invalid_argument("Swift Q6 row-packed head dimension mismatch");
    } else if (!match || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q6_packed_launch<1>(entry, x, y, s); break;
        case 2: q6_packed_launch<2>(entry, x, y, s); break;
        case 3: q6_packed_launch<3>(entry, x, y, s); break;
        case 4: q6_packed_launch<4>(entry, x, y, s); break;
        case 5: q6_packed_launch<5>(entry, x, y, s); break;
        case 6: q6_packed_launch<6>(entry, x, y, s); break;
        case 7: q6_packed_launch<7>(entry, x, y, s); break;
        case 8: q6_packed_launch<8>(entry, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: q6_packed_launch<9>(entry, x, y, s); break;
        case 10: q6_packed_launch<10>(entry, x, y, s); break;
        case 11: q6_packed_launch<11>(entry, x, y, s); break;
        case 12: q6_packed_launch<12>(entry, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: q6_packed_launch<13>(entry, x, y, s); break;
        case 14: q6_packed_launch<14>(entry, x, y, s); break;
        case 15: q6_packed_launch<15>(entry, x, y, s); break;
        case 16: q6_packed_launch<16>(entry, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}
} // namespace

bool native_q8_0_packed_enabled() {
    return mmvq_env_flag("STRATA_Q8_PACKED", false) || q8_sm60_on();
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    if (q8_sm60_on()) return n_in >= 128 && n_in % 32 == 0 && n_out > 0;   // the Pascal kernel takes any of them
    if (q8_inplace_on() && native_q8_0_inplace_eligible(n_in, n_out)) return true;
    return q8_packed_shape(n_in, n_out);
}

bool native_q8_0_inplace_enabled() {
    return q8_inplace_on();
}

bool native_q8_0_inplace_eligible(int n_in, int n_out) {
#if defined(__HIPCC__)
    return q8_packed_shape(n_in, n_out);
#else
    return n_in >= 128 && n_in % 32 == 0 && n_out >= q8_inplace_min_out() &&
           q8sm60::smem_bytes(q8sm60::MAX_COLS, n_in) <= q8sm60::device_max_smem();
#endif
}

bool native_q8_0_is_inplace(const void* weights) {
    if (!weights) return false;
    std::lock_guard<std::mutex> lk(q8_packed_mutex());
    auto& reg = q8_packed_registry();
    if (reg.empty()) return false;
    const auto it = reg.find(weights);
    return it != reg.end() && static_cast<const void*>(it->second.qs) == weights;
}

bool native_q8_0_packed_lookup(const void* gguf_weights, const int8_t** qs, const void** d_half,
                               int* n_in, int* n_out) {
    if (!gguf_weights) return false;
    std::lock_guard<std::mutex> lk(q8_packed_mutex());
    auto& reg = q8_packed_registry();
    if (reg.empty()) return false;
    const auto it = reg.find(gguf_weights);
    if (it == reg.end()) return false;
    if (qs) *qs = it->second.qs;
    if (d_half) *d_half = it->second.d;
    if (n_in) *n_in = it->second.n_in;
    if (n_out) *n_out = it->second.n_out;
    return true;
}

namespace {
// packed copies made here (the head), freed by release; null: packed in place (release only unregisters it)
std::unordered_map<const void*, void*>& q8_sm60_owned() {
    static std::unordered_map<const void*, void*> owned;
    return owned;
}
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet);
} // namespace

bool native_q8_0_sm60_pack(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, false);
}
bool native_q8_0_sm60_pack_quiet(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, true);
}

namespace {
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what; (void) quiet;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    {
        std::lock_guard<std::mutex> lk(q8_packed_mutex());
        if (q8_packed_registry().count(weights)) return true;
    }
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    if (count == 0) return false;
    const std::size_t bytes = count * 34;
    void* packed = nullptr;
    if (cudaMalloc(&packed, bytes) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: no VRAM for the packed %s (%.0f MiB); it keeps the GGUF layout\n", what,
                     double(bytes) / 1048576.0);
        return false;
    }
    auto* qs = static_cast<int8_t*>(packed);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    q8sm60::pack_kernel<<<unsigned((count + 255) / 256), 256>>>(static_cast<const Q80Block*>(weights), qs, d, count);
    if (mmvq_stream_sync(nullptr) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(packed);
        std::fprintf(stderr, "strata q8 sm60: packing the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(q8_packed_mutex());
        q8_packed_registry()[weights] = Q8Packed{qs, d, n_in, n_out};
        q8_sm60_owned()[weights] = packed;
    }
    if (!quiet)
        std::fprintf(stderr, "strata q8 sm60: packed %s (%d x %d, %.0f MiB more VRAM)\n", what, n_out, n_in,
                     double(bytes) / 1048576.0);
    return true;
#endif
}
} // namespace

void native_q8_0_sm60_release(const void* weights) {
    if (!weights) return;
    void* to_free = nullptr;
    {
        std::lock_guard<std::mutex> lk(q8_packed_mutex());
        auto& owned = q8_sm60_owned();
        const auto it = owned.find(weights);
        if (it == owned.end()) return;
        q8_packed_registry().erase(weights);
        to_free = it->second;
        owned.erase(it);
    }
    if (to_free) cudaFree(to_free);
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    if (!gguf_blocks || !out || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) return;
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if ((reinterpret_cast<std::uintptr_t>(packed) & 7u) != 0u)
        throw std::invalid_argument("Q8_0 packed: packed buffer must be 8-byte aligned");
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    std::lock_guard<std::mutex> lk(q8_packed_mutex());
    q8_packed_registry()[gguf_weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) {
    if (!gguf_weights) return;
    std::lock_guard<std::mutex> lk(q8_packed_mutex());
    q8_packed_registry().erase(gguf_weights);
}

bool native_q8_0_sm60_pack_in_place(void* weights, int n_in, int n_out, const char* what) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    {
        std::lock_guard<std::mutex> lk(q8_packed_mutex());
        if (q8_packed_registry().count(weights)) return true;
    }
    // The GGUF blocks are gone afterwards, so only where q8_packed_mmvq can never fall back to the GGUF-layout kernels
    // (every column count fits the kernel's shared-memory planes) and its 16-byte weight loads stay aligned
    if (q8sm60::smem_bytes(q8sm60::MAX_COLS, n_in) > q8sm60::device_max_smem() || reinterpret_cast<std::uintptr_t>(weights) % 16 != 0)
        return native_q8_0_sm60_pack(weights, n_in, n_out, what);
    const std::size_t bytes = std::size_t(n_in / 32) * std::size_t(n_out) * 34;   // both layouts: 34 bytes per 32
    std::vector<uint8_t> blocks(bytes), planes(bytes);
    if (cudaMemcpy(blocks.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: reading the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    native_q8_0_pack_host(blocks.data(), planes.data(), n_in, n_out);
    if (cudaMemcpy(weights, planes.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        // a partial write leaves neither layout: put the blocks back
        const bool restored = cudaMemcpy(weights, blocks.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: writing the packed %s failed; %s\n", what,
                     restored ? "it keeps the GGUF layout" : "its GGUF blocks could not be restored either");
        return false;
    }
    native_q8_0_packed_register(weights, weights, n_in, n_out);
    {
        std::lock_guard<std::mutex> lk(q8_packed_mutex());
        q8_sm60_owned()[weights] = nullptr;
    }
    return true;   // the caller says what it packed
#endif
}

bool native_q6_k_packed_enabled() {
    return mmvq_env_flag("STRATA_Q6_PACKED", false);
}

bool native_q6_k_packed_inplace_enabled() {
    return mmvq_env_flag("STRATA_Q6_PACKED_INPLACE", false);
}

bool native_q6_k_pack_in_place(void* weights, int n_in, int n_out, const char* what) {
    if (!weights || (reinterpret_cast<std::uintptr_t>(weights) & 3u) != 0u ||
        n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        if (q6_packed_registry().count(weights)) return true;
    }
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (cudaMemcpy(host.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned (total <= bytes + 768 <= bytes + 1024)
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    if (total > bytes + 1024) return false;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    if (cudaMemcpy(weights, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        const bool restored = cudaMemcpy(weights, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata: STRATA_Q6_PACKED_INPLACE write failed for %s; %s\n", what,
                     restored ? "restored GGUF layout" : "failed to restore GGUF layout");
        return false;
    }
    auto* base = static_cast<uint8_t*>(weights);
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        q6_packed_registry()[weights] = Q6Packed{weights, reinterpret_cast<const int*>(base),
                                                 reinterpret_cast<const int*>(base + o_qh),
                                                 reinterpret_cast<const int8_t*>(base + o_sc),
                                                 reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    }
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED_INPLACE=1 packed the %s in place (%d x %d, +0.0 MiB VRAM, saved %.1f MiB)\n",
                 what, n_out, n_in, total / 1048576.0);
    return true;
}

bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what) {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        if (q6_packed_registry().count(weights)) return true;
    }
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (cudaMemcpy(host.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, total) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemcpy(dev, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev); cudaGetLastError(); return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        q6_packed_registry()[weights] = Q6Packed{dev, reinterpret_cast<const int*>(base),
                                                 reinterpret_cast<const int*>(base + o_qh),
                                                 reinterpret_cast<const int8_t*>(base + o_sc),
                                                 reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    }
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // STRATA_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("STRATA_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        cudaStream_t s = nullptr;
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        auto cleanup_selftest = [&]() {
            if (e0) (void) cudaEventDestroy(e0);
            if (e1) (void) cudaEventDestroy(e1);
            if (dx) (void) cudaFree(dx);
            if (ya) (void) cudaFree(ya);
            if (yb) (void) cudaFree(yb);
            if (s) (void) cudaStreamDestroy(s);
        };
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            native_q6_k_unpack(weights);
            return false;
        }
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = __floats2half2_rn(0.001f + float(r >> 8) * 1e-9f, 0.0f);
        }
        if (cudaMalloc(&dx, hx.size() * sizeof(Q81Block)) != cudaSuccess ||
            cudaMalloc(&ya, std::size_t(4) * n_out * 4) != cudaSuccess ||
            cudaMalloc(&yb, std::size_t(4) * n_out * 4) != cudaSuccess ||
            cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaEventCreate(&e0) != cudaSuccess ||
            cudaEventCreate(&e1) != cudaSuccess) {
            (void) cudaGetLastError();
            cleanup_selftest();
            native_q6_k_unpack(weights);
            return false;
        }
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            if (mmvq_stream_sync(s) != cudaSuccess ||
                cudaMemcpy(a.data(), ya, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(c.data(), yb, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                (void) cudaGetLastError();
                same = false;
                break;
            }
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    float ms = 0;
                    if (cudaEventRecord(e0, s) == cudaSuccess) {
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                        if (cudaEventRecord(e1, s) != cudaSuccess || mmvq_event_sync(e1) != cudaSuccess ||
                            cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ms = 0;
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "strata: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "strata: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        float ms = 0;
                        if (cudaEventRecord(e0, s) == cudaSuccess) {
                            for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                            if (cudaEventRecord(e1, s) != cudaSuccess || mmvq_event_sync(e1) != cudaSuccess ||
                                cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ms = 0;
                            }
                        } else {
                            (void) cudaGetLastError();
                        }
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "strata: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        cleanup_selftest();
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {
constexpr int swift_pack_rows_per_block = 4;
__global__ __launch_bounds__(128) void swift_q6_pack_rows_kernel(uint32_t* words) {
    constexpr int nw = swift_q6_pack::row_bytes / 4;
    static_assert(swift_q6_pack::vocab % swift_pack_rows_per_block == 0);
    __shared__ alignas(16) uint32_t raw[swift_pack_rows_per_block][nw];
    const int group = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    auto* dst = words + (std::size_t(blockIdx.x) * swift_pack_rows_per_block + std::size_t(group)) * std::size_t(nw);
    // Each row is disjoint. The one barrier freezes all original blocks
    // in LDS before any lane writes to the same raw/packed allocation.
    for (int i = lane; i < nw; i += 32) raw[group][i] = dst[i];
    __syncthreads();
    for (int i = lane; i < nw; i += 32) {
        dst[i] = swift_q6_pack::pack_word(i, [&](int j) {
            return uint16_t(raw[group][j / 2] >> (16 * (j % 2)));
        });
    }
}
}  // namespace
#endif

namespace {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
bool swift_q6_is_gfx1101_wave32() {
    static std::atomic<int8_t> per_dev[64] = {};
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void)hipGetLastError();
        return false;
    }
    int8_t cached = per_dev[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        cached = (prop.warpSize == 32 && gfx_arch_is(prop.gcnArchName, "gfx1101")) ? 1 : -1;
        per_dev[dev].store(cached, std::memory_order_relaxed);
    }
    return cached > 0;
}
#endif
}  // namespace

SwiftQ6Pack native_swift_q6_pack_rows(void* weights, int n_in, int n_out, bool act_cache) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    if (!weights || (reinterpret_cast<uintptr_t>(weights) & 15u) ||
        !swift_q6_pack::shape(n_in, n_out) || !g_multi_exact) return SwiftQ6Pack::Unavailable;
    if (!swift_q6_is_gfx1101_wave32()) return SwiftQ6Pack::Unavailable;
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        auto& registry = q6_packed_registry();
        if (auto it = registry.find(weights); it != registry.end()) {
            return it->second.swift_rows ? SwiftQ6Pack::Ready : SwiftQ6Pack::Unavailable;
        }
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void)cudaGetLastError();
        return SwiftQ6Pack::Unavailable;  // no write yet
    }
    auto* base = static_cast<uint8_t*>(weights);
    // Allocate the dispatch record before touching device bytes. A bad_alloc
    // here can safely fall back to the unchanged loader.
    try {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        q6_packed_registry().emplace(weights, Q6Packed{weights, reinterpret_cast<const int*>(base),
            reinterpret_cast<const int*>(base + swift_q6_pack::qh_byte),
            reinterpret_cast<const int8_t*>(base + swift_q6_pack::scale_byte),
            reinterpret_cast<const half*>(base + swift_q6_pack::d_byte), n_in, n_out, true, act_cache});
    } catch (const std::bad_alloc&) {
        (void)cudaStreamDestroy(stream);
        return SwiftQ6Pack::Unavailable;
    }
    const int pack_blocks = n_out / swift_pack_rows_per_block;
    if (pack_blocks <= 0) {
        {
            std::lock_guard<std::mutex> lk(q6_packed_mutex());
            q6_packed_registry().erase(weights);
        }
        (void)cudaStreamDestroy(stream);
        return SwiftQ6Pack::Unavailable;
    }
    swift_q6_pack_rows_kernel<<<unsigned(pack_blocks), 128, 0, stream>>>(
        static_cast<uint32_t*>(weights));
    const bool submitted = cudaGetLastError() == cudaSuccess;
    const bool complete = submitted && (mmvq_stream_sync(stream) == cudaSuccess);
    (void)cudaStreamDestroy(stream);
    if (!submitted || !complete) {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        q6_packed_registry().erase(weights);
        return SwiftQ6Pack::Failure;  // never fall back to a possibly overwritten GGUF row
    }
    // No caller dispatches this view during initialization. Publish only
    // after the contents and dispatch record are both ready.
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        swift_q6_row_regs.fetch_add(1, std::memory_order_release);
    }
    std::fprintf(stderr, "strata native head: Swift Q6_K row-pack completed gfx1101\n");
    if (act_cache)
        std::fprintf(stderr, "strata native head: Swift Q6_K row-pack activation tile enabled for T=1\n");
    return SwiftQ6Pack::Ready;
#else
    (void)weights; (void)n_in; (void)n_out; (void)act_cache;
    return SwiftQ6Pack::Unavailable;
#endif
}

void native_q6_k_unpack(const void* weights) {
    if (!weights) return;
    void* to_free = nullptr;
    {
        std::lock_guard<std::mutex> lk(q6_packed_mutex());
        auto& registry = q6_packed_registry();
        const auto found = registry.find(weights);
        if (found == registry.end()) return;
        if (found->second.base != weights) to_free = found->second.base;
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
        if (found->second.swift_rows) swift_q6_row_regs.fetch_sub(1, std::memory_order_release);
#endif
        registry.erase(found);
    }
    if (to_free) cudaFree(to_free);
}
