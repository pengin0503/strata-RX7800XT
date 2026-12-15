// src/kernels/cuda/kv_stream.cu - see include/strata/kernels/kv_stream.hpp.
// PR #19 Lane 02: hardened async H2D/D2H ring invariants without HIP Graphs, 64-bit byte-offset safety
// for 1M context (Qwen4-35B-A3B & Qwen4-27B Dense), miss-list OOB protection, and Wave32 mask portability.
// R37 Lane 08: non-temporal 128-bit/64-bit streaming loads for cold host KV pages (zero 64 MiB MALL pollution),
// Wave32 DPP lookup aggregation (32x fewer LDS atomics), and vectorized int4 reset stores.
// Wave 2 Lane 6: STRATA_GFX11_KV_BANDWIDTH_OPT (default ON on gfx1101 via lock-free std::atomic + std::strtol),
// 128-bit uint4 Q4_64 cold unpack (16B NT load -> 2x 16B coalesced VRAM stores), tiered hot temporal vs
// cold non-temporal page streaming for 32K/128K/256K long context on RX 7800 XT (64 MiB MALL).
#include "strata/kernels/kv_stream.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/kv_mall_hint.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
constexpr unsigned kRx7800XtCopyBlocks = 120u;   // 2 workgroups/CU across 60 CUs
#define STRATA_KVS_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#define STRATA_KVS_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "kv_stream.cu requires Wave32 (gfx1101)");
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define STRATA_KVS_HAS_NT_LOAD 1
#endif
#endif
#endif
#ifndef STRATA_KVS_HAS_NT_LOAD
#define STRATA_KVS_HAS_NT_LOAD 0
#endif

#if STRATA_KVS_HAS_NT_LOAD
using kvs_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using kvs_u32x2 = uint32_t __attribute__((ext_vector_type(2)));
#endif

// MALL-aware streaming loads:
//   - NT=true  (cold-tier sweeps / packed Q4_64 host pages): __builtin_nontemporal_load on AMD HIP
//              (global_load_b128/b64 slc) or __ldcs on CUDA so cold pages never evict 64 MiB MALL.
//   - NT=false (hot-window pages): temporal __ldg so recently accessed KV stays warm in MALL/L2.
template <bool NT = true>
__device__ __forceinline__ uint4 kvs_load_u4(const uint4* ptr) {
    if constexpr (NT) {
#if STRATA_KVS_HAS_NT_LOAD
        const kvs_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const kvs_u32x4*>(ptr));
        return make_uint4(v[0], v[1], v[2], v[3]);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return __ldg(ptr);
    }
}

template <bool NT = true>
__device__ __forceinline__ uint2 kvs_load_u2(const uint2* ptr) {
    if constexpr (NT) {
#if STRATA_KVS_HAS_NT_LOAD
        const kvs_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const kvs_u32x2*>(ptr));
        return make_uint2(v[0], v[1]);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return __ldg(ptr);
    }
}

template <bool NT = true>
__device__ __forceinline__ uint32_t kvs_load_u32(const uint32_t* ptr) {
    if constexpr (NT) {
#if STRATA_KVS_HAS_NT_LOAD
        return __builtin_nontemporal_load(ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return __ldg(ptr);
    }
}

template <bool NT = true>
__device__ __forceinline__ uint8_t kvs_load_u8(const uint8_t* ptr) {
    if constexpr (NT) {
#if STRATA_KVS_HAS_NT_LOAD
        return __builtin_nontemporal_load(ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return __ldg(ptr);
    }
}

__device__ __forceinline__ void kv_stream_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// In-register Wave32 inclusive prefix sum using RDNA3 DPP row_shr (1,2,4,8) + permlanex16 (zero ds_bpermute LDS).
__device__ __forceinline__ int wave32_inclusive_scan_i32(int x, int lane) {
#if defined(__HIP_DEVICE_COMPILE__)
    x += __builtin_amdgcn_update_dpp(0, x, 0x111, 0xF, 0xF, true);  // row_shr:1, bound_ctrl:1 (zero fill)
    x += __builtin_amdgcn_update_dpp(0, x, 0x112, 0xF, 0xF, true);  // row_shr:2
    x += __builtin_amdgcn_update_dpp(0, x, 0x114, 0xF, 0xF, true);  // row_shr:4
    x += __builtin_amdgcn_update_dpp(0, x, 0x118, 0xF, 0xF, true);  // row_shr:8
    const int carry = __builtin_amdgcn_permlanex16(x, x, 0xffffffffu, 0xffffffffu, false, false);
    if (lane >= 16) x += carry;
    return x;
#else
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(kWarpFullMask, x, o);
        if (lane >= o) x += y;
    }
    return x;
#endif
}

inline long kvs_strtol_env(const char* name, long fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v && *end == '\0') ? parsed : fallback;
}

// Lock-free per-device gfx1101 Wave32 detection cache (0=unknown, 1=other, 2=gfx1101 Wave32).
inline bool kvs_is_gfx1101_wave32_device() noexcept {
    static std::atomic<int> dev_state[64]{};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int st = dev_state[dev].load(std::memory_order_acquire);
    if (st == 0) {
        bool ok = false;
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            ok = (prop.warpSize == 32 && std::strstr(prop.gcnArchName, "gfx1101") != nullptr);
        } else {
            (void) cudaGetLastError();
        }
#endif
        st = ok ? 2 : 1;
        dev_state[dev].store(st, std::memory_order_release);
    }
    return st == 2;
}

// STRATA_GFX11_KV_BANDWIDTH_OPT: default ON on gfx1101 Wave32, OFF elsewhere unless explicitly > 0.
// Lock-free std::atomic device cache + dynamic std::strtol parsing (never static const getenv / atoi).
inline bool kvs_gfx11_bandwidth_opt_enabled() noexcept {
    const long env = kvs_strtol_env("STRATA_GFX11_KV_BANDWIDTH_OPT", -1L);
    if (env == 0L) return false;
    if (env > 0L) return true;
    return kvs_is_gfx1101_wave32_device();
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Guard non-capturable async H2D/D2H DMA helpers against accidental stream capture (Windows ROCm 10.2
// keeps HIP Graphs strictly OFF via STRATA_HIP_GRAPH=0).
void guard_not_capturing(cudaStream_t cs, const char* what) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &status) == cudaSuccess && status != cudaStreamCaptureStatusNone) {
        std::fprintf(stderr, "kv_stream: %s cannot run during active stream capture (HIP/CUDA Graphs must be OFF)\n",
                     what);
        std::exit(1);
    }
}

constexpr int RT = 1024;   // the resolve block (32 Wave32 warps)

// The per-block byte runs of the (up to four) pool arrays: block b of array i is bytes [b * len, (b + 1) * len).
struct Runs {
    const uint8_t* src[4];
    uint8_t* dst[4];
    int len[4];
    int n;
    KvColdSpan cold;
};

Runs runs_of(const QsaAttnPools& slots, const KvHostPools& host, int fmt, const QsaShapes& s) {
    const int rows = (int) (s.n_head_kv * s.page_size);
    Runs r{};
    if (fmt == kKvHybrid) {   // K8V4: int8 K codes, their scales, rotated q4_0 V
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        const int v = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.k_scale; r.dst[1] = (uint8_t*) slots.k_scale; r.len[1] = scales;
        r.src[2] = (const uint8_t*) host.v_q4;    r.dst[2] = (uint8_t*) slots.v_q4;    r.len[2] = v;
        r.n = 3;
    } else if (fmt == kKvQ4) {
        const int bytes = rows * (int) kv_q4_bytes_per_head((int) s.head_dim);
        r.src[0] = (const uint8_t*) host.k_q4; r.dst[0] = (uint8_t*) slots.k_q4; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_q4; r.dst[1] = (uint8_t*) slots.v_q4; r.len[1] = bytes;
        r.n = 2;
    } else if (fmt == kKvInt8) {
        r.cold = host.cold;
        const int codes = rows * (int) s.head_dim, scales = rows * (int) (s.head_dim / KV_Q8_GROUP) * 2;
        r.src[0] = (const uint8_t*) host.k_q;     r.dst[0] = (uint8_t*) slots.k_q;     r.len[0] = codes;
        r.src[1] = (const uint8_t*) host.v_q;     r.dst[1] = (uint8_t*) slots.v_q;     r.len[1] = codes;
        r.src[2] = (const uint8_t*) host.k_scale; r.dst[2] = (uint8_t*) slots.k_scale; r.len[2] = scales;
        r.src[3] = (const uint8_t*) host.v_scale; r.dst[3] = (uint8_t*) slots.v_scale; r.len[3] = scales;
        r.n = 4;
    } else {
        const int bytes = rows * (int) s.head_dim * 2;
        r.src[0] = (const uint8_t*) host.k_pool; r.dst[0] = (uint8_t*) slots.k_pool; r.len[0] = bytes;
        r.src[1] = (const uint8_t*) host.v_pool; r.dst[1] = (uint8_t*) slots.v_pool; r.len[1] = bytes;
        r.n = 2;
    }
    return r;
}

// Block-wide exclusive prefix sum of one int per thread (RT = 1024 threads = 32 Wave32 warps);
// `total` is the sum over the block. Uses RDNA3 DPP scan + WGP-safe LDS barriers.
__device__ __forceinline__ int block_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int x = wave32_inclusive_scan_i32(v, lane);
    if (lane == 31) warp_sums[w] = x;
    kv_stream_lds_barrier();
    if (w == 0) {
        warp_sums[lane] = wave32_inclusive_scan_i32(warp_sums[lane], lane);
    }
    kv_stream_lds_barrier();
    total = warp_sums[31];
    const int excl = x - v + (w > 0 ? warp_sums[w - 1] : 0);
    kv_stream_lds_barrier();
    return excl;
}

template <bool Hot>
__device__ __forceinline__ void resolve_body(KvStreamMap m, const int32_t* __restrict__ ids,
                                             const int32_t* __restrict__ steps, int n_q, int cap, int page_size) {
    __shared__ int s_nmiss, s_lookups, s_cut;
    __shared__ __align__(16) int warp_sums[32];
    int epoch = m.ctl[0] + 1;
    if (epoch <= 0) epoch = 1;
    if (threadIdx.x == 0) { s_nmiss = 0; s_lookups = 0; }
    kv_stream_lds_barrier();
    // 1. hits take this epoch and their reference bit; a missing block is claimed exactly once (-1 -> -2).
    //    Bounds-checked against [0, m.n_blocks) and miss_block capacity m.n_slots.
    const int n_slots = (int) m.n_slots;
    int lookups = 0, live = 0;
    for (int q = 0; q < n_q; ++q) {
        if constexpr (Hot) {
            // Per sequence, not global across groups. Read live positions on replay, never latch a high
            // water mark: rejected speculation and prefix reuse can shorten the next window.
            const int cells = steps[q * kStepCount + kStepNKv];
            if (cells > live) live = cells;
        }
        const int raw_width = steps[q * kStepCount + kStepWidth];
        const int width = raw_width < 0 ? 0 : (raw_width > cap ? cap : raw_width);
        const int32_t* qi = ids + (long long) q * cap;
        const bool ps4 = (page_size == 4);
        for (int i = threadIdx.x; i < width; i += RT) {
            const int cell = qi[i];
            if (cell < 0) continue;
            const int b = ps4 ? (cell >> 2) : (cell / page_size);
            if (b >= m.n_blocks) continue;
            if (i > 0) {
                const int prev = qi[i - 1];
                if (prev >= 0 && (ps4 ? (prev >> 2) : (prev / page_size)) == b) continue;   // ids are ascending: one lookup per block
            }
            ++lookups;
            const int sl = m.page_table[b];
            if (sl >= 0 && sl < n_slots) {
                m.slot_stamp[sl] = epoch;
                m.slot_ref[sl] = 1;
            } else if (sl == -1 && atomicCAS(&m.page_table[b], -1, -2) == -1) {
                const int idx = atomicAdd(&s_nmiss, 1);
                if (idx < n_slots) {
                    m.miss_block[idx] = b;
                } else {
                    // Miss list overflow: release the -2 reservation immediately so the block is not stuck.
                    m.page_table[b] = -1;
                }
            }
        }
    }
    // Wave32 DPP reduction cuts shared atomicAdd contention by 32x across the 1024-thread resolve block.
    {
        const int lane = threadIdx.x & 31;
        const int w_lookups = wave32_inclusive_scan_i32(lookups, lane);
        if (lane == 31 && w_lookups > 0) atomicAdd(&s_lookups, w_lookups);
    }
    __syncthreads();
    // 2. one victim per miss: a clock sweep from the hand. A slot this call uses (stamp == epoch) is never taken;
    //    a referenced one loses its bit as the hand passes it and is taken on the next pass.
    const int raw_need = s_nmiss;
    const int need = raw_need < n_slots ? raw_need : n_slots;
    const int n = n_slots;
    int hand = m.ctl[1];
    if (hand < 0 || hand >= n) hand = 0;
    KvHotWindow window{};
    if constexpr (Hot) window = kv_hot_window(m.hot, live, page_size);
    int got = 0;
    for (int scanned = 0; got < need && scanned < 3 * n; scanned += RT) {
        const int j = (int) (((long long) hand + threadIdx.x) % n);
        const bool mine = m.slot_stamp[j] == epoch;
        const int block = m.slot_block[j];
        bool cand = !mine && (block < 0 || m.slot_ref[j] == 0);
        // Protected slots still age below. Never skip a current hit, evict a token, or consume a
        // slot just to warm it. The third pass can take any unselected slot even under full pressure.
        if constexpr (Hot) cand = cand && !window.protect(block, scanned + (int) threadIdx.x, n);
        int total = 0;
        const int rank = block_scan(cand ? 1 : 0, warp_sums, total);
        const int want = need - got;
        if (threadIdx.x == 0) s_cut = RT;
        kv_stream_lds_barrier();
        if (cand && rank == want - 1) s_cut = threadIdx.x + 1;   // the hand stops just past the last slot taken
        kv_stream_lds_barrier();
        const int cut = s_cut;
        if (cand && rank < want) {
            m.miss_slot[got + rank] = j;
            m.slot_stamp[j] = epoch;   // taken: a sweep that wraps around must not take it twice
        } else if ((int) threadIdx.x < cut && !mine) {
            m.slot_ref[j] = 0;
        }
        got += total < want ? total : want;
        hand = (int) (((long long) hand + cut) % n);
        __syncthreads();
    }
    // 3. re-point the table; the copy kernel fills the slots
    const int placed = got < need ? got : need;
    for (int k = threadIdx.x; k < need; k += RT) {
        const int b = m.miss_block[k];
        if (k >= placed) { m.page_table[b] = -1; continue; }   // overflow: never happens with a legal n_slots
        const int sl = m.miss_slot[k];
        const int old = m.slot_block[sl];
        if (old >= 0 && old < m.n_blocks) m.page_table[old] = -1;
        m.slot_block[sl] = b;
        m.slot_stamp[sl] = epoch;
        m.slot_ref[sl] = 1;
        m.page_table[b] = sl;
    }
    if (threadIdx.x == 0) {
        m.ctl[0] = epoch;
        m.ctl[1] = hand;
        m.ctl[2] = placed;
        if (placed < raw_need) m.ctl[3] += 1;
        unsigned long long* c = reinterpret_cast<unsigned long long*>(m.ctl + 4);
        c[0] += (unsigned long long) placed;
        c[1] += (unsigned long long) s_lookups;
        c[2] += 1ull;
    }
}

template <bool Hot>
__global__ void STRATA_KVS_LB(RT, 1) resolve_kernel(KvStreamMap m, const int32_t* __restrict__ ids,
                                                     const int32_t* __restrict__ steps, int n_q, int cap,
                                                     int page_size) {
    resolve_body<Hot>(m, ids, steps, n_q, cap, page_size);
}

// Lean per-kernel parameter structs to stay well within CUDA/HIP 4 KB pass-by-value kernel argument limit.
struct KvResolveMapGroups {
    KvStreamMap map[kKvResolveMaxGroups];
    int first[kKvResolveMaxGroups];
    int ntok[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvResolveMapGroups) <= 2048, "gfx1101 4KB kernel param limit");

struct KvCopyGroups {
    int32_t* ctl[kKvResolveMaxGroups];
    int32_t* miss_block[kKvResolveMaxGroups];
    int32_t* miss_slot[kKvResolveMaxGroups];
    Runs runs[kKvResolveMaxGroups];
    int ng;
};
static_assert(sizeof(KvCopyGroups) <= 2048, "gfx1101 4KB kernel param limit");

// One block per distinct streamed slot: resolves all ntok[g] contiguous rows of slot g in a single epoch.
template <bool Hot>
__global__ void STRATA_KVS_LB(RT, 1) resolve_groups_kernel(KvResolveMapGroups mg, const int32_t* __restrict__ ids,
                                                            const int32_t* __restrict__ steps, int cap, int page_size) {
    const unsigned g = blockIdx.x;
    if ((int) g >= mg.ng) return;
    const KvStreamMap m = mg.map[g];
    const int first = mg.first[g];
    const int n_q = mg.ntok[g];
    resolve_body<Hot>(m, ids + (long long) first * cap, steps + (long long) first * kStepCount, n_q, cap, page_size);
}

// Bit-exact lookup table matching kv_q4_expand(0..15) in kv_cold_q4.hpp (eliminates branch + /7 per nibble).
__device__ __forceinline__ uint32_t kv_q4_expand4_u32(uint32_t nib4) {
    constexpr uint8_t kLut[16] = {
        uint8_t(int8_t(-127)), uint8_t(int8_t(-109)), uint8_t(int8_t(-91)), uint8_t(int8_t(-73)),
        uint8_t(int8_t(-54)),  uint8_t(int8_t(-36)),  uint8_t(int8_t(-18)), uint8_t(int8_t(0)),
        uint8_t(int8_t(18)),   uint8_t(int8_t(36)),   uint8_t(int8_t(54)),  uint8_t(int8_t(73)),
        uint8_t(int8_t(91)),   uint8_t(int8_t(109)),  uint8_t(int8_t(127)), uint8_t(int8_t(0))
    };
    return uint32_t(kLut[nib4 & 15u]) |
           (uint32_t(kLut[(nib4 >> 4) & 15u]) << 8) |
           (uint32_t(kLut[(nib4 >> 8) & 15u]) << 16) |
           (uint32_t(kLut[(nib4 >> 12) & 15u]) << 24);
}

// All runs remain aligned at page boundaries. A packed K or V page reads half the original
// bytes; expand directly to the INT8 reader layout. Scale runs have no packing or displacement.
// Tiered MALL policy:
//   - Cold Q4_64 packed spans & NT_LOAD=true sweeps use __builtin_nontemporal_load (zero 64 MiB MALL pollution).
//   - Hot-window pages (NT_LOAD=false) use temporal __ldg loads so active KV stays warm in MALL/L2.
template <bool NT_LOAD = true>
__device__ __forceinline__ void copy_page(const Runs& r, long long b, long long sl) {
    for (int a = 0; a < r.n; ++a) {
        if (r.src[a] == nullptr || r.dst[a] == nullptr || r.len[a] <= 0) continue;
        const uint64_t len = r.len[a];
        uint64_t offset = b * len;
        uint8_t* out = r.dst[a] + sl * len;
        if (a < 2 && r.cold.active()) {
            const bool packed = r.cold.contains(offset);
            offset = r.cold.offset(offset);
            if (packed) {
                const uint8_t* src_p = r.src[a] + offset;
                if ((len & 31u) == 0 && (reinterpret_cast<uintptr_t>(src_p) & 15u) == 0 &&
                    (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
                    // Wave 2 Lane 6: 16B NT PCIe/host uint4 read -> 2x 16B coalesced VRAM uint4 stores.
                    const auto* src = reinterpret_cast<const uint4*>(src_p);
                    auto* dst = reinterpret_cast<uint4*>(out);
                    for (unsigned i = threadIdx.x; i < len / 32; i += blockDim.x) {
                        const uint4 w = kvs_load_u4<true>(src + i);
                        uint4 v0, v1;
                        v0.x = kv_q4_expand4_u32(w.x);
                        v0.y = kv_q4_expand4_u32(w.x >> 16);
                        v0.z = kv_q4_expand4_u32(w.y);
                        v0.w = kv_q4_expand4_u32(w.y >> 16);
                        v1.x = kv_q4_expand4_u32(w.z);
                        v1.y = kv_q4_expand4_u32(w.z >> 16);
                        v1.z = kv_q4_expand4_u32(w.w);
                        v1.w = kv_q4_expand4_u32(w.w >> 16);
                        dst[i * 2 + 0] = v0;
                        dst[i * 2 + 1] = v1;
                    }
                } else if ((len & 15u) == 0 && (reinterpret_cast<uintptr_t>(src_p) & 7u) == 0 &&
                           (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
                    // Widened 8B NT PCIe read -> 16B coalesced VRAM store (1 iteration/thread for 2048B pages @ 128T).
                    const auto* src = reinterpret_cast<const uint2*>(src_p);
                    auto* dst = reinterpret_cast<uint4*>(out);
                    for (unsigned i = threadIdx.x; i < len / 16; i += blockDim.x) {
                        const uint2 w = kvs_load_u2<true>(src + i);
                        uint4 v;
                        v.x = kv_q4_expand4_u32(w.x);
                        v.y = kv_q4_expand4_u32(w.x >> 16);
                        v.z = kv_q4_expand4_u32(w.y);
                        v.w = kv_q4_expand4_u32(w.y >> 16);
                        dst[i] = v;
                    }
                } else {
                    const auto* src = reinterpret_cast<const uint32_t*>(src_p);
                    auto* dst = reinterpret_cast<uint64_t*>(out);
                    for (unsigned i = threadIdx.x; i < len / 8; i += blockDim.x) {
                        const uint32_t word = kvs_load_u32<true>(src + i);
                        const uint32_t lo = kv_q4_expand4_u32(word);
                        const uint32_t hi = kv_q4_expand4_u32(word >> 16);
                        dst[i] = uint64_t(lo) | (uint64_t(hi) << 32);
                    }
                }
                continue;
            }
        }
        const uint8_t* src_b = r.src[a] + offset;
        const uintptr_t align_bits = reinterpret_cast<uintptr_t>(src_b) | reinterpret_cast<uintptr_t>(out);
        if ((align_bits & 15u) == 0u) {
            const auto* src = reinterpret_cast<const uint4*>(src_b);
            auto* dst = reinterpret_cast<uint4*>(out);
            const unsigned n16 = len >> 4;
#pragma unroll 4
            for (unsigned i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = kvs_load_u4<NT_LOAD>(src + i);
            const unsigned tail_off = n16 << 4;
            for (unsigned i = tail_off + threadIdx.x; i < len; i += blockDim.x) out[i] = kvs_load_u8<NT_LOAD>(src_b + i);
        } else if ((align_bits & 3u) == 0u) {
            const auto* src = reinterpret_cast<const uint32_t*>(src_b);
            auto* dst = reinterpret_cast<uint32_t*>(out);
            const unsigned n4 = len >> 2;
            for (unsigned i = threadIdx.x; i < n4; i += blockDim.x) dst[i] = kvs_load_u32<NT_LOAD>(src + i);
            const unsigned tail_off = n4 << 2;
            for (unsigned i = tail_off + threadIdx.x; i < len; i += blockDim.x) out[i] = kvs_load_u8<NT_LOAD>(src_b + i);
        } else {
            for (unsigned i = threadIdx.x; i < len; i += blockDim.x) out[i] = kvs_load_u8<NT_LOAD>(src_b + i);
        }
    }
}

// Prompt chunks use an identity-layout INT8 staging pool. Read the same canonical values
// as the selected-page resolver, including the first, partially written page after a chunk.
__global__ void STRATA_KVS_LB(128, 4) stage_cold_kernel(Runs r, int64_t n_blocks) {
    for (int64_t b = blockIdx.x; b < n_blocks; b += gridDim.x) copy_page<true>(r, b, b);
}

// One block-row per distinct streamed slot (blockIdx.y = g): copies that slot's missed blocks from host into VRAM.
template <bool NT_LOAD = true>
__global__ void STRATA_KVS_LB(128, 4) copy_groups_kernel(KvCopyGroups cg) {
    const unsigned g = blockIdx.y;
    if ((int) g >= cg.ng) return;
    const int need = cg.ctl[g][2];
    if (need <= 0) return;
    const int32_t* miss_block = cg.miss_block[g];
    const int32_t* miss_slot = cg.miss_slot[g];
    const Runs r = cg.runs[g];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = miss_block[k], sl = miss_slot[k];
        if (b < 0 || sl < 0) continue;
        copy_page<NT_LOAD>(r, b, sl);
    }
}

// One block per missed block (grid-stride): copy its runs from the host copy into its slot, 16 B per thread.
template <bool NT_LOAD = true>
__global__ void STRATA_KVS_LB(128, 4) copy_kernel(KvStreamMap m, Runs r) {
    const int need = m.ctl[2];
    for (int k = blockIdx.x; k < need; k += gridDim.x) {
        const long long b = m.miss_block[k], sl = m.miss_slot[k];
        if (b < 0 || sl < 0) continue;
        copy_page<NT_LOAD>(r, b, sl);
    }
}

__device__ __forceinline__ void fill_i32_vec4(int32_t* __restrict__ ptr, long long n, int32_t val,
                                              long long i0, long long st) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const long long n4 = n >> 2;
        const int4 v4 = make_int4(val, val, val, val);
        auto* p4 = reinterpret_cast<int4*>(ptr);
        for (long long i = i0; i < n4; i += st) p4[i] = v4;
        for (long long i = (n4 << 2) + i0; i < n; i += st) ptr[i] = val;
    } else {
        for (long long i = i0; i < n; i += st) ptr[i] = val;
    }
}

__global__ void STRATA_KVS_LB(256, 4) reset_kernel(KvStreamMap m) {
    const long long i0 = (long long) blockIdx.x * blockDim.x + threadIdx.x, st = (long long) gridDim.x * blockDim.x;
    fill_i32_vec4(m.page_table, m.n_blocks, -1, i0, st);
    fill_i32_vec4(m.slot_block, m.n_slots, -1, i0, st);
    fill_i32_vec4(m.slot_stamp, m.n_slots, -1, i0, st);
    fill_i32_vec4(m.slot_ref, m.n_slots, 0, i0, st);
    if (i0 < kKvCtlInts) m.ctl[i0] = 0;
}

__global__ void STRATA_KVS_LB(256, 4) ring_kernel(int32_t* table, long long n_blocks, long long n_slots) {
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks;
         i += (long long) gridDim.x * blockDim.x)
        table[i] = (int32_t) (i % n_slots);
}

void validate_map_ptrs(const KvStreamMap& m, const char* what) {
    if (!m.page_table || !m.slot_block || !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot ||
        m.n_blocks <= 0 || m.n_slots <= 0) {
        std::fprintf(stderr, "kv_stream: %s: invalid KvStreamMap (n_blocks=%lld, n_slots=%lld)\n", what,
                     (long long) m.n_blocks, (long long) m.n_slots);
        std::exit(1);
    }
}

}  // namespace

uint64_t kv_block_bytes(const QsaShapes& s, int fmt) {
    const uint64_t rows = (uint64_t) (s.n_head_kv * s.page_size);
    if (fmt == kKvHybrid)
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 +
               rows * kv_q4_bytes_per_head((int) s.head_dim);
    if (fmt == kKvQ4) return rows * kv_q4_bytes_per_head((int) s.head_dim) * 2;
    return fmt == kKvInt8 ? rows * (uint64_t) s.head_dim * 2 + rows * (uint64_t) (s.head_dim / KV_Q8_GROUP) * 2 * 2
                : rows * (uint64_t) s.head_dim * 2 * 2;
}

void kv_stream_reset(const KvStreamMap& m, void* stream) {
    validate_map_ptrs(m, "reset");
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned reset_blocks = kvs_gfx11_bandwidth_opt_enabled() ? kRx7800XtCopyBlocks : 128u;
    reset_kernel<<<reset_blocks, 256, 0, (cudaStream_t) stream>>>(m);
#else
    reset_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(m);
#endif
    check("reset");
}

void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream) {
    if (n_q <= 0) return;
    validate_map_ptrs(m, "resolve");
    if (s.n_head_kv <= 0 || s.page_size <= 0 || s.head_dim <= 0 || (s.head_dim % KV_Q8_GROUP) != 0 || cap <= 0) {
        std::fprintf(stderr, "kv_stream: resolve: invalid shapes/cap\n");
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    // one sweep step looks at RT consecutive slots `(hand + thread) % n_slots`; with fewer slots than RT two
    // threads see the same slot and may both take it for two different misses.  The engine never streams with fewer
    // than qsa_kv_resident_min() / page_size = 5,120 slots, so this is a guard, not a limit.
    if (m.n_slots < RT) {
        std::fprintf(stderr, "kv_stream: %lld slots is fewer than the resolve block (%d): the clock sweep would take a "
                             "slot twice\n", (long long) m.n_slots, RT);
        std::exit(1);
    }
    if (fmt == kKvInt8 && m.hot.enabled())
        resolve_kernel<true><<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    else
        resolve_kernel<false><<<1, RT, 0, (cudaStream_t) stream>>>(m, ids, steps, (int) n_q, (int) cap, (int) s.page_size);
    check("resolve");
    const Runs r = runs_of(slots, host, fmt, s);
    const uint64_t total_stream_bytes = (uint64_t) m.n_blocks * kv_block_bytes(s, fmt);
    const bool cold_nt = (total_stream_bytes > kUniversalKvMallSafeCapBytes) || r.cold.active();
    const bool use_nt = kvs_gfx11_bandwidth_opt_enabled() ? cold_nt : true;
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned copy_blocks = kvs_gfx11_bandwidth_opt_enabled() ? kRx7800XtCopyBlocks : 96u;
#else
    const unsigned copy_blocks = 96u;
#endif
    (use_nt ? copy_kernel<true> : copy_kernel<false>)<<<copy_blocks, 128, 0, (cudaStream_t) stream>>>(m, r);
    check("copy");
}

void kv_stream_resolve_groups(const KvResolveGroups& g, const int32_t* ids, const int32_t* steps, int64_t cap,
                              const QsaShapes& s, void* stream) {
    if (g.ng <= 0) return;
    if (g.ng > kKvResolveMaxGroups) {
        std::fprintf(stderr, "kv_stream_resolve_groups: ng %d exceeds %d\n", g.ng, kKvResolveMaxGroups);
        std::exit(1);
    }
    if (s.n_head_kv <= 0 || s.page_size <= 0 || s.head_dim <= 0 || (s.head_dim % KV_Q8_GROUP) != 0 || cap <= 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: invalid shapes/cap\n");
        std::exit(1);
    }
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_groups: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    KvResolveMapGroups mg{};
    KvCopyGroups cg{};
    mg.ng = cg.ng = g.ng;
    bool hot = false;
    bool any_cold = false;
    uint64_t total_stream_bytes = 0u;
    for (int i = 0; i < g.ng; ++i) {
        if (g.ntok[i] < 1 || g.map[i].n_slots < RT || !g.map[i].page_table || !g.map[i].ctl ||
            !g.map[i].slot_block || !g.map[i].slot_stamp || !g.map[i].slot_ref ||
            !g.map[i].miss_block || !g.map[i].miss_slot || g.map[i].n_blocks <= 0) {
            std::fprintf(stderr, "kv_stream_resolve_groups: invalid group %d (ntok=%d, n_slots=%lld)\n", i, g.ntok[i],
                         (long long) g.map[i].n_slots);
            std::exit(1);
        }
        // Hard invariant: every group MUST target a physically distinct KvStreamMap so CTAs never race on one map.
        for (int j = 0; j < i; ++j) {
            if (g.map[i].page_table == g.map[j].page_table || g.map[i].ctl == g.map[j].ctl) {
                std::fprintf(stderr, "kv_stream_resolve_groups: duplicate KvStreamMap between groups %d and %d\n", j, i);
                std::exit(1);
            }
        }
        mg.map[i] = g.map[i];
        if (g.fmt[i] != kKvInt8) mg.map[i].hot = {};
        hot = hot || mg.map[i].hot.enabled();
        mg.first[i] = g.first[i];
        mg.ntok[i] = g.ntok[i];
        cg.ctl[i] = g.map[i].ctl;
        cg.miss_block[i] = g.map[i].miss_block;
        cg.miss_slot[i] = g.map[i].miss_slot;
        cg.runs[i] = runs_of(g.slots[i], g.host[i], g.fmt[i], s);
        any_cold = any_cold || cg.runs[i].cold.active();
        total_stream_bytes = saturating_add_u64(
            total_stream_bytes, (uint64_t) g.map[i].n_blocks * kv_block_bytes(s, g.fmt[i]));
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    if (hot)
        resolve_groups_kernel<true><<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    else
        resolve_groups_kernel<false><<<(unsigned) g.ng, RT, 0, cs>>>(mg, ids, steps, (int) cap, (int) s.page_size);
    check("resolve groups");
    const bool cold_nt = (total_stream_bytes > kUniversalKvMallSafeCapBytes) || any_cold;
    const bool use_nt = kvs_gfx11_bandwidth_opt_enabled() ? cold_nt : true;
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned copy_x = kvs_gfx11_bandwidth_opt_enabled()
                                ? (g.ng <= 1 ? kRx7800XtCopyBlocks : (g.ng == 2 ? 60u : 30u))
                                : (g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u));
#else
    const unsigned copy_x = g.ng <= 1 ? 96u : (g.ng == 2 ? 48u : 32u);
#endif
    (use_nt ? copy_groups_kernel<true> : copy_groups_kernel<false>)<<<dim3(copy_x, (unsigned) g.ng), 128, 0, cs>>>(cg);
    check("copy groups");
}

void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream) {
    if (n_blocks <= 0) return;
    if (page_table == nullptr || n_slots <= 0) {
        std::fprintf(stderr, "kv_stream: kv_ring_table invalid args (n_blocks=%lld, n_slots=%lld)\n",
                     (long long) n_blocks, (long long) n_slots);
        std::exit(1);
    }
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned ring_blocks = kvs_gfx11_bandwidth_opt_enabled() ? kRx7800XtCopyBlocks : 64u;
    ring_kernel<<<ring_blocks, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
#else
    ring_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(page_table, n_blocks, n_slots);
#endif
    check("ring table");
}

void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    if (b0 < 0 || n_slots <= 0) {
        std::fprintf(stderr, "kv_stream: kv_ring_restore invalid range [%lld, %lld) / n_slots=%lld\n",
                     (long long) b0, (long long) b1, (long long) n_slots);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    guard_not_capturing(cs, "kv_ring_restore");
    // Ring invariant: only the newest `n_slots` blocks can be resident simultaneously; avoid redundant H2D overwrites.
    const int64_t start_b = (b1 - b0 > n_slots) ? (b1 - n_slots) : b0;
    const Runs r = runs_of(slots, host, fmt, s);
    for (int64_t b = start_b; b < b1;) {
        const int64_t sl = b % n_slots;
        const int64_t run = std::min<int64_t>(b1 - b, n_slots - sl);   // up to the ring's end
        for (int a = 0; a < r.n; ++a) {
            if (r.src[a] == nullptr || r.dst[a] == nullptr || r.len[a] <= 0) continue;
            const size_t len64 = (size_t) r.len[a];
            if (cudaMemcpyAsync(r.dst[a] + (size_t) sl * len64, r.src[a] + (size_t) b * len64,
                                (size_t) run * len64, cudaMemcpyDefault, cs) != cudaSuccess)
                check("ring restore");
        }
        b += run;
    }
}

void kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream) {
    if (n_blocks <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    guard_not_capturing(cs, "kv_stage_from_host");
    const Runs r = runs_of(stage, host, fmt, s);
    if (r.cold.active()) {
        stage_cold_kernel<<<(unsigned) std::min<int64_t>(n_blocks, 1024), 128, 0, cs>>>(r, n_blocks);
        check("stage cold");
        return;
    }
    for (int a = 0; a < r.n; ++a) {
        if (r.src[a] == nullptr || r.dst[a] == nullptr || r.len[a] <= 0) continue;
        const size_t bytes = (size_t) n_blocks * (size_t) r.len[a];
        if (cudaMemcpyAsync(r.dst[a], r.src[a], bytes, cudaMemcpyDefault, cs) != cudaSuccess)
            check("stage");
    }
}

void kv_unstage_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                        const QsaShapes& s, void* stream) {
    if (b1 <= b0) return;
    if (b0 < 0) {
        std::fprintf(stderr, "kv_stream: kv_unstage_to_host invalid range [%lld, %lld)\n",
                     (long long) b0, (long long) b1);
        std::exit(1);
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    guard_not_capturing(cs, "kv_unstage_to_host");
    if (host.cold.active()) {
        std::fprintf(stderr, "kv_stream: packed host pools must be written by append, not a dense DMA\n");
        std::exit(1);
    }
    const Runs r = runs_of(stage, host, fmt, s);   // src: the host copy, dst: the staging pool (identity layout both)
    for (int a = 0; a < r.n; ++a) {
        if (r.src[a] == nullptr || r.dst[a] == nullptr || r.len[a] <= 0) continue;
        const size_t len64 = (size_t) r.len[a];
        const size_t off = (size_t) b0 * len64;
        const size_t bytes = (size_t) (b1 - b0) * len64;
        if (cudaMemcpyAsync((void*) (r.src[a] + off), r.dst[a] + off, bytes, cudaMemcpyDefault, cs) != cudaSuccess)
            check("unstage");
    }
}

KvStreamCounters kv_stream_counters(const KvStreamMap& m) {
    int32_t c[kKvCtlInts] = {};
    KvStreamCounters r;
    if (m.ctl == nullptr || cudaMemcpy(c, m.ctl, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) return r;
    const unsigned long long* u = reinterpret_cast<const unsigned long long*>(c + 4);
    r.misses = u[0];
    r.lookups = u[1];
    r.calls = u[2];
    r.overflow = c[3] != 0;
    r.overflow_count = (uint32_t) c[3];
    return r;
}

}  // namespace strata::kernels
