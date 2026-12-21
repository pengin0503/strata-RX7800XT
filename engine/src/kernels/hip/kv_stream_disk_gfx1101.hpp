#pragma once
// engine/src/kernels/hip/kv_stream_disk_gfx1101.hpp
// ROCm 10.2 / RDNA3 gfx1101 (RX 7800 XT) port of basalt PR #2705 disk-backed KV
// stream resolve and pack/unpack kernels.
//
// Strict RX 7800 XT (gfx1101) invariants:
//   - ZERO edits to engine/include/strata/.
//   - Wave32 64-bit lane masks (0xffffffffull).
//   - MALL-preserving cached loads (__ldg), NEVER nontemporal bypass.
//   - NEVER emit v_dot4_i32_i8, NEVER add s_sign_mask[16], SCR = 0 B (no large
//     per-thread local arrays), NEVER use static float* s_scratch or hipMalloc
//     during stream capture.
//   - RDNA3 wait timing uses __builtin_amdgcn_s_memrealtime() (100 MHz fixed
//     wall clock, 10 ns/tick on gfx1101) with clock64() fallback, and
//     __builtin_amdgcn_s_sleep(2) under __HIP_DEVICE_COMPILE__; CUDA fallback
//     uses %globaltimer + __nanosleep(1000) under __CUDA_ARCH__.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(STRATA_USE_HIP)
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_KVD_HD __host__ __device__ __forceinline__
#define STRATA_KVD_DEV __device__ __forceinline__
#else
#define STRATA_KVD_HD inline
#define STRATA_KVD_DEV inline
#endif

namespace strata::kernels {

// Wave32 64-bit warp mask required on ROCm 6.3+ / 10.2 HIP (gfx1101).
inline constexpr unsigned long long kKvDiskWarpFullMask = 0xffffffffull;

// Committed INT8 KV block size: K + V codes for 4 cells x 2 kv_heads x 256 dims = 4096 B.
inline constexpr int64_t kKvDiskPageBytes = 4096;
// Default per-layer circular host ring capacity in blocks (512 blocks = 2048 tokens).
inline constexpr int64_t kKvDiskDefaultRingBlocks = 512;
// Maximum distinct blocks a single verify window can select.
inline constexpr int64_t kKvDiskMaxWindowBlocks = 4112;
// Bounded wait timeout (30 s) before latching doorbell->failed = 1 (fail closed).
inline constexpr uint64_t kKvDiskWaitTimeoutNs = 30000000000ull;
// Minimum elapsed time before polling wait_abort (1 ms).
inline constexpr uint64_t kKvDiskWaitPollNs = 1000000ull;
// gfx1101 s_memrealtime nominal tick period (100 MHz -> 10 ns/tick).
inline constexpr uint64_t kKvDiskHipRealtimeTickNs = 10ull;
// Default copy launch grid size: 2 workgroups/CU across 60 CUs on RX 7800 XT.
inline constexpr unsigned kKvDiskGfx1101CopyBlocks = 120u;
inline constexpr unsigned kKvDiskCudaCopyBlocks = 96u;
inline constexpr int kKvDiskPrepareThreads = 256;
inline constexpr int kKvDiskCopyThreads = 128;

// Pinned mapped host doorbell shared between GPU disk-resolve kernels and CPU I/O worker.
// Padded so req_seq and done_seq sit on separate 64-byte cache lines.
struct alignas(64) KvDiskDoorbell {
    uint64_t gpu_seq = 0;
    uint64_t active_seq = 0;
    volatile uint32_t layer = 0;
    volatile uint32_t miss_count = 0;
    volatile uint32_t ring_count = 0;
    volatile uint32_t failed = 0;
    volatile uint32_t wait_abort = 0;
    uint32_t reserved0_ = 0;
    uint64_t pad0_[3] = {};
    alignas(64) volatile uint64_t req_seq = 0;
    uint64_t pad1_[7] = {};
    alignas(64) volatile uint64_t done_seq = 0;
    uint64_t pad2_[7] = {};
};
static_assert(sizeof(KvDiskDoorbell) == 192, "KvDiskDoorbell must preserve 64B cache-line isolation");

// Plain device-side descriptor passed by value to disk-resolve and pack/unpack kernels.
// Carries ring_capacity explicitly so engine/include/strata/kernels/kv_stream.hpp needs zero edits.
struct KvDiskDev {
    KvDiskDoorbell* doorbell = nullptr;
    int32_t* miss_blocks = nullptr;             // mapped host [staging_blocks]
    int32_t* miss_slots = nullptr;              // mapped host [staging_blocks]
    int32_t* ring_blocks = nullptr;             // device [staging_blocks]
    int32_t* ring_slots = nullptr;              // device [staging_blocks]
    uint8_t* stage_codes = nullptr;             // mapped host [staging_blocks * kKvDiskPageBytes]
    uint16_t* stage_scales = nullptr;           // mapped host [staging_blocks * 2 * half_scale_elems]
    int8_t* staging_k = nullptr;                // mapped host [staging_blocks * 2048]
    int8_t* staging_v = nullptr;                // mapped host [staging_blocks * 2048]
    int64_t max_blocks = 0;
    int64_t staging_blocks = 0;
    int64_t ring_capacity = 0;                  // > 0 when host K/V arrays wrap as circular ring
    const volatile int64_t* flushed_blocks = nullptr;  // mapped [1] device ptr for this layer
    int half_code_bytes = 2048;
    int half_scale_bytes = 64;
    int n_layers = 0;
    int layer_id = 0;
};

// Optional wait_abort helper matching PR #2705 fail-closed contract.
inline constexpr uint64_t kKvDiskWaitHostRelease = 1ull;

STRATA_KVD_HD uint64_t kv_disk_wait_abort_code(uint64_t kind, uint32_t reason, uint32_t line, uint32_t aux) noexcept {
    return ((kind & 0xffull) << 56) | ((uint64_t(reason) & 0xffull) << 48) |
           ((uint64_t(line) & 0xffffull) << 32) | uint64_t(aux);
}

// Circular block wrap helper usable on both host and device.
// Returns the physical host ring block index for logical token position `pos`.
// When `ring_blocks <= 0`, returns the un-wrapped logical block index `pos / page_size`.
// Returns -1 for invalid `pos < 0` or `page_size <= 0`.
STRATA_KVD_HD int64_t kv_disk_ring_block(int64_t pos, int64_t page_size, int64_t ring_blocks) noexcept {
    if (pos < 0 || page_size <= 0) return -1;
    const int64_t blk = (page_size == 4) ? (pos >> 2) : (pos / page_size);
    return (ring_blocks > 0) ? (blk % ring_blocks) : blk;
}

// Circular wrap helper for an already-computed logical block index `blk`.
STRATA_KVD_HD int64_t kv_disk_wrap_block(int64_t blk, int64_t ring_blocks) noexcept {
    if (blk < 0) return -1;
    return (ring_blocks > 0) ? (blk % ring_blocks) : blk;
}

// Pure host simulation result matching kv_disk_prepare_kernel behavior exactly.
struct KvDiskPartitionResult {
    int disk_count = 0;
    int ring_count = 0;
    bool skip_doorbell = false;
    bool already_failed = false;
    bool failed_latched = false;
    bool invalid_entry = false;
    bool overflow = false;
    bool ring_doorbell = false;
    uint64_t req_seq = 0;
};

// Pure host-callable miss partitioning & doorbell decision helper for CPU unit testing.
inline KvDiskPartitionResult kv_disk_partition_misses_host(
    int32_t placed,
    int32_t overflow,
    int64_t flushed_blocks,
    int64_t max_blocks,
    int64_t staging_blocks,
    const int32_t* miss_block_in,
    const int32_t* miss_slot_in,
    int32_t* disk_blocks_out,
    int32_t* disk_slots_out,
    int32_t* ring_blocks_out,
    int32_t* ring_slots_out,
    KvDiskDoorbell* doorbell,
    uint32_t layer) noexcept {
    KvDiskPartitionResult r{};
    // Zero-miss fast path: skip host doorbell and system fence entirely.
    if (placed == 0 && overflow == 0) {
        r.skip_doorbell = true;
        return r;
    }
    if (!doorbell) {
        r.failed_latched = true;
        r.invalid_entry = true;
        return r;
    }
    if (doorbell->failed != 0) {
        doorbell->active_seq = 0;
        doorbell->miss_count = 0;
        doorbell->ring_count = 0;
        r.already_failed = true;
        return r;
    }
    if (overflow != 0 || placed < 0 || placed > staging_blocks) {
        doorbell->active_seq = 0;
        doorbell->miss_count = 0;
        doorbell->ring_count = 0;
        doorbell->failed = 1;
        r.overflow = (overflow != 0);
        r.failed_latched = true;
        return r;
    }
    for (int32_t i = 0; i < placed; ++i) {
        const int32_t blk = miss_block_in ? miss_block_in[i] : -1;
        const int32_t slot = miss_slot_in ? miss_slot_in[i] : -1;
        if (blk < 0 || blk >= max_blocks || slot < 0) {
            r.invalid_entry = true;
            continue;
        }
        if (static_cast<int64_t>(blk) < flushed_blocks) {
            if (disk_blocks_out) disk_blocks_out[r.disk_count] = blk;
            if (disk_slots_out) disk_slots_out[r.disk_count] = slot;
            ++r.disk_count;
        } else {
            if (ring_blocks_out) ring_blocks_out[r.ring_count] = blk;
            if (ring_slots_out) ring_slots_out[r.ring_count] = slot;
            ++r.ring_count;
        }
    }
    if (r.invalid_entry) {
        doorbell->active_seq = 0;
        doorbell->miss_count = 0;
        doorbell->ring_count = 0;
        doorbell->failed = 1;
        r.failed_latched = true;
        return r;
    }
    doorbell->ring_count = static_cast<uint32_t>(r.ring_count);
    if (r.disk_count > 0) {
        const uint64_t seq = doorbell->gpu_seq + 1;
        doorbell->gpu_seq = seq;
        doorbell->active_seq = seq;
        doorbell->layer = layer;
        doorbell->miss_count = static_cast<uint32_t>(r.disk_count);
        doorbell->req_seq = seq;
        r.ring_doorbell = true;
        r.req_seq = seq;
    } else {
        doorbell->active_seq = 0;
        doorbell->miss_count = 0;
    }
    return r;
}

#if defined(__HIPCC__) || defined(__CUDACC__)

// ---- RDNA3 gfx1101 / CUDA device primitives ----

STRATA_KVD_DEV void kv_disk_fence_system() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    __threadfence_system();
#endif
}

// Monotonic hardware clock ticks:
//   - RDNA3 gfx1101 HIP: s_memrealtime (100 MHz fixed wall clock, 10 ns/tick)
//     or wall_clock64()/clock64() fallback.
//   - CUDA: %globaltimer (1 ns/tick).
STRATA_KVD_DEV unsigned long long kv_disk_clock_ticks() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_s_memrealtime)
    return static_cast<unsigned long long>(__builtin_amdgcn_s_memrealtime());
#elif defined(__gfx1101__)
    unsigned long long t = 0;
    asm volatile("s_memrealtime %0" : "=s"(t) : : "memory");
    return t;
#else
    return static_cast<unsigned long long>(clock64());
#endif
#elif defined(__CUDA_ARCH__)
    return static_cast<unsigned long long>(clock64());
#else
    return 0ull;
#endif
}

// Convert hardware clock tick delta to nanoseconds.
STRATA_KVD_DEV unsigned long long kv_disk_ticks_to_ns(unsigned long long dt) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return dt * kKvDiskHipRealtimeTickNs;
#else
    return dt;
#endif
}

// Low-power wait backoff (replaces CUDA __nanosleep(1000) on RDNA3 gfx1101).
STRATA_KVD_DEV void kv_disk_wait_sleep() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_s_sleep)
    __builtin_amdgcn_s_sleep(2);
#elif defined(__gfx1101__)
    asm volatile("s_sleep 2" ::: "memory");
#endif
#elif defined(__CUDA_ARCH__)
    __nanosleep(1000);
#endif
}

// MALL-preserving cached 128-bit load (NEVER nontemporal bypass on gfx1101).
STRATA_KVD_DEV uint4 kv_disk_load_u4(const uint4* ptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// MALL-preserving cached 8-bit load for unaligned tails.
STRATA_KVD_DEV uint8_t kv_disk_load_u8(const uint8_t* ptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

// 16-byte uint4 vectorized copy with MALL-preserving cached loads and SCR = 0 B.
STRATA_KVD_DEV void kv_disk_copy_vec16(void* dst, const void* src, int bytes, int lane, int stride) noexcept {
    if (!dst || !src || bytes <= 0 || dst == src) return;
    const uintptr_t align_bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((align_bits & 15u) == 0u) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        const int n16 = bytes >> 4;
#pragma unroll 4
        for (int i = lane; i < n16; i += stride) {
            d4[i] = kv_disk_load_u4(s4 + i);
        }
        const int tail = n16 << 4;
        if (tail < bytes) {
            uint8_t* db = reinterpret_cast<uint8_t*>(dst);
            const uint8_t* sb = reinterpret_cast<const uint8_t*>(src);
            for (int i = tail + lane; i < bytes; i += stride) {
                db[i] = kv_disk_load_u8(sb + i);
            }
        }
    } else {
        uint8_t* db = reinterpret_cast<uint8_t*>(dst);
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(src);
        for (int i = lane; i < bytes; i += stride) {
            db[i] = kv_disk_load_u8(sb + i);
        }
    }
}

// ---- Kernels ----

// 1) Partition CLOCK misses into disk-backed (blk < flushed) vs circular ring (blk >= flushed).
//    Zero-miss fast path skips host doorbell writes and __threadfence_system().
//    Rings doorbell->req_seq ONLY when disk_count > 0.
__global__ void kv_disk_prepare_kernel(KvStreamMap m, KvDiskDev d, int layer) {
    __shared__ int s_placed, s_overflow, s_disk_n, s_ring_n, s_invalid, s_already_failed;
    __shared__ int64_t s_flushed;
    if (threadIdx.x == 0) {
        s_placed = m.ctl[2];
        s_overflow = m.ctl[3];
    }
    __syncthreads();

    // Zero-miss fast path: skip host doorbell & system fence completely.
    if (s_placed == 0 && s_overflow == 0) return;

    if (threadIdx.x == 0) {
        s_already_failed = (d.doorbell->failed != 0) ? 1 : 0;
        s_flushed = (d.flushed_blocks != nullptr) ? *d.flushed_blocks : 0;
        s_disk_n = 0;
        s_ring_n = 0;
        s_invalid = 0;
    }
    __syncthreads();

    if (s_already_failed != 0) {
        if (threadIdx.x == 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->ring_count = 0;
            kv_disk_fence_system();
        }
        return;
    }

    if (s_overflow != 0 || s_placed < 0 || s_placed > d.staging_blocks) {
        if (threadIdx.x == 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->ring_count = 0;
            d.doorbell->failed = 1;
            kv_disk_fence_system();
        }
        return;
    }

    for (int i = static_cast<int>(threadIdx.x); i < s_placed; i += static_cast<int>(blockDim.x)) {
        const int32_t blk = m.miss_block[i];
        const int32_t slot = m.miss_slot[i];
        if (blk < 0 || blk >= d.max_blocks || slot < 0) {
            atomicExch(&s_invalid, 1);
            continue;
        }
        if (static_cast<int64_t>(blk) < s_flushed) {
            const int idx = atomicAdd(&s_disk_n, 1);
            d.miss_blocks[idx] = blk;
            d.miss_slots[idx] = slot;
        } else {
            const int idx = atomicAdd(&s_ring_n, 1);
            d.ring_blocks[idx] = blk;
            d.ring_slots[idx] = slot;
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (s_invalid != 0) {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            d.doorbell->ring_count = 0;
            d.doorbell->failed = 1;
            kv_disk_fence_system();
            return;
        }
        d.doorbell->ring_count = static_cast<uint32_t>(s_ring_n);
        if (s_disk_n > 0) {
            const uint64_t seq = d.doorbell->gpu_seq + 1;
            d.doorbell->gpu_seq = seq;
            d.doorbell->active_seq = seq;
            d.doorbell->layer = static_cast<uint32_t>(layer);
            d.doorbell->miss_count = static_cast<uint32_t>(s_disk_n);
            kv_disk_fence_system();
            d.doorbell->req_seq = seq;
            kv_disk_fence_system();
        } else {
            d.doorbell->active_seq = 0;
            d.doorbell->miss_count = 0;
            kv_disk_fence_system();
        }
    }
}

// 2) Copy un-flushed recent blocks from circular pinned host ring (blk % ring_capacity) into VRAM slots.
__global__ void kv_disk_copy_ring_kernel(KvStreamMap m, QsaAttnPools slots, KvHostPools host, KvDiskDev d) {
    if (m.ctl[2] <= 0 || m.ctl[3] != 0) return;
    __shared__ int s_n_ring;
    if (threadIdx.x == 0) {
        s_n_ring = (d.doorbell->failed == 0) ? static_cast<int>(d.doorbell->ring_count) : 0;
    }
    __syncthreads();
    const int n_ring = s_n_ring;
    if (n_ring <= 0) return;
    const int half_scale_elems = d.half_scale_bytes / static_cast<int>(sizeof(uint16_t));
    for (int idx = static_cast<int>(blockIdx.x); idx < n_ring; idx += static_cast<int>(gridDim.x)) {
        const int64_t blk = static_cast<int64_t>(d.ring_blocks[idx]);
        const int64_t rblk = kv_disk_wrap_block(blk, d.ring_capacity);
        const int64_t dslot = static_cast<int64_t>(d.ring_slots[idx]);
        if (rblk < 0 || dslot < 0) continue;
        kv_disk_copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes,
                           host.k_q + rblk * d.half_code_bytes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes,
                           host.v_q + rblk * d.half_code_bytes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems,
                           host.k_scale + rblk * half_scale_elems,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems,
                           host.v_scale + rblk * half_scale_elems,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
    }
}

// 3) Bounded wait on host DirectFile read completion with fail-closed timeout latching.
__global__ void kv_disk_wait_kernel(KvStreamMap m, KvDiskDoorbell* doorbell,
                                    unsigned long long* abort_word,
                                    unsigned long long timeout_ns) {
    if (m.ctl[2] <= 0 && m.ctl[3] == 0) return;
    if (doorbell->failed != 0) {
        if (abort_word != nullptr) {
            *abort_word = kv_disk_wait_abort_code(kKvDiskWaitHostRelease, 1u, __LINE__, 0u);
            kv_disk_fence_system();
        }
        return;
    }
    const uint64_t target = doorbell->active_seq;
    if (target == 0) return;

    const unsigned long long t0 = kv_disk_clock_ticks();
    while (doorbell->done_seq < target) {
        if (doorbell->failed != 0) {
            if (abort_word != nullptr) {
                *abort_word = kv_disk_wait_abort_code(kKvDiskWaitHostRelease, 1u, __LINE__, 0u);
                kv_disk_fence_system();
            }
            return;
        }
        const unsigned long long elapsed_ns = kv_disk_ticks_to_ns(kv_disk_clock_ticks() - t0);
        if (elapsed_ns >= kKvDiskWaitPollNs && elapsed_ns >= timeout_ns) {
            if (abort_word != nullptr) {
                *abort_word = kv_disk_wait_abort_code(kKvDiskWaitHostRelease, 0u, __LINE__, 0u);
            }
            doorbell->failed = 1;
            kv_disk_fence_system();
            return;
        }
        kv_disk_wait_sleep();
    }
    kv_disk_fence_system();
    if (doorbell->failed != 0 && abort_word != nullptr) {
        *abort_word = kv_disk_wait_abort_code(kKvDiskWaitHostRelease, 2u, __LINE__, 0u);
        kv_disk_fence_system();
    }
}

// 4) Copy completed disk-read blocks from mapped staging buffers into VRAM slots.
__global__ void kv_disk_copy_staging_kernel(KvStreamMap m, QsaAttnPools slots, KvDiskDev d) {
    if (m.ctl[2] <= 0 || m.ctl[3] != 0) return;
    __shared__ int s_n_disk;
    if (threadIdx.x == 0) {
        s_n_disk = (d.doorbell->failed == 0) ? static_cast<int>(d.doorbell->miss_count) : 0;
    }
    __syncthreads();
    const int n_disk = s_n_disk;
    if (n_disk <= 0) return;
    const int half_scale_elems = d.half_scale_bytes / static_cast<int>(sizeof(uint16_t));
    for (int idx = static_cast<int>(blockIdx.x); idx < n_disk; idx += static_cast<int>(gridDim.x)) {
        const int64_t dslot = static_cast<int64_t>(d.miss_slots[idx]);
        if (dslot < 0) continue;
        const uint8_t* src_codes = d.stage_codes + static_cast<int64_t>(idx) * kKvDiskPageBytes;
        const uint16_t* src_scales = d.stage_scales + static_cast<int64_t>(idx) * 2 * half_scale_elems;
        kv_disk_copy_vec16(const_cast<int8_t*>(slots.k_q) + dslot * d.half_code_bytes,
                           src_codes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<int8_t*>(slots.v_q) + dslot * d.half_code_bytes,
                           src_codes + d.half_code_bytes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<uint16_t*>(slots.k_scale) + dslot * half_scale_elems,
                           src_scales,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<uint16_t*>(slots.v_scale) + dslot * half_scale_elems,
                           src_scales + half_scale_elems,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
    }
}

// Pack K+V INT8 codes and scales from VRAM staging pool into 4096-byte page staging buffer.
__global__ void kv_disk_pack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / static_cast<int>(sizeof(uint16_t));
    for (int64_t idx = static_cast<int64_t>(blockIdx.x); idx < count; idx += static_cast<int64_t>(gridDim.x)) {
        const int64_t sslot = stage_off + idx;
        uint8_t* dst_codes = d.stage_codes + idx * kKvDiskPageBytes;
        uint16_t* dst_scales = d.stage_scales + idx * 2 * half_scale_elems;
        kv_disk_copy_vec16(dst_codes,
                           stage.k_q + sslot * d.half_code_bytes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(dst_codes + d.half_code_bytes,
                           stage.v_q + sslot * d.half_code_bytes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(dst_scales,
                           stage.k_scale + sslot * half_scale_elems,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(dst_scales + half_scale_elems,
                           stage.v_scale + sslot * half_scale_elems,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
    }
}

// Unpack K+V INT8 codes and scales from 4096-byte page staging buffer into VRAM staging pool.
__global__ void kv_disk_unpack_stage_kernel(QsaAttnPools stage, int64_t stage_off, int64_t count, KvDiskDev d) {
    const int half_scale_elems = d.half_scale_bytes / static_cast<int>(sizeof(uint16_t));
    for (int64_t idx = static_cast<int64_t>(blockIdx.x); idx < count; idx += static_cast<int64_t>(gridDim.x)) {
        const int64_t sslot = stage_off + idx;
        const uint8_t* src_codes = d.stage_codes + idx * kKvDiskPageBytes;
        const uint16_t* src_scales = d.stage_scales + idx * 2 * half_scale_elems;
        kv_disk_copy_vec16(const_cast<int8_t*>(stage.k_q) + sslot * d.half_code_bytes,
                           src_codes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<int8_t*>(stage.v_q) + sslot * d.half_code_bytes,
                           src_codes + d.half_code_bytes,
                           d.half_code_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<uint16_t*>(stage.k_scale) + sslot * half_scale_elems,
                           src_scales,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
        kv_disk_copy_vec16(const_cast<uint16_t*>(stage.v_scale) + sslot * half_scale_elems,
                           src_scales + half_scale_elems,
                           d.half_scale_bytes, static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
    }
}

// ---- Host launch wrappers ----

inline unsigned kv_disk_copy_grid(int64_t count) noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    const unsigned cap = kKvDiskGfx1101CopyBlocks;
#else
    const unsigned cap = kKvDiskCudaCopyBlocks;
#endif
    return (count <= 0) ? 0u : static_cast<unsigned>(std::min<int64_t>(count, static_cast<int64_t>(cap)));
}

inline void kv_disk_check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream_disk: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Launches the 4-stage disk-backed resolve pipeline after the caller's resolve_kernel:
//   1) kv_disk_prepare_kernel
//   2) kv_disk_copy_ring_kernel
//   3) kv_disk_wait_kernel
//   4) kv_disk_copy_staging_kernel
inline void kv_disk_launch_resolve_stages(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host,
                                          const KvDiskDev& disk, int layer, unsigned long long* abort_word,
                                          void* stream, unsigned long long timeout_ns = kKvDiskWaitTimeoutNs) {
    if (disk.doorbell == nullptr || m.ctl == nullptr) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const unsigned copy_blocks = kv_disk_copy_grid(disk.staging_blocks > 0 ? disk.staging_blocks : kKvDiskMaxWindowBlocks);
    kv_disk_prepare_kernel<<<1, kKvDiskPrepareThreads, 0, cs>>>(m, disk, layer);
    kv_disk_check_launch("disk prepare");
    kv_disk_copy_ring_kernel<<<copy_blocks, kKvDiskCopyThreads, 0, cs>>>(m, slots, host, disk);
    kv_disk_check_launch("disk copy ring");
    kv_disk_wait_kernel<<<1, 1, 0, cs>>>(m, disk.doorbell, abort_word, timeout_ns);
    kv_disk_check_launch("disk wait");
    kv_disk_copy_staging_kernel<<<copy_blocks, kKvDiskCopyThreads, 0, cs>>>(m, slots, disk);
    kv_disk_check_launch("disk copy staging");
}

// Convenience wrapper matching basalt PR #2705's kv_stream_resolve_disk signature,
// parameterized on the caller's resolve launcher so resolve_body is not duplicated.
template <typename ResolveLauncherFn>
inline void kv_stream_resolve_disk(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host,
                                   const KvDiskDev& disk, int layer, const int32_t* ids, const int32_t* steps,
                                   int64_t n_q, int64_t cap, const QsaShapes& s, void* stream,
                                   unsigned long long* abort_word, ResolveLauncherFn&& launch_resolve) {
    if (disk.doorbell == nullptr || m.ctl == nullptr || n_q <= 0 || cap <= 0) return;
    if (s.n_head_kv * s.page_size * (s.head_dim / KV_Q8_GROUP) * 2 % 16 != 0) {
        std::fprintf(stderr, "kv_stream_resolve_disk: a block's scale run must be a multiple of 16 bytes\n");
        std::exit(1);
    }
    launch_resolve(m, ids, steps, n_q, cap, s, stream);
    kv_disk_check_launch("resolve disk");
    kv_disk_launch_resolve_stages(m, slots, host, disk, layer, abort_word, stream);
}

inline void kv_disk_pack_from_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count,
                                    const KvDiskDev& disk, void* stream) {
    if (count <= 0 || disk.stage_codes == nullptr || disk.stage_scales == nullptr) return;
    const unsigned blocks = kv_disk_copy_grid(count);
    kv_disk_pack_stage_kernel<<<blocks, kKvDiskCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        stage, stage_off, count, disk);
    kv_disk_check_launch("disk pack stage");
}

inline void kv_disk_unpack_to_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count,
                                    const KvDiskDev& disk, void* stream) {
    if (count <= 0 || disk.stage_codes == nullptr || disk.stage_scales == nullptr) return;
    const unsigned blocks = kv_disk_copy_grid(count);
    kv_disk_unpack_stage_kernel<<<blocks, kKvDiskCopyThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        stage, stage_off, count, disk);
    kv_disk_check_launch("disk unpack stage");
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

#if defined(__HIPCC__) || defined(__CUDACC__) || defined(STRATA_USE_HIP)
/// Host-callable entry points implemented in engine/src/kernels/cuda/kv_stream.cu.
void kv_stream_resolve_disk_dispatch(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host,
                                     const KvDiskDev& disk, int layer, const int32_t* ids, const int32_t* steps,
                                     int64_t n_q, int64_t cap, const QsaShapes& s, void* stream);
void kv_disk_pack_from_stage_dispatch(const QsaAttnPools& stage, int64_t stage_off, int64_t count,
                                      const KvDiskDev& disk, void* stream);
void kv_disk_unpack_to_stage_dispatch(const QsaAttnPools& stage, int64_t stage_off, int64_t count,
                                      const KvDiskDev& disk, void* stream);
#endif

}  // namespace strata::kernels

#undef STRATA_KVD_HD
#undef STRATA_KVD_DEV
