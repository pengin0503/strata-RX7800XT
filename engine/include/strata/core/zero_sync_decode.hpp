// engine/include/strata/core/zero_sync_decode.hpp
// Opt-in zero-sync device-side argmax, HIP Graph-chained multi-step decode ring buffer,
// and RX 7800 XT 330 tok/s roofline estimator.
// Strictly opt-in via STRATA_ZERO_SYNC_DECODE=1 (default OFF -> Delta-KLD = 0).
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <limits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_ZERO_SYNC_HD __host__ __device__
#else
#define STRATA_ZERO_SYNC_HD
#endif

#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr std::size_t kZeroSyncCacheLineBytes = 64u;
inline constexpr std::size_t kZeroSyncMaxLdsBytes = 65536u;
inline constexpr std::uint64_t kZeroSyncSafeHipCapMiB = 14848ull;

inline bool zero_sync_env_truthy(const char* v) noexcept {
    if (!v || v[0] == '\0') return false;
    auto is_ws = [](unsigned char c) noexcept { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    const char* start = v;
    while (*start != '\0' && is_ws(static_cast<unsigned char>(*start))) ++start;
    const char* end = start;
    while (*end != '\0') ++end;
    while (end > start && is_ws(static_cast<unsigned char>(end[-1]))) --end;
    char buf[8]{};
    std::size_t n = 0;
    for (const char* p = start; p < end; ++p) {
        const auto c = static_cast<unsigned char>(*p);
        if (n >= 7u) return false;
        buf[n++] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    }
    buf[n] = '\0';
    return (n == 1 && buf[0] == '1') ||
           (n == 2 && buf[0] == 'o' && buf[1] == 'n') ||
           (n == 3 && buf[0] == 'y' && buf[1] == 'e' && buf[2] == 's') ||
           (n == 4 && buf[0] == 't' && buf[1] == 'r' && buf[2] == 'u' && buf[3] == 'e');
}

inline bool zero_sync_decode_enabled() noexcept {
    return zero_sync_env_truthy(std::getenv("STRATA_ZERO_SYNC_DECODE"));
}

inline uint32_t zero_sync_ring_size_from_env(uint32_t default_size = 16u) noexcept {
    const char* v = std::getenv("STRATA_ZERO_SYNC_RING_SIZE");
    if (!v || v[0] == '\0') return default_size;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || parsed <= 0) return default_size;
    return (parsed > 64) ? 64u : static_cast<uint32_t>(parsed);
}

struct ZeroSyncDecodeConfig {
    bool enabled = false;
    uint32_t ring_size = 16u;
    uint32_t vocab_size = 248320u;
    uint32_t max_stop_tokens = 16u;

    static ZeroSyncDecodeConfig from_env() noexcept {
        ZeroSyncDecodeConfig cfg;
        cfg.enabled = zero_sync_decode_enabled();
        cfg.ring_size = zero_sync_ring_size_from_env(16u);
        return cfg;
    }
};

/// Cache-line-aligned GPU-resident ring buffer descriptor for graph-chained decode.
struct alignas(64) DeviceDecodeRing {
    static constexpr uint32_t kDefaultRingSize = 16u;
    static constexpr uint32_t kMaxRingSize = 64u;
    static constexpr uint32_t kMaxStopTokens = 16u;

    int32_t* d_token_ring = nullptr;
    uint32_t* d_step_cursor = nullptr;
    uint32_t* d_halted_flag = nullptr;
    uint32_t* d_halt_step = nullptr;

    uint32_t ring_size = kDefaultRingSize;
    int32_t seed_token_id = -1;

    uint64_t stop_token_bloom_mask = 0ULL;
    uint32_t num_stop_tokens = 0u;
    int32_t stop_tokens[kMaxStopTokens] = {};

    bool add_stop_token(int32_t token_id) noexcept {
        if (token_id < 0 || num_stop_tokens >= kMaxStopTokens) return false;
        for (uint32_t i = 0; i < num_stop_tokens; ++i) {
            if (stop_tokens[i] == token_id) return true;
        }
        stop_tokens[num_stop_tokens++] = token_id;
        stop_token_bloom_mask |= (1ULL << (static_cast<uint32_t>(token_id) & 63u));
        return true;
    }

    STRATA_ZERO_SYNC_HD inline bool is_stop_token(int32_t token_id) const noexcept {
        if (token_id < 0 || num_stop_tokens == 0u) return false;
        if ((stop_token_bloom_mask & (1ULL << (static_cast<uint32_t>(token_id) & 63u))) == 0ULL) {
            return false;
        }
        for (uint32_t i = 0u; i < num_stop_tokens; ++i) {
            if (stop_tokens[i] == token_id) return true;
        }
        return false;
    }

    STRATA_ZERO_SYNC_HD inline int32_t input_token_for_step(uint32_t step) const noexcept {
        if (step == 0u || d_token_ring == nullptr || ring_size == 0u) return seed_token_id;
        return d_token_ring[(step - 1u) % ring_size];
    }

    STRATA_ZERO_SYNC_HD inline bool commit_step(uint32_t step, int32_t token_id) const noexcept {
        if (!d_token_ring || !d_step_cursor || !d_halted_flag || !d_halt_step || ring_size == 0u) {
            return false;
        }
        if (*d_halted_flag != 0u) return false;
        d_token_ring[step % ring_size] = token_id;
        *d_step_cursor = step + 1u;
        if (is_stop_token(token_id)) {
            *d_halted_flag = 1u;
            *d_halt_step = step;
        }
        return true;
    }
};

static_assert(alignof(DeviceDecodeRing) == kZeroSyncCacheLineBytes,
              "DeviceDecodeRing must be 64-byte cache-line aligned");

/// Cache-line-padded host backing store for simulating a DeviceDecodeRing without false sharing.
struct alignas(64) HostSimulatedDecodeRing {
    alignas(64) uint32_t step_cursor = 0u;
    alignas(64) uint32_t halted_flag = 0u;
    alignas(64) uint32_t halt_step = DeviceDecodeRing::kDefaultRingSize;
    alignas(64) DeviceDecodeRing desc{};
    std::vector<int32_t> token_ring;

    explicit HostSimulatedDecodeRing(uint32_t ring_size = DeviceDecodeRing::kDefaultRingSize,
                                     int32_t seed_token = -1)
        : step_cursor(0u), halted_flag(0u), halt_step(0u) {
        rebind(ring_size, seed_token);
    }

    void rebind(uint32_t ring_size, int32_t seed_token) {
        const uint32_t clamped = (std::min)(ring_size, DeviceDecodeRing::kMaxRingSize);
        token_ring.assign(clamped, -1);
        step_cursor = 0u;
        halted_flag = 0u;
        halt_step = clamped;
        desc.d_token_ring = token_ring.empty() ? nullptr : token_ring.data();
        desc.d_step_cursor = &step_cursor;
        desc.d_halted_flag = &halted_flag;
        desc.d_halt_step = &halt_step;
        desc.ring_size = clamped;
        desc.seed_token_id = seed_token;
    }

    void reset(int32_t new_seed_token) {
        std::fill(token_ring.begin(), token_ring.end(), -1);
        step_cursor = 0u;
        halted_flag = 0u;
        halt_step = desc.ring_size;
        desc.seed_token_id = new_seed_token;
    }
};

static_assert(alignof(HostSimulatedDecodeRing) == kZeroSyncCacheLineBytes,
              "HostSimulatedDecodeRing must be 64-byte cache-line aligned");

struct ArgmaxPair {
    float val;
    int32_t idx;
};

static_assert(sizeof(ArgmaxPair) * 256u <= kZeroSyncMaxLdsBytes,
              "Argmax reduction shared memory must fit within 64 KiB LDS");

STRATA_ZERO_SYNC_HD inline bool argmax_isnan(float x) noexcept {
#if defined(__HIPCC__)
    return ::isnan(x) != 0;
#else
    return std::isnan(x);
#endif
}

/// Strict total order (+inf > finite > -inf > NaN, ties broken by smallest token_id).
STRATA_ZERO_SYNC_HD inline bool argmax_is_better(const ArgmaxPair& cand,
                                                 const ArgmaxPair& best) noexcept {
    if (cand.idx < 0) return false;
    if (best.idx < 0) return true;
    const bool cand_nan = argmax_isnan(cand.val);
    const bool best_nan = argmax_isnan(best.val);
    if (cand_nan != best_nan) return !cand_nan;
    if (!cand_nan && cand.val != best.val) return cand.val > best.val;
    return cand.idx < best.idx;
}

STRATA_ZERO_SYNC_HD inline ArgmaxPair argmax_reduce_op(const ArgmaxPair& a,
                                                       const ArgmaxPair& b) noexcept {
    return argmax_is_better(a, b) ? a : b;
}

STRATA_ZERO_SYNC_HD inline ArgmaxPair argmax_identity() noexcept {
    return ArgmaxPair{-std::numeric_limits<float>::infinity(), -1};
}

inline ArgmaxPair deterministic_argmax_ref(const float* logits, uint32_t vocab_size) noexcept {
    if (!logits || vocab_size == 0u) return argmax_identity();
    ArgmaxPair best{logits[0], 0};
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        best = argmax_reduce_op(ArgmaxPair{logits[i], static_cast<int32_t>(i)}, best);
    }
    return best;
}

inline ArgmaxPair deterministic_argmax_2stage_sim(const float* logits,
                                                  uint32_t vocab_size,
                                                  uint32_t block_size = 256u,
                                                  uint32_t num_blocks = 256u) {
    if (!logits || vocab_size == 0u || block_size == 0u || num_blocks == 0u ||
        vocab_size > static_cast<uint32_t>((std::numeric_limits<int32_t>::max)())) {
        return argmax_identity();
    }
    const uint32_t needed = 1u + (vocab_size - 1u) / block_size;
    const uint32_t active_blocks = (std::min)(num_blocks, needed);
    const uint64_t total_threads = static_cast<uint64_t>(active_blocks) * static_cast<uint64_t>(block_size);

    constexpr uint32_t kStackCap = 1024u;
    std::array<ArgmaxPair, kStackCap> stack_smem{};
    std::array<ArgmaxPair, kStackCap> stack_partials{};
    std::vector<ArgmaxPair> heap_smem;
    std::vector<ArgmaxPair> heap_partials;
    ArgmaxPair* smem = stack_smem.data();
    ArgmaxPair* block_partials = stack_partials.data();
    if (block_size > kStackCap) {
        heap_smem.resize(block_size, argmax_identity());
        smem = heap_smem.data();
    }
    if (active_blocks > kStackCap) {
        heap_partials.resize(active_blocks, argmax_identity());
        block_partials = heap_partials.data();
    }

    for (uint32_t b = 0u; b < active_blocks; ++b) {
        for (uint32_t tid = 0u; tid < block_size; ++tid) {
            ArgmaxPair local = argmax_identity();
            for (uint64_t idx = static_cast<uint64_t>(b) * block_size + tid; idx < vocab_size; idx += total_threads) {
                local = argmax_reduce_op(local, ArgmaxPair{logits[idx], static_cast<int32_t>(idx)});
            }
            smem[tid] = local;
        }
        uint32_t n = block_size;
        while (n > 1u) {
            const uint32_t half = n / 2u;
            for (uint32_t tid = 0u; tid < half; ++tid) {
                smem[tid] = argmax_reduce_op(smem[tid], smem[tid + half]);
            }
            if ((n & 1u) != 0u) smem[half] = smem[n - 1u];
            n = half + (n & 1u);
        }
        block_partials[b] = smem[0];
    }

    uint32_t n = active_blocks;
    while (n > 1u) {
        const uint32_t half = n / 2u;
        for (uint32_t i = 0u; i < half; ++i) {
            block_partials[i] = argmax_reduce_op(block_partials[i], block_partials[i + half]);
        }
        if ((n & 1u) != 0u) block_partials[half] = block_partials[n - 1u];
        n = half + (n & 1u);
    }
    return block_partials[0];
}

#if defined(__HIPCC__)
constexpr uint32_t kZeroSyncArgmaxBlockSize = 256u;
static_assert(sizeof(ArgmaxPair) * kZeroSyncArgmaxBlockSize <= kZeroSyncMaxLdsBytes,
              "HIP argmax LDS usage exceeds 64 KiB WGP limit");

static __global__ void zero_sync_argmax_stage1_kernel(const float* __restrict__ logits,
                                               uint32_t vocab_size,
                                               ArgmaxPair* __restrict__ block_partials) {
    __shared__ ArgmaxPair smem[kZeroSyncArgmaxBlockSize];
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    ArgmaxPair local = argmax_identity();
    for (uint64_t idx = static_cast<uint64_t>(bid) * blockDim.x + tid; idx < vocab_size; idx += stride) {
        local = argmax_reduce_op(local, ArgmaxPair{logits[idx], static_cast<int32_t>(idx)});
    }
    smem[tid] = local;
    __syncthreads();
    for (uint32_t s = kZeroSyncArgmaxBlockSize / 2u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] = argmax_reduce_op(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    if (tid == 0u) block_partials[bid] = smem[0];
}

static __global__ void zero_sync_argmax_stage2_kernel(const ArgmaxPair* __restrict__ block_partials,
                                               uint32_t num_blocks,
                                               DeviceDecodeRing ring,
                                               uint32_t step) {
    __shared__ ArgmaxPair smem[kZeroSyncArgmaxBlockSize];
    const uint32_t tid = threadIdx.x;
    ArgmaxPair local = argmax_identity();
    for (uint32_t i = tid; i < num_blocks; i += blockDim.x) {
        local = argmax_reduce_op(local, block_partials[i]);
    }
    smem[tid] = local;
    __syncthreads();
    for (uint32_t s = kZeroSyncArgmaxBlockSize / 2u; s > 0u; s >>= 1u) {
        if (tid < s) smem[tid] = argmax_reduce_op(smem[tid], smem[tid + s]);
        __syncthreads();
    }
    if (tid == 0u && smem[0].idx >= 0) ring.commit_step(step, smem[0].idx);
}

inline hipError_t launch_zero_sync_argmax_step(const float* d_logits,
                                               uint32_t vocab_size,
                                               ArgmaxPair* d_block_partials,
                                               uint32_t max_blocks,
                                               const DeviceDecodeRing& ring,
                                               uint32_t step,
                                               hipStream_t stream) {
    if (!d_logits || !d_block_partials || vocab_size == 0u || max_blocks == 0u ||
        vocab_size > static_cast<uint32_t>((std::numeric_limits<int32_t>::max)())) {
        return hipErrorInvalidValue;
    }
    const uint32_t needed = 1u + (vocab_size - 1u) / kZeroSyncArgmaxBlockSize;
    const uint32_t grid_blocks = needed < max_blocks ? needed : max_blocks;
    hipLaunchKernelGGL(zero_sync_argmax_stage1_kernel, dim3(grid_blocks),
                       dim3(kZeroSyncArgmaxBlockSize), 0, stream, d_logits, vocab_size, d_block_partials);
    hipLaunchKernelGGL(zero_sync_argmax_stage2_kernel, dim3(1u),
                       dim3(kZeroSyncArgmaxBlockSize), 0, stream, d_block_partials, grid_blocks, ring, step);
    return hipGetLastError();
}
#endif

struct Rx7800XtRooflineParams {
    double active_params_b = 3.0;
    double bits_per_weight = 4.85;
    double routed_moe_fraction = 0.75;
    double kv_and_act_gb = 0.06;

    double gddr6_peak_gbps = 624.0;
    double gddr6_efficiency = 0.94;
    double ddr5_peak_gbps = 89.6;
    double ddr5_efficiency = 0.65;

    double vram_expert_hit_rate = 1.0;
    double kernel_launch_overhead_ms = 0.05;
    double mtp_multiplier = 1.0;
};

struct Rx7800XtRooflineModel {
    double active_weight_gb = 0.0;
    double vram_read_gb = 0.0;
    double cpu_miss_gb = 0.0;
    double gddr6_effective_gbps = 0.0;
    double ddr5_effective_gbps = 0.0;
    double gddr6_read_ms = 0.0;
    double cpu_miss_stall_ms = 0.0;
    double launch_sync_overhead_ms = 0.0;
    double total_ms_per_tok = 0.0;
    double tok_per_s_mtp_off = 0.0;
    double tok_per_s_mtp_on = 0.0;
    double physical_ceiling_tok_s = 0.0;
    double ceiling_utilization_pct = 0.0;
    double gap_to_ceiling_tok_s = 0.0;
};

inline Rx7800XtRooflineModel estimate_rx7800xt_roofline(const Rx7800XtRooflineParams& p) noexcept {
    Rx7800XtRooflineModel out{};
    auto finite_or = [](double v, double fb) noexcept -> double { return std::isfinite(v) ? v : fb; };
    const double hit_rate = (std::max)(0.0, (std::min)(1.0, finite_or(p.vram_expert_hit_rate, 0.0)));
    const double moe_frac = (std::max)(0.0, (std::min)(1.0, finite_or(p.routed_moe_fraction, 0.0)));
    const double gddr6_eff = (std::max)(1e-6, (std::min)(1.0, finite_or(p.gddr6_efficiency, 1e-6)));
    const double ddr5_eff = (std::max)(1e-6, (std::min)(1.0, finite_or(p.ddr5_efficiency, 1e-6)));
    const double mtp_mult = (std::max)(1.0, finite_or(p.mtp_multiplier, 1.0));
    const double gddr6_peak = (std::max)(0.0, finite_or(p.gddr6_peak_gbps, 0.0));
    const double ddr5_peak = (std::max)(0.0, finite_or(p.ddr5_peak_gbps, 0.0));
    const double kv_gb = (std::max)(0.0, finite_or(p.kv_and_act_gb, 0.0));

    out.active_weight_gb = ((std::max)(0.0, finite_or(p.active_params_b, 0.0)) *
                            (std::max)(0.0, finite_or(p.bits_per_weight, 0.0))) / 8.0;
    const double routed_gb = out.active_weight_gb * moe_frac;
    out.vram_read_gb = out.active_weight_gb * (1.0 - moe_frac) + routed_gb * hit_rate + kv_gb;
    out.cpu_miss_gb = routed_gb * (1.0 - hit_rate);

    out.gddr6_effective_gbps = gddr6_peak * gddr6_eff;
    out.ddr5_effective_gbps = ddr5_peak * ddr5_eff;
    out.gddr6_read_ms = (out.gddr6_effective_gbps > 0.0) ? (out.vram_read_gb / out.gddr6_effective_gbps) * 1000.0 : 0.0;
    out.cpu_miss_stall_ms = (out.cpu_miss_gb > 0.0 && out.ddr5_effective_gbps > 0.0)
                                ? (out.cpu_miss_gb / out.ddr5_effective_gbps) * 1000.0
                                : 0.0;
    out.launch_sync_overhead_ms = (std::max)(0.0, finite_or(p.kernel_launch_overhead_ms, 0.0));
    out.total_ms_per_tok = out.gddr6_read_ms + out.cpu_miss_stall_ms + out.launch_sync_overhead_ms;

    if (out.total_ms_per_tok > 0.0) {
        out.tok_per_s_mtp_off = 1000.0 / out.total_ms_per_tok;
        out.tok_per_s_mtp_on = out.tok_per_s_mtp_off * mtp_mult;
    }

    const double ideal_vram_gb = out.active_weight_gb + kv_gb;
    if (gddr6_peak > 0.0 && ideal_vram_gb > 0.0) {
        out.physical_ceiling_tok_s = gddr6_peak / ideal_vram_gb;
        out.ceiling_utilization_pct = (out.tok_per_s_mtp_off / out.physical_ceiling_tok_s) * 100.0;
        out.gap_to_ceiling_tok_s = out.physical_ceiling_tok_s - out.tok_per_s_mtp_off;
    }
    return out;
}


// Wave s11p76: Zero-sync prefill host-length guard & async draft D2H plan.
[[nodiscard]] STRATA_ZERO_SYNC_HD constexpr bool zero_sync_can_avoid_prefill_d2h_sync(
    bool has_host_seq_lens,
    bool has_host_extend_seq_lens) noexcept {
    const ::strata::gfx1101::ext_wave5::PrefillHostLengthGuard guard{
        has_host_seq_lens, has_host_extend_seq_lens};
    return guard.can_avoid_d2h_sync();
}

[[nodiscard]] STRATA_ZERO_SYNC_HD constexpr ::strata::gfx1101::ext_wave5::AsyncDraftD2HPlan
zero_sync_build_async_draft_d2h_plan(
    bool pin_memory_available,
    bool has_non_chunked_req,
    bool has_dsa_indices = false) noexcept {
    return ::strata::gfx1101::ext_wave5::AsyncDraftD2HPlan::build(
        pin_memory_available, has_non_chunked_req, has_dsa_indices);
}

}  // namespace strata::core
