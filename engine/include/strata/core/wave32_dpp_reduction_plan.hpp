#pragma once
// Wave32 Hardware DPP Zero-LDS Butterfly Reduction & Fused Online Softmax / RMSNorm Planner
// Dual-vendor: AMD RX 7800 XT (gfx1101, Wave32 DPP16) + NVIDIA RTX 3060 (sm_86, Warp32 __shfl_xor_sync).
// Dynamic env toggle STRATA_WAVE32_DPP_REDUCE (default OFF; exact "1" enables).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvWave32DppReduce = "STRATA_WAVE32_DPP_REDUCE";

inline constexpr std::uint32_t kDppWaveSize = sota_common::kRx7800XtWaveSize;
inline constexpr std::uint32_t kDppRowSize = 16u;
inline constexpr std::uint32_t kDppIntraWaveSteps = 5u;
inline constexpr std::uint32_t kDppMaxBlockThreads = 1024u;
inline constexpr std::uint32_t kDppMaxWavesPerBlock = kDppMaxBlockThreads / kDppWaveSize;

inline constexpr std::uint16_t kDppCtrlRowShr1 = 0x111u;
inline constexpr std::uint16_t kDppCtrlRowShr2 = 0x112u;
inline constexpr std::uint16_t kDppCtrlRowShr4 = 0x114u;
inline constexpr std::uint16_t kDppCtrlRowShr8 = 0x118u;
inline constexpr std::uint16_t kDppCtrlRowBcast15 = 0x142u;
inline constexpr std::uint16_t kDppCtrlPermlaneX16 = 0x0010u;
inline constexpr std::uint16_t kDppCtrlDsBpermuteCrossHalf = 0x0011u;

inline bool wave32_dpp_reduce_enabled() noexcept {
    return env_flag_enabled(kEnvWave32DppReduce);
}

enum class DppTargetArch : std::uint8_t {
    Gfx1101Rdna3Wave32 = 0,
    Sm86AmpereWarp32 = 1,
    GenericScalarFallback = 2
};

enum class DppReduceOp : std::uint8_t {
    Sum = 0,
    Max = 1,
    OnlineSoftmax = 2,
    RmsNorm = 3
};

enum class DppCrossHalfMode : std::uint8_t {
    PermlaneX16 = 0,
    RowBcast15 = 1,
    DsBpermute = 2
};

enum class DppStepOp : std::uint8_t {
    DppRowShr1 = 0,
    DppRowShr2 = 1,
    DppRowShr4 = 2,
    DppRowShr8 = 3,
    DppPermlaneX16 = 4,
    DppRowBcast15 = 5,
    DppDsBpermuteCrossHalf = 6,
    CudaShflXor16 = 7,
    CudaShflXor8 = 8,
    CudaShflXor4 = 9,
    CudaShflXor2 = 10,
    CudaShflXor1 = 11,
    ScalarFold = 12
};

enum class DppNumericStatus : std::uint8_t {
    Ok = 0,
    EmptyInput = 1,
    InvalidInput = 2,
    NaNDetected = 3,
    InfDetected = 4,
    AllNegInfFallback = 5,
    PosInfTieFallback = 6,
    ZeroRmsFallback = 7,
    OverflowRescaled = 8
};

struct DppReductionStep {
    std::uint8_t step_index = 0u;
    DppStepOp op = DppStepOp::DppRowShr1;
    std::uint16_t dpp_ctrl = 0u;
    std::uint8_t lane_delta = 0u;
    std::uint8_t row_mask = 0xFu;
    std::uint8_t bank_mask = 0xFu;
    bool bound_ctrl_zero = true;
    bool cross_half = false;
    bool uses_lds = false;
    const char* isa_mnemonic = "";
};

struct DppReductionSchedule {
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32;
    DppReduceOp op = DppReduceOp::Sum;
    DppCrossHalfMode cross_half_mode = DppCrossHalfMode::PermlaneX16;

    std::uint32_t wave_size = kDppWaveSize;
    std::uint32_t block_threads = kDppWaveSize;
    std::uint32_t num_waves = 1u;

    std::array<DppReductionStep, kDppIntraWaveSteps> steps{};
    std::uint8_t num_steps = static_cast<std::uint8_t>(kDppIntraWaveSteps);

    bool needs_readlane_broadcast = false;
    bool needs_inter_wave_lds = false;
    std::uint32_t lds_elements = 0u;
    std::uint32_t lds_bytes = 0u;
    std::uint32_t inter_wave_barriers = 0u;

    bool env_enabled = false;
    bool valid = true;
    const char* dispatch_backend = "";

    bool is_zero_lds() const noexcept { return !needs_inter_wave_lds && lds_bytes == 0u; }
    bool uses_hardware_dpp() const noexcept { return arch == DppTargetArch::Gfx1101Rdna3Wave32 && valid; }
    bool uses_cuda_shfl_xor() const noexcept { return arch == DppTargetArch::Sm86AmpereWarp32 && valid; }

    static DppReductionSchedule plan(
        DppTargetArch target_arch,
        DppReduceOp reduce_op,
        std::uint32_t threads_per_block = kDppWaveSize,
        DppCrossHalfMode cross_half = DppCrossHalfMode::PermlaneX16) noexcept {
        DppReductionSchedule sched{};
        sched.arch = target_arch;
        sched.op = reduce_op;
        sched.cross_half_mode = cross_half;
        sched.env_enabled = wave32_dpp_reduce_enabled();

        if (threads_per_block == 0u) {
            sched.valid = false;
            sched.block_threads = 0u;
            sched.num_waves = 0u;
            sched.num_steps = 0u;
            sched.dispatch_backend = "invalid_zero_threads";
            return sched;
        }

        sched.block_threads = (std::min)(threads_per_block, kDppMaxBlockThreads);
        sched.num_waves = (sched.block_threads + kDppWaveSize - 1u) / kDppWaveSize;
        sched.needs_inter_wave_lds = (sched.block_threads > kDppWaveSize);
        if (sched.needs_inter_wave_lds) {
            sched.lds_elements = sched.num_waves * ((reduce_op == DppReduceOp::OnlineSoftmax) ? 2u : 1u);
            sched.lds_bytes = sched.lds_elements * static_cast<std::uint32_t>(sizeof(float));
            sched.inter_wave_barriers = 2u;
        }

        if (target_arch == DppTargetArch::Gfx1101Rdna3Wave32) {
            sched.dispatch_backend = "hip_gfx1101_wave32_dpp";
            sched.needs_readlane_broadcast = true;
            sched.steps[0] = {0u, DppStepOp::DppRowShr1, kDppCtrlRowShr1, 1u, 0xFu, 0xFu, true, false, false, "v_dpp16 row_shr:1 row_mask:0xf bank_mask:0xf"};
            sched.steps[1] = {1u, DppStepOp::DppRowShr2, kDppCtrlRowShr2, 2u, 0xFu, 0xFu, true, false, false, "v_dpp16 row_shr:2 row_mask:0xf bank_mask:0xf"};
            sched.steps[2] = {2u, DppStepOp::DppRowShr4, kDppCtrlRowShr4, 4u, 0xFu, 0xFu, true, false, false, "v_dpp16 row_shr:4 row_mask:0xf bank_mask:0xf"};
            sched.steps[3] = {3u, DppStepOp::DppRowShr8, kDppCtrlRowShr8, 8u, 0xFu, 0xFu, true, false, false, "v_dpp16 row_shr:8 row_mask:0xf bank_mask:0xf"};
            switch (cross_half) {
                case DppCrossHalfMode::RowBcast15:
                    sched.steps[4] = {4u, DppStepOp::DppRowBcast15, kDppCtrlRowBcast15, 16u, 0xAu, 0xFu, true, true, false, "v_dpp16 row_bcast:15 + v_readlane_b32(31)"};
                    break;
                case DppCrossHalfMode::DsBpermute:
                    sched.steps[4] = {4u, DppStepOp::DppDsBpermuteCrossHalf, kDppCtrlDsBpermuteCrossHalf, 16u, 0xFu, 0xFu, true, true, false, "ds_bpermute_b32(lane^16) + v_readlane_b32(31)"};
                    break;
                default:
                    sched.cross_half_mode = DppCrossHalfMode::PermlaneX16;
                    sched.steps[4] = {4u, DppStepOp::DppPermlaneX16, kDppCtrlPermlaneX16, 16u, 0xFu, 0xFu, true, true, false, "v_permlanex16_b32 + v_readlane_b32(31)"};
                    break;
            }
        } else if (target_arch == DppTargetArch::Sm86AmpereWarp32) {
            sched.dispatch_backend = "cuda_sm86_warp32_shfl_xor";
            sched.steps[0] = {0u, DppStepOp::CudaShflXor16, 16u, 16u, 0xFu, 0xFu, false, true, false, "__shfl_xor_sync(0xffffffffu, v, 16)"};
            sched.steps[1] = {1u, DppStepOp::CudaShflXor8, 8u, 8u, 0xFu, 0xFu, false, false, false, "__shfl_xor_sync(0xffffffffu, v, 8)"};
            sched.steps[2] = {2u, DppStepOp::CudaShflXor4, 4u, 4u, 0xFu, 0xFu, false, false, false, "__shfl_xor_sync(0xffffffffu, v, 4)"};
            sched.steps[3] = {3u, DppStepOp::CudaShflXor2, 2u, 2u, 0xFu, 0xFu, false, false, false, "__shfl_xor_sync(0xffffffffu, v, 2)"};
            sched.steps[4] = {4u, DppStepOp::CudaShflXor1, 1u, 1u, 0xFu, 0xFu, false, false, false, "__shfl_xor_sync(0xffffffffu, v, 1)"};
        } else {
            sched.dispatch_backend = "host_scalar_fallback";
            sched.num_steps = 1u;
            sched.steps[0] = {0u, DppStepOp::ScalarFold, 0u, 1u, 0xFu, 0xFu, false, false, false, "scalar_tree_fold"};
        }
        return sched;
    }
};

struct DppDualVendorDispatch {
    DppReductionSchedule rdna3_gfx1101{};
    DppReductionSchedule ampere_sm86{};
    DppReductionSchedule scalar_fallback{};
    bool env_enabled = false;

    static DppDualVendorDispatch build(
        DppReduceOp op,
        std::uint32_t block_threads = kDppWaveSize,
        DppCrossHalfMode gfx1101_cross_half = DppCrossHalfMode::PermlaneX16) noexcept {
        return {DppReductionSchedule::plan(DppTargetArch::Gfx1101Rdna3Wave32, op, block_threads, gfx1101_cross_half),
                DppReductionSchedule::plan(DppTargetArch::Sm86AmpereWarp32, op, block_threads, gfx1101_cross_half),
                DppReductionSchedule::plan(DppTargetArch::GenericScalarFallback, op, block_threads, gfx1101_cross_half),
                wave32_dpp_reduce_enabled()};
    }

    const DppReductionSchedule& for_arch(DppTargetArch arch) const noexcept {
        if (arch == DppTargetArch::Sm86AmpereWarp32) return ampere_sm86;
        if (arch == DppTargetArch::GenericScalarFallback) return scalar_fallback;
        return rdna3_gfx1101;
    }
};

struct DppOnlineSoftmaxState {
    float m = -std::numeric_limits<float>::infinity();
    float d = 0.0f;
};

struct DppOnlineSoftmaxResult {
    DppNumericStatus status = DppNumericStatus::Ok;
    float max_logit = -std::numeric_limits<float>::infinity();
    float denom = 0.0f;
    float prob_sum = 0.0f;
    std::size_t count = 0u;
    bool used_inter_wave_lds = false;
};

struct DppRmsNormResult {
    DppNumericStatus status = DppNumericStatus::Ok;
    float mean_sq = 0.0f;
    float inv_rms = 0.0f;
    std::size_t count = 0u;
    bool used_inter_wave_lds = false;
};

namespace dpp_detail {

inline float dpp_nan_propagating_max(float a, float b) noexcept {
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<float>::quiet_NaN();
    return (a > b) ? a : b;
}

inline DppOnlineSoftmaxState dpp_combine_online_softmax(DppOnlineSoftmaxState a, DppOnlineSoftmaxState b) noexcept {
    if (std::isnan(a.m) || std::isnan(a.d) || std::isnan(b.m) || std::isnan(b.d)) {
        return {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    }
    if (a.d == 0.0f && a.m == -std::numeric_limits<float>::infinity()) return b;
    if (b.d == 0.0f && b.m == -std::numeric_limits<float>::infinity()) return a;
    const float m = (a.m > b.m) ? a.m : b.m;
    const float da = (a.d == 0.0f) ? 0.0f : ((a.m == m) ? a.d : a.d * std::exp(a.m - m));
    const float db = (b.d == 0.0f) ? 0.0f : ((b.m == m) ? b.d : b.d * std::exp(b.m - m));
    return {m, da + db};
}

template <typename T, typename CombineFn>
inline T simulate_gfx1101_wave32_dpp(std::array<T, kDppWaveSize> lanes, T identity,
                                     CombineFn combine, DppCrossHalfMode mode) noexcept {
    for (std::uint32_t delta : {1u, 2u, 4u, 8u}) {
        std::array<T, kDppWaveSize> next{};
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            const T shifted = ((lane & (kDppRowSize - 1u)) >= delta) ? lanes[lane - delta] : identity;
            next[lane] = combine(lanes[lane], shifted);
        }
        lanes = next;
    }
    std::array<T, kDppWaveSize> final_lanes{};
    if (mode == DppCrossHalfMode::RowBcast15) {
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            final_lanes[lane] = (lane >= kDppRowSize) ? combine(lanes[lane], lanes[15]) : lanes[lane];
        }
    } else {
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            final_lanes[lane] = combine(lanes[lane], lanes[lane ^ kDppRowSize]);
        }
    }
    return final_lanes[31];
}

template <typename T, typename CombineFn>
inline T simulate_sm86_warp32_shfl_xor(std::array<T, kDppWaveSize> lanes, CombineFn combine) noexcept {
    for (std::uint32_t mask : {16u, 8u, 4u, 2u, 1u}) {
        std::array<T, kDppWaveSize> next{};
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            next[lane] = combine(lanes[lane], lanes[lane ^ mask]);
        }
        lanes = next;
    }
    return lanes[0];
}

template <typename T, typename CombineFn>
inline T simulate_wave32_reduce(const std::array<T, kDppWaveSize>& lanes, T identity,
                                CombineFn combine, DppTargetArch arch, DppCrossHalfMode mode) noexcept {
    if (arch == DppTargetArch::Sm86AmpereWarp32) return simulate_sm86_warp32_shfl_xor(lanes, combine);
    if (arch == DppTargetArch::GenericScalarFallback) {
        T acc = identity;
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) acc = combine(acc, lanes[lane]);
        return acc;
    }
    return simulate_gfx1101_wave32_dpp(lanes, identity, combine, mode);
}

inline std::uint32_t normalize_block_threads(std::uint32_t block_threads) noexcept {
    if (block_threads == 0u) return kDppWaveSize;
    const std::uint32_t clamped = (std::min)(block_threads, kDppMaxBlockThreads);
    return ((clamped + kDppWaveSize - 1u) / kDppWaveSize) * kDppWaveSize;
}

template <typename T, typename ThreadReduceFn, typename CombineFn>
inline T reduce_block(std::uint32_t eff_threads, T identity, ThreadReduceFn thread_fn,
                      CombineFn combine, DppTargetArch arch, DppCrossHalfMode mode) noexcept {
    const std::uint32_t num_waves = eff_threads / kDppWaveSize;
    std::array<T, kDppWaveSize> wave_lds{};
    wave_lds.fill(identity);
    for (std::uint32_t w = 0u; w < num_waves; ++w) {
        std::array<T, kDppWaveSize> lanes{};
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            lanes[lane] = thread_fn(w * kDppWaveSize + lane);
        }
        wave_lds[w] = simulate_wave32_reduce(lanes, identity, combine, arch, mode);
    }
    return (num_waves == 1u) ? wave_lds[0] : simulate_wave32_reduce(wave_lds, identity, combine, arch, mode);
}

}  // namespace dpp_detail

inline float wave32_dpp_reduce_sum(
    const std::array<float, kDppWaveSize>& lanes,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    return dpp_detail::simulate_wave32_reduce(lanes, 0.0f, [](float a, float b) noexcept { return a + b; }, arch, mode);
}

inline float wave32_dpp_reduce_sum(
    const float* data,
    std::size_t n,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    if (data == nullptr || n == 0u) return 0.0f;
    const std::uint32_t eff = dpp_detail::normalize_block_threads(block_threads);
    return dpp_detail::reduce_block(
        eff, 0.0f,
        [&](std::uint32_t tid) noexcept {
            float acc = 0.0f;
            for (std::size_t idx = tid; idx < n; idx += eff) acc += data[idx];
            return acc;
        },
        [](float a, float b) noexcept { return a + b; }, arch, mode);
}

inline float wave32_dpp_reduce_max(
    const std::array<float, kDppWaveSize>& lanes,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    return dpp_detail::simulate_wave32_reduce(
        lanes, -std::numeric_limits<float>::infinity(), dpp_detail::dpp_nan_propagating_max, arch, mode);
}

inline float wave32_dpp_reduce_max(
    const float* data,
    std::size_t n,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (data == nullptr || n == 0u) return neg_inf;
    const std::uint32_t eff = dpp_detail::normalize_block_threads(block_threads);
    return dpp_detail::reduce_block(
        eff, neg_inf,
        [&](std::uint32_t tid) noexcept {
            float acc = neg_inf;
            for (std::size_t idx = tid; idx < n; idx += eff) acc = dpp_detail::dpp_nan_propagating_max(acc, data[idx]);
            return acc;
        },
        dpp_detail::dpp_nan_propagating_max, arch, mode);
}

inline DppOnlineSoftmaxResult wave32_dpp_online_softmax(
    const float* logits,
    float* probs_out,
    std::size_t n,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    DppOnlineSoftmaxResult res{};
    res.count = n;
    if (n == 0u) { res.status = DppNumericStatus::EmptyInput; return res; }
    if (logits == nullptr || probs_out == nullptr) { res.status = DppNumericStatus::InvalidInput; return res; }

    const std::uint32_t eff = dpp_detail::normalize_block_threads(block_threads);
    res.used_inter_wave_lds = (eff > kDppWaveSize);

    std::size_t pos_inf_count = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        if (std::isnan(logits[i])) {
            std::fill(probs_out, probs_out + n, 0.0f);
            res.status = DppNumericStatus::NaNDetected;
            res.max_logit = std::numeric_limits<float>::quiet_NaN();
            return res;
        }
        if (std::isinf(logits[i]) && logits[i] > 0.0f) ++pos_inf_count;
    }

    if (pos_inf_count > 0u) {
        const float tie_prob = 1.0f / static_cast<float>(pos_inf_count);
        float psum = 0.0f;
        for (std::size_t i = 0u; i < n; ++i) {
            const bool is_pi = std::isinf(logits[i]) && logits[i] > 0.0f;
            probs_out[i] = is_pi ? tie_prob : 0.0f;
            if (is_pi) psum += tie_prob;
        }
        res.status = DppNumericStatus::PosInfTieFallback;
        res.max_logit = std::numeric_limits<float>::infinity();
        res.denom = static_cast<float>(pos_inf_count);
        res.prob_sum = psum;
        return res;
    }

    const DppOnlineSoftmaxState identity{};
    const DppOnlineSoftmaxState global = dpp_detail::reduce_block(
        eff, identity,
        [&](std::uint32_t tid) noexcept {
            DppOnlineSoftmaxState local = identity;
            for (std::size_t idx = tid; idx < n; idx += eff) {
                if (logits[idx] == -std::numeric_limits<float>::infinity()) continue;
                local = dpp_detail::dpp_combine_online_softmax(local, {logits[idx], 1.0f});
            }
            return local;
        },
        dpp_detail::dpp_combine_online_softmax, arch, mode);

    if (!std::isfinite(global.m) || !(global.d > 0.0f) || !std::isfinite(global.d)) {
        std::fill(probs_out, probs_out + n, 0.0f);
        res.status = DppNumericStatus::AllNegInfFallback;
        res.max_logit = global.m;
        return res;
    }

    const float inv_d = 1.0f / global.d;
    float psum = 0.0f;
    for (std::size_t i = 0u; i < n; ++i) {
        const float p = (logits[i] == -std::numeric_limits<float>::infinity())
                            ? 0.0f : (std::exp(logits[i] - global.m) * inv_d);
        probs_out[i] = p;
        psum += p;
    }
    res.max_logit = global.m;
    res.denom = global.d;
    res.prob_sum = psum;
    return res;
}

inline DppRmsNormResult wave32_dpp_rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    std::size_t n,
    float eps = 1e-6f,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    DppRmsNormResult res{};
    res.count = n;
    if (n == 0u) { res.status = DppNumericStatus::EmptyInput; return res; }
    if (input == nullptr || output == nullptr) { res.status = DppNumericStatus::InvalidInput; return res; }

    const std::uint32_t eff = dpp_detail::normalize_block_threads(block_threads);
    res.used_inter_wave_lds = (eff > kDppWaveSize);

    float max_abs = 0.0f;
    for (std::size_t i = 0u; i < n; ++i) {
        if (std::isnan(input[i]) || (weight != nullptr && std::isnan(weight[i]))) {
            std::fill(output, output + n, 0.0f);
            res.status = DppNumericStatus::NaNDetected;
            return res;
        }
        if (std::isinf(input[i]) || (weight != nullptr && std::isinf(weight[i]))) {
            std::fill(output, output + n, 0.0f);
            res.status = DppNumericStatus::InfDetected;
            return res;
        }
        max_abs = (std::max)(max_abs, std::fabs(input[i]));
    }

    const float safe_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : 0.0f;
    auto compute_sum_sq = [&](float divisor) noexcept {
        return dpp_detail::reduce_block(
            eff, 0.0f,
            [&](std::uint32_t tid) noexcept {
                float acc = 0.0f;
                for (std::size_t idx = tid; idx < n; idx += eff) {
                    const float xs = (divisor == 1.0f) ? input[idx] : (input[idx] / divisor);
                    acc += xs * xs;
                }
                return acc;
            },
            [](float a, float b) noexcept { return a + b; }, arch, mode);
    };

    const float sum_sq = compute_sum_sq(1.0f);
    const float mean_sq = sum_sq / static_cast<float>(n);
    const float denom_sq = mean_sq + safe_eps;

    if ((!std::isfinite(sum_sq) || !std::isfinite(denom_sq)) && max_abs > 0.0f) {
        const float scaled_mean_sq = compute_sum_sq(max_abs) / static_cast<float>(n);
        const float denom = std::sqrt(scaled_mean_sq + (safe_eps / max_abs) / max_abs);
        const float inv_rms_scaled = (denom > 0.0f && std::isfinite(denom)) ? (1.0f / denom) : 0.0f;
        for (std::size_t i = 0u; i < n; ++i) {
            output[i] = (input[i] / max_abs) * inv_rms_scaled * ((weight != nullptr) ? weight[i] : 1.0f);
        }
        res.status = DppNumericStatus::OverflowRescaled;
        res.mean_sq = scaled_mean_sq;
        res.inv_rms = inv_rms_scaled / max_abs;
        return res;
    }

    if (!(denom_sq > 0.0f) || !std::isfinite(denom_sq)) {
        std::fill(output, output + n, 0.0f);
        res.status = DppNumericStatus::ZeroRmsFallback;
        return res;
    }

    const float inv_rms = 1.0f / std::sqrt(denom_sq);
    for (std::size_t i = 0u; i < n; ++i) {
        output[i] = input[i] * inv_rms * ((weight != nullptr) ? weight[i] : 1.0f);
    }
    res.mean_sq = mean_sq;
    res.inv_rms = inv_rms;
    return res;
}

}  // namespace strata::core
