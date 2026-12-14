#ifndef STRATA_KERNELS_QSA_PHOTON_HIP_WAVE32_HPP
#define STRATA_KERNELS_QSA_PHOTON_HIP_WAVE32_HPP
// engine/include/strata/kernels/qsa_photon_hip_wave32.hpp
// Wave32 (gfx1101 / RX 7800 XT, 64 KiB LDS) ROCm HIP-native PHOTON-Hopfield
// residual kernel contract & host-testable reference.
// Opt-in via STRATA_QSA_PHOTON_HIP=1 (default OFF -> Delta-KLD = 0.0).

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/core/qsa_photon_residual.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_PHOTON_HIP_HD __host__ __device__
#define STRATA_PHOTON_HIP_DEV __device__
#else
#define STRATA_PHOTON_HIP_HD
#define STRATA_PHOTON_HIP_DEV
#endif

namespace strata::kernels::photon_hip {

// ---------------------------------------------------------------------------
// 1. RDNA3 (gfx1101 / RX 7800 XT) Wave32 & LDS Hardware Constants
// ---------------------------------------------------------------------------

inline constexpr int      kWave32Size            = static_cast<int>(strata::common::Gfx1101HardwareSpec::kWaveSize);
inline constexpr uint32_t kWave32FullMask        = 0xffffffffu;
inline constexpr int      kWave32ButterflyStages = 5;

inline constexpr uint32_t kGfx1101ComputeUnits   = strata::common::Gfx1101HardwareSpec::kNumCus;
inline constexpr uint32_t kGfx1101LdsTotalBytes  = strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu;
inline constexpr uint32_t kGfx1101LdsBudgetBytes = strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu / 2u;
inline constexpr uint32_t kGfx1101LdsBanks       = strata::common::Gfx1101HardwareSpec::kLdsBanks;
inline constexpr uint32_t kGfx1101LdsBankBytes   = strata::common::Gfx1101HardwareSpec::kLdsBankWidthBytes;
inline constexpr uint32_t kGfx1101LdsBankPad     = 1u;

inline constexpr int kPhotonBlockTokens      = strata::core::kQsaPhotonBlockTokens;    // 64
inline constexpr int kPhotonAtomsPerBlock    = strata::core::kQsaPhotonAtomsPerBlock;  // 2
inline constexpr int kPhotonMaxBlocks256k    = strata::core::kQsaPhotonMaxBlocks256k;  // 4096
inline constexpr int kPhotonSplits           = strata::core::kQsaPhotonSplits;         // 32
inline constexpr int kPhotonHeadDim          = strata::core::kQsaPhotonQ4LiteHeadDim;  // 256
inline constexpr int kPhotonGqaGroup         = strata::core::kQsaPhotonQ4LiteGqaGroup; // 8
inline constexpr int kPhotonWorkgroupWaves   = 4;
inline constexpr int kPhotonWorkgroupThreads = kPhotonWorkgroupWaves * kWave32Size;    // 128

static_assert(kWave32Size == 32 && kGfx1101LdsTotalBytes == 65536u && kGfx1101LdsBudgetBytes == 32768u,
              "PHOTON HIP Wave32 requires gfx1101 32-lane waves and <= 32 KiB WG LDS");

// ---------------------------------------------------------------------------
// 2. Opt-In Runtime Gate (STRATA_QSA_PHOTON_HIP=1, default OFF, Delta-KLD=0)
// ---------------------------------------------------------------------------

inline bool qsa_photon_hip_env_enabled(const char* env_override = nullptr) noexcept {
    return strata::common::is_exact_one(
        env_override != nullptr
            ? env_override
            : strata::common::default_env_lookup("STRATA_QSA_PHOTON_HIP"));
}

inline bool is_photon_hip_wave32_arch_supported(const char* gcn_arch_name) noexcept {
    return strata::kernels::gfx_arch_is_gfx11_wmma(gcn_arch_name) ||
           strata::kernels::gfx_arch_is_gfx12_wmma(gcn_arch_name);
}

inline bool is_gfx1101_target(const char* gcn_arch_name) noexcept {
    return strata::kernels::gfx_arch_is(gcn_arch_name, strata::common::kTargetGpuArch);
}

struct QsaPhotonHipConfig {
    bool  enabled        = false;
    float alpha          = strata::core::kQsaPhotonDefaultAlpha;
    int   topk_override  = strata::core::kQsaPhotonDefaultTopK;
    int   splits         = kPhotonSplits;
    int   wave_size      = kWave32Size;
    int   block_threads  = kPhotonWorkgroupThreads;
    bool  fp16_atoms     = true;
    bool  arch_supported = false;

    strata::core::QsaPhotonConfig to_core_config() const noexcept {
        strata::core::QsaPhotonConfig core_cfg;
        core_cfg.enabled            = enabled;
        core_cfg.alpha              = alpha;
        core_cfg.topk_override      = enabled ? topk_override : 0;
        core_cfg.allow_hip_fallback = enabled;
        return core_cfg;
    }
};

inline QsaPhotonHipConfig resolve_qsa_photon_hip_config(
        bool        cli_flag      = false,
        float       alpha         = strata::core::kQsaPhotonDefaultAlpha,
        int         topk_override = strata::core::kQsaPhotonDefaultTopK,
        const char* env_override  = nullptr,
        const char* gcn_arch_name = strata::common::kTargetGpuArch,
        int         wave_size     = kWave32Size,
        int         splits        = kPhotonSplits,
        bool        fp16_atoms    = true) noexcept {
    QsaPhotonHipConfig cfg;
    cfg.alpha          = (std::isfinite(alpha) && alpha > 0.0f) ? alpha : strata::core::kQsaPhotonDefaultAlpha;
    cfg.topk_override  = topk_override > 0 ? topk_override : 0;
    cfg.splits         = (splits > 0 && splits <= 128) ? splits : kPhotonSplits;
    cfg.wave_size      = wave_size;
    cfg.block_threads  = kPhotonWorkgroupThreads;
    cfg.fp16_atoms     = fp16_atoms;
    cfg.arch_supported = (wave_size == kWave32Size) && is_photon_hip_wave32_arch_supported(gcn_arch_name);
    cfg.enabled        = (cli_flag || qsa_photon_hip_env_enabled(env_override)) && cfg.arch_supported;
    if (!cfg.enabled) {
        cfg.topk_override = 0;
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// 3. Zero-Bank-Conflict LDS Addressing, Verifier & <= 32 KiB Budget Plan
// ---------------------------------------------------------------------------

STRATA_PHOTON_HIP_HD inline constexpr uint32_t lds_bank_of_word(uint32_t word_addr) noexcept {
    return strata::common::lds_bank_for_dw(word_addr);
}

STRATA_PHOTON_HIP_HD inline constexpr uint32_t lds_padded_stride(uint32_t logical_words) noexcept {
    return (logical_words % kGfx1101LdsBanks == 0u) ? (logical_words + kGfx1101LdsBankPad) : logical_words;
}

STRATA_PHOTON_HIP_HD inline constexpr uint32_t lds_padded_offset(
        uint32_t row, uint32_t col, uint32_t logical_cols) noexcept {
    return row * lds_padded_stride(logical_cols) + col;
}

inline uint32_t count_wave32_lds_bank_conflicts(
        const std::array<uint32_t, kWave32Size>& word_addrs,
        uint32_t active_mask = kWave32FullMask) noexcept {
    uint32_t bank_unique[kGfx1101LdsBanks][kWave32Size] = {};
    uint32_t bank_counts[kGfx1101LdsBanks]              = {};
    uint32_t max_ways = 1u;

    for (int lane = 0; lane < kWave32Size; ++lane) {
        if (((active_mask >> static_cast<uint32_t>(lane)) & 1u) == 0u) continue;
        const uint32_t addr = word_addrs[static_cast<size_t>(lane)];
        const uint32_t bank = lds_bank_of_word(addr);
        bool seen = false;
        for (uint32_t k = 0; k < bank_counts[bank]; ++k) {
            if (bank_unique[bank][k] == addr) { seen = true; break; }
        }
        if (!seen) {
            bank_unique[bank][bank_counts[bank]++] = addr;
            if (bank_counts[bank] > max_ways) max_ways = bank_counts[bank];
        }
    }
    return max_ways - 1u;
}

struct PhotonHipLdsPlan {
    uint32_t head_dim_padded     = 0;
    uint32_t wave_scratch_stride = 0;
    uint32_t sync_atoms_bytes    = 0;
    uint32_t atom_chunks_bytes   = 0;
    uint32_t merge_bytes         = 0;

    constexpr uint32_t max_kernel_bytes() const noexcept {
        return std::max(sync_atoms_bytes, std::max(atom_chunks_bytes, merge_bytes));
    }
    constexpr bool fits_32k_budget() const noexcept {
        return max_kernel_bytes() <= kGfx1101LdsBudgetBytes;
    }
    constexpr uint32_t min_workgroups_per_cu() const noexcept {
        const uint32_t mx = max_kernel_bytes();
        return (mx == 0u) ? 0u : (kGfx1101LdsTotalBytes / mx);
    }
};

inline constexpr PhotonHipLdsPlan compute_photon_hip_lds_plan(
        int head_dim   = kPhotonHeadDim,
        int gqa_group  = kPhotonGqaGroup,
        int max_blocks = kPhotonMaxBlocks256k,
        int wg_waves   = kPhotonWorkgroupWaves,
        int max_chunks = 64) noexcept {
    PhotonHipLdsPlan plan{};
    const uint32_t u_hd      = head_dim > 0 ? static_cast<uint32_t>(head_dim) : 0u;
    const uint32_t u_gqa     = gqa_group > 0 ? static_cast<uint32_t>(gqa_group) : 0u;
    const uint32_t u_blks    = max_blocks > 0 ? static_cast<uint32_t>(max_blocks) : 0u;
    const uint32_t u_waves   = wg_waves > 0 ? static_cast<uint32_t>(wg_waves) : 0u;
    const uint32_t u_chunks  = max_chunks > 0 ? static_cast<uint32_t>(max_chunks) : 0u;
    const uint32_t hd_pad    = lds_padded_stride(u_hd);
    const uint32_t w_stride  = lds_padded_stride(static_cast<uint32_t>(kWave32Size));
    const uint32_t blk_pad   = lds_padded_stride(static_cast<uint32_t>(kPhotonBlockTokens));
    const uint32_t chunk_pad = lds_padded_stride(u_chunks);
    const uint32_t w_words   = u_waves * w_stride;

    plan.head_dim_padded     = hd_pad;
    plan.wave_scratch_stride = w_stride;
    plan.sync_atoms_bytes    = (6u * hd_pad + 2u * blk_pad + w_words) * sizeof(float);
    plan.atom_chunks_bytes   = (u_gqa * hd_pad + u_blks + w_words + u_gqa * 2u * u_waves) * sizeof(float);
    plan.merge_bytes         = (2u * chunk_pad + w_words) * sizeof(float);
    return plan;
}

inline constexpr PhotonHipLdsPlan kDefaultGfx1101LdsPlan = compute_photon_hip_lds_plan();

static_assert(kDefaultGfx1101LdsPlan.fits_32k_budget() &&
              kDefaultGfx1101LdsPlan.min_workgroups_per_cu() >= 2u,
              "All PHOTON HIP Wave32 kernels must fit <= 32 KiB LDS (>= 2 WG/CU on gfx1101)");

// ---------------------------------------------------------------------------
// 4. WGP-Safe LDS Barrier & Portable IEEE-754 FP16 <-> FP32 Helpers
// ---------------------------------------------------------------------------

STRATA_PHOTON_HIP_HD inline void wgp_lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
#endif
}

STRATA_PHOTON_HIP_HD inline uint16_t f32_to_f16_bits(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __half h = __float2half(f);
    uint16_t bits = 0;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign  = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x47800000u) {
        return static_cast<uint16_t>(sign | (abs_x > 0x7f800000u ? 0x7e00u : 0x7c00u));
    }
    if (abs_x < 0x38800000u) {
        if (abs_x < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t shift   = 113u - (abs_x >> 23);
        const uint32_t mant    = (abs_x & 0x007fffffu) | 0x00800000u;
        const uint32_t rounded = mant + (1u << (shift + 12u)) - 1u + ((mant >> (shift + 13u)) & 1u);
        return static_cast<uint16_t>(sign | (rounded >> (shift + 13u)));
    }
    const uint32_t mant = abs_x & 0x007fffffu;
    return static_cast<uint16_t>(sign | ((((abs_x >> 23) - 112u) << 10) +
                                         ((mant + 0x00000fffu + ((mant >> 13) & 1u)) >> 13)));
#endif
}

STRATA_PHOTON_HIP_HD inline float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t out = sign;
    if (exp == 0u) {
        if (mant != 0u) {
            uint32_t m = mant, e = 113u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            out |= (e << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31u) {
        out |= 0x7f800000u | (mant << 13);
    } else {
        out |= ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

// ---------------------------------------------------------------------------
// 5. Wave32 Butterfly Reductions (0xffffffffu mask, 5 XOR stages)
// ---------------------------------------------------------------------------

struct Wave32ArgMax {
    float val = -FLT_MAX;
    int   idx = 0;
};

#if defined(__HIPCC__)
STRATA_PHOTON_HIP_DEV __forceinline__ float wave32_butterfly_sum_f32(
        float val, uint32_t active_mask = kWave32FullMask) noexcept {
    (void)active_mask;
    for (int offset = 16; offset >= 1; offset >>= 1) val += __shfl_xor(val, offset, kWave32Size);
    return val;
}

STRATA_PHOTON_HIP_DEV __forceinline__ float wave32_butterfly_max_f32(
        float val, uint32_t active_mask = kWave32FullMask) noexcept {
    (void)active_mask;
    for (int offset = 16; offset >= 1; offset >>= 1) val = fmaxf(val, __shfl_xor(val, offset, kWave32Size));
    return val;
}

STRATA_PHOTON_HIP_DEV __forceinline__ Wave32ArgMax wave32_butterfly_argmax_f32(
        float val, int idx, uint32_t active_mask = kWave32FullMask) noexcept {
    (void)active_mask;
    for (int offset = 16; offset >= 1; offset >>= 1) {
        const float ov = __shfl_xor(val, offset, kWave32Size);
        const int   oi = __shfl_xor(idx, offset, kWave32Size);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
    return Wave32ArgMax{val, idx};
}
#endif

namespace detail {

template <typename T, typename Combine>
inline std::array<T, kWave32Size> wave32_butterfly_reduce(
        std::array<T, kWave32Size> cur, Combine combine) noexcept {
    for (int offset = 16; offset >= 1; offset >>= 1) {
        std::array<T, kWave32Size> next{};
        for (int l = 0; l < kWave32Size; ++l) {
            next[static_cast<size_t>(l)] =
                combine(cur[static_cast<size_t>(l)], cur[static_cast<size_t>(l ^ offset)]);
        }
        cur = next;
    }
    return cur;
}

}  // namespace detail

inline std::array<float, kWave32Size> wave32_host_butterfly_sum(
        const std::array<float, kWave32Size>& lane_vals,
        uint32_t active_mask = kWave32FullMask) noexcept {
    std::array<float, kWave32Size> cur{};
    for (int l = 0; l < kWave32Size; ++l) {
        cur[static_cast<size_t>(l)] =
            ((active_mask >> static_cast<uint32_t>(l)) & 1u) ? lane_vals[static_cast<size_t>(l)] : 0.0f;
    }
    return detail::wave32_butterfly_reduce(cur, [](float a, float b) { return a + b; });
}

inline std::array<float, kWave32Size> wave32_host_butterfly_max(
        const std::array<float, kWave32Size>& lane_vals,
        uint32_t active_mask = kWave32FullMask) noexcept {
    std::array<float, kWave32Size> cur{};
    for (int l = 0; l < kWave32Size; ++l) {
        cur[static_cast<size_t>(l)] =
            ((active_mask >> static_cast<uint32_t>(l)) & 1u) ? lane_vals[static_cast<size_t>(l)] : -FLT_MAX;
    }
    return detail::wave32_butterfly_reduce(cur, [](float a, float b) { return std::max(a, b); });
}

inline std::array<Wave32ArgMax, kWave32Size> wave32_host_butterfly_argmax(
        const std::array<float, kWave32Size>& lane_vals,
        const std::array<int, kWave32Size>&   lane_idxs,
        uint32_t active_mask = kWave32FullMask) noexcept {
    std::array<Wave32ArgMax, kWave32Size> cur{};
    for (int l = 0; l < kWave32Size; ++l) {
        cur[static_cast<size_t>(l)] = ((active_mask >> static_cast<uint32_t>(l)) & 1u)
            ? Wave32ArgMax{lane_vals[static_cast<size_t>(l)], lane_idxs[static_cast<size_t>(l)]}
            : Wave32ArgMax{-FLT_MAX, std::numeric_limits<int>::max()};
    }
    return detail::wave32_butterfly_reduce(cur, [](const Wave32ArgMax& a, const Wave32ArgMax& b) {
        return (b.val > a.val || (b.val == a.val && b.idx < a.idx)) ? b : a;
    });
}

inline float wave32_host_dot_f32(const float* a, const float* b, int dim) noexcept {
    std::array<float, kWave32Size> lanes{};
    for (int d = 0; d < dim; ++d) {
        lanes[static_cast<size_t>(d & (kWave32Size - 1))] += a[d] * b[d];
    }
    return wave32_host_butterfly_sum(lanes, kWave32FullMask)[0];
}

// ---------------------------------------------------------------------------
// 6. KL-Divergence Helper (Verifies Delta-KLD = 0.0 When Gate Is OFF)
// ---------------------------------------------------------------------------

inline double compute_logits_kld(const std::vector<float>& logits_p,
                                 const std::vector<float>& logits_q) noexcept {
    const size_t n = std::min(logits_p.size(), logits_q.size());
    if (n == 0) return 0.0;
    if (logits_p.size() == logits_q.size() &&
        std::equal(logits_p.begin(), logits_p.end(), logits_q.begin())) {
        return 0.0;
    }

    double mp = -std::numeric_limits<double>::infinity();
    double mq = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const double lp = static_cast<double>(logits_p[i]);
        const double lq = static_cast<double>(logits_q[i]);
        if (!std::isfinite(lp) || !std::isfinite(lq)) return 0.0;
        if (lp > mp) mp = lp;
        if (lq > mq) mq = lq;
    }
    if (!std::isfinite(mp) || !std::isfinite(mq)) return 0.0;
    double zp = 0.0, zq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        zp += std::exp(static_cast<double>(logits_p[i]) - mp);
        zq += std::exp(static_cast<double>(logits_q[i]) - mq);
    }
    if (!(zp > 0.0) || !(zq > 0.0) || !std::isfinite(zp) || !std::isfinite(zq)) return 0.0;
    const double log_zp = std::log(zp), log_zq = std::log(zq);
    double kld = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = (static_cast<double>(logits_p[i]) - mp) - log_zp;
        const double log_q = (static_cast<double>(logits_q[i]) - mq) - log_zq;
        const double p     = std::exp(log_p);
        if (p > 0.0) kld += p * (log_p - log_q);
    }
    return kld < 0.0 ? 0.0 : kld;
}

// ---------------------------------------------------------------------------
// 7. Host-Testable Wave32 PHOTON-Hopfield Reference Engine
// ---------------------------------------------------------------------------

class QsaPhotonHipWave32Reference {
public:
    QsaPhotonHipWave32Reference(int  n_kv_heads,
                                int  head_dim,
                                int  max_blocks = kPhotonMaxBlocks256k,
                                bool fp16_atoms = false)
        : n_kv_heads_(n_kv_heads),
          head_dim_(head_dim),
          max_blocks_(max_blocks),
          fp16_atoms_(fp16_atoms) {}

    int  n_kv_heads() const noexcept { return n_kv_heads_; }
    int  head_dim() const noexcept { return head_dim_; }
    int  max_blocks() const noexcept { return max_blocks_; }
    int  built_blocks() const noexcept { return built_blocks_; }
    bool fp16_atoms() const noexcept { return fp16_atoms_; }

    void invalidate() noexcept {
        built_blocks_ = 0;
        blocks_.clear();
    }

    strata::core::HopfieldBlockAtoms build_block_atoms_wave32(
            const float* k_block, const float* v_block, int n_tokens,
            const uint8_t* valid_mask = nullptr) const {
        strata::core::HopfieldBlockAtoms out;
        const size_t hd = static_cast<size_t>(head_dim_ > 0 ? head_dim_ : 0);
        for (int a = 0; a < kPhotonAtomsPerBlock; ++a) {
            auto& atom = out.atoms[static_cast<size_t>(a)];
            atom.k.assign(hd, 0.0f);
            atom.v.assign(hd, 0.0f);
            atom.log_weight = strata::core::kQsaPhotonEmptyLogWeight;
            atom.count      = 0;
        }
        if (!k_block || !v_block || n_tokens <= 0 || head_dim_ <= 0) return out;
        const int n = std::min(n_tokens, kPhotonBlockTokens);

        float mu_stack[kPhotonHeadDim];
        float axis_stack[kPhotonHeadDim];
        std::vector<float> mu_heap, axis_heap;
        float* mu = mu_stack;
        float* axis = axis_stack;
        if (hd > static_cast<size_t>(kPhotonHeadDim)) {
            mu_heap.assign(hd, 0.0f);
            axis_heap.resize(hd);
            mu = mu_heap.data();
            axis = axis_heap.data();
        } else {
            std::fill_n(mu, hd, 0.0f);
        }
        int valid_cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (valid_mask && valid_mask[i] == 0) continue;
            const float* ki = k_block + static_cast<size_t>(i) * hd;
            for (size_t d = 0; d < hd; ++d) mu[d] += ki[d];
            ++valid_cnt;
        }
        out.valid_tokens = valid_cnt;
        if (valid_cnt == 0) return out;
        const float inv_n = 1.0f / static_cast<float>(valid_cnt);
        for (size_t d = 0; d < hd; ++d) mu[d] *= inv_n;

        std::array<float, kWave32Size> wave_best_d2{};
        std::array<int, kWave32Size>   wave_best_idx{};
        wave_best_d2.fill(-1.0f);

        for (int i = 0; i < n; ++i) {
            const bool is_valid = (!valid_mask || valid_mask[i] != 0);
            const float* ki = k_block + static_cast<size_t>(i) * hd;
            std::array<float, kWave32Size> d2_lanes{};
            for (size_t d = 0; d < hd; ++d) {
                const float diff = (is_valid ? ki[d] : 0.0f) - mu[d];
                d2_lanes[d & 31u] += diff * diff;
            }
            const float d2    = wave32_host_butterfly_sum(d2_lanes, kWave32FullMask)[0];
            const size_t slot = static_cast<size_t>(i & 31);
            if (d2 > wave_best_d2[slot] || (d2 == wave_best_d2[slot] && i < wave_best_idx[slot])) {
                wave_best_d2[slot]  = d2;
                wave_best_idx[slot] = i;
            }
        }
        const int far_idx = wave32_host_butterfly_argmax(wave_best_d2, wave_best_idx, kWave32FullMask)[0].idx;

        const bool far_valid = (!valid_mask || valid_mask[far_idx] != 0);
        const float* k_far   = k_block + static_cast<size_t>(far_idx) * hd;
        for (size_t d = 0; d < hd; ++d) axis[d] = (far_valid ? k_far[d] : 0.0f) - mu[d];

        int counts[2] = {0, 0};
        for (int i = 0; i < n; ++i) {
            const bool is_valid = (!valid_mask || valid_mask[i] != 0);
            const float* ki = k_block + static_cast<size_t>(i) * hd;
            const float* vi = v_block + static_cast<size_t>(i) * hd;
            std::array<float, kWave32Size> dot_lanes{};
            for (size_t d = 0; d < hd; ++d) {
                dot_lanes[d & 31u] += ((is_valid ? ki[d] : 0.0f) - mu[d]) * axis[d];
            }
            const int cluster = (wave32_host_butterfly_sum(dot_lanes, kWave32FullMask)[0] >= 0.0f) ? 1 : 0;
            ++counts[cluster];
            auto& atom = out.atoms[static_cast<size_t>(cluster)];
            for (size_t d = 0; d < hd; ++d) {
                atom.k[d] += is_valid ? ki[d] : 0.0f;
                atom.v[d] += is_valid ? vi[d] : 0.0f;
            }
        }

        for (int a = 0; a < kPhotonAtomsPerBlock; ++a) {
            auto& atom = out.atoms[static_cast<size_t>(a)];
            atom.count = counts[a];
            if (counts[a] > 0) {
                const float inv_c = 1.0f / static_cast<float>(counts[a]);
                for (size_t d = 0; d < hd; ++d) {
                    float kv = atom.k[d] * inv_c;
                    float vv = atom.v[d] * inv_c;
                    if (fp16_atoms_) {
                        kv = f16_bits_to_f32(f32_to_f16_bits(kv));
                        vv = f16_bits_to_f32(f32_to_f16_bits(vv));
                    }
                    atom.k[d] = kv;
                    atom.v[d] = vv;
                }
                atom.log_weight = std::log(static_cast<float>(counts[a]));
            }
        }
        return out;
    }

    int sync_blocks(const float* k_seq, const float* v_seq, int n_kv) {
        if (!k_seq || !v_seq || n_kv <= 0 || n_kv_heads_ <= 0 || head_dim_ <= 0) return 0;
        const int target = std::min(n_kv / kPhotonBlockTokens, max_blocks_);
        if (target < built_blocks_) {
            built_blocks_ = std::max(0, target - 1);
            blocks_.resize(static_cast<size_t>(built_blocks_) * static_cast<size_t>(n_kv_heads_));
        }
        if (target == built_blocks_) return 0;

        const size_t hd = static_cast<size_t>(head_dim_), hkv = static_cast<size_t>(n_kv_heads_);
        blocks_.resize(static_cast<size_t>(target) * hkv);
        std::vector<float> k_buf(static_cast<size_t>(kPhotonBlockTokens) * hd);
        std::vector<float> v_buf(static_cast<size_t>(kPhotonBlockTokens) * hd);

        int newly_built = 0;
        for (int blk = built_blocks_; blk < target; ++blk) {
            const int c0 = blk * kPhotonBlockTokens;
            for (int kh = 0; kh < n_kv_heads_; ++kh) {
                for (int i = 0; i < kPhotonBlockTokens; ++i) {
                    const size_t src = (static_cast<size_t>(c0 + i) * hkv + static_cast<size_t>(kh)) * hd;
                    const size_t dst = static_cast<size_t>(i) * hd;
                    std::copy_n(k_seq + src, hd, k_buf.data() + dst);
                    std::copy_n(v_seq + src, hd, v_buf.data() + dst);
                }
                blocks_[static_cast<size_t>(blk) * hkv + static_cast<size_t>(kh)] =
                    build_block_atoms_wave32(k_buf.data(), v_buf.data(), kPhotonBlockTokens);
            }
            ++newly_built;
        }
        built_blocks_ = target;
        return newly_built;
    }

    std::vector<strata::core::QsaLsePartial> accumulate_residual_splits(
            const float* q, int kv_head, int n_kv, const int32_t* selected_ids, int width,
            float scale, const QsaPhotonHipConfig& cfg) const {
        const int n_splits = (cfg.splits > 0) ? cfg.splits : kPhotonSplits;
        std::vector<strata::core::QsaLsePartial> partials;
        partials.reserve(static_cast<size_t>(n_splits));
        for (int s = 0; s < n_splits; ++s) {
            partials.push_back(strata::core::QsaLsePartial::empty(head_dim_));
        }

        const int n_pblks = std::min(n_kv / kPhotonBlockTokens, built_blocks_);
        if (!cfg.enabled || !q || kv_head < 0 || kv_head >= n_kv_heads_ ||
            head_dim_ <= 0 || n_pblks <= 0 || n_kv <= width) {
            return partials;
        }

        std::vector<uint32_t> covered(static_cast<size_t>(n_pblks), 0u);
        if (selected_ids && width > 0) {
            for (int i = 0; i < width; ++i) {
                const int blk = selected_ids[i] >= 0 ? (selected_ids[i] / kPhotonBlockTokens) : n_pblks;
                if (blk < n_pblks) ++covered[static_cast<size_t>(blk)];
            }
        }

        const float  log_alpha = std::log((std::isfinite(cfg.alpha) && cfg.alpha > 0.0f) ? cfg.alpha : strata::core::kQsaPhotonDefaultAlpha);
        const size_t hd        = static_cast<size_t>(head_dim_);
        const size_t hkv       = static_cast<size_t>(n_kv_heads_);

        for (int sp = 0; sp < n_splits; ++sp) {
            auto& out = partials[static_cast<size_t>(sp)];
            for (int blk = sp; blk < n_pblks; blk += n_splits) {
                const int rem = kPhotonBlockTokens - static_cast<int>(covered[static_cast<size_t>(blk)]);
                if (rem <= 0) continue;

                const float log_adj = log_alpha +
                    (rem < kPhotonBlockTokens
                         ? std::log(static_cast<float>(rem) / static_cast<float>(kPhotonBlockTokens))
                         : 0.0f);
                const auto& blk_atoms = blocks_[static_cast<size_t>(blk) * hkv + static_cast<size_t>(kv_head)];

                for (const auto& atom : blk_atoms.atoms) {
                    const float lw = atom.log_weight + log_adj;
                    if (lw <= strata::core::kQsaPhotonDeadLogWeight) continue;

                    const float score = wave32_host_dot_f32(q, atom.k.data(), head_dim_) * scale + lw;
                    if (!std::isfinite(score)) continue;
                    const float m_new = std::max(out.m, score);
                    const float e_old = (out.m == -FLT_MAX) ? 0.0f : std::exp(out.m - m_new);
                    const float e_new = std::exp(score - m_new);
                    out.l             = out.l * e_old + e_new;
                    for (size_t d = 0; d < hd; ++d) out.acc[d] = out.acc[d] * e_old + e_new * atom.v[d];
                    out.m = m_new;
                }
            }
        }
        return partials;
    }

    static std::vector<float> merge_qsa_and_photon_splits_wave32(
            const std::vector<strata::core::QsaLsePartial>& qsa_chunks,
            const std::vector<strata::core::QsaLsePartial>& photon_splits,
            int head_dim) {
        const size_t hd = static_cast<size_t>(head_dim > 0 ? head_dim : 0);
        std::vector<float> out(hd, 0.0f);
        if (hd == 0) return out;

        if (std::all_of(photon_splits.begin(), photon_splits.end(),
                        [](const auto& p) { return p.is_empty(); })) {
            return strata::core::merge_qsa_and_photon_lse(
                qsa_chunks, strata::core::QsaLsePartial::empty(head_dim), head_dim);
        }

        auto for_each_part = [&](auto&& fn) {
            int idx = 0;
            for (const auto& c : qsa_chunks) fn(c, idx++);
            for (const auto& p : photon_splits) fn(p, idx++);
        };

        std::array<float, kWave32Size> m_lanes{};
        m_lanes.fill(-FLT_MAX);
        for_each_part([&](const auto& part, int idx) {
            if (!part.is_empty()) {
                auto& lane = m_lanes[static_cast<size_t>(idx & 31)];
                lane = std::max(lane, part.m);
            }
        });
        const float M = wave32_host_butterfly_max(m_lanes, kWave32FullMask)[0];
        if (M == -FLT_MAX) return out;

        std::array<float, kWave32Size> l_lanes{};
        for_each_part([&](const auto& part, int idx) {
            if (!part.is_empty() && part.acc.size() >= hd) {
                const float w = std::exp(part.m - M);
                l_lanes[static_cast<size_t>(idx & 31)] += part.l * w;
                for (size_t d = 0; d < hd; ++d) out[d] += part.acc[d] * w;
            }
        });
        const float L = wave32_host_butterfly_sum(l_lanes, kWave32FullMask)[0];
        if (L > 0.0f && std::isfinite(L)) {
            const float inv_l = 1.0f / L;
            for (size_t d = 0; d < hd; ++d) out[d] *= inv_l;
        }
        return out;
    }

private:
    int  n_kv_heads_   = 0;
    int  head_dim_     = 0;
    int  max_blocks_   = kPhotonMaxBlocks256k;
    bool fp16_atoms_   = false;
    int  built_blocks_ = 0;
    std::vector<strata::core::HopfieldBlockAtoms> blocks_;
};

// ---------------------------------------------------------------------------
// 8. Native ROCm HIP Wave32 Device Kernels (#if defined(__HIPCC__))
// ---------------------------------------------------------------------------

#if defined(__HIPCC__)

static __global__ __launch_bounds__(kPhotonWorkgroupThreads, 2) void qsa_photon_sync_atoms_wave32_kernel(
        const __half* __restrict__ k_seq,
        const __half* __restrict__ v_seq,
        __half*       __restrict__ atom_k,
        __half*       __restrict__ atom_v,
        float*        __restrict__ atom_lw,
        int first_blk,
        int n_kv_heads,
        int head_dim) {
    if (head_dim <= 0 || head_dim > kPhotonHeadDim || n_kv_heads <= 0) return;

    constexpr uint32_t kHdPad   = lds_padded_stride(static_cast<uint32_t>(kPhotonHeadDim));
    constexpr uint32_t kBlkPad  = lds_padded_stride(static_cast<uint32_t>(kPhotonBlockTokens));
    constexpr uint32_t kWavePad = lds_padded_stride(static_cast<uint32_t>(kWave32Size));

    __shared__ float s_mu[kHdPad];
    __shared__ float s_axis[kHdPad];
    __shared__ float s_d2[kBlkPad];
    __shared__ int   s_cluster[kBlkPad];
    __shared__ float s_wave_scratch[kPhotonWorkgroupWaves][kWavePad];

    const int blk  = first_blk + static_cast<int>(blockIdx.x);
    const int kh   = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int c0   = blk * kPhotonBlockTokens;

    auto kv_off = [&](int tok) -> size_t {
        return (static_cast<size_t>(c0 + tok) * static_cast<size_t>(n_kv_heads) +
                static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
    };

    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        float acc = 0.0f;
        for (int i = 0; i < kPhotonBlockTokens; ++i) acc += __half2float(k_seq[kv_off(i) + static_cast<size_t>(d)]);
        s_mu[d] = acc * (1.0f / static_cast<float>(kPhotonBlockTokens));
    }
    wgp_lds_barrier();

    for (int i = wid; i < kPhotonBlockTokens; i += kPhotonWorkgroupWaves) {
        const size_t base = kv_off(i);
        float d2 = 0.0f;
        for (int d = lane; d < head_dim; d += kWave32Size) {
            const float diff = __half2float(k_seq[base + static_cast<size_t>(d)]) - s_mu[d];
            d2 += diff * diff;
        }
        d2 = wave32_butterfly_sum_f32(d2, kWave32FullMask);
        if (lane == 0) s_d2[i] = d2;
    }
    wgp_lds_barrier();

    if (wid == 0) {
        const float v0 = s_d2[lane], v1 = s_d2[lane + 32];
        const auto best = wave32_butterfly_argmax_f32((v1 > v0) ? v1 : v0, (v1 > v0) ? (lane + 32) : lane, kWave32FullMask);
        if (lane == 0) s_wave_scratch[0][0] = __int_as_float(best.idx);
    }
    wgp_lds_barrier();

    const size_t far_base = kv_off(__float_as_int(s_wave_scratch[0][0]));
    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        s_axis[d] = __half2float(k_seq[far_base + static_cast<size_t>(d)]) - s_mu[d];
    }
    wgp_lds_barrier();

    for (int i = wid; i < kPhotonBlockTokens; i += kPhotonWorkgroupWaves) {
        const size_t base = kv_off(i);
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += kWave32Size) {
            dot += (__half2float(k_seq[base + static_cast<size_t>(d)]) - s_mu[d]) * s_axis[d];
        }
        dot = wave32_butterfly_sum_f32(dot, kWave32FullMask);
        if (lane == 0) s_cluster[i] = (dot >= 0.0f) ? 1 : 0;
    }
    wgp_lds_barrier();

    int cnt0 = 0, cnt1 = 0;
    for (int i = 0; i < kPhotonBlockTokens; ++i) (s_cluster[i] == 1 ? cnt1 : cnt0)++;

    const size_t a_base = (static_cast<size_t>(blk) * static_cast<size_t>(n_kv_heads) +
                           static_cast<size_t>(kh)) * static_cast<size_t>(kPhotonAtomsPerBlock);
    const float inv0 = (cnt0 > 0) ? (1.0f / static_cast<float>(cnt0)) : 0.0f;
    const float inv1 = (cnt1 > 0) ? (1.0f / static_cast<float>(cnt1)) : 0.0f;

    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
        for (int i = 0; i < kPhotonBlockTokens; ++i) {
            const size_t off = kv_off(i) + static_cast<size_t>(d);
            const float kv = __half2float(k_seq[off]), vv = __half2float(v_seq[off]);
            if (s_cluster[i] == 1) { k1 += kv; v1 += vv; } else { k0 += kv; v0 += vv; }
        }
        atom_k[(a_base + 0u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(k0 * inv0);
        atom_v[(a_base + 0u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(v0 * inv0);
        atom_k[(a_base + 1u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(k1 * inv1);
        atom_v[(a_base + 1u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(v1 * inv1);
        if (d == 0) {
            atom_lw[a_base + 0u] = (cnt0 > 0) ? logf(static_cast<float>(cnt0)) : strata::core::kQsaPhotonEmptyLogWeight;
            atom_lw[a_base + 1u] = (cnt1 > 0) ? logf(static_cast<float>(cnt1)) : strata::core::kQsaPhotonEmptyLogWeight;
        }
    }
}

static __global__ __launch_bounds__(kPhotonWorkgroupThreads, 2) void qsa_photon_atom_chunks_wave32_kernel(
        const float*   __restrict__ q_all,
        const __half*  __restrict__ atom_k,
        const __half*  __restrict__ atom_v,
        const float*   __restrict__ atom_lw,
        const int32_t* __restrict__ selected_ids,
        float*         __restrict__ out_acc,
        float*         __restrict__ out_m,
        float*         __restrict__ out_l,
        int n_kv_heads,
        int gqa_group,
        int head_dim,
        int n_pblks,
        int width,
        int splits,
        float scale,
        float log_alpha) {
    if (gqa_group <= 0 || gqa_group > kPhotonGqaGroup || head_dim <= 0 || head_dim > kPhotonHeadDim ||
        n_kv_heads <= 0 || splits <= 0) {
        return;
    }
    if (n_pblks > kPhotonMaxBlocks256k) n_pblks = kPhotonMaxBlocks256k;

    constexpr uint32_t kHdPad = lds_padded_stride(static_cast<uint32_t>(kPhotonHeadDim));
    __shared__ float    s_q[kPhotonGqaGroup][kHdPad];
    __shared__ uint32_t s_covered[kPhotonMaxBlocks256k];

    const int sp   = static_cast<int>(blockIdx.x);
    const int kh   = static_cast<int>(blockIdx.y);
    const int qi   = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    for (int g = 0; g < gqa_group; ++g) {
        const size_t q_base = (static_cast<size_t>(qi) * static_cast<size_t>(n_kv_heads * gqa_group) +
                               static_cast<size_t>(kh * gqa_group + g)) * static_cast<size_t>(head_dim);
        for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
            s_q[g][d] = q_all[q_base + static_cast<size_t>(d)];
        }
    }
    for (int b = tid; b < n_pblks; b += kPhotonWorkgroupThreads) s_covered[b] = 0u;
    wgp_lds_barrier();

    const int32_t* ids_row = selected_ids + static_cast<size_t>(qi) * static_cast<size_t>(width);
    for (int i = tid; i < width; i += kPhotonWorkgroupThreads) {
        const int32_t cell = ids_row[i];
        if (cell >= 0 && cell / kPhotonBlockTokens < n_pblks) {
            atomicAdd(&s_covered[cell / kPhotonBlockTokens], 1u);
        }
    }
    wgp_lds_barrier();

    constexpr int kRegElems = kPhotonHeadDim / kWave32Size;
    for (int g = wid; g < gqa_group; g += kPhotonWorkgroupWaves) {
        float acc_reg[kRegElems] = {};
        float m_cur = -FLT_MAX, l_cur = 0.0f;

        for (int blk = sp; blk < n_pblks; blk += splits) {
            const int rem = kPhotonBlockTokens - static_cast<int>(s_covered[blk]);
            if (rem <= 0) continue;

            const float log_adj = log_alpha +
                (rem < kPhotonBlockTokens ? logf(static_cast<float>(rem) / static_cast<float>(kPhotonBlockTokens)) : 0.0f);
            const size_t a_base = (static_cast<size_t>(blk) * static_cast<size_t>(n_kv_heads) +
                                   static_cast<size_t>(kh)) * static_cast<size_t>(kPhotonAtomsPerBlock);

            for (int a = 0; a < kPhotonAtomsPerBlock; ++a) {
                const float lw = atom_lw[a_base + static_cast<size_t>(a)] + log_adj;
                if (lw <= strata::core::kQsaPhotonDeadLogWeight) continue;

                const size_t kv_off = (a_base + static_cast<size_t>(a)) * static_cast<size_t>(head_dim);
                float dot = 0.0f;
                for (int r = 0; r < kRegElems; ++r) {
                    const int d = lane + r * kWave32Size;
                    if (d < head_dim) dot += s_q[g][d] * __half2float(atom_k[kv_off + static_cast<size_t>(d)]);
                }
                const float score = wave32_butterfly_sum_f32(dot, kWave32FullMask) * scale + lw;
                if (!isfinite(score)) continue;
                const float m_new = fmaxf(m_cur, score);
                const float e_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
                const float e_new = expf(score - m_new);
                l_cur = l_cur * e_old + e_new;
                for (int r = 0; r < kRegElems; ++r) {
                    const int d = lane + r * kWave32Size;
                    if (d < head_dim) acc_reg[r] = acc_reg[r] * e_old + e_new * __half2float(atom_v[kv_off + static_cast<size_t>(d)]);
                }
                m_cur = m_new;
            }
        }

        const size_t ml_idx = (((static_cast<size_t>(qi) * static_cast<size_t>(n_kv_heads) +
                                 static_cast<size_t>(kh)) * static_cast<size_t>(gqa_group) +
                                static_cast<size_t>(g)) * static_cast<size_t>(splits) +
                               static_cast<size_t>(sp));
        if (lane == 0) { out_m[ml_idx] = m_cur; out_l[ml_idx] = l_cur; }
        float* dst_acc = out_acc + ml_idx * static_cast<size_t>(head_dim);
        for (int r = 0; r < kRegElems; ++r) {
            const int d = lane + r * kWave32Size;
            if (d < head_dim) dst_acc[d] = acc_reg[r];
        }
    }
}

static __global__ __launch_bounds__(kPhotonWorkgroupThreads, 2) void qsa_photon_merge_wave32_kernel(
        const float* __restrict__ qsa_acc,
        const float* __restrict__ qsa_m,
        const float* __restrict__ qsa_l,
        int n_qsa_chunks,
        const float* __restrict__ photon_acc,
        const float* __restrict__ photon_m,
        const float* __restrict__ photon_l,
        int n_photon_splits,
        float* __restrict__ out,
        int n_q_heads,
        int head_dim,
        long long qsa_scratch_stride = 0,
        int gqa_group = 0) {
    constexpr uint32_t kWavePad = lds_padded_stride(static_cast<uint32_t>(kWave32Size));
    __shared__ float s_wave_m[kWavePad];
    __shared__ float s_wave_l[kWavePad];

    const int qh   = static_cast<int>(blockIdx.x);
    const int qi   = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const size_t head_idx = static_cast<size_t>(qi) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh);
    const int total_parts = n_qsa_chunks + n_photon_splits;
    const size_t q_off    = static_cast<size_t>(qi) * static_cast<size_t>(qsa_scratch_stride);
    const float* qsa_acc_q = (gqa_group > 0) ? (qsa_acc + q_off) : qsa_acc;
    const float* qsa_m_q   = (gqa_group > 0) ? (qsa_m   + q_off) : qsa_m;
    const float* qsa_l_q   = (gqa_group > 0) ? (qsa_l   + q_off) : qsa_l;
    const int kvh = (gqa_group > 0) ? (qh / gqa_group) : 0;
    const int hl  = (gqa_group > 0) ? (qh % gqa_group) : 0;

    auto qsa_slot_idx = [&](int p) -> size_t {
        if (gqa_group > 0) {
            return (static_cast<size_t>(kvh) * static_cast<size_t>(n_qsa_chunks) + static_cast<size_t>(p)) *
                       static_cast<size_t>(gqa_group) + static_cast<size_t>(hl);
        }
        return head_idx * static_cast<size_t>(n_qsa_chunks) + static_cast<size_t>(p);
    };
    auto part_ml = [&](int p, float& pm, float& pl) {
        if (p < n_qsa_chunks) {
            const size_t idx = qsa_slot_idx(p);
            pm = qsa_m_q[idx];
            pl = qsa_l_q[idx];
        } else {
            const size_t idx = head_idx * static_cast<size_t>(n_photon_splits) + static_cast<size_t>(p - n_qsa_chunks);
            pm = photon_m[idx];
            pl = photon_l[idx];
        }
    };

    float local_m = -FLT_MAX;
    for (int p = tid; p < total_parts; p += kPhotonWorkgroupThreads) {
        float pm = 0.0f, pl = 0.0f;
        part_ml(p, pm, pl);
        if (pl > 0.0f && isfinite(pm) && pm > local_m) local_m = pm;
    }
    local_m = wave32_butterfly_max_f32(local_m, kWave32FullMask);
    if (lane == 0) s_wave_m[wid] = local_m;
    wgp_lds_barrier();

    float M = -FLT_MAX;
    for (int w = 0; w < kPhotonWorkgroupWaves; ++w) M = fmaxf(M, s_wave_m[w]);
    if (M == -FLT_MAX || !isfinite(M)) {
        for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
            out[head_idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = 0.0f;
        }
        return;
    }

    float local_l = 0.0f;
    for (int p = tid; p < total_parts; p += kPhotonWorkgroupThreads) {
        float pm = 0.0f, pl = 0.0f;
        part_ml(p, pm, pl);
        if (pl > 0.0f && pm != -FLT_MAX && isfinite(pm)) local_l += pl * expf(pm - M);
    }
    local_l = wave32_butterfly_sum_f32(local_l, kWave32FullMask);
    if (lane == 0) s_wave_l[wid] = local_l;
    wgp_lds_barrier();

    float L = 0.0f;
    for (int w = 0; w < kPhotonWorkgroupWaves; ++w) L += s_wave_l[w];
    const float inv_l = (L > 0.0f && isfinite(L)) ? (1.0f / L) : 0.0f;

    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        float acc = 0.0f;
        for (int p = 0; p < n_qsa_chunks; ++p) {
            const size_t idx = qsa_slot_idx(p);
            const float pl = qsa_l_q[idx], pm = qsa_m_q[idx];
            if (pl > 0.0f && pm != -FLT_MAX && isfinite(pm)) {
                acc += qsa_acc_q[idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] * expf(pm - M);
            }
        }
        for (int p = 0; p < n_photon_splits; ++p) {
            const size_t idx = head_idx * static_cast<size_t>(n_photon_splits) + static_cast<size_t>(p);
            const float pl = photon_l[idx], pm = photon_m[idx];
            if (pl > 0.0f && pm != -FLT_MAX && isfinite(pm)) {
                acc += photon_acc[idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] * expf(pm - M);
            }
        }
        out[head_idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = acc * inv_l;
    }
}

#endif  // defined(__HIPCC__)

}  // namespace strata::kernels::photon_hip

#endif  // STRATA_KERNELS_QSA_PHOTON_HIP_WAVE32_HPP
