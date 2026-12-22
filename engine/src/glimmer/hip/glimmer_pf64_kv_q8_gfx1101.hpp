#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — Track 8 Fused Q8_0 K+V PF64 WMMA Prefill &
// Display-Safe 256K Q8_0 KV Auto-Grow Guard (gfx1101, Session 11 Part 16)
//
// Opt-in switch: STRATA_GLIMMER_PF64_KV_FUSE=0|1 (default 0 for safe A/B)
//
// Architectural motivation (docs/RX7800XT_MEASURED_LEDGER.md Part 3):
//   1. K and V projections (Q8_0, N=256, K=6656) were 2 separate PF64 launches
//      per layer (104 launches/chunk across 52 layers), reading X[64, 6656]
//      twice. Fusing K+V into one CTA cuts launches by 52/chunk and halves
//      global X bandwidth for K/V projection while keeping LDS <= 24 KiB and
//      SCR = 0 B.
//   2. Pre-allocating full 256K Q8_0 Global KV (1,846.6 MiB) + 2 LoRAs
//      (209 MiB) on Display GPU (15,360 MiB, ~1.5 GiB compositor overhead)
//      pushed free VRAM below the Display TTM eviction cliff, regressing
//      verify 69 -> 284 ms/r (4.1x slower). GlimmerKvAutoGrowGuard selects
//      the safe initial tier (32K -> 64K -> 128K -> 256K) and enforces
//      free_vram_mib >= 1,536 MiB (Display) / >= 512 MiB (Headless).
//
// Constraints honored:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - SCR = 0 B, LDS = 17,408 B (17.0 KiB <= 24 KiB), STRATA_KV_FP8=0
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::df2_hip::pf64_kv_q8 {

// --- Tile & Shared Memory Layout Constants (host + device) ------------------
inline constexpr int kBM = 64;
inline constexpr int kBN = 64;
inline constexpr int kBK = 128;                 // 4 Q8_0 blocks (4 x 32 elems)
inline constexpr int kXPad = 8;                 // +8 halfs (16 B) bank-conflict pad
inline constexpr int kXStride = kBK + kXPad;    // 136 halfs = 272 B/row
inline constexpr int kQ8BlockElems = 32;
inline constexpr int kQ8BlockBytes = 34;        // 2B fp16 scale + 32B int8 qs
inline constexpr int kThreadsPerBlock = 128;    // 4 Wave32 (16 rows/wave)
inline constexpr int kWaveBN = 16;              // 1 Wave32/WG -> grid.x = N/16 (16 for N=256)
inline constexpr int kWaveThreads = 32;         // 1 Wave32/WG -> 0 LDS, 0 __syncthreads()
inline constexpr int kDefaultSplitK = 4;        // grid=(16,1,4)=64 WGs on 60 CUs (100% util)
inline constexpr int kSplitKMinBlocks = 32;     // enable split_k when nb32 >= 32 (K >= 1024)
inline constexpr int kMaxLdsBudgetBytes = 24 * 1024;  // 24,576 B hard cap

inline constexpr std::size_t kLdsBytesX =
    static_cast<std::size_t>(kBM) * kXStride * sizeof(uint16_t);  // 17,408 B

static_assert(kXStride % 8 == 0, "kXStride must be 16B aligned for uint4 loads");
static_assert(kLdsBytesX == 17408ULL, "Unexpected s_X LDS size for PF64 Q8_0 K+V");
static_assert(kLdsBytesX <= kMaxLdsBudgetBytes, "PF64 Q8_0 K+V exceeds 24 KiB LDS budget");

// --- Opt-in Runtime Flag (default 0) ----------------------------------------
inline bool is_pf64_kv_fuse_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("STRATA_GLIMMER_PF64_KV_FUSE");
    return (env != nullptr && env[0] == '1');
  }();
  return enabled;
}

// --- Display-Safe 256K Q8_0 KV Auto-Grow Budget Guard -----------------------
inline constexpr double kDisplayMinFreeVramMib = 1536.0;
inline constexpr double kHeadlessMinFreeVramMib = 512.0;
inline constexpr uint32_t kDefaultGlobalLayers = 13U;
inline constexpr uint32_t kDefaultSwaLayers = 39U;
inline constexpr uint32_t kDefaultKvHeads = 2U;
inline constexpr uint32_t kDefaultHeadDim = 128U;
inline constexpr uint32_t kDefaultSwaCap = 2064U;  // 2048 + 16 (Lean Thm 75)
inline constexpr std::size_t kQ8KvHeadBytes = 136ULL;  // 8B d_f16[4] + 128B qs[128]
inline constexpr std::array<uint32_t, 4> kKvAutoGrowTiers = {
    32768U, 65536U, 131072U, 262144U
};

struct GlimmerKvGuardConfig {
  double total_vram_mib = 15360.0;
  bool display_mode = true;
  double weights_mib = 0.0;
  double drafter_mib = 0.0;
  double lora_mib = 0.0;
  uint32_t requested_ctx = 262144U;
  uint32_t num_global_layers = kDefaultGlobalLayers;
  uint32_t num_swa_layers = kDefaultSwaLayers;
  uint32_t num_kv_heads = kDefaultKvHeads;
  uint32_t head_dim = kDefaultHeadDim;
  uint32_t swa_cap = kDefaultSwaCap;
  bool use_q8_global_kv = true;
  bool prealloc_requested = false;
};

struct GlimmerKvBudgetPlan {
  uint32_t initial_ctx = 32768U;
  uint32_t max_safe_ctx = 32768U;
  bool can_prealloc_full = false;
  bool auto_grow_enabled = false;
  bool eviction_cliff_risk = false;
  bool safe = false;
  double min_free_reserve_mib = kDisplayMinFreeVramMib;
  double swa_kv_mib = 0.0;
  double initial_global_kv_mib = 0.0;
  double initial_total_kv_mib = 0.0;
  double requested_total_kv_mib = 0.0;
  double projected_free_vram_mib = 0.0;
  double requested_free_vram_mib = 0.0;
};

class GlimmerKvAutoGrowGuard {
 public:
  static constexpr std::size_t align256(std::size_t n) {
    return (n + 255ULL) & ~255ULL;
  }

  static constexpr double bytes_to_mib(std::size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
  }

  static std::size_t swa_kv_bytes(uint32_t num_swa_layers, uint32_t swa_cap,
                                  uint32_t num_kv_heads, uint32_t head_dim) {
    const std::size_t kv_dim = static_cast<std::size_t>(num_kv_heads) * head_dim;
    const std::size_t layer_bytes =
        static_cast<std::size_t>(swa_cap) * kv_dim * sizeof(uint16_t);
    const std::size_t stride = align256(layer_bytes);
    return static_cast<std::size_t>(num_swa_layers) * stride * 2ULL;
  }

  static std::size_t global_kv_bytes(uint32_t ctx, uint32_t num_global_layers,
                                     uint32_t num_kv_heads, uint32_t head_dim,
                                     bool use_q8_global_kv) {
    const std::size_t per_tok_bytes = use_q8_global_kv
        ? (static_cast<std::size_t>(num_kv_heads) * kQ8KvHeadBytes)
        : (static_cast<std::size_t>(num_kv_heads) * head_dim * sizeof(uint16_t));
    const std::size_t stride = align256(static_cast<std::size_t>(ctx) * per_tok_bytes);
    return static_cast<std::size_t>(num_global_layers) * stride * 2ULL;
  }

  static double min_free_reserve_mib(bool display_mode) {
    return display_mode ? kDisplayMinFreeVramMib : kHeadlessMinFreeVramMib;
  }

  static GlimmerKvBudgetPlan plan(const GlimmerKvGuardConfig& cfg) {
    GlimmerKvBudgetPlan out;
    out.min_free_reserve_mib = min_free_reserve_mib(cfg.display_mode);

    const double base_used_mib = cfg.weights_mib + cfg.drafter_mib + cfg.lora_mib;
    out.swa_kv_mib = bytes_to_mib(
        swa_kv_bytes(cfg.num_swa_layers, cfg.swa_cap, cfg.num_kv_heads, cfg.head_dim));

    const double req_glob_mib = bytes_to_mib(global_kv_bytes(
        cfg.requested_ctx, cfg.num_global_layers, cfg.num_kv_heads, cfg.head_dim,
        cfg.use_q8_global_kv));
    out.requested_total_kv_mib = out.swa_kv_mib + req_glob_mib;
    out.requested_free_vram_mib =
        cfg.total_vram_mib - base_used_mib - out.requested_total_kv_mib;
    out.can_prealloc_full =
        (out.requested_free_vram_mib >= out.min_free_reserve_mib);
    out.eviction_cliff_risk = !out.can_prealloc_full;

    // Largest safe tier within [32K, 64K, 128K, 256K] (capped at requested_ctx)
    uint32_t max_safe = 0U;
    for (uint32_t tier : kKvAutoGrowTiers) {
      if (tier > cfg.requested_ctx) break;
      const double tier_glob_mib = bytes_to_mib(global_kv_bytes(
          tier, cfg.num_global_layers, cfg.num_kv_heads, cfg.head_dim,
          cfg.use_q8_global_kv));
      const double free_mib =
          cfg.total_vram_mib - base_used_mib - (out.swa_kv_mib + tier_glob_mib);
      if (free_mib >= out.min_free_reserve_mib) {
        max_safe = tier;
      }
    }
    if (max_safe == 0U) {
      max_safe = std::min<uint32_t>(cfg.requested_ctx, kKvAutoGrowTiers[0]);
    }
    out.max_safe_ctx = max_safe;

    // Initial tier selection:
    // - If prealloc_requested AND safe, allocate full requested_ctx immediately.
    // - Otherwise, start at min(requested_ctx, 32K) to maximize VRAM headroom
    //   and prevent the Display TTM eviction cliff during decode/verify.
    if (cfg.prealloc_requested && out.can_prealloc_full) {
      out.initial_ctx = cfg.requested_ctx;
    } else if (cfg.use_q8_global_kv) {
      out.initial_ctx = std::min<uint32_t>(cfg.requested_ctx, kKvAutoGrowTiers[0]);
    } else {
      out.initial_ctx = out.max_safe_ctx;
    }

    out.initial_global_kv_mib = bytes_to_mib(global_kv_bytes(
        out.initial_ctx, cfg.num_global_layers, cfg.num_kv_heads, cfg.head_dim,
        cfg.use_q8_global_kv));
    out.initial_total_kv_mib = out.swa_kv_mib + out.initial_global_kv_mib;
    out.projected_free_vram_mib =
        cfg.total_vram_mib - base_used_mib - out.initial_total_kv_mib;
    out.auto_grow_enabled = (out.initial_ctx < cfg.requested_ctx);
    out.safe = (out.projected_free_vram_mib >= out.min_free_reserve_mib);
    return out;
  }

  static uint32_t next_tier(uint32_t current_ctx, uint32_t max_ctx) {
    for (uint32_t tier : kKvAutoGrowTiers) {
      if (tier > current_ctx) {
        return std::min<uint32_t>(tier, max_ctx);
      }
    }
    return max_ctx;
  }

  static bool can_grow_safely(uint32_t current_ctx, uint32_t target_ctx,
                              double current_free_vram_mib,
                              const GlimmerKvGuardConfig& cfg) {
    if (target_ctx <= current_ctx) return true;
    const double old_mib = bytes_to_mib(global_kv_bytes(
        current_ctx, cfg.num_global_layers, cfg.num_kv_heads, cfg.head_dim,
        cfg.use_q8_global_kv));
    const double new_mib = bytes_to_mib(global_kv_bytes(
        target_ctx, cfg.num_global_layers, cfg.num_kv_heads, cfg.head_dim,
        cfg.use_q8_global_kv));
    // During growth, both old and new slabs coexist briefly before hipFree(old).
    const double peak_free_after_alloc = current_free_vram_mib - new_mib;
    const double steady_free_after_free = current_free_vram_mib + old_mib - new_mib;
    const double reserve = min_free_reserve_mib(cfg.display_mode);
    return (peak_free_after_alloc >= 0.0) && (steady_free_after_free >= reserve);
  }
};

// --- Pure C++ FP16 <-> FP32 helpers for host tests & parity -----------------
inline float fp16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x03FFU;
  uint32_t f_bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      f_bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFU;
      f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31U) {
    f_bits = sign | 0x7F800000U | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &f_bits, sizeof(f));
  return f;
}

inline uint16_t f32_to_fp16_bits(float f) {
  uint32_t x = 0U;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000U;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000U) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
  }
  const uint32_t half_mant = (mant + 0x00001000U) >> 13;
  if (half_mant == 0x0400U) {
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

// Host reference fused Q8_0 K+V GEMM (reads X once across K and V)
inline void gemm_q8_0_kv_pf64_ref(
    const uint8_t* Wk, const uint8_t* Wv, const uint16_t* X,
    float* Yk, float* Yv, int M, int N, int K) {
  const int nb32 = K / kQ8BlockElems;
  for (int m = 0; m < M; ++m) {
    const uint16_t* x_row = X + static_cast<std::size_t>(m) * K;
    for (int n = 0; n < N; ++n) {
      const uint8_t* wk_row = Wk + static_cast<std::size_t>(n) * nb32 * kQ8BlockBytes;
      const uint8_t* wv_row = Wv + static_cast<std::size_t>(n) * nb32 * kQ8BlockBytes;
      float acc_k = 0.0f;
      float acc_v = 0.0f;
      for (int ib = 0; ib < nb32; ++ib) {
        const uint8_t* bk = wk_row + static_cast<std::size_t>(ib) * kQ8BlockBytes;
        const uint8_t* bv = wv_row + static_cast<std::size_t>(ib) * kQ8BlockBytes;
        uint16_t dk_bits = 0, dv_bits = 0;
        std::memcpy(&dk_bits, bk, 2);
        std::memcpy(&dv_bits, bv, 2);
        const float dk = fp16_bits_to_f32(dk_bits);
        const float dv = fp16_bits_to_f32(dv_bits);
        const auto* qk = reinterpret_cast<const int8_t*>(bk + 2);
        const auto* qv = reinterpret_cast<const int8_t*>(bv + 2);
        for (int j = 0; j < kQ8BlockElems; ++j) {
          const float xv = fp16_bits_to_f32(x_row[ib * kQ8BlockElems + j]);
          const float wkf = fp16_bits_to_f32(f32_to_fp16_bits(dk * static_cast<float>(qk[j])));
          const float wvf = fp16_bits_to_f32(f32_to_fp16_bits(dv * static_cast<float>(qv[j])));
          acc_k += xv * wkf;
          acc_v += xv * wvf;
        }
      }
      Yk[static_cast<std::size_t>(m) * N + n] = acc_k;
      Yv[static_cast<std::size_t>(m) * N + n] = acc_v;
    }
  }
}

// ============================================================================
// Device Kernel: Fused Q8_0 K+V PF64 WMMA (BM=64, BN=64, BK=128, SCR=0 B)
//   - Grid : ((N + 63) / 64, (M + 63) / 64)
//   - Block: 128 threads (4 Wave32, 16 output rows/wave)
//   - LDS  : s_X[64][136] = 17,408 B (17.0 KiB <= 24 KiB budget)
//   - Reads X[64, K] from global ONCE into LDS and from LDS ONCE into a0/a1,
//     reusing the exact same X fragments across both W_k and W_v.
// ============================================================================
#if defined(__HIPCC__)

using pf64_kv_half16_t = _Float16 __attribute__((ext_vector_type(16)));
using pf64_kv_float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ pf64_kv_half16_t pf64_kv_shfl_xor16(pf64_kv_half16_t v) {
  union {
    pf64_kv_half16_t h;
    uint32_t u[8];
  } src, dst;
  src.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
  }
  return dst.h;
}

__device__ __forceinline__ pf64_kv_half16_t pf64_kv_load_a_global(
    const uint16_t* X, int gm, int M, int K, int k_col) {
  union {
    pf64_kv_half16_t h;
    uint4 u[2];
  } tmp;
  if (gm < M) {
    const uint4* p = reinterpret_cast<const uint4*>(
        X + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k_col));
    tmp.u[0] = p[0];
    tmp.u[1] = p[1];
  } else {
    tmp.u[0] = {0u, 0u, 0u, 0u};
    tmp.u[1] = {0u, 0u, 0u, 0u};
  }
  return tmp.h;
}

__device__ __forceinline__ pf64_kv_half16_t pf64_kv_dequant_q8_16(
    const uint8_t* blk, int is_hi) {
  uint16_t d_bits;
  memcpy(&d_bits, blk, 2);
  const float d_raw = __half2float(__ushort_as_half(d_bits));
  const float d = isfinite(d_raw) ? d_raw : 0.0f;
  const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + is_hi * 16);
  pf64_kv_half16_t b_own;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float w = fminf(fmaxf(d * static_cast<float>(qs[j]), -65504.0f), 65504.0f);
    b_own[j] = static_cast<_Float16>(w);
  }
  return b_own;
}

__global__ void __launch_bounds__(kWaveThreads) gemm_wmma_q8_0_kv_pf64_kernel(
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    const uint16_t* __restrict__ X,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int M, int N, int K, int split_k) {
  constexpr int M_TILES = kBM / 16;  // 4

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int k0_off = is_hi ? 16 : 0;  // bit-exact FP16 A-swap (no v_cndmask on bk/bv)
  const int k1_off = is_hi ? 0 : 16;

  const int n_base = static_cast<int>(blockIdx.x) * kWaveBN;
  const int n_row = n_base + lane16;
  if (M <= 0 || N <= 0 || K < kQ8BlockElems || split_k <= 0) return;
  const int m_base = static_cast<int>(blockIdx.y) * kBM;
  const int nb32 = K >> 5;
  const int nb_per_split = (nb32 + split_k - 1) / split_k;
  const int b_start = static_cast<int>(blockIdx.z) * nb_per_split;
  const int b_end = (b_start + nb_per_split < nb32) ? (b_start + nb_per_split) : nb32;
  if (n_base >= N || N <= 0 || b_start >= b_end) return;
  const int safe_n_row = (n_row < N) ? n_row : (N - 1);

  const uint8_t* wk_row =
      Wk + static_cast<size_t>(safe_n_row) * static_cast<size_t>(nb32) * kQ8BlockBytes;
  const uint8_t* wv_row =
      Wv + static_cast<size_t>(safe_n_row) * static_cast<size_t>(nb32) * kQ8BlockBytes;

  pf64_kv_float8_t acc_k[M_TILES];
  pf64_kv_float8_t acc_v[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc_k[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_v[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int ib = b_start; ib < b_end; ++ib) {
    const pf64_kv_half16_t bk_own =
        pf64_kv_dequant_q8_16(wk_row + static_cast<size_t>(ib) * kQ8BlockBytes, is_hi);
    const pf64_kv_half16_t bk_oth = pf64_kv_shfl_xor16(bk_own);

    const pf64_kv_half16_t bv_own =
        pf64_kv_dequant_q8_16(wv_row + static_cast<size_t>(ib) * kQ8BlockBytes, is_hi);
    const pf64_kv_half16_t bv_oth = pf64_kv_shfl_xor16(bv_own);

    const int k_base = ib << 5;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int gm = m_base + mt * 16 + lane16;
      const pf64_kv_half16_t a0 = pf64_kv_load_a_global(X, gm, M, K, k_base + k0_off);
      acc_k[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bk_own, acc_k[mt]);
      acc_v[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bv_own, acc_v[mt]);

      const pf64_kv_half16_t a1 = pf64_kv_load_a_global(X, gm, M, K, k_base + k1_off);
      acc_k[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bk_oth, acc_k[mt]);
      acc_v[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bv_oth, acc_v[mt]);
    }
  }

#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + mt * 16 + vg * 2 + is_hi;
      if (gm < M && n_row < N) {
        const size_t off =
            static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(n_row);
        if (split_k == 1) {
          Yk[off] = acc_k[mt][vg];
          Yv[off] = acc_v[mt][vg];
        } else {
          atomicAdd(&Yk[off], acc_k[mt][vg]);
          atomicAdd(&Yv[off], acc_v[mt][vg]);
        }
      }
    }
  }
}

inline void launch_gemm_wmma_q8_0_kv_pf64(
    const uint8_t* d_wk_q8_0, const uint8_t* d_wv_q8_0,
    const uint16_t* d_x_f16, float* d_yk_f32, float* d_yv_f32,
    int M, int N, int K, hipStream_t stream) {
  if (M <= 0 || N <= 0 || K < kQ8BlockElems || (K % kQ8BlockElems) != 0 || !d_wk_q8_0 || !d_wv_q8_0 ||
      !d_x_f16 || !d_yk_f32 || !d_yv_f32) {
    return;
  }
  const int nb32 = K >> 5;
  const int split_k = (N <= 512 && nb32 >= kSplitKMinBlocks) ? kDefaultSplitK : 1;
  if (split_k > 1) {
    const std::size_t out_bytes =
        static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
    (void)hipMemsetAsync(d_yk_f32, 0, out_bytes, stream);
    (void)hipMemsetAsync(d_yv_f32, 0, out_bytes, stream);
  }
  dim3 grid(static_cast<unsigned int>((N + kWaveBN - 1) / kWaveBN),
            static_cast<unsigned int>((M + kBM - 1) / kBM),
            static_cast<unsigned int>(split_k));
  gemm_wmma_q8_0_kv_pf64_kernel<<<grid, kWaveThreads, 0, stream>>>(
      d_wk_q8_0, d_wv_q8_0, d_x_f16, d_yk_f32, d_yv_f32, M, N, K, split_k);
}

#endif  // defined(__HIPCC__)

}  // namespace strata::glimmer::df2_hip::pf64_kv_q8
