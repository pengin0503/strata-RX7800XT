#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — Track 7 Adaptive Global Q8_0 Split-K Attention &
// 2-Event Side-Stream Context Overlap Plan (gfx1101, Session 11 Part 17)
//
// Opt-in switch: STRATA_GLIMMER_GLOBAL_Q8_W3=0|1 (default 0 for safe A/B)
//
// Measured motivation (docs/RX7800XT_MEASURED_LEDGER.md Session 11 Part 3):
//   - At 32K..256K context (verify = 52.74 ms/r @ 256K 0-LoRA, 69.72 ms/r
//     @ 256K + 2 LoRAs), the 13 Q8_0 Global NoPE layers (136 B/head, 32 Q heads
//     / 2 KV heads = GQA-16) scale linearly with context length.
//     Fixed Split-K under-occupies 60 CUs at 16K..256K or over-reduces at
//     short (< 4K) context.
//   - DFlash-2 context KV injection (ctx = 0.92 ms/r) can be overlapped on a
//     pre-created side stream using two pre-allocated hipEvent_t handles
//     (ev_verify_done, ev_ctx_done) with zero dynamic allocation during
//     HIP-Graph capture/replay.
//
// Constraints honored:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - SCR = 0 B (0 B LDS shared memory in both kernels)
//   - STRATA_KV_FP8 = 0 (exact Q8_0 136 B/head: 8 B fp16[4] + 128 B int8[128])
//
// Alignment note on 136 B/head stride:
//   - 136 = 8 (fp16 scales[4]) + 128 (8 x uint4 quants) = 17 x 8 B.
//   - Because 136 is an odd multiple of 8 B, k_ptr + 8 is always 8-byte aligned;
//     for kvh == 1 (odd head index), (head_off + 8) is 16-byte aligned, while
//     for kvh == 0 (even head index), (head_off + 8) is 8-byte aligned.
//   - Both kernels load 128-bit chunks via aligned uint4 when 16B-aligned or
//     uint2 pairs otherwise (zero misaligned UB, zero extra scratch).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::df2_hip::global_q8_w3 {

// --- Model & Q8_0 Global KV Layout Constants (host + device) ----------------
inline constexpr int kNumGlobalLayers = 13;
inline constexpr int kNumQHeads = 32;
inline constexpr int kNumKvHeads = 2;
inline constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;  // 16:1
inline constexpr int kHeadDim = 128;
inline constexpr int kQ8SubBlocks = 4;        // 4 x 32 elems = 128
inline constexpr int kQ8SubBlockElems = 32;
inline constexpr int kQ8HeadScaleBytes = 8;  // 4 x uint16_t (FP16 scales)
inline constexpr int kQ8HeadQuantBytes = 128;  // 128 x int8_t = 8 x uint4 exact
inline constexpr int kQ8HeadBytes = kQ8HeadScaleBytes + kQ8HeadQuantBytes;  // 136 B
inline constexpr int kQ8Vec4Count = kQ8HeadQuantBytes / 16;                 // 8 x uint4
inline constexpr int kWave32 = 32;
inline constexpr int kScratchBytes = 0;      // SCR = 0 B invariant
inline constexpr int kKvFp8Enabled = 0;      // STRATA_KV_FP8 = 0 invariant
inline constexpr float kQ8AttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

// Supported Split-K tiers and workspace sizing
inline constexpr std::array<int, 4> kSplitTiers = {1, 4, 8, 16};
inline constexpr int kDefaultWsSplits = 4;   // matches kQ8SplitKDefaultSplits (66,560 B)
inline constexpr int kMaxAdaptiveSplits = 16;

static_assert(kNumQHeads % kNumKvHeads == 0, "GQA ratio must be integral");
static_assert(kQ8HeadQuantBytes == kQ8Vec4Count * 16, "128 B quants must be exact multiple of uint4");
static_assert(kQ8HeadBytes == 136, "Q8_0 Global KV head must be 136 B");
static_assert(kScratchBytes == 0, "SCR must remain 0 B");
static_assert(kKvFp8Enabled == 0, "STRATA_KV_FP8 must remain 0");

// --- Opt-in Runtime Flag (default 0) ----------------------------------------
inline bool is_global_q8_w3_enabled() {
  const char* env = std::getenv("STRATA_GLIMMER_GLOBAL_Q8_W3");
  if (env == nullptr || env[0] == '\0') return false;
  return env[0] == '1';
}

// --- Pre-Allocated Workspace Sizing Helpers (zero hipMalloc) ----------------
inline constexpr std::size_t q8_splitk_ml_floats(int splits) {
  return (splits > 0) ? (static_cast<std::size_t>(splits) * static_cast<std::size_t>(kNumQHeads)) : 0ULL;
}

inline constexpr std::size_t q8_splitk_o_floats(int splits) {
  return q8_splitk_ml_floats(splits) * static_cast<std::size_t>(kHeadDim);
}

inline constexpr std::size_t q8_splitk_ws_floats(int splits) {
  // Layout: [part_m (S*32)] [part_l (S*32)] [part_o (S*32*128)]
  return 2ULL * q8_splitk_ml_floats(splits) + q8_splitk_o_floats(splits);
}

inline constexpr std::size_t q8_splitk_ws_bytes(int splits) {
  return q8_splitk_ws_floats(splits) * sizeof(float);
}

inline constexpr int max_splits_for_ws_floats(std::size_t ws_floats) {
  if (ws_floats >= q8_splitk_ws_floats(16)) return 16;
  if (ws_floats >= q8_splitk_ws_floats(8)) return 8;
  if (ws_floats >= q8_splitk_ws_floats(4)) return 4;
  return 1;
}

static_assert(q8_splitk_ws_floats(4) == 16640ULL, "S=4 workspace must match existing 16,640 floats");
static_assert(q8_splitk_ws_bytes(4) == 66560ULL, "S=4 workspace must match existing 66,560 B");
static_assert(q8_splitk_ws_floats(16) == 66560ULL, "S=16 workspace must be 66,560 floats");

// --- Adaptive Split-K Selector (SK in {1, 4, 8, 16}, zero hipMalloc) --------
//   <=  2K (2048)  -> 1
//   <= 16K (16384) -> 4
//   <= 64K (65536) -> 8
//   >  64K         -> 16
// Clamped down to the largest supported tier <= max_ws_splits.
inline constexpr int adaptive_global_q8_splitk(int ctx_len, int max_ws_splits) {
  if (max_ws_splits < 4) return 1;

  int ideal = 1;
  if (ctx_len <= 2048) {
    ideal = 1;
  } else if (ctx_len <= 16384) {
    ideal = 4;
  } else if (ctx_len <= 65536) {
    ideal = 8;
  } else {
    ideal = 16;
  }

  int cap = 1;
  if (max_ws_splits >= 16) {
    cap = 16;
  } else if (max_ws_splits >= 8) {
    cap = 8;
  } else {
    cap = 4;
  }

  return (ideal < cap) ? ideal : cap;
}

// --- Deterministic 2-Event Side-Stream Context Overlap Plan -----------------
// Enforces zero data race on d_k_ring / d_v_ring while overlapping the
// 0.92 ms/r DFlash-2 context KV commit behind host detokenization/SSE flush.
enum class CtxOverlapState : uint8_t {
  IDLE = 0,
  VERIFY_RUNNING = 1,
  VERIFY_DONE_RECORDED = 2,
  CTX_OVERLAP_ACTIVE = 3,
  CTX_DONE_RECORDED = 4,
};

enum class CtxOverlapStatus : uint8_t {
  OK = 0,
  ERR_INVALID_STATE = 1,
  ERR_VERIFY_NOT_RECORDED = 2,
  ERR_CTX_NOT_RECORDED = 3,
  ERR_ALREADY_ACTIVE = 4,
  ERR_UNBOUND_HANDLES = 5,
};

struct GlimmerCtxOverlapPlan {
  CtxOverlapState state = CtxOverlapState::IDLE;
  bool verify_done_recorded = false;
  bool ctx_done_recorded = false;
  bool dynamic_alloc_used = false;
  uint64_t round_id = 0;
  uint64_t completed_overlaps = 0;
  CtxOverlapStatus last_status = CtxOverlapStatus::OK;

  // Opaque handle ids for host verification; mapped to hipStream_t/hipEvent_t on device.
  const void* stream_main = nullptr;
  const void* stream_ctx = nullptr;
  const void* ev_verify_done = nullptr;
  const void* ev_ctx_done = nullptr;

  void bind_handles(const void* main_s, const void* ctx_s,
                    const void* verify_ev, const void* ctx_ev) {
    stream_main = main_s;
    stream_ctx = ctx_s;
    ev_verify_done = verify_ev;
    ev_ctx_done = ctx_ev;
    dynamic_alloc_used = false;
  }

  bool handles_bound() const {
    return stream_main != nullptr && stream_ctx != nullptr &&
           ev_verify_done != nullptr && ev_ctx_done != nullptr &&
           stream_main != stream_ctx && ev_verify_done != ev_ctx_done;
  }

  // Step 1: Begin target verify on stream_main (safe only after prior ctx wait).
  CtxOverlapStatus begin_verify() {
    if (state != CtxOverlapState::IDLE) {
      last_status = CtxOverlapStatus::ERR_INVALID_STATE;
      return last_status;
    }
    state = CtxOverlapState::VERIFY_RUNNING;
    verify_done_recorded = false;
    ctx_done_recorded = false;
    last_status = CtxOverlapStatus::OK;
    return last_status;
  }

  // Step 2: Record ev_verify_done on stream_main after verify finishes touching rings.
  CtxOverlapStatus record_verify_done() {
    if (state != CtxOverlapState::VERIFY_RUNNING) {
      last_status = CtxOverlapStatus::ERR_INVALID_STATE;
      return last_status;
    }
    state = CtxOverlapState::VERIFY_DONE_RECORDED;
    verify_done_recorded = true;
    last_status = CtxOverlapStatus::OK;
    return last_status;
  }

  // Step 3: On stream_ctx, hipStreamWaitEvent(ev_verify_done) then commit ctx KV.
  CtxOverlapStatus launch_ctx_on_side_stream() {
    if (state == CtxOverlapState::CTX_OVERLAP_ACTIVE) {
      last_status = CtxOverlapStatus::ERR_ALREADY_ACTIVE;
      return last_status;
    }
    if (state != CtxOverlapState::VERIFY_DONE_RECORDED || !verify_done_recorded) {
      last_status = CtxOverlapStatus::ERR_VERIFY_NOT_RECORDED;
      return last_status;
    }
    state = CtxOverlapState::CTX_OVERLAP_ACTIVE;
    last_status = CtxOverlapStatus::OK;
    return last_status;
  }

  // Step 4: Record ev_ctx_done on stream_ctx after d_k_ring/d_v_ring writes complete.
  CtxOverlapStatus record_ctx_done() {
    if (state != CtxOverlapState::CTX_OVERLAP_ACTIVE) {
      last_status = CtxOverlapStatus::ERR_INVALID_STATE;
      return last_status;
    }
    state = CtxOverlapState::CTX_DONE_RECORDED;
    ctx_done_recorded = true;
    last_status = CtxOverlapStatus::OK;
    return last_status;
  }

  // Step 5: On stream_main, hipStreamWaitEvent(ev_ctx_done) before next verify reads rings.
  CtxOverlapStatus wait_ctx_before_next_verify() {
    if (state != CtxOverlapState::CTX_DONE_RECORDED || !ctx_done_recorded) {
      last_status = CtxOverlapStatus::ERR_CTX_NOT_RECORDED;
      return last_status;
    }
    state = CtxOverlapState::IDLE;
    verify_done_recorded = false;
    ctx_done_recorded = false;
    ++round_id;
    ++completed_overlaps;
    last_status = CtxOverlapStatus::OK;
    return last_status;
  }

  void reset() {
    state = CtxOverlapState::IDLE;
    verify_done_recorded = false;
    ctx_done_recorded = false;
    round_id = 0;
    completed_overlaps = 0;
    last_status = CtxOverlapStatus::OK;
  }

#if defined(__HIPCC__)
  // Thin zero-allocation HIP event/stream wrappers for runtime splice.
  hipError_t hip_record_verify_done(hipStream_t main_s, hipEvent_t verify_ev) {
    if (!main_s || !verify_ev) {
      last_status = CtxOverlapStatus::ERR_UNBOUND_HANDLES;
      return hipErrorInvalidHandle;
    }
    const CtxOverlapStatus st = record_verify_done();
    if (st != CtxOverlapStatus::OK) return hipErrorInvalidValue;
    return hipEventRecord(verify_ev, main_s);
  }

  hipError_t hip_wait_verify_on_ctx(hipStream_t ctx_s, hipEvent_t verify_ev) {
    if (!ctx_s || !verify_ev) {
      last_status = CtxOverlapStatus::ERR_UNBOUND_HANDLES;
      return hipErrorInvalidHandle;
    }
    const CtxOverlapStatus st = launch_ctx_on_side_stream();
    if (st != CtxOverlapStatus::OK) return hipErrorInvalidValue;
    return hipStreamWaitEvent(ctx_s, verify_ev, 0);
  }

  hipError_t hip_record_ctx_done(hipStream_t ctx_s, hipEvent_t ctx_ev) {
    if (!ctx_s || !ctx_ev) {
      last_status = CtxOverlapStatus::ERR_UNBOUND_HANDLES;
      return hipErrorInvalidHandle;
    }
    const CtxOverlapStatus st = record_ctx_done();
    if (st != CtxOverlapStatus::OK) return hipErrorInvalidValue;
    return hipEventRecord(ctx_ev, ctx_s);
  }

  hipError_t hip_wait_ctx_on_main(hipStream_t main_s, hipEvent_t ctx_ev) {
    if (!main_s || !ctx_ev) {
      last_status = CtxOverlapStatus::ERR_UNBOUND_HANDLES;
      return hipErrorInvalidHandle;
    }
    const CtxOverlapStatus st = wait_ctx_before_next_verify();
    if (st != CtxOverlapStatus::OK) return hipErrorInvalidValue;
    return hipStreamWaitEvent(main_s, ctx_ev, 0);
  }
#endif
};

// --- Portable FP16 Helpers (host verification, exact IEEE-754 half) ---------
inline float fp16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  uint32_t exp = (h >> 10) & 0x1FU;
  uint32_t mant = h & 0x03FFU;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400U) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFU;
      bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13);
  } else {
    bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

inline uint16_t f32_to_fp16_bits(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000U);
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant |= 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_mant = mant >> shift;
    const uint32_t rem = mant & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (half_mant & 1U) != 0)) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }
  if (exp >= 31) {
    if (((x >> 23) & 0xFFU) == 0xFFU && mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00U);
    }
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  uint32_t half_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (half_mant & 1U) != 0)) {
    ++half_mant;
    if (half_mant == 0x0400U) {
      half_mant = 0;
      ++exp;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

// --- Host Q8_0 Pack / Reference / Split-K Parity Simulation -----------------
// Exact layout: [0..7] uint16_t d_f16[4] | [8..135] int8_t qs[128] (8 x uint4)
inline void quantize_q8_0_head128_host(const float* src, uint8_t* dst) {
  auto* scales = reinterpret_cast<uint16_t*>(dst);
  auto* qs = reinterpret_cast<int8_t*>(dst + kQ8HeadScaleBytes);
  for (int g = 0; g < kQ8SubBlocks; ++g) {
    float amax = 0.0f;
    for (int i = 0; i < kQ8SubBlockElems; ++i) {
      const float a = std::fabs(src[g * kQ8SubBlockElems + i]);
      if (a > amax) amax = a;
    }
    const float d = amax * (1.0f / 127.0f);
    const uint16_t d16 = f32_to_fp16_bits(d);
    const float d_rt = fp16_bits_to_f32(d16);
    const float inv_d = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
    scales[g] = d16;
    for (int i = 0; i < kQ8SubBlockElems; ++i) {
      float v = std::nearbyint(src[g * kQ8SubBlockElems + i] * inv_d);
      v = std::max(-127.0f, std::min(127.0f, v));
      qs[g * kQ8SubBlockElems + i] = static_cast<int8_t>(v);
    }
  }
}

inline void global_q8_single_pass_ref(
    const float* Q,            // [32, 128]
    const float* Gate,         // [32, 128]
    const uint8_t* k_cache_q8, // [kv_cap, 2, 136]
    const uint8_t* v_cache_q8, // [kv_cap, 2, 136]
    float* out_f32,            // [32, 128]
    uint16_t* out_f16,         // optional [32, 128]
    int total_len) {
  for (int qh = 0; qh < kNumQHeads; ++qh) {
    const int kvh = qh / kGqaRatio;
    const float* q = Q + static_cast<std::size_t>(qh) * kHeadDim;
    const float* g = Gate + static_cast<std::size_t>(qh) * kHeadDim;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    std::array<float, kHeadDim> o{};

    for (int kp = 0; kp < total_len; ++kp) {
      const std::size_t head_off =
          (static_cast<std::size_t>(kp) * kNumKvHeads + static_cast<std::size_t>(kvh)) * kQ8HeadBytes;
      const uint8_t* k_ptr = k_cache_q8 + head_off;
      const uint8_t* v_ptr = v_cache_q8 + head_off;

      float dot = 0.0f;
      for (int grp = 0; grp < kQ8SubBlocks; ++grp) {
        uint16_t d16 = 0;
        std::memcpy(&d16, k_ptr + grp * 2, sizeof(d16));
        const float dk = fp16_bits_to_f32(d16);
        const int8_t* kq = reinterpret_cast<const int8_t*>(k_ptr + kQ8HeadScaleBytes + grp * kQ8SubBlockElems);
        float sub = 0.0f;
        for (int i = 0; i < kQ8SubBlockElems; ++i) {
          const float q_s = q[grp * kQ8SubBlockElems + i] * kQ8AttnScale;
          sub += q_s * static_cast<float>(kq[i]);
        }
        dot += dk * sub;
      }

      const float new_max = std::fmax(m_max, dot);
      const float alpha = std::exp(m_max - new_max);
      const float p = std::exp(dot - new_max);
      l_sum = l_sum * alpha + p;
      for (int d = 0; d < kHeadDim; ++d) o[static_cast<std::size_t>(d)] *= alpha;
      m_max = new_max;

      for (int grp = 0; grp < kQ8SubBlocks; ++grp) {
        uint16_t d16 = 0;
        std::memcpy(&d16, v_ptr + grp * 2, sizeof(d16));
        const float p_dv = p * fp16_bits_to_f32(d16);
        const int8_t* vq = reinterpret_cast<const int8_t*>(v_ptr + kQ8HeadScaleBytes + grp * kQ8SubBlockElems);
        for (int i = 0; i < kQ8SubBlockElems; ++i) {
          o[static_cast<std::size_t>(grp * kQ8SubBlockElems + i)] =
              std::fma(p_dv, static_cast<float>(vq[i]), o[static_cast<std::size_t>(grp * kQ8SubBlockElems + i)]);
        }
      }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
      const float sig = 1.0f / (1.0f + std::exp(-g[d]));
      const float y = (o[static_cast<std::size_t>(d)] * inv_l) * sig;
      const std::size_t idx = static_cast<std::size_t>(qh) * kHeadDim + static_cast<std::size_t>(d);
      if (out_f32) out_f32[idx] = y;
      if (out_f16) out_f16[idx] = f32_to_fp16_bits(y);
    }
  }
}

// Host simulation mirroring gqa16_global_q8_adaptive_vec4_kernel + reduce_w3_kernel
// using exact 8 x 16B chunk unpacking and online softmax partial merge.
inline void global_q8_splitk_sim(
    const float* Q,            // [32, 128]
    const float* Gate,         // [32, 128]
    const uint8_t* k_cache_q8, // [kv_cap, 2, 136]
    const uint8_t* v_cache_q8, // [kv_cap, 2, 136]
    float* out_f32,            // [32, 128]
    uint16_t* out_f16,         // optional [32, 128]
    int total_len,
    int splits) {
  std::vector<float> part_m(q8_splitk_ml_floats(splits), -1e30f);
  std::vector<float> part_l(q8_splitk_ml_floats(splits), 0.0f);
  std::vector<float> part_o(q8_splitk_o_floats(splits), 0.0f);

  const int chunk = (total_len + splits - 1) / splits;
  struct Vec4U32 { uint32_t x, y, z, w; };

  // Phase 1: per (qh, split) online softmax over [k_start, k_end)
  for (int split = 0; split < splits; ++split) {
    const int k_start = split * chunk;
    const int k_end = std::min(k_start + chunk, total_len);
    for (int qh = 0; qh < kNumQHeads; ++qh) {
      const std::size_t ml_idx = static_cast<std::size_t>(split) * kNumQHeads + static_cast<std::size_t>(qh);
      const std::size_t po_base = ml_idx * kHeadDim;
      if (k_start >= k_end) continue;

      const int kvh = qh / kGqaRatio;
      const float* q = Q + static_cast<std::size_t>(qh) * kHeadDim;
      float m_max = -1e30f;
      float l_sum = 0.0f;
      std::array<float, kHeadDim> o{};

      for (int kp = k_start; kp < k_end; ++kp) {
        const std::size_t head_off =
            (static_cast<std::size_t>(kp) * kNumKvHeads + static_cast<std::size_t>(kvh)) * kQ8HeadBytes;
        const uint8_t* k_ptr = k_cache_q8 + head_off;
        const uint8_t* v_ptr = v_cache_q8 + head_off;

        uint16_t kd16[4]{};
        uint16_t vd16[4]{};
        std::memcpy(kd16, k_ptr, sizeof(kd16));
        std::memcpy(vd16, v_ptr, sizeof(vd16));
        float dk[4]{fp16_bits_to_f32(kd16[0]), fp16_bits_to_f32(kd16[1]),
                    fp16_bits_to_f32(kd16[2]), fp16_bits_to_f32(kd16[3])};
        float dv[4]{fp16_bits_to_f32(vd16[0]), fp16_bits_to_f32(vd16[1]),
                    fp16_bits_to_f32(vd16[2]), fp16_bits_to_f32(vd16[3])};

        float dot = 0.0f;
        Vec4U32 k_vecs[kQ8Vec4Count]{};
        for (int c = 0; c < kQ8Vec4Count; ++c) {
          std::memcpy(&k_vecs[c], k_ptr + kQ8HeadScaleBytes + c * 16, sizeof(Vec4U32));
          const int grp = c >> 1;  // 2 x uint4 = 32 B = 1 Q8_0 sub-block
          const uint32_t words[4] = {k_vecs[c].x, k_vecs[c].y, k_vecs[c].z, k_vecs[c].w};
          float sub = 0.0f;
          for (int w = 0; w < 4; ++w) {
            const uint32_t p32 = words[w];
            const int base = c * 16 + w * 4;
            sub += (q[base + 0] * kQ8AttnScale) * static_cast<float>(static_cast<int8_t>(p32 & 0xFFU));
            sub += (q[base + 1] * kQ8AttnScale) * static_cast<float>(static_cast<int8_t>((p32 >> 8) & 0xFFU));
            sub += (q[base + 2] * kQ8AttnScale) * static_cast<float>(static_cast<int8_t>((p32 >> 16) & 0xFFU));
            sub += (q[base + 3] * kQ8AttnScale) * static_cast<float>(static_cast<int8_t>((p32 >> 24) & 0xFFU));
          }
          dot += dk[grp] * sub;
        }

        const float new_max = std::fmax(m_max, dot);
        const float alpha = std::exp(m_max - new_max);
        const float p = std::exp(dot - new_max);
        l_sum = l_sum * alpha + p;
        for (int d = 0; d < kHeadDim; ++d) o[static_cast<std::size_t>(d)] *= alpha;
        m_max = new_max;

        Vec4U32 v_vecs[kQ8Vec4Count]{};
        for (int c = 0; c < kQ8Vec4Count; ++c) {
          std::memcpy(&v_vecs[c], v_ptr + kQ8HeadScaleBytes + c * 16, sizeof(Vec4U32));
          const float p_dv = p * dv[c >> 1];
          const uint32_t words[4] = {v_vecs[c].x, v_vecs[c].y, v_vecs[c].z, v_vecs[c].w};
          for (int w = 0; w < 4; ++w) {
            const uint32_t p32 = words[w];
            const int base = c * 16 + w * 4;
            o[static_cast<std::size_t>(base + 0)] = std::fma(p_dv, static_cast<float>(static_cast<int8_t>(p32 & 0xFFU)), o[static_cast<std::size_t>(base + 0)]);
            o[static_cast<std::size_t>(base + 1)] = std::fma(p_dv, static_cast<float>(static_cast<int8_t>((p32 >> 8) & 0xFFU)), o[static_cast<std::size_t>(base + 1)]);
            o[static_cast<std::size_t>(base + 2)] = std::fma(p_dv, static_cast<float>(static_cast<int8_t>((p32 >> 16) & 0xFFU)), o[static_cast<std::size_t>(base + 2)]);
            o[static_cast<std::size_t>(base + 3)] = std::fma(p_dv, static_cast<float>(static_cast<int8_t>((p32 >> 24) & 0xFFU)), o[static_cast<std::size_t>(base + 3)]);
          }
        }
      }

      part_m[ml_idx] = m_max;
      part_l[ml_idx] = l_sum;
      for (int d = 0; d < kHeadDim; ++d) part_o[po_base + static_cast<std::size_t>(d)] = o[static_cast<std::size_t>(d)];
    }
  }

  // Phase 2: Wave32 online softmax partial merge + SiLU/Sigmoid output gate
  for (int qh = 0; qh < kNumQHeads; ++qh) {
    float global_max = -1e30f;
    for (int s = 0; s < splits; ++s) {
      const std::size_t ml_idx = static_cast<std::size_t>(s) * kNumQHeads + static_cast<std::size_t>(qh);
      if (part_l[ml_idx] > 0.0f) {
        global_max = std::fmax(global_max, part_m[ml_idx]);
      }
    }
    float global_l = 0.0f;
    std::array<float, kHeadDim> o{};
    for (int s = 0; s < splits; ++s) {
      const std::size_t ml_idx = static_cast<std::size_t>(s) * kNumQHeads + static_cast<std::size_t>(qh);
      const float l = part_l[ml_idx];
      if (l <= 0.0f) continue;
      const float w = std::exp(part_m[ml_idx] - global_max);
      global_l += l * w;
      const std::size_t po_base = ml_idx * kHeadDim;
      for (int d = 0; d < kHeadDim; ++d) {
        o[static_cast<std::size_t>(d)] = std::fma(part_o[po_base + static_cast<std::size_t>(d)], w, o[static_cast<std::size_t>(d)]);
      }
    }
    const float inv_l = (global_l > 0.0f && std::isfinite(global_l)) ? (1.0f / global_l) : 0.0f;
    const std::size_t q_base = static_cast<std::size_t>(qh) * kHeadDim;
    for (int d = 0; d < kHeadDim; ++d) {
      const float g = Gate[q_base + static_cast<std::size_t>(d)];
      const float sig = 1.0f / (1.0f + std::exp(-g));
      const float y = (o[static_cast<std::size_t>(d)] * inv_l) * sig;
      if (out_f32) out_f32[q_base + static_cast<std::size_t>(d)] = y;
      if (out_f16) out_f16[q_base + static_cast<std::size_t>(d)] = f32_to_fp16_bits(y);
    }
  }
}

#if defined(__HIPCC__)
// --- gfx1101 Wave32 Device Helpers & Kernels (SCR = 0 B, STRATA_KV_FP8=0) ---
inline constexpr float kQ8Log2E = 1.44269504088896340736f;

__device__ __forceinline__ float w3_warp_sum32(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  float peer = 0.0f;
  uint32_t bcast = 0u;
  asm volatile(
      "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_permlanex16_b32 %1, %0, -1, -1\n\t"
      "v_add_f32 %0, %0, %1\n\t"
      "v_readlane_b32 %2, %0, 15\n\t"
      "v_mov_b32 %0, %2\n\t"
      : "+v"(v), "=&v"(peer), "=&s"(bcast));
  return v;
#else
#pragma unroll
  for (int offset = 16; offset >= 1; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
#endif
}

// Loads 16 B (4 x uint32_t) safely from Q8_0 quant payload (ptr = head + 8 + c*16).
// Uses a single 128-bit uint4 load when 16B-aligned (odd kv head in 136B stride),
// otherwise two coalesced 64-bit uint2 loads (even kv head in 136B stride).
__device__ __forceinline__ uint4 load_q8_16b(const uint8_t* ptr) {
  if ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL) {
    return *reinterpret_cast<const uint4*>(ptr);
  }
  const uint2 lo = *reinterpret_cast<const uint2*>(ptr);
  const uint2 hi = *reinterpret_cast<const uint2*>(ptr + 8);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <int kSplits>
__global__ void __launch_bounds__(32) gqa16_global_q8_adaptive_vec4_kernel(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;     // 0..31
  const int split = blockIdx.y;  // 0..kSplits-1
  const int lane = threadIdx.x;  // 0..31
  const int kvh = qh >> 4;       // 32Q / 2KV = GQA-16
  const int grp = lane >> 3;     // 0..3 (32 elems per Q8_0 sub-block)

  int pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  if (pos >= kv_cap) pos = kv_cap - 1;
  const int total_len = (pos >= 0) ? (pos + 1) : 0;
  const int chunk = (total_len + kSplits - 1) / kSplits;
  const int k_start = split * chunk;
  const int k_end = (k_start + chunk < total_len) ? (k_start + chunk) : total_len;

  const size_t ml_idx = static_cast<size_t>(split) * 32ULL + static_cast<size_t>(qh);
  const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);

  if (k_start >= k_end) {
    if (lane == 0) {
      part_m[ml_idx] = -1e30f;
      part_l[ml_idx] = 0.0f;
    }
    part_o[po_off + 0] = 0.0f;
    part_o[po_off + 1] = 0.0f;
    part_o[po_off + 2] = 0.0f;
    part_o[po_off + 3] = 0.0f;
    return;
  }

  const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  const float q0 = Q[q_off + 0] * kQ8AttnScale;
  const float q1 = Q[q_off + 1] * kQ8AttnScale;
  const float q2 = Q[q_off + 2] * kQ8AttnScale;
  const float q3 = Q[q_off + 3] * kQ8AttnScale;

  // Each group of 4 consecutive lanes maps to one 16 B uint4 chunk (8 x uint4 = 128 B exact).
  const int vec_idx = lane >> 2;  // 0..7
  const int sub_w = lane & 3;     // 0..3 within uint4

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int kp = k_start; kp < k_end; ++kp) {
    const size_t head_off = (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
    const uint8_t* k_ptr = k_cache_q8 + head_off;
    const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));

    // 128-bit coalesced Q8_0 K load (leader lane fetches 16 B and broadcasts via __shfl).
    uint4 k16 = make_uint4(0U, 0U, 0U, 0U);
    if (sub_w == 0) {
      k16 = load_q8_16b(k_ptr + 8 + vec_idx * 16);
    }
    // Broadcast from vec_idx*4 lane so all 4 lanes in the 16B group receive their exact word.
    const int src_lane = vec_idx << 2;
    const uint32_t kw = (sub_w == 0) ? __shfl(k16.x, src_lane, 32) :
                        (sub_w == 1) ? __shfl(k16.y, src_lane, 32) :
                        (sub_w == 2) ? __shfl(k16.z, src_lane, 32) :
                                       __shfl(k16.w, src_lane, 32);

    const float k0 = static_cast<float>(static_cast<int8_t>(kw & 0xFFU));
    const float k1 = static_cast<float>(static_cast<int8_t>((kw >> 8) & 0xFFU));
    const float k2 = static_cast<float>(static_cast<int8_t>((kw >> 16) & 0xFFU));
    const float k3 = static_cast<float>(static_cast<int8_t>((kw >> 24) & 0xFFU));
    float dot = dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    dot = w3_warp_sum32(dot);

    const float new_max = fmaxf(m_max, dot);
    const float alpha = exp2f((m_max - new_max) * kQ8Log2E);
    const float p = exp2f((dot - new_max) * kQ8Log2E);
    l_sum = l_sum * alpha + p;
    o0 *= alpha;
    o1 *= alpha;
    o2 *= alpha;
    o3 *= alpha;
    m_max = new_max;

    const uint8_t* v_ptr = v_cache_q8 + head_off;
    const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
    uint4 v16 = make_uint4(0U, 0U, 0U, 0U);
    if (sub_w == 0) {
      v16 = load_q8_16b(v_ptr + 8 + vec_idx * 16);
    }
    const uint32_t vw = (sub_w == 0) ? __shfl(v16.x, src_lane, 32) :
                        (sub_w == 1) ? __shfl(v16.y, src_lane, 32) :
                        (sub_w == 2) ? __shfl(v16.z, src_lane, 32) :
                                       __shfl(v16.w, src_lane, 32);

    o0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(vw & 0xFFU)), o0);
    o1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((vw >> 8) & 0xFFU)), o1);
    o2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((vw >> 16) & 0xFFU)), o2);
    o3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((vw >> 24) & 0xFFU)), o3);
  }

  if (lane == 0) {
    part_m[ml_idx] = m_max;
    part_l[ml_idx] = l_sum;
  }
  part_o[po_off + 0] = o0;
  part_o[po_off + 1] = o1;
  part_o[po_off + 2] = o2;
  part_o[po_off + 3] = o3;
}

template <int kSplits>
__global__ void __launch_bounds__(32) gqa16_global_q8_reduce_w3_kernel(
    const float* __restrict__ Gate,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16) {
  const int qh = blockIdx.x;    // 0..31
  const int lane = threadIdx.x; // 0..31

  float global_max = -1e30f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t ml_idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    if (part_l[ml_idx] > 0.0f && std::isfinite(part_m[ml_idx])) {
      global_max = fmaxf(global_max, part_m[ml_idx]);
    }
  }

  float global_l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t ml_idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    const float l = part_l[ml_idx];
    if (!(l > 0.0f) || !std::isfinite(part_m[ml_idx])) continue;
    const float w = exp2f((part_m[ml_idx] - global_max) * kQ8Log2E);
    global_l += l * w;
    const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
    o0 = fmaf(part_o[po_off + 0], w, o0);
    o1 = fmaf(part_o[po_off + 1], w, o1);
    o2 = fmaf(part_o[po_off + 2], w, o2);
    o3 = fmaf(part_o[po_off + 3], w, o3);
  }

  const float inv_l = (global_l > 0.0f && std::isfinite(global_l)) ? (1.0f / global_l) : 0.0f;
  const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float y = vals[j] * sig;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
}

template <int kSplits>
inline void launch_gqa16_global_q8_splitk_impl(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_splitk_ws,
    float* d_out_f32, uint16_t* d_out_f16,
    int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  const std::size_t ml_floats = q8_splitk_ml_floats(kSplits);
  float* d_part_m = d_splitk_ws;
  float* d_part_l = d_splitk_ws + ml_floats;
  float* d_part_o = d_splitk_ws + 2ULL * ml_floats;
  dim3 grid_p1(kNumQHeads, kSplits);
  gqa16_global_q8_adaptive_vec4_kernel<kSplits><<<grid_p1, kWave32, 0, stream>>>(
      d_q, d_k_cache_q8, d_v_cache_q8, d_part_m, d_part_l, d_part_o,
      start_pos, kv_cap, d_pos_ptr);
  gqa16_global_q8_reduce_w3_kernel<kSplits><<<kNumQHeads, kWave32, 0, stream>>>(
      d_gate, d_part_m, d_part_l, d_part_o, d_out_f32, d_out_f16);
}

// Adaptive entry point: returns false if SK == 1 (caller falls through to single-pass kernel)
// or if workspace is insufficient. Zero hipMalloc.
inline bool launch_gqa16_global_q8_adaptive_w3(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_splitk_ws, int max_ws_splits,
    float* d_out_f32, uint16_t* d_out_f16,
    int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  if (!d_splitk_ws) return false;
  const int ctx_len = (start_pos >= 0) ? (start_pos + 1) : 0;
  const int sk = adaptive_global_q8_splitk(ctx_len, max_ws_splits);
  if (sk == 16) {
    launch_gqa16_global_q8_splitk_impl<16>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_splitk_ws,
        d_out_f32, d_out_f16, start_pos, kv_cap, stream, d_pos_ptr);
    return true;
  }
  if (sk == 8) {
    launch_gqa16_global_q8_splitk_impl<8>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_splitk_ws,
        d_out_f32, d_out_f16, start_pos, kv_cap, stream, d_pos_ptr);
    return true;
  }
  if (sk == 4) {
    launch_gqa16_global_q8_splitk_impl<4>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_splitk_ws,
        d_out_f32, d_out_f16, start_pos, kv_cap, stream, d_pos_ptr);
    return true;
  }
  return false;  // SK == 1: single-pass kernel avoids split/reduce overhead
}
#endif

}  // namespace strata::glimmer::df2_hip::global_q8_w3
