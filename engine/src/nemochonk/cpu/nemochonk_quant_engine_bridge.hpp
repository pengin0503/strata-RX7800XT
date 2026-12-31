#ifndef STRATA_NEMOCHONK_CPU_NEMOCHONK_QUANT_ENGINE_BRIDGE_HPP
#define STRATA_NEMOCHONK_CPU_NEMOCHONK_QUANT_ENGINE_BRIDGE_HPP

#include "../nemochonk_quant_codec.hpp"

#include "nemochonk_zen5_threadpool.hpp"
#if __has_include("strata/common/cpu_simd_utils.hpp")
#include "strata/common/cpu_simd_utils.hpp"
#else
#include "../../../include/strata/common/cpu_simd_utils.hpp"
#endif
#if __has_include("strata/quant/scalar_codecs.hpp")
#include "strata/quant/scalar_codecs.hpp"
#else
#include "../../../include/strata/quant/scalar_codecs.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk::cpu {

// ============================================================================
// Strata Zen 5 AVX-512 Quantization Engine Reuse Bridge (NC5-T2)
//
// Maps NemoChonk-95B codec IDs (GGUF K/I-quants, MXFP4, Q8_0, F16/BF16,
// Strata native S_K tiers S1_25..S8_K, and custom future codecs) to Strata's
// existing `engine/src/quant/` dispatch contracts & Zen 5 AVX-512 ISA tier
// metadata, and delegates deterministic cold-expert GEMV (3072->768->4096->3072)
// through `nemochonk_zen5_threadpool.hpp` with zero duplicate codec math.
// ============================================================================

inline constexpr uint32_t kStrataCacheLineBytes = static_cast<uint32_t>(strata::common::kCacheLineBytes);
inline constexpr uint32_t kStrataBlockQ8_0Bytes = 34U;   // engine/include/strata/quant/types.hpp
inline constexpr uint32_t kStrataBlockQ8_1Bytes = 36U;   // engine/include/strata/quant/types.hpp
inline constexpr uint32_t kStrataBlockQ8_KBytes = 292U;  // engine/include/strata/quant/types.hpp
inline constexpr uint32_t kStrataSkQk = 256U;            // engine/include/strata/quant/sk_codecs.hpp
inline constexpr uint32_t kStrataSkSubGroup = 64U;
inline constexpr uint32_t kStrataSkNumSub = 4U;

// Mirrors `strata::quant::Isa` in `engine/include/strata/quant/isa.hpp`.
enum class Zen5IsaTier : uint8_t {
  kScalar = 0,
  kNeon = 1,
  kAvx1 = 2,
  kAvx2 = 3,
  kAvx512 = 4,
};

// Mirrors `strata::quant::Arith` in `engine/include/strata/quant/isa.hpp`.
enum class Zen5ArithContract : uint8_t {
  kGeneric = 0,
  kAvx = 1,
  kAvx2 = 2,
  kNeon = 3,
};

// Zen 5 AVX-512 ISA feature bitmask (AVX-512F/BW/VL/DQ/VNNI/BF16 + AVX2/FMA/F16C).
enum Zen5IsaFeatureBits : uint32_t {
  kZen5FeatureNone = 0U,
  kZen5FeatureAvx2 = 1U << 0U,
  kZen5FeatureFma = 1U << 1U,
  kZen5FeatureF16c = 1U << 2U,
  kZen5FeatureAvx512F = 1U << 3U,
  kZen5FeatureAvx512BW = 1U << 4U,
  kZen5FeatureAvx512VL = 1U << 5U,
  kZen5FeatureAvx512DQ = 1U << 6U,
  kZen5FeatureAvx512Vnni = 1U << 7U,
  kZen5FeatureAvx512Bf16 = 1U << 8U,
  kZen5FeatureAvx512Vbmi = 1U << 9U,
};

inline constexpr uint32_t kZen5Avx512CoreMask =
    kZen5FeatureAvx2 | kZen5FeatureFma | kZen5FeatureF16c |
    kZen5FeatureAvx512F | kZen5FeatureAvx512BW | kZen5FeatureAvx512VL | kZen5FeatureAvx512DQ;

inline constexpr uint32_t kZen5Avx512VnniMask =
    kZen5Avx512CoreMask | kZen5FeatureAvx512Vnni;

inline constexpr uint32_t kZen5Avx512Bf16Mask =
    kZen5Avx512CoreMask | kZen5FeatureAvx512Bf16;

inline constexpr uint32_t kZen5Avx512VbmiVnniMask =
    kZen5Avx512VnniMask | kZen5FeatureAvx512Vbmi;

inline constexpr uint32_t detect_compile_time_zen5_features() noexcept {
  uint32_t bits = kZen5FeatureNone;
#if defined(__AVX2__)
  bits |= kZen5FeatureAvx2;
#endif
#if defined(__FMA__)
  bits |= kZen5FeatureFma;
#endif
#if defined(__F16C__)
  bits |= kZen5FeatureF16c;
#endif
#if defined(__AVX512F__)
  bits |= kZen5FeatureAvx512F;
#endif
#if defined(__AVX512BW__)
  bits |= kZen5FeatureAvx512BW;
#endif
#if defined(__AVX512VL__)
  bits |= kZen5FeatureAvx512VL;
#endif
#if defined(__AVX512DQ__)
  bits |= kZen5FeatureAvx512DQ;
#endif
#if defined(__AVX512VNNI__)
  bits |= kZen5FeatureAvx512Vnni;
#endif
#if defined(__AVX512BF16__)
  bits |= kZen5FeatureAvx512Bf16;
#endif
#if defined(__AVX512VBMI__)
  bits |= kZen5FeatureAvx512Vbmi;
#endif
  return bits;
}

inline constexpr Zen5IsaTier detect_compile_time_isa_tier() noexcept {
#if defined(__AVX512F__)
  return Zen5IsaTier::kAvx512;
#elif defined(__AVX2__)
  return Zen5IsaTier::kAvx2;
#elif defined(__AVX__)
  return Zen5IsaTier::kAvx1;
#elif defined(__ARM_NEON) || defined(__aarch64__)
  return Zen5IsaTier::kNeon;
#else
  return Zen5IsaTier::kScalar;
#endif
}

inline constexpr const char* zen5_isa_tier_name(Zen5IsaTier tier) noexcept {
  switch (tier) {
    case Zen5IsaTier::kScalar: return "scalar";
    case Zen5IsaTier::kNeon: return "neon";
    case Zen5IsaTier::kAvx1: return "avx";
    case Zen5IsaTier::kAvx2: return "avx2";
    case Zen5IsaTier::kAvx512: return "avx512";
  }
  return "scalar";
}

// Which Strata `engine/src/quant/` dispatch table owns a codec.
enum class StrataQuantEngineFamily : uint8_t {
  kGgufDot = 0,        // engine/src/quant/registry.hpp (avx512_dot_table / generic_dot_table)
  kStrataSk = 1,       // engine/src/quant/sk_tiers.hpp (strata::quant::sk::avx512)
  kNativeFloat = 2,    // F32 / F16 / BF16 direct float/half paths
  kCustomExternal = 3, // Future / user-registered custom codecs (e.g., BlockGTQ, ternary)
};

// Mirrors `strata::quant::Type` in `engine/include/strata/quant/types.hpp`.
enum class StrataGgufTypeId : int32_t {
  kNone = -1,
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ4_1 = 3,
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ8_1 = 9,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kQ8_K = 15,
  kIQ2_XXS = 16,
  kIQ2_XS = 17,
  kIQ3_XXS = 18,
  kIQ1_S = 19,
  kIQ4_NL = 20,
  kIQ3_S = 21,
  kIQ2_S = 22,
  kIQ4_XS = 23,
  kIQ1_M = 29,
  kBF16 = 30,
  kMXFP4 = 39,
  kNVFP4 = 40,
  kQ1_0 = 41,
  kQ2_0 = 42,
};

// Mirrors `strata::quant::sk::SkCode` in `engine/include/strata/quant/sk_codecs.hpp`.
enum class StrataSkCodeId : uint8_t {
  kS1_25 = 0,
  kS1_5 = 1,
  kS2_K = 2,
  kS3_K = 3,
  kS4_K = 4,
  kS5_K = 5,
  kS6_K = 6,
  kS8_K = 8,
  kSF4 = 15,
  kMX8 = 16,
  kGGUF_RAW = 20,
  kNone = 255,
};

// Activation quantization format required by `engine/src/quant/` dot contracts.
enum class StrataActivationFormat : uint8_t {
  kF32 = 0,
  kF16 = 1,
  kBF16 = 2,
  kQ8_0 = 3,      // 32 elems -> 34 B
  kQ8_1 = 4,      // 32 elems -> 36 B
  kQ8_K = 5,      // 256 elems -> 292 B
  kQ8_1_G64 = 6,  // 64 elems -> alignas(64) BlockQ8_1_G64
};

// Exact parity with `strata::quant::sk::superblock_bytes` (`sk_codecs.hpp`).
inline constexpr uint32_t sk_superblock_bytes(StrataSkCodeId code) noexcept {
  switch (code) {
    case StrataSkCodeId::kS1_25: return 48U;
    case StrataSkCodeId::kS1_5: return 58U;
    case StrataSkCodeId::kS2_K: return 70U;
    case StrataSkCodeId::kS3_K: return 102U;
    case StrataSkCodeId::kS4_K: return 134U;
    case StrataSkCodeId::kS5_K: return 166U;
    case StrataSkCodeId::kS6_K: return 198U;
    case StrataSkCodeId::kS8_K: return 262U;
    default: return 0U;
  }
}

// Exact parity with `engine/src/quant/types.cpp` and `strata-quant-common.h`.
inline constexpr uint32_t gguf_block_size(StrataGgufTypeId id) noexcept {
  const auto* layout = ggml_block_layout(static_cast<uint32_t>(id));
  return layout ? layout->elements : 0U;
}

inline constexpr uint32_t gguf_block_bytes(StrataGgufTypeId id) noexcept {
  const auto* layout = ggml_block_layout(static_cast<uint32_t>(id));
  return layout ? layout->bytes : 0U;
}

inline constexpr bool is_power_of_two_u32(uint32_t v) noexcept {
  return v != 0U && (v & (v - 1U)) == 0U;
}

// Mirrors `strata::quant::DotFn` in `engine/include/strata/quant/dot.hpp`.
using StrataQuantDotFn = void (*)(int n, float* s, const void* w, const void* a);

// Unified dispatch contract mapping a NemoChonk codec ID to Strata's
// `engine/src/quant/` tables and Zen 5 AVX-512 ISA tier metadata.
struct QuantEngineContract {
  std::string codec_id;
  std::string strata_kernel_symbol;
  StrataQuantEngineFamily family = StrataQuantEngineFamily::kCustomExternal;
  StrataGgufTypeId gguf_type_id = StrataGgufTypeId::kNone;
  StrataSkCodeId sk_code_id = StrataSkCodeId::kNone;
  StrataActivationFormat activation_format = StrataActivationFormat::kF32;
  uint32_t block_size = 32U;
  uint32_t bytes_per_block = 0U;
  uint32_t alignment_bytes = kStrataCacheLineBytes;
  Zen5IsaTier preferred_isa_tier = Zen5IsaTier::kAvx512;
  Zen5ArithContract arith_contract = Zen5ArithContract::kAvx2;
  uint32_t required_zen5_features = kZen5Avx512CoreMask;
  bool has_avx512_dot = false;
  bool has_avx512_dot_x4 = false;
  bool is_custom_codec = false;
  StrataQuantDotFn strata_dot_fn = nullptr; // optional bound `engine/src/quant/` DotFn
};

// Exact row byte formula matching `strata::quant::row_bytes` (requires n_elems % block_size == 0).
inline uint64_t strata_exact_row_bytes(const QuantEngineContract& contract,
                                       uint64_t n_elems,
                                       bool* overflow = nullptr) noexcept {
  if (contract.block_size == 0U || contract.bytes_per_block == 0U) return 0ULL;
  if ((n_elems % static_cast<uint64_t>(contract.block_size)) != 0ULL) return 0ULL;
  const uint64_t blocks = n_elems / static_cast<uint64_t>(contract.block_size);
  return checked_mul_u64(blocks, static_cast<uint64_t>(contract.bytes_per_block), overflow);
}

// Ceiling-block row bytes (handles non-multiple lengths safely without overflow).
inline uint64_t strata_ceil_row_bytes(const QuantEngineContract& contract,
                                      uint64_t n_elems,
                                      bool* overflow = nullptr) noexcept {
  if (n_elems == 0ULL || contract.block_size == 0U || contract.bytes_per_block == 0U) return 0ULL;
  const uint64_t bs = static_cast<uint64_t>(contract.block_size);
  const uint64_t blocks = (n_elems / bs) + ((n_elems % bs) != 0ULL ? 1ULL : 0ULL);
  return checked_mul_u64(blocks, static_cast<uint64_t>(contract.bytes_per_block), overflow);
}

// Rounds row bytes up to the contract's cache-line alignment (64B on Zen 5).
inline uint64_t strata_aligned_row_stride_bytes(const QuantEngineContract& contract,
                                                uint64_t n_elems,
                                                bool* overflow = nullptr) noexcept {
  const uint64_t raw = strata_exact_row_bytes(contract, n_elems, overflow);
  if (raw == 0ULL || (overflow && *overflow)) return raw;
  const uint32_t align = (contract.alignment_bytes == 0U) ? kStrataCacheLineBytes
                                                          : contract.alignment_bytes;
  if (align <= 1U) return raw;
  const uint64_t a = static_cast<uint64_t>(align);
  const uint64_t rem = raw % a;
  if (rem == 0ULL) return raw;
  const uint64_t pad = a - rem;
  if (raw > std::numeric_limits<uint64_t>::max() - pad) {
    if (overflow) *overflow = true;
    return std::numeric_limits<uint64_t>::max();
  }
  return raw + pad;
}

// ============================================================================
// QuantEngineBridgeRegistry
//
// Unified lookup & registration bridge between NemoChonk codec IDs, Strata's
// `engine/src/quant/` contracts, and `ExpertDequantDotRegistry`.
// ============================================================================

class QuantEngineBridgeRegistry {
 public:
  QuantEngineBridgeRegistry() { register_builtins(); }

  // Finds a contract by canonical codec ID or registered alias (e.g. "FP16" -> "F16",
  // "Q4_K_M" -> "Q4_K", "MXFP8" -> "MX8").
  const QuantEngineContract* find_contract(std::string_view codec_id) const {
    auto it = strata::common::find_string(contracts_, resolve_canonical_view(codec_id));
    if (it == contracts_.end()) return nullptr;
    return &it->second;
  }

  const QuantEngineContract* find_by_gguf_type(StrataGgufTypeId id) const {
    if (id == StrataGgufTypeId::kNone) return nullptr;
    for (const auto& kv : contracts_) {
      if (kv.second.gguf_type_id == id) return &kv.second;
    }
    return nullptr;
  }

  const QuantEngineContract* find_by_sk_code(StrataSkCodeId code) const {
    if (code == StrataSkCodeId::kNone) return nullptr;
    for (const auto& kv : contracts_) {
      if (kv.second.sk_code_id == code) return &kv.second;
    }
    return nullptr;
  }

  // Registers a custom future quantization codec into both the bridge contract table
  // and (when `dot_fn` is provided) the executable `ExpertDequantDotRegistry`.
  bool register_custom_codec(QuantEngineContract contract,
                             DotRowFn dot_fn = nullptr,
                             DotRowFn scalar_ref = nullptr) {
    if (contract.codec_id.empty() || contract.block_size == 0U || contract.bytes_per_block == 0U) {
      return false;
    }
    const auto direct = contracts_.find(contract.codec_id);
    // Existing named formats retain their physical and activation semantics.
    // Attaching a faster implementation uses bind_dot_kernel instead.
    if (direct != contracts_.end() &&
        (direct->second.block_size != contract.block_size ||
         direct->second.bytes_per_block != contract.bytes_per_block ||
         direct->second.gguf_type_id != contract.gguf_type_id ||
         direct->second.sk_code_id != contract.sk_code_id ||
         direct->second.activation_format != contract.activation_format)) return false;
    if (aliases_.find(contract.codec_id) != aliases_.end()) return false;
    if (contract.gguf_type_id != StrataGgufTypeId::kNone) {
      const auto* physical = strata::quant::gguf_wire_layout(static_cast<uint32_t>(contract.gguf_type_id));
      if (physical && (physical->elements != contract.block_size ||
                       physical->bytes != contract.bytes_per_block)) return false;
      const auto* existing = find_by_gguf_type(contract.gguf_type_id);
      if (existing && existing->codec_id != contract.codec_id) return false;
    }
    if (contract.sk_code_id != StrataSkCodeId::kNone) {
      const auto* existing = find_by_sk_code(contract.sk_code_id);
      if (existing && existing->codec_id != contract.codec_id) return false;
    }
    if (const auto* already = dot_registry_.find(contract.codec_id)) {
      if (already->block_size != contract.block_size ||
          already->bytes_per_block != contract.bytes_per_block) return false;
    }
    if (contract.alignment_bytes == 0U) {
      contract.alignment_bytes = kStrataCacheLineBytes;
    }
    if (!is_power_of_two_u32(contract.alignment_bytes)) {
      return false;
    }
    contract.is_custom_codec = true;
    if (contract.strata_kernel_symbol.empty()) {
      contract.strata_kernel_symbol = "custom_" + contract.codec_id;
    }

    const std::string name = contract.codec_id;
    if (dot_fn != nullptr) {
      const char* isa = zen5_isa_tier_name(detect_compile_time_isa_tier());
      if (!dot_registry_.register_kernel(name, dot_fn, contract.block_size,
                                         contract.bytes_per_block, scalar_ref, isa)) {
        return false;
      }
    }
    contracts_[name] = std::move(contract);
    return true;
  }

  // Attaches an executable `DotRowFn` to an already-registered codec contract without
  // duplicating codec math inside this bridge.
  bool bind_dot_kernel(std::string_view codec_id,
                       DotRowFn dot_fn,
                       DotRowFn scalar_ref = nullptr,
                       const char* isa_override = nullptr) {
    const QuantEngineContract* c = find_contract(codec_id);
    if (!c || dot_fn == nullptr) return false;
    const char* isa = isa_override ? isa_override : zen5_isa_tier_name(detect_compile_time_isa_tier());
    return dot_registry_.register_kernel(c->codec_id, dot_fn, c->block_size,
                                         c->bytes_per_block, scalar_ref, isa);
  }

  // Attaches a Strata `engine/src/quant/` `DotFn` pointer to a registered contract.
  bool bind_strata_dot_fn(std::string_view codec_id, StrataQuantDotFn fn) {
    auto it = strata::common::find_string(contracts_, resolve_canonical_view(codec_id));
    if (it == contracts_.end() || fn == nullptr) return false;
    it->second.strata_dot_fn = fn;
    return true;
  }

  bool register_alias(std::string alias_name, std::string canonical_codec_id) {
    if (alias_name.empty() || canonical_codec_id.empty()) return false;
    if (contracts_.find(canonical_codec_id) == contracts_.end()) return false;
    if (contracts_.find(alias_name) != contracts_.end()) return alias_name == canonical_codec_id;
    if (const auto existing = aliases_.find(alias_name); existing != aliases_.end())
      return existing->second == canonical_codec_id;
    aliases_[std::move(alias_name)] = std::move(canonical_codec_id);
    return true;
  }

  std::string resolve_canonical_name(std::string_view codec_id) const {
    return std::string(resolve_canonical_view(codec_id));
  }

  // A planning/metadata contract alone is not executable. Mutable raw
  // registrations must agree with the contract's physical byte geometry.
  // Borrowed entry is valid for synchronous execution before registration
  // changes; callers must not mutate registries during execution.
  const DotKernelEntry* executable_entry(const QuantEngineContract& c) const {
    const auto* entry = dot_registry_.find(c.codec_id);
    if (!entry || !entry->dot_row || entry->block_size != c.block_size ||
        entry->bytes_per_block != c.bytes_per_block) return nullptr;
    return entry;
  }
  bool has_executable_kernel(std::string_view codec_id) const {
    const QuantEngineContract* c = find_contract(codec_id);
    return c && executable_entry(*c);
  }

  // Verifies block-size & cache-line alignment parity against `QuantCodecRegistry`.
  bool verify_codec_registry_parity(const QuantCodecRegistry& codec_reg,
                                    std::string_view codec_id) const {
    const auto* spec = codec_reg.find_spec(codec_id);
    const QuantEngineContract* contract = find_contract(codec_id);
    if (!spec || !contract) return false;
    if (spec->block_size != contract->block_size) return false;
    if (spec->alignment_bytes != contract->alignment_bytes) return false;
    if (spec->exact_block_bytes && spec->exact_block_bytes != contract->bytes_per_block) return false;
    return true;
  }

  std::vector<std::string> list_contracts() const {
    std::vector<std::string> out;
    out.reserve(contracts_.size());
    for (const auto& kv : contracts_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
  }

  const ExpertDequantDotRegistry& dot_registry() const noexcept { return dot_registry_; }
  ExpertDequantDotRegistry& dot_registry() noexcept { return dot_registry_; }

 private:
  // Borrowed only for the immediate contract lookup; do not retain across registry mutation.
  std::string_view resolve_canonical_view(std::string_view codec_id) const {
    const auto it = strata::common::find_string(aliases_, codec_id);
    return it != aliases_.end() ? std::string_view(it->second) : codec_id;
  }

  void add_builtin(QuantEngineContract c) {
    const std::string key = c.codec_id;
    contracts_[key] = std::move(c);
  }

  void register_builtins() {
    // 1. Standard GGUF K-quants, I-quants, Q8_0, MXFP4, NVFP4 (`engine/src/quant/types.cpp`
    //    and `engine/src/quant/x86/dot_avx512.cpp` / `engine/src/quant/generic.hpp`).
    auto add_gguf = [&](const char* id,
                        const char* sym,
                        StrataGgufTypeId tid,
                        StrataActivationFormat act,
                        uint32_t req_features,
                        bool avx512_dot,
                        bool avx512_x4) {
      QuantEngineContract c{};
      c.codec_id = id;
      c.strata_kernel_symbol = sym;
      c.family = StrataQuantEngineFamily::kGgufDot;
      c.gguf_type_id = tid;
      c.sk_code_id = StrataSkCodeId::kNone;
      c.activation_format = act;
      c.block_size = gguf_block_size(tid);
      c.bytes_per_block = gguf_block_bytes(tid);
      c.alignment_bytes = kStrataCacheLineBytes;
      c.preferred_isa_tier = avx512_dot ? Zen5IsaTier::kAvx512 : Zen5IsaTier::kAvx2;
      c.arith_contract = Zen5ArithContract::kAvx2;
      c.required_zen5_features = req_features;
      c.has_avx512_dot = avx512_dot;
      c.has_avx512_dot_x4 = avx512_x4;
      c.is_custom_codec = false;
      add_builtin(std::move(c));
    };

    add_gguf("Q4_0",    "avx512_q4_0_q8_0",      StrataGgufTypeId::kQ4_0,    StrataActivationFormat::kQ8_0, kZen5Avx512VnniMask, true,  true);
    add_gguf("Q8_0",    "avx512_q8_0_q8_0",      StrataGgufTypeId::kQ8_0,    StrataActivationFormat::kQ8_0, kZen5Avx512VnniMask, true,  true);
    add_gguf("MXFP4_GGUF",   "avx512_mxfp4_q8_0",     StrataGgufTypeId::kMXFP4,   StrataActivationFormat::kQ8_0, kZen5Avx512CoreMask, true,  true);
    add_gguf("NVFP4",   "avx512_nvfp4_q8_0",     StrataGgufTypeId::kNVFP4,   StrataActivationFormat::kQ8_0, kZen5Avx512CoreMask, true,  false);
    add_gguf("IQ4_NL",  "avx512_iq4_nl_q8_0",    StrataGgufTypeId::kIQ4_NL,  StrataActivationFormat::kQ8_0, kZen5Avx512CoreMask, true,  false);
    add_gguf("Q2_K",    "avx2_q2_K_q8_K",        StrataGgufTypeId::kQ2_K,    StrataActivationFormat::kQ8_K, kZen5FeatureAvx2 | kZen5FeatureFma, false, false);
    add_gguf("Q3_K",    "avx2_q3_K_q8_K",        StrataGgufTypeId::kQ3_K,    StrataActivationFormat::kQ8_K, kZen5FeatureAvx2 | kZen5FeatureFma, false, false);
    add_gguf("Q4_K",    "avx512_q4_K_q8_K",      StrataGgufTypeId::kQ4_K,    StrataActivationFormat::kQ8_K, kZen5Avx512VnniMask, true,  true);
    add_gguf("Q5_K",    "avx512_q5_K_q8_K",      StrataGgufTypeId::kQ5_K,    StrataActivationFormat::kQ8_K, kZen5Avx512VnniMask, true,  true);
    add_gguf("Q6_K",    "avx512_q6_K_q8_K",      StrataGgufTypeId::kQ6_K,    StrataActivationFormat::kQ8_K, kZen5Avx512VnniMask, true,  true);
    add_gguf("IQ2_XXS", "avx2_iq2_xxs_q8_K",     StrataGgufTypeId::kIQ2_XXS, StrataActivationFormat::kQ8_K, kZen5FeatureAvx2 | kZen5FeatureFma, false, false);
    add_gguf("IQ2_XS",  "avx2_iq2_xs_q8_K",      StrataGgufTypeId::kIQ2_XS,  StrataActivationFormat::kQ8_K, kZen5FeatureAvx2 | kZen5FeatureFma, false, false);
    add_gguf("IQ2_S",   "avx2_iq2_s_q8_K",       StrataGgufTypeId::kIQ2_S,   StrataActivationFormat::kQ8_K, kZen5FeatureAvx2 | kZen5FeatureFma, false, false);
    add_gguf("IQ3_XXS", "avx512_iq3_xxs_q8_K",   StrataGgufTypeId::kIQ3_XXS, StrataActivationFormat::kQ8_K, kZen5Avx512VnniMask, true,  true);
    add_gguf("IQ3_S",   "avx512_iq3_s_q8_K",     StrataGgufTypeId::kIQ3_S,   StrataActivationFormat::kQ8_K, kZen5Avx512VnniMask, true,  false);
    add_gguf("IQ4_XS",  "avx512_iq4_xs_q8_K",    StrataGgufTypeId::kIQ4_XS,  StrataActivationFormat::kQ8_K, kZen5Avx512VnniMask, true,  true);

    // 2. Native Float / Half / BF16 formats (Zen 5 AVX-512F / AVX-512BF16).
    auto add_float = [&](const char* id,
                         const char* sym,
                         StrataGgufTypeId tid,
                         StrataActivationFormat act,
                         uint32_t req_features) {
      QuantEngineContract c{};
      c.codec_id = id;
      c.strata_kernel_symbol = sym;
      c.family = StrataQuantEngineFamily::kNativeFloat;
      c.gguf_type_id = tid;
      c.sk_code_id = StrataSkCodeId::kNone;
      c.activation_format = act;
      c.block_size = gguf_block_size(tid);
      c.bytes_per_block = gguf_block_bytes(tid);
      c.alignment_bytes = kStrataCacheLineBytes;
      c.preferred_isa_tier = Zen5IsaTier::kAvx512;
      c.arith_contract = Zen5ArithContract::kAvx2;
      c.required_zen5_features = req_features;
      c.has_avx512_dot = true;
      c.has_avx512_dot_x4 = false;
      c.is_custom_codec = false;
      add_builtin(std::move(c));
    };

    add_float("F32",  "sk::avx512::dot_f32",  StrataGgufTypeId::kF32,  StrataActivationFormat::kF32,  kZen5Avx512CoreMask);
    add_float("F16",  "avx512_f16_dot_row",   StrataGgufTypeId::kF16,  StrataActivationFormat::kF16,  kZen5Avx512CoreMask);
    add_float("BF16", "avx512_bf16_dot_row",  StrataGgufTypeId::kBF16, StrataActivationFormat::kBF16, kZen5Avx512Bf16Mask);

    // 3. Strata Native S_K Superblock Codecs (`engine/src/quant/sk_tiers.hpp` & `sk_codecs.hpp`).
    auto add_sk = [&](const char* id, StrataSkCodeId code) {
      QuantEngineContract c{};
      c.codec_id = id;
      c.strata_kernel_symbol = "sk::avx512::dot_sk_q8_1_row";
      c.family = StrataQuantEngineFamily::kStrataSk;
      c.gguf_type_id = StrataGgufTypeId::kNone;
      c.sk_code_id = code;
      c.activation_format = StrataActivationFormat::kQ8_1_G64;
      c.block_size = kStrataSkQk;
      c.bytes_per_block = sk_superblock_bytes(code);
      c.alignment_bytes = kStrataCacheLineBytes;
      c.preferred_isa_tier = Zen5IsaTier::kAvx512;
      c.arith_contract = Zen5ArithContract::kAvx2;
      c.required_zen5_features = kZen5Avx512VnniMask;
      c.has_avx512_dot = true;
      c.has_avx512_dot_x4 = true; // gemm_sk_q8_1 / gemv_paired2_sk_q8_1
      c.is_custom_codec = false;
      add_builtin(std::move(c));
    };

    add_sk("S1_25", StrataSkCodeId::kS1_25);
    add_sk("S1_5",  StrataSkCodeId::kS1_5);
    add_sk("S2_K",  StrataSkCodeId::kS2_K);
    add_sk("S3_K",  StrataSkCodeId::kS3_K);
    add_sk("S4_K",  StrataSkCodeId::kS4_K);
    add_sk("S5_K",  StrataSkCodeId::kS5_K);
    add_sk("S6_K",  StrataSkCodeId::kS6_K);
    add_sk("S8_K",  StrataSkCodeId::kS8_K);

    // Strata v1.1 lossless SF4 (NVFP4 16w) & MX8 (MXFP8 32w) codecs in `sk_tiers.hpp`.
    {
      QuantEngineContract sf4{};
      sf4.codec_id = "SF4";
      sf4.strata_kernel_symbol = "sk::avx512::dot_sf4_f32_row";
      sf4.family = StrataQuantEngineFamily::kStrataSk;
      sf4.sk_code_id = StrataSkCodeId::kSF4;
      sf4.activation_format = StrataActivationFormat::kF32;
      sf4.block_size = 16U;
      sf4.bytes_per_block = 9U; // 8B E2M1 nibbles + 1B E4M3 scale
      sf4.alignment_bytes = kStrataCacheLineBytes;
      sf4.preferred_isa_tier = Zen5IsaTier::kAvx512;
      sf4.arith_contract = Zen5ArithContract::kAvx2;
      sf4.required_zen5_features = kZen5Avx512CoreMask;
      sf4.has_avx512_dot = true;
      add_builtin(std::move(sf4));

      QuantEngineContract mx8{};
      mx8.codec_id = "MX8";
      mx8.strata_kernel_symbol = "sk::avx512::dot_mx8_f32_row";
      mx8.family = StrataQuantEngineFamily::kStrataSk;
      mx8.sk_code_id = StrataSkCodeId::kMX8;
      mx8.activation_format = StrataActivationFormat::kF32;
      mx8.block_size = 32U;
      mx8.bytes_per_block = 33U; // 32B E4M3 weights + 1B UE8M0 scale
      mx8.alignment_bytes = kStrataCacheLineBytes;
      mx8.preferred_isa_tier = Zen5IsaTier::kAvx512;
      mx8.arith_contract = Zen5ArithContract::kAvx2;
      mx8.required_zen5_features = kZen5Avx512CoreMask;
      mx8.has_avx512_dot = true;
      add_builtin(std::move(mx8));
    }

    // The historical NemoChonk CPU registry consumes adjacent nibble
    // pairs (Safetensors MXFP4 and the local fixture packer). GGUF type
    // 39 instead packs the two halves of each block. Identical byte size
    // is not a layout contract; only MXFP4_GGUF owns the GGUF type id.
    {
      auto local=*find_contract("MXFP4_GGUF");
      local.codec_id="MXFP4";
      local.strata_kernel_symbol="nemochonk::dot_row_mxfp4";
      local.gguf_type_id=StrataGgufTypeId::kNone;
      local.family=StrataQuantEngineFamily::kCustomExternal;
      local.activation_format=StrataActivationFormat::kF32;
      local.has_avx512_dot_x4=false;
      add_builtin(std::move(local));
    }

    // 4. Built-in NemoChonk custom-external BlockGTQ_3_0b (already implemented in
    //    `nemochonk_avx512_expert_dispatch.hpp`, zero duplicate math).
    {
      QuantEngineContract gtq{};
      gtq.codec_id = "BlockGTQ_3_0b";
      gtq.strata_kernel_symbol = "nemochonk::dot_row_block_gtq3";
      gtq.family = StrataQuantEngineFamily::kCustomExternal;
      gtq.activation_format = StrataActivationFormat::kF32;
      gtq.block_size = kBlockGtq3BlockSize;
      gtq.bytes_per_block = kBlockGtq3BytesPerBlock;
      gtq.alignment_bytes = kStrataCacheLineBytes;
      gtq.preferred_isa_tier = Zen5IsaTier::kAvx512;
      gtq.arith_contract = Zen5ArithContract::kAvx2;
      gtq.required_zen5_features = kZen5Avx512CoreMask;
      gtq.has_avx512_dot = true;
      gtq.is_custom_codec = false;
      add_builtin(std::move(gtq));
    }

    // 5. Common NemoChonk / GGUF naming aliases.
    aliases_["FP16"] = "F16";
    aliases_["Q4_K_M"] = "Q4_K";
    aliases_["MXFP8"] = "MX8";
  }

  strata::common::OwnedStringMap<QuantEngineContract> contracts_;
  strata::common::OwnedStringMap<std::string> aliases_;
  ExpertDequantDotRegistry dot_registry_;
};

// ============================================================================
// Zen5BridgeDispatchPlan & Deterministic Zen5QuantBridgeExecutor
//
// Delegates cold-expert latent/up/down GEMV (3072 -> 768 -> 4096 -> 3072)
// through the unified `QuantEngineBridgeRegistry` + `Zen5ColdExpertExecutor`
// (`nemochonk_zen5_threadpool.hpp`) with fixed reduction order
// (Delta-KLD = 0.0 across 1/4/8 threads) and zero duplicate codec math.
// ============================================================================

struct Zen5BridgeDispatchPlan {
  bool valid = false;
  std::string canonical_codec_id;
  std::string strata_kernel_symbol;
  StrataQuantEngineFamily family = StrataQuantEngineFamily::kCustomExternal;
  Zen5IsaTier active_isa_tier = Zen5IsaTier::kScalar;
  uint32_t num_threads = kZen5DefaultThreads;
  uint32_t block_size = 0U;
  uint32_t bytes_per_block = 0U;
  uint32_t alignment_bytes = kStrataCacheLineBytes;
  uint64_t in_proj_row_bytes = 0ULL;   // k = model_dim (3072)
  uint64_t up_row_bytes = 0ULL;        // k = latent_dim (768)
  uint64_t down_row_bytes = 0ULL;      // k = hidden_dim (4096)
  uint64_t out_proj_row_bytes = 0ULL;  // k = latent_dim (768)
  uint32_t in_proj_tile_rows = 0U;
  uint32_t up_tile_rows = 0U;
  uint32_t down_tile_rows = 0U;
  uint32_t out_proj_tile_rows = 0U;
};

class Zen5QuantBridgeExecutor {
 public:
  explicit Zen5QuantBridgeExecutor(uint32_t num_threads = kZen5DefaultThreads,
                                   Zen5TilingConfig tiling = Zen5TilingConfig{})
      : executor_(num_threads, tiling) {}

  Zen5QuantBridgeExecutor(const Zen5QuantBridgeExecutor&) = delete;
  Zen5QuantBridgeExecutor& operator=(const Zen5QuantBridgeExecutor&) = delete;
  Zen5QuantBridgeExecutor(Zen5QuantBridgeExecutor&&) = delete;
  Zen5QuantBridgeExecutor& operator=(Zen5QuantBridgeExecutor&&) = delete;

  ~Zen5QuantBridgeExecutor() = default;

  uint32_t num_threads() const noexcept { return executor_.num_threads(); }
  uint64_t dispatch_count() const noexcept { return executor_.dispatch_count(); }
  const Zen5TilingConfig& tiling_config() const noexcept { return executor_.tiling_config(); }
  const Zen5ColdExpertExecutor& cold_executor() const noexcept { return executor_; }

  // Builds a validated Zen 5 dispatch plan for the full 3072 -> 768 -> 4096 -> 3072
  // cold-expert bottleneck pipeline without executing any weights.
  Zen5BridgeDispatchPlan build_dispatch_plan(
      const QuantEngineBridgeRegistry& bridge,
      std::string_view codec_id,
      const FullMoeColdExpertDims& dims = FullMoeColdExpertDims{}) const {
    Zen5BridgeDispatchPlan plan{};
    const QuantEngineContract* c = bridge.find_contract(codec_id);
    if (!c || dims.model_dim == 0U || dims.latent_dim == 0U || dims.hidden_dim == 0U) {
      return plan;
    }

    bool ovf = false;
    const uint64_t in_bytes = strata_exact_row_bytes(*c, dims.model_dim, &ovf);
    const uint64_t up_bytes = strata_exact_row_bytes(*c, dims.latent_dim, &ovf);
    const uint64_t down_bytes = strata_exact_row_bytes(*c, dims.hidden_dim, &ovf);
    const uint64_t out_bytes = strata_exact_row_bytes(*c, dims.latent_dim, &ovf);
    if (ovf || in_bytes == 0ULL || up_bytes == 0ULL || down_bytes == 0ULL || out_bytes == 0ULL) {
      return plan;
    }

    const uint32_t threads = executor_.num_threads();
    const Zen5TilingConfig& cfg = executor_.tiling_config();

    plan.valid = true;
    plan.canonical_codec_id = c->codec_id;
    plan.strata_kernel_symbol = c->strata_kernel_symbol;
    plan.family = c->family;
    plan.active_isa_tier = detect_compile_time_isa_tier();
    plan.num_threads = threads;
    plan.block_size = c->block_size;
    plan.bytes_per_block = c->bytes_per_block;
    plan.alignment_bytes = c->alignment_bytes;
    plan.in_proj_row_bytes = in_bytes;
    plan.up_row_bytes = up_bytes;
    plan.down_row_bytes = down_bytes;
    plan.out_proj_row_bytes = out_bytes;
    plan.in_proj_tile_rows = compute_l3_row_tile(
        in_bytes, static_cast<uint64_t>(dims.model_dim) * sizeof(float), threads, cfg);
    plan.up_tile_rows = compute_l3_row_tile(
        up_bytes, static_cast<uint64_t>(dims.latent_dim) * sizeof(float), threads, cfg);
    plan.down_tile_rows = compute_l3_row_tile(
        down_bytes, static_cast<uint64_t>(dims.hidden_dim) * sizeof(float), threads, cfg);
    plan.out_proj_tile_rows = compute_l3_row_tile(
        out_bytes, static_cast<uint64_t>(dims.latent_dim) * sizeof(float), threads, cfg);
    return plan;
  }

  // Delegates L3-tiled quantized GEMV through the bridge contract & Zen5ColdExpertExecutor.
  bool gemv_tiled(const QuantEngineBridgeRegistry& bridge,
                  std::string_view codec_id,
                  const uint8_t* matrix_weights,
                  uint64_t row_stride_bytes_override,
                  const float* act,
                  float* out,
                  uint32_t rows,
                  uint32_t k) {
    const QuantEngineContract* c = bridge.find_contract(codec_id);
    if (!c) return false;
    const auto* entry = bridge.executable_entry(*c);
    return executor_.gemv_tiled_resolved(entry, matrix_weights, row_stride_bytes_override,
                                         act, out, rows, k);
  }

  // Delegates bottleneck cold-expert FFN (latent -> hidden -> latent) with fixed reduction order.
  bool execute_cold_experts_latent(const QuantEngineBridgeRegistry& bridge,
                                   std::string_view codec_id,
                                   const RoutedExpertPick* picks,
                                   uint32_t num_picks,
                                   const BottleneckExpertWeights* expert_weights_table,
                                   uint32_t num_experts_in_table,
                                   const float* x_latent,
                                   float* y_latent_accum,
                                   const BottleneckExpertDims& dims = BottleneckExpertDims{},
                                   bool zero_init_output = true) {
    const QuantEngineContract* c = bridge.find_contract(codec_id);
    if (!c) return false;
    const auto* entry = num_picks ? bridge.executable_entry(*c) : nullptr;
    if (num_picks && !entry) return false;
    return executor_.execute_cold_experts_latent_resolved(
        entry, picks, num_picks, expert_weights_table,
        num_experts_in_table, x_latent, y_latent_accum, dims, zero_init_output);
  }

  // Delegates full end-to-end NemoChonk-95B cold-expert MoE pipeline:
  //   model_dim (3072) -> latent_dim (768) -> hidden_dim (4096) -> latent_dim (768) -> model_dim (3072)
  // Bit-identical IEEE-754 output (Delta-KLD = 0.0) across 1/4/8 threads.
  bool execute_cold_experts_full(const QuantEngineBridgeRegistry& bridge,
                                 std::string_view codec_id,
                                 const FullMoeProjectionWeights& proj_weights,
                                 const RoutedExpertPick* picks,
                                 uint32_t num_picks,
                                 const BottleneckExpertWeights* expert_weights_table,
                                 uint32_t num_experts_in_table,
                                 const float* x_model,
                                 float* y_model_out,
                                 const FullMoeColdExpertDims& dims = FullMoeColdExpertDims{}) {
    const QuantEngineContract* c = bridge.find_contract(codec_id);
    if (!c) return false;
    const auto* entry = num_picks ? bridge.executable_entry(*c) : nullptr;
    if (num_picks && !entry) return false;
    return executor_.execute_cold_experts_full_resolved(
        entry, proj_weights, picks, num_picks,
        expert_weights_table, num_experts_in_table, x_model, y_model_out, dims);
  }

 private:
  Zen5ColdExpertExecutor executor_;
};

// ============================================================================
// Phase 10: Zen 5 AVX-512 VBMI + VNNI Cold-Expert Kernels
//           (IQ3_XXS / IQ2_S / Q4_K against Q8_K Activations)
//
// Guarded by `#if defined(__AVX512F__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__)`
// with portable C++20 scalar fallback for bit-accurate parity (max_abs < 1e-4f)
// on non-AVX-512 CI VMs and full 512-bit execution on Ryzen 7 9700X (-march=znver5).
// Uses `_mm512_permutexvar_epi8` (vpermb) 64-byte grid LUT expansion,
// `_mm512_dpbusd_epi32` (vpdpbusd) UINT8xINT8 VNNI dot products, 4-accumulator
// unrolling, and 128-byte-ahead `_mm_prefetch(..., _MM_HINT_NTA)` streaming
// to prevent L3 cache pollution on DDR5-5600 cold-expert sweeps.
// ============================================================================

inline constexpr uint32_t kZen5QuantSuperblockElems = 256U;
inline constexpr size_t kZen5NtaPrefetchAheadBytes = 128U;

inline constexpr bool zen5_vbmi_vnni_fast_path_enabled() noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
  return true;
#else
  return false;
#endif
}

// Thin delegate to prefetch_cold_expert_nta() (128 B ahead, bounds-checked).
inline bool prefetch_zen5_cold_expert_nta(const uint8_t* base,
                                          size_t current_offset,
                                          size_t total_bytes) noexcept {
  return prefetch_cold_expert_nta(base, current_offset, total_bytes, kZen5NtaPrefetchAheadBytes);
}

// Exact GGUF Q8_K activation block (256 elements, 292 bytes).
struct BlockQ8K {
  float d = 0.0f;
  int8_t qs[256]{};
  int16_t bsums[16]{};
};
static_assert(sizeof(BlockQ8K) == kStrataBlockQ8_KBytes);

// Exact GGUF IQ3_XXS weight superblock (256 elements, 98 bytes).
// qs[0..63]: 64 packed 8-bit grid indices into iq3xxs_grid[256] (4 weights/byte).
// qs[64..95]: 8x uint32_t aux words (bits 28..31 = 4-bit sub-block scale,
//             bits 0..27 = 4x 7-bit even-parity sign indices).
struct BlockIQ3XXS {
  uint16_t d = 0U;
  uint8_t qs[96]{};
};
static_assert(sizeof(BlockIQ3XXS) == 98U);

// Exact GGUF IQ2_S weight superblock (256 elements, 82 bytes).
// qs[0..31]: 32 low grid-index bytes (8 weights/byte via iq2s_grid[1024]).
// qs[32..63]: 32 explicit sign-bit bytes (256 sign bits).
// qh[0..7]: 2 high grid-index bits per 8-weight group (non-overlapping).
// scales[0..7]: 16x 4-bit sub-block scales (2 per byte, 16 weights/sub-block).
struct BlockIQ2S {
  uint16_t d = 0U;
  uint8_t qs[64]{};
  uint8_t qh[8]{};
  uint8_t scales[8]{};
};
static_assert(sizeof(BlockIQ2S) == 82U);

// Exact GGUF Q4_K weight superblock (256 elements, 144 bytes).
struct BlockQ4K {
  uint16_t d = 0U;
  uint16_t dmin = 0U;
  uint8_t scales[12]{};
  uint8_t qs[128]{};
};
static_assert(sizeof(BlockQ4K) == 144U);

// Canonical GGUF IQ3_XXS 256-entry 4-weight magnitude codebook (uint32_t = 4x uint8_t).
alignas(64) inline constexpr std::array<uint32_t, 256> kGgufIq3XxsGrid = {
    0x04040404U, 0x04040414U, 0x04040424U, 0x04040c0cU, 0x04040c1cU, 0x04040c3eU, 0x04041404U, 0x04041414U,
    0x04041c0cU, 0x04042414U, 0x04043e1cU, 0x04043e2cU, 0x040c040cU, 0x040c041cU, 0x040c0c04U, 0x040c0c14U,
    0x040c140cU, 0x040c142cU, 0x040c1c04U, 0x040c1c14U, 0x040c240cU, 0x040c2c24U, 0x040c3e04U, 0x04140404U,
    0x04140414U, 0x04140424U, 0x04140c0cU, 0x04141404U, 0x04141414U, 0x04141c0cU, 0x04141c1cU, 0x04141c3eU,
    0x04142c0cU, 0x04142c3eU, 0x04143e2cU, 0x041c040cU, 0x041c043eU, 0x041c0c04U, 0x041c0c14U, 0x041c142cU,
    0x041c3e04U, 0x04240c1cU, 0x04241c3eU, 0x04242424U, 0x04242c3eU, 0x04243e1cU, 0x04243e2cU, 0x042c040cU,
    0x042c043eU, 0x042c1c14U, 0x042c2c14U, 0x04341c2cU, 0x04343424U, 0x043e0c04U, 0x043e0c24U, 0x043e0c34U,
    0x043e241cU, 0x043e340cU, 0x0c04040cU, 0x0c04041cU, 0x0c040c04U, 0x0c040c14U, 0x0c04140cU, 0x0c04141cU,
    0x0c041c04U, 0x0c041c14U, 0x0c041c24U, 0x0c04243eU, 0x0c042c04U, 0x0c0c0404U, 0x0c0c0414U, 0x0c0c0c0cU,
    0x0c0c1404U, 0x0c0c1414U, 0x0c14040cU, 0x0c14041cU, 0x0c140c04U, 0x0c140c14U, 0x0c14140cU, 0x0c141c04U,
    0x0c143e14U, 0x0c1c0404U, 0x0c1c0414U, 0x0c1c1404U, 0x0c1c1c0cU, 0x0c1c2434U, 0x0c1c3434U, 0x0c24040cU,
    0x0c24042cU, 0x0c242c04U, 0x0c2c1404U, 0x0c2c1424U, 0x0c2c2434U, 0x0c2c3e0cU, 0x0c34042cU, 0x0c3e1414U,
    0x0c3e2404U, 0x14040404U, 0x14040414U, 0x14040c0cU, 0x14040c1cU, 0x14041404U, 0x14041414U, 0x14041434U,
    0x14041c0cU, 0x14042414U, 0x140c040cU, 0x140c041cU, 0x140c042cU, 0x140c0c04U, 0x140c0c14U, 0x140c140cU,
    0x140c1c04U, 0x140c341cU, 0x140c343eU, 0x140c3e04U, 0x14140404U, 0x14140414U, 0x14140c0cU, 0x14140c3eU,
    0x14141404U, 0x14141414U, 0x14141c3eU, 0x14142404U, 0x14142c2cU, 0x141c040cU, 0x141c0c04U, 0x141c0c24U,
    0x141c3e04U, 0x141c3e24U, 0x14241c2cU, 0x14242c1cU, 0x142c041cU, 0x142c143eU, 0x142c240cU, 0x142c3e24U,
    0x143e040cU, 0x143e041cU, 0x143e0c34U, 0x143e242cU, 0x1c04040cU, 0x1c040c04U, 0x1c040c14U, 0x1c04140cU,
    0x1c04141cU, 0x1c042c04U, 0x1c04342cU, 0x1c043e14U, 0x1c0c0404U, 0x1c0c0414U, 0x1c0c1404U, 0x1c0c1c0cU,
    0x1c0c2424U, 0x1c0c2434U, 0x1c14040cU, 0x1c14041cU, 0x1c140c04U, 0x1c14142cU, 0x1c142c14U, 0x1c143e14U,
    0x1c1c0c0cU, 0x1c1c1c1cU, 0x1c241c04U, 0x1c24243eU, 0x1c243e14U, 0x1c2c0404U, 0x1c2c0434U, 0x1c2c1414U,
    0x1c2c2c2cU, 0x1c340c24U, 0x1c341c34U, 0x1c34341cU, 0x1c3e1c1cU, 0x1c3e3404U, 0x24040424U, 0x24040c3eU,
    0x24041c2cU, 0x24041c3eU, 0x24042c1cU, 0x24042c3eU, 0x240c3e24U, 0x24141404U, 0x24141c3eU, 0x24142404U,
    0x24143404U, 0x24143434U, 0x241c043eU, 0x241c242cU, 0x24240424U, 0x24242c0cU, 0x24243424U, 0x242c142cU,
    0x242c241cU, 0x242c3e04U, 0x243e042cU, 0x243e0c04U, 0x243e0c14U, 0x243e1c04U, 0x2c040c14U, 0x2c04240cU,
    0x2c043e04U, 0x2c0c0404U, 0x2c0c0434U, 0x2c0c1434U, 0x2c0c2c2cU, 0x2c140c24U, 0x2c141c14U, 0x2c143e14U,
    0x2c1c0414U, 0x2c1c2c1cU, 0x2c240c04U, 0x2c24141cU, 0x2c24143eU, 0x2c243e14U, 0x2c2c0414U, 0x2c2c1c0cU,
    0x2c342c04U, 0x2c3e1424U, 0x2c3e2414U, 0x34041424U, 0x34042424U, 0x34042434U, 0x34043424U, 0x340c140cU,
    0x340c340cU, 0x34140c3eU, 0x34143424U, 0x341c1c04U, 0x341c1c34U, 0x34242424U, 0x342c042cU, 0x342c2c14U,
    0x34341c1cU, 0x343e041cU, 0x343e140cU, 0x3e04041cU, 0x3e04042cU, 0x3e04043eU, 0x3e040c04U, 0x3e041c14U,
    0x3e042c14U, 0x3e0c1434U, 0x3e0c2404U, 0x3e140c14U, 0x3e14242cU, 0x3e142c14U, 0x3e1c0404U, 0x3e1c0c2cU,
    0x3e1c1c1cU, 0x3e1c3404U, 0x3e24140cU, 0x3e24240cU, 0x3e2c0404U, 0x3e2c0414U, 0x3e2c1424U, 0x3e341c04U,
};

// Canonical GGUF IQ2_S 1024-entry 8-weight magnitude codebook (uint64_t = 8x uint8_t).
alignas(64) inline constexpr std::array<uint64_t, 1024> kGgufIq2SGrid = {
    0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL,
    0x0808080808082b2bULL, 0x0808080808190819ULL, 0x0808080808191908ULL, 0x080808080819192bULL,
    0x0808080808192b19ULL, 0x08080808082b0808ULL, 0x08080808082b082bULL, 0x08080808082b1919ULL,
    0x08080808082b2b08ULL, 0x0808080819080819ULL, 0x0808080819081908ULL, 0x080808081908192bULL,
    0x0808080819082b19ULL, 0x0808080819190808ULL, 0x080808081919082bULL, 0x0808080819191919ULL,
    0x0808080819192b08ULL, 0x08080808192b0819ULL, 0x08080808192b1908ULL, 0x08080808192b192bULL,
    0x08080808192b2b19ULL, 0x080808082b080808ULL, 0x080808082b08082bULL, 0x080808082b081919ULL,
    0x080808082b082b08ULL, 0x080808082b190819ULL, 0x080808082b191908ULL, 0x080808082b2b0808ULL,
    0x080808082b2b1919ULL, 0x080808082b2b2b2bULL, 0x0808081908080819ULL, 0x0808081908081908ULL,
    0x080808190808192bULL, 0x0808081908082b19ULL, 0x0808081908190808ULL, 0x080808190819082bULL,
    0x0808081908191919ULL, 0x0808081908192b08ULL, 0x08080819082b0819ULL, 0x08080819082b1908ULL,
    0x0808081919080808ULL, 0x080808191908082bULL, 0x0808081919081919ULL, 0x0808081919082b08ULL,
    0x0808081919190819ULL, 0x0808081919191908ULL, 0x080808191919192bULL, 0x0808081919192b19ULL,
    0x08080819192b0808ULL, 0x08080819192b1919ULL, 0x08080819192b2b08ULL, 0x080808192b080819ULL,
    0x080808192b081908ULL, 0x080808192b190808ULL, 0x080808192b19082bULL, 0x080808192b191919ULL,
    0x080808192b2b0819ULL, 0x080808192b2b1908ULL, 0x0808082b08080808ULL, 0x0808082b0808082bULL,
    0x0808082b08081919ULL, 0x0808082b08082b08ULL, 0x0808082b08190819ULL, 0x0808082b08191908ULL,
    0x0808082b082b0808ULL, 0x0808082b082b2b2bULL, 0x0808082b19080819ULL, 0x0808082b19081908ULL,
    0x0808082b1908192bULL, 0x0808082b19082b19ULL, 0x0808082b19190808ULL, 0x0808082b19191919ULL,
    0x0808082b2b080808ULL, 0x0808082b2b081919ULL, 0x0808082b2b082b2bULL, 0x0808082b2b191908ULL,
    0x0808082b2b2b082bULL, 0x0808190808080819ULL, 0x0808190808081908ULL, 0x080819080808192bULL,
    0x0808190808082b19ULL, 0x0808190808190808ULL, 0x080819080819082bULL, 0x0808190808191919ULL,
    0x0808190808192b08ULL, 0x08081908082b0819ULL, 0x08081908082b1908ULL, 0x08081908082b192bULL,
    0x08081908082b2b19ULL, 0x0808190819080808ULL, 0x080819081908082bULL, 0x0808190819081919ULL,
    0x0808190819082b08ULL, 0x0808190819082b2bULL, 0x0808190819190819ULL, 0x0808190819191908ULL,
    0x080819081919192bULL, 0x0808190819192b19ULL, 0x08081908192b0808ULL, 0x08081908192b082bULL,
    0x08081908192b1919ULL, 0x080819082b080819ULL, 0x080819082b081908ULL, 0x080819082b08192bULL,
    0x080819082b082b19ULL, 0x080819082b190808ULL, 0x080819082b191919ULL, 0x080819082b192b08ULL,
    0x080819082b2b0819ULL, 0x080819082b2b1908ULL, 0x0808191908080808ULL, 0x080819190808082bULL,
    0x0808191908081919ULL, 0x0808191908082b08ULL, 0x0808191908082b2bULL, 0x0808191908190819ULL,
    0x0808191908191908ULL, 0x080819190819192bULL, 0x0808191908192b19ULL, 0x08081919082b0808ULL,
    0x08081919082b1919ULL, 0x08081919082b2b08ULL, 0x0808191919080819ULL, 0x0808191919081908ULL,
    0x080819191908192bULL, 0x0808191919082b19ULL, 0x0808191919190808ULL, 0x080819191919082bULL,
    0x0808191919191919ULL, 0x0808191919192b08ULL, 0x08081919192b0819ULL, 0x08081919192b1908ULL,
    0x080819192b080808ULL, 0x080819192b08082bULL, 0x080819192b081919ULL, 0x080819192b082b08ULL,
    0x080819192b190819ULL, 0x080819192b191908ULL, 0x080819192b2b0808ULL, 0x0808192b08080819ULL,
    0x0808192b08081908ULL, 0x0808192b0808192bULL, 0x0808192b08082b19ULL, 0x0808192b08190808ULL,
    0x0808192b08191919ULL, 0x0808192b19080808ULL, 0x0808192b19081919ULL, 0x0808192b19082b08ULL,
    0x0808192b19190819ULL, 0x0808192b19191908ULL, 0x0808192b192b0808ULL, 0x0808192b2b080819ULL,
    0x0808192b2b081908ULL, 0x0808192b2b190808ULL, 0x08082b0808080808ULL, 0x08082b080808082bULL,
    0x08082b0808081919ULL, 0x08082b0808082b08ULL, 0x08082b0808190819ULL, 0x08082b0808191908ULL,
    0x08082b080819192bULL, 0x08082b0808192b19ULL, 0x08082b08082b0808ULL, 0x08082b08082b1919ULL,
    0x08082b08082b2b2bULL, 0x08082b0819080819ULL, 0x08082b0819081908ULL, 0x08082b081908192bULL,
    0x08082b0819082b19ULL, 0x08082b0819190808ULL, 0x08082b081919082bULL, 0x08082b0819191919ULL,
    0x08082b0819192b08ULL, 0x08082b08192b0819ULL, 0x08082b08192b1908ULL, 0x08082b082b080808ULL,
    0x08082b082b081919ULL, 0x08082b082b191908ULL, 0x08082b082b2b2b2bULL, 0x08082b1908080819ULL,
    0x08082b1908081908ULL, 0x08082b1908190808ULL, 0x08082b190819082bULL, 0x08082b1908191919ULL,
    0x08082b1908192b08ULL, 0x08082b19082b0819ULL, 0x08082b1919080808ULL, 0x08082b1919081919ULL,
    0x08082b1919082b08ULL, 0x08082b1919190819ULL, 0x08082b1919191908ULL, 0x08082b19192b0808ULL,
    0x08082b192b080819ULL, 0x08082b192b190808ULL, 0x08082b2b08080808ULL, 0x08082b2b08190819ULL,
    0x08082b2b08191908ULL, 0x08082b2b082b082bULL, 0x08082b2b082b2b08ULL, 0x08082b2b082b2b2bULL,
    0x08082b2b19190808ULL, 0x08082b2b2b192b19ULL, 0x0819080808080819ULL, 0x0819080808081908ULL,
    0x081908080808192bULL, 0x0819080808082b19ULL, 0x0819080808190808ULL, 0x081908080819082bULL,
    0x0819080808191919ULL, 0x0819080808192b08ULL, 0x08190808082b0819ULL, 0x08190808082b1908ULL,
    0x08190808082b192bULL, 0x0819080819080808ULL, 0x081908081908082bULL, 0x0819080819081919ULL,
    0x0819080819082b08ULL, 0x0819080819190819ULL, 0x0819080819191908ULL, 0x081908081919192bULL,
    0x0819080819192b19ULL, 0x08190808192b0808ULL, 0x08190808192b082bULL, 0x08190808192b1919ULL,
    0x08190808192b2b08ULL, 0x081908082b080819ULL, 0x081908082b081908ULL, 0x081908082b08192bULL,
    0x081908082b190808ULL, 0x081908082b191919ULL, 0x081908082b192b08ULL, 0x081908082b2b0819ULL,
    0x081908082b2b1908ULL, 0x0819081908080808ULL, 0x081908190808082bULL, 0x0819081908081919ULL,
    0x0819081908082b08ULL, 0x0819081908082b2bULL, 0x0819081908190819ULL, 0x0819081908191908ULL,
    0x081908190819192bULL, 0x0819081908192b19ULL, 0x08190819082b0808ULL, 0x08190819082b082bULL,
    0x08190819082b1919ULL, 0x08190819082b2b08ULL, 0x0819081919080819ULL, 0x0819081919081908ULL,
    0x081908191908192bULL, 0x0819081919082b19ULL, 0x0819081919190808ULL, 0x081908191919082bULL,
    0x0819081919191919ULL, 0x0819081919192b08ULL, 0x08190819192b0819ULL, 0x08190819192b1908ULL,
    0x081908192b080808ULL, 0x081908192b08082bULL, 0x081908192b081919ULL, 0x081908192b082b08ULL,
    0x081908192b190819ULL, 0x081908192b191908ULL, 0x0819082b08080819ULL, 0x0819082b08081908ULL,
    0x0819082b08082b19ULL, 0x0819082b08190808ULL, 0x0819082b08191919ULL, 0x0819082b082b0819ULL,
    0x0819082b082b1908ULL, 0x0819082b19080808ULL, 0x0819082b19081919ULL, 0x0819082b19190819ULL,
    0x0819082b19191908ULL, 0x0819082b2b080819ULL, 0x0819082b2b081908ULL, 0x0819082b2b190808ULL,
    0x0819190808080808ULL, 0x081919080808082bULL, 0x0819190808081919ULL, 0x0819190808082b08ULL,
    0x0819190808190819ULL, 0x0819190808191908ULL, 0x081919080819192bULL, 0x0819190808192b19ULL,
    0x08191908082b0808ULL, 0x08191908082b1919ULL, 0x08191908082b2b08ULL, 0x0819190819080819ULL,
    0x0819190819081908ULL, 0x081919081908192bULL, 0x0819190819082b19ULL, 0x0819190819190808ULL,
    0x081919081919082bULL, 0x0819190819191919ULL, 0x0819190819192b08ULL, 0x08191908192b0819ULL,
    0x08191908192b1908ULL, 0x081919082b080808ULL, 0x081919082b08082bULL, 0x081919082b081919ULL,
    0x081919082b082b08ULL, 0x081919082b190819ULL, 0x081919082b191908ULL, 0x081919082b2b0808ULL,
    0x0819191908080819ULL, 0x0819191908081908ULL, 0x081919190808192bULL, 0x0819191908082b19ULL,
    0x0819191908190808ULL, 0x081919190819082bULL, 0x0819191908191919ULL, 0x0819191908192b08ULL,
    0x08191919082b0819ULL, 0x08191919082b1908ULL, 0x0819191919080808ULL, 0x081919191908082bULL,
    0x0819191919081919ULL, 0x0819191919082b08ULL, 0x0819191919190819ULL, 0x0819191919191908ULL,
    0x08191919192b0808ULL, 0x081919192b080819ULL, 0x081919192b081908ULL, 0x081919192b190808ULL,
    0x0819192b08080808ULL, 0x0819192b08081919ULL, 0x0819192b08082b08ULL, 0x0819192b08190819ULL,
    0x0819192b08191908ULL, 0x0819192b082b0808ULL, 0x0819192b19080819ULL, 0x0819192b19081908ULL,
    0x0819192b19190808ULL, 0x0819192b2b080808ULL, 0x0819192b2b2b2b2bULL, 0x08192b0808080819ULL,
    0x08192b0808081908ULL, 0x08192b080808192bULL, 0x08192b0808082b19ULL, 0x08192b0808190808ULL,
    0x08192b0808191919ULL, 0x08192b0808192b08ULL, 0x08192b08082b0819ULL, 0x08192b0819080808ULL,
    0x08192b081908082bULL, 0x08192b0819081919ULL, 0x08192b0819082b08ULL, 0x08192b0819190819ULL,
    0x08192b0819191908ULL, 0x08192b08192b0808ULL, 0x08192b082b080819ULL, 0x08192b082b081908ULL,
    0x08192b1908080808ULL, 0x08192b190808082bULL, 0x08192b1908081919ULL, 0x08192b1908082b08ULL,
    0x08192b1908190819ULL, 0x08192b1908191908ULL, 0x08192b19082b0808ULL, 0x08192b1919080819ULL,
    0x08192b1919081908ULL, 0x08192b1919190808ULL, 0x08192b19192b2b19ULL, 0x08192b192b2b082bULL,
    0x08192b2b08081908ULL, 0x08192b2b08190808ULL, 0x08192b2b19080808ULL, 0x08192b2b1919192bULL,
    0x082b080808080808ULL, 0x082b08080808082bULL, 0x082b080808081919ULL, 0x082b080808082b08ULL,
    0x082b080808190819ULL, 0x082b080808191908ULL, 0x082b08080819192bULL, 0x082b080808192b19ULL,
    0x082b0808082b0808ULL, 0x082b0808082b1919ULL, 0x082b0808082b2b2bULL, 0x082b080819080819ULL,
    0x082b080819081908ULL, 0x082b080819190808ULL, 0x082b08081919082bULL, 0x082b080819191919ULL,
    0x082b0808192b1908ULL, 0x082b08082b080808ULL, 0x082b08082b082b2bULL, 0x082b08082b191908ULL,
    0x082b08082b2b2b2bULL, 0x082b081908080819ULL, 0x082b081908081908ULL, 0x082b081908190808ULL,
    0x082b08190819082bULL, 0x082b081908191919ULL, 0x082b0819082b0819ULL, 0x082b081919080808ULL,
    0x082b08191908082bULL, 0x082b081919081919ULL, 0x082b081919190819ULL, 0x082b081919191908ULL,
    0x082b0819192b0808ULL, 0x082b08192b080819ULL, 0x082b08192b081908ULL, 0x082b08192b190808ULL,
    0x082b082b08080808ULL, 0x082b082b08082b2bULL, 0x082b082b082b082bULL, 0x082b082b082b2b08ULL,
    0x082b082b082b2b2bULL, 0x082b082b19081908ULL, 0x082b082b19190808ULL, 0x082b082b2b082b08ULL,
    0x082b082b2b082b2bULL, 0x082b082b2b2b2b08ULL, 0x082b190808080819ULL, 0x082b190808081908ULL,
    0x082b19080808192bULL, 0x082b190808082b19ULL, 0x082b190808190808ULL, 0x082b190808191919ULL,
    0x082b190808192b08ULL, 0x082b1908082b0819ULL, 0x082b1908082b1908ULL, 0x082b190819080808ULL,
    0x082b19081908082bULL, 0x082b190819081919ULL, 0x082b190819082b08ULL, 0x082b190819190819ULL,
    0x082b190819191908ULL, 0x082b1908192b0808ULL, 0x082b19082b080819ULL, 0x082b19082b081908ULL,
    0x082b19082b190808ULL, 0x082b191908080808ULL, 0x082b191908081919ULL, 0x082b191908082b08ULL,
    0x082b191908190819ULL, 0x082b191908191908ULL, 0x082b1919082b0808ULL, 0x082b191919080819ULL,
    0x082b191919081908ULL, 0x082b191919190808ULL, 0x082b1919192b192bULL, 0x082b19192b080808ULL,
    0x082b192b08080819ULL, 0x082b192b08081908ULL, 0x082b192b08190808ULL, 0x082b192b19080808ULL,
    0x082b192b19192b19ULL, 0x082b2b0808080808ULL, 0x082b2b0808081919ULL, 0x082b2b0808190819ULL,
    0x082b2b0808191908ULL, 0x082b2b0819080819ULL, 0x082b2b0819081908ULL, 0x082b2b0819190808ULL,
    0x082b2b082b082b2bULL, 0x082b2b082b2b2b2bULL, 0x082b2b1908080819ULL, 0x082b2b1908081908ULL,
    0x082b2b1908190808ULL, 0x082b2b192b191919ULL, 0x082b2b2b08082b2bULL, 0x082b2b2b082b082bULL,
    0x082b2b2b192b1908ULL, 0x082b2b2b2b082b08ULL, 0x082b2b2b2b082b2bULL, 0x1908080808080819ULL,
    0x1908080808081908ULL, 0x190808080808192bULL, 0x1908080808082b19ULL, 0x1908080808190808ULL,
    0x190808080819082bULL, 0x1908080808191919ULL, 0x1908080808192b08ULL, 0x1908080808192b2bULL,
    0x19080808082b0819ULL, 0x19080808082b1908ULL, 0x19080808082b192bULL, 0x1908080819080808ULL,
    0x190808081908082bULL, 0x1908080819081919ULL, 0x1908080819082b08ULL, 0x1908080819082b2bULL,
    0x1908080819190819ULL, 0x1908080819191908ULL, 0x190808081919192bULL, 0x1908080819192b19ULL,
    0x19080808192b0808ULL, 0x19080808192b082bULL, 0x19080808192b1919ULL, 0x190808082b080819ULL,
    0x190808082b081908ULL, 0x190808082b190808ULL, 0x190808082b191919ULL, 0x190808082b192b08ULL,
    0x190808082b2b0819ULL, 0x190808082b2b1908ULL, 0x1908081908080808ULL, 0x190808190808082bULL,
    0x1908081908081919ULL, 0x1908081908082b08ULL, 0x1908081908190819ULL, 0x1908081908191908ULL,
    0x190808190819192bULL, 0x1908081908192b19ULL, 0x19080819082b0808ULL, 0x19080819082b082bULL,
    0x19080819082b1919ULL, 0x1908081919080819ULL, 0x1908081919081908ULL, 0x190808191908192bULL,
    0x1908081919082b19ULL, 0x1908081919190808ULL, 0x190808191919082bULL, 0x1908081919191919ULL,
    0x1908081919192b08ULL, 0x19080819192b0819ULL, 0x19080819192b1908ULL, 0x190808192b080808ULL,
    0x190808192b08082bULL, 0x190808192b081919ULL, 0x190808192b082b08ULL, 0x190808192b190819ULL,
    0x190808192b191908ULL, 0x190808192b2b0808ULL, 0x1908082b08080819ULL, 0x1908082b08081908ULL,
    0x1908082b08190808ULL, 0x1908082b0819082bULL, 0x1908082b08191919ULL, 0x1908082b08192b08ULL,
    0x1908082b082b1908ULL, 0x1908082b19080808ULL, 0x1908082b19081919ULL, 0x1908082b19082b08ULL,
    0x1908082b19190819ULL, 0x1908082b19191908ULL, 0x1908082b192b0808ULL, 0x1908082b2b080819ULL,
    0x1908082b2b081908ULL, 0x1908190808080808ULL, 0x190819080808082bULL, 0x1908190808081919ULL,
    0x1908190808082b08ULL, 0x1908190808082b2bULL, 0x1908190808190819ULL, 0x1908190808191908ULL,
    0x190819080819192bULL, 0x1908190808192b19ULL, 0x19081908082b0808ULL, 0x19081908082b082bULL,
    0x19081908082b1919ULL, 0x19081908082b2b08ULL, 0x1908190819080819ULL, 0x1908190819081908ULL,
    0x190819081908192bULL, 0x1908190819082b19ULL, 0x1908190819190808ULL, 0x190819081919082bULL,
    0x1908190819191919ULL, 0x1908190819192b08ULL, 0x19081908192b0819ULL, 0x19081908192b1908ULL,
    0x190819082b080808ULL, 0x190819082b08082bULL, 0x190819082b081919ULL, 0x190819082b082b08ULL,
    0x190819082b190819ULL, 0x190819082b191908ULL, 0x190819082b2b0808ULL, 0x1908191908080819ULL,
    0x1908191908081908ULL, 0x190819190808192bULL, 0x1908191908082b19ULL, 0x1908191908190808ULL,
    0x190819190819082bULL, 0x1908191908191919ULL, 0x1908191908192b08ULL, 0x19081919082b0819ULL,
    0x19081919082b1908ULL, 0x1908191919080808ULL, 0x190819191908082bULL, 0x1908191919081919ULL,
    0x1908191919082b08ULL, 0x1908191919190819ULL, 0x1908191919191908ULL, 0x19081919192b0808ULL,
    0x19081919192b2b2bULL, 0x190819192b080819ULL, 0x190819192b081908ULL, 0x190819192b190808ULL,
    0x1908192b08080808ULL, 0x1908192b0808082bULL, 0x1908192b08081919ULL, 0x1908192b08082b08ULL,
    0x1908192b08190819ULL, 0x1908192b08191908ULL, 0x1908192b082b0808ULL, 0x1908192b19080819ULL,
    0x1908192b19081908ULL, 0x1908192b19190808ULL, 0x1908192b2b080808ULL, 0x1908192b2b2b1919ULL,
    0x19082b0808080819ULL, 0x19082b0808081908ULL, 0x19082b0808082b19ULL, 0x19082b0808190808ULL,
    0x19082b080819082bULL, 0x19082b0808191919ULL, 0x19082b0808192b08ULL, 0x19082b08082b0819ULL,
    0x19082b08082b1908ULL, 0x19082b0819080808ULL, 0x19082b081908082bULL, 0x19082b0819081919ULL,
    0x19082b0819082b08ULL, 0x19082b0819190819ULL, 0x19082b0819191908ULL, 0x19082b08192b0808ULL,
    0x19082b082b081908ULL, 0x19082b082b190808ULL, 0x19082b1908080808ULL, 0x19082b190808082bULL,
    0x19082b1908081919ULL, 0x19082b1908082b08ULL, 0x19082b1908190819ULL, 0x19082b1908191908ULL,
    0x19082b19082b0808ULL, 0x19082b1919080819ULL, 0x19082b1919081908ULL, 0x19082b1919190808ULL,
    0x19082b192b080808ULL, 0x19082b192b19192bULL, 0x19082b2b08080819ULL, 0x19082b2b08081908ULL,
    0x19082b2b08190808ULL, 0x19082b2b19080808ULL, 0x1919080808080808ULL, 0x191908080808082bULL,
    0x1919080808081919ULL, 0x1919080808082b08ULL, 0x1919080808190819ULL, 0x1919080808191908ULL,
    0x191908080819192bULL, 0x1919080808192b19ULL, 0x19190808082b0808ULL, 0x19190808082b082bULL,
    0x19190808082b1919ULL, 0x19190808082b2b08ULL, 0x1919080819080819ULL, 0x1919080819081908ULL,
    0x191908081908192bULL, 0x1919080819082b19ULL, 0x1919080819190808ULL, 0x191908081919082bULL,
    0x1919080819191919ULL, 0x1919080819192b08ULL, 0x19190808192b0819ULL, 0x19190808192b1908ULL,
    0x191908082b080808ULL, 0x191908082b08082bULL, 0x191908082b081919ULL, 0x191908082b082b08ULL,
    0x191908082b190819ULL, 0x191908082b191908ULL, 0x1919081908080819ULL, 0x1919081908081908ULL,
    0x191908190808192bULL, 0x1919081908082b19ULL, 0x1919081908190808ULL, 0x191908190819082bULL,
    0x1919081908191919ULL, 0x1919081908192b08ULL, 0x19190819082b0819ULL, 0x19190819082b1908ULL,
    0x1919081919080808ULL, 0x191908191908082bULL, 0x1919081919081919ULL, 0x1919081919082b08ULL,
    0x1919081919190819ULL, 0x1919081919191908ULL, 0x19190819192b0808ULL, 0x191908192b080819ULL,
    0x191908192b081908ULL, 0x191908192b190808ULL, 0x1919082b08080808ULL, 0x1919082b08081919ULL,
    0x1919082b08082b08ULL, 0x1919082b08190819ULL, 0x1919082b08191908ULL, 0x1919082b082b0808ULL,
    0x1919082b19080819ULL, 0x1919082b19081908ULL, 0x1919082b19190808ULL, 0x1919082b192b2b19ULL,
    0x1919082b2b080808ULL, 0x1919190808080819ULL, 0x1919190808081908ULL, 0x191919080808192bULL,
    0x1919190808082b19ULL, 0x1919190808190808ULL, 0x191919080819082bULL, 0x1919190808191919ULL,
    0x1919190808192b08ULL, 0x19191908082b0819ULL, 0x19191908082b1908ULL, 0x1919190819080808ULL,
    0x191919081908082bULL, 0x1919190819081919ULL, 0x1919190819082b08ULL, 0x1919190819190819ULL,
    0x1919190819191908ULL, 0x19191908192b0808ULL, 0x191919082b080819ULL, 0x191919082b081908ULL,
    0x191919082b190808ULL, 0x1919191908080808ULL, 0x191919190808082bULL, 0x1919191908081919ULL,
    0x1919191908082b08ULL, 0x1919191908190819ULL, 0x1919191908191908ULL, 0x19191919082b0808ULL,
    0x1919191919080819ULL, 0x1919191919081908ULL, 0x1919191919190808ULL, 0x191919192b080808ULL,
    0x1919192b08080819ULL, 0x1919192b08081908ULL, 0x1919192b08190808ULL, 0x1919192b082b192bULL,
    0x1919192b19080808ULL, 0x19192b0808080808ULL, 0x19192b080808082bULL, 0x19192b0808081919ULL,
    0x19192b0808082b08ULL, 0x19192b0808190819ULL, 0x19192b0808191908ULL, 0x19192b08082b0808ULL,
    0x19192b0819080819ULL, 0x19192b0819081908ULL, 0x19192b0819190808ULL, 0x19192b0819192b2bULL,
    0x19192b082b080808ULL, 0x19192b1908080819ULL, 0x19192b1908081908ULL, 0x19192b1908190808ULL,
    0x19192b1919080808ULL, 0x19192b2b08080808ULL, 0x19192b2b08192b19ULL, 0x19192b2b2b081919ULL,
    0x19192b2b2b2b2b08ULL, 0x192b080808080819ULL, 0x192b080808081908ULL, 0x192b08080808192bULL,
    0x192b080808190808ULL, 0x192b08080819082bULL, 0x192b080808191919ULL, 0x192b080808192b08ULL,
    0x192b0808082b0819ULL, 0x192b0808082b1908ULL, 0x192b080819080808ULL, 0x192b080819081919ULL,
    0x192b080819082b08ULL, 0x192b080819190819ULL, 0x192b080819191908ULL, 0x192b0808192b0808ULL,
    0x192b08082b081908ULL, 0x192b08082b190808ULL, 0x192b081908080808ULL, 0x192b08190808082bULL,
    0x192b081908081919ULL, 0x192b081908082b08ULL, 0x192b081908190819ULL, 0x192b081908191908ULL,
    0x192b0819082b0808ULL, 0x192b081919080819ULL, 0x192b081919081908ULL, 0x192b081919190808ULL,
    0x192b08192b080808ULL, 0x192b08192b192b19ULL, 0x192b082b08081908ULL, 0x192b082b08190808ULL,
    0x192b082b19080808ULL, 0x192b082b1919192bULL, 0x192b082b2b2b0819ULL, 0x192b190808080808ULL,
    0x192b190808081919ULL, 0x192b190808082b08ULL, 0x192b190808190819ULL, 0x192b190808191908ULL,
    0x192b1908082b0808ULL, 0x192b190819080819ULL, 0x192b190819081908ULL, 0x192b190819190808ULL,
    0x192b19082b080808ULL, 0x192b191908080819ULL, 0x192b191908081908ULL, 0x192b191908190808ULL,
    0x192b191919080808ULL, 0x192b191919082b2bULL, 0x192b1919192b2b08ULL, 0x192b19192b19082bULL,
    0x192b192b08080808ULL, 0x192b192b2b191908ULL, 0x192b2b0808080819ULL, 0x192b2b0808081908ULL,
    0x192b2b0808190808ULL, 0x192b2b08192b1919ULL, 0x192b2b082b192b08ULL, 0x192b2b1908080808ULL,
    0x192b2b19082b2b2bULL, 0x192b2b2b1908082bULL, 0x192b2b2b2b2b0819ULL, 0x2b08080808080808ULL,
    0x2b0808080808082bULL, 0x2b08080808081919ULL, 0x2b08080808082b08ULL, 0x2b08080808190819ULL,
    0x2b08080808191908ULL, 0x2b08080808192b19ULL, 0x2b080808082b0808ULL, 0x2b080808082b1919ULL,
    0x2b08080819080819ULL, 0x2b08080819081908ULL, 0x2b08080819190808ULL, 0x2b0808081919082bULL,
    0x2b08080819191919ULL, 0x2b08080819192b08ULL, 0x2b080808192b0819ULL, 0x2b0808082b080808ULL,
    0x2b0808082b081919ULL, 0x2b0808082b190819ULL, 0x2b0808082b191908ULL, 0x2b08081908080819ULL,
    0x2b08081908081908ULL, 0x2b08081908082b19ULL, 0x2b08081908190808ULL, 0x2b0808190819082bULL,
    0x2b08081908191919ULL, 0x2b08081908192b08ULL, 0x2b080819082b0819ULL, 0x2b080819082b1908ULL,
    0x2b08081919080808ULL, 0x2b0808191908082bULL, 0x2b08081919081919ULL, 0x2b08081919082b08ULL,
    0x2b08081919190819ULL, 0x2b08081919191908ULL, 0x2b0808192b080819ULL, 0x2b0808192b081908ULL,
    0x2b0808192b190808ULL, 0x2b0808192b2b2b19ULL, 0x2b08082b08080808ULL, 0x2b08082b08081919ULL,
    0x2b08082b08082b2bULL, 0x2b08082b08190819ULL, 0x2b08082b08191908ULL, 0x2b08082b19080819ULL,
    0x2b08082b19081908ULL, 0x2b08082b19190808ULL, 0x2b08190808080819ULL, 0x2b08190808081908ULL,
    0x2b0819080808192bULL, 0x2b08190808082b19ULL, 0x2b08190808190808ULL, 0x2b0819080819082bULL,
    0x2b08190808191919ULL, 0x2b08190808192b08ULL, 0x2b081908082b0819ULL, 0x2b08190819080808ULL,
    0x2b0819081908082bULL, 0x2b08190819081919ULL, 0x2b08190819082b08ULL, 0x2b08190819190819ULL,
    0x2b08190819191908ULL, 0x2b081908192b0808ULL, 0x2b0819082b080819ULL, 0x2b0819082b081908ULL,
    0x2b0819082b190808ULL, 0x2b08191908080808ULL, 0x2b0819190808082bULL, 0x2b08191908081919ULL,
    0x2b08191908082b08ULL, 0x2b08191908190819ULL, 0x2b08191908191908ULL, 0x2b081919082b0808ULL,
    0x2b08191919080819ULL, 0x2b08191919081908ULL, 0x2b08191919190808ULL, 0x2b0819192b080808ULL,
    0x2b0819192b082b2bULL, 0x2b08192b08080819ULL, 0x2b08192b08081908ULL, 0x2b08192b08190808ULL,
    0x2b08192b082b2b19ULL, 0x2b08192b19080808ULL, 0x2b082b0808080808ULL, 0x2b082b0808081919ULL,
    0x2b082b0808190819ULL, 0x2b082b0808191908ULL, 0x2b082b0819080819ULL, 0x2b082b0819081908ULL,
    0x2b082b0819190808ULL, 0x2b082b082b2b082bULL, 0x2b082b1908080819ULL, 0x2b082b1908081908ULL,
    0x2b082b1919080808ULL, 0x2b082b19192b1919ULL, 0x2b082b2b082b082bULL, 0x2b082b2b19192b08ULL,
    0x2b082b2b19192b2bULL, 0x2b082b2b2b08082bULL, 0x2b082b2b2b2b082bULL, 0x2b19080808080819ULL,
    0x2b19080808081908ULL, 0x2b19080808082b19ULL, 0x2b19080808190808ULL, 0x2b1908080819082bULL,
    0x2b19080808191919ULL, 0x2b19080808192b08ULL, 0x2b190808082b1908ULL, 0x2b19080819080808ULL,
    0x2b1908081908082bULL, 0x2b19080819081919ULL, 0x2b19080819082b08ULL, 0x2b19080819190819ULL,
    0x2b19080819191908ULL, 0x2b190808192b0808ULL, 0x2b1908082b080819ULL, 0x2b1908082b081908ULL,
    0x2b1908082b190808ULL, 0x2b19081908080808ULL, 0x2b19081908081919ULL, 0x2b19081908190819ULL,
    0x2b19081908191908ULL, 0x2b19081919080819ULL, 0x2b19081919081908ULL, 0x2b19081919190808ULL,
    0x2b19081919192b2bULL, 0x2b19082b08080819ULL, 0x2b19082b08081908ULL, 0x2b19082b08190808ULL,
    0x2b19082b19080808ULL, 0x2b19082b2b2b192bULL, 0x2b19190808080808ULL, 0x2b1919080808082bULL,
    0x2b19190808081919ULL, 0x2b19190808082b08ULL, 0x2b19190808190819ULL, 0x2b19190808191908ULL,
    0x2b191908082b0808ULL, 0x2b19190819080819ULL, 0x2b19190819081908ULL, 0x2b19190819190808ULL,
    0x2b1919082b080808ULL, 0x2b1919082b19192bULL, 0x2b19191908080819ULL, 0x2b19191908081908ULL,
    0x2b19191908190808ULL, 0x2b19191919080808ULL, 0x2b1919192b192b08ULL, 0x2b1919192b2b0819ULL,
    0x2b19192b08080808ULL, 0x2b19192b1908192bULL, 0x2b19192b192b1908ULL, 0x2b192b0808080819ULL,
    0x2b192b0808081908ULL, 0x2b192b0808190808ULL, 0x2b192b08082b192bULL, 0x2b192b0819080808ULL,
    0x2b192b082b2b2b19ULL, 0x2b192b1908080808ULL, 0x2b192b1919082b19ULL, 0x2b192b191919082bULL,
    0x2b192b2b2b190808ULL, 0x2b2b080808080808ULL, 0x2b2b080808081919ULL, 0x2b2b080808082b2bULL,
    0x2b2b080808191908ULL, 0x2b2b0808082b082bULL, 0x2b2b0808082b2b2bULL, 0x2b2b080819080819ULL,
    0x2b2b080819081908ULL, 0x2b2b080819190808ULL, 0x2b2b08082b2b082bULL, 0x2b2b08082b2b2b2bULL,
    0x2b2b081919080808ULL, 0x2b2b0819192b1919ULL, 0x2b2b082b0808082bULL, 0x2b2b082b08082b2bULL,
    0x2b2b082b082b082bULL, 0x2b2b082b082b2b08ULL, 0x2b2b082b082b2b2bULL, 0x2b2b082b2b08082bULL,
    0x2b2b082b2b082b08ULL, 0x2b2b082b2b082b2bULL, 0x2b2b082b2b2b2b08ULL, 0x2b2b190808080819ULL,
    0x2b2b190808081908ULL, 0x2b2b190808190808ULL, 0x2b2b190819080808ULL, 0x2b2b19082b082b19ULL,
    0x2b2b19082b2b1908ULL, 0x2b2b191908080808ULL, 0x2b2b191908192b19ULL, 0x2b2b192b19190819ULL,
    0x2b2b2b0808082b2bULL, 0x2b2b2b08082b2b08ULL, 0x2b2b2b082b2b082bULL, 0x2b2b2b1919191908ULL,
    0x2b2b2b192b08192bULL, 0x2b2b2b2b08082b08ULL, 0x2b2b2b2b08082b2bULL, 0x2b2b2b2b082b0808ULL,
    0x2b2b2b2b082b082bULL, 0x2b2b2b2b082b2b08ULL, 0x2b2b2b2b2b082b08ULL, 0x2b2b2b2b2b2b2b2bULL,
};

// 64-byte aligned Q4_K unsigned nibble LUT (0..15 repeated 4x) for `vpermb`.
alignas(64) inline constexpr std::array<uint8_t, 64> kQ4KGridLut64 = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

// Computes canonical GGUF ksigns_iq2xs 8-bit sign mask from a 7-bit index
// (bit 7 = XOR parity of bits 0..6 so total minus-sign popcount is even).
inline constexpr uint8_t iq3_xxs_expand_sign7(uint32_t s7) noexcept {
  return strata::quant::iq3_xxs_expand_sign7(static_cast<uint8_t>(s7 & 0x7FU));
}

// Extracts the 32-bit sign mask for one 32-weight IQ3_XXS sub-block from its aux word.
inline constexpr uint32_t iq3_xxs_subblock_sign_mask32(uint32_t aux) noexcept {
  const uint32_t m0 = static_cast<uint32_t>(iq3_xxs_expand_sign7(aux & 0x7FU));
  const uint32_t m1 = static_cast<uint32_t>(iq3_xxs_expand_sign7((aux >> 7U) & 0x7FU));
  const uint32_t m2 = static_cast<uint32_t>(iq3_xxs_expand_sign7((aux >> 14U) & 0x7FU));
  const uint32_t m3 = static_cast<uint32_t>(iq3_xxs_expand_sign7((aux >> 21U) & 0x7FU));
  return m0 | (m1 << 8U) | (m2 << 16U) | (m3 << 24U);
}

// Clamps -128 -> -127 so signed negation never overflows int8_t in VNNI or scalar paths.
inline constexpr int8_t clamp_q8k_i8(int8_t v) noexcept {
  return (v == static_cast<int8_t>(-128)) ? static_cast<int8_t>(-127) : v;
}

// Quantizes `n` float32 activations into `ceil(n / 256)` Q8_K superblocks.
// Trailing elements in a partial final superblock are zero-padded for tail safety.
inline void quantize_f32_to_q8_k(const float* src, uint32_t n, BlockQ8K* dst) noexcept {
  if (src == nullptr || dst == nullptr || n == 0U) return;
  const uint32_t num_blocks = ((n - 1U) / kZen5QuantSuperblockElems) + 1U;
  for (uint32_t b = 0; b < num_blocks; ++b) {
    BlockQ8K& out = dst[b];
    const uint32_t base = b * kZen5QuantSuperblockElems;
    const uint32_t count = std::min<uint32_t>(kZen5QuantSuperblockElems, n - base);

    float amax = 0.0f;
    for (uint32_t i = 0; i < count; ++i) {
      const float v = sanitize_finite_f32(src[base + i]);
      const float av = std::fabs(v);
      if (av > amax) amax = av;
    }

    if (amax == 0.0f) {
      out.d = 0.0f;
      std::memset(out.qs, 0, sizeof(out.qs));
      std::memset(out.bsums, 0, sizeof(out.bsums));
      continue;
    }

    const float iscale = 127.0f / amax;
    if (!std::isfinite(iscale) || iscale <= 0.0f) {
      out.d = 0.0f;
      std::memset(out.qs, 0, sizeof(out.qs));
      std::memset(out.bsums, 0, sizeof(out.bsums));
      continue;
    }
    out.d = amax / 127.0f;
    for (uint32_t i = 0; i < count; ++i) {
      const float v = sanitize_finite_f32(src[base + i]);
      const int32_t q = static_cast<int32_t>(std::lround(v * iscale));
      const int32_t clamped = std::clamp<int32_t>(q, -127, 127);
      out.qs[i] = static_cast<int8_t>(clamped);
    }
    for (uint32_t i = count; i < kZen5QuantSuperblockElems; ++i) {
      out.qs[i] = 0;
    }
    for (uint32_t j = 0; j < 16U; ++j) {
      int32_t s = 0;
      for (uint32_t l = 0; l < 16U; ++l) {
        s += static_cast<int32_t>(out.qs[j * 16U + l]);
      }
      out.bsums[j] = static_cast<int16_t>(s);
    }
  }
}

// Unpacks Q4_K 12-byte packed scales into 8x 6-bit scales and 8x 6-bit mins.
inline void unpack_q4_k_scales_mins(const uint8_t scales[12],
                                    uint8_t sc_out[8],
                                    uint8_t min_out[8]) noexcept {
  for (int j = 0; j < 8; ++j) {
    strata::quant::unpack_q4_k_scales_mins(scales, j, sc_out[j], min_out[j]);
  }
}

// Shared 4-accumulator superblock dot-product driver (eliminates 6x loop duplication).
template <typename BlockT, typename FullFn, typename TailFn>
inline float zen5_superblock_dot_driver(const uint8_t* weights,
                                        const BlockQ8K* act_q8k,
                                        uint32_t n,
                                        FullFn&& full_fn,
                                        TailFn&& tail_fn) noexcept {
  if (weights == nullptr || act_q8k == nullptr || n == 0U) return 0.0f;
  const uint32_t full_blocks = n / kZen5QuantSuperblockElems;
  const uint32_t tail = n % kZen5QuantSuperblockElems;
  const uint32_t total_blocks = full_blocks + ((tail > 0U) ? 1U : 0U);
  const size_t total_bytes = static_cast<size_t>(total_blocks) * sizeof(BlockT);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  uint32_t b = 0U;
  for (; b + 4U <= full_blocks; b += 4U) {
    prefetch_zen5_cold_expert_nta(weights, static_cast<size_t>(b + 0U) * sizeof(BlockT), total_bytes);
    prefetch_zen5_cold_expert_nta(weights, static_cast<size_t>(b + 2U) * sizeof(BlockT), total_bytes);
    BlockT blk0{}, blk1{}, blk2{}, blk3{};
    std::memcpy(&blk0, weights + static_cast<size_t>(b + 0U) * sizeof(BlockT), sizeof(BlockT));
    std::memcpy(&blk1, weights + static_cast<size_t>(b + 1U) * sizeof(BlockT), sizeof(BlockT));
    std::memcpy(&blk2, weights + static_cast<size_t>(b + 2U) * sizeof(BlockT), sizeof(BlockT));
    std::memcpy(&blk3, weights + static_cast<size_t>(b + 3U) * sizeof(BlockT), sizeof(BlockT));
    acc0 += full_fn(blk0, act_q8k[b + 0U]);
    acc1 += full_fn(blk1, act_q8k[b + 1U]);
    acc2 += full_fn(blk2, act_q8k[b + 2U]);
    acc3 += full_fn(blk3, act_q8k[b + 3U]);
  }
  for (; b < full_blocks; ++b) {
    prefetch_zen5_cold_expert_nta(weights, static_cast<size_t>(b) * sizeof(BlockT), total_bytes);
    BlockT blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(b) * sizeof(BlockT), sizeof(BlockT));
    acc0 += full_fn(blk, act_q8k[b]);
  }
  if (tail > 0U) {
    BlockT blk{};
    std::memcpy(&blk, weights + static_cast<size_t>(full_blocks) * sizeof(BlockT), sizeof(BlockT));
    acc0 += tail_fn(blk, act_q8k[full_blocks], tail);
  }
  return sanitize_finite_f32((acc0 + acc1) + (acc2 + acc3));
}

// ---- Canonical GGUF Scalar Reference Kernels (Exact Ground Truth & Non-AVX-512 Fallback) ----

inline float iq3_xxs_block_scalar_dot_f32(const BlockIQ3XXS& blk,
                                          const BlockQ8K& act,
                                          uint32_t active_elems) noexcept {
  const float d = sanitize_finite_f32(fp16_to_fp32(blk.d)) * sanitize_finite_f32(act.d) * 0.25f;
  if (d == 0.0f || active_elems == 0U) return 0.0f;
  const uint32_t limit = std::min<uint32_t>(active_elems, kZen5QuantSuperblockElems);

  int32_t block_sum = 0;
  for (uint32_t sb = 0; sb < 8U; ++sb) {
    const uint32_t sb_base = sb * 32U;
    if (sb_base >= limit) break;
    uint32_t aux = 0U;
    std::memcpy(&aux, blk.qs + 64U + sb * 4U, sizeof(aux));
    const int32_t sc = static_cast<int32_t>(2U * ((aux >> 28U) & 0x0FU) + 1U);
    const uint32_t sign_mask = iq3_xxs_subblock_sign_mask32(aux);

    int32_t sb_sum = 0;
    for (uint32_t g_local = 0; g_local < 8U; ++g_local) {
      const uint32_t elem_base = sb_base + g_local * 4U;
      if (elem_base >= limit) break;
      const uint32_t grid = kGgufIq3XxsGrid[blk.qs[sb * 8U + g_local]];
      for (uint32_t l = 0; l < 4U; ++l) {
        const uint32_t idx = elem_base + l;
        if (idx >= limit) break;
        const uint8_t w = static_cast<uint8_t>((grid >> (l * 8U)) & 0xFFU);
        const int32_t yv = static_cast<int32_t>(clamp_q8k_i8(act.qs[idx]));
        const uint32_t bit = g_local * 4U + l;
        const int32_t signed_y = ((sign_mask >> bit) & 1U) ? -yv : yv;
        sb_sum += static_cast<int32_t>(w) * signed_y;
      }
    }
    block_sum += sc * sb_sum;
  }
  return d * static_cast<float>(block_sum);
}

inline float iq3_xxs_scalar_ref_dot_f32(const uint8_t* weights,
                                        const BlockQ8K* act_q8k,
                                        uint32_t n) noexcept {
  return zen5_superblock_dot_driver<BlockIQ3XXS>(
      weights, act_q8k, n,
      [](const BlockIQ3XXS& blk, const BlockQ8K& act) noexcept {
        return iq3_xxs_block_scalar_dot_f32(blk, act, kZen5QuantSuperblockElems);
      },
      iq3_xxs_block_scalar_dot_f32);
}

inline float iq2_s_block_scalar_dot_f32(const BlockIQ2S& blk,
                                        const BlockQ8K& act,
                                        uint32_t active_elems) noexcept {
  const float d = sanitize_finite_f32(fp16_to_fp32(blk.d)) * sanitize_finite_f32(act.d) * 0.125f;
  if (d == 0.0f || active_elems == 0U) return 0.0f;
  const uint32_t limit = std::min<uint32_t>(active_elems, kZen5QuantSuperblockElems);

  int32_t block_sum = 0;
  for (uint32_t ib32 = 0; ib32 < 8U; ++ib32) {
    const uint32_t base32 = ib32 * 32U;
    if (base32 >= limit) break;
    const uint8_t sc_byte = blk.scales[ib32];
    const int32_t sc_pair[2] = {
        static_cast<int32_t>(2U * (sc_byte & 0x0FU) + 1U),
        static_cast<int32_t>(2U * (sc_byte >> 4U) + 1U),
    };
    const uint32_t qh_byte = static_cast<uint32_t>(blk.qh[ib32]);

    for (uint32_t half = 0; half < 2U; ++half) {
      int32_t sb_sum = 0;
      for (uint32_t l_in = 0; l_in < 2U; ++l_in) {
        const uint32_t l = half * 2U + l_in;
        const uint32_t g = ib32 * 4U + l;
        const uint32_t elem_base = g * 8U;
        if (elem_base >= limit) break;
        const uint32_t grid_idx =
            static_cast<uint32_t>(blk.qs[g]) | ((qh_byte << (8U - 2U * l)) & 0x300U);
        const uint64_t grid = kGgufIq2SGrid[grid_idx];
        const uint8_t sign_byte = blk.qs[32U + g];
        for (uint32_t j = 0; j < 8U; ++j) {
          const uint32_t idx = elem_base + j;
          if (idx >= limit) break;
          const uint8_t w = static_cast<uint8_t>((grid >> (j * 8U)) & 0xFFU);
          const int32_t yv = static_cast<int32_t>(clamp_q8k_i8(act.qs[idx]));
          const int32_t signed_y = ((sign_byte >> j) & 1U) ? -yv : yv;
          sb_sum += static_cast<int32_t>(w) * signed_y;
        }
      }
      block_sum += sc_pair[half] * sb_sum;
    }
  }
  return d * static_cast<float>(block_sum);
}

inline float iq2_s_scalar_ref_dot_f32(const uint8_t* weights,
                                      const BlockQ8K* act_q8k,
                                      uint32_t n) noexcept {
  return zen5_superblock_dot_driver<BlockIQ2S>(
      weights, act_q8k, n,
      [](const BlockIQ2S& blk, const BlockQ8K& act) noexcept {
        return iq2_s_block_scalar_dot_f32(blk, act, kZen5QuantSuperblockElems);
      },
      iq2_s_block_scalar_dot_f32);
}

inline float q4_k_block_scalar_dot_f32(const BlockQ4K& blk,
                                       const BlockQ8K& act,
                                       uint32_t active_elems) noexcept {
  const float yd = sanitize_finite_f32(act.d);
  const float d_all = sanitize_finite_f32(fp16_to_fp32(blk.d)) * yd;
  const float dmin_all = sanitize_finite_f32(fp16_to_fp32(blk.dmin)) * yd;
  if ((d_all == 0.0f && dmin_all == 0.0f) || active_elems == 0U) return 0.0f;
  const uint32_t limit = std::min<uint32_t>(active_elems, kZen5QuantSuperblockElems);

  uint8_t sc[8]{};
  uint8_t mins[8]{};
  unpack_q4_k_scales_mins(blk.scales, sc, mins);

  int32_t weighted_q = 0;
  int32_t weighted_m = 0;
  const bool full_block = (limit == kZen5QuantSuperblockElems);
  for (uint32_t chunk = 0; chunk < 4U; ++chunk) {
    const uint32_t base_lo = chunk * 64U;
    const uint32_t base_hi = base_lo + 32U;
    if (base_lo >= limit) break;
    const uint8_t* qp = blk.qs + chunk * 32U;

    int32_t sum_q_lo = 0;
    int32_t sum_y_lo = 0;
    const uint32_t lo_count = std::min<uint32_t>(32U, limit - base_lo);
    for (uint32_t l = 0; l < lo_count; ++l) {
      const int32_t qv = static_cast<int32_t>(kQ4KGridLut64[qp[l] & 0x0FU]);
      const int32_t yv = static_cast<int32_t>(act.qs[base_lo + l]);
      sum_q_lo += qv * yv;
      if (!full_block) sum_y_lo += yv;
    }
    weighted_q += static_cast<int32_t>(sc[2U * chunk]) * sum_q_lo;
    if (!full_block) {
      weighted_m += static_cast<int32_t>(mins[2U * chunk]) * sum_y_lo;
    }

    if (base_hi < limit) {
      int32_t sum_q_hi = 0;
      int32_t sum_y_hi = 0;
      const uint32_t hi_count = std::min<uint32_t>(32U, limit - base_hi);
      for (uint32_t l = 0; l < hi_count; ++l) {
        const int32_t qv = static_cast<int32_t>(kQ4KGridLut64[(qp[l] >> 4U) & 0x0FU]);
        const int32_t yv = static_cast<int32_t>(act.qs[base_hi + l]);
        sum_q_hi += qv * yv;
        if (!full_block) sum_y_hi += yv;
      }
      weighted_q += static_cast<int32_t>(sc[2U * chunk + 1U]) * sum_q_hi;
      if (!full_block) {
        weighted_m += static_cast<int32_t>(mins[2U * chunk + 1U]) * sum_y_hi;
      }
    }
  }
  if (full_block) {
    // Match VNNI path bit-for-bit using BlockQ8K::bsums[] for full 256-elem superblocks.
    for (uint32_t sb = 0; sb < 8U; ++sb) {
      const int32_t bsum = static_cast<int32_t>(act.bsums[2U * sb]) +
                           static_cast<int32_t>(act.bsums[2U * sb + 1U]);
      weighted_m += static_cast<int32_t>(mins[sb]) * bsum;
    }
  }
  return d_all * static_cast<float>(weighted_q) - dmin_all * static_cast<float>(weighted_m);
}

inline float q4_k_scalar_ref_dot_f32(const uint8_t* weights,
                                     const BlockQ8K* act_q8k,
                                     uint32_t n) noexcept {
  return zen5_superblock_dot_driver<BlockQ4K>(
      weights, act_q8k, n,
      [](const BlockQ4K& blk, const BlockQ8K& act) noexcept {
        return q4_k_block_scalar_dot_f32(blk, act, kZen5QuantSuperblockElems);
      },
      q4_k_block_scalar_dot_f32);
}

// ---- Zen 5 AVX-512F + BW + VBMI + VNNI Accelerated Fast Paths ----

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__)

inline __m512i zen5_zmm_scale_pair_epi32(int32_t sc_lo, int32_t sc_hi) noexcept {
  return _mm512_mask_set1_epi32(
      _mm512_set1_epi32(sc_lo), static_cast<__mmask16>(0xFF00U), sc_hi);
}

inline int32_t zen5_hsum_epi32(__m512i v) noexcept {
  alignas(64) int32_t lanes[16];
  _mm512_store_si512(lanes, v);
  int32_t sum = 0;
  for (uint32_t i = 0; i < 16U; ++i) sum += lanes[i];
  return sum;
}

inline float iq3_xxs_block_vbmi_vnni_dot_f32(const BlockIQ3XXS& blk,
                                             const BlockQ8K& act) noexcept {
  const float d = sanitize_finite_f32(fp16_to_fp32(blk.d)) * sanitize_finite_f32(act.d) * 0.25f;
  if (d == 0.0f) return 0.0f;

  const __m512i v_zero = _mm512_setzero_si512();
  const __m512i v_min127 = _mm512_set1_epi8(static_cast<char>(-127));

  uint32_t aux[8]{};
  std::memcpy(aux, blk.qs + 64U, sizeof(aux));

  auto chunk_dot = [&](uint32_t chunk) noexcept -> __m512i {
    const __m128i q16 = _mm_loadu_si128(
        reinterpret_cast<const __m128i*>(blk.qs + chunk * 16U));
    const __m512i idx16 = _mm512_maskz_cvtepu8_epi32(static_cast<__mmask16>(0xFFFFU), q16);
    const __m512i w64 = _mm512_mask_i32gather_epi32(
        v_zero, static_cast<__mmask16>(0xFFFFU), idx16, kGgufIq3XxsGrid.data(), 4);

    const uint32_t aux_lo = aux[2U * chunk];
    const uint32_t aux_hi = aux[2U * chunk + 1U];
    const uint64_t sm_lo = static_cast<uint64_t>(iq3_xxs_subblock_sign_mask32(aux_lo));
    const uint64_t sm_hi = static_cast<uint64_t>(iq3_xxs_subblock_sign_mask32(aux_hi));
    const __mmask64 sign_mask64 = static_cast<__mmask64>(sm_lo | (sm_hi << 32U));

    __m512i y64 = _mm512_loadu_si512(
        reinterpret_cast<const __m512i*>(act.qs + chunk * 64U));
    y64 = _mm512_max_epi8(y64, v_min127);
    const __m512i y_signed = _mm512_mask_sub_epi8(y64, sign_mask64, v_zero, y64);

    const __m512i vdot = _mm512_dpbusd_epi32(v_zero, w64, y_signed);
    const int32_t sc_lo = static_cast<int32_t>(2U * ((aux_lo >> 28U) & 0x0FU) + 1U);
    const int32_t sc_hi = static_cast<int32_t>(2U * ((aux_hi >> 28U) & 0x0FU) + 1U);
    return _mm512_mullo_epi32(vdot, zen5_zmm_scale_pair_epi32(sc_lo, sc_hi));
  };

  const __m512i acc0 = chunk_dot(0U);
  const __m512i acc1 = chunk_dot(1U);
  const __m512i acc2 = chunk_dot(2U);
  const __m512i acc3 = chunk_dot(3U);

  const __m512i sum_vec = _mm512_add_epi32(
      _mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
  const int32_t block_sum = zen5_hsum_epi32(sum_vec);
  return d * static_cast<float>(block_sum);
}

inline float iq2_s_block_vbmi_vnni_dot_f32(const BlockIQ2S& blk,
                                           const BlockQ8K& act) noexcept {
  const float d = sanitize_finite_f32(fp16_to_fp32(blk.d)) * sanitize_finite_f32(act.d) * 0.125f;
  if (d == 0.0f) return 0.0f;

  const __m512i v_zero = _mm512_setzero_si512();
  const __m512i v_min127 = _mm512_set1_epi8(static_cast<char>(-127));

  auto chunk_dot = [&](uint32_t chunk) noexcept -> __m512i {
    const uint32_t ib0 = chunk * 2U;
    const uint32_t ib1 = ib0 + 1U;
    const uint32_t qh0 = static_cast<uint32_t>(blk.qh[ib0]);
    const uint32_t qh1 = static_cast<uint32_t>(blk.qh[ib1]);
    const uint8_t* qp = blk.qs + chunk * 8U;

    const __m512i w64 = _mm512_set_epi64(
        static_cast<int64_t>(kGgufIq2SGrid[qp[7] | ((qh1 << 2U) & 0x300U)]),
        static_cast<int64_t>(kGgufIq2SGrid[qp[6] | ((qh1 << 4U) & 0x300U)]),
        static_cast<int64_t>(kGgufIq2SGrid[qp[5] | ((qh1 << 6U) & 0x300U)]),
        static_cast<int64_t>(kGgufIq2SGrid[qp[4] | ((qh1 << 8U) & 0x300U)]),
        static_cast<int64_t>(kGgufIq2SGrid[qp[3] | ((qh0 << 2U) & 0x300U)]),
        static_cast<int64_t>(kGgufIq2SGrid[qp[2] | ((qh0 << 4U) & 0x300U)]),
        static_cast<int64_t>(kGgufIq2SGrid[qp[1] | ((qh0 << 6U) & 0x300U)]),
        static_cast<int64_t>(kGgufIq2SGrid[qp[0] | ((qh0 << 8U) & 0x300U)]));

    uint64_t sign_bits = 0ULL;
    std::memcpy(&sign_bits, blk.qs + 32U + chunk * 8U, sizeof(sign_bits));
    const __mmask64 sign_mask64 = static_cast<__mmask64>(sign_bits);

    __m512i y64 = _mm512_loadu_si512(
        reinterpret_cast<const __m512i*>(act.qs + chunk * 64U));
    y64 = _mm512_max_epi8(y64, v_min127);
    const __m512i y_signed = _mm512_mask_sub_epi8(y64, sign_mask64, v_zero, y64);

    const __m512i vdot = _mm512_dpbusd_epi32(v_zero, w64, y_signed);

    const uint8_t s_byte0 = blk.scales[ib0];
    const uint8_t s_byte1 = blk.scales[ib1];
    const int32_t s0 = static_cast<int32_t>(2U * (s_byte0 & 0x0FU) + 1U);
    const int32_t s1 = static_cast<int32_t>(2U * (s_byte0 >> 4U) + 1U);
    const int32_t s2 = static_cast<int32_t>(2U * (s_byte1 & 0x0FU) + 1U);
    const int32_t s3 = static_cast<int32_t>(2U * (s_byte1 >> 4U) + 1U);
    const __m512i v_sc = _mm512_set_epi32(
        s3, s3, s3, s3, s2, s2, s2, s2, s1, s1, s1, s1, s0, s0, s0, s0);
    return _mm512_mullo_epi32(vdot, v_sc);
  };

  const __m512i acc0 = chunk_dot(0U);
  const __m512i acc1 = chunk_dot(1U);
  const __m512i acc2 = chunk_dot(2U);
  const __m512i acc3 = chunk_dot(3U);

  const __m512i sum_vec = _mm512_add_epi32(
      _mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
  const int32_t block_sum = zen5_hsum_epi32(sum_vec);
  return d * static_cast<float>(block_sum);
}

inline float q4_k_block_vbmi_vnni_dot_f32(const BlockQ4K& blk,
                                          const BlockQ8K& act,
                                          __m512i v_q4_lut64) noexcept {
  const float yd = sanitize_finite_f32(act.d);
  const float d_all = sanitize_finite_f32(fp16_to_fp32(blk.d)) * yd;
  const float dmin_all = sanitize_finite_f32(fp16_to_fp32(blk.dmin)) * yd;
  if (d_all == 0.0f && dmin_all == 0.0f) return 0.0f;

  uint8_t sc[8]{};
  uint8_t mins[8]{};
  unpack_q4_k_scales_mins(blk.scales, sc, mins);

  const __m512i v_zero = _mm512_setzero_si512();
  const __m512i v_m4 = _mm512_set1_epi8(0x0F);

  auto chunk_dot = [&](uint32_t chunk) noexcept -> __m512i {
    const __m256i q_raw = _mm256_loadu_si256(
        reinterpret_cast<const __m256i*>(blk.qs + chunk * 32U));
    const __m256i q_hi = _mm256_srli_epi16(q_raw, 4);
    const __m512i q_idx = _mm512_and_si512(
        _mm512_mask_broadcast_i64x4(
            _mm512_maskz_broadcast_i64x4(static_cast<__mmask8>(0x0FU), q_raw), static_cast<__mmask8>(0xF0U), q_hi),
        v_m4);
    const __m512i w64 = _mm512_maskz_permutexvar_epi8(
        static_cast<__mmask64>(~0ULL), q_idx, v_q4_lut64);
    const __m512i y64 = _mm512_loadu_si512(
        reinterpret_cast<const __m512i*>(act.qs + chunk * 64U));
    const __m512i vdot = _mm512_dpbusd_epi32(v_zero, w64, y64);
    return _mm512_mullo_epi32(
        vdot, zen5_zmm_scale_pair_epi32(static_cast<int32_t>(sc[2U * chunk]),
                                        static_cast<int32_t>(sc[2U * chunk + 1U])));
  };

  const __m512i acc0 = chunk_dot(0U);
  const __m512i acc1 = chunk_dot(1U);
  const __m512i acc2 = chunk_dot(2U);
  const __m512i acc3 = chunk_dot(3U);

  const __m512i sum_vec = _mm512_add_epi32(
      _mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
  const int32_t weighted_q = zen5_hsum_epi32(sum_vec);

  int32_t weighted_m = 0;
  for (uint32_t sb = 0; sb < 8U; ++sb) {
    const int32_t bsum = static_cast<int32_t>(act.bsums[2U * sb]) +
                         static_cast<int32_t>(act.bsums[2U * sb + 1U]);
    weighted_m += static_cast<int32_t>(mins[sb]) * bsum;
  }

  return d_all * static_cast<float>(weighted_q) - dmin_all * static_cast<float>(weighted_m);
}

#endif

// ---- Public Zen 5 VBMI + VNNI Dispatch Entry Points ----

inline float iq3_xxs_vbmi_vnni_dot_f32(const uint8_t* weights,
                                       const BlockQ8K* act_q8k,
                                       uint32_t n) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
  return zen5_superblock_dot_driver<BlockIQ3XXS>(
      weights, act_q8k, n, iq3_xxs_block_vbmi_vnni_dot_f32, iq3_xxs_block_scalar_dot_f32);
#else
  return iq3_xxs_scalar_ref_dot_f32(weights, act_q8k, n);
#endif
}

inline float iq2_s_vbmi_vnni_dot_f32(const uint8_t* weights,
                                     const BlockQ8K* act_q8k,
                                     uint32_t n) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
  return zen5_superblock_dot_driver<BlockIQ2S>(
      weights, act_q8k, n, iq2_s_block_vbmi_vnni_dot_f32, iq2_s_block_scalar_dot_f32);
#else
  return iq2_s_scalar_ref_dot_f32(weights, act_q8k, n);
#endif
}

inline float q4_k_vnni_dot_f32(const uint8_t* weights,
                               const BlockQ8K* act_q8k,
                               uint32_t n) noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__)
  const __m512i v_lut = _mm512_load_si512(
      reinterpret_cast<const __m512i*>(kQ4KGridLut64.data()));
  return zen5_superblock_dot_driver<BlockQ4K>(
      weights, act_q8k, n,
      [v_lut](const BlockQ4K& blk, const BlockQ8K& act) noexcept {
        return q4_k_block_vbmi_vnni_dot_f32(blk, act, v_lut);
      },
      q4_k_block_scalar_dot_f32);
#else
  return q4_k_scalar_ref_dot_f32(weights, act_q8k, n);
#endif
}

} // namespace strata::nemochonk::cpu

#endif // STRATA_NEMOCHONK_CPU_NEMOCHONK_QUANT_ENGINE_BRIDGE_HPP
