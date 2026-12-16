#pragma once

// =============================================================================
// R24 GPU-MCU Phase 2: In-WGP Constrained Sampling (Lane 07)
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, 30 WGP / 60 CU, Wave32,
//         64 KiB CTA-LDS cap, Ubuntu 24.04.5 LTS, ROCm 10.2)
// Namespace: strata::r24::gpu_mcu
//
// Hard Invariants:
//   - alignas(16) on all LDS/CTA/descriptor structures
//   - ZERO environment variable lookups (explicit SamplingConfig only)
//   - ZERO DPP bound control disabled (all wave reductions use safe shuffles)
//   - Fail-closed contract: any budget, table, hash, DFA, or numerical fault
//     sets fallback_to_host = true with explicit SamplingFallbackReason.
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

#if defined(__HIPCC__)
#define STRATA_R24_HD __host__ __device__
#define STRATA_R24_INLINE __forceinline__
#else
#define STRATA_R24_HD
#define STRATA_R24_INLINE inline
#endif

namespace strata::r24::gpu_mcu {

// -----------------------------------------------------------------------------
// Architectural Constants (RDNA3 / gfx1101)
// -----------------------------------------------------------------------------
inline constexpr uint32_t kWaveSize = 32u;
inline constexpr uint32_t kWavesPerCta = 8u;
inline constexpr uint32_t kThreadsPerCta = kWaveSize * kWavesPerCta;  // 256
inline constexpr uint32_t kMaxVocabSize = 262144u;                   // 256 KiB tokens
inline constexpr uint32_t kPresenceBitsetWords = kMaxVocabSize / 32u;  // 8,192 uint32_t
inline constexpr uint32_t kInvalidToken = 0xFFFFFFFFu;
inline constexpr uint16_t kInvalidDfaState = 0xFFFFu;
inline constexpr uint16_t kInvalidTokenClass = 0xFFFFu;
inline constexpr uint16_t kUnreachableAccept = 0xFFFFu;
inline constexpr uint32_t kDryMaxProbes = 32u;
inline constexpr uint32_t kHistoryMagic = 0x52323448u;  // "R24H"

// -----------------------------------------------------------------------------
// Explicit 64 KiB CTA-LDS Budget (50 KiB allocated + 14 KiB FSM margin)
// -----------------------------------------------------------------------------
struct alignas(16) SamplingLdsBudget {
  static constexpr uint32_t kCtaLdsCapBytes = 65536u;      // 64 KiB RDNA3 CTA-LDS cap
  static constexpr uint32_t kHistoryRingSlots = 3072u;     // 3,072 tokens
  static constexpr uint32_t kHistoryRingBytes = kHistoryRingSlots * sizeof(uint32_t);  // 12,288 B (12 KiB)

  static constexpr uint32_t kPenaltyTableSlots = 512u;     // 512 active penalty entries
  static constexpr uint32_t kPenaltyTableBytes = kPenaltyTableSlots * sizeof(uint32_t);  // 2,048 B (2 KiB)

  static constexpr uint32_t kDfaTableMaxBytes = 24576u;    // <= 24 KiB compact JSON DFA table

  static constexpr uint32_t kDryHashSlots = 512u;          // 512 open-addressing slots
  static constexpr uint32_t kDryHashSlotBytes = 8u;        // uint32_t tok + uint32_t len
  static constexpr uint32_t kDryHashBytes = kDryHashSlots * kDryHashSlotBytes;  // 4,096 B (4 KiB)

  static constexpr uint32_t kWaveReductionBytes = 8192u;   // 8-wave reduction + scratch (8 KiB)

  static constexpr uint32_t kTotalBytes =
      kHistoryRingBytes +
      kPenaltyTableBytes +
      kDfaTableMaxBytes +
      kDryHashBytes +
      kWaveReductionBytes;  // 51,200 B = 50 KiB

  static constexpr uint32_t kMarginBytes = kCtaLdsCapBytes - kTotalBytes;  // 14,336 B = 14 KiB

  static_assert(kHistoryRingBytes == 12288u, "History ring must be 12 KiB");
  static_assert(kPenaltyTableBytes == 2048u, "Penalty table must be 2 KiB");
  static_assert(kDfaTableMaxBytes == 24576u, "Compact JSON DFA table cap must be 24 KiB");
  static_assert(kDryHashBytes == 4096u, "DRY hash table must be 4 KiB");
  static_assert(kWaveReductionBytes == 8192u, "8-wave reduction + scratch must be 8 KiB");
  static_assert(kTotalBytes == 51200u, "Total LDS budget must be exactly 50 KiB");
  static_assert(kTotalBytes <= kCtaLdsCapBytes, "LDS budget exceeds RDNA3 64 KiB CTA-LDS cap");
  static_assert(kMarginBytes == 14336u, "Margin for FSM state must be 14 KiB");
};

// -----------------------------------------------------------------------------
// Fail-Closed Contract: 11 Explicit Fallback Reasons
// -----------------------------------------------------------------------------
enum class SamplingFallbackReason : uint32_t {
  kNone = 0u,
  kLdsBudgetExceeded = 1u,
  kDfaTableExceeded = 2u,
  kDryHashOverflow = 3u,
  kDfaDeadEnd = 4u,
  kNoFiniteCandidates = 5u,
  kInvalidPenaltyParam = 6u,
  kVocabOutOfRange = 7u,
  kHistoryCorrupt = 8u,
  kNonFiniteLogit = 9u,
  kHostOverride = 10u,
};

inline constexpr uint32_t kSamplingFallbackReasonCount = 11u;

STRATA_R24_HD STRATA_R24_INLINE const char* FallbackReasonName(SamplingFallbackReason reason) {
  switch (reason) {
    case SamplingFallbackReason::kNone:                return "kNone";
    case SamplingFallbackReason::kLdsBudgetExceeded:   return "kLdsBudgetExceeded";
    case SamplingFallbackReason::kDfaTableExceeded:    return "kDfaTableExceeded";
    case SamplingFallbackReason::kDryHashOverflow:     return "kDryHashOverflow";
    case SamplingFallbackReason::kDfaDeadEnd:          return "kDfaDeadEnd";
    case SamplingFallbackReason::kNoFiniteCandidates:  return "kNoFiniteCandidates";
    case SamplingFallbackReason::kInvalidPenaltyParam: return "kInvalidPenaltyParam";
    case SamplingFallbackReason::kVocabOutOfRange:     return "kVocabOutOfRange";
    case SamplingFallbackReason::kHistoryCorrupt:      return "kHistoryCorrupt";
    case SamplingFallbackReason::kNonFiniteLogit:      return "kNonFiniteLogit";
    case SamplingFallbackReason::kHostOverride:        return "kHostOverride";
  }
  return "kUnknown";
}

// -----------------------------------------------------------------------------
// Data Structures (alignas(16))
// -----------------------------------------------------------------------------

// O(1) Presence Bitset supporting up to 262,144 vocab tokens (32 KiB backing).
// Resident in WGP-accessible L2/HBM scratch; O(1) bit test/set per token.
struct alignas(16) PresenceBitset {
  std::array<uint32_t, kPresenceBitsetWords> words{};

  STRATA_R24_HD STRATA_R24_INLINE void Clear() {
    words.fill(0u);
  }

  STRATA_R24_HD STRATA_R24_INLINE void Set(uint32_t token_id) {
    if (token_id < kMaxVocabSize) {
      words[token_id >> 5u] |= (1u << (token_id & 31u));
    }
  }

  STRATA_R24_HD STRATA_R24_INLINE bool Test(uint32_t token_id) const {
    if (token_id >= kMaxVocabSize) {
      return false;
    }
    return (words[token_id >> 5u] & (1u << (token_id & 31u))) != 0u;
  }
};

// Packed 32-bit LDS penalty table slot:
//   bits [0..17]  = token_id (up to 262,143; 18 bits)
//   bits [18..31] = frequency count (up to 16,383; 14 bits, sufficient for 3,072 ring)
struct PenaltyTablePack {
  static constexpr uint32_t kEmptySlot = 0xFFFFFFFFu;
  static constexpr uint32_t kTokenMask = 0x3FFFFu;  // 18 bits
  static constexpr uint32_t kCountShift = 18u;
  static constexpr uint32_t kMaxCount = 0x3FFFu;    // 14 bits

  STRATA_R24_HD STRATA_R24_INLINE static uint32_t Pack(uint32_t token_id, uint32_t count) {
    const uint32_t clamped_count = (count > kMaxCount) ? kMaxCount : count;
    return (token_id & kTokenMask) | (clamped_count << kCountShift);
  }

  STRATA_R24_HD STRATA_R24_INLINE static uint32_t UnpackToken(uint32_t packed) {
    return packed & kTokenMask;
  }

  STRATA_R24_HD STRATA_R24_INLINE static uint32_t UnpackCount(uint32_t packed) {
    return packed >> kCountShift;
  }
};

// DRY open-addressing hash slot: 8 bytes (token_id + max_match_len)
struct alignas(8) DryHashSlot {
  uint32_t token_id = kInvalidToken;
  uint32_t max_match_len = 0u;
};
static_assert(sizeof(DryHashSlot) == SamplingLdsBudget::kDryHashSlotBytes,
              "DryHashSlot must be exactly 8 bytes");

// DRY open-addressing hash table (512 slots × 8 B = 4 KiB, max 32 probes)
struct alignas(16) DryHashTable {
  std::array<DryHashSlot, SamplingLdsBudget::kDryHashSlots> slots{};
  uint32_t occupied_count = 0u;
  uint32_t max_probe_observed = 0u;

  STRATA_R24_HD STRATA_R24_INLINE void Clear() {
    for (auto& s : slots) {
      s.token_id = kInvalidToken;
      s.max_match_len = 0u;
    }
    occupied_count = 0u;
    max_probe_observed = 0u;
  }

  STRATA_R24_HD STRATA_R24_INLINE static uint32_t HashToken(uint32_t token_id) {
    // Bijective 32-bit finalizer (Murmur3 fmix32)
    uint32_t x = token_id;
    x ^= x >> 16u;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13u;
    x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return x & (SamplingLdsBudget::kDryHashSlots - 1u);
  }

  // Returns false on hash overflow (> kDryMaxProbes or table full)
  STRATA_R24_HD STRATA_R24_INLINE bool InsertOrUpdateMax(uint32_t token_id, uint32_t match_len) {
    const uint32_t mask = SamplingLdsBudget::kDryHashSlots - 1u;
    const uint32_t base = HashToken(token_id);
    for (uint32_t probe = 0u; probe < kDryMaxProbes; ++probe) {
      const uint32_t idx = (base + probe) & mask;
      DryHashSlot& slot = slots[idx];
      if (slot.token_id == kInvalidToken) {
        slot.token_id = token_id;
        slot.max_match_len = match_len;
        ++occupied_count;
        if (probe + 1u > max_probe_observed) {
          max_probe_observed = probe + 1u;
        }
        return true;
      }
      if (slot.token_id == token_id) {
        if (match_len > slot.max_match_len) {
          slot.max_match_len = match_len;
        }
        if (probe + 1u > max_probe_observed) {
          max_probe_observed = probe + 1u;
        }
        return true;
      }
    }
    return false;  // kDryHashOverflow
  }

  STRATA_R24_HD STRATA_R24_INLINE uint32_t LookupMaxLen(uint32_t token_id) const {
    const uint32_t mask = SamplingLdsBudget::kDryHashSlots - 1u;
    const uint32_t base = HashToken(token_id);
    for (uint32_t probe = 0u; probe < kDryMaxProbes; ++probe) {
      const uint32_t idx = (base + probe) & mask;
      const DryHashSlot& slot = slots[idx];
      if (slot.token_id == kInvalidToken) {
        return 0u;
      }
      if (slot.token_id == token_id) {
        return slot.max_match_len;
      }
    }
    return 0u;
  }
};

// History Ring Buffer (3,072 × 4 B = 12 KiB token storage + validated header)
struct alignas(16) HistoryRingBuffer {
  uint32_t magic = kHistoryMagic;
  uint32_t head = 0u;       // Index of next write position in [0, 3072)
  uint32_t count = 0u;      // Number of valid tokens in [0, 3072]
  uint32_t reserved = 0u;
  std::array<uint32_t, SamplingLdsBudget::kHistoryRingSlots> tokens{};

  STRATA_R24_HD STRATA_R24_INLINE void Reset() {
    magic = kHistoryMagic;
    head = 0u;
    count = 0u;
    reserved = 0u;
    tokens.fill(0u);
  }

  STRATA_R24_HD STRATA_R24_INLINE void Push(uint32_t token_id) {
    tokens[head] = token_id;
    head = (head + 1u) % SamplingLdsBudget::kHistoryRingSlots;
    if (count < SamplingLdsBudget::kHistoryRingSlots) {
      ++count;
    }
  }

  STRATA_R24_HD STRATA_R24_INLINE bool IsValid() const {
    if (magic != kHistoryMagic) return false;
    if (head >= SamplingLdsBudget::kHistoryRingSlots) return false;
    if (count > SamplingLdsBudget::kHistoryRingSlots) return false;
    if (reserved != 0u) return false;
    return true;
  }

  // Chronological access: index 0 = oldest in ring, index (count - 1) = most recent
  STRATA_R24_HD STRATA_R24_INLINE uint32_t AtChronological(uint32_t chrono_idx) const {
    const uint32_t start =
        (head + SamplingLdsBudget::kHistoryRingSlots - count) %
        SamplingLdsBudget::kHistoryRingSlots;
    return tokens[(start + chrono_idx) % SamplingLdsBudget::kHistoryRingSlots];
  }
};

// 8-Wave Reduction Scratch Element (8 bytes per lane × 256 lanes = 2,048 B,
// plus 6,144 B auxiliary scratch = 8,192 B total = 8 KiB)
struct alignas(8) WaveReducePair {
  float logit = -std::numeric_limits<float>::infinity();
  uint32_t token_id = kInvalidToken;
};
static_assert(sizeof(WaveReducePair) == 8u, "WaveReducePair must be 8 bytes");

// Exact 50 KiB CTA-LDS Arena Layout (verified via static_assert <= 64 KiB)
struct alignas(16) SamplingLdsArena {
  // 1. History Ring: 12 KiB
  std::array<uint32_t, SamplingLdsBudget::kHistoryRingSlots> history_ring{};
  // 2. Penalty Table: 2 KiB
  std::array<uint32_t, SamplingLdsBudget::kPenaltyTableSlots> penalty_table{};
  // 3. Compact JSON DFA Transition Table: 24 KiB
  std::array<uint8_t, SamplingLdsBudget::kDfaTableMaxBytes> dfa_table_bytes{};
  // 4. DRY Open-Addressing Hash Table: 4 KiB
  std::array<DryHashSlot, SamplingLdsBudget::kDryHashSlots> dry_hash_slots{};
  // 5. 8-Wave Reduction + Scratch: 8 KiB
  std::array<WaveReducePair, kThreadsPerCta> wave_pairs{};               // 2,048 B
  std::array<uint32_t, (SamplingLdsBudget::kWaveReductionBytes -
                        kThreadsPerCta * sizeof(WaveReducePair)) /
                           sizeof(uint32_t)>
      scratch_words{};  // 6,144 B
};

static_assert(alignof(SamplingLdsArena) >= 16u, "SamplingLdsArena must be 16-byte aligned");
static_assert(sizeof(SamplingLdsArena) == SamplingLdsBudget::kTotalBytes,
              "SamplingLdsArena must match exact 50 KiB LDS budget");
static_assert(sizeof(SamplingLdsArena) <= SamplingLdsBudget::kCtaLdsCapBytes,
              "SamplingLdsArena must fit inside RDNA3 64 KiB CTA-LDS cap");

// -----------------------------------------------------------------------------
// Equivalence-Class Compressed Flat JSON Object DFA (<= 24 KiB in LDS)
// -----------------------------------------------------------------------------
enum class JsonTokenClass : uint16_t {
  kLBrace = 0u,      // '{'
  kRBrace = 1u,      // '}'
  kQuote = 2u,       // '"'
  kColon = 3u,       // ':'
  kComma = 4u,       // ','
  kStringChar = 5u,  // key or string value characters (escaped/safe)
  kNumber = 6u,      // numeric literal token (e.g., "0", "42", "-3.14")
  kLiteral = 7u,     // boolean / null literal ("true", "false", "null")
  kWhitespace = 8u,  // ' ', '\n', '\t'
  kInvalid = 9u,     // disallowed token in flat JSON object
  kCount = 10u
};

struct alignas(16) CompactJsonDfaHeader {
  uint16_t num_states = 0u;
  uint16_t num_classes = 0u;
  uint16_t start_state = 0u;
  uint16_t reserved = 0u;
  uint32_t table_bytes = 0u;
  uint32_t flags = 0u;
};
static_assert(sizeof(CompactJsonDfaHeader) == 16u, "CompactJsonDfaHeader must be 16 bytes");

struct alignas(16) CompactJsonDfa {
  CompactJsonDfaHeader header{};
  // Flat transition matrix: transitions[state * num_classes + token_class] -> next_state
  std::vector<uint16_t> transitions;
  // Minimum tokens required from state s to reach an accepting state (0 if accepting)
  std::vector<uint16_t> min_tokens_to_accept;
  // 1 if accepting state, 0 otherwise
  std::vector<uint8_t> is_accept;
  // Per-vocab equivalence class compression: token_class[token_id] -> uint16_t class
  std::vector<uint16_t> token_class;

  uint32_t SerializedLdsBytes() const {
    const uint64_t trans_bytes = static_cast<uint64_t>(transitions.size()) * sizeof(uint16_t);
    const uint64_t reach_bytes = static_cast<uint64_t>(min_tokens_to_accept.size()) * sizeof(uint16_t);
    const uint64_t accept_bytes = static_cast<uint64_t>(is_accept.size()) * sizeof(uint8_t);
    const uint64_t raw = sizeof(CompactJsonDfaHeader) + trans_bytes + reach_bytes + accept_bytes;
    // Align up to 16 bytes for LDS packing
    return static_cast<uint32_t>((raw + 15ull) & ~15ull);
  }

  bool SerializeIntoLds(std::array<uint8_t, SamplingLdsBudget::kDfaTableMaxBytes>& lds_buf) const {
    const uint32_t needed = SerializedLdsBytes();
    if (needed > SamplingLdsBudget::kDfaTableMaxBytes) {
      return false;
    }
    std::memset(lds_buf.data(), 0, needed);
    CompactJsonDfaHeader hdr = header;
    hdr.table_bytes = needed;
    size_t offset = 0u;
    std::memcpy(lds_buf.data() + offset, &hdr, sizeof(hdr));
    offset += sizeof(hdr);
    if (!transitions.empty()) {
      const size_t n = transitions.size() * sizeof(uint16_t);
      std::memcpy(lds_buf.data() + offset, transitions.data(), n);
      offset += n;
    }
    if (!min_tokens_to_accept.empty()) {
      const size_t n = min_tokens_to_accept.size() * sizeof(uint16_t);
      std::memcpy(lds_buf.data() + offset, min_tokens_to_accept.data(), n);
      offset += n;
    }
    if (!is_accept.empty()) {
      const size_t n = is_accept.size() * sizeof(uint8_t);
      std::memcpy(lds_buf.data() + offset, is_accept.data(), n);
    }
    return true;
  }

  // Compute exact min_tokens_to_accept via reverse relaxation from accepting states
  void ComputeReachability() {
    const uint16_t S = header.num_states;
    const uint16_t C = header.num_classes;
    min_tokens_to_accept.assign(S, kUnreachableAccept);
    for (uint16_t s = 0u; s < S; ++s) {
      if (s < is_accept.size() && is_accept[s] != 0u) {
        min_tokens_to_accept[s] = 0u;
      }
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (uint16_t s = 0u; s < S; ++s) {
        for (uint16_t c = 0u; c < C; ++c) {
          const uint16_t ns = transitions[static_cast<size_t>(s) * C + c];
          if (ns != kInvalidDfaState && ns < S &&
              min_tokens_to_accept[ns] != kUnreachableAccept) {
            const uint16_t cand = static_cast<uint16_t>(min_tokens_to_accept[ns] + 1u);
            if (cand < min_tokens_to_accept[s]) {
              min_tokens_to_accept[s] = cand;
              changed = true;
            }
          }
        }
      }
    }
    header.table_bytes = SerializedLdsBytes();
  }

  STRATA_R24_HD STRATA_R24_INLINE uint16_t StepState(uint16_t state, uint32_t token_id) const {
    if (state >= header.num_states || token_id >= token_class.size()) {
      return kInvalidDfaState;
    }
    const uint16_t cls = token_class[token_id];
    if (cls >= header.num_classes) {
      return kInvalidDfaState;
    }
    return transitions[static_cast<size_t>(state) * header.num_classes + cls];
  }
};

// Factory for the canonical equivalence-class compressed flat JSON object DFA:
// Matches: { } | { " key " : ( " val " | number | literal ) ( , " key " : ... )* }
inline CompactJsonDfa BuildFlatJsonObjectDfa(std::vector<uint16_t> token_classes) {
  // States:
  // 0: S_Start         (expect '{' or ws)
  // 1: S_AfterLBrace   (expect '}' or '"' or ws)
  // 2: S_InKeyStart    (expect kStringChar - non-empty key)
  // 3: S_InKeyBody     (expect kStringChar or '"')
  // 4: S_AfterKey      (expect ':' or ws)
  // 5: S_AfterColon    (expect '"' or kNumber or kLiteral or ws)
  // 6: S_InValStr      (expect kStringChar or '"')
  // 7: S_AfterVal      (expect ',' or '}' or ws)
  // 8: S_AfterComma    (expect '"' or ws)
  // 9: S_Accept        (accepting state; optional trailing ws)
  constexpr uint16_t kNumStates = 10u;
  constexpr uint16_t kNumClasses = static_cast<uint16_t>(JsonTokenClass::kCount);

  CompactJsonDfa dfa;
  dfa.header.num_states = kNumStates;
  dfa.header.num_classes = kNumClasses;
  dfa.header.start_state = 0u;
  dfa.transitions.assign(static_cast<size_t>(kNumStates) * kNumClasses, kInvalidDfaState);
  dfa.is_accept.assign(kNumStates, 0u);
  dfa.is_accept[9u] = 1u;
  dfa.token_class = std::move(token_classes);

  auto set_t = [&](uint16_t s, JsonTokenClass cls, uint16_t ns) {
    dfa.transitions[static_cast<size_t>(s) * kNumClasses + static_cast<uint16_t>(cls)] = ns;
  };

  set_t(0u, JsonTokenClass::kLBrace, 1u);
  set_t(0u, JsonTokenClass::kWhitespace, 0u);

  set_t(1u, JsonTokenClass::kRBrace, 9u);
  set_t(1u, JsonTokenClass::kQuote, 2u);
  set_t(1u, JsonTokenClass::kWhitespace, 1u);

  set_t(2u, JsonTokenClass::kStringChar, 3u);

  set_t(3u, JsonTokenClass::kStringChar, 3u);
  set_t(3u, JsonTokenClass::kQuote, 4u);

  set_t(4u, JsonTokenClass::kColon, 5u);
  set_t(4u, JsonTokenClass::kWhitespace, 4u);

  set_t(5u, JsonTokenClass::kQuote, 6u);
  set_t(5u, JsonTokenClass::kNumber, 7u);
  set_t(5u, JsonTokenClass::kLiteral, 7u);
  set_t(5u, JsonTokenClass::kWhitespace, 5u);

  set_t(6u, JsonTokenClass::kStringChar, 6u);
  set_t(6u, JsonTokenClass::kQuote, 7u);

  set_t(7u, JsonTokenClass::kComma, 8u);
  set_t(7u, JsonTokenClass::kRBrace, 9u);
  set_t(7u, JsonTokenClass::kWhitespace, 7u);

  set_t(8u, JsonTokenClass::kQuote, 2u);
  set_t(8u, JsonTokenClass::kWhitespace, 8u);

  set_t(9u, JsonTokenClass::kWhitespace, 9u);

  dfa.ComputeReachability();
  return dfa;
}

// -----------------------------------------------------------------------------
// Sampling Configuration & Result (alignas(16), Zero Environment Lookups)
// -----------------------------------------------------------------------------
struct alignas(16) SamplingConfig {
  // Stage 1: Repetition -> Presence -> Frequency
  float repetition_penalty = 1.0f;   // Valid: (0.0, 10.0]
  float presence_penalty = 0.0f;     // Valid: [-2.0, 2.0]
  float frequency_penalty = 0.0f;    // Valid: [-2.0, 2.0]
  uint32_t penalty_last_n = SamplingLdsBudget::kHistoryRingSlots;

  // Stage 2: DRY n-gram suffix penalty
  float dry_multiplier = 0.0f;       // Valid: >= 0.0 (0 disables DRY)
  float dry_base = 1.75f;            // Valid: >= 1.0 when DRY active
  float dry_penalty_cap = 20.0f;     // Valid: >= 0.0
  uint32_t dry_allowed_length = 2u;  // Valid: >= 1 when DRY active
  uint32_t dry_penalty_last_n = SamplingLdsBudget::kHistoryRingSlots;

  // Stage 3: Compact JSON DFA
  bool enable_json_dfa = false;
  uint16_t current_dfa_state = 0u;
  uint32_t remaining_tokens = 1u;    // Including the token about to be sampled

  // Budget & Override Controls
  uint32_t extra_fsm_lds_bytes = 0u;  // Additional FSM state LDS reservation
  bool host_override = false;         // Explicit host fallback trigger
};

struct alignas(16) SamplingResult {
  uint32_t selected_token = kInvalidToken;
  float selected_logit = -std::numeric_limits<float>::infinity();
  uint16_t next_dfa_state = kInvalidDfaState;
  uint16_t reserved = 0u;
  uint32_t valid_candidate_count = 0u;
  SamplingFallbackReason fallback_reason = SamplingFallbackReason::kNone;
  bool fallback_to_host = false;
  uint32_t dry_matches_applied = 0u;
  uint32_t dry_max_probe_len = 0u;
};

// -----------------------------------------------------------------------------
// Validation Helpers
// -----------------------------------------------------------------------------
namespace detail {

inline bool IsValidPenaltyConfig(const SamplingConfig& cfg) {
  if (!std::isfinite(cfg.repetition_penalty) ||
      cfg.repetition_penalty <= 0.0f ||
      cfg.repetition_penalty > 10.0f) {
    return false;
  }
  if (!std::isfinite(cfg.presence_penalty) ||
      cfg.presence_penalty < -2.0f ||
      cfg.presence_penalty > 2.0f) {
    return false;
  }
  if (!std::isfinite(cfg.frequency_penalty) ||
      cfg.frequency_penalty < -2.0f ||
      cfg.frequency_penalty > 2.0f) {
    return false;
  }
  if (!std::isfinite(cfg.dry_multiplier) || cfg.dry_multiplier < 0.0f) {
    return false;
  }
  if (!std::isfinite(cfg.dry_base) || cfg.dry_base <= 0.0f) {
    return false;
  }
  if (!std::isfinite(cfg.dry_penalty_cap) || cfg.dry_penalty_cap < 0.0f) {
    return false;
  }
  if (cfg.dry_multiplier > 0.0f) {
    if (cfg.dry_base < 1.0f || cfg.dry_allowed_length < 1u) {
      return false;
    }
  }
  return true;
}

inline SamplingResult MakeFallback(SamplingFallbackReason reason) {
  SamplingResult res{};
  res.selected_token = kInvalidToken;
  res.selected_logit = -std::numeric_limits<float>::infinity();
  res.next_dfa_state = kInvalidDfaState;
  res.valid_candidate_count = 0u;
  res.fallback_reason = reason;
  res.fallback_to_host = true;
  return res;
}

// NaN or +inf in raw input logits is a numerical fault (kNonFiniteLogit).
// -inf in raw input logits denotes a pre-masked/banned candidate token.
inline bool IsCorruptRawLogit(float v) {
  return std::isnan(v) || (std::isinf(v) && v > 0.0f);
}

// Deterministic Wave32 tie-breaking comparator: higher logit wins; lower token_id breaks ties
STRATA_R24_HD STRATA_R24_INLINE WaveReducePair BetterCandidate(const WaveReducePair& a,
                                                               const WaveReducePair& b) {
  const bool a_valid = (a.token_id != kInvalidToken) && std::isfinite(a.logit);
  const bool b_valid = (b.token_id != kInvalidToken) && std::isfinite(b.logit);
  if (!a_valid) return b_valid ? b : WaveReducePair{};
  if (!b_valid) return a;
  if (b.logit > a.logit) return b;
  if (a.logit > b.logit) return a;
  return (b.token_id < a.token_id) ? b : a;
}

// Read compact DFA fields directly from serialized LDS byte buffer
struct LdsDfaView {
  CompactJsonDfaHeader hdr{};
  const uint16_t* transitions = nullptr;
  const uint16_t* min_tokens_to_accept = nullptr;
  const uint8_t* is_accept = nullptr;

  static LdsDfaView Bind(const std::array<uint8_t, SamplingLdsBudget::kDfaTableMaxBytes>& buf) {
    LdsDfaView v{};
    std::memcpy(&v.hdr, buf.data(), sizeof(CompactJsonDfaHeader));
    size_t offset = sizeof(CompactJsonDfaHeader);
    const size_t trans_count =
        static_cast<size_t>(v.hdr.num_states) * static_cast<size_t>(v.hdr.num_classes);
    v.transitions = reinterpret_cast<const uint16_t*>(buf.data() + offset);
    offset += trans_count * sizeof(uint16_t);
    v.min_tokens_to_accept = reinterpret_cast<const uint16_t*>(buf.data() + offset);
    offset += static_cast<size_t>(v.hdr.num_states) * sizeof(uint16_t);
    v.is_accept = buf.data() + offset;
    return v;
  }
};

}  // namespace detail

// -----------------------------------------------------------------------------
// In-WGP Constrained Sampler (RDNA3 8-Wave Wave32 CTA-LDS Execution Model)
// -----------------------------------------------------------------------------
class InWgpConstrainedSampler {
 public:
  // Executes the full Phase 2 In-WGP constrained sampling pipeline using an
  // explicit 50 KiB CTA-LDS arena and O(1) presence bitset.
  // `logits_inout` is updated in-place with post-penalty / post-DFA logits
  // (on fallback, fail-closed result is returned and fallback_to_host = true).
  static SamplingResult Execute(
      std::span<float> logits_inout,
      const HistoryRingBuffer& history,
      const SamplingConfig& cfg,
      const CompactJsonDfa* dfa,
      SamplingLdsArena& lds,
      PresenceBitset& presence_bitset) {
    // 0. Fail-closed pre-flight validation
    if (cfg.host_override) {
      return detail::MakeFallback(SamplingFallbackReason::kHostOverride);
    }

    const uint64_t total_lds_needed =
        static_cast<uint64_t>(SamplingLdsBudget::kTotalBytes) +
        static_cast<uint64_t>(cfg.extra_fsm_lds_bytes);
    if (total_lds_needed > SamplingLdsBudget::kCtaLdsCapBytes) {
      return detail::MakeFallback(SamplingFallbackReason::kLdsBudgetExceeded);
    }

    if (!detail::IsValidPenaltyConfig(cfg)) {
      return detail::MakeFallback(SamplingFallbackReason::kInvalidPenaltyParam);
    }

    const size_t vocab_size = logits_inout.size();
    if (vocab_size == 0u || vocab_size > kMaxVocabSize) {
      return detail::MakeFallback(SamplingFallbackReason::kVocabOutOfRange);
    }

    if (!history.IsValid()) {
      return detail::MakeFallback(SamplingFallbackReason::kHistoryCorrupt);
    }

    if (cfg.enable_json_dfa) {
      if (dfa == nullptr) {
        return detail::MakeFallback(SamplingFallbackReason::kDfaDeadEnd);
      }
      if (dfa->SerializedLdsBytes() > SamplingLdsBudget::kDfaTableMaxBytes) {
        return detail::MakeFallback(SamplingFallbackReason::kDfaTableExceeded);
      }
      if (dfa->token_class.size() < vocab_size) {
        return detail::MakeFallback(SamplingFallbackReason::kVocabOutOfRange);
      }
      if (cfg.current_dfa_state >= dfa->header.num_states || cfg.remaining_tokens == 0u) {
        return detail::MakeFallback(SamplingFallbackReason::kDfaDeadEnd);
      }
      if (!dfa->SerializeIntoLds(lds.dfa_table_bytes)) {
        return detail::MakeFallback(SamplingFallbackReason::kDfaTableExceeded);
      }
    }

    // Validate raw input logits: NaN or +inf is a numerical fault; -inf is pre-masked
    for (size_t t = 0u; t < vocab_size; ++t) {
      if (detail::IsCorruptRawLogit(logits_inout[t])) {
        return detail::MakeFallback(SamplingFallbackReason::kNonFiniteLogit);
      }
    }

    // Stage 0.5: Stage chronological history ring into 12 KiB LDS buffer
    const uint32_t hist_n = history.count;
    for (uint32_t i = 0u; i < hist_n; ++i) {
      const uint32_t tok = history.AtChronological(i);
      if (tok >= vocab_size) {
        return detail::MakeFallback(SamplingFallbackReason::kVocabOutOfRange);
      }
      lds.history_ring[i] = tok;
    }

    // Stage 1: Populate O(1) presence bitset & 2 KiB LDS penalty table
    presence_bitset.Clear();
    lds.penalty_table.fill(PenaltyTablePack::kEmptySlot);

    const uint32_t pen_window = std::min(hist_n, cfg.penalty_last_n);
    const uint32_t pen_start = hist_n - pen_window;

    // LDS holds 512 hot entries; spilled counts use L2/HBM scratch
    std::vector<uint32_t> freq_counts(vocab_size, 0u);
    uint32_t lds_pen_used = 0u;

    for (uint32_t i = pen_start; i < hist_n; ++i) {
      const uint32_t tok = lds.history_ring[i];
      presence_bitset.Set(tok);
      const uint32_t new_cnt = ++freq_counts[tok];

      // Maintain 512-slot LDS penalty table (open addressing for hot tokens)
      const uint32_t mask = SamplingLdsBudget::kPenaltyTableSlots - 1u;
      const uint32_t base = DryHashTable::HashToken(tok) & mask;
      for (uint32_t p = 0u; p < kDryMaxProbes; ++p) {
        const uint32_t idx = (base + p) & mask;
        const uint32_t entry = lds.penalty_table[idx];
        if (entry == PenaltyTablePack::kEmptySlot) {
          if (lds_pen_used < SamplingLdsBudget::kPenaltyTableSlots) {
            lds.penalty_table[idx] = PenaltyTablePack::Pack(tok, new_cnt);
            ++lds_pen_used;
          }
          break;
        }
        if (PenaltyTablePack::UnpackToken(entry) == tok) {
          lds.penalty_table[idx] = PenaltyTablePack::Pack(tok, new_cnt);
          break;
        }
      }
    }

    // Stage 2: DRY n-gram suffix scan into 4 KiB LDS open-addressing hash table
    DryHashTable dry_table{};
    dry_table.Clear();
    if (cfg.dry_multiplier > 0.0f && hist_n >= cfg.dry_allowed_length + 1u) {
      const uint32_t dry_window = std::min(hist_n, cfg.dry_penalty_last_n);
      const uint32_t dry_start = hist_n - dry_window;
      // Parallel scan across candidate match positions i in [dry_start + 1, hist_n - 1]
      for (uint32_t i = dry_start + 1u; i < hist_n; ++i) {
        uint32_t match_len = 0u;
        while (match_len < i && (hist_n - 1u - match_len) >= dry_start) {
          const uint32_t left_idx = i - 1u - match_len;
          const uint32_t right_idx = hist_n - 1u - match_len;
          if (left_idx < dry_start) break;
          if (lds.history_ring[left_idx] != lds.history_ring[right_idx]) {
            break;
          }
          ++match_len;
        }
        if (match_len >= cfg.dry_allowed_length) {
          const uint32_t target_tok = lds.history_ring[i];
          if (!dry_table.InsertOrUpdateMax(target_tok, match_len)) {
            return detail::MakeFallback(SamplingFallbackReason::kDryHashOverflow);
          }
        }
      }
    }
    // Mirror DRY table into LDS arena (4 KiB)
    lds.dry_hash_slots = dry_table.slots;

    // Bind DFA view from LDS arena if enabled
    detail::LdsDfaView dfa_view{};
    if (cfg.enable_json_dfa) {
      dfa_view = detail::LdsDfaView::Bind(lds.dfa_table_bytes);
    }

    // Stage 3: Per-token pipeline in EXACT order:
    //   1. Repetition penalty -> Presence penalty -> Frequency penalty
    //   2. DRY n-gram suffix penalty
    //   3. Equivalence-class compressed flat JSON DFA + reachability filter
    //   4. 8-wave Wave32 CTA reduction in LDS
    for (uint32_t tid = 0u; tid < kThreadsPerCta; ++tid) {
      lds.wave_pairs[tid] = WaveReducePair{};
    }

    uint32_t dfa_allowed_count = 0u;
    uint32_t finite_candidate_count = 0u;
    uint32_t dry_applied_count = 0u;
    const uint32_t budget_after_emit =
        (cfg.remaining_tokens > 0u) ? (cfg.remaining_tokens - 1u) : 0u;

    for (size_t t = 0u; t < vocab_size; ++t) {
      const uint32_t tok = static_cast<uint32_t>(t);
      float logit = logits_inout[t];
      const bool pre_masked = !std::isfinite(logit);  // -inf pre-mask

      if (!pre_masked) {
        // 1a. Repetition penalty
        const bool present = presence_bitset.Test(tok);
        if (present && cfg.repetition_penalty != 1.0f) {
          if (logit > 0.0f) {
            logit /= cfg.repetition_penalty;
          } else {
            logit *= cfg.repetition_penalty;
          }
        }

        // 1b. Presence penalty (O(1) bitset)
        if (present && cfg.presence_penalty != 0.0f) {
          logit -= cfg.presence_penalty;
        }

        // 1c. Frequency penalty
        const uint32_t freq = freq_counts[t];
        if (freq > 0u && cfg.frequency_penalty != 0.0f) {
          logit -= cfg.frequency_penalty * static_cast<float>(freq);
        }

        // 2. DRY n-gram suffix penalty
        if (cfg.dry_multiplier > 0.0f) {
          const uint32_t dry_len = dry_table.LookupMaxLen(tok);
          if (dry_len >= cfg.dry_allowed_length) {
            const float exponent = static_cast<float>(dry_len - cfg.dry_allowed_length);
            const float raw_pen = cfg.dry_multiplier * std::pow(cfg.dry_base, exponent);
            const float capped_pen = std::min(cfg.dry_penalty_cap, raw_pen);
            logit -= capped_pen;
            ++dry_applied_count;
          }
        }

        if (!std::isfinite(logit)) {
          return detail::MakeFallback(SamplingFallbackReason::kNonFiniteLogit);
        }
      }

      // 3. Equivalence-class compressed flat JSON DFA + reachability filter
      bool allowed = true;
      if (cfg.enable_json_dfa) {
        const uint16_t cls = dfa->token_class[t];
        if (cls >= dfa_view.hdr.num_classes) {
          allowed = false;
        } else {
          const uint16_t ns = dfa_view.transitions[
              static_cast<size_t>(cfg.current_dfa_state) * dfa_view.hdr.num_classes + cls];
          if (ns == kInvalidDfaState || ns >= dfa_view.hdr.num_states) {
            allowed = false;
          } else {
            const uint16_t min_to_acc = dfa_view.min_tokens_to_accept[ns];
            if (min_to_acc == kUnreachableAccept || min_to_acc > budget_after_emit) {
              allowed = false;
            }
          }
        }
        if (allowed) {
          ++dfa_allowed_count;
        }
      }

      if (!allowed || pre_masked) {
        logits_inout[t] = -std::numeric_limits<float>::infinity();
      } else {
        logits_inout[t] = logit;
        ++finite_candidate_count;
        // Strided 256-thread (8 Wave32) local lane accumulation
        const uint32_t lane_slot = tok & (kThreadsPerCta - 1u);
        WaveReducePair cand{logit, tok};
        lds.wave_pairs[lane_slot] = detail::BetterCandidate(lds.wave_pairs[lane_slot], cand);
      }
    }

    if (cfg.enable_json_dfa && dfa_allowed_count == 0u) {
      return detail::MakeFallback(SamplingFallbackReason::kDfaDeadEnd);
    }

    // Stage 4: Two-level 8-wave Wave32 reduction in LDS
    // Level 1: Intra-wave tree reduction across 32 lanes (equivalent to safe
    // Wave32 __shfl_xor / DPP with bound control enabled).
    std::array<WaveReducePair, kWavesPerCta> wave_winners{};
    for (uint32_t w = 0u; w < kWavesPerCta; ++w) {
      const uint32_t base = w * kWaveSize;
      // Tree reduction: stride 16 -> 8 -> 4 -> 2 -> 1
      for (uint32_t stride = kWaveSize >> 1u; stride > 0u; stride >>= 1u) {
        for (uint32_t lane = 0u; lane < stride; ++lane) {
          lds.wave_pairs[base + lane] = detail::BetterCandidate(
              lds.wave_pairs[base + lane], lds.wave_pairs[base + lane + stride]);
        }
      }
      wave_winners[w] = lds.wave_pairs[base];
    }

    // Level 2: Cross-wave reduction across 8 wave winners
    WaveReducePair final_best = wave_winners[0u];
    for (uint32_t w = 1u; w < kWavesPerCta; ++w) {
      final_best = detail::BetterCandidate(final_best, wave_winners[w]);
    }

    if (final_best.token_id == kInvalidToken || !std::isfinite(final_best.logit) ||
        finite_candidate_count == 0u) {
      return detail::MakeFallback(SamplingFallbackReason::kNoFiniteCandidates);
    }

    SamplingResult res{};
    res.selected_token = final_best.token_id;
    res.selected_logit = final_best.logit;
    res.valid_candidate_count = finite_candidate_count;
    res.fallback_reason = SamplingFallbackReason::kNone;
    res.fallback_to_host = false;
    res.dry_matches_applied = dry_applied_count;
    res.dry_max_probe_len = dry_table.max_probe_observed;
    if (cfg.enable_json_dfa) {
      res.next_dfa_state = dfa->StepState(cfg.current_dfa_state, res.selected_token);
    } else {
      res.next_dfa_state = kInvalidDfaState;
    }
    return res;
  }
};

// -----------------------------------------------------------------------------
// Independent Scalar CPU Reference Sampler (for bit-exact parity verification)
// -----------------------------------------------------------------------------
class CpuReferenceConstrainedSampler {
 public:
  static SamplingResult Execute(
      std::span<float> logits_inout,
      const HistoryRingBuffer& history,
      const SamplingConfig& cfg,
      const CompactJsonDfa* dfa) {
    if (cfg.host_override) {
      return detail::MakeFallback(SamplingFallbackReason::kHostOverride);
    }
    const uint64_t total_lds_needed =
        static_cast<uint64_t>(SamplingLdsBudget::kTotalBytes) +
        static_cast<uint64_t>(cfg.extra_fsm_lds_bytes);
    if (total_lds_needed > SamplingLdsBudget::kCtaLdsCapBytes) {
      return detail::MakeFallback(SamplingFallbackReason::kLdsBudgetExceeded);
    }
    if (!detail::IsValidPenaltyConfig(cfg)) {
      return detail::MakeFallback(SamplingFallbackReason::kInvalidPenaltyParam);
    }
    const size_t vocab_size = logits_inout.size();
    if (vocab_size == 0u || vocab_size > kMaxVocabSize) {
      return detail::MakeFallback(SamplingFallbackReason::kVocabOutOfRange);
    }
    if (!history.IsValid()) {
      return detail::MakeFallback(SamplingFallbackReason::kHistoryCorrupt);
    }
    if (cfg.enable_json_dfa) {
      if (dfa == nullptr) {
        return detail::MakeFallback(SamplingFallbackReason::kDfaDeadEnd);
      }
      if (dfa->SerializedLdsBytes() > SamplingLdsBudget::kDfaTableMaxBytes) {
        return detail::MakeFallback(SamplingFallbackReason::kDfaTableExceeded);
      }
      if (dfa->token_class.size() < vocab_size) {
        return detail::MakeFallback(SamplingFallbackReason::kVocabOutOfRange);
      }
      if (cfg.current_dfa_state >= dfa->header.num_states || cfg.remaining_tokens == 0u) {
        return detail::MakeFallback(SamplingFallbackReason::kDfaDeadEnd);
      }
    }
    for (size_t t = 0u; t < vocab_size; ++t) {
      if (detail::IsCorruptRawLogit(logits_inout[t])) {
        return detail::MakeFallback(SamplingFallbackReason::kNonFiniteLogit);
      }
    }

    // Extract chronological history
    std::vector<uint32_t> hist(history.count, 0u);
    for (uint32_t i = 0u; i < history.count; ++i) {
      const uint32_t tok = history.AtChronological(i);
      if (tok >= vocab_size) {
        return detail::MakeFallback(SamplingFallbackReason::kVocabOutOfRange);
      }
      hist[i] = tok;
    }

    // Presence and frequency counts in penalty window
    std::vector<uint8_t> present(vocab_size, 0u);
    std::vector<uint32_t> freq(vocab_size, 0u);
    const uint32_t pen_window = std::min<uint32_t>(history.count, cfg.penalty_last_n);
    for (uint32_t i = history.count - pen_window; i < history.count; ++i) {
      present[hist[i]] = 1u;
      ++freq[hist[i]];
    }

    // DRY n-gram suffix scan (independent scalar vector + overflow parity check)
    std::vector<uint32_t> dry_max_len(vocab_size, 0u);
    DryHashTable dry_probe_guard{};
    dry_probe_guard.Clear();
    if (cfg.dry_multiplier > 0.0f && history.count >= cfg.dry_allowed_length + 1u) {
      const uint32_t dry_window = std::min<uint32_t>(history.count, cfg.dry_penalty_last_n);
      const uint32_t dry_start = history.count - dry_window;
      for (uint32_t i = dry_start + 1u; i < history.count; ++i) {
        uint32_t len = 0u;
        while (len < i && (i - 1u - len) >= dry_start) {
          if (hist[i - 1u - len] != hist[history.count - 1u - len]) {
            break;
          }
          ++len;
        }
        if (len >= cfg.dry_allowed_length) {
          const uint32_t target = hist[i];
          if (!dry_probe_guard.InsertOrUpdateMax(target, len)) {
            return detail::MakeFallback(SamplingFallbackReason::kDryHashOverflow);
          }
          if (len > dry_max_len[target]) {
            dry_max_len[target] = len;
          }
        }
      }
    }

    // Apply penalties in exact order + JSON DFA filter + scalar argmax
    uint32_t best_tok = kInvalidToken;
    float best_logit = -std::numeric_limits<float>::infinity();
    uint32_t dfa_allowed = 0u;
    uint32_t finite_count = 0u;
    uint32_t dry_applied = 0u;
    const uint32_t budget_after_emit =
        (cfg.remaining_tokens > 0u) ? (cfg.remaining_tokens - 1u) : 0u;

    for (size_t t = 0u; t < vocab_size; ++t) {
      float logit = logits_inout[t];
      const bool pre_masked = !std::isfinite(logit);

      if (!pre_masked) {
        // 1. Repetition -> Presence -> Frequency
        if (present[t] && cfg.repetition_penalty != 1.0f) {
          logit = (logit > 0.0f) ? (logit / cfg.repetition_penalty)
                                 : (logit * cfg.repetition_penalty);
        }
        if (present[t] && cfg.presence_penalty != 0.0f) {
          logit -= cfg.presence_penalty;
        }
        if (freq[t] > 0u && cfg.frequency_penalty != 0.0f) {
          logit -= cfg.frequency_penalty * static_cast<float>(freq[t]);
        }

        // 2. DRY penalty
        if (cfg.dry_multiplier > 0.0f && dry_max_len[t] >= cfg.dry_allowed_length) {
          const float exp_v = static_cast<float>(dry_max_len[t] - cfg.dry_allowed_length);
          const float pen = std::min(cfg.dry_penalty_cap,
                                     cfg.dry_multiplier * std::pow(cfg.dry_base, exp_v));
          logit -= pen;
          ++dry_applied;
        }

        if (!std::isfinite(logit)) {
          return detail::MakeFallback(SamplingFallbackReason::kNonFiniteLogit);
        }
      }

      // 3. Compact JSON DFA + reachability filter
      bool allowed = true;
      if (cfg.enable_json_dfa) {
        const uint16_t ns = dfa->StepState(cfg.current_dfa_state, static_cast<uint32_t>(t));
        if (ns == kInvalidDfaState || ns >= dfa->header.num_states) {
          allowed = false;
        } else {
          const uint16_t min_acc = dfa->min_tokens_to_accept[ns];
          if (min_acc == kUnreachableAccept || min_acc > budget_after_emit) {
            allowed = false;
          }
        }
        if (allowed) ++dfa_allowed;
      }

      if (!allowed || pre_masked) {
        logits_inout[t] = -std::numeric_limits<float>::infinity();
      } else {
        logits_inout[t] = logit;
        ++finite_count;
        if (best_tok == kInvalidToken || logit > best_logit) {
          best_logit = logit;
          best_tok = static_cast<uint32_t>(t);
        }
      }
    }

    if (cfg.enable_json_dfa && dfa_allowed == 0u) {
      return detail::MakeFallback(SamplingFallbackReason::kDfaDeadEnd);
    }
    if (best_tok == kInvalidToken || !std::isfinite(best_logit) || finite_count == 0u) {
      return detail::MakeFallback(SamplingFallbackReason::kNoFiniteCandidates);
    }

    SamplingResult res{};
    res.selected_token = best_tok;
    res.selected_logit = best_logit;
    res.valid_candidate_count = finite_count;
    res.fallback_reason = SamplingFallbackReason::kNone;
    res.fallback_to_host = false;
    res.dry_matches_applied = dry_applied;
    res.dry_max_probe_len = dry_probe_guard.max_probe_observed;
    if (cfg.enable_json_dfa) {
      res.next_dfa_state = dfa->StepState(cfg.current_dfa_state, best_tok);
    }
    return res;
  }
};

}  // namespace strata::r24::gpu_mcu
