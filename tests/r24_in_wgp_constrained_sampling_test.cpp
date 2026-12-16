#include "engine/gpu_mcu/r24_in_wgp_constrained_sampling.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace strata::r24::gpu_mcu;

int g_tests_run = 0;
int g_tests_passed = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << #cond     \
                << ")\n";                                                        \
      return false;                                                              \
    }                                                                            \
  } while (false)

bool BitExactFloatEqual(float a, float b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  if (a == b) return true;  // handles +0.0f == -0.0f and matching infinities
  uint32_t ua = 0u, ub = 0u;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

bool VerifyParity(const std::vector<float>& raw_logits,
                  const HistoryRingBuffer& history,
                  const SamplingConfig& cfg,
                  const CompactJsonDfa* dfa,
                  SamplingResult* out_res = nullptr,
                  std::vector<float>* out_logits = nullptr) {
  auto lds = std::make_unique<SamplingLdsArena>();
  auto bitset = std::make_unique<PresenceBitset>();

  std::vector<float> gpu_logits = raw_logits;
  std::vector<float> cpu_logits = raw_logits;

  const SamplingResult gpu_res = InWgpConstrainedSampler::Execute(
      gpu_logits, history, cfg, dfa, *lds, *bitset);
  const SamplingResult cpu_res = CpuReferenceConstrainedSampler::Execute(
      cpu_logits, history, cfg, dfa);

  CHECK(gpu_res.fallback_to_host == cpu_res.fallback_to_host);
  CHECK(gpu_res.fallback_reason == cpu_res.fallback_reason);
  CHECK(gpu_res.selected_token == cpu_res.selected_token);
  CHECK(BitExactFloatEqual(gpu_res.selected_logit, cpu_res.selected_logit));
  CHECK(gpu_res.next_dfa_state == cpu_res.next_dfa_state);
  CHECK(gpu_res.valid_candidate_count == cpu_res.valid_candidate_count);
  CHECK(gpu_res.dry_matches_applied == cpu_res.dry_matches_applied);

  if (!gpu_res.fallback_to_host) {
    CHECK(gpu_logits.size() == cpu_logits.size());
    for (size_t i = 0u; i < gpu_logits.size(); ++i) {
      CHECK(BitExactFloatEqual(gpu_logits[i], cpu_logits[i]));
    }
  }

  if (out_res != nullptr) *out_res = gpu_res;
  if (out_logits != nullptr) *out_logits = std::move(gpu_logits);
  return true;
}

// Strict validator for flat JSON object:
// { } | { " key " : ( " val " | number | true | false | null ) ( , ... )* }
bool IsValidFlatJsonObject(const std::string& s) {
  size_t i = 0u;
  const size_t n = s.size();
  auto skip_ws = [&]() {
    while (i < n && (s[i] == ' ' || s[i] == '\n' || s[i] == '\t' || s[i] == '\r')) {
      ++i;
    }
  };
  auto parse_str = [&](bool require_non_empty) -> bool {
    if (i >= n || s[i] != '"') return false;
    ++i;
    const size_t start = i;
    while (i < n && s[i] != '"') {
      if (s[i] == '\\') return false;
      ++i;
    }
    if (i >= n || s[i] != '"') return false;
    if (require_non_empty && i == start) return false;
    ++i;
    return true;
  };
  auto parse_val = [&]() -> bool {
    skip_ws();
    if (i >= n) return false;
    if (s[i] == '"') return parse_str(false);
    if (s.compare(i, 4u, "true") == 0) { i += 4u; return true; }
    if (s.compare(i, 5u, "false") == 0) { i += 5u; return true; }
    if (s.compare(i, 4u, "null") == 0) { i += 4u; return true; }
    if (s[i] == '-' || (s[i] >= '0' && s[i] <= '9')) {
      if (s[i] == '-') ++i;
      if (i >= n || s[i] < '0' || s[i] > '9') return false;
      while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
      if (i < n && s[i] == '.') {
        ++i;
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
      }
      return true;
    }
    return false;
  };

  skip_ws();
  if (i >= n || s[i] != '{') return false;
  ++i;
  skip_ws();
  if (i < n && s[i] == '}') {
    ++i;
    skip_ws();
    return i == n;
  }
  while (true) {
    skip_ws();
    if (!parse_str(true)) return false;
    skip_ws();
    if (i >= n || s[i] != ':') return false;
    ++i;
    if (!parse_val()) return false;
    skip_ws();
    if (i >= n) return false;
    if (s[i] == ',') {
      ++i;
      continue;
    }
    if (s[i] == '}') {
      ++i;
      skip_ws();
      return i == n;
    }
    return false;
  }
}

// -----------------------------------------------------------------------------
// Test 1: LDS Budget & Alignment Static/Runtime Invariants
// -----------------------------------------------------------------------------
bool TestLdsBudgetAndAlignment() {
  CHECK(SamplingLdsBudget::kCtaLdsCapBytes == 65536u);
  CHECK(SamplingLdsBudget::kHistoryRingBytes == 12288u);
  CHECK(SamplingLdsBudget::kPenaltyTableBytes == 2048u);
  CHECK(SamplingLdsBudget::kDfaTableMaxBytes == 24576u);
  CHECK(SamplingLdsBudget::kDryHashBytes == 4096u);
  CHECK(SamplingLdsBudget::kWaveReductionBytes == 8192u);
  CHECK(SamplingLdsBudget::kTotalBytes == 51200u);
  CHECK(SamplingLdsBudget::kMarginBytes == 14336u);
  CHECK(sizeof(SamplingLdsArena) == 51200u);
  CHECK(alignof(SamplingLdsArena) >= 16u);
  CHECK(alignof(SamplingConfig) >= 16u);
  CHECK(alignof(SamplingResult) >= 16u);
  CHECK(alignof(HistoryRingBuffer) >= 16u);
  CHECK(alignof(DryHashTable) >= 16u);
  CHECK(alignof(PresenceBitset) >= 16u);
  CHECK(alignof(CompactJsonDfa) >= 16u);
  return true;
}

// -----------------------------------------------------------------------------
// Test 2: Repetition -> Presence -> Frequency Exact Order & Sign Handling
// -----------------------------------------------------------------------------
bool TestRepetitionPresenceFrequencyParity() {
  std::vector<float> logits(512u, 0.25f);
  logits[10] = 6.0f;   // positive, appears 3 times
  logits[20] = -2.0f;  // negative, appears 2 times
  logits[30] = 4.5f;   // unseen

  HistoryRingBuffer hist{};
  hist.Reset();
  hist.Push(10u);
  hist.Push(20u);
  hist.Push(10u);
  hist.Push(20u);
  hist.Push(10u);

  SamplingConfig cfg{};
  cfg.repetition_penalty = 2.0f;
  cfg.presence_penalty = 0.5f;
  cfg.frequency_penalty = 0.25f;

  SamplingResult res{};
  std::vector<float> out_logits;
  CHECK(VerifyParity(logits, hist, cfg, nullptr, &res, &out_logits));
  CHECK(!res.fallback_to_host);
  CHECK(res.fallback_reason == SamplingFallbackReason::kNone);

  // Exact pipeline order verification:
  // Token 10: ((6.0 / 2.0) - 0.5) - 0.25 * 3 = 3.0 - 0.5 - 0.75 = 1.75
  CHECK(BitExactFloatEqual(out_logits[10], 1.75f));
  // Token 20: ((-2.0 * 2.0) - 0.5) - 0.25 * 2 = -4.0 - 0.5 - 0.5 = -5.0
  CHECK(BitExactFloatEqual(out_logits[20], -5.0f));
  // Token 30: unchanged = 4.5 -> winner!
  CHECK(BitExactFloatEqual(out_logits[30], 4.5f));
  CHECK(res.selected_token == 30u);
  return true;
}

// -----------------------------------------------------------------------------
// Test 3: O(1) Presence Bitset up to 262,144 Vocab & Ring Wrap-Around
// -----------------------------------------------------------------------------
bool TestFull256KVocabPresenceAndRingWrap() {
  std::vector<float> logits(kMaxVocabSize, -1.0f);
  logits[262143u] = 5.0f;
  logits[262142u] = 4.2f;

  HistoryRingBuffer hist{};
  hist.Reset();
  // Push 3,100 tokens to force ring wrap-around (> 3,072)
  for (uint32_t i = 0u; i < 3100u; ++i) {
    hist.Push(i % 100u);
  }
  // Push max vocab token twice at the end
  hist.Push(262143u);
  hist.Push(262143u);

  SamplingConfig cfg{};
  cfg.repetition_penalty = 1.0f;
  cfg.presence_penalty = 1.0f;
  cfg.frequency_penalty = 0.5f;

  SamplingResult res{};
  std::vector<float> out_logits;
  CHECK(VerifyParity(logits, hist, cfg, nullptr, &res, &out_logits));
  CHECK(!res.fallback_to_host);
  // Token 262143: 5.0 - 1.0 (presence) - 0.5 * 2 (frequency) = 3.0
  CHECK(BitExactFloatEqual(out_logits[262143u], 3.0f));
  // Token 262142: unseen -> 4.2 wins
  CHECK(res.selected_token == 262142u);
  return true;
}

// -----------------------------------------------------------------------------
// Test 4: DRY N-Gram Suffix Penalty (Exponential Scaling + Max-Len + Cap)
// -----------------------------------------------------------------------------
bool TestDrySuffixPenaltyParity() {
  // History: [1, 2, 3, 4, 9, 2, 3, 4, 8, 1, 2, 3, 4]
  // Suffix is [1, 2, 3, 4].
  // - Position i=4 (token 9): preceding [1, 2, 3, 4] matches length 4 -> target 9, len=4
  // - Position i=8 (token 8): preceding [2, 3, 4] matches length 3 -> target 8, len=3
  // Also add an earlier shorter match for token 9: [3, 4, 9] -> len=2, must keep max=4!
  HistoryRingBuffer hist{};
  hist.Reset();
  const uint32_t seq[] = {3u, 4u, 9u, 1u, 2u, 3u, 4u, 9u, 2u, 3u, 4u, 8u, 1u, 2u, 3u, 4u};
  for (uint32_t tok : seq) hist.Push(tok);

  std::vector<float> logits(64u, 0.0f);
  logits[9u] = 10.0f;
  logits[8u] = 9.0f;
  logits[7u] = 7.0f;

  SamplingConfig cfg{};
  cfg.dry_multiplier = 1.5f;
  cfg.dry_base = 2.0f;
  cfg.dry_allowed_length = 2u;
  cfg.dry_penalty_cap = 5.0f;

  SamplingResult res{};
  std::vector<float> out_logits;
  CHECK(VerifyParity(logits, hist, cfg, nullptr, &res, &out_logits));
  CHECK(!res.fallback_to_host);
  CHECK(res.dry_matches_applied == 2u);

  // Token 9: len=4 -> 1.5 * 2^(4-2) = 6.0 -> capped at 5.0 -> 10.0 - 5.0 = 5.0
  CHECK(BitExactFloatEqual(out_logits[9u], 5.0f));
  // Token 8: len=3 -> 1.5 * 2^(3-2) = 3.0 -> 9.0 - 3.0 = 6.0
  CHECK(BitExactFloatEqual(out_logits[8u], 6.0f));
  // Token 7: no DRY match -> 7.0 wins!
  CHECK(res.selected_token == 7u);
  return true;
}

// -----------------------------------------------------------------------------
// Test 5: Equivalence-Class Compressed Flat JSON DFA + Valid JSON Generation
// -----------------------------------------------------------------------------
bool TestJsonDfaConstrainedGenerationAndReachability() {
  // Mini vocabulary:
  // 0: "{"     (kLBrace)
  // 1: "}"     (kRBrace)
  // 2: "\""    (kQuote)
  // 3: ":"     (kColon)
  // 4: ","     (kComma)
  // 5: "a"     (kStringChar)
  // 6: "b"     (kStringChar)
  // 7: "42"    (kNumber)
  // 8: "true"  (kLiteral)
  // 9: " "     (kWhitespace)
  // 10: "BAD"  (kInvalid)
  const std::vector<std::string> vocab_str = {
      "{", "}", "\"", ":", ",", "a", "b", "42", "true", " ", "BAD"
  };
  const std::vector<uint16_t> tok_cls = {
      static_cast<uint16_t>(JsonTokenClass::kLBrace),
      static_cast<uint16_t>(JsonTokenClass::kRBrace),
      static_cast<uint16_t>(JsonTokenClass::kQuote),
      static_cast<uint16_t>(JsonTokenClass::kColon),
      static_cast<uint16_t>(JsonTokenClass::kComma),
      static_cast<uint16_t>(JsonTokenClass::kStringChar),
      static_cast<uint16_t>(JsonTokenClass::kStringChar),
      static_cast<uint16_t>(JsonTokenClass::kNumber),
      static_cast<uint16_t>(JsonTokenClass::kLiteral),
      static_cast<uint16_t>(JsonTokenClass::kWhitespace),
      static_cast<uint16_t>(JsonTokenClass::kInvalid),
  };

  CompactJsonDfa dfa = BuildFlatJsonObjectDfa(tok_cls);
  CHECK(dfa.SerializedLdsBytes() <= SamplingLdsBudget::kDfaTableMaxBytes);
  // Check exact reachability distances
  CHECK(dfa.min_tokens_to_accept[9u] == 0u);  // S_Accept
  CHECK(dfa.min_tokens_to_accept[7u] == 1u);  // S_AfterVal -> '}'
  CHECK(dfa.min_tokens_to_accept[1u] == 1u);  // S_AfterLBrace -> '}'
  CHECK(dfa.min_tokens_to_accept[8u] == 6u);  // S_AfterComma -> '"' char '"' ':' val '}'

  // Generate a complete JSON object within a tight 14-token budget, even though
  // raw logits strongly prefer "BAD" (100.0) and "," (50.0) to try to break JSON!
  HistoryRingBuffer hist{};
  hist.Reset();
  uint16_t state = dfa.header.start_state;
  const uint32_t max_steps = 14u;
  std::string generated;

  for (uint32_t step = 0u; step < max_steps; ++step) {
    if (dfa.is_accept[state] != 0u) {
      break;
    }
    std::vector<float> logits(vocab_str.size(), 1.0f);
    logits[10u] = 100.0f;  // "BAD" should always be masked out
    logits[4u] = 50.0f;    // "," preferred over "}" whenever budget allows
    logits[2u] = 20.0f;    // "\"" preferred over "}" at start to emit keys
    logits[5u] = 12.0f;    // "a"
    logits[6u] = 11.5f;    // "b"
    logits[3u] = 15.0f;    // ":"
    logits[7u] = 14.0f;    // "42"
    logits[8u] = 13.0f;    // "true"
    logits[0u] = 18.0f;    // "{"
    logits[1u] = 5.0f;     // "}" lower logit, forced by reachability filter!
    logits[9u] = 0.1f;     // whitespace

    SamplingConfig cfg{};
    cfg.repetition_penalty = 1.15f;
    cfg.presence_penalty = 0.2f;
    cfg.frequency_penalty = 0.1f;
    cfg.dry_multiplier = 0.5f;
    cfg.dry_base = 1.5f;
    cfg.dry_allowed_length = 2u;
    cfg.enable_json_dfa = true;
    cfg.current_dfa_state = state;
    cfg.remaining_tokens = max_steps - step;

    SamplingResult res{};
    CHECK(VerifyParity(logits, hist, cfg, &dfa, &res));
    CHECK(!res.fallback_to_host);
    CHECK(res.fallback_reason == SamplingFallbackReason::kNone);
    CHECK(res.selected_token != 10u);  // Never emit BAD

    generated += vocab_str[res.selected_token];
    hist.Push(res.selected_token);
    state = res.next_dfa_state;
  }

  CHECK(dfa.is_accept[state] == 1u);
  CHECK(IsValidFlatJsonObject(generated));
  std::cout << "  [INFO] Generated constrained JSON: " << generated << "\n";
  return true;
}

// -----------------------------------------------------------------------------
// Test 6: All 11 Fail-Closed Fallback Reasons
// -----------------------------------------------------------------------------
bool TestAll11FailClosedFallbacks() {
  uint32_t seen_mask = 0u;
  auto record = [&](SamplingFallbackReason r) {
    seen_mask |= (1u << static_cast<uint32_t>(r));
  };

  HistoryRingBuffer valid_hist{};
  valid_hist.Reset();
  valid_hist.Push(1u);
  std::vector<float> valid_logits = {1.0f, 2.0f, 3.0f, 0.5f};

  // 0. kNone (success)
  {
    SamplingConfig cfg{};
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, valid_hist, cfg, nullptr, &res));
    CHECK(!res.fallback_to_host);
    CHECK(res.fallback_reason == SamplingFallbackReason::kNone);
    record(res.fallback_reason);
  }

  // 1. kLdsBudgetExceeded
  {
    SamplingConfig cfg{};
    cfg.extra_fsm_lds_bytes = SamplingLdsBudget::kMarginBytes + 1u;  // 65,537 B > 64 KiB
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, valid_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kLdsBudgetExceeded);
    record(res.fallback_reason);
  }

  // 2. kDfaTableExceeded (> 24 KiB serialized DFA)
  {
    CompactJsonDfa big_dfa{};
    big_dfa.header.num_states = 512u;
    big_dfa.header.num_classes = 32u;  // 512 * 32 * 2 B = 32,768 B > 24,576 B
    big_dfa.transitions.assign(512u * 32u, 0u);
    big_dfa.min_tokens_to_accept.assign(512u, 0u);
    big_dfa.is_accept.assign(512u, 1u);
    big_dfa.token_class.assign(valid_logits.size(), 0u);

    SamplingConfig cfg{};
    cfg.enable_json_dfa = true;
    cfg.current_dfa_state = 0u;
    cfg.remaining_tokens = 4u;
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, valid_hist, cfg, &big_dfa, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kDfaTableExceeded);
    record(res.fallback_reason);
  }

  // 3. kDryHashOverflow (> 512 distinct matched tokens / probe chain > 32)
  {
    HistoryRingBuffer overflow_hist{};
    overflow_hist.Reset();
    // Pattern: [0, 1000, 0, 1001, 0, 1002, ..., 0, 1599, 0]
    // Suffix is [0]; every odd index i has preceding [0] (len=1 >= allowed_length=1)
    // and unique target token 1000..1599 (600 > 512 slots -> guaranteed overflow!).
    const uint32_t kNumDistinct = 600u;
    for (uint32_t k = 0u; k < kNumDistinct; ++k) {
      overflow_hist.Push(0u);
      overflow_hist.Push(1000u + k);
    }
    overflow_hist.Push(0u);

    std::vector<float> big_logits(2048u, 1.0f);
    SamplingConfig cfg{};
    cfg.dry_multiplier = 1.0f;
    cfg.dry_base = 1.5f;
    cfg.dry_allowed_length = 1u;

    SamplingResult res{};
    CHECK(VerifyParity(big_logits, overflow_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kDryHashOverflow);
    record(res.fallback_reason);
  }

  // 4. kDfaDeadEnd (in S_AfterKey needing >=3 tokens, but remaining_tokens = 1)
  {
    std::vector<uint16_t> cls = {
        static_cast<uint16_t>(JsonTokenClass::kLBrace),
        static_cast<uint16_t>(JsonTokenClass::kRBrace),
        static_cast<uint16_t>(JsonTokenClass::kColon),
        static_cast<uint16_t>(JsonTokenClass::kNumber),
    };
    CompactJsonDfa dfa = BuildFlatJsonObjectDfa(cls);
    SamplingConfig cfg{};
    cfg.enable_json_dfa = true;
    cfg.current_dfa_state = 4u;  // S_AfterKey (min_tokens_to_accept = 3)
    cfg.remaining_tokens = 1u;   // budget_after_emit = 0 -> no reachable transition!
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, valid_hist, cfg, &dfa, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kDfaDeadEnd);
    record(res.fallback_reason);
  }

  // 5. kNoFiniteCandidates (all candidates pre-masked to -infinity)
  {
    std::vector<float> all_masked(4u, -std::numeric_limits<float>::infinity());
    SamplingConfig cfg{};
    SamplingResult res{};
    CHECK(VerifyParity(all_masked, valid_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kNoFiniteCandidates);
    record(res.fallback_reason);
  }

  // 6. kInvalidPenaltyParam (repetition_penalty > 10.0, presence > 2.0, etc.)
  {
    SamplingConfig cfg{};
    cfg.repetition_penalty = 10.5f;  // outside (0, 10.0]
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, valid_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kInvalidPenaltyParam);

    SamplingConfig cfg2{};
    cfg2.presence_penalty = -2.1f;  // outside [-2.0, 2.0]
    CHECK(VerifyParity(valid_logits, valid_hist, cfg2, nullptr, &res));
    CHECK(res.fallback_reason == SamplingFallbackReason::kInvalidPenaltyParam);
    record(res.fallback_reason);
  }

  // 7. kVocabOutOfRange (empty logits or history token >= vocab_size)
  {
    HistoryRingBuffer oob_hist{};
    oob_hist.Reset();
    oob_hist.Push(999u);  // >= valid_logits.size() (4)
    SamplingConfig cfg{};
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, oob_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kVocabOutOfRange);
    record(res.fallback_reason);
  }

  // 8. kHistoryCorrupt (invalid magic / out-of-range head)
  {
    HistoryRingBuffer bad_hist{};
    bad_hist.Reset();
    bad_hist.magic = 0xDEADBEEFu;
    SamplingConfig cfg{};
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, bad_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kHistoryCorrupt);
    record(res.fallback_reason);
  }

  // 9. kNonFiniteLogit (NaN or +inf in raw logits)
  {
    std::vector<float> nan_logits = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f};
    SamplingConfig cfg{};
    SamplingResult res{};
    CHECK(VerifyParity(nan_logits, valid_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kNonFiniteLogit);

    std::vector<float> pinf_logits = {1.0f, std::numeric_limits<float>::infinity(), 2.0f, 3.0f};
    CHECK(VerifyParity(pinf_logits, valid_hist, cfg, nullptr, &res));
    CHECK(res.fallback_reason == SamplingFallbackReason::kNonFiniteLogit);
    record(res.fallback_reason);
  }

  // 10. kHostOverride
  {
    SamplingConfig cfg{};
    cfg.host_override = true;
    SamplingResult res{};
    CHECK(VerifyParity(valid_logits, valid_hist, cfg, nullptr, &res));
    CHECK(res.fallback_to_host);
    CHECK(res.selected_token == kInvalidToken);
    CHECK(res.fallback_reason == SamplingFallbackReason::kHostOverride);
    record(res.fallback_reason);
  }

  // Verify ALL 11 enum values [0..10] were exercised and verified!
  const uint32_t expected_mask = (1u << kSamplingFallbackReasonCount) - 1u;
  CHECK(seen_mask == expected_mask);
  return true;
}

// -----------------------------------------------------------------------------
// Test 7: Deterministic 8-Wave Tie-Breaking (Lowest Token ID Wins)
// -----------------------------------------------------------------------------
bool TestWave32DeterministicTieBreaking() {
  std::vector<float> logits(1024u, 1.0f);
  // Place identical maximum logits across different waves (wave 0, wave 3, wave 7)
  logits[700u] = 9.5f;
  logits[350u] = 9.5f;
  logits[42u] = 9.5f;
  logits[999u] = 9.5f;

  HistoryRingBuffer hist{};
  hist.Reset();
  SamplingConfig cfg{};

  SamplingResult res{};
  CHECK(VerifyParity(logits, hist, cfg, nullptr, &res));
  CHECK(!res.fallback_to_host);
  CHECK(res.selected_token == 42u);
  CHECK(BitExactFloatEqual(res.selected_logit, 9.5f));
  return true;
}

template <typename Fn>
void RunTest(const char* name, Fn fn) {
  ++g_tests_run;
  if (fn()) {
    ++g_tests_passed;
    std::cout << "[PASS] " << name << "\n";
  } else {
    std::cout << "[FAIL] " << name << "\n";
  }
}

}  // namespace

int main() {
  std::cout << "=== R24 Lane 07: In-WGP Constrained Sampling Verification ===\n";
  RunTest("TestLdsBudgetAndAlignment", TestLdsBudgetAndAlignment);
  RunTest("TestRepetitionPresenceFrequencyParity", TestRepetitionPresenceFrequencyParity);
  RunTest("TestFull256KVocabPresenceAndRingWrap", TestFull256KVocabPresenceAndRingWrap);
  RunTest("TestDrySuffixPenaltyParity", TestDrySuffixPenaltyParity);
  RunTest("TestJsonDfaConstrainedGenerationAndReachability", TestJsonDfaConstrainedGenerationAndReachability);
  RunTest("TestAll11FailClosedFallbacks", TestAll11FailClosedFallbacks);
  RunTest("TestWave32DeterministicTieBreaking", TestWave32DeterministicTieBreaking);

  std::cout << "Summary: " << g_tests_passed << "/" << g_tests_run << " tests PASSED.\n";
  return (g_tests_passed == g_tests_run) ? 0 : 1;
}
