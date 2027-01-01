#include "nemochonk_loop.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace strata::nemochonk;

constexpr uint32_t kTestVocabSize = 64;
constexpr TokenId kEosToken = 63;

// Deterministic SplitMix64 mixing helper for stateful GDP-32 simulation.
uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31U);
}

// Stateful synthetic backend modeling coupled GDP-32 recurrent state + DSA-8 KV history.
// Any missing rollback or mismatched prefix restore immediately perturbs future logits.
struct StatefulHybridMockBackend {
  uint64_t gdp_state = 0x123456789ABCDEF0ULL;
  std::vector<uint64_t> gdp_history = {0x123456789ABCDEF0ULL}; // index == seq_len
  std::vector<TokenId> kv_tokens;                             // size == seq_len

  struct SavedPrefixState {
    uint64_t gdp_state = 0;
    std::vector<TokenId> kv_tokens;
    uint32_t seq_len = 0;
  };
  std::unordered_map<GdpSnapshotId, SavedPrefixState> saved_prefixes;
  std::unordered_map<uint32_t, SavedPrefixState> saved_snapshots_by_pos;

  uint32_t eos_after_seq_len = 0; // If > 0, emits kEosToken once seq_len >= eos_after_seq_len
  uint32_t rollback_calls = 0;
  uint32_t restore_calls = 0;
  uint32_t save_calls = 0;

  void reset_runtime() {
    gdp_state = 0x123456789ABCDEF0ULL;
    gdp_history.assign(1, gdp_state);
    kv_tokens.clear();
    rollback_calls = 0;
    restore_calls = 0;
    save_calls = 0;
  }

  TokenId predict_next_from_state(uint64_t state, const std::vector<TokenId>& kv) const {
    const uint32_t cur_len = static_cast<uint32_t>(kv.size());
    if (eos_after_seq_len > 0U && cur_len >= eos_after_seq_len) {
      return kEosToken;
    }
    const TokenId early_tok = kv.empty() ? 0U : kv[cur_len % kv.size()];
    const TokenId last_tok = kv.empty() ? 0U : kv.back();
    const uint64_t h = mix64(state ^ (static_cast<uint64_t>(early_tok) << 17U) ^
                             (static_cast<uint64_t>(last_tok) << 3U) ^ cur_len);
    return static_cast<TokenId>(h % (kTestVocabSize - 1U)); // Reserve kEosToken for explicit stop
  }

  std::vector<float> make_logits_for_target(TokenId target) const {
    std::vector<float> logits(kTestVocabSize, -4.0f);
    for (uint32_t i = 0; i < kTestVocabSize; ++i) {
      logits[i] = -2.0f + 0.01f * static_cast<float>(i);
    }
    logits[target] = 10.0f;
    return logits;
  }

  bool step_forward(uint32_t start_pos,
                    std::span<const TokenId> tokens,
                    bool return_all_logits,
                    std::vector<std::vector<float>>& out_logits) {
    if (start_pos != static_cast<uint32_t>(kv_tokens.size())) {
      return false;
    }
    out_logits.clear();
    if (return_all_logits) {
      out_logits.reserve(tokens.size());
    }

    for (size_t i = 0; i < tokens.size(); ++i) {
      const TokenId tok = tokens[i];
      const uint32_t pos = start_pos + static_cast<uint32_t>(i);
      gdp_state = mix64(gdp_state ^ (static_cast<uint64_t>(tok) + 0x101ULL * (pos + 1ULL)));
      kv_tokens.push_back(tok);
      gdp_history.push_back(gdp_state);

      // Record aligned 64-token boundaries for SnapshotPrefixCache restoration testing.
      const uint32_t cur_len = static_cast<uint32_t>(kv_tokens.size());
      if ((cur_len % 64U) == 0U &&
          saved_snapshots_by_pos.find(cur_len) == saved_snapshots_by_pos.end()) {
        SavedPrefixState snap{};
        snap.gdp_state = gdp_state;
        snap.kv_tokens = kv_tokens;
        snap.seq_len = cur_len;
        saved_snapshots_by_pos.emplace(cur_len, std::move(snap));
      }

      if (return_all_logits || (i + 1 == tokens.size())) {
        const TokenId next_target = predict_next_from_state(gdp_state, kv_tokens);
        out_logits.push_back(make_logits_for_target(next_target));
      }
    }
    return true;
  }

  bool rollback_state(uint32_t target_seq_len) {
    if (target_seq_len > static_cast<uint32_t>(kv_tokens.size())) {
      return false;
    }
    ++rollback_calls;
    kv_tokens.resize(target_seq_len);
    gdp_history.resize(static_cast<size_t>(target_seq_len) + 1U);
    gdp_state = gdp_history.back();
    return true;
  }

  uint64_t compute_checksum(uint32_t seq_len) const {
    if (seq_len != static_cast<uint32_t>(kv_tokens.size())) return 0ULL;
    return gdp_state;
  }

  bool save_prefix(const PrefixInsertResult& ins, uint32_t seq_len) {
    if (seq_len != static_cast<uint32_t>(kv_tokens.size())) return false;
    ++save_calls;
    SavedPrefixState s{};
    s.gdp_state = gdp_state;
    s.kv_tokens = kv_tokens;
    s.seq_len = seq_len;
    saved_prefixes[ins.gdp_snapshot_id] = std::move(s);
    return true;
  }

  bool restore_prefix(const PrefixMatchResult& match) {
    auto it = saved_prefixes.find(match.gdp_snapshot_id);
    if (it == saved_prefixes.end()) return false;
    const SavedPrefixState& s = it->second;
    if (s.seq_len != match.matched_tokens) return false;
    if (s.gdp_state != match.gdp_state_checksum) return false;
    ++restore_calls;
    gdp_state = s.gdp_state;
    kv_tokens = s.kv_tokens;
    // Rebuild gdp_history up to restored boundary (rollback only occurs after restored prefix).
    gdp_history.assign(static_cast<size_t>(s.seq_len) + 1U, 0ULL);
    gdp_history.back() = gdp_state;
    return true;
  }

  bool restore_snapshot_prefix(const SnapshotMatchResult& match) {
    auto it = saved_snapshots_by_pos.find(match.matched_tokens);
    if (it == saved_snapshots_by_pos.end()) return false;
    const SavedPrefixState& s = it->second;
    if (s.seq_len != match.matched_tokens) return false;
    ++restore_calls;
    gdp_state = s.gdp_state;
    kv_tokens = s.kv_tokens;
    gdp_history.assign(static_cast<size_t>(s.seq_len) + 1U, 0ULL);
    gdp_history.back() = gdp_state;
    return true;
  }

  // Imperfect speculative drafter: accurately predicts some positions and intentionally
  // introduces mismatches on others to force partial (1/2) and full (0/2) rollbacks.
  std::vector<TokenId> draft_mixed_accuracy(uint32_t current_pos,
                                            TokenId last_committed_token,
                                            uint32_t draft_k,
                                            uint32_t* call_counter) const {
    uint64_t sim_state = gdp_state;
    std::vector<TokenId> sim_kv = kv_tokens;

    // Simulate forwarding `last_committed_token` at `current_pos`.
    sim_state =
        mix64(sim_state ^ (static_cast<uint64_t>(last_committed_token) + 0x101ULL * (current_pos + 1ULL)));
    sim_kv.push_back(last_committed_token);

    const uint32_t step = (*call_counter)++;
    std::vector<TokenId> drafts;
    drafts.reserve(draft_k);

    for (uint32_t i = 0; i < draft_k; ++i) {
      TokenId pred = predict_next_from_state(sim_state, sim_kv);
      // Pattern across calls:
      //   step % 3 == 0: partial reject (d_0 correct, d_1 wrong -> 1/2 accepted, 1 rolled back)
      //   step % 3 == 1: full accept    (d_0, d_1 correct      -> 2/2 accepted, 0 rolled back)
      //   step % 3 == 2: full reject    (d_0 wrong             -> 0/2 accepted, 2 rolled back)
      if ((step % 3U == 0U && i == 1U) || (step % 3U == 2U && i == 0U)) {
        pred = static_cast<TokenId>((pred + 7U) % (kTestVocabSize - 1U));
      }
      drafts.push_back(pred);
      const uint32_t d_pos = current_pos + 1U + i;
      sim_state = mix64(sim_state ^ (static_cast<uint64_t>(pred) + 0x101ULL * (d_pos + 1ULL)));
      sim_kv.push_back(pred);
    }
    return drafts;
  }
};

std::vector<TokenId> make_prompt(uint32_t len, TokenId seed = 10) {
  std::vector<TokenId> p;
  p.reserve(len);
  for (uint32_t i = 0; i < len; ++i) {
    p.push_back(static_cast<TokenId>((seed + i * 5U) % (kTestVocabSize - 1U)));
  }
  return p;
}

void test_bit_identical_greedy_across_no_mtp_mtp_rollback_and_prefix_cache() {
  const std::vector<TokenId> prompt = make_prompt(150, 3); // 2 full 64-tok pages + 22 suffix
  constexpr uint32_t kGenLen = 28;

  // (a) Baseline: No MTP, cold (no prefix cache)
  StatefulHybridMockBackend mock_a;
  NemoChonkBackend backend_a{};
  backend_a.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                               std::vector<std::vector<float>>& out) {
    return mock_a.step_forward(pos, toks, all, out);
  };
  backend_a.sample_token = [](std::span<const float> logits, const SamplingConfig&) {
    return greedy_argmax_sample(logits);
  };

  NemoChonkLoopConfig cfg_a{};
  cfg_a.dsa_kv.max_context_tokens = 2048;
  cfg_a.sampling.temperature = 0.0f;
  cfg_a.sampling.max_tokens = kGenLen;
  cfg_a.prefill_chunk_size = 64;
  cfg_a.enable_mtp = false;
  cfg_a.enable_prefix_cache = false;
  cfg_a.stop_token_ids = {kEosToken};

  NemoChonkLoop loop_a(backend_a, nullptr);
  const NemoChonkResult res_a = loop_a.run(prompt, cfg_a);
  assert(res_a.ok);
  assert(res_a.finish_reason == "length");
  assert(res_a.output_tokens.size() == kGenLen);
  assert(!res_a.prefix_cache_hit);
  assert(res_a.cached_prefix_tokens == 0);
  assert(res_a.prefilled_tokens == 150);
  assert(res_a.mtp_total_drafted == 0);
  assert(res_a.mtp_total_rolled_back == 0);

  // (b) MTP K=2 with partial rejections and exact rollbacks
  StatefulHybridMockBackend mock_b;
  uint32_t draft_calls_b = 0;
  NemoChonkBackend backend_b{};
  backend_b.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                               std::vector<std::vector<float>>& out) {
    return mock_b.step_forward(pos, toks, all, out);
  };
  backend_b.mtp_draft = [&](uint32_t cur_pos, TokenId last_tok, uint32_t k) {
    return mock_b.draft_mixed_accuracy(cur_pos, last_tok, k, &draft_calls_b);
  };
  backend_b.rollback_state = [&](uint32_t target_len) {
    return mock_b.rollback_state(target_len);
  };
  backend_b.sample_token = [](std::span<const float> logits, const SamplingConfig&) {
    return greedy_argmax_sample(logits);
  };

  NemoChonkLoopConfig cfg_b = cfg_a;
  cfg_b.enable_mtp = true;
  cfg_b.mtp_initial_k = 2;
  cfg_b.mtp_max_k = 2;

  NemoChonkLoop loop_b(backend_b, nullptr);
  const NemoChonkResult res_b = loop_b.run(prompt, cfg_b);
  assert(res_b.ok);
  assert(res_b.finish_reason == "length");
  assert(res_b.output_tokens == res_a.output_tokens); // 100% bit-identical!
  assert(res_b.final_seq_len == res_a.final_seq_len);
  assert(res_b.final_state_epoch == res_a.final_state_epoch);
  assert(res_b.mtp_total_drafted > 0);
  assert(res_b.mtp_total_accepted > 0);
  assert(res_b.mtp_total_rolled_back > 0);
  assert(mock_b.rollback_calls > 0);
  assert(res_b.decode_forward_calls < res_a.decode_forward_calls);

  // (c) Coupled Hybrid Prefix Cache: cold populate + warm hit (with MTP K=2)
  PrefixCacheConfig pc_cfg{};
  pc_cfg.page_size_tokens = 64;
  pc_cfg.gdp_snapshot_stride_pages = 1;
  pc_cfg.max_vram_bytes = 64ULL * 1024ULL * 1024ULL;
  pc_cfg.max_ram_bytes = 512ULL * 1024ULL * 1024ULL;
  CoupledHybridPrefixCache prefix_cache(pc_cfg);
  assert(prefix_cache.is_valid());

  StatefulHybridMockBackend mock_c;
  uint32_t draft_calls_c = 0;
  NemoChonkBackend backend_c{};
  backend_c.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                               std::vector<std::vector<float>>& out) {
    return mock_c.step_forward(pos, toks, all, out);
  };
  backend_c.mtp_draft = [&](uint32_t cur_pos, TokenId last_tok, uint32_t k) {
    return mock_c.draft_mixed_accuracy(cur_pos, last_tok, k, &draft_calls_c);
  };
  backend_c.rollback_state = [&](uint32_t target_len) {
    return mock_c.rollback_state(target_len);
  };
  backend_c.compute_gdp_checksum = [&](uint32_t seq_len) {
    return mock_c.compute_checksum(seq_len);
  };
  backend_c.save_prefix = [&](const PrefixInsertResult& ins, uint32_t seq_len) {
    return mock_c.save_prefix(ins, seq_len);
  };
  backend_c.restore_prefix = [&](const PrefixMatchResult& match) {
    return mock_c.restore_prefix(match);
  };
  backend_c.sample_token = [](std::span<const float> logits, const SamplingConfig&) {
    return greedy_argmax_sample(logits);
  };

  NemoChonkLoopConfig cfg_c = cfg_b;
  cfg_c.enable_prefix_cache = true;
  cfg_c.cache_prompt_prefix = true;
  cfg_c.prefill_chunk_size = 100; // Deliberately unaligned to verify page-boundary alignment!

  NemoChonkLoop loop_c(backend_c, &prefix_cache);

  // Cold run populates 2 aligned pages (64 and 128 tokens) into coupled prefix cache.
  const NemoChonkResult res_c_cold = loop_c.run(prompt, cfg_c);
  assert(res_c_cold.ok);
  assert(!res_c_cold.prefix_cache_hit);
  assert(res_c_cold.cached_prefix_tokens == 0);
  assert(res_c_cold.prefilled_tokens == 150);
  assert(res_c_cold.output_tokens == res_a.output_tokens);
  assert(mock_c.save_calls == 2); // Saved at 64 and 128 token boundaries
  assert(prefix_cache.verify_invariants());
  assert(prefix_cache.stats().pinned_nodes == 0);

  // Warm run: reset active runtime buffers (keeping saved_prefixes), expect 128-tok hit!
  mock_c.reset_runtime();
  draft_calls_c = 0;
  const NemoChonkResult res_c_warm = loop_c.run(prompt, cfg_c);
  assert(res_c_warm.ok);
  assert(res_c_warm.prefix_cache_hit);
  assert(res_c_warm.cached_prefix_tokens == 128);
  assert(res_c_warm.prefilled_tokens == 22);
  assert(res_c_warm.restored_gdp_snapshot_id != kInvalidGdpSnapshotId);
  assert(mock_c.restore_calls == 1);
  assert(res_c_warm.output_tokens == res_a.output_tokens); // 100% bit-identical!
  assert(res_c_warm.final_seq_len == res_a.final_seq_len);
  assert(prefix_cache.verify_invariants());
  assert(prefix_cache.stats().pinned_nodes == 0);
}

// NCX only cuts read windows where a backend really stores a checkpoint.
void test_checkpoint_capability_and_large_prefill_window() {
  const auto prompt = make_prompt(150, 3);
  PrefixCacheConfig cache_cfg{};
  CoupledHybridPrefixCache cache(cache_cfg);
  // Metadata alone does not mean this backend can restore GDP+KV state.
  assert(cache.insert_prefix(prompt).ok);
  StatefulHybridMockBackend mock;
  NemoChonkBackend backend{};
  unsigned calls = 0;
  backend.step_forward = [&](uint32_t pos, std::span<const TokenId> t,
                             bool all, std::vector<std::vector<float>>& out) {
    ++calls;
    return mock.step_forward(pos,t,all,out);
  };
  NemoChonkLoopConfig cfg{}; cfg.enable_prefix_cache = true;
  cfg.enable_snapshot_prefix_cache = false; cfg.enable_mtp = false;
  cfg.sampling.max_tokens = 0;
  cfg.prefill_chunk_size = std::numeric_limits<uint32_t>::max();
  NemoChonkLoop loop(backend,&cache);
  const auto res = loop.run(prompt,cfg);
  assert(res.ok && !res.prefix_cache_hit && res.prefilled_tokens == prompt.size());
  assert(calls == 1 && res.prefill_chunks == 1);
  // Even with actual boundaries at 64 and 128, UINT_MAX can't wrap below pos.
  mock.reset_runtime(); calls = 0;
  CoupledHybridPrefixCache cold(cache_cfg);
  backend.save_prefix = [&](const PrefixInsertResult& r,uint32_t p){return mock.save_prefix(r,p);};
  NemoChonkLoop collecting(backend,&cold);
  const auto cut = collecting.run(prompt,cfg);
  assert(cut.ok && cut.prefilled_tokens == prompt.size() && calls == 3 && mock.save_calls == 2);
}
void test_failed_prefix_save_does_not_publish_hit() {
  const auto prompt=make_prompt(150,4);
  PrefixCacheConfig cc{};cc.gdp_snapshot_stride_pages=1;
  CoupledHybridPrefixCache cache(cc);
  StatefulHybridMockBackend mock;
  NemoChonkBackend backend{};
  backend.step_forward=[&](uint32_t p,std::span<const TokenId> tok,bool all,std::vector<std::vector<float>>& out){
    return mock.step_forward(p,tok,all,out);
  };
  backend.restore_prefix=[&](const PrefixMatchResult& m){return mock.restore_prefix(m);};
  backend.compute_gdp_checksum=[&](uint32_t pos){return mock.compute_checksum(pos);};
  backend.prefix_page_table_required=false;
  backend.save_prefix=[&](const PrefixInsertResult& m,uint32_t p) {
    assert(m.dsa_kv_page_table.empty());
    return p!=128&&mock.save_prefix(m,p);
  };
  NemoChonkLoopConfig cfg{};cfg.enable_prefix_cache=true;cfg.enable_snapshot_prefix_cache=false;
  cfg.enable_mtp=false;cfg.sampling.max_tokens=0;
  NemoChonkLoop loop(backend,&cache);
  auto failed=loop.run(prompt,cfg);
  assert(!failed.ok&&cache.stats().live_gdp_snapshots==1&&cache.verify_invariants());
  auto match=cache.match_prefix(prompt);
  assert(match.hit&&match.matched_tokens==64); // earlier successful state survived
  mock.reset_runtime();
  backend.save_prefix=[&](const PrefixInsertResult& m,uint32_t p){return mock.save_prefix(m,p);};
  NemoChonkLoop retry(backend,&cache);
  auto result=retry.run(prompt,cfg);
  assert(result.ok&&result.prefix_cache_hit&&result.cached_prefix_tokens==64&&cache.verify_invariants());
  assert(cache.match_prefix(prompt).matched_tokens==128);
}
void test_dual_ttft_separation_and_streaming_callback() {
  // Scripted token stream with split [THINK] and [/THINK] tags, whitespace, then answer + EOS.
  const std::vector<std::string> vocab_text = {
      "",         // 0
      "[TH",      // 1
      "INK]",     // 2
      "analyze ", // 3
      "step 1",   // 4
      "[/THI",    // 5
      "NK]",      // 6
      " \n",      // 7 (whitespace after [/THINK] must NOT trigger visible answer TTFT)
      "Answer:",  // 8 (first non-whitespace visible answer token!)
      " 42.",     // 9
      "<EOS>",    // 10
  };
  const std::vector<TokenId> scripted_output = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const TokenId eos_id = 10;

  size_t emit_cursor = 0;
  double fake_clock_ms = 100.0;

  NemoChonkBackend backend{};
  backend.clock_now_ms = [&]() -> double {
    fake_clock_ms += 5.0;
    return fake_clock_ms;
  };
  backend.step_forward = [&](uint32_t /*pos*/, std::span<const TokenId> toks, bool return_all,
                             std::vector<std::vector<float>>& out_logits) -> bool {
    out_logits.clear();
    const size_t count = return_all ? toks.size() : 1U;
    for (size_t i = 0; i < count; ++i) {
      std::vector<float> logits(vocab_text.size(), -5.0f);
      const TokenId next_tok =
          (emit_cursor < scripted_output.size()) ? scripted_output[emit_cursor++] : eos_id;
      logits[next_tok] = 10.0f;
      out_logits.push_back(std::move(logits));
    }
    return true;
  };
  backend.token_to_text = [&](TokenId tok) -> std::string {
    if (tok == eos_id || tok >= vocab_text.size()) return "";
    return vocab_text[tok];
  };

  NemoChonkLoopConfig cfg{};
  cfg.sampling.temperature = 0.0f;
  cfg.sampling.max_tokens = 64;
  cfg.enable_mtp = false;
  cfg.stop_token_ids = {eos_id};

  std::vector<StreamEvent> events;
  NemoChonkLoop loop(backend, nullptr);
  const NemoChonkResult res = loop.run({0, 0, 0}, cfg, [&](const StreamEvent& ev) {
    events.push_back(ev);
    return true;
  });

  assert(res.ok);
  assert(res.finish_reason == "stop");
  assert(res.output_tokens == scripted_output);
  assert(events.size() == scripted_output.size());
  assert(res.reasoning_text == "analyze step 1");
  assert(res.answer_text == " \nAnswer: 42.");
  assert(res.reasoning_chars == res.reasoning_text.size());
  assert(res.answer_chars == res.answer_text.size());

  // Dual-TTFT verification: first token arrives early (at "[TH"), visible answer arrives later (at "Answer:").
  assert(res.ttft_first_token_ms >= 0.0);
  assert(res.ttft_first_visible_answer_ms > res.ttft_first_token_ms);
  assert(std::fabs(res.ttft_first_token_ms - events[0].elapsed_ms) < 1e-6);
  assert(std::fabs(res.ttft_first_visible_answer_ms - events[7].elapsed_ms) < 1e-6);
}

void test_budget_exhausted_inside_think_sets_finish_reason_length() {
  const std::vector<std::string> vocab_text = {
      "",          // 0
      "[THINK]",   // 1
      "thinking ", // 2
      "more ",     // 3
      "[/THINK]",  // 4
      "final",     // 5
      "<EOS>",     // 6
  };
  // Stays inside [THINK] for 10 tokens before closing; max_tokens = 5 exhausts inside [THINK].
  const std::vector<TokenId> scripted = {1, 2, 3, 2, 3, 2, 3, 4, 5, 6};
  size_t cursor = 0;
  double fake_clock_ms = 0.0;

  NemoChonkBackend backend{};
  backend.clock_now_ms = [&]() -> double {
    fake_clock_ms += 2.0;
    return fake_clock_ms;
  };
  backend.step_forward = [&](uint32_t /*pos*/, std::span<const TokenId> toks, bool return_all,
                             std::vector<std::vector<float>>& out_logits) -> bool {
    out_logits.clear();
    const size_t count = return_all ? toks.size() : 1U;
    for (size_t i = 0; i < count; ++i) {
      std::vector<float> logits(vocab_text.size(), -5.0f);
      const TokenId tok = (cursor < scripted.size()) ? scripted[cursor++] : 6U;
      logits[tok] = 10.0f;
      out_logits.push_back(std::move(logits));
    }
    return true;
  };
  backend.token_to_text = [&](TokenId tok) -> std::string {
    return (tok < vocab_text.size()) ? vocab_text[tok] : "";
  };

  NemoChonkLoopConfig cfg{};
  cfg.sampling.temperature = 0.0f;
  cfg.sampling.effort = ReasoningEffort::High;
  cfg.sampling.max_tokens = 5; // Exhausts inside [THINK]
  cfg.enable_mtp = false;
  cfg.stop_token_ids = {6};

  NemoChonkLoop loop(backend, nullptr);
  const NemoChonkResult res = loop.run({0, 0}, cfg);

  assert(res.ok);
  assert(res.finish_reason == "length");
  assert(res.generated_tokens == 5);
  assert(res.ttft_first_token_ms >= 0.0);
  assert(res.ttft_first_visible_answer_ms < 0.0); // No visible answer emitted!
  assert(res.reasoning_chars > 0);
  assert(res.answer_chars == 0);
  assert(res.answer_text.empty());
  assert(!res.sampling_warnings.empty()); // Warns about max_tokens < 4096 at High effort
}

void test_adaptive_mtp_cooldown_reprobe_and_stop_in_drafts() {
  const std::vector<TokenId> prompt = make_prompt(24, 1);

  // Baseline K=0 with EOS at seq_len == 44 (20 generated tokens + EOS)
  StatefulHybridMockBackend mock_base;
  mock_base.eos_after_seq_len = 44;
  NemoChonkBackend backend_base{};
  backend_base.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                                  std::vector<std::vector<float>>& out) {
    return mock_base.step_forward(pos, toks, all, out);
  };

  NemoChonkLoopConfig cfg_base{};
  cfg_base.dsa_kv.max_context_tokens = 512;
  cfg_base.sampling.temperature = 0.0f;
  cfg_base.sampling.max_tokens = 64;
  cfg_base.enable_mtp = false;
  cfg_base.stop_token_ids = {kEosToken};

  NemoChonkLoop loop_base(backend_base, nullptr);
  const NemoChonkResult res_base = loop_base.run(prompt, cfg_base);
  assert(res_base.ok);
  assert(res_base.finish_reason == "stop");
  assert(res_base.output_tokens.back() == kEosToken);

  // Adversarial drafter: always wrong for first 2 steps -> EMA drops below 0.22 -> K drops to 0,
  // then reprobes K=1 after 4 normal steps, and finally predicts exact EOS inside a draft batch!
  StatefulHybridMockBackend mock_adv;
  mock_adv.eos_after_seq_len = 44;
  uint32_t draft_step = 0;

  NemoChonkBackend backend_adv{};
  backend_adv.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                                 std::vector<std::vector<float>>& out) {
    return mock_adv.step_forward(pos, toks, all, out);
  };
  backend_adv.rollback_state = [&](uint32_t target_len) {
    return mock_adv.rollback_state(target_len);
  };
  backend_adv.mtp_draft = [&](uint32_t cur_pos, TokenId last_tok, uint32_t k) {
    ++draft_step;
    if (draft_step <= 2U) {
      // Deliberately wrong drafts to trigger cooldown (K -> 0)
      return std::vector<TokenId>(k, static_cast<TokenId>((last_tok + 13U) % (kTestVocabSize - 1U)));
    }
    // Accurate oracle drafts after reprobe (tests accepting EOS cleanly inside draft batch)
    uint64_t sim_state = mock_adv.gdp_state;
    std::vector<TokenId> sim_kv = mock_adv.kv_tokens;
    sim_state =
        mix64(sim_state ^ (static_cast<uint64_t>(last_tok) + 0x101ULL * (cur_pos + 1ULL)));
    sim_kv.push_back(last_tok);
    std::vector<TokenId> out;
    out.reserve(k);
    for (uint32_t i = 0; i < k; ++i) {
      const TokenId p = mock_adv.predict_next_from_state(sim_state, sim_kv);
      out.push_back(p);
      sim_state = mix64(sim_state ^ (static_cast<uint64_t>(p) + 0x101ULL * (cur_pos + 2U + i)));
      sim_kv.push_back(p);
    }
    return out;
  };

  NemoChonkLoopConfig cfg_adv = cfg_base;
  cfg_adv.enable_mtp = true;
  cfg_adv.mtp_initial_k = 2;
  cfg_adv.mtp_max_k = 3;
  cfg_adv.mtp_reprobe_interval = 4;

  NemoChonkLoop loop_adv(backend_adv, nullptr);
  const NemoChonkResult res_adv = loop_adv.run(prompt, cfg_adv);
  assert(res_adv.ok);
  assert(res_adv.finish_reason == "stop");
  assert(res_adv.output_tokens == res_base.output_tokens); // Bit-identical including EOS!
  assert(draft_step > 2U);                                 // Proves cooldown + reprobe fired!
  assert(res_adv.mtp_total_accepted > 0);
  assert(res_adv.mtp_total_rolled_back > 0);
}

void test_guardrails_and_early_cancellation() {
  StatefulHybridMockBackend mock;
  NemoChonkBackend backend{};
  backend.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                             std::vector<std::vector<float>>& out) {
    return mock.step_forward(pos, toks, all, out);
  };

  NemoChonkLoop loop(backend, nullptr);

  // Forbidden TrunkScaleMode::InvalidMultiplyScale must fail validation.
  NemoChonkLoopConfig bad_cfg{};
  bad_cfg.trunk_scale_mode = TrunkScaleMode::InvalidMultiplyScale;
  const NemoChonkResult bad_res = loop.run({1, 2, 3}, bad_cfg);
  assert(!bad_res.ok);
  assert(bad_res.finish_reason == "error");
  assert(!bad_res.error.empty());

  // Stream callback returning false cancels cleanly.
  NemoChonkLoopConfig cancel_cfg{};
  cancel_cfg.sampling.temperature = 0.0f;
  cancel_cfg.sampling.max_tokens = 20;
  cancel_cfg.enable_mtp = false;

  uint32_t seen = 0;
  const NemoChonkResult cancel_res = loop.run({1, 2, 3}, cancel_cfg, [&](const StreamEvent&) {
    ++seen;
    return seen < 3U; // Abort on 3rd emitted token
  });
  assert(cancel_res.ok);
  assert(cancel_res.finish_reason == "cancelled");
  assert(cancel_res.generated_tokens == 3);
}

// ============================================================================
// Phase 6/7 Live Wiring Verification Tests
// ============================================================================

void test_phase6_hisparse_host_kv_live_long_context_prefill_and_decode() {
  // Long-context prompt exceeding GPU hot cache capacity so HiSparse exercises both
  // GPU hot-cache hits AND Host-DRAM DMA misses across the 8 DSA layers.
  const std::vector<TokenId> long_prompt = make_prompt(700, 17);

  StatefulHybridMockBackend mock;
  uint32_t draft_calls = 0;
  NemoChonkBackend backend{};
  backend.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                             std::vector<std::vector<float>>& out) {
    return mock.step_forward(pos, toks, all, out);
  };
  backend.mtp_draft = [&](uint32_t cur_pos, TokenId last_tok, uint32_t k) {
    return mock.draft_mixed_accuracy(cur_pos, last_tok, k, &draft_calls);
  };
  backend.rollback_state = [&](uint32_t target_len) {
    return mock.rollback_state(target_len);
  };

  NemoChonkLoop loop(backend, nullptr);
  HiSparsePoolConfig hcfg{};
  hcfg.num_sparse_layers = kNumDsaLayers; // 8 DSA layers
  hcfg.sparse_block_tokens = 256U;
  hcfg.indexer_page_tokens = 64U;
  hcfg.top_k = 256U;
  hcfg.local_window_tokens = 128U;
  hcfg.gpu_hot_cache_rows = 384U; // < 700 tokens -> forces host-DRAM offload & DMA misses
  hcfg.allocate_backing_storage = false;
  loop.configure_hisparse_pool(hcfg);

  NemoChonkLoopConfig cfg{};
  cfg.dsa_kv.max_context_tokens = 4096;
  cfg.sampling.temperature = 0.0f;
  cfg.sampling.max_tokens = 24;
  cfg.prefill_chunk_size = 128;
  cfg.enable_mtp = true;
  cfg.mtp_initial_k = 2;
  cfg.mtp_max_k = 2;
  cfg.enable_prefix_cache = false;
  cfg.enable_hisparse_kv = true;

  const NemoChonkResult res = loop.run(long_prompt, cfg);
  assert(res.ok);
  assert(res.generated_tokens == 24);
  assert(loop.hisparse_kv_pool().is_valid());
  assert(loop.hisparse_kv_pool().seq_len() == res.final_seq_len);

  const Phase6RuntimeTelemetry& t = res.phase6_telemetry;
  assert(t.hisparse_gather_calls >= res.prefill_chunks + res.decode_forward_calls);
  assert(t.hisparse_gpu_hits > 0ULL);
  assert(t.hisparse_dma_misses > 0ULL);
  assert(t.hisparse_hit_rate > 0.0 && t.hisparse_hit_rate < 1.0);
  assert(t.hisparse_host_pages_allocated >= 3U);
  assert(t.hisparse_host_bytes_allocated > 0ULL);
  assert(t.hisparse_dma_bytes > 0ULL);
}

void test_phase6_snapshot_prefix_cache_hit_miss_and_mtp_rollback() {
  const std::vector<TokenId> prompt = make_prompt(150, 9);

  StatefulHybridMockBackend mock;
  uint32_t draft_calls = 0;
  NemoChonkBackend backend{};
  backend.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                             std::vector<std::vector<float>>& out) {
    return mock.step_forward(pos, toks, all, out);
  };
  backend.mtp_draft = [&](uint32_t cur_pos, TokenId last_tok, uint32_t k) {
    return mock.draft_mixed_accuracy(cur_pos, last_tok, k, &draft_calls);
  };
  backend.rollback_state = [&](uint32_t target_len) {
    return mock.rollback_state(target_len);
  };
  backend.compute_gdp_checksum = [&](uint32_t seq_len) {
    return mock.compute_checksum(seq_len);
  };
  backend.restore_snapshot_prefix = [&](const SnapshotMatchResult& match) {
    return mock.restore_snapshot_prefix(match);
  };

  NemoChonkLoop loop(backend, nullptr);
  SnapshotPrefixCacheConfig scfg{};
  scfg.mode = PrefixCachingMode::Snapshot;
  scfg.block_size_tokens = 64U;
  scfg.max_kv_blocks = 256U;
  scfg.max_state_blocks = 32U;
  loop.configure_snapshot_prefix_cache(scfg);

  NemoChonkLoopConfig cfg{};
  cfg.dsa_kv.max_context_tokens = 2048;
  cfg.sampling.temperature = 0.0f;
  cfg.sampling.max_tokens = 26;
  cfg.prefill_chunk_size = 64;
  cfg.enable_mtp = true;
  cfg.mtp_initial_k = 2;
  cfg.mtp_max_k = 2;
  cfg.enable_prefix_cache = true;
  cfg.enable_snapshot_prefix_cache = true;
  cfg.cache_prompt_prefix = true;

  // Cold run: miss -> commits prefill + decode snapshots, exercises MTP per-token rollback.
  const NemoChonkResult res_cold = loop.run(prompt, cfg);
  assert(res_cold.ok);
  assert(!res_cold.prefix_cache_hit);
  assert(res_cold.prefilled_tokens == 150);
  assert(res_cold.phase6_telemetry.snapshot_cache_misses == 1ULL);
  assert(res_cold.phase6_telemetry.snapshot_cache_hits == 0ULL);
  assert(res_cold.phase6_telemetry.snapshot_commits >= 1ULL);
  assert(res_cold.phase6_telemetry.snapshot_mtp_rollbacks > 0ULL);
  std::string inv_err;
  assert(loop.snapshot_prefix_cache().check_invariants(&inv_err));

  // Warm run: SnapshotPrefixCache hits at 128-token boundary, saves 128 prefill tokens, bit-identical!
  mock.reset_runtime();
  draft_calls = 0;
  const NemoChonkResult res_warm = loop.run(prompt, cfg);
  assert(res_warm.ok);
  assert(res_warm.prefix_cache_hit);
  assert(res_warm.cached_prefix_tokens == 128U);
  assert(res_warm.prefilled_tokens == 22U);
  assert(res_warm.output_tokens == res_cold.output_tokens);
  assert(res_warm.phase6_telemetry.snapshot_cache_hits == 1ULL);
  assert(res_warm.phase6_telemetry.snapshot_cache_misses == 1ULL);
  assert(std::fabs(res_warm.phase6_telemetry.snapshot_cache_hit_rate - 0.5) < 1e-9);
  assert(res_warm.phase6_telemetry.snapshot_saved_prefill_tokens == 128ULL);
  assert(loop.snapshot_prefix_cache().check_invariants(&inv_err));
}

void test_long_snapshot_frontier_and_missing_rollback() {
  StatefulHybridMockBackend mock;
  uint32_t draft_calls = 0;
  NemoChonkBackend backend{};
  backend.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                             std::vector<std::vector<float>>& out) {
    return mock.step_forward(pos, toks, all, out);
  };
  backend.mtp_draft = [&](uint32_t pos, TokenId tok, uint32_t k) {
    return mock.draft_mixed_accuracy(pos, tok, k, &draft_calls);
  };
  backend.compute_gdp_checksum = [&](uint32_t n) { return mock.compute_checksum(n); };
  NemoChonkLoop loop(backend, nullptr);
  SnapshotPrefixCacheConfig scfg{};
  scfg.mode = PrefixCachingMode::Snapshot;
  scfg.block_size_tokens = 64U;
  scfg.max_kv_blocks = 128U;
  scfg.max_state_blocks = 2U;
  loop.configure_snapshot_prefix_cache(scfg);
  NemoChonkLoopConfig cfg{};
  cfg.dsa_kv.max_context_tokens = 2048U;
  cfg.sampling.temperature = 0.0f;
  cfg.sampling.max_tokens = 640U;
  cfg.enable_mtp = true;
  cfg.enable_prefix_cache = true;
  cfg.enable_snapshot_prefix_cache = true;
  cfg.cache_prompt_prefix = true;
  cfg.prefill_chunk_size = 64U;
  const auto prompt = make_prompt(131, 9);
  const auto res = loop.run(prompt, cfg);
  assert(res.ok && res.generated_tokens == 640U && draft_calls == 0U);
  assert(std::any_of(res.sampling_warnings.begin(), res.sampling_warnings.end(), [](const auto& w) {
    return w.find("rollback") != std::string::npos;
  }));
  const auto hashes = compute_chained_prefix_hashes(mock.kv_tokens, 64U);
  const auto& cache = loop.snapshot_prefix_cache();
  const auto match = cache.index().match(hashes, static_cast<uint32_t>(mock.kv_tokens.size()));
  assert(match.hit && match.matched_tokens == mock.kv_tokens.size() / 64U * 64U);
  assert(match.gdp_state_checksum == mock.gdp_history[match.matched_tokens]);
  assert(cache.check_invariants());

  // Block mode commits the prompt snapshot only. Decode must neither
  // allocate/evict cache frontiers nor change the generated sequence.
  mock=StatefulHybridMockBackend{};
  unsigned checksums=0;
  backend.compute_gdp_checksum=[&](uint32_t n){++checksums;return mock.compute_checksum(n);};
  NemoChonkLoop block_loop(backend,nullptr);
  scfg.mode=PrefixCachingMode::Block;
  scfg.max_state_blocks=1;
  scfg.max_kv_blocks=2;
  block_loop.configure_snapshot_prefix_cache(scfg);
  cfg.prefill_chunk_size=57; // an ordinary chunk crosses the final aligned prefill boundary
  const auto block_res=block_loop.run(prompt,cfg);
  const auto& block_cache=block_loop.snapshot_prefix_cache();
  assert(block_res.ok && block_res.output_tokens==res.output_tokens && checksums==1);
  const auto bm=block_cache.index().match(hashes,static_cast<uint32_t>(mock.kv_tokens.size()));
  assert(bm.hit && bm.matched_tokens==128 && bm.gdp_state_checksum==mock.gdp_history[128]);
  assert(block_cache.stats().commits==1 && block_cache.stats().evictions_eligible_lru==0 &&
         block_cache.stats().evictions_superseded_fifo==0 && block_cache.check_invariants());

  // Speculative acceptance can jump across an aligned position. Only an
  // actual current state may be measured; this must not alter draft choices.
  mock=StatefulHybridMockBackend{};
  backend.rollback_state=[&](uint32_t p){return mock.rollback_state(p);};
  backend.compute_gdp_checksum=[&](uint32_t p){assert(p==mock.kv_tokens.size());return mock.compute_checksum(p);};
  scfg.mode=PrefixCachingMode::Snapshot;scfg.max_kv_blocks=128;scfg.max_state_blocks=2;
  NemoChonkLoop mtp_loop(backend,nullptr);mtp_loop.configure_snapshot_prefix_cache(scfg);
  cfg.sampling.max_tokens=192;
  const auto spec=mtp_loop.run(prompt,cfg);
  assert(spec.ok && draft_calls>0 && mtp_loop.snapshot_prefix_cache().check_invariants());
  assert(std::equal(spec.output_tokens.begin(),spec.output_tokens.end(),res.output_tokens.begin()));
  const auto mh=compute_chained_prefix_hashes(mock.kv_tokens,64);
  const auto sm=mtp_loop.snapshot_prefix_cache().index().match(mh,static_cast<uint32_t>(mock.kv_tokens.size()));
  assert(sm.hit && sm.matched_tokens>=128 && sm.gdp_state_checksum==mock.gdp_history[sm.matched_tokens]);
}

void test_phase6_quant_draft_lm_head_live_proposals_and_zero_delta_kld() {
  constexpr uint32_t kVocab = 64U;
  constexpr uint32_t kHidden = 64U; // Divisible by 32 for MXFP4_Block32

  // Build deterministic well-conditioned FP32 lm_head weights [kVocab, kHidden].
  std::vector<float> fp32_lm_head(static_cast<size_t>(kVocab) * kHidden, 0.0f);
  for (uint32_t v = 0U; v < kVocab; ++v) {
    for (uint32_t h = 0U; h < kHidden; ++h) {
      const float diag = (v == h) ? 2.5f : 0.0f;
      const float off = 0.03f * std::sin(static_cast<float>(v * 13U + h * 7U));
      fp32_lm_head[static_cast<size_t>(v) * kHidden + h] = diag + off;
    }
  }

  auto make_hidden_for_target = [&](TokenId target, float perturb) -> std::vector<float> {
    std::vector<float> h(kHidden, 0.05f);
    h[target % kHidden] = 3.0f;
    h[(target + 5U) % kHidden] += perturb;
    return h;
  };

  const std::vector<TokenId> prompt = make_prompt(64, 5);
  constexpr uint32_t kGenLen = 24;

  // (a) Baseline: no MTP, strictly unquantized FP32 target lm_head projection.
  StatefulHybridMockBackend mock_base;
  NemoChonkBackend backend_base{};
  backend_base.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool return_all,
                                  std::vector<std::vector<float>>& out_logits) -> bool {
    if (pos != static_cast<uint32_t>(mock_base.kv_tokens.size())) return false;
    out_logits.clear();
    for (size_t i = 0U; i < toks.size(); ++i) {
      const TokenId tok = toks[i];
      const uint32_t cur_pos = pos + static_cast<uint32_t>(i);
      mock_base.gdp_state =
          mix64(mock_base.gdp_state ^ (static_cast<uint64_t>(tok) + 0x101ULL * (cur_pos + 1ULL)));
      mock_base.kv_tokens.push_back(tok);
      mock_base.gdp_history.push_back(mock_base.gdp_state);
      if (return_all || (i + 1U == toks.size())) {
        const TokenId target = mock_base.predict_next_from_state(mock_base.gdp_state, mock_base.kv_tokens);
        const std::vector<float> hidden = make_hidden_for_target(target, 0.0f);
        std::vector<float> fp32_logits;
        if (!fp32_target_project(fp32_lm_head, hidden, kVocab, kHidden, fp32_logits)) {
          return false;
        }
        out_logits.push_back(std::move(fp32_logits));
      }
    }
    return true;
  };

  NemoChonkLoopConfig cfg_base{};
  cfg_base.dsa_kv.max_context_tokens = 1024;
  cfg_base.sampling.temperature = 0.0f;
  cfg_base.sampling.max_tokens = kGenLen;
  cfg_base.enable_mtp = false;
  cfg_base.enable_prefix_cache = false;

  NemoChonkLoop loop_base(backend_base, nullptr);
  const NemoChonkResult res_base = loop_base.run(prompt, cfg_base);
  assert(res_base.ok);
  assert(res_base.output_tokens.size() == kGenLen);

  // (b) Live QuantizedDraftLmHead (MXFP4_Block32) + strictly FP32 target verification.
  StatefulHybridMockBackend mock_q;
  uint32_t draft_step_idx = 0;
  NemoChonkBackend backend_q{};
  backend_q.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool return_all,
                               std::vector<std::vector<float>>& out_logits) -> bool {
    if (pos != static_cast<uint32_t>(mock_q.kv_tokens.size())) return false;
    out_logits.clear();
    for (size_t i = 0U; i < toks.size(); ++i) {
      const TokenId tok = toks[i];
      const uint32_t cur_pos = pos + static_cast<uint32_t>(i);
      mock_q.gdp_state =
          mix64(mock_q.gdp_state ^ (static_cast<uint64_t>(tok) + 0x101ULL * (cur_pos + 1ULL)));
      mock_q.kv_tokens.push_back(tok);
      mock_q.gdp_history.push_back(mock_q.gdp_state);
      if (return_all || (i + 1U == toks.size())) {
        const TokenId target = mock_q.predict_next_from_state(mock_q.gdp_state, mock_q.kv_tokens);
        const std::vector<float> hidden = make_hidden_for_target(target, 0.0f);
        std::vector<float> fp32_logits;
        if (!fp32_target_project(fp32_lm_head, hidden, kVocab, kHidden, fp32_logits)) {
          return false;
        }
        out_logits.push_back(std::move(fp32_logits));
      }
    }
    return true;
  };
  backend_q.rollback_state = [&](uint32_t target_len) {
    return mock_q.rollback_state(target_len);
  };
  backend_q.mtp_draft_hidden = [&](uint32_t cur_pos, TokenId last_tok, uint32_t draft_k) {
    uint64_t sim_state = mock_q.gdp_state;
    std::vector<TokenId> sim_kv = mock_q.kv_tokens;
    sim_state = mix64(sim_state ^ (static_cast<uint64_t>(last_tok) + 0x101ULL * (cur_pos + 1ULL)));
    sim_kv.push_back(last_tok);

    const uint32_t step = draft_step_idx++;
    std::vector<std::vector<float>> hiddens;
    hiddens.reserve(draft_k);
    for (uint32_t i = 0U; i < draft_k; ++i) {
      TokenId pred = mock_q.predict_next_from_state(sim_state, sim_kv);
      // Inject occasional draft mismatch to verify lossless FP32 rejection/rollback too.
      if (step % 4U == 2U && i == 1U) {
        pred = static_cast<TokenId>((pred + 3U) % (kVocab - 1U));
      }
      hiddens.push_back(make_hidden_for_target(pred, 0.15f));
      const uint32_t d_pos = cur_pos + 1U + i;
      sim_state = mix64(sim_state ^ (static_cast<uint64_t>(pred) + 0x101ULL * (d_pos + 1ULL)));
      sim_kv.push_back(pred);
    }
    return hiddens;
  };

  NemoChonkLoop loop_q(backend_q, nullptr);
  DraftLmHeadQuantConfig qcfg{};
  qcfg.mode = DraftLmHeadQuantMode::MXFP4_Block32;
  qcfg.target_head_dtype = HeadDtype::Float32;
  qcfg.vocab_size = kVocab;
  qcfg.hidden_size = kHidden;
  qcfg.upcast_draft_logits_to_fp32 = true;
  qcfg.enforce_fp32_target_head = true;
  std::string qerr;
  assert(loop_q.configure_quant_draft_lm_head(qcfg, fp32_lm_head, &qerr));
  assert(loop_q.quant_draft_lm_head().output_logits_dtype() == HeadDtype::Float32);

  NemoChonkLoopConfig cfg_q = cfg_base;
  cfg_q.enable_mtp = true;
  cfg_q.mtp_initial_k = 2;
  cfg_q.mtp_max_k = 2;

  const NemoChonkResult res_q = loop_q.run(prompt, cfg_q);
  assert(res_q.ok);
  assert(res_q.output_tokens == res_base.output_tokens); // 100% bit-identical!
  assert(res_q.mtp_total_accepted > 0);
  assert(res_q.decode_forward_calls < res_base.decode_forward_calls);

  const Phase6RuntimeTelemetry& t = res_q.phase6_telemetry;
  assert(t.quant_draft_lm_head_active);
  assert(t.quant_draft_mode == DraftLmHeadQuantMode::MXFP4_Block32);
  assert(t.quant_draft_steps > 0ULL);
  assert(t.quant_draft_proposals > 0ULL);
  assert(t.quant_draft_verified_tokens == t.quant_draft_proposals);
  assert(t.quant_draft_delta_kld == 0.0); // Exact lossless Delta-KLD == 0.0 invariant!
}

void test_phase6_mall_64mib_residency_and_telemetry_bounds() {
  const std::vector<TokenId> prompt = make_prompt(192, 4);

  StatefulHybridMockBackend mock;
  NemoChonkBackend backend{};
  backend.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                             std::vector<std::vector<float>>& out) {
    return mock.step_forward(pos, toks, all, out);
  };

  NemoChonkLoopConfig cfg{};
  cfg.dsa_kv.max_context_tokens = 2048;
  cfg.sampling.temperature = 0.0f;
  cfg.sampling.max_tokens = 32;
  cfg.prefill_chunk_size = 64;
  cfg.enable_mtp = false;
  cfg.enable_prefix_cache = false;
  cfg.enable_mall_residency = true;

  NemoChonkLoop loop(backend, nullptr);
  const NemoChonkResult res = loop.run(prompt, cfg);
  assert(res.ok);

  assert(loop.mall_residency_manager().verify_invariants());
  for (uint32_t l = 0U; l < kNumGdpLayers; ++l) {
    assert(loop.mall_residency_manager().is_gdp_layer_pinned(l));
  }

  const Phase6RuntimeTelemetry& t = res.phase6_telemetry;
  assert(t.mall_pinned_bytes > 0ULL);
  assert(t.mall_pinned_bytes <= kMallTotalBytes);
  assert(t.mall_total_resident_bytes > 0ULL);
  assert(t.mall_total_resident_bytes <= kMallTotalBytes); // Strict <= 64 MiB hardware ceiling!
  assert(t.mall_resident_experts > 0U);
  assert(t.mall_hits > 0ULL);
  assert(t.mall_hit_rate > 0.0);
  assert(t.mall_effective_bandwidth_boost > 1.0);
}

void test_mistral5_13_mtp_shortcut_pre_norm_ordering_bugfix() {
  StatefulHybridMockBackend mock;
  NemoChonkBackend backend{};
  backend.step_forward = [&](uint32_t pos, std::span<const TokenId> toks, bool all,
                             std::vector<std::vector<float>>& out) {
    return mock.step_forward(pos, toks, all, out);
  };

  NemoChonkLoop loop(backend, nullptr);
  assert(loop.phase6_telemetry().shortcut_pre_norm_verified_steps == 0ULL);

  const std::vector<float> initial_residual = {1.0f, -2.0f, 3.0f, -4.0f, 0.5f, 1.5f, -0.5f, 2.5f};
  const std::vector<float> attn_out_a = {0.25f, 0.5f, -0.75f, 1.0f, -0.25f, 0.125f, 0.5f, -0.5f};
  const std::vector<float> attn_out_b = {50.0f, -40.0f, 30.0f, -20.0f, 15.0f, -10.0f, 25.0f, -35.0f};
  const std::vector<float> shortcut_w = {1.1f, 0.9f, 1.2f, 0.8f, 1.0f, 1.3f, 0.7f, 1.05f};
  const std::vector<float> post_attn_w = {0.95f, 1.05f, 0.85f, 1.15f, 1.0f, 0.9f, 1.1f, 1.0f};

  std::vector<ShortcutNormPhase> observed_phases;
  std::vector<float> pre_mutation_snapshot;
  std::vector<float> post_mutation_snapshot;

  std::vector<float> residual_a = initial_residual;
  const MtpShortcutResidualStepResult res_a = loop.apply_mtp_shortcut_residual_step(
      residual_a, attn_out_a, shortcut_w, post_attn_w, 1.0e-5f,
      [&](ShortcutNormPhase phase, std::span<const float> snap) {
        observed_phases.push_back(phase);
        if (phase == ShortcutNormPhase::ShortcutNormPreMutation) {
          pre_mutation_snapshot.assign(snap.begin(), snap.end());
        } else {
          post_mutation_snapshot.assign(snap.begin(), snap.end());
        }
      });

  assert(res_a.pre_norm_order_verified);
  assert(observed_phases.size() == 2U);
  assert(observed_phases[0] == ShortcutNormPhase::ShortcutNormPreMutation);
  assert(observed_phases[1] == ShortcutNormPhase::PostAttentionLayernormInPlace);
  assert(pre_mutation_snapshot == initial_residual); // Untouched before post_attention_layernorm!
  for (size_t i = 0U; i < initial_residual.size(); ++i) {
    assert(std::fabs(post_mutation_snapshot[i] - (initial_residual[i] + attn_out_a[i])) < 1e-6f);
  }

  // Run with wildly different attn_out_b: shortcut_norm_out MUST remain 100% bit-identical!
  std::vector<float> residual_b = initial_residual;
  const MtpShortcutResidualStepResult res_b = loop.apply_mtp_shortcut_residual_step(
      residual_b, attn_out_b, shortcut_w, post_attn_w, 1.0e-5f);

  assert(res_b.pre_norm_order_verified);
  assert(res_a.shortcut_norm_out == res_b.shortcut_norm_out); // Zero aliasing with attn_out!
  assert(res_a.post_attn_norm_out != res_b.post_attn_norm_out);
  assert(loop.phase6_telemetry().shortcut_pre_norm_verified_steps == 2ULL);

  // Verify live run_session also executes and increments shortcut_pre_norm_verified_steps.
  NemoChonkLoopConfig cfg{};
  cfg.dsa_kv.max_context_tokens = 1024;
  cfg.sampling.temperature = 0.0f;
  cfg.sampling.max_tokens = 10;
  cfg.prefill_chunk_size = 32;
  cfg.enable_mtp = false;
  cfg.enable_prefix_cache = false;

  const NemoChonkResult run_res = loop.run(make_prompt(64, 2), cfg);
  assert(run_res.ok);
  assert(run_res.phase6_telemetry.shortcut_pre_norm_verified_steps >=
         2ULL + run_res.prefill_chunks + run_res.decode_forward_calls);
}

} // namespace

int main() {
  test_bit_identical_greedy_across_no_mtp_mtp_rollback_and_prefix_cache();
  test_checkpoint_capability_and_large_prefill_window();
  test_failed_prefix_save_does_not_publish_hit();
  test_dual_ttft_separation_and_streaming_callback();
  test_budget_exhausted_inside_think_sets_finish_reason_length();
  test_adaptive_mtp_cooldown_reprobe_and_stop_in_drafts();
  test_guardrails_and_early_cancellation();
  test_phase6_hisparse_host_kv_live_long_context_prefill_and_decode();
  test_phase6_snapshot_prefix_cache_hit_miss_and_mtp_rollback();
  test_long_snapshot_frontier_and_missing_rollback();
  test_phase6_quant_draft_lm_head_live_proposals_and_zero_delta_kld();
  test_phase6_mall_64mib_residency_and_telemetry_bounds();
  test_mistral5_13_mtp_shortcut_pre_norm_ordering_bugfix();
  std::cout << "test_nemochonk_loop: ALL 13 TESTS PASSED\n";
  return 0;
}
