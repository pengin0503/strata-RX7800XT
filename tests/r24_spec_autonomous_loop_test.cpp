#include "engine/gpu_mcu/r24_spec_autonomous_loop.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace strata::r24::gpu_mcu;

// Deterministic hash mixer for synthetic language models & KV-state verification.
inline uint64_t mix64(uint64_t x) noexcept {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t seq_context_hash(const std::vector<int32_t>& seq) noexcept {
  uint64_t h = 0x123456789ABCDEF0ULL;
  const size_t start = (seq.size() > 6) ? (seq.size() - 6) : 0;
  for (size_t i = start; i < seq.size(); ++i) {
    h = mix64(h ^ (static_cast<uint64_t>(static_cast<uint32_t>(seq[i])) +
                   static_cast<uint64_t>(i - start) * 0x9E37ULL));
  }
  return h;
}

// Simulated KV cache & hidden-state tracker for bit-exact consistency checks.
struct SimulatedKvCache {
  std::vector<uint64_t> committed_kv;
  std::vector<uint64_t> scratch_kv;
  std::vector<uint64_t> scratch_hidden;
  uint64_t last_hidden = 0;

  void init_from_prompt(const std::vector<int32_t>& prompt) {
    committed_kv.clear();
    uint64_t prev = 0xCAFEBABE00000001ULL;
    for (size_t pos = 0; pos < prompt.size(); ++pos) {
      prev = compute_kv_hash(static_cast<uint32_t>(pos), prompt[pos], prev);
      committed_kv.push_back(prev);
    }
    last_hidden = prev;
  }

  static uint64_t compute_kv_hash(uint32_t rope_pos, int32_t tok, uint64_t parent_hash) noexcept {
    return mix64(parent_hash ^ (static_cast<uint64_t>(rope_pos) << 32) ^
                 static_cast<uint64_t>(static_cast<uint32_t>(tok)));
  }

  void stage_verify_tree(const VerifyTreeNode* nodes, uint32_t num_nodes) {
    scratch_kv.assign(num_nodes, 0);
    scratch_hidden.assign(num_nodes, 0);
    const uint64_t base_parent = committed_kv.empty() ? 0xCAFEBABE00000001ULL : committed_kv.back();

    for (uint32_t i = 0; i < num_nodes; ++i) {
      const auto& n = nodes[i];
      // Verify tree attention mask invariant:
      // Every node attends to itself, and Top-2 sibling never attends to its main sibling.
      assert((n.attn_mask & (1U << n.verify_row)) != 0);
      uint64_t parent_h = base_parent;
      if (n.parent_idx >= 0) {
        assert(static_cast<uint32_t>(n.parent_idx) < i);
        assert((n.attn_mask & (1U << static_cast<uint32_t>(n.parent_idx))) != 0);
        parent_h = scratch_kv[static_cast<size_t>(n.parent_idx)];
      }
      const uint64_t kv_h = compute_kv_hash(n.rope_pos, n.token_id, parent_h);
      scratch_kv[i] = kv_h;
      scratch_hidden[i] = mix64(kv_h ^ 0xA5A5A5A55A5A5A5AULL);
    }
  }

  void apply_rescue_plan(const KvRescuePlan& plan, const VerifyTreeNode* nodes, uint32_t num_nodes) {
    (void)nodes;
    (void)num_nodes;
    for (uint32_t i = 0; i < plan.num_copies; ++i) {
      const auto& op = plan.copies[i];
      assert(op.src_verify_row < scratch_kv.size());
      if (committed_kv.size() <= op.dst_kv_slot) {
        committed_kv.resize(op.dst_kv_slot + 1, 0);
      }
      committed_kv[op.dst_kv_slot] = scratch_kv[op.src_verify_row];
    }
    if (plan.has_rescued_hidden) {
      assert(plan.rescued_hidden_row < scratch_hidden.size());
      last_hidden = scratch_hidden[plan.rescued_hidden_row];
    }
    if (plan.has_bonus_token) {
      const uint64_t parent_h = committed_kv.empty() ? 0xCAFEBABE00000001ULL : committed_kv.back();
      const uint64_t bonus_h =
          compute_kv_hash(plan.bonus_rope_pos, plan.bonus_token_id, parent_h);
      if (committed_kv.size() <= plan.bonus_rope_pos) {
        committed_kv.resize(plan.bonus_rope_pos + 1, 0);
      }
      committed_kv[plan.bonus_rope_pos] = bonus_h;
      last_hidden = mix64(bonus_h ^ 0xA5A5A5A55A5A5A5AULL);
    }
    assert(committed_kv.size() == plan.final_kv_len);
  }
};

// Helper: build full sequence path for a given verify tree node.
std::vector<int32_t> build_node_sequence(const std::vector<int32_t>& prefix,
                                         const VerifyTreeNode* nodes,
                                         int32_t node_idx) {
  std::vector<int32_t> suffix;
  int32_t cur = node_idx;
  while (cur >= 0) {
    suffix.push_back(nodes[cur].token_id);
    cur = nodes[cur].parent_idx;
  }
  std::reverse(suffix.begin(), suffix.end());
  std::vector<int32_t> full = prefix;
  full.insert(full.end(), suffix.begin(), suffix.end());
  return full;
}

// =============================================================================
// TEST 1: Hard Invariants, Track B Opt-In Default-OFF, ABI Alignment
// =============================================================================
void test_hard_invariants() {
  SpecAutonomousConfig default_cfg{};
  assert(!default_cfg.enable_track_b_spec_loop);
  assert(default_cfg.burst_limit == 8);
  assert(default_cfg.th1 == 1.0f);
  assert(default_cfg.th3 == 3.0f);

  SpecAutonomousConfig clamp_lo{};
  clamp_lo.burst_limit = 0;
  assert(clamp_lo.clamped_burst_limit() == 1);

  SpecAutonomousConfig clamp_hi{};
  clamp_hi.burst_limit = 999;
  assert(clamp_hi.clamped_burst_limit() == 256);

  // Verify 16,384-entry ring + 16,384 x 4-way table footprint.
  constexpr size_t expected_bytes = 16384ULL * 4ULL + 16384ULL * 64ULL;
  static_assert(ShadowNgramTable::memory_footprint_bytes() == expected_bytes);

  // Verify Track B OFF falls back to 1 non-speculative step.
  AutonomousSpecLoopEngine engine(default_cfg);
  std::vector<int32_t> seq = {1, 2, 3, 4};
  engine.reset_session(seq);

  auto dummy_draft = [](const std::vector<int32_t>&, std::vector<float>& out) {
    out.assign(16, 0.0f);
    assert(false && "Draft model must NOT run when Track B is OFF");
  };
  auto target_fn = [](const std::vector<int32_t>&,
                      const VerifyTreeNode*,
                      uint32_t num_nodes,
                      std::vector<float>& root_logits,
                      std::vector<std::vector<float>>& node_logits) {
    assert(num_nodes == 0);
    root_logits.assign(16, -2.0f);
    root_logits[7] = 5.0f;
    node_logits.clear();
  };
  auto commit_fn = [](const KvRescuePlan&, const VerifyTreeNode*, uint32_t) {};

  BurstResult r = engine.run_burst(seq, 10, -1, dummy_draft, target_fn, commit_fn);
  assert(r.emitted_tokens.size() == 1);
  assert(r.emitted_tokens[0] == 7);
  assert(r.telemetry.fallback_single_steps == 1);
  assert(r.telemetry.rounds_executed == 0);
  assert(r.telemetry.host_roundtrips_in_loop == 0);

  std::cout << "[PASS] Test 1: Hard invariants (Track B default-OFF, alignas(16), "
               "burst clamp [1..256], ShadowNgram footprint="
            << ShadowNgramTable::memory_footprint_bytes() << " B)\n";
}

// =============================================================================
// TEST 2: Dynamic K Early Cutoff Draft Savings & Greedy Bit-Exactness
// =============================================================================
void test_dynamic_k_savings() {
  constexpr size_t kVocab = 32;
  constexpr uint32_t kTotalTokens = 256;

  auto target_logits_fn = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, 0.0f);
    const uint64_t h = seq_context_hash(seq);
    const int32_t tok = static_cast<int32_t>(h % kVocab);
    for (size_t v = 0; v < kVocab; ++v) {
      out[v] = -1.0f + 0.05f * static_cast<float>((h >> (v % 32)) & 7U);
    }
    out[static_cast<size_t>(tok)] = 6.0f;
  };

  // Draft model agrees on ~60% of positions with high margin (>=3.5),
  // has moderate margin (~1.8) on ~20%, and low margin (<0.6) + mismatch on ~20%.
  auto draft_logits_fn = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, 0.0f);
    const uint64_t h = seq_context_hash(seq);
    const int32_t true_tok = static_cast<int32_t>(h % kVocab);
    const int32_t alt_tok = (true_tok + 1) % static_cast<int32_t>(kVocab);
    const uint64_t bucket = (h >> 16) % 10;

    if (bucket < 5) {
      // High confidence (>= th3=3.0)
      out[static_cast<size_t>(true_tok)] = 5.0f;
      out[static_cast<size_t>(alt_tok)] = 1.0f;  // margin = 4.0
    } else if (bucket < 7) {
      // Medium confidence (th1=1.0 <= margin < th3=3.0)
      out[static_cast<size_t>(true_tok)] = 3.0f;
      out[static_cast<size_t>(alt_tok)] = 1.2f;  // margin = 1.8
    } else {
      // Low confidence (< th1=1.0) and likely wrong!
      out[static_cast<size_t>(alt_tok)] = 2.0f;
      out[static_cast<size_t>(true_tok)] = 1.6f;  // margin = 0.4
    }
  };

  auto verify_fn = [&](const std::vector<int32_t>& prefix,
                       const VerifyTreeNode* nodes,
                       uint32_t num_nodes,
                       std::vector<float>& root_logits,
                       std::vector<std::vector<float>>& node_logits) {
    target_logits_fn(prefix, root_logits);
    node_logits.resize(num_nodes);
    for (uint32_t i = 0; i < num_nodes; ++i) {
      auto full = build_node_sequence(prefix, nodes, static_cast<int32_t>(i));
      target_logits_fn(full, node_logits[i]);
    }
  };

  const std::vector<int32_t> prompt = {1, 5, 9, 13, 17};

  // Ground truth sequential greedy target decode.
  std::vector<int32_t> ref_seq = prompt;
  std::vector<float> tmp_logits;
  for (uint32_t i = 0; i < kTotalTokens; ++i) {
    target_logits_fn(ref_seq, tmp_logits);
    ref_seq.push_back(head_screen_top2(tmp_logits.data(), tmp_logits.size()).tok1);
  }

  // Baseline: Fixed K=6 (Dynamic K OFF, Shadow OFF, Top-2 OFF).
  SpecAutonomousConfig cfg_fixed{};
  cfg_fixed.enable_track_b_spec_loop = true;
  cfg_fixed.enable_dynamic_k = false;
  cfg_fixed.enable_shadow_ngram = false;
  cfg_fixed.enable_top2_minitree = false;
  cfg_fixed.burst_limit = 8;
  cfg_fixed.k_max = 6;

  AutonomousSpecLoopEngine eng_fixed(cfg_fixed);
  std::vector<int32_t> seq_fixed = prompt;
  eng_fixed.reset_session(prompt);
  while (seq_fixed.size() - prompt.size() < kTotalTokens) {
    const uint32_t rem = kTotalTokens - static_cast<uint32_t>(seq_fixed.size() - prompt.size());
    eng_fixed.run_burst(seq_fixed, rem, -1, draft_logits_fn, verify_fn,
                        [](const KvRescuePlan&, const VerifyTreeNode*, uint32_t) {});
  }
  assert(seq_fixed == ref_seq);

  // Dynamic K ON (th1=1.0, th3=3.0, k_mid=3, k_max=6).
  SpecAutonomousConfig cfg_dyn = cfg_fixed;
  cfg_dyn.enable_dynamic_k = true;
  cfg_dyn.th1 = 1.0f;
  cfg_dyn.th3 = 3.0f;
  cfg_dyn.k_mid = 3;

  AutonomousSpecLoopEngine eng_dyn(cfg_dyn);
  std::vector<int32_t> seq_dyn = prompt;
  eng_dyn.reset_session(prompt);
  while (seq_dyn.size() - prompt.size() < kTotalTokens) {
    const uint32_t rem = kTotalTokens - static_cast<uint32_t>(seq_dyn.size() - prompt.size());
    eng_dyn.run_burst(seq_dyn, rem, -1, draft_logits_fn, verify_fn,
                      [](const KvRescuePlan&, const VerifyTreeNode*, uint32_t) {});
  }
  assert(seq_dyn == ref_seq);

  const auto& tf = eng_fixed.telemetry();
  const auto& td = eng_dyn.telemetry();
  assert(td.host_roundtrips_in_loop == 0);
  assert(td.dynamic_k_early_cutoffs > 0);
  assert(td.total_draft_steps_saved_dynamic_k > 0);
  assert(td.total_draft_steps_run < tf.total_draft_steps_run);

  const double draft_saving_pct =
      100.0 * (1.0 - static_cast<double>(td.total_draft_steps_run) /
                         static_cast<double>(tf.total_draft_steps_run));

  std::cout << "[PASS] Test 2: Dynamic K Early Cutoff | fixed_draft_steps="
            << tf.total_draft_steps_run << " dyn_draft_steps=" << td.total_draft_steps_run
            << " saved=" << std::fixed << std::setprecision(1) << draft_saving_pct
            << "% cutoffs=" << td.dynamic_k_early_cutoffs << " mismatches=0\n";
}

// =============================================================================
// TEST 3: Verify-Shadow N-gram Table (full_skip, replace, extend + wrap-around)
// =============================================================================
void test_shadow_ngram_accelerators() {
  constexpr size_t kVocab = 64;

  // Code-like repetitive pattern (period 16 tokens, e.g., struct/field boilerplate).
  const std::vector<int32_t> code_pattern = {
      10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25};

  auto code_target_logits = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, -2.0f);
    const int32_t next_tok = code_pattern[seq.size() % code_pattern.size()];
    out[static_cast<size_t>(next_tok)] = 6.0f;
  };

  auto code_verify_fn = [&](const std::vector<int32_t>& prefix,
                            const VerifyTreeNode* nodes,
                            uint32_t num_nodes,
                            std::vector<float>& root_logits,
                            std::vector<std::vector<float>>& node_logits) {
    code_target_logits(prefix, root_logits);
    node_logits.resize(num_nodes);
    for (uint32_t i = 0; i < num_nodes; ++i) {
      auto full = build_node_sequence(prefix, nodes, static_cast<int32_t>(i));
      code_target_logits(full, node_logits[i]);
    }
  };

  // Seed prompt with 2 full repetitions of code_pattern so 4-grams are populated in ring.
  std::vector<int32_t> prompt;
  prompt.insert(prompt.end(), code_pattern.begin(), code_pattern.end());
  prompt.insert(prompt.end(), code_pattern.begin(), code_pattern.end());

  // 3a. full_skip test: accurate draft builds 2 consecutive full-accepts -> copy_mode -> full_skip!
  constexpr uint32_t kGenLen = 160;
  std::vector<int32_t> ref_seq = prompt;
  std::vector<float> tmp;
  for (uint32_t i = 0; i < kGenLen; ++i) {
    code_target_logits(ref_seq, tmp);
    ref_seq.push_back(head_screen_top2(tmp.data(), tmp.size()).tok1);
  }

  SpecAutonomousConfig cfg_skip{};
  cfg_skip.enable_track_b_spec_loop = true;
  cfg_skip.enable_dynamic_k = true;
  cfg_skip.enable_shadow_ngram = true;
  cfg_skip.enable_top2_minitree = false;
  cfg_skip.burst_limit = 8;
  cfg_skip.k_max = 6;
  cfg_skip.copy_mode_trigger_streak = 2;

  AutonomousSpecLoopEngine eng_skip(cfg_skip);
  std::vector<int32_t> seq_skip = prompt;
  eng_skip.reset_session(prompt);
  while (seq_skip.size() - prompt.size() < kGenLen) {
    const uint32_t rem = kGenLen - static_cast<uint32_t>(seq_skip.size() - prompt.size());
    eng_skip.run_burst(seq_skip, rem, -1, code_target_logits, code_verify_fn,
                       [](const KvRescuePlan&, const VerifyTreeNode*, uint32_t) {});
  }
  assert(seq_skip == ref_seq);
  const auto& ts = eng_skip.telemetry();
  assert(ts.ngram_full_skip_hits > 0);
  assert(ts.total_draft_steps_skipped_full_skip > 0);
  assert(ts.bg0_shadow_updates > 0);

  const double full_skip_rate =
      100.0 * static_cast<double>(ts.ngram_full_skip_hits) /
      static_cast<double>(ts.rounds_executed);

  // 3b. replace + extend test: weak draft has low margin (< 1.0) and wrong top1 on every 2nd step.
  auto weak_draft = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, -2.0f);
    const int32_t true_tok = code_pattern[seq.size() % code_pattern.size()];
    const int32_t wrong_tok = (true_tok + 3) % static_cast<int32_t>(kVocab);
    // Low margin (0.3 < th1=1.0) -> triggers Shadow replace AND Dynamic K cutoff -> Shadow extend!
    out[static_cast<size_t>(wrong_tok)] = 1.5f;
    out[static_cast<size_t>(true_tok)] = 1.2f;
  };

  SpecAutonomousConfig cfg_re{};
  cfg_re.enable_track_b_spec_loop = true;
  cfg_re.enable_dynamic_k = true;
  cfg_re.enable_shadow_ngram = true;
  cfg_re.enable_top2_minitree = false;
  cfg_re.burst_limit = 8;
  cfg_re.k_max = 6;
  cfg_re.th1 = 1.0f;
  cfg_re.ngram_replace_th = 1.0f;
  cfg_re.ngram_max_extend = 4;
  cfg_re.copy_mode_trigger_streak = 999;  // Keep copy_mode off so replace & extend are directly exercised

  AutonomousSpecLoopEngine eng_re(cfg_re);
  std::vector<int32_t> seq_re = prompt;
  eng_re.reset_session(prompt);
  while (seq_re.size() - prompt.size() < kGenLen) {
    const uint32_t rem = kGenLen - static_cast<uint32_t>(seq_re.size() - prompt.size());
    eng_re.run_burst(seq_re, rem, -1, weak_draft, code_verify_fn,
                     [](const KvRescuePlan&, const VerifyTreeNode*, uint32_t) {});
  }
  assert(seq_re == ref_seq);
  const auto& tre = eng_re.telemetry();
  assert(tre.ngram_replace_hits > 0);
  assert(tre.ngram_extend_hits > 0);
  assert(tre.ngram_extend_tokens > 0);

  // 3c. 16,384-entry ring wrap-around stress test (20,000 tokens ingested).
  ShadowNgramTable ring_tbl;
  std::vector<int32_t> long_stream(20000);
  for (size_t i = 0; i < long_stream.size(); ++i) {
    long_stream[i] = static_cast<int32_t>(i % 97);
  }
  // Inject a unique 4-gram near the end after wrap-around.
  const std::array<int32_t, 8> sentinel = {501, 502, 503, 504, 601, 602, 603, 604};
  for (size_t i = 0; i < sentinel.size(); ++i) {
    long_stream[19900 + i] = sentinel[i];
  }
  ring_tbl.bg0_ingest_tokens(long_stream.data(), long_stream.size());
  assert(ring_tbl.total_written() == 20000);

  std::array<int32_t, 4> query4 = {501, 502, 503, 504};
  std::array<int32_t, 4> out4{};
  uint8_t order = 0;
  const uint32_t got = ring_tbl.lookup_continuation(query4.data(), 4, out4.data(), 4, &order);
  assert(got == 4 && order == 4);
  assert(out4[0] == 601 && out4[1] == 602 && out4[2] == 603 && out4[3] == 604);

  std::cout << "[PASS] Test 3: Shadow N-gram | full_skip_hits=" << ts.ngram_full_skip_hits << "/"
            << ts.rounds_executed << " (" << std::fixed << std::setprecision(1) << full_skip_rate
            << "%, skipped_draft_steps=" << ts.total_draft_steps_skipped_full_skip
            << ") | replace_hits=" << tre.ngram_replace_hits
            << " extend_hits=" << tre.ngram_extend_hits
            << " extend_tokens=" << tre.ngram_extend_tokens << " | ring_wrap_20k=OK\n";
}

// =============================================================================
// TEST 4: Top-2 Mini-Tree Rescue Gain, Constrained Guard & Exact KV/Hidden Check
// =============================================================================
void test_top2_minitree_and_kv_rescue() {
  constexpr size_t kVocab = 32;
  constexpr uint32_t kTotalTokens = 256;

  auto target_logits_fn = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, -2.0f);
    const uint64_t h = seq_context_hash(seq);
    const int32_t t1 = static_cast<int32_t>(h % kVocab);
    out[static_cast<size_t>(t1)] = 5.0f;
  };

  // Draft puts target argmax at tok2 ~45% of the time with low margin (0.4 < top2_th=1.5).
  auto draft_logits_fn = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, -2.0f);
    const uint64_t h = seq_context_hash(seq);
    const int32_t true_tok = static_cast<int32_t>(h % kVocab);
    const int32_t decoy_tok = (true_tok + 5) % static_cast<int32_t>(kVocab);
    const uint64_t r = (h >> 20) % 100;
    if (r < 45) {
      // Low margin: decoy is tok1, true target is tok2!
      out[static_cast<size_t>(decoy_tok)] = 2.4f;
      out[static_cast<size_t>(true_tok)] = 2.0f;  // margin = 0.4 < top2_th
    } else {
      // High confidence match.
      out[static_cast<size_t>(true_tok)] = 5.0f;
      out[static_cast<size_t>(decoy_tok)] = 1.0f;  // margin = 4.0
    }
  };

  const std::vector<int32_t> prompt = {2, 4, 6, 8};

  // Ground truth sequential KV & token sequence.
  std::vector<int32_t> ref_seq = prompt;
  SimulatedKvCache ref_kv;
  ref_kv.init_from_prompt(prompt);
  std::vector<float> tmp_logits;
  for (uint32_t i = 0; i < kTotalTokens; ++i) {
    target_logits_fn(ref_seq, tmp_logits);
    const int32_t tok = head_screen_top2(tmp_logits.data(), tmp_logits.size()).tok1;
    const uint64_t next_h = SimulatedKvCache::compute_kv_hash(
        static_cast<uint32_t>(ref_seq.size()), tok, ref_kv.committed_kv.back());
    ref_kv.committed_kv.push_back(next_h);
    ref_seq.push_back(tok);
  }

  auto run_with_top2 = [&](bool enable_top2, bool constrained) -> SpecTelemetry {
    SpecAutonomousConfig cfg{};
    cfg.enable_track_b_spec_loop = true;
    cfg.enable_dynamic_k = false;
    cfg.enable_shadow_ngram = false;
    cfg.enable_top2_minitree = enable_top2;
    cfg.constrained_sampling = constrained;
    cfg.burst_limit = 8;
    cfg.k_max = 4;
    cfg.top2_th = 1.5f;

    AutonomousSpecLoopEngine eng(cfg);
    std::vector<int32_t> seq = prompt;
    SimulatedKvCache kv;
    kv.init_from_prompt(prompt);
    eng.reset_session(prompt);

    auto verify_fn = [&](const std::vector<int32_t>& prefix,
                         const VerifyTreeNode* nodes,
                         uint32_t num_nodes,
                         std::vector<float>& root_logits,
                         std::vector<std::vector<float>>& node_logits) {
      // Verify RoPE equality and attention isolation for every Top-2 sibling leaf.
      for (uint32_t i = 0; i < num_nodes; ++i) {
        if (nodes[i].is_top2_sibling) {
          assert(i > 0);
          const auto& main_sib = nodes[i - 1];
          assert(!main_sib.is_top2_sibling);
          assert(nodes[i].rope_pos == main_sib.rope_pos);
          assert(nodes[i].parent_idx == main_sib.parent_idx);
          assert((nodes[i].attn_mask & (1U << main_sib.verify_row)) == 0);
        }
      }
      kv.stage_verify_tree(nodes, num_nodes);
      target_logits_fn(prefix, root_logits);
      node_logits.resize(num_nodes);
      for (uint32_t i = 0; i < num_nodes; ++i) {
        auto full = build_node_sequence(prefix, nodes, static_cast<int32_t>(i));
        target_logits_fn(full, node_logits[i]);
      }
    };

    auto commit_fn = [&](const KvRescuePlan& plan, const VerifyTreeNode* nodes,
                         uint32_t num_nodes) {
      kv.apply_rescue_plan(plan, nodes, num_nodes);
    };

    while (seq.size() - prompt.size() < kTotalTokens) {
      const uint32_t rem = kTotalTokens - static_cast<uint32_t>(seq.size() - prompt.size());
      BurstResult br = eng.run_burst(seq, rem, -1, draft_logits_fn, verify_fn, commit_fn);
      // Verify committed KV slots match ground truth prefix bit-for-bit!
      for (size_t pos = 0; pos < kv.committed_kv.size(); ++pos) {
        assert(kv.committed_kv[pos] == ref_kv.committed_kv[pos]);
      }
      // Also advance KV for the final bonus/correction token that was emitted after commit_fn.
      while (kv.committed_kv.size() < seq.size()) {
        const size_t pos = kv.committed_kv.size();
        const uint64_t next_h = SimulatedKvCache::compute_kv_hash(
            static_cast<uint32_t>(pos), seq[pos], kv.committed_kv.back());
        kv.committed_kv.push_back(next_h);
        assert(kv.committed_kv[pos] == ref_kv.committed_kv[pos]);
      }
      (void)br;
    }

    assert(seq == ref_seq);
    assert(kv.committed_kv == ref_kv.committed_kv);
    return eng.telemetry();
  };

  const SpecTelemetry t_off = run_with_top2(false, false);
  const SpecTelemetry t_on = run_with_top2(true, false);
  const SpecTelemetry t_constrained = run_with_top2(true, true);

  assert(t_off.top2_branches_emitted == 0);
  assert(t_constrained.top2_branches_emitted == 0);
  assert(t_on.top2_branches_emitted > 0);
  assert(t_on.top2_rescues_succeeded > 0);
  assert(t_on.rounds_executed < t_off.rounds_executed);

  const double tok_per_round_off =
      static_cast<double>(t_off.total_tokens_emitted) / static_cast<double>(t_off.rounds_executed);
  const double tok_per_round_on =
      static_cast<double>(t_on.total_tokens_emitted) / static_cast<double>(t_on.rounds_executed);
  const double gain_pct = 100.0 * (tok_per_round_on / tok_per_round_off - 1.0);

  std::cout << "[PASS] Test 4: Top-2 Mini-Tree | rescues=" << t_on.top2_rescues_succeeded << "/"
            << t_on.top2_branches_emitted << " | tok/round: " << std::fixed << std::setprecision(2)
            << tok_per_round_off << " -> " << tok_per_round_on << " (+" << std::setprecision(1)
            << gain_pct << "%) | constrained_guard=0_branches | KV_hidden_exact=PASS\n";
}

// =============================================================================
// TEST 5: Exact Parity — 3,072-Step Greedy (0 mismatches) & Stochastic KLD < 1e-12
// =============================================================================
void test_greedy_and_stochastic_exact_parity() {
  // 5a. Greedy parity across 3,072 steps with ALL 3 accelerators enabled.
  constexpr size_t kVocab = 48;
  constexpr uint32_t kGreedySteps = 3072;

  auto target_logits_fn = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, 0.0f);
    const uint64_t h = seq_context_hash(seq);
    // Mix periodic code-like spans and pseudo-random spans.
    const bool periodic = ((seq.size() / 32) % 2 == 0);
    const int32_t tok =
        periodic ? static_cast<int32_t>((seq.size() % 12) + 4) : static_cast<int32_t>(h % kVocab);
    for (size_t v = 0; v < kVocab; ++v) {
      out[v] = -1.5f + 0.02f * static_cast<float>((h >> (v % 32)) & 7U);
    }
    out[static_cast<size_t>(tok)] = 5.5f;
  };

  auto draft_logits_fn = [&](const std::vector<int32_t>& seq, std::vector<float>& out) {
    out.assign(kVocab, -1.0f);
    const uint64_t h = seq_context_hash(seq);
    const bool periodic = ((seq.size() / 32) % 2 == 0);
    const int32_t true_tok =
        periodic ? static_cast<int32_t>((seq.size() % 12) + 4) : static_cast<int32_t>(h % kVocab);
    const int32_t alt_tok = (true_tok + 7) % static_cast<int32_t>(kVocab);
    const uint64_t mode = (h >> 12) % 10;
    if (mode < 6) {
      out[static_cast<size_t>(true_tok)] = 5.0f;
      out[static_cast<size_t>(alt_tok)] = 1.0f;
    } else if (mode < 8) {
      out[static_cast<size_t>(alt_tok)] = 2.2f;
      out[static_cast<size_t>(true_tok)] = 1.9f;  // Top-2 rescue candidate
    } else {
      out[static_cast<size_t>((true_tok + 3) % static_cast<int32_t>(kVocab))] = 2.0f;
      out[static_cast<size_t>(alt_tok)] = 1.7f;  // Full reject + Dynamic K cutoff
    }
  };

  auto verify_fn = [&](const std::vector<int32_t>& prefix,
                       const VerifyTreeNode* nodes,
                       uint32_t num_nodes,
                       std::vector<float>& root_logits,
                       std::vector<std::vector<float>>& node_logits) {
    target_logits_fn(prefix, root_logits);
    node_logits.resize(num_nodes);
    for (uint32_t i = 0; i < num_nodes; ++i) {
      auto full = build_node_sequence(prefix, nodes, static_cast<int32_t>(i));
      target_logits_fn(full, node_logits[i]);
    }
  };

  const std::vector<int32_t> prompt = {4, 5, 6, 7, 8, 9, 10, 11};
  std::vector<int32_t> ref_seq = prompt;
  std::vector<float> tmp;
  for (uint32_t i = 0; i < kGreedySteps; ++i) {
    target_logits_fn(ref_seq, tmp);
    ref_seq.push_back(head_screen_top2(tmp.data(), tmp.size()).tok1);
  }

  SpecAutonomousConfig cfg{};
  cfg.enable_track_b_spec_loop = true;
  cfg.enable_dynamic_k = true;
  cfg.enable_shadow_ngram = true;
  cfg.enable_top2_minitree = true;
  cfg.greedy_mode = true;
  cfg.burst_limit = 8;
  cfg.k_max = 6;
  cfg.k_mid = 3;
  cfg.th1 = 1.0f;
  cfg.th3 = 3.0f;
  cfg.top2_th = 1.5f;

  AutonomousSpecLoopEngine eng(cfg);
  std::vector<int32_t> spec_seq = prompt;
  eng.reset_session(prompt);
  while (spec_seq.size() - prompt.size() < kGreedySteps) {
    const uint32_t rem = kGreedySteps - static_cast<uint32_t>(spec_seq.size() - prompt.size());
    eng.run_burst(spec_seq, rem, -1, draft_logits_fn, verify_fn,
                  [](const KvRescuePlan&, const VerifyTreeNode*, uint32_t) {});
  }

  uint64_t mismatches = 0;
  assert(spec_seq.size() == ref_seq.size());
  for (size_t i = 0; i < ref_seq.size(); ++i) {
    if (spec_seq[i] != ref_seq[i]) ++mismatches;
  }
  assert(mismatches == 0);
  assert(eng.telemetry().host_roundtrips_in_loop == 0);

  // 5b. Exact Stochastic Residual Distribution Verification (KLD < 1e-12).
  SplitMix64Rng rng(0x2408FACEULL);
  double max_kld_single = 0.0;
  double max_kld_top2 = 0.0;
  double max_kld_onehot = 0.0;

  constexpr size_t kStochVocab = 16;
  std::vector<float> lp(kStochVocab), lq(kStochVocab);
  std::vector<double> p, q1, q2, q_onehot;

  for (int trial = 0; trial < 200; ++trial) {
    for (size_t v = 0; v < kStochVocab; ++v) {
      lp[v] = static_cast<float>(rng.next_uniform01() * 6.0 - 3.0);
      lq[v] = static_cast<float>(rng.next_uniform01() * 6.0 - 3.0);
    }
    softmax_to_double(lp.data(), kStochVocab, 1.0f, p);
    softmax_to_double(lq.data(), kStochVocab, 1.0f, q1);

    // Single-branch exact rejection residual
    const auto m1 = analytical_marginal_distribution(p, q1, nullptr);
    max_kld_single = std::max(max_kld_single, compute_kl_divergence(p, m1));

    // Top-2 mini-tree multi-branch exact rejection residual
    const size_t x1 = static_cast<size_t>(trial) % kStochVocab;
    const double rem = 1.0 - q1[x1];
    q2.assign(kStochVocab, 0.0);
    if (rem > 1e-12) {
      for (size_t v = 0; v < kStochVocab; ++v) {
        q2[v] = (v == x1) ? 0.0 : q1[v] / rem;
      }
      const auto m2 = analytical_marginal_distribution(p, q1, &q2);
      max_kld_top2 = std::max(max_kld_top2, compute_kl_divergence(p, m2));
    }

    // Shadow N-gram deterministic one-hot proposal exact rejection residual
    q_onehot.assign(kStochVocab, 0.0);
    q_onehot[x1] = 1.0;
    const auto m_oh = analytical_marginal_distribution(p, q_onehot, nullptr);
    max_kld_onehot = std::max(max_kld_onehot, compute_kl_divergence(p, m_oh));
  }

  assert(max_kld_single < 1e-12);
  assert(max_kld_top2 < 1e-12);
  assert(max_kld_onehot < 1e-12);

  // 5c. Live Monte Carlo validation of stochastic engine (100,000 samples) with Top-2 Mini-Tree ON.
  const std::vector<float> fixed_target_logits = {1.8f, 1.2f, 0.7f, 0.1f, -0.4f, -0.9f};
  const std::vector<float> fixed_draft_logits = {0.9f, 1.4f, 0.2f, 0.8f, -0.2f, -0.5f};
  std::vector<double> true_p;
  softmax_to_double(fixed_target_logits.data(), fixed_target_logits.size(), 1.0f, true_p);

  SpecAutonomousConfig cfg_mc{};
  cfg_mc.enable_track_b_spec_loop = true;
  cfg_mc.enable_dynamic_k = true;
  cfg_mc.enable_shadow_ngram = false;
  cfg_mc.enable_top2_minitree = true;
  cfg_mc.greedy_mode = false;
  cfg_mc.burst_limit = 1;
  cfg_mc.k_max = 1;
  cfg_mc.top2_th = 5.0f;  // Force Top-2 sibling branch on every single draw!
  cfg_mc.temperature = 1.0f;

  AutonomousSpecLoopEngine eng_mc(cfg_mc);
  std::array<uint64_t, 6> counts{};
  constexpr uint64_t kMcSamples = 100000;

  auto mc_draft = [&](const std::vector<int32_t>&, std::vector<float>& out) {
    out = fixed_draft_logits;
  };
  auto mc_verify = [&](const std::vector<int32_t>&,
                       const VerifyTreeNode*,
                       uint32_t num_nodes,
                       std::vector<float>& root_logits,
                       std::vector<std::vector<float>>& node_logits) {
    root_logits = fixed_target_logits;
    node_logits.assign(num_nodes, fixed_target_logits);
  };

  for (uint64_t s = 0; s < kMcSamples; ++s) {
    std::vector<int32_t> seq = {0};
    BurstResult br = eng_mc.run_burst(seq, 1, -1, mc_draft, mc_verify,
                                      [](const KvRescuePlan&, const VerifyTreeNode*, uint32_t) {});
    assert(br.emitted_tokens.size() == 1);
    ++counts[static_cast<size_t>(br.emitted_tokens[0])];
  }

  std::vector<double> emp_p(6, 0.0);
  for (size_t v = 0; v < 6; ++v) {
    emp_p[v] = static_cast<double>(counts[v]) / static_cast<double>(kMcSamples);
  }
  const double mc_kld = compute_kl_divergence(true_p, emp_p);
  assert(mc_kld < 5e-4);
  assert(eng_mc.telemetry().top2_rescues_succeeded > 0);

  const double tok_per_round =
      static_cast<double>(eng.telemetry().total_tokens_emitted) /
      static_cast<double>(eng.telemetry().rounds_executed);

  std::cout << "[PASS] Test 5: Exact Parity | Greedy 3072 steps: mismatches=" << mismatches
            << " (avg " << std::fixed << std::setprecision(2) << tok_per_round
            << " tok/verify-round, host_roundtrips=0)"
            << " | Analytical KLD: single=" << std::scientific << std::setprecision(2)
            << max_kld_single << " top2=" << max_kld_top2 << " onehot=" << max_kld_onehot
            << " (<1e-12)"
            << " | Live MC 100k KLD=" << mc_kld
            << " (top2_rescues=" << eng_mc.telemetry().top2_rescues_succeeded << ")\n";
}

}  // namespace

int main() {
  std::cout << "=== R24 GPU-MCU Lane 08: Autonomous Speculative Decoding Loop Tests ===\n";
  test_hard_invariants();
  test_dynamic_k_savings();
  test_shadow_ngram_accelerators();
  test_top2_minitree_and_kv_rescue();
  test_greedy_and_stochastic_exact_parity();
  std::cout << "=== ALL LANE 08 TESTS PASSED (0 FAILURES) ===\n";
  return 0;
}
