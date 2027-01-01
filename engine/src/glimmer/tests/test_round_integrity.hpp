#pragma once

#include "../glimmer_dflash2_speculative.hpp"
#include "../glimmer_history_proposal.hpp"
#include "../glimmer_generation_integrity.hpp"
#include "../glimmer_flash_prefill_swa.hpp"
#include "../hip/glimmer_df2_draft_fused_gfx1101.hpp"
#include <unistd.h>
#include "../hip/glimmer_dp4a_pp_gfx1101.cuh"
#include <cassert>
#include <limits>

inline void test_glimmer_round_integrity() {
  using namespace strata::glimmer;
  using namespace dflash2;
  // Packed i8 dot is a wrapping i32 machine operation, including at the rails.
  assert(hip_dp4a::dot4_i8(0x01010101, 0x01010101, INT32_MAX) == INT32_MIN + 3);
  assert(hip_dp4a::dot4_i8(-1, 0x01010101, INT32_MIN) == INT32_MAX - 3);
  uint32_t x = 0, y = 0;
  assert(hip_dp4a::compute_dp4a_prefill_grid(INT64_MAX, INT64_MAX, INT64_MAX, INT64_MAX, x, y));
  assert(x == 1 && y == 1);
  assert(!hip_dp4a::compute_dp4a_prefill_grid(INT64_MAX, 1, 1, 1, x, y));
  for (bool pinned : {false,true}) for (bool enqueued : {false,true})
    for (bool done : {false,true}) for (int32_t id : {-1,0,7,8}) {
      int32_t out[]{6,6}, staging[]{5,5};
      int retired = 0;
      bool ok = generation_integrity::read_ids(out, pinned ? staging : nullptr, 8,
          [&](int32_t* dst, size_t size) {
            assert(size == sizeof(out));
            if (enqueued) { dst[0]=2; dst[1]=id; }
            return enqueued;
          }, [&]{ ++retired; return done; });
      assert(retired == 1 && ok == (enqueued && done && id >= 0 && id < 8));
      if (ok) assert(out[0] == 2 && out[1] == id);
    }
  // Selector bypass must not read gate or codebooks.
  int32_t top_ids[32]{}, picked[3]{};
  top_ids[0] = 9; top_ids[16] = 8;
  df2_hip::df2_selector_walk_w32_vec8_host(nullptr,top_ids,nullptr,nullptr,nullptr,7,2,256,0,picked);
  assert(picked[0] == 7 && picked[1] == 9 && picked[2] == 8);
  // Exercise binary framing, stale/truncated input and a real failed flush.
  char path[] = "/tmp/strata-glimmer-rows-XXXXXX";
  int fd = mkstemp(path);
  assert(fd != -1); close(fd);
  std::array<float,3> payload{1,2,3};
  using generation_integrity::append_logits;
  assert(append_logits(path,3,0,1,payload) && append_logits(path,3,1,1,payload));
  assert(!append_logits(path,3,1,1,payload));
  assert(truncate(path, 9) == 0 && !append_logits(path,3,2,1,payload));
  assert(!append_logits("/dev/full",3,0,1,payload));
  unlink(path);
  using namespace flash_prefill;
  static_assert(ceil_div_u32(UINT32_MAX, UINT32_MAX) == 1);
  // Count the actual allowed keys in every tile. This is deliberately not
  // expressed in terms of the interval formula under test.
  for (uint32_t bc : {1U,3U,8U,64U}) for (uint32_t keys : {1U,7U,8U,31U,65U})
    for (bool causal : {false,true}) for (uint32_t window : {0U,1U,7U,64U})
      for (uint32_t first : {0U,3U,31U,63U,123U}) {
        FlashPrefillConfig cfg; cfg.bc = bc; cfg.causal = causal; cfg.swa_window = window;
        const uint32_t n = ceil_div_u32(keys,bc);
        const auto span = active_tile_span(first,first+3,keys,n,cfg);
        for (uint32_t kt=0; kt<n; ++kt) {
          bool live = false;
          for (uint32_t k=kt*bc; k<std::min(keys,(kt+1)*bc); ++k)
            for (uint32_t q=first; q<=first+3; ++q) live |= is_position_allowed(q,k,cfg);
          assert(live == (kt >= span.begin && kt < span.end));
        }
      }
  FlashPrefillConfig huge;
  huge.num_q_heads = huge.num_kv_heads = (1U<<31); huge.head_dim = 4;
  assert(!flash_prefill::detail::validate_buffers({},{},{},{},{},1U<<31,1U<<31,huge));
  DraftBlock draft{};
  draft.draft_len = 1;
  draft.tokens[0] = 2;
  DraftSamplingParams sp;
  std::array<float,3> p{0.7f, 0.3f, 0.0f};
  std::array<std::span<const float>,2> rows{p,p};
  std::mt19937_64 rng(55);
  const auto before = rng;
  rows[1] = {};
  assert(verify_block_lossless(17, draft, rows, sp, rng).committed_len == 17);
  assert(before == rng);
  rows[1] = p;
  assert(verify_block_lossless(UINT32_MAX, draft, rows, sp, rng).committed_len == UINT32_MAX);
  assert(before == rng);
  // First occurrence defines the sparse proposal even if its probability
  // is non-positive. Compare using identical random streams.
  DraftBlock ref = draft;
  auto& dup = draft.proposal_dists[0];
  dup.count = 3; dup.token_ids = {0,0,1}; dup.probs = {0.0f,0.7f,0.3f};
  ref.proposal_dists[0].count = 1;
  ref.proposal_dists[0].token_ids[0] = 1;
  ref.proposal_dists[0].probs[0] = 0.3f;
  for (int i=0; i<256; ++i) {
    std::mt19937_64 a(i), b(i);
    assert(verify_block_lossless(17, draft, rows, sp, a).bonus_token ==
           verify_block_lossless(17, ref, rows, sp, b).bonus_token);
  }
  // A sampled draft outside the target vocabulary has p=0, not a license
  // to return target argmax. The residual here has support exactly {1}.
  draft.tokens[0]=99; dup.count=2; dup.token_ids={99,0};
  dup.probs={0.25f,0.75f}; sp.temperature=1;
  for(uint64_t seed=0;seed<8;++seed) {
    std::mt19937_64 draw(seed);
    assert(verify_block_lossless(0,draft,rows,sp,draw).bonus_token==1);
  }
  AdaptiveSpecController::Config ac; ac.max_draft_len=3; ac.probe_draft_len=3;
  AdaptiveSpecController limit(ac);
  limit.set_regime(SpecRegime::kChat); limit.set_regime(SpecRegime::kCoder);
  assert(limit.next_draft_len()<=3);
  ac.ema_alpha=1; ac.cooldown_steps=4;
  AdaptiveSpecController shadow(ac);
  shadow.observe(3,0,40,1); assert(shadow.next_draft_len()==0);
  // The actual controller's bypass activates the shadow subsystem.
  const int32_t good[]{4,5};
  const char* previous=std::getenv("STRATA_NGRAM_HYBRID_CTRL");
  const std::string saved=previous ? previous : "";
  ::setenv("STRATA_NGRAM_HYBRID_CTRL","1",1);
  const int32_t partial[]{4,6};
  shadow.record_ngram_shadow(good,2);
  assert(!shadow.check_ngram_shadow_resume(partial,2));
  shadow.record_ngram_shadow(good,2);
  assert(!shadow.check_ngram_shadow_resume(partial,2));
  shadow.record_ngram_shadow(good,2);
  assert(shadow.check_ngram_shadow_resume(good,2) && !shadow.is_bypassed());
  if(previous) ::setenv("STRATA_NGRAM_HYBRID_CTRL",saved.c_str(),1);
  else ::unsetenv("STRATA_NGRAM_HYBRID_CTRL");
  HistoryProposal history(true, {1,2,3}, 4);
  std::array<int32_t,17> too_wide{};
  assert(history.commit(too_wide, too_wide) == 0);
}
