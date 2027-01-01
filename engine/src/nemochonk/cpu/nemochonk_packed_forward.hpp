#pragma once

#include "../nemochonk_backend.hpp"
#include "../nemochonk_loop.hpp"
#include "nemochonk_packed_gguf_matrix.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <variant>
#include <vector>

namespace strata::nemochonk::cpu {

// Explicit semantic plan supplied by a model adapter. The runner does not
// infer an arbitrary model's recurrence, residual semantics or weights
// from names. It executes real CPU operators on the supplied resident
// matrices, and never substitutes canned/synthetic logits or disk loads.
struct PackedCpuLayerBinding {
  std::variant<GdpStepWeights,DsaStepWeights,MoeStepWeights,DenseFfnWeights> op;
  std::span<const float> norm;
  uint32_t read_stream=0;
  std::span<const float> mix;
  std::span<const float> inject;
  bool shortcut_from_previous_mixer=false;
};

struct PackedCpuForwardPlan {
  PackedGgufCpuMatrixView embedding,head;
  std::span<const PackedCpuLayerBinding> layers;
  std::span<const float> final_norm,head_bias;
  uint32_t final_read_stream=0;
};

// Borrowed immutable plan/weights/backend; the owner must keep them alive.
// Reconfigure/reset after a nonrecoverable operator error. An active
// speculative transaction is append-only and can always be undone.
class PackedCpuForwardRunner {
 public:
  PackedCpuForwardRunner(CpuNemoChonkBackend& backend,const PackedCpuForwardPlan& plan,
                         uint32_t token_tile=8)
    :backend_(&backend),plan_(&plan),cursor_(backend.current_seq_len()),
     limit_(backend.stats().max_context_tokens),token_tile_(std::max(1U,token_tile)) {
    valid_=validate();
    need_previous_mixer_=std::any_of(plan.layers.begin(),plan.layers.end(),
      [](const PackedCpuLayerBinding& l){return l.shortcut_from_previous_mixer;});
  }
  PackedCpuForwardRunner(const PackedCpuForwardRunner&)=delete;
  PackedCpuForwardRunner& operator=(const PackedCpuForwardRunner&)=delete;
  ~PackedCpuForwardRunner(){abort_speculative();}

  bool valid() const noexcept {return valid_&&!failed_;}
  uint32_t position() const noexcept {return cursor_;}
  uint64_t head_rows_projected() const noexcept {return head_rows_projected_;}
  uint64_t replayed_tokens() const noexcept {return replayed_tokens_;}

  void reset() {
    abort_speculative();
    backend_->reset_state();
    cursor_=0;failed_=false;head_rows_projected_=replayed_tokens_=0;
  }

  bool forward_tokens(uint32_t start,std::span<const TokenId> tokens,bool all_logits,
                      std::vector<float>& logits) {
    return forward_impl(start,tokens,all_logits,&logits);
  }

 private:
  bool forward_impl(uint32_t start,std::span<const TokenId> tokens,bool all_logits,
                    std::vector<float>* logits) {
    if(!valid()||(!logits&&mark_active_)||tokens.empty()||start!=cursor_||cursor_>limit_||
       tokens.size()>limit_-cursor_||
       (backend_->dims().num_dsa_layers&&backend_->current_seq_len()!=cursor_))return false;
    const auto& dims=backend_->dims();
    for(TokenId t:tokens)if(t>=dims.vocab_size)return false;
    const size_t count=!logits?0U:(all_logits?tokens.size():1U);
    if(count>std::numeric_limits<size_t>::max()/dims.dim||
       count>std::numeric_limits<size_t>::max()/dims.vocab_size)return false;
    if(mark_active_&&(!pending_.empty()||tokens.size()!=expected_verify_))return false;
    bool entered_operator=false;
    try {
      // Allocate every output/scratch extent before entering the recurrent
      // operators. A prefill chunk needs only its final normalized row.
      prepare_scratch();
      hidden_batch_.resize(count*dims.dim);
      if(logits)logits->resize(count*dims.vocab_size);
      if(mark_active_)pending_.assign(tokens.begin(),tokens.end());
      // The tile controls CPU scratch, not the maximum admitted context.
      // Each recurrent layer advances causally within the tile. The same
      // immutable weights are decoded/reused across consecutive inputs.
      const size_t tile=std::min<size_t>(tokens.size(),token_tile_);
      if(tile>1)prepare_tile(tile);
      for(size_t i=0;i<tokens.size();) {
        const size_t n=std::min(tile,tokens.size()-i);
        float* head_input=!logits?nullptr:all_logits?hidden_batch_.data()+i*dims.dim:
                          (i+n==tokens.size()?hidden_batch_.data():nullptr);
        entered_operator=true;
        if(n==1) {
          if(!execute_token(tokens[i],head_input))return fail_forward();
        }else if(!execute_tile(tokens.subspan(i,n),head_input,all_logits))return fail_forward();
        i+=n;
      }
      // Decode each head matrix row once for a multi-token verification.
      if(logits&&!backend_->lm_head_logits_packed_batch(hidden_batch_,plan_->head,plan_->head_bias,*logits))
        return fail_forward();
      head_rows_projected_+=count;
      return true;
    }catch(const std::bad_alloc&) {
      if(!entered_operator&&!mark_active_)return false; // retry smaller chunk; backend unchanged
      return fail_forward();
    }catch(const std::length_error&) {
      if(!entered_operator&&!mark_active_)return false;
      return fail_forward();
    }
  }

 public:
  bool begin_speculative(uint32_t pos,uint32_t drafts) {
    if(!valid()||mark_active_||pos!=cursor_||drafts==UINT32_MAX)return false;
    const uint32_t verify=drafts+1;
    if(cursor_>limit_||verify>limit_-cursor_||
       (backend_->dims().num_dsa_layers&&backend_->current_seq_len()!=cursor_))return false;
    try {pending_.clear();pending_.reserve(verify);}
    catch(const std::bad_alloc&){return false;}
    catch(const std::length_error&){return false;}
    if(!backend_->begin_append_checkpoint())return false;
    mark_start_=pos;expected_verify_=verify;mark_active_=true;
    return true;
  }

  bool finish_speculative(uint32_t target) {
    if(!valid()||!mark_active_||target<mark_start_||target>cursor_||
       target-mark_start_>pending_.size())return false;
    if(target==cursor_) {
      if(!backend_->commit_append_checkpoint())return false;
      mark_active_=false;pending_.clear();return true;
    }
    const uint32_t keep=target-mark_start_;
    if(!backend_->rollback_append_checkpoint())return false;
    cursor_=mark_start_;mark_active_=false;
    // Exact partial acceptance: replay only accepted input tokens, never
    // repeat output-head GEMVs for state reconstruction.
    try {
      const uint32_t max_tile=std::min(token_tile_,keep);
      if(max_tile>1)prepare_tile(max_tile);
      for(uint32_t i=0;i<keep;) {
        const uint32_t n=std::min(max_tile,keep-i);
        const bool ok=n==1?execute_token(pending_[i],nullptr):
           execute_tile(std::span<const TokenId>(pending_).subspan(i,n),nullptr,false);
        if(!ok){failed_=true;pending_.clear();return false;}
        replayed_tokens_+=n;i+=n;
      }
    }catch(const std::bad_alloc&){failed_=true;pending_.clear();return false;}
     catch(const std::length_error&){failed_=true;pending_.clear();return false;}
    pending_.clear();
    return true;
  }

  void abort_speculative() noexcept {
    if(mark_active_) {
      if(backend_->rollback_append_checkpoint())cursor_=mark_start_;
      else failed_=true;
      mark_active_=false;pending_.clear();
    }
  }

  // Loop integration uses real logits. A drafter, tokenizer and any
  // prefix-state storage are separate explicit callbacks supplied by its
  // owner; no fabricated neural draft/prefix restore is advertised.
  NemoChonkBackend loop_hooks() {
    NemoChonkBackend result{};
    result.prefill_state_only=[this](uint32_t pos,std::span<const TokenId> ids) {
      return forward_impl(pos,ids,false,nullptr);
    };
    result.step_forward=[this](uint32_t pos,std::span<const TokenId> ids,bool all,std::vector<std::vector<float>>& out) {
      const size_t n=all?ids.size():1U,v=backend_->dims().vocab_size;
      if(!valid()||ids.empty()||pos!=cursor_||cursor_>limit_||ids.size()>limit_-cursor_||
         n>SIZE_MAX/v)return false;
      // The loop's owning output rows are allocated before recurrence,
      // rather than discovering a second allocation failure after commit.
      try {
        out.resize(n);
        for(auto& row:out)row.resize(v);
      }catch(const std::bad_alloc&){return false;}
       catch(const std::length_error&){return false;}
      // AR and terminal-only prefill: project directly into the caller's
      // owning row. Multi-row verification still shares one batched head.
      if(n==1)return forward_tokens(pos,ids,all,out.front());
      if(!forward_tokens(pos,ids,all,hook_flat_))return false;
      for(size_t i=0;i<n;++i)std::copy_n(hook_flat_.data()+i*v,v,out[i].data());
      return true;
    };
    result.begin_speculative=[this](uint32_t p,uint32_t k){return begin_speculative(p,k);};
    result.rollback_state=[this](uint32_t p){return finish_speculative(p);};
    result.commit_speculative=[this]{return finish_speculative(cursor_);};
    result.abort_speculative=[this]{abort_speculative();};
    return result;
  }

 private:
  bool validate() const {
    const auto& d=backend_->dims();
    if(!d.validate()||!limit_||
       !plan_->embedding.valid()||plan_->embedding.rows()!=d.vocab_size||plan_->embedding.cols()!=d.dim||
       !plan_->head.valid()||plan_->head.rows()!=d.vocab_size||plan_->head.cols()!=d.dim||
       plan_->layers.size()!=d.num_sublayers||plan_->final_read_stream>=d.wide_residuals||
       (!plan_->final_norm.empty()&&plan_->final_norm.size()!=d.dim)||
       (!plan_->head_bias.empty()&&plan_->head_bias.size()!=d.vocab_size))return false;
    bool have_mixer=false;
    for(size_t i=0;i<plan_->layers.size();++i) {
      const auto& l=plan_->layers[i];
      constexpr char ids[]={'M','*','E','-'};
      if(l.op.valueless_by_exception()||ids[l.op.index()]!=d.hybrid_pattern[i]||
         l.read_stream>=d.wide_residuals||(!l.norm.empty()&&l.norm.size()!=d.dim)||
         (!l.mix.empty()&&l.mix.size()!=size_t(d.wide_residuals)*d.wide_residuals)||
         (!l.inject.empty()&&l.inject.size()!=d.wide_residuals)||
         (l.shortcut_from_previous_mixer&&(!have_mixer||l.op.index()!=2)))return false;
      have_mixer|=l.op.index()<2;
    }
    return true;
  }

  void prepare_scratch() {
    const auto& d=backend_->dims();
    streams_.resize(size_t(d.wide_residuals)*d.dim);
    normed_.resize(d.dim);update_.resize(d.dim);
    if(need_previous_mixer_)previous_mixer_.resize(d.dim);
  }

  void prepare_tile(size_t count) {
    const auto& d=backend_->dims();
    const size_t step=size_t(d.wide_residuals)*d.dim;
    if(count>SIZE_MAX/step)throw std::length_error("Packed tile scratch extent");
    streams_tile_.resize(count*step);normed_tile_.resize(count*d.dim);
    update_tile_.resize(count*d.dim);
    if(need_previous_mixer_)previous_mixer_tile_.resize(count*d.dim);
  }

  bool execute_tile(std::span<const TokenId> tokens,float* head_input,bool all_logits) {
    const auto& d=backend_->dims();
    const size_t n=tokens.size(),span=size_t(d.wide_residuals)*d.dim;
    auto streams=std::span<float>(streams_tile_).first(n*span);
    auto norm=std::span<float>(normed_tile_).first(n*d.dim);
    auto update=std::span<float>(update_tile_).first(n*d.dim);
    // Decode into the existing activation tile (no extra embedding batch).
    if(!plan_->embedding.gather_rows(tokens,norm))return false;
    for(size_t t=0;t<n;++t)
      for(uint32_t s=0;s<d.wide_residuals;++s)
        std::copy_n(norm.data()+t*d.dim,d.dim,streams.data()+t*span+size_t(s)*d.dim);
    uint32_t gdp=0,dsa=0,moe=0;
    for(const auto& l:plan_->layers) {
      for(size_t t=0;t<n;++t)
        if(!backend_->rmsnorm(streams.data()+t*span+size_t(l.read_stream)*d.dim,
               l.norm.empty()?nullptr:l.norm.data(),norm.data()+t*d.dim,d.dim,d.rms_eps))return false;
      auto dest=need_previous_mixer_&&l.op.index()<2
          ?std::span<float>(previous_mixer_tile_).first(n*d.dim):update;
      switch(l.op.index()) {
        case 0:
          if(!backend_->gdp_linear_batch(gdp++,norm,std::get<GdpStepWeights>(l.op),dest))return false;
          break;
        case 1:
          if(!backend_->dsa_sparse_mqa_batch(dsa++,cursor_,norm,std::get<DsaStepWeights>(l.op),dest))return false;
          break;
        case 2:{
          const auto& w=std::get<MoeStepWeights>(l.op);
          const auto shortcut=l.shortcut_from_previous_mixer?
            std::span<const float>(previous_mixer_tile_).first(n*d.dim):std::span<const float>{};
          if(!backend_->moe_512_top10_batch(moe++,norm,w,shortcut,update))return false;
          break;
        }
        case 3:
          if(!backend_->dense_ffn_batch(norm,std::get<DenseFfnWeights>(l.op),update))return false;
          break;
        default:return false;
      }
      for(size_t t=0;t<n;++t)
        if(!backend_->wide_residual_mix(streams.data()+t*span,d.wide_residuals,dest.data()+t*d.dim,
                            l.mix.empty()?nullptr:l.mix.data(),l.inject.empty()?nullptr:l.inject.data(),d.dim))return false;
    }
    if(head_input) {
      for(size_t t=all_logits?0:n-1;t<n;++t)
        if(!backend_->rmsnorm(streams.data()+t*span+size_t(plan_->final_read_stream)*d.dim,
              plan_->final_norm.empty()?nullptr:plan_->final_norm.data(),
              head_input+(all_logits?t*d.dim:0),d.dim,d.rms_eps))return false;
    }
    cursor_+=static_cast<uint32_t>(n);
    return true;
  }

  bool execute_token(TokenId token,float* head_input) {
    const auto& d=backend_->dims();
    // Stream zero is the embedding destination; broadcast only to siblings.
    if(!plan_->embedding.decode_row(token,std::span<float>(streams_).first(d.dim)))return false;
    for(uint32_t s=1;s<d.wide_residuals;++s)
      std::copy_n(streams_.data(),d.dim,streams_.data()+size_t(s)*d.dim);
    uint32_t gdp=0,dsa=0,moe=0;
    for(const auto& l:plan_->layers) {
      if(!backend_->rmsnorm(streams_.data()+size_t(l.read_stream)*d.dim,l.norm.empty()?nullptr:l.norm.data(),
                            normed_.data(),d.dim,d.rms_eps))return false;
      bool ok=false;
      float* dest=need_previous_mixer_&&l.op.index()<2?previous_mixer_.data():update_.data();
      switch(l.op.index()) {
        case 0:ok=backend_->gdp_linear_step(gdp++,normed_.data(),std::get<GdpStepWeights>(l.op),dest);break;
        case 1:ok=backend_->dsa_sparse_mqa_step(dsa++,cursor_,normed_.data(),std::get<DsaStepWeights>(l.op),dest);break;
        case 2:{
          auto w=std::get<MoeStepWeights>(l.op);
          if(l.shortcut_from_previous_mixer)w.shortcut_residual=previous_mixer_.data();
          ok=backend_->moe_512_top10_step(moe++,normed_.data(),w,update_.data());
          break;
        }
        case 3:ok=backend_->dense_ffn_step(normed_.data(),std::get<DenseFfnWeights>(l.op),update_.data());break;
        default:return false;
      }
      if(!ok)return false;
      if(!backend_->wide_residual_mix(streams_.data(),d.wide_residuals,dest,
         l.mix.empty()?nullptr:l.mix.data(),l.inject.empty()?nullptr:l.inject.data(),d.dim))return false;
    }
    if(head_input&&!backend_->rmsnorm(streams_.data()+size_t(plan_->final_read_stream)*d.dim,
       plan_->final_norm.empty()?nullptr:plan_->final_norm.data(),head_input,d.dim,d.rms_eps))return false;
    ++cursor_;
    return true;
  }

  bool fail_forward() {
    if(mark_active_)abort_speculative();
    else failed_=true;
    return false;
  }

  CpuNemoChonkBackend* backend_;
  const PackedCpuForwardPlan* plan_;
  uint32_t cursor_=0,limit_=0,mark_start_=0,expected_verify_=0,token_tile_=1;
  uint64_t head_rows_projected_=0,replayed_tokens_=0;
  bool valid_=false,failed_=false,mark_active_=false,need_previous_mixer_=false;
  std::vector<TokenId> pending_;
  std::vector<float> streams_,normed_,update_,previous_mixer_,hidden_batch_,hook_flat_;
  std::vector<float> streams_tile_,normed_tile_,update_tile_,previous_mixer_tile_;
};

} // namespace strata::nemochonk::cpu
