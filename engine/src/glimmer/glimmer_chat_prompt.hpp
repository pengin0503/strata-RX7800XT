#pragma once

#include "glimmer_chat_template.hpp"
#include "glimmer_openai_request.hpp"
#include "glimmer_tokenizer.hpp"
#include <array>

namespace strata::glimmer {

// Single-request-at-a-time server, bound to one immutable tokenizer. Only
// complete role/content pairs can be reused: BPE never crosses a marker.
// This is independent of KV validity, which the generation path still checks.
class ChatPromptCache {
 public:
  using Message = std::pair<std::string, std::string>;

  explicit ChatPromptCache(const tokenizer::GlimmerBpeTokenizer& tok, std::string default_role = {},
                           std::string assistant_header = "assistant",
                           bool cache_structured = structured_cache_requested())
      : tok_(tok), default_role_(std::move(default_role)),
        assistant_header_(std::move(assistant_header)), cache_structured_(cache_structured) {}

  // Result lives until the next encode. An empty result means encoding failed.
  [[nodiscard]] const std::vector<int32_t>& encode(std::span<const Message> messages) {
    if (cache_structured_ && !structured_text_.empty()) {
      // Keep only the active representation; no simultaneous full text and
      // structured conversation retention.
      std::string{}.swap(structured_text_);
      std::vector<Boundary>{}.swap(structured_bounds_);
      std::vector<int32_t>{}.swap(structured_ids_);
    }
    size_t keep = 0;
    while (keep < messages.size() && keep < previous_.size() &&
           previous_[keep].message == messages[keep]) ++keep;
    previous_.resize(keep);
    ids_.resize(keep ? previous_.back().end : 1, SpecialTokens::kBos);

    std::vector<int32_t>& part = part_;
    auto append = [&](std::string_view text) {
      if (!tok_.encode_with_workspace(text, part, false, nullptr, encode_workspace_)) {
        ids_.clear();
        previous_.clear();
        return false;
      }
      ids_.insert(ids_.end(), part.begin(), part.end());
      return true;
    };
    auto append_header = [&](std::string_view header) {
      // Common fixed headers recur in every request. Tokenizer is immutable
      // for this cache; arbitrary role spellings still use the normal BPE path.
      static constexpr std::array<std::string_view,4> common{"user","system","tool","developer"};
      size_t idx=header_cache_.size();
      if(header==assistant_header_)idx=0;
      else if(header==default_role_)idx=1;
      else for(size_t i=0;i<common.size();++i)if(header==common[i]){idx=i+2;break;}
      if(idx==header_cache_.size())return append(header);
      auto& entry=header_cache_[idx];
      if(!entry.ready) {
        if(!tok_.encode_with_workspace(header,entry.ids,false,nullptr,encode_workspace_)){
          ids_.clear();previous_.clear();return false;
        }
        entry.ready=true;
      }
      ids_.insert(ids_.end(),entry.ids.begin(),entry.ids.end());
      return true;
    };
    for (const auto& message : messages.subspan(keep)) {
      const auto& [role, content] = message;
      ids_.push_back(SpecialTokens::kStart);
      const auto& header = role.empty() ? default_role_ : role;
      if (!append_header(header == "assistant" ? assistant_header_ : header)) return ids_;
      ids_.push_back(SpecialTokens::kMessage);
      if (!append(content)) return ids_;
      ids_.push_back(SpecialTokens::kEot);
      previous_.push_back({message, ids_.size()});
    }
    ids_.push_back(SpecialTokens::kStart);
    if (!append_header(assistant_header_)) return ids_;
    ids_.push_back(SpecialTokens::kMessage);
    return ids_;
  }

  // Structured requests take the existing full ATEM renderer. They must not
  // share text-only message caches; downstream KV reuse still compares all
  // rendered token IDs. Empty/unsupported metadata preserves legacy behavior.
  [[nodiscard]] const std::vector<int32_t>& encode_request(const openai::ParsedChatReq& request) {
    if (!openai::has_tool_metadata(request)) return encode(std::span<const Message>(request.messages));
    auto conversation=openai::structured_conversation(request);
    if (!conversation) {
      std::fprintf(stderr,"[glimmer HTTP] unsupported tool metadata; legacy text-only template used\n");
      // Do not reuse unrelated semantic state as a structured cache hit.
      previous_.clear();
      ids_.clear();
      return encode(std::span<const Message>(request.messages));
    }
    TemplateRenderOptions opts;
    opts.add_generation_prompt=false;
    opts.preserve_tool_ids=true;
    std::string prompt=render_chat_template(conversation->messages,conversation->tools,opts);
    prompt += SpecialTokens::kStartStr;
    prompt += assistant_header_;
    prompt += SpecialTokens::kMessageStr;
    // Encode ordinary segments independently at trusted template markers,
    // just as the incremental text path does. A valid multi-message prompt
    // need not fit inside the tokenizer's single-segment input workspace.
    using T=SpecialTokens;
    static constexpr std::array<std::pair<std::string_view,int32_t>,5> markers{{
      {T::kBosStr,T::kBos},{T::kStartStr,T::kStart},{T::kMessageStr,T::kMessage},
      {T::kEomStr,T::kEom},{T::kEotStr,T::kEot}}};
    const std::string_view text(prompt);
    size_t begin=0, keep=0;
    if (cache_structured_) {
      if (!previous_.empty()) {
        std::vector<Entry>{}.swap(previous_);
        std::vector<int32_t>{}.swap(ids_);
      }
      // Only complete template markers terminate reusable token sequences.
      // Check actual rendered bytes, never a hash or original message count.
      // Clear the published key *before* mutating IDs in case encoding throws.
      std::string old;
      old.swap(structured_text_);
      for (const auto& edge : structured_bounds_) {
        if (edge.bytes > text.size() || edge.bytes > old.size() ||
            text.substr(begin,edge.bytes-begin) !=
                std::string_view(old).substr(begin,edge.bytes-begin)) break;
        begin = edge.bytes;
        ++keep;
      }
    }
    structured_bounds_.resize(keep);
    structured_ids_.resize(keep ? structured_bounds_.back().ids : 0);
    size_t scan=begin;
    auto append_segment=[&](std::string_view segment) {
      if (segment.empty()) return true;
      if (!tok_.encode_with_workspace(segment,part_,false,nullptr,encode_workspace_)) {
        structured_ids_.clear(); return false;
      }
      structured_ids_.insert(structured_ids_.end(),part_.begin(),part_.end());
      return true;
    };
    while ((scan=text.find("<|",scan))!=std::string_view::npos) {
      bool matched=false;
      for (const auto& [marker,id]:markers) {
        if (!text.substr(scan).starts_with(marker)) continue;
        if (!append_segment(text.substr(begin,scan-begin))) return structured_ids_;
        structured_ids_.push_back(id);
        scan+=marker.size();
        begin=scan;
        if (cache_structured_) structured_bounds_.push_back({begin,structured_ids_.size()});
        matched=true;
        break;
      }
      if (!matched) scan+=2;
    }
    if (append_segment(text.substr(begin)) && cache_structured_) structured_text_=std::move(prompt);
    return structured_ids_;
  }

 private:
  static bool structured_cache_requested() noexcept {
    const char* value=std::getenv("STRATA_GLIMMER_STRUCTURED_BPE_CACHE");
    return value && std::string_view(value)=="1";
  }
  struct Boundary { size_t bytes, ids; };
  struct Entry {
    Message message;
    size_t end;
  };
  const tokenizer::GlimmerBpeTokenizer& tok_;
  std::string default_role_;
  std::string assistant_header_;
  struct HeaderEntry {std::vector<int32_t> ids;bool ready=false;};
  std::array<HeaderEntry,6> header_cache_{};
  std::vector<Entry> previous_;
  std::vector<int32_t> ids_;
  tokenizer::GlimmerBpeTokenizer::EncodeWorkspace encode_workspace_;
  std::vector<int32_t> part_;
  bool cache_structured_;
  std::string structured_text_;
  std::vector<Boundary> structured_bounds_;
  std::vector<int32_t> structured_ids_;
};

}  // namespace strata::glimmer
