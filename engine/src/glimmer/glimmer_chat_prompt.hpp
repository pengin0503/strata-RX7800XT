#pragma once

#include "glimmer_chat_template.hpp"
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
                           std::string assistant_header = "assistant")
      : tok_(tok), default_role_(std::move(default_role)),
        assistant_header_(std::move(assistant_header)) {}

  // Result lives until the next encode. An empty result means encoding failed.
  [[nodiscard]] const std::vector<int32_t>& encode(std::span<const Message> messages) {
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

 private:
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
};

}  // namespace strata::glimmer
