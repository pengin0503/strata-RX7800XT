#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT

#include "kfd_http_server.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <istream>
#include <string>
#include <utility>
#include <vector>

namespace strata::kfd {

// JSONL requests reuse the same KV space, starting at position zero each time.
// The encoder must include the chat template and BOS, exactly as in generation.
constexpr int32_t serve_generation_limit(size_t prompt, size_t context, int32_t requested,
                                         bool linear) noexcept {
    if (!prompt || prompt > context || requested <= 0) return 0;
    const size_t free = context - prompt, reserve = linear ? 15u : 0u;
    // The first output comes from prefill even if no decode position fits.
    const size_t extra = std::min(static_cast<size_t>(requested - 1), free > reserve ? free - reserve : 0);
    return static_cast<int32_t>(extra) + 1;
}

class BatchInput {
public:
    struct Item {
        std::string id;
        std::vector<int32_t> ids;
        int32_t max_tokens{};
        bool chat{};
    };
    using Encoder = std::function<bool(const http_serve::BatchPromptItem&, std::vector<int32_t>&, std::string&)>;

    BatchInput(std::istream& input, size_t context, bool linear, Encoder encode)
        : input_(input), encode_(std::move(encode)), linear_(linear),
          prompt_bound_(context), live_bound_(context) {}

    [[nodiscard]] size_t live_bound() const { return live_bound_; }
    [[nodiscard]] size_t prompt_bound() const { return prompt_bound_; }

    // Keep tokenized small batches. For larger files, rewind and validate
    // each item again against the actual allocation before GPU submission.
    bool prepare(std::string& error, size_t cache_bytes = 16u << 20) {
        size_t prompts = 0, live = 0;
        Item item;
        bool cache = true;
        while (read(item, error)) {
            prompts = std::max(prompts, item.ids.size());
            live = std::max(live, rows(item));
            if (!cache) continue;
            const size_t bytes = sizeof(Item) + item.id.capacity() + item.ids.capacity() * sizeof(int32_t);
            if (bytes > cache_bytes) {
                cached_.clear();
                cache = false;
            } else {
                cache_bytes -= bytes;
                cached_.push_back(std::move(item));
            }
        }
        if (!error.empty()) return false;
        if (!live) {
            error = "Cannot fit KV to an empty batch";
            return false;
        }
        if (!cache) {
            input_.clear();
            if (!input_.seekg(0)) {
                error = "Batch exceeds the token cache and cannot be rewound";
                return false;
            }
            index_ = line_ = 0;
        }
        from_cache_ = cache;
        prompt_bound_ = prompts;
        live_bound_ = live;
        return true;
    }

    bool next(Item& item, std::string& error) {
        if (!from_cache_) return read(item, error);
        error.clear();
        if (cached_.empty()) return false;
        item = std::move(cached_.front());
        cached_.pop_front();
        return true;
    }

private:
    size_t rows(const Item& item) const {
        // Prefill produces the first token. Linear verification may write
        // 15 additional speculative positions. Tree mode commits live IDs only.
        const size_t decode = static_cast<size_t>(item.max_tokens - 1);
        return item.ids.size() + decode + (linear_ && decode ? 15u : 0u);
    }

    bool read(Item& item, std::string& error) {
        error.clear();
        while (std::getline(input_, line_buffer_)) {
            ++line_;
            if (line_buffer_.find_first_not_of(" \t\r") == std::string::npos) continue;
            http_serve::BatchPromptItem request;
            if (!http_serve::parse_batch_prompt_jsonl_line(line_buffer_, request)) {
                error = "Invalid JSONL at line " + std::to_string(line_);
                return false;
            }
            item.ids.clear();
            item.id = request.id.empty() ? "case_" + std::to_string(index_) : std::move(request.id);
            item.max_tokens = request.max_tokens;
            item.chat = request.chat;
            if (!encode_(request, item.ids, error) || item.ids.empty()) {
                error = "Batch tokenize failed (" + item.id + "): " + error;
                return false;
            }
            if (item.ids.size() > prompt_bound_ || rows(item) > live_bound_) {
                error = "Insufficient --ctx or batch KV reservation for item " + item.id;
                return false;
            }
            ++index_;
            return true;
        }
        if (input_.bad() || !input_.eof()) error = "Cannot read batch JSONL input";
        return false;
    }

    std::string line_buffer_;
    std::istream& input_;
    Encoder encode_;
    bool linear_;
    size_t prompt_bound_, live_bound_;
    size_t line_{}, index_{};
    bool from_cache_{};
    std::deque<Item> cached_;
};

} // namespace strata::kfd
