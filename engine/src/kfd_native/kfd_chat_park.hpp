#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// One displaced long conversation in bounded GTT for single-user FP16 serving.
// Inspired by Enigma LABZ's live-fork policy. See docs/KFD_RX7800XT.md.
#include "../glimmer/glimmer_config.hpp"
#include "kfd_serve_prefix.hpp"
#include "sdma_v6_engine.hpp"

#include <array>
#include <charconv>
#include <optional>
#include <string_view>
#include <utility>

namespace strata::kfd {

[[nodiscard]] inline std::optional<uint32_t> chat_park_mib(const char* value) noexcept {
    if (!value) return 0;
    const std::string_view s(value);
    uint32_t mib{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), mib);
    if (ec != std::errc{} || end != s.data() + s.size() || mib > 1024) return std::nullopt;
    return mib;
}

struct ChatParkPlan {
    using Config = glimmer::GlimmerConfig;
    static constexpr uint32_t max_spans = Config::kNumLayers * 2 + 1;
    struct Span { uint64_t va; uint32_t length; };
    struct Packets {
        std::array<uint32_t, max_spans * 7 + 4> words{};
        uint32_t count{};
    };
    std::array<Span, max_spans> spans{};
    uint32_t count{};
    uint64_t bytes{};

    // Global KV is linear. The two sliding rings must retain their physical
    // slot mappings, including the extra history used by LiveSwaReuse.
    [[nodiscard]] static ChatParkPlan build(const auto& layers, uint64_t swa_bytes,
            uint64_t global_bytes, uint64_t draft, uint64_t draft_bytes, size_t tokens) {
        constexpr uint64_t row = Config::kKvDim * sizeof(uint16_t);
        if (layers.size() != Config::kNumLayers || !tokens || tokens > global_bytes / row) return {};
        ChatParkPlan plan;
        auto add = [&](uint64_t va, uint64_t n) {
            if (!va || !n || n > (1ull << 30)) return false;
            plan.spans[plan.count++] = {va, static_cast<uint32_t>(n)};
            plan.bytes += n;
            return true;
        };
        for (uint32_t i = 0; i < Config::kNumLayers; ++i) {
            const uint64_t n = Config::is_global_layer(i) ? tokens * row : swa_bytes;
            if (!add(layers[i].k_cache, n) || !add(layers[i].v_cache, n)) return {};
        }
        if (draft_bytes && !add(draft, draft_bytes)) return {};
        return plan;
    }

    struct ClearPackets {
        std::array<uint32_t, max_spans * 5 + 4> words{};
        uint32_t count{};
        uint64_t bytes_cleared{};
    };

    [[nodiscard]] std::optional<Packets> packets(uint64_t host, uint64_t capacity,
            bool restore, uint64_t fence, uint32_t seq) const noexcept {
        if (!bytes || bytes > capacity || !host || !fence || fence % 4) return std::nullopt;
        Packets p;
        sdma6::CommandWriter w{p.words.data(), static_cast<uint32_t>(p.words.size()), 0};
        for (uint32_t i = 0; i < count; ++i) {
            const auto [va, n] = spans[i];
            w.copy_linear(restore ? host : va, restore ? va : host, n);
            host += n;
        }
        w.fence32(fence, seq);
        p.count = w.count_dw;
        return p;
    }

    // Citri b7c10bde port: zero KV/draft spans directly on GPU via SDMA v6 CONST_FILL
    // instead of building and uploading a host zero buffer (~4.5 ms vs 32-75 ms).
    // By default clears SWA rings + draft KV; global layers are overwritten from token 0.
    [[nodiscard]] std::optional<ClearPackets> clear_packets(
            uint64_t fence, uint32_t seq, bool include_global = false) const noexcept {
        if (!count || !fence || fence % 4) return std::nullopt;
        ClearPackets p;
        sdma6::CommandWriter w{p.words.data(), static_cast<uint32_t>(p.words.size()), 0};
        for (uint32_t i = 0; i < count; ++i) {
            const bool is_draft = (i == Config::kNumLayers * 2);
            const bool is_global = !is_draft && Config::is_global_layer(i / 2);
            if (is_global && !include_global) continue;
            const auto [va, n] = spans[i];
            if (!va || !n || n > (1ull << 30)) return std::nullopt;
            w.const_fill(va, 0u, n);
            p.bytes_cleared += n;
        }
        if (p.bytes_cleared == 0) return std::nullopt;
        w.fence32(fence, seq);
        p.count = w.count_dw;
        return p;
    }
};

enum class ParkTransfer { done, skip, error };

class ParkedChat {
    using Cache = LiveSwaReuse::Cache;
    Cache saved_{};
    LiveSwaReuse rings_{};

public:
    void clear() noexcept { saved_.cached_tokens.clear(); }

    // Caller serializes requests and drains both compute queues first.
    // Never publish cached IDs before all their KV has been transferred.
    [[nodiscard]] bool prepare(Cache& cache, LiveSwaReuse& live,
            const std::vector<int32_t>& prompt, glimmer::serve_prefix::PrefixReuseDecision& d,
            auto&& transfer) {
        if (saved_.lora_epoch != cache.lora_epoch) clear();
        if (d.invalidated_by_lora || cache.has_q8_global_kv || !live.target_capacity) return true;
        const size_t parked = saved_.cached_tokens.size();
        if (parked > d.reuse_len) {
            const auto candidate = rings_.plan(saved_, prompt);
            if (candidate.reuse_len > d.reuse_len && candidate.reuse_len >= 2048) {
                if (transfer(true, parked) != ParkTransfer::done) return false;
                // Keep live telemetry and advance its generation. A decision
                // made for the displaced request can no longer be committed.
                cache.cached_tokens = std::move(saved_.cached_tokens);
                clear();
                live = rings_;
                live.generation = ++cache.cache_generation;
                d = candidate;
                d.cache_generation = cache.cache_generation;
                d.reason = "parked_chat";
                return true;
            }
        }
        const auto size = cache.cached_tokens.size();
        if (d.hit || prompt.empty() || !live.tracked || live.generation != cache.cache_generation ||
            size < 4096 || size < parked) return true;
        const auto result = transfer(false, size);
        if (result == ParkTransfer::error) return false;
        if (result == ParkTransfer::done) {
            saved_.cached_tokens = cache.cached_tokens;
            saved_.swa_window = cache.swa_window;
            saved_.lora_epoch = cache.lora_epoch;
            saved_.cache_generation = cache.cache_generation;
            rings_ = live;
        }
        return true;
    }
};

} // namespace strata::kfd
