#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// One displaced long conversation in bounded GTT for single-user FP16 serving.
// Inspired by Enigma LABZ's live-fork policy. See docs/KFD_RX7800XT.md.
#include "../glimmer/glimmer_config.hpp"
#include "kfd_serve_prefix.hpp"
#include "sdma_v6_engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <functional>
#include <iterator>
#include <list>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::kfd {

[[nodiscard]] inline std::optional<uint32_t> chat_park_mib(const char* value) noexcept {
    if (!value) return 0;
    const std::string_view s(value);
    uint32_t mib{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), mib);
    if (ec != std::errc{} || end != s.data() + s.size() || mib > 1024) return std::nullopt;
    return mib;
}

// #11341 / #11286: maximum number of parked conversations in the bounded GTT budget (1 = fork's original single slot).
[[nodiscard]] inline std::optional<uint32_t> chat_park_slots(const char* value) noexcept {
    if (!value) return 1;
    const std::string_view s(value);
    uint32_t slots{};
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), slots);
    if (ec != std::errc{} || end != s.data() + s.size() || slots < 1 || slots > 16) return std::nullopt;
    return slots;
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
            uint64_t global_bytes, uint64_t draft, uint64_t draft_bytes, size_t tokens,
            bool compact_swa = false) {
        constexpr uint64_t row = Config::kKvDim * sizeof(uint16_t);
        if (layers.size() != Config::kNumLayers || !tokens || tokens > global_bytes / row) return {};
        ChatParkPlan plan;
        auto add = [&](uint64_t va, uint64_t n) {
            if (!va || !n || n > (1ull << 30) || (n - 1) > UINT64_MAX - va) return false;
            plan.spans[plan.count++] = {va, static_cast<uint32_t>(n)};
            plan.bytes += n;
            return true;
        };
        for (uint32_t i = 0; i < Config::kNumLayers; ++i) {
            const uint64_t n = Config::is_global_layer(i) ? tokens * row :
                (compact_swa ? std::min<uint64_t>(swa_bytes, tokens * row) : swa_bytes);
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
            bool restore, uint64_t fence, uint32_t seq, bool coalesce=false) const noexcept {
        if (!count || count>max_spans || !bytes || bytes > capacity ||
            !host || bytes - 1 > UINT64_MAX - host || !fence || fence % 4) return std::nullopt;
        Packets p;
        sdma6::CommandWriter w{p.words.data(), static_cast<uint32_t>(p.words.size()), 0};
        sdma6::LinearCopyRuns runs{};
        uint64_t copied=0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto [va, n] = spans[i];
            if (!n || n>bytes-copied) return std::nullopt;
            if(coalesce)runs.add(w,restore ? host : va, restore ? va : host,n);
            else w.copy_linear(restore ? host : va, restore ? va : host,n);
            host += n;copied+=n;
        }
        if(copied!=bytes)return std::nullopt;
        runs.flush(w);
        w.fence32(fence, seq);
        if(!w.valid())return std::nullopt;
        p.count = w.count_dw;
        return p;
    }

    // Citri b7c10bde port: zero KV/draft spans directly on GPU via SDMA v6 CONST_FILL
    // instead of building and uploading a host zero buffer (~4.5 ms vs 32-75 ms).
    // By default clears SWA rings + draft KV; global layers are overwritten from token 0.
    [[nodiscard]] std::optional<ClearPackets> clear_packets(
            uint64_t fence, uint32_t seq, bool include_global = false, bool coalesce=false) const noexcept {
        if (!count || count>max_spans || !fence || fence % 4) return std::nullopt;
        ClearPackets p;
        sdma6::CommandWriter w{p.words.data(), static_cast<uint32_t>(p.words.size()), 0};
        sdma6::ZeroFillRuns runs{};
        for (uint32_t i = 0; i < count; ++i) {
            const bool is_draft = (i == Config::kNumLayers * 2);
            const bool is_global = !is_draft && Config::is_global_layer(i / 2);
            if (is_global && !include_global) continue;
            const auto [va, n] = spans[i];
            if (!va || !n || n > (1ull << 30)) return std::nullopt;
            if(coalesce)runs.add(w,va,n);
            else w.const_fill(va,0,n);
            p.bytes_cleared += n;
        }
        if (p.bytes_cleared == 0) return std::nullopt;
        runs.flush(w);
        w.fence32(fence, seq);
        if(!w.valid())return std::nullopt;
        p.count = w.count_dw;
        return p;
    }
};

enum class ParkTransfer { done, skip, error };

struct ChatParkSlotStats {
    uint64_t parks = 0;
    uint64_t upgrades = 0;
    uint64_t evictions = 0;
    uint64_t hits = 0;
    uint64_t skipped_too_large = 0;
};

class ParkedChat {
    using Cache = LiveSwaReuse::Cache;
    Cache saved_{};
    LiveSwaReuse rings_{};

    // Multi-slot LRU host-RAM (GTT) conversation cache (#11341 / #11286), MRU front.
    struct Slot {
        Cache saved{};
        LiveSwaReuse rings{};
        uint64_t bytes{};
        uint64_t offset{};
    };
    std::list<Slot> slots_{};
    std::list<std::pair<uint64_t, uint64_t>> free_{};   // [offset, bytes) ranges inside the GTT budget
    std::function<uint64_t(size_t)> bytes_of_{};        // tokens -> GTT bytes for one parked conversation
    uint32_t max_slots_ = 1;
    uint64_t budget_ = 0, used_ = 0;
    bool preserve_displaced_ = false;
    ChatParkSlotStats stats_{};

    void add_free(uint64_t off, uint64_t n) {
        if (!n) return;
        auto next = std::find_if(free_.begin(), free_.end(), [&](auto r) { return r.first >= off; });
        if (next != free_.end() && off + n == next->first) {
            n += next->second;
            next = free_.erase(next);
        }
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == off) {
                prev->second += n;
                return;
            }
        }
        free_.insert(next, {off, n});
    }

    void free_slot(std::list<Slot>::iterator it) {
        used_ = (used_ >= it->bytes) ? used_ - it->bytes : 0;
        const auto off = it->offset, n = it->bytes;
        slots_.erase(it);
        add_free(off, n);
    }

    [[nodiscard]] bool alloc_slot(uint64_t bytes, uint64_t& offset) {
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second >= bytes) {
                offset = it->first;
                it->first += bytes;
                it->second -= bytes;
                if (!it->second) free_.erase(it);
                used_ += bytes;
                return true;
            }
        }
        return false;
    }

    template <typename Transfer>
    static auto do_transfer(Transfer& transfer, bool restore, size_t tokens, uint64_t offset, uint64_t bytes) {
        if constexpr (std::is_invocable_v<Transfer&, bool, size_t, uint64_t, uint64_t>)
            return transfer(restore, tokens, offset, bytes);
        else
            return transfer(restore, tokens);
    }

public:
    void clear() noexcept {
        saved_.cached_tokens.clear();
        slots_.clear();
        free_.clear();
        if (max_slots_ > 1 && budget_) free_.emplace_back(0, budget_);
        used_ = 0;
    }

    // Off by default: max_slots <= 1 keeps the original single-conversation GTT park unchanged.
    void set_slots(uint32_t max_slots, uint64_t budget, std::function<uint64_t(size_t)> bytes_of) {
        max_slots_ = max_slots > 1 ? max_slots : 1;
        budget_ = budget;
        bytes_of_ = std::move(bytes_of);
        clear();
    }

    uint64_t configure(uint32_t slots, uint64_t requested, uint64_t one_snapshot,
                       std::function<uint64_t(size_t)> footprint) {
        // Saturate at the user budget without overflowing an intermediate product.
        const uint64_t count = std::max<uint32_t>(1, slots);
        const uint64_t cap = one_snapshot > requested/count ? requested : one_snapshot*count;
        set_slots(slots, cap, std::move(footprint));
        return cap;
    }

    void preserve_displaced_on_restore(bool enabled) noexcept { preserve_displaced_ = enabled; }

    [[nodiscard]] size_t slot_count() const noexcept { return slots_.size(); }
    [[nodiscard]] const ChatParkSlotStats& stats() const noexcept { return stats_; }

    template <typename Transfer>
    [[nodiscard]] bool prepare_multi(Cache& cache, LiveSwaReuse& live,
            const std::vector<int32_t>& prompt, glimmer::serve_prefix::PrefixReuseDecision& d,
            Transfer&& transfer) {
        if (saved_.lora_epoch != cache.lora_epoch) {
            clear();
            saved_.lora_epoch = cache.lora_epoch;
        }
        if (d.invalidated_by_lora || cache.has_q8_global_kv || !live.target_capacity) return true;
        // Pick the parked conversation with the longest valid strict-prefix and SWA-covered reuse.
        std::list<Slot>::iterator best = slots_.end();
        glimmer::serve_prefix::PrefixReuseDecision best_d{};
        // The final prompt row always runs to produce logits. Once its
        // strict-prefix upper bound is reached no later slot can improve it.
        const size_t ceiling=prompt.empty()?0u:prompt.size()-1u;
        for (auto it = slots_.begin(); ceiling>=2048 && d.reuse_len<ceiling &&
             it!=slots_.end() && best_d.reuse_len<ceiling; ++it) {
            if (it->saved.cached_tokens.size()<2048 || it->saved.lora_epoch != cache.lora_epoch ||
                it->saved.cached_tokens.size() <= std::max(best_d.reuse_len, d.reuse_len)) continue;
            const auto candidate = it->rings.plan(it->saved, prompt);
            if (candidate.reuse_len > best_d.reuse_len && candidate.reuse_len > d.reuse_len &&
                candidate.reuse_len >= 2048) {
                best = it;
                best_d = candidate;
            }
        }
        if (best != slots_.end()) {
            // #12260: a save must not evict or overwrite the selected restore.
            // The transfer callback orders a pending async save before the restore.
            if (preserve_displaced_ && !park_live(cache, live, transfer, &*best)) return false;
            const size_t parked_tokens = best->saved.cached_tokens.size();
            const auto offset = best->offset, bytes = best->bytes;
            if (do_transfer(transfer, true, parked_tokens, offset, bytes) != ParkTransfer::done) return false;
            cache.cached_tokens = best->saved.cached_tokens;
            live = best->rings;
            live.generation = ++cache.cache_generation;
            d = best_d;
            d.cache_generation = cache.cache_generation;
            d.reason = "parked_chat";
            slots_.splice(slots_.begin(), slots_, best);   // promote to MRU; GTT bytes stay valid
            ++stats_.hits;
            return true;
        }
        return d.hit || prompt.empty() || park_live(cache, live, transfer, nullptr);
    }

private:
    template <class Transfer>
    bool park_live(const Cache& cache, const LiveSwaReuse& live, Transfer& transfer,
                   const Slot* pinned) {
        const auto size = cache.cached_tokens.size();
        if (!live.tracked || live.generation != cache.cache_generation ||
            size < 4096 || !bytes_of_) return true;
        const uint64_t bytes = bytes_of_(size);
        if (!bytes || bytes > budget_ - (pinned ? pinned->bytes : 0)) {
            ++stats_.skipped_too_large;
            return true;
        }
        if (pinned && bytes > std::max(pinned->offset, budget_ - pinned->offset - pinned->bytes)) {
            // Even evicting every other entry cannot make a contiguous span.
            ++stats_.skipped_too_large;
            return true;
        }
        // Prefix-upgrade dedup: a newer snapshot of the same conversation replaces its ancestor (#11341).
        for (auto it = slots_.begin(); it != slots_.end();) {
            const auto& older = it->saved.cached_tokens;
            if (&*it != pinned && it->saved.lora_epoch == cache.lora_epoch && older.size() <= size &&
                std::equal(older.begin(), older.end(), cache.cached_tokens.begin())) {
                // Same immutable IDs, same geometry and no weaker retained history:
                // the published copy can be reused without a second full GTT save.
                if (older.size() == size && it->rings.target_first <= live.target_first &&
                    it->rings.draft_first <= live.draft_first && it->rings.target_capacity == live.target_capacity &&
                    it->rings.draft_capacity == live.draft_capacity && it->rings.draft_window == live.draft_window &&
                    it->saved.swa_window == cache.swa_window) {
                    slots_.splice(slots_.begin(), slots_, it);
                    return true;
                }
                free_slot(it++);
                ++stats_.upgrades;
            } else {
                ++it;
            }
        }
        // A fragmented arena can have enough free bytes but no contiguous span.
        uint64_t offset = 0;
        while (slots_.size() >= max_slots_ || !alloc_slot(bytes, offset)) {
            if (slots_.empty()) { ++stats_.skipped_too_large; return true; }
            auto victim = std::prev(slots_.end());
            if (&*victim == pinned) {
                if (victim == slots_.begin()) { ++stats_.skipped_too_large; return true; }
                --victim;
            }
            free_slot(victim);
            ++stats_.evictions;
        }
        const auto result = do_transfer(transfer, false, size, offset, bytes);
        if (result == ParkTransfer::done) {
            slots_.push_front(Slot{cache, live, bytes, offset});
            ++stats_.parks;
        } else {
            used_ = (used_ >= bytes) ? used_ - bytes : 0;
            add_free(offset, bytes);
        }
        return result != ParkTransfer::error;
    }

public:
    // Caller serializes requests and drains both compute queues first.
    // Never publish cached IDs before all their KV has been transferred.
    [[nodiscard]] bool prepare(Cache& cache, LiveSwaReuse& live,
            const std::vector<int32_t>& prompt, glimmer::serve_prefix::PrefixReuseDecision& d,
            auto&& transfer) {
        if (max_slots_ > 1 && budget_ && bytes_of_)
            return prepare_multi(cache, live, prompt, d, std::forward<decltype(transfer)>(transfer));
        if (saved_.lora_epoch != cache.lora_epoch) clear();
        if (d.invalidated_by_lora || cache.has_q8_global_kv || !live.target_capacity) return true;
        const size_t parked = saved_.cached_tokens.size();
        if (parked > d.reuse_len) {
            const auto candidate = rings_.plan(saved_, prompt);
            if (candidate.reuse_len > d.reuse_len && candidate.reuse_len >= 2048) {
                if (do_transfer(transfer, true, parked, 0, budget_) != ParkTransfer::done) return false;
                // Keep live telemetry and advance its generation. A decision
                // made for the displaced request can no longer be committed.
                ++stats_.hits;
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
        const auto result = do_transfer(transfer, false, size, 0, budget_);
        if (result == ParkTransfer::error) {
            // The old slot may already contain a partial overwrite.
            clear();
            return false;
        }
        if (result == ParkTransfer::done) {
            ++stats_.parks;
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
