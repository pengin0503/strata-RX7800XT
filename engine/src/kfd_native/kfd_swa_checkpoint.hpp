#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Port of upstream v0.2.45 #11615: 2-slot host-RAM sliding-window KV tail
// checkpoints so a rollback past the live SWA ring restores the window instead
// of discarding the whole KV prefix.
//
// KFD adaptation: the payload lives in a GTT buffer (0 B VRAM) and is moved by
// SDMA v6. Each slot stores the target SWA ring tail and, when DFlash-2 tree
// decoding owns a ring, the draft ring tail that LiveSwaReuse requires.
// The engine option is default OFF; enabling it never changes generation
// semantics, only whether a previously-missed SWA-wrap rollback can reuse KV.

#include "../glimmer/glimmer_config.hpp"
#include "kfd_global_kv_2bit.hpp"
#include "kfd_serve_prefix.hpp"
#include "sdma_v6_engine.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace strata::kfd {

struct SwaCheckpointRange {
    int32_t anchor_pos{0};
    int32_t oldest_pos{0};
    // The GTT slab is packed at save time. Logical eviction after a prompt
    // edit never repacks it or moves subsequent target/draft planes.
    int32_t stored_end{anchor_pos};

    [[nodiscard]] constexpr bool valid() const noexcept {
        return oldest_pos>=0 && oldest_pos<anchor_pos && anchor_pos<=stored_end;
    }

    // Same coverage rule as upstream #11615: the first recomputed token at
    // `matched` attends keys [matched + 1 - sw_win, matched - 1].
    [[nodiscard]] constexpr bool covers(int32_t matched, int32_t sw_win) const noexcept {
        if (!valid() || matched <= 0 || matched > anchor_pos || sw_win <= 0) return false;
        const int64_t earliest = std::max<int64_t>(
            0, static_cast<int64_t>(matched) + 1 - static_cast<int64_t>(sw_win));
        return earliest >= static_cast<int64_t>(oldest_pos);
    }

    [[nodiscard]] constexpr bool covers_rows(int32_t start, int32_t end) const noexcept {
        return valid() && start >= oldest_pos && end <= anchor_pos && start < end;
    }

    // Later prefill rewrites token positions >= reuse_len. Stored rows at and
    // beyond that point no longer describe the live sequence, so cap the valid
    // anchor while retaining rows strictly before it.
    constexpr void clamp_anchor(int32_t keep) noexcept {
        if (anchor_pos > keep) anchor_pos = keep;
    }
};

struct SwaCheckpointSlot {
    SwaCheckpointRange target{};
    SwaCheckpointRange draft{};
    bool occupied{false};
    bool has_draft{false};

    void clear() noexcept {
        target = {};
        draft = {};
        occupied = false;
        has_draft = false;
    }

    [[nodiscard]] bool covers_target(int32_t matched, int32_t sw_win) const noexcept {
        return occupied && target.covers(matched, sw_win);
    }

    [[nodiscard]] bool covers_draft_rows(int32_t start, int32_t end) const noexcept {
        return has_draft && draft.covers_rows(start, end);
    }

    void clamp_anchor(int32_t keep) noexcept {
        if (!occupied) return;
        target.clamp_anchor(keep);
        if (has_draft) draft.clamp_anchor(keep);
        if (!target.valid()) {
            clear();
            return;
        }
        if (has_draft && !draft.valid()) {
            has_draft = false;
            draft = {};
        }
    }
};

struct SwaCheckpointRestore {
    bool hit{false};
    int32_t slot{-1};
    int32_t keep{0};
    int32_t target_earliest{0};
    int32_t target_rows{0};
    int32_t draft_earliest{0};
    int32_t draft_rows{0};
    int32_t draft_first_after{0};
};

// Glimmer port 35 (default OFF): one checkpoint slot holding the target SWA
// and draft ring tails at the end of the first system message. The complete
// prefix token IDs are the identity: a matching later request may restore the
// rings only while Global KV [0, P) still holds the same system tokens.
struct SystemPrefixCheckpoint {
    static constexpr size_t kMinPrefixTokens = 1024u;

    std::vector<int32_t> tokens;
    SwaCheckpointSlot slot{};

    void clear() noexcept {
        tokens.clear();
        slot.clear();
    }

    [[nodiscard]] bool occupied() const noexcept { return slot.occupied; }
    [[nodiscard]] size_t boundary() const noexcept { return tokens.size(); }

    [[nodiscard]] bool starts_with(std::span<const int32_t> prompt) const noexcept {
        return slot.occupied && !tokens.empty() && prompt.size() >= tokens.size() &&
               std::equal(tokens.begin(), tokens.end(), prompt.begin());
    }

    [[nodiscard]] bool reuse_eligible(std::span<const int32_t> prompt,
                                      size_t min_tokens = kMinPrefixTokens) const noexcept {
        return slot.occupied && tokens.size() >= min_tokens &&
               prompt.size() > tokens.size() && starts_with(prompt);
    }

    void arm(std::span<const int32_t> prefix, SwaCheckpointRange target,
             std::optional<SwaCheckpointRange> draft) noexcept {
        slot.clear();
        if (!target.valid()) {
            tokens.clear();
            return;
        }
        tokens.assign(prefix.begin(), prefix.end());
        slot.target = target;
        slot.draft = draft && draft->valid() ? *draft : SwaCheckpointRange{};
        slot.has_draft = slot.draft.valid();
        slot.occupied = true;
    }

    // Invalidate before any request whose prefix (or first-message boundary)
    // no longer matches this saved system prompt, because its prefill/park may
    // overwrite Global rows [0, P).
    void retain_if_matching(std::span<const int32_t> prompt, size_t first_system_end) noexcept {
        if (!slot.occupied) return;
        if (first_system_end == 0u || first_system_end != tokens.size() ||
            !starts_with(prompt)) {
            clear();
        }
    }

    // Restore the ring tails at keep = tokens.size() only when the current
    // live state still retains the target/draft rows required by a new suffix
    // and the compressed Global KV codec is not in use.
    [[nodiscard]] glimmer::serve_prefix::PrefixReuseDecision plan_restore(
            glimmer::serve_prefix::PrefixReuseDecision d,
            const LiveSwaReuse& live,
            const glimmer::serve_prefix::PrefixKvCacheState& cache,
            const std::vector<int32_t>& prompt,
            SwaCheckpointRestore& restore,
            size_t min_tokens = kMinPrefixTokens) const noexcept {
        restore = {};
        const size_t p = tokens.size();
        if (!slot.occupied || p < min_tokens || p > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
            cache.has_q8_global_kv || prompt.size() <= p || d.lcp < p || !starts_with(prompt) ||
            d.invalidated_by_lora || !live.tracked ||
            live.generation != cache.cache_generation || cache.swa_window <= 0 ||
            live.target_capacity <= static_cast<size_t>(cache.swa_window) ||
            live.draft_capacity < live.draft_window) return d;
        if (prompt.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return d;
        const int32_t keep = static_cast<int32_t>(p);
        const int32_t prompt_n = static_cast<int32_t>(prompt.size());
        if (!slot.covers_target(keep, cache.swa_window)) return d;
        const int32_t draft_window = live.draft_window == 0 ? 0 :
            static_cast<int32_t>(std::min<size_t>(live.draft_window,
                static_cast<size_t>(std::numeric_limits<int32_t>::max())));
        const int32_t need_start = draft_window > 0 ? std::max<int32_t>(0, prompt_n - draft_window) : 0;
        int32_t draft_rows = 0;
        if (draft_window > 0 && need_start < keep) {
            if (!slot.covers_draft_rows(need_start, keep)) return d;
            draft_rows = keep - need_start;
        }
        const auto earliest64 = std::max<int64_t>(
            0, static_cast<int64_t>(keep) + 1 - static_cast<int64_t>(cache.swa_window));
        restore.hit = true;
        restore.slot = -1; // System slot is stored separately from the two SWA-tail slots.
        restore.keep = keep;
        restore.target_earliest = static_cast<int32_t>(earliest64);
        restore.target_rows = keep - restore.target_earliest;
        restore.draft_earliest = need_start;
        restore.draft_rows = draft_rows;
        restore.draft_first_after = draft_window > 0 ? need_start : 0;
        d.reuse_len = p;
        d.prefill_len = prompt.size() - p;
        d.lcp = std::max(d.lcp, p);
        d.hit = true;
        d.invalidated_by_swa_wrap = false;
        d.reason = "system_prefix_checkpoint";
        return d;
    }
};

// Host-testable policy state for the two checkpoint slots. Pure metadata:
// the runtime only arms a slot after its SDMA copy has completed.
class SwaTailCheckpointState {
public:
    using Cache = LiveSwaReuse::Cache;
    std::array<SwaCheckpointSlot, 2> slots{};

    void clear() noexcept {
        slots[0].clear();
        slots[1].clear();
    }

    void clear_slot(int slot) noexcept {
        if (slot >= 0 && slot < 2) slots[static_cast<size_t>(slot)].clear();
    }

    [[nodiscard]] int choose_save_slot(bool fresh, int32_t anchor, int32_t sw_win) const noexcept {
        if (fresh) return 0;
        if (!slots[0].covers_target(anchor, sw_win) || anchor != slots[0].target.anchor_pos) return 1;
        return -1;
    }

    void arm_slot(int slot, bool fresh, SwaCheckpointRange target,
                  std::optional<SwaCheckpointRange> draft) noexcept {
        if (slot < 0 || slot > 1 || !target.valid()) return;
        if (fresh) slots[1].clear();
        auto& s = slots[static_cast<size_t>(slot)];
        s.target = target;
        s.draft = draft && draft->valid() ? *draft : SwaCheckpointRange{};
        s.has_draft = s.draft.valid();
        s.occupied = true;
    }

    void clamp_to_prefix(int32_t keep) noexcept {
        if (keep <= 0) {
            clear();
            return;
        }
        for (auto& s : slots) s.clamp_anchor(keep);
    }

    // Same as LiveSwaReuse::plan plus a 2-slot checkpoint fallback. Slot 1 is
    // tried before slot 0 (the most recently captured follow-up first), as in
    // upstream #11615.
    [[nodiscard]] glimmer::serve_prefix::PrefixReuseDecision plan_restore(
            const LiveSwaReuse& live, const Cache& cache,
            const std::vector<int32_t>& prompt,
            std::optional<uint32_t> evicted_blocks,
            SwaCheckpointRestore& restore) const noexcept {
        return plan_after_live(live.plan(cache, prompt, evicted_blocks), live, cache,
                               prompt, evicted_blocks, restore);
    }

    [[nodiscard]] glimmer::serve_prefix::PrefixReuseDecision plan_after_live(
            glimmer::serve_prefix::PrefixReuseDecision d,
            const LiveSwaReuse& live, const Cache& cache,
            const std::vector<int32_t>& prompt, std::optional<uint32_t> evicted_blocks,
            SwaCheckpointRestore& restore) const noexcept {
        restore = {};
        if (d.hit || !d.invalidated_by_swa_wrap || prompt.empty()) return d;
        if (!live.tracked || live.generation != cache.cache_generation ||
            cache.swa_window <= 0 ||
            live.target_capacity <= static_cast<size_t>(cache.swa_window) ||
            live.draft_capacity < live.draft_window) return d;
        if (prompt.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return d;
        const size_t keep_sz = std::min(d.lcp, prompt.size() - 1);
        if (!keep_sz || keep_sz > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return d;
        const int32_t keep = static_cast<int32_t>(keep_sz);
        const int32_t prompt_n = static_cast<int32_t>(prompt.size());
        if (cache.has_q8_global_kv) {
            // Compressed Global KV evicts in 64-row blocks. Only the same-block
            // rollback that LiveSwaReuse accepts is safe; restoring SWA rows
            // cannot recover an already-compressed FP16 block.
            using Layout = kv2bit::GlobalKvPool2BitLayout;
            const auto end = cache.cached_tokens.size();
            if (!evicted_blocks || end > Layout::Config::kMaxCtx ||
                *evicted_blocks != Layout::blocks_for(static_cast<uint32_t>(end)) ||
                *evicted_blocks != Layout::blocks_for(static_cast<uint32_t>(keep + 1))) return d;
        }
        const int32_t draft_window = live.draft_window == 0 ? 0 :
            static_cast<int32_t>(std::min<size_t>(live.draft_window,
                static_cast<size_t>(std::numeric_limits<int32_t>::max())));
        const int32_t need_start = draft_window > 0 ? std::max<int32_t>(0, prompt_n - draft_window) : 0;
        for (const int slot_idx : {1, 0}) {
            const auto& s = slots[static_cast<size_t>(slot_idx)];
            if (!s.covers_target(keep, cache.swa_window)) continue;
            int32_t draft_earliest = need_start;
            int32_t draft_rows = 0;
            if (draft_window > 0 && need_start < keep) {
                if (!s.covers_draft_rows(need_start, keep)) continue;
                draft_rows = keep - need_start;
            }
            // need_start >= keep needs no retained draft rows: the new suffix
            // projection fills the entire final draft window.
            const auto earliest64 = std::max<int64_t>(
                0, static_cast<int64_t>(keep) + 1 - static_cast<int64_t>(cache.swa_window));
            restore.hit = true;
            restore.slot = slot_idx;
            restore.keep = keep;
            restore.target_earliest = static_cast<int32_t>(earliest64);
            restore.target_rows = keep - restore.target_earliest;
            restore.draft_earliest = draft_earliest;
            restore.draft_rows = draft_rows;
            restore.draft_first_after = draft_window > 0 ? need_start : 0;
            d.reuse_len = keep_sz;
            d.prefill_len = prompt.size() - keep_sz;
            d.hit = true;
            d.invalidated_by_swa_wrap = false;
            d.reason = cache.has_q8_global_kv ? "compressed_swa_checkpoint_prefix"
                                              : "swa_checkpoint_prefix";
            return d;
        }
        return d;
    }
};

// Upstream #11615 stores min(anchor, min(ring_cap, sw_win + 1024)) rows. KFD
// additionally truncates at the oldest row still guaranteed live after the
// just-finished prefill (padded target stores can advance it).
[[nodiscard]] constexpr int32_t swa_checkpoint_oldest(
        int32_t anchor, int32_t sw_win, int32_t ring_cap, int32_t live_oldest) noexcept {
    if (anchor <= 0 || sw_win <= 0 || ring_cap <= 0) return anchor;
    const int64_t desired_rows = std::min<int64_t>(
        anchor, std::min<int64_t>(ring_cap, static_cast<int64_t>(sw_win) + 1024));
    const int64_t desired = static_cast<int64_t>(anchor) - desired_rows;
    return static_cast<int32_t>(std::max<int64_t>(
        std::max<int64_t>(desired, static_cast<int64_t>(live_oldest)), 0));
}

struct SwaCheckpointConfig {
    int32_t sw_win{0};
    int32_t ring_cap{0};
    uint32_t row_bytes{0};
    bool has_draft{false};
    int32_t draft_win{0};
    int32_t draft_cap{0};
    uint32_t draft_row_bytes{0};
};

[[nodiscard]] constexpr uint64_t swa_checkpoint_slot_bytes(
        const SwaCheckpointConfig& cfg) noexcept {
    using G = glimmer::GlimmerConfig;
    using D = glimmer::DFlash2Config;
    if (cfg.sw_win <= 0 || cfg.ring_cap <= 0 || cfg.row_bytes == 0) return 0;
    const uint64_t t_rows = static_cast<uint64_t>(std::min<int64_t>(
        cfg.ring_cap, static_cast<int64_t>(cfg.sw_win) + 1024));
    uint64_t bytes = static_cast<uint64_t>(G::kNumSwaLayers) * 2ull * t_rows * cfg.row_bytes;
    if (cfg.has_draft && cfg.draft_win > 0 && cfg.draft_cap > 0 && cfg.draft_row_bytes > 0) {
        const uint64_t d_rows = static_cast<uint64_t>(std::min<int64_t>(
            cfg.draft_cap, static_cast<int64_t>(cfg.draft_win) + 1024));
        bytes += static_cast<uint64_t>(D::kNumLayers) * 2ull * d_rows * cfg.draft_row_bytes;
    }
    return bytes;
}

// SDMA v6 linear-copy plan for one save or restore of a checkpoint slot.
struct SwaCheckpointPlan {
    using G = glimmer::GlimmerConfig;
    using D = glimmer::DFlash2Config;
    // Up to four spans per layer/plane when a ring range crosses the wrap.
    static constexpr uint32_t max_spans = (G::kNumSwaLayers + D::kNumLayers) * 4u;
    struct Span {
        uint64_t gpu_va{0};
        uint64_t host_va{0};
        uint32_t bytes{0};
    };
    struct Packets {
        std::array<uint32_t, max_spans * 7u + 4u> words{};
        uint32_t count{0};
    };
    std::array<Span, max_spans> spans{};
    uint32_t count{0};
    uint64_t bytes{0};

    [[nodiscard]] std::optional<Packets> packets(uint64_t fence, uint32_t seq,
                                                 bool restore, bool coalesce=false) const noexcept {
        if (!count || count > max_spans || !fence || (fence & 3ull)) return std::nullopt;
        Packets p;
        sdma6::CommandWriter w{p.words.data(), static_cast<uint32_t>(p.words.size()), 0};
        sdma6::LinearCopyRuns runs{};
        uint64_t copied=0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& s = spans[i];
            if (!s.bytes||s.bytes>bytes-copied) return std::nullopt;
            if(coalesce)runs.add(w,restore ? s.host_va : s.gpu_va,
                                  restore ? s.gpu_va : s.host_va, s.bytes);
            else w.copy_linear(restore ? s.host_va : s.gpu_va,
                               restore ? s.gpu_va : s.host_va,s.bytes);
            copied+=s.bytes;
        }
        if(copied!=bytes)return std::nullopt;
        runs.flush(w);
        w.fence32(fence, seq, sdma6::MTYPE_UC, /*sys=*/true, /*snp=*/true);
        if(!w.valid())return std::nullopt;
        p.count = w.count_dw;
        return p;
    }

private:
    struct Builder {
        SwaCheckpointPlan* plan{nullptr};
        uint64_t host_limit{0};

        [[nodiscard]] bool fits(uint64_t host_addr, uint64_t bytes) const noexcept {
            if (plan == nullptr || !bytes || bytes > (1u << 30) || host_addr > host_limit ||
                bytes > host_limit - host_addr) return false;
            return true;
        }

        [[nodiscard]] bool add_save(uint64_t gpu_va, uint64_t host_addr, uint64_t bytes) noexcept {
            if (!gpu_va || !fits(host_addr, bytes) || plan->count >= max_spans) return false;
            plan->spans[plan->count++] = Span{gpu_va, host_addr, static_cast<uint32_t>(bytes)};
            plan->bytes += bytes;
            return true;
        }

        [[nodiscard]] bool add_restore(uint64_t host_addr, uint64_t gpu_va, uint64_t bytes) noexcept {
            if (!gpu_va || !fits(host_addr, bytes) || plan->count >= max_spans) return false;
            plan->spans[plan->count++] = Span{gpu_va, host_addr, static_cast<uint32_t>(bytes)};
            plan->bytes += bytes;
            return true;
        }
    };

public:
    // Build device->GTT save spans for target SWA layers followed by the draft
    // ring when cfg.has_draft. Host layout: for each layer/plane, rows are
    // contiguous in logical position order across a ring wrap.
    template <typename Layers>
    [[nodiscard]] static std::optional<SwaCheckpointPlan> save_plan(
            const Layers& layers, const SwaCheckpointConfig& cfg,
            int32_t anchor, int32_t target_oldest,
            std::optional<int32_t> draft_oldest,
            uint64_t slot_host, uint64_t slot_host_bytes,
            uint64_t draft_va) {
        if (anchor <= 0 || target_oldest < 0 || target_oldest >= anchor ||
            cfg.ring_cap <= 0 || cfg.row_bytes == 0 ||
            layers.size() != G::kNumLayers) return std::nullopt;
        const int64_t t_rows64 = static_cast<int64_t>(anchor) - target_oldest;
        if (t_rows64 <= 0 || t_rows64 > cfg.ring_cap || t_rows64 > (1 << 20)) return std::nullopt;
        const int32_t t_rows = static_cast<int32_t>(t_rows64);
        SwaCheckpointPlan result{};
        if (!slot_host || !slot_host_bytes ||
            slot_host_bytes > (std::numeric_limits<uint64_t>::max() - slot_host)) return std::nullopt;
        Builder b{&result, slot_host + slot_host_bytes};
        uint64_t host_cur = slot_host;
        auto add_save_split = [&](uint64_t base, int32_t cap, int32_t oldest, int32_t rows,
                                  uint32_t row_bytes) -> bool {
            if (cap <= 0 || rows <= 0 || row_bytes == 0) return false;
            const int32_t s0 = oldest % cap;
            const int32_t n1 = std::min(rows, cap - s0);
            const int32_t n2 = rows - n1;
            const uint64_t b1 = static_cast<uint64_t>(n1) * row_bytes;
            const uint64_t b2 = static_cast<uint64_t>(n2) * row_bytes;
            if (b1 > (1u << 30) || b2 > (1u << 30)) return false;
            const uint64_t off = static_cast<uint64_t>(s0) * row_bytes;
            if (!b.add_save(base + off, host_cur, b1)) return false;
            host_cur += b1;
            if (n2 > 0) {
                if (!b.add_save(base, host_cur, b2)) return false;
                host_cur += b2;
            }
            return true;
        };
        for (uint32_t i = 0; i < G::kNumLayers; ++i) {
            if (G::is_global_layer(i)) continue;
            const auto& lv = layers[static_cast<size_t>(i)];
            if (!add_save_split(static_cast<uint64_t>(lv.k_cache), cfg.ring_cap,
                                target_oldest, t_rows, cfg.row_bytes) ||
                !add_save_split(static_cast<uint64_t>(lv.v_cache), cfg.ring_cap,
                                target_oldest, t_rows, cfg.row_bytes)) return std::nullopt;
        }
        if (cfg.has_draft) {
            if (!draft_oldest || *draft_oldest < 0 || *draft_oldest >= anchor || !draft_va ||
                cfg.draft_cap <= 0 || cfg.draft_win <= 0 || cfg.draft_row_bytes == 0) return std::nullopt;
            const int64_t d_rows64 = static_cast<int64_t>(anchor) - *draft_oldest;
            if (d_rows64 <= 0 || d_rows64 > cfg.draft_cap || d_rows64 > (1 << 20)) return std::nullopt;
            const int32_t d_rows = static_cast<int32_t>(d_rows64);
            const uint64_t per_kv = static_cast<uint64_t>(cfg.draft_cap) * cfg.draft_row_bytes;
            for (uint32_t l = 0; l < D::kNumLayers; ++l) {
                const uint64_t k_base = draft_va + static_cast<uint64_t>(l * 2u) * per_kv;
                const uint64_t v_base = draft_va + static_cast<uint64_t>(l * 2u + 1u) * per_kv;
                if (!add_save_split(k_base, cfg.draft_cap, *draft_oldest, d_rows, cfg.draft_row_bytes) ||
                    !add_save_split(v_base, cfg.draft_cap, *draft_oldest, d_rows, cfg.draft_row_bytes))
                    return std::nullopt;
            }
        }
        if (!result.count || !result.bytes) return std::nullopt;
        return result;
    }

    // Build GTT->device restore spans for the requested target rows and (when
    // non-zero) draft rows out of the saved slot layout.
    template <typename Layers>
    [[nodiscard]] static std::optional<SwaCheckpointPlan> restore_plan(
            const Layers& layers, const SwaCheckpointConfig& cfg,
            const SwaCheckpointSlot& slot,
            int32_t target_earliest, int32_t target_rows,
            int32_t draft_earliest, int32_t draft_rows,
            uint64_t slot_host, uint64_t slot_host_bytes,
            uint64_t draft_va) {
        if (anchor_invalid(slot, cfg, layers.size()) ||
            target_earliest < 0 || target_rows < 0 || target_rows > (1 << 20) ||
            draft_rows < 0 || draft_rows > (1 << 20)) return std::nullopt;
        if (target_rows > 0 && (target_earliest < slot.target.oldest_pos ||
            static_cast<int64_t>(target_earliest) + target_rows > slot.target.anchor_pos))
            return std::nullopt;
        if (!slot_host || !slot_host_bytes ||
            slot_host_bytes > (std::numeric_limits<uint64_t>::max() - slot_host)) return std::nullopt;
        SwaCheckpointPlan result{};
        Builder b{&result, slot_host + slot_host_bytes};
        const uint64_t target_ck_rows = static_cast<uint64_t>(slot.target.stored_end - slot.target.oldest_pos);
        const uint64_t target_layer_bytes = target_ck_rows * cfg.row_bytes;
        const uint64_t target_total =
            static_cast<uint64_t>(G::kNumSwaLayers) * 2ull * target_layer_bytes;
        if (target_total > slot_host_bytes) return std::nullopt;
        auto add_restore_split = [&](uint64_t base, int32_t cap, int32_t earliest, int32_t rows,
                                     uint32_t row_bytes, uint64_t host_src) -> bool {
            if (cap <= 0 || rows <= 0 || row_bytes == 0) return false;
            const int32_t d0 = earliest % cap;
            const int32_t n1 = std::min(rows, cap - d0);
            const int32_t n2 = rows - n1;
            const uint64_t b1 = static_cast<uint64_t>(n1) * row_bytes;
            const uint64_t b2 = static_cast<uint64_t>(n2) * row_bytes;
            if (b1 > (1u << 30) || b2 > (1u << 30)) return false;
            const uint64_t off = static_cast<uint64_t>(d0) * row_bytes;
            if (!b.add_restore(host_src, base + off, b1)) return false;
            if (n2 > 0) {
                if (!b.add_restore(host_src + b1, base, b2)) return false;
            }
            return true;
        };
        if (target_rows > 0) {
            const uint64_t src_row = static_cast<uint64_t>(target_earliest - slot.target.oldest_pos);
            if (src_row + static_cast<uint64_t>(target_rows) > target_ck_rows) return std::nullopt;
            uint32_t sw_i = 0;
            for (uint32_t i = 0; i < G::kNumLayers; ++i) {
                if (G::is_global_layer(i)) continue;
                const auto& lv = layers[static_cast<size_t>(i)];
                const uint64_t k_src = slot_host +
                    (static_cast<uint64_t>(sw_i) * 2ull) * target_layer_bytes + src_row * cfg.row_bytes;
                const uint64_t v_src = slot_host +
                    (static_cast<uint64_t>(sw_i) * 2ull + 1ull) * target_layer_bytes + src_row * cfg.row_bytes;
                if (!add_restore_split(static_cast<uint64_t>(lv.k_cache), cfg.ring_cap,
                                       target_earliest, target_rows, cfg.row_bytes, k_src) ||
                    !add_restore_split(static_cast<uint64_t>(lv.v_cache), cfg.ring_cap,
                                       target_earliest, target_rows, cfg.row_bytes, v_src))
                    return std::nullopt;
                ++sw_i;
            }
            if (sw_i != G::kNumSwaLayers) return std::nullopt;
        }
        if (draft_rows > 0) {
            if (!cfg.has_draft || !slot.has_draft || !slot.draft.valid() || !draft_va ||
                cfg.draft_cap <= 0 || cfg.draft_row_bytes == 0) return std::nullopt;
            if (draft_earliest < slot.draft.oldest_pos ||
                static_cast<int64_t>(draft_earliest) + draft_rows > slot.draft.anchor_pos)
                return std::nullopt;
            const uint64_t d_ck_rows = static_cast<uint64_t>(slot.draft.stored_end - slot.draft.oldest_pos);
            const uint64_t d_layer_bytes = d_ck_rows * cfg.draft_row_bytes;
            const uint64_t draft_total = static_cast<uint64_t>(D::kNumLayers) * 2ull * d_layer_bytes;
            if (target_total > slot_host_bytes || draft_total > slot_host_bytes - target_total)
                return std::nullopt;
            const uint64_t draft_host = slot_host + target_total;
            const uint64_t src_row = static_cast<uint64_t>(draft_earliest - slot.draft.oldest_pos);
            if (src_row + static_cast<uint64_t>(draft_rows) > d_ck_rows) return std::nullopt;
            const uint64_t per_kv = static_cast<uint64_t>(cfg.draft_cap) * cfg.draft_row_bytes;
            for (uint32_t l = 0; l < D::kNumLayers; ++l) {
                const uint64_t k_dst = draft_va + static_cast<uint64_t>(l * 2u) * per_kv;
                const uint64_t v_dst = draft_va + static_cast<uint64_t>(l * 2u + 1u) * per_kv;
                const uint64_t k_src = draft_host +
                    (static_cast<uint64_t>(l) * 2ull) * d_layer_bytes + src_row * cfg.draft_row_bytes;
                const uint64_t v_src = draft_host +
                    (static_cast<uint64_t>(l) * 2ull + 1ull) * d_layer_bytes + src_row * cfg.draft_row_bytes;
                if (!add_restore_split(k_dst, cfg.draft_cap, draft_earliest, draft_rows,
                                       cfg.draft_row_bytes, k_src) ||
                    !add_restore_split(v_dst, cfg.draft_cap, draft_earliest, draft_rows,
                                       cfg.draft_row_bytes, v_src))
                    return std::nullopt;
            }
        }
        if (!result.count) result.bytes = 0;
        return result;
    }

private:
    [[nodiscard]] static bool anchor_invalid(const SwaCheckpointSlot& slot,
                                             const SwaCheckpointConfig& cfg,
                                             size_t layer_count) noexcept {
        return !slot.occupied || !slot.target.valid() || layer_count != G::kNumLayers ||
               cfg.ring_cap <= 0 || cfg.row_bytes == 0 || slot.target.stored_end-slot.target.oldest_pos>cfg.ring_cap ||
               (slot.has_draft && (!slot.draft.valid() || cfg.draft_cap <= 0 ||
                                   cfg.draft_row_bytes == 0 || slot.draft.stored_end-slot.draft.oldest_pos>cfg.draft_cap));
    }
};

} // namespace strata::kfd
