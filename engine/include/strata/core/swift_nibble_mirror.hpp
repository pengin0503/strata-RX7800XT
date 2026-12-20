// q4_lite gfx1101: an immutable gate/up nibble mirror supporting full-layer
// (276 MiB) and opt-in hot-expert subset / multi-layer budget-capped modes.
// Raw GGUF slots, down weights, CPU, PCIe staging and prefill never hold a
// converted layout; unmirrored experts fall back to raw GGUF in-kernel.
#pragma once
#include "strata/core/expert_nibble.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::core::swift_nibble {
constexpr int kLayers = 40;
constexpr int kExperts = 256;
constexpr size_t kMirrorBytes = nibble::kGuBytes * kExperts;
constexpr size_t kMirrorHeaderBytes = 1024u;  // 256-byte aligned header preceding mirrored slots
constexpr uint32_t kMirrorHeaderMagic = 0x534E4D32u;  // 'SNM2'
constexpr int kMaxBudgetMib = 15872;  // RX 7800 XT headless safe VRAM cap (15872 MiB)

static_assert(kMirrorHeaderBytes % nibble::kSlotAlign == 0,
              "swift_nibble: MirrorHeaderBytes must preserve 256-byte slot alignment");

// Device-visible header placed at byte 0 of every mirror buffer. Maps expert ID
// (0..255) to a compact slot index [0..capacity-1], or -1 when unmirrored.
struct alignas(256) MirrorHeader {
    uint32_t magic = kMirrorHeaderMagic;
    uint32_t capacity = 0;
    int16_t slot_of[kExperts];
    uint8_t pad[kMirrorHeaderBytes - sizeof(uint32_t) * 2 - sizeof(int16_t) * kExperts];
};
static_assert(sizeof(MirrorHeader) == kMirrorHeaderBytes,
              "swift_nibble: MirrorHeader must be exactly kMirrorHeaderBytes");

inline void init_header(MirrorHeader& h, const std::vector<int>& experts) {
    h = MirrorHeader{};
    h.magic = kMirrorHeaderMagic;
    const size_t cap = (std::min)(experts.size(), static_cast<size_t>(kExperts));
    h.capacity = static_cast<uint32_t>(cap);
    std::memset(h.pad, 0, sizeof(h.pad));
    for (int i = 0; i < kExperts; ++i) h.slot_of[i] = -1;
    for (size_t s = 0; s < cap; ++s) {
        const int e = experts[s];
        if (e >= 0 && e < kExperts && h.slot_of[e] < 0) h.slot_of[e] = static_cast<int16_t>(s);
    }
}

STRATA_NIB_HD inline constexpr size_t mirror_alloc_bytes(int n_experts) {
    if (n_experts <= 0) return 0u;
    const size_t n = static_cast<size_t>(n_experts);
    if (n > (static_cast<size_t>(-1) - kMirrorHeaderBytes) / nibble::kGuBytes) return 0u;
    return kMirrorHeaderBytes + n * nibble::kGuBytes;
}

// Resolves expert_id inside a mirror buffer. Returns nullptr if unmirrored
// (caller falls back to raw GGUF grp_ptr[g]); returns invalid_magic=true if
// header magic is corrupted so the kernel can trap rather than read garbage.
STRATA_NIB_HD inline const uint8_t* resolve_slot(const uint8_t* mirror, int expert_id, bool& invalid_magic) {
    invalid_magic = false;
    if (mirror == nullptr || static_cast<unsigned>(expert_id) >= static_cast<unsigned>(kExperts)) return nullptr;
    if ((reinterpret_cast<uintptr_t>(mirror) & (nibble::kSlotAlign - 1u)) != 0u) {
        invalid_magic = true;
        return nullptr;
    }
    uint32_t magic = 0;
    uint32_t capacity = 0;
    int16_t slot_raw = -1;
    std::memcpy(&magic, mirror + offsetof(MirrorHeader, magic), sizeof(magic));
    if (magic != kMirrorHeaderMagic) {
        invalid_magic = true;
        return nullptr;
    }
    std::memcpy(&capacity, mirror + offsetof(MirrorHeader, capacity), sizeof(capacity));
    std::memcpy(&slot_raw, mirror + offsetof(MirrorHeader, slot_of) + static_cast<size_t>(expert_id) * sizeof(int16_t),
                sizeof(slot_raw));
    const int idx = static_cast<int>(slot_raw);
    if (idx < 0 || static_cast<uint32_t>(idx) >= capacity || static_cast<uint32_t>(idx) >= static_cast<uint32_t>(kExperts)) {
        return nullptr;
    }
    return mirror + kMirrorHeaderBytes + static_cast<size_t>(idx) * nibble::kGuBytes;
}

// Temporary: two raw and two expanded slots, a pair of complete grouped
// outputs plus workspace. 16 MiB covers the supported down layouts; refuse
// any larger staging request rather than intrude on the configured reserve.
inline bool has_room_for(size_t free_bytes, int reserve_mib, size_t mirror_bytes, const nibble::LayerVram& v) {
    constexpr size_t scratch = 16u << 20;
    if (mirror_bytes == 0 || v.raw_bytes > (3u << 20) || v.slot_bytes > (3u << 20)) return false;
    const uint64_t reserve = reserve_mib > 0 ? (uint64_t) reserve_mib << 20 : 0;
    if (reserve > UINT64_MAX - scratch || mirror_bytes > UINT64_MAX - reserve - scratch) return false;
    return free_bytes >= reserve + mirror_bytes + scratch;
}

inline bool has_room(size_t free_bytes, int reserve_mib, const nibble::LayerVram& v) {
    return has_room_for(free_bytes, reserve_mib, kMirrorBytes, v);
}

// No variable means off; an explicitly malformed request must not pick layer 0.
inline int parse_layer(const char* value) {
    if (!value) return -1;
    int l = -1;
    const char* end = value + std::strlen(value);
    auto r = std::from_chars(value, end, l);
    return r.ec == std::errc{} && r.ptr == end && l >= 0 && l < kLayers ? l : -2;
}

// Parses a strictly positive integer in [1, max_val]; returns 0 if unset, -1 if malformed/out of range.
inline int parse_positive_int(const char* value, int max_val) {
    if (!value || value[0] == '\0') return 0;
    int v = 0;
    const char* end = value + std::strlen(value);
    auto r = std::from_chars(value, end, v);
    return r.ec == std::errc{} && r.ptr == end && v >= 1 && v <= max_val ? v : -1;
}

// Parses a comma-separated list of integers or inclusive ranges (e.g. "0-3,8,12-15")
// bounded by [0, max_exclusive), preserving first-seen order without duplicates.
// Returns false on any malformed token or out-of-range value.
inline bool parse_id_list(const char* value, int max_exclusive, std::vector<int>& out) {
    out.clear();
    if (!value || value[0] == '\0' || max_exclusive <= 0) return false;
    std::vector<uint8_t> seen(static_cast<size_t>(max_exclusive), 0);
    const char* p = value;
    const char* end = value + std::strlen(value);
    while (p < end) {
        const char* comma = p;
        while (comma < end && *comma != ',') ++comma;
        if (comma == p) return false;  // empty token (leading/trailing/double comma)
        const char* dash = p;
        while (dash < comma && *dash != '-') ++dash;
        int lo = -1, hi = -1;
        if (dash == comma) {
            auto r = std::from_chars(p, comma, lo);
            if (r.ec != std::errc{} || r.ptr != comma || lo < 0 || lo >= max_exclusive) return false;
            hi = lo;
        } else {
            if (dash == p || dash + 1 == comma) return false;
            auto r0 = std::from_chars(p, dash, lo);
            auto r1 = std::from_chars(dash + 1, comma, hi);
            if (r0.ec != std::errc{} || r0.ptr != dash || r1.ec != std::errc{} || r1.ptr != comma ||
                lo < 0 || hi < lo || hi >= max_exclusive) {
                return false;
            }
        }
        for (int id = lo; id <= hi; ++id) {
            if (!seen[static_cast<size_t>(id)]) {
                seen[static_cast<size_t>(id)] = 1;
                out.push_back(id);
            }
        }
        p = comma;
        if (p < end) {
            ++p;
            if (p == end) return false;  // trailing comma
        }
    }
    return !out.empty();
}

// Budget-capped subset/multi-layer mirror plan.
struct BudgetPlan {
    bool ok = false;
    bool subset_mode = false;
    std::vector<int> layers;
    std::vector<int> experts_per_layer;  // ordered subset of hot expert IDs mirrored in each layer
    size_t total_bytes = 0;
};

// Plans single-layer or multi-layer mirroring within an optional strict MiB budget.
// - budget_mib == 0 && layers_env == nullptr && hot_env == nullptr && max_exp_env == nullptr:
//   legacy full single-layer mode (256 experts on primary_layer).
// - Otherwise: enforces strict budget_mib (if > 0) across all chosen layers so the
//   mirror fits cleanly inside a 15360 MiB cap without evicting 276 MiB of experts.
inline BudgetPlan plan_budget(int primary_layer, const char* layers_env, const char* budget_mib_env,
                              const char* hot_experts_env, const char* max_experts_env) {
    BudgetPlan bp{};
    if (primary_layer < 0 || primary_layer >= kLayers) return bp;

    const bool has_layers = layers_env != nullptr && layers_env[0] != '\0';
    const bool has_budget = budget_mib_env != nullptr && budget_mib_env[0] != '\0';
    const bool has_hot = hot_experts_env != nullptr && hot_experts_env[0] != '\0';
    const bool has_max = max_experts_env != nullptr && max_experts_env[0] != '\0';

    if (has_layers) {
        if (!parse_id_list(layers_env, kLayers, bp.layers)) return bp;
    } else {
        bp.layers.push_back(primary_layer);
    }

    const int budget_mib = parse_positive_int(budget_mib_env, kMaxBudgetMib);
    if (has_budget && budget_mib < 0) return bp;

    const int max_exp = parse_positive_int(max_experts_env, kExperts);
    if (has_max && max_exp < 0) return bp;

    std::vector<int> candidates;
    if (has_hot) {
        if (!parse_id_list(hot_experts_env, kExperts, candidates)) return bp;
    } else {
        candidates.reserve(kExperts);
        for (int e = 0; e < kExperts; ++e) candidates.push_back(e);
    }

    int per_layer_cap = static_cast<int>(candidates.size());
    if (max_exp > 0 && max_exp < per_layer_cap) per_layer_cap = max_exp;

    if (budget_mib > 0) {
        const uint64_t budget_bytes = static_cast<uint64_t>(budget_mib) << 20;
        const uint64_t header_total = static_cast<uint64_t>(bp.layers.size()) * static_cast<uint64_t>(kMirrorHeaderBytes);
        if (budget_bytes <= header_total) return bp;
        const uint64_t total_slots = (budget_bytes - header_total) / static_cast<uint64_t>(nibble::kGuBytes);
        const int budget_per_layer = static_cast<int>(total_slots / static_cast<uint64_t>(bp.layers.size()));
        if (budget_per_layer < 1) return bp;
        if (budget_per_layer < per_layer_cap) per_layer_cap = budget_per_layer;
    }

    if (per_layer_cap < 1) return bp;
    bp.experts_per_layer.assign(candidates.begin(), candidates.begin() + per_layer_cap);
    bp.total_bytes = bp.layers.size() * mirror_alloc_bytes(per_layer_cap);
    bp.subset_mode = (per_layer_cap < kExperts) || (bp.layers.size() > 1) || has_budget || has_hot || has_max;
    bp.ok = true;
    return bp;
}

inline nibble::LayerVram plan(const kernels::cpu::NativeFmt& f) {
    if (!nibble::fmt_built(f.gu_type) || f.had_gu || f.had_d || f.had_block || f.bytes < f.down_off) return {};
    nibble::Config c;
    c.on = true;
    return nibble::plan_layer(0, f, c);
}

// The single-device program publishes once, only after all startup checks,
// before verifier capture. No cache address is used as an expert identity.
struct Active {
    int layer = -1;
    const uint8_t* codes = nullptr;
    std::array<const uint8_t*, kLayers> layer_codes{};
};
inline Active active{};

inline void clear_all() {
    active.layer = -1;
    active.codes = nullptr;
    active.layer_codes.fill(nullptr);
}

inline void publish(int l, const uint8_t* codes) {
    active.layer_codes.fill(nullptr);
    active.layer = l;
    active.codes = codes;
    if (l >= 0 && l < kLayers && codes != nullptr) {
        active.layer_codes[static_cast<size_t>(l)] = codes;
    }
}

inline void publish_layer(int l, const uint8_t* codes) {
    if (l < 0 || l >= kLayers) return;
    active.layer_codes[static_cast<size_t>(l)] = codes;
    if (codes != nullptr && active.codes == nullptr) {
        active.layer = l;
        active.codes = codes;
    } else if (codes == nullptr && active.layer == l) {
        active.layer = -1;
        active.codes = nullptr;
        for (int i = 0; i < kLayers; ++i) {
            if (active.layer_codes[static_cast<size_t>(i)] != nullptr) {
                active.layer = i;
                active.codes = active.layer_codes[static_cast<size_t>(i)];
                break;
            }
        }
    }
}

inline const uint8_t* codes_for(int64_t l) {
    if (l < 0 || l >= kLayers) return nullptr;
    const uint8_t* ptr = active.layer_codes[static_cast<size_t>(l)];
    if (ptr != nullptr) return ptr;
    return (active.codes != nullptr && active.layer == l) ? active.codes : nullptr;
}

inline bool selected(int64_t l, bool vram) {
    if (!vram || l < 0 || l >= kLayers) return false;
    const uint8_t* ptr = active.layer_codes[static_cast<size_t>(l)];
    if (ptr != nullptr) {
        active.layer = static_cast<int>(l);
        active.codes = ptr;
        return true;
    }
    return active.codes != nullptr && active.layer == l;
}

// Group entries are sorted; ent_dst returns the original routing position.
// Called only for a nonempty group under the existing grouped-plan contract.
STRATA_NIB_HD inline int expert(const int32_t* ids, const int32_t* dst, int first) {
    if (ids == nullptr || dst == nullptr || first < 0) return -1;
    const int pos = dst[first];
    if (pos < 0) return -1;
    const int e = ids[pos];
    return static_cast<unsigned>(e) < static_cast<unsigned>(kExperts) ? e : -1;
}
}  // namespace strata::core::swift_nibble
