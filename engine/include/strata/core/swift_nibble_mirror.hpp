// q4_lite gfx1101: an immutable mirror of ONE layer's gate/up. Raw GGUF slots,
// down weights, CPU, PCIe staging and prefill never hold a converted layout.
#pragma once
#include "strata/core/expert_nibble.hpp"
#include <charconv>
#include <cstring>

namespace strata::core::swift_nibble {
constexpr int kExperts = 256;
constexpr size_t kMirrorBytes = nibble::kGuBytes * kExperts;
// Temporary: two raw and two expanded slots, a pair of complete grouped
// outputs plus workspace. 16 MiB covers the supported down layouts; refuse
// any larger staging request rather than intrude on the configured reserve.
inline bool has_room(size_t free_bytes, int reserve_mib, const nibble::LayerVram& v) {
    constexpr size_t scratch = 16u << 20;
    if (v.raw_bytes > (3u << 20) || v.slot_bytes > (3u << 20)) return false;
    const uint64_t reserve = reserve_mib > 0 ? (uint64_t) reserve_mib << 20 : 0;
    return free_bytes >= reserve + kMirrorBytes + scratch;
}

// No variable means off; an explicitly malformed request must not pick layer 0.
inline int parse_layer(const char* value) {
    if (!value) return -1;
    int l = -1;
    const char* end = value + std::strlen(value);
    auto r = std::from_chars(value, end, l);
    return r.ec == std::errc{} && r.ptr == end && l >= 0 && l < 40 ? l : -2;
}

inline nibble::LayerVram plan(const kernels::cpu::NativeFmt& f) {
    if (!nibble::fmt_built(f.gu_type) || f.had_gu || f.had_d || f.had_block || f.bytes < f.down_off) return {};
    nibble::Config c;
    c.on = true;
    return nibble::plan_layer(0, f, c);
}

// The single-device program publishes once, only after all startup checks,
// before verifier capture. No cache address is used as an expert identity.
struct Active { int layer = -1; const uint8_t* codes = nullptr; };
inline Active active{};
inline void publish(int l, const uint8_t* codes) { active = {l, codes}; }
inline bool selected(int64_t l, bool vram) { return vram && active.codes != nullptr && active.layer == l; }

// Group entries are sorted; ent_dst returns the original routing position.
// Called only for a nonempty group under the existing grouped-plan contract.
STRATA_NIB_HD inline int expert(const int32_t* ids, const int32_t* dst, int first) {
    const int e = ids[dst[first]];
    return (unsigned) e < (unsigned) kExperts ? e : -1;
}
}  // namespace strata::core::swift_nibble
