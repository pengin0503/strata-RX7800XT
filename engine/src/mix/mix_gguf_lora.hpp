#pragma once

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "strata/kernels/lm_head_lora.hpp"

namespace strata::mix {

namespace lora_detail {

inline std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

inline bool parse_nonneg_int(std::string_view raw, int& out_val) noexcept {
    const std::string_view s = trim_sv(raw);
    if (s.empty()) return false;
    long long acc = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        acc = acc * 10LL + static_cast<long long>(ch - '0');
        if (acc > static_cast<long long>(INT_MAX)) return false;
    }
    out_val = static_cast<int>(acc);
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_mul_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool parse_finite_float(std::string_view raw, float& out_val) noexcept {
    if (raw.empty() || raw.size() >= 64) return false;
    char buf[64];
    std::memcpy(buf, raw.data(), raw.size());
    buf[raw.size()] = '\0';
    char* endp = nullptr;
    const float v = std::strtof(buf, &endp);
    if (!endp || endp == buf || *endp != '\0' || !std::isfinite(v)) return false;
    out_val = v;
    return true;
}

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
    size_t operator()(const std::string& s) const noexcept {
        return std::hash<std::string_view>{}(s);
    }
    size_t operator()(const char* s) const noexcept {
        return std::hash<std::string_view>{}(s ? std::string_view(s) : std::string_view{});
    }
};

}  // namespace lora_detail

struct GgufLoraSpec {
    std::string path;
    float scale = 1.0f;
};

// Parse STRATA_MIX_LORAS env string: semicolon-separated "path" or "path@scale".
inline std::vector<GgufLoraSpec> parse_lora_env_specs(const char* env_val) {
    std::vector<GgufLoraSpec> specs;
    if (!env_val || !*env_val) return specs;
    const std::string_view s(env_val);
    size_t start = 0;
    while (start <= s.size()) {
        const size_t sep = s.find(';', start);
        const std::string_view item = lora_detail::trim_sv(
            (sep == std::string_view::npos) ? s.substr(start) : s.substr(start, sep - start));
        if (!item.empty()) {
            GgufLoraSpec spec;
            const size_t at = item.rfind('@');
            if (at != std::string_view::npos && at > 0 && at + 1 < item.size()) {
                float parsed = 1.0f;
                if (lora_detail::parse_finite_float(item.substr(at + 1), parsed)) {
                    spec.path.assign(item.substr(0, at));
                    spec.scale = parsed;
                } else {
                    spec.path.assign(item);
                }
            } else {
                spec.path.assign(item);
            }
            if (!spec.path.empty()) specs.push_back(std::move(spec));
        }
        if (sep == std::string_view::npos) break;
        start = sep + 1;
    }
    return specs;
}

// Parse STRATA_MIX_LORA_LAYER_SCALES syntax: semicolon-separated "L:scale" or "start-end:scale".
inline void parse_mix_lora_layer_scales(const std::string& spec,
                                        std::vector<std::tuple<int, int, float>>& out_ranges) {
    out_ranges.clear();
    if (spec.empty()) return;
    const std::string_view sv(spec);
    size_t start = 0;
    while (start <= sv.size()) {
        const size_t sep = sv.find(';', start);
        const std::string_view item = lora_detail::trim_sv(
            (sep == std::string_view::npos) ? sv.substr(start) : sv.substr(start, sep - start));
        if (!item.empty()) {
            const size_t colon = item.find(':');
            if (colon != std::string_view::npos && colon > 0 && colon + 1 < item.size()) {
                const std::string_view lhs = lora_detail::trim_sv(item.substr(0, colon));
                const std::string_view rhs = lora_detail::trim_sv(item.substr(colon + 1));
                if (!lhs.empty() && !rhs.empty()) {
                    float scale = 1.0f;
                    if (lora_detail::parse_finite_float(rhs, scale)) {
                        const size_t dash = lhs.find('-');
                        int lo = 0, hi = 0;
                        bool ok = false;
                        if (dash == std::string_view::npos) {
                            ok = lora_detail::parse_nonneg_int(lhs, lo);
                            hi = lo;
                        } else {
                            ok = lora_detail::parse_nonneg_int(lhs.substr(0, dash), lo) &&
                                 lora_detail::parse_nonneg_int(lhs.substr(dash + 1), hi) &&
                                 (lo <= hi);
                        }
                        if (ok) out_ranges.emplace_back(lo, hi, scale);
                    }
                }
            }
        }
        if (sep == std::string_view::npos) break;
        start = sep + 1;
    }
}

inline uint16_t f16_bits_from_bf16_bits(uint16_t bf16) {
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return strata::kernels::lm_head_lora::f16_bits_from_f32(f);
}

struct GgufLoraInspectReport {
    float alpha_default = 0.0f;
    int total_tensors = 0;
    int matched_pairs = 0;
    int split_qkv_gate_pairs = 0;
    int skipped_tensors = 0;
    int max_rank = 0;
    int active_layers = 0;
    uint64_t active_layer_mask = 0;
    static constexpr uint64_t kMallBudgetBytes = 52ULL << 20;
    uint64_t estimated_vram_bytes = 0;
    uint64_t estimated_q8_vram_bytes = 0;

    uint64_t total_bytes() const { return estimated_vram_bytes; }
    bool fits_mall_budget(bool q8_0 = false) const noexcept {
        return (q8_0 ? estimated_q8_vram_bytes : estimated_vram_bytes) <= kMallBudgetBytes;
    }
    double estimated_vram_mib() const { return static_cast<double>(estimated_vram_bytes) / 1048576.0; }
    double q8_compression_ratio() const {
        return (estimated_q8_vram_bytes > 0)
                   ? (static_cast<double>(estimated_vram_bytes) / static_cast<double>(estimated_q8_vram_bytes))
                   : 0.0;
    }

    int lm_head = 0, attn_q = 0, attn_k = 0, attn_v = 0;
    int gdn_qkv = 0, gdn_z = 0, attn_out = 0;
    int sh_gate = 0, sh_up = 0, sh_down = 0;
    int moe_gate = 0, moe_up = 0, moe_down = 0;
};

struct GgufLoraPairHost {
    int rank = 0;
    int k_in = 0;
    int n_out = 0;
    int n_exp = 0;
    float alpha = 0.0f;
    float eff_scale = 1.0f;
    bool is_q8_0 = false;
    std::vector<uint16_t> a_f16;
    std::vector<uint16_t> b_f16;
    std::vector<uint8_t> a_q8;
    std::vector<uint8_t> b_q8;

    bool valid() const {
        return rank > 0 && k_in > 0 && n_out > 0 &&
               ((!a_f16.empty() && !b_f16.empty()) || (is_q8_0 && !a_q8.empty() && !b_q8.empty()));
    }

    bool is_active() const { return valid() && eff_scale != 0.0f; }

    static void dequant_q8_0_to_f16(const std::vector<uint8_t>& q8,
                                    size_t n_elems,
                                    std::vector<uint16_t>& out_f16) {
        out_f16.resize(n_elems);
        if (n_elems == 0) return;
        const size_t blocks = std::min(n_elems / size_t{32}, q8.size() / size_t{34});
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t* blk = q8.data() + b * size_t{34};
            uint16_t d_f16 = 0;
            std::memcpy(&d_f16, blk, sizeof(uint16_t));
            const float d = strata::kernels::lm_head_lora::f32_from_f16_bits(d_f16);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            uint16_t* out_blk = out_f16.data() + b * size_t{32};
            for (int k = 0; k < 32; ++k) {
                out_blk[k] = strata::kernels::lm_head_lora::f16_bits_from_f32(d * static_cast<float>(qs[k]));
            }
        }
        const size_t filled = blocks * size_t{32};
        if (filled < n_elems) {
            std::fill(out_f16.begin() + static_cast<std::ptrdiff_t>(filled), out_f16.end(), uint16_t{0});
        }
    }
};

struct GgufLoraLayerHost {
    GgufLoraPairHost attn_q, attn_k, attn_v;
    GgufLoraPairHost gdn_qkv, gdn_z, attn_out;
    GgufLoraPairHost sh_gate, sh_up, sh_down;
    GgufLoraPairHost moe_gate, moe_up, moe_down;
};

struct GgufLoraHost {
    static constexpr int kQwen4GdnQkvRows = 8192;
    static constexpr int kQwen4GdnZRows = 4096;
    static constexpr int kQwen4GdnQkvGateRows = kQwen4GdnQkvRows + kQwen4GdnZRows;
    static constexpr int kMaxLayerScaleIndex = 4096;

    float alpha_default = 0.0f;
    float user_scale = 1.0f;
    GgufLoraPairHost lm_head;
    std::vector<GgufLoraLayerHost> layers;
    std::vector<float> layer_scales;
    int loaded_pair_count = 0;
    int split_fused_count = 0;
    std::vector<std::string> skipped_tensors;

    static bool is_gguf_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4] = {};
        f.read(magic, 4);
        return f.gcount() == 4 && std::memcmp(magic, "GGUF", 4) == 0;
    }

    static void dequant_q8_0_to_f16(const std::vector<uint8_t>& q8,
                                    size_t n_elems,
                                    std::vector<uint16_t>& out_f16) {
        GgufLoraPairHost::dequant_q8_0_to_f16(q8, n_elems, out_f16);
    }

    static float compute_effective_scale(float alpha, int rank, float u_scale) {
        if (rank <= 0 || !std::isfinite(alpha) || !std::isfinite(u_scale)) return 0.0f;
        const float eff = (alpha > 0.0f) ? (u_scale * alpha / static_cast<float>(rank)) : u_scale;
        return std::isfinite(eff) ? eff : 0.0f;
    }

    void set_layer_scale(int il, float s) {
        if (il < 0 || il >= kMaxLayerScaleIndex || !std::isfinite(s)) return;
        const size_t idx = static_cast<size_t>(il);
        if (idx >= layer_scales.size()) {
            layer_scales.resize(std::max(idx + 1, layers.size()), 1.0f);
        }
        layer_scales[idx] = s;
    }

    void set_layer_range_scale(int start_layer, int end_layer, float s) {
        if (!std::isfinite(s) || start_layer > end_layer || end_layer < 0) return;
        const int lo = std::max(0, start_layer);
        const int max_hi = layers.empty()
                               ? (kMaxLayerScaleIndex - 1)
                               : std::min(kMaxLayerScaleIndex - 1, static_cast<int>(layers.size()) - 1);
        const int hi = std::min(end_layer, max_hi);
        if (lo > hi) return;
        const size_t need = std::max(static_cast<size_t>(hi) + 1u, layers.size());
        if (need > layer_scales.size()) layer_scales.resize(need, 1.0f);
        std::fill(layer_scales.begin() + static_cast<std::ptrdiff_t>(lo),
                  layer_scales.begin() + static_cast<std::ptrdiff_t>(hi) + 1, s);
    }

    void apply_layer_scale_spec(const std::string& spec) {
        std::vector<std::tuple<int, int, float>> ranges;
        parse_mix_lora_layer_scales(spec, ranges);
        for (const auto& [lo, hi, s] : ranges) set_layer_range_scale(lo, hi, s);
    }

    float get_layer_scale(int il) const {
        if (il < 0 || static_cast<size_t>(il) >= layer_scales.size()) return 1.0f;
        return layer_scales[static_cast<size_t>(il)];
    }

    float effective_pair_scale(int il, const GgufLoraPairHost& p) const {
        return p.is_active() ? (p.eff_scale * get_layer_scale(il)) : 0.0f;
    }

private:
    enum class TargetKind {
        None, LmHead,
        AttnQ, AttnK, AttnV, GdnQkv, GdnZ, AttnQkvGate, AttnOut,
        ShGate, ShUp, ShDown, MoeGate, MoeUp, MoeDown,
    };

    struct TensorInfo {
        std::string name;
        uint32_t ndim = 0;
        uint64_t dims[4] = {1, 1, 1, 1};
        uint32_t ttype = 0;
        uint64_t offset = 0;
    };

    // GGUF metadata lookup only. Heterogeneous unordered_map::find arrived in
    // C++20; the MIX header also has standalone C++17 consumers. Preserve
    // allocation-free string_view lookups and the owning keys in both modes.
    // Newer standard libraries retain the original expected-O(1) hash path.
#if defined(__cpp_lib_generic_unordered_lookup) && __cpp_lib_generic_unordered_lookup >= 201811L
    using AlphaOverrideMap =
        std::unordered_map<std::string, float, lora_detail::TransparentStringHash, std::equal_to<>>;
#else
    using AlphaOverrideMap = std::map<std::string, float, std::less<>>;
#endif

    struct ParsedHeader {
        float alpha_default = 0.0f;
        AlphaOverrideMap alpha_overrides;
        uint64_t alignment = 32;
        uint64_t data_base = 0;
        uint64_t file_size = 0;
        std::vector<TensorInfo> infos;
    };

    struct ClassifiedTensor {
        bool is_a = false;
        bool is_b = false;
        bool is_3d = false;
        int layer_idx = -1;
        TargetKind kind = TargetKind::None;
        std::string_view base;
        std::string_view suffix;
        const char* canonical_target = "";
    };

    template <typename LayerT, typename PairT>
    static PairT* select_slot(TargetKind kind,
                              int layer_idx,
                              PairT& lm_head_slot,
                              std::vector<LayerT>& layer_slots,
                              std::unordered_map<int, PairT>& pending_qkv_gate) {
        switch (kind) {
            case TargetKind::LmHead:      return &lm_head_slot;
            case TargetKind::AttnQkvGate: return &pending_qkv_gate[layer_idx];
            case TargetKind::AttnQ:       return &layer_slots[layer_idx].attn_q;
            case TargetKind::AttnK:       return &layer_slots[layer_idx].attn_k;
            case TargetKind::AttnV:       return &layer_slots[layer_idx].attn_v;
            case TargetKind::GdnQkv:      return &layer_slots[layer_idx].gdn_qkv;
            case TargetKind::GdnZ:        return &layer_slots[layer_idx].gdn_z;
            case TargetKind::AttnOut:     return &layer_slots[layer_idx].attn_out;
            case TargetKind::ShGate:      return &layer_slots[layer_idx].sh_gate;
            case TargetKind::ShUp:        return &layer_slots[layer_idx].sh_up;
            case TargetKind::ShDown:      return &layer_slots[layer_idx].sh_down;
            case TargetKind::MoeGate:     return &layer_slots[layer_idx].moe_gate;
            case TargetKind::MoeUp:       return &layer_slots[layer_idx].moe_up;
            case TargetKind::MoeDown:     return &layer_slots[layer_idx].moe_down;
            case TargetKind::None:        return nullptr;
        }
        return nullptr;
    }

    template <typename LayerT, typename Fn>
    static void for_each_layer_pair(LayerT& L, Fn&& fn) {
        fn(L.attn_q); fn(L.attn_k); fn(L.attn_v);
        fn(L.gdn_qkv); fn(L.gdn_z); fn(L.attn_out);
        fn(L.sh_gate); fn(L.sh_up); fn(L.sh_down);
        fn(L.moe_gate); fn(L.moe_up); fn(L.moe_down);
    }

    template <typename LayerT, typename Fn>
    static void for_each_layer_pair2(const LayerT& a, const LayerT& b, Fn&& fn) {
        fn(a.attn_q, b.attn_q); fn(a.attn_k, b.attn_k); fn(a.attn_v, b.attn_v);
        fn(a.gdn_qkv, b.gdn_qkv); fn(a.gdn_z, b.gdn_z); fn(a.attn_out, b.attn_out);
        fn(a.sh_gate, b.sh_gate); fn(a.sh_up, b.sh_up); fn(a.sh_down, b.sh_down);
        fn(a.moe_gate, b.moe_gate); fn(a.moe_up, b.moe_up); fn(a.moe_down, b.moe_down);
    }

    template <typename SlotT>
    static bool apply_pair_dims(const TensorInfo& ti, const ClassifiedTensor& c, SlotT& slot, std::string& err) {
        const uint64_t kMaxIntDim = static_cast<uint64_t>(std::numeric_limits<int>::max());
        if (ti.ndim < (c.is_3d ? 3u : 2u) || ti.ndim > 4u ||
            ti.dims[0] == 0 || ti.dims[1] == 0 || ti.dims[0] > kMaxIntDim || ti.dims[1] > kMaxIntDim ||
            (c.is_3d && (ti.dims[2] == 0 || ti.dims[2] > kMaxIntDim))) {
            err = "invalid GGUF LoRA tensor dimensions for " + ti.name;
            return false;
        }
        const int r = static_cast<int>(c.is_a ? ti.dims[1] : ti.dims[0]);
        if (slot.rank > 0 && slot.rank != r) {
            err = "LoRA rank mismatch for " + std::string(c.base) + ": " + std::to_string(slot.rank) + " vs " + std::to_string(r);
            return false;
        }
        slot.rank = r;
        if (c.is_a) slot.k_in = static_cast<int>(ti.dims[0]);
        else slot.n_out = static_cast<int>(ti.dims[1]);
        if (c.is_3d) {
            const int exp = static_cast<int>(ti.dims[2]);
            if (slot.n_exp > 0 && slot.n_exp != exp) {
                err = "LoRA expert count mismatch for " + std::string(c.base) + ": " +
                      std::to_string(slot.n_exp) + " vs " + std::to_string(exp);
                return false;
            }
            slot.n_exp = exp;
        }
        return true;
    }

    static std::string_view strip_weight_suffix(std::string_view s) noexcept {
        return (s.size() > 7 && s.substr(s.size() - 7) == ".weight")
                   ? s.substr(0, s.size() - 7) : s;
    }

    static bool lookup_alpha_override(const AlphaOverrideMap& overrides,
                                      std::string_view base,
                                      int layer_idx,
                                      std::string_view suffix,
                                      const char* canonical_target,
                                      float& out_alpha) {
        if (overrides.empty()) return false;
        char stack_buf[256];
        auto try_parts = [&](std::string_view p0, std::string_view p1,
                             std::string_view p2 = {}, std::string_view p3 = {}) -> bool {
            const size_t total = p0.size() + p1.size() + p2.size() + p3.size();
            if (total <= sizeof(stack_buf)) {
                char* cur = stack_buf;
                if (!p0.empty()) { std::memcpy(cur, p0.data(), p0.size()); cur += p0.size(); }
                if (!p1.empty()) { std::memcpy(cur, p1.data(), p1.size()); cur += p1.size(); }
                if (!p2.empty()) { std::memcpy(cur, p2.data(), p2.size()); cur += p2.size(); }
                if (!p3.empty()) { std::memcpy(cur, p3.data(), p3.size()); cur += p3.size(); }
                auto it = overrides.find(std::string_view(stack_buf, total));
                if (it != overrides.end()) { out_alpha = it->second; return true; }
                return false;
            }
            std::string heap_key;
            heap_key.reserve(total);
            heap_key.append(p0).append(p1).append(p2).append(p3);
            auto it = overrides.find(std::string_view(heap_key));
            if (it != overrides.end()) { out_alpha = it->second; return true; }
            return false;
        };

        const std::string_view base_nw = strip_weight_suffix(base);
        if (try_parts(base, ".alpha")) return true;
        if (base_nw.size() != base.size() && try_parts(base_nw, ".alpha")) return true;
        if (try_parts("adapter.lora.alpha.", base)) return true;
        if (base_nw.size() != base.size() && try_parts("adapter.lora.alpha.", base_nw)) return true;
        if (layer_idx >= 0 && canonical_target && *canonical_target) {
            char idx_buf[16];
            auto [ptr, ec] = std::to_chars(idx_buf, idx_buf + sizeof(idx_buf), layer_idx);
            if (ec == std::errc{}) {
                const std::string_view idx_sv(idx_buf, static_cast<size_t>(ptr - idx_buf));
                char blk_buf[256];
                const std::string_view canon_sv(canonical_target);
                const size_t blen = 4u + idx_sv.size() + 1u + canon_sv.size() + 6u;
                if (blen <= sizeof(blk_buf)) {
                    char* cur = blk_buf;
                    std::memcpy(cur, "blk.", 4u); cur += 4u;
                    std::memcpy(cur, idx_sv.data(), idx_sv.size()); cur += idx_sv.size();
                    *cur++ = '.';
                    std::memcpy(cur, canon_sv.data(), canon_sv.size()); cur += canon_sv.size();
                    std::memcpy(cur, ".alpha", 6u);
                    auto it = overrides.find(std::string_view(blk_buf, blen));
                    if (it != overrides.end()) { out_alpha = it->second; return true; }
                } else {
                    std::string heap_key;
                    heap_key.reserve(blen);
                    heap_key.append("blk.").append(idx_sv).append(".").append(canon_sv).append(".alpha");
                    auto it = overrides.find(std::string_view(heap_key));
                    if (it != overrides.end()) { out_alpha = it->second; return true; }
                }
            }
        }
        if (!suffix.empty()) {
            const std::string_view suffix_nw = strip_weight_suffix(suffix);
            if (try_parts("adapter.lora.alpha.", suffix)) return true;
            if (suffix_nw.size() != suffix.size() && try_parts("adapter.lora.alpha.", suffix_nw)) return true;
        }
        return canonical_target && *canonical_target &&
               try_parts("adapter.lora.alpha.", std::string_view(canonical_target));
    }

    static ClassifiedTensor classify_tensor_name(std::string_view name, int max_layers) noexcept {
        ClassifiedTensor c;
        if (name.size() <= 7) return c;
        const std::string_view tail = name.substr(name.size() - 7);
        c.is_a = (tail == ".lora_a");
        c.is_b = (!c.is_a && tail == ".lora_b");
        if (!c.is_a && !c.is_b) return c;

        c.base = name.substr(0, name.size() - 7);
        if (c.base == "output.weight") {
            c.kind = TargetKind::LmHead;
            c.canonical_target = "lm_head";
            return c;
        }
        if (c.base.size() <= 4 || c.base.substr(0, 4) != "blk.") return c;
        const size_t dot2 = c.base.find('.', 4);
        if (dot2 == std::string_view::npos || dot2 == 4) return c;
        int il = -1;
        if (!lora_detail::parse_nonneg_int(c.base.substr(4, dot2 - 4), il) ||
            il < 0 || il >= max_layers) {
            return c;
        }
        c.layer_idx = il;
        c.suffix = c.base.substr(dot2 + 1);

        struct Rule { std::string_view suffix; TargetKind kind; const char* canon; bool is_3d; };
        static constexpr Rule kRules[] = {
            {"attn_q.weight",        TargetKind::AttnQ,       "attn_q",        false},
            {"attn_k.weight",        TargetKind::AttnK,       "attn_k",        false},
            {"attn_v.weight",        TargetKind::AttnV,       "attn_v",        false},
            {"attn_qkv.weight",      TargetKind::GdnQkv,      "gdn_qkv",       false},
            {"attn_gate.weight",     TargetKind::GdnZ,        "gdn_z",         false},
            {"attn_qkv_gate.weight", TargetKind::AttnQkvGate, "attn_qkv_gate", false},
            {"attn_output.weight",   TargetKind::AttnOut,     "attn_out",      false},
            {"ssm_out.weight",       TargetKind::AttnOut,     "attn_out",      false},
            {"ffn_gate_shexp.weight",TargetKind::ShGate,      "sh_gate",       false},
            {"ffn_up_shexp.weight",  TargetKind::ShUp,        "sh_up",         false},
            {"ffn_down_shexp.weight",TargetKind::ShDown,      "sh_down",       false},
            {"ffn_gate_exps.weight", TargetKind::MoeGate,     "moe_gate",      true},
            {"ffn_up_exps.weight",   TargetKind::MoeUp,       "moe_up",        true},
            {"ffn_down_exps.weight", TargetKind::MoeDown,     "moe_down",      true},
        };
        for (const auto& r : kRules) {
            if (c.suffix == r.suffix) {
                c.kind = r.kind;
                c.canonical_target = r.canon;
                c.is_3d = r.is_3d;
                break;
            }
        }
        return c;
    }

    static bool is_supported_tensor_type(uint32_t ttype) noexcept {
        return ttype == 0 || ttype == 1 || ttype == 8 || ttype == 30;
    }

    static uint64_t gguf_fixed_type_size(uint32_t t) noexcept {
        if (t == 0 || t == 1 || t == 7) return 1;
        if (t == 2 || t == 3) return 2;
        if (t == 4 || t == 5 || t == 6) return 4;
        if (t == 10 || t == 11 || t == 12) return 8;
        return 0;
    }

    static bool parse_gguf_header(std::ifstream& f, const std::string& path, ParsedHeader& hdr, std::string& err) {
        f.seekg(0, std::ios::end);
        const std::streampos end_pos = f.tellg();
        if (end_pos < 0) { err = "cannot determine GGUF file size in " + path; return false; }
        hdr.file_size = static_cast<uint64_t>(end_pos);
        f.seekg(0, std::ios::beg);

        auto read_pod = [&](auto& v) { f.read(reinterpret_cast<char*>(&v), sizeof(v)); };
        auto read_u32 = [&]() -> uint32_t { uint32_t v = 0; read_pod(v); return v; };
        auto read_i32 = [&]() -> int32_t  { int32_t v = 0;  read_pod(v); return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v = 0; read_pod(v); return v; };
        auto read_f32 = [&]() -> float    { float v = 0.f;  read_pod(v); return v; };
        auto read_f64 = [&]() -> double   { double v = 0.0; read_pod(v); return v; };
        constexpr uint64_t kMaxStrBytes = 64ULL << 20;
        constexpr uint64_t kMaxArrayElems = 64ULL << 20;
        constexpr uint64_t kMaxKvCount = 1ULL << 20;
        constexpr uint64_t kMaxTensorCount = 1ULL << 20;
        auto cur_off = [&]() -> uint64_t {
            const std::streampos p = f.tellg();
            return (p < 0) ? hdr.file_size : static_cast<uint64_t>(p);
        };
        auto skip_bytes = [&](uint64_t n) {
            const uint64_t pos = cur_off();
            if (!f.good() || n > hdr.file_size - pos ||
                n > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
                f.setstate(std::ios::failbit);
                return;
            }
            f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        };
        auto read_str_into = [&](std::string& s) {
            const uint64_t n = read_u64();
            const uint64_t pos = cur_off();
            if (!f.good() || n > kMaxStrBytes || n > hdr.file_size - pos) {
                f.setstate(std::ios::failbit);
                s.clear();
                return;
            }
            s.resize(static_cast<size_t>(n));
            if (n > 0) f.read(s.data(), static_cast<std::streamsize>(n));
        };
        auto read_scalar_as_float = [&](uint32_t vt, float& val) -> bool {
            if (vt == 6) { val = read_f32(); return true; }
            if (vt == 12) { val = static_cast<float>(read_f64()); return true; }
            if (vt == 4) { val = static_cast<float>(read_u32()); return true; }
            if (vt == 5) { val = static_cast<float>(read_i32()); return true; }
            return false;
        };
        constexpr int kMaxSkipDepth = 16;
        auto skip_val = [&](uint32_t t, auto& self, int depth = 0) -> void {
            if (!f.good()) return;
            if (depth > kMaxSkipDepth) { f.setstate(std::ios::failbit); return; }
            if (const uint64_t fsz = gguf_fixed_type_size(t); fsz > 0) {
                skip_bytes(fsz);
            } else if (t == 8) {
                const uint64_t n = read_u64();
                if (!f.good() || n > kMaxStrBytes) { f.setstate(std::ios::failbit); return; }
                skip_bytes(n);
            } else if (t == 9) {
                const uint32_t et = read_u32();
                const uint64_t cnt = read_u64();
                if (!f.good() || cnt > kMaxArrayElems) { f.setstate(std::ios::failbit); return; }
                if (const uint64_t esz = gguf_fixed_type_size(et); esz > 0) {
                    uint64_t total = 0;
                    if (!lora_detail::checked_mul_u64(cnt, esz, total)) {
                        f.setstate(std::ios::failbit);
                        return;
                    }
                    skip_bytes(total);
                } else {
                    for (uint64_t i = 0; i < cnt && f.good(); ++i) self(et, self, depth + 1);
                }
            } else {
                f.setstate(std::ios::failbit);
            }
        };

        char magic[4] = {};
        f.read(magic, 4);
        if (!f.good() || std::memcmp(magic, "GGUF", 4) != 0) { err = "not a GGUF file: " + path; return false; }
        const uint32_t ver = read_u32();
        if (!f.good() || ver < 2 || ver > 3) { err = "unsupported GGUF version " + std::to_string(ver); return false; }
        const uint64_t n_tensors = read_u64();
        const uint64_t n_kv = read_u64();
        if (!f.good() || n_tensors > kMaxTensorCount || n_kv > kMaxKvCount) {
            err = "invalid GGUF header counts in " + path;
            return false;
        }
        hdr.alignment = 32;
        hdr.alpha_default = 0.0f;
        hdr.alpha_overrides.clear();

        std::string k;
        k.reserve(128);
        for (uint64_t i = 0; i < n_kv; ++i) {
            read_str_into(k);
            const uint32_t vt = read_u32();
            if (k == "general.alignment" && vt == 4) {
                const uint32_t a = read_u32();
                hdr.alignment = (a > 0) ? static_cast<uint64_t>(a) : 32ULL;
            } else if (k == "adapter.lora.alpha") {
                float val = 0.0f;
                if (read_scalar_as_float(vt, val)) hdr.alpha_default = val;
                else skip_val(vt, skip_val);
            } else if ((k.size() > 6 && k.compare(k.size() - 6, 6, ".alpha") == 0) ||
                       k.rfind("adapter.lora.alpha.", 0) == 0) {
                float val = 0.0f;
                if (read_scalar_as_float(vt, val)) {
                    if (!std::isfinite(val)) {
                        err = "non-finite alpha override for " + k + " in " + path;
                        return false;
                    }
                    hdr.alpha_overrides[k] = val;
                } else {
                    skip_val(vt, skip_val);
                }
            } else {
                skip_val(vt, skip_val);
            }
            if (!f.good()) { err = "truncated or invalid GGUF metadata in " + path; return false; }
        }
        if (!std::isfinite(hdr.alpha_default)) {
            err = "non-finite adapter.lora.alpha in " + path;
            return false;
        }

        hdr.infos.resize(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& ti = hdr.infos[static_cast<size_t>(i)];
            read_str_into(ti.name);
            ti.ndim = read_u32();
            if (!f.good() || ti.ndim > 16) { err = "invalid GGUF tensor ndim in " + path; return false; }
            for (uint32_t d = 0; d < 4; ++d) ti.dims[d] = 1;
            for (uint32_t d = 0; d < ti.ndim; ++d) {
                const uint64_t dim = read_u64();
                if (d < 4) ti.dims[d] = dim;
            }
            ti.ttype = read_u32();
            ti.offset = read_u64();
            if (!f.good()) { err = "truncated GGUF tensor table in " + path; return false; }
        }
        const std::streampos cur_pos = f.tellg();
        if (!f.good() || cur_pos < 0) {
            err = "cannot determine GGUF header end position in " + path;
            return false;
        }
        const uint64_t cur = static_cast<uint64_t>(cur_pos);
        const uint64_t rem = cur % hdr.alignment;
        const uint64_t pad = rem ? (hdr.alignment - rem) : 0ULL;
        if (cur > hdr.file_size || pad > hdr.file_size - cur) {
            err = "GGUF data base exceeds file size in " + path;
            return false;
        }
        hdr.data_base = cur + pad;
        return true;
    }

    static bool checked_q8_bytes(uint64_t elems, const std::string& name, uint64_t& out_bytes, std::string& err) {
        if ((elems % 32ULL) != 0ULL) {
            err = "Q8_0 tensor element count not divisible by 32 for " + name;
            return false;
        }
        if (!lora_detail::checked_mul_u64(elems / 32ULL, 34ULL, out_bytes)) {
            err = "Q8_0 tensor byte size overflow for " + name;
            return false;
        }
        return true;
    }

public:
    static bool inspect_file(const std::string& path, int n_layers, GgufLoraInspectReport& out, std::string& err) {
        out = GgufLoraInspectReport{};
        const int clamped_layers = std::max(0, n_layers);

        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open GGUF LoRA: " + path; return false; }

        ParsedHeader hdr;
        if (!parse_gguf_header(f, path, hdr, err)) return false;

        out.alpha_default = hdr.alpha_default;
        out.total_tensors = static_cast<int>(hdr.infos.size());

        struct PairMeta {
            bool has_a = false, has_b = false;
            int rank = 0, k_in = 0, n_out = 0, n_exp = 0;
            bool valid() const { return has_a && has_b && rank > 0 && k_in > 0 && n_out > 0; }
        };
        struct LayerMeta {
            PairMeta attn_q, attn_k, attn_v, gdn_qkv, gdn_z, attn_out;
            PairMeta sh_gate, sh_up, sh_down, moe_gate, moe_up, moe_down;
        };

        PairMeta lm_head_meta;
        std::vector<LayerMeta> layer_meta(static_cast<size_t>(clamped_layers));
        std::unordered_map<int, PairMeta> pending_qkv_gate;

        for (const auto& ti : hdr.infos) {
            const ClassifiedTensor c = classify_tensor_name(ti.name, clamped_layers);
            if (c.kind == TargetKind::None) { ++out.skipped_tensors; continue; }
            if (!is_supported_tensor_type(ti.ttype)) {
                err = "unsupported GGUF LoRA tensor type " + std::to_string(ti.ttype) +
                      " for " + ti.name + " (expected F32, F16, BF16, or Q8_0)";
                return false;
            }
            PairMeta* slot = select_slot(c.kind, c.layer_idx, lm_head_meta, layer_meta, pending_qkv_gate);
            if (!slot) { ++out.skipped_tensors; continue; }
            if (!apply_pair_dims(ti, c, *slot, err)) return false;
            if (c.is_a) slot->has_a = true; else slot->has_b = true;
        }

        auto q8_bytes_for_elems = [](uint64_t elems) -> uint64_t {
            const uint64_t blocks = (elems / 32ULL) + ((elems % 32ULL) != 0ULL ? 1ULL : 0ULL);
            uint64_t bytes = 0;
            return lora_detail::checked_mul_u64(blocks, 34ULL, bytes)
                       ? bytes : std::numeric_limits<uint64_t>::max();
        };
        auto add_sat = [](uint64_t& dst, uint64_t v) {
            dst = (v > std::numeric_limits<uint64_t>::max() - dst)
                      ? std::numeric_limits<uint64_t>::max() : (dst + v);
        };
        auto add_vram = [&](uint64_t a_elems, uint64_t b_elems) {
            uint64_t sum = 0, fp16_b = 0;
            if (a_elems <= std::numeric_limits<uint64_t>::max() - b_elems) sum = a_elems + b_elems;
            else sum = std::numeric_limits<uint64_t>::max();
            if (!lora_detail::checked_mul_u64(sum, 2ULL, fp16_b)) fp16_b = std::numeric_limits<uint64_t>::max();
            add_sat(out.estimated_vram_bytes, fp16_b);
            add_sat(out.estimated_q8_vram_bytes, q8_bytes_for_elems(a_elems));
            add_sat(out.estimated_q8_vram_bytes, q8_bytes_for_elems(b_elems));
        };

        std::vector<uint8_t> layer_has_split(static_cast<size_t>(clamped_layers), 0u);
        for (const auto& [il, fused] : pending_qkv_gate) {
            if (!fused.valid()) { err = "incomplete attn_qkv_gate pair at layer " + std::to_string(il); return false; }
            if (fused.n_out != kQwen4GdnQkvGateRows) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight has n_out=" +
                      std::to_string(fused.n_out) + ", expected " + std::to_string(kQwen4GdnQkvGateRows);
                return false;
            }
            layer_has_split[static_cast<size_t>(il)] = 1u;
            ++out.split_qkv_gate_pairs;
            ++out.gdn_qkv;
            ++out.gdn_z;
            out.matched_pairs += 2;
            out.max_rank = std::max(out.max_rank, fused.rank);
            add_vram(static_cast<uint64_t>(fused.k_in) * static_cast<uint64_t>(fused.rank),
                     static_cast<uint64_t>(kQwen4GdnQkvGateRows) * static_cast<uint64_t>(fused.rank));
        }

        auto tally_pair = [&](const PairMeta& p, int& target_counter) {
            if (!p.valid()) return;
            ++out.matched_pairs;
            ++target_counter;
            out.max_rank = std::max(out.max_rank, p.rank);
            const uint64_t exp_mult = (p.n_exp > 0) ? static_cast<uint64_t>(p.n_exp) : 1ULL;
            uint64_t a_elems = 0, b_elems = 0;
            const uint64_t r = static_cast<uint64_t>(p.rank);
            if (!lora_detail::checked_mul_u64(static_cast<uint64_t>(p.k_in) * r, exp_mult, a_elems)) {
                a_elems = std::numeric_limits<uint64_t>::max();
            }
            if (!lora_detail::checked_mul_u64(static_cast<uint64_t>(p.n_out) * r, exp_mult, b_elems)) {
                b_elems = std::numeric_limits<uint64_t>::max();
            }
            add_vram(a_elems, b_elems);
        };

        tally_pair(lm_head_meta, out.lm_head);
        for (int il = 0; il < clamped_layers; ++il) {
            const auto& L = layer_meta[static_cast<size_t>(il)];
            const int pairs_before = out.matched_pairs;
            tally_pair(L.attn_q, out.attn_q);
            tally_pair(L.attn_k, out.attn_k);
            tally_pair(L.attn_v, out.attn_v);
            if (!layer_has_split[static_cast<size_t>(il)]) {
                tally_pair(L.gdn_qkv, out.gdn_qkv);
                tally_pair(L.gdn_z, out.gdn_z);
            }
            tally_pair(L.attn_out, out.attn_out);
            tally_pair(L.sh_gate, out.sh_gate);
            tally_pair(L.sh_up, out.sh_up);
            tally_pair(L.sh_down, out.sh_down);
            tally_pair(L.moe_gate, out.moe_gate);
            tally_pair(L.moe_up, out.moe_up);
            tally_pair(L.moe_down, out.moe_down);
            if (layer_has_split[static_cast<size_t>(il)] || out.matched_pairs > pairs_before) {
                ++out.active_layers;
                if (il >= 0 && il < 64) out.active_layer_mask |= (uint64_t{1} << static_cast<unsigned>(il));
            }
        }
        return true;
    }

    bool load_from_file(const std::string& path, int max_layers, std::string& err, float scale = 1.0f, bool preserve_q8_0 = true) {
        alpha_default = 0.0f;
        user_scale = scale;
        lm_head = GgufLoraPairHost{};
        layers.clear();
        layer_scales.clear();
        loaded_pair_count = 0;
        split_fused_count = 0;
        skipped_tensors.clear();

        if (!std::isfinite(scale)) { err = "LoRA scale must be finite for " + path; return false; }

        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open GGUF LoRA: " + path; return false; }

        ParsedHeader hdr;
        if (!parse_gguf_header(f, path, hdr, err)) return false;

        alpha_default = hdr.alpha_default;
        const int clamped_layers = std::max(0, max_layers);
        layers.assign(static_cast<size_t>(clamped_layers), GgufLoraLayerHost{});
        layer_scales.assign(static_cast<size_t>(clamped_layers), 1.0f);

        std::vector<float> tmp_f32;
        std::vector<uint16_t> tmp_bf16;
        std::vector<uint8_t> tmp_q8;
        std::unordered_map<int, GgufLoraPairHost> pending_qkv_gate;

        auto checked_span = [&](const TensorInfo& ti, uint64_t byte_size, uint64_t& abs_off) -> bool {
            if (ti.offset > hdr.file_size || hdr.data_base > hdr.file_size - ti.offset) {
                err = "GGUF tensor offset out of bounds for " + ti.name;
                return false;
            }
            abs_off = hdr.data_base + ti.offset;
            if (byte_size > hdr.file_size - abs_off ||
                byte_size > static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
                abs_off > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
                err = "GGUF tensor span exceeds file size for " + ti.name;
                return false;
            }
            return true;
        };
        auto checked_elems = [&](const TensorInfo& ti, uint64_t& elems) -> bool {
            elems = 1;
            if (ti.ndim == 0 || ti.ndim > 4) { err = "invalid GGUF tensor ndim for " + ti.name; return false; }
            for (uint32_t d = 0; d < ti.ndim; ++d) {
                if (ti.dims[d] == 0) { err = "zero GGUF tensor dim for " + ti.name; return false; }
                if (!lora_detail::checked_mul_u64(elems, ti.dims[d], elems)) {
                    err = "GGUF tensor element count overflow for " + ti.name;
                    return false;
                }
            }
            return true;
        };

        auto load_tensor_q8 = [&](const TensorInfo& ti, std::vector<uint8_t>& dst) -> bool {
            uint64_t elems = 0, byte_size = 0, abs_off = 0;
            if (!checked_elems(ti, elems) || !checked_q8_bytes(elems, ti.name, byte_size, err) ||
                !checked_span(ti, byte_size, abs_off)) return false;
            f.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
            dst.resize(static_cast<size_t>(byte_size));
            f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(byte_size));
            if (!f.good()) { err = "truncated Q8_0 tensor " + ti.name; return false; }
            return true;
        };

        auto load_tensor_f16 = [&](const TensorInfo& ti, std::vector<uint16_t>& dst) -> bool {
            uint64_t elems = 0, byte_size = 0, abs_off = 0;
            if (!checked_elems(ti, elems)) return false;
            if (ti.ttype == 0) {
                if (!lora_detail::checked_mul_u64(elems, 4ULL, byte_size)) {
                    err = "F32 tensor size overflow for " + ti.name; return false;
                }
            } else if (ti.ttype == 1 || ti.ttype == 30) {
                if (!lora_detail::checked_mul_u64(elems, 2ULL, byte_size)) {
                    err = "F16/BF16 tensor size overflow for " + ti.name; return false;
                }
            } else if (ti.ttype == 8) {
                if (!checked_q8_bytes(elems, ti.name, byte_size, err)) return false;
            } else {
                err = "unsupported GGUF LoRA tensor type " + std::to_string(ti.ttype) +
                      " for " + ti.name + " (expected F32, F16, BF16, or Q8_0)";
                return false;
            }
            if (!checked_span(ti, byte_size, abs_off)) return false;
            f.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
            dst.resize(static_cast<size_t>(elems));
            if (ti.ttype == 0) {
                tmp_f32.resize(static_cast<size_t>(elems));
                f.read(reinterpret_cast<char*>(tmp_f32.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated F32 tensor " + ti.name; return false; }
                for (size_t j = 0; j < tmp_f32.size(); ++j) {
                    dst[j] = strata::kernels::lm_head_lora::f16_bits_from_f32(tmp_f32[j]);
                }
            } else if (ti.ttype == 1) {
                f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated F16 tensor " + ti.name; return false; }
            } else if (ti.ttype == 8) {
                tmp_q8.resize(static_cast<size_t>(byte_size));
                f.read(reinterpret_cast<char*>(tmp_q8.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated Q8_0 tensor " + ti.name; return false; }
                GgufLoraPairHost::dequant_q8_0_to_f16(tmp_q8, static_cast<size_t>(elems), dst);
            } else {
                tmp_bf16.resize(static_cast<size_t>(elems));
                f.read(reinterpret_cast<char*>(tmp_bf16.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated BF16 tensor " + ti.name; return false; }
                for (size_t j = 0; j < tmp_bf16.size(); ++j) {
                    dst[j] = f16_bits_from_bf16_bits(tmp_bf16[j]);
                }
            }
            return true;
        };

        for (const auto& ti : hdr.infos) {
            const ClassifiedTensor c = classify_tensor_name(ti.name, clamped_layers);
            GgufLoraPairHost* slot = select_slot(c.kind, c.layer_idx, lm_head, layers, pending_qkv_gate);
            if (!slot) { skipped_tensors.push_back(ti.name); continue; }

            float resolved_alpha = alpha_default;
            (void)lookup_alpha_override(hdr.alpha_overrides, c.base, c.layer_idx, c.suffix,
                                        c.canonical_target, resolved_alpha);
            slot->alpha = resolved_alpha;
            if (!apply_pair_dims(ti, c, *slot, err)) return false;

            auto& dst_q8 = c.is_a ? slot->a_q8 : slot->b_q8;
            auto& dst_f16 = c.is_a ? slot->a_f16 : slot->b_f16;
            if (preserve_q8_0 && ti.ttype == 8) {
                if (!load_tensor_q8(ti, dst_q8)) return false;
                dst_f16.clear();
            } else {
                if (!load_tensor_f16(ti, dst_f16)) return false;
                dst_q8.clear();
            }
        }

        auto normalize_pair_storage = [](GgufLoraPairHost& p) {
            const bool has_a_q8 = !p.a_q8.empty(), has_b_q8 = !p.b_q8.empty();
            const bool has_a_f16 = !p.a_f16.empty(), has_b_f16 = !p.b_f16.empty();
            if (has_a_q8 && has_b_q8) {
                p.is_q8_0 = true;
                p.a_f16.clear(); p.b_f16.clear();
                return;
            }
            const size_t exp_mult = (p.n_exp > 0) ? static_cast<size_t>(p.n_exp) : size_t{1};
            size_t elems = 0;
            if (has_a_q8 && has_b_f16 && p.rank > 0 && p.k_in > 0 &&
                lora_detail::checked_mul_sz(static_cast<size_t>(p.k_in), static_cast<size_t>(p.rank), elems) &&
                lora_detail::checked_mul_sz(elems, exp_mult, elems)) {
                GgufLoraPairHost::dequant_q8_0_to_f16(p.a_q8, elems, p.a_f16);
                p.a_q8.clear(); p.a_q8.shrink_to_fit();
            } else if (has_a_f16 && has_b_q8 && p.rank > 0 && p.n_out > 0 &&
                       lora_detail::checked_mul_sz(static_cast<size_t>(p.n_out), static_cast<size_t>(p.rank), elems) &&
                       lora_detail::checked_mul_sz(elems, exp_mult, elems)) {
                GgufLoraPairHost::dequant_q8_0_to_f16(p.b_q8, elems, p.b_f16);
                p.b_q8.clear(); p.b_q8.shrink_to_fit();
            }
            p.is_q8_0 = false;
        };

        for (auto& [il, fused] : pending_qkv_gate) {
            normalize_pair_storage(fused);
            if (!fused.valid()) { err = "incomplete attn_qkv_gate pair at layer " + std::to_string(il); return false; }
            if (fused.n_out != kQwen4GdnQkvGateRows) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight has n_out=" +
                      std::to_string(fused.n_out) + ", expected " + std::to_string(kQwen4GdnQkvGateRows);
                return false;
            }
            size_t qkv_elems = 0, z_elems = 0;
            if (!lora_detail::checked_mul_sz(static_cast<size_t>(kQwen4GdnQkvRows), static_cast<size_t>(fused.rank), qkv_elems) ||
                !lora_detail::checked_mul_sz(static_cast<size_t>(kQwen4GdnZRows), static_cast<size_t>(fused.rank), z_elems)) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight element count overflow";
                return false;
            }
            const size_t qkv_q8_bytes = (qkv_elems / size_t{32}) * size_t{34};
            const size_t z_q8_bytes = (z_elems / size_t{32}) * size_t{34};
            if (fused.is_q8_0) {
                if (fused.b_q8.size() < qkv_q8_bytes + z_q8_bytes) {
                    err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight Q8_0 lora_b size too small";
                    return false;
                }
            } else if (fused.b_f16.size() < qkv_elems + z_elems) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight lora_b size too small";
                return false;
            }

            float qkv_alpha = fused.alpha, z_alpha = fused.alpha;
            (void)lookup_alpha_override(hdr.alpha_overrides, "blk." + std::to_string(il) + ".attn_qkv.weight",
                                        il, "attn_qkv.weight", "gdn_qkv", qkv_alpha);
            (void)lookup_alpha_override(hdr.alpha_overrides, "blk." + std::to_string(il) + ".attn_gate.weight",
                                        il, "attn_gate.weight", "gdn_z", z_alpha);

            auto init_split = [&](GgufLoraPairHost& dst, int n_out_rows, float alpha_v) {
                dst.rank = fused.rank; dst.k_in = fused.k_in; dst.n_out = n_out_rows; dst.n_exp = 0;
                dst.alpha = alpha_v;
                dst.eff_scale = compute_effective_scale(alpha_v, fused.rank, scale);
                dst.is_q8_0 = fused.is_q8_0;
            };
            auto& qkv = layers[static_cast<size_t>(il)].gdn_qkv;
            auto& z = layers[static_cast<size_t>(il)].gdn_z;
            init_split(qkv, kQwen4GdnQkvRows, qkv_alpha);
            init_split(z, kQwen4GdnZRows, z_alpha);

            if (fused.is_q8_0) {
                qkv.a_f16.clear(); qkv.b_f16.clear();
                qkv.a_q8 = fused.a_q8;
                qkv.b_q8.assign(fused.b_q8.begin(), fused.b_q8.begin() + static_cast<std::ptrdiff_t>(qkv_q8_bytes));
                z.a_f16.clear(); z.b_f16.clear();
                z.a_q8 = std::move(fused.a_q8);
                z.b_q8.assign(fused.b_q8.begin() + static_cast<std::ptrdiff_t>(qkv_q8_bytes),
                              fused.b_q8.begin() + static_cast<std::ptrdiff_t>(qkv_q8_bytes + z_q8_bytes));
            } else {
                qkv.a_q8.clear(); qkv.b_q8.clear();
                qkv.a_f16 = fused.a_f16;
                qkv.b_f16.assign(fused.b_f16.begin(), fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems));
                z.a_q8.clear(); z.b_q8.clear();
                z.a_f16 = std::move(fused.a_f16);
                z.b_f16.assign(fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems),
                               fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems + z_elems));
            }
            ++split_fused_count;
        }

        auto finalize_pair = [&](GgufLoraPairHost& p) {
            normalize_pair_storage(p);
            if (!p.valid()) return;
            p.eff_scale = compute_effective_scale(p.alpha, p.rank, scale);
            ++loaded_pair_count;
        };
        finalize_pair(lm_head);
        for (auto& L : layers) for_each_layer_pair(L, finalize_pair);

        if (loaded_pair_count == 0) {
            err = "no supported Qwen4 mix-s LoRA tensor pairs found in " + path;
            return false;
        }
        return true;
    }

    static double compute_cosine_overlap(const GgufLoraHost& a, const GgufLoraHost& b) {
        double dot = 0.0, norm_a_sq = 0.0, norm_b_sq = 0.0;
        FrobeniusWorkspace ws;
        auto accum_pair = [&](int il, const GgufLoraPairHost& pa, const GgufLoraPairHost& pb) {
            const double sa = static_cast<double>(a.effective_pair_scale(il, pa));
            const double sb = static_cast<double>(b.effective_pair_scale(il, pb));
            if (sa == 0.0 || sb == 0.0 || !pa.valid() || !pb.valid()) return;
            if (pa.k_in != pb.k_in || pa.n_out != pb.n_out || pa.n_exp != pb.n_exp) return;

            const size_t n_exp_eff = static_cast<size_t>((pa.n_exp > 0) ? pa.n_exp : 1);
            const size_t k_in = static_cast<size_t>(pa.k_in);
            const size_t n_out = static_cast<size_t>(pa.n_out);
            const size_t ra = static_cast<size_t>(pa.rank);
            const size_t rb = static_cast<size_t>(pb.rank);

            size_t need_a_a = 0, need_b_a = 0, need_a_b = 0, need_b_b = 0;
            size_t ra_sq = 0, rb_sq = 0, r_prod = 0;
            if (!lora_detail::checked_mul_sz(n_exp_eff, ra, need_a_a) ||
                !lora_detail::checked_mul_sz(need_a_a, k_in, need_a_a) ||
                !lora_detail::checked_mul_sz(n_exp_eff, n_out, need_b_a) ||
                !lora_detail::checked_mul_sz(need_b_a, ra, need_b_a) ||
                !lora_detail::checked_mul_sz(n_exp_eff, rb, need_a_b) ||
                !lora_detail::checked_mul_sz(need_a_b, k_in, need_a_b) ||
                !lora_detail::checked_mul_sz(n_exp_eff, n_out, need_b_b) ||
                !lora_detail::checked_mul_sz(need_b_b, rb, need_b_b) ||
                !lora_detail::checked_mul_sz(ra, ra, ra_sq) ||
                !lora_detail::checked_mul_sz(rb, rb, rb_sq) ||
                !lora_detail::checked_mul_sz(ra, rb, r_prod)) {
                return;
            }

            const uint16_t *pa_a = nullptr, *pa_b = nullptr, *pb_a = nullptr, *pb_b = nullptr;
            if (!resolve_pair_f16(pa, need_a_a, need_b_a, ws.tmp_pa_a, ws.tmp_pa_b, pa_a, pa_b)) return;
            if (&pa == &pb) {
                pb_a = pa_a;
                pb_b = pa_b;
            } else if (!resolve_pair_f16(pb, need_a_b, need_b_b, ws.tmp_pb_a, ws.tmp_pb_b, pb_a, pb_b)) {
                return;
            }

            const double na = frobenius_dot_resolved(pa_a, pa_b, pa_a, pa_b, n_exp_eff, k_in, n_out, ra, ra, ra_sq, sa, sa, ws);
            const double nb = (&pa == &pb && sa == sb)
                                  ? na
                                  : frobenius_dot_resolved(pb_a, pb_b, pb_a, pb_b, n_exp_eff, k_in, n_out, rb, rb, rb_sq, sb, sb, ws);
            if (na <= 0.0 || nb <= 0.0) return;
            const double pab = (&pa == &pb && sa == sb)
                                   ? na
                                   : frobenius_dot_resolved(pa_a, pa_b, pb_a, pb_b, n_exp_eff, k_in, n_out, ra, rb, r_prod, sa, sb, ws);
            dot += pab;
            norm_a_sq += na;
            norm_b_sq += nb;
        };

        accum_pair(-1, a.lm_head, b.lm_head);
        const size_t n_common = std::min(a.layers.size(), b.layers.size());
        for (size_t il = 0; il < n_common; ++il) {
            const int layer_idx = static_cast<int>(il);
            for_each_layer_pair2(a.layers[il], b.layers[il],
                                 [&](const auto& pa, const auto& pb) { accum_pair(layer_idx, pa, pb); });
        }
        if (norm_a_sq <= 0.0 || norm_b_sq <= 0.0) return 0.0;
        const double denom = std::sqrt(norm_a_sq) * std::sqrt(norm_b_sq);
        if (denom <= 0.0 || !std::isfinite(denom)) return 0.0;
        return std::clamp(dot / denom, -1.0, 1.0);
    }

private:
    struct FrobeniusWorkspace {
        std::vector<uint16_t> tmp_pa_a;
        std::vector<uint16_t> tmp_pa_b;
        std::vector<uint16_t> tmp_pb_a;
        std::vector<uint16_t> tmp_pb_b;
        std::vector<double> gram_a;
        std::vector<double> gram_b;
    };

    static bool resolve_pair_f16(const GgufLoraPairHost& p, size_t need_a, size_t need_b,
                                 std::vector<uint16_t>& tmp_a, std::vector<uint16_t>& tmp_b,
                                 const uint16_t*& out_a, const uint16_t*& out_b) {
        if (p.is_q8_0) {
            if ((need_a % size_t{32}) != 0U || (need_b % size_t{32}) != 0U) return false;
            size_t need_a_bytes = 0, need_b_bytes = 0;
            if (!lora_detail::checked_mul_sz(need_a / size_t{32}, size_t{34}, need_a_bytes) ||
                !lora_detail::checked_mul_sz(need_b / size_t{32}, size_t{34}, need_b_bytes) ||
                p.a_q8.size() < need_a_bytes || p.b_q8.size() < need_b_bytes) return false;
            GgufLoraPairHost::dequant_q8_0_to_f16(p.a_q8, need_a, tmp_a);
            GgufLoraPairHost::dequant_q8_0_to_f16(p.b_q8, need_b, tmp_b);
            out_a = tmp_a.data();
            out_b = tmp_b.data();
            return true;
        }
        if (p.a_f16.size() < need_a || p.b_f16.size() < need_b) return false;
        out_a = p.a_f16.data();
        out_b = p.b_f16.data();
        return true;
    }

    static double frobenius_dot_resolved(const uint16_t* pa_a, const uint16_t* pa_b,
                                         const uint16_t* pb_a, const uint16_t* pb_b,
                                         size_t n_exp_eff, size_t k_in, size_t n_out,
                                         size_t ra, size_t rb, size_t r_prod,
                                         double sa, double sb,
                                         FrobeniusWorkspace& ws) {
        using strata::kernels::lm_head_lora::f32_from_f16_bits;
        ws.gram_a.resize(r_prod);
        ws.gram_b.resize(r_prod);
        double* gram_a = ws.gram_a.data();
        double* gram_b = ws.gram_b.data();
        double total_tr = 0.0;

        for (size_t e = 0; e < n_exp_eff; ++e) {
            const size_t a_base_a = e * ra * k_in, b_base_a = e * n_out * ra;
            const size_t a_base_b = e * rb * k_in, b_base_b = e * n_out * rb;

            for (size_t i = 0; i < ra; ++i) {
                const uint16_t* row_a = pa_a + a_base_a + i * k_in;
                for (size_t j = 0; j < rb; ++j) {
                    const uint16_t* row_b = pb_a + a_base_b + j * k_in;
                    double acc = 0.0;
                    for (size_t k = 0; k < k_in; ++k) {
                        acc += static_cast<double>(f32_from_f16_bits(row_a[k])) *
                               static_cast<double>(f32_from_f16_bits(row_b[k]));
                    }
                    gram_a[i * rb + j] = acc;
                }
            }

            std::fill_n(gram_b, r_prod, 0.0);
            for (size_t o = 0; o < n_out; ++o) {
                const uint16_t* row_ba = pa_b + b_base_a + o * ra;
                const uint16_t* row_bb = pb_b + b_base_b + o * rb;
                for (size_t i = 0; i < ra; ++i) {
                    const double va = static_cast<double>(f32_from_f16_bits(row_ba[i]));
                    double* gb_row = gram_b + i * rb;
                    for (size_t j = 0; j < rb; ++j) {
                        gb_row[j] += va * static_cast<double>(f32_from_f16_bits(row_bb[j]));
                    }
                }
            }

            for (size_t idx = 0; idx < r_prod; ++idx) total_tr += gram_a[idx] * gram_b[idx];
        }
        return sa * sb * total_tr;
    }
};

}  // namespace strata::mix
