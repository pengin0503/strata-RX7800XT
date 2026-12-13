#pragma once

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <fstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "strata/kernels/lm_head_lora.hpp"

namespace strata::mix {

struct GgufLoraSpec {
    std::string path;
    float scale = 1.0f;
};

// Parse STRATA_MIX_LORAS env string: semicolon-separated "path" or "path@scale".
inline std::vector<GgufLoraSpec> parse_lora_env_specs(const char* env_val) {
    std::vector<GgufLoraSpec> specs;
    if (!env_val || !*env_val) return specs;
    std::string s(env_val);
    size_t start = 0;
    while (start <= s.size()) {
        size_t sep = s.find(';', start);
        std::string item = (sep == std::string::npos) ? s.substr(start) : s.substr(start, sep - start);
        while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
        while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
        if (!item.empty()) {
            GgufLoraSpec spec;
            size_t at = item.rfind('@');
            if (at != std::string::npos && at > 0 && at + 1 < item.size()) {
                char* endp = nullptr;
                float parsed = std::strtof(item.c_str() + at + 1, &endp);
                if (endp && *endp == '\0' && std::isfinite(parsed)) {
                    spec.path = item.substr(0, at);
                    spec.scale = parsed;
                } else {
                    spec.path = item;
                    spec.scale = 1.0f;
                }
            } else {
                spec.path = item;
                spec.scale = 1.0f;
            }
            if (!spec.path.empty()) specs.push_back(std::move(spec));
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return specs;
}

// Parse STRATA_MIX_LORA_LAYER_SCALES syntax: semicolon-separated "L:scale" or "start-end:scale"
// (e.g. "18-39:1.0;0-17:0.0" or "8:0.5;27-39:1.2"). Whitespace-trimmed; invalid/non-finite entries ignored.
inline void parse_mix_lora_layer_scales(const std::string& spec,
                                        std::vector<std::tuple<int, int, float>>& out_ranges) {
    out_ranges.clear();
    if (spec.empty()) return;

    auto trim = [](const std::string& s) -> std::string {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
        return s.substr(b, e - b);
    };

    auto parse_nonneg_int = [&](const std::string& raw, int& out_val) -> bool {
        const std::string s = trim(raw);
        if (s.empty()) return false;
        long long acc = 0;
        for (char ch : s) {
            if (ch < '0' || ch > '9') return false;
            acc = acc * 10LL + static_cast<long long>(ch - '0');
            if (acc > static_cast<long long>(INT_MAX)) return false;
        }
        out_val = static_cast<int>(acc);
        return true;
    };

    size_t start = 0;
    while (start <= spec.size()) {
        const size_t sep = spec.find(';', start);
        const std::string item = trim(
            (sep == std::string::npos) ? spec.substr(start) : spec.substr(start, sep - start));
        if (!item.empty()) {
            const size_t colon = item.find(':');
            if (colon != std::string::npos && colon > 0 && colon + 1 < item.size()) {
                const std::string lhs = trim(item.substr(0, colon));
                const std::string rhs = trim(item.substr(colon + 1));
                if (!lhs.empty() && !rhs.empty()) {
                    char* endp = nullptr;
                    const float scale = std::strtof(rhs.c_str(), &endp);
                    if (endp && endp != rhs.c_str() && *endp == '\0' && std::isfinite(scale)) {
                        const size_t dash = lhs.find('-');
                        int lo = 0;
                        int hi = 0;
                        bool ok = false;
                        if (dash == std::string::npos) {
                            ok = parse_nonneg_int(lhs, lo);
                            hi = lo;
                        } else {
                            ok = parse_nonneg_int(lhs.substr(0, dash), lo) &&
                                 parse_nonneg_int(lhs.substr(dash + 1), hi) &&
                                 (lo <= hi);
                        }
                        if (ok) {
                            out_ranges.emplace_back(lo, hi, scale);
                        }
                    }
                }
            }
        }
        if (sep == std::string::npos) break;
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

    // Per-target matched pair counts
    int lm_head = 0;
    int attn_q = 0;
    int attn_k = 0;
    int attn_v = 0;
    int gdn_qkv = 0;
    int gdn_z = 0;
    int attn_out = 0;
    int sh_gate = 0;
    int sh_up = 0;
    int sh_down = 0;
    int moe_gate = 0;
    int moe_up = 0;
    int moe_down = 0;
};

struct GgufLoraPairHost {
    int rank = 0;
    int k_in = 0;
    int n_out = 0;
    int n_exp = 0;          // 0 for dense 2D, >0 for 3D MoE experts
    float alpha = 0.0f;     // resolved alpha (per-tensor override or adapter.lora.alpha)
    float eff_scale = 1.0f; // effective multiplier applied to B(A x)
    bool is_q8_0 = false;
    std::vector<uint16_t> a_f16;
    std::vector<uint16_t> b_f16;
    std::vector<uint8_t> a_q8;
    std::vector<uint8_t> b_q8;

    bool valid() const {
        return rank > 0 && k_in > 0 && n_out > 0 &&
               ((!a_f16.empty() && !b_f16.empty()) || (is_q8_0 && !a_q8.empty() && !b_q8.empty()));
    }

    bool is_active() const {
        return valid() && eff_scale != 0.0f;
    }

    static void dequant_q8_0_to_f16(const std::vector<uint8_t>& q8,
                                    size_t n_elems,
                                    std::vector<uint16_t>& out_f16) {
        out_f16.resize(n_elems);
        if (n_elems == 0) return;
        const size_t n_blocks = n_elems / size_t{32};
        const size_t avail_blocks = q8.size() / size_t{34};
        const size_t blocks = std::min(n_blocks, avail_blocks);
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
    GgufLoraPairHost attn_q;     // blk.L.attn_q.weight       (QSA: 2048 -> 8192)
    GgufLoraPairHost attn_k;     // blk.L.attn_k.weight       (QSA: 2048 -> 512)
    GgufLoraPairHost attn_v;     // blk.L.attn_v.weight       (QSA: 2048 -> 512)
    GgufLoraPairHost gdn_qkv;    // blk.L.attn_qkv.weight     (GDN: 2048 -> 8192, or split from attn_qkv_gate)
    GgufLoraPairHost gdn_z;      // blk.L.attn_gate.weight    (GDN: 2048 -> 4096, or split from attn_qkv_gate)
    GgufLoraPairHost attn_out;   // blk.L.attn_output / ssm_out (4096 -> 2048)
    GgufLoraPairHost sh_gate;    // blk.L.ffn_gate_shexp.weight (2048 -> 512)
    GgufLoraPairHost sh_up;      // blk.L.ffn_up_shexp.weight   (2048 -> 512)
    GgufLoraPairHost sh_down;    // blk.L.ffn_down_shexp.weight (512 -> 2048)
    GgufLoraPairHost moe_gate;   // blk.L.ffn_gate_exps.weight  (2048 -> 512, n_exp=256)
    GgufLoraPairHost moe_up;     // blk.L.ffn_up_exps.weight    (2048 -> 512, n_exp=256)
    GgufLoraPairHost moe_down;   // blk.L.ffn_down_exps.weight  (512 -> 2048, n_exp=256)
};

struct GgufLoraHost {
    static constexpr int kQwen4GdnQkvRows = 8192;
    static constexpr int kQwen4GdnZRows = 4096;
    static constexpr int kQwen4GdnQkvGateRows = kQwen4GdnQkvRows + kQwen4GdnZRows;  // 12288

    float alpha_default = 0.0f;  // 0 means pre-baked into lora_b (eff_scale = user_scale)
    float user_scale = 1.0f;
    GgufLoraPairHost lm_head;    // output.weight
    std::vector<GgufLoraLayerHost> layers;  // sized to max_layers (40)
    std::vector<float> layer_scales;        // per-layer dynamic scale multipliers (default 1.0f)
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
        if (rank <= 0) return 0.0f;
        return (alpha > 0.0f) ? (u_scale * alpha / static_cast<float>(rank)) : u_scale;
    }

    static constexpr int kMaxLayerScaleIndex = 4096;

    void set_layer_scale(int il, float s) {
        if (il < 0 || il >= kMaxLayerScaleIndex || !std::isfinite(s)) return;
        const size_t idx = static_cast<size_t>(il);
        if (idx >= layer_scales.size()) {
            const size_t new_size = std::max(idx + 1, layers.size());
            layer_scales.resize(new_size, 1.0f);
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
        for (int il = lo; il <= hi; ++il) {
            set_layer_scale(il, s);
        }
    }

    void apply_layer_scale_spec(const std::string& spec) {
        std::vector<std::tuple<int, int, float>> ranges;
        parse_mix_lora_layer_scales(spec, ranges);
        for (const auto& r : ranges) {
            set_layer_range_scale(std::get<0>(r), std::get<1>(r), std::get<2>(r));
        }
    }

    float get_layer_scale(int il) const {
        if (il < 0 || static_cast<size_t>(il) >= layer_scales.size()) return 1.0f;
        return layer_scales[static_cast<size_t>(il)];
    }

    float effective_pair_scale(int il, const GgufLoraPairHost& p) const {
        if (!p.is_active()) return 0.0f;
        return p.eff_scale * get_layer_scale(il);
    }

private:
    enum class TargetKind {
        None,
        LmHead,
        AttnQ,
        AttnK,
        AttnV,
        GdnQkv,
        GdnZ,
        AttnQkvGate,
        AttnOut,
        ShGate,
        ShUp,
        ShDown,
        MoeGate,
        MoeUp,
        MoeDown,
    };

    struct TensorInfo {
        std::string name;
        uint32_t ndim = 0;
        uint64_t dims[4] = {1, 1, 1, 1};
        uint32_t ttype = 0;
        uint64_t offset = 0;
    };

    struct ParsedHeader {
        float alpha_default = 0.0f;
        std::unordered_map<std::string, float> alpha_overrides;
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
        std::string base;
        std::string suffix;
        const char* canonical_target = "";
    };

    static std::string strip_weight_suffix(const std::string& s) {
        if (s.size() > 7 && s.compare(s.size() - 7, 7, ".weight") == 0) {
            return s.substr(0, s.size() - 7);
        }
        return s;
    }

    static bool lookup_alpha_override(const std::unordered_map<std::string, float>& overrides,
                                      const std::string& base,
                                      int layer_idx,
                                      const std::string& suffix,
                                      const char* canonical_target,
                                      float& out_alpha) {
        if (overrides.empty()) return false;
        auto try_key = [&](const std::string& key) -> bool {
            auto it = overrides.find(key);
            if (it != overrides.end()) {
                out_alpha = it->second;
                return true;
            }
            return false;
        };

        const std::string base_nw = strip_weight_suffix(base);
        if (try_key(base + ".alpha")) return true;
        if (base_nw != base && try_key(base_nw + ".alpha")) return true;
        if (try_key("adapter.lora.alpha." + base)) return true;
        if (base_nw != base && try_key("adapter.lora.alpha." + base_nw)) return true;

        if (layer_idx >= 0 && canonical_target && *canonical_target) {
            if (try_key("blk." + std::to_string(layer_idx) + "." + canonical_target + ".alpha")) return true;
        }

        if (!suffix.empty()) {
            const std::string suffix_nw = strip_weight_suffix(suffix);
            if (try_key("adapter.lora.alpha." + suffix)) return true;
            if (suffix_nw != suffix && try_key("adapter.lora.alpha." + suffix_nw)) return true;
        }
        if (canonical_target && *canonical_target) {
            if (try_key(std::string("adapter.lora.alpha.") + canonical_target)) return true;
        }
        return false;
    }

    static ClassifiedTensor classify_tensor_name(const std::string& name, int max_layers) {
        ClassifiedTensor c;
        c.is_a = (name.size() > 7 && name.compare(name.size() - 7, 7, ".lora_a") == 0);
        c.is_b = (name.size() > 7 && name.compare(name.size() - 7, 7, ".lora_b") == 0);
        if (!c.is_a && !c.is_b) return c;

        c.base = name.substr(0, name.size() - 7);
        if (c.base == "output.weight") {
            c.kind = TargetKind::LmHead;
            c.canonical_target = "lm_head";
            return c;
        }
        if (c.base.rfind("blk.", 0) == 0) {
            size_t dot2 = c.base.find('.', 4);
            if (dot2 == std::string::npos || dot2 == 4) return c;
            const std::string idx_str = c.base.substr(4, dot2 - 4);
            for (char ch : idx_str) {
                if (ch < '0' || ch > '9') return c;
            }
            int il = std::atoi(idx_str.c_str());
            if (il < 0 || il >= max_layers) return c;
            c.layer_idx = il;
            c.suffix = c.base.substr(dot2 + 1);
            if (c.suffix == "attn_q.weight") {
                c.kind = TargetKind::AttnQ;
                c.canonical_target = "attn_q";
            } else if (c.suffix == "attn_k.weight") {
                c.kind = TargetKind::AttnK;
                c.canonical_target = "attn_k";
            } else if (c.suffix == "attn_v.weight") {
                c.kind = TargetKind::AttnV;
                c.canonical_target = "attn_v";
            } else if (c.suffix == "attn_qkv.weight") {
                c.kind = TargetKind::GdnQkv;
                c.canonical_target = "gdn_qkv";
            } else if (c.suffix == "attn_gate.weight") {
                c.kind = TargetKind::GdnZ;
                c.canonical_target = "gdn_z";
            } else if (c.suffix == "attn_qkv_gate.weight") {
                c.kind = TargetKind::AttnQkvGate;
                c.canonical_target = "attn_qkv_gate";
            } else if (c.suffix == "attn_output.weight" || c.suffix == "ssm_out.weight") {
                c.kind = TargetKind::AttnOut;
                c.canonical_target = "attn_out";
            } else if (c.suffix == "ffn_gate_shexp.weight") {
                c.kind = TargetKind::ShGate;
                c.canonical_target = "sh_gate";
            } else if (c.suffix == "ffn_up_shexp.weight") {
                c.kind = TargetKind::ShUp;
                c.canonical_target = "sh_up";
            } else if (c.suffix == "ffn_down_shexp.weight") {
                c.kind = TargetKind::ShDown;
                c.canonical_target = "sh_down";
            } else if (c.suffix == "ffn_gate_exps.weight") {
                c.kind = TargetKind::MoeGate;
                c.canonical_target = "moe_gate";
                c.is_3d = true;
            } else if (c.suffix == "ffn_up_exps.weight") {
                c.kind = TargetKind::MoeUp;
                c.canonical_target = "moe_up";
                c.is_3d = true;
            } else if (c.suffix == "ffn_down_exps.weight") {
                c.kind = TargetKind::MoeDown;
                c.canonical_target = "moe_down";
                c.is_3d = true;
            }
        }
        return c;
    }

    static bool is_supported_tensor_type(uint32_t ttype) {
        return ttype == 0 || ttype == 1 || ttype == 8 || ttype == 30;
    }

    static bool parse_gguf_header(std::ifstream& f, const std::string& path, ParsedHeader& hdr, std::string& err) {
        auto read_u32 = [&]() -> uint32_t { uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto read_i32 = [&]() -> int32_t  { int32_t v = 0;  f.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
        auto read_f32 = [&]() -> float    { float v = 0.f;  f.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto read_f64 = [&]() -> double   { double v = 0.0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
        constexpr uint64_t kMaxStrBytes = 64ULL << 20;
        constexpr uint64_t kMaxArrayElems = 64ULL << 20;
        constexpr uint64_t kMaxKvCount = 1ULL << 20;
        constexpr uint64_t kMaxTensorCount = 1ULL << 20;
        auto read_str = [&]() -> std::string {
            uint64_t n = read_u64();
            if (!f.good() || n > kMaxStrBytes) {
                f.setstate(std::ios::failbit);
                return {};
            }
            std::string s(static_cast<size_t>(n), '\0');
            if (n > 0) f.read(s.data(), static_cast<std::streamsize>(n));
            return s;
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
            if (depth > kMaxSkipDepth) {
                f.setstate(std::ios::failbit);
                return;
            }
            if (t == 0 || t == 1 || t == 7) f.seekg(1, std::ios::cur);
            else if (t == 2 || t == 3) f.seekg(2, std::ios::cur);
            else if (t == 4 || t == 5 || t == 6) f.seekg(4, std::ios::cur);
            else if (t == 8) { (void)read_str(); }
            else if (t == 10 || t == 11 || t == 12) f.seekg(8, std::ios::cur);
            else if (t == 9) {
                uint32_t et = read_u32();
                uint64_t cnt = read_u64();
                if (!f.good() || cnt > kMaxArrayElems) {
                    f.setstate(std::ios::failbit);
                    return;
                }
                for (uint64_t i = 0; i < cnt && f.good(); ++i) self(et, self, depth + 1);
            } else {
                f.setstate(std::ios::failbit);
            }
        };

        char magic[4] = {};
        f.read(magic, 4);
        if (!f.good() || std::memcmp(magic, "GGUF", 4) != 0) { err = "not a GGUF file: " + path; return false; }
        uint32_t ver = read_u32();
        if (!f.good() || ver < 2 || ver > 3) { err = "unsupported GGUF version " + std::to_string(ver); return false; }
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();
        if (!f.good() || n_tensors > kMaxTensorCount || n_kv > kMaxKvCount) {
            err = "invalid GGUF header counts in " + path;
            return false;
        }
        hdr.alignment = 32;
        hdr.alpha_default = 0.0f;
        hdr.alpha_overrides.clear();

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = read_u32();
            if (k == "general.alignment" && vt == 4) {
                uint32_t a = read_u32();
                hdr.alignment = (a > 0) ? static_cast<uint64_t>(a) : 32ULL;
            } else if (k == "adapter.lora.alpha") {
                float val = 0.0f;
                if (read_scalar_as_float(vt, val)) {
                    hdr.alpha_default = val;
                } else {
                    skip_val(vt, skip_val);
                }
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
            if (!f.good()) {
                err = "truncated or invalid GGUF metadata in " + path;
                return false;
            }
        }
        if (!std::isfinite(hdr.alpha_default)) {
            err = "non-finite adapter.lora.alpha in " + path;
            return false;
        }

        hdr.infos.resize(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& ti = hdr.infos[static_cast<size_t>(i)];
            ti.name = read_str();
            ti.ndim = read_u32();
            if (!f.good() || ti.ndim > 16) {
                err = "invalid GGUF tensor ndim in " + path;
                return false;
            }
            for (uint32_t d = 0; d < 4; ++d) ti.dims[d] = 1;
            for (uint32_t d = 0; d < ti.ndim; ++d) {
                uint64_t dim = read_u64();
                if (d < 4) ti.dims[d] = dim;
            }
            ti.ttype = read_u32();
            ti.offset = read_u64();
            if (!f.good()) {
                err = "truncated GGUF tensor table in " + path;
                return false;
            }
        }
        if (!f.good()) {
            err = "truncated GGUF header in " + path;
            return false;
        }
        const std::streampos cur_pos = f.tellg();
        if (cur_pos < 0) {
            err = "cannot determine GGUF header end position in " + path;
            return false;
        }
        const uint64_t cur = static_cast<uint64_t>(cur_pos);
        f.seekg(0, std::ios::end);
        const std::streampos end_pos = f.tellg();
        if (end_pos < 0) {
            err = "cannot determine GGUF file size in " + path;
            return false;
        }
        hdr.file_size = static_cast<uint64_t>(end_pos);
        f.seekg(cur_pos, std::ios::beg);
        if (cur > std::numeric_limits<uint64_t>::max() - (hdr.alignment - 1)) {
            err = "GGUF header alignment overflow in " + path;
            return false;
        }
        hdr.data_base = ((cur + hdr.alignment - 1) / hdr.alignment) * hdr.alignment;
        if (hdr.data_base > hdr.file_size) {
            err = "GGUF data base exceeds file size in " + path;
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
            bool has_a = false;
            bool has_b = false;
            int rank = 0;
            int k_in = 0;
            int n_out = 0;
            int n_exp = 0;
            bool valid() const { return has_a && has_b && rank > 0 && k_in > 0 && n_out > 0; }
        };
        struct LayerMeta {
            PairMeta attn_q;
            PairMeta attn_k;
            PairMeta attn_v;
            PairMeta gdn_qkv;
            PairMeta gdn_z;
            PairMeta attn_out;
            PairMeta sh_gate;
            PairMeta sh_up;
            PairMeta sh_down;
            PairMeta moe_gate;
            PairMeta moe_up;
            PairMeta moe_down;
        };

        PairMeta lm_head_meta;
        std::vector<LayerMeta> layer_meta(static_cast<size_t>(clamped_layers));
        std::unordered_map<int, PairMeta> pending_qkv_gate;

        for (const auto& ti : hdr.infos) {
            ClassifiedTensor c = classify_tensor_name(ti.name, clamped_layers);
            if (c.kind == TargetKind::None) {
                ++out.skipped_tensors;
                continue;
            }
            if (!is_supported_tensor_type(ti.ttype)) {
                err = "unsupported GGUF LoRA tensor type " + std::to_string(ti.ttype) +
                      " for " + ti.name + " (expected F32, F16, BF16, or Q8_0)";
                return false;
            }

            PairMeta* slot = nullptr;
            switch (c.kind) {
                case TargetKind::LmHead:      slot = &lm_head_meta; break;
                case TargetKind::AttnQ:       slot = &layer_meta[c.layer_idx].attn_q; break;
                case TargetKind::AttnK:       slot = &layer_meta[c.layer_idx].attn_k; break;
                case TargetKind::AttnV:       slot = &layer_meta[c.layer_idx].attn_v; break;
                case TargetKind::GdnQkv:      slot = &layer_meta[c.layer_idx].gdn_qkv; break;
                case TargetKind::GdnZ:        slot = &layer_meta[c.layer_idx].gdn_z; break;
                case TargetKind::AttnQkvGate: slot = &pending_qkv_gate[c.layer_idx]; break;
                case TargetKind::AttnOut:     slot = &layer_meta[c.layer_idx].attn_out; break;
                case TargetKind::ShGate:      slot = &layer_meta[c.layer_idx].sh_gate; break;
                case TargetKind::ShUp:        slot = &layer_meta[c.layer_idx].sh_up; break;
                case TargetKind::ShDown:      slot = &layer_meta[c.layer_idx].sh_down; break;
                case TargetKind::MoeGate:     slot = &layer_meta[c.layer_idx].moe_gate; break;
                case TargetKind::MoeUp:       slot = &layer_meta[c.layer_idx].moe_up; break;
                case TargetKind::MoeDown:     slot = &layer_meta[c.layer_idx].moe_down; break;
                case TargetKind::None:        break;
            }
            if (!slot) {
                ++out.skipped_tensors;
                continue;
            }

            const uint64_t kMaxIntDim = static_cast<uint64_t>(std::numeric_limits<int>::max());
            if (ti.dims[0] == 0 || ti.dims[1] == 0 || ti.dims[0] > kMaxIntDim || ti.dims[1] > kMaxIntDim ||
                (c.is_3d && (ti.dims[2] == 0 || ti.dims[2] > kMaxIntDim))) {
                err = "invalid GGUF LoRA tensor dimensions for " + ti.name;
                return false;
            }
            if (c.is_a) {
                slot->k_in = static_cast<int>(ti.dims[0]);
                int r_a = static_cast<int>(ti.dims[1]);
                if (slot->rank > 0 && slot->rank != r_a) {
                    err = "LoRA rank mismatch for " + c.base + ": " + std::to_string(slot->rank) + " vs " + std::to_string(r_a);
                    return false;
                }
                slot->rank = r_a;
                slot->has_a = true;
                if (c.is_3d) {
                    int exp_a = static_cast<int>(ti.dims[2]);
                    if (slot->n_exp > 0 && slot->n_exp != exp_a) {
                        err = "LoRA expert count mismatch for " + c.base + ": " +
                              std::to_string(slot->n_exp) + " vs " + std::to_string(exp_a);
                        return false;
                    }
                    slot->n_exp = exp_a;
                }
            } else {
                int r_b = static_cast<int>(ti.dims[0]);
                if (slot->rank > 0 && slot->rank != r_b) {
                    err = "LoRA rank mismatch for " + c.base + ": " + std::to_string(slot->rank) + " vs " + std::to_string(r_b);
                    return false;
                }
                slot->rank = r_b;
                slot->n_out = static_cast<int>(ti.dims[1]);
                slot->has_b = true;
                if (c.is_3d) {
                    int exp_b = static_cast<int>(ti.dims[2]);
                    if (slot->n_exp > 0 && slot->n_exp != exp_b) {
                        err = "LoRA expert count mismatch for " + c.base + ": " +
                              std::to_string(slot->n_exp) + " vs " + std::to_string(exp_b);
                        return false;
                    }
                    slot->n_exp = exp_b;
                }
            }
        }

        auto q8_bytes_for_elems = [](uint64_t elems) -> uint64_t {
            return ((elems + 31ULL) / 32ULL) * 34ULL;
        };

        std::vector<bool> layer_has_split(static_cast<size_t>(clamped_layers), false);
        for (const auto& kv : pending_qkv_gate) {
            const int il = kv.first;
            const auto& fused = kv.second;
            if (!fused.valid()) {
                err = "incomplete attn_qkv_gate pair at layer " + std::to_string(il);
                return false;
            }
            if (fused.n_out != kQwen4GdnQkvGateRows) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight has n_out=" +
                      std::to_string(fused.n_out) + ", expected " + std::to_string(kQwen4GdnQkvGateRows);
                return false;
            }
            layer_has_split[static_cast<size_t>(il)] = true;
            ++out.split_qkv_gate_pairs;
            ++out.gdn_qkv;
            ++out.gdn_z;
            out.matched_pairs += 2;
            out.max_rank = std::max(out.max_rank, fused.rank);
            // Shared A once + B_qkv (8192 * r) + B_z (4096 * r), all FP16 (2 bytes/elem)
            const uint64_t shared_a_elems = static_cast<uint64_t>(fused.k_in) * static_cast<uint64_t>(fused.rank);
            const uint64_t b_elems = static_cast<uint64_t>(kQwen4GdnQkvGateRows) * static_cast<uint64_t>(fused.rank);
            out.estimated_vram_bytes += (shared_a_elems + b_elems) * 2ULL;
            out.estimated_q8_vram_bytes += q8_bytes_for_elems(shared_a_elems) + q8_bytes_for_elems(b_elems);
        }

        auto tally_pair = [&](const PairMeta& p, int& target_counter) {
            if (!p.valid()) return;
            ++out.matched_pairs;
            ++target_counter;
            out.max_rank = std::max(out.max_rank, p.rank);
            const uint64_t exp_mult = (p.n_exp > 0) ? static_cast<uint64_t>(p.n_exp) : 1ULL;
            const uint64_t a_elems = static_cast<uint64_t>(p.k_in) * static_cast<uint64_t>(p.rank) * exp_mult;
            const uint64_t b_elems = static_cast<uint64_t>(p.n_out) * static_cast<uint64_t>(p.rank) * exp_mult;
            out.estimated_vram_bytes += (a_elems + b_elems) * 2ULL;
            out.estimated_q8_vram_bytes += q8_bytes_for_elems(a_elems) + q8_bytes_for_elems(b_elems);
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
                if (il >= 0 && il < 64) {
                    out.active_layer_mask |= (uint64_t{1} << static_cast<unsigned>(il));
                }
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

        if (!std::isfinite(scale)) {
            err = "LoRA scale must be finite for " + path;
            return false;
        }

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

        // Pending fused blk.L.attn_qkv_gate.weight pairs (split into gdn_qkv [0..8192) + gdn_z [8192..12288))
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
            if (ti.ndim == 0 || ti.ndim > 4) {
                err = "invalid GGUF tensor ndim for " + ti.name;
                return false;
            }
            for (uint32_t d = 0; d < ti.ndim; ++d) {
                if (ti.dims[d] == 0) {
                    err = "zero GGUF tensor dim for " + ti.name;
                    return false;
                }
                if (elems > std::numeric_limits<uint64_t>::max() / ti.dims[d]) {
                    err = "GGUF tensor element count overflow for " + ti.name;
                    return false;
                }
                elems *= ti.dims[d];
            }
            return true;
        };

        auto load_tensor_q8 = [&](const TensorInfo& ti, std::vector<uint8_t>& dst) -> bool {
            uint64_t elems = 0;
            if (!checked_elems(ti, elems)) return false;
            if ((elems % 32ULL) != 0ULL) {
                err = "Q8_0 tensor element count not divisible by 32 for " + ti.name;
                return false;
            }
            const uint64_t blocks = elems / 32ULL;
            if (blocks > std::numeric_limits<uint64_t>::max() / 34ULL) {
                err = "Q8_0 tensor byte size overflow for " + ti.name;
                return false;
            }
            const uint64_t byte_size = blocks * 34ULL;
            uint64_t abs_off = 0;
            if (!checked_span(ti, byte_size, abs_off)) return false;
            f.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
            dst.resize(static_cast<size_t>(byte_size));
            f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(byte_size));
            if (!f.good()) { err = "truncated Q8_0 tensor " + ti.name; return false; }
            return true;
        };

        auto load_tensor_f16 = [&](const TensorInfo& ti, std::vector<uint16_t>& dst) -> bool {
            uint64_t elems = 0;
            if (!checked_elems(ti, elems)) return false;
            uint64_t byte_size = 0;
            if (ti.ttype == 0) {
                if (elems > std::numeric_limits<uint64_t>::max() / 4ULL) { err = "F32 tensor size overflow for " + ti.name; return false; }
                byte_size = elems * 4ULL;
            } else if (ti.ttype == 1 || ti.ttype == 30) {
                if (elems > std::numeric_limits<uint64_t>::max() / 2ULL) { err = "F16/BF16 tensor size overflow for " + ti.name; return false; }
                byte_size = elems * 2ULL;
            } else if (ti.ttype == 8) {
                if ((elems % 32ULL) != 0ULL) {
                    err = "Q8_0 tensor element count not divisible by 32 for " + ti.name;
                    return false;
                }
                const uint64_t blocks = elems / 32ULL;
                if (blocks > std::numeric_limits<uint64_t>::max() / 34ULL) { err = "Q8_0 tensor size overflow for " + ti.name; return false; }
                byte_size = blocks * 34ULL;
            } else {
                err = "unsupported GGUF LoRA tensor type " + std::to_string(ti.ttype) +
                      " for " + ti.name + " (expected F32, F16, BF16, or Q8_0)";
                return false;
            }
            uint64_t abs_off = 0;
            if (!checked_span(ti, byte_size, abs_off)) return false;
            f.seekg(static_cast<std::streamoff>(abs_off), std::ios::beg);
            dst.resize(static_cast<size_t>(elems));
            if (ti.ttype == 0) {  // F32 -> F16
                tmp_f32.resize(static_cast<size_t>(elems));
                f.read(reinterpret_cast<char*>(tmp_f32.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated F32 tensor " + ti.name; return false; }
                for (size_t j = 0; j < tmp_f32.size(); ++j) {
                    dst[j] = strata::kernels::lm_head_lora::f16_bits_from_f32(tmp_f32[j]);
                }
                return true;
            } else if (ti.ttype == 1) {  // F16
                f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated F16 tensor " + ti.name; return false; }
                return true;
            } else if (ti.ttype == 8) {  // Q8_0 -> F16 (block size 32: uint16_t d_f16 + int8_t qs[32], 34 bytes/block)
                tmp_q8.resize(static_cast<size_t>(byte_size));
                f.read(reinterpret_cast<char*>(tmp_q8.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated Q8_0 tensor " + ti.name; return false; }
                GgufLoraPairHost::dequant_q8_0_to_f16(tmp_q8, static_cast<size_t>(elems), dst);
                return true;
            } else {  // BF16 -> F16 (ttype == 30)
                tmp_bf16.resize(static_cast<size_t>(elems));
                f.read(reinterpret_cast<char*>(tmp_bf16.data()), static_cast<std::streamsize>(byte_size));
                if (!f.good()) { err = "truncated BF16 tensor " + ti.name; return false; }
                for (size_t j = 0; j < tmp_bf16.size(); ++j) {
                    dst[j] = f16_bits_from_bf16_bits(tmp_bf16[j]);
                }
                return true;
            }
        };

        for (const auto& ti : hdr.infos) {
            ClassifiedTensor c = classify_tensor_name(ti.name, clamped_layers);
            if (c.kind == TargetKind::None) {
                skipped_tensors.push_back(ti.name);
                continue;
            }

            GgufLoraPairHost* slot = nullptr;
            switch (c.kind) {
                case TargetKind::LmHead:      slot = &lm_head; break;
                case TargetKind::AttnQ:       slot = &layers[c.layer_idx].attn_q; break;
                case TargetKind::AttnK:       slot = &layers[c.layer_idx].attn_k; break;
                case TargetKind::AttnV:       slot = &layers[c.layer_idx].attn_v; break;
                case TargetKind::GdnQkv:      slot = &layers[c.layer_idx].gdn_qkv; break;
                case TargetKind::GdnZ:        slot = &layers[c.layer_idx].gdn_z; break;
                case TargetKind::AttnQkvGate: slot = &pending_qkv_gate[c.layer_idx]; break;
                case TargetKind::AttnOut:     slot = &layers[c.layer_idx].attn_out; break;
                case TargetKind::ShGate:      slot = &layers[c.layer_idx].sh_gate; break;
                case TargetKind::ShUp:        slot = &layers[c.layer_idx].sh_up; break;
                case TargetKind::ShDown:      slot = &layers[c.layer_idx].sh_down; break;
                case TargetKind::MoeGate:     slot = &layers[c.layer_idx].moe_gate; break;
                case TargetKind::MoeUp:       slot = &layers[c.layer_idx].moe_up; break;
                case TargetKind::MoeDown:     slot = &layers[c.layer_idx].moe_down; break;
                case TargetKind::None:        break;
            }
            if (!slot) {
                skipped_tensors.push_back(ti.name);
                continue;
            }

            float resolved_alpha = alpha_default;
            (void)lookup_alpha_override(hdr.alpha_overrides, c.base, c.layer_idx, c.suffix,
                                        c.canonical_target, resolved_alpha);
            slot->alpha = resolved_alpha;

            const uint64_t kMaxIntDim = static_cast<uint64_t>(std::numeric_limits<int>::max());
            if (ti.dims[0] == 0 || ti.dims[1] == 0 || ti.dims[0] > kMaxIntDim || ti.dims[1] > kMaxIntDim ||
                (c.is_3d && (ti.dims[2] == 0 || ti.dims[2] > kMaxIntDim))) {
                err = "invalid GGUF LoRA tensor dimensions for " + ti.name;
                return false;
            }
            if (c.is_a) {
                if (preserve_q8_0 && ti.ttype == 8) {
                    if (!load_tensor_q8(ti, slot->a_q8)) return false;
                    slot->a_f16.clear();
                } else {
                    if (!load_tensor_f16(ti, slot->a_f16)) return false;
                    slot->a_q8.clear();
                }
                slot->k_in = static_cast<int>(ti.dims[0]);
                int r_a = static_cast<int>(ti.dims[1]);
                if (slot->rank > 0 && slot->rank != r_a) {
                    err = "LoRA rank mismatch for " + c.base + ": " + std::to_string(slot->rank) + " vs " + std::to_string(r_a);
                    return false;
                }
                slot->rank = r_a;
                if (c.is_3d) {
                    int exp_a = static_cast<int>(ti.dims[2]);
                    if (slot->n_exp > 0 && slot->n_exp != exp_a) {
                        err = "LoRA expert count mismatch for " + c.base + ": " +
                              std::to_string(slot->n_exp) + " vs " + std::to_string(exp_a);
                        return false;
                    }
                    slot->n_exp = exp_a;
                }
            } else {
                if (preserve_q8_0 && ti.ttype == 8) {
                    if (!load_tensor_q8(ti, slot->b_q8)) return false;
                    slot->b_f16.clear();
                } else {
                    if (!load_tensor_f16(ti, slot->b_f16)) return false;
                    slot->b_q8.clear();
                }
                int r_b = static_cast<int>(ti.dims[0]);
                if (slot->rank > 0 && slot->rank != r_b) {
                    err = "LoRA rank mismatch for " + c.base + ": " + std::to_string(slot->rank) + " vs " + std::to_string(r_b);
                    return false;
                }
                slot->rank = r_b;
                slot->n_out = static_cast<int>(ti.dims[1]);
                if (c.is_3d) {
                    int exp_b = static_cast<int>(ti.dims[2]);
                    if (slot->n_exp > 0 && slot->n_exp != exp_b) {
                        err = "LoRA expert count mismatch for " + c.base + ": " +
                              std::to_string(slot->n_exp) + " vs " + std::to_string(exp_b);
                        return false;
                    }
                    slot->n_exp = exp_b;
                }
            }
        }

        auto normalize_pair_storage = [](GgufLoraPairHost& p) {
            const bool has_a_q8 = !p.a_q8.empty();
            const bool has_b_q8 = !p.b_q8.empty();
            const bool has_a_f16 = !p.a_f16.empty();
            const bool has_b_f16 = !p.b_f16.empty();
            if (has_a_q8 && has_b_q8) {
                p.is_q8_0 = true;
                p.a_f16.clear();
                p.b_f16.clear();
            } else if (has_a_q8 && has_b_f16 && p.rank > 0 && p.k_in > 0) {
                const size_t exp_mult = (p.n_exp > 0) ? static_cast<size_t>(p.n_exp) : size_t{1};
                const size_t a_elems = static_cast<size_t>(p.k_in) * static_cast<size_t>(p.rank) * exp_mult;
                GgufLoraPairHost::dequant_q8_0_to_f16(p.a_q8, a_elems, p.a_f16);
                p.a_q8.clear();
                p.a_q8.shrink_to_fit();
                p.is_q8_0 = false;
            } else if (has_a_f16 && has_b_q8 && p.rank > 0 && p.n_out > 0) {
                const size_t exp_mult = (p.n_exp > 0) ? static_cast<size_t>(p.n_exp) : size_t{1};
                const size_t b_elems = static_cast<size_t>(p.n_out) * static_cast<size_t>(p.rank) * exp_mult;
                GgufLoraPairHost::dequant_q8_0_to_f16(p.b_q8, b_elems, p.b_f16);
                p.b_q8.clear();
                p.b_q8.shrink_to_fit();
                p.is_q8_0 = false;
            } else {
                p.is_q8_0 = false;
            }
        };

        // Split fused blk.L.attn_qkv_gate.weight (2048 -> 12288) into gdn_qkv (8192) + gdn_z (4096),
        // preserving the fused rank so alpha / rank matches omp-lora / llama.cpp scaling exactly.
        for (auto& kv : pending_qkv_gate) {
            const int il = kv.first;
            auto& fused = kv.second;
            normalize_pair_storage(fused);
            if (!fused.valid()) {
                err = "incomplete attn_qkv_gate pair at layer " + std::to_string(il);
                return false;
            }
            if (fused.n_out != kQwen4GdnQkvGateRows) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight has n_out=" +
                      std::to_string(fused.n_out) + ", expected " + std::to_string(kQwen4GdnQkvGateRows);
                return false;
            }
            const size_t qkv_elems = static_cast<size_t>(kQwen4GdnQkvRows) * static_cast<size_t>(fused.rank);
            const size_t z_elems = static_cast<size_t>(kQwen4GdnZRows) * static_cast<size_t>(fused.rank);
            const size_t qkv_q8_bytes = (qkv_elems / size_t{32}) * size_t{34};
            const size_t z_q8_bytes = (z_elems / size_t{32}) * size_t{34};
            if (fused.is_q8_0) {
                if (fused.b_q8.size() < qkv_q8_bytes + z_q8_bytes) {
                    err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight Q8_0 lora_b size too small";
                    return false;
                }
            } else {
                if (fused.b_f16.size() < qkv_elems + z_elems) {
                    err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight lora_b size too small";
                    return false;
                }
            }

            float qkv_alpha = fused.alpha;
            (void)lookup_alpha_override(hdr.alpha_overrides,
                                        "blk." + std::to_string(il) + ".attn_qkv.weight",
                                        il, "attn_qkv.weight", "gdn_qkv", qkv_alpha);
            float z_alpha = fused.alpha;
            (void)lookup_alpha_override(hdr.alpha_overrides,
                                        "blk." + std::to_string(il) + ".attn_gate.weight",
                                        il, "attn_gate.weight", "gdn_z", z_alpha);

            auto& qkv = layers[static_cast<size_t>(il)].gdn_qkv;
            qkv.rank = fused.rank;
            qkv.k_in = fused.k_in;
            qkv.n_out = kQwen4GdnQkvRows;
            qkv.n_exp = 0;
            qkv.alpha = qkv_alpha;
            qkv.eff_scale = compute_effective_scale(qkv_alpha, fused.rank, scale);
            qkv.is_q8_0 = fused.is_q8_0;

            auto& z = layers[static_cast<size_t>(il)].gdn_z;
            z.rank = fused.rank;
            z.k_in = fused.k_in;
            z.n_out = kQwen4GdnZRows;
            z.n_exp = 0;
            z.alpha = z_alpha;
            z.eff_scale = compute_effective_scale(z_alpha, fused.rank, scale);
            z.is_q8_0 = fused.is_q8_0;

            if (fused.is_q8_0) {
                qkv.a_f16.clear();
                qkv.b_f16.clear();
                qkv.a_q8 = fused.a_q8;
                qkv.b_q8.assign(fused.b_q8.begin(),
                                fused.b_q8.begin() + static_cast<std::ptrdiff_t>(qkv_q8_bytes));

                z.a_f16.clear();
                z.b_f16.clear();
                z.a_q8 = std::move(fused.a_q8);
                z.b_q8.assign(fused.b_q8.begin() + static_cast<std::ptrdiff_t>(qkv_q8_bytes),
                              fused.b_q8.begin() + static_cast<std::ptrdiff_t>(qkv_q8_bytes + z_q8_bytes));
            } else {
                qkv.a_q8.clear();
                qkv.b_q8.clear();
                qkv.a_f16 = fused.a_f16;
                qkv.b_f16.assign(fused.b_f16.begin(),
                                 fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems));

                z.a_q8.clear();
                z.b_q8.clear();
                z.a_f16 = std::move(fused.a_f16);
                z.b_f16.assign(fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems),
                               fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems + z_elems));
            }
            ++split_fused_count;
        }

        // Normalize Q8_0/FP16 pair storage, finalize eff_scale for all loaded pairs, and count them.
        auto finalize_pair = [&](GgufLoraPairHost& p) {
            normalize_pair_storage(p);
            if (!p.valid()) return;
            p.eff_scale = compute_effective_scale(p.alpha, p.rank, scale);
            ++loaded_pair_count;
        };
        finalize_pair(lm_head);
        for (auto& L : layers) {
            finalize_pair(L.attn_q);
            finalize_pair(L.attn_k);
            finalize_pair(L.attn_v);
            finalize_pair(L.gdn_qkv);
            finalize_pair(L.gdn_z);
            finalize_pair(L.attn_out);
            finalize_pair(L.sh_gate);
            finalize_pair(L.sh_up);
            finalize_pair(L.sh_down);
            finalize_pair(L.moe_gate);
            finalize_pair(L.moe_up);
            finalize_pair(L.moe_down);
        }

        if (loaded_pair_count == 0) {
            err = "no supported Qwen4 mix-s LoRA tensor pairs found in " + path;
            return false;
        }
        return true;
    }

    static double compute_cosine_overlap(const GgufLoraHost& a, const GgufLoraHost& b) {
        double dot = 0.0;
        double norm_a_sq = 0.0;
        double norm_b_sq = 0.0;

        auto accum_pair = [&](int il, const GgufLoraPairHost& pa, const GgufLoraPairHost& pb) {
            const double sa = static_cast<double>(a.effective_pair_scale(il, pa));
            const double sb = static_cast<double>(b.effective_pair_scale(il, pb));
            if (sa == 0.0 || sb == 0.0) return;
            if (pa.k_in != pb.k_in || pa.n_out != pb.n_out || pa.n_exp != pb.n_exp) return;

            const double na = pair_frobenius_dot(pa, pa, sa, sa);
            const double nb = pair_frobenius_dot(pb, pb, sb, sb);
            if (na <= 0.0 || nb <= 0.0) return;

            dot += pair_frobenius_dot(pa, pb, sa, sb);
            norm_a_sq += na;
            norm_b_sq += nb;
        };

        accum_pair(-1, a.lm_head, b.lm_head);
        const size_t n_common = std::min(a.layers.size(), b.layers.size());
        for (size_t il = 0; il < n_common; ++il) {
            const int layer_idx = static_cast<int>(il);
            const auto& la = a.layers[il];
            const auto& lb = b.layers[il];
            accum_pair(layer_idx, la.attn_q, lb.attn_q);
            accum_pair(layer_idx, la.attn_k, lb.attn_k);
            accum_pair(layer_idx, la.attn_v, lb.attn_v);
            accum_pair(layer_idx, la.gdn_qkv, lb.gdn_qkv);
            accum_pair(layer_idx, la.gdn_z, lb.gdn_z);
            accum_pair(layer_idx, la.attn_out, lb.attn_out);
            accum_pair(layer_idx, la.sh_gate, lb.sh_gate);
            accum_pair(layer_idx, la.sh_up, lb.sh_up);
            accum_pair(layer_idx, la.sh_down, lb.sh_down);
            accum_pair(layer_idx, la.moe_gate, lb.moe_gate);
            accum_pair(layer_idx, la.moe_up, lb.moe_up);
            accum_pair(layer_idx, la.moe_down, lb.moe_down);
        }

        if (norm_a_sq <= 0.0 || norm_b_sq <= 0.0) return 0.0;
        const double denom = std::sqrt(norm_a_sq) * std::sqrt(norm_b_sq);
        if (denom <= 0.0 || !std::isfinite(denom)) return 0.0;
        const double cos_sim = dot / denom;
        if (cos_sim > 1.0) return 1.0;
        if (cos_sim < -1.0) return -1.0;
        return cos_sim;
    }

private:
    static double pair_frobenius_dot(const GgufLoraPairHost& pa,
                                     const GgufLoraPairHost& pb,
                                     double sa,
                                     double sb) {
        using strata::kernels::lm_head_lora::f32_from_f16_bits;
        if (sa == 0.0 || sb == 0.0) return 0.0;
        if (!pa.valid() || !pb.valid()) return 0.0;
        if (pa.k_in != pb.k_in || pa.n_out != pb.n_out || pa.n_exp != pb.n_exp) return 0.0;

        const int n_exp_eff = (pa.n_exp > 0) ? pa.n_exp : 1;
        const size_t k_in = static_cast<size_t>(pa.k_in);
        const size_t n_out = static_cast<size_t>(pa.n_out);
        const size_t ra = static_cast<size_t>(pa.rank);
        const size_t rb = static_cast<size_t>(pb.rank);

        const size_t need_a_a = static_cast<size_t>(n_exp_eff) * ra * k_in;
        const size_t need_b_a = static_cast<size_t>(n_exp_eff) * n_out * ra;
        const size_t need_a_b = static_cast<size_t>(n_exp_eff) * rb * k_in;
        const size_t need_b_b = static_cast<size_t>(n_exp_eff) * n_out * rb;

        auto resolve_f16 = [](const GgufLoraPairHost& p,
                              size_t need_a,
                              size_t need_b,
                              std::vector<uint16_t>& tmp_a,
                              std::vector<uint16_t>& tmp_b,
                              const uint16_t*& out_a,
                              const uint16_t*& out_b) -> bool {
            if (p.is_q8_0) {
                if ((need_a % size_t{32}) != 0U || (need_b % size_t{32}) != 0U) return false;
                const size_t need_a_bytes = (need_a / size_t{32}) * size_t{34};
                const size_t need_b_bytes = (need_b / size_t{32}) * size_t{34};
                if (p.a_q8.size() < need_a_bytes || p.b_q8.size() < need_b_bytes) return false;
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
        };

        std::vector<uint16_t> tmp_pa_a, tmp_pa_b, tmp_pb_a, tmp_pb_b;
        const uint16_t* pa_a = nullptr;
        const uint16_t* pa_b = nullptr;
        const uint16_t* pb_a = nullptr;
        const uint16_t* pb_b = nullptr;
        if (!resolve_f16(pa, need_a_a, need_b_a, tmp_pa_a, tmp_pa_b, pa_a, pa_b)) return 0.0;
        if (&pa == &pb) {
            pb_a = pa_a;
            pb_b = pa_b;
        } else {
            if (!resolve_f16(pb, need_a_b, need_b_b, tmp_pb_a, tmp_pb_b, pb_a, pb_b)) return 0.0;
        }

        std::vector<double> gram_a(ra * rb, 0.0);
        std::vector<double> gram_b(ra * rb, 0.0);
        double total_tr = 0.0;

        for (int e = 0; e < n_exp_eff; ++e) {
            const size_t a_base_a = static_cast<size_t>(e) * ra * k_in;
            const size_t b_base_a = static_cast<size_t>(e) * n_out * ra;
            const size_t a_base_b = static_cast<size_t>(e) * rb * k_in;
            const size_t b_base_b = static_cast<size_t>(e) * n_out * rb;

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

            std::fill(gram_b.begin(), gram_b.end(), 0.0);
            for (size_t o = 0; o < n_out; ++o) {
                const uint16_t* row_ba = pa_b + b_base_a + o * ra;
                const uint16_t* row_bb = pb_b + b_base_b + o * rb;
                for (size_t i = 0; i < ra; ++i) {
                    const double va = static_cast<double>(f32_from_f16_bits(row_ba[i]));
                    for (size_t j = 0; j < rb; ++j) {
                        gram_b[i * rb + j] += va * static_cast<double>(f32_from_f16_bits(row_bb[j]));
                    }
                }
            }

            for (size_t idx = 0; idx < ra * rb; ++idx) {
                total_tr += gram_a[idx] * gram_b[idx];
            }
        }

        return sa * sb * total_tr;
    }
};

}  // namespace strata::mix
