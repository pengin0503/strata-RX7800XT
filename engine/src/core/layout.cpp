// src/core/layout.cpp - the shape checks.  See the header for why this exists.
#include "strata/core/layout.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::core {
namespace {

#if defined(_WIN32)
constexpr uint64_t kRx7800XtSafeHipCapBytes = 14848ULL << 20;  // 14.50 GiB Safe HIP Cap (Win11 WDDM)
#else
constexpr uint64_t kRx7800XtSafeHipCapBytes = 15872ULL << 20;  // 15.50 GiB Safe HIP Cap (Linux ROCm KFD)
#endif

enum class Family : uint8_t { All = 0, Qsa = 1, Gdn = 2 };

bool family_matches(Family f, bool qsa) {
    return f == Family::All || (f == Family::Qsa ? qsa : !qsa);
}

bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) {
    if (a <= 0 || b <= 0 || a > std::numeric_limits<int64_t>::max() / b) return false;
    out = a * b;
    return true;
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

struct Want2 {
    const char* suffix;
    int64_t ne0;
    int64_t ne1;
    Family family;
};

struct Want1 {
    const char* suffix;
    int64_t elements;
    WeightKind kind;
    Family family;
};

struct LayerEntry {
    std::string_view suffix;
    const WeightRef* ref = nullptr;
};

// Reusable per-layer sorted slice of WeightTable::all(). One lower_bound per
// layer replaces ~23 global std::map traversals and avoids per-lookup string
// allocations while remaining 100% model-agnostic and quant-agnostic.
struct LayerIndex {
    std::string prefix;
    std::vector<LayerEntry> entries;

    LayerIndex() {
        prefix.reserve(32);
        entries.reserve(64);
    }

    void populate(const WeightTable& t, int64_t layer) {
        char buf[32];
        const int n = std::snprintf(buf, sizeof buf, "blk.%lld.", (long long) layer);
        if (n > 0 && (size_t) n < sizeof buf) {
            prefix.assign(buf, (size_t) n);
        } else {
            prefix = "blk." + std::to_string(layer) + ".";
        }
        entries.clear();
        const auto& all = t.all();
        const size_t pfx_len = prefix.size();
        for (auto it = all.lower_bound(prefix); it != all.end(); ++it) {
            const std::string& key = it->first;
            if (key.size() < pfx_len || std::memcmp(key.data(), prefix.data(), pfx_len) != 0) break;
            entries.push_back(LayerEntry{std::string_view(key).substr(pfx_len), &it->second});
        }
    }

    const WeightRef* find(const char* suffix) const {
        const std::string_view sv = suffix ? std::string_view(suffix) : std::string_view{};
        const auto it = std::lower_bound(entries.begin(), entries.end(), sv,
                                         [](const LayerEntry& e, std::string_view key) { return e.suffix < key; });
        return (it != entries.end() && it->suffix == sv) ? it->ref : nullptr;
    }
};

bool fail(std::string& err, const LayerView& v, const char* suffix, const char* what, int64_t got,
          int64_t want) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "layer %lld: %s %s is %lld, the kernels require %lld",
                  (long long) v.layer(), v.name(suffix).c_str(), what, (long long) got, (long long) want);
    err = buf;
    return false;
}

const WeightRef* require_tensor(const LayerView& v, const LayerIndex& idx, const char* suffix, std::string& err) {
    const WeightRef* r = idx.find(suffix);
    if (r == nullptr) {
        err = "layer " + std::to_string(v.layer()) + ": missing " + v.name(suffix);
    }
    return r;
}

bool check_one(const WeightTable& t, const ModelGeometry& g, int64_t layer, LayerIndex& idx, std::string& err) {
    const LayerView v(t, layer);
    const bool qsa = is_qsa_layer(g, layer);
    idx.populate(t, layer);

    int64_t attn_in = 0, q_out = 0, kv_out = 0, idx_q_out = 0;
    if (qsa && (!checked_mul_i64(g.n_head, g.head_dim, attn_in) ||
                !checked_mul_i64(2, attn_in, q_out) ||
                !checked_mul_i64(g.n_head_kv, g.head_dim, kv_out) ||
                !checked_mul_i64(g.idx_q_heads, g.idx_key_dim, idx_q_out))) {
        err = "layer " + std::to_string(layer) + ": QSA geometry dimension overflow or non-positive";
        return false;
    }

    const Want2 want2[] = {
        // gated residual, EVERY layer
        {"hc_attn_down.weight", g.hc_dim(), g.hc_lr, Family::All},
        {"hc_attn_up.weight", g.hc_lr, g.hc_dim(), Family::All},
        {"hc_attn_inject.weight", g.hc_dim(), g.hc, Family::All},
        {"hc_ffn_down.weight", g.hc_dim(), g.hc_lr, Family::All},
        {"hc_ffn_up.weight", g.hc_lr, g.hc_dim(), Family::All},
        {"hc_ffn_inject.weight", g.hc_dim(), g.hc, Family::All},
        // MoE, EVERY layer
        {"ffn_gate_inp.weight", g.n_embd, g.n_expert, Family::All},
        {"ffn_gate_shexp.weight", g.n_embd, g.n_ff, Family::All},
        {"ffn_up_shexp.weight", g.n_embd, g.n_ff, Family::All},
        {"ffn_down_shexp.weight", g.n_ff, g.n_embd, Family::All},
        // GDN only
        {"attn_qkv.weight", g.n_embd, g.ssm_conv_channels, Family::Gdn},
        {"attn_gate.weight", g.n_embd, g.ssm_value_dim, Family::Gdn},
        {"ssm_out.weight", g.ssm_value_dim, g.n_embd, Family::Gdn},
        {"ssm_conv1d.weight", g.ssm_d_conv, g.ssm_conv_channels, Family::Gdn},
        {"ssm_alpha.weight", g.n_embd, g.ssm_v_heads, Family::Gdn},
        {"ssm_beta.weight", g.n_embd, g.ssm_v_heads, Family::Gdn},
        // QSA only
        {"attn_q.weight", g.n_embd, q_out, Family::Qsa},
        {"attn_k.weight", g.n_embd, kv_out, Family::Qsa},
        {"attn_v.weight", g.n_embd, kv_out, Family::Qsa},
        {"attn_output.weight", attn_in, g.n_embd, Family::Qsa},
        {"indexer.q_proj.weight", g.n_embd, idx_q_out, Family::Qsa},
        {"indexer.k_proj.weight", g.n_embd, g.idx_key_dim, Family::Qsa},
    };
    for (const Want2& w : want2) {
        if (!family_matches(w.family, qsa)) {
            if (idx.find(w.suffix) != nullptr) {
                err = "layer " + std::to_string(layer) + ": unexpected " + (qsa ? "GDN" : "QSA") +
                      " tensor " + v.name(w.suffix) + " on " + (qsa ? "QSA" : "GDN") + " layer";
                return false;
            }
            continue;
        }
        int64_t want_elems = 0;
        if (w.ne0 <= 0 || w.ne1 <= 0 || !checked_mul_i64(w.ne0, w.ne1, want_elems)) {
            err = "layer " + std::to_string(layer) + ": invalid required shape for " + v.name(w.suffix);
            return false;
        }
        const WeightRef* r = require_tensor(v, idx, w.suffix, err);
        if (r == nullptr) return false;
        if (r->ne0 != w.ne0) return fail(err, v, w.suffix, "ne0", r->ne0, w.ne0);
        if (r->ne1 != w.ne1) return fail(err, v, w.suffix, "ne1", r->ne1, w.ne1);
        if (r->bytes == 0) {
            err = "layer " + std::to_string(layer) + ": " + v.name(w.suffix) + " has 0 bytes";
            return false;
        }
    }

    // 1-D set: F32 except ffn_gate_inp_shexp.weight (BF16).
    const Want1 want1[] = {
        {"hc_attn_norm.weight", g.hc_dim(), WeightKind::F32, Family::All},
        {"hc_ffn_norm.weight", g.hc_dim(), WeightKind::F32, Family::All},
        {"ffn_gate_inp_shexp.weight", g.n_embd, WeightKind::Bf16InF32, Family::All},
        {"ssm_a", g.ssm_v_heads, WeightKind::F32, Family::Gdn},
        {"ssm_dt.bias", g.ssm_v_heads, WeightKind::F32, Family::Gdn},
        {"ssm_norm.weight", g.ssm_state_size, WeightKind::F32, Family::Gdn},
        {"attn_q_norm.weight", g.head_dim, WeightKind::F32, Family::Qsa},
        {"attn_k_norm.weight", g.head_dim, WeightKind::F32, Family::Qsa},
        {"indexer.q_norm.weight", g.idx_key_dim, WeightKind::F32, Family::Qsa},
        {"indexer.k_norm.weight", g.idx_key_dim, WeightKind::F32, Family::Qsa},
    };
    for (const Want1& w : want1) {
        if (!family_matches(w.family, qsa)) {
            if (idx.find(w.suffix) != nullptr) {
                err = "layer " + std::to_string(layer) + ": unexpected " + (qsa ? "GDN" : "QSA") +
                      " tensor " + v.name(w.suffix) + " on " + (qsa ? "QSA" : "GDN") + " layer";
                return false;
            }
            continue;
        }
        const WeightRef* r = require_tensor(v, idx, w.suffix, err);
        if (r == nullptr) return false;
        if (w.elements <= 0) {
            err = "layer " + std::to_string(layer) + ": invalid required elements for " + v.name(w.suffix);
            return false;
        }
        if (r->elements != w.elements) return fail(err, v, w.suffix, "elements", r->elements, w.elements);
        const uint64_t elem_bytes = (w.kind == WeightKind::Bf16InF32) ? 2ULL : 4ULL;
        uint64_t want_bytes = 0;
        if (!checked_mul_u64((uint64_t) w.elements, elem_bytes, want_bytes) ||
            want_bytes > kRx7800XtSafeHipCapBytes) {
            err = "layer " + std::to_string(layer) + ": byte size overflow for " + v.name(w.suffix);
            return false;
        }
        if (r->kind != w.kind) {
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                          (long long) layer, v.name(w.suffix).c_str(), (int) r->kind,
                          (unsigned long long) r->bytes, (int) w.kind, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
        if (r->bytes < want_bytes) {
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is truncated (%llu B < %llu B required)",
                          (long long) layer, v.name(w.suffix).c_str(),
                          (unsigned long long) r->bytes, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
    }
    return true;
}

}  // namespace

std::string LayerView::name(const char* suffix) const {
    const char* sfx = suffix ? suffix : "";
    char buf[128];
    const int n = std::snprintf(buf, sizeof buf, "blk.%lld.%s", (long long) layer_, sfx);
    if (n > 0 && (size_t) n < sizeof buf) return std::string(buf, (size_t) n);
    return "blk." + std::to_string(layer_) + "." + sfx;
}

const WeightRef* LayerView::get(const char* suffix) const {
    // Eager verify and prefill look up many tensors per layer. Reuse only the
    // name buffer, never a table or weight pointer (packs can be reloaded).
    struct Lookup {
        std::string key;
        int64_t layer = 0;
        size_t prefix = 0;
        Lookup() { key.reserve(128); }
    };
    static thread_local Lookup lookup;
    const size_t len = suffix ? std::strlen(suffix) : 0;
    // Bound retained storage for arbitrary caller-provided names.
    if (len > 96) return table_->find(name(suffix));
    if (lookup.prefix == 0 || lookup.layer != layer_) {
        char buf[32];
        const int n = std::snprintf(buf, sizeof buf, "blk.%lld.", (long long) layer_);
        if (n > 0 && (size_t) n < sizeof buf) {
            lookup.key.assign(buf, (size_t) n);
        } else {
            lookup.key = "blk." + std::to_string(layer_) + ".";
        }
        lookup.prefix = lookup.key.size();
        lookup.layer = layer_;
    }
    lookup.key.resize(lookup.prefix);
    if (len) lookup.key.append(suffix, len);
    return table_->find(lookup.key);
}

bool check_layer(const WeightTable& table, const ModelGeometry& g, int64_t layer, std::string& err) {
    if (g.n_layers <= 0 || layer < 0 || layer >= g.n_layers) {
        err = g.n_layers <= 0
                  ? "geometry has non-positive layer count"
                  : "layer " + std::to_string(layer) + " is outside 0.." + std::to_string(g.n_layers - 1);
        return false;
    }
    LayerIndex idx;
    return check_one(table, g, layer, idx, err);
}

bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) {
    if (g.n_layers <= 0) {
        err = "geometry has non-positive layer count";
        return false;
    }
    LayerIndex idx;
    int64_t n_qsa = 0, n_gdn = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!check_one(table, g, l, idx, err)) return false;
        if (is_qsa_layer(g, l)) {
            ++n_qsa;
        } else {
            ++n_gdn;
        }
    }
    if (n_qsa != g.n_qsa_layers() || n_gdn != g.n_gdn_layers()) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "layer split is %lld QSA / %lld GDN, the geometry says %lld / %lld",
                      (long long) n_qsa, (long long) n_gdn, (long long) g.n_qsa_layers(),
                      (long long) g.n_gdn_layers());
        err = buf;
        return false;
    }
    return true;
}

}  // namespace strata::core
