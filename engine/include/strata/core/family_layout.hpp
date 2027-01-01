// include/strata/core/family_layout.hpp - per model family: the geometry read from a GGUF's metadata, and the
// tensor layout table (every tensor of a layer, by name and GGUF shape) checked against a model file's directory.
//
// Header-only and GPU-free: the engine, the tools and the unit tests (tests/core/model_family_test.cpp) share it.
//
//   * geometry_from_gguf: fills core::ModelGeometry from "<arch>.*" keys.  For qwen4exp the keys a file does not
//     carry keep the compiled values (as in read_geometry), except that the MTP tail is file-specific; for
//     qwen35moe every key is required (check_architecture_qwen35moe).
//   * compiled_geometry_mismatch: the first field where a geometry differs from the shapes this engine's kernels
//     are built for (the expert count and top-k are run-time values and are not compared).
//   * layer_tensors / global_tensors: the layout tables.  Names are GGUF names (blk.N.<suffix>), shapes are in
//     GGUF order (dim 0 contiguous), as tools/gguf_reader.py prints them.
//   * check_gguf_layout: every table entry present with its shape, inside its file, of a type with a known block
//     size; and, for a family whose table is complete (qwen35moe), no blk.* tensor the table does not name.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/core/geometry.hpp"
#include "strata/common/model_recipe.hpp"
#include <unordered_map>

#include <cstdint>
#include <cstdio>
#include <unordered_set>
#include <string>
#include <vector>

namespace strata::core {

/// Fills `g` (and `top_k`, the experts per token) from the metadata shard `meta`.  False with `err` when the
/// architecture guard refuses the file or a key has an impossible value.
inline bool geometry_from_gguf(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k, std::string& err) {
    // Use the exact same resolved geometry for the guard and for loading.
    // In particular, never reread per-layer head arrays or reset optional fields.
    ModelGeometry resolved;
    if (strata::model_family(meta) == strata::ModelFamily::Qwen35Moe) {
        err = strata::read_geometry_qwen35moe(meta, resolved);
    } else if (strata::model_family(meta) == strata::ModelFamily::Plamo3) {
        err = strata::read_geometry_plamo3(meta, resolved);
    } else {
        err = strata::read_geometry(meta, resolved);
        if (err.empty()) err = strata::geometry_unsupported(resolved);
        if (err.empty() && resolved.ssm_v_heads % resolved.ssm_k_heads)
            err = "ssm.time_step_rank is not a multiple of ssm.group_count";
        if (err.empty() && resolved.n_layers % resolved.qsa_interval)
            err = "the layer count is not a multiple of full_attention_interval";
    }
    if (!err.empty()) return false;
    g = resolved;
    top_k = resolved.n_expert_used;
    return true;
}

/// An untied output matrix need not be on the metadata shard.
inline bool geometry_from_gguf(const GgufModel& model, ModelGeometry& g, int64_t& top_k, std::string& err) {
    if (!geometry_from_gguf(model.meta(),g,top_k,err)) return false;
    if (g.family == ModelFamily::Plamo3) g.tied_embeddings = model.find("output.weight") == nullptr;
    return true;
}

/// The first geometry field that differs from the shapes this engine's kernels are built for
/// (kCompiledGeometry), as "<what> is <got>, this engine's kernels are built for <want>"; empty when none.
/// n_expert and top-k are run-time sizes (the Coder ships 256 experts) and n_vocab is the embedding's business.
inline std::string compiled_geometry_mismatch(const ModelGeometry& g) {
    const ModelGeometry& c = kCompiledGeometry;
    if (g.family != c.family)
        return std::string("the model is ") + strata::model_family_title(g.family) + ", this engine's kernels are built "
               "for " + strata::model_family_title(c.family);
    struct F {
        const char* what;
        int64_t got, want;
    };
    const F fields[] = {
        {"embedding_length", g.n_embd, c.n_embd},
        {"the layer count", g.n_layers, c.n_layers},
        {"full_attention_interval", g.qsa_interval, c.qsa_interval},
        {"ssm.state_size", g.ssm_state_size, c.ssm_state_size},
        {"ssm.group_count", g.ssm_k_heads, c.ssm_k_heads},
        {"ssm.time_step_rank", g.ssm_v_heads, c.ssm_v_heads},
        {"ssm.conv_kernel", g.ssm_d_conv, c.ssm_d_conv},
        {"the GDN conv channels", g.ssm_conv_channels, c.ssm_conv_channels},
        {"ssm.inner_size", g.ssm_value_dim, c.ssm_value_dim},
        {"attention.head_count", g.n_head, c.n_head},
        {"attention.head_count_kv", g.n_head_kv, c.n_head_kv},
        {"attention.key_length", g.head_dim, c.head_dim},
        {"attention.indexer.head_count", g.idx_q_heads, c.idx_q_heads},
        {"attention.indexer.key_length", g.idx_key_dim, c.idx_key_dim},
        {"hyper_connection.count", g.hc, c.hc},
        {"hyper_connection.low_rank", g.hc_lr, c.hc_lr},
        {"expert_feed_forward_length", g.n_ff, c.n_ff},
        {"expert_shared_feed_forward_length", g.n_ff_shexp, c.n_ff_shexp},
        // n_mtp_layers is file layout, not a kernel shape: a trunk view (no in-file MTP block) and the published
        // file (blk.40) are the same 40-layer model and both run on a q4_lite build.
    };
    for (const F& f : fields)
        if (f.got != f.want) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", f.what,
                          (long long) f.got, (long long) f.want);
            return buf;
        }
    return {};
}

// Layer periods describe the *consumer* of a projection, not its geometry.
// Optional adapter observations are per trunk layer; an MTP tail is independent.
using AttentionSchedule = std::vector<common::AttentionKind>;
inline std::optional<common::AttentionKind> resolve_attention(const ModelGeometry& g, int64_t layer,
                                                               const AttentionSchedule* schedule = nullptr) {
    using A = common::AttentionKind;
    if (layer < 0 || layer >= g.n_layers) return {};
    if (schedule && !schedule->empty()) {
        if (schedule->size() != uint64_t(g.n_layers)) return {};
        return (*schedule)[size_t(layer)];
    }
    if (g.family == ModelFamily::Plamo3) {
        if (!g.sliding_window) return A::Gqa;
        if (g.swa_pattern < 0) return {}; // per-layer declaration required
        return (g.swa_pattern > 0 && layer % g.swa_pattern == g.swa_pattern - 1)
                   ? A::Gqa : A::SlidingWindow;
    }
    if (g.family != ModelFamily::Qwen35Moe && g.family != ModelFamily::Qwen4Exp) return {};
    if (g.qsa_interval <= 0) return {};
    return !is_qsa_layer(g, layer) ? A::Gdn : (g.has_indexer() ? A::Qsa : A::Gqa);
}
inline bool read_attention_schedule(const strata::GgufFile& meta, const ModelGeometry& g,
                                    AttentionSchedule& out) {
    constexpr auto key = "plamo3.attention.sliding_window_pattern";
    AttentionSchedule staged;
    if (g.family == ModelFamily::Plamo3 && g.sliding_window && g.swa_pattern < 0) {
        const auto* v = meta.get(key);
        if (!v || v->type != MetaType::ARRAY || v->count != uint64_t(g.n_layers)) return false;
        staged.reserve(v->count);
        if (!meta.visit_integer_array(key,[&](size_t, uint64_t bit) {
            if (bit > 1) return false;
            staged.push_back(bit ? common::AttentionKind::SlidingWindow : common::AttentionKind::Gqa);
            return true;
        }, UINT64_MAX, true)) return false;
    }
    out.swap(staged);
    return true;
}

enum class LayerKind { Gdn, Attention, Mtp, SlidingWindow, Unresolved };

inline LayerKind layer_kind(const ModelGeometry& g, int64_t layer, const AttentionSchedule* schedule=nullptr) {
    if (layer < 0 || g.n_layers < 0) return LayerKind::Unresolved;
    if (layer >= g.n_layers) return layer - g.n_layers < g.n_mtp_layers ? LayerKind::Mtp : LayerKind::Unresolved;
    const auto a = resolve_attention(g,layer,schedule);
    if (!a) return LayerKind::Unresolved;
    if (*a == common::AttentionKind::Gdn) return LayerKind::Gdn;
    if (*a == common::AttentionKind::SlidingWindow) return LayerKind::SlidingWindow;
    return LayerKind::Attention;
}

/// One tensor of the layout table: its name (a blk.N. suffix for a layer's, the full name for a global one) and
/// its GGUF shape.
struct TensorWant {
    std::string name;
    std::vector<int64_t> shape;
    const char* alias = nullptr; // only on recipes with the same norm/residual order
};

/// Every tensor of layer `layer` (kind from `layer_kind`), by family.
inline std::vector<TensorWant> layer_tensors(const ModelGeometry& g, int64_t layer) {
    if (g.family == strata::ModelFamily::Plamo3) {
        const int64_t N = g.n_embd;
        const int64_t FF = g.n_ff_dense;
        const int64_t q_dim = g.n_head * g.head_dim;
        const int64_t kv_dim = g.n_head_kv * g.head_dim;
        std::vector<TensorWant> t;
        auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
        add("attn_norm.weight", {N});
        add("attn_qkv.weight", {N, q_dim + 2 * kv_dim});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        add("attn_output.weight", {q_dim, N});
        t.push_back({"attn_post_norm.weight", {N}, g.has_post_norm ? "post_attention_norm" : nullptr});
        add("ffn_norm.weight", {N});
        const auto gu = common::resolve_ffn_projection(FF,false,common::FfnKind::DenseSwiGlu,common::plamo_gate_up_order);
        add("ffn_up.weight", {N, gu.first_width});
        add("ffn_down.weight", {FF, N});
        t.push_back({"ffn_post_norm.weight", {N}, g.has_post_norm ? "post_ffw_norm" : nullptr});
        return t;
    }
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FF = g.n_ff, FS = g.n_ff_shexp;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    // MoE, every layer (the MTP block's too)
    add("ffn_gate_inp.weight", {N, NE});
    add("ffn_gate_inp_shexp.weight", {N});
    add("ffn_gate_shexp.weight", {N, FS});
    add("ffn_up_shexp.weight", {N, FS});
    add("ffn_down_shexp.weight", {FS, N});
    const auto routed = common::resolve_ffn_projection(FF,true,common::FfnKind::MoeSwiGlu,common::GateUpOrder::Separate);
    add("ffn_gate_exps.weight", {N, routed.first_width, NE});
    add("ffn_up_exps.weight", {N, routed.second_width, NE});
    add("ffn_down_exps.weight", {FF, N, NE});
    if (g.has_hyper_connections()) {
        // gated residual (Flash-Next): `gr_read` transposes, so the file's orientation is [hc_dim, hc_lr] / [hc_lr, hc_dim]
        const int64_t H = g.hc_dim();
        add("hc_attn_down.weight", {H, g.hc_lr});
        add("hc_attn_up.weight", {g.hc_lr, H});
        add("hc_attn_inject.weight", {H, g.hc});
        add("hc_attn_norm.weight", {H});
        add("hc_ffn_down.weight", {H, g.hc_lr});
        add("hc_ffn_up.weight", {g.hc_lr, H});
        add("hc_ffn_inject.weight", {H, g.hc});
        add("hc_ffn_norm.weight", {H});
    } else {
        // plain pre-norm residual (qwen35moe): x += mixer(rms(x)); x += moe(rms(x))
        add("attn_norm.weight", {N});
        add("post_attention_norm.weight", {N});
    }
    if (kind == LayerKind::Gdn) {
        add("attn_qkv.weight", {N, g.ssm_conv_channels});
        add("attn_gate.weight", {N, g.ssm_value_dim});
        add("ssm_out.weight", {g.ssm_value_dim, N});
        add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
        add("ssm_alpha.weight", {N, g.ssm_v_heads});
        add("ssm_beta.weight", {N, g.ssm_v_heads});
        add("ssm_a", {g.ssm_v_heads});
        add("ssm_dt.bias", {g.ssm_v_heads});
        add("ssm_norm.weight", {g.ssm_state_size});
    } else {
        // attention (query + output gate in attn_q), also the MTP block's
        add("attn_q.weight", {N, 2 * g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        if (g.has_indexer() && kind == LayerKind::Attention) {
            // `q_proj` is the QUERY count, `k_proj` the KEY width (round 194: they are different numbers)
            add("indexer.q_proj.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.k_proj.weight", {N, g.idx_key_dim});
            add("indexer.q_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.weight", {g.idx_key_dim});
        }
    }
    if (kind == LayerKind::Mtp) {
        // the GGUF-native MTP block: eh_proj over concat(enorm(embedding), hnorm(hidden))
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.shared_head_norm.weight", {N});
    }
    return t;
}

/// The tensors outside the layers, by family.  (Flash-Next's output_norm, PLE and n-gram tables are not listed:
/// the published files place them differently, and their loaders check them.)
inline std::vector<TensorWant> global_tensors(const ModelGeometry& g) {
    std::vector<TensorWant> t;
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    if (!g.tied_embeddings) t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
    if (g.has_hyper_connections()) {
        t.push_back({"output_hc_down.weight", {g.hc_dim(), g.hc_lr}});
        t.push_back({"output_hc_up.weight", {g.hc_lr, g.hc_dim()}});
        t.push_back({"output_hc_norm.weight", {g.hc_dim()}});
    } else {
        t.push_back({"output_norm.weight", {g.n_embd}});
    }
    return t;
}

/// Whether the family's table names every blk.* tensor its files carry (then an unnamed one is an error).
inline bool layout_table_complete(const ModelGeometry& g) { return g.family == strata::ModelFamily::Qwen35Moe || g.family == strata::ModelFamily::Plamo3; }

// A contiguous GGUF row retains its pitch and payload when *trailing* 1s
// are appended. Never trim a role's required dimensions (e.g. a single expert).
inline bool matches_role_shape(const std::vector<uint64_t>& actual, const std::vector<int64_t>& expected) {
    if (actual.size() < expected.size()) return false;
    for (size_t i = 0; i < actual.size(); ++i)
        if (i < expected.size() ? (expected[i] <= 0 || uint64_t(expected[i]) != actual[i]) : actual[i] != 1)
            return false;
    return true;
}
using RoleRanks = std::unordered_map<const strata::TensorInfo*, size_t>;

/// Checks the model `m` (all shards) against the layout table of `g`.  `checked` counts the tensors found.
inline bool check_gguf_layout(const strata::GgufModel& m, const ModelGeometry& g, std::string& err,
                              size_t* checked = nullptr, RoleRanks* ranks = nullptr) {
    if (checked) *checked = 0;
    const bool complete = layout_table_complete(g);
    std::unordered_set<const strata::TensorInfo*> named; // headers own immutable directory entries
    if (complete && !ranks) {
        size_t total = 0;
        for (size_t s=0; s<m.size(); ++s) total += m.shard(s).tensors().size();
        named.reserve(total);
    }
    RoleRanks staged;
    size_t n = 0;
    auto check = [&](const std::string& requested, const std::vector<int64_t>& shape, const std::string& alias = {}) {
        std::string_view name = requested;
        size_t s = 0;
        const strata::TensorInfo* t = m.find(name, &s);
        if (!alias.empty()) {
            size_t as;
            if (const auto* alt = m.find(alias, &as)) {
                if (t) { err = "ambiguous role: " + requested + " and " + alias; return false; }
                t = alt; s = as; name = alias;
            }
        }
        if (!t) {
            err = "missing " + requested;
            return false;
        }
        if (complete && !ranks) named.insert(t);
        if (!matches_role_shape(t->shape,shape)) {
            std::string got, want;
            for (uint64_t d : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
            err = std::string(name) + " is [" + got + "], the " + strata::model_family_title(g.family) + " layout wants [" + want + "]";
            return false;
        }
        if (!m.in_bounds(*t, s)) {
            err = std::string(name) + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
            return false;
        }
        if (ranks) staged.emplace(t,shape.size());
        ++n;
        return true;
    };
    for (const TensorWant& w : global_tensors(g))
        if (!check(w.name, w.shape)) return false;
    if (g.family == ModelFamily::Plamo3 && g.tied_embeddings && m.find("output.weight"))
        if (!check("output.weight",{g.n_embd,g.n_vocab})) return false; // metadata may live on an empty shard
    if (g.n_layers < 0 || g.n_mtp_layers < 0 || g.n_layers > INT64_MAX - g.n_mtp_layers) {
        err = "invalid trunk/MTP layer extent"; return false;
    }
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        for (const TensorWant& w : layer_tensors(g, l))
            if (!check(prefix + w.name, w.shape, w.alias ? prefix + w.alias : std::string())) return false;
    }
    if (complete) {
        for (size_t s = 0; s < m.size(); ++s)
            for (const strata::TensorInfo& t : m.shard(s).tensors())
                if (!(ranks ? staged.count(&t) : named.count(&t))) {
                    err = t.name + " is not in the " + std::string(strata::model_family_title(g.family)) + " layout";
                    return false;
                }
    }
    if (ranks) ranks->swap(staged);
    if (checked) *checked = n;
    return true;
}

}  // namespace strata::core
