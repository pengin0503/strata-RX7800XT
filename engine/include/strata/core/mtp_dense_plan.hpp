#pragma once

#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::core {

// The dense drafter consumes precisely this roster. It never reads the
// target's sparse indexer; historical packs may contain that tensor.
enum class MtpDenseId : uint8_t {
    FcEmbedding, FcHidden, Query, Key, Value, Output, SharedGate, SharedUp, SharedDown,
    EmbedNorm, HiddenNorm, QueryNorm, KeyNorm, Router, SharedScalar,
    AttnNorm, AttnDown, AttnUp, AttnInject, MlpNorm, MlpDown, MlpUp, MlpInject,
    FinalNorm, FinalDown, FinalUp, Count
};
inline constexpr size_t kMtpDenseCount = size_t(MtpDenseId::Count);
inline constexpr size_t kMtpDenseQ8Count = size_t(MtpDenseId::EmbedNorm);
inline constexpr std::array<std::string_view, kMtpDenseCount> kMtpDenseNames = {
    "fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
    "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
    "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
    "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight", "self_attn.q_norm.weight",
    "self_attn.k_norm.weight", "mlp.gate.weight", "mlp.shared_expert_gate.weight",
    "attn_hyper_connection.hc_norm.weight", "attn_hyper_connection.input_mix_weight_down.weight",
    "attn_hyper_connection.input_mix_weight_up.weight", "attn_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.hc_norm.weight", "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up.weight", "mlp_hyper_connection.block_inject_weight.weight",
    "hyper_connection_mixer.hc_norm.weight", "hyper_connection_mixer.input_mix_weight_down.weight",
    "hyper_connection_mixer.input_mix_weight_up.weight"
};

constexpr MtpDenseId mtp_dense_id(std::string_view name) {
    for (size_t i = 0; i < kMtpDenseCount; ++i)
        if (kMtpDenseNames[i] == name) return MtpDenseId(i);
    return MtpDenseId::Count;
}
constexpr std::string_view mtp_dense_kind(MtpDenseId id) {
    if (size_t(id) < kMtpDenseQ8Count) return "q8_0";
    switch (id) {
        case MtpDenseId::EmbedNorm: case MtpDenseId::HiddenNorm:
        case MtpDenseId::QueryNorm: case MtpDenseId::KeyNorm: case MtpDenseId::AttnNorm:
        case MtpDenseId::MlpNorm: case MtpDenseId::FinalNorm: return "f32";
        case MtpDenseId::Router: case MtpDenseId::SharedScalar:
        case MtpDenseId::AttnDown: case MtpDenseId::AttnUp: case MtpDenseId::AttnInject:
        case MtpDenseId::MlpDown: case MtpDenseId::MlpUp: case MtpDenseId::MlpInject:
        case MtpDenseId::FinalDown: case MtpDenseId::FinalUp: return "bf16";
        case MtpDenseId::Count:
        default: return {};
    }
}

struct MtpDenseGeometry {
    int64_t width, heads, kv_heads, head_dim, hc, rank, ff, experts;
};
struct MtpDensePlan {
    struct Entry { uint64_t off = 0, bytes = 0; int rows = 0, cols = 0; };
    std::array<Entry, kMtpDenseCount> slots{};
    const Entry& operator[](MtpDenseId id) const { return slots[size_t(id)]; }
};

// Invoke after the sidecar's generic span/size/overlap validation.
// Matrix row strides are part of the interface. Norm vectors may be split
// into equivalent rows because consumers address their flat elements.
template<class Tensor>
bool resolve_mtp_dense(const std::vector<Tensor>& fields, MtpDenseGeometry g, MtpDensePlan& out, std::string& err) {
    for (const auto n : {g.width, g.heads, g.kv_heads, g.head_dim, g.hc, g.rank, g.ff, g.experts}) {
        if (n < 1 || n > INT_MAX) { err = "mtp: invalid dense model dimensions"; return false; }
    }
    if (g.hc > INT_MAX / g.width ||
        g.heads > INT_MAX / g.head_dim / 2 || g.kv_heads > INT_MAX / g.head_dim) {
        err = "mtp: overflowing dense model dimensions";
        return false;
    }
    const auto hcn = g.hc * g.width, q = g.heads * g.head_dim, kv = g.kv_heads * g.head_dim;
    const auto n = g.width, ff = g.ff, lr = g.rank;
    // 0 rows means a flat vector of cols values; its byte size is canonical.
    struct Shape { int64_t rows, cols; };
    const std::array<Shape, kMtpDenseCount> want = {{
        {n,n}, {n,n}, {q*2,n}, {kv,n}, {kv,n}, {n,q}, {ff,n}, {ff,n}, {n,ff},
        {0,n}, {0,hcn}, {0,g.head_dim}, {0,g.head_dim}, {g.experts,n}, {0,n},
        {0,hcn}, {lr,hcn}, {hcn,lr}, {g.hc,hcn},
        {0,hcn}, {lr,hcn}, {hcn,lr}, {g.hc,hcn},
        {0,hcn}, {lr,hcn}, {hcn,lr}
    }};
    MtpDensePlan next;
    for (size_t i = 0; i < want.size(); ++i) {
        const auto name = kMtpDenseNames[i];
        const Tensor* found = nullptr;
        for (const auto& t : fields) if (t.name == name) { found = &t; break; }
        if (!found) { err = "mtp: missing dense tensor " + std::string(name); return false; }
        const auto [rows, cols] = want[i];
        const auto kind = mtp_dense_kind(MtpDenseId(i));
        const auto& t = *found;
        const bool dimensions = rows ? t.rows == rows && t.cols == cols
            : t.rows > 0 && t.cols > 0 && t.rows <= cols && cols % t.rows == 0 && t.cols == cols / t.rows;
        if (t.kind != kind || !dimensions) {
            err = "mtp: incompatible dense tensor " + std::string(name);
            return false;
        }
        next.slots[i] = {t.off, t.bytes, int(t.rows), int(t.cols)};
    }
    out = next;
    return true;
}

}  // namespace strata::core
