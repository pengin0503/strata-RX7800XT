// Standalone, hardware-free census of the fully resident INT8 KV + FP32 GDN reference path.
// Caller supplies actual weight, workspace and expert-slot costs. Streaming, elastic KV, alternate
// quantizations and driver allocations require the runtime planner; this estimate does not enable them.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::plan {

struct Geometry {
    int n_layers = core::kCompiledGeometry.n_layers;
    int n_qsa_layers = core::kCompiledGeometry.n_qsa_layers();
    int n_kv_heads = core::kCompiledGeometry.n_head_kv;
    int head_dim = core::kCompiledGeometry.head_dim;
    int kv_group = 64; // one fp16 scale per group (kernels/kv_q8.hpp)
    int qsa_block = core::kCompiledGeometry.idx_block;
    int indexer_q_heads = core::kCompiledGeometry.idx_q_heads;
    int indexer_key_heads = 1; // k_proj is shared: query heads multiply scores, not stored keys
    int indexer_key_dim = core::kCompiledGeometry.idx_key_dim;
    int ssm_state_size = core::kCompiledGeometry.ssm_state_size;
    int ssm_v_heads = core::kCompiledGeometry.ssm_v_heads;
    int ssm_d_conv = core::kCompiledGeometry.ssm_d_conv;
    int ssm_conv_channels = core::kCompiledGeometry.ssm_conv_channels;
    int page_size = (int)kernels::qsa_real_shapes().page_size;
    int n_head = core::kCompiledGeometry.n_head;
    int n_rot = core::kCompiledGeometry.n_rot;
    int n_expert = core::kCompiledGeometry.n_expert;

    int n_gdn_layers() const { return n_layers - n_qsa_layers; }
};

struct Costs {
    uint64_t expert_blob = 1382400; // nominal Flash-Next Q2_0 slot; override for a different pack
    uint64_t dense_bytes = 0;
    uint64_t embd_bytes = 0;
    uint64_t mtp_bytes = 0;
    uint64_t workspace_bytes = 0;
    std::optional<uint64_t> state_bytes; // absent: derive GDN recurrence + conv history; explicit zero is allowed
};

struct DoesNotClose : std::runtime_error {
    explicit DoesNotClose(const std::string& w) : std::runtime_error(w) {}
};

namespace detail {
inline uint64_t add(uint64_t a, uint64_t b) {
    if (b > (std::numeric_limits<uint64_t>::max)() - a) throw DoesNotClose("byte sum overflow");
    return a + b;
}
inline uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > (std::numeric_limits<uint64_t>::max)() / a) throw DoesNotClose("byte product overflow");
    return a * b;
}
inline void validate(const Geometry& g) {
    if (g.n_layers <= 0 || g.n_qsa_layers < 0 || g.n_qsa_layers > g.n_layers || g.n_expert < 0)
        throw DoesNotClose("invalid layer or expert count");
    if (g.n_gdn_layers() && (g.ssm_state_size <= 0 || g.ssm_v_heads <= 0 || g.ssm_d_conv < 1 || g.ssm_conv_channels <= 0))
        throw DoesNotClose("invalid GDN geometry");
    if (g.n_qsa_layers && (g.n_head <= 0 || g.n_kv_heads <= 0 || g.head_dim <= 0 || g.kv_group <= 0 ||
                           g.head_dim % g.kv_group || g.qsa_block <= 0 || g.page_size <= 0 ||
                           g.n_rot < 0 || g.n_rot % 2 || g.n_rot > g.head_dim ||
                           g.indexer_key_heads < 0 || g.indexer_key_dim < 0))
        throw DoesNotClose("invalid INT8 KV or indexer geometry");
}
inline uint64_t cell_bytes(const Geometry& g) {
    // K and V, each in grouped INT8 with fp16 scales.
    return mul(2ull * g.n_kv_heads, g.head_dim + 2ull * (g.head_dim / g.kv_group));
}
inline uint64_t key_bytes(const Geometry& g) {
    return mul(mul(g.indexer_key_heads, g.indexer_key_dim), sizeof(float));
}
} // namespace detail

// session.cpp: one FP32 recurrence and d_conv-1 rows of history per GDN layer.
inline uint64_t state_bytes(const Geometry& g) {
    using namespace detail;
    validate(g);
    if (!g.n_gdn_layers()) return 0;
    const uint64_t recurrence = mul(mul(g.ssm_state_size, g.ssm_v_heads), g.ssm_state_size);
    const uint64_t history = mul(g.ssm_d_conv - 1, g.ssm_conv_channels);
    return mul(g.n_gdn_layers(), mul(add(recurrence, history), sizeof(float)));
}

// Steady-state payload only. The budget uses resident_kv_bytes, not this average times the context.
inline uint64_t kv_bytes_per_token(const Geometry& g) {
    using namespace detail;
    validate(g);
    if (!g.n_qsa_layers) return 0;
    return mul(g.n_qsa_layers, add(cell_bytes(g), key_bytes(g) / g.qsa_block));
}

inline uint64_t resident_kv_bytes(const Geometry& g, uint64_t ctx) {
    using namespace detail;
    validate(g);
    if (!ctx) throw DoesNotClose("max-context must be positive");
    if (!g.n_qsa_layers) return 0;

    // layer_qsa_kv.inl: kv_plan, kv_pool_bytes(INT8), qsa_state_bytes (mode 0, nonelastic).
    const uint64_t pages = 1 + (ctx - 1) / g.page_size;
    const uint64_t pool = add(mul(mul(pages, g.page_size), cell_bytes(g)), 64 + 4 * 16);
    const uint64_t table = mul(pages, sizeof(int32_t));
    // pooled (ctx / block + 2), tail (block - 1) and dead (1) rows of FP32 keys.
    const uint64_t rows = add(ctx / g.qsa_block, 2ull + g.qsa_block);
    const uint64_t keys = mul(rows, key_bytes(g));
    const uint64_t controls = 16 + kernels::qsa_step_bytes() + 16 + 4ull * g.n_head;
    const uint64_t base = add(add(pool, table), add(keys, controls));
    const auto arena = [](uint64_t n) { return add(add(n, 15) & ~uint64_t{15}, 256); };
    // session_bytes owns cos/sin once; every other layer borrows them.
    const uint64_t rope = mul(ctx, mul(g.n_rot, sizeof(float)));
    return add(arena(add(base, rope)), mul(g.n_qsa_layers - 1, arena(base)));
}

struct Plan {
    uint64_t max_context = 0;
    uint64_t kv_bytes = 0;
    uint64_t state_bytes = 0;
    uint64_t cache_bytes = 0;
    uint64_t cache_slots = 0;
    uint64_t vram_budget = 0;
    uint64_t vram_used = 0;
    uint64_t weights_workspace_bytes = 0;
    uint64_t expert_blob = 0;
    std::vector<std::string> notes;
};

// Historical standard-tier pool, for callers explicitly reproducing that budget.
inline uint64_t vram_pool_bytes() { return 5943000000ull; }

// 'pool' is the total available budget. Every supplied cost is charged exactly once.
inline Plan make_plan(uint64_t max_context, const Geometry& g, const Costs& c,
                      uint64_t pool = vram_pool_bytes()) {
    using namespace detail;
    Plan p;
    p.max_context = max_context;
    p.vram_budget = pool;
    p.kv_bytes = resident_kv_bytes(g, max_context);
    p.state_bytes = c.state_bytes ? *c.state_bytes : state_bytes(g);
    p.weights_workspace_bytes = add(add(c.dense_bytes, c.embd_bytes), add(c.mtp_bytes, c.workspace_bytes));
    const uint64_t required = add(add(p.kv_bytes, p.state_bytes), p.weights_workspace_bytes);
    if (required > pool) {
        throw DoesNotClose("max-context " + std::to_string(max_context) + " needs " +
                           std::to_string(required) + " B of the " + std::to_string(pool) +
                           " B VRAM pool; reduce --max-context");
    }
    p.vram_used = required;
    if (!g.n_expert) return p; // dense model: no expert cache
    if (!c.expert_blob) throw DoesNotClose("expert slot size must be positive");
    p.expert_blob = c.expert_blob;
    p.cache_bytes = pool - required;
    p.cache_slots = p.cache_bytes / p.expert_blob;
    if (!p.cache_slots)
        throw DoesNotClose("no room for even one expert cache slot at max-context " + std::to_string(max_context));
    p.vram_used = pool - p.cache_bytes % p.expert_blob;
    return p;
}

inline std::string to_string(const Plan& p) {
    auto gb = [](uint64_t b) { return std::to_string(b / 1e9); };
    std::string s;
    s += "memory plan  --max-context " + std::to_string(p.max_context) + "  (resident INT8 KV estimate)\n";
    s += "  KV + indexer + RoPE " + gb(p.kv_bytes) + " GB\n";
    s += "  recurrent state     " + gb(p.state_bytes) + " GB  (GDN recurrence + conv history)\n";
    s += "  weights + workspace " + gb(p.weights_workspace_bytes) + " GB\n";
    if (p.expert_blob)
        s += "  expert cache budget " + gb(p.cache_bytes) + " GB  (" + std::to_string(p.cache_slots) +
             " slots of " + std::to_string(p.expert_blob) + " B)\n";
    s += "  VRAM pool           " + gb(p.vram_budget) + " GB\n";
    for (const std::string& n : p.notes) s += "  note: " + n + "\n";
    return s;
}

} // namespace strata::plan
