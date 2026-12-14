// Hardware-free checks for strata-plan. Build with both the default geometry and q4_lite.
#include "strata/plan/plan.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdio>
#include <limits>
#include <string>

namespace {
int failures = 0;
void check(bool pass, const char* name) {
    if (!pass) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}
template <class F> void refused(F f, const char* name) {
    try { f(); } catch (const strata::plan::DoesNotClose&) { return; }
    check(false, name);
}
}  // namespace

int main() {
    using namespace strata::plan;
    const auto& model = strata::core::kCompiledGeometry;
    const Geometry g;
    check(g.n_layers == model.n_layers && g.n_qsa_layers == model.n_qsa_layers() &&
          g.n_kv_heads == model.n_head_kv && g.ssm_v_heads == model.ssm_v_heads &&
          g.ssm_conv_channels == model.ssm_conv_channels, "planner uses the compiled model");
    const uint64_t state = model.n_gdn_layers() *
        (model.ssm_state_size * model.ssm_v_heads * model.ssm_state_size +
         (model.ssm_d_conv - 1) * model.ssm_conv_channels) * sizeof(float);
    check(state_bytes(g) == state && make_plan(4096, g, Costs{}).state_bytes == state,
          "GDN state is included even when the caller supplies default costs");
    const uint64_t cell = 2 * model.n_head_kv * (model.head_dim + 2 * (model.head_dim / 64));
    check(kv_bytes_per_token(g) == (uint64_t)model.n_qsa_layers() *
          (cell + model.idx_key_dim * sizeof(float) / model.idx_block),
          "FP32 indexer key shared across query heads");
    for (const uint64_t ctx : {1u, 3u, 4u, 5u, 32768u, 40961u}) {
        // Mirror the arena layout of fully resident INT8 qsa_state_bytes plus session_bytes' shared RoPE.
        const uint64_t pages = (ctx + 3) / 4;
        const uint64_t keys = ctx / model.idx_block + 2 + model.idx_block;
        const uint64_t base = pages * (4 * cell + 4) + 64 + 64 + keys * model.idx_key_dim * 4 +
                              16 + strata::kernels::qsa_step_bytes() + 16 + model.n_head * 4;
        auto arena = [](uint64_t bytes) { return (bytes + 15) / 16 * 16 + 256; };
        const uint64_t kv = arena(base + ctx * model.n_rot * sizeof(float)) + (model.n_qsa_layers() - 1) * arena(base);
        check(make_plan(ctx, g, Costs{}).kv_bytes == kv, "page rounding, shared RoPE, controls and FP32 pooled/tail keys");
    }
    Costs c;
    c.dense_bytes = 900;
    c.embd_bytes = 500;
    c.mtp_bytes = 1200;
    c.workspace_bytes = 200;
    c.state_bytes = 0;
    c.expert_blob = 12345;
    const auto kv = make_plan(64, g, c).kv_bytes;
    const auto budget = kv + 2800 + c.expert_blob;
    if (model.n_expert) {
        const auto p = make_plan(64, g, c, budget + 7);
        check(p.state_bytes == 0 && p.cache_slots == 1 && p.vram_used == budget,
              "explicit state zero, one complete slot, unused remainder");
        check(to_string(p).find("12345 B") != std::string::npos, "reported slot width follows the supplied format");
        refused([&]{ make_plan(64, g, c, budget - 1); }, "no partial expert slot");
    }
    refused([&]{ make_plan(0, g, c); }, "context must be positive");
    refused([&]{ make_plan(64, g, c, 0); }, "no fallback from zero budget");
    c.workspace_bytes = (std::numeric_limits<uint64_t>::max)();
    refused([&]{ make_plan(64, g, c); }, "fixed costs cannot wrap");
    c.workspace_bytes = 200;
    refused([&]{ make_plan(1ull << 63, g, c); }, "context product cannot wrap");
    Geometry invalid = g;
    invalid.n_qsa_layers = invalid.n_layers + 1;
    refused([&]{ make_plan(64, invalid, c); }, "attention layer count cannot exceed the trunk");
    invalid = g;
    invalid.kv_group = 0;
    refused([&]{ make_plan(64, invalid, c); }, "zero KV group refused before division");
    Geometry dense = g;
    dense.n_expert = 0;
    c.expert_blob = 0;
    const auto d = make_plan(64, dense, c, budget);
    check(!d.cache_slots && !d.cache_bytes && d.vram_used == kv + 2800, "no phantom cache for a dense model");
    if (model.n_expert) refused([&]{ make_plan(64, g, c); }, "zero MoE slot size");
    std::printf("memory_plan_test (%s): %d failures\n", strata::core::kGeometryName, failures);
    return failures ? 1 : 0;
}
