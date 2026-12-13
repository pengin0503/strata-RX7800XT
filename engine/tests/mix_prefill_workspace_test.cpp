// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
#include "../src/mix/mix_prefill_workspace.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failure at line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    using strata::mix::PrefillWorkspace;
    int cases = 0;
    for (bool compact : {false, true}) for (bool fused : {false, true})
    for (bool combine : {false, true}) for (bool gpu_router : {false, true})
    for (bool lora : {false, true}) {
        const PrefillWorkspace ws{compact, fused, combine, gpu_router, lora};
        if (!compact) {
            CHECK(ws.rotation() && ws.lora_or_unfused() && ws.slots() && ws.scatter() && ws.host_plan());
        }
        for (int adapters = 0; adapters < 8; ++adapters) {
            // Adapter scales can change from layer to layer or between requests.
            const bool shared_down = lora && (adapters & 1);
            const bool moe_gate_up = lora && (adapters & 2);
            const bool moe_down = lora && (adapters & 4);
            if (!fused) CHECK(ws.rotation());   // QSA/GDN and MoE FP32 rotations
            if (!fused || shared_down || moe_gate_up) CHECK(ws.lora_or_unfused());
            if (!gpu_router) CHECK(ws.host_plan());
            if (combine) CHECK(ws.slots());
            else CHECK(ws.scatter());
            if (moe_down || moe_gate_up) CHECK(ws.layer_lora);
            ++cases;
        }
        if (compact) {
            CHECK(ws.rotation() == !fused);
            CHECK(ws.lora_or_unfused() == (!fused || lora));
            CHECK(ws.host_plan() == !gpu_router);
            CHECK(ws.slots() == combine && ws.scatter() != combine);
        }
    }
    // Reloading a model must not inherit a previous request's selections.
    for (bool lora : {false, true, false}) {
        const PrefillWorkspace ws{true, true, true, false, lora};
        const size_t c = 2048, d = 2048, top_k = 8, ff = 512;
        const size_t removed = (ws.rotation() ? 0 : c * (4096 + top_k * ff) * sizeof(float)) +
            (ws.lora_or_unfused() ? 0 : c * (2 * ff + top_k * d) * sizeof(float)) +
            (ws.scatter() ? 0 : c * (top_k + d) * sizeof(float));
        CHECK(removed == (lora ? 80U : 216U) * 1024U * 1024U + 65536U);
    }
    std::printf("MIX prefill workspace: %d combinations passed\n", cases);
}
