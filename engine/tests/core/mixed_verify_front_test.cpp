// Standalone host-only proof of the serial seam's contract and error states.
#include "strata/core/mixed_verify_front.hpp"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace strata::core;
#define CHECK(e) do { if (!(e)) { std::cerr << "FAIL line " << __LINE__ << ": " << #e << '\n'; std::abort(); } } while (0)

static ModelGeometry swift() {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.n_head = 16;
    g.ssm_v_heads = 32;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = g.n_ff_shexp = 512;
    return g;
}

int main() {
    using Phase = MixedVerifyPhase;
    const auto geometry = swift();
    CHECK(swift_mixed_verify_geometry(geometry));
    CHECK(!swift_mixed_verify_geometry(ModelGeometry{}));
    for (auto field : { &ModelGeometry::n_layers, &ModelGeometry::n_embd, &ModelGeometry::n_vocab,
                         &ModelGeometry::qsa_interval, &ModelGeometry::ssm_state_size,
                         &ModelGeometry::ssm_k_heads, &ModelGeometry::ssm_v_heads,
                         &ModelGeometry::ssm_d_conv, &ModelGeometry::ssm_conv_channels, &ModelGeometry::ssm_value_dim,
                         &ModelGeometry::n_head, &ModelGeometry::n_head_kv, &ModelGeometry::head_dim,
                         &ModelGeometry::n_rot, &ModelGeometry::idx_q_heads, &ModelGeometry::idx_key_dim,
                         &ModelGeometry::idx_block, &ModelGeometry::idx_top_k, &ModelGeometry::hc,
                         &ModelGeometry::hc_lr, &ModelGeometry::n_expert, &ModelGeometry::n_expert_used,
                         &ModelGeometry::n_ff, &ModelGeometry::n_ff_shexp }) {
        auto g = geometry;
        ++(g.*field);
        CHECK(!swift_mixed_verify_geometry(g));
    }
    for (bool remote_run_ok : {false, true}) for (bool local_run_ok : {false, true})
    for (bool remote_commit_ok : {false, true}) for (bool local_commit_ok : {false, true}) {
        Phase phase = Phase::Idle;
        std::vector<int> calls;
        std::string err;
        {
            MixedVerifyStep step(phase);
            CHECK(step.begin(Phase::Idle, err));
            CHECK(step.invoke([&] { calls.push_back(1); return remote_run_ok; }, "remote run", err) == remote_run_ok);
            if (remote_run_ok) {
                calls.push_back(2);
                if (local_run_ok) step.finish(Phase::Ready);
            }
        }
        if (!remote_run_ok || !local_run_ok) {
            CHECK(phase == Phase::Faulted);
            MixedVerifyStep again(phase);
            CHECK(!again.begin(Phase::Idle, err));
            continue;
        }
        CHECK(phase == Phase::Ready);
        {
            MixedVerifyStep step(phase);
            CHECK(!step.begin(Phase::Idle, err));  // a duplicate window is rejected before RPC
            CHECK(step.begin(Phase::Ready, err));
            CHECK(step.invoke([&] { calls.push_back(3); return remote_commit_ok; }, "remote commit", err) == remote_commit_ok);
            if (remote_commit_ok) {
                calls.push_back(4);
                if (local_commit_ok) step.finish(Phase::Idle);
            }
        }
        CHECK(phase == (remote_commit_ok && local_commit_ok ? Phase::Idle : Phase::Faulted));
        if (remote_commit_ok && local_commit_ok) CHECK(calls == (std::vector<int>{1, 2, 3, 4}));
    }
    Phase phase = Phase::Idle;
    std::string err;
    {
        MixedVerifyStep step(phase);
        CHECK(step.begin(Phase::Idle, err));
        CHECK(!step.invoke([]() -> bool { throw std::runtime_error("RPC transport"); }, "remote run", err));
        CHECK(err.find("RPC transport") != std::string::npos);
    }
    CHECK(phase == Phase::Faulted);
    std::cout << "PASS: Swift geometry, 16 run/commit fault combinations, duplicate and thrown RPC\n";
}
