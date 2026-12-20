// SPDX-License-Identifier: MIT
#pragma once

#include "strata/core/geometry.hpp"

#include <exception>
#include <string>

namespace strata::core {

// This gate is a byte layout contract, not a model identifier. The worker
// handshake must separately bind the identical weights, token IDs, PLE
// asset, cache format, arithmetic policy, build and layered ownership.
constexpr bool swift_mixed_verify_geometry(const ModelGeometry& g) noexcept {
    return g.family == strata::ModelFamily::Qwen4Exp &&
           g.n_embd == 2048 && g.n_layers == 40 && g.n_vocab == 248320 &&
           g.qsa_interval == 4 && g.hc == 4 && g.hc_lr == 256 &&
           g.ssm_state_size == 128 && g.ssm_k_heads == 16 && g.ssm_v_heads == 32 &&
           g.ssm_d_conv == 4 && g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096 &&
           g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 && g.n_rot == 64 &&
           g.idx_q_heads == 4 && g.idx_key_dim == 128 && g.idx_block == 4 && g.idx_top_k == 2048 &&
           g.n_expert == 256 && g.n_expert_used == 8 && g.n_ff == 512 && g.n_ff_shexp == 512;
}

enum class MixedVerifyPhase { Idle, Active, Ready, Faulted };

// No replay after a failed RPC or any local error after issuing one. Either
// stage may already have mutated GDN, QSA or PLE. Only construction of a new
// verifier/worker can recover; do not attempt to reuse uncertain state.
class MixedVerifyStep {
public:
    explicit MixedVerifyStep(MixedVerifyPhase& phase) noexcept : phase_(phase) {}
    MixedVerifyStep(const MixedVerifyStep&) = delete;
    ~MixedVerifyStep() { if (active_) phase_ = MixedVerifyPhase::Faulted; }
    bool begin(MixedVerifyPhase from, std::string& err) {
        if (phase_ != from) {
            err = phase_ == MixedVerifyPhase::Faulted
                ? "verify mixed split: earlier transaction failed; restart both stages"
                : "verify mixed split: run and commit must alternate";
            return false;
        }
        phase_ = MixedVerifyPhase::Active;
        active_ = true;
        return true;
    }
    template <class Fn>
    bool invoke(Fn&& fn, const char* what, std::string& err) {
        const char* label = what ? what : "step";
        err.clear();
        try {
            if (fn()) return true;
            if (err.empty()) err = std::string("verify mixed split: ") + label + " failed";
        } catch (const std::exception& e) {
            err = std::string("verify mixed split: ") + label + ": " + e.what();
        } catch (...) {
            err = std::string("verify mixed split: ") + label + " threw";
        }
        phase_ = MixedVerifyPhase::Faulted;
        active_ = false;
        return false;
    }
    bool active() const noexcept { return active_; }
    void finish(MixedVerifyPhase to) noexcept {
        if (!active_) return;
        phase_ = to;
        active_ = false;
    }
private:
    MixedVerifyPhase& phase_;
    bool active_ = false;
};

}  // namespace strata::core
