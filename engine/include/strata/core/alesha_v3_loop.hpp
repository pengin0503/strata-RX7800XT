#pragma once

// ============================================================================
// Jason Titus Looped-Qwen4-35B-A3B (alesha-v3) Recurrent-Depth Loop Engine
// ============================================================================
// Primary specifications:
//   - HF Adapter: https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B
//     (ckpt_best_alesha_v3.safetensors, 104.6 MB, version 3 / alesha_v3, T=1..8)
//   - Sidecar & loop_ops math spec:
//     https://github.com/jasontitus/loopedqwen-next/blob/main/docs/SUSHI_QWEN4_35B.md
//   - Trainer / vLLM plugin / scorecard:
//     https://github.com/jasontitus/loopedqwen
//   - Port-source reference:
//     https://github.com/aiordanescu/Strata/tree/qwen4-titus-loop
//
// Design invariants:
//   1. Strictly separate from homemade STRATA_LOOP_LAYER_K2 (v7_think_controls.hpp).
//   2. Default OFF (STRATA_ALESHA_V3_LOOP=0, T=1).
//   3. OFF and T=1 are byte-identical to stock 40-layer Qwen4-35B-A3B execution.
//   4. Runtime T switching across {1, 2, 3} without reloading weights.
//   5. Mutually exclusive with MTP draft (matching upstream Strata 0.2.27).
//   6. Zero-LoRA enforcement: rejects adapters with any non-zero lora_b tensor
//      or unsupported loop_cd_omega != 0.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::loop::alesha_v3 {

inline constexpr int kNumLayers       = 40;
inline constexpr int kCoreStartLayer  = 12;
inline constexpr int kCoreEndLayer    = 28;  // exclusive: L12..L27 (16 layers)
inline constexpr int kCoreNumLayers   = kCoreEndLayer - kCoreStartLayer;
inline constexpr int kNumStreams      = 4;
inline constexpr int kHiddenDim       = 2048;
inline constexpr int kStateDim        = kNumStreams * kHiddenDim;  // 8192
inline constexpr int kEntryInDim      = 2 * kStateDim;             // 16384
inline constexpr int kRank            = 128;
inline constexpr int kMaxExtraPasses  = 7;                         // T up to 8
inline constexpr int kNumMixers       = 4;
inline constexpr float kRmsEps        = 1e-6f;

inline constexpr std::array<int, kNumMixers> kMixerLocalSteps   = {3, 7, 11, 15};
inline constexpr std::array<int, kNumMixers> kMixerGlobalLayers = {15, 19, 23, 27};

enum class SHatMode {
    RmsMatch,   // n_s * rms(a_h) / rms(n_s_h)  (loop_math.py / alesha-v3 / aiordanescu)
    MulRefRms,  // n_s * rms(a_h)               (sushi v1.9.1)
};

struct AdapterSidecarConfig {
    SHatMode s_hat_mode      = SHatMode::RmsMatch;
    bool delta_rms_match     = true;   // true in ckpt_best_alesha_v3.json (v4/MLX/vLLM); false in sushi v1.9.1
    int max_trained_passes   = 3;      // max_trained_slot = max(0, max_trained_passes - 2) = 1
    double loop_cd_omega     = 0.0;    // must be 0.0 (not supported)
    std::string mixer_source = "core_exit";
    std::string format       = "alesha-v3";

    int max_trained_slot() const noexcept {
        if (max_trained_passes <= 2) return 0;
        if (max_trained_passes >= kMaxExtraPasses + 1) return kMaxExtraPasses - 1;
        return max_trained_passes - 2;
    }
};

struct RuntimeSwitches {
    bool enabled             = false;  // STRATA_ALESHA_V3_LOOP (default OFF)
    int loop_passes          = 1;      // STRATA_ALESHA_V3_PASSES in {1, 2, 3} (default 1)
    std::string adapter_path;          // STRATA_ALESHA_V3_ADAPTER
    std::string config_path;           // optional override; defaults to <adapter_stem>.json
    int delta_rms_override   = -1;     // -1: use sidecar JSON; 0: false; 1: true
    int s_hat_mode_override  = -1;     // -1: use sidecar JSON; 0: rms_match; 1: mul_ref_rms

    static RuntimeSwitches from_env();
};

struct WorkspaceEntryWeights {
    std::vector<float> entry_a;       // [128, 16384]
    std::vector<float> entry_b;       // [8192, 128]
    std::vector<float> g_mix_base;    // [8192]
    std::vector<float> g_mix_pass;    // [7, 8192]
    std::vector<float> g_mix_rem;     // [7, 8192]
    std::vector<float> g_state_base;  // [8192]
    std::vector<float> g_state_pass;  // [7, 8192]
    std::vector<float> g_state_rem;   // [7, 8192]
    std::vector<float> norm_a_weight; // [8192]
    std::vector<float> norm_s_weight; // [8192]
};

struct CrossPassMixerWeights {
    int global_layer = -1;            // 15, 19, 23, 27
    int local_step   = -1;            // 3, 7, 11, 15
    std::vector<float> delta_kappa;   // [8192]
    std::vector<float> dkappa_pass;   // [7, 8192]
    std::vector<float> dkappa_rem;    // [7, 8192]
    std::vector<float> gamma;         // [8192]
    std::vector<float> gamma_pass;    // [7, 8192]
    std::vector<float> gamma_rem;     // [7, 8192]
    std::vector<float> mix_a;         // [128, 8192]
    std::vector<float> mix_b;         // [8192, 128]
    std::vector<float> norm_weight;   // [8192]
};

struct LoadReport {
    size_t total_tensors_in_file = 0;
    size_t active_tensors_loaded = 0;  // must be 46 (10 entry + 4 * 9 mixers)
    size_t zero_lora_b_verified  = 0;  // count of lora_b tensors verified == 0.0f
    std::string header_format;
};

struct PassSlot {
    int p_eff = 0;
    int r_eff = 0;
};

// Computes clamped pass / remaining-pass embedding slot indices for pass_idx >= 1.
PassSlot compute_pass_slot(int pass_idx, int total_passes, int max_trained_slot) noexcept;

// Maps (global_layer in [0..39], pass_idx in [0..T-1]) to an isolated GDN/QSA state slot.
int state_slot_for(int global_layer, int pass_idx) noexcept;

// Per-pass GDN / QSA state-arena planner for multi-pass core isolation (L12..L27).
// Qwen4-35B-A3B has 30 GDN layers + 10 QSA layers (every 4th: L3,7,11,15,19,23,27,31,35,39).
// Within Core L12..L27 (16 layers): 12 GDN layers + 4 QSA layers (L15, 19, 23, 27).
// For max_passes = 3: 30 + 2*12 = 54 GDN slots and 10 + 2*4 = 18 QSA pools (matching aiordanescu/Strata).
struct AleshaV3StateLayout {
    int max_passes      = 1;
    int total_gdn_slots = 30;
    int total_qsa_pools = 10;

    static AleshaV3StateLayout for_max_passes(int max_passes) noexcept;
    static bool is_qsa_layer(int global_layer) noexcept;
    int gdn_slot(int global_layer, int pass_idx) const noexcept;
    int qsa_pool(int global_layer, int pass_idx) const noexcept;
};

// Parses --alesha-v3-* CLI flags (plus detects --mtp for mutual exclusion).
bool parse_cli_args(int argc, const char* const* argv, RuntimeSwitches& sw, bool& mtp_requested, std::string& err);

// Returns mixer index in [0..3] for global_layer in {15, 19, 23, 27}, or -1 otherwise.
int mixer_index_for_layer(int global_layer) noexcept;

// Exact FP32 per-stream GroupedRMSNorm over H=4, D=2048 (S=8192).
void grouped_rms_norm_f32(const float* x, const float* weight, float* out, float eps = kRmsEps) noexcept;

class AleshaV3Adapter {
public:
    bool load(const std::string& safetensors_path,
              const std::string& sidecar_json_path,
              std::string& err,
              LoadReport* report = nullptr);

    bool is_loaded() const noexcept { return loaded_; }
    const AdapterSidecarConfig& config() const noexcept { return cfg_; }
    AdapterSidecarConfig& mutable_config() noexcept { return cfg_; }
    const WorkspaceEntryWeights& entry() const noexcept { return entry_; }
    const CrossPassMixerWeights& mixer(int idx) const {
        if (idx < 0 || idx >= kNumMixers) throw std::out_of_range("alesha_v3 mixer index out of range");
        return mixers_[static_cast<std::size_t>(idx)];
    }

    void apply_workspace_entry(const float* s_prev,
                               const float* a,
                               int pass_idx,
                               int total_passes,
                               float* out) const;

    void apply_cross_pass_mixer(int mixer_idx,
                                const float* x,
                                const float* m_prev,
                                int pass_idx,
                                int total_passes,
                                float* out) const;

private:
    bool loaded_ = false;
    AdapterSidecarConfig cfg_;
    WorkspaceEntryWeights entry_;
    std::array<CrossPassMixerWeights, kNumMixers> mixers_;
};

class AleshaV3LoopRuntime {
public:
    using LayerStepFn = std::function<bool(int global_layer, int pass_idx, int state_slot, float* R_8192, std::string& err)>;
    using BatchedLayerStepFn =
        std::function<bool(int global_layer, int pass_idx, int state_slot, int n_tokens, float* R_batch_Tx8192, std::string& err)>;

    bool init(const RuntimeSwitches& sw, bool mtp_enabled, std::string& err, LoadReport* report = nullptr);
    bool set_passes(int total_passes, bool mtp_enabled, std::string& err);
    static bool check_mtp_exclusivity(bool loop_enabled, int total_passes, bool mtp_enabled, std::string& err);

    bool is_enabled() const noexcept { return switches_.enabled; }
    int passes() const noexcept { return switches_.loop_passes; }
    bool is_active() const noexcept {
        return switches_.enabled && adapter_.is_loaded() && switches_.loop_passes > 1;
    }

    const AleshaV3Adapter& adapter() const noexcept { return adapter_; }
    AleshaV3Adapter& mutable_adapter() noexcept { return adapter_; }

    bool execute_40_layers(float* R_8192, const LayerStepFn& step_fn, std::string& err) const;

    // Batched prefill driver on [n_tokens, 8192] (row-major per token).
    bool execute_40_layers_batched(int n_tokens,
                                   float* R_batch_Tx8192,
                                   const BatchedLayerStepFn& step_fn,
                                   std::string& err) const;

private:
    RuntimeSwitches switches_;
    AleshaV3Adapter adapter_;
};

}  // namespace strata::loop::alesha_v3
