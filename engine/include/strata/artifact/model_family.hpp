// include/strata/artifact/model_family.hpp - which model family a GGUF holds, from its general.architecture.
//
// Strata was written for one model (Qwen3.8-Flash-Next, `qwen4exp`).  Qwen3.6-35B-A3B (`qwen35moe`) is a close
// cousin (same tokenizer, the same Gated-DeltaNet + gated-attention 3:1 layer pattern, the same head dims), so the
// reader, the geometry and the layout tables know both.  The ENGINE runs only the families `model_family_runs`
// names; a recognised family it does not run yet is refused with `model_family_not_supported`, not mis-run.
//
// No dependencies: the GGUF reader (the architecture guard) and the core geometry both include this.
#pragma once

#include <string>

namespace strata {

enum class ModelFamily {
    Unknown = 0,
    Qwen4Exp,    ///< Qwen3.8-Flash-Next and its fine-tunes / pruned variants (Swift 1.5, the Coder)
    Qwen35Moe,   ///< Qwen3.6-35B-A3B (Unsloth's MTP GGUFs): plain pre-norm residual, dense attention, nextn MTP block
    Hy4Flash,     ///< Tencent Hy4-Flash 220B-A12B (LatentMoE + Hybrid MLA/IndexPool + 4-Module Engram + 5L DFly2)
    Inkling2Loop, ///< Thinking Machines Inkling 2 Mini 26.4B-A3.4B/5.4B (24->48 Looped MoE + SITU + AttnRes + ShortConv + DSpark)
    Plamo3,       ///< Preferred Networks PLaMo 3 / PLaMo 3 Translate (0.8B/2B/8B/31B dense hybrid 7:1 SWA+Full + YaRN + QK-Norm)
};

inline ModelFamily model_family_from_arch(const std::string& arch) {
    if (arch == "qwen4exp") return ModelFamily::Qwen4Exp;
    if (arch == "qwen35moe") return ModelFamily::Qwen35Moe;
    if (arch == "hy_v4_flash") return ModelFamily::Hy4Flash;
    if (arch == "inkling2" || arch == "inkling2_loop" || arch == "inkling2_loop_text") return ModelFamily::Inkling2Loop;
    if (arch == "plamo3") return ModelFamily::Plamo3;
    return ModelFamily::Unknown;
}

/// The canonical GGUF architecture string (callers must check non-empty before appending ".").
/// Note: Inkling2Loop maps aliases ("inkling2", "inkling2_loop", "inkling2_loop_text") to "inkling2_loop".
inline const char* model_family_arch(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "qwen4exp";
    case ModelFamily::Qwen35Moe:
        return "qwen35moe";
    case ModelFamily::Hy4Flash:
        return "hy_v4_flash";
    case ModelFamily::Inkling2Loop:
        return "inkling2_loop";
    case ModelFamily::Plamo3:
        return "plamo3";
    case ModelFamily::Unknown:
        return "";
    }
    return "";
}

/// The model's name for messages.
inline const char* model_family_title(ModelFamily f) {
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return "Qwen3.8-Flash-Next";
    case ModelFamily::Qwen35Moe:
        return "Qwen3.6-35B-A3B";
    case ModelFamily::Hy4Flash:
        return "Tencent Hy4-Flash";
    case ModelFamily::Inkling2Loop:
        return "Thinking Machines Inkling 2 Mini";
    case ModelFamily::Plamo3:
        return "PLaMo 3 Translate";
    case ModelFamily::Unknown:
        return "an unknown model";
    }
    return "an unknown model";
}

/// Whether Flash-Next's engine path runs the family.  Qwen3.6 has an engine path of its own (src/qwen35), which the
/// CUDA and HIP builds of `strata` switch to at the top of main(); the Intel Arc (SYCL) build has none yet, so there
/// (and on Flash-Next's path) the family is refused with `model_family_not_supported`.
inline bool model_family_runs(ModelFamily f) { return f == ModelFamily::Qwen4Exp; }

/// The refusal for a recognised family the engine does not run (empty when it runs it).
inline std::string model_family_not_supported(ModelFamily f) {
    if (model_family_runs(f)) return {};
    switch (f) {
    case ModelFamily::Qwen4Exp:
        return {};
    case ModelFamily::Qwen35Moe:
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') runs on the NVIDIA (CUDA) and AMD (HIP) builds of Strata; this build does not run it yet (the Intel "
               "Arc / SYCL port is in development). Use a CUDA or HIP build, or a Qwen3.8-Flash-Next model file";
    case ModelFamily::Hy4Flash:
    case ModelFamily::Inkling2Loop:
    case ModelFamily::Plamo3:
        return std::string(model_family_title(f)) + " (architecture '" + model_family_arch(f) +
               "') is recognised by this build but is not supported on this engine path";
    case ModelFamily::Unknown:
        return "this is not a model family Strata knows";
    }
    return "this is not a model family Strata knows";
}

}  // namespace strata
