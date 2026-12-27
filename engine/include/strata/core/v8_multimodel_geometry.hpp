#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata {
namespace core {
namespace v8 {

// Opt-in runtime toggle (default OFF to preserve strict bit-exact baseline behavior)
inline bool multimodel_v8_enabled() {
    const char* env = std::getenv("STRATA_V8_MULTIMODEL");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

// Target hardware constants for RX 7800 XT (gfx1101) + Ryzen 7 9700X + 32 GB DDR5 on Win11
struct Rx7800XtHardwareLimits {
    static constexpr double kWddmBudgetGib      = 15.046875;  // 15,408 MiB
    static constexpr double kSafeHipCapGib      = 14.50;      // Avoid WDDM shared-mem eviction
    static constexpr double kPartialPinCapGib   = 13.42;      // STRATA_PARTIAL_PIN_GIB
    static constexpr double kUsableRamGib       = 25.50;      // 31.19 GiB usable minus Win11
    static constexpr double kPeakVramBwGbs      = 624.0;      // GDDR6 256-bit
    static constexpr double kEffectiveVramBwGbs = 510.0;      // ~82% sustained
    static constexpr double kPcie4x16BwGbs      = 24.5;       // Async DMA swap rate
    static constexpr int    kComputeUnits       = 60;         // 30 WGP / 60 CU
    static constexpr int    kWaveSize           = 32;         // RDNA 3 Wave32
    static constexpr int    kLdsBytesPerWgp     = 65536;      // 64 KB LDS
    static constexpr int    kInfinityCacheMb    = 64;         // 64 MB MALL
    static constexpr bool   kHasNativeFp8Wmma   = false;      // RDNA 3 lacks native FP8 WMMA
    static constexpr int    kMaxSafeHwQueues    = 2;          // NEVER 6 (TheRock #9306)
};

enum class ModelProfileId : uint8_t {
    QWEN4_4B = 0,
    QWEN4_9B_SURGERY = 1,
    QWEN4_27B_DENSE = 2,
    QWEN4_35B_A3B = 3,
    QWEN4_FLASH_NEXT_125B = 4,
    GEMMA4_E4B = 5,
    GEMMA4_12B_UNIFIED = 6,
    GEMMA4_26B_A4B = 7,
    GEMMA4_31B_DENSE = 8,
    PLAMO3_TRANSLATE_0P8B = 9,
    PLAMO3_TRANSLATE_2B = 10,
    PLAMO3_TRANSLATE_8B = 11,
    PLAMO3_TRANSLATE_31B = 12,
};

enum class LayerAttnKind : uint8_t {
    GDN_LINEAR = 0,       // Gated DeltaNet recurrent state (O(1) memory)
    QSA_SPARSE = 1,       // Qwen Sparse Attention (MQA indexer, 2048-tok budget)
    FULL_GLOBAL = 2,      // Standard Global Full Attention
    SLIDING_WINDOW = 3,   // Local Sliding Window Attention (512 or 1024)
};

enum class KvQuantFormat : uint8_t {
    FP16 = 0,
    Q8_0 = 1,
    K8V4 = 2,
    INT4_Q4_0 = 3,
    OCTAVE_K3V4 = 4,
    OCTAVE_K3V3 = 5,
    OCTAVE_K3V3_COMPACT = 6,
};

// Bytes per (token * kv_head) at head_dim = 256 (scales linearly with head_dim / 256)
inline double kv_bytes_per_tok_head_d256(KvQuantFormat fmt) {
    switch (fmt) {
        case KvQuantFormat::FP16:                return 1024.0;
        case KvQuantFormat::Q8_0:                return 544.0;
        case KvQuantFormat::K8V4:                return 416.0;
        case KvQuantFormat::INT4_Q4_0:           return 288.0;
        case KvQuantFormat::OCTAVE_K3V4:         return 248.0;
        case KvQuantFormat::OCTAVE_K3V3:         return 216.0;
        case KvQuantFormat::OCTAVE_K3V3_COMPACT: return 196.0;
    }
    return 1024.0;
}

// 1. Per-Layer Attention & KV Descriptor (handles Qwen4 GDN+QSA AND Gemma 4/5 SWA+Global+K=V)
struct LayerKVSpec {
    LayerAttnKind kind = LayerAttnKind::FULL_GLOBAL;
    int32_t sliding_window = 0;         // 0 = full/global; 512 or 1024 for SWA
    int32_t head_dim = 256;             // 256 local/QSA, 512 Gemma4 global
    int32_t n_kv_heads = 2;             // Asymmetric local vs global supported
    bool    k_eq_v = false;             // Gemma 4 global K=V halves KV storage
    int32_t kv_source_layer = -1;       // >= 0 means cross-layer KV sharing (0 new bytes)
    float   rope_base = 1000000.0f;
    float   rope_partial_factor = 0.25f; // 64/256 p-RoPE (Qwen4 & Gemma 4 global)
    int32_t qsa_budget_tokens = 0;      // 2048 for Qwen4 QSA

    double bytes_per_token(KvQuantFormat fmt) const {
        if (kind == LayerAttnKind::GDN_LINEAR || kv_source_layer >= 0 || head_dim <= 0 || n_kv_heads <= 0) {
            return 0.0;
        }
        double base = kv_bytes_per_tok_head_d256(fmt) * (static_cast<double>(head_dim) / 256.0);
        double total = base * static_cast<double>(n_kv_heads);
        if (k_eq_v) {
            total *= 0.5;
        }
        return total;
    }

    double kv_bytes_for_context(int64_t ctx_tokens, KvQuantFormat fmt) const {
        if (kind == LayerAttnKind::GDN_LINEAR || kv_source_layer >= 0 || ctx_tokens <= 0) {
            return 0.0;
        }
        int64_t effective_tokens = ctx_tokens;
        if (kind == LayerAttnKind::SLIDING_WINDOW && sliding_window > 0) {
            effective_tokens = (std::min<int64_t>)(ctx_tokens, sliding_window);
        }
        return static_cast<double>(effective_tokens) * bytes_per_token(fmt);
    }
};

// 2. Unified Static Lookup-Table Tier (Qwen4 N-gram PLE & Gemma 4/5 PLE in RAM, 0 B SSD I/O)
struct StaticLookupTierSpec {
    bool     enabled = false;
    bool     is_gemma_ple = false;      // false = Qwen4 N-gram L2 PLE; true = Gemma4 per-layer PLE
    uint64_t param_count_millions = 0;  // 20500 for Qwen4-35B-A3B, 51200 for Flash-Next, 2820 for E4B
    double   bits_per_param = 4.0;      // 4.0 (Q4) or 2.10 (NGQ2 CP/Trellis) or >= 5.0 (Gemma4 PLE floor)
    int32_t  min_safe_bits = 2;         // 2 for Qwen4 NGQ2, 5 for Gemma4 PLE (Issue #22243)

    double ram_gib() const {
        if (!enabled || param_count_millions == 0) return 0.0;
        const double min_b = static_cast<double>((std::max)(0, min_safe_bits));
        const double safe_bits = std::isfinite(bits_per_param) ? bits_per_param : min_b;
        double eff_bits = (std::max)(safe_bits, min_b);
        double bytes = static_cast<double>(param_count_millions) * 1e6 * (eff_bits / 8.0);
        return bytes / (1024.0 * 1024.0 * 1024.0);
    }
};

// 3. Heterogeneous Block FFN & MoE Residency Descriptor (Dense n_expert=0 + Double-Wide + MoE)
struct BlockFFNSpec {
    int32_t hidden_dim = 2048;
    int32_t intermediate_size = 512;
    int32_t shared_intermediate_size = 512;
    int32_t n_expert = 0;               // 0 for Dense (4B/9B/27B/31B/12B), 128/256/512 for MoE
    int32_t top_k = 0;                  // 0 for Dense, 8 or 10 for MoE
    int32_t ssm_v_heads = 0;            // 32 or 48 for GDN models
    bool    use_double_wide_mlp = false; // Gemma 4 E2B / MatFormer

    // Safe split-K buffer slot count (Strata #4843: avoids n_expert == 0 division/undersize bug)
    int32_t safe_split_k_slots() const {
        const int64_t exp_plus = static_cast<int64_t>(n_expert) + 1;
        const int64_t best = (std::max)(exp_plus, (std::max)(static_cast<int64_t>(ssm_v_heads), int64_t{1}));
        const int64_t hi = static_cast<int64_t>((std::numeric_limits<int32_t>::max)());
        return static_cast<int32_t>((std::min)(best, hi));
    }

    bool is_dense() const { return n_expert == 0; }

    int32_t effective_ffn_width(bool is_shared_kv_layer) const {
        if (use_double_wide_mlp && is_shared_kv_layer) {
            const int64_t doubled = static_cast<int64_t>(intermediate_size) * 2;
            const int64_t hi = static_cast<int64_t>((std::numeric_limits<int32_t>::max)());
            const int64_t lo = static_cast<int64_t>((std::numeric_limits<int32_t>::min)());
            return static_cast<int32_t>((std::min)(hi, (std::max)(lo, doubled)));
        }
        return intermediate_size;
    }
};

// 4. Post-LM-Head Logit Soft-Capping & Norm Contract (Gemma 4/5 dKLD=0 parity)
struct OutputLogitOp {
    float final_logit_softcapping = 0.0f;  // 0.0f = disabled (Qwen4); 30.0f = Gemma 4/5
    bool  qkv_rmsnorm_unit_scale = false;  // true for Gemma 4/5 (attn_scale = 1.0)

    void apply_inplace(float* logits, size_t n) const {
        if (!std::isfinite(final_logit_softcapping) || final_logit_softcapping <= 0.0f || logits == nullptr || n == 0) {
            return;
        }
        const float cap = final_logit_softcapping;
        const float inv_cap = 1.0f / cap;
        for (size_t i = 0; i < n; ++i) {
            logits[i] = cap * std::tanh(logits[i] * inv_cap);
        }
    }
};

// 5. Dense Wave32 Split-K & GQA Token-Folding Kernel Config for gfx1101
struct Gfx1101KernelPlan {
    bool    use_wave32_split_k = true;
    int32_t lds_pad_elements = 2;          // LDS pad-2 avoids RDNA 3 bank conflicts (+0.7-10.8%)
    bool    enforce_vec_inline_fa = true;  // Prevents TILE FA FP16 dequant OOM on quantized KV
    bool    forbid_rocwmma_fattn = true;   // Avoids -41% RDNA 3 long-ctx regression (#24437)
    int32_t gqa_token_fold_br = 16;        // WMMA row tile Br = 16
    int32_t gqa_ratio = 6;                 // e.g., 24 Q / 4 KV = 6 on Qwen4-27B

    // #30190: gqa_tok = max(1, Br / gqa_ratio) packs verify tokens + GQA heads into 16x16 WMMA
    int32_t folded_verify_tokens_per_tile() const {
        if (gqa_ratio <= 0) return 1;
        return (std::max)(1, gqa_token_fold_br / gqa_ratio);
    }

    // Reject FP8 weight quant on gfx1101 (no native FP8 WMMA -> Q8_0 strictly faster)
    static bool is_quant_recommended_on_gfx1101(const char* quant_name) {
        if (quant_name == nullptr) return true;
        if (std::strstr(quant_name, "FP8") != nullptr || std::strstr(quant_name, "fp8") != nullptr) {
            return Rx7800XtHardwareLimits::kHasNativeFp8Wmma;
        }
        return true;
    }
};

// 6. Full Multi-Model Profile & Zero-SSD Budget Estimator
struct MultiModelProfile {
    ModelProfileId       id;
    const char*          name;
    const char*          gguf_arch_key;
    int32_t              n_layers;
    int32_t              n_gdn_layers;
    int32_t              n_global_or_qsa_layers;
    int32_t              n_swa_layers;
    int32_t              n_kv_shared_layers;
    int64_t              native_context;
    double               gdn_state_gib;         // Fixed O(1) FP32 recurrent state
    double               runtime_scratch_gib;
    LayerKVSpec          global_kv;
    LayerKVSpec          local_swa_kv;
    BlockFFNSpec         ffn;
    StaticLookupTierSpec ple;
    OutputLogitOp        logit_op;
    bool                 has_mtp;

    double total_kv_gib(int64_t ctx_tokens, KvQuantFormat fmt) const {
        const int64_t active_global = (std::max)(int64_t{0}, static_cast<int64_t>(n_global_or_qsa_layers));
        const int64_t shared_clamped = (std::max)(int64_t{0}, static_cast<int64_t>(n_kv_shared_layers));
        const int64_t active_swa = (std::max)(int64_t{0}, static_cast<int64_t>(n_swa_layers) - shared_clamped);
        double bytes = static_cast<double>(active_global) * global_kv.kv_bytes_for_context(ctx_tokens, fmt)
                     + static_cast<double>(active_swa) * local_swa_kv.kv_bytes_for_context(ctx_tokens, fmt);
        return bytes / (1024.0 * 1024.0 * 1024.0);
    }

    // Estimate <1s VMM RAM-cached model switch DMA time over PCIe 4.0 x16
    static double estimate_vmm_swap_seconds(double resident_vram_gib) {
        if (!std::isfinite(resident_vram_gib) || resident_vram_gib <= 0.0) return 0.0;
        const double bytes_gb = resident_vram_gib * 1.073741824;
        return bytes_gb / Rx7800XtHardwareLimits::kPcie4x16BwGbs;
    }
};

inline MultiModelProfile get_model_profile(ModelProfileId id) {
    MultiModelProfile p{};
    p.id = id;
    p.has_mtp = true;
    p.runtime_scratch_gib = 0.70;

    switch (id) {
        case ModelProfileId::QWEN4_4B:
            p.name = "Qwen4-4B (3.5-4B proxy)";
            p.gguf_arch_key = "qwen4exp";
            p.n_layers = 32;
            p.n_gdn_layers = 24;
            p.n_global_or_qsa_layers = 8;
            p.n_swa_layers = 0;
            p.n_kv_shared_layers = 0;
            p.native_context = 262144;
            p.gdn_state_gib = 0.051;  // ~52 MiB
            p.global_kv = {LayerAttnKind::QSA_SPARSE, 0, 256, 4, false, -1, 1000000.0f, 0.25f, 2048};
            p.ffn = {2560, 9216, 9216, 0, 0, 32, false};
            p.ple = {false, false, 0, 0.0, 2};
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::QWEN4_9B_SURGERY:
            p.name = "Qwen4-9B (3.5-9B / Surgery proxy)";
            p.gguf_arch_key = "qwen4exp";
            p.n_layers = 32;
            p.n_gdn_layers = 24;
            p.n_global_or_qsa_layers = 8;
            p.n_swa_layers = 0;
            p.n_kv_shared_layers = 0;
            p.native_context = 262144;
            p.gdn_state_gib = 0.051;
            p.global_kv = {LayerAttnKind::QSA_SPARSE, 0, 256, 4, false, -1, 1000000.0f, 0.25f, 2048};
            p.ffn = {4096, 12288, 12288, 0, 0, 32, false};
            p.ple = {false, false, 0, 0.0, 2};
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::QWEN4_27B_DENSE:
            p.name = "Qwen4-27B Dense";
            p.gguf_arch_key = "qwen4exp";
            p.n_layers = 64;
            p.n_gdn_layers = 48;
            p.n_global_or_qsa_layers = 16;
            p.n_swa_layers = 0;
            p.n_kv_shared_layers = 0;
            p.native_context = 262144;
            p.gdn_state_gib = 0.146;  // 149.62 MiB
            p.global_kv = {LayerAttnKind::QSA_SPARSE, 0, 256, 4, false, -1, 1000000.0f, 0.25f, 2048};
            p.ffn = {5120, 14336, 14336, 0, 0, 48, false};
            p.ple = {false, false, 0, 0.0, 2};
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::QWEN4_35B_A3B:
            p.name = "Qwen4-35B-A3B MoE";
            p.gguf_arch_key = "qwen4exp";
            p.n_layers = 40;
            p.n_gdn_layers = 30;
            p.n_global_or_qsa_layers = 10;
            p.n_swa_layers = 0;
            p.n_kv_shared_layers = 0;
            p.native_context = 1048576;
            p.gdn_state_gib = 0.065;
            p.global_kv = {LayerAttnKind::QSA_SPARSE, 0, 256, 2, false, -1, 1000000.0f, 0.25f, 2048};
            p.ffn = {2048, 512, 512, 256, 8, 32, false};
            p.ple = {true, false, 20500, 4.0, 2};
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::QWEN4_FLASH_NEXT_125B:
            p.name = "Qwen4-Flash / 3.8-Flash-Next 125B MoE";
            p.gguf_arch_key = "qwen4exp";
            p.n_layers = 48;
            p.n_gdn_layers = 36;
            p.n_global_or_qsa_layers = 12;
            p.n_swa_layers = 0;
            p.n_kv_shared_layers = 0;
            p.native_context = 1048576;
            p.gdn_state_gib = 0.120;
            p.global_kv = {LayerAttnKind::QSA_SPARSE, 0, 256, 2, false, -1, 1000000.0f, 0.25f, 2048};
            p.ffn = {2560, 640, 640, 512, 10, 48, false};
            p.ple = {true, false, 51200, 2.10, 2};  // NGQ2 2-bit CP/Trellis required for 32 GB RAM
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::GEMMA4_E4B:
            p.name = "Gemma 4 E4B (PLE)";
            p.gguf_arch_key = "gemma4";
            p.n_layers = 42;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 7;
            p.n_swa_layers = 35;
            p.n_kv_shared_layers = 18;
            p.native_context = 131072;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 512, 2, false, -1, 1000000.0f, 0.25f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 512, 256, 4, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {2560, 10240, 10240, 0, 0, 0, false};
            p.ple = {true, true, 2820, 5.0, 5};
            p.logit_op = {30.0f, true};
            break;

        case ModelProfileId::GEMMA4_12B_UNIFIED:
            p.name = "Gemma 4 12B Unified";
            p.gguf_arch_key = "gemma4";
            p.n_layers = 48;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 8;
            p.n_swa_layers = 40;
            p.n_kv_shared_layers = 0;
            p.native_context = 262144;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 512, 1, true, -1, 1000000.0f, 0.25f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 1024, 256, 8, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {3840, 15360, 15360, 0, 0, 0, false};
            p.ple = {false, true, 0, 0.0, 5};
            p.logit_op = {30.0f, true};
            break;

        case ModelProfileId::GEMMA4_26B_A4B:
            p.name = "Gemma 4 26B-A4B MoE";
            p.gguf_arch_key = "gemma4";
            p.n_layers = 30;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 5;
            p.n_swa_layers = 25;
            p.n_kv_shared_layers = 0;
            p.native_context = 262144;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 512, 2, true, -1, 1000000.0f, 0.25f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 1024, 256, 8, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {3072, 1024, 1024, 128, 8, 0, false};
            p.ple = {false, true, 0, 0.0, 5};
            p.logit_op = {30.0f, true};
            break;

        case ModelProfileId::GEMMA4_31B_DENSE:
            p.name = "Gemma 4 31B Dense";
            p.gguf_arch_key = "gemma4";
            p.n_layers = 60;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 10;
            p.n_swa_layers = 50;
            p.n_kv_shared_layers = 0;
            p.native_context = 262144;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 512, 4, true, -1, 1000000.0f, 0.25f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 1024, 256, 16, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {5376, 21504, 21504, 0, 0, 0, false};
            p.ple = {false, true, 0, 0.0, 5};
            p.logit_op = {30.0f, true};
            break;

        case ModelProfileId::PLAMO3_TRANSLATE_0P8B:
            p.name = "PLaMo 3 Translate 0.8B";
            p.gguf_arch_key = "plamo3";
            p.n_layers = 16;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 2;
            p.n_swa_layers = 14;
            p.n_kv_shared_layers = 0;
            p.native_context = 32768;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 128, 1, false, -1, 1000000.0f, 1.0f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 2048, 128, 1, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {1536, 6144, 6144, 0, 0, 0, false};
            p.ple = {false, false, 0, 0.0, 0};
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::PLAMO3_TRANSLATE_2B:
            p.name = "PLaMo 3 Translate 2B";
            p.gguf_arch_key = "plamo3";
            p.n_layers = 24;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 3;
            p.n_swa_layers = 21;
            p.n_kv_shared_layers = 0;
            p.native_context = 32768;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 128, 4, false, -1, 1000000.0f, 1.0f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 2048, 128, 4, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {2560, 10240, 10240, 0, 0, 0, false};
            p.ple = {false, false, 0, 0.0, 0};
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::PLAMO3_TRANSLATE_8B:
            p.name = "PLaMo 3 Translate 8B";
            p.gguf_arch_key = "plamo3";
            p.n_layers = 32;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 4;
            p.n_swa_layers = 28;
            p.n_kv_shared_layers = 0;
            p.native_context = 32768;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 128, 4, false, -1, 1000000.0f, 1.0f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 2048, 128, 4, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {4096, 16384, 16384, 0, 0, 0, false};
            p.ple = {false, false, 0, 0.0, 0};
            p.logit_op = {0.0f, false};
            break;

        case ModelProfileId::PLAMO3_TRANSLATE_31B:
            p.name = "PLaMo 3 Translate 31B";
            p.gguf_arch_key = "plamo3";
            p.n_layers = 64;
            p.n_gdn_layers = 0;
            p.n_global_or_qsa_layers = 8;
            p.n_swa_layers = 56;
            p.n_kv_shared_layers = 0;
            p.native_context = 32768;
            p.gdn_state_gib = 0.0;
            p.global_kv = {LayerAttnKind::FULL_GLOBAL, 0, 128, 8, false, -1, 1000000.0f, 1.0f, 0};
            p.local_swa_kv = {LayerAttnKind::SLIDING_WINDOW, 2048, 128, 8, false, -1, 10000.0f, 1.0f, 0};
            p.ffn = {5120, 25600, 25600, 0, 0, 0, false};
            p.ple = {false, false, 0, 0.0, 0};
            p.logit_op = {0.0f, false};
            break;
        default:
            p.name = "unknown";
            p.gguf_arch_key = "";
            break;
    }
    return p;
}

}  // namespace v8
}  // namespace core
}  // namespace strata
