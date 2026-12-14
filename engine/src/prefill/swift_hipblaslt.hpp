// Host-only q4_lite policy. The existing Lt cache, not a second algorithm table,
// owns each validated descriptor. Never use a padded T as the runtime key.
#pragma once

#include "hipblaslt_tuning.hpp"

namespace strata::prefill::hipblaslt {

struct SwiftShape {
    InputType type;
    int n;
    int k;
};

// Contiguous, beta=0 Swift dense projections: GDN/QSA (QKV/Z/O), shared & routed
// MoE (gate+up 1024x2048, down 2048x512), indexer, PLE and HC. Distinguish FP16
// native dequant from BF16 weights.
inline constexpr SwiftShape swift_shapes[] = {
    {InputType::f16, 8192, 2048}, {InputType::f16, 4096, 2048}, {InputType::f16, 2048, 4096},
    {InputType::f16, 2048, 8192}, {InputType::f16, 1024, 2048}, {InputType::f16, 512, 2048},
    {InputType::f16, 2048, 512},  {InputType::f16, 2048, 2048},
    {InputType::bf16, 8192, 2048}, {InputType::bf16, 4096, 2048}, {InputType::bf16, 2048, 4096}, {InputType::bf16, 2048, 8192},
    {InputType::bf16, 1024, 2048}, {InputType::bf16, 512, 2048},  {InputType::bf16, 2048, 512},
    {InputType::bf16, 2048, 2048}, {InputType::bf16, 8192, 256},  {InputType::bf16, 256, 8192},
    {InputType::bf16, 256, 2048},  {InputType::f16, 256, 2048},   {InputType::bf16, 128, 2048}
};

inline constexpr bool is_swift_shape(InputType type, int n, int k) {
    for (const auto& s : swift_shapes) {
        if (s.type == type && s.n == n && s.k == k) return true;
    }
    return false;
}

struct SwiftWarm {
    bool enabled = false;
    bool probe = false;
    // Bound speculative rows even for a long-lived server receiving arbitrary
    // prompt lengths. Repeated 16K/32K chunks of 16K-192K prompts already reuse
    // the ordinary exact-key cache; spare slots cover irregular tail widths.
    static constexpr int kMaxWarmLengths = 8;
    int lengths[kMaxWarmLengths]{};
    int n_lengths = 0;

    void configure(const std::string& arch, int version, const TuningTable& table, const char* warm, const char* report) {
        enabled = false;
        probe = false;
        const bool version_ok =
            (table.version() == version) ||
            (table.format_version() == 2 && v2_version_compatible(table.version(), version));
        if (!is_gfx1101_arch(arch) || !is_gfx1101_arch(table.arch()) || !version_ok) return;
        enabled = warm && warm[0] == '1' && !warm[1];
        probe = report && report[0] == '1' && !report[1];
    }

    template<typename Resolve>
    void prepare(const TuningTable& table, int64_t tokens, Resolve resolve) {
        if (!enabled || tokens <= 0 || tokens > 32768 || n_lengths >= kMaxWarmLengths) return;
        const int t = static_cast<int>(tokens);
        for (int i = 0; i < n_lengths; ++i) {
            if (lengths[i] == t) return;
        }
        lengths[n_lengths++] = t;
        for (const auto& s : swift_shapes) {
            // Match the same calibrated bucket as live dispatch. Always ask
            // matmulIsAlgoSupported about the actual T, not the bucket size.
            if (table.closest(s.type, s.n, s.k, s.n, t)) resolve(s, t);
        }
    }
};

} // namespace strata::prefill::hipblaslt
