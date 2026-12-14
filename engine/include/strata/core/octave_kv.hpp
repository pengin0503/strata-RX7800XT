// include/strata/core/octave_kv.hpp
// AMD Octave KV (`octave_k3v4`) + Protected FP16 4+64 Attention Sink / Local Window (v7.0 Axis 1 / Wave 12).
// Compresses Qwen4-35B-A3B 512K KV cache to ~2.37 GiB while strictly preserving FP16 precision on:
//   - First `sink_tokens` (default 4) BOS/attention-sink tokens,
//   - Most recent `local_window` (default 64) tokens.
// Middle tokens use asymmetric 3-bit K (8 levels) and 4-bit V (16 levels) per 32-element group.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

struct OctaveKvConfig {
    bool enabled = false;
    int k_bits = 3;
    int v_bits = 4;
    int sink_tokens = 4;     // mandatory FP16 BOS sink protection
    int local_window = 64;   // mandatory FP16 recent local window
};

inline OctaveKvConfig octave_kv_from_env() noexcept {
    OctaveKvConfig cfg;
    if (const char* v = std::getenv("STRATA_OCTAVE_KV"); v != nullptr && v[0] == '1') {
        cfg.enabled = true;
    }
    if (const char* v = std::getenv("STRATA_OCTAVE_SINK"); v != nullptr && v[0] != '\0') {
        const int s = std::atoi(v);
        if (s >= 0 && s <= 64) cfg.sink_tokens = s;
    }
    if (const char* v = std::getenv("STRATA_OCTAVE_LOCAL"); v != nullptr && v[0] != '\0') {
        const int l = std::atoi(v);
        if (l >= 0 && l <= 1024) cfg.local_window = l;
    }
    return cfg;
}

/// Returns true if token `pos` in a sequence of `seq_len` tokens MUST remain in exact FP16 (never quantized).
inline bool octave_kv_is_fp16_protected(int pos, int seq_len, const OctaveKvConfig& cfg) noexcept {
    if (pos < cfg.sink_tokens) return true;
    if (pos >= seq_len - cfg.local_window) return true;
    return false;
}

/// Asymmetric N-bit (3-bit K or 4-bit V) group quantizer for 32-element blocks (scalar reference for HIP parity).
struct OctaveGroupMeta {
    float min_val;
    float scale;
};

inline void octave_quantize_group32(const float* src, int bits, OctaveGroupMeta& meta, uint8_t* q_out) noexcept {
    if (src == nullptr || q_out == nullptr) {
        meta.min_val = 0.0f;
        meta.scale = 0.0f;
        return;
    }
    const int clamped_bits = std::max(1, std::min(8, bits));
    const int qmax = (1 << clamped_bits) - 1;
    auto sanitize = [](float v) noexcept -> float { return std::isfinite(v) ? v : 0.0f; };
    float mn = sanitize(src[0]);
    float mx = mn;
    for (int i = 1; i < 32; ++i) {
        const float v = sanitize(src[i]);
        mn = std::min(mn, v);
        mx = std::max(mx, v);
    }
    const double range = static_cast<double>(mx) - static_cast<double>(mn);
    meta.min_val = mn;
    const double scale_d = (range > 1e-12) ? (range / static_cast<double>(qmax)) : 0.0;
    const float scale_f = static_cast<float>(scale_d);
    meta.scale = (std::isfinite(scale_f) && scale_f > 0.0f) ? scale_f : 0.0f;
    const double inv_s = (meta.scale > 0.0f) ? (1.0 / static_cast<double>(meta.scale)) : 0.0;
    for (int i = 0; i < 32; ++i) {
        const double v = static_cast<double>(sanitize(src[i]));
        const double scaled = (v - static_cast<double>(mn)) * inv_s;
        int q = std::isfinite(scaled) ? static_cast<int>(std::lround(scaled)) : 0;
        q = std::max(0, std::min(qmax, q));
        q_out[i] = static_cast<uint8_t>(q);
    }
}

inline void octave_dequantize_group32(const OctaveGroupMeta& meta, const uint8_t* q_in, float* dst) noexcept {
    if (q_in == nullptr || dst == nullptr) return;
    for (int i = 0; i < 32; ++i) {
        dst[i] = meta.min_val + static_cast<float>(q_in[i]) * meta.scale;
    }
}

}  // namespace strata::core
