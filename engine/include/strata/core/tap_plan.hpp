#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace strata::core::tap_plan {

enum class Style : int {
    Output = 0,      // Mean of hc streams after layer r's FFN write (Flash-Next default)
    BlockInput = 1,  // Mixed hidden state entering layer (r + 1)'s attention/GDN half (Qwen4 DFlash2)
};

inline bool parse_style(std::string_view s, Style& out) {
    if (s == "output") {
        out = Style::Output;
        return true;
    }
    if (s == "block-input" || s == "block_input") {
        out = Style::BlockInput;
        return true;
    }
    return false;
}

inline const char* style_name(Style s) {
    return s == Style::BlockInput ? "block-input" : "output";
}

inline int layer_of(int requested, Style s) {
    if (s == Style::BlockInput) {
        return requested < (std::numeric_limits<int>::max)() ? (requested + 1) : requested;
    }
    return requested;
}

inline bool valid_requested(int requested, Style, int n_layers) {
    // Both modes need a following execution layer; check before adding one.
    return n_layers > 1 && requested >= 0 && requested < n_layers - 1;
}

// Returns the local execution layer indices owned by stage [lb, le) (le < 0 means unbounded).
inline std::vector<int> stage_layers(const std::vector<int>& requested, Style s, int lb, int le, int n_layers) {
    std::vector<int> out;
    out.reserve(requested.size());
    for (int r : requested) {
        if (!valid_requested(r, s, n_layers)) continue;
        const int l = layer_of(r, s);
        if (l >= lb && (le < 0 || l < le)) out.push_back(l);
    }
    return out;
}

// A stage stores taps in request order, but its global destination slots need
// not be contiguous (and BlockInput moves a boundary tap to the next stage).
struct Run { std::size_t src, dst, count; };

inline std::vector<Run> gather_runs(const std::vector<int>& requested, Style style,
                                    int lb, int le, int n_layers) {
    std::vector<Run> out;
    std::size_t src = 0, dst = 0;
    for (int r : requested) {
        if (!valid_requested(r, style, n_layers)) continue;
        const int l = layer_of(r, style);
        if (l >= lb && (le < 0 || l < le)) {
            if (!out.empty() && out.back().dst + out.back().count == dst) ++out.back().count;
            else out.push_back({src, dst, 1});
            ++src;
        }
        ++dst;
    }
    return out;
}

inline bool rows_fit(std::size_t rows, std::size_t taps, std::size_t hidden) noexcept {
    // All copy offsets are finally converted to float pointers and bytes.
    constexpr auto max = (std::numeric_limits<std::ptrdiff_t>::max)() / sizeof(float);
    return hidden != 0 && taps != 0 && taps <= max / hidden && rows <= max / (hidden * taps);
}

// Offset into the concatenated tap vector for stage [lb, le).
inline std::size_t slot0(const std::vector<int>& requested, Style s, int lb, int n_layers) {
    std::size_t n = 0;
    for (int r : requested) {
        if (!valid_requested(r, s, n_layers)) continue;
        if (layer_of(r, s) < lb) ++n;
    }
    return n;
}

inline std::size_t total(const std::vector<int>& requested, Style s, int n_layers) {
    std::size_t n = 0;
    for (int r : requested) {
        if (valid_requested(r, s, n_layers)) ++n;
    }
    return n;
}

// CLI > explicit pack metadata > model-family convention. An unsupported
// explicit style or incomplete tap set is an admission failure, not a fallback.
inline std::optional<Style> resolve_default(std::string_view cli_style,
    std::string_view pack_style, std::string_view pack_source,
    int n_embd, int n_layers, const std::vector<int>& requested) {
    Style style = Style::Output;
    const auto explicit_style = cli_style.empty() ? pack_style : cli_style;
    if (!explicit_style.empty()) {
        if (!parse_style(explicit_style, style)) return std::nullopt;
    } else {
        std::string source(pack_source);
        for (char& ch : source) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
        if ((n_embd == 2048 && n_layers == 40) || source.find("qwen4") != std::string::npos ||
            source.find("radixark") != std::string::npos) style = Style::BlockInput;
    }
    if (requested.empty() || total(requested, style, n_layers) != requested.size()) return std::nullopt;
    for (std::size_t i = 0; i < requested.size(); ++i) {
        for (std::size_t j = i + 1; j < requested.size(); ++j) {
            if (requested[i] == requested[j]) return std::nullopt;
        }
    }
    return style;
}

}  // namespace strata::core::tap_plan
