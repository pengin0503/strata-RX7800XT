#pragma once
#ifndef STRATA_CORE_JA_SOFT_GUARD_HPP
#define STRATA_CORE_JA_SOFT_GUARD_HPP
// Code-block-exempt Japanese soft logit_bias guard (default OFF, Delta-KLD = 0.0).

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace strata::core {

constexpr float kDefaultJaSoftPenalty = -3.5f;
constexpr float kMinAllowedSoftPenalty = -50.0f;  // Never hard-ban (-100 / -inf)

inline bool ja_soft_guard_enabled(const char* env_override = nullptr) noexcept {
    if (env_override != nullptr) return env_override[0] == '1' && env_override[1] == '\0';
    return env_flag_enabled("STRATA_JA_SOFT_GUARD");
}

inline float sanitize_soft_penalty(float value) noexcept {
    if (!std::isfinite(value) || value > 0.0f || value <= -100.0f) return kDefaultJaSoftPenalty;
    return value < kMinAllowedSoftPenalty ? kMinAllowedSoftPenalty : value;
}

inline float ja_soft_guard_penalty(const char* env_override = nullptr) noexcept {
    if (env_override == nullptr) {
        return sanitize_soft_penalty(
            static_cast<float>(env_double("STRATA_JA_SOFT_PENALTY", kDefaultJaSoftPenalty)));
    }
    if (*env_override == '\0') return kDefaultJaSoftPenalty;
    errno = 0;
    char* end = nullptr;
    const float parsed = std::strtof(env_override, &end);
    if (errno != 0 || end == env_override || *end != '\0') {
        return kDefaultJaSoftPenalty;
    }
    return sanitize_soft_penalty(parsed);
}

struct JaSoftGuardConfig {
    bool enabled = false;
    float penalty = kDefaultJaSoftPenalty;
    bool exempt_code_fences = true;
    bool exempt_inline_code = true;
    bool penalize_simplified_han = true;
    bool penalize_hangul = true;
    bool penalize_cyrillic = true;
};

inline JaSoftGuardConfig ja_soft_guard_config_from_env(
    const char* enabled_override = nullptr,
    const char* penalty_override = nullptr) noexcept {
    JaSoftGuardConfig cfg;
    cfg.enabled = ja_soft_guard_enabled(enabled_override);
    cfg.penalty = ja_soft_guard_penalty(penalty_override);
    return cfg;
}

// -----------------------------------------------------------------------------
// UTF-8 decoding (single-buffer & streaming across multi-byte token boundaries)
// -----------------------------------------------------------------------------
namespace detail {

inline uint32_t decode_utf8_multibyte(const uint8_t* b, uint8_t len) noexcept {
    if (len == 2) {
        const uint32_t v = (static_cast<uint32_t>(b[0] & 0x1Fu) << 6) | static_cast<uint32_t>(b[1] & 0x3Fu);
        return v >= 0x80u ? v : 0xFFFDu;
    }
    if (len == 3) {
        const uint32_t v = (static_cast<uint32_t>(b[0] & 0x0Fu) << 12) |
                           (static_cast<uint32_t>(b[1] & 0x3Fu) << 6) | static_cast<uint32_t>(b[2] & 0x3Fu);
        return (v >= 0x800u && (v < 0xD800u || v > 0xDFFFu)) ? v : 0xFFFDu;
    }
    if (len == 4) {
        const uint32_t v = (static_cast<uint32_t>(b[0] & 0x07u) << 18) |
                           (static_cast<uint32_t>(b[1] & 0x3Fu) << 12) |
                           (static_cast<uint32_t>(b[2] & 0x3Fu) << 6) | static_cast<uint32_t>(b[3] & 0x3Fu);
        return (v >= 0x10000u && v <= 0x10FFFFu) ? v : 0xFFFDu;
    }
    return 0xFFFDu;
}

}  // namespace detail

inline bool decode_utf8_next(const char* data, size_t size, size_t& pos, uint32_t& cp) noexcept {
    if (data == nullptr || pos >= size) return false;
    const auto* bytes = reinterpret_cast<const uint8_t*>(data);
    const uint8_t b0 = bytes[pos];
    if (b0 < 0x80u) {
        cp = b0;
        ++pos;
        return true;
    }
    uint8_t need = 0;
    if ((b0 & 0xE0u) == 0xC0u) need = 2;
    else if ((b0 & 0xF0u) == 0xE0u) need = 3;
    else if ((b0 & 0xF8u) == 0xF0u) need = 4;

    if (need > 0 && pos + need <= size) {
        bool ok = true;
        for (uint8_t k = 1; k < need; ++k) {
            if ((bytes[pos + k] & 0xC0u) != 0x80u) { ok = false; break; }
        }
        if (ok) {
            const uint32_t v = detail::decode_utf8_multibyte(bytes + pos, need);
            if (v != 0xFFFDu) {
                cp = v;
                pos += need;
                return true;
            }
        }
    }
    cp = 0xFFFDu;
    ++pos;
    return true;
}

class Utf8StreamDecoder {
public:
    void reset() noexcept { len_ = expected_ = 0; }
    bool has_pending() const noexcept { return len_ > 0; }
    uint8_t pending_bytes() const noexcept { return len_; }

    template <typename Callback>
    void feed(const char* data, size_t size, Callback&& on_codepoint) noexcept {
        if (data == nullptr || size == 0) return;
        const auto* bytes = reinterpret_cast<const uint8_t*>(data);
        size_t i = 0;
        while (i < size) {
            const uint8_t b = bytes[i];
            if (len_ == 0) {
                if (b < 0x80u) {
                    on_codepoint(static_cast<uint32_t>(b));
                } else if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) {
                    buf_[0] = b; len_ = 1; expected_ = 2;
                } else if ((b & 0xF0u) == 0xE0u) {
                    buf_[0] = b; len_ = 1; expected_ = 3;
                } else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) {
                    buf_[0] = b; len_ = 1; expected_ = 4;
                } else {
                    on_codepoint(0xFFFDu);
                }
                ++i;
            } else if ((b & 0xC0u) == 0x80u) {
                buf_[len_++] = b;
                if (len_ == expected_) {
                    const uint32_t cp = detail::decode_utf8_multibyte(buf_, expected_);
                    len_ = expected_ = 0;
                    on_codepoint(cp);
                }
                ++i;
            } else {
                len_ = expected_ = 0;
                on_codepoint(0xFFFDu);
            }
        }
    }

    size_t count_codepoints(const char* data, size_t size) noexcept {
        if (data == nullptr || size == 0) return 0;
        const auto* bytes = reinterpret_cast<const uint8_t*>(data);
        size_t count = 0;
        size_t i = 0;
        while (i < size) {
            if (len_ == 0) {
                while (i < size) {
                    const uint8_t b = bytes[i];
                    if (b < 0x80u) {
                        ++count;
                        ++i;
                    } else if ((b & 0xF0u) == 0xE0u && i + 2 < size &&
                               (bytes[i + 1] & 0xC0u) == 0x80u &&
                               (bytes[i + 2] & 0xC0u) == 0x80u) {
                        ++count;
                        i += 3;
                    } else {
                        break;
                    }
                }
                if (i >= size) break;
                const uint8_t b = bytes[i++];
                if ((b & 0xE0u) == 0xC0u && b >= 0xC2u) {
                    buf_[0] = b; len_ = 1; expected_ = 2;
                } else if ((b & 0xF0u) == 0xE0u) {
                    buf_[0] = b; len_ = 1; expected_ = 3;
                } else if ((b & 0xF8u) == 0xF0u && b <= 0xF4u) {
                    buf_[0] = b; len_ = 1; expected_ = 4;
                } else {
                    ++count;
                }
            } else if ((bytes[i] & 0xC0u) == 0x80u) {
                buf_[len_++] = bytes[i++];
                if (len_ == expected_) {
                    len_ = expected_ = 0;
                    ++count;
                }
            } else {
                len_ = expected_ = 0;
                ++count;
            }
        }
        return count;
    }

private:
    uint8_t buf_[4] = {0, 0, 0, 0};
    uint8_t len_ = 0;
    uint8_t expected_ = 0;
};

// -----------------------------------------------------------------------------
// Unicode Codepoint Script Classification (Zero JIS X 0208 / 0213 / CP932 overlap)
// -----------------------------------------------------------------------------
enum ScriptMask : uint8_t {
    kScriptNone          = 0u,
    kScriptSimplifiedHan = 1u << 0,
    kScriptHangul        = 1u << 1,
    kScriptCyrillic      = 1u << 2,
};

inline bool is_hiragana(uint32_t cp) noexcept { return cp >= 0x3040u && cp <= 0x309Fu; }

inline bool is_katakana(uint32_t cp) noexcept {
    return (cp >= 0x30A0u && cp <= 0x30FFu) || (cp >= 0x31F0u && cp <= 0x31FFu) ||
           (cp >= 0xFF65u && cp <= 0xFF9Fu);
}

inline bool is_hangul(uint32_t cp) noexcept {
    return (cp >= 0xAC00u && cp <= 0xD7A3u) || (cp >= 0x1100u && cp <= 0x11FFu) ||
           (cp >= 0x3130u && cp <= 0x318Fu) || (cp >= 0xA960u && cp <= 0xA97Fu) ||
           (cp >= 0xD7B0u && cp <= 0xD7FFu);
}

inline bool is_cyrillic(uint32_t cp) noexcept {
    return (cp >= 0x0400u && cp <= 0x052Fu) || (cp >= 0x2DE0u && cp <= 0x2DFFu) ||
           (cp >= 0xA640u && cp <= 0xA69Fu) || (cp >= 0x1C80u && cp <= 0x1C8Fu);
}

// 14 contiguous Simplified-Chinese-only radical ranges (1,039 codepoints, 0 JIS overlap).
inline bool is_simplified_radical_range(uint32_t cp) noexcept {
    if (cp < 0x7E9Fu || cp > 0x9E73u) return false;
    return (cp >= 0x7E9Fu && cp <= 0x7F35u) || (cp >= 0x89C1u && cp <= 0x89CAu) ||
           (cp >= 0x8BA0u && cp <= 0x8BFFu) || (cp >= 0x8D1Du && cp <= 0x8D63u) ||
           (cp >= 0x8F66u && cp <= 0x8F9Au) || (cp >= 0x9485u && cp <= 0x9576u) ||
           (cp >= 0x95E8u && cp <= 0x961Bu) || (cp >= 0x97E6u && cp <= 0x97ECu) ||
           (cp >= 0x9875u && cp <= 0x98A7u) || (cp >= 0x98CEu && cp <= 0x98DAu) ||
           (cp >= 0x9963u && cp <= 0x998Eu) || (cp >= 0x9A6Cu && cp <= 0x9AA7u) ||
           (cp >= 0x9C7Cu && cp <= 0x9CE3u) || (cp >= 0x9E1Fu && cp <= 0x9E73u);
}

// Sorted table of 298 high-frequency Simplified-Chinese-only ideographs (0 JIS overlap).
inline bool is_known_simplified_only_table(uint32_t cp) noexcept {
    static constexpr std::array<uint32_t, 298> kTable = {{
        0x4E13u, 0x4E1Au, 0x4E1Cu, 0x4E1Du, 0x4E25u, 0x4E27u, 0x4E34u, 0x4E3Au, 0x4E3Du, 0x4E3Eu, 0x4E49u, 0x4E4Cu, 0x4E50u, 0x4E60u, 0x4E61u, 0x4E66u,
        0x4E70u, 0x4E9Au, 0x4EA7u, 0x4EA9u, 0x4EB2u, 0x4EBFu, 0x4EC5u, 0x4EEAu, 0x4EECu, 0x4F18u, 0x4F1Eu, 0x4F1Fu, 0x4F20u, 0x4F24u, 0x4F26u, 0x4F2Au,
        0x4FA6u, 0x503Eu, 0x50A8u, 0x5170u, 0x5174u, 0x517Du, 0x5188u, 0x519Bu, 0x519Cu, 0x51C0u, 0x51E4u, 0x51FFu, 0x521Au, 0x521Bu, 0x5220u, 0x5267u,
        0x529Du, 0x529Eu, 0x52A1u, 0x52A8u, 0x52B3u, 0x52BFu, 0x52CBu, 0x534Eu, 0x534Fu, 0x5355u, 0x5356u, 0x536Bu, 0x5385u, 0x5386u, 0x5389u, 0x538Bu,
        0x538Cu, 0x53A2u, 0x53BFu, 0x53D1u, 0x53F9u, 0x5458u, 0x54D1u, 0x55B7u, 0x56E2u, 0x56F4u, 0x56FEu, 0x5706u, 0x573Au, 0x5757u, 0x575Au, 0x575Bu,
        0x575Eu, 0x57A6u, 0x5899u, 0x5907u, 0x5934u, 0x5939u, 0x594Bu, 0x5956u, 0x5986u, 0x5987u, 0x5988u, 0x5A31u, 0x5B59u, 0x5B9Eu, 0x5BA1u, 0x5BAAu,
        0x5BBDu, 0x5BF9u, 0x5BFBu, 0x5BFCu, 0x5C14u, 0x5C27u, 0x5C42u, 0x5C49u, 0x5C81u, 0x5C97u, 0x5C9Bu, 0x5E01u, 0x5E05u, 0x5E08u, 0x5E10u, 0x5E86u,
        0x5E93u, 0x5E94u, 0x5E99u, 0x5E9Eu, 0x5F20u, 0x5F3Au, 0x5F52u, 0x5F55u, 0x5FC6u, 0x5FE7u, 0x6000u, 0x6001u, 0x603Bu, 0x6073u, 0x60ACu, 0x60AFu,
        0x620Fu, 0x6218u, 0x6237u, 0x6267u, 0x6269u, 0x626Bu, 0x626Cu, 0x6270u, 0x62A2u, 0x62A4u, 0x62A5u, 0x62DFu, 0x62E5u, 0x62E6u, 0x62E9u, 0x635Fu,
        0x6362u, 0x6444u, 0x6447u, 0x644Au, 0x654Cu, 0x658Bu, 0x65F6u, 0x663Eu, 0x6653u, 0x6682u, 0x672Fu, 0x6740u, 0x6742u, 0x6743u, 0x6768u, 0x67A3u,
        0x67AAu, 0x6807u, 0x6808u, 0x680Fu, 0x6811u, 0x6837u, 0x6865u, 0x68C0u, 0x692Du, 0x6A31u, 0x6B22u, 0x6BD5u, 0x6C49u, 0x6C64u, 0x6CFDu, 0x6D01u,
        0x6D4Bu, 0x6D53u, 0x6DA1u, 0x6DA6u, 0x6DA8u, 0x6DA9u, 0x6E14u, 0x6EE1u, 0x6EE9u, 0x706Du, 0x70C2u, 0x70C3u, 0x70DBu, 0x70E7u, 0x70EBu, 0x70EDu,
        0x7231u, 0x7237u, 0x727Au, 0x72EEu, 0x72F1u, 0x730Eu, 0x73AFu, 0x73B0u, 0x7410u, 0x7535u, 0x7597u, 0x759Fu, 0x762Bu, 0x76D0u, 0x76D8u, 0x7741u,
        0x77FFu, 0x7816u, 0x7855u, 0x79EFu, 0x7A33u, 0x7A77u, 0x7A8Du, 0x7A9Du, 0x7AD6u, 0x7ADEu, 0x7B5Bu, 0x7B7Eu, 0x7B80u, 0x7C7Bu, 0x7D27u, 0x7F57u,
        0x7F62u, 0x7FD8u, 0x8038u, 0x804Cu, 0x8054u, 0x8083u, 0x80BFu, 0x80C0u, 0x80C1u, 0x80DCu, 0x810Fu, 0x8111u, 0x817Eu, 0x8273u, 0x827Au, 0x8282u,
        0x82CFu, 0x836Bu, 0x836Fu, 0x83B2u, 0x83B7u, 0x8425u, 0x8427u, 0x8428u, 0x84DDu, 0x8574u, 0x8651u, 0x867Du, 0x867Eu, 0x8681u, 0x8715u, 0x8747u,
        0x88ADu, 0x8A8Au, 0x8C01u, 0x8C10u, 0x8C1Au, 0x8C23u, 0x8C26u, 0x8D75u, 0x8D8Bu, 0x8DC3u, 0x8FB9u, 0x8FBDu, 0x8FC7u, 0x8FC8u, 0x8FD8u, 0x8FD9u,
        0x8FDBu, 0x8FDDu, 0x8FDEu, 0x8FDFu, 0x9009u, 0x903Bu, 0x9057u, 0x90AEu, 0x90BBu, 0x90D1u, 0x917Fu, 0x957Fu, 0x961Fu, 0x9635u, 0x9636u, 0x9645u,
        0x9646u, 0x9669u, 0x9690u, 0x96BEu, 0x96FEu, 0x98DEu, 0x9F50u, 0x9F84u, 0x9F99u, 0x9F9Fu,
    }};
    if (cp < kTable.front() || cp > kTable.back()) return false;
    return std::binary_search(kTable.begin(), kTable.end(), cp);
}

inline bool is_simplified_only_han(uint32_t cp) noexcept {
    return is_simplified_radical_range(cp) || is_known_simplified_only_table(cp);
}

inline uint8_t classify_codepoint(uint32_t cp) noexcept {
    if (cp < 0x0400u) return kScriptNone;
    if (is_cyrillic(cp)) return kScriptCyrillic;
    if (is_hangul(cp)) return kScriptHangul;
    if (is_simplified_only_han(cp)) return kScriptSimplifiedHan;
    return kScriptNone;
}

inline uint8_t classify_utf8_token(const char* data, size_t size) noexcept {
    uint8_t mask = kScriptNone;
    size_t pos = 0;
    uint32_t cp = 0;
    while (decode_utf8_next(data, size, pos, cp)) mask |= classify_codepoint(cp);
    return mask;
}

inline uint8_t classify_utf8_token(const std::string& token) noexcept {
    return classify_utf8_token(token.data(), token.size());
}

// -----------------------------------------------------------------------------
// CodeFenceTracker: Zero-allocation streaming Markdown code-context state machine
// -----------------------------------------------------------------------------
class CodeFenceTracker {
public:
    CodeFenceTracker() noexcept = default;
    explicit CodeFenceTracker(bool track_fences, bool track_inline) noexcept
        : track_fences_(track_fences), track_inline_(track_inline) {}

    void reset() noexcept {
        const bool tf = track_fences_, ti = track_inline_;
        *this = CodeFenceTracker(tf, ti);
    }

    void set_options(bool track_fences, bool track_inline) noexcept {
        track_fences_ = track_fences;
        track_inline_ = track_inline;
    }

    bool in_fenced_code() const noexcept { return in_fenced_ && !closing_candidate_; }
    bool in_inline_code() const noexcept {
        return in_inline_ || (track_inline_ && open_run_char_ == '`' && open_run_len_ > 0);
    }
    bool in_code() const noexcept {
        return (track_fences_ && in_fenced_code()) || (track_inline_ && in_inline_code());
    }

    void feed(const std::string& text) noexcept { feed(text.data(), text.size()); }
    void feed(const char* data, size_t len) noexcept {
        if (data == nullptr || len == 0) return;
        size_t i = 0;
        while (i < len) {
            if (!in_fenced_ && !in_inline_ && !at_line_start_ && open_run_len_ == 0) {
                while (i < len) {
                    const char c = data[i];
                    if (c == '\n' || c == '`') break;
                    ++i;
                }
                if (i >= len) break;
            } else if (in_fenced_ && !on_opening_line_ && !closing_candidate_ && !at_line_start_) {
                const void* nl = std::memchr(data + i, '\n', len - i);
                if (nl == nullptr) break;
                i = static_cast<size_t>(static_cast<const char*>(nl) - data);
            }
            step_byte(data[i++]);
        }
    }

private:
    static void sat_inc_u8(uint8_t& v) noexcept {
        if (v < 255u) ++v;
    }

    void step_byte(char c) noexcept {
        if (c == '\r') return;

        if (in_fenced_) {
            if (on_opening_line_) {
                if (c == '\n') {
                    on_opening_line_ = false;
                    open_run_char_ = '\0';
                    open_run_len_ = 0;
                    at_line_start_ = true;
                    leading_spaces_ = close_run_len_ = 0;
                    closing_candidate_ = closing_seen_ws_ = false;
                } else if (c == fence_char_ && open_run_len_ > 0) {
                    sat_inc_u8(fence_len_);
                    sat_inc_u8(open_run_len_);
                } else {
                    open_run_len_ = 0;
                }
                return;
            }
            if (c == '\n') {
                if (closing_candidate_) {
                    in_fenced_ = closing_candidate_ = closing_seen_ws_ = false;
                    fence_char_ = '\0';
                    fence_len_ = 0;
                    open_run_char_ = '\0';
                    open_run_len_ = 0;
                }
                at_line_start_ = prev_was_newline_ = true;
                leading_spaces_ = close_run_len_ = 0;
                closing_seen_ws_ = false;
                return;
            }
            if (closing_candidate_) {
                if (!closing_seen_ws_ && c == fence_char_ && close_run_len_ >= fence_len_) {
                    sat_inc_u8(close_run_len_);
                } else if (c == ' ' || c == '\t') {
                    closing_seen_ws_ = true;
                } else {
                    closing_candidate_ = closing_seen_ws_ = at_line_start_ = false;
                    close_run_len_ = 0;
                }
                return;
            }
            if (at_line_start_) {
                if (close_run_len_ == 0 && c == ' ' && leading_spaces_ < 3) { ++leading_spaces_; return; }
                if (c == fence_char_) {
                    sat_inc_u8(close_run_len_);
                    if (close_run_len_ >= fence_len_) closing_candidate_ = true;
                    return;
                }
                at_line_start_ = false;
                close_run_len_ = 0;
            }
            return;
        }

        if (in_inline_) {
            if (c == '`') {
                sat_inc_u8(inline_close_run_);
                if (inline_close_run_ == inline_delim_len_) {
                    in_inline_ = inline_seen_newline_ = false;
                    inline_delim_len_ = inline_close_run_ = 0;
                }
                at_line_start_ = prev_was_newline_ = false;
                return;
            }
            inline_close_run_ = 0;
            if (c == '\n') {
                if (inline_seen_newline_ && prev_was_newline_) {
                    in_inline_ = inline_seen_newline_ = false;
                    inline_delim_len_ = 0;
                } else {
                    inline_seen_newline_ = true;
                }
                at_line_start_ = prev_was_newline_ = true;
                leading_spaces_ = 0;
            } else {
                if (c != ' ' && c != '\t') inline_seen_newline_ = false;
                at_line_start_ = prev_was_newline_ = false;
            }
            return;
        }

        if (c == '\n') {
            open_run_char_ = '\0';
            open_run_len_ = leading_spaces_ = 0;
            at_line_start_ = prev_was_newline_ = true;
            return;
        }
        prev_was_newline_ = false;

        if (open_run_len_ > 0) {
            if (c == open_run_char_) {
                sat_inc_u8(open_run_len_);
                if (open_run_len_ >= 3 && track_fences_ && at_line_start_) {
                    in_fenced_ = on_opening_line_ = true;
                    closing_candidate_ = at_line_start_ = false;
                    fence_char_ = open_run_char_;
                    fence_len_ = open_run_len_;
                }
                return;
            }
            const char run_ch = open_run_char_;
            const uint8_t run_len = open_run_len_;
            open_run_char_ = '\0';
            open_run_len_ = 0;
            at_line_start_ = false;
            if (run_ch == '`' && track_inline_) {
                in_inline_ = true;
                inline_delim_len_ = run_len;
                inline_close_run_ = 0;
                inline_seen_newline_ = false;
            }
            return;
        }

        if (at_line_start_) {
            if (c == ' ' && leading_spaces_ < 3) { ++leading_spaces_; return; }
            if ((c == '`' && (track_fences_ || track_inline_)) || (c == '~' && track_fences_)) {
                open_run_char_ = c;
                open_run_len_ = 1;
                return;
            }
            at_line_start_ = false;
        }
        if (c == '`' && track_inline_) {
            open_run_char_ = '`';
            open_run_len_ = 1;
        }
    }

    bool track_fences_ = true, track_inline_ = true;
    bool in_fenced_ = false, on_opening_line_ = false, closing_candidate_ = false, closing_seen_ws_ = false;
    char fence_char_ = '\0';
    uint8_t fence_len_ = 0;
    bool in_inline_ = false, inline_seen_newline_ = false;
    uint8_t inline_delim_len_ = 0, inline_close_run_ = 0;
    bool at_line_start_ = true, prev_was_newline_ = false;
    uint8_t leading_spaces_ = 0, open_run_len_ = 0, close_run_len_ = 0;
    char open_run_char_ = '\0';
};

// -----------------------------------------------------------------------------
// JaSoftGuard: Code-block-exempt soft logit_bias guard
// -----------------------------------------------------------------------------
struct JaSoftGuardStats {
    uint64_t tokens_seen = 0;
    uint64_t tokens_in_code = 0;
    uint64_t tokens_outside_code = 0;
    uint64_t apply_calls = 0;
    uint64_t apply_active = 0;
    uint64_t apply_exempt_code = 0;
    uint64_t utf8_codepoints = 0;
};

class JaSoftGuard {
public:
    static constexpr char kBinaryMagic[4] = {'J', 'A', 'S', 'G'};
    static constexpr uint32_t kBinaryVersion = 1u;
    static constexpr uint32_t kMaxBinaryTableCount = 16777216u;

    JaSoftGuard() noexcept = default;
    explicit JaSoftGuard(const JaSoftGuardConfig& cfg) noexcept
        : cfg_(cfg), tracker_(cfg.exempt_code_fences, cfg.exempt_inline_code) {
        cfg_.penalty = sanitize_soft_penalty(cfg_.penalty);
    }

    static JaSoftGuard from_env(const char* enabled_override = nullptr,
                                const char* penalty_override = nullptr) noexcept {
        return JaSoftGuard(ja_soft_guard_config_from_env(enabled_override, penalty_override));
    }

    const JaSoftGuardConfig& config() const noexcept { return cfg_; }
    const JaSoftGuardStats& stats() const noexcept { return stats_; }
    const std::vector<int32_t>& target_ids() const noexcept { return target_ids_; }
    size_t target_count() const noexcept { return target_ids_.size(); }

    void set_config(const JaSoftGuardConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.penalty = sanitize_soft_penalty(cfg_.penalty);
        tracker_.set_options(cfg_.exempt_code_fences, cfg_.exempt_inline_code);
    }

    void reset() noexcept {
        tracker_.reset();
        utf8_.reset();
        stats_ = JaSoftGuardStats{};
    }

    void clear_targets() noexcept {
        target_ids_.clear();
        custom_penalties_.clear();
    }

    void set_targets(std::vector<int32_t> ids) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        target_ids_ = std::move(ids);
        custom_penalties_.clear();
    }

    size_t build_from_vocab(const std::vector<std::string>& vocab) {
        clear_targets();
        const uint8_t active_mask = static_cast<uint8_t>(
            (cfg_.penalize_simplified_han ? kScriptSimplifiedHan : kScriptNone) |
            (cfg_.penalize_hangul ? kScriptHangul : kScriptNone) |
            (cfg_.penalize_cyrillic ? kScriptCyrillic : kScriptNone));
        if (active_mask == kScriptNone) return 0;
        for (size_t i = 0; i < vocab.size(); ++i) {
            if ((classify_utf8_token(vocab[i]) & active_mask) != 0u) {
                target_ids_.push_back(static_cast<int32_t>(i));
            }
        }
        return target_ids_.size();
    }

    void on_token_bytes(const char* data, size_t len) noexcept {
        if (data != nullptr && len > 0) {
            tracker_.feed(data, len);
            stats_.utf8_codepoints += utf8_.count_codepoints(data, len);
        }
        ++stats_.tokens_seen;
        if (tracker_.in_code()) ++stats_.tokens_in_code;
        else ++stats_.tokens_outside_code;
    }

    void on_token_text(const std::string& text) noexcept { on_token_bytes(text.data(), text.size()); }

    bool in_code_context() const noexcept { return tracker_.in_code(); }
    bool in_fenced_code() const noexcept { return tracker_.in_fenced_code(); }
    bool in_inline_code() const noexcept { return tracker_.in_inline_code(); }
    bool has_pending_utf8() const noexcept { return utf8_.has_pending(); }
    bool should_apply() const noexcept { return cfg_.enabled && !tracker_.in_code() && !target_ids_.empty(); }

    bool apply(float* logits, size_t vocab_size) noexcept {
        ++stats_.apply_calls;
        if (!cfg_.enabled || logits == nullptr || target_ids_.empty()) return false;
        if (tracker_.in_code()) { ++stats_.apply_exempt_code; return false; }
        ++stats_.apply_active;
        for_each_target(vocab_size, [logits](size_t id, float p) noexcept { logits[id] += p; });
        return true;
    }

    std::vector<float> make_dense_bias(size_t vocab_size) const {
        if (!should_apply() || vocab_size == 0) return {};
        std::vector<float> bias(vocab_size, 0.0f);
        for_each_target(vocab_size, [&bias](size_t id, float p) noexcept { bias[id] = p; });
        return bias;
    }

    std::string to_logit_bias_string() const {
        std::ostringstream oss;
        char buf[32];
        for (size_t i = 0; i < target_ids_.size(); ++i) {
            if (i > 0) oss << ',';
            const float p = custom_penalties_.empty() ? cfg_.penalty : custom_penalties_[i];
            std::snprintf(buf, sizeof(buf), "%.4g", static_cast<double>(p));
            oss << target_ids_[i] << ':' << buf;
        }
        return oss.str();
    }

    bool load_logit_bias_string(const std::string& text, int vocab_size, std::string& err) {
        if (text.empty() || vocab_size <= 0) { err = "empty logit_bias string or invalid vocab_size"; return false; }
        std::vector<int32_t> ids;
        std::vector<float> pens;
        const char* p = text.c_str();
        bool all_same = true;
        float first_val = cfg_.penalty;
        for (;;) {
            if (*p < '0' || *p > '9') { err = "invalid token ID in logit_bias string"; return false; }
            errno = 0;
            char* end = nullptr;
            const unsigned long id = std::strtoul(p, &end, 10);
            if (errno == ERANGE || end == p || *end != ':' || id >= static_cast<unsigned long>(vocab_size)) {
                err = "token ID out of range or missing ':'";
                return false;
            }
            p = end + 1;
            errno = 0;
            const float raw_val = std::strtof(p, &end);
            if (errno != 0 || end == p || !std::isfinite(raw_val) || (*end != '\0' && *end != ',')) {
                err = "invalid bias value in logit_bias string";
                return false;
            }
            const float val = sanitize_soft_penalty(raw_val);
            if (ids.empty()) first_val = val;
            else if (val != first_val) all_same = false;
            ids.push_back(static_cast<int32_t>(id));
            pens.push_back(val);
            if (*end == '\0') break;
            p = end + 1;
        }
        std::vector<std::pair<int32_t, float>> pairs;
        pairs.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) pairs.emplace_back(ids[i], pens[i]);
        std::stable_sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<int32_t> dedup_ids;
        std::vector<float> dedup_pens;
        dedup_ids.reserve(pairs.size());
        dedup_pens.reserve(pairs.size());
        all_same = true;
        for (const auto& pr : pairs) {
            if (!dedup_ids.empty() && dedup_ids.back() == pr.first) {
                dedup_pens.back() = pr.second;
            } else {
                dedup_ids.push_back(pr.first);
                dedup_pens.push_back(pr.second);
            }
        }
        if (!dedup_pens.empty()) {
            first_val = dedup_pens.front();
            for (float v : dedup_pens) {
                if (v != first_val) { all_same = false; break; }
            }
        }
        target_ids_ = std::move(dedup_ids);
        if (all_same) {
            cfg_.penalty = first_val;
            custom_penalties_.clear();
        } else {
            custom_penalties_ = std::move(dedup_pens);
        }
        return true;
    }

    bool save_table_binary(const std::string& path, std::string& err) const {
        if (target_ids_.size() > kMaxBinaryTableCount) {
            err = "binary table count exceeds maximum";
            return false;
        }
        if (!custom_penalties_.empty() && custom_penalties_.size() != target_ids_.size()) {
            err = "custom_penalties size mismatch";
            return false;
        }
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) { err = "failed to open binary table for writing: " + path; return false; }
        BinaryHeader hdr{{kBinaryMagic[0], kBinaryMagic[1], kBinaryMagic[2], kBinaryMagic[3]},
                         kBinaryVersion, custom_penalties_.empty() ? 0u : 1u,
                         cfg_.penalty, static_cast<uint32_t>(target_ids_.size())};
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (hdr.count > 0) {
            ofs.write(reinterpret_cast<const char*>(target_ids_.data()),
                      static_cast<std::streamsize>(hdr.count * sizeof(int32_t)));
            if ((hdr.flags & 1u) != 0u) {
                ofs.write(reinterpret_cast<const char*>(custom_penalties_.data()),
                          static_cast<std::streamsize>(hdr.count * sizeof(float)));
            }
        }
        if (!ofs.good()) { err = "write error while saving binary table: " + path; return false; }
        return true;
    }

    bool load_table_binary(const std::string& path, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "failed to open binary table: " + path; return false; }
        BinaryHeader hdr{};
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs.good() || std::memcmp(hdr.magic, kBinaryMagic, 4) != 0 ||
            hdr.version != kBinaryVersion || hdr.count > kMaxBinaryTableCount) {
            err = "invalid JASB/JASG binary table header";
            return false;
        }
        const uint64_t body_bytes = static_cast<uint64_t>(hdr.count) *
            (sizeof(int32_t) + (((hdr.flags & 1u) != 0u) ? sizeof(float) : 0u));
        const std::streampos cur_pos = ifs.tellg();
        ifs.seekg(0, std::ios::end);
        const std::streampos end_pos = ifs.tellg();
        if (cur_pos < 0 || end_pos < cur_pos ||
            static_cast<uint64_t>(end_pos - cur_pos) < body_bytes) {
            err = "truncated binary table body";
            return false;
        }
        ifs.seekg(cur_pos, std::ios::beg);
        std::vector<int32_t> ids(hdr.count);
        if (hdr.count > 0) {
            ifs.read(reinterpret_cast<char*>(ids.data()),
                     static_cast<std::streamsize>(hdr.count * sizeof(int32_t)));
        }
        std::vector<float> pens;
        if ((hdr.flags & 1u) != 0u && hdr.count > 0) {
            pens.resize(hdr.count);
            ifs.read(reinterpret_cast<char*>(pens.data()),
                     static_cast<std::streamsize>(hdr.count * sizeof(float)));
            for (float& v : pens) v = sanitize_soft_penalty(v);
        }
        if (!ifs.good()) { err = "truncated binary table body"; return false; }
        cfg_.penalty = sanitize_soft_penalty(hdr.def_pen);
        target_ids_ = std::move(ids);
        custom_penalties_ = std::move(pens);
        return true;
    }

    bool load_table_json_string(const std::string& json, std::string& err) {
        if (const size_t pen_key = json.find("\"default_penalty\""); pen_key != std::string::npos) {
            if (const size_t colon = json.find(':', pen_key); colon != std::string::npos) {
                char* end = nullptr;
                const float v = std::strtof(json.c_str() + colon + 1, &end);
                if (end != json.c_str() + colon + 1) cfg_.penalty = sanitize_soft_penalty(v);
            }
        }
        const size_t ids_key = json.find("\"token_ids\"");
        if (ids_key == std::string::npos) { err = "JSON table missing \"token_ids\" array"; return false; }
        const size_t lbrack = json.find('[', ids_key);
        const size_t rbrack = (lbrack == std::string::npos) ? std::string::npos : json.find(']', lbrack);
        if (lbrack == std::string::npos || rbrack == std::string::npos) {
            err = "malformed \"token_ids\" array in JSON table";
            return false;
        }
        std::vector<int32_t> ids;
        const char* p = json.c_str() + lbrack + 1;
        const char* stop = json.c_str() + rbrack;
        while (p < stop) {
            while (p < stop && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',')) ++p;
            if (p >= stop) break;
            errno = 0;
            char* end = nullptr;
            const long v = std::strtol(p, &end, 10);
            if (errno == ERANGE || end == p || v < 0 ||
                v > static_cast<long>((std::numeric_limits<int32_t>::max)())) {
                err = "invalid integer in JSON \"token_ids\"";
                return false;
            }
            ids.push_back(static_cast<int32_t>(v));
            p = end;
        }
        set_targets(std::move(ids));
        return true;
    }

    bool load_table_json(const std::string& path, std::string& err) {
        std::ifstream ifs(path);
        if (!ifs) { err = "failed to open JSON table: " + path; return false; }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return load_table_json_string(oss.str(), err);
    }

private:
    struct BinaryHeader {
        char magic[4];
        uint32_t version;
        uint32_t flags;
        float def_pen;
        uint32_t count;
    };
    static_assert(sizeof(BinaryHeader) == 20, "JASG v1 binary header must be 20 bytes");

    template <typename Fn>
    void for_each_target(size_t vocab_size, Fn&& fn) const noexcept {
        if (custom_penalties_.empty()) {
            const float p = cfg_.penalty;
            for (const int32_t id : target_ids_) {
                if (id >= 0 && static_cast<size_t>(id) < vocab_size) fn(static_cast<size_t>(id), p);
            }
        } else {
            const size_t n = std::min(target_ids_.size(), custom_penalties_.size());
            for (size_t i = 0; i < n; ++i) {
                const int32_t id = target_ids_[i];
                if (id >= 0 && static_cast<size_t>(id) < vocab_size) {
                    fn(static_cast<size_t>(id), custom_penalties_[i]);
                }
            }
        }
    }

    JaSoftGuardConfig cfg_{};
    CodeFenceTracker tracker_{};
    Utf8StreamDecoder utf8_{};
    std::vector<int32_t> target_ids_;
    std::vector<float> custom_penalties_;
    JaSoftGuardStats stats_{};
};

}  // namespace strata::core

#endif  // STRATA_CORE_JA_SOFT_GUARD_HPP
