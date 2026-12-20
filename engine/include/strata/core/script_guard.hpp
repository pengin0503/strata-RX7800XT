// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once
// Self-contained C++17 header-only port of XeStrata's ScriptGuard (xe0.2.23-3, HEAD 4fab388).
//
// Engine-side script guard for --serve: keeps unintended script bleed out of an answer while
// cleanly permitting normal Japanese/CJK + Latin mixed text and respecting opt-in default-OFF
// semantics (inactive until explicitly started via ScriptGuard::start() or enabled in
// ScriptDriftConfig).
//
// Table format (text, one entry per line):
//   xestrata-script-table 1|2 <n_vocab>
//   k <id> <cp>[,<cp>...]                token holding banned code points (hex)
//   t <id> <hex bytes>                   token starting with a UTF-8 continuation byte or ending in an incomplete char
//   b <hex prefix> <cp> <id>[,<id>...]   after begun character's bytes <prefix>, tokens completing banned <cp>
//   s <bias> <id>[,<id>...]              (v2) soft logit bias applied outside fenced code blocks (``` ... ```)
//   q <id> <hex bytes>                   (v2) token whose bytes contain '`' (for fenced code block tracking)

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

struct ScriptTable {
    std::vector<std::pair<int32_t, std::vector<uint32_t>>> banned;   // k: a token and its banned code points
    std::unordered_map<int32_t, std::string> bytes;                  // t: a token's bytes, where they split a character
    // b: after a begun character's bytes, the code points tokens complete and those tokens
    std::unordered_map<std::string, std::vector<std::pair<uint32_t, std::vector<int32_t>>>> after;
    std::vector<float> bans;                                         // n_vocab: -inf at every k token
    std::vector<float> bans_soft;                                    // n_vocab: bans + soft biases (when soft non-empty)
    std::vector<std::pair<int32_t, float>> soft;                     // s (v2): soft logit biases outside code blocks
    std::unordered_map<int32_t, std::string> ticks;                  // q (v2): tokens whose bytes contain '`'
};

namespace detail {

inline int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

inline bool hex_bytes(const std::string& h, std::string& out) {
    if (h.size() % 2 != 0) return false;
    out.clear();
    out.reserve(h.size() / 2);
    for (size_t i = 0; i < h.size(); i += 2) {
        const int hi = hex_nibble(h[i]);
        const int lo = hex_nibble(h[i + 1]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<char>(static_cast<unsigned char>((hi << 4) | lo)));
    }
    return true;
}

template <typename T>
inline bool list_of(const std::string& s, int base, std::vector<T>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream in(s);
    std::string item;
    while (std::getline(in, item, ',')) {
        if (item.empty()) return false;
        const unsigned char first = static_cast<unsigned char>(item.front());
        if (first == '-' || first == '+' || std::isspace(first)) return false;
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(item.c_str(), &end, base);
        if (errno == ERANGE || end == item.c_str() || *end != '\0') return false;
        if (v > static_cast<unsigned long long>((std::numeric_limits<T>::max)())) return false;
        out.push_back(static_cast<T>(v));
    }
    if (!s.empty() && s.back() == ',') return false;
    return !out.empty();
}

inline std::unique_ptr<ScriptTable> read_table(const std::string& path, int n_vocab, std::string& err) {
    if (n_vocab <= 0) {
        err = "script guard: invalid n_vocab";
        return nullptr;
    }
    std::ifstream f(path);
    if (!f) {
        err = "script guard: cannot read " + path;
        return nullptr;
    }
    auto t = std::make_unique<ScriptTable>();
    std::string line, kind;
    if (!std::getline(f, line)) {
        err = "script guard: " + path + " is empty";
        return nullptr;
    }
    int version = 0;
    {
        std::istringstream head(line);
        std::string magic;
        int vocab = 0;
        head >> magic >> version >> vocab;
        if (magic != "xestrata-script-table" || (version != 1 && version != 2) || vocab != n_vocab) {
            err = "script guard: " + path + " is not a table (version 1 or 2) of this vocabulary";
            return nullptr;
        }
    }
    t->bans.assign(static_cast<size_t>(n_vocab), 0.0f);
    const float ban = -std::numeric_limits<float>::infinity();
    for (size_t n = 2; std::getline(f, line); ++n) {
        std::istringstream in(line);
        std::string a, b, c;
        in >> kind >> a >> b >> c;
        char* end = nullptr;
        bool ok = true;
        if (kind == "k") {
            const long id = std::strtol(a.c_str(), &end, 10);
            std::vector<uint32_t> cps;
            ok = !a.empty() && *end == '\0' && id >= 0 && id < n_vocab && list_of(b, 16, cps) && !cps.empty();
            if (ok) {
                std::sort(cps.begin(), cps.end());
                t->banned.emplace_back(static_cast<int32_t>(id), std::move(cps));
                t->bans[static_cast<size_t>(id)] = ban;
            }
        } else if (kind == "t") {
            const long id = std::strtol(a.c_str(), &end, 10);
            std::string bytes;
            ok = !a.empty() && *end == '\0' && id >= 0 && id < n_vocab && hex_bytes(b, bytes) && !bytes.empty();
            if (ok) t->bytes[static_cast<int32_t>(id)] = std::move(bytes);
        } else if (kind == "b") {
            std::string prefix;
            bool cp_chars_ok = !b.empty();
            for (char ch : b) {
                if (hex_nibble(ch) < 0) { cp_chars_ok = false; break; }
            }
            errno = 0;
            const unsigned long cp = cp_chars_ok ? std::strtoul(b.c_str(), &end, 16) : 0ul;
            std::vector<int32_t> ids;
            ok = cp_chars_ok && errno != ERANGE && *end == '\0' && cp <= 0x10FFFFul &&
                 hex_bytes(a, prefix) && !prefix.empty() && prefix.size() <= 3 &&
                 list_of(c, 10, ids);
            for (int32_t id : ids) ok = ok && id >= 0 && id < n_vocab;
            if (ok) t->after[prefix].emplace_back(static_cast<uint32_t>(cp), std::move(ids));
        } else if (version >= 2 && kind == "s") {
            const float val = std::strtof(a.c_str(), &end);
            std::vector<int32_t> ids;
            ok = !a.empty() && *end == '\0' && std::isfinite(val) && list_of(b, 10, ids) && !ids.empty();
            for (int32_t id : ids) ok = ok && id >= 0 && id < n_vocab;
            if (ok) {
                t->soft.reserve(t->soft.size() + ids.size());
                for (int32_t id : ids) t->soft.emplace_back(id, val);
            }
        } else if (version >= 2 && kind == "q") {
            const long id = std::strtol(a.c_str(), &end, 10);
            std::string bytes;
            ok = !a.empty() && *end == '\0' && id >= 0 && id < n_vocab && hex_bytes(b, bytes) && !bytes.empty();
            if (ok) t->ticks[static_cast<int32_t>(id)] = std::move(bytes);
        } else {
            ok = false;
        }
        if (!ok) {
            err = "script guard: " + path + ":" + std::to_string(n) + ": not an entry of the table";
            return nullptr;
        }
    }
    if (!t->soft.empty()) {
        t->bans_soft = t->bans;
        for (const auto& [id, val] : t->soft) {
            float& slot = t->bans_soft[static_cast<size_t>(id)];
            if (std::isfinite(slot)) {
                const float sum = slot + val;
                slot = std::isfinite(sum) ? sum : (sum > 0.0f ? (std::numeric_limits<float>::max)() : -(std::numeric_limits<float>::max)());
            }
        }
    }
    return t;
}

struct CachedScriptTable {
    uintmax_t size = 0;
    std::filesystem::file_time_type time{};
    int n_vocab = 0;
    std::shared_ptr<const ScriptTable> table;
};

inline std::shared_ptr<const ScriptTable> table_at(const std::string& path, int n_vocab, std::string& err) {
    static std::mutex mu;
    static std::map<std::string, CachedScriptTable> cache;
    std::error_code ec;
    const uintmax_t size = std::filesystem::file_size(path, ec);
    const auto time = ec ? std::filesystem::file_time_type{} : std::filesystem::last_write_time(path, ec);
    if (ec) {
        err = "script guard: cannot read " + path;
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    CachedScriptTable& c = cache[path];
    if (!c.table || c.size != size || c.time != time || c.n_vocab != n_vocab) {
        std::unique_ptr<ScriptTable> loaded = read_table(path, n_vocab, err);
        c.table = std::shared_ptr<const ScriptTable>(std::move(loaded));
        if (!c.table) {
            cache.erase(path);
            return nullptr;
        }
        c.size = size;
        c.time = time;
        c.n_vocab = n_vocab;
    }
    return c.table;
}

}  // namespace detail

class ScriptGuard {
public:
    /// Default-constructed guard is OFF (active() == false) until start() succeeds.
    ScriptGuard() = default;

    /// One request's guard from the GEN line's values; false (with `err`) when the table cannot be read.
    /// The table is read once per path and file (its size and time) and kept.
    bool start(const std::string& path, const std::string& allow, const std::string& pending, int n_vocab,
               std::string& err, bool in_code = false) {
        table_.reset();
        allow_.clear();
        pending_.clear();
        in_code_ = in_code;
        code_toggled_ = false;
        tick_run_ = 0;
        if (n_vocab <= 0) {
            err = "script guard: invalid n_vocab";
            words_ = 0;
            return false;
        }
        words_ = (n_vocab - 1) / 32 + 1;
        std::string file;
        if (!detail::hex_bytes(path, file) || file.empty() ||
            (!allow.empty() && !detail::list_of(allow, 16, allow_)) ||
            !detail::hex_bytes(pending, pending_)) {
            err = "script guard: bad script_table, script_allow or script_pending";
            return false;
        }
        if (allow.empty()) allow_.clear();
        std::sort(allow_.begin(), allow_.end());
        table_ = detail::table_at(file, n_vocab, err);
        return table_ != nullptr;
    }

    bool active() const { return table_ != nullptr; }

    bool has_soft_bias() const {
        return table_ != nullptr && !table_->soft.empty();
    }

    bool in_code() const { return in_code_; }

    /// True once after commit() crosses a fenced code block (```) boundary while soft biases are present.
    bool consume_code_toggle() {
        const bool t = code_toggled_;
        code_toggled_ = false;
        return t;
    }

    void stop() {
        table_ = nullptr;
        in_code_ = false;
        code_toggled_ = false;
        tick_run_ = 0;
        pending_.clear();
    }

    /// The request's bias (empty, or n_vocab entries) with the table's soft biases (outside fenced code blocks) and
    /// banned tokens at -inf, except those whose banned characters the conversation holds (script_allow).
    void apply_bans(std::vector<float>& bias, int n_vocab) const {
        if (!table_ || n_vocab <= 0) return;
        const bool want_soft = !in_code_ && !table_->soft.empty();
        if (bias.empty() && allow_.empty() && static_cast<size_t>(n_vocab) == table_->bans.size()) {
            bias = want_soft ? table_->bans_soft : table_->bans;
            return;
        }
        if (bias.empty()) bias.assign(static_cast<size_t>(n_vocab), 0.0f);
        const size_t limit = (std::min)(bias.size(), static_cast<size_t>(n_vocab));
        if (want_soft) {
            for (const auto& [id, val] : table_->soft) {
                if (id >= 0 && static_cast<size_t>(id) < limit && std::isfinite(bias[static_cast<size_t>(id)])) {
                    const float sum = bias[static_cast<size_t>(id)] + val;
                    bias[static_cast<size_t>(id)] = std::isfinite(sum) ? sum : (sum > 0.0f ? (std::numeric_limits<float>::max)() : -(std::numeric_limits<float>::max)());
                }
            }
        }
        const float ban = -std::numeric_limits<float>::infinity();
        for (const auto& [id, cps] : table_->banned) {
            if (id < 0 || static_cast<size_t>(id) >= limit) continue;
            const bool held = std::all_of(cps.begin(), cps.end(), [&](uint32_t cp) {
                return std::binary_search(allow_.begin(), allow_.end(), cp);
            });
            if (!held) bias[static_cast<size_t>(id)] = ban;
        }
    }

    /// The words of one mask row.
    int words() const { return words_; }

    /// A window's mask rows, as Grammar::fill: window[0] the token already taken, row t after window[1..t].
    /// `and_into`: `rows` already hold masks (a grammar's) and only lose bits; else a row is all ones but the bans.
    /// False when no row bans anything (then `rows` are left as they were and no mask is needed).
    bool fill(const int32_t* window, int T, uint32_t* rows, bool and_into) const {
        if (!table_ || window == nullptr || rows == nullptr || T <= 0 || words_ <= 0) return false;
        std::vector<const std::vector<std::pair<uint32_t, std::vector<int32_t>>>*> bans(
            static_cast<size_t>(T), nullptr);
        std::string st = pending_;
        bool any = false;
        for (int t = 0; t < T; ++t) {
            if (t > 0) st = step(st, window[t]);
            if (st.empty()) continue;
            const auto it = table_->after.find(st);
            if (it == table_->after.end()) continue;
            bans[static_cast<size_t>(t)] = &it->second;
            for (const auto& e : it->second) {
                any = any || !std::binary_search(allow_.begin(), allow_.end(), e.first);
            }
        }
        if (!any) return false;
        for (int t = 0; t < T; ++t) {
            uint32_t* row = rows + static_cast<size_t>(t) * static_cast<size_t>(words_);
            if (!and_into) std::fill(row, row + words_, ~0u);
            if (!bans[static_cast<size_t>(t)]) continue;
            for (const auto& [cp, ids] : *bans[static_cast<size_t>(t)]) {
                if (std::binary_search(allow_.begin(), allow_.end(), cp)) continue;
                for (int32_t id : ids) {
                    if (id >= 0 && (id >> 5) < words_) {
                        row[id >> 5] &= ~(1u << (id & 31));
                    }
                }
            }
        }
        return true;
    }

    /// The tokens the reply took (kept[0..n)).
    void commit(const int32_t* kept, int n) {
        if (!table_ || kept == nullptr || n <= 0) return;
        const bool before = in_code_;
        const bool track_code = !table_->soft.empty() && !table_->ticks.empty();
        for (int i = 0; i < n; ++i) {
            pending_ = step(pending_, kept[i]);
            if (!track_code) continue;
            const auto it = table_->ticks.find(kept[i]);
            if (it == table_->ticks.end()) {
                tick_run_ = 0;
                continue;
            }
            for (const char c : it->second) {
                if (c == '`') {
                    ++tick_run_;
                    if (tick_run_ == 3) in_code_ = !in_code_;
                } else {
                    tick_run_ = 0;
                }
            }
        }
        if (track_code && in_code_ != before) code_toggled_ = true;
    }

private:
    // the bytes of the character begun, after `token` follows `pending` (empty: none begun)
    std::string step(const std::string& pending, int32_t token) const {
        const auto it = table_->bytes.find(token);
        if (it == table_->bytes.end()) return {};  // whole characters only: nothing begun after it
        const std::string s = pending + it->second;
        const int n = static_cast<int>(s.size());
        for (int back = 1; back <= 4 && back <= n; ++back) {
            const unsigned char c = static_cast<unsigned char>(s[static_cast<size_t>(n - back)]);
            if ((c & 0xC0) == 0x80) continue;
            const int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            return back < need ? s.substr(static_cast<size_t>(n - back)) : std::string();
        }
        return {};
    }

    std::shared_ptr<const ScriptTable> table_;
    std::vector<uint32_t> allow_;   // sorted code points the conversation holds
    std::string pending_;           // the bytes of the character the reply has begun
    int words_ = 0;
    bool in_code_ = false;          // inside a Markdown fenced code block (``` ... ```)
    bool code_toggled_ = false;     // commit() crossed a fence while soft biases are present
    int tick_run_ = 0;              // consecutive '`' bytes seen across committed tokens
};

// ------------------------------------------------------------------
// Pure C++17 Unicode script classification & opt-in drift detection
// ------------------------------------------------------------------

enum class ScriptKind : uint8_t {
    Common = 0,
    Latin,
    Hiragana,
    Katakana,
    Han,
    Hangul,
    Cyrillic,
    Arabic,
    Thai,
    Other,
};

inline ScriptKind classify_script_codepoint(uint32_t cp) {
    if ((cp >= 0x0041 && cp <= 0x005A) || (cp >= 0x0061 && cp <= 0x007A) ||
        (cp >= 0x00C0 && cp <= 0x024F && cp != 0x00D7 && cp != 0x00F7) ||
        (cp >= 0x1E00 && cp <= 0x1EFF) ||
        (cp >= 0xFF21 && cp <= 0xFF3A) || (cp >= 0xFF41 && cp <= 0xFF5A)) {
        return ScriptKind::Latin;
    }
    if (cp <= 0x007F) return ScriptKind::Common;
    if ((cp >= 0x3040 && cp <= 0x309F) || (cp >= 0x1B000 && cp <= 0x1B16F)) {
        return ScriptKind::Hiragana;
    }
    if ((cp >= 0x30A0 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
        (cp >= 0xFF66 && cp <= 0xFF9F)) {
        return ScriptKind::Katakana;
    }
    if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
        (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2FA1F) ||
        (cp >= 0x30000 && cp <= 0x323AF)) {
        return ScriptKind::Han;
    }
    if ((cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F) ||
        (cp >= 0xA960 && cp <= 0xA97F) || (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xD7B0 && cp <= 0xD7FF) || (cp >= 0xFFA0 && cp <= 0xFFDC)) {
        return ScriptKind::Hangul;
    }
    if ((cp >= 0x0400 && cp <= 0x052F) || (cp >= 0x2DE0 && cp <= 0x2DFF) ||
        (cp >= 0xA640 && cp <= 0xA69F)) {
        return ScriptKind::Cyrillic;
    }
    if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) ||
        (cp >= 0x08A0 && cp <= 0x08FF) || (cp >= 0xFB50 && cp <= 0xFDFF) ||
        (cp >= 0xFE70 && cp <= 0xFEFF)) {
        return ScriptKind::Arabic;
    }
    if (cp >= 0x0E00 && cp <= 0x0E7F) {
        return ScriptKind::Thai;
    }
    // CJK symbols/punctuation, fullwidth digits/punctuation, general punctuation & whitespace
    if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F) ||
        (cp >= 0xFF00 && cp <= 0xFF20) || (cp >= 0xFF3B && cp <= 0xFF40) ||
        (cp >= 0xFF5B && cp <= 0xFF65) || (cp >= 0x2E80 && cp <= 0x2FFF)) {
        return ScriptKind::Common;
    }
    return ScriptKind::Other;
}

inline bool decode_utf8_codepoints(const std::string& utf8, std::vector<uint32_t>& out) {
    out.clear();
    const size_t n = utf8.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(utf8[i]);
        if (b0 < 0x80) {
            out.push_back(b0);
            ++i;
        } else if ((b0 & 0xE0) == 0xC0) {
            if (i + 1 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
            if ((b1 & 0xC0) != 0x80) return false;
            const uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (cp < 0x80) return false;
            out.push_back(cp);
            i += 2;
        } else if ((b0 & 0xF0) == 0xE0) {
            if (i + 2 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(utf8[i + 2]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
            const uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
            out.push_back(cp);
            i += 3;
        } else if ((b0 & 0xF8) == 0xF0) {
            if (i + 3 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(utf8[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(utf8[i + 2]);
            const unsigned char b3 = static_cast<unsigned char>(utf8[i + 3]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
            const uint32_t cp =
                ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (cp < 0x10000 || cp > 0x10FFFF) return false;
            out.push_back(cp);
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline bool script_guard_env_enabled(const char* env_value) {
    if (env_value == nullptr) return false;
    std::string s(env_value);
    auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    if (s.empty()) return false;
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    if (s == "0" || s == "off" || s == "false" || s == "no" || s == "none") return false;
    return true;
}

struct ScriptDriftConfig {
    bool enabled = false;  // opt-in default OFF
    std::string target_lang = "ja";
    bool allow_latin = true;
    bool allow_context = true;
    std::vector<uint32_t> allowed_codepoints;  // optional context-allowed code points
};

struct ScriptDriftResult {
    bool drifted = false;
    uint32_t first_offending_cp = 0;
    ScriptKind offending_script = ScriptKind::Common;
    size_t offending_count = 0;
};

inline bool is_script_allowed_for_lang(ScriptKind kind, const std::string& lang, bool allow_latin) {
    if (kind == ScriptKind::Common) return true;
    if (kind == ScriptKind::Latin) return allow_latin || lang == "en";
    if (lang == "ja") {
        return kind == ScriptKind::Hiragana || kind == ScriptKind::Katakana || kind == ScriptKind::Han;
    }
    if (lang == "en") {
        return kind == ScriptKind::Latin;
    }
    if (lang == "ko") {
        return kind == ScriptKind::Hangul || kind == ScriptKind::Han;
    }
    if (lang == "zh-cn" || lang == "zh-tw" || lang == "zh") {
        return kind == ScriptKind::Han;
    }
    return true;
}

inline ScriptDriftResult detect_script_drift(const std::string& utf8, const ScriptDriftConfig& cfg) {
    ScriptDriftResult res;
    if (!cfg.enabled) return res;
    std::vector<uint32_t> cps;
    if (!decode_utf8_codepoints(utf8, cps)) return res;
    std::vector<uint32_t> allowed = cfg.allowed_codepoints;
    std::sort(allowed.begin(), allowed.end());
    for (uint32_t cp : cps) {
        const ScriptKind kind = classify_script_codepoint(cp);
        if (is_script_allowed_for_lang(kind, cfg.target_lang, cfg.allow_latin)) continue;
        if (cfg.allow_context && std::binary_search(allowed.begin(), allowed.end(), cp)) continue;
        if (!res.drifted) {
            res.drifted = true;
            res.first_offending_cp = cp;
            res.offending_script = kind;
        }
        ++res.offending_count;
    }
    return res;
}

}  // namespace strata::core
