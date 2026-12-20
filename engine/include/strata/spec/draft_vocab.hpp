// include/strata/spec/draft_vocab.hpp - which draft-vocabulary file a DFlash2-alone / Swift MTP start reads its draft head from,
// plus Roadmap #11 task-specific MTP draft vocabulary selection (JA / code / ja_code / general) and O(1) cache-friendly
// bidirectional token-ID mapping with lossless OOV fallback (exact target verifier semantics, KLD = 0).
//
// The subset is `--mtp-draft-vocab FILE`, else `<--mtp DIR>/draft_vocab.bin`.  A start without it would run the drafter's head over the whole vocabulary without a word
// (+0.7 ms a round measured on Metal), so a missing file is an error at start.  One exception: a build that ships its own default subset and can name it (the Metal
// engine: data/draft_vocab.bin beside the build, the file Window::df2_bind has always fallen back to; the Mac's MTP folder is empty by design) passes that path
// as `packaged_default`; it is used only when the person did not name a file, and only when it exists.  CUDA, HIP and SYCL pass "": a missing file stays an error.
// `whole_head_ok` is the person's own STRATA_METAL_DRAFT_VOCAB=full (the whole head, asked for on purpose).  Header only, no device types.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace strata::spec {

struct Df2Vocab {
    bool ok = false;
    std::string path;        ///< the file the drafter binds (the wanted path, even when it is missing and the whole head was asked for)
    bool packaged = false;   ///< `path` is the build's packaged default, not <mtp>/draft_vocab.bin
    bool whole_head = false; ///< no file, on purpose: the drafter runs its head over the whole vocabulary
    std::string why;         ///< ok == false: the line for stderr
};

inline Df2Vocab df2_vocab_resolve(const std::string& mtp_dir, const std::string& explicit_file, const std::string& packaged_default, bool whole_head_ok,
                                  const std::function<bool(const std::string&)>& exists) {
    Df2Vocab r;
    const std::string wanted = explicit_file.empty()
                                   ? (mtp_dir.empty() ? std::string("draft_vocab.bin") : mtp_dir + "/draft_vocab.bin")
                                   : explicit_file;
    if (exists(wanted)) { r.ok = true; r.path = wanted; return r; }
    if (explicit_file.empty() && !packaged_default.empty() && exists(packaged_default)) { r.ok = true; r.path = packaged_default; r.packaged = true; return r; }
    if (whole_head_ok) { r.ok = true; r.path = wanted; r.whole_head = true; return r; }
    r.path = wanted;
    r.why = "--draft dflash2: the draft vocabulary " + wanted + " does not exist (--mtp DIR needs DIR/draft_vocab.bin, or --mtp-draft-vocab FILE); the drafter would run its head over the whole vocabulary";
    return r;
}

// ============================================================================
// Roadmap #11: Task-Specific MTP Draft Vocabulary Selection & O(1) Token Mapping
// ============================================================================

enum class TaskDraftDomain : uint8_t {
    General = 0,
    Japanese = 1,
    Code = 2,
    JaCode = 3,
};

inline const char* task_draft_domain_name(TaskDraftDomain d) noexcept {
    switch (d) {
        case TaskDraftDomain::General: return "general";
        case TaskDraftDomain::Japanese: return "ja";
        case TaskDraftDomain::Code: return "code";
        case TaskDraftDomain::JaCode: return "ja_code";
    }
    return "general";
}

struct TaskVocabEnv {
    bool enabled = false;
    bool auto_detect = false;
    TaskDraftDomain forced_domain = TaskDraftDomain::General;
};

/// Dynamic parser for `STRATA_SWIFT_TASK_DRAFT_VOCAB` (never static-const cached, never presence-only).
/// Accepted values:
///   "0" / "off" / "false" / "" / unset -> disabled
///   "1" / "auto" / "on" / "true"       -> enabled with automatic prompt domain detection
///   "ja" / "japanese"                  -> enabled, forced Japanese domain
///   "code"                             -> enabled, forced Code domain
///   "ja_code" / "ja-code" / "jacode"   -> enabled, forced JaCode domain
///   "general" / "en"                   -> enabled, forced General domain
inline TaskVocabEnv swift_task_draft_vocab_env() noexcept {
    TaskVocabEnv cfg;
    const char* raw = std::getenv("STRATA_SWIFT_TASK_DRAFT_VOCAB");
    if (raw == nullptr || raw[0] == '\0') return cfg;

    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    const char* end = raw + std::strlen(raw);
    while (end > raw && std::isspace(static_cast<unsigned char>(*(end - 1)))) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0 || len >= 24) return cfg;
    char buf[24];
    for (size_t i = 0; i < len; ++i) {
        buf[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i])));
    }
    buf[len] = '\0';

    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "off") == 0 || std::strcmp(buf, "false") == 0) {
        return cfg;
    }
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "auto") == 0 ||
        std::strcmp(buf, "on") == 0 || std::strcmp(buf, "true") == 0) {
        cfg.enabled = true;
        cfg.auto_detect = true;
        return cfg;
    }
    if (std::strcmp(buf, "ja") == 0 || std::strcmp(buf, "japanese") == 0) {
        cfg.enabled = true;
        cfg.forced_domain = TaskDraftDomain::Japanese;
        return cfg;
    }
    if (std::strcmp(buf, "code") == 0) {
        cfg.enabled = true;
        cfg.forced_domain = TaskDraftDomain::Code;
        return cfg;
    }
    if (std::strcmp(buf, "ja_code") == 0 || std::strcmp(buf, "ja-code") == 0 || std::strcmp(buf, "jacode") == 0) {
        cfg.enabled = true;
        cfg.forced_domain = TaskDraftDomain::JaCode;
        return cfg;
    }
    if (std::strcmp(buf, "general") == 0 || std::strcmp(buf, "en") == 0) {
        cfg.enabled = true;
        cfg.forced_domain = TaskDraftDomain::General;
        return cfg;
    }
    return cfg;
}

inline bool swift_task_draft_vocab_enabled() noexcept {
    return swift_task_draft_vocab_env().enabled;
}

/// Fast O(N) single-pass UTF-8 prompt classifier for JA / Code / JaCode / General draft vocab selection.
inline TaskDraftDomain classify_task_domain_text(const char* utf8, size_t len) noexcept {
    if (utf8 == nullptr || len == 0) return TaskDraftDomain::General;
    const size_t scan = (std::min<size_t>)(len, 4096);
    size_t ja_chars = 0;
    size_t code_signals = 0;
    size_t total_units = 0;

    for (size_t i = 0; i < scan;) {
        const uint8_t b0 = static_cast<uint8_t>(utf8[i]);
        if (b0 < 0x80u) {
            ++total_units;
            if (b0 == '{' || b0 == '}' || b0 == '[' || b0 == ']' || b0 == ';' || b0 == '=' ||
                b0 == '<' || b0 == '>' || b0 == '#' || b0 == '`') {
                ++code_signals;
            } else if (b0 == ':' && i + 1 < scan && utf8[i + 1] == ':') {
                code_signals += 2;
                ++i;
            } else if (b0 == '-' && i + 1 < scan && utf8[i + 1] == '>') {
                code_signals += 2;
                ++i;
            }
            ++i;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < scan) {
            // 3-byte UTF-8: Hiragana/Katakana/CJK punctuation (E3 80..83), CJK Unified Ideographs (E4..E9), fullwidth (EF BC..BD)
            const uint8_t b1 = static_cast<uint8_t>(utf8[i + 1]);
            if ((b0 == 0xE3u && b1 >= 0x80u && b1 <= 0x83u) ||
                (b0 >= 0xE4u && b0 <= 0xE9u) ||
                (b0 == 0xEFu && (b1 == 0xBCu || b1 == 0xBDu || b1 == 0xBEu))) {
                ++ja_chars;
            }
            ++total_units;
            i += 3;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < scan) {
            ++total_units;
            i += 2;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < scan) {
            ++total_units;
            i += 4;
        } else {
            ++i;
        }
    }

    if (total_units == 0) return TaskDraftDomain::General;
    const bool has_ja = (ja_chars >= 4) && (ja_chars * 100 >= total_units * 8);
    const bool has_code = (code_signals >= 4) && (code_signals * 100 >= total_units * 4);
    if (has_ja && has_code) return TaskDraftDomain::JaCode;
    if (has_ja) return TaskDraftDomain::Japanese;
    if (has_code) return TaskDraftDomain::Code;
    return TaskDraftDomain::General;
}

/// Fast O(N) token-ID domain classifier tailored for Swift Qwen4 vocabularies
/// (BPE 0..35999 = ASCII/EN/Code, 36000..target_vocab = byte-decoded JA/CJK & extended tokens).
inline TaskDraftDomain classify_task_domain_tokens(const int32_t* tokens, size_t n,
                                                   int32_t ja_id_lo = 36000,
                                                   int32_t ja_id_hi = 151936,
                                                   const uint8_t* code_bitmap = nullptr,
                                                   size_t code_bitmap_len = 0) noexcept {
    if (tokens == nullptr || n == 0) return TaskDraftDomain::General;
    const size_t scan = (std::min<size_t>)(n, 512);
    size_t ja_cnt = 0;
    size_t code_cnt = 0;
    for (size_t i = 0; i < scan; ++i) {
        const int32_t id = tokens[i];
        if (id >= ja_id_lo && id < ja_id_hi) {
            ++ja_cnt;
        } else if (code_bitmap != nullptr && id >= 0 && static_cast<size_t>(id) < code_bitmap_len && code_bitmap[id] != 0) {
            ++code_cnt;
        }
    }
    const bool has_ja = (ja_cnt >= 4) && (ja_cnt * 100 >= scan * 12);
    const bool has_code = (code_cnt >= 4) && (code_cnt * 100 >= scan * 10);
    if (has_ja && has_code) return TaskDraftDomain::JaCode;
    if (has_ja) return TaskDraftDomain::Japanese;
    if (has_code) return TaskDraftDomain::Code;
    return TaskDraftDomain::General;
}

struct TaskVocabResult {
    Df2Vocab vocab;
    TaskDraftDomain domain = TaskDraftDomain::General;
    bool task_specific = false;  ///< true when a domain-specific vocab file was selected via STRATA_SWIFT_TASK_DRAFT_VOCAB
};

/// Resolve a task-specific draft vocabulary file when `STRATA_SWIFT_TASK_DRAFT_VOCAB` is enabled (or `force_enable == true`).
/// An explicit `--mtp-draft-vocab FILE` always takes strict precedence; missing task-specific files fall back cleanly
/// through `draft_vocab_ja_code_95k.bin` -> `df2_vocab_resolve(...)`.
inline TaskVocabResult task_vocab_resolve(const std::string& mtp_dir,
                                          const std::string& explicit_file,
                                          TaskDraftDomain detected_domain,
                                          const std::string& packaged_default,
                                          bool whole_head_ok,
                                          const std::function<bool(const std::string&)>& exists,
                                          bool force_enable = false) {
    TaskVocabResult out;
    const TaskVocabEnv env = swift_task_draft_vocab_env();
    const bool active = force_enable || env.enabled;
    out.domain = (env.enabled && !env.auto_detect) ? env.forced_domain : detected_domain;

    if (!active || !explicit_file.empty()) {
        out.vocab = df2_vocab_resolve(mtp_dir, explicit_file, packaged_default, whole_head_ok, exists);
        return out;
    }

    auto try_candidates = [&](const char* const* names, size_t count) -> bool {
        for (size_t i = 0; i < count; ++i) {
            const std::string cand = mtp_dir.empty() ? std::string(names[i]) : (mtp_dir + "/" + names[i]);
            if (exists(cand)) {
                out.vocab.ok = true;
                out.vocab.path = cand;
                out.task_specific = true;
                return true;
            }
        }
        return false;
    };

    static constexpr const char* kCodeCands[] = {
        "draft_vocab_code.bin",
        "draft_vocab_bpe64k.bin",
        "draft_vocab_ja_code_95k.bin",
    };
    static constexpr const char* kJaCands[] = {
        "draft_vocab_ja.bin",
        "draft_vocab_ja_code_95k.bin",
    };
    static constexpr const char* kJaCodeCands[] = {
        "draft_vocab_ja_code_95k.bin",
        "draft_vocab_ja_code.bin",
    };
    static constexpr const char* kGeneralCands[] = {
        "draft_vocab_general.bin",
        "draft_vocab_en.bin",
        "draft_vocab_ja_code_95k.bin",
    };

    bool hit = false;
    switch (out.domain) {
        case TaskDraftDomain::Code:
            hit = try_candidates(kCodeCands, sizeof(kCodeCands) / sizeof(kCodeCands[0]));
            break;
        case TaskDraftDomain::Japanese:
            hit = try_candidates(kJaCands, sizeof(kJaCands) / sizeof(kJaCands[0]));
            break;
        case TaskDraftDomain::JaCode:
            hit = try_candidates(kJaCodeCands, sizeof(kJaCodeCands) / sizeof(kJaCodeCands[0]));
            break;
        case TaskDraftDomain::General:
            hit = try_candidates(kGeneralCands, sizeof(kGeneralCands) / sizeof(kGeneralCands[0]));
            break;
    }
    if (hit) return out;

    out.vocab = df2_vocab_resolve(mtp_dir, explicit_file, packaged_default, whole_head_ok, exists);
    return out;
}

/// Fast O(1), cache-friendly bidirectional token-ID mapper (`draft_id <-> target_id`) with clean OOV sentinel.
/// Uses a dense forward table `d2t_` and a flat direct-addressed reverse LUT `t2d_` (~600 KiB for 152K vocab,
/// L2/L3 resident, zero hash collisions, zero binary search). Draft-only: target verifier always uses target IDs (KLD = 0).
class DraftVocabMap {
public:
    static constexpr int32_t kOovId = -1;

    DraftVocabMap() = default;

    /// Build forward and reverse LUTs from `d2t_ids[0..n_draft-1]`. Invalid or duplicate target IDs are rejected
    /// cleanly (never corrupting the mapping). Returns false if `target_vocab <= 0` or no valid IDs exist.
    bool build(const int32_t* d2t_ids, size_t n_draft, int32_t target_vocab) {
        clear();
        if (d2t_ids == nullptr || n_draft == 0 || target_vocab <= 0) return false;
        target_vocab_ = target_vocab;
        t2d_.assign(static_cast<size_t>(target_vocab), kOovId);
        d2t_.reserve((std::min)(n_draft, static_cast<size_t>(target_vocab)));
        for (size_t i = 0; i < n_draft; ++i) {
            const int32_t tid = d2t_ids[i];
            if (tid < 0 || tid >= target_vocab) continue;
            if (t2d_[static_cast<size_t>(tid)] != kOovId) continue;  // deduplicate
            const int32_t did = static_cast<int32_t>(d2t_.size());
            d2t_.push_back(tid);
            t2d_[static_cast<size_t>(tid)] = did;
        }
        if (d2t_.empty()) {
            clear();
            return false;
        }
        return true;
    }

    void clear() noexcept {
        d2t_.clear();
        t2d_.clear();
        target_vocab_ = 0;
    }

    bool valid() const noexcept { return !d2t_.empty() && target_vocab_ > 0; }
    int32_t draft_vocab() const noexcept { return static_cast<int32_t>(d2t_.size()); }
    int32_t target_vocab() const noexcept { return target_vocab_; }

    /// O(1) draft_id -> target_id. Returns kOovId (-1) if out of range.
    inline int32_t to_target(int32_t draft_id) const noexcept {
        if (static_cast<uint32_t>(draft_id) >= static_cast<uint32_t>(d2t_.size())) return kOovId;
        return d2t_[static_cast<size_t>(draft_id)];
    }

    /// O(1) target_id -> draft_id. Returns kOovId (-1) when target_id is OOV for this compact draft vocab.
    inline int32_t to_draft(int32_t target_id) const noexcept {
        if (static_cast<uint32_t>(target_id) >= static_cast<uint32_t>(t2d_.size())) return kOovId;
        return t2d_[static_cast<size_t>(target_id)];
    }

    inline bool is_oov(int32_t target_id) const noexcept {
        return to_draft(target_id) == kOovId;
    }

    /// Batch remap target token IDs to compact draft IDs. OOV tokens receive `oov_fallback_id` (default kOovId).
    /// Returns the number of OOV tokens encountered.
    size_t remap_targets_to_draft(const int32_t* target_ids, size_t n, int32_t* draft_out,
                                  int32_t oov_fallback_id = kOovId) const noexcept {
        if (target_ids == nullptr || draft_out == nullptr || n == 0) return 0;
        size_t oov_count = 0;
        const size_t t_lim = t2d_.size();
        const int32_t* const lut = t2d_.data();
        for (size_t i = 0; i < n; ++i) {
            const int32_t tid = target_ids[i];
            const int32_t did = (static_cast<uint32_t>(tid) < t_lim) ? lut[tid] : kOovId;
            if (did == kOovId) {
                draft_out[i] = oov_fallback_id;
                ++oov_count;
            } else {
                draft_out[i] = did;
            }
        }
        return oov_count;
    }

    /// Batch remap compact draft token IDs back to exact target token IDs for target verification (KLD = 0).
    /// Returns the number of valid mapped tokens.
    size_t remap_drafts_to_target(const int32_t* draft_ids, size_t n, int32_t* target_out) const noexcept {
        if (draft_ids == nullptr || target_out == nullptr || n == 0) return 0;
        size_t valid_count = 0;
        const size_t d_lim = d2t_.size();
        const int32_t* const lut = d2t_.data();
        for (size_t i = 0; i < n; ++i) {
            const int32_t did = draft_ids[i];
            if (static_cast<uint32_t>(did) < d_lim) {
                target_out[i] = lut[did];
                ++valid_count;
            } else {
                target_out[i] = kOovId;
            }
        }
        return valid_count;
    }

    double compression_ratio() const noexcept {
        return d2t_.empty() ? 1.0 : static_cast<double>(target_vocab_) / static_cast<double>(d2t_.size());
    }

    const std::vector<int32_t>& d2t() const noexcept { return d2t_; }

private:
    std::vector<int32_t> d2t_;
    std::vector<int32_t> t2d_;
    int32_t target_vocab_ = 0;
};

enum class OovFallbackAction : uint8_t {
    Keep = 0,
    WidenToJaCode = 1,
    FallbackToFullHead = 2,
};

/// Tracks live OOV rate for a task-specific compact draft vocabulary and recommends clean lossless widening
/// when target tokens fall outside the active draft subset. Never alters target verification (KLD = 0).
class DraftVocabOovTracker {
public:
    explicit DraftVocabOovTracker(double widen_threshold = 0.08, double full_threshold = 0.20,
                                  int min_samples = 16, double decay = 0.92) noexcept
        : widen_threshold_(std::isfinite(widen_threshold) ? std::clamp(widen_threshold, 0.01, 0.50) : 0.08),
          full_threshold_(std::isfinite(full_threshold) ? std::clamp(full_threshold, widen_threshold_, 0.90)
                                                        : (std::max)(widen_threshold_, 0.20)),
          min_samples_((std::max)(1, min_samples)),
          decay_(std::isfinite(decay) ? std::clamp(decay, 0.50, 0.995) : 0.92) {}

    void reset() noexcept {
        samples_ = 0;
        oov_ema_ = 0.0;
    }

    OovFallbackAction observe(bool is_oov, TaskDraftDomain active_domain) noexcept {
        if (samples_ < (std::numeric_limits<int>::max)()) ++samples_;
        const double x = is_oov ? 1.0 : 0.0;
        oov_ema_ = decay_ * oov_ema_ + (1.0 - decay_) * x;
        if (samples_ < min_samples_) return OovFallbackAction::Keep;
        if (oov_ema_ >= full_threshold_) return OovFallbackAction::FallbackToFullHead;
        if (oov_ema_ >= widen_threshold_) {
            return (active_domain == TaskDraftDomain::JaCode)
                       ? OovFallbackAction::FallbackToFullHead
                       : OovFallbackAction::WidenToJaCode;
        }
        return OovFallbackAction::Keep;
    }

    double oov_rate() const noexcept { return oov_ema_; }
    int samples() const noexcept { return samples_; }

private:
    double widen_threshold_ = 0.08;
    double full_threshold_ = 0.20;
    int min_samples_ = 16;
    double decay_ = 0.92;
    int samples_ = 0;
    double oov_ema_ = 0.0;
};

}  // namespace strata::spec
