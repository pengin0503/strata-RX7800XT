// src/q4lite/q4_serve.hpp - `strata-q4-lite --serve`: Strata's engine line protocol over Q4Engine (the same protocol as ling32_serve.hpp / hy4_serve.hip.h).
//
// terminal/serve/server.py (StrataEngine) starts the engine as `strata-q4-lite --serve <args>` with text pipes and talks to it in lines; the tokenizer, the chat template,
// tool-call parsing and the HTTP APIs stay in Python (ids in, ids out): the engine has no tokenizer.
//
//   stdout, at start:      INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=... layers=40 vocab=248320 chunk=N session_reuse=1 tier=A|B|C
//                          vram_ranks=N host_ranks=N ... spec=off images=0 loop=0       then exactly one      READY <max_context> stop
//   stdin, per request:    GEN <max_new> [temperature=F top_p=F top_k=N min_p=F seed=N penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N pen_from=N] id,id,...
//                          (Ling's keys plus min_p / penalty_* / pen_from of the Flash-Next engine; `thinking`, pcie_frac, spec_min_p, prefill_pipe are accepted and ignored;
//                          image=<path> is refused with ERR image: the picture reader is not built yet.)
//   stdout, per request:   [RESUME n]  PP <done> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)
//                          STAT prefetch_hit=0 h2d_mb_per_tok=<x> ssd_mb_per_tok=0 decode_tps=<x> prefill_tps=<x>
//                          DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|nonfinite> 0 0 <reused> 0 0
//   stdin, any time:       STOP (end the running request at the next token / chunk boundary: DONE ... cancel)     QUIT (or EOF: free the GPU and exit)
//   errors:                ERR <text>   (a bad request line: the engine stays up; a failed forward: ERR forward: ... and exit 1)
//
// Only protocol lines go to stdout; everything else (the loader's reports, notes about ignored flags) goes to stderr.
//
// Prefix reuse (always on): the KV caches and the GDN / conv state stay between requests.  A prompt that extends the resident tokens (the previous prompt plus what it generated, minus the
// last token that was never fed) continues from there; anything else resets (the recurrent state cannot be rewound).  RESUME n says how many prompt tokens were not read again.
#pragma once

#include "q4_engine.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/phase_sampling.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace strata::q4lite {

struct ServeCfg {
    int max_ctx = 8192, chunk = 256;
    std::string model_base, tier = "A", extra_info;   // extra_info: more key=value words for the INFO line
    int loop_passes = 0;                              // the owner's Loop: T when it is loaded (INFO loop_passes=T; a request's loop_passes=1 runs the stock single pass), 0 = not loaded
    int layers = 40, vocab = 248320;
    std::vector<int> eos = {248046, 248044};          // <|im_end|>, <|endoftext|> (generation_config.json)
    int vram_ranks = 0, host_ranks = 0;
    double h2d_mb_per_tok = 0.0;                      // expert bytes the kernels read from host memory per decoded token (tier B), reported in STAT
    Q4Mtp* mtp = nullptr;                             // the MTP drafter (--mtp): speculative decoding, `spec=mtp` in INFO
    int spec_k = 2;                                   // drafts per round
    int n_embd = 2048;                                // the model width (the picture rows must match it)
    int slots = 1;                                    // --parallel N: batch slots (q4_serve_batch.hpp); 1 = the single-request loop below
    LookupCfg lookup;                                 // host draft sources (--lookup / --num-draft); off by default
    Q4Vision* vision = nullptr;                       // --vision: the picture reader (header checked, weights on the card at the first picture); null = pictures are off (ERR image)
};

namespace serve_detail {

#ifndef _MSC_VER
inline void proto_buf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline FILE* g_out = nullptr;   // the protocol stream (a dup of the original stdout: every other printf of the process is moved to stderr in serve mode)
inline void proto_flush() {
    FILE* o = g_out ? g_out : stdout;
    fflush(o);
}
inline void vproto(bool flush, const char* fmt, va_list ap) {
    char buf[2048];
    const int n = vsnprintf(buf, sizeof(buf) - 1, fmt, ap);
    size_t len = (n < 0) ? 0 : std::min(static_cast<size_t>(n), sizeof(buf) - 2);
    buf[len++] = '\n';
    FILE* o = g_out ? g_out : stdout;
    std::fwrite(buf, 1, len, o);
    if (flush) fflush(o);
}
inline void proto_buf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vproto(false, fmt, ap);
    va_end(ap);
}
inline void proto(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vproto(true, fmt, ap);
    va_end(ap);
}
// Fast-path token emission: avoids vsnprintf format parsing and fputs+fputc double locking on every decoded token.
inline void proto_tok(int id, bool flush) {
    char buf[24];
    buf[0] = 'T';
    buf[1] = ' ';
    const auto [ptr, ec] = std::to_chars(buf + 2, buf + sizeof(buf) - 1, id);
    if (ec != std::errc{}) {
        if (flush) proto("T %d", id);
        else proto_buf("T %d", id);
        return;
    }
    *ptr = '\n';
    FILE* o = g_out ? g_out : stdout;
    std::fwrite(buf, 1, static_cast<size_t>((ptr + 1) - buf), o);
    if (flush) fflush(o);
}

// Dynamic env-derived serve flags (evaluated per request so runtime env toggles are always respected).
inline bool dev_argmax_enabled() noexcept {
    return strata::core::resolve_fusion_flag("STRATA_Q4_DEV_ARGMAX", /*fallback_mega_fuse=*/true);
}
inline strata::core::PhaseSamplingState env_phase_sampling() noexcept {
    return strata::core::PhaseSamplingState::from_env();
}

inline double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// stdin on its own thread: STOP is seen while a request runs
class LineInput {
    static constexpr size_t kMaxSpareBytes = 4ULL * 1024 * 1024;
    struct State {
        std::atomic<bool> stop{false};
        std::atomic<bool> has_lines{false};
        std::atomic<bool> eof_flag{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        std::string spare;   // 1-slot recycled line buffer to avoid per-request prompt string reallocations
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

    static void recycle_locked(State& st, std::string& out) noexcept {
        out.clear();
        if (out.capacity() > st.spare.capacity() && out.capacity() <= kMaxSpareBytes) {
            st.spare.swap(out);
        }
    }

public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            line.reserve(4096);
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    state->stop.store(true, std::memory_order_relaxed);
                    continue;
                }
                const bool quit = line == "QUIT";
                {
                    std::lock_guard<std::mutex> lk(state->mutex);
                    state->lines.push_back(std::move(line));
                    state->has_lines.store(true, std::memory_order_release);
                    line.clear();
                    if (state->spare.capacity() > 0) {
                        line.swap(state->spare);
                        line.clear();
                    }
                    state->ready.notify_one();
                }
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->eof_flag.store(true, std::memory_order_release);
            state->ready.notify_all();
        }).detach();
    }
    bool try_next(std::string& out) {   // a line if one is waiting (never blocks; lock-free when queue is empty)
        if (!state_->has_lines.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(state_->mutex);
        if (state_->lines.empty()) {
            state_->has_lines.store(false, std::memory_order_release);
            return false;
        }
        recycle_locked(*state_, out);
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        state_->has_lines.store(!state_->lines.empty(), std::memory_order_release);
        return true;
    }
    bool at_eof() {   // stdin is closed and every line was taken (lock-free while stdin is open)
        if (!state_->eof_flag.load(std::memory_order_acquire)) return false;
        std::lock_guard<std::mutex> lk(state_->mutex);
        return state_->eof && state_->lines.empty();
    }
    bool next(std::string& out) {   // false at EOF with nothing left
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        recycle_locked(*state_, out);
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        state_->has_lines.store(!state_->lines.empty(), std::memory_order_release);
        return true;
    }
};

struct GenReq {
    int max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    bool has_image = false;
    std::vector<std::string> images;   // image=<path> keys (percent-decoded), in prompt order
    int loop_passes = 0;       // GEN loop_passes=N (0: not given)
    float think_temp = -1.0f, answer_temp = -1.0f;
    int think_start_id = 248068, think_end_id = 248069;
    std::vector<int> ids;
    bool has_penalty() const { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
    void reset() {
        max_new = 0;
        temperature = 0.0f; top_p = 1.0f; min_p = 0.0f;
        top_k = 64;
        seed = 0;
        pen_repeat = 1.0f; pen_freq = 0.0f; pen_present = 0.0f;
        pen_last_n = 64; pen_from = -1;
        has_image = false;
        images.clear();
        loop_passes = 0;
        think_temp = -1.0f; answer_temp = -1.0f;
        think_start_id = 248068; think_end_id = 248069;
        ids.clear();
    }
};

inline int hex_digit(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// a picture path as the protocol writes it: %20 is a space, %25 a percent sign (any %XX is decoded)
inline std::string pct_decode(std::string_view s) {
    std::string o;
    o.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            const int hi = hex_digit(s[i + 1]), lo = hex_digit(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                o += static_cast<char>((hi << 4) | lo);
                i += 2;
                continue;
            }
        }
        o += s[i];
    }
    return o;
}

// Zero-copy string_view parser for "GEN <max_new> [k=v ...] <ids>" (and BGEN/BCO tails).
inline bool parse_gen_sv(std::string_view sv, bool expect_gen, bool has_max_new, GenReq& r, std::string& err) {
    // Stack-backed token view buffer avoids per-request heap allocation for standard requests (<= 32 fields).
    constexpr size_t kStackWords = 32;
    std::string_view w_stack[kStackWords];
    std::vector<std::string_view> w_heap;
    size_t wn = 0;
    size_t i = 0;
    while (i < sv.size()) {
        while (i < sv.size() && sv[i] == ' ') ++i;
        const size_t start = i;
        while (i < sv.size() && sv[i] != ' ') ++i;
        if (i > start) {
            const std::string_view tok = sv.substr(start, i - start);
            if (w_heap.empty() && wn < kStackWords) {
                w_stack[wn++] = tok;
            } else {
                if (w_heap.empty()) {
                    w_heap.reserve(64);
                    w_heap.insert(w_heap.end(), w_stack, w_stack + wn);
                }
                w_heap.push_back(tok);
                wn = w_heap.size();
            }
        }
    }
    const std::string_view* const w = w_heap.empty() ? w_stack : w_heap.data();
    size_t idx = 0;
    if (expect_gen) {
        if (wn < 3 || w[0] != "GEN") {
            err = "expected: GEN <max_new> [key=value ...] <ids>";
            return false;
        }
        idx = 1;
    } else if (has_max_new) {
        if (wn < 2) {
            err = "expected: GEN <max_new> [key=value ...] <ids>";
            return false;
        }
    } else {
        if (wn == 0) {
            err = "expected: GEN <max_new> [key=value ...] <ids>";
            return false;
        }
        r.max_new = 1;
    }

    auto copy_short = [](std::string_view v, char (&buf)[128]) noexcept -> bool {
        if (v.empty() || v.size() >= sizeof(buf)) return false;
        std::memcpy(buf, v.data(), v.size());
        buf[v.size()] = '\0';
        return true;
    };

    if (has_max_new) {
        char buf[128];
        if (!copy_short(w[idx], buf)) { err = "bad max_new"; return false; }
        char* e = nullptr;
        errno = 0;
        const long mn = std::strtol(buf, &e, 10);
        if (errno == ERANGE || e == buf || *e != '\0' || mn < 0 || mn > INT_MAX) {
            err = "bad max_new";
            return false;
        }
        r.max_new = static_cast<int>(mn);
        ++idx;
    }

    for (size_t k = idx; k + 1 < wn; ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string_view::npos) {
            err = "bad key " + std::string(w[k]);
            return false;
        }
        const std::string_view key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        auto chk_f = [&](float& dst) -> bool {
            char buf[128];
            if (!copy_short(val, buf)) { err = "invalid or non-finite value for " + std::string(key); return false; }
            char* fe = nullptr;
            errno = 0;
            const double d = std::strtod(buf, &fe);
            if (errno == ERANGE || fe == buf || *fe != '\0' || !std::isfinite(d)) {
                err = "invalid or non-finite value for " + std::string(key);
                return false;
            }
            dst = static_cast<float>(d);
            return true;
        };
        auto chk_i = [&](int& dst) -> bool {
            char buf[128];
            if (!copy_short(val, buf)) { err = "invalid integer value for " + std::string(key); return false; }
            char* ie = nullptr;
            errno = 0;
            const long long iv = std::strtoll(buf, &ie, 10);
            if (errno == ERANGE || ie == buf || *ie != '\0' || iv < INT_MIN || iv > INT_MAX) {
                err = "invalid integer value for " + std::string(key);
                return false;
            }
            dst = static_cast<int>(iv);
            return true;
        };
        if (key == "image") { r.has_image = true; r.images.push_back(pct_decode(val)); }
        else if (key == "temperature") { if (!chk_f(r.temperature)) return false; }
        else if (key == "top_p") { if (!chk_f(r.top_p)) return false; }
        else if (key == "top_k") { int tk = 64; if (!chk_i(tk)) return false; r.top_k = (tk <= 0 || tk > 64) ? 64 : tk; }
        else if (key == "min_p") { if (!chk_f(r.min_p)) return false; }
        else if (key == "seed") {
            char buf[128];
            if (!copy_short(val, buf)) { err = "invalid seed"; return false; }
            char* se = nullptr;
            errno = 0;
            const unsigned long long sv_u = std::strtoull(buf, &se, 10);
            if (errno == ERANGE || se == buf || *se != '\0') { err = "invalid seed"; return false; }
            r.seed = static_cast<uint64_t>(sv_u);
        }
        else if (key == "penalty_repeat") {
            if (!chk_f(r.pen_repeat)) return false;
            if (!(r.pen_repeat > 0.0f)) { err = "penalty_repeat must be > 0"; return false; }
        }
        else if (key == "penalty_freq") { if (!chk_f(r.pen_freq)) return false; }
        else if (key == "penalty_present") { if (!chk_f(r.pen_present)) return false; }
        else if (key == "penalty_last_n") { if (!chk_i(r.pen_last_n)) return false; }
        else if (key == "pen_from") { if (!chk_i(r.pen_from)) return false; }
        else if (key == "loop_passes") { if (!chk_i(r.loop_passes)) return false; }
        else if (key == "think_temp") { if (!chk_f(r.think_temp)) return false; }
        else if (key == "answer_temp") { if (!chk_f(r.answer_temp)) return false; }
        else if (key == "think_start_id") { if (!chk_i(r.think_start_id)) return false; }
        else if (key == "think_end_id") { if (!chk_i(r.think_end_id)) return false; }
        else if (key == "loop_cd_omega" || key == "loop_cd_thinking") continue;   // the owner's Loop has its own </think> gate: nothing to set per request
        else if (key == "thinking" || key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;   // not ours (the template is Python-side) / tuning keys of other engines
        else {
            err = "unsupported key " + std::string(key);
            return false;
        }
    }
    const std::string_view ids = w[wn - 1];
    r.ids.clear();
    r.ids.reserve(ids.size() / 4 + 1);
    const char* p = ids.data();
    const char* const end = p + ids.size();
    while (p < end) {
        int v = 0;
        const auto [ptr, ec] = std::from_chars(p, end, v);
        if (ec != std::errc{} || ptr == p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back(v);
        p = ptr;
        if (p < end) {
            if (*p != ',') { err = "bad token id list"; return false; }
            ++p;
        }
    }
    return true;
}

// "GEN <max_new> [k=v ...] <ids>"
inline bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    return parse_gen_sv(line, /*expect_gen=*/true, /*has_max_new=*/true, r, err);
}

inline bool validate_prompt(const std::vector<int>& ids, int max_ctx, int V) {
    const int T0 = static_cast<int>(ids.size());
    if (T0 == 0) { proto("ERR empty prompt"); return false; }
    if (T0 >= max_ctx) { proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx); return false; }
    for (int t : ids) {
        if (t < 0 || t >= V) { proto("ERR token id out of range (vocab %d)", V); return false; }
    }
    return true;
}

inline int prefix_match_len(const std::vector<int>& resident, const std::vector<int>& prompt) noexcept {
    const int m = static_cast<int>(std::min(resident.size(), prompt.size()));
    int common = 0;
    while (common < m && resident[common] == prompt[common]) ++common;
    return common;
}

inline SpecSampling make_spec_sampling(const GenReq& q) noexcept {
    SpecSampling sp;
    sp.temperature = q.temperature; sp.top_p = q.top_p; sp.min_p = q.min_p; sp.top_k = q.top_k; sp.seed = q.seed;
    sp.pen_repeat = q.pen_repeat; sp.pen_freq = q.pen_freq; sp.pen_present = q.pen_present; sp.pen_last_n = q.pen_last_n; sp.pen_from = q.pen_from;
    sp.think_temp = q.think_temp; sp.answer_temp = q.answer_temp; sp.think_start_id = q.think_start_id; sp.think_end_id = q.think_end_id;
    return sp;
}

// Full-vocab NaN/Inf guard: bitmask exponent check (0x7F800000) catches every NaN and +/-Inf without stride blind spots.
inline bool finite_row(const float* lg, int V) {
    if (!lg || V <= 0) return false;
    constexpr uint32_t kExpMask = 0x7F800000u;
    uint32_t b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    int i = 0;
    const int n4 = V & ~3;
    for (; i < n4; i += 4) {
        uint32_t u0, u1, u2, u3;
        std::memcpy(&u0, lg + i, 4);
        std::memcpy(&u1, lg + i + 1, 4);
        std::memcpy(&u2, lg + i + 2, 4);
        std::memcpy(&u3, lg + i + 3, 4);
        b0 |= static_cast<uint32_t>((u0 & kExpMask) == kExpMask);
        b1 |= static_cast<uint32_t>((u1 & kExpMask) == kExpMask);
        b2 |= static_cast<uint32_t>((u2 & kExpMask) == kExpMask);
        b3 |= static_cast<uint32_t>((u3 & kExpMask) == kExpMask);
    }
    uint32_t bad = b0 | b1 | b2 | b3;
    for (; i < V; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, lg + i, sizeof(u));
        bad |= static_cast<uint32_t>((u & kExpMask) == kExpMask);
    }
    return bad == 0;
}

// llama-style penalties over the window of the sequence so far (repeat: divide a positive / multiply a negative logit; then minus freq * count and minus present once)
inline void apply_penalties(float* lg, int V, const GenReq& q, const std::vector<int>& seq, std::vector<int>& cnt_scratch) {
    if (!lg || V <= 0 || !q.has_penalty() || q.pen_last_n == 0) return;
    const int n = static_cast<int>(seq.size());
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, n));
    cnt_scratch.clear();
    for (int i = lo; i < n; ++i) if (seq[i] >= 0 && seq[i] < V) cnt_scratch.push_back(seq[i]);
    std::sort(cnt_scratch.begin(), cnt_scratch.end());
    for (size_t a = 0; a < cnt_scratch.size();) {
        size_t b = a;
        while (b < cnt_scratch.size() && cnt_scratch[b] == cnt_scratch[a]) ++b;
        float& x = lg[cnt_scratch[a]];
        if (q.pen_repeat > 0.0f && q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

// greedy: the first index of the maximum.  Sampling: the top-k (<= 64, sorted by logit, ties by index), softmax(/T), the min_p and top-p cuts (the token that crosses is kept), renormalise, draw.
inline int pick(const float* lg, int V, const GenReq& q, std::mt19937_64& rng, float eff_temp_override = -1.0f) {
    if (!lg || V <= 0) return 0;
    const float eff_temp = (eff_temp_override >= 0.0f) ? eff_temp_override : q.temperature;
    if (eff_temp <= 0.0f) {
        // Wave 10: register-held best_v avoids 248K redundant lg[best] reloads per greedy token (bit-identical, incl. NaN).
        int best = 0;
        float best_v = lg[0];
        for (int i = 1; i < V; ++i) {
            const float x = lg[i];
            if (x > best_v) { best_v = x; best = i; }
        }
        return best;
    }
    const int K = std::min(std::max(1, q.top_k), 64);
    int idx[64]{};
    float val[64]{};
    // Wave 10: split top-K scan (fill initial K, then register-held threshold skips >99.97% of vocab in 1 compare).
    const int init_n = std::min(K, V);
    int n = 0;
    for (int i = 0; i < init_n; ++i) {   // insertion into a sorted list of the K best (descending value, ascending index on ties)
        const float x = lg[i];
        int p = n++;
        while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
        val[p] = x;
        idx[p] = i;
    }
    if (V > init_n) {
        float thresh = val[K - 1];
        for (int i = init_n; i < V; ++i) {
            const float x = lg[i];
            if (!(x > thresh)) continue;
            int p = K - 1;
            while (p > 0 && val[p - 1] < x) { val[p] = val[p - 1]; idx[p] = idx[p - 1]; --p; }
            val[p] = x;
            idx[p] = i;
            thresh = val[K - 1];
        }
    }
    if (n <= 0 || !std::isfinite(val[0])) return 0;
    double pr[64], z = 0;
    for (int i = 0; i < n; ++i) {
        const double d = std::isfinite(val[i]) ? std::exp((static_cast<double>(val[i]) - val[0]) / eff_temp) : 0.0;
        pr[i] = std::isfinite(d) ? d : 0.0;
        z += pr[i];
    }
    if (!(z > 0.0) || !std::isfinite(z)) return idx[0];
    int cut = n;
    if (q.min_p > 0.0f) {   // relative to the best candidate (pr[0] == 1)
        int c2 = 1;
        while (c2 < n && pr[c2] >= q.min_p) ++c2;
        cut = std::min(cut, c2);
    }
    double acc = 0;
    if (q.top_p < 1.0f) for (int i = 0; i < cut; ++i) { acc += pr[i] / z; if (acc >= q.top_p) { cut = i + 1; break; } }
    double zc = 0;
    for (int i = 0; i < cut; ++i) zc += pr[i];
    if (!(zc > 0.0) || !std::isfinite(zc)) return idx[0];
    double r = std::uniform_real_distribution<double>(0, zc)(rng);
    for (int i = 0; i < cut; ++i) { r -= pr[i]; if (r <= 0) return idx[i]; }
    return idx[cut - 1];
}

// Pictures of a GEN request: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run and builds the M-RoPE table.
// Returns 1: a picture request (q.ids expanded, mp built, the IMG lines sent); 0: text; -1: an ERR line was sent and the request is over.
inline int pictures_prepare(const Q4Engine& E, const ServeCfg& cfg, GenReq& q, MmPrompt& mp) {
    const int img_tok = cfg.vision ? cfg.vision->cfg().image_token : 248056;
    if (!q.has_image && std::find(q.ids.begin(), q.ids.end(), img_tok) == q.ids.end()) return 0;
    if (!q.has_image) { proto("ERR image: 0 files for the image placeholders"); return -1; }
    if (!cfg.vision || !E.mm_enabled()) { proto("ERR image: this engine runs without its picture reader (start it with --vision Qwen4-35B-A3B-Vision.strata; pictures are off)"); return -1; }
    if (cfg.loop_passes >= 2 && q.loop_passes != 1) { proto("ERR image: pictures with the Loop are not supported yet (send loop_passes=1)"); return -1; }
    std::string ierr;
    if (!cfg.vision->build(q.ids, q.images, cfg.max_ctx, cfg.n_embd, mp, ierr)) { proto("ERR image: %s", ierr.c_str()); return -1; }
    for (size_t i = 0; i < mp.tokens.size(); ++i) proto("IMG %zu %d", i + 1, mp.tokens[i]);
    std::fprintf(stderr, "[vision] %zu picture(s), %zu picture rows, encoded in %.2f s (%s%s)\n", mp.tokens.size(), mp.D > 0 ? mp.emb.size() / static_cast<size_t>(mp.D) : size_t(0), mp.encode_ms / 1000.0,
                 cfg.vision->backend().c_str(), mp.any_cpu ? ", CPU for at least one" : "");
    q.ids = std::move(mp.ids);
    return 1;
}

// The device M-RoPE table for this request: a picture request's own; a text request puts the identity back when the last one left a picture's (the resident cells were rotated by that picture's
// positions: the caller then starts from an empty context).  `dirty` follows the table.  Returns true when the table was changed back (the caller drops its resident conversation).
inline bool mm_table_for(Q4Engine& E, bool mm_req, const MmPrompt& mp, bool& dirty, std::string& err, bool& failed) {
    failed = false;
    if (mm_req) {
        if (!E.set_mm_positions(mp.table.data(), static_cast<int>(mp.table.size() / 3), err)) { failed = true; return false; }
        dirty = true;
        return false;
    }
    if (dirty) {
        if (!E.set_mm_positions(nullptr, 0, err)) { failed = true; return false; }
        dirty = false;
        return true;
    }
    return false;
}

// the picture rows of the prefill chunk done .. done+n go to the engine's next forward() (rows of text tokens stay null)
inline void chunk_rows(Q4Engine& E, const MmPrompt& mp, int done, int n, std::vector<const float*>& crow) {
    if (done < 0 || n <= 0) { E.set_embd_rows(nullptr); return; }
    crow.assign(static_cast<size_t>(n), nullptr);
    bool any = false;
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(done + i);
        crow[static_cast<size_t>(i)] = idx < mp.row.size() ? mp.row[idx] : nullptr;
        any = any || crow[static_cast<size_t>(i)] != nullptr;
    }
    E.set_embd_rows(any ? crow.data() : nullptr);
}

}  // namespace serve_detail

// The serve loop; the engine is initialised (model loaded) and idle.  Returns the process exit code.
inline int q4_serve(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx;
    if (V <= 0 || max_ctx <= 1 || cfg.chunk <= 0) {
        proto("ERR invalid serve configuration (vocab=%d max_ctx=%d chunk=%d)", V, max_ctx, cfg.chunk);
        return 1;
    }
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=%s images=%d loop=%d%s%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks, cfg.mtp ? "mtp" : "off", cfg.vision && E.mm_enabled() ? 1 : 0, cfg.loop_passes >= 2 ? 1 : 0,
          cfg.loop_passes >= 2 ? (" loop_passes=" + std::to_string(cfg.loop_passes)).c_str() : "", cfg.extra_info.c_str());
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line, err;
    bool mm_dirty = false;     // the device M-RoPE table holds a picture request's positions
    bool res_bypass = false;   // the Loop mode the resident state was built in (a request of the other mode reads its prompt again)
    std::vector<int> tok;      // the tokens of the resident state (the last request's prompt and what it generated)
    int fed = 0;               // positions of tok whose KV / state is resident (== E.pos() when valid)
    std::vector<float> lg;
    std::vector<int> cnt;
    std::vector<const float*> crow;
    tok.reserve(static_cast<size_t>(std::min(max_ctx, 4096)));
    lg.reserve(static_cast<size_t>(V));
    cnt.reserve(256);
    if (cfg.vision && E.mm_enabled()) crow.reserve(static_cast<size_t>(cfg.chunk));
    const bool serve_dev_argmax = dev_argmax_enabled();
    const strata::core::PhaseSamplingState serve_env_phase = env_phase_sampling();
    std::random_device rd;
    std::mt19937_64 rng(rd());
    bool rng_explicit_seed = false;
    std::unique_ptr<SpecDecoder> spec;
    if (cfg.mtp) spec.reset(new SpecDecoder(E, *cfg.mtp, cfg.spec_k));
    if (spec && cfg.lookup.enabled()) {
        spec->set_lookup(cfg.lookup, static_cast<size_t>(max_ctx) + 4096);
        std::string werr;
        if (cfg.lookup.warm && !spec->warm(werr)) { proto("ERR lookup warm-up: %s", werr.c_str()); return 1; }
        std::fprintf(stderr, "q4-lite: host drafts on (lookup min match %d, max window %d, numeric digit0 %d)\n", cfg.lookup.min_match, cfg.lookup.max_t, cfg.lookup.digit0);
    }
    const int* const eos_p = cfg.eos.data();
    const size_t eos_n = cfg.eos.size();
    auto is_eos = [eos_p, eos_n](int t) noexcept {
        for (size_t i = 0; i < eos_n; ++i) if (eos_p[i] == t) return true;
        return false;
    };
    GenReq q;
    std::string perr;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        q.reset();
        perr.clear();
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false, std::memory_order_relaxed);
        // ---- pictures: one image=<path> key per <|image_pad|> placeholder (inside <|vision_start|> ... <|vision_end|>); the engine encodes them, expands the run, builds the M-RoPE table.  No prefix reuse, no MTP for such a request.
        const double t_pic0 = now_s();
        MmPrompt mp;
        bool mm_req = false;
        {
            const int pr = pictures_prepare(E, cfg, q, mp);
            if (pr < 0) continue;
            mm_req = pr > 0;
        }
        bool bypass = false;   // the owner's Loop: loop_passes=1 = the stock single pass, loop_passes=T (or none) = the loop
        if (q.loop_passes != 0) {
            if (q.loop_passes == 1) bypass = cfg.loop_passes >= 2;
            else if (q.loop_passes != cfg.loop_passes) { proto("ERR loop_passes: 1 or %d (the loaded --loop), got %d", cfg.loop_passes >= 2 ? cfg.loop_passes : 1, q.loop_passes); continue; }
        }
        if (!validate_prompt(q.ids, max_ctx, V)) continue;
        const int T0 = static_cast<int>(q.ids.size());
        if (q.seed) {
            rng.seed(q.seed);
            rng_explicit_seed = true;
        } else if (rng_explicit_seed) {
            rng.seed(rd());
            rng_explicit_seed = false;
        }
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        // ---- the M-RoPE table: a picture request has its own; the first text request after one puts the identity back and starts from an empty context (the resident cells were rotated by the picture's positions)
        { bool mf = false; if (mm_table_for(E, mm_req, mp, mm_dirty, err, mf)) { tok.clear(); fed = 0; } if (mf) { proto("ERR image: %s", err.c_str()); return 1; } }
        // ---- prefix reuse
        const int common = prefix_match_len(tok, q.ids);
        int start = 0;
        if (!mm_req && fed > 0 && E.pos() == fed && common >= fed && fed < T0) start = fed;   // the resident state is a prefix of this prompt (never for a picture request)
        if (start > 0 && bypass != res_bypass) start = 0;
        if (start == 0) {
            E.reset();
            fed = 0;
        }
        if (cfg.loop_passes >= 2) { E.set_loop_bypass(bypass); res_bypass = bypass; }
        if (spec) spec->resume_at(start);   // keeps the drafter only when it covers exactly the resident positions
        tok.assign(q.ids.begin(), q.ids.end());
        if (start > 0) proto("RESUME %d", start);

        // ---- prefill, in chunks
        const double t0 = mm_req ? t_pic0 : now_s();   // the prompt time of a picture request includes encoding the pictures
        int done = start;
        bool cancelled = false;
        int last_off = 0, last_n = 0;   // the last prefill chunk: the drafter's rows need it once the first token is known
        lg.clear();
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));   // the engine gathers the next chunk's PLE rows while the GPU runs this one
            if (mm_req) chunk_rows(E, mp, done, n, crow);   // the picture rows of this chunk replace the token embeddings
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &lg : nullptr, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            if (spec && !mm_req) {
                if (last) { last_off = done; last_n = n; }
                else if (!spec->chunk(q.ids.data() + done, n, done, q.ids[done + n], err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
            }
            done += n;
            fed = done;
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            if (!last && in.stop.load(std::memory_order_relaxed)) { cancelled = true; break; }
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            if (spec) spec->reset();
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=0 prefill_tps=%.1f", (fed - start) / std::max(1e-9, prompt_ms / 1000.0));
            proto("DONE 0 %d %.1f 0.0 cancel 0 0 %d 0 0", T0, prompt_ms, start);
            continue;
        }

        // ---- decode
        int made = 0;
        long spec_offered = 0, spec_accepted = 0;
        SpecStats sstats;   // this request's rounds: DONE reports offered / accepted drafts, SPEC the window statistics
        bool have_stats = false;
        strata::core::PhaseSamplingState phase = (q.think_temp >= 0.0f || q.answer_temp >= 0.0f)
            ? strata::core::PhaseSamplingState::from_params(q.think_temp, q.answer_temp, q.temperature, q.think_start_id, q.think_end_id)
            : serve_env_phase;
        if (phase.enabled) phase.init_from_prompt(tok);
        const bool dev_greedy = serve_dev_argmax &&
                                !q.has_penalty() && !phase.may_sample_stochastic(q.temperature);
        int dev_next = -1;
        const char* finish = "length";
        const double t1 = now_s();
        while (made < limit) {
            int next = -1;
            if (dev_greedy && dev_next >= 0) {
                if (dev_next >= V) { finish = "nonfinite"; break; }
                next = dev_next;
                dev_next = -1;
            } else {
                if (lg.size() < static_cast<size_t>(V) || !finite_row(lg.data(), V)) { finish = "nonfinite"; break; }
                apply_penalties(lg.data(), V, q, tok, cnt);
                next = pick(lg.data(), V, q, rng, phase.effective_temp(q.temperature));
            }
            tok.push_back(next);
            if (phase.enabled) phase.observe_token(next);
            ++made;
            proto_tok(next, /*flush=*/true);
            if (is_eos(next)) { finish = "stop"; break; }
            if (in.stop.load(std::memory_order_relaxed)) { finish = "cancel"; break; }
            if (made >= limit) break;
            if (spec && !mm_req && made == 1) {
                // speculative rounds for the rest of the request (the first token above came from the prefill logits through the normal sampler)
                const SpecSampling sp = make_spec_sampling(q);
                SpecDecoder::DecodeEnd end = SpecDecoder::DecodeEnd::Done;
                have_stats = true;
                if (!spec->start(q.ids.data() + last_off, last_n, last_off, next, err) ||
                    !spec->decode(tok, made, limit, sp, rng,
                                  [&](int t) {
                                      proto_tok(t, /*flush=*/false);
                                      if (is_eos(t)) { finish = "stop"; return false; }
                                      // PR #8500: a STOP ends the request after this window so kept tokens already in engine state are sent and the next request reuses the KV prefix
                                      if (in.stop.load(std::memory_order_relaxed)) finish = "cancel";
                                      return true;
                                  },
                                  [&]() { proto_flush(); if (in.stop.load(std::memory_order_relaxed)) { finish = "cancel"; return true; } return false; }, &sstats, end, err)) {
                    proto("ERR mtp: %s", err.c_str());
                    return 1;
                }
                proto_flush();
                for (int j = 0; j < 8; ++j) { spec_offered += sstats.tried[j]; spec_accepted += sstats.accepted[j]; }   // MTP windows (the default path: unchanged) ...
                spec_offered += sstats.ext_drafted; spec_accepted += sstats.ext_accepted;                                // ... plus the drafts of host windows (--lookup / --num-draft)
                fed = E.pos();
                if (end != SpecDecoder::DecodeEnd::NeedPlain) break;
                // no room for another window: feed the pending token and finish one token at a time
                if (!E.forward(&tok.back(), 1, 1, &lg, err)) {
                    proto("ERR forward: %s", err.c_str());
                    return 1;
                }
                fed = E.pos();
                continue;
            }
            int nxt_am = -1;
            if (!E.forward(&next, 1, 1, dev_greedy ? nullptr : &lg, err, dev_greedy ? &nxt_am : nullptr)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            dev_next = nxt_am;
            fed = E.pos();
        }
        const double decode_ms = (now_s() - t1) * 1000.0;
        if (std::strcmp(finish, "nonfinite") == 0) { tok.clear(); fed = 0; E.reset(); if (spec) spec->reset(); }   // drop the cached state: the next request reads its prompt from the start
        if (have_stats && sstats.rounds > 0)   // spec rounds of this request: tokens kept, window widths, tokens that came from host drafts ("forced"), per source rounds / drafted / accepted
            proto("SPEC rounds=%ld tokens=%ld width=%ld forced=%ld ext_rounds=%ld ext_drafted=%ld mtp_rounds=%ld mtp_drafted=%ld mtp_accepted=%ld lk_rounds=%ld lk_drafted=%ld lk_accepted=%ld num_rounds=%ld num_drafted=%ld num_accepted=%ld verify_ms=%.1f",
                  sstats.rounds, sstats.tokens, sstats.width_sum, sstats.ext_accepted, sstats.ext_rounds, sstats.ext_drafted, sstats.src_rounds[0], sstats.src_drafted[0], sstats.src_accepted[0],
                  sstats.src_rounds[1], sstats.src_drafted[1], sstats.src_accepted[1], sstats.src_rounds[2], sstats.src_drafted[2], sstats.src_accepted[2], sstats.verify_ms);
        if (have_stats && sstats.rounds > 0 && sstats.src_rounds[0] > 0) {   // MTP chain: acceptance per depth (accepted/tried over the MTP rounds, comma separated)
            char dbuf[256];
            size_t pos = 0;
            for (int j = 0; j < 8 && sstats.tried[j] > 0 && pos < sizeof(dbuf); ++j) {
                const int w = std::snprintf(dbuf + pos, sizeof(dbuf) - pos, "%s%ld/%ld", j ? "," : "", sstats.accepted[j], sstats.tried[j]);
                if (w <= 0) break;
                pos += std::min(static_cast<size_t>(w), sizeof(dbuf) - pos - 1);
            }
            dbuf[pos] = '\0';
            proto("SPEC2 depth=%s", dbuf);
        }
        proto("STAT prefetch_hit=0 h2d_mb_per_tok=%.2f ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.1f", cfg.h2d_mb_per_tok, made > 1 ? (made - 1) / std::max(1e-9, decode_ms / 1000.0) : 0.0,
              T0 - start > 0 ? (T0 - start) / std::max(1e-9, prompt_ms / 1000.0) : 0.0);
        proto("DONE %d %d %.1f %.1f %s %ld %ld %d 0 0", made, T0, prompt_ms, decode_ms, finish, spec_accepted, spec_offered, start);
    }
    return 0;
}

}  // namespace strata::q4lite
