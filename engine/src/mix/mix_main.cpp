// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_main.cpp
// End-to-end native RX 7800 XT (gfx1101) text generator for MIX1 v1 Qwen4-35B-A3B-mix-s.mix
// + Qwen4-35B-A3B-PLE-IQ4_NL.gguf, reusing q4lite's compiled GDN/QSA/HC/Router/PLE kernels.

#include "strata/core/hip_graph_bucket_planner.hpp"
#include "strata/core/mix1_gpu_model.hpp"
#include "strata/kernels/lm_head_lora.hpp"
#include "mix_gguf_lora.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_glue.hpp"
#include "q4_router.hpp"
#include "q4_spec.hpp"
#include "mix_auto_sam.hpp"
#include "mix_l2_pf.hpp"
#include "mix_prefill_workspace.hpp"
#include "mix_vram_guard.hpp"
#include "../kernels/hip/gfx1101_moe_smallbatch_bitmask_csr.cuh"
#include "mix_mtp_drafter.hpp"
#include "mix_spec_prob.hpp"
#include "mix_track1_4_runtime_facade.hpp"
#include "mix_desktop_cli_compat.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

// Dynamic std::getenv helpers (never static-cached so runtime/test env changes take effect).
bool is_ascii_space(char ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\f' || ch == '\v';
}

bool parse_env_i64(const char* raw, int64_t& out) noexcept {
    if (!raw || raw[0] == '\0') return false;
    const char* p = raw;
    while (*p && is_ascii_space(*p)) ++p;
    if (*p == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(p, &end, 10);
    if (errno != 0 || end == p) return false;
    while (*end && is_ascii_space(*end)) ++end;
    if (*end != '\0') return false;
    out = static_cast<int64_t>(v);
    return true;
}

bool parse_env_f32(const char* raw, float& out) noexcept {
    if (!raw || raw[0] == '\0') return false;
    const char* p = raw;
    while (*p && is_ascii_space(*p)) ++p;
    if (*p == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(p, &end);
    if (errno != 0 || end == p || !std::isfinite(v)) return false;
    while (*end && is_ascii_space(*end)) ++end;
    if (*end != '\0') return false;
    out = v;
    return true;
}

bool env_str_equals_ci(const char* raw, const char* lower_target) noexcept {
    if (!raw || !lower_target) return false;
    while (*raw && is_ascii_space(*raw)) ++raw;
    while (*lower_target) {
        if (*raw == '\0') return false;
        const unsigned char c = static_cast<unsigned char>(*raw++);
        const char lc = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
        if (lc != *lower_target++) return false;
    }
    while (*raw && is_ascii_space(*raw)) ++raw;
    return *raw == '\0';
}

bool parse_env_truthy_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    if (raw[0] == '1' && raw[1] == '\0') return true;
    int64_t iv = 0;
    if (parse_env_i64(raw, iv)) return iv != 0;
    return env_str_equals_ci(raw, "true") || env_str_equals_ci(raw, "on") || env_str_equals_ci(raw, "yes");
}

bool parse_env_falsy_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return false;
    if (raw[0] == '0' && raw[1] == '\0') return true;
    int64_t iv = 0;
    if (parse_env_i64(raw, iv)) return iv == 0;
    return env_str_equals_ci(raw, "false") || env_str_equals_ci(raw, "off") || env_str_equals_ci(raw, "no");
}

bool env_flag_enabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return parse_env_truthy_str(v);
}

bool env_flag_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return true;
    return !parse_env_falsy_str(v);
}

size_t env_safe_cap_mib(size_t default_cap) noexcept {
    size_t cap = default_cap;
    int64_t v = 0;
    if (parse_env_i64(std::getenv("STRATA_HIP_SAFE_CAP_MIB"), v) && v >= 4096) {
        cap = static_cast<size_t>(v);
    }
    return cap;
}

template <typename Fn>
hipGraphExec_t capture_hip_graph(hipStream_t st, Fn&& body_fn, const char* tag) {
    check_hip(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal), tag);
    hipGraph_t g = nullptr;
    try {
        body_fn();
    } catch (...) {
        (void)hipStreamEndCapture(st, &g);
        if (g) (void)hipGraphDestroy(g);
        throw;
    }
    const hipError_t end_err = hipStreamEndCapture(st, &g);
    if (end_err != hipSuccess || !g) {
        if (g) (void)hipGraphDestroy(g);
        check_hip(end_err != hipSuccess ? end_err : hipErrorInvalidValue, tag);
    }
    hipGraphExec_t inst = nullptr;
    const hipError_t inst_err = hipGraphInstantiate(&inst, g, nullptr, nullptr, 0);
    if (g) (void)hipGraphDestroy(g);
    check_hip(inst_err, tag);
    return inst;
}

void read_vmstat_swap(uint64_t& pswpin, uint64_t& pswpout) {
    pswpin = 0;
    pswpout = 0;
    std::FILE* f = std::fopen("/proc/vmstat", "r");
    if (!f) return;
    char line[256];
    bool found_in = false;
    bool found_out = false;
    while ((!found_in || !found_out) && std::fgets(line, sizeof(line), f)) {
        if (!found_in && std::strncmp(line, "pswpin ", 7) == 0) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(line + 7, &end, 10);
            if (end != line + 7) {
                pswpin = static_cast<uint64_t>(v);
                found_in = true;
            }
        } else if (!found_out && std::strncmp(line, "pswpout ", 8) == 0) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(line + 8, &end, 10);
            if (end != line + 8) {
                pswpout = static_cast<uint64_t>(v);
                found_out = true;
            }
        }
    }
    std::fclose(f);
}

// GPT-2 / Qwen byte-level BPE unicode codepoint -> raw byte decoder (O(1) flat table, zero heap alloc).
struct BpeByteDecoder {
    std::array<int16_t, 512> u2b{};

    BpeByteDecoder() noexcept {
        u2b.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) {
            direct[static_cast<size_t>(b)] = true;
            u2b[static_cast<size_t>(b)] = static_cast<int16_t>(b);
        }
        for (int b = 0xA1; b <= 0xAC; ++b) {
            direct[static_cast<size_t>(b)] = true;
            u2b[static_cast<size_t>(b)] = static_cast<int16_t>(b);
        }
        for (int b = 0xAE; b <= 0xFF; ++b) {
            direct[static_cast<size_t>(b)] = true;
            u2b[static_cast<size_t>(b)] = static_cast<int16_t>(b);
        }
        size_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            if (!direct[static_cast<size_t>(b)]) {
                u2b[next_cp++] = static_cast<int16_t>(b);
            }
        }
    }

    void decode_token_into(std::string_view tok, std::string& out) const {
        out.clear();
        if (out.capacity() < tok.size()) out.reserve(tok.size());
        size_t i = 0;
        const size_t n = tok.size();
        while (i < n) {
            const size_t start = i;
            uint32_t cp = 0;
            const uint8_t c0 = static_cast<uint8_t>(tok[i]);
            if (c0 < 0x80) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(tok[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
                cp = ((c0 & 0x07u) << 18) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<uint8_t>(tok[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(tok[i + 3]) & 0x3Fu);
                i += 4;
            } else {
                out.push_back(static_cast<char>(c0));
                i += 1;
                continue;
            }
            if (cp < u2b.size() && u2b[cp] >= 0) {
                out.push_back(static_cast<char>(u2b[cp]));
            } else {
                out.append(tok.data() + start, i - start);
            }
        }
    }

    std::string decode_token(std::string_view tok) const {
        std::string out;
        decode_token_into(tok, out);
        return out;
    }
};

std::vector<int32_t> parse_csv_ids(std::string_view s) {
    constexpr long kMaxVocabId = 248320;
    std::vector<int32_t> out;
    if (s.empty()) return out;
    size_t est = 1;
    for (char ch : s) {
        if (ch == ',') ++est;
    }
    out.reserve(est);
    size_t start = 0;
    while (start <= s.size()) {
        const size_t comma = s.find(',', start);
        const std::string_view tok =
            (comma == std::string_view::npos) ? s.substr(start) : s.substr(start, comma - start);
        if (!tok.empty()) {
            size_t p = 0;
            while (p < tok.size() && is_ascii_space(tok[p])) ++p;
            if (p >= tok.size()) return {};
            long val = 0;
            const char* first = tok.data() + p;
            const char* last = tok.data() + tok.size();
            const auto [ptr, ec] = std::from_chars(first, last, val, 10);
            if (ec != std::errc{} || ptr != last || val < 0 || val >= kMaxVocabId) {
                return {};
            }
            out.push_back(static_cast<int32_t>(val));
        }
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return out;
}

struct MixRuntime {
    static constexpr int kLayers = 40;
    static constexpr int kD = 2048;
    static constexpr int kHc = 4;
    static constexpr int kHD = kHc * kD;  // 8192
    static constexpr int kHcRank = 256;
    static constexpr int kNExp = 256;
    static constexpr int kTopK = 8;
    static constexpr int kIMoe = 512;
    static constexpr int kIShared = 512;
    static constexpr int kV = 248320;
    static constexpr int kPleDim = 2048;
    static constexpr int kPleConvK = 4;
    static constexpr int kNgram = 3;
    static constexpr int kMaxN = 5;
    static constexpr float kEps = 1e-6f;

    struct DecodeStepEnvSnapshot {
        int topk_mid = -1;     // valid if 2..kTopK
        int topk_cap = kTopK;  // 2..kTopK
        float mass_th = 0.0f;
        int mass_min_k = 4;
        bool gdn_commit_state_only = true;

        static DecodeStepEnvSnapshot capture() noexcept {
            DecodeStepEnvSnapshot s;
            int64_t km = 0;
            if (parse_env_i64(std::getenv("STRATA_MIX_TOPK_MID"), km) && km >= 2 && km <= kTopK) {
                s.topk_mid = static_cast<int>(km);
            }
            if (s.topk_mid < 0) {
                int64_t k = 0;
                if (parse_env_i64(std::getenv("STRATA_MIX_TOPK_CAP"), k) && k >= 2 && k <= kTopK) {
                    s.topk_cap = static_cast<int>(k);
                }
            }
            float th = 0.0f;
            if (parse_env_f32(std::getenv("STRATA_MIX_TOPK_MASS"), th) && th > 0.0f && th < 0.9999f) {
                s.mass_th = th;
                int64_t mk = 0;
                if (parse_env_i64(std::getenv("STRATA_MIX_TOPK_MASS_MIN"), mk) && mk > 0 &&
                    mk <= std::numeric_limits<int>::max()) {
                    s.mass_min_k = static_cast<int>(mk);
                }
            }
            s.gdn_commit_state_only = env_flag_default_on("STRATA_Q4_GDN_COMMIT_STATE_ONLY");
            return s;
        }

        int top_k_for_layer(int layer_idx) const noexcept {
            if (topk_mid >= 2 && topk_mid <= kTopK) {
                return (layer_idx >= 6 && layer_idx <= 35) ? topk_mid : kTopK;
            }
            return topk_cap;
        }

        uint64_t signature() const noexcept {
            uint32_t th_bits = 0;
            std::memcpy(&th_bits, &mass_th, sizeof(th_bits));
            uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(topk_mid + 1));
            h = (h << 8u) | static_cast<uint64_t>(static_cast<uint32_t>(topk_cap) & 0xFFu);
            h = (h << 8u) | static_cast<uint64_t>(static_cast<uint32_t>(mass_min_k) & 0xFFu);
            h = (h << 1u) | (gdn_commit_state_only ? 1ULL : 0ULL);
            h ^= (static_cast<uint64_t>(th_bits) << 24u);
            return h;
        }
    };

    strata::core::Mix1GpuModel model;
    std::unique_ptr<strata::kernels::PleTable> ple_table;
    strata::q4lite::PleHash ple_hash;
    int32_t ple_ctx[2] = {248044, 248044};
    bool has_ple = false;

    strata::q4lite::GdnShape gdn_shape{};
    strata::q4lite::AttnShape attn_shape{};
    int max_ctx = 4096;

    // Mixer states & scratch
    uint8_t* d_gdn_state_buf = nullptr;
    uint8_t* d_gdn_scratch_buf = nullptr;
    uint8_t* d_attn_state_buf = nullptr;
    std::vector<uint8_t*> d_kv_vram_bufs;
    std::vector<uint8_t*> h_kv_pinned_bufs;
    bool kv_hybrid_enabled = false;
    bool kv_cold_q4_enabled = false;
    int kv_hybrid_vram_layers = -1; // -1 = auto by safe cap, 0..10 = explicit override
    uint8_t* d_attn_scratch_buf = nullptr;
    strata::q4lite::GdnState gdn_states[kLayers];
    strata::q4lite::GdnScratch gdn_scratch{};
    strata::q4lite::AttnState attn_states[kLayers];
    strata::q4lite::AttnScratch attn_scratch{};
    uint8_t* d_attn_dec_buf = nullptr;
    strata::q4lite::AttnDecodeDev attn_dec_dev{};

    // Speculative verify buffers (allocated when enable_spec == true)
    uint8_t* d_gdn_vb_buf = nullptr;
    uint8_t* d_attn_vb_buf = nullptr;
    uint8_t* d_attn_win_buf = nullptr;
    strata::q4lite::GdnVerifyBuf gdn_vb[kLayers];
    strata::q4lite::AttnVerifyBuf attn_vb[kLayers];
    strata::q4lite::AttnWinDev attn_win_dev{};
    int32_t* d_win_ids = nullptr;
    int32_t* d_spec_out = nullptr;
    int32_t* d_keep = nullptr;
    int32_t* h_win_ids_pinned = nullptr;
    int32_t* h_spec_out_pinned = nullptr;
    int32_t* h_keep_pinned = nullptr;
    bool spec_enabled = false;
    hipGraphExec_t verify_graph_exec[kMaxN + 1] = {};
    bool verify_warmed[kMaxN + 1] = {};
    uint64_t verify_graph_sig[kMaxN + 1] = {};
    hipGraphExec_t verify_body_graph_exec[kMaxN + 1] = {};
    bool verify_body_warmed[kMaxN + 1] = {};
    uint64_t verify_body_graph_sig[kMaxN + 1] = {};
    hipGraphExec_t commit_graph_exec[kMaxN + 1] = {};
    bool commit_warmed[kMaxN + 1] = {};
    uint64_t commit_graph_sig[kMaxN + 1] = {};

    bool use_graph = false;
    hipGraphExec_t decode_graph_exec = nullptr;
    bool decode_warmed = false;
    uint64_t decode_graph_sig = 0;

    // Quantization- & model-agnostic sequence-length bucketed HIP/CUDA graph cache
    // (opt-in via dynamic STRATA_UNIVERSAL_GRAPH_BUCKETS=1, default OFF).
    struct UniversalGraphBucketKey {
        uint8_t mode_tag = 0;        // 0=decode, 1=verify_commit, 2=verify_body, 3=commit_only
        uint8_t kv_format = 0;       // runtime KV format (fp16, int8, k8v4, q4; never fp8)
        uint16_t batch_n = 1;        // active token batch/window size
        uint32_t kv_bucket = 64;     // power-of-two / stepped KV-sequence-length bucket
        uint64_t topology_sig = 0;   // model/quant/LoRA/fusion/topk topology hash

        bool operator==(const UniversalGraphBucketKey& rhs) const noexcept {
            return mode_tag == rhs.mode_tag &&
                   kv_format == rhs.kv_format &&
                   batch_n == rhs.batch_n &&
                   kv_bucket == rhs.kv_bucket &&
                   topology_sig == rhs.topology_sig;
        }
    };

    struct UniversalGraphBucketCache {
        static constexpr size_t kDefaultMaxBuckets = 16;
        static constexpr size_t kHardMaxBuckets = 64;

        struct Entry {
            UniversalGraphBucketKey key{};
            bool warmed = false;
            hipGraphExec_t exec = nullptr;
            uint64_t last_used_tick = 0;
            uint64_t replay_count = 0;
        };

        std::vector<Entry> entries;
        uint64_t tick = 0;
        uint64_t generation = 0;
        uint64_t captures = 0;
        uint64_t replays = 0;
        uint64_t evictions = 0;

        static bool env_truthy(const char* raw) noexcept {
            return parse_env_truthy_str(raw);
        }

        static bool enabled() noexcept {
            // Dynamic std::getenv evaluation (never static-const cached) + hard safety invariants.
            if (!env_truthy(std::getenv("STRATA_UNIVERSAL_GRAPH_BUCKETS"))) return false;
            if (!strata::core::hip_graph_bucket_hc_q8_invariant_ok()) return false;
            if (!strata::core::hip_graph_bucket_kv_fp8_invariant_ok()) return false;
            return true;
        }

        static size_t max_buckets() noexcept {
            int64_t v = 0;
            if (!parse_env_i64(std::getenv("STRATA_UNIVERSAL_GRAPH_MAX_BUCKETS"), v) || v <= 0) {
                return kDefaultMaxBuckets;
            }
            return static_cast<size_t>(std::min<int64_t>(v, static_cast<int64_t>(kHardMaxBuckets)));
        }

        static uint32_t quantize_kv_bucket(int kv_len, int max_ctx_limit) noexcept {
            const uint32_t clamped = static_cast<uint32_t>(std::max(1, kv_len));
            uint32_t chosen = 0u;
            for (uint32_t s : strata::core::kHipGraphBucketDefaultKvLengths) {
                if (clamped <= s) {
                    chosen = s;
                    break;
                }
            }
            if (chosen == 0u) {
                if (clamped <= 262144u) {
                    chosen = 262144u;
                } else if (clamped >= 0xFFFF0000u) {
                    chosen = 0xFFFF0000u;
                } else {
                    chosen = ((clamped + 65535u) / 65536u) * 65536u;
                }
            }
            if (max_ctx_limit > 0 && clamped <= static_cast<uint32_t>(max_ctx_limit)) {
                chosen = std::min(chosen, static_cast<uint32_t>(max_ctx_limit));
            }
            return chosen;
        }

        static uint64_t hash_mix(uint64_t seed, uint64_t v) noexcept {
            seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6u) + (seed >> 2u);
            return seed;
        }

        bool has_captured_graphs() const noexcept {
            for (const auto& e : entries) {
                if (e.exec != nullptr) return true;
            }
            return false;
        }

        void invalidate(hipStream_t st) {
            if (entries.empty()) {
                ++generation;
                return;
            }
            if (st && has_captured_graphs()) {
                (void)hipStreamSynchronize(st);
            }
            for (auto& e : entries) {
                if (e.exec) {
                    (void)hipGraphExecDestroy(e.exec);
                    e.exec = nullptr;
                }
            }
            entries.clear();
            ++generation;
        }

        template <typename Fn>
        void run_or_capture(const UniversalGraphBucketKey& key, hipStream_t st, Fn&& body_fn, const char* tag) {
            for (auto& e : entries) {
                if (e.key == key) {
                    e.last_used_tick = ++tick;
                    if (!e.warmed) {
                        body_fn();
                        e.warmed = true;
                        return;
                    }
                    if (!e.exec) {
                        e.exec = capture_hip_graph(st, std::forward<Fn>(body_fn), tag);
                        ++captures;
                    }
                    check_hip(hipGraphLaunch(e.exec, st), tag);
                    ++e.replay_count;
                    ++replays;
                    return;
                }
            }
            const size_t cap = max_buckets();
            bool synced_for_evict = false;
            while (entries.size() >= cap && !entries.empty()) {
                size_t lru_idx = 0;
                for (size_t i = 1; i < entries.size(); ++i) {
                    if (entries[i].last_used_tick < entries[lru_idx].last_used_tick) {
                        lru_idx = i;
                    }
                }
                if (entries[lru_idx].exec) {
                    if (st && !synced_for_evict) {
                        (void)hipStreamSynchronize(st);
                        synced_for_evict = true;
                    }
                    (void)hipGraphExecDestroy(entries[lru_idx].exec);
                    entries[lru_idx].exec = nullptr;
                }
                entries[lru_idx] = entries.back();
                entries.pop_back();
                ++evictions;
            }
            body_fn();
            if (entries.capacity() < cap) entries.reserve(cap);
            Entry ne{};
            ne.key = key;
            ne.warmed = true;
            ne.exec = nullptr;
            ne.last_used_tick = ++tick;
            entries.push_back(ne);
        }

        ~UniversalGraphBucketCache() {
            for (auto& e : entries) {
                if (e.exec) {
                    (void)hipGraphExecDestroy(e.exec);
                    e.exec = nullptr;
                }
            }
            entries.clear();
        }
    };

    UniversalGraphBucketCache universal_graph_buckets;

    // Per-step activations (N = 1..kMaxN)
    float* d_embed = nullptr;    // [N * D]
    float* d_h = nullptr;        // [N * HD]
    float* d_hn = nullptr;       // [N * HD]
    float* d_t = nullptr;        // [N * hc_rank]
    float* d_raw = nullptr;      // [N * hc]
    float* d_x = nullptr;        // [N * D]
    float* d_xr = nullptr;       // [N * D]
    float* d_y = nullptr;        // [N * D]
    float* d_qkv = nullptr;      // [N * 8192]
    float* d_z = nullptr;        // [N * 4096]
    float* d_a = nullptr;        // [N * 32]
    float* d_b = nullptr;        // [N * 32]
    float* d_mix_out = nullptr;  // [N * 4096]
    float* d_mix_rot = nullptr;  // [N * 4096]
    float* d_k = nullptr;        // [N * 512]
    float* d_v = nullptr;        // [N * 512]
    float* d_ixqk = nullptr;     // [N * 640]
    float* d_rlog = nullptr;     // [N * 256]
    float* d_rw = nullptr;       // [N * 8]
    float* d_sg = nullptr;       // [N]
    int* d_ridx = nullptr;       // [N * 8]
    unsigned int* d_rctr = nullptr;  // [N]
    float* d_gu = nullptr;       // [N * 8 * 1024]
    float* d_hrot = nullptr;     // [N * 8 * 512]
    float* d_moe_out = nullptr;  // [N * D]
    float* d_down_tmp = nullptr; // [N * 8 * D] for deduplicated batched MoE / MoE LoRA
    strata::kernels::Mix1DedupPlan* d_dedup_plan = nullptr;
    bool use_dedup_moe = false;
    bool use_fuse_dense_proj = false;
    bool use_micro_fuse = false;
    bool use_pf_fuse = false;
    strata::mix::MixL2PfConfig l2pf_cfg{};
    strata::kernels::L2PrefetchSet l2pf_sets[kLayers]{};
    float* d_sh_g = nullptr;     // [N * 512]
    float* d_sh_u = nullptr;     // [N * 512]
    float* d_sh_a = nullptr;     // [N * 512]
    float* d_sh_ar = nullptr;    // [N * 512]
    float* d_sh_y = nullptr;     // [N * D]
    float* d_logits = nullptr;   // [N * V]
    int* d_argmax = nullptr;     // [N]

    // Optional stacked GPU LoRAs (.gguf Q8_0/FP16 or .lhl FP16, default OFF)
    struct DenseLoraGpu {
        uint16_t* A = nullptr;
        uint16_t* B = nullptr;
        bool is_q8_0 = false;
        uint8_t* A_q8 = nullptr;
        uint8_t* B_q8 = nullptr;
        int n_exp = 0;
        int rank = 0;
        float scale = 0.0f;
        float base_ratio = 1.0f;
        int adapter_id = -1;
    };
    std::vector<DenseLoraGpu> lm_head_loras;
    std::vector<uint16_t*> lora_gpu_allocs;  // owns all uploaded FP16 LoRA A/B device buffers
    std::vector<void*> lora_gpu_raw_allocs;  // owns all uploaded Q8_0 LoRA raw byte device buffers
    // First lm_head LoRA alias (for MTP drafter attachment)
    uint16_t* d_lora_A = nullptr;
    uint16_t* d_lora_B = nullptr;
    float* d_lora_z = nullptr;
    int lora_z_cap = 0;
    int lora_rank = 0;
    float lora_eff_scale = 0.0f;
    double lora_mib = 0.0;
    int loaded_lora_count = 0;
    struct LoadedLoraMeta {
        std::string path;
        float scale = 0.0f;
        int max_rank = 0;
        int tensor_count = 0;
    };
    std::vector<LoadedLoraMeta> loaded_loras;

    // Optional multi-layer stacked GGUF LoRAs (all Qwen4 mix-s dense targets + MoE down_exps)
    struct LayerLoraGpu {
        std::vector<DenseLoraGpu> attn_q;
        std::vector<DenseLoraGpu> attn_k;
        std::vector<DenseLoraGpu> attn_v;
        std::vector<DenseLoraGpu> gdn_qkv;
        std::vector<DenseLoraGpu> gdn_z;
        std::vector<DenseLoraGpu> attn_out;
        std::vector<DenseLoraGpu> sh_gate;
        std::vector<DenseLoraGpu> sh_up;
        std::vector<DenseLoraGpu> sh_down;
        std::vector<DenseLoraGpu> moe_gate;
        std::vector<DenseLoraGpu> moe_up;
        std::vector<DenseLoraGpu> moe_down;
        bool shared_a_pair = false;

        template <typename Fn>
        void for_each_vec(Fn&& fn) {
            fn(attn_q); fn(attn_k); fn(attn_v);
            fn(gdn_qkv); fn(gdn_z); fn(attn_out);
            fn(sh_gate); fn(sh_up); fn(sh_down);
            fn(moe_gate); fn(moe_up); fn(moe_down);
        }

        template <typename Fn>
        void for_each_vec(Fn&& fn) const {
            fn(attn_q); fn(attn_k); fn(attn_v);
            fn(gdn_qkv); fn(gdn_z); fn(attn_out);
            fn(sh_gate); fn(sh_up); fn(sh_down);
            fn(moe_gate); fn(moe_up); fn(moe_down);
        }
    };
    std::vector<LayerLoraGpu> layer_loras;
    float* d_layer_lora_z = nullptr;   // [kMaxN * layer_lora_z_cap] on stream
    float* d_layer_lora_z2 = nullptr;  // [kMaxN * layer_lora_z_cap] on stream2 (no stream race)
    int layer_lora_z_cap = 0;
    int max_lora_rank = 0;
    bool has_layer_lora = false;

    // PLE device buffers
    float* d_ple_emb = nullptr;  // [N * 2048]
    float* d_ple_key = nullptr;  // [N * 8192]
    float* d_ple_kn = nullptr;   // [N * 8192]
    float* d_ple_qn = nullptr;   // [N * 8192]
    float* d_ple_val = nullptr;  // [N * 2048]
    float* d_ple_gv = nullptr;   // [N * 8192]
    float* d_ple_gvn = nullptr;  // [N * 8192]
    float* d_ple_hist = nullptr; // [8192 * 9]
    float* d_ple_tmp = nullptr;  // [8192 * 9]

    float* h_embed_pinned = nullptr;
    float* h_ple_pinned = nullptr;
    int* h_argmax_pinned = nullptr;

    hipStream_t stream = nullptr;
    hipStream_t stream2 = nullptr;
    hipblasHandle_t pf_blas = nullptr;
    hipEvent_t ev_fork = nullptr;
    hipEvent_t ev_join = nullptr;
    hipEvent_t ev_step_h2d = nullptr;
    bool step_h2d_inflight = false;
    int pos = 0;
    std::string runtime_err_;

    void reset() {
        for (int l = 0; l < kLayers; ++l) {
            if (!model.layers()[l].is_qsa) {
                strata::q4lite::gdn_state_reset(gdn_shape, gdn_states[l], stream);
            } else {
                strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
            }
        }
        if (d_ple_hist) {
            check_hip(hipMemsetAsync(d_ple_hist, 0, sizeof(float) * 8192 * 9, stream), "reset ple_hist");
        }
        ple_ctx[0] = 248044;
        ple_ctx[1] = 248044;
        pos = 0;
        step_h2d_inflight = false;
        check_hip(hipStreamSynchronize(stream), "reset sync");
        universal_graph_buckets.invalidate(stream);
    }

    void invalidate_graphs() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (decode_graph_exec) {
            (void)hipGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        decode_warmed = false;
        decode_graph_sig = 0;
        for (int i = 0; i <= kMaxN; ++i) {
            auto reset_exec = [](hipGraphExec_t& ex, bool& warmed, uint64_t& sig) {
                if (ex) { (void)hipGraphExecDestroy(ex); ex = nullptr; }
                warmed = false;
                sig = 0;
            };
            reset_exec(verify_graph_exec[i], verify_warmed[i], verify_graph_sig[i]);
            reset_exec(verify_body_graph_exec[i], verify_body_warmed[i], verify_body_graph_sig[i]);
            reset_exec(commit_graph_exec[i], commit_warmed[i], commit_graph_sig[i]);
        }
        universal_graph_buckets.invalidate(nullptr);
    }

    uint64_t universal_graph_topology_sig(int kv_fmt, const DecodeStepEnvSnapshot& env_snap) const noexcept {
        uint64_t h = 0x517cc1b727220a95ULL;
        h = UniversalGraphBucketCache::hash_mix(h, universal_graph_buckets.generation);
        const uint64_t flags =
            (has_ple ? 1ULL : 0ULL) |
            (use_fuse_dense_proj ? 2ULL : 0ULL) |
            (use_micro_fuse ? 4ULL : 0ULL) |
            (use_dedup_moe ? 8ULL : 0ULL) |
            (has_layer_lora ? 16ULL : 0ULL) |
            (!lm_head_loras.empty() ? 32ULL : 0ULL) |
            (l2pf_cfg.enabled() ? 64ULL : 0ULL);
        h = UniversalGraphBucketCache::hash_mix(h, flags);
        h = UniversalGraphBucketCache::hash_mix(h, static_cast<uint64_t>(loaded_lora_count));
        h = UniversalGraphBucketCache::hash_mix(h, static_cast<uint64_t>(max_lora_rank));
        h = UniversalGraphBucketCache::hash_mix(h, static_cast<uint64_t>(kv_fmt));
        h = UniversalGraphBucketCache::hash_mix(h, env_snap.signature());
        return h;
    }

    template <typename Fn>
    void run_or_capture_bucketed_graph(uint8_t mode_tag, int batch_n, int kv_len,
                                       const DecodeStepEnvSnapshot& env_snap,
                                       bool& fallback_warmed, hipGraphExec_t& fallback_exec,
                                       uint64_t& fallback_sig,
                                       Fn&& body_fn, const char* tag) {
        const int kv_fmt = strata::q4lite::attn_kv_format();
        const uint64_t topo_sig = universal_graph_topology_sig(kv_fmt, env_snap);
        if (UniversalGraphBucketCache::enabled() && kv_fmt != strata::q4lite::kKvFp8) {
            UniversalGraphBucketKey key{};
            key.mode_tag = mode_tag;
            key.kv_format = static_cast<uint8_t>(kv_fmt & 0xFF);
            key.batch_n = static_cast<uint16_t>(std::clamp(batch_n, 1, 65535));
            key.kv_bucket = UniversalGraphBucketCache::quantize_kv_bucket(kv_len, max_ctx);
            key.topology_sig = topo_sig;
            universal_graph_buckets.run_or_capture(key, stream, std::forward<Fn>(body_fn), tag);
            return;
        }
        if (fallback_sig != topo_sig) {
            if (fallback_exec) {
                if (stream) (void)hipStreamSynchronize(stream);
                (void)hipGraphExecDestroy(fallback_exec);
                fallback_exec = nullptr;
            }
            fallback_warmed = false;
        }
        if (!fallback_warmed) {
            body_fn();
            fallback_warmed = true;
            fallback_sig = topo_sig;
            return;
        }
        if (!fallback_exec) {
            fallback_exec = capture_hip_graph(stream, std::forward<Fn>(body_fn), tag);
            fallback_sig = topo_sig;
        }
        check_hip(hipGraphLaunch(fallback_exec, stream), tag);
    }

#include "mix_runtime_init.inl"
#include "mix_runtime_decode.inl"
#include "mix_runtime_prefill.inl"

    ~MixRuntime() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (stream2) (void)hipStreamSynchronize(stream2);
        universal_graph_buckets.invalidate(nullptr);
        for (int i = 0; i <= kMaxN; ++i) {
            if (verify_graph_exec[i]) (void)hipGraphExecDestroy(verify_graph_exec[i]);
            if (verify_body_graph_exec[i]) (void)hipGraphExecDestroy(verify_body_graph_exec[i]);
            if (commit_graph_exec[i]) (void)hipGraphExecDestroy(commit_graph_exec[i]);
        }
        if (decode_graph_exec) (void)hipGraphExecDestroy(decode_graph_exec);
        if (ev_step_h2d) (void)hipEventDestroy(ev_step_h2d);
        if (ev_fork) (void)hipEventDestroy(ev_fork);
        if (ev_join) (void)hipEventDestroy(ev_join);
        if (pf_blas) { (void)hipblasDestroy(pf_blas); pf_blas = nullptr; }
        if (stream2) (void)hipStreamDestroy(stream2);
        if (stream) (void)hipStreamDestroy(stream);
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        freep(d_gdn_state_buf); freep(d_gdn_scratch_buf);
        freep(d_attn_state_buf); freep(d_attn_scratch_buf); freep(d_attn_dec_buf);
        for (auto* p : d_kv_vram_bufs) { if (p) (void)hipFree(p); }
        for (auto* p : h_kv_pinned_bufs) { if (p) (void)hipHostFree(p); }
        freep(d_gdn_vb_buf); freep(d_attn_vb_buf); freep(d_attn_win_buf);
        freep(d_win_ids);
        if (d_spec_out) {
            freep(d_spec_out);
            d_argmax = nullptr;
            d_keep = nullptr;
        } else {
            freep(d_keep);
        }
        if (h_win_ids_pinned) (void)hipHostFree(h_win_ids_pinned);
        if (h_spec_out_pinned) {
            (void)hipHostFree(h_spec_out_pinned);
            h_spec_out_pinned = nullptr;
            h_argmax_pinned = nullptr;
            h_keep_pinned = nullptr;
        } else if (h_keep_pinned) {
            (void)hipHostFree(h_keep_pinned);
        }
        freep(d_embed); freep(d_h); freep(d_hn); freep(d_t); freep(d_raw);
        freep(d_x); freep(d_xr); freep(d_y);
        freep(d_qkv); freep(d_z); freep(d_a); freep(d_b); freep(d_mix_out); freep(d_mix_rot);
        freep(d_k); freep(d_v); freep(d_ixqk);
        freep(d_rlog); freep(d_rw); freep(d_sg); freep(d_ridx); freep(d_rctr);
        freep(d_gu); freep(d_hrot); freep(d_moe_out); freep(d_down_tmp); freep(d_dedup_plan);
        freep(d_sh_g); freep(d_sh_u); freep(d_sh_a); freep(d_sh_ar); freep(d_sh_y);
        freep(d_logits); freep(d_argmax);
        for (auto* ptr : lora_gpu_allocs) { if (ptr) (void)hipFree(ptr); }
        lora_gpu_allocs.clear();
        for (auto* ptr : lora_gpu_raw_allocs) { if (ptr) (void)hipFree(ptr); }
        lora_gpu_raw_allocs.clear();
        d_lora_A = nullptr; d_lora_B = nullptr;
        freep(d_lora_z); freep(d_layer_lora_z); freep(d_layer_lora_z2);
        freep(d_ple_emb); freep(d_ple_key); freep(d_ple_kn); freep(d_ple_qn);
        freep(d_ple_val); freep(d_ple_gv); freep(d_ple_gvn); freep(d_ple_hist); freep(d_ple_tmp);
        if (h_embed_pinned) (void)hipHostFree(h_embed_pinned);
        if (h_ple_pinned) (void)hipHostFree(h_ple_pinned);
        if (h_argmax_pinned) (void)hipHostFree(h_argmax_pinned);
        strata::q4lite::attn_global_release();
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string mix_path;
    std::string ple_path;
    std::string ple_io_mode = "auto";  // direct | mmap | ram | auto
    std::string mtp_path;
    std::vector<strata::mix::GgufLoraSpec> lora_specs;
    std::string lora_info_path;
    float pending_lora_scale = 1.0f;
    bool has_pending_lora_scale = false;
    std::string ids_csv;
    std::string ids_file;
    int max_tokens = 64;
    int max_ctx = 4096;
    int prefill_chunk = -1;
    bool prefill_chunk_explicit = false;
    int prefill_repeat = 0;
    int spec_k = 0;
    bool spec_auto = false;
    uint64_t cap_mib = 0;
    bool debug = false;
    bool use_graph = false;
    std::string kv_name = "fp16";
    bool kv_hybrid = false;
    bool kv_cold_q4 = false;
    int kv_hybrid_vram_layers = -1;
    std::string dump_logits_path;
    bool serve_mode = false;

    // Opt-in Track 1-4 runtime flags (all default OFF unless opted in via env or CLI).
    bool cli_track14_lossless_sampler = false;
    bool cli_track14_sampler_preset_set = false;
    strata::mix::SamplerPreset cli_track14_sampler_preset = strata::mix::SamplerPreset::ExactGreedy;
    bool cli_track14_composite_drafter = false;
    bool cli_track14_quality_guards = false;
    bool cli_track14_json_mask = false;
    bool cli_track14_serve_session = false;
    bool cli_track14_yarn_leansparse = false;
    bool cli_track14_yarn_target_ctx_set = false;
    uint32_t cli_track14_yarn_target_ctx = 262144u;
    uint64_t track14_seed = 0ULL;
    bool track14_status = false;
    strata::mix_cli::DesktopCliOptConfig desktop_cli_cfg{};
    uint64_t vram_reserve_mib = 0;
    int max_running_shallow = 0;
    int max_running_deep_64k = 0;

    auto parse_cli_int = [](const char* s, const char* flag, int& out) -> bool {
        if (!s || !*s) {
            std::fprintf(stderr, "ERROR: invalid integer for %s\n", flag);
            return false;
        }
        errno = 0;
        char* end = nullptr;
        long long v = std::strtoll(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0' ||
            v < static_cast<long long>(std::numeric_limits<int>::min()) ||
            v > static_cast<long long>(std::numeric_limits<int>::max())) {
            std::fprintf(stderr, "ERROR: invalid integer '%s' for %s\n", s, flag);
            return false;
        }
        out = static_cast<int>(v);
        return true;
    };
    auto parse_cli_u64 = [](const char* s, const char* flag, uint64_t& out) -> bool {
        if (!s || !*s || s[0] == '-') {
            std::fprintf(stderr, "ERROR: invalid unsigned integer for %s\n", flag);
            return false;
        }
        errno = 0;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s, &end, 10);
        if (errno != 0 || end == s || *end != '\0') {
            std::fprintf(stderr, "ERROR: invalid unsigned integer '%s' for %s\n", s, flag);
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    };
    auto parse_cli_float_finite = [](const char* s, const char* flag, float& out) -> bool {
        if (!s || !*s) {
            std::fprintf(stderr, "ERROR: invalid float for %s\n", flag);
            return false;
        }
        errno = 0;
        char* end = nullptr;
        float v = std::strtof(s, &end);
        if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) {
            std::fprintf(stderr, "ERROR: invalid finite float '%s' for %s\n", s, flag);
            return false;
        }
        out = v;
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if ((a == "--mix" || a == "--model") && i + 1 < argc) mix_path = argv[++i];
        else if (a == "--serve") serve_mode = true;
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--ple-io" && i + 1 < argc) ple_io_mode = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--lora" && i + 1 < argc) {
            float sc = has_pending_lora_scale ? pending_lora_scale : 1.0f;
            has_pending_lora_scale = false;
            lora_specs.push_back({argv[++i], sc});
        }
        else if (a == "--lora-scaled" && i + 2 < argc) {
            std::string lp = argv[++i];
            float sc = 1.0f;
            if (!parse_cli_float_finite(argv[++i], "--lora-scaled", sc)) return 2;
            lora_specs.push_back({std::move(lp), sc});
        }
        else if (a == "--lora-scale" && i + 1 < argc) {
            float sc = 1.0f;
            if (!parse_cli_float_finite(argv[++i], "--lora-scale", sc)) return 2;
            if (!lora_specs.empty()) {
                lora_specs.back().scale = sc;
            } else {
                pending_lora_scale = sc;
                has_pending_lora_scale = true;
            }
        }
        else if (a == "--lora-info" && i + 1 < argc) lora_info_path = argv[++i];
        else if (a == "--spec" && i + 1 < argc) {
            const char* raw_sv = argv[++i];
            const std::string_view sv(raw_sv);
            if (sv == "auto") {
                spec_auto = true;
                spec_k = 2;
            } else {
                if (!parse_cli_int(raw_sv, "--spec", spec_k)) return 2;
            }
        }
        else if (a == "--ids" && i + 1 < argc) ids_csv = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) {
            if (!parse_cli_int(argv[++i], "--max-tokens", max_tokens)) return 2;
        }
        else if ((a == "--max-ctx" || a == "--ctx") && i + 1 < argc) {
            if (!parse_cli_int(argv[++i], argv[i - 1], max_ctx)) return 2;
        }
        else if (a == "--prefill-chunk" && i + 1 < argc) {
            const char* raw_cv = argv[++i];
            const std::string_view cv(raw_cv);
            if (cv == "auto") { prefill_chunk = -1; prefill_chunk_explicit = true; }
            else {
                if (!parse_cli_int(raw_cv, "--prefill-chunk", prefill_chunk)) return 2;
                prefill_chunk_explicit = true;
            }
        }
        else if (a == "--prefill-len" && i + 1 < argc) {
            if (!parse_cli_int(argv[++i], "--prefill-len", prefill_repeat)) return 2;
        }
        else if (a == "--cap-mib" && i + 1 < argc) {
            if (!parse_cli_u64(argv[++i], "--cap-mib", cap_mib)) return 2;
        }
        else if (a == "--graph" && i + 1 < argc) {
            int gval = 0;
            if (!parse_cli_int(argv[++i], "--graph", gval)) return 2;
            use_graph = (gval != 0);
        }
        else if (a == "--kv" && i + 1 < argc) kv_name = argv[++i];
        else if (a == "--kv-hybrid") kv_hybrid = true;
        else if (a == "--kv-cold-q4") { kv_hybrid = true; kv_cold_q4 = true; }
        else if (a == "--kv-hybrid-vram-layers" && i + 1 < argc) {
            kv_hybrid = true;
            if (!parse_cli_int(argv[++i], "--kv-hybrid-vram-layers", kv_hybrid_vram_layers)) return 2;
        }
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--debug") debug = true;
        else if (a == "--track14-lossless-sampler") cli_track14_lossless_sampler = true;
        else if (a == "--track14-sampler-preset" && i + 1 < argc) {
            const char* pv = argv[++i];
            if (!strata::mix::detail::parse_sampler_preset_str(pv, cli_track14_sampler_preset)) {
                std::fprintf(stderr, "ERROR: unknown --track14-sampler-preset '%s' (supported: exact_greedy, code_json, ja_chat, think_reasoning)\n", pv);
                return 2;
            }
            cli_track14_sampler_preset_set = true;
        }
        else if (a == "--track14-composite-drafter") cli_track14_composite_drafter = true;
        else if (a == "--track14-quality-guards") cli_track14_quality_guards = true;
        else if (a == "--track14-json-mask") cli_track14_json_mask = true;
        else if (a == "--track14-serve-session") cli_track14_serve_session = true;
        else if (a == "--track14-yarn-leansparse") cli_track14_yarn_leansparse = true;
        else if (a == "--track14-yarn-target-ctx" && i + 1 < argc) {
            const char* yv = argv[++i];
            if (!strata::mix::detail::parse_yarn_target_ctx_str(yv, cli_track14_yarn_target_ctx)) {
                std::fprintf(stderr, "ERROR: unsupported --track14-yarn-target-ctx '%s' (supported: 262144, 524288, 1048576)\n", yv);
                return 2;
            }
            cli_track14_yarn_target_ctx_set = true;
        }
        else if (a == "--track14-seed" && i + 1 < argc) {
            if (!parse_cli_u64(argv[++i], "--track14-seed", track14_seed)) return 2;
        }
        else if (a == "--track14-status") track14_status = true;
        else if (a == "--vram-reserve-mib" && i + 1 < argc) {
            if (!parse_cli_u64(argv[++i], "--vram-reserve-mib", vram_reserve_mib)) return 2;
        }
        else if (a == "--max-running-shallow" && i + 1 < argc) {
            if (!parse_cli_int(argv[++i], "--max-running-shallow", max_running_shallow)) return 2;
        }
        else if (a == "--max-running-deep-64k" && i + 1 < argc) {
            if (!parse_cli_int(argv[++i], "--max-running-deep-64k", max_running_deep_64k)) return 2;
        }
        else {
            std::string desktop_cli_err;
            const int dc = strata::mix_cli::try_parse_desktop_cli_flag(
                i, argc, argv, desktop_cli_cfg, desktop_cli_err);
            if (dc < 0) {
                std::fprintf(stderr, "ERROR: %s\n", desktop_cli_err.c_str());
                return 2;
            }
        }
    }
    if (!lora_info_path.empty()) {
        strata::mix::GgufLoraInspectReport rep{};
        std::string ierr;
        if (!strata::mix::GgufLoraHost::inspect_file(lora_info_path, 40, rep, ierr)) {
            std::fprintf(stderr, "ERROR: --lora-info failed (%s): %s\n",
                         lora_info_path.c_str(), ierr.c_str());
            return 1;
        }
        std::printf("LORA INFO: %s\n", lora_info_path.c_str());
        std::printf("  tensors:      %d total, %d matched pairs (%d split attn_qkv_gate), %d skipped\n",
                    rep.total_tensors, rep.matched_pairs, rep.split_qkv_gate_pairs, rep.skipped_tensors);
        std::printf("  alpha_default: %.4f, max_rank: %d\n", rep.alpha_default, rep.max_rank);
        std::printf("  targets:      lm_head=%d attn_q=%d attn_k=%d attn_v=%d gdn_qkv=%d gdn_z=%d attn_out=%d sh_gate=%d sh_up=%d sh_down=%d moe_gate=%d moe_up=%d moe_down=%d\n",
                    rep.lm_head, rep.attn_q, rep.attn_k, rep.attn_v, rep.gdn_qkv, rep.gdn_z,
                    rep.attn_out, rep.sh_gate, rep.sh_up, rep.sh_down, rep.moe_gate, rep.moe_up, rep.moe_down);
        std::printf("  est_vram_fp16: %.2f MiB (%llu bytes)\n",
                    static_cast<double>(rep.estimated_vram_bytes) / 1048576.0,
                    static_cast<unsigned long long>(rep.estimated_vram_bytes));
        return 0;
    }
    // Startup hard-lock & Track 1-4 opt-in config validation (STRATA_HC_Q8=0, STRATA_KV_FP8=0,
    // STRATA_DRIVE_TEMP unset, STRATA_MIX_TREE_VERIFY=0, single-LoRA invariant).
    const auto env_parsed = strata::mix::parse_config_from_process_env();
    if (!env_parsed.validation.ok) {
        std::fprintf(stderr, "ERROR: startup runtime hard-lock validation failed: %s\n",
                     env_parsed.validation.summary().c_str());
        return 2;
    }
    strata::mix::Track14RuntimeConfig track14_cfg = env_parsed.config;
    {
        const char* env_cd = std::getenv("STRATA_MIX_ENABLE_COMPOSITE_DRAFTER");
        if (!env_cd || env_cd[0] == '\0') track14_cfg.enable_composite_drafter = false;
        const char* env_qg = std::getenv("STRATA_MIX_ENABLE_QUALITY_GUARDS");
        if (!env_qg || env_qg[0] == '\0') track14_cfg.enable_quality_guards = false;
    }
    if (cli_track14_lossless_sampler) track14_cfg.enable_lossless_sampler = true;
    if (cli_track14_sampler_preset_set) track14_cfg.sampler_preset = cli_track14_sampler_preset;
    if (cli_track14_composite_drafter) track14_cfg.enable_composite_drafter = true;
    if (cli_track14_quality_guards) track14_cfg.enable_quality_guards = true;
    if (cli_track14_json_mask) track14_cfg.enable_json_grammar_mask = true;
    if (cli_track14_serve_session) track14_cfg.enable_serve_session = true;
    if (cli_track14_yarn_leansparse) track14_cfg.enable_yarn_leansparse = true;
    if (cli_track14_yarn_target_ctx_set) track14_cfg.yarn_target_ctx = cli_track14_yarn_target_ctx;
    if (!lora_specs.empty()) {
        track14_cfg.lora_adapters.clear();
        track14_cfg.lora_adapters.reserve(lora_specs.size());
        for (const auto& sp : lora_specs) track14_cfg.lora_adapters.push_back(sp.path);
    }
    if (track14_cfg.lora_adapters.size() > 1) {
        std::fprintf(stderr, "ERROR: single LoRA only invariant violated (%zu adapters requested)\n",
                     track14_cfg.lora_adapters.size());
        return 2;
    }
    {
        const auto track14_val = strata::mix::validate_config(track14_cfg);
        if (!track14_val.ok) {
            std::fprintf(stderr, "ERROR: Track 1-4 runtime validation failed: %s\n",
                         track14_val.summary().c_str());
            return 2;
        }
    }
    if (track14_status) {
        std::printf("TRACK14 STATUS: baseline=%s lossless_sampler=%d composite_drafter=%d quality_guards=%d json_mask=%d serve_session=%d yarn_leansparse=%d yarn_target_ctx=%u seed=%llu loras=%zu\n",
                    track14_cfg.is_exact_baseline_mode() ? "ON" : "OFF",
                    track14_cfg.enable_lossless_sampler ? 1 : 0,
                    track14_cfg.enable_composite_drafter ? 1 : 0,
                    track14_cfg.enable_quality_guards ? 1 : 0,
                    track14_cfg.enable_json_grammar_mask ? 1 : 0,
                    track14_cfg.enable_serve_session ? 1 : 0,
                    track14_cfg.enable_yarn_leansparse ? 1 : 0,
                    static_cast<unsigned>(track14_cfg.yarn_target_ctx),
                    static_cast<unsigned long long>(track14_seed),
                    track14_cfg.lora_adapters.size());
        return 0;
    }
    if (max_tokens < 0 || max_tokens > (1 << 24)) {
        std::fprintf(stderr, "ERROR: --max-tokens must be in [0, %d]\n", (1 << 24));
        return 2;
    }
    if (max_ctx < 16 || max_ctx > (1 << 24)) {
        std::fprintf(stderr, "ERROR: --max-ctx must be in [16, %d]\n", (1 << 24));
        return 2;
    }
    if (prefill_repeat < 0 || prefill_repeat > (1 << 24)) {
        std::fprintf(stderr, "ERROR: --prefill-len must be in [0, %d]\n", (1 << 24));
        return 2;
    }
    if (kv_hybrid_vram_layers < -1) {
        std::fprintf(stderr, "ERROR: --kv-hybrid-vram-layers must be >= -1\n");
        return 2;
    }
    if (!prefill_chunk_explicit) {
        int64_t v = 0;
        if (parse_env_i64(std::getenv("STRATA_MIX_PREFILL_CHUNK"), v) &&
            v > 0 && v <= std::numeric_limits<int>::max()) {
            prefill_chunk = static_cast<int>(v);
        }
    }
    if (kv_name == "q8_0") kv_name = "int8";
    int kv_fmt = strata::q4lite::kKvFp16;
    if (!strata::q4lite::attn_parse_kv_format(kv_name.c_str(), kv_fmt)) {
        std::fprintf(stderr, "ERROR: unknown --kv format '%s' (supported: fp16, int8, k8v4, k5v4)\n", kv_name.c_str());
        return 2;
    }
    if (kv_fmt == strata::q4lite::kKvFp8) {
        std::fprintf(stderr, "ERROR: --kv fp8 is forbidden (STRATA_KV_FP8=0 invariant). Use fp16, int8, k8v4, or k5v4.\n");
        return 2;
    }
    strata::q4lite::attn_set_kv_format(kv_fmt);
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file, std::ios::binary | std::ios::ate);
        if (!ifs) {
            std::fprintf(stderr, "ERROR: cannot open --ids-file %s\n", ids_file.c_str());
            return 2;
        }
        const std::streampos sz = ifs.tellg();
        if (sz > 0) {
            std::string content(static_cast<size_t>(sz), '\0');
            ifs.seekg(0, std::ios::beg);
            if (ifs.read(content.data(), sz)) {
                ids_csv = std::move(content);
            } else {
                content.resize(static_cast<size_t>(ifs.gcount()));
                ids_csv = std::move(content);
            }
        } else {
            ifs.clear();
            ifs.seekg(0, std::ios::beg);
            ids_csv.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        }
    }
    if (mix_path.empty() || (!serve_mode && ids_csv.empty())) {
        std::fprintf(stderr, "Usage: strata-mix --mix <file.mix> [--ple <ple.gguf>] [--ple-io direct|mmap|ram|auto] [--lora <file.gguf>] [--lora-scaled <file@scale>] [--lora-info <file.gguf>] [--mtp <mtp.strata> --spec 1..3|auto] (--serve | --ids <id1,id2,...>) [--max-tokens 64] [--max-ctx 4096] [--graph 1]\n");
        return 2;
    }
    if (!spec_auto && (spec_k < 0 || spec_k > 4)) {
        std::fprintf(stderr, "ERROR: --spec must be 0..4 or auto\n");
        return 2;
    }
    const bool enable_spec = ((spec_k > 0 || spec_auto) && !mtp_path.empty());

    FILE* proto_out = stdout;
    if (serve_mode) {
#ifndef _WIN32
        int dup_fd = dup(STDOUT_FILENO);
        if (dup_fd >= 0) {
            FILE* f = fdopen(dup_fd, "w");
            if (f) {
                proto_out = f;
                dup2(STDERR_FILENO, STDOUT_FILENO);
            } else {
                close(dup_fd);
            }
        }
#endif
    }

    std::vector<int32_t> prompt_ids;
    if (!serve_mode) {
        prompt_ids = parse_csv_ids(ids_csv);
        if (prompt_ids.empty()) {
            std::fprintf(stderr, "ERROR: empty --ids\n");
            return 2;
        }
        if (prefill_repeat > static_cast<int>(prompt_ids.size())) {
            const auto base = prompt_ids;
            prompt_ids.reserve(static_cast<size_t>(prefill_repeat));
            while (static_cast<int>(prompt_ids.size()) < prefill_repeat) {
                prompt_ids.push_back(base[prompt_ids.size() % base.size()]);
            }
        }
        const int64_t min_ctx64 = static_cast<int64_t>(prompt_ids.size()) + static_cast<int64_t>(max_tokens) + 16;
        if (min_ctx64 > static_cast<int64_t>(1 << 24)) {
            std::fprintf(stderr, "ERROR: prompt length + max_tokens exceeds maximum context (%d)\n", (1 << 24));
            return 2;
        }
        if (static_cast<int64_t>(max_ctx) < min_ctx64) {
            const int64_t expanded = std::min<int64_t>(static_cast<int64_t>(1 << 24),
                                                       static_cast<int64_t>(prompt_ids.size()) + static_cast<int64_t>(max_tokens) + 64);
            max_ctx = static_cast<int>(expanded);
        }
    }

    uint64_t sw_in0 = 0, sw_out0 = 0, sw_in1 = 0, sw_out1 = 0;
    read_vmstat_swap(sw_in0, sw_out0);

    size_t free0 = 0, total0 = 0;
    (void)hipMemGetInfo(&free0, &total0);
    const size_t used0 = (total0 >= free0) ? (total0 - free0) : 0;
    std::printf("PRE-LOAD VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                used0 / 1048576.0, free0 / 1048576.0, total0 / 1048576.0);
    const std::string_view effective_vision =
        strata::mix_cli::resolve_effective_vision_mode(
            desktop_cli_cfg, static_cast<uint64_t>(total0));
    if (debug || desktop_cli_cfg.conversation_cache_mib > 0 ||
        desktop_cli_cfg.drafter_mode != "auto" ||
        desktop_cli_cfg.vision_mode != "auto" ||
        desktop_cli_cfg.spec_cpu_experts >= 0 ||
        vram_reserve_mib > 0 || max_running_shallow > 0 || max_running_deep_64k > 0) {
        std::printf(
            "DESKTOP CLI: vision=%.*s (req=%s) conv_cache=%llu MiB drafter=%s "
            "spec_cpu=%d vram_reserve=%llu MiB max_run_shallow=%d max_run_deep64k=%d\n",
            static_cast<int>(effective_vision.size()), effective_vision.data(),
            desktop_cli_cfg.vision_mode.c_str(),
            static_cast<unsigned long long>(desktop_cli_cfg.conversation_cache_mib),
            desktop_cli_cfg.drafter_mode.c_str(),
            desktop_cli_cfg.spec_cpu_experts,
            static_cast<unsigned long long>(vram_reserve_mib),
            max_running_shallow,
            max_running_deep_64k);
    }

    if (lora_specs.empty()) {
        lora_specs = strata::mix::parse_lora_env_specs(std::getenv("STRATA_MIX_LORAS"));
    }
    if (lora_specs.empty()) {
        if (const char* env_adapters = std::getenv("STRATA_LORA_ADAPTERS"); env_adapters && env_adapters[0] != '\0') {
            for (const auto& path : strata::mix::detail::split_comma_list(env_adapters)) {
                lora_specs.push_back({path, 1.0f});
            }
        }
    }
    if (lora_specs.empty()) {
        const auto lcfg = strata::kernels::lm_head_lora::config_from_env();
        if (lcfg.enabled) {
            lora_specs.push_back({lcfg.path, lcfg.scale});
        }
    }
    {
        strata::mix::Track14RuntimeConfig lora_cfg{};
        lora_cfg.lora_adapters.reserve(lora_specs.size());
        for (const auto& sp : lora_specs) {
            lora_cfg.lora_adapters.push_back(sp.path);
        }
        const auto lora_val = strata::mix::validate_config(lora_cfg);
        if (!lora_val.ok) {
            std::fprintf(stderr, "ERROR: LoRA runtime hard-lock validation failed: %s\n",
                         lora_val.summary().c_str());
            return 2;
        }
    }

    MixRuntime rt;
    rt.use_graph = use_graph;
    rt.kv_hybrid_enabled = kv_hybrid;
    rt.kv_cold_q4_enabled = kv_cold_q4;
    rt.kv_hybrid_vram_layers = kv_hybrid_vram_layers;
    strata::kernels::PleIoOptions ple_io;
    if (ple_io_mode == "direct") {
        ple_io.mode = strata::kernels::PleIo::Direct;
        ple_io.lock = false;
    } else if (ple_io_mode == "mmap") {
        ple_io.mode = strata::kernels::PleIo::Mmap;
        ple_io.lock = false;
    } else if (ple_io_mode == "ram") {
        ple_io.mode = strata::kernels::PleIo::Mmap;
        ple_io.lock = true;
    } else if (ple_io_mode != "auto") {
        std::fprintf(stderr, "ERROR: unknown --ple-io mode '%s' (expected direct|mmap|ram|auto)\n",
                     ple_io_mode.c_str());
        return 1;
    }
    rt.init(mix_path, ple_path, max_ctx, cap_mib, enable_spec, ple_io, /*ple_io_auto=*/(ple_io_mode == "auto"));

    for (const auto& sp : lora_specs) {
        std::string lerr;
        if (!rt.load_lora(sp.path, sp.scale, lerr)) {
            std::fprintf(stderr, "ERROR: LoRA init failed (%s): %s\n", sp.path.c_str(), lerr.c_str());
            return 1;
        }
        std::printf("LORA LOADED: %s (scale=%.4f, total_vram=%.2f MiB)\n",
                    sp.path.c_str(), sp.scale, rt.lora_mib);
    }

    strata::mix::MixMtpDrafter mtp;
    if (enable_spec) {
        mtp.use_graph = use_graph;
        mtp.kv_hybrid = kv_hybrid;
        mtp.kv_cold_q4 = kv_cold_q4;
        std::string err;
        if (!mtp.init(mtp_path, rt.model, max_ctx, rt.stream, err)) {
            std::fprintf(stderr, "ERROR: MTP init failed: %s\n", err.c_str());
            return 1;
        }
        for (const auto& lp : rt.lm_head_loras) {
            if (lp.is_q8_0) {
                if (lp.A_q8 && lp.B_q8 && lp.rank > 0) {
                    mtp.add_lora_q8_0(lp.A_q8, lp.B_q8, lp.rank, lp.scale);
                }
            } else if (lp.A && lp.B && lp.rank > 0) {
                mtp.add_lora(lp.A, lp.B, lp.rank, lp.scale);
            }
        }
        std::printf("MTP LOADED: %s (%.1f MiB VRAM, BF16 trunk + 256 experts%s) in %.2f s\n",
                    mtp_path.c_str(), mtp.total_mib(),
                    ((!mtp.lm_head_loras.empty() || !mtp.lm_head_loras_q8.empty()) ? " + GPU LoRA" : ""), mtp.load_sec);
    }

    size_t free1 = 0, total1 = 0;
    (void)hipMemGetInfo(&free1, &total1);
    const size_t used1 = (total1 >= free1) ? (total1 - free1) : 0;
    std::printf("MIX1 LOADED: %.3f GiB VRAM + %.3f GiB pinned-RAM (%d/%d experts in VRAM = %.1f%%) in %.2f s\n",
                rt.model.arena_bytes() / 1073741824.0,
                rt.model.host_arena_bytes() / 1073741824.0,
                rt.model.vram_experts(),
                rt.model.vram_experts() + rt.model.host_experts(),
                100.0 * rt.model.vram_experts() / std::max(1, rt.model.vram_experts() + rt.model.host_experts()),
                rt.model.load_sec());
    std::printf("POST-INIT VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                used1 / 1048576.0, free1 / 1048576.0, total1 / 1048576.0);

    const auto& vocab = rt.model.reader().vocab_tokens();
    const int32_t eos_id = rt.model.reader().vocab_eos();
    const int32_t eot_id = rt.model.reader().vocab_eot();
    const int32_t pad_id = rt.model.reader().vocab_pad();

    if (serve_mode) {
#include "mix_main_serve.inl"
    }

    BpeByteDecoder bpe;
    std::string decode_buf;
    decode_buf.reserve(64);

    std::printf("PROMPT (%zu tokens): ", prompt_ids.size());
    const size_t print_lim = std::min<size_t>(prompt_ids.size(), 64);
    for (size_t i = 0; i < print_lim; ++i) {
        const int32_t id = prompt_ids[i];
        if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
            bpe.decode_token_into(vocab[id], decode_buf);
            if (!decode_buf.empty()) std::fwrite(decode_buf.data(), 1, decode_buf.size(), stdout);
        }
    }
    if (prompt_ids.size() > print_lim) std::printf(" ... [+%zu tokens]", prompt_ids.size() - print_lim);
    std::printf("\n--- GENERATION ---\n");
    std::fflush(stdout);

    // Prefill: batched WMMA chunked prefill when prompt is large (or --prefill-chunk > 0 without MTP)
    const auto tp0 = std::chrono::steady_clock::now();
    int next_tok = -1;
    int32_t draft[5] = {};
    const bool short_batch_pf = env_flag_enabled("STRATA_MIX_SHORT_BATCH_PF");
    const bool use_batch_prefill =
        (prefill_chunk != 0) &&
        (prompt_ids.size() > 1) &&
        (!enable_spec || prompt_ids.size() > 64 || (short_batch_pf && prompt_ids.size() >= 4));
    if (use_batch_prefill) {
        const int batch_n = static_cast<int>(prompt_ids.size()) - 1;
        const bool feed_mtp_kv = enable_spec && (prompt_ids.size() <= 64);
        rt.prefill_chunks(
            prompt_ids.data(),
            batch_n,
            prefill_chunk,
            feed_mtp_kv
                ? std::function<void(const float*, int, int)>([&](const float* d_h_chunk, int off0, int n_c) {
                      for (int i = 0; i < n_c; ) {
                          const int step_n = std::min(4, n_c - i);
                          mtp.step(d_h_chunk + static_cast<size_t>(i) * rt.kHD,
                                   prompt_ids.data() + off0 + i + 1,
                                   step_n, off0 + i, /*commit_kv=*/true, /*want_next=*/false);
                          i += step_n;
                      }
                  })
                : std::function<void(const float*, int, int)>{});
        next_tok = rt.step(prompt_ids.back(), /*want_next=*/true, debug);
        if (enable_spec) {
            const int32_t mtp_tok = next_tok;
            draft[0] = mtp.step(rt.d_h, &mtp_tok, 1, batch_n, /*commit_kv=*/true, /*want_next=*/true);
            for (int j = 1; j < spec_k; ++j) {
                draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                    batch_n + j,
                                    /*commit_kv=*/false, /*want_next=*/true);
            }
        }
    } else {
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const bool is_last = (i + 1 == prompt_ids.size());
            next_tok = rt.step(prompt_ids[i], is_last, debug && is_last);
            if (enable_spec) {
                const int32_t mtp_tok = is_last ? next_tok : prompt_ids[i + 1];
                const int d0 = mtp.step(rt.d_h, &mtp_tok, 1, static_cast<int>(i), /*commit_kv=*/true, /*want_next=*/is_last);
                if (is_last) draft[0] = d0;
            }
        }
        if (enable_spec) {
            for (int j = 1; j < spec_k; ++j) {
                draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                    static_cast<int>(prompt_ids.size()) + j - 1,
                                    /*commit_kv=*/false, /*want_next=*/true);
            }
        }
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    if (!dump_logits_path.empty()) {
        std::vector<float> h_logits(static_cast<size_t>(rt.kV));
        check_hip(hipMemcpy(h_logits.data(), rt.d_logits, static_cast<size_t>(rt.kV) * sizeof(float), hipMemcpyDeviceToHost), "dump_logits");
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs || !ofs.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(h_logits.size() * sizeof(float)))) {
            std::fprintf(stderr, "ERROR: failed to write --dump-logits file %s\n", dump_logits_path.c_str());
            return 1;
        }
        std::printf("DUMPED LOGITS: %s (%d floats)\n", dump_logits_path.c_str(), rt.kV);
    }

    // Decode loop
    std::vector<int32_t> gen_ids;
    gen_ids.reserve(static_cast<size_t>(std::max(0, max_tokens)));
    long spec_rounds = 0;
    long spec_drafted = 0;
    long spec_accepted = 0;
    long spec_k_hist[5] = {};
    int cur_k = spec_k;
    float ema_acc = 0.65f;

    const bool use_autosam = enable_spec && env_flag_enabled("STRATA_MTP_AUTOSAM");
    strata::mix::AutoSamMatcher autosam;
    long sam_overrides = 0;
    if (use_autosam) {
        int64_t parsed_sm = 0;
        const int min_m = (parse_env_i64(std::getenv("STRATA_MTP_AUTOSAM_MIN_MATCH"), parsed_sm) &&
                           parsed_sm >= 3 && parsed_sm <= std::numeric_limits<int>::max())
                              ? static_cast<int>(parsed_sm)
                              : 3;
        autosam.init(min_m);
        autosam.push_batch_2way(prompt_ids.data(), prompt_ids.size());
    }
    const auto td0 = std::chrono::steady_clock::now();
    if (!enable_spec) {
        for (int g = 0; g < max_tokens; ++g) {
            gen_ids.push_back(next_tok);
            if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
                bpe.decode_token_into(vocab[next_tok], decode_buf);
                if (!decode_buf.empty()) std::fwrite(decode_buf.data(), 1, decode_buf.size(), stdout);
                std::fflush(stdout);
            }
            if (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id) break;
            if (g + 1 < max_tokens) {
                next_tok = rt.step(next_tok, true);
            }
        }
    } else {
        gen_ids.push_back(next_tok);
        if (use_autosam) autosam.push_2way(next_tok);
        if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
            bpe.decode_token_into(vocab[next_tok], decode_buf);
                if (!decode_buf.empty()) std::fwrite(decode_buf.data(), 1, decode_buf.size(), stdout);
            std::fflush(stdout);
        }
        bool stopped = (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id);
        while (!stopped && static_cast<int>(gen_ids.size()) < max_tokens) {
            if (rt.pos + cur_k + 2 >= rt.max_ctx) break;
            const int N = cur_k + 1;
            int32_t win[5] = {next_tok, draft[0], draft[1], draft[2], draft[3]};
            int32_t am[5] = {};
            int keep = 1;
            const int pos_before = rt.pos;
            rt.verify_step(win, N, am, keep);
            ++spec_rounds;
            if (cur_k >= 0 && cur_k < 5) ++spec_k_hist[cur_k];
            spec_drafted += cur_k;
            spec_accepted += (keep - 1);

            for (int j = 0; j < keep; ++j) {
                const int32_t tok = am[j];
                gen_ids.push_back(tok);
                if (use_autosam) autosam.push_2way(tok);
                if (tok >= 0 && static_cast<size_t>(tok) < vocab.size()) {
                    bpe.decode_token_into(vocab[tok], decode_buf);
                if (!decode_buf.empty()) std::fwrite(decode_buf.data(), 1, decode_buf.size(), stdout);
                    std::fflush(stdout);
                }
                if (tok == eos_id || tok == eot_id || tok == pad_id || static_cast<int>(gen_ids.size()) >= max_tokens) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) break;

            if (spec_auto) {
                const float r = static_cast<float>(keep - 1) / static_cast<float>(cur_k);
                ema_acc = 0.78f * ema_acc + 0.22f * r;
                if (cur_k == 1 && ema_acc > 0.28f) {
                    cur_k = 2;
                } else if (cur_k == 2 && ema_acc > 0.62f) {
                    cur_k = 3;
                } else if (cur_k == 3 && ema_acc > 0.92f) {
                    cur_k = 4;
                } else if (cur_k == 2 && ema_acc < 0.16f) {
                    cur_k = 1;
                } else if (cur_k == 3 && ema_acc < 0.48f) {
                    cur_k = 2;
                } else if (cur_k == 4 && ema_acc < 0.84f) {
                    cur_k = 3;
                }
            }

            next_tok = am[keep - 1];
            int sam_k = 0, sam_mlen = 0;
            if (use_autosam && autosam.query_2way(cur_k, draft, sam_k, sam_mlen)) {
                ++sam_overrides;
                (void)mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/false);
            } else {
                draft[0] = mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/true);
                for (int j = 1; j < cur_k; ++j) {
                    draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                        pos_before + keep + j - 1,
                                        /*commit_kv=*/false, /*want_next=*/true);
                }
            }
        }
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const int decode_steps = std::max(1, static_cast<int>(gen_ids.size()) - 1);

    read_vmstat_swap(sw_in1, sw_out1);

    std::printf("\n--- METRICS ---\n");
    std::printf("Prefill : %zu toks in %.1f ms (%.2f ms/tok, %.1f tok/s)\n",
                prompt_ids.size(), prefill_ms, prefill_ms / prompt_ids.size(),
                1000.0 * prompt_ids.size() / std::max(1e-6, prefill_ms));
    std::printf("Decode  : %zu toks (%d steps) in %.1f ms (%.2f ms/tok, %.2f tok/s)\n",
                gen_ids.size(), decode_steps, decode_ms, decode_ms / decode_steps,
                1000.0 * decode_steps / std::max(1e-6, decode_ms));
    if (enable_spec && spec_rounds > 0) {
        if (spec_auto) {
            std::printf("Spec    : K=auto(k1=%ld,k2=%ld,k3=%ld,k4=%ld), rounds=%ld, avg_tok/round=%.2f, accept=%.1f%% (%ld/%ld)\n",
                        spec_k_hist[1], spec_k_hist[2], spec_k_hist[3], spec_k_hist[4], spec_rounds,
                        static_cast<double>(spec_rounds + spec_accepted) / spec_rounds,
                        100.0 * spec_accepted / std::max(1L, spec_drafted),
                        spec_accepted, spec_drafted);
        } else {
            std::printf("Spec    : K=%d, rounds=%ld, avg_tok/round=%.2f, accept=%.1f%% (%ld/%ld)\n",
                        spec_k, spec_rounds,
                        static_cast<double>(spec_rounds + spec_accepted) / spec_rounds,
                        100.0 * spec_accepted / std::max(1L, spec_drafted),
                        spec_accepted, spec_drafted);
        }
        if (use_autosam) {
            std::printf("AutoSAM : overrides=%ld/%ld (%.1f%%), min_match=%d\n",
                        sam_overrides, spec_rounds,
                        100.0 * sam_overrides / std::max(1L, spec_rounds), autosam.min_match);
        }
    }
    std::printf("0-SSD   : pswpin_delta=%llu, pswpout_delta=%llu (%s)\n",
                static_cast<unsigned long long>(sw_in1 - sw_in0),
                static_cast<unsigned long long>(sw_out1 - sw_out0),
                (sw_in1 == sw_in0 && sw_out1 == sw_out0) ? "PASS" : "FAIL");
    return 0;
}
