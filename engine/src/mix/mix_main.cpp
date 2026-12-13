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
#include "mix_prefill_workspace.hpp"
#include "mix_mtp_drafter.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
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

void read_vmstat_swap(uint64_t& pswpin, uint64_t& pswpout) {
    pswpin = 0;
    pswpout = 0;
    std::ifstream f("/proc/vmstat");
    std::string k;
    uint64_t v = 0;
    while (f >> k >> v) {
        if (k == "pswpin") pswpin = v;
        else if (k == "pswpout") pswpout = v;
    }
}

// GPT-2 / Qwen byte-level BPE unicode codepoint -> raw byte decoder.
struct BpeByteDecoder {
    std::unordered_map<uint32_t, uint8_t> u2b;
    BpeByteDecoder() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            u2b[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
    }

    std::string decode_token(const std::string& tok) const {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            const size_t start = i;
            uint32_t cp = 0;
            const uint8_t c0 = static_cast<uint8_t>(tok[i]);
            if (c0 < 0x80) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < tok.size()) {
                cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < tok.size()) {
                cp = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(tok[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < tok.size()) {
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
            auto it = u2b.find(cp);
            if (it != u2b.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                // Pass through literal UTF-8 bytes
                out.append(tok, start, i - start);
            }
        }
        return out;
    }
};

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    constexpr long kMaxVocabId = 248320;
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        errno = 0;
        char* end = nullptr;
        const long val = std::strtol(tok.c_str(), &end, 10);
        if (end == tok.c_str() || *end != '\0' || errno == ERANGE ||
            val < 0 || val >= kMaxVocabId) {
            return {};
        }
        out.push_back(static_cast<int32_t>(val));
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
    struct DecodeStepEnvSnapshot {
        int topk_mid = -1;     // valid if 2..kTopK
        int topk_cap = kTopK;  // 2..kTopK
        float mass_th = 0.0f;
        int mass_min_k = 4;

        static DecodeStepEnvSnapshot capture() noexcept {
            DecodeStepEnvSnapshot s;
            if (const char* vm = std::getenv("STRATA_MIX_TOPK_MID"); vm && vm[0]) {
                const int km = std::atoi(vm);
                if (km >= 2 && km <= kTopK) s.topk_mid = km;
            }
            if (s.topk_mid < 0) {
                if (const char* v = std::getenv("STRATA_MIX_TOPK_CAP"); v && v[0]) {
                    const int k = std::atoi(v);
                    if (k >= 2 && k <= kTopK) s.topk_cap = k;
                }
            }
            if (const char* mv = std::getenv("STRATA_MIX_TOPK_MASS"); mv && mv[0]) {
                const float th = std::strtof(mv, nullptr);
                if (th > 0.0f && th < 0.9999f) {
                    s.mass_th = th;
                    if (const char* mkv = std::getenv("STRATA_MIX_TOPK_MASS_MIN"); mkv && mkv[0]) {
                        const int mk = std::atoi(mkv);
                        if (mk > 0) s.mass_min_k = mk;
                    }
                }
            }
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
            h ^= (static_cast<uint64_t>(th_bits) << 24u);
            return h;
        }
    };

    static int runtime_top_k(int layer_idx) noexcept {
        // MoDES / ProSE boundary-protected Top-K (STRATA_MIX_TOPK_MID=4..7):
        // preserves full top_k=8 on sensitive boundary layers (0..5, 36..39) while pruning middle layers (6..35).
        return DecodeStepEnvSnapshot::capture().top_k_for_layer(layer_idx);
    }
    static constexpr int kIMoe = 512;
    static constexpr int kIShared = 512;
    static constexpr int kV = 248320;
    static constexpr int kPleDim = 2048;
    static constexpr int kPleConvK = 4;
    static constexpr int kNgram = 3;
    static constexpr int kMaxN = 5;
    static constexpr float kEps = 1e-6f;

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

    bool use_graph = false;
    hipGraphExec_t decode_graph_exec = nullptr;
    bool decode_warmed = false;
    uint64_t decode_graph_sig = 0;

    // Quantization- & model-agnostic sequence-length bucketed HIP/CUDA graph cache
    // (opt-in via dynamic STRATA_UNIVERSAL_GRAPH_BUCKETS=1, default OFF).
    struct UniversalGraphBucketKey {
        uint8_t mode_tag = 0;        // 0=decode, 1=verify_commit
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
            if (!raw || raw[0] == '\0') return false;
            if (raw[0] == '1' && raw[1] == '\0') return true;
            char buf[8]{};
            size_t n = 0;
            for (const char* p = raw; *p != '\0' && n < 7; ++p) {
                const unsigned char c = static_cast<unsigned char>(*p);
                buf[n++] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
            }
            buf[n] = '\0';
            return std::strcmp(buf, "true") == 0 || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "yes") == 0;
        }

        static bool enabled() noexcept {
            // Dynamic std::getenv evaluation (never static-const cached) + hard safety invariants.
            if (!env_truthy(std::getenv("STRATA_UNIVERSAL_GRAPH_BUCKETS"))) return false;
            if (!strata::core::hip_graph_bucket_hc_q8_invariant_ok()) return false;
            if (!strata::core::hip_graph_bucket_kv_fp8_invariant_ok()) return false;
            return true;
        }

        static size_t max_buckets() noexcept {
            const char* raw = std::getenv("STRATA_UNIVERSAL_GRAPH_MAX_BUCKETS");
            if (!raw || raw[0] == '\0') return kDefaultMaxBuckets;
            const int v = std::atoi(raw);
            if (v <= 0) return kDefaultMaxBuckets;
            return static_cast<size_t>(std::min<int>(v, static_cast<int>(kHardMaxBuckets)));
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
                        if (end_err != hipSuccess) {
                            if (g) (void)hipGraphDestroy(g);
                            check_hip(end_err, tag);
                        }
                        hipGraphExec_t inst = nullptr;
                        const hipError_t inst_err = hipGraphInstantiate(&inst, g, nullptr, nullptr, 0);
                        if (g) (void)hipGraphDestroy(g);
                        check_hip(inst_err, tag);
                        e.exec = inst;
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

    // Per-step activations (N = 1)
    float* d_embed = nullptr;    // [D]
    float* d_h = nullptr;        // [HD]
    float* d_hn = nullptr;       // [HD]
    float* d_t = nullptr;        // [hc_rank]
    float* d_u = nullptr;        // [HD]
    float* d_raw = nullptr;      // [hc]
    float* d_x = nullptr;        // [D]
    float* d_xr = nullptr;       // [D]
    float* d_xr_moe = nullptr;   // [D]
    float* d_y = nullptr;        // [D]
    float* d_qkv = nullptr;      // [8192]
    float* d_z = nullptr;        // [4096]
    float* d_a = nullptr;        // [32]
    float* d_b = nullptr;        // [32]
    float* d_mix_out = nullptr;  // [4096]
    float* d_mix_rot = nullptr;  // [4096]
    float* d_k = nullptr;        // [512]
    float* d_v = nullptr;        // [512]
    float* d_ixqk = nullptr;     // [640]
    float* d_rlog = nullptr;     // [256]
    float* d_rw = nullptr;       // [8]
    float* d_sg = nullptr;       // [1]
    int* d_ridx = nullptr;       // [8]
    unsigned int* d_rctr = nullptr;  // [1]
    float* d_gu = nullptr;       // [8 * 1024]
    float* d_hrot = nullptr;     // [8 * 512]
    float* d_moe_out = nullptr;  // [D]
    float* d_down_tmp = nullptr; // [N * 8 * D] for deduplicated batched MoE
    strata::kernels::Mix1DedupPlan* d_dedup_plan = nullptr;
    bool use_dedup_moe = false;
    bool use_fuse_dense_proj = false;
    bool use_micro_fuse = false;
    bool use_pf_fuse = false;
    float* d_sh_g = nullptr;     // [512]
    float* d_sh_u = nullptr;     // [512]
    float* d_sh_a = nullptr;     // [512]
    float* d_sh_ar = nullptr;    // [512]
    float* d_sh_y = nullptr;     // [D]
    float* d_logits = nullptr;   // [V]
    int* d_argmax = nullptr;     // [1]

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
    };
    std::vector<LayerLoraGpu> layer_loras;
    float* d_layer_lora_z = nullptr;   // [kMaxN * layer_lora_z_cap] on stream
    float* d_layer_lora_z2 = nullptr;  // [kMaxN * layer_lora_z_cap] on stream2 (no stream race)
    int layer_lora_z_cap = 0;
    int max_lora_rank = 0;
    bool has_layer_lora = false;

    // PLE device buffers
    float* d_ple_emb = nullptr;  // [2048]
    float* d_ple_key = nullptr;  // [8192]
    float* d_ple_kn = nullptr;   // [8192]
    float* d_ple_qn = nullptr;   // [8192]
    float* d_ple_val = nullptr;  // [2048]
    float* d_ple_gv = nullptr;   // [8192]
    float* d_ple_gvn = nullptr;  // [8192]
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

    void reset() {
        for (int l = 0; l < 40; ++l) {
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

    void init(const std::string& mix_path, const std::string& ple_path, int ctx_len, uint64_t cap_mib, bool enable_spec = false) {
        spec_enabled = enable_spec;
        const int clamped_ctx = std::max(ctx_len, 4);
        max_ctx = ((clamped_ctx + 3) / 4) * 4;
        const int alloc_n = enable_spec ? kMaxN : 1;
        check_hip(hipStreamCreate(&stream), "hipStreamCreate");
        check_hip(hipStreamCreateWithFlags(&stream2, hipStreamNonBlocking), "hipStreamCreate2");
        if (hipblasCreate(&pf_blas) != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ERROR: hipblasCreate failed\n");
            std::exit(1);
        }
        (void)hipblasSetStream(pf_blas, stream);
        check_hip(hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming), "ev_fork");
        check_hip(hipEventCreateWithFlags(&ev_join, hipEventDisableTiming), "ev_join");
        check_hip(hipEventCreateWithFlags(&ev_step_h2d, hipEventDisableTiming), "ev_step_h2d");

        // Reserve enough VRAM for GDN/QSA states + KV cache + prefill scratch (+ MTP if enabled).
        // Scales dynamically with both max_ctx and KV format (fp16=20, int8=11, k8v4=8 MiB/1K)
        // so 96K (int8) and 192K (k8v4) keep 100% of all 10,240 mix-s experts resident in VRAM.
        const bool use_kv_hybrid_res = kv_hybrid_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_HYBRID");
            return v && std::atoi(v) != 0;
        }();
        const int cur_kv_fmt = strata::q4lite::attn_kv_format();
        const uint64_t kv_mib_per_1k =
            use_kv_hybrid_res ? 2ULL :
            (cur_kv_fmt == strata::q4lite::kKvInt8) ? 11ULL :
            (cur_kv_fmt == strata::q4lite::kKvK8V4 || cur_kv_fmt == strata::q4lite::kKvQ4) ? 8ULL :
            20ULL;
        const uint64_t kv_res_mib = static_cast<uint64_t>(enable_spec ? (use_kv_hybrid_res ? 950 : 1200) : (use_kv_hybrid_res ? 500 : 700)) +
                                    static_cast<uint64_t>((max_ctx + 1023) / 1024) * kv_mib_per_1k;
        std::printf("KV FORMAT: %s (kv_mib_per_1k=%llu, kv_res_mib=%llu MiB, max_ctx=%d)\n",
                    strata::q4lite::attn_kv_format_name(cur_kv_fmt),
                    static_cast<unsigned long long>(kv_mib_per_1k),
                    static_cast<unsigned long long>(kv_res_mib),
                    max_ctx);
        model.load(mix_path, cap_mib, kv_res_mib);

        if (!ple_path.empty()) {
            std::string err;
            ple_table = std::make_unique<strata::kernels::PleTable>();
            if (!ple_table->open(ple_path, err)) {
                std::fprintf(stderr, "ERROR: PleTable::open(%s): %s\n", ple_path.c_str(), err.c_str());
                std::exit(1);
            }
            if (model.ple_mult().size() == 3 && model.ple_offsets().size() == 16 && model.ple_vocabs().size() == 16) {
                ple_hash.ngram = 3;
                ple_hash.heads_per = 8;
                ple_hash.n_heads = 16;
                ple_hash.eos = 248044;
                ple_hash.mult = model.ple_mult();
                ple_hash.offset = model.ple_offsets();
                ple_hash.vocab = model.ple_vocabs();
                ple_hash.total_rows = 0;
                for (uint64_t v : ple_hash.vocab) ple_hash.total_rows += v;
            } else {
                ple_hash.init(3, 8, 10000000, kV, 1234, 0, 248044);
            }
            has_ple = true;
            std::printf("PLE LOADED: %s (format=%s, total_rows=%llu)\n",
                        ple_path.c_str(), ple_table->format(),
                        static_cast<unsigned long long>(ple_hash.total_rows));
        }

        // Init RoPE global table
        std::string err;
        if (!strata::q4lite::attn_global_init(attn_shape, max_ctx, err)) {
            std::fprintf(stderr, "ERROR: attn_global_init: %s\n", err.c_str());
            std::exit(1);
        }

        // Allocate GDN states (30 layers) and scratch
        const size_t g_sb = strata::q4lite::gdn_state_bytes(gdn_shape);
        const size_t g_hb = strata::q4lite::gdn_hist_bytes(gdn_shape);
        const size_t g_stride = ((g_sb + g_hb + 255) / 256) * 256;
        check_hip(hipMalloc(&d_gdn_state_buf, g_stride * 30), "gdn_states");
        check_hip(hipMemset(d_gdn_state_buf, 0, g_stride * 30), "gdn_states memset");
        int g_idx = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (!model.layers()[l].is_qsa) {
                uint8_t* base = d_gdn_state_buf + static_cast<size_t>(g_idx++) * g_stride;
                gdn_states[l].S = reinterpret_cast<float*>(base);
                gdn_states[l].hist = reinterpret_cast<float*>(base + g_sb);
                strata::q4lite::gdn_state_reset(gdn_shape, gdn_states[l], stream);
            }
        }
        const size_t g_scb = strata::q4lite::gdn_scratch_bytes(gdn_shape, alloc_n);
        check_hip(hipMalloc(&d_gdn_scratch_buf, g_scb), "gdn_scratch");
        strata::q4lite::gdn_scratch_assign(gdn_shape, alloc_n, d_gdn_scratch_buf, gdn_scratch);

        // Allocate QSA attention states (10 layers) and scratch
        const bool use_kv_hybrid = kv_hybrid_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_HYBRID");
            return v && std::atoi(v) != 0;
        }();
        const bool use_kv_cold_q4 = kv_cold_q4_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_COLD_Q4");
            return v && std::atoi(v) != 0;
        }();
        if (use_kv_hybrid) {
            const int hot_fmt = strata::q4lite::attn_kv_format();
            const int cold_fmt = (use_kv_cold_q4 && hot_fmt == strata::q4lite::kKvK8V4)
                                     ? strata::q4lite::kKvQ4
                                     : hot_fmt;
            const size_t ext_sb = ((strata::q4lite::attn_state_bytes_ext(attn_shape, max_ctx) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_state_buf, ext_sb * 10), "attn_states_ext");
            strata::q4lite::KvPoolSpec hot_specs[4], cold_specs[4];
            const int n_hot_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, hot_specs);
            size_t hot_layer_bytes = 0, hot_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_hot_pools; ++p) {
                hot_offs[p] = hot_layer_bytes;
                hot_layer_bytes += ((static_cast<size_t>(hot_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(cold_fmt);
            const int n_cold_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, cold_specs);
            size_t cold_layer_bytes = 0, cold_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_cold_pools; ++p) {
                cold_offs[p] = cold_layer_bytes;
                cold_layer_bytes += ((static_cast<size_t>(cold_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(hot_fmt);
            // Determine how many QSA layers' KV pools fit in VRAM below OS safe cap (leaving reserve for scratch + prefill)
            int max_vram_layers = 0;
            if (kv_hybrid_vram_layers >= 0) {
                max_vram_layers = std::min(10, kv_hybrid_vram_layers);
            } else {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                    const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                    size_t cap_mib = 15360;
                    if (const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB")) {
                        const long long v = std::atoll(cap_env);
                        if (v >= 4096) cap_mib = static_cast<size_t>(v);
                    }
                    const size_t a_scb_est = strata::q4lite::attn_scratch_bytes(attn_shape, alloc_n, max_ctx);
                    // Reserve decode scratch + prefill workspace + 640 MiB safety margin
                    const size_t reserve_b = a_scb_est + 640ULL * 1024ULL * 1024ULL;
                    const size_t cap_b = cap_mib * 1024ULL * 1024ULL;
                    const size_t avail_b = (cap_b > used_b + reserve_b) ? (cap_b - used_b - reserve_b) : 0;
                    if (hot_layer_bytes > 0) {
                        max_vram_layers = static_cast<int>(std::min<size_t>(10, avail_b / hot_layer_bytes));
                    }
                }
            }
            int a_idx = 0;
            int n_vram = 0, n_ram = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    uint8_t* ext_base = d_attn_state_buf + static_cast<size_t>(a_idx) * ext_sb;
                    uint8_t* kv_base_dev = nullptr;
                    const bool is_vram = (a_idx < max_vram_layers);
                    const int layer_fmt = is_vram ? hot_fmt : cold_fmt;
                    const int n_pools = is_vram ? n_hot_pools : n_cold_pools;
                    const size_t* offs = is_vram ? hot_offs : cold_offs;
                    if (is_vram) {
                        check_hip(hipMalloc(&kv_base_dev, hot_layer_bytes), "hybrid kv vram");
                        d_kv_vram_bufs.push_back(kv_base_dev);
                        ++n_vram;
                    } else {
                        uint8_t* h_ptr = nullptr;
                        check_hip(hipHostMalloc(&h_ptr, cold_layer_bytes, hipHostMallocMapped), "hybrid kv pinned ram");
                        std::memset(h_ptr, 0, cold_layer_bytes);
                        void* d_ptr = nullptr;
                        check_hip(hipHostGetDevicePointer(&d_ptr, h_ptr, 0), "hybrid kv devptr");
                        kv_base_dev = static_cast<uint8_t*>(d_ptr);
                        h_kv_pinned_bufs.push_back(h_ptr);
                        ++n_ram;
                    }
                    uint8_t* pool_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    for (int p = 0; p < n_pools; ++p) pool_ptrs[p] = kv_base_dev + offs[p];
                    strata::q4lite::attn_set_kv_format(layer_fmt);
                    if (!strata::q4lite::attn_state_assign_ext(attn_shape, max_ctx, ext_base, pool_ptrs, n_pools, attn_states[l])) {
                        std::fprintf(stderr, "ERROR: attn_state_assign_ext failed L%d\n", l);
                        std::exit(1);
                    }
                    strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
                    ++a_idx;
                }
            }
            strata::q4lite::attn_set_kv_format(hot_fmt);
            std::fprintf(stderr,
                         "[mix] hybrid KV (%s): hot=%s cold=%s max_ctx=%d | %d/10 QSA layers VRAM (%.1f MiB), %d/10 pinned DDR5 RAM (%.1f MiB), ix_vram=%.1f MiB\n",
                         (cold_fmt != hot_fmt) ? "Step 2" : "Step 1",
                         strata::q4lite::attn_kv_format_name(hot_fmt),
                         strata::q4lite::attn_kv_format_name(cold_fmt),
                         max_ctx,
                         n_vram, static_cast<double>(n_vram) * static_cast<double>(hot_layer_bytes) / 1048576.0,
                         n_ram, static_cast<double>(n_ram) * static_cast<double>(cold_layer_bytes) / 1048576.0,
                         static_cast<double>(ext_sb * 10) / 1048576.0);
        } else {
            const size_t a_sb = ((strata::q4lite::attn_state_bytes(attn_shape, max_ctx) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_state_buf, a_sb * 10), "attn_states");
            int a_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    uint8_t* base = d_attn_state_buf + static_cast<size_t>(a_idx++) * a_sb;
                    strata::q4lite::attn_state_assign(attn_shape, max_ctx, base, attn_states[l]);
                    strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
                }
            }
        }
        const size_t a_scb = strata::q4lite::attn_scratch_bytes(attn_shape, alloc_n, max_ctx);
        check_hip(hipMalloc(&d_attn_scratch_buf, a_scb), "attn_scratch");
        strata::q4lite::attn_scratch_assign(attn_shape, alloc_n, max_ctx, d_attn_scratch_buf, attn_scratch);
        check_hip(hipMalloc(&d_attn_dec_buf, strata::q4lite::attn_decode_dev_bytes()), "attn_dec_dev");
        strata::q4lite::attn_decode_dev_assign(d_attn_dec_buf, attn_dec_dev);

        if (enable_spec) {
            const size_t g_vbb = ((strata::q4lite::gdn_verify_bytes(gdn_shape) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_gdn_vb_buf, g_vbb * 30), "gdn_vb");
            int gv_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (!model.layers()[l].is_qsa) {
                    strata::q4lite::gdn_verify_assign(gdn_shape, d_gdn_vb_buf + static_cast<size_t>(gv_idx++) * g_vbb, gdn_vb[l]);
                }
            }
            const size_t a_vbb = ((strata::q4lite::attn_verify_bytes(attn_shape) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_vb_buf, a_vbb * 10), "attn_vb");
            int av_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    strata::q4lite::attn_verify_assign(attn_shape, d_attn_vb_buf + static_cast<size_t>(av_idx++) * a_vbb, attn_vb[l]);
                }
            }
            check_hip(hipMalloc(&d_attn_win_buf, strata::q4lite::attn_win_dev_bytes(attn_shape)), "attn_win_dev");
            strata::q4lite::attn_win_dev_assign(attn_shape, d_attn_win_buf, attn_win_dev);
            check_hip(hipMalloc(&d_win_ids, kMaxN * sizeof(int32_t)), "d_win_ids");
            // Coalesce d_argmax[0..kMaxN-1] + d_keep into one contiguous [kMaxN + 1] buffer
            // so verify_step() reads both in a single pinned D2H DMA instead of two transfers.
            static_assert(sizeof(int) == sizeof(int32_t), "int must be 32-bit");
            check_hip(hipMalloc(&d_spec_out, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t)), "d_spec_out");
            d_argmax = d_spec_out;
            d_keep = d_spec_out + kMaxN;
            check_hip(hipHostMalloc(&h_win_ids_pinned, kMaxN * sizeof(int32_t)), "h_win_ids_pinned");
            check_hip(hipHostMalloc(&h_spec_out_pinned, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t)), "h_spec_out_pinned");
            h_argmax_pinned = h_spec_out_pinned;
            h_keep_pinned = h_spec_out_pinned + kMaxN;
        }

        // Allocate activation buffers (sized for alloc_n = 1 or kMaxN)
        const size_t N = static_cast<size_t>(alloc_n);
        auto alloc_f = [](float** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(float)), w); };
        alloc_f(&d_embed, N * kD, "d_embed");
        alloc_f(&d_h, N * kHD, "d_h");
        alloc_f(&d_hn, N * kHD, "d_hn");
        alloc_f(&d_t, N * kHcRank, "d_t");
        alloc_f(&d_u, N * kHD, "d_u");
        alloc_f(&d_raw, N * kHc, "d_raw");
        alloc_f(&d_x, N * kD, "d_x");
        alloc_f(&d_xr, N * kD, "d_xr");
        alloc_f(&d_xr_moe, N * kD, "d_xr_moe");
        alloc_f(&d_y, N * kD, "d_y");
        alloc_f(&d_qkv, N * 8192, "d_qkv");
        alloc_f(&d_z, N * 4096, "d_z");
        alloc_f(&d_a, N * 32, "d_a");
        alloc_f(&d_b, N * 32, "d_b");
        alloc_f(&d_mix_out, N * 4096, "d_mix_out");
        alloc_f(&d_mix_rot, N * 4096, "d_mix_rot");
        alloc_f(&d_k, N * 512, "d_k");
        alloc_f(&d_v, N * 512, "d_v");
        alloc_f(&d_ixqk, N * 640, "d_ixqk");
        alloc_f(&d_rlog, N * kNExp, "d_rlog");
        alloc_f(&d_rw, N * kTopK, "d_rw");
        alloc_f(&d_sg, N, "d_sg");
        check_hip(hipMalloc(&d_ridx, N * kTopK * sizeof(int)), "d_ridx");
        check_hip(hipMalloc(&d_rctr, N * sizeof(unsigned int)), "d_rctr");
        check_hip(hipMemsetAsync(d_rctr, 0, N * sizeof(unsigned int), stream), "d_rctr memset");
        alloc_f(&d_gu, N * kTopK * 2 * kIMoe, "d_gu");
        alloc_f(&d_hrot, N * kTopK * kIMoe, "d_hrot");
        alloc_f(&d_moe_out, N * kD, "d_moe_out");
        alloc_f(&d_down_tmp, N * kTopK * kD, "d_down_tmp");
        check_hip(hipMalloc(&d_dedup_plan, sizeof(strata::kernels::Mix1DedupPlan)), "d_dedup_plan");
        {
            const char* env_pf = std::getenv("STRATA_MIX_PF_FUSE");
            use_pf_fuse = !(env_pf && std::atoi(env_pf) == 0);
        }
        if (enable_spec) {
            const char* env_dedup = std::getenv("STRATA_MIX_DEDUP_MOE");
            use_dedup_moe = !(env_dedup && std::atoi(env_dedup) == 0);
            const char* env_fuse_dense = std::getenv("STRATA_MIX_FUSE_DENSE_PROJ");
            use_fuse_dense_proj = !(env_fuse_dense && std::atoi(env_fuse_dense) == 0);
            const char* env_micro = std::getenv("STRATA_MIX_MICRO_FUSE");
            use_micro_fuse = !(env_micro && std::atoi(env_micro) == 0);
        }
        alloc_f(&d_sh_g, N * kIShared, "d_sh_g");
        alloc_f(&d_sh_u, N * kIShared, "d_sh_u");
        alloc_f(&d_sh_a, N * kIShared, "d_sh_a");
        alloc_f(&d_sh_ar, N * kIShared, "d_sh_ar");
        alloc_f(&d_sh_y, N * kD, "d_sh_y");
        alloc_f(&d_logits, N * kV, "d_logits");
        if (!d_argmax) check_hip(hipMalloc(&d_argmax, N * sizeof(int)), "d_argmax");

        alloc_f(&d_ple_emb, N * kPleDim, "d_ple_emb");
        alloc_f(&d_ple_key, N * kHD, "d_ple_key");
        alloc_f(&d_ple_kn, N * kHD, "d_ple_kn");
        alloc_f(&d_ple_qn, N * kHD, "d_ple_qn");
        alloc_f(&d_ple_val, N * kD, "d_ple_val");
        alloc_f(&d_ple_gv, N * kHD, "d_ple_gv");
        alloc_f(&d_ple_gvn, N * kHD, "d_ple_gvn");
        alloc_f(&d_ple_hist, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_hist");
        alloc_f(&d_ple_tmp, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_tmp");
        check_hip(hipMemsetAsync(d_ple_hist, 0, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram * sizeof(float), stream), "ple_hist");

        check_hip(hipHostMalloc(&h_embed_pinned, N * kD * sizeof(float)), "h_embed_pinned");
        check_hip(hipHostMalloc(&h_ple_pinned, N * kPleDim * sizeof(float)), "h_ple_pinned");
        if (!h_argmax_pinned) check_hip(hipHostMalloc(&h_argmax_pinned, N * sizeof(int)), "h_argmax_pinned");
        check_hip(hipStreamSynchronize(stream), "init sync");
    }

    static bool has_active_lora(const std::vector<DenseLoraGpu>& list) {
        for (const auto& p : list) {
            if (p.scale == 0.0f || p.rank <= 0) continue;
            if (p.is_q8_0) {
                if (p.A_q8 && p.B_q8) return true;
            } else {
                if (p.A && p.B) return true;
            }
        }
        return false;
    }

    void apply_dense_lora_list(const std::vector<DenseLoraGpu>& list, const float* d_in,
                               float* d_z_buf, float* d_out, int T, int N_out, int K_in, hipStream_t st) const {
        if (list.empty()) return;
        strata::kernels::StrataMixLoraSlotArg f16_slots[strata::kernels::kMixLoraBatchMaxSlots];
        int n_f16 = 0;
        auto flush_f16 = [&]() {
            if (n_f16 >= 2) {
                strata::kernels::launch_mix_lora_batch_2d_f16(
                    f16_slots, n_f16, d_in, d_out, T, N_out, K_in, st);
            } else if (n_f16 == 1) {
                const auto& s0 = f16_slots[0];
                strata::kernels::mix_dense_lora_add_f16_f32(
                    s0.A_f16, s0.B_f16, d_in, d_z_buf, d_out, T, N_out, s0.rank, K_in, s0.eff_scale, st);
            }
            n_f16 = 0;
        };
        strata::kernels::StrataMixLoraQ8SlotArg q8_slots[strata::kernels::kMixLoraBatchMaxSlots];
        int n_q8 = 0;
        auto flush_q8 = [&]() {
            if (n_q8 >= 2) {
                strata::kernels::launch_mix_lora_batch_2d_q8_0(
                    q8_slots, n_q8, d_in, d_out, T, N_out, K_in, st);
            } else if (n_q8 == 1) {
                const auto& s0 = q8_slots[0];
                strata::kernels::mix_dense_lora_add_q8_0_f32(
                    static_cast<const uint8_t*>(s0.A_q8), static_cast<const uint8_t*>(s0.B_q8),
                    d_in, d_z_buf, d_out, T, N_out, s0.rank, K_in, s0.eff_scale, st);
            }
            n_q8 = 0;
        };
        for (const auto& p : list) {
            if (p.scale == 0.0f || p.rank <= 0) continue;
            if (p.is_q8_0) {
                if (!p.A_q8 || !p.B_q8) continue;
                if (n_q8 == strata::kernels::kMixLoraBatchMaxSlots) flush_q8();
                q8_slots[n_q8++] = strata::kernels::StrataMixLoraQ8SlotArg{p.A_q8, p.B_q8, p.rank, p.scale, 0};
            } else {
                if (!p.A || !p.B) continue;
                if (n_f16 == strata::kernels::kMixLoraBatchMaxSlots) flush_f16();
                f16_slots[n_f16++] = strata::kernels::StrataMixLoraSlotArg{p.A, p.B, p.rank, p.scale, 0};
            }
        }
        flush_q8();
        flush_f16();
    }

    void apply_gdn_qkv_z_lora(const LayerLoraGpu& layer, const float* d_in,
                              float* d_z_buf, float* d_out_qkv, float* d_out_z,
                              int T, int N_qkv, int N_z, int K_in, hipStream_t st) const {
        if (layer.shared_a_pair) {
            for (size_t i = 0; i < layer.gdn_qkv.size(); ++i) {
                const auto& q = layer.gdn_qkv[i];
                const auto& z = layer.gdn_z[i];
                if (q.scale == 0.0f && z.scale == 0.0f) continue;
                if (q.rank <= 0) continue;
                if (q.is_q8_0) {
                    if (!q.A_q8 || !q.B_q8 || !z.B_q8) continue;
                    if (q.scale != 0.0f && z.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_pair_shared_a_add_q8_0_f32(
                            q.A_q8, q.B_q8, z.B_q8, d_in, d_z_buf, d_out_qkv, d_out_z,
                            T, N_qkv, N_z, q.rank, K_in, q.scale, z.scale, st);
                    } else if (q.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_add_q8_0_f32(
                            q.A_q8, q.B_q8, d_in, d_z_buf, d_out_qkv, T, N_qkv, q.rank, K_in, q.scale, st);
                    } else {
                        strata::kernels::mix_dense_lora_add_q8_0_f32(
                            z.A_q8, z.B_q8, d_in, d_z_buf, d_out_z, T, N_z, z.rank, K_in, z.scale, st);
                    }
                } else {
                    if (!q.A || !q.B || !z.B) continue;
                    if (q.scale != 0.0f && z.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_pair_shared_a_add_f16_f32(
                            q.A, q.B, z.B, d_in, d_z_buf, d_out_qkv, d_out_z,
                            T, N_qkv, N_z, q.rank, K_in, q.scale, z.scale, st);
                    } else if (q.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_add_f16_f32(
                            q.A, q.B, d_in, d_z_buf, d_out_qkv, T, N_qkv, q.rank, K_in, q.scale, st);
                    } else {
                        strata::kernels::mix_dense_lora_add_f16_f32(
                            z.A, z.B, d_in, d_z_buf, d_out_z, T, N_z, z.rank, K_in, z.scale, st);
                    }
                }
            }
            return;
        }
        apply_dense_lora_list(layer.gdn_qkv, d_in, d_z_buf, d_out_qkv, T, N_qkv, K_in, st);
        apply_dense_lora_list(layer.gdn_z, d_in, d_z_buf, d_out_z, T, N_z, K_in, st);
    }

    void apply_moe_gate_up_lora(const LayerLoraGpu& layer, const float* d_in_x,
                                const int32_t* d_ids, float* d_gu_buf,
                                int T, int top_k, hipStream_t st) const {
        auto run_gu_list = [&](const std::vector<DenseLoraGpu>& list, bool is_up) {
            strata::kernels::StrataMixLoraQ8SlotArg q8_slots[strata::kernels::kMixLoraBatchMaxSlots];
            int n_q8 = 0;
            auto flush_q8 = [&]() {
                if (n_q8 >= 2) {
                    strata::kernels::launch_mix_lora_batch_3d_moe_q8_0(
                        q8_slots, n_q8, d_in_x, d_ids, d_gu_buf,
                        T, top_k, kIMoe, kD, st,
                        /*broadcast_x=*/true, /*y_stride=*/2 * kIMoe,
                        /*y_col_offset=*/is_up ? kIMoe : 0);
                } else if (n_q8 == 1) {
                    const auto& s0 = q8_slots[0];
                    strata::kernels::mix_moe_lora_gate_up_add_q8_0_f32(
                        static_cast<const uint8_t*>(s0.A_q8), static_cast<const uint8_t*>(s0.B_q8),
                        d_in_x, d_ids, d_gu_buf,
                        T, top_k, kIMoe, kD, s0.rank, s0.eff_scale, is_up, st);
                }
                n_q8 = 0;
            };
            for (const auto& mp : list) {
                if (mp.scale == 0.0f || mp.rank < 1 || mp.rank > 64) continue;
                if (mp.is_q8_0) {
                    if (!mp.A_q8 || !mp.B_q8) continue;
                    if (n_q8 == strata::kernels::kMixLoraBatchMaxSlots) flush_q8();
                    q8_slots[n_q8++] = strata::kernels::StrataMixLoraQ8SlotArg{
                        mp.A_q8, mp.B_q8, mp.rank, mp.scale, mp.n_exp};
                } else {
                    if (!mp.A || !mp.B) continue;
                    strata::kernels::mix_moe_lora_gate_up_add_f16_f32(
                        mp.A, mp.B, d_in_x, d_ids, d_gu_buf,
                        T, top_k, kIMoe, kD, mp.rank, mp.scale, is_up, st);
                }
            }
            flush_q8();
        };
        run_gu_list(layer.moe_gate, /*is_up=*/false);
        run_gu_list(layer.moe_up, /*is_up=*/true);
    }

    void apply_moe_down_lora(const LayerLoraGpu& layer, const float* d_gu_buf,
                             const int32_t* d_ids, float* d_dn_buf,
                             int T, int top_k, hipStream_t st) const {
        // d_gu_buf holds pre-SwiGLU [gate, up] pairs of width 2 * kIMoe, so all adapters
        // (including stacked Multi-LoRA >= 2) must dispatch through SwiGLU-aware down kernels.
        for (const auto& mp : layer.moe_down) {
            if (mp.scale == 0.0f || mp.rank < 1 || mp.rank > 64) continue;
            if (mp.is_q8_0) {
                if (!mp.A_q8 || !mp.B_q8) continue;
                strata::kernels::mix_moe_lora_down_general_add_q8_0_f32(
                    static_cast<const uint8_t*>(mp.A_q8), static_cast<const uint8_t*>(mp.B_q8),
                    d_gu_buf, d_ids, d_dn_buf,
                    T, top_k, kIMoe, kD, mp.rank, mp.scale, st);
            } else {
                if (!mp.A || !mp.B) continue;
                strata::kernels::mix_moe_lora_down_general_add_f16_f32(
                    mp.A, mp.B, d_gu_buf, d_ids, d_dn_buf,
                    T, top_k, kIMoe, kD, mp.rank, mp.scale, st);
            }
        }
    }

    bool load_lora(const std::string& lhl_path, float user_scale, std::string& err) {
        const int adapter_id = loaded_lora_count;
        size_t added_bytes = 0;
        auto upload_u16 = [&](const std::vector<uint16_t>& v, const char* tag) -> uint16_t* {
            if (v.empty()) return nullptr;
            uint16_t* dst = nullptr;
            const size_t nb = v.size() * sizeof(uint16_t);
            check_hip(hipMalloc(&dst, nb), tag);
            check_hip(hipMemcpy(dst, v.data(), nb, hipMemcpyHostToDevice), tag);
            lora_gpu_allocs.push_back(dst);
            added_bytes += nb;
            return dst;
        };
        auto upload_u8 = [&](const std::vector<uint8_t>& v, const char* tag) -> uint8_t* {
            if (v.empty()) return nullptr;
            uint8_t* dst = nullptr;
            const size_t nb = v.size();
            check_hip(hipMalloc(&dst, nb), tag);
            check_hip(hipMemcpy(dst, v.data(), nb, hipMemcpyHostToDevice), tag);
            lora_gpu_raw_allocs.push_back(dst);
            added_bytes += nb;
            return dst;
        };
        auto ensure_lm_head_z = [&](int rank) {
            if (rank <= lora_z_cap) return;
            if (d_lora_z) { (void)hipFree(d_lora_z); d_lora_z = nullptr; }
            const int cap = std::max(64, rank);
            const size_t z_bytes = static_cast<size_t>(kMaxN) * static_cast<size_t>(cap) * sizeof(float);
            check_hip(hipMalloc(&d_lora_z, z_bytes), "d_lora_z");
            lora_z_cap = cap;
            added_bytes += z_bytes;
        };
        auto ensure_layer_z = [&](int rank) {
            if (rank <= layer_lora_z_cap) return;
            if (d_layer_lora_z) { (void)hipFree(d_layer_lora_z); d_layer_lora_z = nullptr; }
            if (d_layer_lora_z2) { (void)hipFree(d_layer_lora_z2); d_layer_lora_z2 = nullptr; }
            const int cap = std::max(512, rank);
            const size_t lz_bytes = static_cast<size_t>(kMaxN) * static_cast<size_t>(cap) * sizeof(float);
            check_hip(hipMalloc(&d_layer_lora_z, lz_bytes), "d_layer_lora_z");
            check_hip(hipMalloc(&d_layer_lora_z2, lz_bytes), "d_layer_lora_z2");
            layer_lora_z_cap = cap;
            added_bytes += 2 * lz_bytes;
        };

        if (strata::mix::GgufLoraHost::is_gguf_file(lhl_path)) {
            strata::mix::GgufLoraHost g;
            if (!g.load_from_file(lhl_path, kLayers, err, user_scale, /*preserve_q8_0=*/true)) return false;
            const char* env_layer_scales = std::getenv("STRATA_MIX_LORA_LAYER_SCALES");
            if (env_layer_scales && env_layer_scales[0] != '\0') {
                g.apply_layer_scale_spec(env_layer_scales);
            }
            int adapter_max_rank = g.lm_head.valid() ? g.lm_head.rank : 0;
            for (const auto& gl : g.layers) {
                if (gl.attn_q.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.attn_q.rank);
                if (gl.attn_k.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.attn_k.rank);
                if (gl.attn_v.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.attn_v.rank);
                if (gl.gdn_qkv.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.gdn_qkv.rank);
                if (gl.gdn_z.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.gdn_z.rank);
                if (gl.attn_out.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.attn_out.rank);
                if (gl.sh_gate.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.sh_gate.rank);
                if (gl.sh_up.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.sh_up.rank);
                if (gl.sh_down.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.sh_down.rank);
                if (gl.moe_gate.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.moe_gate.rank);
                if (gl.moe_up.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.moe_up.rank);
                if (gl.moe_down.valid()) adapter_max_rank = std::max(adapter_max_rank, gl.moe_down.rank);
            }
            const int adapter_tensors = g.loaded_pair_count * 2;
            if (layer_loras.empty()) {
                layer_loras.resize(static_cast<size_t>(kLayers));
            }
            int lm_r = 0;
            if (g.lm_head.valid()) {
                DenseLoraGpu entry;
                if (g.lm_head.is_q8_0 && (g.lm_head.a_f16.empty() || g.lm_head.b_f16.empty())) {
                    std::vector<uint16_t> a_f16, b_f16;
                    strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(
                        g.lm_head.a_q8, static_cast<size_t>(g.lm_head.rank) * static_cast<size_t>(g.lm_head.k_in), a_f16);
                    strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(
                        g.lm_head.b_q8, static_cast<size_t>(g.lm_head.n_out) * static_cast<size_t>(g.lm_head.rank), b_f16);
                    entry.A = upload_u16(a_f16, "gguf lm_head A");
                    entry.B = upload_u16(b_f16, "gguf lm_head B");
                } else {
                    entry.A = upload_u16(g.lm_head.a_f16, "gguf lm_head A");
                    entry.B = upload_u16(g.lm_head.b_f16, "gguf lm_head B");
                }
                entry.rank = g.lm_head.rank;
                entry.scale = g.lm_head.eff_scale;
                entry.base_ratio = strata::mix::GgufLoraHost::compute_effective_scale(g.lm_head.alpha, entry.rank, 1.0f);
                entry.adapter_id = adapter_id;
                ensure_lm_head_z(entry.rank);
                lm_head_loras.push_back(entry);
                if (!d_lora_A) {
                    d_lora_A = entry.A;
                    d_lora_B = entry.B;
                    lora_rank = entry.rank;
                    lora_eff_scale = entry.scale;
                }
                lm_r = entry.rank;
                max_lora_rank = std::max(max_lora_rank, entry.rank);
            }

            int n_q8_pairs = 0;
            int n_f16_pairs = 0;
            auto append_pair = [&](int il, const strata::mix::GgufLoraPairHost& src,
                                   std::vector<DenseLoraGpu>& dst, const char* tag) -> bool {
                if (!src.valid()) return false;
                const float eff_scale = src.eff_scale * g.get_layer_scale(il);
                if (eff_scale == 0.0f) return false;
                DenseLoraGpu entry;
                entry.is_q8_0 = src.is_q8_0;
                entry.n_exp = src.n_exp;
                if (src.is_q8_0) {
                    entry.A_q8 = upload_u8(src.a_q8, tag);
                    entry.B_q8 = upload_u8(src.b_q8, tag);
                    ++n_q8_pairs;
                } else {
                    entry.A = upload_u16(src.a_f16, tag);
                    entry.B = upload_u16(src.b_f16, tag);
                    ++n_f16_pairs;
                }
                entry.rank = src.rank;
                entry.scale = eff_scale;
                entry.base_ratio = strata::mix::GgufLoraHost::compute_effective_scale(src.alpha, entry.rank, 1.0f);
                entry.adapter_id = adapter_id;
                dst.push_back(entry);
                max_lora_rank = std::max(max_lora_rank, entry.rank);
                return true;
            };

            int n_active_layers = 0;
            for (int il = 0; il < kLayers; ++il) {
                const float layer_scale = g.get_layer_scale(il);
                if (layer_scale == 0.0f) continue;
                const auto& src = g.layers[il];
                auto& dst = layer_loras[il];
                bool any = false;
                any |= append_pair(il, src.attn_q, dst.attn_q, "gguf attn_q");
                any |= append_pair(il, src.attn_k, dst.attn_k, "gguf attn_k");
                any |= append_pair(il, src.attn_v, dst.attn_v, "gguf attn_v");
                // Share device A (or A_q8) between gdn_qkv and gdn_z when identical (split from attn_qkv_gate)
                const float qkv_eff = src.gdn_qkv.eff_scale * layer_scale;
                const float z_eff = src.gdn_z.eff_scale * layer_scale;
                if (src.gdn_qkv.valid() && src.gdn_z.valid() && qkv_eff != 0.0f && z_eff != 0.0f &&
                    src.gdn_qkv.is_q8_0 && src.gdn_z.is_q8_0 && src.gdn_qkv.a_q8 == src.gdn_z.a_q8) {
                    uint8_t* shared_A_q8 = upload_u8(src.gdn_qkv.a_q8, "gguf gdn_qkv_gate A_q8");
                    const float br_qkv = strata::mix::GgufLoraHost::compute_effective_scale(src.gdn_qkv.alpha, src.gdn_qkv.rank, 1.0f);
                    const float br_z = strata::mix::GgufLoraHost::compute_effective_scale(src.gdn_z.alpha, src.gdn_z.rank, 1.0f);
                    DenseLoraGpu qkv_e;
                    qkv_e.is_q8_0 = true;
                    qkv_e.A_q8 = shared_A_q8;
                    qkv_e.B_q8 = upload_u8(src.gdn_qkv.b_q8, "gguf gdn_qkv B_q8");
                    qkv_e.rank = src.gdn_qkv.rank;
                    qkv_e.scale = qkv_eff;
                    qkv_e.base_ratio = br_qkv;
                    qkv_e.adapter_id = adapter_id;
                    DenseLoraGpu z_e;
                    z_e.is_q8_0 = true;
                    z_e.A_q8 = shared_A_q8;
                    z_e.B_q8 = upload_u8(src.gdn_z.b_q8, "gguf gdn_z B_q8");
                    z_e.rank = src.gdn_z.rank;
                    z_e.scale = z_eff;
                    z_e.base_ratio = br_z;
                    z_e.adapter_id = adapter_id;
                    dst.gdn_qkv.push_back(qkv_e);
                    dst.gdn_z.push_back(z_e);
                    n_q8_pairs += 2;
                    max_lora_rank = std::max(max_lora_rank, std::max(qkv_e.rank, z_e.rank));
                    any = true;
                } else if (src.gdn_qkv.valid() && src.gdn_z.valid() && qkv_eff != 0.0f && z_eff != 0.0f &&
                           !src.gdn_qkv.is_q8_0 && !src.gdn_z.is_q8_0 && src.gdn_qkv.a_f16 == src.gdn_z.a_f16) {
                    uint16_t* shared_A = upload_u16(src.gdn_qkv.a_f16, "gguf gdn_qkv_gate A");
                    const float br_qkv = strata::mix::GgufLoraHost::compute_effective_scale(src.gdn_qkv.alpha, src.gdn_qkv.rank, 1.0f);
                    const float br_z = strata::mix::GgufLoraHost::compute_effective_scale(src.gdn_z.alpha, src.gdn_z.rank, 1.0f);
                    DenseLoraGpu qkv_e;
                    qkv_e.A = shared_A;
                    qkv_e.B = upload_u16(src.gdn_qkv.b_f16, "gguf gdn_qkv B");
                    qkv_e.rank = src.gdn_qkv.rank;
                    qkv_e.scale = qkv_eff;
                    qkv_e.base_ratio = br_qkv;
                    qkv_e.adapter_id = adapter_id;
                    DenseLoraGpu z_e;
                    z_e.A = shared_A;
                    z_e.B = upload_u16(src.gdn_z.b_f16, "gguf gdn_z B");
                    z_e.rank = src.gdn_z.rank;
                    z_e.scale = z_eff;
                    z_e.base_ratio = br_z;
                    z_e.adapter_id = adapter_id;
                    dst.gdn_qkv.push_back(qkv_e);
                    dst.gdn_z.push_back(z_e);
                    n_f16_pairs += 2;
                    max_lora_rank = std::max(max_lora_rank, std::max(qkv_e.rank, z_e.rank));
                    any = true;
                } else {
                    any |= append_pair(il, src.gdn_qkv, dst.gdn_qkv, "gguf gdn_qkv");
                    any |= append_pair(il, src.gdn_z, dst.gdn_z, "gguf gdn_z");
                }
                dst.shared_a_pair = (!dst.gdn_qkv.empty() && dst.gdn_qkv.size() == dst.gdn_z.size());
                if (dst.shared_a_pair) {
                    for (size_t i = 0; i < dst.gdn_qkv.size(); ++i) {
                        const auto& q = dst.gdn_qkv[i];
                        const auto& z = dst.gdn_z[i];
                        const bool same_a = (q.is_q8_0 == z.is_q8_0) &&
                                            (q.is_q8_0 ? (q.A_q8 != nullptr && q.A_q8 == z.A_q8)
                                                       : (q.A != nullptr && q.A == z.A));
                        if (!same_a || q.rank != z.rank) {
                            dst.shared_a_pair = false;
                            break;
                        }
                    }
                }
                any |= append_pair(il, src.attn_out, dst.attn_out, "gguf attn_out");
                any |= append_pair(il, src.sh_gate, dst.sh_gate, "gguf sh_gate");
                any |= append_pair(il, src.sh_up, dst.sh_up, "gguf sh_up");
                any |= append_pair(il, src.sh_down, dst.sh_down, "gguf sh_down");
                any |= append_pair(il, src.moe_gate, dst.moe_gate, "gguf moe_gate");
                any |= append_pair(il, src.moe_up, dst.moe_up, "gguf moe_up");
                any |= append_pair(il, src.moe_down, dst.moe_down, "gguf moe_down");
                if (any) ++n_active_layers;
            }
            if (n_active_layers > 0) {
                ensure_layer_z(max_lora_rank);
                has_layer_lora = true;
            }
            loaded_loras.push_back({lhl_path, user_scale, adapter_max_rank, adapter_tensors});
            ++loaded_lora_count;
            const double this_mib = static_cast<double>(added_bytes) / 1048576.0;
            lora_mib += this_mib;
            const char* dtype_label = (n_q8_pairs > 0 && n_f16_pairs == 0) ? "Q8_0"
                                      : (n_q8_pairs > 0 ? "Q8_0+FP16" : "FP16");
            std::fprintf(stderr,
                         "GGUF LORA LOADED [%d]: %s (pairs=%d, split_qkv_gate=%d, layers=%d, lm_head_r=%d, alpha=%.2f, scale=%.3f, +%.2f MiB %s VRAM)\n",
                         loaded_lora_count, lhl_path.c_str(), g.loaded_pair_count, g.split_fused_count,
                         n_active_layers, lm_r, g.alpha_default, user_scale, this_mib, dtype_label);
            if (!g.skipped_tensors.empty()) {
                std::fprintf(stderr, "  [warn] skipped %zu unsupported tensors (first: %s)\n",
                             g.skipped_tensors.size(), g.skipped_tensors.front().c_str());
            }
            invalidate_graphs();
            return true;
        }
        strata::kernels::lm_head_lora::LmHeadLora lora;
        if (!lora.load_from_file(lhl_path, &err)) return false;
        if (lora.n_embd != static_cast<uint32_t>(kD) || lora.n_vocab != static_cast<uint32_t>(kV)) {
            err = "lhl shape mismatch: expected (" + std::to_string(kD) + "," + std::to_string(kV) +
                  "), got (" + std::to_string(lora.n_embd) + "," + std::to_string(lora.n_vocab) + ")";
            return false;
        }
        if (lora.rank == 0 || lora.rank > 64) {
            err = "lhl rank out of supported GPU range (1..64): " + std::to_string(lora.rank);
            return false;
        }
        if (user_scale == 0.0f) {
            loaded_loras.push_back({lhl_path, user_scale, static_cast<int>(lora.rank), 2});
            ++loaded_lora_count;
            return true;
        }
        std::vector<uint16_t> a_f16, b_f16;
        if (lora.dtype == strata::kernels::lm_head_lora::LhlDtype::F16) {
            a_f16 = lora.a_f16;
            b_f16 = lora.b_f16;
        } else {
            a_f16.resize(lora.a_f32.size());
            b_f16.resize(lora.b_f32.size());
            for (size_t i = 0; i < lora.a_f32.size(); ++i) a_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.a_f32[i]);
            for (size_t i = 0; i < lora.b_f32.size(); ++i) b_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.b_f32[i]);
        }
        DenseLoraGpu entry;
        entry.A = upload_u16(a_f16, "lhl d_lora_A");
        entry.B = upload_u16(b_f16, "lhl d_lora_B");
        entry.rank = static_cast<int>(lora.rank);
        entry.base_ratio = lora.effective_scale(1.0f);
        entry.scale = entry.base_ratio * user_scale;
        entry.adapter_id = adapter_id;
        ensure_lm_head_z(entry.rank);
        lm_head_loras.push_back(entry);
        if (!d_lora_A) {
            d_lora_A = entry.A;
            d_lora_B = entry.B;
            lora_rank = entry.rank;
            lora_eff_scale = entry.scale;
        }
        max_lora_rank = std::max(max_lora_rank, entry.rank);
        loaded_loras.push_back({lhl_path, user_scale, entry.rank, 2});
        ++loaded_lora_count;
        lora_mib += static_cast<double>(added_bytes) / 1048576.0;
        invalidate_graphs();
        return true;
    }

    void invalidate_graphs() {
        bool any_exec = (decode_graph_exec != nullptr) || universal_graph_buckets.has_captured_graphs();
        for (int i = 0; !any_exec && i <= kMaxN; ++i) {
            if (verify_graph_exec[i] != nullptr) any_exec = true;
        }
        if (stream && any_exec) (void)hipStreamSynchronize(stream);
        if (decode_graph_exec) {
            (void)hipGraphExecDestroy(decode_graph_exec);
            decode_graph_exec = nullptr;
        }
        decode_warmed = false;
        decode_graph_sig = 0;
        for (int i = 0; i <= kMaxN; ++i) {
            if (verify_graph_exec[i]) {
                (void)hipGraphExecDestroy(verify_graph_exec[i]);
                verify_graph_exec[i] = nullptr;
            }
            verify_warmed[i] = false;
            verify_graph_sig[i] = 0;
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
            (!lm_head_loras.empty() ? 32ULL : 0ULL);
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
        if (fallback_exec && fallback_sig != topo_sig) {
            if (stream) (void)hipStreamSynchronize(stream);
            (void)hipGraphExecDestroy(fallback_exec);
            fallback_exec = nullptr;
            fallback_warmed = false;
        }
        if (!fallback_warmed) {
            body_fn();
            fallback_warmed = true;
            fallback_sig = topo_sig;
            return;
        }
        if (!fallback_exec) {
            check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), tag);
            hipGraph_t g = nullptr;
            try {
                body_fn();
            } catch (...) {
                (void)hipStreamEndCapture(stream, &g);
                if (g) (void)hipGraphDestroy(g);
                throw;
            }
            const hipError_t end_err = hipStreamEndCapture(stream, &g);
            if (end_err != hipSuccess) {
                if (g) (void)hipGraphDestroy(g);
                check_hip(end_err, tag);
            }
            hipGraphExec_t inst = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&inst, g, nullptr, nullptr, 0);
            if (g) (void)hipGraphDestroy(g);
            check_hip(inst_err, tag);
            fallback_exec = inst;
            fallback_sig = topo_sig;
        }
        check_hip(hipGraphLaunch(fallback_exec, stream), tag);
    }

    bool set_lora_scale(int adapter_id, float new_user_scale) {
        if (adapter_id < 0 || adapter_id >= loaded_lora_count || !std::isfinite(new_user_scale)) {
            return false;
        }
        if (static_cast<size_t>(adapter_id) < loaded_loras.size()) {
            loaded_loras[static_cast<size_t>(adapter_id)].scale = new_user_scale;
        }
        auto update_vec = [&](std::vector<DenseLoraGpu>& v) {
            for (auto& e : v) {
                if (e.adapter_id == adapter_id) {
                    e.scale = e.base_ratio * new_user_scale;
                }
            }
        };
        update_vec(lm_head_loras);
        for (const auto& lp : lm_head_loras) {
            if (lp.A == d_lora_A) {
                lora_eff_scale = lp.scale;
                break;
            }
        }
        for (auto& L : layer_loras) {
            update_vec(L.attn_q);
            update_vec(L.attn_k);
            update_vec(L.attn_v);
            update_vec(L.gdn_qkv);
            update_vec(L.gdn_z);
            update_vec(L.attn_out);
            update_vec(L.sh_gate);
            update_vec(L.sh_up);
            update_vec(L.sh_down);
            update_vec(L.moe_gate);
            update_vec(L.moe_up);
            update_vec(L.moe_down);
        }
        invalidate_graphs();
        return true;
    }

    bool set_lora_layer_mask(int adapter_id, int start_layer, int end_layer, float new_user_scale) {
        if (adapter_id < 0 || adapter_id >= loaded_lora_count || !std::isfinite(new_user_scale)) {
            return false;
        }
        if (start_layer < 0 || end_layer < start_layer || end_layer >= kLayers) {
            return false;
        }
        auto update_vec = [&](std::vector<DenseLoraGpu>& v) {
            for (auto& e : v) {
                if (e.adapter_id == adapter_id) {
                    e.scale = e.base_ratio * new_user_scale;
                }
            }
        };
        if (!layer_loras.empty()) {
            const int hi = std::min(end_layer, static_cast<int>(layer_loras.size()) - 1);
            for (int il = start_layer; il <= hi; ++il) {
                auto& L = layer_loras[static_cast<size_t>(il)];
                update_vec(L.attn_q);
                update_vec(L.attn_k);
                update_vec(L.attn_v);
                update_vec(L.gdn_qkv);
                update_vec(L.gdn_z);
                update_vec(L.attn_out);
                update_vec(L.sh_gate);
                update_vec(L.sh_up);
                update_vec(L.sh_down);
                update_vec(L.moe_gate);
                update_vec(L.moe_up);
                update_vec(L.moe_down);
            }
        }
        invalidate_graphs();
        return true;
    }

    int active_lora_count() const {
        if (loaded_lora_count <= 0) return 0;
        std::vector<uint8_t> active(static_cast<size_t>(loaded_lora_count), 0);
        auto scan_vec = [&](const std::vector<DenseLoraGpu>& v) {
            for (const auto& e : v) {
                if (e.scale == 0.0f || e.rank <= 0) continue;
                const bool has_bufs = e.is_q8_0 ? (e.A_q8 && e.B_q8) : (e.A && e.B);
                if (!has_bufs) continue;
                if (e.adapter_id >= 0 && e.adapter_id < loaded_lora_count) {
                    active[static_cast<size_t>(e.adapter_id)] = 1;
                }
            }
        };
        scan_vec(lm_head_loras);
        for (const auto& L : layer_loras) {
            scan_vec(L.attn_q);
            scan_vec(L.attn_k);
            scan_vec(L.attn_v);
            scan_vec(L.gdn_qkv);
            scan_vec(L.gdn_z);
            scan_vec(L.attn_out);
            scan_vec(L.sh_gate);
            scan_vec(L.sh_up);
            scan_vec(L.sh_down);
            scan_vec(L.moe_gate);
            scan_vec(L.moe_up);
            scan_vec(L.moe_down);
        }
        int n_active = 0;
        for (uint8_t flag : active) {
            if (flag) ++n_active;
        }
        return n_active;
    }

    void hc_read(const strata::core::Mix1HcWeights& hw) {
        strata::q4lite::gpu::hc_norm(d_h, hw.norm, 1, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_f32(
            hw.down.d_w, hw.inject.d_w, d_hn, d_t, d_raw, kHcRank, kHc, kD, stream);
        strata::kernels::mix_hc_up_mix_bf16_f32(
            hw.up.d_w, d_t, d_hn, d_x, kHc, kD, kHcRank, stream);
    }

    void hc_read_batch(const strata::core::Mix1HcWeights& hw, int N) {
        strata::q4lite::gpu::hc_norm(d_h, hw.norm, N, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_batch_f32(
            hw.down.d_w, hw.inject.d_w, d_hn, d_t, d_raw, N, kHcRank, kHc, kD, stream);
        strata::kernels::mix_hc_up_mix_bf16_batch_f32(
            hw.up.d_w, d_t, d_hn, d_x, N, kHc, kD, kHcRank, stream);
    }

    void enqueue_40l_verify_commit(int N, const DecodeStepEnvSnapshot* pre_env = nullptr) {
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        std::string err;
        strata::q4lite::gpu::hc_repeat(d_embed, N, kHc, kD, d_h, stream);

        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

            if (L.ple.present && has_ple) {
                // Overlap norm_query(d_h) on stream2 with key+value GEMV + norm_key on stream.
                (void)hipEventRecord(ev_fork, stream);
                (void)hipStreamWaitEvent(stream2, ev_fork, 0);
                strata::q4lite::gpu::hc_norm(d_h, L.ple.norm_query, N, kHc, kD, kEps, d_ple_qn, stream2);
                (void)hipEventRecord(ev_join, stream2);

                strata::kernels::mix_bf16_gemv_quad_batch_f32(
                    L.ple.key.d_w, L.ple.key.N, d_ple_key,
                    L.ple.value.d_w, L.ple.value.N, d_ple_val,
                    nullptr, 0, nullptr,
                    nullptr, 0, nullptr,
                    d_ple_emb, N, L.ple.key.K, stream);
                strata::q4lite::gpu::hc_norm(d_ple_key, L.ple.norm_key, N, kHc, kD, kEps, d_ple_kn, stream);
                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::q4lite::gpu::ple_gate(d_ple_kn, d_ple_qn, d_ple_val, N, kHc, kD, d_ple_gv, stream);
                strata::q4lite::gpu::hc_norm(d_ple_gv, L.ple.norm_conv, N, kHc, kD, kEps, d_ple_gvn, stream);
                strata::q4lite::gpu::ple_conv_only(d_h, d_ple_gv, d_ple_gvn, L.ple.conv, d_ple_hist,
                                                   N, kHD, kPleConvK, kNgram, stream);
            }

            hc_read_batch(L.hc_attn, N);
            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            if (!L.is_qsa) {
                // Overlap GDN a/b gate projections on stream2 with fwht128 + qkv/z + conv on stream (100% disjoint buffers, HIP-Graph safe).
                if (use_micro_fuse) {
                    strata::kernels::mix_gdn_ab_gates_batch_f32(
                        L.gdn.a, L.gdn.b, d_x, L.gdn.dt_bias, L.gdn.ssm_a,
                        gdn_vb[il].gate, gdn_vb[il].beta, N, gdn_shape.hv, kD, stream2);
                } else {
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, N, d_a, d_b, stream2);
                    strata::kernels::mix_gdn_gates_f32(d_a, d_b, L.gdn.dt_bias, L.gdn.ssm_a,
                                                       gdn_vb[il].gate, gdn_vb[il].beta, gdn_shape.hv, N, stream2);
                }
                (void)hipEventRecord(ev_join, stream2);

                strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);
                // Zero-copy GDN verify: write QKV and Z directly into gdn_vb[il], eliminating 60 D2D memcpys/round.
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_pair_batch_f32(
                        L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, gdn_vb[il].qkv, L.gdn.qkv.N,
                        L.gdn.z.d_codes, L.gdn.z.d_scale, gdn_vb[il].z, L.gdn.z.N,
                        d_xr, N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, gdn_vb[il].qkv,
                                                             N, L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                             kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, gdn_vb[il].z,
                                                             N, L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                             kMadA, kMadB, stream);
                }
                if (has_layer_lora) {
                    apply_gdn_qkv_z_lora(layer_loras[il], d_x, d_layer_lora_z,
                                         gdn_vb[il].qkv, gdn_vb[il].z, N, L.gdn.qkv.N, L.gdn.z.N, kD, stream);
                }
                strata::kernels::gdn_conv_l2_multi(gdn_states[il].hist, gdn_vb[il].qkv, L.gdn.conv, gdn_vb[il].h,
                                                   gdn_shape.conv_dim(), 2 * gdn_shape.hk, kEps, N, stream);
                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::gdn_step_norm_multi(gdn_states[il].S, gdn_vb[il].h, gdn_shape.conv_dim(),
                                                     gdn_vb[il].gate, gdn_vb[il].beta, gdn_vb[il].z, L.gdn.norm,
                                                     kEps, d_mix_out, gdn_shape.hk, gdn_shape.hv, N, nullptr, stream);
                gdn_vb[il].n = N;
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                         N, L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                         kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, N, kD, 4096, stream);
                }
            } else {
                // Overlap QSA ix_qk projection on stream2 with fwht128 + q/k/v projections on stream.
                strata::kernels::mix_bf16_gemv_batch_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, N, L.attn.ix_qk.N, L.attn.ix_qk.K, stream2);
                (void)hipEventRecord(ev_join, stream2);

                strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_triple_batch_f32(
                        L.attn.q.d_codes, L.attn.q.d_scale, d_qkv, L.attn.q.N,
                        L.attn.k.d_codes, L.attn.k.d_scale, d_k, L.attn.k.N,
                        L.attn.v.d_codes, L.attn.v.d_scale, d_v, L.attn.v.N,
                        d_xr, N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_gemv_batch_f32(L.attn.q.d_codes, L.attn.q.d_scale, d_xr, d_qkv,
                                                             N, L.attn.q.N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16,
                                                             kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_batch_f32(L.attn.k.d_codes, L.attn.k.d_scale, d_xr, d_k,
                                                             N, L.attn.k.N, L.attn.k.K, L.attn.k.bits, L.attn.k.group_bf16,
                                                             kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_batch_f32(L.attn.v.d_codes, L.attn.v.d_scale, d_xr, d_v,
                                                             N, L.attn.v.N, L.attn.v.K, L.attn.v.bits, L.attn.v.group_bf16,
                                                             kMadA, kMadB, stream);
                }
                if (has_layer_lora) {
                    apply_dense_lora_list(layer_loras[il].attn_q, d_x, d_layer_lora_z, d_qkv, N, L.attn.q.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_k, d_x, d_layer_lora_z, d_k, N, L.attn.k.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_v, d_x, d_layer_lora_z, d_v, N, L.attn.v.N, kD, stream);
                }
                (void)hipStreamWaitEvent(stream, ev_join, 0);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_win_dev, attn_vb[il],
                                                     N, d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, err)) {
                    std::fprintf(stderr, "ERROR: attn_window_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                         N, L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                         kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, N, kD, 4096, stream);
                }
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, N, kHc, kD, stream);

            hc_read_batch(L.hc_mlp, N);
            strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);

            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            if (use_fuse_dense_proj) {
                strata::kernels::mix_mad1_gemv_pair_batch_f32(
                    L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_sh_g, L.moe.sh_gate.N,
                    L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_sh_u, L.moe.sh_up.N,
                    d_xr, N, L.moe.sh_gate.K, L.moe.sh_gate.bits, L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            } else {
                strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                                         N, L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                                         L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
                strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                                         N, L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                                         L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            }
            if (has_layer_lora) {
                apply_dense_lora_list(layer_loras[il].sh_gate, d_x, d_layer_lora_z2, d_sh_g, N, kIShared, kD, stream2);
                apply_dense_lora_list(layer_loras[il].sh_up, d_x, d_layer_lora_z2, d_sh_u, N, kIShared, kD, stream2);
            }
            const bool need_sh_lora = (has_layer_lora && has_active_lora(layer_loras[il].sh_down));
            if (use_micro_fuse && !need_sh_lora) {
                strata::kernels::mix_swiglu_fwht128_batch_f32(d_sh_g, d_sh_u, d_sh_ar, N, kIShared, stream2);
            } else {
                strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, N * kIShared, stream2);
                strata::kernels::mix_fwht128_batch_f32(d_sh_a, d_sh_ar, N, kIShared, stream2);
            }
            strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                                     N, L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                                     L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            if (need_sh_lora) {
                apply_dense_lora_list(layer_loras[il].sh_down, d_sh_a, d_layer_lora_z2, d_sh_y, N, kD, kIShared, stream2);
            }
            (void)hipEventRecord(ev_join, stream2);

            const int eff_top_k = step_env.top_k_for_layer(il);
            const bool need_mass_prune = (step_env.mass_th > 0.0f && il >= 6 && il <= 35);
            const bool vc_has_moe_lora = has_layer_lora &&
                (has_active_lora(layer_loras[il].moe_gate) ||
                 has_active_lora(layer_loras[il].moe_up) ||
                 has_active_lora(layer_loras[il].moe_down));
            const bool use_dedup_here = (use_dedup_moe && N >= 2 && N <= 4) || (vc_has_moe_lora && N >= 1 && N <= kMaxN);
            const bool fuse_dedup_in_router = use_dedup_here && !need_mass_prune &&
                strata::q4lite::gpu::router_fused_builds_dedup_plan(N, eff_top_k);
            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, eff_top_k, /*norm_topk=*/true, N,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream,
                                              fuse_dedup_in_router ? static_cast<void*>(d_dedup_plan) : nullptr);
            if (need_mass_prune) {
                strata::kernels::mix_router_prune_mass_f32(d_ridx, d_rw, N, eff_top_k, step_env.mass_min_k, step_env.mass_th, stream);
            }

            if (use_dedup_here) {
                const int32_t* plan_top_ids = fuse_dedup_in_router ? nullptr : d_ridx;
                if (vc_has_moe_lora) {
                    strata::kernels::mix_mad1_moe_topk_dedup_gate_up_batch_f32(
                        L.d_gate_up_table, plan_top_ids, /*d_x=*/nullptr, d_xr,
                        d_gu, d_dedup_plan, N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                    apply_moe_gate_up_lora(layer_loras[il], d_x, d_ridx, d_gu, N, eff_top_k, stream);
                    strata::kernels::mix_mad1_moe_topk_dedup_down_batch_f32(
                        L.d_down_table, d_gu, d_hrot, d_down_tmp, d_dedup_plan,
                        N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                    apply_moe_down_lora(layer_loras[il], d_gu, d_ridx, d_down_tmp, N, eff_top_k, stream);
                } else {
                    strata::kernels::mix_mad1_moe_topk_dedup_batch_f32(
                        L.d_gate_up_table, L.d_down_table, plan_top_ids, /*d_x=*/nullptr, d_xr,
                        d_gu, d_hrot, d_down_tmp, d_dedup_plan, N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                }

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_combine_shared_hc_inject_batch_f32(
                    d_h, d_down_tmp, d_rw, d_sh_y, d_sg, d_raw, N, eff_top_k, kHc, kD, stream);
            } else {
                strata::kernels::mix_mad1_moe_topk_batch_f32(L.d_gate_up_table, L.d_down_table,
                                                             d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                             N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, N, kHc, kD, stream);
            }
        }

        // Final mixer + lm_head (+ optional GPU LoRA) + argmax + greedy accept on device
        hc_read_batch(model.mixer(), N);
        const auto& head = model.lm_head();
        strata::kernels::mix_i8_bf16g_gemv_batch_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, N, head.N, head.K, stream);
        for (const auto& lp : lm_head_loras) {
            if (lp.scale == 0.0f) continue;
            if (lp.A && lp.B && lp.rank > 0) {
                strata::kernels::mix_lm_head_lora_add_f16_f32(
                    lp.A, lp.B, d_x, d_lora_z, d_logits, N, head.N, lp.rank, head.K, lp.scale, stream);
            }
        }
        strata::q4lite::gpu::argmax_rows_q4(d_logits, N, kV, d_argmax, 0, stream);
        strata::q4lite::gpu::spec_accept(d_argmax, d_win_ids, N, d_keep, stream);

        // Commit accepted prefix (1..N) across PLE + 30 GDN + 10 QSA layers in parallel on stream + stream2 inside the same graph.
        // When STRATA_Q4_GDN_COMMIT_STATE_ONLY != 0 (default 1), gdn_commit_dev only touches per-layer state (zero shared scratch),
        // so we can balance GDN commits across both streams alongside QSA + PLE commits.
        static const bool gdn_commit_state_only = []() {
            const char* v = std::getenv("STRATA_Q4_GDN_COMMIT_STATE_ONLY");
            return !(v && std::atoi(v) == 0);
        }();
        (void)hipEventRecord(ev_fork, stream);
        (void)hipStreamWaitEvent(stream2, ev_fork, 0);
        if (has_ple) {
            strata::q4lite::gpu::ple_hist_commit(d_ple_gvn, d_ple_hist, d_ple_tmp, d_keep, kHD, kPleConvK, kNgram, stream2);
        }
        int gdn_seen = 0;
        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];
            if (!L.is_qsa) {
                const bool use_s2 = gdn_commit_state_only && ((gdn_seen & 1) == 1) && (gdn_seen < 24);
                ++gdn_seen;
                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_commit_dev(gdn_shape, gw, gdn_states[il], gdn_scratch, gdn_vb[il], N, d_keep, use_s2 ? stream2 : stream, err)) {
                    std::fprintf(stderr, "ERROR: gdn_commit_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
            } else {
                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_commit_dev(attn_shape, aw, attn_states[il], attn_win_dev, attn_vb[il], N, d_keep, stream2, err)) {
                    std::fprintf(stderr, "ERROR: attn_window_commit_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
            }
        }
        (void)hipEventRecord(ev_join, stream2);
        (void)hipStreamWaitEvent(stream, ev_join, 0);
    }

    void verify_step(const int32_t* win_ids, int N, int32_t* out_am, int& out_keep) {
        if (!win_ids || !out_am) {
            out_keep = 0;
            return;
        }
        N = std::clamp(N, 1, kMaxN);
        if (step_h2d_inflight) {
            check_hip(hipEventSynchronize(ev_step_h2d), "verify wait step h2d");
            step_h2d_inflight = false;
        }
        std::string err;
        for (int i = 0; i < N; ++i) {
            model.embed_row_f32(win_ids[i], h_embed_pinned + static_cast<size_t>(i) * kD);
            h_win_ids_pinned[i] = win_ids[i];
        }
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, static_cast<size_t>(N) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "verify emb H2D");
        check_hip(hipMemcpyAsync(d_win_ids, h_win_ids_pinned, static_cast<size_t>(N) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "verify ids H2D");

        if (has_ple) {
            int32_t tmp_ctx[2] = {ple_ctx[0], ple_ctx[1]};
            uint32_t rows[kMaxN * 16];
            ple_hash.rows(win_ids, N, tmp_ctx, rows);
            if (!ple_table->gather_batch(rows, N, h_ple_pinned, err)) {
                std::fprintf(stderr, "ERROR: PLE verify gather: %s\n", err.c_str());
                std::exit(1);
            }
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, static_cast<size_t>(N) * kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "verify ple H2D");
        }

        const DecodeStepEnvSnapshot step_env = DecodeStepEnvSnapshot::capture();
        strata::q4lite::attn_win_set_pos(attn_shape, attn_win_dev, pos, N, stream);
        if (use_graph) {
            run_or_capture_bucketed_graph(/*mode_tag=*/1, N, pos + N, step_env,
                                          verify_warmed[N], verify_graph_exec[N], verify_graph_sig[N],
                                          [&]() { enqueue_40l_verify_commit(N, &step_env); }, "vgraph");
        } else {
            enqueue_40l_verify_commit(N, &step_env);
        }

        // Single coalesced D2H DMA for d_argmax[0..kMaxN-1] + d_keep (24 bytes).
        check_hip(hipMemcpyAsync(h_spec_out_pinned, d_spec_out,
                                 static_cast<size_t>(kMaxN + 1) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream),
                  "spec_out D2H");
        check_hip(hipStreamSynchronize(stream), "verify sync");

        out_keep = std::clamp(*h_keep_pinned, 1, N);
        for (int i = 0; i < N; ++i) out_am[i] = h_argmax_pinned[i];
        // Advance ple_ctx & pos by the exact accepted prefix (win_ids[0..out_keep-1])
        for (int i = 0; i < out_keep; ++i) {
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = win_ids[i];
        }
        pos += out_keep;
    }

    void enqueue_40l_body(bool use_dev_pos, bool want_next, const DecodeStepEnvSnapshot* pre_env = nullptr) {
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        std::string err;
        strata::q4lite::gpu::hc_repeat(d_embed, 1, kHc, kD, d_h, stream);

        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

            if (L.ple.present && has_ple) {
                strata::kernels::mix_bf16_gemv_f32(L.ple.key.d_w, d_ple_emb, d_ple_key, L.ple.key.N, L.ple.key.K, stream);
                strata::q4lite::gpu::hc_norm(d_ple_key, L.ple.norm_key, 1, kHc, kD, kEps, d_ple_kn, stream);
                strata::kernels::mix_bf16_gemv_f32(L.ple.value.d_w, d_ple_emb, d_ple_val, L.ple.value.N, L.ple.value.K, stream);
                strata::q4lite::gpu::hc_norm(d_h, L.ple.norm_query, 1, kHc, kD, kEps, d_ple_qn, stream);
                strata::q4lite::gpu::ple_gate(d_ple_kn, d_ple_qn, d_ple_val, 1, kHc, kD, d_ple_gv, stream);
                strata::q4lite::gpu::hc_norm(d_ple_gv, L.ple.norm_conv, 1, kHc, kD, kEps, d_ple_gvn, stream);
                strata::q4lite::gpu::ple_conv_add(d_h, d_ple_gv, d_ple_gvn, L.ple.conv, d_ple_hist, d_ple_tmp,
                                                  1, kHD, kPleConvK, kNgram, stream);
            }

            hc_read(L.hc_attn);
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            if (!L.is_qsa) {
                strata::kernels::mix_mad1_gemv_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, d_qkv,
                                                   L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, d_z,
                                                   L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora) {
                    apply_gdn_qkv_z_lora(layer_loras[il], d_x, d_layer_lora_z,
                                         d_qkv, d_z, 1, L.gdn.qkv.N, L.gdn.z.N, kD, stream);
                }
                strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, 1, d_a, d_b, stream);

                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], gdn_scratch,
                                             d_qkv, d_z, d_a, d_b, 1, d_mix_out, stream, err)) {
                    std::fprintf(stderr, "ERROR: gdn_run L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                   L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, 1, kD, 4096, stream);
                }
            } else {
                strata::kernels::mix_mad1_gemv_f32(L.attn.q.d_codes, L.attn.q.d_scale, d_xr, d_qkv,
                                                   L.attn.q.N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.k.d_codes, L.attn.k.d_scale, d_xr, d_k,
                                                   L.attn.k.N, L.attn.k.K, L.attn.k.bits, L.attn.k.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.v.d_codes, L.attn.v.d_scale, d_xr, d_v,
                                                   L.attn.v.N, L.attn.v.K, L.attn.v.bits, L.attn.v.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora) {
                    apply_dense_lora_list(layer_loras[il].attn_q, d_x, d_layer_lora_z, d_qkv, 1, L.attn.q.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_k, d_x, d_layer_lora_z, d_k, 1, L.attn.k.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_v, d_x, d_layer_lora_z, d_v, 1, L.attn.v.N, kD, stream);
                }
                strata::kernels::mix_bf16_gemv_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                const bool ok = use_dev_pos
                    ? strata::q4lite::attn_decode_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_dec_dev,
                                                      d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, err)
                    : strata::q4lite::attn_run(attn_shape, aw, attn_states[il], attn_scratch,
                                               d_qkv, d_k, d_v, d_ixqk, 1, pos, d_mix_out, stream, err);
                if (!ok) {
                    std::fprintf(stderr, "ERROR: attn L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                   L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, 1, kD, 4096, stream);
                }
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, 1, kHc, kD, stream);

            hc_read(L.hc_mlp);
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            // Fork shared expert onto stream2 in parallel with router + routed top-8 MoE on stream
            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                               L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                               L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                               L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                               L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            if (has_layer_lora) {
                apply_dense_lora_list(layer_loras[il].sh_gate, d_x, d_layer_lora_z2, d_sh_g, 1, kIShared, kD, stream2);
                apply_dense_lora_list(layer_loras[il].sh_up, d_x, d_layer_lora_z2, d_sh_u, 1, kIShared, kD, stream2);
            }
            strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, kIShared, stream2);
            strata::kernels::mix_fwht128_f32(d_sh_a, d_sh_ar, kIShared, stream2);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                               L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                               L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            if (has_layer_lora && !layer_loras[il].sh_down.empty()) {
                apply_dense_lora_list(layer_loras[il].sh_down, d_sh_a, d_layer_lora_z2, d_sh_y, 1, kD, kIShared, stream2);
            }
            (void)hipEventRecord(ev_join, stream2);

            const int eff_top_k = step_env.top_k_for_layer(il);
            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, eff_top_k, /*norm_topk=*/true, 1,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);
            if (step_env.mass_th > 0.0f && il >= 6 && il <= 35) {
                strata::kernels::mix_router_prune_mass_f32(d_ridx, d_rw, 1, eff_top_k, step_env.mass_min_k, step_env.mass_th, stream);
            }

            const bool dec_has_moe_lora = has_layer_lora &&
                (has_active_lora(layer_loras[il].moe_gate) ||
                 has_active_lora(layer_loras[il].moe_up) ||
                 has_active_lora(layer_loras[il].moe_down));
            if (dec_has_moe_lora) {
                strata::kernels::mix_mad1_moe_topk_dedup_gate_up_batch_f32(
                    L.d_gate_up_table, d_ridx, /*d_x=*/nullptr, d_xr,
                    d_gu, d_dedup_plan, 1, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                apply_moe_gate_up_lora(layer_loras[il], d_x, d_ridx, d_gu, 1, eff_top_k, stream);
                strata::kernels::mix_mad1_moe_topk_dedup_down_batch_f32(
                    L.d_down_table, d_gu, d_hrot, d_down_tmp, d_dedup_plan,
                    1, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                apply_moe_down_lora(layer_loras[il], d_gu, d_ridx, d_down_tmp, 1, eff_top_k, stream);
                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_combine_shared_hc_inject_batch_f32(
                    d_h, d_down_tmp, d_rw, d_sh_y, d_sg, d_raw, 1, eff_top_k, kHc, kD, stream);
            } else {
                strata::kernels::mix_mad1_moe_topk_f32(L.d_gate_up_table, L.d_down_table,
                                                       d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                       eff_top_k, kD, kIMoe, kMadA, kMadB, stream);

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_add_shared_hc_inject_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, kHc, kD, stream);
            }
        }

        if (want_next) {
            hc_read(model.mixer());
            const auto& head = model.lm_head();
            strata::kernels::mix_i8_bf16g_gemv_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, head.N, head.K, stream);
            for (const auto& lp : lm_head_loras) {
                if (lp.scale == 0.0f) continue;
                if (lp.A && lp.B && lp.rank > 0) {
                    strata::kernels::mix_lm_head_lora_add_f16_f32(
                        lp.A, lp.B, d_x, d_lora_z, d_logits, 1, head.N, lp.rank, head.K, lp.scale, stream);
                }
            }
            strata::q4lite::gpu::argmax_rows_q4(d_logits, 1, kV, d_argmax, 0, stream);
        }
    }

    int step(int32_t token_id, bool want_next, bool debug = false) {
        if (step_h2d_inflight) {
            check_hip(hipEventSynchronize(ev_step_h2d), "step wait prev h2d");
            step_h2d_inflight = false;
        }
        std::string err;
        // 1. Host embed dequant + H2D
        model.embed_row_f32(token_id, h_embed_pinned);
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, kD * sizeof(float), hipMemcpyHostToDevice, stream), "embed H2D");

        // 2. Host PLE gather + H2D (if enabled)
        if (has_ple) {
            uint32_t rows16[16];
            ple_hash.rows(&token_id, 1, ple_ctx, rows16);
            if (!ple_table->gather_batch(rows16, 1, h_ple_pinned, err)) {
                std::fprintf(stderr, "ERROR: PLE gather: %s\n", err.c_str());
                std::exit(1);
            }
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = token_id;
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "ple H2D");
        }

        // For want_next==false (eager prefill), guard pinned H2D buffers with a lightweight
        // event instead of stalling the entire GPU stream on every token.
        bool eager_step_sync = false;
        if (!want_next) {
            const char* env_sync = std::getenv("STRATA_MIX_EAGER_STEP_SYNC");
            eager_step_sync = (env_sync && std::atoi(env_sync) != 0);
            if (!eager_step_sync && ev_step_h2d) {
                check_hip(hipEventRecord(ev_step_h2d, stream), "step record h2d");
                step_h2d_inflight = true;
            }
        }

        const DecodeStepEnvSnapshot step_env = DecodeStepEnvSnapshot::capture();

        // Fast HIP Graph decode path (opt-in --graph 1, want_next == true, !debug)
        if (use_graph && want_next && !debug) {
            strata::q4lite::attn_decode_set_pos(attn_shape, attn_dec_dev, pos, stream);
            run_or_capture_bucketed_graph(/*mode_tag=*/0, /*batch_n=*/1, pos + 1, step_env,
                                          decode_warmed, decode_graph_exec, decode_graph_sig,
                                          [&]() { enqueue_40l_body(/*use_dev_pos=*/true, /*want_next=*/true, &step_env); }, "graph");
            ++pos;
            check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
            check_hip(hipStreamSynchronize(stream), "graph step sync");
            return *h_argmax_pinned;
        }

        // Eager path (prefill or --graph 0)
        (void)debug;
        enqueue_40l_body(/*use_dev_pos=*/false, want_next, &step_env);
        ++pos;
        if (!want_next) {
            if (eager_step_sync || !ev_step_h2d) {
                check_hip(hipStreamSynchronize(stream), "prefill step sync");
            }
            return -1;
        }
        check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
        check_hip(hipStreamSynchronize(stream), "step sync");
        return *h_argmax_pinned;
    }

    // Batched Prefill (Wave 4E): chunked C<=2048 tokens using mix.mad1 -> FP16 dequant + RDNA3 WMMA GEMM.
    // Allocates temporary workspace on entry and frees it immediately on exit so decode VRAM is untouched.
    // Supports Avalon dynamic ubatch (STRATA_MIX_DYNAMIC_UBATCH=1 or max_chunk == -1) clamped to OS safe cap.
    void prefill_chunks(
        const int32_t* ids,
        int total_n,
        int max_chunk,
        const std::function<void(const float* d_h_chunk, int off0, int n)>& on_chunk_h = nullptr) {
        if (total_n <= 0) return;
        const bool use_pf_combine = []() {
            const char* v = std::getenv("STRATA_MIX_PF_COMBINE");
            return !(v && std::atoi(v) == 0);
        }();
        const bool use_pf_gpu_router = []() {
            const char* v = std::getenv("STRATA_MIX_PF_GPU_ROUTER");
            return v && std::atoi(v) != 0;
        }();
        const char* compact = std::getenv("STRATA_MIX_PF_COMPACT_WORKSPACE");
        const strata::mix::PrefillWorkspace pf_ws{
            compact && compact[0] == '1' && compact[1] == '\0', use_pf_fuse, use_pf_combine, use_pf_gpu_router, has_layer_lora};
        const bool use_dyn_ubatch = (max_chunk < 0) || []() {
            const char* v = std::getenv("STRATA_MIX_DYNAMIC_UBATCH");
            return v && std::atoi(v) != 0;
        }();
        int eff_chunk = (max_chunk > 0) ? max_chunk : 2048;
        if (use_dyn_ubatch) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                size_t cap_mib = 15360;
                if (const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB")) {
                    const long long v = std::atoll(cap_env);
                    if (v >= 4096) cap_mib = static_cast<size_t>(v);
                }
                // Keep 512 MiB safety margin below OS safe cap (zero GTT spill / 0-SSD invariant)
                const size_t safe_ceiling_b = (cap_mib > 512 ? (cap_mib - 512) : cap_mib) * 1024ULL * 1024ULL;
                const size_t headroom_b = (safe_ceiling_b > used_b) ? (safe_ceiling_b - used_b) : 0;
                const size_t fixed_b = 32ULL * 1024ULL * 1024ULL + 16ULL * 1024ULL * 1024ULL; // p_w_bf16 + hipBLAS/alloc pad
                int best_c = 128;
                const int candidates[] = {2048, 1536, 1024, 768, 512, 384, 256, 128};
                for (int cand : candidates) {
                    if (cand > total_n && cand > 128) continue;
                    const size_t cc = static_cast<size_t>(cand);
                    // Conservative prefill workspace budget before optional pruning
                    size_t ws = fixed_b;
                    ws += std::max(cc * kHD, cc * kTopK * kD) * 2ULL; // p_x_bf16
                    ws += cc * (kD + kHD + kHD + kHcRank + kHD + kHc + 3ULL * kD + 8192 + 4096 + 32 + 32
                                + 4096 + 4096 + 512 + 512 + 640 + kNExp + kTopK + 1 + 2ULL * kTopK
                                + 4ULL * kIShared + kD + kTopK * (kD + 2ULL * kIMoe + kIMoe + kD) + kD) * 4ULL;
                    ws += cc * (2ULL * kTopK + 1ULL) * 4ULL + (cc * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask);
                    if (has_ple) ws += cc * (kPleDim + 5ULL * kHD + kD) * 4ULL;
                    if (pf_ws.layer_lora) {
                        const size_t pf_lora_cap = std::max<size_t>(512ULL, static_cast<size_t>(max_lora_rank));
                        ws += cc * pf_lora_cap * (sizeof(float) + sizeof(uint16_t))  // p_lora_z + p_lora_z16
                            + cc * kTopK * sizeof(int);                              // p_slot_eid
                    }
                    ws += strata::q4lite::gdn_scratch_bytes(gdn_shape, cand);
                    ws += strata::q4lite::attn_scratch_bytes(attn_shape, cand, max_ctx);
                    if (ws <= headroom_b) {
                        best_c = cand;
                        break;
                    }
                }
                eff_chunk = best_c;
                std::fprintf(stderr, "[mix] dynamic ubatch: used=%.0f MiB cap=%zu MiB headroom=%.0f MiB -> chunk=%d\n",
                             static_cast<double>(used_b) / (1024.0 * 1024.0), cap_mib,
                             static_cast<double>(headroom_b) / (1024.0 * 1024.0), eff_chunk);
            }
        }
        const int Cmax = std::min(total_n, std::max(1, eff_chunk));

        hipblasHandle_t blas = pf_blas;
        (void)hipblasSetStream(blas, stream);

        // Temporary prefill buffers (freed at end of prefill_chunks)
        const size_t C = static_cast<size_t>(Cmax);
        auto af = [](float** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(float)), w); };
        auto ab = [](uint16_t** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(uint16_t)), w); };

        uint16_t *p_w_bf16 = nullptr, *p_x_bf16 = nullptr;
        ab(&p_w_bf16, 8192ULL * 2048ULL, "pf w_bf16");        // 32 MiB reusable weight tile
        ab(&p_x_bf16, std::max(C * kHD, C * kTopK * kD), "pf x_bf16");

        float *p_emb = nullptr, *p_h = nullptr, *p_hn = nullptr, *p_t = nullptr, *p_u = nullptr, *p_raw = nullptr;
        float *p_x = nullptr, *p_xr = nullptr, *p_y = nullptr;
        float *p_qkv = nullptr, *p_z = nullptr, *p_a = nullptr, *p_b = nullptr, *p_mout = nullptr, *p_mrot = nullptr;
        float *p_k = nullptr, *p_v = nullptr, *p_ix = nullptr;
        float *p_rlog = nullptr, *p_rw = nullptr, *p_sg = nullptr;
        float *p_shg = nullptr, *p_shu = nullptr, *p_sha = nullptr, *p_shar = nullptr, *p_shy = nullptr;
        float *p_moe_in = nullptr, *p_gu = nullptr, *p_hrot = nullptr, *p_dn_out = nullptr, *p_moe_out = nullptr;
        float *p_ple_emb = nullptr, *p_ple_key = nullptr, *p_ple_kn = nullptr, *p_ple_qn = nullptr;
        float *p_ple_val = nullptr, *p_ple_gv = nullptr, *p_ple_gvn = nullptr;
        int *p_ridx = nullptr, *p_gather = nullptr, *p_tok_slots = nullptr, *p_slot_eid = nullptr, *p_plan_buf = nullptr;
        strata::kernels::Mix1PrefillTask* p_tasks = nullptr;
        unsigned int *p_rctr = nullptr;
        float *p_scatter_w = nullptr;
        float *p_lora_z = nullptr;
        uint16_t *p_lora_z16 = nullptr;

        af(&p_emb, C * kD, "pf emb"); af(&p_h, C * kHD, "pf h"); af(&p_hn, C * kHD, "pf hn");
        af(&p_t, C * kHcRank, "pf t"); af(&p_u, C * kHD, "pf u"); af(&p_raw, C * kHc, "pf raw");
        af(&p_x, C * kD, "pf x"); af(&p_xr, C * kD, "pf xr"); af(&p_y, C * kD, "pf y");
        af(&p_qkv, C * 8192, "pf qkv"); af(&p_z, C * 4096, "pf z"); af(&p_a, C * 32, "pf a"); af(&p_b, C * 32, "pf b");
        af(&p_mout, C * 4096, "pf mout");
        if (pf_ws.rotation()) af(&p_mrot, C * 4096, "pf mrot");
        af(&p_k, C * 512, "pf k"); af(&p_v, C * 512, "pf v"); af(&p_ix, C * 640, "pf ix");
        af(&p_rlog, C * kNExp, "pf rlog"); af(&p_rw, C * kTopK, "pf rw"); af(&p_sg, C, "pf sg");
        check_hip(hipMalloc(&p_ridx, C * kTopK * sizeof(int)), "pf ridx");
        check_hip(hipMalloc(&p_rctr, C * sizeof(unsigned int)), "pf rctr");
        check_hip(hipMemset(p_rctr, 0, C * sizeof(unsigned int)), "pf rctr 0");
        check_hip(hipMalloc(&p_gather, C * kTopK * sizeof(int)), "pf gather");
        if (pf_ws.slots()) check_hip(hipMalloc(&p_tok_slots, C * kTopK * sizeof(int)), "pf tok_slots");
        check_hip(hipMalloc(&p_tasks, (C * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask)), "pf tasks");
        if (pf_ws.scatter()) af(&p_scatter_w, C * kTopK, "pf scatter_w");
        af(&p_shg, C * kIShared, "pf shg"); af(&p_shu, C * kIShared, "pf shu");
        if (pf_ws.lora_or_unfused()) {
            af(&p_sha, C * kIShared, "pf sha"); af(&p_shar, C * kIShared, "pf shar");
        }
        af(&p_shy, C * kD, "pf shy");
        if (pf_ws.lora_or_unfused()) af(&p_moe_in, C * kTopK * kD, "pf moe_in");
        af(&p_gu, C * kTopK * 2 * kIMoe, "pf gu");
        if (pf_ws.rotation()) af(&p_hrot, C * kTopK * kIMoe, "pf hrot");
        af(&p_dn_out, C * kTopK * kD, "pf dn_out");
        if (pf_ws.scatter()) af(&p_moe_out, C * kD, "pf moe_out");
        if (has_ple) {
            af(&p_ple_emb, C * kPleDim, "pf ple_emb");
            af(&p_ple_key, C * kHD, "pf ple_key"); af(&p_ple_kn, C * kHD, "pf ple_kn");
            af(&p_ple_qn, C * kHD, "pf ple_qn"); af(&p_ple_val, C * kD, "pf ple_val");
            af(&p_ple_gv, C * kHD, "pf ple_gv"); af(&p_ple_gvn, C * kHD, "pf ple_gvn");
        }
        if (pf_ws.layer_lora) {
            const size_t pf_lora_cap = std::max<size_t>(512ULL, static_cast<size_t>(max_lora_rank));
            af(&p_lora_z, C * pf_lora_cap, "pf lora_z");
            ab(&p_lora_z16, C * pf_lora_cap, "pf lora_z16");
            check_hip(hipMalloc(&p_slot_eid, C * kTopK * sizeof(int)), "pf slot_eid");
        }

        // GDN & Attn chunk scratch for Cmax
        uint8_t *p_gdn_sc_buf = nullptr, *p_attn_sc_buf = nullptr;
        strata::q4lite::GdnScratch pf_gdn_sc{};
        strata::q4lite::AttnScratch pf_attn_sc{};
        check_hip(hipMalloc(&p_gdn_sc_buf, strata::q4lite::gdn_scratch_bytes(gdn_shape, Cmax)), "pf gdn_sc");
        strata::q4lite::gdn_scratch_assign(gdn_shape, Cmax, p_gdn_sc_buf, pf_gdn_sc);
        check_hip(hipMalloc(&p_attn_sc_buf, strata::q4lite::attn_scratch_bytes(attn_shape, Cmax, max_ctx)), "pf attn_sc");
        strata::q4lite::attn_scratch_assign(attn_shape, Cmax, max_ctx, p_attn_sc_buf, pf_attn_sc);

        if (use_pf_gpu_router) {
            check_hip(hipMalloc(&p_plan_buf, static_cast<size_t>(4 * kNExp + 3) * sizeof(int32_t)), "pf plan_buf");
        }
        const bool use_pf_async_ple = []() {
            const char* v = std::getenv("STRATA_MIX_PF_ASYNC_PLE");
            return v && std::atoi(v) != 0;
        }();
        float *h_emb_p[2] = {nullptr, nullptr}, *h_ple_p[2] = {nullptr, nullptr};
        check_hip(hipHostMalloc(&h_emb_p[0], C * kD * sizeof(float)), "pf h_emb0");
        if (use_pf_async_ple) check_hip(hipHostMalloc(&h_emb_p[1], C * kD * sizeof(float)), "pf h_emb1");
        if (has_ple) {
            check_hip(hipHostMalloc(&h_ple_p[0], C * kPleDim * sizeof(float)), "pf h_ple0");
            if (use_pf_async_ple) check_hip(hipHostMalloc(&h_ple_p[1], C * kPleDim * sizeof(float)), "pf h_ple1");
        }

        int32_t *h_ridx_p = nullptr, *h_gather_p = nullptr, *h_tok_slots_p = nullptr, *h_slot_eid_p = nullptr;
        float *h_rw_p = nullptr, *h_scatter_w_p = nullptr;
        strata::kernels::Mix1PrefillTask* h_tasks_p = nullptr;
        if (pf_ws.host_plan()) {
            check_hip(hipHostMalloc(&h_ridx_p, C * kTopK * sizeof(int32_t)), "pf h_ridx");
            if (pf_ws.scatter()) check_hip(hipHostMalloc(&h_rw_p, C * kTopK * sizeof(float)), "pf h_rw");
            check_hip(hipHostMalloc(&h_gather_p, C * kTopK * sizeof(int32_t)), "pf h_gather");
            if (pf_ws.slots()) check_hip(hipHostMalloc(&h_tok_slots_p, C * kTopK * sizeof(int32_t)), "pf h_tok_slots");
            if (pf_ws.scatter()) check_hip(hipHostMalloc(&h_scatter_w_p, C * kTopK * sizeof(float)), "pf h_sw");
            check_hip(hipHostMalloc(&h_tasks_p, (C * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask)), "pf h_tasks");
            if (pf_ws.layer_lora) check_hip(hipHostMalloc(&h_slot_eid_p, C * kTopK * sizeof(int32_t)), "pf h_slot_eid");
        }
        std::vector<uint32_t> h_ple_rows_buf[2];
        h_ple_rows_buf[0].resize(C * 16);
        if (use_pf_async_ple) h_ple_rows_buf[1].resize(C * 16);
        int exp_cnt[kNExp];
        int exp_off[kNExp + 1];
        int exp_cur[kNExp];

        const bool use_wmma_64x32 = []() {
            const char* v = std::getenv("STRATA_MIX_WMMA_64X32");
            return v && std::atoi(v) != 0;
        }();
        const bool use_pf_hc_fuse = []() {
            const char* v = std::getenv("STRATA_MIX_PF_HC_FUSE");
            return !(v && std::atoi(v) == 0);
        }();
        const float alpha = 1.0f, beta = 0.0f;
        auto f16_gemm_pre = [&](const uint16_t* d_w_f16, const uint16_t* d_in_f16, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (((N_out >= 64 && (N_out & 63) == 0) || (use_wmma_64x32 && N_out >= 32 && (N_out & 31) == 0)) && (K_in & 31) == 0) {
                strata::kernels::mix_f16_wmma_gemm_f32(d_in_f16, d_w_f16, d_out_f32, M_rows, N_out, K_in, stream);
                return;
            }
            hipblasStatus_t st = hipblasGemmEx(
                blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                N_out, M_rows, K_in, &alpha,
                d_w_f16, HIP_R_16F, K_in,
                d_in_f16, HIP_R_16F, K_in, &beta,
                d_out_f32, HIP_R_32F, N_out,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st != HIPBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "ERROR: hipblasGemmEx(FP16) failed (%d)\n", static_cast<int>(st));
                std::exit(1);
            }
        };
        auto f16_gemm = [&](const uint16_t* d_w_f16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            f16_gemm_pre(d_w_f16, p_x_bf16, d_out_f32, M_rows, N_out, K_in);
        };
        auto bf16_gemm = [&](const uint16_t* d_w_bf16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (N_out <= 16 && (K_in & 3) == 0) {
                strata::kernels::mix_bf16_gemm_small_n_f32(d_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in, stream);
                return;
            }
            strata::kernels::mix_bf16_to_f16_f32(d_w_bf16, p_w_bf16, N_out * K_in, stream);
            f16_gemm(p_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in);
        };
        auto mad1_gemm = [&](const strata::core::Mix1Mad1Matrix& m, const float* d_in_f32, float* d_out_f32, int M_rows) {
            constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
            constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;
            strata::kernels::mix_mad1_dequant_to_f16_f32(
                m.d_codes, m.d_scale, p_w_bf16, m.N, m.K, m.bits, m.group_bf16, kMadA, kMadB, stream);
            f16_gemm(p_w_bf16, d_in_f32, d_out_f32, M_rows, m.N, m.K);
        };
        auto mad1_gemm_pre = [&](const strata::core::Mix1Mad1Matrix& m, const uint16_t* d_in_f16, float* d_out_f32, int M_rows) {
            constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
            constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;
            strata::kernels::mix_mad1_dequant_to_f16_f32(
                m.d_codes, m.d_scale, p_w_bf16, m.N, m.K, m.bits, m.group_bf16, kMadA, kMadB, stream);
            f16_gemm_pre(p_w_bf16, d_in_f16, d_out_f32, M_rows, m.N, m.K);
        };
        auto pf_dense_lora_add = [&](const uint16_t* d_A_f16, const uint16_t* d_B_f16,
                                     const float* d_in_f32, float* d_out_f32,
                                     int M_rows, int N_out, int R, int K_in, float scale) {
            if (!d_A_f16 || !d_B_f16 || R <= 0 || scale == 0.0f) return;
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
            hipblasStatus_t st_a = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          R, M_rows, K_in, &a1,
                          d_A_f16, HIP_R_16F, K_in,
                          p_x_bf16, HIP_R_16F, K_in, &b0,
                          p_lora_z, HIP_R_32F, R,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st_a != HIPBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "ERROR: pf_dense_lora_add hipblasGemmEx(A) failed (%d)\n", static_cast<int>(st_a));
                std::exit(1);
            }
            strata::kernels::mix_f32_to_f16_f32(p_lora_z, p_lora_z16, M_rows * R, stream);
            hipblasStatus_t st_b = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          N_out, M_rows, R, &scale,
                          d_B_f16, HIP_R_16F, R,
                          p_lora_z16, HIP_R_16F, R, &b1,
                          d_out_f32, HIP_R_32F, N_out,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st_b != HIPBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "ERROR: pf_dense_lora_add hipblasGemmEx(B) failed (%d)\n", static_cast<int>(st_b));
                std::exit(1);
            }
        };
        auto pf_dense_lora_list = [&](const std::vector<DenseLoraGpu>& list,
                                      const float* d_in_f32, float* d_out_f32,
                                      int M_rows, int N_out, int K_in) {
            for (const auto& lp : list) {
                if (lp.scale == 0.0f || lp.rank <= 0) continue;
                if (lp.is_q8_0) {
                    if (!lp.A_q8 || !lp.B_q8) continue;
                    strata::kernels::mix_dense_lora_add_q8_0_f32(
                        lp.A_q8, lp.B_q8, d_in_f32, p_lora_z, d_out_f32,
                        M_rows, N_out, lp.rank, K_in, lp.scale, stream);
                } else {
                    pf_dense_lora_add(lp.A, lp.B, d_in_f32, d_out_f32, M_rows, N_out, lp.rank, K_in, lp.scale);
                }
            }
        };
        auto hc_read_pf = [&](const strata::core::Mix1HcWeights& hw, int M_rows) {
            if (use_pf_hc_fuse) {
                strata::kernels::mix_hc_norm_f32_f16(p_h, hw.norm, M_rows, kHc, kD, kEps, p_hn, p_x_bf16, stream);
                strata::kernels::mix_bf16_to_f16_f32(hw.down.d_w, p_w_bf16, kHcRank * kHD, stream);
                f16_gemm_pre(p_w_bf16, p_x_bf16, p_t, M_rows, kHcRank, kHD);
                strata::kernels::mix_hc_down_act_f16(p_t, p_x_bf16, M_rows, kHcRank, kHc, stream);
                strata::kernels::mix_bf16_to_f16_f32(hw.up.d_w, p_w_bf16, kHD * kHcRank, stream);
                f16_gemm_pre(p_w_bf16, p_x_bf16, p_u, M_rows, kHD, kHcRank);
                if (hw.inject.d_w) bf16_gemm(hw.inject.d_w, p_hn, p_raw, M_rows, kHc, kHD);
                strata::q4lite::gpu::hc_mix(p_u, p_hn, M_rows, kHc, kD, p_x, stream);
                return;
            }
            strata::q4lite::gpu::hc_norm(p_h, hw.norm, M_rows, kHc, kD, kEps, p_hn, stream);
            bf16_gemm(hw.down.d_w, p_hn, p_t, M_rows, kHcRank, kHD);
            strata::q4lite::gpu::hc_down_act(p_t, M_rows, kHcRank, kHc, stream);
            if (hw.inject.d_w) bf16_gemm(hw.inject.d_w, p_hn, p_raw, M_rows, kHc, kHD);
            bf16_gemm(hw.up.d_w, p_t, p_u, M_rows, kHD, kHcRank);
            strata::q4lite::gpu::hc_mix(p_u, p_hn, M_rows, kHc, kD, p_x, stream);
        };

        const bool use_pf_wmma_v2 = []() {
            const char* v = std::getenv("STRATA_MIX_PF_WMMA_V2");
            return !(v && std::atoi(v) == 0);
        }();
        const bool use_pf_wmma_router = []() {
            const char* v = std::getenv("STRATA_MIX_PF_WMMA_ROUTER");
            return !(v && std::atoi(v) == 0);
        }();
        const bool use_pf_fp32_sgemm_router = []() {
            const char* v = std::getenv("STRATA_MIX_PF_FP32_ROUTER");
            return !(v && std::atoi(v) == 0);
        }();
        const int moe_tile = use_pf_wmma_v2 ? 64 : 32;
        std::string err;
        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        const int32_t init_ple_ctx[2] = {ple_ctx[0], ple_ctx[1]};
        auto prep_chunk_host = [&](int c_off, int c_n, int buf_idx) {
            for (int i = 0; i < c_n; ++i) {
                model.embed_row_f32(ids[c_off + i], h_emb_p[buf_idx] + static_cast<size_t>(i) * kD);
            }
            if (has_ple) {
                std::string perr;
                int32_t chunk_ctx[2] = {init_ple_ctx[0], init_ple_ctx[1]};
                if (c_off >= 2) {
                    chunk_ctx[0] = ids[c_off - 2];
                    chunk_ctx[1] = ids[c_off - 1];
                } else if (c_off == 1) {
                    chunk_ctx[0] = init_ple_ctx[1];
                    chunk_ctx[1] = ids[0];
                }
                ple_hash.rows(ids + c_off, c_n, chunk_ctx, h_ple_rows_buf[buf_idx].data());
                if (!ple_table->gather_batch(h_ple_rows_buf[buf_idx].data(), c_n, h_ple_p[buf_idx], perr)) {
                    std::fprintf(stderr, "ERROR: PLE prefill gather: %s\n", perr.c_str());
                    std::exit(1);
                }
            }
        };

        hipEvent_t ev_h2d[2] = {nullptr, nullptr};
        bool h2d_recorded[2] = {false, false};
        check_hip(hipEventCreateWithFlags(&ev_h2d[0], hipEventDisableTiming), "pf ev_h2d[0]");
        check_hip(hipEventCreateWithFlags(&ev_h2d[1], hipEventDisableTiming), "pf ev_h2d[1]");

        std::thread prefetch_thr;
        int cur_buf = 0;
        if (use_pf_async_ple && total_n > 0) {
            prep_chunk_host(0, std::min(Cmax, total_n), 0);
        }

        for (int off0 = 0; off0 < total_n; off0 += Cmax) {
            const int n = std::min(Cmax, total_n - off0);
            if (use_pf_async_ple) {
                if (prefetch_thr.joinable()) prefetch_thr.join();
            } else {
                if (h2d_recorded[0]) check_hip(hipEventSynchronize(ev_h2d[0]), "pf wait h2d[0]");
                prep_chunk_host(off0, n, 0);
                cur_buf = 0;
            }
            check_hip(hipMemcpyAsync(p_emb, h_emb_p[cur_buf], static_cast<size_t>(n) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "pf emb H2D");
            if (has_ple) {
                check_hip(hipMemcpyAsync(p_ple_emb, h_ple_p[cur_buf], static_cast<size_t>(n) * kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "pf ple H2D");
            }
            check_hip(hipEventRecord(ev_h2d[cur_buf], stream), "pf record ev_h2d");
            h2d_recorded[cur_buf] = true;
            const int next_off = off0 + Cmax;
            if (use_pf_async_ple && next_off < total_n) {
                const int next_n = std::min(Cmax, total_n - next_off);
                const int next_buf = cur_buf ^ 1;
                if (h2d_recorded[next_buf]) check_hip(hipEventSynchronize(ev_h2d[next_buf]), "pf wait next h2d");
                prefetch_thr = std::thread(prep_chunk_host, next_off, next_n, next_buf);
            }

            strata::q4lite::gpu::hc_repeat(p_emb, n, kHc, kD, p_h, stream);

            for (int il = 0; il < kLayers; ++il) {
                const auto& L = model.layers()[il];
                if (L.ple.present && has_ple) {
                    if (pf_ws.fused) {
                        strata::kernels::mix_f32_to_f16_f32(p_ple_emb, p_x_bf16, n * L.ple.key.K, stream);
                        strata::kernels::mix_bf16_to_f16_f32(L.ple.key.d_w, p_w_bf16, L.ple.key.N * L.ple.key.K, stream);
                        f16_gemm_pre(p_w_bf16, p_x_bf16, p_ple_key, n, L.ple.key.N, L.ple.key.K);
                        strata::q4lite::gpu::hc_norm(p_ple_key, L.ple.norm_key, n, kHc, kD, kEps, p_ple_kn, stream);
                        strata::kernels::mix_bf16_to_f16_f32(L.ple.value.d_w, p_w_bf16, L.ple.value.N * L.ple.value.K, stream);
                        f16_gemm_pre(p_w_bf16, p_x_bf16, p_ple_val, n, L.ple.value.N, L.ple.value.K);
                    } else {
                        bf16_gemm(L.ple.key.d_w, p_ple_emb, p_ple_key, n, L.ple.key.N, L.ple.key.K);
                        strata::q4lite::gpu::hc_norm(p_ple_key, L.ple.norm_key, n, kHc, kD, kEps, p_ple_kn, stream);
                        bf16_gemm(L.ple.value.d_w, p_ple_emb, p_ple_val, n, L.ple.value.N, L.ple.value.K);
                    }
                    strata::q4lite::gpu::hc_norm(p_h, L.ple.norm_query, n, kHc, kD, kEps, p_ple_qn, stream);
                    strata::q4lite::gpu::ple_gate(p_ple_kn, p_ple_qn, p_ple_val, n, kHc, kD, p_ple_gv, stream);
                    strata::q4lite::gpu::hc_norm(p_ple_gv, L.ple.norm_conv, n, kHc, kD, kEps, p_ple_gvn, stream);
                    strata::q4lite::gpu::ple_conv_add(p_h, p_ple_gv, p_ple_gvn, L.ple.conv, d_ple_hist, d_ple_tmp,
                                                      n, kHD, kPleConvK, kNgram, stream);
                }

                hc_read_pf(L.hc_attn, n);
                if (pf_ws.fused) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, nullptr, p_x_bf16, n, kD, stream);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                }

                if (!L.is_qsa) {
                    if (pf_ws.fused) {
                        mad1_gemm_pre(L.gdn.qkv, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.gdn.z, p_x_bf16, p_z, n);
                    } else {
                        mad1_gemm(L.gdn.qkv, p_xr, p_qkv, n);
                        mad1_gemm(L.gdn.z, p_xr, p_z, n);
                    }
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].gdn_qkv, p_x, p_qkv, n, L.gdn.qkv.N, kD);
                        pf_dense_lora_list(layer_loras[il].gdn_z, p_x, p_z, n, L.gdn.z.N, kD);
                    }
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, p_x, n, p_a, p_b, stream);
                    strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                    if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], pf_gdn_sc, p_qkv, p_z, p_a, p_b, n, p_mout, stream, err)) {
                        std::fprintf(stderr, "ERROR: gdn_run pf L%d: %s\n", il, err.c_str());
                        std::exit(1);
                    }
                    if (pf_ws.fused) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.gdn.out, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.gdn.out, p_mrot, p_y, n);
                    }
                    if (pf_ws.layer_lora && !layer_loras[il].attn_out.empty()) {
                        pf_dense_lora_list(layer_loras[il].attn_out, p_mout, p_y, n, kD, 4096);
                    }
                } else {
                    if (pf_ws.fused) {
                        mad1_gemm_pre(L.attn.q, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.attn.k, p_x_bf16, p_k, n);
                        mad1_gemm_pre(L.attn.v, p_x_bf16, p_v, n);
                    } else {
                        mad1_gemm(L.attn.q, p_xr, p_qkv, n);
                        mad1_gemm(L.attn.k, p_xr, p_k, n);
                        mad1_gemm(L.attn.v, p_xr, p_v, n);
                    }
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].attn_q, p_x, p_qkv, n, L.attn.q.N, kD);
                        pf_dense_lora_list(layer_loras[il].attn_k, p_x, p_k, n, L.attn.k.N, kD);
                        pf_dense_lora_list(layer_loras[il].attn_v, p_x, p_v, n, L.attn.v.N, kD);
                    }
                    bf16_gemm(L.attn.ix_qk.d_w, p_x, p_ix, n, L.attn.ix_qk.N, L.attn.ix_qk.K);
                    strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                    if (!strata::q4lite::attn_run(attn_shape, aw, attn_states[il], pf_attn_sc, p_qkv, p_k, p_v, p_ix, n, pos, p_mout, stream, err)) {
                        std::fprintf(stderr, "ERROR: attn_run pf L%d: %s\n", il, err.c_str());
                        std::exit(1);
                    }
                    if (pf_ws.fused) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.attn.o, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.attn.o, p_mrot, p_y, n);
                    }
                    if (pf_ws.layer_lora && !layer_loras[il].attn_out.empty()) {
                        pf_dense_lora_list(layer_loras[il].attn_out, p_mout, p_y, n, kD, 4096);
                    }
                }
                strata::q4lite::gpu::hc_inject(p_h, p_y, p_raw, n, kHc, kD, stream);

                hc_read_pf(L.hc_mlp, n);
                const bool pf_need_sh_lora = (pf_ws.layer_lora && has_active_lora(layer_loras[il].sh_down));
                if (pf_ws.fused && !pf_need_sh_lora) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, p_xr, p_x_bf16, n, kD, stream);
                    mad1_gemm_pre(L.moe.sh_gate, p_x_bf16, p_shg, n);
                    mad1_gemm_pre(L.moe.sh_up, p_x_bf16, p_shu, n);
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].sh_gate, p_x, p_shg, n, kIShared, kD);
                        pf_dense_lora_list(layer_loras[il].sh_up, p_x, p_shu, n, kIShared, kD);
                    }
                    strata::kernels::mix_swiglu_fwht128_batch_f16(p_shg, p_shu, p_x_bf16, n, kIShared, stream);
                    mad1_gemm_pre(L.moe.sh_down, p_x_bf16, p_shy, n);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                    mad1_gemm(L.moe.sh_gate, p_xr, p_shg, n);
                    mad1_gemm(L.moe.sh_up, p_xr, p_shu, n);
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].sh_gate, p_x, p_shg, n, kIShared, kD);
                        pf_dense_lora_list(layer_loras[il].sh_up, p_x, p_shu, n, kIShared, kD);
                    }
                    strata::kernels::mix_swiglu_mul_f32(p_shg, p_shu, p_sha, n * kIShared, stream);
                    strata::kernels::mix_fwht128_batch_f32(p_sha, p_shar, n, kIShared, stream);
                    mad1_gemm(L.moe.sh_down, p_shar, p_shy, n);
                    if (pf_need_sh_lora) {
                        pf_dense_lora_list(layer_loras[il].sh_down, p_sha, p_shy, n, kD, kIShared);
                    }
                }

                // Router + grouped WMMA MoE
                const int pf_top_k = runtime_top_k(il);
                if (use_pf_wmma_router && n >= 64) {
                    strata::kernels::mix_f32_to_f16_f32(L.moe.gate, p_w_bf16, kNExp * kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_x, p_x_bf16, n * kD, stream);
                    f16_gemm_pre(p_w_bf16, p_x_bf16, p_rlog, n, kNExp, kD);
                    strata::kernels::mix_router_topk_sg_f32(
                        p_rlog, p_x, L.moe.sh_gate_w, p_sg, p_ridx, p_rw, n, kNExp, kD, pf_top_k, /*norm_topk=*/true, stream);
                } else if (use_pf_fp32_sgemm_router && n >= 16) {
                    // Model- & quant-agnostic FP32 SGEMM router: ~10x faster than scalar k_router
                    // while preserving full FP32 logit precision (Gold KLD gate).
                    hipblasStatus_t st = hipblasSgemm(
                        blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                        kNExp, n, kD, &alpha,
                        L.moe.gate, kD, p_x, kD, &beta, p_rlog, kNExp);
                    if (st != HIPBLAS_STATUS_SUCCESS) {
                        std::fprintf(stderr, "ERROR: hipblasSgemm router failed (%d)\n", static_cast<int>(st));
                        std::exit(1);
                    }
                    strata::kernels::mix_router_topk_sg_f32(
                        p_rlog, p_x, L.moe.sh_gate_w, p_sg, p_ridx, p_rw, n, kNExp, kD, pf_top_k, /*norm_topk=*/true, stream);
                } else {
                    strata::q4lite::gpu::router_fused(L.moe.gate, p_x, L.moe.sh_gate_w,
                                                      kNExp, kD, pf_top_k, /*norm_topk=*/true, n,
                                                      p_rlog, p_sg, p_ridx, p_rw, p_rctr, stream);
                }
                const int M_slots = n * pf_top_k;
                const bool pf_need_moe_gu = pf_ws.layer_lora &&
                    (has_active_lora(layer_loras[il].moe_gate) || has_active_lora(layer_loras[il].moe_up));
                const bool pf_need_moe_dn = pf_ws.layer_lora && has_active_lora(layer_loras[il].moe_down);
                int n_tasks = 0;
                const int max_tasks = std::min(M_slots, M_slots / moe_tile + kNExp);
                if (use_pf_gpu_router) {
                    strata::kernels::mix_pf_router_build_plan_gpu(
                        p_ridx, p_rw, p_plan_buf, p_gather,
                        use_pf_combine ? p_tok_slots : nullptr,
                        use_pf_combine ? nullptr : p_scatter_w,
                        (pf_need_moe_gu || pf_need_moe_dn) ? p_slot_eid : nullptr,
                        p_tasks, M_slots, kNExp, pf_top_k, moe_tile, stream);
                } else {
                    check_hip(hipMemcpyAsync(h_ridx_p, p_ridx, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyDeviceToHost, stream), "pf ridx D2H");
                    if (!use_pf_combine) {
                        check_hip(hipMemcpyAsync(h_rw_p, p_rw, static_cast<size_t>(M_slots) * sizeof(float), hipMemcpyDeviceToHost, stream), "pf rw D2H");
                    }
                    check_hip(hipStreamSynchronize(stream), "pf route sync");

                    std::memset(exp_cnt, 0, sizeof(exp_cnt));
                    for (int s = 0; s < M_slots; ++s) ++exp_cnt[h_ridx_p[s]];
                    exp_off[0] = 0;
                    for (int e = 0; e < kNExp; ++e) {
                        exp_off[e + 1] = exp_off[e] + exp_cnt[e];
                        exp_cur[e] = exp_off[e];
                    }
                    for (int s = 0; s < M_slots; ++s) {
                        const int e = h_ridx_p[s];
                        const int dst = exp_cur[e]++;
                        h_gather_p[dst] = s / pf_top_k;
                        if (use_pf_combine) h_tok_slots_p[s] = dst;
                        else h_scatter_w_p[dst] = h_rw_p[s];
                        if (pf_ws.layer_lora) h_slot_eid_p[dst] = e;
                    }
                    for (int e = 0; e < kNExp; ++e) {
                        const int cnt = exp_cnt[e];
                        if (cnt == 0) continue;
                        const int eo = exp_off[e];
                        for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
                            strata::kernels::Mix1PrefillTask tk{};
                            tk.expert = static_cast<uint16_t>(e);
                            tk.count = static_cast<uint16_t>(std::min(moe_tile, cnt - t0));
                            tk.offset = eo + t0;
                            h_tasks_p[n_tasks++] = tk;
                        }
                    }
                    check_hip(hipMemcpyAsync(p_gather, h_gather_p, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyHostToDevice, stream), "pf gather H2D");
                    if (use_pf_combine) {
                        check_hip(hipMemcpyAsync(p_tok_slots, h_tok_slots_p, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyHostToDevice, stream), "pf tok_slots H2D");
                    } else {
                        check_hip(hipMemcpyAsync(p_scatter_w, h_scatter_w_p, static_cast<size_t>(M_slots) * sizeof(float), hipMemcpyHostToDevice, stream), "pf sw H2D");
                    }
                    if (pf_need_moe_gu || pf_need_moe_dn) {
                        check_hip(hipMemcpyAsync(p_slot_eid, h_slot_eid_p, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyHostToDevice, stream), "pf slot_eid H2D");
                    }
                    if (n_tasks > 0) {
                        check_hip(hipMemcpyAsync(p_tasks, h_tasks_p, static_cast<size_t>(n_tasks) * sizeof(strata::kernels::Mix1PrefillTask), hipMemcpyHostToDevice, stream), "pf tasks H2D");
                    }
                }

                // Single-launch Fused MAD1-to-LDS + RDNA3 WMMA FP16 Grouped MoE (all 256 experts, 0 rocBLAS)
                if (pf_ws.fused) {
                    strata::kernels::mix_gather_rows_f32_to_f16(p_xr, p_gather, p_x_bf16, M_slots, kD, stream);
                } else {
                    strata::kernels::mix_gather_rows_f32(p_xr, p_gather, p_moe_in, M_slots, kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_moe_in, p_x_bf16, M_slots * kD, stream);
                }
                if (use_pf_gpu_router) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                }
                if (pf_need_moe_gu) {
                    strata::kernels::mix_gather_rows_f32(p_x, p_gather, p_moe_in, M_slots, kD, stream);
                    apply_moe_gate_up_lora(layer_loras[il], p_moe_in, p_slot_eid, p_gu, M_slots, /*top_k=*/1, stream);
                }

                if (!use_pf_combine) {
                    check_hip(hipMemsetAsync(p_moe_out, 0, static_cast<size_t>(n) * kD * sizeof(float), stream), "pf moe_out 0");
                }
                if (pf_ws.fused) {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f16(p_gu, p_x_bf16, M_slots, kIMoe, stream);
                } else {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f32(p_gu, p_hrot, M_slots, kIMoe, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_hrot, p_x_bf16, M_slots * kIMoe, stream);
                }
                if (use_pf_gpu_router) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_down_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_down_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                }
                if (pf_need_moe_dn) {
                    apply_moe_down_lora(layer_loras[il], p_gu, p_slot_eid, p_dn_out, n, pf_top_k, stream);
                }
                if (use_pf_combine) {
                    strata::kernels::mix_pf_moe_combine_hc_inject_f32(
                        p_h, p_dn_out, p_tok_slots, p_rw, p_shy, p_sg, p_raw, n, pf_top_k, kHc, kD, stream);
                } else {
                    strata::kernels::mix_scatter_add_weighted_f32(p_dn_out, p_gather, p_scatter_w, p_moe_out, M_slots, kD, stream);
                    strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(p_h, p_moe_out, p_shy, p_sg, p_raw, n, kHc, kD, stream);
                }
            }
            if (on_chunk_h) {
                on_chunk_h(p_h, off0, n);
            }
            pos += n;
            if (use_pf_async_ple) cur_buf ^= 1;
        }
        if (prefetch_thr.joinable()) prefetch_thr.join();
        if (has_ple && total_n > 0) {
            if (total_n >= 2) {
                ple_ctx[0] = ids[total_n - 2];
                ple_ctx[1] = ids[total_n - 1];
            } else {
                ple_ctx[0] = init_ple_ctx[1];
                ple_ctx[1] = ids[0];
            }
        }
        check_hip(hipStreamSynchronize(stream), "pf final sync");

        // Free temporary prefill workspace (pf_blas is cached on MixRuntime)
        if (ev_h2d[0]) (void)hipEventDestroy(ev_h2d[0]);
        if (ev_h2d[1]) (void)hipEventDestroy(ev_h2d[1]);
        auto freeh = [](auto*& p) { if (p) { (void)hipHostFree(p); p = nullptr; } };
        freeh(h_emb_p[0]); freeh(h_emb_p[1]); freeh(h_ple_p[0]); freeh(h_ple_p[1]);
        freeh(h_ridx_p); freeh(h_rw_p); freeh(h_gather_p); freeh(h_tok_slots_p);
        freeh(h_scatter_w_p); freeh(h_tasks_p); freeh(h_slot_eid_p);
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        freep(p_w_bf16); freep(p_x_bf16);
        freep(p_emb); freep(p_h); freep(p_hn); freep(p_t); freep(p_u); freep(p_raw);
        freep(p_x); freep(p_xr); freep(p_y);
        freep(p_qkv); freep(p_z); freep(p_a); freep(p_b); freep(p_mout); freep(p_mrot);
        freep(p_k); freep(p_v); freep(p_ix);
        freep(p_rlog); freep(p_rw); freep(p_sg); freep(p_ridx); freep(p_rctr);
        freep(p_gather); freep(p_tok_slots); freep(p_slot_eid); freep(p_plan_buf); freep(p_tasks); freep(p_scatter_w);
        freep(p_lora_z); freep(p_lora_z16);
        freep(p_shg); freep(p_shu); freep(p_sha); freep(p_shar); freep(p_shy);
        freep(p_moe_in); freep(p_gu); freep(p_hrot); freep(p_dn_out); freep(p_moe_out);
        freep(p_ple_emb); freep(p_ple_key); freep(p_ple_kn); freep(p_ple_qn);
        freep(p_ple_val); freep(p_ple_gv); freep(p_ple_gvn);
        freep(p_gdn_sc_buf); freep(p_attn_sc_buf);
    }

    ~MixRuntime() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (stream2) (void)hipStreamSynchronize(stream2);
        universal_graph_buckets.invalidate(nullptr);
        for (int i = 0; i <= kMaxN; ++i) {
            if (verify_graph_exec[i]) (void)hipGraphExecDestroy(verify_graph_exec[i]);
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
        freep(d_embed); freep(d_h); freep(d_hn); freep(d_t); freep(d_u); freep(d_raw);
        freep(d_x); freep(d_xr); freep(d_xr_moe); freep(d_y);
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

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--mix" || a == "--model") && i + 1 < argc) mix_path = argv[++i];
        else if (a == "--serve") serve_mode = true;
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--lora" && i + 1 < argc) {
            float sc = has_pending_lora_scale ? pending_lora_scale : 1.0f;
            has_pending_lora_scale = false;
            lora_specs.push_back({argv[++i], sc});
        }
        else if (a == "--lora-scaled" && i + 2 < argc) {
            std::string lp = argv[++i];
            float sc = std::stof(argv[++i]);
            lora_specs.push_back({std::move(lp), sc});
        }
        else if (a == "--lora-scale" && i + 1 < argc) {
            float sc = std::stof(argv[++i]);
            if (!lora_specs.empty()) {
                lora_specs.back().scale = sc;
            } else {
                pending_lora_scale = sc;
                has_pending_lora_scale = true;
            }
        }
        else if (a == "--lora-info" && i + 1 < argc) lora_info_path = argv[++i];
        else if (a == "--spec" && i + 1 < argc) {
            const std::string sv = argv[++i];
            if (sv == "auto") {
                spec_auto = true;
                spec_k = 2;
            } else {
                spec_k = std::stoi(sv);
            }
        }
        else if (a == "--ids" && i + 1 < argc) ids_csv = argv[++i];
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if ((a == "--max-ctx" || a == "--ctx") && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--prefill-chunk" && i + 1 < argc) {
            std::string cv = argv[++i];
            if (cv == "auto") { prefill_chunk = -1; prefill_chunk_explicit = true; }
            else { prefill_chunk = std::stoi(cv); prefill_chunk_explicit = true; }
        }
        else if (a == "--prefill-len" && i + 1 < argc) prefill_repeat = std::stoi(argv[++i]);
        else if (a == "--cap-mib" && i + 1 < argc) cap_mib = std::stoull(argv[++i]);
        else if (a == "--graph" && i + 1 < argc) use_graph = (std::stoi(argv[++i]) != 0);
        else if (a == "--kv" && i + 1 < argc) kv_name = argv[++i];
        else if (a == "--kv-hybrid") kv_hybrid = true;
        else if (a == "--kv-cold-q4") { kv_hybrid = true; kv_cold_q4 = true; }
        else if (a == "--kv-hybrid-vram-layers" && i + 1 < argc) { kv_hybrid = true; kv_hybrid_vram_layers = std::stoi(argv[++i]); }
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--debug") debug = true;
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
    if (!prefill_chunk_explicit) {
        if (const char* env_chunk = std::getenv("STRATA_MIX_PREFILL_CHUNK")) {
            const int v = std::atoi(env_chunk);
            if (v > 0) prefill_chunk = v;
        }
    }
    int kv_fmt = strata::q4lite::kKvFp16;
    if (!strata::q4lite::attn_parse_kv_format(kv_name.c_str(), kv_fmt)) {
        std::fprintf(stderr, "ERROR: unknown --kv format '%s' (supported: fp16, int8, k8v4)\n", kv_name.c_str());
        return 2;
    }
    if (kv_fmt == strata::q4lite::kKvFp8) {
        std::fprintf(stderr, "ERROR: --kv fp8 is forbidden (STRATA_KV_FP8=0 invariant). Use fp16, int8, or k8v4.\n");
        return 2;
    }
    strata::q4lite::attn_set_kv_format(kv_fmt);
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) {
            std::fprintf(stderr, "ERROR: cannot open --ids-file %s\n", ids_file.c_str());
            return 2;
        }
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ids_csv = std::move(content);
    }
    if (mix_path.empty() || (!serve_mode && ids_csv.empty())) {
        std::fprintf(stderr, "Usage: strata-mix --mix <file.mix> [--ple <ple.gguf>] [--lora <file.gguf>] [--lora-scaled <file@scale>] [--lora-info <file.gguf>] [--mtp <mtp.strata> --spec 1..3|auto] (--serve | --ids <id1,id2,...>) [--max-tokens 64] [--max-ctx 4096] [--graph 1]\n");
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
            proto_out = fdopen(dup_fd, "w");
            dup2(STDERR_FILENO, STDOUT_FILENO);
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
        if (max_ctx < static_cast<int>(prompt_ids.size()) + max_tokens + 16) {
            max_ctx = static_cast<int>(prompt_ids.size()) + max_tokens + 64;
        }
    }

    uint64_t sw_in0 = 0, sw_out0 = 0, sw_in1 = 0, sw_out1 = 0;
    read_vmstat_swap(sw_in0, sw_out0);

    size_t free0 = 0, total0 = 0;
    (void)hipMemGetInfo(&free0, &total0);
    std::printf("PRE-LOAD VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                (total0 - free0) / 1048576.0, free0 / 1048576.0, total0 / 1048576.0);

    if (lora_specs.empty()) {
        lora_specs = strata::mix::parse_lora_env_specs(std::getenv("STRATA_MIX_LORAS"));
    }
    if (lora_specs.empty()) {
        const auto lcfg = strata::kernels::lm_head_lora::config_from_env();
        if (lcfg.enabled) {
            lora_specs.push_back({lcfg.path, lcfg.scale});
        }
    }

    MixRuntime rt;
    rt.use_graph = use_graph;
    rt.kv_hybrid_enabled = kv_hybrid;
    rt.kv_cold_q4_enabled = kv_cold_q4;
    rt.kv_hybrid_vram_layers = kv_hybrid_vram_layers;
    rt.init(mix_path, ple_path, max_ctx, cap_mib, enable_spec);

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
    std::printf("MIX1 LOADED: %.3f GiB VRAM + %.3f GiB pinned-RAM (%d/%d experts in VRAM = %.1f%%) in %.2f s\n",
                rt.model.arena_bytes() / 1073741824.0,
                rt.model.host_arena_bytes() / 1073741824.0,
                rt.model.vram_experts(),
                rt.model.vram_experts() + rt.model.host_experts(),
                100.0 * rt.model.vram_experts() / std::max(1, rt.model.vram_experts() + rt.model.host_experts()),
                rt.model.load_sec());
    std::printf("POST-INIT VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                (total1 - free1) / 1048576.0, free1 / 1048576.0, total1 / 1048576.0);

    const auto& vocab = rt.model.reader().vocab_tokens();
    const int32_t eos_id = rt.model.reader().vocab_eos();
    const int32_t eot_id = rt.model.reader().vocab_eot();
    const int32_t pad_id = rt.model.reader().vocab_pad();

    if (serve_mode) {
        auto proto = [&](const char* fmt, ...) {
            char buf[2048];
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(buf, sizeof buf, fmt, ap);
            va_end(ap);
            std::fputs(buf, proto_out);
            std::fputc('\n', proto_out);
            std::fflush(proto_out);
        };
        auto now_s = []() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        struct ServeInputState {
            std::atomic<bool> stop_flag{false};
            bool gen_active = false;
            std::mutex in_mu;
            std::condition_variable in_cv;
            std::deque<std::string> in_lines;
            bool in_eof = false;
        };
        auto input_state = std::make_shared<ServeInputState>();
        std::thread reader_thread([input_state]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    std::lock_guard<std::mutex> lk(input_state->in_mu);
                    if (input_state->gen_active) {
                        input_state->stop_flag.store(true, std::memory_order_release);
                    }
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(input_state->in_mu);
                    input_state->in_lines.push_back(std::move(line));
                }
                input_state->in_cv.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(input_state->in_mu);
                input_state->in_eof = true;
            }
            input_state->in_cv.notify_one();
        });
        reader_thread.detach();

        std::string model_base = mix_path;
        auto slash = model_base.find_last_of("/\\");
        if (slash != std::string::npos) model_base = model_base.substr(slash + 1);
        proto("INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip model=%s layers=40 vocab=%zu chunk=%d session_reuse=1 kv=%s spec=%s images=0 loras=%d lora_active=%d",
              model_base.c_str(), vocab.size(), prefill_chunk, kv_name.c_str(), enable_spec ? "mtp" : "off", rt.loaded_lora_count, rt.active_lora_count());
        proto("READY %d stop", rt.max_ctx);

        std::vector<int32_t> resident;
        while (true) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(input_state->in_mu);
                input_state->in_cv.wait(lk, [&]() { return !input_state->in_lines.empty() || input_state->in_eof; });
                if (input_state->in_lines.empty() && input_state->in_eof) break;
                line = std::move(input_state->in_lines.front());
                input_state->in_lines.pop_front();
            }
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line == "LORA_LIST") {
                for (size_t i = 0; i < rt.loaded_loras.size(); ++i) {
                    const auto& lm = rt.loaded_loras[i];
                    proto("LORA %zu scale=%.6f rank=%d tensors=%d path=%s",
                          i, lm.scale, lm.max_rank, lm.tensor_count, lm.path.c_str());
                }
                proto("OK LORA_LIST count=%zu lora_active=%d", rt.loaded_loras.size(), rt.active_lora_count());
                continue;
            }
            if (line == "LORA_SCALE" || line.rfind("LORA_SCALE ", 0) == 0) {
                std::istringstream lss(line);
                std::string lcmd, idx_str, scale_str, extra;
                if (!(lss >> lcmd >> idx_str)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                errno = 0;
                char* idx_end = nullptr;
                const long idx_val = std::strtol(idx_str.c_str(), &idx_end, 10);
                if (idx_end == idx_str.c_str() || *idx_end != '\0' || errno == ERANGE ||
                    idx_val < 0 || idx_val >= static_cast<long>(rt.loaded_lora_count)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                const int idx = static_cast<int>(idx_val);
                if (!(lss >> scale_str) || (lss >> extra)) {
                    proto("ERR invalid_lora_scale");
                    continue;
                }
                errno = 0;
                char* scale_end = nullptr;
                const float new_scale = std::strtof(scale_str.c_str(), &scale_end);
                if (scale_end == scale_str.c_str() || *scale_end != '\0' || !std::isfinite(new_scale)) {
                    proto("ERR invalid_lora_scale");
                    continue;
                }
                if (!rt.set_lora_scale(idx, new_scale)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                if (enable_spec && !rt.lm_head_loras.empty()) {
                    size_t f16_li = 0;
                    size_t q8_li = 0;
                    for (size_t li = 0; li < rt.lm_head_loras.size(); ++li) {
                        const auto& lp = rt.lm_head_loras[li];
                        if (lp.is_q8_0) {
                            if (q8_li < mtp.lm_head_loras_q8.size()) {
                                mtp.lm_head_loras_q8[q8_li].eff_scale = lp.scale;
                            }
                            ++q8_li;
                        } else {
                            if (f16_li < mtp.lm_head_loras.size()) {
                                mtp.update_lora_scale(f16_li, lp.scale);
                            }
                            ++f16_li;
                        }
                    }
                    mtp.invalidate_graphs();
                }
                resident.clear();
                proto("OK LORA_SCALE idx=%d scale=%.6f", idx, new_scale);
                continue;
            }
            if (line == "LORA_LAYER_MASK" || line.rfind("LORA_LAYER_MASK ", 0) == 0) {
                std::istringstream lss(line);
                std::string lcmd, idx_str, start_str, end_str, scale_str, extra;
                if (!(lss >> lcmd >> idx_str)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                errno = 0;
                char* idx_end = nullptr;
                const long idx_val = std::strtol(idx_str.c_str(), &idx_end, 10);
                if (idx_end == idx_str.c_str() || *idx_end != '\0' || errno == ERANGE ||
                    idx_val < 0 || idx_val >= static_cast<long>(rt.loaded_lora_count)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                const int idx = static_cast<int>(idx_val);
                if (!(lss >> start_str >> end_str)) {
                    proto("ERR invalid_layer_range");
                    continue;
                }
                errno = 0;
                char* start_end = nullptr;
                const long start_val = std::strtol(start_str.c_str(), &start_end, 10);
                if (start_end == start_str.c_str() || *start_end != '\0' || errno == ERANGE) {
                    proto("ERR invalid_layer_range");
                    continue;
                }
                errno = 0;
                char* end_end = nullptr;
                const long end_val = std::strtol(end_str.c_str(), &end_end, 10);
                if (end_end == end_str.c_str() || *end_end != '\0' || errno == ERANGE ||
                    start_val < 0 || end_val < start_val || end_val >= static_cast<long>(MixRuntime::kLayers)) {
                    proto("ERR invalid_layer_range");
                    continue;
                }
                const int start_layer = static_cast<int>(start_val);
                const int end_layer = static_cast<int>(end_val);
                if (!(lss >> scale_str) || (lss >> extra)) {
                    proto("ERR invalid_lora_scale");
                    continue;
                }
                errno = 0;
                char* scale_end = nullptr;
                const float new_scale = std::strtof(scale_str.c_str(), &scale_end);
                if (scale_end == scale_str.c_str() || *scale_end != '\0' || !std::isfinite(new_scale)) {
                    proto("ERR invalid_lora_scale");
                    continue;
                }
                if (!rt.set_lora_layer_mask(idx, start_layer, end_layer, new_scale)) {
                    proto("ERR invalid_layer_range");
                    continue;
                }
                resident.clear();
                proto("OK LORA_LAYER_MASK idx=%d start=%d end=%d scale=%.6f", idx, start_layer, end_layer, new_scale);
                continue;
            }
            if (line.rfind("GEN ", 0) != 0) {
                proto("ERR unknown command");
                continue;
            }

            {
                std::lock_guard<std::mutex> lk(input_state->in_mu);
                input_state->stop_flag.store(false, std::memory_order_release);
                input_state->gen_active = true;
            }
            struct GenActiveGuard {
                std::shared_ptr<ServeInputState> st;
                ~GenActiveGuard() {
                    std::lock_guard<std::mutex> lk(st->in_mu);
                    st->gen_active = false;
                }
            } gen_active_guard{input_state};
            std::istringstream iss(line);
            std::string cmd;
            int req_max_new = 256;
            iss >> cmd >> req_max_new;
            if (req_max_new < 0) req_max_new = 0;
            std::string tok_str, last_field;
            while (iss >> tok_str) {
                if (tok_str.find('=') != std::string::npos) {
                    if (tok_str.rfind("image=", 0) == 0) {
                        proto("ERR image: picture reader not enabled on strata-mix");
                        last_field.clear();
                        break;
                    }
                    continue;
                }
                last_field = tok_str;
            }
            if (last_field.empty()) {
                if (line.find("image=") == std::string::npos) proto("ERR missing prompt token ids");
                continue;
            }
            auto req_ids = parse_csv_ids(last_field);
            if (req_ids.empty()) {
                proto("ERR empty prompt token ids");
                continue;
            }
            if (static_cast<int>(req_ids.size()) >= rt.max_ctx) {
                proto("ERR prompt length %zu exceeds max_ctx %d", req_ids.size(), rt.max_ctx);
                continue;
            }

            size_t reused = 0;
            if (!resident.empty() && req_ids.size() > resident.size()) {
                bool match = true;
                for (size_t i = 0; i < resident.size(); ++i) {
                    if (req_ids[i] != resident[i]) { match = false; break; }
                }
                if (match) reused = resident.size();
            }
            if (reused == 0) {
                rt.reset();
                if (enable_spec) mtp.reset();
                resident.clear();
            } else {
                proto("RESUME %zu", reused);
            }

            const double tp0 = now_s();
            const size_t new_n = req_ids.size() - reused;
            int next_tok = -1;
            int32_t srv_draft[5] = {};
            int srv_k = spec_k;
            if (new_n > 1 && prefill_chunk != 0) {
                const int batch_n = static_cast<int>(new_n) - 1;
                const bool feed_mtp_kv = enable_spec && (req_ids.size() <= 64);
                rt.prefill_chunks(
                    req_ids.data() + reused,
                    batch_n,
                    prefill_chunk,
                    feed_mtp_kv
                        ? std::function<void(const float*, int, int)>([&](const float* d_h_chunk, int off0, int n_c) {
                              for (int i = 0; i < n_c; ) {
                                  const int step_n = std::min(4, n_c - i);
                                  const int abs_pos = static_cast<int>(reused) + off0 + i;
                                  mtp.step(d_h_chunk + static_cast<size_t>(i) * rt.kHD,
                                           req_ids.data() + abs_pos + 1,
                                           step_n, abs_pos, /*commit_kv=*/true, /*want_next=*/false);
                                  i += step_n;
                              }
                          })
                        : std::function<void(const float*, int, int)>{});
                next_tok = rt.step(req_ids.back(), /*want_next=*/true, false);
                if (enable_spec) {
                    const int32_t mtp_tok = next_tok;
                    const int last_pos = static_cast<int>(req_ids.size()) - 1;
                    srv_draft[0] = mtp.step(rt.d_h, &mtp_tok, 1, last_pos, /*commit_kv=*/true, /*want_next=*/true);
                    for (int j = 1; j < srv_k; ++j) {
                        if (last_pos + j >= rt.max_ctx) { srv_k = j; break; }
                        srv_draft[j] = mtp.step(mtp.last_stream(), &srv_draft[j - 1], 1,
                                                last_pos + j, /*commit_kv=*/false, /*want_next=*/true);
                    }
                }
            } else {
                for (size_t i = reused; i < req_ids.size(); ++i) {
                    if (input_state->stop_flag.load(std::memory_order_relaxed)) break;
                    const bool is_last = (i + 1 == req_ids.size());
                    next_tok = rt.step(req_ids[i], is_last, false);
                    if (enable_spec) {
                        const int32_t mtp_tok = is_last ? next_tok : req_ids[i + 1];
                        const int d0 = mtp.step(rt.d_h, &mtp_tok, 1, static_cast<int>(i), /*commit_kv=*/true, /*want_next=*/is_last);
                        if (is_last) {
                            srv_draft[0] = d0;
                            for (int j = 1; j < srv_k; ++j) {
                                if (static_cast<int>(i) + j >= rt.max_ctx) { srv_k = j; break; }
                                srv_draft[j] = mtp.step(mtp.last_stream(), &srv_draft[j - 1], 1,
                                                        static_cast<int>(i) + j, /*commit_kv=*/false, /*want_next=*/true);
                            }
                        }
                    }
                }
            }
            const double tp1 = now_s();
            const double prompt_ms = (tp1 - tp0) * 1000.0;
            const double prefill_tps = (prompt_ms > 0.0) ? (new_n / (prompt_ms / 1000.0)) : 0.0;
            proto("PP %zu %zu %.1f %.1f", new_n, new_n, prompt_ms, prefill_tps);

            const bool prefill_cancelled = input_state->stop_flag.load(std::memory_order_relaxed);
            if (prefill_cancelled) {
                rt.reset();
                if (enable_spec) mtp.reset();
                resident.clear();
            } else {
                resident = req_ids;
            }
            const double td0 = now_s();
            int made = 0;
            const char* reason = "length";
            auto is_stop_tok = [&](int tok) {
                return tok == eos_id || tok == eot_id || tok == pad_id || tok == 248046 || tok == 248044;
            };
            if (prefill_cancelled || input_state->stop_flag.load(std::memory_order_relaxed)) {
                reason = "cancel";
            } else if (req_max_new <= 0) {
                reason = "length";
            } else if (!enable_spec) {
                for (int step_i = 0; step_i < req_max_new; ++step_i) {
                    if (input_state->stop_flag.load(std::memory_order_relaxed)) { reason = "cancel"; break; }
                    if (rt.pos + 1 >= rt.max_ctx) { reason = "length"; break; }
                    const int tok = next_tok;
                    if (is_stop_tok(tok)) { reason = "stop"; break; }
                    proto("T %d", tok);
                    ++made;
                    if (step_i + 1 < req_max_new && !input_state->stop_flag.load(std::memory_order_relaxed)) {
                        resident.push_back(tok);
                        next_tok = rt.step(tok, /*want_next=*/true, false);
                    }
                }
            } else {
                // Speculative MTP decode loop (2x+ speedup on gfx1101)
                if (is_stop_tok(next_tok)) {
                    reason = "stop";
                } else {
                    proto("T %d", next_tok);
                    ++made;
                    float ema_acc = 0.70f;
                    bool done_gen = (made >= req_max_new);
                    while (!done_gen && !input_state->stop_flag.load(std::memory_order_relaxed)) {
                        if (rt.pos + srv_k + 2 >= rt.max_ctx) { reason = "length"; break; }
                        const int N = srv_k + 1;
                        int32_t win[5] = {next_tok, srv_draft[0], srv_draft[1], srv_draft[2], srv_draft[3]};
                        int32_t am[5] = {};
                        int keep = 1;
                        const int pos_before = rt.pos;
                        rt.verify_step(win, N, am, keep);
                        for (int j = 0; j < keep; ++j) resident.push_back(win[j]);
                        for (int j = 0; j < keep; ++j) {
                            const int32_t tok = am[j];
                            if (is_stop_tok(tok)) {
                                reason = "stop";
                                done_gen = true;
                                break;
                            }
                            proto("T %d", tok);
                            ++made;
                            if (made >= req_max_new) {
                                reason = "length";
                                done_gen = true;
                                break;
                            }
                        }
                        if (done_gen || input_state->stop_flag.load(std::memory_order_relaxed)) {
                            if (input_state->stop_flag.load(std::memory_order_relaxed)) reason = "cancel";
                            if (pos_before + keep <= rt.max_ctx) {
                                (void)mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/false);
                            } else {
                                resident.clear();
                            }
                            break;
                        }
                        if (spec_auto) {
                            const float r = static_cast<float>(keep - 1) / static_cast<float>(srv_k);
                            ema_acc = 0.78f * ema_acc + 0.22f * r;
                            if (srv_k == 1 && ema_acc > 0.74f) srv_k = 2;
                            else if (srv_k == 2 && ema_acc > 0.78f) srv_k = 3;
                            else if (srv_k == 3 && ema_acc > 0.92f) srv_k = 4;
                            else if (srv_k == 2 && ema_acc < 0.56f) srv_k = 1;
                            else if (srv_k == 3 && ema_acc < 0.66f) srv_k = 2;
                            else if (srv_k == 4 && ema_acc < 0.84f) srv_k = 3;
                        }
                        next_tok = am[keep - 1];
                        srv_draft[0] = mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/true);
                        for (int j = 1; j < srv_k; ++j) {
                            if (pos_before + keep + j - 1 >= rt.max_ctx) { srv_k = j; break; }
                            srv_draft[j] = mtp.step(mtp.last_stream(), &srv_draft[j - 1], 1,
                                                    pos_before + keep + j - 1, /*commit_kv=*/false, /*want_next=*/true);
                        }
                    }
                }
            }
            const double td1 = now_s();
            const double decode_ms = (td1 - td0) * 1000.0;
            const double decode_tps = (decode_ms > 0.0 && made > 0) ? (made / (decode_ms / 1000.0)) : 0.0;
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.2f", decode_tps, prefill_tps);
            proto("DONE %d %zu %.1f %.1f %s 0 0 %zu 0 0", made, req_ids.size(), prompt_ms, decode_ms, reason, reused);
        }
        return 0;
    }

    BpeByteDecoder bpe;

    std::printf("PROMPT (%zu tokens): ", prompt_ids.size());
    const size_t print_lim = std::min<size_t>(prompt_ids.size(), 64);
    for (size_t i = 0; i < print_lim; ++i) {
        const int32_t id = prompt_ids[i];
        if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
            std::printf("%s", bpe.decode_token(vocab[id]).c_str());
        }
    }
    if (prompt_ids.size() > print_lim) std::printf(" ... [+%zu tokens]", prompt_ids.size() - print_lim);
    std::printf("\n--- GENERATION ---\n");
    std::fflush(stdout);

    // Prefill: batched WMMA chunked prefill when prompt is large (or --prefill-chunk > 0 without MTP)
    const auto tp0 = std::chrono::steady_clock::now();
    int next_tok = -1;
    int32_t draft[5] = {};
    const bool short_batch_pf = []() {
        const char* v = std::getenv("STRATA_MIX_SHORT_BATCH_PF");
        return v && std::atoi(v) != 0;
    }();
    const bool use_batch_prefill =
        (prefill_chunk != 0) &&
        (prompt_ids.size() > 1) &&
        (!enable_spec || prompt_ids.size() > 64 || (short_batch_pf && prompt_ids.size() >= 4));
    if (use_batch_prefill) {
        const int batch_n = static_cast<int>(prompt_ids.size()) - 1;
        // For short prompts (<= 64 tokens) with MTP, feed all chunk hidden states into
        // MTP in batched slices of 4 so drafter KV history is 100% preserved while
        // eliminating the serial 1-token prompt loop (5x+ faster TTFT).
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
        ofs.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(h_logits.size() * sizeof(float)));
        std::printf("DUMPED LOGITS: %s (%d floats)\n", dump_logits_path.c_str(), rt.kV);
    }

    // Decode loop
    std::vector<int32_t> gen_ids;
    long spec_rounds = 0;
    long spec_drafted = 0;
    long spec_accepted = 0;
    long spec_k_hist[5] = {};
    int cur_k = spec_k;
    float ema_acc = 0.65f;

    const char* env_sam = std::getenv("STRATA_MTP_AUTOSAM");
    const bool use_autosam = (enable_spec && env_sam && std::atoi(env_sam) != 0);
    strata::mix::AutoSamMatcher autosam;
    long sam_overrides = 0;
    if (use_autosam) {
        const char* env_sm = std::getenv("STRATA_MTP_AUTOSAM_MIN_MATCH");
        const int min_m = (env_sm && std::atoi(env_sm) >= 3) ? std::atoi(env_sm) : 3;
        autosam.init(min_m);
        autosam.push_batch_2way(prompt_ids.data(), prompt_ids.size());
    }
    const auto td0 = std::chrono::steady_clock::now();
    if (!enable_spec) {
        for (int g = 0; g < max_tokens; ++g) {
            gen_ids.push_back(next_tok);
            if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
                std::printf("%s", bpe.decode_token(vocab[next_tok]).c_str());
                std::fflush(stdout);
            }
            if (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id) break;
            if (g + 1 < max_tokens) {
                next_tok = rt.step(next_tok, true);
            }
        }
    } else {
        // Emit first token from prefill
        gen_ids.push_back(next_tok);
        if (use_autosam) autosam.push_2way(next_tok);
        if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
            std::printf("%s", bpe.decode_token(vocab[next_tok]).c_str());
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
            ++spec_k_hist[cur_k];
            spec_drafted += cur_k;
            spec_accepted += (keep - 1);

            for (int j = 0; j < keep; ++j) {
                const int32_t tok = am[j];
                gen_ids.push_back(tok);
                if (use_autosam) autosam.push_2way(tok);
                if (tok >= 0 && static_cast<size_t>(tok) < vocab.size()) {
                    std::printf("%s", bpe.decode_token(vocab[tok]).c_str());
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
                // Commit MTP KV via graph without running MTP lm_head or chain steps!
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
