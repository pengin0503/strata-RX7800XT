// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/include/strata/core/mix1_gpu_model.hpp
// Full 40-layer elastic VRAM loader for MIX1 v1 (Qwen4-35B-A3B-mix-s.mix).
// - Keeps embed_tokens in mmap host memory (0.48 GiB) with fast row dequant helper.
// - Places all non-expert weights (dense u5, BF16 HC/indexer/PLE, f32 norms/routers, i8 lm_head) in VRAM.
// - Ranks all 10,240 MoE experts using MIX1's built-in profile and places as many as fit
//   within STRATA_HIP_SAFE_CAP_MIB (up to 100% = 9.87 GiB) in VRAM; any coldest tail experts
//   overflowing a constrained VRAM budget live in zero-copy pinned host RAM (0-SSD).
#pragma once

#include "strata/artifact/mix1_reader.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

struct Mix1Mad1Matrix {
    const uint8_t* d_codes = nullptr;
    const void* d_scale = nullptr;
    int N = 0;
    int K = 0;
    int bits = 0;
    bool group_bf16 = false;
};

struct Mix1I8Matrix {
    const int8_t* d_codes = nullptr;
    const uint16_t* d_scale_bf16 = nullptr;
    int N = 0;
    int K = 0;
};

struct Mix1Bf16Matrix {
    const uint16_t* d_w = nullptr;
    int N = 0;
    int K = 0;
};

struct Mix1HcWeights {
    const float* norm = nullptr;       // [hc * D] raw (kernel applies 1 + w)
    Mix1Bf16Matrix down;               // [hc_rank, hc * D] plain bf16
    Mix1Bf16Matrix up;                 // [hc * D, hc_rank] plain bf16
    Mix1Bf16Matrix inject;             // [hc, hc * D] plain bf16 (null on final mixer)
};

struct Mix1GdnWeights {
    Mix1Mad1Matrix qkv;                // [8192, 2048] u5 fwht128
    Mix1Mad1Matrix z;                  // [4096, 2048] u5 fwht128
    Mix1Mad1Matrix out;                // [2048, 4096] u5 fwht128
    const float* a = nullptr;          // [32, 2048] f32
    const float* b = nullptr;          // [32, 2048] f32
    const float* conv = nullptr;       // [8192, 4] f32
    const float* ssm_a = nullptr;      // [32] f32 = -exp(A_log)
    const float* dt_bias = nullptr;    // [32] f32
    const float* norm = nullptr;       // [128] f32 (plain HF weight)
};

struct Mix1AttnWeights {
    Mix1Mad1Matrix q;                  // [8192, 2048] u5 fwht128
    Mix1Mad1Matrix k;                  // [512, 2048] u5 fwht128
    Mix1Mad1Matrix v;                  // [512, 2048] u5 fwht128
    Mix1Mad1Matrix o;                  // [2048, 4096] u5 fwht128
    const float* q_g = nullptr;        // [256] f32 = 1 + q_norm
    const float* k_g = nullptr;        // [256] f32 = 1 + k_norm
    Mix1Bf16Matrix ix_qk;              // [640, 2048] plain bf16
    const float* ixq_g = nullptr;      // [128] f32 = 1 + q_layernorm
    const float* ixk_g = nullptr;      // [128] f32 = 1 + k_layernorm
};

struct Mix1MoeWeights {
    const float* gate = nullptr;       // [256, 2048] f32
    const float* sh_gate_w = nullptr;  // [2048] f32
    Mix1Mad1Matrix sh_gate;            // [512, 2048] u5 fwht128
    Mix1Mad1Matrix sh_up;              // [512, 2048] u5 fwht128
    Mix1Mad1Matrix sh_down;            // [2048, 512] u5 fwht128
};

struct Mix1PleWeights {
    bool present = false;
    const float* conv = nullptr;       // [8192, 4] f32
    Mix1Bf16Matrix key;                // [8192, 2048] plain bf16
    Mix1Bf16Matrix value;              // [2048, 2048] plain bf16
    const float* norm_key = nullptr;   // [8192] f32 raw
    const float* norm_query = nullptr; // [8192] f32 raw
    const float* norm_conv = nullptr;  // [8192] f32 raw
};

struct Mix1LayerWeights {
    bool is_qsa = false;
    Mix1HcWeights hc_attn;
    Mix1HcWeights hc_mlp;
    Mix1GdnWeights gdn;
    Mix1AttnWeights attn;
    Mix1MoeWeights moe;
    Mix1PleWeights ple;
    std::vector<Mix1Mad1Matrix> dense_mad1;
    strata::kernels::Mix1ExpertDesc* d_gate_up_table = nullptr;
    strata::kernels::Mix1ExpertDesc* d_down_table = nullptr;
};

class Mix1GpuModel {
public:
    static constexpr int kNumLayers = 40;
    static constexpr int kNumExperts = 256;

    Mix1GpuModel() = default;
    ~Mix1GpuModel() { release(); }

    Mix1GpuModel(const Mix1GpuModel&) = delete;
    Mix1GpuModel& operator=(const Mix1GpuModel&) = delete;

    static inline float bf16_to_f32_host(uint16_t u) {
        const uint32_t bits = static_cast<uint32_t>(u) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    static bool ends_with(const std::string& s, const char* suf) {
        const size_t sl = std::strlen(suf);
        return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
    }

    static bool needs_f32_widen(const std::string& name) {
        return ends_with(name, ".hc_norm.weight") ||
               ends_with(name, ".linear_attn.A_log") ||
               ends_with(name, ".linear_attn.conv1d.weight") ||
               ends_with(name, ".linear_attn.dt_bias") ||
               ends_with(name, ".linear_attn.in_proj_a.weight") ||
               ends_with(name, ".linear_attn.in_proj_b.weight") ||
               ends_with(name, ".linear_attn.norm.weight") ||
               ends_with(name, ".self_attn.q_norm.weight") ||
               ends_with(name, ".self_attn.k_norm.weight") ||
               ends_with(name, ".self_attn.indexer.q_layernorm.weight") ||
               ends_with(name, ".self_attn.indexer.k_layernorm.weight") ||
               ends_with(name, ".mlp.gate.weight") ||
               ends_with(name, ".mlp.shared_expert_gate.weight") ||
               ends_with(name, ".ple.conv1d.weight") ||
               ends_with(name, ".ple.norm_key.weight") ||
               ends_with(name, ".ple.norm_query.weight") ||
               ends_with(name, ".ple.norm_conv.weight");
    }

    void load(const std::string& mix_path, uint64_t safe_cap_mib = 0, uint64_t kv_reserve_mib = 768) {
        release();
        const auto t0 = std::chrono::steady_clock::now();

        if (safe_cap_mib == 0) {
            const char* env_cap = std::getenv("STRATA_HIP_SAFE_CAP_MIB");
            if (env_cap && env_cap[0] != '\0') {
                if (env_cap[0] == '-') {
                    throw std::runtime_error("Mix1GpuModel: invalid negative STRATA_HIP_SAFE_CAP_MIB");
                }
                errno = 0;
                char* end = nullptr;
                const unsigned long long parsed = std::strtoull(env_cap, &end, 10);
                if (errno == ERANGE || end == env_cap || *end != '\0' || parsed == 0 ||
                    parsed > ((std::numeric_limits<uint64_t>::max)() >> 20)) {
                    throw std::runtime_error("Mix1GpuModel: invalid STRATA_HIP_SAFE_CAP_MIB");
                }
                safe_cap_mib = static_cast<uint64_t>(parsed);
            } else {
#ifdef _WIN32
                safe_cap_mib = 14848;  // Win11 WDDM cap
#else
                safe_cap_mib = 15360;  // Ubuntu Linux display cap (15872 headless)
#endif
            }
        }
        constexpr uint64_t kMaxMib = (std::numeric_limits<uint64_t>::max)() >> 20;
        if (safe_cap_mib > kMaxMib || kv_reserve_mib > kMaxMib) {
            throw std::runtime_error("Mix1GpuModel: MiB cap/reserve overflow");
        }

        reader_.open(mix_path);

        constexpr uint64_t kAlign = 256u;
        auto align_up = [](uint64_t v) { return (v + kAlign - 1u) & ~(kAlign - 1u); };

        // Compute non-expert VRAM requirement (including f32-widened tensors) + per-(layer, expert) byte size
        uint64_t non_expert_bytes = 0;
        std::vector<uint64_t> exp_bytes(kNumLayers * kNumExperts, 0);
        for (const auto& e : reader_.entries()) {
            if (e.name == "model.language_model.embed_tokens.weight") {
                h_embed_codes_ = reinterpret_cast<const int8_t*>(reader_.plane_ptr(e, "codes"));
                h_embed_scales_ = reinterpret_cast<const uint16_t*>(reader_.plane_ptr(e, "scale"));
                embed_vocab_ = static_cast<int>(e.rows());
                embed_dim_ = static_cast<int>(e.cols());
                continue;
            }
            const auto& enc = reader_.encodings()[e.enc_index];
            if (enc.scheme == "plain" && !enc.planes.empty() && enc.planes[0].dtype_id == 12) {
                // i64 metadata arrays (PLE hash parameters) — host-only
                continue;
            }
            uint64_t eb = 0;
            if (enc.scheme == "plain" && !enc.planes.empty() && enc.planes[0].is_bf16() && needs_f32_widen(e.name)) {
                eb = align_up(e.planes[0].nbytes * 2u);  // bf16 -> f32
            } else {
                for (int p = 0; p < enc.n_planes; ++p) {
                    if (enc.planes[p].role == "trellis.madg") continue;
                    eb = align_up(eb) + align_up(e.planes[p].nbytes);
                }
            }
            if (e.layer >= 0 && e.layer < kNumLayers && e.expert >= 0 && e.expert < kNumExperts) {
                exp_bytes[e.layer * kNumExperts + e.expert] += eb;
            } else {
                non_expert_bytes += eb;
            }
        }
        const uint64_t desc_bytes =
            align_up(static_cast<uint64_t>(kNumLayers) * 2u * kNumExperts * sizeof(strata::kernels::Mix1ExpertDesc));
        non_expert_bytes = align_up(non_expert_bytes) + desc_bytes;

        // Query live VRAM and determine how many profile-ranked experts fit in VRAM
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
            throw std::runtime_error("Mix1GpuModel: hipMemGetInfo failed");
        }
        const uint64_t used_b = (total_b > free_b) ? static_cast<uint64_t>(total_b - free_b) : 0u;
        const uint64_t cap_b = safe_cap_mib << 20;
        const uint64_t reserve_b = kv_reserve_mib << 20;
        const uint64_t avail_for_model =
            (cap_b > used_b && (cap_b - used_b) > reserve_b) ? (cap_b - used_b - reserve_b) : 0u;
        if (avail_for_model < non_expert_bytes) {
            throw std::runtime_error(
                "Mix1GpuModel: insufficient VRAM for non-expert weights (" +
                std::to_string(non_expert_bytes >> 20) + " MiB needed, " +
                std::to_string(avail_for_model >> 20) + " MiB available under cap " +
                std::to_string(safe_cap_mib) + " MiB)");
        }

        // Rank (layer, expert) pairs by MIX1 built-in profile (fallback to index order if empty)
        std::vector<int> order;
        order.reserve(kNumLayers * kNumExperts);
        std::vector<uint8_t> seen(kNumLayers * kNumExperts, 0);
        for (const auto& pe : reader_.profile()) {
            if (pe.layer >= 0 && pe.layer < kNumLayers && pe.expert >= 0 && pe.expert < kNumExperts) {
                const int idx = pe.layer * kNumExperts + pe.expert;
                if (!seen[idx]) {
                    seen[idx] = 1;
                    order.push_back(idx);
                }
            }
        }
        for (int idx = 0; idx < kNumLayers * kNumExperts; ++idx) {
            if (!seen[idx]) order.push_back(idx);
        }

        std::vector<uint8_t> in_vram(kNumLayers * kNumExperts, 0);
        uint64_t vram_bytes = non_expert_bytes;
        uint64_t host_bytes = 0;
        vram_experts_ = 0;
        host_experts_ = 0;
        for (int idx : order) {
            const uint64_t eb = exp_bytes[idx];
            if (eb <= avail_for_model - vram_bytes) {
                in_vram[idx] = 1;
                vram_bytes += eb;
                ++vram_experts_;
            } else {
                host_bytes += eb;
                ++host_experts_;
            }
        }

        if (hipMalloc(&d_arena_, vram_bytes) != hipSuccess) {
            throw std::runtime_error("Mix1GpuModel: hipMalloc failed for " + std::to_string(vram_bytes >> 20) + " MiB");
        }
        arena_bytes_ = vram_bytes;
        try {

        if (host_bytes > 0) {
            if (hipHostMalloc(reinterpret_cast<void**>(&h_host_arena_), host_bytes, hipHostMallocMapped) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipHostMalloc failed for " + std::to_string(host_bytes >> 20) + " MiB");
            }
            if (hipHostGetDevicePointer(reinterpret_cast<void**>(&d_host_arena_), h_host_arena_, 0) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipHostGetDevicePointer failed");
            }
            host_arena_bytes_ = host_bytes;
        }

        layers_.assign(kNumLayers, Mix1LayerWeights{});
        for (int l = 0; l < kNumLayers; ++l) layers_[l].is_qsa = ((l % 4) == 3);
        mixer_ = Mix1HcWeights{};
        ple_mult_.clear();
        ple_offsets_.clear();
        ple_vocabs_.clear();

        std::vector<std::vector<strata::kernels::Mix1ExpertDesc>> h_gu_tabs(
            kNumLayers, std::vector<strata::kernels::Mix1ExpertDesc>(kNumExperts, {nullptr, nullptr, 0, 0}));
        std::vector<std::vector<strata::kernels::Mix1ExpertDesc>> h_dn_tabs(
            kNumLayers, std::vector<strata::kernels::Mix1ExpertDesc>(kNumExperts, {nullptr, nullptr, 0, 0}));

        uint64_t vram_cur = 0;
        uint64_t host_cur = 0;
        auto upload_vram = [&](const strata::artifact::Mix1Entry& e, const char* role) -> const uint8_t* {
            uint64_t nb = 0;
            const uint8_t* src = reader_.plane_ptr(e, role, &nb);
            if (!src || nb == 0) return nullptr;
            vram_cur = align_up(vram_cur);
            uint8_t* dst = d_arena_ + vram_cur;
            if (hipMemcpy(dst, src, nb, hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipMemcpy failed for " + e.name);
            }
            vram_cur += nb;
            return dst;
        };
        auto upload_vram_f32_from_bf16 = [&](const strata::artifact::Mix1Entry& e, int mode) -> const float* {
            // mode: 0 = raw, 1 = 1 + w, 2 = -exp(w)
            uint64_t nb = 0;
            const uint8_t* src = reader_.plane_ptr(e, "codes", &nb);
            if (!src || nb == 0) return nullptr;
            const size_t n = static_cast<size_t>(nb / 2u);
            std::vector<float> tmp(n);
            const auto* bf = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) {
                float v = bf16_to_f32_host(bf[i]);
                if (mode == 1) v = 1.0f + v;
                else if (mode == 2) v = -std::exp(v);
                tmp[i] = v;
            }
            vram_cur = align_up(vram_cur);
            uint8_t* dst = d_arena_ + vram_cur;
            if (hipMemcpy(dst, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipMemcpy f32 failed for " + e.name);
            }
            vram_cur += n * sizeof(float);
            return reinterpret_cast<const float*>(dst);
        };
        auto upload_host = [&](const strata::artifact::Mix1Entry& e, const char* role) -> const uint8_t* {
            uint64_t nb = 0;
            const uint8_t* src = reader_.plane_ptr(e, role, &nb);
            if (!src || nb == 0) return nullptr;
            host_cur = align_up(host_cur);
            std::memcpy(h_host_arena_ + host_cur, src, nb);
            const uint8_t* dev_ptr = d_host_arena_ + host_cur;
            host_cur += nb;
            return dev_ptr;
        };

        for (const auto& e : reader_.entries()) {
            if (e.name == "model.language_model.embed_tokens.weight") continue;
            const auto& enc = reader_.encodings()[e.enc_index];
            if (e.name == "lm_head.weight") {
                lm_head_.d_codes = reinterpret_cast<const int8_t*>(upload_vram(e, "codes"));
                lm_head_.d_scale_bf16 = reinterpret_cast<const uint16_t*>(upload_vram(e, "scale"));
                lm_head_.N = static_cast<int>(e.rows());
                lm_head_.K = static_cast<int>(e.cols());
            } else if (enc.scheme == "plain" && !enc.planes.empty() && enc.planes[0].dtype_id == 12) {
                uint64_t nb = 0;
                const auto* p64 = reinterpret_cast<const int64_t*>(reader_.plane_ptr(e, "codes", &nb));
                if (!p64 || nb == 0) continue;
                const size_t n64 = static_cast<size_t>(nb / 8u);
                if (ends_with(e.name, ".ple_embedding.layer_multipliers")) {
                    ple_mult_.assign(n64, 0);
                    for (size_t i = 0; i < n64; ++i) ple_mult_[i] = static_cast<uint64_t>(p64[i]);
                } else if (ends_with(e.name, ".ple_embedding.ngram_heads_offsets")) {
                    ple_offsets_.assign(n64, 0);
                    for (size_t i = 0; i < n64; ++i) ple_offsets_[i] = static_cast<uint64_t>(p64[i]);
                } else if (ends_with(e.name, ".ple_embedding.ngram_heads_vocab_sizes")) {
                    ple_vocabs_.assign(n64, 0);
                    for (size_t i = 0; i < n64; ++i) ple_vocabs_[i] = static_cast<uint64_t>(p64[i]);
                }
            } else if (e.layer >= 0 && e.layer < kNumLayers && e.expert >= 0 && e.expert < kNumExperts) {
                const bool to_vram = in_vram[e.layer * kNumExperts + e.expert] != 0;
                strata::kernels::Mix1ExpertDesc desc{};
                desc.codes = to_vram ? upload_vram(e, "codes") : upload_host(e, "codes");
                desc.scale = reinterpret_cast<const float*>(to_vram ? upload_vram(e, "scale") : upload_host(e, "scale"));
                if (enc.planes.empty()) {
                    throw std::runtime_error("Mix1GpuModel: empty planes for expert " + e.name);
                }
                desc.bits = enc.planes[0].code_bits();
                if (e.slot == 0) h_gu_tabs[e.layer][e.expert] = desc;
                else if (e.slot == 1) h_dn_tabs[e.layer][e.expert] = desc;
            } else if (e.layer >= 0 && e.layer < kNumLayers && enc.scheme == "mix.mad1") {
                if (enc.planes.empty()) {
                    throw std::runtime_error("Mix1GpuModel: empty planes for mad1 " + e.name);
                }
                if (e.rows() > static_cast<uint64_t>((std::numeric_limits<int>::max)()) ||
                    e.cols() > static_cast<uint64_t>((std::numeric_limits<int>::max)())) {
                    throw std::runtime_error("Mix1GpuModel: tensor dimensions overflow int for " + e.name);
                }
                Mix1Mad1Matrix m{};
                m.d_codes = upload_vram(e, "codes");
                m.d_scale = upload_vram(e, "scale");
                m.N = static_cast<int>(e.rows());
                m.K = static_cast<int>(e.cols());
                m.bits = enc.planes[0].code_bits();
                const int si = enc.find_plane("scale");
                m.group_bf16 = (si >= 0) && enc.planes[si].is_bf16();
                auto& L = layers_[e.layer];
                L.dense_mad1.push_back(m);
                if (ends_with(e.name, ".linear_attn.in_proj_qkv.weight")) L.gdn.qkv = m;
                else if (ends_with(e.name, ".linear_attn.in_proj_z.weight")) L.gdn.z = m;
                else if (ends_with(e.name, ".linear_attn.out_proj.weight")) L.gdn.out = m;
                else if (ends_with(e.name, ".self_attn.q_proj.weight")) L.attn.q = m;
                else if (ends_with(e.name, ".self_attn.k_proj.weight")) L.attn.k = m;
                else if (ends_with(e.name, ".self_attn.v_proj.weight")) L.attn.v = m;
                else if (ends_with(e.name, ".self_attn.o_proj.weight")) L.attn.o = m;
                else if (ends_with(e.name, ".mlp.shared_expert.gate_proj.weight")) L.moe.sh_gate = m;
                else if (ends_with(e.name, ".mlp.shared_expert.up_proj.weight")) L.moe.sh_up = m;
                else if (ends_with(e.name, ".mlp.shared_expert.down_proj.weight")) L.moe.sh_down = m;
            } else if (enc.scheme == "plain" && !enc.planes.empty() && enc.planes[0].is_bf16()) {
                if (e.layer == -1) {
                    if (ends_with(e.name, "hyper_connection_mixer.hc_norm.weight")) {
                        mixer_.norm = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, "hyper_connection_mixer.input_mix_weight_down.weight")) {
                        mixer_.down = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                       static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, "hyper_connection_mixer.input_mix_weight_up.weight")) {
                        mixer_.up = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                     static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else {
                        (void)upload_vram(e, "codes");
                    }
                } else if (e.layer >= 0 && e.layer < kNumLayers) {
                    auto& L = layers_[e.layer];
                    if (ends_with(e.name, ".attn_hyper_connection.hc_norm.weight")) {
                        L.hc_attn.norm = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".attn_hyper_connection.input_mix_weight_down.weight")) {
                        L.hc_attn.down = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                          static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".attn_hyper_connection.input_mix_weight_up.weight")) {
                        L.hc_attn.up = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                        static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".attn_hyper_connection.block_inject_weight.weight")) {
                        L.hc_attn.inject = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                            static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".mlp_hyper_connection.hc_norm.weight")) {
                        L.hc_mlp.norm = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".mlp_hyper_connection.input_mix_weight_down.weight")) {
                        L.hc_mlp.down = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                         static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".mlp_hyper_connection.input_mix_weight_up.weight")) {
                        L.hc_mlp.up = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                       static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".mlp_hyper_connection.block_inject_weight.weight")) {
                        L.hc_mlp.inject = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                           static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".linear_attn.A_log")) {
                        L.gdn.ssm_a = upload_vram_f32_from_bf16(e, 2);
                    } else if (ends_with(e.name, ".linear_attn.conv1d.weight")) {
                        L.gdn.conv = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".linear_attn.dt_bias")) {
                        L.gdn.dt_bias = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".linear_attn.in_proj_a.weight")) {
                        L.gdn.a = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".linear_attn.in_proj_b.weight")) {
                        L.gdn.b = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".linear_attn.norm.weight")) {
                        L.gdn.norm = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".self_attn.q_norm.weight")) {
                        L.attn.q_g = upload_vram_f32_from_bf16(e, 1);
                    } else if (ends_with(e.name, ".self_attn.k_norm.weight")) {
                        L.attn.k_g = upload_vram_f32_from_bf16(e, 1);
                    } else if (ends_with(e.name, ".self_attn.indexer.index_qk_proj.weight")) {
                        L.attn.ix_qk = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                        static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".self_attn.indexer.q_layernorm.weight")) {
                        L.attn.ixq_g = upload_vram_f32_from_bf16(e, 1);
                    } else if (ends_with(e.name, ".self_attn.indexer.k_layernorm.weight")) {
                        L.attn.ixk_g = upload_vram_f32_from_bf16(e, 1);
                    } else if (ends_with(e.name, ".mlp.gate.weight")) {
                        L.moe.gate = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".mlp.shared_expert_gate.weight")) {
                        L.moe.sh_gate_w = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".ple.conv1d.weight")) {
                        L.ple.present = true;
                        L.ple.conv = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".ple.key_proj.weight")) {
                        L.ple.present = true;
                        L.ple.key = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                     static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".ple.value_proj.weight")) {
                        L.ple.present = true;
                        L.ple.value = {reinterpret_cast<const uint16_t*>(upload_vram(e, "codes")),
                                       static_cast<int>(e.rows()), static_cast<int>(e.cols())};
                    } else if (ends_with(e.name, ".ple.norm_key.weight")) {
                        L.ple.present = true;
                        L.ple.norm_key = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".ple.norm_query.weight")) {
                        L.ple.present = true;
                        L.ple.norm_query = upload_vram_f32_from_bf16(e, 0);
                    } else if (ends_with(e.name, ".ple.norm_conv.weight")) {
                        L.ple.present = true;
                        L.ple.norm_conv = upload_vram_f32_from_bf16(e, 0);
                    } else {
                        (void)upload_vram(e, "codes");
                    }
                }
            } else {
                (void)upload_vram(e, "codes");
            }
        }

        vram_cur = align_up(vram_cur);
        for (int l = 0; l < kNumLayers; ++l) {
            const size_t tb = kNumExperts * sizeof(strata::kernels::Mix1ExpertDesc);
            auto* d_gu = reinterpret_cast<strata::kernels::Mix1ExpertDesc*>(d_arena_ + vram_cur);
            if (hipMemcpy(d_gu, h_gu_tabs[l].data(), tb, hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipMemcpy failed for gate_up expert table");
            }
            layers_[l].d_gate_up_table = d_gu;
            vram_cur += tb;

            auto* d_dn = reinterpret_cast<strata::kernels::Mix1ExpertDesc*>(d_arena_ + vram_cur);
            if (hipMemcpy(d_dn, h_dn_tabs[l].data(), tb, hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipMemcpy failed for down expert table");
            }
            layers_[l].d_down_table = d_dn;
            vram_cur += tb;
        }
        if (hipDeviceSynchronize() != hipSuccess) {
            throw std::runtime_error("Mix1GpuModel: hipDeviceSynchronize failed after load");
        }

        const auto t1 = std::chrono::steady_clock::now();
        load_sec_ = std::chrono::duration<double>(t1 - t0).count();
        } catch (...) {
            release();
            throw;
        }
    }

    // Dequantize one embedding row [embed_dim_] from host mmap (i8 + bf16 group-128 scale, plain domain).
    void embed_row_f32(int token_id, float* out) const {
        if (!out || !h_embed_codes_ || !h_embed_scales_ || embed_dim_ <= 0 || (embed_dim_ % 128) != 0 ||
            token_id < 0 || token_id >= embed_vocab_) {
            throw std::runtime_error("Mix1GpuModel::embed_row_f32: invalid buffer or token id " + std::to_string(token_id));
        }
        const int n_blk = embed_dim_ / 128;
        const int8_t* row_c = h_embed_codes_ + static_cast<size_t>(token_id) * embed_dim_;
        const uint16_t* row_s = h_embed_scales_ + static_cast<size_t>(token_id) * n_blk;
        for (int b = 0; b < n_blk; ++b) {
            const float sc = bf16_to_f32_host(row_s[b]);
            const int base = b * 128;
            for (int j = 0; j < 128; ++j) {
                out[base + j] = static_cast<float>(row_c[base + j]) * sc;
            }
        }
    }

    void release() {
        if (d_arena_) { (void)hipFree(d_arena_); d_arena_ = nullptr; }
        if (h_host_arena_) { (void)hipHostFree(h_host_arena_); h_host_arena_ = nullptr; d_host_arena_ = nullptr; }
        arena_bytes_ = 0;
        host_arena_bytes_ = 0;
        vram_experts_ = 0;
        host_experts_ = 0;
        h_embed_codes_ = nullptr;
        h_embed_scales_ = nullptr;
        embed_vocab_ = 0;
        embed_dim_ = 0;
        layers_.clear();
        mixer_ = Mix1HcWeights{};
        lm_head_ = Mix1LmHeadWeights{};
        ple_mult_.clear();
        ple_offsets_.clear();
        ple_vocabs_.clear();
        load_sec_ = 0.0;
        reader_.close();
    }

    uint64_t arena_bytes() const { return arena_bytes_; }
    uint64_t host_arena_bytes() const { return host_arena_bytes_; }
    int vram_experts() const { return vram_experts_; }
    int host_experts() const { return host_experts_; }
    double load_sec() const { return load_sec_; }
    int embed_vocab() const { return embed_vocab_; }
    int embed_dim() const { return embed_dim_; }
    const Mix1HcWeights& mixer() const { return mixer_; }
    const Mix1I8Matrix& lm_head() const { return lm_head_; }
    const std::vector<Mix1LayerWeights>& layers() const { return layers_; }
    const std::vector<uint64_t>& ple_mult() const { return ple_mult_; }
    const std::vector<uint64_t>& ple_offsets() const { return ple_offsets_; }
    const std::vector<uint64_t>& ple_vocabs() const { return ple_vocabs_; }
    const strata::artifact::Mix1Reader& reader() const { return reader_; }

private:
    strata::artifact::Mix1Reader reader_;
    uint8_t* d_arena_ = nullptr;
    uint8_t* h_host_arena_ = nullptr;
    uint8_t* d_host_arena_ = nullptr;
    uint64_t arena_bytes_ = 0;
    uint64_t host_arena_bytes_ = 0;
    int vram_experts_ = 0;
    int host_experts_ = 0;
    double load_sec_ = 0.0;
    const int8_t* h_embed_codes_ = nullptr;
    const uint16_t* h_embed_scales_ = nullptr;
    int embed_vocab_ = 0;
    int embed_dim_ = 0;
    Mix1HcWeights mixer_{};
    Mix1I8Matrix lm_head_{};
    std::vector<Mix1LayerWeights> layers_;
    std::vector<uint64_t> ple_mult_;
    std::vector<uint64_t> ple_offsets_;
    std::vector<uint64_t> ple_vocabs_;
};

}  // namespace strata::core
