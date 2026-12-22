// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// Lightweight native gfx1101 MTP drafter for strata-mix using Qwen4-35B-A3B-MTP.strata.
#pragma once

#include "strata/core/mix1_gpu_model.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_attn.hpp"
#include "q4_glue.hpp"
#include "q4_moe.hpp"
#include "q4_spec.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "strata/quant/fp16.hpp"
#include <string>
#include <string_view>
#include <vector>

namespace strata::mix {

struct MixMtpDrafter {
    static constexpr int kD = 2048;
    static constexpr int kHc = 4;
    static constexpr int kHD = kHc * kD;
    static constexpr int kHcRank = 256;
    static constexpr int kNExp = 256;
    static constexpr int kTopK = 8;
    static constexpr int kIMoe = 512;
    static constexpr int kIShared = 512;
    static constexpr int kV = 248320;
    static constexpr int kMaxN = 8;
    static constexpr int kEmbedRingSlots = 4;
    static constexpr float kEps = 1e-6f;

    struct HcBf16 {
        const float* norm = nullptr;
        const uint16_t* down = nullptr;
        const uint16_t* up = nullptr;
        const uint16_t* inject = nullptr;
    };

    strata::q4lite::Q4Cfg c{};
    strata::q4lite::AttnShape as{};
    strata::q4lite::AttnWeights aw{};
    strata::q4lite::AttnState ast{};
    strata::q4lite::AttnScratch asc{};
    strata::q4lite::AttnWinDev win{};
    strata::q4lite::AttnVerifyBuf vb{};

    void* w_f32_arena = nullptr;
    void* w_bf16_arena = nullptr;
    size_t w_bytes = 0;

    const float* emb_n = nullptr;
    const float* hid_n = nullptr;
    float* gamma = nullptr;
    const uint16_t* fc_emb = nullptr;
    const uint16_t* fc_hid = nullptr;
    HcBf16 ahc{}, mhc{}, fhc{};
    const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w_ix = nullptr;
    const uint16_t *router = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr, *sh_gate = nullptr;

    uint8_t* sec4 = nullptr;
    strata::q4lite::ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    size_t expert_bytes = 0;

    void* arena = nullptr;
    size_t arena_bytes = 0;
    float *d_E = nullptr, *d_en = nullptr, *d_e2 = nullptr, *d_HN = nullptr, *d_H2 = nullptr;
    float *d_Rm = nullptr, *d_Rsel = nullptr, *d_R_in = nullptr, *d_hn = nullptr, *d_t = nullptr, *d_raw = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_xr = nullptr;
    float *d_pq = nullptr, *d_pk = nullptr, *d_pv = nullptr, *d_pix = nullptr, *d_po = nullptr;
    float *d_rlog = nullptr, *d_rw = nullptr, *d_shg = nullptr, *d_shu = nullptr, *d_sha = nullptr;
    float *d_shy = nullptr, *d_sg = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
    float* d_lg = nullptr;
    float* d_ix_tail_saved = nullptr;
    bool has_saved_tail = false;
    bool ix_tail_dirty = false;
    bool use_graph = false;
    bool graphs_gpu_chain_mode = false;
    bool kv_hybrid = false;
    bool kv_cold_q4 = false;
    uint8_t* h_mtp_kv_pinned = nullptr;
    bool use_q4_lmhead = false;
    bool use_frspec_48k = false;
    int frspec_rows = 0;
    int32_t* d_fr_ids = nullptr;
    uint8_t* d_lm_q4 = nullptr;
    uint16_t* d_lm_s4 = nullptr;
    size_t q4_lm_bytes = 0;
    hipGraphExec_t chain_graph = nullptr;
    bool chain_warmed = false;
    hipGraphExec_t ref_graph[kMaxN + 1] = {};
    bool ref_warmed[kMaxN + 1] = {};
    const float* ref_bound_d_R[kMaxN + 1] = {};
    hipGraphExec_t ref_nohead_graph[kMaxN + 1] = {};
    bool ref_nohead_warmed[kMaxN + 1] = {};
    int *d_ridx = nullptr, *d_arg = nullptr;

    struct LmHeadLoraRef {
        const uint16_t* A = nullptr;
        const uint16_t* B = nullptr;
        int rank = 0;
        float scale = 0.0f;
    };
    std::vector<LmHeadLoraRef> lm_head_loras;
    std::vector<uint16_t*> lm_head_lora_B_fr;
    struct LmHeadLoraQ8Ref {
        const void* d_A_q8 = nullptr;
        const void* d_B_q8 = nullptr;
        int rank = 0;
        float eff_scale = 0.0f;
    };
    std::vector<LmHeadLoraQ8Ref> lm_head_loras_q8;
    size_t lora_B_fr_bytes = 0;
    float* d_lora_z = nullptr;
    int lora_z_cap = 0;

    float* h_embed_pinned = nullptr;
    int* h_arg_pinned = nullptr;
    hipEvent_t ev_emb_ring[kEmbedRingSlots] = {};
    bool emb_ring_inflight[kEmbedRingSlots] = {};
    int emb_ring_cursor = 0;
    hipEvent_t ev_arg_d2h = nullptr;

    hipStream_t stream = nullptr;
    const strata::core::Mix1GpuModel* target = nullptr;
    int max_ctx = 4096;
    double load_sec = 0.0;
    bool loaded = false;

    // Wave s11p68: delegate to NaN-safe strata::quant::fp32_to_bf16_rne (fixes 0x7FFFxxxx wrap bug).
    static uint16_t f32_to_bf16(float f) {
        return ::strata::quant::fp32_to_bf16_rne(f);
    }

    static bool env_opt_in_enabled(const char* name) noexcept {
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
               std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0 ||
               std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0;
    }

    static bool env_default_on_enabled(const char* name) noexcept {
        const char* v = std::getenv(name);
        if (!v || v[0] == '\0') return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        return !(std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
                 std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0 ||
                 std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0);
    }

    static bool gpu_chain_enabled() noexcept {
        return env_opt_in_enabled("STRATA_MTP_GPU_CHAIN");
    }

    static void check(hipError_t e, const char* what) {
        if (e != hipSuccess) {
            std::fprintf(stderr, "MTP HIP error at %s: %s\n", what, hipGetErrorString(e));
            std::exit(1);
        }
    }

    bool init(const std::string& mtp_path,
              const strata::core::Mix1GpuModel& tgt,
              int ctx_len,
              hipStream_t s,
              std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        if (ctx_len <= 0 || ctx_len > std::numeric_limits<int>::max() - 3) {
            err = "MTP invalid ctx_len";
            return false;
        }
        target = &tgt;
        stream = s;
        max_ctx = ((ctx_len + 3) / 4) * 4;

        strata::q4lite::Q4File f;
        if (!f.open(mtp_path, err)) return false;
        if (f.man().shard_role.rfind("mtp", 0) != 0) {
            err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')";
            return false;
        }
        c = f.cfg();

        auto al = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        auto read_vec = [&](const std::string& name, int64_t numel, float add, std::vector<float>& v) -> bool {
            const strata::q4lite::TensorInfo* ti = f.man().find(name);
            if (!ti) { err = "MTP missing tensor: " + name; return false; }
            if (ti->numel() != numel) { err = "MTP shape mismatch: " + name; return false; }
            if (!f.read_float(*ti, 1, v, err)) return false;
            if (add != 0.0f) for (float& x : v) x += add;
            return true;
        };

        const std::string a = "mtp.layers.0.attn_hyper_connection.";
        const std::string m = "mtp.layers.0.mlp_hyper_connection.";
        const std::string fh = "mtp.hyper_connection_mixer.";
        const std::string sa = "mtp.layers.0.self_attn.";
        const std::string ml = "mtp.layers.0.mlp.";
        const int64_t D = c.D, HD = c.hcD(), R = c.hc_rank;

        // 1. FP32 norm weights
        struct F32Item { std::string name; int64_t numel; float add; const float** dst; };
        std::vector<F32Item> f32_items = {
            {"mtp.pre_fc_norm_embedding.weight", D, 0.0f, &emb_n},
            {"mtp.pre_fc_norm_hidden.weight", HD, 0.0f, &hid_n},
            {a + "hc_norm.weight", HD, 0.0f, &ahc.norm},
            {m + "hc_norm.weight", HD, 0.0f, &mhc.norm},
            {fh + "hc_norm.weight", HD, 0.0f, &fhc.norm},
        };
        const size_t gam_n = static_cast<size_t>(2 * c.head_dim + 2 * c.ix_dim);
        size_t f32_tot = al(gam_n * 4);
        for (const auto& it : f32_items) f32_tot += al(static_cast<size_t>(it.numel) * 4);
        check(hipMalloc(&w_f32_arena, f32_tot), "mtp f32 malloc");
        size_t at = 0;
        std::vector<float> tmp;
        for (const auto& it : f32_items) {
            if (!read_vec(it.name, it.numel, it.add, tmp)) return false;
            check(hipMemcpy(static_cast<uint8_t*>(w_f32_arena) + at, tmp.data(), tmp.size() * 4, hipMemcpyHostToDevice), "mtp f32 h2d");
            *it.dst = reinterpret_cast<const float*>(static_cast<uint8_t*>(w_f32_arena) + at);
            at += al(tmp.size() * 4);
        }
        {
            std::vector<float> g;
            g.reserve(gam_n);
            const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
            const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
            for (int i = 0; i < 4; ++i) {
                if (!read_vec(sa + names[i], lens[i], 1.0f, tmp)) return false;
                g.insert(g.end(), tmp.begin(), tmp.end());
            }
            gamma = reinterpret_cast<float*>(static_cast<uint8_t*>(w_f32_arena) + at);
            check(hipMemcpy(gamma, g.data(), g.size() * 4, hipMemcpyHostToDevice), "mtp gamma h2d");
            aw = strata::q4lite::AttnWeights{gamma, gamma + c.head_dim, gamma + 2 * c.head_dim, gamma + 2 * c.head_dim + c.ix_dim};
        }

        // 2. BF16 dense matrices
        struct Bf16Item { std::string name; int64_t numel; const uint16_t** dst; };
        std::vector<Bf16Item> bf16_items = {
            {"mtp.fc_embedding.weight", D * D, &fc_emb},
            {"mtp.fc_hidden.weight", D * D, &fc_hid},
            {a + "input_mix_weight_down.weight", R * HD, &ahc.down},
            {a + "input_mix_weight_up.weight", R * HD, &ahc.up},
            {a + "block_inject_weight.weight", c.hc * HD, &ahc.inject},
            {m + "input_mix_weight_down.weight", R * HD, &mhc.down},
            {m + "input_mix_weight_up.weight", R * HD, &mhc.up},
            {m + "block_inject_weight.weight", c.hc * HD, &mhc.inject},
            {fh + "input_mix_weight_down.weight", R * HD, &fhc.down},
            {fh + "input_mix_weight_up.weight", R * HD, &fhc.up},
            {sa + "q_proj.weight", int64_t(c.n_head) * 2 * c.head_dim * D, &wq},
            {sa + "k_proj.weight", int64_t(c.kv_dim()) * D, &wk},
            {sa + "v_proj.weight", int64_t(c.kv_dim()) * D, &wv},
            {sa + "o_proj.weight", D * c.q_dim(), &wo},
            {sa + "indexer.index_qk_proj.weight", int64_t(c.ix_heads + c.ix_kv_heads) * c.ix_dim * D, &w_ix},
            {ml + "gate.weight", int64_t(c.n_exp) * D, &router},
            {ml + "shared_expert.gate_proj.weight", int64_t(c.I_shared) * D, &sh_g},
            {ml + "shared_expert.up_proj.weight", int64_t(c.I_shared) * D, &sh_u},
            {ml + "shared_expert.down_proj.weight", D * c.I_shared, &sh_d},
            {ml + "shared_expert_gate.weight", D, &sh_gate},
        };
        size_t bf16_tot = 0;
        for (const auto& it : bf16_items) bf16_tot += al(static_cast<size_t>(it.numel) * 2);
        check(hipMalloc(&w_bf16_arena, bf16_tot), "mtp bf16 malloc");
        at = 0;
        std::vector<uint16_t> btmp;
        for (const auto& it : bf16_items) {
            if (!read_vec(it.name, it.numel, 0.0f, tmp)) return false;
            btmp.resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) btmp[i] = f32_to_bf16(tmp[i]);
            check(hipMemcpy(static_cast<uint8_t*>(w_bf16_arena) + at, btmp.data(), btmp.size() * 2, hipMemcpyHostToDevice), "mtp bf16 h2d");
            *it.dst = reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(w_bf16_arena) + at);
            at += al(btmp.size() * 2);
        }
        w_bytes = f32_tot + bf16_tot;

        // 3. Section 4 experts
        {
            if (c.n_exp <= 0 || c.I_moe <= 0 || c.D <= 0) {
                err = "MTP invalid expert dimensions";
                return false;
            }
            const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
            const size_t sx = static_cast<size_t>(c.I_moe) * 2;
            std::vector<uint8_t> raw(static_cast<size_t>(tot));
            constexpr size_t kStage = 64ull << 20;
            for (uint64_t done = 0; done < tot; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, tot - done));
                if (!f.reader().read_at(base + done, raw.data() + done, n, err)) return false;
            }
            std::vector<strata::q4lite::ExpertDesc> desc(static_cast<size_t>(c.n_exp));
            std::vector<size_t> offs(static_cast<size_t>(c.n_exp));
            size_t cur = 0;
            for (int e = 0; e < c.n_exp; ++e) {
                const auto& en = f.expert(0, e);
                const uint64_t dn_b = static_cast<uint64_t>(c.D) * static_cast<uint64_t>(c.I_moe) / 256ull *
                                      static_cast<uint64_t>(strata::q4lite::sk_bytes(en.dn_code_id));
                if (en.body_offset > tot || static_cast<uint64_t>(en.dn_offset) > tot - en.body_offset ||
                    dn_b > tot - en.body_offset - static_cast<uint64_t>(en.dn_offset)) {
                    err = "MTP expert section4 bounds overflow";
                    return false;
                }
                const uint64_t payload_b = static_cast<uint64_t>(en.dn_offset) + dn_b;
                const uint64_t aligned_b = ((static_cast<uint64_t>(sx) + payload_b + 255ull) / 256ull) * 256ull;
                if (static_cast<uint64_t>(sx) + static_cast<uint64_t>(en.dn_offset) >
                        static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                    aligned_b > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                    aligned_b > std::numeric_limits<size_t>::max() - cur) {
                    err = "MTP expert packed size overflow";
                    return false;
                }
                strata::q4lite::ExpertDesc d{};
                d.gu_code = en.gu_code_id;
                d.dn_code = en.dn_code_id;
                d.dn_off = static_cast<int>(sx + static_cast<size_t>(en.dn_offset));
                d.body_bytes = static_cast<int>(aligned_b);
                d.off = cur;
                offs[static_cast<size_t>(e)] = cur;
                cur += static_cast<size_t>(d.body_bytes);
                desc[static_cast<size_t>(e)] = d;
            }
            std::vector<uint8_t> packed(cur, 0);
            for (int e = 0; e < c.n_exp; ++e) {
                const auto& en = f.expert(0, e);
                uint16_t* sxd = reinterpret_cast<uint16_t*>(packed.data() + offs[static_cast<size_t>(e)]);
                for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;
                const size_t dn_b = static_cast<size_t>(static_cast<uint64_t>(c.D) * static_cast<uint64_t>(c.I_moe) / 256ull *
                                                        static_cast<uint64_t>(strata::q4lite::sk_bytes(en.dn_code_id)));
                std::memcpy(packed.data() + offs[static_cast<size_t>(e)] + sx,
                            raw.data() + en.body_offset,
                            static_cast<size_t>(en.dn_offset) + dn_b);
            }
            check(hipMalloc(&sec4, cur), "mtp sec4");
            check(hipMemcpy(sec4, packed.data(), cur, hipMemcpyHostToDevice), "mtp sec4 h2d");
            expert_bytes = cur;
            std::vector<const uint8_t*> slabs(c.n_exp);
            for (int e = 0; e < c.n_exp; ++e) slabs[e] = sec4 + desc[e].off;
            check(hipMalloc(&d_experts, desc.size() * sizeof(strata::q4lite::ExpertDesc)), "mtp d_experts");
            check(hipMemcpy(d_experts, desc.data(), desc.size() * sizeof(strata::q4lite::ExpertDesc), hipMemcpyHostToDevice), "mtp d_experts h2d");
            check(hipMalloc(&slab_tab, slabs.size() * sizeof(void*)), "mtp slab_tab");
            check(hipMemcpy(slab_tab, slabs.data(), slabs.size() * sizeof(void*), hipMemcpyHostToDevice), "mtp slab_tab h2d");
        }

        // 4. Scratch + KV cache
        as.nh = c.n_head; as.nkv = c.n_kv; as.hd = c.head_dim; as.n_rot = c.rope_dim;
        as.ixh = c.ix_heads; as.ixd = c.ix_dim; as.ixb = c.ix_group; as.ix_budget = c.ix_budget;
        const size_t M = kMaxN;
        const size_t fl[] = {
            M * D, M * D, M * D, M * HD, M * HD,
            M * HD, static_cast<size_t>(HD), M * HD, M * HD, M * c.hc_rank, M * c.hc,
            M * D, M * D, M * D,
            M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * as.ix_width(), M * c.q_dim(),
            M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
            M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D,
            static_cast<size_t>(target->lm_head().N > 0 ? target->lm_head().N : kV)
        };
        float** fp[] = {
            &d_E, &d_en, &d_e2, &d_HN, &d_H2,
            &d_Rm, &d_Rsel, &d_R_in, &d_hn, &d_t, &d_raw,
            &d_x, &d_y, &d_xr,
            &d_pq, &d_pk, &d_pv, &d_pix, &d_po,
            &d_rlog, &d_rw, &d_shg, &d_shu, &d_sha,
            &d_shy, &d_sg, &d_gu, &d_act, &d_ye,
            &d_lg
        };
        const size_t asc_b = al(strata::q4lite::attn_scratch_bytes(as, kMaxN, max_ctx));
        const bool mtp_kv_ram = kv_hybrid && (max_ctx >= 262144);
        const size_t ast_b = al(mtp_kv_ram ? strata::q4lite::attn_state_bytes_ext(as, max_ctx)
                                           : strata::q4lite::attn_state_bytes(as, max_ctx));
        const size_t win_b = al(strata::q4lite::attn_win_dev_bytes(as));
        const size_t vb_b = al(strata::q4lite::attn_verify_bytes(as));
        const size_t tail_b = al(static_cast<size_t>(3) * as.ixd * sizeof(float));
        size_t total = al(M * c.top_k * 4) + al(16 * 4) + asc_b + ast_b + win_b + vb_b + tail_b;
        for (size_t n : fl) total += al(n * 4);
        check(hipMalloc(&arena, total), "mtp arena");
        arena_bytes = total;

        uint8_t* p = static_cast<uint8_t*>(arena);
        auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
        d_ridx = static_cast<int*>(take(M * c.top_k * 4));
        d_arg = static_cast<int*>(take(16 * 4));
        d_ix_tail_saved = static_cast<float*>(take(tail_b));
        for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); ++i) *fp[i] = static_cast<float*>(take(fl[i] * 4));
        bool ast_ok = false;
        if (mtp_kv_ram) {
            const int prev_fmt = strata::q4lite::attn_kv_format();
            const int mtp_fmt = (kv_cold_q4 && prev_fmt == strata::q4lite::kKvK8V4) ? strata::q4lite::kKvQ4 : prev_fmt;
            strata::q4lite::attn_set_kv_format(mtp_fmt);
            strata::q4lite::KvPoolSpec specs[4];
            const int n_pools = strata::q4lite::attn_kv_pool_specs(as, max_ctx, specs);
            if (n_pools < 0 || n_pools > 4) {
                strata::q4lite::attn_set_kv_format(prev_fmt);
                err = "MTP invalid KV pool count";
                return false;
            }
            size_t kv_tot = 0, offs[4] = {0, 0, 0, 0};
            for (int i = 0; i < n_pools; ++i) { offs[i] = kv_tot; kv_tot += al(static_cast<size_t>(specs[i].full)); }
            check(hipHostMalloc(&h_mtp_kv_pinned, kv_tot, hipHostMallocMapped), "mtp kv pinned");
            std::memset(h_mtp_kv_pinned, 0, kv_tot);
            void* d_kv = nullptr;
            check(hipHostGetDevicePointer(&d_kv, h_mtp_kv_pinned, 0), "mtp kv devptr");
            uint8_t* ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int i = 0; i < n_pools; ++i) ptrs[i] = static_cast<uint8_t*>(d_kv) + offs[i];
            ast_ok = strata::q4lite::attn_state_assign_ext(as, max_ctx, take(ast_b), ptrs, n_pools, ast);
            strata::q4lite::attn_set_kv_format(prev_fmt);
        } else {
            ast_ok = strata::q4lite::attn_state_assign(as, max_ctx, take(ast_b), ast);
        }
        if (!strata::q4lite::attn_scratch_assign(as, kMaxN, max_ctx, take(asc_b), asc) || !ast_ok ||
            !strata::q4lite::attn_win_dev_assign(as, take(win_b), win) ||
            !strata::q4lite::attn_verify_assign(as, take(vb_b), vb)) {
            err = "MTP attn assign failed";
            return false;
        }
        strata::q4lite::attn_state_reset(as, ast, stream);
        if (!strata::q4lite::gpu::moe_init(0)) { err = "MTP moe_init failed"; return false; }
        check(hipHostMalloc(&h_embed_pinned,
                            static_cast<size_t>(kEmbedRingSlots) * static_cast<size_t>(kMaxN) * static_cast<size_t>(c.D) * sizeof(float)),
              "mtp h_embed");
        check(hipHostMalloc(&h_arg_pinned, sizeof(int)), "mtp h_arg");
        for (int i = 0; i < kEmbedRingSlots; ++i) {
            check(hipEventCreateWithFlags(&ev_emb_ring[i], hipEventDisableTiming), "mtp ev_emb_ring");
            emb_ring_inflight[i] = false;
        }
        emb_ring_cursor = 0;
        check(hipEventCreateWithFlags(&ev_arg_d2h, hipEventDisableTiming), "mtp ev_arg_d2h");
        ix_tail_dirty = false;
        graphs_gpu_chain_mode = gpu_chain_enabled();

        const char* env_fr_prof = std::getenv("STRATA_MTP_FRSPEC_PROFILE");
        const std::string_view fr_profile =
            (env_fr_prof && env_fr_prof[0] != '\0') ? std::string_view(env_fr_prof) : std::string_view("default");
        use_frspec_48k = env_default_on_enabled("STRATA_MTP_FRSPEC_48K");
        use_q4_lmhead = env_opt_in_enabled("STRATA_MTP_LMHEAD_Q4");

        const auto& head = target->lm_head();
        const bool can_q4_head = (head.N > 0 && head.K > 0 && (head.K % 128) == 0 && head.d_codes != nullptr);
        if (!can_q4_head) { use_frspec_48k = false; use_q4_lmhead = false; }

        if (use_frspec_48k) {
            const auto& vocab = target->reader().vocab_tokens();
            constexpr size_t kMallBudgetBytes = 52ull * 1024ull * 1024ull;
            const size_t bytes_per_row = sizeof(int32_t) + static_cast<size_t>(head.K / 2) +
                                         static_cast<size_t>(head.K / 128) * sizeof(uint16_t);
            const int max_mall_rows = (bytes_per_row > 0)
                ? static_cast<int>(std::min<size_t>(kMallBudgetBytes / bytes_per_row, static_cast<size_t>(head.N)))
                : 0;
            const int req_rows = (fr_profile == "ja") ? 57344 : 49152;
            const int kFrRows = std::min({req_rows, max_mall_rows, head.N});
            const int kBaseEnLimit = std::min((fr_profile == "ja" || fr_profile == "48k-ja") ? 20480 : 36864, kFrRows);
            std::vector<int32_t> fr_ids;
            fr_ids.reserve(static_cast<size_t>(kFrRows));
            std::vector<uint8_t> picked(static_cast<size_t>(head.N), 0);
            auto add_id = [&](int32_t id) {
                if (id >= 0 && id < head.N && !picked[id] && static_cast<int>(fr_ids.size()) < kFrRows) {
                    picked[id] = 1;
                    fr_ids.push_back(id);
                }
            };
            for (int32_t id = 0; id < std::min(kBaseEnLimit, head.N); ++id) add_id(id);
            auto is_special_tok = [](const std::string& s) {
                return (s.size() >= 4 && s[0] == '<' && s[1] == '|' && s[s.size() - 2] == '|' && s.back() == '>') ||
                       s == "<s>" || s == "</s>" || s == "<think>" || s == "</think>";
            };
            const int32_t vocab_lim = std::min(static_cast<int32_t>(vocab.size()), head.N);
            for (int32_t id = kBaseEnLimit; id < vocab_lim && static_cast<int>(fr_ids.size()) < kFrRows; ++id) {
                if (!picked[id] && is_special_tok(vocab[id])) add_id(id);
            }
            for (int32_t id = 248040; id < std::min(248080, head.N); ++id) add_id(id);
            auto has_byte_range = [](const std::string& tok, uint8_t lo, uint8_t hi) {
                for (size_t i = 0; i < tok.size(); ++i) {
                    const uint8_t b0 = static_cast<uint8_t>(tok[i]);
                    if (b0 >= lo && b0 <= hi) return true;
                    if (b0 == 0xC3 && i + 1 < tok.size()) {
                        const uint8_t b1 = static_cast<uint8_t>(tok[i + 1]);
                        if (b1 >= (lo - 0x40u) && b1 <= (hi - 0x40u)) return true;
                    }
                }
                return false;
            };
            for (int32_t id = kBaseEnLimit; id < vocab_lim && static_cast<int>(fr_ids.size()) < kFrRows; ++id) {
                if (!picked[id] && has_byte_range(vocab[id], 0xE3, 0xE3)) add_id(id);
            }
            for (int32_t id = kBaseEnLimit; id < vocab_lim && static_cast<int>(fr_ids.size()) < kFrRows; ++id) {
                if (!picked[id] && has_byte_range(vocab[id], 0xE4, 0xE9)) add_id(id);
            }
            for (int32_t id = kBaseEnLimit; id < head.N && static_cast<int>(fr_ids.size()) < kFrRows; ++id) add_id(id);

            frspec_rows = static_cast<int>(fr_ids.size());
            const size_t ids_b = static_cast<size_t>(frspec_rows) * sizeof(int32_t);
            const size_t q4_b = static_cast<size_t>(frspec_rows) * (head.K / 2);
            const size_t s4_b = static_cast<size_t>(frspec_rows) * (head.K / 128) * sizeof(uint16_t);
            check(hipMalloc(&d_fr_ids, ids_b), "mtp d_fr_ids");
            check(hipMemcpy(d_fr_ids, fr_ids.data(), ids_b, hipMemcpyHostToDevice), "mtp fr_ids h2d");
            check(hipMalloc(&d_lm_q4, q4_b), "mtp d_fr_q4");
            check(hipMalloc(&d_lm_s4, s4_b), "mtp d_fr_s4");
            q4_lm_bytes = ids_b + q4_b + s4_b;
            strata::kernels::mix_quantize_i8_to_q4_indexed_f32(
                head.d_codes, head.d_scale_bf16, d_fr_ids, d_lm_q4, d_lm_s4, frspec_rows, head.K, stream);
        } else if (use_q4_lmhead) {
            const size_t q4_b = static_cast<size_t>(head.N) * (head.K / 2);
            const size_t s4_b = static_cast<size_t>(head.N) * (head.K / 128) * sizeof(uint16_t);
            check(hipMalloc(&d_lm_q4, q4_b), "mtp d_lm_q4");
            check(hipMalloc(&d_lm_s4, s4_b), "mtp d_lm_s4");
            q4_lm_bytes = q4_b + s4_b;
            strata::kernels::mix_quantize_i8_to_q4_f32(
                head.d_codes, head.d_scale_bf16, d_lm_q4, d_lm_s4, head.N, head.K, stream);
        }
        check(hipStreamSynchronize(stream), "mtp init sync");

        load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        loaded = true;
        return true;
    }

    void ensure_lora_z(int rank) {
        int max_rank = rank;
        for (const auto& lp : lm_head_loras) max_rank = std::max(max_rank, lp.rank);
        for (const auto& lp : lm_head_loras_q8) max_rank = std::max(max_rank, lp.rank);
        const int need_cap = std::max(64, max_rank);
        if (!d_lora_z || need_cap > lora_z_cap) {
            if (d_lora_z) { (void)hipFree(d_lora_z); d_lora_z = nullptr; lora_z_cap = 0; }
            check(hipMalloc(&d_lora_z, static_cast<size_t>(need_cap) * sizeof(float)), "mtp d_lora_z");
            lora_z_cap = need_cap;
        }
    }

    void add_lora(const uint16_t* d_A, const uint16_t* d_B, int rank, float eff_scale) {
        if (!std::isfinite(eff_scale) || eff_scale == 0.0f || !d_A || !d_B || rank <= 0) return;
        if (!env_default_on_enabled("STRATA_MTP_LORA")) return;

        invalidate_graphs();
        ensure_lora_z(rank);

        uint16_t* b_fr = nullptr;
        if (use_frspec_48k && d_fr_ids && frspec_rows > 0) {
            const size_t b_fr_bytes = static_cast<size_t>(frspec_rows) * static_cast<size_t>(rank) * sizeof(uint16_t);
            check(hipMalloc(&b_fr, b_fr_bytes), "mtp d_lora_B_fr");
            strata::kernels::mix_gather_f16_rows_f32(d_B, d_fr_ids, b_fr, frspec_rows, rank, stream);
            q4_lm_bytes += b_fr_bytes;
            lora_B_fr_bytes += b_fr_bytes;
            check(hipStreamSynchronize(stream), "mtp lora gather sync");
        }
        lm_head_loras.push_back(LmHeadLoraRef{d_A, d_B, rank, eff_scale});
        lm_head_lora_B_fr.push_back(b_fr);
    }

    void add_lora_q8_0(const void* d_A_q8, const void* d_B_q8, int rank, float eff_scale) {
        if (!std::isfinite(eff_scale) || eff_scale == 0.0f || !d_A_q8 || !d_B_q8 || rank <= 0) return;
        if (!env_default_on_enabled("STRATA_MTP_LORA")) return;

        invalidate_graphs();
        ensure_lora_z(rank);
        lm_head_loras_q8.push_back(LmHeadLoraQ8Ref{d_A_q8, d_B_q8, rank, eff_scale});
    }

    void update_lora_scale(size_t idx, float eff_scale) {
        if (!std::isfinite(eff_scale) || idx >= lm_head_loras.size()) return;
        lm_head_loras[idx].scale = eff_scale;
        invalidate_graphs();
    }

    void apply_loras(int rows, int K, bool use_frspec) {
        if ((lm_head_loras.empty() && lm_head_loras_q8.empty()) || !d_lora_z) return;
        for (size_t i = 0; i < lm_head_loras.size(); ++i) {
            const auto& lp = lm_head_loras[i];
            if (lp.scale == 0.0f) continue;
            const uint16_t* b_ptr = use_frspec
                ? ((i < lm_head_lora_B_fr.size()) ? lm_head_lora_B_fr[i] : nullptr)
                : lp.B;
            if (!lp.A || !b_ptr || lp.rank <= 0) continue;
            strata::kernels::mix_lm_head_lora_add_f16_f32(
                lp.A, b_ptr, d_x, d_lora_z, d_lg, 1, rows, lp.rank, K, lp.scale, stream);
        }
        if (!use_frspec) {
            for (const auto& lp : lm_head_loras_q8) {
                if (lp.eff_scale == 0.0f || !lp.d_A_q8 || !lp.d_B_q8 || lp.rank <= 0) continue;
                strata::kernels::mix_dense_lora_add_q8_0_f32(
                    static_cast<const uint8_t*>(lp.d_A_q8),
                    static_cast<const uint8_t*>(lp.d_B_q8),
                    d_x, d_lora_z, d_lg, 1, rows, lp.rank, K, lp.eff_scale, stream);
            }
        }
    }

    void reset() {
        if (!loaded) return;
        strata::q4lite::attn_state_reset(as, ast, stream);
        has_saved_tail = false;
        ix_tail_dirty = false;
        emb_ring_cursor = 0;
        if (stream) check(hipStreamSynchronize(stream), "mtp reset sync");
        for (int i = 0; i < kEmbedRingSlots; ++i) emb_ring_inflight[i] = false;
    }

    void invalidate_graphs() {
        if (stream) (void)hipStreamSynchronize(stream);
        for (int i = 0; i < kEmbedRingSlots; ++i) emb_ring_inflight[i] = false;
        auto drop = [](hipGraphExec_t& g) {
            if (g) { (void)hipGraphExecDestroy(g); g = nullptr; }
        };
        drop(chain_graph);
        chain_warmed = false;
        for (int i = 0; i <= kMaxN; ++i) {
            drop(ref_graph[i]);
            ref_warmed[i] = false;
            ref_bound_d_R[i] = nullptr;
            drop(ref_nohead_graph[i]);
            ref_nohead_warmed[i] = false;
        }
    }

    void hc_read(const HcBf16& hw, const float* R, int n) {
        strata::q4lite::gpu::hc_norm(R, hw.norm, n, c.hc, c.D, c.eps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_batch_f32(
            hw.down, hw.inject, d_hn, d_t, hw.inject ? d_raw : nullptr, n, c.hc_rank, c.hc, c.D, stream);
        strata::kernels::mix_hc_up_mix_bf16_batch_f32(
            hw.up, d_t, d_hn, d_x, n, c.hc, c.D, c.hc_rank, stream);
    }

    void enqueue_body(const float* d_R_ptr, int n, bool commit_kv, bool use_dev_pos, int pos0, bool want_next,
                      bool skip_rsel = false, bool skip_ix_restore = false, bool include_arg_d2h = false) {
        std::string err;
        const int D = c.D, HD = c.hcD();
        strata::q4lite::gpu::hc_norm(d_E, emb_n, n, 1, D, c.eps, d_en, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(fc_emb, d_en, d_e2, n, D, D, stream);
        strata::q4lite::gpu::hc_norm(d_R_ptr, hid_n, n, 1, HD, c.eps, d_HN, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(fc_hid, d_HN, d_H2, n * c.hc, D, D, stream);
        strata::kernels::mix_add_bcast_f32(d_H2, d_e2, d_Rm, n, c.hc, D, stream);

        hc_read(ahc, d_Rm, n);
        strata::kernels::mix_bf16_gemv_quad_batch_f32(
            wq, 2 * c.q_dim(), d_pq, wk, c.kv_dim(), d_pk,
            wv, c.kv_dim(), d_pv, w_ix, as.ix_width(), d_pix, d_x, n, D, stream);

        const size_t tail_bytes = static_cast<size_t>(3) * as.ixd * sizeof(float);
        if (use_dev_pos) {
            if (commit_kv && !skip_ix_restore) {
                check(hipMemcpyAsync(ast.ix_tail, d_ix_tail_saved, tail_bytes, hipMemcpyDeviceToDevice, stream), "mtp restore ix_tail");
            }
            if (!strata::q4lite::attn_window_dev(as, aw, ast, asc, win, vb, n, d_pq, d_pk, d_pv, d_pix, d_po, stream, err)) {
                std::fprintf(stderr, "MTP attn_window_dev error: %s\n", err.c_str());
                std::exit(1);
            }
            if (commit_kv) check(hipMemcpyAsync(d_ix_tail_saved, ast.ix_tail, tail_bytes, hipMemcpyDeviceToDevice, stream), "mtp save ix_tail");
        } else {
            if (has_saved_tail && !skip_ix_restore) {
                check(hipMemcpyAsync(ast.ix_tail, d_ix_tail_saved, tail_bytes, hipMemcpyDeviceToDevice, stream), "mtp restore ix_tail");
            }
            if (!strata::q4lite::attn_run(as, aw, ast, asc, d_pq, d_pk, d_pv, d_pix, n, pos0, d_po, stream, err)) {
                std::fprintf(stderr, "MTP attn_run error: %s\n", err.c_str());
                std::exit(1);
            }
            check(hipMemcpyAsync(d_ix_tail_saved, ast.ix_tail, tail_bytes, hipMemcpyDeviceToDevice, stream), "mtp save ix_tail");
            has_saved_tail = true;
        }
        strata::kernels::mix_bf16_gemv_batch_f32(wo, d_po, d_y, n, D, c.q_dim(), stream);
        strata::q4lite::gpu::hc_inject(d_Rm, d_y, d_raw, n, c.hc, D, stream);

        hc_read(mhc, d_Rm, n);
        strata::kernels::mix_bf16_gemv_batch_f32(router, d_x, d_rlog, n, c.n_exp, D, stream);
        strata::q4lite::gpu::route_topk(d_rlog, n, c.n_exp, c.top_k, c.norm_topk, d_ridx, d_rw, stream);
        strata::kernels::mix_bf16_gemv_triple_batch_f32(
            sh_g, c.I_shared, d_shg, sh_u, c.I_shared, d_shu, sh_gate, 1, d_sg, d_x, n, D, stream);
        strata::kernels::mix_swiglu_mul_f32(d_shg, d_shu, d_sha, n * c.I_shared, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(sh_d, d_sha, d_shy, n, D, c.I_shared, stream);

        strata::q4lite::gpu::fwht128(d_x, d_xr, n, D, stream);
        strata::q4lite::gpu::moe_gu(sec4, d_experts, 0, d_ridx, n, c.top_k, c.n_exp, D, c.I_moe, d_xr, false, d_gu, stream, slab_tab);
        strata::q4lite::gpu::moe_act(sec4, d_experts, 0, d_ridx, d_gu, n, c.top_k, c.I_moe, 0.0f, false, d_act, false, stream, slab_tab);
        strata::q4lite::gpu::moe_dn(sec4, d_experts, 0, d_ridx, n, c.top_k, c.n_exp, D, c.I_moe, d_act, false, d_ye, stream, slab_tab);
        strata::q4lite::gpu::moe_merge_inject(d_ye, d_rw, d_shy, d_sg, d_raw, n, c.top_k, D, c.hc, d_Rm, stream);

        if (!skip_rsel) {
            check(hipMemcpyAsync(d_Rsel, d_Rm + static_cast<size_t>(n - 1) * HD, static_cast<size_t>(HD) * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp Rsel");
        }

        if (want_next) {
            hc_read(fhc, d_Rsel, 1);
            const auto& head = target->lm_head();
            if (use_frspec_48k && d_lm_q4 && d_fr_ids) {
                strata::kernels::mix_q4_bf16g_gemv_f32(d_lm_q4, d_lm_s4, d_x, d_lg, frspec_rows, head.K, stream);
                apply_loras(frspec_rows, head.K, true);
                strata::q4lite::gpu::argmax_rows_q4(d_lg, 1, frspec_rows, d_arg, 16, stream);
                strata::kernels::mix_remap_token_id_f32(d_arg, d_fr_ids, frspec_rows, stream);
            } else {
                if (use_q4_lmhead && d_lm_q4) {
                    strata::kernels::mix_q4_bf16g_gemv_f32(d_lm_q4, d_lm_s4, d_x, d_lg, head.N, head.K, stream);
                } else {
                    strata::kernels::mix_i8_bf16g_gemv_f32(head.d_codes, head.d_scale_bf16, d_x, d_lg, head.N, head.K, stream);
                }
                apply_loras(head.N, head.K, false);
                strata::q4lite::gpu::argmax_rows_q4(d_lg, 1, head.N, d_arg, 16, stream);
            }
            if (include_arg_d2h) {
                check(hipMemcpyAsync(h_arg_pinned, d_arg, sizeof(int), hipMemcpyDeviceToHost, stream), "mtp arg d2h");
            }
        }
    }

    template <typename Fn>
    void run_or_capture_graph(hipGraphExec_t& graph, bool& warmed, const char* cap_tag, const char* launch_tag, Fn&& fn) {
        if (!warmed) {
            fn();
            warmed = true;
            return;
        }
        if (!graph) capture_graph_safe(graph, fn, cap_tag);
        check(hipGraphLaunch(graph, stream), launch_tag);
    }

    int step(const float* d_R, const int32_t* host_toks, int n, int pos0, bool commit_kv, bool want_next) {
        if (!loaded || !d_R || !host_toks || n < 1 || n > kMaxN) return 0;
        if (pos0 < 0 || pos0 + n > max_ctx) return -1;
        const bool gpu_chain = gpu_chain_enabled();
        if (gpu_chain != graphs_gpu_chain_mode) {
            invalidate_graphs();
            graphs_gpu_chain_mode = gpu_chain;
        }
        const size_t row_d = static_cast<size_t>(c.D), row_hd = static_cast<size_t>(c.hcD());
        const size_t slot_stride = static_cast<size_t>(kMaxN) * row_d;

        int emb_slot = 0;
        if (gpu_chain) {
            emb_slot = emb_ring_cursor;
            static_assert((kEmbedRingSlots & (kEmbedRingSlots - 1)) == 0, "kEmbedRingSlots must be power of 2");
            emb_ring_cursor = (emb_ring_cursor + 1) & (kEmbedRingSlots - 1);
            if (emb_ring_inflight[emb_slot] && ev_emb_ring[emb_slot]) {
                const hipError_t q = hipEventQuery(ev_emb_ring[emb_slot]);
                if (q == hipErrorNotReady) {
                    check(hipEventSynchronize(ev_emb_ring[emb_slot]), "mtp wait emb ring h2d");
                } else if (q != hipSuccess) {
                    check(q, "mtp query emb ring h2d");
                }
                emb_ring_inflight[emb_slot] = false;
            }
        } else {
            if (emb_ring_inflight[0] && ev_emb_ring[0]) {
                check(hipEventSynchronize(ev_emb_ring[0]), "mtp wait emb h2d");
                emb_ring_inflight[0] = false;
            }
        }

        float* h_emb_slot = h_embed_pinned + static_cast<size_t>(emb_slot) * slot_stride;
        for (int i = 0; i < n; ++i) {
            target->embed_row_f32(host_toks[i], h_emb_slot + static_cast<size_t>(i) * row_d);
        }
        check(hipMemcpyAsync(d_E, h_emb_slot, static_cast<size_t>(n) * row_d * sizeof(float), hipMemcpyHostToDevice, stream), "mtp emb h2d");
        if ((!gpu_chain || !want_next) && ev_emb_ring[emb_slot]) {
            check(hipEventRecord(ev_emb_ring[emb_slot], stream), "mtp record emb h2d");
            emb_ring_inflight[emb_slot] = true;
        }

        bool arg_d2h_enqueued = false;
        const bool skip_rsel = gpu_chain && !want_next;

        if (use_graph && has_saved_tail && !commit_kv && want_next && n == 1 && d_R == d_Rsel) {
            strata::q4lite::attn_win_set_pos(as, win, pos0, 1, stream);
            run_or_capture_graph(chain_graph, chain_warmed, "mtp cgraph", "mtp cgraph launch",
                                 [&]() { enqueue_body(d_Rsel, 1, false, true, pos0, true, false, false, gpu_chain); });
            arg_d2h_enqueued = gpu_chain;
            ix_tail_dirty = true;
        } else if (use_graph && has_saved_tail && commit_kv && n >= 1 && n <= kMaxN) {
            if (gpu_chain && want_next) {
                strata::q4lite::attn_win_set_pos(as, win, pos0, n, stream);
                if (!ref_warmed[n]) {
                    ref_bound_d_R[n] = d_R;
                    enqueue_body(d_R, n, true, true, pos0, true, false, !ix_tail_dirty, true);
                    ref_warmed[n] = true;
                    arg_d2h_enqueued = true;
                } else if (d_R == ref_bound_d_R[n]) {
                    if (!ref_graph[n]) {
                        capture_graph_safe(ref_graph[n],
                                           [&]() { enqueue_body(d_R, n, true, true, pos0, true, false, false, true); },
                                           "mtp rgraph");
                    }
                    check(hipGraphLaunch(ref_graph[n], stream), "mtp rgraph launch");
                    arg_d2h_enqueued = true;
                } else {
                    enqueue_body(d_R, n, true, true, pos0, true, false, !ix_tail_dirty, true);
                    arg_d2h_enqueued = true;
                }
            } else {
                if (!gpu_chain || d_R != d_R_in) {
                    check(hipMemcpyAsync(d_R_in, d_R, static_cast<size_t>(n) * row_hd * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp R_in");
                }
                strata::q4lite::attn_win_set_pos(as, win, pos0, n, stream);
                auto& gr = want_next ? ref_graph[n] : ref_nohead_graph[n];
                auto& wm = want_next ? ref_warmed[n] : ref_nohead_warmed[n];
                run_or_capture_graph(gr, wm, want_next ? "mtp rgraph" : "mtp rnhgraph",
                                     want_next ? "mtp rgraph launch" : "mtp rnhgraph launch",
                                     [&]() { enqueue_body(d_R_in, n, true, true, pos0, want_next, skip_rsel, false, false); });
            }
            ix_tail_dirty = false;
        } else {
            if (!commit_kv) strata::q4lite::attn_win_set_pos(as, win, pos0, n, stream);
            const bool skip_ix_restore = gpu_chain && commit_kv && !ix_tail_dirty;
            enqueue_body(d_R, n, commit_kv, !commit_kv, pos0, want_next, skip_rsel, skip_ix_restore, gpu_chain && want_next);
            arg_d2h_enqueued = gpu_chain && want_next;
            ix_tail_dirty = !commit_kv;
        }

        if (!want_next) return -1;
        if (!arg_d2h_enqueued) {
            check(hipMemcpyAsync(h_arg_pinned, d_arg, sizeof(int), hipMemcpyDeviceToHost, stream), "mtp arg d2h");
        }
        if (gpu_chain && ev_arg_d2h) {
            check(hipEventRecord(ev_arg_d2h, stream), "mtp record arg d2h");
            check(hipEventSynchronize(ev_arg_d2h), "mtp wait arg d2h");
        } else {
            check(hipStreamSynchronize(stream), "mtp step sync");
        }
        for (int i = 0; i < kEmbedRingSlots; ++i) emb_ring_inflight[i] = false;
        return *h_arg_pinned;
    }

    int draft_chain(const float* d_R, const int32_t* host_toks, int n, int pos0, int spec_k, int32_t* out_drafts) {
        if (!loaded || !d_R || !host_toks || !out_drafts || n < 1 || n > kMaxN || spec_k < 1 || spec_k > kMaxN) {
            return 0;
        }
        if (pos0 < 0 || pos0 + n + spec_k - 1 > max_ctx) return 0;
        const int d0 = step(d_R, host_toks, n, pos0, /*commit_kv=*/true, /*want_next=*/true);
        if (d0 < 0) return 0;
        out_drafts[0] = d0;
        int produced = 1;
        for (int j = 1; j < spec_k; ++j) {
            const int dj = step(last_stream(), &out_drafts[j - 1], 1, pos0 + n + j - 1,
                                /*commit_kv=*/false, /*want_next=*/true);
            if (dj < 0) break;
            out_drafts[j] = dj;
            ++produced;
        }
        return produced;
    }

    const float* last_stream() const { return d_Rsel; }
    double total_mib() const { return (w_bytes + expert_bytes + arena_bytes + q4_lm_bytes) / 1048576.0; }

    template <typename Fn>
    void capture_graph_safe(hipGraphExec_t& dst, Fn&& fn, const char* tag) {
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), tag);
        hipGraph_t g = nullptr;
        try {
            fn();
        } catch (...) {
            (void)hipStreamEndCapture(stream, &g);
            if (g) (void)hipGraphDestroy(g);
            throw;
        }
        const hipError_t end_err = hipStreamEndCapture(stream, &g);
        if (end_err != hipSuccess || !g) {
            if (g) (void)hipGraphDestroy(g);
            check(end_err != hipSuccess ? end_err : hipErrorInvalidValue, tag);
        }
        hipGraphExec_t inst = nullptr;
        const hipError_t inst_err = hipGraphInstantiate(&inst, g, nullptr, nullptr, 0);
        if (g) (void)hipGraphDestroy(g);
        check(inst_err, tag);
        if (hipGraphUpload(inst, stream) != hipSuccess) {
            (void)hipGetLastError();
        }
        if (dst) { (void)hipGraphExecDestroy(dst); dst = nullptr; }
        dst = inst;
    }

    ~MixMtpDrafter() {
        invalidate_graphs();
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        for (uint16_t* p : lm_head_lora_B_fr) { if (p) (void)hipFree(p); }
        lm_head_lora_B_fr.clear();
        freep(d_lora_z);
        freep(d_fr_ids); freep(d_lm_q4); freep(d_lm_s4);
        freep(w_f32_arena); freep(w_bf16_arena);
        freep(sec4); freep(d_experts); freep(slab_tab);
        freep(arena);
        for (int i = 0; i < kEmbedRingSlots; ++i) {
            if (ev_emb_ring[i]) { (void)hipEventDestroy(ev_emb_ring[i]); ev_emb_ring[i] = nullptr; }
        }
        if (ev_arg_d2h) { (void)hipEventDestroy(ev_arg_d2h); ev_arg_d2h = nullptr; }
        if (h_embed_pinned) (void)hipHostFree(h_embed_pinned);
        if (h_arg_pinned) (void)hipHostFree(h_arg_pinned);
        if (h_mtp_kv_pinned) (void)hipHostFree(h_mtp_kv_pinned);
    }
};

}  // namespace strata::mix
