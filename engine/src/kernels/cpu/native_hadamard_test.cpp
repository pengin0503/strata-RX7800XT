// src/kernels/cpu/native_hadamard_test.cpp - APR port, stage 3: Hadamard-folded trellis experts
// plus standalone FWHT (head_dim=64, 128, 256), Rotated Q4 KV (STRATA_KV_ROTATED_Q4), and
// Dynamic KV Hot/Cold Demotion (STRATA_KV_DYNAMIC_DEMOTION) verification.
#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/core/adaptive_softcap_turbokv.hpp"
#include "strata/core/kv_elastic_rx7800xt.hpp"
#include "strata/core/kv_host_dma.hpp"
#include "strata/core/paged_kv_block_manager.hpp"
#include "strata/core/paged_kv_defrag_compactor.hpp"
#include "strata/core/qsa_host_kv_offload.hpp"
#include "strata/core/shadowkv_quest_selector.hpp"
#include "strata/core/turboquant_kv_codec.hpp"

#if defined(__has_include)
#if __has_include("ggml.h") && __has_include("ggml-cpu.h")
#define STRATA_NATIVE_HADAMARD_HAS_GGML 1
#endif
#endif

#if defined(STRATA_NATIVE_HADAMARD_HAS_GGML)
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "ggml.h"
#include "ggml-cpu.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#if defined(_MSC_VER)   // MSVC has no __builtin_popcount
#include <intrin.h>
#define __builtin_popcount(x) __popcnt((unsigned) (x))
#endif

using namespace strata::kernels::cpu;

namespace {

constexpr int B = 128;

#if defined(STRATA_NATIVE_HADAMARD_HAS_GGML)
constexpr int H = 2560, FF = 640;

struct Expert {
    int gu_type = 0, d_type = 0;
    std::vector<uint8_t> gate, up, down;   // ggml rows: gate/up [FF rows of H], down [H rows of FF]
    std::vector<float> s_h, s_ff;          // sign vectors (empty: identity)
};

double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        num += (double) (a[i] - b[i]) * (a[i] - b[i]);
        den += (double) b[i] * b[i];
    }
    return std::sqrt(num / (den > 0 ? den : 1));
}

float silu(float g) { return g / (1.f + std::exp(-g)); }

std::vector<float> strata_expert(const Expert& e, const std::vector<float>& x, bool rotate,
                                 const NativeFmt* loaded = nullptr) {
    NativeFmt f;
    std::string err;
    if (!native_fmt(e.gu_type, e.d_type, H, FF, f, err)) { std::fprintf(stderr, "native_fmt: %s\n", err.c_str()); std::exit(1); }
    if (rotate && loaded) {
        f = *loaded;
    } else if (rotate) {
        f.had_block = B;
        f.had_gu = f.had_d = true;
        f.gu_signs = e.s_h.empty() ? nullptr : e.s_h.data();
        f.d_signs = e.s_ff.empty() ? nullptr : e.s_ff.data();
    }
    std::vector<uint8_t> blob(f.bytes);
    std::memcpy(blob.data(), e.gate.data(), e.gate.size());
    std::memcpy(blob.data() + f.up_off, e.up.data(), e.up.size());
    std::memcpy(blob.data() + f.down_off, e.down.data(), e.down.size());
    std::vector<uint8_t> act(kNativeActBytes), hq(kNativeHBytes);
    std::vector<float> ff(FF), out(H);
    native_quant_act(f, x.data(), act.data());
    const void* a[1] = {act.data()};
    float* ffp[1] = {ff.data()};
    native_gu_rows(f, blob.data(), a, 1, ffp, 0, FF);
    native_quant_h(f, ff.data(), hq.data());
    const void* hp[1] = {hq.data()};
    float* op[1] = {out.data()};
    native_down_rows(f, blob.data(), hp, 1, op, 0, H);
    return out;
}

std::vector<float> llama_expert(const Expert& e, const std::vector<float>& x) {
    ggml_init_params ip = {(size_t) 256 << 20, nullptr, false};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* rot = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, B, B);
    float* R = (float*) rot->data;
    const float scale = 1.0f / sqrtf((float) B);
    for (uint32_t r = 0; r < (uint32_t) B; ++r)
        for (uint32_t c = 0; c < (uint32_t) B; ++c) {
            uint32_t p = r & c;
            p ^= p >> 16; p ^= p >> 8; p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
            R[r * B + c] = (p & 1) ? -scale : scale;
        }
    auto hadamard = [&](ggml_tensor* cur, const std::vector<float>& signs) {
        if (!signs.empty()) {
            ggml_tensor* s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) signs.size());
            std::memcpy(s->data, signs.data(), signs.size() * sizeof(float));
            cur = ggml_mul(ctx, cur, s);
        }
        ggml_tensor* res = ggml_reshape_2d(ctx, cur, B, ggml_nelements(cur) / B);
        res = ggml_mul_mat(ctx, rot, res);
        return ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);
    };
    ggml_tensor* wg = ggml_new_tensor_2d(ctx, (ggml_type) e.gu_type, H, FF);
    ggml_tensor* wu = ggml_new_tensor_2d(ctx, (ggml_type) e.gu_type, H, FF);
    ggml_tensor* wd = ggml_new_tensor_2d(ctx, (ggml_type) e.d_type, FF, H);
    std::memcpy(wg->data, e.gate.data(), e.gate.size());
    std::memcpy(wu->data, e.up.data(), e.up.size());
    std::memcpy(wd->data, e.down.data(), e.down.size());
    ggml_tensor* xt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
    std::memcpy(xt->data, x.data(), H * sizeof(float));
    ggml_tensor* xr = hadamard(xt, e.s_h);
    ggml_tensor* g = ggml_mul_mat(ctx, wg, xr);
    ggml_tensor* u = ggml_mul_mat(ctx, wu, xr);
    ggml_tensor* h = ggml_mul(ctx, ggml_silu(ctx, g), u);
    ggml_tensor* out = ggml_mul_mat(ctx, wd, hadamard(h, e.s_ff));
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    std::vector<float> y(H);
    std::memcpy(y.data(), out->data, H * sizeof(float));
    ggml_free(ctx);
    return y;
}

std::vector<uint8_t> fold_and_quantize(const std::vector<float>& w, int rows, int cols, const std::vector<float>& s,
                                       int type, std::vector<float>& folded) {
    folded.assign(w.begin(), w.end());
    for (int r = 0; r < rows; ++r) hadamard_rotate(folded.data() + (size_t) r * cols, cols, B, s.data());
    std::vector<uint8_t> q(ggml_row_size((ggml_type) type, cols) * rows);
    ggml_quantize_chunk((ggml_type) type, folded.data(), q.data(), 0, rows, cols, nullptr);
    return q;
}

int synthetic(int gu_type, int d_type) {
    std::mt19937 rng(1234 + gu_type * 7 + d_type);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> coin(0, 1);
    Expert e;
    e.gu_type = gu_type;
    e.d_type = d_type;
    std::vector<float> wg((size_t) FF * H), wu((size_t) FF * H), wd((size_t) H * FF), x(H);
    for (auto& v : wg) v = nd(rng) * 0.02f;
    for (auto& v : wu) v = nd(rng) * 0.02f;
    for (auto& v : wd) v = nd(rng) * 0.02f;
    for (auto& v : x) v = nd(rng);
    x[17] = 40.f;
    e.s_h.resize(H);
    e.s_ff.resize(FF);
    for (auto& v : e.s_h) v = coin(rng) ? 1.f : -1.f;
    for (auto& v : e.s_ff) v = coin(rng) ? 1.f : -1.f;
    std::vector<float> fg, fu, fd;
    e.gate = fold_and_quantize(wg, FF, H, e.s_h, gu_type, fg);
    e.up = fold_and_quantize(wu, FF, H, e.s_h, gu_type, fu);
    e.down = fold_and_quantize(wd, H, FF, e.s_ff, d_type, fd);

    std::vector<float> h(FF), ref(H);
    for (int r = 0; r < FF; ++r) {
        double g = 0, u = 0;
        for (int c = 0; c < H; ++c) { g += (double) wg[(size_t) r * H + c] * x[c]; u += (double) wu[(size_t) r * H + c] * x[c]; }
        h[r] = silu((float) g) * (float) u;
    }
    for (int r = 0; r < H; ++r) {
        double o = 0;
        for (int c = 0; c < FF; ++c) o += (double) wd[(size_t) r * FF + c] * h[c];
        ref[r] = (float) o;
    }
    const auto ours = strata_expert(e, x, true);
    const auto llama = llama_expert(e, x);
    const auto unrot = strata_expert(e, x, false);
    const double e_ll = rel(ours, llama), e_ref = rel(ours, ref), e_llref = rel(llama, ref), e_un = rel(unrot, ref);
    std::printf("synthetic %s/%s: strata vs llama.cpp graph %.2e | vs unrotated float expert: strata %.4f, llama.cpp "
                "%.4f | strata WITHOUT the rotation %.4f\n", ggml_type_name((ggml_type) gu_type),
                ggml_type_name((ggml_type) d_type), e_ll, e_ref, e_llref, e_un);
    const bool hi = gu_type == 8 && d_type == 8;
    const bool ok = e_ll < 2e-3 && std::fabs(e_ref - e_llref) < 0.01 && (!hi || (e_ref < 0.03 && e_un > 0.8));
    std::printf("  %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

int real(const char* pack, const char* path, int layer, int expert) {
    std::string err;
    if (!expert_layout_load(pack, 48, 512, err)) { std::fprintf(stderr, "expert_layout_load: %s\n", err.c_str()); return 1; }
    const ExpertLayout& lay = expert_layout();
    const HadamardSpec& hs = hadamard_spec();
    if (!lay.native || !hs.any() || lay.version != 5) { std::fprintf(stderr, "%s: not a v5 (Hadamard) native pack\n", pack); return 1; }
    const NativeFmt& lf = lay.fmt[(size_t) layer];
    if (lf.had_block != B || !lf.had_gu || !lf.had_d) { std::fprintf(stderr, "layer %d is not folded in the pack\n", layer); return 1; }
    strata::GgufFile g(path);
    Expert e;
    if (const float* sh = hadamard_signs(H)) e.s_h.assign(sh, sh + H);
    if (const float* sf = hadamard_signs(FF)) e.s_ff.assign(sf, sf + FF);
    auto slice = [&](const char* role, std::vector<uint8_t>& dst, int& type) {
        const std::string name = "blk." + std::to_string(layer) + ".ffn_" + role + "_exps.weight";
        const strata::TensorInfo* t = g.find(name);
        if (!t || t->shape.size() != 3) { std::fprintf(stderr, "missing %s\n", name.c_str()); std::exit(1); }
        type = (int) t->type;
        const size_t per = ggml_row_size((ggml_type) type, (int64_t) t->shape[0]) * t->shape[1];
        const uint8_t* p = g.tensor_data(*t) + per * (size_t) expert;
        dst.assign(p, p + per);
    };
    int dt = 0, ut = 0;
    slice("gate", e.gate, e.gu_type);
    slice("up", e.up, ut);
    slice("down", e.down, dt);
    e.d_type = dt;
    if (e.gu_type != lf.gu_type || e.d_type != lf.d_type) { std::fprintf(stderr, "the pack and the GGUF disagree\n"); return 1; }
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(H);
    for (auto& v : x) v = nd(rng);
    x[17] = 40.f;
    const auto ours = strata_expert(e, x, true, &lf);
    const auto llama = llama_expert(e, x);
    const auto unrot = strata_expert(e, x, false);
    const double e_ll = rel(ours, llama), e_un = rel(unrot, llama);
    std::printf("%s layer %d expert %d (%s/%s, signs %s): strata vs llama.cpp graph %.2e | without the rotation %.3f\n",
                path, layer, expert, ggml_type_name((ggml_type) e.gu_type), ggml_type_name((ggml_type) e.d_type),
                e.s_h.empty() ? "identity" : "explicit", e_ll, e_un);
    bool ok = e_ll < 2e-3 && e_un > 0.3;
    std::printf("  %s\n", ok ? "ok" : "FAILED");

    {
        constexpr int NT = 3;
        ExpertPool pool(4, false, false);
        std::vector<uint8_t> blob(lf.bytes);
        std::memcpy(blob.data(), e.gate.data(), e.gate.size());
        std::memcpy(blob.data() + lf.up_off, e.up.data(), e.up.size());
        std::memcpy(blob.data() + lf.down_off, e.down.data(), e.down.size());
        std::vector<std::vector<float>> xs(NT, std::vector<float>(H)), outs(NT, std::vector<float>(H));
        std::vector<std::vector<uint8_t>> acts(NT, std::vector<uint8_t>(kNativeActBytes));
        ExpertJobMulti job;
        job.blob = blob.data();
        job.nt = NT;
        for (int t = 0; t < NT; ++t) {
            for (auto& v : xs[t]) v = nd(rng);
            xs[t][(size_t) (101 * t + 5)] = 30.f;
            native_quant_act(lf, xs[t].data(), acts[t].data());
            job.nact[t] = acts[t].data();
            job.out[t] = outs[t].data();
        }
        pool.run_split_multi_native(lf, &job, 1);
        double worst = 0;
        for (int t = 0; t < NT; ++t) worst = std::max(worst, rel(outs[t], llama_expert(e, xs[t])));
        const bool pok = worst < 2e-3;
        std::printf("  ExpertPool::run_split_multi_native, %d tokens: worst vs llama.cpp graph %.2e  %s\n", NT, worst,
                    pok ? "ok" : "FAILED");
        ok = ok && pok;
    }
    return ok ? 0 : 1;
}
#endif

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

// Check FWHT against dense normalized Sylvester matrix for head_dim = 64, 128, 256.
int fwht_check() {
    int rc = 0;
    const int dims[3] = {64, 128, 256};
    for (int d : dims) {
        std::mt19937 rng(7 + d);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(d), y(d), s(d);
        for (auto& v : x) v = nd(rng);
        x[d / 3] = 35.0f;  // Massive channel outlier
        for (int i = 0; i < d; ++i) s[i] = (i * 37 % 5) < 2 ? -1.f : 1.f;
        y = x;
        hadamard_rotate(y.data(), d, d, s.data());
        double worst = 0.0;
        double norm_x = 0.0, norm_y = 0.0;
        for (int r = 0; r < d; ++r) {
            norm_x += (double) x[r] * x[r];
            norm_y += (double) y[r] * y[r];
            double acc = 0.0;
            for (int c = 0; c < d; ++c) acc += ((__builtin_popcount(r & c) & 1) ? -1.0 : 1.0) * s[c] * x[c];
            worst = std::max(worst, std::fabs(acc / std::sqrt((double) d) - y[r]));
        }
        // Check involution: H(y) * s == x
        std::vector<float> inv = y;
        hadamard_rotate(inv.data(), d, d, nullptr);
        double inv_err = 0.0;
        for (int i = 0; i < d; ++i) inv_err = std::max(inv_err, std::fabs((double) (inv[i] * s[i]) - x[i]));
        const double norm_rel = std::fabs(std::sqrt(norm_x) - std::sqrt(norm_y)) / std::sqrt(norm_x);
        const bool ok = worst < 1e-4 && inv_err < 1e-4 && norm_rel < 1e-5;
        std::printf("FWHT dim=%d vs dense Sylvester: max_diff=%.2e inv_err=%.2e norm_rel=%.2e  %s\n",
                    d, worst, inv_err, norm_rel, ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }
    return rc;
}

int rotated_q4_kv_check() {
    using namespace strata::core;
    int rc = 0;

    // 1. Dynamic env toggle verification (never static-const cached, fail-closed on FP8)
    set_env_var("STRATA_KV_FP8", "0");
    set_env_var("STRATA_HC_Q8", "0");
    set_env_var("STRATA_KV_ROTATED_Q4", nullptr);
    bool env_ok = !kv_rotated_q4_enabled() && !adaptive_softcap_rotated_q4_enabled();
    set_env_var("STRATA_KV_ROTATED_Q4", "1");
    env_ok = env_ok && kv_rotated_q4_enabled() && adaptive_softcap_rotated_q4_enabled();
    set_env_var("STRATA_KV_FP8", "1");
    env_ok = env_ok && !kv_rotated_q4_enabled() && !adaptive_softcap_rotated_q4_enabled();
    set_env_var("STRATA_KV_FP8", "0");
    set_env_var("STRATA_KV_ROTATED_Q4", "0");
    env_ok = env_ok && !kv_rotated_q4_enabled() && !adaptive_softcap_rotated_q4_enabled();
    std::printf("Rotated Q4 env toggle (dynamic + FP8 fail-closed): %s\n", env_ok ? "ok" : "FAILED");
    if (!env_ok) rc = 1;

    // 2. Rotated Q4 pack/unpack & direct rotated-domain dot product across head_dim=64, 128, 256
    set_env_var("STRATA_KV_ROTATED_Q4", "1");
    const int dims[3] = {64, 128, 256};
    for (int dim : dims) {
        std::mt19937 rng(42 + dim);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> k(dim), q(dim), k_rec(dim);
        for (int i = 0; i < dim; ++i) {
            k[i] = nd(rng);
            q[i] = nd(rng);
        }
        k[7] = 18.0f;  // Massive outlier channel

        QuantizedKvRotatedQ4 qk;
        bool ok = quantize_rotated_q4(k.data(), dim, 32, qk);
        ok = ok && dequantize_rotated_q4(qk, k_rec.data(), true, true);
        const auto bounds = evaluate_rotated_q4_roundtrip(k.data(), k_rec.data(), dim);

        // Direct rotated-domain dot product check
        std::vector<float> q_rot = q;
        ok = ok && rht_forward_inplace(q_rot.data(), dim, qk.seed);
        float dot_q4 = 0.0f;
        ok = ok && dot_rotated_q4_f32_checked(q_rot.data(), qk, dot_q4, true);
        double dot_ref = 0.0, dot_rec = 0.0, qn2 = 0.0, kn2 = 0.0;
        for (int i = 0; i < dim; ++i) {
            dot_ref += (double) q[i] * (double) k[i];
            dot_rec += (double) q[i] * (double) k_rec[i];
            qn2 += (double) q[i] * (double) q[i];
            kn2 += (double) k[i] * (double) k[i];
        }
        const double norm_prod = std::max(1.0, std::sqrt(qn2) * std::sqrt(kn2));
        const double dot_cos_err = std::fabs((double) dot_q4 - dot_ref) / norm_prod;
        const double dot_alg_err = std::fabs((double) dot_q4 - dot_rec) / norm_prod;

        ok = ok && bounds.within_kld_budget && dot_cos_err < 0.03 && dot_alg_err < 1e-4;
        std::printf("Rotated Q4 dim=%d: nmse=%.5f cos=%.5f kld_ub=%.5f dot_cos_err=%.5f dot_alg_err=%.2e  %s\n",
                    dim, bounds.nmse, bounds.cosine_similarity, bounds.estimated_kld_upper_bound,
                    dot_cos_err, dot_alg_err, ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    // 3. AdaptiveSoftcap rotated Q4 KLD <= 0.006 & Needle 3/3 retrieval check (dim=128)
    {
        constexpr std::size_t seq_len = 256;
        constexpr std::size_t head_dim = 128;
        std::mt19937 rng(2026);
        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<float> keys(seq_len * head_dim), vals(seq_len * head_dim), query(head_dim);
        for (auto& v : keys) v = nd(rng);
        for (auto& v : vals) v = nd(rng);
        for (auto& v : query) v = nd(rng);
        // Inject 3 needles at positions 40, 110, 180
        const std::size_t needles[3] = {40, 110, 180};
        for (std::size_t np : needles) {
            for (std::size_t d = 0; d < head_dim; ++d) {
                keys[np * head_dim + d] = query[d] * 2.5f;
            }
        }
        AdaptiveSoftcapKvPolicy pol;
        pol.physical_sink_tokens = 4;
        pol.recent_window_tokens = 16;
        pol.logit_softcap = 50.0f;
        AdaptiveSoftcapKvHeadBlock blk;
        std::vector<float> k_out, v_out;
        bool ok = (quantize_head_kv_rotated_q4(SoftcapKvLayerKind::FullAttention, keys.data(), vals.data(),
                                               seq_len, head_dim, pol, blk, nullptr, true) == SoftcapQuantStatus::Ok);
        ok = ok && blk.rotated_q4;
        ok = ok && (dequantize_head_kv_rotated_q4(blk, k_out, v_out) == SoftcapQuantStatus::Ok);
        const double kld = compute_attention_kld(query.data(), keys.data(), k_out.data(), seq_len, head_dim, pol.logit_softcap);

        // Verify all 3 needles remain top-3 highest-scoring tokens
        std::vector<std::pair<double, std::size_t>> scored(seq_len);
        for (std::size_t t = 0; t < seq_len; ++t) {
            double dot = 0.0;
            for (std::size_t d = 0; d < head_dim; ++d) dot += (double) query[d] * (double) k_out[t * head_dim + d];
            scored[t] = {dot, t};
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int needles_hit = 0;
        for (int i = 0; i < 3; ++i) {
            for (std::size_t np : needles) {
                if (scored[i].second == np) ++needles_hit;
            }
        }
        ok = ok && (kld <= 0.006) && (needles_hit == 3);
        std::printf("AdaptiveSoftcap Rotated Q4: KLD=%.6f (<=0.006), Needle=%d/3  %s\n",
                    kld, needles_hit, ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    set_env_var("STRATA_KV_ROTATED_Q4", nullptr);
    return rc;
}

int dynamic_kv_demotion_check() {
    using namespace strata::core;
    int rc = 0;

    // 1. Dynamic env toggle verification across all modules
    set_env_var("STRATA_KV_FP8", "0");
    set_env_var("STRATA_HC_Q8", "0");
    set_env_var("STRATA_KV_DYNAMIC_DEMOTION", nullptr);
    bool env_ok = !kv_dynamic_demotion_enabled() &&
                  !paged_kv_dynamic_demotion_enabled() &&
                  !paged_kv_defrag_dynamic_demotion_enabled() &&
                  !kv_host_dma_dynamic_demotion_enabled() &&
                  !shadowkv_dynamic_demotion_enabled() &&
                  !qsa_host_kv_dynamic_demotion_enabled();
    set_env_var("STRATA_KV_DYNAMIC_DEMOTION", "1");
    env_ok = env_ok && kv_dynamic_demotion_enabled() &&
             paged_kv_dynamic_demotion_enabled() &&
             paged_kv_defrag_dynamic_demotion_enabled() &&
             kv_host_dma_dynamic_demotion_enabled() &&
             shadowkv_dynamic_demotion_enabled() &&
             qsa_host_kv_dynamic_demotion_enabled();
    // Verify qsa_host_kv_offload_env_enabled is truly dynamic (not static const cached)
    set_env_var("STRATA_QSA_HOST_KV_OFFLOAD", "0");
    env_ok = env_ok && !qsa_host_kv_offload_env_enabled();
    set_env_var("STRATA_QSA_HOST_KV_OFFLOAD", "1");
    env_ok = env_ok && qsa_host_kv_offload_env_enabled();
    set_env_var("STRATA_QSA_HOST_KV_OFFLOAD", "0");
    env_ok = env_ok && !qsa_host_kv_offload_env_enabled();
    std::printf("Dynamic KV demotion & QSA uncached env toggles: %s\n", env_ok ? "ok" : "FAILED");
    if (!env_ok) rc = 1;

    // 2. DynamicKvHotColdController: sink/needle/local-window pinning + <=15360 MiB + zero-leak
    {
        DynamicKvDemotionConfig cfg;
        cfg.os_profile = Rx7800XtOsProfile::Ubuntu2404Display;
        cfg.base_resident_bytes = 14800ULL * kRx7800XtMiB;  // Leaves 48 MiB KV headroom under 14848 MiB safe ceiling
        cfg.bytes_per_page = 1ULL * kRx7800XtMiB;           // max_hot = 48 pages
        cfg.sink_pages = 4;
        cfg.local_window_pages = 8;
        cfg.needle_score_threshold = 4.0f;
        cfg.hysteresis_steps = 1;
        DynamicKvHotColdController ctrl(cfg);
        ctrl.reset(128, true);

        std::vector<float> scores(128, 0.1f);
        scores[60] = 6.5f;  // Cold needle page to be promoted & pinned!
        scores[90] = 5.2f;  // Cold needle page to be promoted & pinned!
        ctrl.record_attention_scores(scores);
        const auto plan = ctrl.plan_and_commit_step(true);
        const auto& pages = ctrl.pages();
        const bool ok = plan.zero_leak_verified && plan.within_display_cap && plan.zero_ssd_preserved &&
                        pages[0].is_hot && pages[0].pin_kind == DynamicKvPagePinKind::Sink &&
                        pages[60].is_hot && pages[60].pin_kind == DynamicKvPagePinKind::Needle &&
                        pages[90].is_hot && pages[90].pin_kind == DynamicKvPagePinKind::Needle &&
                        pages[127].is_hot && pages[127].pin_kind == DynamicKvPagePinKind::LocalWindow &&
                        plan.hot_pages_after <= ctrl.max_hot_pages_under_cap();
        std::printf("DynamicKvHotColdController (<=15360 MiB, zero-leak): hot=%u cold=%u pinned=%u  %s\n",
                    plan.hot_pages_after, plan.cold_pages_after, plan.pinned_pages, ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    // 3. PagedKvBlockManager: rebalance_hot_cold_for_sequence + zero-leak accounting
    {
        PagedKvBlockConfig pcfg;
        pcfg.block_tokens = 16;
        pcfg.primary_gpu_blocks = 8;
        pcfg.pinned_ram_blocks = 16;
        pcfg.allow_ram_spillover = true;
        PagedKvBlockManager mgr(pcfg);
        bool ok = mgr.valid() && mgr.allocate_sequence(1, 16 * 12) == PagedKvStatus::Ok;
        auto tbl = mgr.get_block_table(1);
        ok = ok && tbl.has_value() && tbl->size() == 12;
        if (ok) {
            // Mark block 9 (currently in PinnedRam) as a high-score needle
            (void)mgr.update_block_attention_score((*tbl)[9], 7.0f, 1);
            uint32_t promoted = 0, demoted = 0;
            ok = ok && (mgr.rebalance_hot_cold_for_sequence(1, 6, 2, 2, 4.0f, promoted, demoted) == PagedKvStatus::Ok);
            ok = ok && mgr.verify_zero_leak_accounting();
            auto tbl2 = mgr.get_block_table(1);
            ok = ok && tbl2.has_value() &&
                 mgr.get_block_meta((*tbl2)[0])->tier == PagedKvTier::PrimaryGpu &&
                 mgr.get_block_meta((*tbl2)[9])->tier == PagedKvTier::PrimaryGpu &&
                 mgr.get_block_meta((*tbl2)[11])->tier == PagedKvTier::PrimaryGpu;
        }
        std::printf("PagedKvBlockManager dynamic hot/cold rebalance + zero-leak: %s\n", ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    // 4. QsaDynamicHotColdBudget + kv_host_dma_should_demote_page
    {
        const auto split = plan_qsa_dynamic_hot_cold_split(2048, 8, 6, 32, 3264, 4ULL * kQsaHostKvMiB);
        const bool dma_ok = !kv_host_dma_should_demote_page(true, true, 0.01f, 0.3f, true) &&
                            kv_host_dma_should_demote_page(true, false, 0.1f, 0.3f, true) &&
                            !kv_host_dma_should_demote_page(false, false, 0.1f, 0.3f, true);
        const bool ok = split.zero_leak_accounting && split.within_display_cap && split.within_mall_pin_cap &&
                        split.cold_host_ram_blocks > 0 && dma_ok;
        std::printf("QSA dynamic hot/cold split & DMA gate: hot=%llu cold=%llu  %s\n",
                    (unsigned long long)(split.pinned_hot_blocks + split.dynamic_hot_blocks),
                    (unsigned long long)split.cold_host_ram_blocks, ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    set_env_var("STRATA_KV_DYNAMIC_DEMOTION", nullptr);
    set_env_var("STRATA_QSA_HOST_KV_OFFLOAD", nullptr);
    return rc;
}

int redteam_regression_check() {
    using namespace strata::core;
    int rc = 0;

    // 1. Rotated Q4 roundtrip & KLD fail-closed on NaN/Inf inputs
    {
        float ref[64] = {};
        float approx[64] = {};
        for (int i = 0; i < 64; ++i) { ref[i] = 0.5f; approx[i] = 0.5f; }
        approx[7] = std::numeric_limits<float>::quiet_NaN();
        const auto b = evaluate_rotated_q4_roundtrip(ref, approx, 64);
        const double kld = compute_attention_kld(ref, ref, approx, 1, 64, 30.0f);
        const bool ok = !b.within_kld_budget && b.cosine_similarity == 0.0 && !std::isfinite(kld);
        std::printf("Red-team NaN/Inf fail-closed (Rotated Q4 + KLD): %s\n", ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    // 2. STRATA_KV_FP8=true / STRATA_ALLOW_SSD_KV_SPILL=1 fail-closed even with env_override="1"
    {
        set_env_var("STRATA_KV_FP8", "true");
        const bool fp8_blocked = !qsa_host_kv_dynamic_demotion_enabled("1");
        set_env_var("STRATA_KV_FP8", "0");
        set_env_var("STRATA_ALLOW_SSD_KV_SPILL", "1");
        const bool ssd_blocked = !qsa_host_kv_dynamic_demotion_enabled("1");
        set_env_var("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
        const auto bad_split = plan_qsa_dynamic_hot_cold_split(64, 4, 2, 8, 0, 4ULL * kQsaHostKvMiB);
        const bool ok = fp8_blocked && ssd_blocked && !bad_split.zero_leak_accounting;
        std::printf("Red-team FP8/0-SSD & zero-bytes split guard: %s\n", ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    // 3. DynamicKvHotColdController +Inf/-Inf score sanitization & cap conservation
    {
        DynamicKvDemotionConfig cfg;
        cfg.base_resident_bytes = 15350ULL * kRx7800XtMiB;
        cfg.bytes_per_page = 1ULL * kRx7800XtMiB;
        cfg.sink_pages = 2;
        cfg.local_window_pages = 2;
        cfg.hysteresis_steps = 1;
        DynamicKvHotColdController ctrl(cfg);
        ctrl.reset(32, true);
        std::vector<float> scores(32, 0.1f);
        scores[5] = std::numeric_limits<float>::infinity();
        scores[6] = -std::numeric_limits<float>::infinity();
        scores[7] = std::numeric_limits<float>::quiet_NaN();
        ctrl.record_attention_scores(scores);
        const auto plan = ctrl.plan_and_commit_step(false);
        bool all_finite = true;
        for (const auto& p : ctrl.pages()) {
            if (!std::isfinite(p.ema_attention_score) || !std::isfinite(p.peak_attention_score)) all_finite = false;
        }
        const bool ok = all_finite && plan.zero_leak_verified && plan.within_display_cap;
        std::printf("Red-team DynamicKvHotColdController Inf/NaN & cap guard: %s\n", ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    // 4. ShadowKV QUEST hot/cold transition O(N) nth_element + NaN safety
    {
        QuestPageIndex idx(64, 4);
        std::vector<float> k(64, 0.25f);
        for (int p = 0; p < 256; ++p) (void)idx.append_key(k.data(), 64);
        ShadowKvSelectorConfig scfg;
        scfg.sink_pages = 2;
        scfg.recent_pages = 4;
        ShadowKvSparseSelector sel(scfg);
        std::vector<float> q(64, 1.0f);
        q[0] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> hot(64, 1);
        const auto tr = plan_shadowkv_hot_cold_transitions(sel, idx, q.data(), 64, hot, 16, 4.0f);
        const bool ok = tr.zero_leak_verified && (tr.hot_count_after <= 16u);
        std::printf("Red-team ShadowKV QUEST NaN-safe transition: %s\n", ok ? "ok" : "FAILED");
        if (!ok) rc = 1;
    }

    return rc;
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    (void) argv;
    int rc = fwht_check();
    rc |= rotated_q4_kv_check();
    rc |= dynamic_kv_demotion_check();
    rc |= redteam_regression_check();
#if defined(STRATA_NATIVE_HADAMARD_HAS_GGML)
    if (!native_experts_available()) { std::fprintf(stderr, "built without native experts\n"); return 1; }
    if (argc >= 5 && std::strcmp(argv[1], "--pack") == 0 && std::strcmp(argv[3], "--gguf") == 0) {
        for (int i = 5; i + 1 < argc || i == 5; i += 2) {
            const int layer = argc > i ? std::atoi(argv[i]) : 0, expert = argc > i + 1 ? std::atoi(argv[i + 1]) : 0;
            rc |= real(argv[2], argv[4], layer, expert);
        }
        return rc;
    }
    if (GGML_TYPE_COUNT <= 146) { std::fprintf(stderr, "this ggml has no trellis types (build with STRATA_GGML_DIR = the agention fork): skipped\n"); return 77; }
    rc |= synthetic(8, 8);
    rc |= synthetic(145, 146);
    rc |= synthetic(144, 144);
#endif
    return rc;
}
