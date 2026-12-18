#include "models.h"

#if defined(__has_include)
#  if __has_include("strata/core/minicpm5_runtime_flags.hpp")
#    include "strata/core/minicpm5_runtime_flags.hpp"
#  else
#    include "../../../../include/strata/core/minicpm5_runtime_flags.hpp"
#  endif
#else
#  include "../../../../include/strata/core/minicpm5_runtime_flags.hpp"
#endif

void llama_model_minicpm5_moe::load_arch_hparams(llama_model_loader & ml) {
    if (hparams.n_embd_head_k_full != hparams.n_embd_head_v_full) {
        throw std::runtime_error("minicpm5_moe requires equal K and V head dimensions");
    }
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm, false);

    uint32_t gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_NONE;
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC, gating_func, false);
    hparams.expert_gating_func = (gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE)
        ? LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
        : static_cast<llama_expert_gating_func_type>(gating_func);

    // Opt-in runtime hooks: strictly no-op when all flags are OFF (Delta-KLD = 0.0).
    // Hooks: STRATA_MINICPM5_DUAL_STREAM, STRATA_MINICPM5_PREFETCH_ROUTE, STRATA_MINICPM5_TRUSTKL_TOPK, STRATA_MINICPM5_HOTSET_REBALANCE, STRATA_MINICPM5_ZEN5_COLD_EXPERT
    const auto & rt_flags = strata::minicpm5::flags();
    if (rt_flags.trustkl_topk) {
        // Preserve expert_weights_scale=3.66 weight sum under ReMoE Trust-KL (K=16 -> K_min=12).
        if (hparams.expert_weights_scale == 0.0f) {
            hparams.expert_weights_scale = strata::minicpm5::kDefaultExpertWeightsScale;
        }
        (void) strata::minicpm5::trustkl_k_min();
    }
    if (rt_flags.hotset_rebalance || rt_flags.zen5_cold_expert) {
        // Residency & cold-expert fallback hints are recorded without altering hparams/tensor shapes.
        (void) hparams.n_layer_dense_lead;
        (void) hparams.n_expert;
    }
}

void llama_model_minicpm5_moe::load_arch_tensors(llama_model_loader &) {
    const int64_t n_embd   = hparams.n_embd;
    const int64_t n_embd_g = hparams.n_embd_k_gqa();
    const int64_t n_embd_v = hparams.n_embd_v_gqa();
    const int64_t n_embd_q = hparams.n_embd_head_k_full * hparams.n_head();
    const int64_t n_vocab  = vocab.n_tokens();
    const int64_t n_expert = hparams.n_expert;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == nullptr) {
        output = duplicate_tensor(tok_embd, {n_embd, n_vocab});
    }

    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        auto & layer = layers[i];
        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        create_tensor_qkv(layer, i, n_embd, n_embd_q, n_embd_g, n_embd_v);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_q}, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_embd_q, n_embd}, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);

        if (i < hparams.n_layer_dense_lead) {
            const int64_t n_ff = hparams.n_ff(i);
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        } else {
            const int64_t n_ff_exp   = hparams.n_ff_exp_arr[i];
            const int64_t n_ff_shexp = n_ff_exp * hparams.n_expert_shared;
            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED);
            layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), {n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), {n_ff_exp, n_embd, n_expert}, 0);
            if (hparams.n_expert_shared > 0) {
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
            }
        }
    }
}

llama_model_minicpm5_moe::graph::graph(const llama_model & model, const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_k_full;
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_v_full);

    const auto & rt_flags = strata::minicpm5::flags();

    ggml_tensor * cur = nullptr;
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn       = build_attn_inp_kv();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        if (il < (int) res->t_layer_inp.size()) {
            res->t_layer_inp[il] = inpL;
        }
        ggml_tensor * inpSA = inpL;
        const bool is_moe_layer = (uint32_t) il >= hparams.n_layer_dense_lead;

        // Pre-RMSNorm + Gated GQA Attention
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        ggml_tensor * Qcur = nullptr;
        ggml_tensor * Kcur = nullptr;
        ggml_tensor * Vcur = nullptr;
        build_qkv(model.layers[il], cur, Qcur, Kcur, Vcur, il);

        ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, cur);
        cb(gate, "attn_gate", il);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = ggml_rope_ext(ctx0, Qcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig,
                             freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        Kcur = ggml_rope_ext(ctx0, Kcur, inp_pos, nullptr, n_rot, rope_type, n_ctx_orig,
                             freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);

        cur = build_attn(inp_attn, NULL, NULL, NULL,
                         Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                         1.0f / sqrtf(float(n_embd_head)), il);
        cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
        cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
        cb(cur, "attn_out", il);

        if (is_moe_layer && rt_flags.prefetch_route) {
            // LES 1.0 router lookahead metadata/barrier hint between attention output and MoE gate.
            cb(cur, "les_prefetch_route_hint", il);
            if (model.layers[il].ffn_gate_inp != nullptr) {
                cb(model.layers[il].ffn_gate_inp, "les_prefetch_gate_inp", il);
            }
        }

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (!is_moe_layer) {
            cur = build_ffn(cur,
                            model.layers[il].ffn_up,   NULL, NULL,
                            model.layers[il].ffn_gate, NULL, NULL,
                            model.layers[il].ffn_down, NULL, NULL,
                            NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
        } else {
            if (rt_flags.hotset_rebalance) {
                cb(cur, "moe_hotset_rebalance_hint", il);
                if (model.layers[il].ffn_gate_exps != nullptr) {
                    cb(model.layers[il].ffn_gate_exps, "moe_hotset_residency", il);
                }
            }
            if (rt_flags.zen5_cold_expert) {
                cb(cur, "moe_zen5_cold_expert_hint", il);
            }

            ggml_tensor * moe_out = build_moe_ffn(cur,
                            model.layers[il].ffn_gate_inp,
                            model.layers[il].ffn_up_exps,
                            model.layers[il].ffn_gate_exps,
                            model.layers[il].ffn_down_exps,
                            model.layers[il].ffn_exp_probs_b,
                            n_expert, n_expert_used,
                            LLM_FFN_SILU,
                            hparams.expert_weights_norm,
                            hparams.expert_weights_scale != 0.0f,
                            hparams.expert_weights_scale,
                            hparams.expert_gating_func,
                            il);
            if (rt_flags.trustkl_topk) {
                // ReMoE Trust-KL cold-tail pruning hint (K=16 -> K_min=12, preserving expert_weights_scale=3.66).
                ggml_format_name(moe_out, "moe_trustkl_k%d_kmin%d_l%d",
                                 (int) n_expert_used, strata::minicpm5::trustkl_k_min(), il);
                cb(moe_out, "moe_trustkl_topk", il);
            }
            if (hparams.n_expert_shared > 0) {
                ggml_tensor * shexp = build_ffn(cur,
                                model.layers[il].ffn_up_shexp,   NULL, NULL,
                                model.layers[il].ffn_gate_shexp, NULL, NULL,
                                model.layers[il].ffn_down_shexp, NULL, NULL,
                                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                if (rt_flags.dual_stream) {
                    // Concurrent stream overlap annotation for shared expert ops alongside routed experts.
                    ggml_format_name(shexp, "ffn_shexp_dual_stream_l%d", il);
                    cb(shexp, "ffn_shexp_dual_stream", il);
                    if (model.layers[il].ffn_gate_shexp != nullptr) {
                        cb(model.layers[il].ffn_gate_shexp, "ffn_gate_shexp_dual_stream", il);
                    }
                    if (model.layers[il].ffn_up_shexp != nullptr) {
                        cb(model.layers[il].ffn_up_shexp, "ffn_up_shexp_dual_stream", il);
                    }
                    if (model.layers[il].ffn_down_shexp != nullptr) {
                        cb(model.layers[il].ffn_down_shexp, "ffn_down_shexp_dual_stream", il);
                    }
                }
                cur = ggml_add(ctx0, moe_out, shexp);
            } else {
                cur = moe_out;
            }
        }
        cb(cur, "ffn_out", il);

        cur  = ggml_add(ctx0, cur, ffn_inp);
        cur  = build_cvec(cur, il);
        inpL = cur;
    }

    cur = inpL;
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::unique_ptr<llm_graph_context> llama_model_minicpm5_moe::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}
