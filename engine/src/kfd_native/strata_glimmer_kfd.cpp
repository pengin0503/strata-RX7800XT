#include "kfd_driver.hpp"
#include "kfd_df2_speculative.hpp"
#include "kfd_hsaco_registry.hpp"
#include "pm4_ib_engine.hpp"
#include "vram_allocator.hpp"

#include "glimmer_config.hpp"
#include "glimmer_cpu_embd_lookup.hpp"
#include "glimmer_tokenizer.hpp"
#include "glimmer_weight_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::kfd;
using namespace strata::glimmer;

// Exact COv5 kernarg structs verified against glimmer_e2e_gfx1101.hsaco & glimmer_dflash2_gfx1101.hsaco
struct alignas(8) EmbdIq3sBatchedArgs {
    uint64_t d_tok_embd;
    uint64_t d_tokens;
    int32_t  single_tok;
    int32_t  pad0;
    uint64_t d_out_f32;
    int32_t  M;
    int32_t  H;
    int32_t  apply_embd_norm;
    float    eps;
};
static_assert(sizeof(EmbdIq3sBatchedArgs) == 48);

struct alignas(8) RmsNormArgs {
    uint64_t d_in;
    uint64_t d_w;
    uint64_t d_out;
    int32_t  H;
    float    eps;
};

struct alignas(8) F32ToF16Args {
    uint64_t d_in;
    uint64_t d_out;
    int32_t  N;
};

struct alignas(8) PostNormResNextNormF16Args {
    uint64_t d_res;
    uint64_t d_sub;
    uint64_t d_w_post;
    uint64_t d_w_next;
    uint64_t d_norm_f32;
    uint64_t d_norm_f16;
    int32_t  H;
    float    eps_post;
    float    eps_next;
};

struct alignas(8) PostNormResNextNormF16I8Args {
    uint64_t d_res;
    uint64_t d_sub;
    uint64_t d_w_post;
    uint64_t d_w_next;
    uint64_t d_norm_f32;
    uint64_t d_norm_f16;
    uint64_t d_norm_q8;
    uint64_t d_norm_scale;
    int32_t  M;
    int32_t  H;
    float    eps_post;
    float    eps_next;
};
static_assert(sizeof(PostNormResNextNormF16I8Args) == 80);

struct alignas(8) QuantizeF16ToI8Args {
    uint64_t d_x_f16;
    uint64_t d_q;
    uint64_t d_scale;
    int32_t  M;
    int32_t  K;
};
static_assert(sizeof(QuantizeF16ToI8Args) == 32);

struct alignas(8) GemvTile16Iq3I8Args {
    uint64_t W0;
    uint64_t W1;
    uint64_t Xq;
    uint64_t Xs;
    uint64_t Y0;
    uint64_t Y1;
    int32_t  N;
    int32_t  K;
};
static_assert(sizeof(GemvTile16Iq3I8Args) == 56);

struct alignas(8) GemvTile16Iq3I8FusedGuArgs {
    uint64_t W_gate;
    uint64_t W_up;
    uint64_t Xq;
    uint64_t Xs;
    uint64_t out_f32;
    uint64_t out_f16;
    uint64_t out_q8;
    uint64_t out_scale;
    int32_t  N;
    int32_t  K;
};
static_assert(sizeof(GemvTile16Iq3I8FusedGuArgs) == 72);

struct alignas(8) RmsNormBatchedF16I8Args {
    uint64_t d_in;
    uint64_t d_w;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    int32_t  M;
    int32_t  H;
    float    eps;
};

struct alignas(8) WmmaIq3xxsI8Args {
    uint64_t d_w;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_grid;
    uint64_t d_y;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) WmmaIq3xxsI8PairArgs {
    uint64_t d_w0;
    uint64_t d_w1;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_grid;
    uint64_t d_y0;
    uint64_t d_y1;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) WmmaIq3xxsI8FusedGuArgs {
    uint64_t d_wg;
    uint64_t d_wu;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_grid;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) WmmaIq3sI8Args {
    uint64_t d_w;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_y;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) WmmaIq3sI8FusedGuArgs {
    uint64_t d_wg;
    uint64_t d_wu;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) RmsNormBatchedF16Args {
    uint64_t d_in;
    uint64_t d_w;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  H;
    float    eps;
};
static_assert(sizeof(RmsNormBatchedF16Args) == 40);

struct alignas(8) SiluMulBatchedF16Args {
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  total_elems;
};

struct alignas(8) Df2PackTapF16Args {
    uint64_t d_layer_inp;
    uint64_t d_taps_f16;
    int32_t  tap_slot;
    int32_t  M;
    int32_t  H;
};

struct alignas(8) QkNormRopeKvStoreBatchedArgs {
    uint64_t d_q;
    uint64_t d_k;
    uint64_t d_v;
    uint64_t d_q_norm;
    uint64_t d_k_norm;
    uint64_t d_k_cache;
    uint64_t d_v_cache;
    int32_t  start_pos;
    int32_t  n_q_heads;
    int32_t  n_kv_heads;
    int32_t  kv_cap;
    int32_t  apply_rope;
    int32_t  is_neox;
    float    neg_log2_theta_div64;
    float    eps;
    uint64_t d_pos_ptr;
    uint64_t d_k_part;
    uint64_t d_v_part;
    int32_t  part_stride;
};

struct alignas(8) GemmWmmaQ4kArgs {
    uint64_t d_w;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
    float    output_mult;
    float    softcap;
};

struct alignas(8) SiluMulArgs {
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_out;
    int32_t  N;
};

struct alignas(8) QkNormRopeKvStoreIndirectArgs {
    uint64_t d_q;
    uint64_t d_k;
    uint64_t d_v;
    uint64_t d_q_norm;
    uint64_t d_k_norm;
    uint64_t d_k_cache;
    uint64_t d_v_cache;
    uint64_t d_state;
    int32_t  is_swa;
    int32_t  swa_cap;
    float    neg_log2_theta_div64;
    float    eps;
};
static_assert(sizeof(QkNormRopeKvStoreIndirectArgs) == 80);

struct alignas(8) Gqa16SwaVerifyVec4Args {
    uint64_t d_q;
    uint64_t d_gate;
    uint64_t d_k_cache;
    uint64_t d_v_cache;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  start_pos;
    int32_t  is_swa;
    int32_t  swa_window;
    int32_t  kv_cap;
    uint64_t d_pos_ptr;
};
static_assert(sizeof(Gqa16SwaVerifyVec4Args) == 72);

struct alignas(8) GqaAttnCausalGatedBatchedArgs {
    uint64_t d_q;
    uint64_t d_gate;
    uint64_t d_k_cache;
    uint64_t d_v_cache;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  start_pos;
    int32_t  is_swa;
    int32_t  swa_window;
    int32_t  kv_cap;
    uint64_t d_pos_ptr;
    uint64_t d_out_q8;
    uint64_t d_out_q8_scale;
};
static_assert(sizeof(GqaAttnCausalGatedBatchedArgs) == 88);

struct alignas(8) Gqa16AttnGatedIndirectArgs {
    uint64_t d_q;
    uint64_t d_gate;
    uint64_t d_k_cache;
    uint64_t d_v_cache;
    uint64_t d_out;
    uint64_t d_state;
    int32_t  is_swa;
    int32_t  swa_window;
    int32_t  swa_cap;
};

struct alignas(8) RepackTile16Args {
    uint64_t d_src;
    uint64_t d_dst;
    int32_t  N;
    int32_t  nb;
};
static_assert(sizeof(RepackTile16Args) == 24);

struct alignas(8) KvPairSplitk1WaveArgs {
    uint64_t d_wk;
    uint64_t d_wv;
    uint64_t d_x_f16;
    uint64_t d_yk_part;
    uint64_t d_yv_part;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};
static_assert(sizeof(KvPairSplitk1WaveArgs) == 56);

struct alignas(8) GemmWmmaTile16Args {
    uint64_t d_w;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) GemvTile16KQuantArgs {
    uint64_t d_w;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  N;
    int32_t  K;
    float    output_mult;
    float    softcap;
};
static_assert(sizeof(GemvTile16KQuantArgs) == 40);

struct alignas(8) LmHeadQ6kArgmaxArgs {
    uint64_t d_w_q6k_rep16;
    uint64_t d_x_f16;
    uint64_t d_part_val;
    uint64_t d_part_idx;
    int32_t  M;
    int32_t  V;
    int32_t  K;
    int32_t  num_tiles;
    float    output_mult;
};

struct alignas(8) ReduceLmHeadArgmaxArgs {
    uint64_t d_part_val;
    uint64_t d_part_idx;
    int32_t  num_tiles;
    int32_t  pad0;
    uint64_t d_out_ids;
};
static_assert(sizeof(ReduceLmHeadArgmaxArgs) == 32);

struct LayerVram {
    KfdBuffer slab{};
    uint64_t attn_norm{0}, post_attn_norm{0}, ffn_norm{0}, post_ffw_norm{0};
    uint64_t attn_q_norm{0}, attn_k_norm{0};
    uint64_t w_q{0}, w_k{0}, w_v{0}, w_gate{0}, w_o{0};
    uint64_t w_ffn_gate{0}, w_ffn_up{0}, w_ffn_down{0};
    uint32_t qt_q{0}, qt_k{0}, qt_v{0}, qt_gate{0}, qt_o{0};
    uint32_t qt_ffn_gate{0}, qt_ffn_up{0}, qt_ffn_down{0};
    uint64_t sz_q{0}, sz_k{0}, sz_v{0}, sz_gate{0}, sz_o{0};
    uint64_t sz_ffn_gate{0}, sz_ffn_up{0}, sz_ffn_down{0};
    uint64_t k_cache{0}, v_cache{0};
};

} // namespace

int main(int argc, char** argv) {
    std::string model_path = "/home/pengin0503/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf";
    std::string df2_path   = "/home/pengin0503/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    std::string hsaco_dir  = "build-kfd-native-hsaco/hsaco";
    std::string prompt     = "Explain the RDNA3 Wave32 architecture in 3 bullet points.";
    bool dflash2_on        = false;
    int df2_shortlist      = 65536; // FR-Spec BPE prefix shortlist (0 = full 202K; 65536 = -1.93ms/r, 0 acc drop)
    int max_tokens         = 64;
    int ctx_len            = 4096;

    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--dflash2" && i + 1 < argc) {
            dflash2_on = (std::string_view(argv[++i]) == "on");
        } else if (a == "--dflash2-model" && i + 1 < argc) {
            df2_path = argv[++i];
            dflash2_on = true;
        } else if (a == "--df2-shortlist" && i + 1 < argc) {
            df2_shortlist = std::atoi(argv[++i]);
        }
        if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--hsaco-dir" && i + 1 < argc) hsaco_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx_len = std::stoi(argv[++i]);
    }

    auto t_start = std::chrono::steady_clock::now();

    // 1. Open RX 7800 XT directly via /dev/kfd (0 HIP, 0 ROCr)
    auto drv_res = KfdDriver::open(abi::kVramCapHeadlessMiB << 20);
    if (!drv_res) {
        std::cerr << "[FAIL] KfdDriver::open: " << drv_res.error().message << "\n";
        return 1;
    }
    auto& drv = **drv_res;

    // 2. Load offline gfx1101 .hsaco ELFs
    HsacoRegistry reg;
    auto n_e2e = reg.load_file(drv, hsaco_dir + "/glimmer_e2e_gfx1101.gfx1101.hsaco");
    auto n_df2 = reg.load_file(drv, hsaco_dir + "/glimmer_dflash2_gfx1101.gfx1101.hsaco");
    if (!n_e2e || !n_df2) {
        std::cerr << "[FAIL] Failed to load offline .hsaco files from " << hsaco_dir << "\n";
        return 1;
    }

    // Resolve all required production Glimmer kernels (all verified 0-scratch & Wave32)
    const auto* k_embd_iq3s  = reg.find("24embd_iq3s_batched_kernel");
    const auto* k_rmsnorm    = reg.find("14rmsnorm_kernelEPKfS4_Pfif.kd");
    const auto* k_f32_to_f16 = reg.find("17f32_to_f16_kernelEPKfPti.kd");
    const auto* k_post_f16   = reg.find("34post_norm_res_next_norm_f16_kernel");
    const auto* k_silu       = reg.find("15silu_mul_kernelEPKfS4_Pfi.kd");
    const auto* k_qknorm     = reg.find("35qknorm_rope_kvstore_indirect_kernel");
    const auto* k_gqa16      = reg.find("32gqa16_attn_gated_indirect_kernel");
    const auto* k_gqa_fused  = reg.find("36gqa_attn_causal_gated_batched_kernel");
    const auto* k_gqa_vec4   = reg.find("28gqa16_swa_verify_vec4_kernel");

    const auto* k_rep_iq3xxs = reg.find("31repack_iq3xxs_tile16_soa_kernel");
    const auto* k_rep_q4k    = reg.find("28repack_q4k_tile16_soa_kernel");
    const auto* k_rep_iq3s   = reg.find("29repack_iq3s_tile16_soa_kernel");
    const auto* k_rep_q5k    = reg.find("28repack_q5k_tile16_soa_kernel");
    const auto* k_rep_q6k    = reg.find("28repack_q6k_tile16_soa_kernel");

    const auto* k_post_f16_i8 = reg.find("55post_norm_res_next_norm_batched_f16_i8_vec4_1024_kernel");
    const auto* k_quant_i8    = reg.find("40glimmer_quantize_f16_to_i8_packed_kernel");
    const auto* k_gemv_xxs    = reg.find("33glimmer_gemv_tile16_iq3_i8_kernelILb1ELb0E");
    const auto* k_gemv_xxs_p  = reg.find("33glimmer_gemv_tile16_iq3_i8_kernelILb1ELb1E");
    const auto* k_gemv_iq3s   = reg.find("33glimmer_gemv_tile16_iq3_i8_kernelILb0ELb0E");
    const auto* k_gu_xxs_xxs  = reg.find("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb1ELb1E");
    const auto* k_gu_xxs_iq3s = reg.find("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb1ELb0E");
    const auto* k_gu_iq3s_iq3s= reg.find("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb0ELb0E");
    const auto* k_init_grid   = reg.find("27init_iq3_signed_grid_kernelEv.kd");
    const auto* k_rms_b_f16   = reg.find("26rmsnorm_batched_f16_kernelEPKfS4_PfPtif.kd");
    const auto* k_rms_b_i8    = reg.find("34rmsnorm_batched_f16_i8_vec4_kernelEPKfS4_PfPtPaS5_iif.kd");
    const auto* k_wmma_xxs_i8 = reg.find("29glimmer_wmma_iq3xxs_i8_kernelILb1EEEv");
    const auto* k_wmma_xxs_p  = reg.find("34glimmer_wmma_iq3xxs_i8_pair_kernelILb1EEEv");
    const auto* k_wmma_gu_xx  = reg.find("43glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernelILb1EEEv");
    const auto* k_wmma_iq3s_i8= reg.find("27glimmer_wmma_iq3s_i8_kernelEPKhPKaPKfPfiii.kd");
    const auto* k_wmma_gu_xs  = reg.find("41glimmer_wmma_iq3s_i8_fused_gu_silu_kernelILb1EEEv");
    const auto* k_wmma_gu_ss  = reg.find("41glimmer_wmma_iq3s_i8_fused_gu_silu_kernelILb0EEEv");
    const auto* k_silu_b_f16  = reg.find("27silu_mul_batched_f16_kernelEPKfS4_PfPti.kd");
    const auto* k_pack_tap    = reg.find("23df2_pack_tap_f16_kernelEPKfPtiii.kd");
    const auto* k_qk_batched  = reg.find("34qknorm_rope_kvstore_batched_kernelEPfS3_PKfS5_S5_PtS6_iiiiiiffPKiS5_S5_i.kd");
    const auto* k_wmma_q4k    = reg.find("20gemm_wmma_q4k_kernelILi1ELb1ELb0ELb1ELi128E");
    const auto* k_wmma_q5k    = reg.find("31gemm_wmma_q5k_tile16_f16_kernelILi1E");
    const auto* k_gemv_q4k   = reg.find("37glimmer_gemv_tile16_kquant_f16_kernelILi12E");
    const auto* k_gemv_q5k   = reg.find("37glimmer_gemv_tile16_kquant_f16_kernelILi13E");
    const auto* k_wmma_q6k   = reg.find("31gemm_wmma_q6k_tile16_f16_kernelILi1E");
    const auto* k_wmma_iq3s  = reg.find("32gemm_wmma_iq3s_tile16_f16_kernelILi1E");
    const auto* k_wmma_iq3xx = reg.find("23gemm_wmma_iq3xxs_kernelILi1ELi1ELb1ELb0ELb1ELb0ELb0ELb0E");
    const auto* k_kv_12_13   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi12ELi13EEEv");
    const auto* k_kv_12_14   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi12ELi14EEEv");
    const auto* k_kv_13_13   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi13ELi13EEEv");
    const auto* k_kv_13_14   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi13ELi14EEEv");
    const auto* k_lm_q6k     = reg.find("34gemm_wmma_q6k_lmhead_argmax_kernelILi2E");
    const auto* k_lm_q6k_4   = reg.find("34gemm_wmma_q6k_lmhead_argmax_kernelILi4E");
    const auto* k_lm_red     = reg.find("33reduce_lmhead_argmax_tiles_kernel");

    if (!k_embd_iq3s || !k_rmsnorm || !k_f32_to_f16 || !k_post_f16 || !k_silu || !k_qknorm || !k_gqa16 || !k_gqa_fused || !k_gqa_vec4 ||
        !k_rep_iq3xxs || !k_rep_q4k || !k_rep_iq3s || !k_rep_q5k || !k_rep_q6k ||
        !k_post_f16_i8 || !k_quant_i8 || !k_gemv_xxs || !k_gemv_xxs_p || !k_gemv_iq3s ||
        !k_gu_xxs_xxs || !k_gu_xxs_iq3s || !k_gu_iq3s_iq3s ||
        !k_init_grid || !k_rms_b_f16 || !k_rms_b_i8 || !k_wmma_xxs_i8 || !k_wmma_xxs_p || !k_wmma_gu_xx ||
        !k_wmma_iq3s_i8 || !k_wmma_gu_xs || !k_wmma_gu_ss ||
        !k_silu_b_f16 || !k_pack_tap || !k_qk_batched || !k_wmma_q4k || !k_wmma_q5k ||
        !k_gemv_q4k || !k_gemv_q5k || !k_wmma_q6k || !k_wmma_iq3s || !k_wmma_iq3xx ||
        !k_kv_12_13 || !k_kv_12_14 || !k_kv_13_13 || !k_kv_13_14 ||
        !k_lm_q6k || !k_lm_q6k_4 || !k_lm_red) {
        std::cerr << "[FAIL] Missing one or more required .hsaco kernel symbols\n";
        return 1;
    }
    for (const auto* rk : {k_rmsnorm, k_f32_to_f16, k_post_f16, k_silu, k_qknorm, k_gqa16,
                           k_gemv_q4k, k_gemv_q5k, k_wmma_q6k, k_wmma_iq3s, k_wmma_iq3xx,
                           k_lm_q6k, k_lm_red}) {
        if ((rk->kernel_code_properties & 0xFu) != 0x8u || rk->kernarg_preload != 0u) {
            std::cerr << "[WARN] Special SGPR props=0x" << std::hex << rk->kernel_code_properties
                      << " preload=0x" << rk->kernarg_preload << std::dec
                      << " sym=" << rk->symbol << "\n";
        }
    }

    // 3. Memory-map GGUF & load tokenizer (pure C++, 0 HIP)
    std::string err;
    loader::MappedGgufFile mapped;
    if (!mapped.open(model_path, true, &err)) {
        std::cerr << "[FAIL] MappedGgufFile::open: " << err << "\n";
        return 1;
    }
    loader::GlimmerModelWeightMap wmap;
    if (!wmap.load_from_mapped(std::move(mapped), loader::ArtifactKind::kTargetModel, err)) {
        std::cerr << "[FAIL] load_from_mapped: " << err << "\n";
        return 1;
    }

    tokenizer::GlimmerBpeTokenizer tok;
    tokenizer::TokenizerLimits tlim{};
    tlim.max_vocab_size = 512000u;
    tlim.max_merges     = 1048576u;
    if (!tok.load_from_gguf_file(model_path, tlim, &err)) {
        std::cerr << "[FAIL] tokenizer load: " << err << "\n";
        return 1;
    }

    const int32_t H = static_cast<int32_t>(GlimmerConfig::kHiddenSize);
    const int32_t Q = static_cast<int32_t>(GlimmerConfig::kNumQHeads * GlimmerConfig::kHeadDim);
    const int32_t KV = static_cast<int32_t>(GlimmerConfig::kNumKvHeads * GlimmerConfig::kHeadDim);
    const int32_t I = static_cast<int32_t>(GlimmerConfig::kIntermediateSize);
    const auto* embd_tv = wmap.find("token_embd.weight");
    if (!embd_tv) {
        std::cerr << "[FAIL] token_embd.weight not found\n";
        return 1;
    }
    const int32_t V = static_cast<int32_t>(embd_tv->dims.size() >= 2 ? embd_tv->dims[1] : GlimmerConfig::kVocabSize);
    const uint32_t L = GlimmerConfig::kNumLayers;
    const float eps_pre  = GlimmerConfig::kPreNormEps;
    const float eps_post = GlimmerConfig::kPostNormEps;
    const float out_mult = GlimmerConfig::kOutputMultiplier;
    const int32_t swa_ar = static_cast<int32_t>(GlimmerConfig::kSwaWindow);
    const float neg_log2_theta_div64 = -std::log2(GlimmerConfig::kRopeThetaLocal) * (1.0f / 64.0f);

    // Upload token_embd.weight (IQ3_S, ~551 MiB) directly to GPU VRAM for 0-CPU-copy token lookup!
    auto tok_embd_buf = drv.alloc_buffer(MemoryDomain::VramData, embd_tv->byte_size, true);
    if (!tok_embd_buf) {
        std::cerr << "[FAIL] token_embd VRAM alloc failed\n";
        return 1;
    }
    std::memcpy(tok_embd_buf->host_ptr, embd_tv->host_ptr, embd_tv->byte_size);

    // 4. Upload all 52 layers + output_norm + output.weight directly to RX 7800 XT VRAM via ReBAR
    std::vector<LayerVram> layers(L);
    uint64_t total_weight_bytes = tok_embd_buf->size;
    uint64_t max_repack_bytes = 0;

    auto require_tv = [&](const std::string& name) -> const loader::LoadedTensorView* {
        const auto* tv = wmap.find(name);
        if (!tv) std::cerr << "[FAIL] Missing tensor: " << name << "\n";
        return tv;
    };

    for (uint32_t l = 0; l < L; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const auto* t_an  = require_tv(p + "attn_norm.weight");
        const auto* t_pan = require_tv(p + "post_attention_norm.weight");
        const auto* t_fn  = require_tv(p + "ffn_norm.weight");
        const auto* t_pfn = require_tv(p + "post_ffw_norm.weight");
        const auto* t_qn  = require_tv(p + "attn_q_norm.weight");
        const auto* t_kn  = require_tv(p + "attn_k_norm.weight");
        const auto* t_q   = require_tv(p + "attn_q.weight");
        const auto* t_k   = require_tv(p + "attn_k.weight");
        const auto* t_v   = require_tv(p + "attn_v.weight");
        const auto* t_g   = require_tv(p + "attn_gate.weight");
        const auto* t_o   = require_tv(p + "attn_output.weight");
        const auto* t_fg  = require_tv(p + "ffn_gate.weight");
        const auto* t_fu  = require_tv(p + "ffn_up.weight");
        const auto* t_fd  = require_tv(p + "ffn_down.weight");
        if (!t_an || !t_pan || !t_fn || !t_pfn || !t_qn || !t_kn ||
            !t_q || !t_k || !t_v || !t_g || !t_o || !t_fg || !t_fu || !t_fd) return 1;

        uint64_t off = 0;
        auto place = [&](const loader::LoadedTensorView* tv) {
            off = abi::align_up(off, 256ull);
            const uint64_t pos = off;
            off += tv->byte_size;
            return pos;
        };
        const uint64_t o_an = place(t_an), o_pan = place(t_pan), o_fn = place(t_fn), o_pfn = place(t_pfn);
        const uint64_t o_qn = place(t_qn), o_kn = place(t_kn);
        const uint64_t o_q = place(t_q), o_k = place(t_k), o_v = place(t_v), o_g = place(t_g), o_o = place(t_o);
        const uint64_t o_fg = place(t_fg), o_fu = place(t_fu), o_fd = place(t_fd);

        auto slab = drv.alloc_buffer(MemoryDomain::VramData, off, /*cpu_map=*/true);
        if (!slab) {
            std::cerr << "[FAIL] VRAM alloc failed at layer " << l << ": " << slab.error().message << "\n";
            return 1;
        }
        auto* base = static_cast<uint8_t*>(slab->host_ptr);
        auto copy_t = [&](uint64_t o, const loader::LoadedTensorView* tv) {
            std::memcpy(base + o, tv->host_ptr, tv->byte_size);
        };
        copy_t(o_an, t_an); copy_t(o_pan, t_pan); copy_t(o_fn, t_fn); copy_t(o_pfn, t_pfn);
        copy_t(o_qn, t_qn); copy_t(o_kn, t_kn);
        copy_t(o_q, t_q); copy_t(o_k, t_k); copy_t(o_v, t_v); copy_t(o_g, t_g); copy_t(o_o, t_o);
        copy_t(o_fg, t_fg); copy_t(o_fu, t_fu); copy_t(o_fd, t_fd);

        auto& lv = layers[l];
        lv.slab           = *slab;
        lv.attn_norm      = slab->gpu_va + o_an;
        lv.post_attn_norm = slab->gpu_va + o_pan;
        lv.ffn_norm       = slab->gpu_va + o_fn;
        lv.post_ffw_norm  = slab->gpu_va + o_pfn;
        lv.attn_q_norm    = slab->gpu_va + o_qn;
        lv.attn_k_norm    = slab->gpu_va + o_kn;
        lv.w_q = slab->gpu_va + o_q;   lv.qt_q = static_cast<uint32_t>(t_q->ggml_type);   lv.sz_q = t_q->byte_size;
        lv.w_k = slab->gpu_va + o_k;   lv.qt_k = static_cast<uint32_t>(t_k->ggml_type);   lv.sz_k = t_k->byte_size;
        lv.w_v = slab->gpu_va + o_v;   lv.qt_v = static_cast<uint32_t>(t_v->ggml_type);   lv.sz_v = t_v->byte_size;
        lv.w_gate = slab->gpu_va + o_g; lv.qt_gate = static_cast<uint32_t>(t_g->ggml_type); lv.sz_gate = t_g->byte_size;
        lv.w_o = slab->gpu_va + o_o;   lv.qt_o = static_cast<uint32_t>(t_o->ggml_type);   lv.sz_o = t_o->byte_size;
        lv.w_ffn_gate = slab->gpu_va + o_fg; lv.qt_ffn_gate = static_cast<uint32_t>(t_fg->ggml_type); lv.sz_ffn_gate = t_fg->byte_size;
        lv.w_ffn_up   = slab->gpu_va + o_fu; lv.qt_ffn_up   = static_cast<uint32_t>(t_fu->ggml_type); lv.sz_ffn_up   = t_fu->byte_size;
        lv.w_ffn_down = slab->gpu_va + o_fd; lv.qt_ffn_down = static_cast<uint32_t>(t_fd->ggml_type); lv.sz_ffn_down = t_fd->byte_size;

        max_repack_bytes = std::max({max_repack_bytes, lv.sz_q, lv.sz_k, lv.sz_v, lv.sz_gate,
                                     lv.sz_o, lv.sz_ffn_gate, lv.sz_ffn_up, lv.sz_ffn_down});
        total_weight_bytes += slab->size;
    }

    const auto* t_out_norm = require_tv("output_norm.weight");
    const auto* t_out_w    = require_tv("output.weight");
    if (!t_out_norm || !t_out_w) return 1;
    auto out_norm_buf = drv.alloc_buffer(MemoryDomain::VramData, t_out_norm->byte_size, true);
    auto out_w_buf    = drv.alloc_buffer(MemoryDomain::VramData, t_out_w->byte_size, true);
    if (!out_norm_buf || !out_w_buf) {
        std::cerr << "[FAIL] Output head VRAM alloc failed\n";
        return 1;
    }
    std::memcpy(out_norm_buf->host_ptr, t_out_norm->host_ptr, t_out_norm->byte_size);
    std::memcpy(out_w_buf->host_ptr, t_out_w->host_ptr, t_out_w->byte_size);
    max_repack_bytes = std::max(max_repack_bytes, t_out_w->byte_size);
    total_weight_bytes += out_norm_buf->size + out_w_buf->size;

    // 5. Allocate KV caches (FP16 for both SWA [ar=2048] and Global [ctx_len])
    const uint64_t swa_kv_bytes  = static_cast<uint64_t>(swa_ar) * KV * sizeof(uint16_t);
    const uint64_t glob_kv_bytes = static_cast<uint64_t>(ctx_len) * KV * sizeof(uint16_t);
    uint64_t total_kv_bytes = 0;
    for (uint32_t l = 0; l < L; ++l) {
        const uint64_t per = GlimmerConfig::is_global_layer(l) ? glob_kv_bytes : swa_kv_bytes;
        total_kv_bytes += abi::align_up(per, 256ull) * 2ull;
    }
    auto kv_slab = drv.alloc_buffer(MemoryDomain::VramData, total_kv_bytes, false);
    if (!kv_slab) {
        std::cerr << "[FAIL] KV cache VRAM alloc failed (" << (total_kv_bytes >> 20) << " MiB)\n";
        return 1;
    }
    {
        uint64_t ko = 0;
        for (uint32_t l = 0; l < L; ++l) {
            const uint64_t per = abi::align_up(GlimmerConfig::is_global_layer(l) ? glob_kv_bytes : swa_kv_bytes, 256ull);
            layers[l].k_cache = kv_slab->gpu_va + ko; ko += per;
            layers[l].v_cache = kv_slab->gpu_va + ko; ko += per;
        }
    }

    // 6. Allocate M=16-capable activation buffers (~28 MiB), 5-tap buffer, GTT slot, StaticIBs
    constexpr int32_t kMaxM = 16;
    const int32_t lm_tiles = (V + 31) / 32; // bn_waves = 2 -> 32 rows/tile
    auto d_x         = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * H * 4, true);
    auto d_norm      = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * H * 4, false);
    auto d_xf16      = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * I * 2, false);
    auto d_xi8       = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * I, false);
    auto d_xscale    = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * (I / 32) * 4, false);
    auto d_q         = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * Q * 4, false);
    auto d_k         = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * KV * 4, false);
    auto d_v         = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * KV * 4, false);
    auto d_k_part    = drv.alloc_buffer(MemoryDomain::VramData, 4ull * static_cast<uint64_t>(kMaxM) * KV * 4, false);
    auto d_v_part    = drv.alloc_buffer(MemoryDomain::VramData, 4ull * static_cast<uint64_t>(kMaxM) * KV * 4, false);
    auto d_gate      = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * Q * 4, false);
    auto d_attn_out  = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * Q * 4, false);
    auto d_proj_out  = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * H * 4, false);
    auto d_ffn_gate  = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * I * 4, false);
    auto d_ffn_up    = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * I * 4, false);
    auto d_part_val  = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * lm_tiles * 4, false);
    auto d_part_idx  = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * lm_tiles * 4, false);
    auto d_btaps_f16 = drv.alloc_buffer(MemoryDomain::VramData, static_cast<uint64_t>(kMaxM) * 5 * H * 2, false);
    auto gtt_buf     = drv.alloc_buffer(MemoryDomain::GttCoherent, 4096, true);
    auto ib_decode   = drv.alloc_buffer(MemoryDomain::VramData, 1u << 20, true, abi::kGpuPageSize, true);
    auto ib_v16_pre  = drv.alloc_buffer(MemoryDomain::VramData, 1u << 20, true, abi::kGpuPageSize, true);
    auto ib_v16_post = drv.alloc_buffer(MemoryDomain::VramData, 256u << 10, true, abi::kGpuPageSize, true);
    auto ib_repack   = drv.alloc_buffer(MemoryDomain::GttCoherent, 256u << 10, true, abi::kGpuPageSize, true);
    if (!d_x || !d_norm || !d_xf16 || !d_xi8 || !d_xscale || !d_q || !d_k || !d_v || !d_gate || !d_attn_out ||
        !d_proj_out || !d_ffn_gate || !d_ffn_up || !d_part_val || !d_part_idx || !d_btaps_f16 ||
        !gtt_buf || !ib_decode || !ib_v16_pre || !ib_v16_post || !ib_repack) {
        std::cerr << "[FAIL] Scratch/control buffer alloc failed\n";
        return 1;
    }

    auto cq_res = drv.create_compute_queue(65536u, 7u);
    auto sq_res = drv.create_sdma_queue(65536u);
    if (!cq_res || !sq_res) {
        std::cerr << "[FAIL] Queue creation failed\n";
        return 1;
    }
    auto cq_ring   = cq_res->as_compute_ring();
    auto sdma_ring = sq_res->as_sdma_ring();
    auto* slot     = static_cast<GttControlSlot*>(gtt_buf->host_ptr);
    const uint64_t fence_va  = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_verify_done);
    const uint64_t sdma_fva  = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_ctx_done);
    const uint64_t argmax_va = gtt_buf->gpu_va + offsetof(GttControlSlot, argmax);
    const uint64_t state_va  = gtt_buf->gpu_va; // token_id + pos at offset 0 == StepStateDev!

    KernargArena arena;
    if (!arena.init(drv, 8ull << 20, MemoryDomain::GttCoherent)) return 1;

    Df2KfdEngine df2_engine;

    // 7. One-shot Tile-SOA 16-row repack via KFD PM4 + SDMA v6 copy-back (0 B steady extra VRAM!)
    const bool skip_repack = [&]() {
        for (int i = 1; i < argc; ++i) if (std::string_view(argv[i]) == "--skip-repack") return true;
        return false;
    }();
    if (!skip_repack) {
        auto t_rp0 = std::chrono::steady_clock::now();
        auto tmp_rp = drv.alloc_buffer(MemoryDomain::VramData, max_repack_bytes, false);
        if (!tmp_rp) {
            std::cerr << "[FAIL] Temp repack VRAM alloc failed (" << (max_repack_bytes >> 20) << " MiB)\n";
            return 1;
        }
        uint32_t rp_seq = 0, sdma_seq = 0;
        pm4::StaticIB rp_ib{static_cast<uint32_t*>(ib_repack->host_ptr), ib_repack->gpu_va, 0u, (256u << 10) / 4u};

        auto repack_one = [&](uint64_t w_va, uint32_t qt, uint64_t bytes, int32_t N, int32_t K) -> bool {
            const elf::ResolvedKernel* rk = nullptr;
            if (qt == 18u) rk = k_rep_iq3xxs;
            else if (qt == 12u) rk = k_rep_q4k;
            else if (qt == 21u) rk = k_rep_iq3s;
            else if (qt == 13u) rk = k_rep_q5k;
            else if (qt == 14u) rk = k_rep_q6k;
            else return true;

            arena.reset();
            rp_ib.size_dw = 0u;
            rp_ib.emit_intra_chain_barrier(); // Invalidate GLK/GLV before reading freshly packed kernarg
            const uint32_t ng = static_cast<uint32_t>((N + 15) / 16);
            const uint32_t nb = static_cast<uint32_t>(K >> 8);
            auto er = HsacoRegistry::emit_kernel(
                rp_ib, arena, drv, *rk, ng, nb, 1u, 16u, 1u, 1u,
                RepackTile16Args{w_va, tmp_rp->gpu_va, N, static_cast<int32_t>(nb)});
            if (!er) return false;
            rp_ib.finalize();
            cq_ring.submit_ib_step(rp_ib, fence_va, ++rp_seq, false);
            if (!spin_wait_gtt_seq(&slot->seq_verify_done, rp_seq, 50'000'000u)) return false;

            // Copy repacked weight back in-place using SDMA v6 (chunked <= 512 MiB)
            uint32_t spkts[64]{};
            sdma6::CommandWriter sw{spkts, 64, 0};
            uint64_t rem = bytes, cur = 0;
            while (rem > 0) {
                const uint32_t chunk = static_cast<uint32_t>(std::min<uint64_t>(rem, 256ull << 20));
                sw.copy_linear(tmp_rp->gpu_va + cur, w_va + cur, chunk);
                cur += chunk;
                rem -= chunk;
            }
            sw.fence32(sdma_fva, ++sdma_seq);
            sdma_ring.submit_dwords(spkts, sw.count_dw);
            return spin_wait_gtt_seq(&slot->seq_ctx_done, sdma_seq, 50'000'000u);
        };

        for (uint32_t l = 0; l < L; ++l) {
            const auto& lv = layers[l];
            if (!repack_one(lv.w_q, lv.qt_q, lv.sz_q, Q, H) ||
                !repack_one(lv.w_k, lv.qt_k, lv.sz_k, KV, H) ||
                !repack_one(lv.w_v, lv.qt_v, lv.sz_v, KV, H) ||
                !repack_one(lv.w_gate, lv.qt_gate, lv.sz_gate, Q, H) ||
                !repack_one(lv.w_o, lv.qt_o, lv.sz_o, H, Q) ||
                !repack_one(lv.w_ffn_gate, lv.qt_ffn_gate, lv.sz_ffn_gate, I, H) ||
                !repack_one(lv.w_ffn_up, lv.qt_ffn_up, lv.sz_ffn_up, I, H) ||
                !repack_one(lv.w_ffn_down, lv.qt_ffn_down, lv.sz_ffn_down, H, I)) {
                std::cerr << "[FAIL] Tile16 repack failed at layer " << l << "\n";
                return 1;
            }
        }
        if (!repack_one(out_w_buf->gpu_va, static_cast<uint32_t>(t_out_w->ggml_type),
                        t_out_w->byte_size, V, H)) {
            std::cerr << "[FAIL] Output head Tile16 repack failed\n";
            return 1;
        }
        if (dflash2_on) {
            auto df2_rp = [&](uint64_t w_va, uint32_t qt, int32_t N, int32_t K, uint64_t bytes) -> bool {
                return repack_one(w_va, qt, bytes, N, K);
            };
            if (!df2_engine.load_and_repack(
                    drv, cq_ring, slot, gtt_buf->gpu_va,
                    out_w_buf->gpu_va, tok_embd_buf->gpu_va, d_btaps_f16->gpu_va,
                    V, H, df2_path, df2_rp)) {
                return 1;
            }
        }
        drv.free_buffer(*tmp_rp);
        auto t_rp1 = std::chrono::steady_clock::now();
        std::cout << "[KFD REPACK16] Tile-SOA 16-row repack via PM4+SDMA6 complete in "
                  << std::chrono::duration<double, std::milli>(t_rp1 - t_rp0).count() << " ms\n";

        // Initialize g_iq3_signed_grid[4096] in GPU VRAM for INT8 WMMA IQ3_XXS/IQ3_S Verify kernels
        arena.reset();
        pm4::StaticIB rib{static_cast<uint32_t*>(ib_repack->host_ptr), ib_repack->gpu_va, 0u, (256u << 10) / 4u};
        rib.emit_intra_chain_barrier();
        struct alignas(8) EmptyArgs { uint64_t dummy; };
        (void)HsacoRegistry::emit_kernel(rib, arena, drv, *k_init_grid, 1u, 1u, 1u, 256u, 1u, 1u, EmptyArgs{0});
        rib.finalize();
        const uint32_t gseq = ++rp_seq;
        cq_ring.submit_ib_step(rib, fence_va, gseq, /*send_irq=*/false);
        if (!spin_wait_gtt_seq(&slot->seq_verify_done, gseq, 100'000'000u)) {
            std::cerr << "[FAIL] init_iq3_signed_grid timeout\n";
            return 1;
        }
    }

    // 8. Build the SINGLE 52-layer M=1 Decode StaticIB (0 GL2_WB|GL2_INV intra-chain barriers, 1 doorbell!)
    arena.reset();
    pm4::StaticIB ib{static_cast<uint32_t*>(ib_decode->host_ptr), ib_decode->gpu_va, 0u, (1u << 20) / 4u};
    uint32_t total_kernels = 0;

    // Debug helper: if --probe-layer0 is passed, run layer 0 kernels one by one to isolate any fault
    const bool probe_l0 = [&]() {
        for (int i = 1; i < argc; ++i) if (std::string_view(argv[i]) == "--probe-layer0") return true;
        return false;
    }();
    if (probe_l0) {
        uint32_t pseq = slot->seq_verify_done;
        auto run_one = [&](const char* label, const elf::ResolvedKernel& rk,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t bx, uint32_t by, uint32_t bz, const auto& args) -> bool {
            // Do NOT overwrite previous IB/kernarg slot while testing; advance offset cleanly
            const uint32_t ib_off_dw = ib.size_dw;
            pm4::StaticIB sub_ib{ib.cpu_ptr + ib_off_dw, ib.gpu_va + static_cast<uint64_t>(ib_off_dw) * 4ull, 0u, 256u};
            sub_ib.emit_intra_chain_barrier();
            auto er = HsacoRegistry::emit_kernel(sub_ib, arena, drv, rk, gx, gy, gz, bx, by, bz, args);
            if (!er) { std::cerr << "[PROBE FAIL emit] " << label << ": " << er.error().message << "\n"; return false; }
            sub_ib.finalize();
            ib.size_dw += sub_ib.size_dw;
            cq_ring.submit_ib_step(sub_ib, fence_va, ++pseq, false);
            if (!spin_wait_gtt_seq(&slot->seq_verify_done, pseq, 50'000'000u)) {
                std::cerr << "[PROBE TIMEOUT] " << label << " entry=0x" << std::hex << rk.entry_va
                          << " rsrc1=0x" << rk.rsrc1 << " rsrc2=0x" << rk.rsrc2
                          << " props=0x" << rk.kernel_code_properties << std::dec << "\n";
                return false;
            }
            std::cout << "[PROBE OK] " << label << "\n";
            return true;
        };
        const auto& lv = layers[0];
        std::cout << "[VA] d_x=0x" << std::hex << d_x->gpu_va
                  << " d_q=0x" << d_q->gpu_va << " d_part_idx_end=0x" << (d_part_idx->gpu_va + d_part_idx->size)
                  << " lv0.w_q=0x" << lv.w_q << std::dec << " qt_q=" << lv.qt_q << "\n";
        slot->token_id = 200000; slot->pos = 0;
        if (!run_one("embd_iq3s", *k_embd_iq3s, 1, 1, 1, 256, 1, 1, EmbdIq3sBatchedArgs{tok_embd_buf->gpu_va, state_va, 0, 0, d_x->gpu_va, 1, H, 1, eps_pre})) return 1;
        if (!run_one("rmsnorm0", *k_rmsnorm, 1, 1, 1, 256, 1, 1, RmsNormArgs{d_x->gpu_va, 0ull, d_x->gpu_va, H, eps_pre})) return 1;
        if (!run_one("rmsnorm_an", *k_rmsnorm, 1, 1, 1, 256, 1, 1, RmsNormArgs{d_x->gpu_va, lv.attn_norm, d_norm->gpu_va, H, eps_pre})) return 1;
        if (!run_one("f32_to_f16", *k_f32_to_f16, ((H+1)/2+255)/256, 1, 1, 256, 1, 1, F32ToF16Args{d_norm->gpu_va, d_xf16->gpu_va, H})) return 1;
        if (!run_one("proj_k(q4k/q5k)", *(lv.qt_k==12u ? k_gemv_q4k : k_gemv_q5k), (KV+31)/32, 1, 1, 64, 1, 1, GemvTile16KQuantArgs{lv.w_k, d_xf16->gpu_va, d_k->gpu_va, KV, H, 1.0f, 0.0f})) return 1;
        if (!run_one("qknorm", *k_qknorm, 34, 1, 1, 64, 1, 1, QkNormRopeKvStoreIndirectArgs{d_q->gpu_va, d_k->gpu_va, d_v->gpu_va, lv.attn_q_norm, lv.attn_k_norm, lv.k_cache, lv.v_cache, state_va, 1, swa_ar, neg_log2_theta_div64, eps_pre})) return 1;
        if (!run_one("gqa16", *k_gqa16, 32, 1, 1, 128, 1, 1, Gqa16AttnGatedIndirectArgs{d_q->gpu_va, d_gate->gpu_va, lv.k_cache, lv.v_cache, d_attn_out->gpu_va, state_va, 1, swa_ar, swa_ar})) return 1;
        if (!run_one("post_f16", *k_post_f16, 1, 1, 1, 256, 1, 1, PostNormResNextNormF16Args{d_x->gpu_va, d_proj_out->gpu_va, lv.post_attn_norm, lv.ffn_norm, d_norm->gpu_va, d_xf16->gpu_va, H, eps_post, eps_pre})) return 1;
        if (!run_one("lm_q6k", *k_lm_q6k, static_cast<uint32_t>(lm_tiles), 1, 1, 64, 1, 1, LmHeadQ6kArgmaxArgs{out_w_buf->gpu_va, d_xf16->gpu_va, d_part_val->gpu_va, d_part_idx->gpu_va, 1, V, H, lm_tiles, out_mult})) return 1;
        if (!run_one("lm_red", *k_lm_red, 1, 1, 1, 256, 1, 1, ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles, 0, argmax_va})) return 1;
        if (!run_one("proj_q(iq3xxs/iq3s)", *(lv.qt_q==18u ? k_wmma_iq3xx : k_wmma_iq3s), (Q+63)/64, 1, 1, 128, 1, 1, GemmWmmaTile16Args{lv.w_q, d_xf16->gpu_va, d_q->gpu_va, 1, Q, H})) return 1;
        std::cout << "[PROBE ALL PASSED] argmax=" << slot->argmax[0] << "\n";
        return 0;
    }

    auto emit_proj_m1 = [&](uint64_t w_va, uint32_t qt, uint64_t x_f16_va, uint64_t x_i8_va, uint64_t x_sc_va,
                            uint64_t y_f32_va, int32_t N, int32_t K) -> bool {
        Result<void> r{};
        if (qt == 12u) {
            r = HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_gemv_q4k, static_cast<uint32_t>((N + 31) / 32), 1u, 1u, 64u, 1u, 1u,
                GemvTile16KQuantArgs{w_va, x_f16_va, y_f32_va, N, K, 1.0f, 0.0f});
        } else if (qt == 13u) {
            r = HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_gemv_q5k, static_cast<uint32_t>((N + 31) / 32), 1u, 1u, 64u, 1u, 1u,
                GemvTile16KQuantArgs{w_va, x_f16_va, y_f32_va, N, K, 1.0f, 0.0f});
        } else if (qt == 14u) {
            r = HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_wmma_q6k, static_cast<uint32_t>((N + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                GemmWmmaTile16Args{w_va, x_f16_va, y_f32_va, 1, N, K});
        } else if (qt == 21u) {
            r = HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_gemv_iq3s, static_cast<uint32_t>((N + 31) / 32), 1u, 1u, 64u, 1u, 1u,
                GemvTile16Iq3I8Args{w_va, 0ull, x_i8_va, x_sc_va, y_f32_va, 0ull, N, K});
        } else if (qt == 18u) {
            r = HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_gemv_xxs, static_cast<uint32_t>((N + 31) / 32), 1u, 1u, 64u, 1u, 1u,
                GemvTile16Iq3I8Args{w_va, 0ull, x_i8_va, x_sc_va, y_f32_va, 0ull, N, K});
        } else {
            std::cerr << "[FAIL] Unsupported qtype=" << qt << "\n";
            return false;
        }
        if (!r) { std::cerr << "[FAIL] emit_proj_m1: " << r.error().message << "\n"; return false; }
        ++total_kernels;
        return true;
    };

    // Step-entry GLK/GLV invalidate so GPU sees fresh host writes in GttControlSlot
    ib.emit_intra_chain_barrier();
    // Fused GPU IQ3_S token_embd lookup + weightless post-embedding RMSNorm (0 CPU copy!)
    (void)HsacoRegistry::emit_kernel(
        ib, arena, drv, *k_embd_iq3s, 1u, 1u, 1u, 256u, 1u, 1u,
        EmbdIq3sBatchedArgs{tok_embd_buf->gpu_va, state_va, 0, 0, d_x->gpu_va, 1, H, 1, eps_pre});
    ++total_kernels;
    ib.emit_intra_chain_barrier();
    // Layer 0 attn_norm + f32->f16 + f16->i8
    (void)HsacoRegistry::emit_kernel(ib, arena, drv, *k_rmsnorm, 1u, 1u, 1u, 256u, 1u, 1u,
                                     RmsNormArgs{d_x->gpu_va, layers[0].attn_norm, d_norm->gpu_va, H, eps_pre});
    ++total_kernels;
    ib.emit_intra_chain_barrier();
    (void)HsacoRegistry::emit_kernel(ib, arena, drv, *k_f32_to_f16, static_cast<uint32_t>(((H + 1) / 2 + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                                     F32ToF16Args{d_norm->gpu_va, d_xf16->gpu_va, H});
    ++total_kernels;
    ib.emit_intra_chain_barrier();
    (void)HsacoRegistry::emit_kernel(ib, arena, drv, *k_quant_i8, static_cast<uint32_t>(((H >> 5) + 3) / 4), 1u, 1u, 32u, 4u, 1u,
                                     QuantizeF16ToI8Args{d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, 1, H});
    ++total_kernels;
    ib.emit_intra_chain_barrier();

    constexpr std::array<uint32_t, 5> kTapLayers = {2u, 14u, 26u, 38u, 50u};
    int m1_tap_idx = 0;
    for (uint32_t l = 0; l < L; ++l) {
        if (dflash2_on && m1_tap_idx < 5 && l == kTapLayers[static_cast<size_t>(m1_tap_idx)]) {
            const uint32_t tb = static_cast<uint32_t>((H + 255) / 256);
            (void)HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_pack_tap, tb, 1u, 1u, 256u, 1u, 1u,
                Df2PackTapF16Args{d_x->gpu_va, d_btaps_f16->gpu_va, m1_tap_idx, 1, H});
            ++total_kernels;
            ++m1_tap_idx;
        }
        const auto& lv = layers[l];
        const bool is_global = GlimmerConfig::is_global_layer(l);
        const int32_t is_swa = is_global ? 0 : 1;
        const int32_t cap    = is_global ? ctx_len : swa_ar;

        // Q, K, V, Gate (fuse Q+Gate into single W20A pair kernel when both IQ3_XXS!)
        if (lv.qt_q == 18u && lv.qt_gate == 18u) {
            const uint32_t nb_n = static_cast<uint32_t>((Q + 31) / 32);
            (void)HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_gemv_xxs_p, nb_n * 2u, 1u, 1u, 64u, 1u, 1u,
                GemvTile16Iq3I8Args{lv.w_q, lv.w_gate, d_xi8->gpu_va, d_xscale->gpu_va, d_q->gpu_va, d_gate->gpu_va, Q, H});
            ++total_kernels;
        } else {
            if (!emit_proj_m1(lv.w_q, lv.qt_q, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_q->gpu_va, Q, H)) return 1;
            if (!emit_proj_m1(lv.w_gate, lv.qt_gate, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_gate->gpu_va, Q, H)) return 1;
        }
        if (!emit_proj_m1(lv.w_k, lv.qt_k, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_k->gpu_va, KV, H)) return 1;
        if (!emit_proj_m1(lv.w_v, lv.qt_v, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_v->gpu_va, KV, H)) return 1;
        ib.emit_intra_chain_barrier();

        // QK-Norm + RoPE + KV Store
        (void)HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_qknorm, 34u, 1u, 1u, 64u, 1u, 1u,
            QkNormRopeKvStoreIndirectArgs{
                d_q->gpu_va, d_k->gpu_va, d_v->gpu_va, lv.attn_q_norm, lv.attn_k_norm,
                lv.k_cache, lv.v_cache, state_va, is_swa, cap,
                is_swa ? neg_log2_theta_div64 : 0.0f, eps_pre});
        ++total_kernels;
        ib.emit_intra_chain_barrier();

        // GQA-16 Gated Attention (4 waves/head = 128 threads, fastest M=1 latency)
        (void)HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_gqa16, 32u, 1u, 1u, 128u, 1u, 1u,
            Gqa16AttnGatedIndirectArgs{
                d_q->gpu_va, d_gate->gpu_va, lv.k_cache, lv.v_cache,
                d_attn_out->gpu_va, state_va, is_swa, swa_ar, cap});
        ++total_kernels;
        ib.emit_intra_chain_barrier();

        // AttnOut f32->f16 (+ f16->i8 only if O proj is IQ3_XXS/IQ3_S) -> O proj
        (void)HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_f32_to_f16, static_cast<uint32_t>(((Q + 1) / 2 + 255) / 256), 1u, 1u, 256u, 1u, 1u,
            F32ToF16Args{d_attn_out->gpu_va, d_xf16->gpu_va, Q});
        ++total_kernels;
        ib.emit_intra_chain_barrier();
        if (lv.qt_o == 18u || lv.qt_o == 21u) {
            (void)HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_quant_i8, static_cast<uint32_t>(((Q >> 5) + 3) / 4), 1u, 1u, 32u, 4u, 1u,
                QuantizeF16ToI8Args{d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, 1, Q});
            ++total_kernels;
            ib.emit_intra_chain_barrier();
        }
        if (!emit_proj_m1(lv.w_o, lv.qt_o, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_proj_out->gpu_va, H, Q)) return 1;
        ib.emit_intra_chain_barrier();

        // Fused Post-Attn Norm + Residual + FFN Norm + f16 + i8 + scale (1 kernel, skip unused f32 norm write!)
        (void)HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_post_f16_i8, 1u, 1u, 1u, 1024u, 1u, 1u,
            PostNormResNextNormF16I8Args{
                d_x->gpu_va, d_proj_out->gpu_va, lv.post_attn_norm, lv.ffn_norm,
                0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va,
                1, H, eps_post, eps_pre});
        ++total_kernels;
        ib.emit_intra_chain_barrier();

        // Fused FFN Gate + Up + SiLU + f16 + i8 + scale (1 kernel for all 52 layers!)
        const elf::ResolvedKernel* k_gu = nullptr;
        if (lv.qt_ffn_gate == 18u && lv.qt_ffn_up == 18u) k_gu = k_gu_xxs_xxs;
        else if (lv.qt_ffn_gate == 18u && lv.qt_ffn_up == 21u) k_gu = k_gu_xxs_iq3s;
        else if (lv.qt_ffn_gate == 21u && lv.qt_ffn_up == 21u) k_gu = k_gu_iq3s_iq3s;

        if (k_gu != nullptr) {
            const uint64_t out_f16_va = (lv.qt_ffn_down == 12u || lv.qt_ffn_down == 13u || lv.qt_ffn_down == 14u) ? d_xf16->gpu_va : 0ull;
            const uint64_t out_i8_va  = (lv.qt_ffn_down == 18u || lv.qt_ffn_down == 21u) ? d_xi8->gpu_va : 0ull;
            const uint64_t out_sc_va  = out_i8_va ? d_xscale->gpu_va : 0ull;
            (void)HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_gu, static_cast<uint32_t>((I + 31) / 32), 1u, 1u, 64u, 1u, 1u,
                GemvTile16Iq3I8FusedGuArgs{
                    lv.w_ffn_gate, lv.w_ffn_up, d_xi8->gpu_va, d_xscale->gpu_va,
                    0ull, out_f16_va, out_i8_va, out_sc_va, I, H});
            ++total_kernels;
            ib.emit_intra_chain_barrier();
        } else {
            if (!emit_proj_m1(lv.w_ffn_gate, lv.qt_ffn_gate, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_gate->gpu_va, I, H)) return 1;
            if (!emit_proj_m1(lv.w_ffn_up, lv.qt_ffn_up, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_up->gpu_va, I, H)) return 1;
            ib.emit_intra_chain_barrier();
            (void)HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_silu, static_cast<uint32_t>((I + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                SiluMulArgs{d_ffn_gate->gpu_va, d_ffn_up->gpu_va, d_ffn_gate->gpu_va, I});
            ++total_kernels;
            ib.emit_intra_chain_barrier();
            (void)HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_f32_to_f16, static_cast<uint32_t>(((I + 1) / 2 + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                F32ToF16Args{d_ffn_gate->gpu_va, d_xf16->gpu_va, I});
            ++total_kernels;
            ib.emit_intra_chain_barrier();
            if (lv.qt_ffn_down == 18u || lv.qt_ffn_down == 21u) {
                (void)HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_quant_i8, static_cast<uint32_t>(((I >> 5) + 3) / 4), 1u, 1u, 32u, 4u, 1u,
                    QuantizeF16ToI8Args{d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, 1, I});
                ++total_kernels;
                ib.emit_intra_chain_barrier();
            }
        }

        if (!emit_proj_m1(lv.w_ffn_down, lv.qt_ffn_down, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_proj_out->gpu_va, H, I)) return 1;
        ib.emit_intra_chain_barrier();

        // Fused Post-FFN Norm + Residual + Next Layer Attn Norm (or Output Norm) + f16 + i8 + scale
        const uint64_t next_norm_va = (l + 1u < L) ? layers[l + 1u].attn_norm : out_norm_buf->gpu_va;
        (void)HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_post_f16_i8, 1u, 1u, 1u, 1024u, 1u, 1u,
            PostNormResNextNormF16I8Args{
                d_x->gpu_va, d_proj_out->gpu_va, lv.post_ffw_norm, next_norm_va,
                0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va,
                1, H, eps_post, eps_pre});
        ++total_kernels;
        ib.emit_intra_chain_barrier();
    }

    // Fused Q6_K LM-Head (bn_waves=2, 64 threads) + Tiled Argmax -> GttControlSlot::argmax[0]!
    (void)HsacoRegistry::emit_kernel(
        ib, arena, drv, *k_lm_q6k, static_cast<uint32_t>(lm_tiles), 1u, 1u, 64u, 1u, 1u,
        LmHeadQ6kArgmaxArgs{
            out_w_buf->gpu_va, d_xf16->gpu_va, d_part_val->gpu_va, d_part_idx->gpu_va,
            1, V, H, lm_tiles, out_mult});
    ++total_kernels;
    ib.emit_intra_chain_barrier();

    (void)HsacoRegistry::emit_kernel(
        ib, arena, drv, *k_lm_red, 1u, 1u, 1u, 256u, 1u, 1u,
        ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles, 0, argmax_va});
    ++total_kernels;
    ib.finalize();
    // Flush CPU Write-Combining buffers to VRAM (ReBAR) before first GPU fetch of StaticIB
    std::atomic_thread_fence(std::memory_order_seq_cst);
    (void)*reinterpret_cast<const volatile uint32_t*>(ib_decode->host_ptr);

    // 8b. Build Split-Tap M=16 Verify StaticIBs:
    //     - ib_v16_pre : layers 0..49 (captures all 5 DFlash-2 hook taps {2,14,26,38,50} -> RELEASE_MEM(seq_tap_done))
    //     - ib_v16_post: layers 50..51 + M=16 Q6_K LM-Head + Argmax -> GttControlSlot::argmax[0..15]
    pm4::StaticIB ib_pre{static_cast<uint32_t*>(ib_v16_pre->host_ptr), ib_v16_pre->gpu_va, 0u, (1u << 20) / 4u};
    pm4::StaticIB ib_post{static_cast<uint32_t*>(ib_v16_post->host_ptr), ib_v16_post->gpu_va, 0u, (256u << 10) / 4u};
    uint32_t v16_kernels = 0;

    auto emit_proj_m16 = [&](pm4::StaticIB& dst_ib, uint64_t w_va, uint32_t qt,
                             uint64_t x_f16_va, uint64_t x_i8_va, uint64_t x_sc_va,
                             uint64_t y_f32_va, int32_t N, int32_t K) -> bool {
        Result<void> r{};
        const uint32_t gx = static_cast<uint32_t>((N + 63) / 64);
        if (qt == 18u) {
            r = HsacoRegistry::emit_kernel(
                dst_ib, arena, drv, *k_wmma_xxs_i8, gx, 1u, 1u, 128u, 1u, 1u,
                WmmaIq3xxsI8Args{w_va, x_i8_va, x_sc_va, 0ull, y_f32_va, 16, N, K},
                /*dynamic_lds_bytes=*/4096u * 4u);
        } else if (qt == 21u) {
            r = HsacoRegistry::emit_kernel(
                dst_ib, arena, drv, *k_wmma_iq3s_i8, gx, 1u, 1u, 128u, 1u, 1u,
                WmmaIq3sI8Args{w_va, x_i8_va, x_sc_va, y_f32_va, 16, N, K});
        } else if (qt == 12u) {
            r = HsacoRegistry::emit_kernel(
                dst_ib, arena, drv, *k_wmma_q4k, gx, 1u, 1u, 128u, 1u, 1u,
                GemmWmmaQ4kArgs{w_va, x_f16_va, y_f32_va, 16, N, K, 1.0f, 0.0f});
        } else if (qt == 13u) {
            r = HsacoRegistry::emit_kernel(
                dst_ib, arena, drv, *k_wmma_q5k, gx, 1u, 1u, 128u, 1u, 1u,
                GemmWmmaTile16Args{w_va, x_f16_va, y_f32_va, 16, N, K});
        } else if (qt == 14u) {
            r = HsacoRegistry::emit_kernel(
                dst_ib, arena, drv, *k_wmma_q6k, gx, 1u, 1u, 128u, 1u, 1u,
                GemmWmmaTile16Args{w_va, x_f16_va, y_f32_va, 16, N, K});
        } else {
            return false;
        }
        if (!r) { std::cerr << "[FAIL] emit_proj_m16: " << r.error().message << "\n"; return false; }
        ++v16_kernels;
        return true;
    };

    const uint64_t btoks_va = gtt_buf->gpu_va + offsetof(GttControlSlot, btoks);
    const uint64_t pos_va   = gtt_buf->gpu_va + offsetof(GttControlSlot, pos);
    const uint64_t tap_fva  = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_tap_done);

    // Pre-tap StaticIB: embed M=16 + weightless norm + layer 0 norm (f16+i8) + layers 0..48 + tap[4] at entry of layer 49
    ib_pre.emit_intra_chain_barrier();
    (void)HsacoRegistry::emit_kernel(
        ib_pre, arena, drv, *k_embd_iq3s, 16u, 1u, 1u, 256u, 1u, 1u,
        EmbdIq3sBatchedArgs{tok_embd_buf->gpu_va, btoks_va, 0, 0, d_x->gpu_va, 16, H, 1, eps_pre});
    ++v16_kernels;
    ib_pre.emit_intra_chain_barrier();
    (void)HsacoRegistry::emit_kernel(
        ib_pre, arena, drv, *k_rms_b_i8, 16u, 1u, 1u, 256u, 1u, 1u,
        RmsNormBatchedF16I8Args{
            d_x->gpu_va, layers[0].attn_norm, 0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va,
            16, H, eps_pre});
    ++v16_kernels;
    ib_pre.emit_intra_chain_barrier();

    int tap_idx = 0;
    for (uint32_t l = 0; l < L; ++l) {
        pm4::StaticIB& cur_ib = (l < kTapLayers[4]) ? ib_pre : ib_post;
        if (l == kTapLayers[4]) {
            // Capture final tap[4] at layer 49 input at the end of ib_pre (before switching to ib_post!)
            const uint32_t tb = static_cast<uint32_t>((16 * H + 255) / 256);
            (void)HsacoRegistry::emit_kernel(
                ib_pre, arena, drv, *k_pack_tap, tb, 1u, 1u, 256u, 1u, 1u,
                Df2PackTapF16Args{d_x->gpu_va, d_btaps_f16->gpu_va, 4, 16, H});
            ++v16_kernels;
            ib_pre.finalize();
            ib_post.emit_intra_chain_barrier();
            tap_idx = 5;
        } else if (tap_idx < 4 && l == kTapLayers[static_cast<size_t>(tap_idx)]) {
            const uint32_t tb = static_cast<uint32_t>((16 * H + 255) / 256);
            (void)HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_pack_tap, tb, 1u, 1u, 256u, 1u, 1u,
                Df2PackTapF16Args{d_x->gpu_va, d_btaps_f16->gpu_va, tap_idx, 16, H});
            ++v16_kernels;
            ++tap_idx;
        }

        const auto& lv = layers[l];
        const bool is_global = GlimmerConfig::is_global_layer(l);
        const int32_t is_swa = is_global ? 0 : 1;
        const int32_t cap    = is_global ? ctx_len : swa_ar;

        if (lv.qt_q == 18u && lv.qt_gate == 18u) {
            const uint32_t nb_n = static_cast<uint32_t>((Q + 63) / 64);
            (void)HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_wmma_xxs_p, nb_n * 2u, 1u, 1u, 128u, 1u, 1u,
                WmmaIq3xxsI8PairArgs{
                    lv.w_q, lv.w_gate, d_xi8->gpu_va, d_xscale->gpu_va, 0ull,
                    d_q->gpu_va, d_gate->gpu_va, 16, Q, H},
                /*dynamic_lds_bytes=*/4096u * 4u);
            ++v16_kernels;
        } else {
            if (!emit_proj_m16(cur_ib, lv.w_q, lv.qt_q, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_q->gpu_va, Q, H)) return 1;
            if (!emit_proj_m16(cur_ib, lv.w_gate, lv.qt_gate, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_gate->gpu_va, Q, H)) return 1;
        }
        const elf::ResolvedKernel* k_kv_sk = nullptr;
        if (lv.qt_k == 12u && lv.qt_v == 13u) k_kv_sk = k_kv_12_13;
        else if (lv.qt_k == 12u && lv.qt_v == 14u) k_kv_sk = k_kv_12_14;
        else if (lv.qt_k == 13u && lv.qt_v == 13u) k_kv_sk = k_kv_13_13;
        else if (lv.qt_k == 13u && lv.qt_v == 14u) k_kv_sk = k_kv_13_14;

        const bool use_kv_sk = (k_kv_sk != nullptr && d_k_part && d_v_part);
        if (use_kv_sk) {
            (void)HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_kv_sk, static_cast<uint32_t>((KV + 15) / 16), 2u, 4u, 32u, 1u, 1u,
                KvPairSplitk1WaveArgs{lv.w_k, lv.w_v, d_xf16->gpu_va, d_k_part->gpu_va, d_v_part->gpu_va, 16, KV, H});
            ++v16_kernels;
        } else {
            if (!emit_proj_m16(cur_ib, lv.w_k, lv.qt_k, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_k->gpu_va, KV, H)) return 1;
            if (!emit_proj_m16(cur_ib, lv.w_v, lv.qt_v, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_v->gpu_va, KV, H)) return 1;
        }
        cur_ib.emit_intra_chain_barrier();

        (void)HsacoRegistry::emit_kernel(
            cur_ib, arena, drv, *k_qk_batched, 34u, 16u, 1u, 64u, 1u, 1u,
            QkNormRopeKvStoreBatchedArgs{
                d_q->gpu_va, d_k->gpu_va, d_v->gpu_va, lv.attn_q_norm, lv.attn_k_norm,
                lv.k_cache, lv.v_cache, 0, 32, 2, cap, is_swa, /*is_neox=*/0,
                is_swa ? neg_log2_theta_div64 : 0.0f, eps_pre, pos_va,
                use_kv_sk ? d_k_part->gpu_va : 0ull,
                use_kv_sk ? d_v_part->gpu_va : 0ull,
                use_kv_sk ? (16 * KV) : 0});
        ++v16_kernels;
        cur_ib.emit_intra_chain_barrier();

        // Fused GQA-16 + Sigmoid Gate + packed INT8 quantize (0 k_quant_i8 launches, -52 barriers!)
        if (lv.qt_o == 18u || lv.qt_o == 21u) {
            (void)HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_gqa_fused, 32u, 16u, 1u, 32u, 1u, 1u,
                GqaAttnCausalGatedBatchedArgs{
                    d_q->gpu_va, d_gate->gpu_va, lv.k_cache, lv.v_cache,
                    0ull, 0ull, 0, is_swa, swa_ar, cap, pos_va,
                    d_xi8->gpu_va, d_xscale->gpu_va});
            ++v16_kernels;
            cur_ib.emit_intra_chain_barrier();
        } else {
            (void)HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_gqa_vec4, 16u, 16u, 1u, 32u, 1u, 1u,
                Gqa16SwaVerifyVec4Args{
                    d_q->gpu_va, d_gate->gpu_va, lv.k_cache, lv.v_cache,
                    0ull, d_xf16->gpu_va, 0, is_swa, swa_ar, cap, pos_va});
            ++v16_kernels;
            cur_ib.emit_intra_chain_barrier();
        }

        if (!emit_proj_m16(cur_ib, lv.w_o, lv.qt_o, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_proj_out->gpu_va, H, Q)) return 1;
        cur_ib.emit_intra_chain_barrier();

        (void)HsacoRegistry::emit_kernel(
            cur_ib, arena, drv, *k_post_f16_i8, 16u, 1u, 1u, 1024u, 1u, 1u,
            PostNormResNextNormF16I8Args{
                d_x->gpu_va, d_proj_out->gpu_va, lv.post_attn_norm, lv.ffn_norm,
                0ull, 0ull, d_xi8->gpu_va, d_xscale->gpu_va, 16, H, eps_post, eps_pre});
        ++v16_kernels;
        cur_ib.emit_intra_chain_barrier();

        // Fused FFN Gate + Up + SiLU + int8 quantize (100% of 52 layers covered!)
        // Use d_ffn_gate as out_q8 and d_ffn_up as out_scale to avoid aliasing input d_xi8/d_xscale!
        // Emit out_f16 ONLY when ffn_down is FP16-input (Q4_K/Q5_K/Q6_K), otherwise 0ull!
        {
            const uint64_t gu_f16_va = (lv.qt_ffn_down == 18u || lv.qt_ffn_down == 21u) ? 0ull : d_xf16->gpu_va;
            const uint32_t gx_i = static_cast<uint32_t>((I + 63) / 64);
            if (lv.qt_ffn_gate == 18u && lv.qt_ffn_up == 18u) {
                (void)HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_wmma_gu_xx, gx_i, 1u, 1u, 128u, 1u, 1u,
                    WmmaIq3xxsI8FusedGuArgs{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xi8->gpu_va, d_xscale->gpu_va, 0ull,
                        0ull, gu_f16_va, d_ffn_gate->gpu_va, d_ffn_up->gpu_va, 16, I, H},
                    /*dynamic_lds_bytes=*/4096u * 4u);
                ++v16_kernels;
            } else if ((lv.qt_ffn_gate == 18u || lv.qt_ffn_gate == 21u) && lv.qt_ffn_up == 21u) {
                const auto* k_gu = (lv.qt_ffn_gate == 18u) ? k_wmma_gu_xs : k_wmma_gu_ss;
                (void)HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_gu, gx_i, 1u, 1u, 128u, 1u, 1u,
                    WmmaIq3sI8FusedGuArgs{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xi8->gpu_va, d_xscale->gpu_va,
                        0ull, gu_f16_va, d_ffn_gate->gpu_va, d_ffn_up->gpu_va, 16, I, H});
                ++v16_kernels;
            } else {
                if (!emit_proj_m16(cur_ib, lv.w_ffn_gate, lv.qt_ffn_gate, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_gate->gpu_va, I, H)) return 1;
                if (!emit_proj_m16(cur_ib, lv.w_ffn_up, lv.qt_ffn_up, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_up->gpu_va, I, H)) return 1;
                cur_ib.emit_intra_chain_barrier();
                (void)HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_silu_b_f16, static_cast<uint32_t>((16 * I + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                    SiluMulBatchedF16Args{d_ffn_gate->gpu_va, d_ffn_up->gpu_va, 0ull, d_xf16->gpu_va, 16 * I});
                ++v16_kernels;
            }
        }
        cur_ib.emit_intra_chain_barrier();

        if (!emit_proj_m16(cur_ib, lv.w_ffn_down, lv.qt_ffn_down, d_xf16->gpu_va, d_ffn_gate->gpu_va, d_ffn_up->gpu_va, d_proj_out->gpu_va, H, I)) return 1;
        cur_ib.emit_intra_chain_barrier();

        const uint64_t next_norm_va = (l + 1u < L) ? layers[l + 1u].attn_norm : out_norm_buf->gpu_va;
        (void)HsacoRegistry::emit_kernel(
            cur_ib, arena, drv, *k_post_f16_i8, 16u, 1u, 1u, 1024u, 1u, 1u,
            PostNormResNextNormF16I8Args{
                d_x->gpu_va, d_proj_out->gpu_va, lv.post_ffw_norm, next_norm_va,
                0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, 16, H, eps_post, eps_pre});
        ++v16_kernels;
        cur_ib.emit_intra_chain_barrier();
    }

    const int32_t lm_tiles_4 = (V + 63) / 64;
    (void)HsacoRegistry::emit_kernel(
        ib_post, arena, drv, *k_lm_q6k_4, static_cast<uint32_t>(lm_tiles_4), 1u, 1u, 128u, 1u, 1u,
        LmHeadQ6kArgmaxArgs{
            out_w_buf->gpu_va, d_xf16->gpu_va, d_part_val->gpu_va, d_part_idx->gpu_va,
            16, V, H, lm_tiles_4, out_mult});
    ++v16_kernels;
    ib_post.emit_intra_chain_barrier();
    (void)HsacoRegistry::emit_kernel(
        ib_post, arena, drv, *k_lm_red, 16u, 1u, 1u, 256u, 1u, 1u,
        ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles_4, 0, argmax_va});
    ++v16_kernels;
    ib_post.finalize();
    std::atomic_thread_fence(std::memory_order_seq_cst);
    (void)*reinterpret_cast<const volatile uint32_t*>(ib_v16_pre->host_ptr);
    (void)*reinterpret_cast<const volatile uint32_t*>(ib_v16_post->host_ptr);

    if (dflash2_on) {
        if (!df2_engine.build_ibs(reg, arena, df2_shortlist)) return 1;
    }

    auto t_ready = std::chrono::steady_clock::now();
    std::cout << "[KFD NATIVE] 0 HIP / 0 ROCr | load+repack+IB="
              << std::chrono::duration<double>(t_ready - t_start).count() << "s"
              << " | weights=" << (static_cast<double>(total_weight_bytes) / (1024.0 * 1024.0)) << " MiB"
              << " | kv=" << (static_cast<double>(total_kv_bytes) / (1024.0 * 1024.0)) << " MiB"
              << " | StaticIB: " << total_kernels << " kernels, " << ib.size_dw << " DW (1 doorbell)\n";

    std::cout << "  StaticIB M=16 Verify: " << v16_kernels << " kernels (pre=" << ib_pre.size_dw
              << " DW, post=" << ib_post.size_dw << " DW)\n";

    bool bench_v16 = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench-verify16") bench_v16 = true;
    }

    // 9. Tokenize prompt & run Prefill (token-by-token via StaticIB) + AR Decode
    std::vector<int32_t> prompt_ids;
    if (!tok.encode(prompt, prompt_ids, false, &err)) {
        std::cerr << "[FAIL] tokenize: " << err << "\n";
        return 1;
    }
    prompt_ids.insert(prompt_ids.begin(), 200000); // BOS matching strata-glimmer
    std::cout << "  Prompt IDs (" << prompt_ids.size() << "):";
    for (int32_t id : prompt_ids) std::cout << " " << id;
    std::cout << "\n";

    uint32_t step_seq = slot->seq_verify_done;
    auto run_step = [&](int32_t token_id, int32_t pos) -> int32_t {
        slot->token_id = token_id;
        slot->pos      = pos;
        std::atomic_thread_fence(std::memory_order_release);
        const uint32_t target = ++step_seq;
        cq_ring.submit_ib_step(ib, fence_va, target, /*send_irq=*/false);
        if (!spin_wait_gtt_seq(&slot->seq_verify_done, target, 500'000'000u)) {
            std::cerr << "[FAIL] Step timeout at pos=" << pos << "\n";
            return -1;
        }
        return slot->argmax[0];
    };

    auto tp0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    int32_t pos = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        const int32_t cur_pos = pos++;
        next_tok = run_step(prompt_ids[i], cur_pos);
        if (next_tok < 0) return 1;
        if (dflash2_on) {
            if (!df2_engine.commit_ctx1(cur_pos)) {
                std::cerr << "[FAIL] Df2 commit_ctx1 timeout at pos=" << cur_pos << "\n";
                return 1;
            }
        }
    }
    auto tp1 = std::chrono::steady_clock::now();

    const int32_t verify_start_pos = pos;
    std::vector<int32_t> gen_ids;
    gen_ids.reserve(static_cast<size_t>(max_tokens + 16));
    gen_ids.push_back(next_tok);

    auto td0 = std::chrono::steady_clock::now();
    if (dflash2_on) {
        // Pure 0-HIP / 0-ROCr DFlash-2 Speculative Decode with Hardware ACE Context Overlap + N-Gram History Copy!
        std::vector<int32_t> history;
        history.reserve(prompt_ids.size() + static_cast<size_t>(max_tokens) + 16);
        history.insert(history.end(), prompt_ids.begin(), prompt_ids.end());
        history.push_back(next_tok);

        auto try_history_copy = [&](int32_t* out_block16) -> bool {
            const size_t n = history.size();
            if (n < 6) return false;
            // Search most recent suffix match of length 4 in history[0 .. n-2] (avoids 3-tok false positives on prose)
            constexpr size_t k = 4;
            if (n > k + 1) {
                for (size_t i = n - k - 1; i-- > 0; ) {
                    bool match = true;
                    for (size_t j = 0; j < k; ++j) {
                        if (history[i + j] != history[n - k + j]) { match = false; break; }
                    }
                    if (match && i + k < n) {
                        out_block16[0] = history.back();
                        const size_t avail = std::min<size_t>(15, n - (i + k));
                        for (size_t m = 0; m < avail; ++m) out_block16[1 + m] = history[i + k + m];
                        for (size_t m = avail; m < 15; ++m) out_block16[1 + m] = Df2KfdEngine::kMaskTokenId;
                        return true;
                    }
                }
            }
            return false;
        };

        uint32_t tap_seq = slot->seq_tap_done;
        uint32_t last_ctx_seq = 0u; // prefill already committed synchronously
        int32_t anchor_tok = next_tok;
        int rounds = 0;
        int copy_rounds = 0;
        double sum_draft_ms = 0.0;
        double sum_verify_ms = 0.0;

        while (static_cast<int>(gen_ids.size()) < max_tokens) {
            // 1. Try 0-ms N-Gram History Copy first; otherwise run 5-layer DFlash-2 Draft M=16 on cq_ring!
            int32_t copy_blk[16];
            if (try_history_copy(copy_blk)) {
                if (!df2_engine.wait_ctx_done(last_ctx_seq)) return 1;
                for (int m = 0; m < 16; ++m) slot->btoks[m] = copy_blk[m];
                ++copy_rounds;
            } else {
                const double d_ms = df2_engine.run_draft16(last_ctx_seq, pos, anchor_tok);
                if (d_ms < 0.0) return 1;
                sum_draft_ms += d_ms;
                for (int m = 0; m < 16; ++m) slot->btoks[m] = slot->draft_toks[m];
            }

            // 2. Submit Split-Tap Verify + ACE Async Context Overlap!
            slot->pos = pos;
            std::atomic_thread_fence(std::memory_order_release);

            const uint32_t t_tap = ++tap_seq;
            const uint32_t t_ver = ++step_seq;
            auto tv0 = std::chrono::steady_clock::now();
            cq_ring.submit_ib_step(ib_pre, tap_fva, t_tap, /*send_irq=*/false, 0u, /*flush_gl2=*/false);
            cq_ring.submit_ib_step(ib_post, fence_va, t_ver, /*send_irq=*/false, 0u, /*flush_gl2=*/true);
            // Fire ACE async context commit IMMEDIATELY (hardware waits for tap50, overlaps ib_post!)
            last_ctx_seq = df2_engine.launch_ctx16_async(t_tap, pos);

            if (!spin_wait_gtt_seq(&slot->seq_verify_done, t_ver, 500'000'000u)) {
                std::cerr << "[FAIL] DFlash2 verify timeout at round=" << rounds << "\n";
                return 1;
            }
            auto tv1 = std::chrono::steady_clock::now();
            sum_verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
            ++rounds;

            // 3. Greedy speculative accept (1..16 tokens)
            int acc = 1;
            for (int m = 0; m < 15; ++m) {
                if (slot->argmax[m] == slot->btoks[m + 1]) {
                    ++acc;
                } else {
                    break;
                }
            }
            for (int m = 0; m < acc && static_cast<int>(gen_ids.size()) < max_tokens; ++m) {
                gen_ids.push_back(slot->argmax[m]);
                history.push_back(slot->argmax[m]);
            }
            pos += acc;
            anchor_tok = slot->argmax[acc - 1];
        }
        auto td1_sp = std::chrono::steady_clock::now();
        const double sp_ms = std::chrono::duration<double, std::milli>(td1_sp - td0).count();
        const int sp_n = std::max(1, static_cast<int>(gen_ids.size()) - 1);
        std::cout << "  [KFD DFLASH2] rounds=" << rounds << " (copy=" << copy_rounds << ")"
                  << " | avg_accept=" << (static_cast<double>(sp_n) / std::max(1, rounds)) << " tok/r"
                  << " | " << (sp_ms / std::max(1, rounds)) << " ms/r"
                  << " (draft=" << (sum_draft_ms / std::max(1, rounds))
                  << " verify=" << (sum_verify_ms / std::max(1, rounds))
                  << " ctx=0.00 [ACE overlap])\n";
    } else {
        for (int g = 1; g < max_tokens; ++g) {
            next_tok = run_step(next_tok, pos++);
            if (next_tok < 0) return 1;
            gen_ids.push_back(next_tok);
        }
    }
    auto td1 = std::chrono::steady_clock::now();

    if (bench_v16 && gen_ids.size() >= 17) {
        // Verify M=16 Split-Tap StaticIB (ib_pre + ib_post) against M=1 AR reference tokens!
        for (int m = 0; m < 16; ++m) slot->btoks[m] = gen_ids[static_cast<size_t>(m)];
        slot->pos = verify_start_pos;
        std::atomic_thread_fence(std::memory_order_release);

        uint32_t tap_seq = slot->seq_tap_done;
        auto run_verify16 = [&]() -> double {
            const uint32_t t_tap = ++tap_seq;
            const uint32_t t_ver = ++step_seq;
            auto tv0 = std::chrono::steady_clock::now();
            cq_ring.submit_ib_step(ib_pre, tap_fva, t_tap, /*send_irq=*/false, 0u, /*flush_gl2=*/false);
            cq_ring.submit_ib_step(ib_post, fence_va, t_ver, /*send_irq=*/false, 0u, /*flush_gl2=*/true);
            if (!spin_wait_gtt_seq(&slot->seq_verify_done, t_ver, 500'000'000u)) {
                std::cerr << "[FAIL] Verify16 timeout (tap=" << slot->seq_tap_done
                          << "/" << t_tap << " ver=" << slot->seq_verify_done << "/" << t_ver << ")\n";
                return -1.0;
            }
            auto tv1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        };

        // Correctness check (1st run)
        const double first_ms = run_verify16();
        if (first_ms < 0.0) return 1;
        int exact_matches = 0;
        for (int m = 0; m < 16; ++m) {
            if (slot->argmax[m] == gen_ids[static_cast<size_t>(m + 1)]) ++exact_matches;
        }
        std::cout << "  [VERIFY16] Bit-exact vs M=1 AR: " << exact_matches << "/16"
                  << " (first=" << first_ms << " ms)\n";
        if (exact_matches < 16) {
            std::cout << "    ref :";
            for (int m = 0; m < 16; ++m) std::cout << " " << gen_ids[static_cast<size_t>(m + 1)];
            std::cout << "\n    got :";
            for (int m = 0; m < 16; ++m) std::cout << " " << slot->argmax[m];
            std::cout << "\n";
        }

        // Benchmark 11 rounds, report median & min
        std::vector<double> times;
        times.reserve(11);
        for (int r = 0; r < 11; ++r) {
            const double ms = run_verify16();
            if (ms < 0.0) return 1;
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        std::cout << "  [VERIFY16] 11 rounds: median=" << times[5]
                  << " ms/r | min=" << times.front() << " ms/r | max=" << times.back()
                  << " ms/r (HIP baseline=46.17 ms/r)\n";
    }

    const double pre_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const int dec_n = std::max(1, static_cast<int>(gen_ids.size()) - 1);
    std::cout << "  Prefill: " << prompt_ids.size() << " tok in " << pre_ms << " ms ("
              << (static_cast<double>(prompt_ids.size()) * 1000.0 / pre_ms) << " tok/s)\n";
    std::cout << "  Decode : " << dec_n << " tok in " << dec_ms << " ms ("
              << (static_cast<double>(dec_n) * 1000.0 / dec_ms) << " tok/s, "
              << (dec_ms / static_cast<double>(dec_n)) << " ms/tok)\n";
    std::cout << "  Token IDs:";
    for (size_t i = 0; i < std::min<size_t>(gen_ids.size(), 24); ++i) std::cout << " " << gen_ids[i];
    std::cout << "\n";

    const std::string decoded = tok.decode(gen_ids, /*include_special=*/false);
    std::cout << "  Output : " << decoded << "\n";

    df2_engine.destroy();
    drv.destroy_queue(*sq_res);
    drv.destroy_queue(*cq_res);
    arena.destroy(drv);
    reg.destroy(drv);
    return 0;
}
