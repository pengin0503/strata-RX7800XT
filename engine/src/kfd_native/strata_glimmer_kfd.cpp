#include "strata/common/gfx1101_projection.hpp"
#include "kfd_driver.hpp"
#include "kfd_model_contract.hpp"
#include "kfd_native_projection_manifest.hpp"
#include "kfd_native_layer_preflight.hpp"
#include "ffn_execution_plan.hpp"
#include "kfd_attention_plan.hpp"
#include "kfd_rope_phase.hpp"
#include "kfd_tree.hpp"
#include "kfd_round_yield.hpp"
#include "kfd_reasoning_guard.hpp"
#include "kfd_shared_row_attn.hpp"
#include "kfd_pf64_prefill.hpp"
#include "kfd_prefill_receipt.hpp"
#include "kfd_global_kv_2bit.hpp"
#include "kfd_single_shot_fp16_budget.hpp"
#include "kfd_df2_speculative.hpp"
#include "kfd_hsaco_registry.hpp"
#include "pm4_ib_engine.hpp"
#include "vram_allocator.hpp"
#include "kfd_sdma_pipeline.hpp"
#include "kfd_hetero_2gpu.hpp"
#include "hetero_lm_partition.hpp"
#include "ampere_ffn_experiments.hpp"
#include "kfd_hetero_codec_kv_estimate.hpp"
#include "kfd_http_server.hpp"
#include "kfd_batch.hpp"
#include "kfd_chat_park.hpp"
#include "../glimmer/glimmer_host_pool.hpp"
#include "../common/env_util.hpp"
#include "kfd_compressed_rollback.hpp"
#include "kfd_swa_checkpoint.hpp"

#include "glimmer_config.hpp"
#include "hip/glimmer_verify_w2_gfx1101.hpp"
#include "hip/glimmer_kv_batch.hpp"
#include "glimmer_chat_prompt.hpp"
#include "glimmer_tokenizer.hpp"
#include "glimmer_weight_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_serve_stop{false};
void handle_serve_signal(int) noexcept {
    g_serve_stop.store(true, std::memory_order_release);
}

using namespace strata::kfd;
using namespace strata::glimmer;

// Exact COv5 kernarg structs verified against glimmer_e2e_gfx1101.hsaco & glimmer_dflash2_gfx1101.hsaco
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

// Independent 56-byte ABI for the generic entry norm producer.
struct alignas(8) EntryNormArgs {
    uint64_t in, weight, f16, i8, scale;
    int32_t M,H;
    float eps;
    uint32_t reserved{0};
};
static_assert(sizeof(EntryNormArgs)==56);

struct alignas(8) F32HalfI8Args {
    uint64_t in,out,scale;
    int32_t M,K;
};
static_assert(sizeof(F32HalfI8Args)==32);

struct alignas(8) SiluHalfI8Args {
    uint64_t gate,up,out,scale;
    int32_t M,K;
};
static_assert(sizeof(SiluHalfI8Args)==40);

struct alignas(8) QuantizeF16ToI8Args {
    uint64_t d_x_f16;
    uint64_t d_q;
    uint64_t d_scale;
    int32_t  M;
    int32_t  K;
};
static_assert(sizeof(QuantizeF16ToI8Args) == 32);

using strata::gfx1101::GemvTile16Iq3I8Args;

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

using strata::gfx1101::WmmaIq3xxsI8Args;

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

using strata::gfx1101::WmmaIq3sI8Args;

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

using strata::gfx1101::GemmWmmaQ4kArgs;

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

using strata::gfx1101::GemmWmmaTile16Args;

struct alignas(8) GemmWmmaPairPf64Args {
    uint64_t d_w0;
    uint64_t d_w1;
    uint64_t d_x_f16;
    uint64_t d_y0_f32;
    uint64_t d_y1_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) GemmWmmaFusedGuPf64Args {
    uint64_t d_wg;
    uint64_t d_wu;
    uint64_t d_x_f16;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};



struct alignas(8) PostNormResNextNormBatchedF16Args {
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

struct alignas(8) W12GqaAttnPrefillArgs {
    uint64_t d_q;
    uint64_t d_gate;
    uint64_t d_k_f16;
    uint64_t d_v_f16;
    uint64_t d_k_q8;
    uint64_t d_v_q8;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  M;
    int32_t  start_pos;
    int32_t  is_swa;
    int32_t  swa_window;
    int32_t  kv_cap;
    int32_t  pad0;
    uint64_t d_pos_ptr;
    uint64_t d_out_q8;
    uint64_t d_out_q8_scale;
};
static_assert(sizeof(W12GqaAttnPrefillArgs) == 112);

using strata::gfx1101::GemvTile16KQuantArgs;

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

struct alignas(8) ReduceLmHeadArgmaxPairArgs {
    uint64_t d_part_val;
    uint64_t d_part_idx;
    int32_t  num_tiles;
    int32_t  pad0;
    uint64_t d_out_ids;
    uint64_t d_out_vals;
};
static_assert(sizeof(ReduceLmHeadArgmaxPairArgs) == 40);

struct alignas(8) LmHeadQ6kTo3BitArgs {
    uint64_t d_w_q6k;
    uint64_t d_w_3bit;
    int32_t  V;
    int32_t  K;
};
static_assert(sizeof(LmHeadQ6kTo3BitArgs) == 24);

struct alignas(8) LmHead3BitScreenArgs {
    uint64_t d_w_3bit;
    uint64_t d_xi8;
    uint64_t d_xscale;
    uint64_t d_hs_bmax;
    int32_t  M;
    int32_t  V;
    int32_t  K;
    int32_t  nb_v;
    float    output_mult;
    int32_t  pad0;
};
static_assert(sizeof(LmHead3BitScreenArgs) == 56);

struct alignas(8) LmHead3BitPickRowsArgs {
    uint64_t d_hs_bmax;
    uint64_t d_row_picks;
    int32_t  M;
    int32_t  nb_v;
    int32_t  hs_hot;
    int32_t  pad0;
};
static_assert(sizeof(LmHead3BitPickRowsArgs) == 32);

struct alignas(8) LmHead3BitDedupHotArgs {
    uint64_t d_row_picks;
    uint64_t d_unique_blocks;
    uint64_t d_unique_count;
    int32_t  total_picks;
    int32_t  nb_v;
    int32_t  max_unique;
    int32_t  pad0;
};
static_assert(sizeof(LmHead3BitDedupHotArgs) == 40);

struct alignas(8) LmHeadQ6kRefineArgmaxArgs {
    uint64_t d_w_q6k;
    uint64_t d_x_f16;
    uint64_t d_unique_blocks;
    uint64_t d_unique_count;
    uint64_t d_part_val;
    uint64_t d_part_idx;
    int32_t  M;
    int32_t  V;
    int32_t  K;
    int32_t  max_unique;
    float    output_mult;
    int32_t  pad0;
};
static_assert(sizeof(LmHeadQ6kRefineArgmaxArgs) == 72);

struct alignas(8) Pf64BatchedRmsNormArgs {
    uint64_t d_in;
    uint64_t d_w;
    uint64_t d_out;
    int32_t  rows;
    int32_t  H;
    float    eps;
};
static_assert(sizeof(Pf64BatchedRmsNormArgs) == 40);

struct alignas(8) Pf64BatchedQkNormRopeArgs {
    uint64_t d_q;
    uint64_t d_k;
    uint64_t d_v;
    uint64_t d_q_norm;
    uint64_t d_k_norm;
    uint64_t d_k_cache;
    uint64_t d_v_cache;
    uint64_t d_pos_base_ptr;
    int32_t  rows;
    int32_t  is_swa;
    int32_t  swa_cap;
    float    neg_log2_theta_div64;
    float    eps;
};
static_assert(sizeof(Pf64BatchedQkNormRopeArgs) == 88);

struct alignas(8) Pf64BatchedGqa16Args {
    uint64_t d_q;
    uint64_t d_gate;
    uint64_t d_k_cache;
    uint64_t d_v_cache;
    uint64_t d_out;
    uint64_t d_pos_base_ptr;
    int32_t  rows;
    int32_t  is_swa;
    int32_t  swa_window;
    int32_t  swa_cap;
};
static_assert(sizeof(Pf64BatchedGqa16Args) == 64);

struct LayerVram {
    KfdBuffer slab{};
    uint64_t attn_norm{0}, post_attn_norm{0}, ffn_norm{0}, post_ffw_norm{0};
    uint64_t attn_q_norm{0}, attn_k_norm{0};
    attention_plan::Layer attn{};
    uint64_t w_ffn_gate{0}, w_ffn_up{0}, w_ffn_down{0};
    ffn_plan::LocalFfn ffn{};
    uint64_t k_cache{0}, v_cache{0};

    bool attention_uses_i8() const noexcept { return needs_iq3_input(attn.q.wire,attn.k.wire,attn.v.wire,attn.gate.wire); }
    bool ffn_uses_i8() const noexcept { return ffn.gu.packed; }
};

} // namespace

int main(int argc, char** argv) {
    if(argc==2&&std::string_view(argv[1])=="--native-projection-capabilities") {
#if defined(STRATA_KFD_HAS_CUDA_SM86) && defined(STRATA_CUDA_SM86_Q4_0_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_Q4_0_FFN_IMPLEMENTED
        constexpr bool compiled_cuda_q4_0=true;
#else
        constexpr bool compiled_cuda_q4_0=false;
#endif
#if defined(STRATA_KFD_HAS_CUDA_SM86) && defined(STRATA_CUDA_SM86_Q8_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_Q8_FFN_IMPLEMENTED
        constexpr bool compiled_cuda_q8=true;
#else
        constexpr bool compiled_cuda_q8=false;
#endif
#if defined(STRATA_KFD_HAS_CUDA_SM86) && defined(STRATA_CUDA_SM86_IQ4_NL_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_IQ4_NL_FFN_IMPLEMENTED
        constexpr bool compiled_cuda_iq4_nl=true;
#else
        constexpr bool compiled_cuda_iq4_nl=false;
#endif
#if defined(STRATA_KFD_HAS_CUDA_SM86) && defined(STRATA_CUDA_SM86_Q4_1_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_Q4_1_FFN_IMPLEMENTED
        constexpr bool compiled_cuda_q4_1=true;
#else
        constexpr bool compiled_cuda_q4_1=false;
#endif
        write_native_projection_capabilities(std::cout,compiled_cuda_q4_0,compiled_cuda_q8,
            compiled_cuda_iq4_nl,compiled_cuda_q4_1);
        return 0;
    }

    std::string model_path = "/home/pengin0503/muse-glimmer-1.5/KLDQ-v4/Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_S.gguf";
    std::string df2_path   = "/home/pengin0503/muse-glimmer-1.5/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf";
    std::string hsaco_dir  = "build-kfd-native-hsaco/hsaco";
    std::string prompt     = "Explain the RDNA3 Wave32 architecture in 3 bullet points.";
    bool scalar_prefill = false;
    bool prefill16 = false;
    bool chat = false;
    bool no_reasoning_guard = false;
    bool reasoning_guard_tools = false;
    int32_t reasoning_guard_reserve = 384;
    bool bench_v16 = false;
    bool profile_v16 = false;
    bool profile_pf = false;
    bool profile_df2 = false;
    bool vram_kernargs = true;
    bool tree_mode = false;
    bool tree32_mode = false;
    bool linear_tree = false;
    bool dflash2_on        = false;
    int df2_shortlist      = kDraftRows; // Dynamic 48K shortlist (32K fixed + 16K dynamic = 49,152; 0 = full 202K)
    int max_tokens         = 64;
    int ctx_len            = 4096;
    int32_t max_prefill_m  = 0; // 0 = auto (512 for ctx<=32K, 128 for >32K, 64 for kv-2bit)
    bool kv_2bit           = false;
    bool fit_batch_kv = false;
    bool wmma_tail = false;
    const char* pf384_env = std::getenv("STRATA_KFD_PF384");
    bool enable_pf384 = (pf384_env != nullptr && std::string_view(pf384_env) == "1");
    const char* pf128_hot_env = std::getenv("STRATA_KFD_PF128_HOT");
    const bool enable_pf128_hot =
        pf128_hot_env != nullptr && std::string_view(pf128_hot_env) == "1";
    const char* prefill_cancel_env = std::getenv("STRATA_KFD_PREFILL_CANCEL");
    const bool enable_prefill_cancel =
        !(prefill_cancel_env != nullptr && std::string_view(prefill_cancel_env) == "0");
    const char* rotg4_fp16_env = std::getenv("STRATA_KFD_ROTG4_FP16_BUDGET");
    const bool enable_rotg4_fp16_budget =
        rotg4_fp16_env != nullptr && std::string_view(rotg4_fp16_env) == "1";
    const char* hetero_kv_env = std::getenv("STRATA_KFD_HETERO_CODEC_KV_ESTIMATE");
    const bool enable_hetero_codec_kv_estimate =
        hetero_kv_env != nullptr && std::string_view(hetero_kv_env) == "1";
    const char* rollback_env = std::getenv("STRATA_KFD_COMPRESSED_ROLLBACK");
    const bool enable_compressed_rollback =
        rollback_env != nullptr && std::string_view(rollback_env) == "1";
    const char* swa_ckpt_env = std::getenv("STRATA_KFD_SWA_CHECKPOINT");
    const bool enable_swa_checkpoint =
        swa_ckpt_env != nullptr && std::string_view(swa_ckpt_env) == "1";
    const char* system_prefix_env = std::getenv("STRATA_KFD_SYSTEM_PREFIX");
    const bool enable_system_prefix =
        system_prefix_env != nullptr && std::string_view(system_prefix_env) == "1";
    const char* gguf_mmap_parse_env = std::getenv("STRATA_KFD_GGUF_MMAP_PARSE");
    const bool enable_gguf_mmap_parse =
        gguf_mmap_parse_env != nullptr && std::string_view(gguf_mmap_parse_env) == "1";
    const bool enable_gguf_drop_cache =
        loader::gguf_drop_cache_enabled(std::getenv("STRATA_KFD_DROP_GGUF_CACHE"));
    const bool enable_stream_repack =
        repack_stream_enabled(std::getenv("STRATA_KFD_STREAM_REPACK"));
    const bool enable_direct_vram_load =
        direct_vram_load_enabled(std::getenv("STRATA_KFD_DIRECT_VRAM_LOAD"));
    const bool stage_stream_copy =
        staging_stream_copy_enabled(std::getenv("STRATA_KFD_STAGING_STREAM_COPY"));
    const auto staging_copy_threads =
        staging_copy_threads_from_env(std::getenv("STRATA_KFD_STAGING_COPY_THREADS"));
    const auto staging_slot_bytes =
        sdma_staging_slot_bytes_from_env(std::getenv("STRATA_KFD_SDMA_SLOT_MIB"));
    const auto repack_stream_slot_bytes =
        repack_stream_slot_bytes_from_env(std::getenv("STRATA_KFD_REPACK_STREAM_MIB"));
    const uint64_t staging_upload_max_gap =
        staging_gap_fill_enabled(std::getenv("STRATA_KFD_STAGING_GAP_FILL"))
            ? kStagingGapFillMaxBytes : 0ull;
    const bool zero_init = !skip_zero_alloc_enabled(std::getenv("STRATA_KFD_SKIP_ZERO_ALLOC"));
    const bool step_exit_gl2_flush =
        pm4::step_exit_gl2_flush_enabled(std::getenv("STRATA_KFD_SKIP_STEP_GL2_FLUSH"));
    bool disable_head_screen = false;
    int32_t hs_hot         = 16;
    uint32_t v16_sk_down   = 4u;
    uint32_t v16_sk_o      = 2u;
    bool gpu2_cuda         = false;
    bool gpu2_graph        = true;
    bool gpu2_auto         = false;
    uint32_t gpu2_split_blocks = 0u; // 0 = auto (speed-optimal or minimum for uncompressed FP16 KV)
    bool gpu2_fp16_d2h     = true;   // M>=16 verify/prefill D2H format (M=1 always uses exact FP32 D2H)
    std::string dump_logits_path;
    std::string batch_jsonl_path;
    std::string batch_out_path;
    bool serve_mode        = false;
    std::string serve_host = "127.0.0.1";
    uint16_t serve_port    = 8088u;
    bool dflash2_mode_explicit = false;
    bool skip_repack = false, probe_l0 = false;
    std::vector<std::filesystem::path> prompt_sources;

    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        // Reject malformed numeric options before allocating GPU state or benchmarking
        // a silently different configuration. from_chars also rejects trailing text.
        int32_t number = 0;
        const bool numeric = a == "--df2-shortlist" || a == "--port" || a == "--hs-hot" ||
            a == "--reasoning-guard-reserve" || a == "--v16-sk-down" || a == "--v16-sk-o" ||
            a == "--ffn-split-nv" || a == "--ctx" || a == "--max-tokens";
        if (numeric) {
            const std::string_view raw(i+1 < argc ? argv[i+1] : "");
            const auto parsed = std::from_chars(raw.data(), raw.data()+raw.size(), number);
            if (parsed.ec != std::errc{} || parsed.ptr != raw.data()+raw.size() || number < 0 ||
                (a == "--hs-hot" && !number)) {
                std::cerr << "[FAIL] Invalid integer for " << a << "\n";
                return 1;
            }
            ++i;
        }
        if (a == "--dflash2" && i + 1 < argc) {
            dflash2_mode_explicit = true;
            const std::string_view mode(argv[++i]);
            linear_tree = mode == "tree-chain";
            tree32_mode = mode == "tree32";
            tree_mode = linear_tree || mode == "tree" || tree32_mode;
            dflash2_on = tree_mode || mode == "on";
            if (!dflash2_on && mode != "off") {
                std::cerr << "Expected --dflash2 off|on|tree-chain|tree|tree32\n";
                return 1;
            }
        } else if ((a == "--dflash2-model" || a == "--dflash-model") && i + 1 < argc) {
            df2_path = argv[++i];
            if (!dflash2_mode_explicit) dflash2_on = true;
        } else if (a == "--df2-shortlist") {
            df2_shortlist = number;
        } else if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--host" && i + 1 < argc) {
            serve_host = argv[++i];
        } else if (a == "--port") {
            const int p = number;
            if (p < 1 || p > 65535) { std::cerr << "[FAIL] --port must be in 1..65535\n"; return 1; }
            serve_port = static_cast<uint16_t>(p);
        } else if (a == "--batch-jsonl" && i + 1 < argc) {
            batch_jsonl_path = argv[++i];
        } else if (a == "--batch-out" && i + 1 < argc) {
            batch_out_path = argv[++i];
        } else if (a == "--lora" && i + 1 < argc) {
            std::cerr << "[FAIL] --lora is not supported on strata-glimmer-kfd; refusing base-model substitution\n";
            return 1;
        }
        else if (a == "--fit-batch-kv") fit_batch_kv = true;
        else if (a == "--wmma-tail") wmma_tail = true;
        else if (a == "--pf384") enable_pf384 = true;
        else if (a == "--prefill1") scalar_prefill = true;
        else if (a == "--prefill16") prefill16 = true;
        else if (a == "--prefill32") max_prefill_m = 32;
        else if (a == "--prefill64") max_prefill_m = 64;
        else if (a == "--prefill128") max_prefill_m = 128;
        else if (a == "--prefill256") max_prefill_m = 256;
        else if (a == "--prefill512") max_prefill_m = 512;
        else if (a == "--gtt-kernargs") vram_kernargs = false;
        else if (a == "--kv-2bit") kv_2bit = true;
        else if (a == "--no-head-screen") disable_head_screen = true;
        else if (a == "--hs-hot") hs_hot = std::max(1, number);
        else if (a == "--chat") chat = true;
        else if (a == "--no-reasoning-guard") no_reasoning_guard = true;
        else if (a == "--reasoning-guard-tools") reasoning_guard_tools = true;
        else if (a == "--reasoning-guard-reserve") reasoning_guard_reserve = std::max(0, number);
        else if (a == "--bench-verify16") bench_v16 = true;
        else if (a == "--profile-v16") { profile_v16 = true; bench_v16 = true; }
        else if (a == "--profile-pf") { profile_pf = true; }
        else if (a == "--profile-df2") { profile_df2 = true; }
        else if (a == "--v16-sk-down") v16_sk_down = static_cast<uint32_t>(number);
        else if (a == "--v16-sk-o") v16_sk_o = static_cast<uint32_t>(number);
        else if (a == "--gpu2" && i + 1 < argc) {
            const std::string_view m2(argv[++i]);
            if (m2 == "cuda") { gpu2_cuda = true; gpu2_auto = false; }
            else if (m2 == "auto") { gpu2_cuda = true; gpu2_auto = true; }
            else if (m2 == "off") { gpu2_cuda = false; gpu2_auto = false; }
            else { std::cerr << "Expected --gpu2 off|cuda|auto\n"; return 1; }
        } else if (a == "--ffn-split-nv") {
            gpu2_split_blocks = static_cast<uint32_t>(std::max(0, number));
            if (gpu2_split_blocks > 0u) { gpu2_cuda = true; gpu2_auto = false; }
        } else if (a == "--gpu2-no-graph") {
            gpu2_graph = false;
        } else if (a == "--gpu2-fp32-d2h") {
            gpu2_fp16_d2h = false;
        } else if (a == "--gpu2-fp16-d2h") {
            gpu2_fp16_d2h = true;
        } else if (a == "--dump-logits" && i + 1 < argc) {
            dump_logits_path = argv[++i];
        }
        else if ((a == "-m" || a == "--model") && i + 1 < argc) model_path = argv[++i];
        else if (a == "--hsaco-dir" && i + 1 < argc) hsaco_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--prompt-file" && i + 1 < argc) {
            prompt_sources.emplace_back(argv[++i]);
            std::ifstream pfs(prompt_sources.back(), std::ios::binary);
            if (!pfs) { std::cerr << "[FAIL] Cannot open --prompt-file\n"; return 1; }
            prompt.assign(std::istreambuf_iterator<char>(pfs), std::istreambuf_iterator<char>());
        }
        else if (a == "--max-tokens") max_tokens = number;
        else if (a == "--ctx") ctx_len = number;
        else if (a == "--probe-layer0") probe_l0 = true;
        else if (a == "--skip-repack") skip_repack = true;
        else {
            std::cerr << "[FAIL] Unknown or incomplete option: " << a << "\n";
            return 1;
        }
    }

    const bool multi_req_mode = serve_mode || !batch_jsonl_path.empty();
    std::ifstream batch_file;
    if (!batch_jsonl_path.empty()) {
        if (serve_mode) {
            std::cerr << "[FAIL] --serve and --batch-jsonl are different execution modes\n";
            return 1;
        }
        batch_file.open(batch_jsonl_path);
        if (!batch_file) {
            std::cerr << "[FAIL] Cannot open --batch-jsonl input: " << batch_jsonl_path << "\n";
            return 1;
        }
    }
    const auto aliases_input = [&](const std::filesystem::path& out, const char* option) {
        auto aliases=[&](const std::filesystem::path& in) {
            std::error_code ec;
            if(in.empty() || !std::filesystem::equivalent(in,out,ec))return false;
            std::cerr<<"[FAIL] "<<option<<" aliases input: "<<in<<"\n";
            return true;
        };
        return aliases(model_path)||aliases(df2_path)||aliases(batch_jsonl_path)||
            std::any_of(prompt_sources.begin(),prompt_sources.end(),aliases);
    };
    if (!dump_logits_path.empty()) {
        if (multi_req_mode) {
            std::cerr << "[FAIL] --dump-logits requires single-prompt mode\n";
            return 1;
        }
        if(aliases_input(dump_logits_path,"--dump-logits"))return 1;
    }
    if (!batch_out_path.empty()) {
        if (serve_mode || batch_jsonl_path.empty()) {
            std::cerr << "[FAIL] --batch-out requires --batch-jsonl without --serve\n";
            return 1;
        }
        if(aliases_input(batch_out_path,"--batch-out"))return 1;
    }
    if (fit_batch_kv && (serve_mode || batch_jsonl_path.empty() || kv_2bit)) {
        std::cerr << "[FAIL] --fit-batch-kv requires --batch-jsonl with FP16 KV and no --serve\n";
        return 1;
    }
    if (skip_repack && dflash2_on) {
        std::cerr << "[FAIL] --skip-repack would skip loading the DFlash-2 drafter\n";
        return 1;
    }
    if (multi_req_mode && bench_v16) {
        std::cerr << "[FAIL] --bench-verify16 and --profile-v16 require a single prompt\n";
        return 1;
    }
    if (serve_mode && dflash2_on && !dflash2_mode_explicit) {
        tree_mode = true; // Interactive server defaults to GPU Adaptive Tree + Suffix Hybrid
    }
    const bool row_prefill = !scalar_prefill && !prefill16;
    if (max_prefill_m == 0) {
        max_prefill_m = kv_2bit ? 64 : (ctx_len <= 32768 ? 512 : 128);
    }
    if (wmma_tail && (!tree_mode || tree32_mode || !row_prefill || max_prefill_m < 64 || kv_2bit || gpu2_cuda)) {
        std::cerr << "[FAIL] --wmma-tail requires --gpu2 off, FP16 KV, --dflash2 tree or tree-chain and PF64+\n";
        return 1;
    }
    if (scalar_prefill && prefill16) {
        std::cerr << "[FAIL] Choose one prefill mode\n";
        return 1;
    }
    // These modes write a 16-row control slot. A tree32 IB reads a separate
    // 32-row slot, so accepting either combination would consume stale IDs.
    if (tree32_mode && (prefill16 || bench_v16)) {
        std::cerr << "[FAIL] --dflash2 tree32 cannot use --prefill16, --bench-verify16 or --profile-v16. "
                     "Use --dflash2 tree for the 16-row path.\n";
        return 1;
    }
    if (max_tokens < 1 || ctx_len < 1 || max_tokens > ctx_len) {
        std::cerr << "[FAIL] Require 1 <= --max-tokens <= --ctx\n";
        return 1;
    }
    auto t_start = std::chrono::steady_clock::now();
#if !STRATA_HAS_LINUX_KFD_IOCTL_H
    (void)probe_l0; (void)vram_kernargs; (void)t_start; (void)row_prefill; (void)max_prefill_m; (void)kv_2bit; (void)disable_head_screen; (void)hs_hot;
    (void)no_reasoning_guard; (void)reasoning_guard_tools; (void)reasoning_guard_reserve;
    (void)chat; (void)bench_v16; (void)profile_v16; (void)profile_pf; (void)profile_df2; (void)v16_sk_down; (void)v16_sk_o; (void)tree_mode; (void)tree32_mode; (void)linear_tree;
    (void)dflash2_on; (void)df2_shortlist; (void)model_path; (void)df2_path;
    (void)gpu2_cuda; (void)gpu2_auto; (void)gpu2_split_blocks; (void)gpu2_fp16_d2h; (void)gpu2_graph;
    (void)serve_mode; (void)serve_host; (void)serve_port; (void)dflash2_mode_explicit;
    (void)enable_swa_checkpoint;
    (void)enable_system_prefix;
    (void)batch_jsonl_path; (void)batch_out_path; (void)multi_req_mode;
    (void)hsaco_dir; (void)prompt;
    (void)staging_copy_threads;
    (void)staging_slot_bytes;
    (void)repack_stream_slot_bytes;
    (void)step_exit_gl2_flush;
    std::cerr << "[SKIP] Built without Linux KFD ioctl headers (CPU-only CI build)\n";
    return 0;
#else

    // Experimental load-time paths (default OFF):
    //   STRATA_KFD_STREAM_REPACK=1 streams each repacked matrix through two
    //   small VRAM slots and lets the tile-SOA kernel write the final slab.
    //   STRATA_KFD_DIRECT_VRAM_LOAD=1 writes target/head slabs and drafter
    //   bytes from the host directly through their CPU mapping (ReBAR),
    //   skipping GTT staging and SDMA for those bytes. With STREAM_REPACK=1
    //   the streaming slots are written the same way.
    const bool stream_repack = enable_stream_repack && !skip_repack;
    const bool direct_vram_load =
        direct_vram_load_active(enable_direct_vram_load, stream_repack);
    // The streaming path keeps its final weight slabs GPU-written; the
    // default path writes the final slabs directly from host memory.
    const bool direct_slab_host = direct_vram_load && !stream_repack;
    if (enable_stream_repack && !stream_repack) {
        std::cerr << "[WARN] STRATA_KFD_STREAM_REPACK=1 not used with --skip-repack;"
                  << " using the default load path\n";
    }
    if (!staging_copy_threads) {
        std::cerr << "[FAIL] STRATA_KFD_STAGING_COPY_THREADS must be an integer in [1, "
                  << kMaxStagingCopyThreads << "]\n";
        return 1;
    }
    if (*staging_copy_threads > 1u) {
        std::cout << "[KFD STAGING COPY] host copy threads=" << *staging_copy_threads
                  << " (chunks >= " << (kMinThreadedStageCopyBytes >> 10) << " KiB)\n";
    }
    if (!staging_slot_bytes) {
        std::cerr << "[FAIL] STRATA_KFD_SDMA_SLOT_MIB must be a power of two in ["
                  << (kMinStagingSlotBytes >> 20) << ", "
                  << (kMaxStagingSlotBytes >> 20) << "]\n";
        return 1;
    }
    if (*staging_slot_bytes != SdmaDoubleBufferPlan::kSlotBytes) {
        std::cout << "[KFD STAGING] slot=" << (*staging_slot_bytes >> 20)
                  << " MiB x2 (default 16 MiB x2)\n";
    }
    if (!repack_stream_slot_bytes) {
        std::cerr << "[FAIL] STRATA_KFD_REPACK_STREAM_MIB must be a power of two in ["
                  << (kMinRepackStreamSlotBytes >> 20) << ", "
                  << (kMaxRepackStreamSlotBytes >> 20) << "]\n";
        return 1;
    }
    if (stream_repack && *repack_stream_slot_bytes != kRepackStreamSlotBytes) {
        std::cout << "[KFD STREAM REPACK] slot=" << (*repack_stream_slot_bytes >> 20)
                  << " MiB x2 (default 32 MiB x2)\n";
    }

    const auto park_mib = chat_park_mib(serve_mode ? std::getenv("STRATA_KFD_CHAT_CACHE_MIB") : nullptr);
    if (!park_mib) {
        std::cerr << "[FAIL] STRATA_KFD_CHAT_CACHE_MIB must be an integer in [0, 1024]\n";
        return 1;
    }
    const auto park_slots = chat_park_slots(serve_mode ? std::getenv("STRATA_KFD_CHAT_CACHE_SLOTS") : nullptr);
    if (!park_slots) {
        std::cerr << "[FAIL] STRATA_KFD_CHAT_CACHE_SLOTS must be an integer in [1, 16]\n";
        return 1;
    }

    // One mapped inode supplies both tokenizer and weight directory. Declare
    // owners before the worker so all failure exits join before unmapping.
    std::string err;
    loader::MappedGgufFile mapped;
    loader::GlimmerModelWeightMap wmap;
    if(!mapped.open(model_path,true,&err)){
        std::cerr<<"[FAIL] MappedGgufFile::open: "<<err<<"\n";return 1;
    }
    // Default-OFF load-time overlap: parse the tokenizer from mapped GGUF bytes on
    // a worker thread while the KFD driver, HSACO images and target weights
    // load. Only multi-request runs without --fit-batch-kv can defer tokenizer
    // use past the weight upload; other modes join immediately after weights.
    tokenizer::AsyncGgufTokenizerLoader async_tokenizer;
    bool async_tokenizer_pending = false;
    if (tokenizer::overlap_tokenizer_load_enabled(std::getenv("STRATA_KFD_OVERLAP_TOKENIZER"))) {
        tokenizer::TokenizerLimits tlim{};
        async_tokenizer_pending = async_tokenizer.start_bytes(mapped.bytes(), tlim);
        if (async_tokenizer_pending) {
            std::cout << "[KFD] Tokenizer load overlapped with startup\n";
        }
    }

    // 1. Open RX 7800 XT directly via /dev/kfd (0 HIP, 0 ROCr)
    auto drv_res = KfdDriver::open();
    if (!drv_res) {
        std::cerr << "[FAIL] KfdDriver::open: " << drv_res.error().message << "\n";
        return 1;
    }
    auto& drv = **drv_res;
    const uint64_t amd_cap = drv.vram_cap_bytes();
    std::cout << "[KFD] VRAM budget=" << (amd_cap >> 20) << " MiB after "
              << (drv.resident_bytes() >> 20) << " MiB resident at startup\n";

    // 2. Load offline gfx1101 .hsaco ELFs
    HsacoRegistry reg;
    auto n_e2e = reg.load_file(drv, hsaco_dir + "/glimmer_e2e_gfx1101.gfx1101.hsaco");
    auto n_df2 = reg.load_file(drv, hsaco_dir + "/" + kNativeQ8.dependency_hsaco);
    if (!n_e2e || !n_df2) {
        std::cerr << "[FAIL] Failed to load offline .hsaco files from " << hsaco_dir << "\n";
        return 1;
    }
    const auto n_attn = reg.load_file(drv, hsaco_dir + "/glimmer_attention_gfx1101.gfx1101.hsaco");
    const bool has_attn_hsaco = static_cast<bool>(n_attn);
    const char* half_only_norm_flag=std::getenv("STRATA_KFD_POSTNORM_HALF_I8_ONLY");
    const bool half_only_norm_requested=half_only_norm_flag&&std::strcmp(half_only_norm_flag,"1")==0;
    const char* entry_norm_flag=std::getenv("STRATA_KFD_ENTRY_NORM");
    const bool entry_norm_requested=entry_norm_flag&&std::strcmp(entry_norm_flag,"1")==0;
    const char* f32_half_i8_flag=std::getenv("STRATA_KFD_F32_HALF_I8");
    const bool f32_half_i8_requested=f32_half_i8_flag&&std::strcmp(f32_half_i8_flag,"1")==0;
    const char* silu_half_i8_flag=std::getenv("STRATA_KFD_SILU_HALF_I8");
    const bool silu_half_i8_requested=silu_half_i8_flag&&std::strcmp(silu_half_i8_flag,"1")==0;
    const char* rope_phase_flag=std::getenv("STRATA_KFD_ROPE_PHASE");
    const bool rope_phase_requested=rope_phase_flag&&std::strcmp(rope_phase_flag,"1")==0;
    const char* qk_cache_only_flag=std::getenv("STRATA_KFD_QKNORM_CACHE_ONLY");
    const bool qk_cache_only_requested=qk_cache_only_flag&&std::strcmp(qk_cache_only_flag,"1")==0;
    const char* prefix_kv_only_flag=std::getenv("STRATA_KFD_PREFIX_KV_ONLY");
    const bool prefix_kv_only_requested=prefix_kv_only_flag&&std::strcmp(prefix_kv_only_flag,"1")==0;
    bool has_native_norm=false;
    if(half_only_norm_requested||entry_norm_requested||f32_half_i8_requested||silu_half_i8_requested||
       rope_phase_requested||qk_cache_only_requested||prefix_kv_only_requested) {
        const auto n_norm=reg.load_file(drv,hsaco_dir+"/glimmer_native_norm_gfx1101.gfx1101.hsaco");
        has_native_norm=static_cast<bool>(n_norm);
    }

    const char* rotg4_prepared_env=std::getenv("STRATA_KFD_ROTG4_PREPARED_Q");
    const bool rotg4_prepared_requested=rotg4_prepared_env&&std::strcmp(rotg4_prepared_env,"1")==0;
    const bool has_rotg4_prepared=rotg4_prepared_requested&&has_attn_hsaco&&static_cast<bool>(
        reg.load_file(drv,hsaco_dir+"/glimmer_rotg4_prepared_gfx1101.gfx1101.hsaco"));

    const char* rotg4_pair_env=std::getenv("STRATA_KFD_ROTG4_TREE_PAIR");
    const bool rotg4_pair_requested=rotg4_pair_env&&std::strcmp(rotg4_pair_env,"1")==0;
    const bool has_rotg4_pair=rotg4_pair_requested&&has_attn_hsaco&&static_cast<bool>(
        reg.load_file(drv,hsaco_dir+"/glimmer_rotg4_tree_pair_gfx1101.gfx1101.hsaco"));

    const char* q8_proj_env=std::getenv(kNativeQ8.enable_env);
    const bool q8_proj_requested=q8_proj_env&&std::strcmp(q8_proj_env,"1")==0;
    const bool has_q8_projection=q8_proj_requested&&!skip_repack&&static_cast<bool>(
        reg.load_file(drv,hsaco_dir+"/"+kNativeQ8.projection_hsaco));

    const char* q4_0_proj_env=std::getenv(kNativeQ4_0.enable_env);
    const bool q4_0_proj_requested=q4_0_proj_env&&std::strcmp(q4_0_proj_env,"1")==0;
    const bool has_q4_0_projection=q4_0_proj_requested&&!skip_repack&&static_cast<bool>(
        reg.load_file(drv,hsaco_dir+"/"+kNativeQ4_0.projection_hsaco));

    const char* iq4_nl_proj_env=std::getenv(kNativeIq4Nl.enable_env);
    const bool iq4_nl_proj_requested=iq4_nl_proj_env&&std::strcmp(iq4_nl_proj_env,"1")==0;
    const bool has_iq4_nl_projection=iq4_nl_proj_requested&&!skip_repack&&static_cast<bool>(
        reg.load_file(drv,hsaco_dir+"/"+kNativeIq4Nl.projection_hsaco));

    const char* q4_1_proj_env=std::getenv(kNativeQ4_1.enable_env);
    const bool q4_1_proj_requested=q4_1_proj_env&&std::strcmp(q4_1_proj_env,"1")==0;
    const bool has_q4_1_projection=q4_1_proj_requested&&!skip_repack&&static_cast<bool>(
        reg.load_file(drv,hsaco_dir+"/"+kNativeQ4_1.projection_hsaco));

    const char* block32_m1_env=std::getenv(kBlock32M1Flag);
    const bool block32_m1_requested=block32_m1_env&&std::strcmp(block32_m1_env,"1")==0;
    const bool has_block32_m1=block32_m1_requested&&(has_q8_projection||has_q4_0_projection)&&
        static_cast<bool>(reg.load_file(drv,hsaco_dir+"/"+kBlock32M1Hsaco));

    const char* block32_gu_env=std::getenv("STRATA_KFD_BLOCK32_FUSED_GU");
    const bool block32_gu_requested=block32_gu_env&&std::strcmp(block32_gu_env,"1")==0;
    const bool has_block32_gu=block32_gu_requested&&
        (has_q8_projection||has_q4_0_projection||has_iq4_nl_projection||has_q4_1_projection)&&
        static_cast<bool>(reg.load_file(drv,hsaco_dir+"/glimmer_block32_gu_gfx1101.gfx1101.hsaco"));

    const bool lazy_verify_resources = []{
        const char* v=std::getenv("STRATA_KFD_LAZY_VERIFY_RESOURCES");
        return v&&std::string_view(v)=="1";
    }();
    const bool need_verify_ibs=!lazy_verify_resources||dflash2_on||bench_v16||prefill16;
    const bool need_taps=!lazy_verify_resources||dflash2_on;
    // Resolve all required production Glimmer kernels (all verified 0-scratch & Wave32)
    const auto* k_rmsnorm    = reg.find("14rmsnorm_kernelEPKfS4_Pfif.kd");
    const auto* k_f32_to_f16 = reg.find("17f32_to_f16_kernelEPKfPti.kd");
    const auto* k_post_f16   = reg.find("34post_norm_res_next_norm_f16_kernel");

    const auto* k_qknorm     = reg.find("35qknorm_rope_kvstore_indirect_kernel");
    const auto* k_gqa16      = reg.find("32gqa16_attn_gated_indirect_kernel");
    const auto* k_gqa_fused  = reg.find("36gqa_attn_causal_gated_batched_kernel");
    const auto* k_gqa_vec4   = reg.find("28gqa16_swa_verify_vec4_kernel");
    const auto* k_pf64_rmsnorm = reg.find("glimmer_pf64_batched_rmsnorm_kernel");
    const auto* k_pf64_qknorm  = reg.find("glimmer_pf64_batched_qknorm_rope_kernel");
    const auto* k_pf64_gqa16   = reg.find("glimmer_pf64_batched_gqa16_kernel");
    const auto* k_w12_attn_f16 = reg.find("27w12_gqa_attn_prefill_kernelILb0E");
    const auto* k_wmma_iq3s_pf64     = reg.find("40gemm_wmma_iq3s_tile16_f16_prefill_kernelILi64ELi128E");
    const auto* k_wmma_iq3s_pf128_128= reg.find("40gemm_wmma_iq3s_tile16_f16_prefill_kernelILi128ELi128E");
    const auto* k_wmma_iq3s_pf128_256= reg.find("40gemm_wmma_iq3s_tile16_f16_prefill_kernelILi128ELi256E");
    const auto* k_wmma_iq3s_gu64     = reg.find("40gemm_wmma_iq3s_fused_gu_silu_pf64_kernelILi64ELi128E");
    const auto* k_wmma_iq3s_gu64_256 = reg.find("40gemm_wmma_iq3s_fused_gu_silu_pf64_kernelILi64ELi256E");
    const auto* k_wmma_gu128_xx_256  = reg.find("40gemm_wmma_iq3_fused_gu_silu_pf128_kernelILb1ELb1ELi256E");
    const auto* k_wmma_gu128_ss_256  = reg.find("40gemm_wmma_iq3_fused_gu_silu_pf128_kernelILb0ELb0ELi256E");
    const auto* k_wmma_gu128_xs_256  = reg.find("40gemm_wmma_iq3_fused_gu_silu_pf128_kernelILb1ELb0ELi256E");
    const auto* k_wmma_gu128_q44_256 = reg.find("39gemm_wmma_qk_fused_gu_silu_pf128_kernelILb0ELb0ELi256E");
    const auto* k_wmma_gu128_q55_256 = reg.find("39gemm_wmma_qk_fused_gu_silu_pf128_kernelILb1ELb1ELi256E");
    const auto* k_wmma_gu128_q45_256 = reg.find("39gemm_wmma_qk_fused_gu_silu_pf128_kernelILb0ELb1ELi256E");
    const auto* k_wmma_gu128_q54_256 = reg.find("39gemm_wmma_qk_fused_gu_silu_pf128_kernelILb1ELb0ELi256E");
    const auto* k_post_b_f16         = reg.find("42post_norm_res_next_norm_batched_f16_kernelEPfPKfS5_S5_S3_Ptiff.kd");
    const auto* k_wmma_xxs_pf64      = reg.find("31gemm_wmma_iq3xxs_pf64_w2_kernelILi64ELb1ELb0ELb0E");
    const auto* k_wmma_xxs_pair64    = reg.find("36gemm_wmma_iq3xxs_pair_pf64_w2_kernelILi64ELb1ELb0ELb0E");
    const auto* k_wmma_xxs_gu64      = reg.find("45gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2_kernelILi64ELb1ELb0ELb0E");
    const auto* k_wmma_xxs_xor128_128= reg.find("28gemm_wmma_iq3xxs_pf64_kernelILb1ELb0ELi128ELb1ELi128E");
    const auto* k_wmma_xxs_xor128_256= reg.find("28gemm_wmma_iq3xxs_pf64_kernelILb1ELb0ELi128ELb1ELi256E");
    const auto* k_wmma_q4k_pf        = reg.find("20gemm_wmma_q4k_kernelILi2ELb1ELb0ELb0ELi128E");
    const auto* k_wmma_q4k_xor256    = reg.find("20gemm_wmma_q4k_kernelILi2ELb1ELb0ELb1ELi256E");
    const auto* k_wmma_q4k_pf128_128 = reg.find("33gemm_wmma_q4k_tile16_pf128_kernelILi128E");
    const auto* k_wmma_q4k_pf128_256 = reg.find("33gemm_wmma_q4k_tile16_pf128_kernelILi256E");
    const auto* k_wmma_q5k_pf        = reg.find("31gemm_wmma_q5k_tile16_f16_kernelILi2E");
    const auto* k_wmma_q5k_pf128_128 = reg.find("33gemm_wmma_q5k_tile16_pf128_kernelILi128E");
    const auto* k_wmma_q5k_pf128_256 = reg.find("33gemm_wmma_q5k_tile16_pf128_kernelILi256E");
    const auto* k_wmma_q6k_pf        = reg.find("31gemm_wmma_q6k_tile16_f16_kernelILi2E");
    const auto* k_wmma_q6k_pf128_128 = reg.find("33gemm_wmma_q6k_tile16_pf128_kernelILi128E");
    const auto* k_wmma_q6k_pf128_256 = reg.find("33gemm_wmma_q6k_tile16_pf128_kernelILi256E");
    const bool has_wmma_pf_kernels =
        k_w12_attn_f16 && k_wmma_iq3s_pf64 && k_wmma_xxs_pf64 &&
        k_wmma_xxs_gu64 && k_wmma_q4k_pf && k_wmma_q5k_pf && k_wmma_q6k_pf && k_pf64_qknorm;
    const auto* k_sr_split = has_attn_hsaco ? reg.find("glimmer_shared_row_attn_split64_f16_kernel") : nullptr;
    const auto* k_sr_m1 = has_attn_hsaco ? reg.find("glimmer_shared_row_attn_split64_m1_kernel") : nullptr;
    const char* shared_row_m1_flag=std::getenv("STRATA_KFD_SHARED_ROW_M1");
    const bool shared_row_m1_requested=shared_row_m1_flag && std::strcmp(shared_row_m1_flag,"1")==0;
    const bool shared_row_m1_ready=shared_row_m1_requested && k_sr_m1 && k_sr_m1->wave32 &&
        !k_sr_m1->private_segment_fixed_size && k_sr_m1->group_segment_fixed_size<=32768u &&
        k_sr_m1->kernarg_size==sizeof(SharedRowAttnSplitArgs);
    if(shared_row_m1_requested&&!shared_row_m1_ready)
        std::cerr<<"[WARN] M1 shared-row kernel unavailable, retaining original split kernel\n";
    const auto* k_sr_combine = has_attn_hsaco ? reg.find("glimmer_shared_row_attn_combine_gate_kernel") : nullptr;
    const auto* k_sr_wave4 = has_attn_hsaco ? reg.find("glimmer_shared_row_attn_combine_gate_wave4_kernel") : nullptr;
    const char* sr_wave4_flag=std::getenv("STRATA_KFD_SHARED_ROW_WAVE4");
    const bool sr_wave4_requested=sr_wave4_flag&&std::strcmp(sr_wave4_flag,"1")==0;
    const bool sr_wave4_ready=sr_wave4_requested && k_sr_wave4 && k_sr_wave4->wave32 &&
        !k_sr_wave4->private_segment_fixed_size && !k_sr_wave4->group_segment_fixed_size &&
        k_sr_wave4->kernarg_size==sizeof(SharedRowAttnCombineArgs);
    if(sr_wave4_requested&&!sr_wave4_ready)
        std::cerr<<"[WARN] Shared-row wave4 combine unavailable, retaining original combine kernel\n";
    const char* direct_sr_flag = std::getenv("STRATA_KFD_SHARED_ROW_DIRECT_F16");
    const bool direct_sr_requested = direct_sr_flag && std::strcmp(direct_sr_flag,"1")==0;
    const auto* k_sr_packed = has_attn_hsaco ? reg.find("glimmer_shared_row_attn_combine_gate_i8_kernel") : nullptr;
    const char* sr_packed_flag = std::getenv("STRATA_KFD_SHARED_ROW_PACKED_I8");
    const bool sr_packed_requested = sr_packed_flag && std::strcmp(sr_packed_flag,"1")==0;
    const bool sr_packed_ready = sr_packed_requested && k_sr_packed && k_sr_packed->wave32 &&
        !k_sr_packed->private_segment_fixed_size && !k_sr_packed->group_segment_fixed_size &&
        k_sr_packed->kernarg_size==sizeof(SharedRowAttnCombineI8Args);
    if(sr_packed_requested&&!sr_packed_ready)
        std::cerr<<"[WARN] Packed shared-row combine unavailable, retaining original output route\n";
    const bool has_shared_row_kernels =
        (k_sr_split != nullptr) && (k_sr_combine != nullptr) &&
        (k_sr_split->private_segment_fixed_size == 0u) &&
        (k_sr_combine->private_segment_fixed_size == 0u);
    const auto* k_kv2b_evict = (kv_2bit && has_attn_hsaco) ? reg.find("glimmer_kv_evict_fp16_to_2bit_kernel") : nullptr;
    const auto* k_kv2b_attn  = (kv_2bit && has_attn_hsaco) ? reg.find("glimmer_gqa16_global_2bit_rows_kernel") : nullptr;
    const auto* k_rotg4_evict = (kv_2bit && has_attn_hsaco) ? reg.find("glimmer_kv_evict_fp16_to_rotg4_kernel") : nullptr;
    const auto* k_rotg4_attn  = (kv_2bit && has_attn_hsaco) ? reg.find("glimmer_gqa16_global_rotg4_rows_kernel") : nullptr;
    const auto* k_rotg4_split_p1 = (kv_2bit && has_attn_hsaco) ? reg.find("glimmer_gqa16_global_rotg4_splitk_p1_kernel") : nullptr;
    const auto* k_rotg4_split_p2 = (kv_2bit && has_attn_hsaco) ? reg.find("glimmer_gqa16_global_rotg4_splitk_p2_kernel") : nullptr;
    const auto* k_rotg4_prepare_q=has_rotg4_prepared?
        reg.find("glimmer_rotg4_prepare_query_kernel"):nullptr;
    const auto* k_rotg4_prepared_p1=has_rotg4_prepared?
        reg.find("glimmer_gqa16_global_rotg4_splitk_prepared_p1_kernel"):nullptr;
    const auto valid_native_variant=[](const elf::ResolvedKernel* k,size_t bytes) {
        return k&&k->wave32&&!k->private_segment_fixed_size&&!k->kernarg_preload&&
            k->kernarg_size==bytes&&k->group_segment_fixed_size<=32768u;
    };
    const bool rotg4_prepared_ready=valid_native_variant(k_rotg4_prepare_q,sizeof(kv2bit::PrepareRotG4QArgs))&&
        valid_native_variant(k_rotg4_prepared_p1,sizeof(kv2bit::Gqa16GlobalRotG4SplitP1Args)+sizeof(elf::Cov5ImplicitArgs));
    const auto* k_rotg4_pair_p2=has_rotg4_pair?
        reg.find("glimmer_gqa16_global_rotg4_splitk_tree_pair_p2_kernel"):nullptr;
    const bool rotg4_pair_ready=valid_native_variant(k_rotg4_pair_p2,sizeof(kv2bit::Gqa16GlobalRotG4SplitP2Args));
    const bool use_rotg4 = kv_2bit && k_rotg4_evict && k_rotg4_attn &&
                           static_cast<uint32_t>(ctx_len) <= kv2bit::RotG4KvLayout::kMaxCtx;
    const char* rotg4_legacy_env = std::getenv("STRATA_KFD_ROTG4_LEGACY");
    const bool force_rotg4_legacy = rotg4_legacy_env && rotg4_legacy_env[0] == '1';
    bool use_rotg4_splitk = use_rotg4 && !force_rotg4_legacy &&
                            k_rotg4_split_p1 && k_rotg4_split_p2 &&
                            (k_rotg4_split_p1->private_segment_fixed_size == 0u) &&
                            (k_rotg4_split_p2->private_segment_fixed_size == 0u);
    if (kv_2bit && (!k_kv2b_evict || !k_kv2b_attn)) {
        std::cerr << "[FAIL] --kv-2bit requires offline glimmer_attention_gfx1101.gfx1101.hsaco built with STRATA_NATIVE_KFD_ONLY=1\n";
        return 1;
    }

    const auto* k_rep_iq3xxs = reg.find("31repack_iq3xxs_tile16_soa_kernel");
    const auto* k_rep_q4k    = reg.find("28repack_q4k_tile16_soa_kernel");
    const auto* k_rep_iq3s   = reg.find("29repack_iq3s_tile16_soa_kernel");
    const auto* k_rep_q5k    = reg.find("28repack_q5k_tile16_soa_kernel");
    const auto* k_rep_q6k    = reg.find("28repack_q6k_tile16_soa_kernel");
    const auto* k_rep_q8_0   = reg.find_in_module(kNativeQ8.dependency_hsaco,kNativeQ8.repack_symbol,true);

    const auto* k_q8_m16=has_q8_projection?reg.find_in_module(kNativeQ8.dependency_hsaco,kNativeQ8.m16_symbol):nullptr;
    const auto* k_q8_m32=has_q8_projection?reg.find_in_module(kNativeQ8.projection_hsaco,kNativeQ8.m32_symbol):nullptr;
    constexpr size_t q8_karg=sizeof(strata::gfx1101::GemmWmmaQ4kArgs)+sizeof(elf::Cov5ImplicitArgs);
    const bool q8_native_ready=valid_native_variant(k_q8_m16,q8_karg)&&
        valid_native_variant(k_q8_m32,q8_karg)&&
        valid_native_variant(k_rep_q8_0,sizeof(RepackTile16Args));
    if(q8_proj_requested&&!q8_native_ready)
        std::cerr<<"[WARN] Q8_0 target projection ABI/layout unavailable; Q8 target weights will be rejected\n";

    const auto* k_rep_q4_0=has_q4_0_projection?reg.find_in_module(kNativeQ4_0.projection_hsaco,kNativeQ4_0.repack_symbol):nullptr;
    const auto* k_q4_0_m16=has_q4_0_projection?reg.find_in_module(kNativeQ4_0.projection_hsaco,kNativeQ4_0.m16_symbol):nullptr;
    const auto* k_q4_0_m32=has_q4_0_projection?reg.find_in_module(kNativeQ4_0.projection_hsaco,kNativeQ4_0.m32_symbol):nullptr;
    const bool q4_0_native_ready=valid_native_variant(k_q4_0_m16,q8_karg)&&
        valid_native_variant(k_q4_0_m32,q8_karg)&&
        valid_native_variant(k_rep_q4_0,sizeof(RepackTile16Args));
    if(q4_0_proj_requested&&!q4_0_native_ready)
        std::cerr<<"[WARN] Q4_0 native projection ABI/layout unavailable; Q4_0 target weights will be rejected\n";
    const auto* k_rep_iq4_nl=has_iq4_nl_projection?reg.find_in_module(kNativeIq4Nl.projection_hsaco,kNativeIq4Nl.repack_symbol):nullptr;
    const auto* k_iq4_nl_m16=has_iq4_nl_projection?reg.find_in_module(kNativeIq4Nl.projection_hsaco,kNativeIq4Nl.m16_symbol):nullptr;
    const auto* k_iq4_nl_m32=has_iq4_nl_projection?reg.find_in_module(kNativeIq4Nl.projection_hsaco,kNativeIq4Nl.m32_symbol):nullptr;
    const bool iq4_nl_native_ready=valid_native_variant(k_iq4_nl_m16,q8_karg)&&
        valid_native_variant(k_iq4_nl_m32,q8_karg)&&valid_native_variant(k_rep_iq4_nl,sizeof(RepackTile16Args));
    if(iq4_nl_proj_requested&&!iq4_nl_native_ready)
        std::cerr<<"[WARN] IQ4_NL native projection ABI/layout unavailable; IQ4_NL target weights will be rejected\n";
    const auto* k_rep_q4_1=has_q4_1_projection?reg.find_in_module(kNativeQ4_1.projection_hsaco,kNativeQ4_1.repack_symbol):nullptr;
    const auto* k_q4_1_m16=has_q4_1_projection?reg.find_in_module(kNativeQ4_1.projection_hsaco,kNativeQ4_1.m16_symbol):nullptr;
    const auto* k_q4_1_m32=has_q4_1_projection?reg.find_in_module(kNativeQ4_1.projection_hsaco,kNativeQ4_1.m32_symbol):nullptr;
    const bool q4_1_native_ready=valid_native_variant(k_q4_1_m16,q8_karg)&&
        valid_native_variant(k_q4_1_m32,q8_karg)&&valid_native_variant(k_rep_q4_1,sizeof(RepackTile16Args));
    if(q4_1_proj_requested&&!q4_1_native_ready)
        std::cerr<<"[WARN] Q4_1 native projection ABI/layout unavailable; Q4_1 target weights will be rejected\n";
    const strata::gfx1101::NativeBlock32Caps block32_caps{q8_native_ready,q4_0_native_ready,
        iq4_nl_native_ready,q4_1_native_ready};
    const auto* q8_m1_candidate=has_block32_m1&&q8_native_ready?reg.find_in_module(kBlock32M1Hsaco,kQ8M1Direct):nullptr;
    const auto* q4_0_m1_candidate=has_block32_m1&&q4_0_native_ready?reg.find_in_module(kBlock32M1Hsaco,kQ4_0M1Direct):nullptr;
    const auto eligible_direct_m1=[&](const elf::ResolvedKernel* k){
        return valid_native_variant(k,q8_karg)&&k->group_segment_fixed_size==0u;
    };
    const auto* k_q8_m1=eligible_direct_m1(q8_m1_candidate)?q8_m1_candidate:nullptr;
    const auto* k_q4_0_m1=eligible_direct_m1(q4_0_m1_candidate)?q4_0_m1_candidate:nullptr;
    const auto* iq4_nl_m1_candidate=block32_m1_requested&&iq4_nl_native_ready?reg.find_in_module(kNativeIq4Nl.projection_hsaco,kIq4NlM1Direct):nullptr;
    const auto* q4_1_m1_candidate=block32_m1_requested&&q4_1_native_ready?reg.find_in_module(kNativeQ4_1.projection_hsaco,kQ4_1M1Direct):nullptr;
    const auto* k_iq4_nl_m1=eligible_direct_m1(iq4_nl_m1_candidate)?iq4_nl_m1_candidate:nullptr;
    const auto* k_q4_1_m1=eligible_direct_m1(q4_1_m1_candidate)?q4_1_m1_candidate:nullptr;
    const strata::gfx1101::KernelBank<const elf::ResolvedKernel*> block32_m1_bank{
        nullptr,nullptr,nullptr,nullptr,nullptr,k_q8_m1,k_q4_0_m1,k_iq4_nl_m1,k_q4_1_m1};
    const strata::gfx1101::KernelBank<const elf::ResolvedKernel*> block32_m16_bank{
        nullptr,nullptr,nullptr,nullptr,nullptr,k_q8_m16,k_q4_0_m16,k_iq4_nl_m16,k_q4_1_m16};

    using GuKernel=const elf::ResolvedKernel*;
    const auto resolve_block32_gu=[&](bool codec_ready,const char* name) {
        Block32GuKernels<GuKernel> ks{};
        if(!has_block32_gu||!codec_ready)return ks;
        const auto resolve=[&](const char* suffix,uint32_t exact_lds)->GuKernel {
            const auto* k=reg.find_in_module("glimmer_block32_gu_gfx1101.gfx1101.hsaco",std::string("glimmer_")+name+"_gu_"+suffix+"_kernel");
            return valid_native_variant(k,sizeof(Block32GuArgs))&&
                k->group_segment_fixed_size==exact_lds?k:nullptr;
        };
        ks.m16=resolve("m16",8448);ks.m32=resolve("m32",16896);ks.m1=resolve("m1_direct",0);
        return ks;
    };
    const strata::gfx1101::KernelBank<Block32GuKernels<GuKernel>> block32_gu_bank{
        {},{},{},{},{},resolve_block32_gu(q8_native_ready,"q8"),
        resolve_block32_gu(q4_0_native_ready,"q4_0"),
        resolve_block32_gu(iq4_nl_native_ready,"iq4_nl"),
        resolve_block32_gu(q4_1_native_ready,"q4_1")};
    if(block32_gu_requested&&!has_block32_gu)
        std::cerr<<"[WARN] Block32 fused gate/up unavailable; retaining separate projections\n";

    const auto* k_post_f16_i8 = reg.find("55post_norm_res_next_norm_batched_f16_i8_vec4_1024_kernel");
    const auto* k_post_half_only=half_only_norm_requested&&has_native_norm?reg.find("glimmer_postnorm_half_i8_only_kernel"):nullptr;
    const auto valid_half_only_norm=[](const elf::ResolvedKernel* k,size_t size) {
        return k&&k->wave32&&k->kernarg_size==size&&
            !k->private_segment_fixed_size&&k->group_segment_fixed_size<=32768u;
    };
    const bool half_only_norm_ready=valid_half_only_norm(k_post_half_only,sizeof(PostNormResNextNormF16I8Args));
    const auto* k_entry_norm_f16=entry_norm_requested&&has_native_norm?reg.find("glimmer_entry_norm_f16_kernel"):nullptr;
    const auto* k_entry_norm_i8=entry_norm_requested&&has_native_norm?reg.find("glimmer_entry_norm_i8_kernel"):nullptr;
    const bool entry_f16_ready=valid_half_only_norm(k_entry_norm_f16,sizeof(EntryNormArgs));
    const bool entry_i8_ready=valid_half_only_norm(k_entry_norm_i8,sizeof(EntryNormArgs));
    const auto* k_f32_half_i8=f32_half_i8_requested&&has_native_norm?reg.find("glimmer_f32_half_round_i8_kernel"):nullptr;
    const bool f32_half_i8_ready=valid_half_only_norm(k_f32_half_i8,sizeof(F32HalfI8Args));
    const auto* k_silu_half_i8=silu_half_i8_requested&&has_native_norm?reg.find("glimmer_silu_half_round_i8_kernel"):nullptr;
    const bool silu_half_i8_ready=valid_half_only_norm(k_silu_half_i8,sizeof(SiluHalfI8Args));
    const auto* k_rope_phase_build=rope_phase_requested&&has_native_norm?
        reg.find("glimmer_rope_phase_build_kernel"):nullptr;
    const auto* k_qk_shared_phase=rope_phase_requested&&has_native_norm?
        reg.find("glimmer_qknorm_rope_shared_phase_kernel"):nullptr;
    const bool rope_phase_ready=valid_half_only_norm(k_rope_phase_build,sizeof(RopePhaseBuildArgs))&&
        valid_half_only_norm(k_qk_shared_phase,sizeof(QkNormRopeSharedPhaseArgs));
    const auto* k_qk_cache_only=qk_cache_only_requested&&has_native_norm?
        reg.find("glimmer_qknorm_cache_only_kernel"):nullptr;
    const auto* k_qk_cache_only_phase=qk_cache_only_requested&&has_native_norm?
        reg.find("glimmer_qknorm_cache_only_phase_kernel"):nullptr;
    const bool qk_cache_only_ready=valid_half_only_norm(k_qk_cache_only,sizeof(QkNormKvOnlyArgs));
    const bool qk_cache_only_phase_ready=valid_half_only_norm(k_qk_cache_only_phase,sizeof(QkNormRopeSharedPhaseArgs));
    const auto* k_qk_subset=prefix_kv_only_requested&&has_native_norm?
        reg.find("glimmer_qknorm_cache_subset_kernel"):nullptr;
    const auto* k_qk_phase_subset=prefix_kv_only_requested&&has_native_norm?
        reg.find("glimmer_qknorm_phase_subset_kernel"):nullptr;
    const bool qk_subset_ready=valid_half_only_norm(k_qk_subset,sizeof(QkNormSubsetArgs));
    const bool qk_phase_subset_ready=valid_half_only_norm(k_qk_phase_subset,sizeof(QkNormPhaseSubsetArgs));





    const auto* k_post_f16_i8_sk2 = reg.find("52post_norm_res_next_norm_batched_f16_i8_splitk_kernelILi2ELb1E");
    const auto* k_post_f16_i8_sk4 = reg.find("52post_norm_res_next_norm_batched_f16_i8_splitk_kernelILi4ELb1E");
    const auto* k_post_f16_sk1 = reg.find("52post_norm_res_next_norm_batched_f16_i8_splitk_kernelILi1ELb0E");
    const auto* k_post_f16_sk2 = reg.find("52post_norm_res_next_norm_batched_f16_i8_splitk_kernelILi2ELb0E");
    const auto* k_post_f16_sk4 = reg.find("52post_norm_res_next_norm_batched_f16_i8_splitk_kernelILi4ELb0E");
    const auto post_kernel = [&](bool packed, uint32_t sk = 1u) {
        if (sk == 4u) return packed ? k_post_f16_i8_sk4 : k_post_f16_sk4;
        if (sk == 2u) return packed ? k_post_f16_i8_sk2 : k_post_f16_sk2;
        return packed ? k_post_f16_i8 : k_post_f16_sk1;
    };
#ifdef STRATA_KFD_HAS_CUDA_SM86
    const auto* k_post_f16_i8_h1  = reg.find("59post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernelILi1ELb1E");
    const auto* k_post_half_only_h=half_only_norm_requested&&has_native_norm?reg.find("glimmer_postnorm_half_i8_only_hetero_kernel"):nullptr;
    const bool half_only_norm_h_ready=valid_half_only_norm(k_post_half_only_h,
        sizeof(hetero::PostNormResNextNormF16I8HeteroArgs));
    const auto* k_post_f16_i8_h2  = reg.find("59post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernelILi2ELb1E");
    const auto* k_post_f16_i8_h4  = reg.find("59post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernelILi4ELb1E");
    const auto* k_post_f16_h1  = reg.find("59post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernelILi1ELb0E");
    const auto* k_post_f16_h2  = reg.find("59post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernelILi2ELb0E");
    const auto* k_post_f16_h4  = reg.find("59post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernelILi4ELb0E");
    const auto* k_post_b_f16_h    = reg.find("49post_norm_res_next_norm_batched_f16_hetero_kernel");
    const auto hetero_post_kernel = [&](bool packed, uint32_t sk = 1u) {
        if (sk == 4u) return packed ? k_post_f16_i8_h4 : k_post_f16_h4;
        if (sk == 2u) return packed ? k_post_f16_i8_h2 : k_post_f16_h2;
        return packed ? k_post_f16_i8_h1 : k_post_f16_h1;
    };
#endif
    const auto* k_quant_i8    = reg.find("40glimmer_quantize_f16_to_i8_packed_kernel");
    const auto* k_gemv_xxs_single    = reg.find("33glimmer_gemv_tile16_iq3_i8_kernelILb1ELb0ELi1ELi1E");
    const auto* k_gemv_xxs_p_single  = reg.find("33glimmer_gemv_tile16_iq3_i8_kernelILb1ELb1ELi1ELi1E");
    const auto* k_gemv_iq3s_single   = reg.find("33glimmer_gemv_tile16_iq3_i8_kernelILb0ELb0ELi1ELi1E");
    const auto* k_gu_xxs_xxs_single  = reg.find("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb1ELb1ELi1ELi1E");
    const auto* k_gu_xxs_iq3s_single = reg.find("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb1ELb0ELi1ELi1E");
    const auto* k_gu_iq3s_iq3s_single= reg.find("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb0ELb0ELi1ELi1E");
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
    const auto* k_pack_tap    = reg.find("df2_pack_tap_f16_vec4_kernelEPKfPtii.kd");
    const auto* k_qk_batched  = reg.find("34qknorm_rope_kvstore_batched_kernelEPfS3_PKfS5_S5_PtS6_iiiiiiffPKiS5_S5_i.kd");
    const auto* k_wmma_q4k    = reg.find("20gemm_wmma_q4k_kernelILi1ELb1ELb1ELb0ELi128E");
    const auto* k_wmma_q4k_p  = reg.find("28gemm_wmma_q4k_qkv_m16_kernelILb1ELi4ELb0ELb1EEEv");
    const auto* k_wmma_q4k_gu = reg.find("34gemm_wmma_q4k_fused_gu_silu_kernelILb1ELb1EEEv");
    const auto* k_wmma_q5k    = reg.find("31gemm_wmma_q5k_tile16_f16_kernelILi1E");
    const auto* k_gemv_q4k_single   = reg.find("37glimmer_gemv_tile16_kquant_f16_kernelILi12ELi1E");
    const auto* k_gemv_q5k_single   = reg.find("37glimmer_gemv_tile16_kquant_f16_kernelILi13ELi1E");
    const auto* k_wmma_q6k   = reg.find("31gemm_wmma_q6k_tile16_f16_kernelILi1E");
    const auto* k_kv_12_13   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi12ELi13EEEv");
    const auto* k_kv_12_14   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi12ELi14EEEv");
    const auto* k_kv_13_13   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi13ELi13EEEv");
    const auto* k_kv_13_14   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi13ELi14EEEv");
    const auto* k_kv_14_14   = reg.find("48gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernelILi14ELi14EEEv");
    const auto* k_lm_q6k     = reg.find("34gemm_wmma_q6k_lmhead_argmax_kernelILi2E");
    const auto* k_lm_q6k_4   = reg.find("34gemm_wmma_q6k_lmhead_argmax_kernelILi4E");
    const auto* k_lm_red     = reg.find("33reduce_lmhead_argmax_tiles_kernel");
    const auto* k_lm_red_pair = has_attn_hsaco ? reg.find("glimmer_reduce_lmhead_argmax_pair_kernel") : nullptr;
    const auto* k_hs_build   = reg.find("lm_head_q6k_to_3bit_screen_kernel.kd");
    const auto* k_hs_q128    = reg.find("lm_head_quant_f16_to_i8_per128_kernel.kd");
    const auto* k_hs_screen  = reg.find("lm_head_3bit_screen_m16_kernel.kd");
    const auto* k_hs_pickr   = reg.find("lm_head_3bit_pick_rows_w32_kernel.kd");
    const auto* k_hs_dedup   = reg.find("lm_head_3bit_dedup_hot_kernel.kd");
    const auto* k_hs_refine  = reg.find("gemm_wmma_q6k_lmhead_refine_argmax_kernel.kd");

    if (!k_rmsnorm || !k_f32_to_f16 || !k_post_f16 || !k_qknorm || !k_gqa16 ||
        !k_post_f16_sk1 ||
        !k_post_f16_i8 || !k_quant_i8 ||
        !k_rms_b_f16 || (need_verify_ibs&&!k_rms_b_i8) ||
        !k_silu_b_f16 || (need_taps&&!k_pack_tap) || (need_verify_ibs&&!tree_mode&&!k_qk_batched) ||
        !k_wmma_q6k ||
        !k_lm_q6k || (need_verify_ibs&&!k_lm_q6k_4) || !k_lm_red) {
        std::cerr << "[FAIL] Missing one or more required .hsaco kernel symbols\n";
        return 1;
    }
    for (const auto* rk : {k_rmsnorm, k_f32_to_f16, k_post_f16, k_silu_b_f16, k_qknorm, k_gqa16,
                           k_wmma_q6k,
                           k_lm_q6k, k_lm_red}) {
        if ((rk->kernel_code_properties & 0xFu) != 0x8u || rk->kernarg_preload != 0u) {
            std::cerr << "[WARN] Special SGPR props=0x" << std::hex << rk->kernel_code_properties
                      << " preload=0x" << rk->kernarg_preload << std::dec
                      << " sym=" << rk->symbol << "\n";
        }
    }

    const strata::gfx1101::KernelBank<const elf::ResolvedKernel*> repack_kernels{
        k_rep_q4k, k_rep_q5k, k_rep_q6k, k_rep_iq3xxs, k_rep_iq3s, k_rep_q8_0,
        q4_0_native_ready?k_rep_q4_0:nullptr,iq4_nl_native_ready?k_rep_iq4_nl:nullptr,
        q4_1_native_ready?k_rep_q4_1:nullptr};
    const auto repack_kernel_for = [&](uint32_t qt) {
        return repack_kernels.get(strata::gfx1101::quant_op(qt).slot);
    };

    // 3. Inspect the existing mapped GGUF & load tokenizer (pure C++, 0 HIP)
    std::jthread df2_prefetch_thread;
    if (loader::gguf_prefetch_enabled(std::getenv("STRATA_KFD_GGUF_PREFETCH"))) {
        const bool prefetched = mapped.prefetch_willneed();
        std::cout << "[KFD] GGUF WILLNEED prefetch=" << (prefetched ? "ok" : "unsupported") << "\n";
        // Start drafter readahead now so its disk/page-cache fill overlaps
        // target parsing, upload and repack instead of starting only when
        // Df2KfdEngine opens the drafter later.
        if (dflash2_on && !df2_path.empty() && df2_path != model_path) {
            try {
                df2_prefetch_thread = std::jthread([path = df2_path] {
                    (void)loader::gguf_prefetch_path(path);
                });
                std::cout << "[KFD] DFlash-2 GGUF WILLNEED prefetch=started\n";
            } catch (...) {
                std::cout << "[KFD] DFlash-2 GGUF WILLNEED prefetch=unavailable\n";
            }
        }
    }
    if (!wmap.load_from_mapped(std::move(mapped), loader::ArtifactKind::kTargetModel, err,
                               enable_gguf_mmap_parse)) {
        std::cerr << "[FAIL] load_from_mapped: " << err << "\n";
        return 1;
    }
    {
        std::string layout_err;
        if (!wmap.summary.parsed_config.matches_fixed_layer_layout(&layout_err)) {
            std::cerr << "[FAIL] fixed layer layout mismatch: " << layout_err << "\n";
            return 1;
        }
    }

    tokenizer::GlimmerBpeTokenizer tok;
    const bool llama4_split = wmap.summary.tokenizer_pre == "llama4";
    if (!async_tokenizer_pending) {
        tokenizer::TokenizerLimits tlim{};
        std::string tok_err;
        const bool tok_loaded = tok.load_from_gguf_bytes(wmap.file.bytes(),tlim,&tok_err);
        if (!tok_loaded) {
            std::cerr << "[FAIL] tokenizer load: " << tok_err << "\n";
            return 1;
        }
        // load_from_vocab resets the splitter. Apply the target's pre-tokenizer
        // before encoding any CLI, batch or server request.
        tok.enable_llama4_split(llama4_split);
    }
    int32_t precomputed_V = 0;
    bool meta_v_used = false;
    if (async_tokenizer_pending) {
        const uint64_t meta_v = wmap.summary.tokenizer_token_count;
        if (meta_v > 0ULL &&
            meta_v <= static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            precomputed_V = static_cast<int32_t>(meta_v);
            meta_v_used = true;
        }
    }
    auto finish_async_tokenizer = [&]() -> bool {
        if (!async_tokenizer_pending) return true;
        async_tokenizer_pending = false;
        std::string tok_err;
        if (!async_tokenizer.join(tok, &tok_err)) {
            std::cerr << "[FAIL] tokenizer load: " << tok_err << "\n";
            return false;
        }
        if (meta_v_used && static_cast<size_t>(precomputed_V) != tok.vocab_size()) {
            std::cerr << "[FAIL] tokenizer vocab size mismatch: metadata="
                      << precomputed_V << " loaded=" << tok.vocab_size() << "\n";
            return false;
        }
        tok.enable_llama4_split(llama4_split);
        return true;
    };
    if (async_tokenizer_pending && (!meta_v_used || !multi_req_mode || fit_batch_kv)) {
        if (!finish_async_tokenizer()) return 1;
    }
    const int32_t V = async_tokenizer_pending
        ? precomputed_V : static_cast<int32_t>(tok.vocab_size());

    tokenizer::GlimmerBpeTokenizer::EncodeWorkspace batch_tokenizer_workspace;
    BatchInput batch(batch_file, static_cast<size_t>(ctx_len), dflash2_on && !tree_mode,
        [&](const http_serve::BatchPromptItem& item, std::vector<int32_t>& ids, std::string& error) {
            std::string formatted;
            if (item.chat) formatted = render_direct_answer_prompt(item.prompt, ReasoningEffort::kLow);
            const std::string_view text = item.chat ? formatted : item.prompt;
            if (!tok.encode_with_workspace(text, ids, item.chat, &error, batch_tokenizer_workspace)) return false;
            ids.insert(ids.begin(), SpecialTokens::kBos);
            return true;
        });
    if (fit_batch_kv) {
        if (!batch.prepare(err)) {
            std::cerr << "[FAIL] Cannot plan batch KV for " << batch_jsonl_path << ": " << err << "\n";
            return 1;
        }
    }

    // Size command streams from the maximum live prefix, including speculative stores.
    std::vector<int32_t> prompt_ids;
    if (!multi_req_mode) {
        if (chat) prompt = render_direct_answer_prompt(prompt, ReasoningEffort::kLow);
        if (!tok.encode(prompt, prompt_ids, chat, &err)) {
            std::cerr << "[FAIL] tokenize: " << err << "\n";
            return 1;
        }
        prompt_ids.insert(prompt_ids.begin(), SpecialTokens::kBos); // BOS matching strata-glimmer
        std::cout << "  Prompt IDs (" << prompt_ids.size() << "):";
        for (int32_t id : prompt_ids) std::cout << " " << id;
        std::cout << "\n";

        // The last linear verification may write another 15 speculative slots.
        const size_t reserve = dflash2_on && !tree_mode && max_tokens > 1 ? 15 : 0;
        if (prompt_ids.size() + static_cast<size_t>(max_tokens - 1) + reserve > static_cast<size_t>(ctx_len) ||
            (bench_v16 && max_tokens >= 17 && prompt_ids.size() + 16 > static_cast<size_t>(ctx_len))) {
            std::cerr << "[FAIL] Insufficient --ctx for prompt, decode and verification\n";
            return 1;
        }
    }
    using KvLayout = kv2bit::GlobalKvPool2BitLayout;
    const size_t reserve = (!multi_req_mode && dflash2_on && !tree_mode && max_tokens > 1) ? 15u : 0u;
    const size_t live_bound = multi_req_mode ? batch.live_bound()
                                             : (prompt_ids.size() + static_cast<size_t>(max_tokens - 1) + reserve);
    // Experimental port 36 (default OFF): single-shot FP16 limit from the actually
    // selected codec's slab bytes. Servers/JSONL batches always keep the legacy limit.
    const auto fp16_budget = kv2bit::single_shot_fp16_budget(
        static_cast<uint32_t>(ctx_len), kv_2bit, use_rotg4,
        enable_rotg4_fp16_budget, !multi_req_mode, amd_cap);
    const auto fp16_limit = fp16_budget.fp16_limit;
    const bool cold = live_bound > fp16_limit;
    const uint32_t cold_layout_ctx=kv2bit::cold_layout_rows(static_cast<uint32_t>(ctx_len),live_bound,
        !multi_req_mode,cold && strata::src_common::env_eq1("STRATA_KFD_FIT_COLD_KV"));
    if (kv_2bit && !KvLayout::bytes_for(ctx_len)) {
        std::cerr << "[FAIL] --kv-2bit requires --ctx <= " << KvLayout::Config::kMaxCtx << "\n";
        return 1;
    }
    if (cold && (tree32_mode || (dflash2_on && !tree_mode) || bench_v16 || prefill16)) {
        std::cerr << "[FAIL] Compressed prefix requires --dflash2 off|tree|tree-chain with row or scalar prefill, no verify replay\n";
        return 1;
    }
    // Bound a compressed tile to one eviction group. Every row in the
    // tile sees the same cold block count and its own causal hot prefix.
    // Experimental port 47 (default OFF): size the streams for a hot-only
    // 128-row FP16 tile before the first eviction; selection still caps
    // all other tiles at one eviction group (64 rows).
    if (cold) {
        const int cold_cap =
            (enable_pf128_hot && row_prefill && has_wmma_pf_kernels)
                ? 128
                : int(KvLayout::Config::kGroupSize);
        if (cold_cap == 128 && max_prefill_m < 128) max_prefill_m = 128;
        max_prefill_m = std::min(max_prefill_m, cold_cap);
    }

    if (wmma_tail && (!has_wmma_pf_kernels || !k_pf64_qknorm || !k_pf64_gqa16 || k_lm_q6k->kernarg_preload)) {
        std::cerr << "[FAIL] --wmma-tail requires WMMA and a mutable LM-head input pointer\n";
        return 1;
    }
    // A one-shot prompt bounds both the command streams and the activation
    // slab. Servers and JSONL batches must still accept any prompt up to ctx.
    const int32_t prompt_bound = static_cast<int32_t>(multi_req_mode ? batch.prompt_bound() : prompt_ids.size());
    max_prefill_m = row_prefill ? effective_prefill_tile(max_prefill_m, prompt_bound, has_wmma_pf_kernels,
                                                        k_pf64_qknorm && k_pf64_gqa16, wmma_tail, enable_pf384) : 16;
    const int32_t glob_fp16_cap = cold ? static_cast<int32_t>(KvLayout::kHot)
                                      : bounded_fp16_rows(live_bound, fp16_limit);

    if (fit_batch_kv) {
        std::cout << "[KFD BATCH KV] live_rows=" << live_bound << " fp16_rows=" << glob_fp16_cap << "\n";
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
    const uint32_t tok_embd_qt = static_cast<uint32_t>(embd_tv->ggml_type);
    const auto embedding=native_embedding_format(tok_embd_qt,H);
    const auto* k_embd=embedding ? reg.find_in_module(kNativeQ8.dependency_hsaco,embedding->symbol,true) : nullptr;
    if (!embedding || !native_embedding_kernel_compatible(*embedding,k_embd) ||
        embedding->row_bytes*static_cast<uint64_t>(V)!=embd_tv->byte_size) {
        std::cerr<<"[FAIL] Missing compatible native embedding kernel or raw row layout for wire type "
                 <<tok_embd_qt<<"\n";
        return 1;
    }
    const auto* t_out_w = wmap.find("output.weight");
    if (!t_out_w || !t_out_w->host_ptr ||
        !attention_plan::lm_slice(static_cast<uint32_t>(t_out_w->ggml_type),H,V,V,t_out_w->byte_size) ||
        !valid_vocab_layout(embd_tv->dims, t_out_w->dims, static_cast<size_t>(V), dflash2_on)) {
        std::cerr << "[FAIL] Expected matching token_embd.weight and Q6_K output.weight "
                  << "with hidden=" << H << ", vocab=" << V
                  << " and addressable Glimmer special tokens\n";
        return 1;
    }
    const uint32_t L = GlimmerConfig::kNumLayers;
    // Bind all target weights while they are still host metadata only.
    // The final layer must not discover an unsupported codec after earlier
    // layers, embedding or CUDA slices already occupied VRAM.
    const auto layer_specs=native_layer_role_specs(H,Q,KV,I,GlimmerConfig::kHeadDim);
    std::string layer_error;
    // Deferred and streaming repack both produce Tile16. An unconverted
    // projection remains raw GGUF (embedding/norm readers have separate ABIs).
    const auto target_layout=skip_repack?strata::gfx1101::WeightLayout::RawGguf:
                                         strata::gfx1101::WeightLayout::Tile16;
    const auto target_layers=bind_native_layer_views<loader::LoadedTensorView>(
        L,layer_specs,block32_caps,[&](const std::string& name){return wmap.find(name);},layer_error,target_layout);
    const auto* t_out_norm=wmap.find("output_norm.weight");
    if(!target_layers||!valid_native_norm(t_out_norm,H)){
        std::cerr<<"[FAIL] "<<(!target_layers?layer_error:"Incompatible F32 norm vector: output_norm.weight")<<"\n";
        return 1;
    }
    bool needs_iq3_grid=!lazy_verify_resources||dflash2_on;
    if(!skip_repack){
        for(const auto& layer:*target_layers)for(size_t r=0;r<layer_specs.size();++r){
            if(!layer_specs[r].k)continue;
            const auto qt=static_cast<uint32_t>(layer[r]->ggml_type);
            if(!native_repacker_compatible(repack_kernel_for(qt),sizeof(RepackTile16Args))){
                std::cerr<<"[FAIL] No matching Tile16 repacker for "<<layer[r]->name<<"\n";return 1;
            }
            needs_iq3_grid|=needs_iq3_input(qt);
        }
        if(!native_repacker_compatible(repack_kernel_for(static_cast<uint32_t>(t_out_w->ggml_type)),
                                      sizeof(RepackTile16Args))){
            std::cerr<<"[FAIL] No matching Tile16 repacker for output.weight\n";return 1;
        }
        if(needs_iq3_grid&&!k_init_grid){
            std::cerr<<"[FAIL] Missing needed IQ3 signed-grid initialization kernel\n";return 1;
        }
    }
    const float eps_pre  = GlimmerConfig::kPreNormEps;
    const float eps_post = GlimmerConfig::kPostNormEps;
    const float out_mult = GlimmerConfig::kOutputMultiplier;
    const bool needs_swa_slack = row_prefill || (dflash2_on && !tree_mode);
    const auto swa = plan_window_kv(static_cast<uint32_t>(live_bound), GlimmerConfig::kSwaWindow,
                                    needs_swa_slack ? max_prefill_m : 0);
    const int32_t swa_ar = swa.window;
    const int32_t swa_cap = bench_v16 && max_tokens >= 17
        ? verify_replay_capacity(swa.capacity, swa_ar, prompt_bound, static_cast<int32_t>(live_bound))
        : swa.capacity;
    const auto kv_owner=hetero::NativeKvOwners::make(GlimmerConfig::kNumSwaLayers,
        GlimmerConfig::kNumGlobalLayers,swa_cap,glob_fp16_cap,KV,cold,
        cold?kv2bit::codec_slab_bytes(cold_layout_ctx,use_rotg4):0,abi::kGpuPageSize);
    if(!kv_owner.valid){std::cerr<<"[FAIL] KV owner extent overflow or unavailable codec layout\n";return 1;}
    const float neg_log2_theta_div64 = -std::log2(GlimmerConfig::kRopeThetaLocal) * (1.0f / 64.0f);

    // Allocate GTT control slot, SDMA queue, and 2 x 16 MiB staging ring for pipelined weight uploads
    auto gtt_buf = drv.alloc_buffer(MemoryDomain::GttCoherent, 4096, true);
    auto sq_res  = drv.create_sdma_queue(65536u);
    const uint64_t staging_alloc_bytes =
        direct_slab_host ? abi::kGpuPageSize : *staging_slot_bytes;
    const uint64_t staging_align =
        direct_slab_host ? abi::kGpuPageSize : abi::kHugePage2MiB;
    // Every SDMA copy drains only the bytes written by the host copy, so the
    // staging slots never need an initial zero fill.
    // Direct slab loads only use copy_back(), which never touches the slots.
    auto stg_a   = drv.alloc_buffer(MemoryDomain::GttCoherent, staging_alloc_bytes, true,
                                    staging_align, false, /*zero_init=*/false);
    auto stg_b   = drv.alloc_buffer(MemoryDomain::GttCoherent, staging_alloc_bytes, true,
                                    staging_align, false, /*zero_init=*/false);
    if (!gtt_buf || !sq_res || !stg_a || !stg_b) {
        std::cerr << "[FAIL] SDMA staging buffer/queue alloc failed\n";
        return 1;
    }
    auto sdma_ring = sq_res->as_sdma_ring();
    auto* slot     = static_cast<GttControlSlot*>(gtt_buf->host_ptr);
    const uint64_t sdma_fva = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_ctx_done);
    const uint64_t fence_va = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_verify_done);
    SdmaTelemetryCounters sdma_stats{};
    SdmaStagingRing staging(
        std::array<SdmaStagingSlot, 2>{{
            SdmaStagingSlot{stg_a->host_ptr, stg_a->gpu_va, stg_a->size},
            SdmaStagingSlot{stg_b->host_ptr, stg_b->gpu_va, stg_b->size},
        }},
        &slot->seq_ctx_done,
        sdma_fva,
        [&](const uint32_t* dw, uint32_t count) noexcept { return sdma_ring.submit_dwords(dw,count); },
        [&](uint32_t target_seq) noexcept { return spin_wait_gtt_seq(&slot->seq_ctx_done, target_seq, 50'000'000u); },
        &sdma_stats,
        stage_stream_copy,
        *staging_copy_threads);

    uint64_t direct_load_bytes = 0;
    // Upload token_embd.weight (IQ3_S, ~551 MiB) to GPU VRAM via pipelined SDMA v6
    // (or directly into the CPU-mapped BO when STRATA_KFD_DIRECT_VRAM_LOAD=1).
    auto tok_embd_buf = drv.alloc_buffer(MemoryDomain::VramData, embd_tv->byte_size,
                                         direct_vram_load, abi::kGpuPageSize, false,
                                         direct_vram_load ? false : zero_init);
    if (!tok_embd_buf) {
        std::cerr << "[FAIL] token_embd VRAM alloc/SDMA upload failed\n";
        return 1;
    }
    if (direct_vram_load) {
        if (tok_embd_buf->host_ptr == nullptr) {
            std::cerr << "[FAIL] token_embd direct VRAM mapping unavailable\n";
            return 1;
        }
        stage_copy_bytes(tok_embd_buf->host_ptr, embd_tv->host_ptr,
                         static_cast<size_t>(embd_tv->byte_size),
                         stage_stream_copy, *staging_copy_threads);
        flush_cpu_vram_writes(tok_embd_buf->host_ptr);
        direct_load_bytes += embd_tv->byte_size;
    } else if (!staging.upload_tensor(embd_tv->host_ptr, tok_embd_buf->gpu_va,
                                      embd_tv->byte_size, staging_upload_max_gap)) {
        std::cerr << "[FAIL] token_embd VRAM alloc/SDMA upload failed\n";
        return 1;
    }

    // 4. Upload all 52 layers + output_norm + output.weight (with optional heterogeneous 2-GPU RTX 3060 FFN split)
    std::vector<LayerVram> layers(L);
    uint64_t total_weight_bytes = tok_embd_buf->size;

    hetero::HeteroSplitPlan hetero_plan{};
    bool hetero_trim_causal_tail = false;
    std::string nv_gpu_name;
    uint64_t nv_vram_total_bytes = 0ull;
    bool    lm_split_on = false;
    int32_t lm_v_amd    = V;
    int32_t lm_v_nv     = 0;
    const char* report_memory_env=std::getenv("STRATA_KFD_MEMORY_PHASES");
    const bool report_memory=report_memory_env&&std::string_view(report_memory_env)=="1";
#ifdef STRATA_KFD_HAS_CUDA_SM86
    hetero::Hetero2GpuRuntime hetero_rt{};
    uint64_t nv_owner_reserve=0,cuda_pin_budget=0,relay_gtt_plan=0;
#endif
    auto finish_memory_phase=[&](const char* phase){
        if(!report_memory)return;
        const auto m=drv.finish_owner_phase();
        if(!m.vram.known||!m.gtt.known){
            std::cerr<<"[KFD OWNER PHASE] phase="<<phase<<" scope=unknown reason=inconsistent_ledger\n";
        } else {
            std::cerr<<"[KFD OWNER PHASE] phase="<<phase<<" rx_live="<<m.vram.live
                     <<" rx_peak="<<m.vram.phase_peak<<" gtt_live="<<m.gtt.live
                     <<" gtt_peak="<<m.gtt.phase_peak<<" scope=kfd_owned_BO_bytes\n";
        }
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (hetero_plan.enabled) {
            const auto n=hetero_rt.finish_cuda_owner_phase();
            if (!n.device.known||!n.pinned.known||!n.host.known) {
                std::cerr<<"[CUDA OWNER PHASE] phase="<<phase<<" scope=unknown reason=inconsistent_ledger\n";
            } else {
                std::cerr<<"[CUDA OWNER PHASE] phase="<<phase
                         <<" nv_live="<<n.device.live<<" nv_peak="<<n.device.peak
                         <<" nv_acquired="<<n.device.acquired<<" nv_retired="<<n.device.retired
                         <<" pin_live="<<n.pinned.live<<" pin_peak="<<n.pinned.peak
                         <<" pin_acquired="<<n.pinned.acquired<<" pin_retired="<<n.pinned.retired
                         <<" relay_host_live="<<n.host.live<<" relay_host_peak="<<n.host.peak
                         <<" relay_host_acquired="<<n.host.acquired<<" relay_host_retired="<<n.host.retired
                         <<" relay_gtt_live="<<hetero_rt.relay_gtt_owned_bytes()
                         <<" scope=cuda_owned_payload_and_layer_table\n";
            }
        }
#endif
    };
    finish_memory_phase("setup_embedding");
#ifdef STRATA_KFD_HAS_CUDA_SM86
    cuda_ffn::DeviceInfo nv_dev{};
    bool hetero_overlap_load=false;
    uint64_t overlapped_layers=0;
    if (gpu2_cuda) {
        if (!k_post_f16_i8_h1 || !k_post_f16_h1 || !k_post_b_f16_h) {
            std::cerr << "[FAIL] --gpu2 cuda requires rebuilt glimmer_hsaco_offline with hetero post-norm kernels\n";
            return 1;
        }
        nv_dev = cuda_ffn::CudaFfnEngine::probe_best();
        if (!nv_dev.available) {
            if (gpu2_auto) {
                std::cout << "[HETERO 2GPU] --gpu2 auto: no CUDA device found, falling back to 1-GPU RX 7800 XT\n";
                gpu2_cuda = false;
            } else {
                std::cerr << "[FAIL] --gpu2 cuda requested but no compatible sm_86 CUDA device was found\n";
                return 1;
            }
        }
    }
    if (gpu2_cuda) {
        nv_gpu_name = nv_dev.name;
        nv_vram_total_bytes = nv_dev.total_vram_bytes;
        const int32_t requested_batch=hetero::requested_cuda_relay_batch(std::getenv("STRATA_CUDA_SM86_RELAY_BATCH"));
        const int32_t cuda_batch=hetero::effective_cuda_relay_batch(requested_batch,max_prefill_m);
        if(!cuda_batch) {
            std::cerr<<"[FAIL] STRATA_CUDA_SM86_RELAY_BATCH must be 64, 128, or 256\n";
            return 1;
        }
        const bool compact_scratch=hetero::select_cuda_compact_scratch(cuda_batch,
            cuda_ffn::ampere_opt_in(std::getenv("STRATA_CUDA_SM86_COMPACT_SCRATCH")),
            cuda_ffn::ampere_opt_in(std::getenv("STRATA_CUDA_SM86_COMPACT_WIDE_SCRATCH")),
            cuda_batch>hetero::kCudaFfnBatch);
        const bool fuse_mixed_m1 = cuda_ffn::ampere_opt_in(std::getenv("STRATA_CUDA_SM86_FUSE_Q45_M1"));
        const bool fuse_q6_gu=cuda_ffn::ampere_opt_in(std::getenv("STRATA_CUDA_SM86_FUSE_Q6_GU"));
        bool generic_gu = false;
#if defined(STRATA_CUDA_SM86_Q8_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_Q8_FFN_IMPLEMENTED
        const bool q8_hetero_ready=q8_native_ready&&
            cuda_ffn::ampere_opt_in(std::getenv(kNativeQ8.cuda_enable_env));
#else
        const bool q8_hetero_ready=false;
#endif
#if defined(STRATA_CUDA_SM86_Q4_0_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_Q4_0_FFN_IMPLEMENTED
        const bool q4_0_hetero_ready=q4_0_native_ready&&
            cuda_ffn::ampere_opt_in(std::getenv(kNativeQ4_0.cuda_enable_env));
#else
        const bool q4_0_hetero_ready=false;
#endif
#if defined(STRATA_CUDA_SM86_IQ4_NL_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_IQ4_NL_FFN_IMPLEMENTED
        const bool iq4_nl_hetero_ready=iq4_nl_native_ready&&
            cuda_ffn::ampere_opt_in(std::getenv(kNativeIq4Nl.cuda_enable_env));
#else
        const bool iq4_nl_hetero_ready=false;
#endif
#if defined(STRATA_CUDA_SM86_Q4_1_FFN_IMPLEMENTED) && STRATA_CUDA_SM86_Q4_1_FFN_IMPLEMENTED
        const bool q4_1_hetero_ready=q4_1_native_ready&&
            cuda_ffn::ampere_opt_in(std::getenv(kNativeQ4_1.cuda_enable_env));
#else
        const bool q4_1_hetero_ready=false;
#endif
        using Shape=hetero::HeteroExecutionShape;
        hetero::NativeFfnLayerCosts ffn_layer_costs;
        uint64_t sum_ffn_bytes = 0;
        uint64_t sum_non_ffn_bytes = tok_embd_buf->size;
        for (uint32_t l = 0; l < L; ++l) {
            const auto& weights=(*target_layers)[l];
            for(size_t r=0;r<kLayerFfnGate;++r)sum_non_ffn_bytes=Shape::sat_add(sum_non_ffn_bytes,weights[r]->byte_size);
            // Validate the complete model before allocating/uploading any CUDA FFN slices:
            // an unsupported late layer must not spend a full load on earlier layers.
            auto account_ffn = [&](size_t role, int32_t rows, int32_t cols, uint32_t* type = nullptr) {
                const auto* tv=weights[role];
                if (!tv || !cuda_ffn::is_supported_quant(static_cast<uint32_t>(tv->ggml_type),
                        q8_hetero_ready,q4_0_hetero_ready,iq4_nl_hetero_ready,q4_1_hetero_ready) ||
                    !hetero::valid_split_weight(tv->dims, tv->byte_size,
                        static_cast<uint32_t>(tv->ggml_type), rows, cols) ||
                    tv->byte_size > std::numeric_limits<uint64_t>::max() - sum_ffn_bytes) {
                    std::cerr << "[FAIL] Incompatible FFN split weight: " << (tv?tv->name:layer_specs[role].suffix) << "\n";
                    return false;
                }
                sum_ffn_bytes += tv->byte_size;
                if (type) *type = static_cast<uint32_t>(tv->ggml_type);
                return true;
            };
            uint32_t gate_type=0, up_type=0, down_type=0;
            if (!account_ffn(kLayerFfnGate,I,H,&gate_type) ||
                !account_ffn(kLayerFfnUp,I,H,&up_type) ||
                !account_ffn(kLayerFfnDown,H,I,&down_type)) return 1;
            ffn_layer_costs.add(gate_type,up_type,down_type,H,I);
            generic_gu |= cuda_ffn::ampere_needs_generic_gu(fuse_mixed_m1,1,gate_type,up_type,fuse_q6_gu);
        }
        sum_non_ffn_bytes=Shape::sat_add(sum_non_ffn_bytes,t_out_norm->byte_size);
        // Pillar 2C: 65/35 Vocab-Parallel 202K Q6_K LM-Head split (reclaims 368.2 MiB on RX 7800 XT, KL = 0)
        const char* no_lm_split_env = std::getenv("STRATA_KFD_NO_LM_SPLIT");
        const bool force_no_lm_split = no_lm_split_env && no_lm_split_env[0] == '1';
        const bool lm_stage_pipe=cuda_ffn::ampere_opt_in(std::getenv("STRATA_CUDA_SM86_LM_STAGE_PIPE"));
        auto transfer = hetero::HeteroTransferProfile{};
        if (cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_HETERO_GEN3_COST"))) {
            transfer = hetero::HeteroTransferProfile::gen3x4();
            auto read_rate = [](const char* name, double& dest) {
                const char* raw=std::getenv(name);
                if (!raw) return true;
                const std::string_view v(raw);
                const auto parsed=std::from_chars(v.data(),v.data()+v.size(),dest);
                if (parsed.ec==std::errc{} && parsed.ptr==v.data()+v.size()) return true;
                std::cerr<<"[FAIL] malformed directional cost setting "<<name<<"\n";
                return false;
            };
            if (!read_rate("STRATA_KFD_HETERO_NV_H2D_GBS",transfer.nv_h2d_gbs) ||
                !read_rate("STRATA_KFD_HETERO_NV_D2H_GBS",transfer.nv_d2h_gbs) ||
                !read_rate("STRATA_KFD_HETERO_AMD_D2H_GBS",transfer.amd_d2h_gbs) ||
                !read_rate("STRATA_KFD_HETERO_AMD_H2D_GBS",transfer.amd_h2d_gbs) ||
                !read_rate("STRATA_KFD_HETERO_NV_H2D_US",transfer.nv_h2d_us) ||
                !read_rate("STRATA_KFD_HETERO_NV_D2H_US",transfer.nv_d2h_us) ||
                !read_rate("STRATA_KFD_HETERO_FENCE_US",transfer.relay_fence_us) ||
                !transfer.valid()) {
                std::cerr<<"[FAIL] invalid directional link cost; rates must be positive finite, latencies >=0; AMD rate 0 = unmeasured\n";
                return 1;
            }
        }
        hetero::HeteroExecutionShape exec_shape{
            static_cast<uint32_t>(H),static_cast<uint32_t>(L),static_cast<uint32_t>(cuda_batch),
            compact_scratch,generic_gu,lm_stage_pipe,transfer};
        if(ffn_layer_costs.complete(exec_shape,sum_ffn_bytes)) {
            exec_shape.max_role_bytes_per_block=ffn_layer_costs.largest_role;
            exec_shape.borrow_lm_stage=cuda_ffn::ampere_opt_in(std::getenv("STRATA_CUDA_SM86_LM_BORROW_STAGE"));
        }
        uint64_t est_df2 = 0ull;
        if (dflash2_on) {
            std::error_code ec;
            const uint64_t fsz = std::filesystem::file_size(df2_path, ec);
            // Q8_0 drafters (>2.2 GiB) expand selector_predecessor/successor to BF16 (+92.5 MiB) + KV/scratch.
            const uint64_t df2_extra = (!ec && fsz > (2200ull << 20)) ? (160ull << 20) : (64ull << 20);
            est_df2 = (!ec && fsz > 0ull) ? (fsz + df2_extra) : (1825ull << 20);
        }
        // Keep the optional screen only if it fits at the same split, including explicit k.
        const uint64_t hs_reserve = (dflash2_on || bench_v16) ? (502ull << 20) : 0ull;
        const uint64_t est_scratch = 260ull << 20;
        const uint64_t amd_without_lm=Shape::sat_add(Shape::sat_add(sum_non_ffn_bytes,kv_owner.physical_bytes()),
            Shape::sat_add(est_df2,est_scratch));
        const bool compact_relay = gpu2_fp16_d2h && has_wmma_pf_kernels &&
            cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_HETERO_COMPACT_GTT"));
        hetero_trim_causal_tail = cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_HETERO_TRIM_CAUSAL_TAIL"));
        hetero_overlap_load = cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_HETERO_OVERLAP_LOAD"));
        const auto relay_layout=hetero::HeteroGttLayout::compute(H,32,std::max<int32_t>(max_prefill_m,64),compact_relay);
        const auto host_budget=probe_host_ram_budget();
        const uint64_t host_base=Shape::sat_add(exec_shape.cuda_host_bytes(),relay_layout.total_bytes);
        if(host_base>host_budget.safe_pin_ceiling_bytes) {
            std::cerr<<"[FAIL] Mandatory heterogeneous relay needs "<<host_base<<" pinned bytes, safe budget "
                     <<host_budget.safe_pin_ceiling_bytes<<"\n";
            return 1;
        }
        const bool split_capable=!force_no_lm_split && dump_logits_path.empty() && k_lm_red_pair &&
            k_lm_red_pair->private_segment_fixed_size==0u && t_out_w->ggml_type==mckp::GgmlType::kQ6_K &&
            hetero::valid_split_weight(t_out_w->dims,t_out_w->byte_size,static_cast<uint32_t>(t_out_w->ggml_type),V,H);
        const bool joint=cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_HETERO_JOINT_PLAN"));
        int32_t requested_amd=0;
        bool valid_override=true;
        if(const char* raw=std::getenv("STRATA_KFD_LM_V_AMD")) {
            const std::string_view value(raw);
            const auto parsed=std::from_chars(value.data(),value.data()+value.size(),requested_amd);
            valid_override=parsed.ec==std::errc{} && parsed.ptr==value.data()+value.size() && requested_amd>=0;
        }
        const int32_t legacy_rows=split_capable && V==202048 ? 131328 : 0;
        if(!valid_override && !force_no_lm_split) {
            std::cerr<<"[FAIL] STRATA_KFD_LM_V_AMD must be a nonnegative integer\n";
            return 1;
        }
        const bool explicit_cut=!force_no_lm_split && requested_amd>0;
        if(explicit_cut && !split_capable) {
            std::cerr<<"[FAIL] STRATA_KFD_LM_V_AMD="<<requested_amd<<" requires a compatible split LM output route\n";
            return 1;
        }
        const bool generic=split_capable && (joint ||
            (V!=202048 && cuda_ffn::ampere_opt_in(std::getenv("STRATA_CUDA_SM86_GENERIC_LM_SPLIT"))));
        const auto choice=hetero::native_lm_decision(I,gpu2_split_blocks,dflash2_on,gpu2_fp16_d2h,exec_shape,
            {sum_ffn_bytes,amd_without_lm,amd_cap,nv_dev.free_vram_bytes,host_budget.safe_pin_ceiling_bytes-host_base,t_out_w->byte_size},
            V,legacy_rows,!disable_head_screen,hs_reserve,generic,explicit_cut?requested_amd:0,joint,&ffn_layer_costs);
        if(explicit_cut && !choice.nv_rows) {
            std::cerr<<"[FAIL] STRATA_KFD_LM_V_AMD="<<requested_amd<<" does not fit split geometry or GPU/pinned capacity (V="<<V<<")\n";
            return 1;
        }
        hetero_plan=choice.ffn;
        lm_split_on=choice.nv_rows>0;
        lm_v_amd=choice.amd_rows; lm_v_nv=choice.nv_rows;
        disable_head_screen=!choice.head_screen;
        if(lm_split_on)std::cout<<"[HETERO LM] AMD="<<lm_v_amd<<" NV="<<lm_v_nv
            <<" route="<<(explicit_cut?"explicit":choice.legacy_geometry?"legacy":"generic")<<" predicted LM="<<choice.lm_seconds*1000
            <<" ms (nominal bandwidth, not measured); CUDA resident+scratch="<<choice.lm_cuda<<" B\n";
        if (joint && choice.ffn.enabled && ffn_layer_costs.complete(exec_shape,sum_ffn_bytes))
            std::cout<<"[HETERO FFN COST] k="<<choice.ffn.split_blocks<<" AR layer-join estimate="
                     <<ffn_layer_costs.ar_seconds(choice.ffn.split_blocks,exec_shape)*1e3
                     <<" ms (M=1 memory + wire model only; not measured)\n";
        if (enable_hetero_codec_kv_estimate) {
            std::cout << "[PORT46] fp16_owner_bytes=" << kv_owner.fp16_physical
                      << " codec_owner_bytes=" << kv_owner.codec_physical
                      << " compressed=" << cold
                      << (cold ? (use_rotg4 ? " codec=rotg4:k5v4" : " codec=2bit") : " codec=fp16")
                      << " fp16_rows=" << glob_fp16_cap
                      << " split_blocks=" << hetero_plan.split_blocks
                      << " head_screen=" << (choice.head_screen ? 1 : 0) << "\n";
        }
        if (!hetero_plan.enabled) {
            std::cerr << "[FAIL] Unable to compute valid heterogeneous 2-GPU split plan\n";
            return 1;
        }
        const uint64_t additional_pin=Shape::sat_add(host_base,choice.lm_pin);
        nv_owner_reserve=Shape::sat_add(exec_shape.cuda_reserve(static_cast<uint32_t>(hetero_plan.I_nv)),choice.lm_cuda);
        cuda_pin_budget=Shape::sat_add(exec_shape.cuda_host_bytes(),choice.lm_pin);
        relay_gtt_plan=abi::align_up(relay_layout.total_bytes,abi::kGpuPageSize);
        // Existing system/cgroup pin policy; no pageable/SSD fallback when
        // these mandatory CUDA and KFD relay allocations cannot fit.
        if (additional_pin > host_budget.safe_pin_ceiling_bytes) {
            std::cerr << "[FAIL] Heterogeneous relay requires " << additional_pin
                      << " pinned host bytes, safe budget " << host_budget.safe_pin_ceiling_bytes << "\n";
            return 1;
        }
        std::cout << "[HETERO PLAN] predicted wire only (not inference timing): "
                  << "AR " << exec_shape.relay_bytes(1, false) << " B/"
                  << exec_shape.relay_ms(1, false) << " ms; Verify16 "
                  << exec_shape.relay_bytes(16, gpu2_fp16_d2h) << " B/"
                  << exec_shape.relay_ms(16, gpu2_fp16_d2h) << " ms; PF"
                  << max_prefill_m << " FP16/FP32 return "
                  << exec_shape.relay_bytes(max_prefill_m, true) << "/"
                  << exec_shape.relay_bytes(max_prefill_m, false) << " B; CUDA scratch "
                  << (exec_shape.cuda_scratch_bytes(hetero_plan.I_nv) >> 20) << " MiB; host pin +"
                  << (additional_pin >> 20) << " MiB; CUDA relay batch requested="<<requested_batch
                  <<" effective="<<cuda_batch<<" PF chunks="<<exec_shape.cuda_chunks(max_prefill_m)
                  <<" compact="<<(compact_scratch?"yes":"no")
                  <<" compact_gtt="<<(compact_relay?"yes":"no")
                  <<" trim_causal_tail="<<(hetero_trim_causal_tail?"yes":"no")
                  <<" overlap_load="<<(hetero_overlap_load?"yes":"no")<<"\n";
        if (exec_shape.profile_usable()) {
            const auto wire=exec_shape.wire_cost(static_cast<uint32_t>(max_prefill_m),gpu2_fp16_d2h);
            std::cout<<"[HETERO GEN3 COST] NV H2D/D2H rate="<<transfer.nv_h2d_gbs<<"/"<<transfer.nv_d2h_gbs
                <<" GB/s, AMD D2H/H2D rate="<<transfer.amd_d2h_gbs<<"/"<<transfer.amd_h2d_gbs
                <<" GB/s (0=unmeasured), maximum tile, predicted PF NV bytes H2D/D2H="<<wire.nv_h2d_bytes<<"/"<<wire.nv_d2h_bytes
                <<", calls="<<wire.nv_h2d_calls<<"/"<<wire.nv_d2h_calls
                <<", estimate="<<wire.ms(transfer)<<" ms (not GPU benchmark)\n";
        }
        std::string herr;
        if (!hetero_rt.init(drv, nv_dev.device_index, L, H, hetero_plan.I_nv, /*max_i8_m=*/32,
                            std::max<int32_t>(max_prefill_m, 64), hetero_plan.verify_fp16_d2h,
                            &herr,zero_init,cuda_batch,compact_relay,exec_shape.profile_usable())) {
            std::cerr << "[FAIL] Hetero2GpuRuntime init: " << herr << "\n";
            return 1;
        }
        std::cout << "[HETERO 2GPU] Primary=RX 7800 XT (gfx1101) | Secondary=" << nv_dev.name
                  << " sm_" << nv_dev.cc_major << nv_dev.cc_minor
                  << " (" << (static_cast<double>(nv_dev.free_vram_bytes) / (1024.0 * 1024.0)) << " MiB free)"
                  << " | FFN split: I_amd=" << hetero_plan.I_amd << " (" << (100.0 * hetero_plan.I_amd / I) << "%)"
                  << " / I_nv=" << hetero_plan.I_nv << " (" << (100.0 * hetero_plan.I_nv / I) << "%, "
                  << hetero_plan.split_blocks << "/" << (I / hetero::kQkBlockSize) << " blks)"
                  << " | verify_d2h=" << (hetero_plan.verify_fp16_d2h ? "fp16" : "fp32") << "\n";
    }
#else
    (void)gpu2_fp16_d2h;
    (void)gpu2_graph;
    (void)lm_v_nv;
    (void)k_lm_red_pair;
    (void)enable_hetero_codec_kv_estimate;
    if (gpu2_cuda) {
        if (gpu2_auto) {
            std::cout << "[HETERO 2GPU] --gpu2 auto: built without CUDA sm_86 support, falling back to 1-GPU RX 7800 XT\n";
            gpu2_cuda = false;
        } else {
            std::cerr << "[FAIL] Built without STRATA_KFD_ENABLE_CUDA_SM86=ON\n";
            return 1;
        }
    }
#endif
    const bool hetero_on = hetero_plan.enabled;
    const int32_t I_amd  = hetero_on ? hetero_plan.I_amd : I;
    const auto lm=attention_plan::lm_slice(static_cast<uint32_t>(t_out_w->ggml_type),H,V,lm_v_amd,t_out_w->byte_size);
    if(!lm||lm->cuda_rows!=lm_v_nv||bool(lm->cuda_rows)!=lm_split_on) {
        std::cerr<<"[FAIL] Inconsistent native Q6_K vocabulary partition\n";return 1;
    }
    std::vector<ffn_plan::SplitFfn> ffn_plans;
    ffn_plans.reserve(L);
    uint64_t plan_amd_bytes=0,plan_cuda_bytes=0;
    for(uint32_t l=0;l<L;++l) {
        const auto& w=(*target_layers)[l];
        const auto* g=w[kLayerFfnGate];const auto* u=w[kLayerFfnUp];const auto* d=w[kLayerFfnDown];
        auto p=ffn_plan::split_ffn(static_cast<uint32_t>(g->ggml_type),static_cast<uint32_t>(u->ggml_type),
            static_cast<uint32_t>(d->ggml_type),H,I,I_amd);
        if(!p || p->amd.gate.projection.bytes+p->cuda.gate.projection.bytes!=g->byte_size ||
           p->amd.up.projection.bytes+p->cuda.up.projection.bytes!=u->byte_size ||
           p->amd.down.projection.bytes+p->cuda.down.projection.bytes!=d->byte_size ||
           p->amd.bytes>UINT64_MAX-plan_amd_bytes || p->cuda.bytes>UINT64_MAX-plan_cuda_bytes) {
            std::cerr<<"[FAIL] Invalid physical FFN slice plan at layer "<<l<<"\n";return 1;
        }
        plan_amd_bytes+=p->amd.bytes;plan_cuda_bytes+=p->cuda.bytes;
        ffn_plans.push_back(*p);
    }
#ifdef STRATA_KFD_HAS_CUDA_SM86
    // Exact FFN slice geometry, plus the planner's conservative reserve for
    // scratch/driver/LM. CUDA pin and rounded KFD relay BO are distinct.
    if (report_memory && hetero_on) {
        const uint64_t nv_budget=hetero::HeteroExecutionShape::sat_add(plan_cuda_bytes,nv_owner_reserve);
        std::cerr<<"[KFD OWNER PLAN] nv_budget="<<nv_budget
                 <<" cuda_pin_budget="<<cuda_pin_budget<<" relay_gtt_bytes="<<relay_gtt_plan
                 <<" scope=placement_estimate_not_allocation\n";
    }
#endif


    // Experimental load-time path (STRATA_KFD_STREAM_REPACK=1, default OFF):
    // stream each repacked matrix through two small VRAM slots and let the
    // tile-SOA kernel write the final slab directly. This removes the initial
    // final-slab upload and the temporary-to-slab SDMA copy-back, and overlaps
    // the next chunk upload with the previous repack kernel. Covers the AMD
    // target layers, the AMD output-head slice and DFlash-2 drafter; NV FFN
    // uploads still use the hetero CUDA path, and --skip-repack keeps its
    // exact existing behavior. STRATA_KFD_DIRECT_VRAM_LOAD=1 writes the two
    // stream slots from the host through their CPU mapping instead.
    uint32_t rp_seq = slot->seq_verify_done;
    std::array<KernargArena,2> stream_arenas;
    KfdQueue stream_queue{};
    pm4::ComputeRing stream_cq_ring{};
    KfdBuffer stream_ib{}, stream_tmp{};
    std::array<pm4::StaticIB, 2> stream_ib_slots{};
    OrderedRepackSlots stream_leases;
    uint32_t stream_next_slot = 0u;
    uint64_t stream_chunks = 0u;
    uint32_t stream_seq = 0u;
    uint64_t stream_fence_va = 0u;
    volatile uint32_t* stream_fence_mem = nullptr;
    std::chrono::steady_clock::time_point stream_start{};
    if (stream_repack) {
        // Two disjoint command records plus an isolated EOP cache line in a
        // single page. Each IB contains exactly one barrier and one dispatch.
        constexpr uint32_t kSlotDw=(10u+pm4::StaticIB::dispatch_dw(16)+15u)&~15u;
        constexpr uint64_t fence_offset=2u*kSlotDw*4u;
        static_assert(fence_offset%64==0&&fence_offset+64<=abi::kGpuPageSize);
        auto sib = drv.alloc_buffer(MemoryDomain::GttCoherent, abi::kGpuPageSize, true,
                                    abi::kGpuPageSize, true, /*zero_init=*/false);
        auto stmp = drv.alloc_buffer(MemoryDomain::VramData, 2ull * *repack_stream_slot_bytes,
                                     direct_vram_load, abi::kGpuPageSize, false,
                                     /*zero_init=*/false);
        auto sq = drv.create_compute_queue(65536u, 7u);
        if (!sib || !sib->host_ptr || !stmp || !sq ||
            (direct_vram_load && stmp->host_ptr == nullptr) ||
            !stream_arenas[0].init(drv,abi::kGpuPageSize,MemoryDomain::GttCoherent,false)||
            !stream_arenas[1].init(drv,abi::kGpuPageSize,MemoryDomain::GttCoherent,false)) {
            std::cerr << "[FAIL] Stream repack setup failed\n";
            return 1;
        }
        stream_ib = *sib;
        stream_tmp = *stmp;
        stream_fence_va = stream_ib.gpu_va + fence_offset;
        stream_fence_mem = reinterpret_cast<volatile uint32_t*>(
            static_cast<uint8_t*>(stream_ib.host_ptr) + fence_offset);
        *stream_fence_mem = 0u;
        stream_queue = *sq;
        stream_cq_ring = stream_queue.as_compute_ring();
        stream_ib_slots[0] = pm4::StaticIB{
            static_cast<uint32_t*>(stream_ib.host_ptr), stream_ib.gpu_va, 0u, kSlotDw};
        stream_ib_slots[1] = pm4::StaticIB{
            static_cast<uint32_t*>(stream_ib.host_ptr) + kSlotDw,
            stream_ib.gpu_va + kSlotDw*4ull, 0u, kSlotDw};
        stream_start = std::chrono::steady_clock::now();
    }
    auto await_stream_seq=[&](uint32_t seq){
        return spin_wait_gtt_seq(stream_fence_mem,seq,500'000'000u);
    };
    auto stream_repack_upload = [&](const uint8_t* src, uint64_t dst_va, uint32_t qt,
                                    uint64_t bytes, int32_t N, int32_t K,
                                    uint64_t src_stride = 0) -> bool {
        const auto* rk = repack_kernel_for(qt);
        if (!rk || N <= 0 || K <= 0 || (K & 255) || (N & 15) || !bytes || bytes % static_cast<uint64_t>(N)) {
            return false;
        }
        const uint32_t nb = static_cast<uint32_t>(K / 256);
        const uint64_t row_bytes = bytes / static_cast<uint64_t>(N);
        const uint64_t stride = src_stride ? src_stride : row_bytes;
        if (stride < row_bytes) return false;
        const uint64_t stream_slot_bytes = *repack_stream_slot_bytes;
        const uint32_t batch = repack_batch_rows_cap(bytes, static_cast<uint32_t>(N),
                                                     stream_slot_bytes);
        if (!batch || (batch & 15u)) return false;
        for (int32_t row = 0; row < N; row += static_cast<int32_t>(batch)) {
            const int32_t rows = std::min<int32_t>(static_cast<int32_t>(batch), N - row);
            if (rows <= 0 || (rows & 15)) return false;
            const uint32_t s = stream_next_slot;
            stream_next_slot ^= 1u;
            if (!stream_leases.acquire(s,await_stream_seq)) return false;
            stream_arenas[s].reset(); // Only this slot is retired, not necessarily its peer.
            const uint64_t tmp_va = stream_tmp.gpu_va +
                static_cast<uint64_t>(s) * stream_slot_bytes;
            const uint64_t nbytes = static_cast<uint64_t>(rows) * row_bytes;
            const uint8_t* chunk_src = src + static_cast<uint64_t>(row) * stride;
            if (direct_vram_load) {
                auto* slot_host = static_cast<uint8_t*>(stream_tmp.host_ptr) +
                    static_cast<uint64_t>(s) * stream_slot_bytes;
                if (stride == row_bytes) {
                    stage_copy_bytes(slot_host, chunk_src, static_cast<size_t>(nbytes),
                                     stage_stream_copy, *staging_copy_threads);
                } else {
                    stage_copy_rows(slot_host, chunk_src, static_cast<size_t>(rows),
                                    static_cast<size_t>(row_bytes),
                                    static_cast<size_t>(stride),
                                    stage_stream_copy, *staging_copy_threads);
                }
                flush_cpu_vram_writes(slot_host);
                direct_load_bytes += nbytes;
            } else {
                if (stride == row_bytes) {
                    if (!staging.upload_tensor(chunk_src, tmp_va, nbytes)) return false;
                } else {
                    if (!staging.upload_rows(chunk_src, tmp_va,
                                             static_cast<uint64_t>(rows),
                                             row_bytes, stride)) return false;
                }
                if (!staging.flush_all()) return false;
            }
            auto& ib = stream_ib_slots[s];
            ib.size_dw = 0u;
            ib.emit_intra_chain_barrier();
            if (!HsacoRegistry::emit_kernel(
                    ib, stream_arenas[s], drv, *rk,
                    static_cast<uint32_t>(rows / 16), nb, 1u, 16u, 1u, 1u,
                    RepackTile16Args{tmp_va,
                                     dst_va + static_cast<uint64_t>(row) * row_bytes,
                                     rows, static_cast<int32_t>(nb)})) {
                return false;
            }
            ib.finalize();
            if(++stream_seq==0)++stream_seq; // zero denotes no outstanding slot
            if(!stream_leases.submit(s,stream_seq,[&]{
                return stream_cq_ring.submit_ib_step(ib,stream_fence_va,stream_seq,false);
            }))return false;
            ++stream_chunks;
        }
        return true;
    };
    auto upload_tensor_or_repack = [&](const uint8_t* src, void* dst_host, uint64_t dst_va,
                                       uint64_t bytes, uint32_t qt, int32_t N, int32_t K,
                                       uint64_t src_stride = 0) -> bool {
        if (stream_repack && repack_kernel_for(qt)) {
            return stream_repack_upload(src, dst_va, qt, bytes, N, K, src_stride);
        }
        if (direct_slab_host) {
            // Publish once after the whole layer slab is filled.
            const bool ok = src_stride && src_stride != bytes / static_cast<uint64_t>(std::max(N, 1))
                ? direct_copy_rows_to_vram(dst_host, src,
                                           static_cast<uint64_t>(std::max(N, 1)),
                                           bytes / static_cast<uint64_t>(std::max(N, 1)),
                                           src_stride, stage_stream_copy,
                                           *staging_copy_threads, /*publish=*/false)
                : direct_copy_bytes_to_vram(dst_host, src, bytes, stage_stream_copy,
                                            *staging_copy_threads, /*publish=*/false);
            if (!ok) return false;
            direct_load_bytes += bytes;
            return true;
        }
        return staging.upload_tensor(src, dst_va, bytes, staging_upload_max_gap);
    };

    for (uint32_t l = 0; l < L; ++l) {
        const auto& [t_an,t_pan,t_fn,t_pfn,t_qn,t_kn,t_q,t_k,t_v,t_g,t_o,t_fg,t_fu,t_fd]=
            (*target_layers)[l];

        const auto& physical=ffn_plans[l];
        const auto& ap=physical.amd;
        const uint32_t qt_fg=ap.gate.projection.wire,qt_fu=ap.up.projection.wire,qt_fd=ap.down.projection.wire;
        const uint64_t sz_fg_amd=ap.gate.projection.bytes,sz_fu_amd=ap.up.projection.bytes,
            sz_fd_amd=ap.down.projection.bytes;

        const auto* fd_raw = static_cast<const uint8_t*>(t_fd->host_ptr);
#ifdef STRATA_KFD_HAS_CUDA_SM86
        hetero::ScopedHeteroLayerUpload nv_upload;
        if (hetero_on) {
            // Shapes and byte lengths for every layer were checked before CUDA init.
            cuda_ffn::LayerUploadDesc udesc{};
            udesc.layer_idx  = l;
            udesc.qt_gate    = qt_fg;
            udesc.qt_up      = qt_fu;
            udesc.qt_down    = qt_fd;
            const auto& np=physical.cuda;
            udesc.raw_gate   = static_cast<const uint8_t*>(t_fg->host_ptr) + np.gate.source_offset;
            udesc.bytes_gate = np.gate.projection.bytes;
            udesc.raw_up     = static_cast<const uint8_t*>(t_fu->host_ptr) + np.up.source_offset;
            udesc.bytes_up   = np.up.projection.bytes;
            udesc.raw_down   = fd_raw + np.down.source_offset;
            udesc.bytes_down = np.down.projection.bytes;
            udesc.down_stride = np.down.source_stride;
            std::string uerr;
            if (!nv_upload.start(hetero_overlap_load,[&hetero_rt,udesc](std::string& e) {
                return hetero_rt.upload_layer(udesc,&e);
            },uerr)) {
                std::cerr << "[FAIL] RTX 3060 upload layer " << l << ": " << uerr << "\n";
                return 1;
            }
        }
#endif

        uint64_t off = 0;
        bool slab_ok=true;
        auto place_sz = [&](uint64_t bytes) -> uint64_t {
            const auto pos=attention_plan::reserve_aligned(off,bytes);
            if(!pos)slab_ok=false;
            return pos.value_or(0);
        };
        auto place = [&](const loader::LoadedTensorView* tv) { return place_sz(tv->byte_size); };
        const uint64_t o_an = place(t_an), o_pan = place(t_pan), o_fn = place(t_fn), o_pfn = place(t_pfn);
        const uint64_t o_qn = place(t_qn), o_kn = place(t_kn);
        const uint64_t o_q = place(t_q), o_k = place(t_k), o_v = place(t_v), o_g = place(t_g), o_o = place(t_o);
        const uint64_t o_fg = place_sz(sz_fg_amd), o_fu = place_sz(sz_fu_amd), o_fd = place_sz(sz_fd_amd);

        if(!slab_ok){std::cerr<<"[FAIL] Native layer slab extent overflow at layer "<<l<<"\n";return 1;}
        auto slab = drv.alloc_buffer(MemoryDomain::VramData, off,
                                     /*cpu_map=*/direct_slab_host,
                                     abi::kGpuPageSize, false, /*zero_init=*/false);
        if (!slab) {
            std::cerr << "[FAIL] VRAM alloc failed at layer " << l << ": " << slab.error().message << "\n";
            return 1;
        }
        auto copy_t = [&](uint64_t o, const loader::LoadedTensorView* tv) -> bool {
            if (direct_slab_host) {
                auto* dst = static_cast<uint8_t*>(slab->host_ptr) + o;
                if (!direct_copy_bytes_to_vram(dst, tv->host_ptr, tv->byte_size,
                                               stage_stream_copy, *staging_copy_threads,
                                               /*publish=*/false)) {
                    return false;
                }
                direct_load_bytes += tv->byte_size;
                return true;
            }
            return staging.upload_tensor(tv->host_ptr, slab->gpu_va + o, tv->byte_size,
                                         staging_upload_max_gap);
        };
        // Bind each matrix to the exact allocated extent before either
        // streaming the repack or staging the original rows for deferred repack.
        auto& lv=layers[l];
        auto copy_q = [&](attention_plan::Matrix& matrix,uint64_t o,const loader::LoadedTensorView* tv,
                          int32_t rows,int32_t cols) -> bool {
            if(o>slab->size||tv->byte_size>slab->size-o||o>UINT64_MAX-slab->gpu_va)return false;
            const auto bound=attention_plan::matrix(static_cast<uint32_t>(tv->ggml_type),
                rows,cols,tv->byte_size,slab->gpu_va+o);
            if(!bound)return false;
            matrix=*bound;
            return upload_tensor_or_repack(static_cast<const uint8_t*>(tv->host_ptr),
                direct_slab_host?static_cast<uint8_t*>(slab->host_ptr)+o:nullptr,
                matrix.va,matrix.bytes,matrix.wire,matrix.n,matrix.k);
        };
        auto upload_down = [&] {
            const auto dst = slab->gpu_va + o_fd;
            if (!hetero_on) {
                return upload_tensor_or_repack(
                    fd_raw, direct_slab_host ? static_cast<uint8_t*>(slab->host_ptr) + o_fd : nullptr,
                    dst, sz_fd_amd, qt_fd, H, I_amd);
            }
            const uint64_t full_stride = ap.down.source_stride;
            if (stream_repack && repack_kernel_for(qt_fd)) {
                return stream_repack_upload(fd_raw, dst, qt_fd, sz_fd_amd, H, I_amd, full_stride);
            }
            if (direct_slab_host) {
                auto* dst_host = static_cast<uint8_t*>(slab->host_ptr) + o_fd;
                if (!direct_copy_rows_to_vram(
                        dst_host, fd_raw, static_cast<uint64_t>(H),
                        ap.down.projection.row_bytes, full_stride,
                        stage_stream_copy, *staging_copy_threads, /*publish=*/false)) {
                    return false;
                }
                direct_load_bytes += sz_fd_amd;
                return true;
            }
            return staging.upload_rows(fd_raw, dst, static_cast<uint64_t>(H),
                                       ap.down.projection.row_bytes, full_stride);
        };
        if (!copy_t(o_an, t_an) || !copy_t(o_pan, t_pan) || !copy_t(o_fn, t_fn) || !copy_t(o_pfn, t_pfn) ||
            !copy_t(o_qn, t_qn) || !copy_t(o_kn, t_kn) ||
            !copy_q(lv.attn.q,o_q, t_q, Q, H) || !copy_q(lv.attn.k,o_k, t_k, KV, H) || !copy_q(lv.attn.v,o_v, t_v, KV, H) ||
            !copy_q(lv.attn.gate,o_g, t_g, Q, H) || !copy_q(lv.attn.o,o_o, t_o, H, Q) ||
            !upload_tensor_or_repack(static_cast<const uint8_t*>(t_fg->host_ptr),
                                     direct_slab_host ? static_cast<uint8_t*>(slab->host_ptr) + o_fg : nullptr,
                                     slab->gpu_va + o_fg, sz_fg_amd, qt_fg, I_amd, H) ||
            !upload_tensor_or_repack(static_cast<const uint8_t*>(t_fu->host_ptr),
                                     direct_slab_host ? static_cast<uint8_t*>(slab->host_ptr) + o_fu : nullptr,
                                     slab->gpu_va + o_fu, sz_fu_amd, qt_fu, I_amd, H) ||
            !upload_down()) {
            std::cerr << "[FAIL] SDMA upload failed at layer " << l << "\n";
            return 1;
        }
        if (direct_slab_host) flush_cpu_vram_writes(slab->host_ptr);
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (hetero_on) {
            std::string uerr;
            if (!nv_upload.finish(uerr)) {
                std::cerr<<"[FAIL] RTX 3060 overlapping upload layer "<<l<<": "<<uerr<<"\n";
                return 1;
            }
            overlapped_layers+=uint64_t(hetero_overlap_load);
        }
#endif

        lv.slab           = *slab;
        lv.attn_norm      = slab->gpu_va + o_an;
        lv.post_attn_norm = slab->gpu_va + o_pan;
        lv.ffn_norm       = slab->gpu_va + o_fn;
        lv.post_ffw_norm  = slab->gpu_va + o_pfn;
        lv.attn_q_norm    = slab->gpu_va + o_qn;
        lv.attn_k_norm    = slab->gpu_va + o_kn;
        lv.w_ffn_gate = slab->gpu_va + o_fg;
        lv.w_ffn_up   = slab->gpu_va + o_fu;
        lv.w_ffn_down = slab->gpu_va + o_fd;
        lv.ffn = ap.local();

        total_weight_bytes += slab->size;
    }

    // Binding receipt, not an inference success or a performance receipt.
    std::cout<<"[KFD FFN PLAN] layers="<<L<<" AMD_payload_bytes="<<plan_amd_bytes
        <<" CUDA_payload_bytes="<<plan_cuda_bytes<<" placement="<<(hetero_on?"split":"AMD")
        <<" operator=gate_up_silu_down source=physical_GGUF\n";
    // Source offsets and upload spans are no longer needed; execution retains
    // only the immutable local matrix and activation contracts.
    std::vector<ffn_plan::SplitFfn>().swap(ffn_plans);
    finish_memory_phase("ffn_owners");

    const uint64_t out_w_bytes_amd=lm->amd_bytes;
    auto out_norm_buf = drv.alloc_buffer(MemoryDomain::VramData, t_out_norm->byte_size,
                                         direct_slab_host, abi::kGpuPageSize, false,
                                         /*zero_init=*/false);
    auto out_w_buf    = drv.alloc_buffer(MemoryDomain::VramData, out_w_bytes_amd,
                                         direct_slab_host, abi::kGpuPageSize, false,
                                         /*zero_init=*/false);
    if (!out_norm_buf || !out_w_buf) {
        std::cerr << "[FAIL] Output head VRAM alloc failed\n";
        return 1;
    }
    auto upload_out_norm = [&]() -> bool {
        if (!direct_slab_host) {
            return staging.upload_tensor(t_out_norm->host_ptr, out_norm_buf->gpu_va,
                                         t_out_norm->byte_size, staging_upload_max_gap);
        }
        if (!direct_copy_bytes_to_vram(out_norm_buf->host_ptr, t_out_norm->host_ptr,
                                       t_out_norm->byte_size, stage_stream_copy,
                                       *staging_copy_threads)) {
            return false;
        }
        direct_load_bytes += t_out_norm->byte_size;
        return true;
    };
    if (!upload_out_norm() ||
        !upload_tensor_or_repack(static_cast<const uint8_t*>(t_out_w->host_ptr),
                                 direct_slab_host ? out_w_buf->host_ptr : nullptr,
                                 out_w_buf->gpu_va, out_w_bytes_amd,
                                 static_cast<uint32_t>(t_out_w->ggml_type), lm_v_amd, H) ||
        !staging.flush_all()) {
        std::cerr << "[FAIL] Output head SDMA upload/flush failed\n";
        return 1;
    }
    if (direct_slab_host) flush_cpu_vram_writes(out_w_buf->host_ptr);
#ifdef STRATA_KFD_HAS_CUDA_SM86
    if (lm_split_on) {
        std::string lerr;
        const uint8_t* raw_nv = static_cast<const uint8_t*>(t_out_w->host_ptr) + lm->cuda_offset;
        // Match AMD gemm_wmma_q6k_lmhead_argmax_kernel's exact sign_mul scaling (glimmer_dflash2_gfx1101.hip:15722)
        // so AMD and RTX 3060 compare identical unscaled dot-product logits (KL = 0).
        const float lm_sign_mul = (out_mult < 0.0f) ? -1.0f : (out_mult > 0.0f ? 1.0f : 0.0f);
        if (!hetero_rt.upload_lm_head_q6k(raw_nv, lm->cuda_rows, lm->amd_rows, lm_sign_mul, &lerr)) {
            std::cerr << "[FAIL] RTX 3060 Vocab-Parallel LM-Head upload failed: " << lerr << "\n";
            return 1;
        }
        const int pct_amd = static_cast<int>((100.0 * lm_v_amd / V) + 0.5);
        std::cout << "[HETERO 2GPU] " << pct_amd << "/" << (100 - pct_amd)
                  << " Vocab-Parallel LM-Head active: AMD=" << lm_v_amd
                  << " (" << (static_cast<double>(out_w_bytes_amd) / (1024.0 * 1024.0)) << " MiB)"
                  << " | NV=" << lm_v_nv
                  << " (" << (static_cast<double>(t_out_w->byte_size - out_w_bytes_amd) / (1024.0 * 1024.0))
                  << " MiB, KL=0 exact merge)\n";
    }
#endif
    finish_memory_phase("lm_binding");
#ifdef STRATA_KFD_HAS_CUDA_SM86
    if (hetero_on) {
        std::string serr;
        const int32_t replay_rows = !gpu2_graph ? 0 :
            (dflash2_on || bench_v16 || prefill16) ? (tree32_mode ? 32 : 16) : 1;
        if (!hetero_rt.start_worker(&serr, replay_rows)) {
            std::cerr << "[FAIL] Hetero2GpuRuntime start_worker: " << serr << "\n";
            return 1;
        }
        std::cout << "[HETERO 2GPU] RTX 3060 uploaded "
                  << (static_cast<double>(hetero_rt.nv_vram_used_bytes()) / (1024.0 * 1024.0))
                  << " MiB (repack=" << hetero_rt.nv_repack_ms() << " ms), overlapped_upload_layers="
                  << overlapped_layers << ", relay thread active"
                  << " graph_rows=" << replay_rows << "\n";
    }
#endif
    if (!dflash2_on) {
        drv.free_buffer(*stg_a);
        drv.free_buffer(*stg_b);
    }
    total_weight_bytes += out_norm_buf->size + out_w_buf->size;

    finish_memory_phase("target_lm_upload");
    // 5. Plan KV caches. Defer allocation until the weight repack has finished.
    if (kv_2bit) {
        std::cout << "  Global KV budget=" << KvLayout::bytes_for(ctx_len)
                  << " fp16_rows=" << glob_fp16_cap << " compressed=" << cold << "\n";
        if (fp16_budget.used_rotg4_budget || fp16_budget.rejected_budget) {
            std::cout << "  [PORT36] rotg4_fp16_budget=" << fp16_budget.used_rotg4_budget
                      << " rotg4_slab_bytes=" << fp16_budget.slab_bytes
                      << " fp16_limit=" << fp16_limit << "\n";
        }
        if (cold) std::cout << "  [EXPERIMENTAL] Lossy global KV beyond the FP16 budget. Long-context KL gate pending.\n";
    }
    const uint64_t swa_kv_bytes = kv_owner.swa_payload, glob_kv_bytes = kv_owner.global_payload;
    uint64_t total_kv_bytes = kv_owner.fp16_payload;
    kv2bit::GlobalKvPool2BitLayout kv2bit_layout{};
    KfdBuffer kv2bit_slab{};
    const uint64_t compressed_kv_bytes=kv_owner.codec_payload;
    if(cold&&!kv2bit::fits_live_kv_budget(drv.vram_used_bytes(),amd_cap,total_kv_bytes,
                                         compressed_kv_bytes,abi::kGpuPageSize)){
        std::cerr<<"[FAIL] Actual allocated weights + required KV slabs exceed this GPU VRAM cap\n";
        return 1;
    }
    KfdBuffer gtt_tree32_buf{};
    GttTreeControl32* tree32_slot = nullptr;
    if (tree32_mode) {
        auto t32_res = drv.alloc_buffer(MemoryDomain::GttCoherent, abi::kGpuPageSize, true);
        if (!t32_res) {
            std::cerr << "[FAIL] GttTreeControl32 GTT alloc failed\n";
            return 1;
        }
        gtt_tree32_buf = *t32_res;
        tree32_slot = static_cast<GttTreeControl32*>(gtt_tree32_buf.host_ptr);
    }

    // 6. Allocate activation buffers, the DFlash-2 taps and StaticIBs.
    // Use the same selection for allocation and dispatch. A single missing
    // fusion requires full-sized separate FP32 gate and up projections.
    const auto wide_gu = [&](const LayerVram& lv) -> const elf::ResolvedKernel* {
        if (I_amd < 4096) return nullptr;
        if (lv.ffn.gate.wire == 18u && lv.ffn.up.wire == 18u) return k_wmma_gu128_xx_256;
        if (lv.ffn.gate.wire == 21u && lv.ffn.up.wire == 21u) return k_wmma_gu128_ss_256;
        if (lv.ffn.gate.wire == 18u && lv.ffn.up.wire == 21u) return k_wmma_gu128_xs_256;
        if (lv.ffn.gate.wire == 12u && lv.ffn.up.wire == 12u) return k_wmma_gu128_q44_256;
        if (lv.ffn.gate.wire == 13u && lv.ffn.up.wire == 13u) return k_wmma_gu128_q55_256;
        if (lv.ffn.gate.wire == 12u && lv.ffn.up.wire == 13u) return k_wmma_gu128_q45_256;
        if (lv.ffn.gate.wire == 13u && lv.ffn.up.wire == 12u) return k_wmma_gu128_q54_256;
        return nullptr;
    };
    const bool all_wide_fused = max_prefill_m >= 128 &&
        std::all_of(layers.begin(), layers.end(), [&](const auto& lv) { return wide_gu(lv) != nullptr; });
    const auto select_kv_split_kernel=[&](const LayerVram& lv)->const elf::ResolvedKernel* {
        const auto& k=lv.attn.k;const auto& v=lv.attn.v;
        if(k.n!=v.n||k.k!=v.k)return nullptr;
        const elf::ResolvedKernel* selected=nullptr;
        if(k.wire==12u&&v.wire==13u)selected=k_kv_12_13;
        else if(k.wire==12u&&v.wire==14u)selected=k_kv_12_14;
        else if(k.wire==13u&&v.wire==13u)selected=k_kv_13_13;
        else if(k.wire==13u&&v.wire==14u)selected=k_kv_13_14;
        else if(k.wire==14u&&v.wire==14u)selected=k_kv_14_14;
        return native_repacker_compatible(selected,offsetof(KvPairSplitk1WaveArgs,K)+sizeof(int32_t))?
            selected:nullptr;
    };
    const bool split_pair=std::any_of(layers.begin(),layers.end(),[&](const auto& lv){
        return select_kv_split_kernel(lv)!=nullptr;
    });
    static_assert(kVerifyBindingBytes==sizeof(kv_batch::Bindings));
    const auto verify_resources=plan_live_verify_resources(lazy_verify_resources,
        dflash2_on,bench_v16,prefill16,cold,tree32_mode,split_pair,!skip_repack);
    // Zero bytes is a deliberate absence, not an allocation failure.
    auto alloc_live=[&](MemoryDomain domain,uint64_t bytes,bool mapped=false,bool executable=false,bool zero=true)->Result<KfdBuffer>{
        if(!bytes)return KfdBuffer{};
        return drv.alloc_buffer(domain,bytes,mapped,abi::kGpuPageSize,executable,zero);
    };
    const int32_t verify_m = tree32_mode ? 32 : 16;
    const bool scalar_scratch=scalar_only_scratch(lazy_verify_resources,row_prefill,verify_resources);
    const auto scratch=prefill_scratch_rows(scalar_scratch?1u:static_cast<uint32_t>(max_prefill_m),
        scalar_scratch?1u:static_cast<uint32_t>(verify_m),has_wmma_pf_kernels,k_post_b_f16!=nullptr,cold);
    const int32_t lm_tiles = lm->amd_tiles(32); // bn_waves = 2 -> 32 rows/tile
    const int32_t max_width = std::max(H, I_amd);
    const auto xf16_bytes = fp16_activation_bytes(scratch.activation, std::max(H, Q), I_amd, all_wide_fused);
    const bool dx_cpu_map = activation_cpu_mapped(zero_init, bench_v16);
    auto d_x         = drv.alloc_buffer(MemoryDomain::VramData, scratch.activation * H * 4, dx_cpu_map,
                                        abi::kGpuPageSize, false, zero_init);
    auto d_norm      = drv.alloc_buffer(MemoryDomain::VramData, scratch.norm * H * 4, false);
    auto d_xf16      = drv.alloc_buffer(MemoryDomain::VramData, xf16_bytes, false);
    auto d_xi8       = drv.alloc_buffer(MemoryDomain::VramData, scratch.quant * max_width, false);
    auto d_xscale    = drv.alloc_buffer(MemoryDomain::VramData, scratch.quant * (max_width / 32) * 4, false);
    const auto kv_part_bytes=verify_resources.split_k?4*scratch.verify*KV*4:0;
    auto d_k_part=alloc_live(MemoryDomain::VramData,kv_part_bytes);
    auto d_v_part=alloc_live(MemoryDomain::VramData,kv_part_bytes);
    if(bool(d_k_part)!=bool(d_v_part)) {
        auto& allocated=d_k_part?*d_k_part:*d_v_part;
        if(!drv.free_buffer(allocated))return 1;
    }
    auto d_attn_out  = drv.alloc_buffer(MemoryDomain::VramData, scratch.attention * Q * 4, false);
    const auto ffn = ffn_scratch_bytes(scratch.activation, I_amd, all_wide_fused);
    // Wide prefill projects just its final row. Only verify and short tails
    // reduce more logits, with at most 16 (or Tree32's 32) rows.
    const auto* short_lm_env=std::getenv("STRATA_KFD_SHORT_PREFILL_LAST_LM");
    const bool compact_short_lm=short_lm_env&&std::string_view(short_lm_env)=="1"&&
        !k_lm_q6k->kernarg_preload;
    const auto lm_partial_bytes=lm->partial_plane_bytes(row_prefill,compact_short_lm,
        verify_resources.build_verify?uint32_t(verify_m):0u);
    auto d_part_val  = drv.alloc_buffer(MemoryDomain::VramData, lm_partial_bytes, false);
    auto d_part_idx  = drv.alloc_buffer(MemoryDomain::VramData, lm_partial_bytes, false);
    auto d_btaps_f16=alloc_live(MemoryDomain::VramData,verify_resources.capture_taps?
                               (dflash2_on?scratch.activation:scratch.verify)*5*H*2:0);
    const bool hot_pf128_mode =
        enable_pf128_hot && cold && row_prefill && has_wmma_pf_kernels &&
        max_prefill_m >= 128;
    const bool split_hot =
        cold && row_prefill && (max_prefill_m == 64 || hot_pf128_mode) &&
        has_wmma_pf_kernels;
    constexpr uint32_t decode_slice_bytes=256u<<10;
    const uint32_t decode_bytes=(lazy_verify_resources&&!row_prefill)?decode_slice_bytes:1u<<20;
    enable_pf384 = enable_pf384 && (max_prefill_m >= 512);
    const auto ib_bytes = decode_bytes + prefill_ib_bytes(max_prefill_m, split_hot, enable_pf384);
    // Command buffers are fully emitted by the host before any dispatch; an
    // initial zero fill cannot be observed by the queue.
    auto ib_decode   = drv.alloc_buffer(MemoryDomain::VramData, ib_bytes, true, abi::kGpuPageSize, true, /*zero_init=*/false);
    // The inline GTT token array covers up to 128 rows. Wider streams must
    // never fall back to it on allocation failure.
    KfdBuffer d_pf_btoks{};
    if (static_cast<size_t>(max_prefill_m) > std::size(slot->pf64_btoks)) {
        auto buf = drv.alloc_buffer(MemoryDomain::GttCoherent, abi::kGpuPageSize, true,
                                    abi::kGpuPageSize, false, zero_init);
        if (!buf) {
            std::cerr << "[FAIL] Wide prefill GTT token buffer allocation failed\n";
            return 1;
        }
        d_pf_btoks = *buf;
    }
    auto ib_v16_pre=alloc_live(MemoryDomain::VramData,verify_resources.pre_bytes,true,true,false);
    auto ib_v16_post=alloc_live(MemoryDomain::VramData,verify_resources.post_bytes,true,true,false);
    auto ib_repack=alloc_live(MemoryDomain::GttCoherent,verify_resources.repack_bytes,true,true,false);
    if (!d_x || !d_norm || !d_xf16 || !d_xi8 || !d_xscale || !d_attn_out ||
        !d_part_val || !d_part_idx || !d_btaps_f16 ||
        !ib_decode || !ib_v16_pre || !ib_v16_post || !ib_repack) {
        std::cerr << "[FAIL] Scratch/control buffer alloc failed\n";
        return 1;
    }

    // Only transient activations share this slab. ACE may borrow it after
    // target prefill retires. Overlapped verification keeps separate scratch.
    const auto sr = has_shared_row_kernels ? shared_row_scratch_bytes(row_prefill, swa_ar, ctx_len, cold)
                                           : SharedRowScratchBytes{};
    const bool borrow_wide_up=row_prefill&&has_wmma_pf_kernels&&max_prefill_m>=64&&
        std::getenv("STRATA_KFD_WIDE_PROJ_BORROW_UP")&&std::string_view(std::getenv("STRATA_KFD_WIDE_PROJ_BORROW_UP"))=="1";
    const auto layout=layer_scratch_layout(scratch,Q,KV,H,ffn,sr.total,scalar_scratch?1u:16u,borrow_wide_up);
    auto layer_buf = drv.alloc_buffer(MemoryDomain::VramData, layout.total, false);
    if (!layer_buf && layout.total > layout.required) {
        // As before, lack of space for optional split attention is nonfatal.
        layer_buf = drv.alloc_buffer(MemoryDomain::VramData, layout.required, false);
    }
    if (!layer_buf) {
        std::cerr << "[FAIL] Layer scratch allocation failed\n";
        return 1;
    }
    const uint64_t d_q_va = layer_buf->gpu_va;
    const uint64_t d_gate_va = d_q_va + layout.gate;
    const uint64_t d_k_va = d_q_va + layout.k;
    const uint64_t d_v_va = d_q_va + layout.v;

    // Optional 4.06 MiB scratch for RotG4 Split-K 2-pass cooperative decode (only when cold && use_rotg4_splitk).
    constexpr uint32_t kRotG4SplitMaxStats = 8192u;
    constexpr uint64_t kRotG4PartABytes = uint64_t{kRotG4SplitMaxStats} * 128ull * sizeof(float); // 4,194,304 B
    constexpr uint64_t kRotG4PartMBytes = uint64_t{kRotG4SplitMaxStats} * sizeof(float);          //    32,768 B
    constexpr uint64_t kRotG4SplitBytes = kRotG4PartABytes + 2ull * kRotG4PartMBytes;              // 4,259,840 B
    KfdBuffer d_rotg4_split{};
    if (cold && use_rotg4_splitk) {
        if (auto buf = drv.alloc_buffer(MemoryDomain::VramData, kRotG4SplitBytes, false)) {
            d_rotg4_split = *buf;
        } else {
            use_rotg4_splitk = false;
        }
    }
    const uint64_t rotg4_part_a_va = d_rotg4_split.gpu_va;
    const uint64_t rotg4_part_m_va = rotg4_part_a_va + kRotG4PartABytes;
    const uint64_t rotg4_part_l_va = rotg4_part_m_va + kRotG4PartMBytes;
    const uint64_t d_ffn_gate_va = layer_buf->gpu_va;
    const uint64_t d_ffn_up_va = d_ffn_gate_va + layout.up;
    const uint64_t d_proj_out_va = d_ffn_gate_va + layout.proj;
    const bool use_shared_row = has_shared_row_kernels && layer_buf->size >= layout.total;
    const uint64_t part_o = d_q_va + layout.partial;
    const uint64_t part_m = part_o + sr.output;
    const uint64_t part_l = part_m + sr.stats;

    auto cq_res = drv.create_compute_queue(65536u, 7u);
    if (!cq_res) {
        std::cerr << "[FAIL] Compute queue creation failed\n";
        return 1;
    }
    auto cq_ring = cq_res->as_compute_ring();
    const uint64_t argmax_va = gtt_buf->gpu_va + offsetof(GttControlSlot, argmax);
    const uint64_t state_va  = gtt_buf->gpu_va; // token_id + pos at offset 0 == StepStateDev!

    KernargArena arena;
    if (!arena.init(drv, 8ull << 20, MemoryDomain::GttCoherent, /*zero_init=*/false)) return 1;

    Df2KfdEngine df2_engine;

    // 7. One-shot Tile-SOA 16-row repack via KFD PM4 + SDMA v6 copy-back (0 B steady extra VRAM!)
    if (!skip_repack) {
        auto t_rp0 = std::chrono::steady_clock::now();
        KfdBuffer tmp_rp{};
        if (!stream_repack) {
            auto tmp = drv.alloc_buffer(MemoryDomain::VramData,kRepackBytes,false,abi::kGpuPageSize,false,false);
            if (!tmp) {
                std::cerr << "[FAIL] Temp repack VRAM alloc failed (" << (kRepackBytes >> 20) << " MiB)\n";
                return 1;
            }
            tmp_rp = *tmp;
        }
        pm4::StaticIB rp_ib{static_cast<uint32_t*>(ib_repack->host_ptr), ib_repack->gpu_va, 0u,verify_resources.repack_bytes/4u};

        auto repack_one = [&](uint64_t w_va, uint32_t qt, uint64_t bytes, int32_t N, int32_t K) -> bool {
            const elf::ResolvedKernel* rk = repack_kernel_for(qt);
            if(!native_repacker_compatible(rk,sizeof(RepackTile16Args))){
                std::cerr<<"[FAIL] Required Tile16 repacker unavailable for wire type "<<qt<<"\n";
                return false;
            }

            const uint32_t batch = repack_batch_rows_cap(bytes, N, tmp_rp.size);
            if (N <= 0 || !batch || K <= 0 || K % 256) return false;
            const auto nb = static_cast<uint32_t>(K / 256);
            const uint64_t row_bytes = bytes / N;
            for (uint32_t row = 0; row < static_cast<uint32_t>(N); row += batch) {
                const auto rows = std::min(batch, static_cast<uint32_t>(N) - row);
                const uint64_t start = w_va + row * row_bytes;
                arena.reset();
                rp_ib.size_dw = 0u;
                rp_ib.emit_intra_chain_barrier();
                if (!HsacoRegistry::emit_kernel(
                        rp_ib, arena, drv, *rk, rows / 16, nb, 1u, 16u, 1u, 1u,
                        RepackTile16Args{start, tmp_rp.gpu_va, static_cast<int32_t>(rows), static_cast<int32_t>(nb)}))
                    return false;
                rp_ib.finalize();
                if(!cq_ring.submit_ib_step(rp_ib, fence_va, ++rp_seq, false))return false;
                if (!spin_wait_gtt_seq(&slot->seq_verify_done, rp_seq, 50'000'000u)) return false;

                if (!staging.copy_back(tmp_rp.gpu_va, start, rows * row_bytes)) return false;
            }
            return true;
        };

        const auto repack_weight=[&](const attention_plan::Matrix& w){
            return repack_one(w.va,w.wire,w.bytes,w.n,w.k);
        };
        // Target layers and output head were repacked inline during upload
        // when the streaming path is enabled; this block only remains for the
        // drafter payload and grid initialization.
        if (!stream_repack) {
            for (uint32_t l = 0; l < L; ++l) {
                const auto& lv = layers[l];
                if (!repack_weight(lv.attn.q) ||
                    !repack_weight(lv.attn.k) ||
                    !repack_weight(lv.attn.v) ||
                    !repack_weight(lv.attn.gate) ||
                    !repack_weight(lv.attn.o) ||
                    !repack_one(lv.w_ffn_gate, lv.ffn.gate.wire, lv.ffn.gate.bytes, I_amd, H) ||
                    !repack_one(lv.w_ffn_up, lv.ffn.up.wire, lv.ffn.up.bytes, I_amd, H) ||
                    !repack_one(lv.w_ffn_down, lv.ffn.down.wire, lv.ffn.down.bytes, H, I_amd)) {
                    std::cerr << "[FAIL] Tile16 repack failed at layer " << l << "\n";
                    if (tmp_rp.size) drv.free_buffer(tmp_rp);
                    return 1;
                }
            }
            if (!repack_one(out_w_buf->gpu_va, static_cast<uint32_t>(t_out_w->ggml_type),
                            out_w_bytes_amd, lm_v_amd, H)) {
                std::cerr << "[FAIL] Output head Tile16 repack failed\n";
                if (tmp_rp.size) drv.free_buffer(tmp_rp);
                return 1;
            }
        }
        if (dflash2_on) {
            auto df2_rp = [&](uint64_t w_va, uint32_t qt, int32_t N, int32_t K, uint64_t bytes) -> bool {
                return repack_one(w_va, qt, bytes, N, K);
            };
            Df2KfdEngine::StreamRepackFn df2_stream{};
            if (stream_repack) {
                df2_stream = [&](const uint8_t* src, uint64_t dst_va, uint32_t qt,
                                 int32_t N, int32_t K, uint64_t bytes) -> bool {
                    return stream_repack_upload(src, dst_va, qt, bytes, N, K);
                };
            }
            if (!df2_engine.load_and_repack(
                    drv, cq_ring, slot, gtt_buf->gpu_va,
                    out_w_buf->gpu_va, tok_embd_buf->gpu_va, d_btaps_f16->gpu_va,
                    V, H, df2_path, staging, df2_rp, tok_embd_qt,
                    wmap.summary.model_name, wmap.summary.parsed_config.max_context,
                    lm_v_amd, enable_gguf_mmap_parse, std::move(df2_stream),
                    staging_upload_max_gap, direct_slab_host, stage_stream_copy,
                    *staging_copy_threads, &direct_load_bytes)) {
                if (tmp_rp.size) drv.free_buffer(tmp_rp);
                return 1;
            }
        }
        if (tmp_rp.size) drv.free_buffer(tmp_rp);
        auto t_rp1 = std::chrono::steady_clock::now();
        if (!stream_repack) {
            std::cout << "[KFD REPACK16] Tile-SOA 16-row repack via PM4+SDMA6 complete in "
                      << std::chrono::duration<double, std::milli>(t_rp1 - t_rp0).count() << " ms\n";
        }

        if(needs_iq3_grid){
        // Initialize g_iq3_signed_grid[4096] in GPU VRAM for INT8 WMMA IQ3_XXS/IQ3_S Verify kernels
        arena.reset();
        pm4::StaticIB rib{static_cast<uint32_t*>(ib_repack->host_ptr), ib_repack->gpu_va, 0u,verify_resources.repack_bytes/4u};
        rib.emit_intra_chain_barrier();
        struct alignas(8) EmptyArgs { uint64_t dummy; };
        if (!HsacoRegistry::emit_kernel(rib, arena, drv, *k_init_grid, 1u, 1u, 1u, 256u, 1u, 1u, EmptyArgs{0})) {
            std::cerr << "[FAIL] init_iq3_signed_grid emit_kernel failed\n";
            return 1;
        }
        rib.finalize();
        const uint32_t gseq = ++rp_seq;
        if(!cq_ring.submit_ib_step(rib, fence_va, gseq, /*send_irq=*/false))return 1;
        if (!spin_wait_gtt_seq(&slot->seq_verify_done, gseq, 100'000'000u)) {
            std::cerr << "[FAIL] init_iq3_signed_grid timeout\n";
            return 1;
        }
        }
    }
    // The upload staging slots are only needed while weights and the drafter
    // are copied; release their GTT backing before allocating KV caches and
    // serving requests.
    if (df2_prefetch_thread.joinable()) df2_prefetch_thread.join();
    drv.free_buffer(*stg_a);
    drv.free_buffer(*stg_b);
    if (stream_repack) {
        if (!stream_leases.drain(await_stream_seq)) {
            std::cerr << "[FAIL] Stream repack kernel wait failed\n";
            return 1;
        }
        const auto stream_end = std::chrono::steady_clock::now();
        if(!drv.destroy_queue(stream_queue))return 1;
        for(auto& a:stream_arenas)a.destroy(drv);
        drv.free_buffer(stream_ib);
        drv.free_buffer(stream_tmp);
        std::cout << "[KFD STREAM REPACK] target+drafter upload+Tile-SOA via "
                  << (2ull * *repack_stream_slot_bytes >> 20) << " MiB double-buffer complete in "
                  << std::chrono::duration<double, std::milli>(stream_end - stream_start).count()
                  << " ms (chunks=" << stream_chunks << ")\n";
        if (direct_vram_load) {
            std::cout << "[KFD DIRECT VRAM] host-mapped upload bytes=" << direct_load_bytes
                      << " (token_embd + stream repack slots)\n";
        }
    } else if (direct_slab_host) {
        std::cout << "[KFD DIRECT VRAM] host-mapped upload bytes=" << direct_load_bytes
                  << " (token_embd + target slabs + head + drafter)\n";
    }
    if (!finish_async_tokenizer()) return 1;
    if (enable_gguf_drop_cache) {
        const bool dropped = wmap.file.drop_page_cache();
        wmap.file.close();
        std::cout << "[KFD] target GGUF mapping released (drop_cache="
                  << (dropped ? "ok" : "unsupported") << ")\n";
    }
    const auto sdma_snap = sdma_stats.snapshot();
    std::cout << "[SDMA UPLOAD] bytes=" << sdma_snap.bytes_copied
              << " packets=" << sdma_snap.copy_packets
              << " stalls=" << sdma_snap.ring_stalls
              << " peak_staging=" << (sdma_snap.peak_staging_bytes >> 20) << " MiB"
              << " completed_copyback_bytes="<<sdma_snap.copyback_bytes_completed
              <<" completed_copyback_packets="<<sdma_snap.copyback_packets_completed<<"\n";

    finish_memory_phase("workspace_draft_repack");
    // Neither target nor draft weight repacking uses the target KV addresses.
    // Allocate both caches after releasing kRepackBytes, before any attention
    // dispatch or StaticIB captures the layer pointers.
    auto kv_slab = drv.alloc_buffer(MemoryDomain::VramData, total_kv_bytes, false);
    if (!kv_slab) {
        std::cerr << "[FAIL] KV cache VRAM alloc failed (" << (total_kv_bytes >> 20) << " MiB)\n";
        return 1;
    }
    {
        uint64_t ko = 0;
        for (uint32_t l = 0; l < L; ++l) {
            if (cold && GlimmerConfig::is_global_layer(l)) continue;
            const uint64_t per = GlimmerConfig::is_global_layer(l) ? kv_owner.global_stride : kv_owner.swa_stride;
            layers[l].k_cache = kv_slab->gpu_va + ko; ko += per;
            layers[l].v_cache = kv_slab->gpu_va + ko; ko += per;
        }
    }

    if (cold) {
        auto s_res = drv.alloc_buffer(MemoryDomain::VramData, compressed_kv_bytes, false);
        if (!s_res) {
            std::cerr << "[FAIL] Global 2-bit KV slab alloc failed (used="
                      << (drv.vram_used_bytes() >> 20) << " MiB)\n";
            return 1;
        }
        kv2bit_slab = *s_res;
        kv2bit_layout = use_rotg4
            ? kv2bit::init_global_kv_rotg4_layout(kv2bit_slab.gpu_va, cold_layout_ctx)
            : kv2bit::init_global_kv_2bit_layout(kv2bit_slab.gpu_va, cold_layout_ctx);
        if(kv2bit_layout.slab_bytes!=compressed_kv_bytes)return 1;
        std::cout << "  Global KV slab bytes=" << kv2bit_layout.slab_bytes
                  << " cold_stream=" << cold << (use_rotg4 ? " codec=rotg4:k5v4" : " codec=2bit") << "\n";
        for (uint32_t l = 0; l < L; ++l) {
            if (GlimmerConfig::is_global_layer(l)) {
                const uint32_t g_idx = l / 4u;
                layers[l].k_cache = kv2bit_layout.k_desc[g_idx].sink_fp16_va;
                layers[l].v_cache = kv2bit_layout.v_desc[g_idx].sink_fp16_va;
            }
        }
        total_kv_bytes += compressed_kv_bytes;
    }

    finish_memory_phase("kv");
    // Reserve the aligned prefix for read-only per-layer KV addresses.
    // Keep it outside all executable IB ranges, including profiling streams.
    static_assert(GlimmerConfig::kNumLayers == 52 && GlimmerConfig::kGlobalPeriod == 4 &&
                  GlimmerConfig::kKvDim == 256);
    constexpr uint32_t binding_bytes = sizeof(kv_batch::Bindings);
    const uint64_t bindings_va = ib_v16_post->gpu_va;
    kv_batch::Bindings bindings{};
    for (uint32_t l = 0; l < L; ++l) bindings.target[l] = {layers[l].k_cache, layers[l].v_cache};
    if (cold) bindings.bind_eviction(kv2bit_layout);
    if(ib_v16_post->host_ptr)std::memcpy(ib_v16_post->host_ptr,&bindings,binding_bytes);
    // Even legacy binaries need at most 26 dispatches and one barrier.
    constexpr uint32_t eviction_bytes = kKvEvictionIbBytes;
    static_assert(26 * 64 + 16 + 7 <= eviction_bytes / 4);
    const uint32_t post_offset = binding_bytes + (cold ? eviction_bytes : 0u);

    // 8. Build the single-token and row-parallel command streams.
    arena.reset();
    pm4::StaticIB ib{static_cast<uint32_t*>(ib_decode->host_ptr), ib_decode->gpu_va, 0u, decode_bytes / 4u};
    uint32_t total_kernels = 0;

    // Debug helper: if --probe-layer0 is passed, run layer 0 kernels one by one to isolate any fault
    const strata::gfx1101::KernelBank<const elf::ResolvedKernel*> scalar_bank{
        k_gemv_q4k_single,k_gemv_q5k_single,k_wmma_q6k,k_gemv_xxs_single,k_gemv_iq3s_single,
        block32_m16_bank.q8,block32_m16_bank.q4_0,block32_m16_bank.iq4_nl,block32_m16_bank.q4_1};
    if (probe_l0) {
        uint32_t pseq = slot->seq_verify_done;
        auto run_one = [&](const char* label, const elf::ResolvedKernel& rk,
                           uint32_t gx, uint32_t gy, uint32_t gz,
                           uint32_t bx, uint32_t by, uint32_t bz, const auto& args) -> bool {
            // Do NOT overwrite previous IB/kernarg slot while testing; advance offset cleanly
            const uint32_t ib_off_dw = ib.size_dw;
            if(ib.failed||ib_off_dw>ib.capacity_dw)return false;
            pm4::StaticIB sub_ib{ib.cpu_ptr + ib_off_dw, ib.gpu_va + static_cast<uint64_t>(ib_off_dw)*4ull,
                0u,ib.capacity_dw-ib_off_dw};
            sub_ib.emit_intra_chain_barrier();
            auto er = HsacoRegistry::emit_kernel(sub_ib, arena, drv, rk, gx, gy, gz, bx, by, bz, args);
            if (!er) { std::cerr << "[PROBE FAIL emit] " << label << ": " << er.error().message << "\n"; return false; }
            sub_ib.finalize();
            if(sub_ib.failed)return false;
            ib.size_dw += sub_ib.size_dw;
            if(!cq_ring.submit_ib_step(sub_ib, fence_va, ++pseq, false))return false;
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
                  << " d_q=0x" << d_q_va << " d_part_idx_end=0x" << (d_part_idx->gpu_va + d_part_idx->size)
                  << " lv0.w_q=0x" << lv.attn.q.va << std::dec << " qt_q=" << lv.attn.q.wire << "\n";
        slot->token_id = prompt_ids.empty()?0:prompt_ids.front(); slot->pos = 0;
        if (!with_native_embedding_args(*embedding,tok_embd_buf->gpu_va,state_va,d_x->gpu_va,
                 1,H,true,eps_pre,[&](const auto& args) {
                    return run_one(tok_embd_qt==12u?"embd_q4k":tok_embd_qt==21u?"embd_iq3s":"embd_rows",
                                   *k_embd,1,1,1,256,1,1,args);
                 })) return 1;
        if (!run_one("rmsnorm_an", *k_rmsnorm, 1, 1, 1, 256, 1, 1, RmsNormArgs{d_x->gpu_va, lv.attn_norm, d_norm->gpu_va, H, eps_pre})) return 1;
        if (!run_one("f32_to_f16", *k_f32_to_f16, ((H+1)/2+255)/256, 1, 1, 256, 1, 1, F32ToF16Args{d_norm->gpu_va, d_xf16->gpu_va, H})) return 1;
        const auto pack=[&](int k){
            return run_one("quantize projection input",*k_quant_i8,(k+127)/128,1,1,32,4,1,
                QuantizeF16ToI8Args{d_xf16->gpu_va,d_xi8->gpu_va,d_xscale->gpu_va,1,k});
        };
        const auto project=[&](const char* label,const attention_plan::Matrix& weight,uint64_t out){
            using namespace strata::gfx1101;
            const auto binding=bind_row_projection(weight.wire,target_layout,weight.n,weight.k,
                1,block32_caps,scalar_bank,block32_m1_bank,block32_m1_requested,weight.va,d_xf16->gpu_va,out);
            if(!binding)return false;
            const auto& d=binding->dispatch;
            return emit_row_arguments(*binding,weight.va,d_xf16->gpu_va,d_xi8->gpu_va,d_xscale->gpu_va,out,
                [&](const auto& args){return run_one(label,*binding->kernel,d.gx,d.gy,1,d.threads,1,1,args);});
        };
        if((lv.attention_uses_i8()&&!pack(H))||!project("Q",lv.attn.q,d_q_va)||
           !project("K",lv.attn.k,d_k_va)||!project("V",lv.attn.v,d_v_va)||
           !project("attention gate",lv.attn.gate,d_gate_va))return 1;
        if (!run_one("qknorm", *k_qknorm, 34, 1, 1, 64, 1, 1, QkNormRopeKvStoreIndirectArgs{d_q_va, d_k_va, d_v_va, lv.attn_q_norm, lv.attn_k_norm, lv.k_cache, lv.v_cache, state_va, 1, swa_ar, neg_log2_theta_div64, eps_pre})) return 1;
        if (!run_one("gqa16", *k_gqa16, 32, 1, 1, 128, 1, 1, Gqa16AttnGatedIndirectArgs{d_q_va, d_gate_va, lv.k_cache, lv.v_cache, d_attn_out->gpu_va, state_va, 1, swa_ar, swa_ar})) return 1;
        if(!run_one("attention to f16",*k_f32_to_f16,(Q+511)/512,1,1,256,1,1,
            F32ToF16Args{d_attn_out->gpu_va,d_xf16->gpu_va,Q})||
           (needs_iq3_input(lv.attn.o.wire)&&!pack(Q))||
           !project("O",lv.attn.o,d_proj_out_va))return 1;
        if (!run_one("post_f16", *k_post_f16, 1, 1, 1, 256, 1, 1, PostNormResNextNormF16Args{d_x->gpu_va, d_proj_out_va, lv.post_attn_norm, lv.ffn_norm, d_norm->gpu_va, d_xf16->gpu_va, H, eps_post, eps_pre})) return 1;
        if (!run_one("lm_q6k", *k_lm_q6k, static_cast<uint32_t>(lm_tiles), 1, 1, 64, 1, 1, LmHeadQ6kArgmaxArgs{out_w_buf->gpu_va, d_xf16->gpu_va, d_part_val->gpu_va, d_part_idx->gpu_va, 1, lm_v_amd, H, lm_tiles, out_mult})) return 1;
        if (!run_one("lm_red", *k_lm_red, 1, 1, 1, 256, 1, 1, ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles, 0, argmax_va})) return 1;
        // This probes individual layer-0 operations, not model inference:
        // the real output head deliberately sees this probe's intermediate.
        std::cout << "[PROBE ALL PASSED] scope=layer0_operator_smoke amd_local_argmax=" << slot->argmax[0] << "\n";
        return 0;
    }

    constexpr std::array<uint32_t, 5> kTapLayers = {2u, 14u, 26u, 38u, 50u};
    const auto emit_tap = [&](pm4::StaticIB& dst, int32_t tap, uint32_t rows) {
        const auto grid = Df2PackTapVec4Args::grid(rows);
        return HsacoRegistry::emit_kernel(dst, arena, drv, *k_pack_tap,
            grid.x, grid.y, 1u, grid.threads, 1u, 1u,
            Df2PackTapVec4Args{d_x->gpu_va, d_btaps_f16->gpu_va, tap});
    };
    // Snapshot aligned IB prefixes without allocating another GPU buffer.
    // Nonterminal prompt rows need the last layer KV and taps, no logits.
    pm4::StaticIB kv1{}, kv16_post{};
    const uint64_t btoks_va   = gtt_buf->gpu_va + offsetof(GttControlSlot, btoks);
    const uint64_t pf64_bt_va = d_pf_btoks.size ? d_pf_btoks.gpu_va : (gtt_buf->gpu_va + offsetof(GttControlSlot, pf64_btoks));
    int32_t* const pf_btoks_host = d_pf_btoks.size ? static_cast<int32_t*>(d_pf_btoks.host_ptr) : slot->pf64_btoks;
    const uint64_t pf64_am_va = gtt_buf->gpu_va + offsetof(GttControlSlot, pf64_argmax);
    const uint64_t states_va  = gtt_buf->gpu_va + offsetof(GttControlSlot, prompt_states);
    const uint64_t pos_va_top = gtt_buf->gpu_va + offsetof(GttControlSlot, pos);
    // The first MiB is split between decode (256 KiB), 8 rows (256 KiB)
    // and 16 rows (512 KiB). Append only the required wide streams.
    constexpr uint32_t slice=decode_slice_bytes/sizeof(uint32_t);
    ib.capacity_dw=slice;
    pm4::StaticIB tail_ib{},row_ib{};
    if(decode_bytes>=4u*decode_slice_bytes){
        tail_ib={ib.cpu_ptr+slice,ib.gpu_va+sizeof(uint32_t)*slice,0,slice};
        row_ib={ib.cpu_ptr+2*slice,ib.gpu_va+2*sizeof(uint32_t)*slice,0,2*slice};
    }
    auto pf_slice = [&](uint32_t index) {
        const uint32_t offset = decode_bytes + index * kPrefillSliceBytes;
        if (offset + kPrefillSliceBytes > ib_decode->size) return pm4::StaticIB{};
        return pm4::StaticIB{ib.cpu_ptr + offset / sizeof(uint32_t), ib.gpu_va + offset,
                             0u, kPrefillSliceBytes / sizeof(uint32_t)};
    };
    auto row_ib32 = pf_slice(0), row_ib64 = pf_slice(1), row_ib128 = pf_slice(2);
    auto row_ib256 = pf_slice(3), row_ib512 = pf_slice(4);
    auto row_ib384 = enable_pf384 ? pf_slice(5) : pm4::StaticIB{};
    // Cold streams cap at 64 rows, leaving slice 2 free for the hot W12 prefix.
    // Port 47 builds both hot 64 and hot 128 streams, so the 64-row stream
    // takes the extra slice provisioned by prefill_ib_bytes().
    auto hot_ib64 = pf_slice((split_hot && max_prefill_m >= 128) ? 3u : 2u);
    pm4::StaticIB hot_kv64{};
    pm4::StaticIB row_kv8{}, row_kv{}, row_kv32{}, row_kv64{}, row_kv128{}, row_kv256{}, row_kv384{}, row_kv512{};
    // KV-only views share the full IB's captured ranges, but other widths
    // (including hot/cold streams of the same width) never share offsets.
    using TapRanges = std::array<pm4::IbRange, kTapLayers.size()>;
    std::array<TapRanges,12> prompt_taps{};
    const auto* all_taps_env=std::getenv("STRATA_KFD_SKIP_EXPIRED_TAPS");
    const bool all_tap_widths=all_taps_env&&std::string_view(all_taps_env)=="1";
    const auto emit_prompt_tap = [&](pm4::StaticIB& dst, int tap, uint32_t rows) {
        const bool hot64 = &dst==&hot_ib64;
        const bool was_recorded = rows==static_cast<uint32_t>(max_prefill_m) ||
                                  (hot_pf128_mode && rows==64u) || hot64;
        if(!all_tap_widths && !was_recorded) return bool(emit_tap(dst,tap,rows));
        auto& range=prompt_taps[prompt_ib_slot(rows,hot64)][tap];
        dst.finalize();
        range.begin = dst.size_dw;
        if (!emit_tap(dst, tap, rows)) return false;
        dst.finalize();
        range.end = dst.size_dw;
        return true;
    };
    struct Kv2BitEvictPatch {
        uint32_t* recent_read_head{nullptr};
        uint32_t* cold_block_idx{nullptr};
    };
    std::array<Kv2BitEvictPatch, kv2bit::OskarKivi2BitConfig::kNumGlobalLayers * 2u> kv2b_evict_patches{};
    pm4::StaticIB ib_kv2b_evict{};
    uint32_t kv2b_cold_blocks = 0u;
    uint32_t* batch_block = nullptr;
    if (cold) {
        static_assert(KvLayout::Config::kNumGlobalLayers == 13 && KvLayout::Config::kGroupSize == 64 &&
                      KvLayout::Config::kRecentTokens == 2048);
        ib_kv2b_evict = pm4::StaticIB{
            static_cast<uint32_t*>(ib_v16_post->host_ptr) + binding_bytes / 4,
            bindings_va + binding_bytes, 0u, eviction_bytes / 4};
        ib_kv2b_evict.emit_intra_chain_barrier();
        const auto* all = reg.find(use_rotg4 ? "glimmer_kv_evict_fp16_to_rotg4_layers_kernel"
                                              : "glimmer_kv_evict_fp16_to_2bit_layers_kernel");
        const uint32_t gy = use_rotg4 ? 64u : 1u;
        const uint32_t bx = use_rotg4 ? 32u : 128u;
        if (all && all->wave32 && !all->private_segment_fixed_size && !all->kernarg_preload &&
            all->kernarg_size == sizeof(kv_batch::Evict)) {
            auto* ptr=arena.peek_next_host_ptr<kv_batch::Evict>();
            if(!ptr)return 1;
            batch_block=reinterpret_cast<uint32_t*>(ptr+offsetof(kv_batch::Evict,block));
            if (!HsacoRegistry::emit_kernel(ib_kv2b_evict, arena, drv, *all, 2u, gy, 26u, bx, 1u, 1u,
                    kv_batch::Evict{bindings_va, 0, 0})) return 1;
        } else {
            // Older Attention code objects only accept one K or V plane.
            const auto* single = use_rotg4 ? k_rotg4_evict : k_kv2b_evict;
            for (uint32_t z = 0; z < kv2b_evict_patches.size(); ++z) {
                const auto& plane = bindings.evict[z];
                auto* ptr=arena.peek_next_host_ptr<kv2bit::KvEvictFp16To2BitArgs>();
                if(!ptr)return 1;
                kv2b_evict_patches[z] = {
                    reinterpret_cast<uint32_t*>(ptr + offsetof(kv2bit::KvEvictFp16To2BitArgs, recent_read_head)),
                    reinterpret_cast<uint32_t*>(ptr + offsetof(kv2bit::KvEvictFp16To2BitArgs, cold_block_idx)),
                };
                if (!HsacoRegistry::emit_kernel(ib_kv2b_evict, arena, drv, *single, 2u, gy, 1u, bx, 1u, 1u,
                        kv2bit::KvEvictFp16To2BitArgs{plane.recent, plane.q, plane.scale, 0u, 0u,
                                                      kv_batch::Evict::mode(z, use_rotg4), 0})) return 1;
            }
        }
        ib_kv2b_evict.finalize();
        std::cout << "[KFD] Global KV eviction dispatches=" << (batch_block ? 1 : 26) << "\n";
        if (use_rotg4_splitk && d_rotg4_split.size) {
            std::cout << "[KFD] RotG4 Split-K cooperative decode active (scratch=4.06 MiB, S=32/16/4)\n";
        }
    }
    auto emit_cold_attention = [&](pm4::StaticIB& stream, uint32_t layer, uint32_t rows,
                                   uint64_t tk = 0, uint64_t tv = 0, uint64_t masks = 0) -> Result<void> {
        const auto& k = kv2bit_layout.k_desc[layer / 4];
        const auto& v = kv2bit_layout.v_desc[layer / 4];
        const uint32_t split_s = (rows == 1u) ? 32u : ((rows <= 16u) ? 16u : ((rows <= 64u) ? 4u : 0u));
        if (use_rotg4_splitk && d_rotg4_split.size && split_s > 0u &&
            (uint64_t{rows} * 32ull * split_s <= kRotG4SplitMaxStats)) {
            const uint32_t gy_p1 = (rows + 1u) / 2u;
            const auto prepared=kv2bit::prepared_rotg4_q_plan(rotg4_prepared_ready,
                Q/128,KV/128,128,rows,split_s,d_q_va,layout.gate,d_attn_out->gpu_va,d_attn_out->size);
            if(prepared) {
                if(auto r=HsacoRegistry::emit_kernel(stream,arena,drv,*k_rotg4_prepare_q,
                    prepared->heads/4,prepared->rows,1u,128u,1u,1u,
                    kv2bit::PrepareRotG4QArgs{d_q_va,d_attn_out->gpu_va,pos_va_top,masks,
                        0.08838834764831845f,rows});!r)return r;
                stream.emit_intra_chain_barrier();
            }
            if (auto r1 = HsacoRegistry::emit_kernel(stream, arena, drv,
                    *(prepared?k_rotg4_prepared_p1:k_rotg4_split_p1),
                    2u, gy_p1, split_s, 256u, 1u, 1u,
                    kv2bit::Gqa16GlobalRotG4SplitP1Args{
                        prepared?d_attn_out->gpu_va:d_q_va, k.cold_q_va, v.cold_q_va,
                        rotg4_part_a_va, rotg4_part_m_va, rotg4_part_l_va,
                        pos_va_top, masks, 0.08838834764831845f, rows, split_s, 0u}); !r1) {
                return r1;
            }
            stream.emit_intra_chain_barrier();
            const auto pair=kv2bit::rotg4_tree_pair_plan(rotg4_pair_ready,Q/128,KV/128,128,rows,masks,tk,tv);
            return HsacoRegistry::emit_kernel(stream, arena, drv,
                *(pair?k_rotg4_pair_p2:k_rotg4_split_p2),
                pair?pair->grid_x:8u,pair?pair->grid_y:rows,1u,32u,1u,1u,
                kv2bit::Gqa16GlobalRotG4SplitP2Args{
                    d_q_va, d_gate_va, k.sink_fp16_va, v.sink_fp16_va,
                    rotg4_part_a_va, rotg4_part_m_va, rotg4_part_l_va,
                    d_attn_out->gpu_va, pos_va_top, tk, tv, masks,
                    0.08838834764831845f, rows, split_s, 0u});
        }
        const auto* k_ca = use_rotg4 ? k_rotg4_attn : k_kv2b_attn;
        return HsacoRegistry::emit_kernel(stream, arena, drv, *k_ca, 32u, rows, 1u, 32u, 1u, 1u,
            kv2bit::Gqa16Global2BitArgs{d_q_va, d_gate_va, k.sink_fp16_va, v.sink_fp16_va,
                k.cold_q_va, k.cold_scale_va, v.cold_q_va, v.cold_scale_va,
                d_attn_out->gpu_va, pos_va_top, tk, tv, masks, 0.08838834764831845f, 0u});
    };
    // Only use the epilogue on a materialized F32 attention result and
    // live packed consumer, with checked disjoint actual scratch extents.
    const auto attn_f32_pack_plan=[&](int32_t m,bool compatible) {
        return packed_epilogue_plan(f32_half_i8_ready&&compatible,m,Q,
            {d_attn_out->gpu_va,d_attn_out->size},{},
            {d_xi8->gpu_va,d_xi8->size},{d_xscale->gpu_va,d_xscale->size},false);
    };
    const auto emit_attn_f32_pack=[&](pm4::StaticIB& dst,int32_t m,
        PackedEpiloguePlan plan,uint32_t& count) -> bool {
        if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_f32_half_i8,plan.gx,plan.gy,1u,32u,4u,1u,
            F32HalfI8Args{d_attn_out->gpu_va,plan.out,plan.scale,m,Q}))return false;
        ++count;return true;
    };
    // A separate gate/up pair has already finished reading the old
    // activation buffers at the calling PM4 barrier. Write packed down
    // inputs to that now-idle storage, NEVER over the live FP32 gate/up
    // tensors (the old two-kernel route recycles those after its first pass).
    const auto silu_pack_plan=[&](int32_t m,bool compatible) {
        return packed_epilogue_plan(silu_half_i8_ready&&compatible,m,I_amd,
            {d_ffn_gate_va,layout.up},{d_ffn_up_va,layout.proj-layout.up},
            {d_xi8->gpu_va,d_xi8->size},{d_xscale->gpu_va,d_xscale->size},true);
    };
    const auto emit_silu_packed=[&](pm4::StaticIB& dst,int32_t m,
            PackedEpiloguePlan plan,uint32_t& count) -> bool {
        if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_silu_half_i8,plan.gx,plan.gy,1u,32u,4u,1u,
            SiluHalfI8Args{d_ffn_gate_va,d_ffn_up_va,plan.out,plan.scale,m,I_amd}))return false;
        ++count;return true;
    };
    const auto choose_block32_gu=[&](int32_t m,const LayerVram& lv,bool down_f16) {
        const auto slot=strata::gfx1101::quant_op(lv.ffn.gate.wire).slot;
        // Retain the same staging mode as the independent M1 projections.
        const bool direct=m==1&&block32_m1_requested&&block32_m1_bank.get(slot);
        return block32_gu_plan(has_block32_gu,block32_caps,lv.ffn.gate.wire,lv.ffn.up.wire,
            static_cast<uint32_t>(m),I_amd,H,down_f16,direct,block32_gu_bank.get(slot),
            {d_xf16->gpu_va,d_xf16->size},{d_ffn_gate_va,layout.up},lv.w_ffn_gate,lv.w_ffn_up);
    };
    const auto emit_block32_gu=[&](pm4::StaticIB& dst,int32_t m,const LayerVram& lv,
            Block32GuPlan<GuKernel> plan,uint32_t& count)->bool {
        if(!HsacoRegistry::emit_kernel(dst,arena,drv,*plan.kernel,plan.gx,plan.gy,1u,128u,1u,1u,
            Block32GuArgs{lv.w_ffn_gate,lv.w_ffn_up,d_xf16->gpu_va,plan.out,m,I_amd,H}))return false;
        ++count;return true;
    };
    // Gate/up writes are visible on entry. Store SiLU directly as FP16, then
    // recycle both FP32 buffers only after all SiLU readers have finished.
    const auto emit_separate_silu = [&](pm4::StaticIB& dst, int32_t m, FfnDownInputs down,
                                        uint32_t& count) -> bool {
        if (!HsacoRegistry::emit_kernel(
            dst, arena, drv, *k_silu_b_f16, static_cast<uint32_t>((m * I_amd + 255) / 256),
            1u, 1u, 256u, 1u, 1u,
            SiluMulBatchedF16Args{d_ffn_gate_va, d_ffn_up_va, 0ull, down.f16, m * I_amd})) return false;
        ++count;
        if (down.needs_quantize()) {
            dst.emit_intra_chain_barrier();
            if (!HsacoRegistry::emit_kernel(
                dst, arena, drv, *k_quant_i8, static_cast<uint32_t>((I_amd + 127) / 128),
                static_cast<uint32_t>(m), 1u, 32u, 4u, 1u,
                QuantizeF16ToI8Args{down.f16, down.i8, down.scale, m, I_amd})) return false;
            ++count;
        }
        return true;
    };
    // Entry FP32 norm scratch has no live reader after the entry
    // conversion barrier (and is unused for WMMA entry). Preserve that
    // ownership until every local Q/K norm in the same static IB retires.
    const auto make_rope_phase_plan=[&](uint32_t rows,bool linear_route) {
        constexpr RopePhaseGeometry geometry{GlimmerConfig::kNumQHeads,
            GlimmerConfig::kNumKvHeads,GlimmerConfig::kHeadDim,true,true,true};
        return rope_phase_plan(rope_phase_requested,rope_phase_ready&&linear_route,geometry,
            rows,d_norm->gpu_va,d_norm->size,pos_va_top);
    };
    const auto emit_rope_phase=[&](pm4::StaticIB& dst,RopePhasePlan plan,uint32_t& count) {
        if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_rope_phase_build,
            plan.rows,1u,1u,64u,1u,1u,RopePhaseBuildArgs{
                pos_va_top,d_norm->gpu_va,static_cast<int32_t>(plan.rows),neg_log2_theta_div64}))return false;
        ++count;
        dst.emit_intra_chain_barrier();
        return true;
    };
    const auto emit_qk_shared_phase=[&](pm4::StaticIB& dst,RopePhasePlan plan,
            const LayerVram& lv,int32_t cap,uint32_t& count) {
        if(cap<=0)return false;
        if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_qk_shared_phase,
            plan.heads,plan.rows,1u,64u,1u,1u,QkNormRopeSharedPhaseArgs{
                d_q_va,d_k_va,d_v_va,lv.attn_q_norm,lv.attn_k_norm,lv.k_cache,lv.v_cache,
                pos_va_top,d_norm->gpu_va,static_cast<int32_t>(plan.rows),
                GlimmerConfig::kNumQHeads,GlimmerConfig::kNumKvHeads,cap,eps_pre}))return false;
        ++count;
        return true;
    };
    // Ordinary row/WMMA attention consumes the F32 Q and FP16 K/V
    // caches, never the materialized normalized F32 K. Tree/verify,
    // probes and legacy non-linear input contracts stay on old symbols.
    const auto choose_qk_cache_only=[&](uint32_t rows,bool linear,bool shared) {
        constexpr RopePhaseGeometry geometry{GlimmerConfig::kNumQHeads,
            GlimmerConfig::kNumKvHeads,GlimmerConfig::kHeadDim,true,true,true};
        return qk_cache_only_plan(qk_cache_only_requested,
            linear&&(shared?qk_cache_only_phase_ready:qk_cache_only_ready),geometry,
            rows,false,true);
    };
    const auto emit_qk_cache_only=[&](pm4::StaticIB& dst,QkCacheOnlyPlan plan,
            const LayerVram& lv,int32_t cap,int32_t is_swa,bool shared,uint32_t& count) {
        if(is_swa&&cap<=0)return false;
        if(shared){
            if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_qk_cache_only_phase,
                plan.heads,plan.rows,1u,64u,1u,1u,QkNormRopeSharedPhaseArgs{
                    d_q_va,d_k_va,d_v_va,lv.attn_q_norm,lv.attn_k_norm,lv.k_cache,lv.v_cache,
                    pos_va_top,d_norm->gpu_va,static_cast<int32_t>(plan.rows),
                    GlimmerConfig::kNumQHeads,GlimmerConfig::kNumKvHeads,cap,eps_pre}))return false;
        }else{
            if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_qk_cache_only,
                plan.heads,plan.rows,1u,64u,1u,1u,QkNormKvOnlyArgs{
                    d_q_va,d_k_va,d_v_va,lv.attn_q_norm,lv.attn_k_norm,lv.k_cache,lv.v_cache,
                    pos_va_top,0ull,static_cast<int32_t>(plan.rows),GlimmerConfig::kNumQHeads,
                    GlimmerConfig::kNumKvHeads,cap,is_swa,is_swa?neg_log2_theta_div64:0.0f,eps_pre}))return false;
        }
        ++count;return true;
    };
    // The prefix view stops at the final-layer cache fence. Its Q and
    // gate are not used by any cache/tap consumer. Split the last
    // Q/KV stage only for batched linear prompt streams; scalar decode
    // must not acquire an extra per-token launch or barrier.
    const auto choose_qk_prefix=[&](uint32_t rows,bool linear,bool final_layer,
            bool has_prefix,bool shared) {
        constexpr RopePhaseGeometry geometry{GlimmerConfig::kNumQHeads,
            GlimmerConfig::kNumKvHeads,GlimmerConfig::kHeadDim,true,true,true};
        return qk_prefix_split_plan(prefix_kv_only_requested,
            linear&&(shared?qk_phase_subset_ready:qk_subset_ready),geometry,rows,
            final_layer,has_prefix);
    };
    const auto emit_qk_subset=[&](pm4::StaticIB& dst,QkPrefixSplitPlan plan,QkHeadRange part,
            const LayerVram& lv,int32_t cap,int32_t is_swa,bool shared,uint32_t& count) {
        if(is_swa&&cap<=0)return false;
        if(shared){
            if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_qk_phase_subset,
                part.count,plan.rows,1u,64u,1u,1u,QkNormPhaseSubsetArgs{
                    d_q_va,d_k_va,d_v_va,lv.attn_q_norm,lv.attn_k_norm,lv.k_cache,lv.v_cache,
                    pos_va_top,d_norm->gpu_va,static_cast<int32_t>(plan.rows),
                    GlimmerConfig::kNumQHeads,GlimmerConfig::kNumKvHeads,cap,eps_pre,
                    static_cast<int32_t>(part.first)}))return false;
        }else{
            if(!HsacoRegistry::emit_kernel(dst,arena,drv,*k_qk_subset,
                part.count,plan.rows,1u,64u,1u,1u,QkNormSubsetArgs{
                    d_q_va,d_k_va,d_v_va,lv.attn_q_norm,lv.attn_k_norm,lv.k_cache,lv.v_cache,
                    pos_va_top,0ull,static_cast<int32_t>(plan.rows),GlimmerConfig::kNumQHeads,
                    GlimmerConfig::kNumKvHeads,cap,is_swa,is_swa?neg_log2_theta_div64:0.0f,eps_pre,
                    static_cast<int32_t>(part.first)}))return false;
        }
        ++count;
        return true;
    };
    const bool plan_liveness=cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_ATTN_PLAN_LIVENESS"));
    std::array<uint8_t*,12> lm_input{};
    struct AttentionCensus {uint32_t qg_pairs{},qg_separate{},separate_wire{},separate_symbol{},
        o_packed{},o_half_direct{},o_cast{};} m1_attn{};
    struct M1FfnCensus { uint32_t fused_iq3{},fused_block32{},separate{}; } m1_ffn{};

    auto build_rows = [&](pm4::StaticIB& ib, uint32_t rows, pm4::StaticIB* kv_out, uint32_t& dispatches) -> int {
        const int m = static_cast<int>(rows);
        const uint32_t iq_groups = rows == 1 ? 1u : pf64_iq3_groups(static_cast<int32_t>(rows), 8);
        const uint64_t toks_va = (rows == 1) ? state_va : ((rows <= 16) ? btoks_va : pf64_bt_va);
        const uint64_t out_am_va = (rows <= 16) ? argmax_va : pf64_am_va;
        const auto specialized = [&](const char* prefix, bool iq) {
            const std::string suffix = (rows == 8) ? "Li8E" : (rows == 16) ? "Li16E" : (rows == 32) ? "Li32E" : "Li64E";
            return reg.find(std::string(prefix) + suffix + (iq ? "Li8E" : ""));
        };
        const auto* k_gemv_xxs = rows == 1 ? k_gemv_xxs_single : specialized("33glimmer_gemv_tile16_iq3_i8_kernelILb1ELb0E", true);
        const auto* k_gemv_xxs_p = rows == 1 ? k_gemv_xxs_p_single : specialized("33glimmer_gemv_tile16_iq3_i8_kernelILb1ELb1E", true);
        const auto* k_gemv_iq3s = rows == 1 ? k_gemv_iq3s_single : specialized("33glimmer_gemv_tile16_iq3_i8_kernelILb0ELb0E", true);
        const auto* k_gu_xxs_xxs = rows == 1 ? k_gu_xxs_xxs_single : specialized("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb1ELb1E", true);
        const auto* k_gu_xxs_iq3s = rows == 1 ? k_gu_xxs_iq3s_single : specialized("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb1ELb0E", true);
        const auto* k_gu_iq3s_iq3s = rows == 1 ? k_gu_iq3s_iq3s_single : specialized("47glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernelILb0ELb0E", true);
        const auto* k_gemv_q4k = rows == 1 ? k_gemv_q4k_single : specialized("37glimmer_gemv_tile16_kquant_f16_kernelILi12E", false);
        const auto* k_gemv_q5k = rows == 1 ? k_gemv_q5k_single : specialized("37glimmer_gemv_tile16_kquant_f16_kernelILi13E", false);
        const auto row_kernels=rows==1?scalar_bank:strata::gfx1101::KernelBank<const elf::ResolvedKernel*>{
            k_gemv_q4k, k_gemv_q5k, k_wmma_q6k, k_gemv_xxs, k_gemv_iq3s,
            q8_native_ready?(rows<=16?k_q8_m16:k_q8_m32):nullptr,
            q4_0_native_ready?(rows<=16?k_q4_0_m16:k_q4_0_m32):nullptr,
            iq4_nl_native_ready?(rows<=16?k_iq4_nl_m16:k_iq4_nl_m32):nullptr,
            q4_1_native_ready?(rows<=16?k_q4_1_m16:k_q4_1_m32):nullptr};
        // A declared wire type is insufficient: bind liveness to the actual
        // selected shape/layout and projection kernel. Unknown remains live.
        const auto bound_row=[&](uint32_t qt,int32_t N) {
            return strata::gfx1101::bind_row_projection(qt,
                target_layout,N,H,rows,block32_caps,row_kernels);
        };
        const auto row_projection_ready=[&](uint32_t qt,int32_t N) {
            return bound_row(qt,N).has_value();
        };
        const auto packed_projection_ready=[&](uint32_t qt,int32_t N) {
            const auto p=bound_row(qt,N);
            return p&&p->dispatch.family==strata::gfx1101::RowFamily::IQ3I8;
        };
        bool half_norm_compatible=half_only_norm_ready&&H>0&&H<=8160&&H%32==0;
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if(hetero_on)half_norm_compatible=half_only_norm_h_ready&&H>0&&H<=7904&&H%32==0;
#endif
        if(half_only_norm_requested&&!half_norm_compatible&&rows==1)
            std::cerr<<"[WARN] Explicit half-round post-norm unavailable; retaining old output route\n";
        const auto emit_bound_row=[&](const auto& plan,uint64_t w_va,uint64_t x_f16_va,
                uint64_t x_i8_va,uint64_t x_sc_va,uint64_t y_f32_va){
            using namespace strata::gfx1101;
            const auto emit=[&](const auto& args) {
                const auto& p=plan.dispatch;
                const auto r=HsacoRegistry::emit_kernel(ib,arena,drv,*plan.kernel,p.gx,p.gy,
                    1u,p.threads,1u,1u,args);
                if(!r)std::cerr<<"[FAIL] emit_row_proj: "<<r.error().message<<"\n";
                return bool(r);
            };
            if(!emit_row_arguments(plan,w_va,x_f16_va,x_i8_va,x_sc_va,y_f32_va,emit))return false;
            ++dispatches;
            return true;
        };
        auto emit_row_proj = [&](uint64_t w_va, uint32_t qt, uint64_t x_f16_va, uint64_t x_i8_va, uint64_t x_sc_va,
                                uint64_t y_f32_va, int32_t N, int32_t K) -> bool {
            using namespace strata::gfx1101;
            const auto plan=bind_row_projection(qt,target_layout,N,K,rows,block32_caps,
                row_kernels,block32_m1_bank,block32_m1_requested,w_va,x_f16_va,y_f32_va);
            if(!plan) {
                std::cerr<<"[FAIL] Unsupported row projection: qtype="<<qt
                    <<" M="<<rows<<" N="<<N<<" K="<<K<<"\n";return false;
            }
            return emit_bound_row(*plan,w_va,x_f16_va,x_i8_va,x_sc_va,y_f32_va);
        };

        const auto emit_attention_row=[&](const attention_plan::Matrix& w,uint64_t out){
            return emit_row_proj(w.va,w.wire,d_xf16->gpu_va,d_xi8->gpu_va,d_xscale->gpu_va,out,w.n,w.k);
        };

        // Step-entry GLK/GLV invalidate so GPU sees fresh host writes in GttControlSlot
        ib.emit_intra_chain_barrier();
        // Fused GPU raw token_embd lookup + weightless post-embedding RMSNorm (0 CPU copy!)
        if (!with_native_embedding_args(*embedding,tok_embd_buf->gpu_va,toks_va,d_x->gpu_va,
                 m,H,true,eps_pre,[&](const auto& args) {
                     return static_cast<bool>(HsacoRegistry::emit_kernel(
                         ib,arena,drv,*k_embd,rows,1u,1u,256u,1u,1u,args));
                 })) { std::cerr<<"[FAIL] KFD embedding dispatch failed\n"; return 1; }
        ++dispatches;
        ib.emit_intra_chain_barrier();
        // Entry consumers determine representation liveness, not a model-wide
        // quantization label. Keep the old three-operation path on refusal.
        const auto& first=layers[0];
        const auto entry_demand=row_activation_demand(first.attn.q.wire,first.attn.k.wire,first.attn.v.wire,first.attn.gate.wire);
        const bool entry_bound=(entry_norm_requested||plan_liveness)&&H>0&&H%32==0&&
            row_projection_ready(first.attn.q.wire,first.attn.q.n)&&row_projection_ready(first.attn.k.wire,first.attn.k.n)&&
            row_projection_ready(first.attn.v.wire,first.attn.v.n)&&row_projection_ready(first.attn.gate.wire,first.attn.gate.n);
        const auto entry=entry_norm_output_plan(entry_norm_requested,entry_f16_ready,entry_i8_ready,
            entry_demand,entry_bound);
        if(entry.fused){
            if(!HsacoRegistry::emit_kernel(ib,arena,drv,
                *(entry.write_i8?k_entry_norm_i8:k_entry_norm_f16),rows,1u,1u,256u,1u,1u,
                EntryNormArgs{d_x->gpu_va,first.attn_norm,
                    entry.write_f16?d_xf16->gpu_va:0ull,
                    entry.write_i8?d_xi8->gpu_va:0ull,
                    entry.write_i8?d_xscale->gpu_va:0ull,m,H,eps_pre}))return 1;
            ++dispatches;
            ib.emit_intra_chain_barrier();
        }else{
            // Layer 0 attn_norm + f32->f16 + f16->i8 (batched when PF64 kernel present)
            if (rows > 1 && k_pf64_rmsnorm) {
                if (!HsacoRegistry::emit_kernel(ib, arena, drv, *k_pf64_rmsnorm, 1u, rows, 1u, 256u, 1u, 1u,
                        Pf64BatchedRmsNormArgs{d_x->gpu_va, layers[0].attn_norm, d_norm->gpu_va, m, H, eps_pre})) return 1;
                ++dispatches;
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    if (!HsacoRegistry::emit_kernel(ib, arena, drv, *k_rmsnorm, 1u, 1u, 1u, 256u, 1u, 1u,
                            RmsNormArgs{d_x->gpu_va + r * H * 4, layers[0].attn_norm,
                                        d_norm->gpu_va + r * H * 4, H, eps_pre})) return 1;
                }
                dispatches += rows;
            }
            ib.emit_intra_chain_barrier();
            if (!HsacoRegistry::emit_kernel(ib, arena, drv, *k_f32_to_f16, static_cast<uint32_t>(((m * H + 1) / 2 + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                                             F32ToF16Args{d_norm->gpu_va, d_xf16->gpu_va, m * H})) return 1;
            ++dispatches;
            ib.emit_intra_chain_barrier();
            if(!attention_plan::drop_entry_plane(plan_liveness,entry_bound,entry_demand.packed)){
                if (!HsacoRegistry::emit_kernel(ib, arena, drv, *k_quant_i8, static_cast<uint32_t>(((H >> 5) + 3) / 4), rows, 1u, 32u, 4u, 1u,
                                                 QuantizeF16ToI8Args{d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, m, H})) return 1;
                ++dispatches;
                ib.emit_intra_chain_barrier();
            }
        }

        // Linear position base is identical to scalar state.pos for M=1
        // and to the existing batched Q/K norm for wider admitted rows.
        const auto rope_plan=make_rope_phase_plan(rows,rows==1||k_pf64_qknorm);
        if(rope_plan&&!emit_rope_phase(ib,*rope_plan,dispatches))return 1;
        int m1_tap_idx = 0;
        for (uint32_t l = 0; l < L; ++l) {
            if (dflash2_on && m1_tap_idx < 5 && l == kTapLayers[static_cast<size_t>(m1_tap_idx)]) {
                if (!emit_prompt_tap(ib, m1_tap_idx, rows)) return 1;
                ++dispatches;
                ++m1_tap_idx;
            }
            const auto& lv = layers[l];
            const bool is_global = GlimmerConfig::is_global_layer(l);
            const int32_t is_swa = is_global ? 0 : 1;
            const int32_t cap    = is_global ? (cold ? -1 : glob_fp16_cap) : swa_cap;

            // Q, K, V, Gate (fuse Q+Gate into single W20A pair kernel when both IQ3_XXS!)
            const bool pair_qg=attention_plan::can_pair(lv.attn.q,lv.attn.gate,ffn_quant::kGgmlIq3Xxs,
                native_repacker_compatible(k_gemv_xxs_p,sizeof(GemvTile16Iq3I8Args)));
            if(rows==1){
                if(pair_qg)++m1_attn.qg_pairs;
                else {
                    ++m1_attn.qg_separate;
                    if(lv.attn.q.wire!=ffn_quant::kGgmlIq3Xxs||lv.attn.gate.wire!=ffn_quant::kGgmlIq3Xxs)
                        ++m1_attn.separate_wire;
                    else ++m1_attn.separate_symbol;
                }
            }
            const bool defer_gate = use_shared_row && rows <= 16 && !(cold && is_global) &&
                                    !pair_qg;
            const auto emit_qg=[&]() -> bool {
                if (pair_qg) {
                    const uint32_t nb_n = static_cast<uint32_t>((Q + 31) / 32);
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_gemv_xxs_p, nb_n * 2u * iq_groups, 1u, 1u, 64u, 1u, 1u,
                        GemvTile16Iq3I8Args{lv.attn.q.va, lv.attn.gate.va, d_xi8->gpu_va, d_xscale->gpu_va, d_q_va, d_gate_va, Q, H})) return false;
                    ++dispatches;
                } else {
                    if (!emit_attention_row(lv.attn.q,d_q_va)) return false;
                    if (!defer_gate &&
                        !emit_attention_row(lv.attn.gate,d_gate_va)) return false;
                }
                return true;
            };
            const auto emit_kv=[&]() -> bool {
                if (!emit_attention_row(lv.attn.k,d_k_va)) return false;
                if (!emit_attention_row(lv.attn.v,d_v_va)) return false;
                return true;
            };
            const bool shared_phase=rope_plan&&is_swa;
            const bool prefix_room=kv_out&&ib.size_dw<=ib.capacity_dw&&ib.capacity_dw-ib.size_dw>=4096u;
            const auto prefix=choose_qk_prefix(rows,rows==1||k_pf64_qknorm,l+1==L,prefix_room,shared_phase);
            if(prefix){
                if(!emit_qk_prefix_partition(emit_kv,
                    [&]{return emit_qk_subset(ib,*prefix,prefix->kv,lv,cap,is_swa,shared_phase,dispatches);},
                    [&]{*kv_out=ib.finalized_prefix();},emit_qg,
                    [&]{return emit_qk_subset(ib,*prefix,prefix->q,lv,cap,is_swa,shared_phase,dispatches);},
                    [&](QkPrefixStage){ib.emit_intra_chain_barrier();}))return 1;
            }else{
                if(!emit_qg()||!emit_kv())return 1;
                ib.emit_intra_chain_barrier();

                // QK-Norm + RoPE + KV Store (batched 1-dispatch when PF64 kernel present)
                const auto kv_only=choose_qk_cache_only(rows,rows==1||k_pf64_qknorm,shared_phase);
                if(kv_only){
                    if(!emit_qk_cache_only(ib,*kv_only,lv,cap,is_swa,shared_phase,dispatches))return 1;
                }else if(shared_phase){
                    if(!emit_qk_shared_phase(ib,*rope_plan,lv,cap,dispatches))return 1;
                }else if (rows > 1 && k_pf64_qknorm) {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_pf64_qknorm, 34u, rows, 1u, 64u, 1u, 1u,
                        Pf64BatchedQkNormRopeArgs{
                            d_q_va, d_k_va, d_v_va, lv.attn_q_norm, lv.attn_k_norm,
                            lv.k_cache, lv.v_cache, pos_va_top, m, is_swa, cap,
                            is_swa ? neg_log2_theta_div64 : 0.0f, eps_pre})) return 1;
                    ++dispatches;
                } else {
                    for (uint32_t r = 0; r < rows; ++r) {
                        const auto row_state = rows == 1 ? state_va : states_va + r * sizeof(GttControlSlot::PromptState);
                        if (!HsacoRegistry::emit_kernel(
                            ib, arena, drv, *k_qknorm, 34u, 1u, 1u, 64u, 1u, 1u,
                            QkNormRopeKvStoreIndirectArgs{
                                d_q_va + r * Q * 4, d_k_va + r * KV * 4, d_v_va + r * KV * 4, lv.attn_q_norm, lv.attn_k_norm,
                                lv.k_cache, lv.v_cache, row_state, is_swa, cap,
                                is_swa ? neg_log2_theta_div64 : 0.0f, eps_pre})) return 1;
                        ++dispatches;
                    }
                }
                ib.emit_intra_chain_barrier();

                if (l + 1 == L && kv_out != nullptr) *kv_out = ib.finalized_prefix();
            }
            // GQA-16 Gated Attention (Shared-Row split64 or PF64 batched or legacy per-row)
            const bool shared_route = use_shared_row && rows <= 16 && !(cold && is_global);
            const auto* combine_kernel=sr_wave4_ready?k_sr_wave4:k_sr_combine;
            const auto o_plan=strata::gfx1101::bind_row_projection(lv.attn.o.wire,
                target_layout,lv.attn.o.n,lv.attn.o.k,rows,block32_caps,
                row_kernels,block32_m1_bank,block32_m1_requested,lv.attn.o.va,d_xf16->gpu_va,d_proj_out_va);
            if(!o_plan||!o_plan->kernel->wave32){std::cerr<<"[FAIL] Missing row O binding at layer "<<l<<"\n";return 1;}
            const bool packed_o=o_plan->dispatch.family==strata::gfx1101::RowFamily::IQ3I8;
            const auto attn_output=shared_row_output_plan(direct_sr_requested,shared_route,
                combine_kernel&&combine_kernel->wave32&&combine_kernel->kernarg_size==sizeof(SharedRowAttnCombineArgs),
                d_attn_out->gpu_va,d_xf16->gpu_va);
            const bool direct_packed=sr_packed_ready&&shared_route&&packed_o;
            if(rows==1){
                if(direct_packed)++m1_attn.o_packed;
                else if(!attn_output.separate_conversion)++m1_attn.o_half_direct;
                else ++m1_attn.o_cast;
            }
            if (cold && is_global) {
                if (!emit_cold_attention(ib, l, rows)) return 1;
                ++dispatches;
            } else if (use_shared_row && rows <= 16) {
                // Allocation length must not change the floating-point reduction order.
                const int32_t ns = select_shared_row_splits(is_swa, swa_ar, ctx_len);
                constexpr SharedRowGeometry geometry{GlimmerConfig::kNumQHeads,
                    GlimmerConfig::kNumKvHeads,GlimmerConfig::kHeadDim,
                    SharedRowPrecision::F32QF16KV,SharedRowGate::Sigmoid};
                SharedRowAttnSplitArgs sargs{};
                sargs.q = d_q_va; sargs.k_cache_f16 = lv.k_cache; sargs.v_cache_f16 = lv.v_cache;
                sargs.part_o = part_o; sargs.part_m = part_m; sargs.part_l = part_l;
                sargs.m = m; sargs.is_swa = is_swa; sargs.swa_window = swa_ar; sargs.kv_cap = cap;
                sargs.num_splits = ns; sargs.d_pos_ptr = pos_va_top;
                SharedRowAttnCombineArgs cargs{};
                cargs.gate = d_gate_va; cargs.part_o = part_o; cargs.part_m = part_m; cargs.part_l = part_l;
                cargs.out_f32 = attn_output.out_f32; cargs.out_f16 = attn_output.out_f16;
                cargs.m = m; cargs.num_splits = ns;
                const auto* split_kernel=(shared_row_m1_ready && rows==1 && !sargs.is_tree)?k_sr_m1:k_sr_split;
                if (direct_packed) {
                    const SharedRowAttnCombineI8Args packed{d_gate_va,part_o,part_m,part_l,
                        d_xi8->gpu_va,d_xscale->gpu_va,m,ns};
                    if(!emit_shared_row_attention_with_hook(ib,arena,drv,*split_kernel,*k_sr_packed,
                        geometry,sargs,packed,[&]() -> bool {
                            return !defer_gate || emit_attention_row(lv.attn.gate,d_gate_va);
                        },true)) return 1;
                    dispatches+=2u;
                } else if (defer_gate) {
                    // Overlap independent gate projection with k_sr_split (does not read d_gate_va)
                    // while preserving exact validated grid dimensions for both split and combine.
                    if (!emit_shared_row_attention_with_hook(
                            ib, arena, drv, *split_kernel, *combine_kernel, geometry, sargs, cargs,
                            [&]() -> bool {
                                return emit_attention_row(lv.attn.gate,d_gate_va);
                            },sr_wave4_ready)) return 1;
                    dispatches += 2u;
                } else {
                    if (!emit_shared_row_attention(ib, arena, drv, *split_kernel, *combine_kernel, geometry, sargs, cargs,sr_wave4_ready)) return 1;
                    dispatches += 2u;
                }
            } else if (rows > 1 && k_pf64_gqa16) {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_pf64_gqa16, 32u, rows, 1u, 128u, 1u, 1u,
                    Pf64BatchedGqa16Args{
                        d_q_va, d_gate_va, lv.k_cache, lv.v_cache,
                        d_attn_out->gpu_va, pos_va_top, m, is_swa, swa_ar, cap})) return 1;
                ++dispatches;
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    const auto row_state = rows == 1 ? state_va : states_va + r * sizeof(GttControlSlot::PromptState);
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_gqa16, 32u, 1u, 1u, 128u, 1u, 1u,
                        Gqa16AttnGatedIndirectArgs{
                            d_q_va + r * Q * 4, d_gate_va + r * Q * 4, lv.k_cache, lv.v_cache,
                            d_attn_out->gpu_va + r * Q * 4, row_state, is_swa, swa_ar, cap})) return 1;
                    ++dispatches;
                }
            }
            ib.emit_intra_chain_barrier();

            const auto cast_pack=attn_f32_pack_plan(m,!direct_packed&&attn_output.separate_conversion&&packed_o);
            if(cast_pack){
                if(!emit_attn_f32_pack(ib,m,*cast_pack,dispatches))return 1;
                ib.emit_intra_chain_barrier();
            }else{
                // F16 (direct from combine or legacy cast) -> optional IQ3 quantize -> O projection.
                if (!direct_packed && attn_output.separate_conversion) {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_f32_to_f16, static_cast<uint32_t>(((m * Q + 1) / 2 + 255) / 256), 1u, 1u, 256u, 1u, 1u,
                        F32ToF16Args{d_attn_out->gpu_va, d_xf16->gpu_va, m * Q})) return 1;
                    ++dispatches;
                    ib.emit_intra_chain_barrier();
                }
                if (!direct_packed && packed_o) {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_quant_i8, static_cast<uint32_t>(((Q >> 5) + 3) / 4), rows, 1u, 32u, 4u, 1u,
                        QuantizeF16ToI8Args{d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, m, Q})) return 1;
                    ++dispatches;
                    ib.emit_intra_chain_barrier();
                }
            }
            if(!emit_bound_row(*o_plan,lv.attn.o.va,d_xf16->gpu_va,d_xi8->gpu_va,d_xscale->gpu_va,d_proj_out_va))return 1;
            ib.emit_intra_chain_barrier();

            // Fused Post-Attn Norm + Residual + FFN Norm + f16 + i8 + scale (1 kernel, skip unused f32 norm write!)
            const bool half_only_ffn=row_postnorm_half_only(half_only_norm_requested,
                half_norm_compatible&&packed_projection_ready(lv.ffn.gate.wire,I_amd)&&
                    packed_projection_ready(lv.ffn.up.wire,I_amd),
                false,row_activation_demand(lv.ffn.gate.wire,lv.ffn.up.wire));
            const uint64_t ffn_norm_f16=half_only_ffn?0ull:d_xf16->gpu_va;
#ifdef STRATA_KFD_HAS_CUDA_SM86
            if (hetero_on) {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *(half_only_ffn?k_post_half_only_h:hetero_post_kernel(lv.ffn_uses_i8())),
                    rows, 1u, 1u, 1024u, 1u, 1u,
                    hetero::PostNormResNextNormF16I8HeteroArgs{
                        d_x->gpu_va, d_proj_out_va, 0ull, 0ull, lv.post_attn_norm, lv.ffn_norm,
                        0ull, ffn_norm_f16, d_xi8->gpu_va, d_xscale->gpu_va,
                        hetero_rt.x_i8_va(l), hetero_rt.x_sc_va(l),
                        m, H, eps_post, eps_pre})) return 1;
                ++dispatches;
                ib.emit_intra_chain_barrier();
                hetero::emit_pm4_signal_ffn_in_ready(ib, hetero_rt.gtt_base_va(), l);
            } else
#endif
            {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *(half_only_ffn?k_post_half_only:post_kernel(lv.ffn_uses_i8())), rows, 1u, 1u, 1024u, 1u, 1u,
                    PostNormResNextNormF16I8Args{
                        d_x->gpu_va, d_proj_out_va, lv.post_attn_norm, lv.ffn_norm,
                        0ull, ffn_norm_f16, d_xi8->gpu_va, d_xscale->gpu_va,
                        m, H, eps_post, eps_pre})) return 1;
                ++dispatches;
                ib.emit_intra_chain_barrier();
            }

            // Fused FFN Gate + Up + SiLU + f16 + i8 + scale (1 kernel for all 52 layers!)
            const elf::ResolvedKernel* k_gu = nullptr;
            if (lv.ffn.gate.wire == 18u && lv.ffn.up.wire == 18u) k_gu = k_gu_xxs_xxs;
            else if (lv.ffn.gate.wire == 18u && lv.ffn.up.wire == 21u) k_gu = k_gu_xxs_iq3s;
            else if (lv.ffn.gate.wire == 21u && lv.ffn.up.wire == 21u) k_gu = k_gu_iq3s_iq3s;

            if(k_gu&&!native_repacker_compatible(k_gu,sizeof(GemvTile16Iq3I8FusedGuArgs)))k_gu=nullptr;
            // Every fused CTA reads the full input. Earlier CTAs must not overwrite
            // it while later CTAs are still reading. Reuse the idle FP32 gate/up
            // temporaries for quantized output and scales, as in M=16.
            auto down = ffn_down_inputs(lv.ffn.down.wire, k_gu != nullptr,
                                              d_xf16->gpu_va, d_ffn_gate_va, d_ffn_up_va);
            const auto block32_gu=choose_block32_gu(m,lv,
                !down.needs_quantize()&&lv.ffn.down_input.f16);
            if(rows==1) {
                if(k_gu)++m1_ffn.fused_iq3;
                else if(block32_gu)++m1_ffn.fused_block32;
                else ++m1_ffn.separate;
            }
            if (k_gu != nullptr) {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_gu, static_cast<uint32_t>((I_amd + 31) / 32) * iq_groups, 1u, 1u, 64u, 1u, 1u,
                    GemvTile16Iq3I8FusedGuArgs{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xi8->gpu_va, d_xscale->gpu_va,
                        0ull, down.f16, down.i8, down.scale, I_amd, H})) return 1;
                ++dispatches;
            } else if(block32_gu) {
                down.f16=block32_gu->out;
                if(!emit_block32_gu(ib,m,lv,*block32_gu,dispatches))return 1;
            } else {
                if (!emit_row_proj(lv.w_ffn_gate, lv.ffn.gate.wire, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_gate_va, static_cast<int32_t>(lv.ffn.gate.n), static_cast<int32_t>(lv.ffn.gate.k))) return 1;
                if (!emit_row_proj(lv.w_ffn_up, lv.ffn.up.wire, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_up_va, static_cast<int32_t>(lv.ffn.up.n), static_cast<int32_t>(lv.ffn.up.k))) return 1;
                ib.emit_intra_chain_barrier();
                const auto dn_plan=strata::gfx1101::row_projection(lv.ffn.down.wire,
                    target_layout,H,I_amd,rows);
                const auto packed=silu_pack_plan(m,down.needs_quantize()&&dn_plan&&
                    dn_plan->family==strata::gfx1101::RowFamily::IQ3I8&&row_kernels.get(dn_plan->slot));
                if(packed){
                    if(!emit_silu_packed(ib,m,*packed,dispatches))return 1;
                    down=packed_silu_outputs(down,packed);
                }else if (!emit_separate_silu(ib, m, down, dispatches)) return 1;
            }
            ib.emit_intra_chain_barrier();

            if (!emit_row_proj(lv.w_ffn_down, lv.ffn.down.wire, down.f16,
                               down.i8, down.scale, d_proj_out_va, static_cast<int32_t>(lv.ffn.down.n), static_cast<int32_t>(lv.ffn.down.k))) return 1;
            ib.emit_intra_chain_barrier();

            // Fused Post-FFN Norm + Residual + Next Layer Attn Norm (or Output Norm) + f16 + i8 + scale
            const uint64_t next_norm_va = (l + 1u < L) ? layers[l + 1u].attn_norm : out_norm_buf->gpu_va;
            bool half_only_next=false;
            if(l+1u<L) {
                const auto& next=layers[l+1u];
                half_only_next=row_postnorm_half_only(half_only_norm_requested,
                    half_norm_compatible&&packed_projection_ready(next.attn.q.wire,Q)&&
                    packed_projection_ready(next.attn.gate.wire,Q)&&packed_projection_ready(next.attn.k.wire,KV)&&
                    packed_projection_ready(next.attn.v.wire,KV),false,
                    row_activation_demand(next.attn.q.wire,next.attn.gate.wire,next.attn.k.wire,next.attn.v.wire));
            }
            const uint64_t next_norm_f16=half_only_next?0ull:d_xf16->gpu_va;
#ifdef STRATA_KFD_HAS_CUDA_SM86
            if (hetero_on) {
                hetero::emit_pm4_wait_ffn_out_ready(ib, hetero_rt.gtt_base_va(), l);
                if (lm_split_on && (l + 1u == L)) {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_post_b_f16_h, rows, 1u, 1u, 256u, 1u, 1u,
                        hetero::PostNormResNextNormBatchedF16HeteroArgs{
                            d_x->gpu_va, d_proj_out_va, hetero_rt.y_f32_va(l), 0ull,
                            lv.post_ffw_norm, next_norm_va,
                            0ull, d_xf16->gpu_va, hetero_rt.lm_x_f16_va(), 0ull, 0ull,
                            H, eps_post, eps_pre})) return 1;
                    ++dispatches;
                    ib.emit_intra_chain_barrier();
                    hetero::emit_pm4_signal_ffn_in_ready(ib, hetero_rt.gtt_base_va(), L);
                } else {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *(half_only_next?k_post_half_only_h:hetero_post_kernel(l + 1u < L && layers[l + 1u].attention_uses_i8())),
                        rows, 1u, 1u, 1024u, 1u, 1u,
                        hetero::PostNormResNextNormF16I8HeteroArgs{
                            d_x->gpu_va, d_proj_out_va, hetero_rt.y_f32_va(l), 0ull,
                            lv.post_ffw_norm, next_norm_va,
                            0ull, next_norm_f16, d_xi8->gpu_va, d_xscale->gpu_va,
                            0ull, 0ull, m, H, eps_post, eps_pre})) return 1;
                    ++dispatches;
                    ib.emit_intra_chain_barrier();
                }
            } else
#endif
            {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *(half_only_next?k_post_half_only:post_kernel(l + 1u < L && layers[l + 1u].attention_uses_i8())),
                    rows, 1u, 1u, 1024u, 1u, 1u,
                    PostNormResNextNormF16I8Args{
                        d_x->gpu_va, d_proj_out_va, lv.post_ffw_norm, next_norm_va,
                        0ull, next_norm_f16, d_xi8->gpu_va, d_xscale->gpu_va,
                        m, H, eps_post, eps_pre})) return 1;
                ++dispatches;
                ib.emit_intra_chain_barrier();
            }
        }

        // Wide tiles are always full. Project only the last hidden row:
        // one LM workgroup in Y covers at most 16 rows, not 32 or 64.
        const bool short_patched=compact_short_lm&&(rows==8||rows==16);
        const uint32_t logits_rows = rows>16 || short_patched ? 1u : rows;
        if(short_patched) {
            auto* ptr=arena.peek_next_host_ptr<LmHeadQ6kArgmaxArgs>();
            if(!ptr)return 1;
            lm_input[prompt_ib_slot(rows)]=ptr+offsetof(LmHeadQ6kArgmaxArgs,d_x_f16);
        }
        const uint64_t logits_in = d_xf16->gpu_va + uint64_t(rows - logits_rows) * H * sizeof(uint16_t);
        if (!HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_lm_q6k, static_cast<uint32_t>(lm_tiles), 1u, 1u, 64u, 1u, 1u,
            LmHeadQ6kArgmaxArgs{
                out_w_buf->gpu_va, logits_in, d_part_val->gpu_va, d_part_idx->gpu_va,
                static_cast<int32_t>(logits_rows), lm_v_amd, H, lm_tiles, out_mult})) return 1;
        ++dispatches;
        ib.emit_intra_chain_barrier();

#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (lm_split_on) {
            if (!HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_lm_red_pair, logits_rows, 1u, 1u, 256u, 1u, 1u,
                ReduceLmHeadArgmaxPairArgs{
                    d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles, 0,
                    out_am_va, hetero_rt.amd_lm_val_va()})) return 1;
        } else
#endif
        if (!HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_lm_red, logits_rows, 1u, 1u, 256u, 1u, 1u,
            ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles, 0, out_am_va})) return 1;
        ++dispatches;
        ib.finalize();
        return 0;
    };
    // Optional --profile-pf per-stage GPU clock profiler for max_prefill_m (0 overhead when OFF)
    KfdBuffer pf_prof_ts_buf{};
    uint64_t* pf_prof_ts_host = nullptr;
    struct PfProfSpan { const char* name; uint32_t idx0; uint32_t idx1; };
    std::vector<PfProfSpan> pf_prof_spans;
    uint32_t pf_prof_slot = 0u;
    uint32_t pf_prof_t_start = 0u, pf_prof_t_end = 0u;
    bool pf_prof_printed = false;
    if (profile_pf) {
        auto pres = drv.alloc_buffer(MemoryDomain::GttCoherent, 32u << 10, true);
        if (!pres) { std::cerr << "[FAIL] profile_pf GTT alloc failed\n"; return 1; }
        pf_prof_ts_buf = *pres;
        pf_prof_ts_host = static_cast<uint64_t*>(pf_prof_ts_buf.host_ptr);
    }

    // High-throughput FP16 WMMA PF64/PF128 + W12 FlashAttention-2 prefill StaticIB
    // Each normal WMMA stream owns a coherent, non-preloaded LM input
    // pointer. Change it only after the preceding request has retired.
    const bool combine_tail = (hetero_on || wmma_tail) && tree_mode && !tree32_mode && row_prefill &&
        has_wmma_pf_kernels && !cold && !k_lm_q6k->kernarg_preload;
    const bool wrap_tail=combine_tail && hetero_on && strata::src_common::env_eq1("STRATA_KFD_WRAP_TAIL");
    const char* pf_receipt_flag = std::getenv("STRATA_BENCH_FLAG_RECEIPT");
    const bool pf_receipt_on = pf_receipt_flag && (std::strcmp(pf_receipt_flag,"STRATA_KFD_PF_CU_TAIL")==0 || std::strcmp(pf_receipt_flag,"all")==0);
    PrefillSelectionReceipt pf_receipt;
    auto build_wmma_prefill = [&](pm4::StaticIB& ib, uint32_t rows, pm4::StaticIB* kv_out, uint32_t& dispatches, bool compressed = false) -> int {
        const auto wide_proj_va=d_ffn_gate_va+layout.wide_proj;
        const bool do_pf_prof = profile_pf && !compressed && rows == static_cast<uint32_t>(max_prefill_m) && pf_prof_spans.empty();
        auto pf_mark = [&]() -> uint32_t {
            if (!do_pf_prof || pf_prof_slot >= 4090u) return 0u;
            const uint32_t s = pf_prof_slot++;
            ib.emit_gpu_timestamp(pf_prof_ts_buf.gpu_va + static_cast<uint64_t>(s) * 8ull);
            return s;
        };
        auto pf_rec = [&](const char* name, uint32_t i0, uint32_t i1) {
            if (do_pf_prof) pf_prof_spans.push_back({name, i0, i1});
        };
        const int m = static_cast<int>(rows);
        const uint32_t gy64 = (rows + 63u) / 64u;
        using namespace strata::gfx1101;
        using Handle = const elf::ResolvedKernel*;
        // All kernel slots are resolved by exact symbol above, not a model name.
        const KernelBank<WmmaPrefillBank<Handle>> pf_kernels{
            {k_wmma_q4k_pf,k_wmma_q4k_pf128_128,k_wmma_q4k_pf128_256,k_wmma_q4k_xor256},
            {k_wmma_q5k_pf,k_wmma_q5k_pf128_128,k_wmma_q5k_pf128_256,nullptr},
            {k_wmma_q6k_pf,k_wmma_q6k_pf128_128,k_wmma_q6k_pf128_256,nullptr},
            {k_wmma_xxs_pf64,k_wmma_xxs_xor128_128,k_wmma_xxs_xor128_256,nullptr},
            {k_wmma_iq3s_pf64,k_wmma_iq3s_pf128_128,k_wmma_iq3s_pf128_256,nullptr},
            {q8_native_ready?k_q8_m32:nullptr,nullptr,nullptr,nullptr},
            {q4_0_native_ready?k_q4_0_m32:nullptr,nullptr,nullptr,nullptr},
            {iq4_nl_native_ready?k_iq4_nl_m32:nullptr,nullptr,nullptr,nullptr},
            {q4_1_native_ready?k_q4_1_m32:nullptr,nullptr,nullptr,nullptr}};
        const auto& topo=drv.topology();
        const uint32_t cu_count=topo.simd_per_cu && topo.simd_count%topo.simd_per_cu==0 ?
            topo.simd_count/topo.simd_per_cu : 0;
        const char* tune_cu=std::getenv("STRATA_KFD_PF_CU_TAIL");
        const bool tune_tail=tune_cu && std::strcmp(tune_cu,"1")==0 && cu_count==60;
        const auto eligible_pf128=[](Handle h) {
            return h && h->wave32 && !h->private_segment_fixed_size &&
                   h->group_segment_fixed_size<=abi::kGfx1101LdsMaxBytes;
        };
        auto emit_wmma_proj = [&](uint64_t w_va, uint32_t qt, uint64_t x_f16_va, uint64_t y_f32_va, int32_t N, int32_t K) -> bool {
            const auto bank=pf_kernels.get(quant_op(qt).slot);
            auto plan=prefill_projection(qt,target_layout,InputPrecision::F16,N,K,rows,bank,block32_caps);
            bool receipt_eligible=false;
            if((tune_tail || (pf_receipt_on && cu_count==60)) && plan) {
                const auto alternative=tune_prefill_cu_tail(*plan,bank,cu_count,
                    eligible_pf128(bank.pf128_narrow),eligible_pf128(bank.pf128_wide));
                receipt_eligible=pf_receipt_on && alternative.kernel!=plan->kernel;
                if(tune_tail) *plan=alternative;
            }
            if(!plan || !plan->kernel->wave32) {
                std::cerr << "[FAIL] Unsupported WMMA prefill qtype=" << qt << " M=" << rows
                          << " N=" << N << " K=" << K << "\n"; return false;
            }
            const auto emit = [&](const auto& args) {
                const auto r=HsacoRegistry::emit_kernel(ib,arena,drv,*plan->kernel,plan->gx,plan->gy,
                                        plan->gz,plan->threads,1u,1u,args,plan->dynamic_lds);
                if(!r)std::cerr << "[FAIL] emit_wmma_proj: " << r.error().message << "\n";
                return bool(r);
            };
            const auto receipt_begin=ib.size_dw;
            if(!emit_wmma_arguments(*plan,w_va,x_f16_va,0,0,y_f32_va,emit))return false;
            if(receipt_eligible) pf_receipt.record(ib.gpu_va,receipt_begin,ib.size_dw,tune_tail);
            ++dispatches;
            return true;
        };

        ib.emit_intra_chain_barrier();
        const uint32_t pf_t0_all = pf_mark();
        if (do_pf_prof) pf_prof_t_start = pf_t0_all;
        if (!with_native_embedding_args(*embedding,tok_embd_buf->gpu_va,pf64_bt_va,d_x->gpu_va,
                 m,H,true,eps_pre,[&](const auto& args) {
                     return static_cast<bool>(HsacoRegistry::emit_kernel(
                         ib,arena,drv,*k_embd,rows,1u,1u,256u,1u,1u,args));
                 })) { std::cerr<<"[FAIL] KFD embedding dispatch failed\n"; return 1; }
        ++dispatches;
        ib.emit_intra_chain_barrier();
        if (!HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_rms_b_f16, rows, 1u, 1u, 256u, 1u, 1u,
            RmsNormBatchedF16Args{d_x->gpu_va, layers[0].attn_norm, 0ull, d_xf16->gpu_va, H, eps_pre})) return 1;
        ++dispatches;
        ib.emit_intra_chain_barrier();
        const auto rope_plan=make_rope_phase_plan(rows,k_pf64_qknorm!=nullptr);
        if(rope_plan&&!emit_rope_phase(ib,*rope_plan,dispatches))return 1;
        uint32_t pf_cur = pf_mark();
        pf_rec("embed+norm0", pf_t0_all, pf_cur);

        int tap_idx = 0;
        const auto emit_attention_pf=[&](const attention_plan::Matrix& w,uint64_t out){
            return emit_wmma_proj(w.va,w.wire,d_xf16->gpu_va,out,w.n,w.k);
        };
        for (uint32_t l = 0; l < L; ++l) {
            if (dflash2_on && tap_idx < 5 && l == kTapLayers[static_cast<size_t>(tap_idx)]) {
                if (!emit_prompt_tap(ib, tap_idx, rows)) return 1;
                ++dispatches;
                ++tap_idx;
            }
            const auto& lv = layers[l];
            const bool is_global = GlimmerConfig::is_global_layer(l);
            const int32_t is_swa = is_global ? 0 : 1;
            const int32_t cap    = is_global ? (compressed ? -1 : glob_fp16_cap) : swa_cap;

            const auto emit_qg=[&]() -> bool {
                if (rows<256u&&attention_plan::can_pair(lv.attn.q,lv.attn.gate,ffn_quant::kGgmlIq3Xxs,
                        native_repacker_compatible(k_wmma_xxs_pair64,offsetof(GemmWmmaPairPf64Args,K)+sizeof(int32_t)))) {
                    const uint32_t gx = static_cast<uint32_t>((Q + 63) / 64);
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_wmma_xxs_pair64, gx * 2u, gy64, 1u, 128u, 1u, 1u,
                        GemmWmmaPairPf64Args{lv.attn.q.va, lv.attn.gate.va, d_xf16->gpu_va, d_q_va, d_gate_va, m, Q, H})) return false;
                    ++dispatches;
                } else {
                    if (!emit_attention_pf(lv.attn.q,d_q_va)) return false;
                    if (!emit_attention_pf(lv.attn.gate,d_gate_va)) return false;
                }
                return true;
            };
            const auto emit_kv=[&]() -> bool {
                if (!emit_attention_pf(lv.attn.k,d_k_va)) return false;
                if (!emit_attention_pf(lv.attn.v,d_v_va)) return false;
                return true;
            };
            const bool shared_phase=rope_plan&&is_swa;
            const bool prefix_room=kv_out&&ib.size_dw<=ib.capacity_dw&&ib.capacity_dw-ib.size_dw>=4096u;
            const auto prefix=choose_qk_prefix(rows,k_pf64_qknorm!=nullptr,l+1==L,prefix_room,shared_phase);
            if(prefix){
                constexpr const char* tags[]{"prefix_kv_proj","prefix_kv_norm","terminal_qg_proj","terminal_q_norm"};
                if(!emit_qk_prefix_partition(emit_kv,
                    [&]{return emit_qk_subset(ib,*prefix,prefix->kv,lv,cap,is_swa,shared_phase,dispatches);},
                    [&]{*kv_out=ib.finalized_prefix();},emit_qg,
                    [&]{return emit_qk_subset(ib,*prefix,prefix->q,lv,cap,is_swa,shared_phase,dispatches);},
                    [&](QkPrefixStage stage){
                        ib.emit_intra_chain_barrier();
                        uint32_t t=pf_mark();pf_rec(tags[static_cast<unsigned>(stage)],pf_cur,t);pf_cur=t;
                    }))return 1;
            }else{
                if(!emit_qg()||!emit_kv())return 1;
                ib.emit_intra_chain_barrier();
                { uint32_t t1 = pf_mark(); pf_rec("qkv_proj", pf_cur, t1); pf_cur = t1; }

                const auto kv_only=choose_qk_cache_only(rows,k_pf64_qknorm!=nullptr,shared_phase);
                if(kv_only){
                    if(!emit_qk_cache_only(ib,*kv_only,lv,cap,is_swa,shared_phase,dispatches))return 1;
                }else if(shared_phase) {
                    if(!emit_qk_shared_phase(ib,*rope_plan,lv,cap,dispatches))return 1;
                }else {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_pf64_qknorm, 34u, rows, 1u, 64u, 1u, 1u,
                        Pf64BatchedQkNormRopeArgs{
                            d_q_va, d_k_va, d_v_va, lv.attn_q_norm, lv.attn_k_norm,
                            lv.k_cache, lv.v_cache, pos_va_top, m, is_swa, cap,
                            is_swa ? neg_log2_theta_div64 : 0.0f, eps_pre})) return 1;
                    ++dispatches;
                }
                ib.emit_intra_chain_barrier();
                { uint32_t t1 = pf_mark(); pf_rec("qknorm_rope", pf_cur, t1); pf_cur = t1; }

                if (l + 1 == L && kv_out != nullptr) *kv_out = ib.finalized_prefix();

            }

            // W12 WMMA FlashAttention-2 -> writes FP16 directly to d_xf16 (0 f32->f16 launch!)
            if (compressed && is_global) {
                if (!emit_cold_attention(ib, l, rows)) return 1;
                ib.emit_intra_chain_barrier();
                ++dispatches;
                if (!HsacoRegistry::emit_kernel(ib, arena, drv, *k_f32_to_f16,
                        (rows * Q + 511) / 512, 1, 1, 256, 1, 1,
                        F32ToF16Args{d_attn_out->gpu_va, d_xf16->gpu_va, m * Q})) return 1;
            } else if (!HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_w12_attn_f16, 8u, (rows + 15u) / 16u, 1u, 128u, 1u, 1u,
                W12GqaAttnPrefillArgs{
                    d_q_va, d_gate_va, lv.k_cache, lv.v_cache, 0ull, 0ull,
                    0ull, d_xf16->gpu_va, m, 0, is_swa, swa_ar, cap, 0,
                    pos_va_top, 0ull, 0ull})) return 1;
            ++dispatches;
            ib.emit_intra_chain_barrier();
            { uint32_t t1 = pf_mark(); pf_rec(is_global ? "attn_global" : "attn_swa", pf_cur, t1); pf_cur = t1; }

            if (!emit_attention_pf(lv.attn.o,wide_proj_va)) return 1;
            ib.emit_intra_chain_barrier();
            { uint32_t t1 = pf_mark(); pf_rec(lv.attn.o.wire==12u?"o_proj_q4k":lv.attn.o.wire==21u?"o_proj_iq3s":"o_proj_other", pf_cur, t1); pf_cur = t1; }

#ifdef STRATA_KFD_HAS_CUDA_SM86
            if (hetero_on) {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_post_b_f16_h, rows, 1u, 1u, 256u, 1u, 1u,
                    hetero::PostNormResNextNormBatchedF16HeteroArgs{
                        d_x->gpu_va, wide_proj_va, 0ull, 0ull, lv.post_attn_norm, lv.ffn_norm,
                        0ull, d_xf16->gpu_va, 0ull, hetero_rt.x_i8_va(l), hetero_rt.x_sc_va(l),
                        H, eps_post, eps_pre})) return 1;
                ++dispatches;
                ib.emit_intra_chain_barrier();
                hetero::emit_pm4_signal_ffn_in_ready(ib, hetero_rt.gtt_base_va(), l);
            } else
#endif
            {
                if (k_post_b_f16) {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_post_b_f16, rows, 1u, 1u, 256u, 1u, 1u,
                        PostNormResNextNormBatchedF16Args{
                            d_x->gpu_va, wide_proj_va, lv.post_attn_norm, lv.ffn_norm,
                            0ull, d_xf16->gpu_va, H, eps_post, eps_pre})) return 1;
                } else {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_post_f16_i8, rows, 1u, 1u, 1024u, 1u, 1u,
                        PostNormResNextNormF16I8Args{
                            d_x->gpu_va, wide_proj_va, lv.post_attn_norm, lv.ffn_norm,
                            0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va,
                            m, H, eps_post, eps_pre})) return 1;
                }
                ++dispatches;
                ib.emit_intra_chain_barrier();
            }
            { uint32_t t1 = pf_mark(); pf_rec("post_attn_norm", pf_cur, t1); pf_cur = t1; }

            uint64_t down_x_f16_va = d_xf16->gpu_va;
            const bool wide_ffn = use_wide_ffn_projection(rows, I_amd);
            const auto* k_gu128 = rows >= 128u && rows % 128u == 0u ? wide_gu(lv) : nullptr;
            const auto block32_gu=choose_block32_gu(m,lv,true);
            if(block32_gu) {
                down_x_f16_va=block32_gu->out;
                if(!emit_block32_gu(ib,m,lv,*block32_gu,dispatches))return 1;
                ib.emit_intra_chain_barrier();
                { uint32_t t1=pf_mark(); pf_rec("ffn_gu_block32",pf_cur,t1); pf_cur=t1; }
            } else if (k_gu128 != nullptr) {
                const uint32_t gx = static_cast<uint32_t>((I_amd + 127) / 128);
                down_x_f16_va = d_ffn_gate_va;
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_gu128, gx, rows / 128u, 1u, 256u, 1u, 1u,
                    GemmWmmaFusedGuPf64Args{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xf16->gpu_va, 0ull, down_x_f16_va, m, I_amd, H})) return 1;
                ++dispatches;
                ib.emit_intra_chain_barrier();
                {
                    const char* lbl = (lv.ffn.gate.wire == 18u && lv.ffn.up.wire == 18u) ? "ffn_gu128_xx" :
                                      (lv.ffn.gate.wire == 21u && lv.ffn.up.wire == 21u) ? "ffn_gu128_ss" :
                                      (lv.ffn.gate.wire == 18u && lv.ffn.up.wire == 21u) ? "ffn_gu128_xs" :
                                      (lv.ffn.gate.wire == 12u && lv.ffn.up.wire == 12u) ? "ffn_gu128_q44" :
                                      (lv.ffn.gate.wire == 13u && lv.ffn.up.wire == 13u) ? "ffn_gu128_q55" : "ffn_gu128_q45";
                    uint32_t t1 = pf_mark(); pf_rec(lbl, pf_cur, t1); pf_cur = t1;
                }
            } else if (lv.ffn.gate.wire == 18u && lv.ffn.up.wire == 18u && !(wide_ffn && k_wmma_xxs_xor128_256)) {
                const uint32_t gx = static_cast<uint32_t>((I_amd + 63) / 64);
                down_x_f16_va = d_ffn_gate_va;
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_wmma_xxs_gu64, gx, gy64, 1u, 128u, 1u, 1u,
                    GemmWmmaFusedGuPf64Args{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xf16->gpu_va, 0ull, down_x_f16_va, m, I_amd, H})) return 1;
                ++dispatches;
                ib.emit_intra_chain_barrier();
                { uint32_t t1 = pf_mark(); pf_rec("ffn_gu_xxs_fused", pf_cur, t1); pf_cur = t1; }
            } else if (lv.ffn.gate.wire == 21u && lv.ffn.up.wire == 21u &&
                       !(wide_ffn && k_wmma_iq3s_pf128_256) && (k_wmma_iq3s_gu64_256 || k_wmma_iq3s_gu64)) {
                down_x_f16_va = d_ffn_gate_va;
                if (k_wmma_iq3s_gu64_256 && rows >= 128u) {
                    const uint32_t gx128 = static_cast<uint32_t>((I_amd + 127) / 128);
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_wmma_iq3s_gu64_256, gx128, gy64, 1u, 256u, 1u, 1u,
                        GemmWmmaFusedGuPf64Args{
                            lv.w_ffn_gate, lv.w_ffn_up, d_xf16->gpu_va, 0ull, down_x_f16_va, m, I_amd, H})) return 1;
                } else {
                    const uint32_t gx = static_cast<uint32_t>((I_amd + 63) / 64);
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *k_wmma_iq3s_gu64, gx, gy64, 1u, 128u, 1u, 1u,
                        GemmWmmaFusedGuPf64Args{
                            lv.w_ffn_gate, lv.w_ffn_up, d_xf16->gpu_va, 0ull, down_x_f16_va, m, I_amd, H})) return 1;
                }
                ++dispatches;
                ib.emit_intra_chain_barrier();
                { uint32_t t1 = pf_mark(); pf_rec("ffn_gu_iq3s_fused", pf_cur, t1); pf_cur = t1; }
            } else {
                if (!emit_wmma_proj(lv.w_ffn_gate, lv.ffn.gate.wire, d_xf16->gpu_va, d_ffn_gate_va, static_cast<int32_t>(lv.ffn.gate.n), static_cast<int32_t>(lv.ffn.gate.k))) return 1;
                if (do_pf_prof) {
                    ib.emit_intra_chain_barrier();
                    const char* g_lbl = lv.ffn.gate.wire == 18u ? "ffn_gate_xxs" :
                                        lv.ffn.gate.wire == 21u ? "ffn_gate_iq3s" :
                                        lv.ffn.gate.wire == 12u ? "ffn_gate_q4k" :
                                        lv.ffn.gate.wire == 13u ? "ffn_gate_q5k" : "ffn_gate_other";
                    uint32_t t1 = pf_mark(); pf_rec(g_lbl, pf_cur, t1); pf_cur = t1;
                }
                if (!emit_wmma_proj(lv.w_ffn_up, lv.ffn.up.wire, d_xf16->gpu_va, d_ffn_up_va, static_cast<int32_t>(lv.ffn.up.n), static_cast<int32_t>(lv.ffn.up.k))) return 1;
                ib.emit_intra_chain_barrier();
                {
                    const char* u_lbl = lv.ffn.up.wire == 18u ? "ffn_up_xxs" :
                                        lv.ffn.up.wire == 21u ? "ffn_up_iq3s" :
                                        lv.ffn.up.wire == 12u ? "ffn_up_q4k" :
                                        lv.ffn.up.wire == 13u ? "ffn_up_q5k" : "ffn_up_other";
                    uint32_t t1 = pf_mark(); pf_rec(u_lbl, pf_cur, t1); pf_cur = t1;
                }
                if (!emit_separate_silu(ib, m, {down_x_f16_va, 0, 0}, dispatches)) return 1;
                ib.emit_intra_chain_barrier();
                { uint32_t t1 = pf_mark(); pf_rec("ffn_silu_sep", pf_cur, t1); pf_cur = t1; }
            }

            if (!emit_wmma_proj(lv.w_ffn_down, lv.ffn.down.wire, down_x_f16_va, wide_proj_va, static_cast<int32_t>(lv.ffn.down.n), static_cast<int32_t>(lv.ffn.down.k))) return 1;
            ib.emit_intra_chain_barrier();
            {
                const char* dn_lbl = lv.ffn.down.wire == 21u ? "ffn_down_iq3s" :
                                     lv.ffn.down.wire == 18u ? "ffn_down_xxs" :
                                     lv.ffn.down.wire == 12u ? "ffn_down_q4k" :
                                     lv.ffn.down.wire == 13u ? "ffn_down_q5k" : "ffn_down_other";
                uint32_t t1 = pf_mark(); pf_rec(dn_lbl, pf_cur, t1); pf_cur = t1;
            }

            const uint64_t next_norm_va = (l + 1u < L) ? layers[l + 1u].attn_norm : out_norm_buf->gpu_va;
#ifdef STRATA_KFD_HAS_CUDA_SM86
            if (hetero_on) {
                hetero::emit_pm4_wait_ffn_out_ready(ib, hetero_rt.gtt_base_va(), l);
                { uint32_t t1 = pf_mark(); pf_rec("hetero_wait_nv", pf_cur, t1); pf_cur = t1; }
                const uint64_t ext_f32 = hetero_plan.verify_fp16_d2h ? 0ull : hetero_rt.y_f32_va(l);
                const uint64_t ext_f16 = hetero_plan.verify_fp16_d2h ? hetero_rt.y_f16_va(l) : 0ull;
                const uint64_t mir_f16 = (lm_split_on && (l + 1u == L)) ? hetero_rt.lm_x_f16_va() : 0ull;
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_post_b_f16_h, rows, 1u, 1u, 256u, 1u, 1u,
                    hetero::PostNormResNextNormBatchedF16HeteroArgs{
                        d_x->gpu_va, wide_proj_va, ext_f32, ext_f16, lv.post_ffw_norm, next_norm_va,
                        0ull, d_xf16->gpu_va, mir_f16, 0ull, 0ull, H, eps_post, eps_pre})) return 1;
                if (mir_f16) {
                    ib.emit_intra_chain_barrier();
                    hetero::emit_pm4_signal_ffn_in_ready(ib, hetero_rt.gtt_base_va(), L);
                }
            } else
#endif
            if (k_post_b_f16) {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_post_b_f16, rows, 1u, 1u, 256u, 1u, 1u,
                    PostNormResNextNormBatchedF16Args{
                        d_x->gpu_va, wide_proj_va, lv.post_ffw_norm, next_norm_va,
                        0ull, d_xf16->gpu_va, H, eps_post, eps_pre})) return 1;
            } else {
                if (!HsacoRegistry::emit_kernel(
                    ib, arena, drv, *k_post_f16_i8, rows, 1u, 1u, 1024u, 1u, 1u,
                    PostNormResNextNormF16I8Args{
                        d_x->gpu_va, wide_proj_va, lv.post_ffw_norm, next_norm_va,
                        0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va,
                        m, H, eps_post, eps_pre})) return 1;
            }
            ++dispatches;
            ib.emit_intra_chain_barrier();
            { uint32_t t1 = pf_mark(); pf_rec("post_ffn_norm", pf_cur, t1); pf_cur = t1; }
        }
        if (do_pf_prof) pf_prof_t_end = pf_cur;

        if (combine_tail) {
            auto* ptr=arena.peek_next_host_ptr<LmHeadQ6kArgmaxArgs>();
            if(!ptr)return 1;
            lm_input[prompt_ib_slot(rows)]=ptr+offsetof(LmHeadQ6kArgmaxArgs,d_x_f16);
        }
        const uint64_t last_x_f16_va = d_xf16->gpu_va + static_cast<uint64_t>(rows - 1u) * static_cast<uint64_t>(H) * 2ull;
        if (!HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_lm_q6k, static_cast<uint32_t>(lm_tiles), 1u, 1u, 64u, 1u, 1u,
            LmHeadQ6kArgmaxArgs{
                out_w_buf->gpu_va, last_x_f16_va, d_part_val->gpu_va, d_part_idx->gpu_va,
                1, lm_v_amd, H, lm_tiles, out_mult})) return 1;
        ++dispatches;
        ib.emit_intra_chain_barrier();
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (lm_split_on) {
            if (!HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_lm_red_pair, 1u, 1u, 1u, 256u, 1u, 1u,
                ReduceLmHeadArgmaxPairArgs{
                    d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles, 0,
                    pf64_am_va, hetero_rt.amd_lm_val_va()})) return 1;
        } else
#endif
        if (!HsacoRegistry::emit_kernel(
            ib, arena, drv, *k_lm_red, 1u, 1u, 1u, 256u, 1u, 1u,
            ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles, 0, pf64_am_va})) return 1;
        ++dispatches;
        ib.finalize();
        return 0;
    };

    uint32_t row_dispatches = 0, tail_dispatches = 0, d32 = 0, d64 = 0, d128 = 0, d256 = 0, d384 = 0, d512 = 0;
    uint32_t hot_dispatches = 0;
    if (vram_kernargs) arena.begin_static();
    if (build_rows(ib, 1, &kv1, total_kernels) ||
        (row_prefill && tree_mode && build_rows(tail_ib, 8, &row_kv8, tail_dispatches)) ||
        (row_prefill && build_rows(row_ib, 16, &row_kv, row_dispatches)) ||
        (row_prefill && max_prefill_m >= 32 && build_rows(row_ib32, 32, &row_kv32, d32)) ||
        (split_hot && build_wmma_prefill(hot_ib64, 64, &hot_kv64, hot_dispatches)) ||
        (row_prefill && max_prefill_m >= 64 && (has_wmma_pf_kernels ? build_wmma_prefill(row_ib64, 64, &row_kv64, d64, cold) : build_rows(row_ib64, 64, &row_kv64, d64))) ||
        (row_prefill && max_prefill_m >= 128 && has_wmma_pf_kernels && build_wmma_prefill(row_ib128, 128, &row_kv128, d128)) ||
        (row_prefill && max_prefill_m >= 256 && has_wmma_pf_kernels && build_wmma_prefill(row_ib256, 256, &row_kv256, d256)) ||
        (enable_pf384 && row_prefill && max_prefill_m >= 512 && has_wmma_pf_kernels && build_wmma_prefill(row_ib384, 384, &row_kv384, d384)) ||
        (row_prefill && max_prefill_m >= 512 && has_wmma_pf_kernels && build_wmma_prefill(row_ib512, 512, &row_kv512, d512))) return 1;
    const std::array<const pm4::StaticIB*,12> prompt_full{
        &ib,nullptr,nullptr,&tail_ib,&row_ib,&row_ib32,&row_ib64,&row_ib128,
        &row_ib256,&row_ib512,&hot_ib64,&row_ib384};
    const std::array<const pm4::StaticIB*,12> prompt_kv{
        &kv1,nullptr,nullptr,&row_kv8,&row_kv,&row_kv32,&row_kv64,&row_kv128,
        &row_kv256,&row_kv512,&hot_kv64,&row_kv384};
    // Full command lengths include any shorter KV-only views. In the default
    // compressed mode the hot 64-row stream aliases the unused 128-row slice;
    // port 47 builds the 128-row stream too and gives the hot 64 its own slice.
    (void)d384;
    const bool built_row128 = row_prefill && max_prefill_m >= 128 && has_wmma_pf_kernels;
    const auto prompt_args = arena.finish_static({&ib, &tail_ib, &row_ib, &row_ib32, &row_ib64,
                                                   split_hot ? &hot_ib64 : nullptr,
                                                   built_row128 ? &row_ib128 : nullptr,
                                                   &row_ib256, &row_ib384, &row_ib512});
    // Flush CPU Write-Combining buffers to VRAM (ReBAR) before first GPU fetch of StaticIB
    std::atomic_thread_fence(std::memory_order_seq_cst);
    (void)*reinterpret_cast<const volatile uint32_t*>(ib_decode->host_ptr);

    // 8b. Build Split-Tap M=16 Verify StaticIBs:
    //     - ib_v16_pre : layers 0..49 (captures all 5 DFlash-2 hook taps {2,14,26,38,50} -> RELEASE_MEM(seq_tap_done))
    //     - ib_v16_post: layers 50..51 + M=16 Q6_K LM-Head + Argmax -> GttControlSlot::argmax[0..15]
    pm4::StaticIB ib_pre{},ib_post{};
    if(verify_resources.build_verify) {
        ib_pre={static_cast<uint32_t*>(ib_v16_pre->host_ptr),ib_v16_pre->gpu_va,0u,verify_resources.pre_bytes/4u};
        ib_post={static_cast<uint32_t*>(ib_v16_post->host_ptr)+post_offset/4,
                 bindings_va+post_offset,0u,(verify_resources.post_bytes-post_offset)/4u};
    }
    uint32_t v16_kernels = 0;

    // Optional --profile-v16 per-stage GPU clock profiler (0 overhead when OFF)
    KfdBuffer prof_ts_buf{};
    uint64_t* prof_ts_host = nullptr;
    struct ProfSpan { const char* name; uint32_t idx0; uint32_t idx1; };
    std::vector<ProfSpan> prof_spans;
    uint32_t prof_slot = 0u;
    if (profile_v16) {
        auto pres = drv.alloc_buffer(MemoryDomain::GttCoherent, 16u << 10, true);
        if (!pres) { std::cerr << "[FAIL] profile_v16 GTT alloc failed\n"; return 1; }
        prof_ts_buf = *pres;
        prof_ts_host = static_cast<uint64_t*>(prof_ts_buf.host_ptr);
    }
    auto prof_mark = [&](pm4::StaticIB& dst_ib) -> uint32_t {
        if (!profile_v16 || prof_slot >= 2040u) return 0u;
        const uint32_t s = prof_slot++;
        dst_ib.emit_gpu_timestamp(prof_ts_buf.gpu_va + static_cast<uint64_t>(s) * 8ull);
        return s;
    };
    auto prof_rec = [&](const char* name, uint32_t i0, uint32_t i1) {
        if (profile_v16) prof_spans.push_back({name, i0, i1});
    };

    // Shelf Port #3: 2-Stage 3-bit Head Screen for Verify16/32 Q6_K LM-Head (VRAM-budget gated)
    KfdBuffer d_hs_w3{};
    KfdBuffer d_hs_bmax{};
    KfdBuffer d_hs_meta{};
    bool head_screen_on = false;
    const int32_t hs_nb_v = V/128+(V%128!=0);
    const auto hs = head_screen_layout(hs_nb_v, verify_m, hs_hot);
    const int32_t hs_max_unique = hs.max_unique;
    if (!lm_split_on && !disable_head_screen && (dflash2_on || bench_v16) &&
        static_cast<uint32_t>(t_out_w->ggml_type) == 14u &&
        hs_nb_v <= 2048 && (H & 255) == 0 &&
        k_hs_build && k_hs_q128 && k_hs_screen && k_hs_pickr && k_hs_dedup && k_hs_refine) {
        const uint64_t hs_w3_bytes = static_cast<uint64_t>(hs_nb_v) * 8ull * static_cast<uint64_t>(H >> 8) * 1600ull;
        const uint64_t hs_bmax_bytes = 32ull * static_cast<uint64_t>(hs_nb_v) * 4ull;
        const uint64_t hs_meta_bytes = abi::align_up(hs.bytes, abi::kGpuPageSize);
        const uint64_t hs_need = hs_w3_bytes + hs_bmax_bytes + hs_meta_bytes + (128ull << 20);
        if (drv.vram_used_bytes() + hs_need <= amd_cap) {
            auto r_w3   = drv.alloc_buffer(MemoryDomain::VramData, hs_w3_bytes, false);
            auto r_bmax = drv.alloc_buffer(MemoryDomain::VramData, hs_bmax_bytes, false);
            auto r_meta = drv.alloc_buffer(MemoryDomain::VramData, hs_meta_bytes, false);
            if (r_w3 && r_bmax && r_meta) {
                d_hs_w3   = *r_w3;
                d_hs_bmax = *r_bmax;
                d_hs_meta = *r_meta;
                auto t_hs0 = std::chrono::steady_clock::now();
                pm4::StaticIB hs_ib{static_cast<uint32_t*>(ib_repack->host_ptr), ib_repack->gpu_va, 0u,verify_resources.repack_bytes/4u};
                hs_ib.emit_intra_chain_barrier();
                if (!HsacoRegistry::emit_kernel(
                        hs_ib, arena, drv, *k_hs_build,
                        static_cast<uint32_t>(hs_nb_v * 8), static_cast<uint32_t>(H >> 8), 1u, 32u, 1u, 1u,
                        LmHeadQ6kTo3BitArgs{out_w_buf->gpu_va, d_hs_w3.gpu_va, V, H})) {
                    std::cerr << "[WARN] head_screen build emit_kernel failed; falling back to full Q6_K LM-Head\n";
                } else {
                    hs_ib.finalize();
                    const uint32_t hs_seq = slot->seq_verify_done + 1u;
                    if(cq_ring.submit_ib_step(hs_ib,fence_va,hs_seq,false)) {
                        if(!spin_wait_gtt_seq(&slot->seq_verify_done,hs_seq,100'000'000u)){
                            std::cerr<<"[FAIL] head_screen build submitted but completion unconfirmed; refusing buffer reuse\n";
                            return 1;
                        }
                        head_screen_on = true;
                        auto t_hs1 = std::chrono::steady_clock::now();
                        std::cout << "[KFD HEAD-SCREEN] 3-bit signed Tile16-SOA ready ("
                                  << (static_cast<double>(hs_w3_bytes) / (1024.0 * 1024.0)) << " MiB, hot="
                                  << hs.hot << ", max_u=" << hs_max_unique << ", build="
                                  << std::chrono::duration<double, std::milli>(t_hs1 - t_hs0).count() << " ms)\n";
                    } else {
                        std::cerr<<"[WARN] head_screen build not submitted; falling back to full Q6_K LM-Head\n";
                    }
                }
                if(!head_screen_on){
                    if(!drv.free_buffer(d_hs_w3)||!drv.free_buffer(d_hs_bmax)||!drv.free_buffer(d_hs_meta))return 1;
                }
            } else {
                if(r_w3&&!drv.free_buffer(*r_w3))return 1;
                if(r_bmax&&!drv.free_buffer(*r_bmax))return 1;
                if(r_meta&&!drv.free_buffer(*r_meta))return 1;
            }
        }
    }

    const uint32_t verify_mu = static_cast<uint32_t>(verify_m);
    const uint64_t verify_btoks_va = tree32_mode ? (gtt_tree32_buf.gpu_va + offsetof(GttTreeControl32, btoks)) : btoks_va;
    const uint64_t verify_argmax_va = tree32_mode ? (gtt_tree32_buf.gpu_va + offsetof(GttTreeControl32, argmax)) : argmax_va;

    const strata::gfx1101::KernelBank<const elf::ResolvedKernel*> verify_kernels{
        k_wmma_q4k,k_wmma_q5k,k_wmma_q6k,k_wmma_xxs_i8,k_wmma_iq3s_i8,
        q8_native_ready?(verify_m<=16?k_q8_m16:k_q8_m32):nullptr,
        q4_0_native_ready?(verify_m<=16?k_q4_0_m16:k_q4_0_m32):nullptr,
        iq4_nl_native_ready?(verify_m<=16?k_iq4_nl_m16:k_iq4_nl_m32):nullptr,
        q4_1_native_ready?(verify_m<=16?k_q4_1_m16:k_q4_1_m32):nullptr};
    const auto bind_verify=[&](uint32_t qt,int32_t n,int32_t k,int32_t m,uint32_t split) {
        using namespace strata::gfx1101;
        return verify_projection(qt,target_layout,
            needs_iq3_input(qt)?InputPrecision::I8BlockScale:InputPrecision::F16,n,k,
            static_cast<uint32_t>(m),split,verify_kernels,block32_caps);
    };
    const auto emit_bound_verify=[&](pm4::StaticIB& dst_ib,const auto& plan,uint64_t w_va,
            uint64_t x_f16_va,uint64_t x_i8_va,uint64_t x_sc_va,uint64_t y_f32_va){
        using namespace strata::gfx1101;
        const auto emit = [&](const auto& args) {
            const auto r=HsacoRegistry::emit_kernel(dst_ib,arena,drv,*plan.kernel,plan.gx,plan.gy,
                                      plan.gz,plan.threads,1u,1u,args,plan.dynamic_lds);
            if(!r)std::cerr << "[FAIL] emit_proj_m16: " << r.error().message << "\n";
            return bool(r);
        };
        if(!emit_wmma_arguments(plan,w_va,x_f16_va,x_i8_va,x_sc_va,y_f32_va,emit))return false;
        ++v16_kernels;
        return true;
    };
    // O and down may split K only if the *actual* consumer (packed/plain,
    // local/relay) can reduce all submitted partials. Otherwise emit both
    // producer and consumer as a single split. Never silently drop parts.
    const auto consumer_split=[&](uint32_t requested,bool packed) -> uint32_t {
        if(requested!=2&&requested!=4)return 1;
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if(hetero_on)return native_repacker_compatible(hetero_post_kernel(packed,requested),
            sizeof(hetero::PostNormResNextNormF16I8HeteroArgs))?requested:1u;
#endif
        return native_repacker_compatible(post_kernel(packed,requested),sizeof(PostNormResNextNormF16I8Args))?
            requested:1u;
    };
    auto emit_proj_m16 = [&](pm4::StaticIB& dst_ib, uint64_t w_va, uint32_t qt,
                             uint64_t x_f16_va, uint64_t x_i8_va, uint64_t x_sc_va,
                             uint64_t y_f32_va, int32_t N, int32_t K, int32_t M = 16, uint32_t sk = 1u) -> bool {
        const auto plan=bind_verify(qt,N,K,M,sk);
        if(!plan||!plan->kernel->wave32){
            std::cerr<<"[FAIL] Unsupported verify projection qtype="<<qt<<" M="<<M<<" N="<<N<<" K="<<K<<" split="<<sk<<"\n";
            return false;
        }
        return emit_bound_verify(dst_ib,*plan,w_va,x_f16_va,x_i8_va,x_sc_va,y_f32_va);
    };

    const uint64_t pos_va   = gtt_buf->gpu_va + offsetof(GttControlSlot, pos);
    const uint64_t tap_fva  = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_tap_done);

    const auto* tree_norm = reg.find("31qknorm_rope_tree_batched_kernel");
    const auto attn_threads = df2_hip::verify_w2::attention_threads(
        multi_req_mode ? static_cast<size_t>(ctx_len) : prompt_ids.size());
    // The symbol encodes the wave count. Fail lookup with stale one-wave HSACOs.
    static_assert(df2_hip::verify_w2::kAttentionWaves == 4);
    const auto* tree_attn = reg.find(attn_threads == 32 ? "34gqa_attn_tree_gated_batched_kernelILi1E"
                                                       : "34gqa_attn_tree_gated_batched_kernelILi4E");
    const auto* commit_layers = reg.find("glimmer_commit_tree_layers_kernel");
    const bool batch_commit = commit_layers && commit_layers->wave32 &&
        !commit_layers->private_segment_fixed_size && commit_layers->kernarg_size == sizeof(kv_batch::Commit);
    const auto* tree_copy = reg.find("31tree_kv_compact_accepted_kernel");
    const auto* tree32_norm = (tree32_mode && has_attn_hsaco) ? reg.find("qknorm_rope_tree32_kernel") : nullptr;
    const auto* tree32_attn = (tree32_mode && has_attn_hsaco) ? reg.find("gqa_attn_tree32_gated_kernel") : nullptr;
    const auto* tree32_copy = (tree32_mode && has_attn_hsaco) ? reg.find("tree_kv_compact32_kernel") : nullptr;
    const uint64_t depth_va = gtt_buf->gpu_va + offsetof(GttControlSlot, depth);
    const uint64_t masks_va = gtt_buf->gpu_va + offsetof(GttControlSlot, masks);
    const uint64_t depth32_va = tree32_mode ? (gtt_tree32_buf.gpu_va + offsetof(GttTreeControl32, depth)) : 0ull;
    const uint64_t masks32_va = tree32_mode ? (gtt_tree32_buf.gpu_va + offsetof(GttTreeControl32, masks)) : 0ull;
    const uint64_t acc_nodes32_va = tree32_mode ? (gtt_tree32_buf.gpu_va + offsetof(GttTreeControl32, accepted_node_indices)) : 0ull;
    const uint64_t acc_len32_va = tree32_mode ? (gtt_tree32_buf.gpu_va + offsetof(GttTreeControl32, accepted_len)) : 0ull;
    const uint64_t tree_stride = scratch.verify * KV * sizeof(uint16_t);
    // Repacking has completed. Reuse its command storage for the path commit.
    pm4::StaticIB commit{static_cast<uint32_t*>(ib_repack->host_ptr),ib_repack->gpu_va,
                         0u,verify_resources.repack_bytes/4u};
    // Start after the one-shot screen builder, whose IB is reused by commit.
    if (vram_kernargs&&verify_resources.build_verify) arena.begin_static();
    KfdBuffer tree_kv{};
    if (tree_mode) {
        if (tree32_mode) {
            if (!tree32_norm || !tree32_attn ||
                tree32_norm->private_segment_fixed_size != 0u ||
                tree32_attn->private_segment_fixed_size != 0u ||
                (!batch_commit && (!tree32_copy || tree32_copy->private_segment_fixed_size != 0u)) ||
                !reg.find("27df2_inject_tree_path_kernel")) {
                std::cerr << "[FAIL] --dflash2 tree32 requires glimmer_attention_gfx1101.gfx1101.hsaco built with STRATA_NATIVE_KFD_ONLY=1\n";
                return 1;
            }
        } else if (!tree_norm || !tree_attn || (!batch_commit && !tree_copy) || !reg.find("27df2_inject_tree_path_kernel") ||
            tree_attn->kernarg_size != sizeof(TreeAttentionArgs) + sizeof(elf::Cov5ImplicitArgs)) {
            std::cerr << "[FAIL] Rebuild glimmer_hsaco_offline for tree verification\n";
            return 1;
        }
        auto storage = drv.alloc_buffer(MemoryDomain::VramData, 2 * L * tree_stride, false);
        if (!storage) return 1;
        tree_kv = *storage;
        commit.emit_intra_chain_barrier();
        if (batch_commit) {
            // Tree32 publishes its selected node IDs in the same int32
            // control slot as Tree16 for the draft ring injector.
            if (!HsacoRegistry::emit_kernel(commit, arena, drv, *commit_layers, L, 16, 1, 32, 1, 1,
                    kv_batch::Commit{bindings_va, tree_kv.gpu_va,
                        gtt_buf->gpu_va + offsetof(GttControlSlot, accepted), pos_va,
                        gtt_buf->gpu_va + offsetof(GttControlSlot, accepted_len),
                        verify_m, swa_cap, cold ? -1 : glob_fp16_cap, 0})) return 1;
        }
    }

    uint32_t prof_t_start=0,prof_t_end=0;
    if(verify_resources.build_verify) {
    // Pre-tap StaticIB: embed M=16 + weightless norm + layer 0 norm (f16+i8) + layers 0..48 + tap[4] at entry of layer 49
    ib_pre.emit_intra_chain_barrier();
    prof_t_start=prof_mark(ib_pre);
    if (!with_native_embedding_args(*embedding,tok_embd_buf->gpu_va,verify_btoks_va,d_x->gpu_va,
             verify_m,H,true,eps_pre,[&](const auto& args) {
                 return static_cast<bool>(HsacoRegistry::emit_kernel(
                     ib_pre,arena,drv,*k_embd,verify_mu,1u,1u,256u,1u,1u,args));
             })) { std::cerr<<"[FAIL] KFD embedding dispatch failed\n"; return 1; }
    ++v16_kernels;
    ib_pre.emit_intra_chain_barrier();
    // Keep this F16 side output even for packed-only projections: this
    // specific legacy vec4 producer also uses it to select half rounding.
    if (!HsacoRegistry::emit_kernel(
        ib_pre, arena, drv, *k_rms_b_i8, verify_mu, 1u, 1u, 256u, 1u, 1u,
        RmsNormBatchedF16I8Args{
            d_x->gpu_va, layers[0].attn_norm, 0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va,
            verify_m, H, eps_pre})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
    ++v16_kernels;
    ib_pre.emit_intra_chain_barrier();
    prof_rec("embed+norm0", prof_t_start, prof_mark(ib_pre));

    const uint32_t verify_gy = static_cast<uint32_t>((verify_m + 15) / 16);
    int tap_idx = 0;
    for (uint32_t l = 0; l < L; ++l) {
        pm4::StaticIB& cur_ib = (l < kTapLayers[4]) ? ib_pre : ib_post;
        if (l == kTapLayers[4]) {
            // Capture final tap[4] at layer 49 input at the end of ib_pre (before switching to ib_post!)
            if(verify_resources.capture_taps){
                if(!emit_tap(ib_pre,4,verify_mu))return 1;
                ++v16_kernels;
            }
            ib_pre.finalize();
            ib_post.emit_intra_chain_barrier();
            tap_idx = 5;
        } else if (tap_idx < 4 && l == kTapLayers[static_cast<size_t>(tap_idx)]) {
            if(verify_resources.capture_taps){
                if(!emit_tap(cur_ib,tap_idx,verify_mu))return 1;
                ++v16_kernels;
            }
            ++tap_idx;
        }

        const auto& lv = layers[l];
        const bool is_global = GlimmerConfig::is_global_layer(l);
        const int32_t is_swa = is_global ? 0 : 1;
        const int32_t cap    = is_global ? (cold ? -1 : glob_fp16_cap) : swa_cap;

        const auto emit_attention_verify=[&](const attention_plan::Matrix& w,uint64_t out){
            return emit_proj_m16(cur_ib,w.va,w.wire,d_xf16->gpu_va,d_xi8->gpu_va,d_xscale->gpu_va,out,w.n,w.k,verify_m);
        };
        const uint32_t ps_qkv0 = prof_mark(cur_ib);
        const bool pair_iq=attention_plan::can_pair(lv.attn.q,lv.attn.gate,ffn_quant::kGgmlIq3Xxs,
            native_repacker_compatible(k_wmma_xxs_p,offsetof(WmmaIq3xxsI8PairArgs,K)+sizeof(int32_t)));
        const bool pair_q4=verify_m<=16&&attention_plan::can_pair(lv.attn.q,lv.attn.gate,ffn_quant::kGgmlQ4K,
            native_repacker_compatible(k_wmma_q4k_p,offsetof(Df2GemmWmmaQ4kQkvM16Args,K)+sizeof(int32_t)));
        if (pair_iq) {
            const uint32_t nb_n = static_cast<uint32_t>((Q + 63) / 64);
            if (!HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_wmma_xxs_p, nb_n * 2u, verify_gy, 1u, 128u, 1u, 1u,
                WmmaIq3xxsI8PairArgs{
                    lv.attn.q.va, lv.attn.gate.va, d_xi8->gpu_va, d_xscale->gpu_va, 0ull,
                    d_q_va, d_gate_va, verify_m, Q, H},
                /*dynamic_lds_bytes=*/4096u * 4u)) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
            ++v16_kernels;
        } else if (pair_q4) {
            const uint32_t nb_n = static_cast<uint32_t>((Q + 63) / 64);
            if (!HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_wmma_q4k_p, nb_n * 2u, 1u, 1u, 128u, 1u, 1u,
                Df2GemmWmmaQ4kQkvM16Args{
                    lv.attn.q.va, lv.attn.gate.va, 0ull, d_xf16->gpu_va,
                    d_q_va, d_gate_va, 0ull,
                    verify_m, Q, Q, 0, H})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
            ++v16_kernels;
        } else {
            if (!emit_attention_verify(lv.attn.q,d_q_va)) return 1;
            if (!emit_attention_verify(lv.attn.gate,d_gate_va)) return 1;
        }
        const auto* k_kv_sk=select_kv_split_kernel(lv);
        const bool use_kv_sk=!tree32_mode&&k_kv_sk&&d_k_part&&d_v_part&&
            d_k_part->gpu_va&&d_v_part->gpu_va;
        if (use_kv_sk) {
            if (!HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_kv_sk, static_cast<uint32_t>((KV + 15) / 16), 2u, 4u, 32u, 1u, 1u,
                KvPairSplitk1WaveArgs{lv.attn.k.va, lv.attn.v.va, d_xf16->gpu_va, d_k_part->gpu_va, d_v_part->gpu_va, verify_m, KV, H})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
            ++v16_kernels;
        } else {
            if (!emit_attention_verify(lv.attn.k,d_k_va)) return 1;
            if (!emit_attention_verify(lv.attn.v,d_v_va)) return 1;
        }
        cur_ib.emit_intra_chain_barrier();
        const uint32_t ps_qkv1 = prof_mark(cur_ib);
        prof_rec(pair_iq?"qkv_xxs_pair+kv":pair_q4?"qkv_q4_pair+kv":"qkv_separate+kv", ps_qkv0, ps_qkv1);

        const uint32_t sk_o=consumer_split(v16_sk_o,lv.ffn_uses_i8());
        const auto output=bind_verify(lv.attn.o.wire,lv.attn.o.n,lv.attn.o.k,verify_m,sk_o);
        if(!output||!output->kernel->wave32){std::cerr<<"[FAIL] Missing verify O binding at layer "<<l<<"\n";return 1;}
        const bool packed=output->abi==strata::gfx1101::WmmaAbi::IQ3XXSI8||
                          output->abi==strata::gfx1101::WmmaAbi::IQ3SI8;
        if (tree_mode) {
            const auto tk = tree_kv.gpu_va + 2 * l * tree_stride;
            const auto tv = tk + tree_stride;
            if (tree32_mode) {
                if (!HsacoRegistry::emit_kernel(cur_ib, arena, drv, *tree32_norm, 34u, 32u, 1u, 32u, 1u, 1u,
                        TreeNorm32Args{d_q_va, d_k_va, d_v_va, lv.attn_q_norm, lv.attn_k_norm,
                            tk, tv, depth32_va, 0, 32, 2, 0, is_swa, 0,
                            is_swa ? neg_log2_theta_div64 : 0.f, eps_pre, pos_va,
                            use_kv_sk ? d_k_part->gpu_va : 0ull, use_kv_sk ? d_v_part->gpu_va : 0ull,
                            use_kv_sk ? (verify_m * KV) : 0, 32})) return 1;
                cur_ib.emit_intra_chain_barrier();
                if (l + 1 == L) kv16_post = cur_ib.finalized_prefix();
                if (!HsacoRegistry::emit_kernel(cur_ib, arena, drv, *tree32_attn, 32u, 32u, 1u, 32u, 1u, 1u,
                        TreeAttention32Args{d_q_va, d_gate_va, lv.k_cache, lv.v_cache,
                            tk, tv, depth32_va, masks32_va, 0ull, packed ? 0ull : d_xf16->gpu_va,
                            32, 0, is_swa, swa_ar, cap, 0, pos_va,
                            packed ? d_xi8->gpu_va : 0ull, packed ? d_xscale->gpu_va : 0ull, 0, 32}))
                    return 1;
                cur_ib.emit_intra_chain_barrier();
                v16_kernels += 2;
                if (!batch_commit && !HsacoRegistry::emit_kernel(commit, arena, drv, *tree32_copy, 2u, 32u, 1u, 32u, 1u, 1u,
                        TreeCompact32Args{lv.k_cache, lv.v_cache, tk, tv, acc_nodes32_va,
                            0, 0, 2, is_swa, cap, 0, pos_va, acc_len32_va, 32, 0})) return 1;
            } else {
                if (!HsacoRegistry::emit_kernel(cur_ib, arena, drv, *tree_norm, 34, 16, 1, 64, 1, 1,
                        TreeNormArgs{d_q_va, d_k_va, d_v_va, lv.attn_q_norm, lv.attn_k_norm,
                            tk, tv, depth_va, 0, 32, 2, 0, is_swa, 0,
                            is_swa ? neg_log2_theta_div64 : 0.f, eps_pre, pos_va,
                            use_kv_sk ? d_k_part->gpu_va : 0, use_kv_sk ? d_v_part->gpu_va : 0,
                            use_kv_sk ? 16 * KV : 0})) return 1;
                cur_ib.emit_intra_chain_barrier();
                if (l + 1 == L) kv16_post = cur_ib.finalized_prefix();
                if (cold && is_global) {
                    if (!emit_cold_attention(cur_ib, l, 16, tk, tv, masks_va)) return 1;
                    cur_ib.emit_intra_chain_barrier();
                    const auto cast=attn_f32_pack_plan(16,packed);
                    if(cast){
                        if(!emit_attn_f32_pack(cur_ib,16,*cast,v16_kernels))return 1;
                    }else{
                        if (!HsacoRegistry::emit_kernel(cur_ib, arena, drv, *k_f32_to_f16,
                                (16 * Q + 511) / 512, 1, 1, 256, 1, 1,
                                F32ToF16Args{d_attn_out->gpu_va, d_xf16->gpu_va, 16 * Q})) return 1;
                        ++v16_kernels;
                        if (packed) {
                            cur_ib.emit_intra_chain_barrier();
                            if (!HsacoRegistry::emit_kernel(cur_ib, arena, drv, *k_quant_i8,
                                    (Q + 127) / 128, 16, 1, 32, 4, 1,
                                    QuantizeF16ToI8Args{d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, 16, Q})) return 1;
                            ++v16_kernels;
                        }
                    }
                } else if (!HsacoRegistry::emit_kernel(cur_ib, arena, drv, *tree_attn, packed ? 32u : 16u, 16, 1, attn_threads, 1, 1,
                        TreeAttentionArgs{d_q_va, d_gate_va, lv.k_cache, lv.v_cache,
                            tk, tv, depth_va, masks_va, 0, packed ? 0 : d_xf16->gpu_va, 16, 0, is_swa, swa_ar, cap, 0, pos_va,
                            packed ? d_xi8->gpu_va : 0, packed ? d_xscale->gpu_va : 0, !packed}))
                    return 1;
                cur_ib.emit_intra_chain_barrier();
                v16_kernels += 2;
                if (!batch_commit && !HsacoRegistry::emit_kernel(commit, arena, drv, *tree_copy, 2, 16, 1, 32, 1, 1,
                        TreeCompactArgs{lv.k_cache, lv.v_cache, tk, tv,
                            gtt_buf->gpu_va + offsetof(GttControlSlot, accepted),
                            0, 0, 2, is_swa, cap, 0, pos_va,
                            gtt_buf->gpu_va + offsetof(GttControlSlot, accepted_len)})) return 1;
            }
        } else {
            if (!HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_qk_batched, 34u, 16u, 1u, 64u, 1u, 1u,
                QkNormRopeKvStoreBatchedArgs{
                    d_q_va, d_k_va, d_v_va, lv.attn_q_norm, lv.attn_k_norm,
                    lv.k_cache, lv.v_cache, 0, 32, 2, cap, is_swa, /*is_neox=*/0,
                    is_swa ? neg_log2_theta_div64 : 0.0f, eps_pre, pos_va,
                    use_kv_sk ? d_k_part->gpu_va : 0ull,
                    use_kv_sk ? d_v_part->gpu_va : 0ull,
                    use_kv_sk ? (16 * KV) : 0})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
            ++v16_kernels;
            cur_ib.emit_intra_chain_barrier();

            if (l + 1 == L) kv16_post = cur_ib.finalized_prefix();
            // Fused GQA-16 + Sigmoid Gate + packed INT8 quantize (0 k_quant_i8 launches, -52 barriers!)
            if (packed) {
                if(!k_gqa_fused){std::cerr<<"[FAIL] Missing packed verify attention producer\n";return 1;}
                if (!HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_gqa_fused, 32u, 16u, 1u, 32u, 1u, 1u,
                    GqaAttnCausalGatedBatchedArgs{
                        d_q_va, d_gate_va, lv.k_cache, lv.v_cache,
                        0ull, 0ull, 0, is_swa, swa_ar, cap, pos_va,
                        d_xi8->gpu_va, d_xscale->gpu_va})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
                ++v16_kernels;
                cur_ib.emit_intra_chain_barrier();
            } else {
                if(!k_gqa_vec4){std::cerr<<"[FAIL] Missing FP16 verify attention producer\n";return 1;}
                if (!HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_gqa_vec4, 16u, 16u, 1u, 32u, 1u, 1u,
                    Gqa16SwaVerifyVec4Args{
                        d_q_va, d_gate_va, lv.k_cache, lv.v_cache,
                        0ull, d_xf16->gpu_va, 0, is_swa, swa_ar, cap, pos_va})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
                ++v16_kernels;
                cur_ib.emit_intra_chain_barrier();
            }

        }

        const uint32_t ps_o0 = prof_mark(cur_ib);
        prof_rec("qknorm+attn", ps_qkv1, ps_o0);
        if(!emit_bound_verify(cur_ib,*output,lv.attn.o.va,d_xf16->gpu_va,d_xi8->gpu_va,d_xscale->gpu_va,d_proj_out_va))return 1;
        cur_ib.emit_intra_chain_barrier();
        const uint32_t ps_o1 = prof_mark(cur_ib);
        prof_rec(lv.attn.o.wire == 12u ? "o_proj_q4k" : (lv.attn.o.wire == 21u ? "o_proj_iq3s" : "o_proj_other"), ps_o0, ps_o1);

        const bool ffn_needs_f16 = lv.ffn.gu.f16;
        const uint64_t ffn_norm_f16_va = ffn_needs_f16 ? d_xf16->gpu_va : 0ull;
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (hetero_on) {
            const auto* k_post_o_h = hetero_post_kernel(lv.ffn_uses_i8(), sk_o);
            if (!HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_post_o_h, verify_mu, 1u, 1u, 1024u, 1u, 1u,
                hetero::PostNormResNextNormF16I8HeteroArgs{
                    d_x->gpu_va, d_proj_out_va, 0ull, 0ull, lv.post_attn_norm, lv.ffn_norm,
                    0ull, ffn_norm_f16_va, d_xi8->gpu_va, d_xscale->gpu_va,
                    hetero_rt.x_i8_va(l), hetero_rt.x_sc_va(l), verify_m, H, eps_post, eps_pre})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
            ++v16_kernels;
            cur_ib.emit_intra_chain_barrier();
            hetero::emit_pm4_signal_ffn_in_ready(cur_ib, hetero_rt.gtt_base_va(), l);
        } else
#endif
        {
            const auto* k_post_o = post_kernel(lv.ffn_uses_i8(), sk_o);
            if (!HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_post_o, verify_mu, 1u, 1u, 1024u, 1u, 1u,
                PostNormResNextNormF16I8Args{
                    d_x->gpu_va, d_proj_out_va, lv.post_attn_norm, lv.ffn_norm,
                    0ull, ffn_norm_f16_va, d_xi8->gpu_va, d_xscale->gpu_va, verify_m, H, eps_post, eps_pre})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
            ++v16_kernels;
            cur_ib.emit_intra_chain_barrier();
        }
        const uint32_t ps_gu0 = prof_mark(cur_ib);
        prof_rec("post_attn_norm", ps_o1, ps_gu0);

        // Only request INT8 and scales when the down projection consumes them.
        const bool fused_xx = lv.ffn.gate.wire==18u && lv.ffn.up.wire==18u&&
            native_repacker_compatible(k_wmma_gu_xx,offsetof(WmmaIq3xxsI8FusedGuArgs,K)+sizeof(int32_t));
        const bool fused_xs_ss = (lv.ffn.gate.wire == 18u || lv.ffn.gate.wire == 21u) && lv.ffn.up.wire == 21u&&
            native_repacker_compatible(lv.ffn.gate.wire==18u?k_wmma_gu_xs:k_wmma_gu_ss,
                offsetof(WmmaIq3sI8FusedGuArgs,K)+sizeof(int32_t));
        auto down = ffn_down_inputs(lv.ffn.down.wire, fused_xx || fused_xs_ss,
                                    d_xf16->gpu_va, d_ffn_gate_va, d_ffn_up_va);
        const auto block32_gu=choose_block32_gu(verify_m,lv,
            !down.needs_quantize()&&lv.ffn.down_input.f16);
        const char* gu_tag = "ffn_gu_other";
        {
            const uint32_t gx_i = static_cast<uint32_t>((I_amd + 63) / 64);
            if (fused_xx) {
                gu_tag = "ffn_gu_xxs_xxs";
                if (!HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_wmma_gu_xx, gx_i, verify_gy, 1u, 128u, 1u, 1u,
                    WmmaIq3xxsI8FusedGuArgs{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xi8->gpu_va, d_xscale->gpu_va, 0ull,
                        0ull, down.f16, down.i8, down.scale, verify_m, I_amd, H},
                    /*dynamic_lds_bytes=*/4096u * 4u)) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
                ++v16_kernels;
            } else if (fused_xs_ss) {
                gu_tag = (lv.ffn.gate.wire == 18u) ? "ffn_gu_xxs_iq3s" : "ffn_gu_iq3s_iq3s";
                const auto* k_gu = (lv.ffn.gate.wire == 18u) ? k_wmma_gu_xs : k_wmma_gu_ss;
                if (!HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_gu, gx_i, verify_gy, 1u, 128u, 1u, 1u,
                    WmmaIq3sI8FusedGuArgs{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xi8->gpu_va, d_xscale->gpu_va,
                        0ull, down.f16, down.i8, down.scale, verify_m, I_amd, H})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
                ++v16_kernels;
            } else if(block32_gu) {
                gu_tag="ffn_gu_block32";
                down.f16=block32_gu->out;
                if(!emit_block32_gu(cur_ib,verify_m,lv,*block32_gu,v16_kernels))return 1;
            } else if (verify_m <= 16 && k_wmma_q4k_gu &&
                       lv.ffn.gate.wire == 12u && lv.ffn.up.wire == 12u &&
                       !down.needs_quantize()) {
                gu_tag = "ffn_gu_q4k_fused";
                down.f16 = d_ffn_gate_va;
                if (!HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_wmma_q4k_gu, gx_i, 1u, 1u, 128u, 1u, 1u,
                    Df2GemmWmmaQ4kFusedGuSiluArgs{
                        lv.w_ffn_gate, lv.w_ffn_up, d_xf16->gpu_va, down.f16, verify_m, I_amd, H})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
                ++v16_kernels;
            } else {
                if (!emit_proj_m16(cur_ib, lv.w_ffn_gate, lv.ffn.gate.wire, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_gate_va, static_cast<int32_t>(lv.ffn.gate.n), static_cast<int32_t>(lv.ffn.gate.k), verify_m)) return 1;
                if (!emit_proj_m16(cur_ib, lv.w_ffn_up, lv.ffn.up.wire, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_ffn_up_va, static_cast<int32_t>(lv.ffn.up.n), static_cast<int32_t>(lv.ffn.up.k), verify_m)) return 1;
                cur_ib.emit_intra_chain_barrier();
                const auto dn_plan=strata::gfx1101::verify_projection(lv.ffn.down.wire,
                    target_layout,strata::gfx1101::InputPrecision::I8BlockScale,
                    H,I_amd,verify_mu,1u,verify_kernels);
                const auto packed=silu_pack_plan(verify_m,down.needs_quantize()&&dn_plan&&dn_plan->kernel->wave32);
                if(packed){
                    if(!emit_silu_packed(cur_ib,verify_m,*packed,v16_kernels))return 1;
                    down=packed_silu_outputs(down,packed);
                }else if (!emit_separate_silu(cur_ib, verify_m, down, v16_kernels)) return 1;
            }
        }
        cur_ib.emit_intra_chain_barrier();
        const uint32_t ps_dn0 = prof_mark(cur_ib);
        prof_rec(gu_tag, ps_gu0, ps_dn0);

        const uint32_t sk_down = (lm_split_on && (l + 1u == L)) ? 1u
                                     : consumer_split(v16_sk_down,l+1u<L&&layers[l+1u].attention_uses_i8());
        if (!emit_proj_m16(cur_ib, lv.w_ffn_down, lv.ffn.down.wire, down.f16, down.i8, down.scale, d_proj_out_va, static_cast<int32_t>(lv.ffn.down.n), static_cast<int32_t>(lv.ffn.down.k), verify_m, sk_down)) return 1;
        cur_ib.emit_intra_chain_barrier();
        const uint32_t ps_dn1 = prof_mark(cur_ib);
        prof_rec(lv.ffn.down.wire == 21u ? "ffn_down_iq3s"
               : lv.ffn.down.wire == 18u ? "ffn_down_xxs"
               : lv.ffn.down.wire == 12u ? "ffn_down_q4k"
               : lv.ffn.down.wire == 13u ? "ffn_down_q5k" : "ffn_down_q6k", ps_dn0, ps_dn1);

        const uint64_t next_norm_va = (l + 1u < L) ? layers[l + 1u].attn_norm : out_norm_buf->gpu_va;
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (hetero_on) {
            hetero::emit_pm4_wait_ffn_out_ready(cur_ib, hetero_rt.gtt_base_va(), l);
            const uint32_t ps_nv_wait = prof_mark(cur_ib);
            prof_rec("hetero_wait_nv", ps_dn1, ps_nv_wait);
            const auto* k_post_dn_h = hetero_post_kernel(l + 1u < L && layers[l + 1u].attention_uses_i8(), sk_down);
            const uint64_t ext_f32 = hetero_plan.verify_fp16_d2h ? 0ull : hetero_rt.y_f32_va(l);
            const uint64_t ext_f16 = hetero_plan.verify_fp16_d2h ? hetero_rt.y_f16_va(l) : 0ull;
            if (lm_split_on && (l + 1u == L)) {
                if (!HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_post_b_f16_h, verify_mu, 1u, 1u, 256u, 1u, 1u,
                    hetero::PostNormResNextNormBatchedF16HeteroArgs{
                        d_x->gpu_va, d_proj_out_va, ext_f32, ext_f16, lv.post_ffw_norm, next_norm_va,
                        0ull, d_xf16->gpu_va, hetero_rt.lm_x_f16_va(), 0ull, 0ull,
                        H, eps_post, eps_pre})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
                ++v16_kernels;
                cur_ib.emit_intra_chain_barrier();
                hetero::emit_pm4_signal_ffn_in_ready(cur_ib, hetero_rt.gtt_base_va(), L);
            } else {
                if (!HsacoRegistry::emit_kernel(
                    cur_ib, arena, drv, *k_post_dn_h, verify_mu, 1u, 1u, 1024u, 1u, 1u,
                    hetero::PostNormResNextNormF16I8HeteroArgs{
                        d_x->gpu_va, d_proj_out_va, ext_f32, ext_f16, lv.post_ffw_norm, next_norm_va,
                        0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va,
                        0ull, 0ull, verify_m, H, eps_post, eps_pre})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
                ++v16_kernels;
                cur_ib.emit_intra_chain_barrier();
            }
            prof_rec("post_ffn_norm", ps_nv_wait, prof_mark(cur_ib));
        } else
#endif
        {
            const auto* k_post_dn = post_kernel(l + 1u < L && layers[l + 1u].attention_uses_i8(), sk_down);
            if (!HsacoRegistry::emit_kernel(
                cur_ib, arena, drv, *k_post_dn, verify_mu, 1u, 1u, 1024u, 1u, 1u,
                PostNormResNextNormF16I8Args{
                    d_x->gpu_va, d_proj_out_va, lv.post_ffw_norm, next_norm_va,
                    0ull, d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, verify_m, H, eps_post, eps_pre})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
            ++v16_kernels;
            cur_ib.emit_intra_chain_barrier();
            prof_rec("post_ffn_norm", ps_dn1, prof_mark(cur_ib));
        }
    }

    const uint32_t ps_lm0 = prof_mark(ib_post);

    if (head_screen_on) {
        const uint64_t hs_u_blocks_va  = d_hs_meta.gpu_va;
        const uint64_t hs_u_count_va   = d_hs_meta.gpu_va + hs.count_offset;
        const uint64_t hs_row_picks_va = d_hs_meta.gpu_va + hs.picks_offset;
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_hs_q128, static_cast<uint32_t>(H >> 7), verify_mu, 1u, 128u, 1u, 1u,
            QuantizeF16ToI8Args{d_xf16->gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, verify_m, H})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        ib_post.emit_intra_chain_barrier();
        const uint32_t ps_hs0 = prof_mark(ib_post);
        prof_rec("lm_hs_q128", ps_lm0, ps_hs0);
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_hs_screen, static_cast<uint32_t>(hs_nb_v), verify_gy, 1u, 256u, 1u, 1u,
            LmHead3BitScreenArgs{
                d_hs_w3.gpu_va, d_xi8->gpu_va, d_xscale->gpu_va, d_hs_bmax.gpu_va,
                verify_m, V, H, hs_nb_v, out_mult, 0})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        ib_post.emit_intra_chain_barrier();
        const uint32_t ps_hs1 = prof_mark(ib_post);
        prof_rec("lm_hs_screen3b", ps_hs0, ps_hs1);
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_hs_pickr, verify_mu, 1u, 1u, 32u, 1u, 1u,
            LmHead3BitPickRowsArgs{
                d_hs_bmax.gpu_va, hs_row_picks_va, verify_m, hs_nb_v, hs.hot, 0})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        ib_post.emit_intra_chain_barrier();
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_hs_dedup, 1u, 1u, 1u, 256u, 1u, 1u,
            LmHead3BitDedupHotArgs{
                hs_row_picks_va, hs_u_blocks_va, hs_u_count_va,
                hs.picks, hs_nb_v, hs_max_unique, 0})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        ib_post.emit_intra_chain_barrier();
        const uint32_t ps_hs2 = prof_mark(ib_post);
        prof_rec("lm_hs_pick", ps_hs1, ps_hs2);
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_hs_refine, static_cast<uint32_t>(hs_max_unique), verify_gy, 1u, 256u, 1u, 1u,
            LmHeadQ6kRefineArgmaxArgs{
                out_w_buf->gpu_va, d_xf16->gpu_va, hs_u_blocks_va, hs_u_count_va,
                d_part_val->gpu_va, d_part_idx->gpu_va,
                verify_m, V, H, hs_max_unique, out_mult, 0})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        ib_post.emit_intra_chain_barrier();
        const uint32_t ps_hs3 = prof_mark(ib_post);
        prof_rec("lm_hs_refine6k", ps_hs2, ps_hs3);
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_lm_red, verify_mu, 1u, 1u, 256u, 1u, 1u,
            ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, hs_max_unique, 0, verify_argmax_va})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        prof_t_end = prof_mark(ib_post);
        prof_rec("lm_hs_red", ps_hs3, prof_t_end);
        prof_rec("lm_head_q6k+red", ps_lm0, prof_t_end);
    } else {
        const int32_t lm_tiles_4 = lm->amd_tiles(64);
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_lm_q6k_4, static_cast<uint32_t>(lm_tiles_4), verify_gy, 1u, 128u, 1u, 1u,
            LmHeadQ6kArgmaxArgs{
                out_w_buf->gpu_va, d_xf16->gpu_va, d_part_val->gpu_va, d_part_idx->gpu_va,
                verify_m, lm_v_amd, H, lm_tiles_4, out_mult})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        ib_post.emit_intra_chain_barrier();
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (lm_split_on) {
            if (!HsacoRegistry::emit_kernel(
                ib_post, arena, drv, *k_lm_red_pair, verify_mu, 1u, 1u, 256u, 1u, 1u,
                ReduceLmHeadArgmaxPairArgs{
                    d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles_4, 0,
                    verify_argmax_va, hetero_rt.amd_lm_val_va()})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        } else
#endif
        if (!HsacoRegistry::emit_kernel(
            ib_post, arena, drv, *k_lm_red, verify_mu, 1u, 1u, 256u, 1u, 1u,
            ReduceLmHeadArgmaxArgs{d_part_val->gpu_va, d_part_idx->gpu_va, lm_tiles_4, 0, verify_argmax_va})) { std::cerr << "[FAIL] KFD emit_kernel failed\n"; return 1; }
        ++v16_kernels;
        prof_t_end = prof_mark(ib_post);
        prof_rec("lm_head_q6k+red", ps_lm0, prof_t_end);
    }
    ib_post.finalize();
    }

    // Staged --prefill16 must commit the target even outside draft attention.
    const bool track_swa = serve_mode && row_prefill && (!dflash2_on || (tree_mode && !tree32_mode));
    const bool keep_swa = track_swa && !cold;
    pm4::StaticIB target_commit{};
    if (dflash2_on) {
        if (tree_mode && prefill16) {
            target_commit = commit.finalized_prefix();
            commit.emit_intra_chain_barrier();
        }
        const bool single_tap_lease=Df2DraftWorkspace::single_shot_eligible(
            cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_DF2_SINGLE_TAP_LEASE")),
            multi_req_mode,row_prefill,tree_mode,tree32_mode,linear_tree,cold,bench_v16);
        if (!df2_engine.build_ibs(reg, arena, attn_threads, df2_shortlist, prompt_ids,
                                  static_cast<uint32_t>(live_bound), tree_mode ? &commit : nullptr,
                                  profile_df2, tree32_mode, (keep_swa||single_tap_lease) ? d_btaps_f16->size : 0,
                                  static_cast<uint32_t>(swa_cap - swa_ar),
                                  row_prefill ? &*layer_buf : nullptr, max_prefill_m,
                                  /*zero_init_ib=*/false,hsaco_dir,single_tap_lease)) return 1;
        if (tree_mode) commit.finalize();
    }

    // Upstream v0.2.45 #11615: optional 2-slot host-RAM SWA tail checkpoints
    // carried in GTT (0 B VRAM) and moved by SDMA v6. Default OFF.
    SwaTailCheckpointState swa_ckpt_state{};
    SwaCheckpointConfig swa_ckpt_cfg{};
    KfdBuffer swa_ckpt_buf{};
    uint64_t swa_ckpt_slot_bytes = 0;
    uint32_t swa_ckpt_seq = 0;
    bool swa_ckpt_active = false;
    bool swa_ckpt_failed = false;
    // Glimmer port 35 (default OFF): one system-prefix ring checkpoint slot.
    SystemPrefixCheckpoint sys_prefix_ckpt{};
    KfdBuffer sys_prefix_buf{};
    uint64_t sys_prefix_slot_bytes = 0;
    bool sys_prefix_active = false;
    bool sys_prefix_failed = false;
    const LiveSwaReuse* swa_ckpt_live = nullptr;
    const bool coalesce_kv_dma = []{
        const char* v = std::getenv("STRATA_KFD_COALESCE_KV_DMA");
        return v && std::string_view(v)=="1";
    }();
    const uint64_t swa_ckpt_fence = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_ckpt_done);
    const auto draft_ckpt_ring = df2_engine.context_ring();
    const KfdBuffer& draft_ckpt_kv = df2_engine.context_kv();
    if (serve_mode && (enable_swa_checkpoint || enable_system_prefix)) {
        const bool draft_ok = !dflash2_on ||
            (draft_ckpt_ring.window > 0 && draft_ckpt_ring.capacity >= draft_ckpt_ring.window &&
             draft_ckpt_kv.size > 0 && draft_ckpt_kv.gpu_va != 0);
        if (!track_swa || swa_ar <= 0 || swa_cap <= 0 || swa_cap <= swa_ar ||
            swa_cap >= ctx_len || !draft_ok) {
            std::cerr << "[KFD SERVE] Ring checkpoints require row prefill/Tree16 with a wrapped SWA ring; disabled\n";
        } else {
            swa_ckpt_cfg.sw_win = swa_ar;
            swa_ckpt_cfg.ring_cap = swa_cap;
            swa_ckpt_cfg.row_bytes = static_cast<uint32_t>(GlimmerConfig::kKvDim * sizeof(uint16_t));
            if (dflash2_on) {
                swa_ckpt_cfg.has_draft = true;
                swa_ckpt_cfg.draft_win = draft_ckpt_ring.window;
                swa_ckpt_cfg.draft_cap = draft_ckpt_ring.capacity;
                swa_ckpt_cfg.draft_row_bytes = static_cast<uint32_t>(
                    DFlash2Config::kNumKvHeads * DFlash2Config::kHeadDim * sizeof(uint16_t));
            }
            const uint64_t raw_slot = swa_checkpoint_slot_bytes(swa_ckpt_cfg);
            const uint64_t aligned_slot = (raw_slot + 4095ull) & ~4095ull;
            if (!raw_slot || aligned_slot < raw_slot ||
                aligned_slot > (512ull << 20)) {
                std::cerr << "[KFD SERVE] Ring checkpoint slot size unsupported; disabled\n";
            } else {
                if (enable_swa_checkpoint) {
                    auto buf = drv.alloc_buffer(MemoryDomain::GttCoherent, aligned_slot * 2ull, false);
                    if (!buf) {
                        std::cerr << "[KFD SERVE] No GTT for SWA checkpoints, disabling\n";
                    } else {
                        swa_ckpt_buf = *buf;
                        swa_ckpt_slot_bytes = aligned_slot;
                        swa_ckpt_active = true;
                        std::cout << "[KFD SERVE] SWA tail checkpoints: slots=2, slot="
                                  << (aligned_slot >> 20) << " MiB GTT, target_rows="
                                  << std::min(swa_cap, swa_ar + 1024)
                                  << (swa_ckpt_cfg.has_draft
                                          ? (", draft_rows=" + std::to_string(draft_ckpt_ring.window))
                                          : std::string{})
                                  << "\n";
                    }
                }
                if (enable_system_prefix) {
                    if (cold) {
                        std::cerr << "[KFD SERVE] System-prefix checkpoints require uncompressed FP16 KV; disabled\n";
                    } else {
                        auto buf = drv.alloc_buffer(MemoryDomain::GttCoherent, aligned_slot, false);
                        if (!buf) {
                            std::cerr << "[KFD SERVE] No GTT for system-prefix checkpoint, disabling\n";
                        } else {
                            sys_prefix_buf = *buf;
                            sys_prefix_slot_bytes = aligned_slot;
                            sys_prefix_active = true;
                            std::cout << "[KFD SERVE] System-prefix ring checkpoint: slot="
                                      << (aligned_slot >> 20) << " MiB GTT, min_tokens="
                                      << SystemPrefixCheckpoint::kMinPrefixTokens
                                      << (swa_ckpt_cfg.has_draft
                                              ? (", draft_rows=" + std::to_string(draft_ckpt_ring.window))
                                              : std::string{})
                                      << "\n";
                        }
                    }
                }
            }
        }
    }

    const auto verify_args = arena.finish_static({&ib_pre, &ib_post});
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if(ib_v16_pre->host_ptr)(void)*reinterpret_cast<const volatile uint32_t*>(ib_v16_pre->host_ptr);
    if(ib_v16_post->host_ptr)(void)*reinterpret_cast<const volatile uint32_t*>(ib_v16_post->host_ptr);
    if(lazy_verify_resources&&!verify_resources.build_verify&&ib_repack->gpu_va&&!drv.free_buffer(*ib_repack))return 1;
    if(lazy_verify_resources)std::cout<<"[KFD LIVE VERIFY] active="<<verify_resources.build_verify
        <<" taps="<<verify_resources.capture_taps<<" split_k="<<verify_resources.split_k
        <<" pre_bytes="<<verify_resources.pre_bytes<<" post_bytes="<<verify_resources.post_bytes<<"\n";
    if (vram_kernargs) {
        std::cout << "[KFD] Static kernargs in VRAM: decode+prefill=" << prompt_args.placed
                  << "/" << prompt_args.eligible << " verify+draft=" << verify_args.placed
                  << "/" << verify_args.eligible << " bytes=" << prompt_args.bytes + verify_args.bytes << "\n";
    } else {
        std::cout<<"[KFD] Static kernargs in GTT (arena used="<<arena.bytes_used()<<" bytes)\n";
    }
    if (tree_mode) std::cout << "[KFD] Target KV commit dispatches=" << (batch_commit ? 1u : L) << "\n";
    auto t_ready = std::chrono::steady_clock::now();
    finish_memory_phase("ib_and_draft");
    std::cout << "[KFD NATIVE] 0 HIP / 0 ROCr | load+repack+IB="
              << std::chrono::duration<double>(t_ready - t_start).count() << "s"
              << " | weights=" << (static_cast<double>(total_weight_bytes) / (1024.0 * 1024.0)) << " MiB"
              << " | kv=" << (static_cast<double>(total_kv_bytes) / (1024.0 * 1024.0)) << " MiB"
              << " | StaticIB: " << total_kernels << " kernels, " << ib.size_dw << " DW (1 doorbell)\n";

    std::cout << "  StaticIB M=16 Verify: " << v16_kernels << " kernels (pre=" << ib_pre.size_dw
              << " DW, post=" << ib_post.size_dw << " DW)\n";

    auto publish_tree = [&](const df2_tree::TreeSpec16& tree) {
        for (unsigned i = 0; i < 16; ++i) {
            slot->btoks[i] = tree.tokens[i];
            slot->depth[i] = tree.depth[i];
            slot->masks[i] = tree.ancestor_mask[i];
        }
    };
    auto publish_tree32 = [&](const AdaptiveTreeSpec32& tree) {
        tree32_slot->num_nodes = tree.num_nodes;
        tree32_slot->max_depth = static_cast<uint8_t>(tree.max_depth);
        tree32_slot->max_width = tree.max_width_at_depth;
        for (uint32_t i = 0u; i < 32u; ++i) {
            tree32_slot->btoks[i]          = (i < tree.num_nodes) ? tree.tokens[i] : 0;
            tree32_slot->depth[i]          = (i < tree.num_nodes) ? static_cast<int32_t>(tree.depth[i]) : 0;
            tree32_slot->masks[i]          = (i < tree.num_nodes) ? tree.ancestor_mask[i] : 0u;
            tree32_slot->parent[i]         = (i < tree.num_nodes) ? tree.parent[i] : 0u;
            tree32_slot->is_copy_branch[i] = (i < tree.num_nodes) ? tree.is_copy_branch[i] : 0u;
        }
    };

    uint32_t step_seq = slot->seq_verify_done;
    // Compressed stores advance at most 64 rows. Queue the one possible
    // eviction before the store on the same MEC. All three store streams
    // start with a CS partial flush and cache invalidation, so the recent
    // ring cannot be overwritten while eviction still reads it. The store
    // fence also protects the patched arguments until the next step.
    auto prepare_store = [&](uint32_t end, const pm4::StaticIB*& prefix) {
        if (!cold) return true;
        const auto needed = KvLayout::blocks_for(end);
        if (needed <= kv2b_cold_blocks) return true;
        if (needed > KvLayout::blocks_for(cold_layout_ctx) || needed != kv2b_cold_blocks + 1u) return false;
        if (batch_block) {
            *batch_block = kv2b_cold_blocks;
        } else {
            constexpr auto kGrp = KvLayout::Config::kGroupSize;
            constexpr auto kRecent = KvLayout::Config::kRecentTokens;
            const uint32_t read_head = (kv2b_cold_blocks * kGrp) & (kRecent - 1u);
            for (auto& ep : kv2b_evict_patches) {
                *ep.recent_read_head = read_head;
                *ep.cold_block_idx   = kv2b_cold_blocks;
            }
        }
        prefix = &ib_kv2b_evict;
        return true;
    };
    auto submit_store = [&](const pm4::StaticIB* prefix, const pm4::StaticIB& stream,
                            uint64_t done, uint32_t seq, std::span<const pm4::IbRange> skips = {},
                            std::span<const pm4::IbRange>* actual_skips = nullptr) {
        const bool flush_gl2 = step_exit_gl2_flush || bench_v16;
        if (actual_skips) *actual_skips={};
        if (skips.empty() || !cq_ring.submit_skipping(stream, skips, done, seq, prefix, flush_gl2)) {
            if (!prefix) {
                return cq_ring.submit_ib_step(stream,done,seq,false,0u,flush_gl2);
            }
            if (!cq_ring.submit_skipping(stream, {}, done, seq, prefix, flush_gl2)) return false;
        } else if (actual_skips) {
            *actual_skips=skips;
        }
        if (prefix) ++kv2b_cold_blocks;
        return true;
    };
    auto hetero_arm = [&](hetero::HeteroStepMode mode, int32_t M, uint32_t n_layers,
                          int32_t lm_rows = 0, int32_t lm_row_offset = 0,
                          int32_t causal_rows = 0) {
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (hetero_on && !hetero_rt.arm_step(mode, M, n_layers, lm_rows, lm_row_offset, causal_rows)) {
            std::cerr << "[FAIL] Cannot arm 2-GPU relay. Check the previous step and batch size.\n";
            return false;
        }
#else
        (void)mode; (void)M; (void)n_layers; (void)lm_rows; (void)lm_row_offset; (void)causal_rows;
#endif
        return true;
    };
    auto hetero_wait = [&](PublishedIds result) -> bool {
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (hetero_on) {
            if (!hetero_rt.wait_step_done()) return false;
            if (lm_split_on && result.ids) {
                if (!hetero_rt.merge_lm_argmax_checked(result.ids,result.rows,result.first,result.count)) return false;
            }
        }
#endif
        if(result.ids && !result.valid(V)) {
            std::cerr<<"[FAIL] Unpublished or out-of-vocabulary projection result\n";
            return false;
        }
        return true;
    };
    const hetero::HeteroStepMode verify_hetero_mode =
        hetero_plan.verify_fp16_d2h ? hetero::HeteroStepMode::I8_F16 : hetero::HeteroStepMode::I8_F32;

    // Count only completed full scalar FFN streams: prefix-only calls end
    // before final-layer FFN, and verify/prefill have other kernel recipes.
    uint64_t completed_m1_ffn_steps=0;
    auto run_step = [&](int32_t token_id, int32_t pos, bool logits = true, bool need_taps = true) -> int32_t {
        const pm4::StaticIB* eviction = nullptr;
        if (!prepare_store(pos + 1, eviction)) return -1;
        slot->token_id = token_id;
        slot->pos      = pos;
        const PublishedIds result=logits?PublishedIds{slot->argmax,1,0,1}:PublishedIds{};
        if(logits&&!result.arm())return -1;
        std::atomic_thread_fence(std::memory_order_release);
        const uint32_t target = ++step_seq;
        if (!hetero_arm(hetero::HeteroStepMode::I8_F32, 1, logits ? L : (L - 1u), logits ? 1 : 0, 0)) return -1;
        const std::span<const pm4::IbRange> skips=all_tap_widths && dflash2_on && !need_taps ?
            std::span<const pm4::IbRange>(prompt_taps[prompt_ib_slot(1)]) : std::span<const pm4::IbRange>{};
        if (!submit_store(eviction, logits ? ib : kv1, fence_va, target,skips)) return -1;
        if (!spin_wait_gtt_seq(&slot->seq_verify_done, target, 500'000'000u) ||
            !hetero_wait(result)) {
            std::cerr << "[FAIL] Step timeout at pos=" << pos << "\n";
            return -1;
        }
        if(logits)++completed_m1_ffn_steps;
        return logits ? slot->argmax[0] : 0;
    };

    // Replaying BOS overwrites slot zero and requires no prior KV. A matching
    // argmax alone can hide races that perturb every residual element.
    if (bench_v16) {
        const int32_t first = run_step(prompt_ids.front(), 0);
        if (first < 0) return 1;
        std::vector<float> residual(H);
        const size_t bytes = residual.size() * sizeof(float);
        std::memcpy(residual.data(), d_x->host_ptr, bytes);
        for (int r = 0; r < 3; ++r) {
            if (run_step(prompt_ids.front(), 0) != first ||
                std::memcmp(residual.data(), d_x->host_ptr, bytes) != 0) {
                std::cerr << "[FAIL] M=1 BOS replay changed argmax or residual\n";
                return 1;
            }
        }
        std::cout << "  [REPLAY] M=1 BOS residual and argmax stable (3/3)\n";
    }

    KfdBuffer dump_logits_buf{}, dump_ib_buf{};
    KernargArena dump_arena{};
    std::vector<float> dumped_logits;
    int32_t dumped_rows = 0;
    if (!dump_logits_path.empty()) {
        auto dl = drv.alloc_buffer(MemoryDomain::GttCoherent, 16ull * static_cast<uint64_t>(V) * sizeof(float),
                                   true, abi::kGpuPageSize, false, zero_init);
        auto di = drv.alloc_buffer(MemoryDomain::GttCoherent, 4096ull, true, abi::kGpuPageSize, true, zero_init);
        if (!dl || !di || !dump_arena.init(drv, 4096ull, MemoryDomain::GttCoherent, /*zero_init=*/false)) {
            std::cerr << "[FAIL] --dump-logits GTT buffer init failed\n";
            return 1;
        }
        dump_logits_buf = *dl;
        dump_ib_buf     = *di;
    }
    auto dump_logits_rows = [&](uint64_t x_f16_va, int32_t m_rows) -> bool {
        if (dump_logits_path.empty() || m_rows < 1 || m_rows > 16) return true;
        dump_arena.reset();
        pm4::StaticIB dib{static_cast<uint32_t*>(dump_ib_buf.host_ptr), dump_ib_buf.gpu_va, 0u, 1024u};
        dib.emit_intra_chain_barrier();
        if (!HsacoRegistry::emit_kernel(
            dib, dump_arena, drv, *k_wmma_q6k, static_cast<uint32_t>((V + 63) / 64),
            static_cast<uint32_t>((m_rows + 15) / 16), 1u, 128u, 1u, 1u,
            GemmWmmaTile16Args{out_w_buf->gpu_va, x_f16_va, dump_logits_buf.gpu_va, m_rows, V, H})) {
            std::cerr << "[FAIL] --dump-logits emit_kernel failed\n";
            return false;
        }
        dib.finalize();
        const uint32_t dseq = ++step_seq;
        if(!cq_ring.submit_ib_step(dib, fence_va, dseq, /*flush_gl2=*/true))return false;
        if (!spin_wait_gtt_seq(&slot->seq_verify_done, dseq, 500'000'000u)) {
            std::cerr << "[FAIL] --dump-logits timeout\n";
            return false;
        }
        const auto* src = static_cast<const float*>(dump_logits_buf.host_ptr);
        const size_t n_elems = static_cast<size_t>(m_rows) * static_cast<size_t>(V);
        const size_t old_sz = dumped_logits.size();
        dumped_logits.resize(old_sz + n_elems);
        for (size_t i = 0; i < n_elems; ++i) dumped_logits[old_sz + i] = src[i] * out_mult;
        dumped_rows += m_rows;
        return true;
    };

    uint32_t tap_seq = slot->seq_tap_done;

    // Best-effort capture at prompt end, before decode can overwrite the SWA
    // and draft rings (#11615). Returns false only after a device/queue
    // timeout, which must retire the request rather than run on unknown KV.
    auto save_swa_checkpoint_at_prompt = [&](size_t prompt_n, size_t reuse_len,
                                             size_t prefill_write_end,
                                             size_t draft_write_end) -> bool {
        if (!swa_ckpt_active || swa_ckpt_live == nullptr) return true;
        if (prompt_n > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return true;
        const int32_t anchor = static_cast<int32_t>(prompt_n);
        if (anchor < swa_ar || swa_ar <= 0 || swa_cap <= 0 || swa_cap >= ctx_len) return true;
        const bool fresh = reuse_len == 0u;
        if (fresh) swa_ckpt_state.clear();
        const int ckpt_slot = swa_ckpt_state.choose_save_slot(fresh, anchor, swa_ar);
        if (ckpt_slot < 0) return true;
        const int32_t int_max = std::numeric_limits<int32_t>::max();
        const auto clamp_i32 = [int_max](size_t v) -> int32_t {
            return static_cast<int32_t>(std::min<size_t>(v, static_cast<size_t>(int_max)));
        };
        const size_t target_live = std::max(fresh ? 0u : swa_ckpt_live->target_first,
            LiveSwaReuse::first(prefill_write_end, static_cast<size_t>(swa_cap)));
        const int32_t target_oldest = swa_checkpoint_oldest(
            anchor, swa_ar, swa_cap, clamp_i32(target_live));
        if (target_oldest >= anchor) {
            swa_ckpt_state.clear_slot(ckpt_slot);
            return true;
        }
        std::optional<int32_t> draft_oldest;
        if (swa_ckpt_cfg.has_draft) {
            const size_t draft_live = std::max({fresh ? 0u : swa_ckpt_live->draft_first,
                LiveSwaReuse::first(prompt_n, static_cast<size_t>(swa_ckpt_cfg.draft_win)),
                LiveSwaReuse::first(std::max(prompt_n, draft_write_end),
                                    static_cast<size_t>(swa_ckpt_cfg.draft_cap))});
            const int32_t d_old = swa_checkpoint_oldest(anchor, swa_ckpt_cfg.draft_win,
                swa_ckpt_cfg.draft_cap, clamp_i32(draft_live));
            if (d_old < anchor) draft_oldest = d_old;
        }
        const uint64_t slot_host = swa_ckpt_buf.gpu_va +
            (ckpt_slot == 0 ? 0ull : swa_ckpt_slot_bytes);
        const auto plan = SwaCheckpointPlan::save_plan(
            layers, swa_ckpt_cfg, anchor, target_oldest, draft_oldest,
            slot_host, swa_ckpt_slot_bytes, draft_ckpt_kv.gpu_va);
        if (!plan) {
            swa_ckpt_state.clear_slot(ckpt_slot);
            return true;
        }
        const uint32_t seq = ++swa_ckpt_seq;
        const auto commands = plan->packets(swa_ckpt_fence, seq, /*restore=*/false,coalesce_kv_dma);
        if (!commands) {
            swa_ckpt_state.clear_slot(ckpt_slot);
            return true;
        }
        if (!cq_ring.submit_release(fence_va,++step_seq)||!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u)) {
            std::cerr << "[FAIL] SWA checkpoint drain timeout, disabling\n";
            swa_ckpt_active = false;
            swa_ckpt_failed = true;
            swa_ckpt_state.clear();
            return false;
        }
        if (!sdma_ring.submit_dwords(commands->words.data(),commands->count)||!spin_wait_gtt_seq(&slot->seq_ckpt_done, seq, 500'000'000u)) {
            // The copy only writes this slot's GTT buffer, never live KV.
            std::cerr << "[WARN] SWA checkpoint save timeout, disabling\n";
            swa_ckpt_active = false;
            swa_ckpt_state.clear();
            return true;
        }
        swa_ckpt_state.arm_slot(ckpt_slot, fresh, SwaCheckpointRange{anchor, target_oldest},
            draft_oldest ? std::optional<SwaCheckpointRange>{
                               SwaCheckpointRange{anchor, *draft_oldest}}
                         : std::nullopt);
        return true;
    };

    // Restore the selected slot into live VRAM. Caller stops serving on false
    // because a timed-out write may have left part of the ring rewritten.
    auto apply_swa_checkpoint_restore = [&](const SwaCheckpointRestore& r) -> bool {
        if (!swa_ckpt_active || !r.hit || r.slot < 0 || r.slot > 1) return false;
        const auto& ckpt = swa_ckpt_state.slots[static_cast<size_t>(r.slot)];
        const uint64_t slot_host = swa_ckpt_buf.gpu_va +
            (r.slot == 0 ? 0ull : swa_ckpt_slot_bytes);
        const auto plan = SwaCheckpointPlan::restore_plan(
            layers, swa_ckpt_cfg, ckpt, r.target_earliest, r.target_rows,
            r.draft_earliest, r.draft_rows, slot_host, swa_ckpt_slot_bytes,
            draft_ckpt_kv.gpu_va);
        if (!plan) return false;
        if (!plan->count) return true;
        const uint32_t seq = ++swa_ckpt_seq;
        const auto commands = plan->packets(swa_ckpt_fence, seq, /*restore=*/true,coalesce_kv_dma);
        if (!commands) return false;
        // Drain dirty cache lines from the previous turn before SDMA writes
        // either SWA ring, matching the chat-parking restore path.
        if (!cq_ring.submit_release(fence_va,++step_seq)||!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u)) return false;
        return sdma_ring.submit_dwords(commands->words.data(),commands->count)&&spin_wait_gtt_seq(&slot->seq_ckpt_done, seq, 500'000'000u);
    };

    // Port 35: capture the target/draft ring tails at the first system-message
    // boundary so a later request with the same system prefix and a different
    // question can restore them instead of re-prefilling the system prompt.
    auto save_system_prefix_checkpoint = [&](size_t anchor_sz, size_t reuse_len,
                                             size_t prefill_write_end, size_t draft_write_end,
                                             std::span<const int32_t> prefix) -> bool {
        if (!sys_prefix_active || swa_ckpt_live == nullptr) return true;
        constexpr int32_t int_max = std::numeric_limits<int32_t>::max();
        const auto clamp_i32 = [int_max](size_t v) -> int32_t {
            return static_cast<int32_t>(std::min<size_t>(v, static_cast<size_t>(int_max)));
        };
        if (anchor_sz < SystemPrefixCheckpoint::kMinPrefixTokens ||
            anchor_sz > static_cast<size_t>(int_max) ||
            prefix.size() != anchor_sz || swa_ckpt_cfg.sw_win <= 0 ||
            swa_ckpt_cfg.ring_cap <= 0 || swa_ckpt_cfg.ring_cap >= ctx_len) {
            sys_prefix_ckpt.clear();
            return true;
        }
        const int32_t anchor = static_cast<int32_t>(anchor_sz);
        const bool fresh = reuse_len == 0u;
        const size_t target_live = std::max(fresh ? 0u : swa_ckpt_live->target_first,
            LiveSwaReuse::first(prefill_write_end, static_cast<size_t>(swa_ckpt_cfg.ring_cap)));
        const int32_t target_oldest = swa_checkpoint_oldest(
            anchor, swa_ckpt_cfg.sw_win, swa_ckpt_cfg.ring_cap, clamp_i32(target_live));
        if (target_oldest >= anchor) {
            sys_prefix_ckpt.clear();
            return true;
        }
        std::optional<int32_t> draft_oldest;
        if (swa_ckpt_cfg.has_draft) {
            const size_t draft_live = std::max({fresh ? 0u : swa_ckpt_live->draft_first,
                LiveSwaReuse::first(anchor_sz, static_cast<size_t>(swa_ckpt_cfg.draft_win)),
                LiveSwaReuse::first(std::max(anchor_sz, draft_write_end),
                                    static_cast<size_t>(swa_ckpt_cfg.draft_cap))});
            const int32_t d_old = swa_checkpoint_oldest(anchor, swa_ckpt_cfg.draft_win,
                swa_ckpt_cfg.draft_cap, clamp_i32(draft_live));
            if (d_old < anchor) draft_oldest = d_old;
        }
        const auto plan = SwaCheckpointPlan::save_plan(
            layers, swa_ckpt_cfg, anchor, target_oldest, draft_oldest,
            sys_prefix_buf.gpu_va, sys_prefix_slot_bytes, draft_ckpt_kv.gpu_va);
        if (!plan) {
            sys_prefix_ckpt.clear();
            return true;
        }
        const uint32_t seq = ++swa_ckpt_seq;
        const auto commands = plan->packets(swa_ckpt_fence, seq, /*restore=*/false,coalesce_kv_dma);
        if (!commands) {
            sys_prefix_ckpt.clear();
            return true;
        }
        if (!cq_ring.submit_release(fence_va,++step_seq)||!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u)) {
            std::cerr << "[FAIL] System-prefix checkpoint drain timeout, disabling\n";
            sys_prefix_active = false;
            sys_prefix_failed = true;
            sys_prefix_ckpt.clear();
            return false;
        }
        if (!sdma_ring.submit_dwords(commands->words.data(),commands->count)||!spin_wait_gtt_seq(&slot->seq_ckpt_done, seq, 500'000'000u)) {
            // The copy only writes the dedicated GTT slot, never live KV.
            std::cerr << "[WARN] System-prefix checkpoint save timeout, disabling\n";
            sys_prefix_active = false;
            sys_prefix_ckpt.clear();
            return true;
        }
        sys_prefix_ckpt.arm(prefix, SwaCheckpointRange{anchor, target_oldest},
            draft_oldest ? std::optional<SwaCheckpointRange>{
                               SwaCheckpointRange{anchor, *draft_oldest}}
                         : std::nullopt);
        std::cout << "[KFD SERVE] system-prefix checkpoint saved tokens=" << anchor_sz << "\n"
                  << std::flush;
        return true;
    };

    auto apply_system_prefix_restore = [&](const SwaCheckpointRestore& r) -> bool {
        if (!sys_prefix_active || !r.hit || r.slot != -1) return false;
        const auto plan = SwaCheckpointPlan::restore_plan(
            layers, swa_ckpt_cfg, sys_prefix_ckpt.slot,
            r.target_earliest, r.target_rows,
            r.draft_earliest, r.draft_rows, sys_prefix_buf.gpu_va,
            sys_prefix_slot_bytes, draft_ckpt_kv.gpu_va);
        if (!plan) return false;
        if (!plan->count) return true;
        const uint32_t seq = ++swa_ckpt_seq;
        const auto commands = plan->packets(swa_ckpt_fence, seq, /*restore=*/true,coalesce_kv_dma);
        if (!commands) return false;
        if (!cq_ring.submit_release(fence_va,++step_seq)||!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u)) return false;
        return sdma_ring.submit_dwords(commands->words.data(),commands->count)&&spin_wait_gtt_seq(&slot->seq_ckpt_done, seq, 500'000'000u);
    };

    const char* trace_ids_env = std::getenv("STRATA_BENCH_GENERATED_IDS");
    const bool bench_ids = trace_ids_env && std::string_view(trace_ids_env) == "1";
    const char* trace_rounds_env = std::getenv("STRATA_BENCH_ROUND_BINS");
    const bool bench_rounds = trace_rounds_env && std::string_view(trace_rounds_env) == "1";
    struct GenerationOutput {
        bench::RoundTrace trace;

        std::vector<int32_t> gen_ids;
        size_t committed_gen_n{}; // prefix of gen_ids actually written into KV
        int32_t verify_start_pos{0};
        int32_t last_pf_rows{1};
        size_t prefill_store_end{};
        int blocks{0};
        int rounds{0};
        double pre_ms{0.0};
        double dec_ms{0.0};
        double avg_accept{0.0};
        bool stopped_eos{false};
        bool cancelled{false};
        bool ok{false};
    };

    std::optional<OnlineSuffixIndex> draft_history;
    auto run_generation = [&](const std::vector<int32_t>& req_prompt_ids,
                              int32_t req_max_tokens,
                              bool req_chat,
                              size_t reuse_len,
                              bool verbose_cli,
                              const std::function<bool(std::string_view)>& on_delta,
                              const std::function<bool(size_t, size_t, size_t, size_t)>& on_prompt_end,
                              bool restore_active = false,
                              const std::function<bool(size_t, size_t, size_t, size_t,
                                                       std::span<const int32_t>)>& on_prefix_end = {},
                              size_t prefix_boundary = 0) -> GenerationOutput {
        GenerationOutput out{};
        const int prompt_n = static_cast<int>(req_prompt_ids.size());
        if (prompt_n <= 0 || static_cast<int>(reuse_len) >= prompt_n) {
            std::cerr << "[FAIL] Invalid prompt_n=" << prompt_n << " / reuse_len=" << reuse_len << "\n";
            return out;
        }
        if (cold && reuse_len == 0u) {
            kv2b_cold_blocks = 0u;
        }

        finish_memory_phase("before_request");
#ifdef STRATA_KFD_HAS_CUDA_SM86
        const bool trace_relay=hetero_on&&std::getenv("STRATA_KFD_RELAY_PHASES")&&
            std::string_view(std::getenv("STRATA_KFD_RELAY_PHASES"))=="1";
        auto relay_mark=trace_relay?hetero_rt.completed_payload():hetero::RelayPhaseBytes{};
        auto finish_relay_phase=[&](const char* phase){
            if(!trace_relay)return;
            const auto now=hetero_rt.completed_payload(),d=now.since(relay_mark);relay_mark=now;
            std::cerr<<"[KFD RELAY PHASE] phase="<<phase<<" jobs="<<d.jobs
                     <<" ffn_nv_h2d="<<d.ffn_h2d(H)<<" ffn_nv_d2h="<<d.ffn_d2h()
                     <<" lm_nv_h2d="<<d.lm_h2d(H)<<" lm_nv_d2h="<<d.lm_d2h()
                     <<" scope=completed_logical_bytes\n";
        };
#endif
        const auto tp0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        int32_t pos = static_cast<int32_t>(reuse_len);
        int32_t last_pf_rows = 1;
        int blocks = 0;
        size_t prefill_write_end = reuse_len;
        size_t draft_write_end = 0u;
        // Servers must populate the ring even for a single output token,
        // since the next request can append to this prompt.
        const bool need_draft_context = dflash2_on && (serve_mode || req_max_tokens > 1);
        bool prefix_captured = false;
        while (pos < prompt_n) {
            const int remaining = prompt_n - pos;
            const int room = tail_room(pos,glob_fp16_cap,{swa_ar,swa_cap},max_prefill_m,wrap_tail);
            const bool hot_pf128_ok = hot_pf128_eligible(HotPf128Gate{
                .opt_in = enable_pf128_hot,
                .cold = cold,
                .row_prefill = row_prefill,
                .has_wmma_pf_kernels = has_wmma_pf_kernels,
                .restore_active = restore_active,
                .max_prefill_m = max_prefill_m,
                .pos = pos,
                .remaining = remaining,
                .cold_blocks = kv2b_cold_blocks,
                .hot_capacity = glob_fp16_cap,
                .swa_capacity = swa_cap,
            });
            const int select_width =
                cold ? cold_prefill_select_width(max_prefill_m, hot_pf128_ok) : max_prefill_m;
            int rows = row_prefill ? select_pf64_prefill_rows(remaining, (cold ? ctx_len : glob_fp16_cap) - pos, select_width, tree_mode, enable_pf384) :
                       prefill16 ? prefill_rows(remaining, pos, swa_ar, tree_mode) : 1;
            if (rows > 1 && row_prefill && cold) {
                const int tile_chk = pf64_tile_width(rows, max_prefill_m, enable_pf384);
                if (KvLayout::blocks_for(pos + tile_chk) != KvLayout::blocks_for(pos + rows)) {
                    rows = 1; // Unaligned cold prefix reuse tail -> fall back safely to scalar step
                }
            }
            if (combine_tail && remaining > 32 && remaining <= max_prefill_m && remaining <= room) {
                rows = wmma_tail ? single_wmma_tail(remaining, room, max_prefill_m, enable_pf384)
                                 : dual_prefill_tail(remaining, room, max_prefill_m, enable_pf384).live;
            }
            if (prefix_boundary > 0u && prefix_boundary < static_cast<size_t>(prompt_n) &&
                static_cast<size_t>(pos) < prefix_boundary &&
                static_cast<size_t>(pos) + static_cast<size_t>(rows) > prefix_boundary) {
                rows = row_prefill
                    ? boundary_prefill_rows(static_cast<int32_t>(prefix_boundary) -
                                                pos, max_prefill_m, tree_mode, enable_pf384)
                    : 1;
            }
            const bool last = pos + rows == prompt_n;
            const int32_t projection_prompt_end = (prefix_boundary > 0u &&
                !prefix_captured && static_cast<size_t>(pos) < prefix_boundary)
                ? static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(prompt_n), prefix_boundary))
                : prompt_n;
            const int first_draft = need_draft_context
                ? Df2ContextProjection::first_prefill_offset(pos, rows, projection_prompt_end) : rows;
            const bool project = first_draft < rows;
            if (rows == 1) {
                next_tok = run_step(req_prompt_ids[static_cast<size_t>(pos)], pos, last, project);
                if (next_tok < 0 || (project && !df2_engine.commit_ctx1(pos))) {
                    std::cerr << "[FAIL] Prefill step at pos=" << pos << "\n";
                    return out;
                }
                prefill_write_end = std::max(prefill_write_end, static_cast<size_t>(pos) + 1u);
                if (project) draft_write_end = std::max(draft_write_end, static_cast<size_t>(pos) + 1u);
            } else if (row_prefill) {
                // Only live rows enter draft history. Unused target slots are
                // outside the causal prefix and are overwritten before use.
                const int tile = pf64_tile_width(rows, max_prefill_m, enable_pf384);
                out.prefill_store_end = static_cast<size_t>(pos) + tile;
                prefill_write_end = std::max(prefill_write_end, out.prefill_store_end);
                const pm4::StaticIB* eviction = nullptr;
                if (cold && KvLayout::blocks_for(pos + tile) != KvLayout::blocks_for(pos + rows)) return out;
                if (!prepare_store(pos + tile, eviction)) return out;
                if (tile <= 16) {
                    for (int i = 0; i < 16; ++i) {
                        const int32_t id=i<rows?req_prompt_ids[static_cast<size_t>(pos+i)]:0;
                        slot->btoks[i]=id;
                        slot->prompt_states[i]={id,pos+i};
                        if(project) slot->accepted[i]=i;
                    }
                } else {
                    std::copy_n(req_prompt_ids.data()+pos,rows,pf_btoks_host);
                    std::fill_n(pf_btoks_host+rows,tile-rows,0);
                }
                // Restore the address for full tiles too. The same stream
                // may have served a shorter final tile in a previous turn.
                const auto lm_plan=terminal_prefill_lm(tile,rows,compact_short_lm,combine_tail&&tile>=64);
                const PublishedIds result=last?PublishedIds{tile<=16?slot->argmax:slot->pf64_argmax,
                    lm_plan.rows,lm_plan.result_row,1}:PublishedIds{};
                if(last&&!result.arm())return out;
                if(last && ((compact_short_lm && tile<=16) || (combine_tail && tile>=64))) {
                    const uint64_t addr=d_xf16->gpu_va+uint64_t(lm_plan.input_first)*H*sizeof(uint16_t);
                    std::memcpy(lm_input[prompt_ib_slot(tile)],&addr,sizeof(addr));
                }
                slot->accepted_len = rows;
                slot->pos = pos;
                std::atomic_thread_fence(std::memory_order_release);
                const bool hot_tile64 =
                    split_hot && tile == 64 && pos + tile <= glob_fp16_cap;
                const auto ib_slot=prompt_ib_slot(tile,hot_tile64);
                const auto& stream=*(last?prompt_full:prompt_kv)[ib_slot];
                const auto t_tile0 = profile_pf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const bool tile_uses_wmma_pf = (tile >= 64 && has_wmma_pf_kernels);
                const auto pf_hetero_mode = tile_uses_wmma_pf ? verify_hetero_mode : hetero::HeteroStepMode::I8_F32;
                const int32_t pf_lm_rows = !last ? 0 : lm_plan.rows;
                const int32_t pf_lm_off  = !last ? 0 : lm_plan.input_first;
                // The combined final causal tile uses only its live-prefix
                // outputs. Keep all AMD rows and accepted draft/history rows;
                // the relay may omit whole, unchanged CUDA suffix chunks.
                const int32_t relay_live = (hetero_trim_causal_tail && last && tile_uses_wmma_pf &&
                    combine_tail && !tree32_mode && rows<tile) ? rows : 0;
                if (!hetero_arm(pf_hetero_mode, tile, last ? L : (L - 1u), pf_lm_rows, pf_lm_off, relay_live)) return out;
                ++tap_seq;
                std::span<const pm4::IbRange> skips;
                const bool full_tile =
                    tile == max_prefill_m || (hot_pf128_mode && tile == 64);
                if (dflash2_on && !project && (full_tile || all_tap_widths)) {
                    skips = prompt_taps[ib_slot];
                }
                std::span<const pm4::IbRange> actual_skips;
                if (!submit_store(eviction, stream, tap_fva, tap_seq, skips,
                                  pf_receipt_on ? &actual_skips : nullptr)) return out;
                const auto ctx = (project && tile <= 16) ? df2_engine.launch_prefill_rows_async(tap_seq, pos, 0) : 0u;
                if (!spin_wait_gtt_seq(&slot->seq_tap_done, tap_seq, 500'000'000u) ||
                    !hetero_wait(result) ||
                    (project && tile <= 16 && !df2_engine.wait_ctx_done(ctx))) {
                    std::cerr << "[FAIL] Row prefill timeout at pos=" << pos << "\n";
                    return out;
                }
                if (pf_receipt_on) {
                    // At most five actual exclusions. A failed skip submission
                    // fell back to the full IB, with actual_skips empty.
                    std::array<PrefillSelectionReceipt::Range,kTapLayers.size()> gaps{};
                    for (size_t j=0;j<actual_skips.size();++j)
                        gaps[j]={actual_skips[j].begin,actual_skips[j].end};
                    pf_receipt.complete(stream.gpu_va,stream.size_dw,
                                         std::span(gaps.data(),actual_skips.size()));
                }
                if (project && tile <= 16) {
                    draft_write_end = std::max(draft_write_end, static_cast<size_t>(pos) + 16u);
                }
                if (profile_pf && !pf_prof_printed && tile == max_prefill_m && pf_prof_ts_host && !pf_prof_spans.empty()) {
                    const double tile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tile0).count();
                    uint64_t t_first = pf_prof_ts_host[pf_prof_t_start];
                    uint64_t t_last = 0ull;
                    for (const auto& sp : pf_prof_spans) {
                        if (pf_prof_ts_host[sp.idx1] > t_last) t_last = pf_prof_ts_host[sp.idx1];
                    }
                    const uint64_t total_ticks = (t_last > t_first && t_first > 0ull) ? (t_last - t_first) : 0ull;
                    if (total_ticks > 0) {
                        const double ticks_per_ms = static_cast<double>(total_ticks) / tile_ms;
                        std::map<std::string, std::pair<uint64_t, int>> agg;
                        uint64_t sum_ticks = 0;
                        for (const auto& sp : pf_prof_spans) {
                            const uint64_t t0 = pf_prof_ts_host[sp.idx0];
                            const uint64_t t1 = pf_prof_ts_host[sp.idx1];
                            if (t0 == 0ull || t1 == 0ull || t1 < t0) continue;
                            const uint64_t dt = t1 - t0;
                            agg[sp.name].first += dt;
                            agg[sp.name].second += 1;
                            sum_ticks += dt;
                        }
                        std::vector<std::tuple<uint64_t, std::string, int>> prows;
                        for (const auto& [k, v] : agg) prows.emplace_back(v.first, k, v.second);
                        std::sort(prows.begin(), prows.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
                        std::cout << "  [PROFILE-PF" << tile << "] pos=" << pos << " | GPU clock=" << (ticks_per_ms / 1000.0)
                                  << " MHz | tile=" << tile_ms << " ms (" << (static_cast<double>(tile) * 1000.0 / tile_ms)
                                  << " tok/s, covered=" << (100.0 * static_cast<double>(sum_ticks) / static_cast<double>(total_ticks)) << "%)\n";
                        for (const auto& [ticks, name, cnt] : prows) {
                            const double ms = static_cast<double>(ticks) / ticks_per_ms;
                            const double pct = 100.0 * static_cast<double>(ticks) / static_cast<double>(total_ticks);
                            std::cout << "    " << name << " (x" << cnt << "): " << ms << " ms (" << pct << "%, " << (ms * 1000.0 / cnt) << " us/call)\n";
                        }
                        pf_prof_printed = true;
                    }
                }
                if (project && tile > 16) {
                    // The target tile has retired. Publish the identity path
                    // once and wait for ACE before advancing the shared slot.
                    if (tree_mode) {
                        for (int i = 0; i < 16; ++i) slot->accepted[i] = i;
                    }
                    for (int sub = first_draft; sub < rows;) {
                        const int batch = df2_engine.prefill_context_rows(rows - sub);
                        if (tree_mode && batch == 16) {
                            slot->accepted_len = std::min(16, rows - sub);
                            slot->pos = pos + sub;
                        }
                        const uint64_t tap_off = static_cast<uint64_t>(sub) * 5ull * static_cast<uint64_t>(H) * 2ull;
                        const auto sub_ctx = batch == 16
                            ? df2_engine.launch_prefill_rows_async(tap_seq, pos + sub, tap_off)
                            : df2_engine.launch_wide_context(tap_seq, pos + sub, tap_off, batch);
                        if (!df2_engine.wait_ctx_done(sub_ctx)) {
                            std::cerr << "[FAIL] Row prefill DF2 context timeout at pos=" << (pos + sub) << "\n";
                            return out;
                        }
                        draft_write_end = std::max(draft_write_end,
                            static_cast<size_t>(pos + sub) +
                            static_cast<size_t>(batch == 16 ? 16 : batch));
                        sub += batch;
                    }
                }
                if (last) next_tok = (tile <= 16) ? slot->argmax[lm_plan.result_row]
                                                  : slot->pf64_argmax[0];
                ++blocks;
            } else {
                // Pad only the temporary tree. Causality isolates earlier rows.
                int32_t tokens[16]{};
                std::copy_n(req_prompt_ids.data() + pos, rows, tokens);
                if (tree_mode) {
                    publish_tree(df2_tree::build_chain_tree16(tokens[0], tokens + 1));
                    for (int i = 0; i < rows; ++i) slot->accepted[i] = i;
                    slot->accepted_len = rows;
                } else {
                    std::copy_n(tokens, 16, slot->btoks);
                }
                const PublishedIds result=last?PublishedIds{tree32_mode?tree32_slot->argmax:slot->argmax,
                    verify_m,rows-1,1}:PublishedIds{};
                if(last&&!result.arm())return out;
                slot->pos = pos;
                std::atomic_thread_fence(std::memory_order_release);
                if (!hetero_arm(verify_hetero_mode, verify_m, last ? L : (L - 1u), last ? verify_m : 0, 0)) return out;
                if (!cq_ring.submit_ib_pair_step(
                    ib_pre, tap_fva, ++tap_seq, false,
                    last ? ib_post : kv16_post, fence_va, ++step_seq, step_exit_gl2_flush)) {
                    std::cerr << "[FAIL] Prefill PM4 pair rejected at pos=" << pos << "\n";
                    return out;
                }
                const auto ctx = project ? df2_engine.launch_ctx16_async(tap_seq, pos) : 0u;
                if (!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u) ||
                    !hetero_wait(result) ||
                    (project && !df2_engine.wait_ctx_done(ctx))) {
                    std::cerr << "[FAIL] Prefill block timeout at pos=" << pos << "\n";
                    return out;
                }
                if (tree_mode) {
                    if(!cq_ring.submit_ib_step(project ? commit : target_commit, fence_va, ++step_seq, false))return out;
                    if (!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u)) {
                        std::cerr << "[FAIL] Prefill KV commit timeout at pos=" << pos << "\n";
                        return out;
                    }
                }
                if (last) next_tok = result.ids[result.first];
                ++blocks;
            }
            // Port 34: the SSE callback receives an empty progress slice after
            // this tile's target fence and draft projection have completed.
            // It never reaches the tokenizer, stop matcher or usage counters.
            if (enable_prefill_cancel && on_delta &&
                !on_delta(std::string_view{})) {
                out.cancelled = true;
                return out;
            }
            if (prefix_boundary > 0u && on_prefix_end && !prefix_captured &&
                static_cast<size_t>(pos) < prefix_boundary &&
                static_cast<size_t>(pos) + static_cast<size_t>(rows) >= prefix_boundary) {
                prefix_captured = true;
                if (!on_prefix_end(prefix_boundary, reuse_len, prefill_write_end,
                                   draft_write_end,
                                   std::span<const int32_t>(req_prompt_ids.data(), prefix_boundary))) {
                    std::cerr << "[FAIL] System-prefix checkpoint capture failed at boundary\n";
                    return out;
                }
            }
            if (last) last_pf_rows = rows;
            pos += rows;
        }
        if (on_prompt_end &&
            !on_prompt_end(static_cast<size_t>(prompt_n), reuse_len,
                           prefill_write_end, draft_write_end)) {
            std::cerr << "[FAIL] SWA checkpoint capture failed at prompt end\n";
            return out;
        }
        const auto tp1 = std::chrono::steady_clock::now();
        finish_memory_phase("prefill");
#ifdef STRATA_KFD_HAS_CUDA_SM86
        finish_relay_phase("prefill");
#endif
        out.pre_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        out.last_pf_rows = last_pf_rows;
        out.blocks = blocks;
        out.verify_start_pos = pos;

        if (verbose_cli && !dump_logits_path.empty()) {
            const uint64_t last_pf_xf16_va =
                d_xf16->gpu_va + static_cast<uint64_t>(last_pf_rows - 1) * static_cast<uint64_t>(H) * 2ull;
            if (!dump_logits_rows(last_pf_xf16_va, 1)) return out;
        }
        if (verbose_cli && row_prefill) {
            std::cout << "  [ROW PREFILL] full_kernels=" << row_dispatches
                      << " tail_kernels=" << tail_dispatches << " blocks=" << blocks << "\n";
        }
        if (verbose_cli && prefill16) std::cout << "  [PREFILL16] blocks=" << blocks << "\n";

        auto& gen_ids = out.gen_ids;
        gen_ids.reserve(static_cast<size_t>(req_max_tokens) + 16u);
        gen_ids.push_back(next_tok);
        if (bench_rounds) out.trace.first();

        tokenizer::Utf8StreamDecoder utf8_dec;
        std::string piece;
        bool stream_cancelled = false;
        auto emit_token_delta = [&](int32_t tok_id) -> bool {
            if (!on_delta || stream_cancelled) return !stream_cancelled;
            if (req_chat && SpecialTokens::is_stop_token(tok_id)) return true;
            piece.clear();
            utf8_dec.append_to(piece, tok.token_bytes(tok_id));
            if (!piece.empty() && !on_delta(piece)) {
                stream_cancelled = true;
                return false;
            }
            return true;
        };

        const auto finished = [&]() {
            return stream_cancelled || (req_chat && SpecialTokens::is_stop_token(gen_ids.back()));
        };
        MuseReasoningGuardConfig rg_cfg{};
        rg_cfg.enabled = req_chat && !no_reasoning_guard;
        rg_cfg.tool_enabled = reasoning_guard_tools;
        rg_cfg.max_tokens = req_max_tokens;
        rg_cfg.reserve_tokens = reasoning_guard_reserve;
        MuseReasoningGuard reasoning_guard(rg_cfg);
        if (reasoning_guard.enabled()) {
            (void)reasoning_guard.ingest_token(next_tok);
        }
        (void)emit_token_delta(next_tok);

        auto commit_pending = [&](int32_t token) {
            if (run_step(token, pos, /*logits=*/false) < 0) return false;
            if (dflash2_on && !df2_engine.commit_ctx1(pos)) return false;
            ++pos;
            return true;
        };

        if (verbose_cli && cold) std::cout << "  Global KV cold blocks after prompt=" << kv2b_cold_blocks << "\n";
        const auto td0 = std::chrono::steady_clock::now();
        if (dflash2_on && req_max_tokens > 1 && !finished()) {
            df2_engine.prepare_shortlist(req_prompt_ids);
            // Pure 0-HIP / 0-ROCr DFlash-2 Speculative Decode with Wave B Dynamic 48K Shortlist,
            // Wave C Adaptive Tree + Hybrid HistoryCopy/Neural Arbitrator, and ACE Context Overlap!
            if (!draft_history) draft_history.emplace();
            auto& history = *draft_history;
            history.prepare_prompt(req_prompt_ids, req_prompt_ids.size() + static_cast<size_t>(req_max_tokens),
                                   reuse_len);
            history.append(next_tok);

            HybridDraftArbitrator arb{};
            const char* yield_flag=std::getenv("STRATA_KFD_DF2_ROUND_YIELD");
            const bool yield_enabled=tree32_mode && yield_flag && std::strcmp(yield_flag,"1")==0;
            TreeRoundYield yield_policy;
            uint32_t last_ctx_seq = 0u; // prefill already committed synchronously
            int32_t anchor_tok = next_tok;
            int rounds = 0;
            int branch_hits = 0;
            double sum_draft_ms = 0.0;
            double sum_verify_ms = 0.0;
            int forced_count=0;
            double sum_commit_ms = 0.0;

            while (static_cast<int>(gen_ids.size()) < req_max_tokens && !finished()) {
                if (pos + (tree_mode ? 1 : verify_m) > ctx_len) break;
                if (reasoning_guard.has_forced_tokens()) {
                    if (!df2_engine.wait_ctx_done(last_ctx_seq)) return out;
                    last_ctx_seq = 0u;
                    if (!reasoning_guard.advance_forced(anchor_tok, commit_pending)) return out;
                    gen_ids.push_back(anchor_tok);
                    ++forced_count;
                    if (bench_rounds) out.trace.forced();
                    history.append(anchor_tok);
                    (void)emit_token_delta(anchor_tok);
                    continue;
                }
                // 1. Wave C Hybrid Arbitration (CopyOnly / HybridMerge / NeuralOnly, zero input-name checks)
                const auto round_start = (bench_rounds || yield_enabled) ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                const ArbitratorDecision dec = arb.decide(history);
                const bool copy_only = (dec.mode == DraftMode::CopyOnly);
                const bool yield_round=tree32_mode && (bench_rounds || yield_enabled) && dec.mode==DraftMode::NeuralOnly &&
                    req_max_tokens-static_cast<int>(gen_ids.size())>=16 && ctx_len-pos>=16;
                const unsigned fanout=yield_enabled && yield_round ? yield_policy.fanout() : 4u;
                double round_draft_ms = 0.0;
                if (copy_only) {
                    if (!df2_engine.wait_ctx_done(last_ctx_seq)) return out;
                } else {
                    auto& suffix = slot->suffix;
                    suffix.length = tree_mode && !linear_tree && !tree32_mode && dec.mode == DraftMode::HybridMerge
                        ? dec.graft_len : 0u;
                    if (suffix.length) {
                        std::copy_n(dec.match.block + 1, suffix.length, suffix.tokens);
                        suffix.score = dec.score;
                        suffix.decay = dec.decay;
                    }
                    const double d_ms = df2_engine.run_draft16(last_ctx_seq, pos, anchor_tok);
                    if (d_ms < 0.0) return out;
                    round_draft_ms = d_ms;
                    sum_draft_ms += d_ms;
                    if (dec.mode == DraftMode::HybridMerge) {
                        (void)arb.observe_agreement(dec.match, slot->draft_toks[1]);
                    }
                }

                const int32_t* proposal=copy_only?dec.match.block:slot->draft_toks;
                if(!tree_mode)std::copy_n(proposal,16,slot->btoks);
                df2_tree::TreeSpec16 tree{};
                uint32_t injected_mask = 0;
                AdaptiveTreeSpec32 adaptive_tree32{};
                if (tree_mode) {
                    const std::span<const int32_t> copy_suffix =
                        (dec.mode == DraftMode::HybridMerge && dec.graft_len > 0u)
                            ? std::span<const int32_t>(dec.match.block + 1, dec.graft_len)
                            : std::span<const int32_t>{};
                    if (tree32_mode) {
                        AdaptiveTreeConfig tcfg{};
                        tcfg.node_budget = 32u;
                        tcfg.max_children_per_node=fanout;
                        tcfg.chain_ema_threshold = 5.0f;
                        adaptive_tree32 = build_adaptive_tree<32u>(
                            anchor_tok, std::span<const int32_t>(proposal + 1, 15u),
                            copy_only?nullptr:slot->top_ids, copy_only?nullptr:slot->top_scores, 15u, copy_only ? 100.0f : arb.neural_accept_ema(), tcfg, copy_suffix);
                        publish_tree32(adaptive_tree32);
                    } else if (copy_only || linear_tree) {
                        tree = df2_tree::build_chain_tree16(anchor_tok, proposal + 1);
                        publish_tree(tree);
                    } else {
                        if (!slot->gpu_tree_meta[0] || slot->gpu_tree_meta[0] > df2_tree::kMaxTreeNodes) {
                            std::cerr << "[FAIL] Invalid GPU tree size\n";
                            return out;
                        }
                        injected_mask = slot->gpu_tree_meta[3];
                        tree.num_nodes = slot->gpu_tree_meta[0];
                        for (uint32_t i = 0u; i < tree.num_nodes; ++i) {
                            tree.tokens[i] = slot->gpu_tree_tokens[i];
                            tree.parent[i] = slot->gpu_tree_parent[i];
                            tree.depth[i]  = static_cast<uint8_t>(slot->gpu_tree_depth[i]);
                            tree.ancestor_mask[i] = slot->gpu_tree_masks[i];
                        }
                        publish_tree(tree);
                    }
                }

                const int32_t live=tree32_mode?int32_t(adaptive_tree32.num_nodes):
                                   tree_mode?int32_t(tree.num_nodes):verify_m;
                const PublishedIds result{tree32_mode?tree32_slot->argmax:slot->argmax,verify_m,0,live};
                if(!result.arm())return out;
                // 2. Submit Split-Tap Verify + ACE Async Context Overlap!
                slot->pos = pos;
                std::atomic_thread_fence(std::memory_order_release);

                const uint32_t t_tap = ++tap_seq;
                const uint32_t t_ver = ++step_seq;
                auto tv0 = std::chrono::steady_clock::now();
                if (!hetero_arm(verify_hetero_mode, verify_m, L, verify_m, 0)) return out;
                if (!cq_ring.submit_ib_pair_step(
                    ib_pre, tap_fva, t_tap, /*flush_gl2_a=*/false,
                    ib_post, fence_va, t_ver, /*flush_gl2_b=*/step_exit_gl2_flush)) {
                    std::cerr << "[FAIL] DFlash2 PM4 pair rejected at round=" << rounds << "\n";
                    return out;
                }
                // Fire ACE async context commit IMMEDIATELY (hardware waits for tap50, overlaps ib_post!)
                last_ctx_seq = df2_engine.launch_ctx16_async(t_tap, pos);

                if (!spin_wait_gtt_seq(&slot->seq_verify_done, t_ver, 500'000'000u) ||
                    !hetero_wait(result)) {
                    std::cerr << "[FAIL] DFlash2 verify timeout at round=" << rounds << "\n";
                    return out;
                }
                auto tv1 = std::chrono::steady_clock::now();
                const double round_verify_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
                sum_verify_ms += round_verify_ms;
                ++rounds;

                // 3. Greedy speculative accept (1..16 tokens)
                int acc = 1;
                const int32_t* output = slot->argmax;
                df2_tree::TreeVerifyResult path{};
                AdaptiveTreeVerifyResult32 path32{};
                bool round_branch_hit = false;
                bool followed_copy_branch = false;
                double round_commit_ms = 0.0;
                int matched_before_clip=0;
                bool overridden=false;
                const auto committed_count = [&](int count) {
                    count = std::min(count, req_max_tokens - static_cast<int>(gen_ids.size()));
                    count = std::min(count, ctx_len - pos);
                    if (count < 1) count = 1;
                    if (!req_chat) return count;
                    const auto ids = std::span(output, static_cast<size_t>(count));
                    const auto kept = reasoning_guard.accept_predictions(ids.first(SpecialTokens::through_stop(ids)));
                    overridden = kept.data() != ids.data();
                    output = kept.data();
                    return static_cast<int>(kept.size());
                };
                if (tree_mode) {
                    if (tree32_mode) {
                        path32 = verify_adaptive_tree32_greedy(
                            adaptive_tree32, std::span<const int32_t>(tree32_slot->argmax, 32u));
                        output = path32.accepted_tokens.data();
                        // The draft ring injector accepts at most one 16-row path.
                        matched_before_clip=static_cast<int>(path32.accepted_len)-1;
                        acc = committed_count(static_cast<int>(std::min<size_t>(
                            path32.accepted_len, std::size(slot->accepted))));
                        for (int i = 0; i < acc; ++i) {
                            const uint8_t nid = path32.accepted_node_indices[static_cast<size_t>(i)];
                            tree32_slot->accepted_node_indices[static_cast<size_t>(i)] = nid;
                            slot->accepted[i] = static_cast<int32_t>(nid);
                        }
                        if (!copy_only) {
                            for (int i = 1; i < acc; ++i) {
                                const uint32_t nid = static_cast<uint32_t>(tree32_slot->accepted_node_indices[static_cast<size_t>(i)]);
                                if (i < 16 && adaptive_tree32.tokens[nid] != slot->draft_toks[i]) {
                                    round_branch_hit = true;
                                }
                                if (nid < adaptive_tree32.num_nodes && adaptive_tree32.is_copy_branch[nid]) {
                                    followed_copy_branch = true;
                                }
                            }
                            if (round_branch_hit) ++branch_hits;
                        }
                    } else {
                        path = df2_tree::verify_zero_entropy_tree16_greedy(tree, slot->argmax);
                        output = path.accepted_tokens.data();
                        matched_before_clip=static_cast<int>(path.accepted_len)-1;
                        acc = committed_count(static_cast<int>(path.accepted_len));
                        for (int i = 0; i < acc; ++i)
                            slot->accepted[i] = path.accepted_node_indices[static_cast<size_t>(i)];
                        if (!copy_only) {
                            for (int i = 1; i < acc; ++i) {
                                const uint32_t nid = static_cast<uint32_t>(slot->accepted[i]);
                                if (tree.tokens[nid] != slot->draft_toks[i]) {
                                    round_branch_hit = true;
                                }
                                if ((injected_mask >> nid) & 1u) {
                                    followed_copy_branch = true;
                                }
                            }
                            if (round_branch_hit) ++branch_hits;
                        }
                    }
                    const auto commit_start = std::chrono::steady_clock::now();
                    const auto nodes = std::span(path32.accepted_node_indices).first(tree32_mode ? acc : 0);
                    if (!df2_engine.finish_tree_context(last_ctx_seq, t_tap, nodes)) return out;
                    last_ctx_seq = 0;
                    const pm4::StaticIB* eviction = nullptr;
                    if (!prepare_store(pos + acc, eviction)) return out;
                    slot->accepted_len = acc;
                    if (tree32_mode) tree32_slot->accepted_len = acc;
                    std::atomic_thread_fence(std::memory_order_release);
                    if (!submit_store(eviction, commit, fence_va, ++step_seq)) return out;
                    if (!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u)) {
                        std::cerr << "[FAIL] Tree KV commit timeout\n";
                        return out;
                    }
                    round_commit_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - commit_start).count();
                    sum_commit_ms += round_commit_ms;
                } else {
                    while (acc < verify_m && slot->argmax[acc - 1] == slot->btoks[acc]) ++acc;
                    matched_before_clip=acc-1;
                    acc = committed_count(acc);
                    // Compressed KV requires tree mode for speculative decode.
                }
                RoundOutcome outcome{};
                outcome.mode = dec.mode;
                outcome.match_len = dec.match.match_len;
                outcome.accepted_len = acc;
                outcome.first_target_tok = output[0];
                outcome.confirmed_distance = dec.match.confirmed_by(std::span(output, static_cast<size_t>(acc)));
                outcome.copy_next_tok = (dec.match.found && dec.match.avail_len > 0u) ? dec.match.block[1] : -1;
                outcome.neural_next_tok = copy_only ? -1 : slot->draft_toks[1];
                outcome.draft_ms = round_draft_ms;
                outcome.verify_ms = round_verify_ms;
                outcome.commit_ms = round_commit_ms;
                outcome.branch_hit = round_branch_hit;
                arb.record_outcome(outcome, followed_copy_branch);

                const std::span accepted(output,static_cast<size_t>(acc));
                gen_ids.insert(gen_ids.end(),accepted.begin(),accepted.end());
                history.append_tokens(accepted);
                if(yield_round && !overridden && acc==std::min<int>(16,path32.accepted_len) &&
                   !(req_chat && SpecialTokens::is_stop_token(output[acc-1]))) {
                    yield_policy.observe(fanout,static_cast<uint32_t>(acc),
                        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-round_start).count());
                }
                if(on_delta)for(auto id:accepted) {
                    if(!emit_token_delta(id))break;
                }
                pos += acc;
                anchor_tok = output[acc - 1];
                forced_count += overridden ? acc : 0;
                if (bench_rounds) {
                    const int matched=overridden ? 0 : std::min(matched_before_clip,acc);
                    // The anchor is input, not a proposal. Verify dispatch still uses its full width.
                    const int nodes=tree_mode ? (tree32_mode ? adaptive_tree32.num_nodes : tree.num_nodes) : verify_m;
                    out.trace.round(nodes-1,verify_m,matched,overridden ? 0 : acc-matched,overridden ? acc : 0,
                                    std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-round_start).count());
                }
            }
            if (!df2_engine.wait_ctx_done(last_ctx_seq)) return out;
            const auto td1_sp = std::chrono::steady_clock::now();
            if(tree32_mode && bench_rounds) for(unsigned fanout : {4u,2u}) {
                const auto& t=yield_policy.totals(fanout);
                std::cerr << "[KFD tree yield] fanout=" << fanout << " adaptive=" << int(yield_enabled) << " verify_rows=" << verify_m
                          << " observed_rounds=" << t.rounds << " committed=" << t.tokens
                          << " compute_wall_ms=" << t.wall_ms << '\n';
            }
            const auto& as = arb.stats();
            const int sp_n = static_cast<int>(gen_ids.size()) - 1 - forced_count;
            out.rounds = rounds;
            out.avg_accept = (rounds > 0) ? (static_cast<double>(sp_n) / static_cast<double>(rounds)) : 0.0;
            if (verbose_cli) {
                if (tree_mode) std::cout << "  [TREE] branch hits=" << branch_hits << " rounds=" << rounds
                                        << " commit=" << sum_commit_ms / std::max(1, rounds) << " ms/r"
                                        << " hybrid_copy_wins=" << as.hybrid_copy_wins << "\n";
                const double sp_ms = std::chrono::duration<double, std::milli>(td1_sp - td0).count();
                std::cout << "  [KFD DFLASH2] rounds=" << rounds
                          << " (copy=" << as.copy_only_rounds << " hybrid=" << as.hybrid_rounds
                          << " miscopy=" << as.miscopy_rounds << " saved=" << as.est_saved_draft_ms << "ms)"
                          << " | avg_accept=" << (static_cast<double>(sp_n) / std::max(1, rounds)) << " tok/r"
                          << " | " << (sp_ms / std::max(1, rounds)) << " ms/r"
                          << " (draft=" << (sum_draft_ms / std::max(1, rounds))
                          << " verify=" << (sum_verify_ms / std::max(1, rounds))
                          << " [ACE overlap])\n";
            }
        } else {
            while (static_cast<int>(gen_ids.size()) < req_max_tokens && !finished()) {
                if (pos >= ctx_len) break;
                if (reasoning_guard.has_forced_tokens()) {
                    if (!reasoning_guard.advance_forced(next_tok, commit_pending)) return out;
                    gen_ids.push_back(next_tok);
                    if (bench_rounds) out.trace.forced();
                    (void)emit_token_delta(next_tok);
                    continue;
                }
                next_tok = run_step(next_tok, pos++);
                if (next_tok < 0) return out;
                if (verbose_cli && !dump_logits_path.empty() && !dump_logits_rows(d_xf16->gpu_va, 1)) return out;
                const auto guarded = reasoning_guard.accept_predictions({&next_tok, 1});
                if (bench_rounds) { if (guarded.data() == &next_tok) out.trace.ordinary(); else out.trace.forced(); }
                next_tok = guarded.front();
                gen_ids.push_back(next_tok);
                (void)emit_token_delta(next_tok);
            }
        }
        const auto td1 = std::chrono::steady_clock::now();
        if (on_delta && !stream_cancelled) {
            const std::string tail = utf8_dec.flush();
            if (!tail.empty()) (void)on_delta(tail);
        }
        finish_memory_phase("decode");
#ifdef STRATA_KFD_HAS_CUDA_SM86
        finish_relay_phase("decode");
#endif
        out.dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        out.stopped_eos = req_chat && !gen_ids.empty() && SpecialTokens::is_stop_token(gen_ids.back());
        out.committed_gen_n = (pos > prompt_n)
            ? std::min<size_t>(static_cast<size_t>(pos - prompt_n), gen_ids.size())
            : 0u;
        out.ok = true;
        return out;
    };

    KfdBuffer parked_kv{};
    bool park_error = false;
    BackgroundSnapshotWorker snapshot_worker{};
    std::atomic<uint64_t> gpu_clears{0};
    if (serve_mode) {
        g_serve_stop.store(false, std::memory_order_release);
        std::signal(SIGINT, handle_serve_signal);
        std::signal(SIGTERM, handle_serve_signal);
        std::signal(SIGPIPE, SIG_IGN);

        http_serve::KfdHttpServer server;
        std::string bind_err;
        if (!server.bind_and_listen(serve_host, serve_port, &bind_err)) {
            std::cerr << "[FAIL] --serve bind " << serve_host << ":" << serve_port << ": " << bind_err << "\n";
            return 1;
        }

        const std::string model_id = [&]() {
            const std::string stem = std::filesystem::path(model_path).stem().string();
            return stem.empty() ? std::string("muse-glimmer-1.5-30b") : stem;
        }();
        const std::string df2_mode_str =
            !dflash2_on ? "off" : (tree32_mode ? "tree32" : (tree_mode ? "tree" : "on"));

        serve_prefix::PrefixKvCacheState prefix_cache{};
        prefix_cache.swa_window = swa_ar;
        prefix_cache.has_q8_global_kv = cold;
        prefix_cache.max_cached_tokens = static_cast<size_t>(ctx_len);
        const auto draft_ring = df2_engine.context_ring();
        LiveSwaReuse retained{track_swa ? static_cast<size_t>(swa_cap) : 0u,
                              static_cast<size_t>(draft_ring.window),
                              static_cast<size_t>(draft_ring.capacity)};
        retained.exact_target_start=strata::src_common::env_eq1("STRATA_KFD_EXACT_SWA_START");
        swa_ckpt_live = &retained;
        ParkedChat parked;
        // Port 44 host-side guard/planner only (default OFF). No snapshot is
        // armed by this slice, so ON is behavior-identical to OFF until the
        // remaining kernel part lands.
        CompressedRollbackState rollback_state{};
        rollback_state.enabled = enable_compressed_rollback;
        const auto& draft_kv = df2_engine.context_kv();
        uint64_t park_limit = 0;
        // #12260: new DMA scheduling and snapshot layout are independently opt-in.
        const bool compact_swa = strata::src_common::env_eq1("STRATA_KFD_CHAT_CACHE_COMPACT_SWA");
        parked.preserve_displaced_on_restore(strata::src_common::env_eq1("STRATA_KFD_CHAT_CACHE_PRESERVE_LIVE"));
        if (*park_mib && keep_swa && !hetero_on) {
            park_limit = parked.configure(*park_slots, std::min<uint64_t>(uint64_t{*park_mib} << 20,
                probe_host_ram_budget().safe_pin_ceiling_bytes),
                kv_slab->size + draft_kv.size, [&](size_t tokens) -> uint64_t {
                    return ChatParkPlan::build(layers, swa_kv_bytes, glob_kv_bytes,
                                               draft_kv.gpu_va, draft_kv.size, tokens, compact_swa).bytes;
                });
        }
        if (*park_mib && !park_limit) {
            std::cerr << "[KFD SERVE] Chat parking unavailable: check host RAM headroom, single-card FP16 row prefill and draft mode\n";
        }
        uint32_t park_seq = 0;
        const uint64_t park_fence = gtt_buf->gpu_va + offsetof(GttControlSlot, seq_park_done);
        const bool snapshot_fg_fallback = dflash2_on && row_prefill;
        auto clear_kv_state = [&](size_t tokens) -> ParkTransfer {
            if (!tokens) return ParkTransfer::skip;
            const auto plan = ChatParkPlan::build(layers, swa_kv_bytes, glob_kv_bytes,
                                                   draft_kv.gpu_va, draft_kv.size, tokens);
            if (!plan.bytes) return ParkTransfer::skip;
            const auto commands = plan.clear_packets(park_fence, ++park_seq, false, coalesce_kv_dma);
            if (!commands) return ParkTransfer::error;
            if (!cq_ring.submit_release(fence_va,++step_seq)||!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u))
                return ParkTransfer::error;
            if (!sdma_ring.submit_dwords(commands->words.data(),commands->count)||!spin_wait_gtt_seq(&slot->seq_park_done, park_seq, 500'000'000u)) {
                snapshot_worker.mark_failed();
                return ParkTransfer::error;
            }
            gpu_clears.fetch_add(1ull, std::memory_order_relaxed);
            return ParkTransfer::done;
        };
        auto transfer_chat = [&](bool restore, size_t tokens, uint64_t host_offset, uint64_t capacity) -> ParkTransfer {
            const auto plan = ChatParkPlan::build(layers, swa_kv_bytes, glob_kv_bytes,
                                                   draft_kv.gpu_va, draft_kv.size, tokens, compact_swa);
            if (!plan.bytes || plan.bytes > capacity) return ParkTransfer::skip;
            if (!parked_kv.size) {
                // One reusable, GPU-addressable system RAM buffer. No file backing.
                // Memory pressure can change since startup: do not consume OS
                // reserve or substitute a pageable/file-backed cache on a miss.
                if (park_limit > probe_host_ram_budget().safe_pin_ceiling_bytes) {
                    std::cerr << "[KFD SERVE] Insufficient host headroom, disabling chat parking\n";
                    park_limit = 0;
                    return ParkTransfer::skip;
                }
                auto buf = drv.alloc_buffer(MemoryDomain::GttCoherent, park_limit, false);
                if (!buf) {
                    std::cerr << "[KFD SERVE] No GTT for chat history, disabling parking\n";
                    park_limit = 0;
                    return ParkTransfer::skip;
                }
                parked_kv = *buf;
            }
            if (host_offset > parked_kv.size || capacity > parked_kv.size - host_offset ||
                host_offset > UINT64_MAX - parked_kv.gpu_va) return ParkTransfer::error;
            if (!snapshot_worker.wait_idle()) return ParkTransfer::error;
            const uint32_t seq = ++park_seq;
            const auto commands = plan.packets(parked_kv.gpu_va + host_offset, capacity, restore,
                                               park_fence, seq, coalesce_kv_dma);
            if (!commands) return ParkTransfer::error;
            // All context projections were joined before the last generation
            // returned. Drain dirty cache lines even on a prefill-only turn.
            if (!cq_ring.submit_release(fence_va,++step_seq)||!spin_wait_gtt_seq(&slot->seq_verify_done, step_seq, 500'000'000u))
                return ParkTransfer::error;
            auto submit_and_wait = [&sdma_ring, &snapshot_worker, slot, cmds = *commands, seq]() {
                if (!sdma_ring.submit_dwords(cmds.words.data(),cmds.count)||!spin_wait_gtt_seq(&slot->seq_park_done, seq, 500'000'000u)) {
                    snapshot_worker.mark_failed();
                }
            };
            if (!restore) {
                if (!snapshot_worker.begin_snapshot_copy(std::move(submit_and_wait), snapshot_fg_fallback))
                    return ParkTransfer::error;
            } else {
                submit_and_wait();
                if (snapshot_worker.state() == StagingOwner::Failed) return ParkTransfer::error;
            }
            std::cout << "[KFD SERVE] " << (restore ? "restored" : "parked")
                      << " tokens=" << tokens << " bytes=" << plan.bytes << "\n";
            return ParkTransfer::done;
        };
        double last_tok_s = 0.0;
        double last_accept_rate = 0.0;

        // Match the direct-answer recipient used by --chat, including prior turns.
        ChatPromptCache chat_prompts(tok, "user", "assistant to=user");

        http_serve::ServerCallbacks cb{};
        cb.get_status = [&]() -> http_serve::KfdServeStatus {
            http_serve::KfdServeStatus st{};
            st.model_id = model_id;
            st.model_path = model_path;
            st.dflash2 = dflash2_on;
            st.dflash2_mode = df2_mode_str;
            st.repacked16 = true;
            st.kv_global_q8 = cold;
            st.kv_global_fp16 = !cold;
            st.prefill_rows = scalar_prefill ? 1 : max_prefill_m;
            st.llama4_split = llama4_split;
            st.max_ctx = ctx_len;
            st.glob_kv_cap = cold ? ctx_len : glob_fp16_cap;
            const double amd_used = static_cast<double>(drv.vram_used_bytes()) / (1024.0 * 1024.0);
            st.vram_total_mib = static_cast<double>(amd_cap) / (1024.0 * 1024.0);
            st.vram_free_mib = std::max(0.0, st.vram_total_mib - amd_used);
            st.gpu2_enabled = hetero_on;
            st.gpu2_name = nv_gpu_name;
#ifdef STRATA_KFD_HAS_CUDA_SM86
            st.gpu2_vram_used_mib = hetero_on ? (static_cast<double>(hetero_rt.nv_vram_used_bytes()) / (1024.0 * 1024.0)) : 0.0;
            if (hetero_on) {
                st.gpu2_completed_steps=hetero_rt.completed_jobs();
                st.gpu2_completed_nv_h2d_bytes=hetero_rt.nv_h2d_bytes_completed();
                st.gpu2_completed_nv_d2h_bytes=hetero_rt.nv_d2h_bytes_completed();
                st.gpu2_omitted_tail_layers=hetero_rt.omitted_relay_layers_completed();
                st.gpu2_omitted_relay_bytes=hetero_rt.omitted_relay_bytes_completed();
            }
#else
            st.gpu2_vram_used_mib = 0.0;
#endif
            st.gpu2_vram_total_mib = static_cast<double>(nv_vram_total_bytes) / (1024.0 * 1024.0);
            st.gpu2_split_blocks = hetero_plan.split_blocks;
            st.gpu2_i_amd = hetero_on ? hetero_plan.I_amd : I;
            st.gpu2_i_nv = hetero_on ? hetero_plan.I_nv : 0;
            st.gpu2_verify_d2h = hetero_plan.verify_fp16_d2h ? "fp16" : "fp32";
            st.tok_s = last_tok_s;
            st.dflash2_accept_rate = last_accept_rate;
            st.prefix_hit_rate = prefix_cache.prefix_hit_rate();
            st.prefix_reused_tokens = prefix_cache.total_reused_tokens;
            st.total_requests = prefix_cache.total_requests;
            st.chat_cache_budget_bytes = park_limit;
            st.chat_cache_reserved_bytes = parked_kv.size;
            st.chat_cache_saves = parked.stats().parks;
            st.chat_cache_hits = parked.stats().hits;
            st.chat_cache_evictions = parked.stats().evictions;
            st.gpu_clears = gpu_clears.load(std::memory_order_relaxed);
            st.async_snapshots = snapshot_worker.async_snapshots();
            st.snapshot_fg_fallbacks = snapshot_worker.foreground_fallbacks();
            return st;
        };

        cb.generate = [&](bool is_chat,
                          const std::vector<std::pair<std::string, std::string>>& messages,
                          const std::string& raw_prompt,
                          int32_t req_max_tokens,
                          const std::function<bool(std::string_view)>& on_text_delta,
                          serve_sse::StreamMetrics& metrics,
                          const strata::glimmer::openai::ParsedChatReq* chat_request) -> std::string {
            std::vector<int32_t> raw_ids;
            if (!is_chat) {
                if (!tok.encode(raw_prompt, raw_ids, /*allow_special=*/false)) return "error";
                raw_ids.insert(raw_ids.begin(), SpecialTokens::kBos);
            }
            const auto& req_ids = is_chat
                ? (chat_request ? chat_prompts.encode_request(*chat_request) : chat_prompts.encode(messages))
                : raw_ids;
            if (req_ids.empty()) return "error";
            const int32_t eff_max_tokens = serve_generation_limit(req_ids.size(),
                static_cast<size_t>(ctx_len), req_max_tokens, dflash2_on && !tree_mode);
            if (!eff_max_tokens) return "context_length_exceeded";

            // Port 35 (default OFF): a checkpoint is only usable while the new
            // prompt begins with the identical system-message token prefix.
            // Any other request may overwrite Global KV rows [0, P), so
            // invalidate before running it.
            size_t system_boundary = 0;
            if (sys_prefix_active && is_chat && !messages.empty() &&
                messages[0].first == "system" && req_ids.size() > 1u) {
                const size_t p = serve_prefix::compute_system_end(req_ids, SpecialTokens::kEot);
                if (p >= SystemPrefixCheckpoint::kMinPrefixTokens &&
                    p < req_ids.size()) system_boundary = p;
            }
            sys_prefix_ckpt.retain_if_matching(req_ids, system_boundary);

            // KERNEL PART REMAINING (port 44): arm rollback_state.snapshot from
            // the ordered same-CQ 832 KiB copy before the next cold eviction,
            // and restore the 64 FP16 rows before committing a qualified edit.
            // Owner binding (series/model/codec/ring generation) lands with it.
            auto decision = rollback_state.plan(retained, prefix_cache, req_ids,
                                                kv2b_cold_blocks, /*owner=*/0);
            SwaCheckpointRestore swa_restore{};
            bool swa_restore_candidate = false;
            if (swa_ckpt_active && !decision.hit) {
                auto ck_d = swa_ckpt_state.plan_after_live(
                    decision, retained, prefix_cache, req_ids, kv2b_cold_blocks, swa_restore);
                if (ck_d.hit && swa_restore.hit) {
                    decision = ck_d;
                    swa_restore_candidate = true;
                }
            }
            SwaCheckpointRestore sys_restore{};
            bool sys_restore_candidate = false;
            if (sys_prefix_active && !decision.hit && system_boundary > 0u &&
                system_boundary == sys_prefix_ckpt.boundary() &&
                sys_prefix_ckpt.occupied()) {
                auto sys_d = sys_prefix_ckpt.plan_restore(
                    decision, retained, prefix_cache, req_ids, sys_restore);
                if (sys_d.hit && sys_restore.hit) {
                    decision = sys_d;
                    sys_restore_candidate = true;
                }
            }
            const uint64_t gen_before_park = prefix_cache.cache_generation;
            double park_ms = 0;
            if (park_limit) {
                const auto start = std::chrono::steady_clock::now();
                if (!parked.prepare(prefix_cache, retained, req_ids, decision, transfer_chat)) {
                    // A timed-out DMA may still write into KV. Never run
                    // another generation or recycle the buffer on this queue.
                    std::cerr << "[FAIL] Chat KV transfer failed, stopping server\n";
                    park_error = true;
                    g_serve_stop.store(true, std::memory_order_release);
                    return "error";
                }
                park_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
            }
            if (prefix_cache.cache_generation != gen_before_park) {
                // Parked chat replaced the whole KV ring; old SWA checkpoint
                // slots describe a different live prefix.
                swa_restore_candidate = false;
                swa_restore = {};
                swa_ckpt_state.clear();
                sys_restore_candidate = false;
                sys_restore = {};
                sys_prefix_ckpt.clear();
            }
            if (sys_restore_candidate) {
                if (!apply_system_prefix_restore(sys_restore)) {
                    std::cerr << "[FAIL] System-prefix checkpoint restore failed, stopping server\n";
                    park_error = true;
                    g_serve_stop.store(true, std::memory_order_release);
                    sys_prefix_active = false;
                    sys_prefix_ckpt.clear();
                    return "error";
                }
                retained.target_first = static_cast<size_t>(sys_restore.target_earliest);
                if (swa_ckpt_cfg.has_draft) {
                    retained.draft_first = static_cast<size_t>(sys_restore.draft_first_after);
                }
            } else if (swa_restore_candidate) {
                if (!apply_swa_checkpoint_restore(swa_restore)) {
                    std::cerr << "[FAIL] SWA checkpoint restore failed, stopping server\n";
                    park_error = true;
                    g_serve_stop.store(true, std::memory_order_release);
                    swa_ckpt_active = false;
                    swa_ckpt_state.clear();
                    return "error";
                }
                retained.target_first = static_cast<size_t>(swa_restore.target_earliest);
                if (swa_ckpt_cfg.has_draft) {
                    retained.draft_first = static_cast<size_t>(swa_restore.draft_first_after);
                }
            }
            if (decision.reuse_len == 0) {
                swa_ckpt_state.clear();
            } else if (swa_ckpt_active) {
                const int32_t keep_i = static_cast<int32_t>(std::min<size_t>(
                    decision.reuse_len,
                    static_cast<size_t>(std::numeric_limits<int32_t>::max())));
                swa_ckpt_state.clamp_to_prefix(keep_i);
            }
            if (decision.reuse_len == 0 && !prefix_cache.cached_tokens.empty()) {
                if (!snapshot_worker.wait_idle() ||
                    clear_kv_state(prefix_cache.cached_tokens.size()) == ParkTransfer::error) {
                    std::cerr << "[FAIL] Chat KV clear failed, stopping server\n";
                    park_error = true;
                    g_serve_stop.store(true, std::memory_order_release);
                    parked.clear();
                    return "error";
                }
            }
            if (!snapshot_worker.wait_idle()) {
                std::cerr << "[FAIL] Background snapshot DMA failed, stopping server\n";
                park_error = true;
                g_serve_stop.store(true, std::memory_order_release);
                parked.clear();
                return "error";
            }
            const size_t prefix_capture_boundary =
                (sys_prefix_active && system_boundary > 0u && !sys_prefix_ckpt.occupied())
                    ? system_boundary : 0u;
            auto gen = run_generation(req_ids, eff_max_tokens, is_chat, decision.reuse_len,
                                            /*verbose_cli=*/false, on_text_delta,
                                            save_swa_checkpoint_at_prompt,
                                            swa_restore_candidate || sys_restore_candidate,
                                            save_system_prefix_checkpoint,
                                            prefix_capture_boundary);
            if (gen.cancelled) {
                // Port 34: a cancelled prefill may have overwritten live KV
                // rows. Do not publish any unsent IDs or reuse the partial
                // prefix; the next request starts from position zero.
                prefix_cache.invalidate(0u);
                retained.tracked = false;
                retained.target_first = 0;
                retained.draft_first = 0;
                retained.generation = prefix_cache.cache_generation;
                swa_ckpt_state.clear();
                sys_prefix_ckpt.clear();
                if (cold) kv2b_cold_blocks = 0u;
                std::cout << "[KFD SERVE] request cancelled during prefill\n";
                return "cancelled";
            }
            if (!gen.ok) {
                prefix_cache.invalidate(0u);
                parked.clear();
                swa_ckpt_state.clear();
                sys_prefix_ckpt.clear();
                if (swa_ckpt_failed || sys_prefix_failed) {
                    park_error = true;
                    g_serve_stop.store(true, std::memory_order_release);
                }
                if (cold) kv2b_cold_blocks = 0u;
                return "error";
            }

            const size_t comp_n = gen.gen_ids.size();  // includes the last emitted prediction
            gen.gen_ids.resize(gen.committed_gen_n);   // KV owns only the consumed prefix
            prefix_cache.record_turn_completion(req_ids, gen.gen_ids, decision, 0u);
            retained.record(prefix_cache, decision.reuse_len, req_ids.size(), gen.prefill_store_end);
            metrics.prompt_tokens = req_ids.size();
            metrics.completion_tokens = comp_n;
            metrics.cached_tokens = decision.reuse_len;
            metrics.prefill_ms = gen.pre_ms + park_ms;
            metrics.decode_ms = gen.dec_ms;
            metrics.df2_avg_accept = gen.avg_accept;
            last_tok_s = metrics.tok_per_s();
            last_accept_rate = gen.avg_accept;

            std::cout << "[KFD SERVE] req#" << prefix_cache.total_requests
                      << " prompt=" << req_ids.size() << " (reused=" << decision.reuse_len
                      << ", " << decision.reason << ")"
                      << " gen=" << comp_n << " prefill=" << metrics.prefill_ms << "ms"
                      << " decode=" << gen.dec_ms << "ms (" << last_tok_s << " tok/s"
                      << (dflash2_on ? (", accept=" + std::to_string(gen.avg_accept)) : "") << ")\n";
            return gen.stopped_eos ? "stop" : "length";
        };

        std::cout << "[KFD SERVE] Listening on http://" << serve_host << ":" << server.bound_port()
                  << " | model=" << model_id
                  << " | ctx=" << ctx_len
                  << " | dflash2=" << df2_mode_str
                  << " | gpu2=" << (hetero_on ? (nv_gpu_name + " (" + std::to_string(hetero_plan.split_blocks) + "/" + std::to_string(I / hetero::kQkBlockSize) + " blks)") : "off")
                  << " | prefix-kv-reuse=on | chat-cache-limit=" << (park_limit >> 20) << " MiB\n" << std::flush;
        server.serve_loop(cb, g_serve_stop);
        server.close_listener();
        std::cout << "[KFD SERVE] Shutdown complete (requests=" << prefix_cache.total_requests
                  << ", prefix_hit_rate=" << (prefix_cache.prefix_hit_rate() * 100.0) << "%)\n";
    } else if (!batch_jsonl_path.empty()) {
        std::ofstream bofs;
        if (!batch_out_path.empty()) {
            bofs.open(batch_out_path, std::ios::binary | std::ios::trunc);
            if (!bofs) {
                std::cerr << "[FAIL] Cannot open --batch-out output: " << batch_out_path << "\n";
                return 1;
            }
        }
        const double amd_vram_mib = static_cast<double>(drv.vram_used_bytes()) / (1024.0 * 1024.0);
#ifdef STRATA_KFD_HAS_CUDA_SM86
        const double nv_vram_mib = hetero_on ? (static_cast<double>(hetero_rt.nv_vram_used_bytes()) / (1024.0 * 1024.0)) : 0.0;
#else
        const double nv_vram_mib = 0.0;
#endif
        size_t idx = 0u;
        BatchInput::Item item;
        while (batch.next(item, err)) {
            const auto& req_ids = item.ids;
            const auto gen = run_generation(req_ids, item.max_tokens, item.chat, /*reuse_len=*/0u,
                                            /*verbose_cli=*/false, {}, {});
            if (!gen.ok) return 1;
            http_serve::BatchResultRecord rec{};
            rec.id            = item.id;
            rec.prefill_tok   = static_cast<int32_t>(req_ids.size());
            rec.prefill_ms    = gen.pre_ms;
            rec.decode_tok    = std::max(0, static_cast<int32_t>(gen.gen_ids.size()) - 1);
            rec.decode_ms     = gen.dec_ms;
            rec.avg_accept    = gen.avg_accept;
            rec.rounds        = gen.rounds;
            rec.amd_vram_mib  = amd_vram_mib;
            rec.nv_vram_mib   = nv_vram_mib;
            if (bench_ids) rec.generated_ids=gen.gen_ids;
            if (bench_rounds) rec.round_bins=gen.trace.bins();
            rec.finish_reason = gen.stopped_eos ? "stop" : "length";
            rec.output_text   = tok.decode(gen.gen_ids, /*include_special=*/false);
            const std::string jline = http_serve::format_batch_result_jsonl(rec);
            if (bofs.is_open()) {
                bofs << jline << "\n" << std::flush;
            } else {
                std::cout << "[KFD BATCH JSON] " << jline << "\n" << std::flush;
            }
            if (!(bofs.is_open() ? static_cast<std::ostream&>(bofs) : std::cout)) {
                std::cerr << "[FAIL] Cannot write batch result for " << item.id << "\n";
                return 1;
            }
            std::cout << "  [BATCH " << (idx + 1u) << "] " << rec.id
                      << " | prefill=" << rec.prefill_tok << " tok (" << rec.prefill_ms << " ms)"
                      << " | decode=" << rec.decode_tok << " tok (" << rec.decode_ms << " ms, "
                      << (rec.decode_ms > 0.0 ? (static_cast<double>(rec.decode_tok) * 1000.0 / rec.decode_ms) : 0.0)
                      << " tok/s" << (dflash2_on ? (", acc=" + std::to_string(rec.avg_accept)) : "") << ")\n"
                      << std::flush;
            ++idx;
        }
        if (!err.empty()) {
            std::cerr << "[FAIL] " << err << "\n";
            return 1;
        }
        std::cout << "[KFD BATCH] Completed " << idx << " prompts in single model load\n";
    } else {
        const auto gen = run_generation(prompt_ids, max_tokens, chat, /*reuse_len=*/0u,
                                        /*verbose_cli=*/true, {}, {});
        if (!gen.ok) return 1;
        const auto& gen_ids = gen.gen_ids;
        const int32_t verify_start_pos = gen.verify_start_pos;

        if (bench_v16 && gen_ids.size() >= 17) {
            // Verify M=16 Split-Tap StaticIB (ib_pre + ib_post) against M=1 AR reference tokens!
            for (int m = 0; m < 16; ++m) slot->btoks[m] = gen_ids[static_cast<size_t>(m)];
            if (tree_mode) publish_tree(df2_tree::build_chain_tree16(gen_ids.front(), gen_ids.data() + 1));
            slot->pos = verify_start_pos;
            std::atomic_thread_fence(std::memory_order_release);

            auto run_verify16 = [&]() -> double {
                const PublishedIds result{tree32_mode?tree32_slot->argmax:slot->argmax,verify_m,0,16};
                if(!result.arm())return -1.0;
                std::atomic_thread_fence(std::memory_order_release);
                const uint32_t t_tap = ++tap_seq;
                const uint32_t t_ver = ++step_seq;
                auto tv0 = std::chrono::steady_clock::now();
                if (!hetero_arm(verify_hetero_mode, verify_m, L, verify_m, 0)) return -1.0;
                if (!cq_ring.submit_ib_pair_step(
                    ib_pre, tap_fva, t_tap, /*flush_gl2_a=*/false,
                    ib_post, fence_va, t_ver, /*flush_gl2_b=*/step_exit_gl2_flush)) return -1.0;
                if (!spin_wait_gtt_seq(&slot->seq_verify_done, t_ver, 500'000'000u) ||
                    !hetero_wait(result)) {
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
            if (!dump_logits_path.empty() && !dump_logits_rows(d_xf16->gpu_va, 16)) return 1;
            int exact_matches = 0;
            for (int m = 0; m < 16; ++m) {
                if (slot->argmax[m] == gen_ids[static_cast<size_t>(m + 1)]) ++exact_matches;
            }
            std::cout << "  [VERIFY16] Argmax vs " << (dflash2_on ? "DFlash2" : "M=1 AR")
                      << ": " << exact_matches << "/16"
                      << " (first=" << first_ms << " ms)\n";
            if (exact_matches < 16) {
                std::cout << "    ref :";
                for (int m = 0; m < 16; ++m) std::cout << " " << gen_ids[static_cast<size_t>(m + 1)];
                std::cout << "\n    got :";
                for (int m = 0; m < 16; ++m) std::cout << " " << slot->argmax[m];
                std::cout << "\n";
            }

            const auto first_ids = std::to_array(slot->argmax);
            // Benchmark 11 rounds, report median & min
            std::vector<double> times;
            times.reserve(11);
            for (int r = 0; r < 11; ++r) {
                const double ms = run_verify16();
                if (ms < 0.0) return 1;
                if (!std::equal(first_ids.begin(), first_ids.end(), slot->argmax)) {
                    std::cerr << "[FAIL] M=16 replay changed argmax at repeat " << r + 1 << "\n";
                    return 1;
                }
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            std::cout << "  [VERIFY16] 11 rounds: median=" << times[5]
                      << " ms/r | min=" << times.front() << " ms/r | max=" << times.back()
                      << " ms/r (HIP baseline=46.17 ms/r)\n";
            if (profile_v16 && prof_ts_host && !prof_spans.empty()) {
                const uint64_t total_ticks = prof_ts_host[prof_t_end] - prof_ts_host[prof_t_start];
                const double ticks_per_ms = total_ticks > 0 ? (static_cast<double>(total_ticks) / times[5]) : 100000.0;
                std::map<std::string, std::pair<uint64_t, int>> agg;
                uint64_t sum_ticks = 0;
                for (const auto& sp : prof_spans) {
                    const uint64_t dt = (prof_ts_host[sp.idx1] >= prof_ts_host[sp.idx0])
                                            ? (prof_ts_host[sp.idx1] - prof_ts_host[sp.idx0]) : 0ull;
                    agg[sp.name].first += dt;
                    agg[sp.name].second += 1;
                    sum_ticks += dt;
                }
                std::vector<std::tuple<uint64_t, std::string, int>> rows;
                for (const auto& [k, v] : agg) rows.emplace_back(v.first, k, v.second);
                std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
                std::cout << "  [PROFILE-V16] GPU clock=" << (ticks_per_ms / 1000.0) << " MHz | total="
                          << times[5] << " ms (covered=" << (100.0 * static_cast<double>(sum_ticks) / static_cast<double>(std::max<uint64_t>(1, total_ticks))) << "%)\n";
                for (const auto& [ticks, name, cnt] : rows) {
                    const double ms = static_cast<double>(ticks) / ticks_per_ms;
                    const double pct = 100.0 * static_cast<double>(ticks) / static_cast<double>(std::max<uint64_t>(1, total_ticks));
                    std::cout << "    " << name << " (x" << cnt << "): " << ms << " ms (" << pct << "%, " << (ms * 1000.0 / cnt) << " us/call)\n";
                }
            }
        }

        if (profile_df2 && dflash2_on) df2_engine.print_draft_profile();
#ifdef STRATA_KFD_HAS_CUDA_SM86
        if (hetero_on) {
            const uint64_t nl = hetero_rt.total_layers_run();
            std::cout << "  [HETERO 2GPU STATS] layers=" << nl
                      << " | nv_avg=" << (nl ? hetero_rt.total_nv_ms() / static_cast<double>(nl) : 0.0) << " ms/layer"
                      << " | wait_in_avg=" << (nl ? hetero_rt.total_wait_in_ms() / static_cast<double>(nl) : 0.0) << " ms/layer"
                      << " | completed_nv_h2d_bytes=" << hetero_rt.nv_h2d_bytes_completed()
                      << " | completed_nv_d2h_bytes=" << hetero_rt.nv_d2h_bytes_completed()
                      << " | omitted_tail_layers=" << hetero_rt.omitted_relay_layers_completed()
                      << " | omitted_relay_bytes=" << hetero_rt.omitted_relay_bytes_completed()
                      << " | amd_vram=" << (static_cast<double>(drv.vram_used_bytes()) / (1024.0 * 1024.0)) << " MiB"
                      << " | nv_vram=" << (static_cast<double>(hetero_rt.nv_vram_used_bytes()) / (1024.0 * 1024.0)) << " MiB\n";
        }
#endif
        const int dec_n = static_cast<int>(gen_ids.size()) - 1;
        std::cout << "  Prefill: " << prompt_ids.size() << " tok in " << gen.pre_ms << " ms ("
                  << (gen.pre_ms > 0.0 ? static_cast<double>(prompt_ids.size()) * 1000.0 / gen.pre_ms : 0.0) << " tok/s)\n";
        std::cout << "  Decode : " << dec_n << " tok in " << gen.dec_ms << " ms ("
                  << (gen.dec_ms > 0.0 ? static_cast<double>(dec_n) * 1000.0 / gen.dec_ms : 0.0) << " tok/s, "
                  << (dec_n ? gen.dec_ms / static_cast<double>(dec_n) : 0.0) << " ms/tok)\n";
        std::cout << "  Token IDs:";
        for (size_t i = 0; i < std::min<size_t>(gen_ids.size(), 24); ++i) std::cout << " " << gen_ids[i];
        std::cout << "\n";

        if (bench_ids) { std::cout << "[BENCH GENERATED IDS] "; bench::write_ids(std::cout,gen_ids); std::cout << '\n'; }
        if (bench_rounds) { std::cout << "[BENCH ROUND BINS] "; bench::write_bins(std::cout,gen.trace.bins()); std::cout << '\n'; }
        if (chat) std::cout << "  Finish : " << (gen.stopped_eos ? "stop" : "length") << "\n";
        const std::string decoded = tok.decode(gen_ids, /*include_special=*/false);
        std::cout << "  Output : " << decoded << "\n";

        if (!dump_logits_path.empty()) {
            std::ofstream ofs(dump_logits_path, std::ios::binary | std::ios::trunc);
            if (!ofs) {
                std::cerr << "[FAIL] Cannot open --dump-logits output: " << dump_logits_path << "\n";
                return 1;
            }
            const int32_t hdr[2] = {V, dumped_rows};
            ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(dumped_logits.data()),
                      static_cast<std::streamsize>(dumped_logits.size() * sizeof(float)));
            ofs.close();
            if (!ofs) {
                std::cerr << "[FAIL] Incomplete --dump-logits file: " << dump_logits_path << "\n";
                return 1;
            }
            std::cout << "  [DUMP-LOGITS] Wrote " << dumped_rows << " rows x " << V
                      << " vocab to " << dump_logits_path << "\n";
        }
    }

    if (pf_receipt_on && pf_receipt.valid()) {
        const auto cnt=pf_receipt.count();
        std::cout << "[STRATA FLAG] STRATA_KFD_PF_CU_TAIL selected=" << cnt.selected
                  << " eligible=" << cnt.eligible << "\n";
    }
    // Quiesce host snapshots and retire hardware queues BEFORE freeing
    // the buffers they reference (including checkpoint and shared layers).
    const bool snapshot_idle=snapshot_worker.wait_idle();
    if(!snapshot_idle)park_error=true;
#ifdef STRATA_KFD_HAS_CUDA_SM86
    // Final fence for all modes, including batch/server, before publishing
    // a cumulative logical-payload receipt. Do not certify a failed run.
    if (hetero_on && !hetero_rt.wait_step_done()) park_error=true;
#endif
    if(!drv.destroy_queue(*sq_res))park_error=true;
    if(!drv.destroy_queue(*cq_res))park_error=true;
    df2_engine.destroy();
#ifdef STRATA_KFD_HAS_CUDA_SM86
    hetero_rt.destroy();
    if (!hetero_rt.cleanup_complete()) park_error=true;
#endif
    if (swa_ckpt_buf.size) drv.free_buffer(swa_ckpt_buf);
    if (sys_prefix_buf.size) drv.free_buffer(sys_prefix_buf);
    if (dump_logits_buf.size) drv.free_buffer(dump_logits_buf);
    if (dump_ib_buf.size) drv.free_buffer(dump_ib_buf);
    dump_arena.destroy(drv);
    if (d_hs_meta.size) drv.free_buffer(d_hs_meta);
    if (d_hs_bmax.size) drv.free_buffer(d_hs_bmax);
    if (d_hs_w3.size) drv.free_buffer(d_hs_w3);
    if (d_pf_btoks.size) drv.free_buffer(d_pf_btoks);
    if (d_rotg4_split.size) drv.free_buffer(d_rotg4_split);
    drv.free_buffer(*layer_buf);
    if (kv2bit_slab.size) drv.free_buffer(kv2bit_slab);
    if (pf_prof_ts_buf.size) drv.free_buffer(pf_prof_ts_buf);
    if (prof_ts_buf.size) drv.free_buffer(prof_ts_buf);
    if (tree32_mode && gtt_tree32_buf.size) drv.free_buffer(gtt_tree32_buf);
    if (snapshot_idle&&parked_kv.size)drv.free_buffer(parked_kv);
    arena.destroy(drv);
    reg.destroy(drv);
    // This is an explicit-owner snapshot before driver destruction, not an
    // assertion that process RSS or all driver allocations reached zero.
    finish_memory_phase("cleanup");
#ifdef STRATA_KFD_HAS_CUDA_SM86
    if (hetero_on && !park_error && !drv.cleanup_failed() && hetero_rt.completed_jobs()>0) {
        std::cerr<<"[HETERO 2GPU RECEIPT] scope="<<(serve_mode?"serve":!batch_jsonl_path.empty()?"batch":"single")
                 <<" completed_steps="<<hetero_rt.completed_jobs()
                 <<" completed_nv_h2d_bytes="<<hetero_rt.nv_h2d_bytes_completed()
                 <<" completed_nv_d2h_bytes="<<hetero_rt.nv_d2h_bytes_completed()
                 <<" omitted_tail_layers="<<hetero_rt.omitted_relay_layers_completed()
                 <<" omitted_relay_bytes="<<hetero_rt.omitted_relay_bytes_completed()<<"\n";
        if (hetero_on && cuda_ffn::ampere_opt_in(std::getenv("STRATA_KFD_HETERO_GEN3_COST")))
            std::cout<<"[HETERO FFN LOGICAL] completed_rx_mirror_bytes="<<hetero_rt.amd_ffn_mirror_bytes_completed()
                     <<" completed_rx_read_bytes="<<hetero_rt.amd_ffn_read_bytes_completed()
                     <<" (logical FFN row ranges, not PCIe counters)\n";
    }
#endif
    if(!skip_repack&&!park_error&&!drv.cleanup_failed()&&completed_m1_ffn_steps&&
       m1_ffn.fused_iq3+m1_ffn.fused_block32+m1_ffn.separate==L) {
        if(m1_attn.qg_pairs+m1_attn.qg_separate==L&&
           m1_attn.o_packed+m1_attn.o_half_direct+m1_attn.o_cast==L)
            std::cerr<<"[KFD ATTENTION EXECUTION] scope=full_M1_stream_including_replays completed_steps="
                <<completed_m1_ffn_steps<<" qg_pair_layers="<<m1_attn.qg_pairs
                <<" qg_separate_wire="<<m1_attn.separate_wire<<" qg_separate_no_compatible_pair="<<m1_attn.separate_symbol
                <<" independent_k_v_layers="<<L<<" o_packed_combine="<<m1_attn.o_packed
                <<" o_half_combine="<<m1_attn.o_half_direct<<" o_separate_cast_or_pack="<<m1_attn.o_cast
                <<" lm_amd_rows="<<lm->amd_rows<<" lm_cuda_rows="<<lm->cuda_rows<<"\n";
        std::cerr<<"[KFD FFN EXECUTION] scope=full_M1_stream_including_replays"
            <<" completed_steps="<<completed_m1_ffn_steps
            <<" amd_iq3_fused_layers_per_step="<<m1_ffn.fused_iq3
            <<" amd_block32_fused_layers_per_step="<<m1_ffn.fused_block32
            <<" amd_separate_layers_per_step="<<m1_ffn.separate
            <<" separate_reason=no_selected_compatible_fused_route"
            <<" cuda_layers_per_step="<<(hetero_on?L:0)<<"\n";
    }
    return park_error||drv.cleanup_failed()?1:0;
#endif
}
