#pragma once

#include "kfd_df2_wave_bc.hpp"
#include "kfd_model_contract.hpp"
#include "kfd_native_projection_manifest.hpp"
#include "kfd_pf64_prefill.hpp"
#include "kfd_driver.hpp"
#include "kfd_sdma_pipeline.hpp"
#include "kfd_hsaco_registry.hpp"
#include "pm4_ib_engine.hpp"
#include "vram_allocator.hpp"
#include "glimmer_weight_loader.hpp"
#include "glimmer_quant_dequant.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <span>
#include <tuple>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

namespace strata::kfd {

// ============================================================================
// Pure 0-HIP / 0-ROCr DFlash-2 Speculative Drafter + ACE Async Context Queue
// Targets dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf on RX 7800 XT (gfx1101)
// ============================================================================

struct alignas(8) Df2RmsNormBatchedF16Args {
    uint64_t d_in;
    uint64_t d_w;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  H;
    float    eps;
};

struct alignas(8) Df2GemmWmmaQ4kArgs {
    uint64_t d_w;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
    float    output_mult;
    float    softcap;
};

struct alignas(8) Df2GemmWmmaQ4kQkvM16Args {
    uint64_t d_wq;
    uint64_t d_wk;
    uint64_t d_wv;
    uint64_t d_x_f16;
    uint64_t d_yq;
    uint64_t d_yk;
    uint64_t d_yv;
    int32_t  M;
    int32_t  Nq;
    int32_t  Nk;
    int32_t  Nv;
    int32_t  K;
};

struct alignas(8) Df2GemmWmmaQ4kFusedGuSiluArgs {
    uint64_t d_w_gate;
    uint64_t d_w_up;
    uint64_t d_x_f16;
    uint64_t d_out_f16;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) Df2GemmWmmaBf16Args {
    uint64_t d_w_bf16;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
};

struct alignas(8) Df2SlicedHeadArgs {
    uint64_t d_w;
    uint64_t d_x_f16;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
    int32_t  pad;
    uint64_t d_tiles;
};
static_assert(sizeof(Df2SlicedHeadArgs) == 48 && offsetof(Df2SlicedHeadArgs, d_tiles) == 40);

struct alignas(8) Df2ConvS0Vec4Args {
    uint64_t d_x_f32;
    uint64_t d_dyn_f32;
    uint64_t d_base_f32;
    uint64_t d_out_f16;
    int32_t  M;
    int32_t  H;
};

struct alignas(8) Df2ConvS0Vec4SplitKArgs {
    uint64_t d_x_f32;
    uint64_t d_dyn_part_f32;
    uint64_t d_dyn_out_f32;
    uint64_t d_base_f32;
    uint64_t d_out_f16;
    int32_t  M;
    int32_t  H;
};

struct alignas(8) Df2ConvS1ResRmsNormArgs {
    uint64_t d_x_f32;
    uint64_t d_dyn_f32;
    uint64_t d_base_f32;
    uint64_t d_res_f32;
    uint64_t d_w_next;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    int32_t  M;
    int32_t  H;
    float    eps;
};

struct alignas(8) Df2KvInject5Pod {
    uint64_t k_in[5];
    uint64_t v_in[5];
    uint64_t k_norm[5];
    uint64_t k_ring[5];
    uint64_t v_ring[5];
};
static_assert(sizeof(Df2KvInject5Pod) == 200);

struct alignas(8) Df2InjectKv5LayersArgs {
    Df2KvInject5Pod pod;
    int32_t         start_pos;
    int32_t         kv_cap;
    int32_t         is_neox;
    float           neg_log2_theta_div64;
    float           eps;
};
static_assert(sizeof(Df2InjectKv5LayersArgs) == 224);

struct alignas(8) Df2QkNormRopeBatchedArgs {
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

struct alignas(8) Df2BidirAttnGqa4Args {
    uint64_t d_q;
    uint64_t d_k_blk;
    uint64_t d_v_blk;
    uint64_t d_k_ring;
    uint64_t d_v_ring;
    uint64_t d_out_f16;
    int32_t  M;
    int32_t  ctx_len;
    int32_t  swa_window;
    int32_t  kv_cap;
    uint64_t d_ctx_len_ptr;
};

struct alignas(8) Df2TopK16PartArgs {
    uint64_t d_logits;
    int32_t  V;
    int32_t  pad0;
    uint64_t d_part_val;
    uint64_t d_part_idx;
};

struct alignas(8) Df2TopK16MergeArgs {
    uint64_t d_part_val;
    uint64_t d_part_idx;
    uint64_t d_top16_val;
    uint64_t d_top16_idx;
    uint64_t d_tiles;
};
static_assert(sizeof(Df2TopK16MergeArgs) == 40 && offsetof(Df2TopK16MergeArgs, d_tiles) == 32);

struct alignas(8) Df2DynamicTopKMergeArgs {
    uint64_t part_val,part_idx,top_val,top_idx,tiles;
    uint32_t parts,pad{};
};
static_assert(offsetof(Df2DynamicTopKMergeArgs,parts)==40&&sizeof(Df2DynamicTopKMergeArgs)==48);
struct alignas(8) Df2SelectorWalkArgs {
    uint64_t d_top16_val;
    uint64_t d_top16_idx;
    uint64_t d_gate_f32;
    uint64_t d_pred_cb_bf16;
    uint64_t d_succ_cb_bf16;
    int32_t  anchor_tok;
    int32_t  M_slots;
    int32_t  rank;
    int32_t  use_selector;
    uint64_t d_out_draft_toks;
    uint64_t d_anchor_ptr;
};

struct alignas(8) Df2AdaptiveTree16Args {
    uint64_t d_top16_val;
    uint64_t d_top16_idx;
    uint64_t d_gate_f32;
    uint64_t d_pred_cb_bf16;
    uint64_t d_succ_cb_bf16;
    uint64_t d_anchor_ptr;
    uint64_t d_out_draft_toks;
    uint64_t d_tree_tokens;
    uint64_t d_tree_parent;
    uint64_t d_tree_depth;
    uint64_t d_tree_masks;
    uint64_t d_tree_meta;
    uint64_t d_suffix;
    int32_t  M_slots;
    int32_t  rank;
    float    p_lock;
    float    ext_gamma;
};
static_assert(sizeof(Df2AdaptiveTree16Args) == 120);


class Df2KfdEngine {
public:
    static constexpr int32_t kNumLayers     = 5;
    static constexpr int32_t kBlockSize     = Df2ContextProjection::block_rows;
    static constexpr int32_t kSwaWindow     = Df2ContextProjection::window;
    static constexpr int32_t kMaskTokenId   = 201818;
    static constexpr int32_t kSelectorRank  = 256;
    static constexpr int32_t kFfnInter      = 19968;
    static constexpr int32_t kTopKParts     = 64;
    static constexpr float   kRopeTheta     = 500000.0f;
    static constexpr float   kEps           = 1.0e-5f;

    struct LayerVram {
        uint64_t wq{0}, wk{0}, wv{0}, wo{0};
        uint64_t ffn_gate{0}, ffn_up{0}, ffn_down{0};
        uint32_t qt_wq{12u}, qt_wk{12u}, qt_wv{12u}, qt_wo{12u};
        uint32_t qt_ffn_gate{12u}, qt_ffn_up{12u}, qt_ffn_down{12u};
        uint64_t attn_norm{0}, ffn_norm{0}, q_norm{0}, k_norm{0};
        uint64_t attn_conv_base{0}, attn_conv_proj{0};
        uint64_t ffn_conv_base{0}, ffn_conv_proj{0};
        uint32_t qt_attn_conv_proj{30u}, qt_ffn_conv_proj{30u};
        uint64_t k_ring{0}, v_ring{0};
    };

    using RepackFn = std::function<bool(uint64_t w_va, uint32_t qt, int32_t N, int32_t K, uint64_t bytes)>;
    // Optional default-OFF load-time path: upload each repacked drafter
    // matrix chunk into a temp slot and run its Tile-SOA kernel directly into
    // the final slab (no final-slab upload + copy-back round trip).
    using StreamRepackFn = std::function<bool(const uint8_t* src, uint64_t dst_va,
                                             uint32_t qt, int32_t N, int32_t K,
                                             uint64_t bytes)>;

    template <class StagingRing>
    bool load_and_repack(KfdDriver& drv,
                         pm4::ComputeRing& main_cq_ring,
                         GttControlSlot* gtt_slot,
                         uint64_t gtt_gpu_va,
                         uint64_t target_out_w_va,
                         uint64_t target_tok_embd_va,
                         uint64_t d_btaps_f16_va,
                         int32_t V,
                         int32_t H,
                         const std::string& df2_path,
                         StagingRing& staging,
                         const RepackFn& repack_fn,
                         uint32_t target_tok_embd_qt = 21u,
                         std::string_view target_model_name = {},
                         uint32_t target_max_context = 0u,
                         int32_t target_out_w_rows = 0,
                         bool inspect_from_mapping = false,
                         StreamRepackFn stream_repack = {},
                         uint64_t upload_max_gap = 0,
                         bool direct_vram_load = false,
                         bool stage_stream_copy = false,
                         uint32_t stage_copy_threads = 1u,
                         uint64_t* direct_vram_bytes = nullptr) {
        drv_ = &drv;
        main_cq_ = &main_cq_ring;
        slot_ = gtt_slot;
        gtt_va_ = gtt_gpu_va;
        target_out_w_va_ = target_out_w_va;
        target_tok_embd_va_ = target_tok_embd_va;
        target_tok_embd_qt_ = target_tok_embd_qt;
        d_btaps_f16_va_ = d_btaps_f16_va;
        V_ = V;
        V_out_w_ = (target_out_w_rows > 0 && target_out_w_rows <= V) ? target_out_w_rows : V;
        H_ = H;

        // 1. Load DFlash-2 GGUF (pure C++, 0 HIP) & upload single VRAM slab
        std::string err;
        glimmer::loader::MappedGgufFile mapped;
        if (!mapped.open(df2_path, true, &err)) {
            std::cerr << "[FAIL] Df2KfdEngine MappedGgufFile::open: " << err << "\n";
            return false;
        }
        if (glimmer::loader::gguf_prefetch_enabled(std::getenv("STRATA_KFD_GGUF_PREFETCH"))) {
            (void)mapped.prefetch_willneed();
        }
        glimmer::loader::GlimmerModelWeightMap wmap;
        if (!wmap.load_from_mapped(std::move(mapped), glimmer::loader::ArtifactKind::kDFlash2Drafter,
                                   err, inspect_from_mapping)) {
            std::cerr << "[FAIL] Df2KfdEngine load_from_mapped: " << err << "\n";
            return false;
        }
        if (const uint32_t df_ctx = wmap.summary.dflash_context_length;
            df_ctx && target_max_context && df_ctx < target_max_context) {
            std::cerr << "[KFD DF2] configured draft context (" << df_ctx
                      << ") below target context (" << target_max_context
                      << "); target verification remains exact.\n";
        }
        (void)target_model_name; // Names do not establish graph compatibility.
        const auto& df_config = wmap.summary.parsed_dflash;
        if (df_config.block_size != kBlockSize || df_config.selector_rank != kSelectorRank ||
            df_config.conv_kernel_size != glimmer::DFlash2Config::kConvKernelSize ||
            df_config.selector_top_k != glimmer::DFlash2Config::kSelectorTopK) {
            std::cerr << "[FAIL] Df2 GGUF graph geometry differs from native block/conv/selector ABI\n";
            return false;
        }
        const auto enabled=[](const char* n){const char* v=std::getenv(n);return v&&std::string_view(v)=="1";};
        const bool convert_bf16=enabled("STRATA_KFD_DF2_BF16_CONVERSION");
        const bool q6_value_down=enabled("STRATA_KFD_DF2_Q6_VALUE_DOWN");
        const bool generated_staging=enabled("STRATA_KFD_DF2_GENERATED_STAGING")&&!direct_vram_load;
        using Kind = Df2MatrixLayout::Kind;
        using Upload = Df2MatrixLayout::Upload;
        struct PlanEntry {
            const glimmer::loader::LoadedTensorView* tv;
            uint64_t* out_va;
            Df2MatrixLayout layout;
            Upload upload;
        };
        std::vector<PlanEntry> plan;
        plan.reserve(6 + 15 * kNumLayers);
        Df2SlabLayout slab;
        auto add_t = [&](const std::string& n, uint64_t* out_va, Df2MatrixLayout layout,
                         uint32_t* out_qt = nullptr, uint32_t fused_gate_qt = 0) -> bool {
            const auto* tv = wmap.find(n);
            if (!tv) {
                std::cerr << "[FAIL] Df2 missing tensor: " << n << "\n";
                return false;
            }
            const uint32_t qt = static_cast<uint32_t>(tv->ggml_type);
            const auto upload = layout.upload(tv->dims, qt, fused_gate_qt,convert_bf16,q6_value_down);
            if (upload == Upload::Invalid) {
                std::cerr << "[FAIL] Df2 incompatible tensor " << n << " (ggml_type=" << qt;
                if (layout.kind == Kind::F32) std::cerr << ", expected " << layout.rows * layout.cols << " floats";
                else std::cerr << ", expected dims=[" << layout.cols << ", " << layout.rows << "]";
                if (fused_gate_qt) std::cerr << ", expected gate type=" << fused_gate_qt;
                std::cerr << ")\n";
                return false;
            }
            if (out_qt) *out_qt = upload == Upload::ExpandBf16 ? 30u : qt;
            const auto off=slab.append(qt,tv->byte_size,upload);
            if(!off)return false;
            *out_va=*off;
            plan.push_back({tv, out_va, layout, upload});
            return true;
        };

        const Df2MatrixLayout norm{1, H, Kind::F32};
        const Df2MatrixLayout head_norm{1, 128, Kind::F32};
        const Df2MatrixLayout base{4, H, Kind::F32};
        const Df2MatrixLayout codebook{V, kSelectorRank, Kind::Codebook};
        const Df2MatrixLayout conv{1664, H, Kind::Projection};
        if (!add_t("fc.weight", &w_fc_, {H, 5 * H}, &qt_fc_) ||
            !add_t("enc.output_norm.weight", &w_enc_norm_, norm) ||
            !add_t("output_norm.weight", &w_out_norm_, norm) ||
            !add_t("selector_hidden.weight", &w_sel_hidden_, {kSelectorRank, H, Kind::Projection}, &qt_sel_hidden_) ||
            !add_t("selector_predecessor.weight", &w_sel_pred_, codebook) ||
            !add_t("selector_successor.weight", &w_sel_succ_, codebook)) return false;

        for (int l = 0; l < kNumLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto& lv = layers_[static_cast<size_t>(l)];
            if (!add_t(p + "attn_q.weight", &lv.wq, {4096, H}, &lv.qt_wq) ||
                !add_t(p + "attn_k.weight", &lv.wk, {1024, H}, &lv.qt_wk) ||
                !add_t(p + "attn_v.weight", &lv.wv, {1024, H, Kind::ValueOrDown}, &lv.qt_wv) ||
                !add_t(p + "attn_output.weight", &lv.wo, {H, 4096}, &lv.qt_wo) ||
                !add_t(p + "ffn_gate.weight", &lv.ffn_gate, {kFfnInter, H}, &lv.qt_ffn_gate) ||
                !add_t(p + "ffn_up.weight", &lv.ffn_up, {kFfnInter, H}, &lv.qt_ffn_up, lv.qt_ffn_gate) ||
                !add_t(p + "ffn_down.weight", &lv.ffn_down, {H, kFfnInter, Kind::ValueOrDown}, &lv.qt_ffn_down) ||
                !add_t(p + "attn_norm.weight", &lv.attn_norm, norm) ||
                !add_t(p + "ffn_norm.weight", &lv.ffn_norm, norm) ||
                !add_t(p + "attn_q_norm.weight", &lv.q_norm, head_norm) ||
                !add_t(p + "attn_k_norm.weight", &lv.k_norm, head_norm) ||
                !add_t(p + "attn_conv_base", &lv.attn_conv_base, base) ||
                !add_t(p + "attn_conv_proj.weight", &lv.attn_conv_proj, conv, &lv.qt_attn_conv_proj) ||
                !add_t(p + "ffn_conv_base", &lv.ffn_conv_base, base) ||
                !add_t(p + "ffn_conv_proj.weight", &lv.ffn_conv_proj, conv, &lv.qt_ffn_conv_proj)) return false;
        }

        // Reuse the target model's double-buffered SDMA upload. With direct
        // VRAM load the slab is mapped once and every written byte goes
        // through the host mapping before repack; otherwise the SDMA path
        // writes the GPU-only slab. No initial zero fill is needed because
        // every payload byte is overwritten before use.
        const auto slab_sz=slab.bytes;
        auto wslab = drv.alloc_buffer(MemoryDomain::VramData, slab_sz,
                                      /*cpu_map=*/direct_vram_load,
                                      abi::kGpuPageSize, false,
                                      /*zero_init=*/false);
        if (!wslab) {
            std::cerr << "[FAIL] Df2 weight VRAM alloc (" << (slab_sz >> 20) << " MiB): "
                      << wslab.error().message << "\n";
            return false;
        }
        weight_slab_ = *wslab;
        auto* slab_host = static_cast<uint8_t*>(weight_slab_.host_ptr);
        auto direct_write = [&](uint64_t dst_va, const void* src, uint64_t bytes) -> bool {
            if (!slab_host || dst_va < weight_slab_.gpu_va) return false;
            const uint64_t offset = dst_va - weight_slab_.gpu_va;
            if (bytes > weight_slab_.size || offset > weight_slab_.size - bytes) return false;
            if (!direct_copy_bytes_to_vram(slab_host + offset, src, bytes,
                                           stage_stream_copy, stage_copy_threads,
                                           /*publish=*/false)) {
                return false;
            }
            if (direct_vram_bytes) *direct_vram_bytes += bytes;
            return true;
        };
        std::vector<uint16_t> q8_bf16_chunk;
        const char* direct_expand_env=std::getenv("STRATA_KFD_DF2_DIRECT_BF16_EXPAND");
        const bool direct_expand=direct_vram_load&&slab_host&&direct_expand_env&&std::string_view(direct_expand_env)=="1";
        const bool use_stream_repack = static_cast<bool>(stream_repack);
        double stream_repack_ms = 0.0;
        for (auto& entry : plan) {
            *entry.out_va += weight_slab_.gpu_va;
            if (use_stream_repack && entry.upload == Upload::Repack) {
                const auto st0 = std::chrono::steady_clock::now();
                if (!stream_repack(static_cast<const uint8_t*>(entry.tv->host_ptr),
                                   *entry.out_va, static_cast<uint32_t>(entry.tv->ggml_type),
                                   entry.layout.rows, entry.layout.cols, entry.tv->byte_size)) {
                    std::cerr << "[FAIL] Df2 stream repack upload failed\n";
                    return false;
                }
                stream_repack_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - st0).count();
            } else if (entry.upload == Upload::ExpandBf16) {
                const auto qt=static_cast<uint32_t>(entry.tv->ggml_type);
                const auto wire=*df2_bf16_wire(qt);
                const size_t total_blocks=static_cast<size_t>(entry.tv->byte_size/wire.input_bytes);
                const auto* src_bytes=static_cast<const uint8_t*>(entry.tv->host_ptr);
                const auto generate=[&](void* dst,uint64_t off,uint64_t blocks) {
                    auto* out=static_cast<uint16_t*>(dst);
                    const auto* src=src_bytes+off*wire.input_bytes;
                    if(qt==8u) {
                        df2_dequant_q8_0_blocks_to_bf16(src,out,blocks);
                    } else if(qt==12u) {
                        std::array<float,256> decoded{};
                        for(uint64_t i=0;i<blocks;++i) {
                            if(!glimmer::quant::dequantize_row_q4_k(src+i*144,decoded.data(),256))return false;
                            for(size_t j=0;j<256;++j) out[i*256+j]=df2_f32_to_bf16_rne(decoded[j]);
                        }
                    } else {
                        for(uint64_t i=0;i<blocks;++i) {
                            float v;
                            if(qt==0u)std::memcpy(&v,src+i*4,4);
                            else v=df2_fp16_to_f32(glimmer::quant::read_le_u16(src+i*2));
                            out[i]=df2_f32_to_bf16_rne(v);
                        }
                    }
                    return true;
                };
                if(generated_staging) {
                    if(!staging.upload_generated(*entry.out_va,total_blocks,wire.output_bytes(),
                                                 alignof(uint16_t),generate))return false;
                    continue;
                }
                const size_t chunk_blocks= (1u<<20)/wire.output_bytes();
                const size_t scratch_count=std::min(total_blocks,chunk_blocks)*wire.elements;
                if(!direct_expand&&q8_bf16_chunk.size()<scratch_count)q8_bf16_chunk.resize(scratch_count);
                uint64_t dst_va=*entry.out_va;
                for(size_t off=0;off<total_blocks;off+=chunk_blocks) {
                    const size_t nb=std::min(chunk_blocks,total_blocks-off);
                    const uint64_t bytes=nb*wire.output_bytes();
                    bool uploaded=false;
                    if(direct_expand) {
                        const uint64_t offset=dst_va-weight_slab_.gpu_va;
                        if(dst_va>=weight_slab_.gpu_va&&bytes<=weight_slab_.size&&
                           offset<=weight_slab_.size-bytes&&!(offset&1u)) {
                            uploaded=generate(slab_host+offset,off,nb);
                            if(uploaded&&direct_vram_bytes)*direct_vram_bytes+=bytes;
                        }
                    } else if(generate(q8_bf16_chunk.data(),off,nb)) {
                        uploaded=direct_vram_load
                            ? direct_write(dst_va,q8_bf16_chunk.data(),bytes)
                            : staging.upload_tensor(q8_bf16_chunk.data(),dst_va,bytes,upload_max_gap);
                    }
                    if(!uploaded) {
                        std::cerr << "[FAIL] Df2 BF16 conversion upload failed\n";
                        return false;
                    }
                    dst_va+=bytes;
                }
            } else {
                const bool uploaded = direct_vram_load
                    ? direct_write(*entry.out_va, entry.tv->host_ptr, entry.tv->byte_size)
                    : staging.upload_tensor(entry.tv->host_ptr, *entry.out_va,
                                            entry.tv->byte_size, upload_max_gap);
                if (!uploaded) {
                    std::cerr << "[FAIL] Df2 weight upload failed\n";
                    return false;
                }
            }
        }
        // Publish all CPU-mapped drafter slab writes once before any reader.
        if (direct_vram_load) flush_cpu_vram_writes(weight_slab_.host_ptr);
        if (!direct_vram_load && !staging.flush_all()) {
            std::cerr << "[FAIL] Df2 weight upload timeout before repack\n";
            return false;
        }

        // Reuse the checked N and K, including quantized conv and selector projections.
        if (use_stream_repack) {
            repack_ms_ = stream_repack_ms;
        } else {
            auto rp0 = std::chrono::steady_clock::now();
            for (const auto& entry : plan) {
                if (entry.upload != Upload::Repack) continue;
                if (!repack_fn(*entry.out_va, static_cast<uint32_t>(entry.tv->ggml_type),
                               entry.layout.rows, entry.layout.cols, entry.tv->byte_size)) return false;
            }
            auto rp1 = std::chrono::steady_clock::now();
            repack_ms_ = std::chrono::duration<double, std::milli>(rp1 - rp0).count();
        }
        slab_sz_ = slab_sz;
        return true;
    }

    bool build_ibs(HsacoRegistry& reg, KernargArena& arena, unsigned attn_threads,
                   int32_t draft_vocab_limit, std::span<const int32_t> prompt_ids, uint32_t live_bound,
                   pm4::StaticIB* tree_commit = nullptr,
                   bool profile_df2 = false, bool host_tree32 = false,
                   uint64_t tap_bytes = 0, uint32_t target_slack = 0,
                   const KfdBuffer* prefill_workspace = nullptr, int prefill_rows = 0,
                   bool zero_init_ib = true,
                   std::string_view hsaco_dir = {},bool single_tap_lease=false) {
        KfdDriver& drv = *drv_;
        const int32_t V_out = V_out_w_;
        const int32_t V_draft=effective_draft_vocab(V_out,draft_vocab_limit);
        const char* dynamic_flag=std::getenv("STRATA_KFD_DF2_DYNAMIC_TOPK");
        const bool dynamic_requested=dynamic_flag&&std::string_view(dynamic_flag)=="1";
        const auto old_plan=draft_dynamic_topk_plan(static_cast<uint32_t>(V_draft),false);
        auto topk_plan=draft_dynamic_topk_plan(static_cast<uint32_t>(V_draft),dynamic_requested);
        if(!topk_plan||!old_plan){
            std::cerr<<"[FAIL] DFlash-2 top16 geometry cannot cover this vocabulary\n";return false;
        }
        const elf::ResolvedKernel* dynamic_part=nullptr;
        const elf::ResolvedKernel* dynamic_merge=nullptr;
        if(topk_plan->dynamic){
            constexpr const char* module="glimmer_df2_dynamic_topk_gfx1101.gfx1101.hsaco";
            if(!hsaco_dir.empty()&&reg.load_file(drv,std::string(hsaco_dir)+"/"+module)){
                dynamic_part=reg.find_in_module(module,"glimmer_df2_dynamic_topk_part_kernel");
                dynamic_merge=reg.find_in_module(module,"glimmer_df2_dynamic_topk_merge_kernel");
            }
            const auto valid=[](const elf::ResolvedKernel* k,uint32_t abi_min,uint32_t abi_max){
                return k&&k->wave32&&!k->private_segment_fixed_size&&
                    k->kernarg_size>=abi_min&&k->kernarg_size<=abi_max;
            };
            if(!valid(dynamic_part,sizeof(Df2TopK16PartArgs),sizeof(Df2TopK16PartArgs)+sizeof(elf::Cov5ImplicitArgs))||
               !valid(dynamic_merge,44u,sizeof(Df2DynamicTopKMergeArgs)+sizeof(elf::Cov5ImplicitArgs))||
               dynamic_merge->group_segment_fixed_size+topk_plan->merge_lds_bytes>abi::kGfx1101LdsMaxBytes){
                if(old_plan->dynamic||drv.cleanup_failed()){
                    std::cerr<<"[FAIL] Exact full-vocab DFlash-2 top16 requires the matching dynamic topk HSACO; rebuild glimmer_hsaco_offline\n";
                    return false;
                }
                std::cerr<<"[WARN] Dynamic top16 optional module unavailable; using exact legacy top16\n";
                topk_plan=old_plan;
            }else std::cout<<"[KFD DF2] dynamic top16 parts="<<topk_plan->parts
                             <<" chunk="<<topk_plan->chunk<<" merge_lds="<<topk_plan->merge_lds_bytes<<"\n";
        }
        const int32_t H = H_;
        const uint64_t target_out_w_va = target_out_w_va_;
        const uint64_t target_tok_embd_va = target_tok_embd_va_;
        const uint64_t d_btaps_f16_va = d_btaps_f16_va_;
        const uint64_t slab_sz = slab_sz_;

        // Resolve all DFlash-2 .hsaco kernels (all Wave32, 0 B scratch)
        const auto embedding=native_embedding_format(target_tok_embd_qt_,H);
        const auto* k_embd=embedding?reg.find_in_module(kNativeQ8.dependency_hsaco,embedding->symbol,true):nullptr;
        const auto* k_rms_f16   = reg.find("26rmsnorm_batched_f16_kernelEPKfS4_PfPtif.kd");
        const auto* k_q4k       = reg.find("20gemm_wmma_q4k_kernelILi1ELb1ELb1ELb0ELi128E");
        const auto* k_q4k_qkv4  = reg.find("28gemm_wmma_q4k_qkv_m16_kernelILb1ELi4ELb0ELb1EEEv");
        const auto* k_q4k_qkv2  = reg.find("28gemm_wmma_q4k_qkv_m16_kernelILb1ELi2ELb0ELb0EEEv");
        const auto* k_q4k_gu    = reg.find("34gemm_wmma_q4k_fused_gu_silu_kernelILb1ELb1EEEv");
        const auto* k_q8_0      = reg.find("df2_gemm_wmma_q8_0_tile16_kernel");
        const auto* k_q8_0_kv2  = reg.find("df2_gemm_wmma_q8_0_tile16_kv_m16_kernel");
        const auto* k_q8_0_qkv4 = reg.find("df2_gemm_wmma_q8_0_tile16_qkv_m16_kernel");
        const auto* k_q8_0_gu   = reg.find("df2_gemm_wmma_q8_0_tile16_fused_gu_silu_kernel");
        const auto* k_bf16      = reg.find("21gemm_wmma_bf16_kernelEPKtS4_Pfiii.kd");
        const auto* k_q6k       = reg.find("df2_q6k_sliced_kernel");
        const auto* k_q6_vd     = reg.find("31gemm_wmma_q6k_tile16_f16_kernelILi1E");
        const auto* k_conv_s0   = reg.find("27df2_conv_s0_vec4_f16_kernelEPKfS3_S3_Ptii.kd");
        const auto* k_conv_s0_sk4 = reg.find("34df2_conv_s0_vec4_f16_splitk_kernelILi4E");
        const auto* k_conv_s1   = reg.find("34df2_conv_s1_res_rmsnorm_f16_kernelEPKfS3_S3_PfS3_S4_Ptiif.kd");
        const auto* k_conv_s1_sk2 = reg.find("41df2_conv_s1_res_rmsnorm_f16_splitk_kernelILi2E");
        const auto* k_conv_s1_sk4 = reg.find("41df2_conv_s1_res_rmsnorm_f16_splitk_kernelILi4E");
        const auto* k_inj5      = reg.find("28df2_inject_kv_5layers_kernelENS1_16Df2KvInject5ArgsEiiiff.kd");
        const auto* k_qk_b      = reg.find("34qknorm_rope_kvstore_batched_kernelEPfS3_PKfS5_S5_PtS6_iiiiiiffPKiS5_S5_i.kd");
        const auto* k_bidir     = reg.find(attn_threads == 32 ? "26df2_bidir_attn_gqa4_kernelILi1E"
                                                           : "26df2_bidir_attn_gqa4_kernelILi4E");
        const auto* k_topk_p8   = reg.find("27df2_topk16_part_vec4_kernelILi8EEEv");
        const auto* k_topk_p13  = reg.find("27df2_topk16_part_vec4_kernelILi13EEEv");
        const auto* k_topk_p16  = reg.find("27df2_topk16_part_vec4_kernelILi16EEEv");
        const auto* k_topk_mrg  = reg.find("df2_topk16_merge_tiles_kernel");
        const auto* k_topk_sorted=reg.find("df2_topk16_sorted_head_wave_kernel");
        const char* sorted_flag=std::getenv("STRATA_GLIMMER_DF2_SORTED_MERGE");
        const bool sorted_requested=sorted_flag && std::strcmp(sorted_flag,"1")==0;
        const bool sorted_merge=!topk_plan->dynamic&&sorted_requested && k_topk_sorted && k_topk_sorted->wave32 &&
            !k_topk_sorted->private_segment_fixed_size && !k_topk_sorted->group_segment_fixed_size &&
            k_topk_sorted->kernarg_size==sizeof(Df2TopK16MergeArgs);
        if(sorted_requested && !sorted_merge&&!topk_plan->dynamic) {
            std::cerr << "[WARN] Sorted-head top16 needs the spill-free gfx1101 HSACO; using legacy merge\n";
        } else if(sorted_merge) {
            std::cout << "[KFD DF2] sorted-head wave top16 merge active\n";
        }
        const auto* k_sel_w32   = reg.find("33df2_selector_walk_w32_vec8_kernelEPKfPKiS3_PKtS7_iiiiPiS5_.kd");
        const auto* k_adapt_t16 = reg.find("df2_adaptive_tree16_suffix_kernel");
        if (tree_commit && (!k_adapt_t16 || k_adapt_t16->private_segment_fixed_size != 0u)) {
            std::cerr << "[FAIL] Rebuild glimmer_hsaco_offline for the suffix-aware tree ABI\n";
            return false;
        }
        const auto values=draft_topk_values_per_thread(static_cast<int32_t>(topk_plan->chunk));
        const auto* legacy_part=values==8?k_topk_p8:values==13?k_topk_p13:k_topk_p16;
        const auto* legacy_merge=sorted_merge?k_topk_sorted:k_topk_mrg;
        auto pick_lin = [&](uint32_t qt) -> const elf::ResolvedKernel* {
            return qt == 8u ? k_q8_0 : (qt==12u ? k_q4k : nullptr);
        };
        auto pick_vd=[&](uint32_t qt) {
            if(qt!=14u)return pick_lin(qt);
            return native_repacker_compatible(k_q6_vd,offsetof(gfx1101::GemmWmmaTile16Args,K)+sizeof(int32_t))
                ? k_q6_vd : nullptr;
        };
        auto emit_vd=[&](pm4::StaticIB& ib,uint32_t qt,uint64_t w,uint64_t x,uint64_t y,
                         int32_t m,int32_t n,int32_t k,uint32_t planes) {
            const auto* kernel=pick_vd(qt);
            return kernel && df2_emit_value_or_down(qt,w,x,y,m,n,k,planes,[&](const auto& args) {
                return bool(HsacoRegistry::emit_kernel(ib,arena,drv,*kernel,uint32_t((n+63)/64),
                    1u,planes,128u,1u,1u,args));
            });
        };
        auto pick_projection = [&](uint32_t qt) {
            return qt==30u?k_bf16:pick_lin(qt);
        };
        auto pick_kv2 = [&](const auto& lv) -> const elf::ResolvedKernel* {
            if(lv.qt_wk!=lv.qt_wv)return nullptr;
            return lv.qt_wk==8u?k_q8_0_kv2:(lv.qt_wk==12u?k_q4k_qkv2:nullptr);
        };
        auto pick_qkv4 = [&](const auto& lv) -> const elf::ResolvedKernel* {
            if(lv.qt_wq!=lv.qt_wk||lv.qt_wk!=lv.qt_wv)return nullptr;
            return lv.qt_wq==8u?k_q8_0_qkv4:(lv.qt_wq==12u?k_q4k_qkv4:nullptr);
        };
        auto pick_gu = [&](const auto& lv) -> const elf::ResolvedKernel* {
            if(lv.qt_ffn_gate!=lv.qt_ffn_up)return nullptr;
            return lv.qt_ffn_gate==8u?k_q8_0_gu:(lv.qt_ffn_gate==12u?k_q4k_gu:nullptr);
        };
        if (!embedding || !native_embedding_kernel_compatible(*embedding,k_embd) || !k_rms_f16 ||
            !k_q6k || (!k_conv_s0&&!k_conv_s0_sk4) ||
            (!k_conv_s1&&(!k_conv_s1_sk2||!k_conv_s1_sk4)) || !k_inj5 || !k_qk_b ||
            !k_bidir || (!topk_plan->dynamic&&(!legacy_part||!legacy_merge)) || (!tree_commit&&!k_sel_w32) ||
            !pick_lin(qt_fc_) || !pick_projection(qt_sel_hidden_)) {
            std::cerr << "[FAIL] Df2KfdEngine: missing required DFlash-2 .hsaco symbol\n";
            return false;
        }
        for(const auto& lv:layers_) {
            if(!pick_projection(lv.qt_attn_conv_proj)||!pick_projection(lv.qt_ffn_conv_proj)||
               !pick_lin(lv.qt_wo)||!pick_vd(lv.qt_ffn_down)||(lv.qt_ffn_down==14u&&!k_conv_s1)||!pick_gu(lv)||
               (!pick_kv2(lv)&&(!pick_lin(lv.qt_wk)||!pick_vd(lv.qt_wv)))||
               (!pick_qkv4(lv)&&(!pick_lin(lv.qt_wq)||!pick_lin(lv.qt_wk)||!pick_vd(lv.qt_wv)))) {
                std::cerr<<"[FAIL] Df2 .hsaco missing decoder for selected physical projection\n";
                return false;
            }
        }

        bool scratch_failed = false;
        auto alloc_v = [&](uint64_t bytes, bool map = false, bool exec = false) -> uint64_t {
            if (scratch_failed) return 0ull;
            auto r = drv.alloc_buffer(MemoryDomain::VramData, bytes, map,
                                      abi::kGpuPageSize, exec, zero_init_ib);
            if (!r) {
                scratch_failed = true;
                std::cerr << "[FAIL] Df2 scratch allocation failed (" << bytes << " bytes)\n";
                return 0ull;
            }
            scratch_bufs_.push_back(*r);
            return r->gpu_va;
        };
        const uint64_t d_g_f32     = alloc_v(static_cast<uint64_t>(kBlockSize) * H * 4);
        const uint64_t d_g_f16     = alloc_v(static_cast<uint64_t>(kBlockSize) * H * 2);
        const Df2ContextProjection projection{host_tree32};
        const uint64_t d_ctx_k     = alloc_v(projection.offset(kNumLayers));
        const uint64_t d_ctx_v     = alloc_v(projection.offset(kNumLayers));
        // Prefill drains ACE before the first draft. Verification projects
        // only the first 16 rows, which stay outside the borrowed range.
        // Keep context buffers and the persistent tile map separate.
        auto workspace = Df2DraftWorkspace::after_verify(d_btaps_f16_va,
            tree_commit && !host_tree32 ? tap_bytes : 0);
        const auto alloc_draft = [&](uint64_t bytes) -> uint64_t {
            if (const auto addr = workspace.take(bytes)) return addr;
            return alloc_v(bytes);
        };
        const uint64_t d_h         = alloc_draft(static_cast<uint64_t>(kBlockSize) * H * 4);
        const uint64_t d_norm      = alloc_draft(static_cast<uint64_t>(kBlockSize) * H * 4);
        const uint64_t d_norm_f16  = alloc_draft(static_cast<uint64_t>(kBlockSize) * H * 2);
        const uint64_t d_dyn       = alloc_draft(static_cast<uint64_t>(kBlockSize) * 1664 * 4);
        const char* reuse_flag=std::getenv("STRATA_KFD_DF2_REUSE_SCRATCH");
        const bool reuse=reuse_flag&&std::string_view(reuse_flag)=="1";
        const Df2TransientPlan phase(kBlockSize,H,kFfnInter,k_conv_s0_sk4!=nullptr,
                                    k_conv_s1_sk2!=nullptr,k_conv_s1_sk4!=nullptr);
        const uint64_t shared_proj=reuse?alloc_draft(phase.proj_bytes):0;
        const uint64_t d_dyn_part=reuse?(phase.dyn_part?shared_proj:0):
            alloc_draft(4ull*static_cast<uint64_t>(kBlockSize)*1664*4);
        const uint64_t d_conv_f16=alloc_draft(static_cast<uint64_t>(kBlockSize)*H*2);
        const uint64_t shared_attention=reuse?alloc_draft(phase.phase_bytes):0;
        const uint64_t q_bytes=uint64_t(kBlockSize)*4096*4,kv_bytes=uint64_t(kBlockSize)*1024*4;
        const uint64_t d_q=reuse?shared_attention:alloc_draft(q_bytes);
        const uint64_t d_k=reuse?shared_attention+q_bytes:alloc_draft(kv_bytes);
        const uint64_t d_v=reuse?shared_attention+q_bytes+kv_bytes:alloc_draft(kv_bytes);
        const uint64_t d_attn_f16=reuse?shared_attention+q_bytes+2*kv_bytes:
            alloc_draft(static_cast<uint64_t>(kBlockSize)*4096*2);
        const uint64_t d_proj=reuse?shared_proj:alloc_draft(4ull*static_cast<uint64_t>(kBlockSize)*H*4);
        const uint64_t d_ffn_f16=reuse?shared_attention:alloc_draft(static_cast<uint64_t>(kBlockSize)*kFfnInter*2);
        // A single prompt can bake an identity map into the IB as nullptr.
        // Batch/serve build the IB before reading prompts. Both the sliced
        // head and the top-k merge must use the same per-request indices.
        const bool per_request = prompt_ids.empty() && V_draft < V_out;
        const auto tiles = draft_tiles(V_out, V_draft, prompt_ids);
        uint64_t d_tiles = 0;
        if (per_request || !tiles.empty()) {
            const auto count = static_cast<size_t>(V_draft / 16);
            const auto bytes = count * sizeof(int32_t);
            d_tiles = alloc_v(bytes, true);
            if (!d_tiles) return false;
            auto* dst = static_cast<int32_t*>(scratch_bufs_.back().host_ptr);
            if (per_request) {
                request_tiles_ = {dst, count};
                request_tile_publication_.reset();
            } else {
                std::memcpy(dst, tiles.data(), bytes);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                (void)*static_cast<const volatile int32_t*>(dst);
            }
        }
        const uint64_t d_logits = alloc_draft(static_cast<uint64_t>(kBlockSize - 1) * V_draft * 4);
        const uint64_t d_sel_gate  = alloc_draft(static_cast<uint64_t>(kBlockSize - 1) * kSelectorRank * 4);
        const uint64_t d_part_v    = alloc_draft(static_cast<uint64_t>(kBlockSize-1)*topk_plan->parts*16*4);
        const uint64_t d_part_i    = alloc_draft(static_cast<uint64_t>(kBlockSize-1)*topk_plan->parts*16*4);
        // Only tree32 consumes raw top-16 on the host. Reuse the dead norm
        // scratch for the on-device merge and selector after the final FFN.
        if (scratch_failed || kBlockSize * H * sizeof(float) < sizeof(slot_->top_scores) + sizeof(slot_->top_ids))
            return false;
        const uint64_t d_top16_v = host_tree32 ? gtt_va_ + offsetof(GttControlSlot, top_scores) : d_norm;
        const uint64_t d_top16_i = host_tree32 ? gtt_va_ + offsetof(GttControlSlot, top_ids)
                                               : d_norm + sizeof(slot_->top_scores);

        // The server must use this exact ring when deciding whether a
        // previous answer can be regenerated without a full prefill.
        const uint64_t reclaimed=reuse?(4ull*kBlockSize*1664*4+4ull*kBlockSize*H*4+
            phase.attention_phase+phase.ffn-phase.phase_bytes-phase.proj_bytes):0;
        // Single-shot leasing is a capacity win only. Keep the existing
        // ring geometry, also when the independent scratch-reuse flag is on.
        const auto slack_owner=single_tap_lease?Df2DraftWorkspace{}:workspace;
        ring_ = plan_window_kv(live_bound, kSwaWindow, slack_owner.slack(target_slack,reclaimed));
        const auto ring = ring_;
        const uint64_t per_kv = static_cast<uint64_t>(ring.capacity) * 8 * 128 * sizeof(uint16_t);
        auto kv = drv.alloc_buffer(MemoryDomain::VramData, per_kv * 2ull * kNumLayers, false);
        if (!kv) return false;
        kv_slab_ = *kv;
        for (int l = 0; l < kNumLayers; ++l) {
            layers_[static_cast<size_t>(l)].k_ring = kv_slab_.gpu_va + static_cast<uint64_t>(l * 2) * per_kv;
            layers_[static_cast<size_t>(l)].v_ring = kv_slab_.gpu_va + static_cast<uint64_t>(l * 2 + 1) * per_kv;
        }

        constexpr uint32_t ctx_bytes = 64u << 10;
        auto b_ctx1   = drv.alloc_buffer(MemoryDomain::VramData, ctx_bytes, true,
                                         abi::kGpuPageSize, true, zero_init_ib);
        auto b_ctx16  = drv.alloc_buffer(MemoryDomain::VramData, host_tree32 ? 2 * ctx_bytes : ctx_bytes,
                                         true, abi::kGpuPageSize, true, zero_init_ib);
        auto b_draft  = drv.alloc_buffer(MemoryDomain::VramData, 256u << 10, true,
                                         abi::kGpuPageSize, true, zero_init_ib);
        if (!b_ctx1 || !b_ctx16 || !b_draft) {
            std::cerr << "[FAIL] Df2 IB VRAM alloc failed\n";
            return false;
        }
        ib_ctx1_buf_  = *b_ctx1;
        ib_ctx16_buf_ = *b_ctx16;
        ib_draft_buf_ = *b_draft;

        // 5. Create 2nd KFD Compute Queue (ACE async context queue!)
        auto ace_res = drv.create_compute_queue(65536u, 7u);
        if (!ace_res) {
            std::cerr << "[FAIL] Df2 ACE create_compute_queue: " << ace_res.error().message << "\n";
            return false;
        }
        ace_q_ = *ace_res;
        ace_ring_ = ace_q_.as_compute_ring();

        const float neg_log2_theta_div64 = -std::log2(kRopeTheta) * (1.0f / 64.0f);

        // 6. Build ib_ctx1 (L=1 prefill commit) & ib_ctx16 (L=16 ACE overlapped commit)
        const auto* fc32 = reg.find("20gemm_wmma_q4k_kernelILi2ELb1ELb1ELb0ELi128E");
        auto build_ctx_ib = [&](pm4::StaticIB& ib, int32_t L, uint32_t first_row = 0,
                                WideContext* wide = nullptr) -> bool {
            const Df2PrefillProjection layout{L};
            const uint64_t fc_out = wide ? prefill_workspace->gpu_va : d_g_f32;
            const uint64_t norm = wide ? fc_out + layout.norm_offset() : d_g_f16;
            ib.emit_intra_chain_barrier();
            // fc.weight: [H, 5*H] Q4_K or Q8_0 * d_btaps_f16[L, 5*H] -> d_g_f32[L, H]
            const uint64_t taps = d_btaps_f16_va + static_cast<uint64_t>(first_row) * 5 * H * sizeof(uint16_t);
            if ((wide || L == kBlockSize) && first_row == 0) {
                static_assert(offsetof(Df2GemmWmmaQ4kArgs, d_x_f16) == 8u,
                              "Df2GemmWmmaQ4kArgs::d_x_f16 layout mismatch");
                uint8_t* kp=arena.peek_next_host_ptr<Df2GemmWmmaQ4kArgs>();
                if(!kp)return false;
                (wide ? wide->taps : p_ctx16_btaps_va_) = reinterpret_cast<uint64_t*>(kp + offsetof(Df2GemmWmmaQ4kArgs, d_x_f16));
            }
            if (!HsacoRegistry::emit_kernel(
                ib, arena, drv, *(wide ? fc32 : pick_lin(qt_fc_)), static_cast<uint32_t>((H + 63) / 64),
                wide ? static_cast<uint32_t>(L / 32) : 1u, 1u, 128u, 1u, 1u,
                Df2GemmWmmaQ4kArgs{w_fc_, taps, fc_out, L, H, 5 * H, 1.0f, 0.0f})) return false;
            ib.emit_intra_chain_barrier();
            // enc.output_norm -> d_g_f16[L, H]
            if (!HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_rms_f16, static_cast<uint32_t>(L), 1u, 1u, 256u, 1u, 1u,
                Df2RmsNormBatchedF16Args{fc_out, w_enc_norm_, 0ull, norm, H, kEps})) return false;
            ib.emit_intra_chain_barrier();

            // 5-layer K+V projections (Q4_K or Q8_0 fused K+V, or separate if mixed)
            Df2KvInject5Pod pod{};
            const uint32_t kv_grid = ((1024u + 31u) / 32u) * 2u; // 64 CTAs (bn=2 -> 64 threads)
            for (int l = 0; l < kNumLayers; ++l) {
                const auto& lv = layers_[static_cast<size_t>(l)];
                const uint64_t kl = wide ? fc_out + layout.k_offset(l) : d_ctx_k + projection.offset(l, first_row);
                const uint64_t vl = wide ? fc_out + layout.v_offset(l) : d_ctx_v + projection.offset(l, first_row);
                if (const auto* k_kv2=pick_kv2(lv)) {
                    for (int sub = 0; sub < L; sub += kBlockSize) {
                        const auto in = norm + sub * Df2PrefillProjection::norm_bytes;
                        const auto off = sub * Df2PrefillProjection::kv_bytes;
                        if (!HsacoRegistry::emit_kernel(
                            ib, arena, drv, *k_kv2, kv_grid, 1u, 1u, 64u, 1u, 1u,
                            Df2GemmWmmaQ4kQkvM16Args{0ull, lv.wk, lv.wv, in, 0ull, kl + off, vl + off,
                                                    std::min(L, kBlockSize), 0, 1024, 1024, H})) return false;
                    }
                } else {
                    if (!HsacoRegistry::emit_kernel(
                        ib, arena, drv, *pick_lin(lv.qt_wk), static_cast<uint32_t>((1024 + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                        Df2GemmWmmaQ4kArgs{lv.wk, d_g_f16, kl, L, 1024, H, 1.0f, 0.0f})) return false;
                    if (!emit_vd(ib,lv.qt_wv,lv.wv,norm,vl,L,1024,H,1))return false;
                }
                pod.k_in[l]   = kl;
                pod.v_in[l]   = vl;
                pod.k_norm[l] = lv.k_norm;
                pod.k_ring[l] = lv.k_ring;
                pod.v_ring[l] = lv.v_ring;
            }
            ib.emit_intra_chain_barrier();

            if (tree_commit && L == kBlockSize) {
                // Verification needs the target argmax before injection. Row
                // prefill already knows the path, so ACE can run both in one IB.
                if (first_row != 0) {
                    ib.finalize();
                    return true; // Tree32 injects both halves together.
                }
                ib_ctx16_ = ib.finalized_prefix();
                const auto* inject = reg.find("27df2_inject_tree_path_kernel");
                if (!inject) return false;
                struct InjectPath {
                    Df2KvInject5Pod layers;
                    uint64_t pos, nodes, count;
                    int32_t cap;
                    float theta, eps;
                };
                static_assert(offsetof(InjectPath, eps) + 4 == 236);
                const InjectPath args{pod, gtt_va_ + offsetof(GttControlSlot, pos),
                    gtt_va_ + offsetof(GttControlSlot, accepted),
                    gtt_va_ + offsetof(GttControlSlot, accepted_len),
                    ring.capacity, neg_log2_theta_div64, kEps};
                for (auto* dst : {tree_commit, &ib}) {
                    if (!HsacoRegistry::emit_kernel(*dst, arena, drv, *inject,
                            8u, 16u, 5u, 64u, 1u, 1u, args)) return false;
                }
                ib.finalize();
                return true;
            }

            // Single 5-layer KV inject kernel; save host pointer to start_pos in GTT KernargArena!
            uint8_t* karg_base=arena.peek_next_host_ptr<Df2InjectKv5LayersArgs>();
            if(!karg_base)return false;
            auto& out_start_pos_ptr = wide ? wide->position : (L == 1 ? p_ctx1_start_pos_ : p_ctx16_start_pos_);
            out_start_pos_ptr = reinterpret_cast<int32_t*>(karg_base + offsetof(Df2InjectKv5LayersArgs, start_pos));
            if (!HsacoRegistry::emit_kernel(
                ib, arena, drv, *k_inj5, 8u, static_cast<uint32_t>(L), 5u, 64u, 1u, 1u,
                Df2InjectKv5LayersArgs{pod, 0, ring.capacity, /*is_neox=*/1, neg_log2_theta_div64, kEps})) return false;
            ib.finalize();
            return true;
        };

        constexpr uint32_t ctx_dw = ctx_bytes / sizeof(uint32_t);
        ib_ctx1_  = pm4::StaticIB{static_cast<uint32_t*>(ib_ctx1_buf_.host_ptr), ib_ctx1_buf_.gpu_va, 0u, ctx_dw};
        ib_ctx16_rows_ = pm4::StaticIB{static_cast<uint32_t*>(ib_ctx16_buf_.host_ptr), ib_ctx16_buf_.gpu_va, 0u, ctx_dw};
        if (!build_ctx_ib(ib_ctx1_, 1) || !build_ctx_ib(ib_ctx16_rows_, kBlockSize)) return false;
        if (!tree_commit) ib_ctx16_ = ib_ctx16_rows_;
        if (host_tree32) {
            ib_ctx16_upper_ = pm4::StaticIB{ib_ctx16_.cpu_ptr + ctx_dw, ib_ctx16_.gpu_va + ctx_bytes, 0u, ctx_dw};
            if (!tree_commit || !build_ctx_ib(ib_ctx16_upper_, kBlockSize, kBlockSize)) return false;
        }

        // Build wide prefill streams in unused quarters of the scalar IB
        // allocation. Only the staggered Q4_K M=32 FC preserves M=16's
        // column grid and K order. The fused KV kernels stay M=16.
        if (prefill_workspace && qt_fc_ == 12u && fc32 && !fc32->kernarg_preload &&
            !fc32->private_segment_fixed_size && !k_inj5->kernarg_preload &&
            std::all_of(layers_.begin(), layers_.end(), [&](const auto& layer) {
                return pick_kv2(layer)!=nullptr;
            })) {
            wide_limit_ = Df2PrefillProjection::limit(prefill_rows, prefill_workspace->size);
            constexpr uint32_t slice = ctx_dw / 4;
            // At most 43 dispatches (FC, RMS, 8 * 5 KV, inject) and four barriers.
            static_assert(43 * 64 + 4 * 16 + 7 <= slice);
            if (ib_ctx1_.size_dw > slice) return false;
            for (int rows = 32; rows <= wide_limit_; rows *= 2) {
                const auto index = std::countr_zero(unsigned(rows)) - 5;
                auto& stream = wide_ctx_[index];
                const auto offset = (index + 1) * slice;
                stream.ib = pm4::StaticIB{ib_ctx1_.cpu_ptr + offset, ib_ctx1_.gpu_va + 4ull * offset, 0u, slice};
                if (!build_ctx_ib(stream.ib, rows, 0, &stream)) return false;
            }
        }

        // 7. Build ib_draft16 (5-layer DFlash-2 Draft + Q6_K LM-Head + Top16 + Selector Walk)
        profile_df2_ = profile_df2;
        if (profile_df2_) {
            auto pres = drv.alloc_buffer(MemoryDomain::GttCoherent, 8u << 10, true);
            if (!pres) return false;
            df2_prof_buf_ = *pres;
            df2_prof_host_ = static_cast<uint64_t*>(df2_prof_buf_.host_ptr);
        }
        auto dp_mark = [&]() -> uint32_t {
            if (!profile_df2_ || df2_prof_slot_ >= 1020u) return 0u;
            const uint32_t s = df2_prof_slot_++;
            ib_draft_.emit_gpu_timestamp(df2_prof_buf_.gpu_va + static_cast<uint64_t>(s) * 8ull);
            return s;
        };
        auto dp_rec = [&](const char* name, uint32_t i0, uint32_t i1) {
            if (profile_df2_) df2_prof_spans_.push_back({name, i0, i1});
        };

        ib_draft_ = pm4::StaticIB{static_cast<uint32_t*>(ib_draft_buf_.host_ptr), ib_draft_buf_.gpu_va, 0u, (256u << 10) / 4u};
        const uint64_t btoks_va      = gtt_va_ + offsetof(GttControlSlot, btoks);
        const uint64_t draft_toks_va = gtt_va_ + offsetof(GttControlSlot, draft_toks);
        const uint64_t pos_va        = gtt_va_ + offsetof(GttControlSlot, pos);
        const uint64_t anchor_va     = gtt_va_ + offsetof(GttControlSlot, token_id);

        ib_draft_.emit_intra_chain_barrier();
        df2_prof_t0_ = dp_mark();
        uint32_t dp_cur = df2_prof_t0_;
        // Draft and target use the same raw source layout but the draft
        // never applies the target's weightless embedding normalization.
        if (!with_native_embedding_args(*embedding,target_tok_embd_va,btoks_va,d_h,
                kBlockSize,H,false,kEps,[&](const auto& args) {
                    return static_cast<bool>(HsacoRegistry::emit_kernel(
                        ib_draft_,arena,drv,*k_embd,kBlockSize,1u,1u,256u,1u,1u,args));
                })) return false;
        ib_draft_.emit_intra_chain_barrier();
        // Layer 0 attn_norm -> d_norm, d_norm_f16
        if (!HsacoRegistry::emit_kernel(
            ib_draft_, arena, drv, *k_rms_f16, kBlockSize, 1u, 1u, 256u, 1u, 1u,
            Df2RmsNormBatchedF16Args{d_h, layers_[0].attn_norm, d_norm, d_norm_f16, H, kEps})) return false;
        ib_draft_.emit_intra_chain_barrier();
        { uint32_t t1 = dp_mark(); dp_rec("embd+norm0", dp_cur, t1); dp_cur = t1; }

        const uint32_t conv_s0_gx = static_cast<uint32_t>((((H + 3) / 4) + 255) / 256);
        const uint32_t qkv_gx = ((4096u + 63u) / 64u) + ((1024u + 63u) / 64u) + ((1024u + 63u) / 64u);
        const uint32_t bf16_sk = k_conv_s0_sk4 ? 4u : 1u;
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lv = layers_[static_cast<size_t>(l)];
            // Attn conv_proj (BF16 or Q8_0/Q4_K Tile16: Split-K=4 -> 104 WGs with 4-wave s_X LDS) + fused conv_s0_splitk
            if (lv.qt_attn_conv_proj == 8u || lv.qt_attn_conv_proj == 12u) {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *pick_lin(lv.qt_attn_conv_proj),
                    static_cast<uint32_t>((1664 + 63) / 64), 1u, bf16_sk, 128u, 1u, 1u,
                    Df2GemmWmmaQ4kArgs{lv.attn_conv_proj, d_norm_f16, (bf16_sk > 1u ? d_dyn_part : d_dyn),
                                       kBlockSize, 1664, H, 1.0f, 0.0f})) return false;
            } else {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_bf16, static_cast<uint32_t>((1664 + 63) / 64), 1u, bf16_sk, 128u, 1u, 1u,
                    Df2GemmWmmaBf16Args{lv.attn_conv_proj, d_norm_f16, (bf16_sk > 1u ? d_dyn_part : d_dyn), kBlockSize, 1664, H})) return false;
            }
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec(lv.qt_attn_conv_proj == 8u ? "conv_proj_q8_0" : "conv_proj_bf16", dp_cur, t1); dp_cur = t1; }
            if (bf16_sk > 1u) {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_conv_s0_sk4, conv_s0_gx, kBlockSize, 1u, 256u, 1u, 1u,
                    Df2ConvS0Vec4SplitKArgs{d_norm, d_dyn_part, d_dyn, lv.attn_conv_base, d_conv_f16, kBlockSize, H})) return false;
            } else {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_conv_s0, conv_s0_gx, kBlockSize, 1u, 256u, 1u, 1u,
                    Df2ConvS0Vec4Args{d_norm, d_dyn, lv.attn_conv_base, d_conv_f16, kBlockSize, H})) return false;
            }
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("conv_s0", dp_cur, t1); dp_cur = t1; }

            // Fused Q+K+V Q4_K or Q8_0 WMMA (4-wave 128t s_X LDS)
            if (const auto* k_qkv4=pick_qkv4(lv)) {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_qkv4, qkv_gx, 1u, 1u, 128u, 1u, 1u,
                    Df2GemmWmmaQ4kQkvM16Args{
                        lv.wq, lv.wk, lv.wv, d_conv_f16, d_q, d_k, d_v, kBlockSize, 4096, 1024, 1024, H})) return false;
            } else {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *pick_lin(lv.qt_wq), static_cast<uint32_t>((4096 + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                    Df2GemmWmmaQ4kArgs{lv.wq, d_conv_f16, d_q, kBlockSize, 4096, H, 1.0f, 0.0f})) return false;
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *pick_lin(lv.qt_wk), static_cast<uint32_t>((1024 + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                    Df2GemmWmmaQ4kArgs{lv.wk, d_conv_f16, d_k, kBlockSize, 1024, H, 1.0f, 0.0f})) return false;
                if (!emit_vd(ib_draft_,lv.qt_wv,lv.wv,d_conv_f16,d_v,kBlockSize,1024,H,1))return false;
            }
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec(lv.qt_wq == 8u ? "qkv_q8_0" : "qkv_q4k", dp_cur, t1); dp_cur = t1; }

            // QK-Norm + NeoX RoPE (32 Q + 8 KV = 40 heads, pos from GttControlSlot::pos)
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *k_qk_b, 40u, kBlockSize, 1u, 64u, 1u, 1u,
                Df2QkNormRopeBatchedArgs{
                    d_q, d_k, d_v, lv.q_norm, lv.k_norm, 0ull, 0ull,
                    0, 32, 8, ring.capacity, /*apply_rope=*/1, /*is_neox=*/1,
                    neg_log2_theta_div64, kEps, pos_va, 0ull, 0ull, 0})) return false;
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("qk_rope", dp_cur, t1); dp_cur = t1; }

            // Bidirectional GQA-4 Attention over [ctx_ring(0..pos-1) | block(0..15)]
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *k_bidir, 32u, kBlockSize, 1u, attn_threads, 1u, 1u,
                Df2BidirAttnGqa4Args{
                    d_q, d_k, d_v, lv.k_ring, lv.v_ring, d_attn_f16,
                    kBlockSize, 0, ring.window, ring.capacity, pos_va})) return false;
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("bidir_attn", dp_cur, t1); dp_cur = t1; }

            // O-proj (Q4_K or Q8_0, Split-K=2 -> 208 WGs) + fused conv_s1 + residual + ffn_norm
            const uint32_t df2_sk_o = k_conv_s1_sk2 ? 2u : 1u;
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *pick_lin(lv.qt_wo), static_cast<uint32_t>((H + 63) / 64), 1u, df2_sk_o, 128u, 1u, 1u,
                Df2GemmWmmaQ4kArgs{lv.wo, d_attn_f16, d_proj, kBlockSize, H, 4096, 1.0f, 0.0f})) return false;
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec(lv.qt_wo == 8u ? "o_proj_q8_0" : "o_proj_q4k", dp_cur, t1); dp_cur = t1; }
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *(df2_sk_o == 2u ? k_conv_s1_sk2 : k_conv_s1), kBlockSize, 1u, 1u, 256u, 1u, 1u,
                Df2ConvS1ResRmsNormArgs{
                    d_proj, d_dyn, lv.attn_conv_base, d_h, lv.ffn_norm, d_norm, d_norm_f16,
                    kBlockSize, H, kEps})) return false;
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("conv_s1", dp_cur, t1); dp_cur = t1; }

            // FFN conv_proj (BF16 or Q8_0/Q4_K Tile16: Split-K=4 -> 104 WGs with 4-wave s_X LDS) + fused conv_s0_splitk
            if (lv.qt_ffn_conv_proj == 8u || lv.qt_ffn_conv_proj == 12u) {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *pick_lin(lv.qt_ffn_conv_proj),
                    static_cast<uint32_t>((1664 + 63) / 64), 1u, bf16_sk, 128u, 1u, 1u,
                    Df2GemmWmmaQ4kArgs{lv.ffn_conv_proj, d_norm_f16, (bf16_sk > 1u ? d_dyn_part : d_dyn),
                                       kBlockSize, 1664, H, 1.0f, 0.0f})) return false;
            } else {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_bf16, static_cast<uint32_t>((1664 + 63) / 64), 1u, bf16_sk, 128u, 1u, 1u,
                    Df2GemmWmmaBf16Args{lv.ffn_conv_proj, d_norm_f16, (bf16_sk > 1u ? d_dyn_part : d_dyn), kBlockSize, 1664, H})) return false;
            }
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec(lv.qt_ffn_conv_proj == 8u ? "conv_proj_q8_0" : "conv_proj_bf16", dp_cur, t1); dp_cur = t1; }
            if (bf16_sk > 1u) {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_conv_s0_sk4, conv_s0_gx, kBlockSize, 1u, 256u, 1u, 1u,
                    Df2ConvS0Vec4SplitKArgs{d_norm, d_dyn_part, d_dyn, lv.ffn_conv_base, d_conv_f16, kBlockSize, H})) return false;
            } else {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_conv_s0, conv_s0_gx, kBlockSize, 1u, 256u, 1u, 1u,
                    Df2ConvS0Vec4Args{d_norm, d_dyn, lv.ffn_conv_base, d_conv_f16, kBlockSize, H})) return false;
            }
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("conv_s0", dp_cur, t1); dp_cur = t1; }

            // Fused FFN Gate+Up+SiLU (Q4_K or Q8_0: 4-wave s_X LDS) -> d_ffn_f16
            const auto* k_gu = pick_gu(lv);
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *k_gu, static_cast<uint32_t>((kFfnInter + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                Df2GemmWmmaQ4kFusedGuSiluArgs{
                    lv.ffn_gate, lv.ffn_up, d_conv_f16, d_ffn_f16, kBlockSize, kFfnInter, H})) return false;
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec(lv.qt_ffn_gate == 8u ? "ffn_gu_q8_0" : "ffn_gu_q4k", dp_cur, t1); dp_cur = t1; }

            // FFN Down (Q4_K or Q8_0, Split-K=4 -> 416 WGs) + fused conv_s1 + residual + next layer norm (or output_norm)
            const uint32_t df2_sk_dn=df2_down_planes(lv.qt_ffn_down,k_conv_s1_sk4!=nullptr);
            if(!emit_vd(ib_draft_,lv.qt_ffn_down,lv.ffn_down,d_ffn_f16,d_proj,kBlockSize,H,kFfnInter,df2_sk_dn))return false;
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec(lv.qt_ffn_down==14u?"ffn_down_q6k":lv.qt_ffn_down == 8u ? "ffn_down_q8_0" : "ffn_down_q4k", dp_cur, t1); dp_cur = t1; }
            const bool has_next = (l + 1 < kNumLayers);
            const uint64_t next_norm_va = has_next ? layers_[static_cast<size_t>(l + 1)].attn_norm : w_out_norm_;
            const uint64_t next_norm_f32 = has_next ? d_norm : 0ull;
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *(df2_sk_dn == 4u ? k_conv_s1_sk4 : k_conv_s1), kBlockSize, 1u, 1u, 256u, 1u, 1u,
                Df2ConvS1ResRmsNormArgs{
                    d_proj, d_dyn, lv.ffn_conv_base, d_h, next_norm_va, next_norm_f32, d_norm_f16,
                    kBlockSize, H, kEps})) return false;
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("conv_s1", dp_cur, t1); dp_cur = t1; }
        }

        // Draft Head: M_slots = 15 (slots 1..15 at d_norm_f16 + H*2)
        constexpr int32_t kMSlots = kBlockSize - 1;
        const uint64_t slots_f16_va = d_norm_f16 + static_cast<uint64_t>(H) * 2ull;
        {
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *k_q6k, static_cast<uint32_t>((V_draft + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                Df2SlicedHeadArgs{target_out_w_va, slots_f16_va, d_logits, kMSlots, V_draft, H, 0, d_tiles})) return false;
            // 2) Selector hidden gate (BF16 or Q8_0/Q4_K Tile16) -> d_sel_gate[15, 256] (runs concurrently with LM-Head!)
            if (qt_sel_hidden_ == 8u || qt_sel_hidden_ == 12u) {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *pick_lin(qt_sel_hidden_),
                    static_cast<uint32_t>((kSelectorRank + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                    Df2GemmWmmaQ4kArgs{w_sel_hidden_, slots_f16_va, d_sel_gate, kMSlots, kSelectorRank, H, 1.0f, 0.0f})) return false;
            } else {
                if (!HsacoRegistry::emit_kernel(
                    ib_draft_, arena, drv, *k_bf16, static_cast<uint32_t>((kSelectorRank + 63) / 64), 1u, 1u, 128u, 1u, 1u,
                    Df2GemmWmmaBf16Args{w_sel_hidden_, slots_f16_va, d_sel_gate, kMSlots, kSelectorRank, H})) return false;
            }
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("lm_head_q6k+sel", dp_cur, t1); dp_cur = t1; }

            // 3) Top-16 part + merge
            if(topk_plan->dynamic){
                if(!HsacoRegistry::emit_kernel(ib_draft_,arena,drv,*dynamic_part,kMSlots,topk_plan->parts,
                    1u,256u,1u,1u,Df2TopK16PartArgs{d_logits,V_draft,
                        static_cast<int32_t>(topk_plan->chunk),d_part_v,d_part_i}))return false;
                ib_draft_.emit_intra_chain_barrier();
                if(!HsacoRegistry::emit_kernel(ib_draft_,arena,drv,*dynamic_merge,kMSlots,1u,1u,
                    32u,1u,1u,Df2DynamicTopKMergeArgs{d_part_v,d_part_i,d_top16_v,d_top16_i,d_tiles,
                        topk_plan->parts,0},topk_plan->merge_lds_bytes))return false;
            }else{
                if(!HsacoRegistry::emit_kernel(ib_draft_,arena,drv,*legacy_part,kMSlots,kTopKParts,
                    1u,256u,1u,1u,Df2TopK16PartArgs{d_logits,V_draft,0,d_part_v,d_part_i}))return false;
                ib_draft_.emit_intra_chain_barrier();
                if(!HsacoRegistry::emit_kernel(ib_draft_,arena,drv,*legacy_merge,kMSlots,1u,1u,
                    sorted_merge?32u:256u,1u,1u,Df2TopK16MergeArgs{d_part_v,d_part_i,d_top16_v,d_top16_i,d_tiles}))
                    return false;
            }
            ib_draft_.emit_intra_chain_barrier();
            { uint32_t t1 = dp_mark(); dp_rec("topk_part+merge", dp_cur, t1); dp_cur = t1; }
        }
        if (tree_commit) {
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *k_adapt_t16, 1u, 1u, 1u, 256u, 1u, 1u,
                Df2AdaptiveTree16Args{
                    d_top16_v, d_top16_i, d_sel_gate, w_sel_pred_, w_sel_succ_,
                    anchor_va, draft_toks_va,
                    gtt_va_ + offsetof(GttControlSlot, gpu_tree_tokens),
                    gtt_va_ + offsetof(GttControlSlot, gpu_tree_parent),
                    gtt_va_ + offsetof(GttControlSlot, gpu_tree_depth),
                    gtt_va_ + offsetof(GttControlSlot, gpu_tree_masks),
                    gtt_va_ + offsetof(GttControlSlot, gpu_tree_meta),
                    gtt_va_ + offsetof(GttControlSlot, suffix),
                    kMSlots, kSelectorRank, /*p_lock=*/0.85f, /*ext_gamma=*/0.75f})) return false;
        } else {
            if (!HsacoRegistry::emit_kernel(
                ib_draft_, arena, drv, *k_sel_w32, 1u, 1u, 1u, 32u, 1u, 1u,
                Df2SelectorWalkArgs{
                    d_top16_v, d_top16_i, d_sel_gate, w_sel_pred_, w_sel_succ_,
                    0, kMSlots, kSelectorRank, /*use_selector=*/1, draft_toks_va, anchor_va})) return false;
        }
        ib_draft_.emit_intra_chain_barrier();
        { uint32_t t1 = dp_mark(); dp_rec("sel_walk", dp_cur, t1); df2_prof_t1_ = t1; }
        ib_draft_.finalize();
        const char* receipt_flag = std::getenv("STRATA_BENCH_FLAG_RECEIPT");
        sorted_receipt_ = receipt_flag && (std::strcmp(receipt_flag, "STRATA_GLIMMER_DF2_SORTED_MERGE") == 0 || std::strcmp(receipt_flag, "all") == 0);
        sorted_receipt_selected_=sorted_merge;
        dynamic_receipt_=receipt_flag&&(std::strcmp(receipt_flag,"STRATA_KFD_DF2_DYNAMIC_TOPK")==0||std::strcmp(receipt_flag,"all")==0);
        dynamic_receipt_selected_=topk_plan->dynamic;
        sorted_receipt_neural_ = 0;

        std::atomic_thread_fence(std::memory_order_seq_cst);
        (void)*reinterpret_cast<const volatile uint32_t*>(ib_ctx1_buf_.host_ptr);
        (void)*reinterpret_cast<const volatile uint32_t*>(ib_ctx16_buf_.host_ptr);
        (void)*reinterpret_cast<const volatile uint32_t*>(ib_draft_buf_.host_ptr);

        ctx_submit_failed_=false;
        ctx_seq_   = slot_->seq_ctx_done;
        draft_seq_ = slot_->seq_draft_done;

        std::cout << "[KFD DFLASH2] Loaded " << (static_cast<double>(slab_sz) / (1024.0 * 1024.0))
                  << " MiB + KV " << (static_cast<double>(kv_slab_.size) / (1024.0 * 1024.0))
                  << " MiB | ctx_prefill_rows=" << std::max(kBlockSize, wide_limit_)
                  << " draft_rows=" << ring.capacity
                  << " shared_tap_bytes=" << workspace.used << " | repack36=" << repack_ms_
                  << " ms | ACE queue ready | ib_ctx16=" << ib_ctx16_.size_dw
                  << " DW, ib_draft16=" << ib_draft_.size_dw << " DW\n";
        initialized_ = true;
        return true;
    }

    // The previous request has drained the ACE queue. Publish one contiguous
    // ReBAR write before launching this request's first speculative round.
    void prepare_shortlist(std::span<const int32_t> prompt) {
        if (request_tiles_.empty()) return;
        const char* reuse=std::getenv("STRATA_KFD_DF2_REUSE_TILE_UPLOAD");
        if(!request_tile_publication_.prepare(request_tiles_,V_out_w_,prompt,reuse&&std::string_view(reuse)=="1"))return;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        (void)*static_cast<const volatile int32_t*>(request_tiles_.data());
    }

    [[nodiscard]] const KfdBuffer& context_kv() const noexcept { return kv_slab_; }
    [[nodiscard]] WindowKvPlan context_ring() const noexcept { return ring_; }

    // Synchronous L=1 context commit during M=1 prefill
    bool commit_ctx1(int32_t pos) {
        *p_ctx1_start_pos_ = pos;
        std::atomic_thread_fence(std::memory_order_release);
        const uint32_t target = ++ctx_seq_;
        const uint64_t ctx_fva = gtt_va_ + offsetof(GttControlSlot, seq_ctx_done);
        return main_cq_->submit_ib_step(ib_ctx1_,ctx_fva,target,false,0u,false)&&spin_wait_gtt_seq(&slot_->seq_ctx_done, target, 500'000'000u);
    }

    uint32_t launch_ctx16_async(uint32_t wait_tap_seq, int32_t start_pos) {
        return launch_context(wait_tap_seq, start_pos, 0, ib_ctx16_);
    }

    uint32_t launch_prefill_rows_async(uint32_t wait_tap_seq, int32_t start_pos, uint64_t tap_offset) {
        return launch_context(wait_tap_seq, start_pos, tap_offset, ib_ctx16_rows_);
    }

    // Only after target retirement. The caller waits before either queue
    // reuses the layer workspace or patches another stream's arguments.
    [[nodiscard]] int prefill_context_rows(int remaining) const noexcept {
        return Df2PrefillProjection::next(remaining, wide_limit_);
    }

    uint32_t launch_wide_context(uint32_t tap_seq, int32_t pos, uint64_t tap_offset, int rows) {
        // Only emit a built wide stream with actual legal projection geometry.
        // An unsupported row count is a bad runtime request, not a model gate.
        if(rows<32||rows>wide_limit_||!std::has_single_bit(static_cast<unsigned>(rows))||
           rows>128||pos<0||tap_offset>UINT64_MAX-d_btaps_f16_va_) {
            ctx_submit_failed_=true;return 0;
        }
        auto& stream = wide_ctx_[std::countr_zero(unsigned(rows)) - 5];
        if(!stream.taps||!stream.position||!stream.ib.size_dw) {ctx_submit_failed_=true;return 0;}
        *stream.taps = d_btaps_f16_va_ + tap_offset;
        *stream.position = pos;
        std::atomic_thread_fence(std::memory_order_release);
        return submit_ctx16(tap_seq, stream.ib);
    }

    // Both projections use the same FC scratch. Only submit block two after
    // the overlapped first pass has finished, and only for a committed branch.
    bool finish_tree_context(uint32_t ctx_seq, uint32_t tap_seq, std::span<const uint8_t> nodes) {
        if (!wait_ctx_done(ctx_seq)) return false;
        if (!Df2ContextProjection::needs_upper(nodes)) return true;
        return ib_ctx16_upper_.size_dw && wait_ctx_done(submit_ctx16(tap_seq, ib_ctx16_upper_));
    }

    // Run 5-layer DFlash-2 Draft M=16 on cq_ring (hardware-waits for ACE ctx_seq!)
    double run_draft16(uint32_t wait_ctx_seq, int32_t ctx_len, int32_t anchor_tok) {
        slot_->token_id = anchor_tok;
        slot_->pos      = ctx_len;
        slot_->btoks[0] = anchor_tok;
        for (int i = 1; i < kBlockSize; ++i) slot_->btoks[i] = kMaskTokenId;
        std::atomic_thread_fence(std::memory_order_release);

        const uint32_t target = ++draft_seq_;
        const uint64_t ctx_fva   = gtt_va_ + offsetof(GttControlSlot, seq_ctx_done);
        const uint64_t draft_fva = gtt_va_ + offsetof(GttControlSlot, seq_draft_done);
        auto t0 = std::chrono::steady_clock::now();
        if (ctx_submit_failed_||!main_cq_->submit_wait_ib_step(
            wait_ctx_seq?ctx_fva:0ull,wait_ctx_seq,ib_draft_,draft_fva,target,false,0u,false)||
            !spin_wait_gtt_seq(&slot_->seq_draft_done, target, 500'000'000u)) {
            std::cerr << "[FAIL] Df2 draft16 timeout (ctx=" << slot_->seq_ctx_done
                      << "/" << wait_ctx_seq << " draft=" << slot_->seq_draft_done << "/" << target << ")\n";
            return -1.0;
        }
        auto t1 = std::chrono::steady_clock::now();
        if(sorted_receipt_||dynamic_receipt_)++sorted_receipt_neural_;
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (profile_df2_ && df2_prof_host_ && !df2_prof_spans_.empty()) {
            const uint64_t total_ticks = (df2_prof_host_[df2_prof_t1_] > df2_prof_host_[df2_prof_t0_])
                                             ? (df2_prof_host_[df2_prof_t1_] - df2_prof_host_[df2_prof_t0_]) : 0ull;
            if (total_ticks > 0ull) {
                ++df2_prof_rounds_;
                df2_prof_wall_ms_ += ms;
                df2_prof_total_ticks_ += total_ticks;
                for (const auto& sp : df2_prof_spans_) {
                    const uint64_t a = df2_prof_host_[sp.idx0];
                    const uint64_t b = df2_prof_host_[sp.idx1];
                    if (b >= a) {
                        df2_prof_agg_[sp.name].first += (b - a);
                        df2_prof_agg_[sp.name].second += 1;
                    }
                }
            }
        }
        return ms;
    }

    void print_draft_profile() const {
        if (!profile_df2_ || df2_prof_rounds_ == 0 || df2_prof_total_ticks_ == 0ull) return;
        const double avg_ms = df2_prof_wall_ms_ / static_cast<double>(df2_prof_rounds_);
        const double ticks_per_ms = static_cast<double>(df2_prof_total_ticks_) / df2_prof_wall_ms_;
        std::vector<std::tuple<uint64_t, std::string, int>> rows;
        uint64_t sum_ticks = 0;
        for (const auto& [k, v] : df2_prof_agg_) {
            rows.emplace_back(v.first, k, v.second);
            sum_ticks += v.first;
        }
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
        std::cout << "  [PROFILE-DF2] rounds=" << df2_prof_rounds_ << " | GPU clock=" << (ticks_per_ms / 1000.0)
                  << " MHz | avg=" << avg_ms << " ms/r (covered="
                  << (100.0 * static_cast<double>(sum_ticks) / static_cast<double>(df2_prof_total_ticks_)) << "%)\n";
        for (const auto& [ticks, name, cnt] : rows) {
            const double ms_r = static_cast<double>(ticks) / ticks_per_ms / static_cast<double>(df2_prof_rounds_);
            const double pct = 100.0 * static_cast<double>(ticks) / static_cast<double>(df2_prof_total_ticks_);
            const int calls_r = cnt / df2_prof_rounds_;
            std::cout << "    " << name << " (x" << calls_r << "): " << ms_r << " ms/r (" << pct << "%, "
                      << (calls_r > 0 ? ms_r * 1000.0 / calls_r : 0.0) << " us/call)\n";
        }
    }

    // Wait for ACE async context commit when Draft IB is skipped (e.g. N-gram HistoryProposal copy hit)
    bool wait_ctx_done(uint32_t wait_ctx_seq) const {
        if(ctx_submit_failed_)return false;
        if (wait_ctx_seq == 0u) return true;
        return spin_wait_gtt_seq(&slot_->seq_ctx_done, wait_ctx_seq, 500'000'000u);
    }

    void destroy() {
        if (!initialized_ || !drv_) return;
        if (sorted_receipt_) {
            // Completed neural IBs only; CopyOnly rounds never enter run_draft16.
            std::cout << "[STRATA FLAG] STRATA_GLIMMER_DF2_SORTED_MERGE selected="
                      << (sorted_receipt_selected_ ? sorted_receipt_neural_ : 0)
                      << " neural=" << sorted_receipt_neural_ << "\n";
        }
        if(dynamic_receipt_)std::cout<<"[STRATA FLAG] STRATA_KFD_DF2_DYNAMIC_TOPK selected="
            <<(dynamic_receipt_selected_?sorted_receipt_neural_:0)<<" neural="<<sorted_receipt_neural_<<"\n";
        // Retire ACE first. The same queue may still reference every
        // following allocation if a fence or queue destroy failed.
        if(!drv_->destroy_queue(ace_q_))return;
        if (df2_prof_buf_.size) drv_->free_buffer(df2_prof_buf_);
        if (ib_draft_buf_.size) drv_->free_buffer(ib_draft_buf_);
        if (ib_ctx16_buf_.size) drv_->free_buffer(ib_ctx16_buf_);
        if (ib_ctx1_buf_.size) drv_->free_buffer(ib_ctx1_buf_);
        for (auto& sb : scratch_bufs_) {
            if (sb.size) drv_->free_buffer(sb);
        }
        scratch_bufs_.clear();
        request_tiles_ = {};
        request_tile_publication_.reset();
        if (kv_slab_.size) drv_->free_buffer(kv_slab_);
        if (weight_slab_.size) drv_->free_buffer(weight_slab_);
        initialized_ = false;
    }

private:
    uint32_t launch_context(uint32_t wait_tap_seq, int32_t start_pos,
                            uint64_t tap_offset, const pm4::StaticIB& ib) {
        if(!p_ctx16_btaps_va_||start_pos<0||tap_offset>UINT64_MAX-d_btaps_f16_va_||!ib.size_dw) {
            ctx_submit_failed_=true;return 0;
        }
        if (p_ctx16_start_pos_) *p_ctx16_start_pos_ = start_pos;
        *p_ctx16_btaps_va_ = d_btaps_f16_va_ + tap_offset;
        std::atomic_thread_fence(std::memory_order_release);
        return submit_ctx16(wait_tap_seq, ib);
    }

    uint32_t submit_ctx16(uint32_t wait_tap_seq, const pm4::StaticIB& ib) {
        const uint32_t target = ++ctx_seq_;
        const uint64_t tap_fva = gtt_va_ + offsetof(GttControlSlot, seq_tap_done);
        const uint64_t ctx_fva = gtt_va_ + offsetof(GttControlSlot, seq_ctx_done);
        if(!ace_ring_.submit_wait_ib_step(tap_fva,wait_tap_seq,ib,ctx_fva,target,false,0u,false))
            ctx_submit_failed_=true;
        return target;
    }

    KfdDriver*       drv_{nullptr};
    pm4::ComputeRing* main_cq_{nullptr};
    GttControlSlot*  slot_{nullptr};
    uint64_t         gtt_va_{0};
    uint64_t         target_out_w_va_{0};
    uint64_t         target_tok_embd_va_{0};
    uint32_t         target_tok_embd_qt_{21u};
    uint64_t         d_btaps_f16_va_{0};
    uint64_t         slab_sz_{0};
    double           repack_ms_{0.0};
    int32_t          V_{0};
    int32_t          V_out_w_{0};
    int32_t          H_{0};
    bool             initialized_{false};

    KfdBuffer weight_slab_{};
    WindowKvPlan ring_{};
    KfdBuffer kv_slab_{};
    KfdBuffer ib_ctx1_buf_{};
    KfdBuffer ib_ctx16_buf_{};
    KfdBuffer ib_draft_buf_{};
    std::vector<KfdBuffer> scratch_bufs_;
    std::span<int32_t> request_tiles_;
    DraftTilePublication request_tile_publication_{};

    KfdQueue         ace_q_{};
    pm4::ComputeRing ace_ring_{};
    struct WideContext {
        pm4::StaticIB ib{};
        uint64_t* taps{};
        int32_t* position{};
    };
    std::array<WideContext, 3> wide_ctx_{};
    int wide_limit_{};
    pm4::StaticIB    ib_ctx1_{};
    pm4::StaticIB    ib_ctx16_{};
    pm4::StaticIB    ib_ctx16_rows_{};
    pm4::StaticIB    ib_ctx16_upper_{};
    pm4::StaticIB    ib_draft_{};

    uint64_t w_fc_{0}, w_enc_norm_{0}, w_out_norm_{0};
    uint32_t qt_fc_{12u};
    uint64_t w_sel_hidden_{0}, w_sel_pred_{0}, w_sel_succ_{0};
    uint32_t qt_sel_hidden_{30u};
    std::array<LayerVram, kNumLayers> layers_{};

    int32_t* p_ctx1_start_pos_{nullptr};
    int32_t* p_ctx16_start_pos_{nullptr};
    uint64_t* p_ctx16_btaps_va_{nullptr};
    bool ctx_submit_failed_{false};
    uint32_t ctx_seq_{0};
    uint32_t draft_seq_{0};
    bool sorted_receipt_{false},sorted_receipt_selected_{false};
    bool dynamic_receipt_{false},dynamic_receipt_selected_{false};
    uint64_t sorted_receipt_neural_{0};

    bool profile_df2_{false};
    KfdBuffer df2_prof_buf_{};
    uint64_t* df2_prof_host_{nullptr};
    struct Df2ProfSpan { const char* name; uint32_t idx0; uint32_t idx1; };
    std::vector<Df2ProfSpan> df2_prof_spans_;
    uint32_t df2_prof_slot_{0};
    uint32_t df2_prof_t0_{0}, df2_prof_t1_{0};
    int df2_prof_rounds_{0};
    double df2_prof_wall_ms_{0.0};
    uint64_t df2_prof_total_ticks_{0};
    std::map<std::string, std::pair<uint64_t, int>> df2_prof_agg_;
};

} // namespace strata::kfd
