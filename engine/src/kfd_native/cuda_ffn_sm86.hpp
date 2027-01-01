#pragma once

#include "ffn_quant_contract.hpp"
#include "cuda_lm_execution.hpp"
#include "relay_owner_phase.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace strata::kfd::cuda_ffn {

// Retain the CUDA API names while sharing the wire/activation contract with KFD.
using ffn_quant::kGgmlQ8_0;
using ffn_quant::kGgmlQ4_0;
using ffn_quant::kGgmlQ4_1;
using ffn_quant::kGgmlIq4Nl;
using ffn_quant::kGgmlQ4K;
using ffn_quant::kGgmlQ5K;
using ffn_quant::kGgmlQ6K;
using ffn_quant::kGgmlIq3Xxs;
using ffn_quant::kGgmlIq3S;
inline constexpr uint64_t raw_block_bytes(uint32_t qt) noexcept {
    return ffn_quant::format(qt).bytes;
}

// Wire support alone never opts an unmeasured Q8 kernel into loading.
#define STRATA_CUDA_SM86_Q8_FFN_IMPLEMENTED 1
#define STRATA_CUDA_SM86_Q4_0_FFN_IMPLEMENTED 1
#define STRATA_CUDA_SM86_IQ4_NL_FFN_IMPLEMENTED 1
#define STRATA_CUDA_SM86_Q4_1_FFN_IMPLEMENTED 1
inline constexpr bool is_supported_quant(uint32_t qt,bool q8_enabled=false,bool q4_0_enabled=false,
                                         bool iq4_nl_enabled=false,bool q4_1_enabled=false) noexcept {
    switch(qt) {
        case kGgmlQ8_0:return q8_enabled && raw_block_bytes(qt)==272;
        case kGgmlQ4_0:return q4_0_enabled && raw_block_bytes(qt)==144;
        case kGgmlIq4Nl:return iq4_nl_enabled&&raw_block_bytes(qt)==144;
        case kGgmlQ4_1:return q4_1_enabled&&raw_block_bytes(qt)==160;
        case kGgmlQ4K:case kGgmlQ5K:case kGgmlQ6K:case kGgmlIq3Xxs:case kGgmlIq3S:
            return raw_block_bytes(qt)!=0;
        default:return false;
    }
}

// CUDA returns binary UUID bytes. Never synthesize identity from ordinal
// or model name; an unavailable/all-zero UUID cannot qualify a receipt.
inline std::string cuda_gpu_uuid(const uint8_t* bytes) {
    if(!bytes)return {};
    bool nonzero=false;
    for(int i=0;i<16;++i)nonzero|=bytes[i]!=0;
    if(!nonzero)return {};
    constexpr char hex[]="0123456789abcdef";
    std::string out="GPU-";out.reserve(40);
    for(int i=0;i<16;++i) {
        if(i==4||i==6||i==8||i==10)out.push_back('-');
        out.push_back(hex[bytes[i]>>4]);out.push_back(hex[bytes[i]&15]);
    }
    return out;
}

struct DeviceInfo {
    bool        available{false};
    int         device_index{0};
    int         cc_major{0};
    int         cc_minor{0};
    int         sm_count{0};
    uint64_t    total_vram_bytes{0};
    uint64_t    free_vram_bytes{0};
    std::string name{};
    std::string uuid{};
    [[nodiscard]] bool supports_native_ffn() const noexcept {
        return available && cc_major == 8 && cc_minor == 6 &&
               total_vram_bytes > 0 && free_vram_bytes <= total_vram_bytes;
    }
    [[nodiscard]] bool better_than(const DeviceInfo& other) const noexcept {
        return supports_native_ffn() &&
               (!other.supports_native_ffn() || free_vram_bytes > other.free_vram_bytes);
    }
};

struct LayerUploadDesc {
    uint32_t       layer_idx{0};
    uint32_t       qt_gate{0};
    uint32_t       qt_up{0};
    uint32_t       qt_down{0};
    // Raw GGML row-major slices for the NV partition [I_amd .. I):
    //   gate: [I_nv, H] raw blocks
    //   up  : [I_nv, H] raw blocks
    //   down: [H, I_nv] raw blocks (per-row super-blocks [I_amd/256 .. I/256))
    const uint8_t* raw_gate{nullptr};
    uint64_t       bytes_gate{0};
    const uint8_t* raw_up{nullptr};
    uint64_t       bytes_up{0};
    const uint8_t* raw_down{nullptr};
    uint64_t       bytes_down{0};
    // Zero for an already packed slice. Otherwise raw_down starts at the
    // first NV block in row 0 of the original mapped GGUF tensor.
    uint64_t       down_stride{0};
};

inline void copy_weight_rows(uint8_t* dst, const uint8_t* src, uint64_t rows,
                             uint64_t row_bytes, uint64_t stride) noexcept {
    for (uint64_t r = 0; r < rows; ++r)
        std::memcpy(dst + r * row_bytes, src + r * stride, row_bytes);
}

struct LayerTimingStats {
    double h2d_ms{0.0};
    double gu_ms{0.0};
    double down_ms{0.0};
    double compute_ms{0.0};
    double d2h_ms{0.0};
    double total_ms{0.0};
};

// Exact (max_logit, global_vocab_id) pair returned per row by RTX 3060 202K LM-Head split (8 B/row).
struct alignas(8) LmHeadArgmaxPair {
    float   val{0.0f};
    int32_t idx{0};
};
static_assert(sizeof(LmHeadArgmaxPair) == 8);

// Pure C++ opaque wrapper around the RTX 3060 (sm_86) CUDA FFN slice engine.
// Zero <cuda_runtime.h> leakage into C++23 KFD translation units; uses ONLY safe
// cudaHostAlloc pinned memory + cudaMemcpyAsync (never cudaHostRegister).
class CudaFfnEngine {
public:
    CudaFfnEngine() noexcept;
    ~CudaFfnEngine();

    CudaFfnEngine(const CudaFfnEngine&) = delete;
    CudaFfnEngine& operator=(const CudaFfnEngine&) = delete;

    static DeviceInfo probe(int device_index = 0);
    static DeviceInfo probe_best();

    // Initialize CUDA context, pinned staging buffers (safe cudaHostAlloc), streams,
    // and weight tables for num_layers layers with hidden H and NV intermediate slice I_nv.
    // Both H and I_nv must be positive multiples of 256.
    // max_batch sets the maximum single-call batch size (e.g., 64 for chunked prefill).
    bool init(int device_index, uint32_t num_layers, int32_t H, int32_t I_nv,
              int32_t max_batch = 64, bool use_fp16_d2h = false, std::string* err = nullptr);
    // Preserve the original standalone entry ABI; only the explicit mixed
    // relay overload merges complete 64-row groups while retaining the tail.
    bool init(int device_index,uint32_t num_layers,int32_t H,int32_t I_nv,
              int32_t max_batch,bool use_fp16_d2h,std::string* err,bool preserve_legacy_tail);

    // Vocabulary-only clients need a compute stream (and optional upload
    // events), not fictitious FFN layers or ff-input/output/intermediate slots.
    bool init_lm_only(int device_index,int32_t hidden,std::string* err=nullptr);

    // Upload raw GGML slices for one layer and repack on RTX 3060 into Warp32 Tile-8-SOA.
    bool upload_layer(const LayerUploadDesc& desc, std::string* err = nullptr);

    // Upload a contiguous Q6_K vocabulary slice [V_offset, V_offset + V_nv) of output.weight
    // (V_nv must be a positive multiple of 32) and repack into Warp32 Tile-8-SOA on RTX 3060.
    bool upload_lm_head_q6k(const uint8_t* raw_q6k, int32_t V_nv, int32_t V_offset,
                            float out_mult, std::string* err = nullptr);

    // Compute exact (max_logit, global_vocab_id) over the NV vocabulary slice for M rows (1..32).
    // Transfers only M * H * 2 B H2D and M * 8 B D2H (128 B at M=16); uses CUDA Graph replay for M=1/16/32.
    bool run_lm_head_argmax(int32_t M, const uint16_t* host_x_f16,
                            LmHeadArgmaxPair* host_out, double* elapsed_ms = nullptr);

    // Published only after D2H synchronization and validation of every row.
    bool run_lm_head_argmax(int32_t rows,const uint16_t* x,LmHeadArgmaxPair* out,
                            double* elapsed_ms,CudaLmReceipt* receipt);

    [[nodiscard]] bool    lm_head_ready() const noexcept;
    [[nodiscard]] int32_t lm_head_v_nv() const noexcept;
    [[nodiscard]] int32_t lm_head_v_offset() const noexcept;

    // Record the fixed row count per layer before starting the worker (opt-in second M1 shape).
    // Zero leaves all launches direct. Scalar output is always FP32.
    bool finalize_uploads(std::string* err = nullptr, int32_t replay_rows = 0);

    // Execute one layer's NV FFN slice using quantized INT8 input.
    // sc_row_major=false expects x_sc[H/32, M]; true expects coalesced row-major x_sc[M, H/32].
    // Copies inputs into cudaHostAlloc pinned buffer -> H2D -> fused GU+SiLU -> Down -> D2H -> y_out_f32[M, H].
    // Synchronous upon return so host caller can immediately signal KFD WAIT_REG_MEM.
    bool run_layer_i8(uint32_t layer_idx, int32_t M,
                      const int8_t* host_x_i8, const float* host_x_sc,
                      float* host_y_f32, LayerTimingStats* stats = nullptr,
                      bool sc_row_major = false);

    // Same as run_layer_i8, but writes y_out_f16[M, H] (uint16_t IEEE-754 FP16) for half D2H traffic.
    bool run_layer_i8_out_f16(uint32_t layer_idx, int32_t M,
                              const int8_t* host_x_i8, const float* host_x_sc,
                              uint16_t* host_y_f16, LayerTimingStats* stats = nullptr,
                              bool sc_row_major = false);

    // Execute one layer's NV FFN slice using quantized INT8 input for arbitrary M (1..512).
    // Automatically chunks M into <= max_batch slices and pipelines H2D / Compute / D2H
    // across 3 non-blocking CUDA streams and 2 double-buffered pinned+device slots.
    // sc_row_major=true expects host_x_sc[M, H/32]; false expects host_x_sc[H/32, M].
    // out_f16=true writes uint16_t[M, H] to host_y; false writes float[M, H].
    enum class Launch { Automatic, Direct, RequireReplay };
    bool run_layer_i8_batched(uint32_t layer_idx, int32_t M,
                              const int8_t* host_x_i8, const float* host_x_sc,
                              bool sc_row_major, bool out_f16,
                              void* host_y, LayerTimingStats* stats = nullptr,
                              Launch launch = Launch::Automatic);

    // Execute one layer's NV FFN slice using FP16 input x_f16[M, H] (used for batched prefill M=1..512).
    // Automatically chunks M into <= max_batch slices and pipelines H2D/compute/D2H.
    bool run_layer_f16(uint32_t layer_idx, int32_t M,
                       const uint16_t* host_x_f16, float* host_y_f32,
                       LayerTimingStats* stats = nullptr);

    // Fast pinned-buffer pointers for zero-extra-copy staging when caller writes directly:
    int8_t*   pinned_x_i8() noexcept;
    float*    pinned_x_sc() noexcept;
    uint16_t* pinned_x_f16() noexcept;
    float*    pinned_y_f32() noexcept;
    uint16_t* pinned_y_f16() noexcept;

    // Execute directly from pinned_x_i8()/pinned_x_sc() into pinned_y_f32() (or pinned_y_f16()).
    bool run_layer_i8_pinned(uint32_t layer_idx, int32_t M, bool out_f16 = false);

    // Phase transitions only on the owner thread after joining any upload.
    // Owning CUDA allocation payloads and host layer-table capacity; excludes
    // CUDA driver-internal graph reservations, mmap and unrelated process RSS.
    [[nodiscard]] RelayOwnerPhase finish_owner_phase() noexcept;
    [[nodiscard]] uint64_t vram_used_bytes() const noexcept;
    [[nodiscard]] double   repack_ms() const noexcept;
    [[nodiscard]] int32_t  hidden_size() const noexcept;
    [[nodiscard]] int32_t  inter_nv() const noexcept;
    [[nodiscard]] uint32_t num_layers() const noexcept;
    [[nodiscard]] bool     initialized() const noexcept;
    // CUDA current device is thread-local. Bind explicitly when engine
    // ownership moves from loader to relay worker; execution also checks.
    [[nodiscard]] bool bind_current_thread() noexcept;


    // Unlike !initialized(), a faulted instance with retained DMA owners is
    // NOT a completed teardown. destroy() may be retried after a failed fence.
    [[nodiscard]] bool cleanup_complete() const noexcept;
    void destroy() noexcept;

private:
    bool init_impl(int device_index,uint32_t layers,int32_t h,int32_t i,int32_t batch,
                   bool fp16,std::string* err,bool preserve_tail,bool lm_only);
    struct Impl;
    Impl* impl_{nullptr};
};

} // namespace strata::kfd::cuda_ffn
