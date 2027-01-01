#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata { class GgufSplitValidation; }

namespace strata::kernels {
struct BitplaneHeadHandle;
struct HeadScreen2BitHandle;
}

namespace strata::core {

/// Dynamic env A/B switches for target lm_head acceleration (read via std::getenv on every call;
/// never static-cached, never presence-only; all default OFF).
bool lm_head_nt_stream_enabled() noexcept;
bool lm_head_wave32_opt_enabled() noexcept;
bool vhead_bitplane_fast_enabled() noexcept;

/// Opt-in native output projection. Uploads unchanged GGUF blocks once at startup and owns its
/// activation scratch. The normal canonical head remains available for numerical A/B comparisons.
/// Plan v0.3 P6: any type the native MMVQ takes (Q5_K in the Q2_0 / IQ3_XXS files, IQ4_XS in IQ2_XS).
/// `load` takes the model's shards (strata::gguf_split_paths): the architecture is checked on the first, the
/// tensor is read from the shard that holds it.
class NativeHead {
public:
    /// Threshold (32 MiB) above which large lm_head weights (e.g. Swift 248,320-row head) should stream
    /// non-temporally when STRATA_LM_HEAD_NT_STREAM=1 to avoid thrashing RX 7800 XT's 64 MiB MALL.
    static constexpr uint64_t kNtStreamThresholdBytes = 32ULL * 1024ULL * 1024ULL;
    /// Multi-token batch scratch width (n_tok = 1..4) pre-allocated once at load (~24 KiB for n_in=2560).
    static constexpr int kBatchScratchCols = 4;

    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    static bool split_head_budget(const std::vector<std::string>& shards, const GgufSplitValidation* prior,
                                  uint64_t& out, std::string& err);
    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err,
              int peer_device = -1, const GgufSplitValidation* prior = nullptr);
    void unload();
    /// Moves the loaded weights from VRAM to mapped pinned host memory (a card too short for it: every logits row then reads them over PCIe).  False: not loaded, already
    /// on the host, or a repacked layout that stays in VRAM.
    bool to_host(std::string& err);
    /// Complete deferred in-place Q6_K packing after drafter bind (idempotent, 0 extra VRAM).
    bool finalize_q6_pack(std::string& err, bool dflash2_raw_head = false);
    bool on_host() const { return host_ != nullptr; }
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    /// Multi-token (n_tok = 1..4 native chunk, or arbitrary n_tok > 0 chunked) exact target lm_head projection.
    /// Preserves bitwise-exact KLD = 0 target logits across all tokens; uses interleaved Wave32 MMVQ when
    /// STRATA_LM_HEAD_WAVE32_OPT=1 and supported.
    bool run_batch(const float* mixed, float* logits, int n_tok, void* stream, std::string& err) const;
    /// True when STRATA_LM_HEAD_NT_STREAM=1 and weight_bytes() >= 32 MiB (MALL-safe streaming policy).
    bool should_stream_nt() const noexcept;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr; }
    int n_in() const { return n_in_; }
    int n_out() const { return n_out_; }
    /// Plan v0.3 P6: the GGUF blocks, for the verify window's multi-column head.
    const void* weights() const { return weights_; }
    const void* scratch() const { return scratch_; }   ///< the activation scratch the head's GEMV reads (captured with the weights)
    const void* scratch_il() const { return scratch_il_; }   ///< interleaved multi-column Q8_1 scratch (n_tok = 2..4)
    int type() const { return type_; }
    /// The device whose memory holds the weights (the one current when `load` ran; -1 before).
    int device() const { return device_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }
    /// Exact 2-stage bit-plane LM head handle (Q8_0 / Q6_K on sm_80+ or gfx1101 Wave32; nullptr if unavailable or disabled).
    strata::kernels::BitplaneHeadHandle* bitplane() const { return bitplane_; }
    /// 2-bit Lloyd-Max vocabulary screen + exact Q6_K Top-256 rescore handle (STRATA_HEAD_SCREEN_2BIT=1).
    strata::kernels::HeadScreen2BitHandle* head_screen_2bit() const { return head_screen_2bit_; }
    /// P2P output head split (balanced by default, STRATA_PEER_HEAD_CAPACITY=1 tries a feasible cut) across primary `device()` and `peer_device()` (STRATA_PEER_HEAD_SPLIT=1).
    bool is_split() const { return peer_weights_ != nullptr; }
    int peer_device() const { return peer_device_; }
    int split_rows0() const { return split_rows0_; }
    int split_rows1() const { return split_rows1_; }
    int max_split_t() const { return max_split_t_; }
    const void* peer_weights() const { return peer_weights_; }
    bool gather_rows(const int32_t* vocab_host, int64_t n_rows, int dst_dev, uint8_t* dst, std::string& err) const;
    void run_verify_split(const void* xq, void* xil, float* head_logits_dev0, int h0, int HT, bool use_il,
                          void* arg_scratch0, int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) const;
    bool materialize_logits(float* head_logits_dev0, int T, void* stream0, std::string& err) const;

private:
    void* weights_ = nullptr;
    void* host_ = nullptr;   // the pinned host buffer weights_ aliases when the head did not fit in VRAM
    void* scratch_ = nullptr;
    void* scratch_il_ = nullptr;
    strata::kernels::BitplaneHeadHandle* bitplane_ = nullptr;
    strata::kernels::HeadScreen2BitHandle* head_screen_2bit_ = nullptr;
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    int device_ = -1;
    bool packed_bound_ = false;  // actual storage registration, not the live policy environment
    bool pending_q6_inplace_ = false;
    bool pending_swift_q6_rows_ = false;
    int peer_device_ = -1;
    int split_rows0_ = 0, split_rows1_ = 0, max_split_t_ = 0;
    void* peer_weights_ = nullptr;
    void* peer_stream_ = nullptr;
    void* ev_in_ = nullptr;
    void* ev_done_ = nullptr;
    uint8_t *peer_xq_ = nullptr, *peer_xil_ = nullptr;
    float* peer_logits_ = nullptr;
    uint8_t* peer_arg_scratch_ = nullptr;
    float *max_val0_ = nullptr, *max_val1_ = nullptr, *peer_max_val_ = nullptr;
    int32_t *max_idx0_ = nullptr, *max_idx1_ = nullptr, *peer_max_idx_ = nullptr;
    uint32_t *nf1_ = nullptr, *peer_nf_ = nullptr;
};

/// Plan v0.3 P6: `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token, so the table costs no VRAM.  `embed_row`, the verify window and the MTP drafter
/// use it instead of the canonical table when it is set (`set_native_embed`).  `STRATA_EMBED_VRAM=1` places the
/// same bytes in VRAM instead (slow PCIe links); the gathers read `dev_` either way.
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err,
              const GgufSplitValidation* prior = nullptr);
    /// Rows for device token ids.
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // Prefill's opt-in direct destination, with caller-validated device
    // IDs (or an anchor descriptor stream for mapped deduplication).
    bool swift_residual_ready(int64_t rows) const;
    bool swift_token_valid(int64_t id) const;
    void gather_swift_residual(const int32_t* tokens, int64_t rows, float* out, bool dedup, void* stream) const;
#endif
    /// One row for a host token id.
    void gather_one(int64_t token, float* out, void* stream) const;
    /// Decode one embedding row [n_embd] into host FP32 memory (fast zero-GPU path when host-mapped).
    bool copy_row_f32(int64_t token, float* out) const;
    int64_t n_embd() const { return n_embd_; }
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// The table was placed in VRAM (STRATA_EMBED_VRAM=1, or the pinned / alias fallbacks) rather than mapped.
    bool in_vram() const { return dev_ != nullptr && host_ == nullptr; }

private:
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    uint64_t bytes_ = 0;
    int owner_ = -1;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace strata::core
