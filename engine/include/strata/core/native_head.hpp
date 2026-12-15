#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata { class GgufSplitValidation; }

namespace strata::kernels {
struct BitplaneHeadHandle;
}

namespace strata::core {

/// Dynamic env A/B switches for target lm_head acceleration (read via std::getenv on every call;
/// never static-cached, never presence-only; all default OFF).
bool lm_head_nt_stream_enabled() noexcept;
bool lm_head_wave32_opt_enabled() noexcept;
bool vhead_bitplane_fast_enabled() noexcept;

/// Architecture redesign (gfx1101 Wave32): split-K vocab head planning & fast greedy/speculative
/// argmax candidate reduction switch (`STRATA_GFX11_LMHEAD_SPLIT_TOPK`, default ON on gfx1101/HIP,
/// OFF elsewhere). Uses lock-free std::atomic + std::strtol (never static-cached getenv or std::atoi).
bool lm_head_split_topk_enabled() noexcept;
/// Test/benchmark override for STRATA_GFX11_LMHEAD_SPLIT_TOPK (-1: env, 0: force off, 1: force on).
void set_lm_head_split_topk_override(int mode) noexcept;

/// Planning descriptor for the gfx1101 Wave32 split-K target LM head partial argmax/top-K path.
struct LmHeadSplitTopKPlan {
    int n_vocab = 0;               ///< Total vocabulary rows (e.g. 248,320 for Swift)
    int n_tok = 0;                 ///< Batch/verify token count
    int top_k = 1;                 ///< Requested candidate count (1 = greedy/speculative argmax)
    int split_slices = 1;          ///< Number of Wave32-aligned vocabulary slices
    int rows_per_slice = 0;        ///< Rows per slice (256-row aligned)
    size_t tile_logits_bytes = 0;  ///< Reusable L2/MALL-resident slice logits buffer bytes
    size_t full_logits_bytes = 0;  ///< Equivalent full-vocab GDDR6 logits write bytes
    bool use_split_topk = false;   ///< True when split-K partial argmax reduction is active
    bool fallback_full_vocab = true;  ///< True when temperature/logprobs or config requires full logits
};

/// Pure split-K vocab head planner (hardware-free; usable before load or in unit tests).
LmHeadSplitTopKPlan compute_lm_head_split_topk_plan(int n_vocab, int n_tok, int top_k, bool needs_full_logits,
                                                    bool split_topk_enabled, bool is_peer_split = false,
                                                    bool is_repacked = false) noexcept;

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
    /// Target vocabulary slice width for gfx1101 split-K partial argmax (32,768 rows x 4 tok x 4B = 512 KiB,
    /// keeping slice logits writes hot inside L2/MALL instead of saturating GDDR6 write bandwidth).
    static constexpr int kSplitTopKTargetSliceRows = 32768;
    static constexpr int kMaxSplitTopKSlices = 16;
    static constexpr int kSplitTopKMinVocab = 65536;

    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err,
              int peer_device = -1, const GgufSplitValidation* prior = nullptr);
    void unload();
    /// Moves the loaded weights from VRAM to mapped pinned host memory (a card too short for it: every logits row then reads them over PCIe).  False: not loaded, already
    /// on the host, or a repacked layout that stays in VRAM.
    bool to_host(std::string& err);
    bool on_host() const { return host_ != nullptr; }
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    /// Multi-token (n_tok = 1..4 native chunk, or arbitrary n_tok > 0 chunked) exact target lm_head projection.
    /// Preserves bitwise-exact KLD = 0 target logits across all tokens; uses interleaved Wave32 MMVQ when
    /// STRATA_LM_HEAD_WAVE32_OPT=1 and supported.
    bool run_batch(const float* mixed, float* logits, int n_tok, void* stream, std::string& err) const;
    /// Computes the gfx1101 split-K vocab head plan for this loaded head.
    LmHeadSplitTopKPlan plan_split_topk(int n_tok, int top_k = 1, bool needs_full_logits = false) const noexcept;
    /// Executes the gfx1101 split-K vocab head + on-device partial argmax candidate reduction path,
    /// avoiding full-vocab GDDR6 logits writes when only greedy/speculative argmax is needed.
    /// When `needs_full_logits` is true (e.g. temperature > 0 or logprobs requested) or split-K is
    /// disabled/unavailable, falls back cleanly to `run_batch(..., fallback_logits, ...)` if
    /// `fallback_logits != nullptr`, or returns false without error so the caller runs full logits.
    bool run_split_topk(const float* mixed, int n_tok, int32_t* out_ids, float* out_vals, void* stream,
                        std::string& err, bool needs_full_logits = false,
                        float* fallback_logits = nullptr) const;
    /// True when split-K partial argmax scratch is resident and ready for graph-capturable execution.
    bool split_topk_ready() const noexcept { return split_tile_logits_ != nullptr; }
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
    /// 50/50 P2P output head split across primary `device()` and `peer_device()` (STRATA_PEER_HEAD_SPLIT=1).
    bool is_split() const { return peer_weights_ != nullptr; }
    int peer_device() const { return peer_device_; }
    int split_rows0() const { return split_rows0_; }
    int split_rows1() const { return split_rows1_; }
    int max_split_t() const { return max_split_t_; }
    const void* peer_weights() const { return peer_weights_; }
    bool gather_rows(const int32_t* vocab_host, int64_t n_rows, int dst_dev, uint8_t* dst, std::string& err) const;
    void run_verify_split(const void* xq, void* xil, float* head_logits_dev0, int h0, int HT, bool use_il,
                          void* arg_scratch0, int32_t* m_out_row, uint32_t* m_nf_row, void* stream0) const;
    void materialize_logits(float* head_logits_dev0, int T, void* stream0) const;

private:
    void* weights_ = nullptr;
    void* host_ = nullptr;   // the pinned host buffer weights_ aliases when the head did not fit in VRAM
    void* scratch_ = nullptr;
    void* scratch_il_ = nullptr;
    float* split_tile_logits_ = nullptr;
    void* split_arg_scratch_ = nullptr;
    float* split_slice_vals_ = nullptr;
    int32_t* split_slice_ids_ = nullptr;
    int split_tile_rows_ = 0;
    strata::kernels::BitplaneHeadHandle* bitplane_ = nullptr;
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    int device_ = -1;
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
    /// One row for a host token id.
    void gather_one(int64_t token, float* out, void* stream) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// The table was placed in VRAM (STRATA_EMBED_VRAM=1, or the pinned / alias fallbacks) rather than mapped.
    bool in_vram() const { return dev_ != nullptr && host_ == nullptr; }

private:
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace strata::core
