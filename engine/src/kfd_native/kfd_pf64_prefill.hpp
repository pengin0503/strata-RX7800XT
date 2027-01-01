#pragma once
// Native gfx1101 prefill planning for short row kernels and wide WMMA tiles.

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>

namespace strata::kfd {

enum class PrefillPathMode : uint8_t {
    ScalarM1        = 0, // --prefill1 reference
    ExactIq3Pack8   = 1, // Default KL=0 (Rows in {8, 16, 32, 64}, Pack=8)
    WmmaPf64Gated   = 2, // Experimental --prefill64 (requires KL gate verification)
    WmmaPf128Gated  = 3, // Experimental --prefill128 (requires KL gate verification)
};

struct Pf64PrefillConfig {
    PrefillPathMode mode{PrefillPathMode::ExactIq3Pack8};
    int32_t         max_prefill_m{64};     // 16, 32, 64, or 128
    int32_t         iq3_pack_rows{8};      // Pack=8 proven optimal on gfx1101 (Pack=16 regressed -3.6%)
    int32_t         swa_window{2048};
    bool            tree_mode{true};
    bool            batch_rmsnorm_qknorm_gqa{true}; // eliminates 3*rows*52 per-row PM4 dispatches
};

// SWA slack required when a single prefill block writes `max_tile` rows before row 0 reads.
[[nodiscard]] constexpr int32_t prompt_kv_capacity_for_tile(
    int32_t window, int32_t context, int32_t max_tile) noexcept {
    if(window<=0||context<=0||max_tile<0)return 0;
    const int32_t extra=context>window?max_tile:0;
    if(extra>std::numeric_limits<int32_t>::max()-window)return 0;
    return window+extra;
}

// Replay starts back at the end of the prompt. Retain its oldest visible
// position through the last possible speculative store of the reference run.
[[nodiscard]] constexpr int32_t verify_replay_capacity(
    int32_t capacity, int32_t window, int32_t prompt, int32_t live_bound) noexcept {
    const int32_t first = std::max(0, prompt - window + 1);
    return std::max(capacity, live_bound - first);
}

// The separate 128-row WMMA projections halve repeated weight tile reads
// versus fused 64-row Gate+Up. Small and narrow grids still favor fusion.
[[nodiscard]] constexpr bool use_wide_ffn_projection(uint32_t rows, int32_t width) noexcept {
    return rows >= 256 && rows % 128 == 0 && width >= 16384;
}

// On one RX, combine the final short row passes into one WMMA tile.
// Keep tiny suffixes after 64 and all larger tiles split. Do not apply
// the dual-GPU time model to the single-card IQ3_S projection path.
// Citri muse_matrix_int8.comp Wave32 tile geometry (4 waves, 64x64x128 INT8 WMMA).
// Fits strictly inside RX 7800 XT 32,768 B LDS cap (2-3 concurrent WGs/CU).
struct Int8WmmaTileSpec {
    uint32_t bm{64};
    uint32_t bn{64};
    uint32_t bk{128};
    uint32_t waves{4};
    uint32_t stride_uvec4{9};     // 144 B/row bank-conflict padding
    uint32_t lds_bytes_normal{10496}; // shader budget (9216 act in HIP kernel + 256 totals + 1024 probe)
    uint32_t lds_bytes_swiglu{12544}; // normal + 2048 partial_stats
    uint32_t scratch_bytes{0};
};
inline constexpr Int8WmmaTileSpec kInt8Wmma64x64x128{};
static_assert(kInt8Wmma64x64x128.lds_bytes_normal <= 32768u);
static_assert(kInt8Wmma64x64x128.lds_bytes_swiglu <= 32768u);
static_assert(kInt8Wmma64x64x128.scratch_bytes == 0u);

[[nodiscard]] constexpr int32_t single_tail_tile(int32_t left, bool enable_pf384 = false) noexcept {
    if (left > 32 && left < 64) return 64;
    if (left >= 80 && left < 128) return 128;
    if (enable_pf384 && left > 256 && left <= 384) return 384;
    return 0;
}

// A one-shot prompt may require the next larger IB for its last live row.
// The non-WMMA row kernels stop at 64.
[[nodiscard]] constexpr int32_t effective_prefill_tile(
    int32_t requested, int32_t prompt_bound, bool has_wmma, bool batched_positions = true,
    bool wmma_tail = false, bool enable_pf384 = false) noexcept {
    if (!batched_positions) return 16; // GttControlSlot::prompt_states only covers the short tiles.
    const int32_t tail = single_tail_tile(prompt_bound, enable_pf384);
    if (wmma_tail && has_wmma && tail <= requested)
        prompt_bound = std::max(prompt_bound, tail);
    const auto bound = std::min({requested, prompt_bound, has_wmma ? 512 : 64});
    // PF384 StaticIB is provisioned alongside the 512-row tier; promote [384, 512) to 512 when requested allows.
    if (enable_pf384 && has_wmma && bound >= 384 && bound < 512 && requested >= 512) {
        return 512;
    }
    return static_cast<int32_t>(std::bit_floor(static_cast<uint32_t>(std::max(16, bound))));
}

// Include the padded tail without exceeding the allocated context. The live
// bound already includes the speculative stores of linear DFlash-2.
[[nodiscard]] constexpr int32_t bounded_fp16_rows(uint64_t live, uint32_t capacity) noexcept {
    if(capacity>static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))return 0;
    // The cap already covers the result if the unrounded live length is
    // larger. Bound first to avoid a wrapped 64-bit tail rounding.
    const uint64_t bounded=std::min<uint64_t>(live,capacity);
    return static_cast<int32_t>(std::min<uint64_t>((bounded+15u)&~uint64_t{15},capacity));
}

// Select a compiled prompt stream by physical tile, not by the live row
// count. Hot and compressed 64-row streams have different packet offsets.
[[nodiscard]] constexpr unsigned prompt_ib_slot(unsigned tile,bool hot64=false) noexcept {
    return hot64 ? 10u : tile==384u ? 11u : std::countr_zero(tile);
}

struct TerminalPrefillLm { int rows, input_first, result_row; };
// A terminal prompt consumes one next-token ID. Narrow row streams normally
// project every physical row; when their argument record is mutable, both
// the native and relay projections can start at the actual last live row.
[[nodiscard]] constexpr TerminalPrefillLm terminal_prefill_lm(
        int tile,int live,bool compact_short,bool patch_wide) noexcept {
    if (tile<=16 && !compact_short) return {tile,0,live-1};
    return {1,(tile<=16 || patch_wide) ? live-1 : tile-1,0};
}

// Only rows consumed by the next embedding/commit must be current. Fill the
// selected host-visible publication slots before the GPU doorbell; check after
// its completion (and after the optional two-device vocabulary merge).
struct PublishedIds {
    int32_t* ids{}; int32_t rows{},first{},count{};
    constexpr bool bounded() const noexcept {
        return ids && rows>0 && first>=0 && count>0 && first<=rows && count<=rows-first;
    }
    constexpr bool arm() const noexcept {
        if(!bounded())return false;
        std::fill_n(ids+first,count,-1);
        return true;
    }
    constexpr bool valid(int32_t vocab) const noexcept {
        return bounded() && std::all_of(ids+first,ids+first+count,
                [vocab](int32_t id){return id>=0 && id<vocab;});
    }
};

struct WindowKvPlan {
    int32_t window, capacity;
};

// Before the first wrap no query can see more keys than the live prefix.
// Bound both the kernel window (which must fit) and the padded store range.
// After wrap, reserve enough extra slots to store a tile before reading row 0.
[[nodiscard]] constexpr WindowKvPlan plan_window_kv(
    uint32_t live, int32_t window, int32_t max_tile) noexcept {
    if(live>static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))return {};
    const auto ring=prompt_kv_capacity_for_tile(window,static_cast<int32_t>(live),max_tile);
    if(!ring)return {};
    const auto capacity = bounded_fp16_rows(live, ring);
    return {std::min(window, capacity), capacity};
}

// Global FP16 slots are linear, whereas SWA slots are addressed modulo
// capacity. A full tile of spare ring space preserves every required history
// row when the final padded tile is written before attention.
[[nodiscard]] constexpr int32_t tail_room(int32_t pos,int32_t global_cap,
        WindowKvPlan swa,int32_t max_tile,bool allow_wrap) noexcept {
    if (pos<0 || global_cap<0 || swa.capacity<0 || swa.window<=0) return 0;
    const bool wraps=allow_wrap && max_tile>0 && swa.capacity>=swa.window &&
        swa.capacity-swa.window>=max_tile;
    return std::max(0,(wraps?global_cap:std::min(global_cap,swa.capacity))-pos);
}

// The post-verify slice also owns the immutable KV binding table and
// compressed eviction command stream. Those remain live without verify
// whenever cold KV is in use. The pure plan is shared by allocation/build.
inline constexpr uint32_t kVerifyBindingBytes=1536u;
inline constexpr uint32_t kKvEvictionIbBytes=8192u;
struct LiveVerifyResources {
    bool build_verify,capture_taps,split_k;
    uint32_t pre_bytes,post_bytes,repack_bytes;
};
[[nodiscard]] constexpr LiveVerifyResources plan_live_verify_resources(bool requested,
        bool speculation,bool bench,bool staged_prefill,bool cold,bool tree32,
        bool split_pair,bool needs_repack) noexcept {
    const bool verify=!requested||speculation||bench||staged_prefill;
    return {verify,!requested||speculation,!requested||(verify&&!tree32&&split_pair),
            verify?1u<<20:0u,verify?256u<<10:cold?kVerifyBindingBytes+kKvEvictionIbBytes:0u,
            verify?256u<<10:needs_repack?4096u:0u};
}
[[nodiscard]] constexpr bool scalar_only_scratch(bool opt_in,bool row_prefill,
        LiveVerifyResources verify) noexcept {
    return opt_in&&!row_prefill&&!verify.build_verify;
}
struct PrefillScratchRows {
    uint64_t activation, norm, quant, attention, projection, verify;
};

// The row kernels materialize an FP32 norm and attention output. Wide WMMA
// writes FP16 directly, except for compressed attention and the INT8 post-norm
// fallback. Split-K projections need up to four partials per verify row.
[[nodiscard]] constexpr PrefillScratchRows prefill_scratch_rows(
    uint32_t tile, uint32_t verify, bool wmma, bool fp16_post_norm, bool compressed) noexcept {
    const uint32_t row = wmma ? std::min(tile, 32u) : tile;
    return {
        .activation = std::max(tile, verify),
        .norm = row,
        .quant = std::max(fp16_post_norm ? row : tile, verify),
        .attention = compressed ? tile : row,
        .projection = std::max(tile, 4u * verify),
        .verify = verify,
    };
}

struct FfnScratchBytes {
    uint64_t gate, up;
};

// Fused PF128+ writes the intermediate directly into the gate buffer.
// PF64 and smaller streams can still use separate gate and up projections.
[[nodiscard]] constexpr uint64_t separate_ffn_rows(uint64_t rows, bool all_wide_fused) noexcept {
    return all_wide_fused ? std::min<uint64_t>(64, rows) : rows;
}

[[nodiscard]] constexpr uint64_t fp16_activation_bytes(
    uint64_t rows, uint32_t base_width, uint32_t ffn_width, bool all_wide_fused) noexcept {
    const auto intermediate = separate_ffn_rows(rows, all_wide_fused) * ffn_width;
    return std::max(rows * base_width, intermediate) * sizeof(uint16_t);
}

[[nodiscard]] constexpr FfnScratchBytes ffn_scratch_bytes(
    uint64_t rows, uint32_t width, bool all_wide_fused) noexcept {
    const uint64_t separate = separate_ffn_rows(rows, all_wide_fused) * width * sizeof(float);
    const uint64_t fused = rows * width * sizeof(uint16_t);
    return {std::max(fused, separate), separate};
}

// Byte offsets within the target compute queue's per-layer workspace.
// Q and FFN gate both start at zero. Each new phase follows a PM4 barrier.
struct LayerScratchLayout {
    uint64_t gate, k, v, up, proj, partial, required, total, wide_proj;
};

[[nodiscard]] constexpr LayerScratchLayout layer_scratch_layout(
    PrefillScratchRows rows, uint32_t q_width, uint32_t kv_width, uint32_t hidden,
    FfnScratchBytes ffn,uint64_t partial_bytes,uint32_t shared_live_rows=16, bool borrow_wide_up=false) noexcept {
    const uint64_t q = rows.activation * q_width * sizeof(float);
    const uint64_t kv = rows.activation * kv_width * sizeof(float);
    const uint64_t proj = ffn.gate + ffn.up;
    // Q, gate, K, V coexist. After attention, O and Down share a projection
    // destination that is disjoint from both FFN intermediates (including INT8 scales).
    // Only wide WMMA streams may borrow the Up region: O is consumed before
    // Gate/Up start; SiLU retires Up before Down starts. The fused Down input
    // occupies Gate, not Up. Short rows and Verify retain the original
    // disjoint address for their packed epilogues and Split-K partials.
    const uint64_t wide_proj=borrow_wide_up ? ffn.gate : proj;
    const uint64_t row_bytes=uint64_t(hidden)*sizeof(float);
    const uint64_t short_rows=borrow_wide_up ? std::max(std::min(rows.activation,uint64_t(32)),4*rows.verify) : rows.projection;
    const uint64_t required=std::max({2*(q+kv),proj+short_rows*row_bytes,
                                     wide_proj+rows.activation*row_bytes});
    // Shared-row attention only runs for M <= 16, after K and V have
    // reached the cache. Keep the first 16 rows of Q and gate live.
    const uint64_t partial=q+uint64_t(shared_live_rows)*q_width*sizeof(float);
    return {q, 2*q, 2*q + kv, ffn.gate, proj, partial, required,
            std::max(required, partial + partial_bytes),wide_proj};
}

// Snap live tail rows to the smallest pre-built StaticIB width in {8, 16, 32, 64, 128, 256, 512}.
[[nodiscard]] constexpr int32_t pf64_tile_width(
    int32_t live, int32_t max_prefill_m = 64, bool enable_pf384 = false) noexcept {
    if (live <= 8 || max_prefill_m <= 8) return 8;
    if (live <= 16 || max_prefill_m <= 16) return 16;
    if (live <= 32 || max_prefill_m <= 32) return 32;
    if (live <= 64 || max_prefill_m <= 64) return 64;
    if (live <= 128 || max_prefill_m <= 128) return 128;
    if (live <= 256 || max_prefill_m <= 256) return 256;
    if (enable_pf384 && live <= 384 && max_prefill_m >= 512) return 384;
    return 512;
}

// Multi-tier tail selector for {512, 384(opt), 256, 128, 64, 32, 16, 8, 1} KFD StaticIB dispatch.
[[nodiscard]] constexpr int32_t select_pf64_prefill_rows(
    int32_t remaining, int32_t capacity, int32_t max_prefill_m, bool tree,
    bool enable_pf384 = false) noexcept {
    if (max_prefill_m >= 512 && remaining >= 512 && capacity >= 512) return 512;
    if (enable_pf384 && max_prefill_m >= 512 && remaining >= 384 && capacity >= 384) return 384;
    if (max_prefill_m >= 256 && remaining >= 256 && capacity >= 256) return 256;
    if (max_prefill_m >= 128 && remaining >= 128 && capacity >= 128) return 128;
    if (max_prefill_m >= 64 && remaining >= 64 && capacity >= 64) return 64;
    if (max_prefill_m >= 32 && remaining >= 32 && capacity >= 32) return 32;
    if (max_prefill_m >= 16 && remaining >= 16 && capacity >= 16) return 16;
    if (tree && remaining >= 4 && remaining <= max_prefill_m &&
        capacity >= pf64_tile_width(remaining, max_prefill_m, enable_pf384)) {
        return remaining; // dispatched via 8-row or 16-row staged tail IB
    }
    return 1;
}

// Experimental Glimmer port 47 (default OFF): while no Global KV block has
// been evicted yet, the first 2,112 FP16 rows can use the existing 128-row
// W12 prefill stream instead of the compressed 64-row cap.  Boundary,
// remainder and post-eviction tiles keep the existing selection.
struct HotPf128Gate {
    bool     opt_in{false};
    bool     cold{false};
    bool     row_prefill{false};
    bool     has_wmma_pf_kernels{false};
    bool     restore_active{false};
    int32_t  max_prefill_m{0};
    int32_t  pos{0};
    int32_t  remaining{0};
    uint32_t cold_blocks{0};
    int32_t  hot_capacity{0};
    int32_t  swa_capacity{0};
};

[[nodiscard]] constexpr bool hot_pf128_eligible(const HotPf128Gate& g) noexcept {
    if (!g.opt_in || !g.cold || !g.row_prefill || !g.has_wmma_pf_kernels ||
        g.restore_active) return false;
    if (g.max_prefill_m < 128 || g.pos < 0 || g.remaining < 128 ||
        g.cold_blocks != 0u) return false;
    if (g.hot_capacity < 128 || g.swa_capacity < 128) return false;
    return g.pos <= g.hot_capacity - 128 && g.pos <= g.swa_capacity - 128;
}

// Width passed to the existing selector: 128 only for an admitted hot tile,
// otherwise the compressed one-group cap of 64 rows.
[[nodiscard]] constexpr int32_t cold_prefill_select_width(int32_t max_prefill_m,
                                                          bool hot_ok) noexcept {
    if (hot_ok && max_prefill_m >= 128) return 128;
    return max_prefill_m < 64 ? max_prefill_m : 64;
}

[[nodiscard]] constexpr int32_t single_wmma_tail(
    int32_t left, int32_t capacity, int32_t max_tile, bool enable_pf384 = false) noexcept {
    const bool pf384_ok = enable_pf384 && max_tile >= 512;
    const int tile = single_tail_tile(left, pf384_ok);
    if (tile && tile <= max_tile && tile <= capacity) return left;
    return select_pf64_prefill_rows(left, capacity, max_tile, true, pf384_ok);
}

// Port 35: largest supported row-prefill tile that fits before a prefix
// boundary. Unlike select_pf64_prefill_rows(), a padded tail never crosses the
// boundary; sub-8 remainders use scalar steps.
[[nodiscard]] constexpr int32_t boundary_prefill_rows(
    int32_t remaining, int32_t max_prefill_m, bool tree, bool enable_pf384 = false) noexcept {
    if (remaining <= 0 || max_prefill_m <= 0) return 0;
    if (max_prefill_m >= 512 && remaining >= 512) return 512;
    if (enable_pf384 && max_prefill_m >= 512 && remaining >= 384) return 384;
    if (max_prefill_m >= 256 && remaining >= 256) return 256;
    if (max_prefill_m >= 128 && remaining >= 128) return 128;
    if (max_prefill_m >= 64 && remaining >= 64) return 64;
    if (max_prefill_m >= 32 && remaining >= 32) return 32;
    if (max_prefill_m >= 16 && remaining >= 16) return 16;
    if (tree && remaining >= 8) return 8;
    return 1;
}

// Estimated milliseconds on RX 7800 XT + RTX 3060. See the 2026-12-27
// boundary sweep. A 32-row tile uses a different projection path than
// WMMA at 64+ rows. Only the final tile can contain padding.
struct DualPrefillTail { int live, ms; };

[[nodiscard]] constexpr DualPrefillTail dual_prefill_tail(
    int left, int capacity, int max_tile, bool enable_pf384 = false) noexcept {
    if (left <= 0) return {0, 0};
    const bool pf384_ok = enable_pf384 && max_tile >= 512;
    const int first = select_pf64_prefill_rows(left, capacity, max_tile, true, pf384_ok);
    if (left > max_tile || left > capacity) return {first, 0};
    const auto cost = [pf384_ok](int n) {
        if (n == 1) return 29;
        switch (pf64_tile_width(n, 512, pf384_ok)) {
        case 8: return 80;
        case 16: return 155;
        case 32: return 255;
        case 64: return 98;
        case 128: return 155;
        case 256: return 272;
        case 384: return 386;
        default: return 500;
        }
    };
    const int split = cost(first) + dual_prefill_tail(left - first, capacity - first, max_tile, pf384_ok).ms;
    if (left > 32 && left != first && pf64_tile_width(left, max_tile, pf384_ok) <= capacity &&
        cost(left) < split) return {left, cost(left)};
    return {first, split};
}

// Exact IQ3 group count for Path A (Pack=8) without exceeding VGPR budget.
[[nodiscard]] constexpr uint32_t pf64_iq3_groups(int32_t rows, int32_t pack = 8) noexcept {
    if (rows <= 0 || pack <= 0) return 0u;
    const uint64_t r = static_cast<uint64_t>(rows);
    const uint64_t p = static_cast<uint64_t>(pack);
    return static_cast<uint32_t>((r + p - 1ull) / p);
}

// The decode IB already contains both short tails. Each supported doubling
// from 32 through 512 rows adds one prebuilt stream. In compressed mode
// the FP16 prefix has its own 64-row stream in place of the 128-row one.
inline constexpr uint32_t kPrefillSliceBytes = 512u << 10;
[[nodiscard]] constexpr uint64_t prefill_ib_bytes(int32_t tile, bool split_hot,
                                                  bool enable_pf384 = false) noexcept {
    if (tile < 32) return 0;
    const auto streams = std::bit_width(static_cast<uint32_t>(tile / 32));
    const uint64_t extra_pf384 = (enable_pf384 && tile >= 512) ? 1u : 0u;
    // Port 47 keeps the independent hot 64-row stream when a 128-row stream
    // is also built; the default 64-row mode aliases the unused 128 slice.
    const uint64_t hot_stream = (split_hot && tile >= 64) ? 1u : 0u;
    return (streams + hot_stream + extra_pf384) * kPrefillSliceBytes;
}

} // namespace strata::kfd
