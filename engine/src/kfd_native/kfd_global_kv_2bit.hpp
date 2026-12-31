#pragma once
// Wave D: 1M (1,048,576) 2-bit OSKAR/KIVI Global KV Module for RX 7800 XT (gfx1101)
// Fits 13 Global NoPE layers x 2 KV heads x 128 head_dim x 1,048,576 tokens inside
// 1,895.04 MiB (<= 1,915 MiB target; total VRAM 15,837.04 MiB <= 15,872 MiB headless cap, 0 B swap).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>

namespace strata::kfd::kv2bit {

struct OskarKivi2BitConfig {
    static constexpr uint32_t kNumGlobalLayers = 13;
    static constexpr uint32_t kNumKvHeads      = 2;
    static constexpr uint32_t kHeadDim         = 128;
    static constexpr uint32_t kKvWidth         = kNumKvHeads * kHeadDim; // 256
    static constexpr uint32_t kMaxCtx          = 1u << 20;               // 1,048,576
    static constexpr uint32_t kSinkTokens      = 64;                     // FP16 pinned
    static constexpr uint32_t kRecentTokens    = 2048;                   // FP16 ring
    static constexpr uint32_t kColdTokens      = kMaxCtx - kSinkTokens - kRecentTokens; // 1,046,464
    static constexpr uint32_t kGroupSize       = 64;                     // 64 (sym fp16) or 32 (sym fp8)
    static constexpr uint32_t kAlignBytes      = 256;

    // Fixed RX 7800 XT headless allocations (MiB) from Wave D budget
    static constexpr uint32_t kTargetWeightsMiB = 11931;
    static constexpr uint32_t kDraftWeightsMiB  = 1784;
    static constexpr uint32_t kSwaKvFp16MiB     = 97;
    static constexpr uint32_t kDraftKvRingMiB   = 40;
    static constexpr uint32_t kActAndIbMiB      = 90;
    static constexpr uint32_t kFixedSubtotalMiB =
        kTargetWeightsMiB + kDraftWeightsMiB + kSwaKvFp16MiB + kDraftKvRingMiB + kActAndIbMiB; // 13,942
    static constexpr uint32_t kGlobalKvCapMiB   = 1915;
    static constexpr uint32_t kHeadlessVramMiB  = 15872;

    static_assert(kColdTokens == 1046464u);
    static_assert(kColdTokens % 64u == 0u && kColdTokens % 32u == 0u);
    static_assert(kFixedSubtotalMiB == 13942u);
    static_assert(kFixedSubtotalMiB + kGlobalKvCapMiB == 15857u);
    static_assert(kFixedSubtotalMiB + kGlobalKvCapMiB <= kHeadlessVramMiB);
};

// Option A (recommended): G=64 symmetric, FP16 scale, true 2.25 bpw (18 B / 64 elems, zero tail pad)
struct alignas(2) KChannelGroup64 {
    uint16_t q[8]{};    // 16 B: 64 x 2-bit codes (8 tokens/u16 x 8)
    uint16_t scale_h{}; //  2 B: IEEE-754 fp16 symmetric scale
};
static_assert(sizeof(KChannelGroup64) == 18u);

struct alignas(2) VTokenGroup64 {
    uint16_t q[8]{};    // 16 B: 64 x 2-bit codes (8 dims/u16 x 8)
    uint16_t scale_h{}; //  2 B: IEEE-754 fp16 symmetric scale
};
static_assert(sizeof(VTokenGroup64) == 18u);

// Option B: G=32 symmetric, FP8 (E4M3) scale, true 2.25 bpw (9 B / 32 elems, zero tail pad)
struct KChannelGroup32Fp8 {
    uint8_t q[8]{};     // 8 B: 32 x 2-bit codes (4 elems/byte x 8)
    uint8_t scale_e4{};
};
static_assert(sizeof(KChannelGroup32Fp8) == 9u);

// Planar VRAM descriptor for ONE global layer's K (or V) buffer (64 B aligned)
struct alignas(64) GlobalKvLayer2BitDesc {
    uint64_t sink_fp16_va{0};       // [64][256] fp16
    uint64_t cold_q_va{0};          // 66,973,696 B planar uint32_t
    uint64_t cold_scale_va{0};      //  8,371,712 B planar uint16_t (G=64) or uint8_t (G=32 fp8)
    uint64_t recent_fp16_va{0};     // [2048][256] fp16 ring buffer
    uint32_t cold_blocks_valid{0};  // committed 64-token cold blocks [0, 16351]
    uint32_t recent_head{0};        // ring write cursor [0, 2048)
    uint32_t recent_count{0};       // valid tokens in recent ring [0, 2048]
    uint32_t total_len{0};          // total committed sequence length [0, 1,048,576]
};
static_assert(sizeof(GlobalKvLayer2BitDesc) == 64);
static_assert(alignof(GlobalKvLayer2BitDesc) == 64);

struct alignas(64) GlobalKvPool2BitLayout {
    static constexpr uint64_t kSinkBytes   = uint64_t{OskarKivi2BitConfig::kSinkTokens}   * OskarKivi2BitConfig::kKvWidth * 2ull;        //     32,768 B
    static constexpr uint64_t kColdQBytes  = uint64_t{OskarKivi2BitConfig::kColdTokens}   * OskarKivi2BitConfig::kKvWidth / 4ull;        // 66,973,696 B
    static constexpr uint64_t kColdSBytes  = uint64_t{OskarKivi2BitConfig::kColdTokens}   * OskarKivi2BitConfig::kKvWidth / 64ull * 2ull;//  8,371,712 B
    static constexpr uint64_t kRecentBytes = uint64_t{OskarKivi2BitConfig::kRecentTokens} * OskarKivi2BitConfig::kKvWidth * 2ull;        //  1,048,576 B
    static constexpr uint64_t kPerKvBytes  = kSinkBytes + kColdQBytes + kColdSBytes + kRecentBytes;                                      // 76,426,752 B
    static constexpr uint64_t kPerLayerBytes = kPerKvBytes * 2ull;                                                                       // 152,853,504 B
    static constexpr uint64_t kTotal13LBytes = kPerLayerBytes * OskarKivi2BitConfig::kNumGlobalLayers;                                   // 1,987,095,552 B

    using Config = OskarKivi2BitConfig;
    static constexpr uint32_t kHot = Config::kSinkTokens + Config::kRecentTokens;
    static constexpr uint32_t blocks_for(uint32_t ctx) noexcept {
        return ctx <= kHot ? 0 : 1 + (ctx - kHot - 1) / Config::kGroupSize;
    }
    static constexpr uint64_t kQBlock = Config::kGroupSize * Config::kKvWidth / 4;
    static constexpr uint64_t kSBlock = Config::kKvWidth * sizeof(uint16_t);
    static constexpr uint64_t bytes_for(uint32_t ctx) noexcept {
        if (!ctx || ctx > Config::kMaxCtx) return 0;
        return (kSinkBytes + kRecentBytes + blocks_for(ctx) * (kQBlock + kSBlock))
             * 2 * Config::kNumGlobalLayers;
    }

    // A single-shot request has a known maximum number of committed K/V
    // rows. Spend the same budget on exact FP16 when the entire request fits.
    static constexpr uint32_t fp16_capacity(uint32_t ctx) noexcept {
        constexpr auto row = 2 * Config::kNumGlobalLayers * Config::kKvWidth * sizeof(uint16_t);
        return std::min(ctx, static_cast<uint32_t>(bytes_for(ctx) / row));
    }

    static_assert(kPerKvBytes == 76426752ull);
    static_assert(kPerKvBytes % OskarKivi2BitConfig::kAlignBytes == 0ull);
    static_assert(kTotal13LBytes == 1987095552ull);
    static_assert(kTotal13LBytes <= (uint64_t{OskarKivi2BitConfig::kGlobalKvCapMiB} << 20));
    static_assert(
        ((uint64_t{OskarKivi2BitConfig::kFixedSubtotalMiB} << 20) + kTotal13LBytes) <=
        (uint64_t{OskarKivi2BitConfig::kHeadlessVramMiB} << 20));

    GlobalKvLayer2BitDesc k_desc[OskarKivi2BitConfig::kNumGlobalLayers]{};
    GlobalKvLayer2BitDesc v_desc[OskarKivi2BitConfig::kNumGlobalLayers]{};
    uint64_t slab_base_va{0};
    uint64_t slab_bytes{kTotal13LBytes};
};

// Initialize planar GPU VA descriptors for all 13 Global NoPE layers from a single slab VA.
[[nodiscard]] inline GlobalKvPool2BitLayout init_global_kv_2bit_layout(
    uint64_t slab_base_va, uint32_t ctx = OskarKivi2BitConfig::kMaxCtx) noexcept {
    GlobalKvPool2BitLayout layout{};
    layout.slab_base_va = slab_base_va;
    layout.slab_bytes = GlobalKvPool2BitLayout::bytes_for(ctx);
    if(!layout.slab_bytes||!slab_base_va||(slab_base_va&255u)||layout.slab_bytes>UINT64_MAX-slab_base_va){
        layout.slab_bytes=0;layout.slab_base_va=0;return layout;
    }
    const auto blocks = GlobalKvPool2BitLayout::blocks_for(ctx);
    uint64_t off = slab_base_va;
    auto bind_one = [&](GlobalKvLayer2BitDesc& d) noexcept {
        // Place sink [0..63] and recent [64..2111] contiguously so Global layers can
        // alias layers[l].k_cache / v_cache directly onto sink_fp16_va (0 duplicate FP16 KV).
        d.sink_fp16_va   = off; off += GlobalKvPool2BitLayout::kSinkBytes;
        d.recent_fp16_va = off; off += GlobalKvPool2BitLayout::kRecentBytes;
        d.cold_q_va      = off; off += blocks * GlobalKvPool2BitLayout::kQBlock;
        d.cold_scale_va  = off; off += blocks * GlobalKvPool2BitLayout::kSBlock;
        d.cold_blocks_valid = 0;
        d.recent_head = 0;
        d.recent_count = 0;
        d.total_len = 0;
    };
    for (uint32_t l = 0; l < OskarKivi2BitConfig::kNumGlobalLayers; ++l) {
        bind_one(layout.k_desc[l]);
        bind_one(layout.v_desc[l]);
    }
    return layout;
}

// ============================================================================
// Shelf-ported RotG4:k5v4 Global KV Layout (RHT-128 + g=32 hierarchical scales)
// K = 5-bit Gauss5 (88 B/head), V = 4-bit Adaptive Gauss4/MidRise16 (72 B/head)
// 256K (262,144 tok) = 1,058.4 MiB <= 1,915 MiB budget; max 458,752 tok (1,838 MiB)
// ============================================================================
struct RotG4KvLayout {
    using Config = OskarKivi2BitConfig;
    static constexpr uint32_t kKSlotBytes  = 88u;  // 64B nibbles + 16B MSB + 8B hdr
    static constexpr uint32_t kVSlotBytes  = 72u;  // 64B nibbles + 8B hdr
    static constexpr uint32_t kHot         = Config::kSinkTokens + Config::kRecentTokens; // 2112
    static constexpr uint32_t kMaxCtx      = 458752u; // 448 KiB tokens (~1,838.4 MiB <= 1,915 MiB)
    static constexpr uint64_t kSinkBytes   = GlobalKvPool2BitLayout::kSinkBytes;
    static constexpr uint64_t kRecentBytes = GlobalKvPool2BitLayout::kRecentBytes;
    static constexpr uint64_t kKBlockBytes = uint64_t{Config::kGroupSize} * Config::kNumKvHeads * kKSlotBytes; // 11,264 B
    static constexpr uint64_t kVBlockBytes = uint64_t{Config::kGroupSize} * Config::kNumKvHeads * kVSlotBytes; //  9,216 B

    static constexpr uint32_t blocks_for(uint32_t ctx) noexcept {
        return ctx <= kHot ? 0u : 1u + (ctx - kHot - 1u) / Config::kGroupSize;
    }
    static constexpr uint64_t bytes_for(uint32_t ctx) noexcept {
        if (!ctx || ctx > kMaxCtx) return 0ull;
        const uint64_t blks = blocks_for(ctx);
        const uint64_t per_k = (kSinkBytes + kRecentBytes + blks * kKBlockBytes + 255ull) & ~255ull;
        const uint64_t per_v = (kSinkBytes + kRecentBytes + blks * kVBlockBytes + 255ull) & ~255ull;
        return (per_k + per_v) * Config::kNumGlobalLayers;
    }

    static_assert(kKBlockBytes == 11264ull && (kKBlockBytes % 16ull == 0ull));
    static_assert(kVBlockBytes == 9216ull && (kVBlockBytes % 16ull == 0ull));
};
static_assert(RotG4KvLayout::bytes_for(262144u) <= (uint64_t{OskarKivi2BitConfig::kGlobalKvCapMiB} << 20));
static_assert(RotG4KvLayout::bytes_for(RotG4KvLayout::kMaxCtx) <= (uint64_t{OskarKivi2BitConfig::kGlobalKvCapMiB} << 20));

[[nodiscard]] inline GlobalKvPool2BitLayout init_global_kv_rotg4_layout(
    uint64_t slab_base_va, uint32_t ctx) noexcept {
    GlobalKvPool2BitLayout layout{};
    layout.slab_base_va = slab_base_va;
    layout.slab_bytes = RotG4KvLayout::bytes_for(ctx);
    if(!layout.slab_bytes||!slab_base_va||(slab_base_va&255u)||layout.slab_bytes>UINT64_MAX-slab_base_va){
        layout.slab_bytes=0;layout.slab_base_va=0;return layout;
    }
    const uint64_t blocks = RotG4KvLayout::blocks_for(ctx);
    uint64_t off = slab_base_va;
    auto bind_kv = [&](GlobalKvLayer2BitDesc& d, uint64_t blk_bytes) noexcept {
        const uint64_t start = off;
        d.sink_fp16_va   = off; off += RotG4KvLayout::kSinkBytes;
        d.recent_fp16_va = off; off += RotG4KvLayout::kRecentBytes;
        d.cold_q_va      = off; off += blocks * blk_bytes;
        d.cold_scale_va  = 0ull;
        off = start + (((off - start) + 255ull) & ~255ull);
        d.cold_blocks_valid = 0;
        d.recent_head = 0;
        d.recent_count = 0;
        d.total_len = 0;
    };
    for (uint32_t l = 0; l < OskarKivi2BitConfig::kNumGlobalLayers; ++l) {
        bind_kv(layout.k_desc[l], RotG4KvLayout::kKBlockBytes);
        bind_kv(layout.v_desc[l], RotG4KvLayout::kVBlockBytes);
    }
    return layout;
}

// Physical current allocation and both upcoming KV slabs, not the
// historical fixed 30B/DFlash budget. Driver allocations continue enforcing
// the real per-device no-substitution cap for all later workspace.
[[nodiscard]] constexpr bool fits_live_kv_budget(uint64_t used,uint64_t cap,
        uint64_t fp16_bytes,uint64_t codec_bytes,uint64_t page=4096) noexcept {
    if(!codec_bytes||!page||(page&(page-1))||used>cap)return false;
    if(fp16_bytes>UINT64_MAX-(page-1)||codec_bytes>UINT64_MAX-(page-1))return false;
    const auto rounded=[&](uint64_t bytes)->uint64_t{return (bytes+page-1)&~(page-1);};
    const auto a=rounded(fp16_bytes),b=rounded(codec_bytes);
    return a<=cap-used&&b<=cap-used-a;
}
// IEEE-754 float32 <-> float16 helpers (hardware-free C++23)
[[nodiscard]] inline uint16_t f32_to_f16_bits(float v) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(v);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp_raw = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp_raw == 0xFFu) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t exp = static_cast<int32_t>(exp_raw) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t round_bias = half_bit - 1u + ((mant >> shift) & 1u);
        return static_cast<uint16_t>(sign | ((mant + round_bias) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t round_bias = 0xFFFu + ((mant >> 13) & 1u);
    const uint32_t rounded = (static_cast<uint32_t>(exp) << 10) + ((mant + round_bias) >> 13);
    if (rounded >= 0x7C00u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | rounded);
}

[[nodiscard]] inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(u);
}

// Fast Walsh-Hadamard Transform (orthogonal, length 128, scaled by 1/sqrt(128))
// Preserves inner products: <H q, H k> == <q, k> while spreading K channel outliers.
inline void fwht_128_inplace(std::span<float, 128> x) noexcept {
    for (size_t len = 1; len < 128; len <<= 1) {
        for (size_t i = 0; i < 128; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j]       = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (float& v : x) v *= kInvSqrt128;
}

// Symmetric mid-riser 2-bit pack/unpack for G=64 (codes {0,1,2,3} -> {-1.5, -0.5, +0.5, +1.5})
[[nodiscard]] inline KChannelGroup64 pack_2bit_group64(std::span<const float, 64> x) noexcept {
    KChannelGroup64 out{};
    float max_abs = 0.0f;
    for (float v : x) {
        if (std::isfinite(v)) max_abs = std::max(max_abs, std::fabs(v));
    }
    if (max_abs == 0.0f) {
        out.scale_h = 0u;
        for (uint16_t& w : out.q) w = 0xAAAAu;
        return out;
    }
    const float s = std::min(max_abs / 1.5f, 65504.0f);
    out.scale_h = f32_to_f16_bits(s);
    const float s_q = f16_bits_to_f32(out.scale_h);
    const float inv_s = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
    for (uint32_t i = 0; i < 64u; ++i) {
        const float xv = std::isfinite(x[i]) ? x[i] : 0.0f;
        const int qi = (s_q > 0.0f)
            ? std::clamp(static_cast<int>(std::lrintf(xv * inv_s + 1.5f)), 0, 3)
            : 2;
        out.q[i >> 3] |= static_cast<uint16_t>(static_cast<uint32_t>(qi) << (2u * (i & 7u)));
    }
    return out;
}

inline void unpack_2bit_group64(const KChannelGroup64& grp, std::span<float, 64> out) noexcept {
    const float s = f16_bits_to_f32(grp.scale_h);
    for (uint32_t i = 0; i < 64u; ++i) {
        const uint32_t q = (static_cast<uint32_t>(grp.q[i >> 3]) >> (2u * (i & 7u))) & 0x3u;
        out[i] = (static_cast<float>(q) - 1.5f) * s;
    }
}


// COv5 kernarg structs matching extern "C" kernels in glimmer_global_kv_2bit_gfx1101.hpp
struct alignas(8) KvEvictFp16To2BitArgs {
    uint64_t recent_fp16;
    uint64_t cold_q;
    uint64_t cold_scale;
    uint32_t recent_read_head;
    uint32_t cold_block_idx;
    int32_t  apply_fwht;
    int32_t  pad0;
};
static_assert(alignof(KvEvictFp16To2BitArgs) == 8);
static_assert(offsetof(KvEvictFp16To2BitArgs, recent_read_head) == 24);
static_assert(offsetof(KvEvictFp16To2BitArgs, cold_block_idx) == 28);
static_assert(offsetof(KvEvictFp16To2BitArgs, apply_fwht) == 32);
static_assert(sizeof(KvEvictFp16To2BitArgs) == 40);

struct alignas(8) Gqa16Global2BitArgs {
    uint64_t q_in;
    uint64_t gate_in;
    uint64_t k_sink_fp16;
    uint64_t v_sink_fp16;
    uint64_t k_cold_q;
    uint64_t k_cold_scale;
    uint64_t v_cold_q;
    uint64_t v_cold_scale;
    uint64_t out_f32;
    uint64_t base_pos;
    uint64_t tree_k;
    uint64_t tree_v;
    uint64_t masks;
    float    attn_scale;
    uint32_t pad0;
};
static_assert(alignof(Gqa16Global2BitArgs) == 8);
static_assert(offsetof(Gqa16Global2BitArgs, base_pos) == 72);
static_assert(offsetof(Gqa16Global2BitArgs, masks) == 96);
static_assert(offsetof(Gqa16Global2BitArgs, attn_scale) == 104);
static_assert(sizeof(Gqa16Global2BitArgs) == 112);

// Pass 1: Cooperative 8-wave Block-Wise Softmax Split-K over Cold RotG4:k5v4 only.
// Grid: (2, ceil(rows / 2), num_splits), Block: (256, 1, 1), LDS: 8192 B (0 bank conflict).
// Prepared queries live in the dead F32 attention output until P1 finishes;
// P2 is the next writer and still receives the original unrotated query.
// This contract is specific to the existing 32Q/2KV/D128 RotG4 split route,
// not a new model or codec admission.
struct PreparedRotG4QPlan { uint32_t heads, rows; uint64_t bytes; };
[[nodiscard]] constexpr std::optional<PreparedRotG4QPlan> prepared_rotg4_q_plan(
    bool ready,uint32_t qheads,uint32_t kvheads,uint32_t dim,
    uint32_t rows,uint32_t splits,uint64_t q,uint64_t q_cap,
    uint64_t out,uint64_t out_cap) noexcept {
    if(!ready||qheads!=32||kvheads!=2||dim!=128||!rows||rows>16||
       (splits!=16&&splits!=32)||uint64_t(rows)*qheads*splits>8192||
       !q||!out||(q&3u)||(out&3u))return {};
    const uint64_t bytes=uint64_t(rows)*qheads*dim*sizeof(float);
    if(bytes>q_cap||bytes>out_cap||bytes>UINT64_MAX-q||bytes>UINT64_MAX-out||
       !(q+bytes<=out||out+bytes<=q))return {};
    return PreparedRotG4QPlan{qheads,rows,bytes};
}
struct alignas(8) PrepareRotG4QArgs {
    uint64_t q,prepared,base_pos,masks;
    float attn_scale;
    uint32_t rows;
};
static_assert(sizeof(PrepareRotG4QArgs)==40);
struct alignas(8) Gqa16GlobalRotG4SplitP1Args {
    uint64_t q_in;
    uint64_t k_cold_q;
    uint64_t v_cold_q;
    uint64_t part_a;      // [rows, 32, num_splits, 128] float (rotated V accumulator)
    uint64_t part_m;      // [rows, 32, num_splits] float (base-2 max score)
    uint64_t part_l;      // [rows, 32, num_splits] float (unnormalized weight sum)
    uint64_t base_pos;    // const int32_t*
    uint64_t masks;       // const uint16_t* (nullptr for causal prefill/AR)
    float    attn_scale;
    uint32_t total_rows;
    uint32_t num_splits;
    uint32_t pad0;
};
static_assert(alignof(Gqa16GlobalRotG4SplitP1Args) == 8);
static_assert(offsetof(Gqa16GlobalRotG4SplitP1Args, base_pos) == 48);
static_assert(offsetof(Gqa16GlobalRotG4SplitP1Args, attn_scale) == 64);
static_assert(offsetof(Gqa16GlobalRotG4SplitP1Args, num_splits) == 72);
static_assert(sizeof(Gqa16GlobalRotG4SplitP1Args) == 80);

// Tree verification rows share the same committed hot prefix. Only the
// per-row suffix ancestry differs. Pairing even rows avoids a padded query.
struct RotG4TreePairPlan { uint32_t grid_x,grid_y; };
[[nodiscard]] constexpr std::optional<RotG4TreePairPlan> rotg4_tree_pair_plan(
    bool ready,uint32_t qheads,uint32_t kvheads,uint32_t dim,uint32_t rows,
    uint64_t masks,uint64_t tree_k,uint64_t tree_v) noexcept {
    if(!ready||qheads!=32||kvheads!=2||dim!=128||rows!=16||
       !masks||(masks&1u)||!tree_k||!tree_v||((tree_k|tree_v)&7u))return {};
    return RotG4TreePairPlan{8,8};
}
// Pass 2: Deterministic ascending Split-K merge in rotated space + single inverse WHT-128
// + Sink-64 + Recent-2048 + Tree suffix (Q_GRP=4, 0 B LDS). Grid: (8, rows, 1), Block: (32, 1, 1).
struct alignas(8) Gqa16GlobalRotG4SplitP2Args {
    uint64_t q_in;
    uint64_t gate_in;
    uint64_t k_sink_fp16;
    uint64_t v_sink_fp16;
    uint64_t part_a;
    uint64_t part_m;
    uint64_t part_l;
    uint64_t out_f32;
    uint64_t base_pos;
    uint64_t tree_k;
    uint64_t tree_v;
    uint64_t masks;
    float    attn_scale;
    uint32_t total_rows;
    uint32_t num_splits;
    uint32_t pad0;
};
static_assert(alignof(Gqa16GlobalRotG4SplitP2Args) == 8);
static_assert(offsetof(Gqa16GlobalRotG4SplitP2Args, out_f32) == 56);
static_assert(offsetof(Gqa16GlobalRotG4SplitP2Args, masks) == 88);
static_assert(offsetof(Gqa16GlobalRotG4SplitP2Args, num_splits) == 104);
static_assert(sizeof(Gqa16GlobalRotG4SplitP2Args) == 112);

} // namespace strata::kfd::kv2bit
