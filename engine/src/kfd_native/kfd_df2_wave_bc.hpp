#pragma once
// Hardware-free C++23 Wave B (Dynamic 48K Shortlist + Fused Top-2 / INT8 ABI)
// and Wave C (Hybrid HistoryCopy + Neural Draft Arbitrator) types.
// Zero <linux/kfd_ioctl.h>, zero HIP, zero ROCr dependencies.

#include "../glimmer/glimmer_config.hpp"
#include "strata/common/gfx1101_projection.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <utility>
#include <span>
#include <stdexcept>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace strata::kfd {

// ============================================================================
// Wave B: Dynamic 48K Shortlist (32K Fixed + 16K Dynamic) & Fused Top-2 / INT8 ABI
// ============================================================================
inline constexpr int32_t kDraftRows = 49152;

// df2_pack_tap_f16_vec4_kernel converts four FP32 columns per thread.
// One 6656-wide row fits exactly in thirteen 128-thread workgroups.
struct alignas(8) Df2PackTapVec4Args {
    uint64_t layer_input, taps;
    int32_t tap_slot;
    int32_t H = glimmer::DFlash2Config::kHiddenSize;

    struct Grid { uint32_t x, y, threads; };
    [[nodiscard]] static constexpr Grid grid(uint32_t rows) noexcept {
        constexpr uint32_t threads = 128;
        constexpr uint32_t width = glimmer::DFlash2Config::kHiddenSize;
        static_assert(width % (4 * threads) == 0);
        return {width / (4 * threads), rows, threads};
    }
};

// The injector gathers by tree node ID, independent of accepted path depth.
// Each 16-row projection writes one half of each layer in Tree32 mode.
struct Df2ContextProjection {
    static constexpr int32_t block_rows = glimmer::DFlash2Config::kBlockSize;
    static constexpr int32_t window = glimmer::DFlash2Config::kSwaWindow;
    bool tree32;

    // Draft attention first runs at prompt_end and only advances. Skip
    // blocks strictly before its window without regrouping any live rows.
    // A return value of rows skips the whole tile, including a short tail.
    [[nodiscard]] static constexpr int32_t first_prefill_offset(
        int32_t pos, int32_t rows, int32_t prompt_end) noexcept {
        const int32_t expired = std::max(0, prompt_end - pos - window);
        return expired >= rows ? rows : expired / block_rows * block_rows;
    }

    [[nodiscard]] constexpr uint64_t offset(uint32_t layer, uint32_t row = 0) const noexcept {
        const uint64_t rows = tree32 ? 2 * block_rows : block_rows;
        return (layer * rows + row) * 1024 * sizeof(float);
    }

    [[nodiscard]] static constexpr bool needs_upper(std::span<const uint8_t> nodes) noexcept {
        return std::any_of(nodes.begin(), nodes.end(), [](uint8_t node) { return node >= block_rows; });
    }
};

// After a target prefill tile retires, ACE can borrow the per-layer
// workspace until its context fence. FC output dies at the RMS barrier.
// Its storage then holds five pairs of K/V planes, with normalized inputs
// kept separate until every 16-row projection has finished.
struct Df2PrefillProjection {
    using Config = glimmer::DFlash2Config;
    static constexpr uint64_t kv_bytes = Config::kNumKvHeads * Config::kHeadDim * sizeof(float);
    static constexpr uint64_t norm_bytes = Config::kHiddenSize * sizeof(uint16_t);
    static_assert(Config::kHiddenSize * sizeof(float) <= 2 * Config::kNumLayers * kv_bytes);
    int32_t rows;

    constexpr uint64_t k_offset(int layer, int sub = 0) const noexcept {
        return (2 * layer * rows + sub) * kv_bytes;
    }
    constexpr uint64_t v_offset(int layer, int sub = 0) const noexcept {
        return k_offset(layer, sub) + rows * kv_bytes;
    }
    constexpr uint64_t norm_offset() const noexcept { return k_offset(Config::kNumLayers); }
    constexpr uint64_t bytes() const noexcept { return norm_offset() + rows * norm_bytes; }

    static constexpr int limit(int tile, uint64_t available) noexcept {
        for (int n : {128, 64, 32})
            if (n <= tile && Df2PrefillProjection{n}.bytes() <= available) return n;
        return 0;
    }
    static constexpr int next(int remaining, int maximum) noexcept {
        for (int n : {128, 64, 32})
            if (n <= remaining && n <= maximum) return n;
        return Config::kBlockSize;
    }
};

// Wide prefill and drafting run in separate phases on the main queue.
// During Tree16 decode, the ACE context projection can still read the
// first block of taps. Never lend that block or any persistent state.
struct Df2DraftWorkspace {
    using Config = glimmer::DFlash2Config;
    static constexpr uint64_t verify_bytes = Config::kBlockSize * 5ull * Config::kHiddenSize * sizeof(uint16_t);
    static constexpr uint64_t kv_row_bytes =
        2ull * Config::kNumLayers * Config::kNumKvHeads * Config::kHeadDim * sizeof(uint16_t);

    uint64_t base{}, capacity{}, used{};

    static constexpr Df2DraftWorkspace after_verify(uint64_t taps, uint64_t bytes) noexcept {
        if (!taps || bytes <= verify_bytes || taps > UINT64_MAX - bytes) return {};
        return {taps + verify_bytes, bytes - verify_bytes};
    }

    // Preserve the page alignment of standalone VRAM allocations. A miss
    // leaves the space available for subsequent smaller temporaries.
    [[nodiscard]] constexpr uint64_t take(uint64_t bytes) noexcept {
        if (!base || used > capacity || !bytes || bytes > capacity - used || bytes > UINT64_MAX - 4095) return 0;
        const uint64_t aligned = (bytes + 4095) & ~uint64_t{4095};
        if (aligned > capacity - used || base > UINT64_MAX - used - aligned) return 0;
        const auto address = base + used;
        used += aligned;
        return address;
    }

    static constexpr bool single_shot_eligible(bool enabled,bool multi,bool row_pf,bool tree,bool tree32,
                                        bool linear,bool cold,bool verify_bench) noexcept {
        return enabled && !multi && row_pf && tree && !tree32 && !linear && !cold && !verify_bench;
    }

    // Spend only the bytes already saved. Retain up to 256 answer tokens
    // for a retry, bounded by the target ring and rounded to whole blocks.
    [[nodiscard]] constexpr int32_t slack(uint64_t target_slack,uint64_t reclaimed = 0) const noexcept {
        constexpr uint64_t block = Config::kBlockSize;
        const auto available=used>UINT64_MAX-reclaimed?UINT64_MAX:used+reclaimed;
        const auto extra = available / (kv_row_bytes * block);
        return static_cast<int32_t>(block * std::max<uint64_t>(1,
            std::min({1 + extra, target_slack / block, 256 / block})));
    }
};

// Draft queue phases are separated by explicit IB barriers. Reuse only
// non-overlapping lifetimes: conv split output dies before O/Down, and
// Q/K/V + attention die before gate/up. Context (ACE) stays separate.
struct Df2TransientPlan {
    uint64_t dyn_part{},proj{},attention_phase{},ffn{},phase_bytes{},proj_bytes{};
    constexpr Df2TransientPlan(uint32_t rows,uint32_t hidden,uint32_t inter,
                               bool conv4,bool o2,bool down4) noexcept
      : dyn_part(conv4?4ull*rows*1664*4:0),
        proj(uint64_t(rows)*hidden*4*std::max(o2?2u:1u,down4?4u:1u)),
        attention_phase(uint64_t(rows)*(4096+1024+1024)*4+uint64_t(rows)*4096*2),
        ffn(uint64_t(rows)*inter*2),
        phase_bytes(std::max(attention_phase,ffn)),proj_bytes(std::max(dyn_part,proj)) {}
};

// Each 256-thread partition aligns its first float4 down. An unaligned
// start can use three of the register slots before reaching the first ID.
[[nodiscard]] inline constexpr int32_t draft_topk_values_per_thread(int32_t chunk) noexcept {
    const int32_t needed = chunk + ((chunk & 3) ? 3 : 0);
    return needed <= 2048 ? 8 : (needed <= 3328 ? 13 : 16);
}

// Physical coverage of the legacy 64-part register kernel and the new
// aligned variable-partition path. The latter is mandatory only when the
// legacy geometry cannot cover every logit, otherwise explicitly opt-in.
struct DraftDynamicTopKPlan {
    bool dynamic{};
    uint32_t parts{},chunk{},merge_lds_bytes{};
};
[[nodiscard]] constexpr std::optional<DraftDynamicTopKPlan> draft_dynamic_topk_plan(
        uint32_t vocab,bool requested) noexcept {
    if(!vocab||vocab%16||vocab>static_cast<uint32_t>(INT32_MAX))return {};
    const uint32_t old_chunk=(vocab+63u)/64u;
    const bool legacy=old_chunk+((old_chunk&3u)?3u:0u)<=4096u&&uint64_t(old_chunk)*63u<vocab;
    if(legacy&&!requested)return DraftDynamicTopKPlan{false,64,old_chunk,0};
    constexpr uint32_t span=4096u;
    const uint32_t parts=vocab/span+(vocab%span!=0);
    const uint32_t groups=vocab/16u;
    const uint32_t chunk=(groups/parts+(groups%parts!=0))*16u;
    if(!parts||chunk>span||uint64_t(parts-1)*chunk>=vocab)return {};
    // One uint32 per sorted run in dynamic LDS; actual wave32 ABI cap.
    if(uint64_t(parts)*sizeof(uint32_t)>65536u)return {};
    return DraftDynamicTopKPlan{true,parts,chunk,parts*uint32_t(sizeof(uint32_t))};
}
[[nodiscard]] constexpr std::pair<uint32_t,uint32_t> draft_dynamic_topk_range(
        uint32_t vocab,DraftDynamicTopKPlan p,uint32_t part) noexcept {
    if(part>=p.parts)return {vocab,vocab};
    const auto beg=std::min<uint64_t>(vocab,uint64_t(part)*p.chunk);
    return {static_cast<uint32_t>(beg),static_cast<uint32_t>(std::min<uint64_t>(vocab,beg+p.chunk))};
}
[[nodiscard]] constexpr int32_t effective_draft_vocab(int32_t vocab,int32_t limit) noexcept {
    if(vocab<=0)return 0;
    if(limit<1024||limit>=vocab)return vocab;
    return static_cast<int32_t>(std::min<uint64_t>(vocab,(uint64_t(limit)+63u)&~uint64_t{63}));
}

// Logical tile -> original REPACK16 group. An empty table means identity.
// Select recent prompt groups first and fill every other slot in vocabulary
// order. Strictly increasing tile IDs preserve the top-k tie break.
struct DraftTileWorkspace {
    std::vector<uint64_t> chosen; // one bit per 16-token tile
    std::vector<int32_t> tiles;
    std::vector<int32_t> sparse; // distinct prompt tiles for a small live set
};
// Fill reusable host scratch. No GPU mapping reads are needed.
inline void build_draft_tiles(int32_t vocab, int32_t rows,
    std::span<const int32_t> prompt_with_bos,DraftTileWorkspace& ws) {
    auto& tiles=ws.tiles;
    tiles.clear();
    if (rows <= 0 || rows >= vocab || rows % 16 || vocab % 16 || prompt_with_bos.empty()) return;
    // The runner prepends BOS even for raw text. It gives no evidence of
    // which vocabulary the request needs. Later occurrences still count.
    const auto prompt = prompt_with_bos.subspan(1);
    const int32_t count=rows/16, fixed=count-count/3;
    if(count==fixed)return;
    // Only the most recent distinct dynamic tiles matter. A prompt made
    // solely of fixed-prefix tokens needs neither a bitmap nor a remap.
    const auto eligible=[=](int32_t id){return id>=fixed*16 && id<vocab;};
    auto& chosen=ws.chosen;
    const size_t words=(size_t(vocab/16)+63u)/64u;
    int32_t left=count-fixed, highest=0;
    // When every prompt tile fits the dynamic budget, recency cannot evict
    // a tile. Gather a sparse exact set instead of clearing/scanning a bitmap
    // proportional to an unrelated vocabulary (e.g. one rare ID near its end).
    if (prompt.size()<=static_cast<size_t>(left) && prompt.size()<words) {
        auto& picks=ws.sparse;
        picks.clear();
        for (int32_t id:prompt) if(eligible(id)) {
            const auto tile=id/16;
            highest=std::max(highest,tile);
            picks.push_back(tile);
        }
        if(highest<count)return;
        std::sort(picks.begin(),picks.end());
        picks.erase(std::unique(picks.begin(),picks.end()),picks.end());
        left-=static_cast<int32_t>(picks.size());
        size_t j=0;
        int32_t cursor=fixed;
        while(left) {
            if(j<picks.size() && picks[j]==cursor) ++j;
            else --left;
            ++cursor;
        }
        tiles.reserve(count);
        tiles.resize(cursor);
        std::iota(tiles.begin(),tiles.end(),0);
        tiles.insert(tiles.end(),picks.begin()+static_cast<std::ptrdiff_t>(j),picks.end());
        return;
    }
    bool initialized=false;
    for(size_t end=prompt.size();end && left;) {
        const size_t begin=end>=64?end-64:0;
        // Reduce rather than branching per token: most tokens in a long
        // prompt belong to the fixed prefix. GCC/Clang vectorize this scan.
        unsigned any=0;
        for(size_t j=begin;j<end;++j)any|=unsigned(eligible(prompt[j]));
        if(any) {
            if(!initialized){chosen.assign(words,0);initialized=true;}
            for(size_t j=end;j>begin && left;){
                const int32_t id=prompt[--j];
                if(!eligible(id))continue;
                const int32_t tile=id/16;
                auto& word=chosen[size_t(tile)/64];
                const uint64_t bit=uint64_t{1}<<(tile%64);
                if(!(word&bit)){word|=bit;--left;highest=std::max(highest,tile);}
            }
        }
        end=begin;
    }
    if(highest<count)return; // selection and lowest-ID fill produce identity
    tiles.reserve(count);
    tiles.resize(fixed);
    std::iota(tiles.begin(),tiles.end(),0);
    // Fill the lowest unselected dynamic IDs first, then emit the rest by
    // set-bit traversal. No per-tile probes across unused vocabulary gaps.
    int32_t cursor=fixed;
    for(;left;++cursor) {
        tiles.push_back(cursor);
        left-=int32_t(!(chosen[size_t(cursor)/64]&(uint64_t{1}<<(cursor%64))));
    }
    for(size_t wi=size_t(cursor)/64;wi<=size_t(highest)/64;++wi) {
        uint64_t bits=chosen[wi];
        if(wi==size_t(cursor)/64)bits&=(~uint64_t{0})<<(cursor%64);
        while(bits) {
            tiles.push_back(static_cast<int32_t>(wi*64+std::countr_zero(bits)));
            bits&=bits-1;
        }
    }

}
[[nodiscard]] inline std::vector<int32_t> draft_tiles(
    int32_t vocab,int32_t rows,std::span<const int32_t> prompt_with_bos) {
    DraftTileWorkspace ws;
    build_draft_tiles(vocab,rows,prompt_with_bos,ws);
    return std::move(ws.tiles);
}

// A multi-request IB keeps the same GPU pointer. Restore the identity
// mapping explicitly when a new prompt needs no high-vocabulary tiles.
struct DraftTilePublication {
    DraftTileWorkspace work;
    std::vector<int32_t> published;
    bool primed{};
    const int32_t* owner{};
    size_t owner_size{};
    // The GPU never writes the resident map. For the same allocation compare
    // the host representations, and never touch unchanged GTT prefix/suffix.
    static std::pair<size_t,size_t> dirty_span(std::span<const int32_t> a,
            std::span<const int32_t> b,size_t n) noexcept {
        if(a.empty()&&b.empty())return {n,n};
        auto value=[](auto v,size_t i){return v.empty()?int32_t(i):v[i];};
        size_t first=0,last=n;
        while(first<last && value(a,first)==value(b,first))++first;
        while(last>first && value(a,last-1)==value(b,last-1))--last;
        return {first,last};
    }
    bool prepare(std::span<int32_t> resident,int32_t vocab,
                 std::span<const int32_t> prompt,bool skip_identical) {
        if (resident.size()>size_t(INT32_MAX)/16 || resident.empty()) return false;
        build_draft_tiles(vocab,static_cast<int32_t>(resident.size()*16),prompt,work);
        size_t first=0,last=resident.size();
        if(skip_identical&&primed&&owner==resident.data()&&owner_size==resident.size()) {
            auto dirty=dirty_span(published,work.tiles,resident.size());
            first=dirty.first;last=dirty.second;
            if(first==last)return false;
        }
        auto out=resident.subspan(first,last-first);
        if(work.tiles.empty())std::iota(out.begin(),out.end(),static_cast<int32_t>(first));
        else std::copy_n(work.tiles.begin()+static_cast<std::ptrdiff_t>(first),out.size(),out.begin());
        published.swap(work.tiles);
        primed=true;owner=resident.data();owner_size=resident.size();
        return true;
    }
    void reset() noexcept {primed=false;owner=nullptr;owner_size=0;published.clear();}
};
inline void prepare_draft_tiles(std::span<int32_t> resident,int32_t vocab,
                                std::span<const int32_t> prompt_with_bos) {
    DraftTilePublication p;
    (void)p.prepare(resident,vocab,prompt_with_bos,false);
}

struct alignas(8) Df2Q6kTop2ShortlistArgs {
    uint64_t d_w_q6k_rep16;
    uint64_t d_x_f16;
    uint64_t d_slot_to_tok;
    uint64_t d_part_val;
    uint64_t d_part_idx;
    int32_t  M_slots;
    int32_t  V_shortlist;
    int32_t  K;
    int32_t  num_tiles;
    float    output_mult;
    int32_t  use_remap;
};
static_assert(sizeof(Df2Q6kTop2ShortlistArgs) == 64);

struct alignas(8) Df2Top2MergeArgs {
    uint64_t d_part_val;
    uint64_t d_part_idx;
    uint64_t d_top_val;
    uint64_t d_top_idx;
    int32_t  M_slots;
    int32_t  num_tiles;
    int32_t  out_k_stride;
    int32_t  pad0;
};
static_assert(sizeof(Df2Top2MergeArgs) == 48);

struct alignas(8) Df2ConvS0Vec4I8Args {
    uint64_t d_x_f32;
    uint64_t d_dyn_f32;
    uint64_t d_base_f32;
    uint64_t d_out_f16;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    int32_t  M;
    int32_t  H;
};
static_assert(sizeof(Df2ConvS0Vec4I8Args) == 56);

struct alignas(8) Df2ConvS1ResRmsNormI8Args {
    uint64_t d_x_f32;
    uint64_t d_dyn_f32;
    uint64_t d_base_f32;
    uint64_t d_res_f32;
    uint64_t d_w_next;
    uint64_t d_out_f32;
    uint64_t d_out_f16;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    int32_t  M;
    int32_t  H;
    float    eps;
    int32_t  pad0;
};
static_assert(sizeof(Df2ConvS1ResRmsNormI8Args) == 88);

struct alignas(8) Df2GemmWmmaQ4kI8Args {
    uint64_t d_w_q4k_rep16;
    uint64_t d_xq8;
    uint64_t d_xscale;
    uint64_t d_y_f32;
    int32_t  M;
    int32_t  N;
    int32_t  K;
    float    output_mult;
};
static_assert(sizeof(Df2GemmWmmaQ4kI8Args) == 48);

struct alignas(8) Df2GemmWmmaQ4kQkvI8Args {
    uint64_t d_wq, d_wk, d_wv;
    uint64_t d_xq8, d_xscale;
    uint64_t d_yq, d_yk, d_yv;
    int32_t  M, Nq, Nk, Nv, K;
    int32_t  pad0;
};
static_assert(sizeof(Df2GemmWmmaQ4kQkvI8Args) == 88);

struct alignas(8) Df2GemmWmmaQ4kFusedGuSiluI8Args {
    uint64_t d_w_gate, d_w_up;
    uint64_t d_xq8, d_xscale;
    uint64_t d_out_q8;
    uint64_t d_out_scale;
    uint64_t d_out_f16;
    int32_t  M, N, K;
    int32_t  pad0;
};
static_assert(sizeof(Df2GemmWmmaQ4kFusedGuSiluI8Args) == 72);

// ============================================================================
// Wave C: Hybrid HistoryCopy + Neural Draft Arbitrator (Zero Input-Name Branching)
// ============================================================================
enum class DraftMode : uint8_t {
    NeuralOnly  = 0,
    CopyOnly    = 1,
    HybridMerge = 2,
};

struct HistoryMatch {
    bool     found{false};
    uint32_t match_len{0};
    uint32_t avail_len{0};
    uint32_t common_len{0};
    uint32_t recency_dist{0};
    int32_t  block[16]{};

    // The sixteenth token is a bonus prediction beyond our proposal.
    [[nodiscard]] uint32_t confirmed_by(std::span<const int32_t> committed) const noexcept {
        const size_t n = std::min<size_t>(committed.size(), 15);
        return n >= 4 && n <= common_len && std::equal(committed.begin(), committed.begin() + n, block + 1)
            ? recency_dist : 0u;
    }
};

struct ArbitratorConfig {
    uint32_t min_match_len{4u};
    uint32_t max_match_len{32u};
    uint32_t max_copy_horizon{15u};
    int32_t  mask_token_id{201818};
    float    ema_alpha{0.20f};
    float    miscopy_penalty_tok{1.25f};
    uint32_t base_cooldown_rounds{2u};
    uint32_t max_cooldown_rounds{8u};
    uint32_t strong_copy_match_len{6u};
    float    min_agreement_rate{0.60f};
    float    ev_margin_for_skip{0.05f};
};

struct ArbitratorDecision {
    DraftMode    mode{DraftMode::NeuralOnly};
    HistoryMatch match{};
    uint32_t     graft_len{0};
    float        score{0.20f};
    float        decay{0.70f};
    float        est_copy_tok_per_ms{0.0f};
    float        est_neural_tok_per_ms{0.0f};
    bool         used_cooldown{false};
};

struct RoundOutcome {
    DraftMode mode{DraftMode::NeuralOnly};
    uint32_t  match_len{0};
    int32_t   accepted_len{1};
    uint32_t  confirmed_distance{0};
    int32_t   first_target_tok{0};
    int32_t   copy_next_tok{-1};
    int32_t   neural_next_tok{-1};
    double    draft_ms{0.0};
    double    verify_ms{0.0};
    double    commit_ms{0.0};
    bool      branch_hit{false};
};

struct ArbitratorStats {
    uint64_t total_rounds{0};
    uint64_t copy_only_rounds{0};
    uint64_t hybrid_rounds{0};
    uint64_t neural_only_rounds{0};
    uint64_t miscopy_rounds{0};
    uint64_t hybrid_copy_wins{0};
    uint64_t next_tok_agree_cnt{0};
    uint64_t next_tok_agree_total{0};
    uint64_t copy_hit_target_cnt{0};
    uint64_t copy_hit_target_total{0};
    uint64_t sum_match_len{0};
    uint64_t match_events{0};
    double   est_saved_draft_ms{0.0};
    float    ema_neural_accept{3.0f};
    float    ema_copy_accept{3.0f};
    float    ema_draft_ms{5.0f};
    float    ema_verify_ms{44.0f};
    float    ema_commit_ms{0.5f};
    uint32_t consec_miscopies{0};
    uint32_t cooldown_remaining{0};
};

// One link per committed token. Store one-based end positions so zero is
// an empty bucket and the match's successor starts at exactly 'end'.
class OnlineSuffixIndex {
    // Tokens and bucket links live in separate arrays so prefix validation is
    // one contiguous memcmp and hash windows read contiguous tokens.
    std::vector<int32_t> tokens_;
    std::vector<uint32_t> prev_;
    std::vector<uint32_t> heads_;
    size_t request_hint_{}; // useful growth ceiling, never an admission bound

public:
    static constexpr size_t kMaxBuckets = 1u << 20; // 4 MiB host RAM cap at 1M ctx

    [[nodiscard]] uint32_t hash4(uint32_t end) const noexcept {
        uint32_t h = 2166136261u;
        for (uint32_t i = end - 4u; i < end; ++i) {
            h = (h ^ static_cast<uint32_t>(tokens_[i])) * 16777619u;
        }
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        return h;
    }

private:
    void link_from(size_t first) noexcept {
        const auto mask = heads_.size() - 1;
        for (size_t j = std::max<size_t>(3, first); j < tokens_.size(); ++j) {
            const auto end = static_cast<uint32_t>(j + 1);
            auto& head = heads_[hash4(end) & mask];
            prev_[j] = head;
            head = end;
        }
    }

    // Reserve both arrays and the final bucket directory before changing
    // any links: even if the second/third reserve throws, old lookups work.
    void reserve_for(size_t n, size_t buckets, size_t hint) {
        if (n > UINT32_MAX) throw std::length_error("history link range");
        const size_t cap = std::min(tokens_.capacity(), prev_.capacity());
        if (n > cap) {
            const auto geometric = cap + std::min<size_t>(cap, UINT32_MAX-cap);
            const auto target = std::max(n, n<=hint ? std::min(geometric,hint) : geometric);
            tokens_.reserve(target);
            prev_.reserve(target);
        }
        heads_.reserve(buckets);
    }

public:
    static constexpr size_t bucket_count(size_t capacity) noexcept {
        return std::bit_ceil(std::clamp<size_t>(capacity, 1024u, kMaxBuckets));
    }

    explicit OnlineSuffixIndex(size_t capacity = 0)
        : heads_(bucket_count(capacity)), request_hint_(std::min<size_t>(capacity,UINT32_MAX)) {}

    size_t prepare_prompt(std::span<const int32_t> prompt, size_t capacity, size_t reuse_hint) {
        if(prompt.size()>UINT32_MAX) throw std::length_error("history link range");
        // Directory geometry is part of the bounded-probe policy. The token
        // and link storage, however, needs only the actually supplied rows.
        const size_t buckets = bucket_count(std::max(prompt.size(),capacity));
        const size_t goal=std::min<size_t>(capacity,UINT32_MAX);
        // A common 256K prefill + 128 output case must not double both
        // histories on its very first decode. Reserve a small *possible*
        // live tail, not every token allowed by a huge generation cap.
        const size_t tail=goal>prompt.size() ? std::min({goal-prompt.size(),
            prompt.size()/8+16, size_t{4096}}) : 0;
        reserve_for(prompt.size()+tail,buckets,goal);
        request_hint_=goal;
        const size_t hint = std::min({reuse_hint, prompt.size(), tokens_.size()});
        // Validate one cache-sized block at a time: an edit near the end
        // shouldn't trigger a second token-by-token walk of the entire prefix.
        size_t keep=0;
        while (keep<hint) {
            const size_t n=std::min<size_t>(hint-keep,4096);
            const int32_t* pa=prompt.data()+keep;
            if (std::memcmp(pa,tokens_.data()+keep,n*sizeof(int32_t))!=0) {
                keep+=static_cast<size_t>(std::mismatch(pa,pa+n,tokens_.data()+keep).first-pa);
                break;
            }
            keep+=n;
        }
        // Rewind only the divergent tail. A cold short request should not
        // clear a million reserved buckets just to remove a handful of links.
        const bool rebuild=buckets!=heads_.size() ||
            (tokens_.size()-keep>heads_.size()/8 && tokens_.size()-keep>keep);
        if (rebuild) {
            heads_.assign(buckets,0u);
        } else {
            for(size_t end=tokens_.size();end>std::max<size_t>(3,keep);--end)
                heads_[hash4(static_cast<uint32_t>(end)) & (buckets-1)] = prev_[end-1];
        }
        if (tokens_.size()!=keep) tokens_.resize(keep);
        if (keep<prompt.size()) tokens_.insert(tokens_.end(),prompt.begin()+
            static_cast<std::ptrdiff_t>(keep),prompt.end());
        prev_.resize(prompt.size());
        link_from(rebuild ? 0 : keep);
        return keep;
    }

    void append_tokens(std::span<const int32_t> block) {
        if (block.empty()) return;
        const size_t base=tokens_.size();
        if (block.size()>size_t(UINT32_MAX)-base) throw std::length_error("history link range");
        const size_t total=base+block.size();
        const auto buckets=std::max(heads_.size(),bucket_count(total));
        reserve_for(total,buckets,request_hint_);
        tokens_.insert(tokens_.end(), block.begin(),block.end());
        prev_.resize(total);
        const bool rebuild=buckets!=heads_.size();
        if(rebuild) heads_.assign(buckets,0u);
        link_from(rebuild ? 0 : base);
    }

    void append(int32_t token) {
        // Keep the amortized common decode path allocation-free. Fall back
        // to the transactional growth path only at physical boundaries.
        const size_t n=tokens_.size();
        if (n>=tokens_.capacity() || n>=prev_.capacity() ||
            (n==heads_.size() && n<kMaxBuckets)) {
            append_tokens({&token,1}); return;
        }
        tokens_.push_back(token);
        prev_.push_back(0u);
        if(n>=3) {
            auto& head=heads_[hash4(static_cast<uint32_t>(n+1)) & (heads_.size()-1)];
            prev_.back()=head;
            head=static_cast<uint32_t>(n+1);
        }
    }

    [[nodiscard]] HistoryMatch find(const ArbitratorConfig& cfg, uint32_t preferred = 0) const noexcept {
        HistoryMatch best{};
        const auto n = static_cast<uint32_t>(tokens_.size());
        if (n < 5) return best;
        const uint32_t min_len = std::max(4u, cfg.min_match_len);
        const int32_t last_tok = tokens_[n - 1u];
        // Recheck the last verified continuation even if a repeated phrase
        // has pushed it out of the bounded chain. Prefer it on equal length.
        auto consider = [&](uint32_t end) {
            if (tokens_[end - 1u] != last_tok) return;
            uint32_t len = 1u;
            const uint32_t lim = std::min(end, cfg.max_match_len);
            // Most hash collisions diverge immediately. Prove the first
            // four tokens, then compare longer repeated runs in vectorized
            // blocks; finish scalar at the exact divergent token.
            while (len < std::min(lim,4u) &&
                   tokens_[end-1u-len]==tokens_[n-1u-len]) ++len;
            if(len>=4u) {
                constexpr uint32_t block=16;
                while (lim-len>=block &&
                    std::memcmp(tokens_.data()+end-len-block,
                                tokens_.data()+n-len-block,block*sizeof(int32_t))==0)
                    len+=block;
                while(len<lim&&tokens_[end-1u-len]==tokens_[n-1u-len])++len;
            }
            if (len < min_len || len < best.match_len) return;
            const uint32_t available = std::min({15u, cfg.max_copy_horizon, n - end});
            if (len > best.match_len) {
                best.match_len = len;
                best.recency_dist = n - end;
                best.avail_len = best.common_len = available;
            } else {
                // Even when a preferred distance wins a tie, do not speculate
                // past the first conflicting or unobserved successor.
                const uint32_t limit = std::min(best.common_len, available);
                uint32_t shared = 0;
                while (shared < limit && tokens_[end + shared] ==
                       tokens_[n - best.recency_dist + shared]) ++shared;
                best.common_len = shared;
            }
        };
        if (preferred && preferred < n) consider(n - preferred);
        uint32_t end = prev_.back();
        // Identical boilerplate may hide a much longer match several hundred
        // records back. Cap traversal independent of the total context.
        constexpr unsigned kChainLimit = 512;
        for (unsigned hop = 0; end && hop < kChainLimit; ++hop) {
            consider(end);
            if (!best.common_len && best.match_len == cfg.max_match_len) break;
            // A capped chain is never trusted for consensus. Once the
            // incumbent already has the maximum possible match length, later
            // candidates cannot change the winning ID/length; if the tail
            // exceeds the search budget, follow links instead of comparing
            // hundreds of token windows. Short chains still get exact ties.
            if(hop==15u && best.match_len==cfg.max_match_len) {
                auto look=end;
                for(unsigned j=hop;look && j<kChainLimit;++j)look=prev_[look-1u];
                if(look)break;
            }
            end = prev_[end - 1u];
        }
        if (best.match_len == 0) return best;
        best.found = true;
        if (end) best.common_len = 0;
        best.block[0] = tokens_.back();
        for (uint32_t i = 0; i < 15; ++i)
            best.block[i + 1] = i < best.avail_len
                ? tokens_[n - best.recency_dist + i] : cfg.mask_token_id;
        return best;
    }
};

class HybridDraftArbitrator {
public:
    explicit HybridDraftArbitrator(ArbitratorConfig cfg = {}) noexcept : cfg_(cfg) {}

    [[nodiscard]] ArbitratorDecision decide(const OnlineSuffixIndex& history) const noexcept {
        ArbitratorDecision dec{};
        dec.match = history.find(cfg_, confirmed_distance_);
        if (!dec.match.common_len) return dec;
        const bool strong = dec.match.match_len >= cfg_.strong_copy_match_len;
        const bool confirmed = dec.match.recency_dist == confirmed_distance_;
        dec.graft_len = dec.match.common_len;
        if (strong) {
            dec.score = 0.55f;
            dec.decay = 0.90f;
        }
        const float t_vc = std::max(0.1f, stats_.ema_verify_ms + stats_.ema_commit_ms);
        const float pen = (stats_.consec_miscopies > 0u)
            ? (cfg_.miscopy_penalty_tok * static_cast<float>(stats_.consec_miscopies))
            : 0.0f;
        dec.est_copy_tok_per_ms = std::max(1.0f, stats_.ema_copy_accept - pen) / t_vc;
        dec.est_neural_tok_per_ms = std::max(1.0f, stats_.ema_neural_accept) / (stats_.ema_draft_ms + t_vc);

        if (stats_.cooldown_remaining > 0u) {
            dec.used_cooldown = true;
            if (strong) dec.mode = DraftMode::HybridMerge;
            return dec;
        }

        const float agree_rate = (stats_.next_tok_agree_total > 0u)
            ? (static_cast<float>(stats_.next_tok_agree_cnt) / static_cast<float>(stats_.next_tok_agree_total))
            : 1.0f;

        // A winning graft supplies stronger local evidence than aggregate
        // draft agreement. Require a full block of matching history before
        // trusting it over the neural estimate, and always respect cooldown.
        const bool continuing = confirmed && dec.match.match_len >= 16u && dec.graft_len == 15u;
        const bool efficient = agree_rate >= cfg_.min_agreement_rate &&
            dec.est_copy_tok_per_ms >= dec.est_neural_tok_per_ms * (1.0f + cfg_.ev_margin_for_skip);
        if (strong && dec.graft_len == 15u &&
            (continuing || efficient)) {
            dec.mode = DraftMode::CopyOnly;
        } else {
            dec.mode = DraftMode::HybridMerge;
            // Protect productive neural paths. Where progress is low, a
            // resolved match can compete for depth without bypassing draft.
            if (dec.match.match_len >= 5u && (confirmed || stats_.ema_neural_accept <= 3.0f)) {
                dec.score = 0.75f;
                dec.decay = 0.95f;
            } else if (!strong) {
                dec.graft_len = std::min(dec.graft_len, dec.match.match_len);
            }
        }
        return dec;
    }

    [[nodiscard]] bool observe_agreement(const HistoryMatch& match, int32_t neural_next_tok) noexcept {
        if (!match.found || match.avail_len == 0u || neural_next_tok < 0) return false;
        ++stats_.next_tok_agree_total;
        const bool ok = (match.block[1] == neural_next_tok);
        if (ok) ++stats_.next_tok_agree_cnt;
        return ok;
    }

    void record_outcome(const RoundOutcome& out, bool followed_copy_branch = false) noexcept {
        const float a = cfg_.ema_alpha;
        confirmed_distance_ = out.confirmed_distance;
        ++stats_.total_rounds;
        if (out.match_len > 0u) {
            stats_.sum_match_len += out.match_len;
            ++stats_.match_events;
        }
        if (out.copy_next_tok >= 0) {
            ++stats_.copy_hit_target_total;
            if (out.copy_next_tok == out.first_target_tok) ++stats_.copy_hit_target_cnt;
        }
        if (out.verify_ms > 0.0) {
            stats_.ema_verify_ms += a * (static_cast<float>(out.verify_ms) - stats_.ema_verify_ms);
        }
        if (out.commit_ms > 0.0) {
            stats_.ema_commit_ms += a * (static_cast<float>(out.commit_ms) - stats_.ema_commit_ms);
        }

        if (out.mode == DraftMode::CopyOnly) {
            ++stats_.copy_only_rounds;
            stats_.est_saved_draft_ms += static_cast<double>(stats_.ema_draft_ms);
            stats_.ema_copy_accept += a * (static_cast<float>(out.accepted_len) - stats_.ema_copy_accept);
            if (out.accepted_len <= 1) {
                ++stats_.miscopy_rounds;
                ++stats_.consec_miscopies;
                const uint32_t shift = std::min(stats_.consec_miscopies - 1u, 2u);
                stats_.cooldown_remaining = std::min(cfg_.max_cooldown_rounds, cfg_.base_cooldown_rounds << shift);
                stats_.ema_copy_accept = std::max(1.0f, stats_.ema_copy_accept - cfg_.miscopy_penalty_tok);
            } else if (out.accepted_len >= 3) {
                stats_.consec_miscopies = 0u;
            }
        } else {
            if (out.mode == DraftMode::HybridMerge) {
                ++stats_.hybrid_rounds;
                if (followed_copy_branch) {
                    ++stats_.hybrid_copy_wins;
                    stats_.ema_copy_accept += a * (static_cast<float>(out.accepted_len) - stats_.ema_copy_accept);
                    if (out.accepted_len >= 3 && stats_.consec_miscopies > 0u) {
                        --stats_.consec_miscopies;
                    }
                }
            } else {
                ++stats_.neural_only_rounds;
            }
            if (out.draft_ms > 0.0) {
                stats_.ema_draft_ms += a * (static_cast<float>(out.draft_ms) - stats_.ema_draft_ms);
            }
            stats_.ema_neural_accept += 0.125f * (static_cast<float>(out.accepted_len) - stats_.ema_neural_accept);
            if (stats_.cooldown_remaining > 0u) --stats_.cooldown_remaining;
        }
    }

    [[nodiscard]] const ArbitratorStats& stats() const noexcept { return stats_; }
    [[nodiscard]] float neural_accept_ema() const noexcept { return stats_.ema_neural_accept; }

private:
    ArbitratorConfig cfg_{};
    ArbitratorStats  stats_{};
    uint32_t confirmed_distance_{};
};

// The GPU consumes fixed N x K matrices. GGUF validates the payload against
// its own dimensions, which may differ from those used by the kernels.
struct Df2MatrixLayout {
    enum class Kind { Linear, Projection, Codebook, F32, ValueOrDown };
    enum class Upload { Invalid, Direct, Repack, ExpandBf16 };
    int32_t rows, cols;
    Kind kind{Kind::Linear};

    [[nodiscard]] constexpr Upload upload(std::span<const uint64_t> dims, uint32_t qt,
                                          uint32_t fused_gate_qt = 0,
                                          bool allow_bf16_conversion = false, bool q6_value_down = false) const noexcept {
        if (rows <= 0 || cols <= 0 || dims.empty()) return Upload::Invalid;
        if (kind == Kind::F32) {
            // Norms and convolution bases are flat arrays to the kernels.
            if (qt != 0u) return Upload::Invalid;
            uint64_t remaining = static_cast<uint64_t>(rows) * cols;
            for (auto d : dims) {
                if (!d || remaining % d) return Upload::Invalid;
                remaining /= d;
            }
            return remaining == 1 ? Upload::Direct : Upload::Invalid;
        }
        if (dims.size() != 2 ||
            dims[0] != static_cast<uint64_t>(cols) || dims[1] != static_cast<uint64_t>(rows))
            return Upload::Invalid;
        // The fused gate/up kernel has one decoder for both weight matrices.
        if (fused_gate_qt && qt != fused_gate_qt) return Upload::Invalid;
        if (qt == 30u && (kind==Kind::Codebook || kind==Kind::Projection)) return Upload::Direct;
        if (qt==14u && kind==Kind::ValueOrDown && q6_value_down && !(rows%16) && !(cols%256))
            return Upload::Repack;
        if (kind == Kind::Codebook) {
            if (qt == 8u && cols % 32 == 0) return Upload::ExpandBf16;
            if (allow_bf16_conversion && ((qt == 12u && cols % 256 == 0) || qt == 0u || qt == 1u))
                return Upload::ExpandBf16;
            return Upload::Invalid;
        }
        if (kind == Kind::Projection && allow_bf16_conversion && (qt == 0u || qt == 1u))
            return Upload::ExpandBf16;
        return qt == 8u || qt == 12u ? Upload::Repack : Upload::Invalid;
    }
};

// Layer V and Down share the same plain WMMA operation, but Q6_K
// accepts six arguments (40-byte host layout), not Q4_K/Q8_0's extended
// epilogue. Keep unmeasured Q6 Down a single output plane; its consumer
// must select the normal residual epilogue instead of a 4-plane reduction.
[[nodiscard]] constexpr uint32_t df2_down_planes(uint32_t qt,bool four_plane_epilogue) noexcept {
    return qt!=14u && four_plane_epilogue?4u:1u;
}
template<class Emit>
[[nodiscard]] constexpr bool df2_emit_value_or_down(uint32_t qt,uint64_t w,uint64_t x,uint64_t y,
        int32_t m,int32_t n,int32_t k,uint32_t planes,Emit&& emit) {
    if(!w||!x||!y||m<1||m>16||n<16||n%16||k<=0||k%256||!(planes==1||planes==4))return false;
    if(qt==14u)
        return planes==1 && emit(gfx1101::GemmWmmaTile16Args{w,x,y,m,n,k});
    return (qt==12u||qt==8u) && emit(gfx1101::GemmWmmaQ4kArgs{w,x,y,m,n,k,1.0f,0.0f});
}

// ============================================================================
// Pure C++23 Q8_0 -> BF16 Exact Dequant Helpers for DFlash-2 Selector Codebooks
// ============================================================================

struct Df2Bf16Wire {
    uint64_t input_bytes, elements;
    constexpr uint64_t output_bytes() const noexcept { return elements*2; }
    constexpr std::optional<uint64_t> expanded(uint64_t input) const noexcept {
        if (!input || input % input_bytes || input / input_bytes > UINT64_MAX / output_bytes()) return {};
        return input / input_bytes * output_bytes();
    }
};
[[nodiscard]] constexpr std::optional<Df2Bf16Wire> df2_bf16_wire(uint32_t qt) noexcept {
    switch(qt) {
        case 0: return Df2Bf16Wire{4,1};
        case 1: return Df2Bf16Wire{2,1};
        case 8: return Df2Bf16Wire{34,32};
        case 12:return Df2Bf16Wire{144,256};
        default:return {};
    }
}

// Relative-address cost of exactly the payload that will be uploaded. A
// converted codebook owns its expanded BF16 bytes, not its packed file size.
// Each role aligns within one BO; physical page rounding happens only once.
struct Df2SlabLayout {
    uint64_t bytes{};
    constexpr std::optional<uint64_t> append(uint32_t wire,uint64_t source,
                                              Df2MatrixLayout::Upload mode) noexcept {
        using U=Df2MatrixLayout::Upload;
        if(!source||mode==U::Invalid||bytes>UINT64_MAX-255)return std::nullopt;
        if(mode==U::ExpandBf16) {
            const auto spec=df2_bf16_wire(wire);
            const auto n=spec?spec->expanded(source):std::nullopt;
            if(!n)return std::nullopt;
            source=*n;
        }
        const uint64_t off=(bytes+255)&~uint64_t(255);
        if(source>UINT64_MAX-off)return std::nullopt;
        bytes=off+source;
        return off;
    }
};
[[nodiscard]] inline constexpr uint64_t df2_q8_0_bf16_bytes(uint64_t q8_0_bytes) noexcept {
    return (q8_0_bytes / 34ull) * 64ull;
}

[[nodiscard]] inline float df2_fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

[[nodiscard]] inline uint16_t df2_f32_to_bf16_rne(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // quiet NaN
    }
    const uint32_t round_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bias) >> 16);
}

inline void df2_dequant_q8_0_blocks_to_bf16_scalar(
    const uint8_t* src, uint16_t* dst, size_t n_blocks) noexcept {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = src + b * 34ull;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0]) |
                                (static_cast<uint16_t>(blk[1]) << 8);
        const float d = df2_fp16_to_f32(d_bits);
        uint16_t* out = dst + b * 32ull;
        for (size_t i = 0; i < 32; ++i) {
            const float v = d * static_cast<float>(static_cast<int8_t>(blk[2 + i]));
            out[i] = df2_f32_to_bf16_rne(v);
        }
    }
}
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
inline void df2_dequant_q8_0_blocks_to_bf16_avx2(
    const uint8_t* src,uint16_t* dst,size_t n_blocks) noexcept {
    const auto absmask=_mm256_set1_epi32(0x7fffffff);
    const auto inf=_mm256_set1_epi32(0x7f800000);
    const auto one=_mm256_set1_epi32(1);
    const auto bias=_mm256_set1_epi32(0x7fff);
    const auto qnan=_mm256_set1_epi32(0x40);
    for(size_t b=0;b<n_blocks;++b) {
        const uint8_t* blk=src+b*34;
        const uint16_t bits=uint16_t(blk[0])|uint16_t(uint16_t(blk[1])<<8);
        const auto scale=_mm256_set1_ps(df2_fp16_to_f32(bits));
        for(size_t i=0;i<32;i+=8) {
            const auto q=_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk+2+i)));
            const auto f=_mm256_mul_ps(scale,_mm256_cvtepi32_ps(q));
            const auto raw=_mm256_castps_si256(f);
            const auto hi=_mm256_srli_epi32(raw,16);
            const auto rounded=_mm256_srli_epi32(_mm256_add_epi32(raw,
                _mm256_add_epi32(bias,_mm256_and_si256(hi,one))),16);
            const auto nan=_mm256_cmpgt_epi32(_mm256_and_si256(raw,absmask),inf);
            const auto result=_mm256_blendv_epi8(rounded,_mm256_or_si256(hi,qnan),nan);
            const auto packed=_mm_packus_epi32(_mm256_castsi256_si128(result),_mm256_extracti128_si256(result,1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+b*32+i),packed);
        }
    }
}
#endif
inline void df2_dequant_q8_0_blocks_to_bf16(
    const uint8_t* src,uint16_t* dst,size_t n_blocks) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool avx2=__builtin_cpu_supports("avx2");
    if(avx2) {df2_dequant_q8_0_blocks_to_bf16_avx2(src,dst,n_blocks);return;}
#endif
    df2_dequant_q8_0_blocks_to_bf16_scalar(src,dst,n_blocks);
}

} // namespace strata::kfd
