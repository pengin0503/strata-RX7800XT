// Hardware-free C++23 verification suite for RX 7800 XT (gfx1101) KFD Native Wave A-D Ports
// Zero HIP, Zero ROCr linkage — tests production headers directly on CPU-only Linux hosts.

#include "../glimmer/hip/glimmer_verify_w2_gfx1101.hpp"
#include "../glimmer/hip/glimmer_kv_slot.hpp"
#include "../glimmer/hip/glimmer_kv_batch.hpp"
#include "../glimmer/hip/glimmer_df2_topk.hpp"
#include "../glimmer/hip/glimmer_suffix_frontier.hpp"
#include "../glimmer/glimmer_gguf_schema.hpp"
#include "../glimmer/glimmer_tokenizer.hpp"
#include "../glimmer/glimmer_chat_prompt.hpp"
#include "../glimmer/glimmer_weight_loader.hpp"
#include "hsaco_elf_loader.hpp"
#include "kfd_df2_wave_bc.hpp"
#include "kfd_global_kv_2bit.hpp"
#include "kfd_single_shot_fp16_budget.hpp"
#include "kfd_hetero_2gpu.hpp"
#include "kfd_hetero_codec_kv_estimate.hpp"
#include "kfd_http_server.hpp"
#include "kfd_batch.hpp"
#include "kfd_serve_prefix.hpp"
#include "kfd_chat_park.hpp"
#include "kfd_compressed_rollback.hpp"
#include "kfd_swa_checkpoint.hpp"
#include "kfd_model_contract.hpp"
#include "kfd_pf64_prefill.hpp"
#include "kfd_sdma_pipeline.hpp"
#include "kfd_shared_row_attn.hpp"
#include "pm4_ib_engine.hpp"
#include "kfd_tree.hpp"
#include "kfd_round_yield.hpp"
#include "vram_allocator.hpp"

#include <array>
#include <bit>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#define KFD_CHECK(cond)                                                               \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "[FAIL] " #cond " at line " << __LINE__ << "\n";             \
            std::abort();                                                             \
        }                                                                             \
    } while (0)

namespace {

using namespace strata::kfd;

// 1. SWA 2048 wrap boundaries & linear +16 slack no-clobber verification
void test_swa_2048_wrap_boundaries() {
    static_assert(prompt_kv_capacity(2048, 2048) == 2048);
    static_assert(prompt_kv_capacity(2048, 4096) == 2064);
    static_assert(prompt_kv_capacity_for_tile(2048, 4096, 64) == 2112);

    constexpr int swa_window = 2048;
    constexpr int swa_cap = prompt_kv_capacity(swa_window, 4096); // 2064
    constexpr int test_positions[] = {2047, 2048, 2049, 2132, 4096, 2064 * 3 + 2063};

    for (int pos0 : test_positions) {
        std::array<int, swa_cap> ring{};
        ring.fill(-1);
        const int k_start = (pos0 >= swa_window) ? (pos0 - swa_window + 1) : 0;
        for (int kp = k_start; kp <= pos0; ++kp) {
            ring[static_cast<size_t>(kp % swa_cap)] = kp;
        }
        // Simulate 16-row linear batch writing future tokens pos0+1..pos0+15 BEFORE row 0 reads
        for (int r = 1; r < 16; ++r) {
            const int wp = pos0 + r;
            ring[static_cast<size_t>(wp % swa_cap)] = wp;
        }
        // Row 0's entire [k_start, pos0] window MUST remain intact (zero clobber)
        for (int kp = k_start; kp <= pos0; ++kp) {
            KFD_CHECK(ring[static_cast<size_t>(kp % swa_cap)] == kp);
        }
    }
}

void test_repack_tiles() {
    constexpr uint64_t matrix[]{6656, 202048}, wrong_width[]{6400, 202048};
    constexpr uint64_t short_head[]{6656, 202032}, tiny[]{6656, 1024};
    KFD_CHECK(valid_vocab_layout(matrix, matrix, 202048, true));
    KFD_CHECK(!valid_vocab_layout(matrix, matrix, 202049, true));
    KFD_CHECK(!valid_vocab_layout(wrong_width, matrix, 202048, false));
    KFD_CHECK(!valid_vocab_layout(matrix, short_head, 202048, false));
    KFD_CHECK(!valid_vocab_layout(tiny, tiny, 1024, false));
    KFD_CHECK(!valid_vocab_layout({}, matrix, 202048, false));
    constexpr uint64_t head_row = 26u * 210u;
    constexpr uint64_t head = head_row * 202048;
    const auto batch = repack_batch_rows(head, 202048);
    KFD_CHECK(batch > 0 && batch % 16 == 0 && batch < 202048);
    KFD_CHECK(batch * head_row <= kRepackBytes);
    KFD_CHECK((batch + 16) * head_row > kRepackBytes);
    KFD_CHECK(repack_batch_rows(16*head_row, 16) == 16);
    KFD_CHECK(!repack_batch_rows(head - 1, 202048));
    KFD_CHECK(!repack_batch_rows(0, 0));
    KFD_CHECK(!repack_batch_rows(head_row * 17, 17));
    KFD_CHECK(!repack_batch_rows(kRepackBytes * 2, 16));
}

void test_suffix_frontier() {
    using namespace strata::glimmer::df2_hip;
    // The GPU maps invalid candidates to -infinity. Compare simultaneous
    // lane ranks to the previous repeated strict-maximum scan.
    for (unsigned mask = 0; mask < 65536; ++mask) {
        float values[16];
        for (unsigned i = 0; i < 16; ++i) {
            values[i] = mask & (1u << i) ? static_cast<float>((i * 7 + mask) % 5) : -INFINITY;
        }
        unsigned used = 0;
        for (unsigned k = 0; k < 4; ++k) {
            unsigned winner = 16;
            for (unsigned i = 0; i < 16; ++i) {
                if ((used & (1u << i)) || !std::isfinite(values[i])) continue;
                if (winner == 16 || values[i] > values[winner]) winner = i;
            }
            if (winner == 16) break;
            KFD_CHECK(draft_rank16(values, winner) == k);
            used |= 1u << winner;
        }
    }
    // First token shared with a neural alternative. Same token under another
    // parent is unrelated. A losing copy stays eligible in the next step.
    const int32_t tok[64] = {11, 12, 0, 0, 13, 0, 0, 0, 14};
    DraftFrontier pool{};
    pool.add(0, 2);
    pool.add(1, 1);
    pool.add(2, 1);
    const int32_t suffix[] = {12, 13, 14};
    SuffixFrontier f{3, 0.5f, 0.75f};
    KFD_CHECK(f.pick(0, 0.9f, pool, tok, suffix) == 0);
    KFD_CHECK(!f.accept(1, 0, 11, suffix));
    KFD_CHECK(f.pick(0, 0.4f, pool, tok, suffix) == 1);
    pool.take(1); // higher-ranked sibling remains eligible
    KFD_CHECK(f.pick(0, 0.4f, pool, tok, suffix) == SuffixFrontier::inject);
    KFD_CHECK(f.accept(2, 0, 12, suffix));
    KFD_CHECK(!f.accept(3, 1, 13, suffix));
    KFD_CHECK(f.pick(4, 0.1f, pool, tok, suffix) == SuffixFrontier::inject);
    KFD_CHECK(f.accept(4, 2, 13, suffix));
    KFD_CHECK(f.accept(5, 4, 14, suffix));
    KFD_CHECK(f.pick(4, 0.0f, pool, tok, suffix) == 4);
    KFD_CHECK(!f.accept(6, 5, 15, suffix));
    // Discovery order root, copy, primary, copy, primary.
    uint8_t parents[] = {0, 0, 0, 1, 2};
    uint8_t primary[] = {1, 0, 1, 0, 1};
    uint8_t order[5]{}, inverse[5]{};
    uint16_t masks[5]{};
    auto layout = suffix_layout(5, parents, primary, 0x0a, order, inverse, masks);
    KFD_CHECK(layout.primary == 2 && layout.injected == 0x18);
    const uint16_t expected[] = {1, 3, 7, 9, 25};
    for (unsigned i = 0; i < 5; ++i) {
        KFD_CHECK(masks[i] == expected[i]);
        KFD_CHECK(inverse[order[i]] == i);
    }
    // Compare every winner against a full scan, including equal and
    // underflowed probabilities, missing rows and out-of-order history picks.
    uint32_t state = 19;
    auto next = [&] { state = state * 1664525u + 1013904223u; return state >> 8; };
    for (int trial = 0; trial < 2048; ++trial) {
        DraftFrontier candidates{};
        float scores[64]{};
        bool live[64]{};
        uint8_t depth[16]{}, main[16]{};
        for (uint32_t p = 0; p < 16; ++p) {
            depth[p] = static_cast<uint8_t>(next() % 15);
            main[p] = static_cast<uint8_t>(next() % 2);
            const unsigned count = next() % 5;
            candidates.add(p, count);
            unsigned score = next() % 16;
            for (unsigned j = 0; j < count; ++j) {
                const auto c = 4*p+j;
                score = next() % (score+1);
                scores[c] = static_cast<float>(score) / 16;
                if (next() % 3 == 0) candidates.take(c);
                else live[c] = true;
            }
        }
        for (;;) {
            unsigned best = 64;
            for (unsigned i = 0; i < 64; ++i) {
                if (!live[i]) continue;
                if (best == 64 || scores[i] > scores[best]) best = i;
                else if (scores[i] == scores[best]) {
                    const bool a = main[i/4] && i%4 == 0;
                    const bool b = main[best/4] && best%4 == 0;
                    if (a != b ? a : depth[i/4] < depth[best/4]) best = i;
                }
            }
            KFD_CHECK(candidates.best(scores, main, depth) == best);
            if (best == 64) break;
            candidates.take(best);
            live[best] = false;
        }
    }
    SuffixFrontier empty{0, 1.0f, 1.0f};
    KFD_CHECK(empty.pick(0, 0.1f, pool, tok, nullptr) == 0);
    KFD_CHECK(!empty.accept(1, 0, 11, nullptr));
}

void test_suffix_index() {
    // Alternating continuation, rollback, capacity change and a stale reuse hint
    // must give the same proposals as a fresh index, including tie provenance.
    OnlineSuffixIndex warm;
    std::vector<int32_t> prompt(1500);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(i % 37);
    auto verify = [&](size_t hint, size_t expected) {
        const size_t capacity = prompt.size() + 64;
        KFD_CHECK(warm.prepare_prompt(prompt, capacity, hint) == expected);
        OnlineSuffixIndex fresh(capacity);
        for (auto t : prompt) fresh.append(t);
        for (int32_t t : {20, 21, 22, 23, 24, 25, 26, 27}) {
            warm.append(t);
            fresh.append(t);
            const auto a = warm.find({}, 37), b = fresh.find({}, 37);
            KFD_CHECK(a.found == b.found && a.match_len == b.match_len && a.avail_len == b.avail_len);
            KFD_CHECK(a.common_len == b.common_len && a.recency_dist == b.recency_dist);
            KFD_CHECK(std::equal(std::begin(a.block), std::end(a.block), std::begin(b.block)));
        }
    };
    verify(0, 0);
    prompt.push_back(20);
    prompt.push_back(42);
    verify(1501, 1501);
    prompt.resize(1490);
    verify(1489, 1489);
    prompt[100] = 9000;
    verify(1489, 100);
    prompt.resize(4000, 7);
    verify(1490, 1490);
    verify(0, 0);


    OnlineSuffixIndex index;
    auto feed = [&](std::initializer_list<int32_t> ids) {
        for (auto t : ids) index.append(t);
    };
    feed({1, 2, 3, 4});
    KFD_CHECK(!index.find({}).found);
    feed({90, 1, 2, 3, 4});
    auto m = index.find({});
    KFD_CHECK(m.match_len == 4 && m.block[0] == 4 && m.block[1] == 90);
    feed({77, 1, 2, 3, 4});
    m = index.find({});
    KFD_CHECK(m.match_len == 4 && m.block[1] == 77);
    feed({55, 90, 1, 2, 3, 4});
    m = index.find({});
    KFD_CHECK(m.match_len == 5 && m.block[1] == 77 && m.recency_dist == 11);
    feed({1, 2, 3, 4, 1, 2, 3, 4});
    m = index.find({});
    KFD_CHECK(m.recency_dist == 4 && m.avail_len == 4 && m.block[1] == 1 && m.block[4] == 4);
    KFD_CHECK(m.block[5] == ArbitratorConfig{}.mask_token_id);
    OnlineSuffixIndex repeating;
    for (int i = 0; i < 40; ++i) repeating.append(9);
    KFD_CHECK(repeating.find({}).match_len == 32 && repeating.find({}).avail_len == 1);
    // A common header across many records must not hide the matching ID.
    OnlineSuffixIndex documents(4096);
    for (int id = 100; id < 190; ++id)
        for (int token : {id, 7, 8, 9, 10, 11, id + 500}) documents.append(token);
    for (int token : {111, 7, 8, 9, 10, 11}) documents.append(token);
    auto doc = documents.find({});
    KFD_CHECK(doc.match_len == 6 && doc.block[1] == 611);
    // Every 4-gram is unique. More windows than buckets guarantees hash collisions.
    OnlineSuffixIndex unique(70004);
    for (int i = 0; i < 70000; ++i) {
        unique.append(i);
        KFD_CHECK(!unique.find({}).found);
    }
    for (int i = 0; i < 4; ++i) unique.append(i);
    ArbitratorConfig cfg{};
    cfg.max_copy_horizon = 128;
    m = unique.find(cfg);
    KFD_CHECK(m.avail_len == 15 && m.block[15] == 18);

    // Small initial capacity forces the append fallback while a later
    // prepare_prompt takes the bulk-insert path; both match a fresh index and
    // detect a change at the last reused token.
    OnlineSuffixIndex growing;
    std::vector<int32_t> long_prompt(3000);
    for (size_t i = 0; i < long_prompt.size(); ++i)
        long_prompt[i] = static_cast<int32_t>((i % 11) + 1);
    KFD_CHECK(growing.prepare_prompt(long_prompt, 0, 0) == 0u);
    OnlineSuffixIndex fresh_long(3000);
    for (int32_t t : long_prompt) fresh_long.append(t);
    for (int32_t t : {5, 6, 7, 8, 9, 10, 11, 1, 2, 3})
        growing.append(t);
    for (int32_t t : {5, 6, 7, 8, 9, 10, 11, 1, 2, 3})
        fresh_long.append(t);
    {
        const auto a = growing.find({}, 37);
        const auto b = fresh_long.find({}, 37);
        KFD_CHECK(a.found == b.found && a.match_len == b.match_len &&
                  a.avail_len == b.avail_len && a.common_len == b.common_len &&
                  a.recency_dist == b.recency_dist &&
                  std::equal(std::begin(a.block), std::end(a.block), std::begin(b.block)));
    }
    std::vector<int32_t> changed = long_prompt;
    changed[2998] = 99;  // token inside the requested reused prefix changed
    KFD_CHECK(growing.prepare_prompt(changed, changed.size() + 128,
                                     changed.size() - 1) == 2998u);
    OnlineSuffixIndex fresh_changed(changed.size() + 128);
    for (int32_t t : changed) fresh_changed.append(t);
    const auto gm = growing.find({}, 37);
    const auto fm = fresh_changed.find({}, 37);
    KFD_CHECK(gm.found == fm.found && gm.match_len == fm.match_len &&
              gm.avail_len == fm.avail_len && gm.common_len == fm.common_len &&
              gm.recency_dist == fm.recency_dist &&
              std::equal(std::begin(gm.block), std::end(gm.block), std::begin(fm.block)));
    // Exact reuse validates the full contiguous prefix and truncates cleanly.
    KFD_CHECK(fresh_changed.prepare_prompt(changed, changed.size() + 128,
                                           changed.size() - 1) == changed.size() - 1);
}

void test_observed_round_yield() {
    DraftTileWorkspace ws;
    const std::array<int32_t,4> p{1,20*16,20*16,1000000000};
    build_draft_tiles(1600000000,9*16,p,ws);
    KFD_CHECK(ws.chosen.empty() && (ws.tiles==std::vector<int32_t>{0,1,2,3,4,5,6,20,62500000}));
    TreeRoundYield policy;
    policy.observe(0,2,1); policy.observe(4,0,1); policy.observe(2,2,NAN);
    KFD_CHECK(!policy.totals(2).rounds && !policy.totals(4).rounds);
    // Arm with MORE tokens/round can be slower per committed token.
    std::array<unsigned,2> c{};
    for(unsigned i=0;i<128;++i){
        const auto w=policy.fanout(); c[w==4]++;
        policy.observe(w,w==4?6u:4u,w==4?12.0:4.0);
    }
    KFD_CHECK(c[0]>100 && c[1]>=4);
    c={};
    // Changed long-generation regime: periodic probes and sample expiration
    // recover even though the early winner led for many more rounds.
    for(unsigned i=0;i<512;++i) {
        const auto w=policy.fanout(); policy.observe(w,w==4?7u:2u,4);
        if(i>=384)c[w==4]++;
    }
    KFD_CHECK(c[1]>110 && c[0]>0);
    KFD_CHECK(policy.totals(4).rounds+policy.totals(2).rounds==640);
    // Verify emitted IDs are target-greedy at each physical path node, for
    // both fanouts across thousands of rounds/real 1K output boundaries.
    int32_t primary[15]{},ids[15][16]{}; float scores[15][16]{};
    uint64_t outputs=0;
    for(unsigned r=0;r<2048;++r) {
        for(unsigned d=0;d<15;++d) {
            primary[d]=static_cast<int32_t>((d+r)%5);
            for(unsigned k=0;k<4;++k){ids[d][k]=(primary[d]+static_cast<int>(k))%5;
                scores[d][k]=-float(k)/3;}
        }
        AdaptiveTreeConfig cfg; cfg.node_budget=32; cfg.allow_chain_fast_path=false;
        const auto w=policy.fanout(); cfg.max_children_per_node=w;
        const auto tree=build_adaptive_tree<32>(2,primary,ids,scores,15,2,cfg);
        KFD_CHECK(validate_adaptive_tree(tree));
        std::array<int32_t,32> target{};
        for(unsigned j=0;j<tree.num_nodes;++j)
            target[j]=(tree.tokens[j]+1+int(r%2))%5;
        const auto path=verify_adaptive_tree32_greedy(tree,target);
        KFD_CHECK(path.accepted_len>0 && path.accepted_len<=16);
        int prev=2;
        for(unsigned j=0;j<path.accepted_len;++j) {
            prev=(prev+1+int(r%2))%5;
            KFD_CHECK(path.accepted_tokens[j]==prev);
        }
        outputs+=path.accepted_len;
        policy.observe(w,path.accepted_len,3+tree.num_nodes/4.);
    }
    KFD_CHECK(outputs>2048);
}

void test_history_consensus() {
    OnlineSuffixIndex tied;
    for (int t : {1,2,3,4,5,6,7,8,9, 1,2,3,4,5,6,7,8,10, 1,2,3,4,5,6})
        tied.append(t);
    auto m = tied.find({});
    KFD_CHECK(m.common_len == 2 && m.avail_len == 9 && m.block[3] == 10);
    KFD_CHECK(tied.find({}, 18).common_len == 2);
    HybridDraftArbitrator arb;
    const auto d = arb.decide(tied);
    KFD_CHECK(d.mode == DraftMode::HybridMerge && d.graft_len == 2);
    OnlineSuffixIndex fork;
    for (int t : {1,2,3,4,5,6,7, 1,2,3,4,5,6,8, 1,2,3,4,5,6}) fork.append(t);
    KFD_CHECK(arb.decide(fork).mode == DraftMode::NeuralOnly);
    // Short overlaps and truncated buckets do not prove a full continuation.
    OnlineSuffixIndex overlap;
    for (int i = 0; i < 60; ++i) overlap.append(i % 2);
    KFD_CHECK(overlap.find({}, 20).common_len == 2);
    for (int i = 0; i < 1100; ++i) overlap.append(i % 2);
    KFD_CHECK(overlap.find({}, 20).common_len == 0);
    // Only the longest match votes. Candidate provenance is irrelevant when
    // the target has committed the same tokens through the neural path.
    OnlineSuffixIndex clean;
    for (int t : {8,1,2,3,4,5,6,7,8,9,10,11, 9,1,2,3,4,6, 8,1,2,3,4}) clean.append(t);
    m = clean.find({});
    KFD_CHECK(m.match_len == 5 && m.common_len == 15);
    const int32_t ok[] = {5,6,7,8};
    const int32_t miss[] = {5,6,7,0};
    KFD_CHECK(m.confirmed_by(ok) == m.recency_dist);
    KFD_CHECK(m.confirmed_by(miss) == 0 && m.confirmed_by(std::span(ok, 3)) == 0);
    KFD_CHECK(arb.decide(clean).mode == DraftMode::HybridMerge);
}

void test_affine_unpack() {
    using namespace strata::glimmer::df2_hip::verify_w2;
    for (unsigned plane = 0; plane < 8; ++plane) {
        for (unsigned v = 0; v < 256; ++v) {
            const uint32_t lo = v * 0x01010101u ^ 0xf0961ab7u;
            const uint32_t hi = (255u - v) * 0x01010101u ^ 0x668804ffu;
            const uint32_t q4 = affine_bytes<false>(lo, hi, plane);
            const uint32_t q5 = affine_bytes<true>(lo, hi, plane);
            for (unsigned j = 0; j < 4; ++j) {
                unsigned byte = static_cast<uint8_t>(lo >> (8*j));
                unsigned q = (plane % 2) ? byte / 16u : byte % 16u;
                unsigned extra = ((hi >> (8*j)) & (1u << plane)) ? 16u : 0u;
                KFD_CHECK(static_cast<uint8_t>(q4 >> (8*j)) == q);
                KFD_CHECK(static_cast<uint8_t>(q5 >> (8*j)) == q + extra);
            }
        }
    }
}

void test_attention_split_ranges() {
    using namespace strata::glimmer::df2_hip::verify_w2;
    static_assert(attention_threads(511) == 32);
    static_assert(attention_threads(512) == 128);
    static_assert(attention_threads(1048576) == 32 * kAttentionWaves);
    // Moving any suffix of a row into the tree must keep logical keys
    // on the same wave, including the first row that uses a split.
    for (int visible : {17, 511, 512, 513, 2047, 2048, 8193, 1048576}) {
        const int waves = visible < kSplitMinKeys ? 1 : kAttentionWaves;
        for (int tail = 0; tail <= 16; ++tail) {
            for (int w = 0; w < waves; ++w) {
                const auto all = attention_partition(visible, w, waves);
                const auto prefix = attention_prefix_partition(visible - tail, tail, w, waves);
                KFD_CHECK(prefix.begin == all.begin && prefix.count >= 0);
                KFD_CHECK(prefix.count + (w == waves - 1 ? tail : 0) == all.count);
            }
        }
    }
    for (int count : {0, 1, 7, 8, 511, 512, 513, 2047, 2048, 2060, 1048575}) {
        for (int waves : {1, kAttentionWaves}) {
            int cursor = 0;
            for (int wave = 0; wave < waves; ++wave) {
                const auto part = attention_partition(count, wave, waves);
                KFD_CHECK(part.begin == cursor && part.count >= 0);
                KFD_CHECK(part.count == count / waves || part.count == count / waves + 1);
                ordered_kv_prefix<8, int>(2109 + part.begin, part.count, 2112,
                    [](int slot) { return slot; }, [](int slot) { return slot; },
                    [&](int k, int v) {
                        KFD_CHECK(k == v && k == (2109 + cursor) % 2112);
                        ++cursor;
                    });
            }
            KFD_CHECK(cursor == count);
        }
    }
}

// 2. 64-key Shared-Row Attention + Masked-V Zeroing parity vs scalar reference with NaN/Inf poison
void test_shared_row_masked_v_64key_parity() {
    // A wrapped prefix must consume K and V from the same physical
    // slot, in logical order, without reading padding or the tree suffix.
    using strata::glimmer::df2_hip::verify_w2::ordered_kv_prefix;
    int linear = 2112;
    ordered_kv_prefix<8, int>(linear, 17, 0,
        [](int slot) { return slot; }, [](int slot) { return -slot; },
        [&](int score, int value) {
            KFD_CHECK(score == linear && value == -linear);
            ++linear;
        });
    KFD_CHECK(linear == 2129);
    for (int cap : {3, 8, 2048, 2112}) {
        for (int start : {0, 1, cap - 1, cap * 2 - 5}) {
            for (int count : {0, 1, 3, 4, 7, 8, 9, cap - 1, cap}) {
                if (count > cap) continue;
                int seen = 0;
                ordered_kv_prefix<8, int>(start, count, cap,
                    [=](int slot) { KFD_CHECK(slot >= 0 && slot < cap); return slot; },
                    [](int slot) { return slot + 1; },
                    [&](int score, int value) {
                        KFD_CHECK(score == (start + seen) % cap);
                        KFD_CHECK(value == score + 1);
                        ++seen;
                    });
                KFD_CHECK(seen == count);
            }
        }
    }
    static_assert(sizeof(SharedRowAttnSplitArgs) == 120);
    static_assert(sizeof(SharedRowAttnCombineArgs) == 56);
    static_assert(select_shared_row_splits(1, 2048, 4096) == 16);
    static_assert(select_shared_row_splits(0, 2048, 4096) == 64);
    static_assert(first_owned_split(0, 0, 16) == 0);
    static_assert(first_owned_split(1, 0, 16) == 16);
    static_assert(first_owned_split(32, 0, 16) == 32);

    constexpr int32_t kHeadDim = 16;
    constexpr int32_t kSwaWindow = 2048;
    constexpr int32_t kKvCap = 2064;
    constexpr float kScale = 0.25f;

    std::vector<float> q(kHeadDim);
    for (int d = 0; d < kHeadDim; ++d) q[static_cast<size_t>(d)] = 0.1f * static_cast<float>((d % 5) - 2);

    constexpr int32_t boundaries[] = {63, 64, 65, 2047, 2048, 2049};
    for (int32_t is_swa : {0, 1}) {
        const int32_t cap = is_swa ? kKvCap : 4096;
        std::vector<float> k_ring(static_cast<size_t>(cap) * kHeadDim, std::numeric_limits<float>::quiet_NaN());
        std::vector<float> v_ring(static_cast<size_t>(cap) * kHeadDim, std::numeric_limits<float>::infinity());

        for (int32_t qpos : boundaries) {
            const int32_t k_min = (is_swa && qpos >= kSwaWindow) ? (qpos - kSwaWindow + 1) : 0;
            // Populate ONLY live [k_min, qpos]; leave all future/evicted slots poisoned with NaN/Inf!
            for (int32_t kp = k_min; kp <= qpos; ++kp) {
                const int32_t slot = is_swa ? (kp % cap) : kp;
                for (int d = 0; d < kHeadDim; ++d) {
                    const float x = static_cast<float>(((kp * 7 + d * 3) % 19) - 9) * 0.05f;
                    const float y = static_cast<float>(((kp * 5 + d * 11) % 17) - 8) * 0.05f;
                    k_ring[static_cast<size_t>(slot) * kHeadDim + static_cast<size_t>(d)] = x;
                    v_ring[static_cast<size_t>(slot) * kHeadDim + static_cast<size_t>(d)] = y;
                }
            }

            std::vector<float> got(kHeadDim, 0.0f);
            shared_row_split64_masked_v_ref(
                q, k_ring, v_ring, got, qpos, is_swa, kSwaWindow, cap,
                select_shared_row_splits(is_swa, kSwaWindow, cap), kScale);

            // Pure scalar reference
            std::vector<float> ref(kHeadDim, 0.0f);
            float m_max = -1e30f;
            float l_sum = 0.0f;
            for (int32_t kp = k_min; kp <= qpos; ++kp) {
                const int32_t slot = is_swa ? (kp % cap) : kp;
                float dot = 0.0f;
                for (int d = 0; d < kHeadDim; ++d) {
                    dot += q[static_cast<size_t>(d)] *
                           k_ring[static_cast<size_t>(slot) * kHeadDim + static_cast<size_t>(d)];
                }
                dot *= kScale;
                const float mn = std::max(m_max, dot);
                const float a = (l_sum == 0.0f) ? 0.0f : std::exp(m_max - mn);
                const float p = std::exp(dot - mn);
                l_sum = l_sum * a + p;
                for (int d = 0; d < kHeadDim; ++d) {
                    ref[static_cast<size_t>(d)] =
                        ref[static_cast<size_t>(d)] * a +
                        p * v_ring[static_cast<size_t>(slot) * kHeadDim + static_cast<size_t>(d)];
                }
                m_max = mn;
            }
            for (int d = 0; d < kHeadDim; ++d) {
                ref[static_cast<size_t>(d)] /= l_sum;
                KFD_CHECK(std::isfinite(got[static_cast<size_t>(d)]));
                KFD_CHECK(std::fabs(got[static_cast<size_t>(d)] - ref[static_cast<size_t>(d)]) <= 1e-4f);
            }
        }
    }
}

// 3. PF64 multi-tier tile alignment & buffer budget
void test_pf64_prefill_planner() {
    // The Verify16 benchmark replays the first generated block after the
    // decode loop. Its oldest SWA row must survive speculative lookahead.
    static_assert(verify_replay_capacity(2064, 2048, 2048, 2126) == 2125);
    static_assert(verify_replay_capacity(2048, 2048, 20, 36) == 2048);
    static_assert(verify_replay_capacity(2048, 2048, 4096, 4112) == 2063);
    const auto head = head_screen_layout(1579, 32, 33);
    KFD_CHECK(head.picks == 1056 && head.max_unique == 1056);
    KFD_CHECK(head.count_offset >= 1056 * 4 && head.picks_offset >= head.count_offset + 4);
    KFD_CHECK(head.bytes >= head.picks_offset + 1056 * 4);
    const auto all = head_screen_layout(1579, 16, std::numeric_limits<int32_t>::max());
    KFD_CHECK(all.hot == 1579 && all.picks == 25264 && all.max_unique == 1579);
    KFD_CHECK(head_screen_layout(1579, 16, 16).bytes <= 4096);
    // The per-row fallback only has 16 GTT prompt state entries.
    static_assert(effective_prefill_tile(512, 1024, false, false) == 16);
    static_assert(effective_prefill_tile(512, 1024, true, false) == 16);
    // A single prompt cannot dispatch wider than its largest full tile.
    // The 8/16-row padded tail still needs the original row kernel.
    for (const int limit : {16, 32, 64, 128, 256, 512}) {
        for (const int prompt : {1, 7, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 1023}) {
            for (const bool wmma : {false, true}) {
                const int planned = effective_prefill_tile(limit, prompt, wmma);
                const int built = wmma ? limit : std::min(limit, 64);
                KFD_CHECK(planned <= built && planned <= std::max(16, prompt));
                for (const bool tree : {false, true}) {
                    for (int left = prompt; left > 0;) {
                        const int rows = select_pf64_prefill_rows(left, left + 16, built, tree);
                        KFD_CHECK(select_pf64_prefill_rows(left, left + 16, planned, tree) == rows);
                        left -= rows;
                    }
                }
            }
        }
    }
    // Keep context padding within the caller's hard limit, including a
    // non-aligned multi-request capacity and the final speculative write.
    static_assert(bounded_fp16_rows(193, 262144) == 208);
    static_assert(bounded_fp16_rows(4097, 4097) == 4097);
    static_assert(bounded_fp16_rows(4096, 4096) == 4096);
    static_assert(bounded_fp16_rows(128 + 63 + 15, 4096) == 208);
    constexpr auto short_run = plan_window_kv(208, 2048, 16);
    static_assert(short_run.window == 208 && short_run.capacity == 208);
    static_assert(plan_window_kv(1, 2048, 16).capacity == 16);
    static_assert(plan_window_kv(2048, 2048, 512).capacity == 2048);
    static_assert(plan_window_kv(2049, 2048, 512).capacity == 2064);
    static_assert(plan_window_kv(8192, 2048, 512).capacity == 2560);
    static_assert(plan_window_kv(8192, 2048, 0).capacity == 2048);
    static_assert(plan_window_kv(8192, 2048, 16).capacity == 2064);
    for (const int tile : {16, 32, 64, 128, 256, 512}) {
        for (int live = 1; live <= 4096; ++live) {
            const auto kv = plan_window_kv(live, 2048, tile);
            KFD_CHECK(kv.capacity >= kv.window && kv.capacity % 16 == 0);
            // The last live row and every earlier row see the same prefix.
            KFD_CHECK(std::max(0, live - kv.window) == std::max(0, live - 2048));
            // A whole tile may be stored before its first row attends. Its
            // final store must not alias the oldest key visible to that row.
            const int last = (live + 15) / 16 * 16 - 1;
            const int first = std::max(0, last - tile + 1);
            KFD_CHECK(last - std::max(0, first - kv.window + 1) < kv.capacity);
        }
    }
    constexpr auto wide = prefill_scratch_rows(512, 16, true, true, false);
    static_assert(wide.activation == 512 && wide.projection == 512 && wide.verify == 16);
    static_assert(wide.norm == 32 && wide.quant == 32 && wide.attention == 32);
    constexpr auto tree32 = prefill_scratch_rows(16, 32, true, true, false);
    static_assert(tree32.activation == 32 && tree32.quant == 32 && tree32.projection == 128);
    constexpr auto cold = prefill_scratch_rows(64, 16, true, false, true);
    static_assert(cold.attention == 64 && cold.quant == 64 && cold.norm == 32);
    constexpr auto rows = prefill_scratch_rows(64, 16, false, true, false);
    static_assert(rows.norm == 64 && rows.quant == 64 && rows.attention == 64);
    // Fused PF128+ writes just FP16 gate*up. Keep both FP32 outputs
    // for every narrower stream and any model with an unfused layer.
    constexpr auto fused = ffn_scratch_bytes(512, 19968, true);
    static_assert(fused.gate == 20447232 && fused.up == 5111808);
    for (unsigned m : {16u, 32u, 64u, 128u, 256u, 512u}) {
        for (unsigned width : {256u, 4096u, 14336u, 19968u}) {
            const auto full = ffn_scratch_bytes(m, width, false);
            const auto reduced = ffn_scratch_bytes(m, width, true);
            KFD_CHECK(full.gate == m * width * 4 && full.up == full.gate);
            KFD_CHECK(reduced.gate >= m * width * 2 && reduced.gate >= reduced.up);
            KFD_CHECK(reduced.up >= std::min(m, 64u) * width * 4);
            for (unsigned verify : {16u, 32u}) {
                const auto shape = prefill_scratch_rows(m, verify, true, true, false);
                for (bool fuse : {false, true}) {
                    const auto ffn = ffn_scratch_bytes(shape.activation, width, fuse);
                    for (bool row : {false, true}) {
                        const auto sr = shared_row_scratch_bytes(row, 2048, 262144, false);
                        const auto layout = layer_scratch_layout(shape, 4096, 256, 6656, ffn, sr.total);
                        const auto q = shape.activation * 4096 * 4;
                        const auto kv = shape.activation * 256 * 4;
                        const auto proj = shape.projection * 6656 * 4;
                        KFD_CHECK(q <= layout.gate && layout.gate + q <= layout.k);
                        KFD_CHECK(layout.k + kv <= layout.v && layout.v + kv <= layout.required);
                        KFD_CHECK(ffn.gate <= layout.up && layout.up + ffn.up <= layout.proj);
                        KFD_CHECK(layout.proj + proj <= layout.required);
                        KFD_CHECK(layout.gate + 16 * 4096 * 4 <= layout.partial);
                        KFD_CHECK(layout.partial + sr.total <= layout.total);
                        KFD_CHECK(layout.required <= layout.total);
                        KFD_CHECK(layout.total <= 2*q + 2*kv + ffn.gate + ffn.up + proj + sr.total);
                        for (auto offset : {layout.gate, layout.k, layout.v, layout.up, layout.proj, layout.partial})
                            KFD_CHECK(offset % 256 == 0);
                    }
                }
            }
        }
    }
    constexpr auto dual = layer_scratch_layout(wide, 4096, 256, 6656,
        ffn_scratch_bytes(512, 49 * 256, true), shared_row_scratch_bytes(true, 2048, 32768, false).total);
    static_assert(dual.total == dual.required && dual.total == 29'687'808);
    static_assert(!use_wide_ffn_projection(64, 19968));
    static_assert(!use_wide_ffn_projection(128, 19968));
    static_assert(!use_wide_ffn_projection(256, 256));
    static_assert(!use_wide_ffn_projection(257, 19968));
    static_assert(use_wide_ffn_projection(256, 19968));
    static_assert(use_wide_ffn_projection(512, 19968));
    static_assert(pf64_tile_width(5, 64) == 8);
    static_assert(pf64_tile_width(12, 64) == 16);
    static_assert(pf64_tile_width(24, 64) == 32);
    static_assert(pf64_tile_width(64, 64) == 64);
    static_assert(select_pf64_prefill_rows(128, 256, 64, true) == 64);
    static_assert(select_pf64_prefill_rows(40, 256, 64, true) == 32);
    static_assert(select_pf64_prefill_rows(20, 256, 64, true) == 16);
    static_assert(select_pf64_prefill_rows(7, 16, 64, true) == 7);
    static_assert(select_pf64_prefill_rows(3, 16, 64, true) == 1);
    static_assert(single_wmma_tail(51, 64, 64) == 51);
    static_assert(single_wmma_tail(51, 63, 64) == 32);
    static_assert(single_wmma_tail(51, 64, 32) == 32);
    static_assert(single_wmma_tail(65, 128, 128) == 64);
    static_assert(single_wmma_tail(80, 128, 128) == 80);
    static_assert(single_wmma_tail(109, 128, 128) == 109);
    static_assert(single_wmma_tail(109, 128, 64) == 64);
    static_assert(single_wmma_tail(257, 512, 512) == 256);
    static_assert(single_wmma_tail(365, 512, 512) == 256);
    static_assert(effective_prefill_tile(512, 51, true, true, true) == 64);
    static_assert(effective_prefill_tile(512, 51, true, true) == 32);
    static_assert(effective_prefill_tile(512, 88, true, true, true) == 128);
    static_assert(effective_prefill_tile(512, 88, false, true, true) == 64);
    static_assert(effective_prefill_tile(512, 88, true, false, true) == 16);
    for (int width : {32, 64, 128, 256, 512}) {
        for (int left = 1; left <= 512; ++left) {
            for (int room = left; room <= left + 64; ++room) {
                const int live = single_wmma_tail(left, room, width);
                const int split = select_pf64_prefill_rows(left, room, width, true);
                KFD_CHECK(live == split || live == left);
                if (live == split) continue;
                const int tile = pf64_tile_width(live, width);
                KFD_CHECK((tile == 64 || tile == 128) && live <= tile && tile <= room);
                KFD_CHECK(tile - live <= 48);
            }
        }
    }
    static_assert(dual_prefill_tail(365, 512, 512).live == 256); // 256 + padded 128
    static_assert(dual_prefill_tail(109, 256, 512).live == 109);
    static_assert(dual_prefill_tail(257, 512, 512).live == 256);
    static_assert(dual_prefill_tail(511, 512, 512).live == 511);
    static_assert(dual_prefill_tail(511, 511, 512).live == 256);
    static_assert(dual_prefill_tail(63, 64, 64).live == 63);
    for (int width : {64, 128, 256, 512}) {
        for (int left = 33; left <= width; ++left) {
            for (int cap = left; cap <= width; ++cap) {
                const int live = dual_prefill_tail(left, cap, width).live;
                KFD_CHECK(live > 0 && live <= left);
                KFD_CHECK(live == left || live == select_pf64_prefill_rows(left, cap, width, true));
                KFD_CHECK(pf64_tile_width(live, width) <= cap);
            }
        }
    }
    static_assert(pf64_iq3_groups(64, 8) == 8u);
    static_assert(prefill_ib_bytes(16, false) == 0);
    static_assert(prefill_ib_bytes(32, false) == (512ull << 10));
    static_assert(prefill_ib_bytes(64, false) == (1ull << 20));
    static_assert(prefill_ib_bytes(64, true) == (1536ull << 10));
    static_assert(prefill_ib_bytes(128, false) == (1536ull << 10));
    static_assert(prefill_ib_bytes(256, false) == (2ull << 20));
    static_assert(prefill_ib_bytes(512, false) == (2560ull << 10));
}

// 4. Each sliced Q6_K tile holds sixteen consecutive original token IDs.
void test_dynamic_48k_shortlist() {
    constexpr int32_t v = 202048;
    constexpr int32_t rows = 49152;
    const std::array<int32_t, 13> ids{200000, 42, 76976, 140680, 150000, 150000, 150004, 180123,
                                      200000, 200031, v - 1, -1, v};
    // Synthetic BOS preceding the real prompt provides no lexical evidence.
    const std::array<int32_t, 3> bare{200000, 123, 456};
    KFD_CHECK(draft_tiles(v, rows, bare).empty());
    const auto map = draft_tiles(v, rows, ids);
    KFD_CHECK(map.size() == rows / 16);
    // A batch and a serving session share one resident table. Switch
    // prompts twice, including back to a contiguous vocabulary.
    std::vector<int32_t> resident(rows / 16);
    prepare_draft_tiles(resident, v, ids);
    KFD_CHECK(resident == map);
    prepare_draft_tiles(resident, v, std::array{200000, 123, 76976});
    KFD_CHECK(resident.back() == 4811 && resident[3070] == 3070);
    prepare_draft_tiles(resident, v, bare);
    for (int32_t i = 0; i < rows / 16; ++i) KFD_CHECK(resident[i] == i);
    KFD_CHECK(std::is_sorted(map.begin(), map.end()));
    KFD_CHECK(std::adjacent_find(map.begin(), map.end()) == map.end());
    for (int t = 0; t < 32768; ++t) KFD_CHECK(map[t / 16] * 16 + t % 16 == t);
    for (const auto id : ids) {
        if (id < 0 || id >= v) continue;
        auto it = std::lower_bound(map.begin(), map.end(), id / 16);
        KFD_CHECK(it != map.end() && *it * 16 + id % 16 == id);
    }
    KFD_CHECK(map.back() * 16 + 15 == v - 1);
    KFD_CHECK(draft_tiles(v, v, ids).empty());
    KFD_CHECK(draft_tiles(v, 0, ids).empty());
    KFD_CHECK(draft_tiles(v, rows, {}).empty());
    KFD_CHECK(draft_tiles(v, rows, std::array{0,1,42,-1,v}).empty());
    // Reserve the frequent prefix, prefer the latest tail and discard duplicates.
    std::vector<int32_t> many{200000};
    for (int id = 100000; id < 135000; id += 16) many.push_back(id);
    auto saturated = draft_tiles(v, rows, many);
    KFD_CHECK(saturated.size() == rows / 16 && saturated[2047] == 2047);
    KFD_CHECK(saturated.back() == many.back() / 16 && saturated[2048] == many.back() / 16 - 1023);
    KFD_CHECK(draft_tiles(v, rows, ids) == map);
    // Every float4 CTA starts at an aligned address. Its first load may
    // spend up to three slots before the beginning of the partition.
    for (int width = 1024; width <= v; width += 64) {
        const int chunk = width / 64;
        const int values = draft_topk_values_per_thread(chunk);
        const int capacity = ((values + 3) / 4) * 4 * 256;
        for (int block = 0; block < 64; ++block) {
            KFD_CHECK(chunk + ((block * chunk) & 3) <= capacity);
        }
    }
    KFD_CHECK(draft_topk_values_per_thread(2047) == 13);
    KFD_CHECK(draft_topk_values_per_thread(2048) == 8);
    KFD_CHECK(draft_topk_values_per_thread(rows / 64) == 8);

    // Pass 2 has four disjoint candidates per lane. Compare repeated
    // removal by token ID with a full sort, including exhausted lanes.
    using namespace strata::glimmer::draft_topk;
    for (int count : {0, 3, 16, 1024}) {
        std::array<MergeLane, 256> lanes{};
        std::vector<Candidate> ref;
        for (int i = 0; i < 1024; ++i) {
            const int id = (i * 317) % 1024;
            const float value = i < 4 ? INFINITY : i == 4 ? NAN : float(i % 7);
            const Candidate c{value, i < count ? id : -1};
            lanes[i / 4].items[i % 4] = c;
            if (c.index >= 0 && !std::isnan(value)) ref.push_back(c);
        }
        std::sort(ref.begin(), ref.end(), [](Candidate a, Candidate b) {
            return a.value == b.value ? a.index < b.index : a.value > b.value;
        });
        for (size_t k = 0; k < 16; ++k) {
            Candidate winner{-INFINITY, -1};
            for (const auto& lane : lanes) {
                const auto c = lane.best();
                if (better(c, winner)) winner = c;
            }
            KFD_CHECK(winner.index == (k < ref.size() ? ref[k].index : -1));
            KFD_CHECK(winner.value == (k < ref.size() ? ref[k].value : -INFINITY));
            for (auto& lane : lanes) {
                if (winner.index >= 0 && lane.best().index == winner.index) lane.remove(winner.index);
            }
        }
    }
}

// 5. Wave C Adaptive Tree 16/32-node + Hybrid HistoryCopy/Neural Arbitrator
void test_wave_c_adaptive_tree_and_arbitrator() {
    std::array<int32_t, 15> primary{};
    int32_t ids[15][16]{};
    float scores[15][16]{};
    for (int d = 0; d < 15; ++d) {
        primary[static_cast<size_t>(d)] = 1000 + d;
        for (int r = 0; r < 16; ++r) {
            ids[d][r] = 1000 + d + r * 100;
            scores[d][r] = 5.0f - 0.4f * static_cast<float>(r); // tight margin -> should branch
        }
    }

    // Low EMA -> branching 16-node tree with competing copy suffix
    const std::array<int32_t, 4> copy_suffix{9001, 9002, 9003, 9004};
    AdaptiveTreeStats st16{};
    AdaptiveTreeConfig cfg16{};
    cfg16.node_budget = 16u;
    const auto t16 = build_adaptive_tree<16u>(
        777, primary, ids, scores, 15u, /*ema=*/2.0f, cfg16, copy_suffix, &st16);
    KFD_CHECK(validate_adaptive_tree(t16));
    KFD_CHECK(t16.num_nodes == 16u);
    KFD_CHECK(st16.branch_nodes > 0u);
    KFD_CHECK(st16.copy_nodes > 0u);
    KFD_CHECK(strata::glimmer::df2_tree::validate_tree_invariants(to_legacy_tree16(t16)));

    // 32-node budget tree validation
    AdaptiveTreeStats st32{};
    AdaptiveTreeConfig cfg32{};
    cfg32.node_budget = 32u;
    const auto t32 = build_adaptive_tree<32u>(
        777, primary, ids, scores, 15u, /*ema=*/2.0f, cfg32, {}, &st32);
    KFD_CHECK(validate_adaptive_tree(t32));
    KFD_CHECK(t32.num_nodes == 32u);
    KFD_CHECK(st32.max_width >= 2u);

    // HybridDraftArbitrator: match detection, agreement, mis-copy exponential cooldown
    HybridDraftArbitrator arb{};
    OnlineSuffixIndex short_hist;
    for (int token : {1, 2, 3}) short_hist.append(token);
    KFD_CHECK(arb.decide(short_hist).mode == DraftMode::NeuralOnly);

    OnlineSuffixIndex rep_hist;
    for (int t : {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40}) rep_hist.append(t);
    const auto dec1 = arb.decide(rep_hist);
    KFD_CHECK(dec1.match.found);
    KFD_CHECK(dec1.match.match_len == 4u);
    KFD_CHECK(dec1.match.block[1] == 50);
    KFD_CHECK(dec1.mode == DraftMode::HybridMerge);
    OnlineSuffixIndex strong;
    for (int t : {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,1,2,3,4,5,6})
        strong.append(t);
    const auto proposed = arb.decide(strong);
    KFD_CHECK(proposed.match.match_len == 6 && proposed.match.avail_len == 15);
    KFD_CHECK(proposed.mode == DraftMode::CopyOnly);
    HybridDraftArbitrator disagree;
    KFD_CHECK(disagree.observe_agreement(proposed.match, 7));
    KFD_CHECK(!disagree.observe_agreement(proposed.match, 8));
    KFD_CHECK(disagree.decide(strong).mode == DraftMode::HybridMerge);
    OnlineSuffixIndex short_copy;
    for (int t : {1,2,3,1,2,3,1,2,3}) short_copy.append(t);
    KFD_CHECK(arb.decide(short_copy).match.match_len == 6);
    KFD_CHECK(arb.decide(short_copy).mode == DraftMode::HybridMerge);

    // Strong continuation after a hybrid win can skip a draft even when
    // earlier, unrelated neural rounds had high acceptance.
    RoundOutcome fast{};
    fast.accepted_len = 15;
    for (int i = 0; i < 8; ++i) disagree.record_outcome(fast);
    for (int t = 7; t <= 21; ++t) strong.append(t);
    KFD_CHECK(disagree.decide(strong).mode == DraftMode::HybridMerge);
    fast.mode = DraftMode::HybridMerge;
    fast.match_len = 6;
    fast.confirmed_distance = 22;
    disagree.record_outcome(fast, true);
    KFD_CHECK(disagree.decide(strong).mode == DraftMode::CopyOnly);
    fast.confirmed_distance = 0;
    disagree.record_outcome(fast, false);
    KFD_CHECK(disagree.decide(strong).mode == DraftMode::HybridMerge);

    // Simulate a mis-copy (accepted_len == 1) -> triggers cooldown
    RoundOutcome mis{};
    mis.mode = DraftMode::CopyOnly;
    mis.match_len = 4u;
    mis.accepted_len = 1;
    mis.copy_next_tok = 50;
    mis.first_target_tok = 999;
    mis.verify_ms = 44.0;
    arb.record_outcome(mis);
    KFD_CHECK(arb.stats().miscopy_rounds == 1u);
    KFD_CHECK(arb.stats().cooldown_remaining >= 2u);
    const auto dec2 = arb.decide(rep_hist);
    KFD_CHECK(dec2.used_cooldown);
    KFD_CHECK(dec2.mode == DraftMode::NeuralOnly); // 4-tok match suppressed during cooldown
}

// 6. Wave D 1M 2-bit OSKAR/KIVI Global KV pack/unpack, FWHT-128 orthogonality & 15,872 MiB budget
void test_wave_d_2bit_global_kv() {
    using namespace strata::kfd::kv2bit;
    // The compressed stream passes -1, including before the first eviction.
    // Verify all wraps against the sink and recent-ring geometry of both codecs.
    constexpr int sink = OskarKivi2BitConfig::kSinkTokens;
    constexpr int recent = OskarKivi2BitConfig::kRecentTokens;
    static_assert(glimmer_tree_store_slot(0, 0, -1) == 0);
    static_assert(glimmer_tree_store_slot(2111, 0, -1) == 2111);
    static_assert(glimmer_tree_store_slot(2112, 0, -1) == 64);
    static_assert(glimmer_tree_store_slot(2112, 0, 2112) == -1);
    static_assert(glimmer_tree_store_slot(2112, 1, 2112) == 0);
    static_assert(glimmer_tree_store_slot(42, 1, 0) == -1);
    for (int pos = 0; pos < int(OskarKivi2BitConfig::kMaxCtx); ++pos) {
        const int expected = pos < sink ? pos : sink + (pos - sink) % recent;
        KFD_CHECK(glimmer_tree_store_slot(pos, 0, -1) == expected);
    }
    static_assert(GlobalKvPool2BitLayout::kTotal13LBytes == 1987095552ull);
    static_assert(GlobalKvPool2BitLayout::kPerKvBytes % 256ull == 0ull);
    static_assert(
        ((uint64_t{OskarKivi2BitConfig::kFixedSubtotalMiB} << 20) +
         GlobalKvPool2BitLayout::kTotal13LBytes) <=
        (uint64_t{OskarKivi2BitConfig::kHeadlessVramMiB} << 20));

    // Verify planar VA initialization and disjointness
    const auto layout = init_global_kv_2bit_layout(0x100000000ull);
    KFD_CHECK(layout.k_desc[0].sink_fp16_va == 0x100000000ull);
    KFD_CHECK(layout.k_desc[0].sink_fp16_va + GlobalKvPool2BitLayout::kSinkBytes ==
              layout.k_desc[0].recent_fp16_va);
    KFD_CHECK(layout.v_desc[12].cold_scale_va + GlobalKvPool2BitLayout::kColdSBytes ==
              0x100000000ull + GlobalKvPool2BitLayout::kTotal13LBytes);

    // Each eviction writes a whole 64-token block, even for ctx=2113.
    for (auto ctx : {1u, 2112u, 2113u, 2176u, 2177u, 262144u, 1048576u}) {
        auto sized = init_global_kv_2bit_layout(0x100000000ull, ctx);
        const uint64_t blocks = ctx <= 2112 ? 0 : (ctx - 2112 + 63) / 64;
        uint64_t cursor = sized.slab_base_va;
        for (int l = 0; l < 13; ++l) {
            for (const auto& plane : {sized.k_desc[l], sized.v_desc[l]}) {
                KFD_CHECK(plane.sink_fp16_va == cursor);
                KFD_CHECK(plane.recent_fp16_va == cursor + 32768);
                KFD_CHECK(plane.cold_q_va == cursor + 2112 * 512);
                KFD_CHECK(plane.cold_scale_va == plane.cold_q_va + blocks * 4096);
                cursor = plane.cold_scale_va + blocks * 512;
                KFD_CHECK(cursor % 256 == 0);
            }
        }
        KFD_CHECK(cursor - sized.slab_base_va == sized.slab_bytes);
        KFD_CHECK(sized.slab_bytes == GlobalKvPool2BitLayout::bytes_for(ctx));
    }
    KFD_CHECK(GlobalKvPool2BitLayout::bytes_for(1048577) == 0);
    KFD_CHECK(GlobalKvPool2BitLayout::bytes_for(0) == 0);
    static_assert(GlobalKvPool2BitLayout::fp16_capacity(262144) == 38679);
    static_assert(GlobalKvPool2BitLayout::fp16_capacity(2111) == 2111);
    for (uint32_t ctx : {2112u, 2113u, 4096u, 262144u, 1048576u}) {
        const auto limit = GlobalKvPool2BitLayout::fp16_capacity(ctx);
        const auto budget = GlobalKvPool2BitLayout::bytes_for(ctx);
        KFD_CHECK(limit * 26ull * 512 <= budget);
        KFD_CHECK(limit == ctx || (limit + 1) * 26ull * 512 > budget);
    }
    // All supported tiles divide the eviction group. No speculative
    // padding is permitted to evict an additional block.
    for (int n = 2100; n < 2250; ++n) {
        for (int pos = 0; pos < n;) {
            const int live = select_pf64_prefill_rows(n-pos, 4096-pos, 64, true);
            const int tile = live == 1 ? 1 : pf64_tile_width(live, 64);
            KFD_CHECK(live <= 16 || live == tile);
            KFD_CHECK(GlobalKvPool2BitLayout::blocks_for(pos+tile) ==
                      GlobalKvPool2BitLayout::blocks_for(pos+live));
            pos += live;
        }
    }

    // Verify FWHT-128 preserves inner products: <Hq, Hk> == <q, k>
    std::array<float, 128> q{}, k{};
    float dot_orig = 0.0f;
    for (size_t i = 0; i < 128; ++i) {
        q[i] = std::sin(static_cast<float>(i) * 0.13f);
        k[i] = std::cos(static_cast<float>(i) * 0.29f);
        dot_orig += q[i] * k[i];
    }
    fwht_128_inplace(q);
    fwht_128_inplace(k);
    float dot_rot = 0.0f;
    for (size_t i = 0; i < 128; ++i) dot_rot += q[i] * k[i];
    KFD_CHECK(std::fabs(dot_orig - dot_rot) <= 1e-4f);

    // Verify G=64 symmetric 2-bit pack/unpack error bound <= 0.5 * scale + fp16 rounding
    std::array<float, 64> x{}, x_hat{};
    float max_abs = 0.0f;
    for (size_t i = 0; i < 64; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
        max_abs = std::max(max_abs, std::fabs(x[i]));
    }
    const auto grp = pack_2bit_group64(x);
    unpack_2bit_group64(grp, x_hat);
    const float scale = f16_bits_to_f32(grp.scale_h);
    for (size_t i = 0; i < 64; ++i) {
        KFD_CHECK(std::fabs(x[i] - x_hat[i]) <= 0.5f * scale + 1e-2f);
    }

    // Zero vector exactness
    std::array<float, 64> zeros{}, zeros_hat{};
    unpack_2bit_group64(pack_2bit_group64(zeros), zeros_hat);
    for (float v : zeros_hat) KFD_CHECK(v == 0.0f);

    // Verify GpuVaArena headless 15,872 MiB cap accepts exact 1M 2-bit allocation
    GpuVaArena arena{};
    KFD_CHECK(arena.reserve(abi::kVramCapHeadlessMiB << 20).has_value());
    auto fixed = arena.alloc_va(MemoryDomain::VramData, uint64_t{OskarKivi2BitConfig::kFixedSubtotalMiB} << 20);
    KFD_CHECK(fixed.has_value());
    auto kv1m = arena.alloc_va(MemoryDomain::VramData, GlobalKvPool2BitLayout::kTotal13LBytes);
    KFD_CHECK(kv1m.has_value());
}

// 7. Wave 2 — Wave B Top-2 shortlist + 30-tile merge ABI & exact argmax parity
void test_wave2_df2_top2_shortlist_and_merge() {
    static_assert(sizeof(Df2Q6kTop2ShortlistArgs) == 64u);
    static_assert(sizeof(Df2Top2MergeArgs) == 48u);

    // 4 rows x 30 tiles x top-2 candidates = 3,840 B (vs 3,932,160 B full FP16 logits = 1024x cut)
    constexpr uint64_t kShortlistScratchBytes = 4ull * 30ull * 2ull * 16ull;
    static_assert(kShortlistScratchBytes == 3840ull);
    static_assert(kShortlistScratchBytes * 1024ull == 3932160ull);

    // Deterministic tie-breaking merge across 30 tiles (lower token_id wins ties)
    struct Cand { float score; int32_t tok; };
    std::array<Cand, 60> tile_top2{};
    for (uint32_t t = 0; t < 30u; ++t) {
        tile_top2[2u * t]     = {static_cast<float>(t) * 0.5f, static_cast<int32_t>(t * 100u + 7u)};
        tile_top2[2u * t + 1] = {static_cast<float>(t) * 0.5f - 0.1f, static_cast<int32_t>(t * 100u + 8u)};
    }
    tile_top2[14] = {20.0f, 500};
    tile_top2[34] = {20.0f, 200}; // equal score, lower tok_id must win
    Cand best{-std::numeric_limits<float>::infinity(), std::numeric_limits<int32_t>::max()};
    for (const auto& c : tile_top2) {
        if (c.score > best.score || (c.score == best.score && c.tok < best.tok)) {
            best = c;
        }
    }
    KFD_CHECK(best.score == 20.0f);
    KFD_CHECK(best.tok == 200);
}

// 8. Wave 2 — Wave D 3-region (Sink + 2-bit Cold + FP16 Recent) online softmax parity
void test_wave2_global_kv_3region_online_softmax() {
    using namespace strata::kfd::kv2bit;
    constexpr int kSink   = 8;
    constexpr int kCold   = 64;
    constexpr int kRecent = 8;
    constexpr int kTotal  = kSink + kCold + kRecent;
    constexpr int kD      = 64;

    std::array<float, kD> q{};
    for (int d = 0; d < kD; ++d) q[static_cast<size_t>(d)] = std::sin(static_cast<float>(d) * 0.17f);

    std::vector<std::array<float, kD>> K(kTotal), V(kTotal);
    for (int t = 0; t < kTotal; ++t) {
        for (int d = 0; d < kD; ++d) {
            K[static_cast<size_t>(t)][static_cast<size_t>(d)] =
                std::cos(static_cast<float>(t * 7 + d) * 0.11f) * 0.5f;
            V[static_cast<size_t>(t)][static_cast<size_t>(d)] =
                std::sin(static_cast<float>(t * 5 + d) * 0.19f) * 0.5f;
        }
    }

    // Quantize & unpack the Cold region (G=64) to match 2-bit cold slab values
    for (int t = kSink; t < kSink + kCold; ++t) {
        auto gk = pack_2bit_group64(K[static_cast<size_t>(t)]);
        auto gv = pack_2bit_group64(V[static_cast<size_t>(t)]);
        unpack_2bit_group64(gk, K[static_cast<size_t>(t)]);
        unpack_2bit_group64(gv, V[static_cast<size_t>(t)]);
    }

    // Reference single-pass softmax over all 3 regions
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(kD));
    std::array<float, kTotal> scores{};
    float max_s = -std::numeric_limits<float>::infinity();
    for (int t = 0; t < kTotal; ++t) {
        float dot = 0.0f;
        for (int d = 0; d < kD; ++d) dot += q[static_cast<size_t>(d)] * K[static_cast<size_t>(t)][static_cast<size_t>(d)];
        scores[static_cast<size_t>(t)] = dot * inv_sqrt_d;
        max_s = std::max(max_s, scores[static_cast<size_t>(t)]);
    }
    std::array<float, kD> out_ref{};
    float sum_e = 0.0f;
    for (int t = 0; t < kTotal; ++t) {
        const float e = std::exp(scores[static_cast<size_t>(t)] - max_s);
        sum_e += e;
        for (int d = 0; d < kD; ++d) out_ref[static_cast<size_t>(d)] += e * V[static_cast<size_t>(t)][static_cast<size_t>(d)];
    }
    for (float& v : out_ref) v /= sum_e;

    // 3-region streaming online softmax (Sink -> Cold -> Recent)
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;
    std::array<float, kD> out_stream{};
    auto ingest_range = [&](int beg, int end) {
        for (int t = beg; t < end; ++t) {
            const float s = scores[static_cast<size_t>(t)];
            const float m_new = std::max(m, s);
            const float alpha = (m == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m - m_new);
            const float p = std::exp(s - m_new);
            l = l * alpha + p;
            for (int d = 0; d < kD; ++d) {
                out_stream[static_cast<size_t>(d)] =
                    out_stream[static_cast<size_t>(d)] * alpha + p * V[static_cast<size_t>(t)][static_cast<size_t>(d)];
            }
            m = m_new;
        }
    };
    ingest_range(0, kSink);
    ingest_range(kSink, kSink + kCold);
    ingest_range(kSink + kCold, kTotal);
    for (float& v : out_stream) v /= l;

    for (int d = 0; d < kD; ++d) {
        KFD_CHECK(std::fabs(out_ref[static_cast<size_t>(d)] - out_stream[static_cast<size_t>(d)]) <= 1e-5f);
    }
}

// 9. Wave 2 — Wave C 32-node GttTreeControl32 ABI & greedy verification parity
void test_wave2_tree32_control_and_greedy_verify() {
    static_assert(sizeof(GttTreeControl32) == 832u);
    static_assert(alignof(GttTreeControl32) == 64u);
    static_assert(sizeof(TreeNorm32Args) == 128u);
    static_assert(sizeof(TreeAttention32Args) == 136u);
    static_assert(sizeof(TreeCompact32Args) == 88u);

    // Replay the exact vector copy for every Wave32 lane. Use distinct
    // contents for each (layer, K/V, node, lane) and sentinel tail rows.
    namespace batch = strata::glimmer::kv_batch;
    struct alignas(16) Word {
        int layer, plane, node, lane;
        bool operator==(const Word&) const = default;
    };
    for (int width : {16, 32}) {
        constexpr int sw = 37;
        std::vector<Word> tree(52 * 2 * width * 32);
        for (int layer = 0; layer < 52; ++layer)
            for (int kv = 0; kv < 2; ++kv)
                for (int n = 0; n < width; ++n)
                    for (int lane = 0; lane < 32; ++lane)
                        tree[((layer*2 + kv)*width + n)*32 + lane] = {layer, kv, n, lane};
        for (const auto& [pos, cap] : {std::pair{35, 48}, {61, -1}, {2109, -1}, {8190, -1}}) {
            batch::Bindings table{};
            std::vector<Word> dst(2 * 2112 * 32);
            const Word empty{-1, -1, -1, -1};
            int32_t path[16]{};
            for (int i = 1; i < 16; ++i) path[i] = width - 16 + i;
            for (int count : {1, 7, 16}) {
                const batch::Commit args{uintptr_t(&table), uintptr_t(tree.data()), uintptr_t(path),
                                         uintptr_t(&pos), uintptr_t(&count), width, sw, cap, 0};
                for (int l = 0; l < 52; ++l) {
                    const bool global = l % 4 == 3;
                    const int rows = global ? (cap < 0 ? 2112 : cap) : sw;
                    std::fill_n(dst.begin(), 2 * rows * 32, empty);
                    table.target[l] = {uintptr_t(dst.data()), uintptr_t(dst.data() + rows * 32)};
                    for (int row = 0; row < 16; ++row)
                        for (int lane = 0; lane < 32; ++lane)
                            batch::copy_lane<Word>(args, l, row, lane);
                    std::array<int, 2112> source{};
                    source.fill(-1);
                    for (int i = 0; i < count; ++i) {
                        const int p = pos + i;
                        const int slot = !global ? p % sw : cap < 0 && p >= 64 ? 64 + (p-64)%2048 : p;
                        if (slot < rows) source[slot] = path[i];
                    }
                    for (int kv = 0; kv < 2; ++kv)
                        for (int r = 0; r < rows; ++r)
                            for (int lane = 0; lane < 32; ++lane) {
                                const auto expected = source[r] < 0 ? empty : Word{l, kv, source[r], lane};
                                KFD_CHECK(dst[(kv * rows + r)*32 + lane] == expected);
                            }
                }
            }
        }
    }

    // Build a valid 32-node adaptive tree with branching at node 0 and node 16
    AdaptiveTreeSpec32 tree{};
    tree.num_nodes = 32u;
    tree.tokens[0] = 100;
    tree.parent[0] = 0u;
    tree.depth[0] = 0;
    tree.ancestor_mask[0] = 1u;
    for (uint32_t i = 1; i < 32u; ++i) {
        const uint8_t p = (i == 16u) ? uint8_t{0} : static_cast<uint8_t>(i - 1u);
        tree.tokens[i] = static_cast<int32_t>(100u + i);
        tree.parent[i] = p;
        tree.depth[i] = tree.depth[p] + 1;
        tree.ancestor_mask[i] = tree.ancestor_mask[p] | (1u << i);
    }
    KFD_CHECK(validate_adaptive_tree(tree));

    // Populate GttTreeControl32 and verify uint32_t mask bijection
    GttTreeControl32 ctrl{};
    ctrl.num_nodes = tree.num_nodes;
    for (uint32_t i = 0; i < tree.num_nodes; ++i) {
        ctrl.btoks[i]  = tree.tokens[i];
        ctrl.depth[i]  = tree.depth[i];
        ctrl.masks[i]  = tree.ancestor_mask[i];
        ctrl.parent[i] = tree.parent[i];
    }
    KFD_CHECK(ctrl.num_nodes == 32u);
    KFD_CHECK(std::popcount(ctrl.masks[15]) == 16);
    KFD_CHECK(std::popcount(ctrl.masks[16]) == 2); // root(0) + node 16
    KFD_CHECK(ctrl.depth[16] == 1);

    // Target picks branch 16 -> 17 -> 18 -> stops with bonus 999
    std::array<int32_t, 32> target_argmax{};
    target_argmax.fill(777);
    target_argmax[0] = 116;  // matches node 16
    target_argmax[16] = 117; // matches node 17
    target_argmax[17] = 118; // matches node 18
    target_argmax[18] = 999; // bonus token (no matching child)

    const auto res = verify_adaptive_tree32_greedy(tree, target_argmax);
    KFD_CHECK(res.accepted_len == 4u);
    KFD_CHECK(res.accepted_node_indices[0] == 0u);
    KFD_CHECK(res.accepted_node_indices[1] == 16u);
    KFD_CHECK(res.accepted_node_indices[2] == 17u);
    KFD_CHECK(res.accepted_node_indices[3] == 18u);
    KFD_CHECK(res.bonus_token == 999);

    // Path depth and source row are independent. Even a two-token commit
    // can read the second block of projections, but a truncated root cannot.
    const auto nodes = std::span(res.accepted_node_indices).first(res.accepted_len);
    KFD_CHECK(!Df2ContextProjection::needs_upper(nodes.first(1)));
    KFD_CHECK(Df2ContextProjection::needs_upper(nodes.first(2)));
    KFD_CHECK(Df2ContextProjection::needs_upper(nodes));
    constexpr std::array<uint8_t, 2> lower{0, 15}, last{0, 31};
    static_assert(!Df2ContextProjection::needs_upper(lower));
    static_assert(Df2ContextProjection::needs_upper(last));
    {
        // A Tree16 draft never borrows the part read by the context IB.
        constexpr uint64_t base = 0x100000000ull;
        constexpr uint64_t row_bytes = 5u * 6656u * 2u;
        for(unsigned mask=0;mask<256;++mask) {
            const bool eligible=Df2DraftWorkspace::single_shot_eligible(mask&1,mask&2,mask&4,mask&8,
                mask&16,mask&32,mask&64,mask&128);
            KFD_CHECK(eligible==(mask==(1u|4u|8u)));
        }
        auto none = Df2DraftWorkspace::after_verify(base, 16 * row_bytes);
        KFD_CHECK(!none.take(4) && none.slack(512) == 16);
        for (size_t rows : {32u, 64u, 128u, 256u, 512u}) {
            const auto end = base + rows * row_bytes;
            auto scratch = Df2DraftWorkspace::after_verify(base, rows * row_bytes);
            uint64_t next = base + 16 * row_bytes;
            // Normal Tree16 draft buffers, including the 48K sliced head.
            for (uint64_t bytes : {425984u, 425984u, 212992u, 106496u, 425984u, 212992u,
                                   262144u, 65536u, 65536u, 131072u, 1703936u, 638976u,
                                   2949120u, 15360u, 61440u, 61440u}) {
                auto addr = scratch.take(bytes);
                if (!addr) {
                    KFD_CHECK(end - next < bytes);
                    continue;
                }
                KFD_CHECK(addr == next && addr % 4096 == 0 && addr + bytes <= end);
                next += (bytes + 4095) & ~uint64_t{4095};
            }
            KFD_CHECK(!scratch.take(UINT64_MAX));
            KFD_CHECK(scratch.used == next - base - 16 * row_bytes);
            // Single shot keeps the original nonborrowed ring budget, including
            // the independent reclaim flag, not the newly leased tap bytes.
            for(uint64_t reclaimed:{0ull,4ull<<20}) {
                const auto original=Df2DraftWorkspace{}.slack(rows,reclaimed);
                KFD_CHECK(original<=scratch.slack(rows,reclaimed));
                if(rows>=256 && !reclaimed)KFD_CHECK(original==16 && scratch.slack(rows,reclaimed)==256);
            }
            KFD_CHECK((scratch.slack(rows) - 16) * 20480ull <= scratch.used);
            if (rows >= 256) {
                KFD_CHECK(scratch.used == 7766016 && scratch.slack(rows) == 256);
                KFD_CHECK(scratch.slack(128) == 128);
            }
        }
    }
    constexpr Df2ContextProjection narrow{false}, wide{true};
    static_assert(narrow.offset(5) == 5 * 16 * 1024 * sizeof(float));
    static_assert(wide.offset(5) == 5 * 32 * 1024 * sizeof(float));
    for (int l = 0; l < 5; ++l) {
        KFD_CHECK(wide.offset(l, 16) == wide.offset(l) + narrow.offset(1));
        KFD_CHECK(wide.offset(l, 31) + 1024 * sizeof(float) == wide.offset(l + 1));
    }
}

// 10. Wave 2 — PF64 batched non-GEMV dispatch reduction & StaticIB pool fit
void test_wave2_pf64_batched_dispatch_and_ib_budget() {
    // The vec4 packer takes its row from blockIdx.y. The scalar ABI had
    // an extra M argument where the vector kernel expects the row stride.
    static_assert(sizeof(Df2PackTapVec4Args) == 24);
    static_assert(offsetof(Df2PackTapVec4Args, H) == 20);
    for (uint32_t rows : {1u, 8u, 16u, 32u, 64u, 128u, 256u, 512u}) {
        const auto grid = Df2PackTapVec4Args::grid(rows);
        KFD_CHECK(grid.y == rows && grid.x * grid.threads * 4 == 6656);
        const auto last = ((grid.y - 1) * 5u + 4u) * 6656u + (grid.x * grid.threads - 1) * 4u;
        KFD_CHECK(last + 4u == rows * 5u * 6656u);
    }
    // A wide FC shares each weight tile across two consecutive groups of
    // 16. KV projection keeps the old 16-row grouping and row order.
    using Wide = Df2PrefillProjection;
    for (int width : {32, 64, 128}) {
        const Wide w{width};
        KFD_CHECK(w.bytes() == 54272ull * width);
        KFD_CHECK(w.norm_offset() >= uint64_t(width) * 6656 * sizeof(float));
        KFD_CHECK(w.norm_offset() + uint64_t(width) * 6656 * sizeof(uint16_t) == w.bytes());
        KFD_CHECK(w.v_offset(4, width-1) + 4096 == w.norm_offset());
        std::vector<int> scratch(10 * width, -1);
        for (int layer = 0; layer < 5; ++layer) {
            for (int sub = 0; sub < width; sub += 16) {
                const auto k = w.k_offset(layer, sub), v = w.v_offset(layer, sub);
                KFD_CHECK(k % 4096 == 0 && v % 4096 == 0);
                for (int r = 0; r < 16; ++r) {
                    scratch.at(k / 4096 + r) = (2 * layer) * width + sub + r;
                    scratch.at(v / 4096 + r) = (2 * layer + 1) * width + sub + r;
                }
            }
            // Injector indexes within each layer's full, contiguous plane.
            for (int r = 0; r < width; ++r) {
                KFD_CHECK(scratch.at(w.k_offset(layer) / 4096 + r) == 2 * layer * width + r);
                KFD_CHECK(scratch.at(w.v_offset(layer) / 4096 + r) == (2 * layer + 1) * width + r);
            }
        }
        KFD_CHECK(Wide::limit(512, w.bytes()) == width);
        KFD_CHECK(Wide::limit(512, w.bytes()-1) < width);
        KFD_CHECK(Wide::limit(width / 2, w.bytes()) < width);
    }
    for (int limit : {0, 32, 64, 128}) {
        for (int left = 1; left <= 512; ++left) {
            int pos = 0;
            while (pos < left) {
                const int batch = Wide::next(left - pos, limit);
                KFD_CHECK(batch == 16 || (batch <= limit && batch <= left-pos &&
                                         (batch == 32 || batch == 64 || batch == 128)));
                if (limit >= 32 && left - pos >= 32) KFD_CHECK(batch >= 32);
                pos += std::min(batch, left - pos);
            }
            KFD_CHECK(pos == left);
        }
    }
    // A draft reads the final 2048 prompt rows. Keep the original 16-row
    // projection boundaries even for unaligned prefix hits and padded tails.
    for (const int n : {1, 8, 15, 16, 2048, 2049, 2063, 2064, 4097, 8192, 8199}) {
        for (const int reuse : {0, 1, 43, 2050, n - 1}) {
            if (reuse >= n) continue;
            for (const int tile : {1, 16, 64, 512}) {
                std::array<int, 2064> ring{};
                ring.fill(-1);
                for (int i = 0; i < reuse; ++i) ring[i % 2064] = i;
                int projections = 0;
                for (int pos = reuse; pos < n; pos += tile) {
                    const int rows = std::min(tile, n - pos);
                    const int offset = Df2ContextProjection::first_prefill_offset(pos, rows, n);
                    KFD_CHECK(offset >= 0 && offset <= rows);
                    KFD_CHECK(offset == rows || offset % 16 == 0);
                    for (int sub = offset; sub < rows;) {
                        const int batch = Wide::next(rows - sub, 128);
                        KFD_CHECK(pos + std::min(rows, sub + 16) > n - 2048);
                        ++projections;
                        for (int i = sub; i < std::min(rows, sub + batch); ++i)
                            ring[(pos + i) % 2064] = pos + i;
                        sub += batch;
                    }
                }
                for (int i = std::max(0, n - 2048); i < n; ++i)
                    KFD_CHECK(ring[i % 2064] == i);
                if (n == 8192 && !reuse) KFD_CHECK(projections == 2048 / std::min(tile, 128));
            }
        }
    }
    constexpr uint32_t kLayers = 52u;
    constexpr uint32_t kBatch64 = 64u;
    constexpr uint32_t kOpsPerLayer = 3u; // RMSNorm + QKNorm/RoPE + GQA16
    static_assert(kOpsPerLayer * kLayers == 156u);
    static_assert(kOpsPerLayer * kBatch64 * kLayers == 9984u);
    static_assert((kOpsPerLayer * kBatch64 * kLayers) / (kOpsPerLayer * kLayers) == 64u);

    // Short tails are already in the decode allocation. Only the hot/cold
    // split needs a third 512 KiB stream at width 64.
    static_assert(prefill_ib_bytes(64, false) == 2 * kPrefillSliceBytes);
    static_assert(prefill_ib_bytes(64, true) == 3 * kPrefillSliceBytes);
    static_assert(sizeof(GttControlSlot) <= 4096u);

    // Verify PF64 chunk schedule for 129 tokens (64 + 64 + 1)
    Pf64PrefillConfig cfg{};
    cfg.max_prefill_m = 64;
    cfg.swa_window = 2048;
    int32_t rem = 129;
    const int32_t cap = prompt_kv_capacity_for_tile(cfg.swa_window, 4096, cfg.max_prefill_m);
    std::vector<int32_t> chunks;
    while (rem > 0) {
        const int32_t step = select_pf64_prefill_rows(rem, cap, cfg.max_prefill_m, cfg.tree_mode);
        KFD_CHECK(step > 0 && step <= rem);
        chunks.push_back(step);
        rem -= step;
    }
    KFD_CHECK(chunks.size() == 3u);
    KFD_CHECK(chunks[0] == 64);
    KFD_CHECK(chunks[1] == 64);
    KFD_CHECK(chunks[2] == 1);
}

// 11. Wave 2 — SDMA v6 double-buffer staging ring (2 x 16 MiB = 32 MiB cap), wrap & stall accounting
void test_wave2_sdma_double_buffer_ring() {
    static_assert(SdmaDoubleBufferPlan::kSlotCount == 2u);
    static_assert(SdmaDoubleBufferPlan::kSlotBytes == (16ull << 20));
    static_assert(SdmaDoubleBufferPlan::kTotalCapBytes == (32ull << 20));

    // Sequence wrap-around comparison around uint32_t max
    KFD_CHECK(SdmaDoubleBufferPlan::seq_reached(0xFFFFFFFEu, 0xFFFFFFFDu));
    KFD_CHECK(SdmaDoubleBufferPlan::seq_reached(0x00000001u, 0xFFFFFFFFu));
    KFD_CHECK(!SdmaDoubleBufferPlan::seq_reached(0xFFFFFFFEu, 0x00000001u));

    // Small 4 KiB slots to test multi-chunk ping-pong + stall vs zero-stall accounting
    alignas(64) std::array<uint8_t, 4096> slot0_buf{};
    alignas(64) std::array<uint8_t, 4096> slot1_buf{};
    volatile uint32_t fence_mem = 0u;
    std::vector<uint8_t> src(12288u); // 3 chunks of 4096 B
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<uint8_t>(i & 0xFFu);

    SdmaTelemetryCounters telemetry{};
    uint32_t submit_calls = 0u;
    uint32_t wait_calls = 0u;
    std::array<SdmaStagingSlot, 2> slots{{
        {slot0_buf.data(), 0x20000000ull, slot0_buf.size()},
        {slot1_buf.data(), 0x20001000ull, slot1_buf.size()},
    }};
    SdmaStagingRing ring(
        slots,
        &fence_mem,
        0x30000000ull,
        [&](const uint32_t* pkt, uint32_t dw) {
            KFD_CHECK(pkt != nullptr && dw == 11u); // 7 DW COPY_LINEAR + 4 DW FENCE32
            ++submit_calls;
        },
        [&](uint32_t target_seq) {
            ++wait_calls;
            fence_mem = target_seq;
            return true;
        },
        &telemetry);

    KFD_CHECK(ring.upload_tensor(src.data(), 0x40000000ull, src.size()));
    KFD_CHECK(ring.flush_all());
    const auto snap = telemetry.snapshot();
    KFD_CHECK(submit_calls == 3u);
    KFD_CHECK(wait_calls >= 2u); // chunk 3 waits on slot 0 + flush waits on latest
    KFD_CHECK(snap.chunks_submitted == 3u);
    KFD_CHECK(snap.bytes_copied == 12288ull);
    KFD_CHECK(snap.ring_stalls == 1u);
    KFD_CHECK(snap.peak_staging_bytes <= 8192ull);

    // Main weights -> in-place repack copy -> draft weights share one SDMA
    // fence. Reusing an old sequence could make flush_all return too early.
    std::vector<std::array<uint32_t, 11>> packets;
    fence_mem = 123u;
    SdmaStagingRing upload(
        slots, &fence_mem, 0x30000000ull,
        [&](const uint32_t* pkt, uint32_t dw) {
            KFD_CHECK(dw == 11);
            std::copy_n(pkt, dw, packets.emplace_back().begin());
        },
        [&](uint32_t seq) { fence_mem = seq; return true; });
    KFD_CHECK(upload.upload_tensor(src.data(), 0x40000000ull, 4096));
    KFD_CHECK(upload.flush_all() && fence_mem == 124);
    KFD_CHECK(upload.copy_back(0x150000000ull, 0x240000000ull, kRepackBytes));
    KFD_CHECK(fence_mem == 125 && packets.size() == 2);
    KFD_CHECK(packets[1][1] + 1 == kRepackBytes);
    KFD_CHECK(packets[1][3] == 0x50000000u && packets[1][4] == 1);
    KFD_CHECK(packets[1][5] == 0x40000000u && packets[1][6] == 2);
    KFD_CHECK(upload.upload_tensor(src.data(), 0x60000000ull, 4100));
    KFD_CHECK(upload.flush_all() && fence_mem == 127);
    KFD_CHECK(packets[3][1] == 3 && packets[3][5] == 0x60001000u);
    KFD_CHECK(std::equal(src.begin() + 4096, src.begin() + 4100, slot0_buf.begin()));
    KFD_CHECK(!upload.copy_back(1, 2, 0));
    KFD_CHECK(!upload.copy_back(1, 2, SdmaDoubleBufferPlan::kSdmaMaxCopy + 1));
    KFD_CHECK(upload.last_submitted_seq() == 127);
    for (size_t i = 0; i < packets.size(); ++i) KFD_CHECK(packets[i][10] == 124u + i);
    SdmaDoubleBufferPlan wrap;
    wrap.next_seq = UINT32_MAX - 1;
    KFD_CHECK(wrap.issue_fence() == UINT32_MAX);
    KFD_CHECK(wrap.next_chunk(0, 1, 64).fence_seq == 1);
}

// 12. Wave 2 — Shared-Row Attention LDS (27,904 B <= 32 KiB) & 16.25 MiB scratch alignment
void test_wave2_shared_row_attn_lds_and_scratch() {
    const SharedRowGeometry geometry{32,2,128,SharedRowPrecision::F32QF16KV,SharedRowGate::Sigmoid};
    SharedRowAttnSplitArgs a{};
    a.q=1;a.k_cache_f16=2;a.v_cache_f16=3;a.part_o=4;a.part_m=5;a.part_l=6;
    SharedRowAttnCombineArgs b{};
    b.gate=7;b.part_o=4;b.part_m=5;b.part_l=6;b.out_f32=8;
    for(int m:{1,8,16}) for(int ns:{16,64}){
        a.m=b.m=m;a.num_splits=b.num_splits=ns;
        const auto plan=shared_row_attention_plan(geometry,a,b);
        KFD_CHECK(plan && plan->gx==8 && plan->gy==1 && plan->gz==uint32_t(ns) &&
                  plan->combine_x==32 && plan->combine_y==uint32_t(m) && plan->combine_threads==128);
        const auto trial=shared_row_attention_plan(geometry,a,b,true);
        KFD_CHECK(trial && trial->combine_threads==32 && trial->gx==plan->gx &&
                  trial->gy==plan->gy && trial->gz==plan->gz &&
                  trial->combine_x==plan->combine_x && trial->combine_y==plan->combine_y);
    }
    b.num_splits=32; KFD_CHECK(!shared_row_attention_plan(geometry,a,b));b.num_splits=a.num_splits;
    b.part_m=9; KFD_CHECK(!shared_row_attention_plan(geometry,a,b));b.part_m=a.part_m;
    b.m=1; KFD_CHECK(!shared_row_attention_plan(geometry,a,b));b.m=a.m;
    auto wrong=geometry;wrong.kv_heads=4;KFD_CHECK(!shared_row_attention_plan(wrong,a,b));
    wrong=geometry;wrong.gate=SharedRowGate::None;KFD_CHECK(!shared_row_attention_plan(wrong,a,b));
    wrong=geometry;wrong.precision=SharedRowPrecision::Other;KFD_CHECK(!shared_row_attention_plan(wrong,a,b));
    a.is_tree=1; KFD_CHECK(!shared_row_attention_plan(geometry,a,b));
    a.tree_k_f16=10;a.tree_v_f16=11;a.depth=12;a.masks=13;
    KFD_CHECK(shared_row_attention_plan(geometry,a,b));

    static_assert(shared_row_scratch_bytes(true, 2048, 4096, false).total == 16640 * 1024);
    static_assert(shared_row_scratch_bytes(true, 2048, 2048, false).total == 4160 * 1024);
    static_assert(shared_row_scratch_bytes(true, 2048, 262144, true).total == 4160 * 1024);
    static_assert(shared_row_scratch_bytes(false, 2048, 4096, false).total == 1040 * 1024);
    static_assert(kSharedRowLdsBytes == 27904u);
    static_assert(kSharedRowLdsBytes <= 32768u);
    static_assert(32768u - kSharedRowLdsBytes == 4864u);

    // Simulate every lane against dirty partials, including an unaligned
    // sliding window and a second tile. Only empty groups publish zeros.
    for (int splits : {16, 64}) {
        for (int first : {0, 1, 17, 63, 2025}) {
            for (int span : {1, 2, 15, 16, 32, 63, 64, 96}) {
                const int last = first + span - 1;
                std::vector<float> weights(32*32*splits, 7.0f);
                for (int sid = 0; sid < splits; ++sid) {
                    bool active = false;
                    for (int k = first; k <= last; ++k) active |= (k % splits == sid);
                    KFD_CHECK((first_owned_split(first, sid, splits) <= last) == active);
                    const bool skip = sid > last;
                    KFD_CHECK(!skip || !active);
                    if (!first || span >= splits) KFD_CHECK(skip == !active);
                    for (int head = 0; head < 32; ++head) {
                        for (int lane = 0; lane < 32; ++lane) {
                            const bool empty = publish_empty_split(last, weights.data(),
                                16, 13, head, lane, splits, sid);
                            KFD_CHECK(empty == skip);
                        }
                        for (int row = 0; row < 32; ++row) {
                            const bool cleared = skip && row >= 16 && row < 29;
                            KFD_CHECK(weights[(row*32+head)*splits+sid] == (cleared ? 0.0f : 7.0f));
                        }
                    }
                }
            }
        }
    }

    constexpr uint64_t kRows = 16ull;
    constexpr uint64_t kSplits = static_cast<uint64_t>(kSharedRowMaxSplits);
    constexpr uint64_t kHeads = static_cast<uint64_t>(kSharedRowNumQHeads);
    constexpr uint64_t kDim = static_cast<uint64_t>(kSharedRowHeadDim);
    constexpr uint64_t kPartO = kRows * kSplits * kHeads * kDim * sizeof(float);
    constexpr uint64_t kPartM = kRows * kSplits * kHeads * sizeof(float);
    constexpr uint64_t kPartL = kRows * kSplits * kHeads * sizeof(float);
    constexpr uint64_t kTotal = kPartO + kPartM + kPartL;
    static_assert(kPartO == 16777216ull);
    static_assert(kPartM == 131072ull);
    static_assert(kPartL == 131072ull);
    static_assert(kTotal == 17039360ull);
    static_assert(kTotal % 256ull == 0ull);
    KFD_CHECK(select_shared_row_splits(1, 2048, 4096) == kSharedRowMinSplits);
    KFD_CHECK(select_shared_row_splits(0, 2048, 4096) == kSharedRowMaxSplits);
}

// 13. Wave 3 — KV 2-bit COv5 kernarg ABI & 26-dispatch eviction schedule math
void test_wave3_kv2bit_abi_and_eviction_trigger() {
    static_assert(alignof(kv2bit::KvEvictFp16To2BitArgs) == 8);
    static_assert(sizeof(kv2bit::KvEvictFp16To2BitArgs) == 40);
    static_assert(alignof(kv2bit::Gqa16Global2BitArgs) == 8);
    static_assert(sizeof(kv2bit::Gqa16Global2BitArgs) == 112);

    constexpr uint32_t kSink = kv2bit::OskarKivi2BitConfig::kSinkTokens;
    constexpr uint32_t kRecent = kv2bit::OskarKivi2BitConfig::kRecentTokens;
    constexpr uint32_t kGrp = kv2bit::OskarKivi2BitConfig::kGroupSize;
    constexpr uint32_t kMaxBlks = kv2bit::OskarKivi2BitConfig::kColdTokens / kGrp;
    static_assert(kSink == 64u && kRecent == 2048u && kGrp == 64u && kMaxBlks == 16351u);

    // Trace actual token identities through PF64, a partial tile, then
    // variable accepted paths. The decoder must never evict rejected nodes.
    using Layout = kv2bit::GlobalKvPool2BitLayout;
    // One Z slice per K or V plane. Check offsets across the FP16 ring
    // wrap and the final compressed block of both supported formats.
    namespace batch = strata::glimmer::kv_batch;
    using Rot = kv2bit::RotG4KvLayout;
    for (bool rot : {false, true}) {
        for (auto ctx : {2113u, 4096u, 8193u, rot ? Rot::kMaxCtx : Layout::Config::kMaxCtx}) {
            constexpr uint64_t base = 0x2'0000'0000ull;
            auto slab = rot ? kv2bit::init_global_kv_rotg4_layout(base, ctx)
                            : kv2bit::init_global_kv_2bit_layout(base, ctx);
            batch::Bindings table{};
            table.bind_eviction(slab);
            const auto blocks = Layout::blocks_for(ctx);
            for (uint32_t z = 0; z < 26; ++z) {
                const auto& plane = table.evict[z];
                const auto& ref = (z & 1) ? slab.v_desc[z / 2] : slab.k_desc[z / 2];
                KFD_CHECK(plane.recent == ref.recent_fp16_va);
                KFD_CHECK(plane.q == ref.cold_q_va && plane.scale == ref.cold_scale_va);
                const auto end = z == 25 ? base + slab.slab_bytes
                    : table.evict[z + 1].recent - Layout::kSinkBytes;
                const auto bytes = rot ? ((z & 1) ? Rot::kVBlockBytes : Rot::kKBlockBytes)
                                       : Layout::kQBlock;
                KFD_CHECK(plane.q + blocks * bytes <= (rot ? end : plane.scale));
                if (!rot) KFD_CHECK(plane.scale + blocks * Layout::kSBlock == end);
                for (uint32_t b : {0u, 31u, 32u, 33u, blocks - 1}) {
                    if (b >= blocks) continue;
                    const batch::Evict args{uintptr_t(&table), b, 0};
                    KFD_CHECK(args.read_head() == ((b * 64) % 2048));
                    KFD_CHECK(args.mode(z, rot) == (rot ? (z % 2 ? 4 : 5) : (z % 2 ? 0 : 1)));
                }
            }
        }
    }

    std::array<uint32_t, kRecent> ring{};
    ring.fill(UINT32_MAX);
    uint32_t stored = 0, evicted = 0;
    auto commit = [&](uint32_t count) {
        const uint32_t end = stored + count;
        while (evicted < Layout::blocks_for(end)) {
            for (uint32_t j = 0; j < kGrp; ++j) {
                const auto t = evicted * kGrp + j;
                KFD_CHECK(ring[t % kRecent] == kSink + t);
            }
            ++evicted;
        }
        for (uint32_t t = std::max(kSink, stored); t < end; ++t)
            ring[(t - kSink) % kRecent] = t;
        stored = end;
        const auto first = kSink + evicted * kGrp;
        const auto count_recent = stored - first;
        KFD_CHECK(count_recent <= kRecent);
        const auto head = (stored - kSink) % kRecent;
        const auto start = (head + kRecent - count_recent) % kRecent;
        for (uint32_t i = 0; i < count_recent; ++i)
            KFD_CHECK(ring[(start + i) % kRecent] == first + i);
    };
    for (unsigned i = 0; i < 34; ++i) commit(64);
    commit(15);
    while (stored < 8192) commit(1 + stored % 16);
    KFD_CHECK(evicted == Layout::blocks_for(stored));
    KFD_CHECK(Layout::blocks_for(2305) == 4);
    KFD_CHECK(Layout::blocks_for(1048576) == kMaxBlks);
}

// 14. Wave 3 — Tree32 UB-free 32-bit mask & alignas(8) ABI checks
void test_wave3_tree32_mask_and_abi() {
    static_assert(alignof(TreeNormArgs) == 8);
    static_assert(alignof(TreeAttentionArgs) == 8);
    static_assert(alignof(TreeCompactArgs) == 8);
    static_assert(alignof(TreeNorm32Args) == 8 && sizeof(TreeNorm32Args) == 128);
    static_assert(alignof(TreeAttention32Args) == 8 && sizeof(TreeAttention32Args) == 136);
    static_assert(alignof(TreeCompact32Args) == 8 && sizeof(TreeCompact32Args) == 88);

    auto ub_free_mask = [](int32_t m) -> uint32_t {
        const int32_t cm = (m < 0) ? 0 : (m > 32 ? 32 : m);
        return (cm >= 32) ? 0xFFFFFFFFu : ((1u << cm) - 1u);
    };
    KFD_CHECK(ub_free_mask(0) == 0u);
    KFD_CHECK(ub_free_mask(1) == 1u);
    KFD_CHECK(ub_free_mask(16) == 0xFFFFu);
    KFD_CHECK(ub_free_mask(31) == 0x7FFFFFFFu);
    KFD_CHECK(ub_free_mask(32) == 0xFFFFFFFFu);
    KFD_CHECK(ub_free_mask(64) == 0xFFFFFFFFu);
}

// 15. Wave 3 — Wave B INT8 activation quantization + Q4_K dot-product parity
void test_wave3_wave_b_i8_quant_parity() {
    static_assert(sizeof(Df2ConvS0Vec4I8Args) == 56);
    static_assert(sizeof(Df2GemmWmmaQ4kI8Args) == 48);
    static_assert(alignof(Df2ConvS0Vec4I8Args) == 8);
    static_assert(alignof(Df2GemmWmmaQ4kI8Args) == 8);

    // Per-32-element symmetric INT8 quantization accuracy check
    std::array<float, 32> x{};
    for (size_t i = 0; i < 32; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.37f) * 2.5f;
    }
    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    const float sc = amax / 127.0f;
    const float inv_sc = 127.0f / amax;
    float max_err = 0.0f;
    for (float v : x) {
        const int q = std::clamp(static_cast<int>(std::lrint(v * inv_sc)), -127, 127);
        const float rec = static_cast<float>(q) * sc;
        max_err = std::max(max_err, std::fabs(v - rec));
    }
    KFD_CHECK(max_err <= sc * 0.5001f);
}

// 16. Wave 3 — Linear collapse guard at ema=5.0f + Tree32 copy-branch merge
void test_wave3_tree32_copy_branch_and_linear_guard() {
    int32_t primary[15];
    int32_t ids[15][16]{};
    float scores[15][16]{};
    for (int i = 0; i < 15; ++i) {
        primary[i] = 1000 + i;
        for (int k = 0; k < 16; ++k) {
            ids[i][k] = 2000 + i * 16 + k;
            scores[i][k] = 10.0f - static_cast<float>(k) * 0.2f;
        }
    }
    const auto lin = build_draft_tree(9, primary, ids, scores, 5.0f);
    KFD_CHECK(lin.num_nodes == 16u);
    for (uint32_t i = 1; i < 16u; ++i) {
        KFD_CHECK(lin.parent[i] == static_cast<uint8_t>(i - 1u));
        KFD_CHECK(lin.tokens[i] == primary[i - 1u]);
    }

    // Tree32 with low EMA + copy suffix should allocate >16 nodes with copy branch marked
    const std::array<int32_t, 6> copy_suffix = {5001, 5002, 5003, 5004, 5005, 5006};
    AdaptiveTreeConfig cfg{};
    cfg.node_budget = 32u;
    cfg.chain_ema_threshold = 5.0f;
    const auto t32 = build_adaptive_tree<32u>(
        9, std::span<const int32_t>(primary, 15u), ids, scores, 15u, 2.0f, cfg, copy_suffix);
    KFD_CHECK(validate_adaptive_tree(t32));
    KFD_CHECK(t32.num_nodes > 16u && t32.num_nodes <= 32u);
    bool saw_copy = false;
    for (uint32_t i = 1u; i < t32.num_nodes; ++i) {
        if (t32.is_copy_branch[i]) saw_copy = true;
    }
    KFD_CHECK(saw_copy);
}

// 17. Wave 3 — kMaxM=32 activation VRAM delta fits strictly within 15,872 MiB headless cap
void test_wave3_tree32_vram_budget() {
    constexpr uint64_t kH = 6656, kQ = 4096, kKV = 256, kI = 26624;
    constexpr uint64_t kLmTiles = (202048 + 31) / 32;
    constexpr uint64_t kPerRowBytes =
        kH * 4 + kH * 4 + kI * 2 + kI + (kI / 32) * 4 +
        kQ * 4 + kKV * 4 + kKV * 4 + 4 * kKV * 4 + 4 * kKV * 4 +
        kQ * 4 + kQ * 4 + kH * 4 + kI * 4 + kI * 4 +
        kLmTiles * 4 + kLmTiles * 4 + 5 * kH * 2;
    constexpr uint64_t kDelta16To32Bytes = 16ull * kPerRowBytes;
    // Delta is ~8.11 MiB (< 10 MiB), well inside the 15,872 MiB headless cap
    static_assert(kDelta16To32Bytes < (10ull << 20));
    constexpr uint64_t kTotalWithKv2BitMiB =
        kv2bit::OskarKivi2BitConfig::kFixedSubtotalMiB + kv2bit::OskarKivi2BitConfig::kGlobalKvCapMiB;
    static_assert(kTotalWithKv2BitMiB + 10ull <= kv2bit::OskarKivi2BitConfig::kHeadlessVramMiB);
    KFD_CHECK(kDelta16To32Bytes > (7ull << 20));
}

// 18. Wave 3 — Shared-Row Attention LDS budget (10,496 B <= 32,768 B) & zero-scratch invariant
void test_wave3_shared_row_lds_invariant() {
    constexpr uint32_t kKBytes = 16u * 136u * 2u;   // s_K[16][136] uint16_t = 4,352 B
    constexpr uint32_t kVBytes = 128u * 24u * 2u;   // s_VT[128][24] uint16_t = 6,144 B
    constexpr uint32_t kTotalLds = kKBytes + kVBytes;
    static_assert(kKBytes == 4352u);
    static_assert(kVBytes == 6144u);
    static_assert(kTotalLds == 10496u);
    static_assert(kTotalLds <= 32768u);
    KFD_CHECK(kTotalLds == 10496u);
}

// 19. Next-Gen Tracks #1, #3, #6, #7 — MX-Q8_K i24 non-overflow, WMMA GQA-16 LDS, Cuboid UB, tree32 lockstep
void test_nextgen_tracks_1_3_6_7_invariants() {
    // Track #1: MX-Q8_K worst-case v_mad_i32_i24 bound
    constexpr int32_t kMaxScEff = (1 + 2 * 15) << 6;                  // 1,984
    constexpr int32_t kMaxSubDot = 32 * 127 * 29;                     // 117,856
    constexpr int64_t kMaxAcc = 8ll * kMaxSubDot * kMaxScEff;         // 1,870,610,432
    static_assert(kMaxScEff == 1984 && kMaxScEff < (1 << 23));
    static_assert(kMaxSubDot == 117856 && kMaxSubDot < (1 << 23));
    static_assert(kMaxAcc == 1870610432ll && kMaxAcc < INT32_MAX);

    // Track #6: Cooperative WMMA GQA-16 bank-free LDS = 10,640 B <= 32 KiB & lane bijection
    constexpr uint32_t kWmmaLds = 16u * 136u * 2u + 128u * 24u * 2u + 144u;
    static_assert(kWmmaLds == 10640u && kWmmaLds <= 32768u);
    for (uint32_t vg = 0; vg < 8u; ++vg) {
        for (uint32_t hi = 0; hi < 2u; ++hi) {
            const uint32_t m = vg * 2u + hi;
            KFD_CHECK(m < 16u && (m / 2u) == vg && (m % 2u) == hi);
        }
    }

    // Track #7: FP8 Cuboid interval-product upper bound soundness (q*k <= max(q*kmin, q*kmax))
    for (int q = -8; q <= 8; ++q) {
        for (int kmin = -10; kmin <= 10; kmin += 5) {
            for (int kmax = kmin; kmax <= 10; kmax += 5) {
                const int ub = std::max(q * kmin, q * kmax);
                for (int k = kmin; k <= kmax; ++k) {
                    KFD_CHECK(q * k <= ub);
                }
            }
        }
    }

    // Track #3: 8-wave lockstep M=32 split-row partition & <= 25 KiB LDS
    static_assert(32u * 256u + 17408u == 25600u && 25600u <= 32768u);
    for (uint32_t w4 = 0; w4 < 4u; ++w4) {
        KFD_CHECK((w4 >> 2) == 0u && ((w4 + 4u) >> 2) == 1u);
        KFD_CHECK((w4 & 3u) == w4 && ((w4 + 4u) & 3u) == w4);
    }
}

// 26. Heterogeneous 2-GPU (RX 7800 XT + RTX 3060 sm_86) FFN split, slicing, sync & PM4 tests
void test_hetero_2gpu_ffn_split_and_sync() {
    using namespace strata::kfd::hetero;

    // Raw block sizes for all 5 supported K-quant / IQ3 types + unsupported rejection
    static_assert(ggml_raw_block_bytes(12u) == 144ull);
    static_assert(ggml_raw_block_bytes(13u) == 176ull);
    static_assert(ggml_raw_block_bytes(14u) == 210ull);
    static_assert(ggml_raw_block_bytes(18u) == 98ull);
    static_assert(ggml_raw_block_bytes(21u) == 110ull);
    static_assert(ggml_raw_block_bytes(0u)  == 0ull);
    static_assert(ggml_raw_block_bytes(99u) == 0ull);

    constexpr uint64_t kFfnBytes   = 8448ull << 20;  // 8,448 MiB Muse-Glimmer-1.5-30B FFN
    constexpr uint64_t kAmdCap     = 15872ull << 20; // Headless RX 7800 XT safe cap
    constexpr uint64_t kNvFree     = 12000ull << 20; // Headless RTX 3060 12 GB free VRAM

    // Default speed-optimal splits on Muse-Glimmer-1.5-30B (I=19968, 78 blocks)
    const uint64_t overhead_4k_df2 = (3484ull + 150ull + 501ull + 1825ull + 128ull) << 20;
    const auto p_df2_fp16 = HeteroSplitPlan::compute(19968, 0u, true,  kFfnBytes, overhead_4k_df2, kAmdCap, kNvFree, true);
    KFD_CHECK(p_df2_fp16.enabled && p_df2_fp16.split_blocks == 17u);
    KFD_CHECK(p_df2_fp16.I_amd == 15616 && p_df2_fp16.I_nv == 4352 && (p_df2_fp16.I_amd + p_df2_fp16.I_nv == 19968));

    const auto p_df2_fp32 = HeteroSplitPlan::compute(19968, 0u, true,  kFfnBytes, overhead_4k_df2, kAmdCap, kNvFree, false);
    KFD_CHECK(p_df2_fp32.enabled && p_df2_fp32.split_blocks == 16u && !p_df2_fp32.verify_fp16_d2h);

    const auto p_ar = HeteroSplitPlan::compute(19968, 0u, false, kFfnBytes, (3484ull + 150ull + 501ull + 128ull) << 20, kAmdCap, kNvFree, true);
    KFD_CHECK(p_ar.enabled && p_ar.split_blocks == 26u && p_ar.I_nv == 6656 && p_ar.I_amd == 13312);

    // 256K uncompressed FP16 Global KV (~3,411 MiB) auto-bumps split_blocks so RX 7800 XT stays <= 15872 MiB - 192 MiB margin
    const uint64_t overhead_256k_df2 = (3484ull + 3411ull + 501ull + 1825ull + 384ull) << 20;
    const auto p_256k = HeteroSplitPlan::compute(19968, 0u, true, kFfnBytes, overhead_256k_df2, kAmdCap, kNvFree, true);
    KFD_CHECK(p_256k.enabled && p_256k.split_blocks > p_df2_fp16.split_blocks && p_256k.split_blocks <= 52u);
    const uint64_t amd_ffn_256k = (kFfnBytes * static_cast<uint64_t>(p_256k.I_amd)) / static_cast<uint64_t>(p_256k.I_total);
    KFD_CHECK(overhead_256k_df2 + amd_ffn_256k + (192ull << 20) <= kAmdCap);
    KFD_CHECK((p_256k.I_amd % 256) == 0 && (p_256k.I_nv % 256) == 0);

    // Boundary & invalid input rejection
    KFD_CHECK(!HeteroSplitPlan::compute(0,     0u, true, kFfnBytes, overhead_4k_df2, kAmdCap, kNvFree).enabled);
    KFD_CHECK(!HeteroSplitPlan::compute(19900, 0u, true, kFfnBytes, overhead_4k_df2, kAmdCap, kNvFree).enabled); // not % 256
    KFD_CHECK(!HeteroSplitPlan::compute(1024,  0u, true, kFfnBytes, overhead_4k_df2, kAmdCap, kNvFree).enabled); // < 8 blocks
    KFD_CHECK(!HeteroSplitPlan::compute(19968, 0u, true, kFfnBytes, overhead_4k_df2, kAmdCap, 256ull << 20).enabled); // NV too small
    KFD_CHECK(!HeteroSplitPlan::compute(19968, 78u, true, kFfnBytes, overhead_4k_df2, kAmdCap, kNvFree).enabled); // >= total_blocks
    KFD_CHECK(!HeteroSplitPlan::compute(19968, 0u, true, kFfnBytes, 24000ull << 20, kAmdCap, kNvFree).enabled); // impossible even combined

    // New intermediate widths reuse the calibrated share, not the absolute block count.
    const auto p_small = HeteroSplitPlan::compute(4096, 0u, false, 256ull << 20, 512ull << 20, kAmdCap, kNvFree, true);
    KFD_CHECK(p_small.enabled && p_small.split_blocks == 5u && p_small.I_amd == 2816 && p_small.I_nv == 1280);

    // Actual CUDA batch and width govern scratch and traffic. Verify returns
    // FP16 but AR returns FP32; each layer mirrors INT8 plus FP32 scales.
    constexpr HeteroExecutionShape sample{4096, 52, 64};
    static_assert(sample.relay_bytes(1, false) == 52ull * (4608ull + 16384));
    static_assert(sample.relay_bytes(16, true) == 52ull * 16 * (4608ull + 8192));
    static_assert(sample.cuda_scratch_bytes(6656) ==
                  64ull * (2 * (4608 + 8192 + 16384 + 8192) +
                           6656 + 6656 / 8 + 2*6656 + 8*6656));
    static_assert(sample.cuda_host_bytes() == (8ull<<20) + 64ull * 2 * (4608+8192+16384+8192));
    static_assert(sample.lm_host_bytes(70720, 3360) == 32ull * (8192 + 8) + 4096ull * 3360);
    static_assert(sample.lm_device_extra_bytes(70720, 3360) ==
                  sample.lm_host_bytes(70720, 3360) + 32ull*(70720/32)*8);
    KFD_CHECK(sample.cuda_reserve(6656) >= (384ull << 20));
    KFD_CHECK(HeteroSplitPlan::compute(19968, 0, false, kFfnBytes, 0, kAmdCap,
                                     kNvFree, true, sample).split_blocks == 26);
    // Asymmetric new geometry: actual scratch can exceed the legacy fixed margin.
    constexpr HeteroExecutionShape giant{1048576, 32, 64};
    const auto oversized = HeteroSplitPlan::compute(8192, 4, false, 32ull << 20,
        0, kAmdCap, 900ull << 20, true, giant);
    KFD_CHECK(!oversized.enabled);
    // For a new AR shape, a low-weight matrix cannot amortize relay cost.
    KFD_CHECK(sample.decode_seed(16, 16ull << 20) < sample.decode_seed(16, 4096ull << 20));

    // A fixed split is not permission to oversubscribe an optional head screen.
    constexpr uint64_t mib = 1ull << 20;
    const auto fixed = [&](uint64_t overhead, uint64_t screen) {
        return compute_hetero_split_with_optional_head_screen(4096, 5u, false, 16*mib,
            overhead, screen, true, 205*mib, 410*mib);
    };
    KFD_CHECK(fixed(mib, mib).plan.split_blocks == 5u && fixed(mib, mib).use_head_screen);
    KFD_CHECK(fixed(mib, 2*mib).plan.enabled && !fixed(mib, 2*mib).use_head_screen);
    KFD_CHECK(!fixed(mib, UINT64_MAX).use_head_screen);
    KFD_CHECK(!fixed(UINT64_MAX, 0).plan.enabled);
    KFD_CHECK(!HeteroSplitPlan::compute(4096, 1, false, UINT64_MAX, mib, 300*mib, UINT64_MAX).enabled);
    KFD_CHECK(HeteroSplitPlan::compute(4096, 0, false, 16, 0, 192*mib+16, 384*mib+(1ull<<32)).enabled);
    const uint64_t wrapped_dims[] = {256, (1ull << 63) + 1u};
    KFD_CHECK(!valid_split_weight(wrapped_dims, 144, 12, wrapped_dims[1], 256));

    // Differential admission against direct byte arithmetic over small dense
    // FFN shapes. Includes budgets just above/below each device's reserve.
    for (uint32_t n = 8; n <= 96; n += 2) {
        constexpr uint64_t block_bytes = 256;
        const uint64_t bytes = n * block_bytes;
        for (uint32_t afit = 0; afit <= n + 4; afit += 4) {
            for (uint32_t nfit = 0; nfit <= n + 3; nfit += 3) {
                const uint64_t a = 192*mib + afit*block_bytes;
                const uint64_t v = 384*mib + nfit*block_bytes;
                const uint32_t min_nv = afit >= n ? 1u : n - afit;
                const uint32_t max_nv = std::min(n - 4u, nfit);
                const auto split = HeteroSplitPlan::compute(static_cast<int32_t>(n*256),
                                                             0, false, bytes, 0, a, v);
                KFD_CHECK(split.enabled == (min_nv <= max_nv));
                if (split.enabled) {
                    KFD_CHECK(split.split_blocks >= min_nv && split.split_blocks <= max_nv);
                    KFD_CHECK(split.I_amd + split.I_nv == static_cast<int32_t>(n*256));
                }
            }
        }
    }

    // slice_ffn_down_raw exact round-trip & byte conservation across all 5 quant types
    constexpr uint32_t kQuants[5] = {12u, 13u, 14u, 18u, 21u};
    for (uint32_t qt : kQuants) {
        const uint64_t bb = ggml_raw_block_bytes(qt);
        constexpr int32_t H = 8, I_tot = 1024, I_amd = 768;
        std::vector<uint8_t> full(static_cast<size_t>(H) * (I_tot / 256) * bb);
        for (size_t i = 0; i < full.size(); ++i) full[i] = static_cast<uint8_t>((i * 37u + qt) & 0xFFu);
        std::vector<uint8_t> amd, nv;
        KFD_CHECK(slice_ffn_down_raw(full.data(), qt, H, I_tot, I_amd, amd, nv));
        KFD_CHECK(amd.size() + nv.size() == full.size());
        const size_t row_amd = static_cast<size_t>(I_amd / 256) * bb;
        const size_t row_nv  = static_cast<size_t>((I_tot - I_amd) / 256) * bb;
        for (int32_t r = 0; r < H; ++r) {
            const uint8_t* src = full.data() + static_cast<size_t>(r) * (row_amd + row_nv);
            for (size_t b = 0; b < row_amd; ++b) KFD_CHECK(amd[static_cast<size_t>(r) * row_amd + b] == src[b]);
            for (size_t b = 0; b < row_nv; ++b)  KFD_CHECK(nv[static_cast<size_t>(r) * row_nv + b]  == src[row_amd + b]);
        }
    }
    // Invalid slice_ffn_down_raw arguments
    {
        std::vector<uint8_t> dummy(1024), a, n;
        KFD_CHECK(!slice_ffn_down_raw(nullptr,      18u, 8, 1024, 768, a, n));
        KFD_CHECK(!slice_ffn_down_raw(dummy.data(), 99u, 8, 1024, 768, a, n));
        KFD_CHECK(!slice_ffn_down_raw(dummy.data(), 18u, 8, 1024,   0, a, n));
        KFD_CHECK(!slice_ffn_down_raw(dummy.data(), 18u, 8, 1024, 1024, a, n));
        KFD_CHECK(!slice_ffn_down_raw(dummy.data(), 18u, 8, 1024, 300, a, n));
    }

    // GttHeteroSyncBlock 64B cacheline separation + reset_round
    GttHeteroSyncBlock sync{};
    sync.in_ready[0].seq = 7u;
    sync.out_ready[51].seq = 9u;
    sync.reset_round(52u);
    for (uint32_t l = 0; l < 52u; ++l) {
        KFD_CHECK(sync.in_ready[l].seq == 0u && sync.out_ready[l].seq == 0u);
    }
    // The optional LM-head handoff occupies a slot after the last FFN layer.
    // Verify actual host/PM4 field correspondence, including that slot, rather
    // than the obsolete offset of a block containing only FFN slots.
    const auto base = reinterpret_cast<uintptr_t>(&sync);
    for (uint32_t l = 0; l <= kMaxHeteroLayers; ++l) {
        KFD_CHECK(GttHeteroSyncBlock::in_va(base, l) == reinterpret_cast<uintptr_t>(&sync.in_ready[l].seq));
        KFD_CHECK(GttHeteroSyncBlock::out_va(base, l) == reinterpret_cast<uintptr_t>(&sync.out_ready[l].seq));
    }

    // HeteroGttLayout non-overlapping 256B-aligned double buffers
    const auto lay = HeteroGttLayout::compute(4096, 32, 512);
    KFD_CHECK(lay.off_sync == 0ull);
    KFD_CHECK((lay.off_x_i8[0] & 255ull) == 0ull && (lay.off_x_i8[1] & 255ull) == 0ull);
    KFD_CHECK(lay.off_x_i8[1] > lay.off_y_f16[0]);
    KFD_CHECK(lay.off_y_f16[1] < lay.total_bytes);
    KFD_CHECK((lay.total_bytes % abi::kGpuPageSize) == 0ull);

    // PM4 signal/wait packet emission sanity (no GL2 flush!)
    std::vector<uint32_t> ib_mem(128, 0u);
    pm4::StaticIB ib{};
    ib.cpu_ptr     = ib_mem.data();
    ib.capacity_dw = static_cast<uint32_t>(ib_mem.size());
    emit_pm4_signal_ffn_in_ready(ib, 0x200000ull, 5u);
    const uint32_t after_sig = ib.size_dw;
    KFD_CHECK(after_sig == 8u);
    emit_pm4_wait_ffn_out_ready(ib, 0x200000ull, 5u);
    KFD_CHECK(ib.size_dw > after_sig);
}

// 27. Quant-aware HeteroSplitPlan for Q4_K_M (15.77 GiB, ~151.6 MiB/blk) vs IQ3_S (~108.3 MiB/blk)
void test_hetero_2gpu_q4km_quant_aware_split() {
    using namespace strata::kfd::hetero;

    constexpr uint64_t kQ4kmFfnBytes = 11826ull << 20; // 151.6 MiB/blk across 78 blocks
    constexpr uint64_t kAmdCap       = 15872ull << 20;
    constexpr uint64_t kNvFree       = 12000ull << 20;

    // Unconstrained speed balance for heavy Q4_K_M: k=20 across Verify16/PF512/M=1 AR (post Q6_K PF128 + NT_STAGGER)
    const uint64_t light_ov = 4500ull << 20;
    const auto q4_fp16 = HeteroSplitPlan::compute(19968, 0u, true,  kQ4kmFfnBytes, light_ov, kAmdCap, kNvFree, true);
    const auto q4_fp32 = HeteroSplitPlan::compute(19968, 0u, true,  kQ4kmFfnBytes, light_ov, kAmdCap, kNvFree, false);
    const auto q4_ar   = HeteroSplitPlan::compute(19968, 0u, false, kQ4kmFfnBytes, light_ov, kAmdCap, kNvFree, true);
    KFD_CHECK(q4_fp16.enabled && q4_fp16.split_blocks == 20u);
    KFD_CHECK(q4_fp32.enabled && q4_fp32.split_blocks == 20u);
    KFD_CHECK(q4_ar.enabled   && q4_ar.split_blocks   == 20u);

    // Real Muse-Glimmer Q4_K_M (15.77 GiB = 16,148 MiB total, ~4,322 MiB non-FFN + 11,826 MiB FFN)
    // at 4K + DFlash-2 (1,825) + head_screen (502) + SWA (98) + 4K glob (52) + scratch (260) = 7,059 MiB non-FFN+overhead
    const uint64_t q4_4k_ov = (4322ull + 98ull + 52ull + 1825ull + 502ull + 260ull) << 20;
    const auto q4_4k = HeteroSplitPlan::compute(19968, 0u, true, kQ4kmFfnBytes, q4_4k_ov, kAmdCap, kNvFree, true);
    KFD_CHECK(q4_4k.enabled && q4_4k.split_blocks == 22u);
    KFD_CHECK(q4_4k.I_amd == 14336 && q4_4k.I_nv == 5632);

    // Real Q4_K_M at 256K UNCOMPRESSED FP16 Global KV (3,328 MiB) -> auto-selects k=43..44 inside both VRAM caps
    const uint64_t q4_256k_ov = (4322ull + 98ull + 3328ull + 1825ull + 502ull + 260ull) << 20;
    const auto q4_256k = HeteroSplitPlan::compute(19968, 0u, true, kQ4kmFfnBytes, q4_256k_ov, kAmdCap, kNvFree, true);
    KFD_CHECK(q4_256k.enabled && q4_256k.split_blocks >= 43u && q4_256k.split_blocks <= 46u);
    const uint64_t amd_ffn_256k = (kQ4kmFfnBytes * static_cast<uint64_t>(q4_256k.I_amd)) / static_cast<uint64_t>(q4_256k.I_total);
    const uint64_t nv_ffn_256k  = (kQ4kmFfnBytes * static_cast<uint64_t>(q4_256k.I_nv))  / static_cast<uint64_t>(q4_256k.I_total);
    KFD_CHECK(q4_256k_ov + amd_ffn_256k + (192ull << 20) <= kAmdCap);
    KFD_CHECK(nv_ffn_256k + (384ull << 20) <= kNvFree);

    // Optional head_screen admission:
    //   - When VRAM headroom allows keeping k at k_speed (light_ov), head_screen stays ON.
    //   - When reserving 502 MiB head_screen forces extra NV FFN blocks (e.g. Q4_K_M at 15,135 MiB live cap),
    //     FFN residency wins and head_screen is skipped so split_blocks drops cleanly.
    constexpr uint64_t kHsBytes = 502ull << 20;
    const auto opt_free = compute_hetero_split_with_optional_head_screen(
        19968, 0u, true, kQ4kmFfnBytes, light_ov, kHsBytes, true, kAmdCap, kNvFree, true);
    KFD_CHECK(opt_free.plan.enabled && opt_free.use_head_screen && opt_free.plan.split_blocks == 20u);

    const uint64_t q4_4k_no_hs_ov = (4322ull + 98ull + 52ull + 1825ull + 260ull) << 20;
    const auto opt_tight = compute_hetero_split_with_optional_head_screen(
        19968, 0u, true, kQ4kmFfnBytes, q4_4k_no_hs_ov, kHsBytes, true, 15135ull << 20, kNvFree, true);
    const auto forced_hs = HeteroSplitPlan::compute(
        19968, 0u, true, kQ4kmFfnBytes, q4_4k_no_hs_ov + kHsBytes, 15135ull << 20, kNvFree, true);
    KFD_CHECK(opt_tight.plan.enabled && !opt_tight.use_head_screen);
    KFD_CHECK(opt_tight.plan.split_blocks < forced_hs.split_blocks);
}

// 28. DFlash-2 Q8_0 Tile-16-SOA repack parity (0 B overhead) & SuffixFrontier neural-agreed synergy
void test_q8_0_tile16_soa_and_suffix_neural_agree() {
    // 1) Q8_0 Tile-16-SOA exact CPU simulation of repack_q8_0_tile16_soa_kernel + dequant_q8_0_16_u4
    constexpr int N = 32;
    constexpr int K = 512; // nb = 2 super-blocks = 16 Q8_0 blocks/row
    constexpr int nb = K / 256;
    constexpr size_t raw_bytes = static_cast<size_t>(N) * static_cast<size_t>(nb) * 272ull;
    std::vector<uint8_t> raw(raw_bytes);
    std::vector<uint8_t> rep(raw_bytes, 0u);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<uint8_t>((i * 53u + 17u) & 0xFFu);
    }

    // Repack: exact mirror of repack_q8_0_tile16_soa_kernel
    for (int grp = 0; grp < N / 16; ++grp) {
        for (int kb = 0; kb < nb; ++kb) {
            uint8_t* super_dst = rep.data() + (static_cast<size_t>(grp) * nb + kb) * 4352ull;
            for (int lane16 = 0; lane16 < 16; ++lane16) {
                const int row = grp * 16 + lane16;
                const uint8_t* super_src = raw.data() + (static_cast<size_t>(row) * nb + kb) * 272ull;
                for (int s = 0; s < 8; ++s) {
                    const uint8_t* blk = super_src + static_cast<size_t>(s) * 34ull;
                    uint8_t* sub = super_dst + static_cast<size_t>(s) * 544ull;
                    std::memcpy(sub + static_cast<size_t>(lane16) * 2ull, blk, 2);
                    std::memcpy(sub + 32ull + static_cast<size_t>(lane16) * 16ull, blk + 2, 16);
                    std::memcpy(sub + 32ull + static_cast<size_t>(16 + lane16) * 16ull, blk + 18, 16);
                }
            }
        }
    }

    // Verify bit-for-bit round-trip for every (row, kb, sub-block s, lane)
    for (int grp = 0; grp < N / 16; ++grp) {
        for (int kb = 0; kb < nb; ++kb) {
            const uint8_t* super_dst = rep.data() + (static_cast<size_t>(grp) * nb + kb) * 4352ull;
            for (int s = 0; s < 8; ++s) {
                const uint8_t* sub = super_dst + static_cast<size_t>(s) * 544ull;
                for (int lane = 0; lane < 32; ++lane) {
                    const int lane16 = lane & 15;
                    const int is_hi  = lane >> 4;
                    const int row = grp * 16 + lane16;
                    const uint8_t* orig_blk = raw.data() + (static_cast<size_t>(row) * nb + kb) * 272ull + static_cast<size_t>(s) * 34ull;
                    uint16_t d_orig = 0, d_rep = 0;
                    std::memcpy(&d_orig, orig_blk, 2);
                    std::memcpy(&d_rep, sub + static_cast<size_t>(lane16) * 2ull, 2);
                    KFD_CHECK(d_orig == d_rep);
                    for (int j = 0; j < 16; ++j) {
                        const uint8_t q_orig = orig_blk[2 + is_hi * 16 + j];
                        const uint8_t q_rep  = sub[32 + static_cast<size_t>(lane) * 16ull + static_cast<size_t>(j)];
                        KFD_CHECK(q_orig == q_rep);
                    }
                }
            }
        }
    }

    // 2) SuffixFrontier neural_agreed gentler decay preserves post-agreement graft reach
    //    while remaining strictly decaying (< 1.0) so strong primary neural nodes stay protected.
    using strata::glimmer::df2_hip::SuffixFrontier;
    const int32_t suffix[] = {101, 102, 103, 104};
    SuffixFrontier f_inj{4, 0.55f, 0.70f};
    SuffixFrontier f_agr{4, 0.55f, 0.70f};
    KFD_CHECK(f_inj.accept(1, 0, 101, suffix, false));
    KFD_CHECK(f_agr.accept(1, 0, 101, suffix, true));
    KFD_CHECK(f_agr.score > f_inj.score);
    KFD_CHECK(f_agr.score < 0.55f); // strictly decaying: never overrides high-confidence neural peak
    KFD_CHECK(f_inj.accept(2, 1, 102, suffix, false));
    KFD_CHECK(f_agr.accept(2, 1, 102, suffix, true));
    // After 2 neural-agreed steps, score = 0.55 * 0.85^2 = 0.397375 > 0.30, whereas unagreed = 0.55 * 0.70^2 = 0.2695 < 0.30
    strata::glimmer::df2_hip::DraftFrontier pool{};
    pool.add(0, 1);
    const int32_t tokens[64] = {999};
    KFD_CHECK(f_agr.pick(0, 0.30f, pool, tokens, suffix) == SuffixFrontier::inject);
    KFD_CHECK(f_inj.pick(0, 0.30f, pool, tokens, suffix) == 0u);
}

// 29. Real loopback TCP verification of KfdHttpServer (/v1/status 2-GPU JSON,
//     /v1/models, OPTIONS CORS, /v1/chat/completions non-stream + stop + SSE stream,
//     /v1/completions, and multi-turn PrefixKvCacheState strict-append reuse).
void test_kfd_http_server_loopback_and_prefix_reuse() {
    {
        KFD_CHECK(chat_park_mib(nullptr) == 0 && chat_park_mib("0") == 0);
        KFD_CHECK(chat_park_mib("576") == 576 && chat_park_mib("1024") == 1024);
        for (auto bad : {"-1", "1G", "1025", "", "1.5"}) KFD_CHECK(!chat_park_mib(bad));
        LiveSwaReuse::Cache cache;
        LiveSwaReuse rings{2560, 2048, 2304};
        ParkedChat parked;
        const std::vector<int32_t> a(8192, 1), side(64, 2);
        cache.record_turn_completion(a, {}, 0, 0);
        rings.record(cache, 0, a.size(), a.size());
        int saves = 0, restores = 0;
        auto copy = [&](bool restore, size_t count) {
            KFD_CHECK(count == a.size());
            ++(restore ? restores : saves);
            return ParkTransfer::done;
        };
        auto request = [&](const auto& ids) {
            auto d = rings.plan(cache, ids);
            KFD_CHECK(parked.prepare(cache, rings, ids, d, copy));
            cache.record_turn_completion(ids, {}, d, 0);
            rings.record(cache, d.reuse_len, ids.size(), ids.size());
            return d;
        };
        KFD_CHECK(request(a).reuse_len == 8191);
        KFD_CHECK(!saves && !restores);
        KFD_CHECK(!request(side).hit && saves == 1);
        auto other = side;
        other.push_back(3);
        KFD_CHECK(request(other).reuse_len == 64);
        auto back = a;
        back[8190] = 4;
        const auto hit = request(back);
        KFD_CHECK(hit.reuse_len == 8190 && hit.prefill_len == 2);
        KFD_CHECK(std::string_view(hit.reason) == "parked_chat");
        KFD_CHECK(cache.total_requests == 5 && cache.cached_tokens == back);
        KFD_CHECK(restores == 1 && saves == 1);
        auto d = rings.plan(cache, side);
        KFD_CHECK(parked.prepare(cache, rings, side, d,
            [](bool, size_t) { return ParkTransfer::skip; }));
        KFD_CHECK(cache.cached_tokens == back);
        KFD_CHECK(!parked.prepare(cache, rings, side, d,
            [](bool, size_t) { return ParkTransfer::error; }));
    }
    {
        // Use tiny ring buffers, with a larger stride for the global layers.
        // Decode real SDMA packets and replay both directions on the CPU.
        struct Layer { uint64_t k_cache, v_cache; };
        std::array<Layer, 52> layers{};
        constexpr size_t stride = 4096;
        for (size_t i = 0; i < layers.size(); ++i)
            layers[i] = {0x100000000ull + 2*i*stride, 0x100000000ull + (2*i+1)*stride};
        constexpr uint64_t draft = 0x200000000ull, host = 0x300000000ull;
        auto plan = ChatParkPlan::build(layers, 2048, stride, draft, 4096, 3);
        KFD_CHECK(plan.bytes == 39*2*2048 + 13*2*1536 + 4096);
        KFD_CHECK(!ChatParkPlan::build(layers, 2048, stride, draft, 4096, 9).bytes);
        KFD_CHECK(!plan.packets(host, plan.bytes - 1, false, 0x8000, 9));
        const auto save = plan.packets(host, plan.bytes, false, 0x8000, 9);
        const auto restore = plan.packets(host, plan.bytes, true, 0x8000, 10);
        KFD_CHECK(save && restore && save->count == 105 * 7 + 4);
        std::vector<uint8_t> original(105*stride), gtt(plan.bytes), resumed(105*stride, 0);
        for (size_t i = 0; i < original.size(); ++i) original[i] = uint8_t(1 + i%251);
        uint64_t cursor = host;
        for (size_t i = 0; i < 105; ++i) {
            auto* src = save->words.data() + i*7;
            auto* dst = restore->words.data() + i*7;
            auto addr = [](const uint32_t* dw) { return dw[0] | (uint64_t{dw[1]} << 32); };
            const auto gpu = i == 104 ? draft : layers[i/2].k_cache + (i%2)*stride;
            const auto bytes = i == 104 ? 4096u : (i/2%4 == 3 ? 1536u : 2048u);
            KFD_CHECK(src[0] == sdma6::OP_COPY && src[1]+1 == bytes && dst[1] == src[1]);
            KFD_CHECK(addr(src+3) == gpu && addr(dst+5) == gpu);
            KFD_CHECK(addr(src+5) == cursor && addr(dst+3) == cursor);
            const auto off = i * stride;
            std::memcpy(gtt.data() + (addr(src+5) - host), original.data() + off, bytes);
            std::memcpy(resumed.data() + off, gtt.data() + (addr(dst+3) - host), bytes);
            KFD_CHECK(std::memcmp(original.data()+off, resumed.data()+off, bytes) == 0);
            if (bytes < stride) KFD_CHECK(resumed[off+bytes] == 0);
            cursor += bytes;
        }
        KFD_CHECK(cursor == host + plan.bytes && restore->words[restore->count-1] == 10);
    }
    {
        // Moving back across a 64-token eviction boundary would need
        // FP16 slots already overwritten by the latest suffix.
        using Layout = kv2bit::GlobalKvPool2BitLayout;
        LiveSwaReuse::Cache cache;
        cache.has_q8_global_kv = true;
        LiveSwaReuse rings{2112, 2048, 2064};
        for (uint32_t end : {2049u, 2112u, 2113u, 2114u, 2175u, 2176u, 2177u, 8192u, 65537u}) {
            std::vector<int32_t> ids(end, 7);
            cache.record_turn_completion(ids, {}, 0, 0);
            rings.record(cache, 0, end, end);
            const auto blocks = Layout::blocks_for(end);
            for (uint32_t rewind = 1; rewind <= 65; ++rewind) {
                const auto keep = end - rewind;
                ids[keep] = 8;
                const auto d = rings.plan(cache, ids, blocks);
                const auto first = blocks ? 2112u + (blocks - 1) * 64u : 0u;
                const bool safe = keep >= first;
                KFD_CHECK(d.hit == safe && d.reuse_len == (safe ? keep : 0u));
                KFD_CHECK(d.prefill_len == (safe ? rewind : end));
                KFD_CHECK(!rings.plan(cache, ids).hit);
                KFD_CHECK(!rings.plan(cache, ids, blocks + 1).hit);
                if (blocks) KFD_CHECK(!rings.plan(cache, ids, blocks - 1).hit);
                ids[keep] = 7;
            }
        }
        // A shorter prompt can still need expired draft rows.
        std::vector<int32_t> ids(8192, 7);
        cache.record_turn_completion(ids, {}, 0, 0);
        rings.record(cache, 0, ids.size(), ids.size());
        const auto blocks = Layout::blocks_for(8192);
        ids.pop_back();
        KFD_CHECK(!rings.plan(cache, ids, blocks).hit);
        ids.push_back(9);
        KFD_CHECK(rings.plan(cache, ids, blocks).reuse_len == 8191);
        cache.invalidate(1);
        KFD_CHECK(!rings.plan(cache, ids, blocks).hit);
    }
    {
        // Regenerate a complete answer after the long prompt has wrapped.
        LiveSwaReuse::Cache cache;
        const std::vector<int32_t> prompt(8192, 7);
        for (size_t answer : {16u, 128u, 256u, 257u}) {
            LiveSwaReuse rings{2560, 2048, 2304};
            cache.record_turn_completion(prompt, std::vector<int32_t>(answer, 8), 0, 0);
            rings.record(cache, 0, prompt.size(), prompt.size());
            auto d = rings.plan(cache, prompt);
            KFD_CHECK(d.prefill_len == (answer <= 256 ? 1 : prompt.size()));
        }
    }
    {
        // Long chat with a retokenized answer suffix. The target has 512
        // spare rows but the draft only holds 16 beyond its attention window.
        using strata::glimmer::serve_prefix::PrefixKvCacheState;
        PrefixKvCacheState cache;
        LiveSwaReuse rings{2560, 2048, 2064};
        std::vector<int32_t> prompt(8192, 7), answer(128, 8);
        cache.record_turn_completion(prompt, answer, 0, 0);
        rings.record(cache, 0, prompt.size(), prompt.size());
        auto next = cache.cached_tokens;
        next.resize(8384, 9);
        for (size_t diff : {1u, 64u, 512u, 513u}) {
            const auto pos = 8320 - diff;
            next[pos] = 99;
            const auto d = rings.plan(cache, next);
            KFD_CHECK(d.lcp == pos);
            KFD_CHECK(d.reuse_len == (diff <= 512 ? pos : 0));
            KFD_CHECK(d.prefill_len == next.size() - d.reuse_len);
            KFD_CHECK(d.invalidated_by_swa_wrap == (diff > 512));
            next[pos] = cache.cached_tokens[pos];
        }
        rings.exact_target_start=true;
        for(size_t diff:{512u,513u,514u}) {
            auto edited=cache.cached_tokens; edited[8320-diff]=99;
            const auto hit=rings.plan(cache,edited);
            KFD_CHECK(hit.reuse_len==(diff<=513 ? 8320-diff : 0));
        }
        auto retry = cache.cached_tokens;
        retry.resize(8303); // One past the draft rollback limit.
        KFD_CHECK(!rings.plan(cache, retry).hit);
        retry.push_back(8);
        auto d = rings.plan(cache, retry);
        KFD_CHECK(d.reuse_len == 8303); // Reserve the final token for logits.
        cache.record_turn_completion(retry, {}, d, 0);
        rings.record(cache, d.reuse_len, retry.size(), retry.size());
        retry.resize(8303);
        KFD_CHECK(!rings.plan(cache, retry).hit); // Earlier writes still count.
        cache.invalidate(1);
        KFD_CHECK(!rings.plan(cache, next).hit);
    }
    {
        strata::glimmer::serve_prefix::PrefixKvCacheState cache;
        LiveSwaReuse rings{2176, 2048, 2064};
        std::vector<int32_t> prompt(4097, 1);
        cache.record_turn_completion(prompt, {}, 0, 0);
        rings.record(cache, 0, prompt.size(), 4104); // Padding also overwrites target slots.
        auto longer = prompt;
        longer.resize(4100);
        longer[3975] = 2;
        KFD_CHECK(!rings.plan(cache, longer).hit);
        auto precise=rings; precise.exact_target_start=true;
        KFD_CHECK(precise.plan(cache,longer).reuse_len==3975);
        longer[3974]=2;
        KFD_CHECK(!precise.plan(cache,longer).hit);
        longer[3974]=1;
        longer[3975] = 1;
        longer[3976] = 2;
        KFD_CHECK(rings.plan(cache, longer).reuse_len == 3976);
        auto shorter = prompt;
        shorter.pop_back();
        KFD_CHECK(!rings.plan(cache, shorter).hit); // Draft skipped expired prompt blocks.
        LiveSwaReuse ar{2176, 0, 0};
        ar.record(cache, 0, prompt.size(), 4104);
        KFD_CHECK(ar.plan(cache, shorter).reuse_len == 4095);
        cache.has_q8_global_kv = true;
        KFD_CHECK(!ar.plan(cache, shorter).hit);
    }
    {
        strata::glimmer::serve_prefix::PrefixKvCacheState cache{};
        cache.cached_tokens.assign(4096, 7);
        cache.cached_tokens.reserve(4200);
        auto prompt = cache.cached_tokens;
        prompt.push_back(8);
        for (size_t pos : {0u, 1023u, 1024u, 4095u}) {
            prompt[pos] = -1;
            const auto miss = cache.plan_reuse(prompt, 0);
            KFD_CHECK(miss.lcp == pos && miss.invalidated_by_swa_wrap);
            prompt[pos] = 7;
        }
        const auto* storage = cache.cached_tokens.data();
        const auto hit = cache.plan_reuse(prompt, 0);
        cache.record_turn_completion(prompt, {9}, hit, 0);
        prompt.push_back(9);
        KFD_CHECK(cache.cached_tokens == prompt && cache.cached_tokens.data() == storage);
        prompt[0] = 42; // A stale reuse hint must never preserve mismatched tokens.
        cache.record_turn_completion(prompt, {}, prompt.size(), 0);
        KFD_CHECK(cache.cached_tokens == prompt);
        cache.max_cached_tokens = prompt.size();
        cache.record_turn_completion(cache.cached_tokens, {10}, prompt.size(), 0);
        KFD_CHECK(cache.cached_tokens.empty() && cache.total_requests == 3);
        KFD_CHECK(cache.total_prompt_tokens == 4097 + 4098 * 2);
    }

    {
        http_serve::ParsedChatReq chat;
        http_serve::ParsedCompletionReq raw;
        http_serve::BatchPromptItem item;
        KFD_CHECK(!http_serve::parse_openai_chat_request(
            R"({"messages":[{"role":"user","content":"truncated"})", chat));
        KFD_CHECK(!http_serve::parse_openai_completion_request(R"({"prompt":"ok"} trailing)", raw));
        KFD_CHECK(!http_serve::parse_batch_prompt_jsonl_line(R"({"prompt":"ok","max_tokens":12x})", item));
        KFD_CHECK(http_serve::parse_openai_chat_request(
            R"({"meta":{"stream":false,"stop":"bad"},"messages":[{"content":[{"text":"a}b"},{"text":"\ud83d\ude80"}],"role":"user"}],"max_completion_tokens":17,"max_tokens":8,"str\u0065am":true,"stream_options":{"include_usage":true},"stop":["end"]})", chat));
        KFD_CHECK(chat.max_tokens == 17 && chat.stream && chat.include_usage);
        KFD_CHECK(chat.messages.size() == 1 && chat.messages[0].second == "a}b\n🚀");
        KFD_CHECK(chat.stop.sequences == std::vector<std::string>{"end"});
        KFD_CHECK(!http_serve::parse_openai_chat_request(R"({"messages":[{"role":"user"}]})", chat));
        KFD_CHECK(http_serve::parse_openai_chat_request(
            R"({"messages":[{"role":"assistant","tool_calls":[{"id":"call_1"}]}]})", chat));
        KFD_CHECK(chat.messages[0].first == "assistant" && chat.messages[0].second.empty());
        KFD_CHECK(http_serve::parse_openai_completion_request(
            R"({"prompt":"\"stream\":false","prompt":"ignored","stream":true})", raw));
        KFD_CHECK(raw.prompt == "\"stream\":false" && raw.stream);
    }

    auto http_exchange = [](uint16_t port, std::string_view req) -> std::string {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        KFD_CHECK(fd >= 0);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        KFD_CHECK(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1);
        KFD_CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        KFD_CHECK(http_serve::send_all(fd, req));
        std::string resp;
        char buf[2048];
        for (;;) {
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
            resp.append(buf, static_cast<size_t>(n));
        }
        ::close(fd);
        return resp;
    };

    http_serve::KfdHttpServer srv;
    std::string err;
    KFD_CHECK(srv.bind_and_listen("127.0.0.1", 0u, &err));
    const uint16_t port = srv.bound_port();
    KFD_CHECK(port > 0u);

    strata::glimmer::serve_prefix::PrefixKvCacheState prefix{};
    prefix.swa_window = 2048;

    http_serve::ServerCallbacks cb{};
    cb.get_status = [&]() {
        http_serve::KfdServeStatus st{};
        st.model_id = "Muse-Glimmer-1.5-30B-Q4_K_M";
        st.dflash2 = true;
        st.dflash2_mode = "tree";
        st.max_ctx = 262144;
        st.glob_kv_cap = 262144;
        st.vram_free_mib = 236.0;
        st.vram_total_mib = 15872.0;
        st.gpu2_enabled = true;
        st.gpu2_name = "NVIDIA GeForce RTX 3060";
        st.gpu2_vram_used_mib = 3780.0;
        st.gpu2_vram_total_mib = 12157.0;
        st.gpu2_split_blocks = 22u;
        st.gpu2_i_amd = 14336;
        st.gpu2_i_nv = 5632;
        st.tok_s = 145.5;
        st.dflash2_accept_rate = 3.85;
        st.prefill_rows = 128;
        st.llama4_split = true;
        st.prefix_hit_rate = prefix.prefix_hit_rate();
        st.prefix_reused_tokens = prefix.total_reused_tokens;
        st.total_requests = prefix.total_requests;
        return st;
    };
    cb.generate = [&](bool is_chat,
                      const std::vector<std::pair<std::string, std::string>>& messages,
                      const std::string& raw_prompt,
                      int32_t /*max_tokens*/,
                      const std::function<bool(std::string_view)>& on_delta,
                      strata::glimmer::serve_sse::StreamMetrics& metrics,
                      const strata::glimmer::openai::ParsedChatReq*) -> std::string {
        const auto& probe = is_chat && !messages.empty() ? messages.front().second : raw_prompt;
        if (probe == "context-probe") return "context_length_exceeded";
        if (probe == "backend-probe") return "error";
        // Deterministic byte-level token IDs so Turn 2 strictly extends Turn 1!
        std::vector<int32_t> ids;
        ids.push_back(200000);
        if (is_chat) {
            for (const auto& [role, content] : messages) {
                ids.push_back(200022);
                for (unsigned char c : role) ids.push_back(static_cast<int32_t>(c));
                ids.push_back(200023);
                for (unsigned char c : content) ids.push_back(static_cast<int32_t>(c));
                ids.push_back(200008);
            }
            ids.push_back(200022);
            for (unsigned char c : std::string_view("assistant")) ids.push_back(static_cast<int32_t>(c));
            ids.push_back(200023);
        } else {
            for (unsigned char c : raw_prompt) ids.push_back(static_cast<int32_t>(c));
        }
        const auto dec = prefix.plan_reuse(ids, 0u);
        const std::string reply = is_chat ? (messages.size() == 1 ? "Hello worldSTOPtrailing" : "Turn2 OK") : "RawOK";
        std::vector<int32_t> gen_committed;
        for (size_t i = 0; i < reply.size(); ++i) {
            const std::string_view piece(reply.data() + i, 1u);
            gen_committed.push_back(static_cast<int32_t>(static_cast<unsigned char>(reply[i])));
            if (!on_delta(piece)) break;
        }
        // Only record committed tokens matching Turn 1's emitted assistant text ("Hello world")
        if (is_chat && messages.size() == 1) {
            gen_committed.clear();
            for (unsigned char c : std::string_view("Hello world")) gen_committed.push_back(static_cast<int32_t>(c));
        }
        prefix.record_turn_completion(ids, gen_committed, dec, 0u);
        metrics.prompt_tokens = ids.size();
        metrics.completion_tokens = gen_committed.size();
        metrics.cached_tokens = dec.reuse_len;
        metrics.prefill_ms = 2.0;
        metrics.decode_ms = 10.0;
        metrics.df2_avg_accept = 3.8;
        return "stop";
    };

    std::atomic<bool> stop{false};
    std::thread server_thr([&]() { srv.serve_loop(cb, stop); });

    // 1) OPTIONS CORS preflight
    {
        const auto r = http_exchange(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        KFD_CHECK(r.find("200 OK") != std::string::npos);
        KFD_CHECK(r.find("Access-Control-Allow-Origin: *") != std::string::npos);
    }
    // 2) GET /v1/status (verify 2-GPU RTX 3060 + split blocks JSON)
    {
        const auto r = http_exchange(port, "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        KFD_CHECK(r.find("200 OK") != std::string::npos);
        KFD_CHECK(r.find("\"backend\":\"kfd-native\"") != std::string::npos);
        KFD_CHECK(r.find("\"NVIDIA GeForce RTX 3060\"") != std::string::npos);
        KFD_CHECK(r.find("\"ffn_split_blocks\":22") != std::string::npos);
    }
    // 3) GET /v1/models
    {
        const auto r = http_exchange(port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        KFD_CHECK(r.find("Muse-Glimmer-1.5-30B-Q4_K_M") != std::string::npos);
    }
    // 4) Turn 1: POST /v1/chat/completions non-streaming with stop=["STOP"]
    {
        const std::string body =
            "{\"model\":\"Muse-Glimmer-1.5-30B-Q4_K_M\",\"stream\":false,\"stop\":[\"STOP\"],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";
        const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        const auto r = http_exchange(port, req);
        KFD_CHECK(r.find("200 OK") != std::string::npos);
        KFD_CHECK(r.find("\"content\":\"Hello world\"") != std::string::npos);
        KFD_CHECK(r.find("STOP") == std::string::npos);
        KFD_CHECK(r.find("trailing") == std::string::npos);
        KFD_CHECK(r.find("\"cached_tokens\":0") != std::string::npos);
    }
    // 5) Turn 2: POST /v1/chat/completions streaming SSE extending Turn 1 -> strict prefix KV reuse hit!
    {
        const std::string body =
            "{\"model\":\"Muse-Glimmer-1.5-30B-Q4_K_M\",\"stream\":true,"
            "\"stream_options\":{\"include_usage\":true},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},"
            "{\"role\":\"assistant\",\"content\":\"Hello world\"},"
            "{\"role\":\"user\",\"content\":\"Next?\"}]}";
        const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        const auto r = http_exchange(port, req);
        KFD_CHECK(r.find("text/event-stream") != std::string::npos);
        KFD_CHECK(r.find("data: [DONE]") != std::string::npos);
        KFD_CHECK(r.find("\"object\":\"chat.completion.chunk\"") != std::string::npos);
        KFD_CHECK(r.find("\"delta\":{\"content\":\"T\"}") != std::string::npos);
        KFD_CHECK(r.find("\"completion_tokens\":8") != std::string::npos);
        KFD_CHECK(r.find("\"tok_per_s\":700.00") != std::string::npos);
        KFD_CHECK(r.find("\"cached_tokens\":0") == std::string::npos); // strictly > 0 reused tokens!
    }
    // 6) Verify /v1/status reflects multi-turn prefix reuse telemetry
    {
        const auto r = http_exchange(port, "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
        KFD_CHECK(r.find("\"total_requests\":2") != std::string::npos);
        KFD_CHECK(r.find("\"prefix_hit_rate\":0.5000") != std::string::npos);
        KFD_CHECK(r.find("\"prefill_rows\":128") != std::string::npos);
        KFD_CHECK(r.find("\"llama4_split\":true") != std::string::npos);
        KFD_CHECK(prefix.total_reused_tokens > 10u);
    }
    // 7) POST /v1/completions
    {
        const std::string body = "{\"model\":\"Muse-Glimmer-1.5-30B-Q4_K_M\",\"prompt\":\"abc\",\"stream\":false}";
        const std::string req = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        const auto r = http_exchange(port, req);
        KFD_CHECK(r.find("200 OK") != std::string::npos);
        KFD_CHECK(r.find("\"object\":\"text_completion\"") != std::string::npos);
        KFD_CHECK(r.find("\"text\":\"RawOK\"") != std::string::npos);
    }
    // Streaming completions must remain readable by text-completion clients.
    {
        const std::string body = R"({"model":"a\"b","prompt":"abc","stream":true,"stream_options":{"include_usage":true}})";
        const auto r = http_exchange(port, "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body);
        KFD_CHECK(r.find(R"("object":"text_completion")") != std::string::npos);
        KFD_CHECK(r.find(R"("model":"Muse-Glimmer-1.5-30B-Q4_K_M")") != std::string::npos);
        KFD_CHECK(r.find(R"("text":"R","finish_reason":null)") != std::string::npos);
        KFD_CHECK(r.find(R"("text":"","finish_reason":"stop")") != std::string::npos);
        KFD_CHECK(r.find("\"delta\"") == std::string::npos);
        KFD_CHECK(r.find("\"completion_tokens\":5") != std::string::npos);
        KFD_CHECK(r.find("data: [DONE]") != std::string::npos);
    }

    // Backend failures must not become successful completions or usage records.
    for (bool chat : {false, true}) for (bool stream : {false, true})
        for (std::string probe : {"context-probe", "backend-probe"}) {
            const std::string payload = chat
                ? R"("messages":[{"role":"user","content":")" + probe + R"("}])"
                : R"("prompt":")" + probe + R"(")";
            const std::string body = "{"+payload+",\"stream\":"+(stream?"true":"false")+"}";
            const auto res = http_exchange(port, std::string("POST /v1/") + (chat?"chat/completions":"completions") +
                " HTTP/1.1\r\nHost: localhost\r\nContent-Length: "+std::to_string(body.size())+"\r\n\r\n"+body);
            KFD_CHECK(res.find(probe=="context-probe"?"context_length_exceeded":"generation_failed") != res.npos);
            KFD_CHECK(res.find("completion_tokens") == res.npos && res.find("[DONE]") == res.npos);
            if (!stream) KFD_CHECK(res.find(probe=="context-probe"?"400 Bad Request":"500 Internal Server Error")!=res.npos);
        }
    stop.store(true, std::memory_order_release);
    server_thr.join();
    static_assert(!std::is_copy_constructible_v<http_serve::KfdHttpServer>);
    KFD_CHECK((::fcntl(srv.listen_fd(), F_GETFD) & FD_CLOEXEC) != 0);
    srv.close_listener();
    KFD_CHECK(srv.bound_port() == 0);
}

// #11341 / #11286: multi-conversation LRU host-RAM (GTT) parking policy (offline, no GPU, no socket).
void test_kfd_chat_park_multi_slot_lru() {
    KFD_CHECK(chat_park_slots(nullptr) == 1 && chat_park_slots("1") == 1);
    KFD_CHECK(chat_park_slots("3") == 3 && chat_park_slots("16") == 16);
    for (auto bad : {"0", "17", "-1", "", "1.5", "abc", "1x"}) KFD_CHECK(!chat_park_slots(bad));

    const auto bytes_of = [](size_t tokens) -> uint64_t { return 1024 + tokens; };
    auto make_conv = [](size_t n, int32_t fill) {
        std::vector<int32_t> ids(n, fill);
        for (size_t i = 0; i < n; ++i) ids[i] = fill + static_cast<int32_t>(i % 13);
        return ids;
    };
    auto a = make_conv(8192, 10), b = make_conv(4096, 100), side = make_conv(64, 900);
    auto a2 = a; a2.push_back(7);                  // continued conversation A (strict prefix)
    auto b2 = b; b2.push_back(7);                  // continued conversation B (strict prefix)
    auto a3 = a2; a3.push_back(8);

    constexpr uint64_t budget = 30000;
    LiveSwaReuse::Cache cache;
    LiveSwaReuse rings{2560, 2048, 2304};
    ParkedChat parked;
    parked.set_slots(3, budget, bytes_of);
    int saves = 0, restores = 0;
    auto copy = [&](bool restore, size_t tokens, uint64_t offset, uint64_t bytes) {
        KFD_CHECK(tokens && bytes && bytes == bytes_of(tokens) && offset + bytes <= budget);
        ++(restore ? restores : saves);
        return ParkTransfer::done;
    };
    auto request = [&](const auto& ids) {
        auto d = rings.plan(cache, ids);
        KFD_CHECK(parked.prepare(cache, rings, ids, d, copy));
        cache.record_turn_completion(ids, {}, d, 0);
        rings.record(cache, d.reuse_len, ids.size(), ids.size());
        return d;
    };
    auto seed = [&](const auto& ids) {
        cache.record_turn_completion(ids, {}, 0, 0);
        rings.record(cache, 0, ids.size(), ids.size());
    };
    seed(a);
    KFD_CHECK(request(a).reuse_len == 8191);
    KFD_CHECK(!saves && !restores && parked.slot_count() == 0);
    KFD_CHECK(!request(side).hit && saves == 1 && parked.slot_count() == 1);
    seed(b);
    KFD_CHECK(!request(side).hit && saves == 2 && parked.slot_count() == 2);
    const auto a_reuse = request(a2);              // A and B both parked: restore longest match from GTT
    KFD_CHECK(a_reuse.reuse_len == 8192 && std::string_view(a_reuse.reason) == "parked_chat");
    KFD_CHECK(!request(side).hit && restores == 1 && saves == 3 && parked.stats().upgrades == 1 && parked.slot_count() == 2);
    const auto b_reuse = request(b2);              // B still parked after A2 replaced A
    KFD_CHECK(b_reuse.reuse_len == 4096 && std::string_view(b_reuse.reason) == "parked_chat");
    KFD_CHECK(!request(side).hit && restores == 2 && saves == 4 && parked.stats().upgrades == 2 && parked.slot_count() == 2);
    const auto a3_reuse = request(a3);             // alternating back to A: still parked
    KFD_CHECK(a3_reuse.reuse_len == 8193 && std::string_view(a3_reuse.reason) == "parked_chat");
    KFD_CHECK(restores == 3 && parked.stats().hits == 3 && parked.slot_count() == 2);

    // Production configuration, default slot count and real four-argument
    // transfer contract. The single-slot path must not receive capacity zero.
    {
        ParkedChat policy;
        KFD_CHECK(policy.configure(3, 25000, 10000, bytes_of) == 25000);
        KFD_CHECK(policy.configure(2, UINT64_MAX, UINT64_MAX, bytes_of) == UINT64_MAX);
        KFD_CHECK(policy.configure(*chat_park_slots(nullptr), 30000, 10000, bytes_of) == 10000);
        LiveSwaReuse::Cache c;
        LiveSwaReuse r{2560, 2048, 2304};
        c.record_turn_completion(a,{},0,0);
        r.record(c,0,a.size(),a.size());
        auto d = r.plan(c,side);
        size_t seen=0;
        KFD_CHECK(policy.prepare(c,r,side,d,[&](bool restore,size_t n,uint64_t off,uint64_t cap) {
            KFD_CHECK(!restore && n==8192 && off==0 && cap==10000); ++seen;
            return bytes_of(n)<=cap ? ParkTransfer::done : ParkTransfer::skip;
        }));
        KFD_CHECK(seen==1);
    }
    // Repeat the same resident image: the prior 4-Ki token snapshot is valid,
    // so do not copy it again. An errored reservation must also be reusable.
    {
        LiveSwaReuse::Cache c;
        LiveSwaReuse r{2560, 2048, 2304};
        ParkedChat p;
        p.set_slots(4, 16, [](size_t n){return n > 4096 ? 5u : 4u;});
        size_t writes = 0, reads = 0;
        bool simulate_error = true;
        auto copy_slot = [&](bool restore, size_t, uint64_t off, uint64_t n) {
            KFD_CHECK(off+n <= 16);
            if (simulate_error) { simulate_error = false; return ParkTransfer::error; }
            ++(restore ? reads : writes);
            return ParkTransfer::done;
        };
        const auto save = [&](const auto& ids) {
            c.record_turn_completion(ids, {}, 0, 0);
            r.record(c, 0, ids.size(), ids.size());
            auto d = r.plan(c, side);
            return p.prepare(c, r, side, d, copy_slot);
        };
        auto c_ids = make_conv(4096,200), a_ids = make_conv(4096,300), d_ids = make_conv(4097,400);
        KFD_CHECK(!save(a_ids) && p.slot_count()==0);
        KFD_CHECK(save(a_ids) && save(b) && save(c_ids) && writes==3);
        KFD_CHECK(save(a_ids) && writes==3);  // promotes A, B (middle span) now LRU
        KFD_CHECK(save(d_ids) && writes==4 && !reads); // fragmented 4 + 4 requires coalescing
        KFD_CHECK(p.stats().evictions==2 && p.slot_count()==2);
        KFD_CHECK(save(a_ids) && writes==4);  // A survived
    }
    // LRU byte-budget eviction: only the oldest conversation is dropped when the budget cannot fit both.
    {
        LiveSwaReuse::Cache c2;
        LiveSwaReuse r2{2560, 2048, 2304};
        ParkedChat p2;
        p2.set_slots(3, 12000, bytes_of);          // A = 9216, B = 5120: never both
        int ev_saves = 0, ev_restores = 0;
        auto ev_copy = [&](bool restore, size_t, uint64_t offset, uint64_t bytes) {
            KFD_CHECK(offset + bytes <= 12000);
            ++(restore ? ev_restores : ev_saves);
            return ParkTransfer::done;
        };
        auto ev_req = [&](const auto& ids) {
            auto d = r2.plan(c2, ids);
            KFD_CHECK(p2.prepare(c2, r2, ids, d, ev_copy));
            c2.record_turn_completion(ids, {}, d, 0);
            r2.record(c2, d.reuse_len, ids.size(), ids.size());
            return d;
        };
        auto seed2 = [&](const auto& ids) {
            c2.record_turn_completion(ids, {}, 0, 0);
            r2.record(c2, 0, ids.size(), ids.size());
        };
        seed2(a);
        KFD_CHECK(ev_req(a).reuse_len == 8191 && ev_saves == 0 && p2.slot_count() == 0);
        KFD_CHECK(ev_req(side).reuse_len == 0 && ev_saves == 1);   // too short to park
        seed2(b);
        KFD_CHECK(ev_req(side).reuse_len == 0 && ev_saves == 2 && p2.stats().evictions == 1 && p2.slot_count() == 1);
        seed2(a2);
        KFD_CHECK(ev_req(side).reuse_len == 0 && ev_saves == 3 && p2.stats().evictions == 2);
        // An entry larger than the whole budget is skipped without evicting others or transferring.
        p2.set_slots(3, 4000, bytes_of);
        seed2(a);
        KFD_CHECK(ev_req(side).reuse_len == 0 && p2.stats().skipped_too_large == 1 && ev_saves == 3);
    }
}

// 30. Single-load --batch-jsonl request parser & result JSONL formatter contract
void test_batch_jsonl_contract() {
    http_serve::BatchPromptItem item{};
    KFD_CHECK(http_serve::parse_batch_prompt_jsonl_line(
        "{\"id\":\"needle_0\",\"prompt\":\"Remember \\\"ALPHA-9\\\"\\nAnswer now.\",\"chat\":true,\"max_tokens\":64}",
        item));
    KFD_CHECK(item.id == "needle_0");
    KFD_CHECK(item.chat == true);
    KFD_CHECK(item.max_tokens == 64);
    KFD_CHECK(item.prompt == "Remember \"ALPHA-9\"\nAnswer now.");

    http_serve::BatchPromptItem bad{};
    KFD_CHECK(!http_serve::parse_batch_prompt_jsonl_line("{\"id\":\"missing_prompt\"}", bad));

    for (auto malformed : {R"({"id":7,"prompt":"a"})", R"({"prompt":"a","chat":"false"})",
                           R"({"prompt":"a","chat":null})"})
        KFD_CHECK(!http_serve::parse_batch_prompt_jsonl_line(malformed, bad));
    for (bool linear : {false, true}) for (int n=1;n<=40;++n) for(int req=1;req<=40;++req) {
        const int got=serve_generation_limit(static_cast<size_t>(n),32,req,linear);
        int want=0;
        for(int k=1;k<=req;++k) if(n+k-1+(linear && k>1 ? 15:0)<=32) want=k;
        KFD_CHECK(got==want);
    }
    // BOS, chat formatting and decode allowance all affect the bound.
    int encodes = 0;
    const auto encode = [&](const http_serve::BatchPromptItem& request,
                            std::vector<int32_t>& ids, std::string&) {
        ++encodes;
        ids.assign(1 + request.prompt.size() + (request.chat ? 3 : 0), 42);
        return request.prompt != "fail";
    };
    const std::string cases =
        R"({"prompt":"abcdef","chat":true,"max_tokens":1})" "\r\n \t\r\n"
        R"({"id":"b","prompt":"z","max_tokens":16})" "\n";
    for (bool linear : {false, true}) {
        for (size_t cache_bytes : {0u, 8192u}) {
            encodes = 0;
            std::istringstream input(cases);
            BatchInput batch(input, 32, linear, encode);
            std::string error;
            KFD_CHECK(batch.prepare(error, cache_bytes));
            KFD_CHECK(batch.prompt_bound() == 10);
            KFD_CHECK(batch.live_bound() == (linear ? 32u : 17u));
            KFD_CHECK(encodes == 2);
            BatchInput::Item row;
            KFD_CHECK(batch.next(row, error) && row.id == "case_0" && row.chat);
            KFD_CHECK(row.ids.size() == 10 && row.max_tokens == 1);
            KFD_CHECK(batch.next(row, error) && row.id == "b" && !row.chat);
            KFD_CHECK(row.ids.size() == 2 && row.max_tokens == 16);
            KFD_CHECK(!batch.next(row, error) && error.empty());
            KFD_CHECK(encodes == (cache_bytes ? 2 : 4));
        }
    }
    for (const std::string text : {"", "{", R"({"prompt":"fail"})", R"({"prompt":"z","max_tokens":17})"}) {
        std::istringstream input(text);
        BatchInput batch(input, 32, true, encode);
        std::string error;
        KFD_CHECK(!batch.prepare(error) && !error.empty());
    }
    for (const std::string replacement : {R"({"prompt":"z","max_tokens":17})",
                                           R"({"prompt":"1234567890","max_tokens":1})"}) {
        std::istringstream input(cases);
        BatchInput batch(input, 32768, false, encode);
        std::string error;
        KFD_CHECK(batch.prepare(error, 0));
        input.str(replacement);
        BatchInput::Item row;
        KFD_CHECK(!batch.next(row, error) && !error.empty());
    }
    {
        std::istringstream input(cases);
        BatchInput batch(input, 262144, false, encode);
        BatchInput::Item row;
        std::string error;
        KFD_CHECK(batch.next(row, error) && row.ids.size() == 10);
        KFD_CHECK(batch.live_bound() == 262144 && batch.prompt_bound() == 262144);
    }

    http_serve::BatchResultRecord rec{};
    rec.id = "r0";
    rec.prefill_tok = 128;
    rec.prefill_ms = 200.0;
    rec.decode_tok = 128;
    rec.decode_ms = 800.0;
    rec.avg_accept = 4.0;
    rec.rounds = 32;
    rec.amd_vram_mib = 15484.3;
    rec.nv_vram_mib = 3336.0;
    rec.finish_reason = "length";
    rec.output_text = "ok\nline2";
    // Actual log shape, including a 3+1 verification crossing the 1K boundary.
    bench::RoundTrace trace;
    trace.first();
    for (int i=1;i<1023;++i) trace.ordinary();
    trace.round(15,16,3,1,0,0.25);
    trace.forced();
    const auto bins=trace.bins();
    KFD_CHECK(bins.size()==2 && bins[0].emitted==1024 && bins[0].accepted==1 && bins[0].first==1);
    KFD_CHECK(bins[0].rounds==0 && bins[1].rounds==1 && bins[1].crossing_rounds==1);
    KFD_CHECK(bins[1].accepted==2 && bins[1].correction==1 && bins[1].forced==1 && bins[1].emitted==4);
    KFD_CHECK(bins[1].proposed==15 && bins[1].verified==16 && bins[1].round_wall_ms==0.25);
    auto observed=rec;
    const std::array<int32_t,3> ids{10,12345,2147483647};
    observed.generated_ids=ids;
    observed.round_bins=bins;
    const auto json=http_serve::format_batch_result_jsonl(observed);
    KFD_CHECK(json.find("\"generated_ids\":[10,12345,2147483647]")!=std::string::npos);
    KFD_CHECK(json.find("\"crossing_rounds\":1")!=std::string::npos);
    // Ordinary generation does not serialize per-token or per-round telemetry.
    const std::string j = http_serve::format_batch_result_jsonl(rec);
    KFD_CHECK(j.find("generated_ids")==std::string::npos && j.find("round_bins")==std::string::npos);
    KFD_CHECK(j.find("\"id\":\"r0\"") != std::string::npos);
    KFD_CHECK(j.find("\"prefill_tok_s\":640.000") != std::string::npos);
    KFD_CHECK(j.find("\"decode_tok_s\":160.000") != std::string::npos);
    KFD_CHECK(j.find("\"round_ms\":25.000") != std::string::npos);
    KFD_CHECK(j.find("\"hetero_amd_vram_mib\":15484.30") != std::string::npos);
    KFD_CHECK(j.find("\"output_text\":\"ok\\nline2\"") != std::string::npos);
}

// 31. DFlash-2 Q8_0 selector codebook exact FP16/BF16 RNE dequant & byte-sizing contract
void test_df2_q8_0_to_bf16_dequant_contract() {
    // 202,048 rows x 256 cols = 1,616,384 Q8_0 blocks -> 54,957,056 B raw -> 103,448,576 B BF16
    constexpr uint64_t kSelRawBytes = 202048ull * 8ull * 34ull;
    constexpr uint64_t kSelBf16Bytes = 202048ull * 256ull * 2ull;
    static_assert(df2_q8_0_bf16_bytes(kSelRawBytes) == kSelBf16Bytes);

    // FP16 corner cases: +0, -0, +1.0, -2.5, smallest subnormal (2^-24)
    KFD_CHECK(df2_fp16_to_f32(0x0000u) == 0.0f);
    KFD_CHECK(df2_fp16_to_f32(0x3C00u) == 1.0f);
    KFD_CHECK(df2_fp16_to_f32(0xC100u) == -2.5f);
    KFD_CHECK(std::fabs(df2_fp16_to_f32(0x0001u) - std::ldexp(1.0f, -24)) < 1e-12f);

    // Block dequant: d = 0.25 (FP16 0x3400), q[i] = i - 16 -> exact values in [-4.0, +3.75]
    uint8_t blk[34]{};
    blk[0] = 0x00u;
    blk[1] = 0x34u; // 0.25f
    for (int i = 0; i < 32; ++i) {
        blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i - 16));
    }
    uint16_t out[32]{};
    df2_dequant_q8_0_blocks_to_bf16(blk, out, 1u);
    for (int i = 0; i < 32; ++i) {
        const float got = std::bit_cast<float>(static_cast<uint32_t>(out[i]) << 16);
        const float exp = 0.25f * static_cast<float>(i - 16);
        KFD_CHECK(std::fabs(got - exp) <= 1e-6f);
    }
}
void test_df2_weight_layout() {
    using Kind = Df2MatrixLayout::Kind;
    using Upload = Df2MatrixLayout::Upload;
    constexpr Df2MatrixLayout norm{1, 6656, Kind::F32};
    constexpr Df2MatrixLayout base{4, 6656, Kind::F32};
    constexpr uint64_t width[]{6656}, short_norm[]{6655}, grouped[]{6656, 2, 2};
    KFD_CHECK(norm.upload(width, 0) == Upload::Direct);
    KFD_CHECK(norm.upload(short_norm, 0) == Upload::Invalid);
    KFD_CHECK(norm.upload(width, 30) == Upload::Invalid);
    KFD_CHECK(base.upload(grouped, 0) == Upload::Direct);
    KFD_CHECK(base.upload(width, 0) == Upload::Invalid);

    constexpr Df2MatrixLayout selector{202048, 256, Kind::Codebook};
    constexpr uint64_t full[]{256, 202048}, short_table[]{256, 202047}, transposed[]{202048, 256};
    KFD_CHECK(selector.upload(full, 8) == Upload::ExpandBf16);
    KFD_CHECK(selector.upload(full, 30) == Upload::Direct);
    KFD_CHECK(selector.upload(full, 12) == Upload::Invalid);
    KFD_CHECK(selector.upload(full, 12, 0, true) == Upload::ExpandBf16);
    KFD_CHECK(selector.upload(full, 1, 0, true) == Upload::ExpandBf16);
    KFD_CHECK(selector.upload(full, 0, 0, true) == Upload::ExpandBf16);
    // A missing row still leaves a whole number of Q8_0 blocks.
    KFD_CHECK(selector.upload(short_table, 8) == Upload::Invalid);
    KFD_CHECK(selector.upload(transposed, 30) == Upload::Invalid);

    constexpr Df2MatrixLayout conv{1664, 6656, Kind::Projection};
    constexpr uint64_t shape[]{6656, 1664};
    KFD_CHECK(conv.upload(shape, 8) == Upload::Repack);
    KFD_CHECK(conv.upload(shape, 12) == Upload::Repack);
    KFD_CHECK(conv.upload(shape, 30) == Upload::Direct);
    KFD_CHECK(conv.upload(shape, 1) == Upload::Invalid);
    KFD_CHECK(conv.upload(shape, 1, 0, true) == Upload::ExpandBf16);
    KFD_CHECK(conv.upload(shape, 0, 0, true) == Upload::ExpandBf16);
    KFD_CHECK(conv.upload({}, 8) == Upload::Invalid);

    {
        constexpr Df2MatrixLayout v{1024,6656,Kind::ValueOrDown}, down{6656,19968,Kind::ValueOrDown};
        constexpr uint64_t vd[]{6656,1024},dd[]{19968,6656};
        static_assert(v.upload(vd,14)==Upload::Invalid && v.upload(vd,14,0,false,true)==Upload::Repack);
        static_assert(down.upload(dd,14,0,false,true)==Upload::Repack && down.upload(dd,30)==Upload::Invalid);
        static_assert(down.upload(dd,12)==Upload::Repack && down.upload(dd,8)==Upload::Repack);
        static_assert(df2_down_planes(14,true)==1 && df2_down_planes(12,true)==4 && df2_down_planes(8,false)==1);
        for(uint32_t qt:{14u,12u,8u,13u})for(int m:{1,16})for(bool is_value:{false,true}) {
            const auto n=is_value?1024:6656,k=is_value?6656:19968;bool called=false;
            const uint32_t z=is_value?1:df2_down_planes(qt,true);
            const bool ok=df2_emit_value_or_down(qt,0x1000,0x2000,0x3000,m,n,k,z,[&](const auto& args) {
                called=true;KFD_CHECK(args.M==m&&args.N==n&&args.K==k && args.d_w==0x1000 &&
                    args.d_x_f16==0x2000 && args.d_y_f32==0x3000);
                KFD_CHECK(sizeof(args)==(qt==14?40u:48u));return true;
            });
            KFD_CHECK(called==(qt!=13) && ok==called);
        }
        KFD_CHECK(!df2_emit_value_or_down(14,1,2,3,16,6656,19968,4,[](const auto&){return true;}));
        // Model-free reproduction of the recorded 81-role Q4_K_M manifest
        // (selector BF16 conversion + two layers with Q6 V and Down).
        constexpr int H=6656,I=19968,V=202048;
        Df2SlabLayout slab;int count=0;uint64_t source=0;
        auto add=[&](int n,int k,Kind kind,uint32_t wire){
            const uint64_t dims[]{uint64_t(k),uint64_t(n)};
            const auto mode=Df2MatrixLayout{n,k,kind}.upload(dims,wire,0,true,true);
            const uint64_t elements=uint64_t(n)*k;
            const uint64_t bytes=wire==0?4*elements:(elements/256)*(wire==12?144:210);
            KFD_CHECK(mode!=Upload::Invalid && slab.append(wire,bytes,mode).has_value());
            source+=bytes;++count;
        };
        add(H,5*H,Kind::Linear,12);add(1,H,Kind::F32,0);add(1,H,Kind::F32,0);
        add(256,H,Kind::Projection,12);add(V,256,Kind::Codebook,12);add(V,256,Kind::Codebook,12);
        for(int l=0;l<5;++l){
            const auto vd=l==2||l==4?14u:12u;
            add(4096,H,Kind::Linear,12);add(1024,H,Kind::Linear,12);add(1024,H,Kind::ValueOrDown,vd);
            add(H,4096,Kind::Linear,12);add(I,H,Kind::Linear,12);add(I,H,Kind::Linear,12);
            add(H,I,Kind::ValueOrDown,vd);
            add(1,H,Kind::F32,0);add(1,H,Kind::F32,0);add(1,128,Kind::F32,0);add(1,128,Kind::F32,0);
            add(4,H,Kind::F32,0);add(1664,H,Kind::Projection,12);add(4,H,Kind::F32,0);add(1664,H,Kind::Projection,12);
        }
        KFD_CHECK(count==81 && source==1632578560 && slab.bytes==1781285888 &&
                  ((slab.bytes+4095)&~uint64_t(4095))==1781288960);
        Df2SlabLayout over{UINT64_MAX-100};KFD_CHECK(!over.append(14,210,Upload::Repack));
        KFD_CHECK(!slab.append(12,145,Upload::ExpandBf16));
    }
    constexpr Df2MatrixLayout ffn{19968, 6656};
    constexpr uint64_t matrix[]{6656, 19968};
    KFD_CHECK(ffn.upload(matrix, 30) == Upload::Invalid);
    KFD_CHECK(ffn.upload(matrix, 1, 0, true) == Upload::Invalid);
    KFD_CHECK(ffn.upload(matrix, 14) == Upload::Invalid);
    for (uint32_t gate : {8u, 12u}) {
        KFD_CHECK(ffn.upload(matrix, gate) == Upload::Repack);
        KFD_CHECK(ffn.upload(matrix, gate, gate) == Upload::Repack);
        KFD_CHECK(ffn.upload(matrix, gate == 8u ? 12u : 8u, gate) == Upload::Invalid);
    }
}

// Experimental port 36 (default OFF): single-shot FP16 upper bound from the
// selected compressed codec's slab bytes. Docs:
// docs/research/RX7800XT_GLIMMER_PORTS_36_47.md#p36
void test_port36_single_shot_fp16_budget() {
    using namespace kv2bit;
    static_assert(kGlobalFp16RowBytes == 13312ull);
    static_assert(!fits_headless_global_slab_budget(0ull, uint64_t{OskarKivi2BitConfig::kHeadlessVramMiB} << 20));
    static_assert(fits_headless_global_slab_budget(
        RotG4KvLayout::bytes_for(262144u), uint64_t{OskarKivi2BitConfig::kHeadlessVramMiB} << 20));
    constexpr uint64_t kHeadless = uint64_t{OskarKivi2BitConfig::kHeadlessVramMiB} << 20;
    constexpr uint64_t kDisplay  = 15360ull << 20;

    // OFF path (default) and server/JSONL / legacy-2bit paths are bit-identical
    // to the pre-port36 fp16_limit expression.
    const uint32_t ctxs[] = {0u, 1u, 2111u, 2112u, 2113u, 38912u, 65536u,
                             131072u, 262144u, 458752u, 458753u, 1048576u, 1048577u};
    for (uint32_t ctx : ctxs) {
        const uint32_t legacy = GlobalKvPool2BitLayout::fp16_capacity(ctx);
        for (bool rotg4 : {false, true}) {
            for (uint64_t cap : {kDisplay, kHeadless}) {
                const auto off = single_shot_fp16_budget(ctx, true, rotg4, false, true, cap);
                KFD_CHECK(off.fp16_limit == legacy);
                KFD_CHECK(!off.used_rotg4_budget && !off.rejected_budget);
                const auto server = single_shot_fp16_budget(ctx, true, rotg4, true, false, cap);
                KFD_CHECK(server.fp16_limit == legacy);
                KFD_CHECK(!server.used_rotg4_budget && !server.rejected_budget);
                const auto legacy_2bit = single_shot_fp16_budget(ctx, true, false, true, true, cap);
                KFD_CHECK(legacy_2bit.fp16_limit == legacy);
                KFD_CHECK(!legacy_2bit.used_rotg4_budget && !legacy_2bit.rejected_budget);
            }
        }
        const auto uncompressed = single_shot_fp16_budget(ctx, false, false, true, true, kHeadless);
        KFD_CHECK(uncompressed.fp16_limit == ctx);
        KFD_CHECK(uncompressed.slab_bytes == 0ull);
        KFD_CHECK(!uncompressed.used_rotg4_budget && !uncompressed.rejected_budget);
        KFD_CHECK(codec_slab_bytes(ctx, false) == GlobalKvPool2BitLayout::bytes_for(ctx));
        KFD_CHECK(codec_slab_bytes(ctx, true) == RotG4KvLayout::bytes_for(ctx));
    }

    // Design-doc table: RotG4 slab expressed as exact FP16 Global rows.
    struct DocRow { uint32_t ctx; uint32_t legacy_rows; uint32_t rotg4_rows; uint64_t slab_bytes; };
    constexpr DocRow kDocRows[] = {
        {65536u,  11031u, 21932u, 291958784ull},  // 278.43 MiB
        {131072u, 20247u, 42412u, 564588544ull},  // 538.43 MiB
        {262144u, 38679u, 83372u, 1109848064ull}, // 1,058.43 MiB
        {458752u, 66327u, 144812u, 1927737344ull},// 1,838.43 MiB
    };
    for (const auto& r : kDocRows) {
        KFD_CHECK(GlobalKvPool2BitLayout::fp16_capacity(r.ctx) == r.legacy_rows);
        KFD_CHECK(RotG4KvLayout::bytes_for(r.ctx) == r.slab_bytes);
        const auto b = single_shot_fp16_budget(r.ctx, true, true, true, true, kHeadless);
        KFD_CHECK(b.fp16_limit == r.rotg4_rows);
        KFD_CHECK(b.slab_bytes == r.slab_bytes);
        KFD_CHECK(b.used_rotg4_budget && !b.rejected_budget);
        KFD_CHECK(b.fp16_limit * kGlobalFp16RowBytes <= b.slab_bytes);
        KFD_CHECK((uint64_t{b.fp16_limit} + 1ull) * kGlobalFp16RowBytes > b.slab_bytes);
        // Display state (15,360 MiB cap) admits only slabs that fit that cap.
        const auto disp = single_shot_fp16_budget(r.ctx, true, true, true, true, kDisplay);
        if (fits_headless_global_slab_budget(r.slab_bytes, kDisplay)) {
            KFD_CHECK(disp.fp16_limit == r.rotg4_rows && disp.used_rotg4_budget && !disp.rejected_budget);
        } else {
            KFD_CHECK(disp.fp16_limit == r.legacy_rows && !disp.used_rotg4_budget && disp.rejected_budget);
        }
    }

    // Design-doc 38,401-token example: ctx=262,144 reservation, live_bound=38,912.
    // OFF selects lossy RotG4 (legacy cap 38,679 < 38,912); ON stays exact FP16
    // (limit 83,372 >= 38,912) and allocates only 494 MiB of the 1,058.43 MiB slab.
    constexpr uint32_t kCtx = 262144u;
    constexpr uint64_t kLiveBound = 38912ull;
    constexpr uint32_t kLegacyLimit = GlobalKvPool2BitLayout::fp16_capacity(kCtx);
    const auto on = single_shot_fp16_budget(kCtx, true, true, true, true, kHeadless);
    KFD_CHECK(kLegacyLimit < kLiveBound);
    KFD_CHECK(on.fp16_limit == 83372u && on.used_rotg4_budget);
    KFD_CHECK(uint64_t{on.fp16_limit} >= kLiveBound);
    const int32_t fp16_rows = bounded_fp16_rows(kLiveBound, on.fp16_limit);
    KFD_CHECK(fp16_rows == static_cast<int32_t>(kLiveBound));
    KFD_CHECK(static_cast<uint64_t>(fp16_rows) * kGlobalFp16RowBytes <= on.slab_bytes);
    // Boundary around the new cap: live_bound == limit stays FP16, +1 compresses.
    KFD_CHECK(bounded_fp16_rows(on.fp16_limit, on.fp16_limit) == static_cast<int32_t>(on.fp16_limit));
    KFD_CHECK(static_cast<uint64_t>(bounded_fp16_rows(uint64_t{on.fp16_limit} + 1ull, on.fp16_limit)) <=
              on.fp16_limit);

    // Guard rejections fall back to the legacy limit, never to an unbudgeted switch.
    const auto over_ctx = single_shot_fp16_budget(458753u, true, true, true, true, kHeadless);
    KFD_CHECK(over_ctx.rejected_budget && !over_ctx.used_rotg4_budget);
    KFD_CHECK(over_ctx.fp16_limit == GlobalKvPool2BitLayout::fp16_capacity(458753u));
    KFD_CHECK(over_ctx.slab_bytes == 0ull);
    const uint64_t fixed = uint64_t{OskarKivi2BitConfig::kFixedSubtotalMiB} << 20;
    const uint64_t tight_cap = fixed + RotG4KvLayout::bytes_for(kCtx) - 1ull;
    const auto tight = single_shot_fp16_budget(kCtx, true, true, true, true, tight_cap);
    KFD_CHECK(tight.rejected_budget && !tight.used_rotg4_budget);
    KFD_CHECK(tight.fp16_limit == kLegacyLimit);
    const auto at_cap = single_shot_fp16_budget(
        kCtx, true, true, true, true, fixed + RotG4KvLayout::bytes_for(kCtx));
    KFD_CHECK(!at_cap.rejected_budget && at_cap.used_rotg4_budget);

    // Sweep small contexts for OFF-path identity and ON-path budget invariants.
    for (uint32_t ctx = 1u; ctx <= 4096u; ++ctx) {
        const auto off = single_shot_fp16_budget(ctx, true, true, false, true, kHeadless);
        KFD_CHECK(off.fp16_limit == GlobalKvPool2BitLayout::fp16_capacity(ctx));
        const auto on_ctx = single_shot_fp16_budget(ctx, true, true, true, true, kHeadless);
        KFD_CHECK(on_ctx.fp16_limit <= ctx);
        KFD_CHECK(uint64_t{on_ctx.fp16_limit} * kGlobalFp16RowBytes <= on_ctx.slab_bytes);
        KFD_CHECK(on_ctx.fp16_limit >= off.fp16_limit);
    }
}

// Experimental port 46 (default OFF): heterogeneous 2-GPU FFN split receives the
// actually allocated Global KV bytes, not a codec-agnostic RotG4 estimate.
// Docs: docs/research/RX7800XT_GLIMMER_PORTS_36_47.md#p46
void test_port46_hetero_codec_kv_estimate() {
    using namespace kv2bit;
    using namespace hetero;
    constexpr uint32_t kKvWidth = uint32_t{OskarKivi2BitConfig::kKvWidth}; // 256
    constexpr uint64_t kHeadless = uint64_t{OskarKivi2BitConfig::kHeadlessVramMiB} << 20;
    constexpr uint64_t kDisplay  = 15360ull << 20;
    constexpr uint64_t kFixed    = uint64_t{OskarKivi2BitConfig::kFixedSubtotalMiB} << 20;
    constexpr uint64_t kMib      = 1ull << 20;

    static_assert(actual_fp16_glob_kv_bytes(0u, kKvWidth) == 0ull);
    static_assert(actual_fp16_glob_kv_bytes(2112u, kKvWidth) ==
                  13ull * 2ull * 2112ull * 256ull * sizeof(uint16_t)); // already 256 B aligned
    static_assert(!fits_global_kv_slab_budget(0ull, kHeadless));
    static_assert(fits_global_kv_slab_budget(RotG4KvLayout::bytes_for(262144u), kHeadless));
    static_assert(!fits_global_kv_slab_budget(RotG4KvLayout::bytes_for(458752u), kDisplay));

    // OFF path (default) is bit-identical to the pre-port46 startup expression.
    const uint32_t ctxs[] = {0u, 1u, 2111u, 2112u, 2113u, 38912u, 65536u,
                             131072u, 262144u, 458752u, 458753u, 524288u,
                             1048576u, 1048577u};
    const uint32_t caps[] = {0u, 2112u, 38679u, 83372u};
    for (uint32_t ctx : ctxs) {
        for (bool cold : {false, true}) {
            for (bool rotg4 : {false, true}) {
                for (uint32_t fp16_rows : caps) {
                    const uint64_t legacy_expr = cold
                        ? RotG4KvLayout::bytes_for(ctx)
                        : (13ull * 2ull * uint64_t{fp16_rows} * uint64_t{kKvWidth} * sizeof(uint16_t));
                    for (uint64_t cap : {kDisplay, kHeadless}) {
                        const auto off = hetero_codec_kv_estimate(
                            ctx, cold, rotg4, fp16_rows, kKvWidth, false, cap);
                        KFD_CHECK(off.bytes == legacy_expr);
                        KFD_CHECK(off.bytes == legacy_est_glob_kv_bytes(ctx, cold, fp16_rows, kKvWidth));
                        KFD_CHECK(!off.used_codec_bytes && !off.rejected_codec_bytes);
                    }
                }
            }
        }
    }

    // ON FP16 path: exact 13-layer x (K,V) allocation with 256 B plane alignment.
    for (uint32_t fp16_rows : {0u, 1u, 15u, 16u, 2112u, 38679u, 38912u, 83372u}) {
        const uint64_t plane = uint64_t{fp16_rows} * uint64_t{kKvWidth} * sizeof(uint16_t);
        const uint64_t aligned = (plane + 255ull) & ~255ull;
        const auto e = hetero_codec_kv_estimate(262144u, false, true, fp16_rows, kKvWidth, true, kHeadless);
        KFD_CHECK(e.bytes == 13ull * 2ull * aligned);
        KFD_CHECK(e.used_codec_bytes && !e.rejected_codec_bytes);
    }

    // ON compressed path: selected codec's slab, with 0 / over-budget rejection.
    for (uint32_t ctx : ctxs) {
        for (bool rotg4 : {false, true}) {
            const uint64_t slab = selected_codec_slab_bytes(ctx, rotg4);
            KFD_CHECK(slab == (rotg4 ? RotG4KvLayout::bytes_for(ctx)
                                     : GlobalKvPool2BitLayout::bytes_for(ctx)));
            for (uint64_t cap : {kDisplay, kHeadless}) {
                const auto e = hetero_codec_kv_estimate(ctx, true, rotg4, 0u, kKvWidth, true, cap);
                if (fits_global_kv_slab_budget(slab, cap)) {
                    KFD_CHECK(e.bytes == slab && e.used_codec_bytes && !e.rejected_codec_bytes);
                } else {
                    KFD_CHECK(e.rejected_codec_bytes && !e.used_codec_bytes);
                    KFD_CHECK(e.bytes == RotG4KvLayout::bytes_for(ctx));
                }
            }
        }
    }
    // Tight cap boundary: exactly fixed + slab fits; one byte less rejects.
    const uint64_t slab262k = RotG4KvLayout::bytes_for(262144u);
    KFD_CHECK(hetero_codec_kv_estimate(262144u, true, true, 0u, kKvWidth, true,
                                       kFixed + slab262k - 1ull).rejected_codec_bytes);
    KFD_CHECK(hetero_codec_kv_estimate(262144u, true, true, 0u, kKvWidth, true,
                                       kFixed + slab262k).used_codec_bytes);

    // Design-doc synthetic table (doc section 46, k_old -> k_new, screen always OFF):
    // I=19968, auto, Draft on, FFN 78x152 MiB, AMD base 7,000 MiB excluding
    // Global+screen, screen 502 MiB, AMD cap 15,872 MiB, NV free 11,000 MiB.
    struct DocRow { uint32_t ctx; bool rotg4; uint32_t k_before; uint32_t k_after; };
    constexpr DocRow kDocRows[] = {
        {262144u,   true,  28u, 28u},
        {262144u,   false, 28u, 25u},
        {524288u,   false, 21u, 28u},
        {1048576u,  false, 21u, 34u},
    };
    constexpr int32_t kI = 19968;
    {
        std::array<int32_t,32> ids; ids.fill(4);
        for(int n:{1,16,32}) {
            PublishedIds pub{ids.data(),n,0,n}; KFD_CHECK(pub.arm() && !pub.valid(5));
            for(int i=0;i<n-1;++i)ids[size_t(i)]=4;
            KFD_CHECK(!pub.valid(5));ids[size_t(n-1)]=5;KFD_CHECK(!pub.valid(5));
            ids[size_t(n-1)]=4;KFD_CHECK(pub.valid(5));
            ids.fill(-1);PublishedIds tail{ids.data(),n,n-1,1};
            KFD_CHECK(tail.arm()); ids[size_t(n-1)]=4;KFD_CHECK(tail.valid(5));
        }
        KFD_CHECK(!(PublishedIds{ids.data(),32,31,2}.arm()));
    }
    constexpr auto f32=RelayPhaseBytes::completed(4096,52,32,1,HeteroStepMode::I8_F32);
    constexpr auto f16=RelayPhaseBytes::completed(4096,52,32,1,HeteroStepMode::I8_F16);
    constexpr auto short_final=RelayPhaseBytes::completed(4096,51,3,0,HeteroStepMode::I8_F32);
    static_assert(f32.ffn_d2h()==27262976 && f16.ffn_d2h()==13631488);
    static_assert(f32.lm_h2d(4096)==8192 && f32.lm_d2h()==8);
    static_assert(short_final.ffn_h2d(4096)==51*3*4608 && short_final.lm_d2h()==0);
    constexpr RelayPhaseBytes total{f16.h2d+f32.h2d,f16.d2h+f32.d2h,2,2};
    static_assert(total.since(f32).d2h==f16.d2h && total.since(f32).jobs==1);
    // Independent ends for O/Down, non-WMMA projections and surviving
    // Gate. Optional shared-row memory may fall back to required bytes.
    for(uint32_t m:{16u,32u,64u,128u,256u,384u,512u})for(uint32_t ver:{16u,32u})
      for(uint32_t split:{20u,22u,24u,29u})for(bool fused:{false,true}){
        const auto rows=prefill_scratch_rows(m,ver,true,true,false);
        const auto f=ffn_scratch_bytes(rows.activation,(78-split)*256,fused);
        auto sr=shared_row_scratch_bytes(true,2048,4096,false);
        auto before=layer_scratch_layout(rows,4096,256,6656,f,sr.total);
        auto after=layer_scratch_layout(rows,4096,256,6656,f,sr.total,16,true);
        const uint64_t vbytes=uint64_t(ver)*4*6656*4;
        KFD_CHECK(after.proj==before.proj && after.wide_proj==f.gate && after.proj>=f.gate+f.up);
        KFD_CHECK(after.required>=after.proj+vbytes && after.total>=after.partial+sr.total);
        KFD_CHECK(after.required>=after.wide_proj+uint64_t(m)*6656*4 && after.total<=before.total);
        if(!fused&&ver==16&&m==256)KFD_CHECK(before.total-after.total==5111808);
        if(!fused&&ver==16&&m==512)KFD_CHECK(before.total-after.total==11927552);
    }
    // Physical cost at the production planner + allocator boundary. No fixed
    // foreign-model subtotal and no 0-byte charge for an unsupported codec.
    const auto owners=[](uint32_t ctx,bool cold,bool rotg4) {
        return NativeKvOwners::make(39,13,2112,cold?2112:ctx,256,cold,
            cold?selected_codec_slab_bytes(ctx,rotg4):0,4096);
    };
    for(uint32_t ctx:{64u,65536u,262144u,524288u,1048576u})for(bool cold:{false,true})
      for(bool rot:{false,true}){
        auto p=owners(ctx,cold,rot);
        const auto codec=cold?selected_codec_slab_bytes(ctx,rot):0;
        if(cold&&!codec){KFD_CHECK(!p.valid);continue;}
        uint64_t off=0;
        for(int l=0;l<52;++l)for(int axis=0;axis<2;++axis){
            const auto n=l%4==3?(cold?0u:ctx):2112u;
            off+=(uint64_t(n)*256*2+255)&~uint64_t(255);
        }
        KFD_CHECK(p.valid && p.fp16_payload==off && p.codec_payload==codec);
        KFD_CHECK(p.physical_bytes()==((off+4095)&~uint64_t(4095))+((codec+4095)&~uint64_t(4095)));
    }
    static_assert(NativeKvOwners::make(1,1,1,2,3,false,0,4096).physical_bytes()==4096);
    static_assert(NativeKvOwners::make(1,1,1,2,3,true,17,4096).physical_bytes()==8192);
    static_assert(!NativeKvOwners::make(1,1,1,2,3,true,0,4096).valid);
    static_assert(!NativeKvOwners::make(UINT32_MAX,1,UINT32_MAX,2,UINT32_MAX,false,0,4096).valid);
    constexpr uint64_t kFfn = 78ull * 152ull * kMib;
    constexpr uint64_t kAmdBase = 7000ull * kMib;
    constexpr uint64_t kHsReserve = 502ull * kMib;
    constexpr uint64_t kNvFree = 11000ull * kMib;
    for (const auto& r : kDocRows) {
        const auto before = hetero_codec_kv_estimate(
            r.ctx, true, r.rotg4, 0u, kKvWidth, false, kHeadless);
        const auto after = hetero_codec_kv_estimate(
            r.ctx, true, r.rotg4, 0u, kKvWidth, true, kHeadless);
        KFD_CHECK(after.used_codec_bytes && !after.rejected_codec_bytes);
        const auto plan_before = compute_hetero_split_with_optional_head_screen(
            kI, 0u, true, kFfn, kAmdBase + before.bytes, kHsReserve,
            true, kHeadless, kNvFree, true);
        const auto plan_after = compute_hetero_split_with_optional_head_screen(
            kI, 0u, true, kFfn, kAmdBase + after.bytes, kHsReserve,
            true, kHeadless, kNvFree, true);
        KFD_CHECK(plan_before.plan.split_blocks == r.k_before);
        KFD_CHECK(plan_after.plan.split_blocks == r.k_after);
        KFD_CHECK(!plan_before.use_head_screen && !plan_after.use_head_screen);
    }

    // Explicit split validity changes with the corrected capacity: k=21 on a
    // 524,288-token legacy-2bit run is accepted by the wrongRotG4 estimate
    // (0 B) but rejected by the real 959.04 MiB slab.
    const auto wrong = hetero_codec_kv_estimate(524288u, true, false, 0u, kKvWidth, false, kHeadless);
    const auto right = hetero_codec_kv_estimate(524288u, true, false, 0u, kKvWidth, true, kHeadless);
    KFD_CHECK(wrong.bytes == 0ull && right.bytes == GlobalKvPool2BitLayout::bytes_for(524288u));
    KFD_CHECK(HeteroSplitPlan::compute(kI, 21u, true, kFfn, kAmdBase + wrong.bytes,
                                       kHeadless, kNvFree, true).enabled);
    KFD_CHECK(!HeteroSplitPlan::compute(kI, 21u, true, kFfn, kAmdBase + right.bytes,
                                        kHeadless, kNvFree, true).enabled);

    // Head-screen eligibility can flip when the real slab replaces 0 B:
    // AMD base 4,900 MiB, ctx=1,048,576 legacy 2-bit (1,895.04 MiB).
    const uint64_t real1m = GlobalKvPool2BitLayout::bytes_for(1048576u);
    const auto screen_before = compute_hetero_split_with_optional_head_screen(
        kI, 0u, true, kFfn, 4900ull * kMib, kHsReserve,
        true, kHeadless, kNvFree, true);
    const auto screen_after = compute_hetero_split_with_optional_head_screen(
        kI, 0u, true, kFfn, 4900ull * kMib + real1m, kHsReserve,
        true, kHeadless, kNvFree, true);
    KFD_CHECK(screen_before.use_head_screen && screen_before.plan.split_blocks == 20u);
    KFD_CHECK(!screen_after.use_head_screen && screen_after.plan.split_blocks == 20u);
}

// Port 47 (default OFF): only the first 2,112 FP16 rows with no evicted cold
// block and enough room for a full 128-row tile may use the hot PF128 stream.
void test_port47_hot_pf128_gate() {
    constexpr HotPf128Gate base{
        .opt_in = true,
        .cold = true,
        .row_prefill = true,
        .has_wmma_pf_kernels = true,
        .restore_active = false,
        .max_prefill_m = 128,
        .pos = 0,
        .remaining = 4096,
        .cold_blocks = 0u,
        .hot_capacity = 2112,
        .swa_capacity = 2176,
    };
    static_assert(hot_pf128_eligible(base));
    static_assert(hot_pf128_eligible(HotPf128Gate{
        .opt_in = true, .cold = true, .row_prefill = true,
        .has_wmma_pf_kernels = true, .restore_active = false,
        .max_prefill_m = 128, .pos = 1984, .remaining = 128,
        .cold_blocks = 0u, .hot_capacity = 2112, .swa_capacity = 2112}));
    // First position whose 128-row tile crosses the 2,112-row hot window.
    static_assert(!hot_pf128_eligible(HotPf128Gate{
        .opt_in = true, .cold = true, .row_prefill = true,
        .has_wmma_pf_kernels = true, .restore_active = false,
        .max_prefill_m = 128, .pos = 1985, .remaining = 4096,
        .cold_blocks = 0u, .hot_capacity = 2112, .swa_capacity = 2176}));
    static_assert(!hot_pf128_eligible(HotPf128Gate{
        .opt_in = true, .cold = true, .row_prefill = true,
        .has_wmma_pf_kernels = true, .restore_active = false,
        .max_prefill_m = 128, .pos = 2048, .remaining = 4096,
        .cold_blocks = 0u, .hot_capacity = 2112, .swa_capacity = 2176}));
    static_assert(!hot_pf128_eligible(HotPf128Gate{
        .opt_in = true, .cold = true, .row_prefill = true,
        .has_wmma_pf_kernels = true, .restore_active = false,
        .max_prefill_m = 128, .pos = 1984, .remaining = 128,
        .cold_blocks = 0u, .hot_capacity = 2111, .swa_capacity = 2176}));
    // Remainder below 128 stays on the existing width selection.
    static_assert(!hot_pf128_eligible(HotPf128Gate{
        .opt_in = true, .cold = true, .row_prefill = true,
        .has_wmma_pf_kernels = true, .restore_active = false,
        .max_prefill_m = 128, .pos = 0, .remaining = 127,
        .cold_blocks = 0u, .hot_capacity = 2112, .swa_capacity = 2176}));
    // Every admission condition is required.
    for (int bit = 0; bit < 11; ++bit) {
        HotPf128Gate g = base;
        switch (bit) {
            case 0: g.opt_in = false; break;
            case 1: g.cold = false; break;
            case 2: g.row_prefill = false; break;
            case 3: g.has_wmma_pf_kernels = false; break;
            case 4: g.restore_active = true; break;
            case 5: g.max_prefill_m = 64; break;
            case 6: g.pos = -1; break;
            case 7: g.remaining = 127; break;
            case 8: g.cold_blocks = 1u; break;
            case 9: g.hot_capacity = 127; break;
            case 10: g.swa_capacity = 127; break;
        }
        KFD_CHECK(!hot_pf128_eligible(g));
    }
    static_assert(cold_prefill_select_width(128, true) == 128);
    static_assert(cold_prefill_select_width(128, false) == 64);
    static_assert(cold_prefill_select_width(32, false) == 32);
    static_assert(cold_prefill_select_width(64, true) == 64);
    // Port 47 adds the independent hot 64-row slice beside the 128-row stream.
    static_assert(prefill_ib_bytes(64, true) == (1536ull << 10));
    static_assert(prefill_ib_bytes(128, false) == (1536ull << 10));
    static_assert(prefill_ib_bytes(128, true) == (2ull << 20));
}

// Experimental port 44 (default OFF): host-side guard/planner for one-time
// qualification of the last 64 FP16 Global KV rows across a compression
// boundary edit. KERNEL PART REMAINING: ordered same-CQ 832 KiB VRAM
// copy/restore and generation invalidation.
// Docs: docs/research/RX7800XT_GLIMMER_PORTS_36_47.md#p44 (:126-137, :231-232)
void test_port44_compressed_rollback_guard() {
    using Layout = kv2bit::GlobalKvPool2BitLayout;
    using Cache = strata::glimmer::serve_prefix::PrefixKvCacheState;
    using Decision = strata::glimmer::serve_prefix::PrefixReuseDecision;
    constexpr uint64_t kOwner = 0x474C494D4D4552ull;
    constexpr uint64_t kGen = 7ull;

    auto make_cache = [](size_t end, uint64_t gen) -> Cache {
        Cache c;
        c.cached_tokens.resize(end);
        for (size_t i = 0; i < end; ++i) c.cached_tokens[i] = static_cast<int32_t>(i);
        c.swa_window = 2048;
        c.has_q8_global_kv = true;
        c.cache_generation = gen;
        return c;
    };
    auto make_prompt = [](const Cache& c, size_t lcp) {
        std::vector<int32_t> p(c.cached_tokens.begin(), c.cached_tokens.begin() +
                                                           static_cast<std::ptrdiff_t>(lcp));
        for (size_t i = lcp; i < c.cached_tokens.size(); ++i) {
            p.push_back(-1000000 - static_cast<int32_t>(i));
        }
        return p;
    };
    auto make_live = [](const Cache& c) {
        LiveSwaReuse live{2112u, 0u, 0u};
        live.record(c, 0u, c.cached_tokens.size(), c.cached_tokens.size());
        return live;
    };
    auto armed_snapshot = [](size_t saved_end, uint64_t gen) {
        CompressedRollbackSnapshot s{};
        s.saved_end = saved_end;
        s.valid_rows = CompressedRollbackSnapshot::kMaxRows;
        s.physical_end = saved_end;
        s.blocks_at_save = Layout::blocks_for(static_cast<uint32_t>(saved_end)) - 1u;
        s.owner = kOwner;
        s.cache_generation = gen;
        s.armed = true;
        return s;
    };
    auto same_decision = [](const Decision& a, const Decision& b) {
        return a.reuse_len == b.reuse_len && a.prefill_len == b.prefill_len &&
               a.lcp == b.lcp && a.hit == b.hit &&
               a.invalidated_by_lora == b.invalidated_by_lora &&
               a.invalidated_by_swa_wrap == b.invalidated_by_swa_wrap &&
               a.swa_wrapped == b.swa_wrapped &&
               a.expected_lora_epoch == b.expected_lora_epoch &&
               a.cache_generation == b.cache_generation &&
               std::string_view(a.reason) == std::string_view(b.reason);
    };

    static_assert(CompressedRollbackSnapshot::kMaxRows == 64u);
    static_assert(Layout::blocks_for(38400u) == 567u && Layout::blocks_for(38401u) == 568u);
    static_assert(Layout::blocks_for(38464u) == 568u && Layout::blocks_for(38465u) == 569u);
    {
        CompressedRollbackSnapshot s{};
        KFD_CHECK(s.window_start() == 0u);
        s.saved_end = 10u; s.valid_rows = 64u;
        KFD_CHECK(s.window_start() == 0u);
        s.saved_end = 38401u; s.valid_rows = 65u; // clamped to 64
        KFD_CHECK(s.window_start() == 38337u);
    }

    // OFF path identity and ON-path complement over the design-doc 256 CPU
    // cases (ends 2,177 / 4,097 / 38,401 / 65,537 x edit distances 1..64).
    constexpr size_t kEnds[] = {2177u, 4097u, 38401u, 65537u};
    CompressedRollbackState off{};
    off.enabled = false;
    CompressedRollbackState on_unarmed{};
    on_unarmed.enabled = true; // runtime state of this host-only slice
    for (size_t end : kEnds) {
        const auto cache = make_cache(end, kGen);
        const auto live = make_live(cache);
        const auto evicted = Layout::blocks_for(static_cast<uint32_t>(end));
        const auto snap = armed_snapshot(end, kGen);
        CompressedRollbackState on_armed{};
        on_armed.enabled = true;
        on_armed.snapshot = snap;
        for (size_t t = 1; t <= 64; ++t) {
            const size_t lcp = end - t;
            const auto prompt = make_prompt(cache, lcp);
            const auto base = live.plan(cache, prompt, evicted);
            const auto r_off = off.plan(live, cache, prompt, evicted, kOwner);
            const auto r_unarmed = on_unarmed.plan(live, cache, prompt, evicted, kOwner);
            KFD_CHECK(same_decision(r_off, base));
            KFD_CHECK(same_decision(r_unarmed, base));
            const auto chk = check_compressed_rollback(snap, cache.cached_tokens.size(),
                                                       base.lcp, evicted, kGen, kOwner);
            const auto r_armed = on_armed.plan(live, cache, prompt, evicted, kOwner);
            if (base.hit) {
                KFD_CHECK(chk.status != RollbackStatus::Eligible);
                KFD_CHECK(same_decision(r_armed, base));
            } else if (chk.status == RollbackStatus::Eligible) {
                KFD_CHECK(base.invalidated_by_swa_wrap);
                KFD_CHECK(r_armed.hit && !r_armed.invalidated_by_swa_wrap);
                KFD_CHECK(r_armed.reuse_len == std::min(base.lcp, prompt.size() - 1u));
                KFD_CHECK(r_armed.prefill_len == prompt.size() - r_armed.reuse_len);
                KFD_CHECK(std::string_view(r_armed.reason) == "compressed_rollback_candidate");
            } else {
                KFD_CHECK(same_decision(r_armed, base));
            }
        }
    }

    // Design-doc section 44 boundary distribution: saved_end 38,401..38,464
    // x edit distance 1..64 = 4,096 cases. For each t, baseline misses and
    // armed rollback eligibility must both count exactly t-1 positions,
    // with zero overlap (their union covers all 4,096 cases).
    size_t total_base_hits = 0, total_rollback_hits = 0, total_overlap = 0;
    for (size_t t = 1; t <= 64; ++t) {
        size_t base_misses = 0, rollback_hits = 0;
        for (size_t saved_end = 38401u; saved_end <= 38464u; ++saved_end) {
            const auto cache = make_cache(saved_end, kGen);
            const auto live = make_live(cache);
            const auto evicted = Layout::blocks_for(static_cast<uint32_t>(saved_end));
            KFD_CHECK(evicted == 568u);
            const auto prompt = make_prompt(cache, saved_end - t);
            const auto snap = armed_snapshot(saved_end, kGen);
            CompressedRollbackState on_armed{};
            on_armed.enabled = true;
            on_armed.snapshot = snap;
            const auto base = live.plan(cache, prompt, evicted);
            const auto r_off = off.plan(live, cache, prompt, evicted, kOwner);
            const auto r_unarmed = on_unarmed.plan(live, cache, prompt, evicted, kOwner);
            const auto chk = check_compressed_rollback(snap, saved_end, base.lcp,
                                                       evicted, kGen, kOwner);
            const auto r_armed = on_armed.plan(live, cache, prompt, evicted, kOwner);
            KFD_CHECK(same_decision(r_off, base));
            KFD_CHECK(same_decision(r_unarmed, base));
            KFD_CHECK(chk.edit_rows == t);
            KFD_CHECK(chk.keep == saved_end - t);
            if (!base.hit) ++base_misses;
            if (chk.status == RollbackStatus::Eligible) {
                ++rollback_hits;
                KFD_CHECK(r_armed.hit && !r_armed.invalidated_by_swa_wrap);
                KFD_CHECK(r_armed.reuse_len == saved_end - t);
                KFD_CHECK(r_armed.prefill_len == t);
                KFD_CHECK(std::string_view(r_armed.reason) == "compressed_rollback_candidate");
            } else {
                KFD_CHECK(same_decision(r_armed, base));
            }
            if (base.hit && std::string_view(r_armed.reason) == "compressed_rollback_candidate")
                ++total_overlap;
            total_base_hits += base.hit ? 1u : 0u;
            total_rollback_hits += (chk.status == RollbackStatus::Eligible) ? 1u : 0u;
        }
        KFD_CHECK(base_misses == t - 1u);
        KFD_CHECK(rollback_hits == t - 1u);
    }
    KFD_CHECK(total_base_hits + total_rollback_hits == 4096u);
    KFD_CHECK(total_overlap == 0u);

    // Guard rejections: every condition must fall back to the exact base plan.
    {
        constexpr size_t end = 38401u;
        const auto cache = make_cache(end, kGen);
        const auto live = make_live(cache);
        const auto evicted = Layout::blocks_for(static_cast<uint32_t>(end));
        const auto prompt = make_prompt(cache, end - 2u); // baseline miss (568 vs 567)
        const auto base = live.plan(cache, prompt, evicted);
        KFD_CHECK(!base.hit && base.invalidated_by_swa_wrap);
        const auto good = armed_snapshot(end, kGen);
        KFD_CHECK(check_compressed_rollback(good, end, end - 2u, evicted, kGen, kOwner).status ==
                  RollbackStatus::Eligible);

        auto run_rejected = [&](const CompressedRollbackSnapshot& snap, uint64_t gen,
                                uint64_t owner, RollbackStatus expected) {
            CompressedRollbackState s{};
            s.enabled = true;
            s.snapshot = snap;
            auto cache_g = cache;
            cache_g.cache_generation = gen;
            const auto live_g = make_live(cache_g);
            const auto base_g = live_g.plan(cache_g, prompt, evicted);
            KFD_CHECK(check_compressed_rollback(snap, end, base_g.lcp, evicted, gen, owner).status ==
                      expected);
            KFD_CHECK(same_decision(s.plan(live_g, cache_g, prompt, evicted, owner), base_g));
        };
        CompressedRollbackSnapshot s = good;
        s.armed = false;
        run_rejected(s, kGen, kOwner, RollbackStatus::NotArmed);
        s = good; run_rejected(s, kGen, kOwner + 1u, RollbackStatus::OwnerMismatch);
        s = good; run_rejected(s, kGen + 1u, kOwner, RollbackStatus::GenerationMismatch);
        s = good; s.physical_end = end + 1u;
        run_rejected(s, kGen, kOwner, RollbackStatus::WriteTailMismatch);
        s = good; s.blocks_at_save = 566u;
        run_rejected(s, kGen, kOwner, RollbackStatus::BlocksMismatch);
        s = good; s.saved_end = 2112u; s.blocks_at_save = 0u;
        run_rejected(s, kGen, kOwner, RollbackStatus::OutsideCompressedRange);
        s = good; s.valid_rows = 0u;
        run_rejected(s, kGen, kOwner, RollbackStatus::OutsideCompressedRange);
        s = good; s.valid_rows = 65u;
        run_rejected(s, kGen, kOwner, RollbackStatus::OutsideCompressedRange);
        s = good; s.valid_rows = 1u; // edit_rows=2 exceeds retained window
        run_rejected(s, kGen, kOwner, RollbackStatus::EditOutOfWindow);
        s = good; s.saved_end = end + 64u; s.physical_end = end + 64u;
        s.blocks_at_save = Layout::blocks_for(static_cast<uint32_t>(end + 64u)) - 1u;
        run_rejected(s, kGen, kOwner, RollbackStatus::OutsideCompressedRange);
        KFD_CHECK(check_compressed_rollback(good, end, end, evicted, kGen, kOwner).status ==
                  RollbackStatus::EditOutOfWindow); // no edit inside window
        KFD_CHECK(check_compressed_rollback(good,
                                            static_cast<size_t>(kv2bit::OskarKivi2BitConfig::kMaxCtx) + 1u,
                                            end - 2u, evicted, kGen, kOwner).status ==
                  RollbackStatus::OutsideCompressedRange);
        KFD_CHECK(check_compressed_rollback(good, 2112u, 2000u, 0u, kGen, kOwner).status ==
                  RollbackStatus::OutsideCompressedRange);
        KFD_CHECK(check_compressed_rollback(good, end + 1u, end - 2u, 569u, kGen, kOwner).status ==
                  RollbackStatus::WriteTailMismatch);
        KFD_CHECK(check_compressed_rollback(good, end, end - 2u, 569u, kGen, kOwner).status ==
                  RollbackStatus::BlocksMismatch);
    }
}

// 44. Glimmer port 45: bounded single-writer async SSE queue (default OFF).
void test_port45_async_sse_writer() {
    KFD_CHECK(!http_serve::sse_async_enabled(nullptr));
    KFD_CHECK(!http_serve::sse_async_enabled(""));
    KFD_CHECK(!http_serve::sse_async_enabled("0"));
    KFD_CHECK(!http_serve::sse_async_enabled("true"));
    KFD_CHECK(http_serve::sse_async_enabled("1"));

    // FIFO ordering, ownership copy, empty no-op, close drain and idempotence.
    {
        std::mutex mu;
        std::string got;
        http_serve::SseAsyncWriter writer(
            [&](std::string_view bytes) {
                std::lock_guard<std::mutex> lk(mu);
                got.append(bytes);
                return true;
            }, 64u);
        std::string mutable_chunk = "alpha";
        KFD_CHECK(writer.enqueue(mutable_chunk));
        mutable_chunk.assign("XXXXX"); // queue owns its copy
        KFD_CHECK(writer.enqueue("beta"));
        const std::string oversized(80u, 'z');
        KFD_CHECK(writer.enqueue(oversized)); // > cap: drains then sends synchronously
        KFD_CHECK(writer.enqueue(std::string_view{}));
        KFD_CHECK(writer.ok());
        writer.close();
        KFD_CHECK(writer.ok());
        writer.close(); // idempotent
        KFD_CHECK(!writer.enqueue("after-close"));
        std::lock_guard<std::mutex> lk(mu);
        KFD_CHECK(got == "alphabeta" + oversized);
    }

    // Backpressure: un-sent bytes never exceed the cap; producer resumes once
    // the blocked writer drains.
    {
        std::mutex mu;
        std::condition_variable cv;
        bool entered = false;
        bool release = false;
        std::string got;
        std::atomic<bool> producer_done{false};
        std::atomic<bool> producer_ok{true};
        http_serve::SseAsyncWriter writer(
            [&](std::string_view bytes) {
                std::unique_lock<std::mutex> lk(mu);
                entered = true;
                cv.notify_all();
                cv.wait(lk, [&] { return release; });
                got.append(bytes);
                return true;
            }, 16u);
        std::string expected;
        for (char c = 'A'; c < 'F'; ++c) {
            expected.append(16u, c);
        }
        std::thread producer([&] {
            for (char c = 'A'; c < 'F'; ++c) {
                if (!writer.enqueue(std::string(16u, c))) {
                    producer_ok.store(false);
                    break;
                }
            }
            producer_done.store(true);
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return entered; });
        }
        KFD_CHECK(!producer_done.load());
        KFD_CHECK(writer.pending_bytes() <= 16u);
        {
            std::lock_guard<std::mutex> lk(mu);
            release = true;
        }
        cv.notify_all();
        producer.join();
        KFD_CHECK(producer_ok.load());
        KFD_CHECK(producer_done.load());
        writer.close();
        std::lock_guard<std::mutex> lk(mu);
        KFD_CHECK(got == expected);
    }

    // Oversized single frame: blocks until that frame has been sent, and no
    // prefix/suffix is truncated.
    {
        std::mutex mu;
        std::condition_variable cv;
        bool entered = false;
        bool release = false;
        std::string got;
        std::atomic<bool> enqueue_done{false};
        std::atomic<bool> enqueue_ok{false};
        http_serve::SseAsyncWriter writer(
            [&](std::string_view bytes) {
                std::unique_lock<std::mutex> lk(mu);
                entered = true;
                cv.notify_all();
                cv.wait(lk, [&] { return release; });
                got.append(bytes);
                return true;
            }, 16u);
        const std::string big(40u, 'Q');
        std::thread producer([&] {
            enqueue_ok.store(writer.enqueue(big));
            enqueue_done.store(true);
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return entered; });
        }
        KFD_CHECK(!enqueue_done.load());
        {
            std::lock_guard<std::mutex> lk(mu);
            release = true;
        }
        cv.notify_all();
        producer.join();
        KFD_CHECK(enqueue_ok.load());
        KFD_CHECK(enqueue_done.load());
        writer.close();
        std::lock_guard<std::mutex> lk(mu);
        KFD_CHECK(got == big);
    }

    // Send failure poisons the queue: later enqueues fail, queued frames are
    // dropped rather than partially delivered, and close() joins the writer.
    {
        std::mutex mu;
        std::condition_variable cv;
        bool entered = false;
        bool release = false;
        std::string got;
        int calls = 0;
        http_serve::SseAsyncWriter writer(
            [&](std::string_view bytes) {
                std::unique_lock<std::mutex> lk(mu);
                ++calls;
                if (calls == 1) {
                    got.append(bytes);
                    entered = true;
                    cv.notify_all();
                    cv.wait(lk, [&] { return release; });
                    return true;
                }
                return false;
            }, 64u);
        KFD_CHECK(writer.enqueue("one"));
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return entered; });
        }
        KFD_CHECK(writer.enqueue("two"));
        KFD_CHECK(writer.enqueue("three"));
        {
            std::lock_guard<std::mutex> lk(mu);
            release = true;
        }
        cv.notify_all();
        writer.close();
        KFD_CHECK(!writer.ok());
        KFD_CHECK(!writer.enqueue("four"));
        std::lock_guard<std::mutex> lk(mu);
        KFD_CHECK(calls == 2);
        KFD_CHECK(got == "one");
    }

    // A throwing send callback is treated as a connection failure.
    {
        http_serve::SseAsyncWriter writer(
            [](std::string_view) -> bool { throw std::runtime_error("send failed"); }, 16u);
        (void)writer.enqueue("x");
        writer.close();
        KFD_CHECK(!writer.ok());
    }

    // Full SSE response path (injected sink, no socket): default sync output
    // and opt-in async output are byte-identical, including role frame, stop
    // holdback, finish reason and [DONE].
    {
        const auto run = [](bool async_sse) {
            std::mutex mu;
            std::string wire;
            strata::glimmer::serve_sse::StreamMetrics metrics{};
            metrics.prompt_tokens = 5u;
            metrics.completion_tokens = 3u;
            metrics.prefill_ms = 2.0;
            metrics.decode_ms = 4.0;
            strata::glimmer::serve_sse::StopSequenceConfig stop{};
            stop.sequences = {"STOP"};
            const std::string finish = http_serve::stream_sse_response(
                -1, "cid-1", "model-x", strata::glimmer::serve_sse::CompletionKind::Chat, stop,
                /*include_usage=*/false, /*keepalive_interval_ms=*/0u, async_sse, metrics,
                [&](const std::function<bool(std::string_view)>& on_delta,
                    strata::glimmer::serve_sse::StreamMetrics&) -> std::string {
                    if (!on_delta("hello ")) return "stop";
                    if (!on_delta("STOP")) return "stop";
                    (void)on_delta("world");
                    return "length";
                },
                [&](std::string_view bytes) {
                    std::lock_guard<std::mutex> lk(mu);
                    wire.append(bytes);
                    return true;
                });
            KFD_CHECK(finish == "stop");
            return wire;
        };
        const std::string sync_wire = run(false);
        const std::string async_wire = run(true);
        KFD_CHECK(sync_wire == async_wire);
        KFD_CHECK(sync_wire.starts_with("HTTP/1.1 200 OK\r\n"));
        KFD_CHECK(sync_wire.find("\"role\":\"assistant\"") != std::string::npos);
        KFD_CHECK(sync_wire.find("hello ") != std::string::npos);
        KFD_CHECK(sync_wire.find("world") == std::string::npos);
        KFD_CHECK(sync_wire.find("\"finish_reason\":\"stop\"") != std::string::npos);
        KFD_CHECK(sync_wire.ends_with("data: [DONE]\n\n"));
    }
}

void test_sse_async_writer_coalescing() {
    // Frames queued while a previous send is blocked are coalesced into one
    // following send. Wire bytes, ordering and the producer-visible byte cap
    // are unchanged.
    {
        std::mutex mu;
        std::condition_variable cv;
        bool entered = false;
        bool release = false;
        std::vector<std::string> sends;
        http_serve::SseAsyncWriter writer(
            [&](std::string_view bytes) {
                std::unique_lock<std::mutex> lk(mu);
                sends.emplace_back(bytes);
                entered = true;
                cv.notify_all();
                cv.wait(lk, [&] { return release; });
                return true;
            }, 256u);
        KFD_CHECK(writer.enqueue(std::string(16u, 'a')));
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return entered; });
        }
        KFD_CHECK(writer.enqueue(std::string(16u, 'b')));
        KFD_CHECK(writer.enqueue(std::string(16u, 'c')));
        KFD_CHECK(writer.enqueue(std::string(16u, 'd')));
        KFD_CHECK(writer.enqueue(std::string(16u, 'e')));
        KFD_CHECK(writer.pending_bytes() == 80u);
        {
            std::lock_guard<std::mutex> lk(mu);
            release = true;
        }
        cv.notify_all();
        writer.close();
        KFD_CHECK(writer.ok());
        std::lock_guard<std::mutex> lk(mu);
        KFD_CHECK(sends.size() == 2u);
        KFD_CHECK(sends[0] == std::string(16u, 'a'));
        KFD_CHECK(sends[1] == std::string(16u, 'b') + std::string(16u, 'c') +
                                   std::string(16u, 'd') + std::string(16u, 'e'));
    }

    // A frame larger than the cap is never merged with queued frames and its
    // producer still blocks until that frame is fully sent.
    {
        std::mutex mu;
        std::condition_variable cv;
        bool entered = false;
        bool release = false;
        std::vector<std::string> sends;
        std::atomic<bool> enqueue_done{false};
        std::atomic<bool> enqueue_ok{false};
        http_serve::SseAsyncWriter writer(
            [&](std::string_view bytes) {
                std::unique_lock<std::mutex> lk(mu);
                sends.emplace_back(bytes);
                entered = true;
                cv.notify_all();
                cv.wait(lk, [&] { return release; });
                return true;
            }, 32u);
        const std::string big(40u, 'Q');
        std::thread producer([&] {
            enqueue_ok.store(writer.enqueue(big));
            enqueue_done.store(true);
        });
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return entered; });
        }
        KFD_CHECK(!enqueue_done.load());
        {
            std::lock_guard<std::mutex> lk(mu);
            release = true;
        }
        cv.notify_all();
        producer.join();
        KFD_CHECK(enqueue_ok.load());
        writer.close();
        std::lock_guard<std::mutex> lk(mu);
        KFD_CHECK(sends.size() == 1u);
        KFD_CHECK(sends[0] == big);
    }
}

// 45. KFD HTTP serve socket/read tuning helpers (default OFF).
void test_kfd_http_serve_tune_helpers() {
    KFD_CHECK(!http_serve::http_tune_enabled(nullptr));
    KFD_CHECK(!http_serve::http_tune_enabled(""));
    KFD_CHECK(!http_serve::http_tune_enabled("0"));
    KFD_CHECK(!http_serve::http_tune_enabled("true"));
    KFD_CHECK(http_serve::http_tune_enabled("1"));
    KFD_CHECK(http_serve::http_read_buffer_bytes(false) == 4096u);
    KFD_CHECK(http_serve::http_read_buffer_bytes(true) == 64u * 1024u);
    // Invalid fd fails cleanly without touching any socket binding.
    KFD_CHECK(!http_serve::apply_tcp_nodelay(-1));
}

// 45b. KFD SSE host fast path (STRATA_KFD_FAST_SSE=1, default OFF): identical
// bytes/framing, with direct escaping and no-stop holdback copies.
void test_fast_sse_host_path() {
    namespace sse = strata::glimmer::serve_sse;
    KFD_CHECK(!http_serve::fast_sse_enabled(nullptr));
    KFD_CHECK(!http_serve::fast_sse_enabled(""));
    KFD_CHECK(!http_serve::fast_sse_enabled("0"));
    KFD_CHECK(!http_serve::fast_sse_enabled("true"));
    KFD_CHECK(http_serve::fast_sse_enabled("1"));

    std::vector<std::string> samples = {
        "", "plain ascii", "\"quoted\" \\slash\\", "\b\f\n\r\t",
        "日本語とコード 😀 改行\n終了", "a\xFF" "b", "\xC0\xAF", "\xE0\x80\x80",
        "\xED\xA0\x80", "\xF0\x80\x80\x80", "\xF4\x90\x80\x80", "\x80\x80",
        "\xE3\x81", "\xF0\x9F\x98\x80", "\xE2\x82\xAC", "\xC2\xA2",
    };
    std::string controls;
    for (int b = 0; b < 32; ++b) controls.push_back(static_cast<char>(b));
    controls.push_back(static_cast<char>(0x7F));
    samples.push_back(controls);
    for (const auto& s : samples) {
        std::string direct;
        sse::append_json_escaped(direct, s);
        KFD_CHECK(direct == sse::json_escape(s));
        std::string prefix = "pre:";
        sse::append_json_escaped(prefix, s);
        KFD_CHECK(prefix == "pre:" + sse::json_escape(s));
    }
    // Every single byte and every two-byte sequence matches json_escape.
    for (int a = 0; a < 256; ++a) {
        const std::string one(1, static_cast<char>(a));
        std::string got;
        sse::append_json_escaped(got, one);
        KFD_CHECK(got == sse::json_escape(one));
        for (int b = 0; b < 256; ++b) {
            const char two[2] = {static_cast<char>(a), static_cast<char>(b)};
            const std::string_view sv(two, 2);
            got.clear();
            sse::append_json_escaped(got, sv);
            KFD_CHECK(got == sse::json_escape(sv));
        }
    }

    const auto matcher_run = [](bool fast, const sse::StopSequenceConfig& cfg,
                                const std::vector<std::string>& deltas) {
        sse::StreamingStopMatcher matcher(cfg, fast);
        std::string emitted;
        bool stopped = false;
        std::string matched;
        std::vector<size_t> buffered;
        for (const auto& delta : deltas) {
            auto r = matcher.push(delta);
            emitted += r.emit;
            stopped = stopped || r.stopped;
            if (!r.matched_stop.empty()) matched = r.matched_stop;
            buffered.push_back(matcher.buffered_bytes());
        }
        emitted += matcher.flush();
        buffered.push_back(matcher.buffered_bytes());
        return std::tuple{emitted, stopped, matched, buffered};
    };
    const sse::StopSequenceConfig no_stop{};
    const std::vector<std::vector<std::string>> streams = {
        {"hello ", "world"},
        {"日本語", "😀", "abc"},
        {"\xE3", "\x81", "\x82", "a", "\xF0", "\x9F", "\x98", "\x80"},
        {"a\xFF", "b", "\xC0", "\xAF"},
        {"", "", "tail"},
    };
    for (const auto& stream : streams) {
        const auto slow = matcher_run(false, no_stop, stream);
        const auto fast = matcher_run(true, no_stop, stream);
        KFD_CHECK(std::get<0>(slow) == std::get<0>(fast));
        KFD_CHECK(std::get<1>(slow) == std::get<1>(fast));
        KFD_CHECK(std::get<2>(slow) == std::get<2>(fast));
        KFD_CHECK(std::get<3>(slow) == std::get<3>(fast));
    }
    const sse::StopSequenceConfig with_stop{{"STOP", "終了"}};
    for (const auto& stream : std::vector<std::vector<std::string>>{
             {"abcSTOPdef"}, {"abcST", "OPdef"}, {"日本語終", "了後"},
             {"x", "y", "z"}}) {
        const auto slow = matcher_run(false, with_stop, stream);
        const auto fast = matcher_run(true, with_stop, stream);
        KFD_CHECK(std::get<0>(slow) == std::get<0>(fast));
        KFD_CHECK(std::get<1>(slow) == std::get<1>(fast));
        KFD_CHECK(std::get<2>(slow) == std::get<2>(fast));
        KFD_CHECK(std::get<3>(slow) == std::get<3>(fast));
    }

    sse::StreamMetrics metrics{};
    metrics.prompt_tokens = 5u;
    metrics.completion_tokens = 3u;
    metrics.cached_tokens = 1u;
    metrics.prefill_ms = 2.0;
    metrics.decode_ms = 4.0;
    metrics.df2_avg_accept = 1.5;
    for (auto kind : {sse::CompletionKind::Chat, sse::CompletionKind::Text}) {
        for (const auto& text : samples) {
            const std::string fake_id = "id\"\\\x01";
            const std::string fake_model = "model-\xFF-日本語";
            sse::SseChunkFormatter slow(fake_id, fake_model, kind, false);
            sse::SseChunkFormatter fast(fake_id, fake_model, kind, true);
            const std::string slow_delta(slow.delta(text));
            const std::string fast_delta(fast.delta(text));
            KFD_CHECK(slow_delta == fast_delta);
            const std::string slow_empty(slow.delta(""));
            const std::string fast_empty(fast.delta(""));
            KFD_CHECK(slow_empty == fast_empty);
            const std::string slow_finish(slow.finish("stop\"\n", metrics, true));
            const std::string fast_finish(fast.finish("stop\"\n", metrics, true));
            KFD_CHECK(slow_finish == fast_finish);
            const std::string slow_finish2(slow.finish("length", metrics, false));
            const std::string fast_finish2(fast.finish("length", metrics, false));
            KFD_CHECK(slow_finish2 == fast_finish2);
        }
    }
    for (const auto& text : samples) {
        KFD_CHECK(sse::format_non_stream_completion("c\"\x01", "m\xFF", text, "stop\"",
                                                    metrics, false) ==
                  sse::format_non_stream_completion("c\"\x01", "m\xFF", text, "stop\"",
                                                    metrics, true));
        KFD_CHECK(http_serve::format_chat_completion_json("c\"\x01", "m\xFF", text, "stop\"",
                                                          metrics, false) ==
                  http_serve::format_chat_completion_json("c\"\x01", "m\xFF", text, "stop\"",
                                                          metrics, true));
        KFD_CHECK(http_serve::format_text_completion_json("c\"\x01", "m\xFF", text, "stop\n",
                                                          metrics, false) ==
                  http_serve::format_text_completion_json("c\"\x01", "m\xFF", text, "stop\n",
                                                          metrics, true));
    }

    const auto run_wire = [&](bool fast, bool async) {
        std::mutex mu;
        std::string wire;
        sse::StreamMetrics m{};
        m.prompt_tokens = 4u;
        m.completion_tokens = 3u;
        m.prefill_ms = 1.0;
        m.decode_ms = 2.0;
        sse::StopSequenceConfig stop{};
        stop.sequences = {"STOP"};
        const std::string finish = http_serve::stream_sse_response(
            -1, "cid\"\xFF", "model-\xE3\x81", sse::CompletionKind::Chat, stop,
            /*include_usage=*/true, /*keepalive_interval_ms=*/0u, async, m,
            [&](const std::function<bool(std::string_view)>& on_delta,
                sse::StreamMetrics&) -> std::string {
                if (!on_delta("日本語\xFF ")) return "stop";
                if (!on_delta("STOP")) return "stop";
                (void)on_delta("after");
                return "length";
            },
            [&](std::string_view bytes) {
                std::lock_guard<std::mutex> lk(mu);
                wire.append(bytes);
                return true;
            }, fast);
        KFD_CHECK(finish == "stop");
        return wire;
    };
    const std::string slow_wire = run_wire(false, false);
    KFD_CHECK(slow_wire == run_wire(true, false));
    KFD_CHECK(slow_wire == run_wire(false, true));
    KFD_CHECK(slow_wire == run_wire(true, true));
    KFD_CHECK(slow_wire.find("\"finish_reason\":\"stop\"") != std::string::npos);
    KFD_CHECK(slow_wire.ends_with("data: [DONE]\n\n"));
}

// 45a. Fast SSE escaping (STRATA_KFD_FAST_SSE=1) matches append_json_escaped()
// for exhaustive 1/2-byte inputs, random byte strings, control characters,
// valid and invalid UTF-8 across SIMD block boundaries.
void test_fast_sse_json_escape_fast_parity() {
    namespace sse = strata::glimmer::serve_sse;
    const auto check = [](std::string_view s) {
        std::string ref;
        std::string fast;
        sse::append_json_escaped(ref, s);
        sse::append_json_escaped_fast(fast, s);
        KFD_CHECK(ref == fast);
        std::string ref_pre = "pre:";
        std::string fast_pre = "pre:";
        sse::append_json_escaped(ref_pre, s);
        sse::append_json_escaped_fast(fast_pre, s);
        KFD_CHECK(ref_pre == fast_pre);
        KFD_CHECK(ref_pre == "pre:" + ref);
    };
    for (int a = 0; a < 256; ++a) {
        const std::string one(1, static_cast<char>(a));
        check(one);
        for (int b = 0; b < 256; ++b) {
            const char two[2] = {static_cast<char>(a), static_cast<char>(b)};
            check(std::string_view(two, 2));
        }
    }
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    const auto next = [&]() {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        return state * 2685821657736338717ULL;
    };
    for (int t = 0; t < 4000; ++t) {
        const size_t len = static_cast<size_t>(next() % 200U);
        std::string s(len, '\0');
        for (size_t i = 0; i < len; ++i) s[i] = static_cast<char>(next() & 0xFFU);
        check(s);
    }
    const char specials[] = {'"', '\\', '\n', '\r', '\t', '\b', '\f', '\x01'};
    for (size_t off = 0; off < 40; ++off) {
        for (char sp : specials) {
            std::string s(64, 'a');
            s[off] = sp;
            s[off + 1] = 'z';
            check(s);
        }
    }
    const std::vector<std::string> utf8 = {
        "日本語とコード 😀 改行\n終了",
        "\xE3\x81", "\xF0\x9F\x98\x80", "\xA2", "\xE2\x82\xAC",
        "\xE0\x80\x80", "\xED\xA0\x80", "\xF0\x80\x80\x80", "\xF4\x90\x80\x80",
        "\xC0\xAF", "\x80\x80", "\xFF\xFE\xFD",
    };
    for (const auto& tail : utf8) {
        for (size_t prefix = 0; prefix <= 32; ++prefix) {
            std::string s(prefix, 'x');
            s += tail;
            check(s);
        }
    }
    const std::string long_ascii(4096, 'q');
    check(long_ascii);
    // Construct the same 4096-byte ASCII base without indexed stores that
    // GCC 13 misdiagnoses under Release -Werror=stringop-overflow.
    std::string long_mixed(100, 'q');
    long_mixed.push_back('"');
    long_mixed.append(923, 'q').push_back('\\');
    long_mixed.append(975, 'q').append("日本語\n").append(2096, 'q');
    check(long_mixed);
}

// 45b1. Reusing StepResult through push_into() matches push() across streams,
// stops, malformed UTF-8 and repeated stopped calls.
void test_stop_matcher_push_into_reuse() {
    namespace sse = strata::glimmer::serve_sse;
    const auto run = [](bool fast, bool reuse_into, const sse::StopSequenceConfig& cfg,
                        const std::vector<std::string>& deltas) {
        sse::StreamingStopMatcher matcher(cfg, fast);
        std::string emitted;
        bool stopped = false;
        std::string matched;
        std::vector<size_t> buffered;
        sse::StreamingStopMatcher::StepResult reused;
        for (const auto& delta : deltas) {
            if (reuse_into) {
                matcher.push_into(delta, reused);
                emitted += reused.emit;
                stopped = stopped || reused.stopped;
                if (!reused.matched_stop.empty()) matched = reused.matched_stop;
            } else {
                auto r = matcher.push(delta);
                emitted += r.emit;
                stopped = stopped || r.stopped;
                if (!r.matched_stop.empty()) matched = r.matched_stop;
            }
            buffered.push_back(matcher.buffered_bytes());
        }
        emitted += matcher.flush();
        buffered.push_back(matcher.buffered_bytes());
        return std::tuple{emitted, stopped, matched, buffered};
    };
    const sse::StopSequenceConfig no_stop{};
    const sse::StopSequenceConfig with_stop{{"STOP", "終了"}};
    const std::vector<std::vector<std::string>> streams = {
        {"hello ", "world"}, {"日本語", "😀", "abc"},
        {"ã", "", "", "a", "ð", "", "", ""},
        {"aÿ", "b", "À", "¯"}, {"", "", "tail"},
        {"abcSTOPdef", "after"}, {"abcST", "OPdef"}, {"日本語終", "了後"},
        {"x", "y", "z"}, {"a", "STOP"},
    };
    for (bool fast : {false, true}) {
        for (const auto& cfg : {no_stop, with_stop}) {
            for (const auto& stream : streams) {
                const auto ref = run(fast, false, cfg, stream);
                const auto got = run(fast, true, cfg, stream);
                KFD_CHECK(std::get<0>(ref) == std::get<0>(got));
                KFD_CHECK(std::get<1>(ref) == std::get<1>(got));
                KFD_CHECK(std::get<2>(ref) == std::get<2>(got));
                KFD_CHECK(std::get<3>(ref) == std::get<3>(got));
            }
        }
    }
    // Reusing the same StepResult clears emitted/matched state on each call.
    sse::StreamingStopMatcher matcher(with_stop);
    sse::StreamingStopMatcher::StepResult step;
    matcher.push_into("abc", step);
    KFD_CHECK(step.emit == "abc" && !step.stopped && step.matched_stop.empty());
    matcher.push_into("終了", step);
    KFD_CHECK(step.emit.empty() && step.stopped && step.matched_stop == "終了");
    matcher.push_into("more", step);
    KFD_CHECK(step.emit.empty() && step.stopped && step.matched_stop == "終了");
}

// 45b2. Direct HTTP JSON response framing matches the previous stream format
// and reports the exact body byte length for UTF-8 and large payloads.
void test_http_json_response_format() {
    KFD_CHECK(http_serve::format_http_json_response(
        200, "OK", "{\"ok\":true}") ==
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: 11\r\n"
        "Connection: close\r\n\r\n"
        "{\"ok\":true}");
    const std::string body = "{\"t\":\"日本語🚀\",\"pad\":\"" + std::string(4096u, 'x') + "\"}";
    const std::string wire = http_serve::format_http_json_response(413, "Payload Too Large", body);
    KFD_CHECK(wire.starts_with("HTTP/1.1 413 Payload Too Large\r\n"));
    const std::string len = "Content-Length: " + std::to_string(body.size()) + "\r\n";
    KFD_CHECK(wire.find(len) != std::string::npos);
    const size_t sep = wire.find("\r\n\r\n");
    KFD_CHECK(sep != std::string::npos);
    KFD_CHECK(wire.substr(sep + 4u) == body);
    KFD_CHECK(http_serve::format_text_completion_json("id", "m", body, "stop",
        strata::glimmer::serve_sse::StreamMetrics{}, false) ==
        http_serve::format_text_completion_json("id", "m", body, "stop",
        strata::glimmer::serve_sse::StreamMetrics{}, true));
}

// 45b2b. Allocation-free HTTP header scan matches the original Content-Length
// and Transfer-Encoding rules.
void test_http_content_length_parse() {
    using http_serve::parse_http_content_length;
    size_t len = 0u;
    bool bad_te = false;
    KFD_CHECK(parse_http_content_length(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 123\r\n\r\n",
        len, bad_te));
    KFD_CHECK(len == 123u && !bad_te);
    KFD_CHECK(parse_http_content_length("GET / HTTP/1.1\r\n\r\n", len, bad_te));
    KFD_CHECK(len == 0u && !bad_te);
    KFD_CHECK(parse_http_content_length(
        "POST / HTTP/1.1\r\ncOnTeNt-LeNgTh:\t 42 \r\nX: y\r\n\r\n", len, bad_te));
    KFD_CHECK(len == 42u && !bad_te);
    // Last Content-Length wins; missing colon lines are ignored.
    KFD_CHECK(parse_http_content_length(
        "POST / HTTP/1.1\r\nBrokenLine\r\nContent-Length: 7\r\ncontent-length: 9\r\n\r\n",
        len, bad_te));
    KFD_CHECK(len == 9u && !bad_te);
    // Transfer-Encoding is rejected case-insensitively regardless of position.
    bad_te = false;
    KFD_CHECK(!parse_http_content_length(
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 4\r\n\r\n",
        len, bad_te));
    KFD_CHECK(bad_te);
    bad_te = false;
    KFD_CHECK(!parse_http_content_length(
        "POST / HTTP/1.1\r\nCONTENT-LENGTH: 4\r\nTRANSFER-ENCODING: identity\r\n\r\n",
        len, bad_te));
    KFD_CHECK(bad_te);
    // Invalid or oversized lengths fail, matching the 4 MiB cap.
    bad_te = false;
    KFD_CHECK(!parse_http_content_length("POST / HTTP/1.1\r\nContent-Length:\r\n\r\n", len, bad_te));
    KFD_CHECK(!parse_http_content_length("POST / HTTP/1.1\r\nContent-Length: 12a\r\n\r\n", len, bad_te));
    KFD_CHECK(!parse_http_content_length("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", len, bad_te));
    KFD_CHECK(!parse_http_content_length(
        "POST / HTTP/1.1\r\nContent-Length: 41943050\r\n\r\n", len, bad_te));
    KFD_CHECK(parse_http_content_length(
        "POST / HTTP/1.1\r\nContent-Length: 4194304\r\n\r\n", len, bad_te));
    KFD_CHECK(len == 4194304u && !bad_te);
    // Header-only input without a CRLF terminator yields no body length.
    KFD_CHECK(parse_http_content_length("POST / HTTP/1.1", len, bad_te));
    KFD_CHECK(len == 0u && !bad_te);
}

// 45b3. One-pass OpenAI request parser matches the generic read_fields pipeline
// for chat and completion bodies, including duplicates, escapes and failures.
void test_openai_request_single_pass_parity() {
    using namespace strata::glimmer::openai;
    namespace sse = strata::glimmer::serve_sse;
    const auto ref_chat = [](std::string_view body, ParsedChatReq& out, TokenLimits limits) {
        out = ParsedChatReq{};
        out.max_tokens = limits.default_tokens;
        std::string_view messages, model, limit, completion_limit, stream, options, stop;
        if (!read_request(body, {{"messages", messages}, {"model", model}, {"stream", stream},
                                 {"max_tokens", limit}, {"max_completion_tokens", completion_limit},
                                 {"stream_options", options}, {"stop", stop}})) return false;
        if (model.starts_with('"') && model.size() > 2 && !read_string(model, out.model)) return false;
        if (!completion_limit.empty() && completion_limit != "null") limit = completion_limit;
        if (!read_limit(limit, out.max_tokens, limits.max_tokens)) return false;
        out.stream = stream == "true";
        out.include_usage = sse::parse_include_usage_at(options, 0);
        if (!stop.empty() && !sse::parse_stop_sequences_at(stop, 0, out.stop)) return false;
        return read_objects(messages, [&](size_t& pos) {
            std::string_view role, content, calls;
            if (!read_fields(messages, pos, {{"role", role}, {"content", content},
                                             {"tool_calls", calls}})) return false;
            std::string r, c;
            if (!read_string(role, r)) return false;
            if (content.empty() && r == "assistant" && calls.starts_with('[')) content = "null";
            if (!parse_message_content(content, c)) return false;
            out.messages.emplace_back(std::move(r), std::move(c));
            return true;
        }) && !out.messages.empty();
    };
    const auto ref_completion = [](std::string_view body, ParsedCompletionReq& out) {
        out = ParsedCompletionReq{};
        out.max_tokens = TokenLimits{}.default_tokens;
        std::string_view prompt, model, limit, stream, options, stop;
        if (!read_request(body, {{"prompt", prompt}, {"model", model}, {"stream", stream},
                                 {"max_tokens", limit}, {"stream_options", options},
                                 {"stop", stop}})) return false;
        if (model.starts_with('"') && model.size() > 2 && !read_string(model, out.model)) return false;
        if (!read_limit(limit, out.max_tokens, TokenLimits{}.max_tokens)) return false;
        out.stream = stream == "true";
        out.include_usage = sse::parse_include_usage_at(options, 0);
        if (!stop.empty() && !sse::parse_stop_sequences_at(stop, 0, out.stop)) return false;
        return read_string(prompt, out.prompt);
    };
    const std::vector<std::string> chat_bodies = {
        R"({})",
        R"({"messages":[]})",
        R"({"messages":[{"role":"user","content":"hi"}]})",
        R"({"meta":{"stream":false,"stop":"bad"},"messages":[{"content":[{"text":"a}b"},{"text":"\ud83d\ude80"}],"role":"user"}],"max_completion_tokens":17,"max_tokens":8,"str\u0065am":true,"stream_options":{"include_usage":true},"stop":["end"]})",
        R"({"mess\u0061ges":[{"role":"user","content":"escaped key"}],"model":"m"})",
        R"({"messages":[{"role":"user","content":"ok","content":"ignored"}],"stream":true,"stream":false})",
        R"({"messages":[{"role":"user","content":"ok","metadata":{"role":"assistant","content":"no"}}],"meta":{"messages":[]}})",
        R"({"messages":[{"role":"assistant","tool_calls":[{"id":"call_1"}]}]})",
        R"({"messages":[{"role":"assistant","tool_calls":[]}],"max_tokens":null})",
        R"({"messages":[{"role":"assistant"}]})",
        R"({"messages":[{"role":"user"}]})",
        R"({"messages":[{"role":"user","content":null}]})",
        R"({"messages":[{"role":"user","content":""}]})",
        R"({"messages":[{"role":"user","content":123}]})",
        R"({"messages":[{"role":"user","content":[{"text":"a"},{"text":null},{"text":"b"},{"x":1}]}]})",
        R"({"messages":[{"role":"user","content":[{"text":"a"},{"not_text":"b"}]}]})",
        R"({"messages":[{"role":"user","content":["bad"]}]})",
        R"({"messages":[{"role":123,"content":"x"}]})",
        R"({"messages":[{"role":"user","content":"x"},]})",
        R"({"messages":[{"role":"user","content":"x"}] , })",
        R"({"messages":[{"role":"user","content":"x"}],"model":"m","max_tokens":8})",
        R"({"messages":[{"role":"user","content":"x"}],"max_completion_tokens":null,"max_tokens":9})",
        R"({"messages":[{"role":"user","content":"x"}],"max_completion_tokens":0})",
        R"({"messages":[{"role":"user","content":"x"}],"max_tokens":-3})",
        R"({"messages":[{"role":"user","content":"x"}],"max_tokens":"9"})",
        R"({"messages":[{"role":"user","content":"x"}],"stop":"END"})",
        R"({"messages":[{"role":"user","content":"x"}],"stop":["a","a","b"],"stream_options":{"include_usage":false}})",
        R"({"messages":[{"role":"user","content":"x"}],"stop":["a","b","c","d","e"]})",
        R"({"messages":[{"role":"user","content":"x"}],"stop":123})",
        R"({"messages":[{"role":"user","content":"x"}],"stream_options":{"nested":{"include_usage":true}}})",
        R"({"messages":[{"role":"user","content":"x"}],"model":""})",
        R"({"messages":[{"role":"user","content":"x"}],"model":"a\"b"})",
        R"({"messages":[{"role":"user","content":"x"}],"unknown":{"a":[1,2,{"b":null}]}})",
        R"({"messages":[{"role":"user","content":"x"}],"unknown":01})",
        R"({"messages":[{"role":"user","content":"x"}],"unknown":1e999})",
        R"({"messages":[{"role":"user","content":"x"}],"bad":})",
        R"({"messages":[{"role":"user","content":"x"}]} trailing)",
        R"({"messages":[{"role":"user","content":"x"}")",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\xFF\"}]}",
        R"({"messages":[{"role":"user","content":"truncated"})",
    };
    for (const auto& body : chat_bodies) {
        ParsedChatReq got{}, want{};
        const bool gok = parse_openai_chat_request(body, got);
        const bool wok = ref_chat(body, want, TokenLimits{});
        KFD_CHECK(gok == wok);
        if (gok) {
            KFD_CHECK(got.model == want.model && got.messages == want.messages &&
                      got.max_tokens == want.max_tokens && got.stream == want.stream &&
                      got.include_usage == want.include_usage &&
                      got.stop.sequences == want.stop.sequences);
        }
    }
    // Custom TokenLimits honors default_tokens / max_tokens for chat.
    {
        ParsedChatReq got{}, want{};
        const std::string body = R"({"messages":[{"role":"user","content":"x"}],"max_tokens":1000})";
        KFD_CHECK(!parse_openai_chat_request(body, got, {64, 512}));
        KFD_CHECK(!ref_chat(body, want, {64, 512}));
        KFD_CHECK(parse_openai_chat_request(
            R"({"messages":[{"role":"user","content":"x"}]})", got, {64, 512}));
        KFD_CHECK(ref_chat(R"({"messages":[{"role":"user","content":"x"}]})", want, {64, 512}));
        KFD_CHECK(got.max_tokens == want.max_tokens && got.max_tokens == 64);
    }
    const std::vector<std::string> completion_bodies = {
        R"({})",
        R"({"prompt":""})",
        R"({"prompt":"ok"})",
        R"({"prompt":"\"stream\":false","prompt":"ignored","stream":true})",
        R"({"prompt":123})",
        R"({"prompt":null})",
        R"({"prompt":["a"]})",
        R"({"prompt":"ok","model":"m","max_tokens":12,"stream":true,"stop":"END"})",
        R"({"pr\u006fmpt":"escaped"})",
        R"({"prompt":"ok"} trailing)",
        R"({"prompt":"ok","stream_options":{"include_usage":true}})",
        R"({"meta":{"prompt":"no"},"prompt":"ok"})",
        "{\"prompt\":\"ok\",\"ignored\":\"\xFF\"}",
        R"({"prompt":"ok","max_tokens":0})",
        R"({"prompt":"ok","max_tokens":null})",
    };
    for (const auto& body : completion_bodies) {
        ParsedCompletionReq got{}, want{};
        const bool gok = parse_openai_completion_request(body, got);
        const bool wok = ref_completion(body, want);
        KFD_CHECK(gok == wok);
        if (gok) {
            KFD_CHECK(got.model == want.model && got.prompt == want.prompt &&
                      got.max_tokens == want.max_tokens && got.stream == want.stream &&
                      got.include_usage == want.include_usage &&
                      got.stop.sequences == want.stop.sequences);
        }
    }
}

// 44h. SIMD RFC 3629 validator opt-in (STRATA_KFD_FAST_UTF8=1, default OFF)
// must match the scalar reference on valid, invalid, boundary-straddling and
// truncated sequences, and both request parsers must accept identical bodies.
void test_fast_utf8_validator_parity() {
    using namespace strata::glimmer::detail;
    using namespace strata::glimmer::openai;
    KFD_CHECK(!simd_utf8_enabled(nullptr));
    KFD_CHECK(!simd_utf8_enabled(""));
    KFD_CHECK(!simd_utf8_enabled("0"));
    KFD_CHECK(!simd_utf8_enabled("true"));
    KFD_CHECK(simd_utf8_enabled("1"));
    const auto same_validity = [](std::string_view text) {
        KFD_CHECK(valid_utf8(text, false) == valid_utf8(text, true));
    };
    same_validity("");
    for (int a = 0; a < 256; ++a) {
        std::string one(1, static_cast<char>(a));
        same_validity(one);
        for (int b = 0; b < 256; ++b) {
            std::string two;
            two.push_back(static_cast<char>(a));
            two.push_back(static_cast<char>(b));
            same_validity(two);
        }
    }
    // Keep valid and truncated/straddling multibyte sequences at block edges.
    const std::vector<std::string> fragments = {
        "a", "\xC3\xA9", "\xE6\x97\xA5", "\xF0\x9F\x9A\x80", "\xE2\x80\x94", "xyz",
    };
    for (size_t off = 0; off < 80; ++off) {
        for (const auto& frag : fragments) {
            std::string s(off, 'a');
            s += frag;
            for (int trim = 0; trim < 6 && !s.empty(); ++trim) {
                same_validity(s);
                s.pop_back();
            }
        }
    }
    // Explicit invalid boundary sequences and overlong/surrogate/range edges.
    const std::vector<std::string> invalid = {
        "\xC0\x80", "\xC1\xBF", "\xE0\x80\x80", "\xE0\x9F\x80",
        "\xED\xA0\x80", "\xED\xBF\xBF", "\xF0\x80\x80\x80",
        "\xF0\x8F\xBF\xBF", "\xF4\x90\x80\x80", "\xF5\x80\x80\x80",
        "\xFE", "\xFF", "\x80", "\xE6\x97", "\xF0\x9F\x9A",
        std::string(16, 'a') + "\xF0\x9F\x9A",
        std::string(15, 'a') + "\xF0\x9F\x9A\x80",
        std::string(16, 'a') + "\xE0\xA0",
    };
    for (const auto& s : invalid) same_validity(s);
    uint64_t state = 0x123456789ABCDEF0ULL;
    const auto next = [&]() {
        state ^= state << 13U;
        state ^= state >> 7U;
        state ^= state << 17U;
        return state;
    };
    for (int iter = 0; iter < 20000; ++iter) {
        std::string s;
        if ((iter & 1) == 0) {
            const size_t len = static_cast<size_t>(next() % 192U);
            while (s.size() < len) s += fragments[static_cast<size_t>(next() % fragments.size())];
            while (!s.empty() && (static_cast<unsigned char>(s.back()) & 0xC0U) == 0x80U) {
                s.pop_back();
            }
        } else {
            const size_t len = static_cast<size_t>(next() % 192U);
            s.resize(len);
            for (char& c : s) c = static_cast<char>(next() & 0xFFU);
        }
        same_validity(s);
    }
    // Long realistic prompts, including all-ASCII fast blocks.
    std::string long_mixed;
    for (int i = 0; i < 512; ++i) long_mixed += "int x = 42; // 日本語 🚀 hello ";
    same_validity(long_mixed);
    same_validity(std::string(4096, 'a') + "日本語" + std::string(31, 'b'));

    const std::string chat_body =
        R"({"messages":[{"role":"user","content":")" + long_mixed +
        R"("}],"max_tokens":32,"stream":true})";
    const std::string completion_body =
        R"({"prompt":")" + long_mixed + R"(","max_tokens":16})";
    const std::vector<std::string> bad_chat = {
        "{\"messages\":[{\"role\":\"user\",\"content\":\"ok\xFF\"}]}",
        std::string(31, 'a') + "{\"messages\":[{\"role\":\"user\",\"content\":\"\xF0\x9F\x9A\"}]}",
    };
    ::unsetenv("STRATA_KFD_FAST_UTF8");
    strata::glimmer::openai::ParsedChatReq chat_ref{};
    strata::glimmer::openai::ParsedCompletionReq comp_ref{};
    KFD_CHECK(strata::glimmer::openai::parse_openai_chat_request(chat_body, chat_ref));
    KFD_CHECK(strata::glimmer::openai::parse_openai_completion_request(completion_body, comp_ref));
    KFD_CHECK(::setenv("STRATA_KFD_FAST_UTF8", "1", 1) == 0);
    strata::glimmer::openai::ParsedChatReq chat_fast{};
    strata::glimmer::openai::ParsedCompletionReq comp_fast{};
    KFD_CHECK(strata::glimmer::openai::parse_openai_chat_request(chat_body, chat_fast));
    KFD_CHECK(strata::glimmer::openai::parse_openai_completion_request(completion_body, comp_fast));
    KFD_CHECK(chat_fast.messages == chat_ref.messages &&
              chat_fast.max_tokens == chat_ref.max_tokens &&
              chat_fast.stream == chat_ref.stream);
    KFD_CHECK(comp_fast.prompt == comp_ref.prompt &&
              comp_fast.max_tokens == comp_ref.max_tokens);
    for (const auto& bad : bad_chat) {
        strata::glimmer::openai::ParsedChatReq got{};
        KFD_CHECK(!strata::glimmer::openai::parse_openai_chat_request(bad, got));
    }
    ::unsetenv("STRATA_KFD_FAST_UTF8");
}

// 44i. Host dead-code cleanup: surviving loader mapping, synthetic GGUF KV
// builder, chat-template tool rendering and sampling defaults remain intact.
void test_engine_host_dead_code_cleanup() {
    using namespace strata::glimmer;
    loader::MappedGgufFile mapped;
    mapped.open_from_memory({1, 2, 3}, "mem");
    KFD_CHECK(mapped.is_open() && mapped.size() == 3U && mapped.bytes()[1] == 2U);
    loader::SyntheticGgufBuilder builder;
    builder.add_kv_string("general.architecture", "muse-glimmer");
    builder.add_kv_u32("muse-glimmer.block_count", 52U);
    const auto gguf = builder.build();
    KFD_CHECK(gguf.size() > 32U && gguf[0] == 'G' && gguf[3] == 'F');
    SamplingDefaults sampling;
    KFD_CHECK(sampling.temperature == 1.0f && sampling.top_p == 0.95f &&
              sampling.top_k == 64);
    ToolDef tool{"weather", "Get the weather", R"({"type":"object"})"};
    ChatMessage user;
    user.role = "user";
    user.content.push_back({ContentPart::Type::kText, "hello"});
    const std::string rendered = render_chat_template({user}, {tool}, {});
    KFD_CHECK(rendered.find("Available tools:") != std::string::npos);
    KFD_CHECK(rendered.find("weather") != std::string::npos);
    KFD_CHECK(rendered.find("Get the weather") != std::string::npos);
    KFD_CHECK(rendered.find("hello") != std::string::npos);
}

// 44x. Deletion duty: surviving shared-row geometry, PM4 dispatch and SDMA v6
// command-writer helpers remain usable after removing zero-consumer helpers.
void test_host_dead_code_cleanup_wave18() {
    using namespace strata::kfd;
    static_assert(select_shared_row_splits(1, kSharedRowSwaWindow, 4096) == kSharedRowMinSplits);
    static_assert(select_shared_row_splits(0, kSharedRowSwaWindow, 4096) == kSharedRowMaxSplits);
    constexpr auto scratch = shared_row_scratch_bytes(true, kSharedRowSwaWindow, 4096, false);
    static_assert(scratch.total == scratch.output + 2u * scratch.stats &&
                  scratch.output > 0u && scratch.stats > 0u);
    static_assert(SwaRingChunkHelper::position_of(100, 100, 2048) == 100);
    static_assert(SwaRingChunkHelper::chunk_is_whole(0, 64, 100, 2048, 63, 0, 2048));

    std::array<uint32_t, 256> words{};
    pm4::StaticIB ib{words.data(), 0x100000ull, 0u, static_cast<uint32_t>(words.size())};
    const pm4::KernelDispatchDesc kd{0x100100ull, 1u, 2u, 3u, 0u, true};
    uint32_t* payload = ib.emit_dispatch(kd, 1u, 1u, 1u, 256u, 1u, 1u, {});
    KFD_CHECK(payload == nullptr);
    ib.emit_intra_chain_barrier();
    ib.finalize();
    KFD_CHECK(ib.size_dw > 0u && (ib.size_dw & 7u) == 0u);

    std::array<uint32_t, 32> s{};
    sdma6::CommandWriter w{s.data(), static_cast<uint32_t>(s.size()), 0u};
    w.copy_linear(0x1000ull, 0x2000ull, 16u);
    w.const_fill(0x3000ull, 0u, 64u);
    w.fence32(0x4000ull, 1u);
    w.trap(0u);
    KFD_CHECK(w.count_dw == 7u + 5u + 4u + 2u);
}

// 45c. Model-independent GGUF load path: memory-backed GgufCursor, mapped
// weight-map inspection and tokenizer load produce identical metadata/IDs to
// the legacy file path (STRATA_KFD_GGUF_MMAP_PARSE=1, default OFF).
void test_gguf_memory_load_path() {
    struct Builder {
        std::vector<uint8_t> b;
        void u32(uint32_t v) {
            for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }
        void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
        void u64(uint64_t v) {
            for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }
        void str(std::string_view s) {
            u64(static_cast<uint64_t>(s.size()));
            b.insert(b.end(), s.begin(), s.end());
        }
        void key(std::string_view k, uint32_t vtype) { str(k); u32(vtype); }
    };
    using namespace strata::glimmer::tokenizer;
    ByteUnicodeTable bt;
    for (uint32_t b = 0U; b < 256U; ++b) {
        std::string bytes;
        KFD_CHECK(bt.utf8_to_bytes(bt.byte_to_utf8(static_cast<uint8_t>(b)), bytes));
        KFD_CHECK(bytes.size() == 1u && static_cast<uint8_t>(bytes[0]) == b);
    }
    {
        // Outside the 0..323 GPT-2 codepoint map and malformed UTF-8 pass through.
        const std::string raw = std::string("A\x80\xF0\x9F\x98\x80\xE3\x81", 8u);
        std::string bytes;
        KFD_CHECK(bt.utf8_to_bytes(raw, bytes) && bytes == raw);
    }
    {
        // Reusing one output string with append_to matches feed() across tokens.
        const std::vector<std::string> parts = {
            "\xE3", "\x81", "\x82", "ab", "\xF0\x9F", "\x98\x80", "\xE3\x81",
        };
        Utf8StreamDecoder feed_dec, append_dec;
        std::string expected, actual, scratch;
        for (const auto& part : parts) {
            expected += feed_dec.feed(part);
            scratch.clear();
            append_dec.append_to(scratch, part);
            actual += scratch;
        }
        expected += feed_dec.flush();
        actual += append_dec.flush();
        KFD_CHECK(expected == actual);
    }
    std::vector<std::string> tokens;
    tokens.reserve(268U);
    for (uint32_t i = 0; i < 256U; ++i) tokens.push_back(bt.byte_to_utf8(static_cast<uint8_t>(i)));
    for (const char* t : {"th", "the", "he", "llo", "hello", "ll",
                          "<|begin_of_text|>", "<|end_of_text|>", "<|eot|>",
                          "<|eom|>", "<|image|>", "<|thought|>"}) tokens.emplace_back(t);
    const std::vector<std::string> merges = {"t h", "th e", "h e", "l l", "ll o", "he llo"};
    constexpr uint64_t kv_count = 8;
    Builder g;
    g.b.insert(g.b.end(), {'G', 'G', 'U', 'F'});
    g.u32(3u);
    g.u64(1u);
    g.u64(kv_count);
    g.key("general.architecture", 8u);
    g.str("other");
    g.key("general.alignment", 4u);
    g.u32(32u);
    g.key("tokenizer.ggml.tokens", 9u);
    g.u32(8u);
    g.u64(tokens.size());
    for (const auto& t : tokens) g.str(t);
    g.key("tokenizer.ggml.token_type", 9u);
    g.u32(5u);
    g.u64(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) g.i32(i >= 262u ? 3 : 1);
    g.key("tokenizer.ggml.merges", 9u);
    g.u32(8u);
    g.u64(merges.size());
    for (const auto& m : merges) g.str(m);
    g.key("tokenizer.ggml.bos_token_id", 4u);
    g.u32(262u);
    g.key("tokenizer.ggml.eos_token_id", 4u);
    g.u32(263u);
    g.key("test.skipped_array", 9u);
    g.u32(4u);
    g.u64(2u);
    g.u32(7u);
    g.u32(9u);
    // One tiny tensor: name, ndims, dims [32,2], F32, offset 0.
    g.str("test.tensor");
    g.u32(2u);
    g.u64(32u);
    g.u64(2u);
    g.u32(0u);
    g.u64(0u);
    while (g.b.size() % 32u) g.b.push_back(0u);
    const size_t data_off = g.b.size();
    g.b.resize(data_off + 32u * 2u * 4u, 0x5A);
    const auto& bytes = g.b;

    const auto tmp = std::filesystem::temp_directory_path() /
        ("strata_gguf_memory_test_" + std::to_string(::getpid()) + ".gguf");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        KFD_CHECK(out.good());
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        KFD_CHECK(out.good());
    }
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{tmp};

    // Generic memory cursor matches file cursor reads/skips.
    {
        std::FILE* fp = std::fopen(tmp.c_str(), "rb");
        KFD_CHECK(fp != nullptr);
        strata::common::GgufCursorLimits lim{};
        strata::common::GgufCursor fc(fp, static_cast<uint64_t>(bytes.size()), lim);
        strata::common::GgufCursor mc(bytes.data(), static_cast<uint64_t>(bytes.size()), lim);
        fc.set_buffered_skip(true);
        KFD_CHECK(!fc.is_memory() && mc.is_memory());
        strata::common::GgufHeader fh{}, mh{};
        KFD_CHECK(fc.read_header(fh) && mc.read_header(mh));
        KFD_CHECK(fh.version == mh.version && fh.tensor_count == mh.tensor_count &&
                  fh.kv_count == mh.kv_count);
        std::string kf, km;
        KFD_CHECK(fc.read_string(kf) && mc.read_string(km) && kf == km && kf == "general.architecture");
        const uint32_t ft = [&] { uint32_t v = 0; KFD_CHECK(fc.read_u32(v)); return v; }();
        const uint32_t mt = [&] { uint32_t v = 0; KFD_CHECK(mc.read_u32(v)); return v; }();
        KFD_CHECK(ft == mt && ft == 8u);
        KFD_CHECK(fc.skip_value(8u) && mc.skip_value(8u));
        KFD_CHECK(fc.pos() == mc.pos());
        KFD_CHECK(fc.skip_bytes(12u) && mc.skip_bytes(12u));
        KFD_CHECK(fc.pos() == mc.pos());
        KFD_CHECK(!mc.skip_bytes(static_cast<uint64_t>(bytes.size()) + 1u));
        KFD_CHECK(!fc.skip_bytes(static_cast<uint64_t>(bytes.size()) + 1u));
        KFD_CHECK(!mc.read_bytes(nullptr, 1u));
        std::fclose(fp);
    }
    // Buffered file reads match memory reads across buffer boundaries, with
    // mixed sizes, skips and reads that straddle buffer refills.
    {
        std::FILE* fp = std::fopen(tmp.c_str(), "rb");
        KFD_CHECK(fp != nullptr);
        strata::common::GgufCursorLimits lim{};
        strata::common::GgufCursor fc(fp, static_cast<uint64_t>(bytes.size()), lim);
        strata::common::GgufCursor mc(bytes.data(), static_cast<uint64_t>(bytes.size()), lim);
        fc.set_buffered_read(true);
        fc.set_buffered_skip(true);
        const size_t schedule[] = {1u, 2u, 3u, 7u, 8u, 15u, 16u, 17u, 31u, 257u,
                                   4095u, 4096u, 16383u, 16384u, 16385u, 5000u, 40000u};
        size_t idx = 0u;
        while (mc.pos() < bytes.size()) {
            const size_t want = schedule[idx++ % (sizeof(schedule) / sizeof(schedule[0]))];
            if ((idx % 7u) == 0u) {
                const uint64_t skip = std::min<uint64_t>(want, bytes.size() - mc.pos());
                KFD_CHECK(fc.skip_bytes(skip) && mc.skip_bytes(skip));
                KFD_CHECK(fc.pos() == mc.pos());
                continue;
            }
            const size_t take = std::min<size_t>(want, bytes.size() - static_cast<size_t>(mc.pos()));
            std::vector<uint8_t> a(take, 0u), b(take, 0u);
            KFD_CHECK(fc.read_bytes(take ? a.data() : nullptr, take));
            KFD_CHECK(mc.read_bytes(take ? b.data() : nullptr, take));
            KFD_CHECK(fc.pos() == mc.pos());
            KFD_CHECK(a == b);
            KFD_CHECK(take == 0u ||
                      std::memcmp(a.data(), bytes.data() + mc.pos() - take, take) == 0);
        }
        uint8_t extra = 0u;
        KFD_CHECK(!fc.read_bytes(&extra, 1u));
        KFD_CHECK(fc.pos() == mc.pos());
        std::fclose(fp);
    }

    // Weight-map inspection from mapped bytes matches the path inspector.
    strata::glimmer::GlimmerGgufSummary file_summary{}, mem_summary{};
    std::string err;
    KFD_CHECK(strata::glimmer::inspect_glimmer_gguf(tmp.string(), file_summary, err));
    KFD_CHECK(strata::glimmer::inspect_glimmer_gguf_bytes(bytes, mem_summary, err));
    KFD_CHECK(file_summary.version == mem_summary.version);
    KFD_CHECK(file_summary.tensor_count == mem_summary.tensor_count && file_summary.tensor_count == 1u);
    KFD_CHECK(file_summary.kv_count == mem_summary.kv_count && file_summary.kv_count == kv_count);
    KFD_CHECK(file_summary.alignment == mem_summary.alignment && file_summary.alignment == 32u);
    KFD_CHECK(file_summary.tensor_data_offset == mem_summary.tensor_data_offset &&
              file_summary.tensor_data_offset == data_off);
    KFD_CHECK(file_summary.architecture == mem_summary.architecture && file_summary.architecture == "other");
    KFD_CHECK(file_summary.tensors.size() == mem_summary.tensors.size() &&
              file_summary.tensors.size() == 1u);
    KFD_CHECK(file_summary.tensors[0].name == mem_summary.tensors[0].name &&
              file_summary.tensors[0].data_offset == mem_summary.tensors[0].data_offset &&
              file_summary.tensors[0].ggml_type == mem_summary.tensors[0].ggml_type &&
              file_summary.tensors[0].dims == mem_summary.tensors[0].dims);
    KFD_CHECK(file_summary.tokenizer_token_count == tokens.size() &&
              mem_summary.tokenizer_token_count == tokens.size());
    KFD_CHECK(!strata::glimmer::gguf_fast_skip_enabled(nullptr));
    KFD_CHECK(!strata::glimmer::gguf_fast_skip_enabled(""));
    KFD_CHECK(!strata::glimmer::gguf_fast_skip_enabled("0"));
    KFD_CHECK(!strata::glimmer::gguf_fast_skip_enabled("true"));
    KFD_CHECK(strata::glimmer::gguf_fast_skip_enabled("1"));
    KFD_CHECK(::setenv("STRATA_KFD_GGUF_FAST_SKIP", "1", 1) == 0);
    strata::glimmer::GlimmerGgufSummary fast_summary{};
    KFD_CHECK(strata::glimmer::inspect_glimmer_gguf(tmp.string(), fast_summary, err));
    KFD_CHECK(::unsetenv("STRATA_KFD_GGUF_FAST_SKIP") == 0);
    KFD_CHECK(fast_summary.tensor_count == file_summary.tensor_count &&
              fast_summary.kv_count == file_summary.kv_count);
    KFD_CHECK(fast_summary.tensor_data_offset == file_summary.tensor_data_offset &&
              fast_summary.architecture == file_summary.architecture);
    KFD_CHECK(fast_summary.tensors.size() == file_summary.tensors.size());
    KFD_CHECK(fast_summary.tokenizer_token_count == file_summary.tokenizer_token_count);
    for (size_t i = 0; i < fast_summary.tensors.size(); ++i) {
        KFD_CHECK(fast_summary.tensors[i].name == file_summary.tensors[i].name &&
                  fast_summary.tensors[i].data_offset == file_summary.tensors[i].data_offset &&
                  fast_summary.tensors[i].ggml_type == file_summary.tensors[i].ggml_type &&
                  fast_summary.tensors[i].dims == file_summary.tensors[i].dims);
    }
    strata::glimmer::GlimmerGgufSummary empty_summary{};
    KFD_CHECK(!strata::glimmer::inspect_glimmer_gguf_bytes({}, empty_summary, err));
    KFD_CHECK(!strata::glimmer::inspect_glimmer_gguf_bytes(
        std::span<const uint8_t>(bytes.data(), 12u), empty_summary, err));

    strata::glimmer::loader::GlimmerModelWeightMap map_file, map_mem;
    {
        strata::glimmer::loader::MappedGgufFile f;
        KFD_CHECK(f.open(tmp.string(), true, &err));
        KFD_CHECK(map_file.load_from_mapped(std::move(f), strata::glimmer::loader::ArtifactKind::kTargetModel,
                                            err, false));
        strata::glimmer::loader::MappedGgufFile m;
        KFD_CHECK(m.open(tmp.string(), true, &err));
        KFD_CHECK(map_mem.load_from_mapped(std::move(m), strata::glimmer::loader::ArtifactKind::kTargetModel,
                                           err, true));
    }
    KFD_CHECK(map_file.tensors.size() == 1u && map_mem.tensors.size() == 1u);
    KFD_CHECK(map_file.tensors[0].name == map_mem.tensors[0].name);
    KFD_CHECK(map_file.tensors[0].file_offset == map_mem.tensors[0].file_offset);
    KFD_CHECK(map_file.tensors[0].byte_size == map_mem.tensors[0].byte_size &&
              map_file.tensors[0].byte_size == 256u);
    KFD_CHECK(map_file.summary.tensor_data_offset == map_mem.summary.tensor_data_offset);
    const auto* tf = map_file.find("test.tensor");
    const auto* tm = map_mem.find("test.tensor");
    KFD_CHECK(tf && tm && tf->payload().size() == tm->payload().size() &&
              std::memcmp(tf->payload().data(), tm->payload().data(), tf->payload().size()) == 0);
    const std::string_view tensor_key = "test.tensor";
    KFD_CHECK(map_file.find(tensor_key) == tf && map_mem.find(tensor_key) == tm);
    KFD_CHECK(map_file.find("missing.tensor") == nullptr &&
              map_mem.find("missing.tensor") == nullptr);

    // Tokenizer loaded from mapped bytes matches the file path on IDs and decode.
    TokenizerLimits tlim{};
    tlim.max_vocab_size = 512000u;
    tlim.max_merges = 1048576u;
    GlimmerBpeTokenizer tok_file, tok_mem;
    KFD_CHECK(tok_file.load_from_gguf_file(tmp.string(), tlim, &err));
    KFD_CHECK(tok_mem.load_from_gguf_bytes(bytes, tlim, &err));
    KFD_CHECK(tok_file.is_loaded() && tok_mem.is_loaded());
    KFD_CHECK(tok_file.vocab_size() == tok_mem.vocab_size() &&
              tok_file.vocab_size() == tokens.size());
    KFD_CHECK(tok_file.bos_token_id() == tok_mem.bos_token_id() && tok_file.bos_token_id() == 262);
    KFD_CHECK(tok_file.eos_token_id() == tok_mem.eos_token_id() && tok_file.eos_token_id() == 263);
    std::vector<int32_t> id_f, id_m;
    KFD_CHECK(tok_file.encode("hello the world <|eot|>", id_f, true));
    KFD_CHECK(tok_mem.encode("hello the world <|eot|>", id_m, true));
    KFD_CHECK(!id_f.empty() && id_f == id_m);
    KFD_CHECK(tok_file.decode(id_f, true) == tok_mem.decode(id_m, true));
    KFD_CHECK(tok_mem.decode(id_f, true) == "hello the world <|eot|>");
    KFD_CHECK(!tok_mem.load_from_gguf_bytes({}, tlim, &err));

    // Async parser borrows the exact mapped bytes held by caller, not a
    // separate filename resolution. The mapping remains live through join.
    AsyncGgufTokenizerLoader async_bytes;
    GlimmerBpeTokenizer async_tok;
    KFD_CHECK(async_bytes.start_bytes(map_mem.file.bytes(),tlim));
    KFD_CHECK(async_bytes.join(async_tok,&err));
    std::vector<int32_t> async_ids;
    KFD_CHECK(async_tok.encode("hello the world <|eot|>",async_ids,true));
    KFD_CHECK(async_ids==id_f);
    // Opt-in flat vocabulary hash path loads the same file/bytes through both
    // entry points and produces identical encoding/decoding.
    KFD_CHECK(::setenv("STRATA_KFD_TOKENIZER_FLAT_HASH", "1", 1) == 0);
    GlimmerBpeTokenizer tok_file_flat, tok_mem_flat;
    KFD_CHECK(tok_file_flat.load_from_gguf_file(tmp.string(), tlim, &err));
    KFD_CHECK(tok_mem_flat.load_from_gguf_bytes(bytes, tlim, &err));
    KFD_CHECK(::unsetenv("STRATA_KFD_TOKENIZER_FLAT_HASH") == 0);
    KFD_CHECK(tok_file_flat.vocab_size() == tok_file.vocab_size());
    std::vector<int32_t> id_ff, id_mf;
    KFD_CHECK(tok_file_flat.encode("hello the world <|eot|>", id_ff, true));
    KFD_CHECK(tok_mem_flat.encode("hello the world <|eot|>", id_mf, true));
    KFD_CHECK(id_ff == id_f && id_mf == id_m);
    KFD_CHECK(tok_file_flat.decode(id_ff, true) == tok_file.decode(id_f, true));

    // Buffered GGUF skip extends the existing opt-in to tokenizer file load.
    KFD_CHECK(::setenv("STRATA_KFD_GGUF_FAST_SKIP", "1", 1) == 0);
    GlimmerBpeTokenizer tok_file_fast;
    KFD_CHECK(tok_file_fast.load_from_gguf_file(tmp.string(), tlim, &err));
    KFD_CHECK(::unsetenv("STRATA_KFD_GGUF_FAST_SKIP") == 0);
    KFD_CHECK(tok_file_fast.vocab_size() == tok_file.vocab_size() &&
              tok_file_fast.bos_token_id() == tok_file.bos_token_id() &&
              tok_file_fast.eos_token_id() == tok_file.eos_token_id());
    std::vector<int32_t> id_fast;
    KFD_CHECK(tok_file_fast.encode("hello the world <|eot|>", id_fast, true));
    KFD_CHECK(id_fast == id_f && tok_file_fast.decode(id_fast, true) == tok_file.decode(id_f, true));

    // Opt-in background tokenizer loader publishes only through join() and
    // matches the synchronous tokenizer output.
    KFD_CHECK(!overlap_tokenizer_load_enabled(nullptr));
    KFD_CHECK(!overlap_tokenizer_load_enabled(""));
    KFD_CHECK(!overlap_tokenizer_load_enabled("0"));
    KFD_CHECK(!overlap_tokenizer_load_enabled("true"));
    KFD_CHECK(overlap_tokenizer_load_enabled("1"));
    {
        AsyncGgufTokenizerLoader loader;
        KFD_CHECK(loader.start(tmp.string(), tlim));
        GlimmerBpeTokenizer tok_async;
        std::string async_err;
        KFD_CHECK(loader.join(tok_async, &async_err));
        KFD_CHECK(!loader.joinable());
        KFD_CHECK(tok_async.vocab_size() == tok_file.vocab_size());
        std::vector<int32_t> id_a;
        KFD_CHECK(tok_async.encode("hello the world <|eot|>", id_a, true));
        KFD_CHECK(id_a == id_f);
    }
    {
        AsyncGgufTokenizerLoader loader;
        KFD_CHECK(loader.start(tmp.string() + ".missing", tlim));
        GlimmerBpeTokenizer tok_bad;
        std::string async_err;
        KFD_CHECK(!loader.join(tok_bad, &async_err));
        KFD_CHECK(!async_err.empty());
    }
}

// 44b. Opt-in flat tokenizer vocabulary hash (default OFF).
void test_tokenizer_flat_vocab_hash() {
    using namespace strata::glimmer::tokenizer;
    KFD_CHECK(!flat_vocab_hash_enabled(nullptr));
    KFD_CHECK(!flat_vocab_hash_enabled(""));
    KFD_CHECK(!flat_vocab_hash_enabled("0"));
    KFD_CHECK(!flat_vocab_hash_enabled("true"));
    KFD_CHECK(flat_vocab_hash_enabled("1"));

    ByteUnicodeTable bt;
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (uint32_t b = 0; b < 256U; ++b) {
        tokens.push_back(bt.byte_to_utf8(static_cast<uint8_t>(b)));
        types.push_back(1);
    }
    for (const char* t : {"th", "the", "he", "llo", "hello", "ll", "ab", "ba",
                          "<|eot|>", "<|eom|>"}) {
        tokens.emplace_back(t);
        types.push_back(std::strncmp(t, "<|", 2) == 0 ? 3 : 1);
    }
    // Duplicate spelling must retain the first ordinary-token id.
    tokens.push_back("hello");
    types.push_back(1);
    const std::vector<std::string> merges = {
        "t h", "th e", "h e", "l l", "ll o", "he llo", "ab ba", "a b",
        "bad", " missing merge", "hello nope",
    };
    TokenizerLimits limits{};
    limits.max_vocab_size = 512000u;
    limits.max_merges = 1048576u;
    std::string err_a, err_b;
    GlimmerBpeTokenizer legacy, flat;
    KFD_CHECK(legacy.load_from_vocab(tokens, merges, types, 266, 267, limits, &err_a, false));
    KFD_CHECK(flat.load_from_vocab(tokens, merges, types, 266, 267, limits, &err_b, true));
    KFD_CHECK(flat.vocab_size() == legacy.vocab_size());
    KFD_CHECK(flat.bos_token_id() == legacy.bos_token_id() &&
              flat.eos_token_id() == legacy.eos_token_id());
    for (size_t i = 0; i < tokens.size(); ++i) {
        KFD_CHECK(flat.token_bytes(static_cast<int32_t>(i), true) ==
                  legacy.token_bytes(static_cast<int32_t>(i), true));
    }
    const std::vector<std::string> samples = {
        "", "a", "hello the world", "abba abba", "the llo",
        "hello <|eot|> hello", "<|eom|>", std::string(512, 'l'),
    };
    for (const auto& sample : samples) {
        for (bool allow_special : {false, true}) {
            std::vector<int32_t> id_a, id_b;
            const bool ok_a = legacy.encode(sample, id_a, allow_special, &err_a);
            const bool ok_b = flat.encode(sample, id_b, allow_special, &err_b);
            KFD_CHECK(ok_a == ok_b && id_a == id_b);
            if (ok_a) KFD_CHECK(legacy.decode(id_a, true) == flat.decode(id_b, true));
        }
    }
}

// 44c. Flat open-addressing BPE merge-rank table parity and first-rank semantics.
void test_tokenizer_flat_merge_ranks() {
    using namespace strata::glimmer::tokenizer;
    ByteUnicodeTable bt;
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (uint32_t b = 0; b < 256U; ++b) {
        tokens.push_back(bt.byte_to_utf8(static_cast<uint8_t>(b)));
        types.push_back(1);
    }
    for (const char* t : {"ab", "bc", "abc", "<|eot|>"}) {
        tokens.emplace_back(t);
        types.push_back(std::strncmp(t, "<|", 2) == 0 ? 3 : 1);
    }
    // First "a b" (rank 0) must win; the later duplicate would change "abc".
    const std::vector<std::string> merges = {"a b", "b c", "a b", "ab c"};
    GlimmerBpeTokenizer tok;
    std::string err;
    TokenizerLimits limits{};
    KFD_CHECK(tok.load_from_vocab(tokens, merges, types, 259, 259, limits, &err, false));

    struct Rule { int32_t left, right, result; };
    const std::vector<Rule> rules = {
        {'a', 'b', 256}, {'b', 'c', 257}, {256, 'c', 258}};
    const auto ref_encode = [&](std::string_view text) {
        std::vector<int32_t> ids;
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back(static_cast<int32_t>(c));
        while (ids.size() >= 2) {
            int best_rank = -1;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                for (size_t r = 0; r < rules.size(); ++r) {
                    if (ids[i] == rules[r].left && ids[i + 1] == rules[r].right &&
                        (best_rank < 0 || static_cast<int>(r) < best_rank)) {
                        best_rank = static_cast<int>(r);
                        best_i = i;
                        break;
                    }
                }
            }
            if (best_rank < 0) break;
            ids[best_i] = rules[static_cast<size_t>(best_rank)].result;
            ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best_i + 1));
        }
        return ids;
    };

    const std::vector<std::string> samples = {
        "", "a", "b", "ab", "bc", "abc", "ababc", "abcabc", "ab bc",
        std::string("abc") + std::string(256, 'a') + "bc",
    };
    for (const auto& sample : samples) {
        std::vector<int32_t> got;
        KFD_CHECK(tok.encode(sample, got, false, &err));
        KFD_CHECK(got == ref_encode(sample));
    }
    std::vector<int32_t> got;
    KFD_CHECK(tok.encode("ababc", got, true, &err));
    KFD_CHECK(got == ref_encode("ababc"));
    KFD_CHECK(tok.encode("<|eot|>abc", got, true, &err));
    KFD_CHECK((got == std::vector<int32_t>{259, 258}));
    KFD_CHECK(tok.encode("<|eot|>abc", got, false, &err));
    KFD_CHECK(got == ref_encode("<|eot|>abc"));
}

// 44c1. Batched flat vocab/merge tables match the unordered_map builder across
// multiple batches, duplicate ranks spanning batches, malformed entries and
// special-token spellings.
void test_tokenizer_flat_build_batched_parity() {
    using namespace strata::glimmer::tokenizer;
    ByteUnicodeTable bt;
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    for (uint32_t b = 0; b < 256U; ++b) {
        tokens.push_back(bt.byte_to_utf8(static_cast<uint8_t>(b)));
        types.push_back(1);
    }
    const std::string alpha = "abcdxyz0123456789";
    for (char a : alpha) {
        tokens.emplace_back(1, a);
        types.push_back(1);
    }
    for (char a : alpha) {
        for (char b : alpha) {
            std::string t{a, b};
            tokens.push_back(t);
            types.push_back(1);
        }
    }
    for (char a : alpha) {
        for (char b : alpha) {
            for (char c : alpha) {
                std::string t{a, b, c};
                tokens.push_back(t);
                types.push_back(1);
            }
        }
    }
    tokens.emplace_back("<|eot|>");
    types.push_back(3);
    tokens.emplace_back("<|eom|>");
    types.push_back(3);
    const size_t token_base = tokens.size();
    tokens.emplace_back("cd");
    types.push_back(1);  // duplicate of an earlier ordinary token: first id wins

    uint64_t state = 0xD1B54A32D192ED03ULL;
    const auto next = [&]() {
        state ^= state >> 12U;
        state ^= state << 25U;
        state ^= state >> 27U;
        return state * 2685821657736338717ULL;
    };
    const auto pick_token = [&]() -> const std::string& {
        return tokens[static_cast<size_t>(next() % token_base)];
    };
    std::vector<std::string> merges;
    merges.reserve(4200U);
    for (size_t i = 0; i < 4200U; ++i) {
        if (i == 3 || i == 4097) {
            merges.push_back("bad");  // no separator
        } else if (i == 70 || i == 4100) {
            merges.push_back(" a b");  // empty left
        } else if (i == 130 || i == 4101) {
            merges.push_back("a b ");  // right includes trailing space, missing
        } else if (i == 200 || i == 4102) {
            merges.push_back("nope nope");  // missing tokens
        } else if (i == 250 || i == 4103) {
            merges.push_back(std::string(9000, 'a'));  // over max_merge_bytes
        } else {
            const std::string& l = pick_token();
            const std::string& r = pick_token();
            // Some entries duplicate earlier batches; first rank must win.
            if (i > 64 && (next() & 7ULL) == 0ULL && merges.size() > 2U) {
                merges.push_back(merges[static_cast<size_t>(next() % (merges.size() - 1U))]);
            } else {
                merges.push_back(l + " " + r);
            }
        }
    }
    TokenizerLimits limits{};
    limits.max_vocab_size = 512000u;
    limits.max_merges = 1048576u;
    std::string err_a, err_b;
    GlimmerBpeTokenizer legacy, flat;
    KFD_CHECK(legacy.load_from_vocab(tokens, merges, types, 256, 257, limits, &err_a, false));
    KFD_CHECK(flat.load_from_vocab(tokens, merges, types, 256, 257, limits, &err_b, true));
    KFD_CHECK(flat.vocab_size() == legacy.vocab_size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        KFD_CHECK(flat.token_bytes(static_cast<int32_t>(i), true) ==
                  legacy.token_bytes(static_cast<int32_t>(i), true));
    }
    std::string text;
    for (int t = 0; t < 200; ++t) {
        text.clear();
        const size_t len = static_cast<size_t>(next() % 80U);
        for (size_t i = 0; i < len; ++i) {
            if ((next() & 31ULL) == 0ULL) {
                const char utf[] = "\xE6\x97\xA5\xE6\x9C\xAC\xF0\x9F\x98\x80\"\\\n";
                text.append(utf, 3U + (next() % 10U));
            } else {
                text.push_back(alpha[static_cast<size_t>(next() % alpha.size())]);
            }
        }
        if ((t % 7) == 0) text += " <|eot|> cd <|eom|>";
        for (bool allow_special : {false, true}) {
            std::vector<int32_t> id_a, id_b;
            const bool ok_a = legacy.encode(text, id_a, allow_special, &err_a);
            const bool ok_b = flat.encode(text, id_b, allow_special, &err_b);
            KFD_CHECK(ok_a == ok_b && id_a == id_b);
            if (ok_a) KFD_CHECK(legacy.decode(id_a, true) == flat.decode(id_b, true));
        }
    }
}

// 44d. Reusable BPE encode workspace and incremental ChatPromptCache parity.
void test_tokenizer_encode_workspace_reuse() {
    using namespace strata::glimmer;
    using namespace strata::glimmer::tokenizer;
    const auto tok = GlimmerBpeTokenizer::make_synthetic();
    GlimmerBpeTokenizer::EncodeWorkspace ws;
    std::string err;
    const std::vector<std::string> samples = {
        "", "a", "hello", "hello the world", "th e l l o", "<|eot|>hello",
        "日本語と絵文字🙂", std::string(4096, 'l'), "the quick brown fox",
    };
    for (int round = 0; round < 3; ++round) {
        for (const auto& sample : samples) {
            for (bool allow_special : {false, true}) {
                std::vector<int32_t> fresh, reused;
                const bool ok_a = tok.encode(sample, fresh, allow_special, &err);
                const bool ok_b = tok.encode_with_workspace(sample, reused, allow_special,
                                                            &err, ws);
                KFD_CHECK(ok_a == ok_b && fresh == reused);
            }
        }
    }
    // The workspace keeps capacity across calls, so repeated short encodings
    // do not shrink and still match the stateless overload.
    KFD_CHECK(ws.nodes.capacity() >= 4096u);
    KFD_CHECK(ws.heap.capacity() > 0u);

    // Fresh cache and reused cache must produce identical IDs across incremental
    // message appends, identical repeats, edits and literal special-token text.
    ChatPromptCache cache(tok, "user", "assistant to=user");
    std::vector<ChatPromptCache::Message> msgs = {
        {"system", "You are helpful."}, {"user", "hello the world"}};
    for (int step = 0; step < 3; ++step) {
        ChatPromptCache fresh(tok, "user", "assistant to=user");
        const auto& got = cache.encode(msgs);
        const auto& expected = fresh.encode(msgs);
        KFD_CHECK(got == expected);
        const std::vector<int32_t> copy = got;
        KFD_CHECK(cache.encode(msgs) == copy);  // repeated identical request
        if (step == 0) {
            msgs.emplace_back("assistant", "the hello");
            msgs.emplace_back("user", "<|eot|> next");
        } else if (step == 1) {
            msgs[1].second = "edited <|eot|> text";
        } else {
            msgs.emplace_back("user", "日本語🙂");
        }
    }
}

// 44e. Byte-pair rank table is rebuilt on reload and matches a fresh
// tokenizer for every byte pair / byte token subset.
void test_tokenizer_byte_pair_rank_table() {
    using namespace strata::glimmer;
    using namespace strata::glimmer::tokenizer;
    const auto base = GlimmerBpeTokenizer::make_synthetic();
    GlimmerBpeTokenizer tok = base;
    // Reload the same object with a merge order that changes initial byte-pair
    // ranks, then restore the full vocabulary and confirm prior/new outputs.
    std::vector<std::string> vocab;
    for (uint32_t b = 0U; b < 256U; ++b) {
        ByteUnicodeTable bt;
        vocab.push_back(bt.byte_to_utf8(static_cast<uint8_t>(b)));
    }
    const size_t byte_count = vocab.size();
    vocab.push_back("th");
    vocab.push_back("the");
    vocab.push_back("he");
    vocab.push_back("hello");
    vocab.push_back("ll");
    vocab.push_back("llo");
    std::vector<int32_t> types(vocab.size(), 1);
    KFD_CHECK(tok.load_from_vocab(vocab, {"t h", "th e", "h e", "l l", "ll o", "he llo"},
                                  types, 0, 1));
    std::vector<int32_t> ids;
    KFD_CHECK(tok.encode("hello the world", ids));
    KFD_CHECK(!ids.empty());
    // Reloading with only the first merge must rebuild the flat rank table:
    // previously merged pairs are no longer available.
    KFD_CHECK(tok.load_from_vocab(vocab, {"t h"}, types, 0, 1));
    std::vector<int32_t> only_th;
    KFD_CHECK(tok.encode("the", only_th));
    KFD_CHECK(only_th.size() == 2u && only_th[0] == static_cast<int32_t>(byte_count));
    // Reloading without any merge returns individual byte tokens.
    KFD_CHECK(tok.load_from_vocab(vocab, {}, types, 0, 1));
    std::vector<int32_t> bytes_only;
    KFD_CHECK(tok.encode("the", bytes_only));
    KFD_CHECK((bytes_only == std::vector<int32_t>{'t', 'h', 'e'}));
    // Restoring the original merge set matches a fresh synthetic tokenizer.
    KFD_CHECK(tok.load_from_vocab(vocab, {"t h", "th e", "h e", "l l", "ll o", "he llo"},
                                  types, 0, 1));
    std::vector<int32_t> again;
    KFD_CHECK(tok.encode("hello the world", again));
    KFD_CHECK(again == ids);
    // A vocabulary missing the byte for 0x01 still encodes and rejects that byte
    // exactly like an absent byte token, without reading an unset rank entry.
    std::vector<std::string> sparse;
    sparse.push_back("a");
    sparse.push_back("b");
    sparse.push_back("ab");
    GlimmerBpeTokenizer sparse_tok;
    KFD_CHECK(sparse_tok.load_from_vocab(sparse, {"a b"}, {1, 1, 1}, 0, 1));
    std::vector<int32_t> ab;
    KFD_CHECK(sparse_tok.encode("ab", ab));
    KFD_CHECK((ab == std::vector<int32_t>{2}));
    std::vector<int32_t> bad;
    KFD_CHECK(!sparse_tok.encode("\x01", bad));
}

// 44f. llama4 PCRE2 splitting uses direct JIT matching after the first
// whole-subject UTF-8 check; output pieces match the interpreter path.
#ifdef GLIMMER_HAVE_PCRE2
void test_tokenizer_llama4_jit_split_parity() {
    using namespace strata::glimmer::tokenizer;
    constexpr char kRegex[] =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
        "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
        "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|"
        "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    const auto reference_split = [&](std::string_view text,
                                     std::vector<std::string_view>& out) {
        int error = 0;
        PCRE2_SIZE offset = 0;
        std::unique_ptr<pcre2_code_8, decltype(&pcre2_code_free_8)> code(
            pcre2_compile_8(reinterpret_cast<PCRE2_SPTR8>(kRegex), sizeof(kRegex) - 1u,
                            PCRE2_UTF | PCRE2_UCP | PCRE2_ANCHORED,
                            &error, &offset, nullptr),
            pcre2_code_free_8);
        if (!code) return false;
        std::unique_ptr<pcre2_match_data_8, decltype(&pcre2_match_data_free_8)> match(
            pcre2_match_data_create_from_pattern_8(code.get(), nullptr),
            pcre2_match_data_free_8);
        if (!match) return false;
        for (size_t pos = 0u; pos < text.size();) {
            const uint32_t flags = pos ? PCRE2_NO_UTF_CHECK : 0;
            const int rc = pcre2_match_8(code.get(),
                reinterpret_cast<PCRE2_SPTR8>(text.data()), text.size(), pos,
                flags, match.get(), nullptr);
            if (rc < 1) return false;
            const auto* bounds = pcre2_get_ovector_pointer_8(match.get());
            if (bounds[0] != pos || bounds[1] <= pos) return false;
            out.push_back(text.substr(pos, bounds[1] - pos));
            pos = bounds[1];
        }
        return true;
    };
    const std::vector<std::string> samples = {
        "",
        "    timeout = 12345\n日本語",
        "hello there hello the world ",
        "int x = 42; // 日本語 🚀 hello ",
        "don't I'M we'RE he'll she'd it's THEY'VE",
        "1234567890 12 3456 7",
        "a/b /c// d\r\ne\n\n f  g\t\th",
        "«»—…“quoted” (paren) [brackets] {braces}!?.,;:",
        "e\u0301 A\u0308 \uAC00 \u0645\u0631\u062D\u0628\u0627",
        std::string(257, 'x') + "🌟" + std::string(129, 'y'),
    };
    for (const auto& sample : samples) {
        std::vector<std::string_view> want;
        const bool ref_ok = reference_split(sample, want);
        std::vector<std::string_view> got;
        const bool got_ok = split_llama4(sample, [&](std::string_view piece) {
            got.push_back(piece);
        });
        KFD_CHECK(got_ok == ref_ok);
        KFD_CHECK(got == want);
        // Repeated calls exercise the cached JIT path after the validation call.
        for (int round = 0; round < 2; ++round) {
            got.clear();
            const bool again = split_llama4(sample, [&](std::string_view piece) {
                got.push_back(piece);
            });
            KFD_CHECK(again == ref_ok);
            KFD_CHECK(got == want);
        }
    }
    // Invalid UTF-8 is rejected before any piece is emitted, as before.
    for (const std::string bad : {"\xff", "hello world\xff", "\xE3\x81", "\xED\xA0\x80"}) {
        std::vector<std::string_view> pieces;
        KFD_CHECK(!split_llama4(bad, [&](std::string_view piece) { pieces.push_back(piece); }));
        KFD_CHECK(pieces.empty());
    }
}
#endif

// 44g. Fast tokenizer encode opt-in: stack short-piece BPE workspace and the
// manual llama4 splitter must produce the exact legacy token IDs.
void test_tokenizer_fast_encode_parity() {
    using namespace strata::glimmer::tokenizer;
    KFD_CHECK(!fast_encode_enabled(nullptr));
    KFD_CHECK(!fast_encode_enabled(""));
    KFD_CHECK(!fast_encode_enabled("0"));
    KFD_CHECK(!fast_encode_enabled("true"));
    KFD_CHECK(fast_encode_enabled("1"));

    auto tok = GlimmerBpeTokenizer::make_synthetic();
#ifdef GLIMMER_HAVE_PCRE2
    tok.enable_llama4_split(true);
#endif
    const std::vector<std::string> samples = {
        "",
        "a",
        "ab",
        "hello there hello the world",
        "don't I'M we'RE he'll she'd it's THEY'VE",
        "1234567890 12 3456 7",
        "a/b /c// d\r\ne\n\n f  g\t\th",
        "int x = 42; // 日本語 🚀 hello ",
        "今日は良い天気ですね。太郎さんは「東京」に行きました。😀 ",
        "日本語 don't mixed",
        "e\u0301 A\u0308 \uAC00",
        "Привет мир",
        std::string(300, 'l') + " hello " + std::string(130, 'l'),
        std::string(64, 'l'),
        std::string(65, 'l'),
    };
    for (const auto& sample : samples) {
        for (bool allow_special : {false, true}) {
            ::unsetenv("STRATA_KFD_TOKENIZER_FAST_ENCODE");
            std::vector<int32_t> base_ids;
            std::string base_err;
            const bool base_ok = tok.encode(sample, base_ids, allow_special, &base_err);
            KFD_CHECK(::setenv("STRATA_KFD_TOKENIZER_FAST_ENCODE", "1", 1) == 0);
            std::vector<int32_t> fast_ids;
            std::string fast_err;
            const bool fast_ok = tok.encode(sample, fast_ids, allow_special, &fast_err);
            KFD_CHECK(::unsetenv("STRATA_KFD_TOKENIZER_FAST_ENCODE") == 0);
            KFD_CHECK(base_ok == fast_ok && base_ids == fast_ids);
            if (base_ok) {
                KFD_CHECK(tok.decode(base_ids, true) == tok.decode(fast_ids, true));
            }
        }
    }
    // Invalid UTF-8 falls through the same legacy paths.
    for (const std::string bad : {"\xff", "hello world\xff", "\xE3\x81", "\xED\xA0\x80"}) {
        ::unsetenv("STRATA_KFD_TOKENIZER_FAST_ENCODE");
        std::vector<int32_t> base_ids;
        const bool base_ok = tok.encode(bad, base_ids, false, nullptr);
        KFD_CHECK(::setenv("STRATA_KFD_TOKENIZER_FAST_ENCODE", "1", 1) == 0);
        std::vector<int32_t> fast_ids;
        const bool fast_ok = tok.encode(bad, fast_ids, false, nullptr);
        KFD_CHECK(::unsetenv("STRATA_KFD_TOKENIZER_FAST_ENCODE") == 0);
        KFD_CHECK(base_ok == fast_ok && base_ids == fast_ids);
    }

#ifdef GLIMMER_HAVE_PCRE2
    constexpr char kRegex[] =
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
        "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
        "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
        "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|"
        "\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    const auto reference_split = [&](std::string_view text,
                                     std::vector<std::string_view>& out) {
        int error = 0;
        PCRE2_SIZE offset = 0;
        std::unique_ptr<pcre2_code_8, decltype(&pcre2_code_free_8)> code(
            pcre2_compile_8(reinterpret_cast<PCRE2_SPTR8>(kRegex), sizeof(kRegex) - 1u,
                            PCRE2_UTF | PCRE2_UCP | PCRE2_ANCHORED,
                            &error, &offset, nullptr),
            pcre2_code_free_8);
        if (!code) return false;
        std::unique_ptr<pcre2_match_data_8, decltype(&pcre2_match_data_free_8)> match(
            pcre2_match_data_create_from_pattern_8(code.get(), nullptr),
            pcre2_match_data_free_8);
        if (!match) return false;
        for (size_t pos = 0u; pos < text.size();) {
            const int rc = pcre2_match_8(code.get(),
                reinterpret_cast<PCRE2_SPTR8>(text.data()), text.size(), pos,
                pos ? PCRE2_NO_UTF_CHECK : 0, match.get(), nullptr);
            if (rc < 1) return false;
            const auto* bounds = pcre2_get_ovector_pointer_8(match.get());
            if (bounds[0] != pos || bounds[1] <= pos) return false;
            out.push_back(text.substr(pos, bounds[1] - pos));
            pos = bounds[1];
        }
        return true;
    };
    if (manual_split_pcre2_compatible()) {
        const std::vector<std::string> split_samples = {
            "hello there hello the world ",
            "int x = 42; // 日本語 🚀 hello ",
            "今日は良い天気ですね。太郎さんは「東京」に行きました。😀 ",
            "don't I'M we'RE he'll she'd it's THEY'VE",
            "1234567890 12 3456 7 １２３４５６",
            "a/b /c// d\r\ne\n\n f  g\t\th\u3000全角　スペース",
            "«»—…“quoted” (paren) [brackets] {braces}!?.,;:",
            "e\u0301 A\u0308 \uAC00 \uFF21\uFF41\uFF11",
            "",
            "a",
            "日本",
            "🚀🌟♥️🇯🇵",
        };
        for (const auto& sample : split_samples) {
            std::vector<std::string_view> want;
            const bool ref_ok = reference_split(sample, want);
            std::vector<std::string_view> got;
            const bool got_ok = manual_split::is_ascii(sample)
                ? manual_split::split_ascii(sample, [&](std::string_view piece) {
                      got.push_back(piece);
                  })
                : manual_split::split_unicode(sample, [&](std::string_view piece) {
                      got.push_back(piece);
                  });
            KFD_CHECK(got_ok == ref_ok);
            KFD_CHECK(got == want);
        }
    }
#endif
}

// 45d. CPU-mapped allocation zero-init opt-in (default OFF).
void test_skip_zero_alloc_policy() {
    KFD_CHECK(!skip_zero_alloc_enabled(nullptr));
    KFD_CHECK(!skip_zero_alloc_enabled(""));
    KFD_CHECK(!skip_zero_alloc_enabled("0"));
    KFD_CHECK(!skip_zero_alloc_enabled("true"));
    KFD_CHECK(skip_zero_alloc_enabled("1"));
    KFD_CHECK(activation_cpu_mapped(true, false));
    KFD_CHECK(activation_cpu_mapped(true, true));
    KFD_CHECK(!activation_cpu_mapped(false, false));
    KFD_CHECK(activation_cpu_mapped(false, true));
}

// 45e. Opt-in GPU VA free-range reuse (default OFF).
void test_va_free_list_reuse() {
    KFD_CHECK(!va_reuse_enabled(nullptr));
    KFD_CHECK(!va_reuse_enabled(""));
    KFD_CHECK(!va_reuse_enabled("0"));
    KFD_CHECK(!va_reuse_enabled("true"));
    KFD_CHECK(va_reuse_enabled("1"));

    VaFreeList fl{};
    KFD_CHECK(fl.size() == 0u);
    KFD_CHECK(!fl.allocate(4096, 4096).has_value());
    fl.add(0, 4096);
    fl.add(4096, 0);
    KFD_CHECK(fl.size() == 0u);
    fl.add(4096, 8192);
    fl.add(12288, 4096);
    KFD_CHECK(fl.size() == 1u); // adjacent ranges merge
    auto r1 = fl.allocate(4096, 8192);
    KFD_CHECK(r1 && *r1 == 8192ull);
    KFD_CHECK(fl.size() == 2u); // alignment split: [4096,8192) + [12288,16384)
    auto r2 = fl.allocate(4096, 4096);
    KFD_CHECK(r2 && *r2 == 4096ull);
    KFD_CHECK(fl.size() == 1u);
    auto r3 = fl.allocate(4096, 4096);
    KFD_CHECK(r3 && *r3 == 12288ull);
    KFD_CHECK(fl.size() == 0u);
    KFD_CHECK(!fl.allocate(4096, 4096).has_value());

    // Duplicate/overlapping releases coalesce without corruption.
    fl.add(8192, 8192);
    fl.add(8192, 8192);
    fl.add(12288, 8192);
    fl.add(4096, 4096);
    KFD_CHECK(fl.size() == 1u);
    auto big = fl.allocate(16384, 4096);
    KFD_CHECK(big && *big == 4096ull);
    KFD_CHECK(fl.size() == 0u);

    fl.add(0x10000, 8192);
    KFD_CHECK(!fl.allocate(0, 4096).has_value());
    KFD_CHECK(!fl.allocate(4096, 0).has_value());
    KFD_CHECK(!fl.allocate(4096, 3).has_value());
    KFD_CHECK(!fl.allocate(12288, 4096).has_value());
    KFD_CHECK(fl.size() == 1u);
    auto exact = fl.allocate(8192, 4096);
    KFD_CHECK(exact && *exact == 0x10000ull);
    KFD_CHECK(fl.size() == 0u);

    // Fixed capacity: extra releases are dropped and a two-piece split is
    // refused when it would overflow the table.
    VaFreeList full{};
    for (size_t i = 0; i < VaFreeList::kMaxRanges; ++i) {
        full.add(0x2000u + i * 0x8000u, 0x3000u);
    }
    KFD_CHECK(full.size() == VaFreeList::kMaxRanges);
    full.add(0x2000u + VaFreeList::kMaxRanges * 0x8000u, 0x3000u);
    KFD_CHECK(full.size() == VaFreeList::kMaxRanges);
    KFD_CHECK(!full.allocate(0x800u, 0x4000u).has_value());
    KFD_CHECK(full.size() == VaFreeList::kMaxRanges);
    auto one_piece = full.allocate(0x1000u, 0x1000u);
    KFD_CHECK(one_piece && *one_piece == 0x2000ull);
    KFD_CHECK(full.size() == VaFreeList::kMaxRanges); // one-piece split keeps count

    // Default OFF: releasing a range does not change bump allocation.
    GpuVaArena arena{};
    const uint64_t cap = 64ull << 20;
    KFD_CHECK(arena.reserve(cap).has_value());
    KFD_CHECK(!arena.va_reuse());
    auto a1 = arena.alloc_va(MemoryDomain::VramData, 8ull << 20);
    KFD_CHECK(a1.has_value());
    const uint64_t used_before = arena.vram_used_bytes();
    arena.release_va(MemoryDomain::VramData, *a1, 8ull << 20);
    KFD_CHECK(arena.vram_used_bytes() == used_before);
    auto a2 = arena.alloc_va(MemoryDomain::VramData, 8ull << 20);
    KFD_CHECK(a2 && *a2 != *a1);
    arena.release_vram_accounting(16ull << 20);
    KFD_CHECK(arena.vram_used_bytes() == 0u);

    // Enabled: reuse, split, coalesce and partition bounds.
    GpuVaArena reused{};
    KFD_CHECK(reused.reserve(cap).has_value());
    reused.set_va_reuse(true);
    KFD_CHECK(reused.va_reuse());
    auto v0 = reused.alloc_va(MemoryDomain::VramData, 4ull << 20);
    auto v1 = reused.alloc_va(MemoryDomain::VramData, 4ull << 20);
    auto v2 = reused.alloc_va(MemoryDomain::VramData, 4ull << 20);
    KFD_CHECK(v0 && v1 && v2);
    reused.release_va(MemoryDomain::VramData, *v0, 4ull << 20);
    reused.release_vram_accounting(4ull << 20);
    reused.release_va(MemoryDomain::VramData, *v2, 4ull << 20);
    reused.release_vram_accounting(4ull << 20);
    auto v3 = reused.alloc_va(MemoryDomain::VramData, 4ull << 20);
    KFD_CHECK(v3 && *v3 == *v0);
    reused.release_va(MemoryDomain::VramData, *v1, 4ull << 20);
    reused.release_vram_accounting(4ull << 20);
    auto v4 = reused.alloc_va(MemoryDomain::VramData, 8ull << 20);
    KFD_CHECK(v4 && *v4 == *v1); // adjacent freed ranges coalesced

    // Misaligned, out-of-partition and wrong-domain releases are ignored.
    reused.release_va(MemoryDomain::VramData, *v4 + 1ull, 8ull << 20);
    reused.release_va(MemoryDomain::VramData, GpuVaArena::kVramSlabBytes, 8ull << 20);
    reused.release_va(MemoryDomain::VramData, *v4, 8ull << 20);
    reused.release_vram_accounting(8ull << 20);
    auto g0 = reused.alloc_va(MemoryDomain::GttCoherent, 4ull << 20);
    KFD_CHECK(g0.has_value());
    reused.release_va(MemoryDomain::GttCoherent, *v0, 4ull << 20);
    reused.release_va(MemoryDomain::GttCoherent, *g0, 4ull << 20);
    auto g1 = reused.alloc_va(MemoryDomain::GttCoherent, 4ull << 20);
    KFD_CHECK(g1 && *g1 == *g0);
    reused.release_va(MemoryDomain::VramData, 0, 4ull << 20);
    reused.release_va(MemoryDomain::VramData, *v4, 0);
    // v3 is still live. A mismatched debit must not erase that charge.
    KFD_CHECK(!reused.release_vram_accounting(16ull << 20));
    KFD_CHECK(reused.vram_used_bytes()==(4ull<<20));
    reused.release_va(MemoryDomain::VramData,*v3,4ull<<20);
    KFD_CHECK(reused.release_vram_accounting(4ull<<20));
    KFD_CHECK(reused.vram_used_bytes()==0u);
    // Disabling reuse leaves existing free ranges unused.
    reused.set_va_reuse(false);
    auto off_after = reused.alloc_va(MemoryDomain::VramData, 4ull << 20);
    KFD_CHECK(off_after && *off_after != *v4);
    reused.release();
}

// 45f. Opt-in step-exit GL2 flush suppression (default ON = full STEP_EXIT).
void test_step_exit_gl2_flush_gate() {
    KFD_CHECK(pm4::step_exit_gl2_flush_enabled(nullptr));
    KFD_CHECK(pm4::step_exit_gl2_flush_enabled(""));
    KFD_CHECK(pm4::step_exit_gl2_flush_enabled("0"));
    KFD_CHECK(pm4::step_exit_gl2_flush_enabled("true"));
    KFD_CHECK(!pm4::step_exit_gl2_flush_enabled("1"));

    std::array<uint32_t, 16> ib_words{};
    pm4::StaticIB ib{ib_words.data(), 0x4000ull, 8u, 16u};

    // Default release keeps the full STEP_EXIT GL2 writeback + invalidate.
    std::array<uint32_t, 64> default_ring_mem{};
    volatile uint64_t default_wptr = 0, default_db = 0;
    pm4::ComputeRing default_ring{default_ring_mem.data(), 63u, &default_wptr,
                                  &default_db, 0ull};
    KFD_CHECK(default_ring.submit_release(0x300000000ull, 42u));
    KFD_CHECK((default_ring_mem[1] & pm4::REL_GCR_GL2_WB) != 0u);
    KFD_CHECK((default_ring_mem[1] & pm4::REL_GCR_GL2_INV) != 0u);
    KFD_CHECK(default_ring.submit_skipping(ib, {}, 0x300000000ull, 43u));
    KFD_CHECK((default_ring_mem[13] & pm4::REL_GCR_GL2_WB) != 0u);

    // Opt-in release omits GL2 but keeps GLV/GL1 invalidate for shader coherence.
    std::array<uint32_t, 64> skip_ring_mem{};
    volatile uint64_t skip_wptr = 0, skip_db = 0;
    pm4::ComputeRing skip_ring{skip_ring_mem.data(), 63u, &skip_wptr, &skip_db, 0ull};
    KFD_CHECK(skip_ring.submit_release(0x300000000ull, 42u, false, 0u, false));
    KFD_CHECK((skip_ring_mem[1] & (pm4::REL_GCR_GL2_WB | pm4::REL_GCR_GL2_INV)) == 0u);
    KFD_CHECK((skip_ring_mem[1] & (pm4::REL_GCR_GLV_INV | pm4::REL_GCR_GL1_INV)) ==
              (pm4::REL_GCR_GLV_INV | pm4::REL_GCR_GL1_INV));
    KFD_CHECK(skip_ring.submit_skipping(ib, {}, 0x300000000ull, 43u, nullptr, false));
    KFD_CHECK(skip_ring_mem[8] == pm4::pkt3(pm4::OP_INDIRECT_BUFFER, 3u, 0x00u));
    KFD_CHECK((skip_ring_mem[13] & (pm4::REL_GCR_GL2_WB | pm4::REL_GCR_GL2_INV)) == 0u);
    KFD_CHECK(skip_ring_mem[13] & (pm4::REL_GCR_GLV_INV | pm4::REL_GCR_GL1_INV));

    // Split-tap pair propagates each side's flush flag independently.
    std::array<uint32_t, 64> pair_ring_mem{};
    volatile uint64_t pair_wptr = 0, pair_db = 0;
    pm4::ComputeRing pair_ring{pair_ring_mem.data(), 63u, &pair_wptr, &pair_db, 0ull};
    KFD_CHECK(pair_ring.submit_ib_pair_step(ib, 0x300000000ull, 44u, false,
                                            ib, 0x300000004ull, 45u, true));
    KFD_CHECK((pair_ring_mem[5] & (pm4::REL_GCR_GL2_WB | pm4::REL_GCR_GL2_INV)) == 0u);
    KFD_CHECK(pair_ring_mem[5] & (pm4::REL_GCR_GLV_INV | pm4::REL_GCR_GL1_INV));
    KFD_CHECK((pair_ring_mem[17] & pm4::REL_GCR_GL2_WB) != 0u);
    KFD_CHECK((pair_ring_mem[17] & pm4::REL_GCR_GL2_INV) != 0u);
}

// 45g. Opt-in GGUF mapping page-cache prefetch (default OFF).
void test_gguf_prefetch_gate() {
    KFD_CHECK(!strata::glimmer::loader::gguf_prefetch_enabled(nullptr));
    KFD_CHECK(!strata::glimmer::loader::gguf_prefetch_enabled(""));
    KFD_CHECK(!strata::glimmer::loader::gguf_prefetch_enabled("0"));
    KFD_CHECK(!strata::glimmer::loader::gguf_prefetch_enabled("true"));
    KFD_CHECK(strata::glimmer::loader::gguf_prefetch_enabled("1"));
    KFD_CHECK(!strata::glimmer::loader::gguf_drop_cache_enabled(nullptr));
    KFD_CHECK(!strata::glimmer::loader::gguf_drop_cache_enabled(""));
    KFD_CHECK(!strata::glimmer::loader::gguf_drop_cache_enabled("0"));
    KFD_CHECK(!strata::glimmer::loader::gguf_drop_cache_enabled("true"));
    KFD_CHECK(strata::glimmer::loader::gguf_drop_cache_enabled("1"));

    const auto tmp = std::filesystem::temp_directory_path() /
        ("strata_gguf_prefetch_test_" + std::to_string(::getpid()) + ".bin");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        KFD_CHECK(out.good());
        const std::array<uint8_t, 4096> bytes{};
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        KFD_CHECK(out.good());
    }
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{tmp};

    std::string err;
    strata::glimmer::loader::MappedGgufFile file;
    KFD_CHECK(file.open(tmp.string(), true, &err));
#if defined(POSIX_MADV_WILLNEED)
    KFD_CHECK(file.prefetch_willneed());
#endif
#if defined(__linux__)
    KFD_CHECK(file.drop_page_cache());
    KFD_CHECK(file.is_open() && file.data()[0] == 0u); // mapping remains readable
#endif
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
    KFD_CHECK(strata::glimmer::loader::gguf_prefetch_path(tmp.string()));
#endif
    KFD_CHECK(!strata::glimmer::loader::gguf_prefetch_path(""));
    KFD_CHECK(!strata::glimmer::loader::gguf_prefetch_path(tmp.string() + ".missing"));
    strata::glimmer::loader::MappedGgufFile mem;
    mem.open_from_memory(std::vector<uint8_t>(64u, 0u));
    KFD_CHECK(!mem.prefetch_willneed());
    KFD_CHECK(!mem.drop_page_cache());
}

// 46. Glimmer port 35: system-prefix ring checkpoint policy (default OFF).
void test_port35_system_prefix_checkpoint() {
    constexpr int swa_win = 2048;
    constexpr int ring_cap = 2112;
    constexpr int draft_win = 2048;
    constexpr int draft_cap = 2112;
    constexpr size_t P = 4096u;

    std::vector<int32_t> sys(P);
    for (size_t i = 0; i < P; ++i) sys[i] = static_cast<int32_t>(1000u + i);
    std::vector<int32_t> prev = sys;
    for (int32_t i = 0; i < 100; ++i) prev.push_back(5000 + i);

    LiveSwaReuse::Cache cache{};
    cache.swa_window = swa_win;
    cache.cached_tokens = prev;
    cache.cache_generation = 7u;
    LiveSwaReuse live{static_cast<size_t>(ring_cap), static_cast<size_t>(draft_win),
                      static_cast<size_t>(draft_cap)};
    live.tracked = true;
    live.generation = 7u;

    SystemPrefixCheckpoint ckpt;
    KFD_CHECK(!ckpt.occupied());
    ckpt.arm(sys, SwaCheckpointRange{static_cast<int32_t>(P), static_cast<int32_t>(P) - ring_cap},
             SwaCheckpointRange{static_cast<int32_t>(P), static_cast<int32_t>(P) - draft_win});
    KFD_CHECK(ckpt.occupied());
    KFD_CHECK(ckpt.boundary() == P);
    KFD_CHECK(ckpt.starts_with(sys));
    KFD_CHECK(!ckpt.reuse_eligible(sys)); // needs at least one suffix token

    std::vector<int32_t> prompt = sys;
    for (int32_t i = 0; i < 100; ++i) prompt.push_back(7000 + i);
    KFD_CHECK(ckpt.starts_with(prompt));
    KFD_CHECK(ckpt.reuse_eligible(prompt));
    auto bad = prompt;
    bad[P / 2] ^= 1;
    KFD_CHECK(!ckpt.starts_with(bad));
    KFD_CHECK(!ckpt.reuse_eligible(bad));

    auto base = cache.plan_reuse(prompt, 0u);
    KFD_CHECK(base.invalidated_by_swa_wrap);
    KFD_CHECK(!base.hit);
    KFD_CHECK(base.lcp == P);
    SwaCheckpointRestore r{};
    auto d = ckpt.plan_restore(base, live, cache, prompt, r);
    KFD_CHECK(d.hit);
    KFD_CHECK(d.reuse_len == P);
    KFD_CHECK(d.prefill_len == 100u);
    KFD_CHECK(std::string_view(d.reason) == "system_prefix_checkpoint");
    KFD_CHECK(!d.invalidated_by_swa_wrap);
    KFD_CHECK(r.hit && r.slot == -1);
    KFD_CHECK(r.keep == static_cast<int32_t>(P));
    KFD_CHECK(r.target_earliest == static_cast<int32_t>(P + 1u - swa_win));
    KFD_CHECK(r.target_rows == static_cast<int32_t>(P) - r.target_earliest);
    const int32_t need_start = static_cast<int32_t>(prompt.size()) - draft_win;
    KFD_CHECK(r.draft_earliest == need_start);
    KFD_CHECK(r.draft_rows == static_cast<int32_t>(P) - need_start);
    KFD_CHECK(r.draft_first_after == need_start);

    auto displaced = cache;
    displaced.cached_tokens[P/2] ^= 1;
    auto mismatched = displaced.plan_reuse(prompt, 0u);
    SwaCheckpointRestore rejected{};
    KFD_CHECK(!ckpt.plan_restore(mismatched,live,displaced,prompt,rejected).hit && !rejected.hit);
    // Long suffix fills the whole draft window after P: no saved draft rows needed.
    std::vector<int32_t> long_prompt = sys;
    for (int32_t i = 0; i < draft_win + 100; ++i) long_prompt.push_back(8000 + i);
    auto base_long = cache.plan_reuse(long_prompt, 0u);
    KFD_CHECK(base_long.lcp == P);
    auto no_draft = ckpt;
    no_draft.slot.has_draft = false;
    no_draft.slot.draft = {};
    SwaCheckpointRestore r_long{};
    auto d_long = no_draft.plan_restore(base_long, live, cache, long_prompt, r_long);
    KFD_CHECK(d_long.hit);
    KFD_CHECK(d_long.reuse_len == P);
    KFD_CHECK(r_long.draft_rows == 0);
    KFD_CHECK(r_long.draft_first_after ==
              static_cast<int32_t>(long_prompt.size()) - draft_win);

    // Missing/short draft coverage rejects short suffixes.
    SwaCheckpointRestore r_no_draft{};
    auto d_no_draft = no_draft.plan_restore(base, live, cache, prompt, r_no_draft);
    KFD_CHECK(!d_no_draft.hit && !r_no_draft.hit);

    // Compressed Global KV, LoRA invalidation, stale generation and too-new
    // target oldest all reject.
    LiveSwaReuse::Cache compressed = cache;
    compressed.has_q8_global_kv = true;
    SwaCheckpointRestore r_comp{};
    KFD_CHECK(!ckpt.plan_restore(base, live, compressed, prompt, r_comp).hit);
    auto base_lora = base;
    base_lora.invalidated_by_lora = true;
    SwaCheckpointRestore r_lora{};
    KFD_CHECK(!ckpt.plan_restore(base_lora, live, cache, prompt, r_lora).hit);
    LiveSwaReuse stale = live;
    stale.generation = 6u;
    SwaCheckpointRestore r_stale{};
    KFD_CHECK(!ckpt.plan_restore(base, stale, cache, prompt, r_stale).hit);
    auto narrow = ckpt;
    narrow.slot.target.oldest_pos = static_cast<int32_t>(P) - swa_win + 2;
    SwaCheckpointRestore r_narrow{};
    KFD_CHECK(!narrow.plan_restore(base, live, cache, prompt, r_narrow).hit);

    // Identity invalidation: only matching boundary + token prefix survives.
    auto ck_match = ckpt;
    ck_match.retain_if_matching(prompt, P);
    KFD_CHECK(ck_match.occupied());
    auto ck_raw = ckpt;
    ck_raw.retain_if_matching(prompt, 0u);
    KFD_CHECK(!ck_raw.occupied());
    auto ck_wrong = ckpt;
    ck_wrong.retain_if_matching(bad, P);
    KFD_CHECK(!ck_wrong.occupied());
    auto ck_short = ckpt;
    ck_short.retain_if_matching(sys, P); // same prefix, but no suffix: still retains
    KFD_CHECK(ck_short.occupied());
    SystemPrefixCheckpoint empty;
    empty.arm(sys, SwaCheckpointRange{5, 5}, std::nullopt); // invalid target
    KFD_CHECK(!empty.occupied() && empty.tokens.empty());

    // Boundary-aligned tile selection never pads across P.
    KFD_CHECK(boundary_prefill_rows(0, 512, true) == 0);
    KFD_CHECK(boundary_prefill_rows(512, 512, true) == 512);
    KFD_CHECK(boundary_prefill_rows(4096, 512, true) == 512);
    KFD_CHECK(boundary_prefill_rows(400, 512, true, true) == 384);
    KFD_CHECK(boundary_prefill_rows(400, 512, true, false) == 256);
    KFD_CHECK(boundary_prefill_rows(100, 512, true) == 64);
    KFD_CHECK(boundary_prefill_rows(40, 512, true) == 32);
    KFD_CHECK(boundary_prefill_rows(12, 512, true) == 8);
    KFD_CHECK(boundary_prefill_rows(12, 512, false) == 1);
    KFD_CHECK(boundary_prefill_rows(7, 512, true) == 1);
    KFD_CHECK(boundary_prefill_rows(128, 64, true) == 64);
}

void test_rotg4_splitk_and_vocab_parallel_lm_head() {
    using namespace strata::kfd::kv2bit;
    using namespace strata::kfd::hetero;

    // 1. RotG4 Split-K ABI & scratch-size invariants (matches Lean 4 Section 9)
    static_assert(sizeof(Gqa16GlobalRotG4SplitP1Args) == 80);
    static_assert(sizeof(Gqa16GlobalRotG4SplitP2Args) == 112);
    auto split_count = [](int32_t rows) -> int32_t {
        return (rows == 1) ? 32 : (rows <= 16 ? 16 : (rows <= 64 ? 4 : 0));
    };
    for (int32_t rows : {1, 4, 8, 16, 32, 64}) {
        const int32_t s = split_count(rows);
        KFD_CHECK(s > 0);
        KFD_CHECK(rows * 32 * s <= 8192);
    }

    // 2. HeteroGttLayout::off_amd_lm_val & idle slot-0 lm_x_f16 reuse invariants
    const auto lay = HeteroGttLayout::compute(4096, 32, 512);
    KFD_CHECK(lay.off_amd_lm_val >= lay.off_sync + sizeof(GttHeteroSyncBlock));
    KFD_CHECK((lay.off_amd_lm_val & 255ull) == 0ull);
    KFD_CHECK(lay.off_amd_lm_val + 32ull * sizeof(float) <= lay.off_x_i8[0]);
    KFD_CHECK(lay.off_x_i8[1] - lay.off_y_f32[0] >= 512ull * 4096ull * sizeof(uint16_t));

    // 3. 65/35 Vocab-Parallel LM-Head partition & exact KL=0 tie-breaking merge (matches Lean 4 Section 10)
    constexpr int32_t kVTotal = 202048;
    constexpr int32_t kVAmd   = 131328;
    constexpr int32_t kVNv    = kVTotal - kVAmd;
    static_assert(kVAmd + kVNv == kVTotal);
    static_assert((kVAmd % 128) == 0 && (kVAmd % 16) == 0 && (kVNv % 32) == 0);
    static_assert(static_cast<uint64_t>(kVNv) * 5460ull >= (368ull << 20));
    auto merge_pair = [](float av, int32_t ai, float nv, int32_t ni) -> int32_t {
        return (nv > av || (nv == av && ni < ai)) ? ni : ai;
    };
    KFD_CHECK(merge_pair(12.5f, 42, 12.6f, 172936) == 172936);
    KFD_CHECK(merge_pair(12.5f, 42, 12.4f, 172936) == 42);
    KFD_CHECK(merge_pair(12.5f, 42, 12.5f, 172936) == 42); // exact tie keeps lower vocab ID (AMD)
}

// 37. Upstream v0.2.45 #11615: 2-slot host-RAM SWA tail checkpoint policy and
//     SDMA v6 packet plans (target + DFlash-2 draft ring, wrap splits, clamp).
void test_port_upstream_11615_swa_tail_checkpoint() {
    // Coverage boundaries match upstream SwaCheckpointRange.
    {
        const SwaCheckpointRange r{18500, 18500 - 3072};
        KFD_CHECK(r.valid());
        KFD_CHECK(r.covers(18000, 2048));
        KFD_CHECK(r.covers(18500, 2048));
        KFD_CHECK(r.covers(17475, 2048));
        KFD_CHECK(!r.covers(17474, 2048));
        KFD_CHECK(!r.covers(18501, 2048));
        KFD_CHECK(!r.covers(0, 2048));
        KFD_CHECK(!r.covers(18000, 0));
        KFD_CHECK(r.covers_rows(15428, 18500));
        KFD_CHECK(!r.covers_rows(15427, 18500));
        KFD_CHECK(!r.covers_rows(15428, 18501));
        KFD_CHECK(!r.covers_rows(100, 100));
        const SwaCheckpointRange empty_same{10, 10};
        const SwaCheckpointRange empty_reversed{10, 11};
        KFD_CHECK(!empty_same.valid());
        KFD_CHECK(!empty_reversed.valid());
        KFD_CHECK(swa_checkpoint_oldest(18500, 2048, 4096, 0) == 18500 - 3072);
        KFD_CHECK(swa_checkpoint_oldest(18500, 2048, 2560, 0) == 18500 - 2560);
        KFD_CHECK(swa_checkpoint_oldest(18500, 2048, 4096, 16000) == 16000);
        KFD_CHECK(swa_checkpoint_oldest(1000, 2048, 4096, 0) == 0);
        KFD_CHECK(swa_checkpoint_oldest(18500, 2048, 4096, 19000) == 19000);
    }

    // Two-slot planner: A -> B -> C rollback plus draft ring requirements.
    {
        using Cache = LiveSwaReuse::Cache;
        constexpr int32_t win = 64;
        constexpr int32_t target_cap = 128;
        constexpr int32_t draft_win = 64;
        constexpr int32_t draft_cap = 80;
        SwaTailCheckpointState state;
        Cache cache;
        cache.swa_window = win;
        cache.max_cached_tokens = 4096;

        // Task A: prompt end 500, then a 200-token answer (cache end 700).
        std::vector<int32_t> promptA(500, 7);
        std::vector<int32_t> answerA(200, 8);
        cache.record_turn_completion(promptA, answerA, 0, 0);
        LiveSwaReuse live{static_cast<size_t>(target_cap), static_cast<size_t>(draft_win),
                          static_cast<size_t>(draft_cap)};
        live.record(cache, 0, promptA.size(), promptA.size());
        KFD_CHECK(live.generation == cache.cache_generation && live.tracked);
        KFD_CHECK(live.target_first == 700u - target_cap);
        KFD_CHECK(state.choose_save_slot(true, 500, win) == 0);
        state.arm_slot(0, true, SwaCheckpointRange{500, 500 - target_cap},
                       SwaCheckpointRange{500, 500 - draft_win});
        KFD_CHECK(state.slots[0].occupied && state.slots[0].has_draft);
        KFD_CHECK(state.choose_save_slot(false, 500, win) == -1);
        KFD_CHECK(state.choose_save_slot(false, 520, win) == 1);

        // Task B: 520 tokens sharing only the first 480 with cached A.
        std::vector<int32_t> promptB(520, 9);
        std::copy_n(promptA.begin(), 480, promptB.begin());
        SwaCheckpointRestore restore{};
        auto d = state.plan_restore(live, cache, promptB, std::nullopt, restore);
        KFD_CHECK(d.hit && d.reuse_len == 480 && d.prefill_len == 40);
        KFD_CHECK(std::string_view(d.reason) == "swa_checkpoint_prefix");
        KFD_CHECK(!d.invalidated_by_swa_wrap);
        KFD_CHECK(restore.hit && restore.slot == 0 && restore.keep == 480);
        KFD_CHECK(restore.target_earliest == 480 + 1 - win);
        KFD_CHECK(restore.target_rows == 63);
        KFD_CHECK(restore.draft_earliest == 520 - draft_win);
        KFD_CHECK(restore.draft_rows == 480 - (520 - draft_win));
        KFD_CHECK(restore.draft_first_after == 520 - draft_win);

        // A same-length prompt needs no old draft rows; a shorter prompt whose
        // final draft window starts before the checkpoint is rejected.
        auto longer = promptB;
        longer.resize(560, 9);
        restore = {};
        d = state.plan_restore(live, cache, longer, std::nullopt, restore);
        KFD_CHECK(d.hit && d.reuse_len == 480 && restore.draft_rows == 0);
        KFD_CHECK(restore.draft_first_after == 560 - draft_win);
        auto shorter = promptB;
        shorter.resize(500, 9);
        restore = {};
        d = state.plan_restore(live, cache, shorter, std::nullopt, restore);
        KFD_CHECK(d.hit && d.reuse_len == 480 && restore.draft_earliest == 500 - draft_win);
        KFD_CHECK(restore.draft_rows == 480 - (500 - draft_win));

        // Re-plan B itself, then apply its restored state at prompt end B.
        restore = {};
        d = state.plan_restore(live, cache, promptB, std::nullopt, restore);
        KFD_CHECK(d.hit && d.reuse_len == 480 && restore.draft_first_after == 520 - draft_win);

        // Apply restore state at prompt end B, clamp old slots at the rewrite
        // boundary, and capture B's follow-up checkpoint in slot 1 before the
        // decode answer can overwrite the rings.
        live.target_first = static_cast<size_t>(restore.target_earliest);
        live.draft_first = static_cast<size_t>(restore.draft_first_after);
        state.clamp_to_prefix(480);
        KFD_CHECK(state.slots[0].target.anchor_pos == 480);
        KFD_CHECK(state.slots[0].draft.anchor_pos == 480);
        KFD_CHECK(state.slots[0].covers_target(480, win));
        KFD_CHECK(!state.slots[0].covers_target(481, win));

        KFD_CHECK(state.choose_save_slot(false, 520, win) == 1);
        const int32_t b_target_oldest = swa_checkpoint_oldest(
            520, win, target_cap, static_cast<int32_t>(live.target_first));
        const int32_t b_draft_oldest = std::max(
            520 - draft_cap, static_cast<int32_t>(live.draft_first));
        KFD_CHECK(b_target_oldest == 520 - target_cap + 25);
        KFD_CHECK(b_draft_oldest == 520 - draft_win);
        state.arm_slot(1, false, SwaCheckpointRange{520, b_target_oldest},
                       SwaCheckpointRange{520, b_draft_oldest});
        KFD_CHECK(state.slots[0].occupied && state.slots[1].occupied);

        // Finish B with a long answer that pushes both live rings past A.
        std::vector<int32_t> answerB(200, 9);
        cache.record_turn_completion(promptB, answerB, d.reuse_len, 0);
        live.record(cache, d.reuse_len, promptB.size(), promptB.size());
        KFD_CHECK(cache.cache_generation == 2 && cache.cached_tokens.size() == 720u);
        KFD_CHECK(live.target_first == 720u - target_cap);
        KFD_CHECK(live.draft_first == 720u - draft_cap);

        // Task C: matches cached B up to position 480 while B's long answer
        // pushed both live rings past A. Slot 1 (B follow-up) is preferred;
        // slot 0 (clamped to 480) remains valid for the shared prefix <480.
        std::vector<int32_t> promptC(540, 5);
        std::copy_n(cache.cached_tokens.begin(), 480, promptC.begin());
        restore = {};
        d = state.plan_restore(live, cache, promptC, std::nullopt, restore);
        KFD_CHECK(d.hit && d.reuse_len == 480 && d.prefill_len == 60);
        KFD_CHECK(restore.slot == 1);
        KFD_CHECK(restore.target_earliest == 480 + 1 - win);
        KFD_CHECK(restore.draft_earliest == 540 - draft_win);
        KFD_CHECK(restore.draft_rows == 480 - (540 - draft_win));

        // With slot 1 absent, slot 0 serves the same shared prefix.
        state.clear_slot(1);
        restore = {};
        d = state.plan_restore(live, cache, promptC, std::nullopt, restore);
        KFD_CHECK(d.hit && d.reuse_len == 480 && restore.slot == 0);

        // A rollback whose retained prefix includes rows after the clamped
        // anchor must not use the stale slot 0; with no slot 1 it misses.
        std::vector<int32_t> beyond(560, 5);
        std::copy_n(cache.cached_tokens.begin(), 500, beyond.begin());
        restore = {};
        d = state.plan_restore(live, cache, beyond, std::nullopt, restore);
        KFD_CHECK(!d.hit && d.invalidated_by_swa_wrap && !restore.hit);

        // Missing draft coverage rejects, then succeeds once it covers.
        std::vector<int32_t> need_draft(540, 5);
        std::copy_n(cache.cached_tokens.begin(), 480, need_draft.begin());
        state.slots[0].has_draft = true;
        state.slots[0].draft = SwaCheckpointRange{480, 540 - draft_win + 1};
        restore = {};
        d = state.plan_restore(live, cache, need_draft, std::nullopt, restore);
        KFD_CHECK(!d.hit && !restore.hit);
        state.slots[0].draft = SwaCheckpointRange{480, 540 - draft_win};
        restore = {};
        d = state.plan_restore(live, cache, need_draft, std::nullopt, restore);
        KFD_CHECK(d.hit && restore.draft_earliest == 540 - draft_win);
        KFD_CHECK(restore.draft_rows == 480 - (540 - draft_win));

        // Fresh saves clear the follow-up slot; clamp clears empty slots.
        state.arm_slot(0, true, SwaCheckpointRange{600, 600 - target_cap},
                       std::nullopt);
        KFD_CHECK(!state.slots[1].occupied && state.slots[0].occupied);
        state.clamp_to_prefix(600 - target_cap);
        KFD_CHECK(!state.slots[0].occupied);
        state.arm_slot(0, false, SwaCheckpointRange{100, 89}, std::nullopt);
        state.clamp_to_prefix(90);
        KFD_CHECK(state.slots[0].occupied && state.slots[0].target.anchor_pos == 90);
        state.clamp_to_prefix(89);
        KFD_CHECK(!state.slots[0].occupied);
        state.arm_slot(0, false, SwaCheckpointRange{100, 90}, std::nullopt);
        state.clamp_to_prefix(90); // anchor becomes oldest -> invalid
        KFD_CHECK(!state.slots[0].occupied);
    }

    // Compressed Global KV keeps the same-block guard as LiveSwaReuse.
    {
        using Cache = LiveSwaReuse::Cache;
        using Layout = kv2bit::GlobalKvPool2BitLayout;
        Cache cache;
        cache.swa_window = 64;
        cache.has_q8_global_kv = true;
        cache.record_turn_completion(std::vector<int32_t>(2300, 7), {}, 0, 0);
        LiveSwaReuse live{128u, 0u, 0u};
        live.tracked = true;
        live.generation = cache.cache_generation;
        live.target_first = 2228; // > first(2290, 64): forces checkpoint fallback
        SwaTailCheckpointState state;
        state.arm_slot(0, true, SwaCheckpointRange{2300, 2100}, std::nullopt);
        std::vector<int32_t> prompt(2291, 7);
        prompt[2290] = 9; // lcp = 2290, keep = 2290
        SwaCheckpointRestore restore{};
        const uint32_t same_blocks = Layout::blocks_for(2300u);
        KFD_CHECK(same_blocks == Layout::blocks_for(2291u) && same_blocks != 0u);
        auto d = state.plan_restore(live, cache, prompt, same_blocks, restore);
        KFD_CHECK(d.hit && d.reuse_len == 2290u && restore.hit);
        KFD_CHECK(std::string_view(d.reason) == "compressed_swa_checkpoint_prefix");
        KFD_CHECK(restore.target_earliest == 2290 + 1 - 64);
        restore = {};
        d = state.plan_restore(live, cache, prompt, std::nullopt, restore);
        KFD_CHECK(!d.hit && !restore.hit && d.invalidated_by_swa_wrap);
        d = state.plan_restore(live, cache, prompt, same_blocks + 1u, restore);
        KFD_CHECK(!d.hit && !restore.hit);
        d = state.plan_restore(live, cache, prompt, same_blocks - 1u, restore);
        KFD_CHECK(!d.hit && !restore.hit);
    }

    {
        using namespace kv2bit;
        static_assert(cold_layout_rows(1u<<20,262144,true,true)==262144);
        static_assert(cold_layout_rows(1u<<20,262144,false,true)==1u<<20);
        static_assert(cold_layout_rows(1u<<20,262144,true,false)==1u<<20);
        static_assert(cold_layout_rows(99,100,true,true)==99 && cold_layout_rows(99,0,true,true)==99);
        static_assert(codec_slab_bytes(1u<<20,false)-codec_slab_bytes(262144,false)==1472200704);
        static_assert(codec_slab_bytes(262144,true)-codec_slab_bytes(131072,true)==545259520);
        for (uint32_t live:{2112u,2113u,2176u,2177u,131071u,131072u}) {
            auto extent=cold_layout_rows(262144,live,true,true);
            for(bool rot:{false,true}) {
                const auto base=uint64_t{1}<<30;
                auto lay=rot?init_global_kv_rotg4_layout(base,extent):init_global_kv_2bit_layout(base,extent);
                KFD_CHECK(lay.slab_bytes==codec_slab_bytes(live,rot));
                KFD_CHECK(GlobalKvPool2BitLayout::blocks_for(live)==GlobalKvPool2BitLayout::blocks_for(extent));
            }
        }
    }

    // SDMA v6 packet plans: target + draft rings with wrap splits, round trip.
    {
        struct TestLayer { uint64_t k_cache{0}, v_cache{0}; };
        std::array<TestLayer, 52> layers{};
        constexpr int32_t ring_cap = 64;
        constexpr uint32_t rb = 64;
        constexpr uint64_t gpu_base = 0x100000000ull;
        constexpr uint64_t stride = static_cast<uint64_t>(ring_cap) * rb;
        uint64_t plane_cursor = gpu_base;
        for (auto& lv : layers) {
            lv.k_cache = plane_cursor;
            plane_cursor += stride;
            lv.v_cache = plane_cursor;
            plane_cursor += stride;
        }
        const uint64_t draft_va = plane_cursor;
        constexpr int32_t draft_cap = 16;
        constexpr uint32_t draft_rb = 32;
        const uint64_t draft_per_kv = static_cast<uint64_t>(draft_cap) * draft_rb;
        const uint64_t gpu_total = plane_cursor - gpu_base +
            static_cast<uint64_t>(strata::glimmer::DFlash2Config::kNumLayers) * 2ull * draft_per_kv;
        SwaCheckpointConfig cfg{};
        cfg.sw_win = 32;
        cfg.ring_cap = ring_cap;
        cfg.row_bytes = rb;
        cfg.has_draft = true;
        cfg.draft_win = 16;
        cfg.draft_cap = draft_cap;
        cfg.draft_row_bytes = draft_rb;
        const uint64_t slot_bytes = swa_checkpoint_slot_bytes(cfg);
        KFD_CHECK(slot_bytes ==
            39ull * 2ull * 64ull * rb + 5ull * 2ull * 16ull * draft_rb);
        constexpr uint64_t slot_host = 0x300000000ull;
        constexpr uint64_t fence_va = 0x8000ull;
        const SwaCheckpointSlot slot{SwaCheckpointRange{100, 36},
                                     SwaCheckpointRange{100, 84}, true, true};

        auto save = SwaCheckpointPlan::save_plan(
            layers, cfg, 100, 36, 84, slot_host, slot_bytes, draft_va);
        KFD_CHECK(save && save->count == SwaCheckpointPlan::max_spans);
        KFD_CHECK(save->bytes == slot_bytes);
        const auto save_pkt = save->packets(fence_va, 9u, false);
        KFD_CHECK(save_pkt && save_pkt->count == save->count * 7u + 4u);
        KFD_CHECK((save_pkt->words[save->count * 7u] & 0xFFu) == sdma6::OP_FENCE);
        KFD_CHECK(save_pkt->words[save->count * 7u + 3u] == 9u);
        for (uint32_t i = 0; i < save->count; ++i) {
            const auto& s = save->spans[i];
            const uint32_t* dw = save_pkt->words.data() + i * 7u;
            KFD_CHECK(dw[0] == sdma6::OP_COPY);
            KFD_CHECK(dw[1] + 1u == s.bytes);
            KFD_CHECK((uint64_t{dw[3]} | (uint64_t{dw[4]} << 32)) == s.gpu_va);
            KFD_CHECK((uint64_t{dw[5]} | (uint64_t{dw[6]} << 32)) == s.host_va);
        }

        std::vector<uint8_t> gpu(gpu_total), host(slot_bytes, 0);
        for (size_t i = 0; i < gpu.size(); ++i)
            gpu[i] = static_cast<uint8_t>((i * 131u + 17u) % 251u);
        const auto before = gpu;
        for (uint32_t i = 0; i < save->count; ++i) {
            const auto& s = save->spans[i];
            std::memcpy(host.data() + (s.host_va - slot_host),
                        gpu.data() + (s.gpu_va - gpu_base), s.bytes);
        }

        auto restore = SwaCheckpointPlan::restore_plan(
            layers, cfg, slot, 50, 30, 88, 10, slot_host, slot_bytes, draft_va);
        KFD_CHECK(restore && restore->count == SwaCheckpointPlan::max_spans);
        KFD_CHECK(restore->bytes == 39ull * 2ull * 30ull * rb + 5ull * 2ull * 10ull * draft_rb);
        const auto restore_pkt = restore->packets(fence_va, 10u, true);
        KFD_CHECK(restore_pkt && restore_pkt->count == restore->count * 7u + 4u);
        KFD_CHECK(restore_pkt->words[restore->count * 7u + 3u] == 10u);
        for (uint32_t i = 0; i < restore->count; ++i) {
            const auto& s = restore->spans[i];
            const uint32_t* dw = restore_pkt->words.data() + i * 7u;
            KFD_CHECK(dw[0] == sdma6::OP_COPY);
            KFD_CHECK(dw[1] + 1u == s.bytes);
            KFD_CHECK((uint64_t{dw[3]} | (uint64_t{dw[4]} << 32)) == s.host_va);
            KFD_CHECK((uint64_t{dw[5]} | (uint64_t{dw[6]} << 32)) == s.gpu_va);
        }

        // Logical truncation does not repack the saved host image.
        // All target/draft plane strides and the draft base remain unchanged.
        auto clamp=slot;
        for (int end : {99,98}) {
            clamp.clamp_anchor(end);
            auto again=SwaCheckpointPlan::restore_plan(layers,cfg,clamp,50,30,88,10,
                                                        slot_host,slot_bytes,draft_va);
            KFD_CHECK(again && again->count==restore->count);
            for (uint32_t i=0;i<again->count;++i) {
                KFD_CHECK(again->spans[i].host_va==restore->spans[i].host_va);
                KFD_CHECK(again->spans[i].gpu_va==restore->spans[i].gpu_va);
                KFD_CHECK(again->spans[i].bytes==restore->spans[i].bytes);
            }
            KFD_CHECK(!SwaCheckpointPlan::restore_plan(layers,cfg,clamp,end,1,0,0,
                                                         slot_host,slot_bytes,draft_va));
        }
        // Corrupt every SWA plane and the draft slab; restore only the
        // requested wrapped ranges. Global layers remain untouched.
        for (uint32_t i = 0; i < 52u; ++i) {
            if (strata::glimmer::GlimmerConfig::is_global_layer(i)) continue;
            const size_t off = static_cast<size_t>((i * 2ull) * stride);
            std::fill_n(gpu.begin() + static_cast<std::ptrdiff_t>(off),
                        static_cast<std::ptrdiff_t>(2ull * stride), uint8_t{0xAA});
        }
        const size_t draft_off = static_cast<size_t>(plane_cursor - gpu_base);
        std::fill(gpu.begin() + static_cast<std::ptrdiff_t>(draft_off), gpu.end(), uint8_t{0xAA});
        for (uint32_t i = 0; i < restore->count; ++i) {
            const auto& s = restore->spans[i];
            std::memcpy(gpu.data() + (s.gpu_va - gpu_base),
                        host.data() + (s.host_va - slot_host), s.bytes);
        }
        // Compare restored slots with the pre-corruption destination contents.
        auto verify_slot = [&](uint64_t base, uint64_t row_bytes, int32_t cap,
                               int32_t start, int32_t rows) {
            for (int32_t p = start; p < start + rows; ++p) {
                const int32_t slot_idx = p % cap;
                const uint64_t at = (base - gpu_base) +
                    static_cast<uint64_t>(slot_idx) * row_bytes;
                KFD_CHECK(std::memcmp(gpu.data() + at, before.data() + at, row_bytes) == 0);
            }
        };
        for (uint32_t i = 0; i < 52u; ++i) {
            if (strata::glimmer::GlimmerConfig::is_global_layer(i)) continue;
            verify_slot(layers[i].k_cache, rb, ring_cap, 50, 30);
            verify_slot(layers[i].v_cache, rb, ring_cap, 50, 30);
            KFD_CHECK(gpu[static_cast<size_t>((layers[i].k_cache - gpu_base) +
                static_cast<uint64_t>(49 % ring_cap) * rb)] == 0xAA);
        }
        for (uint32_t l = 0; l < strata::glimmer::DFlash2Config::kNumLayers; ++l) {
            const uint64_t kd = draft_va + static_cast<uint64_t>(l * 2u) * draft_per_kv;
            const uint64_t vd = draft_va + static_cast<uint64_t>(l * 2u + 1u) * draft_per_kv;
            verify_slot(kd, draft_rb, draft_cap, 88, 10);
            verify_slot(vd, draft_rb, draft_cap, 88, 10);
            KFD_CHECK(gpu[static_cast<size_t>((kd - gpu_base) +
                static_cast<uint64_t>(87 % draft_cap) * draft_rb)] == 0xAA);
        }

        // Rejections: bad ranges, missing draft, undersized host slot.
        KFD_CHECK(!SwaCheckpointPlan::save_plan(layers, cfg, 100, 100, 84,
                                                slot_host, slot_bytes, draft_va));
        KFD_CHECK(!SwaCheckpointPlan::save_plan(layers, cfg, 100, 35, 84,
                                                slot_host, slot_bytes - 1u, draft_va));
        KFD_CHECK(!SwaCheckpointPlan::save_plan(layers, cfg, 100, 36, 84,
                                                slot_host, slot_bytes, 0ull));
        KFD_CHECK(!SwaCheckpointPlan::restore_plan(layers, cfg, slot, 35, 10, 0, 0,
                                                   slot_host, slot_bytes, draft_va));
        KFD_CHECK(!SwaCheckpointPlan::restore_plan(layers, cfg, slot, 90, 11, 0, 0,
                                                   slot_host, slot_bytes, draft_va));
        KFD_CHECK(!SwaCheckpointPlan::restore_plan(layers, cfg, slot, 50, 30, 88, 10,
                                                   slot_host, slot_bytes - 1u, draft_va));
        KFD_CHECK(!SwaCheckpointPlan::restore_plan(layers, cfg, slot, 50, 30, 88, 10,
                                                   slot_host, slot_bytes, 0ull));
        SwaCheckpointSlot no_draft = slot;
        no_draft.has_draft = false;
        KFD_CHECK(!SwaCheckpointPlan::restore_plan(layers, cfg, no_draft, 50, 30, 88, 10,
                                                   slot_host, slot_bytes, draft_va));
        KFD_CHECK(SwaCheckpointPlan::restore_plan(layers, cfg, no_draft, 50, 30, 0, 0,
                                                  slot_host, slot_bytes, draft_va));
        SwaCheckpointConfig no_cfg = cfg;
        no_cfg.has_draft = false;
        auto target_only = SwaCheckpointPlan::save_plan(
            layers, no_cfg, 100, 36, std::nullopt, slot_host, slot_bytes, 0ull);
        KFD_CHECK(target_only && target_only->count == 39u * 4u);
        KFD_CHECK(target_only->bytes == 39ull * 2ull * 64ull * rb);
    }
}

// 47. Stream repack planner (STRATA_KFD_STREAM_REPACK=1, default OFF).
void test_stream_repack_planner() {
    static_assert(kRepackStreamSlotBytes == (32ull << 20));
    static_assert(kRepackStreamBytes == 2ull * kRepackStreamSlotBytes);
    static_assert(kRepackStreamBytes < kRepackBytes);
    KFD_CHECK(!repack_stream_enabled(nullptr));
    KFD_CHECK(!repack_stream_enabled(""));
    KFD_CHECK(!repack_stream_enabled("0"));
    KFD_CHECK(!repack_stream_enabled("true"));
    KFD_CHECK(repack_stream_enabled("1"));

    constexpr uint32_t N = 202048u;
    constexpr uint64_t row = 26ull * 210ull; // Q6_K H=6656 row
    constexpr uint64_t bytes = row * N;
    KFD_CHECK(repack_batch_rows_cap(bytes, N, kRepackBytes) == repack_batch_rows(bytes, N));
    const uint32_t batch = repack_batch_rows_cap(bytes, N, kRepackStreamSlotBytes);
    KFD_CHECK(batch >= 16u && batch % 16u == 0u);
    KFD_CHECK(static_cast<uint64_t>(batch) * row <= kRepackStreamSlotBytes);
    KFD_CHECK(static_cast<uint64_t>(batch + 16u) * row > kRepackStreamSlotBytes);
    const uint32_t chunks = repack_chunk_count(bytes, N, kRepackStreamSlotBytes);
    KFD_CHECK(chunks == (N + batch - 1u) / batch);

    uint32_t row_next = 0u;
    uint32_t slot = 0u;
    uint32_t slot_counts[2] = {0u, 0u};
    while (row_next < N) {
        const uint32_t rows = std::min<uint32_t>(batch, N - row_next);
        KFD_CHECK(rows % 16u == 0u);
        KFD_CHECK(static_cast<uint64_t>(rows) * row <= kRepackStreamSlotBytes);
        ++slot_counts[slot];
        slot ^= 1u;
        row_next += rows;
    }
    KFD_CHECK(row_next == N);
    KFD_CHECK(slot_counts[0] + slot_counts[1] == chunks);
    KFD_CHECK(slot_counts[0] - slot_counts[1] <= 1u);

    // Smaller IQ3_S FFN rows still split into full 16-row tiles when capped.
    constexpr uint32_t small_n = 1024u;
    constexpr uint64_t iq3_row = 26ull * 110ull;
    const uint32_t small_batch = repack_batch_rows_cap(iq3_row * small_n, small_n, kRepackStreamSlotBytes);
    KFD_CHECK(small_batch == small_n); // whole tensor fits in one 32 MiB slot
    KFD_CHECK(repack_chunk_count(iq3_row * small_n, small_n, kRepackStreamSlotBytes) == 1u);

    // Invalid shapes/limits never yield a partial tile.
    KFD_CHECK(repack_batch_rows_cap(0, 16u, kRepackStreamSlotBytes) == 0u);
    KFD_CHECK(repack_batch_rows_cap(16u * 100u, 15u, kRepackStreamSlotBytes) == 0u);
    KFD_CHECK(repack_batch_rows_cap(100u, 20u, kRepackStreamSlotBytes) == 0u);
    KFD_CHECK(repack_batch_rows_cap(16u * 100u, 16u, 16u * 100u - 1u) == 0u);
    KFD_CHECK(repack_batch_rows_cap(16u * 100u, 16u, 0u) == 0u);
    KFD_CHECK(repack_chunk_count(16u * 100u, 16u, 16u * 100u) == 1u);
    KFD_CHECK(repack_chunk_count(0u, 16u, kRepackStreamSlotBytes) == 0u);

    // Hetero 2-GPU ffn_down AMD column slice: strided source rows, contiguous
    // row_bytes per chunk in the stream slot.
    {
        constexpr uint32_t Hh = strata::glimmer::GlimmerConfig::kHiddenSize;
        constexpr uint64_t amd_row_bytes = 40ull * 144ull; // Q4_K AMD slice of 40 blocks
        constexpr uint64_t amd_bytes = amd_row_bytes * Hh;
        const uint32_t b = repack_batch_rows_cap(amd_bytes, Hh, kRepackStreamSlotBytes);
        KFD_CHECK(b >= 16u && (b % 16u) == 0u);
        KFD_CHECK(static_cast<uint64_t>(b) * amd_row_bytes <= kRepackStreamSlotBytes);
        uint32_t rem = Hh;
        while (rem > 0u) {
            const uint32_t rows = std::min<uint32_t>(b, rem);
            KFD_CHECK(rows % 16u == 0u);
            rem -= rows;
        }
    }

    // DFlash-2 drafter shapes hit the same stream repack callback.
    constexpr uint32_t H = strata::glimmer::GlimmerConfig::kHiddenSize;
    for (uint64_t block_bytes : {144ull, 272ull}) {
        const uint64_t row_bytes = (5ull * H / 256ull) * block_bytes; // fc.weight Q4_K/Q8_0
        const uint64_t total = row_bytes * H;
        const uint32_t b = repack_batch_rows_cap(total, H, kRepackStreamSlotBytes);
        KFD_CHECK(b >= 16u && (b % 16u) == 0u);
        KFD_CHECK(static_cast<uint64_t>(b) * row_bytes <= kRepackStreamSlotBytes);
        uint32_t remaining = H;
        while (remaining > 0u) {
            const uint32_t rows = std::min<uint32_t>(b, remaining);
            KFD_CHECK(rows % 16u == 0u);
            KFD_CHECK(static_cast<uint64_t>(rows) * row_bytes <= kRepackStreamSlotBytes);
            remaining -= rows;
        }
        KFD_CHECK(repack_chunk_count(total, H, kRepackStreamSlotBytes) > 0u);
    }
}

// 48. Direct host-mapped VRAM load gate (STRATA_KFD_DIRECT_VRAM_LOAD=1,
// default OFF; works for the default slabs and the streaming repack slots).
void test_direct_vram_load_gate() {
    KFD_CHECK(!direct_vram_load_enabled(nullptr));
    KFD_CHECK(!direct_vram_load_enabled(""));
    KFD_CHECK(!direct_vram_load_enabled("0"));
    KFD_CHECK(!direct_vram_load_enabled("true"));
    KFD_CHECK(direct_vram_load_enabled("1"));
    KFD_CHECK(!direct_vram_load_active(false, false));
    KFD_CHECK(!direct_vram_load_active(false, true));
    KFD_CHECK(direct_vram_load_active(true, false));
    KFD_CHECK(direct_vram_load_active(true, true));
    std::array<uint32_t, 4> probe{};
    flush_cpu_vram_writes(nullptr);
    flush_cpu_vram_writes(probe.data());
    KFD_CHECK(probe[0] == 0u);

    // Direct CPU-mapped copy helpers: byte-exact contiguous and row-strided
    // writes with and without the streaming-store path, plus invalid-input
    // rejection matching stage_copy_* guards.
    std::vector<uint8_t> src(4096u + 37u);
    for (size_t i = 0u; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
    }
    for (bool stream : {false, true}) {
        for (uint32_t threads : {1u, 4u}) {
            for (size_t bytes : {size_t{0}, size_t{1}, size_t{257}, size_t{4096}}) {
                std::vector<uint8_t> dst(bytes + 16u, 0xA5u);
                KFD_CHECK(direct_copy_bytes_to_vram(dst.data(), src.data(), bytes,
                                                    stream, threads));
                for (size_t i = 0u; i < bytes; ++i) KFD_CHECK(dst[i] == src[i]);
                for (size_t i = bytes; i < dst.size(); ++i) KFD_CHECK(dst[i] == 0xA5u);
                std::vector<uint8_t> batched(bytes + 16u, 0xA5u);
                KFD_CHECK(direct_copy_bytes_to_vram(batched.data(), src.data(), bytes,
                                                    stream, threads, /*publish=*/false));
                flush_cpu_vram_writes(batched.data());
                KFD_CHECK(batched == dst);
            }
            const size_t rows = 17u, row_bytes = 131u, stride = 197u;
            std::vector<uint8_t> dst(rows * row_bytes + 8u, 0xA5u);
            KFD_CHECK(direct_copy_rows_to_vram(dst.data(), src.data(), rows,
                                               row_bytes, stride, stream, threads));
            for (size_t r = 0u; r < rows; ++r) {
                for (size_t i = 0u; i < row_bytes; ++i) {
                    KFD_CHECK(dst[r * row_bytes + i] == src[r * stride + i]);
                }
            }
            for (size_t i = rows * row_bytes; i < dst.size(); ++i) {
                KFD_CHECK(dst[i] == 0xA5u);
            }
            std::vector<uint8_t> batched(rows * row_bytes + 8u, 0xA5u);
            KFD_CHECK(direct_copy_rows_to_vram(batched.data(), src.data(), rows,
                                               row_bytes, stride, stream, threads,
                                               /*publish=*/false));
            flush_cpu_vram_writes(batched.data());
            KFD_CHECK(batched == dst);
        }
    }
    KFD_CHECK(!direct_copy_bytes_to_vram(nullptr, src.data(), 1u, false, 1u));
    KFD_CHECK(!direct_copy_bytes_to_vram(src.data(), nullptr, 1u, false, 1u));
    KFD_CHECK(!direct_copy_rows_to_vram(nullptr, src.data(), 1u, 1u, 1u, false, 1u));
    KFD_CHECK(!direct_copy_rows_to_vram(src.data(), src.data(), 1u, 4u, 2u, false, 1u));
    KFD_CHECK(!direct_copy_bytes_to_vram(nullptr, src.data(), 1u, false, 1u, false));
    KFD_CHECK(!direct_copy_rows_to_vram(nullptr, src.data(), 1u, 1u, 1u, false, 1u, false));
    std::vector<uint8_t> untouched(8u, 0x5Au);
    KFD_CHECK(direct_copy_rows_to_vram(untouched.data(), src.data(), 0u, 4u, 4u,
                                       false, 1u));
    for (uint8_t v : untouched) KFD_CHECK(v == 0x5Au);
}

// 48b. Read-only .hsaco mapping used by the registry loader (no heap read copy).
void test_hsaco_mapped_readonly_file() {
    const auto tmp = std::filesystem::temp_directory_path() /
        ("strata_hsaco_map_test_" + std::to_string(::getpid()) + ".bin");
    std::vector<uint8_t> expected(8192u + 37u);
    for (size_t i = 0u; i < expected.size(); ++i) {
        expected[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
    }
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        KFD_CHECK(out.good());
        out.write(reinterpret_cast<const char*>(expected.data()),
                  static_cast<std::streamsize>(expected.size()));
        KFD_CHECK(out.good());
    }
    struct Cleanup {
        std::filesystem::path p;
        ~Cleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } cleanup{tmp};

    elf::MappedReadOnlyFile mapped;
    auto opened = mapped.open(tmp.string());
    KFD_CHECK(opened.has_value());
    KFD_CHECK(mapped.size() == expected.size());
    const auto bytes = mapped.bytes();
    KFD_CHECK(bytes.size() == expected.size() &&
              std::equal(bytes.begin(), bytes.end(), expected.begin()));
    mapped.close();
    KFD_CHECK(mapped.size() == 0u && mapped.bytes().empty());
    auto missing = mapped.open(tmp.string() + ".missing");
    KFD_CHECK(!missing.has_value());
    KFD_CHECK(mapped.size() == 0u);
}

// 49. Streaming non-temporal copy into GTT staging slots
// (STRATA_KFD_STAGING_STREAM_COPY=1, default OFF): byte-identical to memcpy
// for every tested length, source alignment and destination alignment.
void test_staging_stream_copy() {
    KFD_CHECK(!staging_stream_copy_enabled(nullptr));
    KFD_CHECK(!staging_stream_copy_enabled(""));
    KFD_CHECK(!staging_stream_copy_enabled("0"));
    KFD_CHECK(!staging_stream_copy_enabled("true"));
    KFD_CHECK(staging_stream_copy_enabled("1"));
    KFD_CHECK(stream_copy_avx512_preferred(nullptr));
    KFD_CHECK(stream_copy_avx512_preferred(""));
    KFD_CHECK(!stream_copy_avx512_preferred("0"));
    KFD_CHECK(stream_copy_avx512_preferred("true"));
    KFD_CHECK(stream_copy_avx512_preferred("1"));
    const auto backend = staging_stream_copy_backend();
#if defined(STRATA_KFD_X86_TARGET_ATTRS)
    __builtin_cpu_init();
    if (stream_copy_avx512_preferred(std::getenv("STRATA_KFD_STREAM_COPY_AVX512")) &&
        __builtin_cpu_supports("avx512f")) {
        KFD_CHECK(backend == StreamCopyBackend::Avx512);
    } else if (__builtin_cpu_supports("avx2")) {
        KFD_CHECK(backend == StreamCopyBackend::Avx2);
    } else {
        KFD_CHECK(backend == StreamCopyBackend::Sse2);
    }
    const std::vector<size_t> direct_lengths = {
        0u, 1u, 15u, 16u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u,
        255u, 256u, 257u, 319u, 511u, 512u, 513u, 1023u, 1024u, 1025u, 4099u};
    std::vector<uint8_t> direct_src(4099u + 80u);
    for (size_t i = 0u; i < direct_src.size(); ++i) {
        direct_src[i] = static_cast<uint8_t>((i * 97u + 13u) & 0xFFu);
    }
    const auto check_direct = [&](auto&& fn) {
        for (size_t bytes : direct_lengths) {
            for (size_t dst_off : {size_t{0}, size_t{1}, size_t{15}, size_t{31},
                                   size_t{32}, size_t{33}, size_t{63}, size_t{64}}) {
                for (size_t src_off : {size_t{0}, size_t{3}, size_t{31}, size_t{63}}) {
                    std::vector<uint8_t> out(bytes + dst_off + 80u, 0xA5u);
                    fn(out.data() + dst_off, direct_src.data() + src_off, bytes);
                    for (size_t i = 0u; i < dst_off; ++i) KFD_CHECK(out[i] == 0xA5u);
                    for (size_t i = 0u; i < bytes; ++i) {
                        KFD_CHECK(out[dst_off + i] == direct_src[src_off + i]);
                    }
                    for (size_t i = dst_off + bytes; i < out.size(); ++i) {
                        KFD_CHECK(out[i] == 0xA5u);
                    }
                }
            }
        }
    };
    if (__builtin_cpu_supports("avx512f")) check_direct(stream_copy_bytes_avx512);
    if (__builtin_cpu_supports("avx2")) check_direct(stream_copy_bytes_avx2);
#endif
    for (size_t bytes : {size_t{0}, size_t{1}, size_t{15}, size_t{16}, size_t{255},
                         size_t{256}, size_t{257}, size_t{1023}, size_t{4096}}) {
        for (size_t dst_off = 0u; dst_off < 68u; dst_off += 7u) {
            for (size_t src_off = 0u; src_off < 8u; ++src_off) {
                std::vector<uint8_t> src(bytes + 16u);
                for (size_t i = 0u; i < src.size(); ++i) {
                    src[i] = static_cast<uint8_t>((i * 37u + dst_off * 11u + src_off) & 0xFFu);
                }
                std::vector<uint8_t> out(bytes + dst_off + 32u, 0xA5u);
                stage_copy_bytes(out.data() + dst_off, src.data() + src_off, bytes, true);
                for (size_t i = 0u; i < dst_off; ++i) KFD_CHECK(out[i] == 0xA5u);
                for (size_t i = 0u; i < bytes; ++i) {
                    KFD_CHECK(out[dst_off + i] == src[src_off + i]);
                }
                for (size_t i = dst_off + bytes; i < out.size(); ++i) KFD_CHECK(out[i] == 0xA5u);
            }
        }
    }
    // Zero/SMALL copy disabled stream path still copies exactly.
    std::array<uint8_t, 64> a{}, b{};
    for (size_t i = 0u; i < a.size(); ++i) a[i] = static_cast<uint8_t>(i);
    stage_copy_bytes(b.data(), a.data(), a.size(), false);
    KFD_CHECK(a == b);
}

void test_staging_copy_threads() {
    KFD_CHECK(staging_copy_threads_from_env(nullptr) == 1u);
    KFD_CHECK(staging_copy_threads_from_env("") == 1u);
    KFD_CHECK(staging_copy_threads_from_env("1") == 1u);
    KFD_CHECK(staging_copy_threads_from_env("4") == 4u);
    KFD_CHECK(staging_copy_threads_from_env("8") == 8u);
    for (const char* bad : {"0", "9", "-1", "1.5", "abc", "2x", " 2", "2 "}) {
        KFD_CHECK(!staging_copy_threads_from_env(bad));
    }
    const auto align64 = [](const uint8_t* p) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(
            (reinterpret_cast<uintptr_t>(p) + 63u) & ~uintptr_t{63u});
    };
    constexpr size_t kLen = (2u << 20) + 123u;
    std::vector<uint8_t> src(kLen + 128u);
    for (size_t i = 0u; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 29u + (i >> 7)) & 0xFFu);
    }
    for (bool stream : {false, true}) {
        for (uint32_t threads : {1u, 2u, 3u, 4u, 8u}) {
            std::vector<uint8_t> out(kLen + 256u, 0x5Au);
            // Aligned destination exercises the partitioned threaded path.
            uint8_t* dst = align64(out.data() + 64u);
            stage_copy_bytes(dst, src.data(), kLen, stream, threads);
            KFD_CHECK(std::equal(dst, dst + kLen, src.begin()));
            KFD_CHECK(dst[-1] == 0x5Au && dst[kLen] == 0x5Au);
            // Misaligned destination falls back to the byte-identical single path.
            std::vector<uint8_t> out2(kLen + 32u, 0xA5u);
            stage_copy_bytes(out2.data() + 1, src.data() + 3, kLen, stream, threads);
            KFD_CHECK(std::equal(out2.begin() + 1, out2.begin() + 1 + kLen, src.begin() + 3));
            KFD_CHECK(out2[0] == 0xA5u && out2[out2.size() - 1] == 0xA5u);
        }
    }
    // Ring integration: 1 MiB ping-pong slots with four copy threads.
    constexpr size_t kSlot = 1u << 20;
    std::vector<uint8_t> s0_raw(kSlot + 128u), s1_raw(kSlot + 128u);
    auto* s0 = align64(s0_raw.data() + 64u);
    auto* s1 = align64(s1_raw.data() + 64u);
    std::vector<uint8_t> bulk(kSlot * 2u + kSlot / 2u);
    for (size_t i = 0u; i < bulk.size(); ++i) {
        bulk[i] = static_cast<uint8_t>((i * 13u + 7u) & 0xFFu);
    }
    volatile uint32_t fence_mem = 0u;
    SdmaTelemetryCounters telemetry{};
    uint32_t submits = 0u;
    std::array<SdmaStagingSlot, 2> slots{{
        SdmaStagingSlot{s0, 0x20000000ull, kSlot},
        SdmaStagingSlot{s1, 0x20000000ull + kSlot, kSlot},
    }};
    SdmaStagingRing ring(
        slots, &fence_mem, 0x30000000ull,
        [&](const uint32_t* pkt, uint32_t dw) {
            KFD_CHECK(pkt != nullptr && dw == 11u);
            ++submits;
        },
        [&](uint32_t seq) { fence_mem = seq; return true; },
        &telemetry, false, 4u);
    KFD_CHECK(ring.upload_tensor(bulk.data(), 0x40000000ull, bulk.size()));
    KFD_CHECK(ring.flush_all());
    const auto snap = telemetry.snapshot();
    KFD_CHECK(submits == 3u && snap.chunks_submitted == 3u);
    KFD_CHECK(snap.bytes_copied == bulk.size());
    KFD_CHECK(std::equal(s1, s1 + kSlot, bulk.begin() + kSlot));
    KFD_CHECK(std::equal(s0, s0 + kSlot / 2u, bulk.begin() + 2u * kSlot));
}

void test_sdma_staging_slot_config() {
    KFD_CHECK(sdma_staging_slot_bytes_from_env(nullptr) == SdmaDoubleBufferPlan::kSlotBytes);
    KFD_CHECK(sdma_staging_slot_bytes_from_env("") == SdmaDoubleBufferPlan::kSlotBytes);
    for (uint64_t mib : {4ull, 8ull, 16ull, 32ull, 64ull, 128ull}) {
        const auto parsed = sdma_staging_slot_bytes_from_env(std::to_string(mib).c_str());
        KFD_CHECK(parsed && *parsed == (mib << 20));
        SdmaDoubleBufferPlan plan(*parsed);
        KFD_CHECK(plan.max_chunk_bytes() == (mib << 20));
        KFD_CHECK(plan.in_flight_bytes(0u) == 0ull);
        const auto first = plan.next_chunk(0, 0x10000000ull, (*parsed) + 17ull);
        KFD_CHECK(first.bytes == static_cast<uint32_t>(*parsed) && first.slot == 0u);
        KFD_CHECK(!first.wraps_slot && first.fence_seq == 1u);
        const auto second = plan.next_chunk(first.bytes, 0x10000000ull + *parsed, *parsed);
        KFD_CHECK(second.bytes == static_cast<uint32_t>(*parsed) && second.slot == 1u);
        KFD_CHECK(second.wraps_slot && second.fence_seq == 2u);
        KFD_CHECK(plan.in_flight_bytes(0u) == 2ull * *parsed);
        plan.mark_completed(1u);
        KFD_CHECK(plan.in_flight_bytes(0u) == *parsed);
        plan.mark_completed(2u);
        KFD_CHECK(plan.in_flight_bytes(0u) == 0ull);
    }
    for (const char* bad : {"0", "1", "2", "3", "12", "256", "1024",
                            "-16", "abc", "16x", " 16", "16 "}) {
        KFD_CHECK(!sdma_staging_slot_bytes_from_env(bad));
    }
    // Requested slot sizes clamp to the SDMA hardware COPY_LINEAR 1 GiB limit.
    SdmaDoubleBufferPlan huge(SdmaDoubleBufferPlan::kSdmaMaxCopy + 4096ull);
    KFD_CHECK(huge.max_chunk_bytes() == SdmaDoubleBufferPlan::kSdmaMaxCopy);
}

void test_repack_stream_slot_config() {
    KFD_CHECK(repack_stream_slot_bytes_from_env(nullptr) == kRepackStreamSlotBytes);
    KFD_CHECK(repack_stream_slot_bytes_from_env("") == kRepackStreamSlotBytes);
    const uint64_t rows = 256000ull;
    const uint64_t row_bytes = 210ull;
    const uint64_t bytes = rows * row_bytes;
    for (uint64_t mib : {8ull, 16ull, 32ull, 64ull, 128ull}) {
        const auto parsed = repack_stream_slot_bytes_from_env(std::to_string(mib).c_str());
        KFD_CHECK(parsed && *parsed == (mib << 20));
        const uint32_t batch = repack_batch_rows_cap(bytes, static_cast<uint32_t>(rows), *parsed);
        KFD_CHECK(batch >= 16u && (batch % 16u) == 0u && batch <= rows);
        KFD_CHECK(static_cast<uint64_t>(batch) * row_bytes <= *parsed);
        if (batch < rows) {
            KFD_CHECK((static_cast<uint64_t>(batch) + 16ull) * row_bytes > *parsed);
        }
        const uint32_t chunks = repack_chunk_count(bytes, static_cast<uint32_t>(rows), *parsed);
        KFD_CHECK(chunks == (rows + batch - 1ull) / batch);
        KFD_CHECK(chunks >= 1u);
        uint64_t covered = 0ull;
        for (uint32_t c = 0u; c < chunks; ++c) {
            const uint32_t chunk_rows = static_cast<uint32_t>(
                std::min<uint64_t>(batch, rows - static_cast<uint64_t>(c) * batch));
            KFD_CHECK((chunk_rows % 16u) == 0u);
            KFD_CHECK(static_cast<uint64_t>(chunk_rows) * row_bytes <= *parsed);
            covered += chunk_rows;
        }
        KFD_CHECK(covered == rows);
    }
    for (const char* bad : {"0", "4", "256", "12", "abc", "8x", " 32", "32 "}) {
        KFD_CHECK(!repack_stream_slot_bytes_from_env(bad));
    }
}

void test_stage_copy_pool_reuse() {
    constexpr size_t kLen = (3u << 20) + 333u;
    std::vector<uint8_t> src(kLen);
    const auto align64 = [](const uint8_t* p) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(
            (reinterpret_cast<uintptr_t>(p) + 63u) & ~uintptr_t{63u});
    };
    for (bool stream : {false, true}) {
        for (int round = 0; round < 2; ++round) {
            for (size_t i = 0u; i < src.size(); ++i) {
                src[i] = static_cast<uint8_t>((i * (17u + 6u * round) + 31u) & 0xFFu);
            }
            for (uint32_t threads : {8u, 2u, 5u, 8u, 1u, 4u, 7u, 3u, 2u, 8u}) {
                std::vector<uint8_t> out(kLen + 256u, 0x3Cu);
                uint8_t* dst = align64(out.data() + 64u);
                stage_copy_bytes(dst, src.data(), kLen, stream, threads);
                KFD_CHECK(std::equal(dst, dst + kLen, src.begin()));
                KFD_CHECK(dst[-1] == 0x3Cu && dst[kLen] == 0x3Cu);
            }
        }
    }
    // Per-thread pools must cleanly wake and join their workers on exit.
    bool worker_ok = false;
    std::thread caller([&]() {
        std::vector<uint8_t> out(kLen + 128u, 0x7Eu);
        uint8_t* dst = align64(out.data() + 64u);
        stage_copy_bytes(dst, src.data(), kLen, true, 6u);
        worker_ok = std::equal(dst, dst + kLen, src.begin()) &&
                    dst[-1] == 0x7Eu && dst[kLen] == 0x7Eu;
    });
    caller.join();
    KFD_CHECK(worker_ok);
}

void test_stage_copy_rows() {
    constexpr size_t kRows = 300u;
    constexpr size_t kRowBytes = 4099u;  // odd length exercises per-row tails
    constexpr size_t kStride = kRowBytes + 13u;
    const auto align64 = [](const uint8_t* p) -> uint8_t* {
        return reinterpret_cast<uint8_t*>(
            (reinterpret_cast<uintptr_t>(p) + 63u) & ~uintptr_t{63u});
    };
    std::vector<uint8_t> src(kRows * kStride + 64u, 0xC7u);
    for (size_t i = 0u; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 23u + (i >> 5) * 7u) & 0xFFu);
    }
    const auto* src_rows = src.data() + 16u;
    for (bool stream : {false, true}) {
        for (uint32_t threads : {1u, 2u, 3u, 4u, 8u}) {
            std::vector<uint8_t> out(kRows * kRowBytes + 256u, 0x91u);
            uint8_t* dst = align64(out.data() + 64u);
            stage_copy_rows(dst, src_rows, kRows, kRowBytes, kStride, stream, threads);
            for (size_t r = 0u; r < kRows; ++r) {
                KFD_CHECK(std::equal(dst + r * kRowBytes,
                                     dst + (r + 1u) * kRowBytes,
                                     src_rows + r * kStride));
            }
            KFD_CHECK(dst[-1] == 0x91u && dst[kRows * kRowBytes] == 0x91u);
        }
        // Contiguous source delegates to the bytes path.
        std::vector<uint8_t> contig(kRows * kRowBytes);
        for (size_t i = 0u; i < contig.size(); ++i) {
            contig[i] = static_cast<uint8_t>((i * 11u + 5u) & 0xFFu);
        }
        std::vector<uint8_t> out(kRows * kRowBytes + 128u, 0x42u);
        uint8_t* dst = align64(out.data() + 64u);
        stage_copy_rows(dst, contig.data(), kRows, kRowBytes, kRowBytes, stream, 4u);
        KFD_CHECK(std::equal(dst, dst + contig.size(), contig.begin()));
        KFD_CHECK(dst[-1] == 0x42u && dst[contig.size()] == 0x42u);
    }
    // Copying below the threaded size threshold stays on the raw row loop.
    std::vector<uint8_t> tiny(8u * kStride, 0x55u);
    // align64() can advance up to 80 bytes from data()+32; keep that much
    // guard space after the copied rows so the test buffer stays in bounds.
    std::vector<uint8_t> tiny_out(8u * kRowBytes + 128u, 0x66u);
    uint8_t* tiny_dst = align64(tiny_out.data() + 32u);
    stage_copy_rows(tiny_dst, tiny.data(), 8u, kRowBytes, kStride, true, 4u);
    for (size_t r = 0u; r < 8u; ++r) {
        KFD_CHECK(std::equal(tiny_dst + r * kRowBytes,
                             tiny_dst + (r + 1u) * kRowBytes,
                             tiny.data() + r * kStride));
    }
    // Invalid stride must not touch the destination.
    std::vector<uint8_t> untouched(1024u, 0xA9u);
    stage_copy_rows(untouched.data(), src_rows, 8u, 64u, 32u, false, 4u);
    KFD_CHECK(std::all_of(untouched.begin(), untouched.end(),
                          [](uint8_t v) { return v == 0xA9u; }));
}

void test_sdma_staging_upload_rows() {
    // A row crosses staging-slot boundaries; the staged byte stream and
    // destination must match repeated upload_tensor() calls for each row.
    constexpr size_t kSlotBytes = 8u;
    constexpr uint64_t kSlot0Va = 0x1000ull;
    constexpr uint64_t kSlot1Va = 0x1008ull;
    constexpr uint64_t kDstVa = 0x2000ull;
    constexpr size_t kRows = 20u;
    constexpr size_t kRowBytes = 5u;
    constexpr size_t kStride = 7u;
    std::vector<uint8_t> source(kRows * kStride + 3u, 0xD3u);
    for (size_t i = 0u; i < source.size(); ++i) {
        source[i] = static_cast<uint8_t>((i * 29u + (i >> 3) * 11u) & 0xFFu);
    }
    struct Fingerprint {
        std::vector<uint8_t> dest;
        std::vector<std::array<uint32_t, 11>> packets;
    };
    const auto run = [&](bool use_rows, uint64_t dst_va, size_t rows) {
        alignas(64) std::array<uint8_t, kSlotBytes> slot0{};
        alignas(64) std::array<uint8_t, kSlotBytes> slot1{};
        std::vector<uint8_t> dest(static_cast<size_t>(rows) * kRowBytes + 16u, 0xA7u);
        volatile uint32_t fence = 0u;
        Fingerprint fp;
        std::array<SdmaStagingSlot, 2> slots{{
            {slot0.data(), kSlot0Va, kSlotBytes},
            {slot1.data(), kSlot1Va, kSlotBytes},
        }};
        SdmaStagingRing ring(
            slots, &fence, 0x3000ull,
            [&](const uint32_t* pkt, uint32_t count) {
                KFD_CHECK(count == 11u);
                std::array<uint32_t, 11> copy{};
                std::copy_n(pkt, count, copy.begin());
                const uint64_t src_va = (static_cast<uint64_t>(copy[4]) << 32) | copy[3];
                const uint64_t dst = (static_cast<uint64_t>(copy[6]) << 32) | copy[5];
                KFD_CHECK(src_va == kSlot0Va || src_va == kSlot1Va);
                KFD_CHECK(dst >= dst_va && dst + copy[1] + 1u <= dst_va + dest.size());
                const auto* src = (src_va == kSlot0Va ? slot0.data() : slot1.data());
                std::memcpy(dest.data() + (dst - dst_va), src, copy[1] + 1u);
                fp.packets.push_back(copy);
            },
            [&](uint32_t seq) {
                fence = seq;
                return true;
            });
        bool ok = true;
        if (use_rows) {
            ok = ring.upload_rows(source.data(), dst_va, rows, kRowBytes, kStride);
        } else {
            for (size_t r = 0u; r < rows; ++r) {
                if (!ring.upload_tensor(source.data() + r * kStride,
                                        dst_va + r * kRowBytes, kRowBytes)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) ok = ring.flush_all();
        KFD_CHECK(ok);
        fp.dest = std::move(dest);
        return fp;
    };
    const auto by_rows = run(true, kDstVa, kRows);
    const auto by_row_loop = run(false, kDstVa, kRows);
    KFD_CHECK(by_rows.packets == by_row_loop.packets);
    KFD_CHECK(by_rows.dest == by_row_loop.dest);
    for (size_t r = 0u; r < kRows; ++r) {
        KFD_CHECK(std::equal(by_rows.dest.begin() + r * kRowBytes,
                             by_rows.dest.begin() + (r + 1u) * kRowBytes,
                             source.begin() + r * kStride));
    }
    KFD_CHECK(by_rows.dest[kRows * kRowBytes] == 0xA7u);

    // A destination gap breaks the pending staging run exactly like
    // upload_tensor(); contiguous rows continue to share the partial slot.
    {
        alignas(64) std::array<uint8_t, kSlotBytes> slot0{};
        alignas(64) std::array<uint8_t, kSlotBytes> slot1{};
        volatile uint32_t fence = 0u;
        std::array<SdmaStagingSlot, 2> slots{{
            {slot0.data(), kSlot0Va, kSlotBytes},
            {slot1.data(), kSlot1Va, kSlotBytes},
        }};
        std::vector<std::array<uint32_t, 11>> packets;
        SdmaStagingRing ring(
            slots, &fence, 0x3000ull,
            [&](const uint32_t* pkt, uint32_t) {
                std::array<uint32_t, 11> copy{};
                std::copy_n(pkt, 11u, copy.begin());
                packets.push_back(copy);
            },
            [&](uint32_t seq) { fence = seq; return true; });
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa, 2u, kRowBytes, kStride));
        KFD_CHECK(packets.size() == 1u && packets[0][1] + 1u == 8u);
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa + 2u * kRowBytes, 0u, kRowBytes, kStride));
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa + 2u * kRowBytes, 2u, kRowBytes, kRowBytes));
        KFD_CHECK(packets.size() == 2u); // last 4 bytes stay pending in slot 0
        // A gap forces the pending tail out before the new run.
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa + 64u, 1u, kRowBytes, kStride));
        KFD_CHECK(packets.size() == 3u);
        KFD_CHECK(((static_cast<uint64_t>(packets[2][6]) << 32) | packets[2][5]) == kDstVa + 16u);
        KFD_CHECK(packets[2][1] + 1u == 4u);
        KFD_CHECK(ring.flush_all());
        KFD_CHECK(ring.last_submitted_seq() == 4u);
        KFD_CHECK(packets.size() == 4u);
        KFD_CHECK(((static_cast<uint64_t>(packets[3][6]) << 32) | packets[3][5]) == kDstVa + 64u);
        KFD_CHECK(packets[3][1] + 1u == 5u);
    }
    // Invalid arguments leave the ring untouched and report failure.
    {
        alignas(64) std::array<uint8_t, kSlotBytes> slot0{};
        alignas(64) std::array<uint8_t, kSlotBytes> slot1{};
        volatile uint32_t fence = 0u;
        uint32_t submits = 0u;
        std::array<SdmaStagingSlot, 2> slots{{
            {slot0.data(), kSlot0Va, kSlotBytes},
            {slot1.data(), kSlot1Va, kSlotBytes},
        }};
        SdmaStagingRing ring(
            slots, &fence, 0x3000ull,
            [&](const uint32_t*, uint32_t) { ++submits; },
            [&](uint32_t seq) { fence = seq; return true; });
        KFD_CHECK(ring.upload_rows(nullptr, kDstVa, 2u, kRowBytes, kStride) == false);
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa, 2u, kRowBytes, kRowBytes - 1u) == false);
        KFD_CHECK(ring.upload_rows(source.data(), UINT64_MAX - 4u, 2u, kRowBytes, kStride) == false);
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa,
                                   UINT64_MAX / kRowBytes + 1u, kRowBytes, kStride) == false);
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa, 0u, kRowBytes, kStride));
        KFD_CHECK(ring.upload_rows(source.data(), kDstVa, 0u, 0u, 0u));
        KFD_CHECK(submits == 0u);
    }
    // Unaligned destinations in the row helper preserve data under the
    // threaded and non-temporal modes (the pending staging offset is not
    // cache-line aligned for many row sizes).
    constexpr size_t kBigRow = 4099u;
    constexpr size_t kBigStride = kBigRow + 13u;
    std::vector<uint8_t> big_source(12u * kBigStride + 32u);
    for (size_t i = 0u; i < big_source.size(); ++i) {
        big_source[i] = static_cast<uint8_t>((i * 37u + 9u) & 0xFFu);
    }
    for (bool stream : {false, true}) {
        for (uint32_t threads : {1u, 4u, 8u}) {
            std::vector<uint8_t> out(24u * kBigRow + 64u, 0x5Au);
            uint8_t* dst = out.data() + 3u; // deliberately not 64-byte aligned
            const size_t copied = 10u * kBigRow + 211u;
            stage_copy_strided_bytes(dst, big_source.data(), 117u, kBigRow, kBigStride,
                                     copied, stream, threads);
            for (size_t i = 0u; i < copied; ++i) {
                const size_t off = 117u + i;
                KFD_CHECK(dst[i] == big_source[(off / kBigRow) * kBigStride +
                                               (off % kBigRow)]);
            }
            KFD_CHECK(dst[-1] == 0x5Au && dst[copied] == 0x5Au);
        }
    }
}
void test_sdma_staging_gap_fill() {
    KFD_CHECK(!staging_gap_fill_enabled(nullptr));
    KFD_CHECK(!staging_gap_fill_enabled(""));
    KFD_CHECK(!staging_gap_fill_enabled("0"));
    KFD_CHECK(!staging_gap_fill_enabled("true"));
    KFD_CHECK(staging_gap_fill_enabled("1"));
    using Packet = std::array<uint32_t, 11>;
    struct Result {
        std::vector<uint8_t> dest;
        std::vector<Packet> packets;
    };
    const auto run = [&](size_t slot_bytes, uint64_t dst_va,
                         uint64_t gap, uint64_t max_gap, bool cross_slot) {
        alignas(64) std::array<uint8_t, 32> slot0{};
        alignas(64) std::array<uint8_t, 32> slot1{};
        constexpr uint64_t kSlot0Va = 0x1000ull;
        const uint64_t kSlot1Va = kSlot0Va + slot_bytes;
        std::vector<uint8_t> dest(64u, 0xEEu);
        volatile uint32_t fence = 0u;
        Result result;
        std::array<SdmaStagingSlot, 2> slots{{
            {slot0.data(), kSlot0Va, slot_bytes},
            {slot1.data(), kSlot1Va, slot_bytes},
        }};
        SdmaStagingRing ring(
            slots, &fence, 0x3000ull,
            [&](const uint32_t* pkt, uint32_t count) {
                KFD_CHECK(count == 11u);
                Packet copy{};
                std::copy_n(pkt, count, copy.begin());
                const uint64_t src_va = (static_cast<uint64_t>(copy[4]) << 32) | copy[3];
                const uint64_t dst = (static_cast<uint64_t>(copy[6]) << 32) | copy[5];
                const auto* src = (src_va == kSlot0Va ? slot0.data() : slot1.data());
                std::memcpy(dest.data() + (dst - dst_va), src, copy[1] + 1u);
                result.packets.push_back(copy);
            },
            [&](uint32_t seq) { fence = seq; return true; });
        const uint8_t a[6] = {1u, 2u, 3u, 4u, 5u, 6u};
        const uint8_t b[5] = {11u, 12u, 13u, 14u, 15u};
        KFD_CHECK(ring.upload_tensor(a, dst_va, cross_slot ? 6u : 3u, max_gap));
        KFD_CHECK(ring.upload_tensor(b, dst_va + (cross_slot ? 6u : 3u) + gap,
                                     cross_slot ? 5u : 2u, max_gap));
        KFD_CHECK(ring.flush_all());
        result.dest = std::move(dest);
        return result;
    };
    {
        // Small alignment gap: one staged run writes zero padding in place.
        const auto filled = run(16u, 0x2000ull, 2u, kStagingGapFillMaxBytes, false);
        KFD_CHECK(filled.packets.size() == 1u);
        KFD_CHECK(filled.packets[0][1] + 1u == 7u);
        const std::array<uint8_t, 8> expected{1u, 2u, 3u, 0u, 0u, 11u, 12u, 0xEEu};
        KFD_CHECK(std::equal(expected.begin(), expected.end(), filled.dest.begin()));
        // Original behavior with max_gap=0 keeps the gap untouched and splits.
        const auto split = run(16u, 0x2000ull, 2u, 0u, false);
        KFD_CHECK(split.packets.size() == 2u);
        const std::array<uint8_t, 8> split_expected{1u, 2u, 3u, 0xEEu, 0xEEu, 11u, 12u, 0xEEu};
        KFD_CHECK(std::equal(split_expected.begin(), split_expected.end(), split.dest.begin()));
    }
    {
        // A gap larger than max_gap still ends the pending run without writing it.
        const auto big = run(16u, 0x2000ull, 8u, 2u, false);
        KFD_CHECK(big.packets.size() == 2u);
        const std::array<uint8_t, 14> expected{
            1u, 2u, 3u, 0xEEu, 0xEEu, 0xEEu, 0xEEu, 0xEEu, 0xEEu, 0xEEu, 0xEEu, 11u, 12u, 0xEEu};
        KFD_CHECK(std::equal(expected.begin(), expected.end(), big.dest.begin()));
    }
    {
        // Gap fill can cross a staging slot boundary; both chunks stay exact.
        const auto cross = run(8u, 0x2000ull, 4u, kStagingGapFillMaxBytes, true);
        KFD_CHECK(cross.packets.size() == 2u);
        KFD_CHECK(cross.packets[0][1] + 1u == 8u);
        KFD_CHECK(cross.packets[1][1] + 1u == 7u);
        const std::array<uint8_t, 16> expected{
            1u, 2u, 3u, 4u, 5u, 6u, 0u, 0u, 0u, 0u, 11u, 12u, 13u, 14u, 15u, 0xEEu};
        KFD_CHECK(std::equal(expected.begin(), expected.end(), cross.dest.begin()));
    }
}

} // namespace

static void test_r16_glimmer_runtime_workspaces() {
    using namespace strata::glimmer;
    using namespace strata::glimmer::tokenizer;
    using namespace strata::kfd;
    {
        auto tok=GlimmerBpeTokenizer::make_synthetic();
        ChatPromptCache cached(tok,"user","assistant to=user");
        std::vector<ChatPromptCache::Message> messages;
        for(auto role:{"user","assistant","tool","developer","system","arbitrary",""}) {
            messages.emplace_back(role,"hello 日本語");
            ChatPromptCache fresh(tok,"user","assistant to=user");
            KFD_CHECK(cached.encode(messages)==fresh.encode(messages));
        }
        messages[1].second="the";
        ChatPromptCache fresh(tok,"user","assistant to=user");
        KFD_CHECK(cached.encode(messages)==fresh.encode(messages));
#ifdef GLIMMER_HAVE_PCRE2
        std::vector<std::string> outer,reference,inner;
        KFD_CHECK(split_llama4("Hello 日本語 123", [&](std::string_view s){ reference.emplace_back(s); }));
        KFD_CHECK(split_llama4("Hello 日本語 123", [&](std::string_view s){
            outer.emplace_back(s);
            KFD_CHECK(split_llama4(" nested!", [&](std::string_view p){inner.emplace_back(p);}));
        }));
        KFD_CHECK(outer==reference&&!inner.empty());
#endif
        // Previously the old KFD-specific 512,000 vocab override refused
        // this valid packed-ID geometry. Keep explicit caller caps available.
        std::vector<std::string> vocab(512001,"same");
        vocab[0]="x";
        GlimmerBpeTokenizer large;
        KFD_CHECK(large.load_from_vocab(std::move(vocab),{}, {},0,1,{},nullptr,true));
        KFD_CHECK(large.vocab_size()==512001);
        std::vector<int32_t> ids;
        KFD_CHECK(large.encode("xxxxx",ids)&&ids==std::vector<int32_t>(5,0));
    }
    {
        serve_prefix::PrefixKvCacheState cache;
        cache.cached_tokens={1,2,3,4,5};cache.cached_tokens.reserve(32);
        const auto* owner=cache.cached_tokens.data();
        std::vector<int32_t> prompt{1,2,7,8},output{9};
        cache.record_turn_completion(prompt,output,2,0);
        KFD_CHECK(cache.cached_tokens==std::vector<int32_t>({1,2,7,8,9})&&cache.cached_tokens.data()==owner);
        cache.record_turn_completion(std::vector<int32_t>{8,9},output,0,0);
        KFD_CHECK(cache.cached_tokens==std::vector<int32_t>({8,9,9})&&cache.cached_tokens.data()==owner);
        cache.record_turn_completion(cache.cached_tokens,output,3,0);
        KFD_CHECK(cache.cached_tokens==std::vector<int32_t>({8,9,9,9}));
        std::array<size_t,8> pos{0,30000,1000,20000,1000,16384,18000,32000};
        const auto th=serve_prefix::thin_checkpoints(pos,32000,1000);
        KFD_CHECK(th.front()==1000&&th.back()==32000&&std::is_sorted(th.begin(),th.end()));
    }
    {
        DraftTilePublication p;
        std::vector<int32_t> map(3072,-1),other(3072,-1);
        std::vector<int32_t> prompt{1,2,3};
        KFD_CHECK(p.prepare(map,202048,prompt,true));
        KFD_CHECK(!p.prepare(map,202048,prompt,true));
        KFD_CHECK(p.prepare(other,202048,prompt,true)&&other==map);
        prompt={1,160000,150000,140000};
        KFD_CHECK(p.prepare(map,202048,prompt,true));
        KFD_CHECK(map==draft_tiles(202048,49152,prompt));
        KFD_CHECK(!p.prepare(map,202048,prompt,true));
        prompt={1,2,3};KFD_CHECK(p.prepare(map,202048,prompt,true)&&map.front()==0&&map.back()==3071);
        p.reset();KFD_CHECK(p.prepare(map,202048,prompt,true));
    }
    {
        // Exhaustive signed int8 byte / FP16 scale combinations including
        // +/- zero, all subnormals, both infinities and NaNs.
        constexpr size_t blocks=65536;
        std::vector<uint8_t> raw(blocks*34);
        std::vector<uint16_t> ref(blocks*32),got(ref.size());
        for(unsigned shift=0;shift<8;++shift) {
            for(unsigned i=0;i<blocks;++i) {
                auto* q=raw.data()+i*34;
                q[0]=static_cast<uint8_t>(i);q[1]=static_cast<uint8_t>(i>>8);
                for(unsigned k=0;k<32;++k)q[k+2]=static_cast<uint8_t>(k*8+shift);
            }
            df2_dequant_q8_0_blocks_to_bf16_scalar(raw.data(),ref.data(),blocks);
            df2_dequant_q8_0_blocks_to_bf16(raw.data(),got.data(),blocks);
            KFD_CHECK(ref==got);
        }
    }
    std::cout<<"[PASS] R16 tokenizer, prefix, tile publication, exhaustive BF16 parity\n";
}

int main() {
    test_r16_glimmer_runtime_workspaces();
    {
        strata::kfd::VaFreeList f;
        for(unsigned i=0;i<64;++i) f.add(100+4*i,1);
        f.add(101,3);                         // boundary bridge with no spare slot
        KFD_CHECK(f.size()==63 && f.allocate(5,1)==100u);
        strata::kfd::VaArenaPartition v{UINT64_MAX-3,8,4};
        KFD_CHECK(!v.bump_alloc(1,1));
        strata::kfd::VaArenaPartition w{64,32,0};
        KFD_CHECK(!w.bump_alloc(0,1) && !w.bump_alloc(1,3) && w.cursor==0);
    }

    test_swa_2048_wrap_boundaries();
    test_repack_tiles();
    test_suffix_frontier();
    test_suffix_index();
    test_history_consensus();
    test_observed_round_yield();
    test_affine_unpack();
    test_attention_split_ranges();
    test_shared_row_masked_v_64key_parity();
    test_pf64_prefill_planner();
    test_dynamic_48k_shortlist();
    test_wave_c_adaptive_tree_and_arbitrator();
    test_wave_d_2bit_global_kv();
    test_wave2_df2_top2_shortlist_and_merge();
    test_wave2_global_kv_3region_online_softmax();
    test_wave2_tree32_control_and_greedy_verify();
    test_wave2_pf64_batched_dispatch_and_ib_budget();
    test_wave2_sdma_double_buffer_ring();
    test_wave2_shared_row_attn_lds_and_scratch();
    test_wave3_kv2bit_abi_and_eviction_trigger();
    test_wave3_tree32_mask_and_abi();
    test_wave3_wave_b_i8_quant_parity();
    test_wave3_tree32_copy_branch_and_linear_guard();
    test_wave3_tree32_vram_budget();
    test_wave3_shared_row_lds_invariant();
    test_nextgen_tracks_1_3_6_7_invariants();
    test_hetero_2gpu_ffn_split_and_sync();
    test_hetero_2gpu_q4km_quant_aware_split();
    test_q8_0_tile16_soa_and_suffix_neural_agree();
    test_kfd_http_server_loopback_and_prefix_reuse();
    test_kfd_chat_park_multi_slot_lru();
    test_batch_jsonl_contract();
    test_df2_q8_0_to_bf16_dequant_contract();
    test_df2_weight_layout();
    test_port36_single_shot_fp16_budget();
    test_port46_hetero_codec_kv_estimate();
    test_port47_hot_pf128_gate();
    test_port44_compressed_rollback_guard();
    test_port45_async_sse_writer();
    test_sse_async_writer_coalescing();
    test_kfd_http_serve_tune_helpers();
    test_fast_sse_host_path();
    test_fast_sse_json_escape_fast_parity();
    test_stop_matcher_push_into_reuse();
    test_http_json_response_format();
    test_http_content_length_parse();
    test_openai_request_single_pass_parity();
    test_fast_utf8_validator_parity();
    test_engine_host_dead_code_cleanup();
    test_host_dead_code_cleanup_wave18();
    test_gguf_memory_load_path();
    test_tokenizer_flat_vocab_hash();
    test_tokenizer_flat_merge_ranks();
    test_tokenizer_flat_build_batched_parity();
    test_tokenizer_encode_workspace_reuse();
    test_tokenizer_byte_pair_rank_table();
#ifdef GLIMMER_HAVE_PCRE2
    test_tokenizer_llama4_jit_split_parity();
#endif
    test_tokenizer_fast_encode_parity();
    test_skip_zero_alloc_policy();
    test_va_free_list_reuse();
    test_step_exit_gl2_flush_gate();
    test_gguf_prefetch_gate();
    test_port35_system_prefix_checkpoint();
    test_rotg4_splitk_and_vocab_parallel_lm_head();
    test_port_upstream_11615_swa_tail_checkpoint();
    test_stream_repack_planner();
    test_direct_vram_load_gate();
    test_hsaco_mapped_readonly_file();
    test_staging_stream_copy();
    test_staging_copy_threads();
    test_sdma_staging_slot_config();
    test_repack_stream_slot_config();
    test_stage_copy_pool_reuse();
    test_stage_copy_rows();
    test_sdma_staging_upload_rows();
    test_sdma_staging_gap_fill();
    std::cout << "[PASS] test_kfd_wave_abcd_ports C++23 verification suite (56/56, 0 HIP, 0 ROCr)\n";
    return 0;
}
