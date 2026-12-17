#include "strata/prefill/route_tiles.hpp"
#include "strata/prefill/h11p_pair_prefix.hpp"
#include "strata/prefill/moe_metadata.hpp"
#include "strata/prefill/lm_residual_slots.hpp"
#include "../src/prefill/mmq_resident_sort.hpp"
#include "strata/prefill/lm_qsa_steps.hpp"
#include "strata/kernels/ple_ngram_reuse.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::prefill;

static void parity(int n, int k, int experts, int pattern, std::mt19937& rng) {
    const auto plan = route_tiles(n, experts);
    assert(plan.tiles >= 1);
    assert(plan.tiles <= 128);
    auto expert = [pattern, k, experts, &rng](int i) {
        if (pattern == 0) return (i % k) % experts;              // all requests contend for K experts
        if (pattern == 1) return (i + i / k * 13) % experts;    // balanced
        if (pattern == 2) return int(rng() % experts);           // diffuse
        return (i / 1024 + i % k) % experts;                    // disjoint/overlapping tile prefixes
    };
    std::vector<int32_t> ids(n), count(experts), ref_slot(n), ref_src(n), seen(n), src(n), offsets(experts);
    for (int i = 0; i < n; ++i) {
        ids[i] = expert(i);
        ++count[ids[i]];
    }
    std::exclusive_scan(count.begin(), count.end(), offsets.begin(), 0);
    auto ref = offsets;
    for (int i = 0; i < n; ++i) {
        ref_slot[i] = ref[ids[i]]++;
        ref_src[ref_slot[i]] = i / k;
    }

    std::vector<int32_t> tables(plan.tiles * experts);
    auto index = [experts](int tile, int e) { return tile * experts + e; };
    for (int tile = 0; tile < plan.tiles; ++tile) {
        for (int64_t base = plan.first(tile); base < n; base += plan.stride())
            for (int i = int(base); i < std::min<int64_t>(base + kRouteTile, n); ++i) {
                ++tables[index(tile, ids[i])];
                ++seen[i];
            }
    }
    assert(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }));
    for (int e = 0; e < experts; ++e) {
        int acc = 0;
        for (int tile = 0; tile < plan.tiles; ++tile) {
            auto& c = tables[index(tile, e)];
            const int next = acc + c;
            c = acc;
            acc = next;
        }
        assert(acc == count[e]);
    }

    std::vector<int32_t> slot(n), visits(n), work;
    // Model reverse CTA scheduling and a random order of LDS atomic updates
    // within the CTA. The expert's physical row order may change but never
    // its input token or the token/rank consumer of the output.
    for (int tile = plan.tiles; tile-- > 0;) {
        work.clear();
        for (int64_t base = plan.first(tile); base < n; base += plan.stride())
            for (int64_t i = base; i < std::min<int64_t>(base + kRouteTile, n); ++i) work.push_back(int(i));
        std::shuffle(work.begin(), work.end(), rng);
        for (int i : work) {
            const int e = ids[i], row = offsets[e] + tables[index(tile, e)]++;
            assert(row >= offsets[e] && row < offsets[e] + count[e]);
            ++visits[row];
            slot[i] = row;
            src[row] = k == 8 ? route_source<8>(i, k) : route_source(i, k);
        }
    }
    assert(std::all_of(visits.begin(), visits.end(), [](int v) { return v == 1; }));
    const auto projected = [](int token, int e) { return float(token * 17 + e * 7) * 0.01327f; };
    for (int start = 0; start < n; start += k) {
        float actual = 0, expected = 0;
        for (int i = start; i < std::min(start + k, n); ++i) {
            assert(src[slot[i]] == ref_src[ref_slot[i]]);
            const float weight = 1.0f / float(2 + (i % k));
            actual += weight * projected(src[slot[i]], ids[i]);
            expected += weight * projected(ref_src[ref_slot[i]], ids[i]);
        }
        assert(std::memcmp(&actual, &expected, sizeof(float)) == 0);  // the original routed-rank accumulation order
    }
}

static void qsa_stage_prefix() {
    // The staging pool belongs to one layer at a time. Compare all live
    // cells with a fresh prefix upload after every partial-page append.
    for (int page : {4, 16, 64}) {
        int host[2][128], stage[128]{};
        std::iota(host[0], host[0] + 128, 100);
        std::iota(host[1], host[1] + 128, 300);
        LmKvPrefix prefix;
        int token = 500;
        auto append = [&](int seg, int pos, int n, bool eligible, bool reuse) {
            assert(prefix.advance(seg, pos, n, eligible) == reuse);
            if (!reuse) std::copy_n(host[seg], ((pos + page - 1) / page) * page, stage);
            for (int i = pos; i < pos + n; ++i) host[seg][i] = stage[i] = token++;
            assert(std::equal(stage, stage + pos + n, host[seg]));
        };
        append(0, 7, 8, true, false);
        append(0, 15, 1, true, true);
        append(0, 16, 23, true, true);
        append(1, 39, 1, true, false);
        append(1, 41, 2, true, false);
        append(1, 42, 4, true, false);
        append(1, 46, 1, false, false);
        append(1, 47, 1, true, false);
        append(1, 48, 1, true, true);
        prefix = {}; // next layer or super-chunk
        append(1, 49, 1, true, false);
        assert(!prefix.advance(1, 50, INT64_MAX, true));
        assert(!prefix.advance(1, 50, 1, true));
    }
}

static void qsa_super_steps() {
    // Uneven chunks, a nonzero absolute base and a second independent
    // sequence whose absolute positions restart. Verify exact pointers.
    const std::vector<LmQsaStepSpan> spans{{0, 8193, 16383}, {16383, 24576, 11},
                                           {16394, 1048576 - 16373, 16373}};
    constexpr int64_t rows = 32767, words = 4;
    std::vector<int32_t> arena((rows + 1) * words, -333);
    using namespace strata::kernels;
    QsaShapes shape{};
    shape.idx_top_k = 2048;
    shape.idx_block = 4;
    int fallbacks = 0;
    auto reference = [&](int32_t* out, int64_t p, const QsaShapes& geom) {
        out[0] = int32_t(p); out[1] = int32_t(p + 1);
        out[2] = int32_t((p + 1) / geom.idx_block);
        out[3] = int32_t(std::min(p + 1, geom.idx_top_k + geom.idx_block - 1));
    };
    auto fill = [&](int32_t* out, int64_t p, int64_t n) {
        fill_prefill_qsa_steps(out, p, n, shape, [&](int32_t* dst, int64_t pos, const QsaShapes& geom) {
            ++fallbacks; reference(dst, pos, geom);
        });
    };
    for (int b : {4, 8, 3}) {
        shape.idx_block = b;
        for (int start : {0, 2047, 2050, 2051, 32768, 1048575, INT32_MAX - 13}) {
            std::vector<int32_t> expected(13 * words + 1, -33), actual = expected;
            fallbacks = 0;
            fill(actual.data(), start, 13);
            for (int i = 0; i < 13; ++i) reference(expected.data() + i * words, start + i, shape);
            assert(actual == expected && fallbacks == (b == 4 ? 0 : 13));
        }
    }
    for (int interval : {1, 2, 3, 4, 7, 64}) {
        strata::core::ModelGeometry g;
        g.qsa_interval = interval;
        int q = 0, d = 0;
        for (int l = 0; l <= g.n_layers; ++l) {
            const auto ord = lm_mixer_ordinals(g, l);
            assert(ord.qsa == q && ord.gdn == d);
            if (strata::core::is_qsa_layer(g, l)) ++q;
            else ++d;
        }
    }
    shape.idx_block = 4;
    fallbacks = 0;
    assert(write_lm_qsa_steps(arena.data(), rows, spans, rows, fill));
    std::vector<int32_t> old;
    for (const auto& s : spans) for (int64_t j = 0; j < s.rows; ++j) {
        int32_t v[4];
        reference(v, s.pos0 + j, shape);
        old.insert(old.end(), v, v + 4);
    }
    assert(std::equal(old.begin(), old.end(), arena.begin()) && arena[rows * words] == -333);
    assert(fallbacks == 0);
    const auto good = arena;
    for (int mode = 0; mode < 5; ++mode) {
        auto broken = spans;
        if (mode == 0) broken[1].row0--;
        if (mode == 1) broken[1].row0++;
        if (mode == 2) broken[2].pos0 = INT32_MAX;
        if (mode == 3) broken[2].rows = 0;
        if (mode == 4) broken[2].pos0 = -1;
        assert(!write_lm_qsa_steps(arena.data(), rows, broken, rows, fill));
        assert(arena == good);
    }
    assert(!write_lm_qsa_steps(arena.data(), rows - 1, spans, rows, fill) && arena == good);
    assert(!write_lm_qsa_steps(arena.data(), rows, spans, rows - 1, fill) && arena == good);
}

static void ple_key_reuse() {
    using namespace strata::kernels;
    auto verify = [](const std::vector<int64_t>& tokens, std::array<int32_t, 2> prev, const PleConsts& c, int split) {
        const int64_t n = (int64_t) tokens.size();
        std::vector<uint32_t> want((size_t) n * PLE_N_HEADS), got(want.size() + 2, 0x45161234u);
        auto [oldest, newest] = prev;
        const auto cut = [](int32_t t) { return t < 0 || t == PLE_EOS_TOKEN_ID; };
        for (int64_t i = 0; i < n; ++i) {
            const int32_t tok = (int32_t) tokens[(size_t) i];
            const uint64_t x = uint64_t(tok) * c.mult[0] ^ uint64_t(cut(newest) ? PLE_EOS_TOKEN_ID : newest) * c.mult[1];
            const uint64_t y = x ^ uint64_t(cut(newest) || cut(oldest) ? PLE_EOS_TOKEN_ID : oldest) * c.mult[2];
            for (int h = 0; h < PLE_N_HEADS; ++h)
                want[(size_t) i * PLE_N_HEADS + h] = uint32_t(c.offset[h] + (c.vocab[h] ? (h < 8 ? x : y) % c.vocab[h] : 0));
            oldest = newest;
            newest = tok;
        }
        PleKeyReuseHits hits{};
        for (int64_t start = 0; start < n; start += split) {
            const auto token_at = [&](int64_t i) { return i < 0 ? prev[(size_t) (i + 2)] : (int32_t) tokens[(size_t) i]; };
            const int32_t p[2] = {token_at(start - 2), token_at(start - 1)};
            const size_t rows = (size_t) std::min<int64_t>(split, n - start);
            const auto rs = ple_contiguous_keys_reuse(tokens.data() + start, rows, p, c,
                                                      got.data() + 1 + (size_t) start * PLE_N_HEADS);
            hits.bigram += rs.bigram;
            hits.trigram += rs.trigram;
            assert(rs.bigram < rows && rs.trigram < rows);
        }
        assert(std::equal(want.begin(), want.end(), got.begin() + 1));
        assert(got.front() == 0x45161234u && got.back() == 0x45161234u);
        return hits;
    };
    PleConsts c{};
    c.mult[0] = 23703573157769ull; c.mult[1] = 20109073645365ull; c.mult[2] = 8052911324071ull;
    for (int h = 0; h < PLE_N_HEADS; ++h) {
        c.offset[h] = UINT64_MAX - (uint64_t) (h * 3);
        c.vocab[h] = h % 4 == 0 ? 0u : h % 3 == 0 ? 1u : (h == 15 ? UINT64_MAX : 20000003u + 20u * h);
    }
    const std::vector<int64_t> copy(8191, 8191);
    const auto hot = verify(copy, {8191, 8191}, c, 8191);
    assert(hot.bigram == 8190 && hot.trigram == 8190);
    std::vector<int64_t> fuzz(32767);
    std::mt19937 rng(139181);
    for (size_t i = 0; i < fuzz.size(); ++i)
        fuzz[i] = i % 17 == 0 ? -1 : (i % 29 == 0 ? PLE_EOS_TOKEN_ID : (int32_t) rng());
    for (int split : {1, 47, 2047, 8192, 32767}) verify(fuzz, {333, -1}, c, split);
    // Every distinct key below maps to the same slot. Reuse must compare
    // the complete key, not just its slot, and must not span PleConsts.
    c.mult[0] = 256; c.mult[1] = c.mult[2] = 0;
    for (size_t i = 0; i < fuzz.size(); ++i) fuzz[i] = i % 251;
    const auto collide = verify(fuzz, {1, 2}, c, 32767);
    assert(collide.bigram == 0 && collide.trigram == 0);
    int32_t prev[2] = {8191, 8191};
    std::vector<uint32_t> out(fuzz.size() * PLE_N_HEADS, 0x71223u);
    auto sparse = ple_contiguous_keys_reuse<true>(fuzz.data(), fuzz.size(), prev, c, out.data());
    assert(sparse.rows_built == 512 && sparse.bigram == 0 && sparse.trigram == 0);
    assert(out[512 * PLE_N_HEADS] == 0x71223u);
    assert(ple_contiguous_keys_reuse<true>(copy.data(), 47, prev, c, out.data()).rows_built == 0);
    auto dense = ple_contiguous_keys_reuse<true>(copy.data(), copy.size(), prev, c, out.data());
    assert(dense.rows_built == copy.size() && dense.bigram == copy.size() - 1 && dense.trigram == copy.size() - 1);
    c.offset[7] = 9; c.vocab[9] = 7;
    verify(fuzz, {1, 2}, c, 32767);
}

static void metadata_guards() {
    for (auto bad : {"", "10", "01", "false", "1 ", "-1"}) assert(moe_metadata_mode(bad) == -1);
    assert(moe_metadata_mode(nullptr) == -1);
    assert(moe_metadata_mode("0") == 0 && moe_metadata_mode("1") == 1);
    for (unsigned bits = 0; bits < 16; ++bits) {
        for (int64_t rows : {0, 1, 8191, 131072, INT32_MAX}) {
            assert(moe_direct_ids_eligible(rows, 8192, 256, 8, bits & 1, bits & 2, bits & 4, bits & 8)
                   == (rows > 0 && rows <= 8192 && bits == 3));
            assert(moe_combine_reuse_eligible(rows, 2048, 8, bits & 1, bits & 2, bits & 4, bits & 8)
                   == (rows > 0 && rows <= INT32_MAX / 8 && bits == 3));
        }
    }
    assert(!moe_direct_ids_eligible(8191, 8190, 256, 8, true, true, false, false));
    assert(!moe_direct_ids_eligible(8191, 8192, 512, 8, true, true, false, false));
    assert(!moe_direct_ids_eligible(8191, 8192, 256, 10, true, true, false, false));
    assert(!moe_combine_reuse_eligible(8191, 2560, 8, true, true, false, false));
    assert(!moe_combine_reuse_eligible(8191, 2048, 10, true, true, false, false));
}

static void h11p_pairs() {
    std::mt19937 rng(32271);
    // Model Wave32 carries for every valid prefix-table width. Check
    // each row/tile/pair prefix, including tails and empty experts,
    // against a serial sum independent of the segmented shuffle.
    for (int experts = 1; experts <= 256; ++experts) {
        int wave_sums[32]{}, carry[32]{}, running[3]{};
        int rows[256]{};
        for (int e = 0; e < experts; ++e) {
            rows[e] = e % 5 ? int(rng() % 65537) : 0;
            wave_sums[e / 32] += rows[e];
            wave_sums[8 + e / 32] += (rows[e] + 63) / 64;
            wave_sums[16 + e / 32] += (rows[e] + 127) / 128;
        }
        for (int lane = 0; lane < 32; ++lane) {
            carry[lane] = h11p_inclusive8(wave_sums[lane], lane, [&](int, int delta) {
                if ((lane & 7) < delta) return -1357; // poison cross-group reads
                return std::accumulate(wave_sums + std::max(lane & ~7, lane - 2*delta + 1),
                                       wave_sums + lane - delta + 1, 0);
            });
        }
        int local[3]{};
        for (int e = 0; e < experts; ++e) {
            const int values[]{rows[e], (rows[e] + 63) / 64, (rows[e] + 127) / 128};
            for (int col = 0; col < 3; ++col) {
                if (e % 32 == 0) local[col] = 0;
                local[col] += values[col];
                running[col] += values[col];
                const int base = e < 32 ? 0 : carry[8*col + e/32 - 1];
                assert(local[col] + base == running[col]);
            }
        }
        for (int col = 0; col < 3; ++col)
            assert(carry[8*col + (experts - 1)/32] == running[col]);
    }

    for (int width : {1, 2, 15, 32, 127, 128, 256}) {
        std::vector<int> tile(width + 1), pair(width);
        for (int trial = 0; trial < 80; ++trial) {
            int prefix = 0;
            tile[0] = 0;
            for (int e = 0; e < width; ++e) {
                const int count = int((rng() % 520) * (e % 7 != 0));
                const int tiles = (count + 63) / 64;
                tile[e + 1] = tile[e] + tiles;
                assert(h11p_pair_count(tiles) == (count + 127) / 128);
                pair[e] = prefix += h11p_pair_count(tiles);
            }
            for (int begin = 0; begin < width; ++begin) {
                int control = 0;
                for (int end = begin; end < std::min(width, begin + 128); ++end) {
                    control += (tile[end + 1] - tile[end] + 1) >> 1;
                    assert(h11p_local_pair_prefix(pair.data(), begin, end) == control);
                }
            }
        }
    }
    assert(h11p_pair_count(INT32_MAX) == INT32_MAX / 2 + 1);
}

// Use rounded probabilities, including ties across lanes and repeated
// winners in the same lane. Compare the split reduction against a stable
// full sort and the original lane-owned denominator (not a rank sum).
static void route_wave8_oracle() {
    std::mt19937 rng(21254);
    for (int test = 0; test < 2048; ++test) {
        float p[256], lanes[32][8], ref[32]{}, got[32]{};
        int ids[256];
        for (int i = 0; i < 256; ++i) {
            float a = float(rng() % 4096) / 4096.0f;
            if (test % 8 == 0) a = -FLT_MAX; // sanitized all-NaN row
            if (test % 8 == 1) a = i % 32 == 31 ? 0.5f : 0.0f;
            if (test % 8 == 2) a = float(rng() % 3) * 0.125f;
            if (test % 8 == 3) a = i < 7 ? 1.f : i < 9 ? 0.5f : 0.f;
            if (test % 8 == 4) a = i % 32 == 0 ? std::ldexp(1.f, -i / 8) : 0.f;
            ids[i] = i;
            p[i] = lanes[i % 32][i / 32] = a;
        }
        std::stable_sort(ids, ids+256, [&](int i, int j) { return p[i] > p[j]; });
        for (int rank = 0; rank < 8; ++rank) {
            float score = -INFINITY;
            for (auto& lane : lanes) score = std::max(score, *std::max_element(lane, lane+8));
            int winner = 256;
            for (int l = 0; l < 32; ++l) winner = std::min(winner, moe_wave8_candidate(lanes[l], score, l));
            assert(winner == ids[rank] && score == p[ids[rank]]);
            for (int l = 0; l < 32; ++l) moe_wave8_remove(lanes[l], winner, l);
            ref[ids[rank] & 31] += p[ids[rank]];
            got[winner & 31] += score;
        }
        assert(std::memcmp(ref, got, sizeof(ref)) == 0);
    }
}


static void packed_moe_routes() {
    std::mt19937 rng(310617);
    using namespace strata::prefill::detail;
    for (int tokens : {1, 2, 31, 32, 255, 257, 2048, 8191, 8192, 8193, 32768}) {
        const int n = tokens * 8;
        const bool narrow = moe_slot16(n);
        assert(narrow == (tokens <= 8192));
        assert(moe_inverse_eligible(tokens, n, 256, 8, true, true, false, false));
        assert(!moe_inverse_eligible(tokens, n - 1, 256, 8, true, true, false, false));
        for (int pattern = 0; pattern < 4; ++pattern) {
            std::vector<int32_t> ids(n), cnt(256), off(257), order, fill;
            for (int i = 0; i < n; ++i) {
                ids[i] = pattern == 0 ? 0 : pattern == 1 ? (i & 255) : int(rng() % 256);
                ++cnt[ids[i]];
            }
            for (int e = 0; e < 256; ++e) if (cnt[e]) order.push_back(e);
            if (pattern == 3) std::shuffle(order.begin(), order.end(), rng);
            int at = 0;
            for (int e : order) { off[e] = at; at += cnt[e]; }
            off.back() = at;
            std::vector<int32_t> ref(n), from(n), out(n+8, -1), src(n+8, -1);
            mmq_scatter_rows(ids.data(), tokens, 8, off, fill, ref.data(), from.data());
            const int words = narrow ? n/2 : n;
            std::vector<int32_t> packed(words+8, -1);
            mmq_scatter_slots(ids.data(), n, off, fill, packed.data());
            // The compact router still feeds the same ordered host partition,
            // with/without device inverse. Include repeated IDs and ID 255.
            const std::vector<uint8_t> bytes(ids.begin(), ids.end());
            std::vector<int32_t> p8(words+8, -1), f8(n), s8(n);
            mmq_scatter_rows(bytes.data(), tokens, 8, off, fill, s8.data(), f8.data());
            mmq_scatter_slots(bytes.data(), n, off, fill, p8.data());
            assert(p8 == packed && s8 == ref && f8 == from);
            for (int i = words; i-- > 0;) {
                if (narrow) moe_expand_slot<true>(packed[i], i, out.data(), src.data());
                else moe_expand_slot<false>(packed[i], i, out.data(), src.data());
            }
            assert(std::equal(ref.begin(), ref.end(), out.begin()));
            assert(std::equal(from.begin(), from.end(), src.begin()));
            for (int j = 0; j < 8; ++j)
                assert(packed[words+j] == -1 && out[n+j] == -1 && src[n+j] == -1);
        }
    }
    for (int mask = 0; mask < 16; ++mask)
        assert(moe_inverse_eligible(1, 8, 256, 8, mask&1, mask&2, mask&4, mask&8) == (mask == 3));
    for (int64_t t : {int64_t(0), int64_t(-1), int64_t(INT32_MAX/8)+1, INT64_MAX})
        assert(!moe_inverse_eligible(t, INT64_MAX, 256, 8, true, true, false, false));
    assert(!moe_inverse_eligible(1, 8, 256, 7, true, true, false, false));
    assert(!moe_inverse_eligible(1, 8, 257, 8, true, true, false, false));
    assert(moe_mapped_room(3072+12, 1024, 512, 12));
    assert(!moe_mapped_room(3072+11, 1024, 512, 12));
    assert(!moe_mapped_room(4096, 1024, 1025, 12));
    assert(!moe_mapped_room(0, 0, 1, 2));
}

static void compact_lm_groups() {
    using namespace strata::prefill::detail;
    std::mt19937 rng(423755);
    for (int tokens : {1, 5, 32, 257, 8192, 32768}) {
        for (int group : {1, 7, 512, 131072}) {
            const int rows = tokens * 8;
            std::vector<int32_t> ids(rows), slot(tokens, -1), fill;
            std::vector<float> weights(rows);
            for (int i = 0; i < rows; ++i) {
                ids[i] = int(rng() % tokens);
                uint32_t bits = rng();
                std::memcpy(&weights[i], &bits, 4);
            }
            std::vector<int32_t> table(2*rows + (rows+group-1)/group + 4, -11), sort(rows, -1);
            std::vector<float> ordered(rows);
            int tail = 0;
            std::vector<std::vector<int>> ref(tokens);
            for (int i = 0; i < rows; i += group) {
                const int count = std::min(group, rows-i);
                std::vector<int32_t> ut;
                for (int j = 0; j < count; ++j) {
                    auto& v = ref[ids[i+j]];
                    if (v.empty()) ut.push_back(ids[i+j]);
                    v.push_back(j);
                }
                int32_t* base = table.data() + tail;
                int nu = mmq_compact_csr(ids.data()+i, weights.data()+i, count, slot, fill, base,
                                         sort.data()+i, ordered.data()+i);
                assert(nu == int(ut.size()));
                const int32_t* offsets = base + nu;
                assert(offsets[0] == 0 && offsets[nu] == count);
                for (int u = 0; u < nu; ++u) {
                    assert(base[u] == ut[u] && slot[ut[u]] == -1);
                    auto& v = ref[ut[u]];
                    assert(offsets[u+1] - offsets[u] == int(v.size()));
                    int p = i + offsets[u];
                    for (int j : v) {
                        assert(sort[p] == j && !std::memcmp(&ordered[p], &weights[i+j], 4)); ++p;
                    }
                    v.clear();
                }
                tail += 2*nu + 1;
            }
            for (size_t i = tail; i < table.size(); ++i) assert(table[i] == -11);
        }
    }
}

// Reconstruct grouped rows from the original (token, rank) permutation,
// not a presorted list. Groups may split a token, or contain all 8 slots.
static void lm_device_weights() {
    using namespace strata::prefill::detail;
    assert(moe_lm_weight_eligible(8192, 65536, 2048, 8, 256, 1, true));
    assert(!moe_lm_weight_eligible(8192, 65536, 2048, 8, 256, 0, true));
    assert(!moe_lm_weight_eligible(8192, 65536, 2048, 8, 256, 1, false));
    assert(!moe_lm_weight_eligible(1, 9, 2560, 8, 256, 1, true));
    assert(!moe_lm_weight_eligible(1, 9, 2048, 10, 256, 1, true));
    assert(!moe_lm_weight_eligible(1, 9, 2048, 8, 512, 1, true));
    for (int64_t bad : {int64_t(0), int64_t(-1), int64_t(INT32_MAX / 8) + 1, INT64_MAX}) {
        assert(!moe_lm_weight_eligible(bad, 64, 2048, 8, 256, 1, true));
        assert(!moe_lm_weight_eligible(1, bad, 2048, 8, 256, 1, true));
    }
    std::mt19937 rng(110132);
    for (int tokens : {1, 7, 129, 8192, 32768}) {
        const int rows = tokens * 8;
        std::vector<int32_t> route(rows), slot(tokens, -1), fill;
        std::vector<uint32_t> weights(rows);
        std::iota(route.begin(), route.end(), 0);
        for (auto& bits : weights) bits = rng();
        for (int group : {1, 7, 8, 31, 256, 65537, 262144}) {
            if (group != 8) std::shuffle(route.begin(), route.end(), rng);
            else std::iota(route.rbegin(), route.rend(), 0);
            auto ids = route;
            std::vector<int32_t> table(2*rows+2, -1), packed(rows+1, -1);
            std::vector<int32_t> ref(2*rows+2, -1), ordered(rows);
            std::vector<float> w(rows), wo(rows);
            std::vector<int32_t> tok(rows);
            for (int i=0; i<rows; ++i) {
                tok[i] = route[i] / 8;
                std::memcpy(&w[i], &weights[route[i]], sizeof(float));
            }
            for (int i=0; i<rows; i+=group) {
                const int n = std::min(rows-i, group);
                int nu = mmq_compact_csr(tok.data()+i, w.data()+i, n, slot, fill, ref.data(), ordered.data(), wo.data());
                int got = mmq_device_weight_csr(ids.data()+i, n, slot, fill, table.data(), packed.data());
                assert(nu == got && std::equal(ref.begin(), ref.begin()+2*nu+1, table.begin()));
                for (int u=0; u<nu; ++u) {
                    const int t = table[u];
                    assert(slot[t] == -1);
                    for (int j=table[nu+u]; j<table[nu+u+1]; ++j) {
                        const int row = packed[j] >> 3, idx = t*8+(packed[j]&7);
                        assert(ordered[j] == row && idx == route[i+row]);
                        assert(!std::memcmp(&wo[j], &weights[idx], sizeof(float)));
                    }
                }
            }
            assert(ids == tok && table.back() == -1 && packed.back() == -1);
        }
    }
}

static void swift_mixed_images() {
    // At 8K/8 routed experts and width 512, a half-sized byte budget
    // must reject the route before the original FP32 producer is removed.
    const size_t bytes = 8192u * 8u * 512u * sizeof(uint16_t);
    for (unsigned flags = 0; flags < 32; ++flags) {
        assert(streamed_h11p_reads_fp16(8192 * 8, 512, bytes,
              flags & 1, flags & 2, flags & 4, flags & 8, flags & 16) == (flags == 19));
        assert(swift_lm_mix_elide(flags & 1, flags & 2, flags & 4,
              flags & 8, flags & 16) == (flags == 1));
    }
    assert(!streamed_h11p_reads_fp16(8192 * 8, 512, bytes - 1, true, true, false, false, true));
    assert(!streamed_h11p_reads_fp16(0, 512, bytes, true, true, false, false, true));
    assert(!streamed_h11p_reads_fp16(8192 * 8, 0, bytes, true, true, false, false, true));
    assert(!streamed_h11p_reads_fp16(INT64_MAX, 512, SIZE_MAX, true, true, false, false, true));
}

static void swift_lm_residual_lifetimes() {
    for (bool split : {false, true})
    for (bool all_vram : {false, true})
    for (bool single : {false, true})
    for (int chunks = 0; chunks <= 6; ++chunks) {
        const bool keep = swift_lm_keep_residual_slots(chunks, all_vram, split, single);
        assert(keep == (!all_vram && !split && single && chunks > 0 && chunks <= 2));
    }
    // Two consecutive super-chunks, with a short final sub-chunk, both
    // advance a persistent residual and report the same rows at layer 40.
    for (int rows_last : {1, 5, 32}) {
        int stock_slots[2][32]{}, retained_slots[2][32]{};
        for (int super = 0; super < 2; ++super) {
            int host[2][32]{};
            const int chunks = super == 0 ? 2 : 1;
            assert(swift_lm_keep_residual_slots(chunks, false, false, true));
            for (int layer = 0; layer <= 40; ++layer) {
                for (int c = 0; c < chunks; ++c) {
                    for (int r = 0; r < (c == chunks - 1 ? rows_last : 32); ++r) {
                        if (!layer) {
                            stock_slots[c][r] = retained_slots[c][r] = (super+1)*100 + c*32 + r;
                        } else stock_slots[c][r] = host[c][r];
                        stock_slots[c][r] += (layer+1)*(r+1);
                        retained_slots[c][r] += (layer+1)*(r+1);
                        assert(stock_slots[c][r] == retained_slots[c][r]);
                        if (layer < 40) host[c][r] = stock_slots[c][r];
                    }
                }
            }
        }
    }
}

int main() {
    swift_lm_residual_lifetimes();
    swift_mixed_images();
    for (int mask = 0; mask < 64; ++mask)
        assert(swift_moe_byte_ids(1, mask&1, mask&2, mask&4, mask&8, mask&16, mask&32)
               == (mask == 7 || mask == 11 || mask == 15));
    assert(!swift_moe_byte_ids(0, true, true, true, false, false, false));
    assert(!swift_moe_byte_ids(int64_t(INT32_MAX/8)+1, true, true, true, false, false, false));
    for (int mask = 0; mask < 32; ++mask)
        assert(swift_lm_h11p_eligible(8192, mask&1, mask&2, mask&4, mask&8, mask&16,
                                      8192 * 1024, 128, 128) == (mask == 19));
    assert(!swift_lm_h11p_eligible(8192, true, true, false, false, true, 8192*1024-1, 128, 128));
    assert(!swift_lm_h11p_eligible(8192, true, true, false, false, true, 8192*1024, 129, 128));
    for (int64_t bad : {int64_t(0), int64_t(-1), int64_t(INT32_MAX)+1})
        assert(!swift_lm_h11p_eligible(bad, true, true, false, false, true, SIZE_MAX, 128, 128));
    lm_device_weights();
    packed_moe_routes();
    compact_lm_groups();
    route_wave8_oracle();
    h11p_pairs();
    metadata_guards();
    qsa_stage_prefix();
    qsa_super_steps();
    ple_key_reuse();
    assert(!route_tiles(kRouteMinEntries - 1, 256).tiles);
    assert(!route_tiles(kRouteMinEntries, 0).tiles);
    assert(!route_tiles(kRouteMinEntries, 513).tiles);
    assert(!route_tiles(int64_t(INT32_MAX) + 1, 256).tiles);
    std::mt19937 rng(8372);
    for (int n : {32768, 32769, 49131, 65536, 131072, 131073, 181123}) {
        for (int k : {6, 8, 10}) {
            for (int experts : {8, 121, 256, 512}) {
                for (int pattern = 0; pattern < 4; ++pattern) parity(n, k, experts, pattern, rng);
            }
        }
    }
    for (int k : {1, 6, 8, 10}) {
        assert(route_source(INT32_MAX - 1, k) == (INT32_MAX - 1) / k);
    }
    assert(route_source<8>(INT32_MAX - 1, 8) == (INT32_MAX - 1) / 8);
    assert(route_tiles(8192 * 8, 256).bytes() == 65536);
    std::puts("336 routed grouping simulations passed, including 8K Swift");
}
