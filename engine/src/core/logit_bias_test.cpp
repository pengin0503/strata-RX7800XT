#include "strata/core/logit_bias.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

bool float_bit_or_nan_eq(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

void test_sparse_and_apply_parity() {
    auto check = [](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "logit_bias_test FAIL: %s\n", msg);
            std::exit(1);
        }
    };

    // 1. parse_logit_bias_sparse parity with parse_logit_bias (unsorted, sorted, slices, edge values)
    {
        std::string err1, err2;
        std::vector<float> dense;
        strata::core::LogitBiasMap sparse;
        const std::string text = "3:-0.5,0:-100,2:1.25";
        check(strata::core::parse_logit_bias(text, 4, dense, err1), "dense unsorted parse");
        check(strata::core::parse_logit_bias_sparse(text, 4, sparse, err2), "sparse unsorted parse");
        check(sparse.vocab == 4 && sparse.size() == 3, "sparse size");
        check(sparse.entries[0].token_id == 0 && std::isinf(sparse.entries[0].bias) && sparse.entries[0].bias < 0, "entry 0");
        check(sparse.entries[1].token_id == 2 && sparse.entries[1].bias == 1.25f, "entry 1");
        check(sparse.entries[2].token_id == 3 && sparse.entries[2].bias == -0.5f, "entry 2");

        std::vector<float> roundtrip;
        sparse.to_dense(roundtrip);
        check(roundtrip.size() == dense.size(), "to_dense size");
        for (size_t i = 0; i < dense.size(); ++i) {
            check(float_bit_or_nan_eq(dense[i], roundtrip[i]), "to_dense bit-exact");
        }
        auto from_d = strata::core::LogitBiasMap::from_dense(dense.data(), 4);
        check(from_d.size() == 3 && from_d.entries[0].token_id == 0 && from_d.entries[2].token_id == 3, "from_dense");
    }

    // 2. Non-null-terminated string_view slice + fallback float formats (+1.5, .25, subnormal underflow)
    {
        const std::string padded = "XX0:+1.5,1:.25,2:1e-50,3:-100YY";
        const std::string_view slice(padded.data() + 2, padded.size() - 4);
        strata::core::LogitBiasMap sparse;
        std::string err;
        check(strata::core::parse_logit_bias_sparse(slice, 5, sparse, err), "string_view slice fallback formats");
        check(sparse.size() == 4, "slice parsed 4 entries");
        check(sparse.entries[0].bias == 1.5f && sparse.entries[1].bias == 0.25f &&
              sparse.entries[2].bias == 0.0f && std::isinf(sparse.entries[3].bias) && sparse.entries[3].bias < 0,
              "slice values exact");
    }

    // 3. Error parity on invalid inputs for parse_logit_bias_sparse
    for (const char* bad : {"", "0:", "0:NaN", "0:inf", "0:-101", "0:101", "4:0", "-1:0", "x:1",
                            "0:1,", "0:1,0:2", "2:1,0:2,2:3", "0:1x",
                            "0:-100,1:-100,2:-100,3:-100", "999999999999999999999:0"}) {
        strata::core::LogitBiasMap sparse;
        std::string err;
        check(!strata::core::parse_logit_bias_sparse(bad, 4, sparse, err) && sparse.empty(),
              "sparse rejects invalid input");
    }

    // 4. Bit-exact IEEE-754 NaN / +Inf / -Inf / finite / subnormal semantics across all apply paths
    {
        const float pos_inf = std::numeric_limits<float>::infinity();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float sub = std::numeric_limits<float>::denorm_min();

        for (int vocab : {1, 7, 15, 16, 17, 31, 32, 33, 65, 257}) {
            std::vector<float> base(static_cast<size_t>(vocab));
            std::vector<float> dense_b(static_cast<size_t>(vocab), 0.0f);
            for (int i = 0; i < vocab; ++i) {
                switch (i % 7) {
                    case 0: base[static_cast<size_t>(i)] = static_cast<float>(i) * 0.25f - 5.0f; break;
                    case 1: base[static_cast<size_t>(i)] = pos_inf; break;
                    case 2: base[static_cast<size_t>(i)] = neg_inf; break;
                    case 3: base[static_cast<size_t>(i)] = qnan; break;
                    case 4: base[static_cast<size_t>(i)] = -0.0f; break;
                    case 5: base[static_cast<size_t>(i)] = sub; break;
                    default: base[static_cast<size_t>(i)] = 0.0f; break;
                }
                if (i % 3 == 0) {
                    dense_b[static_cast<size_t>(i)] = (i % 6 == 0) ? neg_inf : ((i % 9 == 0) ? 2.5f : -1.25f);
                }
            }
            const auto map = strata::core::LogitBiasMap::from_dense(dense_b.data(), vocab);

            // Reference scalar
            std::vector<float> ref = base;
            for (int i = 0; i < vocab; ++i) {
                ref[static_cast<size_t>(i)] += dense_b[static_cast<size_t>(i)];
            }

            // Dense SIMD apply
            std::vector<float> got_dense = base;
            strata::core::apply_logit_bias_dense(got_dense.data(), dense_b.data(), vocab);
            for (int i = 0; i < vocab; ++i) {
                check(float_bit_or_nan_eq(ref[static_cast<size_t>(i)], got_dense[static_cast<size_t>(i)]),
                      "apply_logit_bias_dense bit-exact");
            }

            // Sparse apply (for entries with bias != 0, bit-exact with scalar; for bias == 0, -0.0f stays -0.0f)
            std::vector<float> got_sparse = base;
            strata::core::apply_logit_bias(got_sparse.data(), vocab, map);
            for (int i = 0; i < vocab; ++i) {
                const size_t idx = static_cast<size_t>(i);
                if (dense_b[idx] != 0.0f) {
                    check(float_bit_or_nan_eq(ref[idx], got_sparse[idx]), "apply_logit_bias sparse bit-exact");
                } else {
                    check(float_bit_or_nan_eq(base[idx], got_sparse[idx]), "apply_logit_bias untouched zero-bias");
                }
            }
        }

        // Verify (+inf) + (-inf) == NaN specifically
        strata::core::LogitBiasMap ban_map;
        std::string err;
        check(strata::core::parse_logit_bias_sparse("0:-100,1:-100,2:-100", 4, ban_map, err), "ban map");
        std::vector<float> special = {pos_inf, neg_inf, qnan, 1.0f};
        strata::core::apply_logit_bias(special.data(), 4, ban_map);
        check(std::isnan(special[0]), "(+inf) + (-inf) must be NaN");
        check(std::isinf(special[1]) && special[1] < 0, "(-inf) + (-inf) must be -inf");
        check(std::isnan(special[2]), "NaN + (-inf) must be NaN");
        check(special[3] == 1.0f, "unbiased token unchanged");
    }

    // 5. Out-of-range safety: vocab smaller than map.vocab (no OOB write under ASan)
    {
        strata::core::LogitBiasMap map;
        std::string err;
        check(strata::core::parse_logit_bias_sparse("0:1.0,2:-2.0,5:3.0,9:-100", 10, map, err), "map for truncation");
        std::vector<float> small_logits(4, 10.0f);
        strata::core::apply_logit_bias(small_logits.data(), 4, map);
        check(small_logits[0] == 11.0f && small_logits[1] == 10.0f &&
              small_logits[2] == 8.0f && small_logits[3] == 10.0f,
              "truncated vocab apply ignores ids >= vocab without OOB");
    }

    // 6. Batch apply & candidate apply (unsorted + sorted, including duplicates & out-of-range IDs)
    {
        std::mt19937 rng(4805);
        constexpr int vocab = 4096;
        std::vector<float> dense_b(vocab, 0.0f);
        for (int i = 0; i < 600; ++i) {
            const int id = static_cast<int>(rng() % vocab);
            dense_b[static_cast<size_t>(id)] = (i % 10 == 0)
                ? -std::numeric_limits<float>::infinity()
                : static_cast<float>(static_cast<int>(rng() % 200) - 100) * 0.125f;
        }
        const auto map = strata::core::LogitBiasMap::from_dense(dense_b.data(), vocab);

        // Batch apply with padded stride
        constexpr size_t rows = 3, stride = vocab + 17;
        std::vector<float> batch(rows * stride, 1.5f);
        strata::core::apply_logit_bias_batch(batch.data(), rows, stride, vocab, map);
        for (size_t r = 0; r < rows; ++r) {
            for (int v = 0; v < vocab; ++v) {
                const float exp = 1.5f + dense_b[static_cast<size_t>(v)];
                check(float_bit_or_nan_eq(batch[r * stride + static_cast<size_t>(v)], exp), "batch apply exact");
            }
            for (size_t p = vocab; p < stride; ++p) {
                check(batch[r * stride + p] == 1.5f, "batch padding untouched");
            }
        }

        // Unsorted candidates including negative and >= vocab out-of-range IDs
        std::vector<int32_t> cand_ids = {-100, -1, 4096, 999999, INT32_MIN, INT32_MAX};
        for (int i = 0; i < 200; ++i) cand_ids.push_back(static_cast<int32_t>(rng() % vocab));
        std::vector<float> cand_unsorted(cand_ids.size(), 2.25f);
        std::vector<float> cand_ref = cand_unsorted;
        for (size_t i = 0; i < cand_ids.size(); ++i) {
            if (cand_ids[i] >= 0 && cand_ids[i] < vocab) {
                cand_ref[i] += dense_b[static_cast<size_t>(cand_ids[i])];
            }
        }
        strata::core::apply_logit_bias_candidates(cand_ids.data(), cand_unsorted.data(), cand_ids.size(), map);
        for (size_t i = 0; i < cand_ids.size(); ++i) {
            check(float_bit_or_nan_eq(cand_unsorted[i], cand_ref[i]), "unsorted candidates parity");
        }

        // Sorted candidates (both small-k binary search path and large-k merge path, with duplicates)
        for (size_t n_cand : {size_t{16}, size_t{256}}) {
            std::vector<int32_t> sorted_ids;
            sorted_ids.push_back(-5);
            for (size_t i = 0; i < n_cand; ++i) {
                const int32_t id = static_cast<int32_t>(rng() % vocab);
                sorted_ids.push_back(id);
                if (i % 7 == 0) sorted_ids.push_back(id); // duplicate candidate ID
            }
            sorted_ids.push_back(vocab + 10);
            std::sort(sorted_ids.begin(), sorted_ids.end());

            std::vector<float> got_sorted(sorted_ids.size(), -0.75f);
            std::vector<float> ref_sorted = got_sorted;
            for (size_t i = 0; i < sorted_ids.size(); ++i) {
                if (sorted_ids[i] >= 0 && sorted_ids[i] < vocab) {
                    ref_sorted[i] += dense_b[static_cast<size_t>(sorted_ids[i])];
                }
            }
            strata::core::apply_logit_bias_sorted_candidates(sorted_ids.data(), got_sorted.data(),
                                                             sorted_ids.size(), map);
            for (size_t i = 0; i < sorted_ids.size(); ++i) {
                check(float_bit_or_nan_eq(got_sorted[i], ref_sorted[i]), "sorted candidates parity");
            }
        }
    }
}

} // namespace

int main() {
    std::vector<float> b;
    std::string err;
    auto check = [](bool ok) { if (!ok) { std::fprintf(stderr, "logit_bias parser regression\n"); std::exit(1); } };
    check(strata::core::parse_logit_bias("0:-100,2:1.25,3:-0.5", 4, b, err));
    check(b.size() == 4 && std::isinf(b[0]) && b[0] < 0 && b[1] == 0 && b[2] == 1.25f && b[3] == -0.5f);
    for (const char* text : {"", "0:", "0:NaN", "0:inf", "0:-101", "0:101", "4:0", "-1:0", "x:1",
                            "0:1,", "0:1,0:2", "0:1x", "0:-100,1:-100,2:-100,3:-100", "999999999999999999999:0"}) {
        check(!strata::core::parse_logit_bias(text, 4, b, err));
        check(b.empty());
    }
    std::string large;
    for (int i = 0; i < 103215; ++i) { if (i) large += ','; large += std::to_string(i) + ":-100"; }
    check(strata::core::parse_logit_bias(large, 248320, b, err));
    check(std::isinf(b[103214]) && b[103215] == 0 && b.size() == 248320);

    strata::core::LogitBiasMap large_sparse;
    check(strata::core::parse_logit_bias_sparse(large, 248320, large_sparse, err));
    check(large_sparse.size() == 103215 && large_sparse.entries.back().token_id == 103214 &&
          std::isinf(large_sparse.entries.back().bias) && large_sparse.entries.back().bias < 0);

    test_sparse_and_apply_parity();
    std::puts("logit_bias_test: passed, including 103215 bans + sparse/SIMD/candidate parity");
}
